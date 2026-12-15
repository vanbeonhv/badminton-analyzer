"""Phát hiện người chơi bằng YOLO-pose rồi gán P1 (gần) / P2 (xa) theo nửa sân.

Đánh đơn: hai người không thể đổi bên lưới giữa pha cầu, nên gán theo nửa sân
(không dựa vào track ID) sẽ ổn định hơn nhiều so với dùng ID của tracker.
Trọng tâm tránh nhầm: trọng tài/người ngoài sân bị loại vì chân nằm ngoài sân.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from .. import config
from .geometry import Court
from .types import PLAYER_IDS, PlayerTrack, VideoInfo

# chỉ số keypoint COCO
L_WRIST, R_WRIST, L_ANKLE, R_ANKLE = 9, 10, 15, 16
KP_CONF = 0.3


def detect_players(
    video: Path,
    court: Court,
    info: VideoInfo,
    progress: Callable[[float], None],
    log: Callable[[str], None],
) -> dict[str, PlayerTrack]:
    from ultralytics import YOLO  # import trễ: nặng, và chỉ cần khi chạy thật
    import torch

    device = 0 if torch.cuda.is_available() else "cpu"
    log(f"YOLO-pose ({config.POSE_MODEL}) trên {'GPU' if device == 0 else 'CPU'}…")
    model = YOLO(config.POSE_MODEL)

    n = info.n_frames
    foot = {p: np.full((n, 2), np.nan) for p in PLAYER_IDS}
    bbox = {p: np.full((n, 4), np.nan) for p in PLAYER_IDS}
    wrists = {p: np.full((n, 2, 2), np.nan) for p in PLAYER_IDS}
    prev_foot: dict[str, np.ndarray | None] = {p: None for p in PLAYER_IDS}

    stream = model.predict(
        source=str(video), stream=True, classes=[0], conf=0.3, imgsz=960, verbose=False, device=device
    )
    for i, res in enumerate(stream):
        if i >= n:
            break
        cands = _candidates(res, court)
        for pid, c in _assign(cands, court, prev_foot).items():
            foot[pid][i], bbox[pid][i], wrists[pid][i] = c["foot"], c["bbox"], c["wrists"]
            prev_foot[pid] = c["foot_m"]
        if i % 20 == 0:
            progress(i / max(n, 1))
    progress(1.0)
    return {p: PlayerTrack(p, foot[p], bbox[p], wrists[p]) for p in PLAYER_IDS}


def _candidates(res, court: Court) -> list[dict]:
    """Mọi người có chân nằm trong (sân + biên 1m)."""
    out: list[dict] = []
    if res.boxes is None or len(res.boxes) == 0:
        return out
    boxes = res.boxes.xyxy.cpu().numpy()
    kps = res.keypoints.data.cpu().numpy() if res.keypoints is not None else None  # (M,17,3)
    for j, b in enumerate(boxes):
        k = kps[j] if kps is not None else None
        ankles = []
        if k is not None:
            for a in (L_ANKLE, R_ANKLE):
                if k[a, 2] >= KP_CONF:
                    ankles.append(k[a, :2])
        foot_px = np.mean(ankles, axis=0) if ankles else np.array([(b[0] + b[2]) / 2, b[3]])
        if not court.contains_px(foot_px, margin_m=1.0):
            continue
        wr = np.full((2, 2), np.nan)
        if k is not None:
            for s, w in enumerate((L_WRIST, R_WRIST)):
                if k[w, 2] >= KP_CONF:
                    wr[s] = k[w, :2]
        out.append(
            {
                "foot": foot_px,
                "foot_m": court.to_court([foot_px])[0],
                "bbox": b.astype(float),
                "wrists": wr,
                "area": float((b[2] - b[0]) * (b[3] - b[1])),
            }
        )
    return out


def _assign(cands: list[dict], court: Court, prev: dict[str, np.ndarray | None]) -> dict[str, dict]:
    """Mỗi nửa sân chọn 1 người: gần vị trí frame trước nhất, nếu chưa có thì bbox lớn nhất."""
    net_y = config.NET_Y
    sides = {
        "P1": [c for c in cands if c["foot_m"][1] >= net_y],  # nửa gần camera
        "P2": [c for c in cands if c["foot_m"][1] < net_y],  # nửa xa camera
    }
    chosen: dict[str, dict] = {}
    for pid, group in sides.items():
        if not group:
            continue
        p = prev.get(pid)
        if p is not None:
            best = min(group, key=lambda c: float(np.hypot(*(c["foot_m"] - p))))
            if float(np.hypot(*(best["foot_m"] - p))) <= 3.0:  # người không thể dịch >3m/frame
                chosen[pid] = best
                continue
        chosen[pid] = max(group, key=lambda c: c["area"])
    return chosen


def mock_players(sc) -> dict[str, PlayerTrack]:
    return sc.players
