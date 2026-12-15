"""Dựng video kết quả cho đánh đôi: vệt cầu, nhãn 4 người chơi, bảng số liệu, thẻ cú đánh, bản đồ sân.

Dữ liệu phân tích ở pixel gốc (đã xoay); video được dựng ở độ phân giải xử lý (`meta.proc_size`, cạnh dài
<= 1280) nên mọi toạ độ nhân với `meta.scale`. Đọc lại video bằng `iter_frames` để khung khớp góc xoay.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .. import config
from ..pipeline.events import smooth_track_xy
from ..pipeline.render import _draw_texts, _minimap_base, _to_h264
from .params import AnalysisParams, to_frames
from .schema import CourtData, Rally, Shot, ShuttleData, SlotTrack
from .stats import SMOOTH_WIN
from .video_io import VideoMeta, iter_frames

SLOTS = (1, 2, 3, 4)
# BGR, cùng màu với giao diện (DoublesResults.tsx)
COL = {1: (60, 150, 255), 2: (80, 210, 255), 3: (230, 200, 60), 4: (255, 140, 150)}
SHUTTLE_COL = (80, 255, 255)
TYPE_VI = {"serve": "Giao cầu", "smash": "Đập", "lift": "Lốp", "drop": "Bỏ nhỏ", "net": "Lưới",
           "drive": "Tạt", "auto": "Chưa rõ"}


def cumulative_distance(track: SlotTrack, fps: float, p: AnalysisParams) -> np.ndarray:
    """Quãng đường cộng dồn theo frame (mét), cùng cách tính với stats.compute_stats để số cuối khớp nhau."""
    foot = track.foot_m
    if len(foot) < 2:
        return np.zeros(len(foot))
    smooth = smooth_track_xy(foot, to_frames(p.max_gap_s, fps), SMOOTH_WIN)
    steps = np.hypot(np.diff(smooth[:, 0]), np.diff(smooth[:, 1]))
    steps = np.where(np.isnan(steps) | (steps > p.max_player_speed_ms / fps), 0.0, steps)
    return np.concatenate([[0.0], np.cumsum(steps)])


def _ok(v: np.ndarray) -> bool:
    return not np.isnan(v).any()


def render_doubles(
    video: Path,
    meta: VideoMeta,
    court: CourtData,
    shuttle: ShuttleData,
    tracks: dict[int, SlotTrack],
    shots: list[Shot],
    rallies: list[Rally],
    names: dict[int, str],
    out_path: Path,
    progress: Callable[[float], None],
    params: AnalysisParams | None = None,
) -> None:
    p = params or AnalysisParams()
    W, H = meta.proc_size
    fps, s = meta.fps, meta.scale
    k = min(W, H) / 720.0  # cỡ chữ, nét vẽ theo độ phân giải
    lw = max(1, round(2 * k))

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.stem + ".raw.mp4")
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not vw.isOpened():
        raise RuntimeError("Không tạo được file video tạm để dựng")

    corners = (np.asarray(court.corners_px, float) * s).astype(np.int32).reshape(-1, 1, 2)
    mw, mh, pad = int(120 * k), int(264 * k), int(8 * k)
    base_map = _minimap_base(mw, mh, pad)
    sxm, sym = (mw - 2 * pad) / config.COURT_W, (mh - 2 * pad) / config.COURT_L

    live = sorted((x for x in shots if not x.deleted), key=lambda x: x.frame)
    shot_at: dict[int, list[Shot]] = {}
    for x in live:
        shot_at.setdefault(x.frame, []).append(x)
    rally_of = {r.id: r for r in rallies}
    cum = {slot: cumulative_distance(t, fps, p) for slot, t in tracks.items()}
    count = {slot: 0 for slot in SLOTS}
    shot_no_in_rally: dict[int, int] = {}
    last_hit: Shot | None = None
    last_no = 0
    trail = max(2, int(fps * 0.35))
    n = meta.n_frames

    def name(slot: int) -> str:
        return names.get(slot) or f"Người chơi {slot}"

    i = -1
    for i, frame in enumerate(iter_frames(video, meta)):
        for x in shot_at.get(i, ()):
            count[x.player] = count.get(x.player, 0) + 1
            shot_no_in_rally[x.rally] = shot_no_in_rally.get(x.rally, 0) + 1
            last_hit, last_no = x, shot_no_in_rally[x.rally]
        texts: list = []

        cv2.polylines(frame, [corners], True, (255, 255, 255), lw, cv2.LINE_AA)

        # vệt cầu: các điểm thấy được trong ~0,35 s gần nhất, nhỏ dần về quá khứ
        lo = max(0, i - trail)
        for j in range(lo, min(i + 1, len(shuttle.visible))):
            if shuttle.visible[j]:
                r = max(1, round((3 + 4 * (j - lo + 1) / (i - lo + 1)) * k))
                cv2.circle(frame, (int(shuttle.x[j] * s), int(shuttle.y[j] * s)), r, SHUTTLE_COL, -1, cv2.LINE_AA)

        mp = base_map.copy()
        for slot, t in tracks.items():
            col = COL.get(slot, (255, 255, 255))
            if i < len(t.foot_px) and _ok(t.foot_px[i]):
                fx, fy = t.foot_px[i] * s
                cv2.ellipse(frame, (int(fx), int(fy)), (int(26 * k), int(9 * k)), 0, 0, 360, col, max(2, lw),
                            cv2.LINE_AA)
            if i < len(t.bbox) and _ok(t.bbox[i]):
                x0, y0, x1, _ = t.bbox[i] * s
                texts.append((name(slot), (int((x0 + x1) / 2 - 30 * k), int(y0 - 26 * k)), int(18 * k), col))
            if i < len(t.foot_m) and _ok(t.foot_m[i]):
                cx, cy = int(pad + t.foot_m[i, 0] * sxm), int(pad + t.foot_m[i, 1] * sym)
                cv2.circle(mp, (cx, cy), max(2, int(5 * k)), col, -1, cv2.LINE_AA)
                cv2.circle(mp, (cx, cy), max(2, int(5 * k)), (255, 255, 255), 1, cv2.LINE_AA)

        # bản đồ sân góc phải dưới, hơi trong suốt
        x0, y0 = W - mw - int(12 * k), H - mh - int(12 * k)
        if x0 >= 0 and y0 >= 0:
            frame[y0:y0 + mh, x0:x0 + mw] = cv2.addWeighted(mp, 0.85, frame[y0:y0 + mh, x0:x0 + mw], 0.15, 0)

        # bảng số liệu góc trái trên: 4 người, số cú và quãng đường tới thời điểm hiện tại
        px0, py0, pw, row = int(12 * k), int(12 * k), int(250 * k), int(40 * k)
        ov = frame.copy()
        cv2.rectangle(ov, (px0, py0), (px0 + pw, py0 + row * 4 + int(10 * k)), (0, 0, 0), -1)
        frame = cv2.addWeighted(ov, 0.55, frame, 0.45, 0)
        for r, slot in enumerate(SLOTS):
            y = py0 + int(6 * k) + r * row
            d = cum.get(slot)
            dist = float(d[min(i, len(d) - 1)]) if d is not None and len(d) else 0.0
            texts.append((name(slot), (px0 + int(10 * k), y), int(17 * k), COL[slot]))
            texts.append((f"{count.get(slot, 0)} cú · {dist:.0f} m", (px0 + int(150 * k), y + int(2 * k)),
                          int(15 * k), (255, 255, 255)))

        # thẻ cú đánh gần nhất, hiện 2 giây
        if last_hit is not None and i - last_hit.frame < fps * 2.0:
            cx = W - int(270 * k)
            col = COL.get(last_hit.player, (255, 255, 255))
            texts.append((f"Pha {last_hit.rally} · cú {last_no}", (cx, int(12 * k)), int(15 * k), (210, 210, 210)))
            texts.append((name(last_hit.player), (cx, int(32 * k)), int(22 * k), col))
            line = TYPE_VI.get(last_hit.type, last_hit.type)
            if last_hit.speed_kmh:
                line += f" · ~{last_hit.speed_kmh:.0f} km/h"
            texts.append((line, (cx, int(62 * k)), int(18 * k), (255, 255, 255)))
            if i - last_hit.frame < fps * 0.4:  # nháy vòng tại chân người đánh
                t = tracks.get(last_hit.player)
                if t is not None and i < len(t.foot_px) and _ok(t.foot_px[i]):
                    fx, fy = t.foot_px[i] * s
                    cv2.circle(frame, (int(fx), int(fy)), int(40 * k), (255, 255, 255), lw, cv2.LINE_AA)
        elif last_hit is not None and last_hit.rally in rally_of and i <= rally_of[last_hit.rally].end_frame:
            texts.append((f"Pha {last_hit.rally}", (W - int(270 * k), int(12 * k)), int(15 * k), (210, 210, 210)))

        frame = _draw_texts(frame, texts)
        vw.write(frame)
        if i % 25 == 0:
            progress(0.9 * (i + 1) / max(n, 1))
    vw.release()
    if i < 0:
        tmp.unlink(missing_ok=True)
        raise ValueError("Không đọc được frame nào để dựng video")
    _to_h264(tmp, out_path)  # H.264 + faststart để phát trong trình duyệt
    tmp.unlink(missing_ok=True)
    progress(1.0)
