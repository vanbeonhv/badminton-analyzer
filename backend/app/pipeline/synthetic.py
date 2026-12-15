"""Cảnh giả lập (có đáp án đúng) để test pipeline khi không có GPU/model.

Dùng cho BW_MOCK=1 và cho unit test: sinh video giả + vị trí cầu/người khớp với video.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from ..config import COURT_L, COURT_W
from .geometry import Court
from .types import PlayerTrack, ShuttleTrack, VideoInfo

W, H, FPS = 1280, 720, 30.0
# Góc sân trong ảnh: xa-trái, xa-phải, gần-phải, gần-trái
SYN_CORNERS = [[430, 170], [850, 170], [1090, 650], [190, 650]]

# Thời điểm đánh cầu thật (giây) theo từng pha cầu; người đánh xen kẽ P1/P2
RALLIES_T = [
    [0.6, 1.5, 2.4, 3.3, 4.2, 5.1, 6.0],
    [10.0, 10.9, 11.8, 12.7, 13.6],
]
DURATION_S = 16.0


@dataclass
class Scenario:
    court: Court
    info: VideoInfo
    players: dict[str, PlayerTrack]
    shuttle: ShuttleTrack
    true_hits: list[tuple[int, str]]  # (frame, pid)


def _player_pos_m(pid: str, t: float) -> np.ndarray:
    """Vị trí chân (mét) — di chuyển mượt quanh vị trí cơ sở."""
    if pid == "P1":
        return np.array([3.05 + 1.2 * np.sin(0.9 * t), 10.4 + 1.0 * np.sin(0.7 * t + 1)])
    return np.array([3.05 + 1.1 * np.sin(0.8 * t + 2), 3.0 + 0.9 * np.sin(0.6 * t)])


def _height_scale(court: Court, ground_m: np.ndarray) -> float:
    """Số pixel cho 1 mét theo chiều cao tại điểm đó trên sân (xấp xỉ)."""
    p0 = court.to_px([ground_m])[0]
    p1 = court.to_px([ground_m + np.array([0.0, 1.0])])[0]
    return float(abs(p1[1] - p0[1])) * 1.7


def build_scenario() -> Scenario:
    court = Court(np.array(SYN_CORNERS, dtype=np.float32))
    n = int(DURATION_S * FPS)
    ts = np.arange(n) / FPS

    # --- người chơi ---
    pm = {pid: np.array([_player_pos_m(pid, t) for t in ts]) for pid in ("P1", "P2")}
    hits_flat: list[tuple[float, str]] = []
    for r in RALLIES_T:
        for i, t in enumerate(r):
            hits_flat.append((t, "P1" if i % 2 == 0 else "P2"))

    # --- cầu: bay parabol giữa các lần đánh trong cùng pha cầu ---
    sx = np.full(n, np.nan)
    sy = np.full(n, np.nan)
    vis = np.zeros(n, dtype=bool)
    shuttle_hit_px: dict[int, np.ndarray] = {}
    for r in RALLIES_T:
        for i in range(len(r) - 1):
            t0, t1 = r[i], r[i + 1]
            who0 = "P1" if i % 2 == 0 else "P2"
            who1 = "P2" if who0 == "P1" else "P1"
            f0, f1 = int(round(t0 * FPS)), int(round(t1 * FPS))
            a = pm[who0][f0]
            b = pm[who1][f1]
            for f in range(f0, f1 + 1):
                s = (f - f0) / max(f1 - f0, 1)
                g = a + (b - a) * s
                hm = 1.6 + 2.2 * 4 * s * (1 - s)  # độ cao (m)
                px = court.to_px([g])[0]
                px[1] -= hm * _height_scale(court, g)
                sx[f], sy[f], vis[f] = px[0], px[1], True
    for r in RALLIES_T:  # người cuối cùng đánh: cầu rơi xuống sân sau cú cuối (ngắn)
        t_last = r[-1]
        f_last = int(round(t_last * FPS))
        who = "P1" if (len(r) - 1) % 2 == 0 else "P2"
        a = pm[who][f_last]
        tgt = np.array([3.0, 3.0 if who == "P1" else 10.4])
        for k in range(1, 16):
            f = f_last + k
            s = k / 15
            g = a + (tgt - a) * s
            hm = 1.6 * (1 - s)
            px = court.to_px([g])[0]
            px[1] -= hm * _height_scale(court, g)
            sx[f], sy[f], vis[f] = px[0], px[1], True

    # --- người chơi trong ảnh ---
    players: dict[str, PlayerTrack] = {}
    true_hits = [(int(round(t * FPS)), pid) for t, pid in hits_flat]
    hit_frames = {pid: [f for f, p in true_hits if p == pid] for pid in ("P1", "P2")}
    for pid in ("P1", "P2"):
        foot = court.to_px(pm[pid])
        hs = np.array([_height_scale(court, pm[pid][i]) for i in range(n)])
        top = foot.copy()
        top[:, 1] -= 1.75 * hs / 1.7  # người cao ~1.75m
        bbox = np.stack([foot[:, 0] - 0.22 * hs, top[:, 1], foot[:, 0] + 0.22 * hs, foot[:, 1]], 1)
        wr = np.zeros((n, 2, 2))
        for i in range(n):
            body = np.array([foot[i, 0] + 0.2 * hs[i], foot[i, 1] - 1.0 * hs[i] / 1.7])
            wr[i, 0] = body - [0.25 * hs[i], 0]
            wr[i, 1] = body
            near = [abs(i - f) for f in hit_frames[pid]]
            if near and min(near) <= 3 and vis[i]:
                wr[i, 1] = [sx[i] - 3, sy[i] + 6]  # vợt chạm cầu: cổ tay gần cầu
        players[pid] = PlayerTrack(pid, foot, bbox, wr)

    info = VideoInfo(W, H, FPS, n)
    return Scenario(court, info, players, ShuttleTrack(sx, sy, vis), true_hits)


def write_video(path: Path, sc: Scenario | None = None) -> Scenario:
    """Vẽ video giả (sân + người + cầu) ra file mp4 để dùng trong test."""
    sc = sc or build_scenario()
    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    court_px = sc.court.to_px(
        [[0, 0], [COURT_W, 0], [COURT_W, COURT_L], [0, COURT_L]]
    ).astype(np.int32)
    net = sc.court.to_px([[0, COURT_L / 2], [COURT_W, COURT_L / 2]]).astype(np.int32)
    for i in range(sc.info.n_frames):
        img = np.full((H, W, 3), (70, 110, 70), np.uint8)
        cv2.fillPoly(img, [court_px], (60, 90, 150))
        cv2.polylines(img, [court_px], True, (255, 255, 255), 3)
        cv2.line(img, tuple(net[0]), tuple(net[1]), (240, 240, 240), 4)
        for pid, col in (("P1", (40, 40, 220)), ("P2", (220, 120, 40))):
            b = sc.players[pid].bbox[i].astype(int)
            cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), col, -1)
        if sc.shuttle.vis[i]:
            cv2.circle(img, (int(sc.shuttle.x[i]), int(sc.shuttle.y[i])), 6, (255, 255, 255), -1)
        vw.write(img)
    vw.release()
    return sc
