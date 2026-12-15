"""Phát hiện cú đánh, người đánh, pha cầu, tốc độ cầu ước lượng và thống kê.

Ý tưởng chính (đánh đơn, camera cố định sau biên cuối):
  - Cầu đổi hướng đột ngột khi bị vợt chạm -> đỉnh của "độ thay đổi vận tốc".
  - Chỉ nhận đỉnh đó là cú đánh nếu cổ tay của một người chơi nằm gần cầu.
  - Tốc độ ước lượng = khoảng cách mặt sân giữa hai người đánh liên tiếp / thời gian.
    Đây là TRUNG BÌNH và là cận dưới (bỏ qua đường cong/độ cao), không phải tốc độ đỉnh.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from .. import config
from .geometry import Court
from .types import PLAYER_IDS, Analysis, Hit, PlayerTrack, Rally, ShuttleTrack, VideoInfo


@dataclass
class Params:
    max_gap_frames: int = 5  # nội suy chỗ mất cầu ngắn hơn ngưỡng này
    vel_window: int = 3  # số frame để lấy vận tốc vào/ra
    change_thr: float = 0.0035  # độ đổi vận tốc tối thiểu (tỉ lệ theo đường chéo ảnh / frame)
    min_gap_s: float = 0.35  # hai cú đánh gần nhau hơn mức này bị gộp
    reach_ratio: float = 0.75  # cổ tay phải cách cầu < reach_ratio * chiều cao người
    rally_gap_s: float = 2.5  # khoảng lặng giữa hai cú > mức này = pha cầu mới
    min_speed_kmh: float = 5.0
    max_speed_kmh: float = 400.0
    max_step_m: float = 0.8  # bước nhảy tối đa của người giữa 2 frame (lọc nhiễu)


def _interp_gaps(arr: np.ndarray, max_gap: int) -> np.ndarray:
    """Nội suy tuyến tính NaN nếu khoảng trống <= max_gap; giữ NaN nếu dài hơn."""
    out = arr.copy()
    n = len(arr)
    valid = ~np.isnan(arr)
    idx = np.flatnonzero(valid)
    if len(idx) < 2:
        return out
    for a, b in zip(idx[:-1], idx[1:]):
        if 1 < b - a <= max_gap + 1:
            out[a : b + 1] = np.linspace(arr[a], arr[b], b - a + 1)
    return out


def smooth_track_xy(xy: np.ndarray, max_gap: int, win: int) -> np.ndarray:
    out = np.stack([_interp_gaps(xy[:, 0], max_gap), _interp_gaps(xy[:, 1], max_gap)], 1)
    for c in range(2):
        col = out[:, c]
        m = ~np.isnan(col)
        if m.sum() > win:
            filled = np.where(m, col, np.nanmean(col))
            sm = uniform_filter1d(filled, size=win, mode="nearest")
            out[m, c] = sm[m]
    return out


def detect_hits(
    info: VideoInfo,
    shuttle: ShuttleTrack,
    players: dict[str, PlayerTrack],
    court: Court,
    p: Params,
) -> list[Hit]:
    n = info.n_frames
    diag = float(np.hypot(info.width, info.height))
    sh = np.stack([np.where(shuttle.vis, shuttle.x, np.nan), np.where(shuttle.vis, shuttle.y, np.nan)], 1)
    sh = smooth_track_xy(sh, p.max_gap_frames, 3)
    k = p.vel_window

    change = np.zeros(n)
    for i in range(k, n - k):
        a, b, c = sh[i - k], sh[i], sh[i + k]
        if np.isnan(a).any() or np.isnan(b).any() or np.isnan(c).any():
            continue
        v_in = (b - a) / k
        v_out = (c - b) / k
        change[i] = float(np.hypot(*(v_out - v_in))) / diag
    min_gap = max(int(p.min_gap_s * info.fps), 1)
    peaks, _ = find_peaks(change, height=p.change_thr, distance=min_gap)

    hits: list[Hit] = []
    for f in peaks:
        who = _attribute_hitter(int(f), sh, players, p.reach_ratio)
        if who is None:
            continue
        pid, f_best = who
        foot_px = players[pid].foot_px[f_best]
        if np.isnan(foot_px).any():
            continue
        court_m = court.to_court([foot_px])[0]
        hits.append(
            Hit(
                frame=f_best, time_s=f_best / info.fps, player=pid, rally=0, shot_no=0,
                shuttle_px=(float(sh[f_best, 0]), float(sh[f_best, 1])) if not np.isnan(sh[f_best]).any() else (float(sh[f, 0]), float(sh[f, 1])),
                court_m=(float(court_m[0]), float(court_m[1])),
            )
        )
        hits[-1].score = float(change[f])  # type: ignore[attr-defined]

    # gộp các cú liên tiếp cùng một người đánh trong 0.6s (nhiễu), giữ cú có score cao hơn
    merged: list[Hit] = []
    for h in sorted(hits, key=lambda x: x.frame):
        if merged and merged[-1].player == h.player and h.time_s - merged[-1].time_s < 0.6:
            if getattr(h, "score", 0) > getattr(merged[-1], "score", 0):
                merged[-1] = h
            continue
        merged.append(h)
    return merged


def _attribute_hitter(f: int, sh: np.ndarray, players: dict[str, PlayerTrack], reach_ratio: float):
    """Tìm người có cổ tay gần cầu nhất trong ±2 frame quanh f. Trả (pid, frame) hoặc None."""
    best = None
    best_ratio = 1e9
    n = len(sh)
    for ff in range(max(f - 2, 0), min(f + 3, n)):
        if np.isnan(sh[ff]).any():
            continue
        for pid, tr in players.items():
            bb = tr.bbox[ff]
            if np.isnan(bb).any():
                continue
            height = float(bb[3] - bb[1])
            if height <= 1:
                continue
            wr = tr.wrists[ff]
            pts = wr[~np.isnan(wr).any(axis=1)]
            if len(pts) == 0:  # không có cổ tay -> dùng tâm nửa trên của bbox
                pts = np.array([[(bb[0] + bb[2]) / 2, bb[1] + 0.3 * height]])
            d = float(np.min(np.hypot(*(pts - sh[ff]).T)))
            ratio = d / height
            if ratio < best_ratio:
                best_ratio, best = ratio, (pid, ff)
    if best is not None and best_ratio <= reach_ratio:
        return best
    return None


def group_rallies(hits: list[Hit], fps: float, p: Params) -> list[Rally]:
    rallies: list[Rally] = []
    cur = 0
    for i, h in enumerate(hits):
        if i == 0 or (h.time_s - hits[i - 1].time_s) > p.rally_gap_s:
            cur += 1
            shot = 0
        shot += 1
        h.rally, h.shot_no = cur, shot
    for r in sorted({h.rally for h in hits}):
        hs = [h for h in hits if h.rally == r]
        rallies.append(Rally(r, hs[0].frame, hs[-1].frame, len(hs)))
    return rallies


def estimate_speeds(hits: list[Hit], p: Params) -> None:
    for a, b in zip(hits[:-1], hits[1:]):
        if a.rally != b.rally or a.player == b.player:
            continue
        dt = b.time_s - a.time_s
        if dt < 0.1:
            continue
        d = float(np.hypot(b.court_m[0] - a.court_m[0], b.court_m[1] - a.court_m[1]))
        kmh = d / dt * 3.6
        if p.min_speed_kmh <= kmh <= p.max_speed_kmh:
            a.speed_kmh = round(kmh, 1)


def player_distance_m(pos_m: np.ndarray, fps: float, max_step: float) -> tuple[float, float]:
    """(tổng quãng đường mét, tốc độ di chuyển trung bình m/s khi đang chạy)."""
    steps = np.hypot(np.diff(pos_m[:, 0]), np.diff(pos_m[:, 1]))
    steps = steps[~np.isnan(steps)]
    steps = steps[steps <= max_step]
    total = float(steps.sum())
    moving = steps[steps > 0.02]  # bỏ nhiễu đứng yên
    avg = float(moving.mean() * fps) if len(moving) else 0.0
    return total, avg


def analyze(
    info: VideoInfo,
    court: Court,
    names: dict[str, str],
    shuttle: ShuttleTrack,
    players: dict[str, PlayerTrack],
    params: Params | None = None,
) -> Analysis:
    p = params or Params()
    an = Analysis(info=info, names=names)

    for pid in PLAYER_IDS:
        pos = court.to_court(players[pid].foot_px.reshape(-1, 2))
        pos = np.where(np.isnan(players[pid].foot_px), np.nan, pos)
        an.players_court[pid] = smooth_track_xy(pos, 10, 5)

    an.hits = detect_hits(info, shuttle, players, court, p)
    an.rallies = group_rallies(an.hits, info.fps, p)
    estimate_speeds(an.hits, p)

    stats: dict = {"players": {}, "rallies": [], "heatmap_bins": [12, 27]}
    for pid in PLAYER_IDS:
        pos = an.players_court[pid]
        dist, avg_v = player_distance_m(pos, info.fps, p.max_step_m)
        mine = [h for h in an.hits if h.player == pid]
        speeds = [h.speed_kmh for h in mine if h.speed_kmh]
        valid = pos[~np.isnan(pos).any(axis=1)]
        valid = valid[(valid[:, 0] >= 0) & (valid[:, 0] <= config.COURT_W) & (valid[:, 1] >= 0) & (valid[:, 1] <= config.COURT_L)]
        heat, _, _ = np.histogram2d(
            valid[:, 0], valid[:, 1], bins=(12, 27), range=[[0, config.COURT_W], [0, config.COURT_L]]
        ) if len(valid) else (np.zeros((12, 27)), None, None)
        stats["players"][pid] = {
            "name": names.get(pid, pid),
            "shots": len(mine),
            "distance_m": round(dist, 1),
            "avg_move_speed_ms": round(avg_v, 2),
            "max_shot_speed_kmh": max(speeds) if speeds else None,
            "avg_shot_speed_kmh": round(float(np.mean(speeds)), 1) if speeds else None,
            "heatmap": heat.astype(int).tolist(),
        }
    stats["rallies"] = [
        {"rally": r.rally, "start_s": round(r.start_frame / info.fps, 2), "end_s": round(r.end_frame / info.fps, 2), "shots": r.n_shots}
        for r in an.rallies
    ]
    stats["total_shots"] = len(an.hits)
    stats["speed_note"] = "Tốc độ là ước lượng trung bình giữa hai cú đánh (1 camera, không hiệu chuẩn), không phải tốc độ đỉnh."
    an.stats = stats
    return an
