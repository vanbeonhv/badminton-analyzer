"""Thống kê từng người chơi: hàm thuần từ tracks + shots (chạy lại được khi người dùng sửa cú đánh).

Mọi số liệu là ƯỚC LƯỢNG từ một camera. Slot không có dữ liệu cho 0 ở mọi số liệu (không NaN/None),
để JSON luôn hợp lệ và giao diện không phải xử lý ngoại lệ.
"""
from __future__ import annotations

import numpy as np

from .. import config
from ..pipeline.events import player_distance_m, smooth_track_xy
from .params import AnalysisParams, to_frames
from .schema import Rally, Shot, SlotTrack
from .video_io import VideoMeta

HEATMAP_BINS = (12, 27)  # (theo chiều ngang sân, theo chiều dài sân), cùng quy ước pipeline đơn
SHOT_TYPES = ("serve", "smash", "lift", "drop", "net", "drive", "auto")
SMOOTH_WIN = 5

# MET theo tốc độ di chuyển trung bình khi đang chạy (m/s). Giá trị tham chiếu từ Compendium of Physical
# Activities (Ainsworth và cộng sự, 2011): đi bộ ~3 mph = 3,5 (mã 17190); cầu lông xã giao đơn/đôi = 5,5
# (mã 15030); cầu lông thi đấu = 7,0 (mã 15040). Chưa đối chiếu lại bản gốc trong repo này nên coi là xấp xỉ.
MET_TABLE = ((0.7, 3.5), (1.5, 5.5), (float("inf"), 7.0))  # (tốc độ tối đa của bậc, MET)
NOTE = ("Quãng đường, tốc độ cầu và calo là ước lượng từ một camera, không phải số đo chính xác. "
        "Calo = MET theo tốc độ di chuyển × cân nặng × thời gian có dữ liệu.")


def _met(avg_speed_ms: float) -> float:
    for top, met in MET_TABLE:
        if avg_speed_ms < top:
            return met
    return MET_TABLE[-1][1]


def _heatmap(foot_m: np.ndarray) -> list[list[int]]:
    ok = ~np.isnan(foot_m).any(axis=1)
    pts = foot_m[ok]
    pts = pts[(pts[:, 0] >= 0) & (pts[:, 0] <= config.COURT_W) & (pts[:, 1] >= 0) & (pts[:, 1] <= config.COURT_L)]
    if len(pts) == 0:
        return np.zeros(HEATMAP_BINS, dtype=int).tolist()
    heat, _, _ = np.histogram2d(pts[:, 0], pts[:, 1], bins=HEATMAP_BINS,
                                range=[[0, config.COURT_W], [0, config.COURT_L]])
    return heat.astype(int).tolist()


def compute_stats(
    tracks: dict[int, SlotTrack], shots: list[Shot], rallies: list[Rally], meta: VideoMeta,
    names: dict[int, str], weight_kg: dict[int, float] | float, p: AnalysisParams,
) -> dict:
    fps = meta.fps
    live = [s for s in shots if not s.deleted]
    players: dict[str, dict] = {}
    for slot in (1, 2, 3, 4):
        track = tracks.get(slot)
        foot = track.foot_m if track is not None else np.full((0, 2), np.nan)
        smooth = smooth_track_xy(foot, to_frames(p.max_gap_s, fps), SMOOTH_WIN) if len(foot) else foot
        dist, avg_v = player_distance_m(smooth, fps, p.max_player_speed_ms / fps) if len(foot) > 1 else (0.0, 0.0)
        tracked_h = float((~np.isnan(foot).any(axis=1)).sum()) / fps / 3600.0 if len(foot) else 0.0
        kg = weight_kg.get(slot, p.default_weight_kg) if isinstance(weight_kg, dict) else float(weight_kg)
        mine = [s for s in live if s.player == slot]
        speeds = [s.speed_kmh for s in mine if s.speed_kmh]
        by_type = {t: 0 for t in SHOT_TYPES}
        for s in mine:
            by_type[s.type] = by_type.get(s.type, 0) + 1
        players[str(slot)] = {
            "name": names.get(slot) or f"Người chơi {slot}",
            "shots": len(mine),
            "shots_by_type": by_type,
            "distance_m": round(dist, 1),
            "avg_move_speed_ms": round(avg_v, 2),
            "calories_kcal": round(_met(avg_v) * kg * tracked_h, 1) if tracked_h > 0 else 0,
            "max_shot_speed_kmh": max(speeds) if speeds else 0,
            "avg_shot_speed_kmh": round(float(np.mean(speeds)), 1) if speeds else 0,
            "heatmap": _heatmap(foot) if len(foot) else np.zeros(HEATMAP_BINS, dtype=int).tolist(),
        }
    live_ids = {s.id for s in live}
    return {
        "players": players,
        "rallies": [
            {"rally": r.id, "start_s": round(r.start_frame / fps, 2), "end_s": round(r.end_frame / fps, 2),
             "shots": sum(1 for i in r.shot_ids if i in live_ids)}
            for r in rallies
        ],
        "total_shots": len(live),
        "heatmap_bins": list(HEATMAP_BINS),
        "note": NOTE,
    }
