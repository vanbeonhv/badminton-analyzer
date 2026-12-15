"""Phân loại cú đánh bằng luật trên đặc trưng quỹ đạo cầu và vị trí người đánh (không dùng mô hình học).

Toàn bộ tốc độ/quãng đường là xấp xỉ trên mặt sân (bỏ độ cao), nên chỉ đủ để tách các lớp cú rõ rệt;
điểm mơ hồ trả về "auto" để người dùng chọn tay trong màn sửa cú.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np

from .. import config
from ..pipeline.geometry import Court
from .params import AnalysisParams, to_frames
from .schema import Shot, ShotType, ShuttleData, SlotTrack
from .video_io import VideoMeta

DESCENT_WIN_S = 0.1


@dataclass(frozen=True)
class ShotFeatures:
    first_in_rally: bool
    hitter_dist_from_net_m: float
    flight_time_s: float | None
    ground_dist_m: float | None
    mean_speed_ms: float | None
    apex_rise_ratio: float | None
    initial_descent: bool | None


def _apex_rise_ratio(shuttle: ShuttleData, f0: int, f1: int) -> float | None:
    idx = [i for i in range(f0, min(f1, len(shuttle.x) - 1) + 1) if shuttle.visible[i]]
    if len(idx) < 3:
        return None
    pts = np.array([[shuttle.x[i], shuttle.y[i]] for i in idx])
    chord = pts[-1] - pts[0]
    length = float(np.hypot(*chord))
    if length < 1.0:
        return None
    normal = np.array([-chord[1], chord[0]]) / length
    if normal[1] > 0:  # hướng "lên" trong ảnh là y giảm
        normal = -normal
    return float(max(0.0, np.max((pts - pts[0]) @ normal))) / length


def _initial_descent(shuttle: ShuttleData, f: int, fps: float) -> bool | None:
    k = to_frames(DESCENT_WIN_S, fps, minimum=2)
    idx = [i for i in range(f + 1, min(f + k, len(shuttle.y) - 1) + 1) if shuttle.visible[i]]
    if not idx or not shuttle.visible[f]:
        return None
    return bool(np.mean([shuttle.y[i] for i in idx]) > shuttle.y[f])


def compute_features(
    shot: Shot, next_shot: Shot | None, shuttle: ShuttleData, tracks: dict[int, SlotTrack],
    court: Court, meta: VideoMeta, *, first_in_rally: bool = False,
) -> ShotFeatures:
    del court  # toạ độ sân đã nằm trong SlotTrack.foot_m
    foot = tracks[shot.player].foot_m[shot.frame]
    dist_net = abs(float(foot[1]) - config.NET_Y) if not np.isnan(foot).any() else math.nan
    flight = ground = speed = apex = None
    if next_shot is not None and next_shot.frame > shot.frame:
        flight = next_shot.t - shot.t
        other = tracks[next_shot.player].foot_m[next_shot.frame]
        if not np.isnan(foot).any() and not np.isnan(other).any() and flight > 0:
            ground = float(np.hypot(*(other - foot)))
            speed = ground / flight
        apex = _apex_rise_ratio(shuttle, shot.frame, next_shot.frame)
    return ShotFeatures(first_in_rally, dist_net, flight, ground, speed, apex,
                        _initial_descent(shuttle, shot.frame, meta.fps))


def _ok(v) -> bool:
    return v is not None and not (isinstance(v, float) and math.isnan(v))


def _ge(v, t: float) -> float:
    return 0.5 + min(0.5, (v - t) / t) if _ok(v) and v >= t else 0.0


def _gt(v, t: float) -> float:
    return 0.5 + min(0.5, (v - t) / t) if _ok(v) and v > t else 0.0


def _le(v, t: float) -> float:
    return 0.5 + min(0.5, (t - v) / t) if _ok(v) and v <= t else 0.0


def classify_shot(f: ShotFeatures, p: AnalysisParams) -> tuple[ShotType, float]:
    """Trả (loại, độ tin cậy). Độ tin cậy = 0.5 đúng ngưỡng, tăng tới 1.0 theo mức vượt ngưỡng."""
    descent, flat_ok = f.initial_descent is True, f.initial_descent is False
    rules: list[tuple[ShotType, float]] = [
        ("serve", 0.9 if f.first_in_rally else 0.0),
        ("smash", min(_ge(f.mean_speed_ms, p.smash_min_speed_ms), _gt(f.hitter_dist_from_net_m, p.net_max_dist_m))
         if descent else 0.0),
        ("net", min(_le(f.hitter_dist_from_net_m, p.net_max_dist_m), _le(f.ground_dist_m, p.short_ground_dist_m),
                    _le(f.apex_rise_ratio, p.low_apex))),
        ("drop", min(_le(f.hitter_dist_from_net_m, p.net_max_dist_m), _le(f.ground_dist_m, p.short_ground_dist_m),
                     _gt(f.apex_rise_ratio, p.low_apex))),
        ("lift", min(_ge(f.flight_time_s, p.lift_min_flight_s), _ge(f.apex_rise_ratio, p.high_apex))),
        ("drive", min(_ge(f.mean_speed_ms, p.drive_min_speed_ms), _le(f.apex_rise_ratio, p.low_apex))
         if flat_ok else 0.0),
    ]
    for typ, conf in rules:
        if conf > 0:
            return (typ, conf) if conf >= p.type_min_conf else ("auto", conf)
    return "auto", 0.0


def apply_types(
    shots: list[Shot], shuttle: ShuttleData, tracks: dict[int, SlotTrack], court: Court, meta: VideoMeta,
    p: AnalysisParams,
) -> list[Shot]:
    """Ghi `type` cho mọi cú chưa xoá. Cú người dùng đã sửa tay (source="manual") được giữ nguyên."""
    live = [s for s in shots if not s.deleted]
    nxt = {a.id: b for a, b in zip(live, live[1:]) if a.rally == b.rally}
    firsts = {s.id for i, s in enumerate(live) if i == 0 or live[i - 1].rally != s.rally}
    out = []
    for s in shots:
        if s.deleted or s.source == "manual":
            out.append(s)
            continue
        feats = compute_features(s, nxt.get(s.id), shuttle, tracks, court, meta, first_in_rally=s.id in firsts)
        out.append(dataclasses.replace(s, type=classify_shot(feats, p)[0]))
    return out
