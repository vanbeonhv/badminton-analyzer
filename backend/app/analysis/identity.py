"""Gán danh tính cho 4 người chơi (slot 1..4) qua các frame.

Slot 1, 2 ở nửa sân GẦN camera, slot 3, 4 ở nửa BÊN KIA lưới. Trong đánh đôi người chơi không băng
qua lưới, nên nửa sân là tín hiệu ổn định nhất. Trong cùng một nửa, hai slot được gán bằng thuật toán
Hungarian với chi phí = khoảng cách trên sân (m) + appearance_weight_m * khoảng cách L1 của ngoại hình
(màu áo). Vị trí trước-sau/trái-phải của hai người cùng nửa thay đổi liên tục nên KHÔNG dùng để gán.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment

from .. import config
from ..pipeline.geometry import Court
from .params import AnalysisParams
from .person_detector import KP_CONF, PersonDetection, filter_on_court, foot_point
from .schema import SlotTrack

BIG = 1e6
MAX_REACH_M = 15.0
APP_EMA = 0.1
SWAP_MARGIN_M = 1.0  # đổi chỗ hai người mà chi phí chỉ tăng chưa tới mức này = không phân biệt nổi
_HALVES = ((True, (1, 2)), (False, (3, 4)))


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def assign_slots(
    frames_dets: list[list[PersonDetection]], court: Court, fps: float, p: AnalysisParams
) -> dict[int, SlotTrack]:
    n = len(frames_dets)
    net_y = config.NET_Y
    out = {
        s: SlotTrack(s, s in (1, 2), np.full((n, 4), np.nan), np.full((n, 2), np.nan), np.full((n, 2), np.nan),
                     np.full((n, 2, 2), np.nan), np.zeros(n), np.zeros(n, dtype=bool))
        for s in (1, 2, 3, 4)
    }
    state = {s: {"foot": None, "app": None, "last": -1} for s in out}

    for i, all_dets in enumerate(frames_dets):
        dets = filter_on_court(all_dets, court, p.court_margin_m, p.court_back_margin_m)
        if not dets:
            continue
        feet_px = np.array([foot_point(d) for d in dets])
        feet_m = court.to_court(feet_px)
        for near, slots in _HALVES:
            idx = [j for j in range(len(dets)) if (feet_m[j, 1] >= net_y) == near]
            if not idx:
                continue

            def cost(s: int, j: int) -> float:
                st = state[s]
                gap_s = max(i - st["last"], 1) / fps
                d = float(np.hypot(*(feet_m[j] - st["foot"])))
                if d > min(gap_s * p.max_player_speed_ms, MAX_REACH_M) + 1.0:
                    return BIG
                return d + p.appearance_weight_m * float(np.abs(st["app"] - dets[j].appearance).sum())

            known = [s for s in slots if state[s]["foot"] is not None]
            fresh = [s for s in slots if state[s]["foot"] is None]
            pairs: dict[int, int] = {}
            free = list(idx)
            if known and free:
                c = np.array([[cost(s, j) for j in free] for s in known])
                for a, b in zip(*linear_sum_assignment(c)):
                    if c[a, b] < BIG:
                        pairs[known[a]] = free[b]
                free = [j for j in free if j not in pairs.values()]
            # Nửa sân chỉ có 2 người của đội đó (người ngoài sân đã bị lọc): slot quen nào chưa ghép được thì nhận
            # người còn lại gần nhất, dù vượt cổng tốc độ (bật nhảy làm điểm chân trên ảnh vọt đi vài mét).
            forced: set[int] = set()
            for s in known:
                if s not in pairs and free:
                    j = min(free, key=lambda j: float(np.hypot(*(feet_m[j] - state[s]["foot"]))))
                    pairs[s] = j
                    forced.add(s)
                    free.remove(j)
            free.sort(key=lambda j: feet_px[j][0])  # slot chưa có chỗ: gán trái -> phải
            pairs.update(zip(fresh, free))

            ambiguous = False
            if len(pairs) == 2:
                (sa, ja), (sb, jb) = pairs.items()
                ambiguous = _iou(dets[ja].bbox, dets[jb].bbox) >= p.ambiguous_iou
                if not ambiguous and sa in known and sb in known:
                    keep, swap = cost(sa, ja) + cost(sb, jb), cost(sa, jb) + cost(sb, ja)
                    ambiguous = swap - keep < SWAP_MARGIN_M
            for s, j in pairs.items():
                amb = ambiguous or s in forced
                d, t = dets[j], out[s]
                t.bbox[i], t.foot_px[i], t.foot_m[i] = d.bbox, feet_px[j], feet_m[j]
                for w, kp in enumerate((9, 10)):
                    if d.keypoints[kp, 2] >= KP_CONF:
                        t.wrists[i, w] = d.keypoints[kp, :2]
                t.ambiguous[i] = amb
                t.conf[i] = 0.5 if amb else 1.0
                st = state[s]
                if st["app"] is None:
                    st["app"] = d.appearance.copy()
                elif not amb:
                    st["app"] = (1 - APP_EMA) * st["app"] + APP_EMA * d.appearance
                st["foot"], st["last"] = feet_m[j], i
    return out
