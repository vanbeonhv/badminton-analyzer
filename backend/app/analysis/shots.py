"""Phát hiện cú đánh, người đánh (trong 4 slot), pha cầu và tốc độ cầu ước lượng. Mọi ngưỡng theo giây.

Ý tưởng: cầu đổi hướng đột ngột khi bị vợt chạm -> đỉnh của "độ đổi vận tốc"; chỉ nhận đỉnh đó là cú đánh
khi cổ tay một người chơi nằm gần cầu. Tốc độ = khoảng cách mặt sân giữa hai người đánh liên tiếp / thời gian:
TRUNG BÌNH và là cận dưới (bỏ qua độ cao, đường cong), không phải tốc độ đỉnh.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import find_peaks

from ..pipeline.events import smooth_track_xy
from ..pipeline.geometry import Court
from .params import AnalysisParams, to_frames
from .schema import Rally, Shot, ShuttleData, SlotTrack
from .video_io import VideoMeta

SMOOTH_WIN = 3
ATTRIB_WINDOW_S = 0.067  # tìm người đánh trong khoảng này quanh đỉnh (2 frame ở 30 fps)


def _prepare(xy: np.ndarray, max_gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Nội suy khoảng trống ngắn rồi làm mượt. Trả (đã làm mượt, đã nội suy chưa làm mượt).

    smooth_track_xy (pipeline cũ) điền NaN bằng trung bình toàn đoạn trước khi lọc, nên frame cuối mỗi
    đoạn cầu bị kéo lệch và giống một cú đổi hướng giả. Ở đây win=1 chỉ để nội suy; phần làm mượt dùng
    trung bình có chuẩn hoá theo mặt nạ, và frame đầu/cuối mỗi đoạn bị bỏ khỏi bản đã làm mượt (NaN):
    một cú đánh thật luôn có cầu ở cả hai phía, tối thiểu vel_window.
    """
    interp = smooth_track_xy(xy, max_gap, 1)
    ok = ~np.isnan(interp).any(axis=1)
    w = uniform_filter1d(ok.astype(float), size=SMOOTH_WIN, mode="nearest")
    smooth = interp.copy()
    for c in range(2):
        num = uniform_filter1d(np.where(ok, interp[:, c], 0.0), size=SMOOTH_WIN, mode="nearest")
        smooth[ok, c] = num[ok] / w[ok]
    inner = ok & np.r_[False, ok[:-1]] & np.r_[ok[1:], False]
    smooth[ok & ~inner] = np.nan
    return smooth, interp


def _reach(f: int, sh: np.ndarray, tracks: dict[int, SlotTrack], reach_ratio: float, win: int) -> dict[int, tuple[float, int]]:
    """Mỗi slot với tới cầu quanh f: {slot: (tỉ lệ khoảng cách cổ tay–cầu / chiều cao người, frame)}, chỉ slot <= reach_ratio."""
    out: dict[int, tuple[float, int]] = {}
    for ff in range(max(f - win, 0), min(f + win + 1, len(sh))):
        if np.isnan(sh[ff]).any():
            continue
        for slot, tr in tracks.items():
            if ff >= len(tr.bbox) or np.isnan(tr.bbox[ff]).any() or np.isnan(tr.foot_m[ff]).any():
                continue
            bb = tr.bbox[ff]
            height = float(bb[3] - bb[1])
            if height <= 1:
                continue
            wr = tr.wrists[ff]
            pts = wr[~np.isnan(wr).any(axis=1)]
            if len(pts) == 0:
                pts = np.array([[(bb[0] + bb[2]) / 2, bb[1] + 0.3 * height]])
            ratio = float(np.min(np.hypot(*(pts - sh[ff]).T))) / height
            if ratio <= reach_ratio and ratio < out.get(slot, (np.inf, 0))[0]:
                out[slot] = (ratio, ff)
    return out


def _choose_hitters(
    cands: list[tuple[int, dict[int, tuple[float, int]], float]], tracks: dict[int, SlotTrack], gap: int, penalty: float
) -> list[tuple[int, int, float]]:
    """Chọn người đánh cho cả pha cầu (Viterbi): tổng tỉ lệ với tới + `penalty` mỗi khi hai cú liền nhau cùng một bên.

    Hai bên luân phiên đánh, nên khi người hai đội chồng nhau sát lưới, luân phiên phân xử; phạt mềm để cú bị bỏ
    sót (hai cú thật liền nhau cùng bên) không lật các cú có bằng chứng rõ. Trả [(frame, slot, score)].
    """
    out: list[tuple[int, int, float]] = []
    i = 0
    while i < len(cands):
        j = i + 1
        while j < len(cands) and cands[j][0] - cands[j - 1][0] <= gap:
            j += 1
        group = cands[i:j]
        costs = [{s: r for s, (r, _) in opts.items()} for _, opts, _ in group]
        back: list[dict[int, int]] = [{}]
        acc = dict(costs[0])
        for c in costs[1:]:
            nxt, bk = {}, {}
            for s, r in c.items():
                prev = min(acc, key=lambda q: acc[q] + (penalty if tracks[q].near_side == tracks[s].near_side else 0.0))
                nxt[s] = acc[prev] + (penalty if tracks[prev].near_side == tracks[s].near_side else 0.0) + r
                bk[s] = prev
            acc = nxt
            back.append(bk)
        s = min(acc, key=acc.get)
        chosen = [s]
        for bk in reversed(back[1:]):
            s = bk[s]
            chosen.append(s)
        chosen.reverse()
        for (_, opts, score), s in zip(group, chosen):
            out.append((opts[s][1], s, score))
        i = j
    return out


def detect_shots(
    meta: VideoMeta, shuttle: ShuttleData, tracks: dict[int, SlotTrack], court: Court, p: AnalysisParams
) -> tuple[list[Shot], list[Rally]]:
    fps = meta.fps
    n = min(meta.n_frames, len(shuttle.x))
    k = to_frames(p.vel_window_s, fps)
    if n < 2 * k + 1 or not shuttle.visible[:n].any():
        return [], []

    diag = float(np.hypot(meta.width, meta.height))
    vis = shuttle.visible[:n]
    sh = np.stack([np.where(vis, shuttle.x[:n], np.nan), np.where(vis, shuttle.y[:n], np.nan)], axis=1)
    sh, interp = _prepare(sh, to_frames(p.max_gap_s, fps))

    change = np.zeros(n)
    a, b, c = sh[: n - 2 * k], sh[k: n - k], sh[2 * k:]
    delta = ((c - b) - (b - a)) / k
    dv = np.hypot(delta[:, 0], delta[:, 1])
    speed = np.maximum(np.hypot(*((c - b) / k).T), np.hypot(*((b - a) / k).T))
    rel = dv / np.maximum(speed, 1e-9)  # |Δv| / tốc độ (cùng đơn vị px/frame)
    # Cầu rơi sát camera cong theo phối cảnh nên có |Δv| lớn nhưng rel nhỏ; vợt chạm thì rel >= ~1.
    change[k: n - k] = np.nan_to_num(np.where(rel >= p.min_rel_change, dv / diag, 0.0))
    thr = p.change_thr_per_s / fps  # ngưỡng tính trên mỗi frame
    peaks, _ = find_peaks(change, height=thr, distance=to_frames(p.min_gap_s, fps))

    win = to_frames(ATTRIB_WINDOW_S, fps, minimum=2)
    pos = np.where(np.isnan(sh), interp, sh)  # vị trí cầu để gán người đánh (frame rìa dùng bản chưa làm mượt)
    cands: list[tuple[int, dict[int, tuple[float, int]], float]] = []  # (frame, {slot: (tỉ lệ, frame)}, score)
    for f in peaks:
        opts = _reach(int(f), pos, tracks, p.reach_ratio, win)
        if opts:
            cands.append((int(f), opts, float(change[f])))

    # Cú phát cầu: cầu chỉ xuất hiện từ lúc đánh nên không có đoạn "trước cú" để thấy đổi hướng.
    # Điểm bắt đầu một đoạn cầu mới, cách cú trước hơn rally_gap_s, mà có cổ tay sát cầu, là cú đầu pha cầu.
    ok = ~np.isnan(interp).any(axis=1)
    min_run = to_frames(p.min_gap_s, fps)
    peak_frames = sorted(c[0] for c in cands)
    for st in np.flatnonzero(ok & ~np.r_[False, ok[:-1]]):
        st = int(st)
        if st == 0 or not ok[st: st + min_run].all() or len(ok[st: st + min_run]) < min_run:
            continue  # clip bắt đầu giữa pha cầu, hoặc đoạn quá ngắn là nhiễu
        if any(0 <= st - f <= p.rally_gap_s * fps for f in peak_frames):
            continue
        opts = _reach(st, pos, tracks, p.reach_ratio, win)
        if opts:
            cands.append((st, opts, 0.0))

    cands.sort(key=lambda c: c[0])
    picked = _choose_hitters(cands, tracks, int(p.rally_gap_s * fps), p.alternation_penalty)

    merged: list[tuple[int, int, float]] = []
    merge_s = p.merge_same_player_s
    for cand in sorted(picked):
        if merged and merged[-1][1] == cand[1] and (cand[0] - merged[-1][0]) / fps < merge_s:
            if cand[2] > merged[-1][2]:
                merged[-1] = cand
            continue
        merged.append(cand)

    shots: list[Shot] = []
    rally = 0
    for i, (f, slot, _) in enumerate(merged):
        if i == 0 or (f - merged[i - 1][0]) / fps > p.rally_gap_s:
            rally += 1
        shots.append(Shot(id=i + 1, t=f / fps, frame=f, player=slot, type="auto", source="model",
                          deleted=False, speed_kmh=None, rally=rally))

    for sa, sb in zip(shots[:-1], shots[1:]):
        ta, tb = tracks[sa.player], tracks[sb.player]
        if sa.rally != sb.rally or ta.near_side == tb.near_side:
            continue
        dt = sb.t - sa.t
        d = float(np.hypot(*(tb.foot_m[sb.frame] - ta.foot_m[sa.frame])))
        if dt < 0.1 or np.isnan(d):
            continue
        kmh = d / dt * 3.6
        if p.min_speed_kmh <= kmh <= p.max_speed_kmh:
            sa.speed_kmh = round(kmh, 1)

    rallies = []
    for r in sorted({s.rally for s in shots}):
        rs = [s for s in shots if s.rally == r]
        rallies.append(Rally(r, rs[0].frame, rs[-1].frame, [s.id for s in rs]))
    return shots, rallies
