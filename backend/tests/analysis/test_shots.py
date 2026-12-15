import dataclasses

import numpy as np

from app.analysis.params import AnalysisParams
from app.analysis.schema import ShuttleData, SlotTrack
from app.analysis.shots import detect_shots
from app.analysis.synthetic4 import build_scenario4

P = AnalysisParams()


def _detect(sc, shuttle=None, tracks=None, meta=None):
    return detect_shots(meta or sc.meta, shuttle or sc.shuttle, tracks or sc.slots, sc.court, P)


def test_shots_match_truth_at_30_and_50_fps():
    for fps in (30.0, 50.0):
        sc = build_scenario4(fps)
        shots, _ = _detect(sc)
        assert len(shots) == len(sc.true_shots) == 12, (fps, len(shots))
        for s, (f, slot) in zip(shots, sc.true_shots):
            assert s.player == slot, (fps, s, f, slot)
            assert abs(s.t - f / fps) <= 0.1, (fps, s.t, f / fps)
            assert s.type == "auto" and s.source == "model" and s.deleted is False


def test_rallies_group_7_and_5():
    sc = build_scenario4()
    shots, rallies = _detect(sc)
    assert [len(r.shot_ids) for r in rallies] == [7, 5]
    assert [s.id for s in shots] == list(range(1, 13))
    assert [s.rally for s in shots] == [1] * 7 + [2] * 5
    assert rallies[0].start_frame == shots[0].frame and rallies[0].end_frame == shots[6].frame


def test_speed_only_between_opposite_halves_and_last_shot_none():
    sc = build_scenario4()
    shots, rallies = _detect(sc)
    by_id = {s.id: s for s in shots}
    for r in rallies:
        assert by_id[r.shot_ids[-1]].speed_kmh is None
    speeds = [s.speed_kmh for s in shots if s.speed_kmh]
    assert speeds and all(P.min_speed_kmh <= v <= P.max_speed_kmh for v in speeds)
    for a, b in zip(shots, shots[1:]):
        if a.speed_kmh is not None:
            assert a.rally == b.rally and sc.slots[a.player].near_side != sc.slots[b.player].near_side


def _noisy(sc, sigma, drop, seed):
    rng = np.random.default_rng(seed)
    sh = sc.shuttle
    return ShuttleData(sh.fps, sh.x + rng.normal(0, sigma, len(sh.x)), sh.y + rng.normal(0, sigma, len(sh.y)),
                       sh.visible & (rng.random(len(sh.visible)) > drop))


def test_robust_to_noise_and_dropouts():
    sc = build_scenario4()
    for sigma, drop in [(2.0, 0.10), (3.0, 0.20)]:
        for seed in range(5):
            shots, _ = _detect(sc, shuttle=_noisy(sc, sigma, drop, seed))
            tp = sum(1 for f, slot in sc.true_shots if any(s.player == slot and abs(s.frame - f) <= 4 for s in shots))
            fp = len(shots) - tp
            assert tp >= len(sc.true_shots) - 2 and fp <= 2, (sigma, drop, seed, tp, fp)


def test_no_visible_shuttle_returns_empty():
    sc = build_scenario4()
    blind = ShuttleData(sc.shuttle.fps, np.full_like(sc.shuttle.x, np.nan), np.full_like(sc.shuttle.y, np.nan),
                        np.zeros(len(sc.shuttle.x), dtype=bool))
    assert _detect(sc, shuttle=blind) == ([], [])


def _slice(sc, a, b):
    sl = slice(a, b)
    shuttle = ShuttleData(sc.shuttle.fps, sc.shuttle.x[sl], sc.shuttle.y[sl], sc.shuttle.visible[sl])
    tracks = {k: SlotTrack(t.slot, t.near_side, t.bbox[sl], t.foot_px[sl], t.foot_m[sl], t.wrists[sl],
                           t.conf[sl], t.ambiguous[sl]) for k, t in sc.slots.items()}
    return shuttle, tracks, dataclasses.replace(sc.meta, n_frames=b - a)


def test_edges_never_crash():
    sc = build_scenario4()
    fps = sc.meta.fps
    # cú đánh đầu tiên ở 0,1 giây sau đầu clip, clip cắt ngay 0,1 giây sau cú cuối pha 2
    shuttle, tracks, meta = _slice(sc, int(0.5 * fps), int(13.7 * fps))
    shots, rallies = _detect(sc, shuttle, tracks, meta)
    assert all(0 <= s.frame < meta.n_frames for s in shots)
    assert [s.id for s in shots] == list(range(1, len(shots) + 1))
    assert all(r.start_frame >= 0 and r.end_frame < meta.n_frames for r in rallies)
    # clip ngắn hơn cửa sổ tính vận tốc
    shuttle, tracks, meta = _slice(sc, 0, 4)
    assert _detect(sc, shuttle, tracks, meta) == ([], [])


def _with_wrists(sc, edits):
    """Bản sao tracks, đặt cổ tay `slot` tại (cầu + offset) trong các frame cho trước."""
    tracks = {k: dataclasses.replace(t, wrists=t.wrists.copy()) for k, t in sc.slots.items()}
    sh = np.stack([sc.shuttle.x, sc.shuttle.y], axis=1)
    for slot, frames, offset in edits:
        for ff in frames:
            tracks[slot].wrists[ff] = sh[ff] + offset
    return tracks


def _opposite(sc, slot):
    return next(k for k, t in sc.slots.items() if t.near_side != sc.slots[slot].near_side)


def test_alternation_breaks_tie_when_opposite_player_overlaps_at_net():
    # Sát lưới, người phía xa đứng ngay sau người phía gần trên ảnh: cổ tay của họ có thể gần cầu hơn một chút.
    # Trong pha cầu hai bên đánh luân phiên, nên cú phải thuộc bên còn lại so với hai cú kề nó.
    sc = build_scenario4()
    f, slot = sc.true_shots[3]
    decoy = _opposite(sc, slot)
    h = float(np.nanmean(sc.slots[slot].bbox[f, 3] - sc.slots[slot].bbox[f, 1]))
    frames = range(f - 6, f + 7)
    tracks = _with_wrists(sc, [(decoy, frames, np.array([0.0, 0.0])), (slot, frames, np.array([0.12 * h, 0.0]))])
    shots, _ = _detect(sc, tracks=tracks)
    s = min(shots, key=lambda s: abs(s.frame - f))
    assert abs(s.frame - f) <= 4 and s.player == slot, (s, slot, decoy)


def test_clear_evidence_beats_alternation():
    # Cú bị bỏ sót làm hai cú liền nhau cùng một bên: bằng chứng rõ (chỉ một người với tới cầu) vẫn thắng.
    sc = build_scenario4()
    f, slot = sc.true_shots[3]
    decoy = _opposite(sc, slot)
    h = float(np.nanmean(sc.slots[decoy].bbox[f, 3] - sc.slots[decoy].bbox[f, 1]))
    frames = range(f - 6, f + 7)
    tracks = _with_wrists(sc, [(decoy, frames, np.array([0.0, 0.0])), (slot, frames, np.array([0.6 * h, 0.0]))])
    shots, _ = _detect(sc, tracks=tracks)
    s = min(shots, key=lambda s: abs(s.frame - f))
    assert s.player == decoy
