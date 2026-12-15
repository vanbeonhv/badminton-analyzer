import numpy as np

from app.analysis.identity import assign_slots
from app.analysis.params import AnalysisParams
from app.analysis.synthetic4 import SPECTATOR_M, build_scenario4

P = AnalysisParams()


def _run(sc, dets=None):
    return assign_slots(dets if dets is not None else sc.detections, sc.court, sc.meta.fps, P)


def _dist(tracks, sc, slot, frames=None):
    d = np.linalg.norm(tracks[slot].foot_px - sc.slots[slot].foot_px, axis=1)
    d = np.where(np.isnan(d), np.inf, d)
    return d if frames is None else d[frames]


def _frac_ok(tracks, sc, slot, lo=0, hi=None, tol=15.0):
    d = _dist(tracks, sc, slot)[lo:hi]
    return float((d <= tol).mean())


def test_four_slots_clean():
    sc = build_scenario4()
    tr = _run(sc)
    assert sorted(tr) == [1, 2, 3, 4]
    assert [tr[k].near_side for k in (1, 2, 3, 4)] == [True, True, False, False]
    for k in (1, 2, 3, 4):
        assert _frac_ok(tr, sc, k) >= 0.95, k
        assert tr[k].bbox.shape == (sc.meta.n_frames, 4) and tr[k].wrists.shape == (sc.meta.n_frames, 2, 2)
    np.testing.assert_allclose(tr[1].foot_m[50], sc.slots[1].foot_m[50], atol=0.5)


def test_spectator_never_assigned():
    sc = build_scenario4()
    tr = _run(sc)
    spec_px = sc.court.to_px([SPECTATOR_M])[0]
    for k in (1, 2, 3, 4):
        d = np.linalg.norm(tr[k].foot_px - spec_px, axis=1)
        assert np.nanmin(d) > 40


def test_identity_survives_crossing_with_overlap():
    sc = build_scenario4(occlude=True)
    tr = _run(sc)
    after = int(5.4 * sc.meta.fps)
    for k in (1, 2):
        assert _frac_ok(tr, sc, k, lo=after) >= 0.95, k
    for k in (3, 4):
        assert _frac_ok(tr, sc, k) >= 0.95, k


def test_overlap_frames_flagged_ambiguous():
    sc = build_scenario4(occlude=True)
    tr = _run(sc)
    fps = sc.meta.fps
    win = slice(int(4.1 * fps), int(4.5 * fps))
    for k in (1, 2):
        assert tr[k].ambiguous[win].mean() >= 0.8, k
        assert tr[k].ambiguous[: int(3.0 * fps)].mean() <= 0.05
        assert tr[k].ambiguous[int(6.0 * fps):].mean() <= 0.05
    for k in (3, 4):
        assert tr[k].ambiguous.mean() <= 0.05


def test_fps_independent():
    sc = build_scenario4(fps=50.0)
    tr = _run(sc)
    for k in (1, 2, 3, 4):
        assert _frac_ok(tr, sc, k) >= 0.95, k


def test_missing_people_no_crash_and_recovers():
    sc = build_scenario4()
    net_y = 6.7
    dets = [list(f) for f in sc.detections]
    for i in range(100, 131):
        dets[i] = []  # không phát hiện ai
    for i in range(200, 231):  # mất cả nửa sân xa
        dets[i] = [d for d in dets[i] if sc.court.to_court([d.keypoints[15, :2]])[0][1] >= net_y]
    tr = _run(sc, dets)
    for k in (1, 2, 3, 4):
        assert np.isnan(tr[k].foot_px[100:131]).all() and (tr[k].conf[100:131] == 0).all()
        assert _frac_ok(tr, sc, k, lo=260) >= 0.95, k
    for k in (3, 4):
        assert np.isnan(tr[k].foot_px[200:231]).all() and (tr[k].conf[200:231] == 0).all()
    assert not np.isnan(tr[1].foot_px[200:231]).all()


def test_fewer_than_four_people_total():
    sc = build_scenario4()
    dets = []
    for i, f in enumerate(sc.detections):  # chỉ giữ người của slot 1 và slot 3
        keep = [d for d in f if min(np.linalg.norm(foot - sc.slots[s].foot_px[i])
                                    for s in (1, 3)
                                    for foot in [(d.keypoints[15, :2] + d.keypoints[16, :2]) / 2]) < 15]
        dets.append(keep)
    tr = _run(sc, dets)
    assert sorted(tr) == [1, 2, 3, 4]
    for k in (2, 4):
        assert np.isnan(tr[k].foot_px).all() and (tr[k].conf == 0).all()
    for k in (1, 3):
        assert _frac_ok(tr, sc, k) >= 0.95, k


def _lift(d, dy):
    from app.analysis.person_detector import PersonDetection

    kp = d.keypoints.copy()
    kp[:, 1] -= dy
    return PersonDetection(d.bbox - np.array([0, dy, 0, dy]), kp, d.appearance)


def test_jumping_far_player_keeps_slot():
    # Người phía xa bật nhảy đập cầu: điểm chân trên ảnh vọt lên vài chục pixel = vài mét trên sân,
    # vượt cổng tốc độ. Nửa sân chỉ có 2 người của đội đó nên người còn lại vẫn phải thuộc slot còn trống.
    from app.analysis.person_detector import foot_point

    sc = build_scenario4()
    jump = range(60, 70)
    target = sc.slots[3].foot_px[60]
    dets = [list(fr) for fr in sc.detections]
    for i in jump:
        j = min(range(len(dets[i])), key=lambda j: np.linalg.norm(foot_point(dets[i][j]) - sc.slots[3].foot_px[i]))
        dets[i][j] = _lift(dets[i][j], 60)
    lifted = sc.court.to_court([target - [0, 60]])[0]
    assert np.hypot(*(lifted - sc.court.to_court([target])[0])) > 2.5  # đúng là vượt cổng tốc độ

    tr = _run(sc, dets)
    for i in jump:
        assert np.linalg.norm(tr[3].foot_px[i] - (sc.slots[3].foot_px[i] - [0, 60])) < 15, i
    for i in (60, 70):  # lúc bật lên và lúc tiếp đất là ghép ép: đánh dấu không chắc chắn
        assert tr[3].ambiguous[i] and tr[3].conf[i] < 1.0, i
    assert _frac_ok(tr, sc, 3, lo=70) >= 0.95 and _frac_ok(tr, sc, 4) >= 0.95


def test_player_behind_far_baseline_is_kept():
    sc = build_scenario4()
    assert P.court_back_margin_m >= 2.0 > P.court_margin_m
    dets = [list(fr) for fr in sc.detections]
    from app.analysis.person_detector import foot_point

    i = 80
    j = min(range(len(dets[i])), key=lambda j: np.linalg.norm(foot_point(dets[i][j]) - sc.slots[3].foot_px[i]))
    foot = foot_point(dets[i][j])
    back = sc.court.to_px([[sc.court.to_court([foot])[0][0], -1.6]])[0]  # lùi 1,6 m sau biên cuối xa
    dy = float(foot[1] - back[1])
    dets[i][j] = _lift(dets[i][j], dy)
    assert -2.0 < sc.court.to_court([foot - [0, dy]])[0][1] < -1.0
    tr = _run(sc, dets)
    assert np.linalg.norm(tr[3].foot_px[i] - (foot - [0, dy])) < 1
