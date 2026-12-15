import dataclasses
import math

import numpy as np

from app.analysis.params import AnalysisParams
from app.analysis.shot_types import ShotFeatures, apply_types, classify_shot, compute_features
from app.analysis.shots import detect_shots
from app.analysis.synthetic4 import build_scenario4

P = AnalysisParams()


def F(**kw):
    base = dict(first_in_rally=False, hitter_dist_from_net_m=4.0, flight_time_s=None, ground_dist_m=None,
                mean_speed_ms=None, apex_rise_ratio=None, initial_descent=None)
    base.update(kw)
    return ShotFeatures(**base)


def test_each_type_recognised_with_enough_confidence():
    cases = {
        "serve": F(first_in_rally=True),
        "smash": F(hitter_dist_from_net_m=4.5, mean_speed_ms=16.0, initial_descent=True, flight_time_s=0.5,
                   ground_dist_m=8.0, apex_rise_ratio=0.02),
        "lift": F(hitter_dist_from_net_m=3.0, flight_time_s=1.6, ground_dist_m=9.0, mean_speed_ms=5.6,
                  apex_rise_ratio=0.45, initial_descent=False),
        "drop": F(hitter_dist_from_net_m=4.0, flight_time_s=0.9, ground_dist_m=2.5, mean_speed_ms=2.8,
                  apex_rise_ratio=0.2, initial_descent=False),
        "net": F(hitter_dist_from_net_m=1.0, flight_time_s=0.7, ground_dist_m=1.6, mean_speed_ms=2.3,
                 apex_rise_ratio=0.02, initial_descent=False),
        "drive": F(hitter_dist_from_net_m=4.0, flight_time_s=0.5, ground_dist_m=6.0, mean_speed_ms=12.0,
                   apex_rise_ratio=0.03, initial_descent=False),
    }
    # drop và net khác nhau ở khoảng cách tới lưới của người đánh: drop nằm ngoài vùng lưới
    cases["drop"] = dataclasses.replace(cases["drop"], hitter_dist_from_net_m=1.5, apex_rise_ratio=0.2)
    for want, feats in cases.items():
        got, conf = classify_shot(feats, P)
        assert got == want, (want, got, conf)
        assert conf >= P.type_min_conf, (want, conf)


def test_serve_only_when_first_in_rally():
    feats = F(hitter_dist_from_net_m=4.0, flight_time_s=0.5, ground_dist_m=6.0, mean_speed_ms=12.0,
              apex_rise_ratio=0.03, initial_descent=False)
    assert classify_shot(feats, P)[0] != "serve"
    assert classify_shot(dataclasses.replace(feats, first_in_rally=True), P)[0] == "serve"


def test_ambiguous_features_give_auto():
    feats = F(hitter_dist_from_net_m=3.0, flight_time_s=0.6, ground_dist_m=5.0, mean_speed_ms=5.0,
              apex_rise_ratio=0.15, initial_descent=False)
    typ, conf = classify_shot(feats, P)
    assert typ == "auto" and 0.0 <= conf <= 1.0


def test_missing_features_give_auto():
    typ, _ = classify_shot(F(hitter_dist_from_net_m=3.0), P)
    assert typ == "auto"
    typ, _ = classify_shot(F(hitter_dist_from_net_m=math.nan), P)
    assert typ == "auto"


def test_low_confidence_just_over_threshold_gives_auto_when_min_conf_raised():
    feats = F(hitter_dist_from_net_m=4.5, mean_speed_ms=9.0, initial_descent=True)  # đúng ngưỡng smash
    assert classify_shot(feats, P)[0] == "smash"
    strict = dataclasses.replace(P, type_min_conf=0.8)
    assert classify_shot(feats, strict)[0] == "auto"


def _scenario_shots():
    sc = build_scenario4()
    shots, _ = detect_shots(sc.meta, sc.shuttle, sc.slots, sc.court, P)
    return sc, shots


def test_compute_features_last_shot_has_no_flight():
    sc, shots = _scenario_shots()
    last = shots[-1]
    f = compute_features(last, None, sc.shuttle, sc.slots, sc.court, sc.meta)
    assert f.flight_time_s is None and f.ground_dist_m is None and f.mean_speed_ms is None
    assert f.apex_rise_ratio is None
    mid = compute_features(shots[1], shots[2], sc.shuttle, sc.slots, sc.court, sc.meta)
    assert mid.flight_time_s is not None and abs(mid.flight_time_s - (shots[2].t - shots[1].t)) < 1e-6
    assert mid.ground_dist_m > 0 and mid.mean_speed_ms > 0
    assert 0.0 <= mid.hitter_dist_from_net_m < 12.0


def test_apply_types_serve_first_and_respects_deleted_and_user_edits():
    sc, shots = _scenario_shots()
    shots[3].deleted = True
    shots[4].type, shots[4].source = "lift", "manual"
    out = apply_types(shots, sc.shuttle, sc.slots, sc.court, sc.meta, P)
    assert len(out) == len(shots)
    first_ids = {1, 8}  # đầu hai pha cầu (7 + 5 cú)
    for s in out:
        if s.id in first_ids:
            assert s.type == "serve"
    assert out[3].deleted and out[3].type == "auto"
    assert out[4].type == "lift" and out[4].source == "manual"
    assert all(s.type in {"serve", "smash", "lift", "drop", "net", "drive", "auto"} for s in out)
    assert not any(np.isnan(s.t) for s in out)
