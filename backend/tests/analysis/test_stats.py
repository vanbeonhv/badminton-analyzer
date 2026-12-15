import json
import math

import numpy as np

from app.analysis.params import AnalysisParams
from app.analysis.schema import Rally, Shot, SlotTrack
from app.analysis.stats import compute_stats
from app.analysis.synthetic4 import build_scenario4
from app.analysis.video_io import VideoMeta

P = AnalysisParams()
META = VideoMeta(1280, 720, 30.0, 300, 0.0, 1.0)


def _track(slot, foot_m):
    foot_m = np.asarray(foot_m, float)
    n = len(foot_m)
    return SlotTrack(slot, slot in (1, 2), np.full((n, 4), np.nan), np.full((n, 2), np.nan), foot_m,
                     np.full((n, 2, 2), np.nan), np.where(np.isnan(foot_m[:, 0]), 0.0, 1.0), np.zeros(n, dtype=bool))


def _line(x0, y0, x1, y1, n=300):
    return np.stack([np.linspace(x0, x1, n), np.linspace(y0, y1, n)], 1)


def _tracks(**over):
    base = {1: _line(2, 10, 2, 10), 2: _line(4, 10, 4, 10), 3: _line(2, 3, 2, 3), 4: _line(4, 3, 4, 3)}
    base.update({int(k): v for k, v in over.items()})
    return {k: _track(k, v) for k, v in base.items()}


def _shot(i, player, typ="smash", speed=None, deleted=False, rally=1):
    return Shot(i, i * 0.5, i * 15, player, typ, "model", deleted, speed, rally)


def _stats(tracks=None, shots=None, rallies=None, names=None, weight=65.0):
    return compute_stats(tracks or _tracks(), shots or [], rallies or [], META, names or {}, weight, P)


def test_deleted_shots_excluded():
    shots = [_shot(1, 1, "smash", 100.0), _shot(2, 1, "lift", 80.0), _shot(3, 1, "smash", 300.0, deleted=True),
             _shot(4, 2, "drop", deleted=True)]
    st = _stats(shots=shots, rallies=[Rally(1, 15, 60, [1, 2, 3, 4])])
    p1, p2 = st["players"]["1"], st["players"]["2"]
    assert p1["shots"] == 2 and p1["shots_by_type"]["smash"] == 1 and p1["shots_by_type"]["lift"] == 1
    assert p2["shots"] == 0 and p2["shots_by_type"]["drop"] == 0
    assert st["total_shots"] == 2
    assert p1["max_shot_speed_kmh"] == 100.0 and p1["avg_shot_speed_kmh"] == 90.0  # cú xoá (300) không tính


def test_distance_and_calories_scale():
    far = _line(0.5, 6, 5.5, 13)  # chạy khoảng 8,6 m trong 10 s
    near = _line(2, 10, 2.5, 10)
    st = _stats(_tracks(**{"1": far, "2": near}))
    assert st["players"]["1"]["distance_m"] > st["players"]["2"]["distance_m"] > 0
    assert st["players"]["1"]["avg_move_speed_ms"] > 0
    heavy = _stats(_tracks(**{"1": far}), weight=80.0)["players"]["1"]["calories_kcal"]
    light = _stats(_tracks(**{"1": far}), weight=60.0)["players"]["1"]["calories_kcal"]
    assert heavy > light > 0
    per_slot = _stats(_tracks(**{"1": far}), weight={1: 80.0, 2: 60.0, 3: 60.0, 4: 60.0})
    assert per_slot["players"]["1"]["calories_kcal"] == heavy


def test_all_nan_track_gives_finite_zeros():
    nan = np.full((300, 2), np.nan)
    st = _stats(_tracks(**{"1": nan}))
    p = st["players"]["1"]
    for key in ("shots", "distance_m", "avg_move_speed_ms", "calories_kcal", "max_shot_speed_kmh", "avg_shot_speed_kmh"):
        assert p[key] == 0, key
    assert np.asarray(p["heatmap"]).shape == (12, 27) and np.asarray(p["heatmap"]).sum() == 0
    assert all(v == 0 for v in p["shots_by_type"].values())
    assert st["total_shots"] == 0 and st["rallies"] == []
    text = json.dumps(st, allow_nan=False)  # NaN/inf sẽ ném ValueError ở đây
    assert "NaN" not in text and "ước lượng" in st["note"]


def test_heatmap_counts_court_cells_and_ignores_off_court():
    track = np.vstack([np.tile([1.0, 2.0], (100, 1)), np.tile([50.0, 50.0], (100, 1)), np.tile([5.0, 12.0], (100, 1))])
    st = _stats(_tracks(**{"1": track}))
    hm = np.asarray(st["players"]["1"]["heatmap"])
    assert hm.shape == (12, 27) and hm.sum() == 200
    assert hm[int(1.0 / 6.1 * 12), int(2.0 / 13.4 * 27)] == 100


def test_unicode_names_survive_json():
    st = _stats(names={1: "Anh Tú", 2: "Bình"})
    back = json.loads(json.dumps(st, ensure_ascii=False))
    assert back["players"]["1"]["name"] == "Anh Tú" and back["players"]["2"]["name"] == "Bình"
    assert back["players"]["3"]["name"]  # tên mặc định không rỗng


def test_same_inputs_same_output():
    sc = build_scenario4()
    shots = [_shot(i + 1, p, "smash", 120.0) for i, (_, p) in enumerate(sc.true_shots)]
    a = compute_stats(sc.slots, shots, [Rally(1, 0, 100, [1])], sc.meta, {1: "A"}, 65.0, P)
    b = compute_stats(sc.slots, shots, [Rally(1, 0, 100, [1])], sc.meta, {1: "A"}, 65.0, P)
    assert a == b
    assert not any(math.isnan(v) for pl in a["players"].values() for v in (pl["distance_m"], pl["calories_kcal"]))
