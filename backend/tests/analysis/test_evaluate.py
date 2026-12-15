import json

import numpy as np

from app.analysis.evaluate import Labels, load_labels, main, score
from app.analysis.schema import Shot, SlotTrack, write_artifact

FPS = 30.0


def _shot(i, t, player, typ="auto", deleted=False):
    return Shot(i, t, round(t * FPS), player, typ, "model", deleted, None, 1)


def _labels(shots, anchors=()):
    return Labels("clip", [dict(s) for s in shots], [dict(a) for a in anchors])


def _track(slot, foot, height=100.0):
    n = len(foot)
    foot = np.asarray(foot, float)
    bbox = np.stack([foot[:, 0] - 20, foot[:, 1] - height, foot[:, 0] + 20, foot[:, 1]], 1)
    return SlotTrack(slot, True, bbox, foot, np.zeros((n, 2)), np.zeros((n, 2, 2)), np.ones(n), np.zeros(n, bool))


def test_recall_precision():
    labels = _labels([{"t": 1.0, "player": 1, "type": None}, {"t": 2.0, "player": 2, "type": None},
                      {"t": 3.0, "player": 3, "type": None}])
    shots = [_shot(1, 1.05, 1), _shot(2, 2.1, 2), _shot(3, 5.0, 1), _shot(4, 6.0, 4)]
    r = score(shots, {}, labels, FPS)
    assert r["recall"] == 2 / 3 and r["precision"] == 2 / 4


def test_hitter_accuracy_counts_only_matched():
    labels = _labels([{"t": 1.0, "player": 1, "type": None}, {"t": 2.0, "player": 2, "type": None}])
    shots = [_shot(1, 1.0, 1), _shot(2, 2.0, 3), _shot(3, 9.0, 4)]  # cú thứ 3 không khớp nhãn nào
    assert score(shots, {}, labels, FPS)["hitter_accuracy"] == 0.5


def test_one_detection_cannot_match_two_labels():
    labels = _labels([{"t": 1.0, "player": 1, "type": None}, {"t": 1.1, "player": 1, "type": None}])
    r = score([_shot(1, 1.05, 1)], {}, labels, FPS)
    assert r["recall"] == 0.5 and r["precision"] == 1.0


def test_identity_errors_counts_bad_anchor():
    foot = np.tile([[100.0, 200.0]], (90, 1))
    tracks = {1: _track(1, foot)}
    ok = {"t": 1.0, "slot": 1, "foot_px": [105, 200]}  # lệch 5 px, ngưỡng 0,1 x 100 = 10 px
    bad = {"t": 2.0, "slot": 1, "foot_px": [140, 200]}
    r = score([], tracks, _labels([], [ok, bad]), FPS)
    assert r["identity_errors"] == 1 and r["n_anchors"] == 2


def test_anchor_without_track_data_is_an_error():
    foot = np.full((90, 2), np.nan)
    r = score([], {1: _track(1, foot)}, _labels([], [{"t": 1.0, "slot": 1, "foot_px": [1, 1]}]), FPS)
    assert r["identity_errors"] == 1
    r = score([], {}, _labels([], [{"t": 1.0, "slot": 2, "foot_px": [1, 1]}]), FPS)
    assert r["identity_errors"] == 1


def test_no_type_labels_gives_none():
    labels = _labels([{"t": 1.0, "player": 1, "type": None}])
    assert score([_shot(1, 1.0, 1, "smash")], {}, labels, FPS)["type_accuracy"] is None
    labels = _labels([{"t": 1.0, "player": 1, "type": "smash"}, {"t": 2.0, "player": 2, "type": "lift"}])
    shots = [_shot(1, 1.0, 1, "smash"), _shot(2, 2.0, 2, "drop")]
    assert score(shots, {}, labels, FPS)["type_accuracy"] == 0.5


def test_deleted_shots_ignored():
    labels = _labels([{"t": 1.0, "player": 1, "type": None}])
    r = score([_shot(1, 1.0, 1, deleted=True), _shot(2, 7.0, 2)], {}, labels, FPS)
    assert r["recall"] == 0.0 and r["precision"] == 0.0


def test_empty_inputs_do_not_divide_by_zero():
    r = score([], {}, _labels([]), FPS)
    assert r["recall"] is None and r["precision"] is None and r["hitter_accuracy"] is None


def test_main_prints_table_against_targets(tmp_path, capsys):
    out = tmp_path / "analysis"
    write_artifact(out / "shots.json", {"shots": [_shot(1, 1.0, 1).to_dict(), _shot(2, 2.0, 2).to_dict()]})
    foot = np.tile([[100.0, 200.0]], (90, 1))
    write_artifact(out / "tracks.json", {"fps": FPS, "tracks": {"1": _track(1, foot).to_dict()}})
    lab = tmp_path / "c.labels.json"
    lab.write_text(json.dumps({"clip": "c", "shots": [{"t": 1.0, "player": 1, "type": None}],
                               "anchors": [{"t": 1.0, "slot": 1, "foot_px": [100, 200]}]}), encoding="utf-8")
    assert load_labels(lab).clip == "c"
    assert main([str(out), str(lab)]) == 0
    text = capsys.readouterr().out
    assert "recall" in text and "precision" in text and "80%" in text
