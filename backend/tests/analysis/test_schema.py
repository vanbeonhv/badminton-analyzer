import json

import numpy as np
import pytest

from app.analysis.params import AnalysisParams, to_frames
from app.analysis.schema import (
    SCHEMA_VERSION, CourtData, Shot, ShuttleData, SlotTrack, read_artifact, write_artifact,
)


def _track(n=4):
    foot = np.arange(n * 2, dtype=float).reshape(n, 2)
    foot[1] = np.nan  # frame 1 không phát hiện
    bbox = np.tile(np.array([0.0, 0.0, 10.0, 20.0]), (n, 1))
    bbox[1] = np.nan
    return SlotTrack(
        slot=2, near_side=True, bbox=bbox, foot_px=foot, foot_m=foot / 10,
        wrists=np.full((n, 2, 2), np.nan), conf=np.array([0.9, 0.0, 0.8, 0.7]),
        ambiguous=np.array([False, False, True, False]),
    )


def test_slot_track_roundtrip_keeps_nan():
    t = _track()
    d = json.loads(json.dumps(t.to_dict(), allow_nan=False))  # JSON hợp lệ: không có NaN trần
    back = SlotTrack.from_dict(d)
    assert back.slot == 2 and back.near_side is True
    for name in ("bbox", "foot_px", "foot_m", "wrists", "conf"):
        np.testing.assert_array_equal(getattr(back, name), getattr(t, name))
        assert getattr(back, name).shape == getattr(t, name).shape
    np.testing.assert_array_equal(back.ambiguous, t.ambiguous)
    assert back.ambiguous.dtype == bool


def test_shuttle_and_court_roundtrip():
    s = ShuttleData(fps=30.0, x=np.array([1.0, np.nan]), y=np.array([2.0, np.nan]), visible=np.array([True, False]))
    b = ShuttleData.from_dict(json.loads(json.dumps(s.to_dict(), allow_nan=False)))
    np.testing.assert_array_equal(b.x, s.x)
    assert b.visible.dtype == bool and b.fps == 30.0
    c = CourtData(corners_px=[[1.0, 2.0]] * 4, rotation_deg=0.0, roi=(0, 1, 2, 3), net_y_m=6.7, frame_size=(1280, 720))
    assert CourtData.from_dict(json.loads(json.dumps(c.to_dict()))) == c


def test_shot_roundtrip_and_schema_version(tmp_path):
    s = Shot(id=1, t=0.6, frame=18, player=1, type="serve", source="model", deleted=False, speed_kmh=None, rally=1)
    write_artifact(tmp_path / "shots.json", {"shots": [s.to_dict()]})
    data = read_artifact(tmp_path / "shots.json")
    assert data["schema_version"] == SCHEMA_VERSION == 1
    assert Shot.from_dict(data["shots"][0]) == s


def test_newer_schema_rejected(tmp_path):
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"schema_version": SCHEMA_VERSION + 1}), encoding="utf-8")
    with pytest.raises(ValueError):
        read_artifact(p)


def test_artifact_is_atomic_and_utf8(tmp_path):
    write_artifact(tmp_path / "sub" / "stats.json", {"name": "Anh Tú"})
    assert list((tmp_path / "sub").glob("*.tmp")) == []
    assert "Anh Tú" in (tmp_path / "sub" / "stats.json").read_text(encoding="utf-8")


def test_to_frames():
    assert to_frames(0.4, 30) == 12
    assert to_frames(0.4, 50) == 20
    assert to_frames(0.01, 30) == 1
    assert AnalysisParams().min_gap_s == 0.35
