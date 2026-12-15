import numpy as np
import pytest

from app.analysis.court_stage import build_court_data
from app.analysis.synthetic4 import FakePersonDetector, FakeShuttleDetector, build_scenario4, write_video4
from app.analysis.video_io import probe_video
from app.pipeline.synthetic import SYN_CORNERS


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def test_hit_times_same_at_30_and_50_fps():
    a, b = build_scenario4(30.0), build_scenario4(50.0)
    assert len(a.true_shots) == len(b.true_shots) == 12
    for (fa, sa), (fb, sb) in zip(a.true_shots, b.true_shots):
        assert sa == sb and abs(fa / 30.0 - fb / 50.0) <= 1 / 30.0


def test_each_frame_has_four_players_plus_spectator():
    sc = build_scenario4()
    assert len(sc.detections) == sc.meta.n_frames
    assert {len(f) for f in sc.detections} == {5}


def test_slots_near_side_flags_and_shapes():
    sc = build_scenario4()
    assert [sc.slots[k].near_side for k in (1, 2, 3, 4)] == [True, True, False, False]
    n = sc.meta.n_frames
    assert sc.slots[1].foot_px.shape == (n, 2) and sc.slots[1].bbox.shape == (n, 4)
    assert sc.shuttle.x.shape == (n,) and sc.shuttle.visible.any()
    assert [s for _, s in sc.true_shots][:7] == [1, 3, 2, 4, 1, 3, 2]


def test_occlude_makes_slots_1_and_2_overlap_only_in_window():
    sc = build_scenario4(occlude=True)
    fps = sc.meta.fps
    iou = lambda t: _iou(sc.slots[1].bbox[int(t * fps)], sc.slots[2].bbox[int(t * fps)])  # noqa: E731
    assert iou(4.3) > 0.5
    assert iou(2.0) < 0.05 and iou(7.0) < 0.05


def test_write_video4_frame_count(tmp_path):
    sc = build_scenario4()
    write_video4(tmp_path / "s.mp4", sc)
    assert probe_video(tmp_path / "s.mp4").n_frames == sc.meta.n_frames


def test_fake_detectors_close_and_follow_crop_contract():
    sc = build_scenario4()
    d = build_court_data(SYN_CORNERS, 0.0, (1280, 720))
    scale = 0.5
    fp = FakePersonDetector(sc, roi=d.roi, scale=scale)
    first = fp.detect(np.zeros((10, 10, 3), np.uint8))
    assert len(first) == 5
    full = first[0].to_full(d.roi, scale)  # hợp đồng: runner gọi to_full trên đầu ra của detector
    assert any(np.allclose(full.bbox, o.bbox, atol=1.0) for o in sc.detections[0])
    fp.close()
    fs = FakeShuttleDetector(sc)
    fs.close()
    assert fp.closed and fs.closed
