import inspect

import numpy as np

from app.analysis.court_stage import build_court_data
from app.analysis.shuttle_detector import ShuttleDetector, TrackNetV3Detector
from app.analysis.synthetic4 import FakeShuttleDetector, build_scenario4, write_video4
from app.analysis.video_io import iter_frames, probe_video
from app.pipeline.synthetic import SYN_CORNERS
from app.pipeline.types import ShuttleTrack


def _setup(tmp_path, max_side=640):
    sc = build_scenario4()
    video = tmp_path / "in.mp4"
    write_video4(video, sc)
    meta = probe_video(video, max_side=max_side)  # 1280x720 -> scale 0.5
    court = build_court_data(SYN_CORNERS, 0.0, (meta.width, meta.height))
    return video, meta, court


def _fake_runner(calls, visible_first=5, x=100.0, y=50.0):
    def runner(video, out_dir, info, log, progress=None):
        calls.append((video, info))
        n = info.n_frames
        vis = np.zeros(n, dtype=bool)
        vis[:visible_first] = True
        return ShuttleTrack(np.where(vis, x, np.nan), np.where(vis, y, np.nan), vis)
    return runner


def test_coordinates_mapped_to_full_res(tmp_path):
    video, meta, court = _setup(tmp_path)
    calls = []
    res = TrackNetV3Detector(runner=_fake_runner(calls)).detect(video, meta, court, tmp_path / "w", lambda s: None)
    ox, oy = round(court.roi[0] * meta.scale), round(court.roi[1] * meta.scale)
    assert res.x[0] == (100.0 + ox) / meta.scale and res.y[0] == (50.0 + oy) / meta.scale
    assert res.visible[:5].all() and not res.visible[5:].any() and res.visible.dtype == bool
    assert np.isnan(res.x[5:]).all()
    assert len(res.x) == meta.n_frames and res.fps == meta.fps


def test_roi_video_written_with_roi_size_and_frame_count(tmp_path):
    video, meta, court = _setup(tmp_path)
    calls = []
    TrackNetV3Detector(runner=_fake_runner(calls)).detect(video, meta, court, tmp_path / "w", lambda s: None)
    roi_video, info = calls[0]
    assert roi_video.name == "shuttle_roi.mp4" and roi_video.exists()
    roi_meta = probe_video(roi_video)
    cw = round(court.roi[2] * meta.scale) - round(court.roi[0] * meta.scale)
    ch = round(court.roi[3] * meta.scale) - round(court.roi[1] * meta.scale)
    cw, ch = cw // 2 * 2, ch // 2 * 2  # bộ mã hoá mp4 chỉ nhận kích thước chẵn
    assert (roi_meta.width, roi_meta.height) == (cw, ch) and roi_meta.n_frames == meta.n_frames
    assert (info.width, info.height, info.n_frames) == (cw, ch, meta.n_frames)
    assert next(iter_frames(roi_video, roi_meta)).shape == (ch, cw, 3)


def test_all_invisible_is_valid(tmp_path):
    video, meta, court = _setup(tmp_path)
    res = TrackNetV3Detector(runner=_fake_runner([], visible_first=0)).detect(video, meta, court, tmp_path / "w", print)
    assert not res.visible.any() and np.isnan(res.x).all() and len(res.x) == meta.n_frames


def test_fake_detector_matches_protocol_signature():
    assert list(inspect.signature(FakeShuttleDetector.detect).parameters) == \
        list(inspect.signature(ShuttleDetector.detect).parameters)
    assert "close" in dir(ShuttleDetector)


def test_close_marks_detector():
    d = TrackNetV3Detector(runner=_fake_runner([]))
    d.close()
    assert d.closed
