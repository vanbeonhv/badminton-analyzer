import cv2
import numpy as np
import pytest

from app.analysis.video_io import iter_frames, probe_video


def _write(path, w, h, n=8, fps=30.0):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    for i in range(n):
        img = np.full((h, w, 3), (30, 90, 160), np.uint8)
        cv2.circle(img, (20 + 5 * i, 20), 10, (255, 255, 255), -1)  # chấm trắng ở góc trên trái
        vw.write(img)
    vw.release()
    return path


def test_probe_downscales_4k(tmp_path):
    m = probe_video(_write(tmp_path / "a.mp4", 3840, 2160), max_side=1280)
    assert (m.width, m.height) == (3840, 2160)
    assert m.scale == pytest.approx(1 / 3, rel=1e-3)
    assert m.proc_size == (1280, 720)
    assert m.n_frames == 8 and m.fps == pytest.approx(30.0)


def test_portrait_video_dims(tmp_path):
    m = probe_video(_write(tmp_path / "p.mp4", 720, 1280), max_side=1280)
    assert (m.width, m.height) == (720, 1280)
    assert m.scale == 1.0


def test_rotation_90_swaps_dims(tmp_path):
    p = _write(tmp_path / "r.mp4", 640, 360)
    m = probe_video(p, rotation_deg=90)
    assert (m.width, m.height) == (360, 640)
    frame = next(iter_frames(p, m))
    assert frame.shape == (640, 360, 3)
    # xoay 90° theo chiều kim đồng hồ: góc trên-trái đi sang góc trên-phải
    assert frame[10:30, 329:350].max() > 250  # chấm trắng mới ở góc trên-phải
    assert frame[10:30, 10:30].max() < 200  # góc trên-trái giờ chỉ còn nền


def test_tilt_keeps_canvas(tmp_path):
    p = _write(tmp_path / "t.mp4", 640, 360)
    m = probe_video(p, rotation_deg=5)
    assert (m.width, m.height) == (640, 360)
    assert next(iter_frames(p, m)).shape == (360, 640, 3)


def test_iter_frames_yields_all_frames_downscaled(tmp_path):
    p = _write(tmp_path / "d.mp4", 1920, 1080, n=10)
    m = probe_video(p, max_side=960)
    frames = list(iter_frames(p, m))
    assert len(frames) == 10
    assert frames[0].shape == (540, 960, 3)


def test_unreadable_video_raises_valueerror(tmp_path):
    p = tmp_path / "bad.mp4"
    p.write_bytes(b"not a video at all")
    with pytest.raises(ValueError):
        probe_video(p)
