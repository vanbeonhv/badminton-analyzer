"""Dựng cặp detector (cầu, người) cho pipeline đôi: thật hoặc giả (mock, không cần GPU/model)."""
from __future__ import annotations

from pathlib import Path

from .person_detector import PersonPoseDetector
from .shuttle_detector import ShuttleDetector
from .video_io import probe_video


def make_detectors(
    mock: bool, video: Path, *, corners: list[list[float]] | None = None, rotation_deg: float = 0.0,
) -> tuple[ShuttleDetector, PersonPoseDetector]:
    """Mock dựng từ `build_scenario4()` và đòi video có đúng số frame của cảnh giả lập.

    `corners` và `rotation_deg` chỉ để detector giả biết ROI sân (toạ độ nó trả là toạ độ trong ảnh đã cắt).
    """
    if not mock:
        from .person_detector import RtmlibDetector
        from .shuttle_detector import TrackNetV3Detector

        return TrackNetV3Detector(), RtmlibDetector()

    from .court_stage import build_court_data, person_roi
    from .synthetic4 import FakePersonDetector, FakeShuttleDetector, build_scenario4

    meta = probe_video(video, rotation_deg)
    sc = build_scenario4(fps=meta.fps)
    if meta.n_frames != sc.meta.n_frames:
        raise ValueError(f"Chế độ mock cần video giả lập đúng {sc.meta.n_frames} frame, video này có {meta.n_frames}")
    if corners is None:
        raise ValueError("Chế độ mock cần 4 góc sân để dựng ROI")
    roi = person_roi(build_court_data(corners, rotation_deg, (meta.width, meta.height)))
    return FakeShuttleDetector(sc), FakePersonDetector(sc, roi, meta.scale)
