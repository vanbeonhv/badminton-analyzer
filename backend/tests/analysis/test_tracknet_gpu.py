import glob

import pytest

from app.analysis.court_stage import build_court_data
from app.analysis.shuttle_detector import TrackNetV3Detector
from app.analysis.video_io import probe_video

pytestmark = pytest.mark.gpu


def test_tracknet_sees_shuttle_on_clip2(tmp_path):
    clip = sorted(glob.glob("../Thực chiến*.mp4"))[0]
    meta = probe_video(clip)  # 4K 50 fps -> thu nhỏ còn 1280 cạnh dài
    # ROI gần cả khung (chỉ để thử đường chạy, không phải góc sân thật)
    court = build_court_data([[0, 300], [meta.width, 300], [meta.width, meta.height], [0, meta.height]], 0.0,
                             (meta.width, meta.height))
    res = TrackNetV3Detector().detect(clip, meta, court, tmp_path, print)
    assert len(res.x) == meta.n_frames and res.visible.mean() > 0.3
