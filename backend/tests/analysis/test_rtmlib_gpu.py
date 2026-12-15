import glob

import cv2
import pytest

from app.analysis.person_detector import RtmlibDetector

pytestmark = pytest.mark.gpu


def test_rtmlib_detects_people_on_clip1():
    clip = sorted(glob.glob("../Đi giao lưu*.mp4"))[0]
    cap = cv2.VideoCapture(clip)
    cap.set(cv2.CAP_PROP_POS_MSEC, 2000)
    ok, frame = cap.read()
    assert ok
    det = RtmlibDetector()
    try:
        dets = det.detect(frame)
    finally:
        det.close()
    assert len(dets) >= 3
    assert dets[0].keypoints.shape == (17, 3) and dets[0].appearance.shape == (48,)
