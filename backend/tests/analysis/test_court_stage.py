import numpy as np
import pytest

from app.analysis.court_stage import build_court_data, court_model, crop_roi, roi_to_full
from app.pipeline.synthetic import SYN_CORNERS


def test_roi_contains_in_frame_corners_with_margin():
    d = build_court_data(SYN_CORNERS, 0.0, (1280, 720))
    x0, y0, x1, y1 = d.roi
    assert 0 <= x0 < 190 and x1 > 1090 and 0 <= y0 < 170 and y1 > 650  # chứa góc, có lề
    assert x1 <= 1280 and y1 <= 720


def test_corners_outside_frame_clip_roi_not_empty():
    corners = [[430, 170], [850, 170], [1500, 900], [-200, 900]]  # hai góc gần ngoài khung
    d = build_court_data(corners, 0.0, (1280, 720))
    x0, y0, x1, y1 = d.roi
    assert (x0, x1, y1) == (0, 1280, 720)
    assert 0 <= y0 <= 170 and (x1 - x0) * (y1 - y0) > 0


def test_invalid_corners_raise_vietnamese_message():
    crossed = [[430, 170], [850, 170], [190, 650], [1090, 650]]  # thứ tự bị bắt chéo
    with pytest.raises(ValueError, match="tứ giác"):
        build_court_data(crossed, 0.0, (1280, 720))


def test_court_entirely_outside_frame_raises():
    far = [[3000, 3000], [3100, 3000], [3100, 3100], [3000, 3100]]
    with pytest.raises(ValueError):
        build_court_data(far, 0.0, (1280, 720))


def test_net_and_model():
    d = build_court_data(SYN_CORNERS, 0.0, (1280, 720))
    assert d.net_y_m == 6.7 and d.frame_size == (1280, 720) and d.rotation_deg == 0.0
    m = court_model(d).to_court(SYN_CORNERS)
    np.testing.assert_allclose(m, [[0, 0], [6.1, 0], [6.1, 13.4], [0, 13.4]], atol=1e-3)


def test_crop_and_map_roundtrip_with_scale():
    d = build_court_data(SYN_CORNERS, 0.0, (1280, 720))
    scale = 0.5
    proc = np.zeros((360, 640, 3), np.uint8)  # khung đã thu nhỏ
    px, py = 500, 300  # điểm ở pixel gốc
    proc[int(py * scale) - 1:int(py * scale) + 2, int(px * scale) - 1:int(px * scale) + 2] = 255
    crop = crop_roi(proc, d.roi, scale)
    ys, xs = np.nonzero(crop[..., 0])
    assert len(xs) > 0
    back = roi_to_full(np.array([[xs.mean(), ys.mean()]]), d.roi, scale)[0]
    assert abs(back[0] - px) <= 2 and abs(back[1] - py) <= 2


def test_portrait_frame():
    corners = [[200, 500], [520, 500], [700, 1200], [20, 1200]]
    d = build_court_data(corners, 0.0, (720, 1280))
    x0, y0, x1, y1 = d.roi
    assert 0 <= x0 < x1 <= 720 and 0 <= y0 < y1 <= 1280


def test_roi_includes_airspace_above_court():
    # Cầu bay cao hơn mặt sân nhiều và đầu người phía xa nằm trên đường biên xa: ROI không được cắt phía trên.
    corners = [[1100, 1180], [2050, 1180], [3500, 2100], [150, 2100]]
    d = build_court_data(corners, 0.0, (3840, 2160))
    assert d.roi[1] == 0
    assert d.roi[3] == 2160 and d.roi[0] == 0


def test_person_roi_excludes_stands_but_keeps_far_players_heads():
    from app.analysis.court_stage import person_roi

    corners = [[663, 530], [1298, 530], [1553, 987], [405, 987]]  # sân trong bản phát sóng 1920x1080
    d = build_court_data(corners, 0.0, (1920, 1080))
    x0, y0, x1, y1 = person_roi(d)
    assert (x0, x1, y1) == (d.roi[0], d.roi[2], d.roi[3])  # cùng chiều ngang và đáy với ROI cầu
    assert 530 - 0.6 * 457 <= y0 <= 530 - 0.4 * 457  # chừa ~nửa chiều cao sân cho đầu/cú nhảy người phía xa
    assert d.roi[1] == 0  # ROI cầu vẫn giữ khoảng không phía trên


def test_person_roi_never_negative():
    from app.analysis.court_stage import person_roi

    d = build_court_data(SYN_CORNERS, 0.0, (1280, 720))
    assert person_roi(d)[1] >= 0
