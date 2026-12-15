"""Giới hạn toạ độ góc sân: camera đặt ở góc sân thường để góc gần nằm xa ngoài khung hình."""
from app.pipeline.geometry import validate_corners

W, H = 1280, 720


def test_near_corner_far_below_frame_is_accepted():
    # góc gần-trái nằm dưới đáy khung 70% chiều cao (camera ở góc sân, như ảnh màn chọn góc)
    corners = [[650, 260], [880, 260], [1270, 560], [140, 1224]]
    assert validate_corners(corners, W, H) is None


def test_corner_beyond_one_frame_outside_is_rejected():
    corners = [[650, 260], [880, 260], [1270, 560], [140, int(H * 2.1)]]
    assert validate_corners(corners, W, H) == "Tọa độ góc nằm quá xa khung hình."
