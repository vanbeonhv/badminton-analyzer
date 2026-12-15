"""Giới hạn toạ độ góc sân: camera đặt ở góc sân thường để góc gần nằm xa ngoài khung hình."""
from app.pipeline.geometry import validate_corners

W, H = 1280, 720


def test_near_corner_far_below_frame_is_accepted():
    # góc gần-trái nằm dưới đáy khung 70% chiều cao (camera ở góc sân, như ảnh màn chọn góc)
    corners = [[650, 260], [880, 260], [1270, 560], [140, 1224]]
    assert validate_corners(corners, W, H) is None


def test_real_corner_camera_close_to_near_baseline_is_accepted():
    # Video thật 1920x1080, camera đứng gần sát biên cuối phía gần: góc gần-phải thấp hơn đáy khung ~2 lần
    # chiều cao khung, góc gần-trái lệch trái hơn nửa chiều rộng (dựng từ 9 giao điểm vạch sân).
    corners = [[1024, 548], [1684, 587], [1597, 2172], [-1008, 966]]
    assert validate_corners(corners, 1920, 1080) is None


def test_corner_beyond_limit_is_rejected():
    corners = [[650, 260], [880, 260], [1270, 560], [140, int(H * 2.6)]]
    assert validate_corners(corners, W, H) == "Tọa độ góc nằm quá xa khung hình."
