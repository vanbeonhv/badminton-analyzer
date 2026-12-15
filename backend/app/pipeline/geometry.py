"""Homography giữa pixel và tọa độ sân (mét).

Hệ tọa độ sân: x chạy ngang sân 0..6.1, y chạy dọc sân 0..13.4.
y = 0 là đường biên cuối PHÍA XA camera, y = 13.4 là đường biên cuối PHÍA GẦN camera.
Lưới ở y = 6.7.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import cv2
import numpy as np

from ..config import COURT_L, COURT_W

# Thứ tự người dùng bấm 4 góc ngoài của sân đôi trên khung hình:
# xa-trái, xa-phải, gần-phải, gần-trái
CORNER_ORDER = ("far_left", "far_right", "near_right", "near_left")
COURT_CORNERS_M = np.array(
    [[0.0, 0.0], [COURT_W, 0.0], [COURT_W, COURT_L], [0.0, COURT_L]], dtype=np.float32
)


@dataclass
class Court:
    corners_px: np.ndarray  # (4, 2)

    def __post_init__(self) -> None:
        self.corners_px = np.asarray(self.corners_px, dtype=np.float32).reshape(4, 2)
        self.h_px2m = cv2.getPerspectiveTransform(self.corners_px, COURT_CORNERS_M)
        self.h_m2px = cv2.getPerspectiveTransform(COURT_CORNERS_M, self.corners_px)

    # ---- chuyển đổi -------------------------------------------------
    def to_court(self, pts: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        arr = np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(arr, self.h_px2m).reshape(-1, 2)

    def to_px(self, pts_m: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
        arr = np.asarray(pts_m, dtype=np.float32).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(arr, self.h_m2px).reshape(-1, 2)

    def contains_px(self, pt: Sequence[float], margin_m: float = 1.5) -> bool:
        """Điểm chân có nằm trong sân (cộng thêm biên margin_m mét) không."""
        x, y = self.to_court([pt])[0]
        return (-margin_m <= x <= COURT_W + margin_m) and (-margin_m <= y <= COURT_L + margin_m)

    # ---- (de)serialize ---------------------------------------------
    def to_json(self) -> list[list[float]]:
        return self.corners_px.tolist()

    @staticmethod
    def from_json(data: Iterable[Iterable[float]]) -> "Court":
        return Court(np.array(list(data), dtype=np.float32))


CORNER_OUTSIDE = 1.5


def validate_corners(corners: list[list[float]], width: int, height: int) -> str | None:
    """Trả về chuỗi lỗi (tiếng Việt) nếu 4 góc không hợp lệ, ngược lại None."""
    if len(corners) != 4 or any(len(c) != 2 for c in corners):
        return "Cần đúng 4 góc sân."
    pts = np.array(corners, dtype=np.float32)
    # Góc được nằm ngoài khung tới CORNER_OUTSIDE lần kích thước khung mỗi phía: camera ở góc sân, ngang ngực,
    # thường để góc gần nằm xa dưới đáy khung. Màn chọn góc cho bấm trong đúng giới hạn này.
    m = CORNER_OUTSIDE
    if (pts[:, 0] < -width * m).any() or (pts[:, 0] > width * (1 + m)).any():
        return "Tọa độ góc nằm quá xa khung hình."
    if (pts[:, 1] < -height * m).any() or (pts[:, 1] > height * (1 + m)).any():
        return "Tọa độ góc nằm quá xa khung hình."
    area = cv2.contourArea(pts)
    if area < 0.02 * width * height:
        return "Sân quá nhỏ so với khung hình, hãy bấm lại 4 góc."
    if not cv2.isContourConvex(pts.reshape(-1, 1, 2)):
        return "4 góc không tạo thành hình tứ giác lồi. Thứ tự: xa-trái, xa-phải, gần-phải, gần-trái."
    # góc xa phải nằm phía trên góc gần (y nhỏ hơn)
    if pts[:2, 1].mean() >= pts[2:, 1].mean():
        return "Hai góc XA phải nằm phía trên hai góc GẦN trong khung hình."
    return None
