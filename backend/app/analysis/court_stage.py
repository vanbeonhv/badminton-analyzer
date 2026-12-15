"""Giai đoạn sân: 4 góc -> homography (tái dùng pipeline.geometry.Court) và vùng cắt (ROI) quanh sân."""
from __future__ import annotations

import numpy as np

from ..config import NET_Y
from ..pipeline.geometry import Court, validate_corners
from .schema import CourtData

MIN_ROI_SIDE = 16


def build_court_data(
    corners_px: list[list[float]],
    rotation_deg: float,
    frame_size: tuple[int, int],
    margin_ratio: float = 0.10,
) -> CourtData:
    """corners_px và frame_size theo khung ĐÃ XOAY, độ phân giải gốc. ROI cắt theo khung, không bao giờ rỗng."""
    w, h = frame_size
    err = validate_corners(corners_px, w, h)
    if err:
        raise ValueError(err)
    pts = np.asarray(corners_px, dtype=float)
    (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
    mx, my = (x1 - x0) * margin_ratio, (y1 - y0) * margin_ratio
    # Phía trên giữ hết tới mép khung: cầu bay cao hơn mặt sân nhiều, đầu người phía xa nằm trên biên xa.
    rx0, ry0 = int(max(0, np.floor(x0 - mx))), 0
    rx1, ry1 = int(min(w, np.ceil(x1 + mx))), int(min(h, np.ceil(y1 + my)))
    if rx1 - rx0 < MIN_ROI_SIDE or ry1 - ry0 < MIN_ROI_SIDE:
        raise ValueError("Sân nằm ngoài khung hình, hãy bấm lại 4 góc.")
    return CourtData(
        corners_px=[[float(x), float(y)] for x, y in pts], rotation_deg=float(rotation_deg),
        roi=(rx0, ry0, rx1, ry1), net_y_m=float(NET_Y), frame_size=(int(w), int(h)),
    )


def court_model(data: CourtData) -> Court:
    return Court(np.asarray(data.corners_px, dtype=np.float32))


def _origin(roi: tuple[int, int, int, int], scale: float) -> np.ndarray:
    return np.array([round(roi[0] * scale), round(roi[1] * scale)], dtype=float)


def crop_roi(frame: np.ndarray, roi: tuple[int, int, int, int], scale: float) -> np.ndarray:
    """Cắt vùng ROI (pixel gốc) trên khung đã thu nhỏ theo `scale`."""
    ox, oy = _origin(roi, scale).astype(int)
    ex, ey = int(round(roi[2] * scale)), int(round(roi[3] * scale))
    return frame[oy:ey, ox:ex]


def roi_to_full(xy: np.ndarray, roi: tuple[int, int, int, int], scale: float) -> np.ndarray:
    """Toạ độ trong ảnh đã cắt (đã thu nhỏ) -> pixel gốc của khung đầy đủ."""
    return (np.asarray(xy, dtype=float) + _origin(roi, scale)) / scale


PERSON_HEAD_RATIO = 0.5


def person_roi(data: CourtData, head_ratio: float = PERSON_HEAD_RATIO) -> tuple[int, int, int, int]:
    """ROI cho phát hiện người: như ROI cầu nhưng mép trên chỉ cao hơn biên xa `head_ratio` x chiều cao sân trong ảnh.

    ROI cầu giữ tới mép khung (cầu bay cao), còn nếu cho cả khán đài vào thì detector người tìm thấy hàng trăm
    khán giả và pose chạy chậm gấp nhiều lần. Nửa chiều cao sân đủ cho đầu và cú bật nhảy của người phía xa.
    """
    ys = np.asarray(data.corners_px, dtype=float)[:, 1]
    top = int(max(0, np.floor(ys.min() - head_ratio * (ys.max() - ys.min()))))
    x0, _, x1, y1 = data.roi
    return (x0, min(top, y1 - MIN_ROI_SIDE), x1, y1)
