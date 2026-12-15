"""Đọc video một lần: áp góc xoay và thu nhỏ ngay khi giải mã (video 4K quá nặng để xử lý nguyên bản)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np


@dataclass(frozen=True)
class VideoMeta:
    width: int  # kích thước khung ĐÃ XOAY ở độ phân giải gốc
    height: int
    fps: float
    n_frames: int
    rotation_deg: float  # theo chiều kim đồng hồ
    scale: float  # độ phân giải xử lý / độ phân giải gốc, <= 1

    @property
    def proc_size(self) -> tuple[int, int]:
        return (max(1, round(self.width * self.scale)), max(1, round(self.height * self.scale)))


def _quarter_turns(rotation_deg: float) -> int | None:
    """Số lần quay 90° nếu góc là bội của 90, ngược lại None (góc nghiêng bất kỳ)."""
    r = rotation_deg % 360
    return int(r // 90) if r % 90 == 0 else None


def probe_video(path: Path, rotation_deg: float = 0.0, max_side: int = 1280) -> VideoMeta:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("Không mở được video")
    raw_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    raw_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if n <= 0 or raw_w <= 0 or raw_h <= 0:
        raise ValueError("Video không có frame hợp lệ")
    q = _quarter_turns(rotation_deg)
    w, h = (raw_h, raw_w) if q in (1, 3) else (raw_w, raw_h)
    scale = min(1.0, max_side / max(w, h))
    return VideoMeta(w, h, fps, n, float(rotation_deg), scale)


def iter_frames(path: Path, meta: VideoMeta) -> Iterator[np.ndarray]:
    """Từng khung BGR đã thu nhỏ rồi xoay, kích thước meta.proc_size."""
    q = _quarter_turns(meta.rotation_deg)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError("Không mở được video")
    try:
        for _ in range(meta.n_frames):
            ok, frame = cap.read()
            if not ok:
                break
            if meta.scale < 1.0:
                h, w = frame.shape[:2]
                frame = cv2.resize(frame, (max(1, round(w * meta.scale)), max(1, round(h * meta.scale))),
                                   interpolation=cv2.INTER_AREA)
            if q == 1:
                frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            elif q == 2:
                frame = cv2.rotate(frame, cv2.ROTATE_180)
            elif q == 3:
                frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
            elif q is None:
                h, w = frame.shape[:2]
                # cv2: góc dương = ngược chiều kim đồng hồ, nên đổi dấu để quay theo chiều kim đồng hồ
                m = cv2.getRotationMatrix2D((w / 2, h / 2), -meta.rotation_deg, 1.0)
                frame = cv2.warpAffine(frame, m, (w, h))
            yield frame
    finally:
        cap.release()
