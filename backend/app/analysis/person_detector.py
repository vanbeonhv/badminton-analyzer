"""Phát hiện người + pose (rtmlib/RTMPose, onnxruntime) và các hàm dùng chung cho bước danh tính.

Giấy phép: rtmlib Apache-2.0, onnxruntime MIT. Không dùng ultralytics (AGPL).
"""
from __future__ import annotations

import gc
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from ..config import COURT_L, COURT_W
from ..pipeline.geometry import Court
from .court_stage import roi_to_full

KP_CONF = 0.3
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, L_ANKLE, R_ANKLE = 5, 6, 11, 12, 15, 16  # thứ tự COCO
HIST_BINS = 16  # mỗi kênh H, S, V -> 48 chiều


@dataclass(eq=False)
class PersonDetection:
    bbox: np.ndarray  # (4,) x1, y1, x2, y2
    keypoints: np.ndarray  # (17,3) x, y, score
    appearance: np.ndarray  # (48,) chuẩn hoá L1 (tổng bằng 1)

    def to_full(self, roi: tuple[int, int, int, int], scale: float) -> "PersonDetection":
        """Toạ độ trong ảnh ROI đã thu nhỏ -> pixel gốc của khung đầy đủ."""
        bbox = roi_to_full(self.bbox.reshape(2, 2), roi, scale).reshape(4)
        kp = self.keypoints.copy()
        kp[:, :2] = roi_to_full(kp[:, :2], roi, scale)
        return PersonDetection(bbox, kp, self.appearance)


class PersonPoseDetector(Protocol):
    def detect(self, frame: np.ndarray) -> list[PersonDetection]: ...
    def close(self) -> None: ...


def foot_point(d: PersonDetection) -> np.ndarray:
    """Trung bình các mắt cá chân đủ tin cậy, nếu không có thì giữa đáy bbox."""
    pts = [d.keypoints[i, :2] for i in (L_ANKLE, R_ANKLE) if d.keypoints[i, 2] >= KP_CONF]
    if pts:
        return np.mean(pts, axis=0)
    return np.array([(d.bbox[0] + d.bbox[2]) / 2, d.bbox[3]])


def filter_on_court(
    dets: list[PersonDetection], court: Court, margin_m: float = 1.0, back_margin_m: float | None = None
) -> list[PersonDetection]:
    """Giữ người có chân trong sân, cộng lề `margin_m` hai bên và `back_margin_m` (mặc định bằng margin_m) sau biên cuối."""
    back = margin_m if back_margin_m is None else back_margin_m
    if not dets:
        return []
    xy = court.to_court(np.array([foot_point(d) for d in dets]))
    return [
        d for d, (x, y) in zip(dets, xy)
        if -margin_m <= x <= COURT_W + margin_m and -back <= y <= COURT_L + back
    ]


def _torso_box(bbox: np.ndarray, kp: np.ndarray) -> tuple[int, int, int, int]:
    idx = (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)
    if all(kp[i, 2] >= KP_CONF for i in idx):
        xs, ys = kp[list(idx), 0], kp[list(idx), 1]
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    else:  # không có vai/hông: lấy nửa trên giữa của bbox
        w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x0, x1 = bbox[0] + 0.25 * w, bbox[2] - 0.25 * w
        y0, y1 = bbox[1] + 0.2 * h, bbox[1] + 0.55 * h
    dx, dy = 0.1 * (x1 - x0), 0.1 * (y1 - y0)  # thu vào một chút để bỏ viền tay/nền
    return int(x0 + dx), int(y0 + dy), int(x1 - dx), int(y1 - dy)


def torso_histogram(frame: np.ndarray, bbox: np.ndarray, keypoints: np.ndarray) -> np.ndarray:
    """Histogram màu H, S, V (16 bin mỗi kênh) của vùng thân, chuẩn hoá để tổng bằng 1."""
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = _torso_box(np.asarray(bbox, float), keypoints)
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    uniform = np.full(3 * HIST_BINS, 1.0 / (3 * HIST_BINS))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return uniform
    hsv = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    parts = []
    for ch, rng in enumerate((180, 256, 256)):
        hist = cv2.calcHist([hsv], [ch], None, [HIST_BINS], [0, rng]).ravel()
        parts.append(hist / max(hist.sum(), 1e-9))
    return np.concatenate(parts) / 3.0


def save_persons(path: Path, frames_dets: list[list[PersonDetection]]) -> None:
    """Ghi nguyên tử (.tmp rồi đổi tên) dạng .npz."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    flat = [d for f in frames_dets for d in f]
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fh:
        np.savez_compressed(
            fh, counts=np.array([len(f) for f in frames_dets], dtype=np.int64),
            bbox=np.array([d.bbox for d in flat], dtype=float).reshape(-1, 4),
            keypoints=np.array([d.keypoints for d in flat], dtype=float).reshape(-1, 17, 3),
            appearance=np.array([d.appearance for d in flat], dtype=float).reshape(-1, 3 * HIST_BINS),
        )
    os.replace(tmp, path)


def load_persons(path: Path) -> list[list[PersonDetection]]:
    z = np.load(Path(path))
    counts, bbox, kps, app = z["counts"], z["bbox"], z["keypoints"], z["appearance"]  # mỗi lần z[...] là giải nén lại
    out, k = [], 0
    for c in counts:
        out.append([PersonDetection(bbox[k + i], kps[k + i], app[k + i]) for i in range(int(c))])
        k += int(c)
    return out


def describe_ort_providers(providers: list[str], requested: str) -> list[str]:
    """Dòng log cho thiết bị onnxruntime THỰC SỰ dùng (nó lặng lẽ lùi về CPU khi không nạp được CUDA)."""
    out = [f"Phát hiện người: onnxruntime dùng {', '.join(providers) or '?'}"]
    if requested.startswith("cuda") and (not providers or providers[0] == "CPUExecutionProvider"):
        out.append("CẢNH BÁO: onnxruntime đang chạy bằng CPU dù đã yêu cầu CUDA — bước phát hiện người sẽ rất chậm. "
                   "Kiểm tra đã cài onnxruntime-gpu (không cài kèm gói onnxruntime thường) và các gói nvidia-*-cu12.")
    return out


class RtmlibDetector:
    """YOLOX-m (người) + RTMPose-m body7 (17 điểm COCO) qua onnxruntime. Khởi tạo model ở lần gọi đầu."""

    def __init__(self, device: str | None = None, mode: str = "balanced"):
        self.device = device or os.environ.get("BW_ORT_DEVICE", "cuda")
        self.mode = mode
        self._body = None

    def _ensure(self):
        if self._body is None:
            if self.device.startswith("cuda"):
                import onnxruntime

                onnxruntime.preload_dlls()  # nạp thư viện CUDA 12 từ gói nvidia-*-cu12
            from rtmlib import Body

            self._body = Body(mode=self.mode, backend="onnxruntime", device=self.device)
        return self._body

    def detect(self, frame: np.ndarray) -> list[PersonDetection]:
        body = self._ensure()
        bboxes = body.det_model(frame)
        if len(bboxes) == 0:
            return []
        kps, scores = body.pose_model(frame, bboxes=bboxes)
        out = []
        for b, k, s in zip(bboxes, kps, scores):
            kp = np.concatenate([np.asarray(k, float), np.asarray(s, float)[:, None]], axis=1)[:17]
            box = np.asarray(b[:4], float)
            out.append(PersonDetection(box, kp, torso_histogram(frame, box, kp)))
        return out

    def device_info(self) -> list[str]:
        body = self._ensure()
        return describe_ort_providers(list(body.det_model.session.get_providers()), self.device)

    def close(self) -> None:
        self._body = None
        gc.collect()
