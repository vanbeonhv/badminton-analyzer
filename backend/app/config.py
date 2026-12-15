"""Cấu hình chung. Mọi thứ đọc từ biến môi trường để dễ đổi khi chạy local."""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("BW_DATA_DIR", BASE_DIR / "data"))
JOBS_DIR = DATA_DIR / "jobs"

# Thư mục TrackNetV3 (clone từ github.com/qaz812345/TrackNetV3) và checkpoint
TRACKNET_DIR = Path(os.environ.get("BW_TRACKNET_DIR", BASE_DIR / "vendor" / "TrackNetV3"))
TRACKNET_CKPT = Path(os.environ.get("BW_TRACKNET_CKPT", TRACKNET_DIR / "ckpts" / "TrackNet_best.pt"))
INPAINT_CKPT = Path(os.environ.get("BW_INPAINT_CKPT", TRACKNET_DIR / "ckpts" / "InpaintNet_best.pt"))

# Model pose của ultralytics (tự tải lần đầu chạy)
POSE_MODEL = os.environ.get("BW_POSE_MODEL", "yolov8m-pose.pt")

# BW_MOCK=1: dùng dữ liệu giả lập thay cho TrackNetV3/YOLO, để test web mà không cần GPU
MOCK = os.environ.get("BW_MOCK", "0") == "1"

MAX_UPLOAD_MB = int(os.environ.get("BW_MAX_UPLOAD_MB", "1500"))
MAX_MINUTES = int(os.environ.get("BW_MAX_MINUTES", "15"))
ALLOWED_EXT = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm"}

# Kích thước sân chuẩn BWF (mét)
COURT_W = 6.1
COURT_L = 13.4
NET_Y = COURT_L / 2

JOBS_DIR.mkdir(parents=True, exist_ok=True)
