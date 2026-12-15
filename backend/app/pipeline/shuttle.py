"""Theo dõi cầu: gọi TrackNetV3 (subprocess) rồi đọc file CSV kết quả."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Callable

import numpy as np

from .. import config
from .types import ShuttleTrack, VideoInfo


def run_tracknet(video: Path, out_dir: Path, info: VideoInfo, log: Callable[[str], None]) -> ShuttleTrack:
    """Chạy TrackNetV3/predict.py và đọc <tên video>_ball.csv.

    Lưu ý: predict.py của TrackNetV3 suy ra tên file bằng cách cắt 4 ký tự cuối
    (".mp4"), nên video đầu vào PHẢI là .mp4 và ta truyền đường dẫn dùng dấu "/".
    """
    import pandas as pd

    if video.suffix.lower() != ".mp4":
        raise ValueError("TrackNetV3 cần video .mp4")
    for p in (config.TRACKNET_DIR / "predict.py", config.TRACKNET_CKPT, config.INPAINT_CKPT):
        if not p.exists():
            raise FileNotFoundError(
                f"Thiếu {p}. Chạy ./setup.sh để clone TrackNetV3 và đặt checkpoint vào ckpts/."
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    py = os.environ.get("BW_TRACKNET_PYTHON", sys.executable)
    cmd = [
        py, "predict.py",
        "--video_file", video.resolve().as_posix(),
        "--tracknet_file", config.TRACKNET_CKPT.resolve().as_posix(),
        "--inpaintnet_file", config.INPAINT_CKPT.resolve().as_posix(),
        "--save_dir", out_dir.resolve().as_posix(),
        # GPU ít VRAM (vd 2 GB) cần giảm: BW_TRACKNET_BATCH=2
        "--batch_size", os.environ.get("BW_TRACKNET_BATCH", "16"),
    ]
    log("TrackNetV3: bắt đầu theo dõi cầu…")
    proc = subprocess.run(cmd, cwd=config.TRACKNET_DIR, capture_output=True, text=True)
    if proc.returncode != 0 and "weights_only" in (proc.stderr or ""):
        # PyTorch >= 2.6 mặc định chặn nạp checkpoint cũ. Checkpoint này lấy từ repo TrackNetV3
        # chính thức mà bạn tự tải, nên cho phép nạp kiểu cũ rồi thử lại một lần.
        log("PyTorch chặn nạp checkpoint (weights_only), thử lại với chế độ nạp cũ…")
        env = {**os.environ, "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"}
        proc = subprocess.run(cmd, cwd=config.TRACKNET_DIR, capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout)[-1500:]
        raise RuntimeError(f"TrackNetV3 lỗi (mã {proc.returncode}):\n{tail}")

    csv = out_dir / f"{video.stem}_ball.csv"
    if not csv.exists():
        raise FileNotFoundError(f"TrackNetV3 không tạo file {csv}")
    df = pd.read_csv(csv)
    return _csv_to_track(df, info.n_frames)


def _csv_to_track(df, n_frames: int) -> ShuttleTrack:
    x = np.full(n_frames, np.nan)
    y = np.full(n_frames, np.nan)
    vis = np.zeros(n_frames, dtype=bool)
    for f, v, px, py in zip(df["Frame"], df["Visibility"], df["X"], df["Y"]):
        f = int(f)
        if 0 <= f < n_frames and int(v) == 1:
            x[f], y[f], vis[f] = float(px), float(py), True
    return ShuttleTrack(x, y, vis)


def mock_shuttle(sc) -> ShuttleTrack:
    return sc.shuttle
