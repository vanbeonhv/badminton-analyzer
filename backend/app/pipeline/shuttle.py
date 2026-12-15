"""Theo dõi cầu: gọi TrackNetV3 (subprocess) rồi đọc file CSV kết quả."""
from __future__ import annotations

import os
import re
import subprocess
import sys
from pathlib import Path
from collections import deque
from typing import Callable

import numpy as np

from .. import config
from .types import ShuttleTrack, VideoInfo


# Tỉ trọng thời gian của từng giai đoạn trong predict.py (dò cầu là phần nặng nhất)
_PHASE_SPAN = {"tracknet": (0.0, 0.9), "inpaint": (0.9, 1.0)}
# Không neo đầu dòng: stderr (tqdm, không xuống dòng) và stdout dùng chung một pipe,
# nên dòng BWPROGRESS có thể bị dính sau đoạn "  0%|...| 0/116 [...]" của tqdm.
_PROGRESS_RE = re.compile(r"BWPROGRESS (\w+) (\d+) (\d+)")


def _run_streaming(cmd, cwd, env, progress: Callable[[float], None] | None, log) -> tuple[int, str]:
    """Chạy predict.py, đọc output theo thời gian thực; dòng BWPROGRESS -> progress(0..1)."""
    proc = subprocess.Popen(
        cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",  # text mode: \r của tqdm cũng ngắt dòng
    )
    tail: deque[str] = deque(maxlen=80)
    last_log = -1.0
    for line in proc.stdout:
        m = _PROGRESS_RE.search(line)
        rest = (line[: m.start()] + line[m.end():]) if m else line
        if rest.strip():
            tail.append(rest.rstrip())
        if not m:
            continue
        phase, done, total = m.group(1), int(m.group(2)), int(m.group(3))
        lo, hi = _PHASE_SPAN.get(phase, (0.0, 1.0))
        frac = lo + (hi - lo) * (done / max(total, 1))
        if progress:
            progress(frac)
        if frac - last_log >= 0.05 or done == total:  # log thưa để không tràn
            last_log = frac
            log(f"TrackNetV3 [{phase}] {done}/{total} ({frac * 100:.0f}%)")
    return proc.wait(), "\n".join(tail)


def run_tracknet(video: Path, out_dir: Path, info: VideoInfo, log: Callable[[str], None],
                 progress: Callable[[float], None] | None = None) -> ShuttleTrack:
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
    code, out = _run_streaming(cmd, config.TRACKNET_DIR, None, progress, log)
    if code != 0 and "weights_only" in out:
        # PyTorch >= 2.6 mặc định chặn nạp checkpoint cũ. Checkpoint này lấy từ repo TrackNetV3
        # chính thức mà bạn tự tải, nên cho phép nạp kiểu cũ rồi thử lại một lần.
        log("PyTorch chặn nạp checkpoint (weights_only), thử lại với chế độ nạp cũ…")
        env = {**os.environ, "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1"}
        code, out = _run_streaming(cmd, config.TRACKNET_DIR, env, progress, log)
    if code != 0:
        raise RuntimeError(f"TrackNetV3 lỗi (mã {code}):\n{out[-1500:]}")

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
