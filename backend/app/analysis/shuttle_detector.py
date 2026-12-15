"""Phát hiện cầu sau một giao diện thay thế được (giấy phép dữ liệu của checkpoint TrackNetV3 chưa rõ).

Bản cài đầu tiên bọc TrackNetV3 (chạy subprocess qua app.pipeline.shuttle.run_tracknet) trên VÙNG SÂN đã cắt.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Protocol

import cv2
import numpy as np

from ..pipeline.shuttle import run_tracknet
from ..pipeline.types import VideoInfo
from .court_stage import crop_roi, roi_to_full
from .schema import CourtData, ShuttleData
from .video_io import VideoMeta, iter_frames


class ShuttleDetector(Protocol):
    def detect(self, video: Path, meta: VideoMeta, court: CourtData, workdir: Path,
               log: Callable[[str], None], progress: Callable[[float], None] | None = None) -> ShuttleData: ...

    def close(self) -> None: ...


class TrackNetV3Detector:
    def __init__(self, runner: Callable = run_tracknet):
        self.runner = runner
        self.closed = False

    def detect(self, video: Path, meta: VideoMeta, court: CourtData, workdir: Path,
               log: Callable[[str], None], progress: Callable[[float], None] | None = None) -> ShuttleData:
        """progress(0..1): 0-5% cắt ROI, 5-100% TrackNetV3."""
        report = progress or (lambda f: None)
        workdir.mkdir(parents=True, exist_ok=True)
        roi_video = workdir / "shuttle_roi.mp4"  # TrackNetV3 yêu cầu .mp4
        writer, size, count = None, (0, 0), 0
        for frame in iter_frames(video, meta):
            crop = crop_roi(frame, court.roi, meta.scale)
            crop = crop[: crop.shape[0] // 2 * 2, : crop.shape[1] // 2 * 2]  # codec mp4 cần kích thước chẵn; gốc ROI không đổi
            if writer is None:
                size = (crop.shape[1], crop.shape[0])
                writer = cv2.VideoWriter(str(roi_video), cv2.VideoWriter_fourcc(*"mp4v"), meta.fps, size)
            writer.write(crop)
            count += 1
            if count % 50 == 0:
                report(0.05 * min(count / max(meta.n_frames, 1), 1.0))
        if writer is None:
            raise ValueError("Không đọc được frame nào từ video")
        writer.release()

        info = VideoInfo(width=size[0], height=size[1], fps=meta.fps, n_frames=count)
        report(0.05)
        track = self.runner(roi_video, workdir / "shuttle", info, log, progress=lambda f: report(0.05 + 0.95 * f))

        n = meta.n_frames
        x, y, vis = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, dtype=bool)
        m = min(n, len(track.vis))
        full = roi_to_full(np.stack([track.x[:m], track.y[:m]], axis=1), court.roi, meta.scale)
        seen = np.asarray(track.vis[:m], dtype=bool)
        x[:m] = np.where(seen, full[:, 0], np.nan)
        y[:m] = np.where(seen, full[:, 1], np.nan)
        vis[:m] = seen
        return ShuttleData(meta.fps, x, y, vis)

    def close(self) -> None:
        self.closed = True
