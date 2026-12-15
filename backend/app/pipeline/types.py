"""Cấu trúc dữ liệu dùng chung giữa các bước của pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

PLAYER_IDS = ("P1", "P2")  # P1 = phía gần camera, P2 = phía xa camera (đánh đơn)


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    n_frames: int


@dataclass
class ShuttleTrack:
    """Vị trí cầu theo từng frame (pixel). vis=0 nghĩa là không thấy."""

    x: np.ndarray  # (N,)
    y: np.ndarray  # (N,)
    vis: np.ndarray  # (N,) bool


@dataclass
class PlayerTrack:
    """Một người chơi, theo từng frame. Giá trị NaN = không phát hiện."""

    pid: str
    foot_px: np.ndarray  # (N, 2) điểm chân (giữa hai mắt cá, hoặc đáy bbox)
    bbox: np.ndarray  # (N, 4) x1, y1, x2, y2
    wrists: np.ndarray  # (N, 2, 2) cổ tay trái, phải (pixel), NaN nếu không tin cậy

    @property
    def n(self) -> int:
        return len(self.foot_px)


@dataclass
class Hit:
    frame: int
    time_s: float
    player: str
    rally: int
    shot_no: int  # thứ tự cú trong pha cầu (bắt đầu từ 1)
    shuttle_px: tuple[float, float]
    court_m: tuple[float, float]  # vị trí chân người đánh trên sân
    speed_kmh: float | None = None  # tốc độ ước lượng của cú này (tới cú kế tiếp)


@dataclass
class Rally:
    rally: int
    start_frame: int
    end_frame: int
    n_shots: int


@dataclass
class Analysis:
    info: VideoInfo
    names: dict[str, str]
    players_court: dict[str, np.ndarray] = field(default_factory=dict)  # pid -> (N,2) mét, đã làm mượt
    hits: list[Hit] = field(default_factory=list)
    rallies: list[Rally] = field(default_factory=list)
    stats: dict = field(default_factory=dict)
