"""Chạy toàn bộ pipeline cho một job."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from .. import config
from . import events, render, synthetic
from .geometry import Court
from .types import VideoInfo


def probe(video: Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError("Không mở được video")
    info = VideoInfo(
        width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        fps=float(cap.get(cv2.CAP_PROP_FPS) or 30.0),
        n_frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
    )
    cap.release()
    if info.n_frames <= 0 or info.width <= 0:
        raise ValueError("Video không có frame hợp lệ")
    return info


# (tên bước, phần trăm tiến độ bắt đầu, độ rộng)
STAGES = {"shuttle": (0.00, 0.40), "players": (0.40, 0.35), "analyze": (0.75, 0.03), "render": (0.78, 0.22)}


def run_pipeline(
    job_dir: Path,
    corners: list[list[float]],
    names: dict[str, str],
    report: Callable[[float, str], None],
    log: Callable[[str], None],
) -> dict:
    video = job_dir / "input.mp4"
    info = probe(video)
    court = Court.from_json(corners)

    def stage(name: str, label: str) -> Callable[[float], None]:
        base, width = STAGES[name]
        return lambda frac: report(base + width * float(np.clip(frac, 0, 1)), label)

    if config.MOCK:
        log("CHẾ ĐỘ MOCK: dùng dữ liệu giả lập thay cho TrackNetV3/YOLO")
        sc = synthetic.build_scenario()
        if sc.info.n_frames != info.n_frames:
            raise ValueError("Chế độ mock chỉ chạy với video demo (scripts/make_demo_video.py)")
        shuttle, players = sc.shuttle, sc.players
        report(0.75, "Mock: bỏ qua phát hiện")
    else:
        from . import players as players_mod
        from . import shuttle as shuttle_mod

        report(0.0, "Theo dõi cầu (TrackNetV3)")
        shuttle = shuttle_mod.run_tracknet(video, job_dir / "shuttle", info, log)
        report(0.40, "Phát hiện người chơi")
        players = players_mod.detect_players(video, court, info, stage("players", "Phát hiện người chơi"), log)

    report(0.75, "Phân tích cú đánh")
    an = events.analyze(info, court, names, shuttle, players)
    log(f"Phát hiện {len(an.hits)} cú đánh trong {len(an.rallies)} pha cầu")

    report(0.78, "Dựng video")
    render.render_video(video, court, an, players, job_dir / "overlay.mp4", stage("render", "Dựng video"))

    result = {
        "video": {"width": info.width, "height": info.height, "fps": info.fps, "n_frames": info.n_frames,
                  "duration_s": round(info.n_frames / info.fps, 2)},
        "names": names,
        "stats": an.stats,
        "hits": [
            {"frame": h.frame, "time_s": round(h.time_s, 2), "player": h.player, "rally": h.rally,
             "shot_no": h.shot_no, "speed_kmh": h.speed_kmh, "court_m": [round(h.court_m[0], 2), round(h.court_m[1], 2)]}
            for h in an.hits
        ],
    }
    (job_dir / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    report(1.0, "Hoàn tất")
    return result
