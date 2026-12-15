"""Điều phối các giai đoạn phân tích đánh đôi, lưu từng kết quả trung gian và cho phép chạy lại/tiếp tục.

Mỗi giai đoạn ghi tệp kết quả nguyên tử rồi mới ghi dấu hoàn tất `done/<giai đoạn>`. Một giai đoạn được bỏ
qua chỉ khi có dấu VÀ đủ tệp. Giai đoạn nào phải chạy thì mọi giai đoạn sau nó cũng chạy lại (đầu vào đã đổi).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
import time
from pathlib import Path
from typing import Callable

from .court_stage import court_model, crop_roi, person_roi
from .identity import assign_slots
from .params import AnalysisParams
from .person_detector import PersonDetection, PersonPoseDetector, load_persons, save_persons
from .render_doubles import render_doubles
from .schema import (CourtData, Rally, Shot, ShuttleData, SlotTrack, read_artifact, write_artifact)
from .shot_types import apply_types
from .shots import detect_shots
from .shuttle_detector import ShuttleDetector
from .stats import compute_stats
from .video_io import iter_frames, probe_video
from .court_stage import build_court_data

STAGES = ("court", "shuttle", "persons", "identity", "shots", "stats", "render")
OVERLAY = "overlay.mp4"
_FILES = {
    "court": ("court.json",), "shuttle": ("shuttle.json",), "persons": ("persons.npz",),
    "identity": ("tracks.json",), "shots": ("shots.json", "rallies.json"), "stats": ("stats.json",),
    "render": (OVERLAY,),
}
# Tỉ trọng tiến độ: hai giai đoạn dùng mô hình chiếm gần hết thời gian, dựng video đứng thứ ba.
_WEIGHT = {"court": 0.02, "shuttle": 0.39, "persons": 0.36, "identity": 0.05, "shots": 0.05, "stats": 0.03,
           "render": 0.10}
_START = {s: sum(_WEIGHT[t] for t in STAGES[:i]) for i, s in enumerate(STAGES)}


@dataclass
class AnalysisRequest:
    video: Path
    corners_px: list[list[float]]
    rotation_deg: float = 0.0
    names: dict[int, str] = field(default_factory=dict)
    weight_kg: float = 65.0


def _mark(done: Path, stage: str) -> None:
    done.mkdir(parents=True, exist_ok=True)
    tmp = done / f"{stage}.tmp"
    tmp.write_text("ok", encoding="utf-8")
    os.replace(tmp, done / stage)


def run_analysis(
    job_dir: Path,
    req: AnalysisRequest,
    shuttle_detector: ShuttleDetector,
    person_detector: PersonPoseDetector,
    report: Callable[[float, str], None],
    log: Callable[[str], None],
    start_stage: str | None = None,
    params: AnalysisParams | None = None,
) -> None:
    if start_stage is not None and start_stage not in STAGES:
        raise ValueError(f"Giai đoạn không hợp lệ: {start_stage}")
    p = params or AnalysisParams()
    out = Path(job_dir) / "analysis"
    done = out / "done"
    out.mkdir(parents=True, exist_ok=True)

    if start_stage is not None:
        for s in STAGES[STAGES.index(start_stage):]:
            (done / s).unlink(missing_ok=True)

    last = [0.0]

    def progress(frac: float, msg: str) -> None:
        last[0] = max(last[0], min(1.0, frac))  # không bao giờ giảm
        report(last[0], msg)

    meta = probe_video(req.video, req.rotation_deg)
    names = {int(k): v for k, v in req.names.items()}
    rerun = False  # đã có giai đoạn phải chạy lại: mọi giai đoạn sau cũng chạy lại

    def needed(stage: str) -> bool:
        nonlocal rerun
        complete = (done / stage).exists() and all((out / f).exists() for f in _FILES[stage])
        if not complete:
            rerun = True
        return rerun

    def step(stage: str, frac_in_stage: float, msg: str) -> None:
        progress(_START[stage] + _WEIGHT[stage] * frac_in_stage, msg)

    t0: dict[str, float] = {}

    def begin(stage: str) -> None:
        t0[stage] = time.monotonic()

    def finish(stage: str, frames: int | None = None) -> None:
        """Log thời gian của bước vừa chạy (để biết nghẽn ở đâu khi máy chậm)."""
        dt = time.monotonic() - t0.pop(stage)
        rate = f", {frames / dt:.1f} frame/s" if frames and dt > 0 else ""
        log(f"Xong bước {stage} sau {dt:.1f} s{rate}")

    def load_court() -> CourtData:
        return CourtData.from_dict(read_artifact(out / "court.json")["court"])

    # 1. Sân
    if needed("court"):
        begin("court")
        step("court", 0.0, "Chuẩn bị sân")
        court = build_court_data(req.corners_px, req.rotation_deg, (meta.width, meta.height))
        write_artifact(out / "court.json", {"court": court.to_dict()})
        _mark(done, "court")
        finish("court")
    step("court", 1.0, "Đã xác định sân")

    # 2. Cầu
    if needed("shuttle"):
        begin("shuttle")
        step("shuttle", 0.0, "Theo dõi cầu")
        try:
            shuttle = shuttle_detector.detect(
                req.video, meta, load_court(), out / "work", log,
                lambda f: step("shuttle", f, "Theo dõi cầu"),
            )
        finally:
            shuttle_detector.close()  # nhả VRAM trước khi sang giai đoạn người
        write_artifact(out / "shuttle.json", shuttle.to_dict())
        _mark(done, "shuttle")
        finish("shuttle", meta.n_frames)
    step("shuttle", 1.0, "Đã theo dõi cầu")

    # 3. Người
    if needed("persons"):
        begin("persons")
        court = load_court()
        proi = person_roi(court)  # không lấy khán đài: nhanh hơn nhiều, người chơi vẫn đủ
        frames_dets: list[list[PersonDetection]] = []
        step("persons", 0.0, "Phát hiện người chơi")
        try:
            info = getattr(person_detector, "device_info", None)
            if info is not None:
                for msg in info():
                    log(msg)
            for i, frame in enumerate(iter_frames(req.video, meta)):
                dets = person_detector.detect(crop_roi(frame, proi, meta.scale))
                frames_dets.append([d.to_full(proi, meta.scale) for d in dets])
                if i % 10 == 0:
                    step("persons", min(1.0, (i + 1) / max(meta.n_frames, 1)), "Phát hiện người chơi")
        finally:
            person_detector.close()
        frames_dets = (frames_dets + [[] for _ in range(meta.n_frames)])[: meta.n_frames]  # khớp độ dài với cầu
        save_persons(out / "persons.npz", frames_dets)
        _mark(done, "persons")
        finish("persons", meta.n_frames)
    step("persons", 1.0, "Đã phát hiện người chơi")

    # 4. Danh tính
    if needed("identity"):
        begin("identity")
        step("identity", 0.0, "Gán danh tính 4 người chơi")
        tracks = assign_slots(load_persons(out / "persons.npz"), court_model(load_court()), meta.fps, p)
        write_artifact(out / "tracks.json", {"fps": meta.fps, "tracks": {str(k): t.to_dict() for k, t in tracks.items()}})
        _mark(done, "identity")
        finish("identity")
    step("identity", 1.0, "Đã gán danh tính")

    def load_tracks() -> dict[int, SlotTrack]:
        return {int(k): SlotTrack.from_dict(v) for k, v in read_artifact(out / "tracks.json")["tracks"].items()}

    # 5. Cú đánh
    if needed("shots"):
        begin("shots")
        step("shots", 0.0, "Phát hiện cú đánh")
        court = court_model(load_court())
        tracks, shuttle = load_tracks(), ShuttleData.from_dict(read_artifact(out / "shuttle.json"))
        shots, rallies = detect_shots(meta, shuttle, tracks, court, p)
        shots = apply_types(shots, shuttle, tracks, court, meta, p)
        write_artifact(out / "shots.json", {"shots": [s.to_dict() for s in shots]})
        write_artifact(out / "rallies.json", {"rallies": [r.to_dict() for r in rallies]})
        _mark(done, "shots")
        finish("shots")
    step("shots", 1.0, "Đã phát hiện cú đánh")

    # 6. Thống kê
    if needed("stats"):
        begin("stats")
        step("stats", 0.0, "Tính thống kê")
        shots = [Shot.from_dict(s) for s in read_artifact(out / "shots.json")["shots"]]
        rallies = [Rally.from_dict(r) for r in read_artifact(out / "rallies.json")["rallies"]]
        stats = compute_stats(load_tracks(), shots, rallies, meta, names, req.weight_kg, p)
        write_artifact(out / "stats.json", {"stats": stats})
        _mark(done, "stats")
        finish("stats")
    step("stats", 1.0, "Đã tính thống kê")

    # 7. Dựng video kết quả
    if needed("render"):
        begin("render")
        step("render", 0.0, "Dựng video")
        render_doubles(
            req.video, meta, load_court(), ShuttleData.from_dict(read_artifact(out / "shuttle.json")),
            load_tracks(), [Shot.from_dict(s) for s in read_artifact(out / "shots.json")["shots"]],
            [Rally.from_dict(r) for r in read_artifact(out / "rallies.json")["rallies"]],
            names, out / OVERLAY, lambda f: step("render", f, "Dựng video"), p,
        )
        _mark(done, "render")
        finish("render", meta.n_frames)
    progress(1.0, "Hoàn tất")
