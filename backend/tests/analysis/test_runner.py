import json
import os

import numpy as np
import pytest

from app.analysis.court_stage import build_court_data, person_roi
from app.analysis.runner import STAGES, AnalysisRequest, run_analysis
from app.analysis.schema import read_artifact
from app.analysis.synthetic4 import (PORTRAIT_CORNERS, PORTRAIT_SIZE, FakePersonDetector, FakeShuttleDetector,
                                     build_scenario4, rotate_scenario4, write_video4)
from app.analysis.video_io import probe_video
from app.pipeline.synthetic import SYN_CORNERS

NAMES = {1: "Anh Tú", 2: "Bình", 3: "Chi", 4: "Dũng"}


def _setup(tmp_path, sc=None, rotation=0.0, stored=None):
    """Trả (video, request, shuttle_fake, person_fake, job_dir). `stored` là kịch bản dùng để vẽ tệp video."""
    sc = sc or build_scenario4()
    video = tmp_path / "in.mp4"
    write_video4(video, stored or sc)
    meta = probe_video(video, rotation)
    corners = sc.court.corners_px.tolist()
    court = build_court_data(corners, rotation, (meta.width, meta.height))
    req = AnalysisRequest(video, corners, rotation, dict(NAMES), 65.0)
    return video, req, FakeShuttleDetector(sc), FakePersonDetector(sc, person_roi(court), meta.scale), tmp_path / "job"


def _run(job, req, shuttle, persons, **kw):
    prog = []
    run_analysis(job, req, shuttle, persons, lambda f, m: prog.append((f, m)), lambda s: None, **kw)
    return prog


def _fresh(sc, req):
    meta = probe_video(req.video, req.rotation_deg)
    court = build_court_data(req.corners_px, req.rotation_deg, (meta.width, meta.height))
    return FakeShuttleDetector(sc), FakePersonDetector(sc, person_roi(court), meta.scale)


def test_full_run_writes_all_artifacts(tmp_path):
    sc = build_scenario4()
    _, req, sh, pe, job = _setup(tmp_path, sc)
    _run(job, req, sh, pe)
    out = job / "analysis"
    for name in ("court.json", "shuttle.json", "persons.npz", "tracks.json", "shots.json", "rallies.json", "stats.json"):
        assert (out / name).exists(), name
    assert sorted(p.name for p in (out / "done").iterdir()) == sorted(STAGES)
    stats = read_artifact(out / "stats.json")["stats"]
    assert sorted(stats["players"]) == ["1", "2", "3", "4"]
    assert stats["players"]["1"]["name"] == "Anh Tú"
    shots = read_artifact(out / "shots.json")["shots"]
    assert len(shots) == 12 and all("type" in s for s in shots)
    assert shots[0]["type"] == "serve"
    assert "Anh Tú" in (out / "stats.json").read_text(encoding="utf-8")  # UTF-8 thật, không escape

    # video kết quả: H.264 phát được, đủ frame, ở độ phân giải xử lý
    import cv2
    meta = probe_video(req.video, req.rotation_deg)
    cap = cv2.VideoCapture(str(out / "overlay.mp4"))
    assert cap.isOpened()
    got = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
           int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
    cap.release()
    assert got == (*meta.proc_size, meta.n_frames)
    assert not (out / "overlay.raw.mp4").exists()  # file tạm đã dọn


def test_second_run_skips_completed_stages(tmp_path):
    sc = build_scenario4()
    _, req, sh, pe, job = _setup(tmp_path, sc)
    _run(job, req, sh, pe)
    assert sh.calls == 1 and pe.calls == sc.meta.n_frames
    sh2, pe2 = _fresh(sc, req)
    _run(job, req, sh2, pe2)
    assert sh2.calls == 0 and pe2.calls == 0


def test_start_stage_shots_recomputes_only_shots_and_stats(tmp_path):
    sc = build_scenario4()
    _, req, sh, pe, job = _setup(tmp_path, sc)
    _run(job, req, sh, pe)
    out = job / "analysis"
    before = {n: os.stat(out / n).st_mtime_ns for n in ("tracks.json", "shots.json", "stats.json")}
    sh2, pe2 = _fresh(sc, req)
    _run(job, req, sh2, pe2, start_stage="shots")
    assert sh2.calls == 0 and pe2.calls == 0
    after = {n: os.stat(out / n).st_mtime_ns for n in before}
    assert after["tracks.json"] == before["tracks.json"]
    assert after["shots.json"] > before["shots.json"] and after["stats.json"] > before["stats.json"]


def test_unknown_start_stage_rejected(tmp_path):
    _, req, sh, pe, job = _setup(tmp_path)
    with pytest.raises(ValueError):
        _run(job, req, sh, pe, start_stage="khong_co")  # "render" giờ là giai đoạn thật


def test_partial_artifact_is_not_done(tmp_path):
    sc = build_scenario4()
    _, req, sh, pe, job = _setup(tmp_path, sc)
    _run(job, req, sh, pe)
    out = job / "analysis"
    (out / "tracks.json").write_text('{"schema_version": 1, "tracks": {"1": {"slot"', encoding="utf-8")  # dở dang
    (out / "done" / "identity").unlink()
    sh2, pe2 = _fresh(sc, req)
    _run(job, req, sh2, pe2)
    assert sh2.calls == 0 and pe2.calls == 0
    tracks = read_artifact(out / "tracks.json")["tracks"]
    assert sorted(tracks) == ["1", "2", "3", "4"]
    assert sorted(p.name for p in (out / "done").iterdir()) == sorted(STAGES)


def test_missing_artifact_with_marker_is_recomputed(tmp_path):
    sc = build_scenario4()
    _, req, sh, pe, job = _setup(tmp_path, sc)
    _run(job, req, sh, pe)
    (job / "analysis" / "shuttle.json").unlink()  # dấu còn nhưng tệp mất
    sh2, pe2 = _fresh(sc, req)
    _run(job, req, sh2, pe2)
    assert sh2.calls == 1 and pe2.calls == sc.meta.n_frames  # giai đoạn sau cũng bị tính lại
    assert (job / "analysis" / "shuttle.json").exists()


def test_detectors_closed_between_stages(tmp_path):
    sc = build_scenario4()
    _, req, sh, pe, job = _setup(tmp_path, sc)
    seen = {}

    class Probe(FakePersonDetector):
        def detect(self, frame):
            seen.setdefault("shuttle_closed_when_persons_start", sh.closed)
            return super().detect(frame)

    meta = probe_video(req.video)
    court = build_court_data(req.corners_px, 0.0, (meta.width, meta.height))
    probe = Probe(sc, person_roi(court), meta.scale)
    _run(job, req, sh, probe)
    assert seen["shuttle_closed_when_persons_start"] is True
    assert sh.closed and probe.closed


def test_progress_monotonic_and_ends_at_one(tmp_path):
    _, req, sh, pe, job = _setup(tmp_path)
    prog = _run(job, req, sh, pe)
    fr = [f for f, _ in prog]
    assert fr == sorted(fr) and fr[0] >= 0.0 and fr[-1] == 1.0 and len(set(fr)) > 4


def test_invalid_corners_fail_before_any_detector(tmp_path):
    _, req, sh, pe, job = _setup(tmp_path)
    bad = AnalysisRequest(req.video, [[0, 0], [1, 0], [1, 1], [0, 1]], 0.0, {}, 65.0)
    with pytest.raises(ValueError):
        _run(job, bad, sh, pe)
    assert sh.calls == 0 and pe.calls == 0
    assert not (job / "analysis" / "done").exists() or not list((job / "analysis" / "done").iterdir())


def _tracks_inside(job, size):
    tracks = read_artifact(job / "analysis" / "tracks.json")["tracks"]
    w, h = size
    for t in tracks.values():
        foot = np.array(t["foot_px"], dtype=float)
        ok = ~np.isnan(foot).any(axis=1)
        assert ok.mean() > 0.9
        assert (foot[ok, 0] >= 0).all() and (foot[ok, 0] <= w).all()
        assert (foot[ok, 1] >= 0).all() and (foot[ok, 1] <= h).all()


def _portrait():
    return build_scenario4(size=PORTRAIT_SIZE, corners=PORTRAIT_CORNERS)


def test_portrait_video_native(tmp_path):
    sc = _portrait()
    assert (sc.meta.width, sc.meta.height) == (720, 1280)
    _, req, sh, pe, job = _setup(tmp_path, sc)
    _run(job, req, sh, pe)
    assert read_artifact(job / "analysis" / "court.json")["court"]["frame_size"] == [720, 1280]
    _tracks_inside(job, (720, 1280))
    assert len(read_artifact(job / "analysis" / "shots.json")["shots"]) == 12


def test_landscape_stored_video_with_rotation_90(tmp_path):
    sc = _portrait()  # cảnh đứng như người dùng thấy sau khi xoay
    stored = rotate_scenario4(sc, turns=3)  # tệp thật lưu nghiêng 1280x720 (xoay ngược 90 độ)
    assert (stored.meta.width, stored.meta.height) == (1280, 720)
    video, req, sh, pe, job = _setup(tmp_path, sc, rotation=90.0, stored=stored)
    seen = {}

    class Probe(FakePersonDetector):
        def detect(self, frame):
            seen.setdefault("shape", frame.shape)
            return super().detect(frame)

    meta = probe_video(video, 90.0)
    court = build_court_data(req.corners_px, 90.0, (meta.width, meta.height))
    probe = Probe(sc, person_roi(court), meta.scale)
    _run(job, req, sh, probe)
    x0, y0, x1, y1 = person_roi(court)
    assert seen["shape"][:2] == (y1 - y0, x1 - x0)  # runner cắt ROI trên khung ĐÃ xoay đứng
    assert read_artifact(job / "analysis" / "court.json")["court"]["frame_size"] == [720, 1280]
    _tracks_inside(job, (720, 1280))
    assert len(read_artifact(job / "analysis" / "shots.json")["shots"]) == 12


def test_person_stage_crops_person_roi_not_airspace(tmp_path):
    corners = [[480.0, 430.0], [800.0, 430.0], [1000.0, 700.0], [280.0, 700.0]]  # sân thấp, nhiều khoảng trống phía trên
    sc = build_scenario4(corners=corners)
    video, req, sh, _, job = _setup(tmp_path, sc)
    meta = probe_video(video)
    court = build_court_data(corners, 0.0, (meta.width, meta.height))
    proi = person_roi(court)
    assert proi[1] > court.roi[1] == 0
    seen = {}

    class Probe(FakePersonDetector):
        def detect(self, frame):
            seen.setdefault("shape", frame.shape)
            return super().detect(frame)

    _run(job, req, sh, Probe(sc, proi, meta.scale))
    assert seen["shape"][:2] == (proi[3] - proi[1], proi[2] - proi[0])
    _tracks_inside(job, (1280, 720))


def test_logs_duration_of_every_stage_and_person_device(tmp_path):
    video, req, shuttle, persons, job = _setup(tmp_path)
    persons.device_info = lambda: ["Phát hiện người: thiết bị giả lập"]
    logs = []
    run_analysis(job, req, shuttle, persons, lambda f, m: None, logs.append)
    for stage in STAGES:
        assert any(s.startswith(f"Xong bước {stage}") and " s" in s for s in logs), stage
    assert any("frame/s" in s for s in logs if s.startswith("Xong bước persons"))
    assert "Phát hiện người: thiết bị giả lập" in logs
