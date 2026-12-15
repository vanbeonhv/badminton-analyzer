"""Quản lý job: lưu trạng thái trong file JSON + một worker xử lý tuần tự (1 GPU)."""
from __future__ import annotations

import json
import os
import queue
import re
import shutil
import subprocess
import threading
import time
import traceback
import uuid
from pathlib import Path

import cv2

from . import config
from .pipeline import run as run_mod

ID_RE = re.compile(r"^[0-9a-f]{32}$")
MAX_LOG = 60


def valid_id(job_id: str) -> bool:
    return bool(ID_RE.match(job_id))


def _retry_locked(fn, attempts: int = 40, delay: float = 0.01):
    """Thử lại khi Windows báo PermissionError vì file đang bị mở ở luồng khác.

    Trên Windows, os.replace thất bại nếu meta.json đang được đọc (vd API poll trạng thái), còn đọc thất bại
    nếu đúng lúc file đang bị thay. Cả hai chỉ kéo dài vài ms, nên chờ ngắn rồi thử lại (tối đa ~2 giây).
    """
    for i in range(attempts):
        try:
            return fn()
        except PermissionError:
            if i == attempts - 1:
                raise
            time.sleep(delay * min(i + 1, 5))


class JobStore:
    def __init__(self, root: Path):
        self.root = root
        self.lock = threading.Lock()
        self.q: "queue.Queue[str]" = queue.Queue()
        self._worker: threading.Thread | None = None

    # ---- file helpers ------------------------------------------------
    def dir(self, job_id: str) -> Path:
        return self.root / job_id

    def read(self, job_id: str) -> dict | None:
        p = self.dir(job_id) / "meta.json"
        try:
            return json.loads(_retry_locked(lambda: p.read_text(encoding="utf-8")))
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def _write(self, job_id: str, meta: dict) -> None:
        """Ghi nguyên tử (gọi khi đang giữ self.lock)."""
        p = self.dir(job_id) / "meta.json"
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        _retry_locked(lambda: os.replace(tmp, p))

    def update(self, job_id: str, **fields) -> dict:
        with self.lock:
            meta = self.read(job_id) or {}
            meta.update(fields)
            self._write(job_id, meta)
            return meta

    def add_log(self, job_id: str, line: str) -> None:
        with self.lock:
            meta = self.read(job_id) or {}
            meta["logs"] = (meta.get("logs") or [])[-(MAX_LOG - 1):] + [line]
            self._write(job_id, meta)

    def list(self, limit: int = 30) -> list[dict]:
        out = []
        for d in self.root.iterdir():
            if d.is_dir() and valid_id(d.name):
                m = self.read(d.name)
                if m:
                    out.append({k: m.get(k) for k in ("id", "status", "progress", "stage", "created", "filename", "names")})
        return sorted(out, key=lambda m: m.get("created") or 0, reverse=True)[:limit]

    def delete(self, job_id: str) -> None:
        shutil.rmtree(self.dir(job_id), ignore_errors=True)

    # ---- tạo job -----------------------------------------------------
    def create(self, original_name: str) -> str:
        job_id = uuid.uuid4().hex
        self.dir(job_id).mkdir(parents=True)
        self.update(job_id, id=job_id, status="uploading", progress=0.0, stage="Đang tải lên",
                    created=time.time(), filename=Path(original_name).name[:120], logs=[], error=None)
        return job_id

    def prepare(self, job_id: str, raw_path: Path) -> None:
        """Chuyển video về mp4 H.264 (TrackNetV3 cần .mp4), lấy khung đầu tiên để chọn góc sân."""
        try:
            self.update(job_id, status="preparing", stage="Chuẩn hoá video")
            out = self.dir(job_id) / "input.mp4"
            import imageio_ffmpeg

            cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(raw_path),
                   "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", str(out)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                raise ValueError("Không đọc được file video này. " + r.stderr[-200:])
            info = run_mod.probe(out)
            if info.n_frames / info.fps > config.MAX_MINUTES * 60:
                raise ValueError(f"Video dài quá {config.MAX_MINUTES} phút. Hãy cắt ngắn hơn.")
            cap = cv2.VideoCapture(str(out))
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(int(info.fps), info.n_frames - 1))
            ok, frame = cap.read()
            cap.release()
            if not ok:
                raise ValueError("Không lấy được khung hình từ video")
            cv2.imwrite(str(self.dir(job_id) / "frame0.jpg"), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            self.update(job_id, status="ready", stage="Chờ chọn góc sân", progress=0.0,
                        video={"width": info.width, "height": info.height, "fps": info.fps,
                               "n_frames": info.n_frames, "duration_s": round(info.n_frames / info.fps, 2)})
        except Exception as e:  # noqa: BLE001
            self.update(job_id, status="error", error=str(e), stage="Lỗi")
        finally:
            raw_path.unlink(missing_ok=True)

    # ---- worker ------------------------------------------------------
    def start_worker(self) -> None:
        # job đang chạy dở lúc server tắt -> báo lỗi; job đang xếp hàng -> xếp lại
        for m in self.list(1000):
            if m["status"] == "running":
                self.update(m["id"], status="error", error="Server khởi động lại giữa chừng", stage="Lỗi")
            elif m["status"] == "queued":
                self.q.put(m["id"])
        if self._worker is None:
            self._worker = threading.Thread(target=self._loop, daemon=True, name="bw-worker")
            self._worker.start()

    def enqueue(self, job_id: str) -> None:
        self.update(job_id, status="queued", stage="Đang xếp hàng", progress=0.0)
        self.q.put(job_id)

    def _loop(self) -> None:
        while True:
            job_id = self.q.get()
            try:
                self._run(job_id)
            except Exception:  # noqa: BLE001 - không để worker chết
                traceback.print_exc()
            finally:
                self.q.task_done()

    def _run(self, job_id: str) -> None:
        meta = self.read(job_id)
        if not meta or meta.get("status") != "queued":
            return  # đã bị xoá hoặc huỷ
        self.update(job_id, status="running", stage="Bắt đầu", started=time.time())

        def report(frac: float, label: str) -> None:
            self.update(job_id, progress=round(float(frac), 3), stage=label)

        try:
            if meta.get("mode") == "doubles":
                from .analysis.factory import make_detectors
                from .analysis.runner import AnalysisRequest, run_analysis

                video = self.dir(job_id) / "input.mp4"
                req = AnalysisRequest(video, meta["corners"], float(meta.get("rotation_deg", 0.0)),
                                      {i + 1: n for i, n in enumerate(meta["slot_names"])},
                                      float(meta.get("weight_kg", 65.0)))
                shuttle, persons = make_detectors(config.MOCK, video, corners=req.corners_px,
                                                  rotation_deg=req.rotation_deg)
                run_analysis(self.dir(job_id), req, shuttle, persons, report, lambda s: self.add_log(job_id, s))
            else:
                run_mod.run_pipeline(self.dir(job_id), meta["corners"], meta["names"], report,
                                     lambda s: self.add_log(job_id, s))
            self.update(job_id, status="done", progress=1.0, stage="Hoàn tất", finished=time.time())
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.add_log(job_id, f"LỖI: {e}")
            self.update(job_id, status="error", error=str(e)[:1500], stage="Lỗi")


store = JobStore(config.JOBS_DIR)
