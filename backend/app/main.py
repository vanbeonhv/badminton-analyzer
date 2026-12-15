"""API FastAPI: tải video lên -> chọn góc sân -> chạy phân tích -> xem kết quả."""
from __future__ import annotations

import json
import shutil
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, field_validator, model_validator

from . import config
from .analysis.schema import read_artifact
from .jobs import store, valid_id
from .pipeline.geometry import validate_corners


@asynccontextmanager
async def lifespan(_: FastAPI):
    store.start_worker()
    yield


app = FastAPI(title="Badminton Analyzer", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def _job_or_404(job_id: str) -> dict:
    if not valid_id(job_id):
        raise HTTPException(404, "Không tìm thấy job")
    meta = store.read(job_id)
    if meta is None:
        raise HTTPException(404, "Không tìm thấy job")
    return meta


def _public(meta: dict) -> dict:
    return {k: v for k, v in meta.items() if k not in ("started",)}


@app.get("/api/health")
def health():
    return {"ok": True, "mock": config.MOCK}


@app.get("/api/jobs")
def list_jobs():
    return store.list()


@app.post("/api/jobs")
async def create_job(file: UploadFile = File(...)):
    ext = Path(file.filename or "").suffix.lower()
    if ext not in config.ALLOWED_EXT:
        raise HTTPException(400, f"Định dạng {ext or '(không rõ)'} không được hỗ trợ. Dùng: {', '.join(sorted(config.ALLOWED_EXT))}")
    job_id = store.create(file.filename or "video")
    raw = store.dir(job_id) / f"upload{ext}"
    limit = config.MAX_UPLOAD_MB * 1024 * 1024
    size = 0
    try:
        with raw.open("wb") as f:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    raise HTTPException(413, f"File quá lớn (tối đa {config.MAX_UPLOAD_MB} MB)")
                f.write(chunk)
    except HTTPException:
        store.delete(job_id)
        raise
    threading.Thread(target=store.prepare, args=(job_id, raw), daemon=True).start()
    return {"id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    return _public(_job_or_404(job_id))


@app.get("/api/jobs/{job_id}/frame")
def get_frame(job_id: str):
    _job_or_404(job_id)
    p = store.dir(job_id) / "frame0.jpg"
    if not p.exists():
        raise HTTPException(409, "Chưa có khung hình, video đang được xử lý")
    return FileResponse(p, media_type="image/jpeg")


class StartBody(BaseModel):
    # 4 góc sân (pixel theo khung đã xoay, kích thước video gốc): xa-trái, xa-phải, gần-phải, gần-trái
    corners: list[list[float]]
    mode: Literal["single", "doubles"] = "single"
    name_p1: str = Field(default="P1", min_length=1, max_length=30)  # chế độ đơn: người phía GẦN camera
    name_p2: str = Field(default="P2", min_length=1, max_length=30)  # chế độ đơn: người phía XA camera
    # chế độ đôi: slot 1, 2 ở nửa sân gần camera, slot 3, 4 ở nửa bên kia lưới
    slot_names: list[str] | None = None
    rotation_deg: float = Field(default=0.0, allow_inf_nan=False)
    weight_kg: float = Field(default=65.0, gt=20.0, lt=300.0, allow_inf_nan=False)

    @field_validator("slot_names")
    @classmethod
    def _names_ok(cls, v):
        if v is None:
            return v
        v = [n.strip() for n in v]
        if len(v) != 4 or not all(1 <= len(n) <= 30 for n in v):
            raise ValueError("Cần đúng 4 tên người chơi, mỗi tên dài 1 đến 30 ký tự")
        return v

    @model_validator(mode="after")
    def _doubles_needs_names(self):
        if self.mode == "doubles" and self.slot_names is None:
            raise ValueError("Chế độ đánh đôi cần slot_names (4 tên)")
        return self


@app.post("/api/jobs/{job_id}/start")
def start_job(job_id: str, body: StartBody):
    meta = _job_or_404(job_id)
    if meta["status"] not in ("ready", "error", "done"):
        raise HTTPException(409, f"Job đang ở trạng thái '{meta['status']}', chưa thể bắt đầu")
    if not (store.dir(job_id) / "input.mp4").exists():
        raise HTTPException(409, "Video chưa được chuẩn hoá xong")
    v = meta.get("video") or {}
    w, h = v.get("width", 0), v.get("height", 0)
    if body.mode == "doubles" and body.rotation_deg % 180 == 90:
        w, h = h, w  # góc nằm trong khung đã xoay
    err = validate_corners(body.corners, w, h)
    if err:
        raise HTTPException(422, err)
    if body.mode == "doubles":
        # Bắt đầu lại với góc/tên mới: kết quả trung gian cũ không còn đúng, xoá để chạy từ đầu.
        shutil.rmtree(store.dir(job_id) / "analysis", ignore_errors=True)
        store.update(job_id, corners=body.corners, mode="doubles", slot_names=body.slot_names,
                     rotation_deg=body.rotation_deg, weight_kg=body.weight_kg,
                     names={"P1": body.slot_names[0], "P2": body.slot_names[2]}, error=None)
    else:
        store.update(job_id, corners=body.corners, mode="single",
                     names={"P1": body.name_p1.strip(), "P2": body.name_p2.strip()}, error=None)
    store.enqueue(job_id)
    return _public(store.read(job_id) or {})


@app.get("/api/jobs/{job_id}/result")
def get_result(job_id: str):
    meta = _job_or_404(job_id)
    p = store.dir(job_id) / "result.json"
    if meta["status"] != "done" or not p.exists():
        raise HTTPException(409, "Kết quả chưa sẵn sàng")
    return json.loads(p.read_text(encoding="utf-8"))


def _analysis_dir(job_id: str) -> Path:
    meta = _job_or_404(job_id)
    if meta["status"] != "done" or meta.get("mode") != "doubles":
        raise HTTPException(409, "Kết quả phân tích đôi chưa sẵn sàng")
    return store.dir(job_id) / "analysis"


@app.get("/api/jobs/{job_id}/analysis")
def get_analysis(job_id: str):
    d = _analysis_dir(job_id)
    try:
        return {
            "court": read_artifact(d / "court.json")["court"],
            "shots": read_artifact(d / "shots.json")["shots"],
            "rallies": read_artifact(d / "rallies.json")["rallies"],
            "stats": read_artifact(d / "stats.json")["stats"],
            "has_video": (d / "overlay.mp4").exists(),  # job cũ (trước khi có giai đoạn dựng) không có
        }
    except FileNotFoundError:
        raise HTTPException(409, "Kết quả phân tích đôi chưa sẵn sàng") from None


@app.get("/api/jobs/{job_id}/analysis/tracks")
def get_analysis_tracks(job_id: str):
    p = _analysis_dir(job_id) / "tracks.json"
    if not p.exists():
        raise HTTPException(409, "Kết quả phân tích đôi chưa sẵn sàng")
    return FileResponse(p, media_type="application/json")


@app.get("/api/jobs/{job_id}/source")
def get_source(job_id: str):
    """Video gốc đã chuẩn hoá (chưa vẽ kết quả): trang kết quả đánh đôi phát và tua tới từng cú."""
    _job_or_404(job_id)
    p = store.dir(job_id) / "input.mp4"
    if not p.exists():
        raise HTTPException(409, "Video chưa được chuẩn hoá xong")
    return FileResponse(p, media_type="video/mp4")


@app.get("/api/jobs/{job_id}/video")
def get_video(job_id: str, download: bool = False):
    meta = _job_or_404(job_id)
    # đánh đôi dựng video trong thư mục analysis/ (giai đoạn "render" của runner)
    p = store.dir(job_id) / ("analysis" if meta.get("mode") == "doubles" else "") / "overlay.mp4"
    if meta["status"] != "done" or not p.exists():
        raise HTTPException(409, "Video chưa sẵn sàng")
    return FileResponse(p, media_type="video/mp4",
                        filename=f"{Path(meta.get('filename') or 'video').stem}-analysis.mp4" if download else None)


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    meta = _job_or_404(job_id)
    if meta["status"] == "running":
        raise HTTPException(409, "Job đang chạy, chưa thể xoá")
    store.delete(job_id)
    return {"ok": True}
