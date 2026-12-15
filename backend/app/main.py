"""API FastAPI: tải video lên -> chọn góc sân -> chạy phân tích -> xem kết quả."""
from __future__ import annotations

import json
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import config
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
    # 4 góc sân (pixel theo kích thước video gốc): xa-trái, xa-phải, gần-phải, gần-trái
    corners: list[list[float]]
    name_p1: str = Field(min_length=1, max_length=30)  # người chơi phía GẦN camera
    name_p2: str = Field(min_length=1, max_length=30)  # người chơi phía XA camera


@app.post("/api/jobs/{job_id}/start")
def start_job(job_id: str, body: StartBody):
    meta = _job_or_404(job_id)
    if meta["status"] not in ("ready", "error", "done"):
        raise HTTPException(409, f"Job đang ở trạng thái '{meta['status']}', chưa thể bắt đầu")
    if not (store.dir(job_id) / "input.mp4").exists():
        raise HTTPException(409, "Video chưa được chuẩn hoá xong")
    v = meta.get("video") or {}
    err = validate_corners(body.corners, v.get("width", 0), v.get("height", 0))
    if err:
        raise HTTPException(422, err)
    store.update(job_id, corners=body.corners, names={"P1": body.name_p1.strip(), "P2": body.name_p2.strip()}, error=None)
    store.enqueue(job_id)
    return _public(store.read(job_id) or {})


@app.get("/api/jobs/{job_id}/result")
def get_result(job_id: str):
    meta = _job_or_404(job_id)
    p = store.dir(job_id) / "result.json"
    if meta["status"] != "done" or not p.exists():
        raise HTTPException(409, "Kết quả chưa sẵn sàng")
    return json.loads(p.read_text(encoding="utf-8"))


@app.get("/api/jobs/{job_id}/video")
def get_video(job_id: str, download: bool = False):
    meta = _job_or_404(job_id)
    p = store.dir(job_id) / "overlay.mp4"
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
