"""Dựng video có overlay kiểu "game": nhãn người chơi, bảng thông số, bản đồ sân."""
from __future__ import annotations

import subprocess
import unicodedata
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .. import config
from .geometry import Court
from .types import Analysis, PlayerTrack

COL = {"P1": (60, 150, 255), "P2": (230, 200, 60)}  # BGR: cam, xanh ngọc
FONT_CANDIDATES = [
    "C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf", "/Library/Fonts/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf",
]
_font_cache: dict[int, ImageFont.FreeTypeFont | None] = {}


def _font(size: int):
    if size not in _font_cache:
        f = None
        for p in FONT_CANDIDATES:
            if Path(p).exists():
                try:
                    f = ImageFont.truetype(p, size)
                    break
                except OSError:
                    pass
        _font_cache[size] = f
    return _font_cache[size]


def _strip(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFD", s) if unicodedata.category(c) != "Mn").replace("đ", "d").replace("Đ", "D")


def _draw_texts(img: np.ndarray, texts: list[tuple[str, tuple[int, int], int, tuple[int, int, int]]]) -> np.ndarray:
    """texts: (chuỗi, (x,y), cỡ chữ, màu BGR). Dùng PIL để hiển thị được tiếng Việt có dấu."""
    if not texts:
        return img
    if _font(20) is None:  # không có font TrueType -> bỏ dấu, dùng cv2
        for s, (x, y), size, col in texts:
            cv2.putText(img, _strip(s), (x, y + size), cv2.FONT_HERSHEY_SIMPLEX, size / 28, col, 2, cv2.LINE_AA)
        return img
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    for s, xy, size, col in texts:
        d.text(xy, s, font=_font(size), fill=(col[2], col[1], col[0]), stroke_width=2, stroke_fill=(0, 0, 0))
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def _minimap_base(mw: int, mh: int, pad: int) -> np.ndarray:
    m = np.full((mh, mw, 3), (45, 80, 45), np.uint8)
    sx = (mw - 2 * pad) / config.COURT_W
    sy = (mh - 2 * pad) / config.COURT_L
    def P(x, y):
        return (int(pad + x * sx), int(pad + y * sy))
    cv2.rectangle(m, P(0, 0), P(config.COURT_W, config.COURT_L), (255, 255, 255), 2)
    cv2.line(m, P(0.46, 0), P(0.46, config.COURT_L), (200, 200, 200), 1)  # biên đơn trái
    cv2.line(m, P(config.COURT_W - 0.46, 0), P(config.COURT_W - 0.46, config.COURT_L), (200, 200, 200), 1)
    cv2.line(m, P(0, config.NET_Y), P(config.COURT_W, config.NET_Y), (255, 255, 255), 3)
    for y in (config.NET_Y - 1.98, config.NET_Y + 1.98):  # đường giao cầu ngắn
        cv2.line(m, P(0, y), P(config.COURT_W, y), (200, 200, 200), 1)
    cv2.line(m, P(config.COURT_W / 2, 0), P(config.COURT_W / 2, config.NET_Y - 1.98), (200, 200, 200), 1)
    cv2.line(m, P(config.COURT_W / 2, config.NET_Y + 1.98), P(config.COURT_W / 2, config.COURT_L), (200, 200, 200), 1)
    return m


def render_video(
    video: Path,
    court: Court,
    an: Analysis,
    players: dict[str, PlayerTrack],
    out_path: Path,
    progress: Callable[[float], None],
) -> None:
    cap = cv2.VideoCapture(str(video))
    W, H = an.info.width, an.info.height
    fps = an.info.fps
    tmp = out_path.with_suffix(".raw.mp4")
    vw = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    # kích thước theo độ phân giải ảnh
    k = H / 720.0
    mw, mh, pad = int(150 * k), int(330 * k), int(10 * k)
    base_map = _minimap_base(mw, mh, pad)
    sxm = (mw - 2 * pad) / config.COURT_W
    sym = (mh - 2 * pad) / config.COURT_L
    corners = court.corners_px.astype(np.int32)

    hits_by_frame = {h.frame: h for h in an.hits}
    last_hit = None
    shots = {"P1": 0, "P2": 0}
    trail_len = int(fps * 1.5)
    n = an.info.n_frames
    cum = {pid: _cum_distance(an.players_court[pid]) for pid in ("P1", "P2")}

    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        if i in hits_by_frame:
            last_hit = hits_by_frame[i]
            shots[last_hit.player] += 1
        texts: list = []

        cv2.polylines(frame, [corners.reshape(-1, 1, 2)], True, (255, 255, 255), max(1, int(k)), cv2.LINE_AA)

        mp = base_map.copy()
        for pid in ("P1", "P2"):
            pos = an.players_court[pid]
            col = COL[pid]
            lo = max(0, i - trail_len)
            seg = pos[lo : i + 1]
            seg = seg[~np.isnan(seg).any(axis=1)]
            pts = np.array([(pad + x * sxm, pad + y * sym) for x, y in seg], np.int32)
            if len(pts) > 1:
                cv2.polylines(mp, [pts.reshape(-1, 1, 2)], False, col, 1, cv2.LINE_AA)
            if i < len(pos) and not np.isnan(pos[i]).any():
                cx, cy = int(pad + pos[i, 0] * sxm), int(pad + pos[i, 1] * sym)
                cv2.circle(mp, (cx, cy), int(7 * k), col, -1, cv2.LINE_AA)
                cv2.circle(mp, (cx, cy), int(7 * k), (255, 255, 255), 1, cv2.LINE_AA)

            # nhãn trên khung hình
            fp = _foot_px(an, court, pid, i)
            bb = players[pid].bbox[i] if i < players[pid].n and not np.isnan(players[pid].bbox[i]).any() else None
            if fp is not None:
                cv2.ellipse(frame, (int(fp[0]), int(fp[1])), (int(34 * k), int(12 * k)), 0, 0, 360, col, max(2, int(3 * k)), cv2.LINE_AA)
                if bb is not None:
                    texts.append((an.names.get(pid, pid), (int((bb[0] + bb[2]) / 2 - 40 * k), int(bb[1] - 30 * k)), int(22 * k), col))

        if last_hit is not None and (i - last_hit.frame) < fps * 0.5:  # nháy vòng tròn tại vị trí cú đánh
            hx = int(pad + last_hit.court_m[0] * sxm)
            hy = int(pad + last_hit.court_m[1] * sym)
            cv2.circle(mp, (hx, hy), int(14 * k), (255, 255, 255), 2, cv2.LINE_AA)

        # gắn bản đồ vào góc phải dưới (có độ trong suốt)
        x0, y0 = W - mw - int(16 * k), H - mh - int(16 * k)
        roi = frame[y0 : y0 + mh, x0 : x0 + mw]
        frame[y0 : y0 + mh, x0 : x0 + mw] = cv2.addWeighted(mp, 0.85, roi, 0.15, 0)

        # bảng thông số góc trái trên
        px0, py0, pw, ph = int(14 * k), int(14 * k), int(300 * k), int(112 * k)
        overlay = frame.copy()
        cv2.rectangle(overlay, (px0, py0), (px0 + pw, py0 + ph), (0, 0, 0), -1)
        frame = cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)
        for r, pid in enumerate(("P1", "P2")):
            dist = float(cum[pid][min(i, len(cum[pid]) - 1)])
            y = py0 + int((10 + r * 50) * k)
            texts.append((an.names.get(pid, pid), (px0 + int(12 * k), y), int(22 * k), COL[pid]))
            texts.append((f"{shots[pid]} cú   {dist:.0f} m", (px0 + int(12 * k), y + int(24 * k)), int(18 * k), (255, 255, 255)))

        # thẻ cú đánh gần nhất (hiện 2 giây)
        if last_hit is not None and (i - last_hit.frame) < fps * 2.0:
            who = an.names.get(last_hit.player, last_hit.player)
            line = f"Cú {last_hit.shot_no} · {who}"
            texts.append((line, (W - int(300 * k), int(16 * k)), int(22 * k), COL[last_hit.player]))
            if last_hit.speed_kmh:
                texts.append((f"~{last_hit.speed_kmh:.0f} km/h", (W - int(300 * k), int(46 * k)), int(30 * k), (255, 255, 255)))
                texts.append(("tốc độ ước lượng", (W - int(300 * k), int(82 * k)), int(14 * k), (200, 200, 200)))

        frame = _draw_texts(frame, texts)
        vw.write(frame)
        if i % 30 == 0:
            progress(i / max(n, 1))
    cap.release()
    vw.release()
    _to_h264(tmp, out_path)
    tmp.unlink(missing_ok=True)
    progress(1.0)


def _foot_px(an: Analysis, court: Court, pid: str, i: int):
    pos = an.players_court[pid]
    if i >= len(pos) or np.isnan(pos[i]).any():
        return None
    return court.to_px([pos[i]])[0]


def _cum_distance(pos: np.ndarray) -> np.ndarray:
    steps = np.hypot(np.diff(pos[:, 0]), np.diff(pos[:, 1]))
    steps = np.where(np.isnan(steps) | (steps > 0.8), 0.0, steps)
    return np.concatenate([[0.0], np.cumsum(steps)])


def _to_h264(src: Path, dst: Path) -> None:
    """Chuyển sang H.264 + faststart để xem được trong trình duyệt."""
    import imageio_ffmpeg

    exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [exe, "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg lỗi: {r.stderr[-800:]}")
