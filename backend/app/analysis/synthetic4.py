"""Cảnh giả lập đánh đôi (có đáp án đúng) và detector giả, để test pipeline không cần GPU/model.

Khung 1280x720, 16 giây, sân như app.pipeline.synthetic. Slot 1, 2 gần camera (y ~ 10,4 m),
slot 3, 4 bên kia lưới (y ~ 3,0 m). Thêm một khán giả đứng ngoài biên sân.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from ..config import COURT_L, COURT_W
from ..pipeline.geometry import Court
from ..pipeline.synthetic import DURATION_S, RALLIES_T, SYN_CORNERS, _height_scale
from .person_detector import PersonDetection
from .schema import ShuttleData, SlotTrack
from .video_io import VideoMeta

W, H = 1280, 720
# Khung dọc 720x1280, sân vẫn dựng đứng (xa ở trên): video quay dọc thật, KHÔNG phải cảnh ngang bị xoay.
PORTRAIT_SIZE = (720, 1280)
PORTRAIT_CORNERS = [[200.0, 300.0], [520.0, 300.0], [650.0, 1150.0], [70.0, 1150.0]]
BASE_M = {1: (1.8, 10.4), 2: (4.3, 10.4), 3: (1.8, 3.0), 4: (4.3, 3.0)}
HITTERS = [[1, 3, 2, 4, 1, 3, 2], [3, 1, 4, 2, 3]]  # người đánh theo từng pha cầu (xen kẽ hai nửa sân)
SPECTATOR_M = (-3.0, 8.0)
# occlude=True: slot 1 và 2 đi chéo qua nhau, chồng hộp hoàn toàn trong 4,0 đến 4,6 giây rồi đổi chỗ
_KEY_T = [0.0, 3.4, 4.0, 4.6, 5.2, 1e9]
_KEY_X = {1: [1.8, 3.0, 3.0, 3.0, 4.3, 4.3], 2: [4.3, 3.05, 3.05, 3.05, 1.8, 1.8]}
_NEAR = (1, 2)


@dataclass
class Scenario4:
    court: Court
    meta: VideoMeta
    slots: dict[int, SlotTrack]  # đáp án đúng, pixel gốc
    detections: list[list[PersonDetection]]  # mỗi frame: 4 người + khán giả, đã xáo trộn, có nhiễu nhỏ
    shuttle: ShuttleData
    true_shots: list[tuple[int, int]]  # (frame, slot)


def _pos(slot: int, t: float, occlude: bool) -> np.ndarray:
    bx, by = BASE_M[slot]
    if occlude and slot in _NEAR:
        return np.array([np.interp(t, _KEY_T, _KEY_X[slot]), by])
    ph = slot * 1.3
    return np.array([bx + 0.8 * np.sin(0.9 * t + ph), by + 0.9 * np.sin(0.7 * t + 2 * ph)])


def _appearance(key: int, rng: np.random.Generator) -> np.ndarray:
    v = np.full(48, 0.2)
    v[(key % 6) * 8:(key % 6) * 8 + 8] += 2.0
    v += rng.random(48) * 0.02
    return v / v.sum()


def build_scenario4(fps: float = 30.0, *, occlude: bool = False, seed: int = 0,
                    size: tuple[int, int] = (W, H), corners=SYN_CORNERS) -> Scenario4:
    rng = np.random.default_rng(seed)
    court = Court(np.array(corners, dtype=np.float32))
    n = int(DURATION_S * fps)
    ts = np.arange(n) / fps
    pm = {s: np.array([_pos(s, t, occlude) for t in ts]) for s in BASE_M}

    # --- cầu: parabol giữa hai cú liên tiếp, rơi xuống sau cú cuối ---
    sx, sy, vis = np.full(n, np.nan), np.full(n, np.nan), np.zeros(n, dtype=bool)
    true_shots: list[tuple[int, int]] = []
    for times, hitters in zip(RALLIES_T, HITTERS):
        frames = [int(round(t * fps)) for t in times]
        true_shots += list(zip(frames, hitters))
        for i in range(len(frames) - 1):
            f0, f1 = frames[i], frames[i + 1]
            a, b = pm[hitters[i]][f0], pm[hitters[i + 1]][f1]
            for f in range(f0, f1 + 1):
                s = (f - f0) / max(f1 - f0, 1)
                g = a + (b - a) * s
                px = court.to_px([g])[0]
                px[1] -= (1.6 + 2.2 * 4 * s * (1 - s)) * _height_scale(court, g)
                sx[f], sy[f], vis[f] = px[0], px[1], True
        last, who = frames[-1], hitters[-1]
        a = pm[who][last]
        tgt = np.array([3.0, 3.0 if who in _NEAR else 10.4])
        k_n = int(0.5 * fps)
        for k in range(1, k_n + 1):
            f, s = last + k, k / k_n
            g = a + (tgt - a) * s
            px = court.to_px([g])[0]
            px[1] -= 1.6 * (1 - s) * _height_scale(court, g)
            sx[f], sy[f], vis[f] = px[0], px[1], True

    hit_frames = {s: [f for f, p in true_shots if p == s] for s in BASE_M}

    def geometry(pos_m: np.ndarray):
        foot = court.to_px(pos_m)
        hs = np.array([_height_scale(court, pos_m[i]) for i in range(len(pos_m))])
        top = foot[:, 1] - 1.75 * hs / 1.7
        bbox = np.stack([foot[:, 0] - 0.22 * hs, top, foot[:, 0] + 0.22 * hs, foot[:, 1]], 1)
        return foot, hs, bbox

    slots: dict[int, SlotTrack] = {}
    per_person: dict[int, tuple] = {}  # key -> (bbox, keypoints)
    for s in BASE_M:
        foot, hs, bbox = geometry(pm[s])
        wr = np.zeros((n, 2, 2))
        for i in range(n):
            body = np.array([foot[i, 0] + 0.2 * hs[i], foot[i, 1] - 1.0 * hs[i] / 1.7])
            wr[i, 0] = body - [0.25 * hs[i], 0]
            wr[i, 1] = body
            if vis[i] and min(abs(i - f) for f in hit_frames[s]) <= 3:
                wr[i, 1] = [sx[i] - 3, sy[i] + 6]  # vợt chạm cầu: cổ tay sát cầu
        slots[s] = SlotTrack(s, s in _NEAR, bbox, foot, pm[s], wr, np.ones(n), np.zeros(n, dtype=bool))
        per_person[s] = (foot, hs, bbox, wr)

    spec_m = np.tile(np.array(SPECTATOR_M), (n, 1))
    sf, sh, sb = geometry(spec_m)
    per_person[9] = (sf, sh, sb, np.stack([np.stack([sf[:, 0] - 0.1 * sh, sf[:, 1] - 0.6 * sh], 1)] * 2, 1))

    def make_det(key: int, i: int) -> PersonDetection:
        foot, hs, bbox, wr = per_person[key]
        f, h = foot[i], hs[i]
        kp = np.zeros((17, 3))
        kp[5], kp[6] = (f[0] - 0.18 * h, f[1] - 1.3 * h / 1.7, 0.9), (f[0] + 0.18 * h, f[1] - 1.3 * h / 1.7, 0.9)
        kp[11], kp[12] = (f[0] - 0.12 * h, f[1] - 0.9 * h / 1.7, 0.9), (f[0] + 0.12 * h, f[1] - 0.9 * h / 1.7, 0.9)
        kp[9], kp[10] = (*wr[i, 0], 0.9), (*wr[i, 1], 0.9)
        kp[15], kp[16] = (f[0] - 0.1 * h, f[1], 0.9), (f[0] + 0.1 * h, f[1], 0.9)
        kp[:, :2] += rng.normal(0, 1.0, (17, 2)) * (kp[:, 2:3] > 0)
        return PersonDetection(bbox[i] + rng.normal(0, 1.0, 4), kp, _appearance(key, rng))

    detections = []
    for i in range(n):
        dets = [make_det(k, i) for k in (1, 2, 3, 4, 9)]
        detections.append([dets[j] for j in rng.permutation(len(dets))])

    meta = VideoMeta(size[0], size[1], float(fps), n, 0.0, 1.0)
    return Scenario4(court, meta, slots, detections, ShuttleData(float(fps), sx, sy, vis), true_shots)


def write_video4(path: Path, sc: Scenario4) -> None:
    """Vẽ video giả (sân + người + cầu) khớp với kịch bản, để test đọc/ghi video."""
    path.parent.mkdir(parents=True, exist_ok=True)
    w, h = sc.meta.width, sc.meta.height
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), sc.meta.fps, (w, h))
    corners = sc.court.to_px([[0, 0], [COURT_W, 0], [COURT_W, COURT_L], [0, COURT_L]]).astype(np.int32)
    net = sc.court.to_px([[0, COURT_L / 2], [COURT_W, COURT_L / 2]]).astype(np.int32)
    colors = {1: (40, 40, 220), 2: (40, 200, 220), 3: (220, 120, 40), 4: (200, 60, 160)}
    for i in range(sc.meta.n_frames):
        img = np.full((h, w, 3), (70, 110, 70), np.uint8)
        cv2.fillPoly(img, [corners], (60, 90, 150))
        cv2.polylines(img, [corners], True, (255, 255, 255), 3)
        cv2.line(img, tuple(net[0]), tuple(net[1]), (240, 240, 240), 4)
        for s, col in colors.items():
            b = sc.slots[s].bbox[i].astype(int)
            cv2.rectangle(img, (b[0], b[1]), (b[2], b[3]), col, -1)
        if sc.shuttle.visible[i]:
            cv2.circle(img, (int(sc.shuttle.x[i]), int(sc.shuttle.y[i])), 6, (255, 255, 255), -1)
        vw.write(img)
    vw.release()


class FakePersonDetector:
    """Trả phát hiện đã dựng sẵn theo thứ tự frame, bỏ qua điểm ảnh.

    Theo hợp đồng của detector thật: toạ độ ở ảnh ROI đã thu nhỏ (runner sẽ gọi PersonDetection.to_full).
    """

    def __init__(self, sc: Scenario4, roi: tuple[int, int, int, int] = (0, 0, W, H), scale: float = 1.0):
        self.sc, self.roi, self.scale = sc, roi, scale
        self._i = 0
        self.closed = False
        self.calls = 0

    def detect(self, frame: np.ndarray) -> list[PersonDetection]:
        self.calls += 1
        if self._i >= len(self.sc.detections):
            return []
        dets, self._i = self.sc.detections[self._i], self._i + 1
        org = np.array([round(self.roi[0] * self.scale), round(self.roi[1] * self.scale)], dtype=float)
        out = []
        for d in dets:
            kp = d.keypoints.copy()
            kp[:, :2] = kp[:, :2] * self.scale - org
            out.append(PersonDetection((d.bbox.reshape(2, 2) * self.scale - org).reshape(4), kp, d.appearance))
        return out

    def close(self) -> None:
        self.closed = True


class FakeShuttleDetector:
    """Trả ShuttleData dựng sẵn (pixel gốc). Cùng chữ ký với ShuttleDetector (Task 8)."""

    def __init__(self, sc: Scenario4):
        self.sc = sc
        self.closed = False
        self.calls = 0

    def detect(self, video: Path, meta: VideoMeta, court, workdir: Path, log: Callable[[str], None],
               progress: Callable[[float], None] | None = None) -> ShuttleData:
        self.calls += 1
        return self.sc.shuttle

    def close(self) -> None:
        self.closed = True


def _rot90(xy: np.ndarray, old_h: int) -> np.ndarray:
    """Xoay điểm ảnh 90 độ theo chiều kim đồng hồ: (x, y) -> (old_h - y, x)."""
    xy = np.asarray(xy, dtype=float)
    out = np.empty_like(xy)
    out[..., 0], out[..., 1] = old_h - xy[..., 1], xy[..., 0]
    return out


def _rot_box(box: np.ndarray, old_h: int) -> np.ndarray:
    pts = _rot90(np.array([[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]]), old_h)
    return np.array([pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()])


def rotate_scenario4(sc: Scenario4, turns: int = 1) -> Scenario4:
    """Quay cảnh `turns` lần 90 độ theo chiều kim đồng hồ (mô phỏng tệp lưu nghiêng). Toạ độ sân (mét) không đổi."""
    for _ in range(turns % 4):
        sc = _rotate_once(sc)
    return sc


def _rotate_once(sc: Scenario4) -> Scenario4:
    h = sc.meta.height
    court = Court(_rot90(sc.court.corners_px, h).astype(np.float32))
    slots = {}
    for k, t in sc.slots.items():
        slots[k] = SlotTrack(t.slot, t.near_side, np.array([_rot_box(b, h) for b in t.bbox]), _rot90(t.foot_px, h),
                             t.foot_m, _rot90(t.wrists, h), t.conf, t.ambiguous)
    dets = []
    for frame in sc.detections:
        row = []
        for d in frame:
            kp = d.keypoints.copy()
            kp[:, :2] = _rot90(kp[:, :2], h)
            row.append(PersonDetection(_rot_box(d.bbox, h), kp, d.appearance))
        dets.append(row)
    xy = _rot90(np.stack([sc.shuttle.x, sc.shuttle.y], axis=1), h)
    shuttle = ShuttleData(sc.shuttle.fps, xy[:, 0], xy[:, 1], sc.shuttle.visible)
    meta = VideoMeta(sc.meta.height, sc.meta.width, sc.meta.fps, sc.meta.n_frames, 0.0, sc.meta.scale)
    return Scenario4(court, meta, slots, dets, shuttle, sc.true_shots)
