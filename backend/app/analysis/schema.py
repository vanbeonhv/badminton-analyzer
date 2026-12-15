"""Mô hình dữ liệu của pipeline đôi và việc ghi/đọc JSON (có schema_version, ghi nguyên tử)."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

SCHEMA_VERSION = 1
ShotType = Literal["serve", "smash", "lift", "drop", "net", "drive", "auto"]
ShotSource = Literal["model", "manual"]


def _to_list(a: np.ndarray) -> Any:
    """Mảng float -> list lồng nhau, NaN thành None (JSON hợp lệ)."""
    return np.where(np.isnan(a), None, a).tolist()


def _from_list(v: Any) -> np.ndarray:
    return np.array(v, dtype=float)  # None -> NaN


@dataclass
class CourtData:
    corners_px: list[list[float]]  # xa-trái, xa-phải, gần-phải, gần-trái (pixel gốc, đã xoay)
    rotation_deg: float
    roi: tuple[int, int, int, int]  # x0, y0, x1, y1 (pixel gốc)
    net_y_m: float
    frame_size: tuple[int, int]  # (rộng, cao) của khung đã xoay, pixel gốc

    def to_dict(self) -> dict:
        return {"corners_px": self.corners_px, "rotation_deg": self.rotation_deg, "roi": list(self.roi),
                "net_y_m": self.net_y_m, "frame_size": list(self.frame_size)}

    @classmethod
    def from_dict(cls, d: dict) -> "CourtData":
        return cls([list(map(float, c)) for c in d["corners_px"]], float(d["rotation_deg"]),
                   tuple(int(v) for v in d["roi"]), float(d["net_y_m"]), tuple(int(v) for v in d["frame_size"]))


@dataclass
class ShuttleData:
    fps: float
    x: np.ndarray  # (N,) pixel gốc, NaN nếu không thấy
    y: np.ndarray
    visible: np.ndarray  # (N,) bool

    def to_dict(self) -> dict:
        return {"fps": self.fps, "x": _to_list(self.x), "y": _to_list(self.y), "visible": self.visible.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "ShuttleData":
        return cls(float(d["fps"]), _from_list(d["x"]), _from_list(d["y"]), np.array(d["visible"], dtype=bool))


@dataclass
class SlotTrack:
    slot: int  # 1..4; 1, 2 gần camera, 3, 4 bên kia lưới
    near_side: bool
    bbox: np.ndarray  # (N,4)
    foot_px: np.ndarray  # (N,2)
    foot_m: np.ndarray  # (N,2) toạ độ sân (mét)
    wrists: np.ndarray  # (N,2,2)
    conf: np.ndarray  # (N,)
    ambiguous: np.ndarray  # (N,) bool

    def to_dict(self) -> dict:
        return {"slot": self.slot, "near_side": self.near_side, "bbox": _to_list(self.bbox),
                "foot_px": _to_list(self.foot_px), "foot_m": _to_list(self.foot_m),
                "wrists": _to_list(self.wrists), "conf": _to_list(self.conf),
                "ambiguous": self.ambiguous.tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "SlotTrack":
        return cls(int(d["slot"]), bool(d["near_side"]), _from_list(d["bbox"]), _from_list(d["foot_px"]),
                   _from_list(d["foot_m"]), _from_list(d["wrists"]), _from_list(d["conf"]),
                   np.array(d["ambiguous"], dtype=bool))


@dataclass
class Shot:
    id: int
    t: float  # giây
    frame: int
    player: int  # slot 1..4
    type: ShotType
    source: ShotSource
    deleted: bool
    speed_kmh: float | None
    rally: int

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Shot":
        return cls(**d)


@dataclass
class Rally:
    id: int
    start_frame: int
    end_frame: int
    shot_ids: list[int]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Rally":
        return cls(**d)


def write_artifact(path: Path, payload: dict) -> None:
    """Ghi JSON nguyên tử (ghi .tmp rồi đổi tên), UTF-8, có schema_version."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps({"schema_version": SCHEMA_VERSION, **payload}, ensure_ascii=False, allow_nan=False),
                   encoding="utf-8")
    os.replace(tmp, path)


def read_artifact(path: Path) -> dict:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if int(data.get("schema_version", 0)) > SCHEMA_VERSION:
        raise ValueError(f"{Path(path).name}: schema_version {data['schema_version']} mới hơn bản hỗ trợ ({SCHEMA_VERSION})")
    return data
