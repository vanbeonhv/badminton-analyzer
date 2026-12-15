"""Chấm điểm kết quả so với nhãn tay.

    python -m app.analysis.evaluate <thư mục analysis> <clip.labels.json>

Nhãn: {"clip": str, "shots": [{"t", "player", "type"|null}], "anchors": [{"t", "slot", "foot_px": [x, y]}]}
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .schema import Shot, SlotTrack, read_artifact

# Chỉ tiêu của spec, mục 8
TARGET_RECALL = 0.80
TARGET_PRECISION = 0.80
TARGET_HITTER = 0.85
TARGET_ID_ERRORS_PER_MIN = 1.0
ANCHOR_TOL_BOX = 0.1  # lệch quá chừng này x chiều cao hộp là nhầm danh tính


@dataclass
class Labels:
    clip: str
    shots: list[dict]
    anchors: list[dict]


def load_labels(path: Path) -> Labels:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    return Labels(str(d.get("clip", "")), list(d.get("shots", [])), list(d.get("anchors", [])))


def _ratio(num: int, den: int) -> float | None:
    return num / den if den else None


def _match(shots: list[Shot], labels: list[dict], tol_s: float) -> list[tuple[Shot, dict]]:
    """Ghép 1-1 theo thời gian, ưu tiên cặp gần nhất, chỉ nhận cặp lệch không quá tol_s."""
    pairs = sorted(((abs(s.t - lab["t"]), i, j) for i, s in enumerate(shots) for j, lab in enumerate(labels)
                    if abs(s.t - lab["t"]) <= tol_s), key=lambda p: p[0])
    used_s, used_l, out = set(), set(), []
    for _, i, j in pairs:
        if i not in used_s and j not in used_l:
            used_s.add(i)
            used_l.add(j)
            out.append((shots[i], labels[j]))
    return out


def score(shots: list[Shot], tracks: dict[int, SlotTrack], labels: Labels, fps: float, tol_s: float = 0.15) -> dict:
    live = [s for s in shots if not s.deleted]
    matched = _match(live, labels.shots, tol_s)
    typed = [(s, lab) for s, lab in matched if lab.get("type")]
    errors = 0
    for a in labels.anchors:
        tr = tracks.get(int(a["slot"]))
        f = round(float(a["t"]) * fps)
        if tr is None or not (0 <= f < len(tr.foot_px)) or np.isnan(tr.foot_px[f]).any() or np.isnan(tr.bbox[f]).any():
            errors += 1
            continue
        height = float(tr.bbox[f][3] - tr.bbox[f][1])
        if float(np.hypot(*(tr.foot_px[f] - np.asarray(a["foot_px"], float)))) > ANCHOR_TOL_BOX * height:
            errors += 1
    return {
        "recall": _ratio(len(matched), len(labels.shots)),
        "precision": _ratio(len(matched), len(live)),
        "hitter_accuracy": _ratio(sum(1 for s, lab in matched if s.player == int(lab["player"])), len(matched)),
        "type_accuracy": _ratio(sum(1 for s, lab in typed if s.type == lab["type"]), len(typed)),
        "identity_errors": errors,
        "n_anchors": len(labels.anchors),
        "n_labels": len(labels.shots),
        "n_detected": len(live),
    }


def _fmt(v: float | None) -> str:
    return "n/a" if v is None else f"{v * 100:.1f}%"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m app.analysis.evaluate")
    ap.add_argument("analysis_dir", type=Path)
    ap.add_argument("labels", type=Path)
    args = ap.parse_args(argv)

    shots = [Shot.from_dict(s) for s in read_artifact(args.analysis_dir / "shots.json")["shots"]]
    tdata = read_artifact(args.analysis_dir / "tracks.json")
    tracks = {int(k): SlotTrack.from_dict(v) for k, v in tdata["tracks"].items()}
    fps = float(tdata["fps"])
    n = max((len(t.foot_px) for t in tracks.values()), default=0)
    minutes = n / fps / 60 if n else 0.0
    r = score(shots, tracks, load_labels(args.labels), fps)

    def row(name: str, val: str, target: str, ok: bool | None) -> None:
        mark = "-" if ok is None else ("ĐẠT" if ok else "CHƯA")
        print(f"{name:<22}{val:>10}   chỉ tiêu {target:<10} {mark}")

    print(f"Clip: {load_labels(args.labels).clip}  |  nhãn {r['n_labels']} cú, phát hiện {r['n_detected']} cú, {minutes:.2f} phút")
    row("recall", _fmt(r["recall"]), "≥ 80%", None if r["recall"] is None else r["recall"] >= TARGET_RECALL)
    row("precision", _fmt(r["precision"]), "≥ 80%", None if r["precision"] is None else r["precision"] >= TARGET_PRECISION)
    row("hitter_accuracy", _fmt(r["hitter_accuracy"]), "≥ 85%",
        None if r["hitter_accuracy"] is None else r["hitter_accuracy"] >= TARGET_HITTER)
    row("type_accuracy", _fmt(r["type_accuracy"]), "(chưa có)", None)
    per_min = r["identity_errors"] / minutes if minutes else None
    row("identity_errors", f"{r['identity_errors']}/{r['n_anchors']}",
        "≤ 1 /phút", None if per_min is None else per_min <= TARGET_ID_ERRORS_PER_MIN)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
