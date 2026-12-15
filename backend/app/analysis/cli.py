"""Chạy pipeline đánh đôi từ dòng lệnh.

    python -m app.analysis.cli VIDEO --corners "x1,y1;x2,y2;x3,y3;x4,y4" [--rotation 0] [--names "A,B,C,D"]
        [--out DIR] [--from-stage STAGE] [--fake]

Bốn góc theo thứ tự: xa-trái, xa-phải, gần-phải, gần-trái, toạ độ pixel của khung ĐÃ XOAY (sân dựng đứng, xa ở trên).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .runner import STAGES, AnalysisRequest, run_analysis


def parse_corners(text: str) -> list[list[float]]:
    parts = [p.strip() for p in text.split(";") if p.strip()]
    if len(parts) != 4:
        raise ValueError("Cần đúng 4 góc sân, dạng x1,y1;x2,y2;x3,y3;x4,y4")
    out = []
    for p in parts:
        xy = p.split(",")
        if len(xy) != 2:
            raise ValueError(f"Góc '{p}' phải có dạng x,y")
        try:
            out.append([float(xy[0]), float(xy[1])])
        except ValueError:
            raise ValueError(f"Góc '{p}' không phải số") from None
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m app.analysis.cli", description="Phân tích video cầu lông đánh đôi")
    ap.add_argument("video", type=Path)
    ap.add_argument("--corners", required=True, help='"x1,y1;x2,y2;x3,y3;x4,y4" (xa-trái, xa-phải, gần-phải, gần-trái)')
    ap.add_argument("--rotation", type=float, default=0.0, help="độ xoay theo chiều kim đồng hồ để sân dựng đứng")
    ap.add_argument("--names", default="", help='"A,B,C,D" tên 4 người chơi (slot 1, 2 gần camera, 3, 4 phía xa)')
    ap.add_argument("--out", type=Path, default=None, help="thư mục công việc (mặc định: cạnh video)")
    ap.add_argument("--from-stage", choices=STAGES, default=None, help="tính lại từ giai đoạn này")
    ap.add_argument("--fake", action="store_true", help="dùng detector giả trên cảnh tổng hợp (kiểm thử, không cần GPU)")
    args = ap.parse_args(argv)

    try:
        corners = parse_corners(args.corners)
        names = {i + 1: n.strip() for i, n in enumerate(args.names.split(",")) if n.strip()}
        out = args.out or args.video.with_name(args.video.stem + "_analysis")
        req = AnalysisRequest(args.video, corners, args.rotation, names)
        if args.fake:
            from .court_stage import build_court_data, person_roi
            from .synthetic4 import FakePersonDetector, FakeShuttleDetector, build_scenario4
            from .video_io import probe_video

            sc = build_scenario4()
            meta = probe_video(args.video, args.rotation)
            roi = person_roi(build_court_data(corners, args.rotation, (meta.width, meta.height)))
            shuttle, persons = FakeShuttleDetector(sc), FakePersonDetector(sc, roi, meta.scale)
        else:
            from .person_detector import RtmlibDetector
            from .shuttle_detector import TrackNetV3Detector

            shuttle, persons = TrackNetV3Detector(), RtmlibDetector()

        def report(frac: float, msg: str) -> None:
            print(f"[{frac * 100:5.1f}%] {msg}", file=sys.stderr, flush=True)

        run_analysis(out, req, shuttle, persons, report, lambda s: print(s, file=sys.stderr, flush=True),
                     start_stage=args.from_stage)
    except ValueError as e:
        print(f"Lỗi: {e}", file=sys.stderr)
        return 2
    print(f"Xong. Kết quả ở {out / 'analysis'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
