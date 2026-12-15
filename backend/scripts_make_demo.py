"""Sinh video demo giả lập + in 4 góc sân, để thử web ở chế độ BW_MOCK=1.

    python scripts_make_demo.py demo.mp4
"""
import sys
from pathlib import Path

from app.pipeline.synthetic import SYN_CORNERS, write_video

out = Path(sys.argv[1] if len(sys.argv) > 1 else "demo.mp4")
write_video(out)
print(f"Đã tạo {out}")
print("4 góc sân (xa-trái, xa-phải, gần-phải, gần-trái):", SYN_CORNERS)
