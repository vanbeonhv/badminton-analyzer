"""Thăm dò onnxruntime + rtmlib trên máy này: python scripts_probe_ort.py <video>
Đặt BW_ORT_DEVICE=cpu để ép chạy CPU."""
import os
import sys
import time

import cv2
import onnxruntime as ort

device = os.environ.get("BW_ORT_DEVICE", "cuda")
if device == "cuda":
    ort.preload_dlls()  # nạp thư viện CUDA 12 từ các gói nvidia-*-cu12 (cùng torch cu126)
print("onnxruntime", ort.__version__, "available:", ort.get_available_providers())

from rtmlib import Body  # noqa: E402

cap = cv2.VideoCapture(sys.argv[1])
cap.set(cv2.CAP_PROP_POS_MSEC, 2000)
ok, frame = cap.read()
assert ok, "không đọc được khung hình"
body = Body(mode="balanced", backend="onnxruntime", device=device)
print("provider det :", body.det_model.session.get_providers())
print("provider pose:", body.pose_model.session.get_providers())

t = time.time(); body.det_model(frame); print(f"khởi động (lần 1): {time.time() - t:.2f}s")
n = 10
t = time.time()
for _ in range(n):
    bboxes = body.det_model(frame)
    kps, scores = body.pose_model(frame, bboxes=bboxes)
dt = (time.time() - t) / n
print(f"người phát hiện: {len(bboxes)} | keypoints {kps.shape} | {dt * 1000:.0f} ms/frame")
