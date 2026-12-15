# onnxruntime-gpu trên Quadro P620 (Pascal, sm_61)

Ngày: 2026-12-15. Lệnh: `BW_ORT_DEVICE=cuda .venv/bin/python scripts_probe_ort.py <clip 1>`.

**Kết quả: CUDA chạy được.** Cả YOLOX-m (phát hiện người) và RTMPose-m body7 (17 điểm) dùng
`['CUDAExecutionProvider', 'CPUExecutionProvider']`. Clip 1, khung giây 2: 4 người, keypoints `(4, 17, 2)`,
**169 ms/frame** (khoảng 6 fps) cho cả phát hiện và pose, sau khi đã khởi động.

## Các bẫy đã gặp
1. `pip install rtmlib` kéo theo `onnxruntime` (CPU) cài đè lên `onnxruntime-gpu`: chỉ còn `CPUExecutionProvider`.
   Cách xử lý: gỡ `onnxruntime` rồi cài lại `onnxruntime-gpu` (xem `requirements-analysis.txt`).
2. `onnxruntime-gpu 1.32.0` (bản mới nhất) build cho **CUDA 13**: thiếu `libcublas.so.13`, `libcudart.so.13`;
   CUDA 13 cũng không còn hỗ trợ Pascal. Dùng **1.26.0** (CUDA 12, có wheel cp314).
3. Cần gọi `onnxruntime.preload_dlls()` để nạp thư viện CUDA 12 từ các gói `nvidia-*-cu12` đi kèm torch cu126.
4. `rtmlib.Body` trả `keypoints (N,17,2)` và `scores (N,17)` tách riêng, không trả bbox. Lấy bbox từ
   `body.det_model(frame)` rồi gọi `body.pose_model(frame, bboxes=bboxes)`.

## Quyết định
Dùng `BW_ORT_DEVICE=cuda` làm mặc định; `cpu` là dự phòng (chưa cần). Model tải về `~/.cache/rtmlib`
(YOLOX-m humanart 48 MB, RTMPose-m body7). Giấy phép trọng số: xem Task 16.
