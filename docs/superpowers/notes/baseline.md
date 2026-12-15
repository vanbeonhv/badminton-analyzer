# Đường cơ sở trên clip thật (Quadro P620, 2 GB)

Ngày 2026-12-15. `BW_TRACKNET_BATCH=1`, `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `onnxruntime-gpu` 1.26.0 (CUDA EP).
Trước khi đo đã đóng các ứng dụng khác dùng GPU (trình duyệt, IDE…). Desktop vẫn chiếm khoảng 570 MiB VRAM.

## Clip 2: "Thực chiến…7m42s-7m46s" (3840×2160, 50 fps, 4 s, 200 frame)

Góc sân dùng để đo là **ước lượng thô** `1100,1180;2050,1180;3500,2100;150,2100`: clip quay cạnh lưới, máy thấp, góc gần nằm ngoài khung,
**ngoài phạm vi camera đã chốt**. Vì vậy chỉ đo tốc độ/tài nguyên, **không đo độ chính xác**.

| Chỉ số | Lần 1 (ROI cũ) | Lần 2 (ROI giữ khoảng không phía trên) |
|---|---|---|
| Giai đoạn cầu (TrackNetV3, GPU) | ~42 s | 45 s |
| Giai đoạn người (YOLOX-m + RTMPose-m, GPU) | ~36 s (~0,18 s/frame) | 37 s (~0,19 s/frame) |
| Danh tính + cú + thống kê | < 3 s | 2 s |
| Tổng | ~80 s | 84 s (~21 lần thời lượng clip) |
| VRAM đỉnh cả card (gồm ~570 MiB desktop) | 1159 MiB | 1159 MiB |
| Frame thấy cầu | **0%** | 55% |
| Slot có dữ liệu (1/2/3/4) | 1.00 / 0.32 / 1.00 / 1.00 | 1.00 / 0.36 / 1.00 / 1.00 |
| Tỉ lệ frame `ambiguous` (1/2/3/4) | 0.02 / 0.02 / 0 / 0 | 0.04 / 0.04 / 0 / 0 |
| Số cú đánh | 0 | 0 |

- Lần 1 lộ lỗi: ROI chỉ phủ mặt sân + 10% lề nên cầu bay trên cao bị cắt khỏi ảnh đưa vào TrackNet. Đã sửa (ROI giữ hết phía trên).
- 0 cú đánh ở lần 2 chưa kết luận được: với góc sân sai, phép chiếu sân lệch nên nửa sân, vị trí chân và điều kiện "cổ tay sát cầu"
  đều không đáng tin. Không chỉnh ngưỡng nào trong `params.py` vì không có số đo chứng minh.
- Clip 1 (1920×1080, 25 s) không chạy: hai góc gần nằm ngoài khung, không thể đặt 4 góc.

## Chưa đạt / còn thiếu

- **Chưa đo được độ chính xác** (spec mục 8: độ nhạy và độ chính xác ≥ 80%, đúng người đánh ≥ 85%, ≤ 1 lần đổi danh tính/phút).
  Cần clip đúng phạm vi: máy cân giữa sau biên cuối hoặc đặt ở góc sân, cao ngang ngực trở lên, thấy đủ 4 góc; cả ngang và dọc.
- Chưa có nhãn tay (`docs/eval/*.labels.json`): cần clip đúng phạm vi và chủ dự án xác nhận nhãn.
- Tốc độ: ~21× thời lượng clip trên P620, tức một clip 1 phút mất ~20 phút. Hai mô hình chạy tuần tự để vừa VRAM 2 GB.
