# Phân tích video cầu lông (web, chạy local)

Tải video đánh đơn lên → chọn 4 góc sân → server phân tích → nhận video có overlay kiểu game
(tên người chơi, đếm cú, quãng đường, bản đồ sân) cùng bảng thống kê và heatmap.

```
Next.js (3000) ──HTTP──▶ FastAPI (8000) ──▶ hàng đợi 1 worker ──▶ pipeline
                                                   │
        TrackNetV3 (cầu) ─┐                         ├─ homography từ 4 góc sân
        YOLOv8-pose (người)┴─▶ events.py ─▶ render.py ─▶ overlay.mp4 + result.json
```

## Chạy thử ngay, không cần GPU (chế độ MOCK)

Chế độ này thay TrackNetV3/YOLO bằng dữ liệu giả lập có đáp án đúng, để thử toàn bộ web.

```bash
./setup.sh                      # cài backend + frontend
cd backend && source .venv/bin/activate && python scripts_make_demo.py demo.mp4 && cd ..
BW_MOCK=1 ./dev.sh              # mở http://localhost:3000
```

Tải `demo.mp4` lên, bấm 4 góc theo toạ độ script in ra (hoặc xem ảnh: xa-trái, xa-phải, gần-phải, gần-trái).
Kết quả mong đợi: 12 cú đánh, 2 pha cầu (7 + 5 cú).

Windows (PowerShell), không có bash: tạo venv trong `backend`, `pip install -r requirements.txt`,
chạy `uvicorn app.main:app --port 8000` (đặt `$env:BW_MOCK="1"` nếu muốn mock);
trong `frontend` chạy `npm install` rồi `npm run dev`.

## Chạy với model thật (GPU NVIDIA)

1. Cài PyTorch bản CUDA khớp driver: <https://pytorch.org/get-started/locally/>
2. `./setup.sh --ml` (cài ultralytics, clone TrackNetV3 vào `backend/vendor/`).
   **Đừng** `pip install -r` file `requirements.txt` của TrackNetV3, nó ghim `torch==1.10`.
3. **Bước thủ công:** tải checkpoint TrackNetV3 (link Google Drive in ra ở cuối `setup.sh`),
   đặt `TrackNet_best.pt` và `InpaintNet_best.pt` vào `backend/vendor/TrackNetV3/ckpts/`.
4. `./dev.sh`. Lần đầu chạy, ultralytics tự tải `yolov8m-pose.pt`.

Biến môi trường (đều tuỳ chọn): `BW_POSE_MODEL`, `BW_TRACKNET_DIR`, `BW_TRACKNET_CKPT`,
`BW_INPAINT_CKPT`, `BW_TRACKNET_PYTHON`, `BW_DATA_DIR`, `BW_MAX_MINUTES` (mặc định 15), `BW_MAX_UPLOAD_MB`.

## Cách quay để kết quả tốt

- Chân máy cố định, đặt sau đường biên cuối, nhìn dọc sân về phía lưới, cao ngang ngực trở lên.
- Thấy rõ 4 góc ngoài của sân đôi và cả hai người chơi trong suốt clip. Chỉ hỗ trợ đánh đơn.
- Bấm 4 góc đúng thứ tự: xa-trái, xa-phải, gần-phải, gần-trái. Đường lưới trắng xem trước phải trùng lưới thật.

## Pipeline đánh đôi (4 người chơi)

Pipeline mới, dùng model giấy phép rộng rãi (RTMPose qua `rtmlib` Apache-2.0, `onnxruntime-gpu` MIT, TrackNetV3 cho cầu),
**không** dùng Ultralytics. Chạy từng giai đoạn, lưu kết quả trung gian để chạy lại phần cuối mà không phải dò lại video.

```bash
cd backend
.venv/bin/pip install -r requirements-analysis.txt
# rtmlib kéo theo onnxruntime bản CPU, nó che mất bản GPU. Gỡ cả hai rồi cài lại bản GPU:
.venv/bin/pip uninstall -y onnxruntime onnxruntime-gpu && .venv/bin/pip install "onnxruntime-gpu==1.26.0"

.venv/bin/python -m app.analysis.cli video.mp4 \
  --corners "430,170;850,170;1090,650;190,650" --names "An,Bình,Chi,Dũng" --out ./ket_qua
# tính lại từ giai đoạn cú đánh (không dò lại video): thêm --from-stage shots
```

- Bốn góc theo thứ tự xa-trái, xa-phải, gần-phải, gần-trái, toạ độ pixel của khung đã xoay. Sân phải **dựng đứng, xa ở trên**:
  video lưu nghiêng thì dùng `--rotation 90` (hoặc 180, 270). Video quay dọc (720×1280) dùng bình thường.
- Chỉ hỗ trợ hai vị trí quay: cân giữa sau đường biên cuối, hoặc từ một góc sân; máy cao ngang ngực trở lên, thấy cả sân.
  Quay sát lưới hoặc máy đặt thấp không nằm trong phạm vi.
- Slot 1, 2 là hai người ở nửa sân gần camera, slot 3, 4 ở nửa bên kia lưới. Danh tính theo nửa sân và màu áo, không theo trái/phải.
- Kết quả ghi vào `<out>/analysis/`: `court.json`, `shuttle.json`, `persons.npz`, `tracks.json`, `shots.json`, `rallies.json`, `stats.json`
  và thư mục `done/` đánh dấu giai đoạn hoàn tất. Mỗi tệp JSON có `schema_version`.
- Tốc độ cầu, quãng đường và calo là **ước lượng** từ một camera, không phải số đo chính xác. Loại cú đánh do luật quyết định,
  chỗ nào mơ hồ trả `auto` để chọn tay.
- GPU Pascal (ví dụ Quadro P620): `onnxruntime-gpu` từ 1.27 trở lên build cho CUDA 13, đã bỏ Pascal, vì vậy ghim 1.26.0 (CUDA 12).
  Đặt `BW_ORT_DEVICE=cpu` để buộc chạy CPU, `BW_TRACKNET_BATCH=1` nếu TrackNetV3 hết VRAM.
- Thử nhanh không cần GPU: thêm `--fake` (detector giả trên cảnh tổng hợp). Test GPU thật: `BW_GPU_TESTS=1 pytest -m gpu`.

## Cách tính (và giới hạn)

| Thông số | Cách tính |
|---|---|
| Vị trí người | YOLO-pose lấy mắt cá chân, chiếu qua homography ra toạ độ sân (mét). P1/P2 gán theo nửa sân, không dùng track ID |
| Quãng đường | Cộng bước di chuyển đã làm mượt, bỏ bước nhảy > 0,8 m/frame (nhiễu) |
| Cú đánh | Đỉnh thay đổi vận tốc của cầu (TrackNetV3) **và** cổ tay một người chơi nằm gần cầu |
| Pha cầu | Khoảng lặng giữa hai cú > 2,5 s thì tách pha mới |
| Tốc độ cầu | Khoảng cách mặt sân giữa hai người đánh liên tiếp / thời gian. **Trung bình và là cận dưới**, bỏ qua độ cao và đường cong. Không phải tốc độ đỉnh |

**Chưa được kiểm chứng trên video thật.** Môi trường phát triển không có GPU, checkpoint hay clip thật, nên:
- Toàn bộ logic (homography, phát hiện cú đánh, thống kê, overlay, API, giao diện) đã test trên cảnh giả lập, kể cả khi thêm nhiễu và mất cầu (`pytest backend/tests`) và chạy thử trong trình duyệt.
- Đường chạy model thật (`shuttle.py`, `players.py`) **chưa chạy lần nào**. Có thể lỗi ở môi trường của bạn.
- Các ngưỡng trong `events.Params` mới chỉnh trên dữ liệu giả. Cú smash nhanh, cầu bị che, hoặc TrackNetV3 (huấn luyện chủ yếu trên video phát sóng) chạy kém ở góc quay điện thoại đều có thể làm sai số cú. Hãy thử vài clip thật rồi chỉnh `Params`.

## Giấy phép

- Mã trong repo này: tuỳ bạn đặt.
- TrackNetV3: MIT. Ultralytics YOLO: **AGPL-3.0**. Nếu cung cấp dịch vụ này cho người ngoài tổ chức, cần xem điều khoản AGPL (hoặc mua giấy phép Enterprise / đổi sang model pose khác).
- Các repo tham khảo ý tưởng: Haarshiith/Badminton_HUD_Analytics (MIT), m11ahmed/Badminton-Tracker (MIT), muhammadrahman-hehe/Badminton-AI-Analytics (không có giấy phép, chỉ tham khảo, không sao chép mã).

## Cấu trúc

```
backend/app/main.py            API (upload, chọn góc, chạy, kết quả, video)
backend/app/jobs.py            lưu job dạng file + worker tuần tự
backend/app/pipeline/          geometry, shuttle, players, events, render, run, synthetic (mock)
backend/tests/                 pytest: logic + toàn bộ luồng API ở chế độ mock
frontend/app, components/      Next.js: tải lên, chọn góc sân (có xem trước lưới), kết quả
```

## Việc nên làm tiếp

1. Chạy 3–5 clip thật, chỉnh `events.Params`, nếu cần thêm nút "sửa cú đánh" như AIEdit.
2. Đánh đôi: pipeline đã có (mục trên). Còn trình sửa cú đánh, màn kết quả/HUD/xuất video và khung ứng dụng (bản nháp, hàng đợi).
3. Heatmap theo từng pha cầu, xuất CSV.
4. Khi lên server: thêm đăng nhập, giới hạn dung lượng, chuyển hàng đợi sang Redis/RQ nếu có nhiều GPU.
