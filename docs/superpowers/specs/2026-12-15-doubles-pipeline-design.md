# Thiết kế: Pipeline phân tích đánh đôi (phần 1 trên 4)

Trạng thái: **chờ duyệt**. Ngày: 2026-12-15.
Tài liệu gốc về sản phẩm cần clone: [`../../v-skor-video-editor.md`](../../v-skor-video-editor.md).

## 1. Mục đích và lý do

Chủ dự án muốn clone đúng tính năng "Phân tích pha cầu" của V-SKOR thành **thành phẩm cho người ngoài dùng**, không phải bản thử nghiệm.
Công việc được chia thành 4 phần độc lập, làm lần lượt, mỗi phần có thiết kế riêng:

1. **Pipeline đôi** (tài liệu này): từ video ra dữ liệu phân tích cho đánh đôi.
2. Editor "Kiểm tra cú đánh": timeline, marker, sửa người đánh/loại cú, sửa hộp người chơi.
3. Bước "Kết quả": HUD nhiều giao diện, hiệu ứng, cắt video, xuất bằng ffmpeg.
4. Khung ứng dụng: stepper, lưu nháp, hàng đợi xử lý, chọn video và chọn góc sân, tài khoản nếu cần.

Phần 1 đi đầu vì hai phần sau chỉ có việc để làm khi đã có dữ liệu 4 người, cú đánh có loại và người đánh. Bản V-SKOR cũng không hoàn hảo, họ để người dùng tự sửa ở bước 4. Vì vậy phần 1 cần **đủ tốt để người dùng sửa nhanh**, không cần chính xác tuyệt đối.

## 2. Mục tiêu

- Đầu vào: video đánh đôi đã cắt (tối đa 1 phút), 4 góc sân do người dùng đánh dấu (có thể nằm ngoài khung hình), góc xoay nếu video nghiêng.
- Đầu ra: các tệp JSON mô tả 4 người chơi theo từng khung hình, cú đánh (thời điểm, người đánh, loại, tốc độ cầu ước lượng), pha cầu và thống kê (quãng đường, calo, heatmap).
- Dữ liệu ở dạng mà editor (phần 2) **sửa được từng phần tử** và thống kê **tính lại được** từ dữ liệu đã sửa.
- Mọi thành phần chạy trong sản phẩm đều có giấy phép cho phép dùng thương mại và không buộc công bố mã nguồn dịch vụ.
- Chạy được từng giai đoạn riêng, lưu kết quả trung gian, chạy lại hoặc tiếp tục sau khi dừng.
- Chạy được trên GPU 2 GB VRAM dùng chung với desktop (máy phát triển: Quadro P620).

## 3. Không phải mục tiêu

- Giao diện editor, HUD, xuất video, stepper, tài khoản (các phần 2, 3, 4).
- Chế độ "Đơn" và "Tự động" (đếm số người). Mô hình dữ liệu cho phép 2 hoặc 4 người, nhưng chỉ đánh đôi được kiểm thử và hoàn thiện ở phần này. Luồng đơn hiện có phải **không bị hỏng**.
- Chế độ đánh dấu "gần lưới" và camera thấp. Chỉ hỗ trợ camera ở độ cao ngang ngực trở lên, thấy cả sân, đặt chính giữa sau biên cuối hoặc ở góc sân, quay dọc hoặc ngang.
- Hiệu chỉnh méo ống kính góc rộng.
- Xử lý ngay trên thiết bị người dùng.
- Huấn luyện model mới. Phân loại cú đánh bằng luật.
- Âm thanh, replay, lời bình.

## 4. Phản mục tiêu (những thứ khiến dự án thất bại dù chạy được)

- Số liệu ước lượng được trình bày như số đo chính xác. Tốc độ cầu, calo phải giữ nhãn "ước lượng".
- Hai người đổi số giữa chừng mà không báo. Pipeline phải ghi lại đoạn nào danh tính không chắc chắn.
- Kéo vào một thư viện hoặc model có giấy phép buộc mở mã (AGPL) hoặc cấm thương mại.
- Gắn chặt với TrackNetV3 trong khi giấy phép dữ liệu của checkpoint chưa rõ.

## 5. Ràng buộc

- **Môi trường phát triển:** Python 3.14 trong `backend/.venv`, Quadro P620 (Pascal, compute 6.1, 2 GB, còn khoảng 800 MiB trống khi desktop đang chạy). PyTorch bản `cu126` đã chạy được. Đo thực tế: clip 25 giây tốn khoảng 400 giây, trong đó TrackNetV3 khoảng 218 giây ở batch 1 và YOLO-pose khoảng 167 giây.
- **Giấy phép đã kiểm tra:** `rtmlib` Apache-2.0, `onnxruntime-gpu` MIT, `supervision` MIT. Loại: `ultralytics` (AGPL-3.0), `boxmot` (AGPL-3.0). Trọng số RTMPose/YOLOX của OpenMMLab: mã Apache-2.0, **điều khoản dữ liệu huấn luyện chưa kiểm hết**.
- **Chưa rõ giấy phép:** checkpoint TrackNetV3 (mã MIT nhưng dữ liệu huấn luyện chưa kiểm). Do đó phát hiện cầu phải nằm sau một giao diện thay thế được.
- **Dữ liệu thử hiện có:** 2 clip, đều ngang, quay chéo từ gần lưới. Clip 1: 1080p 30 fps, 25 giây, 4 người. Clip 2: 4K 50 fps, 4 giây, 4 người, ống kính góc rộng, hai người gần camera che nhau, có khán giả ngồi mép khung. **Chưa có clip dọc hay chính giữa sau biên cuối.**
- Mã hiện tại tính ngưỡng theo số frame (`events.Params`), đúng cho khoảng 30 fps. Clip 4K là 50 fps.

## 6. Các hướng đã cân nhắc

| | Mô tả | Được | Mất |
|---|---|---|---|
| A | Mở rộng tại chỗ: giữ TrackNetV3 chạy subprocess, đổi YOLO sang RTMPose, nâng P1/P2 thành 4 slot, thêm luật loại cú | Nhanh nhất, giữ test cũ | Video bị đọc 3 lần. Dữ liệu là mảng NumPy, editor không sửa từng cú được. Phần lớn phải viết lại ở phần 2 |
| **B** | **Pipeline nhiều giai đoạn, đọc video một lần, lưu kết quả trung gian theo mô hình dữ liệu của doc** | Editor và phần Kết quả dựng lên mà không phải làm lại. Chạy lại/tiếp tục từng giai đoạn. Đổi được detector cầu | Viết nhiều hơn A trước khi thấy kết quả đầu tiên |
| C | Tự huấn luyện model phát hiện cú đánh | Có thể chính xác hơn | Chưa có dữ liệu gán nhãn. Loại bỏ. Dữ liệu người dùng sửa ở editor sẽ thành nhãn cho sau này |

**Đã chọn B.** Lý do: sản phẩm cuối cần editor sửa từng cú đánh và từng hộp người, nên dữ liệu phải sửa được ngay từ phần 1.

## 7. Thiết kế

### 7.1 Các giai đoạn

```
đọc video (1 lần) → [court] → cắt vùng sân → ┬─ cầu ───────────┬→ danh tính 4 slot → cú đánh → thống kê → lưu
                                              └─ người + pose ──┘
```

| # | Giai đoạn | Việc làm | Đầu ra |
|---|---|---|---|
| 0 | Đọc | Đọc video đã cắt, quy về thời gian theo giây. Thu nhỏ ngay khi giải mã nếu video lớn (4K). Áp góc xoay. | khung hình, `fps`, kích thước |
| 1 | Sân | 4 góc (xa-trái, xa-phải, gần-phải, gần-trái, tọa độ pixel, có thể ngoài khung) → homography tới sân chuẩn BWF 6,1 × 13,4 m. Kiểm tra lồi, đúng thứ tự, diện tích. | `court.json` |
| 2 | Cắt vùng sân | Hộp bao của sân cộng lề, cắt và đổi kích thước cho các detector. Giữ phép biến đổi để đưa toạ độ về pixel gốc. | `roi` trong `court.json` |
| 3a | Cầu | Giao diện `ShuttleDetector`; bản cài đầu tiên bọc TrackNetV3. Chạy trên vùng đã cắt. | `shuttle.json` |
| 3b | Người và pose | `rtmlib`: bộ phát hiện người (YOLOX hoặc RTMDet) cộng RTMPose 17 điểm, chạy bằng onnxruntime-gpu. Lấy hộp, cổ tay, mắt cá chân. | phát hiện thô theo frame |
| 4 | Danh tính | Gán 4 slot, xem 7.2. | `tracks.json` |
| 5 | Cú đánh | Đỉnh thay đổi vận tốc cầu (tính theo giây) cộng người có cổ tay gần cầu nhất (trong 4 người). Gộp thành pha cầu. Ước lượng tốc độ. Phân loại 6 loại bằng luật. | `shots.json`, `rallies.json` |
| 6 | Thống kê | Quãng đường, tốc độ chạy, calo (MET theo tốc độ, cân nặng mặc định 65 kg), heatmap, tốc độ cầu. **Hàm thuần** từ `tracks` + `shots`. | `stats.json` |

Giai đoạn 3a và 3b chạy **lần lượt**, giải phóng GPU giữa hai bước, vì chỉ có khoảng 800 MiB VRAM trống.

### 7.2 Danh tính 4 người

Quy ước theo doc: slot 1, 2 ở nửa **gần camera**, slot 3, 4 ở nửa **bên kia lưới**.

- Trong đánh đôi, người chơi không băng qua lưới, nên **thuộc nửa sân nào** là tín hiệu ổn định nhất. Dùng homography và đường lưới `y = 6,7 m` để chia nửa.
- Trong cùng một nửa, hai người dùng tracker (`supervision` ByteTrack) kết hợp đặc trưng ngoại hình (màu áo) để giữ danh tính khi che nhau. Hai người này hay đổi chỗ trước-sau, nên **không** gán theo trái-phải cố định.
- Người ngoài sân (khán giả, người ở sân bên cạnh) bị loại bằng vị trí chân so với sân cộng biên.
- Mỗi frame ghi `conf`. Mỗi đoạn liên tục có nghi ngờ đổi danh tính ghi cờ `ambiguous` để editor sau này tô sáng.

### 7.3 Mô hình dữ liệu (JSON trong thư mục job)

Chỉ số khung hình tính theo video đã cắt, kèm `fps` để đổi ra giây.

- `court.json`: `corners_px[4]`, `rotation_deg`, `roi`, `net_y_m`.
- `shuttle.json`: theo frame `x, y, visible` (pixel gốc).
- `tracks.json`: theo slot `1..4`: `near_side` (bool), và theo frame `bbox`, `foot_px`, `foot_m`, `wrists`, `conf`, `ambiguous`.
- `shots.json`: danh sách `Shot { id, t, frame, player (1..4), type, source ("model"|"manual"), deleted, speed_kmh?, rally }`. `type` thuộc `serve | smash | lift | drop | net | drive | auto`.
- `rallies.json`: `Rally { id, start_frame, end_frame, shot_ids }`.
- `stats.json`: tính từ `tracks` + `shots` (chỉ shot `deleted=false`) bằng một hàm, để editor sửa xong gọi lại.
- Mỗi tệp có `schema_version`.

### 7.4 Phân loại 6 loại cú đánh bằng luật

Chỉ có quỹ đạo cầu 2D trên ảnh và vị trí người trên mặt sân, không có độ cao. Luật dùng: tốc độ và hướng cầu sau cú đánh, vị trí người đánh (gần lưới hay cuối sân), khoảng thời gian tới cú kế tiếp, điểm rơi ước lượng, và cú đầu pha cầu.

| Loại | Dấu hiệu chính |
|---|---|
| Giao cầu | Cú đầu của pha cầu |
| Smash | Cầu nhanh sau cú đánh, đánh từ vùng giữa/cuối sân, về phía sân đối phương, bay ngắn |
| Lốp cầu | Cầu bay lâu, rơi về cuối sân đối phương |
| Bỏ nhỏ | Đánh từ gần lưới, cầu rơi gần lưới, bay ngắn |
| Sát lưới | Đánh sát lưới, cầu thấp và chậm |
| Tạt cầu | Cầu nhanh, bay thẳng, không vượt cao |

Khi độ tin cậy thấp, `type = auto`. Ngưỡng cụ thể do người lập kế hoạch chỉnh trên clip thật.

### 7.5 Chạy lại và tiếp tục

Mỗi giai đoạn ghi tệp kết quả và một dấu hoàn tất. Chạy lại bỏ qua giai đoạn đã xong và có thể bắt đầu từ giai đoạn bất kỳ. Điều này phục vụ nút "Tạm dừng" và "Kiểm tra lại" của doc. Mỗi giai đoạn báo tiến độ.

### 7.6 Thời gian thay vì số frame

Mọi ngưỡng trong `events.Params` đổi sang giây (hoặc frame suy ra từ `fps`), để cùng một cấu hình chạy đúng cho 30 và 50 fps.

## 8. Kiểm thử và tiêu chí thành công

- **Giữ xanh:** các test hiện có và chế độ `BW_MOCK=1`. Mở rộng kịch bản giả lập (`synthetic.py`) lên 4 người.
- **Đơn vị:** chia nửa sân, gán danh tính, phát hiện cú đánh, từng luật phân loại, hàm thống kê (kể cả khi bỏ cú `deleted`).
- **Đánh giá trên clip thật:** một script tính độ chính xác so với nhãn tay (thời điểm cú đánh, người đánh, loại). Nhãn gán tay cho 2 clip hiện có và các clip sắp có.
- **Chỉ tiêu ban đầu (đề xuất của tôi, sẽ đặt lại sau khi có đường cơ sở):** độ nhạy và độ chính xác phát hiện cú đánh ≥ 80%, đúng người đánh ≥ 85%, không quá 1 lần đổi danh tính trên mỗi phút video.
- **Tốc độ:** ghi lại thời gian từng giai đoạn trên clip 1 phút. Không đặt chỉ tiêu cứng cho tới khi biết GPU thật ở máy chủ.

## 9. Quyết định do tôi tự đưa ra (hãy kiểm tra)

- Xử lý trên máy chủ GPU, không xử lý trên thiết bị người dùng.
- `rtmlib` + onnxruntime-gpu cho người và pose, `supervision` cho tracker.
- Phân loại cú đánh bằng luật; `auto` khi không chắc.
- Danh tính chia theo nửa sân, không gán trái-phải.
- Chỉ sửa được đánh đôi ở phần này; đơn giữ nguyên chức năng cũ.
- Calo tính bằng MET theo tốc độ chạy, mặc định 65 kg theo doc.
- Chấp nhận méo ống kính và chỉ cảnh báo.
- Phần 1 chưa có giao diện nên nhận đầu vào qua một lệnh CLI (video đã cắt, `court.json` hoặc 4 góc, tuỳ chọn góc xoay, số người) và qua API hiện có. Video đã được cắt đoạn trước khi vào pipeline (việc cắt thuộc phần 4).
- Góc xoay `rotation_deg` là số độ quay theo chiều kim đồng hồ, áp dụng lên khung hình ngay khi đọc, trước mọi giai đoạn khác; 4 góc sân được người dùng đánh dấu trên khung đã xoay.
- Tốc độ chạy trong calo dùng bảng MET theo ngưỡng tốc độ di chuyển, giá trị cụ thể do người lập kế hoạch chọn từ nguồn công bố và ghi chú nguồn.

## 10. Rủi ro và việc cần kiểm chứng đầu tiên

1. **onnxruntime-gpu trên Pascal (P620):** chưa chạy thử. Nếu thất bại, phương án dự phòng là chạy RTMPose bằng onnxruntime CPU hoặc nạp model sang PyTorch. Đây là việc kiểm chứng đầu tiên của kế hoạch.
2. **Giấy phép checkpoint TrackNetV3 và trọng số RTMPose/YOLOX:** phải kiểm tra điều khoản dữ liệu huấn luyện trước khi ra sản phẩm. Nếu dữ liệu huấn luyện cấm dùng thương mại, cần checkpoint khác hoặc huấn luyện lại.
3. **Thiếu clip dọc và clip chính giữa sau biên cuối:** chưa thể kiểm chứng 2 trong 4 tổ hợp camera. Thu thập clip là đầu việc riêng.
4. **Danh tính khi che nhau nhiều** (đã thấy ở clip 2) là nguồn lỗi chính dự kiến.
5. **Clip 4 giây quá ngắn** để đo độ chính xác phát hiện cú đánh.
6. **Tốc độ xử lý:** khoảng 16 phút cho clip 1 phút ở mức hiện tại trên P620. Cắt vùng sân và đọc một lần kỳ vọng giảm, chưa đo.

## 11. Để người lập kế hoạch quyết định

- Ngưỡng phát hiện cú đánh và từng luật phân loại.
- Tham số ByteTrack, đặc trưng ngoại hình, cách xử lý khi tracker mất người.
- Kích thước model RTMPose/detector cụ thể.
- Cỡ lề khi cắt vùng sân và cỡ ảnh đưa vào TrackNetV3.
- Cách tổ chức mã (module, tên hàm) và cách giữ chế độ mock song song.
- Cách giữ luồng đơn hiện tại không hỏng khi `result.json` đổi schema.
