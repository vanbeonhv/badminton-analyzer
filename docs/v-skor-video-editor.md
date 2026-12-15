# V-SKOR: tính năng "Phân tích pha cầu" (edit video)

Tài liệu khảo sát để clone. Nguồn: app v-skor.com (bản 1193), quan sát ngày 2026-12-15, kèm bài hướng dẫn trong Trung tâm trợ giúp của họ.
Phạm vi: chỉ phần phân tích và chỉnh video. Bỏ qua giao lưu, cộng đồng, chat, premium, hồ sơ.

Ảnh nằm ở `images/` (đường dẫn tương đối từ file này).

Chú thích nguồn thông tin:
- **[Quan sát]**: mình thấy trực tiếp trên màn hình và có ảnh.
- **[Trợ giúp]**: lấy từ bài hướng dẫn của V-SKOR, chưa chụp được ảnh.

---

## 1. Tổng quan luồng

Routes: `#/analisis` (trung tâm), `#/video-analisis` (tab Kết quả). Hai tab trên cùng: **Phân tích** (video mới) và **Kết quả** (danh sách video đã làm).

Stepper 5 bước, hiện ở trung tâm phân tích:

| # | Bước | Nội dung | Nguồn |
|---|------|----------|-------|
| 1 | Video | Chọn môn, chọn video, cắt đoạn tối đa 1 phút | Quan sát + Trợ giúp |
| 2 | Sân | Chọn số người chơi, đánh dấu góc sân | Trợ giúp |
| 3 | Xử lý | Chạy model nhận diện, có Tạm dừng, tiến độ được lưu | Trợ giúp |
| 4 | Kiểm tra | Sửa cú đánh, người chơi (màn hình "Kiểm tra cú đánh") | Quan sát |
| 5 | Kết quả | Chỉnh HUD, hiệu ứng, âm thanh, định dạng, rồi Tạo video | Quan sát |

Bản nháp lưu theo từng bước: đóng giữa chừng, lần sau hiện thẻ **Tiếp tục chỉnh sửa** (ghi "Bước 4 · Kiểm tra cú đánh · chưa lưu") với nút **Bỏ** và **Tiếp tục sửa**.

![Trung tâm phân tích, stepper và bản nháp](images/hub-01-stepper-resume-draft.jpg)

Bắt đầu video mới khi còn bản nháp thì hiện hộp xác nhận "Bỏ bản chỉnh sửa này?" (Hủy / Bỏ, làm mới).

![Xác nhận bỏ bản nháp](images/hub-04-discard-draft-confirm.jpg)

Tab Kết quả liệt kê video, nút **Sửa kết quả** mở lại editor.

![Tab Kết quả](images/hub-03-results-tab.jpg)

---

## 2. Bước 1: Chọn video

[Quan sát]
- Dòng "Môn thể thao: Cầu lông" với nút **Đổi** (Trợ giúp: cầu lông, tennis, padel, pickleball, bóng chuyền).
- Tiêu đề "Chọn video trận đấu", 3 gạch đầu dòng hướng dẫn quay: điện thoại đứng yên, thấy cả sân kể cả lưới, video gốc từ camera (không qua WhatsApp).
- Mục xổ xuống **Xem ví dụ vị trí camera**.
- Nút lớn **Chọn video**.
- Nút phụ **Xem kết quả mẫu** (xem trước kết quả từ trận mẫu khi chưa có video).
- Liên kết "Chưa có video? Xem cách quay", dòng "Miễn phí, không giới hạn số video".

![Bước 1 phía trên](images/hub-01-stepper-resume-draft.jpg)
![Bước 1 phía dưới: chọn video, kết quả mẫu](images/hub-02-choose-video-and-sample.jpg)

[Trợ giúp] sau khi chọn video:
- Kéo hai tay nắm ở **Cắt video** để chọn đoạn, tối đa 1 phút (gói Brand tối đa 3 phút). Kéo phần giữa để dời cả đoạn. Bấm **Tiếp**.
- Video dài: nút **Tự tìm phần hay nhất** quét toàn bộ video trên máy và đề xuất vài đoạn, vẫn kéo chỉnh được. Không có trên iPhone.
- Chọn số người chơi: **Đôi**, **Đơn**, hoặc **Tự động**. Sau này đổi được.

---

## 3. Bước 2: Đánh dấu sân

[Trợ giúp]
- Mở toàn màn hình, gồm cả vùng xám quanh video. Bấm từng điểm theo số đang sáng trên sơ đồ nhỏ phía trên (4 góc sân).
- Góc sân nằm ngoài video: bấm vào vùng xám theo hướng vạch sân.
- Kéo 1 ngón để dời khung nhìn, chụm 2 ngón để zoom, có nút xem toàn bộ.
- Hai chế độ đánh dấu: **4 góc** hoặc **gần lưới** (cho camera thấp, sân bị cắt). Nút đổi qua lại.
- Nút **Video bị nghiêng? Xoay** để xoay video, các điểm xoay theo. Nếu bỏ sót, lúc xử lý tự xoay.
- Chỉnh tinh: bấm số điểm (1 đến 4) rồi kéo ngón tay ở bất kỳ đâu, điểm đó dịch chậm và có kính lúp. Nút **Đặt lại điểm**.
- Có sơ đồ sân vàng phủ lên video để kiểm tra khớp vạch. Cảnh báo: "Điểm chưa nằm trên sân", "Điểm chưa khớp", "Vạch sân chưa khớp".
- Nút trợ giúp (dấu hỏi tròn) cho gửi video cho đội ngũ nếu gặp khó.

Cần tự thử lại với một video mới để chụp ảnh bước này (xem mục 8).

---

## 4. Bước 3: Xử lý

[Trợ giúp]
- Có 2 nơi xử lý: trên thiết bị người dùng (iPhone dùng server; Android, iPad, laptop xử lý tại máy) hoặc trên máy chủ.
- Trước khi chạy hiện "Sẵn sàng xử lý trên điện thoại?" kèm thời gian ước tính, nút **Bắt đầu xử lý**, tuỳ chọn "Đừng hiện lại".
- Có **Tạm dừng** và tiếp tục sau, tiến độ được lưu. Giữ màn hình sáng khi xử lý tại máy.
- Xử lý trên server: gửi xong có thể thoát app, có thông báo khi xong. Kết quả vào tab Kết quả.
- Đoạn 3 phút lâu hơn đoạn 1 phút khoảng 3 lần.

Gợi ý cho clone: bản local của bạn (FastAPI) tương ứng với chế độ "máy chủ". Cần job queue, trạng thái tiến độ, và lưu nháp sau mỗi bước.

---

## 5. Bước 4: Kiểm tra cú đánh (editor chính)

Màn hình toàn màn hình, tiêu đề "KIỂM TRA CÚ ĐÁNH", dòng phụ "22 cú đánh" kèm thanh tiến độ 5 đoạn. Nút **X** thoát (nháp được lưu), nút **Xong** (góc trên phải) sang bước Kết quả, nút **(!)** mở lại tour hướng dẫn.

![Editor sạch](images/review-12-editor-clean.jpg)

### 5.1 Các vùng giao diện

1. **Video** ở giữa. Hộp bao quanh 4 người chơi, có nhãn số (1 xanh ngọc, 2 xanh dương, 3 tím, 4 cam). Góc dưới phải có nhãn thời gian ("Séc 2").
2. **Dòng hướng dẫn**: "Chạm vào dấu tròn để kiểm tra cú đánh. Nhấp chuột phải vào dấu để mở menu nhanh."
3. **Hàng điều khiển phát**: cú đánh trước `‹`, `-1` (lùi 1 khung), Play, `+1` (tiến 1 khung), cú đánh sau `›`, tốc độ (`1x`, `0,5x`), nút tiếng (tắt/bật).
4. **Nhóm CHỈNH SỬA**: **Sửa người chơi**, **Cầu sân bên**.
5. **Nhóm ÂM THANH & REPLAY**: **Âm thanh phát sóng**, **Replay**.
6. **Nút nổi "Thêm cú đánh"** góc dưới phải video, hiện thời điểm hiện tại (ví dụ 0:00,00). Chỉ hiện khi video dừng ở chỗ chưa có dấu.
7. **Thanh thời gian**: thước giây, dải ảnh thu nhỏ (filmstrip) với các vòng tròn màu có số người chơi, nút zoom `+` / `−` (nhãn "10 giây" là độ rộng cửa sổ).
8. **Thanh mỏng dưới cùng**: toàn bộ video, mỗi cú đánh là một vạch màu. Khung trắng là vùng đang xem. Video dài thì kéo khung này.

### 5.2 Dấu cú đánh trên thanh thời gian

[Trợ giúp] Vòng tròn màu có số = 1 cú đánh (màu/số = người chơi). Vòng gạch chéo = đã đánh dấu "không phải cú đánh", không tính. Có icon âm thanh phía trên thanh thời gian (trắng = bình luận viên, cam = khán giả).

### 5.3 Chọn một cú đánh

Bấm vào vòng tròn: video nhảy tới khung đó, hộp người đánh tô đậm kèm nhãn "Người chơi 4 · cú đánh". Thanh dưới đổi thành:
- Tiêu đề "CÚ ĐÁNH 1 · 0:00,75" kèm chip nguồn **TỪ CÔNG CỤ** (model dự đoán) và dòng "Cú đánh này chưa có replay hay âm thanh".
- Nút đỏ **Không phải cú đánh** (phím tắt `D`).
- Nhóm CÚ ĐÁNH NÀY: nút người chơi (**Người chơi 4**) và nút loại (**Loại: tự động**).
- Nhóm REPLAY: **Tạo replay**.
- Nút **Xong** (bỏ chọn).

![Chọn một cú đánh](images/review-13-marker-selected-quick-menu.jpg)

**Menu nhanh**: chuột phải (hoặc giữ lâu trên điện thoại) lên dấu tròn, hiện 3 nút: Không phải cú đánh, Người đánh, Loại cú đánh. Chọn một cái là menu đóng.

### 5.4 Đổi loại cú đánh

Hộp thoại "ĐỔI LOẠI CÚ ĐÁNH" ("Cú đánh thứ 1 · Người chơi 4 · 0:00"). 6 loại, mỗi loại một màu và một icon quỹ đạo:

| Loại | Phụ đề | Màu |
|------|--------|-----|
| Giao cầu | đầu pha cầu | xanh ngọc |
| Smash | sắc và dốc | cam đỏ |
| Lốp cầu | cao về cuối sân | xanh dương |
| Bỏ nhỏ | rơi gần lưới | tím |
| Sát lưới | mỏng sát lưới | vàng cam |
| Tạt cầu | nhanh và thẳng | xanh đậm |

Có nút **Về dự đoán của công cụ** để hoàn nguyên (Trợ giúp).

![Đổi loại cú đánh](images/review-14-dialog-shot-type.jpg)

### 5.5 Đổi người đánh

Hộp thoại "AI ĐÃ ĐÁNH?" ("Cú đánh lúc 0:00,75"). 4 thẻ người chơi có ảnh nhân vật hoạt hình: 1 và 2 "Gần camera", 3 và 4 "Phía bên kia lưới". Thẻ đang chọn có dấu tick. Nút cuối **Không phải cú đánh, xóa**.
Mẹo [Trợ giúp]: bấm thẳng vào số trong vòng tròn cũng mở nhanh.

![Ai đã đánh](images/review-15-dialog-who-hit.jpg)

### 5.6 Sửa người chơi (dấu nhận diện sai)

Hộp thoại "SỬA NGƯỜI CHƠI": "Chạm vào người chơi, rồi chạm đúng người trong video, áp dụng từ khung hình này. Dấu bị dính vào khán giả? Chạm Xóa, dấu sẽ mất khỏi người đó." 4 thẻ, mỗi thẻ có nút **Xóa**. Luồng: chọn thẻ số, rồi bấm đúng người trên video để gán lại box từ khung hình đó trở đi.

![Sửa người chơi](images/review-16-dialog-edit-players.jpg)

### 5.7 Cầu sân bên (xóa hoạt ảnh cầu thừa)

Bấm nút, trên video hiện banner "Chạm vào hoạt ảnh cầu ở sân bên cạnh", dưới thanh điều khiển chỉ còn nút **Hủy**, tiêu đề "XÓA HOẠT ẢNH CẦU". Bấm vào hoạt ảnh cầu sai trong video để xóa.

![Chế độ xóa cầu sân bên](images/review-17-mode-remove-side-shuttle.jpg)

### 5.8 Thêm cú đánh bị sót

[Trợ giúp] Dừng video đúng lúc vợt chạm cầu, dùng `-1` / `+1` để tìm khung chính xác, bấm **Thêm cú đánh**, chọn người chơi. Cú đánh do người thêm có nguồn khác với "TỪ CÔNG CỤ".

### 5.9 Phím tắt (laptop)

- `F`: đánh dấu cú đánh tại vị trí video hiện tại.
- `D`: xóa cú đánh đang chọn (bấm `D` lần nữa để hoàn tác).
- Chuột phải lên dấu: menu nhanh.
- Chụm 2 ngón (điện thoại) hoặc nút `+` `−` (laptop): zoom thanh thời gian.

### 5.10 Âm thanh và Replay trong bước kiểm tra

- **Âm thanh phát sóng** (Premium): bật bình luận viên và không khí sân. Khi bật, có nút **Thêm âm thanh** để chèn câu/khán giả ở bất kỳ giây nào, và mỗi cú đánh có Thêm âm thanh riêng. Biểu tượng âm thanh trắng = bình luận viên, cam = khán giả.
- **Replay**: replay chuyển động chậm của cú đánh hay nhất được thêm vào cuối video. Muốn replay cụ thể: chọn cú đánh rồi **Tạo replay**.
- Nút loa cạnh tốc độ phát cho nghe tiếng gốc cùng hiệu ứng, để biết đã khớp chưa.

### 5.11 Tour hướng dẫn 11 bước

Lần đầu vào có tour phủ mờ, mỗi bước khoanh sáng một vùng, có "Bỏ qua", "Tiếp", "Đừng hiện lại", chỉ báo `n/11`. Nút (!) mở lại. Nội dung từng bước:

| Bước | Tiêu đề | Ảnh |
|------|---------|-----|
| 1 | Chạm vào người chơi trong video (đánh dấu người chơi sai, chọn "Không phải người chơi, xóa dấu") | ![](images/review-01-tour-1-tap-player.jpg) |
| 2 | Hoặc dùng Sửa người chơi | ![](images/review-02-tour-2-edit-player.jpg) |
| 3 | Xóa hoạt ảnh cầu | ![](images/review-03-tour-3-remove-side-shuttle.jpg) |
| 4 | Kéo thanh thời gian (khung nhìn, -1/+1, vòng tròn, chụm zoom, thanh mỏng = toàn video) | ![](images/review-04-tour-4-timeline.jpg) |
| 5 | Cú đánh không được nhận ra? (Thêm cú đánh) | ![](images/review-05-tour-5-add-shot.jpg) |
| 6 | Chạm hoặc giữ dấu cú đánh (menu nhanh: Xóa, Người đánh, Loại cú đánh) | ![](images/review-06-tour-6-marker-menu.jpg) |
| 7 | Nghe âm thanh | ![](images/review-07-tour-7-original-audio.jpg) |
| 8 | Âm thanh phát sóng | ![](images/review-08-tour-8-broadcast-audio.jpg) |
| 9 | Biểu tượng âm thanh phía trên thanh thời gian | ![](images/review-09-tour-9-audio-icons.jpg) |
| 10 | Replay chuyển động chậm | ![](images/review-10-tour-10-replay.jpg) |
| 11 | Xong chưa? (bấm Xong để xem kết quả và lưu video) | ![](images/review-11-tour-11-done.jpg) |

---

## 6. Bước 5: Kết quả (chỉnh giao diện video rồi tạo)

Bố cục laptop 3 cột, header "KẾT QUẢ" ("0:25 video · 22 cú đánh · 1 pha cầu"), nút **X** thoát, nút **(!)**.

![Màn hình Kết quả](images/result-01-effects-panel-theme.jpg)

### 6.1 Cột trái: xem trước

- Preview video có HUD phủ lên (theo định dạng đã chọn). Phần tử HUD quan sát được:
  - Logo + tiêu đề "PHÂN TÍCH PHA CẦU".
  - Thẻ **Tốc độ cầu** (ví dụ "không đo được", "tốc độ ban đầu · ước tính").
  - Thẻ **Loại cú đánh**.
  - Thẻ **Quãng đường & calo** cho P1 đến P4 (kcal, m).
  - Thẻ **Cú đánh số** ("đang chờ pha cầu").
  - **Bản đồ sân** (minimap) với chấm màu từng người.
  - Nhãn tên người chơi P2, P3, P4 phía trên đầu, vòng sóng dưới chân.
  - Dải dưới: "Người chơi đã kiểm tra cú đánh · chuyển động & tốc độ ước tính" và địa chỉ web.
- Điều khiển: Play, thanh seek ("0:00 / 0:25"), nút loa (chỉ cho preview, video lưu vẫn có tiếng), nút **3D**.
- **Cắt video** bên dưới: filmstrip với 2 tay nắm đầu/cuối, hiển thị "0:00 - 0:25 (25 giây)". Tối thiểu 1 giây.

### 6.2 Cột giữa: Hiệu ứng

Preset nội dung (4 thẻ): **Đầy đủ** (mọi dữ liệu), **Gọn** (chỉ số quan trọng), **Điện ảnh** (video không HUD), **Tùy chỉnh** (tự chọn).
Thanh "Nội dung video của bạn: 28 giây" (độ dài video sẽ lưu, gồm cả phần thêm vào cuối như replay). 3 tab:

**Tab Nội dung video**: "TRONG LÚC CHƠI", công tắc **HUD phân tích**, lưới thẻ bật/tắt có tick: Bảng tỉ số, Tốc độ, Loại cú đánh, Số cú đánh, Bản đồ sân, Quãng đường và calo, Tên người chơi, Hoạt ảnh. Công tắc **Calo**. (Trợ giúp: còn có Khoảnh khắc smash và Sau video.)

![Tab Nội dung video](images/result-02-tab-video-content.jpg)

**Tab Giao diện**: thẻ **Giao diện HUD** (19 giao diện) với dropdown: Tech (mặc định), Cổ điển, Neon, Truyện tranh, Wayang, Forest, Phát sóng đêm, Phát sóng sáng, và các giao diện Premium (Emerald Glass, Racing, Alpine, Platformer...).

![Dropdown giao diện HUD](images/result-04-hud-theme-dropdown.jpg)

Mục "HOẠT ẢNH VÀ HIỆU ỨNG" gồm các dropdown:
- Hoạt ảnh người chơi: Mặc định của kiểu, Pulse Halo, Vector Lock, Orbit HUD, Nổi bật, Không.
- Hoạt ảnh quả cầu: Plasma, Electric, Sonic, Lock On, Không.
- Cầu rơi: Sóng trên sàn, Không.
- Vợt chạm cầu: Chớp khi smash, Chớp mỗi cú đánh, Không.
- Màu HUD (Premium), Độ trong suốt HUD (Premium), Cỡ HUD (thu nhỏ đến 80%), Hộp tên người chơi (Đầy, Trong suốt, Rất trong suốt), Khi nhãn tên chồng nhau (Mờ dần / Xếp chồng), Ngôn ngữ trong video (Indonesia, Anh, Việt).
- Hai giao diện "Phát sóng" gộp video ngang vào khung 9:16.

**Tab Âm thanh** (Premium): công tắc **Bình luận viên** (lời bình tiếng Anh ở khoảnh khắc hay: giao cầu đầu, smash, pha dài, cuối pha) và **Không khí sân vận động** (khán giả, vỗ tay, reo hò, kiểu Khán đài sôi động / Kèn sân vận động). Không có gói vẫn thử ở preview nhưng không lưu vào video.

![Tab Âm thanh](images/result-03-tab-audio.jpg)

### 6.3 Cột phải: xuất và chỉnh khung hình

- Nút lớn **Tạo** (xuất video).
- Nút **‹ Kiểm tra lại** (quay về bước 4, các lựa chọn khác không mất).
- Chọn định dạng: **Dọc 9:16 (Reels)** hoặc **Ngang 16:9**.
- "CHỈNH HIỂN THỊ": nút **Đến người chơi** và **Đặt lại**; slider **Zoom** (100%), **Xoay** (0°), **Exposure**, **Độ bão hòa**; nút **Dời** 4 hướng (kéo video để dời, cuộn để zoom, dấu người chơi dính theo).
- **Focus 1 người chơi** (Premium): camera zoom mượt theo một người ở đoạn họ đánh dấu.

Thêm [Trợ giúp]: tên người chơi sửa bằng cách bấm vào dòng người chơi trên bảng Dữ liệu người chơi hoặc bấm người trong video. Cân nặng (mặc định 65 kg) dùng tính calo. Thay đổi hiện ngay trong preview, video lưu giống hệt preview.

---

## 7. Gợi ý kiến trúc cho bản clone

Suy ra từ hành vi quan sát, không phải thông tin nội bộ của V-SKOR.

**Dữ liệu cần có**
- `Project`: video gốc, môn, đoạn cắt (start, end), số người (đôi/đơn/auto), 4 điểm sân (hoặc 2 điểm lưới) + góc xoay, `step` hiện tại, trạng thái "chưa lưu".
- `Track` (người chơi 1..4): box theo khung hình, cờ "gần camera / phía bên kia", tên, cân nặng.
- `Shot`: thời điểm (giây), `player_id`, `type` (6 loại hoặc `auto`), `source` (`model` / `manual`), `deleted`, tốc độ cầu ước tính, replay (có/không), audio cue.
- `Rally` (pha cầu): nhóm các shot.
- `RenderSettings`: định dạng, preset nội dung, các cờ HUD, theme, các hiệu ứng, crop, zoom/xoay/exposure/saturation, ngôn ngữ, calo.

**Model và pipeline** (bạn đã có hướng FastAPI + Next.js): detect/track người, ước lượng vị trí trên sân từ 4 điểm (homography), phát hiện cú đánh (chạm cầu), phân loại 6 loại, ước tính tốc độ cầu, calo từ quãng đường.

**UI cần làm** (theo thứ tự đề xuất)
1. Editor bước 4: video + overlay box + filmstrip timeline + marker + menu nhanh + 3 hộp thoại (loại, người đánh, sửa người chơi) + phím `F`/`D` + undo.
2. Bước 5: preview có HUD (canvas hoặc WebGL), cột Hiệu ứng, Cắt video, xuất bằng ffmpeg.
3. Stepper + lưu nháp (bước 1 đến 3), tour hướng dẫn.

---

## 8. Phần chưa chụp được

- Bước 2 (đánh dấu sân), bước 3 (xử lý), bước chọn/cắt video: cần chọn video mới, mà việc đó sẽ hủy bản nháp đang có (đang ở "Bước 4, chưa lưu"). Mô tả ở trên lấy từ bài trợ giúp.
- Nút **3D**, nút **Tạo** (xuất video), bảng Dữ liệu người chơi (tên, cân nặng), thanh Cắt video khi kéo: chưa bấm để tránh tạo video/ghi đè.
- Các giao diện Premium bị khóa nên không xem được.
- Bài trợ giúp liên quan còn lại: "Cách quay video chơi cho đúng" (`#analisis-rekam`), "Phân tích bị lỗi hoặc quá lâu" (`#analisis-gagal`), "Xử lý trên điện thoại hoặc trên máy chủ" (`#analisis-kirim`).
