# Pipeline phân tích đánh đôi: Kế hoạch triển khai

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Xây pipeline đọc video đánh đôi đã cắt và 4 góc sân, xuất JSON gồm 4 người chơi theo từng khung hình, cú đánh (người đánh, loại, tốc độ ước lượng), pha cầu và thống kê, ở dạng editor sau này sửa được.

**Architecture:** Gói mới `backend/app/analysis/` chạy các giai đoạn tuần tự (court, shuttle, persons, identity, shots, stats), mỗi giai đoạn ghi kết quả vào `<job>/analysis/` kèm dấu hoàn tất để chạy lại hoặc tiếp tục. Gói cũ `backend/app/pipeline/` (luồng đơn) không bị sửa, chỉ được tái sử dụng (`geometry.Court`, `events.smooth_track_xy`, `shuttle.run_tracknet`).

**Tech Stack:** Python 3.14, numpy/scipy/opencv, `rtmlib` + `onnxruntime-gpu` (người và pose), `supervision` ByteTrack, TrackNetV3 (cầu, sau giao diện thay thế được), FastAPI hiện có, pytest.

**Spec:** [`../specs/2026-12-15-doubles-pipeline-design.md`](../specs/2026-12-15-doubles-pipeline-design.md)

## Global Constraints

- Lệnh `pytest` trong kế hoạch nghĩa là `.venv/bin/python -m pytest` chạy từ thư mục `backend/`.
- Không import `ultralytics` hoặc `boxmot` trong `backend/app/analysis/` (AGPL-3.0). Được dùng: `rtmlib` (Apache-2.0), `onnxruntime-gpu` (MIT), `supervision` (MIT).
- Mọi ngưỡng theo **giây**, đổi sang frame bằng `to_frames`; kết quả giống nhau ở 30 và 50 fps.
- Sân chuẩn BWF 6,1 × 13,4 m, lưới `y = 6,7 m`. Slot 1, 2 ở nửa **gần camera**, slot 3, 4 ở nửa **bên kia lưới**. Danh tính chia theo nửa sân, không gán trái-phải cố định.
- `Shot.type` thuộc `serve | smash | lift | drop | net | drive | auto`; `Shot.source` thuộc `model | manual`; mỗi tệp JSON có `schema_version`.
- Thống kê là **hàm thuần** từ `tracks` + `shots` (bỏ shot `deleted`). Tốc độ cầu và calo luôn là ước lượng.
- Toạ độ pixel trong mọi tệp kết quả là pixel của **khung đã xoay, ở độ phân giải gốc** (xử lý có thể chạy ở độ phân giải thấp hơn, kết quả được quy về gốc). Đây là quyết định của kế hoạch, theo đúng ý "pixel gốc" của spec.
- Giai đoạn cầu và giai đoạn người chạy **lần lượt**, `close()` giải phóng GPU giữa hai bước (còn khoảng 800 MiB VRAM).
- Test hiện có và `BW_MOCK=1` luồng đơn phải luôn xanh. Tệp kết quả ghi nguyên tử (ghi `.tmp` rồi `os.replace`), JSON `ensure_ascii=False`, UTF-8.
- Commit message kết thúc bằng dòng `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`.

## Review Focus

Các tình huống spec ngầm đòi hỏi nhưng không nêu, dễ làm hỏng nhất, mỗi dòng có test ở task sở hữu:

1. Cầu không thấy ở bất kỳ frame nào: 0 cú đánh, không lỗi, thống kê hữu hạn (Task 8, 9, 11).
2. Có ít hơn 4 người (hoặc người ra khỏi khung): vẫn đủ 4 slot, dòng thiếu là NaN với `conf = 0`, không lỗi (Task 7, 11).
3. Dừng giữa chừng một giai đoạn để lại tệp dở: lần chạy sau không coi là đã xong (Task 12).
4. Video dọc và video xoay 90°, góc sân nằm ngoài khung (Task 3, 4).
5. Cú đánh sát đầu hoặc cuối clip, clip ngắn hơn cửa sổ tính vận tốc: không lỗi, chỉ số trong phạm vi (Task 9).

---

### Task 1: Môi trường, khung gói, kiểm tra onnxruntime-gpu trên Pascal

**Files:**
- Create: `backend/requirements-analysis.txt`, `backend/pytest.ini`, `backend/app/analysis/__init__.py`, `backend/tests/analysis/__init__.py`, `backend/tests/analysis/test_license_guard.py`, `backend/scripts_probe_ort.py`, `docs/superpowers/notes/ort-pascal.md`

**Interfaces:**
- Produces: biến môi trường `BW_ORT_DEVICE` (`cuda` | `cpu`, mặc định `cuda`) mà `RtmlibDetector` (Task 5) đọc; marker pytest `gpu`.

- [ ] **Step 1:** Viết `test_license_guard.py::test_analysis_package_has_no_agpl_imports`: duyệt AST mọi `.py` trong `app/analysis/`, khẳng định không có `import`/`from` nào bắt đầu bằng `ultralytics` hay `boxmot`. `pytest.ini` khai báo marker `gpu` (bỏ qua trừ khi đặt `BW_GPU_TESTS=1`, qua `conftest.py` trong `tests/analysis/`).
- [ ] **Step 2:** Chạy `pytest tests/analysis/test_license_guard.py -v`. Mong đợi: PASS (gói còn rỗng, test canh giữ cho các task sau).
- [ ] **Step 3:** Tạo `requirements-analysis.txt` gồm `rtmlib`, `onnxruntime-gpu`, `supervision`. Cài bằng `.venv/bin/pip install -r requirements-analysis.txt`. Kiểm tra `torch.__version__` vẫn là `2.14.1+cu126`. Lưu ý: `rtmlib` tự tải trọng số model (khoảng vài chục MB) về `~/.cache/rtmlib` lần đầu chạy, đã nằm trong phạm vi duyệt của kế hoạch này.
- [ ] **Step 4:** Viết `scripts_probe_ort.py <video>`: lấy 1 khung ở giây 2, tạo detector người và pose của `rtmlib` với `backend='onnxruntime'`, `device` theo `BW_ORT_DEVICE`; in `onnxruntime.get_available_providers()`, provider session thực sự dùng, số người phát hiện, ms mỗi frame. Thử `onnxruntime.preload_dlls()` trước nếu thiếu thư viện CUDA (dùng các thư viện `nvidia-*-cu12` đã cài cùng torch).
- [ ] **Step 5:** Chạy với clip đầu tiên trong thư mục gốc dự án. Mong đợi: `CUDAExecutionProvider` nằm trong provider đang dùng và phát hiện ≥ 3 người. Nếu CUDA không chạy trên P620 (sm_61) hoặc lỗi: ghi nguyên văn lỗi, chọn dự phòng `BW_ORT_DEVICE=cpu`, đo lại tốc độ. Ghi kết quả (cả hai trường hợp) vào `docs/superpowers/notes/ort-pascal.md`: lệnh, provider, ms/frame, quyết định.
- [ ] **Step 6:** Commit: `chore(analysis): môi trường rtmlib/onnxruntime và kiểm tra Pascal`.

### Task 2: Mô hình dữ liệu, JSON và tham số theo giây

**Files:**
- Create: `backend/app/analysis/schema.py`, `backend/app/analysis/params.py`, `backend/tests/analysis/test_schema.py`

**Interfaces:**
- Produces (`schema.py`): `SCHEMA_VERSION = 1`; `ShotType` (Literal); dataclass `CourtData(corners_px, rotation_deg, roi, net_y_m, frame_size)`, `ShuttleData(fps, x, y, visible)` (mảng NumPy `(N,)`), `SlotTrack(slot, near_side, bbox (N,4), foot_px (N,2), foot_m (N,2), wrists (N,2,2), conf (N,), ambiguous (N,))`, `Shot(id, t, frame, player, type, source, deleted, speed_kmh, rally)`, `Rally(id, start_frame, end_frame, shot_ids)`; mỗi lớp có `to_dict()` và `from_dict()`; `write_artifact(path: Path, payload: dict) -> None` (thêm `schema_version`, ghi nguyên tử); `read_artifact(path: Path) -> dict` (lỗi `ValueError` nếu `schema_version` lớn hơn `SCHEMA_VERSION`).
- Produces (`params.py`): `AnalysisParams` (dataclass bất biến) với các trường và mặc định: `max_gap_s=0.17`, `vel_window_s=0.10`, `change_thr_per_s=0.105`, `min_gap_s=0.35`, `merge_same_player_s=0.6`, `reach_ratio=0.75`, `rally_gap_s=2.5`, `min_speed_kmh=5.0`, `max_speed_kmh=400.0`, `max_player_speed_ms=24.0`, `court_margin_m=1.0`, `appearance_weight_m=3.0`, `ambiguous_iou=0.30`, `type_min_conf=0.5`, `default_weight_kg=65.0`; các trường ngưỡng loại cú thêm ở Task 10. `to_frames(seconds: float, fps: float, minimum: int = 1) -> int` (`max(minimum, round(seconds * fps))`).

- [ ] **Step 1:** Viết test: `test_slot_track_roundtrip_keeps_nan` (NaN ghi thành `null`, đọc lại thành NaN, hình dạng mảng giữ nguyên); `test_shot_roundtrip_and_schema_version` (`write_artifact` rồi `read_artifact` có `schema_version == 1`, `Shot.from_dict(s.to_dict()) == s`); `test_newer_schema_rejected` (`ValueError`); `test_artifact_is_atomic_and_utf8` (không còn tệp `.tmp`, chuỗi "Anh Tú" đọc lại đúng); `test_to_frames` (`to_frames(0.4, 30) == 12`, `to_frames(0.4, 50) == 20`, `to_frames(0.01, 30) == 1`).
- [ ] **Step 2:** Chạy `pytest tests/analysis/test_schema.py -v`. Mong đợi: FAIL (chưa có module).
- [ ] **Step 3:** Cài đặt `schema.py` và `params.py` theo Interfaces. Mảng NumPy chuyển sang list lồng nhau với `NaN` thành `None`.
- [ ] **Step 4:** Chạy lại. Mong đợi: PASS.
- [ ] **Step 5:** Commit: `feat(analysis): mô hình dữ liệu JSON và tham số theo giây`.

### Task 3: Đọc video một lần (xoay, thu nhỏ)

**Files:**
- Create: `backend/app/analysis/video_io.py`, `backend/tests/analysis/test_video_io.py`

**Interfaces:**
- Produces: `VideoMeta(width, height, fps, n_frames, rotation_deg, scale)` (frozen; `width`/`height` là kích thước khung đã xoay ở độ phân giải gốc; `scale` ≤ 1 là tỉ lệ xử lý so với gốc; thuộc tính `proc_size -> (int, int)`); `probe_video(path: Path, rotation_deg: float = 0.0, max_side: int = 1280) -> VideoMeta` (`ValueError` tiếng Việt "Không mở được video" hoặc "Video không có frame hợp lệ"); `iter_frames(path: Path, meta: VideoMeta) -> Iterator[np.ndarray]` (BGR, đã xoay và thu nhỏ). Xoay theo chiều kim đồng hồ; bội số của 90 đổi chỗ `width` và `height`, góc khác giữ nguyên khung và xoay quanh tâm.

- [ ] **Step 1:** Viết test (video nhỏ tạo bằng `cv2.VideoWriter` trong `tmp_path`): `test_probe_downscales_4k` (8 frame 3840×2160, `max_side=1280` cho `scale ≈ 1/3`, `proc_size == (1280, 720)`); `test_portrait_video_dims` (720×1280, `max_side=1280` giữ `scale == 1`, `width == 720`); `test_rotation_90_swaps_dims` (640×360, 90° cho `width == 360`, `height == 640` và frame đầu ra có `shape == (640, 360, 3)`); `test_iter_frames_yields_all_frames`; `test_unreadable_video_raises_valueerror`.
- [ ] **Step 2:** Chạy `pytest tests/analysis/test_video_io.py -v`. Mong đợi: FAIL.
- [ ] **Step 3:** Cài đặt theo Interfaces với `cv2.VideoCapture`; `scale = min(1, max_side / max(width, height))`.
- [ ] **Step 4:** Chạy lại. Mong đợi: PASS.
- [ ] **Step 5:** Commit: `feat(analysis): đọc video một lần, xoay và thu nhỏ`.

### Task 4: Giai đoạn sân và cắt vùng sân

**Files:**
- Create: `backend/app/analysis/court_stage.py`, `backend/tests/analysis/test_court_stage.py`

**Interfaces:**
- Consumes: `CourtData` (Task 2); `app.pipeline.geometry.Court`, `validate_corners`.
- Produces: `build_court_data(corners_px: list[list[float]], rotation_deg: float, frame_size: tuple[int, int], margin_ratio: float = 0.10) -> CourtData` (`ValueError` mang thông báo của `validate_corners`; `roi = (x0, y0, x1, y1)` ở độ phân giải gốc, là hộp bao của sân cộng lề, cắt theo khung, không bao giờ rỗng; `net_y_m = 6.7`); `court_model(data: CourtData) -> Court`; `crop_roi(frame: np.ndarray, roi: tuple[int, int, int, int], scale: float) -> np.ndarray` (cắt trên khung đã thu nhỏ theo `scale`); `roi_to_full(xy: np.ndarray, roi, scale: float) -> np.ndarray` (`xy / scale + (x0, y0)`).

- [ ] **Step 1:** Viết test: `test_roi_contains_in_frame_corners_with_margin`; `test_corners_outside_frame_clip_roi_not_empty` (hai góc gần có `y` lớn hơn chiều cao khung, ROI vẫn có diện tích dương và nằm trong khung); `test_invalid_corners_raise_vietnamese_message` (tứ giác không lồi); `test_net_and_model` (`net_y_m == 6.7`, `court_model(d).to_court(corners)` gần `[[0,0],[6.1,0],[6.1,13.4],[0,13.4]]`); `test_crop_and_map_roundtrip` (với `scale = 0.5`, một điểm ở khung gốc sau khi cắt và `roi_to_full` về lại trong ±1 px); `test_portrait_frame` (frame_size `(720, 1280)`).
- [ ] **Step 2:** Chạy `pytest tests/analysis/test_court_stage.py -v`. Mong đợi: FAIL.
- [ ] **Step 3:** Cài đặt theo Interfaces, tái sử dụng `validate_corners` (cho phép góc lệch ngoài khung tới 0,5 lần).
- [ ] **Step 4:** Chạy lại. Mong đợi: PASS.
- [ ] **Step 5:** Commit: `feat(analysis): giai đoạn sân, ROI và phép chiếu`.

### Task 5: Giao diện phát hiện người và pose (rtmlib)

**Files:**
- Create: `backend/app/analysis/person_detector.py`, `backend/tests/analysis/test_person_detector.py`, `backend/tests/analysis/test_rtmlib_gpu.py`

**Interfaces:**
- Consumes: `Court` (pipeline.geometry), `roi_to_full` (Task 4).
- Produces: `PersonDetection(bbox: (4,), keypoints: (17,3) x,y,score theo thứ tự COCO, appearance: (48,) chuẩn hoá L1)` với `to_full(roi, scale) -> PersonDetection`; `KP_CONF = 0.3`; `class PersonPoseDetector(Protocol)` gồm `detect(frame: np.ndarray) -> list[PersonDetection]` (toạ độ theo khung đưa vào) và `close() -> None`; `foot_point(d) -> np.ndarray(2)` (trung bình hai mắt cá chân có `score ≥ KP_CONF`, nếu không thì giữa đáy bbox); `filter_on_court(dets, court: Court, margin_m: float = 1.0) -> list[PersonDetection]`; `torso_histogram(frame, bbox, keypoints) -> np.ndarray(48)` (histogram H, S, V mỗi kênh 16 bin trên vùng thân); `save_persons(path: Path, frames_dets: list[list[PersonDetection]]) -> None` và `load_persons(path: Path) -> list[list[PersonDetection]]` (định dạng `.npz`); `class RtmlibDetector(device: str | None = None)` (mặc định đọc `BW_ORT_DEVICE`, dùng bộ phát hiện người cộng RTMPose của `rtmlib`, lấy 17 điểm đầu của đầu ra 26 điểm, tính `appearance` bằng `torso_histogram`).

- [ ] **Step 1:** Viết test: `test_foot_point_uses_ankles_when_confident`; `test_foot_point_falls_back_to_bbox_bottom`; `test_filter_on_court_drops_spectator` (sân giả lập `SYN_CORNERS` từ `app.pipeline.synthetic`, người có chân cách sân hơn 1 m bị loại, người trong sân được giữ); `test_torso_histogram_distinguishes_colors` (mảnh áo đỏ so với xanh: khoảng cách L1 > 1,0; cùng màu < 0,1; tổng bằng 1); `test_to_full_roundtrip`; `test_save_load_persons_roundtrip`. Test tích hợp `test_rtmlib_gpu.py` (marker `gpu`): `RtmlibDetector().detect(khung ở giây 2 của clip đầu tiên)` trả ≥ 3 người, `keypoints.shape == (17, 3)`.
- [ ] **Step 2:** Chạy `pytest tests/analysis/test_person_detector.py -v`. Mong đợi: FAIL.
- [ ] **Step 3:** Cài đặt theo Interfaces. `RtmlibDetector` khởi tạo model chậm (lần gọi đầu), `close()` xoá tham chiếu session.
- [ ] **Step 4:** Chạy lại (không kể test `gpu`). Mong đợi: PASS. Rồi chạy `BW_GPU_TESTS=1 pytest tests/analysis/test_rtmlib_gpu.py -v`. Mong đợi: PASS.
- [ ] **Step 5:** Commit: `feat(analysis): giao diện phát hiện người, RTMPose, đặc trưng ngoại hình`.

### Task 6: Cảnh giả lập 4 người

**Files:**
- Create: `backend/app/analysis/synthetic4.py`, `backend/tests/analysis/test_synthetic4.py`

**Interfaces:**
- Consumes: `SYN_CORNERS`, `RALLIES_T`, `Court` (pipeline), `PersonDetection` (Task 5), `SlotTrack`, `ShuttleData`, `VideoMeta`.
- Produces: `Scenario4(court: Court, meta: VideoMeta, slots: dict[int, SlotTrack], detections: list[list[PersonDetection]], shuttle: ShuttleData, true_shots: list[tuple[int, int]])` (`true_shots` là `(frame, slot)`); `build_scenario4(fps: float = 30.0, *, occlude: bool = False, seed: int = 0) -> Scenario4`; `write_video4(path: Path, sc: Scenario4) -> None`; `FakePersonDetector(sc)` và `FakeShuttleDetector(sc)` tuân theo giao diện của Task 5 và Task 8 (`FakePersonDetector.detect` bỏ qua điểm ảnh, trả danh sách phát hiện của frame kế tiếp; cả hai có thuộc tính `closed: bool` đặt khi gọi `close()`).

Đặc tả cảnh: khung 1280×720, 16 giây, các pha cầu như `RALLIES_T`, người đánh theo thứ tự slot `[1, 3, 2, 4, 1, 3, 2]` và `[3, 1, 4, 2, 3]`. Slot 1, 2 ở y ≈ 10,4 m, slot 3, 4 ở y ≈ 3,0 m, x lần lượt ≈ 1,8 và 4,3 m, mỗi người dao động hình sin. Mỗi slot có `appearance` riêng biệt. Thêm một khán giả đứng cố định ở toạ độ sân `(-3.0, 8.0)` (ngoài biên), có mặt mọi frame. Thứ tự phát hiện trong mỗi frame được xáo trộn theo `seed`. Với `occlude=True`, slot 1 và 2 cùng x trong khoảng 4,0 đến 4,6 giây (hộp chồng nhau) và đổi chỗ trước-sau một lần. Cầu bay parabol giữa hai cú liên tiếp, nối vào cổ tay người đánh như `synthetic.py`.

- [ ] **Step 1:** Viết test: `test_hit_times_same_at_30_and_50_fps` (thời điểm `frame / fps` của `true_shots` lệch ≤ 1 frame giữa hai fps); `test_each_frame_has_four_players_plus_spectator` (mỗi frame đúng 5 phát hiện); `test_slots_near_side_flags` (slot 1, 2 `near_side` đúng, slot 3, 4 sai); `test_write_video4_frame_count` (đọc lại bằng `probe_video` có `n_frames == sc.meta.n_frames`); `test_fake_detectors_close` (sau `close()` thuộc tính `closed` là `True`).
- [ ] **Step 2:** Chạy `pytest tests/analysis/test_synthetic4.py -v`. Mong đợi: FAIL.
- [ ] **Step 3:** Cài đặt theo đặc tả, tham khảo `app/pipeline/synthetic.py` (`_height_scale`, vẽ video).
- [ ] **Step 4:** Chạy lại. Mong đợi: PASS.
- [ ] **Step 5:** Commit: `test(analysis): cảnh giả lập 4 người và detector giả`.

### Task 7: Danh tính 4 slot

**Files:**
- Create: `backend/app/analysis/identity.py`, `backend/tests/analysis/test_identity.py`

**Interfaces:**
- Consumes: `PersonDetection`, `filter_on_court`, `foot_point` (Task 5), `Court`, `AnalysisParams`, `SlotTrack`; ByteTrack của `supervision`; `scipy.optimize.linear_sum_assignment`.
- Produces: `assign_slots(frames_dets: list[list[PersonDetection]], court: Court, fps: float, p: AnalysisParams) -> dict[int, SlotTrack]` với đủ 4 khoá `1..4`. Toạ độ vào/ra ở pixel gốc.

Thuật toán: lọc người ngoài sân bằng `filter_on_court`; chia nửa theo `foot_m.y` so với 6,7; trong từng nửa giữ hai người bằng tracker và đặc trưng ngoại hình (chi phí = khoảng cách trên sân (m) + `appearance_weight_m` × khoảng cách L1 ngoại hình); hai slot mỗi nửa đánh số trái → phải trong ảnh ở frame đầu tiên có đủ hai người. `ambiguous = True` khi hai hộp cùng nửa chồng nhau với IoU ≥ `ambiguous_iou` hoặc khi lựa chọn gán sát nhau. Frame thiếu người: dòng NaN, `conf = 0`.

- [ ] **Step 1:** Viết test trên `Scenario4`: `test_four_slots_clean` (với mỗi slot, `foot_px` cách đáp án ≤ 15 px ở ≥ 95% frame; `near_side` đúng); `test_spectator_never_assigned` (không `foot_px` nào cách khán giả ≤ 15 px); `test_identity_survives_front_back_swap` (`occlude=True`: sau đoạn chồng nhau, slot k vẫn gần slot k của đáp án nhất ở ≥ 95% frame); `test_overlap_frames_flagged_ambiguous` (trong khoảng chồng nhau, slot 1 và 2 `ambiguous` ở ≥ 80% frame, ngoài khoảng ±0,5 giây thì ≤ 5%); `test_fps_independent` (cùng độ chính xác ở 30 và 50 fps); `test_missing_people_no_crash` (xoá mọi phát hiện 30 frame liên tiếp và một nửa sân trong 1 giây: không lỗi, dòng thiếu là NaN, `conf == 0`); `test_fewer_than_four_people_total` (chỉ giữ 2 người cả video: vẫn trả 4 slot, hai slot toàn NaN).
- [ ] **Step 2:** Chạy `pytest tests/analysis/test_identity.py -v`. Mong đợi: FAIL.
- [ ] **Step 3:** Cài đặt `assign_slots` theo thuật toán trên.
- [ ] **Step 4:** Chạy lại. Mong đợi: PASS.
- [ ] **Step 5:** Commit: `feat(analysis): gán danh tính 4 slot theo nửa sân, tracker và ngoại hình`.

### Task 8: Giao diện phát hiện cầu (TrackNetV3 sau giao diện)

**Files:**
- Create: `backend/app/analysis/shuttle_detector.py`, `backend/tests/analysis/test_shuttle_detector.py`, `backend/tests/analysis/test_tracknet_gpu.py`

**Interfaces:**
- Consumes: `iter_frames`, `VideoMeta` (Task 3), `crop_roi`, `roi_to_full` (Task 4), `app.pipeline.shuttle.run_tracknet(video, out_dir, info, log) -> ShuttleTrack`, `app.pipeline.types.VideoInfo`.
- Produces: `class ShuttleDetector(Protocol)`: `detect(video: Path, meta: VideoMeta, court: CourtData, workdir: Path, log: Callable[[str], None]) -> ShuttleData` và `close() -> None`; `class TrackNetV3Detector(runner: Callable = run_tracknet)`: ghi video đã cắt ROI và thu nhỏ vào `workdir/"shuttle_roi.mp4"` (TrackNetV3 yêu cầu `.mp4`), gọi `runner`, quy toạ độ về pixel gốc bằng `roi_to_full`, `visible` là `bool`.

- [ ] **Step 1:** Viết test với `runner` giả (nhận đường dẫn, trả `ShuttleTrack` toạ độ đã biết trong khung ROI): `test_coordinates_mapped_to_full_res` (với `scale = 0.5` và ROI lệch gốc, điểm trả về bằng `xy / scale + roi_origin`); `test_roi_video_written_and_frame_count` (tệp `shuttle_roi.mp4` có đủ `n_frames`, kích thước bằng kích thước ROI sau thu nhỏ); `test_all_invisible_is_valid` (mọi frame không thấy cầu: `ShuttleData` hợp lệ, `visible` toàn `False`, không lỗi). Test `gpu` `test_tracknet_gpu.py`: chạy `TrackNetV3Detector()` với `BW_TRACKNET_BATCH=1` trên clip thứ hai (4K, 4 giây) và khẳng định `visible.mean() > 0.3`.
- [ ] **Step 2:** Chạy `pytest tests/analysis/test_shuttle_detector.py -v`. Mong đợi: FAIL.
- [ ] **Step 3:** Cài đặt theo Interfaces.
- [ ] **Step 4:** Chạy lại (không kể test `gpu`). Mong đợi: PASS. Sau đó `BW_GPU_TESTS=1 BW_TRACKNET_BATCH=1 pytest tests/analysis/test_tracknet_gpu.py -v`. Mong đợi: PASS (mất vài phút).
- [ ] **Step 5:** Commit: `feat(analysis): giao diện phát hiện cầu, bọc TrackNetV3 trên vùng sân`.

### Task 9: Phát hiện cú đánh, pha cầu, tốc độ cầu

**Files:**
- Create: `backend/app/analysis/shots.py`, `backend/tests/analysis/test_shots.py`

**Interfaces:**
- Consumes: `ShuttleData`, `SlotTrack`, `Shot`, `Rally`, `AnalysisParams`, `to_frames`, `VideoMeta`, `Court`; `app.pipeline.events.smooth_track_xy`.
- Produces: `detect_shots(meta: VideoMeta, shuttle: ShuttleData, tracks: dict[int, SlotTrack], court: Court, p: AnalysisParams) -> tuple[list[Shot], list[Rally]]`. Mỗi `Shot` có `id` từ 1, `type="auto"`, `source="model"`, `deleted=False`, `rally` từ 1, `speed_kmh` ước lượng giữa hai cú liên tiếp thuộc hai nửa sân khác nhau trong cùng pha cầu (khoảng cách mặt sân của hai người đánh chia thời gian; ngoài `[min_speed_kmh, max_speed_kmh]` thì `None`).

Thuật toán: mang logic của `events.detect_hits` sang đây với mọi ngưỡng đổi sang giây (`k = to_frames(vel_window_s, fps)`, ngưỡng đổi vận tốc `change_thr_per_s / fps`), và hàm gán người đánh duyệt cả 4 slot (cổ tay hoặc tâm nửa trên của bbox gần cầu nhất trong ±2 frame, tỉ lệ so với chiều cao người ≤ `reach_ratio`). Gộp hai cú liên tiếp cùng người trong `merge_same_player_s`; tách pha cầu khi khoảng lặng > `rally_gap_s`.

- [ ] **Step 1:** Viết test trên `Scenario4`: `test_shots_match_truth_at_30_and_50_fps` (cùng số cú với đáp án, đúng slot, lệch ≤ 0,1 giây, ở cả hai fps); `test_rallies_group_7_and_5` (`[len(r.shot_ids) for r in rallies] == [7, 5]`, thứ tự cú trong mỗi pha tăng dần từ 1); `test_speed_only_between_opposite_halves_and_last_shot_none`; `test_robust_to_noise_and_dropouts` (nhiễu 2 đến 3 px, mất cầu 10 đến 20%: nhận đúng ≥ tổng - 2 cú, thừa ≤ 2); `test_no_visible_shuttle_returns_empty` (Review Focus 1: trả `([], [])`); `test_edges_never_crash` (Review Focus 5: clip ngắn hơn cửa sổ tính vận tốc trả `([], [])`; cú đánh đặt ở 0,1 giây đầu và 0,1 giây cuối không gây lỗi và mọi `frame` nằm trong `[0, n_frames)`).
- [ ] **Step 2:** Chạy `pytest tests/analysis/test_shots.py -v`. Mong đợi: FAIL.
- [ ] **Step 3:** Cài đặt `detect_shots` theo thuật toán trên.
- [ ] **Step 4:** Chạy lại. Mong đợi: PASS.
- [ ] **Step 5:** Commit: `feat(analysis): phát hiện cú đánh 4 người, theo giây`.

### Task 10: Phân loại 6 loại cú đánh bằng luật

**Files:**
- Create: `backend/app/analysis/shot_types.py`, `backend/tests/analysis/test_shot_types.py`
- Modify: `backend/app/analysis/params.py` (thêm ngưỡng loại cú)

**Interfaces:**
- Consumes: `Shot`, `ShuttleData`, `SlotTrack`, `Court`, `VideoMeta`, `AnalysisParams`.
- Produces: `ShotFeatures(first_in_rally: bool, hitter_dist_from_net_m: float, flight_time_s: float | None, ground_dist_m: float | None, mean_speed_ms: float | None, apex_rise_ratio: float | None, initial_descent: bool | None)`; `compute_features(shot: Shot, next_shot: Shot | None, shuttle: ShuttleData, tracks: dict[int, SlotTrack], court: Court, meta: VideoMeta) -> ShotFeatures` (`apex_rise_ratio` là độ nhô của quỹ đạo cầu trong ảnh so với đoạn nối hai điểm, chia độ dài đoạn nối; `initial_descent` là cầu đi xuống trong ảnh ngay sau cú đánh); `classify_shot(f: ShotFeatures, p: AnalysisParams) -> tuple[ShotType, float]` (trả loại và độ tin cậy; dưới `type_min_conf` thì `("auto", conf)`); `apply_types(shots, ...) -> list[Shot]` ghi `type` cho mọi shot không `deleted`.
- Params thêm (giá trị khởi đầu, sẽ chỉnh ở Task 16): `net_max_dist_m=2.0`, `short_ground_dist_m=4.0`, `low_apex=0.08`, `high_apex=0.25`, `smash_min_speed_ms=9.0`, `drive_min_speed_ms=7.0`, `lift_min_flight_s=0.9`.

Luật: `serve` khi `first_in_rally`; `smash` khi `mean_speed_ms ≥ smash_min_speed_ms`, `initial_descent` và `hitter_dist_from_net_m > net_max_dist_m`; `net` khi `hitter_dist_from_net_m ≤ net_max_dist_m`, `ground_dist_m ≤ short_ground_dist_m` và `apex_rise_ratio ≤ low_apex`; `drop` khi cùng điều kiện khoảng cách nhưng `apex_rise_ratio > low_apex`; `lift` khi `flight_time_s ≥ lift_min_flight_s` và `apex_rise_ratio ≥ high_apex`; `drive` khi `mean_speed_ms ≥ drive_min_speed_ms`, `apex_rise_ratio ≤ low_apex` và không `initial_descent`. Mỗi luật cho độ tin cậy theo mức vượt ngưỡng, còn lại là `auto`.

- [ ] **Step 1:** Viết test với `ShotFeatures` dựng tay: một ca cho mỗi loại (`serve`, `smash`, `lift`, `drop`, `net`, `drive`) kỳ vọng đúng loại và `conf ≥ type_min_conf`; `test_serve_only_when_first_in_rally`; `test_ambiguous_features_give_auto` (đặc trưng nằm giữa các ngưỡng cho `"auto"`); `test_missing_features_give_auto` (mọi trường tuỳ chọn là `None`, không phải cú đầu pha cầu, kết quả `auto`); `test_compute_features_last_shot_has_no_flight` (cú cuối pha: `flight_time_s is None`).
- [ ] **Step 2:** Chạy `pytest tests/analysis/test_shot_types.py -v`. Mong đợi: FAIL.
- [ ] **Step 3:** Cài đặt theo Interfaces và bảng luật.
- [ ] **Step 4:** Chạy lại. Mong đợi: PASS.
- [ ] **Step 5:** Commit: `feat(analysis): phân loại 6 loại cú đánh bằng luật`.

### Task 11: Thống kê (hàm thuần)

**Files:**
- Create: `backend/app/analysis/stats.py`, `backend/tests/analysis/test_stats.py`

**Interfaces:**
- Consumes: `SlotTrack`, `Shot`, `Rally`, `VideoMeta`, `Court`, `AnalysisParams`; `app.pipeline.events.smooth_track_xy`, `player_distance_m`.
- Produces: `compute_stats(tracks: dict[int, SlotTrack], shots: list[Shot], rallies: list[Rally], meta: VideoMeta, names: dict[int, str], weight_kg: dict[int, float] | float, p: AnalysisParams) -> dict` gồm `stats["players"]["1".."4"]` (khoá là chuỗi số slot) với các trường `name`, `shots`, `shots_by_type`, `distance_m`, `avg_move_speed_ms`, `calories_kcal`, `max_shot_speed_kmh`, `avg_shot_speed_kmh`, `heatmap` (12×27 trên sân); cùng `rallies`, `total_shots`, `note` (ghi rõ đây là ước lượng). Calo = MET (bảng theo ngưỡng tốc độ di chuyển, giá trị lấy từ Compendium of Physical Activities và ghi nguồn trong chú thích mã) × cân nặng × giờ.

- [ ] **Step 1:** Viết test: `test_deleted_shots_excluded` (hai shot `deleted=True` không tính vào `shots`, `shots_by_type` và `total_shots`); `test_distance_and_calories_scale` (slot chạy dài hơn có `distance_m` lớn hơn; cân nặng 80 kg cho calo lớn hơn 60 kg, các điều kiện khác như nhau); `test_all_nan_track_gives_finite_zeros` (Review Focus 1 và 2: slot toàn NaN cho 0 ở mọi số liệu, heatmap toàn 0, không có `NaN` trong kết quả, kể cả khi không có cú nào); `test_unicode_names_survive_json` (`json.dumps(..., ensure_ascii=False)` rồi đọc lại giữ "Anh Tú"); `test_same_inputs_same_output` (hai lần gọi trả cùng kết quả).
- [ ] **Step 2:** Chạy `pytest tests/analysis/test_stats.py -v`. Mong đợi: FAIL.
- [ ] **Step 3:** Cài đặt theo Interfaces.
- [ ] **Step 4:** Chạy lại. Mong đợi: PASS.
- [ ] **Step 5:** Commit: `feat(analysis): thống kê quãng đường, calo, heatmap từ tracks và shots`.

### Task 12: Điều phối giai đoạn, lưu kết quả, chạy lại và tiếp tục

**Files:**
- Create: `backend/app/analysis/runner.py`, `backend/tests/analysis/test_runner.py`

**Interfaces:**
- Consumes: tất cả module ở Task 2 đến 11.
- Produces: `STAGES = ("court", "shuttle", "persons", "identity", "shots", "stats")`; `AnalysisRequest(video: Path, corners_px: list[list[float]], rotation_deg: float = 0.0, names: dict[int, str]` (mặc định rỗng, dùng `field(default_factory=dict)`)`, weight_kg: float = 65.0)`; `run_analysis(job_dir: Path, req: AnalysisRequest, shuttle_detector: ShuttleDetector, person_detector: PersonPoseDetector, report: Callable[[float, str], None], log: Callable[[str], None], start_stage: str | None = None, params: AnalysisParams | None = None) -> None`. Tệp ghi vào `job_dir/analysis/`: `court.json`, `shuttle.json`, `persons.npz`, `tracks.json`, `shots.json` (đã gồm `type`), `rallies.json`, `stats.json`, cùng thư mục `done/` chứa dấu `<stage>`. Một giai đoạn được bỏ qua nếu có dấu hoàn tất và tệp kết quả của nó; chạy với `start_stage = X` xoá dấu của `X` và các giai đoạn sau. Dấu hoàn tất chỉ ghi sau khi mọi tệp của giai đoạn đã ghi xong và nguyên tử. Sau giai đoạn `shuttle` và `persons`, gọi `close()` của detector tương ứng. `report` nhận tiến độ không giảm từ 0 đến 1.

- [ ] **Step 1:** Viết test với detector giả của Task 6 (đếm số lần `detect` được gọi qua bọc): `test_full_run_writes_all_artifacts` (đủ các tệp, `stats.json` có 4 slot, `shots.json` có 12 cú, tên "Anh Tú" đọc lại đúng); `test_second_run_skips_completed_stages` (không gọi detector nào lần hai); `test_start_stage_shots_recomputes_only_shots_and_stats` (detector không được gọi, `shots.json` và `stats.json` được ghi lại); `test_partial_artifact_is_not_done` (Review Focus 3: tạo sẵn `tracks.json` dở dang không có dấu hoàn tất; lần chạy sau tính lại giai đoạn `identity` và kết quả hợp lệ); `test_detectors_closed_between_stages` (`closed` là `True` sau mỗi giai đoạn tương ứng, và giai đoạn `persons` không bắt đầu trước khi `shuttle` đóng); `test_progress_monotonic_and_ends_at_one`; `test_portrait_video_with_rotation` (Review Focus 4: video 720×1280 và video 1280×720 xoay 90° chạy hết các giai đoạn, toạ độ trong `tracks.json` nằm trong khung đã xoay).
- [ ] **Step 2:** Chạy `pytest tests/analysis/test_runner.py -v`. Mong đợi: FAIL.
- [ ] **Step 3:** Cài đặt `run_analysis`. Giai đoạn `persons` đọc khung bằng `iter_frames`, cắt ROI bằng `crop_roi`, gọi `detect`, rồi `to_full` về pixel gốc trước khi lưu bằng `save_persons`.
- [ ] **Step 4:** Chạy lại. Mong đợi: PASS.
- [ ] **Step 5:** Commit: `feat(analysis): điều phối giai đoạn, lưu kết quả và chạy lại`.

### Task 13: Dòng lệnh và README

**Files:**
- Create: `backend/app/analysis/cli.py`, `backend/tests/analysis/test_cli.py`
- Modify: `README.md` (thêm mục "Pipeline đánh đôi")

**Interfaces:**
- Consumes: `run_analysis`, `AnalysisRequest`, `TrackNetV3Detector`, `RtmlibDetector`.
- Produces: `parse_corners(text: str) -> list[list[float]]` (định dạng `"x1,y1;x2,y2;x3,y3;x4,y4"`, `ValueError` nếu không đủ 4 điểm hoặc không phải số); `main(argv: list[str] | None = None) -> int` cho lệnh `python -m app.analysis.cli VIDEO --corners "..." [--rotation 0] [--names "A,B,C,D"] [--out DIR] [--from-stage STAGE]`.

- [ ] **Step 1:** Viết test: `test_parse_corners_ok`; `test_parse_corners_rejects_three_points`; `test_parse_corners_rejects_non_numbers`; `test_main_with_fake_detectors` (qua tham số kiểm thử `--fake` dùng detector giả của Task 6 trên video `write_video4`, thoát mã 0 và tạo `analysis/stats.json`).
- [ ] **Step 2:** Chạy `pytest tests/analysis/test_cli.py -v`. Mong đợi: FAIL.
- [ ] **Step 3:** Cài đặt theo Interfaces; mặc định thư mục ra là `<thư mục video>/analysis_out`. Thêm vào README cách cài `requirements-analysis.txt`, lệnh CLI, và ghi chú `BW_ORT_DEVICE`, `BW_TRACKNET_BATCH=1` cho GPU 2 GB.
- [ ] **Step 4:** Chạy lại. Mong đợi: PASS.
- [ ] **Step 5:** Commit: `feat(analysis): dòng lệnh và tài liệu sử dụng`.

### Task 14: Tích hợp API (chế độ doubles, kể cả mock)

**Files:**
- Modify: `backend/app/main.py` (`StartBody`, endpoint mới), `backend/app/jobs.py` (`_run` rẽ nhánh)
- Create: `backend/app/analysis/factory.py`, `backend/tests/test_api_doubles.py`

**Interfaces:**
- Consumes: `run_analysis`, `AnalysisRequest` (Task 12), detector giả (Task 6), `TrackNetV3Detector`, `RtmlibDetector`.
- Produces: `make_detectors(mock: bool, video: Path) -> tuple[ShuttleDetector, PersonPoseDetector]` trong `factory.py` (mock dựng từ `build_scenario4()` và báo lỗi nếu số frame video khác cảnh giả lập); `StartBody` thêm `mode: Literal["single", "doubles"] = "single"`, `slot_names: list[str] | None = None`, `rotation_deg: float = 0.0`, `weight_kg: float = 65.0`, và `name_p1`, `name_p2` trở thành tuỳ chọn (mặc định `"P1"`, `"P2"`). Với `mode == "doubles"`: bắt buộc `slot_names` có đúng 4 tên dài 1 đến 30 ký tự (sai thì HTTP 422), `jobs._run` gọi `run_analysis` thay cho `run_pipeline`, meta lưu `mode`, `slot_names`, và `names = {"P1": slot_names[0], "P2": slot_names[2]}` (chỉ để danh sách job cũ hiển thị). Endpoint mới `GET /api/jobs/{job_id}/analysis` trả `{court, shots, rallies, stats}` (HTTP 409 nếu chưa xong) và `GET /api/jobs/{job_id}/analysis/tracks` trả `tracks.json`. Luồng `single` không đổi.

- [ ] **Step 1:** Viết `tests/test_api_doubles.py` theo mẫu `tests/test_api.py` (cùng fixture `client`, `BW_MOCK=1`): `test_doubles_full_flow` (tải video từ `write_video4`, start với `mode="doubles"` và `slot_names=["Anh Tú","Bình","Cường","Dũng"]`, chờ `done`; `/analysis` có 12 shot, `stats["players"]` có đủ 4 khoá `"1".."4"`, `stats["players"]["1"]["name"] == "Anh Tú"`, `/video` trả 409); `test_doubles_requires_four_names` (3 tên cho 422). Chạy cả `tests/test_api.py` và `tests/test_events.py` hiện có để chắc luồng đơn không đổi.
- [ ] **Step 2:** Chạy `pytest tests/test_api_doubles.py -v`. Mong đợi: FAIL.
- [ ] **Step 3:** Cài đặt theo Interfaces.
- [ ] **Step 4:** Chạy `pytest -v` (toàn bộ, không `gpu`). Mong đợi: PASS, gồm cả các test cũ.
- [ ] **Step 5:** Commit: `feat(api): chế độ đánh đôi qua pipeline mới, có mock`.

### Task 15: Công cụ đánh giá độ chính xác

**Files:**
- Create: `backend/app/analysis/evaluate.py`, `backend/tests/analysis/test_evaluate.py`

**Interfaces:**
- Consumes: `Shot`, `SlotTrack`.
- Produces: định dạng nhãn `*.labels.json`: `{"clip": str, "shots": [{"t": float, "player": int, "type": str | null}], "anchors": [{"t": float, "slot": int, "foot_px": [x, y]}]}`; `load_labels(path: Path) -> Labels`; `score(shots: list[Shot], tracks: dict[int, SlotTrack], labels: Labels, fps: float, tol_s: float = 0.15) -> dict` gồm `recall`, `precision`, `hitter_accuracy`, `type_accuracy` (`None` nếu không có nhãn loại), `identity_errors` (số mốc `anchors` mà `foot_px` của slot lệch quá 0,1 lần chiều cao hộp), `n_anchors`; `main(argv) -> int` cho `python -m app.analysis.evaluate <thư mục analysis> <labels.json>`, in bảng và in so sánh với chỉ tiêu của spec mục 8.

- [ ] **Step 1:** Viết test với dữ liệu dựng tay: `test_recall_precision` (3 nhãn, 4 phát hiện trong đó 2 trúng: recall 2/3, precision 2/4); `test_hitter_accuracy_counts_only_matched`; `test_identity_errors_counts_bad_anchor` (một mốc lệch thì `identity_errors == 1`); `test_no_type_labels_gives_none`; `test_deleted_shots_ignored`.
- [ ] **Step 2:** Chạy `pytest tests/analysis/test_evaluate.py -v`. Mong đợi: FAIL.
- [ ] **Step 3:** Cài đặt theo Interfaces.
- [ ] **Step 4:** Chạy lại. Mong đợi: PASS.
- [ ] **Step 5:** Commit: `feat(analysis): công cụ chấm điểm so với nhãn tay`.

### Task 16: Kiểm tra giấy phép, chạy clip thật trên P620, chỉnh ngưỡng

**Files:**
- Create: `docs/superpowers/notes/licenses.md`, `docs/superpowers/notes/baseline.md`, `docs/eval/clip1.labels.json`, `docs/eval/clip2.labels.json`
- Modify: `backend/app/analysis/params.py` (chỉ chỉnh giá trị mặc định dựa trên số đo)

**Interfaces:**
- Consumes: CLI (Task 13), `evaluate` (Task 15).

- [ ] **Step 1 (nghiên cứu):** Với mỗi thành phần: trọng số RTMPose, trọng số detector người (YOLOX hoặc RTMDet) dùng bởi `rtmlib`, checkpoint TrackNetV3 **và bộ dữ liệu huấn luyện của nó**, `rtmlib`, `onnxruntime-gpu`, `supervision`: tìm điều khoản ở nguồn gốc (kho mã, trang model, bài báo) và ghi vào `licenses.md` các cột: thành phần, giấy phép, nguồn (đường dẫn), kết luận `được dùng thương mại` / `chưa xác định` / `bị cấm`. Không đoán: không có nguồn thì ghi `chưa xác định`. Báo cáo kết quả cho chủ dự án, nhất là khi checkpoint TrackNetV3 không phải `được dùng thương mại`.
- [ ] **Step 2 (chạy thật):** Chạy CLI trên hai clip trong thư mục gốc với `BW_TRACKNET_BATCH=1` và `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`. Tự ước lượng 4 góc sân từ một khung hình, hoặc hỏi chủ dự án nếu không chắc. Ghi thời gian từng giai đoạn, VRAM đỉnh, số cú đánh, số slot có `ambiguous`, vào `baseline.md`.
- [ ] **Step 3 (nhãn):** Tạo nhãn tay cho hai clip theo định dạng Task 15 (xuất ảnh cách nhau 0,1 giây quanh các điểm nghi là cú đánh bằng `ffmpeg` để xem), nhờ chủ dự án xác nhận. Lưu vào `docs/eval/`.
- [ ] **Step 4:** Chạy `python -m app.analysis.evaluate` cho từng clip, ghi số đo vào `baseline.md`, so với chỉ tiêu spec mục 8 (độ nhạy và độ chính xác ≥ 80%, đúng người đánh ≥ 85%, ≤ 1 lần đổi danh tính mỗi phút).
- [ ] **Step 5:** Nếu chưa đạt, chỉ chỉnh các giá trị mặc định trong `params.py` mà số đo chứng minh được; chạy lại `pytest -v` (không `gpu`) cho PASS và chạy lại đánh giá. Ghi trung thực kết quả cuối kể cả khi chưa đạt. Chốt danh sách clip còn thiếu (dọc, chính giữa sau biên cuối).
- [ ] **Step 6:** Commit: `docs(analysis): giấy phép, đường cơ sở trên clip thật, chỉnh ngưỡng`.

---

## Tự rà soát với spec

- **Phạm vi:** mục 7.1 (6 giai đoạn) ở Task 3, 4, 5, 7, 8, 9, 10, 11, 12. Mục 7.2 ở Task 7. Mục 7.3 ở Task 2. Mục 7.4 ở Task 10. Mục 7.5 ở Task 12. Mục 7.6 ở Task 2 và 9. Mục 8 (kiểm thử và chỉ tiêu) ở Task 6, 15, 16. Mục 9 (CLI và API) ở Task 13, 14. Mục 10 (rủi ro): onnxruntime Pascal ở Task 1, giấy phép ở Task 16, thiếu clip ở Task 16.
- **Khác biệt có chủ ý:** `persons.npz` là tệp trung gian ngoài mô hình dữ liệu của spec (để chạy lại các giai đoạn sau mà không phải chạy lại model). `PersonDetection.appearance` và `ShotFeatures` là chi tiết cài đặt do kế hoạch quyết định.
- **Độ dài:** kế hoạch giữ ở mức chữ ký, tên test và giá trị cụ thể; thân hàm do người cài đặt viết.
