# Giấy phép các thành phần của pipeline đánh đôi

Kiểm tra ngày 2026-12-15. Quy tắc: chỉ ghi điều nguồn nói; không có nguồn thì `chưa xác định`.
Đây là ghi chép kỹ thuật, **không phải tư vấn pháp lý**. Trước khi cung cấp dịch vụ cho người ngoài, nên có người am hiểu luật đọc lại cột "kết luận".

| Thành phần | Giấy phép | Nguồn | Kết luận |
|---|---|---|---|
| `rtmlib` 0.0.16 (mã) | Apache-2.0 | `LICENSE` trong gói đã cài (`dist-info/licenses/LICENSE`), metadata PyPI | được dùng thương mại |
| `onnxruntime-gpu` 1.26.0 (mã) | MIT | metadata gói đã cài (`License :: OSI Approved :: MIT License`) | được dùng thương mại |
| `supervision` 0.33.4 (mã; hiện chưa import trong `app/analysis`) | MIT, © Roboflow | `dist-info/licenses/LICENSE.md` | được dùng thương mại |
| TrackNetV3 (mã) | MIT | `backend/vendor/TrackNetV3/LICENSE`; README mục License | được dùng thương mại |
| TrackNetV3 checkpoint (`TrackNet_best.pt`, `InpaintNet_best.pt`) | README nói cả mã lẫn checkpoint theo MIT, dùng được cả thương mại | <https://github.com/qaz812345/TrackNetV3> (README, mục License) | **chưa xác định** (xem bên dưới) |
| Bộ dữ liệu huấn luyện TrackNetV3: Shuttlecock Trajectory Dataset | **không có giấy phép/điều khoản nào được nêu** | <https://hackmd.io/Nf8Rh1NrSrqNUzmO0sQKZw>, <https://hackmd.io/@TUIK/rJkRW54cU> | chưa xác định |
| MMPose / RTMPose (mã) | Apache-2.0 | <https://github.com/open-mmlab/mmpose/blob/main/LICENSE> | được dùng thương mại |
| Trọng số RTMPose-m body7 (`rtmpose-m_simcc-body7_pt-body7_420e-256x192`) | README không nêu giấy phép cho trọng số; LICENSE chỉ nói về phần mềm | <https://github.com/open-mmlab/mmpose/blob/main/projects/rtmpose/README.md> | chưa xác định |
| Trọng số YOLOX-m humanart (`yolox_m_8xb8-300e_humanart`) | không nêu giấy phép cho trọng số; mã YOLOX là Apache-2.0 | README RTMPose như trên; <https://github.com/Megvii-BaseDetection/YOLOX> | chưa xác định |
| Dữ liệu huấn luyện body7 (7 bộ) | xem bảng dưới | README RTMPose | chưa xác định |
| Human-Art (dữ liệu huấn luyện của detector YOLOX-m humanart) | repo gắn nhãn Apache-2.0 nhưng README nói dữ liệu tải qua biểu mẫu "chỉ cho mục đích phi thương mại" | <https://github.com/IDEA-Research/HumanArt> | **chưa xác định, có điều khoản phi thương mại** |
| Ultralytics YOLO (pipeline đơn cũ, KHÔNG dùng trong `app/analysis`) | AGPL-3.0 | đã biết từ trước, có test chặn import (`test_license_guard.py`) | bị cấm trong pipeline đôi |

## Bộ dữ liệu của "body7" (nguồn: README RTMPose liệt kê 7 bộ)

| Bộ | Điều khoản đọc được | Nguồn |
|---|---|---|
| AI Challenger | không tìm thấy (trang arXiv chỉ có giấy phép của bài báo; `challenger.ai` không tải được) | <https://arxiv.org/abs/1711.06475> |
| COCO | chưa đọc được (trang điều khoản không hiển thị qua công cụ tải) | <https://cocodataset.org/#termsofuse> |
| CrowdPose | không nêu giấy phép | <https://github.com/Jeff-sjtu/CrowdPose> |
| MPII Human Pose | annotation và mã theo Simplified BSD cho mục đích nghiên cứu; **không cho dùng thương mại** vì tác giả không giữ bản quyền ảnh | trang tải MPII tại `mpi-inf.mpg.de` (chuyển hướng từ `human-pose.mpi-inf.mpg.de`) |
| sub-JHMDB | không tải được trang, chưa kiểm | <http://jhmdb.is.tue.mpg.de/> |
| Halpe | không nêu giấy phép (ảnh train từ HICO-DET, val từ COCO) | <https://github.com/Fang-Haoshu/Halpe-FullBody> |
| PoseTrack18 | không tải được trang, chưa kiểm | <https://posetrack.net/> |

## Kết luận cho chủ dự án

1. **Mã** của mọi thư viện pipeline đôi dùng (`rtmlib`, `onnxruntime-gpu`, `supervision`, MMPose, TrackNetV3) đều là giấy phép cho phép dùng thương mại (Apache-2.0 hoặc MIT). Ultralytics (AGPL) đã được loại khỏi pipeline đôi.
2. **Trọng số mô hình thì chưa xác định.** Ba bộ trọng số đang chạy (RTMPose-m body7, YOLOX-m humanart, TrackNetV3) không có giấy phép riêng cho trọng số được ghi rõ ở nguồn gốc, trừ TrackNetV3 có README tuyên bố MIT cho cả checkpoint.
3. **Dữ liệu huấn luyện có rủi ro thật:** MPII (một trong 7 bộ của RTMPose body7) và Human-Art (huấn luyện detector người) ghi rõ điều khoản phi thương mại/nghiên cứu. Chưa có kết luận pháp lý nào nói trọng số huấn luyện trên dữ liệu như vậy bị cấm dùng thương mại, nhưng cũng không có nguồn nào bảo đảm điều ngược lại.
4. **TrackNetV3:** README tuyên bố MIT cho checkpoint nhưng bộ dữ liệu huấn luyện (video phát sóng 26 trận, 23 chuyên nghiệp 2018 đến 2021) không nêu nguồn phát sóng hay điều khoản; bản quyền hình ảnh phát sóng không rõ.
5. Hướng giảm rủi ro nếu cần phát hành thương mại: (a) hỏi tác giả RTMPose/TrackNetV3 bằng văn bản về việc dùng trọng số thương mại; (b) tự huấn luyện lại detector người và pose trên dữ liệu có giấy phép rõ ràng; (c) tự gán nhãn và huấn luyện lại TrackNet trên video quay riêng. Giao diện `ShuttleDetector`/`PersonPoseDetector` cho phép thay mà không đổi phần còn lại.
