"""Tham số của pipeline đôi. Mọi ngưỡng theo GIÂY để chạy đúng ở cả 30 và 50 fps."""
from __future__ import annotations

from dataclasses import dataclass


def to_frames(seconds: float, fps: float, minimum: int = 1) -> int:
    return max(minimum, int(round(seconds * fps)))


@dataclass(frozen=True)
class AnalysisParams:
    # --- phát hiện cú đánh ---
    max_gap_s: float = 0.17  # nội suy chỗ mất cầu ngắn hơn mức này
    vel_window_s: float = 0.10  # cửa sổ lấy vận tốc vào/ra
    change_thr_per_s: float = 0.105  # độ đổi vận tốc tối thiểu (tỉ lệ đường chéo ảnh, tính trên giây)
    min_rel_change: float = 0.5  # |Δv| / tốc độ: vợt chạm đổi hướng/tốc độ rõ, đường cong phối cảnh thì không
    min_gap_s: float = 0.35  # hai cú gần nhau hơn mức này bị gộp
    merge_same_player_s: float = 0.6  # hai cú liên tiếp cùng người trong mức này bị gộp
    reach_ratio: float = 0.75  # cổ tay cách cầu < reach_ratio * chiều cao người
    alternation_penalty: float = 0.2  # phạt (đơn vị tỉ lệ với tới) khi hai cú liền nhau trong pha cầu cùng một bên
    rally_gap_s: float = 2.5  # khoảng lặng giữa hai cú > mức này = pha cầu mới
    min_speed_kmh: float = 5.0
    max_speed_kmh: float = 400.0
    # --- người chơi ---
    max_player_speed_ms: float = 24.0  # người không thể di chuyển nhanh hơn (lọc nhiễu)
    court_margin_m: float = 1.0  # người có chân ra ngoài hai bên sân quá mức này bị loại
    court_back_margin_m: float = 2.0  # sau biên cuối: người chơi hay lùi 1-2 m, bật nhảy ở cuối sân xa còn lùi thêm
    # --- danh tính ---
    appearance_weight_m: float = 3.0  # mét quy đổi cho 1 đơn vị khoảng cách L1 ngoại hình
    ambiguous_iou: float = 0.30  # hai hộp cùng nửa sân chồng nhau từ mức này = nghi ngờ đổi danh tính
    # --- loại cú ---
    type_min_conf: float = 0.5
    # --- thống kê ---
    default_weight_kg: float = 65.0
    # Phân loại cú đánh (giá trị khởi đầu, chỉnh ở Task 16 trên clip thật)
    net_max_dist_m: float = 2.0  # người đánh cách lưới tối đa chừng này thì là cú lưới
    short_ground_dist_m: float = 4.0  # quãng sàn ngắn của cú lưới/bỏ nhỏ
    low_apex: float = 0.08  # độ nhô quỹ đạo/độ dài dây cung: dưới mức này là cầu đi phẳng
    high_apex: float = 0.25  # trên mức này là cầu bổng
    smash_min_speed_ms: float = 9.0
    drive_min_speed_ms: float = 7.0
    lift_min_flight_s: float = 0.9
