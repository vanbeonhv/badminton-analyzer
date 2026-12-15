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
    rally_gap_s: float = 2.5  # khoảng lặng giữa hai cú > mức này = pha cầu mới
    min_speed_kmh: float = 5.0
    max_speed_kmh: float = 400.0
    # --- người chơi ---
    max_player_speed_ms: float = 24.0  # người không thể di chuyển nhanh hơn (lọc nhiễu)
    court_margin_m: float = 1.0  # người có chân ngoài sân quá mức này bị loại
    # --- danh tính ---
    appearance_weight_m: float = 3.0  # mét quy đổi cho 1 đơn vị khoảng cách L1 ngoại hình
    ambiguous_iou: float = 0.30  # hai hộp cùng nửa sân chồng nhau từ mức này = nghi ngờ đổi danh tính
    # --- loại cú ---
    type_min_conf: float = 0.5
    # --- thống kê ---
    default_weight_kg: float = 65.0
