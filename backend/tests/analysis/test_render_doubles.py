import numpy as np
import pytest

from app.analysis.identity import assign_slots
from app.analysis.params import AnalysisParams
from app.analysis.render_doubles import cumulative_distance
from app.analysis.stats import compute_stats
from app.analysis.synthetic4 import build_scenario4


def test_cumulative_distance_ends_at_stats_distance():
    """Bảng số liệu trên video cộng dồn quãng đường; số cuối phải khớp thẻ thống kê trên trang."""
    sc = build_scenario4()
    p = AnalysisParams()
    tracks = assign_slots(sc.detections, sc.court, sc.meta.fps, p)
    stats = compute_stats(tracks, [], [], sc.meta, {}, 65.0, p)
    assert any(stats["players"][str(s)]["distance_m"] > 1 for s in tracks)  # có di chuyển thật
    for slot, t in tracks.items():
        cum = cumulative_distance(t, sc.meta.fps, p)
        assert len(cum) == len(t.foot_m)
        assert np.all(np.diff(cum) >= 0)
        assert round(float(cum[-1]), 1) == pytest.approx(stats["players"][str(slot)]["distance_m"], abs=0.11)
