"""Kiểm tra đường dẫn nhanh (không qua PIL/float64) của TrackNetV3 dataset.py khớp đúng kết quả gốc."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

TRACKNET_DIR = Path(__file__).resolve().parents[1] / "vendor" / "TrackNetV3"


def _import_dataset():
    if str(TRACKNET_DIR) not in sys.path:
        sys.path.insert(0, str(TRACKNET_DIR))
    import dataset  # type: ignore[import-not-found]
    return dataset


@pytest.mark.parametrize("bg_mode", ["", "concat", "subtract", "subtract_concat"])
def test_pre_resized_fastpath_matches_reference(bg_mode):
    ds_mod = _import_dataset()
    rng = np.random.default_rng(42)
    h, w, seq_len = 16, 24, 4
    frames = rng.integers(0, 256, size=(10, h, w, 3), dtype=np.uint8)
    median = np.median(frames, axis=0)

    # Đường dẫn nhanh (float32)
    ds_fast = ds_mod.Shuttlecock_Trajectory_Dataset(
        seq_len=seq_len, sliding_step=1, data_mode="heatmap", bg_mode=bg_mode,
        frame_arr=frames, HEIGHT=h, WIDTH=w, median=median, return_uint8=False,
    )
    # Đường dẫn nhanh (uint8)
    ds_u8 = ds_mod.Shuttlecock_Trajectory_Dataset(
        seq_len=seq_len, sliding_step=1, data_mode="heatmap", bg_mode=bg_mode,
        frame_arr=frames, HEIGHT=h, WIDTH=w, median=median, return_uint8=True,
    )
    # Đường dẫn gốc (tắt _pre_resized để so sánh từng pixel với PIL/float64)
    ds_ref = ds_mod.Shuttlecock_Trajectory_Dataset(
        seq_len=seq_len, sliding_step=1, data_mode="heatmap", bg_mode=bg_mode,
        frame_arr=frames, HEIGHT=h, WIDTH=w, median=median, return_uint8=False,
    )
    ds_ref._pre_resized = False

    assert len(ds_fast) == len(ds_ref) == len(ds_u8) == 7
    for idx in (0, 3, 6):
        i_fast, x_fast = ds_fast[idx]
        i_u8, x_u8 = ds_u8[idx]
        i_ref, x_ref = ds_ref[idx]
        np.testing.assert_array_equal(i_fast, i_ref)
        np.testing.assert_array_equal(i_u8, i_ref)
        assert x_fast.dtype == np.float32
        assert x_u8.dtype == np.uint8
        np.testing.assert_allclose(x_fast, x_ref, atol=1e-6)
        np.testing.assert_allclose(x_u8.astype(np.float32) / 255.0, x_ref, atol=1e-6)
