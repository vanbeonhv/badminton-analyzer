import sys

import pytest

from app.pipeline.shuttle import _run_streaming

# Dùng tqdm thật như predict.py: thanh tiến độ ghi ra stderr, không xuống dòng ở cuối,
# nên dòng BWPROGRESS (stdout) bị dính ngay sau nó trên cùng một dòng của pipe.
SCRIPT = (
    "import sys, time\n"
    "from tqdm import tqdm\n"
    "for i, _ in enumerate(tqdm(range(4), mininterval=0)):\n"
    "    print(f'{PREFIX}BWPROGRESS tracknet {i + 1} 4', flush=True)\n"
    "    time.sleep(0.02)\n"
    "print(f'{PREFIX}BWPROGRESS inpaint 2 2', flush=True)\n"
    "sys.stderr.write('Traceback: boom\\n'); sys.stderr.flush()\n"
    "sys.exit(3)\n"
)


@pytest.mark.parametrize("prefix", ["", "\\n"], ids=["dinh-sau-tqdm", "co-xuong-dong"])
def test_run_streaming_parses_progress_next_to_tqdm(prefix):
    seen, logs = [], []
    script = SCRIPT.replace("{PREFIX}", prefix)
    code, out = _run_streaming([sys.executable, "-c", script], None, None, seen.append, logs.append)
    assert code == 3
    assert seen == pytest.approx([0.9 * 0.25, 0.9 * 0.5, 0.9 * 0.75, 0.9, 1.0])
    assert "BWPROGRESS" not in out
    assert "Traceback: boom" in out
    assert logs[-1] == "TrackNetV3 [inpaint] 2/2 (100%)"


def _stream(lines):
    script = "".join(f"print({line!r}, flush=True)\n" for line in lines)
    logs = []
    code, _ = _run_streaming([sys.executable, "-c", script], None, None, None, logs.append)
    assert code == 0
    return logs


def test_logs_tracknet_gpu_device_batch_and_peak_vram():
    logs = _stream([
        'BWINFO {"event": "start", "device": "cuda", "gpu": "NVIDIA GeForce GTX 1650", "vram_total_gb": 4.0, "batch": 4}',
        'BWINFO {"event": "end", "device": "cuda", "vram_peak_gb": 1.9, "vram_total_gb": 4.0}',
    ])
    text = "\n".join(logs)
    assert "cuda" in text and "NVIDIA GeForce GTX 1650" in text and "batch 4" in text
    assert "1.9/4.0 GB" in text
    assert "CẢNH BÁO" not in text


def test_warns_when_tracknet_runs_on_cpu():
    logs = _stream(['BWINFO {"event": "start", "device": "cpu", "batch": 16}'])
    assert any("CẢNH BÁO" in s and "CPU" in s for s in logs)


def test_warns_when_tracknet_peak_vram_near_limit():
    # Windows không báo hết VRAM mà tràn sang RAM (Shared GPU memory) -> chạy rất chậm
    logs = _stream(['BWINFO {"event": "end", "device": "cuda", "vram_peak_gb": 3.8, "vram_total_gb": 4.0}'])
    assert any("CẢNH BÁO" in s and "BW_TRACKNET_BATCH" in s for s in logs)


def test_logs_tracknet_fp16_and_fallback():
    logs = _stream([
        'BWINFO {"event": "start", "device": "cuda", "gpu": "NVIDIA GeForce GTX 1650", "vram_total_gb": 4.0, "batch": 8, "fp16": true}',
        'BWINFO {"event": "fp16_fallback", "device": "cuda"}',
    ])
    assert any("fp16" in s and "batch 8" in s for s in logs)
    assert any("CẢNH BÁO" in s and "FP32" in s for s in logs)
