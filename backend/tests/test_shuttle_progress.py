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
