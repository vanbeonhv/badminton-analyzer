import sys

from app.pipeline.shuttle import _run_streaming

SCRIPT = (
    "import sys\n"
    "print('BWPROGRESS tracknet 1 4', flush=True)\n"
    "sys.stderr.write('tqdm 1/4\\r tqdm 2/4\\r'); sys.stderr.flush()\n"
    "print('BWPROGRESS tracknet 4 4', flush=True)\n"
    "print('BWPROGRESS inpaint 2 2', flush=True)\n"
    "sys.exit(3)\n"
)


def test_run_streaming_parses_progress_and_keeps_tail():
    seen, logs = [], []
    code, out = _run_streaming([sys.executable, "-c", SCRIPT], None, None, seen.append, logs.append)
    assert code == 3
    assert seen == [0.9 * 0.25, 0.9, 1.0]  # tracknet 1/4, tracknet 4/4, inpaint 2/2
    assert "tqdm 2/4" in out and "BWPROGRESS" not in out
