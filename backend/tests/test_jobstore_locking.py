"""meta.json bị luồng khác mở đúng lúc ghi/đọc (Windows báo PermissionError): JobStore phải thử lại, không làm hỏng job."""
import sys
import threading
import time
from pathlib import Path

import pytest

from app.jobs import JobStore

JID = "a" * 32


@pytest.fixture
def store(tmp_path):
    s = JobStore(tmp_path)
    s.dir(JID).mkdir()
    s.update(JID, status="running", progress=0.0)
    return s


@pytest.mark.skipif(sys.platform != "win32", reason="chỉ Windows khoá file đang mở khi os.replace")
def test_update_waits_while_meta_is_open_for_reading(store):
    p = store.dir(JID) / "meta.json"
    opened = threading.Event()

    def reader():
        with open(p, encoding="utf-8"):  # giống API đang đọc trạng thái
            opened.set()
            time.sleep(0.15)

    t = threading.Thread(target=reader)
    t.start()
    opened.wait()
    store.update(JID, progress=0.5)  # trước đây: PermissionError
    t.join()
    assert store.read(JID)["progress"] == 0.5


def test_read_retries_transient_permission_error(store, monkeypatch):
    real = Path.read_text
    fails = {"n": 2}

    def flaky(self, *a, **kw):
        if self.name == "meta.json" and fails["n"] > 0:
            fails["n"] -= 1
            raise PermissionError(13, "Permission denied")
        return real(self, *a, **kw)

    monkeypatch.setattr(Path, "read_text", flaky)
    assert store.read(JID)["status"] == "running"
    store.add_log(JID, "dòng log")  # add_log đọc trước khi ghi: không được mất các trường cũ
    meta = store.read(JID)
    assert meta["status"] == "running" and meta["logs"] == ["dòng log"]


def test_gives_up_after_persistent_permission_error(store, monkeypatch):
    def always(self, *a, **kw):
        raise PermissionError(13, "Permission denied")

    monkeypatch.setattr(Path, "read_text", always)
    monkeypatch.setattr("app.jobs.time.sleep", lambda s: None)
    with pytest.raises(PermissionError):
        store.read(JID)
