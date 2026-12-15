"""Test toàn bộ luồng API ở chế độ mock (không cần GPU/model)."""
import os
import time

import pytest

os.environ["BW_MOCK"] = "1"


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("BW_DATA_DIR", str(tmp_path))
    import importlib

    from app import config, jobs, main

    importlib.reload(config)
    config.MOCK = True
    importlib.reload(jobs)
    importlib.reload(main)
    from fastapi.testclient import TestClient

    with TestClient(main.app) as c:
        yield c


@pytest.fixture(scope="module")
def demo_video(tmp_path_factory):
    from app.pipeline.synthetic import write_video

    p = tmp_path_factory.mktemp("demo") / "demo.mp4"
    write_video(p)
    return p


def _wait(client, jid, want, timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        m = client.get(f"/api/jobs/{jid}").json()
        if m["status"] in want:
            return m
        time.sleep(0.4)
    raise AssertionError(f"timeout, trạng thái cuối: {m}")


def test_full_flow(client, demo_video):
    from app.pipeline.synthetic import SYN_CORNERS

    with demo_video.open("rb") as f:
        r = client.post("/api/jobs", files={"file": ("trận đấu.mp4", f, "video/mp4")})
    assert r.status_code == 200
    jid = r.json()["id"]
    m = _wait(client, jid, {"ready", "error"})
    assert m["status"] == "ready", m
    assert m["video"]["width"] == 1280

    fr = client.get(f"/api/jobs/{jid}/frame")
    assert fr.status_code == 200 and fr.headers["content-type"] == "image/jpeg"

    r = client.post(f"/api/jobs/{jid}/start", json={"corners": SYN_CORNERS, "name_p1": "Anh Tú", "name_p2": "Bình"})
    assert r.status_code == 200, r.text
    m = _wait(client, jid, {"done", "error"})
    assert m["status"] == "done", m

    res = client.get(f"/api/jobs/{jid}/result").json()
    assert res["stats"]["total_shots"] == 12
    assert res["stats"]["players"]["P1"]["name"] == "Anh Tú"
    assert [r["shots"] for r in res["stats"]["rallies"]] == [7, 5]

    v = client.get(f"/api/jobs/{jid}/video", headers={"Range": "bytes=0-99"})
    assert v.status_code in (200, 206)
    assert len(v.content) in (100, int(v.headers["content-length"]))


def test_rejects_bad_input(client, demo_video):
    r = client.post("/api/jobs", files={"file": ("x.exe", b"abc", "application/octet-stream")})
    assert r.status_code == 400
    assert client.get("/api/jobs/../../etc/passwd").status_code in (404, 422)
    assert client.get("/api/jobs/" + "0" * 32).status_code == 404

    with demo_video.open("rb") as f:
        jid = client.post("/api/jobs", files={"file": ("a.mp4", f, "video/mp4")}).json()["id"]
    _wait(client, jid, {"ready"})
    bad = [[100, 100], [200, 100], [200, 110], [100, 110]]  # sân quá nhỏ
    r = client.post(f"/api/jobs/{jid}/start", json={"corners": bad, "name_p1": "a", "name_p2": "b"})
    assert r.status_code == 422
    r = client.post(f"/api/jobs/{jid}/start", json={"corners": bad[:3], "name_p1": "a", "name_p2": "b"})
    assert r.status_code == 422
    assert client.get(f"/api/jobs/{jid}/result").status_code == 409


def test_corrupt_video_reports_error(client):
    r = client.post("/api/jobs", files={"file": ("bad.mp4", b"not a video at all", "video/mp4")})
    jid = r.json()["id"]
    m = _wait(client, jid, {"error", "ready"})
    assert m["status"] == "error" and m["error"]
