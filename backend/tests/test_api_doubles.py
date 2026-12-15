"""Luồng API chế độ đánh đôi ở chế độ mock (không cần GPU/model)."""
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
def demo4_video(tmp_path_factory):
    from app.analysis.synthetic4 import build_scenario4, write_video4

    p = tmp_path_factory.mktemp("demo4") / "demo4.mp4"
    write_video4(p, build_scenario4())
    return p


def _wait(client, jid, want, timeout=240):
    t0 = time.time()
    while time.time() - t0 < timeout:
        m = client.get(f"/api/jobs/{jid}").json()
        if m["status"] in want:
            return m
        time.sleep(0.5)
    raise AssertionError(f"timeout, trạng thái cuối: {m}")


def _upload(client, video):
    with video.open("rb") as f:
        jid = client.post("/api/jobs", files={"file": ("doubles.mp4", f, "video/mp4")}).json()["id"]
    assert _wait(client, jid, {"ready", "error"})["status"] == "ready"
    return jid


def test_doubles_full_flow(client, demo4_video):
    from app.pipeline.synthetic import SYN_CORNERS

    jid = _upload(client, demo4_video)
    names = ["Anh Tú", "Bình", "Cường", "Dũng"]
    r = client.post(f"/api/jobs/{jid}/start", json={"corners": SYN_CORNERS, "mode": "doubles", "slot_names": names})
    assert r.status_code == 200, r.text
    m = _wait(client, jid, {"done", "error"})
    assert m["status"] == "done", m
    assert m["mode"] == "doubles" and m["slot_names"] == names
    assert m["names"] == {"P1": "Anh Tú", "P2": "Cường"}

    res = client.get(f"/api/jobs/{jid}/analysis")
    assert res.status_code == 200
    data = res.json()
    assert set(data) >= {"court", "shots", "rallies", "stats"}
    assert len(data["shots"]) == 12 and [len(r["shot_ids"]) for r in data["rallies"]] == [7, 5]
    assert sorted(data["stats"]["players"]) == ["1", "2", "3", "4"]
    assert data["stats"]["players"]["1"]["name"] == "Anh Tú"

    tr = client.get(f"/api/jobs/{jid}/analysis/tracks")
    assert tr.status_code == 200 and sorted(tr.json()["tracks"]) == ["1", "2", "3", "4"]
    assert data["has_video"] is True
    vid = client.get(f"/api/jobs/{jid}/video")  # video đã dựng (giai đoạn render)
    assert vid.status_code == 200 and vid.headers["content-type"] == "video/mp4" and len(vid.content) > 1000
    dl = client.get(f"/api/jobs/{jid}/video?download=true")
    assert "attachment" in dl.headers.get("content-disposition", "")
    assert client.get(f"/api/jobs/{jid}/result").status_code == 409
    src = client.get(f"/api/jobs/{jid}/source")  # video gốc đã chuẩn hoá, để trang kết quả đôi phát và tua
    assert src.status_code == 200 and src.headers["content-type"] == "video/mp4" and len(src.content) > 1000
    assert client.get("/api/jobs/" + "0" * 32 + "/source").status_code == 404


def test_analysis_not_ready_gives_409(client, demo4_video):
    jid = _upload(client, demo4_video)
    assert client.get(f"/api/jobs/{jid}/analysis").status_code == 409
    assert client.get(f"/api/jobs/{jid}/analysis/tracks").status_code == 409
    assert client.get("/api/jobs/" + "0" * 32 + "/analysis").status_code == 404


def test_doubles_requires_four_names(client, demo4_video):
    from app.pipeline.synthetic import SYN_CORNERS

    jid = _upload(client, demo4_video)
    base = {"corners": SYN_CORNERS, "mode": "doubles"}
    for bad in (["a", "b", "c"], ["a", "b", "c", "d", "e"], ["a", "b", "c", ""], ["a", "b", "c", "x" * 31], None):
        body = dict(base, slot_names=bad) if bad is not None else dict(base)
        assert client.post(f"/api/jobs/{jid}/start", json=body).status_code == 422, bad
    assert client.get(f"/api/jobs/{jid}").json()["status"] == "ready"  # không có gì bị xếp hàng


def test_doubles_rejects_bad_corners_and_rotation(client, demo4_video):
    jid = _upload(client, demo4_video)
    names = ["a", "b", "c", "d"]
    small = [[100, 100], [200, 100], [200, 110], [100, 110]]
    assert client.post(f"/api/jobs/{jid}/start", json={"corners": small, "mode": "doubles", "slot_names": names}).status_code == 422
    from app.pipeline.synthetic import SYN_CORNERS

    # xoay 90 độ: góc được kiểm tra trong khung đã xoay (720x1280); x quá 2,5 lần chiều rộng thì bị loại,
    # còn với khung chưa xoay (rộng 1280) thì cùng bộ góc này vẫn hợp lệ
    wide = [[x * 2, y] for x, y in SYN_CORNERS]  # x tới 2180 > 2,5 x 720
    r = client.post(f"/api/jobs/{jid}/start", json={"corners": wide, "mode": "doubles", "slot_names": names,
                                                    "rotation_deg": 90})
    assert r.status_code == 422
    assert "quá xa" in r.json()["detail"]
    r = client.post(f"/api/jobs/{jid}/start", json={"corners": SYN_CORNERS, "mode": "doubles", "slot_names": names,
                                                    "weight_kg": -5})
    assert r.status_code == 422


def test_single_mode_names_now_optional(client):
    from app.main import StartBody

    body = StartBody(corners=[[0, 0]] * 4)
    assert body.mode == "single" and body.name_p1 == "P1" and body.name_p2 == "P2"


def test_restart_with_new_names_recomputes(client, demo4_video):
    from app.pipeline.synthetic import SYN_CORNERS

    jid = _upload(client, demo4_video)
    for names in (["A1", "B1", "C1", "D1"], ["A2", "B2", "C2", "D2"]):
        r = client.post(f"/api/jobs/{jid}/start", json={"corners": SYN_CORNERS, "mode": "doubles", "slot_names": names})
        assert r.status_code == 200, r.text
        assert _wait(client, jid, {"done", "error"})["status"] == "done"
        got = client.get(f"/api/jobs/{jid}/analysis").json()["stats"]["players"]
        assert [got[str(i)]["name"] for i in (1, 2, 3, 4)] == names
