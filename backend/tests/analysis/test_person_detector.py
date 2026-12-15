import numpy as np

from app.analysis.person_detector import (
    KP_CONF, PersonDetection, filter_on_court, foot_point, load_persons, save_persons, torso_histogram,
)
from app.pipeline.geometry import Court
from app.pipeline.synthetic import SYN_CORNERS


def _det(foot=None, bbox=(50, 10, 150, 300), ankle_score=0.9, app=None):
    kp = np.zeros((17, 3))
    if foot is not None:
        kp[15] = (foot[0] - 5, foot[1], ankle_score)
        kp[16] = (foot[0] + 5, foot[1], ankle_score)
    return PersonDetection(np.array(bbox, float), kp, np.full(48, 1 / 48) if app is None else app)


def test_foot_point_uses_ankles_when_confident():
    np.testing.assert_allclose(foot_point(_det(foot=(110, 205))), [110, 205])


def test_foot_point_uses_only_confident_ankle():
    d = _det(foot=(110, 205))
    d.keypoints[16, 2] = KP_CONF - 0.1
    np.testing.assert_allclose(foot_point(d), [105, 205])


def test_foot_point_falls_back_to_bbox_bottom():
    np.testing.assert_allclose(foot_point(_det(foot=(110, 205), ankle_score=0.1)), [100, 300])


def test_filter_on_court_drops_spectator():
    court = Court(np.array(SYN_CORNERS, dtype=np.float32))
    def at(mx, my):
        return _det(foot=tuple(court.to_px([[mx, my]])[0]))
    inside, margin_ok, spectator = at(3.0, 5.0), at(-0.5, 5.0), at(-3.0, 8.0)
    kept = filter_on_court([inside, margin_ok, spectator], court, margin_m=1.0)
    assert kept == [inside, margin_ok]


def test_filter_on_court_allows_more_room_behind_baselines():
    # Người chơi hay lùi 1-2 m sau biên cuối để đỡ cầu cao, và khi bật nhảy ở cuối sân xa thì cổ chân trên ảnh
    # còn "lùi" thêm; trọng tài biên ngồi sau biên cuối xa hơn nhiều. Hai bên sân giữ lề hẹp.
    court = Court(np.array(SYN_CORNERS, dtype=np.float32))
    def at(mx, my):
        return _det(foot=tuple(court.to_px([[mx, my]])[0]))
    behind_far, behind_near, judge, side = at(2.0, -1.8), at(4.0, 13.4 + 1.8), at(3.0, -5.0), at(-1.8, 6.0)
    kept = filter_on_court([behind_far, behind_near, judge, side], court, margin_m=1.0, back_margin_m=2.0)
    assert kept == [behind_far, behind_near]


def _torso_frame(bgr):
    img = np.full((220, 220, 3), 128, np.uint8)
    img[60:140, 70:130] = bgr  # vùng thân
    return img


def _kps_for_torso():
    kp = np.zeros((17, 3))
    kp[5], kp[6] = (70, 60, 0.9), (130, 60, 0.9)  # vai
    kp[11], kp[12] = (75, 140, 0.9), (125, 140, 0.9)  # hông
    return kp


def test_torso_histogram_distinguishes_colors():
    bbox = np.array([50, 20, 150, 200.0])
    red = torso_histogram(_torso_frame((0, 0, 200)), bbox, _kps_for_torso())
    blue = torso_histogram(_torso_frame((200, 0, 0)), bbox, _kps_for_torso())
    red2 = torso_histogram(_torso_frame((0, 0, 200)), bbox, _kps_for_torso())
    assert red.shape == (48,) and abs(red.sum() - 1.0) < 1e-6
    assert np.abs(red - blue).sum() > 0.5
    assert np.abs(red - red2).sum() < 0.05


def test_torso_histogram_without_keypoints_uses_bbox():
    bbox = np.array([50, 20, 150, 200.0])
    h = torso_histogram(_torso_frame((0, 0, 200)), bbox, np.zeros((17, 3)))
    assert abs(h.sum() - 1.0) < 1e-6


def test_to_full_roundtrip():
    d = PersonDetection(np.array([10.0, 20, 30, 40]), np.array([[5.0, 6, 0.9]] * 17), np.full(48, 1 / 48))
    roi, scale = (100, 50, 900, 650), 0.5
    f = d.to_full(roi, scale)
    ox, oy = round(100 * scale), round(50 * scale)
    np.testing.assert_allclose(f.bbox, [(10 + ox) / scale, (20 + oy) / scale, (30 + ox) / scale, (40 + oy) / scale])
    np.testing.assert_allclose(f.keypoints[:, :2], [[(5 + ox) / scale, (6 + oy) / scale]] * 17)
    np.testing.assert_array_equal(f.keypoints[:, 2], d.keypoints[:, 2])
    np.testing.assert_array_equal(f.appearance, d.appearance)


def test_save_load_persons_roundtrip(tmp_path):
    a, b, c = _det(foot=(10, 20)), _det(foot=(30, 40), bbox=(1, 2, 3, 4)), _det(foot=(50, 60))
    save_persons(tmp_path / "persons.npz", [[a, b], [], [c]])
    back = load_persons(tmp_path / "persons.npz")
    assert [len(f) for f in back] == [2, 0, 1]
    np.testing.assert_array_equal(back[0][1].bbox, b.bbox)
    np.testing.assert_array_equal(back[2][0].keypoints, c.keypoints)
    assert list(tmp_path.glob("*.tmp")) == []


def test_load_persons_decompresses_each_array_once(tmp_path, monkeypatch):
    # .npz nén: mỗi lần z["bbox"] là giải nén lại cả mảng; đọc trong vòng lặp làm bước danh tính chậm 40 s / 15 s video.
    import app.analysis.person_detector as pd

    frames = [[_det(foot=(100 + i, 200)) for _ in range(5)] for i in range(50)]
    path = tmp_path / "persons.npz"
    save_persons(path, frames)
    reads = []
    real_load = np.load

    class Counting:
        def __init__(self, z):
            self.z = z

        def __getitem__(self, k):
            reads.append(k)
            return self.z[k]

    monkeypatch.setattr(pd.np, "load", lambda p, *a, **kw: Counting(real_load(p, *a, **kw)))
    back = load_persons(path)
    assert len(reads) <= 4
    assert [len(f) for f in back] == [5] * 50
    np.testing.assert_allclose(back[7][2].bbox, frames[7][2].bbox)
