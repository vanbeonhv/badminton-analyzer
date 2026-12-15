import numpy as np

from app.pipeline import events
from app.pipeline.synthetic import FPS, build_scenario


def test_hits_match_ground_truth():
    sc = build_scenario()
    an = events.analyze(sc.info, sc.court, {"P1": "An", "P2": "Binh"}, sc.shuttle, sc.players)
    truth = sc.true_hits
    assert len(an.hits) == len(truth), f"{len(an.hits)} phát hiện vs {len(truth)} thật"
    for h, (f, pid) in zip(an.hits, truth):
        assert h.player == pid
        assert abs(h.frame - f) <= 3, (h.frame, f)


def test_rallies_and_shot_numbers():
    sc = build_scenario()
    an = events.analyze(sc.info, sc.court, {"P1": "An", "P2": "Binh"}, sc.shuttle, sc.players)
    assert [r.n_shots for r in an.rallies] == [7, 5]
    assert [h.shot_no for h in an.hits if h.rally == 1] == list(range(1, 8))


def test_speed_is_plausible_and_distance_positive():
    sc = build_scenario()
    an = events.analyze(sc.info, sc.court, {"P1": "An", "P2": "Binh"}, sc.shuttle, sc.players)
    speeds = [h.speed_kmh for h in an.hits if h.speed_kmh]
    assert speeds and all(5 <= s <= 400 for s in speeds)
    # cú cuối mỗi pha không có cú kế tiếp -> không có tốc độ
    last_by_rally = {}
    for h in an.hits:
        last_by_rally[h.rally] = h
    assert all(h.speed_kmh is None for h in last_by_rally.values())
    for pid in ("P1", "P2"):
        assert an.stats["players"][pid]["distance_m"] > 5


def test_no_hits_without_players_near_shuttle():
    sc = build_scenario()
    far = {pid: tr for pid, tr in sc.players.items()}
    for tr in far.values():  # dời cổ tay và bbox ra xa cầu
        tr.wrists[:] = np.nan
        tr.bbox[:] = np.array([0, 0, 10, 20])
    an = events.analyze(sc.info, sc.court, {"P1": "A", "P2": "B"}, sc.shuttle, far)
    assert an.hits == []


def _noisy(sc, sigma, drop, seed=0):
    rng = np.random.default_rng(seed)
    sh = sc.shuttle
    x = sh.x + rng.normal(0, sigma, len(sh.x))
    y = sh.y + rng.normal(0, sigma, len(sh.y))
    vis = sh.vis & (rng.random(len(sh.vis)) > drop)
    from app.pipeline.types import ShuttleTrack
    return ShuttleTrack(x, y, vis)


def test_robust_to_noise_and_dropouts():
    sc = build_scenario()
    for sigma, drop in [(2.0, 0.10), (3.0, 0.20)]:
        for seed in range(5):
            noisy = _noisy(sc, sigma, drop, seed)
            an = events.analyze(sc.info, sc.court, {"P1": "A", "P2": "B"}, noisy, sc.players)
            tp = sum(1 for f, pid in sc.true_hits if any(h.player == pid and abs(h.frame - f) <= 4 for h in an.hits))
            fp = len(an.hits) - tp
            print(f"sigma={sigma} drop={drop} seed={seed}: tp={tp}/{len(sc.true_hits)} fp={fp}")
            assert tp >= len(sc.true_hits) - 2
            assert fp <= 2
