import json

import pytest

from app.analysis.cli import main, parse_corners
from app.analysis.synthetic4 import build_scenario4, write_video4


def test_parse_corners_ok():
    assert parse_corners("430,170; 850,170;1090,650;190,650.5") == [[430, 170], [850, 170], [1090, 650], [190, 650.5]]


def test_parse_corners_rejects_three_points():
    with pytest.raises(ValueError):
        parse_corners("1,2;3,4;5,6")


def test_parse_corners_rejects_non_numbers():
    with pytest.raises(ValueError):
        parse_corners("1,2;3,4;5,6;a,b")
    with pytest.raises(ValueError):
        parse_corners("1,2;3,4;5,6;7")


def test_main_with_fake_detectors(tmp_path):
    sc = build_scenario4()
    video = tmp_path / "clip.mp4"
    write_video4(video, sc)
    corners = ";".join(f"{x},{y}" for x, y in sc.court.corners_px.tolist())
    out = tmp_path / "out"
    code = main([str(video), "--corners", corners, "--names", "Anh Tú,Bình,Chi,Dũng", "--out", str(out), "--fake"])
    assert code == 0
    stats = json.loads((out / "analysis" / "stats.json").read_text(encoding="utf-8"))["stats"]
    assert stats["players"]["1"]["name"] == "Anh Tú" and stats["total_shots"] == 12


def test_main_reports_bad_corners_with_exit_code(tmp_path, capsys):
    video = tmp_path / "clip.mp4"
    write_video4(video, build_scenario4())
    assert main([str(video), "--corners", "0,0;1,0;1,1;0,1", "--out", str(tmp_path / "o"), "--fake"]) == 2
    assert "góc" in capsys.readouterr().err.lower()
