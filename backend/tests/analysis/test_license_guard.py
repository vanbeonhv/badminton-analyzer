"""Canh giữ giấy phép: gói analysis không được import thư viện AGPL-3.0."""
import ast
from pathlib import Path

BANNED = ("ultralytics", "boxmot")
ROOT = Path(__file__).resolve().parents[2] / "app" / "analysis"


def test_analysis_package_has_no_agpl_imports():
    bad = []
    for py in ROOT.rglob("*.py"):
        tree = ast.parse(py.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            for n in names:
                if n.split(".")[0] in BANNED:
                    bad.append(f"{py.name}: {n}")
    assert bad == [], f"import bị cấm (AGPL-3.0): {bad}"
