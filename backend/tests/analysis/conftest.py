import os

import pytest


def pytest_collection_modifyitems(config, items):
    if os.environ.get("BW_GPU_TESTS") == "1":
        return
    skip = pytest.mark.skip(reason="cần BW_GPU_TESTS=1 (GPU/model thật)")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)
