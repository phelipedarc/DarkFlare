"""The legacy loader must not trigger the original scripts' side effects."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "legacy"))
from loader import load  # noqa: E402

DATA = Path(__file__).resolve().parent / "data" / "legacy"


def test_loading_tagawa_does_not_redirect_stdout():
    before = sys.stdout
    ns = load("tagawa24/TGW24_Model.py")
    assert sys.stdout is before
    assert callable(ns["temperature_bb"])


def test_loading_mck19_does_not_run_the_grid(monkeypatch):
    import shutil
    monkeypatch.setattr(shutil, "rmtree", lambda *a, **k: pytest.fail("rmtree called"))
    ns = load("MCK19/grid_generator_MCK19.py")
    assert callable(ns["light_curve_hotspot_McKernan_2019"])


@pytest.mark.parametrize("name", ["mck19", "tgw24", "jrr24", "jrr25"])
def test_reference_files_present(name):
    path = DATA / f"{name}.npz"
    if not path.exists():
        pytest.skip(f"run tests/legacy/make_reference.py {name}")
    with np.load(path) as d:
        assert any(k.endswith("time_day") for k in d.files)
