"""Run from the repository root, or select a checkout with CODE_ROOT."""
from importlib import import_module
from pathlib import Path
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(Path.cwd() / ".mpl-cache"))

import numpy as np
import pytest
import torch

ROOT = Path(os.environ.get("CODE_ROOT", Path(__file__).resolve().parents[1] / "Code")).resolve()
torch.set_num_threads(1)


@pytest.fixture
def code_root():
    return ROOT


@pytest.fixture
def chapter_module(monkeypatch):
    """Avoid collisions between the chapters' identically named helpers."""
    def load(chapter, name):
        for key in (name, "utility_functions", "plot_functions", "regression_tree"):
            monkeypatch.delitem(sys.modules, key, raising=False)
        monkeypatch.syspath_prepend(str(ROOT))
        monkeypatch.syspath_prepend(str(ROOT / chapter))
        return import_module(name)
    return load


@pytest.fixture(autouse=True)
def reproducible_random_stream():
    state = np.random.get_state()
    np.random.seed(64)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(64)
        yield
    np.random.set_state(state)


def central_gradient(function, parameters, step=1e-4):
    """Independent finite-difference check of a scalar objective."""
    gradient = np.empty_like(parameters)
    for index in range(len(parameters)):
        delta = np.zeros_like(parameters)
        delta[index] = step
        gradient[index] = (function(parameters + delta) - function(parameters - delta)) / (2 * step)
    return gradient
