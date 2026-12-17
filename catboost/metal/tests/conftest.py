"""Engine selection for the Metal test suite.

Native Metal training has two engines. Eligible Plain symmetric-tree
configurations are routed to the fast engine (train_lib/fast_train.cpp); every
other configuration uses the general engine. Most files here are white-box
checks of the general engine: they compare snapshot-resumed, custom-objective or
feature-weighted runs (always general engine) bit for bit with plain runs, and
read its metadata. Those files therefore pin CATBOOST_METAL_ENGINE=legacy.
test_native_fast_engine.py covers the fast engine and the automatic routing.

Set CATBOOST_METAL_TEST_ENGINE=auto to run every file with automatic routing.
"""

import os

import pytest


FAST_ENGINE_MODULES = {"test_native_fast_engine"}


@pytest.fixture(autouse=True)
def _metal_engine(request, monkeypatch):
    module = getattr(request.module, "__name__", "").rsplit(".", 1)[-1]
    if module in FAST_ENGINE_MODULES or os.environ.get("CATBOOST_METAL_TEST_ENGINE") == "auto":
        monkeypatch.delenv("CATBOOST_METAL_ENGINE", raising=False)
    else:
        monkeypatch.setenv("CATBOOST_METAL_ENGINE", "legacy")
