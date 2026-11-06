from __future__ import annotations

import importlib.metadata

import tiffseries2zarr as m


def test_version() -> None:
    assert importlib.metadata.version("tiffseries2zarr") == m.__version__
