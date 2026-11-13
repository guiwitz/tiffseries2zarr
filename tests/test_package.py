from __future__ import annotations

import importlib.metadata

import numpy as np
import pytest
import tifffile
import zarr

import tiffseries2zarr as m
from tiffseries2zarr import convert


def test_version() -> None:
    assert importlib.metadata.version("tiffseries2zarr") == m.__version__


def _planes(n_c, n_z, shape=(4, 6)):
    # value encodes (c, z) so the plane mapping can be checked
    return {(c, z): np.full(shape, 10 * c + z, dtype=np.uint16) for c in range(n_c) for z in range(n_z)}


def test_volumetric_single_file_ome_layout(tmp_path) -> None:
    planes = _planes(2, 3)
    for t in range(2):
        # pages in XYCZT order (C fastest), as written by Squid
        stack = np.stack([planes[(c, z)] + 100 * t for z in range(3) for c in range(2)])
        tifffile.imwrite(tmp_path / f"Time{t:04d}_Point0000.tiff", stack)
    out = tmp_path / "out"
    with pytest.warns(UserWarning, match="No OME metadata"):
        convert.convert_folder_to_zarr(
            tmp_path, out, volumetric=True,
            metadata_overrides={"size_c": 2, "size_z": 3, "physical_size_z": 1.5},
        )
    arr = zarr.open_group(out / "Point0.zarr", mode="r")["s0"]
    assert arr.shape == (2, 2, 3, 4, 6)
    for t in range(2):
        for (c, z), p in planes.items():
            assert np.array_equal(arr[t, c, z], p + 100 * t)


def test_volumetric_separate_z_and_channel_files(tmp_path) -> None:
    planes = _planes(2, 3)
    for (c, z), p in planes.items():
        tifffile.imwrite(tmp_path / f"t0_ch{c}_z{z}.tif", p)
    out = tmp_path / "out"
    with pytest.warns(UserWarning):
        convert.convert_folder_to_zarr(
            tmp_path, out, pattern="t{t}_ch{c}_z{z}", time_key="t",
            channel_key="c", z_key="z", output_name="vol",
        )
    arr = zarr.open_group(out / "vol.zarr", mode="r")["s0"]
    assert arr.shape == (1, 2, 3, 4, 6)
    for (c, z), p in planes.items():
        assert np.array_equal(arr[0, c, z], p)
