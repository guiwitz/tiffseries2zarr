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
    assert arr.chunks == (1, 1, 1, 4, 6)
    assert arr.shards == (2, 2, 3, 4, 6)
    for t in range(2):
        for (c, z), p in planes.items():
            assert np.array_equal(arr[t, c, z], p + 100 * t)


@pytest.mark.parametrize("volumetric", [False, True])
def test_single_channel_single_plane(tmp_path, volumetric) -> None:
    images = {(t, p): np.full((4, 6), 10 * p + t, dtype=np.uint8) for t in range(3) for p in range(2)}
    for (t, p), img in images.items():
        tifffile.imwrite(tmp_path / f"Time{t:04d}_Point{p:04d}.tiff", img)
    out = tmp_path / "out"
    with pytest.warns(UserWarning, match="No OME metadata"):
        convert.convert_folder_to_zarr(tmp_path, out, volumetric=volumetric)
    for p in range(2):
        root = zarr.open_group(out / f"Point{p}.zarr", mode="r")
        axes = [a["name"] for a in root.attrs["ome"]["multiscales"][0]["axes"]]
        arr = root["s0"]
        if volumetric:
            assert axes == ["t", "c", "z", "y", "x"]
            assert arr.shape == (3, 1, 1, 4, 6)
        else:
            assert axes == ["t", "c", "y", "x"]
            assert arr.shape == (3, 1, 4, 6)
        assert [c["label"] for c in root.attrs["ome"]["omero"]["channels"]] == ["Channel 0"]
        for t in range(3):
            assert np.array_equal(arr[t].reshape(4, 6), images[(t, p)])


def test_volumetric_separate_z_and_channel_files(tmp_path) -> None:
    # 12 z-planes so that numeric (not lexicographic) z ordering is checked
    n_t, n_z, channels = 2, 12, ["GFP", "BF"]
    for p in range(2):
        for t in range(n_t):
            for c, ch in enumerate(channels):
                for z in range(n_z):
                    img = np.full((4, 6), 1000 * p + 100 * t + 10 * c + z, dtype=np.uint16)
                    tifffile.imwrite(tmp_path / f"pos{p}_t{t}_ch{ch}_z{z}.tif", img)
    out = tmp_path / "out"
    with pytest.warns(UserWarning, match="No OME metadata"):
        convert.convert_folder_to_zarr(
            tmp_path, out, pattern="pos{p}_t{t}_ch{c:s}_z{z}", time_key="t",
            channel_key="c", z_key="z", output_name="vol{p}",
            metadata_overrides={"physical_size_z": 2.0},
        )
    # channel files are stacked in sorted channel-name order
    sorted_channels = sorted(channels)
    for p in range(2):
        root = zarr.open_group(out / f"vol{p}.zarr", mode="r")
        arr = root["s0"]
        assert arr.shape == (n_t, 2, n_z, 4, 6)
        assert arr.chunks == (1, 1, 1, 4, 6)
        assert [c["label"] for c in root.attrs["ome"]["omero"]["channels"]] == sorted_channels
        scale = root.attrs["ome"]["multiscales"][0]["datasets"][0]["coordinateTransformations"][0]["scale"]
        assert scale[2] == 2.0
        for t in range(n_t):
            for ci, ch in enumerate(sorted_channels):
                c = channels.index(ch)
                for z in range(n_z):
                    assert arr[t, ci, z, 0, 0] == 1000 * p + 100 * t + 10 * c + z
