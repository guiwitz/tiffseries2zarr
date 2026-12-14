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


def test_open_ome_zarr_and_insert_plane(tmp_path):
    from tiffseries2zarr.writer import insert_plane, open_ome_zarr

    path = tmp_path / "tyx.zarr"
    arr = open_ome_zarr(path, shape=(1, 8, 4), dtype="uint16")
    assert arr.chunks == (1, 8, 4)
    assert arr.shards is None

    insert_plane(path, np.full((8, 4), 7), 2)
    insert_plane(path, np.full((8, 4), 3), 0)

    arr = open_ome_zarr(path)
    assert arr.shape == (3, 8, 4)
    assert arr[:, 0, 0].tolist() == [3, 0, 7]


def test_consolidate_to_shards(tmp_path):
    from tiffseries2zarr.writer import consolidate_to_shards, insert_plane, open_ome_zarr

    src = tmp_path / "planes.zarr"
    open_ome_zarr(src, shape=(1, 8, 4), dtype="uint16", scale={"y": 0.5, "x": 0.5})
    for t in range(5):
        insert_plane(src, np.full((8, 4), t), t)

    frame_gb = 8 * 4 * 2 / 1e9
    out = consolidate_to_shards(src, tmp_path / "sharded.zarr", shard_size_gb=2 * frame_gb)
    assert out.chunks == (1, 8, 4)
    assert out.shards == (2, 8, 4)
    assert out[:, 0, 0].tolist() == [0, 1, 2, 3, 4]
    ome = zarr.open_group(str(tmp_path / "sharded.zarr")).attrs["ome"]
    scale = ome["multiscales"][0]["datasets"][0]["coordinateTransformations"][0]["scale"]
    assert scale == [1.0, 0.5, 0.5]


def test_cli(tmp_path):
    from tiffseries2zarr import cli

    for t in range(3):
        for p in range(2):
            tifffile.imwrite(tmp_path / f"Time{t:04d}_Point{p:04d}.tiff", np.full((4, 6), t, dtype=np.uint16))
    out = tmp_path / "out"
    with pytest.warns(UserWarning, match="No OME metadata"):
        cli.main(["convert-folder", str(tmp_path), str(out), "--output-prefix", "exp", "--compression", "zstd",
                  "--meta", "physical_size_x=0.5", "--meta", "physical_size_y=0.5"])

    root = zarr.open_group(str(out / "exp_Point1.zarr"), mode="r")
    assert root["s0"].shape == (3, 1, 4, 6)
    assert root["s0"][:, 0, 0, 0].tolist() == [0, 1, 2]
    scale = root.attrs["ome"]["multiscales"][0]["datasets"][0]["coordinateTransformations"][0]["scale"]
    assert scale[-2:] == [0.5, 0.5]


def test_convert_folder_group_by_time(tmp_path):
    src = tmp_path / "tiffs"
    src.mkdir()
    for t in range(2):
        for p in range(3):
            tifffile.imwrite(src / f"Time{t:04d}_Point{p:04d}.tiff", np.full((4, 6), 10 * t + p, dtype=np.uint16))
    out = tmp_path / "out"
    with pytest.warns(UserWarning, match="No OME metadata"):
        convert.convert_folder_to_zarr(src, out, output_prefix="exp", group_by="time",
                                       shard_size_gb=2 * 4 * 6 * 2 / 1e9)

    assert sorted(p.name for p in out.iterdir()) == ["exp_Time0.zarr", "exp_Time1.zarr"]
    root = zarr.open_group(str(out / "exp_Time1.zarr"), mode="r")
    arr = root["s0"]
    assert arr.shape == (3, 1, 4, 6)
    assert arr.shards == (2, 1, 4, 6)
    assert arr[:, 0, 0, 0].tolist() == [10, 11, 12]
    assert root.attrs["ome"]["multiscales"][0]["axes"][0] == {"name": "p"}
    assert root.attrs["positions"] == [{"Point": 0}, {"Point": 1}, {"Point": 2}]


def test_convert_folder_group_by_time_mismatched_series(tmp_path):
    for name in ["Time0000_Point0000", "Time0001_Point0000", "Time0000_Point0001"]:
        tifffile.imwrite(tmp_path / f"{name}.tiff", np.zeros((4, 6), dtype=np.uint16))
    with pytest.raises(ValueError, match="different time points"):
        convert.convert_folder_to_zarr(tmp_path, tmp_path / "out", group_by="time")


def test_cli_consolidate(tmp_path):
    from tiffseries2zarr import cli
    from tiffseries2zarr.writer import insert_plane, open_ome_zarr

    src = tmp_path / "planes.zarr"
    open_ome_zarr(src, shape=(1, 8, 4), dtype="uint16")
    for t in range(4):
        insert_plane(src, np.full((8, 4), t), t)
    out = tmp_path / "sharded.zarr"
    cli.main(["consolidate", str(src), str(out), "--shard-size-gb", str(2 * 8 * 4 * 2 / 1e9)])

    arr = zarr.open_group(str(out), mode="r")["s0"]
    assert arr.shards == (2, 8, 4)
    assert arr[:, 0, 0].tolist() == [0, 1, 2, 3]


def test_liveconvert_appends_shards(tmp_path):
    from tiffseries2zarr import liveconvert

    inp, state_path = tmp_path / "in", tmp_path / "state.json"
    inp.mkdir()
    images = {(t, p): np.full((4, 6), 10 * p + t, dtype=np.uint8) for t in range(5) for p in range(2)}

    def acquire(times):
        for t in times:
            for p in range(2):
                tifffile.imwrite(inp / f"Time{t:04d}_Point{p:04d}.tiff", images[(t, p)])

    liveconvert.init_state(state_path, {
        "input_dir": inp, "output_dir": tmp_path / "out",
        "timepoints_per_shard": 2, "settle_seconds": 0,
    })
    with pytest.warns(UserWarning, match="No OME metadata"):
        acquire([0])
        assert liveconvert.process_once(state_path) == 0
        acquire([1, 2])
        assert liveconvert.process_once(state_path) == 2  # one shard per point
        acquire([3, 4])
        assert liveconvert.process_once(state_path) == 2
    # last time point only gets written on finalize, via the cron entry point
    liveconvert.main([str(state_path), "--finalize"])

    state = liveconvert.load_state(state_path)
    for p in range(2):
        s = state["series"][f"Point{p}"]
        assert s["finalized"] and s["n_timepoints_written"] == 5
        assert [sh["time_values"] for sh in s["shards"]] == [[0, 1], [2, 3], [4]]
        arr = zarr.open_group(s["zarr_path"], mode="r")["s0"]
        assert arr.shape == (5, 1, 4, 6)
        assert arr.shards == (2, 1, 4, 6)
        for t in range(5):
            assert np.array_equal(arr[t, 0], images[(t, p)])


def test_liveconvert_finalize_after_idle(tmp_path):
    import os
    import time

    from tiffseries2zarr import liveconvert

    inp, state_path = tmp_path / "in", tmp_path / "state.json"
    inp.mkdir()
    old = time.time() - 1e6
    for t in range(3):
        f = inp / f"Time{t:04d}_Point0000.tiff"
        tifffile.imwrite(f, np.full((4, 6), t, dtype=np.uint8))
        # copied files may keep old modification times: these must not count as idle
        os.utime(f, (old, old))
    liveconvert.init_state(state_path, {
        "input_dir": inp, "output_dir": tmp_path / "out",
        "timepoints_per_shard": 2, "settle_seconds": 0, "finalize_after_s": 0.5,
    })
    with pytest.warns(UserWarning, match="No OME metadata"):
        assert liveconvert.process_once(state_path) == 1  # only the full shard
    assert not liveconvert.all_finalized(state_path)

    time.sleep(0.6)  # no new file within finalize_after_s
    assert liveconvert.process_once(state_path) == 1  # partial shard + finalize
    assert liveconvert.all_finalized(state_path)
    s = liveconvert.load_state(state_path)["series"]["Point0"]
    assert [sh["time_values"] for sh in s["shards"]] == [[0, 1], [2]]


def test_cli_watch(tmp_path, capsys):
    from tiffseries2zarr import cli, liveconvert

    inp, state_path = tmp_path / "in", tmp_path / "state.json"
    inp.mkdir()
    for t in range(3):
        tifffile.imwrite(inp / f"Time{t:04d}_Point0000.tiff", np.full((4, 6), t, dtype=np.uint8))
    cli.main(["state", "create", str(state_path), str(inp), str(tmp_path / "out"),
              "--timepoints-per-shard", "2", "--settle-seconds", "0", "--finalize-after-s", "0",
              "--interval-s", "0.01", "--meta", "physical_size_x=0.5"])
    config = liveconvert.load_state(state_path)["config"]
    assert config["timepoints_per_shard"] == 2 and config["shard_size_gb"] is None
    assert config["metadata_overrides"] == {"physical_size_x": 0.5}
    capsys.readouterr()
    with pytest.warns(UserWarning, match="No OME metadata"):
        # interval from the state config; stops by itself once everything is finalized
        cli.main(["watch", str(state_path), "--n-iterations", "5"])
    assert capsys.readouterr().out.count("--- iteration") == 1
    assert liveconvert.all_finalized(state_path)
    cli.main(["state", "display", str(state_path)])
    out = capsys.readouterr().out
    assert "series Point0 (finalized)" in out and "shard 1: t=2..2" in out
    arr = zarr.open_group(str(tmp_path / "out" / "Point0.zarr"), mode="r")["s0"]
    assert arr[:, 0, 0, 0].tolist() == [0, 1, 2]
