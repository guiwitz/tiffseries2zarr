"""Live conversion of a growing TIFF folder into sharded OME-Zarr stores.

Files are grouped by series (e.g. point): each series gets one OME-Zarr with a
``(T, C, [Z,] Y, X)`` array chunked by YX plane. Every call to
:func:`process_once` scans the folder and appends a new shard of
``timepoints_per_shard`` time points to a series as soon as enough new files
are present. All the information needed between calls (configuration, array
layout, converted files, written shards) is kept in a JSON state file, so
:func:`process_once` can be run periodically, e.g. by cron::

    python -m tiffseries2zarr.liveconvert /path/to/state.json
"""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

import dask.array as da
import numpy as np
import ome_zarr.writer
import zarr

from . import convert

STATE_VERSION = 1

# Keys of the ``config`` section of the state JSON; ``input_dir`` and
# ``output_dir`` are required, and exactly one of ``timepoints_per_shard`` and
# ``shard_size_gb`` must be set.
DEFAULT_CONFIG = {
    "input_dir": None,
    "output_dir": None,
    "glob": "*.tif*",
    # time_key orders the frames; all other fields of the pattern define one store per series
    "pattern": convert.DEFAULT_PATTERN,
    "time_key": convert.DEFAULT_TIME_KEY,
    "output_prefix": "",
    "output_name": None,
    "timepoints_per_shard": None,
    "shard_size_gb": None,
    "compression": "auto",
    "compression_level": None,
    "volumetric": False,
    "metadata_overrides": None,
    # files modified more recently than this are considered still being written
    "settle_seconds": 1.0,
    # finalize a series once no new file has been seen for this many seconds
    # (None: only finalize explicitly)
    "finalize_after_s": None,
    "interval_s": None,
}


def _now():
    return datetime.now().isoformat(timespec="seconds")


def save_state(state, state_path):
    """Write the JSON atomically so a crash never leaves a half-written file."""
    state_path = Path(state_path)
    state["last_update"] = _now()
    tmp = state_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2))
    os.replace(tmp, state_path)


def load_state(state_path):
    return json.loads(Path(state_path).read_text())


def init_state(state_path, config, overwrite=False):
    """Create the state JSON from the user configuration (once, before the first run).

    ``config`` overrides keys of :data:`DEFAULT_CONFIG`. If the JSON already
    exists with the same configuration, it is returned unchanged.
    """
    unknown = set(config) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    config = {**DEFAULT_CONFIG, **config}
    if config["input_dir"] is None or config["output_dir"] is None:
        raise ValueError("input_dir and output_dir are required")
    # Absolute paths so that later runs (e.g. cron) do not depend on the working directory
    for key in ("input_dir", "output_dir"):
        config[key] = str(Path(config[key]).resolve())
    # Same types as after a JSON round trip (e.g. Path -> str) for the comparison below
    config = json.loads(json.dumps(config, default=str))
    state_path = Path(state_path)
    if state_path.exists() and not overwrite:
        state = load_state(state_path)
        if state["config"] != config:
            raise ValueError(f"{state_path} exists with a different config; use overwrite=True.")
        return state
    if (config["timepoints_per_shard"] is None) == (config["shard_size_gb"] is None):
        raise ValueError("set exactly one of timepoints_per_shard and shard_size_gb")
    state = {"version": STATE_VERSION, "created": _now(), "config": dict(config), "series": {}}
    save_state(state, state_path)
    return state


def _scan(cfg):
    """Return {series_name: (fields, [(time_value, rel_path), ...], n_files)}.

    The frames only include files ready to be read, while ``n_files`` also
    counts files still being written.
    """
    input_dir = Path(cfg["input_dir"])
    cutoff = time.time() - cfg["settle_seconds"]
    regex = convert.compile_pattern(cfg["pattern"])
    series = {}
    for f in convert.get_folder_tiff_files(input_dir, glob=cfg["glob"]):
        rel = f.relative_to(input_dir).as_posix()
        m = regex.search(rel)
        if m is None:
            continue
        fields = {k: convert._to_value(v) for k, v in m.groupdict().items() if v is not None}
        t = fields.pop(cfg["time_key"])
        name = convert._series_name(fields, cfg["output_prefix"], cfg["output_name"])
        fields_, frames, n_files = series.get(name, (fields, [], 0))
        # Files modified very recently may still be being written
        if f.stat().st_mtime <= cutoff:
            frames.append((t, rel))
        series[name] = (fields_, frames, n_files + 1)
    for _, frames, _ in series.values():
        frames.sort()
    return series


def _new_series(name, fields, first_file, cfg):
    """Describe a new series (shapes, shard layout, metadata) from its first file."""
    meta = convert.parse_ome_metadata(first_file)
    meta.update(cfg["metadata_overrides"] or {})
    layout = convert._plane_layout(first_file, meta) if cfg["volumetric"] else None
    sample = convert._read_frame(first_file, layout)
    frame_bytes = sample.nbytes
    tps = cfg["timepoints_per_shard"]
    if tps is None:
        tps = max(int(cfg["shard_size_gb"] * 1e9 // frame_bytes), 1)
    channels = meta["channels"] if len(meta["channels"]) == sample.shape[0] else [
        f"Channel {c}" for c in range(sample.shape[0])]
    return {
        "zarr_path": str(Path(cfg["output_dir"]) / f"{name}.zarr"),
        "fields": fields,
        "frame_shape": list(sample.shape),
        "dtype": str(sample.dtype),
        "plane_layout": [layout[0], list(layout[1])] if layout else None,
        "timepoints_per_shard": tps,
        "chunk_shape": [1] * (sample.ndim - 1) + list(sample.shape[-2:]),
        "shard_shape": [tps, *sample.shape],
        "shard_bytes": tps * frame_bytes,
        "metadata": {
            "channels": channels,
            "physical_size": {ax: meta[f"physical_size_{ax}"] for ax in "zyx"},
            "physical_size_unit": {ax: meta[f"physical_size_{ax}_unit"] for ax in "zyx"},
            "time_increment": meta["time_increment"],
            "time_increment_unit": meta["time_increment_unit"],
        },
        "n_shards_written": 0,
        "n_timepoints_written": 0,
        "last_time_value": None,
        "finalized": False,
        # number of files seen at the last scan and when that number last changed
        # (epoch seconds), used for finalize_after_s
        "n_files_seen": 0,
        "last_new_file_seen_at": None,
        "converted_files": [],
        "shards": [],
    }


def _create_store(s, cfg):
    """Create an empty sharded OME-Zarr (T sized for one shard, no chunk data written)."""
    md = s["metadata"]
    volumetric = len(s["frame_shape"]) == 4
    spatial = "zyx" if volumetric else "yx"
    axes = [{"name": "t", "type": "time", "unit": md["time_increment_unit"]},
            {"name": "c", "type": "channel"}]
    axes += [{"name": ax, "type": "space", "unit": md["physical_size_unit"][ax]} for ax in spatial]
    scale = {"t": md["time_increment"], "c": 1.0, **{ax: md["physical_size"][ax] for ax in spatial}}
    axes_units = {"t": md["time_increment_unit"], **{ax: md["physical_size_unit"][ax] for ax in spatial}}

    shape = tuple(s["shard_shape"])
    root = zarr.open_group(s["zarr_path"], mode="w")
    ome_zarr.writer.write_multiscale(
        pyramid=[da.zeros(shape, dtype=s["dtype"], chunks=tuple(s["chunk_shape"]))],
        group=root,
        axes=axes,
        scale=scale,
        axes_units=axes_units,
        storage_options={
            "chunks": tuple(s["chunk_shape"]),
            "shards": shape,
            "compressors": convert._make_compressors(cfg["compression"], cfg["compression_level"]),
        },
        name=Path(s["zarr_path"]).stem,
        compute=False,
    )
    win_min, win_max = convert._dtype_window(np.dtype(s["dtype"]))
    ome_attrs = dict(root.attrs["ome"])
    ome_attrs["omero"] = {"channels": [
        {"label": name, "color": convert._channel_color(i), "active": True,
         "family": "linear", "coefficient": 1,
         "window": {"start": win_min, "end": win_max, "min": win_min, "max": win_max}}
        for i, name in enumerate(md["channels"])
    ]}
    root.attrs["ome"] = ome_attrs


def _open_array(zarr_path):
    root = zarr.open_group(zarr_path, mode="r+")
    return root[root.attrs["ome"]["multiscales"][0]["datasets"][0]["path"]]


def _write_shard(s, frames, cfg):
    """Read ``frames`` [(time_value, rel_path)] and write them as the next shard."""
    input_dir = Path(cfg["input_dir"])
    layout = (s["plane_layout"][0], tuple(s["plane_layout"][1])) if s["plane_layout"] else None
    data = np.stack([convert._read_frame(input_dir / rel, layout) for _, rel in frames])
    if list(data.shape[1:]) != s["frame_shape"]:
        raise ValueError(f"frame shape {data.shape[1:]} differs from series shape {s['frame_shape']}")

    if not Path(s["zarr_path"]).exists():
        _create_store(s, cfg)
    arr = _open_array(s["zarr_path"])
    # Always write at the shard index recorded in the JSON: re-running after a crash
    # between the zarr write and the JSON update simply overwrites the same shard.
    t0 = s["n_shards_written"] * s["timepoints_per_shard"]
    t1 = t0 + len(frames)
    if arr.shape[0] != t1:
        arr.resize((t1, *arr.shape[1:]))
    arr[t0:t1] = data.astype(arr.dtype, copy=False)

    s["shards"].append({
        "index": s["n_shards_written"],
        "t_start": t0,
        "t_stop": t1,
        "time_values": [t for t, _ in frames],
        "files": [rel for _, rel in frames],
        "complete": len(frames) == s["timepoints_per_shard"],
        "written_at": _now(),
    })
    s["converted_files"] += [rel for _, rel in frames]
    s["n_shards_written"] += 1
    s["n_timepoints_written"] = t1
    s["last_time_value"] = frames[-1][0]


def _seconds_since_new_file(s, n_files):
    """Update the file count of series ``s`` and return the seconds since it last grew."""
    now = time.time()
    if n_files != s.get("n_files_seen") or s.get("last_new_file_seen_at") is None:
        s["n_files_seen"] = n_files
        s["last_new_file_seen_at"] = now
    return now - s["last_new_file_seen_at"]


def process_once(state_path, finalize=False, verbose=True):
    """One cron-like iteration: read the JSON, write every shard that has enough files, update the JSON.

    With ``finalize=True`` the remaining files (less than a full shard) are
    written as a last, partial shard and the series is closed. This also
    happens automatically for a series in which no new file has been seen for
    ``finalize_after_s`` seconds (config value). This is measured from the file
    counts recorded in the JSON, not from file modification times, which may
    be preserved when files are copied.
    Returns the number of shards written.
    """
    state = load_state(state_path)
    cfg = state["config"]
    finalize_after_s = cfg.get("finalize_after_s")
    Path(cfg["output_dir"]).mkdir(parents=True, exist_ok=True)
    n_written = 0
    for name, (fields, frames, n_files) in _scan(cfg).items():
        if not frames:
            continue
        if name not in state["series"]:
            state["series"][name] = _new_series(name, fields, Path(cfg["input_dir"]) / frames[0][1], cfg)
            save_state(state, state_path)
        s = state["series"][name]
        done = set(s["converted_files"])
        pending = [fr for fr in frames if fr[1] not in done]
        if s["finalized"]:
            if pending and verbose:
                print(f"[{name}] WARNING: series is finalized, ignoring {len(pending)} new files")
            continue
        last = s["last_time_value"]
        late = [rel for t, rel in pending if last is not None and t <= last]
        if late:
            print(f"[{name}] WARNING: ignoring files older than the last converted time point: {late}")
            pending = [fr for fr in pending if fr[1] not in late]

        idle_s = _seconds_since_new_file(s, n_files)
        # All files must have settled too, otherwise some are not in `frames` yet
        idle = (finalize_after_s is not None and idle_s >= finalize_after_s
                and len(frames) == n_files)
        if idle and verbose:
            print(f"[{name}] no new file for {idle_s:.0f} s, finalizing")
        finalize_series = finalize or idle

        tps = s["timepoints_per_shard"]
        while len(pending) >= tps or (finalize_series and pending):
            batch, pending = pending[:tps], pending[tps:]
            _write_shard(s, batch, cfg)
            save_state(state, state_path)
            n_written += 1
            if verbose:
                sh = s["shards"][-1]
                print(f"[{name}] shard {sh['index']}: t={sh['t_start']}..{sh['t_stop'] - 1} "
                      f"({len(batch)} files)")
        if finalize_series:
            s["finalized"] = True
        elif verbose:
            print(f"[{name}] {len(pending)}/{tps} files waiting for the next shard")
    save_state(state, state_path)
    return n_written


def summarize_state(state_path):
    """Return a human-readable summary of the state JSON (config and progress per series)."""
    state = load_state(state_path)
    lines = [f"state: {state_path} (created {state['created']}, last update {state.get('last_update')})",
             "config:"]
    lines += [f"  {k}: {v}" for k, v in state["config"].items()]
    if not state["series"]:
        lines.append("series: none yet")
    for name, s in state["series"].items():
        status = "finalized" if s["finalized"] else "open"
        lines += [
            f"series {name} ({status}):",
            f"  zarr: {s['zarr_path']}",
            f"  frame shape: {s['frame_shape']} {s['dtype']}, shard shape: {s['shard_shape']}"
            f" ({s['shard_bytes'] / 1e9:.3f} GB)",
            f"  written: {s['n_shards_written']} shards, {s['n_timepoints_written']} time points,"
            f" last time value: {s['last_time_value']}",
        ]
        for sh in s["shards"]:
            lines.append(f"    shard {sh['index']}: t={sh['t_start']}..{sh['t_stop'] - 1}"
                         f" ({len(sh['files'])} files, written {sh['written_at']})")
    return "\n".join(lines)


def all_finalized(state_path):
    """True if at least one series exists and all series are finalized."""
    series = load_state(state_path)["series"]
    return bool(series) and all(s["finalized"] for s in series.values())


def run_every(state_path, interval_s, n_iterations=None, stop_when=None):
    """Call ``process_once`` every ``interval_s`` seconds, like a cron job would.

    Stops after ``n_iterations``, when ``stop_when()`` returns True, or, if
    ``finalize_after_s`` is set in the config, once all series are finalized.
    """
    auto_stop = load_state(state_path)["config"].get("finalize_after_s") is not None
    i = 0
    try:
        while n_iterations is None or i < n_iterations:
            start = time.time()
            print(f"--- iteration {i} ({_now()}) ---")
            process_once(state_path)
            i += 1
            if stop_when is not None and stop_when():
                break
            if auto_stop and all_finalized(state_path):
                print("all series finalized")
                break
            time.sleep(max(0.0, interval_s - (time.time() - start)))
    except KeyboardInterrupt:
        print("stopped")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run one live-conversion iteration from a state JSON.")
    parser.add_argument("state_path", help="JSON created with init_state")
    parser.add_argument("--finalize", action="store_true",
                        help="write remaining files as a last partial shard and close the series")
    args = parser.parse_args(argv)
    process_once(args.state_path, finalize=args.finalize)


if __name__ == "__main__":
    main()
