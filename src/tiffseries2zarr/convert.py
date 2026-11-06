import re
import warnings
from collections import defaultdict
import numpy as np
import tifffile
import dask.array as da
from dask import delayed
from pathlib import Path
import shutil
import zarr
import ome_zarr
import ome_zarr.io
import ome_zarr.writer
from bioio_ome_tiff import Reader


# Squid default: TimeXXXX_PointYYYY.tiff -> one series per Point, ordered by Time
DEFAULT_PATTERN = r"Time(?P<Time>\d+)_Point(?P<Point>\d+)"
DEFAULT_TIME_KEY = "Time"

_TEMPLATE_FIELD = re.compile(r"\{([A-Za-z_]\w*)(?::(d|s))?\}")


def compile_pattern(pattern):
    """
    Compile a filename pattern into a regex.

    ``pattern`` can be:
    - a compiled regex or regex string with named groups, e.g.
      ``r"img_t(?P<t>\\d+)_c(?P<c>\\w+)"``;
    - a template with ``{name}`` (digits) or ``{name:s}`` (alphanumeric/dash)
      placeholders, e.g. ``"Time{t}_Point{p}"`` or ``"{well:s}_t{t}_ch{c:s}"``.

    The pattern is searched (not fully matched) against the file path relative
    to the input folder, so it may include directory parts.
    """
    if isinstance(pattern, re.Pattern):
        return pattern
    if "(?P<" not in pattern and _TEMPLATE_FIELD.search(pattern):
        parts, pos = [], 0
        for m in _TEMPLATE_FIELD.finditer(pattern):
            parts.append(re.escape(pattern[pos:m.start()]))
            body = r"[A-Za-z0-9\-]+" if m.group(2) == "s" else r"\d+"
            parts.append(f"(?P<{m.group(1)}>{body})")
            pos = m.end()
        parts.append(re.escape(pattern[pos:]))
        return re.compile("".join(parts))
    return re.compile(pattern)


def _to_value(s):
    return int(s) if s.isdigit() else s


def _natural_key(s):
    return tuple(int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", s))


def parse_filename(filename, pattern=DEFAULT_PATTERN):
    """Return the named groups of ``pattern`` found in ``filename`` (digits converted to int)."""
    m = compile_pattern(pattern).search(str(filename))
    if m is None:
        raise ValueError(f"Filename {filename} does not match pattern {pattern!r}.")
    return {k: _to_value(v) for k, v in m.groupdict().items() if v is not None}


def extract_time_point(filename):
    """Backward-compatible (time, point) parser for Squid TimeXXXX_PointYYYY.tiff names."""
    fields = parse_filename(filename)
    return fields["Time"], fields["Point"]


def make_synthetic_tiffs(
    output_dir,
    n_timepoints=5,
    n_points=1,
    n_channels=3,
    shape_yx=(256, 256),
    dtype=np.uint8,
    pixel_size_um=1.85,
    channel_names=None,
    seed=0,
):
    """Write random CYX OME-TIFFs named TimeXXXX_PointYYYY.tiff and return their paths."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    dtype = np.dtype(dtype)
    if channel_names is None:
        channel_names = [f"Channel {c}" for c in range(n_channels)]
    if len(channel_names) != n_channels:
        raise ValueError("channel_names must have length n_channels")

    rng = np.random.default_rng(seed)
    high = np.iinfo(dtype).max if np.issubdtype(dtype, np.integer) else 1.0
    metadata = {
        "axes": "CYX",
        "PhysicalSizeX": pixel_size_um,
        "PhysicalSizeXUnit": "µm",
        "PhysicalSizeY": pixel_size_um,
        "PhysicalSizeYUnit": "µm",
        "Channel": {"Name": list(channel_names)},
    }

    paths = []
    for p in range(n_points):
        for t in range(n_timepoints):
            if np.issubdtype(dtype, np.integer):
                data = rng.integers(0, high, size=(n_channels, *shape_yx), dtype=dtype, endpoint=True)
            else:
                data = rng.random((n_channels, *shape_yx)).astype(dtype)
            path = output_dir / f"Time{t:04d}_Point{p:04d}.tiff"
            # kind="ome" is needed because the .tiff name lacks ".ome."
            tifffile.imwrite(path, data, kind="ome", photometric="minisblack", metadata=metadata)
            paths.append(path)
    return paths


DEFAULT_METADATA = {
    "physical_size_x": 1.0,
    "physical_size_y": 1.0,
    "physical_size_x_unit": "micrometer",
    "physical_size_y_unit": "micrometer",
    "time_increment": 1.0,
    "time_increment_unit": "second",
    "channels": [],
    "acquisition_date": None,
}


def parse_ome_metadata(path):
    """Return physical sizes, units, time increment, and channel names from OME-TIFF.

    Falls back to DEFAULT_METADATA for plain (non-OME) TIFFs.
    """
    try:
        image = Reader(path).ome_metadata.images[0]
    except Exception as e:
        warnings.warn(f"No OME metadata read from {path} ({e}); using defaults.")
        return dict(DEFAULT_METADATA)
    px = image.pixels
    return {
        "physical_size_x": px.physical_size_x or 1.0,
        "physical_size_y": px.physical_size_y or 1.0,
        "physical_size_x_unit": px.physical_size_x_unit.name.lower(),
        "physical_size_y_unit": px.physical_size_y_unit.name.lower(),
        "time_increment": px.time_increment or 1.0,
        "time_increment_unit": px.time_increment_unit.name.lower(),
        "channels": [c.name for c in px.channels],
        "acquisition_date": image.acquisition_date,
    }


# Default channel colormap palette (hex, no leading #):
#   ch 0 -> cyan, ch 1 -> magenta, ch 2 -> yellow, ch >=3 -> gray (white ramp)
DEFAULT_CHANNEL_COLORS = ["00FFFF", "FF00FF", "FFFF00"]
FALLBACK_CHANNEL_COLOR = "FFFFFF"  # gray/white colormap for extra channels


def _channel_color(idx):
    if idx < len(DEFAULT_CHANNEL_COLORS):
        return DEFAULT_CHANNEL_COLORS[idx]
    return FALLBACK_CHANNEL_COLOR


def _dtype_window(dtype):
    """Return default (min, max) contrast window from an ndarray dtype."""
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return float(info.min), float(info.max)
    return 0.0, 1.0


def _timepoints_per_shard(chunk_bytes, n_timepoints, shard_size_gb):
    """Number of time points per shard so that a shard is at most ~shard_size_gb."""
    if shard_size_gb is None:
        return n_timepoints
    if shard_size_gb <= 0:
        raise ValueError(f"shard_size_gb must be positive, got {shard_size_gb}")
    n = int(shard_size_gb * 1e9 // chunk_bytes)
    return min(max(n, 1), n_timepoints)

COMPRESSIONS = ("auto", "none", "zstd", "gzip", "blosc-zstd", "blosc-lz4", "blosc-lz4hc", "blosc-zlib")


def _make_compressors(compression, level=None):
    """Translate a compression name into a zarr v3 ``compressors`` argument."""
    if compression not in COMPRESSIONS:
        raise ValueError(f"compression must be one of {COMPRESSIONS}, got {compression!r}")
    if compression == "auto":
        return "auto"
    if compression == "none":
        return None
    if compression == "zstd":
        return zarr.codecs.ZstdCodec(level=3 if level is None else level)
    if compression == "gzip":
        return zarr.codecs.GzipCodec(level=5 if level is None else level)
    cname = compression.removeprefix("blosc-")
    return zarr.codecs.BloscCodec(
        cname=cname, clevel=5 if level is None else level, shuffle="bitshuffle"
    )


def get_folder_tiff_files(input_dir, glob="*.tif*", recursive=False):
    """List files in ``input_dir`` matching ``glob`` (searched recursively if requested)."""
    input_dir = Path(input_dir)
    files = input_dir.rglob(glob) if recursive else input_dir.glob(glob)
    return sorted((f for f in files if f.is_file()), key=lambda f: _natural_key(str(f)))


def group_files(
    tiff_files,
    pattern=DEFAULT_PATTERN,
    time_key=DEFAULT_TIME_KEY,
    channel_key=None,
    root=None,
    skip_unmatched=False,
):
    """
    Group files into time series using the named groups of ``pattern``.

    - ``time_key``: group that orders frames in time. If None or absent from the
      pattern, frames are ordered by natural sort of the file path.
    - ``channel_key``: optional group whose values are separate channel files of
      the same frame; they are stacked along C in sorted order.
    - All other named groups identify the series (e.g. position/well/FOV).
    - ``root``: if given, patterns are matched against paths relative to it,
      otherwise against file names.

    Returns ``{series_fields: (frames, channel_values)}`` where ``series_fields``
    is a tuple of ``(name, value)`` pairs, ``frames`` is a time-ordered list
    whose entries are a path (or a list of per-channel paths if ``channel_key``),
    and ``channel_values`` is the sorted list of channel values (or None).
    """
    regex = compile_pattern(pattern)
    series = defaultdict(lambda: defaultdict(dict))
    for f in tiff_files:
        f = Path(f)
        target = f.relative_to(root).as_posix() if root is not None else f.name
        m = regex.search(target)
        if m is None:
            if skip_unmatched:
                continue
            raise ValueError(f"File {target} does not match pattern {regex.pattern!r}.")
        fields = {k: _to_value(v) for k, v in m.groupdict().items() if v is not None}
        t = fields.pop(time_key, None) if time_key else None
        c = fields.pop(channel_key, None) if channel_key else None
        t_sort = t if t is not None else _natural_key(target)
        key = tuple(sorted(fields.items()))
        if c in series[key][t_sort]:
            raise ValueError(
                f"Files {series[key][t_sort][c]} and {f} map to the same series/time/channel; "
                "add the distinguishing field to the pattern."
            )
        series[key][t_sort][c] = f

    result = {}
    for key, frames_by_t in sorted(series.items()):
        ordered = [frames_by_t[t] for t in sorted(frames_by_t)]
        if channel_key is None:
            result[key] = ([fr[None] for fr in ordered], None)
            continue
        channel_values = sorted(ordered[0])
        for fr in ordered:
            if sorted(fr) != channel_values:
                raise ValueError(
                    f"Series {dict(key)}: inconsistent channels {sorted(fr)} vs {channel_values}."
                )
        result[key] = ([[fr[c] for c in channel_values] for fr in ordered], channel_values)
    return result


def _read_frame(entry):
    """Read one time point as CYX from a path or a list of per-channel paths."""
    paths = [entry] if isinstance(entry, (str, Path)) else entry
    arrays = []
    for p in paths:
        a = tifffile.imread(p)
        if a.ndim == 2:
            a = a[np.newaxis]
        if a.ndim != 3:
            raise ValueError(f"{p}: expected YX or CYX image, got shape {a.shape}")
        arrays.append(a)
    return arrays[0] if len(arrays) == 1 else np.concatenate(arrays, axis=0)


def _series_name(fields, output_prefix, output_name):
    if output_name is not None:
        return output_name.format(prefix=output_prefix, **fields)
    parts = [output_prefix] if output_prefix else []
    parts += [f"{k}{v}" for k, v in fields.items()]
    return "_".join(parts) or "series"

def read_timepoint(zarr_path, t):
    """Return (CYX array, metadata) for time index ``t`` of an OME-Zarr written by write_tiffs_to_zarr."""
    root = zarr.open_group(str(zarr_path), mode="r")
    ome = root.attrs["ome"]
    dataset = ome["multiscales"][0]["datasets"][0]
    arr = root[dataset["path"]]
    if not -arr.shape[0] <= t < arr.shape[0]:
        raise IndexError(f"time index {t} out of range for {arr.shape[0]} time points")
    channels = ome.get("omero", {}).get("channels", [])
    metadata = {
        "scale_yx": tuple(dataset["coordinateTransformations"][0]["scale"][-2:]),
        "channel_names": [c.get("label") for c in channels],
        "channel_colors": ["#" + c["color"] for c in channels if "color" in c],
    }
    return arr[t], metadata

def convert_folder_to_zarr(
    input_dir,
    output_dir,
    output_prefix="",
    shard_size_gb=None,
    compression="auto",
    compression_level=None,
    pattern=DEFAULT_PATTERN,
    time_key=DEFAULT_TIME_KEY,
    channel_key=None,
    glob="*.tif*",
    recursive=False,
    skip_unmatched=False,
    output_name=None,
    metadata_overrides=None,
):
    """
    Convert every series of TIFFs in ``input_dir`` into one OME-Zarr each.

    See ``compile_pattern`` / ``group_files`` for ``pattern``, ``time_key`` and
    ``channel_key``. ``pattern=None`` treats all matched files as one series
    ordered by natural file-name sort.

    Output stores are named ``{output_prefix}_{field}{value}...zarr`` unless
    ``output_name`` is given as a format string using the series fields and
    ``prefix``, e.g. ``"{prefix}_pos{Point:03d}"``.
    """
    input_dir = Path(input_dir)
    tiff_files = get_folder_tiff_files(input_dir, glob=glob, recursive=recursive)
    if not tiff_files:
        raise FileNotFoundError(f"No files matching {glob!r} in {input_dir}")
    groups = group_files(
        tiff_files,
        pattern=pattern if pattern is not None else "",
        time_key=time_key if pattern is not None else None,
        channel_key=channel_key,
        root=input_dir,
        skip_unmatched=skip_unmatched,
    )

    Path(output_dir).mkdir(parents=True, exist_ok=True)

    for key, (frames, channel_values) in groups.items():
        name = _series_name(dict(key), output_prefix, output_name)
        write_tiffs_to_zarr(
            frames,
            output_path=Path(output_dir) / f"{name}.zarr",
            shard_size_gb=shard_size_gb,
            compression=compression,
            compression_level=compression_level,
            channel_names=[str(c) for c in channel_values] if channel_values else None,
            metadata_overrides=metadata_overrides,
        )


def write_tiffs_to_zarr(
    sorted_files,
    output_path,
    shard_size_gb=None,
    compression="auto",
    compression_level=None,
    channel_names=None,
    metadata_overrides=None,
):
    """
    Write a list of sorted TIFF files to an OME-Zarr store, using OME metadata
    from the first file (physical pixel sizes, time increment, channel names)
    to populate the OME-Zarr metadata. Also writes an ``omero`` block with a
    color/window per channel so viewers like napari-ome-zarr can render the
    image without needing user-provided colormaps.

    Parameters:
    - sorted_files: Time-ordered list; each entry is a TIFF path (YX or CYX)
      or a list of paths stacked along C to form one time point.
    - output_path: Path to the output Zarr store.
    - shard_size_gb: Approximate maximum shard size in GB (1e9 bytes). Shards
      group consecutive time points; each time point (one tiff) is one chunk.
      None puts all time points in a single shard.
    - compression: One of COMPRESSIONS. "auto" uses zarr's default (zstd),
      "none" stores raw bytes.
    - compression_level: Codec level; None uses a per-codec default.
    - channel_names: Overrides channel names from metadata.
    - metadata_overrides: Dict overriding keys of the parsed metadata
      (see DEFAULT_METADATA), e.g. pixel size for non-OME TIFFs.
    """
    compressors = _make_compressors(compression, compression_level)
    # Inspect first frame to get per-time-point shape and dtype
    sample = _read_frame(sorted_files[0])
    tiff_shape = sample.shape
    tiff_dtype = sample.dtype
    n_tiffs = len(sorted_files)

    first = sorted_files[0] if isinstance(sorted_files[0], (str, Path)) else sorted_files[0][0]
    ome_meta = parse_ome_metadata(first)
    ome_meta.update(metadata_overrides or {})
    if channel_names is not None:
        ome_meta["channels"] = list(channel_names)
    if len(ome_meta["channels"]) != tiff_shape[0]:
        ome_meta["channels"] = [f"Channel {c}" for c in range(tiff_shape[0])]

    # One tiff per chunk; shards group consecutive time points
    full_shape = (n_tiffs, *tiff_shape)
    chunk_shape = (1, *tiff_shape)
    chunk_bytes = int(np.prod(chunk_shape)) * tiff_dtype.itemsize

    t_per_shard = _timepoints_per_shard(chunk_bytes, n_tiffs, shard_size_gb)
    shard_shape = (t_per_shard, *tiff_shape)
    shard_bytes = t_per_shard * chunk_bytes
    n_shards = -(-n_tiffs // t_per_shard)

    print(f"tiff shape: {tiff_shape}, dtype: {tiff_dtype}, n_tiffs: {n_tiffs}")
    print(f"full shape:  {full_shape}")
    print(f"chunk shape: {chunk_shape}  ({chunk_bytes / 1e6:.2f} MB)")
    print(f"shard shape: {shard_shape}  ({shard_bytes / 1e9:.3f} GB, {n_shards} shards)")
    print(f"physical size: {ome_meta['physical_size_x']} {ome_meta['physical_size_x_unit']}/px")
    print(f"channels     : {ome_meta['channels']}")
    print(f"compression  : {compression} (level={compression_level})")

    # Create (overwrite) the OME-Zarr store
    ome_zarr_path = Path(output_path)
    if ome_zarr_path.exists():
        shutil.rmtree(ome_zarr_path)

    # Lazily load each tiff as a single dask chunk along the time axis
    lazy_frames = [
        da.from_delayed(
            delayed(_read_frame)(f), shape=tiff_shape, dtype=tiff_dtype
        )
        for f in sorted_files
    ]
    dask_arr = da.stack(lazy_frames, axis=0)  # (T, C, Y, X), chunksize (1, C, Y, X)

    # Open the store via ome-zarr and write with the ome-zarr writer.
    # Single-scale (pyramid has exactly one level).
    # Physical pixel sizes and time increment are passed via `scale`,
    # units via the axes list.
    loc = ome_zarr.io.parse_url(ome_zarr_path, mode="w")
    root = zarr.group(store=loc.store)

    ome_zarr.writer.write_multiscale(
        pyramid=[dask_arr],
        group=root,
        axes=[
            {"name": "t", "type": "time", "unit": ome_meta["time_increment_unit"]},
            {"name": "c", "type": "channel"},
            {"name": "y", "type": "space", "unit": ome_meta["physical_size_y_unit"]},
            {"name": "x", "type": "space", "unit": ome_meta["physical_size_x_unit"]},
        ],
        # ome-zarr >= 0.21 derives the axis list from scale keys, so every axis must be present
        scale={
            "t": ome_meta["time_increment"],
            "c": 1.0,
            "y": ome_meta["physical_size_y"],
            "x": ome_meta["physical_size_x"],
        },
        axes_units={
            "t": ome_meta["time_increment_unit"],
            "y": ome_meta["physical_size_y_unit"],
            "x": ome_meta["physical_size_x_unit"],
        },
        storage_options={"chunks": chunk_shape, "shards": shard_shape, "compressors": compressors},
        name=ome_zarr_path.stem,
    )

    # Add channel labels + colormap + contrast window for napari / OMERO viewers.
    win_min, win_max = _dtype_window(tiff_dtype)
    omero_channels = [
        {
            "label": name,
            "color": _channel_color(idx),
            "active": True,
            "family": "linear",
            "coefficient": 1,
            "window": {
                "start": win_min,
                "end": win_max,
                "min": win_min,
                "max": win_max,
            },
        }
        for idx, name in enumerate(ome_meta["channels"])
    ]
    ome_attrs = dict(root.attrs["ome"])
    ome_attrs["omero"] = {"channels": omero_channels}
    root.attrs["ome"] = ome_attrs
    if ome_meta["acquisition_date"] is not None:
        root.attrs["acquisition_date"] = ome_meta["acquisition_date"].isoformat()