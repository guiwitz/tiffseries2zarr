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
import ome_types


# Squid default: TimeXXXX_PointYYYY.tiff -> one series per Point, ordered by Time
DEFAULT_PATTERN = r"Time(?P<Time>\d+)_Point(?P<Point>\d+)"
DEFAULT_TIME_KEY = "Time"
# "series": one store per series (position), "time": one store per time point
GROUP_BY = ("series", "time")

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

DEFAULT_METADATA = {
    "physical_size_x": 1.0,
    "physical_size_y": 1.0,
    "physical_size_z": 1.0,
    "physical_size_x_unit": "micrometer",
    "physical_size_y_unit": "micrometer",
    "physical_size_z_unit": "micrometer",
    "time_increment": 1.0,
    "time_increment_unit": "second",
    "channels": [],
    "acquisition_date": None,
    # Plane layout of volumetric files (used when volumetric=True)
    "size_z": None,
    "size_c": None,
    "dimension_order": "XYCZT",
}


def parse_ome_metadata(path):
    """Return physical sizes, units, time increment, channel names and plane layout from OME-TIFF.

    Falls back to DEFAULT_METADATA for plain (non-OME) TIFFs.
    """
    meta = dict(DEFAULT_METADATA)
    try:
        with tifffile.TiffFile(path) as tif:
            xml = tif.ome_metadata
        if xml is None:
            raise ValueError("not an OME-TIFF")
        image = ome_types.from_xml(xml).images[0]
    except Exception as e:
        warnings.warn(f"No OME metadata read from {path} ({e}); using defaults.")
        return meta
    px = image.pixels
    meta.update({
        "physical_size_x": px.physical_size_x or 1.0,
        "physical_size_y": px.physical_size_y or 1.0,
        "physical_size_z": px.physical_size_z or 1.0,
        "physical_size_x_unit": px.physical_size_x_unit.name.lower(),
        "physical_size_y_unit": px.physical_size_y_unit.name.lower(),
        "physical_size_z_unit": px.physical_size_z_unit.name.lower(),
        "time_increment": px.time_increment or 1.0,
        "time_increment_unit": px.time_increment_unit.name.lower(),
        "channels": [c.name for c in px.channels],
        "acquisition_date": image.acquisition_date,
        "size_z": px.size_z,
        "size_c": px.size_c,
        "dimension_order": px.dimension_order.value,
    })
    return meta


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


def _timepoints_per_shard(frame_bytes, n_timepoints, shard_size_gb):
    """Number of time points per shard so that a shard is at most ~shard_size_gb."""
    if shard_size_gb is None:
        return n_timepoints
    if shard_size_gb <= 0:
        raise ValueError(f"shard_size_gb must be positive, got {shard_size_gb}")
    n = int(shard_size_gb * 1e9 // frame_bytes)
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
    z_key=None,
    root=None,
    skip_unmatched=False,
):
    """
    Group files into time series using the named groups of ``pattern``.

    - ``time_key``: group that orders frames in time. If None or absent from the
      pattern, frames are ordered by natural sort of the file path.
    - ``channel_key``: optional group whose values are separate channel files of
      the same frame; they are stacked along C in sorted order.
    - ``z_key``: optional group whose values are separate z-plane files of the
      same frame/channel; they are stacked along Z in sorted order.
    - All other named groups identify the series (e.g. position/well/FOV).
    - ``root``: if given, patterns are matched against paths relative to it,
      otherwise against file names.

    Returns ``{series_fields: (frames, channel_values)}`` where ``series_fields``
    is a tuple of ``(name, value)`` pairs, ``frames`` is a time-ordered list
    whose entries are a path, a list of per-channel paths if ``channel_key``,
    or a list (channels) of lists (z-planes) of paths if ``z_key``, and ``channel_values`` is the sorted list of channel values (or None).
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
        z = fields.pop(z_key, None) if z_key else None
        t_sort = t if t is not None else _natural_key(target)
        key = tuple(sorted(fields.items()))
        if (c, z) in series[key][t_sort]:
            raise ValueError(
                f"Files {series[key][t_sort][(c, z)]} and {f} map to the same "
                "series/time/channel/z; add the distinguishing field to the pattern."
            )
        series[key][t_sort][(c, z)] = f

    result = {}
    for key, frames_by_t in sorted(series.items()):
        ordered = [frames_by_t[t] for t in sorted(frames_by_t)]
        plane_keys = sorted(ordered[0], key=lambda cz: (_sort_key(cz[0]), _sort_key(cz[1])))
        for fr in ordered:
            if set(fr) != set(plane_keys):
                raise ValueError(
                    f"Series {dict(key)}: inconsistent channels/z-planes "
                    f"{sorted(fr, key=str)} vs {plane_keys}."
                )
        channel_values = list(dict.fromkeys(c for c, _ in plane_keys))
        z_values = list(dict.fromkeys(z for _, z in plane_keys))
        if z_key is not None:
            frames = [[[fr[(c, z)] for z in z_values] for c in channel_values] for fr in ordered]
        elif channel_key is not None:
            frames = [[fr[(c, None)] for c in channel_values] for fr in ordered]
        else:
            frames = [fr[(None, None)] for fr in ordered]
        result[key] = (frames, channel_values if channel_key is not None else None)
    return result


def _sort_key(v):
    # None (absent key) sorts first; ints and strings sort among themselves
    return (v is not None, isinstance(v, str), v if v is not None else 0)


def _plane_layout(path, meta):
    """
    Describe how the planes of a volumetric TIFF map to C and Z.

    Returns ``(axes, sizes)``: the image is reshaped to ``(*sizes, Y, X)`` with
    leading axes ``axes`` (a string over "TCZ"), then rearranged to CZYX.
    Uses tifffile's axes when they are explicit, otherwise the OME (or
    overridden) ``size_c``/``size_z``/``dimension_order``.
    """
    with tifffile.TiffFile(path) as tif:
        series = tif.series[0]
        shape, axes = series.shape, series.axes
    if axes.endswith("S") and shape[-1] in (3, 4):
        raise ValueError(f"{path}: RGB(A) samples are not supported in volumetric mode.")
    lead_axes, lead_shape = axes[:-2], shape[:-2]
    if set(lead_axes) <= set("TCZ") and meta.get("size_z") is None and meta.get("size_c") is None:
        return lead_axes, tuple(lead_shape)

    n_planes = int(np.prod(lead_shape))
    size_z, size_c = meta.get("size_z"), meta.get("size_c")
    if size_c is None and size_z is None:
        size_c, size_z = 1, n_planes
    elif size_c is None:
        size_c = n_planes // size_z
    elif size_z is None:
        size_z = n_planes // size_c
    if size_c * size_z != n_planes:
        raise ValueError(
            f"{path}: {n_planes} planes cannot be split into size_c={size_c} x size_z={size_z}; "
            "set 'size_c'/'size_z' in metadata_overrides."
        )
    # OME DimensionOrder lists the fastest-varying axis first (after XY)
    order = meta.get("dimension_order") or "XYCZT"
    sizes = {"C": size_c, "Z": size_z, "T": 1}
    slow_to_fast = order[2:][::-1]
    return slow_to_fast, tuple(sizes[a] for a in slow_to_fast)


def _read_volume(path, layout):
    """Read a (multi-plane) TIFF as CZYX according to ``layout`` (see _plane_layout)."""
    axes, sizes = layout
    a = tifffile.imread(path)
    if int(np.prod(a.shape[:-2])) != int(np.prod(sizes)):
        raise ValueError(f"{path}: shape {a.shape} does not match plane layout {dict(zip(axes, sizes))}")
    a = a.reshape(*sizes, *a.shape[-2:])
    for ax in "TCZ":
        if ax not in axes:
            a = a[np.newaxis]
            axes = ax + axes
    if a.shape[axes.index("T")] != 1:
        raise ValueError(f"{path}: multiple time points in one file are not supported.")
    a = np.transpose(a, [axes.index(ax) for ax in "TCZ"] + [3, 4])
    return a[0]


def _read_frame(entry, layout=None):
    """
    Read one time point from a path, a list of per-channel paths, or (if
    volumetric) a list of per-channel lists of per-z paths.

    Returns CYX if ``layout`` is None, otherwise CZYX.
    """
    if layout is None:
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

    if isinstance(entry, (str, Path)):
        return _read_volume(entry, layout)
    if isinstance(entry[0], (str, Path)):
        return np.concatenate([_read_volume(p, layout) for p in entry], axis=0)
    channels = []
    for z_paths in entry:
        planes = [_read_volume(p, layout) for p in z_paths]  # each CZYX
        channels.append(np.concatenate(planes, axis=1))
    return np.concatenate(channels, axis=0)


def _first_path(entry):
    while not isinstance(entry, (str, Path)):
        entry = entry[0]
    return entry


def _series_name(fields, output_prefix, output_name):
    if output_name is not None:
        return output_name.format(prefix=output_prefix, **fields)
    parts = [output_prefix] if output_prefix else []
    parts += [f"{k}{v}" for k, v in fields.items()]
    return "_".join(parts) or "series"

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
    z_key=None,
    volumetric=False,
    glob="*.tif*",
    recursive=False,
    skip_unmatched=False,
    output_name=None,
    metadata_overrides=None,
    group_by="series",
):
    """
    Convert every series of TIFFs in ``input_dir`` into one OME-Zarr each.

    With ``group_by="time"``, one OME-Zarr is written per time point instead,
    holding all series (positions) of that time point along a first ``p``
    axis (PCYX or PCZYX); shards then group consecutive positions. All series
    must have the same time points and channels. Stores are named after the
    time field, e.g. ``{output_prefix}_Time0.zarr``, and the series fields of
    each position are stored in the ``positions`` attribute.

    See ``compile_pattern`` / ``group_files`` for ``pattern``, ``time_key`` and
    ``channel_key``. ``pattern=None`` treats all matched files as one series
    ordered by natural file-name sort.

    ``volumetric=True`` writes TCZYX stores; by default each file holds all
    z-planes (and possibly channels) of a time point, see
    ``write_tiffs_to_zarr``. Use ``z_key`` (implies ``volumetric``) when
    z-planes are stored as separate files instead.

    Output stores are named ``{output_prefix}_{field}{value}...zarr`` unless
    ``output_name`` is given as a format string using the series fields and
    ``prefix``, e.g. ``"{prefix}_pos{Point:03d}"`` (with ``group_by="time"``,
    using the time field, e.g. ``"{prefix}_t{Time:04d}"``).
    """
    if group_by not in GROUP_BY:
        raise ValueError(f"group_by must be one of {GROUP_BY}, got {group_by!r}")
    if group_by == "time" and (pattern is None or not time_key):
        raise ValueError("group_by='time' requires a pattern with a time field (time_key).")
    input_dir = Path(input_dir)
    tiff_files = get_folder_tiff_files(input_dir, glob=glob, recursive=recursive)
    if not tiff_files:
        raise FileNotFoundError(f"No files matching {glob!r} in {input_dir}")
    groups = group_files(
        tiff_files,
        pattern=pattern if pattern is not None else "",
        time_key=time_key if pattern is not None else None,
        channel_key=channel_key,
        z_key=z_key,
        root=input_dir,
        skip_unmatched=skip_unmatched,
    )

    Path(output_dir).mkdir(parents=True, exist_ok=True)
    write_kwargs = dict(
        shard_size_gb=shard_size_gb,
        compression=compression,
        compression_level=compression_level,
        metadata_overrides=metadata_overrides,
        volumetric=volumetric or z_key is not None,
    )

    if group_by == "time":
        _write_time_groups(groups, input_dir, output_dir, output_prefix, output_name,
                           compile_pattern(pattern), time_key, write_kwargs)
        return

    for key, (frames, channel_values) in groups.items():
        name = _series_name(dict(key), output_prefix, output_name)
        write_tiffs_to_zarr(
            frames,
            output_path=Path(output_dir) / f"{name}.zarr",
            channel_names=[str(c) for c in channel_values] if channel_values else None,
            **write_kwargs,
        )


def _write_time_groups(groups, input_dir, output_dir, output_prefix, output_name, regex, time_key, write_kwargs):
    """Write one store per time point with the series of ``groups`` along a position axis."""
    if time_key not in regex.groupindex:
        raise ValueError(f"time_key {time_key!r} is not a field of pattern {regex.pattern!r}.")

    def time_values(frames):
        return [
            _to_value(regex.search(Path(_first_path(f)).relative_to(input_dir).as_posix()).group(time_key))
            for f in frames
        ]

    keys = list(groups)
    times = time_values(groups[keys[0]][0])
    channel_values = groups[keys[0]][1]
    for key in keys[1:]:
        if time_values(groups[key][0]) != times or groups[key][1] != channel_values:
            raise ValueError(
                f"Series {dict(key)} and {dict(keys[0])} have different time points or "
                "channels; group_by='time' requires identical ones."
            )

    for i, t in enumerate(times):
        name = _series_name({time_key: t}, output_prefix, output_name)
        write_tiffs_to_zarr(
            [groups[key][0][i] for key in keys],
            output_path=Path(output_dir) / f"{name}.zarr",
            channel_names=[str(c) for c in channel_values] if channel_values else None,
            positions=[dict(key) for key in keys],
            **write_kwargs,
        )


def write_tiffs_to_zarr(
    sorted_files,
    output_path,
    shard_size_gb=None,
    compression="auto",
    compression_level=None,
    channel_names=None,
    metadata_overrides=None,
    volumetric=False,
    positions=None,
):
    """
    Write a list of sorted TIFF files to an OME-Zarr store, using OME metadata
    from the first file (physical pixel sizes, time increment, channel names)
    to populate the OME-Zarr metadata. Also writes an ``omero`` block with a
    color/window per channel so viewers like napari-ome-zarr can render the
    image without needing user-provided colormaps.

    Parameters:
    - sorted_files: Time-ordered list; each entry is a TIFF path (YX or CYX)
      or a list of paths stacked along C to form one time point. If
      ``volumetric``, each path may hold several planes (channels and/or
      z-planes), and an entry may also be a list (channels) of lists
      (z-planes) of paths.
    - output_path: Path to the output Zarr store.
    - shard_size_gb: Approximate maximum shard size in GB (1e9 bytes). Shards
      group consecutive time points; each chunk is a single YX plane.
      None puts all time points in a single shard.
    - compression: One of COMPRESSIONS. "auto" uses zarr's default (zstd),
      "none" stores raw bytes.
    - compression_level: Codec level; None uses a per-codec default.
    - channel_names: Overrides channel names from metadata.
    - metadata_overrides: Dict overriding keys of the parsed metadata
      (see DEFAULT_METADATA), e.g. pixel size for non-OME TIFFs.
    - volumetric: Write a TCZYX store. The planes of each file are assigned
      to C and Z from the TIFF axes if explicit, otherwise from the OME
      ``SizeC``/``SizeZ``/``DimensionOrder`` (overridable with the
      ``size_c``/``size_z``/``dimension_order`` keys of
      ``metadata_overrides``). Without such metadata, all planes are Z.
    - positions: If given, ``sorted_files`` holds one entry per position (all
      of the same time point) instead of one per time point. The first axis
      is then ``p`` (positions) instead of ``t``, shards group consecutive
      positions, and ``positions`` (a list of JSON-serializable labels, e.g.
      dicts of the series fields) is stored in the ``positions`` attribute.
    """
    compressors = _make_compressors(compression, compression_level)
    first = _first_path(sorted_files[0])
    ome_meta = parse_ome_metadata(first)
    ome_meta.update(metadata_overrides or {})
    layout = None
    if volumetric:
        if not isinstance(sorted_files[0], (str, Path)):
            # Each file holds one channel (and one z-plane if nested); its planes are Z
            ome_meta["size_c"] = 1
            ome_meta["size_z"] = None
        layout = _plane_layout(first, ome_meta)

    # Inspect first frame to get per-time-point shape and dtype
    sample = _read_frame(sorted_files[0], layout)
    tiff_shape = sample.shape
    tiff_dtype = sample.dtype
    n_tiffs = len(sorted_files)
    if channel_names is not None:
        ome_meta["channels"] = list(channel_names)
    if len(ome_meta["channels"]) != tiff_shape[0]:
        ome_meta["channels"] = [f"Channel {c}" for c in range(tiff_shape[0])]

    # One YX plane per chunk; shards group consecutive whole time points
    full_shape = (n_tiffs, *tiff_shape)
    chunk_shape = (1,) * (len(full_shape) - 2) + tiff_shape[-2:]
    chunk_bytes = int(np.prod(chunk_shape)) * tiff_dtype.itemsize
    frame_bytes = int(np.prod(tiff_shape)) * tiff_dtype.itemsize

    t_per_shard = _timepoints_per_shard(frame_bytes, n_tiffs, shard_size_gb)
    shard_shape = (t_per_shard, *tiff_shape)
    shard_bytes = t_per_shard * frame_bytes
    n_shards = -(-n_tiffs // t_per_shard)

    print(f"tiff shape: {tiff_shape}, dtype: {tiff_dtype}, n_tiffs: {n_tiffs}")
    print(f"full shape:  {full_shape}")
    print(f"chunk shape: {chunk_shape}  ({chunk_bytes / 1e6:.2f} MB)")
    print(f"shard shape: {shard_shape}  ({shard_bytes / 1e9:.3f} GB, {n_shards} shards)")
    print(f"physical size: {ome_meta['physical_size_x']} {ome_meta['physical_size_x_unit']}/px")
    if volumetric:
        print(f"z step       : {ome_meta['physical_size_z']} {ome_meta['physical_size_z_unit']}")
    print(f"channels     : {ome_meta['channels']}")
    print(f"compression  : {compression} (level={compression_level})")

    # Create (overwrite) the OME-Zarr store
    ome_zarr_path = Path(output_path)
    if ome_zarr_path.exists():
        shutil.rmtree(ome_zarr_path)

    # Lazily load each tiff as a single dask chunk along the time axis
    lazy_frames = [
        da.from_delayed(
            delayed(_read_frame)(f, layout), shape=tiff_shape, dtype=tiff_dtype
        )
        for f in sorted_files
    ]
    dask_arr = da.stack(lazy_frames, axis=0)  # (T, C, [Z,] Y, X), one chunk per time point

    # Open the store via ome-zarr and write with the ome-zarr writer.
    # Single-scale (pyramid has exactly one level).
    # Physical pixel sizes and time increment are passed via `scale`,
    # units via the axes list.
    loc = ome_zarr.io.parse_url(ome_zarr_path, mode="w")
    root = zarr.group(store=loc.store)

    first_axis = "t" if positions is None else "p"
    axes = [
        {"name": "t", "type": "time", "unit": ome_meta["time_increment_unit"]}
        if positions is None else {"name": "p"},
        {"name": "c", "type": "channel"},
        {"name": "y", "type": "space", "unit": ome_meta["physical_size_y_unit"]},
        {"name": "x", "type": "space", "unit": ome_meta["physical_size_x_unit"]},
    ]
    # ome-zarr >= 0.21 derives the axis list from scale keys, so every axis must be present
    scale = {
        first_axis: ome_meta["time_increment"] if positions is None else 1.0,
        "c": 1.0,
        "y": ome_meta["physical_size_y"],
        "x": ome_meta["physical_size_x"],
    }
    axes_units = {
        "t": ome_meta["time_increment_unit"],
        "y": ome_meta["physical_size_y_unit"],
        "x": ome_meta["physical_size_x_unit"],
    }
    if positions is not None:
        del axes_units["t"]
    if volumetric:
        axes.insert(2, {"name": "z", "type": "space", "unit": ome_meta["physical_size_z_unit"]})
        scale = {first_axis: scale[first_axis], "c": 1.0, "z": ome_meta["physical_size_z"],
                 "y": scale["y"], "x": scale["x"]}
        axes_units["z"] = ome_meta["physical_size_z_unit"]

    ome_zarr.writer.write_multiscale(
        pyramid=[dask_arr],
        group=root,
        axes=axes,
        scale=scale,
        axes_units=axes_units,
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
    if positions is not None:
        root.attrs["positions"] = list(positions)
    if ome_meta["acquisition_date"] is not None:
        root.attrs["acquisition_date"] = ome_meta["acquisition_date"].isoformat()