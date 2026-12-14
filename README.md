# tiffseries2zarr

[![License BSD-3](https://img.shields.io/pypi/l/tiffseries2zarr.svg?color=green)](https://github.com/guiwitz/tiffseries2zarr/raw/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/tiffseries2zarr.svg?color=green)](https://pypi.org/project/tiffseries2zarr)
[![Python Version](https://img.shields.io/pypi/pyversions/tiffseries2zarr.svg?color=green)](https://python.org)
[![tests](https://github.com/guiwitz/tiffseries2zarr/workflows/tests/badge.svg)](https://github.com/guiwitz/tiffseries2zarr/actions)

Convert folders of TIFF files time series into
[OME-Zarr](https://ngff.openmicroscopy.org/) (zarr v3) stores with chunking and
sharding suited to time-lapse data.

- Files are grouped into series (e.g. one per position/FOV) from their file names
  using a regex or a simple template such as `"Time{t}_Point{p}"`.
- Each series is written as a `TCYX` (or `TCZYX`) OME-Zarr: one YX plane = one
  chunk, consecutive time points are grouped into shards of a configurable size.
- Physical pixel size, time increment and channel names are taken from the
  OME-TIFF metadata of the first file (with fallbacks/overrides for plain TIFFs).
- Channel colors and contrast windows are written to the `omero` block, so the
  output opens directly in viewers such as napari (napari-ome-zarr).
- Files can be lazily read with dask, so datasets larger than memory are supported.

## Installation

```bash
pip install git+https://github.com/guiwitz/tiffseries2zarr.git
```

To run the demo notebook in `docs/`, install the optional `demo` dependencies
(`pip install "tiffseries2zarr[demo] @ git+https://github.com/guiwitz/tiffseries2zarr.git"`,
or `pip install -e ".[demo]"` / `uv sync --extra demo` from a local clone).

## Usage

### Convert a folder

Input TIFFs must be `YX` or `CYX`. By default, file names are expected to look
like `Time0000_Point0001.tiff` (Squid naming); each `Point` becomes one store.

```python
from tiffseries2zarr import convert

convert.convert_folder_to_zarr(
    "path/to/tiffs",
    "path/to/output",
    output_prefix="experiment",
    shard_size_gb=1,          # None = all time points in one shard
    compression="zstd",       # see convert.COMPRESSIONS
)
# -> path/to/output/experiment_Point0.zarr, experiment_Point1.zarr, ...
```

### Custom file names

Use a template (`{name}` matches digits, `{name:s}` matches letters/digits/dashes)
or a regex with named groups. `time_key` orders frames, `channel_key` (optional)
stacks separate per-channel files along C, and all other fields define the series.

```python
# e.g. A01_t003_chGFP.tif, A01_t003_chRFP.tif, B02_t000_chGFP.tif, ...
convert.convert_folder_to_zarr(
    "path/to/tiffs",
    "path/to/output",
    pattern="{well:s}_t{t}_ch{c:s}",
    time_key="t",
    channel_key="c",
    output_name="{prefix}_{well}",
    metadata_overrides={"physical_size_x": 0.65, "physical_size_y": 0.65},
)
```

### Volumetric (z-stack) data

Set `volumetric=True` to write `TCZYX` stores. By default each TIFF is expected to
hold all planes of one time point (z-planes and possibly channels, as saved by
Squid). Planes are assigned to C and Z from the OME `SizeC`/`SizeZ`/`DimensionOrder`
metadata (or explicit TIFF axes); for plain TIFFs set `size_c`, `size_z` and
`dimension_order` in `metadata_overrides` (otherwise all planes are taken as Z).

```python
convert.convert_folder_to_zarr(
    "path/to/tiffs",
    "path/to/output",
    volumetric=True,
    metadata_overrides={"physical_size_z": 1.5},  # z step (µm), if missing from OME
)
```

If z-planes are stored as separate files, name the z field with `z_key` (this
implies `volumetric=True`), e.g. `pattern="t{t}_ch{c}_z{z}"`, `channel_key="c"`, `z_key="z"`.

Set `recursive=True` to search subfolders (the pattern is then matched against
the path relative to the input folder) and `skip_unmatched=True` to ignore files
that don't match.

### One store per time point

By default each series (position) becomes one store with a time axis. With
`group_by="time"` (`--group-by time` on the command line) one store is written
per time point instead, with all positions along a first `p` axis (`PCYX` or
`PCZYX`). Chunks are still single YX planes and shards group consecutive
positions. All series must have the same time points and channels; the series
fields of each position are stored in the `positions` attribute.

```python
convert.convert_folder_to_zarr("path/to/tiffs", "path/to/output",
                               output_prefix="experiment", group_by="time")
# -> path/to/output/experiment_Time0.zarr, experiment_Time1.zarr, ...
```

### Live conversion during an acquisition

`liveconvert` appends shards to one store per series while TIFFs are still
arriving. A JSON state file holds the configuration, array layout, converted
files and written shards, so each iteration only needs that file
(see `docs/watch_folder.ipynb`):

```python
from tiffseries2zarr import liveconvert

liveconvert.init_state("state.json", {
    "input_dir": "path/to/tiffs", "output_dir": "path/to/output",
    "timepoints_per_shard": 10,  # or "shard_size_gb": 1
})
liveconvert.process_once("state.json")  # writes every shard that has enough new files
liveconvert.run_every("state.json", interval_s=60)  # or schedule process_once with cron
```

From cron: `python -m tiffseries2zarr.liveconvert state.json`; add `--finalize`
after the acquisition to write the remaining files as a last, partial shard,
or set `"finalize_after_s"` in the config to finalize each series
automatically once no new file has appeared for that many seconds.
Without cron, `t2z watch state.json --interval-s 60` runs `run_every` (the
interval defaults to `"interval_s"` of the config). The state JSON can also be
created and inspected from the command line:

```bash
t2z state create state.json path/to/tiffs path/to/output \
    --timepoints-per-shard 10 --finalize-after-s 300 --interval-s 60
t2z state display state.json          # summary; --json prints the raw JSON
```

### Command line

The `t2z` command (or `python -m tiffseries2zarr`) exposes the conversion
functions as subcommands (`t2z --help` lists them). `t2z convert-folder` runs
`convert_folder_to_zarr`; every option maps to a `--flag`
(`t2z convert-folder --help` lists them all):

```bash
t2z convert-folder path/to/tiffs path/to/output \
    --output-prefix experiment --shard-size-gb 1 --compression zstd \
    --pattern "{well:s}_t{t}_ch{c:s}" --time-key t --channel-key c \
    --meta physical_size_x=0.65 --meta physical_size_y=0.65
```

`--meta KEY=VALUE` (repeatable) sets `metadata_overrides`, and `--no-pattern`
corresponds to `pattern=None`.

`t2z consolidate` runs `writer.consolidate_to_shards`, rewriting a
one-chunk-per-plane store (e.g. filled with `writer.insert_plane`) with large shards:

```bash
t2z consolidate planes.zarr final.zarr --shard-size-gb 1 --compression zstd
```

### Convert an explicit list of files

```python
convert.write_tiffs_to_zarr(
    ["t0.tif", "t1.tif", "t2.tif"],   # time-ordered; an entry may be a list of channel files
    output_path="out.zarr",
    shard_size_gb=0.5,
)
```

### Read the output

```python
from tiffseries2zarr import reader

reader.read_dimension("out.zarr")                 # (T, C, Y, X) or (T, C, Z, Y, X)
img, meta = reader.read_timepoint("out.zarr", 0)  # CYX array + scale, channel names/colors
plane = reader.read_single_plane("out.zarr", t=0, c=1)  # YX (or ZYX) array
```

### Synthetic test data

```python
from tiffseries2zarr import synthetic

synthetic.make_synthetic_tiffs("synthetic", n_timepoints=10, n_points=2, n_channels=3)
synthetic.make_cells3d_tiffs("cells", n_timepoints=20, n_points=3)  # requires the demo extra
synthetic.make_cells3d_tiffs("cells3d", n_timepoints=5, n_points=2, volumetric=True)  # ZCYX volumes
```

