import shutil
from pathlib import Path

import dask.array as da
import numpy as np
import zarr
import ome_zarr.writer

from .convert import _make_compressors, _timepoints_per_shard


def open_ome_zarr(
    zarr_path,
    shape=None,
    dtype=None,
    scale=None,
    axes_units=None,
    compressors="auto",
):
    """Open (or create) a single-scale OME-Zarr with dimensions (T, Y, X).

    The array is unsharded and chunked with one chunk per image plane, i.e.
    chunks of shape ``(1, Y, X)``, so each plane can be written independently.

    Parameters
    ----------
    zarr_path : str or Path
        Location of the OME-Zarr store.
    shape : tuple of int, optional
        ``(T, Y, X)`` shape. Required when the store does not exist yet.
        ``T`` must be >= 1; it can be grown later by :func:`insert_plane`.
    dtype : numpy dtype, optional
        Pixel dtype. Required when the store does not exist yet.
    scale : dict, optional
        Physical scale per axis, e.g. ``{"t": 1.0, "y": 0.5, "x": 0.5}``.
    axes_units : dict, optional
        Units per axis, e.g. ``{"t": "second", "y": "micrometer", "x": "micrometer"}``.
    compressors : optional
        Zarr compressors passed through ome-zarr ``storage_options``.

    Returns
    -------
    zarr.Array
        The (T, Y, X) image array, opened in read/write mode.
    """
    zarr_path = Path(zarr_path)
    if zarr_path.exists():
        root = zarr.open_group(str(zarr_path), mode="r+")
        dataset = root.attrs["ome"]["multiscales"][0]["datasets"][0]
        arr = root[dataset["path"]]
        if arr.ndim != 3:
            raise ValueError(f"expected a 3D (T, Y, X) array, got shape {arr.shape}")
        return arr

    if shape is None or dtype is None:
        raise ValueError("shape and dtype are required to create a new OME-Zarr")
    if len(shape) != 3:
        raise ValueError(f"shape must be (T, Y, X), got {shape}")
    plane_chunks = (1, *shape[1:])

    # A lazy all-zero dask array with compute=False lets ome-zarr create the
    # array and the OME metadata without writing any chunk data.
    root = zarr.open_group(str(zarr_path), mode="w")
    ome_zarr.writer.write_image(
        da.zeros(shape, dtype=dtype, chunks=plane_chunks),
        root,
        scale_factors=[],
        axes="tyx",
        scale={"t": 1.0, "y": 1.0, "x": 1.0, **(scale or {})},
        axes_units=axes_units,
        storage_options={"chunks": plane_chunks, "compressors": compressors},
        name=zarr_path.stem,
        compute=False,
    )
    return root["s0"]


def insert_plane(zarr_path, plane, t):
    """Write a (Y, X) ``plane`` at time index ``t`` of a (T, Y, X) OME-Zarr.

    If ``t`` lies beyond the current number of time points, the time axis is
    extended (missing planes are left at the fill value). As there is one
    chunk per plane, only the chunk of time point ``t`` is written.

    Parameters
    ----------
    zarr_path : str, Path or zarr.Array
        OME-Zarr store (as created by :func:`open_ome_zarr`) or its image array.
    plane : array-like
        2D image of shape (Y, X).
    t : int
        Time index at which to store the plane (must be >= 0).
    """
    arr = zarr_path if isinstance(zarr_path, zarr.Array) else open_ome_zarr(zarr_path)
    plane = np.asarray(plane)
    if plane.shape != arr.shape[1:]:
        raise ValueError(f"plane shape {plane.shape} does not match array plane shape {arr.shape[1:]}")
    if t < 0:
        raise IndexError(f"time index must be >= 0, got {t}")
    if t >= arr.shape[0]:
        arr.resize((t + 1, *arr.shape[1:]))
    arr[t] = plane.astype(arr.dtype, copy=False)
    return arr


def consolidate_to_shards(
    input_path,
    output_path,
    shard_size_gb=None,
    compression="auto",
    compression_level=None,
):
    """Copy a one-chunk-per-plane OME-Zarr into a sharded OME-Zarr.

    Typically used to finalize a store filled plane by plane with
    :func:`insert_plane`. As in :func:`~tiffseries2zarr.convert.write_tiffs_to_zarr`,
    each chunk of the output is a single YX plane and shards group
    consecutive whole time points.

    Parameters
    ----------
    input_path : str or Path
        Source OME-Zarr (time must be the first axis).
    output_path : str or Path
        Destination OME-Zarr; overwritten if it exists.
    shard_size_gb : float, optional
        Approximate maximum shard size in GB (1e9 bytes). None puts all time
        points in a single shard.
    compression : str
        One of :data:`~tiffseries2zarr.convert.COMPRESSIONS`.
    compression_level : int, optional
        Codec level; None uses a per-codec default.

    Returns
    -------
    zarr.Array
        The sharded output array.
    """
    src_root = zarr.open_group(str(input_path), mode="r")
    src_ome = src_root.attrs.asdict()["ome"]
    multiscale = src_ome["multiscales"][0]
    dataset = multiscale["datasets"][0]
    src = src_root[dataset["path"]]

    n_t, frame_shape = src.shape[0], src.shape[1:]
    chunk_shape = (1,) * (src.ndim - 2) + src.shape[-2:]
    frame_bytes = int(np.prod(frame_shape)) * src.dtype.itemsize
    t_per_shard = _timepoints_per_shard(frame_bytes, n_t, shard_size_gb)
    shard_shape = (t_per_shard, *frame_shape)

    axes = multiscale["axes"]
    src_scale = next(
        ct["scale"] for ct in dataset["coordinateTransformations"] if ct["type"] == "scale"
    )
    scale = {ax["name"]: s for ax, s in zip(axes, src_scale)}
    axes_units = {ax["name"]: ax["unit"] for ax in axes if "unit" in ax}

    output_path = Path(output_path)
    if output_path.exists():
        shutil.rmtree(output_path)
    root = zarr.open_group(str(output_path), mode="w")
    ome_zarr.writer.write_multiscale(
        pyramid=[da.from_zarr(src)],
        group=root,
        axes=axes,
        scale=scale,
        axes_units=axes_units or None,
        storage_options={
            "chunks": chunk_shape,
            "shards": shard_shape,
            "compressors": _make_compressors(compression, compression_level),
        },
        name=output_path.stem,
    )
    # Carry over extra OME metadata (e.g. omero channel colors) from the source
    ome_attrs = dict(root.attrs["ome"])
    ome_attrs.update({k: v for k, v in src_ome.items() if k not in ("multiscales", "version")})
    root.attrs["ome"] = ome_attrs
    return root[root.attrs["ome"]["multiscales"][0]["datasets"][0]["path"]]
