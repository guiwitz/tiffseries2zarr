import numpy as np
from pathlib import Path
import tifffile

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


def make_cells3d_tiffs(
    output_dir,
    n_timepoints=5,
    n_points=1,
    n_channels=2,
    pixel_size_um=0.26,
    channel_names=None,
    volumetric=False,
    n_z=None,
    z_step_um=0.29,
):
    """
    Write OME-TIFFs named TimeXXXX_PointYYYY.tiff from skimage's cells3d.

    - ``volumetric=False``: CYX files, the Z planes of cells3d are used as time
      points (cycled if more are requested).
    - ``volumetric=True``: ZCYX files holding the cells3d volume (first ``n_z``
      planes, all if None); the same volume is saved for every time point and
      position, with a z step of ``z_step_um``.

    Channels are cycled if more than the 2 source channels are requested.
    """
    # Optional dependency (demo group); cells3d also needs pooch to download.
    try:
        from skimage.data import cells3d
        cells = cells3d()  # (Z, C, Y, X) = (60, 2, 256, 256), uint16
    except ImportError as e:
        raise ImportError("skimage and pooch are required for make_cells3d_tiffs") from e


    src_t, src_c = cells.shape[:2]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if channel_names is None:
        base = ["membrane", "nuclei"]
        channel_names = [
            base[c % src_c] if c < src_c else f"{base[c % src_c]} {c // src_c}"
            for c in range(n_channels)
        ]
    if len(channel_names) != n_channels:
        raise ValueError("channel_names must have length n_channels")

    metadata = {
        "axes": "ZCYX" if volumetric else "CYX",
        "PhysicalSizeX": pixel_size_um,
        "PhysicalSizeXUnit": "µm",
        "PhysicalSizeY": pixel_size_um,
        "PhysicalSizeYUnit": "µm",
        "Channel": {"Name": list(channel_names)},
    }
    if volumetric:
        metadata.update({"PhysicalSizeZ": z_step_um, "PhysicalSizeZUnit": "µm"})

    channel_idx = np.arange(n_channels) % src_c
    if volumetric:
        volume = cells[:n_z][:, channel_idx]
    paths = []
    for p in range(n_points):
        for t in range(n_timepoints):
            data = volume if volumetric else cells[t % src_t, channel_idx]
            path = output_dir / f"Time{t:04d}_Point{p:04d}.tiff"
            tifffile.imwrite(path, data, kind="ome", photometric="minisblack", metadata=metadata)
            paths.append(path)
    return paths