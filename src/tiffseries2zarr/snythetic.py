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