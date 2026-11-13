import zarr

def read_timepoint(zarr_path, t):
    """Return (CYX or CZYX array, metadata) for time index ``t`` of an OME-Zarr written by write_tiffs_to_zarr."""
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

def read_single_plane(zarr_path, t, c):
    """Return the YX plane (ZYX stack for volumetric stores) for time ``t`` and channel ``c``."""
    root = zarr.open_group(str(zarr_path), mode="r")
    ome = root.attrs["ome"]
    dataset = ome["multiscales"][0]["datasets"][0]
    arr = root[dataset["path"]]
    if not -arr.shape[0] <= t < arr.shape[0]:
        raise IndexError(f"time index {t} out of range for {arr.shape[0]} time points")
    if not -arr.shape[1] <= c < arr.shape[1]:
        raise IndexError(f"channel index {c} out of range for {arr.shape[1]} channels")
    return arr[t, c, :, :]

def read_dimension(zarr_path):
    """Return the shape of the OME-Zarr array (T, C, Y, X) or (T, C, Z, Y, X)."""
    root = zarr.open_group(str(zarr_path), mode="r")
    ome = root.attrs["ome"]
    dataset = ome["multiscales"][0]["datasets"][0]
    arr = root[dataset["path"]]
    return arr.shape