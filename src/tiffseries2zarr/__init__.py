"""Copyright (c) 2026 Guillaume Witz. All rights reserved.

tiffseries2zarr: A packge to convert series of tiff files (fovs, time etc.) to zarr with optimized chunking and sharding
"""

from __future__ import annotations

from ._version import version as __version__

__all__ = ["__version__"]
