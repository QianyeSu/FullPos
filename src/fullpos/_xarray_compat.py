"""Zero-cost xarray type checks and deferred import helper.

Avoids eagerly importing ``xarray`` (and transitively ``pandas``) on pure-NumPy
code paths by inspecting ``sys.modules.get("xarray")`` first.
"""

from __future__ import annotations

import sys
from typing import Any


def _loaded_xarray() -> Any:
    return sys.modules.get("xarray")


def is_dataarray(obj: Any) -> bool:
    """Return ``True`` if ``obj`` is an ``xarray.DataArray`` without importing ``xarray``."""
    xr = _loaded_xarray()
    return xr is not None and isinstance(obj, xr.DataArray)


def is_dataset(obj: Any) -> bool:
    """Return ``True`` if ``obj`` is an ``xarray.Dataset`` without importing ``xarray``."""
    xr = _loaded_xarray()
    return xr is not None and isinstance(obj, xr.Dataset)


def is_xarray(obj: Any) -> bool:
    """Return ``True`` if ``obj`` is an ``xarray.DataArray`` or ``Dataset`` without importing ``xarray``."""
    xr = _loaded_xarray()
    return xr is not None and isinstance(obj, (xr.DataArray, xr.Dataset))


def import_xarray() -> Any:
    """Import and return ``xarray`` on demand."""
    import xarray as xr

    return xr


__all__ = [
    "import_xarray",
    "is_dataarray",
    "is_dataset",
    "is_xarray",
]
