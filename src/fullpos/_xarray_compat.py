"""Zero-cost xarray type checks and deferred import helper.

Avoids eagerly importing ``xarray`` (and transitively ``pandas``) on pure-NumPy
code paths by inspecting ``sys.modules.get("xarray")`` first.
"""

from __future__ import annotations

import sys
from typing import Any


_FAST_NON_XARRAY_MODULES = frozenset({"numpy", "builtins"})
_CACHED_XR_MOD: Any = None
_CACHED_XR_DA: Any = None
_CACHED_XR_DS: Any = None
_CACHED_XR_PAIR: tuple[Any, Any] | None = None


def _loaded_xarray() -> Any:
    return sys.modules.get("xarray")


def _xarray_types() -> tuple[Any, Any, tuple[Any, Any]] | None:
    global _CACHED_XR_MOD, _CACHED_XR_DA, _CACHED_XR_DS, _CACHED_XR_PAIR
    xr = sys.modules.get("xarray")
    if xr is None:
        return None
    if xr is not _CACHED_XR_MOD:
        da = xr.DataArray
        ds = xr.Dataset
        _CACHED_XR_MOD = xr
        _CACHED_XR_DA = da
        _CACHED_XR_DS = ds
        _CACHED_XR_PAIR = (da, ds)
    return _CACHED_XR_DA, _CACHED_XR_DS, _CACHED_XR_PAIR


def is_dataarray(obj: Any) -> bool:
    """Return ``True`` if ``obj`` is an ``xarray.DataArray`` without importing ``xarray``."""
    if type(obj).__module__ in _FAST_NON_XARRAY_MODULES:
        return False
    types = _xarray_types()
    return types is not None and isinstance(obj, types[0])


def is_dataset(obj: Any) -> bool:
    """Return ``True`` if ``obj`` is an ``xarray.Dataset`` without importing ``xarray``."""
    if type(obj).__module__ in _FAST_NON_XARRAY_MODULES:
        return False
    types = _xarray_types()
    return types is not None and isinstance(obj, types[1])


def is_xarray(obj: Any) -> bool:
    """Return ``True`` if ``obj`` is an ``xarray.DataArray`` or ``Dataset`` without importing ``xarray``."""
    if type(obj).__module__ in _FAST_NON_XARRAY_MODULES:
        return False
    types = _xarray_types()
    return types is not None and isinstance(obj, types[2])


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
