"""Zero-cost xarray type checks and deferred import helper.

Avoids eagerly importing ``xarray`` (and transitively ``pandas``) on pure-NumPy
code paths by inspecting ``sys.modules.get("xarray")`` first.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from typing import TypeGuard

    import xarray as xr


_FAST_NON_XARRAY_MODULES = frozenset({"numpy", "builtins"})
_CACHED_XR_MOD: Any = None
_CACHED_XR_DA: Any = None
_CACHED_XR_DS: Any = None
_CACHED_XR_PAIR: tuple[Any, Any] | None = None
_SUPPRESS_AUTO_REGISTER: bool = False


def is_dask_array(obj: Any) -> bool:
    """Return ``True`` if ``obj`` is a Dask array without eagerly importing ``dask``."""
    if type(obj).__module__ in _FAST_NON_XARRAY_MODULES:
        return False
    da_mod = sys.modules.get("dask.array")
    if da_mod is not None and isinstance(obj, da_mod.Array):
        return True
    return (
        hasattr(obj, "dask")
        and hasattr(obj, "chunks")
        and callable(getattr(obj, "map_blocks", None))
    )


def lazy_chunks(obj: Any) -> tuple[tuple[int, ...], ...] | None:
    """Return Dask chunk tuple for ``obj`` without triggering eager ``dask`` imports."""
    if obj is None or type(obj).__module__ in _FAST_NON_XARRAY_MODULES:
        return None
    if is_dataarray(obj):
        data = getattr(obj, "data", None)
        if type(data).__module__ in _FAST_NON_XARRAY_MODULES:
            return None
        if data is not None and is_dask_array(data):
            chunks: tuple[tuple[int, ...], ...] | None = data.chunks
            return chunks
        if "dask" not in sys.modules:
            return None
        xr_chunks: tuple[tuple[int, ...], ...] | None = getattr(obj, "chunks", None)
        return xr_chunks
    if is_dask_array(obj):
        da_chunks: tuple[tuple[int, ...], ...] | None = obj.chunks
        return da_chunks
    non_xr_chunks: tuple[tuple[int, ...], ...] | None = getattr(obj, "chunks", None)
    return non_xr_chunks


def is_dask_xarray(obj: Any) -> bool:
    """Return ``True`` if an xarray object holds Dask-backed data."""
    if is_dataarray(obj):
        data = getattr(obj, "data", None)
        if is_dask_array(data):
            return True
        if type(data).__module__ in _FAST_NON_XARRAY_MODULES or "dask" not in sys.modules:
            return False
        return getattr(obj, "chunks", None) is not None
    if is_dataset(obj):
        return any(is_dask_xarray(da) for da in obj.data_vars.values())
    return False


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
        pair = (da, ds)
        _CACHED_XR_MOD = xr
        _CACHED_XR_DA = da
        _CACHED_XR_DS = ds
        _CACHED_XR_PAIR = pair
        return da, ds, pair
    assert _CACHED_XR_PAIR is not None
    return _CACHED_XR_DA, _CACHED_XR_DS, _CACHED_XR_PAIR


def is_dataarray(obj: Any) -> TypeGuard[xr.DataArray]:
    """Return ``True`` if ``obj`` is an ``xarray.DataArray`` without importing ``xarray``."""
    if type(obj).__module__ in _FAST_NON_XARRAY_MODULES:
        return False
    types = _xarray_types()
    return types is not None and isinstance(obj, types[0])


def is_dataset(obj: Any) -> TypeGuard[xr.Dataset]:
    """Return ``True`` if ``obj`` is an ``xarray.Dataset`` without importing ``xarray``."""
    if type(obj).__module__ in _FAST_NON_XARRAY_MODULES:
        return False
    types = _xarray_types()
    return types is not None and isinstance(obj, types[1])


def is_xarray(obj: Any) -> TypeGuard[xr.DataArray | xr.Dataset]:
    """Return ``True`` if ``obj`` is an ``xarray.DataArray`` or ``Dataset`` without importing ``xarray``."""
    if type(obj).__module__ in _FAST_NON_XARRAY_MODULES:
        return False
    types = _xarray_types()
    return types is not None and isinstance(obj, types[2])


def import_xarray() -> Any:
    """Import and return ``xarray`` on demand."""
    import xarray as xr

    return xr


def register_xarray_accessor(name: str = "fp", *, force: bool = False) -> None:
    """Register FullPos ``.fp`` accessors on ``xarray.DataArray`` and ``xarray.Dataset``.

    This function is idempotent: calling it multiple times when ``name`` already
    points to FullPos's accessor classes returns cleanly without emitting
    xarray's ``AccessorRegistrationWarning``.

    Parameters
    ----------
    name:
        Attribute name under which to expose the accessors (default ``"fp"``).
    force:
        If ``True``, override an existing non-FullPos attribute or accessor
        registered under ``name``. When ``False`` (default), colliding with an
        unrelated attribute raises ``ValueError``.
    """
    if not isinstance(name, str) or not name or not name.isidentifier():
        raise ValueError(f"accessor name must be a valid Python identifier, got {name!r}")

    import warnings

    xr = import_xarray()

    global _SUPPRESS_AUTO_REGISTER
    prev_suppress = _SUPPRESS_AUTO_REGISTER
    _SUPPRESS_AUTO_REGISTER = True
    try:
        from .xarray_accessor import FullposDataArrayAccessor, FullposDatasetAccessor
    finally:
        _SUPPRESS_AUTO_REGISTER = prev_suppress

    targets = (
        (xr.DataArray, xr.register_dataarray_accessor, FullposDataArrayAccessor),
        (xr.Dataset, xr.register_dataset_accessor, FullposDatasetAccessor),
    )
    if not force:
        for xr_cls, _, accessor_cls in targets:
            existing = getattr(xr_cls, name, None)
            if existing is not None and existing is not accessor_cls:
                raise ValueError(
                    f"attribute {name!r} is already registered on xarray.{xr_cls.__name__}; "
                    "pass force=True to override"
                )

    warning_cls: type[Warning]
    try:
        from xarray.core.extensions import AccessorRegistrationWarning

        warning_cls = AccessorRegistrationWarning
    except ImportError:  # pragma: no cover - defensive fallback across xarray versions
        warning_cls = UserWarning

    for xr_cls, register_fn, accessor_cls in targets:
        existing = getattr(xr_cls, name, None)
        if existing is accessor_cls:
            continue
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=warning_cls)
            register_fn(name)(accessor_cls)


__all__ = [
    "import_xarray",
    "is_dataarray",
    "is_dataset",
    "is_xarray",
    "lazy_chunks",
    "register_xarray_accessor",
]
