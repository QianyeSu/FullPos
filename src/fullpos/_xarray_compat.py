"""Zero-cost xarray type checks and deferred import helper.

Avoids eagerly importing ``xarray`` (and transitively ``pandas``) on pure-NumPy
code paths by inspecting ``sys.modules.get("xarray")`` first.
"""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable, Sequence
from importlib.abc import Loader, MetaPathFinder
from importlib.machinery import ModuleSpec
from types import ModuleType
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
_ACCESSOR_HOOK_LOCK = threading.Lock()
_ACTIVE_ACCESSOR_HOOK: _AccessorImportHook | None = None


def _has_accessor_targets(mod: Any) -> bool:
    """Return ``True`` when ``mod`` exposes both ``DataArray`` and ``Dataset``."""
    return mod is not None and hasattr(mod, "DataArray") and hasattr(mod, "Dataset")


class _PostExecLoader(Loader):
    """Thin loader proxy that invokes a callback after ``exec_module`` succeeds."""

    def __init__(self, loader: Any, callback: Callable[[], None]) -> None:
        self._loader = loader
        self._callback = callback

    def create_module(self, spec: ModuleSpec) -> ModuleType | None:
        create_module = getattr(self._loader, "create_module", None)
        if callable(create_module):
            result: ModuleType | None = create_module(spec)
            return result
        return None

    def exec_module(self, module: ModuleType) -> None:
        spec = getattr(module, "__spec__", None)
        try:
            self._loader.exec_module(module)
        finally:
            if spec is not None and getattr(spec, "loader", None) is self:
                spec.loader = self._loader
            if getattr(module, "__loader__", None) is self:
                module.__loader__ = self._loader
        self._callback()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._loader, name)


class _AccessorImportHook(MetaPathFinder):
    """Meta-path finder that auto-registers ``.fp`` once ``xarray`` finishes executing."""

    def _on_module_exec(self) -> None:
        _remove_accessor_hook(self)
        _try_auto_register_accessor()

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: ModuleType | None = None,
    ) -> ModuleSpec | None:
        if fullname != "xarray" or path is not None:
            return None
        meta_path = list(sys.meta_path)
        try:
            start = meta_path.index(self) + 1
        except ValueError:
            return None
        spec: ModuleSpec | None = None
        for finder in meta_path[start:]:
            if isinstance(finder, _AccessorImportHook):
                continue
            finder_find_spec = getattr(finder, "find_spec", None)
            if finder_find_spec is None:
                continue
            spec = finder_find_spec(fullname, path, target)
            if spec is not None:
                break
        if spec is not None and spec.loader is not None:
            if callable(getattr(spec.loader, "exec_module", None)):
                spec.loader = _PostExecLoader(spec.loader, self._on_module_exec)
        return spec


def _remove_accessor_hook(hook: _AccessorImportHook | None = None) -> None:
    """Remove the specified (or active) auto-registration meta-path hook."""
    global _ACTIVE_ACCESSOR_HOOK
    with _ACCESSOR_HOOK_LOCK:
        target = _ACTIVE_ACCESSOR_HOOK if hook is None else hook
        if target is None:
            return
        if _ACTIVE_ACCESSOR_HOOK is target:
            _ACTIVE_ACCESSOR_HOOK = None
        try:
            sys.meta_path.remove(target)
        except ValueError:
            pass


def _try_auto_register_accessor() -> None:
    """Best-effort auto-registration of ``.fp`` without crashing on missing or colliding targets."""
    if sys.is_finalizing():
        return
    if not _has_accessor_targets(sys.modules.get("xarray")):
        return
    try:
        register_xarray_accessor()
    except (ImportError, ValueError):
        pass


def _install_accessor_hook() -> None:
    """Register ``.fp`` immediately if ``xarray`` is ready, else install a one-shot hook."""
    global _ACTIVE_ACCESSOR_HOOK
    if _has_accessor_targets(sys.modules.get("xarray")):
        _remove_accessor_hook()
        _try_auto_register_accessor()
        return
    ready = False
    with _ACCESSOR_HOOK_LOCK:
        if _has_accessor_targets(sys.modules.get("xarray")):
            hook = _ACTIVE_ACCESSOR_HOOK
            _ACTIVE_ACCESSOR_HOOK = None
            if hook is not None:
                try:
                    sys.meta_path.remove(hook)
                except ValueError:
                    pass
            ready = True
        elif (
            _ACTIVE_ACCESSOR_HOOK is None or _ACTIVE_ACCESSOR_HOOK not in sys.meta_path
        ):
            hook = _AccessorImportHook()
            _ACTIVE_ACCESSOR_HOOK = hook
            sys.meta_path.insert(0, hook)
    if ready:
        _try_auto_register_accessor()


def is_dask_array(obj: Any) -> bool:
    """Return ``True`` if ``obj`` is a Dask array without eagerly importing ``dask``."""
    if obj is None:
        return False
    mod = type(obj).__module__
    if mod in _FAST_NON_XARRAY_MODULES:
        return False
    if mod == "pint" or mod.startswith("pint."):
        return False
    da_mod = sys.modules.get("dask.array")
    if da_mod is not None and isinstance(obj, da_mod.Array):
        return True
    pint_mod = sys.modules.get("pint")
    if pint_mod is not None:
        qty_cls = getattr(pint_mod, "Quantity", None)
        if qty_cls is not None and isinstance(obj, qty_cls):
            return False
    if (
        hasattr(obj, "_REGISTRY")
        and hasattr(obj, "magnitude")
        and hasattr(obj, "units")
    ):
        return False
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
        if (
            type(data).__module__ in _FAST_NON_XARRAY_MODULES
            or "dask" not in sys.modules
        ):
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
        raise ValueError(
            f"accessor name must be a valid Python identifier, got {name!r}"
        )

    _remove_accessor_hook()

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
