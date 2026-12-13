"""PEP 562 lazy internal subpackage for ``fullpos._physics``."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

_OBJECT_EXPORTS: dict[str, tuple[str, str]] = {
    "ThermodynamicConstants": (".._vertical.constants", "ThermodynamicConstants"),
    "physics_capabilities": ("._dispatch", "physics_capabilities"),
    "preserve_coords": ("._dispatch", "preserve_coords"),
    "run_column_streamed": ("._dispatch", "run_column_streamed"),
    "run_pointwise_slabbed": ("._dispatch", "run_pointwise_slabbed"),
}

_LAZY_SUBMODULES: frozenset[str] = frozenset({"_dispatch"})

__all__ = sorted(_OBJECT_EXPORTS)

if TYPE_CHECKING:
    from .._vertical.constants import (
        ThermodynamicConstants as ThermodynamicConstants,
    )
    from ._dispatch import (
        physics_capabilities as physics_capabilities,
        preserve_coords as preserve_coords,
        run_column_streamed as run_column_streamed,
        run_pointwise_slabbed as run_pointwise_slabbed,
    )


def __getattr__(name: str) -> Any:
    target = _OBJECT_EXPORTS.get(name)
    if target is not None:
        mod_rel, attr_name = target
        value = getattr(import_module(mod_rel, __name__), attr_name)
        globals()[name] = value
        return value
    if name in _LAZY_SUBMODULES:
        mod = import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__) | set(_LAZY_SUBMODULES))
