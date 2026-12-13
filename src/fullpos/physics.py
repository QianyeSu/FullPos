"""PEP 562 lazy public facade for ``fullpos.physics``."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

_OBJECT_EXPORTS: dict[str, tuple[str, str]] = {
    "ThermodynamicConstants": ("._vertical.constants", "ThermodynamicConstants"),
    "physics_capabilities": ("._physics", "physics_capabilities"),
    "run_column_streamed": ("._physics", "run_column_streamed"),
    "run_pointwise_slabbed": ("._physics", "run_pointwise_slabbed"),
}

__all__ = sorted(_OBJECT_EXPORTS)

if TYPE_CHECKING:
    from ._physics import (
        physics_capabilities as physics_capabilities,
        run_column_streamed as run_column_streamed,
        run_pointwise_slabbed as run_pointwise_slabbed,
    )
    from ._vertical.constants import (
        ThermodynamicConstants as ThermodynamicConstants,
    )


def __getattr__(name: str) -> Any:
    target = _OBJECT_EXPORTS.get(name)
    if target is not None:
        mod_rel, attr_name = target
        value = getattr(import_module(mod_rel, __package__), attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
