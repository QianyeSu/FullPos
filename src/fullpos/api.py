"""Deprecated PEP 562 compatibility shim for ``fullpos.api``.

All public entrypoints live on the curated top-level ``fullpos`` package or
their canonical domain submodules (such as ``fullpos.interpolation``,
``fullpos.spectral``, ``fullpos.vertical``, and ``fullpos.physics``).
This module delegates lazily to ``fullpos`` and emits ``DeprecationWarning``
on attribute access to preserve 0.8.x compatibility until 1.0.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
import warnings

import fullpos as _fullpos

__all__: list[str] = []

if TYPE_CHECKING:
    from .interpolation.api import (
        regrid as regrid,
        regrid_values as regrid_values,
        spectral_regrid as spectral_regrid,
        spectral_regrid_values as spectral_regrid_values,
    )


def __getattr__(name: str) -> Any:
    target = _fullpos._OBJECT_EXPORTS.get(name)
    if target is not None:
        warnings.warn(
            f"Importing {name!r} from 'fullpos.api' is deprecated and will be removed in "
            f"fullpos 1.0; use 'from fullpos import {name}' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return getattr(_fullpos, name)

    deprecated_target = _fullpos._DEPRECATED_EXPORTS.get(name)
    if deprecated_target is not None:
        module_name, object_name = deprecated_target
        warnings.warn(
            f"Importing {name!r} from 'fullpos.api' is deprecated and will be removed in "
            f"fullpos 1.0; use 'from {module_name} import {object_name}' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return _fullpos._resolve_target(module_name, object_name)

    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_fullpos._OBJECT_EXPORTS))
