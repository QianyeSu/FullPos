"""Shared deprecation shims and legacy-keyword resolution helpers.

This module intentionally has zero third-party imports so ``import fullpos``
remains lightweight and lazy.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import wraps
import math
import numbers
from typing import Any, TypeVar
import warnings

_F = TypeVar("_F", bound=Callable[..., Any])
_UNSET: Any = object()


def warn_deprecated_symbol(legacy_name: str, replacement_name: str, *, stacklevel: int = 2) -> None:
    """Emit a standardized :class:`DeprecationWarning` for a legacy symbol."""
    warnings.warn(
        f"'{legacy_name}' is deprecated and will be removed in a future release; "
        f"use '{replacement_name}' instead.",
        DeprecationWarning,
        stacklevel=stacklevel,
    )


def warn_deprecated_kwarg(
    legacy_name: str,
    replacement_name: str,
    *,
    owner: str | None = None,
    stacklevel: int = 3,
) -> None:
    """Emit a standardized :class:`DeprecationWarning` for a legacy keyword argument."""
    prefix = f"{owner}: " if owner else ""
    warnings.warn(
        f"{prefix}keyword '{legacy_name}' is deprecated and will be removed in a future release; "
        f"use '{replacement_name}' instead.",
        DeprecationWarning,
        stacklevel=stacklevel,
    )


def make_deprecated_alias(
    target_fn: _F,
    legacy_name: str,
    replacement_name: str,
) -> _F:
    """Wrap *target_fn* in a deprecation shim that emits ``DeprecationWarning`` on call."""

    @wraps(target_fn)
    def _deprecated_wrapper(*args: Any, **kwargs: Any) -> Any:
        warn_deprecated_symbol(legacy_name, replacement_name, stacklevel=2)
        return target_fn(*args, **kwargs)

    _deprecated_wrapper.__name__ = legacy_name
    _deprecated_wrapper.__qualname__ = legacy_name
    _deprecated_wrapper.__doc__ = (
        f"Deprecated alias for :func:`{replacement_name}`.\n\n"
        f".. deprecated::\n"
        f"   Use :func:`{replacement_name}` instead."
    )
    return _deprecated_wrapper  # type: ignore[return-value]


def _values_equal(a: Any, b: Any) -> bool:
    if a is b:
        return True
    if a is None or b is None:
        return False
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, numbers.Real) and isinstance(b, numbers.Real):
        fa, fb = float(a), float(b)
        if math.isnan(fa) and math.isnan(fb):
            return True
        return fa == fb
    try:
        eq = a == b
        if isinstance(eq, bool):
            return eq
        return bool(eq)
    except (ValueError, TypeError):
        return False


def resolve_legacy_kwarg(
    plain_val: Any,
    legacy_val: Any,
    *,
    plain_name: str,
    legacy_name: str,
    default: Any = _UNSET,
    owner: str | None = None,
    stacklevel: int = 3,
) -> Any:
    """Resolve a plain-English keyword against a deprecated legacy keyword.

    Both *plain_val* and *legacy_val* should default to ``None`` (or ``_UNSET``)
    in the caller signature. When *legacy_val* is provided, emits
    :class:`DeprecationWarning`. Raises :class:`ValueError` if both are supplied
    with conflicting values.
    """
    plain_provided = plain_val is not None and plain_val is not _UNSET
    legacy_provided = legacy_val is not None and legacy_val is not _UNSET
    if legacy_provided:
        warn_deprecated_kwarg(legacy_name, plain_name, owner=owner, stacklevel=stacklevel)
    if plain_provided and legacy_provided:
        if not _values_equal(plain_val, legacy_val):
            raise ValueError(
                f"conflicting values passed for {plain_name} ({plain_val!r}) "
                f"and {legacy_name} ({legacy_val!r})"
            )
        return plain_val
    if plain_provided:
        return plain_val
    if legacy_provided:
        return legacy_val
    if default is not _UNSET:
        return default
    raise TypeError(f"missing required keyword argument: {plain_name!r}")


def resolve_alias_mapping(
    raw: Mapping[str, Any],
    alias_to_plain: Mapping[str, str],
    *,
    cls_name: str,
    stacklevel: int = 3,
) -> dict[str, Any]:
    """Translate deprecated legacy keys in *raw* to plain-English keys.

    Emits :class:`DeprecationWarning` for each legacy key and raises
    :class:`ValueError` if both a legacy key and its plain-English counterpart
    are supplied with conflicting values.
    """
    resolved: dict[str, Any] = {}
    legacy_seen: dict[str, tuple[str, Any]] = {}
    for key, val in raw.items():
        if key in alias_to_plain:
            plain_key = alias_to_plain[key]
            warn_deprecated_kwarg(key, plain_key, owner=cls_name, stacklevel=stacklevel)
            if plain_key in resolved:
                if not _values_equal(resolved[plain_key], val):
                    raise ValueError(
                        f"conflicting values passed for {cls_name}.{plain_key} "
                        f"({resolved[plain_key]!r}) and {cls_name}.{key} ({val!r})"
                    )
            else:
                legacy_seen[plain_key] = (key, val)
                resolved[plain_key] = val
        else:
            if key in legacy_seen:
                old_key, old_val = legacy_seen[key]
                if not _values_equal(val, old_val):
                    raise ValueError(
                        f"conflicting values passed for {cls_name}.{key} ({val!r}) "
                        f"and {cls_name}.{old_key} ({old_val!r})"
                    )
            resolved[key] = val
    return resolved


__all__ = [
    "make_deprecated_alias",
    "resolve_alias_mapping",
    "resolve_legacy_kwarg",
    "warn_deprecated_kwarg",
    "warn_deprecated_symbol",
]
