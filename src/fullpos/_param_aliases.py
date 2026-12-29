"""Shared canonical parameter resolution and deprecated alias helpers.

This module intentionally imports only Python standard library modules so that
importing it preserves FullPos's PEP 562 lazy-import guarantees.
"""

from __future__ import annotations

from typing import Any, TypeVar
import warnings

_T = TypeVar("_T")

_REMOVAL_VERSION = "1.0.0"


def resolve_alias(
    canonical_value: _T | None,
    alias_value: _T | None,
    *,
    canonical_name: str,
    alias_name: str,
    func_name: str,
    stacklevel: int = 3,
) -> _T | None:
    """Resolve an optional canonical parameter and its deprecated keyword alias.

    Raises ``TypeError`` if both are provided (non-``None``). Emits a
    ``DeprecationWarning`` naming ``canonical_name`` when only the legacy alias
    is provided. Returns ``canonical_value`` silently when only the canonical
    parameter (or neither) is provided.
    """
    if canonical_value is not None and alias_value is not None:
        raise TypeError(
            f"{func_name}() got both '{canonical_name}' and deprecated alias "
            f"'{alias_name}'; pass only '{canonical_name}'"
        )
    if alias_value is not None:
        warnings.warn(
            f"{func_name}(): parameter '{alias_name}' is deprecated and will be "
            f"removed in {_REMOVAL_VERSION}; use '{canonical_name}' instead.",
            DeprecationWarning,
            stacklevel=stacklevel,
        )
        return alias_value
    return canonical_value


def resolve_required_alias(
    canonical_value: _T | None,
    alias_value: _T | None,
    *,
    canonical_name: str,
    alias_name: str,
    func_name: str,
    stacklevel: int = 3,
) -> _T:
    """Resolve a required canonical parameter and its deprecated keyword alias."""
    resolved = resolve_alias(
        canonical_value,
        alias_value,
        canonical_name=canonical_name,
        alias_name=alias_name,
        func_name=func_name,
        stacklevel=stacklevel + 1,
    )
    if resolved is None:
        raise TypeError(f"{func_name}() missing required argument: '{canonical_name}'")
    return resolved


def resolve_pair_alias(
    canonical_value: Any,
    first_alias: Any,
    second_alias: Any,
    *,
    canonical_name: str,
    first_alias_name: str,
    second_alias_name: str,
    func_name: str,
    stacklevel: int = 3,
) -> Any:
    """Resolve a tuple/mapping canonical parameter (e.g. ``hybrid_coefficients``)
    and its deprecated two-argument alias pair (e.g. ``ak`` and ``bk``).

    Raises ``ValueError`` if only one half of the alias pair is given, and
    ``TypeError`` if both ``canonical_value`` and the alias pair are given.
    """
    has_first = first_alias is not None
    has_second = second_alias is not None
    if has_first != has_second:
        raise ValueError(
            f"{func_name}(): '{first_alias_name}' and '{second_alias_name}' must "
            f"both be provided (or pass '{canonical_name}')"
        )
    if canonical_value is not None and has_first:
        raise TypeError(
            f"{func_name}() got both '{canonical_name}' and deprecated aliases "
            f"'{first_alias_name}'/'{second_alias_name}'; pass only '{canonical_name}'"
        )
    if has_first:
        warnings.warn(
            f"{func_name}(): parameters '{first_alias_name}' and '{second_alias_name}' "
            f"are deprecated and will be removed in {_REMOVAL_VERSION}; "
            f"use '{canonical_name}' instead.",
            DeprecationWarning,
            stacklevel=stacklevel,
        )
        return (first_alias, second_alias)
    return canonical_value


def require_arg(value: _T | None, *, name: str, func_name: str) -> _T:
    """Validate that a required argument (defaulted to ``None`` for alias ergonomics) was passed."""
    if value is None:
        raise TypeError(f"{func_name}() missing required argument: '{name}'")
    return value
