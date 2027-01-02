"""Private ``None``-safe option coercion helpers for mapping lookups.

Centralizes ``None``-as-default extraction across Python wrapper modules so
explicit ``None`` entries match omitted-key defaults and the Rust ``Option<T>``
contract without altering validation errors for non-``None`` invalid values.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def get_opt_str(mapping: Mapping[str, Any], key: str, default: str) -> str:
    """Return ``str(mapping[key])`` or ``default`` when the key is missing or ``None``."""
    val = mapping.get(key)
    return default if val is None else str(val)


def get_opt_int(mapping: Mapping[str, Any], key: str, default: int) -> int:
    """Return ``int(mapping[key])`` or ``default`` when the key is missing or ``None``."""
    val = mapping.get(key)
    return default if val is None else int(val)


def get_opt_float(
    mapping: Mapping[str, Any],
    key: str,
    default: float,
    *,
    reject_bool: bool = False,
    name: str | None = None,
) -> float:
    """Return ``float(mapping[key])`` or ``default`` when the key is missing or ``None``.

    When ``reject_bool=True``, ``bool`` values raise ``TypeError`` instead of
    coercing to ``0.0`` or ``1.0``.
    """
    val = mapping.get(key)
    if val is None:
        return default
    if reject_bool and isinstance(val, bool):
        label = key if name is None else name
        raise TypeError(f"{label} must be float, not bool")
    return float(val)


def get_opt_bool(mapping: Mapping[str, Any], key: str, default: bool) -> bool:
    """Return ``bool(mapping[key])`` or ``default`` when the key is missing or ``None``."""
    val = mapping.get(key)
    return default if val is None else bool(val)
