"""Thermodynamic constant bundle helpers and lazy re-export for ``fullpos._vertical``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Union

if TYPE_CHECKING:
    from .._fullpos_rs import ThermodynamicConstants as ThermodynamicConstants

ThermodynamicConstantsLike = Union["ThermodynamicConstants", Mapping[str, float], None]

_DEFAULT_GRAVITY = 9.80665

__all__ = [
    "ThermodynamicConstants",
    "ThermodynamicConstantsLike",
    "coerce_constants",
    "config_history_tag",
    "constants_history_tag",
    "format_history_with_configs",
    "format_history_with_constants",
    "gravity_for_constants",
]


def __getattr__(name: str) -> Any:
    if name == "ThermodynamicConstants":
        from .._fullpos_rs import ThermodynamicConstants

        globals()["ThermodynamicConstants"] = ThermodynamicConstants
        return ThermodynamicConstants
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def coerce_constants(
    constants: ThermodynamicConstantsLike,
) -> ThermodynamicConstants | None:
    """Normalize ``constants`` to a validated native bundle or ``None`` for defaults.

    Returns ``None`` when ``constants`` is ``None`` or matches OpenIFS CY49R1
    ``YOMCST`` defaults bit-for-bit so callers stay on the zero-regression fast path.
    """
    if constants is None:
        return None
    from .._fullpos_rs import ThermodynamicConstants as _NativeThermodynamicConstants

    if isinstance(constants, _NativeThermodynamicConstants):
        return None if constants.is_default else constants
    if isinstance(constants, Mapping):
        resolved = _NativeThermodynamicConstants.from_mapping(constants)
        return None if resolved.is_default else resolved
    raise TypeError(
        "constants must be a ThermodynamicConstants instance, a mapping of constant overrides, "
        f"or None; got {type(constants).__name__!r}"
    )


def constants_history_tag(constants: ThermodynamicConstants | None) -> str | None:
    """Format active non-default constant overrides for CF ``history`` provenance."""
    if constants is None or constants.is_default:
        return None
    overrides = constants.overrides()
    if not overrides:
        return None
    items = ", ".join(
        f"{name}={float(value):.12g}" for name, value in overrides.items()
    )
    return f"constants({items})"


def config_history_tag(label: str, config: Any) -> str | None:
    """Format non-default overrides of a config dataclass for CF ``history`` provenance."""
    if config is None:
        return None
    default = type(config)()
    parts: list[str] = []
    for k, val in config.to_dict().items():
        def_val = getattr(default, k)
        if val != def_val:
            if isinstance(val, (bool, int)) or val is None:
                parts.append(f"{k}={val}")
            elif isinstance(val, float):
                parts.append(f"{k}={val:.12g}")
            else:
                parts.append(f"{k}={val!r}")
    if not parts:
        return None
    return f"{label}({', '.join(parts)})"


def format_history_with_constants(
    base_entry: str,
    constants: ThermodynamicConstants | None,
) -> str:
    """Append an override summary to a CF ``history`` entry only when overrides are active."""
    tag = constants_history_tag(constants)
    if tag is None:
        return base_entry
    return f"{base_entry} {tag}"


def format_history_with_configs(
    base_entry: str,
    constants: ThermodynamicConstants | None,
    *configs: tuple[str, Any],
) -> str:
    """Append constant and config override summaries to a CF ``history`` entry."""
    msg = format_history_with_constants(base_entry, constants)
    for label, cfg in configs:
        tag = config_history_tag(label, cfg)
        if tag is not None:
            msg = f"{msg} {tag}"
    return msg


def gravity_for_constants(constants: ThermodynamicConstants | None) -> float:
    """Return gravitational acceleration [m s-2] matching the active constant bundle."""
    if constants is None:
        return _DEFAULT_GRAVITY
    return float(constants.g)
