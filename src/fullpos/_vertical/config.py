"""Pure-Python diagnostic threshold/bounds configuration dataclasses for ``fullpos.vertical``."""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from typing import Any, TypeVar

_T = TypeVar("_T", "TropopauseConfig", "PtypeThresholds", "CapeBounds")


def _check_finite_real(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, numbers.Real):
        raise ValueError(f"{name} must be a finite real number, got {val!r}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return out


def _check_pos(val: float, name: str) -> None:
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} must be positive and finite, got {val}")


def _check_nonneg(val: float, name: str) -> None:
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} must be non-negative and finite, got {val}")


@dataclass(frozen=True, slots=True)
class TropopauseConfig:
    """Configuration thresholds for OpenIFS ``TROPLEV`` and WMO thermal tropopause diagnosis."""

    wmo_lapse_rate: float = 0.002
    wmo_p_min_pa: float = 5_000.0
    wmo_p_max_pa: float = 50_000.0
    wmo_check_depth_m: float = 2_000.0
    troplev_n2_threshold: float = 2.5e-4
    troplev_p_min_pa: float = 7_000.0
    troplev_p_max_pa: float = 50_000.0
    troplev_q_min: float = 3.0e-6
    troplev_q_lower: float = 5.0e-6
    troplev_layer_depth_m: float = 600.0

    def __post_init__(self) -> None:
        _check_finite_real(self.wmo_lapse_rate, "TropopauseConfig.wmo_lapse_rate")
        _check_pos(self.wmo_p_min_pa, "TropopauseConfig.wmo_p_min_pa")
        if not math.isfinite(self.wmo_p_max_pa) or self.wmo_p_max_pa <= self.wmo_p_min_pa:
            raise ValueError(
                f"TropopauseConfig.wmo_p_max_pa ({self.wmo_p_max_pa}) must be finite and > wmo_p_min_pa ({self.wmo_p_min_pa})"
            )
        _check_pos(self.wmo_check_depth_m, "TropopauseConfig.wmo_check_depth_m")
        _check_pos(self.troplev_n2_threshold, "TropopauseConfig.troplev_n2_threshold")
        _check_pos(self.troplev_p_min_pa, "TropopauseConfig.troplev_p_min_pa")
        if not math.isfinite(self.troplev_p_max_pa) or self.troplev_p_max_pa <= self.troplev_p_min_pa:
            raise ValueError(
                f"TropopauseConfig.troplev_p_max_pa ({self.troplev_p_max_pa}) must be finite and > troplev_p_min_pa ({self.troplev_p_min_pa})"
            )
        _check_nonneg(self.troplev_q_min, "TropopauseConfig.troplev_q_min")
        _check_nonneg(self.troplev_q_lower, "TropopauseConfig.troplev_q_lower")
        _check_pos(self.troplev_layer_depth_m, "TropopauseConfig.troplev_layer_depth_m")

    def to_dict(self) -> dict[str, float]:
        """Return a plain dictionary representation matching native Rust fields."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class PtypeThresholds:
    """Physical melting and refreezing thresholds for WMO 4.201 precipitation-type (``PTYPE``)."""

    t_melt: float = 273.15
    pa_complete_melt: float = 13.2
    t_warm_complete_offset: float = 1.0
    na_refreeze_base: float = 46.0
    na_refreeze_slope: float = 0.66
    pa_weak_nose_min: float = 2.0
    pa_weak_nose_frzr: float = 5.6
    na_weak_nose_pellets: float = 25.0
    t_sfc_rain_offset: float = 3.5
    t_sfc_sleet_offset: float = 1.5

    def __post_init__(self) -> None:
        _check_pos(self.t_melt, "PtypeThresholds.t_melt")
        _check_pos(self.pa_complete_melt, "PtypeThresholds.pa_complete_melt")
        for attr in (
            "t_warm_complete_offset",
            "na_refreeze_base",
            "na_refreeze_slope",
            "pa_weak_nose_min",
            "pa_weak_nose_frzr",
            "na_weak_nose_pellets",
            "t_sfc_rain_offset",
            "t_sfc_sleet_offset",
        ):
            _check_nonneg(getattr(self, attr), f"PtypeThresholds.{attr}")

    def to_dict(self) -> dict[str, float]:
        """Return a plain dictionary representation matching native Rust fields."""
        return asdict(self)


@dataclass(frozen=True, slots=True)
class CapeBounds:
    """Numerical and physical guard bounds for OpenIFS ``FPCINCAPE`` / ``FPCICA`` parcel ascent."""

    t_min: float = 150.0
    t_max: float = 400.0
    q_min: float = 1.0e-7
    q_max: float = 1.0 - 1.0e-7
    min_deriv: float = 1000.0

    def __post_init__(self) -> None:
        _check_pos(self.t_min, "CapeBounds.t_min")
        if not math.isfinite(self.t_max) or self.t_max <= self.t_min:
            raise ValueError(
                f"CapeBounds.t_max ({self.t_max}) must be finite and > t_min ({self.t_min})"
            )
        if not math.isfinite(self.q_min) or self.q_min <= 0.0 or self.q_min >= 0.5:
            raise ValueError(f"CapeBounds.q_min must be in (0.0, 0.5), got {self.q_min}")
        if not math.isfinite(self.q_max) or self.q_max <= self.q_min or self.q_max > 1.0:
            raise ValueError(
                f"CapeBounds.q_max ({self.q_max}) must be in (q_min={self.q_min}, 1.0]"
            )
        _check_pos(self.min_deriv, "CapeBounds.min_deriv")

    def to_dict(self) -> dict[str, float]:
        """Return a plain dictionary representation matching native Rust fields."""
        return asdict(self)


_DEFAULT_TROPOPAUSE_CONFIG = TropopauseConfig()
_DEFAULT_PTYPE_THRESHOLDS = PtypeThresholds()
_DEFAULT_CAPE_BOUNDS = CapeBounds()


def _coerce_config_obj(value: Any, cls: type[_T], default_obj: _T, *, name: str) -> _T | None:
    if value is None:
        return None
    if isinstance(value, cls):
        return value
    if isinstance(value, str):
        if value.strip().lower() == "auto":
            return default_obj
        raise ValueError(f"{name} string must be 'auto', got {value!r}")
    if isinstance(value, Mapping):
        valid_fields = {f.name for f in fields(cls)}
        unknown = set(value) - valid_fields
        if unknown:
            raise ValueError(f"Unknown {cls.__name__} field(s): {sorted(unknown)}")
        resolved: dict[str, float] = {}
        for k, v in value.items():
            if v is None or (isinstance(v, str) and v.strip().lower() == "auto"):
                resolved[k] = float(getattr(default_obj, k))
            else:
                resolved[k] = _check_finite_real(v, f"{cls.__name__}.{k}")
        return cls(**resolved)
    raise TypeError(
        f"{name} must be a {cls.__name__}, Mapping, 'auto', or None; got {type(value).__name__!r}"
    )


def coerce_tropopause_config(
    config: TropopauseConfig | Mapping[str, Any] | str | None,
) -> TropopauseConfig | None:
    """Normalize ``config`` into :class:`TropopauseConfig` or ``None``."""
    return _coerce_config_obj(
        config, TropopauseConfig, _DEFAULT_TROPOPAUSE_CONFIG, name="config"
    )


def coerce_ptype_thresholds(
    thresholds: PtypeThresholds | Mapping[str, Any] | str | None,
) -> PtypeThresholds | None:
    """Normalize ``thresholds`` into :class:`PtypeThresholds` or ``None``."""
    return _coerce_config_obj(
        thresholds, PtypeThresholds, _DEFAULT_PTYPE_THRESHOLDS, name="thresholds"
    )


def coerce_cape_bounds(
    bounds: CapeBounds | Mapping[str, Any] | str | None,
) -> CapeBounds | None:
    """Normalize ``bounds`` into :class:`CapeBounds` or ``None``."""
    return _coerce_config_obj(bounds, CapeBounds, _DEFAULT_CAPE_BOUNDS, name="bounds")


__all__ = [
    "CapeBounds",
    "PtypeThresholds",
    "TropopauseConfig",
    "coerce_cape_bounds",
    "coerce_ptype_thresholds",
    "coerce_tropopause_config",
]
