"""Pure-Python diagnostic threshold/bounds configuration dataclasses for ``fullpos.vertical``."""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, replace as dc_replace
from typing import Any, TypeVar, Union

_T = TypeVar(
    "_T",
    "TropopauseConfig",
    "PtypeThresholds",
    "CapeBounds",
    "CapeConfig",
    "ApacheConfig",
)
_CFG = TypeVar("_CFG", bound="_ConfigMixin")


def _check_finite_real(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, numbers.Real):
        raise ValueError(f"{name} must be a finite real number, got {val!r}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {val!r}")
    return out


def _check_real_not_inf(val: Any, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, numbers.Real):
        raise ValueError(f"{name} must be a real number, got {val!r}")
    out = float(val)
    if math.isinf(out):
        raise ValueError(f"{name} must not be infinite, got {val!r}")
    return out


def _check_pos(val: Any, name: str) -> float:
    out = _check_finite_real(val, name)
    if out <= 0.0:
        raise ValueError(f"{name} must be positive and finite, got {val}")
    return out


def _check_nonneg(val: Any, name: str) -> float:
    out = _check_finite_real(val, name)
    if out < 0.0:
        raise ValueError(f"{name} must be non-negative and finite, got {val}")
    return out


def _check_nonpos(val: Any, name: str) -> float:
    out = _check_finite_real(val, name)
    if out > 0.0:
        raise ValueError(f"{name} must be <= 0.0 and finite, got {val}")
    return out


def _check_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be a bool, got {val!r}")
    return val


def _check_int(
    val: Any,
    name: str,
    *,
    min_val: int | None = None,
    allowed: tuple[int, ...] | None = None,
) -> int:
    if isinstance(val, bool) or not isinstance(val, numbers.Integral):
        raise ValueError(f"{name} must be an integer, got {val!r}")
    out = int(val)
    if min_val is not None and out < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {out}")
    if allowed is not None and out not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {out}")
    return out


def _config_values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, numbers.Real) and isinstance(b, numbers.Real):
        fa, fb = float(a), float(b)
        if math.isnan(fa) and math.isnan(fb):
            return True
        return fa == fb
    return bool(a == b)


def resolve_config_fields(
    cfg: Any | None,
    specs: tuple[tuple[str, Any, Any, str], ...],
    *,
    config_name: str = "config",
) -> dict[str, Any]:
    """Resolve scattered legacy kwargs against an optional unified ``*Config`` object."""
    if cfg is None:
        return {out_key: legacy_val for out_key, legacy_val, _, _ in specs}
    resolved: dict[str, Any] = {}
    for out_key, legacy_val, legacy_default, cfg_attr in specs:
        cfg_val = getattr(cfg, cfg_attr)
        if not _config_values_equal(legacy_val, legacy_default) and not _config_values_equal(
            legacy_val, cfg_val
        ):
            raise ValueError(
                f"conflicting values passed for {config_name}.{cfg_attr} ({cfg_val!r}) "
                f"and {out_key} ({legacy_val!r})"
            )
        resolved[out_key] = cfg_val
    return resolved


class _ConfigMixin:
    """Shared mapping/replace/dict helpers for pure-Python frozen configuration dataclasses."""

    __slots__ = ()

    @classmethod
    def from_mapping(cls: type[_CFG], mapping: Mapping[str, Any]) -> _CFG:
        """Construct and validate an instance from a mapping of field overrides."""
        if not isinstance(mapping, Mapping):
            raise TypeError(
                f"{cls.__name__}.from_mapping expects a mapping, got {type(mapping).__name__!r}"
            )
        valid_fields = {f.name for f in fields(cls)}  # type: ignore[arg-type]
        unknown = set(mapping) - valid_fields
        if unknown:
            raise ValueError(f"Unknown {cls.__name__} field(s): {sorted(unknown)}")
        return cls(**dict(mapping))

    def replace(self: _CFG, /, **changes: Any) -> _CFG:
        """Return a copy of this configuration with selected fields replaced."""
        return dc_replace(self, **changes)  # type: ignore[type-var]

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary representation matching native Rust fields."""
        return asdict(self)  # type: ignore[call-overload]


@dataclass(frozen=True, slots=True)
class TropopauseConfig(_ConfigMixin):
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
        _check_finite_real(self.wmo_p_max_pa, "TropopauseConfig.wmo_p_max_pa")
        if self.wmo_p_max_pa <= self.wmo_p_min_pa:
            raise ValueError(
                f"TropopauseConfig.wmo_p_max_pa ({self.wmo_p_max_pa}) must be finite and > wmo_p_min_pa ({self.wmo_p_min_pa})"
            )
        _check_pos(self.wmo_check_depth_m, "TropopauseConfig.wmo_check_depth_m")
        _check_pos(self.troplev_n2_threshold, "TropopauseConfig.troplev_n2_threshold")
        _check_pos(self.troplev_p_min_pa, "TropopauseConfig.troplev_p_min_pa")
        _check_finite_real(self.troplev_p_max_pa, "TropopauseConfig.troplev_p_max_pa")
        if self.troplev_p_max_pa <= self.troplev_p_min_pa:
            raise ValueError(
                f"TropopauseConfig.troplev_p_max_pa ({self.troplev_p_max_pa}) must be finite and > troplev_p_min_pa ({self.troplev_p_min_pa})"
            )
        _check_nonneg(self.troplev_q_min, "TropopauseConfig.troplev_q_min")
        _check_nonneg(self.troplev_q_lower, "TropopauseConfig.troplev_q_lower")
        _check_pos(self.troplev_layer_depth_m, "TropopauseConfig.troplev_layer_depth_m")


@dataclass(frozen=True, slots=True)
class PtypeThresholds(_ConfigMixin):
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


@dataclass(frozen=True, slots=True)
class CapeBounds(_ConfigMixin):
    """Numerical and physical guard bounds for OpenIFS ``FPCINCAPE`` / ``FPCICA`` parcel ascent."""

    t_min: float = 150.0
    t_max: float = 400.0
    q_min: float = 1.0e-7
    q_max: float = 1.0 - 1.0e-7
    min_deriv: float = 1000.0

    def __post_init__(self) -> None:
        _check_pos(self.t_min, "CapeBounds.t_min")
        _check_finite_real(self.t_max, "CapeBounds.t_max")
        if self.t_max <= self.t_min:
            raise ValueError(
                f"CapeBounds.t_max ({self.t_max}) must be finite and > t_min ({self.t_min})"
            )
        _check_finite_real(self.q_min, "CapeBounds.q_min")
        if self.q_min <= 0.0 or self.q_min >= 0.5:
            raise ValueError(f"CapeBounds.q_min must be in (0.0, 0.5), got {self.q_min}")
        _check_finite_real(self.q_max, "CapeBounds.q_max")
        if self.q_max <= self.q_min or self.q_max > 1.0:
            raise ValueError(
                f"CapeBounds.q_max ({self.q_max}) must be in (q_min={self.q_min}, 1.0]"
            )
        _check_pos(self.min_deriv, "CapeBounds.min_deriv")


@dataclass(frozen=True, slots=True)
class CapeConfig(_ConfigMixin):
    """Unified configuration for OpenIFS CY49R1 ``FPCICA`` / ``FPCINCAPE`` parcel ascent."""

    cape_type: int = 2
    ldmul: bool = True
    pentra: float = 0.0
    pmldep: float = 5000.0
    ncapeiter: int = 5
    ntcvim: int = 1
    gcapepsd: float = 0.65
    ncapepsd: int | None = None
    ladae: bool = False
    gcapemin: float = 1.0
    gcinmax: float = 0.0
    gmiscinv: float = 0.0
    lneige: bool = True

    def __post_init__(self) -> None:
        _check_int(self.cape_type, "CapeConfig.cape_type", allowed=(1, 2, 3, 5, 6))
        _check_bool(self.ldmul, "CapeConfig.ldmul")
        _check_nonneg(self.pentra, "CapeConfig.pentra")
        _check_nonneg(self.pmldep, "CapeConfig.pmldep")
        _check_int(self.ncapeiter, "CapeConfig.ncapeiter", min_val=1)
        _check_int(self.ntcvim, "CapeConfig.ntcvim", min_val=1)
        gcapepsd = _check_nonneg(self.gcapepsd, "CapeConfig.gcapepsd")
        if gcapepsd > 1.0:
            raise ValueError(f"CapeConfig.gcapepsd must be in [0.0, 1.0], got {self.gcapepsd}")
        if self.ncapepsd is not None:
            _check_int(self.ncapepsd, "CapeConfig.ncapepsd", min_val=1)
        _check_bool(self.ladae, "CapeConfig.ladae")
        _check_nonneg(self.gcapemin, "CapeConfig.gcapemin")
        _check_nonpos(self.gcinmax, "CapeConfig.gcinmax")
        _check_real_not_inf(self.gmiscinv, "CapeConfig.gmiscinv")
        _check_bool(self.lneige, "CapeConfig.lneige")


@dataclass(frozen=True, slots=True)
class ApacheConfig(_ConfigMixin):
    """Configuration for OpenIFS CY49R1 ``APACHE`` coupled vertical interpolation."""

    enable_lescale: bool = False
    pdpblc: float = 0.0
    use_ctstar: bool = False

    def __post_init__(self) -> None:
        _check_bool(self.enable_lescale, "ApacheConfig.enable_lescale")
        _check_nonneg(self.pdpblc, "ApacheConfig.pdpblc")
        _check_bool(self.use_ctstar, "ApacheConfig.use_ctstar")


CapeConfigLike = Union[CapeConfig, Mapping[str, Any], str, None]
ApacheConfigLike = Union[ApacheConfig, Mapping[str, Any], str, None]

_DEFAULT_TROPOPAUSE_CONFIG = TropopauseConfig()
_DEFAULT_PTYPE_THRESHOLDS = PtypeThresholds()
_DEFAULT_CAPE_BOUNDS = CapeBounds()
_DEFAULT_CAPE_CONFIG = CapeConfig()
_DEFAULT_APACHE_CONFIG = ApacheConfig()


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
        if cls in (TropopauseConfig, PtypeThresholds, CapeBounds):
            resolved: dict[str, Any] = {}
            for k, v in value.items():
                if v is None or (isinstance(v, str) and v.strip().lower() == "auto"):
                    resolved[k] = float(getattr(default_obj, k))
                else:
                    resolved[k] = _check_finite_real(v, f"{cls.__name__}.{k}")
            return cls(**resolved)
        return cls(**dict(value))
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


def coerce_cape_config(config: CapeConfigLike) -> CapeConfig | None:
    """Normalize ``config`` into :class:`CapeConfig` or ``None``."""
    return _coerce_config_obj(config, CapeConfig, _DEFAULT_CAPE_CONFIG, name="config")


def coerce_apache_config(config: ApacheConfigLike) -> ApacheConfig | None:
    """Normalize ``config`` into :class:`ApacheConfig` or ``None``."""
    return _coerce_config_obj(config, ApacheConfig, _DEFAULT_APACHE_CONFIG, name="config")


__all__ = [
    "ApacheConfig",
    "ApacheConfigLike",
    "CapeBounds",
    "CapeConfig",
    "CapeConfigLike",
    "PtypeThresholds",
    "TropopauseConfig",
    "coerce_apache_config",
    "coerce_cape_bounds",
    "coerce_cape_config",
    "coerce_ptype_thresholds",
    "coerce_tropopause_config",
]
