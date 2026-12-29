"""Pure-Python diagnostic threshold/bounds configuration dataclasses for ``fullpos.vertical``."""

from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields, replace as dc_replace
from typing import Any, ClassVar, TypeVar, Union

from .._deprecation import resolve_alias_mapping

_T = TypeVar("_T", bound="_ConfigMixin")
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
    _LEGACY_FIELD_ALIASES: ClassVar[dict[str, str]] = {}

    @classmethod
    def from_mapping(cls: type[_CFG], mapping: Mapping[str, Any]) -> _CFG:
        """Construct and validate an instance from a mapping of field overrides."""
        if not isinstance(mapping, Mapping):
            raise TypeError(
                f"{cls.__name__}.from_mapping expects a mapping, got {type(mapping).__name__!r}"
            )
        translated = (
            resolve_alias_mapping(mapping, cls._LEGACY_FIELD_ALIASES, cls_name=cls.__name__)
            if cls._LEGACY_FIELD_ALIASES
            else dict(mapping)
        )
        valid_fields = {f.name for f in fields(cls)}  # type: ignore[arg-type]
        unknown = set(translated) - valid_fields
        if unknown:
            raise ValueError(f"Unknown {cls.__name__} field(s): {sorted(unknown)}")
        return cls(**translated)

    def replace(self: _CFG, /, **changes: Any) -> _CFG:
        """Return a copy of this configuration with selected fields replaced."""
        if self._LEGACY_FIELD_ALIASES:
            changes = resolve_alias_mapping(
                changes, self._LEGACY_FIELD_ALIASES, cls_name=type(self).__name__
            )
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


_CAPE_LEGACY_ALIASES: dict[str, str] = {
    "ldmul": "use_most_unstable_mixed_layer",
    "pentra": "entrainment_rate",
    "pmldep": "mixed_layer_depth_pa",
    "ncapeiter": "max_iterations",
    "ntcvim": "buoyancy_integration_mode",
    "gcapepsd": "parcel_search_depth_fraction",
    "ncapepsd": "parcel_search_top_level",
    "ladae": "adaptive_entrainment",
    "gcapemin": "min_cape_threshold",
    "gcinmax": "max_cin_threshold",
    "gmiscinv": "missing_cin_value",
    "lneige": "include_ice_phase",
    "ladae_rh_factor": "adaptive_entrainment_rh_factor",
}


@dataclass(frozen=True, slots=True, init=False)
class CapeConfig(_ConfigMixin):
    """Unified configuration for convective parcel ascent (CAPE/CIN).

    Plain-English field names are primary; legacy OpenIFS Fortran flag names
    (``ldmul``, ``pentra``, ``pmldep``, ``ncapeiter``, ``ntcvim``, ``gcapepsd``,
    ``ncapepsd``, ``ladae``, ``gcapemin``, ``gcinmax``, ``gmiscinv``, ``lneige``,
    ``ladae_rh_factor``) remain accepted with a :class:`DeprecationWarning`.
    """

    _LEGACY_FIELD_ALIASES: ClassVar[dict[str, str]] = _CAPE_LEGACY_ALIASES

    cape_type: int = 2
    use_most_unstable_mixed_layer: bool = True
    entrainment_rate: float = 0.0
    mixed_layer_depth_pa: float = 5000.0
    max_iterations: int = 5
    buoyancy_integration_mode: int = 1
    parcel_search_depth_fraction: float = 0.65
    parcel_search_top_level: int | None = None
    adaptive_entrainment: bool = False
    min_cape_threshold: float = 1.0
    max_cin_threshold: float = 0.0
    missing_cin_value: float = 0.0
    include_ice_phase: bool = True
    adaptive_entrainment_rh_factor: float = 1.3

    def __init__(
        self,
        cape_type: int = 2,
        use_most_unstable_mixed_layer: bool | None = None,
        entrainment_rate: float | None = None,
        mixed_layer_depth_pa: float | None = None,
        max_iterations: int | None = None,
        buoyancy_integration_mode: int | None = None,
        parcel_search_depth_fraction: float | None = None,
        parcel_search_top_level: int | None = None,
        adaptive_entrainment: bool | None = None,
        min_cape_threshold: float | None = None,
        max_cin_threshold: float | None = None,
        missing_cin_value: float | None = None,
        include_ice_phase: bool | None = None,
        adaptive_entrainment_rh_factor: float | None = None,
        **legacy_kwargs: Any,
    ) -> None:
        raw: dict[str, Any] = {"cape_type": cape_type}
        plain_pairs = (
            ("use_most_unstable_mixed_layer", use_most_unstable_mixed_layer),
            ("entrainment_rate", entrainment_rate),
            ("mixed_layer_depth_pa", mixed_layer_depth_pa),
            ("max_iterations", max_iterations),
            ("buoyancy_integration_mode", buoyancy_integration_mode),
            ("parcel_search_depth_fraction", parcel_search_depth_fraction),
            ("parcel_search_top_level", parcel_search_top_level),
            ("adaptive_entrainment", adaptive_entrainment),
            ("min_cape_threshold", min_cape_threshold),
            ("max_cin_threshold", max_cin_threshold),
            ("missing_cin_value", missing_cin_value),
            ("include_ice_phase", include_ice_phase),
            ("adaptive_entrainment_rh_factor", adaptive_entrainment_rh_factor),
        )
        for k, v in plain_pairs:
            if v is not None:
                raw[k] = v
        if legacy_kwargs:
            unknown = set(legacy_kwargs) - set(_CAPE_LEGACY_ALIASES)
            if unknown:
                raise TypeError(f"CapeConfig.__init__() got unexpected keyword argument(s): {sorted(unknown)}")
            raw.update(legacy_kwargs)
        resolved = resolve_alias_mapping(raw, _CAPE_LEGACY_ALIASES, cls_name="CapeConfig")
        object.__setattr__(self, "cape_type", resolved.get("cape_type", 2))
        object.__setattr__(
            self, "use_most_unstable_mixed_layer", resolved.get("use_most_unstable_mixed_layer", True)
        )
        object.__setattr__(self, "entrainment_rate", resolved.get("entrainment_rate", 0.0))
        object.__setattr__(self, "mixed_layer_depth_pa", resolved.get("mixed_layer_depth_pa", 5000.0))
        object.__setattr__(self, "max_iterations", resolved.get("max_iterations", 5))
        object.__setattr__(self, "buoyancy_integration_mode", resolved.get("buoyancy_integration_mode", 1))
        object.__setattr__(
            self, "parcel_search_depth_fraction", resolved.get("parcel_search_depth_fraction", 0.65)
        )
        object.__setattr__(self, "parcel_search_top_level", resolved.get("parcel_search_top_level", None))
        object.__setattr__(self, "adaptive_entrainment", resolved.get("adaptive_entrainment", False))
        object.__setattr__(self, "min_cape_threshold", resolved.get("min_cape_threshold", 1.0))
        object.__setattr__(self, "max_cin_threshold", resolved.get("max_cin_threshold", 0.0))
        object.__setattr__(self, "missing_cin_value", resolved.get("missing_cin_value", 0.0))
        object.__setattr__(self, "include_ice_phase", resolved.get("include_ice_phase", True))
        object.__setattr__(
            self, "adaptive_entrainment_rh_factor", resolved.get("adaptive_entrainment_rh_factor", 1.3)
        )
        self.__post_init__()

    @property
    def ldmul(self) -> bool:
        return self.use_most_unstable_mixed_layer

    @property
    def pentra(self) -> float:
        return self.entrainment_rate

    @property
    def pmldep(self) -> float:
        return self.mixed_layer_depth_pa

    @property
    def ncapeiter(self) -> int:
        return self.max_iterations

    @property
    def ntcvim(self) -> int:
        return self.buoyancy_integration_mode

    @property
    def gcapepsd(self) -> float:
        return self.parcel_search_depth_fraction

    @property
    def ncapepsd(self) -> int | None:
        return self.parcel_search_top_level

    @property
    def ladae(self) -> bool:
        return self.adaptive_entrainment

    @property
    def gcapemin(self) -> float:
        return self.min_cape_threshold

    @property
    def gcinmax(self) -> float:
        return self.max_cin_threshold

    @property
    def gmiscinv(self) -> float:
        return self.missing_cin_value

    @property
    def lneige(self) -> bool:
        return self.include_ice_phase

    @property
    def ladae_rh_factor(self) -> float:
        return self.adaptive_entrainment_rh_factor

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary representation matching native Rust fields."""
        return {
            "cape_type": self.cape_type,
            "ldmul": self.use_most_unstable_mixed_layer,
            "pentra": self.entrainment_rate,
            "pmldep": self.mixed_layer_depth_pa,
            "ncapeiter": self.max_iterations,
            "ntcvim": self.buoyancy_integration_mode,
            "gcapepsd": self.parcel_search_depth_fraction,
            "ncapepsd": self.parcel_search_top_level,
            "ladae": self.adaptive_entrainment,
            "gcapemin": self.min_cape_threshold,
            "gcinmax": self.max_cin_threshold,
            "gmiscinv": self.missing_cin_value,
            "lneige": self.include_ice_phase,
            "ladae_rh_factor": self.adaptive_entrainment_rh_factor,
        }

    def __post_init__(self) -> None:
        _check_int(self.cape_type, "CapeConfig.cape_type", allowed=(1, 2, 3, 5, 6))
        _check_bool(self.use_most_unstable_mixed_layer, "CapeConfig.use_most_unstable_mixed_layer")
        _check_nonneg(self.entrainment_rate, "CapeConfig.entrainment_rate")
        _check_nonneg(self.mixed_layer_depth_pa, "CapeConfig.mixed_layer_depth_pa")
        _check_int(self.max_iterations, "CapeConfig.max_iterations", min_val=1)
        _check_int(self.buoyancy_integration_mode, "CapeConfig.buoyancy_integration_mode", min_val=1)
        gcapepsd = _check_nonneg(
            self.parcel_search_depth_fraction, "CapeConfig.parcel_search_depth_fraction"
        )
        if gcapepsd > 1.0:
            raise ValueError(
                f"CapeConfig.parcel_search_depth_fraction must be in [0.0, 1.0], got {self.parcel_search_depth_fraction}"
            )
        if self.parcel_search_top_level is not None:
            _check_int(self.parcel_search_top_level, "CapeConfig.parcel_search_top_level", min_val=1)
        _check_bool(self.adaptive_entrainment, "CapeConfig.adaptive_entrainment")
        _check_nonneg(self.min_cape_threshold, "CapeConfig.min_cape_threshold")
        _check_nonpos(self.max_cin_threshold, "CapeConfig.max_cin_threshold")
        _check_real_not_inf(self.missing_cin_value, "CapeConfig.missing_cin_value")
        _check_bool(self.include_ice_phase, "CapeConfig.include_ice_phase")
        rh_fac = _check_finite_real(
            self.adaptive_entrainment_rh_factor, "CapeConfig.adaptive_entrainment_rh_factor"
        )
        if rh_fac < 1.0:
            raise ValueError(
                "CapeConfig.adaptive_entrainment_rh_factor must be finite and >= 1.0, "
                f"got {self.adaptive_entrainment_rh_factor}"
            )


_APACHE_LEGACY_ALIASES: dict[str, str] = {
    "enable_lescale": "scale_boundary_layer",
    "pdpblc": "boundary_layer_pressure_depth_pa",
    "use_ctstar": "use_surface_temperature_extrapolation",
}


@dataclass(frozen=True, slots=True, init=False)
class ApacheConfig(_ConfigMixin):
    """Configuration for coupled OpenIFS ``APACHE`` vertical interpolation.

    Plain-English field names are primary; legacy names (``enable_lescale``,
    ``pdpblc``, ``use_ctstar``) remain accepted with a :class:`DeprecationWarning`.
    """

    _LEGACY_FIELD_ALIASES: ClassVar[dict[str, str]] = _APACHE_LEGACY_ALIASES

    scale_boundary_layer: bool = False
    boundary_layer_pressure_depth_pa: float = 0.0
    use_surface_temperature_extrapolation: bool = False

    def __init__(
        self,
        scale_boundary_layer: bool | None = None,
        boundary_layer_pressure_depth_pa: float | None = None,
        use_surface_temperature_extrapolation: bool | None = None,
        **legacy_kwargs: Any,
    ) -> None:
        raw: dict[str, Any] = {}
        if scale_boundary_layer is not None:
            raw["scale_boundary_layer"] = scale_boundary_layer
        if boundary_layer_pressure_depth_pa is not None:
            raw["boundary_layer_pressure_depth_pa"] = boundary_layer_pressure_depth_pa
        if use_surface_temperature_extrapolation is not None:
            raw["use_surface_temperature_extrapolation"] = use_surface_temperature_extrapolation
        if legacy_kwargs:
            unknown = set(legacy_kwargs) - set(_APACHE_LEGACY_ALIASES)
            if unknown:
                raise TypeError(
                    f"ApacheConfig.__init__() got unexpected keyword argument(s): {sorted(unknown)}"
                )
            raw.update(legacy_kwargs)
        resolved = resolve_alias_mapping(raw, _APACHE_LEGACY_ALIASES, cls_name="ApacheConfig")
        object.__setattr__(self, "scale_boundary_layer", resolved.get("scale_boundary_layer", False))
        object.__setattr__(
            self,
            "boundary_layer_pressure_depth_pa",
            resolved.get("boundary_layer_pressure_depth_pa", 0.0),
        )
        object.__setattr__(
            self,
            "use_surface_temperature_extrapolation",
            resolved.get("use_surface_temperature_extrapolation", False),
        )
        self.__post_init__()

    @property
    def enable_lescale(self) -> bool:
        return self.scale_boundary_layer

    @property
    def pdpblc(self) -> float:
        return self.boundary_layer_pressure_depth_pa

    @property
    def use_ctstar(self) -> bool:
        return self.use_surface_temperature_extrapolation

    def to_dict(self) -> dict[str, Any]:
        """Return a plain dictionary representation matching native Rust fields."""
        return {
            "enable_lescale": self.scale_boundary_layer,
            "pdpblc": self.boundary_layer_pressure_depth_pa,
            "use_ctstar": self.use_surface_temperature_extrapolation,
        }

    def __post_init__(self) -> None:
        _check_bool(self.scale_boundary_layer, "ApacheConfig.scale_boundary_layer")
        _check_nonneg(
            self.boundary_layer_pressure_depth_pa, "ApacheConfig.boundary_layer_pressure_depth_pa"
        )
        _check_bool(
            self.use_surface_temperature_extrapolation,
            "ApacheConfig.use_surface_temperature_extrapolation",
        )


@dataclass(frozen=True, slots=True)
class WindGustConfig(_ConfigMixin):
    """Configuration and physical bounds for OpenIFS ``FPGUST`` / ``FG10`` wind gust diagnosis."""

    c_ugn: float = 7.71
    c_conv: float = 0.3
    pbl_height: float = 1000.0
    default_roughness: float = 0.03
    conv_precip_threshold: float = 0.0
    conv_precip_scale: float = 0.0
    von_karman: float = 0.4
    shear_low_pressure_pa: float = 95_000.0
    shear_high_pressure_pa: float = 85_000.0
    zeta_max: float = 1000.0
    thermal_zeta_max: float = 500.0
    t_bar_min_k: float = 150.0
    wind_floor_ms: float = 2.0
    z0_min_m: float = 1.0e-5
    z0_max_m: float = 5.0
    stab_ratio: float = 0.5 / 12.0
    ref_height_m: float = 10.0
    unstable_coeff: float = 0.1
    unstable_exp: float = 0.25
    stable_coeff: float = 2.0
    stable_cap: float = 5.0

    def __post_init__(self) -> None:
        for attr in (
            "pbl_height",
            "default_roughness",
            "von_karman",
            "shear_low_pressure_pa",
            "shear_high_pressure_pa",
            "zeta_max",
            "thermal_zeta_max",
            "t_bar_min_k",
            "wind_floor_ms",
            "z0_min_m",
            "z0_max_m",
            "ref_height_m",
            "unstable_exp",
            "stable_cap",
        ):
            _check_pos(getattr(self, attr), f"WindGustConfig.{attr}")
        for attr in (
            "c_ugn",
            "c_conv",
            "conv_precip_threshold",
            "conv_precip_scale",
            "stab_ratio",
            "unstable_coeff",
            "stable_coeff",
        ):
            _check_nonneg(getattr(self, attr), f"WindGustConfig.{attr}")
        if self.z0_max_m < self.z0_min_m:
            raise ValueError(
                f"WindGustConfig.z0_max_m ({self.z0_max_m}) must be >= z0_min_m ({self.z0_min_m})"
            )
        if self.shear_low_pressure_pa <= self.shear_high_pressure_pa:
            raise ValueError(
                f"WindGustConfig.shear_low_pressure_pa ({self.shear_low_pressure_pa}) must be > shear_high_pressure_pa ({self.shear_high_pressure_pa})"
            )
        if self.stable_cap < 1.0:
            raise ValueError(
                f"WindGustConfig.stable_cap must be >= 1.0, got {self.stable_cap}"
            )


@dataclass(frozen=True, slots=True)
class PpThpwConfig(_ConfigMixin):
    """Numerical clamp configuration for OpenIFS CY49R1 ``PPTHPW`` wet-bulb potential temperature."""

    zepsp: float = 10.0
    zepsrh: float = 0.001
    ztmin: float = 155.0
    ztmax: float = 355.0

    def __post_init__(self) -> None:
        _check_pos(self.zepsp, "PpThpwConfig.zepsp")
        zepsrh = _check_nonneg(self.zepsrh, "PpThpwConfig.zepsrh")
        if zepsrh > 1.0:
            raise ValueError(f"PpThpwConfig.zepsrh must be finite and in [0, 1], got {self.zepsrh}")
        _check_pos(self.ztmin, "PpThpwConfig.ztmin")
        _check_pos(self.ztmax, "PpThpwConfig.ztmax")
        if self.ztmax <= self.ztmin:
            raise ValueError(
                f"PpThpwConfig.ztmax ({self.ztmax}) must be > ztmin ({self.ztmin})"
            )


@dataclass(frozen=True, slots=True)
class BunkersConfig(_ConfigMixin):
    """Layer heights and quadrature configuration for Bunkers storm motion and SRH."""

    mean_bottom_m: float = 0.0
    mean_top_m: float = 6000.0
    low_bottom_m: float = 0.0
    low_top_m: float = 500.0
    high_bottom_m: float = 5500.0
    high_top_m: float = 6000.0
    mean_npts: int = 24
    shear_npts: int = 4
    storm_deviation: float = 7.5

    def __post_init__(self) -> None:
        for attr in ("mean_bottom_m", "low_bottom_m", "high_bottom_m", "storm_deviation"):
            _check_nonneg(getattr(self, attr), f"BunkersConfig.{attr}")
        for attr in ("mean_top_m", "low_top_m", "high_top_m"):
            _check_finite_real(getattr(self, attr), f"BunkersConfig.{attr}")
        if self.mean_top_m <= self.mean_bottom_m:
            raise ValueError(
                f"BunkersConfig.mean_top_m ({self.mean_top_m}) must be > mean_bottom_m ({self.mean_bottom_m})"
            )
        if self.low_top_m <= self.low_bottom_m:
            raise ValueError(
                f"BunkersConfig.low_top_m ({self.low_top_m}) must be > low_bottom_m ({self.low_bottom_m})"
            )
        if self.high_top_m <= self.high_bottom_m:
            raise ValueError(
                f"BunkersConfig.high_top_m ({self.high_top_m}) must be > high_bottom_m ({self.high_bottom_m})"
            )
        _check_int(self.mean_npts, "BunkersConfig.mean_npts", min_val=1)
        _check_int(self.shear_npts, "BunkersConfig.shear_npts", min_val=1)


@dataclass(frozen=True, slots=True)
class PpExtrapConfig(_ConfigMixin):
    """Tunable OpenIFS CY49R1 ``PPT`` / ``PPGEOP`` / ``PPPMER`` / ``PPLTW`` extrapolation parameters."""

    ppt_t_plateau_k: float = 298.0
    ppt_orog_low_m: float = 2000.0
    ppt_orog_high_m: float = 2500.0
    ppgeop_t_max_k: float = 290.5
    ppgeop_t_min_k: float = 255.0
    qnh_t0_k: float = 288.15
    hextrap_m: float = 150.0

    def __post_init__(self) -> None:
        for attr in ("ppt_t_plateau_k", "ppgeop_t_max_k", "ppgeop_t_min_k", "qnh_t0_k"):
            _check_pos(getattr(self, attr), f"PpExtrapConfig.{attr}")
        if self.ppgeop_t_max_k < self.ppgeop_t_min_k:
            raise ValueError(
                f"PpExtrapConfig.ppgeop_t_max_k ({self.ppgeop_t_max_k}) must be >= ppgeop_t_min_k ({self.ppgeop_t_min_k})"
            )
        _check_nonneg(self.ppt_orog_low_m, "PpExtrapConfig.ppt_orog_low_m")
        _check_finite_real(self.ppt_orog_high_m, "PpExtrapConfig.ppt_orog_high_m")
        if self.ppt_orog_high_m <= self.ppt_orog_low_m:
            raise ValueError(
                f"PpExtrapConfig.ppt_orog_high_m ({self.ppt_orog_high_m}) must be > ppt_orog_low_m ({self.ppt_orog_low_m})"
            )
        _check_nonneg(self.hextrap_m, "PpExtrapConfig.hextrap_m")


@dataclass(frozen=True, slots=True)
class WindGustInputs(_ConfigMixin):
    """Optional meteorological fields for :func:`diagnose_wind_gust`."""

    u_star: Any = None
    roughness_length: Any = None
    obukhov_length: Any = None
    t2m: Any = None
    t_skin: Any = None
    u850: Any = None
    v850: Any = None
    u950: Any = None
    v950: Any = None
    convective_precip: Any = None
    u: Any = None
    v: Any = None
    ak: Any = None
    bk: Any = None
    surface_pressure: Any = None
    hybrid_coefficients: Any = None


@dataclass(frozen=True, slots=True)
class RemapModelLevelsOptions(_ConfigMixin):
    """Structured options for :func:`remap_model_levels_3d`."""

    _LEGACY_FIELD_ALIASES: ClassVar[dict[str, str]] = {
        "lescale": "scale_boundary_layer",
        "pdpblc": "boundary_layer_pressure_depth_pa",
    }

    method: str = "linear"
    ntrunc: int | None = None
    chunks: Any = None
    chunk_size: int | None = None
    missing_policy: str = "error"
    orography_is_geopotential: bool = True
    scale_boundary_layer: bool = True
    boundary_layer_pressure_depth_pa: float = 17500.0
    sp_correction_method: str = "fpps"
    temperature_var: str | None = None
    u_var: str | None = None
    v_var: str | None = None
    q_var: str | None = None
    sp_var: str | None = None
    orography_var: str | None = None
    keep_attrs: bool = True
    vector_3d: bool = True
    rotate_from_grid: bool = False
    rotate_to_grid: bool = False
    max_mem: int | float | str | None = None
    num_threads: int | None = None

    @property
    def lescale(self) -> bool:
        return self.scale_boundary_layer

    @property
    def pdpblc(self) -> float:
        return self.boundary_layer_pressure_depth_pa

    def __post_init__(self) -> None:
        _check_bool(self.orography_is_geopotential, "RemapModelLevelsOptions.orography_is_geopotential")
        _check_bool(self.scale_boundary_layer, "RemapModelLevelsOptions.scale_boundary_layer")
        _check_nonneg(
            self.boundary_layer_pressure_depth_pa,
            "RemapModelLevelsOptions.boundary_layer_pressure_depth_pa",
        )
        _check_bool(self.keep_attrs, "RemapModelLevelsOptions.keep_attrs")
        _check_bool(self.vector_3d, "RemapModelLevelsOptions.vector_3d")
        _check_bool(self.rotate_from_grid, "RemapModelLevelsOptions.rotate_from_grid")
        _check_bool(self.rotate_to_grid, "RemapModelLevelsOptions.rotate_to_grid")


@dataclass(frozen=True, slots=True)
class SemiLagrangian3DOptions(_ConfigMixin):
    """Structured options for :func:`interpolate_3d_points` and :func:`sample_trajectories`."""

    method: str = "cubic_qm"
    stencil: str | None = None
    vertical_coord: str = "auto"
    log_p: bool = False
    bounds: str = "clamp"
    batch_fields: bool | None = None
    time_axis: int | str | None = "auto"
    dims: tuple[str, ...] | None = None
    chunks: Any = None
    chunk_size: int | None = None
    max_mem: int | float | str | None = None
    num_threads: int | None = None
    keep_attrs: bool = True
    conserve_vertical: bool = False
    comad: bool = False
    comad_horiz: bool = True
    comad_vert: bool = True
    add: bool = False
    two_dimensional: bool = False
    budget: Any = None
    policy: Any = None

    def __post_init__(self) -> None:
        for attr in (
            "log_p",
            "keep_attrs",
            "conserve_vertical",
            "comad",
            "comad_horiz",
            "comad_vert",
            "add",
            "two_dimensional",
        ):
            _check_bool(getattr(self, attr), f"SemiLagrangian3DOptions.{attr}")


CapeConfigLike = Union[CapeConfig, Mapping[str, Any], str, None]
ApacheConfigLike = Union[ApacheConfig, Mapping[str, Any], str, None]
WindGustConfigLike = Union[WindGustConfig, Mapping[str, Any], str, None]
WindGustInputsLike = Union[WindGustInputs, Mapping[str, Any], None]
RemapModelLevelsOptionsLike = Union[RemapModelLevelsOptions, Mapping[str, Any], str, None]
SemiLagrangian3DOptionsLike = Union[SemiLagrangian3DOptions, Mapping[str, Any], str, None]
PpThpwConfigLike = Union[PpThpwConfig, Mapping[str, Any], str, None]
BunkersConfigLike = Union[BunkersConfig, Mapping[str, Any], str, None]
PpExtrapConfigLike = Union[PpExtrapConfig, Mapping[str, Any], str, None]

_DEFAULT_TROPOPAUSE_CONFIG = TropopauseConfig()
_DEFAULT_PTYPE_THRESHOLDS = PtypeThresholds()
_DEFAULT_CAPE_BOUNDS = CapeBounds()
_DEFAULT_CAPE_CONFIG = CapeConfig()
_DEFAULT_APACHE_CONFIG = ApacheConfig()
_DEFAULT_WIND_GUST_CONFIG = WindGustConfig()
_DEFAULT_WIND_GUST_INPUTS = WindGustInputs()
_DEFAULT_REMAP_MODEL_LEVELS_OPTIONS = RemapModelLevelsOptions()
_DEFAULT_SL3D_OPTIONS = SemiLagrangian3DOptions()
_DEFAULT_PP_THPW_CONFIG = PpThpwConfig()
_DEFAULT_BUNKERS_CONFIG = BunkersConfig()
_DEFAULT_PP_EXTRAP_CONFIG = PpExtrapConfig()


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
        aliases = getattr(cls, "_LEGACY_FIELD_ALIASES", {})
        translated = (
            resolve_alias_mapping(value, aliases, cls_name=cls.__name__)
            if aliases
            else dict(value)
        )
        valid_fields = {f.name for f in fields(cls)}  # type: ignore[arg-type]
        unknown = set(translated) - valid_fields
        if unknown:
            raise ValueError(f"Unknown {cls.__name__} field(s): {sorted(unknown)}")
        if cls in (
            TropopauseConfig,
            PtypeThresholds,
            CapeBounds,
            WindGustConfig,
            PpThpwConfig,
            PpExtrapConfig,
        ):
            resolved: dict[str, Any] = {}
            for k, v in translated.items():
                if v is None or (isinstance(v, str) and v.strip().lower() == "auto"):
                    resolved[k] = float(getattr(default_obj, k))
                else:
                    resolved[k] = _check_finite_real(v, f"{cls.__name__}.{k}")
            return cls(**resolved)
        resolved = {
            k: (
                getattr(default_obj, k)
                if (v is None or (isinstance(v, str) and v.strip().lower() == "auto"))
                else v
            )
            for k, v in translated.items()
        }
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


def coerce_cape_config(config: CapeConfigLike) -> CapeConfig | None:
    """Normalize ``config`` into :class:`CapeConfig` or ``None``."""
    return _coerce_config_obj(config, CapeConfig, _DEFAULT_CAPE_CONFIG, name="config")


def coerce_apache_config(config: ApacheConfigLike) -> ApacheConfig | None:
    """Normalize ``config`` into :class:`ApacheConfig` or ``None``."""
    return _coerce_config_obj(config, ApacheConfig, _DEFAULT_APACHE_CONFIG, name="config")


def coerce_wind_gust_config(config: WindGustConfigLike) -> WindGustConfig | None:
    """Normalize ``config`` into :class:`WindGustConfig` or ``None``."""
    return _coerce_config_obj(config, WindGustConfig, _DEFAULT_WIND_GUST_CONFIG, name="config")


def coerce_wind_gust_inputs(inputs: WindGustInputsLike) -> WindGustInputs | None:
    """Normalize ``inputs`` into :class:`WindGustInputs` or ``None``."""
    return _coerce_config_obj(inputs, WindGustInputs, _DEFAULT_WIND_GUST_INPUTS, name="inputs")


def coerce_remap_model_levels_options(
    options: RemapModelLevelsOptionsLike,
) -> RemapModelLevelsOptions | None:
    """Normalize ``options`` into :class:`RemapModelLevelsOptions` or ``None``."""
    return _coerce_config_obj(
        options, RemapModelLevelsOptions, _DEFAULT_REMAP_MODEL_LEVELS_OPTIONS, name="options"
    )


def coerce_sl3d_options(
    options: SemiLagrangian3DOptionsLike,
) -> SemiLagrangian3DOptions | None:
    """Normalize ``options`` into :class:`SemiLagrangian3DOptions` or ``None``."""
    return _coerce_config_obj(options, SemiLagrangian3DOptions, _DEFAULT_SL3D_OPTIONS, name="options")


def coerce_ppthpw_config(config: PpThpwConfigLike) -> PpThpwConfig | None:
    """Normalize ``config`` into :class:`PpThpwConfig` or ``None``."""
    return _coerce_config_obj(config, PpThpwConfig, _DEFAULT_PP_THPW_CONFIG, name="config")


def coerce_bunkers_config(config: BunkersConfigLike) -> BunkersConfig | None:
    """Normalize ``config`` into :class:`BunkersConfig` or ``None``."""
    return _coerce_config_obj(
        config, BunkersConfig, _DEFAULT_BUNKERS_CONFIG, name="bunkers_config"
    )


def coerce_pp_extrap_config(config: PpExtrapConfigLike) -> PpExtrapConfig | None:
    """Normalize ``config`` into :class:`PpExtrapConfig` or ``None``."""
    return _coerce_config_obj(
        config, PpExtrapConfig, _DEFAULT_PP_EXTRAP_CONFIG, name="extrap_config"
    )


__all__ = [
    "ApacheConfig",
    "ApacheConfigLike",
    "BunkersConfig",
    "BunkersConfigLike",
    "CapeBounds",
    "CapeConfig",
    "CapeConfigLike",
    "PpExtrapConfig",
    "PpExtrapConfigLike",
    "PpThpwConfig",
    "PpThpwConfigLike",
    "PtypeThresholds",
    "RemapModelLevelsOptions",
    "RemapModelLevelsOptionsLike",
    "SemiLagrangian3DOptions",
    "SemiLagrangian3DOptionsLike",
    "TropopauseConfig",
    "WindGustConfig",
    "WindGustConfigLike",
    "WindGustInputs",
    "WindGustInputsLike",
    "coerce_apache_config",
    "coerce_bunkers_config",
    "coerce_cape_bounds",
    "coerce_cape_config",
    "coerce_pp_extrap_config",
    "coerce_ppthpw_config",
    "coerce_ptype_thresholds",
    "coerce_remap_model_levels_options",
    "coerce_sl3d_options",
    "coerce_tropopause_config",
    "coerce_wind_gust_config",
    "coerce_wind_gust_inputs",
]
