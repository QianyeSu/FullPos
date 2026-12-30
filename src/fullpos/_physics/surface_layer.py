"""Pure-Rust OpenIFS CY49R1 surface-layer diagnostics (``VEXCS``, ``VUPDZ0``, ``SPPCFL``, ``VOSKIN``)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Union

import numpy as np

from .._vertical.config import (
    _check_bool,
    _check_int,
    _check_nonneg,
    _check_pos,
    _coerce_config_obj,
    _ConfigMixin,
    resolve_config_fields,
)
from .._vertical.constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
    format_history_with_constants,
)
from .._xarray_compat import import_xarray, is_dataarray
from ..metadata import append_history
from ..native import load_native_fn
from ._dispatch import run_pointwise_slabbed
from .moist_thermo import (
    MoistThermoConstantsLike,
    _append_domain_history,
    _coerce_domain_constants,
    _prepare_pointwise_inputs,
    _set_da_attrs,
    coerce_moist_constants,
)

if TYPE_CHECKING:
    from .._fullpos_rs import SurfaceLayerConstants as SurfaceLayerConstants

SurfaceLayerConstantsLike = Union["SurfaceLayerConstants", Mapping[str, float], None]

__all__ = [
    "MoninObukhovFluxConfig",
    "MoninObukhovFluxConfigLike",
    "MoninObukhovProfileConfig",
    "MoninObukhovProfileConfigLike",
    "OceanSkinConfig",
    "OceanSkinConfigLike",
    "SurfaceLayerConstants",
    "SurfaceLayerConstantsLike",
    "coerce_monin_obukhov_flux_config",
    "coerce_monin_obukhov_profile_config",
    "coerce_ocean_skin_config",
    "coerce_surface_constants",
    "diagnose_monin_obukhov_from_fluxes",
    "diagnose_monin_obukhov_from_profile",
    "diagnose_ocean_skin_temperature",
    "diagnose_screen_level",
    "diagnose_sea_roughness",
]


def __getattr__(name: str) -> Any:
    if name == "SurfaceLayerConstants":
        val = load_native_fn("SurfaceLayerConstants")
        globals()["SurfaceLayerConstants"] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def coerce_surface_constants(
    surface_constants: SurfaceLayerConstantsLike,
) -> SurfaceLayerConstants | None:
    """Normalize ``surface_constants`` to a validated native bundle or ``None`` for defaults."""
    return _coerce_domain_constants(
        surface_constants, "SurfaceLayerConstants", "surface_constants"
    )


_FLUX_SIGN_ALIASES: dict[str, str] = {
    "ecmwf_downward": "ecmwf_downward",
    "ecmwf": "ecmwf_downward",
    "downward": "ecmwf_downward",
    "upward_positive": "upward_positive",
    "upward": "upward_positive",
}


def _normalize_flux_sign(flux_sign: str) -> str:
    if not isinstance(flux_sign, str):
        raise TypeError(f"flux_sign must be str, got {type(flux_sign).__name__!r}")
    key = flux_sign.strip().lower().replace("-", "_")
    resolved = _FLUX_SIGN_ALIASES.get(key)
    if resolved is None:
        raise ValueError(
            f"unknown flux_sign {flux_sign!r}; expected 'ecmwf_downward' or 'upward_positive'"
        )
    return resolved


@dataclass(frozen=True, slots=True)
class MoninObukhovFluxConfig(_ConfigMixin):
    """Configuration for flux-based Monin-Obukhov similarity diagnosis (``VUPDZ0`` Step 4)."""

    flux_sign: str = "ecmwf_downward"
    accum_seconds: float = 1.0
    pbl_height_m: float | None = None
    include_wstar_gustiness: bool = True
    charnock: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "flux_sign", _normalize_flux_sign(self.flux_sign))
        _check_pos(self.accum_seconds, "MoninObukhovFluxConfig.accum_seconds")
        if self.pbl_height_m is not None:
            _check_nonneg(self.pbl_height_m, "MoninObukhovFluxConfig.pbl_height_m")
        _check_bool(
            self.include_wstar_gustiness,
            "MoninObukhovFluxConfig.include_wstar_gustiness",
        )
        if self.charnock is not None:
            _check_nonneg(self.charnock, "MoninObukhovFluxConfig.charnock")


@dataclass(frozen=True, slots=True)
class MoninObukhovProfileConfig(_ConfigMixin):
    """Configuration for iterative profile-based Monin-Obukhov solver (``VEXCS``)."""

    kitt: int = 3
    pbl_height_m: float | None = None

    def __post_init__(self) -> None:
        _check_int(self.kitt, "MoninObukhovProfileConfig.kitt", min_val=1)
        if self.pbl_height_m is not None:
            _check_nonneg(self.pbl_height_m, "MoninObukhovProfileConfig.pbl_height_m")


@dataclass(frozen=True, slots=True)
class OceanSkinConfig(_ConfigMixin):
    """Configuration for CY49R1 ``VOSKIN`` ocean cool-skin and warm-layer skin temperature."""

    dt_seconds: float = 900.0
    cool_skin: bool = True
    warm_layer: bool = True
    langmuir: bool = True

    def __post_init__(self) -> None:
        _check_nonneg(self.dt_seconds, "OceanSkinConfig.dt_seconds")
        _check_bool(self.cool_skin, "OceanSkinConfig.cool_skin")
        _check_bool(self.warm_layer, "OceanSkinConfig.warm_layer")
        _check_bool(self.langmuir, "OceanSkinConfig.langmuir")


MoninObukhovFluxConfigLike = MoninObukhovFluxConfig | Mapping[str, Any] | str | None
MoninObukhovProfileConfigLike = (
    MoninObukhovProfileConfig | Mapping[str, Any] | str | None
)
OceanSkinConfigLike = OceanSkinConfig | Mapping[str, Any] | str | None

_DEFAULT_MO_FLUX_CONFIG = MoninObukhovFluxConfig()
_DEFAULT_MO_PROFILE_CONFIG = MoninObukhovProfileConfig()
_DEFAULT_OCEAN_SKIN_CONFIG = OceanSkinConfig()


def coerce_monin_obukhov_flux_config(
    config: MoninObukhovFluxConfigLike,
) -> MoninObukhovFluxConfig | None:
    """Normalize ``config`` into :class:`MoninObukhovFluxConfig` or ``None``."""
    return _coerce_config_obj(  # type: ignore[type-var]
        config, MoninObukhovFluxConfig, _DEFAULT_MO_FLUX_CONFIG, name="config"
    )


def coerce_monin_obukhov_profile_config(
    config: MoninObukhovProfileConfigLike,
) -> MoninObukhovProfileConfig | None:
    """Normalize ``config`` into :class:`MoninObukhovProfileConfig` or ``None``."""
    return _coerce_config_obj(  # type: ignore[type-var]
        config, MoninObukhovProfileConfig, _DEFAULT_MO_PROFILE_CONFIG, name="config"
    )


def coerce_ocean_skin_config(
    config: OceanSkinConfigLike,
) -> OceanSkinConfig | None:
    """Normalize ``config`` into :class:`OceanSkinConfig` or ``None``."""
    return _coerce_config_obj(  # type: ignore[type-var]
        config, OceanSkinConfig, _DEFAULT_OCEAN_SKIN_CONFIG, name="config"
    )


_MO_FLUX_FIELDS: tuple[str, ...] = (
    "u_star",
    "w_star",
    "buoyancy_flux",
    "obukhov_length",
    "zeta",
    "rho",
    "z0m",
    "z0h",
    "z0q",
)

_MO_PROFILE_FIELDS: tuple[str, ...] = (
    "u_star",
    "w_star",
    "obukhov_length",
    "zeta",
    "cd",
    "ch",
    "cq",
    "cfm",
    "cfh",
    "cfq",
    "kh",
    "kc",
    "psi_m",
    "psi_h",
)

_SCREEN_FIELDS: tuple[str, ...] = (
    "u10",
    "v10",
    "u10n",
    "v10n",
    "u_star",
    "t2m",
    "d2m",
    "q2m",
)

_OCEAN_SKIN_FIELDS: tuple[str, ...] = (
    "t_skin",
    "delta_cool",
    "delta_warm",
    "u_star_air",
)

_FIELD_ATTRS: dict[str, dict[str, str]] = {
    "u_star": {"units": "m s-1", "long_name": "Friction velocity"},
    "w_star": {"units": "m s-1", "long_name": "Convective velocity scale"},
    "buoyancy_flux": {"units": "m2 s-3", "long_name": "Surface buoyancy flux"},
    "obukhov_length": {"units": "m", "long_name": "Obukhov length"},
    "zeta": {"units": "1", "long_name": "Monin-Obukhov stability parameter z/L"},
    "rho": {"units": "kg m-3", "long_name": "Surface air density"},
    "z0m": {"units": "m", "long_name": "Momentum roughness length"},
    "z0h": {"units": "m", "long_name": "Thermal roughness length"},
    "z0q": {"units": "m", "long_name": "Moisture roughness length"},
    "cd": {"units": "1", "long_name": "Momentum drag coefficient"},
    "ch": {"units": "1", "long_name": "Heat exchange coefficient"},
    "cq": {"units": "1", "long_name": "Moisture exchange coefficient"},
    "cfm": {
        "units": "kg m-2 s-1",
        "long_name": "Momentum exchange coefficient rho * |U| * CD",
    },
    "cfh": {
        "units": "kg m-2 s-1",
        "long_name": "Heat exchange coefficient rho * |U| * CH",
    },
    "cfq": {
        "units": "kg m-2 s-1",
        "long_name": "Moisture exchange coefficient rho * |U| * CQ",
    },
    "kh": {"units": "m s-1", "long_name": "Surface heat transfer velocity |U| * CH"},
    "kc": {"units": "m s-1", "long_name": "Surface tracer transfer velocity |U| * CC"},
    "psi_m": {"units": "1", "long_name": "Integrated momentum stability function"},
    "psi_h": {"units": "1", "long_name": "Integrated heat stability function"},
    "u10": {"units": "m s-1", "long_name": "10 metre U wind component"},
    "v10": {"units": "m s-1", "long_name": "10 metre V wind component"},
    "u10n": {"units": "m s-1", "long_name": "10 metre neutral U wind component"},
    "v10n": {"units": "m s-1", "long_name": "10 metre neutral V wind component"},
    "t2m": {"units": "K", "long_name": "2 metre temperature"},
    "d2m": {"units": "K", "long_name": "2 metre dewpoint temperature"},
    "q2m": {"units": "kg kg-1", "long_name": "2 metre specific humidity"},
    "t_skin": {"units": "K", "long_name": "Ocean skin temperature"},
    "delta_cool": {"units": "K", "long_name": "Cool-skin temperature difference"},
    "delta_warm": {"units": "K", "long_name": "Warm-layer temperature difference"},
    "u_star_air": {"units": "m s-1", "long_name": "Air-side friction velocity"},
}


def _normalize_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(
            f"{name} must be a positive integer, got {type(value).__name__!r}"
        )
    ival = int(value)
    if ival < 1:
        raise ValueError(f"{name} must be >= 1, got {ival}")
    return ival


def _run_surface_dict_op(
    primary: Any,
    extras: Sequence[Any],
    *,
    field_names: tuple[str, ...],
    kernel: Callable[..., tuple[Any, ...]],
    operator: str,
    history_op: str,
    constants: ThermodynamicConstantsLike,
    surface_constants: Any,
    chunks: Any,
    num_threads: int | None,
    keep_attrs: bool = True,
    budget: Any = None,
    policy: Any = None,
    input_units: Sequence[str | None] | None = None,
    input_names: Sequence[str] | None = None,
) -> Any:
    resolved_constants = coerce_constants(constants)
    eff_history = _append_domain_history(
        history_op, "surface_constants", surface_constants
    )
    prim, prepared_extras = _prepare_pointwise_inputs(primary, extras)
    out_units = tuple(_FIELD_ATTRS.get(n, {}).get("units") for n in field_names)
    outputs = run_pointwise_slabbed(
        prim,
        extra_inputs=prepared_extras,
        kernel=kernel,
        operator=operator,
        history_op=eff_history,
        constants=resolved_constants,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        policy=policy,
        output_names=field_names,
        n_outputs=len(field_names),
        input_units=input_units,
        input_names=input_names,
        output_units=out_units,
    )
    if is_dataarray(outputs[0]):
        xr_mod = import_xarray()
        data_vars = {}
        for name, da in zip(field_names, outputs, strict=False):
            if keep_attrs and name in _FIELD_ATTRS:
                _set_da_attrs(da, _FIELD_ATTRS[name])
            data_vars[name] = da
        ds_attrs = (
            append_history(
                {}, format_history_with_constants(eff_history, resolved_constants)
            )
            if keep_attrs
            else {}
        )
        return xr_mod.Dataset(data_vars, attrs=ds_attrs)
    return dict(zip(field_names, outputs, strict=False))


def diagnose_monin_obukhov_from_fluxes(
    sshf: Any,
    slhf: Any,
    ewss: Any,
    nsss: Any,
    temperature: Any,
    specific_humidity: Any,
    pressure: Any,
    height_m: Any,
    *,
    flux_sign: str = "ecmwf_downward",
    accum_seconds: float = 1.0,
    pbl_height_m: float | None = None,
    include_wstar_gustiness: bool = True,
    charnock: float | None = None,
    config: MoninObukhovFluxConfigLike = None,
    constants: ThermodynamicConstantsLike = None,
    surface_constants: SurfaceLayerConstantsLike = None,
    chunks: Any = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: Any = None,
    policy: Any = None,
) -> Any:
    """Diagnose Monin-Obukhov scales and sea roughness from surface turbulent fluxes (``VUPDZ0``)."""
    cfg = coerce_monin_obukhov_flux_config(config)
    pbl_arg = None if pbl_height_m is None else float(pbl_height_m)
    charnock_arg = None if charnock is None else float(charnock)
    vals = resolve_config_fields(
        cfg,
        (
            (
                "flux_sign",
                _normalize_flux_sign(flux_sign),
                "ecmwf_downward",
                "flux_sign",
            ),
            ("accum_seconds", float(accum_seconds), 1.0, "accum_seconds"),
            ("pbl_height_m", pbl_arg, None, "pbl_height_m"),
            (
                "include_wstar_gustiness",
                bool(include_wstar_gustiness),
                True,
                "include_wstar_gustiness",
            ),
            ("charnock", charnock_arg, None, "charnock"),
        ),
    )
    eff_sign = vals["flux_sign"]
    eff_accum = float(vals["accum_seconds"])
    eff_pbl = None if vals["pbl_height_m"] is None else float(vals["pbl_height_m"])
    eff_gust = bool(vals["include_wstar_gustiness"])
    eff_charnock = None if vals["charnock"] is None else float(vals["charnock"])
    resolved_constants = coerce_constants(constants)
    resolved_surface = coerce_surface_constants(surface_constants)
    native_fn = load_native_fn("physics_monin_obukhov_from_fluxes")

    def _kernel(*args: Any) -> tuple[Any, ...]:
        res = native_fn(
            *args,
            flux_sign=eff_sign,
            accum_seconds=eff_accum,
            pbl_height_m=eff_pbl,
            include_wstar_gustiness=eff_gust,
            charnock=eff_charnock,
            constants=resolved_constants,
            surface_constants=resolved_surface,
        )
        return tuple(res[name] for name in _MO_FLUX_FIELDS)

    return _run_surface_dict_op(
        sshf,
        (slhf, ewss, nsss, temperature, specific_humidity, pressure, height_m),
        field_names=_MO_FLUX_FIELDS,
        kernel=_kernel,
        operator="diagnose_monin_obukhov_from_fluxes",
        history_op=f"fullpos diagnose_monin_obukhov_from_fluxes(flux_sign={eff_sign})",
        constants=resolved_constants,
        surface_constants=resolved_surface,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        policy=policy,
        input_units=(
            None,
            None,
            None,
            None,
            "temperature",
            "specific_humidity",
            "pressure",
            "height",
        ),
        input_names=(
            "sshf",
            "slhf",
            "ewss",
            "nsss",
            "temperature",
            "specific_humidity",
            "pressure",
            "height_m",
        ),
    )


def diagnose_monin_obukhov_from_profile(
    u: Any,
    v: Any,
    temperature: Any,
    specific_humidity: Any,
    pressure: Any,
    geopotential: Any,
    dry_static_energy: Any,
    surface_dry_static_energy: Any,
    surface_specific_humidity: Any,
    z0m: Any,
    z0h: Any,
    z0q: Any,
    buoyancy_flux: Any,
    *,
    u_curr: Any = None,
    v_curr: Any = None,
    init_zdl: Any = None,
    kitt: int = 3,
    pbl_height_m: float | None = None,
    config: MoninObukhovProfileConfigLike = None,
    constants: ThermodynamicConstantsLike = None,
    surface_constants: SurfaceLayerConstantsLike = None,
    chunks: Any = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: Any = None,
    policy: Any = None,
) -> Any:
    """Diagnose Monin-Obukhov stability and surface exchange coefficients via OpenIFS ``VEXCS``."""
    cfg = coerce_monin_obukhov_profile_config(config)
    pbl_arg = None if pbl_height_m is None else float(pbl_height_m)
    vals = resolve_config_fields(
        cfg,
        (
            ("kitt", _normalize_positive_int(kitt, "kitt"), 3, "kitt"),
            ("pbl_height_m", pbl_arg, None, "pbl_height_m"),
        ),
    )
    eff_kitt = int(vals["kitt"])
    eff_pbl = None if vals["pbl_height_m"] is None else float(vals["pbl_height_m"])
    resolved_constants = coerce_constants(constants)
    resolved_surface = coerce_surface_constants(surface_constants)
    native_fn = load_native_fn("physics_monin_obukhov_from_profile")

    def _kernel(*args: Any) -> tuple[Any, ...]:
        req = args[:13]
        uc, vc, iz = args[13], args[14], args[15]
        res = native_fn(
            *req,
            u_curr=uc,
            v_curr=vc,
            init_zdl=iz,
            kitt=eff_kitt,
            pbl_height_m=eff_pbl,
            constants=resolved_constants,
            surface_constants=resolved_surface,
        )
        return tuple(res[name] for name in _MO_PROFILE_FIELDS)

    return _run_surface_dict_op(
        u,
        (
            v,
            temperature,
            specific_humidity,
            pressure,
            geopotential,
            dry_static_energy,
            surface_dry_static_energy,
            surface_specific_humidity,
            z0m,
            z0h,
            z0q,
            buoyancy_flux,
            u_curr,
            v_curr,
            init_zdl,
        ),
        field_names=_MO_PROFILE_FIELDS,
        kernel=_kernel,
        operator="diagnose_monin_obukhov_from_profile",
        history_op=f"fullpos diagnose_monin_obukhov_from_profile(kitt={eff_kitt})",
        constants=resolved_constants,
        surface_constants=resolved_surface,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        policy=policy,
        input_units=(
            "wind_speed",
            "wind_speed",
            "temperature",
            "specific_humidity",
            "pressure",
            "geopotential",
            "specific_energy",
            "specific_energy",
            "specific_humidity",
            "height",
            "height",
            "height",
            None,
            "wind_speed",
            "wind_speed",
            "dimensionless",
        ),
        input_names=(
            "u",
            "v",
            "temperature",
            "specific_humidity",
            "pressure",
            "geopotential",
            "dry_static_energy",
            "surface_dry_static_energy",
            "surface_specific_humidity",
            "z0m",
            "z0h",
            "z0q",
            "buoyancy_flux",
            "u_curr",
            "v_curr",
            "init_zdl",
        ),
    )


def diagnose_sea_roughness(
    u_star: Any,
    *,
    charnock: float | None = None,
    sea_state_heat: bool = False,
    charnock_hq: float | None = None,
    constants: ThermodynamicConstantsLike = None,
    surface_constants: SurfaceLayerConstantsLike = None,
    chunks: Any = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: Any = None,
    policy: Any = None,
) -> tuple[Any, Any, Any]:
    """Compute OpenIFS CY49R1 sea roughness lengths ``(z0m, z0h, z0q)`` [m] (``VUPDZ0``)."""
    eff_charnock = None if charnock is None else float(charnock)
    eff_ssh = bool(sea_state_heat)
    eff_chq = None if charnock_hq is None else float(charnock_hq)
    resolved_constants = coerce_constants(constants)
    resolved_surface = coerce_surface_constants(surface_constants)
    native_fn = load_native_fn("physics_sea_roughness")
    z0m, z0h, z0q = run_pointwise_slabbed(
        u_star,
        kernel=lambda ustar_arr: native_fn(
            ustar_arr,
            charnock=eff_charnock,
            sea_state_heat=eff_ssh,
            charnock_hq=eff_chq,
            constants=resolved_constants,
            surface_constants=resolved_surface,
        ),
        operator="diagnose_sea_roughness",
        history_op=_append_domain_history(
            "fullpos diagnose_sea_roughness",
            "surface_constants",
            resolved_surface,
        ),
        constants=resolved_constants,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        policy=policy,
        output_names=("z0m", "z0h", "z0q"),
        n_outputs=3,
        input_units=("wind_speed",),
        input_names=("u_star",),
        output_units=("m", "m", "m"),
    )
    if keep_attrs:
        for name, out in zip(("z0m", "z0h", "z0q"), (z0m, z0h, z0q), strict=False):
            _set_da_attrs(out, _FIELD_ATTRS[name])
    return z0m, z0h, z0q


def diagnose_screen_level(
    u: Any,
    v: Any,
    specific_humidity: Any,
    geopotential: Any,
    surface_dry_static_energy: Any,
    dry_static_energy: Any,
    pressure: Any,
    z0m: Any,
    zdl_wind: Any,
    z0ms: Any,
    z0h: Any,
    z0q: Any,
    zdl: Any,
    surface_specific_humidity: Any,
    *,
    pblend: Any = None,
    fblend: Any = None,
    u_curr: Any = None,
    v_curr: Any = None,
    compute_wind: bool = True,
    constants: ThermodynamicConstantsLike = None,
    surface_constants: SurfaceLayerConstantsLike = None,
    moist_constants: MoistThermoConstantsLike = None,
    chunks: Any = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: Any = None,
    policy: Any = None,
) -> Any:
    """Compute OpenIFS CY49R1 screen-level 10 m winds and 2 m T/Td/q via ``SPPCFL``."""
    eff_wind = bool(compute_wind)
    resolved_constants = coerce_constants(constants)
    resolved_surface = coerce_surface_constants(surface_constants)
    resolved_moist = coerce_moist_constants(moist_constants)
    native_fn = load_native_fn("physics_screen_level")

    def _kernel(*args: Any) -> tuple[Any, ...]:
        req = args[:14]
        pb, fb, uc, vc = args[14], args[15], args[16], args[17]
        res = native_fn(
            *req,
            pblend=pb,
            fblend=fb,
            u_curr=uc,
            v_curr=vc,
            compute_wind=eff_wind,
            constants=resolved_constants,
            surface_constants=resolved_surface,
            moist_constants=resolved_moist,
        )
        return tuple(res[name] for name in _SCREEN_FIELDS)

    return _run_surface_dict_op(
        u,
        (
            v,
            specific_humidity,
            geopotential,
            surface_dry_static_energy,
            dry_static_energy,
            pressure,
            z0m,
            zdl_wind,
            z0ms,
            z0h,
            z0q,
            zdl,
            surface_specific_humidity,
            pblend,
            fblend,
            u_curr,
            v_curr,
        ),
        field_names=_SCREEN_FIELDS,
        kernel=_kernel,
        operator="diagnose_screen_level",
        history_op=_append_domain_history(
            f"fullpos diagnose_screen_level(compute_wind={eff_wind})",
            "moist_constants",
            resolved_moist,
        ),
        constants=resolved_constants,
        surface_constants=resolved_surface,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        policy=policy,
        input_units=(
            "wind_speed",
            "wind_speed",
            "specific_humidity",
            "geopotential",
            "specific_energy",
            "specific_energy",
            "pressure",
            "height",
            "dimensionless",
            "height",
            "height",
            "height",
            "dimensionless",
            "specific_humidity",
            "height",
            None,
            "wind_speed",
            "wind_speed",
        ),
        input_names=(
            "u",
            "v",
            "specific_humidity",
            "geopotential",
            "surface_dry_static_energy",
            "dry_static_energy",
            "pressure",
            "z0m",
            "zdl_wind",
            "z0ms",
            "z0h",
            "z0q",
            "zdl",
            "surface_specific_humidity",
            "pblend",
            "fblend",
            "u_curr",
            "v_curr",
        ),
    )


def diagnose_ocean_skin_temperature(
    ssr: Any,
    slr: Any,
    sshf: Any,
    slhf: Any,
    ewss: Any,
    nsss: Any,
    u: Any,
    v: Any,
    t_skin_prev: Any,
    sst: Any,
    *,
    u_stokes: Any = None,
    v_stokes: Any = None,
    dt_seconds: float = 900.0,
    cool_skin: bool = True,
    warm_layer: bool = True,
    langmuir: bool = True,
    config: OceanSkinConfigLike = None,
    constants: ThermodynamicConstantsLike = None,
    surface_constants: SurfaceLayerConstantsLike = None,
    chunks: Any = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: Any = None,
    policy: Any = None,
) -> Any:
    """Compute OpenIFS CY49R1 ocean cool-skin and warm-layer skin temperature via ``VOSKIN``."""
    cfg = coerce_ocean_skin_config(config)
    vals = resolve_config_fields(
        cfg,
        (
            ("dt_seconds", float(dt_seconds), 900.0, "dt_seconds"),
            ("cool_skin", bool(cool_skin), True, "cool_skin"),
            ("warm_layer", bool(warm_layer), True, "warm_layer"),
            ("langmuir", bool(langmuir), True, "langmuir"),
        ),
    )
    eff_dt = float(vals["dt_seconds"])
    eff_cool = bool(vals["cool_skin"])
    eff_warm = bool(vals["warm_layer"])
    eff_lang = bool(vals["langmuir"])
    resolved_constants = coerce_constants(constants)
    resolved_surface = coerce_surface_constants(surface_constants)
    native_fn = load_native_fn("physics_ocean_skin_temperature")

    def _kernel(*args: Any) -> tuple[Any, ...]:
        req = args[:10]
        ust, vst = args[10], args[11]
        res = native_fn(
            *req,
            u_stokes=ust,
            v_stokes=vst,
            dt_seconds=eff_dt,
            cool_skin=eff_cool,
            warm_layer=eff_warm,
            langmuir=eff_lang,
            constants=resolved_constants,
            surface_constants=resolved_surface,
        )
        return tuple(res[name] for name in _OCEAN_SKIN_FIELDS)

    return _run_surface_dict_op(
        ssr,
        (
            slr,
            sshf,
            slhf,
            ewss,
            nsss,
            u,
            v,
            t_skin_prev,
            sst,
            u_stokes,
            v_stokes,
        ),
        field_names=_OCEAN_SKIN_FIELDS,
        kernel=_kernel,
        operator="diagnose_ocean_skin_temperature",
        history_op="fullpos diagnose_ocean_skin_temperature",
        constants=resolved_constants,
        surface_constants=resolved_surface,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        policy=policy,
        input_units=(
            "energy_flux",
            "energy_flux",
            "energy_flux",
            "energy_flux",
            "stress",
            "stress",
            "wind_speed",
            "wind_speed",
            "temperature",
            "temperature",
            "wind_speed",
            "wind_speed",
        ),
        input_names=(
            "ssr",
            "slr",
            "sshf",
            "slhf",
            "ewss",
            "nsss",
            "u",
            "v",
            "t_skin_prev",
            "sst",
            "u_stokes",
            "v_stokes",
        ),
    )
