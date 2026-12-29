"""Pure-Rust OpenIFS CY50R1 land-surface & surface-energy-balance routines.

Covers all 7 stateless single-timestep CY50R1 routines:
- ``VSFLX`` (:func:`diagnose_surface_kinematic_fluxes`)
- ``VLAMSK`` (:func:`diagnose_skin_conductivity`)
- ``SURFSEB_CTL`` (:func:`diagnose_surface_energy_balance`)
- ``VSURF`` (:func:`diagnose_surface_canopy_resistance`)
- ``VEVAP`` (:func:`diagnose_surface_evap_partition`)
- ``CANALB`` (:func:`diagnose_urban_canyon_albedo`)
- ``SPPGUST`` (:func:`diagnose_surface_gust`)
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Union

import numpy as np

from .._resource_budget import PlannerPolicy, ResourceBudget, resource_budget
from .._units import convert_to_si
from .._vertical.config import (
    _ConfigMixin,
    _check_bool,
    _check_int,
    _check_pos,
    _coerce_config_obj,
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
from ._column_batch import _extract_eager_array, run_multi_field_column_op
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
    from .._fullpos_rs import LandSurfaceConstants as LandSurfaceConstants

LandSurfaceConstantsLike = Union["LandSurfaceConstants", Mapping[str, float], None]

_FIELD_ATTRS: dict[str, dict[str, str]] = {
    "kmfl": {"units": "m2 s-2", "long_name": "Surface kinematic momentum flux"},
    "khfl": {"units": "K m s-1", "long_name": "Surface kinematic sensible heat flux"},
    "kqfl": {"units": "kg kg-1 m s-1", "long_name": "Surface kinematic moisture flux"},
    "lamsk": {"units": "W m-2 K-1", "long_name": "Tiled skin-layer thermal conductivity"},
    "js": {"units": "W m-2", "long_name": "Tiled dry static energy surface flux"},
    "jq": {"units": "kg m-2 s-1", "long_name": "Tiled surface moisture flux"},
    "ssk": {"units": "J kg-1", "long_name": "Updated tiled skin dry static energy"},
    "tsk": {"units": "K", "long_name": "Updated tiled skin temperature"},
    "ssh": {"units": "W m-2", "long_name": "Tiled surface sensible heat flux"},
    "slh": {"units": "W m-2", "long_name": "Tiled surface latent heat flux"},
    "str": {"units": "W m-2", "long_name": "Tiled net thermal longwave radiation"},
    "g0": {"units": "W m-2", "long_name": "Tiled ground heat flux"},
    "sl": {"units": "J kg-1", "long_name": "Updated lowest-model-level dry static energy"},
    "ql": {"units": "kg kg-1", "long_name": "Updated lowest-model-level specific humidity"},
    "qs": {"units": "kg kg-1", "long_name": "Surface saturation specific humidity"},
    "dqs_dt": {
        "units": "kg kg-1 K-1",
        "long_name": "Temperature derivative of surface saturation specific humidity",
    },
    "qsam": {"units": "kg kg-1", "long_name": "Apparent surface specific humidity"},
    "cpts": {"units": "J kg-1", "long_name": "Surface dry static energy"},
    "wetb": {"units": "s m-1", "long_name": "Bare soil surface resistance"},
    "wetl": {"units": "s m-1", "long_name": "Low-vegetation canopy resistance"},
    "wetlu": {"units": "s m-1", "long_name": "Unstressed low-vegetation canopy resistance"},
    "weth": {"units": "s m-1", "long_name": "High-vegetation canopy resistance"},
    "weths": {"units": "s m-1", "long_name": "High-vegetation canopy resistance over snow"},
    "csat": {"units": "1", "long_name": "Evaporation weighting factor for saturation term"},
    "cair": {"units": "1", "long_name": "Evaporation weighting factor for atmospheric term"},
    "cptsu": {"units": "J kg-1", "long_name": "Unstressed surface dry static energy"},
    "csatu": {
        "units": "1",
        "long_name": "Unstressed evaporation weighting factor for saturation term",
    },
    "cairu": {
        "units": "1",
        "long_name": "Unstressed evaporation weighting factor for atmospheric term",
    },
    "csnw": {"units": "1", "long_name": "Snow/high-canopy evaporation weighting factor"},
    "canalb": {"units": "1", "long_name": "Urban canyon bulk solar albedo"},
    "gust": {"units": "m s-1", "long_name": "10 m turbulent wind gust speed"},
}

_VSFLX_FIELDS: tuple[str, ...] = ("kmfl", "khfl", "kqfl")
_VEVAP_FIELDS: tuple[str, ...] = ("cpts", "csat", "cair", "cptsu", "csatu", "cairu", "csnw")

_SURFSEB_OUTPUT_SPECS: tuple[tuple[str, str, str], ...] = (
    ("js", "full", "float"),
    ("jq", "full", "float"),
    ("ssk", "full", "float"),
    ("tsk", "full", "float"),
    ("ssh", "full", "float"),
    ("slh", "full", "float"),
    ("str", "full", "float"),
    ("g0", "full", "float"),
    ("sl", "sfc", "float"),
    ("ql", "sfc", "float"),
)

_VSURF_OUTPUT_SPECS: tuple[tuple[str, str, str], ...] = (
    ("qs", "sfc", "float"),
    ("dqs_dt", "sfc", "float"),
    ("qsam", "sfc", "float"),
    ("cpts", "sfc", "float"),
    ("wetb", "sfc", "float"),
    ("wetl", "sfc", "float"),
    ("wetlu", "sfc", "float"),
    ("weth", "sfc", "float"),
    ("weths", "sfc", "float"),
)

_TILE_DIM_CANDIDATES: tuple[str, ...] = ("tile", "ntile", "ntiles", "tiles")
_SOIL_DIM_CANDIDATES: tuple[str, ...] = (
    "soil_level",
    "soil_layer",
    "klevs",
    "soil_depth",
    "depth",
    "level",
    "lev",
)

@dataclass(frozen=True, slots=True)
class SkinConductivityInputs(_ConfigMixin):
    """Optional soil/snow/vegetation inputs for :func:`diagnose_skin_conductivity`."""

    snm_total: Any = None
    wsa_top: Any = None
    ksoty: Any = None
    rvlamskl: Any = None
    rvlamsksl: Any = None
    rvlamskh: Any = None
    rvlamsksh: Any = None
    rlambdadrym: Any = None
    rwsatm: Any = None
    rlamsat1m: Any = None


@dataclass(frozen=True, slots=True)
class SkinConductivityOptions(_ConfigMixin):
    """Structured options for :func:`diagnose_skin_conductivity`."""

    _LEGACY_FIELD_ALIASES: ClassVar[dict[str, str]] = {
        "dt": "time_step_s",
        "lsicoup": "sea_ice_coupled",
        "leskti5": "enable_tile5_snow_skin",
        "leskti8": "enable_tile8_bare_soil_skin",
    }

    time_step_s: float = 900.0
    sea_ice_coupled: bool = False
    enable_tile5_snow_skin: bool = True
    enable_tile8_bare_soil_skin: bool = True
    land_constants: LandSurfaceConstantsLike = None
    constants: ThermodynamicConstantsLike = None
    tile_dim: str | None = None
    axis: int = -1
    chunks: Any = None
    max_mem: int | float | str | None = None
    clamp_low_ram: bool | None = None
    num_threads: int | None = None
    keep_attrs: bool = True
    budget: ResourceBudget | None = None
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None

    @property
    def dt(self) -> float:
        return self.time_step_s

    @property
    def lsicoup(self) -> bool:
        return self.sea_ice_coupled

    @property
    def leskti5(self) -> bool:
        return self.enable_tile5_snow_skin

    @property
    def leskti8(self) -> bool:
        return self.enable_tile8_bare_soil_skin

    def __post_init__(self) -> None:
        _check_pos(self.time_step_s, "SkinConductivityOptions.time_step_s")
        _check_bool(self.sea_ice_coupled, "SkinConductivityOptions.sea_ice_coupled")
        _check_bool(self.enable_tile5_snow_skin, "SkinConductivityOptions.enable_tile5_snow_skin")
        _check_bool(
            self.enable_tile8_bare_soil_skin, "SkinConductivityOptions.enable_tile8_bare_soil_skin"
        )
        _check_bool(self.keep_attrs, "SkinConductivityOptions.keep_attrs")


@dataclass(frozen=True, slots=True)
class SurfaceEnergyBalanceInputs(_ConfigMixin):
    """Structured meteorological inputs for :func:`diagnose_surface_energy_balance`."""

    sskm1m: Any = None
    tskm1m: Any = None
    qskm1m: Any = None
    dqsdt: Any = None
    rhochu: Any = None
    rhocqu: Any = None
    alphal: Any = None
    alphas: Any = None
    ssrfl: Any = None
    frti: Any = None
    tsrf: Any = None
    lamsk: Any = None
    slrfl: Any = None
    tskrad: Any = None
    emis: Any = None
    asl: Any = None
    bsl: Any = None
    aql: Any = None
    bql: Any = None
    hlice: Any = None


@dataclass(frozen=True, slots=True)
class SurfaceEnergyBalanceOptions(_ConfigMixin):
    """Structured options for :func:`diagnose_surface_energy_balance`."""

    _LEGACY_FIELD_ALIASES: ClassVar[dict[str, str]] = {
        "lelwdd": "use_longwave_downward_difference",
        "lelwtl": "use_tiled_longwave",
    }

    use_longwave_downward_difference: bool = False
    use_tiled_longwave: bool = False
    land_constants: LandSurfaceConstantsLike = None
    constants: ThermodynamicConstantsLike = None
    tile_dim: str | None = None
    axis: int = -1
    chunks: Any = None
    max_mem: int | float | str | None = None
    clamp_low_ram: bool | None = None
    num_threads: int | None = None
    keep_attrs: bool = True
    budget: ResourceBudget | None = None
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None

    @property
    def lelwdd(self) -> bool:
        return self.use_longwave_downward_difference

    @property
    def lelwtl(self) -> bool:
        return self.use_tiled_longwave

    def __post_init__(self) -> None:
        _check_bool(
            self.use_longwave_downward_difference,
            "SurfaceEnergyBalanceOptions.use_longwave_downward_difference",
        )
        _check_bool(self.use_tiled_longwave, "SurfaceEnergyBalanceOptions.use_tiled_longwave")
        _check_bool(self.keep_attrs, "SurfaceEnergyBalanceOptions.keep_attrs")


@dataclass(frozen=True, slots=True)
class CanopyResistanceInputs(_ConfigMixin):
    """Optional vegetation/soil inputs for :func:`diagnose_surface_canopy_resistance`."""

    soil_depths: Any = None
    rvcovl: Any = None
    rvcovh: Any = None
    rvhstrl: Any = None
    rvhstrh: Any = None
    rvrsminl: Any = None
    rvrsminh: Any = None
    rvrsminb: Any = None
    wetb_in: Any = None
    wetl_in: Any = None
    wetlu_in: Any = None
    weth_in: Any = None
    weths_in: Any = None


@dataclass(frozen=True, slots=True)
class CanopyResistanceOptions(_ConfigMixin):
    """Structured options for :func:`diagnose_surface_canopy_resistance`."""

    _LEGACY_FIELD_ALIASES: ClassVar[dict[str, str]] = {
        "leocsa": "use_ocean_salinity_correction",
        "levgen": "use_van_genuchten",
        "leurban": "use_urban_tile",
    }

    tile: int = 4
    use_ocean_salinity_correction: bool = False
    use_van_genuchten: bool = True
    use_urban_tile: bool = True
    land_constants: LandSurfaceConstantsLike = None
    moist_constants: MoistThermoConstantsLike = None
    constants: ThermodynamicConstantsLike = None
    soil_dim: str | None = None
    axis: int = -1
    chunks: Any = None
    max_mem: int | float | str | None = None
    clamp_low_ram: bool | None = None
    num_threads: int | None = None
    keep_attrs: bool = True
    budget: ResourceBudget | None = None
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None

    @property
    def leocsa(self) -> bool:
        return self.use_ocean_salinity_correction

    @property
    def levgen(self) -> bool:
        return self.use_van_genuchten

    @property
    def leurban(self) -> bool:
        return self.use_urban_tile

    def __post_init__(self) -> None:
        _check_int(self.tile, "CanopyResistanceOptions.tile", min_val=1)
        _check_bool(
            self.use_ocean_salinity_correction,
            "CanopyResistanceOptions.use_ocean_salinity_correction",
        )
        _check_bool(self.use_van_genuchten, "CanopyResistanceOptions.use_van_genuchten")
        _check_bool(self.use_urban_tile, "CanopyResistanceOptions.use_urban_tile")
        _check_bool(self.keep_attrs, "CanopyResistanceOptions.keep_attrs")


SkinConductivityInputsLike = Union[SkinConductivityInputs, Mapping[str, Any], None]
SkinConductivityOptionsLike = Union[SkinConductivityOptions, Mapping[str, Any], str, None]
SurfaceEnergyBalanceInputsLike = Union[SurfaceEnergyBalanceInputs, Mapping[str, Any], None]
SurfaceEnergyBalanceOptionsLike = Union[SurfaceEnergyBalanceOptions, Mapping[str, Any], str, None]
CanopyResistanceInputsLike = Union[CanopyResistanceInputs, Mapping[str, Any], None]
CanopyResistanceOptionsLike = Union[CanopyResistanceOptions, Mapping[str, Any], str, None]

__all__ = [
    "CanopyResistanceInputs",
    "CanopyResistanceInputsLike",
    "CanopyResistanceOptions",
    "CanopyResistanceOptionsLike",
    "LandSurfaceConstants",
    "LandSurfaceConstantsLike",
    "SkinConductivityInputs",
    "SkinConductivityInputsLike",
    "SkinConductivityOptions",
    "SkinConductivityOptionsLike",
    "SurfaceEnergyBalanceInputs",
    "SurfaceEnergyBalanceInputsLike",
    "SurfaceEnergyBalanceOptions",
    "SurfaceEnergyBalanceOptionsLike",
    "coerce_land_surface_constants",
    "diagnose_skin_conductivity",
    "diagnose_surface_canopy_resistance",
    "diagnose_surface_energy_balance",
    "diagnose_surface_evap_partition",
    "diagnose_surface_gust",
    "diagnose_surface_kinematic_fluxes",
    "diagnose_urban_canyon_albedo",
]


def __getattr__(name: str) -> Any:
    if name == "LandSurfaceConstants":
        val = load_native_fn("LandSurfaceConstants")
        globals()["LandSurfaceConstants"] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def coerce_land_surface_constants(
    land_constants: LandSurfaceConstantsLike,
) -> LandSurfaceConstants | None:
    """Normalize ``land_constants`` to a validated bundle or ``None`` for defaults."""
    return _coerce_domain_constants(land_constants, "LandSurfaceConstants", "land_constants")


def _resolve_budget(
    budget: ResourceBudget | None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None,
    max_mem: int | float | str | None,
    clamp_low_ram: bool | None,
) -> ResourceBudget | None:
    if budget is None and policy is None and max_mem is None and clamp_low_ram is None:
        return None
    return resource_budget(
        budget,
        max_mem=max_mem,
        clamp_low_ram=clamp_low_ram,
        policy=policy,
    ).budget


def _validate_tile(tile: int) -> int:
    if isinstance(tile, bool) or not isinstance(tile, (int, np.integer)):
        raise TypeError(f"tile must be an integer in 1..=10, got {type(tile).__name__!r}")
    t = int(tile)
    if not (1 <= t <= 10):
        raise ValueError(f"tile must be in 1..=10, got {t}")
    return t


def _validate_pos_scalar(val: float, name: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float, np.number)):
        raise TypeError(f"{name} must be a positive float, got {type(val).__name__!r}")
    out = float(val)
    if not np.isfinite(out) or out <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {out}")
    return out


def _resolve_axis_dim(
    primary: Any,
    explicit_dim: str | None,
    *,
    candidates: Sequence[str],
    axis: int,
    dim_kwarg_name: str,
) -> str | None:
    if not is_dataarray(primary):
        return explicit_dim
    if explicit_dim is not None:
        if explicit_dim not in primary.dims:
            raise ValueError(
                f"{dim_kwarg_name} {explicit_dim!r} not found in DataArray dimensions {primary.dims}"
            )
        return explicit_dim
    for cand in candidates:
        if cand in primary.dims:
            return cand
    if primary.ndim >= 1:
        ax = axis if axis >= 0 else axis + primary.ndim
        if 0 <= ax < primary.ndim:
            return str(primary.dims[ax])
    return None


def _wrap_multi_outputs(
    outputs: tuple[Any, ...],
    names: Sequence[str],
    *,
    keep_attrs: bool,
    hist: str,
    resolved_consts: Any,
) -> Any:
    if is_dataarray(outputs[0]):
        xr_mod = import_xarray()
        data_vars = {}
        for name, da in zip(names, outputs):
            if keep_attrs and name in _FIELD_ATTRS:
                _set_da_attrs(da, _FIELD_ATTRS[name])
            data_vars[name] = da
        ds_attrs = (
            append_history({}, format_history_with_constants(hist, resolved_consts))
            if keep_attrs
            else {}
        )
        return xr_mod.Dataset(data_vars, attrs=ds_attrs)
    return dict(zip(names, outputs))


def diagnose_surface_kinematic_fluxes(
    u: Any,
    v: Any,
    t: Any,
    q: Any,
    ps: Any,
    cptgz_lev: Any,
    cpts: Any,
    qs: Any,
    cfm: Any,
    cfh: Any,
    cfq: Any,
    cair: Any,
    csat: Any,
    *,
    u_curr: Any = None,
    v_curr: Any = None,
    dt: float = 900.0,
    rvdifts: float = 1.5,
    land_constants: LandSurfaceConstantsLike = None,
    constants: ThermodynamicConstantsLike = None,
    chunks: Any = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
) -> Any:
    """Diagnose surface kinematic fluxes ``(kmfl, khfl, kqfl)`` via OpenIFS CY50R1 ``VSFLX``."""
    eff_dt = _validate_pos_scalar(dt, "dt")
    eff_rvdifts = _validate_pos_scalar(rvdifts, "rvdifts")
    resolved_ls = coerce_land_surface_constants(land_constants)
    resolved_consts = coerce_constants(constants)
    resolved_budget = _resolve_budget(budget, policy, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_surface_kinematic_fluxes")

    hist = _append_domain_history(
        f"fullpos diagnose_surface_kinematic_fluxes(dt={eff_dt:g}, rvdifts={eff_rvdifts:g})",
        "land_constants",
        resolved_ls,
    )
    prim, extras = _prepare_pointwise_inputs(
        u,
        (v, t, q, ps, cptgz_lev, cpts, qs, cfm, cfh, cfq, cair, csat, u_curr, v_curr),
    )

    def _kernel(*args: Any) -> tuple[Any, ...]:
        res = native_fn(
            *args[:13],
            u_curr=args[13],
            v_curr=args[14],
            dt=eff_dt,
            rvdifts=eff_rvdifts,
            land_constants=resolved_ls,
            constants=resolved_consts,
        )
        return tuple(res[name] for name in _VSFLX_FIELDS)

    outputs = run_pointwise_slabbed(
        prim,
        extra_inputs=extras,
        kernel=_kernel,
        operator="diagnose_surface_kinematic_fluxes",
        history_op=hist,
        constants=resolved_consts,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        output_names=_VSFLX_FIELDS,
        n_outputs=len(_VSFLX_FIELDS),
        input_units=(
            "wind_speed",
            "wind_speed",
            "temperature",
            "specific_humidity",
            "pressure",
            "specific_energy",
            "specific_energy",
            "specific_humidity",
            None,
            None,
            None,
            "dimensionless",
            "dimensionless",
            "wind_speed",
            "wind_speed",
        ),
        input_names=(
            "u",
            "v",
            "t",
            "q",
            "ps",
            "cptgz_lev",
            "cpts",
            "qs",
            "cfm",
            "cfh",
            "cfq",
            "cair",
            "csat",
            "u_curr",
            "v_curr",
        ),
        output_units=tuple(_FIELD_ATTRS[n]["units"] for n in _VSFLX_FIELDS),
    )
    return _wrap_multi_outputs(
        outputs,
        _VSFLX_FIELDS,
        keep_attrs=keep_attrs,
        hist=hist,
        resolved_consts=resolved_consts,
    )


def diagnose_skin_conductivity(
    tskm1m: Any,
    tsrf: Any,
    snm_top: Any,
    rsn_top: Any,
    ldsice: Any,
    ktvl: Any,
    ktvh: Any,
    *,
    snm_total: Any = None,
    wsa_top: Any = None,
    ksoty: Any = None,
    rvlamskl: Any = None,
    rvlamsksl: Any = None,
    rvlamskh: Any = None,
    rvlamsksh: Any = None,
    rlambdadrym: Any = None,
    rwsatm: Any = None,
    rlamsat1m: Any = None,
    dt: float = 900.0,
    lsicoup: bool = False,
    leskti5: bool = True,
    leskti8: bool = True,
    land_constants: LandSurfaceConstantsLike = None,
    constants: ThermodynamicConstantsLike = None,
    tile_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    inputs: SkinConductivityInputsLike = None,
    options: SkinConductivityOptionsLike = None,
) -> Any:
    """Diagnose tiled skin-layer thermal conductivity ``lamsk`` [W m-2 K-1] via OpenIFS CY50R1 ``VLAMSK``."""
    inp = _coerce_config_obj(inputs, SkinConductivityInputs, SkinConductivityInputs(), name="inputs")
    if inp is not None:
        iv = resolve_config_fields(
            inp,
            (
                ("snm_total", snm_total, None, "snm_total"),
                ("wsa_top", wsa_top, None, "wsa_top"),
                ("ksoty", ksoty, None, "ksoty"),
                ("rvlamskl", rvlamskl, None, "rvlamskl"),
                ("rvlamsksl", rvlamsksl, None, "rvlamsksl"),
                ("rvlamskh", rvlamskh, None, "rvlamskh"),
                ("rvlamsksh", rvlamsksh, None, "rvlamsksh"),
                ("rlambdadrym", rlambdadrym, None, "rlambdadrym"),
                ("rwsatm", rwsatm, None, "rwsatm"),
                ("rlamsat1m", rlamsat1m, None, "rlamsat1m"),
            ),
            config_name="inputs",
        )
        snm_total, wsa_top, ksoty = iv["snm_total"], iv["wsa_top"], iv["ksoty"]
        rvlamskl, rvlamsksl = iv["rvlamskl"], iv["rvlamsksl"]
        rvlamskh, rvlamsksh = iv["rvlamskh"], iv["rvlamsksh"]
        rlambdadrym, rwsatm, rlamsat1m = iv["rlambdadrym"], iv["rwsatm"], iv["rlamsat1m"]
    opts = _coerce_config_obj(options, SkinConductivityOptions, SkinConductivityOptions(), name="options")
    if opts is not None:
        ov = resolve_config_fields(
            opts,
            (
                ("time_step_s", float(dt), 900.0, "dt"),
                ("sea_ice_coupled", bool(lsicoup), False, "lsicoup"),
                ("enable_tile5_snow_skin", bool(leskti5), True, "leskti5"),
                ("enable_tile8_bare_soil_skin", bool(leskti8), True, "leskti8"),
                ("land_constants", land_constants, None, "land_constants"),
                ("constants", constants, None, "constants"),
                ("tile_dim", tile_dim, None, "tile_dim"),
                ("axis", axis, -1, "axis"),
                ("chunks", chunks, None, "chunks"),
                ("max_mem", max_mem, None, "max_mem"),
                ("clamp_low_ram", clamp_low_ram, None, "clamp_low_ram"),
                ("num_threads", num_threads, None, "num_threads"),
                ("keep_attrs", keep_attrs, True, "keep_attrs"),
                ("budget", budget, None, "budget"),
                ("policy", policy, None, "policy"),
            ),
            config_name="options",
        )
        dt, lsicoup = float(ov["time_step_s"]), bool(ov["sea_ice_coupled"])
        leskti5 = bool(ov["enable_tile5_snow_skin"])
        leskti8 = bool(ov["enable_tile8_bare_soil_skin"])
        land_constants, constants = ov["land_constants"], ov["constants"]
        tile_dim, axis, chunks = ov["tile_dim"], int(ov["axis"]), ov["chunks"]
        max_mem, clamp_low_ram = ov["max_mem"], ov["clamp_low_ram"]
        num_threads, keep_attrs = ov["num_threads"], bool(ov["keep_attrs"])
        budget, policy = ov["budget"], ov["policy"]
    eff_dt = _validate_pos_scalar(dt, "dt")
    resolved_ls = coerce_land_surface_constants(land_constants)
    resolved_consts = coerce_constants(constants)
    resolved_budget = _resolve_budget(budget, policy, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_skin_conductivity")
    vdim = _resolve_axis_dim(
        tskm1m, tile_dim, candidates=_TILE_DIM_CANDIDATES, axis=axis, dim_kwarg_name="tile_dim"
    )
    hist = _append_domain_history(
        f"fullpos diagnose_skin_conductivity(dt={eff_dt:g}, lsicoup={bool(lsicoup)})",
        "land_constants",
        resolved_ls,
    )

    def _kernel(
        full_2d: dict[str, np.ndarray],
        _half_2d: dict[str, np.ndarray],
        sfc_1d: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        out = native_fn(
            full_2d["tskm1m"],
            full_2d["tsrf"],
            sfc_1d["snm_top"],
            sfc_1d["rsn_top"],
            sfc_1d["ldsice"],
            sfc_1d["ktvl"],
            sfc_1d["ktvh"],
            snm_total=sfc_1d.get("snm_total"),
            wsa_top=sfc_1d.get("wsa_top"),
            ksoty=sfc_1d.get("ksoty"),
            rvlamskl=sfc_1d.get("rvlamskl"),
            rvlamsksl=sfc_1d.get("rvlamsksl"),
            rvlamskh=sfc_1d.get("rvlamskh"),
            rvlamsksh=sfc_1d.get("rvlamsksh"),
            rlambdadrym=sfc_1d.get("rlambdadrym"),
            rwsatm=sfc_1d.get("rwsatm"),
            rlamsat1m=sfc_1d.get("rlamsat1m"),
            dt=eff_dt,
            lsicoup=bool(lsicoup),
            leskti5=bool(leskti5),
            leskti8=bool(leskti8),
            land_constants=resolved_ls,
            constants=resolved_consts,
        )
        return {"lamsk": out}

    res = run_multi_field_column_op(
        tskm1m,
        full_items=[("tskm1m", tskm1m, "float"), ("tsrf", tsrf, "float")],
        half_items=[],
        sfc_items=[
            ("snm_top", snm_top, "float"),
            ("rsn_top", rsn_top, "float"),
            ("ldsice", ldsice, "bool"),
            ("ktvl", ktvl, "u8"),
            ("ktvh", ktvh, "u8"),
            ("snm_total", snm_total, "float"),
            ("wsa_top", wsa_top, "float"),
            ("ksoty", ksoty, "u8"),
            ("rvlamskl", rvlamskl, "float"),
            ("rvlamsksl", rvlamsksl, "float"),
            ("rvlamskh", rvlamskh, "float"),
            ("rvlamsksh", rvlamsksh, "float"),
            ("rlambdadrym", rlambdadrym, "float"),
            ("rwsatm", rwsatm, "float"),
            ("rlamsat1m", rlamsat1m, "float"),
        ],
        kernel=_kernel,
        output_specs=[("lamsk", "full", "float")],
        field_attrs={"lamsk": _FIELD_ATTRS["lamsk"]},
        vertical_dim=vdim,
        half_level_dim=None,
        axis=axis,
        chunks=chunks,
        n_fields=10,
        operator="diagnose_skin_conductivity",
        history_op=hist,
        resolved_constants=resolved_consts,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        input_units={
            "tskm1m": "temperature",
            "tsrf": "temperature",
            "rsn_top": "density",
            "rvlamskl": "heat_conductivity",
            "rvlamsksl": "heat_conductivity",
            "rvlamskh": "heat_conductivity",
            "rvlamsksh": "heat_conductivity",
        },
    )
    return res["lamsk"]


def diagnose_surface_energy_balance(
    sskm1m: Any = None,
    tskm1m: Any = None,
    qskm1m: Any = None,
    dqsdt: Any = None,
    rhochu: Any = None,
    rhocqu: Any = None,
    alphal: Any = None,
    alphas: Any = None,
    ssrfl: Any = None,
    frti: Any = None,
    tsrf: Any = None,
    lamsk: Any = None,
    slrfl: Any = None,
    tskrad: Any = None,
    emis: Any = None,
    asl: Any = None,
    bsl: Any = None,
    aql: Any = None,
    bql: Any = None,
    *,
    hlice: Any = None,
    lelwdd: bool = False,
    lelwtl: bool = False,
    land_constants: LandSurfaceConstantsLike = None,
    constants: ThermodynamicConstantsLike = None,
    tile_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    inputs: SurfaceEnergyBalanceInputsLike = None,
    options: SurfaceEnergyBalanceOptionsLike = None,
) -> dict[str, Any]:
    """Diagnose tiled surface energy balance & skin temperatures via OpenIFS CY50R1 ``SURFSEB_CTL``."""
    inp = _coerce_config_obj(
        inputs, SurfaceEnergyBalanceInputs, SurfaceEnergyBalanceInputs(), name="inputs"
    )
    if inp is not None:
        iv = resolve_config_fields(
            inp,
            (
                ("sskm1m", sskm1m, None, "sskm1m"),
                ("tskm1m", tskm1m, None, "tskm1m"),
                ("qskm1m", qskm1m, None, "qskm1m"),
                ("dqsdt", dqsdt, None, "dqsdt"),
                ("rhochu", rhochu, None, "rhochu"),
                ("rhocqu", rhocqu, None, "rhocqu"),
                ("alphal", alphal, None, "alphal"),
                ("alphas", alphas, None, "alphas"),
                ("ssrfl", ssrfl, None, "ssrfl"),
                ("frti", frti, None, "frti"),
                ("tsrf", tsrf, None, "tsrf"),
                ("lamsk", lamsk, None, "lamsk"),
                ("slrfl", slrfl, None, "slrfl"),
                ("tskrad", tskrad, None, "tskrad"),
                ("emis", emis, None, "emis"),
                ("asl", asl, None, "asl"),
                ("bsl", bsl, None, "bsl"),
                ("aql", aql, None, "aql"),
                ("bql", bql, None, "bql"),
                ("hlice", hlice, None, "hlice"),
            ),
            config_name="inputs",
        )
        sskm1m, tskm1m, qskm1m, dqsdt = iv["sskm1m"], iv["tskm1m"], iv["qskm1m"], iv["dqsdt"]
        rhochu, rhocqu, alphal, alphas = iv["rhochu"], iv["rhocqu"], iv["alphal"], iv["alphas"]
        ssrfl, frti, tsrf, lamsk = iv["ssrfl"], iv["frti"], iv["tsrf"], iv["lamsk"]
        slrfl, tskrad, emis, asl = iv["slrfl"], iv["tskrad"], iv["emis"], iv["asl"]
        bsl, aql, bql, hlice = iv["bsl"], iv["aql"], iv["bql"], iv["hlice"]
    missing_req = [
        name
        for name, val in (
            ("sskm1m", sskm1m), ("tskm1m", tskm1m), ("qskm1m", qskm1m), ("dqsdt", dqsdt),
            ("rhochu", rhochu), ("rhocqu", rhocqu), ("alphal", alphal), ("alphas", alphas),
            ("ssrfl", ssrfl), ("frti", frti), ("tsrf", tsrf), ("lamsk", lamsk),
            ("slrfl", slrfl), ("tskrad", tskrad), ("emis", emis), ("asl", asl),
            ("bsl", bsl), ("aql", aql), ("bql", bql),
        )
        if val is None
    ]
    if missing_req:
        raise ValueError(
            f"diagnose_surface_energy_balance missing required field(s): {', '.join(missing_req)}"
        )
    opts = _coerce_config_obj(
        options, SurfaceEnergyBalanceOptions, SurfaceEnergyBalanceOptions(), name="options"
    )
    if opts is not None:
        ov = resolve_config_fields(
            opts,
            (
                ("use_longwave_downward_difference", bool(lelwdd), False, "lelwdd"),
                ("use_tiled_longwave", bool(lelwtl), False, "lelwtl"),
                ("land_constants", land_constants, None, "land_constants"),
                ("constants", constants, None, "constants"),
                ("tile_dim", tile_dim, None, "tile_dim"),
                ("axis", axis, -1, "axis"),
                ("chunks", chunks, None, "chunks"),
                ("max_mem", max_mem, None, "max_mem"),
                ("clamp_low_ram", clamp_low_ram, None, "clamp_low_ram"),
                ("num_threads", num_threads, None, "num_threads"),
                ("keep_attrs", keep_attrs, True, "keep_attrs"),
                ("budget", budget, None, "budget"),
                ("policy", policy, None, "policy"),
            ),
            config_name="options",
        )
        lelwdd = bool(ov["use_longwave_downward_difference"])
        lelwtl = bool(ov["use_tiled_longwave"])
        land_constants, constants = ov["land_constants"], ov["constants"]
        tile_dim, axis, chunks = ov["tile_dim"], int(ov["axis"]), ov["chunks"]
        max_mem, clamp_low_ram = ov["max_mem"], ov["clamp_low_ram"]
        num_threads, keep_attrs = ov["num_threads"], bool(ov["keep_attrs"])
        budget, policy = ov["budget"], ov["policy"]
    resolved_ls = coerce_land_surface_constants(land_constants)
    resolved_consts = coerce_constants(constants)
    resolved_budget = _resolve_budget(budget, policy, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_surface_energy_balance")
    vdim = _resolve_axis_dim(
        tskm1m, tile_dim, candidates=_TILE_DIM_CANDIDATES, axis=axis, dim_kwarg_name="tile_dim"
    )
    hist = _append_domain_history(
        f"fullpos diagnose_surface_energy_balance(lelwdd={bool(lelwdd)}, lelwtl={bool(lelwtl)})",
        "land_constants",
        resolved_ls,
    )

    def _kernel(
        full_2d: dict[str, np.ndarray],
        _half_2d: dict[str, np.ndarray],
        sfc_1d: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        return native_fn(
            full_2d["sskm1m"],
            full_2d["tskm1m"],
            full_2d["qskm1m"],
            full_2d["dqsdt"],
            full_2d["rhochu"],
            full_2d["rhocqu"],
            full_2d["alphal"],
            full_2d["alphas"],
            full_2d["ssrfl"],
            full_2d["frti"],
            full_2d["tsrf"],
            full_2d["lamsk"],
            sfc_1d["slrfl"],
            sfc_1d["tskrad"],
            sfc_1d["emis"],
            sfc_1d["asl"],
            sfc_1d["bsl"],
            sfc_1d["aql"],
            sfc_1d["bql"],
            hlice=sfc_1d.get("hlice"),
            lelwdd=bool(lelwdd),
            lelwtl=bool(lelwtl),
            land_constants=resolved_ls,
            constants=resolved_consts,
        )

    return run_multi_field_column_op(
        tskm1m,
        full_items=[
            ("sskm1m", sskm1m, "float"),
            ("tskm1m", tskm1m, "float"),
            ("qskm1m", qskm1m, "float"),
            ("dqsdt", dqsdt, "float"),
            ("rhochu", rhochu, "float"),
            ("rhocqu", rhocqu, "float"),
            ("alphal", alphal, "float"),
            ("alphas", alphas, "float"),
            ("ssrfl", ssrfl, "float"),
            ("frti", frti, "float"),
            ("tsrf", tsrf, "float"),
            ("lamsk", lamsk, "float"),
        ],
        half_items=[],
        sfc_items=[
            ("slrfl", slrfl, "float"),
            ("tskrad", tskrad, "float"),
            ("emis", emis, "float"),
            ("asl", asl, "float"),
            ("bsl", bsl, "float"),
            ("aql", aql, "float"),
            ("bql", bql, "float"),
            ("hlice", hlice, "float"),
        ],
        kernel=_kernel,
        output_specs=_SURFSEB_OUTPUT_SPECS,
        field_attrs=_FIELD_ATTRS,
        vertical_dim=vdim,
        half_level_dim=None,
        axis=axis,
        chunks=chunks,
        n_fields=24,
        operator="diagnose_surface_energy_balance",
        history_op=hist,
        resolved_constants=resolved_consts,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        input_units={
            "sskm1m": "specific_energy",
            "tskm1m": "temperature",
            "qskm1m": "specific_humidity",
            "ssrfl": "energy_flux",
            "frti": "dimensionless",
            "tsrf": "temperature",
            "lamsk": "heat_conductivity",
            "slrfl": "energy_flux",
            "tskrad": "temperature",
            "emis": "dimensionless",
            "hlice": "height",
        },
    )


def diagnose_surface_canopy_resistance(
    wsa_m1m: Any,
    tsa_m1m: Any,
    t_lev: Any,
    q_lev: Any,
    p_surf: Any,
    tsk_m1m: Any,
    srfd: Any,
    raq: Any,
    plail: Any,
    plaih: Any,
    frti_7: Any,
    frti_8: Any,
    frti_9: Any,
    ktvl: Any,
    ktvh: Any,
    ksoty: Any,
    *,
    soil_depths: Any = None,
    rvcovl: Any = None,
    rvcovh: Any = None,
    rvhstrl: Any = None,
    rvhstrh: Any = None,
    rvrsminl: Any = None,
    rvrsminh: Any = None,
    rvrsminb: Any = None,
    wetb_in: Any = None,
    wetl_in: Any = None,
    wetlu_in: Any = None,
    weth_in: Any = None,
    weths_in: Any = None,
    tile: int = 4,
    leocsa: bool = False,
    levgen: bool = True,
    leurban: bool = True,
    land_constants: LandSurfaceConstantsLike = None,
    moist_constants: MoistThermoConstantsLike = None,
    constants: ThermodynamicConstantsLike = None,
    soil_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    inputs: CanopyResistanceInputsLike = None,
    options: CanopyResistanceOptionsLike = None,
) -> dict[str, Any]:
    """Diagnose Jarvis-Stewart canopy/soil resistances and apparent surface humidity via CY50R1 ``VSURF`` (``LEAGS=.FALSE.``)."""
    inp = _coerce_config_obj(inputs, CanopyResistanceInputs, CanopyResistanceInputs(), name="inputs")
    if inp is not None:
        iv = resolve_config_fields(
            inp,
            (
                ("soil_depths", soil_depths, None, "soil_depths"),
                ("rvcovl", rvcovl, None, "rvcovl"),
                ("rvcovh", rvcovh, None, "rvcovh"),
                ("rvhstrl", rvhstrl, None, "rvhstrl"),
                ("rvhstrh", rvhstrh, None, "rvhstrh"),
                ("rvrsminl", rvrsminl, None, "rvrsminl"),
                ("rvrsminh", rvrsminh, None, "rvrsminh"),
                ("rvrsminb", rvrsminb, None, "rvrsminb"),
                ("wetb_in", wetb_in, None, "wetb_in"),
                ("wetl_in", wetl_in, None, "wetl_in"),
                ("wetlu_in", wetlu_in, None, "wetlu_in"),
                ("weth_in", weth_in, None, "weth_in"),
                ("weths_in", weths_in, None, "weths_in"),
            ),
            config_name="inputs",
        )
        soil_depths, rvcovl, rvcovh = iv["soil_depths"], iv["rvcovl"], iv["rvcovh"]
        rvhstrl, rvhstrh = iv["rvhstrl"], iv["rvhstrh"]
        rvrsminl, rvrsminh, rvrsminb = iv["rvrsminl"], iv["rvrsminh"], iv["rvrsminb"]
        wetb_in, wetl_in, wetlu_in = iv["wetb_in"], iv["wetl_in"], iv["wetlu_in"]
        weth_in, weths_in = iv["weth_in"], iv["weths_in"]
    opts = _coerce_config_obj(options, CanopyResistanceOptions, CanopyResistanceOptions(), name="options")
    if opts is not None:
        ov = resolve_config_fields(
            opts,
            (
                ("tile", tile, 4, "tile"),
                ("use_ocean_salinity_correction", bool(leocsa), False, "leocsa"),
                ("use_van_genuchten", bool(levgen), True, "levgen"),
                ("use_urban_tile", bool(leurban), True, "leurban"),
                ("land_constants", land_constants, None, "land_constants"),
                ("moist_constants", moist_constants, None, "moist_constants"),
                ("constants", constants, None, "constants"),
                ("soil_dim", soil_dim, None, "soil_dim"),
                ("axis", axis, -1, "axis"),
                ("chunks", chunks, None, "chunks"),
                ("max_mem", max_mem, None, "max_mem"),
                ("clamp_low_ram", clamp_low_ram, None, "clamp_low_ram"),
                ("num_threads", num_threads, None, "num_threads"),
                ("keep_attrs", keep_attrs, True, "keep_attrs"),
                ("budget", budget, None, "budget"),
                ("policy", policy, None, "policy"),
            ),
            config_name="options",
        )
        tile = int(ov["tile"])
        leocsa = bool(ov["use_ocean_salinity_correction"])
        levgen = bool(ov["use_van_genuchten"])
        leurban = bool(ov["use_urban_tile"])
        land_constants, moist_constants = ov["land_constants"], ov["moist_constants"]
        constants, soil_dim, axis = ov["constants"], ov["soil_dim"], int(ov["axis"])
        chunks, max_mem, clamp_low_ram = ov["chunks"], ov["max_mem"], ov["clamp_low_ram"]
        num_threads, keep_attrs = ov["num_threads"], bool(ov["keep_attrs"])
        budget, policy = ov["budget"], ov["policy"]
    eff_tile = _validate_tile(tile)
    resolved_ls = coerce_land_surface_constants(land_constants)
    resolved_mc = coerce_moist_constants(moist_constants)
    resolved_consts = coerce_constants(constants)
    resolved_budget = _resolve_budget(budget, policy, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_surface_canopy_resistance")
    vdim = _resolve_axis_dim(
        wsa_m1m, soil_dim, candidates=_SOIL_DIM_CANDIDATES, axis=axis, dim_kwarg_name="soil_dim"
    )
    if soil_depths is not None:
        soil_depths, _ = convert_to_si(soil_depths, "height", name="soil_depths")
    soil_d_arr = (
        None
        if soil_depths is None
        else np.ascontiguousarray(_extract_eager_array(soil_depths), dtype=np.float64)
    )
    if soil_d_arr is not None and soil_d_arr.ndim != 1:
        raise ValueError(f"soil_depths must be 1D, got shape {soil_d_arr.shape!r}")

    hist = _append_domain_history(
        f"fullpos diagnose_surface_canopy_resistance(tile={eff_tile}, levgen={bool(levgen)})",
        "land_constants",
        resolved_ls,
    )
    hist = _append_domain_history(hist, "moist_constants", resolved_mc)

    def _kernel(
        full_2d: dict[str, np.ndarray],
        _half_2d: dict[str, np.ndarray],
        sfc_1d: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        return native_fn(
            full_2d["wsa_m1m"],
            full_2d["tsa_m1m"],
            sfc_1d["t_lev"],
            sfc_1d["q_lev"],
            sfc_1d["p_surf"],
            sfc_1d["tsk_m1m"],
            sfc_1d["srfd"],
            sfc_1d["raq"],
            sfc_1d["plail"],
            sfc_1d["plaih"],
            sfc_1d["frti_7"],
            sfc_1d["frti_8"],
            sfc_1d["frti_9"],
            sfc_1d["ktvl"],
            sfc_1d["ktvh"],
            sfc_1d["ksoty"],
            soil_depths=soil_d_arr,
            rvcovl=sfc_1d.get("rvcovl"),
            rvcovh=sfc_1d.get("rvcovh"),
            rvhstrl=sfc_1d.get("rvhstrl"),
            rvhstrh=sfc_1d.get("rvhstrh"),
            rvrsminl=sfc_1d.get("rvrsminl"),
            rvrsminh=sfc_1d.get("rvrsminh"),
            rvrsminb=sfc_1d.get("rvrsminb"),
            wetb_in=sfc_1d.get("wetb_in"),
            wetl_in=sfc_1d.get("wetl_in"),
            wetlu_in=sfc_1d.get("wetlu_in"),
            weth_in=sfc_1d.get("weth_in"),
            weths_in=sfc_1d.get("weths_in"),
            tile=eff_tile,
            leocsa=bool(leocsa),
            levgen=bool(levgen),
            leurban=bool(leurban),
            land_constants=resolved_ls,
            moist_constants=resolved_mc,
            constants=resolved_consts,
        )

    return run_multi_field_column_op(
        wsa_m1m,
        full_items=[("wsa_m1m", wsa_m1m, "float"), ("tsa_m1m", tsa_m1m, "float")],
        half_items=[],
        sfc_items=[
            ("t_lev", t_lev, "float"),
            ("q_lev", q_lev, "float"),
            ("p_surf", p_surf, "float"),
            ("tsk_m1m", tsk_m1m, "float"),
            ("srfd", srfd, "float"),
            ("raq", raq, "float"),
            ("plail", plail, "float"),
            ("plaih", plaih, "float"),
            ("frti_7", frti_7, "float"),
            ("frti_8", frti_8, "float"),
            ("frti_9", frti_9, "float"),
            ("ktvl", ktvl, "u8"),
            ("ktvh", ktvh, "u8"),
            ("ksoty", ksoty, "u8"),
            ("rvcovl", rvcovl, "float"),
            ("rvcovh", rvcovh, "float"),
            ("rvhstrl", rvhstrl, "float"),
            ("rvhstrh", rvhstrh, "float"),
            ("rvrsminl", rvrsminl, "float"),
            ("rvrsminh", rvrsminh, "float"),
            ("rvrsminb", rvrsminb, "float"),
            ("wetb_in", wetb_in, "float"),
            ("wetl_in", wetl_in, "float"),
            ("wetlu_in", wetlu_in, "float"),
            ("weth_in", weth_in, "float"),
            ("weths_in", weths_in, "float"),
        ],
        kernel=_kernel,
        output_specs=_VSURF_OUTPUT_SPECS,
        field_attrs=_FIELD_ATTRS,
        vertical_dim=vdim,
        half_level_dim=None,
        axis=axis,
        chunks=chunks,
        n_fields=15,
        operator="diagnose_surface_canopy_resistance",
        history_op=hist,
        resolved_constants=resolved_consts,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        input_units={
            "tsa_m1m": "temperature",
            "t_lev": "temperature",
            "q_lev": "specific_humidity",
            "p_surf": "pressure",
            "tsk_m1m": "temperature",
            "srfd": "energy_flux",
            "raq": "resistance",
            "plail": "dimensionless",
            "plaih": "dimensionless",
            "frti_7": "dimensionless",
            "frti_8": "dimensionless",
            "frti_9": "dimensionless",
            "wetb_in": "resistance",
            "wetl_in": "resistance",
            "wetlu_in": "resistance",
            "weth_in": "resistance",
            "weths_in": "resistance",
        },
    )


def diagnose_surface_evap_partition(
    wlmx: Any,
    t_lev: Any,
    q_lev: Any,
    p_surf: Any,
    tsk_m1m: Any,
    tsa_m1m: Any,
    qs: Any,
    cfq: Any,
    wetb: Any,
    wetl: Any,
    wetlu: Any,
    weth: Any,
    weths: Any,
    *,
    tile: int = 4,
    dt: float = 900.0,
    land_constants: LandSurfaceConstantsLike = None,
    constants: ThermodynamicConstantsLike = None,
    chunks: Any = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
) -> Any:
    """Diagnose evapotranspiration efficiency partitioning via OpenIFS CY50R1 ``VEVAP``."""
    eff_tile = _validate_tile(tile)
    eff_dt = _validate_pos_scalar(dt, "dt")
    resolved_ls = coerce_land_surface_constants(land_constants)
    resolved_consts = coerce_constants(constants)
    resolved_budget = _resolve_budget(budget, policy, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_surface_evap_partition")

    hist = _append_domain_history(
        f"fullpos diagnose_surface_evap_partition(tile={eff_tile}, dt={eff_dt:g})",
        "land_constants",
        resolved_ls,
    )
    prim, extras = _prepare_pointwise_inputs(
        wlmx, (t_lev, q_lev, p_surf, tsk_m1m, tsa_m1m, qs, cfq, wetb, wetl, wetlu, weth, weths)
    )

    def _kernel(*args: Any) -> tuple[Any, ...]:
        res = native_fn(
            *args,
            tile=eff_tile,
            dt=eff_dt,
            land_constants=resolved_ls,
            constants=resolved_consts,
        )
        return tuple(res[name] for name in _VEVAP_FIELDS)

    outputs = run_pointwise_slabbed(
        prim,
        extra_inputs=extras,
        kernel=_kernel,
        operator="diagnose_surface_evap_partition",
        history_op=hist,
        constants=resolved_consts,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        output_names=_VEVAP_FIELDS,
        n_outputs=len(_VEVAP_FIELDS),
        input_units=(
            None,
            "temperature",
            "specific_humidity",
            "pressure",
            "temperature",
            "temperature",
            "specific_humidity",
            None,
            "resistance",
            "resistance",
            "resistance",
            "resistance",
            "resistance",
        ),
        input_names=(
            "wlmx",
            "t_lev",
            "q_lev",
            "p_surf",
            "tsk_m1m",
            "tsa_m1m",
            "qs",
            "cfq",
            "wetb",
            "wetl",
            "wetlu",
            "weth",
            "weths",
        ),
        output_units=tuple(_FIELD_ATTRS[n]["units"] for n in _VEVAP_FIELDS),
    )
    return _wrap_multi_outputs(
        outputs,
        _VEVAP_FIELDS,
        keep_attrs=keep_attrs,
        hist=hist,
        resolved_consts=resolved_consts,
    )


def diagnose_urban_canyon_albedo(
    mu0: Any,
    *,
    wall_albedo: Any = None,
    road_albedo: Any = None,
    canyon_hwr: Any = None,
    land_constants: LandSurfaceConstantsLike = None,
    chunks: Any = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
) -> Any:
    """Diagnose urban canyon solar albedo ``canalb`` via OpenIFS CY50R1 ``CANALB``."""
    resolved_ls = coerce_land_surface_constants(land_constants)
    resolved_budget = _resolve_budget(budget, policy, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_urban_canyon_albedo")
    hist = _append_domain_history(
        "fullpos diagnose_urban_canyon_albedo()",
        "land_constants",
        resolved_ls,
    )
    prim, extras = _prepare_pointwise_inputs(mu0, (wall_albedo, road_albedo, canyon_hwr))

    def _kernel(
        mu0_a: Any, wa_a: Any, ra_a: Any, hwr_a: Any
    ) -> Any:
        return native_fn(
            mu0_a,
            wall_albedo=wa_a,
            road_albedo=ra_a,
            canyon_hwr=hwr_a,
            land_constants=resolved_ls,
        )

    out = run_pointwise_slabbed(
        prim,
        extra_inputs=extras,
        kernel=_kernel,
        operator="diagnose_urban_canyon_albedo",
        history_op=hist,
        constants=None,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        extra_attrs=_FIELD_ATTRS["canalb"] if keep_attrs else None,
        output_names=("canalb",),
        input_units=("dimensionless", "dimensionless", "dimensionless", "dimensionless"),
        input_names=("mu0", "wall_albedo", "road_albedo", "canyon_hwr"),
        output_units=("1",),
    )
    return out


def diagnose_surface_gust(
    z0m: Any,
    buom: Any,
    ustar: Any,
    u10m: Any,
    v10m: Any,
    *,
    land_constants: LandSurfaceConstantsLike = None,
    chunks: Any = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
) -> Any:
    """Diagnose 10 m turbulent wind gust speed [m s-1] via OpenIFS CY50R1 ``SPPGUST``."""
    resolved_ls = coerce_land_surface_constants(land_constants)
    resolved_budget = _resolve_budget(budget, policy, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_surface_gust")
    hist = _append_domain_history(
        "fullpos diagnose_surface_gust()",
        "land_constants",
        resolved_ls,
    )
    prim, extras = _prepare_pointwise_inputs(z0m, (buom, ustar, u10m, v10m))

    def _kernel(z0m_a: Any, buom_a: Any, ustar_a: Any, u10_a: Any, v10_a: Any) -> Any:
        return native_fn(
            z0m_a,
            buom_a,
            ustar_a,
            u10_a,
            v10_a,
            land_constants=resolved_ls,
        )

    return run_pointwise_slabbed(
        prim,
        extra_inputs=extras,
        kernel=_kernel,
        operator="diagnose_surface_gust",
        history_op=hist,
        constants=None,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        extra_attrs=_FIELD_ATTRS["gust"] if keep_attrs else None,
        output_names=("gust",),
        input_units=("height", None, "wind_speed", "wind_speed", "wind_speed"),
        input_names=("z0m", "buom", "ustar", "u10m", "v10m"),
        output_units=("m s-1",),
    )
