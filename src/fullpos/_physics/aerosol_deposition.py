"""Pure-Rust OpenIFS CY50R1 EQSAM4clim aerosol thermodynamics and aerosol/gas dry
deposition + gravitational settling diagnostics.

Covers:
- ``AER_EQSAM4CLIM`` (:func:`diagnose_eqsam4clim`)
- ``AER_EQSAM4CLIM_IFS`` (:func:`diagnose_eqsam4clim_ifs`)
- ``AER_VGRAV`` (:func:`diagnose_aerosol_gravitational_settling`)
- ``AER_DRYDEPVEL`` / ``AER_DRYDEPVELEM20`` / ``AER_DRYDEPVELZH14``
  (:func:`diagnose_aerosol_dry_deposition_velocity`)
- ``DDR_WE_SEASON`` / ``DDR_ZH_SEASON`` / ``DDR_ZH_SEASONONE``
  (:func:`diagnose_drydep_season_landuse`)
- ``DDR_LAMINAR_RES`` / ``DDR_LAMINAR_RES_GC``
  (:func:`diagnose_drydep_laminar_resistance`)
- ``DDR_SURF_RES1`` / ``DDR_SURF_RES_GC`` / ``DDR_SURF_RES_GC_V2``
  (:func:`diagnose_drydep_surface_resistance`)
- ``DEPVEL_WSL`` / ``DEPVEL_GC``
  (:func:`diagnose_gas_dry_deposition_velocity`)
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Union

import numpy as np

from .._resource_budget import PlannerPolicy, ResourceBudget, coerce_planner_policy
from .._vertical.constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
    format_history_with_constants,
)
from .._xarray_compat import import_xarray, is_dataarray
from ..metadata import append_history
from ..native import load_native_fn
from ._column_batch import run_multi_field_column_op
from ._dispatch import _resolve_work_dtype, run_pointwise_slabbed
from .clouds_fog import _normalize_enum
from .land_surface import _TILE_DIM_CANDIDATES, _resolve_axis_dim
from .moist_thermo import (
    _append_domain_history,
    _coerce_domain_constants,
    _prepare_pointwise_inputs,
    _set_da_attrs,
)
from .supersat import _resolve_budget

if TYPE_CHECKING:
    from .._fullpos_rs import (
        DryDepositionConstants as DryDepositionConstants,
        Eqsam4ClimConstants as Eqsam4ClimConstants,
    )

Eqsam4ClimConstantsLike = Union["Eqsam4ClimConstants", Mapping[str, float], None]
DryDepositionConstantsLike = Union["DryDepositionConstants", Mapping[str, float], None]

AEROSOL_DRYDEP_SCHEMES: tuple[str, ...] = ("zhang01", "zhang14", "emerson20")
DRYDEP_SEASON_SCHEMES: tuple[str, ...] = ("wesely", "zhang", "zhang_one")
DRYDEP_LAMINAR_SCHEMES: tuple[str, ...] = ("wesely", "geos_chem")
DRYDEP_SURF_SCHEMES: tuple[str, ...] = ("wesely", "geos_chem", "geos_chem_v2")
GAS_DRYDEP_SCHEMES: tuple[str, ...] = ("wesely", "geos_chem")

_AER_DRYDEP_ALIASES: dict[str, str] = {
    "1": "zhang01",
    "zhang01": "zhang01",
    "zhang_01": "zhang01",
    "zhang2001": "zhang01",
    "aer_drydepvel": "zhang01",
    "2": "zhang14",
    "zhang14": "zhang14",
    "zhang_14": "zhang14",
    "zhang2014": "zhang14",
    "aer_drydepvelzh14": "zhang14",
    "3": "emerson20",
    "emerson20": "emerson20",
    "emerson_20": "emerson20",
    "emerson2020": "emerson20",
    "aer_drydepvelem20": "emerson20",
}

_SEASON_ALIASES: dict[str, str] = {
    "1": "wesely",
    "wesely": "wesely",
    "ddr_we_season": "wesely",
    "2": "zhang",
    "zhang": "zhang",
    "ddr_zh_season": "zhang",
    "3": "zhang_one",
    "zhang_one": "zhang_one",
    "zhangone": "zhang_one",
    "ddr_zh_seasonone": "zhang_one",
}

_LAMINAR_ALIASES: dict[str, str] = {
    "1": "wesely",
    "wesely": "wesely",
    "ddr_laminar_res": "wesely",
    "2": "geos_chem",
    "geos_chem": "geos_chem",
    "geoschem": "geos_chem",
    "gc": "geos_chem",
    "ddr_laminar_res_gc": "geos_chem",
}

_SURF_ALIASES: dict[str, str] = {
    "1": "wesely",
    "wesely": "wesely",
    "ddr_surf_res1": "wesely",
    "2": "geos_chem",
    "geos_chem": "geos_chem",
    "geoschem": "geos_chem",
    "gc": "geos_chem",
    "ddr_surf_res_gc": "geos_chem",
    "3": "geos_chem_v2",
    "geos_chem_v2": "geos_chem_v2",
    "geoschem_v2": "geos_chem_v2",
    "gc_v2": "geos_chem_v2",
    "ddr_surf_res_gc_v2": "geos_chem_v2",
}

_GAS_ALIASES: dict[str, str] = {
    "1": "wesely",
    "wesely": "wesely",
    "wsl": "wesely",
    "depvel_wsl": "wesely",
    "2": "geos_chem",
    "geos_chem": "geos_chem",
    "geoschem": "geos_chem",
    "gc": "geos_chem",
    "depvel_gc": "geos_chem",
}

_EQSAM_FIELDS: tuple[str, ...] = (
    "aer_water",
    "total_water",
    "hno3_gas",
    "hcl_gas",
    "nh3_gas",
    "h2so4_gas",
    "nh4_aq",
    "nh4_solid",
    "no3_aq",
    "no3_solid",
    "no3_na",
    "no3_ca",
    "no3_other",
    "pm_dry_umol",
    "pm_aq_umol",
    "pm_dry_ug",
    "pm_total_ug",
    "wet_density",
    "volume",
    "ph",
    "aer_ph",
    "cloud_ph",
    "rain_ph",
    "h_plus",
    "growth_factor",
    "domain",
)

_EQSAM_IFS_OUTPUT_SPECS: tuple[tuple[str, str, str], ...] = (
    ("ptno3_1", "full", "float"),
    ("ptno3_2", "full", "float"),
    ("ptnh4", "full", "float"),
    ("ptnh3", "full", "float"),
    ("pthno3", "full", "float"),
    ("paerph", "full", "float"),
    ("pcloudph", "full", "float"),
    ("prainph", "full", "float"),
    ("paerwat", "full", "float"),
    ("pfno3_1", "sfc", "float"),
    ("pfno3_2", "sfc", "float"),
    ("pfnh4", "sfc", "float"),
    ("pad", "sfc", "float"),
)

_AER_DRYDEP_FIELDS: tuple[str, ...] = ("surface_resistance", "deposition_velocity")
_SEASON_FIELDS: tuple[str, ...] = ("season", "veg_type")
_GAS_DEPVEL_SPECS: tuple[tuple[str, str, str], ...] = (("v_dep", "sfc", "float"),)

_FIELD_ATTRS: dict[str, dict[str, str]] = {
    "aer_water": {"units": "kg m-3", "long_name": "EQSAM4clim aerosol water content"},
    "total_water": {
        "units": "kg m-3",
        "long_name": "EQSAM4clim total liquid water content",
    },
    "hno3_gas": {
        "units": "mol m-3",
        "long_name": "Equilibrium gaseous HNO3 concentration",
    },
    "hcl_gas": {
        "units": "mol m-3",
        "long_name": "Equilibrium gaseous HCl concentration",
    },
    "nh3_gas": {
        "units": "mol m-3",
        "long_name": "Equilibrium gaseous NH3 concentration",
    },
    "h2so4_gas": {
        "units": "mol m-3",
        "long_name": "Equilibrium gaseous H2SO4 concentration",
    },
    "nh4_aq": {"units": "mol m-3", "long_name": "Aqueous-phase NH4+ concentration"},
    "nh4_solid": {"units": "mol m-3", "long_name": "Solid-phase NH4+ concentration"},
    "no3_aq": {"units": "mol m-3", "long_name": "Aqueous-phase NO3- concentration"},
    "no3_solid": {"units": "mol m-3", "long_name": "Solid-phase NO3- concentration"},
    "no3_na": {"units": "mol m-3", "long_name": "Sodium-associated coarse nitrate"},
    "no3_ca": {"units": "mol m-3", "long_name": "Calcium-associated coarse nitrate"},
    "no3_other": {
        "units": "mol m-3",
        "long_name": "Potassium/magnesium-associated nitrate",
    },
    "pm_dry_umol": {
        "units": "umol m-3",
        "long_name": "Dry particulate matter molar concentration",
    },
    "pm_aq_umol": {
        "units": "umol m-3",
        "long_name": "Aqueous particulate matter molar concentration",
    },
    "pm_dry_ug": {
        "units": "ug m-3",
        "long_name": "Dry particulate matter mass concentration",
    },
    "pm_total_ug": {
        "units": "ug m-3",
        "long_name": "Total particulate matter mass concentration",
    },
    "wet_density": {"units": "g cm-3", "long_name": "Aerosol particle density"},
    "volume": {"units": "cm3 m-3", "long_name": "Aerosol dry/wet volume concentration"},
    "ph": {"units": "1", "long_name": "Total aerosol-cloud-rain aqueous pH"},
    "aer_ph": {"units": "1", "long_name": "Aerosol water pH"},
    "cloud_ph": {"units": "1", "long_name": "Cloud water pH"},
    "rain_ph": {"units": "1", "long_name": "Rain water pH"},
    "h_plus": {"units": "mol kg-1", "long_name": "Aqueous H+ molality"},
    "growth_factor": {"units": "1", "long_name": "Aerosol hygroscopic growth factor"},
    "domain": {"units": "1", "long_name": "EQSAM4clim neutralization domain index"},
    "ptno3_1": {
        "units": "kg kg-1 s-1",
        "long_name": "Fine nitrate mixing-ratio tendency",
    },
    "ptno3_2": {
        "units": "kg kg-1 s-1",
        "long_name": "Coarse nitrate mixing-ratio tendency",
    },
    "ptnh4": {"units": "kg kg-1 s-1", "long_name": "Ammonium mixing-ratio tendency"},
    "ptnh3": {"units": "kg kg-1 s-1", "long_name": "Ammonia mixing-ratio tendency"},
    "pthno3": {
        "units": "kg kg-1 s-1",
        "long_name": "Nitric acid mixing-ratio tendency",
    },
    "pfno3_1": {
        "units": "kg m-2 s-1",
        "long_name": "Column-integrated fine nitrate tendency",
    },
    "pfno3_2": {
        "units": "kg m-2 s-1",
        "long_name": "Column-integrated coarse nitrate tendency",
    },
    "pfnh4": {
        "units": "kg m-2 s-1",
        "long_name": "Column-integrated ammonium tendency",
    },
    "paerph": {"units": "1", "long_name": "Aerosol water pH"},
    "pcloudph": {"units": "1", "long_name": "Cloud water pH"},
    "prainph": {"units": "1", "long_name": "Rain water pH"},
    "paerwat": {"units": "kg m-3", "long_name": "Aerosol liquid water content"},
    "pad": {"units": "1", "long_name": "Lowest-level EQSAM4clim aerosol domain index"},
    "v_grav": {
        "units": "m s-1",
        "long_name": "Aerosol gravitational settling velocity",
    },
    "surface_resistance": {
        "units": "s m-1",
        "long_name": "Aerosol dry-deposition surface resistance",
    },
    "deposition_velocity": {
        "units": "m s-1",
        "long_name": "Aerosol dry-deposition velocity",
    },
    "season": {"units": "1", "long_name": "Dry-deposition seasonal category index"},
    "veg_type": {"units": "1", "long_name": "Mapped dry-deposition land-use index"},
    "rb": {"units": "s m-1", "long_name": "Quasi-laminar boundary-layer resistance"},
    "rc": {"units": "s m-1", "long_name": "Surface/canopy dry-deposition resistance"},
    "v_dep": {"units": "m s-1", "long_name": "Gas dry-deposition velocity"},
}

_NATIVE_CONSTANTS = frozenset({"Eqsam4ClimConstants", "DryDepositionConstants"})

__all__ = [
    "AEROSOL_DRYDEP_SCHEMES",
    "DRYDEP_LAMINAR_SCHEMES",
    "DRYDEP_SEASON_SCHEMES",
    "DRYDEP_SURF_SCHEMES",
    "GAS_DRYDEP_SCHEMES",
    "DryDepositionConstants",
    "DryDepositionConstantsLike",
    "Eqsam4ClimConstants",
    "Eqsam4ClimConstantsLike",
    "coerce_drydep_constants",
    "coerce_eqsam4clim_constants",
    "diagnose_aerosol_dry_deposition_velocity",
    "diagnose_aerosol_gravitational_settling",
    "diagnose_drydep_laminar_resistance",
    "diagnose_drydep_season_landuse",
    "diagnose_drydep_surface_resistance",
    "diagnose_eqsam4clim",
    "diagnose_eqsam4clim_ifs",
    "diagnose_gas_dry_deposition_velocity",
]


def __getattr__(name: str) -> Any:
    if name in _NATIVE_CONSTANTS:
        val = load_native_fn(name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def coerce_eqsam4clim_constants(
    eqsam_constants: Eqsam4ClimConstantsLike,
) -> Eqsam4ClimConstants | None:
    """Normalize ``eqsam_constants`` to a validated bundle or ``None`` for defaults."""
    return _coerce_domain_constants(
        eqsam_constants, "Eqsam4ClimConstants", "eqsam_constants"
    )


def coerce_drydep_constants(
    drydep_constants: DryDepositionConstantsLike,
) -> DryDepositionConstants | None:
    """Normalize ``drydep_constants`` to a validated bundle or ``None`` for defaults."""
    return _coerce_domain_constants(
        drydep_constants, "DryDepositionConstants", "drydep_constants"
    )


def _validate_int_index_array(val: Any, name: str) -> None:
    if isinstance(val, bool):
        raise TypeError(f"{name} must have an integer dtype (not bool/float), got bool")
    raw_dt = getattr(val, "dtype", None)
    dt = np.dtype(raw_dt) if raw_dt is not None else np.asarray(val).dtype
    if not np.issubdtype(dt, np.integer) or np.issubdtype(dt, np.bool_):
        raise TypeError(
            f"{name} must have an integer dtype (not bool/float), got {dt!s}"
        )


def _cast_opt(arr: np.ndarray | None, dtype: np.dtype[Any]) -> np.ndarray | None:
    if arr is None:
        return None
    return arr if arr.dtype == dtype else arr.astype(dtype, copy=False)


def _wrap_pointwise_dict(
    outputs: tuple[Any, ...],
    names: tuple[str, ...],
    *,
    keep_attrs: bool,
    hist: str,
    resolved_consts: Any,
) -> dict[str, Any] | Any:
    if is_dataarray(outputs[0]):
        xr_mod = import_xarray()
        data_vars = {}
        for name, da in zip(names, outputs, strict=False):
            if keep_attrs and name in _FIELD_ATTRS:
                _set_da_attrs(da, _FIELD_ATTRS[name])
            data_vars[name] = da
        ds_attrs = (
            append_history({}, format_history_with_constants(hist, resolved_consts))
            if keep_attrs
            else {}
        )
        return xr_mod.Dataset(data_vars, attrs=ds_attrs)
    return dict(zip(names, outputs, strict=False))


def _check_positive_int(val: int, name: str, lo: int, hi: int) -> int:
    if isinstance(val, bool) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{name} must be an int, got {type(val).__name__!r}")
    iv = int(val)
    if iv < lo or iv > hi:
        raise ValueError(f"{name} must be in {lo}..={hi}, got {iv}")
    return iv


# ---------------------------------------------------------------------------
# 1. `diagnose_eqsam4clim`
# ---------------------------------------------------------------------------


def diagnose_eqsam4clim(
    pressure: Any,
    temperature: Any,
    rh: Any,
    *,
    nh4: Any = None,
    na: Any = None,
    k: Any = None,
    ca: Any = None,
    mg: Any = None,
    so4: Any = None,
    hso4: Any = None,
    no3: Any = None,
    cl: Any = None,
    cloud_water: Any = None,
    rain_water: Any = None,
    aer_water_in: Any = None,
    dry_diameter: Any = None,
    eqsam_constants: Eqsam4ClimConstantsLike = None,
    constants: ThermodynamicConstantsLike = None,
    chunks: Any = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
) -> dict[str, Any] | Any:
    """Compute OpenIFS CY50R1 ``AER_EQSAM4CLIM`` equilibrium aerosol thermodynamics."""
    resolved_ec = coerce_eqsam4clim_constants(eqsam_constants)
    resolved_consts = coerce_constants(constants)
    resolved_budget = _resolve_budget(budget, policy, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_eqsam4clim")
    hist = _append_domain_history(
        "fullpos diagnose_eqsam4clim()", "eqsam_constants", resolved_ec
    )
    opt_items = (
        temperature,
        rh,
        nh4,
        na,
        k,
        ca,
        mg,
        so4,
        hso4,
        no3,
        cl,
        cloud_water,
        rain_water,
        aer_water_in,
        dry_diameter,
    )
    prim, extras = _prepare_pointwise_inputs(pressure, opt_items)

    def _kernel(*args: Any) -> tuple[Any, ...]:
        res = native_fn(
            args[0],
            args[1],
            args[2],
            nh4=args[3],
            na=args[4],
            k=args[5],
            ca=args[6],
            mg=args[7],
            so4=args[8],
            hso4=args[9],
            no3=args[10],
            cl=args[11],
            cloud_water=args[12],
            rain_water=args[13],
            aer_water_in=args[14],
            dry_diameter=args[15],
            eqsam_constants=resolved_ec,
            constants=resolved_consts,
        )
        return tuple(res[name] for name in _EQSAM_FIELDS)

    outputs = run_pointwise_slabbed(
        prim,
        extra_inputs=extras,
        kernel=_kernel,
        operator="diagnose_eqsam4clim",
        history_op=hist,
        constants=resolved_consts,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        policy=coerce_planner_policy(policy),
        output_names=_EQSAM_FIELDS,
        n_outputs=len(_EQSAM_FIELDS),
        input_units=(
            "pressure",
            "temperature",
            "dimensionless",
            *(None,) * 12,
            "length",
        ),
        input_names=(
            "pressure",
            "temperature",
            "rh",
            "nh4",
            "na",
            "k",
            "ca",
            "mg",
            "so4",
            "hso4",
            "no3",
            "cl",
            "cloud_water",
            "rain_water",
            "aer_water_in",
            "dry_diameter",
        ),
        output_units=tuple(_FIELD_ATTRS[n]["units"] for n in _EQSAM_FIELDS),
    )
    return _wrap_pointwise_dict(
        outputs,
        _EQSAM_FIELDS,
        keep_attrs=keep_attrs,
        hist=hist,
        resolved_consts=resolved_consts,
    )


# ---------------------------------------------------------------------------
# 2. `diagnose_eqsam4clim_ifs`
# ---------------------------------------------------------------------------


def diagnose_eqsam4clim_ifs(
    pressure: Any,
    temperature: Any,
    rho: Any,
    dz: Any,
    dp: Any,
    rh: Any,
    so4: Any,
    no3_1: Any,
    no3_2: Any,
    nh4: Any,
    nh3: Any,
    hno3: Any,
    *,
    dust1: Any = None,
    dust2: Any = None,
    dust3: Any = None,
    om1: Any = None,
    om2: Any = None,
    bc1: Any = None,
    bc2: Any = None,
    soa1: Any = None,
    soa2: Any = None,
    ss1: Any = None,
    ss2: Any = None,
    ss3: Any = None,
    ql: Any = None,
    cloud_frac: Any = None,
    precip_cov: Any = None,
    flxr: Any = None,
    flxs: Any = None,
    flxrc: Any = None,
    flxsc: Any = None,
    aer_ph_in: Any = None,
    cloud_ph_in: Any = None,
    rain_ph_in: Any = None,
    k_trop: Any = None,
    frac_ca1: Any = None,
    frac_ca2: Any = None,
    dt: float = 900.0,
    trop_offset: int = 10,
    eqsam_constants: Eqsam4ClimConstantsLike = None,
    constants: ThermodynamicConstantsLike = None,
    vertical_dim: str | None = None,
    half_level_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
) -> dict[str, Any]:
    """Compute OpenIFS CY50R1 ``AER_EQSAM4CLIM_IFS`` column gas/aerosol partitioning."""
    eff_dt = float(dt)
    if isinstance(trop_offset, bool) or not isinstance(trop_offset, (int, np.integer)):
        raise TypeError(
            f"trop_offset must be a non-negative int, got {type(trop_offset).__name__!r}"
        )
    eff_offset = int(trop_offset)
    if eff_offset < 0:
        raise ValueError(f"trop_offset must be >= 0, got {eff_offset}")
    resolved_ec = coerce_eqsam4clim_constants(eqsam_constants)
    resolved_consts = coerce_constants(constants)
    resolved_budget = _resolve_budget(budget, policy, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_eqsam4clim_ifs")

    hist = _append_domain_history(
        f"fullpos diagnose_eqsam4clim_ifs(dt={eff_dt}, trop_offset={eff_offset})",
        "eqsam_constants",
        resolved_ec,
    )

    return run_multi_field_column_op(
        pressure,
        full_items=[
            ("pressure", pressure, "float"),
            ("temperature", temperature, "float"),
            ("rho", rho, "float"),
            ("dz", dz, "float"),
            ("dp", dp, "float"),
            ("rh", rh, "float"),
            ("so4", so4, "float"),
            ("no3_1", no3_1, "float"),
            ("no3_2", no3_2, "float"),
            ("nh4", nh4, "float"),
            ("nh3", nh3, "float"),
            ("hno3", hno3, "float"),
            ("dust1", dust1, "float"),
            ("dust2", dust2, "float"),
            ("dust3", dust3, "float"),
            ("om1", om1, "float"),
            ("om2", om2, "float"),
            ("bc1", bc1, "float"),
            ("bc2", bc2, "float"),
            ("soa1", soa1, "float"),
            ("soa2", soa2, "float"),
            ("ss1", ss1, "float"),
            ("ss2", ss2, "float"),
            ("ss3", ss3, "float"),
            ("ql", ql, "float"),
            ("cloud_frac", cloud_frac, "float"),
            ("precip_cov", precip_cov, "float"),
            ("aer_ph_in", aer_ph_in, "float"),
            ("cloud_ph_in", cloud_ph_in, "float"),
            ("rain_ph_in", rain_ph_in, "float"),
        ],
        half_items=[
            ("flxr", flxr, "float"),
            ("flxs", flxs, "float"),
            ("flxrc", flxrc, "float"),
            ("flxsc", flxsc, "float"),
        ],
        sfc_items=[
            ("k_trop", k_trop, "u32"),
            ("frac_ca1", frac_ca1, "float"),
            ("frac_ca2", frac_ca2, "float"),
        ],
        kernel=lambda full, half, sfc: native_fn(
            full["pressure"],
            full["temperature"],
            full["rho"],
            full["dz"],
            full["dp"],
            full["rh"],
            full["so4"],
            full["no3_1"],
            full["no3_2"],
            full["nh4"],
            full["nh3"],
            full["hno3"],
            dust1=full.get("dust1"),
            dust2=full.get("dust2"),
            dust3=full.get("dust3"),
            om1=full.get("om1"),
            om2=full.get("om2"),
            bc1=full.get("bc1"),
            bc2=full.get("bc2"),
            soa1=full.get("soa1"),
            soa2=full.get("soa2"),
            ss1=full.get("ss1"),
            ss2=full.get("ss2"),
            ss3=full.get("ss3"),
            ql=full.get("ql"),
            cloud_frac=full.get("cloud_frac"),
            precip_cov=full.get("precip_cov"),
            flxr=half.get("flxr"),
            flxs=half.get("flxs"),
            flxrc=half.get("flxrc"),
            flxsc=half.get("flxsc"),
            aer_ph_in=full.get("aer_ph_in"),
            cloud_ph_in=full.get("cloud_ph_in"),
            rain_ph_in=full.get("rain_ph_in"),
            k_trop=sfc.get("k_trop"),
            frac_ca1=sfc.get("frac_ca1"),
            frac_ca2=sfc.get("frac_ca2"),
            dt=eff_dt,
            trop_offset=eff_offset,
            eqsam_constants=resolved_ec,
            constants=resolved_consts,
        ),
        output_specs=_EQSAM_IFS_OUTPUT_SPECS,
        field_attrs=_FIELD_ATTRS,
        vertical_dim=vertical_dim,
        half_level_dim=half_level_dim,
        axis=axis,
        chunks=chunks,
        n_fields=37,
        operator="diagnose_eqsam4clim_ifs",
        history_op=hist,
        resolved_constants=resolved_consts,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        min_nlev=1,
        input_units={
            "pressure": "pressure",
            "temperature": "temperature",
            "rh": "dimensionless",
            "rho": "density",
            "dz": "height",
            "dp": "pressure",
            "ql": "mixing_ratio",
            "cloud_frac": "dimensionless",
            "precip_cov": "dimensionless",
            "flxr": "moisture_flux",
            "flxs": "moisture_flux",
            "flxrc": "moisture_flux",
            "flxsc": "moisture_flux",
        },
    )


# ---------------------------------------------------------------------------
# 3. `diagnose_aerosol_gravitational_settling`
# ---------------------------------------------------------------------------


def diagnose_aerosol_gravitational_settling(
    diameter: Any,
    sigma: Any,
    dvisc: Any,
    mfpa: Any,
    rho_p: Any,
    *,
    moment: int = 3,
    drydep_constants: DryDepositionConstantsLike = None,
    constants: ThermodynamicConstantsLike = None,
    chunks: Any = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
) -> Any:
    """Compute OpenIFS CY50R1 ``AER_VGRAV`` aerosol gravitational settling velocity [m s-1]."""
    if isinstance(moment, bool) or not isinstance(moment, (int, np.integer)):
        raise TypeError(f"moment must be 0 or 3, got {type(moment).__name__!r}")
    eff_moment = int(moment)
    if eff_moment not in (0, 3):
        raise ValueError(f"moment must be 0 or 3, got {eff_moment}")
    resolved_dc = coerce_drydep_constants(drydep_constants)
    resolved_consts = coerce_constants(constants)
    resolved_budget = _resolve_budget(budget, policy, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_aerosol_gravitational_settling")
    hist = _append_domain_history(
        f"fullpos diagnose_aerosol_gravitational_settling(moment={eff_moment})",
        "drydep_constants",
        resolved_dc,
    )
    prim, extras = _prepare_pointwise_inputs(diameter, (sigma, dvisc, mfpa, rho_p))
    return run_pointwise_slabbed(
        prim,
        extra_inputs=extras,
        kernel=lambda *args: native_fn(
            *args,
            moment=eff_moment,
            drydep_constants=resolved_dc,
            constants=resolved_consts,
        ),
        operator="diagnose_aerosol_gravitational_settling",
        history_op=hist,
        constants=resolved_consts,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        policy=coerce_planner_policy(policy),
        extra_attrs=_FIELD_ATTRS["v_grav"],
        output_names=("v_grav",),
        input_units=("length", "dimensionless", None, "length", "density"),
        input_names=("diameter", "sigma", "dvisc", "mfpa", "rho_p"),
        output_units=("m s-1",),
    )


# ---------------------------------------------------------------------------
# 4. `diagnose_aerosol_dry_deposition_velocity`
# ---------------------------------------------------------------------------


def diagnose_aerosol_dry_deposition_velocity(
    season_we: Any,
    veg_zh: Any,
    rho_p: Any,
    wet_diameter: Any,
    sigma: Any,
    z0m: Any,
    ustar: Any,
    temperature: Any,
    rho_air: Any,
    *,
    veg_ifs: Any = None,
    lai: Any = None,
    dust_rebound: Any = None,
    ra: Any = None,
    scheme: str | int = "zhang01",
    drydep_constants: DryDepositionConstantsLike = None,
    constants: ThermodynamicConstantsLike = None,
    chunks: Any = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
) -> dict[str, Any] | Any:
    """Compute OpenIFS CY50R1 aerosol dry-deposition resistance and velocity."""
    eff_scheme = _normalize_enum(
        scheme,
        "scheme",
        _AER_DRYDEP_ALIASES,
        "one of 'zhang01', 'emerson20', or 'zhang14'",
    )
    if eff_scheme == "zhang14" and veg_ifs is None:
        raise ValueError("scheme='zhang14' requires veg_ifs")
    _validate_int_index_array(season_we, "season_we")
    _validate_int_index_array(veg_zh, "veg_zh")
    if veg_ifs is not None:
        _validate_int_index_array(veg_ifs, "veg_ifs")
    resolved_dc = coerce_drydep_constants(drydep_constants)
    resolved_consts = coerce_constants(constants)
    resolved_budget = _resolve_budget(budget, policy, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_aerosol_dry_deposition_velocity")
    hist = _append_domain_history(
        f"fullpos diagnose_aerosol_dry_deposition_velocity(scheme={eff_scheme!r})",
        "drydep_constants",
        resolved_dc,
    )
    float_dt = _resolve_work_dtype(
        (
            rho_p,
            wet_diameter,
            sigma,
            z0m,
            ustar,
            temperature,
            rho_air,
            lai,
            dust_rebound,
            ra,
        )
    )
    i32 = np.dtype(np.int32)
    prim, extras = _prepare_pointwise_inputs(
        rho_p,
        (
            season_we,
            veg_zh,
            wet_diameter,
            sigma,
            z0m,
            ustar,
            temperature,
            rho_air,
            veg_ifs,
            lai,
            dust_rebound,
            ra,
        ),
    )

    def _kernel(
        rp: np.ndarray,
        swe: np.ndarray,
        vzh: np.ndarray,
        wd: np.ndarray,
        sg: np.ndarray,
        z0: np.ndarray,
        ust: np.ndarray,
        temp: np.ndarray,
        rair: np.ndarray,
        vifs: np.ndarray | None,
        lai_a: np.ndarray | None,
        reb_a: np.ndarray | None,
        ra_a: np.ndarray | None,
    ) -> tuple[Any, Any]:
        res = native_fn(
            swe,
            vzh,
            rp.astype(float_dt, copy=False),
            wd.astype(float_dt, copy=False),
            sg.astype(float_dt, copy=False),
            z0.astype(float_dt, copy=False),
            ust.astype(float_dt, copy=False),
            temp.astype(float_dt, copy=False),
            rair.astype(float_dt, copy=False),
            veg_ifs=vifs,
            lai=_cast_opt(lai_a, float_dt),
            dust_rebound=_cast_opt(reb_a, float_dt),
            ra=_cast_opt(ra_a, float_dt),
            scheme=eff_scheme,
            drydep_constants=resolved_dc,
            constants=resolved_consts,
        )
        return res["surface_resistance"], res["deposition_velocity"]

    outputs = run_pointwise_slabbed(
        prim,
        extra_inputs=extras,
        kernel=_kernel,
        operator="diagnose_aerosol_dry_deposition_velocity",
        history_op=hist,
        constants=resolved_consts,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        policy=coerce_planner_policy(policy),
        output_names=_AER_DRYDEP_FIELDS,
        n_outputs=2,
        output_dtypes=(float_dt, float_dt),
        input_units=(
            "density",
            None,
            None,
            "length",
            "dimensionless",
            "height",
            "wind_speed",
            "temperature",
            "density",
            None,
            "dimensionless",
            "dimensionless",
            "resistance",
        ),
        input_names=(
            "rho_p",
            "season_we",
            "veg_zh",
            "wet_diameter",
            "sigma",
            "z0m",
            "ustar",
            "temperature",
            "rho_air",
            "veg_ifs",
            "lai",
            "dust_rebound",
            "ra",
        ),
        output_units=("s m-1", "m s-1"),
        input_dtypes=(
            None,
            i32,
            i32,
            None,
            None,
            None,
            None,
            None,
            None,
            i32,
            None,
            None,
            None,
        ),
    )
    return _wrap_pointwise_dict(
        outputs,
        _AER_DRYDEP_FIELDS,
        keep_attrs=keep_attrs,
        hist=hist,
        resolved_consts=resolved_consts,
    )


# ---------------------------------------------------------------------------
# 5. `diagnose_drydep_season_landuse`
# ---------------------------------------------------------------------------


def diagnose_drydep_season_landuse(
    lat: Any,
    tile: Any,
    veg_ifs: Any,
    *,
    month: int = 6,
    day: int = 15,
    scheme: str | int = "wesely",
    drydep_constants: DryDepositionConstantsLike = None,
    chunks: Any = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
) -> dict[str, Any] | Any:
    """Map latitude, date, IFS tile, and IFS vegetation class to Wesely/Zhang indices."""
    eff_month = _check_positive_int(month, "month", 1, 12)
    eff_day = _check_positive_int(day, "day", 1, 31)
    eff_scheme = _normalize_enum(
        scheme,
        "scheme",
        _SEASON_ALIASES,
        "one of 'wesely', 'zhang', or 'zhang_one'",
    )
    _validate_int_index_array(tile, "tile")
    _validate_int_index_array(veg_ifs, "veg_ifs")
    resolved_dc = coerce_drydep_constants(drydep_constants)
    resolved_budget = _resolve_budget(budget, policy, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_drydep_season_landuse")
    hist = _append_domain_history(
        f"fullpos diagnose_drydep_season_landuse(scheme={eff_scheme!r}, month={eff_month})",
        "drydep_constants",
        resolved_dc,
    )
    prim, extras = _prepare_pointwise_inputs(lat, (tile, veg_ifs))

    def _kernel(
        lat_a: np.ndarray, tile_a: np.ndarray, veg_a: np.ndarray
    ) -> tuple[Any, Any]:
        res = native_fn(
            lat_a,
            tile_a,
            veg_a,
            month=eff_month,
            day=eff_day,
            scheme=eff_scheme,
            drydep_constants=resolved_dc,
        )
        return res["season"], res["veg_type"]

    i32 = np.dtype(np.int32)
    outputs = run_pointwise_slabbed(
        prim,
        extra_inputs=extras,
        kernel=_kernel,
        operator="diagnose_drydep_season_landuse",
        history_op=hist,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        policy=coerce_planner_policy(policy),
        output_names=_SEASON_FIELDS,
        n_outputs=2,
        output_dtypes=(i32, i32),
        input_dtypes=(None, i32, i32),
    )
    return _wrap_pointwise_dict(
        outputs,
        _SEASON_FIELDS,
        keep_attrs=keep_attrs,
        hist=hist,
        resolved_consts=None,
    )


# ---------------------------------------------------------------------------
# 6. `diagnose_drydep_laminar_resistance`
# ---------------------------------------------------------------------------


def diagnose_drydep_laminar_resistance(
    ustar: Any,
    diffusivity_ratio: Any,
    *,
    ts: Any = None,
    pressure: Any = None,
    molar_mass: Any = None,
    scheme: str | int = "wesely",
    drydep_constants: DryDepositionConstantsLike = None,
    constants: ThermodynamicConstantsLike = None,
    chunks: Any = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
) -> Any:
    """Compute OpenIFS CY50R1 quasi-laminar boundary-layer resistance ``rb`` [s m-1]."""
    eff_scheme = _normalize_enum(
        scheme,
        "scheme",
        _LAMINAR_ALIASES,
        "one of 'wesely' or 'geos_chem'",
    )
    if eff_scheme == "geos_chem" and (
        ts is None or pressure is None or molar_mass is None
    ):
        raise ValueError("scheme='geos_chem' requires ts, pressure, and molar_mass")
    resolved_dc = coerce_drydep_constants(drydep_constants)
    resolved_consts = coerce_constants(constants)
    resolved_budget = _resolve_budget(budget, policy, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_drydep_laminar_resistance")
    hist = _append_domain_history(
        f"fullpos diagnose_drydep_laminar_resistance(scheme={eff_scheme!r})",
        "drydep_constants",
        resolved_dc,
    )
    prim, extras = _prepare_pointwise_inputs(
        ustar, (diffusivity_ratio, ts, pressure, molar_mass)
    )
    return run_pointwise_slabbed(
        prim,
        extra_inputs=extras,
        kernel=lambda u, d, ts_a, p_a, m_a: native_fn(
            u,
            d,
            ts=ts_a,
            pressure=p_a,
            molar_mass=m_a,
            scheme=eff_scheme,
            drydep_constants=resolved_dc,
            constants=resolved_consts,
        ),
        operator="diagnose_drydep_laminar_resistance",
        history_op=hist,
        constants=resolved_consts,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        policy=coerce_planner_policy(policy),
        extra_attrs=_FIELD_ATTRS["rb"],
        output_names=("rb",),
        input_units=("wind_speed", "dimensionless", "temperature", "pressure", None),
        input_names=("ustar", "diffusivity_ratio", "ts", "pressure", "molar_mass"),
        output_units=("s m-1",),
    )


# ---------------------------------------------------------------------------
# 7. `diagnose_drydep_surface_resistance`
# ---------------------------------------------------------------------------


def diagnose_drydep_surface_resistance(
    ts: Any,
    solar_rad: Any,
    rsto: Any,
    tile: Any,
    tile_nowet: Any,
    veg_type: Any,
    *,
    species: str = "O3",
    henry: float = 0.01,
    henry_exp: float = 2300.0,
    diffusivity_ratio: float = 1.6,
    reactivity: float = 1.0,
    season_we: Any = None,
    lai: Any = None,
    cos_sza: Any = None,
    molar_mass: float = 0.048,
    pressure: Any = None,
    kchem_drydep: int = 3,
    scheme: str | int = "wesely",
    drydep_constants: DryDepositionConstantsLike = None,
    constants: ThermodynamicConstantsLike = None,
    chunks: Any = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
) -> Any:
    """Compute OpenIFS CY50R1 gas surface/canopy resistance ``rc`` [s m-1]."""
    eff_scheme = _normalize_enum(
        scheme,
        "scheme",
        _SURF_ALIASES,
        "one of 'wesely', 'geos_chem', or 'geos_chem_v2'",
    )
    if eff_scheme == "geos_chem_v2":
        eff_kchem = _check_positive_int(kchem_drydep, "kchem_drydep", 3, 4)
        if eff_kchem == 3 and (cos_sza is None or pressure is None):
            raise ValueError(
                "scheme='geos_chem_v2' with kchem_drydep=3 requires cos_sza and pressure"
            )
    else:
        eff_kchem = int(kchem_drydep)
    _validate_int_index_array(tile, "tile")
    _validate_int_index_array(tile_nowet, "tile_nowet")
    _validate_int_index_array(veg_type, "veg_type")
    if season_we is not None:
        _validate_int_index_array(season_we, "season_we")
    resolved_dc = coerce_drydep_constants(drydep_constants)
    resolved_consts = coerce_constants(constants)
    resolved_budget = _resolve_budget(budget, policy, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_drydep_surface_resistance")
    hist = _append_domain_history(
        f"fullpos diagnose_drydep_surface_resistance(scheme={eff_scheme!r}, species={species!r})",
        "drydep_constants",
        resolved_dc,
    )
    float_dt = _resolve_work_dtype((ts, solar_rad, rsto, lai, cos_sza, pressure))
    i32 = np.dtype(np.int32)
    prim, extras = _prepare_pointwise_inputs(
        ts,
        (
            solar_rad,
            rsto,
            tile,
            tile_nowet,
            veg_type,
            season_we,
            lai,
            cos_sza,
            pressure,
        ),
    )

    def _kernel(
        ts_a: np.ndarray,
        fso_a: np.ndarray,
        rsto_a: np.ndarray,
        tile_a: np.ndarray,
        tnw_a: np.ndarray,
        veg_a: np.ndarray,
        sea_a: np.ndarray | None,
        lai_a: np.ndarray | None,
        csza_a: np.ndarray | None,
        pres_a: np.ndarray | None,
    ) -> Any:
        return native_fn(
            ts_a.astype(float_dt, copy=False),
            fso_a.astype(float_dt, copy=False),
            rsto_a.astype(float_dt, copy=False),
            tile_a,
            tnw_a,
            veg_a,
            species=str(species),
            henry=float(henry),
            henry_exp=float(henry_exp),
            diffusivity_ratio=float(diffusivity_ratio),
            reactivity=float(reactivity),
            season_we=sea_a,
            lai=_cast_opt(lai_a, float_dt),
            cos_sza=_cast_opt(csza_a, float_dt),
            molar_mass=float(molar_mass),
            pressure=_cast_opt(pres_a, float_dt),
            kchem_drydep=eff_kchem,
            scheme=eff_scheme,
            drydep_constants=resolved_dc,
            constants=resolved_consts,
        )

    return run_pointwise_slabbed(
        prim,
        extra_inputs=extras,
        kernel=_kernel,
        operator="diagnose_drydep_surface_resistance",
        history_op=hist,
        constants=resolved_consts,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        policy=coerce_planner_policy(policy),
        extra_attrs=_FIELD_ATTRS["rc"],
        output_names=("rc",),
        output_dtypes=(float_dt,),
        input_units=(
            "temperature",
            "energy_flux",
            "resistance",
            None,
            None,
            None,
            None,
            "dimensionless",
            "dimensionless",
            "pressure",
        ),
        input_names=(
            "ts",
            "solar_rad",
            "rsto",
            "tile",
            "tile_nowet",
            "veg_type",
            "season_we",
            "lai",
            "cos_sza",
            "pressure",
        ),
        output_units=("s m-1",),
        input_dtypes=(None, None, None, i32, i32, i32, i32, None, None, None),
    )


# ---------------------------------------------------------------------------
# 8. `diagnose_gas_dry_deposition_velocity`
# ---------------------------------------------------------------------------


def diagnose_gas_dry_deposition_velocity(
    tile_fracs: Any,
    lat: Any,
    pcvl: Any,
    pcvh: Any,
    plail: Any,
    plaih: Any,
    ktvl: Any,
    ktvh: Any,
    pcrl: Any,
    pcrh: Any,
    pcrhs: Any,
    ts: Any,
    solar_rad: Any,
    kclev: Any,
    ustar: Any,
    *,
    pressure: Any = None,
    cos_sza: Any = None,
    month: int = 6,
    species: str = "O3",
    henry: float = 0.01,
    henry_exp: float = 2300.0,
    diffusivity_ratio: float = 1.6,
    reactivity: float = 1.0,
    molar_mass: float = 0.048,
    kchem_drydep: int = 2,
    scheme: str | int = "wesely",
    drydep_constants: DryDepositionConstantsLike = None,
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
) -> Any:
    """Compute OpenIFS CY50R1 ``DEPVEL_WSL`` or ``DEPVEL_GC`` gas dry-deposition velocity [m s-1]."""
    eff_month = _check_positive_int(month, "month", 1, 12)
    eff_scheme = _normalize_enum(
        scheme,
        "scheme",
        _GAS_ALIASES,
        "one of 'wesely' or 'geos_chem'",
    )
    if eff_scheme == "geos_chem":
        eff_kchem = _check_positive_int(kchem_drydep, "kchem_drydep", 2, 4)
        if pressure is None:
            raise ValueError("scheme='geos_chem' requires pressure")
        if eff_kchem == 3 and cos_sza is None:
            raise ValueError("scheme='geos_chem' with kchem_drydep=3 requires cos_sza")
    else:
        eff_kchem = int(kchem_drydep)
    _validate_int_index_array(ktvl, "ktvl")
    _validate_int_index_array(ktvh, "ktvh")
    resolved_vdim = _resolve_axis_dim(
        tile_fracs,
        tile_dim,
        candidates=_TILE_DIM_CANDIDATES,
        axis=axis,
        dim_kwarg_name="tile_dim",
    )
    resolved_dc = coerce_drydep_constants(drydep_constants)
    resolved_consts = coerce_constants(constants)
    resolved_budget = _resolve_budget(budget, policy, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_gas_dry_deposition_velocity")
    hist = _append_domain_history(
        f"fullpos diagnose_gas_dry_deposition_velocity(scheme={eff_scheme!r}, species={species!r})",
        "drydep_constants",
        resolved_dc,
    )

    result = run_multi_field_column_op(
        tile_fracs,
        full_items=[("tile_fracs", tile_fracs, "float")],
        half_items=(),
        sfc_items=[
            ("lat", lat, "float"),
            ("pcvl", pcvl, "float"),
            ("pcvh", pcvh, "float"),
            ("plail", plail, "float"),
            ("plaih", plaih, "float"),
            ("ktvl", ktvl, "u32"),
            ("ktvh", ktvh, "u32"),
            ("pcrl", pcrl, "float"),
            ("pcrh", pcrh, "float"),
            ("pcrhs", pcrhs, "float"),
            ("ts", ts, "float"),
            ("solar_rad", solar_rad, "float"),
            ("kclev", kclev, "float"),
            ("ustar", ustar, "float"),
            ("pressure", pressure, "float"),
            ("cos_sza", cos_sza, "float"),
        ],
        kernel=lambda full, _half, sfc: {
            "v_dep": native_fn(
                full["tile_fracs"],
                sfc["lat"],
                sfc["pcvl"],
                sfc["pcvh"],
                sfc["plail"],
                sfc["plaih"],
                sfc["ktvl"],
                sfc["ktvh"],
                sfc["pcrl"],
                sfc["pcrh"],
                sfc["pcrhs"],
                sfc["ts"],
                sfc["solar_rad"],
                sfc["kclev"],
                sfc["ustar"],
                pressure=sfc.get("pressure"),
                cos_sza=sfc.get("cos_sza"),
                month=eff_month,
                species=str(species),
                henry=float(henry),
                henry_exp=float(henry_exp),
                diffusivity_ratio=float(diffusivity_ratio),
                reactivity=float(reactivity),
                molar_mass=float(molar_mass),
                kchem_drydep=eff_kchem,
                scheme=eff_scheme,
                drydep_constants=resolved_dc,
                constants=resolved_consts,
            )
        },
        output_specs=_GAS_DEPVEL_SPECS,
        field_attrs=_FIELD_ATTRS,
        vertical_dim=resolved_vdim,
        half_level_dim=None,
        axis=axis,
        chunks=chunks,
        n_fields=18,
        operator="diagnose_gas_dry_deposition_velocity",
        history_op=hist,
        resolved_constants=resolved_consts,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        min_nlev=1,
        input_units={
            "tile_fracs": "dimensionless",
            "pcvl": "dimensionless",
            "pcvh": "dimensionless",
            "plail": "dimensionless",
            "plaih": "dimensionless",
            "pcrl": "resistance",
            "pcrh": "resistance",
            "pcrhs": "resistance",
            "ts": "temperature",
            "solar_rad": "energy_flux",
            "ustar": "wind_speed",
            "pressure": "pressure",
            "cos_sza": "dimensionless",
        },
    )
    return result["v_dep"]
