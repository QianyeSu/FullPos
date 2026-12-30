"""Pure-Rust OpenIFS CY50R1 solar geometry, cloud effective radius, and CDNC/IN activation."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Union

from .._resource_budget import PlannerPolicy, ResourceBudget, resource_budget
from .._vertical.constants import ThermodynamicConstantsLike, coerce_constants
from ..native import load_native_fn
from ._column_batch import run_multi_field_column_op
from ._dispatch import run_pointwise_slabbed
from .clouds_fog import _normalize_enum
from .moist_thermo import (
    _append_domain_history,
    _coerce_domain_constants,
    _prepare_pointwise_inputs,
)

if TYPE_CHECKING:
    from .._fullpos_rs import (
        CdncActivationConstants as CdncActivationConstants,
        IceEffectiveRadiusConstants as IceEffectiveRadiusConstants,
        LiquidEffectiveRadiusConstants as LiquidEffectiveRadiusConstants,
        SolarZenithConstants as SolarZenithConstants,
    )

SolarZenithConstantsLike = Union["SolarZenithConstants", Mapping[str, float], None]
LiquidEffectiveRadiusConstantsLike = Union[
    "LiquidEffectiveRadiusConstants", Mapping[str, float], None
]
IceEffectiveRadiusConstantsLike = Union[
    "IceEffectiveRadiusConstants", Mapping[str, float], None
]
CdncActivationConstantsLike = Union[
    "CdncActivationConstants", Mapping[str, float], None
]

LIQUID_EFFECTIVE_RADIUS_SCHEMES: tuple[str, ...] = ("pressure", "land_sea", "martin")
ICE_EFFECTIVE_RADIUS_SCHEMES: tuple[str, ...] = (
    "fixed",
    "liou_ou",
    "liou_ou_jakob_klein",
    "sun_rikus",
)
TEGEN_AEROSOL_TYPES: tuple[str, ...] = ("su_om", "ss", "dd", "bc")

__all__ = [
    "ICE_EFFECTIVE_RADIUS_SCHEMES",
    "LIQUID_EFFECTIVE_RADIUS_SCHEMES",
    "TEGEN_AEROSOL_TYPES",
    "CdncActivationConstants",
    "CdncActivationConstantsLike",
    "IceEffectiveRadiusConstants",
    "IceEffectiveRadiusConstantsLike",
    "LiquidEffectiveRadiusConstants",
    "LiquidEffectiveRadiusConstantsLike",
    "SolarZenithConstants",
    "SolarZenithConstantsLike",
    "coerce_cdnc_activation_constants",
    "coerce_ice_effective_radius_constants",
    "coerce_liquid_effective_radius_constants",
    "coerce_solar_zenith_constants",
    "diagnose_cdnc_activation",
    "diagnose_cdnc_activation_climatology",
    "diagnose_cos_sza",
    "diagnose_ice_effective_radius",
    "diagnose_liquid_effective_radius",
]

_LIQ_RE_ALIASES: dict[str, str] = {
    "0": "pressure",
    "pressure": "pressure",
    "era15": "pressure",
    "1": "land_sea",
    "land_sea": "land_sea",
    "zhang_rossow": "land_sea",
    "2": "martin",
    "martin": "martin",
    "martin_wood": "martin",
}

_ICE_RE_ALIASES: dict[str, str] = {
    "0": "fixed",
    "fixed": "fixed",
    "1": "liou_ou",
    "liou_ou": "liou_ou",
    "2": "liou_ou_jakob_klein",
    "liou_ou_jakob_klein": "liou_ou_jakob_klein",
    "jakob_klein": "liou_ou_jakob_klein",
    "3": "sun_rikus",
    "sun_rikus": "sun_rikus",
    "sun": "sun_rikus",
}

_RAD_MICRO_FIELD_ATTRS: dict[str, dict[str, str]] = {
    "cos_sza": {"units": "1", "long_name": "Cosine of solar zenith angle"},
    "re_liq": {"units": "um", "long_name": "Liquid cloud effective radius"},
    "re_ice": {"units": "um", "long_name": "Ice cloud effective radius"},
    "plcrit_aer": {
        "units": "kg kg-1",
        "long_name": "Aerosol-aware critical liquid mixing ratio for autoconversion",
    },
    "picrit_aer": {
        "units": "kg kg-1",
        "long_name": "Aerosol-aware critical ice mixing ratio for autoconversion",
    },
    "pre_liq": {
        "units": "m",
        "long_name": "Diagnosed liquid cloud droplet effective radius (AER_CLD/AER_CLCLD)",
    },
    "pre_ice": {
        "units": "um",
        "long_name": "Diagnosed ice crystal effective radius (AER_CLD/AER_CLCLD)",
    },
    "pccn": {
        "units": "cm-3",
        "long_name": "Liquid cloud condensation nuclei concentration",
    },
    "pnice": {"units": "cm-3", "long_name": "Ice crystal number concentration"},
}

_CDNC_OUTPUT_SPECS: tuple[tuple[str, str, str], ...] = (
    ("plcrit_aer", "full", "float"),
    ("picrit_aer", "full", "float"),
    ("pre_liq", "full", "float"),
    ("pre_ice", "full", "float"),
    ("pccn", "full", "float"),
    ("pnice", "full", "float"),
)

_NATIVE_CONSTANTS = frozenset(
    {
        "SolarZenithConstants",
        "LiquidEffectiveRadiusConstants",
        "IceEffectiveRadiusConstants",
        "CdncActivationConstants",
    }
)


def __getattr__(name: str) -> Any:
    if name in _NATIVE_CONSTANTS:
        val = load_native_fn(name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def coerce_solar_zenith_constants(
    solar_constants: SolarZenithConstantsLike,
) -> SolarZenithConstants | None:
    """Normalize ``solar_constants`` to a validated native bundle or ``None`` for defaults."""
    return _coerce_domain_constants(
        solar_constants, "SolarZenithConstants", "solar_constants"
    )


def coerce_liquid_effective_radius_constants(
    liquid_constants: LiquidEffectiveRadiusConstantsLike,
) -> LiquidEffectiveRadiusConstants | None:
    """Normalize ``liquid_constants`` to a validated native bundle or ``None`` for defaults."""
    return _coerce_domain_constants(
        liquid_constants, "LiquidEffectiveRadiusConstants", "liquid_constants"
    )


def coerce_ice_effective_radius_constants(
    ice_constants: IceEffectiveRadiusConstantsLike,
) -> IceEffectiveRadiusConstants | None:
    """Normalize ``ice_constants`` to a validated native bundle or ``None`` for defaults."""
    return _coerce_domain_constants(
        ice_constants, "IceEffectiveRadiusConstants", "ice_constants"
    )


def coerce_cdnc_activation_constants(
    cdnc_constants: CdncActivationConstantsLike,
) -> CdncActivationConstants | None:
    """Normalize ``cdnc_constants`` to a validated native bundle or ``None`` for defaults."""
    return _coerce_domain_constants(
        cdnc_constants, "CdncActivationConstants", "cdnc_constants"
    )


def _resolve_budget_and_policy(
    budget: ResourceBudget | None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None,
    max_mem: int | float | str | None,
    clamp_low_ram: bool | None = None,
) -> ResourceBudget | None:
    if budget is None and policy is None and max_mem is None and clamp_low_ram is None:
        return None
    return resource_budget(
        budget,
        max_mem=max_mem,
        clamp_low_ram=clamp_low_ram,
        policy=policy,
    ).budget


def _resolve_prog_aerosols(
    species: Mapping[str, Any] | Sequence[Any] | None,
    overrides: dict[str, Any],
) -> tuple[Any, Any, Any, Any, Any]:
    slots: dict[str, Any] = dict(overrides)
    if species is not None:
        if isinstance(species, Mapping):
            key_aliases: dict[str, tuple[str, ...]] = {
                "aero_ss": ("aero_ss", "ss", "ss1"),
                "aero_om": ("aero_om", "om", "om_phil"),
                "aero_bc": ("aero_bc", "bc", "bc_phil"),
                "aero_su": ("aero_su", "su"),
                "aero_du": ("aero_du", "du", "dd", "dd1"),
            }
            for target, candidates in key_aliases.items():
                if slots[target] is None:
                    for cand in candidates:
                        if cand in species and species[cand] is not None:
                            slots[target] = species[cand]
                            break
        else:
            seq = list(species)
            if len(seq) == 5:
                order = ("aero_ss", "aero_om", "aero_bc", "aero_su", "aero_du")
                for target, item in zip(order, seq, strict=False):
                    if slots[target] is None:
                        slots[target] = item
            elif len(seq) >= 11:
                idx_map = (
                    ("aero_ss", 0),
                    ("aero_du", 3),
                    ("aero_om", 6),
                    ("aero_bc", 8),
                    ("aero_su", 10),
                )
                for target, idx in idx_map:
                    if slots[target] is None:
                        slots[target] = seq[idx]
            else:
                raise ValueError(
                    f"species sequence must contain 5 or >= 11 fields, got {len(seq)}"
                )
    missing = [k for k, v in slots.items() if v is None]
    if missing:
        raise ValueError(f"diagnose_cdnc_activation missing aerosol fields: {missing}")
    return (
        slots["aero_ss"],
        slots["aero_om"],
        slots["aero_bc"],
        slots["aero_su"],
        slots["aero_du"],
    )


def _resolve_clim_qaer(
    qaer: Mapping[str, Any] | Sequence[Any] | None,
    overrides: dict[str, Any],
) -> tuple[Any, Any, Any, Any]:
    slots: dict[str, Any] = dict(overrides)
    if qaer is not None:
        if isinstance(qaer, Mapping):
            key_aliases: dict[str, tuple[str, ...]] = {
                "qaer_su": ("qaer_su", "su_om", "su"),
                "qaer_ss": ("qaer_ss", "ss"),
                "qaer_dd": ("qaer_dd", "dd", "du"),
                "qaer_bc": ("qaer_bc", "bc"),
            }
            for target, candidates in key_aliases.items():
                if slots[target] is None:
                    for cand in candidates:
                        if cand in qaer and qaer[cand] is not None:
                            slots[target] = qaer[cand]
                            break
        else:
            seq = list(qaer)
            if len(seq) < 4:
                raise ValueError(
                    f"qaer sequence must contain at least 4 aerosol optical depth fields, got {len(seq)}"
                )
            for target, item in zip(
                ("qaer_su", "qaer_ss", "qaer_dd", "qaer_bc"), seq[:4], strict=False
            ):
                if slots[target] is None:
                    slots[target] = item
    missing = [k for k, v in slots.items() if v is None]
    if missing:
        raise ValueError(
            f"diagnose_cdnc_activation_climatology missing aerosol optical depth fields: {missing}"
        )
    return (
        slots["qaer_su"],
        slots["qaer_ss"],
        slots["qaer_dd"],
        slots["qaer_bc"],
    )


def diagnose_cos_sza(
    sin_lat: Any,
    lon_rad: Any,
    *,
    sin_decl: float,
    cos_decl: float,
    solar_time_rad: float,
    timestep_s: float = 900.0,
    nradfr: int = 1,
    radiation_timestep: bool = False,
    average_sza: bool = True,
    centred_time_sza: bool = True,
    solar_constants: SolarZenithConstantsLike = None,
    chunks: Any = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
) -> Any:
    """Diagnose cosine of solar zenith angle following OpenIFS CY50R1 ``COS_SZA``."""
    resolved_sc = coerce_solar_zenith_constants(solar_constants)
    resolved_budget = _resolve_budget_and_policy(budget, policy, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_cos_sza")
    prim, extras = _prepare_pointwise_inputs(sin_lat, (lon_rad,))
    return run_pointwise_slabbed(
        prim,
        extra_inputs=extras,
        kernel=lambda slat_arr, lon_arr: native_fn(
            slat_arr,
            lon_arr,
            sin_decl=float(sin_decl),
            cos_decl=float(cos_decl),
            solar_time_rad=float(solar_time_rad),
            timestep_s=float(timestep_s),
            nradfr=int(nradfr),
            radiation_timestep=bool(radiation_timestep),
            average_sza=bool(average_sza),
            centred_time_sza=bool(centred_time_sza),
            solar_constants=resolved_sc,
        ),
        operator="diagnose_cos_sza",
        history_op=_append_domain_history(
            f"fullpos diagnose_cos_sza(radiation_timestep={bool(radiation_timestep)}, "
            f"average_sza={bool(average_sza)})",
            "solar_constants",
            resolved_sc,
        ),
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        extra_attrs=_RAD_MICRO_FIELD_ATTRS["cos_sza"],
        output_names=("cos_sza",),
        input_units=("dimensionless", "angle"),
        input_names=("sin_lat", "lon_rad"),
        output_units=("1",),
    )


def diagnose_liquid_effective_radius(
    pressure: Any,
    temperature: Any,
    cloud_frac: Any,
    q_liq: Any,
    q_rain: Any,
    land_frac: Any,
    *,
    ccn_land: Any = None,
    ccn_sea: Any = None,
    pert: Any = None,
    scheme: str | int = "martin",
    use_ccn_land_field: bool = True,
    use_ccn_sea_field: bool = True,
    liquid_constants: LiquidEffectiveRadiusConstantsLike = None,
    constants: ThermodynamicConstantsLike = None,
    vertical_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
) -> Any:
    """Diagnose liquid cloud effective radius [um] following OpenIFS CY50R1 ``LIQUID_EFFECTIVE_RADIUS``."""
    eff_scheme = _normalize_enum(
        scheme,
        "scheme",
        _LIQ_RE_ALIASES,
        "'pressure', 'land_sea', or 'martin'",
    )
    resolved_lc = coerce_liquid_effective_radius_constants(liquid_constants)
    resolved_consts = coerce_constants(constants)
    resolved_budget = _resolve_budget_and_policy(budget, policy, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_liquid_effective_radius")

    hist = _append_domain_history(
        f"fullpos diagnose_liquid_effective_radius(scheme={eff_scheme!r})",
        "liquid_constants",
        resolved_lc,
    )
    result = run_multi_field_column_op(
        pressure,
        full_items=[
            ("pressure", pressure, "float"),
            ("temperature", temperature, "float"),
            ("cloud_frac", cloud_frac, "float"),
            ("q_liq", q_liq, "float"),
            ("q_rain", q_rain, "float"),
        ],
        half_items=(),
        sfc_items=[
            ("land_frac", land_frac, "float"),
            ("ccn_land", ccn_land, "float"),
            ("ccn_sea", ccn_sea, "float"),
            ("pert", pert, "float"),
        ],
        kernel=lambda full, _half, sfc: {
            "re_liq": native_fn(
                full["pressure"],
                full["temperature"],
                full["cloud_frac"],
                full["q_liq"],
                full["q_rain"],
                sfc["land_frac"],
                ccn_land=sfc.get("ccn_land"),
                ccn_sea=sfc.get("ccn_sea"),
                pert=sfc.get("pert"),
                scheme=eff_scheme,
                use_ccn_land_field=bool(use_ccn_land_field),
                use_ccn_sea_field=bool(use_ccn_sea_field),
                liquid_constants=resolved_lc,
                constants=resolved_consts,
            )
        },
        output_specs=[("re_liq", "full", "float")],
        field_attrs=_RAD_MICRO_FIELD_ATTRS,
        vertical_dim=vertical_dim,
        half_level_dim=None,
        axis=axis,
        chunks=chunks,
        n_fields=7,
        operator="diagnose_liquid_effective_radius",
        history_op=hist,
        resolved_constants=resolved_consts,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        min_nlev=1,
        input_units={
            "pressure": "pressure",
            "temperature": "temperature",
            "cloud_frac": "dimensionless",
            "q_liq": "mixing_ratio",
            "q_rain": "mixing_ratio",
            "land_frac": "dimensionless",
        },
    )
    return result["re_liq"]


def diagnose_ice_effective_radius(
    pressure: Any,
    temperature: Any,
    cloud_frac: Any,
    q_ice: Any,
    q_snow: Any,
    sin_lat: Any,
    *,
    pert: Any = None,
    scheme: str | int = "sun_rikus",
    lat_varying_min_ice: bool = True,
    pertpar: bool = False,
    ice_constants: IceEffectiveRadiusConstantsLike = None,
    constants: ThermodynamicConstantsLike = None,
    vertical_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
) -> Any:
    """Diagnose ice cloud effective radius [um] following OpenIFS CY50R1 ``ICE_EFFECTIVE_RADIUS``."""
    eff_scheme = _normalize_enum(
        scheme,
        "scheme",
        _ICE_RE_ALIASES,
        "'fixed', 'liou_ou', 'liou_ou_jakob_klein', or 'sun_rikus'",
    )
    resolved_ic = coerce_ice_effective_radius_constants(ice_constants)
    resolved_consts = coerce_constants(constants)
    resolved_budget = _resolve_budget_and_policy(budget, policy, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_ice_effective_radius")

    hist = _append_domain_history(
        f"fullpos diagnose_ice_effective_radius(scheme={eff_scheme!r})",
        "ice_constants",
        resolved_ic,
    )
    result = run_multi_field_column_op(
        pressure,
        full_items=[
            ("pressure", pressure, "float"),
            ("temperature", temperature, "float"),
            ("cloud_frac", cloud_frac, "float"),
            ("q_ice", q_ice, "float"),
            ("q_snow", q_snow, "float"),
        ],
        half_items=(),
        sfc_items=[
            ("sin_lat", sin_lat, "float"),
            ("pert", pert, "float"),
        ],
        kernel=lambda full, _half, sfc: {
            "re_ice": native_fn(
                full["pressure"],
                full["temperature"],
                full["cloud_frac"],
                full["q_ice"],
                full["q_snow"],
                sfc["sin_lat"],
                pert=sfc.get("pert"),
                scheme=eff_scheme,
                lat_varying_min_ice=bool(lat_varying_min_ice),
                pertpar=bool(pertpar),
                ice_constants=resolved_ic,
                constants=resolved_consts,
            )
        },
        output_specs=[("re_ice", "full", "float")],
        field_attrs=_RAD_MICRO_FIELD_ATTRS,
        vertical_dim=vertical_dim,
        half_level_dim=None,
        axis=axis,
        chunks=chunks,
        n_fields=7,
        operator="diagnose_ice_effective_radius",
        history_op=hist,
        resolved_constants=resolved_consts,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        min_nlev=1,
        input_units={
            "pressure": "pressure",
            "temperature": "temperature",
            "cloud_frac": "dimensionless",
            "q_ice": "mixing_ratio",
            "q_snow": "mixing_ratio",
            "sin_lat": "dimensionless",
        },
    )
    return result["re_ice"]


def diagnose_cdnc_activation(
    pt: Any,
    pap: Any,
    pl: Any,
    pi: Any,
    pa: Any,
    species: Mapping[str, Any] | Sequence[Any] | None = None,
    *,
    aero_ss: Any = None,
    aero_om: Any = None,
    aero_bc: Any = None,
    aero_su: Any = None,
    aero_du: Any = None,
    warm_phase: bool = True,
    ice_phase: bool = True,
    cdnc_constants: CdncActivationConstantsLike = None,
    constants: ThermodynamicConstantsLike = None,
    vertical_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
) -> dict[str, Any]:
    """Diagnose prognostic aerosol-cloud CDNC/IN activation following OpenIFS CY50R1 ``AER_CLD``."""
    ss_in, om_in, bc_in, su_in, du_in = _resolve_prog_aerosols(
        species,
        {
            "aero_ss": aero_ss,
            "aero_om": aero_om,
            "aero_bc": aero_bc,
            "aero_su": aero_su,
            "aero_du": aero_du,
        },
    )
    resolved_cc = coerce_cdnc_activation_constants(cdnc_constants)
    resolved_consts = coerce_constants(constants)
    resolved_budget = _resolve_budget_and_policy(budget, policy, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_cdnc_activation")

    hist = _append_domain_history(
        f"fullpos diagnose_cdnc_activation(warm_phase={bool(warm_phase)}, ice_phase={bool(ice_phase)})",
        "cdnc_constants",
        resolved_cc,
    )
    return run_multi_field_column_op(
        pt,
        full_items=[
            ("aero_ss", ss_in, "float"),
            ("aero_om", om_in, "float"),
            ("aero_bc", bc_in, "float"),
            ("aero_su", su_in, "float"),
            ("aero_du", du_in, "float"),
            ("pt", pt, "float"),
            ("pap", pap, "float"),
            ("pl", pl, "float"),
            ("pi", pi, "float"),
            ("pa", pa, "float"),
        ],
        half_items=(),
        sfc_items=(),
        kernel=lambda full, _half, _sfc: native_fn(
            full["aero_ss"],
            full["aero_om"],
            full["aero_bc"],
            full["aero_su"],
            full["aero_du"],
            full["pt"],
            full["pap"],
            full["pl"],
            full["pi"],
            full["pa"],
            warm_phase=bool(warm_phase),
            ice_phase=bool(ice_phase),
            cdnc_constants=resolved_cc,
            constants=resolved_consts,
        ),
        output_specs=_CDNC_OUTPUT_SPECS,
        field_attrs=_RAD_MICRO_FIELD_ATTRS,
        vertical_dim=vertical_dim,
        half_level_dim=None,
        axis=axis,
        chunks=chunks,
        n_fields=16,
        operator="diagnose_cdnc_activation",
        history_op=hist,
        resolved_constants=resolved_consts,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        min_nlev=1,
        input_units={
            "pt": "temperature",
            "pap": "pressure",
            "pl": "mixing_ratio",
            "pi": "mixing_ratio",
            "pa": "dimensionless",
            "aero_ss": "mixing_ratio",
            "aero_om": "mixing_ratio",
            "aero_bc": "mixing_ratio",
            "aero_su": "mixing_ratio",
            "aero_du": "mixing_ratio",
        },
    )


def diagnose_cdnc_activation_climatology(
    paph: Any,
    pap: Any,
    pt: Any,
    pq: Any,
    pl: Any,
    pi: Any,
    pa: Any,
    qaer: Mapping[str, Any] | Sequence[Any] | None = None,
    *,
    qaer_su: Any = None,
    qaer_ss: Any = None,
    qaer_dd: Any = None,
    qaer_bc: Any = None,
    pqsat: Any = None,
    warm_phase: bool = True,
    ice_phase: bool = True,
    cdnc_constants: CdncActivationConstantsLike = None,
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
    """Diagnose climatological-AOD CDNC/IN activation following OpenIFS CY50R1 ``AER_CLCLD``."""
    su_in, ss_in, dd_in, bc_in = _resolve_clim_qaer(
        qaer,
        {
            "qaer_su": qaer_su,
            "qaer_ss": qaer_ss,
            "qaer_dd": qaer_dd,
            "qaer_bc": qaer_bc,
        },
    )
    resolved_cc = coerce_cdnc_activation_constants(cdnc_constants)
    resolved_consts = coerce_constants(constants)
    resolved_budget = _resolve_budget_and_policy(budget, policy, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_cdnc_activation_climatology")

    hist = _append_domain_history(
        f"fullpos diagnose_cdnc_activation_climatology(warm_phase={bool(warm_phase)}, "
        f"ice_phase={bool(ice_phase)})",
        "cdnc_constants",
        resolved_cc,
    )
    return run_multi_field_column_op(
        pt,
        full_items=[
            ("qaer_su", su_in, "float"),
            ("qaer_ss", ss_in, "float"),
            ("qaer_dd", dd_in, "float"),
            ("qaer_bc", bc_in, "float"),
            ("pap", pap, "float"),
            ("pt", pt, "float"),
            ("pq", pq, "float"),
            ("pqsat", pqsat, "float"),
            ("pl", pl, "float"),
            ("pi", pi, "float"),
            ("pa", pa, "float"),
        ],
        half_items=[("paph", paph, "float")],
        sfc_items=(),
        kernel=lambda full, half, _sfc: native_fn(
            full["qaer_su"],
            full["qaer_ss"],
            full["qaer_dd"],
            full["qaer_bc"],
            half["paph"],
            full["pap"],
            full["pt"],
            full["pq"],
            full["pl"],
            full["pi"],
            full["pa"],
            pqsat=full.get("pqsat"),
            warm_phase=bool(warm_phase),
            ice_phase=bool(ice_phase),
            cdnc_constants=resolved_cc,
            constants=resolved_consts,
        ),
        output_specs=_CDNC_OUTPUT_SPECS,
        field_attrs=_RAD_MICRO_FIELD_ATTRS,
        vertical_dim=vertical_dim,
        half_level_dim=half_level_dim,
        axis=axis,
        chunks=chunks,
        n_fields=18,
        operator="diagnose_cdnc_activation_climatology",
        history_op=hist,
        resolved_constants=resolved_consts,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        min_nlev=1,
        input_units={
            "paph": "pressure",
            "pap": "pressure",
            "pt": "temperature",
            "pq": "specific_humidity",
            "pqsat": "specific_humidity",
            "pl": "mixing_ratio",
            "pi": "mixing_ratio",
            "pa": "dimensionless",
        },
    )


class _RadiationMicrophysicsDataArrayMixin:
    """Radiation geometry, effective radius, and CDNC activation ``.fp`` methods for ``DataArray``."""

    __slots__ = ()
    _obj: Any
    _call_physics: Callable[..., Any]

    def diagnose_cos_sza(
        self,
        lon_rad: Any,
        *,
        sin_decl: float,
        cos_decl: float,
        solar_time_rad: float,
        timestep_s: float = 900.0,
        nradfr: int = 1,
        radiation_timestep: bool = False,
        average_sza: bool = True,
        centred_time_sza: bool = True,
        solar_constants: SolarZenithConstantsLike = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: ResourceBudget | None = None,
        policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    ) -> Any:
        """Diagnose cosine of solar zenith angle via :func:`fullpos.physics.diagnose_cos_sza`."""
        return self._call_physics(
            "diagnose_cos_sza",
            self._obj,
            lon_rad,
            sin_decl=sin_decl,
            cos_decl=cos_decl,
            solar_time_rad=solar_time_rad,
            timestep_s=timestep_s,
            nradfr=nradfr,
            radiation_timestep=radiation_timestep,
            average_sza=average_sza,
            centred_time_sza=centred_time_sza,
            solar_constants=solar_constants,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )

    def diagnose_liquid_effective_radius(
        self,
        temperature: Any,
        cloud_frac: Any,
        q_liq: Any,
        q_rain: Any,
        land_frac: Any,
        *,
        ccn_land: Any = None,
        ccn_sea: Any = None,
        pert: Any = None,
        scheme: str | int = "martin",
        use_ccn_land_field: bool = True,
        use_ccn_sea_field: bool = True,
        liquid_constants: LiquidEffectiveRadiusConstantsLike = None,
        constants: ThermodynamicConstantsLike = None,
        vertical_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: ResourceBudget | None = None,
        policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    ) -> Any:
        """Diagnose liquid effective radius via :func:`fullpos.physics.diagnose_liquid_effective_radius`."""
        return self._call_physics(
            "diagnose_liquid_effective_radius",
            self._obj,
            temperature,
            cloud_frac,
            q_liq,
            q_rain,
            land_frac,
            ccn_land=ccn_land,
            ccn_sea=ccn_sea,
            pert=pert,
            scheme=scheme,
            use_ccn_land_field=use_ccn_land_field,
            use_ccn_sea_field=use_ccn_sea_field,
            liquid_constants=liquid_constants,
            constants=constants,
            vertical_dim=vertical_dim,
            axis=axis,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )

    def diagnose_ice_effective_radius(
        self,
        temperature: Any,
        cloud_frac: Any,
        q_ice: Any,
        q_snow: Any,
        sin_lat: Any,
        *,
        pert: Any = None,
        scheme: str | int = "sun_rikus",
        lat_varying_min_ice: bool = True,
        pertpar: bool = False,
        ice_constants: IceEffectiveRadiusConstantsLike = None,
        constants: ThermodynamicConstantsLike = None,
        vertical_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: ResourceBudget | None = None,
        policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    ) -> Any:
        """Diagnose ice effective radius via :func:`fullpos.physics.diagnose_ice_effective_radius`."""
        return self._call_physics(
            "diagnose_ice_effective_radius",
            self._obj,
            temperature,
            cloud_frac,
            q_ice,
            q_snow,
            sin_lat,
            pert=pert,
            scheme=scheme,
            lat_varying_min_ice=lat_varying_min_ice,
            pertpar=pertpar,
            ice_constants=ice_constants,
            constants=constants,
            vertical_dim=vertical_dim,
            axis=axis,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )

    def diagnose_cdnc_activation(
        self,
        pap: Any,
        pl: Any,
        pi: Any,
        pa: Any,
        species: Mapping[str, Any] | Sequence[Any] | None = None,
        *,
        aero_ss: Any = None,
        aero_om: Any = None,
        aero_bc: Any = None,
        aero_su: Any = None,
        aero_du: Any = None,
        warm_phase: bool = True,
        ice_phase: bool = True,
        cdnc_constants: CdncActivationConstantsLike = None,
        constants: ThermodynamicConstantsLike = None,
        vertical_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: ResourceBudget | None = None,
        policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    ) -> dict[str, Any]:
        """Diagnose prognostic CDNC/IN activation via :func:`fullpos.physics.diagnose_cdnc_activation`."""
        return self._call_physics(
            "diagnose_cdnc_activation",
            self._obj,
            pap,
            pl,
            pi,
            pa,
            species=species,
            aero_ss=aero_ss,
            aero_om=aero_om,
            aero_bc=aero_bc,
            aero_su=aero_su,
            aero_du=aero_du,
            warm_phase=warm_phase,
            ice_phase=ice_phase,
            cdnc_constants=cdnc_constants,
            constants=constants,
            vertical_dim=vertical_dim,
            axis=axis,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )

    def diagnose_cdnc_activation_climatology(
        self,
        pap: Any,
        pt: Any,
        pq: Any,
        pl: Any,
        pi: Any,
        pa: Any,
        qaer: Mapping[str, Any] | Sequence[Any] | None = None,
        *,
        qaer_su: Any = None,
        qaer_ss: Any = None,
        qaer_dd: Any = None,
        qaer_bc: Any = None,
        pqsat: Any = None,
        warm_phase: bool = True,
        ice_phase: bool = True,
        cdnc_constants: CdncActivationConstantsLike = None,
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
        """Diagnose climatological-AOD CDNC/IN activation via :func:`fullpos.physics.diagnose_cdnc_activation_climatology`."""
        return self._call_physics(
            "diagnose_cdnc_activation_climatology",
            self._obj,
            pap,
            pt,
            pq,
            pl,
            pi,
            pa,
            qaer=qaer,
            qaer_su=qaer_su,
            qaer_ss=qaer_ss,
            qaer_dd=qaer_dd,
            qaer_bc=qaer_bc,
            pqsat=pqsat,
            warm_phase=warm_phase,
            ice_phase=ice_phase,
            cdnc_constants=cdnc_constants,
            constants=constants,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )


class _RadiationMicrophysicsDatasetMixin:
    """Radiation geometry, effective radius, and CDNC activation ``.fp`` methods for ``Dataset``."""

    __slots__ = ()
    _obj: Any
    _call_physics: Callable[..., Any]
    _resolve_ds: Callable[..., list[Any]]
    _resolve_opt_ds: Callable[..., Any]

    def diagnose_cos_sza(
        self,
        *,
        sin_lat: Any = None,
        lon_rad: Any = None,
        sin_decl: float,
        cos_decl: float,
        solar_time_rad: float,
        timestep_s: float = 900.0,
        nradfr: int = 1,
        radiation_timestep: bool = False,
        average_sza: bool = True,
        centred_time_sza: bool = True,
        solar_constants: SolarZenithConstantsLike = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: ResourceBudget | None = None,
        policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    ) -> Any:
        """Diagnose cosine of solar zenith angle from variables in this ``Dataset``."""
        slat_da, lon_da = self._resolve_ds(
            (
                (sin_lat, ("sin_lat", "pgemu", "gemu"), "sin_lat"),
                (lon_rad, ("lon_rad", "pgelam", "gelam"), "lon_rad"),
            )
        )
        return self._call_physics(
            "diagnose_cos_sza",
            slat_da,
            lon_da,
            sin_decl=sin_decl,
            cos_decl=cos_decl,
            solar_time_rad=solar_time_rad,
            timestep_s=timestep_s,
            nradfr=nradfr,
            radiation_timestep=radiation_timestep,
            average_sza=average_sza,
            centred_time_sza=centred_time_sza,
            solar_constants=solar_constants,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )

    def diagnose_liquid_effective_radius(
        self,
        *,
        pressure: Any = None,
        temperature: Any = None,
        cloud_frac: Any = None,
        q_liq: Any = None,
        q_rain: Any = None,
        land_frac: Any = None,
        ccn_land: Any = None,
        ccn_sea: Any = None,
        pert: Any = None,
        scheme: str | int = "martin",
        use_ccn_land_field: bool = True,
        use_ccn_sea_field: bool = True,
        liquid_constants: LiquidEffectiveRadiusConstantsLike = None,
        constants: ThermodynamicConstantsLike = None,
        vertical_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: ResourceBudget | None = None,
        policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    ) -> Any:
        """Diagnose liquid effective radius from variables in this ``Dataset``."""
        p_da, t_da, cc_da, ql_da, qr_da, land_da = self._resolve_ds(
            (
                (pressure, ("pressure", "p", "pres"), "pressure"),
                (temperature, ("temperature", "t", "temp"), "temperature"),
                (cloud_frac, ("cloud_frac", "cc", "a"), "cloud_frac"),
                (q_liq, ("q_liq", "ql", "clwc"), "q_liq"),
                (q_rain, ("q_rain", "qr", "crwc"), "q_rain"),
                (land_frac, ("land_frac", "lsm"), "land_frac"),
            )
        )
        return self._call_physics(
            "diagnose_liquid_effective_radius",
            p_da,
            t_da,
            cc_da,
            ql_da,
            qr_da,
            land_da,
            ccn_land=self._resolve_opt_ds(ccn_land, "ccn_land"),
            ccn_sea=self._resolve_opt_ds(ccn_sea, "ccn_sea"),
            pert=self._resolve_opt_ds(pert, "pert"),
            scheme=scheme,
            use_ccn_land_field=use_ccn_land_field,
            use_ccn_sea_field=use_ccn_sea_field,
            liquid_constants=liquid_constants,
            constants=constants,
            vertical_dim=vertical_dim,
            axis=axis,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )

    def diagnose_ice_effective_radius(
        self,
        *,
        pressure: Any = None,
        temperature: Any = None,
        cloud_frac: Any = None,
        q_ice: Any = None,
        q_snow: Any = None,
        sin_lat: Any = None,
        pert: Any = None,
        scheme: str | int = "sun_rikus",
        lat_varying_min_ice: bool = True,
        pertpar: bool = False,
        ice_constants: IceEffectiveRadiusConstantsLike = None,
        constants: ThermodynamicConstantsLike = None,
        vertical_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: ResourceBudget | None = None,
        policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    ) -> Any:
        """Diagnose ice effective radius from variables in this ``Dataset``."""
        p_da, t_da, cc_da, qi_da, qs_da, slat_da = self._resolve_ds(
            (
                (pressure, ("pressure", "p", "pres"), "pressure"),
                (temperature, ("temperature", "t", "temp"), "temperature"),
                (cloud_frac, ("cloud_frac", "cc", "a"), "cloud_frac"),
                (q_ice, ("q_ice", "qi", "ciwc"), "q_ice"),
                (q_snow, ("q_snow", "qs", "cswc"), "q_snow"),
                (sin_lat, ("sin_lat", "pgemu", "gemu"), "sin_lat"),
            )
        )
        return self._call_physics(
            "diagnose_ice_effective_radius",
            p_da,
            t_da,
            cc_da,
            qi_da,
            qs_da,
            slat_da,
            pert=self._resolve_opt_ds(pert, "pert"),
            scheme=scheme,
            lat_varying_min_ice=lat_varying_min_ice,
            pertpar=pertpar,
            ice_constants=ice_constants,
            constants=constants,
            vertical_dim=vertical_dim,
            axis=axis,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )

    def diagnose_cdnc_activation(
        self,
        *,
        pt: Any = None,
        pap: Any = None,
        pl: Any = None,
        pi: Any = None,
        pa: Any = None,
        species: Mapping[str, Any] | Sequence[Any] | None = None,
        aero_ss: Any = None,
        aero_om: Any = None,
        aero_bc: Any = None,
        aero_su: Any = None,
        aero_du: Any = None,
        warm_phase: bool = True,
        ice_phase: bool = True,
        cdnc_constants: CdncActivationConstantsLike = None,
        constants: ThermodynamicConstantsLike = None,
        vertical_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        budget: ResourceBudget | None = None,
        policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    ) -> dict[str, Any]:
        """Diagnose prognostic CDNC/IN activation from variables in this ``Dataset``."""
        t_da, p_da, pl_da, pi_da, pa_da = self._resolve_ds(
            (
                (pt, ("pt", "t", "temperature", "temp"), "pt"),
                (pap, ("pap", "p", "pressure", "pres"), "pap"),
                (pl, ("pl", "ql", "q_liq", "clwc"), "pl"),
                (pi, ("pi", "qi", "q_ice", "ciwc"), "pi"),
                (pa, ("pa", "cc", "cloud_frac", "a"), "pa"),
            )
        )
        if species is None:
            ss_da, om_da, bc_da, su_da, du_da = self._resolve_ds(
                (
                    (aero_ss, ("aero_ss", "ss", "ss1"), "aero_ss"),
                    (aero_om, ("aero_om", "om", "om_phil"), "aero_om"),
                    (aero_bc, ("aero_bc", "bc", "bc_phil"), "aero_bc"),
                    (aero_su, ("aero_su", "su"), "aero_su"),
                    (aero_du, ("aero_du", "du", "dd", "dd1"), "aero_du"),
                )
            )
        else:
            ss_da, om_da, bc_da, su_da, du_da = (
                aero_ss,
                aero_om,
                aero_bc,
                aero_su,
                aero_du,
            )
        return self._call_physics(
            "diagnose_cdnc_activation",
            t_da,
            p_da,
            pl_da,
            pi_da,
            pa_da,
            species=species,
            aero_ss=ss_da,
            aero_om=om_da,
            aero_bc=bc_da,
            aero_su=su_da,
            aero_du=du_da,
            warm_phase=warm_phase,
            ice_phase=ice_phase,
            cdnc_constants=cdnc_constants,
            constants=constants,
            vertical_dim=vertical_dim,
            axis=axis,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )

    def diagnose_cdnc_activation_climatology(
        self,
        *,
        paph: Any = None,
        pap: Any = None,
        pt: Any = None,
        pq: Any = None,
        pl: Any = None,
        pi: Any = None,
        pa: Any = None,
        qaer: Mapping[str, Any] | Sequence[Any] | None = None,
        qaer_su: Any = None,
        qaer_ss: Any = None,
        qaer_dd: Any = None,
        qaer_bc: Any = None,
        pqsat: Any = None,
        warm_phase: bool = True,
        ice_phase: bool = True,
        cdnc_constants: CdncActivationConstantsLike = None,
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
        """Diagnose climatological-AOD CDNC/IN activation from variables in this ``Dataset``."""
        ph_da, p_da, t_da, q_da, pl_da, pi_da, pa_da = self._resolve_ds(
            (
                (paph, ("paph", "p_half", "ph"), "paph"),
                (pap, ("pap", "p", "pressure", "pres"), "pap"),
                (pt, ("pt", "t", "temperature", "temp"), "pt"),
                (pq, ("pq", "q", "specific_humidity", "hus"), "pq"),
                (pl, ("pl", "ql", "q_liq", "clwc"), "pl"),
                (pi, ("pi", "qi", "q_ice", "ciwc"), "pi"),
                (pa, ("pa", "cc", "cloud_frac", "a"), "pa"),
            )
        )
        if qaer is None:
            qsu_da, qss_da, qdd_da, qbc_da = self._resolve_ds(
                (
                    (qaer_su, ("qaer_su", "su_om"), "qaer_su"),
                    (qaer_ss, ("qaer_ss",), "qaer_ss"),
                    (qaer_dd, ("qaer_dd",), "qaer_dd"),
                    (qaer_bc, ("qaer_bc",), "qaer_bc"),
                )
            )
        else:
            qsu_da, qss_da, qdd_da, qbc_da = qaer_su, qaer_ss, qaer_dd, qaer_bc
        return self._call_physics(
            "diagnose_cdnc_activation_climatology",
            ph_da,
            p_da,
            t_da,
            q_da,
            pl_da,
            pi_da,
            pa_da,
            qaer=qaer,
            qaer_su=qsu_da,
            qaer_ss=qss_da,
            qaer_dd=qdd_da,
            qaer_bc=qbc_da,
            pqsat=self._resolve_opt_ds(pqsat, "pqsat"),
            warm_phase=warm_phase,
            ice_phase=ice_phase,
            cdnc_constants=cdnc_constants,
            constants=constants,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=budget,
            policy=policy,
        )
