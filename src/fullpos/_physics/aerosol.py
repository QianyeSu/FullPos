"""Pure-Rust OpenIFS CY49R1 aerosol emissions, 550 nm optics (``AER_RAD``), and 532 nm lidar (``AER_LIDSIM``)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Union

import numpy as np

from .._resource_budget import PlannerPolicy, ResourceBudget
from .._units import is_pint_dataarray, is_pint_quantity
from .._vertical._stream_dispatch import resolve_leading_slab_chunks
from .._vertical.constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
    format_history_with_constants,
)
from .._xarray_compat import import_xarray, is_dataarray, is_dataset
from ..metadata import append_history
from ..native import load_native_fn
from ._column_batch import run_multi_field_column_op
from ._dispatch import _apply_dict_field_attrs, run_pointwise_slabbed
from .clouds_fog import _normalize_enum
from .moist_thermo import (
    MoistThermoConstantsLike,
    _append_domain_history,
    _coerce_domain_constants,
    _prepare_pointwise_inputs,
    coerce_moist_constants,
)

if TYPE_CHECKING:
    from .._fullpos_rs import (
        AerosolConstants as AerosolConstants,
        CamsHygroscopicExtinction as CamsHygroscopicExtinction,
    )

AerosolConstantsLike = Union[
    "AerosolConstants", Mapping[str, float | int | Sequence[float]], None
]
AerosolModelLike = Union["CamsHygroscopicExtinction", str, Mapping[str, Any], None]

NUM_RH_BINS: int = 12
NUM_AERO_SPECIES: int = 11
AERO_SPECIES_NAMES: tuple[str, ...] = (
    "ss1",
    "ss2",
    "ss3",
    "dd1",
    "dd2",
    "dd3",
    "om_phil",
    "om_phob",
    "bc_phil",
    "bc_phob",
    "su",
)
RRHTAB: tuple[float, ...] = (
    0.0,
    10.0,
    20.0,
    30.0,
    40.0,
    50.0,
    60.0,
    70.0,
    80.0,
    85.0,
    90.0,
    95.0,
)
RSSGROWTH_RHTAB: tuple[float, ...] = (
    1.0,
    1.0,
    1.0,
    1.0,
    1.442,
    1.555,
    1.666,
    1.799,
    1.988,
    2.131,
    2.361,
    2.876,
)
RSSDENS_RHTAB: tuple[float, ...] = (
    2160.0,
    2160.0,
    2160.0,
    2160.0,
    1451.6,
    1367.9,
    1302.9,
    1243.2,
    1182.7,
    1149.5,
    1111.6,
    1063.1,
)
SEA_SALT_SCHEMES: tuple[str, ...] = (
    "gong",
    "grythe2014",
    "albert2016",
    "tactic",
    "tactic_nosst",
)
DUST_EMISSION_SCHEMES: tuple[str, ...] = ("cy49r1", "tactic")

__all__ = [
    "AERO_SPECIES_NAMES",
    "DUST_EMISSION_SCHEMES",
    "NUM_AERO_SPECIES",
    "NUM_RH_BINS",
    "RRHTAB",
    "RSSDENS_RHTAB",
    "RSSGROWTH_RHTAB",
    "SEA_SALT_SCHEMES",
    "AerosolConstants",
    "AerosolConstantsLike",
    "AerosolModelLike",
    "CamsHygroscopicExtinction",
    "coerce_aerosol_constants",
    "diagnose_aerosol_lidar_532nm",
    "diagnose_aerosol_optics_550nm",
    "diagnose_dust_emission_potential",
    "diagnose_sea_salt_emission",
]

_SEA_SALT_ALIASES: dict[str, str] = {
    "0": "gong",
    "gong": "gong",
    "monahan": "gong",
    "1": "grythe2014",
    "grythe2014": "grythe2014",
    "grythe": "grythe2014",
    "2": "albert2016",
    "albert2016": "albert2016",
    "albert": "albert2016",
    "3": "tactic",
    "tactic": "tactic",
    "tactic_sst": "tactic",
    "4": "tactic_nosst",
    "tactic_nosst": "tactic_nosst",
    "tactic_no_sst": "tactic_nosst",
}

_DUST_EMISSION_ALIASES: dict[str, str] = {
    "0": "cy49r1",
    "cy49r1": "cy49r1",
    "ifs": "cy49r1",
    "default": "cy49r1",
    "aer_dustemis": "cy49r1",
    "1": "tactic",
    "tactic": "tactic",
    "tactic_cmip6": "tactic",
    "nddust2": "tactic",
}

_AERO_FIELD_ATTRS: dict[str, dict[str, str]] = {
    "sea_salt_emission": {
        "units": "kg m-2 s-1",
        "long_name": "Sea-salt surface emission flux",
    },
    "dust_emission_potential": {
        "units": "kg m-2 s-1",
        "long_name": "Desert dust surface emission potential",
    },
    "extinction_m1": {
        "units": "m-1",
        "long_name": "550 nm aerosol extinction coefficient",
    },
    "aod_550": {"units": "1", "long_name": "Layer 550 nm aerosol optical depth"},
    "ssa_550": {
        "units": "1",
        "long_name": "Layer 550 nm aerosol single-scattering albedo",
    },
    "asymmetry_550": {
        "units": "1",
        "long_name": "Layer 550 nm aerosol asymmetry factor",
    },
    "total_aod_550": {
        "units": "1",
        "long_name": "Column-integrated 550 nm aerosol optical depth",
    },
    "backscatter_mol": {
        "units": "m-1 sr-1",
        "long_name": "532 nm molecular Rayleigh backscatter coefficient",
    },
    "backscatter_aer": {
        "units": "m-1 sr-1",
        "long_name": "532 nm unattenuated aerosol backscatter coefficient",
    },
    "attenuated_surface": {
        "units": "m-1 sr-1",
        "long_name": "532 nm surface lidar two-way attenuated backscatter",
    },
    "attenuated_satellite": {
        "units": "m-1 sr-1",
        "long_name": "532 nm satellite lidar two-way attenuated backscatter",
    },
}


def __getattr__(name: str) -> Any:
    if name in ("AerosolConstants", "CamsHygroscopicExtinction"):
        val = load_native_fn(name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def coerce_aerosol_constants(
    aerosol_constants: AerosolConstantsLike,
) -> AerosolConstants | None:
    """Normalize ``aerosol_constants`` to a validated native bundle or ``None`` for defaults."""
    return _coerce_domain_constants(
        aerosol_constants, "AerosolConstants", "aerosol_constants"
    )


def _format_aero_history(
    base_op: str,
    aero_consts: Any = None,
    moist_consts: Any = None,
) -> str:
    hist = _append_domain_history(base_op, "aerosol_constants", aero_consts)
    return _append_domain_history(hist, "moist_constants", moist_consts)


def _apply_aero_dict_attrs(
    result: dict[str, Any], *, keep_attrs: bool = True
) -> dict[str, Any]:
    return _apply_dict_field_attrs(result, _AERO_FIELD_ATTRS, keep_attrs=keep_attrs)


def _run_3bin_surface_emission(
    primary: Any,
    extras: Sequence[Any],
    *,
    kernel: Callable[..., np.ndarray],
    bin_names: tuple[str, str, str],
    out_name: str,
    operator: str,
    history_op: str,
    resolved_constants: Any,
    chunks: Any,
    num_threads: int | None,
    keep_attrs: bool,
    budget: ResourceBudget | None,
    policy: PlannerPolicy | None = None,
    input_units: Sequence[str | None] | None = None,
    input_names: Sequence[str] | None = None,
) -> Any:
    prim, prepared = _prepare_pointwise_inputs(primary, extras)

    def _split_kernel(*args: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        arr = kernel(*args)
        return arr[0], arr[1], arr[2]

    out_unit = _AERO_FIELD_ATTRS[out_name]["units"]
    b0, b1, b2 = run_pointwise_slabbed(
        prim,
        extra_inputs=prepared,
        kernel=_split_kernel,
        operator=operator,
        history_op=history_op,
        constants=resolved_constants,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        policy=policy,
        output_names=bin_names,
        n_outputs=3,
        input_units=input_units,
        input_names=input_names,
        output_units=(out_unit, out_unit, out_unit),
    )
    if is_dataarray(b0):
        xr_mod = import_xarray()
        out = xr_mod.concat([b0, b1, b2], dim="bin").assign_coords(bin=list(bin_names))
        out = out.rename(out_name)
        if keep_attrs:
            attrs = dict(_AERO_FIELD_ATTRS[out_name])
            if is_pint_dataarray(out):
                attrs.pop("units", None)
            out.attrs = append_history(
                attrs, format_history_with_constants(history_op, resolved_constants)
            )
        else:
            out.attrs = {}
        return out
    if is_pint_quantity(b0):
        return b0._REGISTRY.Quantity(
            np.stack((b0.magnitude, b1.magnitude, b2.magnitude), axis=0), b0.units
        )
    return np.stack((b0, b1, b2), axis=0)


def diagnose_sea_salt_emission(
    wind10: Any,
    lsm: Any,
    lake_cover: Any,
    sea_ice: Any,
    sst: Any,
    rh: Any,
    *,
    scheme: str | int = "gong",
    constants: ThermodynamicConstantsLike = None,
    aerosol_constants: AerosolConstantsLike = None,
    chunks: Any = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | None = None,
) -> Any:
    """Diagnose 3-bin OpenIFS sea-salt surface emission fluxes ``[kg m-2 s-1]`` with shape ``(3, *shape)``."""
    eff_scheme = _normalize_enum(
        scheme,
        "scheme",
        _SEA_SALT_ALIASES,
        "'gong', 'grythe2014', 'albert2016', 'tactic', or 'tactic_nosst'",
    )
    resolved_constants = coerce_constants(constants)
    resolved_aero = coerce_aerosol_constants(aerosol_constants)
    native_fn = load_native_fn("physics_diagnose_sea_salt_emission")

    return _run_3bin_surface_emission(
        wind10,
        (lsm, lake_cover, sea_ice, sst, rh),
        kernel=lambda *args: native_fn(
            *args,
            scheme=eff_scheme,
            constants=resolved_constants,
            aerosol_constants=resolved_aero,
        ),
        bin_names=("ss1", "ss2", "ss3"),
        out_name="sea_salt_emission",
        operator="diagnose_sea_salt_emission",
        history_op=_format_aero_history(
            f"fullpos diagnose_sea_salt_emission(scheme={eff_scheme})", resolved_aero
        ),
        resolved_constants=resolved_constants,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        policy=policy,
        input_units=(
            "wind_speed",
            "dimensionless",
            "dimensionless",
            "dimensionless",
            "temperature",
            None,
        ),
        input_names=("wind10", "lsm", "lake_cover", "sea_ice", "sst", "rh"),
    )


def diagnose_dust_emission_potential(
    u_star: Any,
    wind_gust: Any,
    bare_soil_frac: Any,
    clay_frac: Any,
    soil_moisture: Any,
    snow_depth: Any,
    z0m: Any,
    rho_air: Any,
    *,
    sand_frac: Any = None,
    lsm: Any = None,
    scheme: str | int = "cy49r1",
    constants: ThermodynamicConstantsLike = None,
    aerosol_constants: AerosolConstantsLike = None,
    chunks: Any = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | None = None,
) -> Any:
    """Diagnose 3-bin OpenIFS desert dust surface emission ``[kg m-2 s-1]`` with shape ``(3, *shape)``."""
    eff_scheme = _normalize_enum(
        scheme, "scheme", _DUST_EMISSION_ALIASES, "'cy49r1' or 'tactic'"
    )
    resolved_constants = coerce_constants(constants)
    resolved_aero = coerce_aerosol_constants(aerosol_constants)
    native_fn = load_native_fn("physics_diagnose_dust_emission_potential")

    return _run_3bin_surface_emission(
        u_star,
        (
            wind_gust,
            bare_soil_frac,
            clay_frac,
            soil_moisture,
            snow_depth,
            z0m,
            rho_air,
            sand_frac,
            lsm,
        ),
        kernel=lambda u_st, wg, bare, clay, sw, sn, z0, rho, sand, lm: native_fn(
            u_st,
            wg,
            bare,
            clay,
            sw,
            sn,
            z0,
            rho,
            sand_frac=sand,
            lsm=lm,
            scheme=eff_scheme,
            constants=resolved_constants,
            aerosol_constants=resolved_aero,
        ),
        bin_names=("dd1", "dd2", "dd3"),
        out_name="dust_emission_potential",
        operator="diagnose_dust_emission_potential",
        history_op=_format_aero_history(
            f"fullpos diagnose_dust_emission_potential(scheme={eff_scheme})",
            resolved_aero,
        ),
        resolved_constants=resolved_constants,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        policy=policy,
        input_units=(
            "wind_speed",
            "wind_speed",
            "dimensionless",
            "dimensionless",
            None,
            "height",
            "height",
            "density",
            "dimensionless",
            "dimensionless",
        ),
        input_names=(
            "u_star",
            "wind_gust",
            "bare_soil_frac",
            "clay_frac",
            "soil_moisture",
            "snow_depth",
            "z0m",
            "rho_air",
            "sand_frac",
            "lsm",
        ),
    )


def _resolve_species_list(
    species: Mapping[str, Any] | Sequence[Any] | None,
    kw_species: dict[str, Any],
) -> list[tuple[str, Any]]:
    has_kw = any(v is not None for v in kw_species.values())
    if species is not None and has_kw:
        raise ValueError(
            "pass either 'species' or individual species keyword arguments, not both"
        )

    if species is not None:
        if is_dataset(species):
            missing = [k for k in AERO_SPECIES_NAMES if k not in species.data_vars]
            if missing:
                raise KeyError(
                    f"Dataset species is missing aerosol variables: {missing}"
                )
            return [(k, species[k]) for k in AERO_SPECIES_NAMES]
        if isinstance(species, Mapping):
            missing = [k for k in AERO_SPECIES_NAMES if k not in species]
            if missing:
                raise KeyError(f"species mapping is missing keys: {missing}")
            return [(k, species[k]) for k in AERO_SPECIES_NAMES]
        if isinstance(species, Sequence) and not isinstance(species, (str, bytes)):
            if len(species) != NUM_AERO_SPECIES:
                raise ValueError(
                    f"species sequence must have {NUM_AERO_SPECIES} items, got {len(species)}"
                )
            return list(zip(AERO_SPECIES_NAMES, species, strict=False))
        raise TypeError(
            "species must be a Mapping, xarray.Dataset, or 11-element Sequence of arrays"
        )

    missing_kw = [k for k in AERO_SPECIES_NAMES if kw_species.get(k) is None]
    if missing_kw:
        raise ValueError(f"missing required aerosol species arguments: {missing_kw}")
    return [(k, kw_species[k]) for k in AERO_SPECIES_NAMES]


def _run_aerosol_column_op(
    primary: Any,
    *,
    extra_3d: Sequence[tuple[str, Any]],
    kernel: Callable[[list[np.ndarray]], dict[str, np.ndarray]],
    output_specs: Sequence[tuple[str, bool]],
    vertical_dim: str | None,
    axis: int,
    chunks: Any,
    n_fields: int,
    operator: str,
    history_op: str,
    resolved_constants: Any,
    num_threads: int | None,
    keep_attrs: bool,
    budget: ResourceBudget | None,
    policy: PlannerPolicy | None = None,
    input_units: Mapping[str, str | None] | None = None,
) -> dict[str, Any]:
    full_items: list[tuple[str, Any, str]] = [
        ("primary", primary, "float"),
        *((name, item, "float") for name, item in extra_3d),
    ]
    out_specs = [
        (key, "full" if is_3d else "sfc", "float") for key, is_3d in output_specs
    ]
    res = run_multi_field_column_op(
        primary,
        full_items=full_items,
        half_items=(),
        sfc_items=(),
        kernel=lambda full, _half, _sfc: kernel(
            [full[name] for name, _, _ in full_items]
        ),
        output_specs=out_specs,
        field_attrs=_AERO_FIELD_ATTRS,
        vertical_dim=vertical_dim,
        half_level_dim=None,
        axis=axis,
        chunks=chunks,
        n_fields=n_fields,
        operator=operator,
        history_op=history_op,
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        policy=policy,
        min_nlev=1,
        resolve_chunks_fn=resolve_leading_slab_chunks,
        input_units=input_units,
    )
    return (
        _apply_aero_dict_attrs(res, keep_attrs=keep_attrs)
        if is_dataarray(primary)
        else res
    )


def diagnose_aerosol_optics_550nm(
    p: Any,
    dp: Any,
    t: Any,
    q: Any,
    species: Mapping[str, Any] | Sequence[Any] | None = None,
    *,
    ss1: Any = None,
    ss2: Any = None,
    ss3: Any = None,
    dd1: Any = None,
    dd2: Any = None,
    dd3: Any = None,
    om_phil: Any = None,
    om_phob: Any = None,
    bc_phil: Any = None,
    bc_phob: Any = None,
    su: Any = None,
    ss_rh80_flag: bool = True,
    vertical_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    constants: ThermodynamicConstantsLike = None,
    moist_constants: MoistThermoConstantsLike = None,
    aerosol_constants: AerosolConstantsLike = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | None = None,
) -> dict[str, Any]:
    """Diagnose CY49R1 ``AER_RAD`` 550 nm hygroscopic aerosol optical properties."""
    sp_pairs = _resolve_species_list(
        species,
        {
            "ss1": ss1,
            "ss2": ss2,
            "ss3": ss3,
            "dd1": dd1,
            "dd2": dd2,
            "dd3": dd3,
            "om_phil": om_phil,
            "om_phob": om_phob,
            "bc_phil": bc_phil,
            "bc_phob": bc_phob,
            "su": su,
        },
    )
    eff_flag = bool(ss_rh80_flag)
    resolved_constants = coerce_constants(constants)
    resolved_moist = coerce_moist_constants(moist_constants)
    resolved_aero = coerce_aerosol_constants(aerosol_constants)
    native_fn = load_native_fn("physics_diagnose_aerosol_optics_550nm")

    return _run_aerosol_column_op(
        p,
        extra_3d=[("dp", dp), ("t", t), ("q", q), *sp_pairs],
        kernel=lambda req: native_fn(
            *req,
            ss_rh80_flag=eff_flag,
            constants=resolved_constants,
            moist_constants=resolved_moist,
            aerosol_constants=resolved_aero,
        ),
        output_specs=(
            ("extinction_m1", True),
            ("aod_550", True),
            ("ssa_550", True),
            ("asymmetry_550", True),
            ("total_aod_550", False),
        ),
        vertical_dim=vertical_dim,
        axis=axis,
        chunks=chunks,
        n_fields=15,
        operator="diagnose_aerosol_optics_550nm",
        history_op=_format_aero_history(
            f"fullpos diagnose_aerosol_optics_550nm(ss_rh80_flag={eff_flag})",
            resolved_aero,
            resolved_moist,
        ),
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        policy=policy,
        input_units={
            "primary": "pressure",
            "dp": "pressure",
            "t": "temperature",
            "q": "specific_humidity",
            **{k: "mixing_ratio" for k in AERO_SPECIES_NAMES},
        },
    )


def diagnose_aerosol_lidar_532nm(
    p: Any,
    dp: Any,
    dz: Any,
    t: Any,
    rh: Any,
    species: Mapping[str, Any] | Sequence[Any] | None = None,
    *,
    ss1: Any = None,
    ss2: Any = None,
    ss3: Any = None,
    dd1: Any = None,
    dd2: Any = None,
    dd3: Any = None,
    om_phil: Any = None,
    om_phob: Any = None,
    bc_phil: Any = None,
    bc_phob: Any = None,
    su: Any = None,
    ss_rh80_flag: bool = True,
    vertical_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    constants: ThermodynamicConstantsLike = None,
    aerosol_constants: AerosolConstantsLike = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | None = None,
) -> dict[str, Any]:
    """Diagnose CY49R1 ``AER_LIDSIM`` 532 nm molecular/aerosol lidar backscatter and attenuated signals."""
    sp_pairs = _resolve_species_list(
        species,
        {
            "ss1": ss1,
            "ss2": ss2,
            "ss3": ss3,
            "dd1": dd1,
            "dd2": dd2,
            "dd3": dd3,
            "om_phil": om_phil,
            "om_phob": om_phob,
            "bc_phil": bc_phil,
            "bc_phob": bc_phob,
            "su": su,
        },
    )
    eff_flag = bool(ss_rh80_flag)
    resolved_constants = coerce_constants(constants)
    resolved_aero = coerce_aerosol_constants(aerosol_constants)
    native_fn = load_native_fn("physics_diagnose_aerosol_lidar_532nm")

    return _run_aerosol_column_op(
        p,
        extra_3d=[("dp", dp), ("dz", dz), ("t", t), *sp_pairs, ("rh", rh)],
        kernel=lambda req: native_fn(
            *req,
            ss_rh80_flag=eff_flag,
            constants=resolved_constants,
            aerosol_constants=resolved_aero,
        ),
        output_specs=(
            ("backscatter_mol", True),
            ("backscatter_aer", True),
            ("attenuated_surface", True),
            ("attenuated_satellite", True),
        ),
        vertical_dim=vertical_dim,
        axis=axis,
        chunks=chunks,
        n_fields=16,
        operator="diagnose_aerosol_lidar_532nm",
        history_op=_format_aero_history(
            f"fullpos diagnose_aerosol_lidar_532nm(ss_rh80_flag={eff_flag})",
            resolved_aero,
        ),
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        policy=policy,
        input_units={
            "primary": "pressure",
            "dp": "pressure",
            "dz": "height",
            "t": "temperature",
            **{k: "mixing_ratio" for k in AERO_SPECIES_NAMES},
        },
    )


class _AerosolDataArrayMixin:
    """Aerosol emissions, 550 nm optics, and 532 nm lidar ``.fp`` methods for ``xarray.DataArray``."""

    __slots__ = ()
    _obj: Any
    _call_physics: Callable[..., Any]

    def diagnose_sea_salt_emission(
        self,
        lsm: Any,
        lake_cover: Any,
        sea_ice: Any,
        sst: Any,
        rh: Any,
        *,
        scheme: str | int = "gong",
        constants: ThermodynamicConstantsLike = None,
        aerosol_constants: AerosolConstantsLike = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        policy: PlannerPolicy | None = None,
    ) -> Any:
        """Diagnose 3-bin OpenIFS sea-salt emissions via :func:`fullpos.physics.diagnose_sea_salt_emission`."""
        return self._call_physics(
            "diagnose_sea_salt_emission",
            self._obj,
            lsm,
            lake_cover,
            sea_ice,
            sst,
            rh,
            scheme=scheme,
            constants=constants,
            aerosol_constants=aerosol_constants,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            policy=policy,
        )

    def diagnose_dust_emission_potential(
        self,
        wind_gust: Any,
        bare_soil_frac: Any,
        clay_frac: Any,
        soil_moisture: Any,
        snow_depth: Any,
        z0m: Any,
        rho_air: Any,
        *,
        sand_frac: Any = None,
        lsm: Any = None,
        scheme: str | int = "cy49r1",
        constants: ThermodynamicConstantsLike = None,
        aerosol_constants: AerosolConstantsLike = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        policy: PlannerPolicy | None = None,
    ) -> Any:
        """Diagnose 3-bin OpenIFS dust emission via :func:`fullpos.physics.diagnose_dust_emission_potential`."""
        return self._call_physics(
            "diagnose_dust_emission_potential",
            self._obj,
            wind_gust,
            bare_soil_frac,
            clay_frac,
            soil_moisture,
            snow_depth,
            z0m,
            rho_air,
            sand_frac=sand_frac,
            lsm=lsm,
            scheme=scheme,
            constants=constants,
            aerosol_constants=aerosol_constants,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            policy=policy,
        )

    def diagnose_aerosol_optics_550nm(
        self,
        dp: Any,
        t: Any,
        q: Any,
        species: Mapping[str, Any] | Sequence[Any] | None = None,
        *,
        ss1: Any = None,
        ss2: Any = None,
        ss3: Any = None,
        dd1: Any = None,
        dd2: Any = None,
        dd3: Any = None,
        om_phil: Any = None,
        om_phob: Any = None,
        bc_phil: Any = None,
        bc_phob: Any = None,
        su: Any = None,
        ss_rh80_flag: bool = True,
        vertical_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        constants: ThermodynamicConstantsLike = None,
        moist_constants: MoistThermoConstantsLike = None,
        aerosol_constants: AerosolConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        policy: PlannerPolicy | None = None,
    ) -> dict[str, Any]:
        """Diagnose 550 nm aerosol optics via :func:`fullpos.physics.diagnose_aerosol_optics_550nm`."""
        return self._call_physics(
            "diagnose_aerosol_optics_550nm",
            self._obj,
            dp,
            t,
            q,
            species=species,
            ss1=ss1,
            ss2=ss2,
            ss3=ss3,
            dd1=dd1,
            dd2=dd2,
            dd3=dd3,
            om_phil=om_phil,
            om_phob=om_phob,
            bc_phil=bc_phil,
            bc_phob=bc_phob,
            su=su,
            ss_rh80_flag=ss_rh80_flag,
            vertical_dim=vertical_dim,
            axis=axis,
            chunks=chunks,
            constants=constants,
            moist_constants=moist_constants,
            aerosol_constants=aerosol_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            policy=policy,
        )

    def diagnose_aerosol_lidar_532nm(
        self,
        dp: Any,
        dz: Any,
        t: Any,
        rh: Any,
        species: Mapping[str, Any] | Sequence[Any] | None = None,
        *,
        ss1: Any = None,
        ss2: Any = None,
        ss3: Any = None,
        dd1: Any = None,
        dd2: Any = None,
        dd3: Any = None,
        om_phil: Any = None,
        om_phob: Any = None,
        bc_phil: Any = None,
        bc_phob: Any = None,
        su: Any = None,
        ss_rh80_flag: bool = True,
        vertical_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        constants: ThermodynamicConstantsLike = None,
        aerosol_constants: AerosolConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        policy: PlannerPolicy | None = None,
    ) -> dict[str, Any]:
        """Diagnose 532 nm lidar backscatter via :func:`fullpos.physics.diagnose_aerosol_lidar_532nm`."""
        return self._call_physics(
            "diagnose_aerosol_lidar_532nm",
            self._obj,
            dp,
            dz,
            t,
            rh,
            species=species,
            ss1=ss1,
            ss2=ss2,
            ss3=ss3,
            dd1=dd1,
            dd2=dd2,
            dd3=dd3,
            om_phil=om_phil,
            om_phob=om_phob,
            bc_phil=bc_phil,
            bc_phob=bc_phob,
            su=su,
            ss_rh80_flag=ss_rh80_flag,
            vertical_dim=vertical_dim,
            axis=axis,
            chunks=chunks,
            constants=constants,
            aerosol_constants=aerosol_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            policy=policy,
        )


class _AerosolDatasetMixin:
    """Aerosol emissions, 550 nm optics, and 532 nm lidar ``.fp`` methods for ``xarray.Dataset``."""

    __slots__ = ()
    _obj: Any
    _call_physics: Callable[..., Any]
    _resolve_ds: Callable[..., list[Any]]
    _resolve_opt_ds: Callable[..., Any]

    def _resolve_optional_ds_candidates(
        self,
        val: Any,
        candidates: tuple[str, ...],
        label: str,
    ) -> Any:
        if val is not None:
            return self._resolve_opt_ds(val, label)
        for name in candidates:
            if name in self._obj.data_vars:
                return self._obj[name]
        return None

    def _resolve_ds_species(
        self,
        species: Mapping[str, Any] | Sequence[Any] | None,
        kw_species: dict[str, Any],
    ) -> dict[str, Any]:
        if species is not None:
            resolved = _resolve_species_list(species, kw_species)
            return dict(resolved)
        specs = tuple((kw_species[k], (k,), k) for k in AERO_SPECIES_NAMES)
        vals = self._resolve_ds(specs)
        return dict(zip(AERO_SPECIES_NAMES, vals, strict=False))

    def diagnose_sea_salt_emission(
        self,
        *,
        wind10: Any = None,
        lsm: Any = None,
        lake_cover: Any = None,
        sea_ice: Any = None,
        sst: Any = None,
        rh: Any = None,
        scheme: str | int = "gong",
        constants: ThermodynamicConstantsLike = None,
        aerosol_constants: AerosolConstantsLike = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        policy: PlannerPolicy | None = None,
    ) -> Any:
        """Diagnose 3-bin OpenIFS sea-salt emissions from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (wind10, ("wind10", "si10", "u10"), "wind10"),
                (lsm, ("lsm", "land_sea_mask"), "lsm"),
                (lake_cover, ("lake_cover", "cl"), "lake_cover"),
                (sea_ice, ("sea_ice", "ci", "siconc"), "sea_ice"),
                (sst, ("sst", "tos"), "sst"),
                (rh, ("rh", "r", "rh2m", "relative_humidity"), "rh"),
            )
        )
        return self._call_physics(
            "diagnose_sea_salt_emission",
            *req,
            scheme=scheme,
            constants=constants,
            aerosol_constants=aerosol_constants,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            policy=policy,
        )

    def diagnose_dust_emission_potential(
        self,
        *,
        u_star: Any = None,
        wind_gust: Any = None,
        bare_soil_frac: Any = None,
        clay_frac: Any = None,
        soil_moisture: Any = None,
        snow_depth: Any = None,
        z0m: Any = None,
        rho_air: Any = None,
        sand_frac: Any = None,
        lsm: Any = None,
        scheme: str | int = "cy49r1",
        constants: ThermodynamicConstantsLike = None,
        aerosol_constants: AerosolConstantsLike = None,
        chunks: Any = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        policy: PlannerPolicy | None = None,
    ) -> Any:
        """Diagnose 3-bin OpenIFS dust emission from variables in this ``Dataset``."""
        eff_scheme = _normalize_enum(
            scheme, "scheme", _DUST_EMISSION_ALIASES, "'cy49r1' or 'tactic'"
        )
        req = self._resolve_ds(
            (
                (u_star, ("u_star", "ustar"), "u_star"),
                (wind_gust, ("wind_gust", "fg10", "wind10"), "wind_gust"),
                (bare_soil_frac, ("bare_soil_frac", "bare"), "bare_soil_frac"),
                (clay_frac, ("clay_frac", "clay"), "clay_frac"),
                (soil_moisture, ("soil_moisture", "swvl1"), "soil_moisture"),
                (snow_depth, ("snow_depth", "sd"), "snow_depth"),
                (z0m, ("z0m", "fsr"), "z0m"),
                (rho_air, ("rho_air", "rho"), "rho_air"),
            )
        )
        resolved_sand = (
            self._resolve_optional_ds_candidates(
                sand_frac, ("sand_frac", "sand", "paerdep"), "sand_frac"
            )
            if eff_scheme == "tactic" or sand_frac is not None
            else None
        )
        resolved_lsm = (
            self._resolve_optional_ds_candidates(lsm, ("lsm", "land_sea_mask"), "lsm")
            if eff_scheme == "tactic" or lsm is not None
            else None
        )
        return self._call_physics(
            "diagnose_dust_emission_potential",
            *req,
            sand_frac=resolved_sand,
            lsm=resolved_lsm,
            scheme=eff_scheme,
            constants=constants,
            aerosol_constants=aerosol_constants,
            chunks=chunks,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            policy=policy,
        )

    def diagnose_aerosol_optics_550nm(
        self,
        *,
        p: Any = None,
        dp: Any = None,
        t: Any = None,
        q: Any = None,
        species: Mapping[str, Any] | Sequence[Any] | None = None,
        ss1: Any = None,
        ss2: Any = None,
        ss3: Any = None,
        dd1: Any = None,
        dd2: Any = None,
        dd3: Any = None,
        om_phil: Any = None,
        om_phob: Any = None,
        bc_phil: Any = None,
        bc_phob: Any = None,
        su: Any = None,
        ss_rh80_flag: bool = True,
        vertical_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        constants: ThermodynamicConstantsLike = None,
        moist_constants: MoistThermoConstantsLike = None,
        aerosol_constants: AerosolConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        policy: PlannerPolicy | None = None,
    ) -> dict[str, Any]:
        """Diagnose 550 nm aerosol optics from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (p, ("p", "pressure", "pres"), "p"),
                (dp, ("dp", "dpres"), "dp"),
                (t, ("t", "temperature", "temp"), "t"),
                (q, ("q", "specific_humidity", "hus"), "q"),
            )
        )
        sp_map = self._resolve_ds_species(
            species,
            {
                "ss1": ss1,
                "ss2": ss2,
                "ss3": ss3,
                "dd1": dd1,
                "dd2": dd2,
                "dd3": dd3,
                "om_phil": om_phil,
                "om_phob": om_phob,
                "bc_phil": bc_phil,
                "bc_phob": bc_phob,
                "su": su,
            },
        )
        return self._call_physics(
            "diagnose_aerosol_optics_550nm",
            *req,
            species=sp_map,
            ss_rh80_flag=ss_rh80_flag,
            vertical_dim=vertical_dim,
            axis=axis,
            chunks=chunks,
            constants=constants,
            moist_constants=moist_constants,
            aerosol_constants=aerosol_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            policy=policy,
        )

    def diagnose_aerosol_lidar_532nm(
        self,
        *,
        p: Any = None,
        dp: Any = None,
        dz: Any = None,
        t: Any = None,
        rh: Any = None,
        species: Mapping[str, Any] | Sequence[Any] | None = None,
        ss1: Any = None,
        ss2: Any = None,
        ss3: Any = None,
        dd1: Any = None,
        dd2: Any = None,
        dd3: Any = None,
        om_phil: Any = None,
        om_phob: Any = None,
        bc_phil: Any = None,
        bc_phob: Any = None,
        su: Any = None,
        ss_rh80_flag: bool = True,
        vertical_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        constants: ThermodynamicConstantsLike = None,
        aerosol_constants: AerosolConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
        policy: PlannerPolicy | None = None,
    ) -> dict[str, Any]:
        """Diagnose 532 nm lidar backscatter from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (p, ("p", "pressure", "pres"), "p"),
                (dp, ("dp", "dpres"), "dp"),
                (dz, ("dz",), "dz"),
                (t, ("t", "temperature", "temp"), "t"),
                (rh, ("rh", "r", "relative_humidity"), "rh"),
            )
        )
        sp_map = self._resolve_ds_species(
            species,
            {
                "ss1": ss1,
                "ss2": ss2,
                "ss3": ss3,
                "dd1": dd1,
                "dd2": dd2,
                "dd3": dd3,
                "om_phil": om_phil,
                "om_phob": om_phob,
                "bc_phil": bc_phil,
                "bc_phob": bc_phob,
                "su": su,
            },
        )
        return self._call_physics(
            "diagnose_aerosol_lidar_532nm",
            *req,
            species=sp_map,
            ss_rh80_flag=ss_rh80_flag,
            vertical_dim=vertical_dim,
            axis=axis,
            chunks=chunks,
            constants=constants,
            aerosol_constants=aerosol_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            policy=policy,
        )
