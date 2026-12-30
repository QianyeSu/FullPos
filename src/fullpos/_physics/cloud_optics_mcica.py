"""Pure-Rust OpenIFS CY50R1 Météo-France visibility/precip, ACRANEB/ACRANEB2 cloud optics, and McICA subcolumns."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, Union

import numpy as np

from .._resource_budget import (
    PlannerPolicy,
    ResourceBudget,
    resource_budget,
    scoped_threads,
)
from .._units import convert_to_si, merge_pint_context, wrap_pint_output
from .._vertical._stream_dispatch import resolve_leading_slab_chunks
from .._vertical.constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
    format_history_with_constants,
)
from .._xarray_compat import import_xarray, is_dataarray
from ..metadata import append_history
from ..native import load_native_fn
from ._column_batch import (
    _build_lazy_outputs,
    _chunk_to_2d,
    _normalize_nonneg_int,
    run_multi_field_column_op,
)
from ._dispatch import (
    _align_3d_input,
    _align_surface_input,
    _extract_eager_array,
    _extract_sfc_flat,
    _has_lazy_storage,
    _normalize_axis,
    _resolve_column_primary,
    _resolve_work_dtype,
    _run_eager_column_slabs,
    preserve_coords,
    run_pointwise_slabbed,
)
from .clouds_fog import _normalize_enum
from .moist_thermo import (
    _append_domain_history,
    _coerce_domain_constants,
    _prepare_pointwise_inputs,
    _set_da_attrs,
)
from .radiation_microphysics import _resolve_budget_and_policy

if TYPE_CHECKING:
    from .._fullpos_rs import (
        Acraneb2CloudOpticsConstants as Acraneb2CloudOpticsConstants,
        AcranebCloudOpticsConstants as AcranebCloudOpticsConstants,
        McicaConstants as McicaConstants,
        MeteoFrancePrecipConstants as MeteoFrancePrecipConstants,
        MeteoFranceVisibilityConstants as MeteoFranceVisibilityConstants,
    )

MeteoFranceVisibilityConstantsLike = Union[
    "MeteoFranceVisibilityConstants", Mapping[str, float], None
]
MeteoFrancePrecipConstantsLike = Union[
    "MeteoFrancePrecipConstants", Mapping[str, Any], None
]
AcranebCloudOpticsConstantsLike = Union[
    "AcranebCloudOpticsConstants", Mapping[str, Any], None
]
Acraneb2CloudOpticsConstantsLike = Union[
    "Acraneb2CloudOpticsConstants", Mapping[str, Any], None
]
McicaConstantsLike = Union["McicaConstants", Mapping[str, Any], None]

PRECIP_XFU_STATS: tuple[str, ...] = ("frequent", "severe")

__all__ = [
    "PRECIP_XFU_STATS",
    "Acraneb2CloudOpticsConstants",
    "Acraneb2CloudOpticsConstantsLike",
    "AcranebCloudOpticsConstants",
    "AcranebCloudOpticsConstantsLike",
    "McicaConstants",
    "McicaConstantsLike",
    "MeteoFrancePrecipConstants",
    "MeteoFrancePrecipConstantsLike",
    "MeteoFranceVisibilityConstants",
    "MeteoFranceVisibilityConstantsLike",
    "coerce_acraneb2_cloud_optics_constants",
    "coerce_acraneb_cloud_optics_constants",
    "coerce_mcica_constants",
    "coerce_meteofrance_precip_constants",
    "coerce_meteofrance_visibility_constants",
    "diagnose_ac_cloud_model",
    "diagnose_ac_cloud_model2",
    "diagnose_dprecips_xfu",
    "diagnose_hydrometeor_visibility",
    "diagnose_mcica_clouds",
    "diagnose_mcica_generator",
    "tabulate_mcica_xcw",
]

_NATIVE_CONSTANTS = frozenset(
    {
        "MeteoFranceVisibilityConstants",
        "MeteoFrancePrecipConstants",
        "AcranebCloudOpticsConstants",
        "Acraneb2CloudOpticsConstants",
        "McicaConstants",
    }
)

_PRECIP_XFU_STAT_ALIASES: dict[str, str] = {
    "0": "frequent",
    "frequent": "frequent",
    "freq": "frequent",
    "2": "severe",
    "severe": "severe",
    "sev": "severe",
}

_COMMON_OPTICS_FIELDS: tuple[str, ...] = (
    "bsfsi",
    "bsfsl",
    "bsfti",
    "bsftl",
    "eoasi",
    "eoasl",
    "eoati",
    "eoatl",
    "eodsi",
    "eodsl",
    "eodti",
    "eodtl",
    "usai",
    "usal",
    "usbi",
    "usbl",
)
_ACRANEB2_OPTICS_FIELDS: tuple[str, ...] = (
    *_COMMON_OPTICS_FIELDS[:12],
    "eos_i_dir",
    "eos_l_dir",
    *_COMMON_OPTICS_FIELDS[12:],
)

_ACRANEB_OUTPUT_SPECS: tuple[tuple[str, str, str], ...] = tuple(
    (name, "full", "float") for name in _COMMON_OPTICS_FIELDS
)
_ACRANEB2_OUTPUT_SPECS: tuple[tuple[str, str, str], ...] = tuple(
    (name, "full", "float") for name in _ACRANEB2_OPTICS_FIELDS
)

_FIELD_ATTRS: dict[str, dict[str, str]] = {
    "visibility": {
        "units": "m",
        "long_name": "Stoelinga-Warner hydrometeor visibility",
    },
    "precip_type_xfu": {
        "units": "1",
        "long_name": "DPRECIPS_XFU temporal precipitation type",
    },
    "bsfsi": {"units": "1", "long_name": "Solar backscatter fraction for cloud ice"},
    "bsfsl": {"units": "1", "long_name": "Solar backscatter fraction for cloud liquid"},
    "bsfti": {"units": "1", "long_name": "Thermal backscatter fraction for cloud ice"},
    "bsftl": {
        "units": "1",
        "long_name": "Thermal backscatter fraction for cloud liquid",
    },
    "eoasi": {
        "units": "Pa-1",
        "long_name": "Solar absorption coefficient for cloud ice",
    },
    "eoasl": {
        "units": "Pa-1",
        "long_name": "Solar absorption coefficient for cloud liquid",
    },
    "eoati": {
        "units": "Pa-1",
        "long_name": "Thermal absorption coefficient for cloud ice",
    },
    "eoatl": {
        "units": "Pa-1",
        "long_name": "Thermal absorption coefficient for cloud liquid",
    },
    "eodsi": {
        "units": "Pa-1",
        "long_name": "Solar scattering coefficient for cloud ice",
    },
    "eodsl": {
        "units": "Pa-1",
        "long_name": "Solar scattering coefficient for cloud liquid",
    },
    "eodti": {
        "units": "Pa-1",
        "long_name": "Thermal scattering coefficient for cloud ice",
    },
    "eodtl": {
        "units": "Pa-1",
        "long_name": "Thermal scattering coefficient for cloud liquid",
    },
    "eos_i_dir": {
        "units": "Pa-1",
        "long_name": "Unscaled solar extinction coefficient for cloud ice",
    },
    "eos_l_dir": {
        "units": "Pa-1",
        "long_name": "Unscaled solar extinction coefficient for cloud liquid",
    },
    "usai": {
        "units": "1",
        "long_name": "Solar upscatter numerator coefficient for cloud ice",
    },
    "usal": {
        "units": "1",
        "long_name": "Solar upscatter numerator coefficient for cloud liquid",
    },
    "usbi": {
        "units": "1",
        "long_name": "Solar upscatter denominator coefficient for cloud ice",
    },
    "usbl": {
        "units": "1",
        "long_name": "Solar upscatter denominator coefficient for cloud liquid",
    },
    "kncldy": {"units": "1", "long_name": "Number of cloudy McICA subcolumns"},
}

_MCICA_GEN_ATTRS: dict[str, dict[str, str]] = {
    "pliqwcin_s": {
        "units": "g m-3",
        "long_name": "McICA subcolumn cloud liquid water content",
    },
    "picewcin_s": {
        "units": "g m-3",
        "long_name": "McICA subcolumn cloud ice water content",
    },
    "psnowcin_s": {"units": "g m-3", "long_name": "McICA subcolumn snow water content"},
}
_MCICA_CLD_ATTRS: dict[str, dict[str, str]] = {
    "pliqwcin_s": {
        "units": "kg kg-1",
        "long_name": "McICA subcolumn cloud liquid water mixing ratio",
    },
    "picewcin_s": {
        "units": "kg kg-1",
        "long_name": "McICA subcolumn cloud ice water mixing ratio",
    },
    "psnowcin_s": {
        "units": "kg kg-1",
        "long_name": "McICA subcolumn snow mixing ratio",
    },
}


def __getattr__(name: str) -> Any:
    if name in _NATIVE_CONSTANTS:
        val = load_native_fn(name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def coerce_meteofrance_visibility_constants(
    visibility_constants: MeteoFranceVisibilityConstantsLike,
) -> MeteoFranceVisibilityConstants | None:
    """Normalize ``visibility_constants`` to a validated native bundle or ``None``."""
    return _coerce_domain_constants(
        visibility_constants,
        "MeteoFranceVisibilityConstants",
        "visibility_constants",
    )


def coerce_meteofrance_precip_constants(
    precip_constants: MeteoFrancePrecipConstantsLike,
) -> MeteoFrancePrecipConstants | None:
    """Normalize ``precip_constants`` to a validated native bundle or ``None``."""
    return _coerce_domain_constants(
        precip_constants,
        "MeteoFrancePrecipConstants",
        "precip_constants",
    )


def coerce_acraneb_cloud_optics_constants(
    optics_constants: AcranebCloudOpticsConstantsLike,
) -> AcranebCloudOpticsConstants | None:
    """Normalize ``optics_constants`` to a validated ``AcranebCloudOpticsConstants`` or ``None``."""
    return _coerce_domain_constants(
        optics_constants,
        "AcranebCloudOpticsConstants",
        "optics_constants",
    )


def coerce_acraneb2_cloud_optics_constants(
    optics_constants: Acraneb2CloudOpticsConstantsLike,
) -> Acraneb2CloudOpticsConstants | None:
    """Normalize ``optics_constants`` to a validated ``Acraneb2CloudOpticsConstants`` or ``None``."""
    return _coerce_domain_constants(
        optics_constants,
        "Acraneb2CloudOpticsConstants",
        "optics_constants",
    )


def coerce_mcica_constants(
    mcica_constants: McicaConstantsLike,
) -> McicaConstants | None:
    """Normalize ``mcica_constants`` to a validated ``McicaConstants`` or ``None``."""
    return _coerce_domain_constants(
        mcica_constants,
        "McicaConstants",
        "mcica_constants",
    )


def diagnose_hydrometeor_visibility(
    rho: Any,
    qr: Any,
    qi: Any,
    qs: Any,
    qg: Any,
    *,
    beta_cloud_km: Any = None,
    visibility_constants: MeteoFranceVisibilityConstantsLike = None,
    chunks: Any = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
) -> Any:
    """Diagnose Stoelinga-Warner (1999) hydrometeor visibility [m] via Météo-France ``TDVISI``."""
    resolved_vc = coerce_meteofrance_visibility_constants(visibility_constants)
    resolved_budget = _resolve_budget_and_policy(budget, policy, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_hydrometeor_visibility")
    prim, extras = _prepare_pointwise_inputs(rho, (qr, qi, qs, qg, beta_cloud_km))
    return run_pointwise_slabbed(
        prim,
        extra_inputs=extras,
        kernel=lambda r_a, qr_a, qi_a, qs_a, qg_a, bc_a: native_fn(
            r_a,
            qr_a,
            qi_a,
            qs_a,
            qg_a,
            beta_cloud_km=bc_a,
            visibility_constants=resolved_vc,
        ),
        operator="diagnose_hydrometeor_visibility",
        history_op=_append_domain_history(
            "fullpos diagnose_hydrometeor_visibility",
            "visibility_constants",
            resolved_vc,
        ),
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        extra_attrs=_FIELD_ATTRS["visibility"],
        output_names=("visibility",),
        input_units=(
            "density",
            "mixing_ratio",
            "mixing_ratio",
            "mixing_ratio",
            "mixing_ratio",
            None,
        ),
        input_names=("rho", "qr", "qi", "qs", "qg", "beta_cloud_km"),
        output_units=("m",),
    )


def diagnose_dprecips_xfu(
    dprecips: Any,
    *,
    stat: str | int = "frequent",
    reset: bool = True,
    precip_constants: MeteoFrancePrecipConstantsLike = None,
    dim: str | None = None,
    axis: int = 0,
    chunks: Any = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
) -> Any:
    """Aggregate Météo-France ``DPRECIPS_XFU`` temporal precipitation type over ``dim`` / ``axis``."""
    eff_stat = _normalize_enum(
        stat,
        "stat",
        _PRECIP_XFU_STAT_ALIASES,
        "'frequent' (0) or 'severe' (2)",
    )
    resolved_pc = coerce_meteofrance_precip_constants(precip_constants)
    resolved_budget = _resolve_budget_and_policy(budget, policy, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_dprecips_xfu")

    eff_dim = dim
    if eff_dim is None and is_dataarray(dprecips):
        for cand in ("time", "step", "valid_time", "ndtprec", "t"):
            if cand in dprecips.dims:
                eff_dim = cand
                break
        if eff_dim is None and dprecips.ndim > 0:
            eff_dim = str(dprecips.dims[_normalize_axis(axis, dprecips.ndim)])

    hist = _append_domain_history(
        f"fullpos diagnose_dprecips_xfu(stat={eff_stat!r}, reset={bool(reset)})",
        "precip_constants",
        resolved_pc,
    )
    result = run_multi_field_column_op(
        dprecips,
        full_items=[("dprecips", dprecips, "float")],
        half_items=(),
        sfc_items=(),
        kernel=lambda full, _half, _sfc: {
            "precip_type_xfu": native_fn(
                full["dprecips"],
                stat=eff_stat,
                reset=bool(reset),
                precip_constants=resolved_pc,
            )
        },
        output_specs=[("precip_type_xfu", "sfc", "float")],
        field_attrs=_FIELD_ATTRS,
        vertical_dim=eff_dim,
        half_level_dim=None,
        axis=axis,
        chunks=chunks,
        n_fields=2,
        operator="diagnose_dprecips_xfu",
        history_op=hist,
        resolved_constants=None,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        min_nlev=1,
    )
    return result["precip_type_xfu"]


def diagnose_ac_cloud_model(
    pdelp: Any,
    pneb: Any,
    pqi: Any,
    pql: Any,
    pr: Any,
    paprsf: Any,
    pt: Any,
    *,
    pepsneb: float = 1.0e-12,
    optics_constants: AcranebCloudOpticsConstantsLike = None,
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
    """Diagnose OpenIFS CY50R1 ACRANEB (``AC_CLOUD_MODEL``) cloud optical properties."""
    resolved_oc = coerce_acraneb_cloud_optics_constants(optics_constants)
    resolved_consts = coerce_constants(constants)
    resolved_budget = _resolve_budget_and_policy(budget, policy, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_ac_cloud_model")

    hist = _append_domain_history(
        f"fullpos diagnose_ac_cloud_model(pepsneb={float(pepsneb):.3e})",
        "optics_constants",
        resolved_oc,
    )
    return run_multi_field_column_op(
        pdelp,
        full_items=[
            ("pdelp", pdelp, "float"),
            ("pneb", pneb, "float"),
            ("pqi", pqi, "float"),
            ("pql", pql, "float"),
            ("pr", pr, "float"),
            ("paprsf", paprsf, "float"),
            ("pt", pt, "float"),
        ],
        half_items=(),
        sfc_items=(),
        kernel=lambda full, _half, _sfc: native_fn(
            full["pdelp"],
            full["pneb"],
            full["pqi"],
            full["pql"],
            full["pr"],
            full["paprsf"],
            full["pt"],
            pepsneb=float(pepsneb),
            constants=resolved_consts,
            optics_constants=resolved_oc,
        ),
        output_specs=_ACRANEB_OUTPUT_SPECS,
        field_attrs=_FIELD_ATTRS,
        vertical_dim=vertical_dim,
        half_level_dim=None,
        axis=axis,
        chunks=chunks,
        n_fields=23,
        operator="diagnose_ac_cloud_model",
        history_op=hist,
        resolved_constants=resolved_consts,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        min_nlev=1,
        input_units={
            "pdelp": "pressure",
            "pneb": "dimensionless",
            "pqi": "mixing_ratio",
            "pql": "mixing_ratio",
            "paprsf": "pressure",
            "pt": "temperature",
        },
    )


def diagnose_ac_cloud_model2(
    pdelp: Any,
    pneb: Any,
    pqi: Any,
    pql: Any,
    pr: Any,
    paprsf: Any,
    pt: Any,
    pdeosa: Any,
    *,
    daylight_mask: Any = None,
    optics_constants: Acraneb2CloudOpticsConstantsLike = None,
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
    """Diagnose OpenIFS CY50R1 ACRANEB2 (``AC_CLOUD_MODEL2``) cloud optical properties."""
    resolved_oc = coerce_acraneb2_cloud_optics_constants(optics_constants)
    resolved_consts = coerce_constants(constants)
    resolved_budget = _resolve_budget_and_policy(budget, policy, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_ac_cloud_model2")

    hist = _append_domain_history(
        "fullpos diagnose_ac_cloud_model2",
        "optics_constants",
        resolved_oc,
    )
    return run_multi_field_column_op(
        pdelp,
        full_items=[
            ("pdelp", pdelp, "float"),
            ("pneb", pneb, "float"),
            ("pqi", pqi, "float"),
            ("pql", pql, "float"),
            ("pr", pr, "float"),
            ("paprsf", paprsf, "float"),
            ("pt", pt, "float"),
        ],
        half_items=[("pdeosa", pdeosa, "float")],
        sfc_items=[("daylight_mask", daylight_mask, "bool")],
        kernel=lambda full, half, sfc: native_fn(
            full["pdelp"],
            full["pneb"],
            full["pqi"],
            full["pql"],
            full["pr"],
            full["paprsf"],
            full["pt"],
            half["pdeosa"],
            daylight_mask=sfc.get("daylight_mask"),
            constants=resolved_consts,
            optics_constants=resolved_oc,
        ),
        output_specs=_ACRANEB2_OUTPUT_SPECS,
        field_attrs=_FIELD_ATTRS,
        vertical_dim=vertical_dim,
        half_level_dim=half_level_dim,
        axis=axis,
        chunks=chunks,
        n_fields=26,
        operator="diagnose_ac_cloud_model2",
        history_op=hist,
        resolved_constants=resolved_consts,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        min_nlev=1,
        input_units={
            "pdelp": "pressure",
            "pneb": "dimensionless",
            "pqi": "mixing_ratio",
            "pql": "mixing_ratio",
            "paprsf": "pressure",
            "pt": "temperature",
        },
    )


def tabulate_mcica_xcw(
    nmci1: int = 1000,
    nmci2: int = 140,
    *,
    mcica_constants: McicaConstantsLike = None,
    num_threads: int | None = None,
) -> np.ndarray:
    """Tabulate the Raisanen-Barker McICA Gamma-PDF quantile table ``XCW(nmci1, nmci2)``."""
    resolved_mc = coerce_mcica_constants(mcica_constants)
    native_fn = load_native_fn("physics_tabulate_mcica_xcw")
    with scoped_threads(num_threads):
        return np.asarray(
            native_fn(int(nmci1), int(nmci2), mcica_constants=resolved_mc),
            dtype=np.float64,
        )


def _wrap_mcica_outputs(
    primary: Any,
    stitched: dict[str, Any],
    *,
    vdim: str,
    subcolumn_dim: str,
    n_sub: int,
    sub_attrs: Mapping[str, dict[str, str]],
    keep_attrs: bool,
    history_op: str,
    resolved_constants: Any,
) -> dict[str, Any]:
    xr_mod = import_xarray()
    wrapped: dict[str, Any] = {
        "kncldy": preserve_coords(
            primary,
            stitched["kncldy"],
            drop_dims=(vdim,),
            keep_attrs=keep_attrs,
            attrs=_FIELD_ATTRS["kncldy"] if keep_attrs else None,
            name="kncldy",
            history_entry=history_op,
            constants=resolved_constants,
        )
    }
    if keep_attrs:
        _set_da_attrs(wrapped["kncldy"], _FIELD_ATTRS["kncldy"])

    sub_dims = (subcolumn_dim, *(str(d) for d in primary.dims))
    sub_coords: dict[str, Any] = {subcolumn_dim: np.arange(n_sub, dtype=np.int64)}
    for coord_name, coord in primary.coords.items():
        sub_coords[str(coord_name)] = coord

    hist_str = format_history_with_constants(history_op, resolved_constants)
    for key in ("pliqwcin_s", "picewcin_s", "psnowcin_s"):
        da_attrs: dict[str, Any] = dict(primary.attrs) if keep_attrs else {}
        if keep_attrs:
            da_attrs.update(sub_attrs[key])
            da_attrs = append_history(da_attrs, hist_str)
        wrapped[key] = xr_mod.DataArray(
            stitched[key],
            dims=sub_dims,
            coords=sub_coords,
            attrs=da_attrs,
            name=key,
        )
    return wrapped


def _run_mcica_op(
    primary: Any,
    *,
    full_items: Sequence[tuple[str, Any]],
    pglat: Any,
    pglon: Any,
    nx_loc: int,
    ldpph: bool,
    ldmaxran: bool,
    xcw: Any,
    mcica_constants: McicaConstantsLike,
    thermo_constants: ThermodynamicConstantsLike,
    subcolumn_dim: str,
    vertical_dim: str | None,
    axis: int,
    chunks: Any,
    budget: ResourceBudget | None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None,
    max_mem: int | float | str | None,
    clamp_low_ram: bool | None,
    num_threads: int | None,
    keep_attrs: bool,
    operator: str,
    history_base: str,
    native_name: str,
    use_thermo: bool,
    sub_attrs: Mapping[str, dict[str, str]],
    input_units: Mapping[str, str | None] | None = None,
) -> dict[str, Any]:
    pint_ctx = None
    if input_units is not None:
        ctxs = []
        conv_full: list[tuple[str, Any]] = []
        prim_id = id(primary)
        for name, val in full_items:
            cval, _pc = convert_to_si(val, input_units.get(name), name=name)
            ctxs.append(_pc)
            conv_full.append((name, cval))
            if id(val) == prim_id:
                primary = cval
        full_items = conv_full
        pint_ctx = merge_pint_context(*ctxs)

    n_sub = _normalize_nonneg_int(nx_loc, "nx_loc")
    resolved_mc = coerce_mcica_constants(mcica_constants)
    resolved_tc = coerce_constants(thermo_constants) if use_thermo else None
    resolved_budget = _resolve_budget_and_policy(budget, policy, max_mem, clamp_low_ram)

    xcw_arr = (
        None
        if xcw is None
        else np.ascontiguousarray(_extract_eager_array(xcw), dtype=np.float64)
    )
    if n_sub > 0 and not ldpph and xcw_arr is None and resolved_mc is not None:
        def_mc = load_native_fn("McicaConstants")()
        if (
            resolved_mc.sigma_scale != def_mc.sigma_scale
            or resolved_mc.sigma_offset != def_mc.sigma_offset
        ):
            xcw_arr = tabulate_mcica_xcw(mcica_constants=resolved_mc)
    primary, is_da, primary_shape, vdim, v_axis, spatial_dims, spatial_shape, nlev = (
        _resolve_column_primary(
            primary,
            vertical_dim=vertical_dim,
            axis=axis,
            operator=operator,
            min_nlev=1,
        )
    )
    if is_da and subcolumn_dim in primary.dims:
        raise ValueError(
            f"{operator}: subcolumn_dim {subcolumn_dim!r} collides with input dims {primary.dims!r}"
        )

    aligned_full = [
        (name, _align_3d_input(primary, val, primary_shape, name), "float")
        for name, val in full_items
    ]
    aligned_sfc = [
        (
            "pglat",
            _align_surface_input(
                primary,
                pglat,
                is_da=is_da,
                vdim=vdim,
                spatial_dims=spatial_dims,
                spatial_shape=spatial_shape,
                name="pglat",
            ),
            "float",
        ),
        (
            "pglon",
            _align_surface_input(
                primary,
                pglon,
                is_da=is_da,
                vdim=vdim,
                spatial_dims=spatial_dims,
                spatial_shape=spatial_shape,
                name="pglon",
            ),
            "float",
        ),
    ]

    work_dtype = _resolve_work_dtype([it for _, it, _ in (*aligned_full, *aligned_sfc)])
    all_inputs = [it for _, it, _ in (*aligned_full, *aligned_sfc)]
    has_lazy = any(_has_lazy_storage(it) for it in all_inputs)
    native_fn = load_native_fn(native_name)
    hist_op = _append_domain_history(
        f"{history_base}(nx_loc={n_sub}, ldpph={bool(ldpph)}, ldmaxran={bool(ldmaxran)})",
        "mcica_constants",
        resolved_mc,
    )

    def _run_block(
        blk_full: Sequence[Any],
        _blk_half: Sequence[Any],
        blk_sfc: Sequence[Any],
        blk_v_axis: int,
        blk_spatial: tuple[int, ...],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        full_args = [
            _chunk_to_2d(np.asarray(arr), blk_v_axis, work_dtype) for arr in blk_full
        ]
        lat_1d = _extract_sfc_flat(blk_sfc[0], work_dtype, blk_spatial)
        lon_1d = _extract_sfc_flat(blk_sfc[1], work_dtype, blk_spatial)
        budget_ctx = (
            resource_budget(resolved_budget)
            if resolved_budget is not None
            else nullcontext()
        )
        with budget_ctx, scoped_threads(num_threads):
            if use_thermo:
                # diagnose_mcica_clouds order: pnua, pliq, pice, psnow, rlc_cf, rlc_cw, lat, lon, sigma, pt, pap
                raw_res = native_fn(
                    full_args[0],
                    full_args[1],
                    full_args[2],
                    full_args[3],
                    full_args[4],
                    full_args[5],
                    lat_1d,
                    lon_1d,
                    full_args[6],
                    full_args[7],
                    full_args[8],
                    nx_loc=n_sub,
                    ldpph=bool(ldpph),
                    ldmaxran=bool(ldmaxran),
                    xcw=xcw_arr,
                    mcica_constants=resolved_mc,
                    constants=resolved_tc,
                )
            else:
                # diagnose_mcica_generator order: pzf, pavg_cf, pavg_qlw, pavg_qiw, pavg_qsw, lat, lon, rlc_cf, rlc_cw, sigma
                raw_res = native_fn(
                    full_args[0],
                    full_args[1],
                    full_args[2],
                    full_args[3],
                    full_args[4],
                    lat_1d,
                    lon_1d,
                    full_args[5],
                    full_args[6],
                    full_args[7],
                    nx_loc=n_sub,
                    ldpph=bool(ldpph),
                    ldmaxran=bool(ldmaxran),
                    xcw=xcw_arr,
                    mcica_constants=resolved_mc,
                )

        kn = np.asarray(raw_res["kncldy"], dtype=np.int32).reshape(blk_spatial)

        def _restore_sub(arr_3d: Any) -> np.ndarray:
            arr = np.asarray(arr_3d).reshape((n_sub, nlev, *blk_spatial))
            return arr if blk_v_axis == 0 else np.moveaxis(arr, 1, 1 + blk_v_axis)

        return (
            kn,
            _restore_sub(raw_res["pliqwcin_s"]),
            _restore_sub(raw_res["picewcin_s"]),
            _restore_sub(raw_res["psnowcin_s"]),
        )

    mcica_out_specs = (
        ("kncldy", "sfc", "i32"),
        ("pliqwcin_s", "sub", "float"),
        ("picewcin_s", "sub", "float"),
        ("psnowcin_s", "sub", "float"),
    )
    if has_lazy:
        stitched = _build_lazy_outputs(
            primary,
            v_axis,
            nlev,
            work_dtype,
            aligned_full,
            (),
            aligned_sfc,
            mcica_out_specs,
            _run_block,
            subcolumn_count=n_sub,
        )
    else:
        stitched = _run_eager_column_slabs(
            primary,
            is_da=is_da,
            primary_shape=primary_shape,
            full_shape=primary_shape,
            vdim=vdim,
            v_axis=v_axis,
            nlev=nlev,
            spatial_dims=spatial_dims,
            spatial_shape=spatial_shape,
            chunks=chunks,
            n_fields=len(aligned_full) + 3 * max(1, n_sub),
            itemsize=work_dtype.itemsize,
            budget=resolved_budget,
            num_threads=num_threads,
            full_items=[val for _, val, _ in aligned_full],
            half_items=(),
            sfc_items=[val for _, val, _ in aligned_sfc],
            run_block=_run_block,
            output_specs=mcica_out_specs,
            subcolumn_count=n_sub,
            resolve_chunks_fn=resolve_leading_slab_chunks,
        )

    if not is_da:
        if pint_ctx is not None:
            return {
                k: wrap_pint_output(
                    v,
                    pint_ctx,
                    _FIELD_ATTRS[k]["units"]
                    if k in _FIELD_ATTRS
                    else sub_attrs[k]["units"],
                )
                for k, v in stitched.items()
            }
        return stitched
    assert vdim is not None
    wrapped = _wrap_mcica_outputs(
        primary,
        stitched,
        vdim=vdim,
        subcolumn_dim=subcolumn_dim,
        n_sub=n_sub,
        sub_attrs=sub_attrs,
        keep_attrs=keep_attrs,
        history_op=hist_op,
        resolved_constants=resolved_tc,
    )
    if pint_ctx is not None:
        return {
            k: wrap_pint_output(
                v,
                pint_ctx,
                _FIELD_ATTRS[k]["units"]
                if k in _FIELD_ATTRS
                else sub_attrs[k]["units"],
            )
            for k, v in wrapped.items()
        }
    return wrapped


def diagnose_mcica_clouds(
    pnua: Any,
    pliqwcin: Any,
    picewcin: Any,
    psnowcin: Any,
    prlc_cf: Any,
    prlc_cw: Any,
    pglat: Any,
    pglon: Any,
    psigma_qcw: Any,
    pt: Any,
    pap: Any,
    *,
    nx_loc: int = 150,
    ldpph: bool = False,
    ldmaxran: bool = True,
    xcw: Any = None,
    mcica_constants: McicaConstantsLike = None,
    constants: ThermodynamicConstantsLike = None,
    subcolumn_dim: str = "subcolumn",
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
    """Generate OpenIFS CY50R1 ``MCICA_CLD_GEN`` stochastic cloud subcolumns in ``[kg kg-1]``."""
    return _run_mcica_op(
        pnua,
        full_items=[
            ("pnua", pnua),
            ("pliqwcin", pliqwcin),
            ("picewcin", picewcin),
            ("psnowcin", psnowcin),
            ("prlc_cf", prlc_cf),
            ("prlc_cw", prlc_cw),
            ("psigma_qcw", psigma_qcw),
            ("pt", pt),
            ("pap", pap),
        ],
        pglat=pglat,
        pglon=pglon,
        nx_loc=nx_loc,
        ldpph=ldpph,
        ldmaxran=ldmaxran,
        xcw=xcw,
        mcica_constants=mcica_constants,
        thermo_constants=constants,
        subcolumn_dim=subcolumn_dim,
        vertical_dim=vertical_dim,
        axis=axis,
        chunks=chunks,
        budget=budget,
        policy=policy,
        max_mem=max_mem,
        clamp_low_ram=clamp_low_ram,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        operator="diagnose_mcica_clouds",
        history_base="fullpos diagnose_mcica_clouds",
        native_name="physics_diagnose_mcica_clouds",
        use_thermo=True,
        sub_attrs=_MCICA_CLD_ATTRS,
        input_units={
            "pnua": "dimensionless",
            "pliqwcin": "mixing_ratio",
            "picewcin": "mixing_ratio",
            "psnowcin": "mixing_ratio",
            "prlc_cf": "height",
            "prlc_cw": "height",
            "pt": "temperature",
            "pap": "pressure",
        },
    )


def diagnose_mcica_generator(
    pzf: Any,
    pavg_cf: Any,
    pavg_qlw: Any,
    pavg_qiw: Any,
    pavg_qsw: Any,
    pglat: Any,
    pglon: Any,
    prlc_cf: Any,
    prlc_cw: Any,
    psigma_qcw: Any,
    *,
    nx_loc: int = 150,
    ldpph: bool = False,
    ldmaxran: bool = True,
    xcw: Any = None,
    mcica_constants: McicaConstantsLike = None,
    subcolumn_dim: str = "subcolumn",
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
    """Generate OpenIFS CY50R1 ``MCICA_CLD_GENERATOR`` stochastic cloud subcolumns in ``[g m-3]``."""
    return _run_mcica_op(
        pzf,
        full_items=[
            ("pzf", pzf),
            ("pavg_cf", pavg_cf),
            ("pavg_qlw", pavg_qlw),
            ("pavg_qiw", pavg_qiw),
            ("pavg_qsw", pavg_qsw),
            ("prlc_cf", prlc_cf),
            ("prlc_cw", prlc_cw),
            ("psigma_qcw", psigma_qcw),
        ],
        pglat=pglat,
        pglon=pglon,
        nx_loc=nx_loc,
        ldpph=ldpph,
        ldmaxran=ldmaxran,
        xcw=xcw,
        mcica_constants=mcica_constants,
        thermo_constants=None,
        subcolumn_dim=subcolumn_dim,
        vertical_dim=vertical_dim,
        axis=axis,
        chunks=chunks,
        budget=budget,
        policy=policy,
        max_mem=max_mem,
        clamp_low_ram=clamp_low_ram,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        operator="diagnose_mcica_generator",
        history_base="fullpos diagnose_mcica_generator",
        native_name="physics_diagnose_mcica_generator",
        use_thermo=False,
        sub_attrs=_MCICA_GEN_ATTRS,
        input_units={
            "pzf": "height",
            "pavg_cf": "dimensionless",
            "prlc_cf": "height",
            "prlc_cw": "height",
        },
    )
