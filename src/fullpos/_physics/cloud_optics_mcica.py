"""Pure-Rust OpenIFS CY50R1 Météo-France visibility/precip, ACRANEB/ACRANEB2 cloud optics, and McICA subcolumns."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, Union

import numpy as np

from .._resource_budget import (
    PlannerPolicy,
    ResourceBudget,
    _resolve_per_worker_budget_bytes,
    get_active_resource_budget,
    resource_budget,
    scoped_threads,
)
from .._vertical._stream_dispatch import (
    leading_chunk_selections,
    parse_chunks_arg,
    resolve_leading_slab_chunks,
)
from .._vertical.constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
    format_history_with_constants,
)
from .._xarray_compat import import_xarray, is_dataarray, is_dataset
from ..metadata import append_history
from ..native import load_native_fn
from ._column_batch import (
    _align_column_full,
    _align_column_sfc,
    _chunk_to_2d,
    _extract_eager_column_item,
    _extract_eager_column_sfc,
    _extract_sfc_flat,
    _normalize_nonneg_int,
    _resolve_known_spatial_chunks,
    run_multi_field_column_op,
)
from ._dispatch import (
    _extract_eager_array,
    _has_lazy_storage,
    _resolve_work_dtype,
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
from .pbl import _normalize_axis, _resolve_vertical_layout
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
    "visibility": {"units": "m", "long_name": "Stoelinga-Warner hydrometeor visibility"},
    "precip_type_xfu": {"units": "1", "long_name": "DPRECIPS_XFU temporal precipitation type"},
    "bsfsi": {"units": "1", "long_name": "Solar backscatter fraction for cloud ice"},
    "bsfsl": {"units": "1", "long_name": "Solar backscatter fraction for cloud liquid"},
    "bsfti": {"units": "1", "long_name": "Thermal backscatter fraction for cloud ice"},
    "bsftl": {"units": "1", "long_name": "Thermal backscatter fraction for cloud liquid"},
    "eoasi": {"units": "Pa-1", "long_name": "Solar absorption coefficient for cloud ice"},
    "eoasl": {"units": "Pa-1", "long_name": "Solar absorption coefficient for cloud liquid"},
    "eoati": {"units": "Pa-1", "long_name": "Thermal absorption coefficient for cloud ice"},
    "eoatl": {"units": "Pa-1", "long_name": "Thermal absorption coefficient for cloud liquid"},
    "eodsi": {"units": "Pa-1", "long_name": "Solar scattering coefficient for cloud ice"},
    "eodsl": {"units": "Pa-1", "long_name": "Solar scattering coefficient for cloud liquid"},
    "eodti": {"units": "Pa-1", "long_name": "Thermal scattering coefficient for cloud ice"},
    "eodtl": {"units": "Pa-1", "long_name": "Thermal scattering coefficient for cloud liquid"},
    "eos_i_dir": {"units": "Pa-1", "long_name": "Unscaled solar extinction coefficient for cloud ice"},
    "eos_l_dir": {"units": "Pa-1", "long_name": "Unscaled solar extinction coefficient for cloud liquid"},
    "usai": {"units": "1", "long_name": "Solar upscatter numerator coefficient for cloud ice"},
    "usal": {"units": "1", "long_name": "Solar upscatter numerator coefficient for cloud liquid"},
    "usbi": {"units": "1", "long_name": "Solar upscatter denominator coefficient for cloud ice"},
    "usbl": {"units": "1", "long_name": "Solar upscatter denominator coefficient for cloud liquid"},
    "kncldy": {"units": "1", "long_name": "Number of cloudy McICA subcolumns"},
}

_MCICA_GEN_ATTRS: dict[str, dict[str, str]] = {
    "pliqwcin_s": {"units": "g m-3", "long_name": "McICA subcolumn cloud liquid water content"},
    "picewcin_s": {"units": "g m-3", "long_name": "McICA subcolumn cloud ice water content"},
    "psnowcin_s": {"units": "g m-3", "long_name": "McICA subcolumn snow water content"},
}
_MCICA_CLD_ATTRS: dict[str, dict[str, str]] = {
    "pliqwcin_s": {"units": "kg kg-1", "long_name": "McICA subcolumn cloud liquid water mixing ratio"},
    "picewcin_s": {"units": "kg kg-1", "long_name": "McICA subcolumn cloud ice water mixing ratio"},
    "psnowcin_s": {"units": "kg kg-1", "long_name": "McICA subcolumn snow mixing ratio"},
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


def _build_mcica_lazy_outputs(
    primary: Any,
    v_axis: int,
    nlev: int,
    n_sub: int,
    work_dtype: np.dtype[Any],
    full_specs: Sequence[tuple[str, Any, str]],
    sfc_specs: Sequence[tuple[str, Any, str]],
    run_block: Any,
) -> dict[str, Any]:
    import dask
    import dask.array as lazy_da

    resolved = _resolve_known_spatial_chunks(primary, v_axis, full_specs, (), sfc_specs)
    if resolved is None:
        raise ValueError("McICA lazy Dask dispatch requires known chunk sizes along all dimensions")

    _, sp_chunks, p_full, _, p_sfc = resolved
    sp_grid_shape = tuple(len(c) for c in sp_chunks)
    full_chunks = (*sp_chunks[:v_axis], (nlev,), *sp_chunks[v_axis:])
    sub_chunks = ((n_sub,), *full_chunks)
    full_grid_shape = (*sp_grid_shape[:v_axis], 1, *sp_grid_shape[v_axis:])
    sub_grid_shape = (1, *full_grid_shape)

    d_full = [a.to_delayed() for _, a, _ in p_full]
    d_sfc = [a.to_delayed() for _, a, _ in p_sfc]

    kn_grid = np.empty(sp_grid_shape, dtype=object)
    sub_grids = {
        k: np.empty(sub_grid_shape, dtype=object)
        for k in ("pliqwcin_s", "picewcin_s", "psnowcin_s")
    }

    for sp_idx in np.ndindex(*sp_grid_shape):
        idx_3d = (*sp_idx[:v_axis], 0, *sp_idx[v_axis:])
        idx_4d = (0, *idx_3d)
        blk_sp = tuple(int(sp_chunks[i][sp_idx[i]]) for i in range(len(sp_grid_shape)))
        blk_sub = (n_sub, *blk_sp[:v_axis], nlev, *blk_sp[v_axis:])
        blk_f_args = [g[idx_3d] for g in d_full]
        blk_s_args = [g[()] if g.ndim == 0 else g[sp_idx] for g in d_sfc]
        d_outs = dask.delayed(run_block, nout=4)(blk_f_args, blk_s_args, v_axis, blk_sp)
        kn_tile = lazy_da.from_delayed(d_outs[0], shape=blk_sp, dtype=np.int32)
        if kn_grid.ndim == 0:
            kn_grid[()] = kn_tile
        else:
            kn_grid[sp_idx] = kn_tile
        for out_i, key in enumerate(("pliqwcin_s", "picewcin_s", "psnowcin_s"), start=1):
            sub_grids[key][idx_4d] = lazy_da.from_delayed(
                d_outs[out_i], shape=blk_sub, dtype=work_dtype
            )

    kn_arr = kn_grid.item() if kn_grid.ndim == 0 else lazy_da.block(kn_grid.tolist())
    out_arrays: dict[str, Any] = {"kncldy": kn_arr}
    for key, grid in sub_grids.items():
        arr = lazy_da.block(grid.tolist())
        if arr.chunks != sub_chunks:
            arr = arr.rechunk(sub_chunks)
        out_arrays[key] = arr
    return out_arrays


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
) -> dict[str, Any]:
    if is_dataset(primary):
        raise TypeError(f"{operator} expects an array or xarray.DataArray, not Dataset")

    n_sub = _normalize_nonneg_int(nx_loc, "nx_loc")
    resolved_mc = coerce_mcica_constants(mcica_constants)
    resolved_tc = coerce_constants(thermo_constants) if use_thermo else None
    resolved_budget = _resolve_budget_and_policy(budget, policy, max_mem, clamp_low_ram)

    xcw_arr = None if xcw is None else np.ascontiguousarray(_extract_eager_array(xcw), dtype=np.float64)
    if n_sub > 0 and not ldpph and xcw_arr is None and resolved_mc is not None:
        def_mc = load_native_fn("McicaConstants")()
        if (
            resolved_mc.sigma_scale != def_mc.sigma_scale
            or resolved_mc.sigma_offset != def_mc.sigma_offset
        ):
            xcw_arr = tabulate_mcica_xcw(mcica_constants=resolved_mc)
    is_da = is_dataarray(primary)
    raw_shape = tuple(primary.shape)
    if not raw_shape:
        raise ValueError(f"{operator} requires at least 1D input")
    primary_shape = tuple(int(s) for s in raw_shape)

    vdim, v_axis, spatial_dims, spatial_shape = _resolve_vertical_layout(
        primary, primary_shape, is_da=is_da, vertical_dim=vertical_dim, axis=axis
    )
    if is_da and subcolumn_dim in primary.dims:
        raise ValueError(
            f"{operator}: subcolumn_dim {subcolumn_dim!r} collides with input dims {primary.dims!r}"
        )
    nlev = int(primary_shape[v_axis])
    if nlev < 1:
        raise ValueError(f"{operator} requires nlev >= 1, got {nlev}")

    aligned_full = [
        (name, _align_column_full(primary, val, primary_shape, name), "float")
        for name, val in full_items
    ]
    aligned_sfc = [
        (
            "pglat",
            _align_column_sfc(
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
            _align_column_sfc(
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
        blk_sfc: Sequence[Any],
        blk_v_axis: int,
        blk_spatial: tuple[int, ...],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        full_args = [_chunk_to_2d(np.asarray(arr), blk_v_axis, work_dtype) for arr in blk_full]
        lat_1d = _extract_sfc_flat(blk_sfc[0], work_dtype, blk_spatial)
        lon_1d = _extract_sfc_flat(blk_sfc[1], work_dtype, blk_spatial)
        budget_ctx = resource_budget(resolved_budget) if resolved_budget is not None else nullcontext()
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

    if has_lazy:
        stitched = _build_mcica_lazy_outputs(
            primary,
            v_axis,
            nlev,
            n_sub,
            work_dtype,
            aligned_full,
            aligned_sfc,
            _run_block,
        )
    elif is_da and vdim is not None:
        _, explicit_lead = parse_chunks_arg(chunks, vdim)
        slab_ctx = resource_budget(resolved_budget) if resolved_budget is not None else nullcontext()
        with slab_ctx:
            lead_chunks = resolve_leading_slab_chunks(
                primary,
                exclude_dims=(vdim,),
                vdim=vdim,
                n_fields=len(aligned_full) + 3 * max(1, n_sub),
                itemsize=work_dtype.itemsize,
                vertical_streaming_supported=False,
                explicit_chunks=explicit_lead,
            )
        selections = list(leading_chunk_selections(primary, vertical_dim=vdim, chunks=lead_chunks))
        prim_dims = tuple(str(d) for d in primary.dims)
        stitched_da: dict[str, np.ndarray] | None = None
        for sel in selections:
            if sel:
                p_blk = primary.isel(sel)
                blk_shape = tuple(int(s) for s in p_blk.shape)
                blk_v_axis = p_blk.dims.index(vdim)
                blk_spatial = blk_shape[:blk_v_axis] + blk_shape[blk_v_axis + 1 :]
            else:
                blk_v_axis = v_axis
                blk_spatial = spatial_shape
            blk_full_in = [
                _extract_eager_column_item(
                    val, sel, is_da=True, dims=prim_dims, vdim=vdim, v_axis=v_axis
                )
                for _, val, _ in aligned_full
            ]
            blk_sfc_in = [
                _extract_eager_column_sfc(val, sel, is_da=True, spatial_dims=spatial_dims)
                for _, val, _ in aligned_sfc
            ]
            kn_b, liq_b, ice_b, snw_b = _run_block(blk_full_in, blk_sfc_in, blk_v_axis, blk_spatial)
            if len(selections) == 1:
                stitched_da = {
                    "kncldy": kn_b,
                    "pliqwcin_s": liq_b,
                    "picewcin_s": ice_b,
                    "psnowcin_s": snw_b,
                }
                break
            if stitched_da is None:
                stitched_da = {
                    "kncldy": np.empty(spatial_shape, dtype=np.int32),
                    "pliqwcin_s": np.empty((n_sub, *primary_shape), dtype=work_dtype),
                    "picewcin_s": np.empty((n_sub, *primary_shape), dtype=work_dtype),
                    "psnowcin_s": np.empty((n_sub, *primary_shape), dtype=work_dtype),
                }
            sp_target = tuple(sel.get(d, slice(None)) for d in spatial_dims)
            sub_target = (slice(None), *(sel.get(d, slice(None)) for d in prim_dims))
            stitched_da["kncldy"][sp_target] = kn_b
            stitched_da["pliqwcin_s"][sub_target] = liq_b
            stitched_da["picewcin_s"][sub_target] = ice_b
            stitched_da["psnowcin_s"][sub_target] = snw_b
        assert stitched_da is not None
        stitched = stitched_da
    else:
        # Eager NumPy path: single-shot by default (Rust tiles columns across Rayon),
        # slabbing along flattened ncol only for explicit integer chunks or strict memory caps.
        ncol_total = 1
        for dim_sz in spatial_shape:
            ncol_total *= dim_sz
        if ncol_total == 0:
            eff_cols = 0
        elif isinstance(chunks, int) and not isinstance(chunks, bool):
            eff_cols = max(1, int(chunks))
        else:
            eff_cols = ncol_total
            eff_budget = (
                resolved_budget if resolved_budget is not None else get_active_resource_budget()
            )
            per_worker_budget = _resolve_per_worker_budget_bytes(eff_budget)
            if per_worker_budget is not None:
                bytes_per_col = max(
                    1,
                    nlev * work_dtype.itemsize * (len(aligned_full) + 3 * max(1, n_sub)),
                )
                if ncol_total * bytes_per_col > per_worker_budget:
                    eff_cols = max(1, per_worker_budget // bytes_per_col)

        if eff_cols >= ncol_total:
            kn_b, liq_b, ice_b, snw_b = _run_block(
                [_extract_eager_array(val) for _, val, _ in aligned_full],
                [aligned_sfc[0][1], aligned_sfc[1][1]],
                v_axis,
                spatial_shape,
            )
            stitched = {
                "kncldy": kn_b,
                "pliqwcin_s": liq_b,
                "picewcin_s": ice_b,
                "psnowcin_s": snw_b,
            }
        else:
            raw_full = [_extract_eager_array(val) for _, val, _ in aligned_full]
            lat_all = _extract_sfc_flat(aligned_sfc[0][1], work_dtype, spatial_shape)
            lon_all = _extract_sfc_flat(aligned_sfc[1][1], work_dtype, spatial_shape)
            kn_out = np.empty(ncol_total, dtype=np.int32)
            liq_out = np.empty((n_sub, nlev, ncol_total), dtype=work_dtype)
            ice_out = np.empty((n_sub, nlev, ncol_total), dtype=work_dtype)
            snw_out = np.empty((n_sub, nlev, ncol_total), dtype=work_dtype)

            def _slice_spatial_cols(arr: np.ndarray, cs: int, ce: int) -> np.ndarray:
                if len(spatial_shape) == 1:
                    return arr[:, cs:ce] if v_axis == 0 else arr[cs:ce, :].T
                moved = arr if v_axis == 0 else np.moveaxis(arr, v_axis, 0)
                try:
                    flat = moved.view()
                    flat.shape = (nlev, ncol_total)
                    return flat[:, cs:ce]
                except AttributeError:
                    idx = np.unravel_index(np.arange(cs, ce), spatial_shape)
                    return moved[(slice(None),) + idx]

            for cs in range(0, ncol_total, eff_cols):
                ce = min(ncol_total, cs + eff_cols)
                kn_b, liq_b, ice_b, snw_b = _run_block(
                    [_slice_spatial_cols(arr, cs, ce) for arr in raw_full],
                    [lat_all[cs:ce], lon_all[cs:ce]],
                    0,
                    (ce - cs,),
                )
                kn_out[cs:ce] = kn_b
                liq_out[:, :, cs:ce] = liq_b
                ice_out[:, :, cs:ce] = ice_b
                snw_out[:, :, cs:ce] = snw_b

            def _unflatten_sub(arr_3d: np.ndarray) -> np.ndarray:
                reshaped = arr_3d.reshape((n_sub, nlev, *spatial_shape))
                return reshaped if v_axis == 0 else np.moveaxis(reshaped, 1, 1 + v_axis)

            stitched = {
                "kncldy": kn_out.reshape(spatial_shape),
                "pliqwcin_s": _unflatten_sub(liq_out),
                "picewcin_s": _unflatten_sub(ice_out),
                "psnowcin_s": _unflatten_sub(snw_out),
            }

    if not is_da:
        return stitched
    assert vdim is not None
    return _wrap_mcica_outputs(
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
    )
