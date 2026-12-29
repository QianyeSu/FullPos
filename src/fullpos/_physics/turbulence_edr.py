"""Pure-Rust OpenIFS CY50R1 upper-level ``DIAG_TURB`` and 3-layer ``SUEDRD`` / ``TYPES_FPCAT`` CAT/MWT EDR."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Union

import numpy as np

from .._resource_budget import PlannerPolicy, ResourceBudget
from .._types import ArrayLike, ChunkMapping, NumpyArray
from .._vertical.constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
)
from .._xarray_compat import is_dask_array, is_dataarray
from ..native import load_native_fn
from ._column_batch import (
    _normalize_nonneg_int,
    _normalize_nonneg_opt_int,
    run_multi_field_column_op,
)
from .moist_thermo import _append_domain_history, _coerce_domain_constants
from .radiation_microphysics import _resolve_budget_and_policy

if TYPE_CHECKING:
    import xarray as xr
    from .._fullpos_rs import (
        MultiLayerEdrConstants as MultiLayerEdrConstants,
        UpperLevelEdrConstants as UpperLevelEdrConstants,
    )

UpperLevelEdrConstantsLike = Union["UpperLevelEdrConstants", Mapping[str, Any], None]
MultiLayerEdrConstantsLike = Union["MultiLayerEdrConstants", Mapping[str, Any], None]

__all__ = [
    "MultiLayerEdrConstants",
    "MultiLayerEdrConstantsLike",
    "UpperLevelEdrConstants",
    "UpperLevelEdrConstantsLike",
    "coerce_multilayer_edr_constants",
    "coerce_upper_level_edr_constants",
    "diagnose_multilayer_edr",
    "diagnose_upper_level_edr",
]

_EDR_FIELD_ATTRS: dict[str, dict[str, str]] = {
    "edr_cat": {
        "units": "m2/3 s-1",
        "long_name": "Upper-level clear-air turbulence eddy dissipation rate",
    },
    "edr_mwt": {
        "units": "m2/3 s-1",
        "long_name": "Mountain-wave and secondary turbulence eddy dissipation rate",
    },
    "ellrod1": {
        "units": "s-2",
        "long_name": "Ellrod-1 turbulence index",
    },
    "edr_ellrod": {
        "units": "m2/3 s-1",
        "long_name": "Ellrod-1 Richardson-damped eddy dissipation rate",
    },
    "f3d_abs": {
        "units": "K m-1 s-1",
        "long_name": "3D frontogenesis function magnitude",
    },
    "edrdc": {
        "units": "m2/3 s-1",
        "long_name": "Multi-layer calibrated diagnostic clear-air turbulence EDR",
    },
    "edrdc_high": {
        "units": "m2/3 s-1",
        "long_name": "Column maximum diagnostic CAT EDR in HIGH layer",
    },
    "edrdc_medium": {
        "units": "m2/3 s-1",
        "long_name": "Column maximum diagnostic CAT EDR in MEDIUM layer",
    },
    "edrdc_low": {
        "units": "m2/3 s-1",
        "long_name": "Column maximum diagnostic CAT EDR in LOW layer",
    },
}


def __getattr__(name: str) -> Any:
    if name in ("UpperLevelEdrConstants", "MultiLayerEdrConstants"):
        val = load_native_fn(name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def coerce_upper_level_edr_constants(
    edr_constants: UpperLevelEdrConstantsLike,
) -> UpperLevelEdrConstants | None:
    """Normalize ``edr_constants`` to a validated :class:`UpperLevelEdrConstants` or ``None``."""
    return _coerce_domain_constants(
        edr_constants,
        "UpperLevelEdrConstants",
        "edr_constants",
    )


def coerce_multilayer_edr_constants(
    constants: MultiLayerEdrConstantsLike,
) -> MultiLayerEdrConstants | None:
    """Normalize ``constants`` to a validated :class:`MultiLayerEdrConstants` or ``None``.

    Note that ``max_low_height_m`` (``PHLLX``), ``bvf_threshold`` (``PPTHLDBVF``),
    and ``ri_threshold`` (``PPTHLDRI``) are validated ``TYPES_FPCAT`` /
    ``ALL_FPCAT_TYPES`` configuration/metadata fields; ``diagnose_multilayer_edr``
    operates directly on precomputed CAT indices over pressure levels.
    """
    return _coerce_domain_constants(
        constants,
        "MultiLayerEdrConstants",
        "constants",
    )


def _infer_ndim(obj: Any) -> int:
    if is_dataarray(obj) or is_dask_array(obj) or isinstance(obj, np.ndarray):
        return int(obj.ndim)
    return int(np.asarray(obj).ndim)


def diagnose_upper_level_edr(
    u: ArrayLike,
    v: ArrayLike,
    tend_udif: ArrayLike,
    tend_vdif: ArrayLike,
    tenogw_u: ArrayLike,
    tenogw_v: ArrayLike,
    disscu: ArrayLike,
    *,
    k_top: int = 0,
    compute_ellrod: bool = False,
    severe_turb_opt: bool = False,
    t: ArrayLike | None = None,
    p: ArrayLike | None = None,
    geom: ArrayLike | None = None,
    dudx: ArrayLike | None = None,
    dvdx: ArrayLike | None = None,
    vor: ArrayLike | None = None,
    div: ArrayLike | None = None,
    ri: ArrayLike | None = None,
    dtdx: ArrayLike | None = None,
    dtdy: ArrayLike | None = None,
    orog: ArrayLike | None = None,
    orog_std: ArrayLike | None = None,
    k_950: int | None = None,
    k_850: int | None = None,
    uv_low: ArrayLike | None = None,
    k_type: ArrayLike | None = None,
    k_launch: int | None = None,
    k_heat_top: int | None = None,
    k_heat_bot: int | None = None,
    tend_t: ArrayLike | None = None,
    paph: ArrayLike | None = None,
    vertical_dim: str | None = None,
    half_level_dim: str | None = None,
    axis: int = -1,
    chunks: ChunkMapping | int | None = None,
    constants: ThermodynamicConstantsLike = None,
    edr_constants: UpperLevelEdrConstantsLike = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, object] | str | None = None,
) -> dict[str, NumpyArray | xr.DataArray]:
    """Diagnose OpenIFS CY50R1 ``DIAG_TURB`` upper-level CAT/MWT EDR."""
    eff_k_top = _normalize_nonneg_int(k_top, "k_top")
    eff_k950 = _normalize_nonneg_opt_int(k_950, "k_950")
    eff_k850 = _normalize_nonneg_opt_int(k_850, "k_850")
    if (eff_k950 is None) != (eff_k850 is None):
        raise ValueError("k_950 and k_850 must both be provided together")
    if eff_k950 is not None and uv_low is not None:
        raise ValueError("specify either (k_950, k_850) or uv_low, not both")

    if (dtdx is None) != (dtdy is None):
        raise ValueError("dtdx and dtdy must both be provided together")
    f3d_active = dtdx is not None
    need_grad = bool(compute_ellrod) or f3d_active
    grad_fields = (t, p, geom, dudx, dvdx, vor, div)
    if need_grad and any(item is None for item in grad_fields):
        raise ValueError(
            "t, p, geom, dudx, dvdx, vor, and div are required when compute_ellrod or dtdx/dtdy is enabled"
        )
    if f3d_active and (
        orog is None or orog_std is None or (eff_k950 is None and uv_low is None)
    ):
        raise ValueError(
            "f3d requires orog, orog_std, and either (k_950, k_850) or uv_low"
        )

    gwd_items = (k_type, k_launch, k_heat_top, k_heat_bot, tend_t, paph)
    has_any_gwd = any(x is not None for x in gwd_items)
    has_all_gwd = all(x is not None for x in gwd_items)
    if has_any_gwd and not has_all_gwd:
        raise ValueError(
            "convective GWD inputs (k_type, k_launch, k_heat_top, k_heat_bot, tend_t, paph) "
            "must all be provided together"
        )
    eff_kl = _normalize_nonneg_opt_int(k_launch, "k_launch")
    eff_kht = _normalize_nonneg_opt_int(k_heat_top, "k_heat_top")
    eff_khb = _normalize_nonneg_opt_int(k_heat_bot, "k_heat_bot")

    resolved_tc = coerce_constants(constants)
    resolved_ec = coerce_upper_level_edr_constants(edr_constants)
    resolved_budget = _resolve_budget_and_policy(budget, policy, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_upper_level_edr")

    full_items: list[tuple[str, Any, str]] = [
        ("u", u, "float"),
        ("v", v, "float"),
        ("tend_udif", tend_udif, "float"),
        ("tend_vdif", tend_vdif, "float"),
        ("tenogw_u", tenogw_u, "float"),
        ("tenogw_v", tenogw_v, "float"),
        ("disscu", disscu, "float"),
    ]
    if need_grad:
        full_items.extend(
            [
                ("t", t, "float"),
                ("p", p, "float"),
                ("geom", geom, "float"),
                ("dudx", dudx, "float"),
                ("dvdx", dvdx, "float"),
                ("vor", vor, "float"),
                ("div", div, "float"),
            ]
        )
    if compute_ellrod and ri is not None:
        full_items.append(("ri", ri, "float"))
    if f3d_active:
        full_items.extend([("dtdx", dtdx, "float"), ("dtdy", dtdy, "float")])
    if has_all_gwd:
        full_items.append(("tend_t", tend_t, "float"))

    half_items: list[tuple[str, Any, str]] = (
        [("paph", paph, "float")] if has_all_gwd else []
    )

    sfc_items: list[tuple[str, Any, str]] = []
    if f3d_active:
        sfc_items.extend([("orog", orog, "float"), ("orog_std", orog_std, "float")])
        if uv_low is not None:
            sfc_items.append(("uv_low", uv_low, "float"))
    if has_all_gwd:
        sfc_items.append(("k_type", k_type, "i32"))

    output_specs: list[tuple[str, str, str]] = [
        ("edr_cat", "full", "float"),
        ("edr_mwt", "full", "float"),
    ]
    if compute_ellrod:
        output_specs.extend(
            [("ellrod1", "full", "float"), ("edr_ellrod", "full", "float")]
        )
    if f3d_active:
        output_specs.append(("f3d_abs", "full", "float"))

    hist = _append_domain_history(
        f"fullpos diagnose_upper_level_edr(k_top={eff_k_top}, compute_ellrod={bool(compute_ellrod)}, severe_turb_opt={bool(severe_turb_opt)})",
        "edr_constants",
        resolved_ec,
    )

    return run_multi_field_column_op(
        u,
        full_items=full_items,
        half_items=half_items,
        sfc_items=sfc_items,
        kernel=lambda full, half, sfc: native_fn(
            full["u"],
            full["v"],
            full["tend_udif"],
            full["tend_vdif"],
            full["tenogw_u"],
            full["tenogw_v"],
            full["disscu"],
            k_top=eff_k_top,
            compute_ellrod=bool(compute_ellrod),
            severe_turb_opt=bool(severe_turb_opt),
            t=full.get("t"),
            p=full.get("p"),
            geom=full.get("geom"),
            dudx=full.get("dudx"),
            dvdx=full.get("dvdx"),
            vor=full.get("vor"),
            div=full.get("div"),
            ri=full.get("ri"),
            dtdx=full.get("dtdx"),
            dtdy=full.get("dtdy"),
            orog=sfc.get("orog"),
            orog_std=sfc.get("orog_std"),
            k_950=eff_k950,
            k_850=eff_k850,
            uv_low=sfc.get("uv_low"),
            k_type=sfc.get("k_type"),
            k_launch=eff_kl,
            k_heat_top=eff_kht,
            k_heat_bot=eff_khb,
            tend_t=full.get("tend_t"),
            paph=half.get("paph"),
            constants=resolved_tc,
            edr_constants=resolved_ec,
        ),
        output_specs=output_specs,
        field_attrs=_EDR_FIELD_ATTRS,
        vertical_dim=vertical_dim,
        half_level_dim=half_level_dim,
        axis=axis,
        chunks=chunks,
        n_fields=len(full_items) + len(half_items) + len(output_specs),
        operator="diagnose_upper_level_edr",
        history_op=hist,
        resolved_constants=resolved_tc,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        min_nlev=1,
        input_units={
            "u": "wind_speed",
            "v": "wind_speed",
            "tend_udif": "wind_tendency",
            "tend_vdif": "wind_tendency",
            "tenogw_u": "wind_tendency",
            "tenogw_v": "wind_tendency",
            "t": "temperature",
            "p": "pressure",
            "geom": "geopotential",
            "dudx": "frequency",
            "dvdx": "frequency",
            "vor": "frequency",
            "div": "frequency",
            "ri": "dimensionless",
            "dtdx": "temperature_gradient",
            "dtdy": "temperature_gradient",
            "uv_low": "wind_speed",
            "tend_t": "temperature_tendency",
            "paph": "pressure",
        },
    )


def diagnose_multilayer_edr(
    pressure: ArrayLike,
    *,
    dfr: ArrayLike | None = None,
    edr: ArrayLike | None = None,
    tke: ArrayLike | None = None,
    invritw: ArrayLike | None = None,
    vvsq: ArrayLike | None = None,
    wnd: ArrayLike | None = None,
    dut: ArrayLike | None = None,
    constants: MultiLayerEdrConstantsLike = None,
    vertical_dim: str | None = None,
    axis: int = -1,
    chunks: ChunkMapping | int | None = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | Mapping[str, object] | str | None = None,
) -> dict[str, NumpyArray | xr.DataArray]:
    """Diagnose OpenIFS CY50R1 ``SUEDRD`` / ``TYPES_FPCAT`` 3-layer multi-level CAT EDR.

    Operates directly on precomputed CAT indices over pressure levels.
    ``MultiLayerEdrConstants.max_low_height_m``, ``bvf_threshold``, and
    ``ri_threshold`` are preserved/validated as ``TYPES_FPCAT`` configuration
    metadata fields.
    """
    index_pairs = (
        ("dfr", dfr),
        ("edr", edr),
        ("tke", tke),
        ("invritw", invritw),
        ("vvsq", vvsq),
        ("wnd", wnd),
        ("dut", dut),
    )
    primary = next((item for _, item in index_pairs if item is not None), None)
    if primary is None:
        raise ValueError(
            "diagnose_multilayer_edr requires at least one of dfr, edr, tke, invritw, vvsq, wnd, or dut"
        )

    resolved_cfg = coerce_multilayer_edr_constants(constants)
    resolved_budget = _resolve_budget_and_policy(budget, policy, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_multilayer_edr")

    p_ndim = _infer_ndim(pressure)
    prim_ndim = _infer_ndim(primary)
    use_ref_pressure = p_ndim == 1 and prim_ndim > 1

    full_items: list[tuple[str, Any, str]] = [
        (name, item, "float") for name, item in index_pairs if item is not None
    ]
    ref_profiles: list[tuple[str, Any, int]] = []
    if use_ref_pressure:
        ref_profiles.append(("pressure", pressure, 0))
    else:
        full_items.append(("pressure", pressure, "float"))

    output_specs = [
        ("edrdc", "full", "float"),
        ("edrdc_high", "sfc", "float"),
        ("edrdc_medium", "sfc", "float"),
        ("edrdc_low", "sfc", "float"),
    ]
    hist = _append_domain_history(
        "fullpos diagnose_multilayer_edr",
        "constants",
        resolved_cfg,
    )

    def _run_kernel(p_arr: Any, full: Mapping[str, Any]) -> dict[str, Any]:
        return native_fn(
            p_arr,
            dfr=full.get("dfr"),
            edr=full.get("edr"),
            tke=full.get("tke"),
            invritw=full.get("invritw"),
            vvsq=full.get("vvsq"),
            wnd=full.get("wnd"),
            dut=full.get("dut"),
            constants=resolved_cfg,
        )

    return run_multi_field_column_op(
        primary,
        full_items=full_items,
        half_items=(),
        sfc_items=(),
        ref_profiles=ref_profiles,
        pass_refs=use_ref_pressure,
        kernel=(
            (lambda full, _half, _sfc, refs: _run_kernel(refs["pressure"], full))
            if use_ref_pressure
            else (lambda full, _half, _sfc: _run_kernel(full["pressure"], full))
        ),
        output_specs=output_specs,
        field_attrs=_EDR_FIELD_ATTRS,
        vertical_dim=vertical_dim,
        half_level_dim=None,
        axis=axis,
        chunks=chunks,
        n_fields=len(full_items) + len(output_specs),
        operator="diagnose_multilayer_edr",
        history_op=hist,
        resolved_constants=None,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        min_nlev=1,
        input_units={
            "pressure": "pressure",
            "tke": "specific_energy",
            "wnd": "wind_speed",
        },
    )
