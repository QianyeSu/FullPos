"""Pure-Rust OpenIFS CY50R1 low-level CAT EDR (``FPEDRD_LL``) and vertical eddy diffusivity (``VDFEXCU``)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Union

import numpy as np

from .._resource_budget import ResourceBudget, resource_budget
from .._vertical.constants import ThermodynamicConstantsLike, coerce_constants
from .._xarray_compat import is_dataarray
from ..native import load_native_fn
from ._column_batch import run_multi_field_column_op
from ._dispatch import _extract_eager_array, _has_lazy_storage
from .moist_thermo import _append_domain_history, _coerce_domain_constants
from .surface_layer import SurfaceLayerConstantsLike, coerce_surface_constants

if TYPE_CHECKING:
    from .._fullpos_rs import (
        EddyDiffusivityConstants as EddyDiffusivityConstants,
        LowLevelEdrConfig as LowLevelEdrConfig,
    )

LowLevelEdrConfigLike = Union["LowLevelEdrConfig", Mapping[str, float | bool], None]
EddyDiffusivityConstantsLike = Union[
    "EddyDiffusivityConstants", Mapping[str, float | int | bool], None
]

__all__ = [
    "EddyDiffusivityConstants",
    "EddyDiffusivityConstantsLike",
    "LowLevelEdrConfig",
    "LowLevelEdrConfigLike",
    "coerce_eddy_diffusivity_constants",
    "coerce_low_level_edr_config",
    "diagnose_eddy_diffusivity",
    "diagnose_low_level_edr",
]

_EDDY_FIELD_ATTRS: dict[str, dict[str, str]] = {
    "edrdc": {
        "units": "m2/3 s-1",
        "long_name": "Low-level clear-air turbulence eddy dissipation rate",
    },
    "km": {"units": "m2 s-1", "long_name": "Turbulent diffusivity for momentum"},
    "kh": {"units": "m2 s-1", "long_name": "Turbulent diffusivity for heat"},
    "cfm": {
        "units": "kg m-2 s-1",
        "long_name": "Scaled turbulent exchange coefficient for momentum",
    },
    "cfh": {
        "units": "kg m-2 s-1",
        "long_name": "Scaled turbulent exchange coefficient for heat",
    },
    "k_trop": {
        "units": "1",
        "long_name": "1-based TROPLEV stability tropopause level index",
    },
}


def __getattr__(name: str) -> Any:
    if name in ("EddyDiffusivityConstants", "LowLevelEdrConfig"):
        val = load_native_fn(name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def coerce_low_level_edr_config(config: LowLevelEdrConfigLike) -> LowLevelEdrConfig | None:
    """Normalize ``config`` to a validated :class:`LowLevelEdrConfig` or ``None`` for defaults."""
    return _coerce_domain_constants(config, "LowLevelEdrConfig", "config")


def coerce_eddy_diffusivity_constants(
    eddy_constants: EddyDiffusivityConstantsLike,
) -> EddyDiffusivityConstants | None:
    """Normalize ``eddy_constants`` to a validated :class:`EddyDiffusivityConstants` or ``None``."""
    return _coerce_domain_constants(
        eddy_constants, "EddyDiffusivityConstants", "eddy_constants"
    )


def _resolve_budget(
    budget: ResourceBudget | None,
    max_mem: int | float | str | None,
    clamp_low_ram: bool | None,
) -> ResourceBudget | None:
    if budget is None and max_mem is None and clamp_low_ram is None:
        return None
    return resource_budget(
        budget,
        max_mem=max_mem,
        clamp_low_ram=clamp_low_ram,
    ).budget


def _format_eddy_history(
    base_op: str,
    *,
    eddy_consts: Any = None,
    surface_consts: Any = None,
    edr_cfg: Any = None,
) -> str:
    hist = _append_domain_history(base_op, "eddy_constants", eddy_consts)
    hist = _append_domain_history(hist, "surface_constants", surface_consts)
    return _append_domain_history(hist, "config", edr_cfg)


def diagnose_low_level_edr(
    height_levels: Any,
    *,
    wind_speed: Any = None,
    edr: Any = None,
    tke: Any = None,
    height_level_mode: bool = True,
    config: LowLevelEdrConfigLike = None,
    vertical_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> Any:
    """Diagnose OpenIFS CY50R1 ``FPEDRD_LL`` low-level clear-air turbulence EDR (``EDRDC``)."""
    primary = next((item for item in (wind_speed, edr, tke) if item is not None), None)
    if primary is None:
        raise ValueError(
            "diagnose_low_level_edr requires at least one of wind_speed, edr, or tke"
        )

    h_arr = np.ascontiguousarray(_extract_eager_array(height_levels), dtype=np.float64)
    if h_arr.ndim != 1 or h_arr.size < 1:
        raise ValueError(
            f"height_levels must be a non-empty 1D array, got shape {h_arr.shape!r}"
        )

    resolved_cfg = coerce_low_level_edr_config(config)
    resolved_budget = _resolve_budget(budget, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_low_level_edr")
    n_active_inputs = sum(x is not None for x in (wind_speed, edr, tke))

    result = run_multi_field_column_op(
        primary,
        full_items=[
            ("wind_speed", wind_speed, "float"),
            ("edr", edr, "float"),
            ("tke", tke, "float"),
        ],
        half_items=(),
        sfc_items=(),
        kernel=lambda full, _half, _sfc: {
            "edrdc": native_fn(
                h_arr,
                wind_speed=full.get("wind_speed"),
                edr=full.get("edr"),
                tke=full.get("tke"),
                height_level_mode=bool(height_level_mode),
                config=resolved_cfg,
            )
        },
        output_specs=[("edrdc", "full", "float")],
        field_attrs=_EDDY_FIELD_ATTRS,
        vertical_dim=vertical_dim,
        half_level_dim=None,
        axis=axis,
        chunks=chunks,
        n_fields=n_active_inputs + 1,
        operator="diagnose_low_level_edr",
        history_op=_format_eddy_history(
            f"fullpos diagnose_low_level_edr(height_level_mode={bool(height_level_mode)})",
            edr_cfg=resolved_cfg,
        ),
        resolved_constants=None,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        min_nlev=1,
    )
    return result["edrdc"]


def diagnose_eddy_diffusivity(
    u: Any,
    v: Any,
    t: Any,
    q: Any,
    p_full: Any,
    geom_full: Any,
    cptgz: Any,
    p_half: Any,
    geom_half: Any,
    z0m: Any,
    kmfl: Any,
    khfl: Any,
    kqfl: Any,
    khvfl: Any,
    k_inv: Any = None,
    k_cbase: Any = None,
    k_ctop: Any = None,
    pbl_type: Any = None,
    *,
    phr_lw: Any = None,
    phr_sw: Any = None,
    pri: Any = None,
    zinv: Any = None,
    vertical_dim: str | None = None,
    half_level_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    eddy_constants: EddyDiffusivityConstantsLike = None,
    surface_constants: SurfaceLayerConstantsLike = None,
    constants: ThermodynamicConstantsLike = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> dict[str, Any]:
    """Diagnose OpenIFS CY50R1 ``VDFEXCU`` upper-level and PBL vertical eddy diffusivity."""
    resolved_eddy = coerce_eddy_diffusivity_constants(eddy_constants)
    resolved_surface = coerce_surface_constants(surface_constants)
    resolved_constants = coerce_constants(constants)
    resolved_budget = _resolve_budget(budget, max_mem, clamp_low_ram)
    native_fn = load_native_fn("physics_diagnose_eddy_diffusivity")

    all_inputs = (
        u,
        v,
        t,
        q,
        p_full,
        geom_full,
        cptgz,
        p_half,
        geom_half,
        z0m,
        kmfl,
        khfl,
        kqfl,
        khvfl,
        k_inv,
        k_cbase,
        k_ctop,
        pbl_type,
        phr_lw,
        phr_sw,
        pri,
        zinv,
    )
    has_lazy = any(_has_lazy_storage(item) for item in all_inputs)

    def _run_block(
        full: dict[str, np.ndarray],
        half: dict[str, np.ndarray],
        sfc: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        out = native_fn(
            full["u"],
            full["v"],
            full["t"],
            full["q"],
            full["p_full"],
            full["geom_full"],
            full["cptgz"],
            half["p_half"],
            half["geom_half"],
            sfc["z0m"],
            sfc["kmfl"],
            sfc["khfl"],
            sfc["kqfl"],
            sfc["khvfl"],
            k_inv=sfc.get("k_inv"),
            k_cbase=sfc.get("k_cbase"),
            k_ctop=sfc.get("k_ctop"),
            pbl_type=sfc.get("pbl_type"),
            phr_lw=full.get("phr_lw"),
            phr_sw=full.get("phr_sw"),
            pri=full.get("pri"),
            zinv=sfc.get("zinv"),
            eddy_constants=resolved_eddy,
            surface_constants=resolved_surface,
            constants=resolved_constants,
        )
        if has_lazy:
            out["k_trop"] = out["k_trop"].astype(np.uint32, copy=False)
        return out

    result = run_multi_field_column_op(
        u,
        full_items=[
            ("u", u, "float"),
            ("v", v, "float"),
            ("t", t, "float"),
            ("q", q, "float"),
            ("p_full", p_full, "float"),
            ("geom_full", geom_full, "float"),
            ("cptgz", cptgz, "float"),
            ("phr_lw", phr_lw, "float"),
            ("phr_sw", phr_sw, "float"),
            ("pri", pri, "float"),
        ],
        half_items=[
            ("p_half", p_half, "float"),
            ("geom_half", geom_half, "float"),
        ],
        sfc_items=[
            ("z0m", z0m, "float"),
            ("kmfl", kmfl, "float"),
            ("khfl", khfl, "float"),
            ("kqfl", kqfl, "float"),
            ("khvfl", khvfl, "float"),
            ("zinv", zinv, "float"),
            ("k_inv", k_inv, "u32"),
            ("k_cbase", k_cbase, "u32"),
            ("k_ctop", k_ctop, "u32"),
            ("pbl_type", pbl_type, "u8"),
        ],
        kernel=_run_block,
        output_specs=[
            ("km", "full", "float"),
            ("kh", "full", "float"),
            ("cfm", "full", "float"),
            ("cfh", "full", "float"),
            ("k_trop", "sfc", "u32"),
        ],
        field_attrs=_EDDY_FIELD_ATTRS,
        vertical_dim=vertical_dim,
        half_level_dim=half_level_dim,
        axis=axis,
        chunks=chunks,
        n_fields=14,
        operator="diagnose_eddy_diffusivity",
        history_op=_format_eddy_history(
            "fullpos diagnose_eddy_diffusivity",
            eddy_consts=resolved_eddy,
            surface_consts=resolved_surface,
        ),
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=resolved_budget,
        min_nlev=3,
    )
    if has_lazy:
        k_trop = result["k_trop"]
        result["k_trop"] = (
            k_trop.astype(np.int32, keep_attrs=True)
            if is_dataarray(k_trop)
            else k_trop.astype(np.int32)
        )
    return result
