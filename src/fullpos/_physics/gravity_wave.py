"""Pure-Rust OpenIFS CY49R1 subgrid-scale orographic (SSO) and spectral non-orographic gravity wave drag."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any, Union

import numpy as np

from .._resource_budget import ResourceBudget
from .._units import convert_to_si, is_pint_quantity
from .._vertical._stream_dispatch import detect_vertical_dim
from .._vertical.constants import ThermodynamicConstantsLike, coerce_constants
from .._xarray_compat import import_xarray, is_dask_array, is_dataarray, is_dataset
from ..native import load_native_fn
from ._column_batch import _normalize_nonneg_opt_int, run_multi_field_column_op
from ._dispatch import _extract_eager_array
from .moist_thermo import _append_domain_history, _coerce_domain_constants

if TYPE_CHECKING:
    from .._fullpos_rs import (
        GravityWaveConfig as GravityWaveConfig,
        GravityWaveConstants as GravityWaveConstants,
        GwdLevels as GwdLevels,
    )

GravityWaveConstantsLike = Union[
    "GravityWaveConstants", "GravityWaveConfig", Mapping[str, float | int | bool], None
]
GwdLevelsLike = Union["GwdLevels", Mapping[str, Any], None]

SPECTRAL_BINS_OPERATIONAL: int = 32
SPECTRAL_BINS_SIMPLIFIED: int = 20
_HALF_DIM_CANDIDATES: tuple[str, ...] = (
    "half_level",
    "level_half",
    "p_half",
    "p_h",
    "ilev",
    "ph_lev",
)

__all__ = [
    "SPECTRAL_BINS_OPERATIONAL",
    "SPECTRAL_BINS_SIMPLIFIED",
    "GravityWaveConfig",
    "GravityWaveConstants",
    "GravityWaveConstantsLike",
    "GwdLevels",
    "GwdLevelsLike",
    "coerce_gravity_wave_constants",
    "coerce_gwd_levels",
    "compute_gwd_levels_from_pressure",
    "diagnose_spectral_gwd",
    "diagnose_spectral_gwd_simplified",
    "diagnose_sso_drag",
    "diagnose_sso_profile",
    "diagnose_sso_setup",
]

_GWD_FIELD_ATTRS: dict[str, dict[str, str]] = {
    "kkcrith": {
        "units": "1",
        "long_name": "0-based maximum level index for wave breaking",
    },
    "kcrit": {"units": "1", "long_name": "0-based critical level index"},
    "kkenvh": {"units": "1", "long_name": "0-based envelope blocking level index"},
    "kknu": {
        "units": "1",
        "long_name": "0-based level index at four times subgrid orography standard deviation",
    },
    "kknu2": {
        "units": "1",
        "long_name": "0-based level index at three times subgrid orography standard deviation",
    },
    "rho": {"units": "kg m-3", "long_name": "Half-level and low-level air density"},
    "ri": {"units": "1", "long_name": "Half-level gradient Richardson number"},
    "stab": {"units": "s-2", "long_name": "Half-level squared Brunt-Vaisala frequency"},
    "tau": {"units": "Pa", "long_name": "Subgrid orographic gravity-wave stress"},
    "vph": {
        "units": "m s-1",
        "long_name": "Half-level wind projection along surface stress",
    },
    "psi": {
        "units": "rad",
        "long_name": "Angle between wind and principal orographic axis",
    },
    "zdep": {"units": "1", "long_name": "Blocked-layer vertical leakiness factor"},
    "ulow": {"units": "m s-1", "long_name": "Low-level blocked-layer zonal wind"},
    "vlow": {"units": "m s-1", "long_name": "Low-level blocked-layer meridional wind"},
    "nu": {"units": "1", "long_name": "Non-dimensional mountain height integral"},
    "d1": {"units": "1", "long_name": "Surface stress directional projection factor"},
    "d2": {"units": "1", "long_name": "Surface stress cross-projection factor"},
    "dmod": {"units": "1", "long_name": "Modulus of surface stress directional factor"},
    "gamma_eff": {"units": "1", "long_name": "Clamped subgrid orography anisotropy"},
    "soteu": {
        "units": "m s-2",
        "long_name": "Subgrid orographic gravity-wave zonal wind tendency",
    },
    "sotev": {
        "units": "m s-2",
        "long_name": "Subgrid orographic gravity-wave meridional wind tendency",
    },
    "sobeta": {
        "units": "s-1",
        "long_name": "Implicit low-level orographic blocking drag coefficient",
    },
    "ldgwd": {"units": "1", "long_name": "Active subgrid orographic drag mask"},
    "tenu": {
        "units": "m s-2",
        "long_name": "Spectral non-orographic gravity-wave zonal wind tendency",
    },
    "tenv": {
        "units": "m s-2",
        "long_name": "Spectral non-orographic gravity-wave meridional wind tendency",
    },
    "flux_u": {
        "units": "Pa",
        "long_name": "Spectral non-orographic gravity-wave zonal momentum flux",
    },
    "flux_v": {
        "units": "Pa",
        "long_name": "Spectral non-orographic gravity-wave meridional momentum flux",
    },
}


def __getattr__(name: str) -> Any:
    if name in ("GravityWaveConfig", "GravityWaveConstants", "GwdLevels"):
        val = load_native_fn(name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _validate_spectral_gwd_config(gwd_constants: GravityWaveConstantsLike) -> None:
    if gwd_constants is not None and isinstance(
        gwd_constants, load_native_fn("GravityWaveConfig")
    ):
        if not getattr(gwd_constants, "include_non_orographic", True):
            raise ValueError(
                "GravityWaveConfig(include_non_orographic=False) is invalid for spectral GWD operators"
            )


def coerce_gravity_wave_constants(
    gwd_constants: GravityWaveConstantsLike,
) -> GravityWaveConstants | None:
    """Normalize ``gwd_constants`` (or ``GravityWaveConfig``) to ``GravityWaveConstants``."""
    if gwd_constants is None:
        return None
    cfg_cls = load_native_fn("GravityWaveConfig")
    if isinstance(gwd_constants, cfg_cls):
        converted = gwd_constants.to_gwd_constants()
        return None if converted.is_default else converted
    return _coerce_domain_constants(
        gwd_constants, "GravityWaveConstants", "gwd_constants"
    )


def coerce_gwd_levels(levels: GwdLevelsLike) -> GwdLevels | None:
    """Normalize ``levels`` to a validated :class:`GwdLevels` bundle or ``None``."""
    if levels is None:
        return None
    cls = load_native_fn("GwdLevels")
    if isinstance(levels, cls):
        return levels
    if isinstance(levels, Mapping):
        return cls.from_mapping(levels)
    raise TypeError(
        f"levels must be GwdLevels, mapping, or None, got {type(levels).__name__!r}"
    )


def _format_gwd_history(base_op: str, gwd_consts: Any = None) -> str:
    return _append_domain_history(base_op, "gwd_constants", gwd_consts)


def _run_gwd_column_op(
    primary: Any,
    *,
    full_items: Sequence[tuple[str, Any, str]],
    half_items: Sequence[tuple[str, Any, str]],
    sfc_items: Sequence[tuple[str, Any, str]],
    ref_profiles: Sequence[tuple[str, Any, int]] = (),
    kernel: Callable[
        [
            dict[str, np.ndarray],
            dict[str, np.ndarray],
            dict[str, np.ndarray],
            dict[str, np.ndarray],
        ],
        dict[str, np.ndarray],
    ],
    output_specs: Sequence[tuple[str, str, str]],
    vertical_dim: str | None,
    half_level_dim: str | None,
    axis: int,
    chunks: Any,
    n_fields: int,
    operator: str,
    history_op: str,
    resolved_constants: Any,
    num_threads: int | None,
    keep_attrs: bool,
    budget: ResourceBudget | None,
    min_nlev: int = 2,
    primary_is_half: bool = False,
    input_units: Mapping[str, str | None] | None = None,
) -> dict[str, Any]:
    return run_multi_field_column_op(
        primary,
        full_items=full_items,
        half_items=half_items,
        sfc_items=sfc_items,
        ref_profiles=ref_profiles,
        pass_refs=True,
        kernel=kernel,
        output_specs=output_specs,
        field_attrs=_GWD_FIELD_ATTRS,
        vertical_dim=vertical_dim,
        half_level_dim=half_level_dim,
        axis=axis,
        chunks=chunks,
        n_fields=n_fields,
        operator=operator,
        history_op=history_op,
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        min_nlev=min_nlev,
        primary_is_half=primary_is_half,
        input_units=input_units,
    )


def _normalize_pos_opt_float(value: float | None, name: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise TypeError(
            f"{name} must be a real float or None, got {type(value).__name__!r}"
        )
    f = float(value)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {f}")
    return f


def compute_gwd_levels_from_pressure(
    p_ref: Any,
    *,
    pvah: Any = None,
    pvbh: Any = None,
    gwd_constants: GravityWaveConstantsLike = None,
) -> GwdLevels:
    """Compute 0-based ``GwdLevels`` from a top-down reference pressure profile ``p_ref`` [Pa]."""
    p_ref, _ = convert_to_si(p_ref, "pressure", name="p_ref")
    arr = np.asarray(_extract_eager_array(p_ref), dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"p_ref must be 1D, got shape {arr.shape!r}")
    if arr.size < 1:
        raise ValueError(f"p_ref must have at least 1 level, got {arr.size}")

    pvah_arr: np.ndarray | None = None
    pvbh_arr: np.ndarray | None = None
    if (pvah is None) != (pvbh is None):
        raise ValueError("pvah and pvbh must both be provided or omitted")
    if pvah is not None and pvbh is not None:
        pvah_arr = np.ascontiguousarray(_extract_eager_array(pvah), dtype=np.float64)
        pvbh_arr = np.ascontiguousarray(_extract_eager_array(pvbh), dtype=np.float64)
        if pvah_arr.ndim != 1 or pvbh_arr.ndim != 1:
            raise ValueError("pvah and pvbh must be 1D arrays")

    resolved_gwd = coerce_gravity_wave_constants(gwd_constants)
    native_fn = load_native_fn("physics_compute_gwd_levels_from_pressure")
    return native_fn(
        np.ascontiguousarray(arr, dtype=np.float64),
        pvah=pvah_arr,
        pvbh=pvbh_arr,
        gwd_constants=resolved_gwd,
    )


def diagnose_sso_setup(
    t: Any,
    u: Any,
    v: Any,
    p: Any,
    p_h: Any,
    geom: Any,
    phstd: Any,
    pgamma: Any,
    ptheta: Any,
    psig: Any = None,
    *,
    ld_gwd: Any = None,
    levels: GwdLevelsLike = None,
    vertical_dim: str | None = None,
    half_level_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    constants: ThermodynamicConstantsLike = None,
    gwd_constants: GravityWaveConstantsLike = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> dict[str, Any]:
    """Diagnose CY49R1 ``GWSETUP`` subgrid-scale orographic basic-state and blocking parameters."""
    resolved_constants = coerce_constants(constants)
    resolved_gwd = coerce_gravity_wave_constants(gwd_constants)
    resolved_levels = coerce_gwd_levels(levels)
    native_fn = load_native_fn("physics_diagnose_sso_setup")

    return _run_gwd_column_op(
        t,
        full_items=[
            ("t", t, "float"),
            ("u", u, "float"),
            ("v", v, "float"),
            ("p", p, "float"),
            ("geom", geom, "float"),
        ],
        half_items=[("p_h", p_h, "float")],
        sfc_items=[
            ("phstd", phstd, "float"),
            ("pgamma", pgamma, "float"),
            ("ptheta", ptheta, "float"),
            ("psig", psig, "float"),
            ("ld_gwd", ld_gwd, "bool"),
        ],
        kernel=lambda full, half, sfc, _refs: native_fn(
            full["t"],
            full["u"],
            full["v"],
            full["p"],
            half["p_h"],
            full["geom"],
            sfc["phstd"],
            sfc["pgamma"],
            sfc["ptheta"],
            sfc.get("psig"),
            ld_gwd=sfc.get("ld_gwd"),
            levels=resolved_levels,
            constants=resolved_constants,
            gwd_constants=resolved_gwd,
        ),
        output_specs=[
            ("kkcrith", "sfc", "u32"),
            ("kcrit", "sfc", "u32"),
            ("kkenvh", "sfc", "u32"),
            ("kknu", "sfc", "u32"),
            ("kknu2", "sfc", "u32"),
            ("rho", "half", "float"),
            ("ri", "half", "float"),
            ("stab", "half", "float"),
            ("tau", "half", "float"),
            ("vph", "half", "float"),
            ("psi", "half", "float"),
            ("zdep", "full", "float"),
            ("ulow", "sfc", "float"),
            ("vlow", "sfc", "float"),
            ("nu", "sfc", "float"),
            ("d1", "sfc", "float"),
            ("d2", "sfc", "float"),
            ("dmod", "sfc", "float"),
            ("gamma_eff", "sfc", "float"),
        ],
        vertical_dim=vertical_dim,
        half_level_dim=half_level_dim,
        axis=axis,
        chunks=chunks,
        n_fields=12,
        operator="diagnose_sso_setup",
        history_op=_format_gwd_history("fullpos diagnose_sso_setup", resolved_gwd),
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        min_nlev=3,
        input_units={
            "t": "temperature",
            "u": "wind_speed",
            "v": "wind_speed",
            "p": "pressure",
            "p_h": "pressure",
            "geom": "geopotential",
            "phstd": "height",
            "pgamma": "dimensionless",
            "ptheta": "angle",
        },
    )


def diagnose_sso_profile(
    p_h: Any,
    rho: Any,
    stab: Any,
    vph: Any,
    ri: Any,
    tau_init: Any,
    dmod: Any,
    psig: Any,
    phstd: Any,
    kkcrith: Any,
    kcrit: Any,
    kkenvh: Any,
    kknu: Any,
    kknu2: Any,
    *,
    ld_gwd: Any = None,
    vertical_dim: str | None = None,
    half_level_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    gwd_constants: GravityWaveConstantsLike = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> dict[str, Any]:
    """Diagnose CY49R1 ``GWPROFIL`` gravity-wave vertical stress profile."""
    resolved_gwd = coerce_gravity_wave_constants(gwd_constants)
    native_fn = load_native_fn("physics_diagnose_sso_profile")

    return _run_gwd_column_op(
        p_h,
        full_items=[],
        half_items=[
            ("p_h", p_h, "float"),
            ("rho", rho, "float"),
            ("stab", stab, "float"),
            ("vph", vph, "float"),
            ("ri", ri, "float"),
            ("tau_init", tau_init, "float"),
        ],
        sfc_items=[
            ("dmod", dmod, "float"),
            ("psig", psig, "float"),
            ("phstd", phstd, "float"),
            ("kkcrith", kkcrith, "u32"),
            ("kcrit", kcrit, "u32"),
            ("kkenvh", kkenvh, "u32"),
            ("kknu", kknu, "u32"),
            ("kknu2", kknu2, "u32"),
            ("ld_gwd", ld_gwd, "bool"),
        ],
        kernel=lambda _full, half, sfc, _refs: native_fn(
            half["p_h"],
            half["rho"],
            half["stab"],
            half["vph"],
            half["ri"],
            half["tau_init"],
            sfc["dmod"],
            sfc["psig"],
            sfc["phstd"],
            sfc["kkcrith"],
            sfc["kcrit"],
            sfc["kkenvh"],
            sfc["kknu"],
            sfc["kknu2"],
            ld_gwd=sfc.get("ld_gwd"),
            gwd_constants=resolved_gwd,
        ),
        output_specs=[("tau", "half", "float")],
        vertical_dim=vertical_dim,
        half_level_dim=half_level_dim,
        axis=axis,
        chunks=chunks,
        n_fields=7,
        operator="diagnose_sso_profile",
        history_op=_format_gwd_history("fullpos diagnose_sso_profile", resolved_gwd),
        resolved_constants=None,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        min_nlev=3,
        primary_is_half=True,
        input_units={
            "p_h": "pressure",
            "rho": "density",
            "vph": "wind_speed",
            "ri": "dimensionless",
            "phstd": "height",
        },
    )


def _is_nan_dim_len(val: Any) -> bool:
    return isinstance(val, float) and math.isnan(val)


def _validate_half_level_len(p_h: Any, h_vdim: str, full_len: Any) -> None:
    ph_len = p_h.sizes[h_vdim]
    if _is_nan_dim_len(full_len) or _is_nan_dim_len(ph_len):
        return
    if int(ph_len) != int(full_len) + 1:
        raise ValueError(
            f"p_h half-level length {int(ph_len)} must equal p vertical length + 1 ({int(full_len) + 1})"
        )


def _resolve_half_vdim(
    p_h: Any,
    half_level_dim: str | None,
    *,
    p_shape: tuple[Any, ...],
    v_axis: int | None,
) -> str:
    """Resolve the half-level vertical dimension name on ``p_h``."""
    if half_level_dim is not None:
        if half_level_dim not in p_h.dims:
            raise ValueError(
                f"half_level_dim {half_level_dim!r} not found in p_h dims {p_h.dims!r}"
            )
        return half_level_dim
    cand = next((str(d) for d in _HALF_DIM_CANDIDATES if d in p_h.dims), None)
    if cand is not None:
        return cand
    try:
        return detect_vertical_dim(
            p_h, None, allow_height_dims=True, allow_single_dim=True
        )
    except ValueError as exc:
        if (
            p_h.ndim == len(p_shape)
            and v_axis is not None
            and not _is_nan_dim_len(p_shape[v_axis])
            and not _is_nan_dim_len(p_h.sizes[p_h.dims[v_axis]])
            and int(p_h.sizes[p_h.dims[v_axis]]) == int(p_shape[v_axis]) + 1
        ):
            return str(p_h.dims[v_axis])
        raise ValueError(
            f"could not infer half_level_dim from p_h dims {p_h.dims!r}"
        ) from exc


def _broadcast_1d_half_to_full(
    p_h: Any,
    p_da: Any,
    *,
    h_vdim: str,
    full_vdim: str,
    v_axis: int,
) -> Any:
    """Broadcast a 1D half-level ``DataArray`` across the spatial dimensions of ``p_da``."""
    xr_mod = import_xarray()
    drop_coords = [k for k, v in p_h.coords.items() if h_vdim not in v.dims]
    p_h_clean = p_h.drop_vars(drop_coords) if drop_coords else p_h
    spatial_tmpl = p_da.isel({full_vdim: 0}, drop=True)
    _, bcast = xr_mod.broadcast(spatial_tmpl, p_h_clean)
    target_h_dims = tuple(
        h_vdim if i == v_axis else str(d) for i, d in enumerate(p_da.dims)
    )
    return bcast.transpose(*target_h_dims)


def _resolve_full_primary_from_half(
    p_h: Any,
    p: Any,
    *,
    vertical_dim: str | None,
    half_level_dim: str | None,
    axis: int,
) -> tuple[Any, str | None, Any, str | None, int]:
    if is_dataset(p_h) or is_dataset(p):
        raise TypeError(
            "diagnose_sso_drag expects an array or xarray.DataArray, not Dataset"
        )
    if not is_dataarray(p_h):
        return p, vertical_dim, p_h, half_level_dim, axis
    if is_dataarray(p):
        h_vdim = _resolve_half_vdim(
            p_h, half_level_dim, p_shape=tuple(p.shape), v_axis=None
        )
        if p_h.ndim == 1 and p.ndim > 1:
            p_vdim = detect_vertical_dim(
                p, vertical_dim, allow_height_dims=True, allow_single_dim=True
            )
            p_spatial_dims = {str(d) for d in p.dims if str(d) != p_vdim}
            if h_vdim in p_spatial_dims:
                raise ValueError(
                    f"half_level_dim {h_vdim!r} collides with p spatial dims {p.dims!r}"
                )
            p_v_axis = p.dims.index(p_vdim)
            _validate_half_level_len(p_h, h_vdim, p.sizes[p_vdim])
            return (
                p,
                p_vdim,
                _broadcast_1d_half_to_full(
                    p_h, p, h_vdim=h_vdim, full_vdim=p_vdim, v_axis=p_v_axis
                ),
                h_vdim,
                axis,
            )
        return p, vertical_dim, p_h, h_vdim, axis

    xr_mod = import_xarray()
    p_is_pint = is_pint_quantity(p)
    p_raw_mag = p.magnitude if p_is_pint else p
    p_is_dask = is_dask_array(p_raw_mag)
    p_obj = p if (p_is_pint or p_is_dask) else _extract_eager_array(p)
    p_shape = tuple(p_obj.shape)
    if not p_shape:
        raise ValueError("diagnose_sso_drag requires at least 1D input")
    if isinstance(axis, bool) or not isinstance(axis, (int, np.integer)):
        raise TypeError(f"axis must be an integer, got {type(axis).__name__!r}")
    axis_i = int(axis)
    v_axis = axis_i + len(p_shape) if axis_i < 0 else axis_i
    if not (0 <= v_axis < len(p_shape)):
        raise ValueError(
            f"axis {axis_i} is out of bounds for array of dimension {len(p_shape)}"
        )

    h_vdim = _resolve_half_vdim(p_h, half_level_dim, p_shape=p_shape, v_axis=v_axis)

    if p_h.ndim == len(p_shape):
        ph_axis = p_h.dims.index(h_vdim)
        _validate_half_level_len(p_h, h_vdim, p_shape[ph_axis])
        for ax, (ph_len, p_len) in enumerate(zip(p_h.shape, p_shape, strict=False)):
            if ax == ph_axis:
                continue
            if (
                not _is_nan_dim_len(p_len)
                and not _is_nan_dim_len(ph_len)
                and int(ph_len) != int(p_len)
            ):
                raise ValueError(
                    f"p shape {p_shape!r} does not match p_h spatial shape {tuple(p_h.shape)!r} on axis {ax}"
                )
        has_unknown_spatial = p_is_dask and any(
            ax != ph_axis and _is_nan_dim_len(s) for ax, s in enumerate(p_shape)
        )
        if has_unknown_spatial or (p_is_dask and _is_nan_dim_len(p_shape[ph_axis])):
            raw_ph = p_h.data if is_dask_array(p_h.data) else _extract_eager_array(p_h)
            return p_obj, vertical_dim, raw_ph, half_level_dim, ph_axis
        ph_spatial_dims = {str(d) for d in p_h.dims if str(d) != h_vdim}
        if vertical_dim is not None:
            if vertical_dim in ph_spatial_dims:
                raise ValueError(
                    f"vertical_dim {vertical_dim!r} collides with p_h spatial dims {p_h.dims!r}"
                )
            full_vdim = vertical_dim
        else:
            used_dims = ph_spatial_dims | {h_vdim}
            full_vdim = next(
                (cand for cand in ("level", "full_level") if cand not in used_dims),
                "",
            )
            if not full_vdim:
                idx = 0
                while f"full_level_{idx}" in used_dims:
                    idx += 1
                full_vdim = f"full_level_{idx}"
        full_dims = tuple(full_vdim if str(d) == h_vdim else str(d) for d in p_h.dims)
        full_dim_set = set(full_dims)
        coords = {
            str(k): v
            for k, v in p_h.coords.items()
            if h_vdim not in v.dims
            and not (str(k) in full_dim_set and str(k) not in v.dims)
        }
        return (
            xr_mod.DataArray(p_obj, dims=full_dims, coords=coords),
            full_vdim,
            p_h,
            h_vdim,
            axis,
        )

    if p_h.ndim == 1 and len(p_shape) > 1:
        _validate_half_level_len(p_h, h_vdim, p_shape[v_axis])
        if p_is_dask and any(
            ax != v_axis and _is_nan_dim_len(s) for ax, s in enumerate(p_shape)
        ):
            raise ValueError(
                "cannot broadcast 1D DataArray p_h to Dask array p with unknown (NaN) spatial chunk sizes; call compute_chunk_sizes() first or pass matching-ndim p_h"
            )
        full_vdim = (
            vertical_dim
            if vertical_dim is not None
            else ("level" if h_vdim != "level" else "full_level")
        )
        forbidden = {full_vdim, h_vdim}
        sp_dims: list[str] = []
        idx = 0
        while len(sp_dims) < len(p_shape) - 1:
            cand = f"dim_{idx}"
            idx += 1
            if cand not in forbidden:
                sp_dims.append(cand)
        sp_iter = iter(sp_dims)
        full_dims = tuple(
            full_vdim if i == v_axis else next(sp_iter) for i in range(len(p_shape))
        )
        full_dim_set = set(full_dims)
        coords = {
            str(k): v
            for k, v in p_h.coords.items()
            if h_vdim not in v.dims
            and not (str(k) in full_dim_set and str(k) not in v.dims)
        }
        p_da = xr_mod.DataArray(p_obj, dims=full_dims, coords=coords)
        eff_p_h = _broadcast_1d_half_to_full(
            p_h, p_da, h_vdim=h_vdim, full_vdim=full_vdim, v_axis=v_axis
        )
        return p_da, full_vdim, eff_p_h, h_vdim, axis

    raise ValueError(
        f"p_h ndim ({p_h.ndim}) must match p ndim ({len(p_shape)}) or be 1D"
    )


def diagnose_sso_drag(
    p_h: Any,
    p: Any,
    geom: Any,
    t: Any,
    u: Any,
    v: Any,
    phstd: Any,
    pgamma: Any,
    ptheta: Any,
    psig: Any,
    *,
    levels: GwdLevelsLike = None,
    vertical_dim: str | None = None,
    half_level_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    constants: ThermodynamicConstantsLike = None,
    gwd_constants: GravityWaveConstantsLike = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> dict[str, Any]:
    """Diagnose CY49R1 ``GWDRAG`` subgrid-scale orographic gravity-wave drag and blocking."""
    primary_full, eff_vdim, eff_p_h, eff_h_vdim, eff_axis = (
        _resolve_full_primary_from_half(
            p_h, p, vertical_dim=vertical_dim, half_level_dim=half_level_dim, axis=axis
        )
    )
    resolved_constants = coerce_constants(constants)
    resolved_gwd = coerce_gravity_wave_constants(gwd_constants)
    resolved_levels = coerce_gwd_levels(levels)
    native_fn = load_native_fn("physics_diagnose_sso_drag")

    return _run_gwd_column_op(
        primary_full,
        full_items=[
            ("p", primary_full, "float"),
            ("geom", geom, "float"),
            ("t", t, "float"),
            ("u", u, "float"),
            ("v", v, "float"),
        ],
        half_items=[("p_h", eff_p_h, "float")],
        sfc_items=[
            ("phstd", phstd, "float"),
            ("pgamma", pgamma, "float"),
            ("ptheta", ptheta, "float"),
            ("psig", psig, "float"),
        ],
        kernel=lambda full, half, sfc, _refs: native_fn(
            half["p_h"],
            full["p"],
            full["geom"],
            full["t"],
            full["u"],
            full["v"],
            sfc["phstd"],
            sfc["pgamma"],
            sfc["ptheta"],
            sfc["psig"],
            levels=resolved_levels,
            constants=resolved_constants,
            gwd_constants=resolved_gwd,
        ),
        output_specs=[
            ("soteu", "full", "float"),
            ("sotev", "full", "float"),
            ("sobeta", "full", "float"),
            ("tau", "half", "float"),
            ("kkenvh", "sfc", "u32"),
            ("kkcrith", "sfc", "u32"),
            ("kcrit", "sfc", "u32"),
            ("ldgwd", "sfc", "bool"),
        ],
        vertical_dim=eff_vdim,
        half_level_dim=eff_h_vdim,
        axis=eff_axis,
        chunks=chunks,
        n_fields=10,
        operator="diagnose_sso_drag",
        history_op=_format_gwd_history("fullpos diagnose_sso_drag", resolved_gwd),
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        min_nlev=3,
        input_units={
            "p": "pressure",
            "p_h": "pressure",
            "geom": "geopotential",
            "t": "temperature",
            "u": "wind_speed",
            "v": "wind_speed",
            "phstd": "height",
            "pgamma": "dimensionless",
            "ptheta": "angle",
        },
    )


def diagnose_spectral_gwd(
    t: Any,
    u: Any,
    v: Any,
    p: Any,
    p_h: Any,
    geom: Any,
    lat: Any,
    gaw: Any,
    *,
    precip: Any = None,
    stpreh: Any = None,
    stphi: Any = None,
    sttem: Any = None,
    levels: GwdLevelsLike = None,
    klaunch: int | None = None,
    ptstep: float | None = None,
    vertical_dim: str | None = None,
    half_level_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    constants: ThermodynamicConstantsLike = None,
    gwd_constants: GravityWaveConstantsLike = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> dict[str, Any]:
    """Diagnose CY49R1 ``GWDRAG_WMS`` operational 32-bin spectral non-orographic gravity-wave drag."""
    kl_val = _normalize_nonneg_opt_int(klaunch, "klaunch")
    if kl_val is not None and kl_val >= 3:
        raise ValueError(f"klaunch must be in 0..3, got {kl_val}")
    dt_val = _normalize_pos_opt_float(ptstep, "ptstep")
    std_present = [stpreh is not None, stphi is not None, sttem is not None]
    if any(std_present) and not all(std_present):
        raise ValueError("stpreh, stphi, and sttem must all be provided or omitted")

    resolved_constants = coerce_constants(constants)
    _validate_spectral_gwd_config(gwd_constants)
    resolved_gwd = coerce_gravity_wave_constants(gwd_constants)
    resolved_levels = coerce_gwd_levels(levels)
    native_fn = load_native_fn("physics_diagnose_spectral_gwd")

    return _run_gwd_column_op(
        t,
        full_items=[
            ("t", t, "float"),
            ("u", u, "float"),
            ("v", v, "float"),
            ("p", p, "float"),
            ("geom", geom, "float"),
        ],
        half_items=[("p_h", p_h, "float")],
        sfc_items=[
            ("lat", lat, "float"),
            ("gaw", gaw, "float"),
            ("precip", precip, "float"),
        ],
        ref_profiles=[
            ("stpreh", stpreh, 1),
            ("stphi", stphi, 0),
            ("sttem", sttem, 0),
        ],
        kernel=lambda full, half, sfc, refs: native_fn(
            full["t"],
            full["u"],
            full["v"],
            full["p"],
            half["p_h"],
            full["geom"],
            sfc["lat"],
            sfc["gaw"],
            precip=sfc.get("precip"),
            stpreh=refs.get("stpreh"),
            stphi=refs.get("stphi"),
            sttem=refs.get("sttem"),
            levels=resolved_levels,
            klaunch=kl_val,
            ptstep=dt_val,
            constants=resolved_constants,
            gwd_constants=resolved_gwd,
        ),
        output_specs=[
            ("tenu", "full", "float"),
            ("tenv", "full", "float"),
            ("flux_u", "half", "float"),
            ("flux_v", "half", "float"),
        ],
        vertical_dim=vertical_dim,
        half_level_dim=half_level_dim,
        axis=axis,
        chunks=chunks,
        n_fields=10,
        operator="diagnose_spectral_gwd",
        history_op=_format_gwd_history("fullpos diagnose_spectral_gwd", resolved_gwd),
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        min_nlev=2,
        input_units={
            "t": "temperature",
            "u": "wind_speed",
            "v": "wind_speed",
            "p": "pressure",
            "p_h": "pressure",
            "geom": "geopotential",
            "lat": "angle",
            "precip": "moisture_flux",
            "stpreh": "pressure",
            "stphi": "geopotential",
            "sttem": "temperature",
        },
    )


def diagnose_spectral_gwd_simplified(
    t: Any,
    u: Any,
    v: Any,
    p: Any,
    p_h: Any,
    geom: Any,
    lat: Any,
    gaw: Any,
    *,
    levels: GwdLevelsLike = None,
    ptstep: float | None = None,
    vertical_dim: str | None = None,
    half_level_dim: str | None = None,
    axis: int = -1,
    chunks: Any = None,
    constants: ThermodynamicConstantsLike = None,
    gwd_constants: GravityWaveConstantsLike = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
) -> dict[str, Any]:
    """Diagnose CY49R1 ``GWDRAG_WMSS`` simplified 20-bin spectral non-orographic gravity-wave drag."""
    dt_val = _normalize_pos_opt_float(ptstep, "ptstep")
    resolved_constants = coerce_constants(constants)
    _validate_spectral_gwd_config(gwd_constants)
    resolved_gwd = coerce_gravity_wave_constants(gwd_constants)
    resolved_levels = coerce_gwd_levels(levels)
    native_fn = load_native_fn("physics_diagnose_spectral_gwd_simplified")

    return _run_gwd_column_op(
        t,
        full_items=[
            ("t", t, "float"),
            ("u", u, "float"),
            ("v", v, "float"),
            ("p", p, "float"),
            ("geom", geom, "float"),
        ],
        half_items=[("p_h", p_h, "float")],
        sfc_items=[("lat", lat, "float"), ("gaw", gaw, "float")],
        kernel=lambda full, half, sfc, _refs: native_fn(
            full["t"],
            full["u"],
            full["v"],
            full["p"],
            half["p_h"],
            full["geom"],
            sfc["lat"],
            sfc["gaw"],
            levels=resolved_levels,
            ptstep=dt_val,
            constants=resolved_constants,
            gwd_constants=resolved_gwd,
        ),
        output_specs=[
            ("tenu", "full", "float"),
            ("tenv", "full", "float"),
            ("flux_u", "half", "float"),
            ("flux_v", "half", "float"),
        ],
        vertical_dim=vertical_dim,
        half_level_dim=half_level_dim,
        axis=axis,
        chunks=chunks,
        n_fields=10,
        operator="diagnose_spectral_gwd_simplified",
        history_op=_format_gwd_history(
            "fullpos diagnose_spectral_gwd_simplified", resolved_gwd
        ),
        resolved_constants=resolved_constants,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=budget,
        min_nlev=2,
        input_units={
            "t": "temperature",
            "u": "wind_speed",
            "v": "wind_speed",
            "p": "pressure",
            "p_h": "pressure",
            "geom": "geopotential",
            "lat": "angle",
        },
    )


class _GravityWaveDataArrayMixin:
    """Gravity-wave drag ``.fp`` methods for ``xarray.DataArray``."""

    __slots__ = ()
    _obj: Any
    _call_physics: Callable[..., Any]

    def diagnose_sso_setup(
        self,
        u: Any,
        v: Any,
        p: Any,
        p_h: Any,
        geom: Any,
        phstd: Any,
        pgamma: Any,
        ptheta: Any,
        psig: Any = None,
        *,
        ld_gwd: Any = None,
        levels: GwdLevelsLike = None,
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        constants: ThermodynamicConstantsLike = None,
        gwd_constants: GravityWaveConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose CY49R1 ``GWSETUP`` SSO parameters via :func:`fullpos.physics.diagnose_sso_setup`."""
        return self._call_physics(
            "diagnose_sso_setup",
            self._obj,
            u,
            v,
            p,
            p_h,
            geom,
            phstd,
            pgamma,
            ptheta,
            psig=psig,
            ld_gwd=ld_gwd,
            levels=levels,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            constants=constants,
            gwd_constants=gwd_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_sso_profile(
        self,
        rho: Any,
        stab: Any,
        vph: Any,
        ri: Any,
        tau_init: Any,
        dmod: Any,
        psig: Any,
        phstd: Any,
        kkcrith: Any,
        kcrit: Any,
        kkenvh: Any,
        kknu: Any,
        kknu2: Any,
        *,
        ld_gwd: Any = None,
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        gwd_constants: GravityWaveConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose CY49R1 ``GWPROFIL`` SSO stress profile via :func:`fullpos.physics.diagnose_sso_profile`."""
        return self._call_physics(
            "diagnose_sso_profile",
            self._obj,
            rho,
            stab,
            vph,
            ri,
            tau_init,
            dmod,
            psig,
            phstd,
            kkcrith,
            kcrit,
            kkenvh,
            kknu,
            kknu2,
            ld_gwd=ld_gwd,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            gwd_constants=gwd_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_sso_drag(
        self,
        p: Any,
        geom: Any,
        t: Any,
        u: Any,
        v: Any,
        phstd: Any,
        pgamma: Any,
        ptheta: Any,
        psig: Any,
        *,
        levels: GwdLevelsLike = None,
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        constants: ThermodynamicConstantsLike = None,
        gwd_constants: GravityWaveConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose CY49R1 ``GWDRAG`` SSO drag tendencies via :func:`fullpos.physics.diagnose_sso_drag`."""
        return self._call_physics(
            "diagnose_sso_drag",
            self._obj,
            p,
            geom,
            t,
            u,
            v,
            phstd,
            pgamma,
            ptheta,
            psig,
            levels=levels,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            constants=constants,
            gwd_constants=gwd_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_spectral_gwd(
        self,
        u: Any,
        v: Any,
        p: Any,
        p_h: Any,
        geom: Any,
        lat: Any,
        gaw: Any,
        *,
        precip: Any = None,
        stpreh: Any = None,
        stphi: Any = None,
        sttem: Any = None,
        levels: GwdLevelsLike = None,
        klaunch: int | None = None,
        ptstep: float | None = None,
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        constants: ThermodynamicConstantsLike = None,
        gwd_constants: GravityWaveConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose CY49R1 ``GWDRAG_WMS`` spectral GWD via :func:`fullpos.physics.diagnose_spectral_gwd`."""
        return self._call_physics(
            "diagnose_spectral_gwd",
            self._obj,
            u,
            v,
            p,
            p_h,
            geom,
            lat,
            gaw,
            precip=precip,
            stpreh=stpreh,
            stphi=stphi,
            sttem=sttem,
            levels=levels,
            klaunch=klaunch,
            ptstep=ptstep,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            constants=constants,
            gwd_constants=gwd_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_spectral_gwd_simplified(
        self,
        u: Any,
        v: Any,
        p: Any,
        p_h: Any,
        geom: Any,
        lat: Any,
        gaw: Any,
        *,
        levels: GwdLevelsLike = None,
        ptstep: float | None = None,
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        constants: ThermodynamicConstantsLike = None,
        gwd_constants: GravityWaveConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose CY49R1 ``GWDRAG_WMSS`` simplified spectral GWD via :func:`fullpos.physics.diagnose_spectral_gwd_simplified`."""
        return self._call_physics(
            "diagnose_spectral_gwd_simplified",
            self._obj,
            u,
            v,
            p,
            p_h,
            geom,
            lat,
            gaw,
            levels=levels,
            ptstep=ptstep,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            constants=constants,
            gwd_constants=gwd_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )


class _GravityWaveDatasetMixin:
    """Gravity-wave drag ``.fp`` methods for ``xarray.Dataset``."""

    __slots__ = ()
    _obj: Any
    _call_physics: Callable[..., Any]
    _resolve_ds: Callable[..., list[Any]]
    _resolve_opt_ds: Callable[..., Any]

    def diagnose_sso_setup(
        self,
        *,
        t: Any = None,
        u: Any = None,
        v: Any = None,
        p: Any = None,
        p_h: Any = None,
        geom: Any = None,
        phstd: Any = None,
        pgamma: Any = None,
        ptheta: Any = None,
        psig: Any = None,
        ld_gwd: Any = None,
        levels: GwdLevelsLike = None,
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        constants: ThermodynamicConstantsLike = None,
        gwd_constants: GravityWaveConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose CY49R1 ``GWSETUP`` SSO parameters from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (t, ("t", "temperature", "temp"), "t"),
                (u, ("u",), "u"),
                (v, ("v",), "v"),
                (p, ("p", "pressure", "pres"), "p"),
                (p_h, ("p_h", "p_half", "paph", "half_pressure"), "p_h"),
                (geom, ("geom", "geof", "geopotential"), "geom"),
                (phstd, ("phstd", "hstd", "sdor"), "phstd"),
                (pgamma, ("pgamma", "gamma", "anisor"), "pgamma"),
                (ptheta, ("ptheta", "theta", "slor"), "ptheta"),
            )
        )
        return self._call_physics(
            "diagnose_sso_setup",
            *req,
            psig=self._resolve_opt_ds(psig, "psig"),
            ld_gwd=self._resolve_opt_ds(ld_gwd, "ld_gwd"),
            levels=levels,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            constants=constants,
            gwd_constants=gwd_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_sso_profile(
        self,
        *,
        p_h: Any = None,
        rho: Any = None,
        stab: Any = None,
        vph: Any = None,
        ri: Any = None,
        tau_init: Any = None,
        dmod: Any = None,
        psig: Any = None,
        phstd: Any = None,
        kkcrith: Any = None,
        kcrit: Any = None,
        kkenvh: Any = None,
        kknu: Any = None,
        kknu2: Any = None,
        ld_gwd: Any = None,
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        gwd_constants: GravityWaveConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose CY49R1 ``GWPROFIL`` SSO stress profile from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (p_h, ("p_h", "p_half", "paph", "half_pressure"), "p_h"),
                (rho, ("rho",), "rho"),
                (stab, ("stab",), "stab"),
                (vph, ("vph",), "vph"),
                (ri, ("ri",), "ri"),
                (tau_init, ("tau_init", "tau"), "tau_init"),
                (dmod, ("dmod",), "dmod"),
                (psig, ("psig", "sig", "isor"), "psig"),
                (phstd, ("phstd", "hstd", "sdor"), "phstd"),
                (kkcrith, ("kkcrith",), "kkcrith"),
                (kcrit, ("kcrit",), "kcrit"),
                (kkenvh, ("kkenvh",), "kkenvh"),
                (kknu, ("kknu",), "kknu"),
                (kknu2, ("kknu2",), "kknu2"),
            )
        )
        return self._call_physics(
            "diagnose_sso_profile",
            *req,
            ld_gwd=self._resolve_opt_ds(ld_gwd, "ld_gwd"),
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            gwd_constants=gwd_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_sso_drag(
        self,
        *,
        p_h: Any = None,
        p: Any = None,
        geom: Any = None,
        t: Any = None,
        u: Any = None,
        v: Any = None,
        phstd: Any = None,
        pgamma: Any = None,
        ptheta: Any = None,
        psig: Any = None,
        levels: GwdLevelsLike = None,
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        constants: ThermodynamicConstantsLike = None,
        gwd_constants: GravityWaveConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose CY49R1 ``GWDRAG`` SSO drag tendencies from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (p_h, ("p_h", "p_half", "paph", "half_pressure"), "p_h"),
                (p, ("p", "pressure", "pres"), "p"),
                (geom, ("geom", "geof", "geopotential"), "geom"),
                (t, ("t", "temperature", "temp"), "t"),
                (u, ("u",), "u"),
                (v, ("v",), "v"),
                (phstd, ("phstd", "hstd", "sdor"), "phstd"),
                (pgamma, ("pgamma", "gamma", "anisor"), "pgamma"),
                (ptheta, ("ptheta", "theta", "slor"), "ptheta"),
                (psig, ("psig", "sig", "isor"), "psig"),
            )
        )
        return self._call_physics(
            "diagnose_sso_drag",
            *req,
            levels=levels,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            constants=constants,
            gwd_constants=gwd_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_spectral_gwd(
        self,
        *,
        t: Any = None,
        u: Any = None,
        v: Any = None,
        p: Any = None,
        p_h: Any = None,
        geom: Any = None,
        lat: Any = None,
        gaw: Any = None,
        precip: Any = None,
        stpreh: Any = None,
        stphi: Any = None,
        sttem: Any = None,
        levels: GwdLevelsLike = None,
        klaunch: int | None = None,
        ptstep: float | None = None,
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        constants: ThermodynamicConstantsLike = None,
        gwd_constants: GravityWaveConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose CY49R1 ``GWDRAG_WMS`` spectral GWD from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (t, ("t", "temperature", "temp"), "t"),
                (u, ("u",), "u"),
                (v, ("v",), "v"),
                (p, ("p", "pressure", "pres"), "p"),
                (p_h, ("p_h", "p_half", "paph", "half_pressure"), "p_h"),
                (geom, ("geom", "geof", "geopotential"), "geom"),
                (lat, ("lat", "lat_rad", "latitude"), "lat"),
                (gaw, ("gaw", "pgaw", "gaussian_weights"), "gaw"),
            )
        )
        return self._call_physics(
            "diagnose_spectral_gwd",
            *req,
            precip=self._resolve_opt_ds(precip, "precip"),
            stpreh=self._resolve_opt_ds(stpreh, "stpreh"),
            stphi=self._resolve_opt_ds(stphi, "stphi"),
            sttem=self._resolve_opt_ds(sttem, "sttem"),
            levels=levels,
            klaunch=klaunch,
            ptstep=ptstep,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            constants=constants,
            gwd_constants=gwd_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )

    def diagnose_spectral_gwd_simplified(
        self,
        *,
        t: Any = None,
        u: Any = None,
        v: Any = None,
        p: Any = None,
        p_h: Any = None,
        geom: Any = None,
        lat: Any = None,
        gaw: Any = None,
        levels: GwdLevelsLike = None,
        ptstep: float | None = None,
        vertical_dim: str | None = None,
        half_level_dim: str | None = None,
        axis: int = -1,
        chunks: Any = None,
        constants: ThermodynamicConstantsLike = None,
        gwd_constants: GravityWaveConstantsLike = None,
        max_mem: int | float | str | None = None,
        clamp_low_ram: bool | None = None,
        num_threads: int | None = None,
        keep_attrs: bool = True,
    ) -> dict[str, Any]:
        """Diagnose CY49R1 ``GWDRAG_WMSS`` simplified spectral GWD from variables in this ``Dataset``."""
        req = self._resolve_ds(
            (
                (t, ("t", "temperature", "temp"), "t"),
                (u, ("u",), "u"),
                (v, ("v",), "v"),
                (p, ("p", "pressure", "pres"), "p"),
                (p_h, ("p_h", "p_half", "paph", "half_pressure"), "p_h"),
                (geom, ("geom", "geof", "geopotential"), "geom"),
                (lat, ("lat", "lat_rad", "latitude"), "lat"),
                (gaw, ("gaw", "pgaw", "gaussian_weights"), "gaw"),
            )
        )
        return self._call_physics(
            "diagnose_spectral_gwd_simplified",
            *req,
            levels=levels,
            ptstep=ptstep,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            constants=constants,
            gwd_constants=gwd_constants,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
        )
