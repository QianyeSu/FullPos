"""Lazy, Dask-aware OpenIFS CY49R1 hybrid-level column dynamics diagnostics."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
import math
from typing import TYPE_CHECKING, Any, Union, overload

import numpy as np

from .._physics._column_batch import (
    _align_column_sfc, _apply_field_attrs, _dtype_from_kind,
    _extract_eager_column_sfc, _extract_sfc_flat, _plan_eager_leading_slabs,
    _raw_chunk_sizes, run_multi_field_column_op,
)
from .._physics._dispatch import (
    _extract_eager_array, _has_lazy_storage, _resolve_work_dtype,
    _stitch_target_into, _to_lazy_block_array,
)
from .._resource_budget import ResourceBudget, resource_budget, scoped_threads
from .._xarray_compat import import_xarray, is_dask_array, is_dataarray
from ..metadata import append_history
from ..native import load_native_fn
from ._common import normalize_surface_pressure_to_pa
from ._hybrid import _resolve_hybrid_coeffs_from_context
from ._shape_utils import shapes_equal
from ._stream_dispatch import resolve_leading_slab_chunks
from .constants import ThermodynamicConstantsLike, coerce_constants, format_history_with_constants

if TYPE_CHECKING:
    import xarray as xr

    from .._fullpos_rs import HybridDynamicsConstants as HybridDynamicsConstants
    from .._types import ArrayLike, ChunkMapping, NumpyArray

HybridDynamicsConstantsLike = Union["HybridDynamicsConstants", Mapping[str, Any], None]

__all__ = [
    "HybridDynamicsConstants", "HybridDynamicsConstantsLike",
    "StreamingColumnTracerAccumulator", "coerce_hybrid_dynamics_constants",
    "diagnose_geopotential_gradient", "diagnose_gpcty", "diagnose_gpgrgeo",
    "diagnose_gpgrp", "diagnose_gpgrxyb", "diagnose_gphpre_extended",
    "diagnose_gppwc", "diagnose_gptco3", "diagnose_pressure_gradient_force",
]

_HYBRID_DYN_FIELD_ATTRS: dict[str, dict[str, str]] = {
    "presh": {"units": "Pa", "long_name": "Half-level hydrostatic pressure"},
    "presf": {"units": "Pa", "long_name": "Full-level hydrostatic pressure"},
    "delp": {"units": "Pa", "long_name": "Layer pressure thickness"},
    "rdelp": {"units": "Pa-1", "long_name": "Reciprocal layer pressure thickness"},
    "lnpr": {"units": "1", "long_name": "Log-pressure layer thickness"},
    "alph": {"units": "1", "long_name": "Full-level log-pressure interpolation factor"},
    "rtgr": {"units": "Pa-1", "long_name": "Vertical pressure-gradient coupling factor"},
    "rpre": {"units": "Pa-1", "long_name": "Reciprocal lower half-level pressure"},
    "rpp": {"units": "Pa-2", "long_name": "Reciprocal half-level pressure product"},
    "coefd": {"units": "Pa-1", "long_name": "GPGRXYB delta derivative coefficient"},
    "lnprl_der": {"units": "m-1", "long_name": "Zonal derivative of layer log-pressure thickness"},
    "lnprm_der": {"units": "m-1", "long_name": "Meridional derivative of layer log-pressure thickness"},
    "coefa": {"units": "Pa-1", "long_name": "GPGRXYB alpha derivative coefficient"},
    "coefapl": {"units": "Pa-1", "long_name": "GPGRXYB pressure-gradient alpha coefficient"},
    "alphl_der": {"units": "m-1", "long_name": "Zonal derivative of alpha"},
    "alphm_der": {"units": "m-1", "long_name": "Meridional derivative of alpha"},
    "alphpll_der": {"units": "m-1", "long_name": "Zonal PGF alpha derivative"},
    "alphplm_der": {"units": "m-1", "long_name": "Meridional PGF alpha derivative"},
    "phihl": {"units": "m s-2", "long_name": "Half-level zonal geopotential gradient"},
    "phihm": {"units": "m s-2", "long_name": "Half-level meridional geopotential gradient"},
    "phifl": {"units": "m s-2", "long_name": "Full-level zonal geopotential gradient"},
    "phifm": {"units": "m s-2", "long_name": "Full-level meridional geopotential gradient"},
    "psgrtl": {"units": "m s-2", "long_name": "Zonal terrain-following pressure gradient force"},
    "psgrtm": {"units": "m s-2", "long_name": "Meridional terrain-following pressure gradient force"},
    "evel": {"units": "Pa s-1", "long_name": "Half-level hybrid vertical mass flux"},
    "vvel": {"units": "s-1", "long_name": "Full-level omega over pressure"},
    "omega": {"units": "Pa s-1", "long_name": "Full-level pressure vertical velocity"},
    "psdiv": {"units": "Pa s-1", "long_name": "Vertically integrated horizontal mass convergence"},
    "psdvbc": {"units": "Pa s-1", "long_name": "Boundary-corrected vertical mass convergence"},
    "divdp": {"units": "Pa s-1", "long_name": "Layer horizontal mass flux divergence"},
    "dps_dt": {"units": "Pa s-1", "long_name": "Surface pressure tendency"},
    "pwch": {"units": "kg m-2", "long_name": "Cumulative top-down column tracer mass"},
    "tco3": {"units": "kg m-2", "long_name": "Total column ozone or tracer mass"},
}


def __getattr__(name: str) -> Any:
    if name == "HybridDynamicsConstants":
        val = load_native_fn("HybridDynamicsConstants")
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def coerce_hybrid_dynamics_constants(
    hd_constants: HybridDynamicsConstantsLike,
) -> HybridDynamicsConstants | None:
    """Normalize ``hd_constants`` to a validated native bundle or ``None`` for defaults."""
    if hd_constants is None:
        return None
    cls = load_native_fn("HybridDynamicsConstants")
    if isinstance(hd_constants, cls):
        return None if hd_constants.is_default else hd_constants
    if isinstance(hd_constants, Mapping):
        resolved = cls.from_mapping(hd_constants)
        return None if resolved.is_default else resolved
    raise TypeError(
        "hd_constants must be a HybridDynamicsConstants instance, a mapping, or None; "
        f"got {type(hd_constants).__name__!r}"
    )


def _format_hd_history(
    base_op: str,
    resolved_constants: Any = None,
    resolved_hd: Any = None,
) -> str:
    entry = format_history_with_constants(base_op, resolved_constants)
    if resolved_hd is not None and not resolved_hd.is_default:
        ov = resolved_hd.overrides()
        if ov:
            items = ", ".join(f"{k}={v!r}" for k, v in ov.items())
            entry = f"{entry} hd_constants({items})"
    return entry


def _active_budget(
    max_mem: int | float | str | None,
    clamp_low_ram: bool | None,
) -> ResourceBudget | None:
    if max_mem is None and clamp_low_ram is None:
        return None
    return ResourceBudget(max_mem=max_mem, clamp_low_ram=clamp_low_ram)


def _resolve_hybrid_ab(
    primary: Any,
    *,
    ak: Any = None,
    bk: Any = None,
    hybrid_coefficients: Any = None,
    nlev: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if (ak is None) != (bk is None):
        raise ValueError("ak and bk must either both be provided or both be None")
    if ak is not None and bk is not None:
        ak_arr = np.ascontiguousarray(_extract_eager_array(ak), dtype=np.float64).reshape(-1)
        bk_arr = np.ascontiguousarray(_extract_eager_array(bk), dtype=np.float64).reshape(-1)
    else:
        resolved = _resolve_hybrid_coeffs_from_context(
            primary,
            hybrid_coefficients=hybrid_coefficients,
            expected_half_levels=(nlev + 1 if nlev is not None else None),
        )
        if resolved is None:
            raise ValueError(
                "hybrid coordinates require (ak, bk), hybrid_coefficients, or GRIB_pv metadata"
            )
        ak_arr = np.ascontiguousarray(resolved[0], dtype=np.float64).reshape(-1)
        bk_arr = np.ascontiguousarray(resolved[1], dtype=np.float64).reshape(-1)
    if ak_arr.ndim != 1 or ak_arr.shape != bk_arr.shape or ak_arr.size < 2:
        raise ValueError(
            f"ak {ak_arr.shape!r} and bk {bk_arr.shape!r} must be 1D with matching length >= 2"
        )
    if nlev is not None and ak_arr.size != nlev + 1:
        raise ValueError(
            f"expected hybrid coefficients of length nlev + 1 ({nlev + 1}), got {ak_arr.size}"
        )
    return ak_arr, bk_arr


def _resolve_ps_arg(surface_pressure: Any, ps: Any = None) -> Any:
    chosen = surface_pressure if surface_pressure is not None else ps
    if chosen is None:
        raise ValueError("surface_pressure (or ps) is required for hybrid coordinates")
    return normalize_surface_pressure_to_pa(chosen, allow_lnsp=True, update_attrs=True)


def _normalize_surface_item(
    template: Any,
    item: Any,
    spatial_dims: tuple[str, ...],
    spatial_shape: tuple[Any, ...],
    name: str,
) -> Any:
    if item is None:
        return None
    if is_dataarray(template):
        return _align_column_sfc(
            template,
            item,
            is_da=True,
            vdim=None,
            spatial_dims=spatial_dims,
            spatial_shape=spatial_shape,
            name=name,
        )
    if is_dask_array(item) or (is_dataarray(item) and is_dask_array(item.data)):
        raw = item.data if is_dataarray(item) else item
        if not shapes_equal(tuple(raw.shape), spatial_shape):
            raise ValueError(f"{name} shape {tuple(raw.shape)!r} does not match {spatial_shape!r}")
        return raw
    arr = _extract_eager_array(item)
    if len(arr.shape) != len(spatial_shape) or any(
        not (isinstance(exp, float) and math.isnan(exp)) and int(got) != int(exp)
        for got, exp in zip(arr.shape, spatial_shape)
    ):
        raise ValueError(f"{name} shape {arr.shape!r} does not match {spatial_shape!r}")
    return arr


def _slice_spatial_block_arg(
    item: Any,
    block_info: dict[Any, Any],
    arr_idx: int,
    spatial_ndim: int,
    blk_shape: tuple[int, ...],
    sp_chunks: tuple[tuple[Any, ...], ...],
) -> np.ndarray:
    if is_dask_array(item) or item is None:
        return np.asarray(item)
    arr = np.asarray(item)
    if arr.ndim != spatial_ndim:
        return arr
    info = block_info.get(arr_idx) or block_info.get(0) or {}
    locs = info.get("array-location")
    if (
        locs
        and len(locs) == spatial_ndim
        and not any(
            (isinstance(lo, float) and math.isnan(lo))
            or (isinstance(hi, float) and math.isnan(hi))
            for lo, hi in locs
        )
    ):
        sl = tuple(slice(int(lo), int(hi)) for lo, hi in locs)
        return np.asarray(arr[sl])
    chunk_loc = info.get("chunk-location")
    if chunk_loc is not None and len(chunk_loc) == spatial_ndim:
        slices: list[slice] = []
        for ax in range(spatial_ndim):
            dim_len = int(arr.shape[ax])
            blk_len = int(blk_shape[ax])
            n_chk = len(sp_chunks[ax])
            if n_chk == 1 or dim_len == blk_len:
                slices.append(slice(None))
            elif dim_len % n_chk == 0 and (dim_len // n_chk) == blk_len:
                step = dim_len // n_chk
                c_idx = int(chunk_loc[ax])
                slices.append(slice(c_idx * step, (c_idx + 1) * step))
            else:
                raise ValueError(
                    f"cannot align eager array length {dim_len} across {n_chk} unknown-size chunks on axis {ax}"
                )
        return np.asarray(arr[tuple(slices)])
    return arr


def _run_surface_to_column_op(
    ps_in: Any,
    *,
    extra_sfc: Sequence[tuple[str, Any, str]],
    nlev: int,
    axis: int,
    vertical_dim: str | None,
    half_level_dim: str | None,
    chunks: Any,
    output_specs: Sequence[tuple[str, str]],
    kernel: Callable[[dict[str, np.ndarray]], dict[str, np.ndarray]],
    operator: str,
    history_op: str,
    resolved_constants: Any,
    resolved_hd: Any,
    force_f64_out: bool = False,
    max_mem: int | float | str | None,
    clamp_low_ram: bool | None,
    num_threads: int | None,
    keep_attrs: bool,
) -> dict[str, Any]:
    ps_norm = normalize_surface_pressure_to_pa(ps_in, allow_lnsp=True, update_attrs=True)
    is_da = is_dataarray(ps_norm)
    spatial_shape = tuple(
        x if (isinstance(x, float) and math.isnan(x)) else int(x)
        for x in ps_norm.shape
    )
    sp_ndim = len(spatial_shape)
    if sp_ndim < 1:
        raise ValueError(f"{operator} requires surface arrays with ndim >= 1")
    out_ndim = sp_ndim + 1
    out_v_axis = axis + out_ndim if axis < 0 else axis
    if out_v_axis < 0 or out_v_axis >= out_ndim:
        raise ValueError(f"axis {axis} out of range for output ndim {out_ndim}")

    spatial_dims = tuple(str(d) for d in ps_norm.dims) if is_da else ()
    aligned_sfc: list[tuple[str, Any, str]] = [
        ("ps", ps_norm, "f64"),
        *[
            (
                name,
                _normalize_surface_item(ps_norm, val, spatial_dims, spatial_shape, name),
                dkind,
            )
            for name, val, dkind in extra_sfc
        ],
    ]
    float_items = [val for _, val, dk in aligned_sfc if val is not None and dk == "float"]
    work_dtype: Any = _resolve_work_dtype(float_items)
    all_inputs = [val for _, val, _ in aligned_sfc if val is not None]
    has_lazy = any(_has_lazy_storage(item) for item in all_inputs)
    budget = _active_budget(max_mem, clamp_low_ram)

    def _eval_block(blk_vals: Sequence[Any]) -> tuple[np.ndarray, ...]:
        blk_shape = np.asarray(blk_vals[0]).shape
        sfc_1d: dict[str, np.ndarray] = {}
        for (name, _, dk), arr in zip(aligned_sfc, blk_vals):
            if arr is None:
                continue
            dt = np.dtype(np.float64) if dk == "f64" else _dtype_from_kind(dk, work_dtype)
            sfc_1d[name] = _extract_sfc_flat(arr, dt, blk_shape)
        b_ctx = resource_budget(budget) if budget is not None else nullcontext()
        with b_ctx, scoped_threads(num_threads):
            raw = kernel(sfc_1d)
        outs: list[np.ndarray] = []
        for key, kind in output_specs:
            lev_len = nlev + 1 if kind == "half" else nlev
            arr_2d = np.asarray(raw[key]).reshape(*blk_shape, lev_len)
            outs.append(np.moveaxis(arr_2d, -1, out_v_axis))
        return tuple(outs)

    stitched: dict[str, Any] | None = None
    if has_lazy:
        import dask.array as lazy_da

        sp_chunks: tuple[tuple[Any, ...], ...] | None = None
        for _, item, _ in aligned_sfc:
            rc = _raw_chunk_sizes(item)
            if rc is not None and len(rc) == sp_ndim:
                sp_chunks = rc
                if any(isinstance(sz, float) and math.isnan(sz) for dc in rc for sz in dc):
                    break
        assert sp_chunks is not None
        lazy_args: list[Any] = []
        dask_pos: list[int] = []
        captured: dict[int, Any] = {}
        for idx, (_, item, _) in enumerate(aligned_sfc):
            if is_dask_array(item) or (is_dataarray(item) and is_dask_array(item.data)):
                dask_pos.append(len(lazy_args))
                lazy_args.append(_to_lazy_block_array(item, lazy_da, sp_chunks))
            else:
                captured[idx] = _extract_eager_array(item) if item is not None else None
                dask_pos.append(-1)

        def _pack_spatial(*blocks: np.ndarray, block_info: dict[Any, Any] | None = None) -> np.ndarray:
            bi = block_info or {}
            blk_sp = tuple(int(s) for s in blocks[0].shape)
            resolved_blks: list[Any] = []
            for idx, pos in enumerate(dask_pos):
                if pos >= 0:
                    resolved_blks.append(blocks[pos])
                else:
                    resolved_blks.append(
                        _slice_spatial_block_arg(captured[idx], bi, 0, sp_ndim, blk_sp, sp_chunks)
                    )
            packed = np.empty((1,) * sp_ndim, dtype=object)
            packed[(0,) * sp_ndim] = _eval_block(resolved_blks)
            return packed

        pack_chunks = tuple((1,) * len(dc) for dc in sp_chunks)
        packed_arr = lazy_da.map_blocks(
            _pack_spatial,
            *lazy_args,
            dtype=object,
            chunks=pack_chunks,
            meta=np.empty((1,) * sp_ndim, dtype=object),
        )
        stitched = {}
        for slot_idx, (key, kind) in enumerate(output_specs):
            lev_len = nlev + 1 if kind == "half" else nlev
            out_dt = np.dtype(np.float64) if force_f64_out else work_dtype
            out_chunks = (*sp_chunks[:out_v_axis], (lev_len,), *sp_chunks[out_v_axis:])
            stitched[key] = lazy_da.map_blocks(
                lambda blk, _s=slot_idx: blk.item()[_s],
                packed_arr,
                dtype=out_dt,
                chunks=out_chunks,
                new_axis=out_v_axis,
                meta=np.empty((0,) * out_ndim, dtype=out_dt),
            )
    else:
        selections, _, eff_spatial_dims = _plan_eager_leading_slabs(
            ps_norm,
            is_da=is_da,
            shape=spatial_shape,
            vdim=None,
            v_axis=None,
            spatial_dims=spatial_dims,
            chunks=chunks,
            n_fields=len(output_specs) * nlev,
            itemsize=work_dtype.itemsize,
            budget=budget,
            resolve_chunks_fn=resolve_leading_slab_chunks,
        )
        for sel in selections:
            blk_in = [
                _extract_eager_column_sfc(
                    val, sel, is_da=is_da, spatial_dims=eff_spatial_dims
                )
                for _, val, _ in aligned_sfc
            ]
            out_tuple = _eval_block(blk_in)
            out_blk = {key: out_tuple[i] for i, (key, _) in enumerate(output_specs)}
            if len(selections) == 1:
                stitched = out_blk
                break
            if stitched is None:
                stitched = {}
                for key, kind in output_specs:
                    lev_len = nlev + 1 if kind == "half" else nlev
                    full_s = (*spatial_shape[:out_v_axis], lev_len, *spatial_shape[out_v_axis:])
                    stitched[key] = np.empty(full_s, dtype=out_blk[key].dtype)
            out_dims_sel = (
                *eff_spatial_dims[:out_v_axis],
                "__v__",
                *eff_spatial_dims[out_v_axis:],
            )
            target = tuple(sel.get(d, slice(None)) for d in out_dims_sel)
            for key, _ in output_specs:
                _stitch_target_into(stitched[key], out_blk[key], target)
            out_tuple = ()
            out_blk = {}

    assert stitched is not None
    if not is_da:
        return stitched

    xr_mod = import_xarray()
    vdim_full = vertical_dim or "level"
    vdim_half = half_level_dim or f"{vdim_full}_half"
    base_attrs = dict(ps_norm.attrs) if keep_attrs else {}
    if keep_attrs:
        base_attrs = append_history(
            base_attrs,
            _format_hd_history(history_op, resolved_constants, resolved_hd),
        )
    wrapped: dict[str, Any] = {}
    for key, kind in output_specs:
        vname = vdim_half if kind == "half" else vdim_full
        dims_k = (*spatial_dims[:out_v_axis], vname, *spatial_dims[out_v_axis:])
        coords_k = {
            str(cn): coord
            for cn, coord in ps_norm.coords.items()
            if {str(cd) for cd in coord.dims}.issubset(set(spatial_dims))
        }
        attrs_k = dict(base_attrs)
        if keep_attrs and key in _HYBRID_DYN_FIELD_ATTRS:
            attrs_k.update(_HYBRID_DYN_FIELD_ATTRS[key])
        wrapped[key] = xr_mod.DataArray(
            stitched[key],
            dims=dims_k,
            coords=coords_k,
            attrs=attrs_k,
            name=key,
        )
    return _apply_field_attrs(wrapped, _HYBRID_DYN_FIELD_ATTRS, keep_attrs=keep_attrs)


@overload
def diagnose_gphpre_extended(
    surface_pressure: xr.DataArray,
    *,
    ak: ArrayLike | None = ...,
    bk: ArrayLike | None = ...,
    hybrid_coefficients: object = ...,
    laprxpk: bool = ...,
    vertical_dim: str | None = ...,
    half_level_dim: str | None = ...,
    axis: int = ...,
    chunks: ChunkMapping | int | None = ...,
    constants: ThermodynamicConstantsLike = ...,
    hd_constants: HybridDynamicsConstantsLike = ...,
    max_mem: int | float | str | None = ...,
    clamp_low_ram: bool | None = ...,
    num_threads: int | None = ...,
    keep_attrs: bool = ...,
) -> dict[str, xr.DataArray]: ...


@overload
def diagnose_gphpre_extended(
    surface_pressure: np.ndarray[Any, Any],
    *,
    ak: ArrayLike | None = ...,
    bk: ArrayLike | None = ...,
    hybrid_coefficients: object = ...,
    laprxpk: bool = ...,
    vertical_dim: str | None = ...,
    half_level_dim: str | None = ...,
    axis: int = ...,
    chunks: ChunkMapping | int | None = ...,
    constants: ThermodynamicConstantsLike = ...,
    hd_constants: HybridDynamicsConstantsLike = ...,
    max_mem: int | float | str | None = ...,
    clamp_low_ram: bool | None = ...,
    num_threads: int | None = ...,
    keep_attrs: bool = ...,
) -> dict[str, NumpyArray]: ...


def diagnose_gphpre_extended(
    surface_pressure: ArrayLike,
    *,
    ak: ArrayLike | None = None,
    bk: ArrayLike | None = None,
    hybrid_coefficients: object = None,
    laprxpk: bool = True,
    vertical_dim: str | None = None,
    half_level_dim: str | None = None,
    axis: int = -1,
    chunks: ChunkMapping | int | None = None,
    constants: ThermodynamicConstantsLike = None,
    hd_constants: HybridDynamicsConstantsLike = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
) -> dict[str, NumpyArray] | dict[str, xr.DataArray] | dict[str, NumpyArray | xr.DataArray]:
    """Compute extended CY49R1 ``GPHPRE`` pressures and ``XYB`` factors (including ``rpre``, ``rpp``)."""
    resolved_tc = coerce_constants(constants)
    resolved_hd = coerce_hybrid_dynamics_constants(hd_constants)
    ak_arr, bk_arr = _resolve_hybrid_ab(
        surface_pressure, ak=ak, bk=bk, hybrid_coefficients=hybrid_coefficients
    )
    nlev = ak_arr.size - 1
    native_fn = load_native_fn("gphpre_extended")

    def _kernel(sfc: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return native_fn(
            ak_arr,
            bk_arr,
            sfc["ps"],
            laprxpk=bool(laprxpk),
            constants=resolved_tc,
            hd_constants=resolved_hd,
        )

    return _run_surface_to_column_op(
        surface_pressure, extra_sfc=(), nlev=nlev, axis=axis, vertical_dim=vertical_dim,
        half_level_dim=half_level_dim, chunks=chunks,
        output_specs=(
            ("presh", "half"), ("presf", "full"), ("delp", "full"), ("rdelp", "full"),
            ("lnpr", "full"), ("alph", "full"), ("rtgr", "full"), ("rpre", "full"), ("rpp", "full"),
        ),
        kernel=_kernel, operator="diagnose_gphpre_extended",
        history_op="fullpos diagnose_gphpre_extended", resolved_constants=resolved_tc,
        resolved_hd=resolved_hd, force_f64_out=True, max_mem=max_mem, clamp_low_ram=clamp_low_ram,
        num_threads=num_threads, keep_attrs=keep_attrs,
    )


def diagnose_gpgrxyb(
    surface_pressure: ArrayLike,
    prel: ArrayLike,
    prem: ArrayLike,
    *,
    ak: ArrayLike | None = None,
    bk: ArrayLike | None = None,
    hybrid_coefficients: object = None,
    vertical_dim: str | None = None,
    axis: int = -1,
    chunks: ChunkMapping | int | None = None,
    hd_constants: HybridDynamicsConstantsLike = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
) -> dict[str, NumpyArray | xr.DataArray]:
    """Diagnose CY49R1 ``GPGRXYB`` horizontal derivatives of ``alpha`` and ``delta``."""
    resolved_hd = coerce_hybrid_dynamics_constants(hd_constants)
    ak_arr, bk_arr = _resolve_hybrid_ab(
        surface_pressure, ak=ak, bk=bk, hybrid_coefficients=hybrid_coefficients
    )
    nlev = ak_arr.size - 1
    native_fn = load_native_fn("gpgrxyb")

    def _kernel(sfc: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return native_fn(
            ak_arr,
            bk_arr,
            sfc["ps"],
            sfc["prel"],
            sfc["prem"],
            hd_constants=resolved_hd,
        )

    return _run_surface_to_column_op(
        surface_pressure, extra_sfc=(("prel", prel, "float"), ("prem", prem, "float")),
        nlev=nlev, axis=axis, vertical_dim=vertical_dim, half_level_dim=None, chunks=chunks,
        output_specs=(
            ("coefd", "full"), ("lnprl_der", "full"), ("lnprm_der", "full"),
            ("coefa", "full"), ("coefapl", "full"), ("alphl_der", "full"),
            ("alphm_der", "full"), ("alphpll_der", "full"), ("alphplm_der", "full"),
        ),
        kernel=_kernel, operator="diagnose_gpgrxyb", history_op="fullpos diagnose_gpgrxyb",
        resolved_constants=None, resolved_hd=resolved_hd, max_mem=max_mem,
        clamp_low_ram=clamp_low_ram, num_threads=num_threads, keep_attrs=keep_attrs,
    )


def diagnose_gpgrgeo(
    rt: ArrayLike,
    rtl: ArrayLike,
    rtm: ArrayLike,
    lnpr: ArrayLike,
    alph: ArrayLike,
    lnprl_der: ArrayLike,
    lnprm_der: ArrayLike,
    alphl_der: ArrayLike,
    alphm_der: ArrayLike,
    orogl: ArrayLike,
    orogm: ArrayLike,
    *,
    vertical_dim: str | None = None,
    half_level_dim: str | None = None,
    axis: int = -1,
    chunks: ChunkMapping | int | None = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
) -> dict[str, NumpyArray | xr.DataArray]:
    """Diagnose CY49R1 ``GPGRGEO`` half- and full-level geopotential horizontal gradients."""
    native_fn = load_native_fn("gpgrgeo")
    return run_multi_field_column_op(
        rt,
        full_items=(
            ("rt", rt, "float"), ("rtl", rtl, "float"), ("rtm", rtm, "float"),
            ("lnpr", lnpr, "float"), ("alph", alph, "float"),
            ("lnprl_der", lnprl_der, "float"), ("lnprm_der", lnprm_der, "float"),
            ("alphl_der", alphl_der, "float"), ("alphm_der", alphm_der, "float"),
        ),
        half_items=(),
        sfc_items=(("orogl", orogl, "float"), ("orogm", orogm, "float")),
        kernel=lambda full, _half, sfc: native_fn(
            full["rt"],
            full["rtl"],
            full["rtm"],
            full["lnpr"],
            full["alph"],
            full["lnprl_der"],
            full["lnprm_der"],
            full["alphl_der"],
            full["alphm_der"],
            sfc["orogl"],
            sfc["orogm"],
        ),
        output_specs=(
            ("phihl", "half", "float"), ("phihm", "half", "float"),
            ("phifl", "full", "float"), ("phifm", "full", "float"),
        ),
        field_attrs=_HYBRID_DYN_FIELD_ATTRS, vertical_dim=vertical_dim,
        half_level_dim=half_level_dim, axis=axis, chunks=chunks, n_fields=13,
        operator="diagnose_gpgrgeo", history_op="fullpos diagnose_gpgrgeo",
        resolved_constants=None, num_threads=num_threads, keep_attrs=keep_attrs,
        budget=_active_budget(max_mem, clamp_low_ram), min_nlev=1, layout="col_lev",
    )


def diagnose_gpgrp(
    rt: ArrayLike,
    rtl: ArrayLike,
    rtm: ArrayLike,
    alph: ArrayLike,
    alphpll_der: ArrayLike,
    alphplm_der: ArrayLike,
    phihl: ArrayLike,
    phihm: ArrayLike,
    *,
    vertical_dim: str | None = None,
    half_level_dim: str | None = None,
    axis: int = -1,
    chunks: ChunkMapping | int | None = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
) -> dict[str, NumpyArray | xr.DataArray]:
    """Diagnose CY49R1 ``GPGRP`` cancellation-free terrain-following pressure gradient force."""
    native_fn = load_native_fn("gpgrp")
    return run_multi_field_column_op(
        rt,
        full_items=(
            ("rt", rt, "float"), ("rtl", rtl, "float"), ("rtm", rtm, "float"),
            ("alph", alph, "float"), ("alphpll_der", alphpll_der, "float"),
            ("alphplm_der", alphplm_der, "float"),
        ),
        half_items=(("phihl", phihl, "float"), ("phihm", phihm, "float")),
        sfc_items=(),
        kernel=lambda full, half, _sfc: native_fn(
            full["rt"],
            full["rtl"],
            full["rtm"],
            full["alph"],
            full["alphpll_der"],
            full["alphplm_der"],
            half["phihl"],
            half["phihm"],
        ),
        output_specs=(("psgrtl", "full", "float"), ("psgrtm", "full", "float")),
        field_attrs=_HYBRID_DYN_FIELD_ATTRS, vertical_dim=vertical_dim,
        half_level_dim=half_level_dim, axis=axis, chunks=chunks, n_fields=10,
        operator="diagnose_gpgrp", history_op="fullpos diagnose_gpgrp",
        resolved_constants=None, num_threads=num_threads, keep_attrs=keep_attrs,
        budget=_active_budget(max_mem, clamp_low_ram), min_nlev=1, layout="col_lev",
    )


def _run_fused_geo_pgf(
    t: Any,
    tl: Any,
    tm: Any,
    prel: Any,
    prem: Any,
    orogl: Any,
    orogm: Any,
    *,
    ak: Any,
    bk: Any,
    hybrid_coefficients: Any,
    surface_pressure: Any,
    ps: Any,
    q: Any,
    ql: Any,
    qm: Any,
    vertical_dim: str | None,
    half_level_dim: str | None,
    axis: int,
    chunks: Any,
    constants: ThermodynamicConstantsLike,
    hd_constants: HybridDynamicsConstantsLike,
    max_mem: int | float | str | None,
    clamp_low_ram: bool | None,
    num_threads: int | None,
    keep_attrs: bool,
    compute_pgf: bool,
) -> dict[str, Any]:
    resolved_tc = coerce_constants(constants)
    resolved_hd = coerce_hybrid_dynamics_constants(hd_constants)
    ps_arg = _resolve_ps_arg(surface_pressure, ps)
    ak_arr, bk_arr = _resolve_hybrid_ab(
        t, ak=ak, bk=bk, hybrid_coefficients=hybrid_coefficients
    )
    fn_name = "diagnose_pressure_gradient_force" if compute_pgf else "diagnose_geopotential_gradient"
    native_fn = load_native_fn(fn_name)
    specs: tuple[tuple[str, str, str], ...] = (
        ("psgrtl", "full", "float"),
        ("psgrtm", "full", "float"),
        ("phifl", "full", "float"),
        ("phifm", "full", "float"),
        ("phihl", "half", "float"),
        ("phihm", "half", "float"),
    ) if compute_pgf else (
        ("phihl", "half", "float"),
        ("phihm", "half", "float"),
        ("phifl", "full", "float"),
        ("phifm", "full", "float"),
    )

    def _kernel(
        full: dict[str, np.ndarray],
        _half: dict[str, np.ndarray],
        sfc: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        return native_fn(
            ak_arr,
            bk_arr,
            sfc["ps"],
            sfc["prel"],
            sfc["prem"],
            full["t"],
            full["tl"],
            full["tm"],
            sfc["orogl"],
            sfc["orogm"],
            q=full.get("q"),
            ql=full.get("ql"),
            qm=full.get("qm"),
            constants=resolved_tc,
            hd_constants=resolved_hd,
        )

    return run_multi_field_column_op(
        t,
        full_items=(
            ("t", t, "float"),
            ("tl", tl, "float"),
            ("tm", tm, "float"),
            ("q", q, "float"),
            ("ql", ql, "float"),
            ("qm", qm, "float"),
        ),
        half_items=(),
        sfc_items=(
            ("ps", ps_arg, "f64"),
            ("prel", prel, "float"),
            ("prem", prem, "float"),
            ("orogl", orogl, "float"),
            ("orogm", orogm, "float"),
        ),
        kernel=_kernel,
        output_specs=specs,
        field_attrs=_HYBRID_DYN_FIELD_ATTRS,
        vertical_dim=vertical_dim,
        half_level_dim=half_level_dim,
        axis=axis,
        chunks=chunks,
        n_fields=12 if compute_pgf else 10,
        operator=fn_name,
        history_op=_format_hd_history(f"fullpos {fn_name}", resolved_tc, resolved_hd),
        resolved_constants=resolved_tc,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=_active_budget(max_mem, clamp_low_ram),
        min_nlev=1,
        layout="col_lev",
    )


def diagnose_geopotential_gradient(
    t: ArrayLike,
    tl: ArrayLike,
    tm: ArrayLike,
    prel: ArrayLike,
    prem: ArrayLike,
    orogl: ArrayLike,
    orogm: ArrayLike,
    *,
    ak: ArrayLike | None = None,
    bk: ArrayLike | None = None,
    hybrid_coefficients: object = None,
    surface_pressure: ArrayLike | None = None,
    ps: ArrayLike | None = None,
    q: ArrayLike | None = None,
    ql: ArrayLike | None = None,
    qm: ArrayLike | None = None,
    vertical_dim: str | None = None,
    half_level_dim: str | None = None,
    axis: int = -1,
    chunks: ChunkMapping | int | None = None,
    constants: ThermodynamicConstantsLike = None,
    hd_constants: HybridDynamicsConstantsLike = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
) -> dict[str, NumpyArray | xr.DataArray]:
    """Fused single-pass ``GPHPRE + GPGRXYB + GPRCP + GPGRGEO`` geopotential gradient diagnostic."""
    return _run_fused_geo_pgf(
        t, tl, tm, prel, prem, orogl, orogm,
        ak=ak, bk=bk, hybrid_coefficients=hybrid_coefficients,
        surface_pressure=surface_pressure, ps=ps, q=q, ql=ql, qm=qm,
        vertical_dim=vertical_dim, half_level_dim=half_level_dim, axis=axis,
        chunks=chunks, constants=constants, hd_constants=hd_constants,
        max_mem=max_mem, clamp_low_ram=clamp_low_ram, num_threads=num_threads,
        keep_attrs=keep_attrs, compute_pgf=False,
    )


def diagnose_pressure_gradient_force(
    t: ArrayLike,
    tl: ArrayLike,
    tm: ArrayLike,
    prel: ArrayLike,
    prem: ArrayLike,
    orogl: ArrayLike,
    orogm: ArrayLike,
    *,
    ak: ArrayLike | None = None,
    bk: ArrayLike | None = None,
    hybrid_coefficients: object = None,
    surface_pressure: ArrayLike | None = None,
    ps: ArrayLike | None = None,
    q: ArrayLike | None = None,
    ql: ArrayLike | None = None,
    qm: ArrayLike | None = None,
    vertical_dim: str | None = None,
    half_level_dim: str | None = None,
    axis: int = -1,
    chunks: ChunkMapping | int | None = None,
    constants: ThermodynamicConstantsLike = None,
    hd_constants: HybridDynamicsConstantsLike = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
) -> dict[str, NumpyArray | xr.DataArray]:
    """Fused single-pass ``GPHPRE + GPGRXYB + GPRCP + GPGRGEO + GPGRP`` PGF diagnostic."""
    return _run_fused_geo_pgf(
        t, tl, tm, prel, prem, orogl, orogm,
        ak=ak, bk=bk, hybrid_coefficients=hybrid_coefficients,
        surface_pressure=surface_pressure, ps=ps, q=q, ql=ql, qm=qm,
        vertical_dim=vertical_dim, half_level_dim=half_level_dim, axis=axis,
        chunks=chunks, constants=constants, hd_constants=hd_constants,
        max_mem=max_mem, clamp_low_ram=clamp_low_ram, num_threads=num_threads,
        keep_attrs=keep_attrs, compute_pgf=True,
    )


def diagnose_gpcty(
    u: ArrayLike,
    v: ArrayLike,
    div: ArrayLike,
    prel: ArrayLike,
    prem: ArrayLike,
    *,
    ak: ArrayLike | None = None,
    bk: ArrayLike | None = None,
    hybrid_coefficients: object = None,
    surface_pressure: ArrayLike | None = None,
    ps: ArrayLike | None = None,
    pevt: ArrayLike | None = None,
    dphycty: ArrayLike | None = None,
    ldrubc: bool = False,
    vertical_dim: str | None = None,
    half_level_dim: str | None = None,
    axis: int = -1,
    chunks: ChunkMapping | int | None = None,
    hd_constants: HybridDynamicsConstantsLike = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
) -> dict[str, NumpyArray | xr.DataArray]:
    """Diagnose all 7 CY49R1 ``GPCTY`` continuity vertical velocities and mass convergence."""
    resolved_hd = coerce_hybrid_dynamics_constants(hd_constants)
    ps_arg = _resolve_ps_arg(surface_pressure, ps)
    ak_arr, bk_arr = _resolve_hybrid_ab(
        u, ak=ak, bk=bk, hybrid_coefficients=hybrid_coefficients
    )
    native_fn = load_native_fn("gpcty")

    def _kernel(
        full: dict[str, np.ndarray],
        _half: dict[str, np.ndarray],
        sfc: dict[str, np.ndarray],
    ) -> dict[str, np.ndarray]:
        return native_fn(
            ak_arr,
            bk_arr,
            sfc["ps"],
            full["u"],
            full["v"],
            full["div"],
            sfc["prel"],
            sfc["prem"],
            pevt=sfc.get("pevt"),
            dphycty=full.get("dphycty"),
            ldrubc=bool(ldrubc),
            hd_constants=resolved_hd,
        )

    return run_multi_field_column_op(
        u,
        full_items=(
            ("u", u, "float"),
            ("v", v, "float"),
            ("div", div, "float"),
            ("dphycty", dphycty, "float"),
        ),
        half_items=(),
        sfc_items=(
            ("ps", ps_arg, "f64"),
            ("prel", prel, "float"),
            ("prem", prem, "float"),
            ("pevt", pevt, "float"),
        ),
        kernel=_kernel,
        output_specs=(
            ("evel", "half", "float"),
            ("vvel", "full", "float"),
            ("omega", "full", "float"),
            ("psdiv", "half", "float"),
            ("psdvbc", "half", "float"),
            ("divdp", "full", "float"),
            ("dps_dt", "sfc", "float"),
        ),
        field_attrs=_HYBRID_DYN_FIELD_ATTRS,
        vertical_dim=vertical_dim,
        half_level_dim=half_level_dim,
        axis=axis,
        chunks=chunks,
        n_fields=11,
        operator="diagnose_gpcty",
        history_op=_format_hd_history("fullpos diagnose_gpcty", None, resolved_hd),
        resolved_constants=None,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=_active_budget(max_mem, clamp_low_ram),
        min_nlev=1,
        layout="col_lev",
    )


@overload
def diagnose_gppwc(
    q: xr.DataArray,
    *,
    ak: ArrayLike | None = ...,
    bk: ArrayLike | None = ...,
    hybrid_coefficients: object = ...,
    surface_pressure: ArrayLike | None = ...,
    ps: ArrayLike | None = ...,
    presh: ArrayLike | None = ...,
    half_pressures: ArrayLike | None = ...,
    vertical_dim: str | None = ...,
    half_level_dim: str | None = ...,
    axis: int = ...,
    chunks: ChunkMapping | int | None = ...,
    constants: ThermodynamicConstantsLike = ...,
    max_mem: int | float | str | None = ...,
    clamp_low_ram: bool | None = ...,
    num_threads: int | None = ...,
    keep_attrs: bool = ...,
) -> xr.DataArray: ...


@overload
def diagnose_gppwc(
    q: np.ndarray[Any, Any],
    *,
    ak: ArrayLike | None = ...,
    bk: ArrayLike | None = ...,
    hybrid_coefficients: object = ...,
    surface_pressure: ArrayLike | None = ...,
    ps: ArrayLike | None = ...,
    presh: ArrayLike | None = ...,
    half_pressures: ArrayLike | None = ...,
    vertical_dim: str | None = ...,
    half_level_dim: str | None = ...,
    axis: int = ...,
    chunks: ChunkMapping | int | None = ...,
    constants: ThermodynamicConstantsLike = ...,
    max_mem: int | float | str | None = ...,
    clamp_low_ram: bool | None = ...,
    num_threads: int | None = ...,
    keep_attrs: bool = ...,
) -> NumpyArray: ...


def diagnose_gppwc(
    q: ArrayLike,
    *,
    ak: ArrayLike | None = None,
    bk: ArrayLike | None = None,
    hybrid_coefficients: object = None,
    surface_pressure: ArrayLike | None = None,
    ps: ArrayLike | None = None,
    presh: ArrayLike | None = None,
    half_pressures: ArrayLike | None = None,
    vertical_dim: str | None = None,
    half_level_dim: str | None = None,
    axis: int = -1,
    chunks: ChunkMapping | int | None = None,
    constants: ThermodynamicConstantsLike = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
) -> NumpyArray | xr.DataArray:
    """Diagnose CY49R1 ``GPPWC`` cumulative top-down column tracer mass [kg m-2]."""
    resolved_tc = coerce_constants(constants)
    ph_arg = presh if presh is not None else half_pressures
    native_fn = load_native_fn("gppwc")
    has_hybrid = (
        ak is not None
        or bk is not None
        or hybrid_coefficients is not None
        or surface_pressure is not None
        or ps is not None
    )
    if ph_arg is not None and has_hybrid:
        raise ValueError("diagnose_gppwc accepts either presh/half_pressures or hybrid inputs, not both")

    if ph_arg is not None:
        out = run_multi_field_column_op(
            q,
            full_items=(("q", q, "float"),),
            half_items=(("presh", ph_arg, "float"),),
            sfc_items=(),
            kernel=lambda full, half, _sfc: {
                "pwch": native_fn(full["q"], presh=half["presh"], constants=resolved_tc)
            },
            output_specs=(("pwch", "half", "float"),),
            field_attrs=_HYBRID_DYN_FIELD_ATTRS,
            vertical_dim=vertical_dim,
            half_level_dim=half_level_dim,
            axis=axis,
            chunks=chunks,
            n_fields=3,
            operator="diagnose_gppwc",
            history_op="fullpos diagnose_gppwc",
            resolved_constants=resolved_tc,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=_active_budget(max_mem, clamp_low_ram),
            min_nlev=1,
            layout="col_lev",
        )
        return out["pwch"]

    ps_arg = _resolve_ps_arg(surface_pressure, ps)
    ak_arr, bk_arr = _resolve_hybrid_ab(
        q, ak=ak, bk=bk, hybrid_coefficients=hybrid_coefficients
    )
    out = run_multi_field_column_op(
        q,
        full_items=(("q", q, "float"),),
        half_items=(),
        sfc_items=(("ps", ps_arg, "f64"),),
        kernel=lambda full, _half, sfc: {
            "pwch": native_fn(
                full["q"],
                ak=ak_arr,
                bk=bk_arr,
                ps=sfc["ps"],
                constants=resolved_tc,
            )
        },
        output_specs=(("pwch", "half", "float"),),
        field_attrs=_HYBRID_DYN_FIELD_ATTRS,
        vertical_dim=vertical_dim,
        half_level_dim=half_level_dim,
        axis=axis,
        chunks=chunks,
        n_fields=2,
        operator="diagnose_gppwc",
        history_op="fullpos diagnose_gppwc",
        resolved_constants=resolved_tc,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=_active_budget(max_mem, clamp_low_ram),
        min_nlev=1,
        layout="col_lev",
    )
    return out["pwch"]


@overload
def diagnose_gptco3(
    o3: xr.DataArray,
    *,
    ak: ArrayLike | None = ...,
    bk: ArrayLike | None = ...,
    hybrid_coefficients: object = ...,
    surface_pressure: ArrayLike | None = ...,
    ps: ArrayLike | None = ...,
    delp: ArrayLike | None = ...,
    vertical_dim: str | None = ...,
    axis: int = ...,
    chunks: ChunkMapping | int | None = ...,
    constants: ThermodynamicConstantsLike = ...,
    max_mem: int | float | str | None = ...,
    clamp_low_ram: bool | None = ...,
    num_threads: int | None = ...,
    keep_attrs: bool = ...,
) -> xr.DataArray: ...


@overload
def diagnose_gptco3(
    o3: np.ndarray[Any, Any],
    *,
    ak: ArrayLike | None = ...,
    bk: ArrayLike | None = ...,
    hybrid_coefficients: object = ...,
    surface_pressure: ArrayLike | None = ...,
    ps: ArrayLike | None = ...,
    delp: ArrayLike | None = ...,
    vertical_dim: str | None = ...,
    axis: int = ...,
    chunks: ChunkMapping | int | None = ...,
    constants: ThermodynamicConstantsLike = ...,
    max_mem: int | float | str | None = ...,
    clamp_low_ram: bool | None = ...,
    num_threads: int | None = ...,
    keep_attrs: bool = ...,
) -> NumpyArray: ...


def diagnose_gptco3(
    o3: ArrayLike,
    *,
    ak: ArrayLike | None = None,
    bk: ArrayLike | None = None,
    hybrid_coefficients: object = None,
    surface_pressure: ArrayLike | None = None,
    ps: ArrayLike | None = None,
    delp: ArrayLike | None = None,
    vertical_dim: str | None = None,
    axis: int = -1,
    chunks: ChunkMapping | int | None = None,
    constants: ThermodynamicConstantsLike = None,
    max_mem: int | float | str | None = None,
    clamp_low_ram: bool | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
) -> NumpyArray | xr.DataArray:
    """Diagnose CY49R1 ``GPTCO3`` total column ozone/tracer mass [kg m-2]."""
    resolved_tc = coerce_constants(constants)
    native_fn = load_native_fn("gptco3")
    has_hybrid = (
        ak is not None
        or bk is not None
        or hybrid_coefficients is not None
        or surface_pressure is not None
        or ps is not None
    )
    if delp is not None and has_hybrid:
        raise ValueError("diagnose_gptco3 accepts either delp or hybrid inputs, not both")

    if delp is not None:
        out = run_multi_field_column_op(
            o3,
            full_items=(("o3", o3, "float"), ("delp", delp, "float")),
            half_items=(),
            sfc_items=(),
            kernel=lambda full, _half, _sfc: {
                "tco3": native_fn(full["o3"], delp=full["delp"], constants=resolved_tc)
            },
            output_specs=(("tco3", "sfc", "float"),),
            field_attrs=_HYBRID_DYN_FIELD_ATTRS,
            vertical_dim=vertical_dim,
            half_level_dim=None,
            axis=axis,
            chunks=chunks,
            n_fields=2,
            operator="diagnose_gptco3",
            history_op="fullpos diagnose_gptco3",
            resolved_constants=resolved_tc,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            budget=_active_budget(max_mem, clamp_low_ram),
            min_nlev=1,
            layout="col_lev",
        )
        return out["tco3"]

    ps_arg = _resolve_ps_arg(surface_pressure, ps)
    ak_arr, bk_arr = _resolve_hybrid_ab(
        o3, ak=ak, bk=bk, hybrid_coefficients=hybrid_coefficients
    )
    out = run_multi_field_column_op(
        o3,
        full_items=(("o3", o3, "float"),),
        half_items=(),
        sfc_items=(("ps", ps_arg, "f64"),),
        kernel=lambda full, _half, sfc: {
            "tco3": native_fn(
                full["o3"],
                ak=ak_arr,
                bk=bk_arr,
                ps=sfc["ps"],
                constants=resolved_tc,
            )
        },
        output_specs=(("tco3", "sfc", "float"),),
        field_attrs=_HYBRID_DYN_FIELD_ATTRS,
        vertical_dim=vertical_dim,
        half_level_dim=None,
        axis=axis,
        chunks=chunks,
        n_fields=2,
        operator="diagnose_gptco3",
        history_op="fullpos diagnose_gptco3",
        resolved_constants=resolved_tc,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        budget=_active_budget(max_mem, clamp_low_ram),
        min_nlev=1,
        layout="col_lev",
    )
    return out["tco3"]


def _flatten_sfc_meta(ps: Any) -> tuple[np.ndarray | None, tuple[str, ...] | None, dict[str, Any] | None, tuple[int, ...] | None]:
    if ps is None:
        return None, None, None, None
    if is_dataarray(ps):
        dims = tuple(str(d) for d in ps.dims)
        coords = {
            str(k): v
            for k, v in ps.coords.items()
            if {str(cd) for cd in v.dims}.issubset(set(dims))
        }
        arr = np.ascontiguousarray(ps.values, dtype=np.float64)
        return arr.ravel(), dims, coords, tuple(int(s) for s in arr.shape)
    arr = np.ascontiguousarray(np.asarray(ps), dtype=np.float64)
    return arr.ravel(), None, None, tuple(int(s) for s in arr.shape)


def _reshape_chunk_to_2d(
    chunk: Any,
    ncol: int,
    chunk_nlev: int,
    vertical_axis: int | None,
) -> np.ndarray:
    arr = _extract_eager_array(chunk)
    dt = np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)
    if vertical_axis is not None:
        ax = vertical_axis + arr.ndim if vertical_axis < 0 else vertical_axis
        if ax < 0 or ax >= arr.ndim or arr.shape[ax] != chunk_nlev:
            raise ValueError(
                f"vertical_axis={vertical_axis} incompatible with chunk shape {arr.shape!r} and chunk_nlev={chunk_nlev}"
            )
    else:
        ax = None

    if arr.ndim == 2 and arr.shape == (ncol, chunk_nlev) and (ax is None or ax == 1):
        return (
            arr
            if (arr.dtype == dt and arr.flags.c_contiguous)
            else np.ascontiguousarray(arr, dtype=dt)
        )

    if ax is None:
        matches = [i for i, s in enumerate(arr.shape) if s == chunk_nlev]
        if len(matches) == 1:
            ax = matches[0]
        elif arr.ndim >= 1 and arr.shape[-1] == chunk_nlev:
            ax = arr.ndim - 1
        elif arr.ndim >= 2 and arr.shape[0] == chunk_nlev:
            ax = 0
        else:
            raise ValueError(
                f"cannot infer vertical axis for chunk shape {arr.shape!r} with chunk_nlev={chunk_nlev}"
            )
    moved = arr if ax == arr.ndim - 1 else np.moveaxis(arr, ax, -1)
    if math.prod(moved.shape[:-1]) != ncol:
        raise ValueError(
            f"chunk spatial size {math.prod(moved.shape[:-1])} does not match ncol={ncol}"
        )
    return np.ascontiguousarray(moved, dtype=dt).reshape(ncol, chunk_nlev)


class StreamingColumnTracerAccumulator:
    """Bounded-memory ``O(ncol)`` streaming accumulator for CY49R1 ``GPPWC`` and ``GPTCO3``."""

    def __init__(
        self,
        rs_obj: Any,
        *,
        spatial_shape: tuple[int, ...] | None = None,
        spatial_dims: tuple[str, ...] | None = None,
        spatial_coords: dict[str, Any] | None = None,
        vertical_axis: int | None = None,
    ) -> None:
        self._rs = rs_obj
        self._spatial_shape = spatial_shape
        self._spatial_dims = spatial_dims
        self._spatial_coords = spatial_coords
        self._vertical_axis = vertical_axis

    @classmethod
    def hybrid(
        cls,
        ak: Any,
        bk: Any,
        ps: Any,
        *,
        constants: ThermodynamicConstantsLike = None,
        input_itemsize: int = 8,
        vertical_axis: int | None = None,
    ) -> StreamingColumnTracerAccumulator:
        ps_norm = normalize_surface_pressure_to_pa(ps, allow_lnsp=True, update_attrs=True)
        ps_flat, dims, coords, shape = _flatten_sfc_meta(ps_norm)
        assert ps_flat is not None
        ak_arr = np.ascontiguousarray(_extract_eager_array(ak), dtype=np.float64).reshape(-1)
        bk_arr = np.ascontiguousarray(_extract_eager_array(bk), dtype=np.float64).reshape(-1)
        tc = coerce_constants(constants)
        rs_cls = load_native_fn("StreamingColumnTracerAccumulator")
        rs_obj = rs_cls.hybrid(
            ak_arr,
            bk_arr,
            ps_flat,
            constants=tc,
            input_itemsize=int(input_itemsize),
        )
        return cls(
            rs_obj,
            spatial_shape=shape,
            spatial_dims=dims,
            spatial_coords=coords,
            vertical_axis=vertical_axis,
        )

    @classmethod
    def delp(
        cls,
        ncol: int,
        nlev: int,
        *,
        constants: ThermodynamicConstantsLike = None,
        input_itemsize: int = 8,
        spatial_shape: tuple[int, ...] | None = None,
        spatial_dims: tuple[str, ...] | None = None,
        spatial_coords: dict[str, Any] | None = None,
        vertical_axis: int | None = None,
    ) -> StreamingColumnTracerAccumulator:
        tc = coerce_constants(constants)
        rs_cls = load_native_fn("StreamingColumnTracerAccumulator")
        rs_obj = rs_cls.delp(
            int(ncol),
            int(nlev),
            constants=tc,
            input_itemsize=int(input_itemsize),
        )
        return cls(
            rs_obj,
            spatial_shape=spatial_shape,
            spatial_dims=spatial_dims,
            spatial_coords=spatial_coords,
            vertical_axis=vertical_axis,
        )

    @property
    def ncol(self) -> int:
        return int(self._rs.ncol)

    @property
    def nlev(self) -> int:
        return int(self._rs.nlev)

    @property
    def levels_accumulated(self) -> int:
        return int(self._rs.levels_accumulated)

    @property
    def is_complete(self) -> bool:
        return self.levels_accumulated == self.nlev

    def estimate_memory_bytes(self, chunk_levels: int) -> dict[str, int]:
        return dict(self._rs.estimate_memory_bytes(int(chunk_levels)))

    def update(
        self,
        k_start: int,
        k_stop: int,
        tracer: Any,
        *,
        delp: Any = None,
        emit_pwch: bool = False,
    ) -> np.ndarray | None:
        cl = int(k_stop) - int(k_start)
        tr_2d = _reshape_chunk_to_2d(tracer, self.ncol, cl, self._vertical_axis)
        dp_2d = (
            _reshape_chunk_to_2d(delp, self.ncol, cl, self._vertical_axis)
            if delp is not None
            else None
        )
        out = self._rs.update(
            int(k_start),
            int(k_stop),
            tr_2d,
            dp_2d,
            emit_pwch=bool(emit_pwch),
        )
        if out is None:
            return None
        arr = np.asarray(out)
        if self._spatial_shape is not None:
            return arr.reshape(*self._spatial_shape, arr.shape[-1])
        return arr

    def finalize(self, consume: bool = False, *, as_xarray: bool = False) -> Any:
        out = np.asarray(self._rs.finalize(consume=bool(consume)))
        if self._spatial_shape is not None:
            out = out.reshape(self._spatial_shape)
        if not as_xarray:
            return out
        xr_mod = import_xarray()
        dims = self._spatial_dims or tuple(f"dim_{i}" for i in range(out.ndim))
        coords = self._spatial_coords or {}
        return xr_mod.DataArray(
            out,
            dims=dims,
            coords=coords,
            attrs=dict(_HYBRID_DYN_FIELD_ATTRS["tco3"]),
            name="tco3",
        )

    def reset(self) -> None:
        self._rs.reset()
