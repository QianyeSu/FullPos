"""Conservative atmospheric vertical remapping by pressure thickness (1st-order & 2nd/3rd-order PPM)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from .._resource_budget import (
    _DEFAULT_PLANNER_POLICY,
    _resolve_per_worker_budget_bytes,
    get_active_resource_budget,
    resolve_planner_policy_dict,
    resolve_slab_chunk_size,
    scoped_threads,
)
from .._xarray_compat import import_xarray, is_dataarray, is_dataset, is_xarray
from ..metadata import append_history
from ..native import add_native_runtime_dir
from ._hybrid import (
    _HYBRID_DIM_CANDIDATES,
    _dataset_has_hybrid_coeffs,
    _find_hybrid_dim,
    _find_surface_pressure_in_dataset,
    _hybrid_aux_var_names,
    _normalize_surface_pressure,
    _parse_hybrid_coeffs,
    _resolve_hybrid_coeffs_from_context,
    _select_hybrid_subset,
)
from ._stream_dispatch import (
    VerticalStreamPlan,
    build_vertical_operator_profile,
    estimate_vertical_interp_memory,
    extract_chunk_strided,
    iter_vertical_ranges,
    parse_chunks_arg,
    resolve_interp_streaming_plan,
    unflatten_strided_output,
)
from .common import build_vertical_coords

if TYPE_CHECKING:
    import xarray as xr

_NATIVE_FN_CACHE: dict[str, Any] = {}

_METHOD_ALIASES: dict[str, tuple[str, int]] = {
    "conservative": ("conservative", 1),
    "conservative_1st": ("conservative", 1),
    "piecewise_constant": ("conservative", 1),
    "first_order": ("conservative", 1),
    "conservative_ppm": ("conservative_ppm", 2),
    "ppm": ("conservative_ppm", 2),
    "conservative_2nd": ("conservative_ppm", 2),
    "second_order": ("conservative_ppm", 2),
}

_VALID_OOB = frozenset({"renormalize", "nan", "clamp"})

_PRESSURE_DIM_CANDIDATES = (
    "pressure",
    "plev",
    "isobaricInPa",
    "isobaricInhPa",
)
_VERTICAL_DIM_CANDIDATES = (*_HYBRID_DIM_CANDIDATES, *_PRESSURE_DIM_CANDIDATES)


def _native_remap_fn(name: str):
    cached = _NATIVE_FN_CACHE.get(name)
    if cached is not None:
        return cached
    add_native_runtime_dir()
    from .. import _vertical_native

    fn = getattr(_vertical_native, name, None)
    if fn is None:
        from .. import _fullpos_rs

        fn = getattr(_fullpos_rs, name)
    _NATIVE_FN_CACHE[name] = fn
    return fn


def _resolve_method_and_order(
    method: str | None,
    order: int | None,
) -> tuple[str, int]:
    if method is None and order is None:
        return ("conservative_ppm", 2)
    if method is None:
        if order == 1:
            return ("conservative", 1)
        if order == 2:
            return ("conservative_ppm", 2)
        raise ValueError(f"order must be 1 or 2, got {order!r}")
    key = str(method).strip().lower()
    if key not in _METHOD_ALIASES:
        raise ValueError(
            "method must be one of 'conservative', 'conservative_1st', 'piecewise_constant', "
            f"'conservative_ppm', 'ppm', 'conservative_2nd'; got {method!r}"
        )
    canonical, resolved_order = _METHOD_ALIASES[key]
    if order is not None and int(order) != resolved_order:
        raise ValueError(
            f"conflicting method={method!r} (order={resolved_order}) and order={order!r}"
        )
    return canonical, resolved_order


def _normalize_out_of_bounds(out_of_bounds: str) -> str:
    norm = str(out_of_bounds).strip().lower()
    if norm not in _VALID_OOB:
        raise ValueError(
            f"out_of_bounds must be one of 'renormalize', 'nan', 'clamp'; got {out_of_bounds!r}"
        )
    return norm


def pressure_half_levels_from_centers(levels) -> np.ndarray:
    """Infer strictly monotonic half-level pressure interfaces from 1D layer-center pressures [Pa].

    Interior interfaces are midpoints ``0.5 * (p[k] + p[k+1])``. Outer edges extend
    by half the adjacent spacing, with the low-pressure boundary clamped at ``0.0 Pa``.
    Preserves ascending (top-to-bottom) or descending (bottom-to-top) input ordering.
    """
    arr = np.asarray(levels, dtype=np.float64).reshape(-1)
    if arr.size < 2:
        raise ValueError(
            "target_levels requires at least 2 pressure levels to infer layer interfaces; "
            "pass target_half_pressures explicitly for a single target layer"
        )
    if not np.isfinite(arr).all() or np.any(arr < 0.0):
        raise ValueError("target_levels must be finite and non-negative")
    diffs = np.diff(arr)
    if np.all(diffs > 0.0):
        asc = arr
        descending = False
    elif np.all(diffs < 0.0):
        asc = arr[::-1]
        descending = True
    else:
        raise ValueError("target_levels must be strictly monotonic")

    edges = np.empty(asc.size + 1, dtype=np.float64)
    edges[1:-1] = 0.5 * (asc[:-1] + asc[1:])
    edges[0] = max(0.0, asc[0] - 0.5 * (asc[1] - asc[0]))
    edges[-1] = asc[-1] + 0.5 * (asc[-1] - asc[-2])
    return edges[::-1].copy() if descending else edges


def _prod(dims: tuple[int, ...]) -> int:
    out = 1
    for d in dims:
        out *= d
    return out


def _view_nd_strided_3d(
    arr: np.ndarray,
    axis: int,
    work_dtype: np.dtype,
) -> tuple[np.ndarray, tuple[int, ...], tuple[int, ...], int]:
    """Zero-copy 3D `(n_outer, n, n_inner)` C-contiguous view for any vertical axis.

    Returns ``(view_3d, outer_shape, inner_shape, norm_axis)`` without transposing
    C-contiguous arrays even when ``axis != -1`` (e.g., ``(nlev, ncol)`` or
    ``(time, hybrid, values)``).
    """
    ndim = arr.ndim
    norm_axis = axis + ndim if axis < 0 else axis
    if norm_axis < 0 or norm_axis >= ndim:
        raise ValueError(f"axis {axis} is out of bounds for array of dimension {ndim}")
    outer_shape = arr.shape[:norm_axis]
    n = arr.shape[norm_axis]
    inner_shape = arr.shape[norm_axis + 1 :]
    n_outer = _prod(outer_shape)
    n_inner = _prod(inner_shape)
    contig = (
        arr
        if (arr.dtype == work_dtype and arr.flags.c_contiguous)
        else np.ascontiguousarray(arr, dtype=work_dtype)
    )
    return contig.reshape((n_outer, n, n_inner)), outer_shape, inner_shape, norm_axis


def _reshape_from_strided_3d(
    arr_3d: np.ndarray,
    outer_shape: tuple[int, ...],
    inner_shape: tuple[int, ...],
    nout: int,
) -> np.ndarray:
    return arr_3d.reshape(outer_shape + (nout,) + inner_shape)


def _prepare_surface_pressure(
    ps,
    other_shape: tuple[int, ...],
    ncol: int,
    name: str,
) -> np.ndarray:
    arr = np.asarray(ps, dtype=np.float64)
    if not other_shape:
        if arr.size != 1:
            raise ValueError(f"{name} must be a scalar or size-1 array for 1D column input, got shape {arr.shape}")
        return np.ascontiguousarray(arr.reshape((1,)), dtype=np.float64)
    if arr.shape != other_shape:
        raise ValueError(
            f"{name} shape {arr.shape} must match non-vertical values shape {other_shape}"
        )
    return np.ascontiguousarray(arr, dtype=np.float64).reshape((ncol,))


def _prepare_half_pressures(
    p_half,
    *,
    outer_shape: tuple[int, ...],
    inner_shape: tuple[int, ...],
    norm_axis: int,
    expected_n: int | None,
    name: str,
) -> tuple[np.ndarray, int]:
    arr = np.asarray(p_half)
    p_dtype = np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)
    other_shape = outer_shape + inner_shape
    if arr.ndim == 1:
        if arr.size < 2:
            raise ValueError(f"{name} must contain at least 2 half-level interfaces, got {arr.size}")
        if expected_n is not None and arr.size != expected_n:
            raise ValueError(f"{name} length {arr.size} must equal nlev + 1 ({expected_n})")
        out = arr if (arr.dtype == p_dtype and arr.flags.c_contiguous) else np.ascontiguousarray(arr, dtype=p_dtype)
        return out, int(out.size - 1)
    if arr.ndim != len(other_shape) + 1:
        raise ValueError(
            f"{name} must be 1D or have the same ndim ({len(other_shape) + 1}) as values, got {arr.ndim}D"
        )
    p_other = tuple(s for i, s in enumerate(arr.shape) if i != norm_axis)
    if p_other != other_shape:
        raise ValueError(
            f"{name} non-vertical shape {p_other} must match values non-vertical shape {other_shape}"
        )
    n_if = arr.shape[norm_axis]
    if n_if < 2:
        raise ValueError(f"{name} must contain at least 2 half-level interfaces along axis {norm_axis}")
    if expected_n is not None and n_if != expected_n:
        raise ValueError(f"{name} axis {norm_axis} size {n_if} must equal nlev + 1 ({expected_n})")
    view_3d, _, _, _ = _view_nd_strided_3d(arr, norm_axis, p_dtype)
    return view_3d, int(n_if - 1)


def _stream_conservative_block(
    *,
    outer_shape: tuple[int, ...],
    inner_shape: tuple[int, ...],
    nlev: int,
    nout: int,
    out_dtype: np.dtype,
    canonical_method: str,
    out_of_bounds: str,
    positive_definite: bool,
    src_mode: str,
    ak_src: np.ndarray | None,
    bk_src: np.ndarray | None,
    ps_s_flat: np.ndarray | None,
    p_src_1d: bool,
    p_s_in: Any,
    tgt_mode: str,
    ak_tgt: np.ndarray | None,
    bk_tgt: np.ndarray | None,
    ps_t_flat: np.ndarray | None,
    p_tgt_1d: bool,
    p_t_in: Any,
    chunk_reader,
    plan: VerticalStreamPlan,
) -> np.ndarray:
    """Stream one horizontal block top-down into ``StreamingConservativeRemapAccumulator``."""
    from .streaming import StreamingConservativeRemapAccumulator

    n_outer = _prod(outer_shape)
    n_inner = _prod(inner_shape)
    ncol = n_outer * n_inner
    acc_method = "pwc" if canonical_method == "conservative" else "ppm"

    if tgt_mode == "hybrid":
        assert ak_tgt is not None and bk_tgt is not None
        eff_ps_t = ps_s_flat if ps_t_flat is None else ps_t_flat
        assert eff_ps_t is not None
        tgt_p_half = np.ascontiguousarray(
            ak_tgt[None, :] + eff_ps_t[:, None] * bk_tgt[None, :],
            dtype=np.float64,
        )
    elif p_tgt_1d:
        tgt_p_half = np.ascontiguousarray(p_t_in, dtype=np.float64)
    else:
        tgt_p_half = np.ascontiguousarray(
            np.moveaxis(np.asarray(p_t_in, dtype=np.float64), 1, -1),
            dtype=np.float64,
        ).reshape((ncol, nout + 1))

    if src_mode == "hybrid":
        assert ak_src is not None and bk_src is not None and ps_s_flat is not None
        acc = StreamingConservativeRemapAccumulator.hybrid_to_pressures(
            ak_src,
            bk_src,
            ps_s_flat,
            tgt_p_half,
            method=acc_method,
            out_of_bounds=out_of_bounds,
            positive_definite=positive_definite,
            input_itemsize=out_dtype.itemsize,
        )
    else:
        src_1d = np.ascontiguousarray(p_s_in, dtype=np.float64) if p_src_1d else None
        acc = StreamingConservativeRemapAccumulator.pressures(
            ncol,
            nlev,
            tgt_p_half,
            src_p_half_1d=src_1d,
            method=acc_method,
            out_of_bounds=out_of_bounds,
            positive_definite=positive_definite,
            input_itemsize=out_dtype.itemsize,
        )

    for ks, ke in iter_vertical_ranges(acc, nlev=nlev, direction="top_down", plan=plan):
        val_chunk, p_src_chunk = chunk_reader(ks, ke)
        acc.update(ks, ke, val_chunk, src_p_half=p_src_chunk)
    native = acc.finalize(consume=True)
    return unflatten_strided_output(native, outer_shape, inner_shape, nout, out_dtype)


def _resolve_remap_stream_plan(
    *,
    nlev: int,
    ncol: int,
    nout: int,
    itemsize: int,
    n_fields: int,
    chunks: Any,
    auto_stream: bool | None,
) -> VerticalStreamPlan:
    v_chunk_explicit, _ = parse_chunks_arg(chunks, None)
    budget = get_active_resource_budget()
    policy_obj, _ = resolve_planner_policy_dict(None, budget)
    eff_policy = policy_obj if policy_obj is not None else _DEFAULT_PLANNER_POLICY
    per_worker_budget = _resolve_per_worker_budget_bytes(budget)

    op = build_vertical_operator_profile(
        name="conservative_remap",
        ncol=ncol,
        nlev=nlev,
        nout=nout,
        itemsize=itemsize,
        n_input_fields=n_fields,
        n_output_fields=1,
        has_seam=True,
    )
    planned_k = resolve_slab_chunk_size(
        nlev,
        ncol,
        itemsize,
        n_active_fields=n_fields,
        chunk_size="auto",
        budget=budget,
        operator=op,
    )
    if auto_stream is False or nlev <= 1:
        should_stream = False
    elif auto_stream is True:
        should_stream = True
    else:
        should_stream = bool(
            (v_chunk_explicit is not None and v_chunk_explicit < nlev) or (planned_k < nlev)
        )
        if not should_stream and per_worker_budget is not None:
            est = estimate_vertical_interp_memory(
                ncol=ncol,
                nlev=nlev,
                nout=nout,
                chunk_levels=nlev,
                itemsize=itemsize,
                n_input_fields=n_fields,
            )
            threshold = max(1, int(per_worker_budget * float(eff_policy.high_watermark_ratio)))
            if est["peak_bytes"] > threshold:
                should_stream = True
    eff_v = v_chunk_explicit if v_chunk_explicit is not None else (planned_k if planned_k < nlev else None)
    return VerticalStreamPlan(
        should_stream=should_stream,
        v_chunk_levels=eff_v,
        lead_chunks=None,
        storage_chunk_levels=None,
        planned_chunk_levels=planned_k,
    )


def _remap_array(
    values: np.ndarray,
    *,
    source_half_pressures,
    target_half_pressures,
    hybrid_coefficients,
    surface_pressure,
    target_hybrid_coefficients,
    target_surface_pressure,
    target_levels,
    canonical_method: str,
    out_of_bounds: str,
    positive_definite: bool,
    axis: int,
    chunks: Any = None,
    auto_stream: bool | None = None,
) -> np.ndarray:
    arr = np.asarray(values)
    if arr.ndim == 0:
        raise ValueError("values must be at least 1D")
    work_dtype = np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)
    vals_3d, outer_shape, inner_shape, norm_axis = _view_nd_strided_3d(arr, axis, work_dtype)
    n_outer, nlev, n_inner = vals_3d.shape
    ncol = n_outer * n_inner
    other_shape = outer_shape + inner_shape

    use_src_hybrid = hybrid_coefficients is not None
    if use_src_hybrid and source_half_pressures is not None:
        raise ValueError("specify either source_half_pressures or hybrid_coefficients, not both")
    if not use_src_hybrid and source_half_pressures is None:
        raise ValueError("either source_half_pressures or hybrid_coefficients must be provided")

    tgt_specs = sum(
        x is not None for x in (target_half_pressures, target_hybrid_coefficients, target_levels)
    )
    if tgt_specs != 1:
        raise ValueError(
            "specify exactly one of target_half_pressures, target_hybrid_coefficients, or target_levels"
        )

    if target_levels is not None:
        target_half_pressures = pressure_half_levels_from_centers(target_levels)

    if use_src_hybrid:
        if surface_pressure is None:
            raise ValueError("surface_pressure is required when hybrid_coefficients is provided")
        ak_src, bk_src = _parse_hybrid_coeffs(hybrid_coefficients)
        if ak_src.size != nlev + 1:
            raise ValueError(
                f"source hybrid coefficients length {ak_src.size} must equal nlev + 1 ({nlev + 1})"
            )
        ps_src = _prepare_surface_pressure(surface_pressure, other_shape, ncol, "surface_pressure")
        if target_hybrid_coefficients is not None:
            ak_tgt, bk_tgt = _parse_hybrid_coeffs(target_hybrid_coefficients)
            ps_tgt = (
                None
                if target_surface_pressure is None
                else _prepare_surface_pressure(
                    target_surface_pressure, other_shape, ncol, "target_surface_pressure"
                )
            )
            nout = int(ak_tgt.size - 1)
            plan = _resolve_remap_stream_plan(
                nlev=nlev, ncol=ncol, nout=nout, itemsize=work_dtype.itemsize,
                n_fields=1, chunks=chunks, auto_stream=auto_stream,
            )
            if plan.should_stream:
                return _stream_conservative_block(
                    outer_shape=outer_shape, inner_shape=inner_shape, nlev=nlev, nout=nout,
                    out_dtype=work_dtype, canonical_method=canonical_method, out_of_bounds=out_of_bounds,
                    positive_definite=positive_definite, src_mode="hybrid", ak_src=ak_src, bk_src=bk_src,
                    ps_s_flat=ps_src, p_src_1d=False, p_s_in=None, tgt_mode="hybrid",
                    ak_tgt=ak_tgt, bk_tgt=bk_tgt, ps_t_flat=ps_tgt, p_tgt_1d=False, p_t_in=None,
                    chunk_reader=lambda ks, ke: (vals_3d[:, ks:ke, :], None),
                    plan=plan,
                )
            fn = _native_remap_fn("vertical_conservative_remap_hybrid")
            out_3d = fn(
                vals_3d,
                ak_src,
                bk_src,
                ps_src,
                ak_tgt,
                bk_tgt,
                ps_tgt,
                canonical_method,
                out_of_bounds,
                positive_definite,
            )
            return _reshape_from_strided_3d(out_3d, outer_shape, inner_shape, nout)
        p_tgt, nout = _prepare_half_pressures(
            target_half_pressures,
            outer_shape=outer_shape,
            inner_shape=inner_shape,
            norm_axis=norm_axis,
            expected_n=None,
            name="target_half_pressures",
        )
        plan = _resolve_remap_stream_plan(
            nlev=nlev, ncol=ncol, nout=nout, itemsize=work_dtype.itemsize,
            n_fields=1, chunks=chunks, auto_stream=auto_stream,
        )
        if plan.should_stream:
            return _stream_conservative_block(
                outer_shape=outer_shape, inner_shape=inner_shape, nlev=nlev, nout=nout,
                out_dtype=work_dtype, canonical_method=canonical_method, out_of_bounds=out_of_bounds,
                positive_definite=positive_definite, src_mode="hybrid", ak_src=ak_src, bk_src=bk_src,
                ps_s_flat=ps_src, p_src_1d=False, p_s_in=None, tgt_mode="pressures",
                ak_tgt=None, bk_tgt=None, ps_t_flat=None, p_tgt_1d=(p_tgt.ndim == 1), p_t_in=p_tgt,
                chunk_reader=lambda ks, ke: (vals_3d[:, ks:ke, :], None),
                plan=plan,
            )
        fn = _native_remap_fn("vertical_conservative_remap_hybrid_to_pressures")
        out_3d = fn(
            vals_3d,
            ak_src,
            bk_src,
            ps_src,
            p_tgt,
            canonical_method,
            out_of_bounds,
            positive_definite,
        )
        return _reshape_from_strided_3d(out_3d, outer_shape, inner_shape, nout)

    p_src, _ = _prepare_half_pressures(
        source_half_pressures,
        outer_shape=outer_shape,
        inner_shape=inner_shape,
        norm_axis=norm_axis,
        expected_n=nlev + 1,
        name="source_half_pressures",
    )
    p_src_is_1d = p_src.ndim == 1
    if target_hybrid_coefficients is not None:
        ps_for_tgt = target_surface_pressure if target_surface_pressure is not None else surface_pressure
        if ps_for_tgt is None:
            raise ValueError(
                "target_surface_pressure (or surface_pressure) is required when target_hybrid_coefficients is provided"
            )
        ak_tgt, bk_tgt = _parse_hybrid_coeffs(target_hybrid_coefficients)
        ps_tgt = _prepare_surface_pressure(ps_for_tgt, other_shape, ncol, "target_surface_pressure")
        nout = int(ak_tgt.size - 1)
        plan = _resolve_remap_stream_plan(
            nlev=nlev, ncol=ncol, nout=nout, itemsize=work_dtype.itemsize,
            n_fields=1 if p_src_is_1d else 2, chunks=chunks, auto_stream=auto_stream,
        )
        if plan.should_stream:
            return _stream_conservative_block(
                outer_shape=outer_shape, inner_shape=inner_shape, nlev=nlev, nout=nout,
                out_dtype=work_dtype, canonical_method=canonical_method, out_of_bounds=out_of_bounds,
                positive_definite=positive_definite, src_mode="pressures", ak_src=None, bk_src=None,
                ps_s_flat=None, p_src_1d=p_src_is_1d, p_s_in=p_src, tgt_mode="hybrid",
                ak_tgt=ak_tgt, bk_tgt=bk_tgt, ps_t_flat=ps_tgt, p_tgt_1d=False, p_t_in=None,
                chunk_reader=lambda ks, ke: (
                    vals_3d[:, ks:ke, :],
                    None if p_src_is_1d else p_src[:, ks : ke + 1, :],
                ),
                plan=plan,
            )
        fn = _native_remap_fn("vertical_conservative_remap_pressures_to_hybrid")
        out_3d = fn(
            vals_3d,
            p_src,
            ak_tgt,
            bk_tgt,
            ps_tgt,
            canonical_method,
            out_of_bounds,
            positive_definite,
        )
        return _reshape_from_strided_3d(out_3d, outer_shape, inner_shape, nout)
    p_tgt, nout = _prepare_half_pressures(
        target_half_pressures,
        outer_shape=outer_shape,
        inner_shape=inner_shape,
        norm_axis=norm_axis,
        expected_n=None,
        name="target_half_pressures",
    )
    plan = _resolve_remap_stream_plan(
        nlev=nlev, ncol=ncol, nout=nout, itemsize=work_dtype.itemsize,
        n_fields=1 if p_src_is_1d else 2, chunks=chunks, auto_stream=auto_stream,
    )
    if plan.should_stream:
        return _stream_conservative_block(
            outer_shape=outer_shape, inner_shape=inner_shape, nlev=nlev, nout=nout,
            out_dtype=work_dtype, canonical_method=canonical_method, out_of_bounds=out_of_bounds,
            positive_definite=positive_definite, src_mode="pressures", ak_src=None, bk_src=None,
            ps_s_flat=None, p_src_1d=p_src_is_1d, p_s_in=p_src, tgt_mode="pressures",
            ak_tgt=None, bk_tgt=None, ps_t_flat=None, p_tgt_1d=(p_tgt.ndim == 1), p_t_in=p_tgt,
            chunk_reader=lambda ks, ke: (
                vals_3d[:, ks:ke, :],
                None if p_src_is_1d else p_src[:, ks : ke + 1, :],
            ),
            plan=plan,
        )
    fn = _native_remap_fn("vertical_conservative_remap_pressures")
    out_3d = fn(
        vals_3d,
        p_src,
        p_tgt,
        canonical_method,
        out_of_bounds,
        positive_definite,
    )
    return _reshape_from_strided_3d(out_3d, outer_shape, inner_shape, nout)


def _detect_vertical_dim(obj: xr.DataArray, explicit: str | None) -> str:
    if explicit is not None:
        if explicit not in obj.dims:
            raise ValueError(
                f"vertical_dim {explicit!r} not found in DataArray dimensions {obj.dims}"
            )
        return explicit
    hdim = _find_hybrid_dim(obj)
    if hdim is not None:
        return hdim
    for candidate in _PRESSURE_DIM_CANDIDATES:
        if candidate in obj.dims:
            return candidate
    raise ValueError(
        f"could not infer vertical dimension from {obj.dims}; pass vertical_dim=... explicitly"
    )


def _normalize_da_surface_pressure(
    ps,
    reference: xr.DataArray,
    vertical_dim: str,
    xr_mod,
) -> xr.DataArray:
    if not is_dataarray(ps):
        other_dims = tuple(d for d in reference.dims if d != vertical_dim)
        arr = np.asarray(ps, dtype=np.float64)
        expected_shape = tuple(reference.sizes[d] for d in other_dims)
        if not other_dims and arr.size == 1:
            return xr_mod.DataArray(arr.reshape(()))
        if arr.shape != expected_shape:
            raise ValueError(
                f"surface_pressure shape {arr.shape} must match non-vertical shape {expected_shape}"
            )
        return xr_mod.DataArray(arr, dims=other_dims)

    ps = _normalize_surface_pressure(ps)

    if "time" in reference.dims and "time" not in ps.dims:
        raise ValueError("surface_pressure must include a time dimension when values has time")
    if "time" in reference.dims and "time" in ps.dims:
        same_time = (
            "time" in ps.coords
            and "time" in reference.coords
            and ps.sizes["time"] == reference.sizes["time"]
            and (
                ps.coords["time"].values is reference.coords["time"].values
                or np.array_equal(ps.coords["time"].values, reference.coords["time"].values)
            )
            and ("time" not in ps.indexes or ps.indexes["time"].is_unique)
        )
        if not same_time:
            try:
                ps = ps.sel(time=reference["time"])
            except Exception as exc:
                raise ValueError(
                    "surface_pressure time coordinate does not cover the input field times"
                ) from exc

    target_dims = tuple(d for d in reference.dims if d != vertical_dim)
    if set(ps.dims) != set(target_dims):
        raise ValueError(
            f"surface_pressure dims {ps.dims} must match non-vertical dims {target_dims}"
        )
    for d in target_dims:
        if ps.sizes[d] != reference.sizes[d]:
            raise ValueError(
                f"surface_pressure dimension {d!r} has size {ps.sizes[d]}, expected {reference.sizes[d]}"
            )
    return ps if ps.dims == target_dims else ps.transpose(*target_dims)


def _align_da_half_pressures(
    p_half,
    reference: xr.DataArray,
    vertical_dim: str,
    expected_n: int | None,
    name: str,
    xr_mod,
) -> tuple[bool, Any, str | None, int]:
    """Validate and align 1D or N-D half-level pressures for xarray remapping.

    Returns ``(is_1d, aligned_obj_or_ndarray, p_vdim, n_layers)``.
    """
    if not is_dataarray(p_half):
        arr = np.asarray(p_half)
        p_dtype = np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)
        if arr.ndim == 1:
            if arr.size < 2:
                raise ValueError(f"{name} must contain at least 2 half-level interfaces")
            if expected_n is not None and arr.size != expected_n:
                raise ValueError(f"{name} length {arr.size} must equal nlev + 1 ({expected_n})")
            out = (
                arr
                if (arr.dtype == p_dtype and arr.flags.c_contiguous)
                else np.ascontiguousarray(arr, dtype=p_dtype)
            )
            return True, out, None, int(out.size - 1)
        if arr.ndim != reference.ndim:
            raise ValueError(
                f"{name} must be 1D or have the same ndim ({reference.ndim}) as values, got {arr.ndim}D"
            )
        v_axis = reference.dims.index(vertical_dim)
        p_other = tuple(s for i, s in enumerate(arr.shape) if i != v_axis)
        ref_other = tuple(s for i, s in enumerate(reference.shape) if i != v_axis)
        if p_other != ref_other:
            raise ValueError(
                f"{name} non-vertical shape {p_other} must match values non-vertical shape {ref_other}"
            )
        n_if = arr.shape[v_axis]
        if n_if < 2:
            raise ValueError(f"{name} must contain at least 2 half-level interfaces")
        if expected_n is not None and n_if != expected_n:
            raise ValueError(f"{name} vertical size {n_if} must equal nlev + 1 ({expected_n})")
        p_vdim = f"__fullpos_{name}_half__"
        p_dims = tuple(p_vdim if d == vertical_dim else d for d in reference.dims)
        return False, xr_mod.DataArray(arr, dims=p_dims), p_vdim, int(n_if - 1)

    if p_half.ndim == 1:
        arr = np.asarray(p_half.values)
        p_dtype = np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)
        if arr.size < 2:
            raise ValueError(f"{name} must contain at least 2 half-level interfaces")
        if expected_n is not None and arr.size != expected_n:
            raise ValueError(f"{name} length {arr.size} must equal nlev + 1 ({expected_n})")
        out = (
            arr
            if (arr.dtype == p_dtype and arr.flags.c_contiguous)
            else np.ascontiguousarray(arr, dtype=p_dtype)
        )
        return True, out, None, int(out.size - 1)

    other_dims = tuple(d for d in reference.dims if d != vertical_dim)
    extra_dims = [d for d in p_half.dims if d not in other_dims]
    if len(extra_dims) != 1 or set(p_half.dims) - {extra_dims[0]} != set(other_dims):
        raise ValueError(
            f"{name} dims {p_half.dims} must match non-vertical dims {other_dims} plus one half-level dimension"
        )
    p_vdim = str(extra_dims[0])
    for d in other_dims:
        if p_half.sizes[d] != reference.sizes[d]:
            raise ValueError(
                f"{name} dimension {d!r} has size {p_half.sizes[d]}, expected {reference.sizes[d]}"
            )
    n_if = p_half.sizes[p_vdim]
    if n_if < 2:
        raise ValueError(f"{name} must contain at least 2 half-level interfaces")
    if expected_n is not None and n_if != expected_n:
        raise ValueError(f"{name} half-level dimension {p_vdim!r} has size {n_if}, expected {expected_n}")
    desired_dims = tuple(p_vdim if d == vertical_dim else d for d in reference.dims)
    aligned = p_half if p_half.dims == desired_dims else p_half.transpose(*desired_dims)
    return False, aligned, p_vdim, int(n_if - 1)


def _leading_chunk_selections(
    obj: xr.DataArray,
    *,
    vertical_dim: str,
    chunks: dict[str, int] | None,
):
    if chunks is None:
        yield {}
        return
    unknown = set(chunks) - set(obj.dims)
    if unknown:
        raise ValueError(f"chunks contains dimensions not present in object: {sorted(unknown)}")
    for size in chunks.values():
        if int(size) <= 0:
            raise ValueError("chunk sizes must be positive")
    chunked = []
    for dim in obj.dims:
        if dim == vertical_dim or dim not in chunks:
            continue
        size = obj.sizes[dim]
        step = int(chunks[dim])
        if step >= size:
            continue
        chunked.append(
            (dim, [slice(start, min(start + step, size)) for start in range(0, size, step)])
        )
    if not chunked:
        yield {}
        return
    selections: list[dict[str, slice]] = [{}]
    for dim, slices in chunked:
        selections = [dict(sel, **{str(dim): slc}) for sel in selections for slc in slices]
    yield from selections


def _view_da_strided_3d(
    obj: xr.DataArray, vdim: str, dtype: np.dtype
) -> tuple[np.ndarray, tuple[int, ...], tuple[int, ...]]:
    v_axis = obj.dims.index(vdim)
    raw = obj.data if isinstance(obj.data, np.ndarray) else np.asarray(obj.values)
    view_3d, outer_shape, inner_shape, _ = _view_nd_strided_3d(raw, v_axis, dtype)
    return view_3d, outer_shape, inner_shape


def _flatten_da_surface(ps: xr.DataArray) -> np.ndarray:
    raw = ps.data if isinstance(ps.data, np.ndarray) else np.asarray(ps.values)
    if raw.dtype == np.float64 and raw.flags.c_contiguous:
        return raw.reshape(-1)
    return np.ascontiguousarray(raw, dtype=np.float64).reshape(-1)


def _slice_aligned(obj: xr.DataArray, selection: dict[str, slice]) -> xr.DataArray:
    if not selection:
        return obj
    sub = {d: s for d, s in selection.items() if d in obj.dims}
    return obj.isel(sub) if sub else obj


def _remap_dataarray(
    obj: xr.DataArray,
    *,
    vertical_dim: str,
    target_dim: str,
    src_mode: str,
    ak_src: np.ndarray | None,
    bk_src: np.ndarray | None,
    ps_src: xr.DataArray | None,
    p_src_1d: bool,
    p_src_obj: Any,
    p_src_vdim: str | None,
    tgt_mode: str,
    ak_tgt: np.ndarray | None,
    bk_tgt: np.ndarray | None,
    ps_tgt: xr.DataArray | None,
    p_tgt_1d: bool,
    p_tgt_obj: Any,
    p_tgt_vdim: str | None,
    nout: int,
    target_coord_values: np.ndarray,
    canonical_method: str,
    out_of_bounds: str,
    positive_definite: bool,
    chunks: dict[str, int] | int | None,
    keep_attrs: bool,
    xr_mod,
    auto_stream: bool | None = None,
) -> xr.DataArray:
    if isinstance(chunks, dict):
        unknown = set(chunks) - set(obj.dims)
        if unknown:
            raise ValueError(f"chunks contains dimensions not present in object: {sorted(unknown)}")
    out_dtype = np.dtype(np.float32) if obj.dtype == np.float32 else np.dtype(np.float64)
    out_dims = tuple(target_dim if d == vertical_dim else str(d) for d in obj.dims)
    out_shape = tuple(nout if d == vertical_dim else obj.sizes[d] for d in obj.dims)
    plan = resolve_interp_streaming_plan(
        obj,
        vdim=vertical_dim,
        chunks=chunks,
        auto_stream=auto_stream,
        n_fields=1 if (src_mode == "hybrid" or p_src_1d) else 2,
        n_output_fields=1,
        nout=nout,
        extra_arrays=(p_src_obj,) if (src_mode == "pressures" and not p_src_1d) else (),
        operator_name="conservative_remap",
    )
    selections = list(_leading_chunk_selections(obj, vertical_dim=vertical_dim, chunks=plan.lead_chunks))
    single_chunk = len(selections) == 1
    out_values = None if single_chunk else np.empty(out_shape, dtype=out_dtype)

    fn: Any = None
    if not plan.should_stream:
        if src_mode == "hybrid" and tgt_mode == "hybrid":
            fn = _native_remap_fn("vertical_conservative_remap_hybrid")
        elif src_mode == "hybrid" and tgt_mode == "pressures":
            fn = _native_remap_fn("vertical_conservative_remap_hybrid_to_pressures")
        elif src_mode == "pressures" and tgt_mode == "hybrid":
            fn = _native_remap_fn("vertical_conservative_remap_pressures_to_hybrid")
        else:
            fn = _native_remap_fn("vertical_conservative_remap_pressures")

    nlev = int(obj.sizes[vertical_dim])
    v_axis = obj.dims.index(vertical_dim)
    for selection in selections:
        block = obj.isel(selection) if selection else obj
        outer_shape = block.shape[:v_axis]
        inner_shape = block.shape[v_axis + 1 :]

        if plan.should_stream:
            ps_s_flat = (
                _flatten_da_surface(_slice_aligned(ps_src, selection))
                if (src_mode == "hybrid" and ps_src is not None)
                else None
            )
            ps_t_flat = (
                None
                if ps_tgt is None
                else _flatten_da_surface(_slice_aligned(ps_tgt, selection))
            )
            p_s_blk = None
            p_s_dtype: np.dtype[Any] = np.dtype(np.float64)
            if src_mode == "pressures" and not p_src_1d:
                assert p_src_vdim is not None
                p_s_blk = _slice_aligned(p_src_obj, selection)
                p_s_dtype = np.dtype(np.float32) if p_s_blk.dtype == np.float32 else np.dtype(np.float64)
            if tgt_mode == "pressures" and not p_tgt_1d:
                assert p_tgt_vdim is not None
                p_t_blk = _slice_aligned(p_tgt_obj, selection)
                p_t_in, _, _ = _view_da_strided_3d(p_t_blk, p_tgt_vdim, np.dtype(np.float64))
            else:
                p_t_in = p_tgt_obj

            def _read_da_chunk(
                ks: int,
                ke: int,
                blk=block,
                ps_b=p_s_blk,
                ps_dt=p_s_dtype,
            ) -> tuple[np.ndarray, np.ndarray | None]:
                sub_v = extract_chunk_strided(blk.isel({vertical_dim: slice(ks, ke)}), vertical_dim, out_dtype)
                if ps_b is None:
                    return sub_v, None
                assert p_src_vdim is not None
                sub_p = extract_chunk_strided(ps_b.isel({p_src_vdim: slice(ks, ke + 1)}), p_src_vdim, ps_dt)
                return sub_v, sub_p

            unflat = _stream_conservative_block(
                outer_shape=outer_shape,
                inner_shape=inner_shape,
                nlev=nlev,
                nout=nout,
                out_dtype=out_dtype,
                canonical_method=canonical_method,
                out_of_bounds=out_of_bounds,
                positive_definite=positive_definite,
                src_mode=src_mode,
                ak_src=ak_src,
                bk_src=bk_src,
                ps_s_flat=ps_s_flat,
                p_src_1d=p_src_1d,
                p_s_in=p_src_obj if p_src_1d else None,
                tgt_mode=tgt_mode,
                ak_tgt=ak_tgt,
                bk_tgt=bk_tgt,
                ps_t_flat=ps_t_flat,
                p_tgt_1d=p_tgt_1d,
                p_t_in=p_t_in,
                chunk_reader=_read_da_chunk,
                plan=plan,
            )
            if single_chunk:
                out_values = unflat
            else:
                assert out_values is not None
                idx = tuple(
                    slice(0, nout) if d == vertical_dim else selection.get(d, slice(None))
                    for d in obj.dims
                )
                out_values[idx] = unflat
            continue

        vals_3d, outer_shape, inner_shape = _view_da_strided_3d(block, vertical_dim, out_dtype)

        if src_mode == "hybrid":
            assert ak_src is not None and bk_src is not None and ps_src is not None
            ps_s_flat = _flatten_da_surface(_slice_aligned(ps_src, selection))
            if tgt_mode == "hybrid":
                assert ak_tgt is not None and bk_tgt is not None
                ps_t_flat = (
                    None
                    if ps_tgt is None
                    else _flatten_da_surface(_slice_aligned(ps_tgt, selection))
                )
                native = fn(
                    vals_3d,
                    ak_src,
                    bk_src,
                    ps_s_flat,
                    ak_tgt,
                    bk_tgt,
                    ps_t_flat,
                    canonical_method,
                    out_of_bounds,
                    positive_definite,
                )
            else:
                if p_tgt_1d:
                    p_t_in = p_tgt_obj
                else:
                    assert p_tgt_vdim is not None
                    p_t_blk = _slice_aligned(p_tgt_obj, selection)
                    p_t_dtype = np.dtype(np.float32) if p_t_blk.dtype == np.float32 else np.dtype(np.float64)
                    p_t_in, _, _ = _view_da_strided_3d(p_t_blk, p_tgt_vdim, p_t_dtype)
                native = fn(
                    vals_3d,
                    ak_src,
                    bk_src,
                    ps_s_flat,
                    p_t_in,
                    canonical_method,
                    out_of_bounds,
                    positive_definite,
                )
        else:
            if p_src_1d:
                p_s_in = p_src_obj
            else:
                assert p_src_vdim is not None
                p_s_blk = _slice_aligned(p_src_obj, selection)
                p_s_dtype_mono: np.dtype[Any] = (
                    np.dtype(np.float32) if p_s_blk.dtype == np.float32 else np.dtype(np.float64)
                )
                p_s_in, _, _ = _view_da_strided_3d(p_s_blk, p_src_vdim, p_s_dtype_mono)
            if tgt_mode == "hybrid":
                assert ak_tgt is not None and bk_tgt is not None and ps_tgt is not None
                ps_t_flat = _flatten_da_surface(_slice_aligned(ps_tgt, selection))
                native = fn(
                    vals_3d,
                    p_s_in,
                    ak_tgt,
                    bk_tgt,
                    ps_t_flat,
                    canonical_method,
                    out_of_bounds,
                    positive_definite,
                )
            else:
                if p_tgt_1d:
                    p_t_in = p_tgt_obj
                else:
                    assert p_tgt_vdim is not None
                    p_t_blk = _slice_aligned(p_tgt_obj, selection)
                    p_t_dtype = (
                        np.dtype(np.float32) if p_t_blk.dtype == np.float32 else np.dtype(np.float64)
                    )
                    p_t_in, _, _ = _view_da_strided_3d(p_t_blk, p_tgt_vdim, p_t_dtype)
                native = fn(
                    vals_3d,
                    p_s_in,
                    p_t_in,
                    canonical_method,
                    out_of_bounds,
                    positive_definite,
                )

        unflat = _reshape_from_strided_3d(native, outer_shape, inner_shape, nout)
        if single_chunk:
            out_values = unflat
        else:
            assert out_values is not None
            idx = tuple(
                slice(0, nout) if d == vertical_dim else selection.get(d, slice(None))
                for d in obj.dims
            )
            out_values[idx] = unflat

    assert out_values is not None
    coords = build_vertical_coords(obj, out_dims, target_dim, target_coord_values)
    attrs = dict(obj.attrs) if keep_attrs else {}
    attrs["vertical_backend"] = "FULLPOS"
    attrs["vertical_remap_method"] = canonical_method
    attrs["vertical_remap_out_of_bounds"] = out_of_bounds
    if target_dim == "pressure":
        attrs["pressure_units"] = "Pa"
    if keep_attrs:
        attrs = append_history(
            attrs,
            f"fullpos vertical_conservative_remap method={canonical_method} "
            f"out_of_bounds={out_of_bounds} positive_definite={bool(positive_definite)} "
            f"target_dim={target_dim} nout={nout}",
        )
    return xr_mod.DataArray(out_values, dims=out_dims, coords=coords, attrs=attrs, name=obj.name)


def _remap_field(
    values,
    *,
    source_half_pressures,
    target_half_pressures,
    hybrid_coefficients,
    surface_pressure,
    target_hybrid_coefficients,
    target_surface_pressure,
    target_levels,
    canonical_method: str,
    out_of_bounds: str,
    positive_definite: bool,
    vertical_dim: str | None,
    target_dim: str | None,
    variables,
    chunks: dict[str, int] | int | None,
    keep_attrs: bool,
    auto_stream: bool | None = None,
):
    xr_mod = import_xarray()
    is_ds = is_dataset(values)

    if is_ds:
        if variables is None:
            aux_names = _hybrid_aux_var_names(values)
            if vertical_dim is not None:
                selected = tuple(
                    str(name)
                    for name, da in values.data_vars.items()
                    if str(name) not in aux_names and vertical_dim in da.dims
                )
            else:
                selected = tuple(
                    str(name)
                    for name, da in values.data_vars.items()
                    if str(name) not in aux_names
                    and (
                        _find_hybrid_dim(da) is not None
                        or any(cand in da.dims for cand in _PRESSURE_DIM_CANDIDATES)
                    )
                )
            if not selected:
                raise ValueError(
                    "Dataset contains no variables with a recognized vertical dimension; "
                    "pass variables=... and/or vertical_dim=..."
                )
        else:
            selected = tuple(str(v) for v in variables)
            missing = [v for v in selected if v not in values.data_vars]
            if missing:
                raise KeyError(f"variables not found in dataset: {missing}")
            if not selected:
                raise ValueError("variables must contain at least one variable name")
        reference = values[selected[0]]
    else:
        selected = ()
        reference = values

    vdim = _detect_vertical_dim(reference, vertical_dim)
    if is_ds:
        for name in selected:
            da = values[name]
            if vdim not in da.dims:
                raise ValueError(
                    f"dataset variable {name!r} does not contain vertical dimension {vdim!r}"
                )
            if da.sizes[vdim] != reference.sizes[vdim]:
                raise ValueError(
                    f"dataset variable {name!r} has {vdim}={da.sizes[vdim]}, expected {reference.sizes[vdim]}"
                )

    nlev = reference.sizes[vdim]
    has_cf_hybrid = is_ds and _dataset_has_hybrid_coeffs(values) and _find_hybrid_dim(reference) == vdim
    use_src_hybrid = hybrid_coefficients is not None or (
        source_half_pressures is None and ("GRIB_pv" in reference.attrs or has_cf_hybrid)
    )
    if source_half_pressures is not None and hybrid_coefficients is not None:
        raise ValueError("specify either source_half_pressures or hybrid_coefficients, not both")
    if not use_src_hybrid and source_half_pressures is None:
        raise ValueError(
            "either source_half_pressures, hybrid_coefficients, GRIB_pv, or CF formula_terms metadata must be provided"
        )

    tgt_specs = sum(
        x is not None for x in (target_half_pressures, target_hybrid_coefficients, target_levels)
    )
    if tgt_specs != 1:
        raise ValueError(
            "specify exactly one of target_half_pressures, target_hybrid_coefficients, or target_levels"
        )

    if target_levels is not None:
        levels_arr = np.asarray(target_levels, dtype=np.float64).reshape(-1)
        target_half_pressures = pressure_half_levels_from_centers(levels_arr)
    else:
        levels_arr = None

    if is_ds and surface_pressure is None and use_src_hybrid:
        surface_pressure = _find_surface_pressure_in_dataset(values, vertical_dim=vdim)

    ak_src: np.ndarray | None = None
    bk_src: np.ndarray | None = None
    ps_src: xr.DataArray | None = None
    p_src_1d = False
    p_src_obj: Any = None
    p_src_vdim: str | None = None

    if use_src_hybrid:
        src_mode = "hybrid"
        resolved = _resolve_hybrid_coeffs_from_context(
            reference,
            hybrid_coefficients=hybrid_coefficients,
            dataset=values if is_ds else None,
            expected_half_levels=nlev + 1,
        )
        assert resolved is not None
        ak_src, bk_src = resolved
        ak_src, bk_src = _select_hybrid_subset(
            reference, vertical_dim=vdim, ak=ak_src, bk=bk_src, expected_half=nlev + 1
        )
        if ak_src.size != nlev + 1 or bk_src.size != nlev + 1:
            raise ValueError(
                f"source hybrid coefficients length ({ak_src.size}, {bk_src.size}) must equal nlev + 1 ({nlev + 1})"
            )
        if surface_pressure is None:
            raise ValueError(
                "surface_pressure is required for hybrid vertical remapping"
            )
        ps_src = _normalize_da_surface_pressure(surface_pressure, reference, vdim, xr_mod)
    else:
        src_mode = "pressures"
        p_src_1d, p_src_obj, p_src_vdim, _ = _align_da_half_pressures(
            source_half_pressures, reference, vdim, nlev + 1, "source_half_pressures", xr_mod
        )

    ak_tgt: np.ndarray | None = None
    bk_tgt: np.ndarray | None = None
    ps_tgt: xr.DataArray | None = None
    p_tgt_1d = False
    p_tgt_obj: Any = None
    p_tgt_vdim: str | None = None

    target_coord_values: np.ndarray
    if target_hybrid_coefficients is not None:
        tgt_mode = "hybrid"
        ak_tgt, bk_tgt = _parse_hybrid_coeffs(target_hybrid_coefficients)
        nout = int(ak_tgt.size - 1)
        out_vdim = target_dim or "model_level"
        target_coord_values = np.arange(1, nout + 1, dtype=np.int32)
        if target_surface_pressure is not None:
            ps_tgt = _normalize_da_surface_pressure(target_surface_pressure, reference, vdim, xr_mod)
        elif src_mode != "hybrid":
            if surface_pressure is None:
                raise ValueError(
                    "target_surface_pressure (or surface_pressure) is required when target_hybrid_coefficients is provided"
                )
            ps_tgt = _normalize_da_surface_pressure(surface_pressure, reference, vdim, xr_mod)
    else:
        tgt_mode = "pressures"
        p_tgt_1d, p_tgt_obj, p_tgt_vdim, nout = _align_da_half_pressures(
            target_half_pressures, reference, vdim, None, "target_half_pressures", xr_mod
        )
        out_vdim = target_dim or "pressure"
        if levels_arr is not None:
            target_coord_values = levels_arr
        elif p_tgt_1d:
            edges64 = np.asarray(p_tgt_obj, dtype=np.float64)
            target_coord_values = 0.5 * (edges64[:-1] + edges64[1:])
        else:
            target_coord_values = np.arange(1, nout + 1, dtype=np.int32)

    if not is_ds:
        return _remap_dataarray(
            reference,
            vertical_dim=vdim,
            target_dim=out_vdim,
            src_mode=src_mode,
            ak_src=ak_src,
            bk_src=bk_src,
            ps_src=ps_src,
            p_src_1d=p_src_1d,
            p_src_obj=p_src_obj,
            p_src_vdim=p_src_vdim,
            tgt_mode=tgt_mode,
            ak_tgt=ak_tgt,
            bk_tgt=bk_tgt,
            ps_tgt=ps_tgt,
            p_tgt_1d=p_tgt_1d,
            p_tgt_obj=p_tgt_obj,
            p_tgt_vdim=p_tgt_vdim,
            nout=nout,
            target_coord_values=target_coord_values,
            canonical_method=canonical_method,
            out_of_bounds=out_of_bounds,
            positive_definite=positive_definite,
            chunks=chunks,
            keep_attrs=keep_attrs,
            xr_mod=xr_mod,
            auto_stream=auto_stream,
        )

    outputs: dict[str, xr.DataArray] = {}
    for name in selected:
        da = values[name]
        # Align per-variable surface/half-level arrays if dims order differs from reference.
        da_ps_src = (
            _normalize_da_surface_pressure(surface_pressure, da, vdim, xr_mod)
            if (src_mode == "hybrid" and da.dims != reference.dims)
            else ps_src
        )
        da_ps_tgt = (
            _normalize_da_surface_pressure(
                target_surface_pressure if target_surface_pressure is not None else surface_pressure,
                da,
                vdim,
                xr_mod,
            )
            if (ps_tgt is not None and da.dims != reference.dims)
            else ps_tgt
        )
        da_p_src_obj = p_src_obj
        if not p_src_1d and src_mode == "pressures" and da.dims != reference.dims:
            _, da_p_src_obj, _, _ = _align_da_half_pressures(
                source_half_pressures, da, vdim, nlev + 1, "source_half_pressures", xr_mod
            )
        da_p_tgt_obj = p_tgt_obj
        if not p_tgt_1d and tgt_mode == "pressures" and da.dims != reference.dims:
            _, da_p_tgt_obj, _, _ = _align_da_half_pressures(
                target_half_pressures, da, vdim, None, "target_half_pressures", xr_mod
            )
        outputs[name] = _remap_dataarray(
            da,
            vertical_dim=vdim,
            target_dim=out_vdim,
            src_mode=src_mode,
            ak_src=ak_src,
            bk_src=bk_src,
            ps_src=da_ps_src,
            p_src_1d=p_src_1d,
            p_src_obj=da_p_src_obj,
            p_src_vdim=p_src_vdim,
            tgt_mode=tgt_mode,
            ak_tgt=ak_tgt,
            bk_tgt=bk_tgt,
            ps_tgt=da_ps_tgt,
            p_tgt_1d=p_tgt_1d,
            p_tgt_obj=da_p_tgt_obj,
            p_tgt_vdim=p_tgt_vdim,
            nout=nout,
            target_coord_values=target_coord_values,
            canonical_method=canonical_method,
            out_of_bounds=out_of_bounds,
            positive_definite=positive_definite,
            chunks=chunks,
            keep_attrs=keep_attrs,
            xr_mod=xr_mod,
            auto_stream=auto_stream,
        )

    out_ds = xr_mod.Dataset(outputs, attrs=dict(values.attrs) if keep_attrs else {})
    # Preserve Dataset-level scalar/horizontal coordinates (e.g. CF-1.8 grid_mapping CRS).
    for cname, coord in values.coords.items():
        if cname in out_ds.coords or vdim in coord.dims:
            continue
        if all(d in out_ds.dims for d in coord.dims):
            out_ds = out_ds.assign_coords({cname: (coord.dims, coord.values, dict(coord.attrs))})
    if keep_attrs:
        out_ds.attrs = append_history(
            out_ds.attrs,
            f"fullpos vertical_conservative_remap method={canonical_method} "
            f"out_of_bounds={out_of_bounds} positive_definite={bool(positive_definite)} "
            f"target_dim={out_vdim} nout={nout}",
        )
    return out_ds


def vertical_conservative_remap(
    values,
    source_half_pressures=None,
    target_half_pressures=None,
    *,
    hybrid_coefficients=None,
    surface_pressure=None,
    target_hybrid_coefficients=None,
    target_surface_pressure=None,
    target_levels=None,
    method: str | None = None,
    order: int | None = None,
    out_of_bounds: str = "renormalize",
    positive_definite: bool = False,
    axis: int = -1,
    vertical_dim: str | None = None,
    target_dim: str | None = None,
    variables=None,
    chunks: dict[str, int] | int | None = None,
    keep_attrs: bool = True,
    num_threads: int | None = None,
    auto_stream: bool | None = None,
):
    """Conservatively remap atmospheric vertical profiles by pressure thickness.

    Executes the Pure-Rust, column-tiled (256-column L1-resident tiles), Rayon-parallel
    conservative remapping engine in ``fullpos-vertical`` preserving exact column mass
    integrals ``sum_m q_tgt[m] * dp_tgt[m] == sum_k q_src[k] * dp_src[k]`` whenever
    target pressure intervals span the source column.

    Parameters
    ----------
    values : numpy.ndarray, xarray.DataArray, or xarray.Dataset
        Input vertical field(s) with native ``float32`` or ``float64`` precision.
    source_half_pressures : array-like or xarray.DataArray, optional
        Source half-level pressure interfaces ``[p_{k-1/2}]`` [Pa] of length ``nlev + 1``
        (1D shared across columns or N-D column-varying), strictly ascending (top-to-bottom)
        or strictly descending (bottom-to-top). Mutually exclusive with ``hybrid_coefficients``.
    target_half_pressures : array-like or xarray.DataArray, optional
        Target half-level pressure interfaces ``[p_tgt_{m-1/2}]`` [Pa] of length ``nout + 1``
        (1D shared or N-D column-varying), strictly ascending or descending.
    hybrid_coefficients : tuple[array-like, array-like], xarray.Dataset, or path-like, optional
        Source hybrid half-level ``(ak, bk)`` coefficients (``p_{k+1/2} = ak + bk * sp``).
        Computed on-the-fly per column tile with zero 3D intermediate pressure allocation.
        For GRIB-backed xarray objects, ``GRIB_pv`` attrs are auto-detected if omitted.
    surface_pressure : array-like or xarray.DataArray, optional
        Source surface pressure ``sp`` [Pa] (or ``lnsp`` xarray DataArray) required for
        hybrid source grids.
    target_hybrid_coefficients : tuple[array-like, array-like], xarray.Dataset, or path-like, optional
        Target hybrid half-level ``(ak_tgt, bk_tgt)`` coefficients for direct hybrid-to-hybrid
        remapping.
    target_surface_pressure : array-like or xarray.DataArray, optional
        Optional target surface pressure ``sp_tgt`` [Pa]; defaults to ``surface_pressure``.
    target_levels : array-like, optional
        1D target pressure-layer centers [Pa] (``len >= 2``); half-level interfaces are
        inferred via :func:`pressure_half_levels_from_centers`.
    method : {"conservative_ppm", "ppm", "conservative", "piecewise_constant"}, optional
        Reconstruction scheme. Defaults to ``"conservative_ppm"`` (Colella–Woodward / Lin 2004
        monotone Piecewise Parabolic Method). Use ``"conservative"`` (or ``order=1``) for
        1st-order piecewise-constant overlap remapping.
    order : {1, 2}, optional
        Convenience numeric alias: ``1`` -> piecewise-constant, ``2`` -> PPM.
    out_of_bounds : {"renormalize", "nan", "clamp"}, default "renormalize"
        Handling of target intervals extending above model top or below surface:
        ``"renormalize"`` averages over the overlapping portion (``NaN`` if completely disjoint),
        ``"nan"`` masks any partially or fully uncovered target layer with ``NaN``,
        ``"clamp"`` pads out-of-range portions with the top/bottom boundary source value.
    positive_definite : bool, default False
        Enforce strict non-negativity (``q >= 0.0``) for moisture/tracer fields.
    axis : int, default -1
        Vertical axis for NumPy array inputs.
    vertical_dim : str, optional
        Source vertical dimension name for xarray inputs (auto-detected if omitted).
    target_dim : str, optional
        Output vertical dimension name for xarray inputs (defaults to ``"model_level"`` for
        hybrid targets and ``"pressure"`` for pressure-layer targets).
    variables : sequence of str, optional
        Subset of data variables to remap when ``values`` is an ``xarray.Dataset``.
    chunks : dict[str, int], optional
        Optional leading-dimension chunk sizes for bounded-memory xarray processing.
    keep_attrs : bool, default True
        Preserve CF attributes, horizontal/CRS ``grid_mapping`` coordinates, and append history.

    Returns
    -------
    numpy.ndarray, xarray.DataArray, or xarray.Dataset
        Conservatively remapped field(s) matching the input container type and floating precision.
    """
    canonical_method, _ = _resolve_method_and_order(method, order)
    oob = _normalize_out_of_bounds(out_of_bounds)
    pos_def = bool(positive_definite)

    with scoped_threads(num_threads):
        if is_xarray(values):
            return _remap_field(
                values,
                source_half_pressures=source_half_pressures,
                target_half_pressures=target_half_pressures,
                hybrid_coefficients=hybrid_coefficients,
                surface_pressure=surface_pressure,
                target_hybrid_coefficients=target_hybrid_coefficients,
                target_surface_pressure=target_surface_pressure,
                target_levels=target_levels,
                canonical_method=canonical_method,
                out_of_bounds=oob,
                positive_definite=pos_def,
                vertical_dim=vertical_dim,
                target_dim=target_dim,
                variables=variables,
                chunks=chunks,
                keep_attrs=keep_attrs,
                auto_stream=auto_stream,
            )

        return _remap_array(
            values,
            source_half_pressures=source_half_pressures,
            target_half_pressures=target_half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            target_hybrid_coefficients=target_hybrid_coefficients,
            target_surface_pressure=target_surface_pressure,
            target_levels=target_levels,
            canonical_method=canonical_method,
            out_of_bounds=oob,
            positive_definite=pos_def,
            axis=axis,
            chunks=chunks,
            auto_stream=auto_stream,
        )


__all__ = [
    "pressure_half_levels_from_centers",
    "vertical_conservative_remap",
]
