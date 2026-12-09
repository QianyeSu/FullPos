"""Shared DRY vertical streaming dispatch and budget-aware slabbing helpers.

Coordinates ``StreamingVerticalInterpAccumulator``, ``AdaptiveVerticalChunker``,
``OperatorCostProfile``, and ``resolve_slab_chunk_size`` across the vertical
interpolation targets, conservative remapping, and diagnostics without importing
``xarray``, ``pandas``, or ``dask`` at module import time.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .._resource_budget import (
    _DEFAULT_PLANNER_POLICY,
    OperatorCostProfile,
    _resolve_per_worker_budget_bytes,
    get_active_resource_budget,
    resolve_budget_value,
    resolve_planner_policy_dict,
    resolve_slab_chunk_size,
    scoped_threads,
)
from .._xarray_compat import is_dataarray

if TYPE_CHECKING:
    import xarray as xr

_AUTO_CHUNK_ELEMENTS = 4_000_000
_AUTO_CHUNK_TARGET_COLS = 65_536


@dataclass(frozen=True, slots=True)
class VerticalStreamPlan:
    """Resolved vertical streaming + horizontal slabbing execution plan."""

    should_stream: bool
    v_chunk_levels: int | None
    lead_chunks: dict[str, int] | None
    storage_chunk_levels: int | None
    planned_chunk_levels: int


def _prod(dims: Sequence[int]) -> int:
    out = 1
    for d in dims:
        out *= int(d)
    return out


def _probe_system_memory_safe() -> dict[str, Any] | None:
    try:
        from .. import _fullpos_rs

        return dict(_fullpos_rs.probe_system_memory())
    except Exception:
        return None


def parse_chunks_arg(
    chunks: Any,
    vdim: str | None,
) -> tuple[int | None, dict[str, int] | None]:
    """Validate and split ``chunks`` into ``(v_chunk_explicit, lead_chunks)``."""
    if chunks is None:
        return None, None
    if isinstance(chunks, bool):
        raise ValueError("chunks must be a positive integer or mapping, not bool")
    if isinstance(chunks, int):
        iv = int(chunks)
        if iv <= 0:
            raise ValueError("chunk sizes must be positive")
        return iv, None
    if isinstance(chunks, Mapping):
        v_chunk_explicit: int | None = None
        lead: dict[str, int] = {}
        for k, v in chunks.items():
            if v is None or v == -1:
                continue
            if isinstance(v, bool):
                raise ValueError("chunk sizes must be positive integers, not bool")
            iv = int(v)
            if iv <= 0:
                raise ValueError("chunk sizes must be positive")
            ks = str(k)
            if vdim is not None and ks == vdim:
                v_chunk_explicit = iv
            else:
                lead[ks] = iv
        return v_chunk_explicit, (lead or None)
    raise TypeError(f"chunks must be a mapping, int, or None; got {type(chunks).__name__!r}")


def _detect_lazy_vertical_chunks(
    arrays: Sequence[Any],
    vdim: str,
) -> tuple[bool, int | None]:
    """Return ``(has_multi_vertical_dask_chunks, storage_chunk_levels)``."""
    has_lazy_v = False
    storage_chunk_levels: int | None = None
    for arr in arrays:
        if arr is None:
            continue
        da_chunks = getattr(arr, "chunks", None)
        dims = getattr(arr, "dims", ())
        if da_chunks is None or vdim not in dims:
            continue
        v_chunks = da_chunks[dims.index(vdim)]
        if v_chunks:
            sc = max(1, int(v_chunks[0]))
            storage_chunk_levels = sc if storage_chunk_levels is None else min(storage_chunk_levels, sc)
            if len(v_chunks) > 1:
                has_lazy_v = True
    return has_lazy_v, storage_chunk_levels


def build_vertical_operator_profile(
    *,
    name: str,
    ncol: int,
    nlev: int,
    nout: int,
    itemsize: int,
    n_input_fields: int = 1,
    n_output_fields: int = 1,
    has_seam: bool = True,
    has_hydro: bool = False,
) -> OperatorCostProfile:
    """Build an :class:`OperatorCostProfile` for vertical streaming operators."""
    eff_ncol = max(1, int(ncol))
    eff_nlev = max(1, int(nlev))
    eff_nout = max(1, int(nout))
    eff_item = max(1, int(itemsize))
    eff_in = max(1, int(n_input_fields))
    eff_out = max(1, int(n_output_fields))
    fixed_table_bytes = (eff_nlev + 1) * 16 + eff_ncol * 8
    scratch_bytes_per_unit = max(1, eff_ncol * eff_in * eff_item)
    seam_bytes = (3 * eff_in * eff_ncol * 8) if has_seam else 0
    hydro_bytes = (eff_ncol * 16) if has_hydro else 0
    output_state_bytes = max(0, eff_ncol * eff_nout * eff_item * eff_out + seam_bytes + hydro_bytes)
    return OperatorCostProfile(
        name=name,
        fixed_table_bytes=fixed_table_bytes,
        scratch_bytes_per_unit=scratch_bytes_per_unit,
        output_state_bytes=output_state_bytes,
        optimal_min_batch=16,
        optimal_max_batch=64,
        batch_axis_kind="level",
    )


def estimate_vertical_interp_memory(
    *,
    ncol: int,
    nlev: int,
    nout: int,
    chunk_levels: int,
    itemsize: int,
    n_input_fields: int = 1,
    n_output_fields: int = 1,
    has_seam: bool = True,
    has_hydro: bool = False,
) -> dict[str, int]:
    """Estimate pre-flight resident state, input slab, and peak bytes."""
    op = build_vertical_operator_profile(
        name="vertical_estimate",
        ncol=ncol,
        nlev=nlev,
        nout=nout,
        itemsize=itemsize,
        n_input_fields=n_input_fields,
        n_output_fields=n_output_fields,
        has_seam=has_seam,
        has_hydro=has_hydro,
    )
    per_level_input_bytes = op.scratch_bytes_per_unit
    per_chunk_input_bytes = max(1, int(chunk_levels)) * per_level_input_bytes
    state_bytes = op.output_state_bytes + op.fixed_table_bytes
    return {
        "state_bytes": state_bytes,
        "per_level_input_bytes": per_level_input_bytes,
        "per_chunk_input_bytes": per_chunk_input_bytes,
        "peak_bytes": state_bytes + per_chunk_input_bytes,
    }


def resolve_leading_slab_chunks(
    obj: Any,
    *,
    exclude_dims: Sequence[str],
    vdim: str | None = None,
    nout: int | None = None,
    n_fields: int = 1,
    itemsize: int | None = None,
    bk0: float | None = None,
    vertical_streaming_supported: bool = True,
    explicit_chunks: dict[str, int] | None = None,
) -> dict[str, int] | None:
    """Choose budget-bounded leading-dimension chunks without splitting excluded dims."""
    if explicit_chunks is not None:
        return explicit_chunks
    excluded = set(exclude_dims)
    leading_dims = [str(dim) for dim in obj.dims if str(dim) not in excluded]
    if not leading_dims:
        return None

    budget = get_active_resource_budget()
    policy_obj, _ = resolve_planner_policy_dict(None, budget)
    eff_policy = policy_obj if policy_obj is not None else _DEFAULT_PLANNER_POLICY
    per_worker_budget = _resolve_per_worker_budget_bytes(budget)

    nlev = max(1, int(obj.sizes[vdim])) if (vdim is not None and vdim in obj.dims) else 1
    eff_nout = max(1, int(nout)) if nout is not None else nlev
    total_size = int(getattr(obj, "size", 0))
    ncol = max(1, total_size // nlev) if total_size > 0 else 0
    if ncol <= 1:
        return None
    eff_item = (
        int(itemsize)
        if itemsize is not None
        else max(1, int(getattr(getattr(obj, "dtype", None), "itemsize", 8)))
    )
    eff_fields = max(1, int(n_fields))

    if vertical_streaming_supported:
        # Output state + seam + a modest vertical slab working set per column.
        bytes_per_col = max(
            1,
            (eff_nout + 3 * eff_fields) * max(eff_item, 8)
            + min(nlev, 16) * eff_fields * eff_item,
        )
    else:
        # Full-column monolithic operators hold all nlev levels simultaneously.
        bytes_per_col = max(1, nlev * max(eff_item, 8) * max(3, eff_fields))

    full_working_bytes = ncol * bytes_per_col
    target_cols: int | None = None
    if total_size > _AUTO_CHUNK_ELEMENTS and bk0 == 0.0:
        target_cols = _AUTO_CHUNK_TARGET_COLS

    if per_worker_budget is not None:
        allowed_bytes = max(
            bytes_per_col,
            int(per_worker_budget * float(eff_policy.slab_budget_fraction)),
        )
        if full_working_bytes > allowed_bytes:
            budget_cols = max(1, allowed_bytes // bytes_per_col)
            target_cols = budget_cols if target_cols is None else min(target_cols, budget_cols)

    if budget is not None:
        if budget.vertical_chunk_levels is not None and not vertical_streaming_supported:
            v_levels = max(1, int(budget.vertical_chunk_levels))
            if v_levels < nlev:
                v_cols = max(1, (ncol * v_levels) // nlev)
                target_cols = v_cols if target_cols is None else min(target_cols, v_cols)

        eff_min_bytes = int(
            resolve_budget_value(
                None,
                budget,
                "slab_min_chunk_bytes",
                eff_policy.slab_min_chunk_bytes,
            )
        )
        eff_target_bytes = int(
            resolve_budget_value(
                None,
                budget,
                "slab_target_bytes",
                eff_policy.slab_target_bytes,
            )
        )
        if (
            budget.policy is not None
            or budget.slab_min_chunk_bytes is not None
            or budget.slab_target_bytes is not None
        ) and full_working_bytes > eff_min_bytes:
            p_cols = max(1, eff_target_bytes // bytes_per_col)
            target_cols = p_cols if target_cols is None else min(target_cols, p_cols)

        clamp_low = True if budget.clamp_low_ram is None else bool(budget.clamp_low_ram)
        if clamp_low and eff_policy.low_ram_ceiling_bytes > 0:
            if budget.policy is not None:
                low_cap = max(
                    bytes_per_col,
                    int(eff_policy.low_ram_ceiling_bytes * float(eff_policy.slab_budget_fraction)),
                )
                if full_working_bytes > low_cap:
                    cap_cols = max(1, low_cap // bytes_per_col)
                    target_cols = cap_cols if target_cols is None else min(target_cols, cap_cols)
            if total_size > _AUTO_CHUNK_ELEMENTS:
                probe = _probe_system_memory_safe()
                if probe is not None and int(probe.get("total_bytes", 0)) <= eff_policy.low_ram_ceiling_bytes:
                    low_cols = _AUTO_CHUNK_TARGET_COLS
                    if int(probe.get("available_bytes", 0)) <= eff_policy.ultra_low_ram_ceiling_bytes:
                        low_cols = max(1, _AUTO_CHUNK_TARGET_COLS // 2)
                    target_cols = low_cols if target_cols is None else min(target_cols, low_cols)

    if target_cols is None or target_cols >= ncol:
        return None

    auto: dict[str, int] = {}
    remaining_inner = 1
    for dim_str in reversed(leading_dims):
        size = int(obj.sizes[dim_str])
        if size * remaining_inner <= target_cols:
            remaining_inner *= size
        else:
            auto[dim_str] = max(1, target_cols // remaining_inner)
            remaining_inner *= auto[dim_str]
    return auto or None


def resolve_interp_streaming_plan(
    obj: Any,
    *,
    vdim: str,
    chunks: Any,
    auto_stream: bool | None = None,
    n_fields: int = 1,
    n_output_fields: int = 1,
    nout: int = 1,
    extra_arrays: Sequence[Any] = (),
    operator_name: str = "vertical_interp",
    bk0: float | None = None,
    has_seam: bool = True,
    has_hydro: bool = False,
    allow_vertical_stream: bool = True,
) -> VerticalStreamPlan:
    """Decide whether to stream vertically and/or slab horizontally."""
    v_chunk_explicit, lead_chunks = parse_chunks_arg(chunks, vdim)
    has_lazy_v, storage_chunk_levels = _detect_lazy_vertical_chunks((obj, *extra_arrays), vdim)
    nlev = max(1, int(obj.sizes[vdim])) if vdim in obj.dims else 1
    total_size = int(getattr(obj, "size", 0))
    ncol = max(1, total_size // nlev) if total_size > 0 else 0
    itemsize = max(1, int(getattr(getattr(obj, "dtype", None), "itemsize", 8)))

    budget = get_active_resource_budget()
    policy_obj, _ = resolve_planner_policy_dict(None, budget)
    eff_policy = policy_obj if policy_obj is not None else _DEFAULT_PLANNER_POLICY
    per_worker_budget = _resolve_per_worker_budget_bytes(budget)

    op_profile = build_vertical_operator_profile(
        name=operator_name,
        ncol=ncol,
        nlev=nlev,
        nout=nout,
        itemsize=itemsize,
        n_input_fields=n_fields,
        n_output_fields=n_output_fields,
        has_seam=has_seam,
        has_hydro=has_hydro,
    )
    planned_k = resolve_slab_chunk_size(
        nlev,
        ncol,
        itemsize,
        n_active_fields=n_fields,
        chunk_size="auto",
        budget=budget,
        operator=op_profile,
        storage_chunk_levels=storage_chunk_levels,
    )

    if not allow_vertical_stream or auto_stream is False or nlev <= 1:
        should_stream = False
    elif auto_stream is True:
        should_stream = True
    else:
        should_stream = bool(
            has_lazy_v
            or (v_chunk_explicit is not None and v_chunk_explicit < nlev)
            or (planned_k < nlev)
        )
        if not should_stream and per_worker_budget is not None:
            est = estimate_vertical_interp_memory(
                ncol=ncol,
                nlev=nlev,
                nout=nout,
                chunk_levels=nlev,
                itemsize=itemsize,
                n_input_fields=n_fields,
                n_output_fields=n_output_fields,
                has_seam=has_seam,
                has_hydro=has_hydro,
            )
            threshold = max(1, int(per_worker_budget * float(eff_policy.high_watermark_ratio)))
            if est["peak_bytes"] > threshold:
                should_stream = True

    if lead_chunks is None:
        lead_chunks = resolve_leading_slab_chunks(
            obj,
            exclude_dims=(vdim,),
            vdim=vdim,
            nout=nout,
            n_fields=n_fields,
            itemsize=itemsize,
            bk0=bk0,
            vertical_streaming_supported=allow_vertical_stream,
        )

    eff_v_chunk = v_chunk_explicit
    if eff_v_chunk is None:
        if has_lazy_v and storage_chunk_levels is not None and storage_chunk_levels < nlev:
            eff_v_chunk = min(planned_k, storage_chunk_levels)
        elif planned_k < nlev:
            eff_v_chunk = planned_k

    return VerticalStreamPlan(
        should_stream=should_stream,
        v_chunk_levels=eff_v_chunk,
        lead_chunks=lead_chunks,
        storage_chunk_levels=storage_chunk_levels,
        planned_chunk_levels=planned_k,
    )


def iter_vertical_ranges(
    accumulator: Any,
    *,
    nlev: int,
    direction: str = "bottom_up",
    plan: VerticalStreamPlan | None = None,
    explicit_chunk_levels: int | None = None,
    storage_chunk_levels: int | None = None,
) -> Iterator[tuple[int, int]]:
    """Yield ``(k_start, k_stop)`` slices planned via ``AdaptiveVerticalChunker``."""
    from .streaming import AdaptiveVerticalChunker

    sc = storage_chunk_levels if storage_chunk_levels is not None else (plan.storage_chunk_levels if plan is not None else None)
    chunker = AdaptiveVerticalChunker.from_accumulator(
        accumulator,
        direction=direction,
        storage_chunk_levels=sc,
    )
    eff_explicit = (
        explicit_chunk_levels
        if explicit_chunk_levels is not None
        else (plan.v_chunk_levels if plan is not None else None)
    )
    if eff_explicit is not None:
        chunker.chunk_levels = min(nlev, max(1, int(eff_explicit)))
    elif plan is not None and plan.planned_chunk_levels < chunker.chunk_levels:
        chunker.chunk_levels = min(nlev, max(1, int(plan.planned_chunk_levels)))

    threads = getattr(chunker, "rayon_threads_per_worker", None)
    ctx = scoped_threads(threads) if threads is not None else nullcontext()
    with ctx:
        yield from chunker


def extract_chunk_strided(
    block: xr.DataArray,
    vdim: str,
    dtype: np.dtype,
) -> np.ndarray:
    """Extract a ``(n_outer, cl, n_inner)`` or ``(ncol, cl)`` chunk preserving ``dtype``."""
    v_axis = block.dims.index(vdim)
    raw = block.data if isinstance(block.data, np.ndarray) else np.asarray(block.values)
    outer = _prod(raw.shape[:v_axis])
    inner = _prod(raw.shape[v_axis + 1 :])
    cl = raw.shape[v_axis]
    contig = raw if (raw.dtype == dtype and raw.flags.c_contiguous) else np.ascontiguousarray(raw, dtype=dtype)
    if inner == 1:
        return contig.reshape((outer, cl))
    return contig.reshape((outer, cl, inner))


def unflatten_strided_output(
    native: np.ndarray,
    outer_shape: tuple[int, ...],
    inner_shape: tuple[int, ...],
    nout: int,
    out_dtype: np.dtype,
) -> np.ndarray:
    """Restore `(ncol, nout)` accumulator output to `outer_shape + (nout,) + inner_shape`."""
    arr = native if (isinstance(native, np.ndarray) and native.dtype == out_dtype) else np.asarray(native, dtype=out_dtype)
    n_outer = _prod(outer_shape)
    n_inner = _prod(inner_shape)
    if n_inner == 1:
        return arr.reshape(outer_shape + (nout,) + inner_shape)
    moved = np.moveaxis(arr.reshape((n_outer, n_inner, nout)), -1, 1)
    return moved.reshape(outer_shape + (nout,) + inner_shape)


def _stream_interp_block(
    *,
    mode: str,
    ak: np.ndarray,
    bk: np.ndarray,
    ps_flat: np.ndarray,
    target_pressures: np.ndarray,
    f0_block: xr.DataArray,
    f1_block: xr.DataArray | None,
    hybrid_dim: str,
    work_dtype: np.dtype,
    plan: VerticalStreamPlan,
    orog_flat: np.ndarray | None = None,
    constants: Any = None,
) -> Any:
    """Stream one horizontal slab bottom-up into ``StreamingVerticalInterpAccumulator``."""
    from .streaming import StreamingVerticalInterpAccumulator

    ak_eff = ak
    if (
        mode != "ppgeop"
        and ak.size > 0
        and float(ak[0]) <= 0.0
        and float(bk[0]) == 0.0
    ):
        # Match compute_pp_pressures_col's PP_PRESSURE_FLOOR (0.1 Pa) at top half-level.
        ak_eff = np.asarray(ak, dtype=np.float64).copy()
        ak_eff[0] = 0.1

    acc = StreamingVerticalInterpAccumulator.hybrid(
        mode,
        ak_eff,
        bk,
        ps_flat,
        target_pressures,
        orog=orog_flat,
        extrapolate=True,
        constants=constants,
        input_itemsize=work_dtype.itemsize,
    )
    nlev = int(f0_block.sizes[hybrid_dim])
    for ks, ke in iter_vertical_ranges(acc, nlev=nlev, direction="bottom_up", plan=plan):
        sl = {hybrid_dim: slice(ks, ke)}
        b0 = extract_chunk_strided(f0_block.isel(sl), hybrid_dim, work_dtype)
        b1 = extract_chunk_strided(f1_block.isel(sl), hybrid_dim, work_dtype) if f1_block is not None else None
        acc.update(ks, ke, b0, b1)
    return acc.finalize(consume=True)


def dispatch_scalar_interp(
    obj: xr.DataArray,
    *,
    hybrid_dim: str,
    ak: np.ndarray,
    bk: np.ndarray,
    surface_pressure: xr.DataArray,
    nout: int,
    mode: str,
    monolithic_fn: Callable[[xr.DataArray, xr.DataArray, dict[str, slice], np.ndarray, np.dtype], np.ndarray],
    target_pressures_fn: Callable[[dict[str, slice], xr.DataArray, np.ndarray], np.ndarray],
    chunks: Any,
    auto_stream: bool | None = None,
    constants: Any = None,
    extra_arrays: Sequence[Any] = (),
    bk0: float | None = None,
    operator_name: str = "vertical_interp",
) -> np.ndarray:
    """Shared scalar vertical-interpolation dispatcher (monolithic or streaming)."""
    from .pressure import (
        _flatten_surface_columns,
        _leading_chunk_selections,
        _output_selection,
        _surface_block,
        _unflatten_output_columns,
    )

    work_dtype = np.dtype(np.float32) if obj.dtype == np.float32 else np.dtype(np.float64)
    plan = resolve_interp_streaming_plan(
        obj,
        vdim=hybrid_dim,
        chunks=chunks,
        auto_stream=auto_stream,
        n_fields=1,
        n_output_fields=1,
        nout=nout,
        extra_arrays=extra_arrays,
        operator_name=operator_name,
        bk0=bk0,
    )
    out_shape = tuple(nout if dim == hybrid_dim else obj.sizes[dim] for dim in obj.dims)
    selections = list(_leading_chunk_selections(obj, hybrid_dim=hybrid_dim, chunks=plan.lead_chunks))
    single_chunk = len(selections) == 1
    out_values = None if single_chunk else np.empty(out_shape, dtype=work_dtype)

    for selection in selections:
        block = obj.isel(selection) if selection else obj
        ps_block = _surface_block(surface_pressure, selection)
        ps_flat = _flatten_surface_columns(ps_block)
        if plan.should_stream:
            tgt_p = target_pressures_fn(selection, ps_block, ps_flat)
            native = _stream_interp_block(
                mode=mode,
                ak=ak,
                bk=bk,
                ps_flat=ps_flat,
                target_pressures=tgt_p,
                f0_block=block,
                f1_block=None,
                hybrid_dim=hybrid_dim,
                work_dtype=work_dtype,
                plan=plan,
                constants=constants,
            )
        else:
            native = monolithic_fn(block, ps_block, selection, ps_flat, work_dtype)
        unflat = _unflatten_output_columns(native, block, hybrid_dim, nout)
        if single_chunk:
            out_values = unflat
        else:
            assert out_values is not None
            target = _output_selection(selection, obj, hybrid_dim=hybrid_dim, nlevels=nout)
            out_values[target] = unflat

    assert out_values is not None
    return out_values


def dispatch_wind_pair_interp(
    u: xr.DataArray,
    v: xr.DataArray,
    *,
    hybrid_dim: str,
    ak: np.ndarray,
    bk: np.ndarray,
    surface_pressure: xr.DataArray,
    nout: int,
    monolithic_fn: Callable[
        [xr.DataArray, xr.DataArray, xr.DataArray, dict[str, slice], np.ndarray, np.dtype],
        tuple[np.ndarray, np.ndarray],
    ],
    target_pressures_fn: Callable[[dict[str, slice], xr.DataArray, np.ndarray], np.ndarray],
    chunks: Any,
    auto_stream: bool | None = None,
    extra_arrays: Sequence[Any] = (),
    bk0: float | None = None,
    operator_name: str = "vertical_interp_ppuv",
) -> tuple[np.ndarray, np.ndarray]:
    """Shared wind-pair ``PPUV`` dispatcher (monolithic or streaming)."""
    from .pressure import (
        _flatten_surface_columns,
        _leading_chunk_selections,
        _output_selection,
        _surface_block,
        _unflatten_output_columns,
    )

    work_dtype = (
        np.dtype(np.float32)
        if (u.dtype == np.float32 and v.dtype == np.float32)
        else np.dtype(np.float64)
    )
    plan = resolve_interp_streaming_plan(
        u,
        vdim=hybrid_dim,
        chunks=chunks,
        auto_stream=auto_stream,
        n_fields=2,
        n_output_fields=2,
        nout=nout,
        extra_arrays=(v, *extra_arrays),
        operator_name=operator_name,
        bk0=bk0,
    )
    out_shape = tuple(nout if dim == hybrid_dim else u.sizes[dim] for dim in u.dims)
    selections = list(_leading_chunk_selections(u, hybrid_dim=hybrid_dim, chunks=plan.lead_chunks))
    single_chunk = len(selections) == 1
    u_values = None if single_chunk else np.empty(out_shape, dtype=work_dtype)
    v_values = None if single_chunk else np.empty(out_shape, dtype=work_dtype)

    for selection in selections:
        u_block = u.isel(selection) if selection else u
        v_block = v.isel(selection) if selection else v
        ps_block = _surface_block(surface_pressure, selection)
        ps_flat = _flatten_surface_columns(ps_block)
        if plan.should_stream:
            tgt_p = target_pressures_fn(selection, ps_block, ps_flat)
            u_native, v_native = _stream_interp_block(
                mode="ppuv",
                ak=ak,
                bk=bk,
                ps_flat=ps_flat,
                target_pressures=tgt_p,
                f0_block=u_block,
                f1_block=v_block,
                hybrid_dim=hybrid_dim,
                work_dtype=work_dtype,
                plan=plan,
            )
        else:
            u_native, v_native = monolithic_fn(u_block, v_block, ps_block, selection, ps_flat, work_dtype)
        u_unflat = _unflatten_output_columns(u_native, u_block, hybrid_dim, nout)
        v_unflat = _unflatten_output_columns(v_native, v_block, hybrid_dim, nout)
        if single_chunk:
            u_values = u_unflat
            v_values = v_unflat
        else:
            assert u_values is not None and v_values is not None
            target = _output_selection(selection, u, hybrid_dim=hybrid_dim, nlevels=nout)
            u_values[target] = u_unflat
            v_values[target] = v_unflat

    assert u_values is not None and v_values is not None
    return u_values, v_values


def dispatch_geopotential_interp(
    temperature: xr.DataArray,
    *,
    specific_humidity: xr.DataArray | None,
    surface_pressure: xr.DataArray,
    orography_geopotential: xr.DataArray,
    ak: np.ndarray,
    bk: np.ndarray,
    hybrid_dim: str,
    nout: int,
    height: bool,
    out_dtype: np.dtype,
    monolithic_fn: Callable[
        [xr.DataArray, xr.DataArray | None, xr.DataArray, xr.DataArray, dict[str, slice]],
        np.ndarray,
    ],
    target_pressures_fn: Callable[
        [dict[str, slice], xr.DataArray, xr.DataArray, xr.DataArray | None, xr.DataArray],
        np.ndarray,
    ],
    chunks: Any,
    auto_stream: bool | None = None,
    constants: Any = None,
    operator_name: str = "diagnose_geopotential",
) -> np.ndarray:
    """Shared ``PPGEOP`` dispatcher (monolithic or ``StreamingVerticalInterpAccumulator``)."""
    from .constants import gravity_for_constants
    from .pressure import (
        _flatten_surface_columns,
        _leading_chunk_selections,
        _output_selection,
        _surface_block,
        _unflatten_output_columns,
    )

    has_q = specific_humidity is not None
    # Upstream Rust StreamingVerticalInterpAccumulator("ppgeop") omits r_moist(q)
    # and ctstar adjustment below surface; guard vertical streaming to dry
    # above-surface calls while still honoring horizontal slabbing under budgets.
    plan = resolve_interp_streaming_plan(
        temperature,
        vdim=hybrid_dim,
        chunks=chunks,
        auto_stream=auto_stream,
        n_fields=2 if has_q else 1,
        n_output_fields=1,
        nout=nout,
        extra_arrays=(specific_humidity,) if has_q else (),
        operator_name=operator_name,
        has_hydro=True,
        allow_vertical_stream=not has_q,
    )
    out_shape = tuple(nout if dim == hybrid_dim else temperature.sizes[dim] for dim in temperature.dims)
    selections = list(_leading_chunk_selections(temperature, hybrid_dim=hybrid_dim, chunks=plan.lead_chunks))
    single_chunk = len(selections) == 1
    out_values = None if single_chunk else np.empty(out_shape, dtype=out_dtype)
    g_val = gravity_for_constants(constants)

    for selection in selections:
        t_block = temperature.isel(selection) if selection else temperature
        q_block = (
            specific_humidity.isel(selection)
            if (specific_humidity is not None and selection)
            else specific_humidity
        )
        ps_block = _surface_block(surface_pressure, selection)
        orog_block = _surface_block(orography_geopotential, selection)
        native: np.ndarray | None = None
        if plan.should_stream and q_block is None:
            tgt_p = target_pressures_fn(selection, t_block, ps_block, q_block, orog_block)
            ps_flat = _flatten_surface_columns(ps_block)
            if float(np.max(tgt_p)) <= float(np.min(ps_flat)):
                native = _stream_interp_block(
                    mode="ppgeop",
                    ak=ak,
                    bk=bk,
                    ps_flat=ps_flat,
                    target_pressures=tgt_p,
                    f0_block=t_block,
                    f1_block=None,
                    hybrid_dim=hybrid_dim,
                    work_dtype=out_dtype,
                    plan=plan,
                    orog_flat=_flatten_surface_columns(orog_block),
                    constants=constants,
                )
                if height:
                    native = (np.asarray(native, dtype=np.float64) / g_val).astype(out_dtype, copy=False)
        if native is None:
            native = monolithic_fn(t_block, q_block, ps_block, orog_block, selection)
        unflat = _unflatten_output_columns(native, t_block, hybrid_dim, nout)
        if single_chunk:
            out_values = unflat
        else:
            assert out_values is not None
            target = _output_selection(selection, temperature, hybrid_dim=hybrid_dim, nlevels=nout)
            out_values[target] = unflat

    assert out_values is not None
    return out_values


def is_streaming_dataarray(da: Any) -> bool:
    """Return ``True`` when ``da`` is a lazy/Dask-backed DataArray."""
    if not is_dataarray(da):
        return False
    if getattr(da, "chunks", None) is not None:
        return True
    var = getattr(da, "variable", None)
    return var is not None and getattr(var, "_in_memory", True) is False


__all__ = [
    "VerticalStreamPlan",
    "build_vertical_operator_profile",
    "dispatch_geopotential_interp",
    "dispatch_scalar_interp",
    "dispatch_wind_pair_interp",
    "estimate_vertical_interp_memory",
    "extract_chunk_strided",
    "is_streaming_dataarray",
    "iter_vertical_ranges",
    "parse_chunks_arg",
    "resolve_interp_streaming_plan",
    "resolve_leading_slab_chunks",
    "unflatten_strided_output",
]
