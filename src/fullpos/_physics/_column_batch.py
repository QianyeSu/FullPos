"""Shared multi-field column batch execution, lazy chunking, and CF wrapping helpers."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from functools import partial
from typing import Any

import numpy as np

from .._resource_budget import (
    PlannerPolicy,
    ResourceBudget,
    map_blocks_with_context,
    resource_budget,
    scoped_threads,
)
from .._units import (
    PintContext,
    convert_to_si,
    merge_pint_context,
    wrap_pint_output,
)
from .._vertical._stream_dispatch import resolve_leading_slab_chunks
from .._vertical.constants import format_history_with_constants
from .._xarray_compat import import_xarray, is_dask_array, is_dataarray
from ..metadata import append_history
from ._dispatch import (
    _align_3d_input,
    _align_half_level_input,
    _align_surface_input,
    _apply_dict_field_attrs,
    _chunk_to_2d,
    _extract_eager_array,
    _extract_eager_column_item,
    _extract_eager_column_sfc,
    _extract_sfc_flat,
    _has_lazy_storage,
    _is_nan_val,
    _merge_budget_policy,
    _pack_boxed_tuple,
    _pack_vertical_2d,
    _resolve_column_primary,
    _resolve_work_dtype,
    _restore_3d_from_2d,
    _run_eager_column_slabs,
    _to_lazy_block_array,
    _unpack_boxed_slot,
    _unpack_vertical_2d,
    _validate_shared_dataarray_coords,
    preserve_coords,
)

_BOOL_DTYPE = np.dtype(np.bool_)
_I32_DTYPE = np.dtype(np.int32)
_U8_DTYPE = np.dtype(np.uint8)
_U32_DTYPE = np.dtype(np.uint32)
_F64_DTYPE = np.dtype(np.float64)
_align_column_sfc = _align_surface_input


def _dtype_from_kind(kind: str, work_dtype: np.dtype[Any]) -> np.dtype[Any]:
    if kind == "float":
        return work_dtype
    if kind == "f64":
        return _F64_DTYPE
    if kind == "bool":
        return _BOOL_DTYPE
    if kind == "i32":
        return _I32_DTYPE
    if kind == "u8":
        return _U8_DTYPE
    if kind == "u32":
        return _U32_DTYPE
    raise ValueError(f"unsupported physics dtype kind {kind!r}")


_chunk_to_col_lev = partial(_pack_vertical_2d, layout="col_lev")
_restore_3d_from_col_lev = partial(_unpack_vertical_2d, layout="col_lev")


def _normalize_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(
            f"{name} must be a non-negative integer, got {type(value).__name__!r}"
        )
    out = int(value)
    if out < 0:
        raise ValueError(f"{name} must be >= 0, got {out}")
    return out


def _normalize_nonneg_opt_int(value: int | None, name: str) -> int | None:
    if value is None:
        return None
    return _normalize_nonneg_int(value, name)


def _apply_field_attrs(
    result: dict[str, Any],
    field_attrs: Mapping[str, dict[str, str]],
    *,
    keep_attrs: bool,
) -> dict[str, Any]:
    return _apply_dict_field_attrs(result, field_attrs, keep_attrs=keep_attrs)


def _any_nan_chunks(chunks_tuple: tuple[tuple[Any, ...], ...]) -> bool:
    return any(_is_nan_val(sz) for dim_c in chunks_tuple for sz in dim_c)


def _raw_chunk_sizes(item: Any) -> tuple[tuple[Any, ...], ...] | None:
    if item is None:
        return None
    if is_dataarray(item) and is_dask_array(item.data):
        return tuple(
            tuple(x if math.isnan(x) else int(x) for x in c) for c in item.data.chunks
        )
    if is_dask_array(item):
        return tuple(
            tuple(x if math.isnan(x) else int(x) for x in c) for c in item.chunks
        )
    return None


def _find_spatial_chunks(
    primary: Any,
    v_axis: int,
    full_items: Sequence[Any],
    half_items: Sequence[Any],
    sfc_items: Sequence[Any],
    *,
    prefer_unknown: bool = False,
) -> tuple[tuple[Any, ...], ...]:
    import dask.array as lazy_da

    primary_ndim = len(primary.shape)
    candidates: list[tuple[tuple[Any, ...], ...]] = []
    for item in (primary, *full_items, *half_items):
        rc = _raw_chunk_sizes(item)
        if rc is not None and len(rc) == primary_ndim:
            candidates.append(tuple(c for ax, c in enumerate(rc) if ax != v_axis))
    for item in sfc_items:
        rc = _raw_chunk_sizes(item)
        if rc is not None and len(rc) == primary_ndim - 1:
            candidates.append(rc)

    if prefer_unknown:
        for sp_c in candidates:
            if _any_nan_chunks(sp_c):
                return sp_c
    if candidates:
        return candidates[0]

    lazy_prim = _to_lazy_block_array(primary, lazy_da, "auto").rechunk({v_axis: -1})
    return tuple(c for ax, c in enumerate(lazy_prim.chunks) if ax != v_axis)


def _resolve_known_spatial_chunks(
    primary: Any,
    v_axis: int,
    full_specs: Sequence[tuple[str, Any, str]],
    half_specs: Sequence[tuple[str, Any, str]],
    sfc_specs: Sequence[tuple[str, Any, str]],
) -> (
    tuple[
        tuple[tuple[int, ...], ...],
        tuple[tuple[int, ...], ...],
        list[tuple[str, Any, str]],
        list[tuple[str, Any, str]],
        list[tuple[str, Any, str]],
    ]
    | None
):
    import dask.array as lazy_da

    sp_chunks = _find_spatial_chunks(
        primary,
        v_axis,
        [it for _, it, _ in full_specs],
        [it for _, it, _ in half_specs],
        [it for _, it, _ in sfc_specs],
        prefer_unknown=False,
    )
    if _any_nan_chunks(sp_chunks):
        return None
    v_chunks: tuple[Any, ...] = (*sp_chunks[:v_axis], -1, *sp_chunks[v_axis:])

    def _rechunk_group(
        items: Sequence[tuple[str, Any, str]], target: Any
    ) -> list[tuple[str, Any, str]] | None:
        out: list[tuple[str, Any, str]] = []
        for name, item, dkind in items:
            if item is None:
                out.append((name, None, dkind))
                continue
            arr = _to_lazy_block_array(item, lazy_da, target)
            if _any_nan_chunks(arr.chunks):
                return None
            out.append((name, arr.rechunk(target), dkind))
        return out

    prep_full = _rechunk_group(full_specs, v_chunks)
    prep_half = _rechunk_group(half_specs, v_chunks)
    prep_sfc = _rechunk_group(sfc_specs, sp_chunks if sp_chunks else ())
    if prep_full is None or prep_half is None or prep_sfc is None:
        return None

    ref_item = next((a for _, a, _ in (*prep_full, *prep_half) if a is not None), None)
    assert ref_item is not None
    ref_chunks = ref_item.chunks
    resolved_sp = tuple(c for ax, c in enumerate(ref_chunks) if ax != v_axis)
    return ref_chunks, resolved_sp, prep_full, prep_half, prep_sfc


def _rechunk_single_block_axes(
    arr: Any, axis_pairs: Sequence[tuple[int, tuple[Any, ...]]]
) -> Any:
    updates = {
        ax: -1
        for ax, target in axis_pairs
        if len(target) == 1 and len(arr.chunks[ax]) != 1
    }
    return arr.rechunk(updates) if updates else arr


def _build_unknown_chunk_outputs(
    primary: Any,
    v_axis: int,
    nlev: int,
    work_dtype: np.dtype[Any],
    full_specs: Sequence[tuple[str, Any, str]],
    half_specs: Sequence[tuple[str, Any, str]],
    sfc_specs: Sequence[tuple[str, Any, str]],
    output_specs: Sequence[tuple[str, str, str]],
    run_block: Callable[..., tuple[np.ndarray, ...]],
    *,
    subcolumn_count: int | None = None,
) -> dict[str, Any]:

    sp_chunks = _find_spatial_chunks(
        primary,
        v_axis,
        [it for _, it, _ in full_specs],
        [it for _, it, _ in half_specs],
        [it for _, it, _ in sfc_specs],
        prefer_unknown=True,
    )
    primary_ndim = len(primary.shape)
    sp_axes = [ax for ax in range(primary_ndim) if ax != v_axis]
    expand_idx = tuple(
        None if ax == v_axis else slice(None) for ax in range(primary_ndim)
    )
    full_chunks = (*sp_chunks[:v_axis], (nlev,), *sp_chunks[v_axis:])
    half_chunks = (*sp_chunks[:v_axis], (nlev + 1,), *sp_chunks[v_axis:])
    pack_chunks = (
        *tuple((1,) * len(c) for c in sp_chunks[:v_axis]),
        (1,),
        *tuple((1,) * len(c) for c in sp_chunks[v_axis:]),
    )
    axis_targets_nd = [(ax, sp_chunks[sp_i]) for sp_i, ax in enumerate(sp_axes)]
    axis_targets_sfc = [(sp_i, sp_chunks[sp_i]) for sp_i in range(len(sp_axes))]

    lazy_slots: list[Any] = []
    f_plan: list[tuple[bool, Any]] = []
    h_plan: list[tuple[bool, Any]] = []
    s_plan: list[tuple[bool, bool, Any]] = []

    def _register_nd(item: Any) -> tuple[bool, Any]:
        if item is None:
            return False, None
        raw = item.data if is_dataarray(item) else item
        if is_dask_array(raw):
            rechunked = (
                raw.rechunk({v_axis: -1}) if len(raw.chunks[v_axis]) != 1 else raw
            )
            rechunked = _rechunk_single_block_axes(rechunked, axis_targets_nd)
            slot = len(lazy_slots)
            lazy_slots.append(rechunked)
            return True, slot
        return False, np.asarray(raw)

    for _, item, _ in full_specs:
        f_plan.append(_register_nd(item))
    for _, item, _ in half_specs:
        h_plan.append(_register_nd(item))
    for _, item, _ in sfc_specs:
        if item is None:
            s_plan.append((False, False, None))
            continue
        raw = item.data if is_dataarray(item) else item
        if is_dask_array(raw):
            slot = len(lazy_slots)
            if raw.ndim == primary_ndim - 1 and raw.ndim > 0:
                rechunked = _rechunk_single_block_axes(raw, axis_targets_sfc)
                lazy_slots.append(rechunked[expand_idx])
                s_plan.append((True, True, slot))
            else:
                lazy_slots.append(raw)
                s_plan.append((True, False, slot))
        else:
            s_plan.append((False, False, np.asarray(raw)))

    n_lazy = len(lazy_slots)

    def _pack_block(*blocks: np.ndarray, block_info: Any = None) -> np.ndarray:
        ref_blk = next(
            (np.asarray(b) for b in blocks if np.asarray(b).ndim == primary_ndim),
            np.asarray(blocks[0]),
        )
        blk_shape = ref_blk.shape
        blk_sp = tuple(int(blk_shape[ax]) for ax in sp_axes)
        out_info = block_info[None] if isinstance(block_info, dict) else {}
        chunk_loc = out_info.get("chunk-location", (0,) * primary_ndim)
        num_chunks = out_info.get("num-chunks", (1,) * primary_ndim)

        known_locs: dict[int, tuple[int, int]] = {}
        if isinstance(block_info, dict):
            for slot_i in range(n_lazy):
                slot_info = block_info.get(slot_i)
                if not isinstance(slot_info, dict):
                    continue
                locs = slot_info.get("array-location", ())
                if len(locs) != primary_ndim:
                    continue
                for ax in sp_axes:
                    if ax in known_locs:
                        continue
                    lo, hi = locs[ax]
                    if not (_is_nan_val(lo) or _is_nan_val(hi)):
                        known_locs[ax] = (int(lo), int(hi))

        def _slice_axis(ax: int, dim_len: int) -> slice:
            if ax in known_locs:
                lo, hi = known_locs[ax]
                return slice(lo, hi)
            n_chk = int(num_chunks[ax])
            blk_len = int(blk_shape[ax])
            if n_chk == 1 or dim_len == blk_len:
                return slice(None)
            if dim_len % n_chk == 0 and (dim_len // n_chk) == blk_len:
                step = dim_len // n_chk
                c_idx = int(chunk_loc[ax])
                return slice(c_idx * step, (c_idx + 1) * step)
            raise ValueError(
                f"cannot align eager array length {dim_len} across {n_chk} unknown-size chunks on axis {ax}"
            )

        def _slice_eager_nd(arr: np.ndarray) -> np.ndarray:
            if arr.ndim != primary_ndim:
                return arr
            return arr[
                tuple(
                    slice(None) if ax == v_axis else _slice_axis(ax, int(arr.shape[ax]))
                    for ax in range(primary_ndim)
                )
            ]

        def _slice_eager_sfc(arr: np.ndarray) -> np.ndarray:
            if (
                not sp_axes
                or arr.ndim == 0
                or (arr.size == 1 and math.prod(blk_sp) > 1)
            ):
                return arr
            if arr.ndim == len(sp_axes):
                return arr[
                    tuple(
                        _slice_axis(ax, int(arr.shape[sp_i]))
                        for sp_i, ax in enumerate(sp_axes)
                    )
                ]
            return arr

        blk_full = [
            blocks[val] if is_lazy else (None if val is None else _slice_eager_nd(val))
            for is_lazy, val in f_plan
        ]
        blk_half = [
            blocks[val] if is_lazy else (None if val is None else _slice_eager_nd(val))
            for is_lazy, val in h_plan
        ]
        blk_sfc = [
            (np.squeeze(blocks[val], axis=v_axis) if expanded else blocks[val])
            if is_lazy
            else (None if val is None else _slice_eager_sfc(val))
            for is_lazy, expanded, val in s_plan
        ]
        out_tuple = run_block(blk_full, blk_half, blk_sfc, v_axis, blk_sp)
        return _pack_boxed_tuple(out_tuple, primary_ndim)

    packed = map_blocks_with_context(
        _pack_block,
        *lazy_slots,
        dtype=object,
        chunks=pack_chunks,
        meta=np.empty((1,) * primary_ndim, dtype=object),
    )

    out_arrays: dict[str, Any] = {}
    for out_i, (key, kind, okind) in enumerate(output_specs):
        out_dtype = _dtype_from_kind(okind, work_dtype)

        def _unpack_slot(pack_blk: np.ndarray, _idx: int = out_i) -> np.ndarray:
            return _unpack_boxed_slot(pack_blk, _idx)

        if kind == "sfc":
            out_arrays[key] = map_blocks_with_context(
                _unpack_slot,
                packed,
                dtype=out_dtype,
                drop_axis=[v_axis],
                chunks=sp_chunks,
                meta=np.empty((0,) * len(sp_chunks), dtype=out_dtype),
            )
        elif kind == "sub":
            assert subcolumn_count is not None
            out_arrays[key] = map_blocks_with_context(
                _unpack_slot,
                packed,
                dtype=out_dtype,
                new_axis=0,
                chunks=((subcolumn_count,), *full_chunks),
                meta=np.empty((0,) * (primary_ndim + 1), dtype=out_dtype),
            )
        else:
            target_chunks = full_chunks if kind == "full" else half_chunks
            out_arrays[key] = map_blocks_with_context(
                _unpack_slot,
                packed,
                dtype=out_dtype,
                chunks=target_chunks,
                meta=np.empty((0,) * primary_ndim, dtype=out_dtype),
            )
    return out_arrays


def _build_lazy_outputs(
    primary: Any,
    v_axis: int,
    nlev: int,
    work_dtype: np.dtype[Any],
    full_specs: Sequence[tuple[str, Any, str]],
    half_specs: Sequence[tuple[str, Any, str]],
    sfc_specs: Sequence[tuple[str, Any, str]],
    output_specs: Sequence[tuple[str, str, str]],
    run_block: Callable[..., tuple[np.ndarray, ...]],
    *,
    subcolumn_count: int | None = None,
) -> dict[str, Any]:
    import dask
    import dask.array as lazy_da

    resolved = _resolve_known_spatial_chunks(
        primary, v_axis, full_specs, half_specs, sfc_specs
    )
    if resolved is None:
        return _build_unknown_chunk_outputs(
            primary,
            v_axis,
            nlev,
            work_dtype,
            full_specs,
            half_specs,
            sfc_specs,
            output_specs,
            run_block,
            subcolumn_count=subcolumn_count,
        )

    _, sp_chunks, p_full, p_half, p_sfc = resolved
    sp_grid_shape = tuple(len(c) for c in sp_chunks)
    full_chunks = (*sp_chunks[:v_axis], (nlev,), *sp_chunks[v_axis:])
    half_chunks = (*sp_chunks[:v_axis], (nlev + 1,), *sp_chunks[v_axis:])
    sub_chunks = None if subcolumn_count is None else ((subcolumn_count,), *full_chunks)
    full_grid_shape = (*sp_grid_shape[:v_axis], 1, *sp_grid_shape[v_axis:])
    sub_grid_shape = (1, *full_grid_shape)

    d_full = [None if a is None else a.to_delayed() for _, a, _ in p_full]
    d_half = [None if a is None else a.to_delayed() for _, a, _ in p_half]
    d_sfc = [None if a is None else a.to_delayed() for _, a, _ in p_sfc]

    tile_grids: dict[str, Any] = {
        key: np.empty(
            sub_grid_shape
            if kind == "sub"
            else (sp_grid_shape if kind == "sfc" else full_grid_shape),
            dtype=object,
        )
        for key, kind, _ in output_specs
    }

    for sp_idx in np.ndindex(*sp_grid_shape):
        idx_3d = (*sp_idx[:v_axis], 0, *sp_idx[v_axis:])
        idx_4d = (0, *idx_3d)
        blk_sp = tuple(int(sp_chunks[i][sp_idx[i]]) for i in range(len(sp_grid_shape)))
        blk_full = (*blk_sp[:v_axis], nlev, *blk_sp[v_axis:])
        blk_half = (*blk_sp[:v_axis], nlev + 1, *blk_sp[v_axis:])
        blk_sub = None if subcolumn_count is None else (subcolumn_count, *blk_full)
        blk_f_args = [None if g is None else g[idx_3d] for g in d_full]
        blk_h_args = [None if g is None else g[idx_3d] for g in d_half]
        blk_s_args = [
            None if g is None else (g[()] if g.ndim == 0 else g[sp_idx]) for g in d_sfc
        ]
        d_outs = dask.delayed(run_block, nout=len(output_specs))(
            blk_f_args, blk_h_args, blk_s_args, v_axis, blk_sp
        )
        for out_i, (key, kind, okind) in enumerate(output_specs):
            if kind == "sub":
                assert blk_sub is not None
                out_shape = blk_sub
            elif kind == "full":
                out_shape = blk_full
            elif kind == "half":
                out_shape = blk_half
            else:
                out_shape = blk_sp
            tile = lazy_da.from_delayed(
                d_outs[out_i],
                shape=out_shape,
                dtype=_dtype_from_kind(okind, work_dtype),
            )
            grid = tile_grids[key]
            if grid.ndim == 0:
                grid[()] = tile
            elif kind == "sub":
                grid[idx_4d] = tile
            elif kind == "sfc":
                grid[sp_idx] = tile
            else:
                grid[idx_3d] = tile

    out_arrays: dict[str, Any] = {}
    for key, kind, _ in output_specs:
        grid = tile_grids[key]
        arr = grid.item() if grid.ndim == 0 else lazy_da.block(grid.tolist())
        if kind == "sub":
            assert sub_chunks is not None
            target_chunks: tuple[tuple[Any, ...], ...] = sub_chunks
        elif kind == "full":
            target_chunks = full_chunks
        elif kind == "half":
            target_chunks = half_chunks
        else:
            target_chunks = sp_chunks
        if kind in ("full", "half", "sub") and arr.chunks != target_chunks:
            arr = arr.rechunk(target_chunks)
        out_arrays[key] = arr
    return out_arrays


def _wrap_column_outputs(
    primary: Any,
    stitched: dict[str, Any],
    *,
    output_specs: Sequence[tuple[str, str, str]],
    field_attrs: Mapping[str, dict[str, str]],
    half_template: Any,
    vdim: str,
    ph_vdim: str | None,
    primary_is_half: bool,
    keep_attrs: bool,
    history_op: str,
    resolved_constants: Any,
) -> dict[str, Any]:
    xr_mod = import_xarray()
    wrapped: dict[str, Any] = {}
    for key, kind, _ in output_specs:
        arr = stitched[key]
        attrs = field_attrs.get(key) if keep_attrs else None
        if kind == "half":
            if primary_is_half:
                wrapped[key] = preserve_coords(
                    primary,
                    arr,
                    drop_dims=(),
                    keep_attrs=keep_attrs,
                    attrs=attrs,
                    name=key,
                    history_entry=history_op,
                    constants=resolved_constants,
                )
            elif half_template is not None and is_dataarray(half_template):
                wrapped[key] = preserve_coords(
                    half_template,
                    arr,
                    drop_dims=(),
                    keep_attrs=keep_attrs,
                    attrs=attrs,
                    name=key,
                    history_entry=history_op,
                    constants=resolved_constants,
                )
            else:
                out_vdim = ph_vdim or f"{vdim}_half"
                out_dims = tuple(
                    out_vdim if str(d) == vdim else str(d) for d in primary.dims
                )
                coords = {k: v for k, v in primary.coords.items() if vdim not in v.dims}
                da_attrs: dict[str, Any] = {}
                if keep_attrs:
                    da_attrs = dict(attrs or {})
                    da_attrs = append_history(
                        da_attrs,
                        format_history_with_constants(history_op, resolved_constants),
                    )
                wrapped[key] = xr_mod.DataArray(
                    arr, dims=out_dims, coords=coords, name=key, attrs=da_attrs
                )
        else:
            wrapped[key] = preserve_coords(
                primary,
                arr,
                drop_dims=() if kind == "full" else (vdim,),
                keep_attrs=keep_attrs,
                attrs=attrs,
                name=key,
                history_entry=history_op,
                constants=resolved_constants,
            )
    return _apply_field_attrs(wrapped, field_attrs, keep_attrs=keep_attrs)


def run_multi_field_column_op(
    primary: Any,
    *,
    full_items: Sequence[tuple[str, Any, str]],
    half_items: Sequence[tuple[str, Any, str]],
    sfc_items: Sequence[tuple[str, Any, str]],
    ref_profiles: Sequence[tuple[str, Any, int]] = (),
    pass_refs: bool = False,
    kernel: Callable[..., dict[str, np.ndarray]],
    output_specs: Sequence[tuple[str, str, str]],
    field_attrs: Mapping[str, dict[str, str]],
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
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    min_nlev: int = 1,
    primary_is_half: bool = False,
    layout: str = "lev_col",
    resolve_chunks_fn: Callable[..., Any] = resolve_leading_slab_chunks,
    input_units: Mapping[str, str | None] | None = None,
) -> dict[str, Any]:
    """Run a multi-field 3D/2D column physics operator with lazy Dask or 1x slabbed execution."""
    if layout not in ("lev_col", "col_lev"):
        raise ValueError(
            f"unsupported column layout {layout!r}; expected 'lev_col' or 'col_lev'"
        )

    pint_ctx: PintContext | None = None
    if input_units:
        converted_by_key: dict[tuple[int, str], Any] = {}
        primary_items = half_items if primary_is_half else full_items
        primary_q_spec: str | None = None
        for n, v, _ in primary_items:
            if v is primary:
                primary_q_spec = input_units.get(n)
                break

        def _conv_field(fname: str, val: Any) -> Any:
            nonlocal pint_ctx
            if val is None:
                return None
            q_spec = input_units.get(fname)
            if q_spec is None:
                return val
            cache_key = (id(val), q_spec)
            if cache_key in converted_by_key:
                return converted_by_key[cache_key]
            c_val, f_pint = convert_to_si(val, q_spec, name=fname)
            pint_ctx = merge_pint_context(pint_ctx, f_pint)
            converted_by_key[cache_key] = c_val
            return c_val

        full_items = [(n, _conv_field(n, v), dk) for n, v, dk in full_items]
        half_items = [(n, _conv_field(n, v), dk) for n, v, dk in half_items]
        sfc_items = [(n, _conv_field(n, v), dk) for n, v, dk in sfc_items]
        ref_profiles = [(n, _conv_field(n, v), off) for n, v, off in ref_profiles]
        if (
            primary_q_spec is not None
            and (id(primary), primary_q_spec) in converted_by_key
        ):
            primary = converted_by_key[(id(primary), primary_q_spec)]

    eff_budget = _merge_budget_policy(budget, policy)
    primary, is_da, primary_shape, vdim, v_axis, spatial_dims, spatial_shape, nlev = (
        _resolve_column_primary(
            primary,
            vertical_dim=vertical_dim,
            axis=axis,
            operator=operator,
            min_nlev=min_nlev,
            primary_is_half=primary_is_half,
            half_level_dim=half_level_dim,
        )
    )

    full_shape = (
        (*primary_shape[:v_axis], nlev, *primary_shape[v_axis + 1 :])
        if primary_is_half
        else primary_shape
    )
    aligned_full: list[tuple[str, Any, str]] = [
        (
            name,
            None if val is None else _align_3d_input(primary, val, full_shape, name),
            dkind,
        )
        for name, val, dkind in full_items
    ]

    aligned_half: list[tuple[str, Any, str]] = []
    half_template: Any = primary if (primary_is_half and is_da) else None
    ph_vdim_resolved: str | None = (
        vdim if (primary_is_half and is_da) else half_level_dim
    )
    for name, val, dkind in half_items:
        if val is None:
            aligned_half.append((name, None, dkind))
        elif primary_is_half and val is primary:
            aligned_half.append((name, primary, dkind))
        else:
            ah, h_dim = _align_half_level_input(
                primary,
                val,
                is_da=is_da,
                primary_shape=full_shape,
                v_axis=v_axis,
                nlev=nlev,
                spatial_dims=spatial_dims,
                half_level_dim=ph_vdim_resolved,
                name=name,
            )
            if h_dim is not None and ph_vdim_resolved is None:
                ph_vdim_resolved = h_dim
            if half_template is None and is_dataarray(ah):
                half_template = ah
            aligned_half.append((name, ah, dkind))

    aligned_sfc: list[tuple[str, Any, str]] = [
        (
            name,
            _align_surface_input(
                primary,
                val,
                is_da=is_da,
                vdim=vdim,
                spatial_dims=spatial_dims,
                spatial_shape=spatial_shape,
                name=name,
            ),
            dkind,
        )
        for name, val, dkind in sfc_items
    ]

    raw_refs: dict[str, np.ndarray] = {}
    for ref_name, ref_val, expected_offset in ref_profiles:
        if ref_val is None:
            continue
        expected_len = nlev + expected_offset
        if hasattr(ref_val, "shape"):
            ref_shape = tuple(ref_val.shape)
            if len(ref_shape) != 1 or (
                not _is_nan_val(ref_shape[0]) and int(ref_shape[0]) != expected_len
            ):
                raise ValueError(
                    f"{ref_name} must be 1D with length {expected_len}, got shape {ref_shape!r}"
                )
        if is_da and is_dataarray(ref_val):
            ref_dim = str(ref_val.dims[0])
            if expected_offset == 0:
                assert vdim is not None
                if ref_dim != vdim:
                    raise ValueError(
                        f"{ref_name} dim {ref_val.dims!r} must match vertical dim {vdim!r}"
                    )
                _validate_shared_dataarray_coords(
                    primary,
                    ref_val,
                    shared_dims={vdim},
                    label=f"primary and {ref_name}",
                )
            elif ph_vdim_resolved is not None:
                if ref_dim != ph_vdim_resolved:
                    raise ValueError(
                        f"{ref_name} dim {ref_val.dims!r} must match half-level dim {ph_vdim_resolved!r}"
                    )
                if half_template is not None and is_dataarray(half_template):
                    _validate_shared_dataarray_coords(
                        half_template,
                        ref_val,
                        shared_dims={ph_vdim_resolved},
                        label=f"half-level and {ref_name}",
                    )
            elif ref_dim == vdim or ref_dim in spatial_dims:
                raise ValueError(
                    f"{ref_name} dim {ref_val.dims!r} is incompatible with primary dims {primary.dims!r}"
                )
        arr = _extract_eager_array(ref_val)
        if arr.ndim != 1 or arr.shape[0] != expected_len:
            raise ValueError(
                f"{ref_name} must be 1D with length {expected_len}, got shape {arr.shape!r}"
            )
        raw_refs[ref_name] = arr

    float_items = [
        it
        for _, it, dk in (*aligned_full, *aligned_half, *aligned_sfc)
        if it is not None and dk == "float"
    ] + list(raw_refs.values())
    work_dtype = _resolve_work_dtype(float_items)
    refs_typed: dict[str, np.ndarray] = {
        k: np.ascontiguousarray(v, dtype=work_dtype) for k, v in raw_refs.items()
    }

    all_inputs = [
        it
        for _, it, _ in (*aligned_full, *aligned_half, *aligned_sfc)
        if it is not None
    ]
    has_lazy = any(_has_lazy_storage(item) for item in all_inputs)

    to_2d = _chunk_to_col_lev if layout == "col_lev" else _chunk_to_2d
    restore_3d = (
        _restore_3d_from_col_lev if layout == "col_lev" else _restore_3d_from_2d
    )

    def _run_block(
        blk_full: Sequence[Any],
        blk_half: Sequence[Any],
        blk_sfc: Sequence[Any],
        blk_v_axis: int,
        blk_spatial: tuple[int, ...],
    ) -> tuple[np.ndarray, ...]:
        budget_ctx = (
            resource_budget(eff_budget) if eff_budget is not None else nullcontext()
        )
        with budget_ctx, scoped_threads(num_threads):
            full_2d = {
                name: to_2d(
                    np.asarray(arr), blk_v_axis, _dtype_from_kind(dkind, work_dtype)
                )
                for (name, _, dkind), arr in zip(aligned_full, blk_full, strict=False)
                if arr is not None
            }
            half_2d = {
                name: to_2d(
                    np.asarray(arr), blk_v_axis, _dtype_from_kind(dkind, work_dtype)
                )
                for (name, _, dkind), arr in zip(aligned_half, blk_half, strict=False)
                if arr is not None
            }
            sfc_1d = {
                name: _extract_sfc_flat(
                    arr, _dtype_from_kind(dkind, work_dtype), blk_spatial
                )
                for (name, _, dkind), arr in zip(aligned_sfc, blk_sfc, strict=False)
                if arr is not None
            }
            raw_res = (
                kernel(full_2d, half_2d, sfc_1d, refs_typed)
                if (pass_refs or ref_profiles)
                else kernel(full_2d, half_2d, sfc_1d)
            )

            outs: list[np.ndarray] = []
            for key, kind, _ in output_specs:
                val = np.asarray(raw_res[key])
                if kind in ("full", "half"):
                    outs.append(restore_3d(val, blk_spatial, blk_v_axis))
                else:
                    outs.append(val.reshape(blk_spatial))
            return tuple(outs)

    if has_lazy:
        stitched = _build_lazy_outputs(
            primary,
            v_axis,
            nlev,
            work_dtype,
            aligned_full,
            aligned_half,
            aligned_sfc,
            output_specs,
            _run_block,
        )
    else:
        stitched = _run_eager_column_slabs(
            primary,
            is_da=is_da,
            primary_shape=primary_shape,
            full_shape=full_shape,
            vdim=vdim,
            v_axis=v_axis,
            nlev=nlev,
            spatial_dims=spatial_dims,
            spatial_shape=spatial_shape,
            chunks=chunks,
            n_fields=n_fields,
            itemsize=work_dtype.itemsize,
            budget=eff_budget,
            num_threads=num_threads,
            full_items=[val for _, val, _ in aligned_full],
            half_items=[val for _, val, _ in aligned_half],
            sfc_items=[val for _, val, _ in aligned_sfc],
            run_block=_run_block,
            output_specs=output_specs,
            ph_vdim_resolved=ph_vdim_resolved,
            primary_is_half=primary_is_half,
            resolve_chunks_fn=resolve_chunks_fn,
            extract_item_fn=_extract_eager_column_item,
            extract_sfc_fn=_extract_eager_column_sfc,
        )

    assert stitched is not None
    out_unit_map = (
        {key: field_attrs.get(key, {}).get("units") for key, _, _ in output_specs}
        if pint_ctx is not None
        else None
    )
    if not is_da:
        return wrap_pint_output(stitched, pint_ctx, out_unit_map)
    assert vdim is not None
    wrapped = _wrap_column_outputs(
        primary,
        stitched,
        output_specs=output_specs,
        field_attrs=field_attrs,
        half_template=half_template,
        vdim=vdim,
        ph_vdim=ph_vdim_resolved,
        primary_is_half=primary_is_half,
        keep_attrs=keep_attrs,
        history_op=history_op,
        resolved_constants=resolved_constants,
    )
    return wrap_pint_output(wrapped, pint_ctx, out_unit_map)
