"""Shared multi-field column batch execution, lazy chunking, and CF wrapping helpers."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import replace as _dc_replace
from functools import partial
import math
from typing import Any

import numpy as np

from .._resource_budget import (
    PlannerPolicy,
    ResourceBudget,
    coerce_planner_policy,
    get_active_resource_budget,
    resource_budget,
    scoped_threads,
)
from .._vertical._stream_dispatch import (
    leading_chunk_selections,
    parse_chunks_arg,
    resolve_leading_slab_chunks,
    slice_aligned,
)
from .._vertical.constants import format_history_with_constants
from .._xarray_compat import import_xarray, is_dask_array, is_dataarray, is_dataset
from ..metadata import append_history
from ._dispatch import (
    _align_extra_dataarray,
    _extract_eager_array,
    _has_lazy_storage,
    _resolve_work_dtype,
    _stitch_target_into,
    _to_lazy_block_array,
    preserve_coords,
)
from .clouds_fog import _align_half_level_input
from .moist_thermo import _set_da_attrs
from .pbl import (
    _align_surface_input,
    _chunk_to_2d,
    _pack_vertical_2d,
    _resolve_vertical_layout,
    _restore_3d_from_2d,
    _slice_3d_block,
    _unpack_vertical_2d,
)

_BOOL_DTYPE = np.dtype(np.bool_)
_I32_DTYPE = np.dtype(np.int32)
_U8_DTYPE = np.dtype(np.uint8)
_U32_DTYPE = np.dtype(np.uint32)
_F64_DTYPE = np.dtype(np.float64)
_HALF_DIM_CANDIDATES = ("half_level", "level_half", "p_half", "p_h", "ilev", "ph_lev")


def _is_nan_val(val: Any) -> bool:
    return isinstance(val, float) and math.isnan(val)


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


def _extract_sfc_flat(
    raw: Any, dtype: np.dtype[Any], blk_spatial: tuple[int, ...] = ()
) -> np.ndarray:
    arr = np.asarray(raw)
    if dtype.kind in ("u", "i") and arr.dtype != dtype:
        if arr.dtype.kind == "b" or arr.dtype.kind not in ("i", "u"):
            raise TypeError(f"expected integer values for {dtype}, got dtype {arr.dtype}")
        if arr.size > 0:
            arr_min = int(np.min(arr))
            arr_max = int(np.max(arr))
            info = np.iinfo(dtype)
            if arr_min < int(info.min) or arr_max > int(info.max):
                raise ValueError(
                    f"{dtype} values must be in {int(info.min)}..={int(info.max)}, got range {arr_min}..={arr_max}"
                )
    if blk_spatial and (arr.ndim == 0 or (arr.size == 1 and math.prod(blk_spatial) > 1)):
        arr = np.broadcast_to(arr.reshape(()), blk_spatial)
    if arr.dtype != dtype or not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr, dtype=dtype)
    return arr.ravel()


def _normalize_nonneg_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be a non-negative integer, got {type(value).__name__!r}")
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
    for key, val in result.items():
        if is_dataarray(val):
            if keep_attrs and key in field_attrs:
                _set_da_attrs(val, field_attrs[key])
            if val.name != key:
                result[key] = val.rename(key)
    return result


def _any_nan_chunks(chunks_tuple: tuple[tuple[Any, ...], ...]) -> bool:
    return any(_is_nan_val(sz) for dim_c in chunks_tuple for sz in dim_c)


def _shapes_compatible(actual: tuple[Any, ...], expected: tuple[Any, ...]) -> bool:
    if len(actual) != len(expected):
        return False
    for a, b in zip(actual, expected):
        if not _is_nan_val(a) and not _is_nan_val(b) and int(a) != int(b):
            return False
    return True


def _align_column_full(primary: Any, item: Any, primary_shape: tuple[Any, ...], name: str) -> Any:
    if is_dask_array(item):
        if not _shapes_compatible(tuple(item.shape), primary_shape):
            raise ValueError(
                f"{name} shape {tuple(item.shape)!r} does not match primary shape {primary_shape!r}"
            )
        return item
    if is_dataarray(primary):
        if is_dataarray(item):
            return _align_extra_dataarray(primary, item)
        arr = _extract_eager_array(item)
        if not _shapes_compatible(arr.shape, primary_shape):
            raise ValueError(f"{name} shape {arr.shape!r} does not match primary shape {primary_shape!r}")
        return arr
    if is_dataarray(item) and is_dask_array(item.data):
        if not _shapes_compatible(tuple(item.shape), primary_shape):
            raise ValueError(
                f"{name} shape {tuple(item.shape)!r} does not match primary shape {primary_shape!r}"
            )
        return item.data
    arr = _extract_eager_array(item)
    if not _shapes_compatible(arr.shape, primary_shape):
        raise ValueError(f"{name} shape {arr.shape!r} does not match primary shape {primary_shape!r}")
    return arr


def _align_column_half(
    primary: Any,
    item: Any,
    *,
    is_da: bool,
    primary_shape: tuple[Any, ...],
    v_axis: int,
    nlev: int,
    spatial_dims: tuple[str, ...],
    half_level_dim: str | None,
    name: str,
) -> tuple[Any, str | None]:
    expected = (*primary_shape[:v_axis], nlev + 1, *primary_shape[v_axis + 1 :])
    if is_dask_array(item):
        if not _shapes_compatible(tuple(item.shape), expected):
            raise ValueError(f"{name} shape {tuple(item.shape)!r} does not match expected {expected!r}")
        return item, None
    if not is_da and is_dataarray(item) and is_dask_array(item.data):
        if not _shapes_compatible(tuple(item.shape), expected):
            raise ValueError(f"{name} shape {tuple(item.shape)!r} does not match expected {expected!r}")
        return item.data, None
    if not (is_da and is_dataarray(item)) and any(_is_nan_val(s) for s in expected):
        arr = _extract_eager_array(item)
        if not _shapes_compatible(arr.shape, expected):
            raise ValueError(f"{name} shape {arr.shape!r} does not match expected {expected!r}")
        return arr, None
    return _align_half_level_input(
        primary,
        item,
        is_da=is_da,
        primary_shape=primary_shape,
        v_axis=v_axis,
        nlev=nlev,
        spatial_dims=spatial_dims,
        half_level_dim=half_level_dim,
        name=name,
    )


def _align_column_sfc(
    primary: Any,
    item: Any,
    *,
    is_da: bool,
    vdim: str | None,
    spatial_dims: tuple[str, ...],
    spatial_shape: tuple[Any, ...],
    name: str,
) -> Any:
    if item is None:
        return None
    if is_dask_array(item) or (not is_da and is_dataarray(item) and is_dask_array(item.data)):
        raw_dask = item.data if is_dataarray(item) else item
        raw_shape = tuple(raw_dask.shape)
        if _shapes_compatible(raw_shape, spatial_shape):
            return raw_dask
        all_sp_finite = all(not _is_nan_val(s) for s in spatial_shape)
        if raw_dask.ndim == 0 or (
            all_sp_finite and math.prod(int(s) for s in spatial_shape) == 1 and raw_dask.size == 1
        ):
            if all_sp_finite:
                import dask.array as lazy_da

                return lazy_da.broadcast_to(raw_dask.reshape(()), tuple(int(s) for s in spatial_shape))
            return raw_dask
        raise ValueError(f"{name} shape {raw_shape!r} does not match spatial shape {spatial_shape!r}")
    if not (is_da and is_dataarray(item)) and any(_is_nan_val(s) for s in spatial_shape):
        arr = _extract_eager_array(item)
        if arr.ndim == 0 or arr.size == 1 or _shapes_compatible(arr.shape, spatial_shape):
            return arr
        raise ValueError(f"{name} shape {arr.shape!r} does not match spatial shape {spatial_shape!r}")
    return _align_surface_input(
        primary, item, vdim=vdim, spatial_dims=spatial_dims, spatial_shape=spatial_shape, name=name
    )


def _raw_chunk_sizes(item: Any) -> tuple[tuple[Any, ...], ...] | None:
    if item is None:
        return None
    if is_dataarray(item) and is_dask_array(item.data):
        return tuple(tuple(x if math.isnan(x) else int(x) for x in c) for c in item.data.chunks)
    if is_dask_array(item):
        return tuple(tuple(x if math.isnan(x) else int(x) for x in c) for c in item.chunks)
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
        ax: -1 for ax, target in axis_pairs if len(target) == 1 and len(arr.chunks[ax]) != 1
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
) -> dict[str, Any]:
    import dask.array as lazy_da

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
    expand_idx = tuple(None if ax == v_axis else slice(None) for ax in range(primary_ndim))
    full_chunks = (*sp_chunks[:v_axis], (nlev,), *sp_chunks[v_axis:])
    half_chunks = (*sp_chunks[:v_axis], (nlev + 1,), *sp_chunks[v_axis:])
    pack_chunks = (*tuple((1,) * len(c) for c in sp_chunks[:v_axis]), (1,), *tuple((1,) * len(c) for c in sp_chunks[v_axis:]))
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
            rechunked = raw.rechunk({v_axis: -1}) if len(raw.chunks[v_axis]) != 1 else raw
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
            if not sp_axes or arr.ndim == 0 or (arr.size == 1 and math.prod(blk_sp) > 1):
                return arr
            if arr.ndim == len(sp_axes):
                return arr[tuple(_slice_axis(ax, int(arr.shape[sp_i])) for sp_i, ax in enumerate(sp_axes))]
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
        box = np.empty((1,) * primary_ndim, dtype=object)
        box[(0,) * primary_ndim] = out_tuple
        return box

    packed = lazy_da.map_blocks(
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
            return pack_blk.item()[_idx]

        if kind == "sfc":
            out_arrays[key] = lazy_da.map_blocks(
                _unpack_slot,
                packed,
                dtype=out_dtype,
                drop_axis=[v_axis],
                chunks=sp_chunks,
                meta=np.empty((0,) * len(sp_chunks), dtype=out_dtype),
            )
        else:
            target_chunks = full_chunks if kind == "full" else half_chunks
            out_arrays[key] = lazy_da.map_blocks(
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
) -> dict[str, Any]:
    import dask
    import dask.array as lazy_da

    resolved = _resolve_known_spatial_chunks(primary, v_axis, full_specs, half_specs, sfc_specs)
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
        )

    _, sp_chunks, p_full, p_half, p_sfc = resolved
    sp_grid_shape = tuple(len(c) for c in sp_chunks)
    full_chunks = (*sp_chunks[:v_axis], (nlev,), *sp_chunks[v_axis:])
    half_chunks = (*sp_chunks[:v_axis], (nlev + 1,), *sp_chunks[v_axis:])
    full_grid_shape = (*sp_grid_shape[:v_axis], 1, *sp_grid_shape[v_axis:])

    d_full = [None if a is None else a.to_delayed() for _, a, _ in p_full]
    d_half = [None if a is None else a.to_delayed() for _, a, _ in p_half]
    d_sfc = [None if a is None else a.to_delayed() for _, a, _ in p_sfc]

    tile_grids: dict[str, Any] = {
        key: np.empty(sp_grid_shape if kind == "sfc" else full_grid_shape, dtype=object)
        for key, kind, _ in output_specs
    }

    for sp_idx in np.ndindex(*sp_grid_shape):
        idx_3d = (*sp_idx[:v_axis], 0, *sp_idx[v_axis:])
        blk_sp = tuple(int(sp_chunks[i][sp_idx[i]]) for i in range(len(sp_grid_shape)))
        blk_full = (*blk_sp[:v_axis], nlev, *blk_sp[v_axis:])
        blk_half = (*blk_sp[:v_axis], nlev + 1, *blk_sp[v_axis:])
        blk_f_args = [None if g is None else g[idx_3d] for g in d_full]
        blk_h_args = [None if g is None else g[idx_3d] for g in d_half]
        blk_s_args = [
            None if g is None else (g[()] if g.ndim == 0 else g[sp_idx]) for g in d_sfc
        ]
        d_outs = dask.delayed(run_block, nout=len(output_specs))(
            blk_f_args, blk_h_args, blk_s_args, v_axis, blk_sp
        )
        for out_i, (key, kind, okind) in enumerate(output_specs):
            out_shape = blk_full if kind == "full" else (blk_half if kind == "half" else blk_sp)
            tile = lazy_da.from_delayed(
                d_outs[out_i], shape=out_shape, dtype=_dtype_from_kind(okind, work_dtype)
            )
            grid = tile_grids[key]
            if grid.ndim == 0:
                grid[()] = tile
            elif kind == "sfc":
                grid[sp_idx] = tile
            else:
                grid[idx_3d] = tile

    out_arrays: dict[str, Any] = {}
    for key, kind, _ in output_specs:
        grid = tile_grids[key]
        arr = grid.item() if grid.ndim == 0 else lazy_da.block(grid.tolist())
        target_chunks = full_chunks if kind == "full" else (half_chunks if kind == "half" else sp_chunks)
        if kind in ("full", "half") and arr.chunks != target_chunks:
            arr = arr.rechunk(target_chunks)
        out_arrays[key] = arr
    return out_arrays


def _extract_eager_column_item(
    item: Any,
    sel: dict[str, slice],
    *,
    is_da: bool,
    dims: Sequence[str],
    vdim: str | None,
    v_axis: int,
) -> Any:
    if item is None:
        return None
    if is_da or sel:
        return _slice_3d_block(item, sel, dims=dims, vdim=vdim, v_axis=v_axis, k_slice=None)
    return _extract_eager_array(item)


def _extract_eager_column_sfc(
    item: Any,
    sel: dict[str, slice],
    *,
    is_da: bool,
    spatial_dims: tuple[str, ...],
) -> Any:
    if item is None:
        return None
    if is_da and is_dataarray(item):
        sub = slice_aligned(item, sel) if sel else item
        return _extract_eager_array(sub)
    raw = _extract_eager_array(item)
    if sel and spatial_dims and raw.ndim == len(spatial_dims):
        return raw[tuple(sel.get(d, slice(None)) for d in spatial_dims)]
    return raw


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
                out_dims = tuple(out_vdim if str(d) == vdim else str(d) for d in primary.dims)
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


def _plan_eager_leading_slabs(
    primary: Any,
    *,
    is_da: bool,
    shape: tuple[Any, ...],
    vdim: str | None,
    v_axis: int | None,
    spatial_dims: tuple[str, ...],
    chunks: Any,
    n_fields: int,
    itemsize: int,
    budget: ResourceBudget | None,
    resolve_chunks_fn: Callable[..., Any] = resolve_leading_slab_chunks,
) -> tuple[list[dict[str, slice]], tuple[str, ...], tuple[str, ...]]:
    """Plan eager leading-spatial slabs for both DataArray and NumPy inputs."""
    norm_chunks = (
        None
        if (isinstance(chunks, str) and chunks.strip().lower() == "auto")
        else chunks
    )
    if is_da:
        explicit_int, explicit_lead = parse_chunks_arg(norm_chunks, vdim)
        if (
            isinstance(norm_chunks, int)
            and explicit_int is not None
            and explicit_lead is None
            and spatial_dims
        ):
            explicit_lead = {spatial_dims[0]: explicit_int}
        plan_obj: Any = primary
        plan_vdim = vdim
        eff_dims = tuple(str(d) for d in primary.dims)
        eff_spatial_dims = spatial_dims
    else:
        explicit_int, explicit_lead = parse_chunks_arg(norm_chunks, None)
        if explicit_lead is not None:
            raise TypeError("mapping chunks require an xarray.DataArray input")
        v_name = "_v_"
        plan_vdim = v_name if v_axis is not None else None
        eff_dims = tuple(
            v_name if (v_axis is not None and i == v_axis) else f"_sp_{i}"
            for i in range(len(shape))
        )
        eff_spatial_dims = tuple(d for d in eff_dims if d != "_v_")
        explicit_lead = (
            {eff_spatial_dims[0]: explicit_int}
            if (explicit_int is not None and eff_spatial_dims)
            else None
        )
        plan_obj = (
            type(
                "_ColStub",
                (),
                {
                    "dims": eff_dims,
                    "sizes": dict(zip(eff_dims, shape)),
                    "size": math.prod(int(s) for s in shape),
                    "dtype": type("_DType", (), {"itemsize": itemsize})(),
                },
            )()
            if eff_spatial_dims
            else None
        )

    if plan_obj is None:
        return [{}], eff_dims, eff_spatial_dims
    exclude = (plan_vdim,) if plan_vdim is not None else ()
    slab_ctx = resource_budget(budget) if budget is not None else nullcontext()
    with slab_ctx:
        lead_chunks = resolve_chunks_fn(
            plan_obj,
            exclude_dims=exclude,
            vdim=plan_vdim,
            n_fields=n_fields,
            itemsize=itemsize,
            vertical_streaming_supported=False,
            explicit_chunks=explicit_lead,
        )
    selections = list(
        leading_chunk_selections(plan_obj, vertical_dim=plan_vdim, chunks=lead_chunks)
    )
    return selections, eff_dims, eff_spatial_dims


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
) -> dict[str, Any]:
    """Run a multi-field 3D/2D column physics operator with lazy Dask or 1x slabbed execution."""
    if layout not in ("lev_col", "col_lev"):
        raise ValueError(f"unsupported column layout {layout!r}; expected 'lev_col' or 'col_lev'")
    if is_dataset(primary):
        raise TypeError(f"{operator} expects an array or xarray.DataArray, not Dataset")

    eff_policy = coerce_planner_policy(policy)
    if eff_policy is not None:
        base_budget = budget if budget is not None else get_active_resource_budget()
        eff_budget: ResourceBudget | None = (
            ResourceBudget(policy=eff_policy)
            if base_budget is None
            else _dc_replace(base_budget, policy=eff_policy)
        )
    else:
        eff_budget = budget

    is_da = is_dataarray(primary)
    raw_shape = tuple(primary.shape)
    if not raw_shape:
        raise ValueError(f"{operator} requires at least 1D input")
    primary_shape: tuple[Any, ...] = tuple(
        s if _is_nan_val(s) else int(s) for s in raw_shape
    )

    layout_vdim = half_level_dim if (primary_is_half and vertical_dim is None) else vertical_dim
    if is_da and primary_is_half and layout_vdim is None:
        for cand in _HALF_DIM_CANDIDATES:
            if cand in primary.dims:
                layout_vdim = cand
                break
    vdim, v_axis, spatial_dims, spatial_shape = _resolve_vertical_layout(
        primary, primary_shape, is_da=is_da, vertical_dim=layout_vdim, axis=axis
    )
    raw_v = primary_shape[v_axis]
    if _is_nan_val(raw_v):
        raise ValueError(f"{operator} requires a known vertical dimension length")
    nlev = int(raw_v) - 1 if primary_is_half else int(raw_v)
    if nlev < min_nlev:
        raise ValueError(f"{operator} requires nlev >= {min_nlev}, got {nlev}")

    full_shape = (
        (*primary_shape[:v_axis], nlev, *primary_shape[v_axis + 1 :])
        if primary_is_half
        else primary_shape
    )
    aligned_full: list[tuple[str, Any, str]] = [
        (name, None if val is None else _align_column_full(primary, val, full_shape, name), dkind)
        for name, val, dkind in full_items
    ]

    aligned_half: list[tuple[str, Any, str]] = []
    half_template: Any = primary if (primary_is_half and is_da) else None
    ph_vdim_resolved: str | None = vdim if (primary_is_half and is_da) else half_level_dim
    for name, val, dkind in half_items:
        if val is None:
            aligned_half.append((name, None, dkind))
        elif primary_is_half and val is primary:
            aligned_half.append((name, primary, dkind))
        else:
            ah, h_dim = _align_column_half(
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
            _align_column_sfc(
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
        arr = _extract_eager_array(ref_val)
        expected_len = nlev + expected_offset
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
        it for _, it, _ in (*aligned_full, *aligned_half, *aligned_sfc) if it is not None
    ]
    has_lazy = any(_has_lazy_storage(item) for item in all_inputs)

    to_2d = _chunk_to_col_lev if layout == "col_lev" else _chunk_to_2d
    restore_3d = _restore_3d_from_col_lev if layout == "col_lev" else _restore_3d_from_2d

    def _run_block(
        blk_full: Sequence[Any],
        blk_half: Sequence[Any],
        blk_sfc: Sequence[Any],
        blk_v_axis: int,
        blk_spatial: tuple[int, ...],
    ) -> tuple[np.ndarray, ...]:
        budget_ctx = resource_budget(eff_budget) if eff_budget is not None else nullcontext()
        with budget_ctx, scoped_threads(num_threads):
            full_2d = {
                name: to_2d(np.asarray(arr), blk_v_axis, _dtype_from_kind(dkind, work_dtype))
                for (name, _, dkind), arr in zip(aligned_full, blk_full)
                if arr is not None
            }
            half_2d = {
                name: to_2d(np.asarray(arr), blk_v_axis, _dtype_from_kind(dkind, work_dtype))
                for (name, _, dkind), arr in zip(aligned_half, blk_half)
                if arr is not None
            }
            sfc_1d = {
                name: _extract_sfc_flat(arr, _dtype_from_kind(dkind, work_dtype), blk_spatial)
                for (name, _, dkind), arr in zip(aligned_sfc, blk_sfc)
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

    stitched: dict[str, Any] | None = None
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
        selections, eff_prim_dims, eff_spatial_dims = _plan_eager_leading_slabs(
            primary,
            is_da=is_da,
            shape=primary_shape,
            vdim=vdim,
            v_axis=v_axis,
            spatial_dims=spatial_dims,
            chunks=chunks,
            n_fields=n_fields,
            itemsize=work_dtype.itemsize,
            budget=eff_budget,
        )
        plan_vdim = vdim if is_da else "_v_"
        eff_half_dims = (
            (
                eff_prim_dims
                if primary_is_half
                else tuple(
                    ph_vdim_resolved or f"{vdim}_half" if str(d) == vdim else str(d)
                    for d in eff_prim_dims
                )
            )
            if is_da
            else eff_prim_dims
        )

        half_vdim_for_slice = ph_vdim_resolved or (
            f"{vdim}_half" if vdim is not None else plan_vdim
        )

        loop_budget_ctx = resource_budget(eff_budget) if eff_budget is not None else nullcontext()
        with loop_budget_ctx, scoped_threads(num_threads):
            for sel in selections:
                if sel:
                    if is_da:
                        p_blk = primary.isel(sel)
                        blk_shape = tuple(int(s) for s in p_blk.shape)
                        blk_v_axis = p_blk.dims.index(vdim) if vdim is not None else v_axis
                    else:
                        blk_shape = tuple(
                            len(range(*sel[d].indices(int(sz)))) if d in sel else int(sz)
                            for d, sz in zip(eff_prim_dims, primary_shape)
                        )
                        blk_v_axis = v_axis
                    blk_spatial = blk_shape[:blk_v_axis] + blk_shape[blk_v_axis + 1 :]
                else:
                    blk_v_axis = v_axis
                    blk_spatial = spatial_shape

                blk_full_in = [
                    _extract_eager_column_item(
                        val, sel, is_da=is_da, dims=eff_prim_dims, vdim=plan_vdim, v_axis=v_axis
                    )
                    for _, val, _ in aligned_full
                ]
                blk_half_in = [
                    _extract_eager_column_item(
                        val,
                        sel,
                        is_da=is_da,
                        dims=eff_half_dims,
                        vdim=half_vdim_for_slice,
                        v_axis=v_axis,
                    )
                    for _, val, _ in aligned_half
                ]
                blk_sfc_in = [
                    _extract_eager_column_sfc(
                        val, sel, is_da=is_da, spatial_dims=eff_spatial_dims
                    )
                    for _, val, _ in aligned_sfc
                ]

                out_tuple = _run_block(blk_full_in, blk_half_in, blk_sfc_in, blk_v_axis, blk_spatial)
                out_blk = {key: out_tuple[i] for i, (key, _, _) in enumerate(output_specs)}
                if len(selections) == 1:
                    stitched = out_blk
                    break

                if stitched is None:
                    stitched = {}
                    for key, kind, _ in output_specs:
                        if kind == "full":
                            shape_k = (*full_shape[:v_axis], nlev, *full_shape[v_axis + 1 :])
                        elif kind == "half":
                            shape_k = (*full_shape[:v_axis], nlev + 1, *full_shape[v_axis + 1 :])
                        else:
                            shape_k = spatial_shape
                        stitched[key] = np.empty(shape_k, dtype=out_blk[key].dtype)

                for key, kind, _ in output_specs:
                    dims_k = (
                        eff_prim_dims
                        if kind == "full"
                        else (eff_half_dims if kind == "half" else eff_spatial_dims)
                    )
                    target = tuple(sel.get(d, slice(None)) for d in dims_k)
                    _stitch_target_into(stitched[key], out_blk[key], target)
                out_tuple = ()
                out_blk = {}

    assert stitched is not None
    if not is_da:
        return stitched
    assert vdim is not None
    return _wrap_column_outputs(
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
