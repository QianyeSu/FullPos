"""Shared execution, budget-aware slabbing, and column-streaming dispatch for ``fullpos.physics``."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from functools import lru_cache
import dataclasses
import inspect
import math
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .._resource_budget import (
    OperatorCostProfile,
    PlannerPolicy,
    ResourceBudget,
    coerce_planner_policy,
    resolve_slab_chunk_size,
    resource_budget,
    scoped_threads,
)
from .._vertical._stream_dispatch import (
    VerticalStreamPlan,
    detect_vertical_dim,
    iter_vertical_ranges,
    leading_chunk_selections,
    parse_chunks_arg,
    resolve_interp_streaming_plan,
    slice_aligned,
)
from .._vertical.constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
    format_history_with_constants,
)
from .._xarray_compat import (
    import_xarray,
    is_dask_array,
    is_dask_xarray,
    is_dataarray,
    is_dataset,
)
from ..metadata import append_history
from ..native import load_native_fn

if TYPE_CHECKING:
    import xarray as xr

__all__ = [
    "physics_capabilities",
    "preserve_coords",
    "run_column_streamed",
    "run_pointwise_slabbed",
]


def physics_capabilities() -> dict[str, Any]:
    """Return runtime capability metadata from the native ``fullpos-physics`` engine."""
    return dict(load_native_fn("physics_capabilities")())


def preserve_coords(
    template: xr.DataArray,
    values: Any,
    *,
    drop_dims: Sequence[str] = (),
    keep_attrs: bool = True,
    attrs: Mapping[str, Any] | None = None,
    name: str | None = None,
    history_entry: str | None = None,
    constants: Any = None,
) -> xr.DataArray:
    """Wrap ``values`` as an ``xarray.DataArray`` preserving compatible coordinates and history."""
    drop_set = {str(d) for d in drop_dims}
    out_dims = tuple(str(d) for d in template.dims if str(d) not in drop_set)
    out_dim_set = set(out_dims)
    out_coords = {
        str(coord_name): coord
        for coord_name, coord in template.coords.items()
        if {str(cd) for cd in coord.dims}.issubset(out_dim_set)
    }
    out_attrs: dict[str, Any] = dict(template.attrs) if keep_attrs else {}
    if attrs:
        out_attrs.update(attrs)
    if keep_attrs and history_entry:
        out_attrs = append_history(
            out_attrs,
            format_history_with_constants(history_entry, constants),
        )
    xr_mod = import_xarray()
    return xr_mod.DataArray(
        values,
        dims=out_dims,
        coords=out_coords,
        attrs=out_attrs,
        name=template.name if name is None else name,
    )


def _resolve_work_dtype(items: Sequence[Any]) -> np.dtype[Any]:
    saw_item = False
    for item in items:
        if item is None:
            continue
        saw_item = True
        raw_dt = getattr(item, "dtype", None)
        dt = np.dtype(raw_dt) if raw_dt is not None else np.asarray(item).dtype
        if dt != np.float32:
            return np.dtype(np.float64)
    return np.dtype(np.float32) if saw_item else np.dtype(np.float64)


def _as_contiguous_work_array(arr: Any, work_dtype: np.dtype[Any]) -> np.ndarray:
    np_arr = np.asarray(arr)
    if np_arr.dtype == work_dtype and np_arr.flags.c_contiguous:
        return np_arr
    return np.ascontiguousarray(np_arr, dtype=work_dtype)


def _extract_eager_array(item: Any) -> np.ndarray:
    if is_dataarray(item):
        raw = item.data
        return raw if isinstance(raw, np.ndarray) else np.asarray(item.values)
    return np.asarray(item)


def _align_extra_dataarray(template: xr.DataArray, extra: xr.DataArray) -> xr.DataArray:
    if extra.dims == template.dims:
        return extra
    if set(extra.dims) == set(template.dims):
        return extra.transpose(*template.dims)
    if set(extra.dims).issubset(set(template.dims)):
        xr_mod = import_xarray()
        _, broadcast_extra = xr_mod.broadcast(template, extra)
        return broadcast_extra
    raise ValueError(
        f"extra input dims {extra.dims!r} are incompatible with primary dims {template.dims!r}"
    )


def _has_lazy_storage(item: Any) -> bool:
    return item is not None and (is_dask_xarray(item) or is_dask_array(item))


def _to_lazy_block_array(item: Any, lazy_mod: Any, target_chunks: Any) -> Any:
    if is_dataarray(item):
        data = item.data
        return data if is_dask_array(data) else lazy_mod.from_array(np.asarray(data), chunks=target_chunks)
    if is_dask_array(item):
        return item
    return lazy_mod.from_array(np.asarray(item), chunks=target_chunks)


def _normalize_slab_chunks_arg(
    chunks: Any,
    template: xr.DataArray | None,
) -> tuple[int | Literal["auto"], dict[str, int] | None]:
    if chunks is None:
        return "auto", None
    if isinstance(chunks, str):
        if chunks.strip().lower() == "auto":
            return "auto", None
        raise ValueError(f"chunks string must be 'auto', got {chunks!r}")
    if isinstance(chunks, Mapping):
        if template is None:
            raise TypeError("mapping chunks require an xarray.DataArray input")
        _, lead_chunks = parse_chunks_arg(chunks, None)
        return "auto", lead_chunks
    v_explicit, _ = parse_chunks_arg(chunks, None)
    assert v_explicit is not None
    return v_explicit, None


def _collapse_leading_singletons(
    shape: tuple[int, ...],
    slab_chunk_arg: int | Literal["auto"],
) -> tuple[tuple[int, ...], bool]:
    if (
        slab_chunk_arg == "auto"
        and len(shape) > 1
        and shape[0] == 1
        and 0 not in shape
    ):
        first_non_one = next((idx for idx, sz in enumerate(shape) if sz > 1), None)
        if first_non_one is not None and first_non_one > 0:
            return shape[first_non_one:], True
    return shape, False


def _resolve_output_dtype(
    arr: np.ndarray,
    work_dtype: np.dtype[Any],
    target_dtype: np.dtype[Any] | None = None,
) -> np.dtype[Any]:
    if target_dtype is not None:
        return np.dtype(target_dtype)
    if arr.dtype.kind in ("b", "i", "u"):
        return arr.dtype
    return work_dtype


def _coerce_output_array(
    raw: Any,
    work_dtype: np.dtype[Any],
    target_dtype: np.dtype[Any] | None = None,
) -> np.ndarray:
    arr = np.asarray(raw)
    out_dtype = _resolve_output_dtype(arr, work_dtype, target_dtype)
    return arr if arr.dtype == out_dtype else arr.astype(out_dtype)


def _execute_slabbed_arrays(
    arrays: Sequence[np.ndarray | None],
    *,
    work_dtype: np.dtype[Any],
    kernel: Callable[..., Any],
    operator: str,
    slab_chunk_arg: int | Literal["auto"],
    num_threads: int | None,
    cost_profile: OperatorCostProfile | None,
    budget: ResourceBudget | None,
    policy: PlannerPolicy | None = None,
    output_dtypes: Sequence[np.dtype[Any] | None] | None = None,
    input_dtypes: Sequence[np.dtype[Any] | None] | None = None,
) -> Any:
    primary_arr = arrays[0]
    assert primary_arr is not None
    orig_shape = primary_arr.shape
    work_shape, collapsed = _collapse_leading_singletons(orig_shape, slab_chunk_arg)
    worked_inputs = [
        None if item is None else (item.reshape(work_shape) if collapsed else item)
        for item in arrays
    ]

    def _slot_dtype(idx: int) -> np.dtype[Any] | None:
        return None if output_dtypes is None else output_dtypes[idx]

    def _in_dtype(idx: int) -> np.dtype[Any]:
        if input_dtypes is not None and input_dtypes[idx] is not None:
            return np.dtype(input_dtypes[idx])
        return work_dtype

    if len(work_shape) == 0 or 0 in work_shape:
        with scoped_threads(num_threads):
            call_args = [
                None if item is None else _as_contiguous_work_array(item, _in_dtype(i))
                for i, item in enumerate(worked_inputs)
            ]
            raw_out = kernel(*call_args)
        if isinstance(raw_out, tuple):
            return tuple(
                _coerce_output_array(part, work_dtype, _slot_dtype(i)).reshape(orig_shape)
                for i, part in enumerate(raw_out)
            )
        return _coerce_output_array(raw_out, work_dtype, _slot_dtype(0)).reshape(orig_shape)

    n_units = int(work_shape[0])
    cols_per_unit = max(1, math.prod(work_shape) // n_units)
    n_active = max(1, sum(1 for item in worked_inputs if item is not None) + 1)
    eff_profile = cost_profile or OperatorCostProfile(
        name=operator,
        fixed_table_bytes=0,
        scratch_bytes_per_unit=max(1, cols_per_unit * work_dtype.itemsize),
        output_state_bytes=0,
        optimal_min_batch=1,
        optimal_max_batch=max(1, n_units),
        batch_axis_kind="level",
    )
    eff_k = resolve_slab_chunk_size(
        n_units,
        cols_per_unit,
        work_dtype.itemsize,
        n_active_fields=n_active,
        chunk_size=slab_chunk_arg,
        budget=budget,
        policy=policy,
        operator=eff_profile,
    )

    with scoped_threads(num_threads):
        if eff_k >= n_units:
            call_args = [
                None if item is None else _as_contiguous_work_array(item, _in_dtype(i))
                for i, item in enumerate(worked_inputs)
            ]
            raw_out = kernel(*call_args)
            if isinstance(raw_out, tuple):
                return tuple(
                    arr.reshape(orig_shape) if collapsed else arr
                    for arr in (
                        _coerce_output_array(part, work_dtype, _slot_dtype(i))
                        for i, part in enumerate(raw_out)
                    )
                )
            arr_out = _coerce_output_array(raw_out, work_dtype, _slot_dtype(0))
            return arr_out.reshape(orig_shape) if collapsed else arr_out

        out_single: np.ndarray | None = None
        out_multi: tuple[np.ndarray, ...] | None = None
        for start in range(0, n_units, eff_k):
            stop = min(n_units, start + eff_k)
            slab_args = [
                None if item is None else _as_contiguous_work_array(item[start:stop], _in_dtype(i))
                for i, item in enumerate(worked_inputs)
            ]
            piece = kernel(*slab_args)
            if isinstance(piece, tuple):
                if out_multi is None:
                    out_multi = tuple(
                        np.empty(
                            work_shape,
                            dtype=_resolve_output_dtype(np.asarray(p), work_dtype, _slot_dtype(i)),
                        )
                        for i, p in enumerate(piece)
                    )
                for buf, part in zip(out_multi, piece):
                    buf[start:stop] = part
            else:
                if out_single is None:
                    piece_arr = _coerce_output_array(piece, work_dtype, _slot_dtype(0))
                    out_single = np.empty(work_shape, dtype=piece_arr.dtype)
                out_single[start:stop] = piece

    if out_multi is not None:
        return tuple(buf.reshape(orig_shape) for buf in out_multi) if collapsed else out_multi
    assert out_single is not None
    return out_single.reshape(orig_shape) if collapsed else out_single


def _wrap_pointwise_outputs(
    result: Any,
    template: xr.DataArray | None,
    *,
    keep_attrs: bool,
    extra_attrs: Mapping[str, Any] | None,
    output_names: Sequence[str | None] | None,
    history_op: str,
    resolved_constants: Any,
) -> Any:
    if template is None:
        return result
    if isinstance(result, tuple):
        names = output_names if output_names is not None else (None,) * len(result)
        if len(names) != len(result):
            raise ValueError(
                f"output_names length ({len(names)}) must match output count ({len(result)})"
            )
        return tuple(
            preserve_coords(
                template,
                arr,
                keep_attrs=keep_attrs,
                attrs=extra_attrs,
                name=out_name,
                history_entry=history_op,
                constants=resolved_constants,
            )
            for arr, out_name in zip(result, names)
        )
    out_name = output_names[0] if output_names else None
    return preserve_coords(
        template,
        result,
        keep_attrs=keep_attrs,
        attrs=extra_attrs,
        name=out_name,
        history_entry=history_op,
        constants=resolved_constants,
    )


def run_pointwise_slabbed(
    primary: Any,
    *,
    extra_inputs: Sequence[Any] = (),
    kernel: Callable[..., Any],
    operator: str,
    history_op: str,
    constants: ThermodynamicConstantsLike = None,
    chunks: Any = None,
    num_threads: int | None = None,
    cost_profile: OperatorCostProfile | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    policy: PlannerPolicy | None = None,
    extra_attrs: Mapping[str, Any] | None = None,
    output_names: Sequence[str | None] | None = None,
    n_outputs: int | None = None,
    output_dtypes: Sequence[np.dtype[Any] | None] | None = None,
    input_dtypes: Sequence[np.dtype[Any] | None] | None = None,
) -> Any:
    """Execute a pointwise physics kernel across budget-bounded slabs or lazy Dask blocks."""
    if is_dataset(primary):
        raise TypeError("run_pointwise_slabbed expects an array or xarray.DataArray, not Dataset")

    eff_policy = coerce_planner_policy(policy)
    expected_outputs = n_outputs if n_outputs is not None else (
        len(output_names) if output_names is not None else 1
    )
    if output_dtypes is not None and len(output_dtypes) != expected_outputs:
        raise ValueError(
            f"output_dtypes length ({len(output_dtypes)}) must match output count ({expected_outputs})"
        )

    def _target_dtype(idx: int) -> np.dtype[Any] | None:
        return None if output_dtypes is None else output_dtypes[idx]

    resolved_constants = coerce_constants(constants)
    extras_list = list(extra_inputs)

    template: xr.DataArray | None = primary if is_dataarray(primary) else None
    if template is None:
        for item in extras_list:
            if is_dataarray(item):
                template = item
                break

    aligned_extras: list[Any] = []
    for item in extras_list:
        if item is not None and template is not None and is_dataarray(item):
            aligned_extras.append(_align_extra_dataarray(template, item))
        else:
            aligned_extras.append(item)

    all_inputs: list[Any] = [primary, *aligned_extras]
    if input_dtypes is not None and len(input_dtypes) != len(all_inputs):
        raise ValueError(
            f"input_dtypes length ({len(input_dtypes)}) must match input count ({len(all_inputs)})"
        )
    if input_dtypes is None:
        work_dtype = _resolve_work_dtype(all_inputs)
    else:
        work_dtype = _resolve_work_dtype(
            [item for item, dt in zip(all_inputs, input_dtypes) if dt is None]
        )
    slab_chunk_arg, lead_chunks = _normalize_slab_chunks_arg(chunks, template)
    has_lazy = any(_has_lazy_storage(item) for item in all_inputs)

    if has_lazy:
        import dask.array as lazy_da

        primary_chunks = getattr(primary, "chunks", "auto")
        non_none_indices = [idx for idx, item in enumerate(all_inputs) if item is not None]
        lazy_arrays = [
            _to_lazy_block_array(all_inputs[idx], lazy_da, primary_chunks)
            for idx in non_none_indices
        ]
        bcast = lazy_da.broadcast_arrays(*lazy_arrays)
        base_chunks = bcast[0].chunks
        total_inputs = len(all_inputs)

        def _reconstruct_block(blocks: tuple[np.ndarray, ...]) -> list[np.ndarray | None]:
            rebuilt: list[np.ndarray | None] = [None] * total_inputs
            for pos, orig_idx in enumerate(non_none_indices):
                rebuilt[orig_idx] = np.asarray(blocks[pos])
            return rebuilt

        single_dt = work_dtype if _target_dtype(0) is None else np.dtype(_target_dtype(0))

        def _block_single(*blocks: np.ndarray) -> np.ndarray:
            rebuilt = _reconstruct_block(blocks)
            with (
                resource_budget(budget, policy=eff_policy)
                if (budget is not None or eff_policy is not None)
                else nullcontext()
            ):
                return _coerce_output_array(
                    _execute_slabbed_arrays(
                        rebuilt,
                        work_dtype=work_dtype,
                        kernel=kernel,
                        operator=operator,
                        slab_chunk_arg=slab_chunk_arg,
                        num_threads=num_threads,
                        cost_profile=cost_profile,
                        budget=budget,
                        policy=eff_policy,
                        output_dtypes=output_dtypes,
                        input_dtypes=input_dtypes,
                    ),
                    work_dtype,
                    single_dt,
                )

        if n_outputs is not None and n_outputs > 1:
            lazy_results = []
            for out_idx in range(n_outputs):
                out_slot_dt = _target_dtype(out_idx)
                meta_dt = work_dtype if out_slot_dt is None else np.dtype(out_slot_dt)

                def _block_nth(
                    *blocks: np.ndarray,
                    _idx: int = out_idx,
                    _dt: np.dtype[Any] = meta_dt,
                ) -> np.ndarray:
                    rebuilt = _reconstruct_block(blocks)
                    with (
                        resource_budget(budget, policy=eff_policy)
                        if (budget is not None or eff_policy is not None)
                        else nullcontext()
                    ):
                        res = _execute_slabbed_arrays(
                            rebuilt,
                            work_dtype=work_dtype,
                            kernel=kernel,
                            operator=operator,
                            slab_chunk_arg=slab_chunk_arg,
                            num_threads=num_threads,
                            cost_profile=cost_profile,
                            budget=budget,
                            policy=eff_policy,
                            output_dtypes=output_dtypes,
                            input_dtypes=input_dtypes,
                        )
                    return _coerce_output_array(res[_idx], work_dtype, _dt)

                lazy_results.append(
                    lazy_da.map_blocks(_block_nth, *bcast, dtype=meta_dt, chunks=base_chunks)
                )
            raw_res: Any = tuple(lazy_results)
        else:
            raw_res = lazy_da.map_blocks(
                _block_single, *bcast, dtype=single_dt, chunks=base_chunks
            )

        return _wrap_pointwise_outputs(
            raw_res,
            template,
            keep_attrs=keep_attrs,
            extra_attrs=extra_attrs,
            output_names=output_names,
            history_op=history_op,
            resolved_constants=resolved_constants,
        )

    eager_primary = _extract_eager_array(primary)
    eager_arrays: list[np.ndarray | None] = [eager_primary]
    for item in aligned_extras:
        if item is None:
            eager_arrays.append(None)
            continue
        arr = _extract_eager_array(item)
        if arr.shape != eager_primary.shape:
            raise ValueError(
                f"extra input shape {arr.shape!r} does not match primary shape {eager_primary.shape!r}"
            )
        eager_arrays.append(arr)

    budget_ctx = (
        resource_budget(budget, policy=eff_policy)
        if (budget is not None or eff_policy is not None)
        else nullcontext()
    )
    with budget_ctx:
        if lead_chunks is not None and template is not None:
            selections = list(leading_chunk_selections(template, chunks=lead_chunks))
            if len(selections) > 1:
                out_single: np.ndarray | None = None
                out_multi: tuple[np.ndarray, ...] | None = None
                for selection in selections:
                    sel_arrays = [
                        None
                        if item is None
                        else _extract_eager_array(
                            slice_aligned(item, selection)
                            if is_dataarray(item)
                            else item[
                                tuple(selection.get(str(d), slice(None)) for d in template.dims)
                            ]
                        )
                        for item in all_inputs
                    ]
                    block_res = _execute_slabbed_arrays(
                        sel_arrays,
                        work_dtype=work_dtype,
                        kernel=kernel,
                        operator=operator,
                        slab_chunk_arg=slab_chunk_arg,
                        num_threads=num_threads,
                        cost_profile=cost_profile,
                        budget=budget,
                        policy=eff_policy,
                        output_dtypes=output_dtypes,
                        input_dtypes=input_dtypes,
                    )
                    target = tuple(selection.get(str(d), slice(None)) for d in template.dims)
                    if isinstance(block_res, tuple):
                        if out_multi is None:
                            out_multi = tuple(
                                np.empty(eager_primary.shape, dtype=np.dtype(p.dtype))
                                for p in block_res
                            )
                        for buf, part in zip(out_multi, block_res):
                            _stitch_target_into(buf, np.asarray(part), target)
                    else:
                        if out_single is None:
                            out_single = np.empty(
                                eager_primary.shape,
                                dtype=np.dtype(np.asarray(block_res).dtype),
                            )
                        _stitch_target_into(out_single, np.asarray(block_res), target)
                raw_out: Any = out_multi if out_multi is not None else out_single
                return _wrap_pointwise_outputs(
                    raw_out,
                    template,
                    keep_attrs=keep_attrs,
                    extra_attrs=extra_attrs,
                    output_names=output_names,
                    history_op=history_op,
                    resolved_constants=resolved_constants,
                )

        raw_out = _execute_slabbed_arrays(
            eager_arrays,
            work_dtype=work_dtype,
            kernel=kernel,
            operator=operator,
            slab_chunk_arg=slab_chunk_arg,
            num_threads=num_threads,
            cost_profile=cost_profile,
            budget=budget,
            policy=eff_policy,
            output_dtypes=output_dtypes,
            input_dtypes=input_dtypes,
        )

    return _wrap_pointwise_outputs(
        raw_out,
        template,
        keep_attrs=keep_attrs,
        extra_attrs=extra_attrs,
        output_names=output_names,
        history_op=history_op,
        resolved_constants=resolved_constants,
    )


@lru_cache(maxsize=64)
def _positional_arity(fn: Any) -> int | None:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    count = 0
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_POSITIONAL:
            return None
        if param.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        ):
            count += 1
    return count


def _invoke_with_optional_args(fn: Callable[..., Any], *args: Any) -> Any:
    arity = _positional_arity(fn)
    if arity is None or arity >= len(args):
        return fn(*args)
    return fn(*args[:arity])


def _normalize_direction(direction: str) -> str:
    norm = str(direction).strip().lower().replace("-", "_")
    if norm not in {"top_down", "bottom_up"}:
        raise ValueError(f"direction must be 'top_down' or 'bottom_up', got {direction!r}")
    return norm


def _iter_fixed_vertical_ranges(
    nlev: int,
    step: int,
    *,
    direction: str,
) -> Iterator[tuple[int, int]]:
    eff_step = max(1, min(nlev, int(step)))
    if direction == "top_down":
        for start in range(0, nlev, eff_step):
            yield start, min(nlev, start + eff_step)
        return
    rem = nlev
    while rem > 0:
        cur = min(eff_step, rem)
        start = rem - cur
        yield start, rem
        rem = start


def _slice_along_axis(arr: np.ndarray, axis: int, slc: slice) -> np.ndarray:
    idx = tuple(slc if ax == axis else slice(None) for ax in range(arr.ndim))
    return arr[idx]


def _resolve_column_ranges(
    acc: Any,
    *,
    nlev: int,
    direction: str,
    plan: VerticalStreamPlan,
    estimate_memory_bytes: Callable[..., Any] | None,
) -> list[tuple[int, int]]:
    step_hint = (
        plan.v_chunk_levels
        if plan.v_chunk_levels is not None
        else (plan.planned_chunk_levels if plan.should_stream else nlev)
    )
    if estimate_memory_bytes is not None:
        _ = _invoke_with_optional_args(estimate_memory_bytes, acc, step_hint)
        return list(_iter_fixed_vertical_ranges(nlev, step_hint, direction=direction))

    if hasattr(acc, "estimate_memory_bytes"):
        if plan.should_stream or plan.v_chunk_levels is not None:
            try:
                return list(
                    iter_vertical_ranges(
                        acc,
                        nlev=nlev,
                        direction=direction,
                        plan=plan,
                    )
                )
            except (ImportError, AttributeError, OSError):
                _ = acc.estimate_memory_bytes(step_hint)
                return list(_iter_fixed_vertical_ranges(nlev, step_hint, direction=direction))
        _ = acc.estimate_memory_bytes(nlev)
    return list(_iter_fixed_vertical_ranges(nlev, step_hint, direction=direction))


@lru_cache(maxsize=1)
def _get_stitch_slab_into() -> Any:
    return load_native_fn("stitch_slab_into")


def _stitch_target_into(dst: np.ndarray, src: np.ndarray, target: tuple[slice, ...]) -> None:
    if (
        dst.ndim > 0
        and dst.flags.c_contiguous
        and src.flags.c_contiguous
        and dst.dtype == src.dtype
        and dst.ndim == src.ndim
        and all(s.step is None and (s.start is None or s.start >= 0) for s in target)
        and not np.shares_memory(dst, src)
    ):
        starts = [0 if s.start is None else int(s.start) for s in target]
        _get_stitch_slab_into()(dst, src, starts)
        return
    dst[target] = src


def _stitch_column_outputs(
    block_results: Sequence[tuple[dict[str, slice], Any]],
    template: xr.DataArray | None,
    *,
    vdim: str,
    drop_vertical_dim: bool,
) -> Any:
    if len(block_results) == 1:
        return block_results[0][1]
    assert template is not None
    out_dims = tuple(
        str(d) for d in template.dims if not (drop_vertical_dim and str(d) == vdim)
    )
    out_shape = tuple(int(template.sizes[d]) for d in out_dims)

    first = block_results[0][1]
    if isinstance(first, Mapping):
        stitched: dict[str, np.ndarray] = {}
        for key, sample in first.items():
            sample_arr = np.asarray(sample)
            buf = np.empty(out_shape, dtype=sample_arr.dtype)
            for selection, res_map in block_results:
                target = tuple(selection.get(d, slice(None)) for d in out_dims)
                _stitch_target_into(buf, np.asarray(res_map[key]), target)
            stitched[str(key)] = buf
        return stitched

    first_arr = np.asarray(first)
    buf = np.empty(out_shape, dtype=first_arr.dtype)
    for selection, res_val in block_results:
        target = tuple(selection.get(d, slice(None)) for d in out_dims)
        _stitch_target_into(buf, np.asarray(res_val), target)
    return buf


def _wrap_column_output(
    result: Any,
    template: xr.DataArray | None,
    *,
    vdim: str,
    drop_vertical_dim: bool,
    keep_attrs: bool,
    extra_attrs: Mapping[str, Any] | None,
    history_op: str | None,
    resolved_constants: Any,
) -> Any:
    if template is None:
        return result
    drop_dims = (vdim,) if drop_vertical_dim else ()
    if isinstance(result, Mapping):
        return {
            str(key): preserve_coords(
                template,
                val,
                drop_dims=drop_dims,
                keep_attrs=keep_attrs,
                attrs=extra_attrs,
                name=str(key),
                history_entry=history_op,
                constants=resolved_constants,
            )
            for key, val in result.items()
        }
    return preserve_coords(
        template,
        result,
        drop_dims=drop_dims,
        keep_attrs=keep_attrs,
        attrs=extra_attrs,
        history_entry=history_op,
        constants=resolved_constants,
    )


def run_column_streamed(
    primary: Any,
    *,
    make_accumulator: Callable[..., Any],
    feed_chunk: Callable[..., Any],
    vertical_dim: str | None = None,
    axis: int = -1,
    direction: str = "bottom_up",
    chunks: Any = None,
    auto_stream: bool | None = None,
    n_fields: int = 1,
    n_output_fields: int = 1,
    operator: str = "physics_column",
    history_op: str | None = None,
    constants: ThermodynamicConstantsLike = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    budget: ResourceBudget | None = None,
    extra_attrs: Mapping[str, Any] | None = None,
    estimate_memory_bytes: Callable[..., Any] | None = None,
    extra_arrays: Sequence[Any] = (),
    allow_vertical_stream: bool = True,
    drop_vertical_dim: bool = True,
) -> Any:
    """Execute a 3D column streaming accumulator via ``VerticalStreamPlan`` and ``scoped_threads``."""
    if is_dataset(primary):
        raise TypeError("run_column_streamed expects an array or xarray.DataArray, not Dataset")

    eff_direction = _normalize_direction(direction)
    resolved_constants = coerce_constants(constants)
    template: xr.DataArray | None = primary if is_dataarray(primary) else None

    budget_ctx = resource_budget(budget) if budget is not None else nullcontext()
    with budget_ctx:
        if template is not None:
            vdim = detect_vertical_dim(
                template,
                vertical_dim,
                allow_height_dims=True,
                allow_single_dim=True,
            )
            nlev = int(template.sizes[vdim])
            if nlev <= 0:
                raise ValueError(f"vertical dimension {vdim!r} must be non-empty")
            v_axis = template.dims.index(vdim)
            plan = resolve_interp_streaming_plan(
                template,
                vdim=vdim,
                chunks=chunks,
                auto_stream=auto_stream,
                n_fields=n_fields,
                n_output_fields=n_output_fields,
                nout=1,
                extra_arrays=extra_arrays,
                operator_name=operator,
                has_seam=True,
                has_hydro=False,
                allow_vertical_stream=allow_vertical_stream,
            )
            selections = list(
                leading_chunk_selections(template, vertical_dim=vdim, chunks=plan.lead_chunks)
            )
            raw_arr: np.ndarray | None = None
        else:
            raw_arr = _extract_eager_array(primary)
            if raw_arr.ndim == 0:
                raise ValueError("column streaming requires at least 1D input")
            v_axis = int(axis) + raw_arr.ndim if int(axis) < 0 else int(axis)
            if v_axis < 0 or v_axis >= raw_arr.ndim:
                raise ValueError(f"axis {axis} is out of bounds for {raw_arr.ndim}D input")
            vdim = vertical_dim if vertical_dim is not None else f"axis_{v_axis}"
            nlev = int(raw_arr.shape[v_axis])
            if nlev <= 0:
                raise ValueError("vertical axis must be non-empty")
            v_chunk_explicit, lead_chunks = parse_chunks_arg(chunks, vdim)
            if lead_chunks is not None:
                raise TypeError("mapping chunks with non-vertical dims require an xarray.DataArray")
            ncol = max(1, raw_arr.size // nlev)
            planned_k = resolve_slab_chunk_size(
                nlev,
                ncol,
                max(1, raw_arr.dtype.itemsize),
                n_active_fields=max(1, int(n_fields)),
                chunk_size=v_chunk_explicit if v_chunk_explicit is not None else "auto",
                budget=budget,
            )
            should_stream = bool(
                allow_vertical_stream
                and nlev > 1
                and (
                    auto_stream is True
                    or (
                        auto_stream is not False
                        and (
                            (v_chunk_explicit is not None and v_chunk_explicit < nlev)
                            or planned_k < nlev
                        )
                    )
                )
            )
            plan = VerticalStreamPlan(
                should_stream=should_stream,
                v_chunk_levels=v_chunk_explicit,
                lead_chunks=None,
                storage_chunk_levels=None,
                planned_chunk_levels=planned_k,
            )
            selections = [{}]

        if auto_stream is False and (plan.should_stream or plan.v_chunk_levels is not None):
            plan = dataclasses.replace(
                plan, should_stream=False, v_chunk_levels=None, planned_chunk_levels=nlev
            )

        block_results: list[tuple[dict[str, slice], Any]] = []
        with scoped_threads(num_threads):
            for selection in selections:
                if template is not None:
                    block: Any = template.isel(selection) if selection else template
                    block_nlev = int(block.sizes[vdim])
                else:
                    assert raw_arr is not None
                    block = raw_arr
                    block_nlev = nlev

                acc = _invoke_with_optional_args(make_accumulator, block, selection)
                ranges = _resolve_column_ranges(
                    acc,
                    nlev=block_nlev,
                    direction=eff_direction,
                    plan=plan,
                    estimate_memory_bytes=estimate_memory_bytes,
                )
                for k_start, k_stop in ranges:
                    v_chunk = (
                        block.isel({vdim: slice(k_start, k_stop)})
                        if template is not None
                        else _slice_along_axis(block, v_axis, slice(k_start, k_stop))
                    )
                    stop_early = _invoke_with_optional_args(
                        feed_chunk, acc, v_chunk, k_start, k_stop, selection
                    )
                    if stop_early:
                        break
                block_results.append((selection, acc.finalize(consume=True)))

            stitched = _stitch_column_outputs(
                block_results,
                template,
                vdim=vdim,
                drop_vertical_dim=drop_vertical_dim,
            )
    return _wrap_column_output(
        stitched,
        template,
        vdim=vdim,
        drop_vertical_dim=drop_vertical_dim,
        keep_attrs=keep_attrs,
        extra_attrs=extra_attrs,
        history_op=history_op,
        resolved_constants=resolved_constants,
    )
