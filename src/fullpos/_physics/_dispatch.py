"""Shared execution, budget-aware slabbing, and column-streaming dispatch for ``fullpos.physics``."""

from __future__ import annotations

import dataclasses
import inspect
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import nullcontext
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .._resource_budget import (
    OperatorCostProfile,
    PlannerPolicy,
    ResourceBudget,
    active_num_threads,
    coerce_planner_policy,
    get_active_resource_budget,
    map_blocks_with_context,
    resolve_slab_chunk_size,
    resource_budget,
    scoped_threads,
)
from .._units import (
    PintContext,
    convert_to_si,
    is_pint_dataarray,
    merge_pint_context,
    wrap_pint_output,
)
from .._vertical._stream_dispatch import (
    VerticalStreamPlan,
    detect_vertical_dim,
    iter_vertical_ranges,
    leading_chunk_selections,
    parse_chunks_arg,
    resolve_interp_streaming_plan,
    resolve_leading_chunks_arg,
    resolve_leading_slab_chunks,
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
from ..errors import (
    FullposArgumentError,
    FullposDimensionError,
    FullposTypeError,
)
from ..metadata import wrap_xarray_dataarray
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
    formatted_history = (
        format_history_with_constants(history_entry, constants)
        if history_entry
        else None
    )
    return wrap_xarray_dataarray(
        values,
        template=template,
        drop_dims=drop_dims,
        keep_attrs=keep_attrs,
        attrs=attrs,
        name=name,
        history_entry=formatted_history,
    )


def _apply_dict_field_attrs(
    result: dict[str, Any],
    field_attrs: Mapping[str, Mapping[str, str]],
    *,
    keep_attrs: bool,
) -> dict[str, Any]:
    for key, val in result.items():
        if is_dataarray(val):
            if keep_attrs and key in field_attrs:
                attrs = field_attrs[key]
                if is_pint_dataarray(val):
                    val.attrs.update({k: v for k, v in attrs.items() if k != "units"})
                else:
                    val.attrs.update(attrs)
            if val.name != key:
                result[key] = val.rename(key)
    return result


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


def _validate_integer_cast(arr: np.ndarray, target_dtype: np.dtype[Any]) -> None:
    if target_dtype.kind not in ("u", "i") or arr.dtype == target_dtype:
        return
    if arr.dtype.kind == "b" or arr.dtype.kind not in ("i", "u"):
        raise FullposTypeError(
            f"expected integer values for {target_dtype}, got dtype {arr.dtype}",
            hint=f"Cast the array explicitly to an integer dtype such as np.{target_dtype}.",
        )
    if arr.size > 0:
        arr_min = int(np.min(arr))
        arr_max = int(np.max(arr))
        info = np.iinfo(target_dtype)
        if arr_min < int(info.min) or arr_max > int(info.max):
            raise FullposArgumentError(
                f"{target_dtype} values must be in {int(info.min)}..={int(info.max)}, "
                f"got range {arr_min}..={arr_max}",
                hint=f"Clip or rescale values into [{int(info.min)}, {int(info.max)}].",
            )


def _as_contiguous_work_array(arr: Any, work_dtype: np.dtype[Any]) -> np.ndarray:
    np_arr = np.asarray(arr)
    _validate_integer_cast(np_arr, work_dtype)
    if np_arr.dtype == work_dtype and np_arr.flags.c_contiguous:
        return np_arr
    return np.ascontiguousarray(np_arr, dtype=work_dtype)


_RUST_PACK_DTYPES = frozenset(
    (
        np.dtype(np.float32),
        np.dtype(np.float64),
        np.dtype(np.int32),
        np.dtype(np.bool_),
        np.dtype(np.uint8),
        np.dtype(np.uint32),
    )
)
_RUST_FLOAT_DTYPES = frozenset((np.dtype(np.float32), np.dtype(np.float64)))


@lru_cache(maxsize=1)
def _get_pack_vertical_2d() -> Any:
    return load_native_fn("pack_vertical_to_2d")


@lru_cache(maxsize=1)
def _get_unpack_vertical_2d() -> Any:
    return load_native_fn("unpack_2d_to_vertical")


def _pack_vertical_2d(
    arr: np.ndarray,
    v_axis: int,
    dtype: np.dtype[Any],
    layout: str,
) -> np.ndarray:
    dt = np.dtype(dtype)
    src_arr = np.asarray(arr)
    ax = _normalize_axis(v_axis, src_arr.ndim)
    _validate_integer_cast(src_arr, dt)
    if dt in _RUST_PACK_DTYPES:
        src = src_arr
        if src.dtype != dt and not (
            src.dtype in _RUST_FLOAT_DTYPES and dt in _RUST_FLOAT_DTYPES
        ):
            src = np.asarray(src, dtype=dt)
        return _get_pack_vertical_2d()(src, ax, dt, layout)
    target_ax = -1 if layout == "col_lev" else 0
    norm_target = src_arr.ndim - 1 if target_ax < 0 else target_ax
    moved = src_arr if ax == norm_target else np.moveaxis(src_arr, ax, target_ax)
    nlev_c = moved.shape[target_ax]
    ncol_c = int(math.prod(s for i, s in enumerate(src_arr.shape) if i != ax))
    contig = (
        moved
        if (moved.dtype == dt and moved.flags.c_contiguous)
        else np.ascontiguousarray(moved, dtype=dt)
    )
    out_shape = (ncol_c, nlev_c) if layout == "col_lev" else (nlev_c, ncol_c)
    return contig.reshape(out_shape)


def _unpack_vertical_2d(
    arr_2d: np.ndarray,
    spatial_shape: tuple[int, ...],
    v_axis: int,
    layout: str,
) -> np.ndarray:
    if arr_2d.dtype in _RUST_PACK_DTYPES:
        return _get_unpack_vertical_2d()(arr_2d, spatial_shape, v_axis, layout)
    out_ndim = len(spatial_shape) + 1
    ax = _normalize_axis(v_axis, out_ndim)
    if layout == "col_lev":
        nlev_c = arr_2d.shape[1]
        reshaped = arr_2d.reshape((*spatial_shape, nlev_c))
        return reshaped if ax == out_ndim - 1 else np.moveaxis(reshaped, -1, ax)
    nlev_c = arr_2d.shape[0]
    reshaped = arr_2d.reshape((nlev_c, *spatial_shape))
    return reshaped if ax == 0 else np.moveaxis(reshaped, 0, ax)


def _chunk_to_2d(arr: np.ndarray, v_axis: int, dtype: np.dtype[Any]) -> np.ndarray:
    return _pack_vertical_2d(arr, v_axis, dtype, "lev_col")


def _restore_3d_from_2d(
    arr_2d: np.ndarray,
    spatial_shape: tuple[int, ...],
    v_axis: int,
) -> np.ndarray:
    return _unpack_vertical_2d(arr_2d, spatial_shape, v_axis, "lev_col")


def _pack_boxed_tuple(values: tuple[np.ndarray, ...], ndim: int) -> np.ndarray:
    box = np.empty((1,) * ndim, dtype=object)
    box[(0,) * ndim] = values
    return box


def _unpack_boxed_slot(pack_blk: np.ndarray, idx: int) -> np.ndarray:
    return pack_blk.item()[idx]


def _extract_eager_array(item: Any) -> np.ndarray:
    if is_dataarray(item):
        raw = item.data
        return raw if isinstance(raw, np.ndarray) else np.asarray(item.values)
    return np.asarray(item)


def _is_nan_val(val: Any) -> bool:
    return isinstance(val, float) and math.isnan(val)


def _dim_size(val: Any) -> Any:
    """Return a dimension size as ``int`` while preserving unknown-chunk ``NaN`` sizes."""
    return val if _is_nan_val(val) else int(val)


def _dims_mismatch(actual: Any, expected: Any) -> bool:
    """``True`` only when both sizes are known and differ (``NaN`` is a wildcard)."""
    return not (_is_nan_val(actual) or _is_nan_val(expected)) and int(actual) != int(
        expected
    )


def _dim_gt1(val: Any) -> bool:
    """``True`` for a known size ``> 1`` or an unknown (``NaN``) chunked size."""
    return _is_nan_val(val) or int(val) > 1


def _shapes_compatible(actual: tuple[Any, ...], expected: tuple[Any, ...]) -> bool:
    if len(actual) != len(expected):
        return False
    for a, b in zip(actual, expected, strict=False):
        if not _is_nan_val(a) and not _is_nan_val(b) and int(a) != int(b):
            return False
    return True


def _coerce_eager_primary_shape(
    primary: Any,
) -> tuple[Any, bool, tuple[int, ...]]:
    """Guard unknown-chunk Dask shapes before ``int(s)`` in eager-only column operators."""
    is_da = is_dataarray(primary)
    raw_shape = tuple(primary.shape)
    if any(_is_nan_val(s) for s in raw_shape):
        if is_da:
            primary = primary.compute()
        elif is_dask_array(primary):
            primary = _extract_eager_array(primary)
        raw_shape = tuple(primary.shape)
    return primary, is_da, tuple(int(s) for s in raw_shape)


def _merge_budget_policy(
    budget: ResourceBudget | None,
    policy: PlannerPolicy | Mapping[str, Any] | str | None,
) -> ResourceBudget | None:
    eff_policy = coerce_planner_policy(policy)
    if eff_policy is None:
        return budget
    base_budget = budget if budget is not None else get_active_resource_budget()
    if base_budget is None:
        return ResourceBudget(policy=eff_policy)
    return dataclasses.replace(base_budget, policy=eff_policy)


def _coord_var_fast_array(var: Any) -> tuple[Any, Any]:
    """Return `(identity_token, ndarray_or_adapter)` without triggering DataArray/Pandas `__array__`."""
    data = var._data
    if isinstance(data, np.ndarray):
        return data, data
    if hasattr(data, "key"):
        return data, data
    raw = getattr(data, "array", data)
    if hasattr(raw, "key"):
        return data, data
    vals = getattr(raw, "_values", None)
    if isinstance(vals, np.ndarray):
        return vals, vals
    return data, data


def _validate_shared_dataarray_coords(
    template: xr.DataArray,
    aux: xr.DataArray,
    *,
    shared_dims: set[str] | frozenset[str],
    label: str,
) -> None:
    """Validate that shared 1D and N-D coordinates on ``template`` and ``aux`` match."""
    t_vars = template.coords.variables
    a_vars = aux.coords.variables
    for cname in t_vars.keys() & a_vars.keys():
        tc = t_vars[cname]
        ac = a_vars[cname]
        tc_ndim = tc.ndim
        if tc_ndim == 0 or ac.ndim == 0:
            continue
        tc_dims = tc.dims
        ac_dims = ac.dims
        if tc_dims == ac_dims:
            if tc_ndim == 1:
                if str(tc_dims[0]) not in shared_dims:
                    continue
            elif not all(str(d) in shared_dims for d in tc_dims):
                continue
            if ac.shape != tc.shape:
                raise FullposDimensionError(
                    f"{label} coordinate {cname!r} shape {ac.shape!r} "
                    f"does not match {tc.shape!r}",
                    hint="Align input DataArrays onto identical coordinates before calling the diagnostic.",
                )
            t_tok, t_arr = _coord_var_fast_array(tc)
            a_tok, a_arr = _coord_var_fast_array(ac)
            if t_tok is a_tok:
                continue
            tv = t_arr if isinstance(t_arr, np.ndarray) else np.asarray(t_arr)
            av = a_arr if isinstance(a_arr, np.ndarray) else np.asarray(a_arr)
        else:
            tc_dim_strs = tuple(str(d) for d in tc_dims)
            ac_dim_strs = tuple(str(d) for d in ac_dims)
            tc_dim_set = set(tc_dim_strs)
            if not tc_dim_set.issubset(shared_dims) or tc_dim_set != set(ac_dim_strs):
                continue
            perm = [ac_dim_strs.index(d) for d in tc_dim_strs]
            ac_shape = tuple(ac.shape[i] for i in perm)
            if ac_shape != tc.shape:
                raise FullposDimensionError(
                    f"{label} coordinate {cname!r} shape {ac_shape!r} "
                    f"does not match {tc.shape!r}",
                    hint="Align input DataArrays onto identical coordinates before calling the diagnostic.",
                )
            _, t_arr = _coord_var_fast_array(tc)
            _, a_arr = _coord_var_fast_array(ac)
            tv = t_arr if isinstance(t_arr, np.ndarray) else np.asarray(t_arr)
            av = (
                a_arr if isinstance(a_arr, np.ndarray) else np.asarray(a_arr)
            ).transpose(perm)
        if tv.dtype.kind in ("f", "c") and av.dtype.kind in ("f", "c"):
            eq = bool((tv == av).all()) or np.array_equal(tv, av, equal_nan=True)
        else:
            eq = np.array_equal(tv, av)
        if not eq:
            raise FullposArgumentError(
                f"{label} coordinate {cname!r} must match",
                hint="Use xr.align(...) or pass arrays sharing identical coordinate values.",
            )


def _align_extra_dataarray(template: xr.DataArray, extra: xr.DataArray) -> xr.DataArray:
    if not set(extra.dims).issubset(set(template.dims)):
        raise FullposDimensionError(
            f"extra input dims {extra.dims!r} are incompatible with primary dims {template.dims!r}",
            hint=f"Rename or broadcast extra dims to a subset of {template.dims!r}.",
        )
    for dim in extra.dims:
        if _dims_mismatch(extra.sizes[dim], template.sizes[dim]):
            raise FullposDimensionError(
                f"extra input dim {dim!r} size {_dim_size(extra.sizes[dim])} does not match "
                f"primary size {_dim_size(template.sizes[dim])}",
                hint="Ensure all inputs share the same length along common dimensions.",
            )
    if extra.dims:
        _validate_shared_dataarray_coords(
            template,
            extra,
            shared_dims={str(d) for d in extra.dims},
            label="primary and extra",
        )
    if extra.dims == template.dims:
        return extra
    if set(extra.dims) == set(template.dims):
        return extra.transpose(*template.dims)
    xr_mod = import_xarray()
    _, broadcast_extra = xr_mod.broadcast(template, extra)
    return broadcast_extra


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
    policy: PlannerPolicy | Mapping[str, Any] | str | None = None,
    resolve_chunks_fn: Callable[..., Any] = resolve_leading_slab_chunks,
) -> tuple[list[dict[str, slice]], tuple[str, ...], tuple[str, ...]]:
    """Plan eager leading-spatial slabs for both DataArray and NumPy inputs."""
    eff_budget = _merge_budget_policy(budget, policy)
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
            target_sp = next(
                (d for d in spatial_dims if _dim_gt1(primary.sizes[d])),
                spatial_dims[0],
            )
            explicit_lead = {target_sp: explicit_int}
        plan_obj: Any = primary
        plan_vdim = vdim
        eff_dims = tuple(str(d) for d in primary.dims)
        eff_spatial_dims = spatial_dims
    else:
        explicit_int, explicit_lead = parse_chunks_arg(norm_chunks, None)
        if explicit_lead is not None:
            raise FullposTypeError(
                "mapping chunks require an xarray.DataArray input",
                hint="Pass an integer chunk size for NumPy inputs, or wrap the array in an xarray.DataArray.",
            )
        v_name = "_v_"
        plan_vdim = v_name if v_axis is not None else None
        eff_dims = tuple(
            v_name if (v_axis is not None and i == v_axis) else f"_sp_{i}"
            for i in range(len(shape))
        )
        eff_spatial_dims = tuple(d for d in eff_dims if d != "_v_")
        sizes_map = dict(zip(eff_dims, shape, strict=False))
        if explicit_int is not None and eff_spatial_dims:
            target_sp = next(
                (d for d in eff_spatial_dims if int(sizes_map[d]) > 1),
                eff_spatial_dims[0],
            )
            explicit_lead = {target_sp: explicit_int}
        else:
            explicit_lead = None
        plan_obj = (
            type(
                "_ColStub",
                (),
                {
                    "dims": eff_dims,
                    "sizes": sizes_map,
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
    slab_ctx = resource_budget(eff_budget) if eff_budget is not None else nullcontext()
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


def _normalize_axis(axis: int, ndim: int) -> int:
    if ndim == 0:
        raise FullposDimensionError(
            "column diagnostics require at least 1D input",
            hint="Pass a 1D or higher-dimensional array with a vertical level axis.",
        )
    ax = int(axis) + ndim if int(axis) < 0 else int(axis)
    if ax < 0 or ax >= ndim:
        raise FullposArgumentError(
            f"axis {axis} is out of bounds for {ndim}D input",
            hint=f"Pass an axis in range [{-ndim}, {ndim - 1}].",
        )
    return ax


_HALF_DIM_CANDIDATES: tuple[str, ...] = (
    "half_level",
    "level_half",
    "p_half",
    "p_h",
    "ilev",
    "ph_lev",
)


def _resolve_vertical_layout(
    primary: Any,
    primary_shape: tuple[Any, ...],
    *,
    is_da: bool,
    vertical_dim: str | None,
    axis: int,
) -> tuple[str | None, int, tuple[str, ...], tuple[Any, ...]]:
    if is_da:
        vdim = detect_vertical_dim(
            primary, vertical_dim, allow_height_dims=True, allow_single_dim=True
        )
        v_axis = primary.dims.index(vdim)
        spatial_dims = tuple(str(d) for d in primary.dims if str(d) != vdim)
        spatial_shape = tuple(_dim_size(primary.sizes[d]) for d in spatial_dims)
        return vdim, v_axis, spatial_dims, spatial_shape
    v_axis = _normalize_axis(axis, len(primary_shape))
    spatial_shape = primary_shape[:v_axis] + primary_shape[v_axis + 1 :]
    return None, v_axis, (), spatial_shape


def _resolve_column_primary(
    primary: Any,
    *,
    vertical_dim: str | None,
    axis: int,
    operator: str,
    min_nlev: int = 1,
    primary_is_half: bool = False,
    half_level_dim: str | None = None,
    eager_only: bool = False,
) -> tuple[
    Any, bool, tuple[Any, ...], str | None, int, tuple[str, ...], tuple[Any, ...], int
]:
    """Validate primary array and resolve vertical/spatial layout for column operators."""
    if is_dataset(primary):
        raise FullposTypeError(
            f"{operator} expects an array or xarray.DataArray, not Dataset",
            hint="Pass a DataArray variable (e.g. ds['t']) or call the Dataset accessor method ds.fp.<op>(...).",
        )
    if eager_only:
        primary, is_da, primary_shape = _coerce_eager_primary_shape(primary)
    else:
        is_da = is_dataarray(primary)
        raw_shape = tuple(primary.shape)
        if not raw_shape:
            raise FullposDimensionError(
                f"{operator} requires at least 1D input",
                hint="Pass a 1D or higher-dimensional array with a vertical axis.",
            )
        primary_shape = tuple(s if _is_nan_val(s) else int(s) for s in raw_shape)
    if not primary_shape:
        raise FullposDimensionError(
            f"{operator} requires at least 1D input",
            hint="Pass a 1D or higher-dimensional array with a vertical axis.",
        )

    layout_vdim = (
        half_level_dim if (primary_is_half and vertical_dim is None) else vertical_dim
    )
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
        raise FullposDimensionError(
            f"{operator} requires a known vertical dimension length",
            hint="Call .compute_chunk_sizes() on the Dask array so the vertical dimension length is known.",
        )
    nlev = int(raw_v) - 1 if primary_is_half else int(raw_v)
    if nlev < min_nlev:
        raise FullposDimensionError(
            f"{operator} requires nlev >= {min_nlev}, got {nlev}",
            hint=f"Check that vertical_dim/axis selects the level dimension with at least {min_nlev} level(s).",
        )
    return (
        primary,
        is_da,
        primary_shape,
        vdim,
        v_axis,
        spatial_dims,
        spatial_shape,
        nlev,
    )


def _align_3d_input(
    primary: Any, item: Any, primary_shape: tuple[Any, ...], name: str
) -> Any:
    if is_dataarray(primary) and is_dataarray(item):
        return _align_extra_dataarray(primary, item)
    if is_dask_array(item) or (
        not is_dataarray(primary) and is_dataarray(item) and is_dask_array(item.data)
    ):
        raw_dask = item.data if is_dataarray(item) else item
        if not _shapes_compatible(tuple(raw_dask.shape), primary_shape):
            raise FullposDimensionError(
                f"{name} shape {tuple(raw_dask.shape)!r} does not match primary shape {primary_shape!r}",
                hint=f"Reshape or broadcast {name} to {primary_shape!r}.",
            )
        return raw_dask
    arr = _extract_eager_array(item)
    if not _shapes_compatible(arr.shape, primary_shape):
        raise FullposDimensionError(
            f"{name} shape {arr.shape!r} does not match primary shape {primary_shape!r}",
            hint=f"Reshape or broadcast {name} to {primary_shape!r}.",
        )
    return arr


def _align_surface_input(
    primary: Any,
    item: Any,
    *,
    vdim: str | None,
    spatial_dims: tuple[str, ...],
    spatial_shape: tuple[Any, ...],
    name: str,
    is_da: bool | None = None,
) -> Any:
    if item is None:
        return None
    prim_is_da = is_dataarray(primary) if is_da is None else is_da
    if prim_is_da and is_dataarray(item):
        if vdim is not None and vdim in item.dims:
            raise FullposDimensionError(
                f"{name} must not carry vertical dim {vdim!r}",
                hint=f"Pass a surface/column field without the {vdim!r} dimension.",
            )
        if not set(item.dims).issubset(set(spatial_dims)):
            raise FullposDimensionError(
                f"{name} dims {item.dims!r} are incompatible with spatial dims {spatial_dims!r}",
                hint=f"Ensure {name} only uses dimensions from {spatial_dims!r}.",
            )
        for dim in item.dims:
            if _dims_mismatch(item.sizes[dim], primary.sizes[dim]):
                raise FullposDimensionError(
                    f"{name} dim {dim!r} size {_dim_size(item.sizes[dim])} does not match "
                    f"primary size {_dim_size(primary.sizes[dim])}",
                    hint="Align surface and 3D inputs on matching spatial dimensions.",
                )
        if item.dims:
            _validate_shared_dataarray_coords(
                primary,
                item,
                shared_dims={str(d) for d in item.dims},
                label=f"primary and {name}",
            )
        if item.dims == spatial_dims:
            return item
        if set(item.dims) == set(spatial_dims):
            return item.transpose(*spatial_dims)
        xr_mod = import_xarray()
        spatial_tmpl = (
            primary.isel({vdim: 0}, drop=True) if vdim is not None else primary
        )
        _, bcast = xr_mod.broadcast(spatial_tmpl, item)
        return bcast

    all_sp_finite = all(not _is_nan_val(s) for s in spatial_shape)
    if is_dask_array(item) or (
        not prim_is_da and is_dataarray(item) and is_dask_array(item.data)
    ):
        raw_dask = item.data if is_dataarray(item) else item
        raw_shape = tuple(raw_dask.shape)
        if _shapes_compatible(raw_shape, spatial_shape):
            return raw_dask
        if raw_dask.ndim == 0 or (
            all_sp_finite
            and math.prod(int(s) for s in spatial_shape) == 1
            and raw_dask.size == 1
        ):
            if all_sp_finite:
                import dask.array as lazy_da

                return lazy_da.broadcast_to(
                    raw_dask.reshape(()), tuple(int(s) for s in spatial_shape)
                )
            return raw_dask
        raise FullposDimensionError(
            f"{name} shape {raw_shape!r} does not match spatial shape {spatial_shape!r}",
            hint=f"Pass a scalar or array with shape {spatial_shape!r}.",
        )

    arr = _extract_eager_array(item)
    if _shapes_compatible(arr.shape, spatial_shape):
        return arr
    if arr.ndim == 0 or (
        all_sp_finite
        and math.prod(int(s) for s in spatial_shape) == 1
        and arr.size == 1
    ):
        if all_sp_finite:
            return np.broadcast_to(
                arr.reshape(()), tuple(int(s) for s in spatial_shape)
            )
        return arr
    raise FullposDimensionError(
        f"{name} shape {arr.shape!r} does not match spatial shape {spatial_shape!r}",
        hint=f"Pass a scalar or array with shape {spatial_shape!r}.",
    )


def _extract_surface_1d(
    item: Any,
    selection: dict[str, slice],
    spatial_dims: tuple[str, ...],
    spatial_shape: tuple[int, ...],
    dtype: np.dtype[Any],
) -> np.ndarray | None:
    if item is None:
        return None
    if is_dataarray(item):
        sub = slice_aligned(item, selection) if selection else item
        raw = _extract_eager_array(sub)
    else:
        raw = _extract_eager_array(item)
        if selection:
            eff_sp_dims = spatial_dims or tuple(f"_sp_{i}" for i in range(raw.ndim))
            if raw.ndim == len(eff_sp_dims):
                raw = raw[tuple(selection.get(d, slice(None)) for d in eff_sp_dims)]
    if raw.shape != spatial_shape:
        if raw.ndim == 0 or (math.prod(spatial_shape) == 1 and raw.size == 1):
            raw = np.broadcast_to(raw.reshape(()), spatial_shape)
        else:
            raise FullposDimensionError(
                f"surface input shape {raw.shape!r} does not match spatial shape {spatial_shape!r}",
                hint=f"Pass a scalar or array with shape {spatial_shape!r}.",
            )
    return _as_contiguous_work_array(raw, dtype).ravel()


def _align_half_level_input(
    primary: Any,
    p_half: Any,
    *,
    is_da: bool,
    primary_shape: tuple[Any, ...],
    v_axis: int,
    nlev: int,
    spatial_dims: tuple[str, ...],
    half_level_dim: str | None,
    name: str = "p_half",
) -> tuple[Any, str | None]:
    if is_da and is_dataarray(p_half):
        if half_level_dim is not None:
            if half_level_dim not in p_half.dims:
                raise FullposDimensionError(
                    f"half_level_dim {half_level_dim!r} not found in {name} dims {p_half.dims!r}",
                    hint=f"Pass half_level_dim equal to one of {p_half.dims!r}.",
                )
            h_vdim = half_level_dim
        else:
            cand = [str(d) for d in p_half.dims if str(d) not in spatial_dims]
            if len(cand) != 1:
                raise FullposDimensionError(
                    f"{name} dims {p_half.dims!r} must contain one half-level dim and spatial dims {spatial_dims!r}",
                    hint="Specify half_level_dim=... explicitly if dimension names are ambiguous.",
                )
            h_vdim = cand[0]
        if _dims_mismatch(p_half.sizes[h_vdim], nlev + 1):
            raise FullposDimensionError(
                f"{name} half-level length {_dim_size(p_half.sizes[h_vdim])} must equal nlev + 1 ({nlev + 1})",
                hint=f"Provide {nlev + 1} interface (half-level) values for {nlev} full model levels.",
            )
        p_half_spatial = [str(d) for d in p_half.dims if str(d) != h_vdim]
        bad_dims = [d for d in p_half_spatial if d not in spatial_dims]
        if bad_dims:
            raise FullposDimensionError(
                f"{name} dims {p_half.dims!r} are incompatible with spatial dims {spatial_dims!r}",
                hint=f"Ensure {name} spatial dimensions are a subset of {spatial_dims!r}.",
            )
        for dim in p_half_spatial:
            if _dims_mismatch(p_half.sizes[dim], primary.sizes[dim]):
                raise FullposDimensionError(
                    f"{name} dim {dim!r} size {_dim_size(p_half.sizes[dim])} does not match "
                    f"primary size {_dim_size(primary.sizes[dim])}",
                    hint="Align half-level and full-level inputs on matching spatial dimensions.",
                )
        if p_half_spatial:
            _validate_shared_dataarray_coords(
                primary,
                p_half,
                shared_dims=set(p_half_spatial),
                label=f"primary and {name}",
            )
        target_dims = list(primary.dims)
        target_dims[v_axis] = h_vdim
        if set(p_half.dims) == set(target_dims):
            aligned = (
                p_half
                if tuple(p_half.dims) == tuple(target_dims)
                else p_half.transpose(*target_dims)
            )
        else:
            xr_mod = import_xarray()
            vdim = str(primary.dims[v_axis])
            spatial_tmpl = primary.isel({vdim: 0}, drop=True)
            _, bcast = xr_mod.broadcast(spatial_tmpl, p_half)
            aligned = bcast.transpose(*target_dims)
        return aligned, h_vdim

    expected = (*primary_shape[:v_axis], nlev + 1, *primary_shape[v_axis + 1 :])
    if is_dask_array(p_half) or (
        not is_da and is_dataarray(p_half) and is_dask_array(p_half.data)
    ):
        raw_dask = p_half.data if is_dataarray(p_half) else p_half
        if not _shapes_compatible(tuple(raw_dask.shape), expected):
            raise FullposDimensionError(
                f"{name} shape {tuple(raw_dask.shape)!r} does not match expected {expected!r}",
                hint=f"Reshape {name} to {expected!r} (nlev + 1 along the vertical axis).",
            )
        return raw_dask, None
    arr = _extract_eager_array(p_half)
    if not _shapes_compatible(arr.shape, expected):
        raise FullposDimensionError(
            f"{name} shape {arr.shape!r} does not match expected {expected!r}",
            hint=f"Reshape {name} to {expected!r} (nlev + 1 along the vertical axis).",
        )
    return arr, None


def _slice_3d_block(
    item: Any,
    selection: dict[str, slice],
    *,
    dims: Sequence[str] | None,
    vdim: str | None,
    v_axis: int,
    k_slice: slice | None,
) -> np.ndarray:
    if is_dataarray(item):
        sub = slice_aligned(item, selection) if selection else item
        if k_slice is not None:
            assert vdim is not None
            sub = sub.isel({vdim: k_slice})
        return _extract_eager_array(sub)
    raw = _extract_eager_array(item)
    if selection:
        if dims:
            np_vdim = (
                vdim
                if vdim is not None
                else (str(dims[v_axis]) if v_axis < len(dims) else None)
            )
            idx = tuple(
                k_slice
                if (k_slice is not None and str(d) == np_vdim)
                else selection.get(str(d), slice(None))
                for d in dims
            )
        else:
            idx_list: list[slice] = []
            sp_i = 0
            for ax in range(raw.ndim):
                if ax == v_axis:
                    idx_list.append(k_slice if k_slice is not None else slice(None))
                else:
                    idx_list.append(selection.get(f"_sp_{sp_i}", slice(None)))
                    sp_i += 1
            idx = tuple(idx_list)
        return raw[idx]
    if k_slice is not None:
        idx = tuple(k_slice if ax == v_axis else slice(None) for ax in range(raw.ndim))
        return raw[idx]
    return raw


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
        return _slice_3d_block(
            item, sel, dims=dims, vdim=vdim, v_axis=v_axis, k_slice=None
        )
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


def _extract_sfc_flat(
    raw: Any, dtype: np.dtype[Any], blk_spatial: tuple[int, ...] = ()
) -> np.ndarray:
    arr = np.asarray(raw)
    _validate_integer_cast(arr, dtype)
    if blk_spatial and (
        arr.ndim == 0 or (arr.size == 1 and math.prod(blk_spatial) > 1)
    ):
        arr = np.broadcast_to(arr.reshape(()), blk_spatial)
    if arr.dtype != dtype or not arr.flags.c_contiguous:
        arr = np.ascontiguousarray(arr, dtype=dtype)
    return arr.ravel()


def _run_eager_column_slabs(
    primary: Any,
    *,
    is_da: bool,
    primary_shape: tuple[Any, ...],
    full_shape: tuple[Any, ...],
    vdim: str | None,
    v_axis: int,
    nlev: int,
    spatial_dims: tuple[str, ...],
    spatial_shape: tuple[Any, ...],
    chunks: Any,
    n_fields: int,
    itemsize: int,
    budget: ResourceBudget | None,
    num_threads: int | None,
    full_items: Sequence[Any],
    half_items: Sequence[Any],
    sfc_items: Sequence[Any],
    run_block: Callable[
        [list[Any], list[Any], list[Any], int, tuple[int, ...]],
        Any,
    ],
    output_specs: Sequence[tuple[str, str, str]] | None = None,
    ph_vdim_resolved: str | None = None,
    primary_is_half: bool = False,
    subcolumn_count: int | None = None,
    resolve_chunks_fn: Callable[..., Any] = resolve_leading_slab_chunks,
    extract_item_fn: Callable[..., Any] | None = None,
    extract_sfc_fn: Callable[..., Any] | None = None,
) -> Any:
    """Plan, execute, and stitch eager leading-spatial slabs for column operators."""
    eff_extract_item = (
        _extract_eager_column_item if extract_item_fn is None else extract_item_fn
    )
    eff_extract_sfc = (
        _extract_eager_column_sfc if extract_sfc_fn is None else extract_sfc_fn
    )
    selections, eff_prim_dims, eff_spatial_dims = _plan_eager_leading_slabs(
        primary,
        is_da=is_da,
        shape=primary_shape,
        vdim=vdim,
        v_axis=v_axis,
        spatial_dims=spatial_dims,
        chunks=chunks,
        n_fields=n_fields,
        itemsize=itemsize,
        budget=budget,
        resolve_chunks_fn=resolve_chunks_fn,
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

    eager_full = [
        _extract_eager_array(val) if is_dataarray(val) else val for val in full_items
    ]
    eager_half = [
        _extract_eager_array(val) if is_dataarray(val) else val for val in half_items
    ]
    eager_sfc = [
        _extract_eager_array(val) if is_dataarray(val) else val for val in sfc_items
    ]

    stitched: Any = None
    loop_budget_ctx = resource_budget(budget) if budget is not None else nullcontext()
    with loop_budget_ctx, scoped_threads(num_threads):
        for sel in selections:
            if sel:
                blk_shape = tuple(
                    len(range(*sel[d].indices(int(sz)))) if d in sel else int(sz)
                    for d, sz in zip(eff_prim_dims, primary_shape, strict=False)
                )
                blk_v_axis = v_axis
                blk_spatial = blk_shape[:blk_v_axis] + blk_shape[blk_v_axis + 1 :]
            else:
                blk_v_axis = v_axis
                blk_spatial = spatial_shape

            blk_full_in = [
                eff_extract_item(
                    val,
                    sel,
                    is_da=False,
                    dims=eff_prim_dims,
                    vdim=plan_vdim,
                    v_axis=v_axis,
                )
                for val in eager_full
            ]
            blk_half_in = [
                eff_extract_item(
                    val,
                    sel,
                    is_da=False,
                    dims=eff_half_dims,
                    vdim=half_vdim_for_slice,
                    v_axis=v_axis,
                )
                for val in eager_half
            ]
            blk_sfc_in = [
                eff_extract_sfc(val, sel, is_da=False, spatial_dims=eff_spatial_dims)
                for val in eager_sfc
            ]

            raw_out = run_block(
                blk_full_in, blk_half_in, blk_sfc_in, blk_v_axis, blk_spatial
            )
            if output_specs is not None:
                out_blk: Any = {
                    key: raw_out[i] for i, (key, _, _) in enumerate(output_specs)
                }
            else:
                out_blk = raw_out

            if len(selections) == 1:
                stitched = out_blk
                break

            if output_specs is not None:
                if stitched is None:
                    stitched = {}
                    for key, kind, _ in output_specs:
                        if kind == "full":
                            shape_k: tuple[Any, ...] = (
                                *full_shape[:v_axis],
                                nlev,
                                *full_shape[v_axis + 1 :],
                            )
                        elif kind == "half":
                            shape_k = (
                                *full_shape[:v_axis],
                                nlev + 1,
                                *full_shape[v_axis + 1 :],
                            )
                        elif kind == "sub":
                            assert subcolumn_count is not None
                            shape_k = (subcolumn_count, *full_shape)
                        else:
                            shape_k = spatial_shape
                        stitched[key] = np.empty(shape_k, dtype=out_blk[key].dtype)
                for key, kind, _ in output_specs:
                    if kind == "sub":
                        target: tuple[slice, ...] = (
                            slice(None),
                            *(sel.get(d, slice(None)) for d in eff_prim_dims),
                        )
                    else:
                        dims_k = (
                            eff_prim_dims
                            if kind == "full"
                            else (eff_half_dims if kind == "half" else eff_spatial_dims)
                        )
                        target = tuple(sel.get(d, slice(None)) for d in dims_k)
                    _stitch_target_into(stitched[key], out_blk[key], target)
            else:

                def _stitch_val(
                    buf: np.ndarray | None,
                    part: np.ndarray,
                    *,
                    _sel: dict[str, slice] = sel,
                ) -> np.ndarray:
                    arr = np.asarray(part)
                    is_3d = arr.ndim == len(eff_prim_dims)
                    dims_k = eff_prim_dims if is_3d else eff_spatial_dims
                    if buf is None:
                        shape_k = full_shape if is_3d else spatial_shape
                        buf = np.empty(shape_k, dtype=arr.dtype)
                    target = tuple(_sel.get(d, slice(None)) for d in dims_k)
                    _stitch_target_into(buf, arr, target)
                    return buf

                if isinstance(out_blk, dict):
                    if stitched is None:
                        stitched = {k: None for k in out_blk}
                    for k, part in out_blk.items():
                        stitched[k] = _stitch_val(stitched[k], part)
                else:
                    stitched = _stitch_val(stitched, out_blk)

    return stitched


def _has_lazy_storage(item: Any) -> bool:
    return item is not None and (is_dask_xarray(item) or is_dask_array(item))


def _has_finite_chunks(chunks_t: Any) -> bool:
    return (
        isinstance(chunks_t, tuple)
        and all(isinstance(dim_c, tuple) for dim_c in chunks_t)
        and not any(_is_nan_val(sz) for dim_c in chunks_t for sz in dim_c)
    )


def _is_valid_chunk_tuple(target_chunks: Any, shape: tuple[int, ...]) -> bool:
    if not isinstance(target_chunks, tuple) or len(target_chunks) != len(shape):
        return False
    for dim_c, dim_len in zip(target_chunks, shape, strict=False):
        if isinstance(dim_c, tuple):
            if (
                any(_is_nan_val(sz) for sz in dim_c)
                or sum(int(sz) for sz in dim_c) != dim_len
            ):
                return False
        elif isinstance(dim_c, int):
            if dim_c != -1 and dim_c <= 0:
                return False
        else:
            return False
    return True


def _to_lazy_block_array(item: Any, lazy_mod: Any, target_chunks: Any) -> Any:
    if is_dataarray(item):
        data = item.data
        if is_dask_array(data):
            return data
        arr = np.asarray(data)
    elif is_dask_array(item):
        return item
    else:
        arr = np.asarray(item)
    if target_chunks is None:
        eff_chunks: Any = "auto"
    elif isinstance(target_chunks, str):
        eff_chunks = target_chunks
    elif _is_valid_chunk_tuple(target_chunks, arr.shape):
        eff_chunks = target_chunks
    else:
        eff_chunks = "auto" if arr.ndim == 0 else arr.shape
    return lazy_mod.from_array(arr, chunks=eff_chunks)


def _resolve_lazy_target_chunks(
    prim: Any,
    items: Sequence[Any],
    out_shape: tuple[Any, ...] | None,
) -> Any:
    if _has_lazy_storage(prim):
        pc = prim.data.chunks if is_dataarray(prim) else prim.chunks
        if _has_finite_chunks(pc):
            return pc
    prim_shape = tuple(prim.shape) if hasattr(prim, "shape") else None
    for item in items:
        if _has_lazy_storage(item):
            ic = item.data.chunks if is_dataarray(item) else item.chunks
            ishape = tuple(item.shape)
            if (
                _has_finite_chunks(ic)
                and (out_shape is None or _shapes_compatible(ishape, out_shape))
                and (prim_shape is None or _shapes_compatible(ishape, prim_shape))
            ):
                return ic
    return "auto"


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
    if slab_chunk_arg == "auto" and len(shape) > 1 and shape[0] == 1 and 0 not in shape:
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
                _coerce_output_array(part, work_dtype, _slot_dtype(i)).reshape(
                    orig_shape
                )
                for i, part in enumerate(raw_out)
            )
        return _coerce_output_array(raw_out, work_dtype, _slot_dtype(0)).reshape(
            orig_shape
        )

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
                None
                if item is None
                else _as_contiguous_work_array(item[start:stop], _in_dtype(i))
                for i, item in enumerate(worked_inputs)
            ]
            piece = kernel(*slab_args)
            if isinstance(piece, tuple):
                if out_multi is None:
                    out_multi = tuple(
                        np.empty(
                            work_shape,
                            dtype=_resolve_output_dtype(
                                np.asarray(p), work_dtype, _slot_dtype(i)
                            ),
                        )
                        for i, p in enumerate(piece)
                    )
                for buf, part in zip(out_multi, piece, strict=False):
                    buf[start:stop] = part
            else:
                if out_single is None:
                    piece_arr = _coerce_output_array(piece, work_dtype, _slot_dtype(0))
                    out_single = np.empty(work_shape, dtype=piece_arr.dtype)
                out_single[start:stop] = piece

    if out_multi is not None:
        return (
            tuple(buf.reshape(orig_shape) for buf in out_multi)
            if collapsed
            else out_multi
        )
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
            for arr, out_name in zip(result, names, strict=False)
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
    input_units: Sequence[str | None] | None = None,
    input_names: Sequence[str] | None = None,
    output_units: str | Sequence[str | None] | None = None,
) -> Any:
    """Execute a pointwise physics kernel across budget-bounded slabs or lazy Dask blocks."""
    if is_dataset(primary):
        raise TypeError(
            "run_pointwise_slabbed expects an array or xarray.DataArray, not Dataset"
        )

    eff_policy = coerce_planner_policy(policy)
    expected_outputs = (
        n_outputs
        if n_outputs is not None
        else (len(output_names) if output_names is not None else 1)
    )
    if output_dtypes is not None and len(output_dtypes) != expected_outputs:
        raise ValueError(
            f"output_dtypes length ({len(output_dtypes)}) must match output count ({expected_outputs})"
        )

    def _target_dtype(idx: int) -> np.dtype[Any] | None:
        return None if output_dtypes is None else output_dtypes[idx]

    resolved_constants = coerce_constants(constants)
    extras_list = list(extra_inputs)

    pint_ctx: PintContext | None = None
    if input_units is not None:
        raw_all = [primary, *extras_list]
        if len(input_units) != len(raw_all):
            raise ValueError(
                f"input_units length ({len(input_units)}) must match input count ({len(raw_all)})"
            )
        names = (
            input_names
            if input_names is not None
            else tuple(f"input_{i}" for i in range(len(raw_all)))
        )
        converted: list[Any] = []
        for idx, (item, q_spec) in enumerate(zip(raw_all, input_units, strict=False)):
            arg_name = names[idx] if idx < len(names) else f"input_{idx}"
            conv_item, item_pint = convert_to_si(item, q_spec, name=arg_name)
            pint_ctx = merge_pint_context(pint_ctx, item_pint)
            converted.append(conv_item)
        primary = converted[0]
        extras_list = converted[1:]

    eff_output_units: str | Sequence[str | None] | None = output_units
    if eff_output_units is None and extra_attrs and "units" in extra_attrs:
        eff_output_units = str(extra_attrs["units"])

    template: xr.DataArray | None = primary if is_dataarray(primary) else None
    if template is None:
        da_extras = [item for item in extras_list if is_dataarray(item)]
        if da_extras:
            template = max(da_extras, key=lambda x: x.ndim)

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
            [
                item
                for item, dt in zip(all_inputs, input_dtypes, strict=False)
                if dt is None
            ]
        )

    has_unknown_shape = any(
        _is_nan_val(s)
        for item in all_inputs
        if item is not None and hasattr(item, "shape")
        for s in item.shape
    )
    bcast_shape: tuple[int, ...] | None = None
    if not has_unknown_shape:
        item_shapes = [
            tuple(int(s) for s in item.shape)
            if hasattr(item, "shape")
            else np.asarray(item).shape
            for item in all_inputs
            if item is not None
        ]
        try:
            bcast_shape = np.broadcast_shapes(*item_shapes)
        except ValueError as exc:
            prim_shape = item_shapes[0]
            bad_shape = next(
                (s for s in item_shapes[1:] if s != prim_shape), prim_shape
            )
            raise ValueError(
                f"extra input shape {bad_shape!r} does not match primary shape {prim_shape!r}"
            ) from exc
        if (
            template is not None
            and tuple(int(s) for s in template.shape) != bcast_shape
        ):
            template = None
    elif template is not None:
        max_ndim = max(
            len(item.shape) if hasattr(item, "shape") else np.asarray(item).ndim
            for item in all_inputs
            if item is not None
        )
        if template.ndim != max_ndim:
            template = None

    slab_chunk_arg, lead_chunks = _normalize_slab_chunks_arg(chunks, template)
    has_lazy = any(_has_lazy_storage(item) for item in all_inputs)

    if has_lazy:
        import dask.array as lazy_da

        target_chunks = _resolve_lazy_target_chunks(primary, all_inputs, bcast_shape)
        non_none_indices = [
            idx for idx, item in enumerate(all_inputs) if item is not None
        ]
        lazy_arrays = [
            _to_lazy_block_array(all_inputs[idx], lazy_da, target_chunks)
            for idx in non_none_indices
        ]
        try:
            bcast = lazy_da.broadcast_arrays(*lazy_arrays)
        except ValueError as exc:
            raise ValueError(
                f"extra input shapes do not match primary shape {getattr(primary, 'shape', None)!r}: {exc}"
            ) from exc
        ndim = bcast[0].ndim
        base_chunks = bcast[0].chunks
        out_shape = tuple(bcast[0].shape)
        wrap_template = (
            template
            if (
                template is not None
                and _shapes_compatible(tuple(template.shape), out_shape)
            )
            else None
        )
        total_inputs = len(all_inputs)

        def _reconstruct_block(
            blocks: tuple[np.ndarray, ...],
        ) -> list[np.ndarray | None]:
            rebuilt: list[np.ndarray | None] = [None] * total_inputs
            for pos, orig_idx in enumerate(non_none_indices):
                rebuilt[orig_idx] = np.asarray(blocks[pos])
            return rebuilt

        eff_threads = active_num_threads(num_threads)

        def _run_slab_block(blocks: tuple[np.ndarray, ...]) -> Any:
            rebuilt = _reconstruct_block(blocks)
            with (
                resource_budget(budget, policy=eff_policy)
                if (budget is not None or eff_policy is not None)
                else nullcontext()
            ):
                return _execute_slabbed_arrays(
                    rebuilt,
                    work_dtype=work_dtype,
                    kernel=kernel,
                    operator=operator,
                    slab_chunk_arg=slab_chunk_arg,
                    num_threads=eff_threads,
                    cost_profile=cost_profile,
                    budget=budget,
                    policy=eff_policy,
                    output_dtypes=output_dtypes,
                    input_dtypes=input_dtypes,
                )

        single_dt = (
            work_dtype if _target_dtype(0) is None else np.dtype(_target_dtype(0))
        )

        def _block_single(*blocks: np.ndarray) -> np.ndarray:
            return _coerce_output_array(_run_slab_block(blocks), work_dtype, single_dt)

        if n_outputs is not None and n_outputs > 1:
            slot_dtypes = [
                work_dtype if _target_dtype(i) is None else np.dtype(_target_dtype(i))
                for i in range(n_outputs)
            ]
            pack_chunks = tuple((1,) * len(c) for c in base_chunks)

            def _pack_block(*blocks: np.ndarray) -> np.ndarray:
                res = _run_slab_block(blocks)
                packed_tuple = tuple(
                    _coerce_output_array(res[i], work_dtype, slot_dtypes[i])
                    for i in range(n_outputs)
                )
                return _pack_boxed_tuple(packed_tuple, ndim)

            packed = map_blocks_with_context(
                _pack_block,
                *bcast,
                context_num_threads=eff_threads,
                context_budget=budget,
                context_policy=eff_policy,
                dtype=object,
                chunks=pack_chunks,
                meta=np.empty((1,) * ndim, dtype=object),
            )
            lazy_results = []
            for out_idx, meta_dt in enumerate(slot_dtypes):

                def _unpack_slot(
                    pack_blk: np.ndarray, _idx: int = out_idx
                ) -> np.ndarray:
                    return _unpack_boxed_slot(pack_blk, _idx)

                lazy_results.append(
                    map_blocks_with_context(
                        _unpack_slot,
                        packed,
                        context_num_threads=eff_threads,
                        context_budget=budget,
                        context_policy=eff_policy,
                        dtype=meta_dt,
                        chunks=base_chunks,
                        meta=np.empty((0,) * ndim, dtype=meta_dt),
                    )
                )
            raw_res: Any = tuple(lazy_results)
        else:
            raw_res = map_blocks_with_context(
                _block_single,
                *bcast,
                context_num_threads=eff_threads,
                context_budget=budget,
                context_policy=eff_policy,
                dtype=single_dt,
                chunks=base_chunks,
                meta=np.empty((0,) * ndim, dtype=single_dt),
            )

        return wrap_pint_output(
            _wrap_pointwise_outputs(
                raw_res,
                wrap_template,
                keep_attrs=keep_attrs,
                extra_attrs=extra_attrs,
                output_names=output_names,
                history_op=history_op,
                resolved_constants=resolved_constants,
            ),
            pint_ctx,
            eff_output_units,
        )

    assert bcast_shape is not None
    eager_arrays: list[np.ndarray | None] = []
    for item in all_inputs:
        if item is None:
            eager_arrays.append(None)
            continue
        arr = _extract_eager_array(item)
        eager_arrays.append(
            arr if arr.shape == bcast_shape else np.broadcast_to(arr, bcast_shape)
        )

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
                    target = tuple(
                        selection.get(str(d), slice(None)) for d in template.dims
                    )
                    sel_arrays = [
                        None if arr is None else arr[target] for arr in eager_arrays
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
                    target = tuple(
                        selection.get(str(d), slice(None)) for d in template.dims
                    )
                    if isinstance(block_res, tuple):
                        if out_multi is None:
                            out_multi = tuple(
                                np.empty(bcast_shape, dtype=np.dtype(p.dtype))
                                for p in block_res
                            )
                        for buf, part in zip(out_multi, block_res, strict=False):
                            _stitch_target_into(buf, np.asarray(part), target)
                    else:
                        if out_single is None:
                            out_single = np.empty(
                                bcast_shape,
                                dtype=np.dtype(np.asarray(block_res).dtype),
                            )
                        _stitch_target_into(out_single, np.asarray(block_res), target)
                raw_out: Any = out_multi if out_multi is not None else out_single
                return wrap_pint_output(
                    _wrap_pointwise_outputs(
                        raw_out,
                        template,
                        keep_attrs=keep_attrs,
                        extra_attrs=extra_attrs,
                        output_names=output_names,
                        history_op=history_op,
                        resolved_constants=resolved_constants,
                    ),
                    pint_ctx,
                    eff_output_units,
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

    return wrap_pint_output(
        _wrap_pointwise_outputs(
            raw_out,
            template,
            keep_attrs=keep_attrs,
            extra_attrs=extra_attrs,
            output_names=output_names,
            history_op=history_op,
            resolved_constants=resolved_constants,
        ),
        pint_ctx,
        eff_output_units,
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
        raise ValueError(
            f"direction must be 'top_down' or 'bottom_up', got {direction!r}"
        )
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
                return list(
                    _iter_fixed_vertical_ranges(nlev, step_hint, direction=direction)
                )
        _ = acc.estimate_memory_bytes(nlev)
    return list(_iter_fixed_vertical_ranges(nlev, step_hint, direction=direction))


@lru_cache(maxsize=1)
def _get_stitch_slab_into() -> Any:
    return load_native_fn("stitch_slab_into")


def _stitch_target_into(
    dst: np.ndarray, src: np.ndarray, target: tuple[slice, ...]
) -> None:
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
    out_dims: tuple[str, ...] | None = None,
    out_shape: tuple[int, ...] | None = None,
) -> Any:
    if len(block_results) == 1:
        return block_results[0][1]
    if template is not None:
        eff_out_dims = tuple(
            str(d) for d in template.dims if not (drop_vertical_dim and str(d) == vdim)
        )
        eff_out_shape = tuple(int(template.sizes[d]) for d in eff_out_dims)
    else:
        assert out_dims is not None and out_shape is not None
        eff_out_dims = out_dims
        eff_out_shape = out_shape

    first = block_results[0][1]
    if isinstance(first, Mapping):
        stitched: dict[str, np.ndarray] = {}
        for key, sample in first.items():
            sample_arr = np.asarray(sample)
            buf = np.empty(eff_out_shape, dtype=sample_arr.dtype)
            for selection, res_map in block_results:
                target = tuple(selection.get(d, slice(None)) for d in eff_out_dims)
                _stitch_target_into(buf, np.asarray(res_map[key]), target)
            stitched[str(key)] = buf
        return stitched

    first_arr = np.asarray(first)
    buf = np.empty(eff_out_shape, dtype=first_arr.dtype)
    for selection, res_val in block_results:
        target = tuple(selection.get(d, slice(None)) for d in eff_out_dims)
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
    primary_unit: str | None = None,
    primary_name: str = "primary",
    extra_units: Sequence[str | None] | None = None,
    extra_names: Sequence[str] | None = None,
    output_units: str | Mapping[str, str | None] | None = None,
    pint_context: PintContext | None = None,
) -> Any:
    """Execute a 3D column streaming accumulator via ``VerticalStreamPlan`` and ``scoped_threads``."""
    if is_dataset(primary):
        raise TypeError(
            "run_column_streamed expects an array or xarray.DataArray, not Dataset"
        )

    pint_ctx = pint_context
    if primary_unit is not None:
        primary, prim_pint = convert_to_si(primary, primary_unit, name=primary_name)
        pint_ctx = merge_pint_context(pint_ctx, prim_pint)
    if extra_units is not None and extra_arrays:
        if len(extra_units) != len(extra_arrays):
            raise ValueError(
                f"extra_units length ({len(extra_units)}) must match extra_arrays length ({len(extra_arrays)})"
            )
        conv_extras: list[Any] = []
        for idx, (arr, u_spec) in enumerate(
            zip(extra_arrays, extra_units, strict=False)
        ):
            e_name = (
                extra_names[idx]
                if (extra_names and idx < len(extra_names))
                else f"extra_{idx}"
            )
            c_arr, e_pint = convert_to_si(arr, u_spec, name=e_name)
            pint_ctx = merge_pint_context(pint_ctx, e_pint)
            conv_extras.append(c_arr)
        extra_arrays = tuple(conv_extras)

    eff_output_units: str | Mapping[str, str | None] | None = output_units
    if eff_output_units is None and extra_attrs and "units" in extra_attrs:
        eff_output_units = str(extra_attrs["units"])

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
                leading_chunk_selections(
                    template, vertical_dim=vdim, chunks=plan.lead_chunks
                )
            )
            raw_arr: np.ndarray | None = None
            np_dims: tuple[str, ...] = ()
            np_out_dims: tuple[str, ...] | None = None
            np_out_shape: tuple[int, ...] | None = None
        else:
            raw_arr = _extract_eager_array(primary)
            if raw_arr.ndim == 0:
                raise ValueError("column streaming requires at least 1D input")
            v_axis = int(axis) + raw_arr.ndim if int(axis) < 0 else int(axis)
            if v_axis < 0 or v_axis >= raw_arr.ndim:
                raise ValueError(
                    f"axis {axis} is out of bounds for {raw_arr.ndim}D input"
                )
            vdim = vertical_dim if vertical_dim is not None else f"axis_{v_axis}"
            nlev = int(raw_arr.shape[v_axis])
            if nlev <= 0:
                raise ValueError("vertical axis must be non-empty")
            v_chunk_explicit, lead_chunks = parse_chunks_arg(chunks, vdim)
            if lead_chunks is not None:
                raise TypeError(
                    "mapping chunks with non-vertical dims require an xarray.DataArray"
                )
            ncol = max(1, raw_arr.size // nlev)
            eff_itemsize = max(1, raw_arr.dtype.itemsize)
            planned_k = resolve_slab_chunk_size(
                nlev,
                ncol,
                eff_itemsize,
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
            dims_list: list[str] = []
            sp_idx = 0
            for ax_i in range(raw_arr.ndim):
                if ax_i == v_axis:
                    dims_list.append(vdim)
                else:
                    dims_list.append(f"_sp_{sp_idx}")
                    sp_idx += 1
            np_dims = tuple(dims_list)
            np_spatial_dims = tuple(d for d in np_dims if d != vdim)
            np_out_dims = tuple(
                d for d in np_dims if not (drop_vertical_dim and d == vdim)
            )
            np_out_shape = tuple(
                int(raw_arr.shape[i])
                for i in range(raw_arr.ndim)
                if not (drop_vertical_dim and i == v_axis)
            )
            explicit_np_lead: dict[str, int] | None = None
            if not should_stream and isinstance(chunks, int) and np_spatial_dims:
                explicit_np_lead = resolve_leading_chunks_arg(
                    chunks, np_dims, vdim=vdim, label="input"
                )
            np_lead_chunks: dict[str, int] | None = explicit_np_lead
            if np_spatial_dims:
                np_plan_obj = type(
                    "_ColStreamStub",
                    (),
                    {
                        "dims": np_dims,
                        "sizes": dict(zip(np_dims, raw_arr.shape, strict=False)),
                        "size": int(raw_arr.size),
                        "dtype": raw_arr.dtype,
                    },
                )()
                if auto_stream is not False and (
                    not should_stream or v_chunk_explicit is None
                ):
                    np_lead_chunks = resolve_leading_slab_chunks(
                        np_plan_obj,
                        exclude_dims=(vdim,),
                        vdim=vdim,
                        nout=1,
                        n_fields=n_fields,
                        itemsize=eff_itemsize,
                        vertical_streaming_supported=allow_vertical_stream,
                        explicit_chunks=explicit_np_lead,
                    )
                selections = list(
                    leading_chunk_selections(
                        np_plan_obj, vertical_dim=vdim, chunks=np_lead_chunks
                    )
                )
            else:
                selections = [{}]
            plan = VerticalStreamPlan(
                should_stream=should_stream,
                v_chunk_levels=v_chunk_explicit if should_stream else None,
                lead_chunks=np_lead_chunks,
                storage_chunk_levels=None,
                planned_chunk_levels=planned_k,
            )

        if auto_stream is False and (
            plan.should_stream or plan.v_chunk_levels is not None
        ):
            plan = dataclasses.replace(
                plan,
                should_stream=False,
                v_chunk_levels=None,
                planned_chunk_levels=nlev,
            )

        block_results: list[tuple[dict[str, slice], Any]] = []
        with scoped_threads(num_threads):
            for selection in selections:
                if template is not None:
                    block: Any = template.isel(selection) if selection else template
                    block_nlev = int(block.sizes[vdim])
                else:
                    assert raw_arr is not None
                    block = (
                        raw_arr[tuple(selection.get(d, slice(None)) for d in np_dims)]
                        if selection
                        else raw_arr
                    )
                    block_nlev = int(block.shape[v_axis])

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
                out_dims=np_out_dims,
                out_shape=np_out_shape,
            )
    return wrap_pint_output(
        _wrap_column_output(
            stitched,
            template,
            vdim=vdim,
            drop_vertical_dim=drop_vertical_dim,
            keep_attrs=keep_attrs,
            extra_attrs=extra_attrs,
            history_op=history_op,
            resolved_constants=resolved_constants,
        ),
        pint_ctx,
        eff_output_units,
    )
