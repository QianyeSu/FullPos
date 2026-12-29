"""Cumulative pressure-weighted vertical integration (``column_cumsum``) and
zero-3D cross-chunk ``StreamingColumnCumsumAccumulator``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, overload

import numpy as np

from .._resource_budget import (
    _DEFAULT_PLANNER_POLICY,
    _resolve_per_worker_budget_bytes,
    get_active_resource_budget,
    resolve_planner_policy_dict,
    scoped_threads,
)
from .._xarray_compat import import_xarray, is_dataarray, is_xarray
from ..errors import FullposDimensionError
from ..metadata import append_history
from ..native import load_native_fn
from ._common import normalize_pressure_input, normalize_surface_pressure_to_pa, pressure_to_pa_obj
from ._level_order import hybrid_levels_reversed, pressure_levels_reversed
from ._shape_utils import shape_has_unknown
from ._stream_dispatch import (
    _prod,
    leading_chunk_selections,
    resolve_vertical_dataset_selection,
    slice_aligned,
    view_da_strided_3d,
    view_nd_strided_3d,
)
from .column_integral import (
    _align_ds_var_aux,
    _auto_lead_chunks_for_budget,
    _build_coord_kwargs_for_selection,
    _build_shared_ds_coords,
    _clean_surface_attrs,
    _finalize_vertical_dataset,
    _flatten_surface,
    _iter_adaptive_vertical_ranges,
    _normalize_da_surface_field,
    _parse_hybrid_coeffs,
    _prepare_surface_field,
    _resolve_coord_kwargs,
    _resolve_da_coord_mode,
    _resolve_eager_streaming_plan,
    _resolve_vertical_streaming_plan,
    _resolve_work_dtype,
    _validate_nd_axis,
)
from .constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
    format_history_with_constants,
)

if TYPE_CHECKING:
    import xarray as xr

    from .._types import ArrayLike, ChunkMapping, FieldLike, NumpyArray, ScalarOrArray


def _normalize_direction(direction: str) -> str:
    norm = str(direction).strip().lower().replace("-", "_")
    if norm not in {"top_down", "bottom_up"}:
        raise ValueError(f"direction must be 'top_down' or 'bottom_up', got {direction!r}")
    return norm


def _normalize_level_location(level_location: str) -> str:
    norm = str(level_location).strip().lower()
    if norm not in {"full", "half"}:
        raise ValueError(f"level_location must be 'full' or 'half', got {level_location!r}")
    return norm


def _build_cumsum_da_coords(
    template: xr.DataArray,
    vertical_dim: str,
    out_vdim: str,
    out_nlev: int,
    p_1d: bool,
    p_obj: Any,
    coord_mode: str,
) -> tuple[tuple[str, ...], dict[str, Any]]:
    dims = tuple(out_vdim if str(d) == vertical_dim else str(d) for d in template.dims)
    coords: dict[str, Any] = {}
    for d in template.dims:
        d_str = str(d)
        if d_str == vertical_dim:
            if out_vdim == vertical_dim and vertical_dim in template.coords:
                c = template.coords[vertical_dim]
                if c.ndim == 1 and c.size == out_nlev:
                    coords[vertical_dim] = (c.dims, c.values, dict(c.attrs))
            elif coord_mode == "p_half" and p_1d and p_obj is not None:
                arr = np.asarray(p_obj)
                if arr.size == out_nlev:
                    coords[out_vdim] = ((out_vdim,), arr, {"units": "Pa"})
            continue
        if d_str in template.coords and template.coords[d_str].ndim == 1:
            c = template.coords[d_str]
            coords[d_str] = (c.dims, c.values, dict(c.attrs))
    for name, coord in template.coords.items():
        name_str = str(name)
        if name_str in coords:
            continue
        if vertical_dim in coord.dims:
            if out_vdim == vertical_dim and coord.sizes[vertical_dim] == out_nlev:
                coords[name_str] = (coord.dims, coord.values, dict(coord.attrs))
            continue
        if all(str(cd) in dims for cd in coord.dims):
            coords[name_str] = (coord.dims, coord.values, dict(coord.attrs))
    return dims, coords


def _levels_reversed(
    *,
    pressure: Any = None,
    half_pressures: Any = None,
    hybrid_coefficients: Any = None,
    surface_pressure: Any = None,
) -> bool:
    """Return ``True`` when level index 0 is the bottom (pressure decreasing with index)."""
    if hybrid_coefficients is not None:
        return hybrid_levels_reversed(hybrid_coefficients[0], hybrid_coefficients[1], surface_pressure)
    p_raw = half_pressures if half_pressures is not None else pressure
    return False if p_raw is None else pressure_levels_reversed(p_raw)


def _stream_cumsum_chunks(
    acc: Any,
    *,
    nlev: int,
    out_nlev: int,
    v_axis: int,
    direction: str,
    out_view: np.ndarray,
    fetch_chunk: Callable[[int, int], Any],
    explicit_chunk_levels: int | None = None,
    storage_chunk_levels: int | None = None,
    reversed_levels: bool = False,
) -> None:
    # The native state walks chunks in physical order: ascending level index when
    # ``direction == "top_down"`` on an ascending-pressure axis (or ``"bottom_up"`` on a
    # reversed one), descending otherwise.
    forward = (direction == "top_down") != bool(reversed_levels)
    direction = "top_down" if forward else "bottom_up"
    v_cursor = 0 if direction == "top_down" else out_nlev
    for k_start, k_stop in _iter_adaptive_vertical_ranges(
        acc,
        nlev=nlev,
        direction=direction,
        explicit_chunk_levels=explicit_chunk_levels,
        storage_chunk_levels=storage_chunk_levels,
    ):
        piece = acc.update(fetch_chunk(k_start, k_stop), k_start=k_start, k_stop=k_stop)
        p_len = int(piece.shape[v_axis])
        if direction == "top_down":
            v_slice = slice(v_cursor, v_cursor + p_len)
            v_cursor += p_len
        else:
            v_slice = slice(v_cursor - p_len, v_cursor)
            v_cursor -= p_len
        out_sl = tuple(v_slice if i == v_axis else slice(None) for i in range(out_view.ndim))
        np.copyto(out_view[out_sl], piece)


def _run_column_cumsum_da_values(
    da: xr.DataArray,
    *,
    vertical_dim: str,
    coord_mode: str,
    ak: np.ndarray | None,
    bk: np.ndarray | None,
    ps,
    p_1d: bool,
    p_obj,
    p_vdim: str | None,
    pt_da,
    pb_da,
    direction: str,
    level_location: str,
    divide_by_g: bool,
    skipna: bool,
    chunks: Any,
    auto_stream: bool | None = None,
    keep_attrs: bool,
    history_entry: str,
    constants=None,
) -> tuple[tuple[str, ...], np.ndarray, dict[str, Any]]:
    if shape_has_unknown(da.shape):
        raise FullposDimensionError(
            f"column_cumsum: cannot run cumulative integral on Dask input with unknown (nan) "
            f"chunk sizes {tuple(da.shape)!r}; call .compute_chunk_sizes() on the input first"
        )
    out_dtype = _resolve_work_dtype(da)
    nlev = da.sizes[vertical_dim]
    out_nlev = nlev + 1 if level_location == "half" else nlev
    out_vdim = vertical_dim if level_location == "full" else f"{vertical_dim}_half"
    out_dims = tuple(out_vdim if str(d) == vertical_dim else str(d) for d in da.dims)
    out_shape = tuple(out_nlev if str(d) == out_vdim else da.sizes[d] for d in out_dims)

    should_stream, v_chunk_explicit, lead_chunks, storage_chunk_levels = (
        _resolve_vertical_streaming_plan(
            da,
            vdim=vertical_dim,
            chunks=chunks,
            auto_stream=auto_stream,
            n_3d_fields=1,
            include_output_3d=True,
        )
    )
    can_stream = should_stream and (coord_mode == "hybrid" or p_1d)
    if should_stream and not can_stream and lead_chunks is None:
        lead_chunks = _auto_lead_chunks_for_budget(
            da, vdim=vertical_dim, n_3d_fields=1, include_output_3d=True, raw_chunks=chunks
        )
    selections = list(leading_chunk_selections(da, vertical_dim=vertical_dim, chunks=lead_chunks))
    single_chunk = len(selections) == 1
    out_values = np.empty(out_shape, dtype=out_dtype) if (can_stream or not single_chunk) else None

    fn = load_native_fn("column_cumsum")
    for selection in selections:
        block = da.isel(selection) if selection else da
        if can_stream:
            assert out_values is not None
            block_v_axis = block.dims.index(vertical_dim)
            ps_sel = slice_aligned(ps, selection)
            pt_sel = slice_aligned(pt_da, selection)
            pb_sel = slice_aligned(pb_da, selection)
            acc_coord_kw: dict[str, Any]
            if coord_mode == "hybrid":
                acc_coord_kw = {"hybrid_coefficients": (ak, bk)}
            elif coord_mode == "p_half":
                acc_coord_kw = {"half_pressures": np.asarray(p_obj, dtype=np.float64)}
            else:
                acc_coord_kw = {"pressure": np.asarray(p_obj, dtype=np.float64)}
            acc = StreamingColumnCumsumAccumulator(
                block.shape,
                axis=block_v_axis,
                **acc_coord_kw,
                surface_pressure=ps_sel,
                p_top=pt_sel,
                p_bottom=pb_sel,
                direction=direction,
                level_location=level_location,
                divide_by_g=bool(divide_by_g),
                skipna=bool(skipna),
                dtype=out_dtype,
                constants=constants,
            )
            out_view = (
                out_values
                if single_chunk
                else out_values[tuple(slice(None) if d == out_vdim else selection.get(d, slice(None)) for d in out_dims)]
            )
            def _fetch_da_chunk(ks: int, ke: int, blk: xr.DataArray = block) -> xr.DataArray:
                return blk.isel({vertical_dim: slice(ks, ke)})

            _stream_cumsum_chunks(
                acc,
                nlev=int(block.sizes[vertical_dim]),
                out_nlev=out_nlev,
                v_axis=block_v_axis,
                direction=direction,
                out_view=out_view,
                fetch_chunk=_fetch_da_chunk,
                explicit_chunk_levels=v_chunk_explicit,
                storage_chunk_levels=storage_chunk_levels,
                reversed_levels=_levels_reversed(
                    pressure=None if coord_mode in ("hybrid", "p_half") else p_obj,
                    half_pressures=p_obj if coord_mode == "p_half" else None,
                    hybrid_coefficients=(ak, bk) if coord_mode == "hybrid" else None,
                    surface_pressure=ps_sel,
                ),
            )
            continue
        vals_3d, outer_shape, inner_shape = view_da_strided_3d(block, vertical_dim, out_dtype)
        coord_kw = _build_coord_kwargs_for_selection(
            coord_mode, ak, bk, ps, p_1d, p_obj, p_vdim, selection
        )
        pt_arg = _flatten_surface(slice_aligned(pt_da, selection))
        pb_arg = _flatten_surface(slice_aligned(pb_da, selection))
        native = fn(
            vals_3d,
            **coord_kw,
            p_top=pt_arg,
            p_bottom=pb_arg,
            direction=direction,
            level_location=level_location,
            divide_by_g=bool(divide_by_g),
            skipna=bool(skipna),
            constants=constants,
        )
        unflat = np.asarray(native).reshape(outer_shape + (out_nlev,) + inner_shape)
        if single_chunk:
            out_values = unflat
        else:
            assert out_values is not None
            idx = tuple(
                slice(None) if d == out_vdim else selection.get(d, slice(None))
                for d in out_dims
            )
            out_values[idx] = unflat

    assert out_values is not None
    attrs: dict[str, Any] = dict(_clean_surface_attrs(da.attrs, keep_attrs=keep_attrs))
    attrs["vertical_backend"] = "FULLPOS"
    attrs["vertical_cumsum_direction"] = direction
    attrs["vertical_level_location"] = level_location
    if keep_attrs:
        attrs = append_history(attrs, history_entry)
    return out_dims, out_values, attrs


@overload
def column_cumsum(
    values: xr.Dataset,
    pressure: ArrayLike | None = ...,
    *,
    half_pressures: ArrayLike | None = ...,
    hybrid_coefficients: object = ...,
    surface_pressure: ArrayLike | None = ...,
    p_top: ScalarOrArray | None = ...,
    p_bottom: ScalarOrArray | None = ...,
    direction: str = ...,
    level_location: str = ...,
    divide_by_g: bool = ...,
    skipna: bool = ...,
    axis: int = ...,
    vertical_dim: str | None = ...,
    variables: Sequence[str] | str | None = ...,
    chunks: dict[str, int] | int | None = ...,
    auto_stream: bool | None = ...,
    keep_attrs: bool = ...,
    constants: ThermodynamicConstantsLike = ...,
    num_threads: int | None = ...,
) -> xr.Dataset: ...


@overload
def column_cumsum(
    values: xr.DataArray,
    pressure: ArrayLike | None = ...,
    *,
    half_pressures: ArrayLike | None = ...,
    hybrid_coefficients: object = ...,
    surface_pressure: ArrayLike | None = ...,
    p_top: ScalarOrArray | None = ...,
    p_bottom: ScalarOrArray | None = ...,
    direction: str = ...,
    level_location: str = ...,
    divide_by_g: bool = ...,
    skipna: bool = ...,
    axis: int = ...,
    vertical_dim: str | None = ...,
    variables: Sequence[str] | str | None = ...,
    chunks: dict[str, int] | int | None = ...,
    auto_stream: bool | None = ...,
    keep_attrs: bool = ...,
    constants: ThermodynamicConstantsLike = ...,
    num_threads: int | None = ...,
) -> xr.DataArray: ...


@overload
def column_cumsum(
    values: np.ndarray[Any, Any],
    pressure: ArrayLike | None = ...,
    *,
    half_pressures: ArrayLike | None = ...,
    hybrid_coefficients: object = ...,
    surface_pressure: ArrayLike | None = ...,
    p_top: ScalarOrArray | None = ...,
    p_bottom: ScalarOrArray | None = ...,
    direction: str = ...,
    level_location: str = ...,
    divide_by_g: bool = ...,
    skipna: bool = ...,
    axis: int = ...,
    vertical_dim: str | None = ...,
    variables: Sequence[str] | str | None = ...,
    chunks: dict[str, int] | int | None = ...,
    auto_stream: bool | None = ...,
    keep_attrs: bool = ...,
    constants: ThermodynamicConstantsLike = ...,
    num_threads: int | None = ...,
) -> NumpyArray: ...


def column_cumsum(
    values: FieldLike,
    pressure: ArrayLike | None = None,
    *,
    half_pressures: ArrayLike | None = None,
    hybrid_coefficients: object = None,
    surface_pressure: ArrayLike | None = None,
    p_top: ScalarOrArray | None = None,
    p_bottom: ScalarOrArray | None = None,
    direction: str = "top_down",
    level_location: str = "full",
    divide_by_g: bool = True,
    skipna: bool = False,
    axis: int = -1,
    vertical_dim: str | None = None,
    variables: Sequence[str] | str | None = None,
    chunks: dict[str, int] | int | None = None,
    auto_stream: bool | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
    num_threads: int | None = None,
) -> FieldLike:
    """Compute cumulative pressure-weighted vertical integral along the column.

    Supports ``direction="top_down"`` (``0 -> k``) and ``direction="bottom_up"``
    (``nlev - 1 -> k``), returning either inclusive full-layer cumulative integrals
    (``level_location="full"``, length ``nlev``) or half-level boundary integrals
    starting at ``0.0`` (``level_location="half"``, length ``nlev + 1``).
    """
    with scoped_threads(num_threads):
        return _column_cumsum_impl(
            values,
            pressure=pressure,
            half_pressures=half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            p_top=p_top,
            p_bottom=p_bottom,
            direction=direction,
            level_location=level_location,
            divide_by_g=divide_by_g,
            skipna=skipna,
            axis=axis,
            vertical_dim=vertical_dim,
            variables=variables,
            chunks=chunks,
            auto_stream=auto_stream,
            keep_attrs=keep_attrs,
            constants=constants,
        )


def _column_cumsum_impl(
    values,
    pressure=None,
    *,
    half_pressures=None,
    hybrid_coefficients=None,
    surface_pressure=None,
    p_top=None,
    p_bottom=None,
    direction: str = "top_down",
    level_location: str = "full",
    divide_by_g: bool = True,
    skipna: bool = False,
    axis: int = -1,
    vertical_dim: str | None = None,
    variables=None,
    chunks: dict[str, int] | int | None = None,
    auto_stream: bool | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
):
    eff_dir = _normalize_direction(direction)
    eff_loc = _normalize_level_location(level_location)
    tc = coerce_constants(constants)

    if is_xarray(values):
        xr_mod = import_xarray()
        is_ds, reference, selected, vdim = resolve_vertical_dataset_selection(
            values,
            vertical_dim=vertical_dim,
            variables=variables,
            exclude_aux=False,
            match_any_vertical_candidate=True,
        )

        coord_mode, ak, bk, ps, p_1d, p_obj, p_vdim = _resolve_da_coord_mode(
            reference,
            vertical_dim=vdim,
            pressure=pressure,
            half_pressures=half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            ds_context=values if is_ds else None,
            xr_mod=xr_mod,
        )
        pt_da = _normalize_da_surface_field(p_top, reference, vdim, "p_top", xr_mod)
        pb_da = _normalize_da_surface_field(p_bottom, reference, vdim, "p_bottom", xr_mod)
        hist = format_history_with_constants(
            f"fullpos column_cumsum direction={eff_dir} level_location={eff_loc} "
            f"divide_by_g={bool(divide_by_g)} skipna={bool(skipna)}",
            tc,
        )

        if not is_ds:
            out_nlev = reference.sizes[vdim] + (1 if eff_loc == "half" else 0)
            out_vdim = vdim if eff_loc == "full" else f"{vdim}_half"
            out_dims, out_coords = _build_cumsum_da_coords(
                reference, vdim, out_vdim, out_nlev, p_1d, p_obj, coord_mode
            )
            _, out_arr, var_attrs = _run_column_cumsum_da_values(
                reference,
                vertical_dim=vdim,
                coord_mode=coord_mode,
                ak=ak,
                bk=bk,
                ps=ps,
                p_1d=p_1d,
                p_obj=p_obj,
                p_vdim=p_vdim,
                pt_da=pt_da,
                pb_da=pb_da,
                direction=eff_dir,
                level_location=eff_loc,
                divide_by_g=divide_by_g,
                skipna=skipna,
                chunks=chunks,
                auto_stream=auto_stream,
                keep_attrs=keep_attrs,
                history_entry=hist,
                constants=tc,
            )
            return xr_mod.DataArray(
                out_arr,
                dims=out_dims,
                coords=out_coords,
                attrs=var_attrs,
                name=reference.name,
            )

        out_nlev = reference.sizes[vdim] + (1 if eff_loc == "half" else 0)
        out_vdim = vdim if eff_loc == "full" else f"{vdim}_half"
        all_out_dims = list(
            dict.fromkeys(
                out_vdim if str(d) == vdim else str(d)
                for name in selected
                for d in values[name].dims
            )
        )
        shared_coords = _build_shared_ds_coords(values, vdim, tuple(all_out_dims), xr_mod)
        if eff_loc == "full" and vdim in values.coords and values.coords[vdim].ndim == 1:
            c = values.coords[vdim]
            shared_coords[vdim] = xr_mod.IndexVariable(c.dims, c.values, dict(c.attrs))
        elif eff_loc == "half" and coord_mode == "p_half" and p_1d and p_obj is not None:
            arr = np.asarray(p_obj)
            if arr.size == out_nlev:
                shared_coords[out_vdim] = xr_mod.IndexVariable((out_vdim,), arr, {"units": "Pa"})
        data_vars: dict[str, Any] = {}
        for name in selected:
            da = values[name]
            da_ps, da_p_obj, da_pt, da_pb = _align_ds_var_aux(
                da, reference, vdim, coord_mode, ps, p_1d, p_obj, pt_da, pb_da, xr_mod
            )
            out_dims, out_arr, var_attrs = _run_column_cumsum_da_values(
                da,
                vertical_dim=vdim,
                coord_mode=coord_mode,
                ak=ak,
                bk=bk,
                ps=da_ps,
                p_1d=p_1d,
                p_obj=da_p_obj,
                p_vdim=p_vdim,
                pt_da=da_pt,
                pb_da=da_pb,
                direction=eff_dir,
                level_location=eff_loc,
                divide_by_g=divide_by_g,
                skipna=skipna,
                chunks=chunks,
                auto_stream=auto_stream,
                keep_attrs=keep_attrs,
                history_entry=hist,
                constants=tc,
            )
            data_vars[name] = xr_mod.Variable(out_dims, out_arr, var_attrs)
        return _finalize_vertical_dataset(
            xr_mod,
            data_vars,
            shared_coords,
            values.attrs,
            keep_attrs=keep_attrs,
            history_entry=hist,
        )

    arr = np.asarray(values)
    norm_axis = _validate_nd_axis(arr, axis)
    work_dtype = _resolve_work_dtype(arr)
    should_stream, v_chunk_explicit = _resolve_eager_streaming_plan(
        arr.shape,
        axis=norm_axis,
        itemsize=work_dtype.itemsize,
        chunks=chunks,
        auto_stream=auto_stream,
        n_3d_fields=1,
        include_output_3d=True,
    )
    if should_stream:
        return _stream_column_cumsum(
            arr,
            norm_axis=norm_axis,
            work_dtype=work_dtype,
            pressure=pressure,
            half_pressures=half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            p_top=p_top,
            p_bottom=p_bottom,
            direction=eff_dir,
            level_location=eff_loc,
            divide_by_g=divide_by_g,
            skipna=skipna,
            v_chunk_explicit=v_chunk_explicit,
            constants=tc,
        )

    vals_3d, outer_shape, inner_shape, norm_axis = view_nd_strided_3d(arr, axis, work_dtype)
    nlev = vals_3d.shape[1]
    coord_kw, pt_arg, pb_arg = _resolve_coord_kwargs(
        pressure=pressure,
        half_pressures=half_pressures,
        hybrid_coefficients=hybrid_coefficients,
        surface_pressure=surface_pressure,
        p_top=p_top,
        p_bottom=p_bottom,
        outer_shape=outer_shape,
        inner_shape=inner_shape,
        norm_axis=norm_axis,
        nlev=nlev,
    )
    out = load_native_fn("column_cumsum")(
        vals_3d,
        **coord_kw,
        p_top=pt_arg,
        p_bottom=pb_arg,
        direction=eff_dir,
        level_location=eff_loc,
        divide_by_g=bool(divide_by_g),
        skipna=bool(skipna),
        constants=tc,
    )
    out_nlev = nlev + 1 if eff_loc == "half" else nlev
    return np.asarray(out).reshape(outer_shape + (out_nlev,) + inner_shape)


def _iter_nd_non_vertical_slices(
    shape: tuple[int, ...],
    norm_axis: int,
    n_fields_bytes_per_col: int,
) -> list[tuple[slice, ...]]:
    """Return non-vertical axis slices bounding N-D working-set memory under tight ``max_mem``."""
    non_v = [i for i in range(len(shape)) if i != norm_axis and shape[i] > 1]
    if not non_v:
        return [tuple(slice(None) for _ in shape)]
    budget = get_active_resource_budget()
    per_worker = _resolve_per_worker_budget_bytes(budget)
    if per_worker is None:
        return [tuple(slice(None) for _ in shape)]
    policy_obj, _ = resolve_planner_policy_dict(None, budget)
    eff_policy = policy_obj if policy_obj is not None else _DEFAULT_PLANNER_POLICY
    allowed = max(n_fields_bytes_per_col, int(per_worker * float(eff_policy.slab_budget_fraction)))
    target_cols = max(1, allowed // max(1, n_fields_bytes_per_col))
    ncol = max(1, _prod(shape) // max(1, shape[norm_axis]))
    if target_cols >= ncol:
        return [tuple(slice(None) for _ in shape)]
    dim_slices: dict[int, list[slice]] = {}
    remaining_inner = 1
    for ax in reversed(non_v):
        sz = shape[ax]
        if sz * remaining_inner <= target_cols:
            remaining_inner *= sz
        else:
            step = max(1, target_cols // remaining_inner)
            dim_slices[ax] = [slice(s, min(s + step, sz)) for s in range(0, sz, step)]
            remaining_inner *= step
    if not dim_slices:
        return [tuple(slice(None) for _ in shape)]
    out_slices: list[list[slice]] = [[slice(None) for _ in shape]]
    for ax in sorted(dim_slices):
        next_slices: list[list[slice]] = []
        for base in out_slices:
            for slc in dim_slices[ax]:
                copy = list(base)
                copy[ax] = slc
                next_slices.append(copy)
        out_slices = next_slices
    return [tuple(s) for s in out_slices]


def _stream_column_cumsum(
    arr: np.ndarray,
    *,
    norm_axis: int,
    work_dtype: np.dtype,
    pressure,
    half_pressures,
    hybrid_coefficients,
    surface_pressure,
    p_top,
    p_bottom,
    direction: str,
    level_location: str,
    divide_by_g: bool,
    skipna: bool,
    v_chunk_explicit: int | None,
    constants,
) -> np.ndarray:
    """Stream a NumPy ``column_cumsum`` over vertical slabs (or column blocks for N-D p)."""
    outer_shape = arr.shape[:norm_axis]
    nlev = int(arr.shape[norm_axis])
    inner_shape = arr.shape[norm_axis + 1 :]
    out_nlev = nlev + 1 if level_location == "half" else nlev
    out_shape = outer_shape + (out_nlev,) + inner_shape

    surface_pressure = normalize_surface_pressure_to_pa(
        surface_pressure, allow_lnsp=True, update_attrs=True
    )
    p_top = normalize_surface_pressure_to_pa(p_top, allow_lnsp=False, update_attrs=True)
    p_bottom = normalize_surface_pressure_to_pa(p_bottom, allow_lnsp=False, update_attrs=True)

    p_is_nd = False
    p_in: Any = None
    if hybrid_coefficients is None:
        p_in = normalize_pressure_input(half_pressures if half_pressures is not None else pressure)
        p_is_nd = p_in.ndim > 1

    if not p_is_nd:
        acc = StreamingColumnCumsumAccumulator(
            arr.shape,
            axis=norm_axis,
            pressure=p_in if (hybrid_coefficients is None and half_pressures is None) else pressure,
            half_pressures=p_in if (hybrid_coefficients is None and half_pressures is not None) else half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            p_top=p_top,
            p_bottom=p_bottom,
            direction=direction,
            level_location=level_location,
            divide_by_g=divide_by_g,
            skipna=skipna,
            dtype=work_dtype,
            constants=constants,
        )
        out_arr = np.empty(out_shape, dtype=work_dtype)
        _stream_cumsum_chunks(
            acc,
            nlev=nlev,
            out_nlev=out_nlev,
            v_axis=norm_axis,
            direction=direction,
            out_view=out_arr,
            fetch_chunk=lambda ks, ke: arr[(slice(None),) * norm_axis + (slice(ks, ke),)],
            explicit_chunk_levels=v_chunk_explicit,
            reversed_levels=_levels_reversed(
                pressure=p_in if half_pressures is None else None,
                half_pressures=p_in if half_pressures is not None else None,
                hybrid_coefficients=hybrid_coefficients,
                surface_pressure=surface_pressure,
            ),
        )
        return out_arr

    # N-D pressure/half_pressures: validate once, then chunk along non-vertical dims.
    is_half = half_pressures is not None
    expected_p = nlev + 1 if is_half else nlev
    other_shape = outer_shape + inner_shape
    p_name = "half_pressures" if is_half else "pressure"
    p_arr = p_in if is_dataarray(p_in) else np.asarray(p_in)
    if p_arr.ndim != arr.ndim:
        raise ValueError(f"{p_name} must be 1D or have the same ndim ({arr.ndim}) as values, got {p_arr.ndim}D")
    p_other = tuple(s for i, s in enumerate(p_arr.shape) if i != norm_axis)
    if p_other != other_shape:
        raise ValueError(f"{p_name} non-vertical shape {p_other} must match values non-vertical shape {other_shape}")
    if p_arr.shape[norm_axis] != expected_p:
        raise ValueError(f"{p_name} axis {norm_axis} size {p_arr.shape[norm_axis]} must equal {expected_p}")

    def _slice_surf(val: Any, sl_nd: tuple[slice, ...], label: str) -> Any:
        if val is None or np.ndim(val) == 0:
            return val
        s_arr = np.asarray(val.values if is_dataarray(val) else val)
        if s_arr.shape != other_shape:
            raise ValueError(f"{label} shape {s_arr.shape} must match non-vertical shape {other_shape}")
        sl_other = sl_nd[:norm_axis] + sl_nd[norm_axis + 1 :]
        return s_arr[sl_other]

    bytes_per_col = max(1, nlev * work_dtype.itemsize * 3)
    slices = _iter_nd_non_vertical_slices(arr.shape, norm_axis, bytes_per_col)
    single_slice = len(slices) == 1
    out_nd: np.ndarray | None = None if single_slice else np.empty(out_shape, dtype=work_dtype)
    fn = load_native_fn("column_cumsum")
    for sl_nd in slices:
        sub = arr if single_slice else arr[sl_nd]
        sub_3d, s_outer, s_inner, _ = view_nd_strided_3d(sub, norm_axis, work_dtype)
        p_sub = np.asarray(p_arr if single_slice else p_arr[sl_nd])
        coord_kw, pt_arg, pb_arg = _resolve_coord_kwargs(
            pressure=None if is_half else p_sub,
            half_pressures=p_sub if is_half else None,
            hybrid_coefficients=None,
            surface_pressure=surface_pressure if single_slice else _slice_surf(surface_pressure, sl_nd, "surface_pressure"),
            p_top=p_top if single_slice else _slice_surf(p_top, sl_nd, "p_top"),
            p_bottom=p_bottom if single_slice else _slice_surf(p_bottom, sl_nd, "p_bottom"),
            outer_shape=s_outer,
            inner_shape=s_inner,
            norm_axis=norm_axis,
            nlev=nlev,
        )
        if isinstance(pt_arg, np.ndarray) and pt_arg.size == 1:
            pt_arg = float(pt_arg.item())
        if isinstance(pb_arg, np.ndarray) and pb_arg.size == 1:
            pb_arg = float(pb_arg.item())
        native = fn(
            sub_3d,
            **coord_kw,
            p_top=pt_arg,
            p_bottom=pb_arg,
            direction=direction,
            level_location=level_location,
            divide_by_g=bool(divide_by_g),
            skipna=bool(skipna),
            constants=constants,
        )
        reshaped = np.asarray(native).reshape(s_outer + (out_nlev,) + s_inner)
        if out_nd is None:
            return reshaped
        out_nd[sl_nd] = reshaped
    assert out_nd is not None
    return out_nd


class StreamingColumnCumsumAccumulator:
    """Zero-3D cross-chunk cumulative vertical integration accumulator.

    Carries a compact 2D running-sum buffer across contiguous vertical chunks
    ``[k_start, k_stop)`` in ``"top_down"`` or ``"bottom_up"`` order.
    """

    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        axis: int = -1,
        pressure=None,
        half_pressures=None,
        hybrid_coefficients=None,
        surface_pressure=None,
        p_top=None,
        p_bottom=None,
        direction: str = "top_down",
        level_location: str = "full",
        divide_by_g: bool = True,
        skipna: bool = False,
        dtype: Any = np.float64,
        constants: ThermodynamicConstantsLike = None,
    ) -> None:
        shape_t = tuple(int(s) for s in shape)
        ndim = len(shape_t)
        if ndim == 0:
            raise ValueError("shape must have at least 1 dimension")
        norm_axis = axis + ndim if axis < 0 else axis
        if norm_axis < 0 or norm_axis >= ndim:
            raise ValueError(f"axis {axis} out of bounds for {ndim}D shape {shape_t}")

        self._shape = shape_t
        self._axis = norm_axis
        self._outer_shape = shape_t[:norm_axis]
        self._nlev = shape_t[norm_axis]
        self._inner_shape = shape_t[norm_axis + 1 :]
        self._n_outer = _prod(self._outer_shape)
        self._n_inner = _prod(self._inner_shape)
        self._was_1d = ndim == 1
        self._direction = _normalize_direction(direction)
        self._level_location = _normalize_level_location(level_location)
        self._divide_by_g = bool(divide_by_g)
        self._skipna = bool(skipna)
        self._dtype = np.dtype(dtype)
        if self._dtype not in (np.dtype(np.float32), np.dtype(np.float64)):
            raise ValueError(f"dtype must be float32 or float64, got {self._dtype}")
        self._constants = coerce_constants(constants)

        other_shape = self._outer_shape + self._inner_shape
        ncol = self._n_outer * self._n_inner

        def _unwrap_pressure_bound(v: Any, *, allow_lnsp: bool, label: str) -> Any:
            if v is None:
                return None
            v = normalize_surface_pressure_to_pa(
                v, allow_lnsp=allow_lnsp, update_attrs=True, name=label
            )
            if is_dataarray(v):
                return np.asarray(v.values)
            return v

        def _unwrap_coord(v: Any, *, label: str) -> Any:
            if v is None:
                return None
            if is_dataarray(v):
                return pressure_to_pa_obj(
                    v, dim_name=str(v.dims[0]) if v.ndim == 1 else None
                )
            return normalize_pressure_input(v, dim_name=label)

        sp_val = _unwrap_pressure_bound(surface_pressure, allow_lnsp=True, label="surface_pressure")
        pt_val = _unwrap_pressure_bound(p_top, allow_lnsp=False, label="p_top")
        pb_val = _unwrap_pressure_bound(p_bottom, allow_lnsp=False, label="p_bottom")
        p_val = _unwrap_coord(pressure, label="pressure")
        ph_val = _unwrap_coord(half_pressures, label="half_pressures")

        mode_count = sum(x is not None for x in (p_val, ph_val, hybrid_coefficients))
        if mode_count != 1:
            raise ValueError(
                "specify exactly one of pressure, half_pressures, or hybrid_coefficients"
            )
        pt_arg = _prepare_surface_field(pt_val, other_shape, ncol, "p_top")
        pb_arg = _prepare_surface_field(pb_val, other_shape, ncol, "p_bottom")
        ps_arg = _prepare_surface_field(sp_val, other_shape, ncol, "surface_pressure")

        coord_kw: dict[str, Any]
        if hybrid_coefficients is not None:
            if ps_arg is None:
                raise ValueError(
                    "surface_pressure is required when hybrid_coefficients is provided"
                )
            ak, bk = _parse_hybrid_coeffs(hybrid_coefficients)
            coord_kw = {"ak": ak, "bk": bk, "ps": ps_arg}
        elif ph_val is not None:
            p_raw = np.asarray(ph_val, dtype=np.float64)
            if p_raw.ndim != 1:
                raise ValueError(
                    f"half_pressures must be 1D for StreamingColumnCumsumAccumulator, got {p_raw.ndim}D shape {p_raw.shape}"
                )
            if p_raw.size != self._nlev + 1:
                raise ValueError(
                    f"half_pressures length {p_raw.size} must equal nlev + 1 ({self._nlev + 1})"
                )
            p_arr = np.ascontiguousarray(p_raw, dtype=np.float64)
            coord_kw = {"p_half": p_arr, "ps": ps_arg}
        else:
            p_raw = np.asarray(p_val, dtype=np.float64)
            if p_raw.ndim != 1:
                raise ValueError(
                    f"pressure must be 1D for StreamingColumnCumsumAccumulator, got {p_raw.ndim}D shape {p_raw.shape}"
                )
            if p_raw.size != self._nlev:
                raise ValueError(
                    f"pressure length {p_raw.size} must equal nlev ({self._nlev})"
                )
            p_arr = np.ascontiguousarray(p_raw, dtype=np.float64)
            coord_kw = {"p_full": p_arr, "ps": ps_arg}

        rs_cls = load_native_fn("StreamingColumnCumsumAccumulator")
        self._native = rs_cls(
            self._n_outer,
            self._nlev,
            self._n_inner,
            **coord_kw,
            p_top=pt_arg,
            p_bottom=pb_arg,
            direction=self._direction,
            level_location=self._level_location,
            divide_by_g=self._divide_by_g,
            skipna=self._skipna,
            dtype=self._dtype.name,
            is_3d=True,
            constants=self._constants,
        )

    def estimate_memory_bytes(self, chunk_levels: int = 1) -> dict[str, int]:
        """Return pre-flight memory footprint breakdown [bytes] for ``chunk_levels``."""
        return dict(self._native.estimate_memory_bytes(int(chunk_levels)))

    def update(
        self,
        chunk,
        *,
        k_start: int | None = None,
        k_stop: int | None = None,
    ) -> np.ndarray:
        """Ingest contiguous vertical chunk ``[k_start, k_stop)`` and emit cumulative slice."""
        raw = chunk.values if is_dataarray(chunk) else np.asarray(chunk)
        arr = (
            raw
            if (raw.dtype == self._dtype and raw.flags.c_contiguous)
            else np.ascontiguousarray(raw, dtype=self._dtype)
        )
        if arr.ndim != len(self._shape):
            raise ValueError(
                f"chunk ndim {arr.ndim} does not match expected {len(self._shape)}"
            )
        chunk_levels = int(arr.shape[self._axis])
        if arr.shape[: self._axis] != self._outer_shape or arr.shape[self._axis + 1 :] != self._inner_shape:
            raise ValueError(
                f"chunk shape {arr.shape} non-vertical dims do not match {self._shape}"
            )
        view_3d = arr.reshape((self._n_outer, chunk_levels, self._n_inner))
        out = self._native.update(view_3d, k_start=k_start, k_stop=k_stop)
        out_arr = np.asarray(out)
        out_nlev = int(out_arr.shape[1])
        return out_arr.reshape(self._outer_shape + (out_nlev,) + self._inner_shape)

    def finalize(self, consume: bool = False) -> np.ndarray:
        """Return final 2D column total matching ``column_integral``."""
        out = np.asarray(self._native.finalize(consume=bool(consume)))
        if self._was_1d:
            return out.reshape(())
        return out.reshape(self._outer_shape + self._inner_shape)

    def reset(self) -> None:
        """Reset internal 2D accumulator state in place without freeing buffers."""
        self._native.reset()

    @property
    def steps_done(self) -> int:
        return int(self._native.steps_done)

    @property
    def nlev(self) -> int:
        return int(self._native.nlev)


__all__ = [
    "StreamingColumnCumsumAccumulator",
    "column_cumsum",
]
