"""Cumulative pressure-weighted vertical integration (``column_cumsum``) and
zero-3D cross-chunk ``StreamingColumnCumsumAccumulator``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from .._resource_budget import (
    _DEFAULT_PLANNER_POLICY,
    _resolve_per_worker_budget_bytes,
    get_active_resource_budget,
    resolve_planner_policy_dict,
    scoped_threads,
)
from .._xarray_compat import import_xarray, is_dataarray, is_dataset, is_xarray
from ..metadata import append_history
from .column_integral import (
    _VERTICAL_DIM_CANDIDATES,
    _align_xr_pressure,
    _auto_lead_chunks_for_budget,
    _build_coord_kwargs_for_selection,
    _build_shared_ds_coords,
    _clean_surface_attrs,
    _coefficients_from_grib_pv,
    _detect_vertical_dim,
    _flatten_surface,
    _iter_adaptive_vertical_ranges,
    _leading_chunk_selections,
    _native_col_fn,
    _normalize_xr_surface_field,
    _parse_hybrid_coeffs,
    _prepare_numpy_surface_field,
    _prod,
    _resolve_numpy_coord_kwargs,
    _resolve_numpy_streaming_plan,
    _resolve_vertical_streaming_plan,
    _resolve_xr_coord_mode,
    _select_hybrid_subset,
    _slice_aligned,
    _view_da_strided_3d,
    _view_nd_strided_3d,
)
from .constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
    format_history_with_constants,
)

if TYPE_CHECKING:
    import xarray as xr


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
    out_dtype = np.dtype(np.float32) if da.dtype == np.float32 else np.dtype(np.float64)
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
            da, vdim=vertical_dim, n_3d_fields=1, include_output_3d=True
        )
    selections = list(_leading_chunk_selections(da, vertical_dim=vertical_dim, chunks=lead_chunks))
    single_chunk = len(selections) == 1
    out_values = np.empty(out_shape, dtype=out_dtype) if (can_stream or not single_chunk) else None

    fn = _native_col_fn("column_cumsum")
    for selection in selections:
        block = da.isel(selection) if selection else da
        if can_stream:
            assert out_values is not None
            block_v_axis = block.dims.index(vertical_dim)
            ps_sel = _slice_aligned(ps, selection)
            pt_sel = _slice_aligned(pt_da, selection)
            pb_sel = _slice_aligned(pb_da, selection)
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
            v_cursor = 0 if direction == "top_down" else out_nlev
            for k_start, k_stop in _iter_adaptive_vertical_ranges(
                acc,
                nlev=int(block.sizes[vertical_dim]),
                direction=direction,
                explicit_chunk_levels=v_chunk_explicit,
                storage_chunk_levels=storage_chunk_levels,
            ):
                sub_block = block.isel({vertical_dim: slice(k_start, k_stop)})
                piece = acc.update(sub_block, k_start=k_start, k_stop=k_stop)
                p_len = int(piece.shape[block_v_axis])
                if direction == "top_down":
                    v_slice = slice(v_cursor, v_cursor + p_len)
                    v_cursor += p_len
                else:
                    v_slice = slice(v_cursor - p_len, v_cursor)
                    v_cursor -= p_len
                out_sl = tuple(
                    v_slice if i == block_v_axis else slice(None)
                    for i in range(out_view.ndim)
                )
                np.copyto(out_view[out_sl], piece)
            continue
        vals_3d, outer_shape, inner_shape = _view_da_strided_3d(block, vertical_dim, out_dtype)
        coord_kw = _build_coord_kwargs_for_selection(
            coord_mode, ak, bk, ps, p_1d, p_obj, p_vdim, selection
        )
        pt_arg = _flatten_surface(_slice_aligned(pt_da, selection))
        pb_arg = _flatten_surface(_slice_aligned(pb_da, selection))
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


def column_cumsum(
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
    num_threads: int | None = None,
):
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
        is_ds = is_dataset(values)
        if is_ds:
            if variables is None:
                if vertical_dim is not None:
                    selected = tuple(
                        str(n) for n, da in values.data_vars.items() if vertical_dim in da.dims
                    )
                else:
                    selected = tuple(
                        str(n)
                        for n, da in values.data_vars.items()
                        if any(c in da.dims for c in _VERTICAL_DIM_CANDIDATES)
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
            assert is_dataarray(values)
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

        coord_mode, ak, bk, ps, p_1d, p_obj, p_vdim = _resolve_xr_coord_mode(
            reference,
            vertical_dim=vdim,
            pressure=pressure,
            half_pressures=half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            ds_context=values if is_ds else None,
            xr_mod=xr_mod,
        )
        pt_da = _normalize_xr_surface_field(p_top, reference, vdim, "p_top", xr_mod)
        pb_da = _normalize_xr_surface_field(p_bottom, reference, vdim, "p_bottom", xr_mod)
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
        data_vars: dict[str, Any] = {}
        for name in selected:
            da = values[name]
            da_ps = (
                _normalize_xr_surface_field(
                    ps, da, vdim, "surface_pressure", xr_mod, allow_lnsp=False
                )
                if (ps is not None and da.dims != reference.dims)
                else ps
            )
            da_p_obj = p_obj
            if not p_1d and da.dims != reference.dims:
                exp_n = da.sizes[vdim] + (1 if coord_mode == "p_half" else 0)
                _, da_p_obj, _ = _align_xr_pressure(
                    p_obj, da, vdim, exp_n, "pressure", xr_mod
                )
            da_pt = (
                _normalize_xr_surface_field(pt_da, da, vdim, "p_top", xr_mod)
                if (pt_da is not None and da.dims != reference.dims)
                else pt_da
            )
            da_pb = (
                _normalize_xr_surface_field(pb_da, da, vdim, "p_bottom", xr_mod)
                if (pb_da is not None and da.dims != reference.dims)
                else pb_da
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
        ds_attrs = _clean_surface_attrs(values.attrs, keep_attrs=keep_attrs)
        ds_attrs["vertical_backend"] = "FULLPOS"
        if keep_attrs:
            ds_attrs = append_history(ds_attrs, hist)
        return xr_mod.Dataset(data_vars, coords=shared_coords, attrs=ds_attrs)

    arr = np.asarray(values)
    if arr.ndim == 0:
        raise ValueError("input array must be at least 1D")
    norm_axis = axis + arr.ndim if axis < 0 else axis
    if norm_axis < 0 or norm_axis >= arr.ndim:
        raise ValueError(f"axis {axis} is out of bounds for array of dimension {arr.ndim}")
    work_dtype = np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)
    should_stream, v_chunk_explicit = _resolve_numpy_streaming_plan(
        arr.shape,
        axis=norm_axis,
        itemsize=work_dtype.itemsize,
        chunks=chunks,
        auto_stream=auto_stream,
        n_3d_fields=1,
        include_output_3d=True,
    )
    if should_stream:
        return _stream_numpy_column_cumsum(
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

    vals_3d, outer_shape, inner_shape, norm_axis = _view_nd_strided_3d(arr, axis, work_dtype)
    nlev = vals_3d.shape[1]
    coord_kw, pt_arg, pb_arg = _resolve_numpy_coord_kwargs(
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
    out = _native_col_fn("column_cumsum")(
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


def _stream_numpy_column_cumsum(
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

    p_is_nd = False
    if hybrid_coefficients is None:
        p_raw = np.asarray(half_pressures if half_pressures is not None else pressure)
        p_is_nd = p_raw.ndim > 1

    if not p_is_nd:
        acc = StreamingColumnCumsumAccumulator(
            arr.shape,
            axis=norm_axis,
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
            dtype=work_dtype,
            constants=constants,
        )
        out_arr = np.empty(out_shape, dtype=work_dtype)
        v_cursor = 0 if direction == "top_down" else out_nlev
        for k_start, k_stop in _iter_adaptive_vertical_ranges(
            acc,
            nlev=nlev,
            direction=direction,
            explicit_chunk_levels=v_chunk_explicit,
        ):
            v_sl = (slice(None),) * norm_axis + (slice(k_start, k_stop),)
            piece = acc.update(arr[v_sl], k_start=k_start, k_stop=k_stop)
            p_len = int(piece.shape[norm_axis])
            if direction == "top_down":
                v_slice = slice(v_cursor, v_cursor + p_len)
                v_cursor += p_len
            else:
                v_slice = slice(v_cursor - p_len, v_cursor)
                v_cursor -= p_len
            out_sl = tuple(v_slice if i == norm_axis else slice(None) for i in range(out_arr.ndim))
            np.copyto(out_arr[out_sl], piece)
        return out_arr

    # N-D pressure/half_pressures: validate once, then chunk along non-vertical dims.
    is_half = half_pressures is not None
    expected_p = nlev + 1 if is_half else nlev
    other_shape = outer_shape + inner_shape
    p_name = "half_pressures" if is_half else "pressure"
    p_arr = np.asarray(half_pressures if is_half else pressure)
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
        s_arr = np.asarray(val)
        if s_arr.shape != other_shape:
            raise ValueError(f"{label} shape {s_arr.shape} must match non-vertical shape {other_shape}")
        sl_other = sl_nd[:norm_axis] + sl_nd[norm_axis + 1 :]
        return s_arr[sl_other]

    bytes_per_col = max(1, nlev * work_dtype.itemsize * 3)
    slices = _iter_nd_non_vertical_slices(arr.shape, norm_axis, bytes_per_col)
    if len(slices) == 1:
        vals_3d, _, _, _ = _view_nd_strided_3d(arr, norm_axis, work_dtype)
        coord_kw, pt_arg, pb_arg = _resolve_numpy_coord_kwargs(
            pressure=pressure,
            half_pressures=half_pressures,
            hybrid_coefficients=None,
            surface_pressure=surface_pressure,
            p_top=p_top,
            p_bottom=p_bottom,
            outer_shape=outer_shape,
            inner_shape=inner_shape,
            norm_axis=norm_axis,
            nlev=nlev,
        )
        out = _native_col_fn("column_cumsum")(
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
        return np.asarray(out).reshape(out_shape)

    out_arr = np.empty(out_shape, dtype=work_dtype)
    fn = _native_col_fn("column_cumsum")
    for sl_nd in slices:
        sub = arr[sl_nd]
        sub_3d, s_outer, s_inner, _ = _view_nd_strided_3d(sub, norm_axis, work_dtype)
        p_sub = p_arr[sl_nd]
        coord_kw, pt_arg, pb_arg = _resolve_numpy_coord_kwargs(
            pressure=None if is_half else p_sub,
            half_pressures=p_sub if is_half else None,
            hybrid_coefficients=None,
            surface_pressure=_slice_surf(surface_pressure, sl_nd, "surface_pressure"),
            p_top=_slice_surf(p_top, sl_nd, "p_top"),
            p_bottom=_slice_surf(p_bottom, sl_nd, "p_bottom"),
            outer_shape=s_outer,
            inner_shape=s_inner,
            norm_axis=norm_axis,
            nlev=nlev,
        )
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
        out_arr[sl_nd] = np.asarray(native).reshape(s_outer + (out_nlev,) + s_inner)
    return out_arr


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

        def _unwrap_xr(v):
            if v is not None and is_dataarray(v):
                return np.asarray(v.values)
            return v

        sp_val = _unwrap_xr(surface_pressure)
        pt_val = _unwrap_xr(p_top)
        pb_val = _unwrap_xr(p_bottom)
        p_val = _unwrap_xr(pressure)
        ph_val = _unwrap_xr(half_pressures)

        mode_count = sum(x is not None for x in (p_val, ph_val, hybrid_coefficients))
        if mode_count != 1:
            raise ValueError(
                "specify exactly one of pressure, half_pressures, or hybrid_coefficients"
            )
        pt_arg = _prepare_numpy_surface_field(pt_val, other_shape, ncol, "p_top")
        pb_arg = _prepare_numpy_surface_field(pb_val, other_shape, ncol, "p_bottom")
        ps_arg = _prepare_numpy_surface_field(sp_val, other_shape, ncol, "surface_pressure")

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

        rs_cls = _native_col_fn("StreamingColumnCumsumAccumulator")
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
