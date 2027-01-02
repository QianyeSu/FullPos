"""Full tilted and stretched Schmidt conformal spherical harmonic transforms
(``RSTRET`` / ``RLOCEN`` / ``RMUCEN``, ARPEGE / OpenIFS variable-resolution geometry).

Provides Pure-Rust accelerated coordinate transforms, conformal Jacobian map factors,
unitary wind basis rotations, spectral fit/synthesis, and scalar/vector spectral
regridding between arbitrary Gaussian grids and tilted/stretched Schmidt poles:

- :func:`schmidt_coordinates` — computational ``(lon', lat')`` <-> geographic
  ``(lon, lat)`` mapping, conformal map factor ``M``, and local compass rotation
  ``(cos_alpha, sin_alpha)``.
- :func:`schmidt_map_factor` — conformal Jacobian map factor ``M`` on computational
  Gaussian grids or arbitrary geographic/computational coordinates.
- :func:`schmidt_rotate_winds` — unitary wind rotation between geographic ``(u, v)``
  and computational ``(u', v')`` components (with optional ``M`` scaling).
- :func:`schmidt_spectral_fit` / :func:`schmidt_spectral_synthesis` — spherical harmonic
  transforms on tilted/stretched Gaussian grids with optional ``M^p`` scaling.
- :func:`schmidt_spectral_regrid` / :func:`schmidt_spectral_regrid_vector` — scalar
  and vector wind spectral regridding across arbitrary ``(grid, rstret, lon_p, lat_p)``
  configurations.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

from ._grid_utils import (
    _IDENTITY_ORIENT,
    RegularGridOrient,
    _chunk_slices,
    _extract_numeric_1d_coord,
    _horizontal_shape,
    _leading_coords,
    _move_horizontal_axes_to_end,
    _move_horizontal_from_end,
    _native_pl,
    _resolve_regular_grid_orient,
)
from ._resource_budget import (
    OperatorCostProfile,
    _validate_chunk_size_arg,
    can_monolithic_auto_slab,
    map_blocks_with_context,
    resolve_slab_chunk_size,
    scoped_threads,
)
from ._spectral_common import (
    _default_fit_ntrunc,
    _ensure_grid as _ensure_spectral_grid,
    _infer_ntrunc_from_nspec2,
    _max_gaussian_ntrunc,
    _normalize_missing_policy,
)
from ._xarray_compat import import_xarray, is_dask_array, is_dataarray
from .grids import GaussianGrid
from .metadata import (
    append_history,
    clear_grid_grib_attrs,
    preserve_source_grid_attrs,
    update_target_grid_attrs,
)
from .native import load_native_fn

if TYPE_CHECKING:
    import xarray as xr

_NATIVE_FN_CACHE: dict[str, Any] = {}

_SCHMIDT_ATTR_KEYS: frozenset[str] = frozenset(
    {
        "fullpos_schmidt_rstret",
        "fullpos_schmidt_lon_p",
        "fullpos_schmidt_lat_p",
        "fullpos_grid",
        "fullpos_ntrunc",
    }
)

_PREFERRED_2D_DIMS: tuple[tuple[str, str], ...] = (
    ("latitude", "longitude"),
    ("lat", "lon"),
    ("y", "x"),
)

_PREFERRED_1D_DIMS: tuple[str, ...] = ("values", "point", "cell", "ncells")

_LAT_ATTRS: dict[str, str] = {
    "units": "degrees_north",
    "standard_name": "latitude",
    "long_name": "latitude",
}
_LON_ATTRS: dict[str, str] = {
    "units": "degrees_east",
    "standard_name": "longitude",
    "long_name": "longitude",
}


def _load_native_fn(name: str):
    cached = _NATIVE_FN_CACHE.get(name)
    if cached is not None:
        return cached
    fn = load_native_fn(name)
    _NATIVE_FN_CACHE[name] = fn
    return fn


def _ensure_grid(grid: str | GaussianGrid) -> GaussianGrid:
    return _ensure_spectral_grid(grid, context="Schmidt transforms")


def _validate_schmidt_params(
    rstret: float, lon_p: float, lat_p: float
) -> tuple[float, float, float]:
    c = float(rstret)
    lp = float(lon_p)
    latp = float(lat_p)
    if not math.isfinite(c) or c < 1.0:
        raise ValueError(f"rstret must be finite and >= 1.0, got {rstret!r}")
    if not math.isfinite(lp):
        raise ValueError(f"lon_p must be finite, got {lon_p!r}")
    if not math.isfinite(latp) or latp < -90.0 or latp > 90.0:
        raise ValueError(f"lat_p must be finite and in [-90, 90], got {lat_p!r}")
    return c, lp, latp


def _is_same_schmidt(
    c1: float,
    lon1: float,
    lat1: float,
    c2: float,
    lon2: float,
    lat2: float,
) -> bool:
    if abs(c1 - c2) > 1.0e-12:
        return False
    if abs(lat1 - 90.0) <= 1.0e-11 and abs(lat2 - 90.0) <= 1.0e-11:
        dlon = ((lon1 - lon2) % 360.0 + 180.0) % 360.0 - 180.0
        return abs(dlon) <= 1.0e-11
    dlon = ((lon1 - lon2) % 360.0 + 180.0) % 360.0 - 180.0
    return abs(lat1 - lat2) <= 1.0e-11 and abs(dlon) <= 1.0e-11


def _is_untilted_zero_lon(lon_p: float, lat_p: float) -> bool:
    dlon = (lon_p % 360.0 + 180.0) % 360.0 - 180.0
    return abs(90.0 - lat_p) <= 1.0e-11 and abs(dlon) <= 1.0e-11


def _resolve_schmidt_from_attrs(
    obj: Any,
    rstret: float | None,
    lon_p: float | None,
    lat_p: float | None,
) -> tuple[float, float, float]:
    attrs = getattr(obj, "attrs", {}) if is_dataarray(obj) else {}
    c = float(attrs.get("fullpos_schmidt_rstret", 1.0) if rstret is None else rstret)
    lp = float(attrs.get("fullpos_schmidt_lon_p", 0.0) if lon_p is None else lon_p)
    latp = float(attrs.get("fullpos_schmidt_lat_p", 90.0) if lat_p is None else lat_p)
    return _validate_schmidt_params(c, lp, latp)


def _check_missing(arr: np.ndarray, missing_policy: str) -> None:
    policy = _normalize_missing_policy(missing_policy)
    if policy == "error" and not np.isfinite(arr).all():
        missing_count = int(arr.size - np.isfinite(arr).sum())
        raise ValueError(
            "spectral transform requires finite input; "
            f"found {missing_count} non-finite value(s) out of {arr.size}. "
            "Pass missing_policy='ignore' only to propagate non-finite values."
        )


def _detect_da_horizontal_axes(da: Any, grid: GaussianGrid) -> tuple[int, ...]:
    dims = tuple(str(d) for d in da.dims)
    shape = da.shape
    if grid.is_reduced:
        for cand in _PREFERRED_1D_DIMS:
            if cand in dims:
                ax = dims.index(cand)
                if shape[ax] == grid.size:
                    return (ax,)
        for ax, sz in enumerate(shape):
            if sz == grid.size:
                return (ax,)
        raise ValueError(
            f"DataArray dims {dims} with shape {shape} has no axis matching {grid.name} size {grid.size}"
        )

    expected = (grid.nlat, grid.work_nlon)
    for yd, xd in _PREFERRED_2D_DIMS:
        if yd in dims and xd in dims:
            ya, xa = dims.index(yd), dims.index(xd)
            if (shape[ya], shape[xa]) == expected:
                return (ya, xa)
    if len(shape) >= 2 and shape[-2:] == expected:
        return (len(shape) - 2, len(shape) - 1)
    raise ValueError(
        f"DataArray dims {dims} with shape {shape} do not match {grid.name} shape {expected}"
    )


def _schmidt_rotate_cost_profile(
    npts: int,
    itemsize: int,
    *,
    has_map_factor: bool,
) -> OperatorCostProfile:
    fixed = max(1, int(npts)) * (24 if has_map_factor else 16)
    per_unit = max(1, int(npts)) * max(1, int(itemsize)) * 2
    return OperatorCostProfile(
        name="schmidt_rotate_winds",
        fixed_table_bytes=int(fixed),
        scratch_bytes_per_unit=int(per_unit),
        output_state_bytes=int(per_unit),
        optimal_min_batch=16,
        optimal_max_batch=64,
        batch_axis_kind="level",
    )


def _schmidt_spectral_cost_profile(
    grid: GaussianGrid,
    trunc: int,
    *,
    name: str,
    n_active_fields: int = 1,
    tgt_grid: GaussianGrid | None = None,
) -> OperatorCostProfile:
    from .spectral import _analytic_spectral_plan_footprint_bytes

    fixed = _analytic_spectral_plan_footprint_bytes(_native_pl(grid), int(trunc))
    max_nlat = int(grid.nlat)
    if tgt_grid is not None:
        fixed += _analytic_spectral_plan_footprint_bytes(
            _native_pl(tgt_grid), int(trunc)
        )
        max_nlat = max(max_nlat, int(tgt_grid.nlat))
    nspec2 = (int(trunc) + 1) * (int(trunc) + 2)
    per_level = max(1, max_nlat) * 16 * max(1, int(n_active_fields)) + nspec2 * 8 * max(
        1, int(n_active_fields)
    )
    out_state = (
        max(1, max_nlat) * max(1, int(trunc) + 1) * 16 * max(1, int(n_active_fields))
    )
    return OperatorCostProfile(
        name=name,
        fixed_table_bytes=max(0, int(fixed)),
        scratch_bytes_per_unit=int(per_level),
        output_state_bytes=int(out_state),
        optimal_min_batch=16,
        optimal_max_batch=64,
        batch_axis_kind="level",
    )


def _resolve_schmidt_chunk_size(
    nfields: int,
    ncol: int,
    itemsize: int,
    *,
    n_active_fields: int,
    chunk_size: int | Literal["auto"] | None,
    operator: OperatorCostProfile,
    storage_chunk_levels: int | None = None,
    already_contiguous: bool = False,
) -> int:
    eff_n = max(1, int(nfields))
    if nfields <= 1:
        _validate_chunk_size_arg(chunk_size, 1)
        return 1
    est_bytes = (
        eff_n * max(1, int(ncol)) * max(1, int(itemsize)) * max(1, int(n_active_fields))
    )
    if storage_chunk_levels is None and can_monolithic_auto_slab(
        nfield=eff_n,
        chunk_size=chunk_size,
        work_mult=3,
        extra_bytes=max(0, int(operator.fixed_table_bytes)),
        inputs_contiguous=already_contiguous,
        est_input_bytes=est_bytes,
    ):
        return eff_n
    return resolve_slab_chunk_size(
        eff_n,
        max(1, int(ncol)),
        max(1, int(itemsize)),
        n_active_fields=max(1, int(n_active_fields)),
        chunk_size=chunk_size,
        operator=operator,
        storage_chunk_levels=storage_chunk_levels,
    )


def _resolve_view_chunk_size(
    moved: Any,
    *others: Any,
    ncol: int,
    work_dtype: np.dtype,
    hndim: int,
    n_active_fields: int,
    chunk_size: int | Literal["auto"] | None,
    operator: OperatorCostProfile,
    is_dask: bool,
    leading_shape: tuple[int, ...],
) -> int:
    nfields = math.prod(leading_shape) if leading_shape else 1
    storage_chunk = (
        int(max(moved.chunks[0])) if (is_dask and moved.ndim == hndim + 1) else None
    )
    arrays = (moved, *others)
    already_contiguous = not is_dask and all(
        a.dtype == work_dtype and a.flags.c_contiguous for a in arrays
    )
    return _resolve_schmidt_chunk_size(
        nfields,
        ncol,
        work_dtype.itemsize,
        n_active_fields=n_active_fields,
        chunk_size=chunk_size,
        operator=operator,
        storage_chunk_levels=storage_chunk,
        already_contiguous=already_contiguous,
    )


def _resolve_regrid_ntrunc(
    src_g: GaussianGrid,
    tgt_g: GaussianGrid,
    ntrunc: int | None,
    *,
    same_cfg: bool,
) -> int:
    if ntrunc is None:
        return min(src_g.n - 1, tgt_g.n - 1) if same_cfg else (src_g.n - 1)
    trunc = int(ntrunc)
    src_max = _max_gaussian_ntrunc(src_g)
    tgt_max = _max_gaussian_ntrunc(tgt_g)
    max_allowed = min(src_max, tgt_max) if same_cfg else src_max
    if trunc < 0 or trunc > max_allowed:
        raise ValueError(f"ntrunc must be between 0 and {max_allowed}, got {ntrunc}")
    return trunc


def _splice_replaced_dims(
    src_dims: list[str],
    orig_axes: tuple[int, ...],
    new_dims: tuple[str, ...],
) -> list[str]:
    src_axes_set = set(orig_axes)
    insert_at = min(orig_axes)
    out_dims: list[str] = []
    inserted = False
    for idx, dname in enumerate(src_dims):
        if idx == insert_at:
            out_dims.extend(new_dims)
            inserted = True
        if idx not in src_axes_set:
            out_dims.append(dname)
    if not inserted:
        out_dims.extend(new_dims)
    return out_dims


def _resolve_horizontal_use_axis(
    da: Any | None,
    grid: GaussianGrid,
    axis: int | tuple[int, ...] | None,
) -> int | tuple[int, ...]:
    if axis is not None:
        return axis
    if da is not None:
        resolved_axes = _detect_da_horizontal_axes(da, grid)
        return resolved_axes[0] if len(resolved_axes) == 1 else resolved_axes
    return -1 if grid.is_reduced else (-2, -1)


def _prepare_grid_view(
    values: Any,
    grid: GaussianGrid,
    *,
    axis: int | tuple[int, ...] | None,
) -> tuple[
    Any,
    tuple[Any, ...],
    tuple[int, ...],
    tuple[int, ...] | None,
    np.dtype,
    tuple[int, ...],
    Any | None,
    bool,
    RegularGridOrient,
]:
    da = values if is_dataarray(values) else None
    raw = da.data if da is not None else values
    expected_shape = _horizontal_shape(grid)
    use_axis = _resolve_horizontal_use_axis(da, grid, axis)
    is_dask = is_dask_array(raw)
    arr = raw if is_dask else np.asarray(raw)
    moved, raw_lead, orig_axes, inv_perm = _move_horizontal_axes_to_end(
        arr, expected_shape, use_axis
    )
    leading_shape = tuple(
        s if (isinstance(s, float) and math.isnan(s)) else int(s) for s in raw_lead
    )
    work_dtype = (
        np.dtype(np.float32) if moved.dtype == np.float32 else np.dtype(np.float64)
    )
    if da is not None and not grid.is_reduced and len(orig_axes) == 2:
        hdims = (str(da.dims[orig_axes[0]]), str(da.dims[orig_axes[1]]))
        orient = _resolve_regular_grid_orient(da, hdims, grid)
    else:
        orient = _IDENTITY_ORIENT
    return (
        moved,
        leading_shape,
        orig_axes,
        inv_perm,
        work_dtype,
        expected_shape,
        da,
        is_dask,
        orient,
    )


def _align_wind_dataarrays(u: Any, v: Any) -> tuple[Any, Any]:
    if is_dataarray(u) and is_dataarray(v):
        if u.dims != v.dims:
            if set(u.dims) != set(v.dims):
                raise ValueError(f"u dims {u.dims!r} do not match v dims {v.dims!r}")
            v = v.transpose(*u.dims)
        for dim in u.dims:
            dim_s = str(dim)
            u_vals = _extract_numeric_1d_coord(u, dim_s)
            v_vals = _extract_numeric_1d_coord(v, dim_s)
            if u_vals is not None and v_vals is not None:
                if u_vals.shape != v_vals.shape or not np.allclose(
                    u_vals, v_vals, rtol=1.0e-6, atol=1.0e-6
                ):
                    raise ValueError(
                        f"u and v have mismatched {dim_s!r} coordinates/orientation"
                    )
    return u, v


def _prepare_spectral_view(
    coefficients: Any,
    *,
    axis: int,
) -> tuple[Any, tuple[int, ...], int, np.dtype, Any | None, bool]:
    da = coefficients if is_dataarray(coefficients) else None
    raw = da.data if da is not None else coefficients
    is_dask = is_dask_array(raw)
    arr = raw if is_dask else np.asarray(raw)
    if arr.ndim == 0:
        raise ValueError("coefficients must have at least one dimension")
    if da is not None and axis == -1 and "spectral" in da.dims:
        ax = da.dims.index("spectral")
    else:
        ax = int(axis) + arr.ndim if int(axis) < 0 else int(axis)
    if ax < 0 or ax >= arr.ndim:
        raise ValueError("axis is out of bounds")
    if ax == arr.ndim - 1:
        moved = arr
    elif is_dask:
        perm = tuple(i for i in range(arr.ndim) if i != ax) + (ax,)
        moved = arr.transpose(*perm)
    else:
        moved = np.moveaxis(arr, ax, -1)
    work_dtype = (
        np.dtype(np.float32) if moved.dtype == np.float32 else np.dtype(np.float64)
    )
    lead_shape = tuple(int(s) for s in moved.shape[:-1])
    return moved, lead_shape, ax, work_dtype, da, is_dask


def _extract_slab(
    moved: np.ndarray,
    leading_shape: tuple[int, ...],
    in_cols: int,
    start: int,
    stop: int,
    work_dtype: np.dtype,
    scratch: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None]:
    cnt = stop - start
    if moved.flags.c_contiguous:
        nfields = math.prod(leading_shape) if leading_shape else 1
        slab = moved.reshape((nfields, in_cols))[start:stop]
        if slab.dtype != work_dtype or not slab.flags.c_contiguous:
            slab = np.ascontiguousarray(slab, dtype=work_dtype)
        return slab, scratch
    if len(leading_shape) <= 1:
        slab = np.ascontiguousarray(moved[start:stop], dtype=work_dtype).reshape(
            (cnt, in_cols)
        )
        return slab, scratch
    if scratch is None or scratch.shape[0] < cnt or scratch.shape[1] != in_cols:
        scratch = np.empty((cnt, in_cols), dtype=work_dtype)
    buf = scratch[:cnt]
    for loc, flat_idx in enumerate(range(start, stop)):
        idx_tuple = np.unravel_index(flat_idx, leading_shape)
        buf[loc] = np.asarray(moved[idx_tuple], dtype=work_dtype).reshape(in_cols)
    return buf, scratch


def _ensure_contiguous_2d(
    arr: np.ndarray,
    nfields: int,
    cols: int,
    work_dtype: np.dtype,
) -> np.ndarray:
    c = (
        arr
        if (arr.dtype == work_dtype and arr.flags.c_contiguous)
        else np.ascontiguousarray(arr, dtype=work_dtype)
    )
    return c.reshape((nfields, cols))


def _run_slabbed_fields(
    inputs: tuple[np.ndarray, ...],
    leading_shape: tuple[int, ...],
    in_cols: int,
    out_cols: int,
    work_dtype: np.dtype,
    eff_chunk: int,
    num_threads: int | None,
    missing_policy: str | None,
    n_outputs: int,
    kernel_fn: Callable[..., Any],
    *,
    in_orient: RegularGridOrient = _IDENTITY_ORIENT,
    out_orient: RegularGridOrient = _IDENTITY_ORIENT,
    in_hshape: tuple[int, ...] | None = None,
    out_hshape: tuple[int, ...] | None = None,
) -> tuple[np.ndarray, ...]:
    nfields = math.prod(leading_shape) if leading_shape else 1
    in_oriented = not in_orient.is_identity and in_hshape is not None
    out_oriented = not out_orient.is_identity and out_hshape is not None
    caller_out_hshape = (
        out_orient.caller_shape(out_hshape) if out_hshape is not None else (out_cols,)
    )
    out_shape = (
        leading_shape + caller_out_hshape
        if out_oriented
        else leading_shape + (out_cols,)
    )
    with scoped_threads(num_threads):
        if nfields == 0:
            return tuple(
                np.empty(out_shape, dtype=work_dtype) for _ in range(n_outputs)
            )
        if eff_chunk >= nfields or nfields <= 1:
            if in_oriented:
                assert in_hshape is not None
                flat_ins_list: list[np.ndarray] = []
                for a in inputs:
                    scratch_in = np.empty(
                        (nfields, *in_hshape) if leading_shape else in_hshape,
                        dtype=work_dtype,
                    )
                    in_orient.extract_slab_into(
                        a, 0, nfields, lead_shape=leading_shape, out=scratch_in
                    )
                    flat_ins_list.append(scratch_in.reshape((nfields, in_cols)))
                flat_ins = tuple(flat_ins_list)
            else:
                flat_ins = tuple(
                    _ensure_contiguous_2d(a, nfields, in_cols, work_dtype)
                    for a in inputs
                )
            if missing_policy is not None:
                for arr_in in flat_ins:
                    _check_missing(arr_in, missing_policy)
            raw_outs = kernel_fn(*flat_ins)
            outs = raw_outs if n_outputs > 1 else (raw_outs,)
            if not out_oriented:
                return tuple(
                    np.asarray(o, dtype=work_dtype).reshape(out_shape) for o in outs
                )
            assert out_hshape is not None
            res_list: list[np.ndarray] = []
            for o in outs:
                o_c = np.asarray(o, dtype=work_dtype).reshape(
                    leading_shape + out_hshape
                )
                o_dst = np.empty(out_shape, dtype=work_dtype)
                out_orient.from_canonical_into(o_c, o_dst)
                res_list.append(o_dst)
            return tuple(res_list)

        if out_oriented:
            out_bufs = tuple(
                np.empty((nfields, *caller_out_hshape), dtype=work_dtype)
                for _ in range(n_outputs)
            )
        else:
            out_bufs = tuple(
                np.empty((nfields, out_cols), dtype=work_dtype)
                for _ in range(n_outputs)
            )
        scratches: list[np.ndarray | None] = (
            [np.empty((eff_chunk, *in_hshape), dtype=work_dtype) for _ in inputs]
            if (in_oriented and in_hshape is not None)
            else [None] * len(inputs)
        )
        for start, stop in _chunk_slices(nfields, eff_chunk):
            cnt = stop - start
            slabs: list[np.ndarray] = []
            for idx, arr in enumerate(inputs):
                if in_oriented:
                    sc = scratches[idx]
                    assert sc is not None
                    buf = sc[:cnt]
                    in_orient.extract_slab_into(
                        arr, start, stop, lead_shape=leading_shape, out=buf
                    )
                    slab = buf.reshape((cnt, in_cols))
                else:
                    slab, scratches[idx] = _extract_slab(
                        arr,
                        leading_shape,
                        in_cols,
                        start,
                        stop,
                        work_dtype,
                        scratches[idx],
                    )
                if missing_policy is not None:
                    _check_missing(slab, missing_policy)
                slabs.append(slab)
            raw_outs = kernel_fn(*slabs)
            outs = raw_outs if n_outputs > 1 else (raw_outs,)
            for out_buf, out_c in zip(out_bufs, outs, strict=True):
                if out_oriented:
                    assert out_hshape is not None
                    out_orient.from_canonical_into(
                        np.asarray(out_c, dtype=work_dtype).reshape((cnt, *out_hshape)),
                        out_buf[start:stop],
                    )
                else:
                    out_buf[start:stop] = np.asarray(out_c, dtype=work_dtype).reshape(
                        (cnt, out_cols)
                    )
        return tuple(o.reshape(out_shape) for o in out_bufs)


def _run_slabbed_single(
    moved: np.ndarray,
    leading_shape: tuple[int, ...],
    in_cols: int,
    out_cols: int,
    work_dtype: np.dtype,
    eff_chunk: int,
    num_threads: int | None,
    missing_policy: str | None,
    kernel_fn: Callable[[np.ndarray], np.ndarray],
    *,
    in_orient: RegularGridOrient = _IDENTITY_ORIENT,
    out_orient: RegularGridOrient = _IDENTITY_ORIENT,
    in_hshape: tuple[int, ...] | None = None,
    out_hshape: tuple[int, ...] | None = None,
) -> np.ndarray:
    return _run_slabbed_fields(
        (moved,),
        leading_shape,
        in_cols,
        out_cols,
        work_dtype,
        eff_chunk,
        num_threads,
        missing_policy,
        1,
        kernel_fn,
        in_orient=in_orient,
        out_orient=out_orient,
        in_hshape=in_hshape,
        out_hshape=out_hshape,
    )[0]


def _run_slabbed_pair(
    u_moved: np.ndarray,
    v_moved: np.ndarray,
    leading_shape: tuple[int, ...],
    in_cols: int,
    out_cols: int,
    work_dtype: np.dtype,
    eff_chunk: int,
    num_threads: int | None,
    missing_policy: str | None,
    kernel_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    *,
    in_orient: RegularGridOrient = _IDENTITY_ORIENT,
    out_orient: RegularGridOrient = _IDENTITY_ORIENT,
    in_hshape: tuple[int, ...] | None = None,
    out_hshape: tuple[int, ...] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    uo, vo = _run_slabbed_fields(
        (u_moved, v_moved),
        leading_shape,
        in_cols,
        out_cols,
        work_dtype,
        eff_chunk,
        num_threads,
        missing_policy,
        2,
        kernel_fn,
        in_orient=in_orient,
        out_orient=out_orient,
        in_hshape=in_hshape,
        out_hshape=out_hshape,
    )
    return uo, vo


def _rechunk_for_schmidt(d_in: Any, src_hndim: int, eff_chunk: int) -> Any:
    spec: dict[int, int] = {d_in.ndim - src_hndim + i: -1 for i in range(src_hndim)}
    if d_in.ndim == src_hndim + 1 and eff_chunk > 0 and max(d_in.chunks[0]) > eff_chunk:
        spec[0] = int(eff_chunk)
    return d_in.rechunk(spec)


def _map_blocks_schmidt_single(
    d_in: Any,
    *,
    src_hndim: int,
    out_cols: tuple[int, ...],
    out_dtype: np.dtype,
    eff_chunk: int,
    blk_fn: Callable[[np.ndarray], np.ndarray],
) -> Any:

    d_ready = _rechunk_for_schmidt(d_in, src_hndim, eff_chunk)
    lead_chunks = d_ready.chunks if src_hndim == 0 else d_ready.chunks[:-src_hndim]
    tgt_chunks = tuple((int(dim),) for dim in out_cols)
    kwargs: dict[str, Any] = {
        "chunks": lead_chunks + tgt_chunks,
        "dtype": out_dtype,
        "meta": np.empty((), dtype=out_dtype),
    }
    if src_hndim == 2 and len(out_cols) == 1:
        kwargs["drop_axis"] = [d_ready.ndim - 1]
    elif src_hndim == 1 and len(out_cols) == 2:
        kwargs["new_axis"] = [d_ready.ndim]
    return map_blocks_with_context(blk_fn, d_ready, **kwargs)


def _map_blocks_schmidt_pair(
    u_raw: Any,
    v_raw: Any,
    *,
    src_hndim: int,
    out_cols: tuple[int, ...],
    out_dtype: np.dtype,
    eff_chunk: int,
    blk_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> tuple[Any, Any]:
    import dask.array as dask_da

    u_d_in = (
        u_raw
        if is_dask_array(u_raw)
        else dask_da.from_array(np.asarray(u_raw), chunks=-1)
    )
    v_d_in = (
        v_raw
        if is_dask_array(v_raw)
        else dask_da.from_array(np.asarray(v_raw), chunks=-1)
    )
    u_ready = _rechunk_for_schmidt(u_d_in, src_hndim, eff_chunk)
    v_ready = v_d_in.rechunk(u_ready.chunks)
    lead_chunks = u_ready.chunks if src_hndim == 0 else u_ready.chunks[:-src_hndim]
    tgt_chunks = tuple((int(dim),) for dim in out_cols)
    kwargs: dict[str, Any] = {
        "chunks": ((2,),) + lead_chunks + tgt_chunks,
        "dtype": out_dtype,
        "meta": np.empty((), dtype=out_dtype),
    }
    if src_hndim == 2 and len(out_cols) == 1:
        kwargs["drop_axis"] = [u_ready.ndim - 1]
        kwargs["new_axis"] = [0]
    elif src_hndim == 1 and len(out_cols) == 2:
        kwargs["new_axis"] = [0, u_ready.ndim + 1]
    else:
        kwargs["new_axis"] = [0]
    stacked = map_blocks_with_context(blk_fn, u_ready, v_ready, **kwargs)
    return stacked[0], stacked[1]


def _build_schmidt_fit_da(
    out_nd: Any,
    *,
    da: xr.DataArray,
    orig_axes: tuple[int, ...],
    source_horizontal_ndim: int,
    grid: GaussianGrid,
    trunc: int,
    rstret: float,
    lon_p: float,
    lat_p: float,
) -> xr.DataArray:
    xr = import_xarray()
    nspec2 = int(out_nd.shape[-1])
    src_dims = [str(d) for d in da.dims]
    src_axes_set = set(orig_axes)
    leading_dims = [d for i, d in enumerate(src_dims) if i not in src_axes_set]
    coords = _leading_coords(da, leading_dims)
    out_arr = _move_horizontal_from_end(
        out_nd, (nspec2,), orig_axes, source_horizontal_ndim
    )
    out_dims = _splice_replaced_dims(src_dims, orig_axes, ("spectral",))
    attrs = clear_grid_grib_attrs(da.attrs)
    for k in ("gridType", "N", "Nside", "orderingConvention", "pl", "numberOfPoints"):
        attrs.pop(k, None)
    attrs = preserve_source_grid_attrs(attrs, grid)
    attrs["fullpos_grid"] = grid.name
    attrs["fullpos_ntrunc"] = trunc
    attrs["fullpos_schmidt_rstret"] = rstret
    attrs["fullpos_schmidt_lon_p"] = lon_p
    attrs["fullpos_schmidt_lat_p"] = lat_p
    attrs = append_history(
        attrs,
        f"schmidt_spectral_fit(grid={grid.name}, ntrunc={trunc}, rstret={rstret}, lon_p={lon_p}, lat_p={lat_p})",
    )
    return xr.DataArray(
        out_arr, dims=out_dims, coords=coords, attrs=attrs, name=da.name
    )


def _build_schmidt_target_da(
    data_np: np.ndarray,
    *,
    template: Any,
    orig_axes: tuple[int, ...],
    source_horizontal_ndim: int,
    target_grid: GaussianGrid,
    rstret: float,
    lon_p: float,
    lat_p: float,
    history_msg: str,
    name_suffix: str = "",
    preserve_horiz_coords: bool = False,
) -> xr.DataArray:
    xr = import_xarray()
    target_shape = _horizontal_shape(target_grid)
    # Place target horizontal dims where source horizontal dims were.
    out_arr = _move_horizontal_from_end(
        data_np, target_shape, orig_axes, source_horizontal_ndim
    )

    src_dims = [str(d) for d in template.dims]
    src_axes_set = set(orig_axes)
    leading_dims = [d for i, d in enumerate(src_dims) if i not in src_axes_set]
    coords = _leading_coords(template, leading_dims)

    coords_native = _load_native_fn("schmidt_coordinates")(
        _native_pl(target_grid),
        rstret=rstret,
        lon_p=lon_p,
        lat_p=lat_p,
    )
    lat_geo = np.asarray(coords_native["lat_geo"], dtype=np.float64)
    lon_geo = np.asarray(coords_native["lon_geo"], dtype=np.float64)

    untilted = _is_untilted_zero_lon(lon_p, lat_p)
    target_dims: tuple[str, ...]
    if target_grid.is_reduced:
        # Preserve packed dim name if it was already a grid point dim, else "values".
        if (
            len(orig_axes) == 1
            and src_dims[orig_axes[0]] in _PREFERRED_1D_DIMS
            and src_dims[orig_axes[0]] not in leading_dims
        ):
            pdim = src_dims[orig_axes[0]]
        else:
            pdim = "values"
        target_dims = (pdim,)
        coords[pdim] = np.arange(target_grid.size, dtype=np.int64)
        coords["latitude"] = ((pdim,), lat_geo, dict(_LAT_ATTRS))
        coords["longitude"] = ((pdim,), lon_geo, dict(_LON_ATTRS))
    elif untilted:
        src_hdims = tuple(src_dims[ax] for ax in orig_axes)
        if (
            preserve_horiz_coords
            and len(src_hdims) == 2
            and all(d in template.coords for d in src_hdims)
        ):
            target_dims = src_hdims
            hdim_set = set(src_hdims)
            for cname, coord in template.coords.items():
                if coord.dims and set(coord.dims).issubset(hdim_set):
                    coords[cname] = coord
        else:
            target_dims = ("latitude", "longitude")
            lat_1d = lat_geo.reshape(target_grid.nlat, target_grid.work_nlon)[
                :, 0
            ].copy()
            lon_1d = lon_geo.reshape(target_grid.nlat, target_grid.work_nlon)[
                0, :
            ].copy()
            coords["latitude"] = (("latitude",), lat_1d, dict(_LAT_ATTRS))
            coords["longitude"] = (("longitude",), lon_1d, dict(_LON_ATTRS))
    else:
        target_dims = ("y", "x")
        lat_comp = (
            np.asarray(coords_native["lat_comp"], dtype=np.float64)
            .reshape(target_grid.nlat, target_grid.work_nlon)[:, 0]
            .copy()
        )
        lon_comp = (
            np.asarray(coords_native["lon_comp"], dtype=np.float64)
            .reshape(target_grid.nlat, target_grid.work_nlon)[0, :]
            .copy()
        )
        coords["y"] = (
            ("y",),
            lat_comp,
            {"units": "degrees_north", "long_name": "computational Schmidt latitude"},
        )
        coords["x"] = (
            ("x",),
            lon_comp,
            {"units": "degrees_east", "long_name": "computational Schmidt longitude"},
        )
        coords["latitude"] = (
            ("y", "x"),
            lat_geo.reshape(target_grid.nlat, target_grid.work_nlon),
            dict(_LAT_ATTRS),
        )
        coords["longitude"] = (
            ("y", "x"),
            lon_geo.reshape(target_grid.nlat, target_grid.work_nlon),
            dict(_LON_ATTRS),
        )

    # Reconstruct dim list matching `_move_horizontal_from_end` ordering.
    out_dims = _splice_replaced_dims(src_dims, orig_axes, target_dims)

    attrs = {k: v for k, v in template.attrs.items() if k not in _SCHMIDT_ATTR_KEYS}
    for k in ("gridType", "N", "Nside", "orderingConvention", "pl", "numberOfPoints"):
        attrs.pop(k, None)
    attrs = update_target_grid_attrs(attrs, target_grid)
    attrs["fullpos_grid"] = target_grid.name
    attrs["fullpos_schmidt_rstret"] = float(rstret)
    attrs["fullpos_schmidt_lon_p"] = float(lon_p)
    attrs["fullpos_schmidt_lat_p"] = float(lat_p)
    attrs = append_history(attrs, history_msg)

    da_name = template.name
    if da_name and name_suffix:
        da_name = f"{da_name}{name_suffix}"
    return xr.DataArray(
        out_arr, dims=out_dims, coords=coords, attrs=attrs, name=da_name
    )


def schmidt_map_factor(
    grid: str | GaussianGrid | None = None,
    *,
    rstret: float = 1.0,
    lon_p: float = 0.0,
    lat_p: float = 90.0,
    lon: Any = None,
    lat: Any = None,
    coord_type: str = "computational",
    per_lat: bool = False,
) -> np.ndarray:
    """Return the Schmidt conformal Jacobian map factor ``M`` (``RSTRET >= 1.0``).

    When ``grid`` is supplied (and ``lon``/``lat`` are ``None``), evaluates ``M(mu')``
    on the computational Gaussian grid (shape ``(nlat,)`` when ``per_lat=True``,
    ``(nlat, nlon)`` for regular ``F*`` grids, or ``(npoints,)`` for reduced
    ``O*``/``N*`` grids). Matches :func:`fullpos.spectral.stretched_map_factor`
    identically when ``lat_p == 90.0``.

    When ``lon`` and ``lat`` arrays (in degrees) are supplied instead of ``grid``,
    evaluates ``M`` pointwise in either ``coord_type="computational"`` or
    ``coord_type="geographic"`` coordinates.
    """
    c, lp, latp = _validate_schmidt_params(rstret, lon_p, lat_p)
    if grid is not None and (lon is not None or lat is not None):
        raise ValueError("specify either grid or (lon, lat), not both")

    if grid is not None:
        g = _ensure_grid(grid)
        fn = _load_native_fn("schmidt_map_factor")
        gm = np.asarray(
            fn(_native_pl(g), rstret=c, lon_p=lp, lat_p=latp, per_lat=bool(per_lat)),
            dtype=np.float64,
        )
        if per_lat or g.is_reduced:
            return gm
        return gm.reshape((g.nlat, g.work_nlon))

    if lon is None or lat is None:
        raise ValueError("must provide either grid or both lon and lat")
    lon_arr, lat_arr = np.broadcast_arrays(
        np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)
    )
    fn_pts = _load_native_fn("schmidt_map_factor_points")
    out = fn_pts(
        np.ascontiguousarray(lon_arr, dtype=np.float64),
        np.ascontiguousarray(lat_arr, dtype=np.float64),
        rstret=c,
        lon_p=lp,
        lat_p=latp,
        coord_type=str(coord_type),
    )
    return np.asarray(out, dtype=np.float64)


def schmidt_coordinates(
    grid: str | GaussianGrid | None = None,
    *,
    rstret: float = 1.0,
    lon_p: float = 0.0,
    lat_p: float = 90.0,
    lon: Any = None,
    lat: Any = None,
    direction: str = "comp_to_geo",
    as_dataset: bool = False,
) -> dict[str, np.ndarray] | xr.Dataset:
    """Compute tilted/stretched Schmidt conformal coordinates, map factor ``M``,
    and local wind compass rotation ``(cos_alpha, sin_alpha)``.

    - **Grid mode** (``grid`` provided): returns geographic ``("lon_geo", "lat_geo")``,
      computational ``("lon_comp", "lat_comp")``, ``"map_factor"``, ``"cos_alpha"``,
      and ``"sin_alpha"`` shaped as ``(nlat, nlon)`` for regular Gaussian grids or
      ``(npoints,)`` for reduced grids (or an ``xarray.Dataset`` when ``as_dataset=True``).
    - **Pointwise mode** (``lon`` and ``lat`` arrays in degrees provided): maps between
      computational and geographic coordinates according to ``direction``
      (``"comp_to_geo"`` or ``"geo_to_comp"``), returning ``("lon", "lat",
      "map_factor", "cos_alpha", "sin_alpha")``.
    """
    c, lp, latp = _validate_schmidt_params(rstret, lon_p, lat_p)
    if grid is not None and (lon is not None or lat is not None):
        raise ValueError("specify either grid or (lon, lat), not both")

    if grid is not None:
        g = _ensure_grid(grid)
        fn = _load_native_fn("schmidt_coordinates")
        raw = fn(_native_pl(g), rstret=c, lon_p=lp, lat_p=latp)
        shape = _horizontal_shape(g)
        result = {
            k: np.asarray(v, dtype=np.float64).reshape(shape) for k, v in raw.items()
        }
        if not as_dataset:
            return result
        xr = import_xarray()
        dims = ("values",) if g.is_reduced else ("y", "x")
        data_vars = {
            "lon_geo": (
                dims,
                result["lon_geo"],
                {"units": "degrees_east", "standard_name": "longitude"},
            ),
            "lat_geo": (
                dims,
                result["lat_geo"],
                {"units": "degrees_north", "standard_name": "latitude"},
            ),
            "lon_comp": (
                dims,
                result["lon_comp"],
                {
                    "units": "degrees_east",
                    "long_name": "computational Schmidt longitude",
                },
            ),
            "lat_comp": (
                dims,
                result["lat_comp"],
                {
                    "units": "degrees_north",
                    "long_name": "computational Schmidt latitude",
                },
            ),
            "map_factor": (
                dims,
                result["map_factor"],
                {"units": "1", "long_name": "Schmidt conformal map factor"},
            ),
            "cos_alpha": (
                dims,
                result["cos_alpha"],
                {"units": "1", "long_name": "cosine of local compass rotation"},
            ),
            "sin_alpha": (
                dims,
                result["sin_alpha"],
                {"units": "1", "long_name": "sine of local compass rotation"},
            ),
        }
        attrs = {
            "fullpos_grid": g.name,
            "fullpos_schmidt_rstret": c,
            "fullpos_schmidt_lon_p": lp,
            "fullpos_schmidt_lat_p": latp,
        }
        return xr.Dataset(data_vars=data_vars, attrs=attrs)

    if lon is None or lat is None:
        raise ValueError("must provide either grid or both lon and lat")
    lon_arr, lat_arr = np.broadcast_arrays(
        np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)
    )
    fn_pts = _load_native_fn("schmidt_transform_points")
    raw = fn_pts(
        np.ascontiguousarray(lon_arr, dtype=np.float64),
        np.ascontiguousarray(lat_arr, dtype=np.float64),
        rstret=c,
        lon_p=lp,
        lat_p=latp,
        direction=str(direction),
    )
    return {k: np.asarray(v, dtype=np.float64) for k, v in raw.items()}


@overload
def schmidt_rotate_winds(
    u: xr.DataArray,
    v: xr.DataArray,
    *,
    grid: str | GaussianGrid | None = None,
    rstret: float = 1.0,
    lon_p: float = 0.0,
    lat_p: float = 90.0,
    lon: Any = None,
    lat: Any = None,
    coord_type: str = "computational",
    inverse: bool = False,
    direction: str | None = None,
    scale_by_map_factor: bool = False,
    axis: int | tuple[int, ...] | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> tuple[xr.DataArray, xr.DataArray]: ...


@overload
def schmidt_rotate_winds(
    u: np.ndarray[Any, Any],
    v: np.ndarray[Any, Any],
    *,
    grid: str | GaussianGrid | None = None,
    rstret: float = 1.0,
    lon_p: float = 0.0,
    lat_p: float = 90.0,
    lon: Any = None,
    lat: Any = None,
    coord_type: str = "computational",
    inverse: bool = False,
    direction: str | None = None,
    scale_by_map_factor: bool = False,
    axis: int | tuple[int, ...] | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]: ...


def schmidt_rotate_winds(
    u: np.ndarray | xr.DataArray,
    v: np.ndarray | xr.DataArray,
    *,
    grid: str | GaussianGrid | None = None,
    rstret: float = 1.0,
    lon_p: float = 0.0,
    lat_p: float = 90.0,
    lon: Any = None,
    lat: Any = None,
    coord_type: str = "computational",
    inverse: bool = False,
    direction: str | None = None,
    scale_by_map_factor: bool = False,
    axis: int | tuple[int, ...] | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> tuple[np.ndarray | xr.DataArray, np.ndarray | xr.DataArray]:
    """Rotate horizontal wind pair ``(u, v)`` between geographic and computational Schmidt frames.

    When ``inverse=False`` (or ``direction="geo_to_comp"``): rotates geographic
    ``(u, v)`` into computational ``(u', v')`` (``u' = cos*u + sin*v``,
    ``v' = -sin*u + cos*v``). When ``inverse=True`` (or ``direction="comp_to_geo"``):
    rotates computational ``(u', v')`` back to geographic ``(u, v)``.
    Set ``scale_by_map_factor=True`` to also convert between physical winds and
    reduced computational winds ``(u'/M, v'/M)``.
    """
    c, lp, latp = _validate_schmidt_params(rstret, lon_p, lat_p)
    if direction is not None:
        dnorm = str(direction).strip().lower()
        if dnorm in {"geo_to_comp", "forward"}:
            use_inverse = False
        elif dnorm in {"comp_to_geo", "inverse"}:
            use_inverse = True
        else:
            raise ValueError(
                f"direction must be 'geo_to_comp' or 'comp_to_geo', got {direction!r}"
            )
    else:
        use_inverse = bool(inverse)

    u, v = _align_wind_dataarrays(u, v)

    if grid is not None:
        if lon is not None or lat is not None:
            raise ValueError("specify either grid or (lon, lat), not both")
        g = _ensure_grid(grid)
        (
            u_moved,
            u_lead,
            u_axes,
            u_inv_perm,
            u_dt,
            u_hshape,
            u_da,
            u_is_dask,
            u_orient,
        ) = _prepare_grid_view(u, g, axis=axis)
        (
            v_moved,
            v_lead,
            v_axes,
            v_inv_perm,
            v_dt,
            _,
            v_da,
            v_is_dask,
            v_orient,
        ) = _prepare_grid_view(v, g, axis=axis)
        if u_lead != v_lead or u_axes != v_axes:
            raise ValueError(
                f"u leading shape {u_lead} does not match v leading shape {v_lead}"
            )
        if u_orient != v_orient:
            raise ValueError(
                "u and v have mismatched regular horizontal coordinate orientation"
            )
        work_dtype = (
            np.dtype(np.float32)
            if (u_dt == np.float32 and v_dt == np.float32)
            else np.dtype(np.float64)
        )
        eff_chunk = _resolve_view_chunk_size(
            u_moved,
            v_moved,
            ncol=g.size,
            work_dtype=work_dtype,
            hndim=len(u_hshape),
            n_active_fields=2,
            chunk_size=chunk_size,
            operator=_schmidt_rotate_cost_profile(
                g.size, work_dtype.itemsize, has_map_factor=bool(scale_by_map_factor)
            ),
            is_dask=(u_is_dask or v_is_dask),
            leading_shape=u_lead,
        )

        if u_is_dask or v_is_dask:
            fn = _load_native_fn("schmidt_rotate_winds")
            pl = _native_pl(g)
            caller_u_hshape = u_orient.caller_shape(u_hshape)

            def _rot_grid_blk(ub: np.ndarray, vb: np.ndarray) -> np.ndarray:
                ub_arr = np.asarray(ub)
                vb_arr = np.asarray(vb)
                blk_lead = ub_arr.shape[: ub_arr.ndim - len(u_hshape)]
                uo_b, vo_b = _run_slabbed_pair(
                    ub_arr,
                    vb_arr,
                    blk_lead,
                    g.size,
                    g.size,
                    work_dtype,
                    eff_chunk,
                    num_threads,
                    None,
                    lambda us, vs: fn(
                        us,
                        vs,
                        pl=pl,
                        rstret=c,
                        lon_p=lp,
                        lat_p=latp,
                        inverse=use_inverse,
                        scale_by_map_factor=bool(scale_by_map_factor),
                    ),
                    in_orient=u_orient,
                    out_orient=u_orient,
                    in_hshape=u_hshape,
                    out_hshape=u_hshape,
                )
                return np.stack(
                    [
                        uo_b.reshape(blk_lead + caller_u_hshape),
                        vo_b.reshape(blk_lead + caller_u_hshape),
                    ],
                    axis=0,
                )

            uo_end, vo_end = _map_blocks_schmidt_pair(
                u_moved,
                v_moved,
                src_hndim=len(u_hshape),
                out_cols=caller_u_hshape,
                out_dtype=work_dtype,
                eff_chunk=eff_chunk,
                blk_fn=_rot_grid_blk,
            )
            uo_restored = (
                uo_end if u_inv_perm is None else uo_end.transpose(*u_inv_perm)
            )
            vo_restored = (
                vo_end if v_inv_perm is None else vo_end.transpose(*v_inv_perm)
            )
        else:
            fn = _load_native_fn("schmidt_rotate_winds")
            pl = _native_pl(g)
            caller_u_hshape = u_orient.caller_shape(u_hshape)
            uo_end, vo_end = _run_slabbed_pair(
                u_moved,
                v_moved,
                u_lead,
                g.size,
                g.size,
                work_dtype,
                eff_chunk,
                num_threads,
                None,
                lambda us, vs: fn(
                    us,
                    vs,
                    pl=pl,
                    rstret=c,
                    lon_p=lp,
                    lat_p=latp,
                    inverse=use_inverse,
                    scale_by_map_factor=bool(scale_by_map_factor),
                ),
                in_orient=u_orient,
                out_orient=u_orient,
                in_hshape=u_hshape,
                out_hshape=u_hshape,
            )
            uo = uo_end.reshape(u_lead + caller_u_hshape)
            vo = vo_end.reshape(u_lead + caller_u_hshape)
            uo_restored = uo if u_inv_perm is None else uo.transpose(*u_inv_perm)
            vo_restored = vo if v_inv_perm is None else vo.transpose(*v_inv_perm)

        if u_da is not None and v_da is not None:
            xr = import_xarray()
            msg = f"schmidt_rotate_winds(grid={g.name}, rstret={c}, lon_p={lp}, lat_p={latp}, inverse={use_inverse})"
            u_attrs = append_history(dict(u_da.attrs), msg)
            v_attrs = append_history(dict(v_da.attrs), msg)
            return (
                xr.DataArray(
                    uo_restored,
                    dims=u_da.dims,
                    coords=u_da.coords,
                    attrs=u_attrs,
                    name=u_da.name,
                ),
                xr.DataArray(
                    vo_restored,
                    dims=v_da.dims,
                    coords=v_da.coords,
                    attrs=v_attrs,
                    name=v_da.name,
                ),
            )
        return uo_restored, vo_restored

    if lon is None or lat is None:
        raise ValueError("must provide either grid or both lon and lat")
    pt_dir = (
        "comp_to_geo"
        if str(coord_type).strip().lower() in {"computational", "comp"}
        else "geo_to_comp"
    )
    lon_b, lat_b = np.broadcast_arrays(
        np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)
    )
    pts = schmidt_coordinates(
        rstret=c, lon_p=lp, lat_p=latp, lon=lon_b, lat=lat_b, direction=pt_dir
    )
    ca = np.ascontiguousarray(pts["cos_alpha"], dtype=np.float64).reshape(lon_b.shape)
    sa = np.ascontiguousarray(pts["sin_alpha"], dtype=np.float64).reshape(lon_b.shape)
    mf = np.ascontiguousarray(pts["map_factor"], dtype=np.float64).reshape(lon_b.shape)

    u_da = u if is_dataarray(u) else None
    v_da = v if is_dataarray(v) else None
    u_raw = u_da.data if u_da is not None else u
    v_raw = v_da.data if v_da is not None else v
    u_is_dask = is_dask_array(u_raw)
    v_is_dask = is_dask_array(v_raw)
    u_obj: Any = u_raw if u_is_dask else np.asarray(u_raw)
    v_obj: Any = v_raw if v_is_dask else np.asarray(v_raw)
    if u_obj.shape != v_obj.shape:
        raise ValueError(f"u shape {u_obj.shape} does not match v shape {v_obj.shape}")
    pt_shape = ca.shape
    pt_ndim = len(pt_shape)
    if pt_ndim > 0 and (
        u_obj.ndim < pt_ndim
        or tuple(int(s) for s in u_obj.shape[-pt_ndim:]) != pt_shape
    ):
        raise ValueError(
            f"u/v trailing shape must match coordinate shape {pt_shape}, got {u_obj.shape}"
        )
    work_dtype = (
        np.dtype(np.float32)
        if (u_obj.dtype == np.float32 and v_obj.dtype == np.float32)
        else np.dtype(np.float64)
    )
    u_lead = tuple(int(s) for s in u_obj.shape[: u_obj.ndim - pt_ndim])
    eff_chunk = _resolve_view_chunk_size(
        u_obj,
        v_obj,
        ncol=ca.size,
        work_dtype=work_dtype,
        hndim=pt_ndim,
        n_active_fields=2,
        chunk_size=chunk_size,
        operator=_schmidt_rotate_cost_profile(
            ca.size, work_dtype.itemsize, has_map_factor=bool(scale_by_map_factor)
        ),
        is_dask=(u_is_dask or v_is_dask),
        leading_shape=u_lead,
    )

    fn = _load_native_fn("schmidt_rotate_winds")
    ca_flat = ca.reshape(-1)
    sa_flat = sa.reshape(-1)
    mf_flat = mf.reshape(-1)

    if u_is_dask or v_is_dask:

        def _rot_pt_blk(ub: np.ndarray, vb: np.ndarray) -> np.ndarray:
            ub_arr = np.asarray(ub)
            vb_arr = np.asarray(vb)
            blk_lead = tuple(int(s) for s in ub_arr.shape[: ub_arr.ndim - pt_ndim])
            uo_end, vo_end = _run_slabbed_pair(
                ub_arr,
                vb_arr,
                blk_lead,
                ca.size,
                ca.size,
                work_dtype,
                eff_chunk,
                num_threads,
                None,
                lambda us, vs: fn(
                    us,
                    vs,
                    cos_alpha=ca_flat,
                    sin_alpha=sa_flat,
                    map_factor=mf_flat,
                    inverse=use_inverse,
                    scale_by_map_factor=bool(scale_by_map_factor),
                ),
            )
            return np.stack(
                [uo_end.reshape(ub_arr.shape), vo_end.reshape(vb_arr.shape)], axis=0
            )

        uo_out, vo_out = _map_blocks_schmidt_pair(
            u_obj,
            v_obj,
            src_hndim=pt_ndim,
            out_cols=pt_shape,
            out_dtype=work_dtype,
            eff_chunk=eff_chunk,
            blk_fn=_rot_pt_blk,
        )
    else:
        uo_end, vo_end = _run_slabbed_pair(
            np.asarray(u_obj),
            np.asarray(v_obj),
            u_lead,
            ca.size,
            ca.size,
            work_dtype,
            eff_chunk,
            num_threads,
            None,
            lambda us, vs: fn(
                us,
                vs,
                cos_alpha=ca_flat,
                sin_alpha=sa_flat,
                map_factor=mf_flat,
                inverse=use_inverse,
                scale_by_map_factor=bool(scale_by_map_factor),
            ),
        )
        uo_out = uo_end.reshape(u_obj.shape)
        vo_out = vo_end.reshape(v_obj.shape)

    if u_da is not None and v_da is not None:
        xr = import_xarray()
        return (
            xr.DataArray(
                uo_out,
                dims=u_da.dims,
                coords=u_da.coords,
                attrs=dict(u_da.attrs),
                name=u_da.name,
            ),
            xr.DataArray(
                vo_out,
                dims=v_da.dims,
                coords=v_da.coords,
                attrs=dict(v_da.attrs),
                name=v_da.name,
            ),
        )
    return uo_out, vo_out


@overload
def schmidt_spectral_fit(
    values: xr.DataArray,
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None = None,
    rstret: float | None = None,
    lon_p: float | None = None,
    lat_p: float | None = None,
    map_factor_power: int = 0,
    axis: int | tuple[int, ...] | None = None,
    missing_policy: str = "error",
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> xr.DataArray: ...


@overload
def schmidt_spectral_fit(
    values: np.ndarray[Any, Any],
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None = None,
    rstret: float | None = None,
    lon_p: float | None = None,
    lat_p: float | None = None,
    map_factor_power: int = 0,
    axis: int | tuple[int, ...] | None = None,
    missing_policy: str = "error",
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> np.ndarray[Any, Any]: ...


def schmidt_spectral_fit(
    values: np.ndarray | xr.DataArray,
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None = None,
    rstret: float | None = None,
    lon_p: float | None = None,
    lat_p: float | None = None,
    map_factor_power: int = 0,
    axis: int | tuple[int, ...] | None = None,
    missing_policy: str = "error",
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> np.ndarray | xr.DataArray:
    """Fit grid-point scalar field(s) on a Schmidt Gaussian grid to ``(..., nspec2)`` spectra.

    When ``rstret``/``lon_p``/``lat_p`` are ``None`` and ``values`` is an
    ``xarray.DataArray``, parameters are inherited from ``fullpos_schmidt_*``
    attributes (defaulting to ``rstret=1.0, lon_p=0.0, lat_p=90.0``). When
    ``map_factor_power != 0``, grid values are divided by ``M(mu')**map_factor_power``
    prior to fitting (e.g., ``map_factor_power=1`` for reduced computational
    variables).

    ``ntrunc=None`` defaults to ``grid.n - 1``; explicit ``ntrunc`` may extend up
    to the Gaussian transform limit ``min(nlat - 1, max_nlon // 2 - 1)``.
    For ``xarray.DataArray`` inputs, replaces horizontal dims with ``"spectral"``
    and records ``fullpos_schmidt_*`` and CF ``history`` attributes.
    """
    g = _ensure_grid(grid)
    c, lp, latp = _resolve_schmidt_from_attrs(values, rstret, lon_p, lat_p)
    trunc = _default_fit_ntrunc(g, ntrunc)
    nspec2 = (trunc + 1) * (trunc + 2)
    p_pow = int(map_factor_power)
    if abs(p_pow) > 127:
        raise ValueError(f"map_factor_power out of range: {map_factor_power}")

    moved, leading_shape, orig_axes, _, work_dtype, hshape, da, is_dask, orient = (
        _prepare_grid_view(values, g, axis=axis)
    )
    eff_chunk = _resolve_view_chunk_size(
        moved,
        ncol=g.size,
        work_dtype=work_dtype,
        hndim=len(hshape),
        n_active_fields=1,
        chunk_size=chunk_size,
        operator=_schmidt_spectral_cost_profile(g, trunc, name="schmidt_spectral_fit"),
        is_dask=is_dask,
        leading_shape=leading_shape,
    )

    if is_dask:
        fn = _load_native_fn("schmidt_spectral_fit")
        pl = _native_pl(g)

        def _fit_blk(blk: np.ndarray) -> np.ndarray:
            arr_b = np.asarray(blk)
            blk_lead = arr_b.shape[: arr_b.ndim - len(hshape)]
            return _run_slabbed_single(
                arr_b,
                blk_lead,
                g.size,
                nspec2,
                work_dtype,
                eff_chunk,
                num_threads,
                missing_policy,
                lambda slab: fn(
                    slab,
                    pl,
                    trunc,
                    rstret=c,
                    lon_p=lp,
                    lat_p=latp,
                    map_factor_power=p_pow,
                ),
                in_orient=orient,
                in_hshape=hshape,
            )

        out_nd = _map_blocks_schmidt_single(
            moved,
            src_hndim=len(hshape),
            out_cols=(nspec2,),
            out_dtype=work_dtype,
            eff_chunk=eff_chunk,
            blk_fn=_fit_blk,
        )
    else:
        fn = _load_native_fn("schmidt_spectral_fit")
        pl = _native_pl(g)
        out_nd = _run_slabbed_single(
            moved,
            leading_shape,
            g.size,
            nspec2,
            work_dtype,
            eff_chunk,
            num_threads,
            missing_policy,
            lambda slab: fn(
                slab,
                pl,
                trunc,
                rstret=c,
                lon_p=lp,
                lat_p=latp,
                map_factor_power=p_pow,
            ),
            in_orient=orient,
            in_hshape=hshape,
        )

    if da is None:
        return _move_horizontal_from_end(out_nd, (nspec2,), orig_axes, len(hshape))
    return _build_schmidt_fit_da(
        out_nd,
        da=da,
        orig_axes=orig_axes,
        source_horizontal_ndim=len(hshape),
        grid=g,
        trunc=trunc,
        rstret=c,
        lon_p=lp,
        lat_p=latp,
    )


@overload
def schmidt_spectral_synthesis(
    coefficients: xr.DataArray,
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None = None,
    rstret: float | None = None,
    lon_p: float | None = None,
    lat_p: float | None = None,
    map_factor_power: int = 0,
    axis: int = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> xr.DataArray: ...


@overload
def schmidt_spectral_synthesis(
    coefficients: np.ndarray[Any, Any],
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None = None,
    rstret: float | None = None,
    lon_p: float | None = None,
    lat_p: float | None = None,
    map_factor_power: int = 0,
    axis: int = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> np.ndarray[Any, Any]: ...


def schmidt_spectral_synthesis(
    coefficients: np.ndarray | xr.DataArray,
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None = None,
    rstret: float | None = None,
    lon_p: float | None = None,
    lat_p: float | None = None,
    map_factor_power: int = 0,
    axis: int = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> np.ndarray | xr.DataArray:
    """Synthesize ``(..., nspec2)`` spectra onto a tilted/stretched Schmidt Gaussian grid.

    Inverse of :func:`schmidt_spectral_fit`. Infers ``ntrunc`` from the spectral
    axis length ``nspec2`` when ``ntrunc=None`` (validated against ``grid``'s
    Gaussian transform limit) and multiplies synthesized values by
    ``M(mu')**map_factor_power`` when ``map_factor_power != 0``. For
    ``xarray.DataArray`` inputs, detects the ``"spectral"`` dimension by name
    when ``axis=-1`` and attaches geographic and computational coordinates.
    """
    g = _ensure_grid(grid)
    c, lp, latp = _resolve_schmidt_from_attrs(coefficients, rstret, lon_p, lat_p)
    moved, lead_shape, ax, work_dtype, da, is_dask = _prepare_spectral_view(
        coefficients, axis=axis
    )
    coeff_count = int(moved.shape[-1])
    trunc = _infer_ntrunc_from_nspec2(coeff_count) if ntrunc is None else int(ntrunc)
    max_trunc = _max_gaussian_ntrunc(g)
    if trunc < 0 or trunc > max_trunc:
        raise ValueError(f"ntrunc must be between 0 and {max_trunc}, got {trunc}")
    expected_spec = (trunc + 1) * (trunc + 2)
    if coeff_count != expected_spec:
        raise ValueError(
            f"coefficients have {coeff_count} values, T{trunc} expects {expected_spec}"
        )

    p_pow = int(map_factor_power)
    if abs(p_pow) > 127:
        raise ValueError(f"map_factor_power out of range: {map_factor_power}")

    hshape = _horizontal_shape(g)
    eff_chunk = _resolve_view_chunk_size(
        moved,
        ncol=g.size,
        work_dtype=work_dtype,
        hndim=1,
        n_active_fields=1,
        chunk_size=chunk_size,
        operator=_schmidt_spectral_cost_profile(
            g, trunc, name="schmidt_spectral_synthesis"
        ),
        is_dask=is_dask,
        leading_shape=lead_shape,
    )

    if is_dask:
        out_nd = _map_blocks_schmidt_single(
            moved,
            src_hndim=1,
            out_cols=hshape,
            out_dtype=work_dtype,
            eff_chunk=eff_chunk,
            blk_fn=lambda blk: schmidt_spectral_synthesis(
                np.asarray(blk),
                grid=g,
                ntrunc=trunc,
                rstret=c,
                lon_p=lp,
                lat_p=latp,
                map_factor_power=p_pow,
                axis=-1,
                chunk_size=chunk_size,
                num_threads=num_threads,
            ),
        )
    else:
        fn = _load_native_fn("schmidt_spectral_synthesis")
        pl = _native_pl(g)
        out_end = _run_slabbed_single(
            moved,
            lead_shape,
            coeff_count,
            g.size,
            work_dtype,
            eff_chunk,
            num_threads,
            None,
            lambda slab: fn(
                slab,
                pl,
                trunc,
                rstret=c,
                lon_p=lp,
                lat_p=latp,
                map_factor_power=p_pow,
            ),
        )
        out_nd = out_end.reshape(lead_shape + hshape)

    if da is None:
        return _move_horizontal_from_end(out_nd, hshape, (ax,), 1)

    return _build_schmidt_target_da(
        out_nd,
        template=da,
        orig_axes=(ax,),
        source_horizontal_ndim=1,
        target_grid=g,
        rstret=c,
        lon_p=lp,
        lat_p=latp,
        history_msg=f"schmidt_spectral_synthesis(grid={g.name}, ntrunc={trunc}, rstret={c}, lon_p={lp}, lat_p={latp})",
    )


@overload
def schmidt_spectral_regrid(
    values: xr.DataArray,
    *,
    source_grid: str | GaussianGrid,
    target_grid: str | GaussianGrid,
    src_rstret: float | None = None,
    src_lon_p: float | None = None,
    src_lat_p: float | None = None,
    tgt_rstret: float = 1.0,
    tgt_lon_p: float = 0.0,
    tgt_lat_p: float = 90.0,
    ntrunc: int | None = None,
    axis: int | tuple[int, ...] | None = None,
    missing_policy: str = "error",
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> xr.DataArray: ...


@overload
def schmidt_spectral_regrid(
    values: np.ndarray[Any, Any],
    *,
    source_grid: str | GaussianGrid,
    target_grid: str | GaussianGrid,
    src_rstret: float | None = None,
    src_lon_p: float | None = None,
    src_lat_p: float | None = None,
    tgt_rstret: float = 1.0,
    tgt_lon_p: float = 0.0,
    tgt_lat_p: float = 90.0,
    ntrunc: int | None = None,
    axis: int | tuple[int, ...] | None = None,
    missing_policy: str = "error",
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> np.ndarray[Any, Any]: ...


def schmidt_spectral_regrid(
    values: np.ndarray | xr.DataArray,
    *,
    source_grid: str | GaussianGrid,
    target_grid: str | GaussianGrid,
    src_rstret: float | None = None,
    src_lon_p: float | None = None,
    src_lat_p: float | None = None,
    tgt_rstret: float = 1.0,
    tgt_lon_p: float = 0.0,
    tgt_lat_p: float = 90.0,
    ntrunc: int | None = None,
    axis: int | tuple[int, ...] | None = None,
    missing_policy: str = "error",
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> np.ndarray | xr.DataArray:
    """Regrid scalar field(s) spectrally between two arbitrary Schmidt Gaussian grids.

    Dispatches across four exact Pure-Rust tiers: identical Schmidt config
    (zero-overhead ``SpectralPlan``), shared pole with different ``rstret`` (1D
    ring Legendre + ``FTINV``), unstretched source (exact ``SO(3)`` Wigner-``D``
    rotation), and general tilted/stretched source-to-target (de-stretch to
    ``T_geo`` + Wigner-``D`` rotation or blocked 3-term Legendre evaluation).

    ``ntrunc=None`` defaults to ``min(src.n - 1, tgt.n - 1)`` when configurations
    match, or ``src.n - 1`` otherwise; explicit ``ntrunc`` is bounded by the
    Gaussian transform limit (``min(src_max, tgt_max)`` for identical configs,
    else ``src_max``). Preserves ``float32``/``float64`` precision and
    ``xarray.DataArray`` coordinates/history.
    """
    src_g = _ensure_grid(source_grid)
    tgt_g = _ensure_grid(target_grid)
    c1, lp1, latp1 = _resolve_schmidt_from_attrs(
        values, src_rstret, src_lon_p, src_lat_p
    )
    c2, lp2, latp2 = _validate_schmidt_params(tgt_rstret, tgt_lon_p, tgt_lat_p)

    same_cfg = _is_same_schmidt(c1, lp1, latp1, c2, lp2, latp2)
    trunc = _resolve_regrid_ntrunc(src_g, tgt_g, ntrunc, same_cfg=same_cfg)

    moved, lead_shape, orig_axes, _, work_dtype, src_hshape, da, is_dask, orient = (
        _prepare_grid_view(values, src_g, axis=axis)
    )
    preserve_orient = (
        da is not None
        and same_cfg
        and src_g == tgt_g
        and not tgt_g.is_reduced
        and c2 == 1.0
        and _is_untilted_zero_lon(lp2, latp2)
    )
    tgt_hshape = _horizontal_shape(tgt_g)
    eff_chunk = _resolve_view_chunk_size(
        moved,
        ncol=max(src_g.size, tgt_g.size),
        work_dtype=work_dtype,
        hndim=len(src_hshape),
        n_active_fields=1,
        chunk_size=chunk_size,
        operator=_schmidt_spectral_cost_profile(
            src_g, trunc, name="schmidt_spectral_regrid", tgt_grid=tgt_g
        ),
        is_dask=is_dask,
        leading_shape=lead_shape,
    )

    out_orient_regrid = orient if preserve_orient else _IDENTITY_ORIENT
    out_hshape_regrid = out_orient_regrid.caller_shape(tgt_hshape)
    if is_dask:
        fn = _load_native_fn("schmidt_spectral_regrid")
        src_pl = _native_pl(src_g)
        tgt_pl = _native_pl(tgt_g)

        def _regrid_blk(blk: np.ndarray) -> np.ndarray:
            arr_b = np.asarray(blk)
            blk_lead = arr_b.shape[: arr_b.ndim - len(src_hshape)]
            out_b = _run_slabbed_single(
                arr_b,
                blk_lead,
                src_g.size,
                tgt_g.size,
                work_dtype,
                eff_chunk,
                num_threads,
                missing_policy,
                lambda slab: fn(
                    slab,
                    src_pl,
                    tgt_pl,
                    trunc,
                    src_rstret=c1,
                    src_lon_p=lp1,
                    src_lat_p=latp1,
                    tgt_rstret=c2,
                    tgt_lon_p=lp2,
                    tgt_lat_p=latp2,
                ),
                in_orient=orient,
                out_orient=out_orient_regrid,
                in_hshape=src_hshape,
                out_hshape=tgt_hshape,
            )
            return out_b.reshape(blk_lead + out_hshape_regrid)

        out_nd = _map_blocks_schmidt_single(
            moved,
            src_hndim=len(src_hshape),
            out_cols=out_hshape_regrid,
            out_dtype=work_dtype,
            eff_chunk=eff_chunk,
            blk_fn=_regrid_blk,
        )
    else:
        fn = _load_native_fn("schmidt_spectral_regrid")
        src_pl = _native_pl(src_g)
        tgt_pl = _native_pl(tgt_g)
        out_end = _run_slabbed_single(
            moved,
            lead_shape,
            src_g.size,
            tgt_g.size,
            work_dtype,
            eff_chunk,
            num_threads,
            missing_policy,
            lambda slab: fn(
                slab,
                src_pl,
                tgt_pl,
                trunc,
                src_rstret=c1,
                src_lon_p=lp1,
                src_lat_p=latp1,
                tgt_rstret=c2,
                tgt_lon_p=lp2,
                tgt_lat_p=latp2,
            ),
            in_orient=orient,
            out_orient=out_orient_regrid,
            in_hshape=src_hshape,
            out_hshape=tgt_hshape,
        )
        out_nd = out_end.reshape(lead_shape + out_hshape_regrid)

    if da is None:
        return _move_horizontal_from_end(out_nd, tgt_hshape, orig_axes, len(src_hshape))

    return _build_schmidt_target_da(
        out_nd,
        template=da,
        orig_axes=orig_axes,
        source_horizontal_ndim=len(src_hshape),
        target_grid=tgt_g,
        rstret=c2,
        lon_p=lp2,
        lat_p=latp2,
        history_msg=(
            f"schmidt_spectral_regrid({src_g.name}[c={c1},lon_p={lp1},lat_p={latp1}] -> "
            f"{tgt_g.name}[c={c2},lon_p={lp2},lat_p={latp2}], ntrunc={trunc})"
        ),
        preserve_horiz_coords=preserve_orient,
    )


@overload
def schmidt_spectral_regrid_vector(
    u: xr.DataArray,
    v: xr.DataArray,
    *,
    source_grid: str | GaussianGrid,
    target_grid: str | GaussianGrid,
    src_rstret: float | None = None,
    src_lon_p: float | None = None,
    src_lat_p: float | None = None,
    tgt_rstret: float = 1.0,
    tgt_lon_p: float = 0.0,
    tgt_lat_p: float = 90.0,
    src_frame: str = "geographic",
    tgt_frame: str = "geographic",
    ntrunc: int | None = None,
    axis: int | tuple[int, ...] | None = None,
    missing_policy: str = "error",
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> tuple[xr.DataArray, xr.DataArray]: ...


@overload
def schmidt_spectral_regrid_vector(
    u: np.ndarray[Any, Any],
    v: np.ndarray[Any, Any],
    *,
    source_grid: str | GaussianGrid,
    target_grid: str | GaussianGrid,
    src_rstret: float | None = None,
    src_lon_p: float | None = None,
    src_lat_p: float | None = None,
    tgt_rstret: float = 1.0,
    tgt_lon_p: float = 0.0,
    tgt_lat_p: float = 90.0,
    src_frame: str = "geographic",
    tgt_frame: str = "geographic",
    ntrunc: int | None = None,
    axis: int | tuple[int, ...] | None = None,
    missing_policy: str = "error",
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]: ...


def schmidt_spectral_regrid_vector(
    u: np.ndarray | xr.DataArray,
    v: np.ndarray | xr.DataArray,
    *,
    source_grid: str | GaussianGrid,
    target_grid: str | GaussianGrid,
    src_rstret: float | None = None,
    src_lon_p: float | None = None,
    src_lat_p: float | None = None,
    tgt_rstret: float = 1.0,
    tgt_lon_p: float = 0.0,
    tgt_lat_p: float = 90.0,
    src_frame: str = "geographic",
    tgt_frame: str = "geographic",
    ntrunc: int | None = None,
    axis: int | tuple[int, ...] | None = None,
    missing_policy: str = "error",
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> tuple[np.ndarray | xr.DataArray, np.ndarray | xr.DataArray]:
    """Regrid horizontal wind pair ``(u, v)`` spectrally between arbitrary Schmidt Gaussian grids.

    Converts ``(u, v)`` from ``src_frame`` (``"geographic"`` or
    ``"computational"``) into computational reduced winds ``(u'/M, v'/M)``,
    extracts spectral vorticity and divergence via ``UVTVD``, transfers spectra
    across the exact Schmidt geometry tiers described in
    :func:`schmidt_spectral_regrid` (including ``SO(3)`` Wigner-``D`` rotation),
    and reconstructs ``tgt_frame`` winds via ``VDTUV`` and conformal compass
    rotation. Preserves vorticity/divergence patterns and native
    ``float32``/``float64`` precision.
    """
    src_g = _ensure_grid(source_grid)
    tgt_g = _ensure_grid(target_grid)
    c1, lp1, latp1 = _resolve_schmidt_from_attrs(u, src_rstret, src_lon_p, src_lat_p)
    c2, lp2, latp2 = _validate_schmidt_params(tgt_rstret, tgt_lon_p, tgt_lat_p)

    same_cfg = _is_same_schmidt(c1, lp1, latp1, c2, lp2, latp2)
    trunc = _resolve_regrid_ntrunc(src_g, tgt_g, ntrunc, same_cfg=same_cfg)

    u, v = _align_wind_dataarrays(u, v)
    u_moved, u_lead, u_axes, _, u_dt, u_hshape, u_da, u_is_dask, u_orient = (
        _prepare_grid_view(u, src_g, axis=axis)
    )
    v_moved, v_lead, v_axes, _, v_dt, _, v_da, v_is_dask, v_orient = _prepare_grid_view(
        v, src_g, axis=axis
    )
    if u_lead != v_lead or u_axes != v_axes:
        raise ValueError(
            f"u leading shape {u_lead} does not match v leading shape {v_lead}"
        )
    if u_orient != v_orient:
        raise ValueError(
            "u and v have mismatched regular horizontal coordinate orientation"
        )
    preserve_orient = (
        u_da is not None
        and v_da is not None
        and same_cfg
        and src_g == tgt_g
        and not tgt_g.is_reduced
        and c2 == 1.0
        and _is_untilted_zero_lon(lp2, latp2)
    )
    work_dtype = (
        np.dtype(np.float32)
        if (u_dt == np.float32 and v_dt == np.float32)
        else np.dtype(np.float64)
    )
    tgt_hshape = _horizontal_shape(tgt_g)
    eff_chunk = _resolve_view_chunk_size(
        u_moved,
        v_moved,
        ncol=max(src_g.size, tgt_g.size),
        work_dtype=work_dtype,
        hndim=len(u_hshape),
        n_active_fields=2,
        chunk_size=chunk_size,
        operator=_schmidt_spectral_cost_profile(
            src_g,
            trunc,
            name="schmidt_spectral_regrid_vector",
            n_active_fields=2,
            tgt_grid=tgt_g,
        ),
        is_dask=(u_is_dask or v_is_dask),
        leading_shape=u_lead,
    )

    out_orient_vec = u_orient if preserve_orient else _IDENTITY_ORIENT
    out_hshape_vec = out_orient_vec.caller_shape(tgt_hshape)
    if u_is_dask or v_is_dask:
        fn = _load_native_fn("schmidt_spectral_regrid_vector")
        src_pl = _native_pl(src_g)
        tgt_pl = _native_pl(tgt_g)

        def _vec_blk(ub: np.ndarray, vb: np.ndarray) -> np.ndarray:
            ub_arr = np.asarray(ub)
            vb_arr = np.asarray(vb)
            blk_lead = ub_arr.shape[: ub_arr.ndim - len(u_hshape)]
            uo_b, vo_b = _run_slabbed_pair(
                ub_arr,
                vb_arr,
                blk_lead,
                src_g.size,
                tgt_g.size,
                work_dtype,
                eff_chunk,
                num_threads,
                missing_policy,
                lambda us, vs: fn(
                    us,
                    vs,
                    src_pl,
                    tgt_pl,
                    trunc,
                    src_rstret=c1,
                    src_lon_p=lp1,
                    src_lat_p=latp1,
                    tgt_rstret=c2,
                    tgt_lon_p=lp2,
                    tgt_lat_p=latp2,
                    src_frame=str(src_frame),
                    tgt_frame=str(tgt_frame),
                ),
                in_orient=u_orient,
                out_orient=out_orient_vec,
                in_hshape=u_hshape,
                out_hshape=tgt_hshape,
            )
            return np.stack(
                [
                    uo_b.reshape(blk_lead + out_hshape_vec),
                    vo_b.reshape(blk_lead + out_hshape_vec),
                ],
                axis=0,
            )

        uo_nd, vo_nd = _map_blocks_schmidt_pair(
            u_moved,
            v_moved,
            src_hndim=len(u_hshape),
            out_cols=out_hshape_vec,
            out_dtype=work_dtype,
            eff_chunk=eff_chunk,
            blk_fn=_vec_blk,
        )
    else:
        fn = _load_native_fn("schmidt_spectral_regrid_vector")
        src_pl = _native_pl(src_g)
        tgt_pl = _native_pl(tgt_g)
        uo_end, vo_end = _run_slabbed_pair(
            u_moved,
            v_moved,
            u_lead,
            src_g.size,
            tgt_g.size,
            work_dtype,
            eff_chunk,
            num_threads,
            missing_policy,
            lambda us, vs: fn(
                us,
                vs,
                src_pl,
                tgt_pl,
                trunc,
                src_rstret=c1,
                src_lon_p=lp1,
                src_lat_p=latp1,
                tgt_rstret=c2,
                tgt_lon_p=lp2,
                tgt_lat_p=latp2,
                src_frame=str(src_frame),
                tgt_frame=str(tgt_frame),
            ),
            in_orient=u_orient,
            out_orient=out_orient_vec,
            in_hshape=u_hshape,
            out_hshape=tgt_hshape,
        )
        uo_nd = uo_end.reshape(u_lead + out_hshape_vec)
        vo_nd = vo_end.reshape(u_lead + out_hshape_vec)

    if u_da is None or v_da is None:
        return (
            _move_horizontal_from_end(uo_nd, tgt_hshape, u_axes, len(u_hshape)),
            _move_horizontal_from_end(vo_nd, tgt_hshape, v_axes, len(u_hshape)),
        )

    hist = (
        f"schmidt_spectral_regrid_vector({src_g.name}[c={c1},lon_p={lp1},lat_p={latp1}] -> "
        f"{tgt_g.name}[c={c2},lon_p={lp2},lat_p={latp2}], ntrunc={trunc}, "
        f"src_frame={src_frame}, tgt_frame={tgt_frame})"
    )
    return (
        _build_schmidt_target_da(
            uo_nd,
            template=u_da,
            orig_axes=u_axes,
            source_horizontal_ndim=len(u_hshape),
            target_grid=tgt_g,
            rstret=c2,
            lon_p=lp2,
            lat_p=latp2,
            history_msg=hist,
            preserve_horiz_coords=preserve_orient,
        ),
        _build_schmidt_target_da(
            vo_nd,
            template=v_da,
            orig_axes=v_axes,
            source_horizontal_ndim=len(u_hshape),
            target_grid=tgt_g,
            rstret=c2,
            lon_p=lp2,
            lat_p=latp2,
            history_msg=hist,
            preserve_horiz_coords=preserve_orient,
        ),
    )


__all__ = [
    "schmidt_coordinates",
    "schmidt_map_factor",
    "schmidt_rotate_winds",
    "schmidt_spectral_fit",
    "schmidt_spectral_regrid",
    "schmidt_spectral_regrid_vector",
    "schmidt_spectral_synthesis",
]
