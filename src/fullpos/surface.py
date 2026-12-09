from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Callable, Literal, overload

import numpy as np

from ._grid_utils import (
    _chunk_slices,
    _find_packed_dim,
    _horizontal_shape,
    _leading_coords,
    _move_horizontal_from_end,
    _move_horizontal_to_end,
    _packed_latitudes,
    _packed_longitudes,
)
from ._resource_budget import (
    OperatorCostProfile,
    ResourceBudget,
    resolve_slab_chunk_size,
    scoped_threads,
)
from ._xarray_compat import (
    import_xarray,
    is_dask_array,
    is_dask_xarray,
    is_dataarray,
    is_dataset,
)
from .grids import (
    GaussianGrid,
    RegularLatLonGrid,
    _gaussian_latitudes_ecmwf_ro,
    _native_pl_i32,
    _packed_latitudes_ro,
    _packed_longitudes_ro,
    _regular_latlon_axes_ro,
    _regular_longitudes_ro,
    grid_latitudes,
    grid_longitudes,
    parse_grid,
)
from .metadata import (
    append_history,
    format_regrid_history,
    preserve_source_grid_attrs,
    update_target_grid_attrs,
)


if TYPE_CHECKING:
    import xarray as xr


def _ensure_surface_grid(grid: str | GaussianGrid | RegularLatLonGrid) -> GaussianGrid | RegularLatLonGrid:
    if isinstance(grid, (GaussianGrid, RegularLatLonGrid)):
        return grid
    parsed = parse_grid(grid)
    if not isinstance(parsed, (GaussianGrid, RegularLatLonGrid)):
        raise ValueError(f"surface interpolation requires a Gaussian or RegularLatLon grid, got {parsed!r}")
    return parsed


def _masked_regrid_cost_profile(n_src: int, n_tgt: int, itemsize: int) -> OperatorCostProfile:
    return OperatorCostProfile(
        name="masked_regrid",
        fixed_table_bytes=max(int(n_tgt) * 64, int(n_src) * 8),
        scratch_bytes_per_unit=max(1, (int(n_src) + int(n_tgt)) * max(1, int(itemsize))),
        output_state_bytes=0,
        optimal_min_batch=16,
        optimal_max_batch=64,
        batch_axis_kind="level",
    )


def _dask_move_axes_to_end(
    darr: Any,
    expected_shape: tuple[int, ...],
    axis: int | tuple[int, ...],
) -> tuple[Any, tuple[int, ...], tuple[int, ...] | None, int]:
    import dask.array as dask_da

    horiz_ndim = len(expected_shape)
    axes_seq = (axis,) if isinstance(axis, int) else tuple(axis)
    axes_norm: tuple[int, ...]
    if len(axes_seq) == 1 and horiz_ndim == 2:
        ax0 = int(axes_seq[0])
        if ax0 < 0:
            ax0 += darr.ndim
        axes_norm = (ax0, ax0 + 1) if ax0 + 1 < darr.ndim else (ax0 - 1, ax0)
    else:
        axes_norm = tuple(int(a) + darr.ndim if int(a) < 0 else int(a) for a in axes_seq)
    if len(axes_norm) != horiz_ndim:
        raise ValueError(f"axis {axis!r} does not match horizontal ndim {horiz_ndim}")
    if tuple(darr.shape[a] for a in axes_norm) != expected_shape:
        raise ValueError(
            f"horizontal slice shape {tuple(darr.shape[a] for a in axes_norm)} "
            f"does not match expected {expected_shape}"
        )
    lead_axes = tuple(i for i in range(darr.ndim) if i not in axes_norm)
    perm = lead_axes + axes_norm
    if perm == tuple(range(darr.ndim)):
        return darr, darr.shape[: len(lead_axes)], None, horiz_ndim
    moved = dask_da.transpose(darr, perm)
    inv_perm = tuple(int(v) for v in np.argsort(perm))
    return moved, moved.shape[: len(lead_axes)], inv_perm, horiz_ndim


def _dask_masked_regrid_array(
    darr: Any,
    *,
    src_grid: GaussianGrid | RegularLatLonGrid,
    tgt_grid: GaussianGrid | RegularLatLonGrid,
    axis: int | tuple[int, ...],
    chunk_size: int | Literal["auto"] | None,
    missing_value: Any,
    method: str,
    shape_preserving: bool,
    source_mask: Any,
    target_mask: Any,
    average_radius: int,
    fallback_radius: int,
    missing_policy: str | None,
    nonlinear: str | None,
    budget: ResourceBudget | None,
) -> Any:
    import dask.array as dask_da

    expected_shape = _horizontal_shape(src_grid)
    target_shape = _horizontal_shape(tgt_grid)
    moved, lead_shape, inv_perm, horiz_ndim = _dask_move_axes_to_end(darr, expected_shape, axis)
    rechunk_spec = {moved.ndim - horiz_ndim + i: -1 for i in range(horiz_ndim)}
    moved_r = moved.rechunk(rechunk_spec)
    val_dtype = np.dtype(np.float32) if np.dtype(moved_r.dtype) == np.float32 else np.dtype(np.float64)
    lead_chunks = moved_r.chunks[: len(lead_shape)]
    out_chunks = lead_chunks + tuple((int(s),) for s in target_shape)

    static_src_mask = None
    mask_is_full = False
    if source_mask is not None:
        sm = np.asarray(source_mask, dtype=bool)
        if sm.shape == expected_shape:
            static_src_mask = sm.reshape((src_grid.size,))
        elif sm.shape == darr.shape:
            mask_is_full = True
            sm_moved, _, _ = _move_horizontal_to_end(sm, expected_shape, axis)
            sm_d = dask_da.from_array(sm_moved, chunks=moved_r.chunks)
        else:
            raise ValueError(
                f"source_mask shape {sm.shape} does not match source shape {expected_shape} or {darr.shape}"
            )

    drop_axis = tuple(range(len(lead_shape), moved_r.ndim))
    new_axis = tuple(range(len(lead_shape), len(lead_shape) + len(target_shape)))

    def _run_block(block: np.ndarray, m_block: np.ndarray | None = None) -> np.ndarray:
        b_lead = block.shape[: len(lead_shape)]
        b_flat = block.reshape((-1, src_grid.size))
        b_mask = m_block.reshape((-1, src_grid.size)) if m_block is not None else static_src_mask
        out_flat = masked_regrid_chunks(
            b_flat,
            source_grid=src_grid,
            target_grid=tgt_grid,
            chunk_size=chunk_size,
            missing_value=missing_value,
            method=method,
            shape_preserving=shape_preserving,
            source_mask=b_mask,
            target_mask=target_mask,
            average_radius=average_radius,
            fallback_radius=fallback_radius,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            budget=budget,
        )
        return out_flat.reshape(b_lead + target_shape)

    if mask_is_full:
        out_d = dask_da.map_blocks(
            _run_block,
            moved_r,
            sm_d,
            dtype=val_dtype,
            chunks=out_chunks,
            drop_axis=drop_axis,
            new_axis=new_axis,
        )
    else:
        out_d = dask_da.map_blocks(
            _run_block,
            moved_r,
            dtype=val_dtype,
            chunks=out_chunks,
            drop_axis=drop_axis,
            new_axis=new_axis,
        )

    if inv_perm is None:
        return out_d
    # Restore axis order when 2D->2D or 1D->1D; for 2D->1D (reduced Gaussian) place packed axis at min pos
    if len(target_shape) == horiz_ndim:
        return dask_da.transpose(out_d, inv_perm)
    axes_seq = (axis,) if isinstance(axis, int) else tuple(axis)
    pos = min(int(a) + darr.ndim if int(a) < 0 else int(a) for a in axes_seq)
    return dask_da.moveaxis(out_d, -1, pos)


@overload
def masked_regrid_values(
    values: xr.DataArray,
    *,
    source_grid: str | GaussianGrid | RegularLatLonGrid,
    target_grid: str | GaussianGrid | RegularLatLonGrid,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_value: Any = None,
    method: str = "bilinear",
    shape_preserving: bool = False,
    source_mask: Any = None,
    target_mask: Any = None,
    average_radius: int = 1,
    fallback_radius: int = 0,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    budget: ResourceBudget | None = None,
) -> xr.DataArray: ...


@overload
def masked_regrid_values(
    values: xr.Dataset,
    *,
    source_grid: str | GaussianGrid | RegularLatLonGrid,
    target_grid: str | GaussianGrid | RegularLatLonGrid,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_value: Any = None,
    method: str = "bilinear",
    shape_preserving: bool = False,
    source_mask: Any = None,
    target_mask: Any = None,
    average_radius: int = 1,
    fallback_radius: int = 0,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    budget: ResourceBudget | None = None,
) -> xr.Dataset: ...


@overload
def masked_regrid_values(
    values: np.ndarray,
    *,
    source_grid: str | GaussianGrid | RegularLatLonGrid,
    target_grid: str | GaussianGrid | RegularLatLonGrid,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_value: Any = None,
    method: str = "bilinear",
    shape_preserving: bool = False,
    source_mask: Any = None,
    target_mask: Any = None,
    average_radius: int = 1,
    fallback_radius: int = 0,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    budget: ResourceBudget | None = None,
) -> np.ndarray: ...


def masked_regrid_values(
    values: Any,
    *,
    source_grid: str | GaussianGrid | RegularLatLonGrid,
    target_grid: str | GaussianGrid | RegularLatLonGrid,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_value: Any = None,
    method: str = "bilinear",
    shape_preserving: bool = False,
    source_mask: Any = None,
    target_mask: Any = None,
    average_radius: int = 1,
    fallback_radius: int = 0,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    budget: ResourceBudget | None = None,
) -> Any:
    """Regrid NumPy-like values with native Pure-Rust OpenIFS CY49R1 mask-aware interpolation.

    Uses ``SUHOWLSM``/``FPINT4X`` (for ``bilinear``), ``SUHOWLSM`` 12-point (for
    ``quadratic12``), or ``FPAVG``/``FPNEAR`` (for ``average``/``nearest``) with
    native ``NaN``/``missing_value``/boolean-mask awareness, ``SLEXTPOL`` polar
    interpolation, and optional nearest-valid ``fallback_radius``.
    """
    src_grid = _ensure_surface_grid(source_grid)
    tgt_grid = _ensure_surface_grid(target_grid)
    if is_dask_array(values):
        return _dask_masked_regrid_array(
            values,
            src_grid=src_grid,
            tgt_grid=tgt_grid,
            axis=axis,
            chunk_size=chunk_size,
            missing_value=missing_value,
            method=method,
            shape_preserving=shape_preserving,
            source_mask=source_mask,
            target_mask=target_mask,
            average_radius=average_radius,
            fallback_radius=fallback_radius,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            budget=budget,
        )
    arr = np.asarray(values)
    expected_shape = _horizontal_shape(src_grid)
    horizontal_ndim = len(expected_shape)
    moved, leading_shape, original_axes = _move_horizontal_to_end(arr, expected_shape, axis)
    flat = moved.reshape((-1, src_grid.size))

    flat_src_mask: np.ndarray[Any, Any] | None = None
    if source_mask is not None:
        sm = np.asarray(source_mask, dtype=bool)
        if sm.shape == expected_shape:
            flat_src_mask = sm.reshape((src_grid.size,))
        elif sm.shape == arr.shape:
            sm_moved, _, _ = _move_horizontal_to_end(sm, expected_shape, axis)
            flat_src_mask = sm_moved.reshape((-1, src_grid.size))
        else:
            raise ValueError(
                f"source_mask shape {sm.shape} does not match source shape {expected_shape} or {arr.shape}"
            )

    out = masked_regrid_chunks(
        flat,
        source_grid=src_grid,
        target_grid=tgt_grid,
        chunk_size=chunk_size,
        missing_value=missing_value,
        method=method,
        shape_preserving=shape_preserving,
        source_mask=flat_src_mask,
        target_mask=target_mask,
        average_radius=average_radius,
        fallback_radius=fallback_radius,
        missing_policy=missing_policy,
        nonlinear=nonlinear,
        budget=budget,
    )
    target_shape = _horizontal_shape(tgt_grid)
    result = out.reshape(leading_shape + target_shape)
    if original_axes is None:
        return result
    return _move_horizontal_from_end(result, target_shape, original_axes, horizontal_ndim)


def masked_regrid_data_array(
    obj: xr.DataArray,
    *,
    source_grid: str | GaussianGrid | RegularLatLonGrid,
    target_grid: str | GaussianGrid | RegularLatLonGrid,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_value=None,
    keep_attrs: bool = True,
    method: str = "bilinear",
    shape_preserving: bool = False,
    source_mask=None,
    target_mask=None,
    average_radius: int = 1,
    fallback_radius: int = 0,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    budget: ResourceBudget | None = None,
) -> xr.DataArray:
    """Regrid an xarray DataArray with native Pure-Rust OpenIFS mask-aware interpolation."""
    src_grid = _ensure_surface_grid(source_grid)
    tgt_grid = _ensure_surface_grid(target_grid)
    if isinstance(src_grid, GaussianGrid) and src_grid.is_reduced:
        horizontal_dims: tuple[str, ...] = (_find_packed_dim(obj, src_grid),)
        leading_dims = [str(dim) for dim in obj.dims if dim not in horizontal_dims]
    else:
        horizontal_dims = ("latitude", "longitude")
        leading_dims = [str(dim) for dim in obj.dims if dim not in horizontal_dims]
        if "latitude" not in obj.dims or "longitude" not in obj.dims:
            raise ValueError("regular input must have latitude and longitude dims")

    target_dims = (*leading_dims, *horizontal_dims)
    transposed = obj if obj.dims == target_dims else obj.transpose(*target_dims)
    leading_shape = transposed.shape[: len(leading_dims)]

    if is_dask_xarray(transposed):
        sm_raw = source_mask.values if is_dataarray(source_mask) else source_mask
        if sm_raw is not None:
            sm_arr = np.asarray(sm_raw, dtype=bool)
            if sm_arr.shape != _horizontal_shape(src_grid) and sm_arr.size == src_grid.size:
                sm_raw = sm_arr.reshape(_horizontal_shape(src_grid))
        stacked: Any = _dask_masked_regrid_array(
            transposed.data,
            src_grid=src_grid,
            tgt_grid=tgt_grid,
            axis=tuple(range(-len(horizontal_dims), 0)),
            chunk_size=chunk_size,
            missing_value=missing_value,
            method=method,
            shape_preserving=shape_preserving,
            source_mask=sm_raw,
            target_mask=target_mask,
            average_radius=average_radius,
            fallback_radius=fallback_radius,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            budget=budget,
        )
    else:
        raw_vals = np.asarray(transposed.values)
        if not raw_vals.flags.c_contiguous:
            val_dtype = np.float32 if raw_vals.dtype == np.float32 else np.float64
            raw_vals = np.ascontiguousarray(raw_vals, dtype=val_dtype)
        flat = raw_vals.reshape((-1, src_grid.size))

        flat_src_mask: np.ndarray[Any, Any] | None = None
        if source_mask is not None:
            sm = np.asarray(source_mask.values if is_dataarray(source_mask) else source_mask, dtype=bool)
            if sm.size == src_grid.size:
                flat_src_mask = sm.reshape((src_grid.size,))
            elif sm.size == flat.size:
                flat_src_mask = sm.reshape(flat.shape)
            else:
                raise ValueError("source_mask size does not match source horizontal or full shape")

        out = masked_regrid_chunks(
            flat,
            source_grid=src_grid,
            target_grid=tgt_grid,
            chunk_size=chunk_size,
            missing_value=missing_value,
            method=method,
            shape_preserving=shape_preserving,
            source_mask=flat_src_mask,
            target_mask=target_mask,
            average_radius=average_radius,
            fallback_radius=fallback_radius,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            budget=budget,
        )
        target_shape = _horizontal_shape(tgt_grid)
        stacked = out.reshape(leading_shape + target_shape)

    if isinstance(tgt_grid, GaussianGrid) and tgt_grid.is_reduced:
        dims: tuple[str, ...] = tuple(leading_dims) + ("values",)
        coords = _leading_coords(obj, leading_dims)
        coords["values"] = np.arange(tgt_grid.size)
        coords["latitude"] = ("values", _packed_latitudes(tgt_grid))
        coords["longitude"] = ("values", _packed_longitudes(tgt_grid))
    else:
        dims = tuple(leading_dims) + ("latitude", "longitude")
        coords = _leading_coords(obj, leading_dims)
        coords["latitude"] = grid_latitudes(tgt_grid)
        coords["longitude"] = grid_longitudes(tgt_grid)

    xr = import_xarray()
    return xr.DataArray(
        stacked,
        dims=dims,
        coords=coords,
        name=obj.name,
        attrs=_output_attrs(
            obj.attrs,
            src_grid,
            tgt_grid,
            keep_attrs=keep_attrs,
            method="masked",
            chunk_size=chunk_size,
        ),
    )


def masked_regrid_chunks(
    values: np.ndarray,
    *,
    source_grid: str | GaussianGrid | RegularLatLonGrid,
    target_grid: str | GaussianGrid | RegularLatLonGrid,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_value=None,
    method: str = "bilinear",
    shape_preserving: bool = False,
    source_mask=None,
    target_mask=None,
    average_radius: int = 1,
    fallback_radius: int = 0,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    budget: ResourceBudget | None = None,
) -> np.ndarray:
    """Chunk a flattened field batch for native Pure-Rust masked horizontal interpolation."""
    from .interpolation._policy import normalize_nonlinear_policy

    resolved_missing_mode = normalize_nonlinear_policy(
        nonlinear=nonlinear,
        missing_policy=missing_policy,
        default="missing_if_all_missing",
    )
    src_grid = _ensure_surface_grid(source_grid)
    tgt_grid = _ensure_surface_grid(target_grid)
    arr = np.asarray(values)
    if arr.ndim != 2:
        raise ValueError("chunked values must have shape (nfield, npoints)")
    if arr.shape[1] != src_grid.size:
        raise ValueError(f"batch fields have {arr.shape[1]} points, expected {src_grid.size}")
    if arr.shape[0] == 0:
        raise ValueError("cannot regrid an empty field batch")

    val_dtype = np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)
    from .interpolation.kernels import (
        _horizontal_masked_regular_kernel_batch_prepared,
        _normalize_any_method,
        _prepare_regular_source_meta,
    )

    normalized_method = _normalize_any_method(method)
    normalized_raw = str(method).lower().replace("-", "_")
    monotonic = bool(
        shape_preserving
        or normalized_raw in {"fpint12_monotonic", "monotonic", "monotonic12", "quadratic12_monotonic"}
    )
    if monotonic and normalized_method != "quadratic12":
        raise ValueError("monotonic=True is only supported with method='quadratic12'")
    kslwide = int(average_radius)

    if src_grid.is_reduced:
        nloen_i32 = _native_pl_i32(src_grid)
        src_lats_rad = np.ascontiguousarray(
            np.deg2rad(_gaussian_latitudes_ecmwf_ro(src_grid.nlat)), dtype=np.float64
        )
        flip_lat = flip_lon = drop_seam = False
        lon0 = 0.0
        nsrc_n = src_grid.size
    else:
        if isinstance(src_grid, RegularLatLonGrid):
            src_lats_deg, src_lons_deg = _regular_latlon_axes_ro(src_grid)
        else:
            src_lats_deg = _gaussian_latitudes_ecmwf_ro(src_grid.nlat)
            src_lons_deg = _regular_longitudes_ro(src_grid.work_nlon)
        flip_lat, flip_lon, drop_seam, src_lats_rad, lon0, nloen_i32, nlat_n, nlon_n = (
            _prepare_regular_source_meta(src_lats_deg, src_lons_deg)
        )
        nsrc_n = nlat_n * nlon_n

    nextafter_lon = normalized_method in {"nearest", "average"}
    tgt_shape: tuple[int, ...]
    if tgt_grid.is_reduced:
        assert isinstance(tgt_grid, GaussianGrid)
        tgt_lats_deg = _packed_latitudes_ro(tgt_grid)
        tgt_lons_deg = _packed_longitudes_ro(tgt_grid)
        eff_tgt_lons = np.mod(tgt_lons_deg - lon0, 360.0) if lon0 != 0.0 else tgt_lons_deg
        if nextafter_lon:
            eff_tgt_lons = np.nextafter(eff_tgt_lons, np.inf)
        flat_tgt_lats_rad = np.ascontiguousarray(np.deg2rad(tgt_lats_deg), dtype=np.float64)
        flat_tgt_lons_rad = np.ascontiguousarray(np.deg2rad(eff_tgt_lons), dtype=np.float64)
        tgt_shape = (tgt_grid.size,)
    else:
        if isinstance(tgt_grid, RegularLatLonGrid):
            tlat_1d, tlon_1d = _regular_latlon_axes_ro(tgt_grid)
        else:
            tlat_1d = _gaussian_latitudes_ecmwf_ro(tgt_grid.nlat)
            tlon_1d = _regular_longitudes_ro(tgt_grid.work_nlon)
        eff_tlon_1d = np.mod(tlon_1d - lon0, 360.0) if lon0 != 0.0 else tlon_1d
        if nextafter_lon:
            eff_tlon_1d = np.nextafter(eff_tlon_1d, np.inf)
        flat_tgt_lats_rad = np.repeat(np.deg2rad(tlat_1d), tlon_1d.size)
        flat_tgt_lons_rad = np.tile(np.deg2rad(eff_tlon_1d), tlat_1d.size)
        tgt_shape = (tgt_grid.nlat, tgt_grid.work_nlon)

    flat_tgt_mask = None
    if target_mask is not None:
        raw_tm = target_mask.values if is_dataarray(target_mask) else target_mask
        tgt_mask_arr = np.asarray(raw_tm, dtype=bool).reshape(tgt_shape)
        flat_tgt_mask = np.ascontiguousarray(tgt_mask_arr.reshape(-1), dtype=bool)

    src_mask_arr = None if source_mask is None else np.asarray(source_mask, dtype=bool)
    per_field_mask = src_mask_arr is not None and src_mask_arr.ndim == 2
    flat_static_mask: np.ndarray | None = None
    if src_mask_arr is not None and not per_field_mask:
        if not src_grid.is_reduced and (flip_lat or flip_lon or drop_seam):
            m = src_mask_arr.reshape((src_grid.nlat, src_grid.work_nlon))
            if flip_lat:
                m = m[::-1, :]
            if flip_lon:
                m = m[:, ::-1]
            if drop_seam:
                m = m[:, :-1]
            flat_static_mask = np.ascontiguousarray(m, dtype=bool).reshape(-1)
        else:
            flat_static_mask = np.ascontiguousarray(src_mask_arr, dtype=bool).reshape(-1)

    eff_chunk_size = resolve_slab_chunk_size(
        arr.shape[0],
        src_grid.size,
        val_dtype.itemsize,
        chunk_size=chunk_size,
        budget=budget,
        operator=_masked_regrid_cost_profile(src_grid.size, math.prod(tgt_shape), val_dtype.itemsize),
    )
    slices = list(_chunk_slices(arr.shape[0], eff_chunk_size))
    single_chunk = len(slices) == 1
    out_all: np.ndarray | None = None if single_chunk else np.empty((arr.shape[0],) + tgt_shape, dtype=val_dtype)
    with scoped_threads(budget.num_threads if budget is not None else None):
        for start, stop in slices:
            block_mask: np.ndarray | None
            chunk_view = arr[start:stop]
            if not src_grid.is_reduced and (flip_lat or flip_lon or drop_seam):
                reg = chunk_view.reshape((stop - start, src_grid.nlat, src_grid.work_nlon))
                if flip_lat:
                    reg = reg[:, ::-1, :]
                if flip_lon:
                    reg = reg[:, :, ::-1]
                if drop_seam:
                    reg = reg[:, :, :-1]
                block_in = np.ascontiguousarray(reg, dtype=val_dtype).reshape((stop - start, nsrc_n))
                if per_field_mask:
                    assert src_mask_arr is not None
                    mreg = src_mask_arr[start:stop].reshape(
                        (stop - start, src_grid.nlat, src_grid.work_nlon)
                    )
                    if flip_lat:
                        mreg = mreg[:, ::-1, :]
                    if flip_lon:
                        mreg = mreg[:, :, ::-1]
                    if drop_seam:
                        mreg = mreg[:, :, :-1]
                    block_mask = np.ascontiguousarray(mreg, dtype=bool).reshape(
                        (stop - start, nsrc_n)
                    )
                else:
                    block_mask = flat_static_mask
            else:
                block_in = (
                    chunk_view
                    if (chunk_view.dtype == val_dtype and chunk_view.flags.c_contiguous)
                    else np.ascontiguousarray(chunk_view, dtype=val_dtype)
                )
                if per_field_mask:
                    assert src_mask_arr is not None
                    block_mask = np.ascontiguousarray(src_mask_arr[start:stop], dtype=bool)
                else:
                    block_mask = flat_static_mask

            chunk_out = _horizontal_masked_regular_kernel_batch_prepared(
                block_in,
                nloen_i32,
                src_lats_rad,
                flat_tgt_lats_rad,
                flat_tgt_lons_rad,
                tgt_shape,
                normalized_method=normalized_method,
                monotonic=monotonic,
                kslwide=kslwide,
                flat_src_mask=block_mask,
                flat_tgt_mask=flat_tgt_mask,
                missing_value=missing_value,
                fallback_radius=int(fallback_radius),
                fill_value=float("nan"),
                missing_mode=resolved_missing_mode,
            )
            if single_chunk:
                return chunk_out
            assert out_all is not None
            out_all[start:stop] = chunk_out

    assert out_all is not None
    return out_all


def _output_attrs(
    attrs,
    source_grid: GaussianGrid | RegularLatLonGrid,
    target_grid: GaussianGrid | RegularLatLonGrid,
    *,
    keep_attrs: bool,
    method: str,
    chunk_size: int | Literal["auto"] | None,
) -> dict:
    out = dict(attrs) if keep_attrs else {}
    if isinstance(source_grid, GaussianGrid):
        out = preserve_source_grid_attrs(out, source_grid)
    out = update_target_grid_attrs(out, target_grid)
    out["fullpos_regrid_method"] = method
    out = append_history(
        out,
        format_regrid_history(
            source_grid=source_grid,
            target_grid=target_grid,
            method=method,
            chunk_size=chunk_size,
        ),
    )
    return out


def _as_raw_or_dask(val: Any) -> Any:
    if val is None:
        return None
    if is_dataarray(val):
        return val.data if is_dask_xarray(val) else np.asarray(val.values)
    return val if is_dask_array(val) else np.asarray(val)


def _wrap_like_xarray(arr: Any, template, name: str | None = None):
    if is_dataarray(template):
        xr = import_xarray()
        return xr.DataArray(
            arr,
            dims=template.dims,
            coords=template.coords,
            name=name or template.name,
            attrs=dict(template.attrs),
        )
    return arr


def _surface_pointwise_slab_run(
    arr: np.ndarray,
    *,
    op_name: str,
    scratch_mult: int,
    fn: Callable[[np.ndarray], np.ndarray],
    chunk_size: int | Literal["auto"] | None,
    budget: ResourceBudget | None,
) -> np.ndarray:
    if arr.ndim < 2 or arr.shape[0] <= 1:
        with scoped_threads(budget.num_threads if budget is not None else None):
            return fn(arr)
    n_units = int(arr.shape[0])
    cols = max(1, math.prod(arr.shape[1:]))
    op = OperatorCostProfile(
        name=op_name,
        fixed_table_bytes=0,
        scratch_bytes_per_unit=cols * arr.dtype.itemsize * max(1, scratch_mult),
        output_state_bytes=0,
        optimal_min_batch=16,
        optimal_max_batch=64,
        batch_axis_kind="level",
    )
    slab_k = resolve_slab_chunk_size(
        n_units,
        cols,
        arr.dtype.itemsize,
        chunk_size=chunk_size,
        budget=budget,
        operator=op,
    )
    with scoped_threads(budget.num_threads if budget is not None else None):
        if slab_k >= n_units:
            return fn(arr)
        out: np.ndarray | None = None
        for start, stop in _chunk_slices(n_units, slab_k):
            part = fn(arr[start:stop])
            if out is None:
                out = np.empty((n_units,) + part.shape[1:], dtype=part.dtype)
            out[start:stop] = part
        assert out is not None
        return out


def _dask_map_aligned_arrays(
    arrays: list[Any],
    fn: Callable[..., np.ndarray],
    *,
    out_dtype: np.dtype[Any],
) -> Any:
    import dask.array as dask_da

    d_primary = next(a for a in arrays if is_dask_array(a))
    aligned = [
        a.rechunk(d_primary.chunks) if is_dask_array(a) else dask_da.from_array(a, chunks=d_primary.chunks)
        for a in arrays
    ]
    return dask_da.map_blocks(fn, *aligned, dtype=out_dtype, chunks=d_primary.chunks)


def correct_surface_orography(
    source_orography,
    target_orography,
    *,
    sp=None,
    t2m=None,
    ts=None,
    q2m=None,
    rh2m=None,
    lapse_rate: float = -0.0065,
    orography_is_geopotential: bool = True,
    water_only: bool = False,
    clip_humidity: bool = True,
    rh_percent: bool = False,
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
):
    """Apply OpenIFS CY49R1 surface/screen-level orography-difference corrections.

    Adjusts any supplied combination of ``sp`` (hydrostatic surface pressure),
    ``t2m`` / ``ts`` (lapse-rate adjustment ``RDTDZ1 * delta_z``), and ``q2m`` / ``rh2m``
    (RH-preserving moisture adjustment under ``FOEEWM`` saturation cap).

    Accepts NumPy arrays or xarray DataArrays (returns matching array/DataArray entries
    in a ``dict``; exact identity when ``target_orography == source_orography``).
    """
    from .interpolation.kernels import correct_surface_orography_kernel

    src_o = _as_raw_or_dask(source_orography)
    tgt_o = _as_raw_or_dask(target_orography)
    opt_inputs = {"sp": sp, "t2m": t2m, "ts": ts, "q2m": q2m, "rh2m": rh2m}
    opt_raw = {k: _as_raw_or_dask(v) for k, v in opt_inputs.items()}
    active_keys = [k for k, v in opt_raw.items() if v is not None]
    templates = {"sp": sp, "t2m": t2m, "ts": ts, "q2m": q2m, "rh2m": rh2m}

    if is_dask_array(src_o) or is_dask_array(tgt_o) or any(is_dask_array(opt_raw[k]) for k in active_keys):
        import dask.array as dask_da

        if not active_keys:
            return {}
        d_first = next(a for a in [src_o, tgt_o, *(opt_raw[k] for k in active_keys)] if is_dask_array(a))
        target_chunks = d_first.chunks
        d_src_o = src_o if is_dask_array(src_o) else dask_da.from_array(src_o, chunks=target_chunks)
        d_tgt_o = tgt_o if is_dask_array(tgt_o) else dask_da.from_array(tgt_o, chunks=target_chunks)
        d_opts = [
            opt_raw[k].rechunk(target_chunks)
            if is_dask_array(opt_raw[k])
            else dask_da.from_array(opt_raw[k], chunks=target_chunks)
            for k in active_keys
        ]
        # Note: d_src_o and d_tgt_o may be 2D while fields are 3D/4D; broadcast/align via map_blocks per output key
        if d_src_o.ndim != d_opts[0].ndim:
            d_src_o = dask_da.broadcast_to(d_src_o, d_opts[0].shape).rechunk(target_chunks)
        else:
            d_src_o = d_src_o.rechunk(target_chunks)
        if d_tgt_o.ndim != d_opts[0].ndim:
            d_tgt_o = dask_da.broadcast_to(d_tgt_o, d_opts[0].shape).rechunk(target_chunks)
        else:
            d_tgt_o = d_tgt_o.rechunk(target_chunks)

        def _blk_stack(b_so: np.ndarray, b_to: np.ndarray, *b_opts: np.ndarray) -> np.ndarray:
            kw: dict[str, Any] = {k: b_opts[i] for i, k in enumerate(active_keys)}
            res = correct_surface_orography_kernel(
                b_so,
                b_to,
                lapse_rate=lapse_rate,
                orography_is_geopotential=orography_is_geopotential,
                water_only=water_only,
                clip_humidity=clip_humidity,
                rh_percent=rh_percent,
                **kw,
            )
            return np.stack([res[k] for k in active_keys], axis=0)

        sample_dtype = np.dtype(np.float32) if np.dtype(d_opts[0].dtype) == np.float32 else np.dtype(np.float64)
        stacked = dask_da.map_blocks(
            _blk_stack,
            d_src_o,
            d_tgt_o,
            *d_opts,
            dtype=sample_dtype,
            chunks=((len(active_keys),), *target_chunks),
            new_axis=0,
        )
        return {
            k: _wrap_like_xarray(stacked[i], templates.get(k), name=k)
            for i, k in enumerate(active_keys)
        }

    with scoped_threads(budget.num_threads if budget is not None else None):
        lead_shape = opt_raw[active_keys[0]].shape if active_keys else src_o.shape
        if active_keys and len(lead_shape) >= 2 and lead_shape[0] > 1:
            n_units = int(lead_shape[0])
            cols = max(1, math.prod(lead_shape[1:]))
            op = OperatorCostProfile(
                name="correct_surface_orography",
                fixed_table_bytes=0,
                scratch_bytes_per_unit=cols * 8 * max(2, len(active_keys)),
                output_state_bytes=0,
                optimal_min_batch=16,
                optimal_max_batch=64,
                batch_axis_kind="level",
            )
            slab_k = resolve_slab_chunk_size(
                n_units, cols, 8, chunk_size=chunk_size, budget=budget, operator=op
            )
            if slab_k < n_units:
                raw_out: dict[str, np.ndarray] = {}
                for start, stop in _chunk_slices(n_units, slab_k):
                    so_s = src_o[start:stop] if src_o.shape == lead_shape else src_o
                    to_s = tgt_o[start:stop] if tgt_o.shape == lead_shape else tgt_o
                    kw_s = {
                        k: (opt_raw[k][start:stop] if opt_raw[k].shape == lead_shape else opt_raw[k])
                        for k in active_keys
                    }
                    part = correct_surface_orography_kernel(
                        so_s,
                        to_s,
                        lapse_rate=lapse_rate,
                        orography_is_geopotential=orography_is_geopotential,
                        water_only=water_only,
                        clip_humidity=clip_humidity,
                        rh_percent=rh_percent,
                        **kw_s,
                    )
                    for k, arr_p in part.items():
                        if k not in raw_out:
                            raw_out[k] = np.empty((n_units,) + arr_p.shape[1:], dtype=arr_p.dtype)
                        raw_out[k][start:stop] = arr_p
                return {k: _wrap_like_xarray(v, templates.get(k), name=k) for k, v in raw_out.items()}

        raw = correct_surface_orography_kernel(
            src_o,
            tgt_o,
            sp=opt_raw["sp"],
            t2m=opt_raw["t2m"],
            ts=opt_raw["ts"],
            q2m=opt_raw["q2m"],
            rh2m=opt_raw["rh2m"],
            lapse_rate=lapse_rate,
            orography_is_geopotential=orography_is_geopotential,
            water_only=water_only,
            clip_humidity=clip_humidity,
            rh_percent=rh_percent,
        )
        return {k: _wrap_like_xarray(v, templates.get(k), name=k) for k, v in raw.items()}


def clip_physical_fields(
    fields,
    field_kind: str | None = None,
    *,
    lsm=None,
    surface_temperature=None,
    min_val: float | None = None,
    max_val: float | None = None,
    sea_val: float | None = None,
    threshold: float | None = None,
    field_kinds: dict[str, str] | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
):
    """Apply authentic OpenIFS CY49R1 physical bounds & land/sea consistency clipping.

    Supports:
    - Single NumPy array or ``xarray.DataArray`` with ``field_kind`` (e.g. ``"q"``,
      ``"rh"``, ``"cloud_fraction"``, ``"snow"``, ``"albedo"``, ``"soil_moisture"``,
      ``"lsm"``, ``"tke"``, ``"custom"``);
    - Mapping ``dict[str, array]`` or ``xarray.Dataset`` where each variable name (or
      explicit ``field_kinds[name]``) selects its physical clipping rule.
    """
    from .interpolation.kernels import clip_physical_field_kernel

    lsm_arr = _as_raw_or_dask(lsm)
    ts_arr = _as_raw_or_dask(surface_temperature)

    def _clip_one(val: Any, kind: str, template: Any) -> Any:
        raw = _as_raw_or_dask(val)
        if is_dask_array(raw) or is_dask_array(lsm_arr) or is_dask_array(ts_arr):
            arrays: list[Any] = [raw]
            has_lsm = lsm_arr is not None
            has_ts = ts_arr is not None
            if has_lsm:
                arrays.append(lsm_arr)
            if has_ts:
                arrays.append(ts_arr)

            def _blk(b_val: np.ndarray, *aux: np.ndarray) -> np.ndarray:
                idx = 0
                b_lsm = aux[idx] if has_lsm else None
                if has_lsm:
                    idx += 1
                b_ts = aux[idx] if has_ts else None
                return clip_physical_field_kernel(
                    b_val,
                    kind,
                    lsm=b_lsm,
                    surface_temperature=b_ts,
                    min_val=min_val,
                    max_val=max_val,
                    sea_val=sea_val,
                    threshold=threshold,
                )

            out_d = _dask_map_aligned_arrays(arrays, _blk, out_dtype=np.dtype(raw.dtype))
            return _wrap_like_xarray(out_d, template)

        def _run_np(chunk_arr: np.ndarray) -> np.ndarray:
            return clip_physical_field_kernel(
                chunk_arr,
                kind,
                lsm=lsm_arr if (lsm_arr is None or lsm_arr.shape != raw.shape) else lsm_arr[: chunk_arr.shape[0]],
                surface_temperature=ts_arr if (ts_arr is None or ts_arr.shape != raw.shape) else ts_arr[: chunk_arr.shape[0]],
                min_val=min_val,
                max_val=max_val,
                sea_val=sea_val,
                threshold=threshold,
            )

        if (lsm_arr is None or lsm_arr.shape != raw.shape) and (ts_arr is None or ts_arr.shape != raw.shape):
            clipped = _surface_pointwise_slab_run(
                raw,
                op_name="clip_physical_fields",
                scratch_mult=2,
                fn=_run_np,
                chunk_size=chunk_size,
                budget=budget,
            )
        else:
            with scoped_threads(budget.num_threads if budget is not None else None):
                clipped = clip_physical_field_kernel(
                    raw,
                    kind,
                    lsm=lsm_arr,
                    surface_temperature=ts_arr,
                    min_val=min_val,
                    max_val=max_val,
                    sea_val=sea_val,
                    threshold=threshold,
                )
        return _wrap_like_xarray(clipped, template)

    if is_dataset(fields):
        xr = import_xarray()
        out_ds = xr.Dataset(attrs=dict(fields.attrs))
        for name, da in fields.data_vars.items():
            kind = (field_kinds or {}).get(str(name), field_kind or str(name))
            out_ds[name] = _clip_one(da, kind, da)
        return out_ds

    if isinstance(fields, dict):
        out_dict = {}
        for name, val in fields.items():
            kind = (field_kinds or {}).get(str(name), field_kind or str(name))
            out_dict[name] = _clip_one(val, kind, val)
        return out_dict

    if field_kind is None:
        if is_dataarray(fields) and fields.name:
            field_kind = str(fields.name)
        else:
            raise ValueError("field_kind is required when clipping a single array")
    return _clip_one(fields, field_kind, fields)


def diagnose_surface_achmt(
    t_low,
    q_low,
    u_low,
    v_low,
    ts,
    qs,
    z0m,
    z0h,
    *,
    z_low=None,
    p_surf=None,
    screen_height_t: float = 2.0,
    screen_height_u: float = 10.0,
    default_z_low: float = 10.0,
    default_p_surf: float = 101325.0,
    water_only: bool = False,
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
):
    """Diagnose screen-level 2 m (``t2m``, ``q2m``, ``rh2m``) and 10 m (``u10m``, ``v10m``,
    ``wind_speed_10m``) fields via OpenIFS ``FPACHMT`` Monin–Obukhov surface-layer similarity.

    Accepts NumPy arrays or xarray DataArrays (returning a ``dict`` of arrays or an
    ``xarray.Dataset`` when ``t_low`` is an ``xarray.DataArray``).
    """
    from .interpolation.kernels import diagnose_surface_achmt_kernel

    inputs = [
        _as_raw_or_dask(x)
        for x in (t_low, q_low, u_low, v_low, ts, qs, z0m, z0h, z_low, p_surf)
    ]
    out_names = ("t2m", "q2m", "rh2m", "u10m", "v10m", "wind_speed_10m")

    if any(is_dask_array(a) for a in inputs if a is not None):
        import dask.array as dask_da

        primary = inputs[0]
        d_primary = primary if is_dask_array(primary) else next(a for a in inputs if is_dask_array(a))
        target_chunks = d_primary.chunks
        active_pos = [i for i, a in enumerate(inputs) if a is not None]
        d_aligned = [
            inputs[i].rechunk(target_chunks)
            if is_dask_array(inputs[i])
            else dask_da.from_array(inputs[i], chunks=target_chunks)
            for i in active_pos
        ]

        def _blk_achmt(*blocks: np.ndarray) -> np.ndarray:
            full: list[np.ndarray | None] = [None] * 10
            for idx, b in zip(active_pos, blocks):
                full[idx] = b
            res = diagnose_surface_achmt_kernel(
                full[0],
                full[1],
                full[2],
                full[3],
                full[4],
                full[5],
                full[6],
                full[7],
                z_low=full[8],
                p_surf=full[9],
                screen_height_t=screen_height_t,
                screen_height_u=screen_height_u,
                default_z_low=default_z_low,
                default_p_surf=default_p_surf,
                water_only=water_only,
            )
            return np.stack([res[k] for k in out_names], axis=0)

        out_dtype = np.dtype(np.float32) if np.dtype(d_primary.dtype) == np.float32 else np.dtype(np.float64)
        stacked = dask_da.map_blocks(
            _blk_achmt,
            *d_aligned,
            dtype=out_dtype,
            chunks=((len(out_names),), *target_chunks),
            new_axis=0,
        )
        raw = {k: stacked[i] for i, k in enumerate(out_names)}
    else:
        with scoped_threads(budget.num_threads if budget is not None else None):
            t_arr = inputs[0]
            if t_arr.ndim >= 2 and t_arr.shape[0] > 1:
                n_units = int(t_arr.shape[0])
                cols = max(1, math.prod(t_arr.shape[1:]))
                op = OperatorCostProfile(
                    name="diagnose_surface_achmt",
                    fixed_table_bytes=0,
                    scratch_bytes_per_unit=cols * t_arr.dtype.itemsize * 14,
                    output_state_bytes=0,
                    optimal_min_batch=16,
                    optimal_max_batch=64,
                    batch_axis_kind="level",
                )
                slab_k = resolve_slab_chunk_size(
                    n_units, cols, t_arr.dtype.itemsize, chunk_size=chunk_size, budget=budget, operator=op
                )
                if slab_k < n_units:
                    raw = {}
                    for start, stop in _chunk_slices(n_units, slab_k):
                        s_in = [
                            (a[start:stop] if a is not None and a.shape == t_arr.shape else a)
                            for a in inputs
                        ]
                        part = diagnose_surface_achmt_kernel(
                            s_in[0],
                            s_in[1],
                            s_in[2],
                            s_in[3],
                            s_in[4],
                            s_in[5],
                            s_in[6],
                            s_in[7],
                            z_low=s_in[8],
                            p_surf=s_in[9],
                            screen_height_t=screen_height_t,
                            screen_height_u=screen_height_u,
                            default_z_low=default_z_low,
                            default_p_surf=default_p_surf,
                            water_only=water_only,
                        )
                        for k, arr_p in part.items():
                            if k not in raw:
                                raw[k] = np.empty((n_units,) + arr_p.shape[1:], dtype=arr_p.dtype)
                            raw[k][start:stop] = arr_p
                else:
                    raw = diagnose_surface_achmt_kernel(
                        inputs[0],
                        inputs[1],
                        inputs[2],
                        inputs[3],
                        inputs[4],
                        inputs[5],
                        inputs[6],
                        inputs[7],
                        z_low=inputs[8],
                        p_surf=inputs[9],
                        screen_height_t=screen_height_t,
                        screen_height_u=screen_height_u,
                        default_z_low=default_z_low,
                        default_p_surf=default_p_surf,
                        water_only=water_only,
                    )
            else:
                raw = diagnose_surface_achmt_kernel(
                    inputs[0],
                    inputs[1],
                    inputs[2],
                    inputs[3],
                    inputs[4],
                    inputs[5],
                    inputs[6],
                    inputs[7],
                    z_low=inputs[8],
                    p_surf=inputs[9],
                    screen_height_t=screen_height_t,
                    screen_height_u=screen_height_u,
                    default_z_low=default_z_low,
                    default_p_surf=default_p_surf,
                    water_only=water_only,
                )

    if is_dataarray(t_low):
        xr = import_xarray()
        return xr.Dataset(
            {
                name: xr.DataArray(arr, dims=t_low.dims, coords=t_low.coords, name=name)
                for name, arr in raw.items()
            }
        )
    return raw


def _run_modify_precip_slabbed(
    arr: np.ndarray,
    *,
    tail_shape: tuple[int, ...],
    lead_shape: tuple[int, ...],
    pl_arr: np.ndarray | None,
    chunk_size: int | Literal["auto"] | None,
    budget: ResourceBudget | None,
) -> np.ndarray:
    from . import _ectrans

    work_dtype = np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)
    arr_c = (
        arr
        if (arr.dtype == work_dtype and arr.flags.c_contiguous)
        else np.ascontiguousarray(arr, dtype=work_dtype)
    )
    if not lead_shape:
        flat = arr_c.reshape(tail_shape)
        with scoped_threads(budget.num_threads if budget is not None else None):
            res = (
                np.asarray(_ectrans.modify_precipitation_field(flat, source_pl=pl_arr))
                if pl_arr is not None
                else np.asarray(_ectrans.modify_precipitation_field(flat))
            )
        return res.reshape(tail_shape)

    n_fields = max(1, math.prod(lead_shape))
    flat = arr_c.reshape((n_fields, *tail_shape))
    cols = max(1, math.prod(tail_shape))
    op = OperatorCostProfile(
        name="modify_precipitation_field",
        fixed_table_bytes=0,
        scratch_bytes_per_unit=cols * work_dtype.itemsize * 2,
        output_state_bytes=0,
        optimal_min_batch=16,
        optimal_max_batch=64,
        batch_axis_kind="level",
    )
    slab_k = resolve_slab_chunk_size(
        n_fields,
        cols,
        work_dtype.itemsize,
        chunk_size=chunk_size,
        budget=budget,
        operator=op,
    )
    with scoped_threads(budget.num_threads if budget is not None else None):
        if slab_k >= n_fields:
            res = (
                np.asarray(_ectrans.modify_precipitation_field(flat, source_pl=pl_arr))
                if pl_arr is not None
                else np.asarray(_ectrans.modify_precipitation_field(flat))
            )
            return res.reshape(lead_shape + tail_shape)
        out = np.empty((n_fields, *tail_shape), dtype=work_dtype)
        for start, stop in _chunk_slices(n_fields, slab_k):
            sub = flat[start:stop]
            part = (
                np.asarray(_ectrans.modify_precipitation_field(sub, source_pl=pl_arr))
                if pl_arr is not None
                else np.asarray(_ectrans.modify_precipitation_field(sub))
            )
            out[start:stop] = part
        return out.reshape(lead_shape + tail_shape)


def _dask_modify_precip(
    darr: Any,
    *,
    tail_ndim: int,
    tail_shape: tuple[int, ...],
    lead_shape: tuple[int, ...],
    pl_arr: np.ndarray | None,
    chunk_size: int | Literal["auto"] | None,
    budget: ResourceBudget | None,
) -> Any:
    import dask.array as dask_da

    rechunk_spec = {darr.ndim - tail_ndim + i: -1 for i in range(tail_ndim)}
    d_ready = darr.rechunk(rechunk_spec)
    work_dtype = np.dtype(np.float32) if np.dtype(d_ready.dtype) == np.float32 else np.dtype(np.float64)

    def _blk(block: np.ndarray) -> np.ndarray:
        b_lead = block.shape[: len(lead_shape)]
        return _run_modify_precip_slabbed(
            block,
            tail_shape=tail_shape,
            lead_shape=b_lead,
            pl_arr=pl_arr,
            chunk_size=chunk_size,
            budget=budget,
        )

    return dask_da.map_blocks(_blk, d_ready, dtype=work_dtype, chunks=d_ready.chunks)


def modify_precipitation_field(
    values,
    *,
    source_grid: str | GaussianGrid | RegularLatLonGrid | None = None,
    source_pl=None,
    axis: int | tuple[int, ...] | None = None,
    keep_attrs: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
):
    """Apply OpenIFS CY49R1 ``FPMODPREC`` precipitation pre-modification prior to horizontal interpolation.

    For each grid point:
    - retains positive precipitation ``ZVAL0 > 0`` unchanged;
    - replaces dry points (``ZVAL0 <= 0``) with ``-max(N, S, W, E)`` so subsequent
      interpolation accurately locates the wet/dry precipitation boundary before clipping.

    Supports regular 2D/3D/N-D Gaussian or lat/lon arrays, packed reduced Gaussian
    arrays (with ``source_grid`` / ``source_pl`` / ``GRIB_pl``), and ``xarray.DataArray``
    / ``xarray.Dataset`` inputs while preserving native ``float32`` / ``float64`` dtype.
    """
    from .metadata import infer_source_grid

    if is_dataset(values):
        xr = import_xarray()
        out = xr.Dataset(attrs=dict(values.attrs) if keep_attrs else {})
        for name, da in values.data_vars.items():
            out[name] = modify_precipitation_field(
                da,
                source_grid=source_grid,
                source_pl=source_pl,
                keep_attrs=keep_attrs,
                chunk_size=chunk_size,
                budget=budget,
            )
        return out

    if is_dataarray(values):
        pl_arr = None
        if source_pl is not None:
            pl_arr = np.asarray(source_pl, dtype=np.int32).reshape(-1)
        else:
            grid = None
            if source_grid is not None:
                grid = _ensure_surface_grid(source_grid)
            else:
                try:
                    inferred = infer_source_grid(values)
                    if isinstance(inferred, (GaussianGrid, RegularLatLonGrid)):
                        grid = inferred
                    elif isinstance(inferred, str):
                        grid = _ensure_surface_grid(inferred)
                except ValueError:
                    grid = None
            if isinstance(grid, GaussianGrid) and grid.is_reduced and grid.pl is not None:
                pl_arr = np.asarray(grid.pl, dtype=np.int32)

        if pl_arr is not None:
            npts = int(pl_arr.sum())
            hdims = tuple(d for d in values.dims if values.sizes[d] == npts)[:1]
            if not hdims:
                raise ValueError(f"could not locate packed dimension of size {npts} in {values.dims}")
            tail_shape: tuple[int, ...] = (npts,)
        else:
            if "latitude" in values.dims and "longitude" in values.dims:
                hdims = ("latitude", "longitude")
            elif "lat" in values.dims and "lon" in values.dims:
                hdims = ("lat", "lon")
            elif values.ndim >= 2:
                hdims = (values.dims[-2], values.dims[-1])
            else:
                raise ValueError("regular modify_precipitation_field requires at least 2D input")
            tail_shape = (int(values.sizes[hdims[0]]), int(values.sizes[hdims[1]]))

        leading_dims = [d for d in values.dims if d not in hdims]
        target_dims = (*leading_dims, *hdims)
        transposed = values if values.dims == target_dims else values.transpose(*target_dims)
        lead_shape = transposed.shape[: len(leading_dims)]

        if is_dask_xarray(transposed):
            res: Any = _dask_modify_precip(
                transposed.data,
                tail_ndim=len(tail_shape),
                tail_shape=tail_shape,
                lead_shape=lead_shape,
                pl_arr=pl_arr,
                chunk_size=chunk_size,
                budget=budget,
            )
        else:
            res = _run_modify_precip_slabbed(
                np.asarray(transposed.values),
                tail_shape=tail_shape,
                lead_shape=lead_shape,
                pl_arr=pl_arr,
                chunk_size=chunk_size,
                budget=budget,
            )

        xr = import_xarray()
        out_da = xr.DataArray(
            res,
            dims=tuple(leading_dims) + hdims,
            coords=transposed.coords,
            name=values.name,
            attrs=dict(values.attrs) if keep_attrs else {},
        )
        return out_da if out_da.dims == values.dims else out_da.transpose(*values.dims)

    # NumPy / Dask array path
    pl_arr = None
    if source_pl is not None:
        pl_arr = np.asarray(source_pl, dtype=np.int32).reshape(-1)
    elif source_grid is not None:
        grid = _ensure_surface_grid(source_grid)
        if isinstance(grid, GaussianGrid) and grid.is_reduced and grid.pl is not None:
            pl_arr = np.asarray(grid.pl, dtype=np.int32)

    if is_dask_array(values):
        import dask.array as dask_da

        if pl_arr is not None:
            npts = int(pl_arr.sum())
            ax = -1 if axis is None else (int(axis[0]) if isinstance(axis, tuple) else int(axis))
            ax_norm = ax + values.ndim if ax < 0 else ax
            if values.shape[ax_norm] != npts:
                raise ValueError(f"packed axis size {values.shape[ax_norm]} does not match sum(source_pl)={npts}")
            moved = dask_da.moveaxis(values, ax_norm, -1) if ax_norm != values.ndim - 1 else values
            out_d = _dask_modify_precip(
                moved,
                tail_ndim=1,
                tail_shape=(npts,),
                lead_shape=moved.shape[:-1],
                pl_arr=pl_arr,
                chunk_size=chunk_size,
                budget=budget,
            )
            return dask_da.moveaxis(out_d, -1, ax_norm) if ax_norm != values.ndim - 1 else out_d
        if values.ndim < 2:
            raise ValueError("regular modify_precipitation_field requires at least 2D array (nlat, nlon) or source_pl")
        ax_seq = (values.ndim - 2, values.ndim - 1) if axis is None else ((axis,) if isinstance(axis, int) else tuple(axis))
        moved, lshape, iperm, _ = _dask_move_axes_to_end(values, (values.shape[ax_seq[0]], values.shape[ax_seq[1]]), ax_seq)
        out_d = _dask_modify_precip(
            moved,
            tail_ndim=2,
            tail_shape=moved.shape[-2:],
            lead_shape=lshape,
            pl_arr=None,
            chunk_size=chunk_size,
            budget=budget,
        )
        return dask_da.transpose(out_d, iperm) if iperm is not None else out_d

    arr = np.asarray(values)
    if pl_arr is not None:
        npts = int(pl_arr.sum())
        ax = -1 if axis is None else (int(axis[0]) if isinstance(axis, tuple) else int(axis))
        moved = np.moveaxis(arr, ax, -1) if ax not in (-1, arr.ndim - 1) else arr
        if moved.shape[-1] != npts:
            raise ValueError(f"packed axis size {moved.shape[-1]} does not match sum(source_pl)={npts}")
        res = _run_modify_precip_slabbed(
            moved,
            tail_shape=(npts,),
            lead_shape=moved.shape[:-1],
            pl_arr=pl_arr,
            chunk_size=chunk_size,
            budget=budget,
        )
        return np.moveaxis(res, -1, ax) if ax not in (-1, arr.ndim - 1) else res

    if arr.ndim < 2:
        raise ValueError("regular modify_precipitation_field requires at least 2D array (nlat, nlon) or source_pl")
    axes: tuple[int, ...] | None
    lead_axes: tuple[int, ...] = ()
    if axis is not None:
        axis_seq = (axis,) if isinstance(axis, int) else tuple(axis)
        axes = tuple(int(a) + arr.ndim if int(a) < 0 else int(a) for a in axis_seq)
        lead_axes = tuple(i for i in range(arr.ndim) if i not in axes)
        perm = lead_axes + axes
        if perm == tuple(range(arr.ndim)):
            moved = arr
            axes = None
        else:
            moved = np.transpose(arr, perm)
    else:
        moved = arr
        axes = None
    lead_shape = moved.shape[:-2]
    nlat, nlon = moved.shape[-2], moved.shape[-1]
    res = _run_modify_precip_slabbed(
        moved,
        tail_shape=(nlat, nlon),
        lead_shape=lead_shape,
        pl_arr=None,
        chunk_size=chunk_size,
        budget=budget,
    )
    if axes is not None:
        inv = np.argsort(lead_axes + axes)
        return np.transpose(res, inv)
    return res
