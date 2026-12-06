"""High-level ECMWF MIR first-order area-weighted conservative regridding and HEALPix helpers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np

from .._grid_utils import (
    _leading_coords,
    _referenced_grid_mapping_names,
    _strip_grid_mapping_coords,
    is_grid_mapping_coord,
)
from .._xarray_compat import import_xarray, is_dataarray, is_dataset, is_xarray
from ..grids import (
    GaussianGrid,
    HealpixGrid,
    ProjectedGrid,
    RegularLatLonGrid,
    _cached_healpix_latlon_rad,
    _gaussian_latitudes_ecmwf_ro,
    _native_pl_i32,
    _packed_latitudes_ro,
    _packed_latlon_rad_2pi_ro,
    _packed_longitudes_ro,
    _regular_latlon_axes_ro,
    grid_latitudes,
    grid_longitudes,
    parse_grid,
    parse_healpix_grid,
)
from ..metadata import (
    append_history,
    clear_grid_grib_attrs,
    format_regrid_history,
    infer_source_grid,
    preserve_source_grid_attrs,
    update_target_grid_attrs,
)
from ..native import add_native_runtime_dir
from ._policy import normalize_nonlinear_policy


if TYPE_CHECKING:
    import xarray as xr


_NATIVE_FN_CACHE: dict[str, object] = {}


def _load_native_fn(name: str):
    cached = _NATIVE_FN_CACHE.get(name)
    if cached is not None:
        return cached
    add_native_runtime_dir()
    from .. import _ectrans

    fn = getattr(_ectrans, name, None)
    if fn is None:
        from .. import _fullpos_rs

        fn = getattr(_fullpos_rs, name)
    _NATIVE_FN_CACHE[name] = fn
    return fn


def _ensure_contiguous_typed(arr: np.ndarray) -> tuple[np.ndarray, np.dtype]:
    work_dtype = np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)
    if arr.dtype == work_dtype and arr.flags.c_contiguous:
        return arr, work_dtype
    return np.ascontiguousarray(arr, dtype=work_dtype), work_dtype


def grid_to_conservative_spec(grid) -> dict[str, object]:
    """Convert any supported Gaussian, RegularLatLon, or HEALPix grid to a native ``ConservativeGrid`` dict."""
    if isinstance(grid, Mapping) and "kind" in grid:
        return dict(grid)
    parsed = parse_grid(grid)
    if isinstance(parsed, HealpixGrid):
        return parsed.to_conservative_spec()
    if isinstance(parsed, GaussianGrid):
        lats_rad = np.deg2rad(_gaussian_latitudes_ecmwf_ro(parsed.nlat))
        nloen = (
            np.asarray(parsed.pl, dtype=np.int64)
            if parsed.is_reduced
            else np.full(parsed.nlat, parsed.work_nlon, dtype=np.int64)
        )
        return {
            "kind": "gaussian",
            "lats_rad": lats_rad,
            "nloen": nloen,
            "lon0_rad": 0.0,
            "use_gaussian_weights": True,
        }
    if isinstance(parsed, RegularLatLonGrid):
        lats_deg, lons_deg = _regular_latlon_axes_ro(parsed)
        return {
            "kind": "regular_ll",
            "lats_rad": np.deg2rad(lats_deg),
            "lons_rad": np.deg2rad(lons_deg),
        }
    raise ValueError(
        f"conservative regridding supports Gaussian (F/O/N), RegularLatLon (LL), and HealpixGrid (H/HN), got {type(parsed).__name__}"
    )


def grid_cell_areas(grid) -> np.ndarray:
    """Return exact spherical cell solid angles [steradians] (sum = ``4*pi`` on global grids)."""
    spec = grid_to_conservative_spec(grid)
    fn = _load_native_fn("grid_cell_areas")
    return np.asarray(fn(spec), dtype=np.float64)


def _grid_horiz_shape(grid) -> tuple[int, ...]:
    if isinstance(grid, HealpixGrid):
        return (grid.npoints,)
    if isinstance(grid, GaussianGrid):
        return (grid.size,) if grid.is_reduced else (grid.nlat, grid.work_nlon)
    if isinstance(grid, RegularLatLonGrid):
        return (grid.nlat, grid.nlon)
    if isinstance(grid, ProjectedGrid):
        return (grid.ny, grid.nx)
    raise ValueError(f"unsupported grid type: {type(grid).__name__}")


def _grid_size(grid) -> int:
    return int(np.prod(_grid_horiz_shape(grid)))


def _grid_packed_latlon_rad(grid) -> tuple[np.ndarray, np.ndarray]:
    """Return target ``(lats_rad, lons_rad)`` applying ``deg2rad`` on 1D axes before meshgrid."""
    if isinstance(grid, HealpixGrid):
        return _cached_healpix_latlon_rad(grid.nside, grid.order)
    if isinstance(grid, GaussianGrid):
        if grid.is_reduced:
            return _packed_latlon_rad_2pi_ro(grid)
        lats_1d = np.deg2rad(_gaussian_latitudes_ecmwf_ro(grid.nlat))
        lons_1d = np.arange(grid.work_nlon, dtype=np.float64) * (2.0 * np.pi / grid.work_nlon)
        return np.meshgrid(lats_1d, lons_1d, indexing="ij")
    if isinstance(grid, RegularLatLonGrid):
        lats_deg, lons_deg = _regular_latlon_axes_ro(grid)
        lats_1d = np.deg2rad(lats_deg)
        lons_1d = np.deg2rad(lons_deg)
        return np.meshgrid(lats_1d, lons_1d, indexing="ij")
    if isinstance(grid, ProjectedGrid):
        lats_deg, lons_deg, _, _, _ = grid.latlon_and_rotation()
        return np.deg2rad(lats_deg), np.deg2rad(lons_deg)
    raise ValueError(f"unsupported grid type: {type(grid).__name__}")


def _prepare_conservative_mask(
    raw_mask,
    *,
    src_shape: tuple[int, ...],
    leading_shape: tuple[int, ...],
    n_src: int,
    axis: int | tuple[int, ...] = -1,
    da_dims: tuple[str, ...] | None = None,
    leading_dims: list[str] | None = None,
    hdims: tuple[str, ...] | None = None,
) -> np.ndarray | None:
    """Prepare 1D shared ``(n_src,)`` or 2D per-field ``(nfields, n_src)`` boolean mask without redundant copies."""
    if raw_mask is None:
        return None
    if is_dataarray(raw_mask):
        if leading_dims is not None and hdims is not None and set(raw_mask.dims) == set(leading_dims) | set(hdims):
            m = np.asarray(raw_mask.transpose(*leading_dims, *hdims).values)
        elif hdims is not None and set(raw_mask.dims) == set(hdims):
            m = np.asarray(raw_mask.transpose(*hdims).values)
        else:
            m = np.asarray(raw_mask.values)
    else:
        m = np.asarray(raw_mask)

    if m.shape == src_shape or m.shape == (n_src,):
        mc = m if (m.dtype == np.bool_ and m.flags.c_contiguous) else np.ascontiguousarray(m, dtype=bool)
        return mc.reshape((n_src,))

    full_expected = leading_shape + src_shape
    nfields = 1 if not leading_shape else int(np.prod(leading_shape))
    if leading_shape and (m.shape == full_expected or m.shape == (nfields, n_src)):
        mc = m if (m.dtype == np.bool_ and m.flags.c_contiguous) else np.ascontiguousarray(m, dtype=bool)
        return mc.reshape((nfields, n_src))

    if leading_shape and da_dims is None and m.ndim == len(full_expected):
        moved_m, moved_lead, _ = _move_horiz_to_end(m, src_shape, axis)
        if moved_lead == leading_shape:
            mc = (
                moved_m
                if (moved_m.dtype == np.bool_ and moved_m.flags.c_contiguous)
                else np.ascontiguousarray(moved_m, dtype=bool)
            )
            return mc.reshape((nfields, n_src))

    raise ValueError(
        f"src_mask shape {m.shape} does not match source horizontal shape {src_shape} "
        f"or full batch shape {full_expected}"
    )


def _move_horiz_to_end(
    arr: np.ndarray,
    expected_shape: tuple[int, ...],
    axis: int | tuple[int, ...],
) -> tuple[np.ndarray, tuple[int, ...], tuple[int, ...] | None]:
    hndim = len(expected_shape)
    if hndim == 1:
        axes = (int(axis),)
    elif isinstance(axis, tuple):
        axes = tuple(int(a) for a in axis)
    elif int(axis) == -1:
        axes = tuple(range(arr.ndim - hndim, arr.ndim))
    else:
        raise ValueError(
            "regular 2D grids require axis=-1 or axis=(lat_axis, lon_axis)"
        )
    axes = tuple(a + arr.ndim if a < 0 else a for a in axes)
    if len(axes) != hndim or len(set(axes)) != hndim or any(a < 0 or a >= arr.ndim for a in axes):
        raise ValueError(f"invalid horizontal axis={axis!r} for array ndim={arr.ndim}")
    actual = tuple(arr.shape[a] for a in axes)
    if actual != expected_shape:
        raise ValueError(f"expected horizontal shape {expected_shape}, got {actual}")
    leading_axes = tuple(i for i in range(arr.ndim) if i not in axes)
    if axes == tuple(range(arr.ndim - hndim, arr.ndim)):
        return arr, arr.shape[: arr.ndim - hndim], None
    moved = np.transpose(arr, leading_axes + axes)
    return moved, moved.shape[: arr.ndim - hndim], axes


def _restore_horiz_axes(
    arr: np.ndarray,
    target_shape: tuple[int, ...],
    original_axes: tuple[int, ...] | None,
    source_hndim: int,
) -> np.ndarray:
    if original_axes is None:
        return arr
    target_hndim = len(target_shape)
    leading_count = arr.ndim - target_hndim
    input_ndim = leading_count + source_hndim
    src_axes = tuple(a if a >= 0 else a + input_ndim for a in original_axes)
    leading_src = [i for i in range(input_ndim) if i not in src_axes]
    map_lead = dict(zip(leading_src, range(leading_count)))
    tgt_axes = list(range(leading_count, arr.ndim))
    insert_at = min(src_axes)
    order: list[int] = []
    inserted = False
    for i in range(input_ndim):
        if i == insert_at:
            order.extend(tgt_axes)
            inserted = True
        if i not in src_axes:
            order.append(map_lead[i])
    if not inserted:
        order.extend(tgt_axes)
    return np.transpose(arr, order)


def _extract_da_horiz_dims(da: xr.DataArray, grid) -> tuple[tuple[str, ...], list[str]]:
    if isinstance(grid, HealpixGrid) or (isinstance(grid, GaussianGrid) and grid.is_reduced):
        size = _grid_size(grid)
        for dim in ("values", "cell", "cells", "pixel", "pixels", "rgrid", *da.dims):
            if dim in da.dims and da.sizes[dim] == size:
                return (dim,), [d for d in da.dims if d != dim]
        raise ValueError(f"could not find 1D horizontal dimension of size {size} in {da.dims}")
    if "latitude" in da.dims and "longitude" in da.dims:
        hdims = ("latitude", "longitude")
    elif "lat" in da.dims and "lon" in da.dims:
        hdims = ("lat", "lon")
    elif da.ndim >= 2 and da.shape[-2:] == _grid_horiz_shape(grid):
        hdims = (da.dims[-2], da.dims[-1])
    else:
        raise ValueError(f"could not identify 2D horizontal dims for {grid!r} in {da.dims}")
    return hdims, [d for d in da.dims if d not in hdims]


def _wrap_da_target(
    out_arr: np.ndarray,
    source_da: xr.DataArray,
    leading_dims: list[str],
    source_grid,
    target_grid,
    *,
    method: str,
    keep_attrs: bool,
) -> xr.DataArray:
    coords = _leading_coords(source_da, leading_dims)
    attrs = dict(source_da.attrs) if keep_attrs else {}
    if isinstance(source_grid, GaussianGrid):
        attrs = preserve_source_grid_attrs(attrs, source_grid)

    if isinstance(target_grid, HealpixGrid):
        dims = tuple(leading_dims) + ("values",)
        coords["values"] = np.arange(target_grid.npoints)
        coords["latitude"] = ("values", target_grid.lat_values())
        coords["longitude"] = ("values", target_grid.lon_values())
    elif isinstance(target_grid, GaussianGrid) and target_grid.is_reduced:
        dims = tuple(leading_dims) + ("values",)
        coords["values"] = np.arange(target_grid.size)
        coords["latitude"] = ("values", _packed_latitudes_ro(target_grid).copy())
        coords["longitude"] = ("values", _packed_longitudes_ro(target_grid).copy())
    elif isinstance(target_grid, ProjectedGrid):
        dims = tuple(leading_dims) + ("y", "x")
        coords["y"] = target_grid.y_values()
        coords["x"] = target_grid.x_values()
        coords["latitude"] = (("y", "x"), target_grid.lat_values())
        coords["longitude"] = (("y", "x"), target_grid.lon_values())
    else:
        dims = tuple(leading_dims) + ("latitude", "longitude")
        coords["latitude"] = grid_latitudes(target_grid)
        coords["longitude"] = grid_longitudes(target_grid)

    attrs = update_target_grid_attrs(attrs, target_grid)
    attrs["fullpos_regrid_method"] = method
    attrs = append_history(
        attrs,
        format_regrid_history(
            source_grid=source_grid,
            target_grid=target_grid,
            method=method,
            chunk_size=None,
        ),
    )
    xr = import_xarray()
    return xr.DataArray(out_arr, dims=dims, coords=coords, name=source_da.name, attrs=attrs)


def _resolve_source_for_obj(obj, source_grid):
    if source_grid is not None:
        return parse_grid(source_grid)
    if is_xarray(obj):
        inferred = infer_source_grid(obj)
        return parse_grid(inferred)
    raise ValueError("source_grid is required for NumPy array inputs")


def conservative_interpolate(
    values,
    *,
    source_grid=None,
    target_grid,
    src_mask=None,
    source_mask=None,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
    variables=None,
    skip_non_horizontal: bool = True,
):
    """First-order area-weighted conservative regridding (ECMWF MIR ``gridbox`` & ``HEALPixMethod``).

    Supports Regular/Reduced Gaussian (``F``/``O``/``N``), Regular Lat-Lon (``LL``),
    and HEALPix (``H<N>`` / ``HN<N>``) source and target grids, with optional boolean
    ``src_mask``/``source_mask`` and automatic NaN weight renormalization.
    Preserves native ``float32`` and ``float64`` dtypes without silent upcasting.
    """
    if target_grid is None:
        raise ValueError("target_grid is required")
    if src_mask is not None and source_mask is not None:
        raise ValueError("pass either src_mask or source_mask, not both")
    raw_mask = src_mask if src_mask is not None else source_mask
    policy = normalize_nonlinear_policy(
        nonlinear=nonlinear,
        missing_policy=missing_policy,
        default="missing_if_all_missing",
    )
    tgt_parsed = parse_grid(target_grid)
    tgt_spec = grid_to_conservative_spec(tgt_parsed)
    tgt_shape = _grid_horiz_shape(tgt_parsed)
    fn = _load_native_fn("apply_conservative_batch")

    def _run_da(
        da: xr.DataArray,
        src_parsed,
        src_spec: dict[str, object],
        hdims: tuple[str, ...],
        leading_dims: list[str],
    ) -> xr.DataArray:
        src_shape = _grid_horiz_shape(src_parsed)
        target_dims = (*leading_dims, *hdims)
        transposed = da if da.dims == target_dims else da.transpose(*target_dims)
        leading_shape = transposed.shape[: len(leading_dims)]
        arr, _ = _ensure_contiguous_typed(np.asarray(transposed.values))
        n_src = _grid_size(src_parsed)
        flat = arr.reshape((n_src,)) if not leading_shape else arr.reshape((-1, n_src))
        mask_arg = _prepare_conservative_mask(
            raw_mask,
            src_shape=src_shape,
            leading_shape=leading_shape,
            n_src=n_src,
            da_dims=da.dims,
            leading_dims=leading_dims,
            hdims=hdims,
        )
        out_raw = fn(flat, src_spec, tgt_spec, src_mask=mask_arg, missing_mode=policy)
        out_arr = np.asarray(out_raw).reshape(leading_shape + tgt_shape)
        return _wrap_da_target(
            out_arr,
            da,
            leading_dims,
            src_parsed,
            tgt_parsed,
            method="conservative",
            keep_attrs=keep_attrs,
        )

    if is_dataset(values):
        xr = import_xarray()
        selected = list(values.data_vars) if variables is None else [str(v) for v in variables]
        missing = [name for name in selected if name not in values.data_vars]
        if missing:
            raise KeyError(f"variables not found in dataset: {missing}")
        out = xr.Dataset(attrs=clear_grid_grib_attrs(values.attrs) if keep_attrs else {})
        src_spec_cache: dict[object, dict[str, object]] = {}
        explicit_src = parse_grid(source_grid) if source_grid is not None else None
        for name in selected:
            da = values[name]
            try:
                src_parsed = (
                    explicit_src
                    if explicit_src is not None
                    else _resolve_source_for_obj(da, None)
                )
                hdims, leading_dims = _extract_da_horiz_dims(da, src_parsed)
            except ValueError:
                if variables is None and skip_non_horizontal:
                    continue
                raise
            src_spec = src_spec_cache.get(src_parsed)
            if src_spec is None:
                src_spec = grid_to_conservative_spec(src_parsed)
                src_spec_cache[src_parsed] = src_spec
            out[name] = _run_da(da, src_parsed, src_spec, hdims, leading_dims)
        if variables is None and skip_non_horizontal:
            ds_refs = _referenced_grid_mapping_names(values)
            for name, da in values.data_vars.items():
                if name not in out.data_vars:
                    if is_grid_mapping_coord(name, da, referenced_names=ds_refs):
                        continue
                    out[name] = _strip_grid_mapping_coords(da, referenced_names=ds_refs)
        return out

    if is_dataarray(values):
        src_parsed = _resolve_source_for_obj(values, source_grid)
        src_spec = grid_to_conservative_spec(src_parsed)
        hdims, leading_dims = _extract_da_horiz_dims(values, src_parsed)
        return _run_da(values, src_parsed, src_spec, hdims, leading_dims)

    src_parsed = _resolve_source_for_obj(values, source_grid)
    src_spec = grid_to_conservative_spec(src_parsed)
    src_shape = _grid_horiz_shape(src_parsed)
    n_src = _grid_size(src_parsed)
    arr = np.asarray(values)
    moved, leading_shape, orig_axes = _move_horiz_to_end(arr, src_shape, axis)
    moved_c, _ = _ensure_contiguous_typed(moved)
    flat = moved_c.reshape((n_src,)) if not leading_shape else moved_c.reshape((-1, n_src))
    mask_arg = _prepare_conservative_mask(
        raw_mask,
        src_shape=src_shape,
        leading_shape=leading_shape,
        n_src=n_src,
        axis=axis,
    )
    out_raw = fn(flat, src_spec, tgt_spec, src_mask=mask_arg, missing_mode=policy)
    result = np.asarray(out_raw).reshape(leading_shape + tgt_shape)
    return _restore_horiz_axes(result, tgt_shape, orig_axes, len(src_shape))


def healpix_reorder(
    values,
    *,
    grid=None,
    nside: int | None = None,
    from_order: str | None = None,
    to_order: str = "nested",
    axis: int = -1,
    keep_attrs: bool = True,
):
    """Reorder HEALPix fields between ``"ring"`` and ``"nested"`` pixel ordering (native ``f32``/``f64``)."""
    fn = _load_native_fn("healpix_reorder_batch")

    if is_dataarray(values):
        if grid is not None:
            src_hp = parse_healpix_grid(grid)
        elif nside is not None:
            src_hp = HealpixGrid(nside=int(nside), order=from_order or "ring")
        else:
            inferred = infer_source_grid(values)
            src_hp = parse_healpix_grid(inferred)
        dst_hp = HealpixGrid(nside=src_hp.nside, order=to_order)
        hdims, leading_dims = _extract_da_horiz_dims(values, src_hp)
        target_dims = (*leading_dims, *hdims)
        transposed = values if values.dims == target_dims else values.transpose(*target_dims)
        leading_shape = transposed.shape[: len(leading_dims)]
        arr, _ = _ensure_contiguous_typed(np.asarray(transposed.values))
        flat = arr.reshape((src_hp.npoints,)) if not leading_shape else arr.reshape((-1, src_hp.npoints))
        out_raw = fn(flat, src_hp.nside, src_hp.order, dst_hp.order)
        out_arr = np.asarray(out_raw).reshape(leading_shape + (dst_hp.npoints,))
        return _wrap_da_target(
            out_arr,
            values,
            leading_dims,
            src_hp,
            dst_hp,
            method="healpix_reorder",
            keep_attrs=keep_attrs,
        )

    if grid is not None:
        src_hp = parse_healpix_grid(grid)
    elif nside is not None:
        src_hp = HealpixGrid(nside=int(nside), order=from_order or "ring")
    else:
        raise ValueError("healpix_reorder requires `grid` or `nside` for NumPy inputs")
    dst_hp = HealpixGrid(nside=src_hp.nside, order=to_order)
    arr = np.asarray(values)
    moved, leading_shape, orig_axes = _move_horiz_to_end(arr, (src_hp.npoints,), axis)
    moved_c, _ = _ensure_contiguous_typed(moved)
    flat = moved_c.reshape((src_hp.npoints,)) if not leading_shape else moved_c.reshape((-1, src_hp.npoints))
    out_raw = fn(flat, src_hp.nside, src_hp.order, dst_hp.order)
    result = np.asarray(out_raw).reshape(leading_shape + (dst_hp.npoints,))
    return _restore_horiz_axes(result, (dst_hp.npoints,), orig_axes, 1)


def healpix_interpolate(
    values,
    *,
    source_grid=None,
    target_grid=None,
    target_lats=None,
    target_lons=None,
    method: str = "bilinear",
    polar_mode: str = "legacy",
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
    variables=None,
    skip_non_horizontal: bool = True,
):
    """Interpolate to or from a HEALPix grid (``H<N>`` / ``HN<N>``) via native Pure-Rust kernels.

    Supports ``H <-> H``, ``H -> F/O/N/LL/Projected`` (or explicit ``target_lats``/``target_lons``),
    and ``F/O/N/LL -> H`` with ``method="bilinear"`` or ``"nearest"`` (or ``"conservative"``).
    Preserves native ``float32`` and ``float64`` dtypes.
    """
    norm_method = str(method).strip().lower().replace("-", "_")
    if norm_method in {"conservative", "gridbox", "area_weighted"}:
        if target_grid is None:
            raise ValueError("target_grid is required for conservative interpolation")
        return conservative_interpolate(
            values,
            source_grid=source_grid,
            target_grid=target_grid,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            axis=axis,
            keep_attrs=keep_attrs,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
        )
    if nonlinear is not None or (missing_policy is not None and missing_policy != "error"):
        raise ValueError(
            "nonlinear/missing_policy is only supported for HEALPix with method='conservative'"
        )
    if norm_method in {"linear", "fpint4"}:
        norm_method = "bilinear"
    elif norm_method in {"fpnear", "nn"}:
        norm_method = "nearest"
    if norm_method not in {"bilinear", "nearest"}:
        raise ValueError(
            f"HEALPix horizontal interpolation supports 'bilinear', 'nearest', or 'conservative', got {method!r}"
        )

    tgt_parsed = parse_grid(target_grid) if target_grid is not None else None
    if tgt_parsed is None and (target_lats is None or target_lons is None):
        raise ValueError("either target_grid or both target_lats and target_lons are required")

    target_rad_cache: tuple[np.ndarray, np.ndarray, tuple[int, ...]] | None = None
    hp_deg_cache: tuple[np.ndarray, np.ndarray] | None = None

    def _run_core(src_parsed, flat_in: np.ndarray, is_single: bool) -> tuple[np.ndarray, tuple[int, ...]]:
        nonlocal target_rad_cache, hp_deg_cache
        # Case 1: HEALPix -> HEALPix
        if isinstance(src_parsed, HealpixGrid) and isinstance(tgt_parsed, HealpixGrid):
            fn = _load_native_fn("healpix_to_healpix_batch")
            out = fn(
                flat_in,
                src_parsed.nside,
                tgt_parsed.nside,
                source_order=src_parsed.order,
                target_order=tgt_parsed.order,
                method=norm_method,
            )
            return np.asarray(out), (tgt_parsed.npoints,)

        # Case 2: HEALPix -> arbitrary target (F/O/N/LL/Projected or explicit target_lats/lons)
        if isinstance(src_parsed, HealpixGrid):
            fn = _load_native_fn("healpix_interpolate_batch")
            if target_rad_cache is None:
                if tgt_parsed is not None:
                    t_lats_rad, t_lons_rad = _grid_packed_latlon_rad(tgt_parsed)
                    t_shape = _grid_horiz_shape(tgt_parsed)
                else:
                    t_lats_rad = np.deg2rad(np.asarray(target_lats, dtype=np.float64))
                    t_lons_rad = np.deg2rad(np.asarray(target_lons, dtype=np.float64))
                    t_shape = t_lats_rad.shape
                target_rad_cache = (t_lats_rad, t_lons_rad, t_shape)
            t_lats_rad, t_lons_rad, t_shape = target_rad_cache
            out = fn(
                flat_in,
                src_parsed.nside,
                t_lats_rad,
                t_lons_rad,
                order=src_parsed.order,
                method=norm_method,
            )
            return np.asarray(out), t_shape

        # Case 3: Gaussian / RegularLatLon -> HEALPix
        if isinstance(tgt_parsed, HealpixGrid):
            fn = _load_native_fn("grid_to_healpix_batch")
            if isinstance(src_parsed, GaussianGrid):
                src_lats_rad = np.deg2rad(_gaussian_latitudes_ecmwf_ro(src_parsed.nlat))
                src_pl = _native_pl_i32(src_parsed) if src_parsed.is_reduced else None
                inp = (
                    flat_in
                    if src_parsed.is_reduced
                    else (
                        flat_in.reshape((src_parsed.nlat, src_parsed.work_nlon))
                        if is_single
                        else flat_in.reshape((-1, src_parsed.nlat, src_parsed.work_nlon))
                    )
                )
                out = fn(
                    inp,
                    src_lats_rad,
                    tgt_parsed.nside,
                    source_pl=src_pl,
                    target_order=tgt_parsed.order,
                    method=norm_method,
                    polar_mode=polar_mode,
                )
                return np.asarray(out), (tgt_parsed.npoints,)
            if isinstance(src_parsed, RegularLatLonGrid):
                from .kernels import (
                    _normalize_regular_coords_and_values,
                    horizontal_halo_kernel_batch,
                    horizontal_regular_kernel_batch,
                )

                inp = (
                    flat_in.reshape((src_parsed.nlat, src_parsed.nlon))
                    if is_single
                    else flat_in.reshape((-1, src_parsed.nlat, src_parsed.nlon))
                )
                s_lats_deg, s_lons_deg = _regular_latlon_axes_ro(src_parsed)
                norm_arr, norm_lats_deg, lon0_deg, _ = _normalize_regular_coords_and_values(
                    inp, s_lats_deg, s_lons_deg
                )
                if abs(lon0_deg % 360.0) < 1.0e-12:
                    norm_c, _ = _ensure_contiguous_typed(norm_arr)
                    out = fn(
                        norm_c,
                        np.deg2rad(norm_lats_deg),
                        tgt_parsed.nside,
                        source_pl=None,
                        target_order=tgt_parsed.order,
                        method=norm_method,
                        polar_mode=polar_mode,
                    )
                    return np.asarray(out), (tgt_parsed.npoints,)

                # Non-zero lon0 regular LL -> normalize & honor polar_mode via regular/halo kernel
                if hp_deg_cache is None:
                    hp_deg_cache = (tgt_parsed.lat_values(), tgt_parsed.lon_values())
                t_lats_deg, t_lons_deg = hp_deg_cache
                inp_3d = norm_arr[None, :, :] if is_single else norm_arr
                norm_lons_deg = lon0_deg + np.arange(norm_arr.shape[-1], dtype=np.float64) * (
                    360.0 / norm_arr.shape[-1]
                )
                if norm_method == "bilinear":
                    out = horizontal_regular_kernel_batch(
                        inp_3d,
                        source_lats=norm_lats_deg,
                        source_lons=norm_lons_deg,
                        target_lats=t_lats_deg,
                        target_lons=t_lons_deg,
                        method="bilinear",
                        polar_mode=polar_mode,
                    )
                else:
                    out = horizontal_halo_kernel_batch(
                        inp_3d,
                        source_lats=norm_lats_deg,
                        source_lons=norm_lons_deg,
                        target_lats=t_lats_deg,
                        target_lons=t_lons_deg,
                        method="nearest",
                    )
                out_arr = np.asarray(out)
                if is_single:
                    out_arr = out_arr[0]
                return out_arr, (tgt_parsed.npoints,)
            raise ValueError(f"unsupported source_grid for HEALPix target: {src_parsed!r}")

        raise ValueError("healpix_interpolate requires at least one of source_grid or target_grid to be HEALPix")

    def _run_da_hp(
        da: xr.DataArray,
        src_parsed,
        hdims: tuple[str, ...],
        leading_dims: list[str],
    ) -> xr.DataArray:
        target_dims = (*leading_dims, *hdims)
        transposed = da if da.dims == target_dims else da.transpose(*target_dims)
        leading_shape = transposed.shape[: len(leading_dims)]
        arr, _ = _ensure_contiguous_typed(np.asarray(transposed.values))
        n_src = _grid_size(src_parsed)
        is_single = not leading_shape
        flat = arr.reshape((n_src,)) if is_single else arr.reshape((-1, n_src))
        out_raw, tgt_shape = _run_core(src_parsed, flat, is_single)
        out_arr = out_raw.reshape(leading_shape + tgt_shape)
        if tgt_parsed is not None:
            return _wrap_da_target(
                out_arr,
                da,
                leading_dims,
                src_parsed,
                tgt_parsed,
                method=norm_method,
                keep_attrs=keep_attrs,
            )
        coords = _leading_coords(da, leading_dims)
        tgt_dims = tuple(f"target_{i}" for i in range(len(tgt_shape)))
        xr = import_xarray()
        return xr.DataArray(
            out_arr,
            dims=tuple(leading_dims) + tgt_dims,
            coords=coords,
            name=da.name,
            attrs=clear_grid_grib_attrs(da.attrs) if keep_attrs else {},
        )

    if is_dataset(values):
        xr = import_xarray()
        selected = list(values.data_vars) if variables is None else [str(v) for v in variables]
        missing = [name for name in selected if name not in values.data_vars]
        if missing:
            raise KeyError(f"variables not found in dataset: {missing}")
        out = xr.Dataset(attrs=clear_grid_grib_attrs(values.attrs) if keep_attrs else {})
        explicit_src = parse_grid(source_grid) if source_grid is not None else None
        for name in selected:
            da = values[name]
            try:
                src_parsed = (
                    explicit_src
                    if explicit_src is not None
                    else _resolve_source_for_obj(da, None)
                )
                hdims, leading_dims = _extract_da_horiz_dims(da, src_parsed)
            except ValueError:
                if variables is None and skip_non_horizontal:
                    continue
                raise
            out[name] = _run_da_hp(da, src_parsed, hdims, leading_dims)
        if variables is None and skip_non_horizontal:
            ds_refs = _referenced_grid_mapping_names(values)
            for name, da in values.data_vars.items():
                if name not in out.data_vars:
                    if is_grid_mapping_coord(name, da, referenced_names=ds_refs):
                        continue
                    out[name] = _strip_grid_mapping_coords(da, referenced_names=ds_refs)
        return out

    src_parsed = _resolve_source_for_obj(values, source_grid)
    if is_dataarray(values):
        hdims, leading_dims = _extract_da_horiz_dims(values, src_parsed)
        return _run_da_hp(values, src_parsed, hdims, leading_dims)

    src_shape = _grid_horiz_shape(src_parsed)
    n_src = _grid_size(src_parsed)
    arr = np.asarray(values)
    moved, leading_shape, orig_axes = _move_horiz_to_end(arr, src_shape, axis)
    moved_c, _ = _ensure_contiguous_typed(moved)
    is_single = not leading_shape
    flat = moved_c.reshape((n_src,)) if is_single else moved_c.reshape((-1, n_src))
    out_raw, tgt_shape = _run_core(src_parsed, flat, is_single)
    result = out_raw.reshape(leading_shape + tgt_shape)
    return _restore_horiz_axes(result, tgt_shape, orig_axes, len(src_shape))


__all__ = [
    "conservative_interpolate",
    "grid_cell_areas",
    "grid_to_conservative_spec",
    "healpix_interpolate",
    "healpix_reorder",
]
