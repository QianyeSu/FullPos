"""ECMWF MIR 1st/2nd-order area-weighted conservative regridding, mass-weighted tracers, and HEALPix helpers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np

from .._grid_utils import (
    _extract_cubed_sphere_da_dims,
    _leading_coords,
    _referenced_grid_mapping_names,
    _resolve_input_horiz_shape,
    _strip_grid_mapping_coords,
    is_grid_mapping_coord,
)
from .._xarray_compat import import_xarray, is_dataarray, is_dataset, is_xarray
from ..grids import (
    CubedSphereGrid,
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
    """Convert any supported Gaussian, RegularLatLon, HEALPix, or CubedSphere grid to a native spec dict."""
    if isinstance(grid, Mapping) and "kind" in grid:
        return dict(grid)
    parsed = parse_grid(grid)
    if isinstance(parsed, (HealpixGrid, CubedSphereGrid)):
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
        "conservative regridding supports Gaussian (F/O/N), RegularLatLon (LL), "
        f"HealpixGrid (H/HN), and CubedSphereGrid (C*), got {type(parsed).__name__}"
    )


def grid_cell_areas(grid) -> np.ndarray:
    """Return exact spherical cell solid angles [steradians] (sum = ``4*pi`` on global grids)."""
    if not isinstance(grid, Mapping):
        parsed = parse_grid(grid)
        if isinstance(parsed, CubedSphereGrid):
            return parsed.cell_areas_sr()
    spec = grid_to_conservative_spec(grid)
    if spec.get("kind") == "cubed_sphere":
        fn = _load_native_fn("cubed_sphere_cell_areas_sr")
        return np.asarray(
            fn(
                int(spec["n"]),
                layout=str(spec.get("layout", "equiangular")),
                earth_radius=float(spec.get("earth_radius", 6_371_229.0)),
            ),
            dtype=np.float64,
        )
    fn = _load_native_fn("grid_cell_areas")
    return np.asarray(fn(spec), dtype=np.float64)


def _grid_horiz_shape(grid) -> tuple[int, ...]:
    if isinstance(grid, CubedSphereGrid):
        return (6, grid.n, grid.n)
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
    if isinstance(grid, CubedSphereGrid):
        return grid.latlon_rad()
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
    if isinstance(grid, CubedSphereGrid):
        return _extract_cubed_sphere_da_dims(da, grid)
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
    elif isinstance(target_grid, CubedSphereGrid):
        dims = tuple(leading_dims) + ("panel", "y", "x")
        coords["panel"] = np.arange(6)
        coords["y"] = np.arange(target_grid.n)
        coords["x"] = np.arange(target_grid.n)
        coords["latitude"] = (("panel", "y", "x"), target_grid.lat_values())
        coords["longitude"] = (("panel", "y", "x"), target_grid.lon_values())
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


def _normalize_conservative_order_and_limiter(
    order: int | None,
    limiter: str | None,
) -> tuple[int, str]:
    resolved_order = 1 if order is None else int(order)
    if resolved_order not in (1, 2):
        raise ValueError(f"conservative order must be 1 or 2, got {order!r}")
    if limiter is None:
        return resolved_order, "none"
    if not isinstance(limiter, str):
        raise ValueError(
            f"limiter must be 'barth_jespersen', 'none', or None, got {limiter!r}"
        )
    key = limiter.strip().lower().replace("-", "_")
    if key in {"barth_jespersen", "bj", "monotone"}:
        return resolved_order, "barth_jespersen"
    if key in {"none", "off", "unlimited"}:
        return resolved_order, "none"
    raise ValueError(
        f"unknown conservative_2nd limiter={limiter!r}; expected 'barth_jespersen' or 'none'"
    )


def _call_conservative_native(
    flat: np.ndarray,
    src_spec: dict[str, object],
    tgt_spec: dict[str, object],
    *,
    order: int,
    limiter: str,
    src_mask: np.ndarray | None,
    missing_mode: str,
) -> np.ndarray:
    if src_spec.get("kind") == "cubed_sphere" or tgt_spec.get("kind") == "cubed_sphere":
        if order != 1:
            raise ValueError(
                "second-order conservative remapping is not supported for CubedSphereGrid; use order=1"
            )
        fn = _load_native_fn("apply_cubed_sphere_conservative_batch")
        return np.asarray(fn(flat, src_spec, tgt_spec, src_mask=src_mask, missing_mode=missing_mode))
    if order == 1:
        fn = _load_native_fn("apply_conservative_batch")
        return np.asarray(fn(flat, src_spec, tgt_spec, src_mask=src_mask, missing_mode=missing_mode))
    fn = _load_native_fn("apply_conservative_2nd_batch")
    return np.asarray(
        fn(
            flat,
            src_spec,
            tgt_spec,
            limiter=limiter,
            src_mask=src_mask,
            missing_mode=missing_mode,
        )
    )


def conservative_interpolate(
    values,
    *,
    source_grid=None,
    target_grid,
    order: int = 1,
    limiter: str | None = "barth_jespersen",
    stat: str | None = None,
    quantile: float | None = None,
    weighted_quantile: bool = False,
    disambiguate_max: bool = True,
    src_mask=None,
    source_mask=None,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
    variables=None,
    skip_non_horizontal: bool = True,
):
    """Area-weighted conservative regridding (`order=1` MIR ``gridbox`` or `order=2` monotone).

    Supports Regular/Reduced Gaussian (``F``/``O``/``N``), Regular Lat-Lon (``LL``),
    and HEALPix (``H<N>`` / ``HN<N>``) source and target grids, with optional boolean
    ``src_mask``/``source_mask`` and automatic NaN weight renormalization.
    When ``stat`` is provided (e.g. ``"max"``, ``"min"``, ``"stddev"``, ``"median"``,
    ``"quantile"``), delegates to :func:`gridbox_statistics` over ``order=1`` cell overlaps.
    Preserves native ``float32`` and ``float64`` dtypes without silent upcasting.
    """
    if target_grid is None:
        raise ValueError("target_grid is required")
    if src_mask is not None and source_mask is not None:
        raise ValueError("pass either src_mask or source_mask, not both")
    resolved_order, norm_limiter = _normalize_conservative_order_and_limiter(order, limiter)
    if stat is not None or quantile is not None:
        if resolved_order != 1:
            raise ValueError(
                "conservative_interpolate with stat/quantile only supports order=1"
            )
        from .gridbox_stats import gridbox_statistics

        return gridbox_statistics(
            values,
            source_grid=source_grid,
            target_grid=target_grid,
            stat=stat,
            quantile=quantile,
            weighted_quantile=weighted_quantile,
            disambiguate_max=disambiguate_max,
            src_mask=src_mask,
            source_mask=source_mask,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            axis=axis,
            keep_attrs=keep_attrs,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
        )
    raw_mask = src_mask if src_mask is not None else source_mask
    policy = normalize_nonlinear_policy(
        nonlinear=nonlinear,
        missing_policy=missing_policy,
        default="missing_if_all_missing",
    )
    tgt_parsed = parse_grid(target_grid)
    tgt_spec = grid_to_conservative_spec(tgt_parsed)
    tgt_shape = _grid_horiz_shape(tgt_parsed)
    method_label = "conservative" if resolved_order == 1 else "conservative_2nd"

    def _run_da(
        da: xr.DataArray,
        src_parsed,
        src_spec: dict[str, object],
        hdims: tuple[str, ...],
        leading_dims: list[str],
    ) -> xr.DataArray:
        src_shape = tuple(int(da.sizes[d]) for d in hdims)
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
        if leading_shape and 0 in leading_shape:
            out_arr = np.empty(leading_shape + tgt_shape, dtype=arr.dtype)
        else:
            out_raw = _call_conservative_native(
                flat,
                src_spec,
                tgt_spec,
                order=resolved_order,
                limiter=norm_limiter,
                src_mask=mask_arg,
                missing_mode=policy,
            )
            out_arr = out_raw.reshape(leading_shape + tgt_shape)
        return _wrap_da_target(
            out_arr,
            da,
            leading_dims,
            src_parsed,
            tgt_parsed,
            method=method_label,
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
    arr = np.asarray(values)
    src_shape = _resolve_input_horiz_shape(arr.shape, _grid_horiz_shape(src_parsed), src_parsed, axis)
    n_src = _grid_size(src_parsed)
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
    if leading_shape and 0 in leading_shape:
        result = np.empty(leading_shape + tgt_shape, dtype=moved_c.dtype)
        return _restore_horiz_axes(result, tgt_shape, orig_axes, len(src_shape))
    out_raw = _call_conservative_native(
        flat,
        src_spec,
        tgt_spec,
        order=resolved_order,
        limiter=norm_limiter,
        src_mask=mask_arg,
        missing_mode=policy,
    )
    result = out_raw.reshape(leading_shape + tgt_shape)
    return _restore_horiz_axes(result, tgt_shape, orig_axes, len(src_shape))


def _resolve_hybrid_ab_for_mass_weighted(
    *,
    nlev: int,
    hybrid_coefficients=None,
    a=None,
    b=None,
    da=None,
    hybrid_dim: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if a is not None or b is not None:
        if a is None or b is None:
            raise ValueError("pass both `a` and `b` hybrid half-level coefficients")
        if hybrid_coefficients is not None:
            raise ValueError("pass either hybrid_coefficients or (a, b), not both")
        ak = np.asarray(a, dtype=np.float64).reshape(-1)
        bk = np.asarray(b, dtype=np.float64).reshape(-1)
    elif hybrid_coefficients is not None:
        from .._vertical.pressure import _coefficients_from_source

        ak, bk = _coefficients_from_source(hybrid_coefficients)
    elif da is not None and da.attrs.get("GRIB_pv") is not None:
        from .._vertical.pressure import _coefficients_from_grib_pv

        ak, bk = _coefficients_from_grib_pv(da.attrs["GRIB_pv"])
    else:
        raise ValueError(
            "dp or (surface_pressure/sp + hybrid_coefficients/(a, b) or GRIB_pv) is required"
        )

    expected_half = nlev + 1
    if da is not None and hybrid_dim is not None and (ak.size != expected_half or bk.size != expected_half):
        from .._vertical.pressure import _select_hybrid_coefficients_for_levels

        ak, bk = _select_hybrid_coefficients_for_levels(
            da,
            hybrid_dim=hybrid_dim,
            ak=ak,
            bk=bk,
            expected_half_levels=expected_half,
        )
    if ak.size != expected_half or bk.size != expected_half:
        raise ValueError(
            f"hybrid half-level coefficients must have length {expected_half} for {nlev} levels, "
            f"got {ak.size} and {bk.size}"
        )
    return ak, bk


def _resolve_empty_dp_mode(empty_dp: str | float) -> tuple[str, float]:
    if isinstance(empty_dp, str):
        key = empty_dp.strip().lower()
        if key == "nan":
            return "fill", float("nan")
        if key == "zero":
            return "fill", 0.0
        if key == "error":
            return "error", 0.0
        raise ValueError(f"unknown empty_dp={empty_dp!r}; expected 'nan', 'zero', 'error', or float")
    return "fill", float(empty_dp)


def _mass_weighted_core(
    flat_q: np.ndarray,
    work_dtype: np.dtype,
    src_spec: dict[str, object],
    tgt_spec: dict[str, object],
    *,
    dp: np.ndarray | None = None,
    sp: np.ndarray | None = None,
    da: np.ndarray | None = None,
    db: np.ndarray | None = None,
    nlev: int = 1,
    inner_stride: int = 1,
    order: int,
    limiter: str,
    mask_arg: np.ndarray | None,
    policy: str,
    empty_mode: str,
    empty_fill: float,
    return_dp: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    fn = _load_native_fn("conservative_mass_weighted_batch")
    dp_in = None if dp is None else np.asarray(dp, dtype=work_dtype)
    if dp_in is not None and not dp_in.flags.c_contiguous:
        dp_in = np.ascontiguousarray(dp_in, dtype=work_dtype)
    sp_in = None if sp is None else np.asarray(sp, dtype=work_dtype)
    if sp_in is not None and not sp_in.flags.c_contiguous:
        sp_in = np.ascontiguousarray(sp_in, dtype=work_dtype)
    da_in = None if da is None else np.ascontiguousarray(da, dtype=np.float64)
    db_in = None if db is None else np.ascontiguousarray(db, dtype=np.float64)

    res = fn(
        flat_q,
        src_spec,
        tgt_spec,
        dp=dp_in,
        sp=sp_in,
        da=da_in,
        db=db_in,
        nlev=int(nlev),
        inner_stride=int(inner_stride),
        order=int(order),
        limiter=limiter,
        src_mask=mask_arg,
        missing_mode=policy,
        empty_error=(empty_mode == "error"),
        empty_fill=float(empty_fill),
        return_dp=bool(return_dp),
    )
    if return_dp:
        q_tgt, dp_tgt = res
        return q_tgt, dp_tgt
    return res, None


def _resolve_hybrid_sp_layout(
    sp_vals: np.ndarray,
    *,
    ak: np.ndarray,
    bk: np.ndarray,
    leading_shape: tuple[int, ...],
    horiz_ndim: int,
    lev_pos: int | None,
    src_shape: tuple[int, ...],
    n_src: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    if lev_pos is None:
        if leading_shape:
            lev_pos = len(leading_shape) - 1
        elif ak.size != 2:
            raise ValueError(
                f"2D input with no leading level axis requires 2 half-level coefficients, got {ak.size}"
            )
    else:
        ax = lev_pos + len(leading_shape) + horiz_ndim if lev_pos < 0 else lev_pos
        if ax < 0 or ax >= len(leading_shape):
            raise ValueError(
                f"level_axis={lev_pos!r} does not lie in leading dimensions {leading_shape}"
            )
        lev_pos = ax

    da = np.diff(ak).astype(np.float64, copy=False)
    db = np.diff(bk).astype(np.float64, copy=False)
    if lev_pos is None:
        nlev = 1
        inner_stride = 1
        outer_inner_shape: tuple[int, ...] = ()
    else:
        nlev = int(leading_shape[lev_pos])
        if da.size != nlev:
            raise ValueError(
                f"level axis size {nlev} does not match hybrid layer count {da.size}"
            )
        inner_stride = (
            int(np.prod(leading_shape[lev_pos + 1 :]))
            if lev_pos + 1 < len(leading_shape)
            else 1
        )
        outer_inner_shape = leading_shape[:lev_pos] + leading_shape[lev_pos + 1 :]

    if sp_vals.shape == src_shape:
        sp_flat = sp_vals.reshape((n_src,))
    else:
        expected_shape = outer_inner_shape + src_shape
        sp_b = sp_vals if sp_vals.shape == expected_shape else np.broadcast_to(sp_vals, expected_shape)
        sp_flat = sp_b.reshape((-1, n_src))
    return sp_flat, da, db, nlev, inner_stride


def mass_weighted_conservative_interpolate(
    values,
    *,
    source_grid=None,
    target_grid,
    dp=None,
    surface_pressure=None,
    sp=None,
    hybrid_coefficients=None,
    a=None,
    b=None,
    order: int = 1,
    limiter: str | None = "barth_jespersen",
    src_mask=None,
    source_mask=None,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    level_axis: int | None = None,
    empty_dp: str | float = "nan",
    keep_attrs: bool = True,
    variables=None,
    skip_non_horizontal: bool = True,
    return_dp: bool = False,
):
    """Mass-weighted conservative remapping of mixing-ratio/tracer fields ``q`` over layer thickness ``dp``.

    Conservatively remaps tracer mass ``q * dp`` and layer pressure thickness ``dp`` using shared
    conservative overlap weights (``order=1`` or ``order=2``), then divides safely
    (``where dp_tgt > 0``) so 3D column tracer mass ``sum(A_i * q_i * dp_i)`` is strictly conserved.

    Source ``dp`` can be given explicitly via ``dp=`` or computed from ``surface_pressure``/``sp``
    and hybrid half-level coefficients (``hybrid_coefficients=(ak, bk)`` / ``a=..., b=...`` /
    ``GRIB_pv``). Accepts NumPy arrays, ``xarray.DataArray``, and ``xarray.Dataset``.
    """
    if target_grid is None:
        raise ValueError("target_grid is required")
    if src_mask is not None and source_mask is not None:
        raise ValueError("pass either src_mask or source_mask, not both")
    if surface_pressure is not None and sp is not None:
        raise ValueError("pass either surface_pressure or sp, not both")
    raw_sp = surface_pressure if surface_pressure is not None else sp
    if dp is not None and (
        raw_sp is not None or hybrid_coefficients is not None or a is not None or b is not None
    ):
        raise ValueError("pass either dp or surface_pressure/hybrid_coefficients, not both")

    resolved_order, norm_limiter = _normalize_conservative_order_and_limiter(order, limiter)
    empty_mode, empty_fill = _resolve_empty_dp_mode(empty_dp)
    raw_mask = src_mask if src_mask is not None else source_mask
    policy = normalize_nonlinear_policy(
        nonlinear=nonlinear,
        missing_policy=missing_policy,
        default="missing_if_all_missing",
    )
    tgt_parsed = parse_grid(target_grid)
    tgt_spec = grid_to_conservative_spec(tgt_parsed)
    tgt_shape = _grid_horiz_shape(tgt_parsed)
    method_label = (
        "mass_weighted_conservative"
        if resolved_order == 1
        else "mass_weighted_conservative_2nd"
    )

    def _run_da(
        da_in: xr.DataArray,
        src_parsed,
        src_spec: dict[str, object],
        hdims: tuple[str, ...],
        leading_dims: list[str],
        sp_override=None,
    ) -> tuple[xr.DataArray, xr.DataArray | None]:
        from .._vertical.pressure import _find_hybrid_dim, _normalize_surface_pressure

        src_shape = _grid_horiz_shape(src_parsed)
        target_dims = (*leading_dims, *hdims)
        transposed = da_in if da_in.dims == target_dims else da_in.transpose(*target_dims)
        leading_shape = transposed.shape[: len(leading_dims)]
        arr, work_dtype = _ensure_contiguous_typed(np.asarray(transposed.values))
        n_src = _grid_size(src_parsed)

        flat_dp = None
        sp_flat = None
        da_c = None
        db_c = None
        nlev = 1
        inner_stride = 1

        if dp is not None:
            if is_dataarray(dp):
                if tuple(dp.dims) == hdims:
                    dp_vals = np.asarray(dp.values)
                    flat_dp = dp_vals.reshape((n_src,))
                elif set(dp.dims) == set(hdims):
                    dp_vals = np.asarray(dp.transpose(*hdims).values)
                    flat_dp = dp_vals.reshape((n_src,))
                else:
                    dp_b = dp.broadcast_like(transposed) if set(dp.dims).issubset(transposed.dims) else dp
                    if dp_b.dims != transposed.dims:
                        dp_b = dp_b.transpose(*transposed.dims)
                    dp_vals = np.asarray(dp_b.values)
                    flat_dp = dp_vals.reshape((n_src,)) if not leading_shape else dp_vals.reshape((-1, n_src))
            else:
                dp_np = np.asarray(dp)
                if dp_np.shape == src_shape:
                    flat_dp = dp_np.reshape((n_src,))
                else:
                    dp_b = np.broadcast_to(dp_np, transposed.shape)
                    flat_dp = dp_b.reshape((n_src,)) if not leading_shape else dp_b.reshape((-1, n_src))
        else:
            sp_obj = raw_sp if raw_sp is not None else sp_override
            if sp_obj is None:
                raise ValueError(
                    "dp or surface_pressure/sp is required for mass_weighted_conservative_interpolate"
                )
            hdim = _find_hybrid_dim(transposed)
            if hdim is None and leading_dims:
                hdim = leading_dims[-1]
            nlev_da = int(transposed.sizes[hdim]) if hdim is not None else 1
            ak, bk = _resolve_hybrid_ab_for_mass_weighted(
                nlev=nlev_da,
                hybrid_coefficients=hybrid_coefficients,
                a=a,
                b=b,
                da=da_in,
                hybrid_dim=hdim,
            )
            if is_dataarray(sp_obj):
                sp_norm = _normalize_surface_pressure(sp_obj)
                if hdim is not None and hdim in sp_norm.dims:
                    raise ValueError(f"surface_pressure must not contain hybrid dim {hdim!r}")
                non_lev_dims = tuple(d for d in transposed.dims if d != hdim)
                if set(sp_norm.dims) == set(hdims):
                    sp_t = sp_norm if sp_norm.dims == hdims else sp_norm.transpose(*hdims)
                    sp_vals = np.asarray(sp_t.values)
                elif set(sp_norm.dims).issubset(non_lev_dims):
                    sp_order = [d for d in non_lev_dims if d in sp_norm.dims]
                    sp_t = sp_norm if sp_norm.dims == tuple(sp_order) else sp_norm.transpose(*sp_order)
                    for d in non_lev_dims:
                        if d not in sp_t.dims:
                            sp_t = sp_t.expand_dims(
                                {d: transposed.coords[d] if d in transposed.coords else transposed.sizes[d]}
                            )
                    sp_t = sp_t.transpose(*non_lev_dims)
                    sp_vals = np.asarray(sp_t.values)
                else:
                    raise ValueError(
                        f"surface_pressure dims {sp_norm.dims} are incompatible with {transposed.dims}"
                    )
            else:
                sp_vals = np.asarray(sp_obj)
            lev_ax = transposed.dims.index(hdim) if hdim is not None else None
            sp_flat, da_c, db_c, nlev, inner_stride = _resolve_hybrid_sp_layout(
                sp_vals,
                ak=ak,
                bk=bk,
                leading_shape=leading_shape,
                horiz_ndim=len(src_shape),
                lev_pos=lev_ax,
                src_shape=src_shape,
                n_src=n_src,
            )

        flat_q = arr.reshape((n_src,)) if not leading_shape else arr.reshape((-1, n_src))
        mask_arg = _prepare_conservative_mask(
            raw_mask,
            src_shape=src_shape,
            leading_shape=leading_shape,
            n_src=n_src,
            da_dims=da_in.dims,
            leading_dims=leading_dims,
            hdims=hdims,
        )
        q_raw, dp_raw = _mass_weighted_core(
            flat_q,
            work_dtype,
            src_spec,
            tgt_spec,
            dp=flat_dp,
            sp=sp_flat,
            da=da_c,
            db=db_c,
            nlev=nlev,
            inner_stride=inner_stride,
            order=resolved_order,
            limiter=norm_limiter,
            mask_arg=mask_arg,
            policy=policy,
            empty_mode=empty_mode,
            empty_fill=empty_fill,
            return_dp=return_dp,
        )
        out_q = q_raw.reshape(leading_shape + tgt_shape)
        da_q = _wrap_da_target(
            out_q,
            da_in,
            leading_dims,
            src_parsed,
            tgt_parsed,
            method=method_label,
            keep_attrs=keep_attrs,
        )
        if not return_dp or dp_raw is None:
            return da_q, None
        out_dp = dp_raw.reshape(leading_shape + tgt_shape)
        da_dp = _wrap_da_target(
            out_dp,
            da_in,
            leading_dims,
            src_parsed,
            tgt_parsed,
            method=method_label,
            keep_attrs=False,
        )
        da_dp.name = "dp"
        da_dp.attrs["units"] = "Pa"
        return da_q, da_dp

    if is_dataset(values):
        xr = import_xarray()
        sp_ds = raw_sp
        sp_var_used: str | None = None
        if dp is None and sp_ds is None:
            for cand_sp in ("sp", "lnsp"):
                if cand_sp in values.data_vars:
                    sp_ds = values[cand_sp]
                    sp_var_used = cand_sp
                    break
        selected = list(values.data_vars) if variables is None else [str(v) for v in variables]
        missing = [name for name in selected if name not in values.data_vars]
        if missing:
            raise KeyError(f"variables not found in dataset: {missing}")
        out = xr.Dataset(attrs=clear_grid_grib_attrs(values.attrs) if keep_attrs else {})
        dp_out_map: dict[str, xr.DataArray] = {}
        src_spec_cache: dict[object, dict[str, object]] = {}
        explicit_src = parse_grid(source_grid) if source_grid is not None else None
        for name in selected:
            if variables is None and name == sp_var_used:
                continue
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
            if not leading_dims and dp is None and (a is None and b is None) and hybrid_coefficients is None and da.attrs.get("GRIB_pv") is None:
                out[name] = conservative_interpolate(
                    da,
                    source_grid=src_parsed,
                    target_grid=tgt_parsed,
                    order=resolved_order,
                    limiter=norm_limiter,
                    src_mask=raw_mask,
                    missing_policy=policy,
                    keep_attrs=keep_attrs,
                )
            else:
                da_q, da_dp = _run_da(da, src_parsed, src_spec, hdims, leading_dims, sp_override=sp_ds)
                out[name] = da_q
                if da_dp is not None:
                    dp_out_map[name] = da_dp
        if sp_var_used is not None and sp_var_used not in out.data_vars and variables is None:
            out[sp_var_used] = conservative_interpolate(
                values[sp_var_used],
                source_grid=explicit_src,
                target_grid=tgt_parsed,
                order=resolved_order,
                limiter=norm_limiter,
                src_mask=raw_mask,
                missing_policy=policy,
                keep_attrs=keep_attrs,
            )
        if variables is None and skip_non_horizontal:
            ds_refs = _referenced_grid_mapping_names(values)
            for name, da in values.data_vars.items():
                if name not in out.data_vars:
                    if is_grid_mapping_coord(name, da, referenced_names=ds_refs):
                        continue
                    out[name] = _strip_grid_mapping_coords(da, referenced_names=ds_refs)
        if return_dp:
            if len(dp_out_map) == 1:
                return out, next(iter(dp_out_map.values()))
            return out, dp_out_map
        return out

    if is_dataarray(values):
        src_parsed = _resolve_source_for_obj(values, source_grid)
        src_spec = grid_to_conservative_spec(src_parsed)
        hdims, leading_dims = _extract_da_horiz_dims(values, src_parsed)
        da_q, da_dp = _run_da(values, src_parsed, src_spec, hdims, leading_dims)
        return (da_q, da_dp) if return_dp else da_q

    src_parsed = _resolve_source_for_obj(values, source_grid)
    src_spec = grid_to_conservative_spec(src_parsed)
    src_shape = _grid_horiz_shape(src_parsed)
    n_src = _grid_size(src_parsed)
    arr = np.asarray(values)
    moved, leading_shape, orig_axes = _move_horiz_to_end(arr, src_shape, axis)
    moved_c, work_dtype = _ensure_contiguous_typed(moved)

    flat_dp = None
    sp_flat = None
    da_c = None
    db_c = None
    nlev = 1
    inner_stride = 1

    if dp is not None:
        dp_np = np.asarray(dp)
        if dp_np.shape == arr.shape:
            dp_moved, _, _ = _move_horiz_to_end(dp_np, src_shape, axis)
            flat_dp = dp_moved.reshape((n_src,)) if not leading_shape else dp_moved.reshape((-1, n_src))
        elif dp_np.shape == src_shape:
            flat_dp = dp_np.reshape((n_src,))
        elif dp_np.ndim >= len(src_shape) and dp_np.shape[-len(src_shape) :] == src_shape:
            dp_b = np.broadcast_to(dp_np, moved_c.shape)
            flat_dp = dp_b.reshape((n_src,)) if not leading_shape else dp_b.reshape((-1, n_src))
        else:
            raise ValueError(
                f"dp shape {dp_np.shape} is incompatible with values shape {arr.shape} and source shape {src_shape}"
            )
    else:
        if raw_sp is None:
            raise ValueError(
                "dp or surface_pressure/sp is required for mass_weighted_conservative_interpolate"
            )
        if level_axis is None:
            nlev_in = int(leading_shape[-1]) if leading_shape else 1
        else:
            ax = level_axis + arr.ndim if level_axis < 0 else level_axis
            if orig_axes is None:
                mapped_ax = ax
            else:
                lead_orig = [i for i in range(arr.ndim) if i not in orig_axes]
                if ax not in lead_orig:
                    raise ValueError(f"level_axis={level_axis!r} overlaps horizontal axis")
                mapped_ax = lead_orig.index(ax)
            nlev_in = int(leading_shape[mapped_ax])
            level_axis = mapped_ax
        ak, bk = _resolve_hybrid_ab_for_mass_weighted(
            nlev=nlev_in,
            hybrid_coefficients=hybrid_coefficients,
            a=a,
            b=b,
        )
        if is_dataarray(raw_sp):
            from .._vertical.pressure import _normalize_surface_pressure

            sp_val = np.asarray(_normalize_surface_pressure(raw_sp).values)
        else:
            sp_val = np.asarray(raw_sp)
        if sp_val.shape == arr.shape[: len(sp_val.shape)] and orig_axes is not None and sp_val.shape != src_shape:
            sp_moved, _, _ = _move_horiz_to_end(sp_val, src_shape, axis if len(src_shape) == 1 else tuple(a - (arr.ndim - sp_val.ndim) for a in orig_axes))
        else:
            sp_moved = sp_val
        sp_flat, da_c, db_c, nlev, inner_stride = _resolve_hybrid_sp_layout(
            sp_moved,
            ak=ak,
            bk=bk,
            leading_shape=leading_shape,
            horiz_ndim=len(src_shape),
            lev_pos=level_axis,
            src_shape=src_shape,
            n_src=n_src,
        )

    flat_q = moved_c.reshape((n_src,)) if not leading_shape else moved_c.reshape((-1, n_src))
    mask_arg = _prepare_conservative_mask(
        raw_mask,
        src_shape=src_shape,
        leading_shape=leading_shape,
        n_src=n_src,
        axis=axis,
    )
    q_raw, dp_raw = _mass_weighted_core(
        flat_q,
        work_dtype,
        src_spec,
        tgt_spec,
        dp=flat_dp,
        sp=sp_flat,
        da=da_c,
        db=db_c,
        nlev=nlev,
        inner_stride=inner_stride,
        order=resolved_order,
        limiter=norm_limiter,
        mask_arg=mask_arg,
        policy=policy,
        empty_mode=empty_mode,
        empty_fill=empty_fill,
        return_dp=return_dp,
    )
    q_res = _restore_horiz_axes(q_raw.reshape(leading_shape + tgt_shape), tgt_shape, orig_axes, len(src_shape))
    if return_dp and dp_raw is not None:
        dp_res = _restore_horiz_axes(dp_raw.reshape(leading_shape + tgt_shape), tgt_shape, orig_axes, len(src_shape))
        return q_res, dp_res
    return q_res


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
    order: int | None = None,
    limiter: str | None = "barth_jespersen",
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
    and ``F/O/N/LL -> H`` with ``method="bilinear"``, ``"nearest"``, ``"conservative"``, or
    ``"conservative_2nd"``. Preserves native ``float32`` and ``float64`` dtypes.
    """
    norm_method = str(method).strip().lower().replace("-", "_")
    if norm_method in {"conservative", "gridbox", "area_weighted"}:
        if target_grid is None:
            raise ValueError("target_grid is required for conservative interpolation")
        return conservative_interpolate(
            values,
            source_grid=source_grid,
            target_grid=target_grid,
            order=1 if order is None else order,
            limiter=limiter,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            axis=axis,
            keep_attrs=keep_attrs,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
        )
    if norm_method in {"conservative_2nd", "conservative2nd", "gridbox_2nd", "area_weighted_2nd"}:
        if target_grid is None:
            raise ValueError("target_grid is required for conservative_2nd interpolation")
        if order is not None and int(order) != 2:
            raise ValueError(f"method={method!r} requires order=2, got order={order!r}")
        return conservative_interpolate(
            values,
            source_grid=source_grid,
            target_grid=target_grid,
            order=2,
            limiter=limiter,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            axis=axis,
            keep_attrs=keep_attrs,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
        )
    if order is not None:
        raise ValueError("order is only supported for HEALPix with conservative methods")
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
            f"HEALPix horizontal interpolation supports 'bilinear', 'nearest', 'conservative', or 'conservative_2nd', got {method!r}"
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
    "mass_weighted_conservative_interpolate",
]
