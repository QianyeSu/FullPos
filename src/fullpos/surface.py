from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ._xarray_compat import import_xarray, is_dataarray, is_dataset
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
    return parse_grid(grid)


def masked_regrid_values(
    values,
    *,
    source_grid: str | GaussianGrid | RegularLatLonGrid,
    target_grid: str | GaussianGrid | RegularLatLonGrid,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | None = 64,
    missing_value=None,
    method: str = "bilinear",
    shape_preserving: bool = False,
    source_mask=None,
    target_mask=None,
    average_radius: int = 1,
    fallback_radius: int = 0,
) -> np.ndarray:
    """Regrid NumPy-like values with native Pure-Rust OpenIFS CY49R1 mask-aware interpolation.

    Uses ``SUHOWLSM``/``FPINT4X`` (for ``bilinear``), ``SUHOWLSM`` 12-point (for
    ``quadratic12``), or ``FPAVG``/``FPNEAR`` (for ``average``/``nearest``) with
    native ``NaN``/``missing_value``/boolean-mask awareness, ``SLEXTPOL`` polar
    interpolation, and optional nearest-valid ``fallback_radius``.
    """
    src_grid = _ensure_surface_grid(source_grid)
    tgt_grid = _ensure_surface_grid(target_grid)
    arr = np.asarray(values)
    expected_shape = _horizontal_shape(src_grid)
    horizontal_ndim = len(expected_shape)
    moved, leading_shape, original_axes = _move_horizontal_to_end(arr, expected_shape, axis)
    flat = moved.reshape((-1, src_grid.size))

    flat_src_mask = None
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
    chunk_size: int | None = 64,
    missing_value=None,
    keep_attrs: bool = True,
    method: str = "bilinear",
    shape_preserving: bool = False,
    source_mask=None,
    target_mask=None,
    average_radius: int = 1,
    fallback_radius: int = 0,
) -> xr.DataArray:
    """Regrid an xarray DataArray with native Pure-Rust OpenIFS mask-aware interpolation."""
    src_grid = _ensure_surface_grid(source_grid)
    tgt_grid = _ensure_surface_grid(target_grid)
    if src_grid.is_reduced:
        horizontal_dims = (_find_packed_dim(obj, src_grid),)
        leading_dims = [dim for dim in obj.dims if dim not in horizontal_dims]
    else:
        horizontal_dims = ("latitude", "longitude")
        leading_dims = [dim for dim in obj.dims if dim not in horizontal_dims]
        if "latitude" not in obj.dims or "longitude" not in obj.dims:
            raise ValueError("regular input must have latitude and longitude dims")

    target_dims = (*leading_dims, *horizontal_dims)
    transposed = obj if obj.dims == target_dims else obj.transpose(*target_dims)
    leading_shape = transposed.shape[: len(leading_dims)]
    raw_vals = np.asarray(transposed.values)
    if not raw_vals.flags.c_contiguous:
        val_dtype = np.float32 if raw_vals.dtype == np.float32 else np.float64
        raw_vals = np.ascontiguousarray(raw_vals, dtype=val_dtype)
    flat = raw_vals.reshape((-1, src_grid.size))

    flat_src_mask = None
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
    )
    target_shape = _horizontal_shape(tgt_grid)
    stacked = out.reshape(leading_shape + target_shape)

    if tgt_grid.is_reduced:
        dims = tuple(leading_dims) + ("values",)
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
    chunk_size: int | None = 64,
    missing_value=None,
    method: str = "bilinear",
    shape_preserving: bool = False,
    source_mask=None,
    target_mask=None,
    average_radius: int = 1,
    fallback_radius: int = 0,
) -> np.ndarray:
    """Chunk a flattened field batch for native Pure-Rust masked horizontal interpolation."""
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
    if tgt_grid.is_reduced:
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
    flat_static_mask = None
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

    slices = list(_chunk_slices(arr.shape[0], chunk_size))
    single_chunk = len(slices) == 1
    out_all = None if single_chunk else np.empty((arr.shape[0],) + tgt_shape, dtype=val_dtype)
    for start, stop in slices:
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
                mreg = src_mask_arr[start:stop].reshape((stop - start, src_grid.nlat, src_grid.work_nlon))
                if flip_lat:
                    mreg = mreg[:, ::-1, :]
                if flip_lon:
                    mreg = mreg[:, :, ::-1]
                if drop_seam:
                    mreg = mreg[:, :, :-1]
                block_mask = np.ascontiguousarray(mreg, dtype=bool).reshape((stop - start, nsrc_n))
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
        )
        if single_chunk:
            return chunk_out
        assert out_all is not None
        out_all[start:stop] = chunk_out

    assert out_all is not None
    return out_all


def _chunk_slices(nfield: int, chunk_size: int | None):
    if chunk_size is None:
        yield 0, nfield
        return
    chunk = int(chunk_size)
    if chunk <= 0:
        raise ValueError("chunk_size must be a positive integer or None")
    for start in range(0, nfield, chunk):
        yield start, min(start + chunk, nfield)


def _horizontal_shape(grid: GaussianGrid) -> tuple[int, ...]:
    if grid.is_reduced:
        return (grid.size,)
    return (grid.nlat, grid.work_nlon)


def _move_horizontal_to_end(
    arr: np.ndarray,
    expected_shape: tuple[int, ...],
    axis: int | tuple[int, ...],
) -> tuple[np.ndarray, tuple[int, ...], tuple[int, ...] | None]:
    horizontal_ndim = len(expected_shape)
    if horizontal_ndim == 1:
        axes = (int(axis),)
    elif isinstance(axis, tuple):
        axes = tuple(int(v) for v in axis)
    elif int(axis) == -1:
        axes = tuple(range(arr.ndim - horizontal_ndim, arr.ndim))
    else:
        raise ValueError(
            "regular Gaussian input uses two horizontal dimensions; pass axis=(lat_axis, lon_axis)"
        )

    axes = tuple(a + arr.ndim if a < 0 else a for a in axes)
    if len(axes) != horizontal_ndim or len(set(axes)) != horizontal_ndim:
        raise ValueError(f"axis must identify {horizontal_ndim} horizontal dimension(s)")
    if any(a < 0 or a >= arr.ndim for a in axes):
        raise ValueError("axis is out of bounds")
    actual_shape = tuple(arr.shape[a] for a in axes)
    if actual_shape != expected_shape:
        raise ValueError(f"horizontal shape must be {expected_shape}, got {actual_shape}")
    leading_axes = tuple(i for i in range(arr.ndim) if i not in axes)
    perm = leading_axes + axes
    if perm == tuple(range(arr.ndim)):
        leading_shape = arr.shape[: arr.ndim - horizontal_ndim]
        return arr, leading_shape, None
    moved = np.transpose(arr, perm)
    leading_shape = moved.shape[: arr.ndim - horizontal_ndim]
    return moved, leading_shape, axes


def _move_horizontal_from_end(
    arr: np.ndarray,
    target_horizontal_shape: tuple[int, ...],
    original_axes: tuple[int, ...],
    source_horizontal_ndim: int,
) -> np.ndarray:
    target_horizontal_ndim = len(target_horizontal_shape)
    leading_count = arr.ndim - target_horizontal_ndim
    input_ndim = leading_count + source_horizontal_ndim
    source_axes = tuple(axis if axis >= 0 else axis + input_ndim for axis in original_axes)
    leading_source_axes = [axis for axis in range(input_ndim) if axis not in source_axes]
    leading_result_axes = list(range(leading_count))
    target_result_axes = list(range(leading_count, arr.ndim))
    result_axis_by_label = dict(zip(leading_source_axes, leading_result_axes))
    insert_at = min(source_axes)
    desired_labels = []
    inserted_target = False
    for axis in range(input_ndim):
        if axis == insert_at:
            desired_labels.extend(("target", idx) for idx in range(target_horizontal_ndim))
            inserted_target = True
        if axis not in source_axes:
            desired_labels.append(("leading", axis))
    if not inserted_target:
        desired_labels.extend(("target", idx) for idx in range(target_horizontal_ndim))

    output_order = []
    for kind, value in desired_labels:
        if kind == "target":
            output_order.append(target_result_axes[value])
        else:
            output_order.append(result_axis_by_label[value])
    return np.transpose(arr, output_order)


def _find_packed_dim(obj: xr.DataArray, grid: GaussianGrid) -> str:
    for dim in obj.dims:
        if obj.sizes[dim] == grid.size:
            return dim
    raise ValueError(f"could not find packed reduced dimension with size {grid.size}")


def _leading_coords(obj: xr.DataArray, leading_dims: list[str]) -> dict:
    leading_set = set(leading_dims)
    return {
        name: coord
        for name, coord in obj.coords.items()
        if set(coord.dims).issubset(leading_set)
    }


def _packed_latitudes(grid: GaussianGrid) -> np.ndarray:
    return _packed_latitudes_ro(grid).copy()


def _packed_longitudes(grid: GaussianGrid) -> np.ndarray:
    return _packed_longitudes_ro(grid).copy()


def _output_attrs(
    attrs,
    source_grid: GaussianGrid | RegularLatLonGrid,
    target_grid: GaussianGrid | RegularLatLonGrid,
    *,
    keep_attrs: bool,
    method: str,
    chunk_size: int | None,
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


def _as_numpy_or_none(val):
    if val is None:
        return None
    return val.values if is_dataarray(val) else np.asarray(val)


def _wrap_like_xarray(arr: np.ndarray, template, name: str | None = None):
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
):
    """Apply OpenIFS CY49R1 surface/screen-level orography-difference corrections.

    Adjusts any supplied combination of ``sp`` (hydrostatic surface pressure),
    ``t2m`` / ``ts`` (lapse-rate adjustment ``RDTDZ1 * delta_z``), and ``q2m`` / ``rh2m``
    (RH-preserving moisture adjustment under ``FOEEWM`` saturation cap).

    Accepts NumPy arrays or xarray DataArrays (returns matching array/DataArray entries
    in a ``dict``; exact identity when ``target_orography == source_orography``).
    """
    from .interpolation.kernels import correct_surface_orography_kernel

    raw = correct_surface_orography_kernel(
        _as_numpy_or_none(source_orography),
        _as_numpy_or_none(target_orography),
        sp=_as_numpy_or_none(sp),
        t2m=_as_numpy_or_none(t2m),
        ts=_as_numpy_or_none(ts),
        q2m=_as_numpy_or_none(q2m),
        rh2m=_as_numpy_or_none(rh2m),
        lapse_rate=lapse_rate,
        orography_is_geopotential=orography_is_geopotential,
        water_only=water_only,
        clip_humidity=clip_humidity,
        rh_percent=rh_percent,
    )
    templates = {"sp": sp, "t2m": t2m, "ts": ts, "q2m": q2m, "rh2m": rh2m}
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

    lsm_arr = _as_numpy_or_none(lsm)
    ts_arr = _as_numpy_or_none(surface_temperature)

    if is_dataset(fields):
        xr = import_xarray()
        out_ds = xr.Dataset(attrs=dict(fields.attrs))
        for name, da in fields.data_vars.items():
            kind = (field_kinds or {}).get(name, field_kind or str(name))
            clipped = clip_physical_field_kernel(
                da.values,
                kind,
                lsm=lsm_arr,
                surface_temperature=ts_arr,
                min_val=min_val,
                max_val=max_val,
                sea_val=sea_val,
                threshold=threshold,
            )
            out_ds[name] = _wrap_like_xarray(clipped, da, name=str(name))
        return out_ds

    if isinstance(fields, dict):
        out_dict = {}
        for name, val in fields.items():
            kind = (field_kinds or {}).get(name, field_kind or str(name))
            clipped = clip_physical_field_kernel(
                _as_numpy_or_none(val),
                kind,
                lsm=lsm_arr,
                surface_temperature=ts_arr,
                min_val=min_val,
                max_val=max_val,
                sea_val=sea_val,
                threshold=threshold,
            )
            out_dict[name] = _wrap_like_xarray(clipped, val, name=str(name))
        return out_dict

    if field_kind is None:
        if is_dataarray(fields) and fields.name:
            field_kind = str(fields.name)
        else:
            raise ValueError("field_kind is required when clipping a single array")
    clipped = clip_physical_field_kernel(
        _as_numpy_or_none(fields),
        field_kind,
        lsm=lsm_arr,
        surface_temperature=ts_arr,
        min_val=min_val,
        max_val=max_val,
        sea_val=sea_val,
        threshold=threshold,
    )
    return _wrap_like_xarray(clipped, fields)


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
):
    """Diagnose screen-level 2 m (``t2m``, ``q2m``, ``rh2m``) and 10 m (``u10m``, ``v10m``,
    ``wind_speed_10m``) fields via OpenIFS ``FPACHMT`` Monin–Obukhov surface-layer similarity.

    Accepts NumPy arrays or xarray DataArrays (returning a ``dict`` of arrays or an
    ``xarray.Dataset`` when ``t_low`` is an ``xarray.DataArray``).
    """
    from .interpolation.kernels import diagnose_surface_achmt_kernel

    raw = diagnose_surface_achmt_kernel(
        _as_numpy_or_none(t_low),
        _as_numpy_or_none(q_low),
        _as_numpy_or_none(u_low),
        _as_numpy_or_none(v_low),
        _as_numpy_or_none(ts),
        _as_numpy_or_none(qs),
        _as_numpy_or_none(z0m),
        _as_numpy_or_none(z0h),
        z_low=_as_numpy_or_none(z_low),
        p_surf=_as_numpy_or_none(p_surf),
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


def modify_precipitation_field(
    values,
    *,
    source_grid: str | GaussianGrid | RegularLatLonGrid | None = None,
    source_pl=None,
    axis: int | tuple[int, ...] | None = None,
    keep_attrs: bool = True,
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
    from . import _ectrans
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
            leading_dims = [d for d in values.dims if d not in hdims]
            target_dims = (*leading_dims, *hdims)
            transposed = values if values.dims == target_dims else values.transpose(*target_dims)
            lead_shape = transposed.shape[: len(leading_dims)]
            raw = np.asarray(transposed.values)
            work_dtype = np.float32 if raw.dtype == np.float32 else np.float64
            arr_c = raw if (raw.dtype == work_dtype and raw.flags.c_contiguous) else np.ascontiguousarray(raw, dtype=work_dtype)
            flat = arr_c.reshape((npts,)) if not lead_shape else arr_c.reshape((-1, npts))
            res = np.asarray(_ectrans.modify_precipitation_field(flat, source_pl=pl_arr)).reshape(lead_shape + (npts,))
        else:
            if "latitude" in values.dims and "longitude" in values.dims:
                hdims = ("latitude", "longitude")
            elif "lat" in values.dims and "lon" in values.dims:
                hdims = ("lat", "lon")
            elif values.ndim >= 2:
                hdims = (values.dims[-2], values.dims[-1])
            else:
                raise ValueError("regular modify_precipitation_field requires at least 2D input")
            leading_dims = [d for d in values.dims if d not in hdims]
            target_dims = (*leading_dims, *hdims)
            transposed = values if values.dims == target_dims else values.transpose(*target_dims)
            lead_shape = transposed.shape[: len(leading_dims)]
            nlat, nlon = transposed.shape[-2], transposed.shape[-1]
            raw = np.asarray(transposed.values)
            work_dtype = np.float32 if raw.dtype == np.float32 else np.float64
            arr_c = raw if (raw.dtype == work_dtype and raw.flags.c_contiguous) else np.ascontiguousarray(raw, dtype=work_dtype)
            flat = arr_c.reshape((nlat, nlon)) if not lead_shape else arr_c.reshape((-1, nlat, nlon))
            res = np.asarray(_ectrans.modify_precipitation_field(flat)).reshape(lead_shape + (nlat, nlon))

        xr = import_xarray()
        out_da = xr.DataArray(
            res,
            dims=tuple(leading_dims) + hdims,
            coords=transposed.coords,
            name=values.name,
            attrs=dict(values.attrs) if keep_attrs else {},
        )
        return out_da if out_da.dims == values.dims else out_da.transpose(*values.dims)

    # NumPy array path
    pl_arr = None
    if source_pl is not None:
        pl_arr = np.asarray(source_pl, dtype=np.int32).reshape(-1)
    elif source_grid is not None:
        grid = _ensure_surface_grid(source_grid)
        if isinstance(grid, GaussianGrid) and grid.is_reduced and grid.pl is not None:
            pl_arr = np.asarray(grid.pl, dtype=np.int32)

    arr = np.asarray(values)
    work_dtype = np.float32 if arr.dtype == np.float32 else np.float64
    if pl_arr is not None:
        npts = int(pl_arr.sum())
        ax = -1 if axis is None else int(axis)
        moved = np.moveaxis(arr, ax, -1) if ax not in (-1, arr.ndim - 1) else arr
        if moved.shape[-1] != npts:
            raise ValueError(f"packed axis size {moved.shape[-1]} does not match sum(source_pl)={npts}")
        lead_shape = moved.shape[:-1]
        arr_c = moved if (moved.dtype == work_dtype and moved.flags.c_contiguous) else np.ascontiguousarray(moved, dtype=work_dtype)
        flat = arr_c.reshape((npts,)) if not lead_shape else arr_c.reshape((-1, npts))
        res = np.asarray(_ectrans.modify_precipitation_field(flat, source_pl=pl_arr)).reshape(lead_shape + (npts,))
        return np.moveaxis(res, -1, ax) if ax not in (-1, arr.ndim - 1) else res

    if arr.ndim < 2:
        raise ValueError("regular modify_precipitation_field requires at least 2D array (nlat, nlon) or source_pl")
    if axis is not None:
        axes = tuple(int(a) + arr.ndim if int(a) < 0 else int(a) for a in axis)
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
    arr_c = moved if (moved.dtype == work_dtype and moved.flags.c_contiguous) else np.ascontiguousarray(moved, dtype=work_dtype)
    flat = arr_c.reshape((nlat, nlon)) if not lead_shape else arr_c.reshape((-1, nlat, nlon))
    res = np.asarray(_ectrans.modify_precipitation_field(flat)).reshape(lead_shape + (nlat, nlon))
    if axes is not None:
        inv = np.argsort(lead_axes + axes)
        return np.transpose(res, inv)
    return res
