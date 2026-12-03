from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ._xarray_compat import import_xarray, is_dataarray, is_dataset
from .grids import (
    GaussianGrid,
    RegularLatLonGrid,
    gaussian_latitudes,
    grid_latitudes,
    grid_longitudes,
    parse_grid,
    regular_longitudes,
)
from .metadata import append_history, format_regrid_history, preserve_source_grid_attrs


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

    transposed = obj.transpose(*leading_dims, *horizontal_dims)
    leading_shape = transposed.shape[: len(leading_dims)]
    flat = np.asarray(transposed.values).reshape((-1, src_grid.size))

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

    val_dtype = np.float32 if arr.dtype == np.float32 else np.float64
    source_lats = grid_latitudes(src_grid)
    source_lons = None if src_grid.is_reduced else grid_longitudes(src_grid)
    source_pl = np.asarray(src_grid.pl, dtype=np.int32) if src_grid.is_reduced else None

    if tgt_grid.is_reduced:
        tgt_lats = _packed_latitudes(tgt_grid)
        tgt_lons = _packed_longitudes(tgt_grid)
        tgt_shape = (tgt_grid.size,)
    else:
        tlat_1d = grid_latitudes(tgt_grid)
        tlon_1d = grid_longitudes(tgt_grid)
        tgt_lats, tgt_lons = np.meshgrid(tlat_1d, tlon_1d, indexing="ij")
        tgt_shape = (tgt_grid.nlat, tgt_grid.work_nlon)

    tgt_mask_arr = None
    if target_mask is not None:
        raw_tm = target_mask.values if is_dataarray(target_mask) else target_mask
        tgt_mask_arr = np.asarray(raw_tm, dtype=bool).reshape(tgt_shape)

    normalized = str(method).lower().replace("-", "_")
    monotonic = bool(
        shape_preserving
        or normalized in {"fpint12_monotonic", "monotonic", "monotonic12", "quadratic12_monotonic"}
    )
    kslwide = int(average_radius)

    src_mask_arr = None if source_mask is None else np.asarray(source_mask, dtype=bool)
    per_field_mask = src_mask_arr is not None and src_mask_arr.ndim == 2

    from .interpolation.kernels import horizontal_masked_regular_kernel_batch

    chunks = []
    for start, stop in _chunk_slices(arr.shape[0], chunk_size):
        block = np.ascontiguousarray(arr[start:stop], dtype=val_dtype)
        if src_grid.is_reduced:
            block_in = block
            block_mask = (
                None
                if src_mask_arr is None
                else (src_mask_arr[start:stop] if per_field_mask else src_mask_arr)
            )
        else:
            block_in = block.reshape((stop - start, src_grid.nlat, src_grid.work_nlon))
            if src_mask_arr is None:
                block_mask = None
            elif per_field_mask:
                block_mask = src_mask_arr[start:stop].reshape(
                    (stop - start, src_grid.nlat, src_grid.work_nlon)
                )
            else:
                block_mask = src_mask_arr.reshape((src_grid.nlat, src_grid.work_nlon))

        chunk_out = horizontal_masked_regular_kernel_batch(
            block_in,
            source_lats=source_lats,
            source_lons=source_lons,
            source_pl=source_pl,
            target_lats=tgt_lats,
            target_lons=tgt_lons,
            method=method,
            monotonic=monotonic,
            kslwide=kslwide,
            source_mask=block_mask,
            target_mask=tgt_mask_arr,
            missing_value=missing_value,
            fallback_radius=int(fallback_radius),
        )
        chunks.append(chunk_out)

    if len(chunks) == 1:
        return chunks[0]
    return np.concatenate(chunks, axis=0)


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
    moved = np.transpose(arr, leading_axes + axes)
    leading_shape = moved.shape[: arr.ndim - horizontal_ndim]
    if axes == tuple(range(arr.ndim - horizontal_ndim, arr.ndim)):
        return moved, leading_shape, None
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
    coords = {}
    for name, coord in obj.coords.items():
        if set(coord.dims).issubset(set(leading_dims)):
            coords[name] = coord
    return coords


def _packed_latitudes(grid: GaussianGrid) -> np.ndarray:
    assert grid.pl is not None
    lats = gaussian_latitudes(grid.nlat)
    return np.repeat(lats, np.asarray(grid.pl, dtype=np.int64))


def _packed_longitudes(grid: GaussianGrid) -> np.ndarray:
    assert grid.pl is not None
    rows = [regular_longitudes(int(row_nlon)) for row_nlon in grid.pl]
    return np.concatenate(rows)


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
    if isinstance(target_grid, RegularLatLonGrid):
        lats = target_grid.lat_values()
        lons = target_grid.lon_values()
        out["GRIB_gridType"] = "regular_ll"
        out["GRIB_numberOfPoints"] = target_grid.size
        out["GRIB_iDirectionIncrementInDegrees"] = (
            float(abs(lons[1] - lons[0])) if lons.size > 1 else 360.0
        )
        out["GRIB_jDirectionIncrementInDegrees"] = (
            float(abs(lats[1] - lats[0])) if lats.size > 1 else 180.0
        )
        out.pop("GRIB_pl", None)
        out.pop("GRIB_N", None)
    else:
        out["GRIB_N"] = target_grid.n
        out["GRIB_gridType"] = "reduced_gg" if target_grid.is_reduced else "regular_gg"
        out["GRIB_numberOfPoints"] = target_grid.size
        if target_grid.is_reduced:
            out["GRIB_pl"] = np.asarray(target_grid.pl, dtype=np.int64)
        else:
            out.pop("GRIB_pl", None)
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
            transposed = values.transpose(*leading_dims, *hdims)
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
            transposed = values.transpose(*leading_dims, *hdims)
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
        return out_da.transpose(*values.dims)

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
        moved = np.transpose(arr, lead_axes + axes)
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
