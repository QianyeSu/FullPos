"""Shared horizontal axis-layout, grid-geometry, mask, and xarray metadata helpers for interpolation."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from .._grid_utils import (
    _extract_cubed_sphere_da_dims,
    _extract_oriented_regular_da_data,
    _leading_coords,
    _move_horizontal_from_end,
    _move_horizontal_to_end,
    _normalize_horizontal_axes,
    _referenced_grid_mapping_names,
    _resolve_horizontal_axes,
    _resolve_regular_grid_orient,
    _restore_horizontal_order,
    _strip_grid_mapping_coords,
    is_grid_mapping_coord,
)
from .._mask_validation import coerce_bool_mask
from .._xarray_compat import is_dask_xarray, is_dataarray
from ..grids import (
    CubedSphereGrid,
    CurvilinearGrid,
    GaussianGrid,
    HealpixGrid,
    ProjectedGrid,
    RegularLatLonGrid,
    UnstructuredGrid,
    _cached_healpix_latlon_rad,
    _gaussian_latitudes_ecmwf_ro,
    _packed_latitudes_ro,
    _packed_latlon_rad_2pi_ro,
    _packed_longitudes_ro,
    _regular_latlon_axes_ro,
    _regular_longitudes_ro,
    gaussian_latitudes,
    parse_grid,
    regular_longitudes,
)
from ..metadata import (
    append_history,
    clear_grid_grib_attrs,
    format_regrid_history,
    preserve_source_grid_attrs,
)

if TYPE_CHECKING:
    import xarray as xr


def _normalize_axis(axis, ndim: int, horizontal_ndim: int) -> tuple[int, ...]:
    return _normalize_horizontal_axes(ndim, horizontal_ndim, axis)


def _move_horiz_to_end(
    arr: np.ndarray,
    expected_shape: tuple[int, ...],
    axis: int | tuple[int, ...] | None = -1,
) -> tuple[np.ndarray, tuple[int, ...], tuple[int, ...] | None]:
    return _move_horizontal_to_end(arr, expected_shape, axis)


_move_source_to_end = _move_horiz_to_end


def _restore_horiz_axes(
    arr: np.ndarray,
    target_shape: tuple[int, ...],
    original_axes: tuple[int, ...] | None,
    source_hndim: int,
) -> np.ndarray:
    if original_axes is None:
        return arr
    return _move_horizontal_from_end(arr, target_shape, original_axes, source_hndim)


def _grid_horiz_shape(grid) -> tuple[int, ...]:
    if isinstance(grid, str):
        grid = parse_grid(grid)
    if isinstance(grid, CubedSphereGrid):
        return (6, grid.n, grid.n)
    if isinstance(grid, (HealpixGrid, UnstructuredGrid)):
        return (grid.npoints,)
    if isinstance(grid, (CurvilinearGrid, ProjectedGrid)):
        return (grid.ny, grid.nx)
    if isinstance(grid, GaussianGrid):
        return (grid.size,) if grid.is_reduced else (grid.nlat, grid.work_nlon)
    if isinstance(grid, RegularLatLonGrid):
        return (grid.nlat, grid.nlon)
    raise ValueError(f"unsupported grid type: {type(grid).__name__}")


def _grid_size(grid) -> int:
    return int(np.prod(_grid_horiz_shape(grid)))


def _apply_lon_shift_and_nextafter_deg(
    lons_deg: np.ndarray,
    *,
    lon0: float = 0.0,
    nextafter_lon: bool = False,
) -> np.ndarray:
    eff = np.mod(lons_deg - lon0, 360.0) if lon0 != 0.0 else lons_deg
    if nextafter_lon:
        eff = np.nextafter(eff, np.inf)
    return eff


def _grid_latlon_rad_1d(
    grid,
    *,
    lon0: float = 0.0,
    nextafter_lon: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return 1D C-contiguous ``(lats_rad, lons_rad)`` in float64 for any supported grid."""
    if isinstance(grid, GaussianGrid):
        if grid.is_reduced:
            if lon0 == 0.0 and not nextafter_lon:
                return _packed_latlon_rad_2pi_ro(grid)
            lats_deg = _packed_latitudes_ro(grid)
            lons_deg = _apply_lon_shift_and_nextafter_deg(
                _packed_longitudes_ro(grid), lon0=lon0, nextafter_lon=nextafter_lon
            )
            return (
                np.ascontiguousarray(np.deg2rad(lats_deg), dtype=np.float64),
                np.ascontiguousarray(np.deg2rad(lons_deg), dtype=np.float64),
            )
        lats = np.deg2rad(_gaussian_latitudes_ecmwf_ro(grid.nlat))
        lons_deg = _apply_lon_shift_and_nextafter_deg(
            _regular_longitudes_ro(grid.work_nlon),
            lon0=lon0,
            nextafter_lon=nextafter_lon,
        )
        lons = np.deg2rad(lons_deg)
        return np.repeat(lats, lons.size), np.tile(lons, lats.size)

    if isinstance(grid, RegularLatLonGrid):
        lats_deg, lons_deg = _regular_latlon_axes_ro(grid)
        lons_deg = _apply_lon_shift_and_nextafter_deg(
            lons_deg, lon0=lon0, nextafter_lon=nextafter_lon
        )
        return (
            np.repeat(np.deg2rad(lats_deg), lons_deg.size),
            np.tile(np.deg2rad(lons_deg), lats_deg.size),
        )

    if isinstance(grid, HealpixGrid):
        lats_rad, lons_rad = _cached_healpix_latlon_rad(grid.nside, grid.order)
        if lon0 != 0.0 or nextafter_lon:
            lons_deg = _apply_lon_shift_and_nextafter_deg(
                np.rad2deg(lons_rad), lon0=lon0, nextafter_lon=nextafter_lon
            )
            lons_rad = np.ascontiguousarray(np.deg2rad(lons_deg), dtype=np.float64)
        return lats_rad, lons_rad

    if isinstance(grid, ProjectedGrid):
        lats_deg, lons_deg, _, _, _ = grid.latlon_and_rotation()
        lons_deg = _apply_lon_shift_and_nextafter_deg(
            lons_deg, lon0=lon0, nextafter_lon=nextafter_lon
        )
        return (
            np.ascontiguousarray(np.deg2rad(lats_deg).reshape(-1), dtype=np.float64),
            np.ascontiguousarray(np.deg2rad(lons_deg).reshape(-1), dtype=np.float64),
        )

    if isinstance(grid, (CubedSphereGrid, CurvilinearGrid, UnstructuredGrid)):
        lats_rad, lons_rad = grid.latlon_rad()
        if lon0 != 0.0 or nextafter_lon:
            lons_deg = _apply_lon_shift_and_nextafter_deg(
                np.rad2deg(lons_rad), lon0=lon0, nextafter_lon=nextafter_lon
            )
            lons_rad = np.deg2rad(lons_deg)
        return (
            np.ascontiguousarray(lats_rad, dtype=np.float64).reshape(-1),
            np.ascontiguousarray(lons_rad, dtype=np.float64).reshape(-1),
        )

    raise ValueError(f"unsupported grid type: {type(grid).__name__}")


_CF_LAT_ATTRS: dict[str, str] = {"standard_name": "latitude", "units": "degrees_north"}
_CF_LON_ATTRS: dict[str, str] = {"standard_name": "longitude", "units": "degrees_east"}


def _target_horiz_coords(target_grid) -> tuple[tuple[str, ...], dict[str, Any]]:
    """Return ``(horiz_dims, coords_dict)`` for any supported target grid."""
    if isinstance(target_grid, GaussianGrid):
        if target_grid.is_reduced:
            return (
                ("values",),
                {
                    "values": np.arange(target_grid.size),
                    "latitude": (
                        "values",
                        _packed_latitudes_ro(target_grid).copy(),
                        dict(_CF_LAT_ATTRS),
                    ),
                    "longitude": (
                        "values",
                        _packed_longitudes_ro(target_grid).copy(),
                        dict(_CF_LON_ATTRS),
                    ),
                },
            )
        return (
            ("latitude", "longitude"),
            {
                "latitude": (
                    "latitude",
                    gaussian_latitudes(target_grid.nlat),
                    dict(_CF_LAT_ATTRS),
                ),
                "longitude": (
                    "longitude",
                    regular_longitudes(target_grid.work_nlon),
                    dict(_CF_LON_ATTRS),
                ),
            },
        )
    if isinstance(target_grid, RegularLatLonGrid):
        return (
            ("latitude", "longitude"),
            {
                "latitude": ("latitude", target_grid.lat_values(), dict(_CF_LAT_ATTRS)),
                "longitude": (
                    "longitude",
                    target_grid.lon_values(),
                    dict(_CF_LON_ATTRS),
                ),
            },
        )
    if isinstance(target_grid, (HealpixGrid, UnstructuredGrid)):
        return (
            ("values",),
            {
                "values": np.arange(target_grid.npoints),
                "latitude": ("values", target_grid.lat_values(), dict(_CF_LAT_ATTRS)),
                "longitude": ("values", target_grid.lon_values(), dict(_CF_LON_ATTRS)),
            },
        )
    if isinstance(target_grid, ProjectedGrid):
        return (
            ("y", "x"),
            {
                "y": target_grid.y_values(),
                "x": target_grid.x_values(),
                "latitude": (("y", "x"), target_grid.lat_values(), dict(_CF_LAT_ATTRS)),
                "longitude": (
                    ("y", "x"),
                    target_grid.lon_values(),
                    dict(_CF_LON_ATTRS),
                ),
            },
        )
    if isinstance(target_grid, CurvilinearGrid):
        return (
            ("y", "x"),
            {
                "y": np.arange(target_grid.ny),
                "x": np.arange(target_grid.nx),
                "latitude": (("y", "x"), target_grid.lat_values(), dict(_CF_LAT_ATTRS)),
                "longitude": (
                    ("y", "x"),
                    target_grid.lon_values(),
                    dict(_CF_LON_ATTRS),
                ),
            },
        )
    if isinstance(target_grid, CubedSphereGrid):
        return (
            ("panel", "y", "x"),
            {
                "panel": np.arange(6),
                "y": np.arange(target_grid.n),
                "x": np.arange(target_grid.n),
                "latitude": (
                    ("panel", "y", "x"),
                    target_grid.lat_values(),
                    dict(_CF_LAT_ATTRS),
                ),
                "longitude": (
                    ("panel", "y", "x"),
                    target_grid.lon_values(),
                    dict(_CF_LON_ATTRS),
                ),
            },
        )
    raise TypeError(f"target_coords is not defined for {type(target_grid).__name__}")


def _target_horiz_vars(xr, target_grid) -> tuple[tuple[str, ...], dict[str, Any]]:
    dims, coords = _target_horiz_coords(target_grid)
    coord_vars: dict[str, Any] = {}
    for name, val in coords.items():
        if isinstance(val, tuple) and len(val) == 3:
            vdims, arr, vattrs = val
            vdims_t = (vdims,) if isinstance(vdims, str) else tuple(vdims)
            coord_vars[name] = xr.Variable(vdims_t, arr, attrs=dict(vattrs))
        elif isinstance(val, tuple) and len(val) == 2:
            vdims, arr = val
            vdims_t = (vdims,) if isinstance(vdims, str) else tuple(vdims)
            coord_vars[name] = xr.Variable(vdims_t, arr)
        else:
            coord_vars[name] = xr.Variable((name,), val)
    return dims, coord_vars


def _extract_da_horiz_dims(
    da: xr.DataArray,
    grid=None,
    *,
    expected_shape: tuple[int, ...] | None = None,
) -> tuple[tuple[str, ...], list[str]]:
    if isinstance(grid, CubedSphereGrid):
        return _extract_cubed_sphere_da_dims(da, grid)
    shape = _grid_horiz_shape(grid) if expected_shape is None else expected_shape
    if len(shape) == 1:
        size = shape[0]
        candidates = (
            "values",
            "points",
            "cell",
            "cells",
            "node",
            "nodes",
            "pixel",
            "pixels",
            "rgrid",
            *da.dims,
        )
        for dim in candidates:
            if dim in da.dims and da.sizes[dim] == size:
                dim_s = str(dim)
                return (dim_s,), [str(d) for d in da.dims if d != dim]
        raise ValueError(
            f"could not find 1D horizontal dimension of size {size} in {da.dims}"
        )

    if len(shape) == 2:
        if isinstance(grid, (ProjectedGrid, CurvilinearGrid)):
            pairs: tuple[tuple[str, str], ...] = (
                ("y", "x"),
                ("rlat", "rlon"),
                ("latitude", "longitude"),
                ("lat", "lon"),
                ("j", "i"),
                ("target_y", "target_x"),
            )
        else:
            pairs = (
                ("latitude", "longitude"),
                ("lat", "lon"),
                ("y", "x"),
                ("j", "i"),
                ("target_y", "target_x"),
            )
        is_regular = isinstance(grid, RegularLatLonGrid) or (
            isinstance(grid, GaussianGrid) and not grid.is_reduced
        )
        for d0, d1 in pairs:
            if d0 in da.dims and d1 in da.dims:
                dim_shape = (da.sizes[d0], da.sizes[d1])
                if dim_shape == shape or (
                    is_regular
                    and dim_shape == (shape[0], shape[1] + 1)
                    and _resolve_regular_grid_orient(da, (d0, d1), grid).drop_seam
                ):
                    return (d0, d1), [str(d) for d in da.dims if d not in (d0, d1)]
        if da.ndim >= 2 and da.shape[-2:] == shape:
            hdims = (str(da.dims[-2]), str(da.dims[-1]))
            return hdims, [str(d) for d in da.dims if str(d) not in hdims]
        if is_regular and da.ndim >= 2 and da.shape[-2:] == (shape[0], shape[1] + 1):
            hdims = (str(da.dims[-2]), str(da.dims[-1]))
            if _resolve_regular_grid_orient(da, hdims, grid).drop_seam:
                return hdims, [str(d) for d in da.dims if str(d) not in hdims]
        raise ValueError(
            f"could not identify 2D horizontal dims of shape {shape} in {da.dims}"
        )

    hndim = len(shape)
    if da.ndim >= hndim and da.shape[-hndim:] == shape:
        hdims_n = tuple(str(d) for d in da.dims[-hndim:])
        return hdims_n, [str(d) for d in da.dims if d not in hdims_n]
    raise ValueError(
        f"could not identify {hndim}D horizontal dims of shape {shape} in {da.dims}"
    )


def _prepare_horiz_aux_or_mask(
    raw,
    *,
    expected_shape: tuple[int, ...],
    npoints: int,
    name: str,
    dtype: Any = bool,
    threshold_float: bool = False,
    hdims: tuple[str, ...] | None = None,
    grid: Any = None,
) -> np.ndarray | None:
    """Prepare a 1D C-contiguous auxiliary or mask vector matching ``expected_shape`` or ``(npoints,)``."""
    if raw is None:
        return None
    if is_dataarray(raw):
        resolved_hdims: tuple[str, ...] | None = None
        aligned_da = raw
        if hdims is not None and raw.ndim == len(hdims) and set(raw.dims) == set(hdims):
            aligned_da = raw if tuple(raw.dims) == hdims else raw.transpose(*hdims)
            resolved_hdims = hdims
        elif raw.ndim == len(expected_shape) and raw.ndim >= 2:
            if isinstance(grid, CubedSphereGrid) or (
                grid is None
                and len(expected_shape) == 3
                and set(raw.dims) == {"panel", "y", "x"}
            ):
                canon = ("panel", "y", "x")
                if (
                    set(raw.dims) == set(canon)
                    and tuple(int(raw.sizes[d]) for d in canon) == expected_shape
                ):
                    aligned_da = (
                        raw if tuple(raw.dims) == canon else raw.transpose(*canon)
                    )
            else:
                try:
                    raw_hdims, raw_lead = _extract_da_horiz_dims(
                        raw, grid=grid, expected_shape=expected_shape
                    )
                except ValueError:
                    pass
                else:
                    if not raw_lead:
                        aligned_da = (
                            raw
                            if tuple(raw.dims) == raw_hdims
                            else raw.transpose(*raw_hdims)
                        )
                        resolved_hdims = raw_hdims
        if resolved_hdims is not None and grid is not None and len(resolved_hdims) == 2:
            raw_vals, _ = _extract_oriented_regular_da_data(
                aligned_da,
                resolved_hdims,
                grid,
                keep_lazy=False,
            )
        else:
            raw_vals = aligned_da.values
    else:
        raw_vals = raw
    arr = np.asarray(raw_vals)
    if arr.shape != expected_shape and arr.shape != (npoints,):
        raise ValueError(
            f"{name} shape {arr.shape} must match source shape {expected_shape} or ({npoints},)"
        )
    target_dtype = np.dtype(dtype)
    if target_dtype == np.bool_:
        if threshold_float and arr.dtype != np.bool_:
            if np.issubdtype(arr.dtype, np.floating):
                return np.ascontiguousarray(arr >= 0.5, dtype=bool).reshape((npoints,))
            return np.ascontiguousarray(arr != 0, dtype=bool).reshape((npoints,))
        return coerce_bool_mask(arr, name=name).reshape((npoints,))
    if arr.dtype == target_dtype and arr.flags.c_contiguous:
        return arr.reshape((npoints,))
    return np.ascontiguousarray(arr, dtype=target_dtype).reshape((npoints,))


def _align_labeled_mask(
    mask_da: xr.DataArray,
    *,
    expected_shape: tuple[int, ...],
    leading_shape: tuple[int, ...],
    hdims: tuple[str, ...] | None = None,
    leading_dims: list[str] | tuple[str, ...] | None = None,
    grid: Any = None,
    keep_lazy: bool = False,
) -> tuple[Any, bool]:
    """Align a ``DataArray`` mask to ``(*leading_dims, *hdims)`` or canonical ``expected_shape``.

    Returns ``(aligned_array_or_dask, has_leading_dims)``. Handles transposed spatial
    dimensions (including square grids), subset-of-leading-dims broadcasting, and
    canonical horizontal dim aliases (e.g. ``('lon', 'lat')`` vs ``('latitude', 'longitude')``).
    """

    def _extract(da_obj: xr.DataArray) -> Any:
        if keep_lazy and is_dask_xarray(da_obj):
            return da_obj.data
        return np.asarray(da_obj.values)

    def _broadcast_subset(
        aligned_da: xr.DataArray,
        sub_order: tuple[str, ...],
        target_full: tuple[str, ...],
    ) -> Any:
        raw = _extract(aligned_da)
        idx = tuple(slice(None) if d in sub_order else None for d in target_full)
        full_shape = (*leading_shape, *expected_shape)
        if hasattr(raw, "chunks"):
            import dask.array as lazy_mod

            return lazy_mod.broadcast_to(raw[idx], full_shape)
        return np.ascontiguousarray(np.broadcast_to(raw[idx], full_shape))

    if leading_dims is not None and hdims is not None:
        target_order = (*leading_dims, *hdims)
        m_dims = set(mask_da.dims)
        if m_dims == set(target_order):
            aligned = (
                mask_da
                if tuple(mask_da.dims) == target_order
                else mask_da.transpose(*target_order)
            )
            return _extract(aligned), bool(leading_dims)
        if m_dims == set(hdims):
            aligned = (
                mask_da if tuple(mask_da.dims) == hdims else mask_da.transpose(*hdims)
            )
            return _extract(aligned), False
        if (
            leading_dims
            and set(hdims).issubset(m_dims)
            and m_dims.issubset(set(target_order))
        ):
            sub_order = tuple(d for d in target_order if d in m_dims)
            aligned = (
                mask_da
                if tuple(mask_da.dims) == sub_order
                else mask_da.transpose(*sub_order)
            )
            return _broadcast_subset(aligned, sub_order, target_order), True

    n_src = int(np.prod(expected_shape))
    if mask_da.ndim == 1 and mask_da.size == n_src:
        return _extract(mask_da), False

    try:
        raw_hdims, raw_lead = _extract_da_horiz_dims(
            mask_da, grid=grid, expected_shape=expected_shape
        )
    except ValueError:
        raw_hdims, raw_lead = None, None

    if raw_hdims is not None and raw_lead is not None:
        if not raw_lead:
            aligned = (
                mask_da
                if tuple(mask_da.dims) == raw_hdims
                else mask_da.transpose(*raw_hdims)
            )
            return _extract(aligned), False
        if leading_dims is not None and set(raw_lead).issubset(set(leading_dims)):
            eff_lead = [d for d in leading_dims if d in raw_lead]
            sub_order = (*eff_lead, *raw_hdims)
            aligned = (
                mask_da
                if tuple(mask_da.dims) == sub_order
                else mask_da.transpose(*sub_order)
            )
            if len(eff_lead) == len(leading_dims):
                return _extract(aligned), True
            return _broadcast_subset(
                aligned, sub_order, (*leading_dims, *raw_hdims)
            ), True
        if (
            leading_dims is None
            and tuple(int(mask_da.sizes[d]) for d in raw_lead) == leading_shape
        ):
            sub_order = (*raw_lead, *raw_hdims)
            aligned = (
                mask_da
                if tuple(mask_da.dims) == sub_order
                else mask_da.transpose(*sub_order)
            )
            return _extract(aligned), True

    return _extract(mask_da), False


def _prepare_horiz_batch_mask(
    raw_mask,
    *,
    src_shape: tuple[int, ...],
    leading_shape: tuple[int, ...],
    n_src: int,
    axis: int | tuple[int, ...] = -1,
    da_dims: tuple[str, ...] | None = None,
    leading_dims: list[str] | None = None,
    hdims: tuple[str, ...] | None = None,
    grid: Any = None,
) -> np.ndarray | None:
    """Prepare 1D shared ``(n_src,)`` or 2D per-field ``(nfields, n_src)`` boolean mask."""
    if raw_mask is None:
        return None
    is_da_mask = is_dataarray(raw_mask)
    if is_da_mask:
        aligned_raw, _ = _align_labeled_mask(
            raw_mask,
            expected_shape=src_shape,
            leading_shape=leading_shape,
            hdims=hdims,
            leading_dims=leading_dims,
            grid=grid,
            keep_lazy=False,
        )
        m = np.asarray(aligned_raw)
    else:
        m = np.asarray(raw_mask)
        if (
            da_dims is not None
            and leading_dims is not None
            and hdims is not None
            and leading_shape
            and m.shape != src_shape
            and m.shape != (n_src,)
        ):
            target_order = (*leading_dims, *hdims)
            if da_dims != target_order:
                size_map = dict(
                    zip(target_order, leading_shape + src_shape, strict=False)
                )
                if m.shape == tuple(size_map[d] for d in da_dims):
                    perm = tuple(da_dims.index(d) for d in target_order)
                    m = np.transpose(m, perm)

    def _as_bool_flat(arr_in: np.ndarray, out_shape: tuple[int, ...]) -> np.ndarray:
        return coerce_bool_mask(arr_in, name="src_mask").reshape(out_shape)

    full_expected = leading_shape + src_shape
    nfields = 1 if not leading_shape else int(np.prod(leading_shape))

    if not is_da_mask and da_dims is None:
        hndim = len(src_shape)
        if not leading_shape and m.ndim == hndim and hndim > 1:
            norm_axes = _normalize_axis(axis, hndim, hndim)
            if norm_axes != tuple(range(hndim)):
                try:
                    moved_m, _, _ = _move_horiz_to_end(m, src_shape, norm_axes)
                except ValueError:
                    pass
                else:
                    return _as_bool_flat(moved_m, (n_src,))
        if leading_shape and m.ndim == len(full_expected):
            norm_axes = _normalize_axis(axis, m.ndim, hndim)
            if norm_axes != tuple(range(len(leading_shape), m.ndim)):
                try:
                    moved_m, moved_lead, _ = _move_horiz_to_end(m, src_shape, norm_axes)
                except ValueError:
                    pass
                else:
                    if moved_lead == leading_shape:
                        return _as_bool_flat(moved_m, (nfields, n_src))

    if m.shape == src_shape or m.shape == (n_src,):
        return _as_bool_flat(m, (n_src,))

    if leading_shape and (
        m.shape == full_expected
        or m.shape == (nfields, n_src)
        or m.shape == (*leading_shape, n_src)
        or m.shape == (nfields, *src_shape)
    ):
        return _as_bool_flat(m, (nfields, n_src))

    raise ValueError(
        f"src_mask shape {m.shape} does not match source horizontal shape {src_shape} "
        f"or full batch shape {full_expected}"
    )


def _build_grid_attr_patch(
    src_parsed,
    tgt_parsed,
    *,
    tgt_patch: dict[str, Any],
    method_label: str,
) -> tuple[dict[str, Any], str]:
    patch: dict[str, Any] = {}
    if isinstance(src_parsed, GaussianGrid):
        patch.update(preserve_source_grid_attrs({}, src_parsed))
    patch.update(tgt_patch)
    patch["fullpos_regrid_method"] = method_label
    history_line = append_history(
        {},
        format_regrid_history(
            source_grid=src_parsed,
            target_grid=tgt_parsed,
            method=method_label,
            chunk_size=None,
        ),
    )["history"]
    return patch, history_line


def _apply_var_attrs_patch(
    source_attrs: Mapping[str, Any],
    *,
    grid_patch: dict[str, Any],
    history_line: str,
    keep_attrs: bool,
) -> dict[str, Any]:
    if not keep_attrs or not source_attrs:
        out = dict(grid_patch)
        out["history"] = history_line
        return out
    out = clear_grid_grib_attrs(source_attrs)
    out.update(grid_patch)
    prev = out.get("history")
    out["history"] = f"{history_line}\n{prev}" if prev else history_line
    return out


def _finalize_dataset_coords_and_attrs(
    values: xr.Dataset,
    *,
    data_vars: dict[str, Any],
    used_dims: set[str],
    replaced_hdims: set[str],
    ds_coords: dict[str, Any],
    ds_refs: set[str] | None,
    source_grid,
    tgt_parsed,
    method_label: str,
    keep_attrs: bool,
) -> dict[str, Any]:
    for cname, coord in values.coords.items():
        cname_str = str(cname)
        if cname_str in ds_coords:
            continue
        c_dims = {str(d) for d in coord.dims}
        if c_dims & replaced_hdims:
            continue
        if not c_dims.issubset(used_dims):
            continue
        if coord.ndim == 0 and is_grid_mapping_coord(
            cname_str, coord, referenced_names=ds_refs
        ):
            continue
        ds_coords[cname_str] = coord.variable

    ds_attrs = clear_grid_grib_attrs(values.attrs) if keep_attrs else {}
    return append_history(
        ds_attrs,
        format_regrid_history(
            source_grid=source_grid or "inferred",
            target_grid=tgt_parsed,
            method=method_label,
            chunk_size=None,
            variables=list(data_vars),
        ),
    )


def _copy_non_horiz_coords(
    source: xr.Dataset,
    target: xr.Dataset,
    *,
    horiz_dims: Iterable[str] = ("values", "latitude", "longitude"),
    drop_grid_mapping: bool = True,
) -> None:
    horiz_set = set(horiz_dims)
    referenced = _referenced_grid_mapping_names(source) if drop_grid_mapping else None
    for name, coord in source.coords.items():
        if not set(coord.dims).isdisjoint(horiz_set):
            continue
        if (
            drop_grid_mapping
            and coord.ndim == 0
            and is_grid_mapping_coord(name, coord, referenced_names=referenced)
        ):
            continue
        target.coords[name] = getattr(coord, "variable", coord)


def _copy_skipped_non_horiz_vars(
    source: xr.Dataset,
    target: xr.Dataset,
    *,
    keep_attrs: bool,
    referenced_names: set[str] | None = None,
) -> None:
    ds_refs = (
        _referenced_grid_mapping_names(source)
        if referenced_names is None
        else referenced_names
    )
    for name, da in source.data_vars.items():
        if name in target.data_vars:
            continue
        if is_grid_mapping_coord(name, da, referenced_names=ds_refs):
            continue
        nh = _strip_grid_mapping_coords(da, referenced_names=ds_refs)
        if not keep_attrs:
            nh = nh.copy(deep=False)
            nh.attrs = {}
        target[name] = nh


__all__ = [
    "_apply_lon_shift_and_nextafter_deg",
    "_apply_var_attrs_patch",
    "_build_grid_attr_patch",
    "_copy_non_horiz_coords",
    "_copy_skipped_non_horiz_vars",
    "_extract_da_horiz_dims",
    "_finalize_dataset_coords_and_attrs",
    "_grid_horiz_shape",
    "_grid_latlon_rad_1d",
    "_grid_size",
    "_leading_coords",
    "_move_horiz_to_end",
    "_move_horizontal_from_end",
    "_move_horizontal_to_end",
    "_move_source_to_end",
    "_normalize_axis",
    "_prepare_horiz_aux_or_mask",
    "_prepare_horiz_batch_mask",
    "_resolve_horizontal_axes",
    "_restore_horiz_axes",
    "_restore_horizontal_order",
    "_target_horiz_coords",
    "_target_horiz_vars",
]
