"""ECMWF MIR 1st/2nd-order area-weighted conservative regridding, mass-weighted tracers, and HEALPix helpers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal, overload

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


def grid_to_conservative_spec(grid) -> dict[str, Any]:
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
    axes: tuple[int, ...]
    if hndim == 1:
        if isinstance(axis, tuple):
            if len(axis) != 1:
                raise ValueError(f"invalid horizontal axis={axis!r} for 1D grid")
            axes = (int(axis[0]),)
        else:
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
                dim_s = str(dim)
                return (dim_s,), [str(d) for d in da.dims if d != dim]
        raise ValueError(f"could not find 1D horizontal dimension of size {size} in {da.dims}")
    hdims: tuple[str, ...]
    if "latitude" in da.dims and "longitude" in da.dims:
        hdims = ("latitude", "longitude")
    elif "lat" in da.dims and "lon" in da.dims:
        hdims = ("lat", "lon")
    elif da.ndim >= 2 and da.shape[-2:] == _grid_horiz_shape(grid):
        hdims = (str(da.dims[-2]), str(da.dims[-1]))
    else:
        raise ValueError(f"could not identify 2D horizontal dims for {grid!r} in {da.dims}")
    return hdims, [str(d) for d in da.dims if d not in hdims]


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


def _target_horiz_vars(xr, target_grid) -> tuple[tuple[str, ...], dict[str, Any]]:
    if isinstance(target_grid, HealpixGrid):
        dims: tuple[str, ...] = ("values",)
        coord_vars: dict[str, Any] = {
            "values": xr.Variable(("values",), np.arange(target_grid.npoints)),
            "latitude": xr.Variable(("values",), target_grid.lat_values()),
            "longitude": xr.Variable(("values",), target_grid.lon_values()),
        }
        return dims, coord_vars
    if isinstance(target_grid, GaussianGrid) and target_grid.is_reduced:
        dims = ("values",)
        coord_vars = {
            "values": xr.Variable(("values",), np.arange(target_grid.size)),
            "latitude": xr.Variable(("values",), _packed_latitudes_ro(target_grid).copy()),
            "longitude": xr.Variable(("values",), _packed_longitudes_ro(target_grid).copy()),
        }
        return dims, coord_vars
    if isinstance(target_grid, CubedSphereGrid):
        dims = ("panel", "y", "x")
        coord_vars = {
            "panel": xr.Variable(("panel",), np.arange(6)),
            "y": xr.Variable(("y",), np.arange(target_grid.n)),
            "x": xr.Variable(("x",), np.arange(target_grid.n)),
            "latitude": xr.Variable(("panel", "y", "x"), target_grid.lat_values()),
            "longitude": xr.Variable(("panel", "y", "x"), target_grid.lon_values()),
        }
        return dims, coord_vars
    if isinstance(target_grid, ProjectedGrid):
        dims = ("y", "x")
        coord_vars = {
            "y": xr.Variable(("y",), target_grid.y_values()),
            "x": xr.Variable(("x",), target_grid.x_values()),
            "latitude": xr.Variable(("y", "x"), target_grid.lat_values()),
            "longitude": xr.Variable(("y", "x"), target_grid.lon_values()),
        }
        return dims, coord_vars
    dims = ("latitude", "longitude")
    coord_vars = {
        "latitude": xr.Variable(("latitude",), grid_latitudes(target_grid)),
        "longitude": xr.Variable(("longitude",), grid_longitudes(target_grid)),
    }
    return dims, coord_vars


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


def _normalize_property_preservation(
    property_preservation: str | None,
    bounds: str,
    min_val: float | None,
    max_val: float | None,
) -> tuple[str | None, str, float | None, float | None]:
    if property_preservation is None:
        norm_pp: str | None = None
    elif isinstance(property_preservation, str):
        key = property_preservation.strip().lower().replace("-", "_")
        if key in {"none", "off"}:
            norm_pp = None
        elif key in {"caas", "clip_and_assured_sum"}:
            norm_pp = "caas"
        elif key in {"fct", "flux_corrected_transport", "zalesak"}:
            norm_pp = "fct"
        else:
            raise ValueError(
                f"unknown property_preservation={property_preservation!r}; "
                "expected None, 'caas', or 'fct'"
            )
    else:
        raise ValueError(
            f"property_preservation must be None, 'caas', or 'fct', got {property_preservation!r}"
        )

    if not isinstance(bounds, str):
        raise ValueError(f"bounds must be 'local' or 'global', got {bounds!r}")
    b_key = bounds.strip().lower().replace("-", "_")
    if b_key in {"local", "stencil"}:
        norm_bounds = "local"
    elif b_key == "global":
        norm_bounds = "global"
    else:
        raise ValueError(f"unknown bounds={bounds!r}; expected 'local' or 'global'")

    mn = None if min_val is None else float(min_val)
    mx = None if max_val is None else float(max_val)
    if mn is not None and not np.isfinite(mn):
        raise ValueError(f"min_val must be finite, got {min_val!r}")
    if mx is not None and not np.isfinite(mx):
        raise ValueError(f"max_val must be finite, got {max_val!r}")
    if mn is not None and mx is not None and mn > mx:
        raise ValueError(f"min_val ({mn}) must be <= max_val ({mx})")
    return norm_pp, norm_bounds, mn, mx


def _call_conservative_native(
    flat: np.ndarray,
    src_spec: dict[str, object],
    tgt_spec: dict[str, object],
    *,
    order: int,
    limiter: str,
    src_mask: np.ndarray | None,
    missing_mode: str,
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
) -> np.ndarray:
    if src_spec.get("kind") == "cubed_sphere" or tgt_spec.get("kind") == "cubed_sphere":
        if order != 1:
            raise ValueError(
                "second-order conservative remapping is not supported for CubedSphereGrid; use order=1"
            )
        if property_preservation is not None:
            raise ValueError(
                f"property_preservation={property_preservation!r} is not supported for CubedSphereGrid; use caas_filter() post-remapping"
            )
        fn = _load_native_fn("apply_cubed_sphere_conservative_batch")
        return np.asarray(fn(flat, src_spec, tgt_spec, src_mask=src_mask, missing_mode=missing_mode))
    if property_preservation is not None or (flat.ndim >= 2 and flat.shape[0] == 0):
        fn = _load_native_fn("apply_conservative_fct_batch")
        return np.asarray(
            fn(
                flat,
                src_spec,
                tgt_spec,
                order=int(order),
                limiter=limiter,
                property_preservation=property_preservation,
                bounds=bounds,
                min_val=min_val,
                max_val=max_val,
                src_mask=src_mask,
                missing_mode=missing_mode,
            )
        )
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


@overload
def conservative_interpolate(
    values: xr.DataArray,
    *,
    source_grid: Any = None,
    target_grid: Any,
    order: int = 1,
    limiter: str | None = "barth_jespersen",
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
    stat: str | None = None,
    quantile: float | None = None,
    weighted_quantile: bool = False,
    disambiguate_max: bool = True,
    src_mask: Any = None,
    source_mask: Any = None,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> xr.DataArray: ...


@overload
def conservative_interpolate(
    values: xr.Dataset,
    *,
    source_grid: Any = None,
    target_grid: Any,
    order: int = 1,
    limiter: str | None = "barth_jespersen",
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
    stat: str | None = None,
    quantile: float | None = None,
    weighted_quantile: bool = False,
    disambiguate_max: bool = True,
    src_mask: Any = None,
    source_mask: Any = None,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> xr.Dataset: ...


@overload
def conservative_interpolate(
    values: np.ndarray[Any, Any],
    *,
    source_grid: Any = None,
    target_grid: Any,
    order: int = 1,
    limiter: str | None = "barth_jespersen",
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
    stat: str | None = None,
    quantile: float | None = None,
    weighted_quantile: bool = False,
    disambiguate_max: bool = True,
    src_mask: Any = None,
    source_mask: Any = None,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> np.ndarray[Any, Any]: ...


def conservative_interpolate(
    values,
    *,
    source_grid=None,
    target_grid,
    order: int = 1,
    limiter: str | None = "barth_jespersen",
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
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
    """Area-weighted conservative regridding (`order=1` MIR ``gridbox`` or `order=2` monotone/FCT/CAAS).

    Supports Regular/Reduced Gaussian (``F``/``O``/``N``), Regular Lat-Lon (``LL``),
    and HEALPix (``H<N>`` / ``HN<N>``) source and target grids, with optional boolean
    ``src_mask``/``source_mask`` and automatic NaN weight renormalization.
    Optional ``property_preservation="caas" | "fct"`` enforces strict ``bounds="local" | "global"``
    intersected with ``min_val``/``max_val`` while conserving global integral mass to ``< 1e-13``.
    When ``stat`` is provided (e.g. ``"max"``, ``"min"``, ``"stddev"``, ``"median"``,
    ``"quantile"``), delegates to :func:`gridbox_statistics` over ``order=1`` cell overlaps.
    Preserves native ``float32`` and ``float64`` dtypes without silent upcasting.
    """
    if target_grid is None:
        raise ValueError("target_grid is required")
    if src_mask is not None and source_mask is not None:
        raise ValueError("pass either src_mask or source_mask, not both")
    resolved_order, norm_limiter = _normalize_conservative_order_and_limiter(order, limiter)
    norm_pp, norm_bounds, mn_val, mx_val = _normalize_property_preservation(
        property_preservation, bounds, min_val, max_val
    )
    if stat is not None or quantile is not None:
        if norm_pp is not None:
            raise ValueError(
                "property_preservation is not supported with stat/quantile gridbox_statistics"
            )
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

    def _run_da_arrays(
        da: xr.DataArray,
        src_parsed,
        src_spec: dict[str, object],
        hdims: tuple[str, ...],
        leading_dims: list[str],
    ) -> np.ndarray:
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
            da_dims=tuple(str(d) for d in da.dims),
            leading_dims=leading_dims,
            hdims=hdims,
        )
        if leading_shape and 0 in leading_shape:
            return np.empty(leading_shape + tgt_shape, dtype=arr.dtype)
        out_raw = _call_conservative_native(
            flat,
            src_spec,
            tgt_spec,
            order=resolved_order,
            limiter=norm_limiter,
            src_mask=mask_arg,
            missing_mode=policy,
            property_preservation=norm_pp,
            bounds=norm_bounds,
            min_val=mn_val,
            max_val=mx_val,
        )
        return out_raw.reshape(leading_shape + tgt_shape)

    if is_dataset(values):
        xr = import_xarray()
        selected = list(values.data_vars) if variables is None else [str(v) for v in variables]
        missing = [name for name in selected if name not in values.data_vars]
        if missing:
            raise KeyError(f"variables not found in dataset: {missing}")

        data_vars: dict[str, Any] = {}
        used_dims: set[str] = set()
        replaced_hdims: set[str] = set()
        ds_coords: dict[str, Any] = {}
        src_spec_cache: dict[object, dict[str, object]] = {}
        var_patch_cache: dict[object, tuple[dict[str, Any], str]] = {}
        explicit_src = parse_grid(source_grid) if source_grid is not None else None
        tgt_horiz_dims, tgt_horiz_vars = _target_horiz_vars(xr, tgt_parsed)
        tgt_patch = update_target_grid_attrs({}, tgt_parsed)
        any_transformed = False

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
            meta_entry = var_patch_cache.get(src_parsed)
            if meta_entry is None:
                meta_entry = _build_grid_attr_patch(
                    src_parsed,
                    tgt_parsed,
                    tgt_patch=tgt_patch,
                    method_label=method_label,
                )
                var_patch_cache[src_parsed] = meta_entry
            grid_patch, history_line = meta_entry
            out_arr = _run_da_arrays(da, src_parsed, src_spec, hdims, leading_dims)
            out_dims = (*leading_dims, *tgt_horiz_dims)
            var_attrs = _apply_var_attrs_patch(
                da.attrs,
                grid_patch=grid_patch,
                history_line=history_line,
                keep_attrs=keep_attrs,
            )
            data_vars[str(name)] = xr.Variable(out_dims, out_arr, var_attrs)
            used_dims.update(out_dims)
            replaced_hdims.update(hdims)
            any_transformed = True

        ds_refs = _referenced_grid_mapping_names(values)
        if variables is None and skip_non_horizontal:
            for name, da in values.data_vars.items():
                name_s = str(name)
                if name_s not in data_vars:
                    if is_grid_mapping_coord(name, da, referenced_names=ds_refs):
                        continue
                    cleaned = _strip_grid_mapping_coords(da, referenced_names=ds_refs)
                    data_vars[name_s] = cleaned.variable
                    used_dims.update(str(d) for d in cleaned.dims)

        if any_transformed:
            ds_coords.update(tgt_horiz_vars)

        ds_attrs = _finalize_dataset_coords_and_attrs(
            values,
            data_vars=data_vars,
            used_dims=used_dims,
            replaced_hdims=replaced_hdims,
            ds_coords=ds_coords,
            ds_refs=ds_refs,
            source_grid=source_grid,
            tgt_parsed=tgt_parsed,
            method_label=method_label,
            keep_attrs=keep_attrs,
        )
        return xr.Dataset(data_vars, coords=ds_coords, attrs=ds_attrs)

    if is_dataarray(values):
        src_parsed = _resolve_source_for_obj(values, source_grid)
        src_spec = grid_to_conservative_spec(src_parsed)
        hdims, leading_dims = _extract_da_horiz_dims(values, src_parsed)
        out_arr = _run_da_arrays(values, src_parsed, src_spec, hdims, leading_dims)
        return _wrap_da_target(
            out_arr,
            values,
            leading_dims,
            src_parsed,
            tgt_parsed,
            method=method_label,
            keep_attrs=keep_attrs,
        )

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
        property_preservation=norm_pp,
        bounds=norm_bounds,
        min_val=mn_val,
        max_val=mx_val,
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
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
    mask_arg: np.ndarray | None,
    policy: str,
    empty_mode: str,
    empty_fill: float,
    return_dp: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    dp_in = None if dp is None else np.asarray(dp, dtype=work_dtype)
    if dp_in is not None and not dp_in.flags.c_contiguous:
        dp_in = np.ascontiguousarray(dp_in, dtype=work_dtype)
    sp_in = None if sp is None else np.asarray(sp, dtype=work_dtype)
    if sp_in is not None and not sp_in.flags.c_contiguous:
        sp_in = np.ascontiguousarray(sp_in, dtype=work_dtype)
    da_in = None if da is None else np.ascontiguousarray(da, dtype=np.float64)
    db_in = None if db is None else np.ascontiguousarray(db, dtype=np.float64)

    if property_preservation is not None or (flat_q.ndim >= 2 and flat_q.shape[0] == 0):
        fn = _load_native_fn("conservative_mass_weighted_fct_batch")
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
            property_preservation=property_preservation,
            bounds=bounds,
            min_val=min_val,
            max_val=max_val,
            src_mask=mask_arg,
            missing_mode=policy,
            empty_error=(empty_mode == "error"),
            empty_fill=float(empty_fill),
            return_dp=bool(return_dp),
        )
    else:
        fn = _load_native_fn("conservative_mass_weighted_batch")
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


@overload
def mass_weighted_conservative_interpolate(
    values: xr.DataArray,
    *,
    source_grid: Any = None,
    target_grid: Any,
    dp: Any = None,
    surface_pressure: Any = None,
    sp: Any = None,
    hybrid_coefficients: Any = None,
    a: Any = None,
    b: Any = None,
    order: int = 1,
    limiter: str | None = "barth_jespersen",
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
    src_mask: Any = None,
    source_mask: Any = None,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    level_axis: int | None = None,
    empty_dp: str | float = "nan",
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
    return_dp: Literal[False] = False,
) -> xr.DataArray: ...


@overload
def mass_weighted_conservative_interpolate(
    values: xr.DataArray,
    *,
    source_grid: Any = None,
    target_grid: Any,
    dp: Any = None,
    surface_pressure: Any = None,
    sp: Any = None,
    hybrid_coefficients: Any = None,
    a: Any = None,
    b: Any = None,
    order: int = 1,
    limiter: str | None = "barth_jespersen",
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
    src_mask: Any = None,
    source_mask: Any = None,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    level_axis: int | None = None,
    empty_dp: str | float = "nan",
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
    return_dp: Literal[True],
) -> tuple[xr.DataArray, xr.DataArray]: ...


@overload
def mass_weighted_conservative_interpolate(
    values: xr.Dataset,
    *,
    source_grid: Any = None,
    target_grid: Any,
    dp: Any = None,
    surface_pressure: Any = None,
    sp: Any = None,
    hybrid_coefficients: Any = None,
    a: Any = None,
    b: Any = None,
    order: int = 1,
    limiter: str | None = "barth_jespersen",
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
    src_mask: Any = None,
    source_mask: Any = None,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    level_axis: int | None = None,
    empty_dp: str | float = "nan",
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
    return_dp: bool = False,
) -> xr.Dataset | tuple[xr.Dataset, xr.DataArray | dict[str, xr.DataArray]]: ...


@overload
def mass_weighted_conservative_interpolate(
    values: np.ndarray[Any, Any],
    *,
    source_grid: Any = None,
    target_grid: Any,
    dp: Any = None,
    surface_pressure: Any = None,
    sp: Any = None,
    hybrid_coefficients: Any = None,
    a: Any = None,
    b: Any = None,
    order: int = 1,
    limiter: str | None = "barth_jespersen",
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
    src_mask: Any = None,
    source_mask: Any = None,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    level_axis: int | None = None,
    empty_dp: str | float = "nan",
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
    return_dp: Literal[False] = False,
) -> np.ndarray[Any, Any]: ...


@overload
def mass_weighted_conservative_interpolate(
    values: np.ndarray[Any, Any],
    *,
    source_grid: Any = None,
    target_grid: Any,
    dp: Any = None,
    surface_pressure: Any = None,
    sp: Any = None,
    hybrid_coefficients: Any = None,
    a: Any = None,
    b: Any = None,
    order: int = 1,
    limiter: str | None = "barth_jespersen",
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
    src_mask: Any = None,
    source_mask: Any = None,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    level_axis: int | None = None,
    empty_dp: str | float = "nan",
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
    return_dp: Literal[True],
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]: ...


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
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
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
    Optional ``property_preservation="caas" | "fct"`` enforces strict ``bounds="local" | "global"``
    intersected with ``min_val``/``max_val`` over mass weights ``A_j * dp_tgt_j``.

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
    norm_pp, norm_bounds, mn_val, mx_val = _normalize_property_preservation(
        property_preservation, bounds, min_val, max_val
    )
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

    def _run_da_arrays(
        da_in: xr.DataArray,
        src_parsed,
        src_spec: dict[str, object],
        hdims: tuple[str, ...],
        leading_dims: list[str],
        sp_override=None,
    ) -> tuple[np.ndarray, np.ndarray | None]:
        from .._vertical.pressure import _find_hybrid_dim, _normalize_surface_pressure

        src_shape = _grid_horiz_shape(src_parsed)
        target_dims = (*leading_dims, *hdims)
        transposed = da_in if da_in.dims == target_dims else da_in.transpose(*target_dims)
        leading_shape = transposed.shape[: len(leading_dims)]
        arr, work_dtype = _ensure_contiguous_typed(np.asarray(transposed.values))
        n_src = _grid_size(src_parsed)

        flat_dp: np.ndarray[Any, Any] | None = None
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
                    dp_arr = np.broadcast_to(dp_np, transposed.shape)
                    flat_dp = dp_arr.reshape((n_src,)) if not leading_shape else dp_arr.reshape((-1, n_src))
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
            da_dims=tuple(str(d) for d in da_in.dims),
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
            property_preservation=norm_pp,
            bounds=norm_bounds,
            min_val=mn_val,
            max_val=mx_val,
            mask_arg=mask_arg,
            policy=policy,
            empty_mode=empty_mode,
            empty_fill=empty_fill,
            return_dp=return_dp,
        )
        out_q = q_raw.reshape(leading_shape + tgt_shape)
        out_dp = None if (not return_dp or dp_raw is None) else dp_raw.reshape(leading_shape + tgt_shape)
        return out_q, out_dp

    if is_dataset(values):
        xr_mod = import_xarray()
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

        data_vars: dict[str, Any] = {}
        used_dims: set[str] = set()
        replaced_hdims: set[str] = set()
        ds_coords: dict[str, Any] = {}
        dp_out_map: dict[str, xr.DataArray] = {}
        src_spec_cache: dict[object, dict[str, object]] = {}
        var_patch_cache: dict[object, tuple[dict[str, Any], str]] = {}
        explicit_src = parse_grid(source_grid) if source_grid is not None else None
        tgt_horiz_dims, tgt_horiz_vars = _target_horiz_vars(xr_mod, tgt_parsed)
        tgt_patch = update_target_grid_attrs({}, tgt_parsed)
        cons_method_label = "conservative" if resolved_order == 1 else "conservative_2nd"
        any_transformed = False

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

            is_surface_2d = (
                not leading_dims
                and dp is None
                and a is None
                and b is None
                and hybrid_coefficients is None
                and da.attrs.get("GRIB_pv") is None
            )
            eff_label = cons_method_label if is_surface_2d else method_label
            cache_key = (src_parsed, eff_label)
            meta_entry = var_patch_cache.get(cache_key)
            if meta_entry is None:
                meta_entry = _build_grid_attr_patch(
                    src_parsed,
                    tgt_parsed,
                    tgt_patch=tgt_patch,
                    method_label=eff_label,
                )
                var_patch_cache[cache_key] = meta_entry
            grid_patch, history_line = meta_entry

            if is_surface_2d:
                src_shape = _grid_horiz_shape(src_parsed)
                n_src = _grid_size(src_parsed)
                arr, _ = _ensure_contiguous_typed(np.asarray(da.transpose(*hdims).values))
                mask_arg = _prepare_conservative_mask(
                    raw_mask,
                    src_shape=src_shape,
                    leading_shape=(),
                    n_src=n_src,
                    da_dims=tuple(str(d) for d in da.dims),
                    leading_dims=leading_dims,
                    hdims=hdims,
                )
                out_q = _call_conservative_native(
                    arr.reshape((n_src,)),
                    src_spec,
                    tgt_spec,
                    order=resolved_order,
                    limiter=norm_limiter,
                    src_mask=mask_arg,
                    missing_mode=policy,
                    property_preservation=norm_pp,
                    bounds=norm_bounds,
                    min_val=mn_val,
                    max_val=mx_val,
                ).reshape(tgt_shape)
                out_dp = None
            else:
                out_q, out_dp = _run_da_arrays(
                    da, src_parsed, src_spec, hdims, leading_dims, sp_override=sp_ds
                )

            out_dims = (*leading_dims, *tgt_horiz_dims)
            var_attrs = _apply_var_attrs_patch(
                da.attrs,
                grid_patch=grid_patch,
                history_line=history_line,
                keep_attrs=keep_attrs,
            )
            data_vars[str(name)] = xr_mod.Variable(out_dims, out_q, var_attrs)
            used_dims.update(out_dims)
            replaced_hdims.update(hdims)
            any_transformed = True
            if out_dp is not None:
                da_dp = _wrap_da_target(
                    out_dp,
                    da,
                    leading_dims,
                    src_parsed,
                    tgt_parsed,
                    method=method_label,
                    keep_attrs=False,
                )
                da_dp.name = "dp"
                da_dp.attrs["units"] = "Pa"
                dp_out_map[str(name)] = da_dp

        if sp_var_used is not None and sp_var_used not in data_vars and variables is None:
            sp_da = values[sp_var_used]
            sp_src = explicit_src if explicit_src is not None else _resolve_source_for_obj(sp_da, None)
            sp_hdims, sp_leading = _extract_da_horiz_dims(sp_da, sp_src)
            sp_spec = src_spec_cache.get(sp_src)
            if sp_spec is None:
                sp_spec = grid_to_conservative_spec(sp_src)
                src_spec_cache[sp_src] = sp_spec
            sp_src_shape = _grid_horiz_shape(sp_src)
            sp_n_src = _grid_size(sp_src)
            sp_target_dims = (*sp_leading, *sp_hdims)
            sp_t = sp_da if sp_da.dims == sp_target_dims else sp_da.transpose(*sp_target_dims)
            sp_lead_shape = sp_t.shape[: len(sp_leading)]
            sp_arr, _ = _ensure_contiguous_typed(np.asarray(sp_t.values))
            ds_sp_flat = sp_arr.reshape((sp_n_src,)) if not sp_lead_shape else sp_arr.reshape((-1, sp_n_src))
            sp_mask = _prepare_conservative_mask(
                raw_mask,
                src_shape=sp_src_shape,
                leading_shape=sp_lead_shape,
                n_src=sp_n_src,
                da_dims=tuple(str(d) for d in sp_da.dims),
                leading_dims=sp_leading,
                hdims=sp_hdims,
            )
            sp_out = _call_conservative_native(
                ds_sp_flat,
                sp_spec,
                tgt_spec,
                order=resolved_order,
                limiter=norm_limiter,
                src_mask=sp_mask,
                missing_mode=policy,
            ).reshape(sp_lead_shape + tgt_shape)
            sp_meta = var_patch_cache.get((sp_src, cons_method_label))
            if sp_meta is None:
                sp_meta = _build_grid_attr_patch(
                    sp_src,
                    tgt_parsed,
                    tgt_patch=tgt_patch,
                    method_label=cons_method_label,
                )
                var_patch_cache[(sp_src, cons_method_label)] = sp_meta
            sp_out_dims = (*sp_leading, *tgt_horiz_dims)
            data_vars[sp_var_used] = xr_mod.Variable(
                sp_out_dims,
                sp_out,
                _apply_var_attrs_patch(
                    sp_da.attrs,
                    grid_patch=sp_meta[0],
                    history_line=sp_meta[1],
                    keep_attrs=keep_attrs,
                ),
            )
            used_dims.update(sp_out_dims)
            replaced_hdims.update(sp_hdims)
            any_transformed = True

        ds_refs = _referenced_grid_mapping_names(values)
        if variables is None and skip_non_horizontal:
            for name, da in values.data_vars.items():
                name_s = str(name)
                if name_s not in data_vars:
                    if is_grid_mapping_coord(name, da, referenced_names=ds_refs):
                        continue
                    cleaned = _strip_grid_mapping_coords(da, referenced_names=ds_refs)
                    data_vars[name_s] = cleaned.variable
                    used_dims.update(str(d) for d in cleaned.dims)

        if any_transformed:
            ds_coords.update(tgt_horiz_vars)

        ds_attrs = _finalize_dataset_coords_and_attrs(
            values,
            data_vars=data_vars,
            used_dims=used_dims,
            replaced_hdims=replaced_hdims,
            ds_coords=ds_coords,
            ds_refs=ds_refs,
            source_grid=source_grid,
            tgt_parsed=tgt_parsed,
            method_label=method_label,
            keep_attrs=keep_attrs,
        )
        out = xr_mod.Dataset(data_vars, coords=ds_coords, attrs=ds_attrs)
        if return_dp:
            if len(dp_out_map) == 1:
                return out, next(iter(dp_out_map.values()))
            return out, dp_out_map
        return out

    if is_dataarray(values):
        src_parsed = _resolve_source_for_obj(values, source_grid)
        src_spec = grid_to_conservative_spec(src_parsed)
        hdims, leading_dims = _extract_da_horiz_dims(values, src_parsed)
        out_q, out_dp = _run_da_arrays(values, src_parsed, src_spec, hdims, leading_dims)
        da_q = _wrap_da_target(
            out_q,
            values,
            leading_dims,
            src_parsed,
            tgt_parsed,
            method=method_label,
            keep_attrs=keep_attrs,
        )
        if not return_dp or out_dp is None:
            return da_q
        da_dp = _wrap_da_target(
            out_dp,
            values,
            leading_dims,
            src_parsed,
            tgt_parsed,
            method=method_label,
            keep_attrs=False,
        )
        da_dp.name = "dp"
        da_dp.attrs["units"] = "Pa"
        return da_q, da_dp

    src_parsed = _resolve_source_for_obj(values, source_grid)
    src_spec = grid_to_conservative_spec(src_parsed)
    src_shape = _grid_horiz_shape(src_parsed)
    n_src = _grid_size(src_parsed)
    arr = np.asarray(values)
    moved, leading_shape, orig_axes = _move_horiz_to_end(arr, src_shape, axis)
    moved_c, work_dtype = _ensure_contiguous_typed(moved)

    flat_dp: np.ndarray | None = None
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
        property_preservation=norm_pp,
        bounds=norm_bounds,
        min_val=mn_val,
        max_val=mx_val,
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


@overload
def caas_filter(
    values: xr.DataArray,
    weights: Any = None,
    *,
    grid: Any = None,
    bounds: str | None = "global",
    min_val: float | None = None,
    max_val: float | None = None,
    lo: Any = None,
    hi: Any = None,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> xr.DataArray: ...


@overload
def caas_filter(
    values: xr.Dataset,
    weights: Any = None,
    *,
    grid: Any = None,
    bounds: str | None = "global",
    min_val: float | None = None,
    max_val: float | None = None,
    lo: Any = None,
    hi: Any = None,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> xr.Dataset: ...


@overload
def caas_filter(
    values: np.ndarray[Any, Any],
    weights: Any = None,
    *,
    grid: Any = None,
    bounds: str | None = "global",
    min_val: float | None = None,
    max_val: float | None = None,
    lo: Any = None,
    hi: Any = None,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> np.ndarray[Any, Any]: ...


def caas_filter(
    values,
    weights=None,
    *,
    grid=None,
    bounds: str | None = "global",
    min_val: float | None = None,
    max_val: float | None = None,
    lo=None,
    hi=None,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
    variables=None,
    skip_non_horizontal: bool = True,
):
    """Clip-And-Assured-Sum (CAAS) mass-conserving bounds filter over weights ``w_j``.

    Enforces ``[min_val, max_val]`` / ``bounds="global"`` / per-cell ``(lo, hi)`` while
    preserving the weighted integral ``sum(w_j * f_j)`` to machine precision (``< 1e-13`` in
    ``float64``). Masked/``NaN`` entries remain ``NaN``.

    When ``weights`` is omitted, uses ``grid_cell_areas(grid)`` if ``grid`` is supplied (or
    inferred from ``xarray`` GRIB metadata), falling back to uniform weights ``1.0``.
    Supports NumPy arrays, ``xarray.DataArray``, and ``xarray.Dataset``.
    """
    if bounds is None:
        norm_bounds: str | None = None
    elif isinstance(bounds, str):
        b_key = bounds.strip().lower().replace("-", "_")
        if b_key == "global":
            norm_bounds = "global"
        elif b_key in {"none", "off", "explicit"}:
            norm_bounds = None
        else:
            raise ValueError(f"caas_filter bounds must be 'global', 'none', or None, got {bounds!r}")
    else:
        raise ValueError(f"caas_filter bounds must be 'global', 'none', or None, got {bounds!r}")

    _, _, mn_val, mx_val = _normalize_property_preservation(None, "global", min_val, max_val)
    fn = _load_native_fn("caas_filter_batch")

    def _resolve_da_horiz_dims(da: xr.DataArray, grid_opt) -> tuple[tuple[str, ...], list[str]]:
        if grid_opt is not None:
            return _extract_da_horiz_dims(da, grid_opt)
        try:
            inferred = infer_source_grid(da)
            return _extract_da_horiz_dims(da, parse_grid(inferred))
        except ValueError:
            pass
        hdims: tuple[str, ...]
        if "latitude" in da.dims and "longitude" in da.dims:
            hdims = ("latitude", "longitude")
        elif "lat" in da.dims and "lon" in da.dims:
            hdims = ("lat", "lon")
        else:
            hdims = (str(da.dims[-1]),)
        return hdims, [str(d) for d in da.dims if d not in hdims]

    def _prepare_aux_array(
        aux,
        *,
        horiz_shape: tuple[int, ...],
        leading_shape: tuple[int, ...],
        n_pts: int,
        da_dims: tuple[str, ...] | None = None,
        leading_dims: list[str] | None = None,
        hdims: tuple[str, ...] | None = None,
        name: str,
    ) -> np.ndarray | None:
        if aux is None:
            return None
        if is_dataarray(aux):
            if leading_dims is not None and hdims is not None and set(aux.dims) == set(leading_dims) | set(hdims):
                arr_aux = np.asarray(aux.transpose(*leading_dims, *hdims).values, dtype=np.float64)
            elif hdims is not None and set(aux.dims) == set(hdims):
                arr_aux = np.asarray(aux.transpose(*hdims).values, dtype=np.float64)
            else:
                arr_aux = np.asarray(aux.values, dtype=np.float64)
        else:
            arr_aux = np.asarray(aux, dtype=np.float64)
        if arr_aux.shape == horiz_shape or arr_aux.shape == (n_pts,):
            return np.ascontiguousarray(arr_aux, dtype=np.float64).reshape((n_pts,))
        full_shape = leading_shape + horiz_shape
        nfields = 1 if not leading_shape else int(np.prod(leading_shape))
        if leading_shape and (arr_aux.shape == full_shape or arr_aux.shape == (nfields, n_pts)):
            return np.ascontiguousarray(arr_aux, dtype=np.float64).reshape((nfields, n_pts))
        if leading_shape and da_dims is None and arr_aux.ndim == len(full_shape):
            moved_aux, moved_lead, _ = _move_horiz_to_end(arr_aux, horiz_shape, axis)
            if moved_lead == leading_shape:
                return np.ascontiguousarray(moved_aux, dtype=np.float64).reshape((nfields, n_pts))
        raise ValueError(
            f"{name} shape {arr_aux.shape} does not match horizontal shape {horiz_shape} or full shape {full_shape}"
        )

    def _resolve_weights_for_da(
        da: xr.DataArray,
        hdims: tuple[str, ...],
        leading_dims: list[str],
        horiz_shape: tuple[int, ...],
        leading_shape: tuple[int, ...],
        n_pts: int,
        grid_opt,
        area_cache: dict[object, np.ndarray],
    ) -> np.ndarray | None:
        if weights is not None:
            return _prepare_aux_array(
                weights,
                horiz_shape=horiz_shape,
                leading_shape=leading_shape,
                n_pts=n_pts,
                da_dims=tuple(str(d) for d in da.dims),
                leading_dims=leading_dims,
                hdims=hdims,
                name="weights",
            )
        resolved_g = grid_opt
        if resolved_g is None:
            try:
                resolved_g = parse_grid(infer_source_grid(da))
            except ValueError:
                resolved_g = None
        if resolved_g is None:
            return None
        cached_a = area_cache.get(resolved_g)
        if cached_a is None:
            cached_a = grid_cell_areas(resolved_g)
            area_cache[resolved_g] = cached_a
        return cached_a

    def _run_da_arr(
        da: xr.DataArray,
        grid_opt,
        area_cache: dict[object, np.ndarray],
    ) -> tuple[np.ndarray, tuple[str, ...]]:
        hdims, leading_dims = _resolve_da_horiz_dims(da, grid_opt)
        target_dims = (*leading_dims, *hdims)
        transposed = da if da.dims == target_dims else da.transpose(*target_dims)
        leading_shape = transposed.shape[: len(leading_dims)]
        horiz_shape = tuple(transposed.sizes[d] for d in hdims)
        n_pts = int(np.prod(horiz_shape))
        arr, _ = _ensure_contiguous_typed(np.asarray(transposed.values))
        flat = arr.reshape((n_pts,)) if not leading_shape else arr.reshape((-1, n_pts))
        w_arg = _resolve_weights_for_da(
            da, hdims, leading_dims, horiz_shape, leading_shape, n_pts, grid_opt, area_cache
        )
        lo_arg = _prepare_aux_array(
            lo,
            horiz_shape=horiz_shape,
            leading_shape=leading_shape,
            n_pts=n_pts,
            da_dims=tuple(str(d) for d in da.dims),
            leading_dims=leading_dims,
            hdims=hdims,
            name="lo",
        )
        hi_arg = _prepare_aux_array(
            hi,
            horiz_shape=horiz_shape,
            leading_shape=leading_shape,
            n_pts=n_pts,
            da_dims=tuple(str(d) for d in da.dims),
            leading_dims=leading_dims,
            hdims=hdims,
            name="hi",
        )
        out_raw = np.asarray(
            fn(
                flat,
                weights=w_arg,
                bounds=norm_bounds,
                min_val=mn_val,
                max_val=mx_val,
                lo=lo_arg,
                hi=hi_arg,
            )
        )
        return out_raw.reshape(leading_shape + horiz_shape), target_dims

    parsed_grid = parse_grid(grid) if grid is not None else None
    area_cache: dict[object, np.ndarray] = {}

    if is_dataset(values):
        xr = import_xarray()
        selected = list(values.data_vars) if variables is None else [str(v) for v in variables]
        missing = [name for name in selected if name not in values.data_vars]
        if missing:
            raise KeyError(f"variables not found in dataset: {missing}")
        data_vars: dict[str, Any] = {}
        used_dims: set[str] = set()
        for name in selected:
            da = values[name]
            if da.ndim == 0 or (parsed_grid is not None and set(_resolve_da_horiz_dims(da, None)[0]).isdisjoint(da.dims)):
                if variables is None and skip_non_horizontal:
                    continue
            try:
                out_arr, out_dims = _run_da_arr(da, parsed_grid, area_cache)
            except ValueError:
                if variables is None and skip_non_horizontal:
                    continue
                raise
            var_attrs = dict(da.attrs) if keep_attrs else {}
            var_attrs = append_history(var_attrs, "fullpos caas_filter")
            data_vars[str(name)] = xr.Variable(out_dims, out_arr, var_attrs)
            used_dims.update(out_dims)
        if variables is None and skip_non_horizontal:
            for name, da in values.data_vars.items():
                name_s = str(name)
                if name_s not in data_vars:
                    data_vars[name_s] = da.variable
                    used_dims.update(str(d) for d in da.dims)
        ds_coords: dict[str, Any] = {}
        for cname, coord in values.coords.items():
            cname_str = str(cname)
            c_dims = {str(d) for d in coord.dims}
            if not c_dims.issubset(used_dims):
                continue
            ds_coords[cname_str] = coord.variable
        ds_attrs = dict(values.attrs) if keep_attrs else {}
        ds_attrs = append_history(ds_attrs, "fullpos caas_filter")
        return xr.Dataset(data_vars, coords=ds_coords, attrs=ds_attrs)

    if is_dataarray(values):
        xr = import_xarray()
        out_arr, out_dims = _run_da_arr(values, parsed_grid, area_cache)
        if values.dims != out_dims:
            order_map = {d: i for i, d in enumerate(out_dims)}
            perm = [order_map[str(d)] for d in values.dims]
            out_arr = np.transpose(out_arr, perm)
        coords = dict(values.coords)
        attrs = dict(values.attrs) if keep_attrs else {}
        attrs = append_history(attrs, "fullpos caas_filter")
        return xr.DataArray(out_arr, dims=values.dims, coords=coords, name=values.name, attrs=attrs)

    arr = np.asarray(values)
    eff_axis: int | tuple[int, ...] = (
        int(axis[0]) if (isinstance(axis, tuple) and len(axis) == 1) else axis
    )
    if parsed_grid is not None:
        horiz_shape = _grid_horiz_shape(parsed_grid)
    elif weights is not None:
        w_np = np.asarray(weights)
        if isinstance(eff_axis, tuple):
            horiz_shape = tuple(arr.shape[int(a)] for a in eff_axis)
        elif int(eff_axis) == -1 and w_np.ndim >= 2 and arr.ndim >= w_np.ndim and arr.shape[-w_np.ndim :] == w_np.shape:
            horiz_shape = w_np.shape
        else:
            ax = int(eff_axis) + arr.ndim if int(eff_axis) < 0 else int(eff_axis)
            horiz_shape = (arr.shape[ax],)
    elif isinstance(eff_axis, tuple):
        horiz_shape = tuple(arr.shape[int(a)] for a in eff_axis)
    else:
        ax = int(eff_axis) + arr.ndim if int(eff_axis) < 0 else int(eff_axis)
        horiz_shape = (arr.shape[ax],)
    n_pts = int(np.prod(horiz_shape))
    moved, leading_shape, orig_axes = _move_horiz_to_end(arr, horiz_shape, eff_axis)
    moved_c, _ = _ensure_contiguous_typed(moved)
    flat = moved_c.reshape((n_pts,)) if not leading_shape else moved_c.reshape((-1, n_pts))
    w_arg = (
        grid_cell_areas(parsed_grid)
        if (weights is None and parsed_grid is not None)
        else _prepare_aux_array(
            weights,
            horiz_shape=horiz_shape,
            leading_shape=leading_shape,
            n_pts=n_pts,
            name="weights",
        )
    )
    lo_arg = _prepare_aux_array(
        lo, horiz_shape=horiz_shape, leading_shape=leading_shape, n_pts=n_pts, name="lo"
    )
    hi_arg = _prepare_aux_array(
        hi, horiz_shape=horiz_shape, leading_shape=leading_shape, n_pts=n_pts, name="hi"
    )
    out_raw = np.asarray(
        fn(
            flat,
            weights=w_arg,
            bounds=norm_bounds,
            min_val=mn_val,
            max_val=mx_val,
            lo=lo_arg,
            hi=hi_arg,
        )
    )
    result = out_raw.reshape(leading_shape + horiz_shape)
    if orig_axes is None:
        return result
    leading_count = len(leading_shape)
    input_ndim = leading_count + len(horiz_shape)
    src_axes = tuple(a if a >= 0 else a + input_ndim for a in orig_axes)
    leading_src = [i for i in range(input_ndim) if i not in src_axes]
    map_lead = dict(zip(leading_src, range(leading_count)))
    map_tgt = dict(zip(src_axes, range(leading_count, result.ndim)))
    order = [map_tgt[i] if i in map_tgt else map_lead[i] for i in range(input_ndim)]
    return np.transpose(result, order)


@overload
def healpix_reorder(
    values: xr.DataArray,
    *,
    grid: Any = None,
    nside: int | None = None,
    from_order: str | None = None,
    to_order: str = "nested",
    axis: int = -1,
    keep_attrs: bool = True,
) -> xr.DataArray: ...


@overload
def healpix_reorder(
    values: np.ndarray[Any, Any],
    *,
    grid: Any = None,
    nside: int | None = None,
    from_order: str | None = None,
    to_order: str = "nested",
    axis: int = -1,
    keep_attrs: bool = True,
) -> np.ndarray[Any, Any]: ...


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
            if isinstance(inferred, (str, HealpixGrid, Mapping)):
                src_hp = parse_healpix_grid(inferred)
            else:
                raise ValueError(f"expected HEALPix grid, got {inferred!r}")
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


@overload
def healpix_interpolate(
    values: xr.DataArray,
    *,
    source_grid: Any = None,
    target_grid: Any = None,
    target_lats: Any = None,
    target_lons: Any = None,
    method: str = "bilinear",
    order: int | None = None,
    limiter: str | None = "barth_jespersen",
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
    polar_mode: str = "legacy",
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> xr.DataArray: ...


@overload
def healpix_interpolate(
    values: xr.Dataset,
    *,
    source_grid: Any = None,
    target_grid: Any = None,
    target_lats: Any = None,
    target_lons: Any = None,
    method: str = "bilinear",
    order: int | None = None,
    limiter: str | None = "barth_jespersen",
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
    polar_mode: str = "legacy",
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> xr.Dataset: ...


@overload
def healpix_interpolate(
    values: np.ndarray[Any, Any],
    *,
    source_grid: Any = None,
    target_grid: Any = None,
    target_lats: Any = None,
    target_lons: Any = None,
    method: str = "bilinear",
    order: int | None = None,
    limiter: str | None = "barth_jespersen",
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
    polar_mode: str = "legacy",
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> np.ndarray[Any, Any]: ...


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
    property_preservation: str | None = None,
    bounds: str = "local",
    min_val: float | None = None,
    max_val: float | None = None,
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
            property_preservation=property_preservation,
            bounds=bounds,
            min_val=min_val,
            max_val=max_val,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            axis=axis,
            keep_attrs=keep_attrs,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
        )
    if norm_method in {"conservative_2nd", "conservative2", "conservative2nd", "gridbox_2nd", "area_weighted_2nd"}:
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
            property_preservation=property_preservation,
            bounds=bounds,
            min_val=min_val,
            max_val=max_val,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            axis=axis,
            keep_attrs=keep_attrs,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
        )
    if order is not None:
        raise ValueError("order is only supported for HEALPix with conservative methods")
    if property_preservation is not None or min_val is not None or max_val is not None:
        raise ValueError(
            "property_preservation/min_val/max_val is only supported for HEALPix with conservative methods"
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
    "caas_filter",
    "conservative_interpolate",
    "grid_cell_areas",
    "grid_to_conservative_spec",
    "healpix_interpolate",
    "healpix_reorder",
    "mass_weighted_conservative_interpolate",
]
