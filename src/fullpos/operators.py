"""Spherical finite-volume differential operators (ECMWF ``MIR`` ``NablaFilter`` / ``Atlas`` ``fvm::Nabla``).

Provides Pure-Rust cached finite-volume horizontal differential operators over
dual-cell control volumes in gridpoint space:

- :func:`nabla_gradient` — eastward & northward gradient
  ``(df/dx, df/dy) = (1/(R cos phi) df/dlambda, 1/R df/dphi)``.
- :func:`nabla_divergence` — horizontal divergence
  ``div(u, v) = 1/(R cos phi) (du/dlambda + d(v cos phi)/dphi)``.
- :func:`nabla_curl` — vertical curl / relative vorticity
  ``zeta(u, v) = 1/(R cos phi) (dv/dlambda - d(u cos phi)/dphi)``.
- :func:`nabla_laplacian` — spherical scalar Laplacian ``nabla^2 f``.

Supports regular & reduced Gaussian (``F*``, ``O*``, ``N*``), regular lat/lon
(``LL*``), HEALPix (``H*`` / ``HN*``), curvilinear 2D meshes (``CurvilinearGrid``,
e.g. ``ORCA``), regional map-projected grids (``ProjectedGrid`` via 2D quad FVM),
and unstructured triangle/quad/mixed meshes or point clouds (``UnstructuredGrid``).

All operators accept NumPy arrays (1D/2D/ND leading batch dims, native ``float32``
and ``float64``) and ``xarray.DataArray`` inputs, preserving horizontal coordinates
and valid CF-1.8 ``grid_mapping`` / 0-D CRS coordinates on same-grid outputs.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, overload
import weakref

import numpy as np

from ._grid_utils import _extract_cubed_sphere_da_dims
from ._xarray_compat import import_xarray, is_dataarray
from .grids import (
    EARTH_RADIUS_ECMWF,
    CubedSphereGrid,
    CurvilinearGrid,
    GaussianGrid,
    HealpixGrid,
    ProjectedGrid,
    RegularLatLonGrid,
    UnstructuredGrid,
    _gaussian_latitudes_ecmwf_ro,
    _regular_latlon_axes_ro,
    curvilinear_grid,
    parse_grid,
    regular_latlon_grid,
    unstructured_grid,
)
from .metadata import append_history, infer_source_grid
from .native import add_native_runtime_dir

if TYPE_CHECKING:
    import xarray as xr

EARTH_RADIUS: float = EARTH_RADIUS_ECMWF

_NATIVE_FN_CACHE: dict[str, object] = {}
_GRID_SPEC_CACHE_MAX = 8
_GRID_SPEC_CACHE: dict[int, tuple[weakref.ReferenceType[object], dict[str, object]]] = {}


def _evict_grid_spec(gid: int) -> None:
    _GRID_SPEC_CACHE.pop(gid, None)


def _load_native_fn(name: str):
    cached = _NATIVE_FN_CACHE.get(name)
    if cached is not None:
        return cached
    add_native_runtime_dir()
    from . import _ectrans

    fn = getattr(_ectrans, name, None)
    if fn is None:
        from . import _fullpos_rs

        fn = getattr(_fullpos_rs, name)
    _NATIVE_FN_CACHE[name] = fn
    return fn


def _grid_horiz_shape(grid) -> tuple[int, ...]:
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
    raise ValueError(f"unsupported grid type for nabla operator: {type(grid).__name__}")


def _grid_label(grid) -> str:
    if isinstance(grid, (ProjectedGrid, CubedSphereGrid)):
        return grid.display_name
    return str(getattr(grid, "canonical_name", getattr(grid, "name", type(grid).__name__)))


def _grid_to_nabla_spec(grid) -> dict[str, object]:
    """Convert any supported FullPos grid object into the native Rust ``grid_spec`` dict."""
    gid = id(grid)
    cached = _GRID_SPEC_CACHE.get(gid)
    if cached is not None and cached[0]() is grid:
        return cached[1]
    spec = _build_grid_nabla_spec(grid)
    def _evict_cb(_r: object, key: int = gid) -> None:
        _evict_grid_spec(key)

    try:
        ref = weakref.ref(grid, _evict_cb)
    except TypeError:
        return spec
    if len(_GRID_SPEC_CACHE) >= _GRID_SPEC_CACHE_MAX:
        _GRID_SPEC_CACHE.pop(next(iter(_GRID_SPEC_CACHE)), None)
    _GRID_SPEC_CACHE[gid] = (ref, spec)
    return spec


def _build_grid_nabla_spec(grid) -> dict[str, object]:
    if isinstance(grid, GaussianGrid):
        lats_rad = np.ascontiguousarray(
            np.deg2rad(_gaussian_latitudes_ecmwf_ro(grid.nlat)), dtype=np.float64
        )
        if grid.is_reduced:
            assert grid.pl is not None
            return {
                "kind": "reduced_gaussian",
                "lats_rad": lats_rad,
                "nloen": np.ascontiguousarray(grid.pl, dtype=np.int64),
                "lon0_rad": 0.0,
                "use_gaussian_weights": True,
            }
        return {
            "kind": "regular_gaussian",
            "lats_rad": lats_rad,
            "nlon": int(grid.work_nlon),
            "lon0_rad": 0.0,
            "use_gaussian_weights": True,
        }
    if isinstance(grid, RegularLatLonGrid):
        lats_deg, lons_deg = _regular_latlon_axes_ro(grid)
        return {
            "kind": "regular_ll",
            "lats_rad": np.ascontiguousarray(np.deg2rad(lats_deg), dtype=np.float64),
            "lons_rad": np.ascontiguousarray(np.deg2rad(lons_deg), dtype=np.float64),
        }
    if isinstance(grid, HealpixGrid):
        return {
            "kind": "healpix",
            "nside": int(grid.nside),
            "order": grid.order,
        }
    if isinstance(grid, CurvilinearGrid):
        lats_rad, lons_rad = grid.latlon_rad()
        return {
            "kind": "curvilinear",
            "lats_rad": np.ascontiguousarray(lats_rad.reshape(-1), dtype=np.float64),
            "lons_rad": np.ascontiguousarray(lons_rad.reshape(-1), dtype=np.float64),
            "ny": int(grid.ny),
            "nx": int(grid.nx),
            "periodic_x": bool(grid.periodic_x),
            "tripolar_north": bool(grid.tripolar_north),
        }
    if isinstance(grid, CubedSphereGrid):
        lats_rad, lons_rad = grid.latlon_rad()
        offsets, vertices = grid.dual_connectivity()
        return {
            "kind": "unstructured",
            "lats_rad": np.ascontiguousarray(lats_rad.reshape(-1), dtype=np.float64),
            "lons_rad": np.ascontiguousarray(lons_rad.reshape(-1), dtype=np.float64),
            "cell_offsets": offsets,
            "cell_vertices": vertices,
        }
    if isinstance(grid, ProjectedGrid):
        lats_deg, lons_deg, _, _, _ = grid.latlon_and_rotation()
        if grid.projection == "space_view":
            valid_2d = np.isfinite(lats_deg) & np.isfinite(lons_deg)
            if not bool(valid_2d.all()):
                safe_lats = np.where(valid_2d, lats_deg, 0.0)
                safe_lons = np.where(valid_2d, lons_deg, 0.0)
                cell_ok = (
                    valid_2d[:-1, :-1] & valid_2d[:-1, 1:] & valid_2d[1:, 1:] & valid_2d[1:, :-1]
                )
                jj, ii = np.nonzero(cell_ok)
                nx_i = int(grid.nx)
                v00 = jj * nx_i + ii
                quads_arr = (
                    np.column_stack([v00, v00 + 1, v00 + nx_i + 1, v00 + nx_i]).astype(
                        np.uint32, copy=False
                    )
                    if jj.size > 0
                    else np.empty((0, 4), dtype=np.uint32)
                )
                return {
                    "kind": "unstructured",
                    "lats_rad": np.ascontiguousarray(
                        np.deg2rad(safe_lats).reshape(-1), dtype=np.float64
                    ),
                    "lons_rad": np.ascontiguousarray(
                        np.deg2rad(safe_lons).reshape(-1), dtype=np.float64
                    ),
                    "quads": quads_arr,
                }
        return {
            "kind": "curvilinear",
            "lats_rad": np.ascontiguousarray(np.deg2rad(lats_deg).reshape(-1), dtype=np.float64),
            "lons_rad": np.ascontiguousarray(np.deg2rad(lons_deg).reshape(-1), dtype=np.float64),
            "ny": int(grid.ny),
            "nx": int(grid.nx),
            "periodic_x": False,
            "tripolar_north": False,
        }
    if isinstance(grid, UnstructuredGrid):
        lats_rad, lons_rad = grid.latlon_rad()
        spec: dict[str, object] = {
            "kind": "unstructured",
            "lats_rad": np.ascontiguousarray(lats_rad, dtype=np.float64),
            "lons_rad": np.ascontiguousarray(lons_rad, dtype=np.float64),
        }
        if grid.triangles is not None:
            spec["triangles"] = grid.triangles
        if grid.quads is not None:
            spec["quads"] = grid.quads
        if grid.cell_offsets is not None and grid.cell_vertices is not None:
            spec["cell_offsets"] = grid.cell_offsets
            spec["cell_vertices"] = grid.cell_vertices
        return spec
    raise ValueError(f"unsupported grid type for nabla operator: {type(grid).__name__}")


def _infer_grid_from_dataarray_coords(da: xr.DataArray):
    """Fallback coordinate-based grid inference when a DataArray has no GRIB grid attrs."""
    lat_name = "latitude" if "latitude" in da.coords else ("lat" if "lat" in da.coords else None)
    lon_name = "longitude" if "longitude" in da.coords else ("lon" if "lon" in da.coords else None)
    if lat_name is None or lon_name is None:
        return None
    lat_c = da.coords[lat_name]
    lon_c = da.coords[lon_name]
    if lat_c.ndim == 1 and lon_c.ndim == 1:
        if lat_c.dims != lon_c.dims and lat_c.dims[0] in da.dims and lon_c.dims[0] in da.dims:
            return regular_latlon_grid(
                latitudes=np.asarray(lat_c.values, dtype=np.float64),
                longitudes=np.asarray(lon_c.values, dtype=np.float64),
            )
        if lat_c.dims == lon_c.dims and lat_c.dims[0] in da.dims:
            return unstructured_grid(
                np.asarray(lat_c.values, dtype=np.float64),
                np.asarray(lon_c.values, dtype=np.float64),
            )
    if (
        lat_c.ndim == 2
        and lon_c.ndim == 2
        and lat_c.dims == lon_c.dims
        and set(lat_c.dims).issubset(set(da.dims))
    ):
        return curvilinear_grid(
            np.asarray(lat_c.values, dtype=np.float64),
            np.asarray(lon_c.values, dtype=np.float64),
        )
    return None


def _resolve_grid(obj, *, grid, source_grid):
    if grid is not None and source_grid is not None:
        raise ValueError("pass either grid or source_grid, not both")
    raw = grid if grid is not None else source_grid
    if raw is not None:
        if isinstance(
            raw,
            (
                GaussianGrid,
                RegularLatLonGrid,
                HealpixGrid,
                CurvilinearGrid,
                ProjectedGrid,
                UnstructuredGrid,
                CubedSphereGrid,
            ),
        ):
            return raw
        if isinstance(raw, Mapping) and "kind" in raw:
            return dict(raw)
        return parse_grid(raw)
    if is_dataarray(obj):
        try:
            return parse_grid(infer_source_grid(obj))
        except ValueError:
            pass
        inferred = _infer_grid_from_dataarray_coords(obj)
        if inferred is not None:
            return inferred
    raise ValueError("grid or source_grid is required when it cannot be inferred from metadata")


def _extract_da_horiz_dims(
    da: xr.DataArray,
    *,
    grid,
    expected_shape: tuple[int, ...],
) -> tuple[tuple[str, ...], list[str]]:
    if isinstance(grid, CubedSphereGrid):
        return _extract_cubed_sphere_da_dims(da, grid)
    if len(expected_shape) == 1:
        size = expected_shape[0]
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
        raise ValueError(f"could not find 1D horizontal dimension of size {size} in {da.dims}")

    if len(expected_shape) == 2:
        for pair in (
            ("latitude", "longitude"),
            ("lat", "lon"),
            ("y", "x"),
            ("j", "i"),
        ):
            if (
                pair[0] in da.dims
                and pair[1] in da.dims
                and (da.sizes[pair[0]], da.sizes[pair[1]]) == expected_shape
            ):
                return pair, [str(d) for d in da.dims if d not in pair]
        if da.ndim >= 2 and da.shape[-2:] == expected_shape:
            hdims = (str(da.dims[-2]), str(da.dims[-1]))
            return hdims, [str(d) for d in da.dims if d not in hdims]
        raise ValueError(
            f"could not identify 2D horizontal dims of shape {expected_shape} in {da.dims}"
        )
    raise ValueError(f"unexpected horizontal shape {expected_shape}")


def _resolve_numpy_axes(
    arr: np.ndarray,
    expected_shape: tuple[int, ...],
    npoints: int,
    axis: int | tuple[int, ...],
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return ``(axes, effective_horiz_shape)``, allowing flat ``(npoints,)`` when unambiguous."""
    hndim = len(expected_shape)
    if hndim >= 2 and not isinstance(axis, tuple) and int(axis) == -1:
        if arr.ndim >= hndim and arr.shape[-hndim:] == expected_shape:
            return tuple(range(arr.ndim - hndim, arr.ndim)), expected_shape
        if arr.ndim >= 1 and arr.shape[-1] == npoints:
            return (arr.ndim - 1,), (npoints,)
        raise ValueError(
            f"input shape {arr.shape} does not match grid horizontal shape {expected_shape} "
            f"or flat size ({npoints},)"
        )

    axes: tuple[int, ...]
    eff_shape: tuple[int, ...]
    if hndim == 1:
        if isinstance(axis, tuple):
            if len(axis) != 1:
                raise ValueError(f"axis must identify 1 horizontal dimension, got {axis!r}")
            axes = (int(axis[0]),)
        else:
            axes = (int(axis),)
        eff_shape = expected_shape
    elif isinstance(axis, tuple):
        axes = tuple(int(v) for v in axis)
        eff_shape = expected_shape
    else:
        a_norm = int(axis) + arr.ndim if int(axis) < 0 else int(axis)
        if 0 <= a_norm < arr.ndim and arr.shape[a_norm] == npoints:
            return (a_norm,), (npoints,)
        raise ValueError(
            f"grid {expected_shape} requires {hndim}D axis tuple or axis=-1"
        )

    axes = tuple(a + arr.ndim if a < 0 else a for a in axes)
    if len(axes) != len(eff_shape) or len(set(axes)) != len(eff_shape):
        raise ValueError(f"axis must identify {len(eff_shape)} distinct horizontal dimension(s)")
    if any(a < 0 or a >= arr.ndim for a in axes):
        raise ValueError("axis is out of bounds")
    actual = tuple(arr.shape[a] for a in axes)
    if actual != eff_shape:
        raise ValueError(f"horizontal shape must be {eff_shape}, got {actual}")
    return axes, eff_shape


def _move_to_end(
    arr: np.ndarray,
    axes: tuple[int, ...],
) -> tuple[np.ndarray, tuple[int, ...], tuple[int, ...] | None]:
    leading_axes = tuple(i for i in range(arr.ndim) if i not in axes)
    perm = leading_axes + axes
    if perm == tuple(range(arr.ndim)):
        return arr, arr.shape[: len(leading_axes)], None
    moved = np.transpose(arr, perm)
    inv_perm = tuple(int(v) for v in np.argsort(perm))
    return moved, moved.shape[: len(leading_axes)], inv_perm


def _ensure_contiguous_dtype(arr: np.ndarray, target_dtype: np.dtype) -> np.ndarray:
    if arr.dtype == target_dtype and arr.flags.c_contiguous:
        return arr
    return np.ascontiguousarray(arr, dtype=target_dtype)


def _prepare_mask(
    raw_mask,
    *,
    horiz_shape: tuple[int, ...],
    leading_shape: tuple[int, ...],
    npoints: int,
    axes: tuple[int, ...] | None = None,
    leading_dims: list[str] | None = None,
    hdims: tuple[str, ...] | None = None,
) -> np.ndarray | None:
    if raw_mask is None:
        return None
    if is_dataarray(raw_mask):
        if (
            leading_dims is not None
            and hdims is not None
            and set(raw_mask.dims) == set(leading_dims) | set(hdims)
        ):
            m = np.asarray(raw_mask.transpose(*leading_dims, *hdims).values)
        elif hdims is not None and set(raw_mask.dims) == set(hdims):
            m = np.asarray(raw_mask.transpose(*hdims).values)
        else:
            m = np.asarray(raw_mask.values)
    else:
        m = np.asarray(raw_mask)

    if m.shape == horiz_shape or m.shape == (npoints,):
        mc = (
            m
            if (m.dtype == np.bool_ and m.flags.c_contiguous)
            else np.ascontiguousarray(m, dtype=bool)
        )
        return mc.reshape((npoints,))

    nfields = 1 if not leading_shape else int(np.prod(leading_shape))
    full_expected = leading_shape + horiz_shape
    if leading_shape and (m.shape == full_expected or m.shape == (nfields, npoints)):
        mc = (
            m
            if (m.dtype == np.bool_ and m.flags.c_contiguous)
            else np.ascontiguousarray(m, dtype=bool)
        )
        return mc.reshape((nfields, npoints))

    if leading_shape and axes is not None and m.ndim == len(full_expected):
        moved_m, moved_lead, _ = _move_to_end(m, axes)
        if moved_lead == leading_shape:
            mc = (
                moved_m
                if (moved_m.dtype == np.bool_ and moved_m.flags.c_contiguous)
                else np.ascontiguousarray(moved_m, dtype=bool)
            )
            return mc.reshape((nfields, npoints))

    raise ValueError(
        f"mask shape {m.shape} does not match horizontal shape {horiz_shape} "
        f"or full batch shape {full_expected}"
    )


def _wrap_same_grid_da(
    data: np.ndarray,
    template: xr.DataArray,
    target_dims: tuple[str, ...],
    *,
    op_name: str,
    grid_label: str,
    poles_missing_values: bool,
    radius: float,
    keep_attrs: bool,
    out_name: str | None,
) -> xr.DataArray:
    """Wrap same-grid operator output into an ``xarray.DataArray``.

    Preserves exact dimension order, all horizontal coordinates, all leading/scalar
    coordinates, and valid CF-1.8 ``grid_mapping`` / 0-D CRS coordinates.
    """
    xr = import_xarray()
    coords = {name: getattr(coord, "variable", coord) for name, coord in template.coords.items()}
    attrs = dict(template.attrs) if keep_attrs else {}
    attrs = append_history(
        attrs,
        f"fullpos {op_name} grid={grid_label} "
        f"poles_missing_values={bool(poles_missing_values)} radius={float(radius):g}",
    )
    da = xr.DataArray(data, dims=target_dims, coords=coords, name=out_name, attrs=attrs)
    if da.dims != template.dims:
        da = da.transpose(*template.dims)
    return da


def _resolve_mask_arg(mask, src_mask):
    if mask is not None and src_mask is not None:
        raise ValueError("pass either mask or src_mask, not both")
    return mask if mask is not None else src_mask


def _space_view_disk_mask(resolved) -> np.ndarray | None:
    if isinstance(resolved, ProjectedGrid) and resolved.projection == "space_view":
        mask = resolved.earth_disk_mask()
        if not bool(mask.all()):
            return mask
    return None


def _apply_space_view_mask(
    arr: np.ndarray,
    disk_mask: np.ndarray | None,
    leading_shape: tuple[int, ...],
) -> np.ndarray:
    if disk_mask is None:
        return arr
    bmask = disk_mask.reshape((1,) * len(leading_shape) + disk_mask.shape)
    return np.where(bmask, arr, arr.dtype.type(np.nan))


def _merge_space_view_mask(mask_arr: np.ndarray | None, disk_mask: np.ndarray | None) -> np.ndarray | None:
    if disk_mask is None:
        return mask_arr
    flat_disk = disk_mask.reshape(-1)
    if mask_arr is None:
        return flat_disk
    if mask_arr.ndim == 1:
        return mask_arr & flat_disk
    return mask_arr & flat_disk.reshape((1, -1))


@overload
def nabla_gradient(
    values: xr.DataArray,
    *,
    grid: Any = None,
    source_grid: Any = None,
    mask: Any = None,
    src_mask: Any = None,
    poles_missing_values: bool = False,
    radius: float = EARTH_RADIUS,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
) -> tuple[xr.DataArray, xr.DataArray]: ...


@overload
def nabla_gradient(
    values: np.ndarray[Any, Any],
    *,
    grid: Any = None,
    source_grid: Any = None,
    mask: Any = None,
    src_mask: Any = None,
    poles_missing_values: bool = False,
    radius: float = EARTH_RADIUS,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]: ...


def nabla_gradient(
    values,
    *,
    grid=None,
    source_grid=None,
    mask=None,
    src_mask=None,
    poles_missing_values: bool = False,
    radius: float = EARTH_RADIUS,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
):
    """Compute the spherical finite-volume horizontal gradient ``(df_dx, df_dy)``.

    Returns eastward ``(1 / (R cos phi)) * df/dlambda`` and northward
    ``(1 / R) * df/dphi`` derivatives in native ``float32`` or ``float64`` precision.

    Supports regular & reduced Gaussian (``F*``, ``O*``, ``N*``), ``RegularLatLonGrid``
    (``LL*``), ``HealpixGrid`` (``H*`` / ``HN*``), ``CurvilinearGrid`` (``ORCA``),
    ``ProjectedGrid`` (Lambert, Mercator, Polar Stereographic, Rotated Lat-Lon),
    and ``UnstructuredGrid`` (triangle/quad/mixed meshes and connectivity-free point clouds).
    """
    raw_mask = _resolve_mask_arg(mask, src_mask)
    resolved = _resolve_grid(values, grid=grid, source_grid=source_grid)
    grid_spec = resolved if isinstance(resolved, dict) else _grid_to_nabla_spec(resolved)
    if isinstance(resolved, dict):
        expected_shape = None
        grid_lbl = str(resolved.get("kind", "custom"))
    else:
        expected_shape = _grid_horiz_shape(resolved)
        grid_lbl = _grid_label(resolved)

    disk_mask = _space_view_disk_mask(resolved)

    native_fn = _load_native_fn("nabla_gradient_batch")

    if is_dataarray(values):
        if expected_shape is None:
            raise ValueError("xarray DataArray input requires a FullPos grid object or specifier")
        hdims, leading_dims = _extract_da_horiz_dims(
            values, grid=resolved, expected_shape=expected_shape
        )
        eff_shape = tuple(int(values.sizes[d]) for d in hdims)
        target_dims = (*leading_dims, *hdims)
        transposed = values if values.dims == target_dims else values.transpose(*target_dims)
        leading_shape = transposed.shape[: len(leading_dims)]
        raw_vals = np.asarray(transposed.values)
        work_dtype = np.dtype(np.float32) if raw_vals.dtype == np.float32 else np.dtype(np.float64)
        vals_c = _ensure_contiguous_dtype(raw_vals, work_dtype)
        npoints = int(np.prod(eff_shape))
        flat = vals_c.reshape((npoints,)) if not leading_shape else vals_c.reshape((-1, npoints))
        mask_arr = _prepare_mask(
            raw_mask,
            horiz_shape=eff_shape,
            leading_shape=leading_shape,
            npoints=npoints,
            leading_dims=leading_dims,
            hdims=hdims,
        )
        out_shape = leading_shape + eff_shape
        if leading_shape and 0 in leading_shape:
            gx_arr = np.empty(out_shape, dtype=work_dtype)
            gy_arr = np.empty(out_shape, dtype=work_dtype)
        else:
            gx_flat, gy_flat = native_fn(
                flat,
                grid_spec,
                src_mask=_merge_space_view_mask(mask_arr, disk_mask),
                poles_missing_values=bool(poles_missing_values),
                radius=float(radius),
            )
            gx_arr = _apply_space_view_mask(
                np.asarray(gx_flat, dtype=work_dtype).reshape(out_shape), disk_mask, leading_shape
            )
            gy_arr = _apply_space_view_mask(
                np.asarray(gy_flat, dtype=work_dtype).reshape(out_shape), disk_mask, leading_shape
            )
        base_name = values.name if isinstance(values.name, str) else None
        da_x = _wrap_same_grid_da(
            gx_arr,
            values,
            target_dims,
            op_name="nabla_gradient",
            grid_label=grid_lbl,
            poles_missing_values=poles_missing_values,
            radius=radius,
            keep_attrs=keep_attrs,
            out_name=f"{base_name}_dx" if base_name else None,
        )
        da_y = _wrap_same_grid_da(
            gy_arr,
            values,
            target_dims,
            op_name="nabla_gradient",
            grid_label=grid_lbl,
            poles_missing_values=poles_missing_values,
            radius=radius,
            keep_attrs=keep_attrs,
            out_name=f"{base_name}_dy" if base_name else None,
        )
        return da_x, da_y

    arr = np.asarray(values)
    axes: tuple[int, ...]
    if expected_shape is None:
        eff_shape = (arr.shape[-1],)
        axes = (arr.ndim - 1,)
        npoints = arr.shape[-1]
    else:
        npoints = int(np.prod(expected_shape))
        axes, eff_shape = _resolve_numpy_axes(arr, expected_shape, npoints, axis)
    moved, leading_shape, inv_perm = _move_to_end(arr, axes)
    work_dtype = np.dtype(np.float32) if moved.dtype == np.float32 else np.dtype(np.float64)
    vals_c = _ensure_contiguous_dtype(moved, work_dtype)
    flat = vals_c.reshape((npoints,)) if not leading_shape else vals_c.reshape((-1, npoints))
    mask_arr = _prepare_mask(
        raw_mask,
        horiz_shape=eff_shape,
        leading_shape=leading_shape,
        npoints=npoints,
        axes=axes,
    )
    out_shape = leading_shape + eff_shape
    if leading_shape and 0 in leading_shape:
        gx_arr = np.empty(out_shape, dtype=work_dtype)
        gy_arr = np.empty(out_shape, dtype=work_dtype)
    else:
        gx_flat, gy_flat = native_fn(
            flat,
            grid_spec,
            src_mask=_merge_space_view_mask(mask_arr, disk_mask),
            poles_missing_values=bool(poles_missing_values),
            radius=float(radius),
        )
        gx_arr = _apply_space_view_mask(
            np.asarray(gx_flat, dtype=work_dtype).reshape(out_shape), disk_mask, leading_shape
        )
        gy_arr = _apply_space_view_mask(
            np.asarray(gy_flat, dtype=work_dtype).reshape(out_shape), disk_mask, leading_shape
        )
    if inv_perm is not None:
        gx_arr = np.transpose(gx_arr, inv_perm)
        gy_arr = np.transpose(gy_arr, inv_perm)
    return gx_arr, gy_arr


def _run_vector_operator(
    u,
    v,
    *,
    op_name: str,
    native_name: str,
    default_da_name: str,
    grid=None,
    source_grid=None,
    mask=None,
    src_mask=None,
    poles_missing_values: bool = False,
    radius: float = EARTH_RADIUS,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
):
    raw_mask = _resolve_mask_arg(mask, src_mask)
    template_da = u if is_dataarray(u) else (v if is_dataarray(v) else None)
    resolved = _resolve_grid(
        template_da if template_da is not None else u,
        grid=grid,
        source_grid=source_grid,
    )
    grid_spec = resolved if isinstance(resolved, dict) else _grid_to_nabla_spec(resolved)
    if isinstance(resolved, dict):
        expected_shape = None
        grid_lbl = str(resolved.get("kind", "custom"))
    else:
        expected_shape = _grid_horiz_shape(resolved)
        grid_lbl = _grid_label(resolved)

    native_fn = _load_native_fn(native_name)
    disk_mask = _space_view_disk_mask(resolved)

    if template_da is not None:
        if expected_shape is None:
            raise ValueError("xarray DataArray input requires a FullPos grid object or specifier")
        hdims, leading_dims = _extract_da_horiz_dims(
            template_da, grid=resolved, expected_shape=expected_shape
        )
        eff_shape = tuple(int(template_da.sizes[d]) for d in hdims)
        target_dims = (*leading_dims, *hdims)
        u_t = u.transpose(*target_dims) if is_dataarray(u) and u.dims != target_dims else u
        v_t = v.transpose(*target_dims) if is_dataarray(v) and v.dims != target_dims else v
        u_raw = np.asarray(u_t.values if is_dataarray(u_t) else u_t)
        v_raw = np.asarray(v_t.values if is_dataarray(v_t) else v_t)
        if u_raw.shape != v_raw.shape:
            raise ValueError(f"u shape {u_raw.shape} must match v shape {v_raw.shape}")
        leading_shape = u_raw.shape[: len(leading_dims)]
        work_dtype = (
            np.dtype(np.float32)
            if (u_raw.dtype == np.float32 and v_raw.dtype == np.float32)
            else np.dtype(np.float64)
        )
        u_c = _ensure_contiguous_dtype(u_raw, work_dtype)
        v_c = _ensure_contiguous_dtype(v_raw, work_dtype)
        npoints = int(np.prod(eff_shape))
        u_flat = u_c.reshape((npoints,)) if not leading_shape else u_c.reshape((-1, npoints))
        v_flat = v_c.reshape((npoints,)) if not leading_shape else v_c.reshape((-1, npoints))
        mask_arr = _prepare_mask(
            raw_mask,
            horiz_shape=eff_shape,
            leading_shape=leading_shape,
            npoints=npoints,
            leading_dims=leading_dims,
            hdims=hdims,
        )
        out_shape = leading_shape + eff_shape
        if leading_shape and 0 in leading_shape:
            out_arr = np.empty(out_shape, dtype=work_dtype)
        else:
            out_flat = native_fn(
                u_flat,
                v_flat,
                grid_spec,
                src_mask=_merge_space_view_mask(mask_arr, disk_mask),
                poles_missing_values=bool(poles_missing_values),
                radius=float(radius),
            )
            out_arr = _apply_space_view_mask(
                np.asarray(out_flat, dtype=work_dtype).reshape(out_shape), disk_mask, leading_shape
            )
        return _wrap_same_grid_da(
            out_arr,
            template_da,
            target_dims,
            op_name=op_name,
            grid_label=grid_lbl,
            poles_missing_values=poles_missing_values,
            radius=radius,
            keep_attrs=keep_attrs,
            out_name=default_da_name,
        )

    u_arr = np.asarray(u)
    v_arr = np.asarray(v)
    if u_arr.shape != v_arr.shape:
        raise ValueError(f"u shape {u_arr.shape} must match v shape {v_arr.shape}")
    axes: tuple[int, ...]
    if expected_shape is None:
        eff_shape = (u_arr.shape[-1],)
        axes = (u_arr.ndim - 1,)
        npoints = u_arr.shape[-1]
    else:
        npoints = int(np.prod(expected_shape))
        axes, eff_shape = _resolve_numpy_axes(u_arr, expected_shape, npoints, axis)
    u_moved, leading_shape, inv_perm = _move_to_end(u_arr, axes)
    v_moved, _, _ = _move_to_end(v_arr, axes)
    work_dtype = (
        np.dtype(np.float32)
        if (u_moved.dtype == np.float32 and v_moved.dtype == np.float32)
        else np.dtype(np.float64)
    )
    u_c = _ensure_contiguous_dtype(u_moved, work_dtype)
    v_c = _ensure_contiguous_dtype(v_moved, work_dtype)
    u_flat = u_c.reshape((npoints,)) if not leading_shape else u_c.reshape((-1, npoints))
    v_flat = v_c.reshape((npoints,)) if not leading_shape else v_c.reshape((-1, npoints))
    mask_arr = _prepare_mask(
        raw_mask,
        horiz_shape=eff_shape,
        leading_shape=leading_shape,
        npoints=npoints,
        axes=axes,
    )
    out_shape = leading_shape + eff_shape
    if leading_shape and 0 in leading_shape:
        out_arr = np.empty(out_shape, dtype=work_dtype)
    else:
        out_flat = native_fn(
            u_flat,
            v_flat,
            grid_spec,
            src_mask=_merge_space_view_mask(mask_arr, disk_mask),
            poles_missing_values=bool(poles_missing_values),
            radius=float(radius),
        )
        out_arr = _apply_space_view_mask(
            np.asarray(out_flat, dtype=work_dtype).reshape(out_shape), disk_mask, leading_shape
        )
    if inv_perm is not None:
        out_arr = np.transpose(out_arr, inv_perm)
    return out_arr


@overload
def nabla_divergence(
    u: xr.DataArray,
    v: xr.DataArray,
    *,
    grid: Any = None,
    source_grid: Any = None,
    mask: Any = None,
    src_mask: Any = None,
    poles_missing_values: bool = False,
    radius: float = EARTH_RADIUS,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
) -> xr.DataArray: ...


@overload
def nabla_divergence(
    u: np.ndarray[Any, Any],
    v: np.ndarray[Any, Any],
    *,
    grid: Any = None,
    source_grid: Any = None,
    mask: Any = None,
    src_mask: Any = None,
    poles_missing_values: bool = False,
    radius: float = EARTH_RADIUS,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
) -> np.ndarray[Any, Any]: ...


def nabla_divergence(
    u,
    v,
    *,
    grid=None,
    source_grid=None,
    mask=None,
    src_mask=None,
    poles_missing_values: bool = False,
    radius: float = EARTH_RADIUS,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
):
    """Compute conservative spherical finite-volume divergence ``div(u, v)``.

    Vector inputs ``(u, v)`` must be geographic eastward and northward components.
    For grid-relative winds on a :class:`~fullpos.grids.ProjectedGrid`, rotate to
    geographic components first with ``rotate_winds_to_grid(..., inverse=True)``.
    """
    return _run_vector_operator(
        u,
        v,
        op_name="nabla_divergence",
        native_name="nabla_divergence_batch",
        default_da_name="divergence",
        grid=grid,
        source_grid=source_grid,
        mask=mask,
        src_mask=src_mask,
        poles_missing_values=poles_missing_values,
        radius=radius,
        axis=axis,
        keep_attrs=keep_attrs,
    )


@overload
def nabla_curl(
    u: xr.DataArray,
    v: xr.DataArray,
    *,
    grid: Any = None,
    source_grid: Any = None,
    mask: Any = None,
    src_mask: Any = None,
    poles_missing_values: bool = False,
    radius: float = EARTH_RADIUS,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
) -> xr.DataArray: ...


@overload
def nabla_curl(
    u: np.ndarray[Any, Any],
    v: np.ndarray[Any, Any],
    *,
    grid: Any = None,
    source_grid: Any = None,
    mask: Any = None,
    src_mask: Any = None,
    poles_missing_values: bool = False,
    radius: float = EARTH_RADIUS,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
) -> np.ndarray[Any, Any]: ...


def nabla_curl(
    u,
    v,
    *,
    grid=None,
    source_grid=None,
    mask=None,
    src_mask=None,
    poles_missing_values: bool = False,
    radius: float = EARTH_RADIUS,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
):
    """Compute conservative spherical finite-volume vertical curl / vorticity ``curl(u, v)``.

    Vector inputs ``(u, v)`` must be geographic eastward and northward components.
    For grid-relative winds on a :class:`~fullpos.grids.ProjectedGrid`, rotate to
    geographic components first with ``rotate_winds_to_grid(..., inverse=True)``.
    """
    return _run_vector_operator(
        u,
        v,
        op_name="nabla_curl",
        native_name="nabla_curl_batch",
        default_da_name="vorticity",
        grid=grid,
        source_grid=source_grid,
        mask=mask,
        src_mask=src_mask,
        poles_missing_values=poles_missing_values,
        radius=radius,
        axis=axis,
        keep_attrs=keep_attrs,
    )


@overload
def nabla_laplacian(
    values: xr.DataArray,
    *,
    grid: Any = None,
    source_grid: Any = None,
    mask: Any = None,
    src_mask: Any = None,
    poles_missing_values: bool = False,
    radius: float = EARTH_RADIUS,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
) -> xr.DataArray: ...


@overload
def nabla_laplacian(
    values: np.ndarray[Any, Any],
    *,
    grid: Any = None,
    source_grid: Any = None,
    mask: Any = None,
    src_mask: Any = None,
    poles_missing_values: bool = False,
    radius: float = EARTH_RADIUS,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
) -> np.ndarray[Any, Any]: ...


def nabla_laplacian(
    values,
    *,
    grid=None,
    source_grid=None,
    mask=None,
    src_mask=None,
    poles_missing_values: bool = False,
    radius: float = EARTH_RADIUS,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
):
    """Compute conservative spherical finite-volume scalar Laplacian ``nabla^2 f``."""
    raw_mask = _resolve_mask_arg(mask, src_mask)
    resolved = _resolve_grid(values, grid=grid, source_grid=source_grid)
    grid_spec = resolved if isinstance(resolved, dict) else _grid_to_nabla_spec(resolved)
    if isinstance(resolved, dict):
        expected_shape = None
        grid_lbl = str(resolved.get("kind", "custom"))
    else:
        expected_shape = _grid_horiz_shape(resolved)
        grid_lbl = _grid_label(resolved)

    native_fn = _load_native_fn("nabla_laplacian_batch")
    disk_mask = _space_view_disk_mask(resolved)

    if is_dataarray(values):
        if expected_shape is None:
            raise ValueError("xarray DataArray input requires a FullPos grid object or specifier")
        hdims, leading_dims = _extract_da_horiz_dims(
            values, grid=resolved, expected_shape=expected_shape
        )
        eff_shape = tuple(int(values.sizes[d]) for d in hdims)
        target_dims = (*leading_dims, *hdims)
        transposed = values if values.dims == target_dims else values.transpose(*target_dims)
        leading_shape = transposed.shape[: len(leading_dims)]
        raw_vals = np.asarray(transposed.values)
        work_dtype = np.dtype(np.float32) if raw_vals.dtype == np.float32 else np.dtype(np.float64)
        vals_c = _ensure_contiguous_dtype(raw_vals, work_dtype)
        npoints = int(np.prod(eff_shape))
        flat = vals_c.reshape((npoints,)) if not leading_shape else vals_c.reshape((-1, npoints))
        mask_arr = _prepare_mask(
            raw_mask,
            horiz_shape=eff_shape,
            leading_shape=leading_shape,
            npoints=npoints,
            leading_dims=leading_dims,
            hdims=hdims,
        )
        out_shape = leading_shape + eff_shape
        if leading_shape and 0 in leading_shape:
            out_arr = np.empty(out_shape, dtype=work_dtype)
        else:
            out_flat = native_fn(
                flat,
                grid_spec,
                src_mask=_merge_space_view_mask(mask_arr, disk_mask),
                poles_missing_values=bool(poles_missing_values),
                radius=float(radius),
            )
            out_arr = _apply_space_view_mask(
                np.asarray(out_flat, dtype=work_dtype).reshape(out_shape), disk_mask, leading_shape
            )
        return _wrap_same_grid_da(
            out_arr,
            values,
            target_dims,
            op_name="nabla_laplacian",
            grid_label=grid_lbl,
            poles_missing_values=poles_missing_values,
            radius=radius,
            keep_attrs=keep_attrs,
            out_name=str(values.name) if values.name is not None else None,
        )

    arr = np.asarray(values)
    axes: tuple[int, ...]
    if expected_shape is None:
        eff_shape = (arr.shape[-1],)
        axes = (arr.ndim - 1,)
        npoints = arr.shape[-1]
    else:
        npoints = int(np.prod(expected_shape))
        axes, eff_shape = _resolve_numpy_axes(arr, expected_shape, npoints, axis)
    moved, leading_shape, inv_perm = _move_to_end(arr, axes)
    work_dtype = np.dtype(np.float32) if moved.dtype == np.float32 else np.dtype(np.float64)
    vals_c = _ensure_contiguous_dtype(moved, work_dtype)
    flat = vals_c.reshape((npoints,)) if not leading_shape else vals_c.reshape((-1, npoints))
    mask_arr = _prepare_mask(
        raw_mask,
        horiz_shape=eff_shape,
        leading_shape=leading_shape,
        npoints=npoints,
        axes=axes,
    )
    out_shape = leading_shape + eff_shape
    if leading_shape and 0 in leading_shape:
        out_arr = np.empty(out_shape, dtype=work_dtype)
    else:
        out_flat = native_fn(
            flat,
            grid_spec,
            src_mask=_merge_space_view_mask(mask_arr, disk_mask),
            poles_missing_values=bool(poles_missing_values),
            radius=float(radius),
        )
        out_arr = _apply_space_view_mask(
            np.asarray(out_flat, dtype=work_dtype).reshape(out_shape), disk_mask, leading_shape
        )
    if inv_perm is not None:
        out_arr = np.transpose(out_arr, inv_perm)
    return out_arr


__all__ = [
    "EARTH_RADIUS",
    "nabla_curl",
    "nabla_divergence",
    "nabla_gradient",
    "nabla_laplacian",
]
