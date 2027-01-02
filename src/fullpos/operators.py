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

import weakref
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

from ._grid_utils import (
    _IDENTITY_ORIENT,
    RegularGridOrient,
    _chunk_slices,
    _resolve_regular_grid_orient,
    _validate_regular_coord_alignment,
    resolve_grid_radius,
)
from ._mask_validation import coerce_bool_mask, coerce_lazy_bool_mask
from ._resource_budget import (
    OperatorCostProfile,
    active_num_threads,
    map_blocks_with_context,
    resolve_slab_chunk_size,
    scoped_threads,
)
from ._xarray_compat import import_xarray, is_dask_array, is_dataarray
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
from .interpolation._grid_utils import (
    _align_labeled_mask,
    _extract_da_horiz_dims as _extract_da_horiz_dims,
    _grid_horiz_shape as _grid_horiz_shape,
)
from .metadata import append_history, infer_source_grid
from .native import load_native_fn

if TYPE_CHECKING:
    import xarray as xr

EARTH_RADIUS: float = EARTH_RADIUS_ECMWF

_GRID_SPEC_CACHE_MAX = 8
_GRID_SPEC_CACHE: dict[
    int, tuple[weakref.ReferenceType[object], dict[str, object]]
] = {}


def _evict_grid_spec(gid: int) -> None:
    _GRID_SPEC_CACHE.pop(gid, None)


def _load_native_fn(name: str):
    return load_native_fn(name)


def _grid_label(grid) -> str:
    if isinstance(grid, (ProjectedGrid, CubedSphereGrid)):
        return grid.display_name
    return str(
        getattr(grid, "canonical_name", getattr(grid, "name", type(grid).__name__))
    )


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
        if grid.projection in {"space_view", "albers", "laea"}:
            valid_2d = np.isfinite(lats_deg) & np.isfinite(lons_deg)
            if not bool(valid_2d.all()):
                safe_lats = np.where(valid_2d, lats_deg, 0.0)
                safe_lons = np.where(valid_2d, lons_deg, 0.0)
                cell_ok = (
                    valid_2d[:-1, :-1]
                    & valid_2d[:-1, 1:]
                    & valid_2d[1:, 1:]
                    & valid_2d[1:, :-1]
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
            "lats_rad": np.ascontiguousarray(
                np.deg2rad(lats_deg).reshape(-1), dtype=np.float64
            ),
            "lons_rad": np.ascontiguousarray(
                np.deg2rad(lons_deg).reshape(-1), dtype=np.float64
            ),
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
    lat_name = (
        "latitude"
        if "latitude" in da.coords
        else ("lat" if "lat" in da.coords else None)
    )
    lon_name = (
        "longitude"
        if "longitude" in da.coords
        else ("lon" if "lon" in da.coords else None)
    )
    if lat_name is None or lon_name is None:
        return None
    lat_c = da.coords[lat_name]
    lon_c = da.coords[lon_name]
    if lat_c.ndim == 1 and lon_c.ndim == 1:
        if (
            lat_c.dims != lon_c.dims
            and lat_c.dims[0] in da.dims
            and lon_c.dims[0] in da.dims
        ):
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
    raise ValueError(
        "grid or source_grid is required when it cannot be inferred from metadata"
    )


def _resolve_axes(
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
                raise ValueError(
                    f"axis must identify 1 horizontal dimension, got {axis!r}"
                )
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
        raise ValueError(
            f"axis must identify {len(eff_shape)} distinct horizontal dimension(s)"
        )
    if any(a < 0 or a >= arr.ndim for a in axes):
        raise ValueError("axis is out of bounds")
    actual = tuple(arr.shape[a] for a in axes)
    if actual != eff_shape:
        raise ValueError(f"horizontal shape must be {eff_shape}, got {actual}")
    return axes, eff_shape


def _move_to_end(
    arr: Any,
    axes: tuple[int, ...],
    *,
    is_dask: bool = False,
) -> tuple[Any, tuple[int, ...], tuple[int, ...] | None]:
    leading_axes = tuple(i for i in range(arr.ndim) if i not in axes)
    perm = leading_axes + axes
    if perm == tuple(range(arr.ndim)):
        return arr, arr.shape[: len(leading_axes)], None
    if is_dask:
        import dask.array as dask_da

        moved: Any = dask_da.transpose(arr, perm)
    else:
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
    orig_shape: tuple[int, ...] | None = None,
    perm: tuple[int, ...] | None = None,
    orig_horiz_shape: tuple[int, ...] | None = None,
    spatial_perm: tuple[int, ...] | None = None,
    keep_lazy: bool = False,
) -> Any:
    if raw_mask is None:
        return None
    if is_dataarray(raw_mask):
        aligned_raw, _ = _align_labeled_mask(
            raw_mask,
            expected_shape=horiz_shape,
            leading_shape=leading_shape,
            hdims=hdims,
            leading_dims=leading_dims,
            keep_lazy=keep_lazy,
        )
        m: Any = (
            aligned_raw
            if (keep_lazy and is_dask_array(aligned_raw))
            else np.asarray(aligned_raw)
        )
    elif keep_lazy and is_dask_array(raw_mask):
        m = raw_mask
        if axes is None:
            if orig_shape is not None and m.shape == orig_shape:
                if perm is not None:
                    m = m.transpose(perm)
            elif orig_horiz_shape is not None and m.shape == orig_horiz_shape:
                if spatial_perm is not None:
                    m = m.transpose(spatial_perm)
    else:
        m = np.asarray(raw_mask)
        if axes is None:
            if orig_shape is not None and m.shape == orig_shape:
                if perm is not None:
                    m = np.transpose(m, perm)
            elif orig_horiz_shape is not None and m.shape == orig_horiz_shape:
                if spatial_perm is not None:
                    m = np.transpose(m, spatial_perm)

    nfields = 1 if not leading_shape else int(np.prod(leading_shape))
    full_expected = leading_shape + horiz_shape

    if keep_lazy and is_dask_array(m):
        m = coerce_lazy_bool_mask(m, name="src_mask")
        if axes is not None:
            canonical_axes = tuple(
                range(len(leading_shape), len(leading_shape) + len(axes))
            )
            if axes != canonical_axes and m.ndim == len(full_expected):
                moved_m, _, _ = _move_to_end(m, axes, is_dask=True)
                if moved_m.shape == full_expected:
                    m = moved_m

        if m.shape == horiz_shape or m.shape == (npoints,):
            rechunk_all = {i: -1 for i in range(m.ndim) if len(m.chunks[i]) > 1}
            m_single = m.rechunk(rechunk_all) if rechunk_all else m
            return m_single.reshape((npoints,))

        if leading_shape and m.shape == full_expected:
            n_tail = len(horiz_shape)
            rechunk_tail = {
                i: -1 for i in range(m.ndim - n_tail, m.ndim) if len(m.chunks[i]) > 1
            }
            return m.rechunk(rechunk_tail) if rechunk_tail else m

        if leading_shape and m.shape == (nfields, npoints):
            if len(leading_shape) == 1:
                m_r = m.rechunk({1: -1}) if len(m.chunks[1]) > 1 else m
            else:
                rechunk_all = {i: -1 for i in range(m.ndim) if len(m.chunks[i]) > 1}
                m_r = m.rechunk(rechunk_all) if rechunk_all else m
            return m_r.reshape(full_expected)

        raise ValueError(
            f"mask shape {m.shape} does not match horizontal shape {horiz_shape} "
            f"or full batch shape {full_expected}"
        )

    if axes is not None:
        canonical_axes = tuple(
            range(len(leading_shape), len(leading_shape) + len(axes))
        )
        if axes != canonical_axes and m.ndim == len(full_expected):
            moved_m, _, _ = _move_to_end(m, axes)
            if moved_m.shape == full_expected:
                out_shape = (npoints,) if not leading_shape else (nfields, npoints)
                return coerce_bool_mask(moved_m, name="src_mask").reshape(out_shape)

    if m.shape == horiz_shape or m.shape == (npoints,):
        return coerce_bool_mask(m, name="src_mask").reshape((npoints,))

    if leading_shape and (m.shape == full_expected or m.shape == (nfields, npoints)):
        return coerce_bool_mask(m, name="src_mask").reshape((nfields, npoints))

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
    coords = {
        name: getattr(coord, "variable", coord)
        for name, coord in template.coords.items()
    }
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
    if isinstance(resolved, ProjectedGrid) and resolved.projection in {
        "space_view",
        "albers",
        "laea",
    }:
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
    eff_disk = (
        disk_mask.reshape(-1)
        if (arr.ndim == len(leading_shape) + 1 and arr.shape[-1] == disk_mask.size)
        else disk_mask
    )
    bmask = eff_disk.reshape((1,) * len(leading_shape) + eff_disk.shape)
    return np.where(bmask, arr, arr.dtype.type(np.nan))


def _apply_space_view_mask_inplace(
    arr: np.ndarray,
    disk_mask: np.ndarray | None,
) -> np.ndarray:
    if disk_mask is None:
        return arr
    eff_disk = (
        disk_mask
        if (
            arr.ndim >= disk_mask.ndim
            and arr.shape[-disk_mask.ndim :] == disk_mask.shape
        )
        else disk_mask.reshape(-1)
    )
    arr[..., ~eff_disk] = arr.dtype.type(np.nan)
    return arr


def _merge_space_view_mask(
    mask_arr: np.ndarray | None, disk_mask: np.ndarray | None
) -> np.ndarray | None:
    if disk_mask is None:
        return mask_arr
    flat_disk = disk_mask.reshape(-1)
    if mask_arr is None:
        return flat_disk
    if mask_arr.ndim == 1:
        return mask_arr & flat_disk
    return mask_arr & flat_disk.reshape((1, -1))


def _nabla_operator_cost_profile(
    op_name: str,
    *,
    npoints: int,
    itemsize: int,
    n_outputs: int,
) -> OperatorCostProfile:
    """Build an :class:`OperatorCostProfile` for spherical finite-volume Nabla operators."""
    return OperatorCostProfile(
        name=op_name,
        fixed_table_bytes=max(0, int(npoints) * 128),
        scratch_bytes_per_unit=max(1, int(npoints) * int(itemsize) * 2),
        output_state_bytes=max(0, int(npoints) * int(itemsize) * int(n_outputs)),
        optimal_min_batch=8,
        optimal_max_batch=64,
        batch_axis_kind="level",
    )


def _extract_slab_flat(
    arr: np.ndarray,
    start: int,
    stop: int,
    *,
    lead_shape: tuple[int, ...],
    eff_shape: tuple[int, ...],
    npoints: int,
    work_dtype: np.dtype[Any],
    orient: RegularGridOrient = _IDENTITY_ORIENT,
    scratch: np.ndarray | None = None,
) -> np.ndarray:
    cnt = stop - start
    if not orient.is_identity:
        if not lead_shape:
            buf = (
                scratch
                if (
                    scratch is not None
                    and scratch.shape == eff_shape
                    and scratch.dtype == work_dtype
                )
                else np.empty(eff_shape, dtype=work_dtype)
            )
            orient.to_canonical_into(arr, buf)
            return buf.reshape((npoints,))
        buf = (
            scratch[:cnt]
            if (
                scratch is not None
                and scratch.shape[0] >= cnt
                and scratch.shape[1:] == eff_shape
                and scratch.dtype == work_dtype
            )
            else np.empty((cnt, *eff_shape), dtype=work_dtype)
        )
        orient.extract_slab_into(arr, start, stop, lead_shape=lead_shape, out=buf)
        return buf.reshape((cnt, npoints))
    if not lead_shape:
        return _ensure_contiguous_dtype(arr, work_dtype).reshape((npoints,))
    if len(lead_shape) == 1:
        return _ensure_contiguous_dtype(arr[start:stop], work_dtype).reshape(
            (-1, npoints)
        )
    if arr.flags.c_contiguous:
        slab = arr.reshape((-1, npoints))[start:stop]
        return _ensure_contiguous_dtype(slab, work_dtype)
    buf = np.empty((cnt, *eff_shape), dtype=work_dtype)
    for idx_i, flat_idx in enumerate(range(start, stop)):
        buf[idx_i] = arr[np.unravel_index(flat_idx, lead_shape)]
    return buf.reshape((cnt, npoints))


def _run_nabla_slabs(
    raw_inputs: tuple[np.ndarray, ...],
    *,
    lead_shape: tuple[int, ...],
    eff_shape: tuple[int, ...],
    npoints: int,
    work_dtype: np.dtype[Any],
    n_outputs: int,
    native_fn: Any,
    grid_spec: dict[str, object],
    merged_mask: np.ndarray | None,
    disk_mask: np.ndarray | None,
    poles_missing_values: bool,
    radius: float,
    eff_chunk_size: int,
    num_threads: int | None,
    orient: RegularGridOrient = _IDENTITY_ORIENT,
) -> tuple[np.ndarray, ...]:
    caller_shape = orient.caller_shape(eff_shape)
    out_shape = lead_shape + caller_shape
    if lead_shape and 0 in lead_shape:
        return tuple(np.empty(out_shape, dtype=work_dtype) for _ in range(n_outputs))

    nfields = 1 if not lead_shape else int(np.prod(lead_shape))
    slab_k = nfields if nfields <= 1 else min(nfields, eff_chunk_size)

    def _call_native(
        flat_args: tuple[np.ndarray, ...], mask_arg: np.ndarray | None
    ) -> tuple[np.ndarray, ...]:
        res = native_fn(
            *flat_args,
            grid_spec,
            src_mask=mask_arg,
            poles_missing_values=bool(poles_missing_values),
            radius=float(radius),
        )
        return res if n_outputs > 1 else (res,)

    with scoped_threads(num_threads):
        if nfields <= slab_k:
            flat_args = tuple(
                _extract_slab_flat(
                    a,
                    0,
                    nfields,
                    lead_shape=lead_shape,
                    eff_shape=eff_shape,
                    npoints=npoints,
                    work_dtype=work_dtype,
                    orient=orient,
                )
                for a in raw_inputs
            )
            raw_outs = _call_native(flat_args, merged_mask)
            outs: list[np.ndarray] = []
            for ro in raw_outs:
                arr_c = np.asarray(ro, dtype=work_dtype).reshape(lead_shape + eff_shape)
                if orient.is_identity:
                    arr_o = arr_c
                else:
                    arr_o = np.empty(out_shape, dtype=work_dtype)
                    orient.from_canonical_into(arr_c, arr_o)
                if disk_mask is not None:
                    arr_o = _apply_space_view_mask(arr_o, disk_mask, lead_shape)
                outs.append(arr_o)
            return tuple(outs)

        out_arrs = tuple(
            np.empty(out_shape, dtype=work_dtype) for _ in range(n_outputs)
        )
        out_views = tuple(
            o.reshape((nfields, npoints))
            if orient.is_identity
            else o.reshape((nfields, *caller_shape))
            for o in out_arrs
        )
        scratches: tuple[np.ndarray | None, ...] = (
            (None,) * len(raw_inputs)
            if orient.is_identity
            else tuple(
                np.empty((slab_k, *eff_shape), dtype=work_dtype) for _ in raw_inputs
            )
        )
        per_field_mask = merged_mask is not None and merged_mask.ndim == 2
        for start, stop in _chunk_slices(nfields, slab_k):
            slab_args = tuple(
                _extract_slab_flat(
                    a,
                    start,
                    stop,
                    lead_shape=lead_shape,
                    eff_shape=eff_shape,
                    npoints=npoints,
                    work_dtype=work_dtype,
                    orient=orient,
                    scratch=sc,
                )
                for a, sc in zip(raw_inputs, scratches, strict=True)
            )
            slab_mask = (
                merged_mask[start:stop]
                if per_field_mask and merged_mask is not None
                else merged_mask
            )
            slab_outs = _call_native(slab_args, slab_mask)
            cnt = stop - start
            for out_view, slab_o in zip(out_views, slab_outs, strict=True):
                if orient.is_identity:
                    out_view[start:stop] = np.asarray(slab_o, dtype=work_dtype).reshape(
                        (cnt, npoints)
                    )
                else:
                    orient.from_canonical_into(
                        np.asarray(slab_o, dtype=work_dtype).reshape((cnt, *eff_shape)),
                        out_view[start:stop],
                    )
        for o in out_arrs:
            _apply_space_view_mask_inplace(o, disk_mask)
        return out_arrs


def _orient_flat_mask(
    mask: np.ndarray | None,
    orient: RegularGridOrient,
    eff_shape: tuple[int, ...],
    npoints: int,
) -> np.ndarray | None:
    if mask is None or orient.is_identity or len(eff_shape) != 2:
        return mask
    caller_shape = orient.caller_shape(eff_shape)
    if mask.ndim == 1:
        m_in = mask.reshape(
            caller_shape
            if mask.size == caller_shape[0] * caller_shape[1]
            else eff_shape
        )
        return np.ascontiguousarray(orient.to_canonical(m_in)).reshape((npoints,))
    m_shape = (
        caller_shape
        if mask.shape[-1] == caller_shape[0] * caller_shape[1]
        else eff_shape
    )
    return np.ascontiguousarray(
        orient.to_canonical(mask.reshape((-1, *m_shape)))
    ).reshape((mask.shape[0], npoints))


def _run_nabla_operator(
    inputs: tuple[Any, ...],
    *,
    op_name: str,
    native_name: str,
    n_outputs: int,
    out_names: tuple[str | None, ...],
    grid=None,
    source_grid=None,
    mask=None,
    src_mask=None,
    poles_missing_values: bool = False,
    radius: float | None = None,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
):
    raw_mask = _resolve_mask_arg(mask, src_mask)
    primary_is_da = is_dataarray(inputs[0])
    template_da = (
        inputs[0]
        if primary_is_da
        else next((x for x in inputs if is_dataarray(x)), None)
    )
    resolved = _resolve_grid(
        template_da if template_da is not None else inputs[0],
        grid=grid,
        source_grid=source_grid,
    )
    eff_radius = resolve_grid_radius(
        None if isinstance(resolved, dict) else resolved,
        radius=radius,
        default=EARTH_RADIUS,
    )
    grid_spec = (
        resolved if isinstance(resolved, dict) else _grid_to_nabla_spec(resolved)
    )
    if isinstance(resolved, dict):
        expected_shape = None
        grid_lbl = str(resolved.get("kind", "custom"))
    else:
        expected_shape = _grid_horiz_shape(resolved)
        grid_lbl = _grid_label(resolved)

    native_fn = _load_native_fn(native_name)
    disk_mask = _space_view_disk_mask(resolved)

    leading_dims: list[str] | None = None
    hdims: tuple[str, ...] | None = None
    target_dims: tuple[str, ...] | None = None
    axes: tuple[int, ...] | None = None
    inv_perm: tuple[int, ...] | None = None
    da_orig_shape: tuple[int, ...] | None = None
    da_perm: tuple[int, ...] | None = None
    da_orig_horiz_shape: tuple[int, ...] | None = None
    da_spatial_perm: tuple[int, ...] | None = None

    if primary_is_da:
        primary = inputs[0]
        if expected_shape is None:
            raise ValueError(
                "xarray DataArray input requires a FullPos grid object or specifier"
            )
        hdims, leading_dims = _extract_da_horiz_dims(
            primary, grid=resolved, expected_shape=expected_shape
        )
        eff_shape = tuple(int(primary.sizes[d]) for d in hdims)
        target_dims = (*leading_dims, *hdims)
        da_orig_shape = tuple(int(s) for s in primary.shape)
        da_perm = (
            None
            if primary.dims == target_dims
            else tuple(primary.dims.index(d) for d in target_dims)
        )
        orig_hdims = tuple(d for d in primary.dims if d in hdims)
        da_orig_horiz_shape = tuple(int(primary.sizes[d]) for d in orig_hdims)
        da_spatial_perm = (
            None if orig_hdims == hdims else tuple(orig_hdims.index(d) for d in hdims)
        )
        raw_list: list[Any] = []
        for idx_inp, inp in enumerate(inputs):
            if is_dataarray(inp):
                if set(inp.dims) != set(target_dims):
                    raise ValueError(
                        f"input dims {inp.dims!r} incompatible with {target_dims!r}"
                    )
                if idx_inp > 0:
                    _validate_regular_coord_alignment(
                        primary,
                        inp,
                        hdims,
                        ref_label="u",
                        other_label="v",
                        grid=resolved,
                    )
                t_da = inp if inp.dims == target_dims else inp.transpose(*target_dims)
                raw_list.append(t_da.data)
            else:
                raw = inp if is_dask_array(inp) else np.asarray(inp)
                if tuple(raw.shape) != da_orig_shape:
                    raise ValueError(
                        f"u shape {da_orig_shape} must match v shape {tuple(raw.shape)}"
                    )
                if da_perm is not None:
                    raw = (
                        raw.transpose(da_perm)
                        if is_dask_array(raw)
                        else np.transpose(raw, da_perm)
                    )
                raw_list.append(raw)
        if len(raw_list) == 2 and raw_list[0].shape != raw_list[1].shape:
            raise ValueError(
                f"u shape {raw_list[0].shape} must match v shape {raw_list[1].shape}"
            )
        moved_raws = tuple(raw_list)
        leading_shape = moved_raws[0].shape[: len(leading_dims)]
        npoints = int(np.prod(eff_shape))
    else:
        raw0 = inputs[0] if is_dask_array(inputs[0]) else np.asarray(inputs[0])
        if expected_shape is None:
            eff_shape = (int(raw0.shape[-1]),)
            axes = (raw0.ndim - 1,)
            npoints = int(raw0.shape[-1])
        else:
            npoints = int(np.prod(expected_shape))
            axes, eff_shape = _resolve_axes(raw0, expected_shape, npoints, axis)
        mv0, leading_shape, inv_perm = _move_to_end(
            raw0, axes, is_dask=is_dask_array(raw0)
        )
        moved_list: list[Any] = [mv0]
        if template_da is not None:
            if expected_shape is None:
                raise ValueError(
                    "xarray DataArray input requires a FullPos grid object or specifier"
                )
            hdims, leading_dims = _extract_da_horiz_dims(
                template_da, grid=resolved, expected_shape=expected_shape
            )
            target_dims = (*leading_dims, *hdims)
            if set(template_da.dims) != set(target_dims):
                raise ValueError(
                    f"input dims {template_da.dims!r} incompatible with {target_dims!r}"
                )
            t_da = (
                template_da
                if template_da.dims == target_dims
                else template_da.transpose(*target_dims)
            )
            mv_i = t_da.data
            if mv0.shape != mv_i.shape:
                raise ValueError(f"u shape {mv0.shape} must match v shape {mv_i.shape}")
            moved_list.append(mv_i)
            inv_perm = None
        else:
            for inp in inputs[1:]:
                raw = inp if is_dask_array(inp) else np.asarray(inp)
                if raw.shape != raw0.shape:
                    raise ValueError(
                        f"u shape {raw0.shape} must match v shape {raw.shape}"
                    )
                mv_i, _, _ = _move_to_end(raw, axes, is_dask=is_dask_array(raw))
                moved_list.append(mv_i)
        moved_raws = tuple(moved_list)

    work_dtype = (
        np.dtype(np.float32)
        if all(np.dtype(r.dtype) == np.float32 for r in moved_raws)
        else np.dtype(np.float64)
    )
    nfields = 1 if not leading_shape else int(np.prod(leading_shape))
    op_profile = _nabla_operator_cost_profile(
        op_name,
        npoints=npoints,
        itemsize=work_dtype.itemsize,
        n_outputs=n_outputs,
    )
    eff_chunk_size = resolve_slab_chunk_size(
        max(1, nfields),
        npoints,
        work_dtype.itemsize,
        n_active_fields=len(moved_raws) + n_outputs,
        chunk_size=chunk_size,
        operator=op_profile,
    )
    if nfields <= 1:
        eff_chunk_size = max(1, nfields)

    if template_da is not None and hdims is not None:
        if is_dataarray(raw_mask):
            _validate_regular_coord_alignment(
                template_da,
                raw_mask,
                hdims,
                ref_label="input",
                other_label="mask",
                grid=resolved,
            )
        orient = _resolve_regular_grid_orient(template_da, hdims, resolved)
    else:
        orient = _IDENTITY_ORIENT

    mask_arr = _prepare_mask(
        raw_mask,
        horiz_shape=eff_shape,
        leading_shape=leading_shape,
        npoints=npoints,
        axes=axes,
        leading_dims=leading_dims,
        hdims=hdims,
        orig_shape=da_orig_shape,
        perm=da_perm,
        orig_horiz_shape=da_orig_horiz_shape,
        spatial_perm=da_spatial_perm,
        keep_lazy=True,
    )
    mask_is_dask = is_dask_array(mask_arr)
    merged_mask = (
        None
        if mask_is_dask
        else _orient_flat_mask(
            _merge_space_view_mask(mask_arr, disk_mask),
            orient,
            eff_shape,
            npoints,
        )
    )

    if any(is_dask_array(r) for r in moved_raws) or mask_is_dask:
        import dask.array as dask_da

        n_tail = len(eff_shape)
        ref_dask = next((r for r in moved_raws if is_dask_array(r)), None)
        if ref_dask is not None:
            if n_tail > 0:
                ref_rechunk = {
                    i: -1
                    for i in range(ref_dask.ndim - n_tail, ref_dask.ndim)
                    if len(ref_dask.chunks[i]) > 1
                }
                if ref_rechunk:
                    ref_dask = ref_dask.rechunk(ref_rechunk)
            target_chunks = ref_dask.chunks
        else:
            horiz_chunks = tuple((int(s),) for s in eff_shape)
            if mask_is_dask and mask_arr.ndim == len(leading_shape) + n_tail:
                lead_chunks = mask_arr.chunks[: len(leading_shape)]
            else:
                lead_chunks = tuple((int(s),) for s in leading_shape)
            target_chunks = lead_chunks + horiz_chunks

        d_inputs: list[Any] = []
        for raw in moved_raws:
            if is_dask_array(raw):
                d_arr = (
                    raw if raw.chunks == target_chunks else raw.rechunk(target_chunks)
                )
            else:
                d_arr = dask_da.from_array(raw, chunks=target_chunks)
            d_inputs.append(d_arr)

        d_lead_ndim = d_inputs[0].ndim - n_tail
        d_mask: Any = None
        mask_is_static_dask = False
        if mask_is_dask:
            if mask_arr.ndim == 1:
                mask_is_static_dask = True
                d_mask = mask_arr[
                    (None,) * d_lead_ndim
                    + (slice(None),)
                    + (None,) * max(0, n_tail - 1)
                ]
            else:
                d_mask = (
                    mask_arr
                    if mask_arr.chunks == target_chunks
                    else mask_arr.rechunk(target_chunks)
                )
        else:
            per_field_mask = merged_mask is not None and merged_mask.ndim == 2
            if per_field_mask and merged_mask is not None:
                m_shaped = merged_mask.reshape(leading_shape + eff_shape)
                d_mask = dask_da.from_array(m_shaped, chunks=d_inputs[0].chunks)

        eff_threads = active_num_threads(num_threads)

        def _lazy_block(*blocks: np.ndarray) -> np.ndarray:
            if d_mask is not None:
                arr_blocks = tuple(np.asarray(b) for b in blocks[:-1])
                blk_lead = arr_blocks[0].shape[:d_lead_ndim]
                blk_n = 1 if not blk_lead else int(np.prod(blk_lead))
                coerced_m = coerce_bool_mask(blocks[-1], name="src_mask")
                blk_mask: np.ndarray | None = (
                    coerced_m.reshape((-1,))
                    if mask_is_static_dask
                    else coerced_m.reshape((blk_n, -1))
                )
                if mask_is_dask:
                    if disk_mask is not None:
                        blk_mask = _merge_space_view_mask(blk_mask, disk_mask)
                    blk_mask = _orient_flat_mask(blk_mask, orient, eff_shape, npoints)
            else:
                arr_blocks = tuple(np.asarray(b) for b in blocks)
                blk_lead = arr_blocks[0].shape[:d_lead_ndim]
                blk_mask = merged_mask
            res_tuple = _run_nabla_slabs(
                arr_blocks,
                lead_shape=blk_lead,
                eff_shape=eff_shape,
                npoints=npoints,
                work_dtype=work_dtype,
                n_outputs=n_outputs,
                native_fn=native_fn,
                grid_spec=grid_spec,
                merged_mask=blk_mask,
                disk_mask=disk_mask,
                poles_missing_values=poles_missing_values,
                radius=eff_radius,
                eff_chunk_size=eff_chunk_size,
                num_threads=eff_threads,
                orient=orient,
            )
            return res_tuple[0] if n_outputs == 1 else np.stack(res_tuple, axis=0)

        map_args = (*d_inputs, d_mask) if d_mask is not None else tuple(d_inputs)
        if n_outputs == 1:
            mapped = map_blocks_with_context(
                _lazy_block,
                *map_args,
                context_num_threads=eff_threads,
                chunks=d_inputs[0].chunks,
                dtype=work_dtype,
                meta=np.empty((), dtype=work_dtype),
            )
            out_raws: tuple[Any, ...] = (mapped,)
        else:
            stacked = map_blocks_with_context(
                _lazy_block,
                *map_args,
                context_num_threads=eff_threads,
                new_axis=0,
                chunks=((n_outputs,), *d_inputs[0].chunks),
                dtype=work_dtype,
                meta=np.empty((), dtype=work_dtype),
            )
            out_raws = tuple(stacked[idx] for idx in range(n_outputs))

        if inv_perm is not None:
            out_raws = tuple(dask_da.transpose(o, inv_perm) for o in out_raws)
    else:
        out_raws = _run_nabla_slabs(
            moved_raws,
            lead_shape=leading_shape,
            eff_shape=eff_shape,
            npoints=npoints,
            work_dtype=work_dtype,
            n_outputs=n_outputs,
            native_fn=native_fn,
            grid_spec=grid_spec,
            merged_mask=merged_mask,
            disk_mask=disk_mask,
            poles_missing_values=poles_missing_values,
            radius=eff_radius,
            eff_chunk_size=eff_chunk_size,
            num_threads=num_threads,
            orient=orient,
        )
        if inv_perm is not None:
            out_raws = tuple(np.transpose(o, inv_perm) for o in out_raws)

    if template_da is not None:
        assert target_dims is not None
        wrapped = tuple(
            _wrap_same_grid_da(
                o,
                template_da,
                target_dims,
                op_name=op_name,
                grid_label=grid_lbl,
                poles_missing_values=poles_missing_values,
                radius=eff_radius,
                keep_attrs=keep_attrs,
                out_name=out_names[idx],
            )
            for idx, o in enumerate(out_raws)
        )
        return wrapped[0] if n_outputs == 1 else wrapped

    return out_raws[0] if n_outputs == 1 else out_raws


@overload
def nabla_gradient(
    values: xr.DataArray,
    *,
    grid: Any = None,
    source_grid: Any = None,
    mask: Any = None,
    src_mask: Any = None,
    poles_missing_values: bool = False,
    radius: float | None = None,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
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
    radius: float | None = None,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]: ...


def nabla_gradient(
    values,
    *,
    grid=None,
    source_grid=None,
    mask=None,
    src_mask=None,
    poles_missing_values: bool = False,
    radius: float | None = None,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
):
    """Compute the spherical finite-volume horizontal gradient ``(df_dx, df_dy)``.

    Returns eastward ``(1 / (R cos phi)) * df/dlambda`` and northward
    ``(1 / R) * df/dphi`` derivatives in native ``float32`` or ``float64`` precision.

    Supports regular & reduced Gaussian (``F*``, ``O*``, ``N*``), ``RegularLatLonGrid``
    (``LL*``), ``HealpixGrid`` (``H*`` / ``HN*``), ``CurvilinearGrid`` (``ORCA``),
    ``ProjectedGrid`` (Lambert, Mercator, Polar Stereographic, Rotated Lat-Lon),
    and ``UnstructuredGrid`` (triangle/quad/mixed meshes and connectivity-free point clouds).
    """
    base_name = (
        values.name if is_dataarray(values) and isinstance(values.name, str) else None
    )
    out_names = (f"{base_name}_dx", f"{base_name}_dy") if base_name else (None, None)
    return _run_nabla_operator(
        (values,),
        op_name="nabla_gradient",
        native_name="nabla_gradient_batch",
        n_outputs=2,
        out_names=out_names,
        grid=grid,
        source_grid=source_grid,
        mask=mask,
        src_mask=src_mask,
        poles_missing_values=poles_missing_values,
        radius=radius,
        axis=axis,
        keep_attrs=keep_attrs,
        chunk_size=chunk_size,
        num_threads=num_threads,
    )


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
    radius: float | None = None,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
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
    radius: float | None = None,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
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
    radius: float | None = None,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
):
    """Compute conservative spherical finite-volume divergence ``div(u, v)``.

    Vector inputs ``(u, v)`` must be geographic eastward and northward components.
    For grid-relative winds on a :class:`~fullpos.grids.ProjectedGrid`, rotate to
    geographic components first with ``rotate_winds_to_grid(..., inverse=True)``.
    """
    return _run_nabla_operator(
        (u, v),
        op_name="nabla_divergence",
        native_name="nabla_divergence_batch",
        n_outputs=1,
        out_names=("divergence",),
        grid=grid,
        source_grid=source_grid,
        mask=mask,
        src_mask=src_mask,
        poles_missing_values=poles_missing_values,
        radius=radius,
        axis=axis,
        keep_attrs=keep_attrs,
        chunk_size=chunk_size,
        num_threads=num_threads,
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
    radius: float | None = None,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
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
    radius: float | None = None,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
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
    radius: float | None = None,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
):
    """Compute conservative spherical finite-volume vertical curl / vorticity ``curl(u, v)``.

    Vector inputs ``(u, v)`` must be geographic eastward and northward components.
    For grid-relative winds on a :class:`~fullpos.grids.ProjectedGrid`, rotate to
    geographic components first with ``rotate_winds_to_grid(..., inverse=True)``.
    """
    return _run_nabla_operator(
        (u, v),
        op_name="nabla_curl",
        native_name="nabla_curl_batch",
        n_outputs=1,
        out_names=("vorticity",),
        grid=grid,
        source_grid=source_grid,
        mask=mask,
        src_mask=src_mask,
        poles_missing_values=poles_missing_values,
        radius=radius,
        axis=axis,
        keep_attrs=keep_attrs,
        chunk_size=chunk_size,
        num_threads=num_threads,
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
    radius: float | None = None,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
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
    radius: float | None = None,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> np.ndarray[Any, Any]: ...


def nabla_laplacian(
    values,
    *,
    grid=None,
    source_grid=None,
    mask=None,
    src_mask=None,
    poles_missing_values: bool = False,
    radius: float | None = None,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
):
    """Compute conservative spherical finite-volume scalar Laplacian ``nabla^2 f``."""
    out_name = (
        str(values.name) if is_dataarray(values) and values.name is not None else None
    )
    return _run_nabla_operator(
        (values,),
        op_name="nabla_laplacian",
        native_name="nabla_laplacian_batch",
        n_outputs=1,
        out_names=(out_name,),
        grid=grid,
        source_grid=source_grid,
        mask=mask,
        src_mask=src_mask,
        poles_missing_values=poles_missing_values,
        radius=radius,
        axis=axis,
        keep_attrs=keep_attrs,
        chunk_size=chunk_size,
        num_threads=num_threads,
    )


__all__ = [
    "EARTH_RADIUS",
    "nabla_curl",
    "nabla_divergence",
    "nabla_gradient",
    "nabla_laplacian",
]
