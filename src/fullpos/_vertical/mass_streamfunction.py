"""Native multi-grid overturning mass streamfunction (``mass_streamfunction``) and
zero-3D cross-chunk ``StreamingMassStreamfunctionAccumulator``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from .._resource_budget import scoped_threads
from .._xarray_compat import (
    import_xarray,
    is_dask_array,
    is_dataarray,
    is_dataset,
    is_xarray,
)
from ..grids import (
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
    _regular_longitudes_ro,
    parse_grid,
    unstructured_grid,
)
from ..interpolation.conservative import grid_cell_areas
from ..metadata import append_history, infer_source_grid
from ._common import (
    align_surface_da_canonical,
    extract_non_vertical_horiz_dims,
    normalize_surface_pressure_to_pa,
    pressure_array_in_pa,
    pressure_coord_in_pa as _pressure_coord_in_pa,
)
from ._hybrid import (
    _dataset_has_hybrid_coeffs,
    _find_hybrid_dim,
    _find_surface_pressure_in_dataset,
    _parse_hybrid_coeffs,
    _resolve_hybrid_coeffs_from_context,
)
from ._level_order import hybrid_levels_reversed
from ._stream_dispatch import is_streaming_dataarray
from .column_integral import (
    _clean_surface_attrs,
    _detect_vertical_dim,
    _iter_adaptive_vertical_ranges,
    _leading_chunk_selections,
    _native_col_fn,
    _prod,
    _resolve_eager_streaming_plan,
    _resolve_vertical_streaming_plan,
    _select_hybrid_subset,
    _slice_aligned,
)
from .constants import (
    ThermodynamicConstantsLike,
    coerce_constants,
    format_history_with_constants,
)

if TYPE_CHECKING:
    import xarray as xr


def _prepare_msf_stream_pressure_1d(
    p_vals: np.ndarray,
    *,
    is_half: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Return ``(ascending_stream_pressures, out_coord, default_stream_targets, is_descending)``."""
    is_desc = bool(p_vals.size >= 2 and p_vals[-1] < p_vals[0])
    p_stream = p_vals[::-1] if is_desc else p_vals
    if is_half:
        p_out_coord = 0.5 * (p_vals[:-1] + p_vals[1:])
        return p_stream, p_out_coord, p_out_coord, is_desc
    return p_stream, p_vals, p_vals, is_desc


def _normalize_msf_axis(axis: str) -> str:
    norm = str(axis).strip().lower()
    if norm in {"meridional", "lat", "latitude", "hadley"}:
        return "meridional"
    if norm in {"zonal", "lon", "longitude", "walker"}:
        return "zonal"
    raise ValueError(f"axis must be 'meridional' or 'zonal', got {axis!r}")


def _normalize_below_surface(policy: str) -> str:
    norm = str(policy).strip().lower()
    if norm not in {"mask", "clamp", "zero"}:
        raise ValueError(
            f"below_surface must be 'mask', 'clamp', or 'zero', got {policy!r}"
        )
    return norm


def _gaussian_lat_bounds_deg(nlat: int) -> np.ndarray:
    """Compute north-to-south Gaussian cell latitude bounds [deg] from Gauss-Legendre weights."""
    _nodes, weights = np.polynomial.legendre.leggauss(int(nlat))
    # North-to-south order: sin(lat) descends from +1 to -1
    sin_edges = np.empty(nlat + 1, dtype=np.float64)
    sin_edges[0] = 1.0
    sin_edges[1:] = 1.0 - np.cumsum(weights[::-1])
    sin_edges[-1] = -1.0
    sin_edges = np.clip(sin_edges, -1.0, 1.0)
    return np.rad2deg(np.arcsin(sin_edges))


def _normalize_areas_sr(areas: np.ndarray, radius: float) -> np.ndarray:
    arr = np.ascontiguousarray(np.asarray(areas, dtype=np.float64)).reshape(-1)
    finite = arr[np.isfinite(arr) & (arr > 0.0)]
    if finite.size > 0 and float(np.sum(finite)) > 50.0:
        # Area appears to be in m^2; convert to steradians
        arr = arr / (float(radius) * float(radius))
    return arr


def _projected_authalic_radius_sq(grid: ProjectedGrid) -> float:
    """Return squared authalic sphere radius [m^2] matching a ProjectedGrid figure."""
    eff_a = (
        float(grid.semi_major_axis)
        if grid.semi_major_axis is not None
        else float(grid.earth_radius)
    )
    eff_b = float(grid.semi_minor_axis) if grid.semi_minor_axis is not None else eff_a
    if eff_b >= eff_a * (1.0 - 1.0e-15):
        return eff_a * eff_a
    e2 = 1.0 - (eff_b * eff_b) / (eff_a * eff_a)
    e = math.sqrt(max(e2, 0.0))
    if e < 1.0e-8:
        return eff_a * eff_a
    qp = 1.0 + ((1.0 - e2) / e) * math.atanh(e)
    return 0.5 * eff_a * eff_a * qp


def _align_cell_area_for_grid(
    cell_area: Any,
    parsed: Any,
    expected_shape: tuple[int, ...],
) -> np.ndarray:
    if is_dataarray(cell_area):
        aligned = align_surface_da_canonical(cell_area, expected_shape, grid=parsed)
        if aligned is cell_area and cell_area.ndim == 2 and len(expected_shape) == 1:
            for d0, d1 in (
                ("latitude", "longitude"),
                ("lat", "lon"),
                ("y", "x"),
                ("rlat", "rlon"),
                ("j", "i"),
                ("target_y", "target_x"),
            ):
                if d0 in cell_area.dims and d1 in cell_area.dims:
                    if tuple(str(d) for d in cell_area.dims) != (d0, d1):
                        aligned = cell_area.transpose(d0, d1)
                    break
        return np.asarray(aligned.values)
    return np.asarray(cell_area)


def _resolve_msf_grid_spec(
    grid: Any,
    *,
    axis: str,
    lat: Any = None,
    lon: Any = None,
    cell_area: Any = None,
    n_bins: int | None = None,
    bin_edges: Any = None,
    radius: float = EARTH_RADIUS_ECMWF,
    reference_da: xr.DataArray | None = None,
) -> tuple[dict[str, Any], tuple[int, ...], int | None, Any]:
    """Build native Rust ``grid_spec`` dict and resolve expected horizontal shape."""
    grid_spec, horiz_shape, eff_n_bins, eff_bin_edges, _ = (
        _resolve_msf_grid_spec_with_grid(
            grid,
            axis=axis,
            lat=lat,
            lon=lon,
            cell_area=cell_area,
            n_bins=n_bins,
            bin_edges=bin_edges,
            radius=radius,
            reference_da=reference_da,
        )
    )
    return grid_spec, horiz_shape, eff_n_bins, eff_bin_edges


def _resolve_msf_grid_spec_with_grid(
    grid: Any,
    *,
    axis: str,
    lat: Any = None,
    lon: Any = None,
    cell_area: Any = None,
    n_bins: int | None = None,
    bin_edges: Any = None,
    radius: float = EARTH_RADIUS_ECMWF,
    reference_da: xr.DataArray | None = None,
) -> tuple[dict[str, Any], tuple[int, ...], int | None, Any, Any]:
    """Build native Rust ``grid_spec`` dict, expected horizontal shape, and parsed grid."""
    if grid is None and lat is not None and lon is not None:
        grid = unstructured_grid(
            np.asarray(lat, dtype=np.float64).reshape(-1),
            np.asarray(lon, dtype=np.float64).reshape(-1),
            cell_areas=None
            if cell_area is None
            else np.asarray(cell_area, dtype=np.float64).reshape(-1),
        )
    elif grid is None and reference_da is not None:
        try:
            grid = parse_grid(infer_source_grid(reference_da))
        except Exception:
            lat_name = (
                "latitude"
                if "latitude" in reference_da.coords
                else ("lat" if "lat" in reference_da.coords else None)
            )
            lon_name = (
                "longitude"
                if "longitude" in reference_da.coords
                else ("lon" if "lon" in reference_da.coords else None)
            )
            if lat_name is not None and lon_name is not None:
                lc = reference_da.coords[lat_name]
                oc = reference_da.coords[lon_name]
                if lc.ndim == 1 and oc.ndim == 1 and lc.dims != oc.dims:
                    from ..grids import regular_latlon_grid

                    grid = regular_latlon_grid(
                        latitudes=lc.values, longitudes=oc.values
                    )
                elif lc.ndim == 1 and oc.ndim == 1 and lc.dims == oc.dims:
                    grid = unstructured_grid(lc.values, oc.values, cell_areas=cell_area)
                elif lc.ndim == 2 and oc.ndim == 2:
                    from ..grids import curvilinear_grid

                    grid = curvilinear_grid(lc.values, oc.values, cell_areas=cell_area)

    if grid is None:
        raise ValueError(
            "grid (or explicit lat/lon coordinates) is required for mass_streamfunction"
        )

    parsed = parse_grid(grid)
    eff_n_bins = n_bins
    eff_bin_edges = bin_edges

    if isinstance(parsed, RegularLatLonGrid):
        lats_deg, lons_deg = _regular_latlon_axes_ro(parsed)
        return (
            {
                "kind": "regular_2d",
                "lats_deg": np.ascontiguousarray(lats_deg, dtype=np.float64),
                "lons_deg": np.ascontiguousarray(lons_deg, dtype=np.float64),
            },
            (parsed.nlat, parsed.nlon),
            eff_n_bins,
            eff_bin_edges,
            parsed,
        )

    if isinstance(parsed, GaussianGrid):
        lats_deg = _gaussian_latitudes_ecmwf_ro(parsed.nlat)
        lat_bounds = _gaussian_lat_bounds_deg(parsed.nlat)
        if not parsed.is_reduced:
            lons_deg = _regular_longitudes_ro(parsed.work_nlon)
            return (
                {
                    "kind": "regular_2d",
                    "lats_deg": np.ascontiguousarray(lats_deg, dtype=np.float64),
                    "lons_deg": np.ascontiguousarray(lons_deg, dtype=np.float64),
                    "lat_bounds_deg": lat_bounds,
                },
                (parsed.nlat, parsed.work_nlon),
                eff_n_bins,
                eff_bin_edges,
                parsed,
            )
        assert parsed.pl is not None
        if axis == "zonal" and eff_n_bins is None and eff_bin_edges is None:
            eff_n_bins = int(parsed.work_nlon)
        return (
            {
                "kind": "reduced_gaussian",
                "lats_deg": np.ascontiguousarray(lats_deg, dtype=np.float64),
                "pl": np.ascontiguousarray(parsed.pl, dtype=np.int64),
                "lat_bounds_deg": lat_bounds,
            },
            (parsed.size,),
            eff_n_bins,
            eff_bin_edges,
            parsed,
        )

    if isinstance(parsed, HealpixGrid):
        lats_deg = parsed.lat_values()
        lons_deg = parsed.lon_values()
        areas_sr = (
            _normalize_areas_sr(
                _align_cell_area_for_grid(cell_area, parsed, (parsed.npoints,)), radius
            )
            if cell_area is not None
            else np.asarray(grid_cell_areas(parsed), dtype=np.float64).reshape(-1)
        )
        if axis == "meridional" and eff_n_bins is None and eff_bin_edges is None:
            ring_lats = parsed.ring_latitudes_deg()
            edges = np.empty(ring_lats.size + 1, dtype=np.float64)
            edges[0] = 90.0
            edges[1:-1] = 0.5 * (ring_lats[:-1] + ring_lats[1:])
            edges[-1] = -90.0
            eff_bin_edges = edges
        elif axis == "zonal" and eff_n_bins is None and eff_bin_edges is None:
            eff_n_bins = 4 * int(parsed.nside)
        return (
            {
                "kind": "area_binned",
                "lats_deg": np.ascontiguousarray(lats_deg, dtype=np.float64),
                "lons_deg": np.ascontiguousarray(lons_deg, dtype=np.float64),
                "cell_areas_sr": areas_sr,
                "is_global": True,
            },
            (parsed.npoints,),
            eff_n_bins,
            eff_bin_edges,
            parsed,
        )

    if isinstance(parsed, CubedSphereGrid):
        lats_deg = parsed.lat_values().reshape(-1)
        lons_deg = parsed.lon_values().reshape(-1)
        areas_sr = (
            _normalize_areas_sr(
                _align_cell_area_for_grid(cell_area, parsed, (6, parsed.n, parsed.n)),
                radius,
            )
            if cell_area is not None
            else parsed.cell_areas_sr().reshape(-1)
        )
        if eff_n_bins is None and eff_bin_edges is None:
            eff_n_bins = (
                (2 * int(parsed.n)) if axis == "meridional" else (4 * int(parsed.n))
            )
        return (
            {
                "kind": "area_binned",
                "lats_deg": np.ascontiguousarray(lats_deg, dtype=np.float64),
                "lons_deg": np.ascontiguousarray(lons_deg, dtype=np.float64),
                "cell_areas_sr": np.ascontiguousarray(areas_sr, dtype=np.float64),
                "is_global": True,
            },
            (6, parsed.n, parsed.n),
            eff_n_bins,
            eff_bin_edges,
            parsed,
        )

    if isinstance(parsed, CurvilinearGrid):
        lats_deg = parsed.lats_2d.reshape(-1)
        lons_deg = parsed.lons_2d.reshape(-1)
        if cell_area is not None:
            areas_sr = _normalize_areas_sr(
                _align_cell_area_for_grid(cell_area, parsed, (parsed.ny, parsed.nx)),
                radius,
            )
        elif parsed.cell_areas is not None:
            areas_sr = _normalize_areas_sr(parsed.cell_areas, radius)
        else:
            lats_r, lons_r = parsed.latlon_rad()
            areas_sr = np.asarray(
                _native_col_fn("mesh_cell_areas_sr")(
                    {
                        "kind": "curvilinear",
                        "lats_rad": np.ascontiguousarray(
                            lats_r.reshape(-1), dtype=np.float64
                        ),
                        "lons_rad": np.ascontiguousarray(
                            lons_r.reshape(-1), dtype=np.float64
                        ),
                        "ny": int(parsed.ny),
                        "nx": int(parsed.nx),
                        "periodic_x": bool(parsed.periodic_x),
                        "tripolar_north": bool(parsed.tripolar_north),
                    }
                ),
                dtype=np.float64,
            )
        total_area = float(np.sum(areas_sr[np.isfinite(areas_sr)]))
        is_global = bool(parsed.periodic_x and abs(total_area - 4.0 * math.pi) < 0.3)
        if eff_n_bins is None and eff_bin_edges is None:
            eff_n_bins = int(parsed.ny) if axis == "meridional" else int(parsed.nx)
        return (
            {
                "kind": "area_binned",
                "lats_deg": np.ascontiguousarray(lats_deg, dtype=np.float64),
                "lons_deg": np.ascontiguousarray(lons_deg, dtype=np.float64),
                "cell_areas_sr": np.ascontiguousarray(areas_sr, dtype=np.float64),
                "is_global": is_global,
            },
            (parsed.ny, parsed.nx),
            eff_n_bins,
            eff_bin_edges,
            parsed,
        )

    if isinstance(parsed, ProjectedGrid):
        lats_2d, lons_2d, _, _, _ = parsed.latlon_and_rotation()
        if cell_area is not None:
            areas_sr = _normalize_areas_sr(
                _align_cell_area_for_grid(cell_area, parsed, (parsed.ny, parsed.nx)),
                radius,
            )
        elif parsed.projection == "rotated_latlon":
            dlat_r = math.radians(abs(float(parsed.dlat)))
            dlon_r = math.radians(abs(float(parsed.dlon)))
            h, k = parsed.scale_factors()
            hk = h * k
            ok = np.isfinite(hk) & (hk > 0.0)
            areas_2d = np.zeros(parsed.shape, dtype=np.float64)
            areas_2d[ok] = (dlat_r * dlon_r) / hk[ok]
            areas_sr = areas_2d.reshape(-1)
        elif parsed.projection == "space_view":
            valid = parsed.earth_disk_mask()
            h, k = parsed.scale_factors()
            hk = h * k
            ok = valid & np.isfinite(hk) & (hk > 0.0)
            r_eff2 = _projected_authalic_radius_sq(parsed)
            pix_m2 = (float(parsed.altitude) ** 2) * abs(
                float(parsed.dx) * float(parsed.dy)
            )
            areas_2d = np.zeros(parsed.shape, dtype=np.float64)
            areas_2d[ok] = pix_m2 / (hk[ok] * r_eff2)
            areas_sr = areas_2d.reshape(-1)
        else:
            h, k = parsed.scale_factors()
            hk = h * k
            ok = (
                np.isfinite(lats_2d)
                & np.isfinite(lons_2d)
                & np.isfinite(hk)
                & (hk > 0.0)
            )
            r_eff2 = _projected_authalic_radius_sq(parsed)
            cell_m2 = abs(float(parsed.dx) * float(parsed.dy))
            areas_2d = np.zeros(parsed.shape, dtype=np.float64)
            areas_2d[ok] = cell_m2 / (hk[ok] * r_eff2)
            areas_sr = areas_2d.reshape(-1)
        if eff_n_bins is None and eff_bin_edges is None:
            eff_n_bins = int(parsed.ny) if axis == "meridional" else int(parsed.nx)
        return (
            {
                "kind": "area_binned",
                "lats_deg": np.ascontiguousarray(lats_2d.reshape(-1), dtype=np.float64),
                "lons_deg": np.ascontiguousarray(lons_2d.reshape(-1), dtype=np.float64),
                "cell_areas_sr": np.ascontiguousarray(areas_sr, dtype=np.float64),
                "is_global": False,
            },
            (parsed.ny, parsed.nx),
            eff_n_bins,
            eff_bin_edges,
            parsed,
        )

    if isinstance(parsed, UnstructuredGrid):
        lats_deg = parsed.lats
        lons_deg = parsed.lons
        if cell_area is not None:
            areas_sr = _normalize_areas_sr(
                _align_cell_area_for_grid(cell_area, parsed, (parsed.npoints,)), radius
            )
        elif parsed.cell_areas is not None:
            areas_sr = _normalize_areas_sr(parsed.cell_areas, radius)
        else:
            lats_r, lons_r = parsed.latlon_rad()
            u_spec: dict[str, Any] = {
                "kind": "unstructured",
                "lats_rad": lats_r,
                "lons_rad": lons_r,
            }
            if parsed.triangles is not None:
                u_spec["triangles"] = parsed.triangles
            if parsed.quads is not None:
                u_spec["quads"] = parsed.quads
            if parsed.cell_offsets is not None and parsed.cell_vertices is not None:
                u_spec["cell_offsets"] = parsed.cell_offsets
                u_spec["cell_vertices"] = parsed.cell_vertices
            areas_sr = np.asarray(
                _native_col_fn("mesh_cell_areas_sr")(u_spec),
                dtype=np.float64,
            )
        total_area = float(np.sum(areas_sr[np.isfinite(areas_sr)]))
        is_global = bool(abs(total_area - 4.0 * math.pi) < 0.3)
        if eff_n_bins is None and eff_bin_edges is None:
            if axis == "meridional":
                eff_n_bins = min(
                    180, max(18, int(round(math.sqrt(parsed.npoints / 2.0))))
                )
            else:
                eff_n_bins = min(
                    360, max(36, int(round(2.0 * math.sqrt(parsed.npoints / 2.0))))
                )
        return (
            {
                "kind": "area_binned",
                "lats_deg": np.ascontiguousarray(lats_deg, dtype=np.float64),
                "lons_deg": np.ascontiguousarray(lons_deg, dtype=np.float64),
                "cell_areas_sr": np.ascontiguousarray(areas_sr, dtype=np.float64),
                "is_global": is_global,
            },
            (parsed.npoints,),
            eff_n_bins,
            eff_bin_edges,
            parsed,
        )

    raise ValueError(
        f"unsupported grid type for mass_streamfunction: {type(parsed).__name__}"
    )


def _reshape_wind_to_3d(
    arr: np.ndarray,
    expected_horiz_shape: tuple[int, ...],
    vertical_axis: int,
) -> tuple[np.ndarray, tuple[int, ...], bool]:
    """Normalize wind array to ``(n_outer, nlev, npoints)`` without copying C-contiguous arrays."""
    ndim = arr.ndim
    npoints = _prod(expected_horiz_shape)
    hndim = len(expected_horiz_shape)
    norm_v = vertical_axis + ndim if vertical_axis < 0 else vertical_axis
    # Allow both structured horiz trailing dims (e.g. (..., nlev, nlat, nlon))
    # AND flattened 1D npoints trailing dim (e.g. (..., nlev, npts))
    if arr.shape[-hndim:] == expected_horiz_shape and ndim >= hndim + 1:
        lead_and_v = arr.shape[: ndim - hndim]
        if norm_v < 0 or norm_v >= len(lead_and_v):
            # Resolve default vertical_axis=-1 relative to non-horiz dims if negative
            if vertical_axis < 0:
                norm_v = len(lead_and_v) - 1
            else:
                raise ValueError(
                    f"vertical axis {vertical_axis} out of bounds for shape {arr.shape}"
                )
        if norm_v != len(lead_and_v) - 1:
            perm = (
                [i for i in range(len(lead_and_v)) if i != norm_v]
                + [norm_v]
                + list(range(len(lead_and_v), ndim))
            )
            arr = np.transpose(arr, perm)
            lead_shape = tuple(arr.shape[: len(lead_and_v) - 1])
        else:
            lead_shape = lead_and_v[:-1]
        nlev = arr.shape[len(lead_shape)]
    elif arr.shape[-1] == npoints and ndim >= 2:
        lead_and_v = arr.shape[:-1]
        norm_v = vertical_axis + len(lead_and_v) if vertical_axis < 0 else vertical_axis
        if norm_v < 0 or norm_v >= len(lead_and_v):
            raise ValueError(
                f"vertical axis {vertical_axis} out of bounds for shape {arr.shape}"
            )
        if norm_v != len(lead_and_v) - 1:
            perm = [i for i in range(len(lead_and_v)) if i != norm_v] + [
                norm_v,
                ndim - 1,
            ]
            arr = np.transpose(arr, perm)
            lead_shape = tuple(arr.shape[:-2])
        else:
            lead_shape = lead_and_v[:-1]
        nlev = arr.shape[-2]
    else:
        raise ValueError(
            f"wind shape {arr.shape} does not match grid horizontal shape {expected_horiz_shape} (npoints={npoints})"
        )

    work_dtype = (
        np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)
    )
    contig = (
        arr
        if (arr.dtype == work_dtype and arr.flags.c_contiguous)
        else np.ascontiguousarray(arr, dtype=work_dtype)
    )
    if not lead_shape:
        return contig.reshape((nlev, npoints)), (), False
    n_outer = _prod(lead_shape)
    return contig.reshape((n_outer, nlev, npoints)), lead_shape, True


def _align_msf_surface_da(
    val: Any,
    lead_shape: tuple[int, ...],
    expected_horiz_shape: tuple[int, ...],
    *,
    grid: Any = None,
) -> Any:
    if not is_dataarray(val):
        return val
    if val.ndim == len(expected_horiz_shape):
        return align_surface_da_canonical(val, expected_horiz_shape, grid=grid)
    if lead_shape and val.ndim == len(lead_shape) + len(expected_horiz_shape):
        return align_surface_da_canonical(
            val, lead_shape + expected_horiz_shape, grid=grid
        )
    return val


def _flatten_surface_for_msf(
    val,
    lead_shape: tuple[int, ...],
    expected_horiz_shape: tuple[int, ...],
    name: str,
) -> np.ndarray | None:
    if val is None:
        return None
    if name == "surface_pressure":
        val = normalize_surface_pressure_to_pa(val)
    if is_dataarray(val):
        val = _align_msf_surface_da(val, lead_shape, expected_horiz_shape)
        raw = val.values
    else:
        raw = np.asarray(val)
    npoints = _prod(expected_horiz_shape)
    n_outer = _prod(lead_shape) if lead_shape else 1
    if np.ndim(raw) == 0:
        return np.full((n_outer * npoints,), float(raw), dtype=np.float64)
    arr = np.ascontiguousarray(raw, dtype=np.float64)
    if arr.shape == expected_horiz_shape or arr.shape == (npoints,):
        flat = arr.reshape((npoints,))
        return (
            flat
            if n_outer == 1
            else np.broadcast_to(flat, (n_outer, npoints)).reshape(-1).copy()
        )
    if lead_shape and (
        arr.shape == lead_shape + expected_horiz_shape
        or arr.shape == lead_shape + (npoints,)
    ):
        return arr.reshape((n_outer * npoints,))
    raise ValueError(
        f"{name} shape {arr.shape} does not match horizontal shape {expected_horiz_shape} or {lead_shape + expected_horiz_shape}"
    )


def _run_msf_da_branch(
    da_ord: xr.DataArray,
    *,
    vdim: str,
    lead_shape: tuple[int, ...],
    lead_dims: list[str],
    nlev: int,
    npoints: int,
    w_dtype: np.dtype[Any],
    should_stream: bool,
    v_chunk_explicit: int | None,
    storage_chunk_levels: int | None,
    grid_spec: dict[str, Any],
    horiz_shape: tuple[int, ...],
    eff_n_bins: int | None,
    eff_bin_edges: Any,
    eff_axis: str,
    eff_bs: str,
    skipna: bool,
    radius: float,
    lat: Any,
    lon: Any,
    cell_area: Any,
    lat_min: float,
    lat_max: float,
    ps_flat: np.ndarray | None,
    bw_flat: np.ndarray | None,
    stream_coord_kw: dict[str, Any],
    stream_targets: np.ndarray,
    native_coord_kw: dict[str, Any],
    native_targets: np.ndarray | None,
    tc: Any,
    reverse_v: bool = False,
    reverse_native_v: bool = False,
    stream_dir: str = "top_down",
) -> tuple[np.ndarray, np.ndarray]:
    if should_stream:
        da_stream = da_ord.isel({vdim: slice(None, None, -1)}) if reverse_v else da_ord
        acc = StreamingMassStreamfunctionAccumulator(
            da_stream.shape,
            _resolved_grid_spec=(grid_spec, horiz_shape, eff_n_bins, eff_bin_edges),
            target_pressures=stream_targets,
            axis=eff_axis,
            vertical_axis=len(lead_dims),
            **stream_coord_kw,
            _pre_flattened_ps=ps_flat,
            lat=lat,
            lon=lon,
            cell_area=cell_area,
            lat_min=lat_min,
            lat_max=lat_max,
            n_bins=eff_n_bins,
            bin_edges=eff_bin_edges,
            radius=float(radius),
            direction=stream_dir,
            below_surface=eff_bs,
            skipna=bool(skipna),
            dtype=w_dtype,
            constants=tc,
        )
        for k_start, k_stop in _iter_adaptive_vertical_ranges(
            acc,
            nlev=nlev,
            direction=stream_dir,
            explicit_chunk_levels=v_chunk_explicit,
            storage_chunk_levels=storage_chunk_levels,
        ):
            acc.update(
                da_stream.isel({vdim: slice(k_start, k_stop)}),
                k_start=k_start,
                k_stop=k_stop,
            )
        return acc.finalize(_pre_flattened_bw=bw_flat)

    da_native = (
        da_ord.isel({vdim: slice(None, None, -1)}) if reverse_native_v else da_ord
    )
    raw_vals = np.asarray(da_native.values)
    w_contig = (
        raw_vals
        if (raw_vals.dtype == w_dtype and raw_vals.flags.c_contiguous)
        else np.ascontiguousarray(raw_vals, dtype=w_dtype)
    )
    w_in = (
        w_contig.reshape((_prod(lead_shape), nlev, npoints))
        if lead_shape
        else w_contig.reshape((nlev, npoints))
    )
    return _native_col_fn("mass_streamfunction_native")(
        w_in,
        grid_spec=grid_spec,
        **native_coord_kw,
        ps=ps_flat,
        target_pressures=native_targets,
        axis=eff_axis,
        lat_min=float(lat_min),
        lat_max=float(lat_max),
        n_bins=eff_n_bins,
        bin_edges=eff_bin_edges,
        radius=float(radius),
        below_surface=eff_bs,
        skipna=bool(skipna),
        barotropic_wind=bw_flat,
        constants=tc,
    )


def mass_streamfunction(
    wind,
    *,
    grid=None,
    axis: str = "meridional",
    pressure=None,
    half_pressures=None,
    hybrid_coefficients=None,
    surface_pressure=None,
    target_pressures=None,
    lat=None,
    lon=None,
    cell_area=None,
    lat_min: float = -5.0,
    lat_max: float = 5.0,
    n_bins: int | None = None,
    bin_edges=None,
    radius: float = EARTH_RADIUS_ECMWF,
    below_surface: str = "mask",
    skipna: bool = False,
    barotropic_wind=None,
    vertical_axis: int = -1,
    vertical_dim: str | None = None,
    chunks: dict[str, int] | int | None = None,
    auto_stream: bool | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
    num_threads: int | None = None,
):
    """Compute native multi-grid overturning mass streamfunction ``psi`` [``kg s-1``].

    Supports Hadley Cell (``axis="meridional"``, ``psi(phi, p)``) and Walker Cell
    (``axis="zonal"``, ``psi_W(lambda, p)`` over ``[lat_min, lat_max]``) natively
    across all 7 FullPos grid families without 3D horizontal regridding.
    """
    with scoped_threads(num_threads):
        return _mass_streamfunction_impl(
            wind,
            grid=grid,
            axis=axis,
            pressure=pressure,
            half_pressures=half_pressures,
            hybrid_coefficients=hybrid_coefficients,
            surface_pressure=surface_pressure,
            target_pressures=target_pressures,
            lat=lat,
            lon=lon,
            cell_area=cell_area,
            lat_min=lat_min,
            lat_max=lat_max,
            n_bins=n_bins,
            bin_edges=bin_edges,
            radius=radius,
            below_surface=below_surface,
            skipna=skipna,
            barotropic_wind=barotropic_wind,
            vertical_axis=vertical_axis,
            vertical_dim=vertical_dim,
            chunks=chunks,
            auto_stream=auto_stream,
            keep_attrs=keep_attrs,
            constants=constants,
        )


def _mass_streamfunction_impl(
    wind,
    *,
    grid=None,
    axis: str = "meridional",
    pressure=None,
    half_pressures=None,
    hybrid_coefficients=None,
    surface_pressure=None,
    target_pressures=None,
    lat=None,
    lon=None,
    cell_area=None,
    lat_min: float = -5.0,
    lat_max: float = 5.0,
    n_bins: int | None = None,
    bin_edges=None,
    radius: float = EARTH_RADIUS_ECMWF,
    below_surface: str = "mask",
    skipna: bool = False,
    barotropic_wind=None,
    vertical_axis: int = -1,
    vertical_dim: str | None = None,
    chunks: dict[str, int] | int | None = None,
    auto_stream: bool | None = None,
    keep_attrs: bool = True,
    constants: ThermodynamicConstantsLike = None,
):
    eff_axis = _normalize_msf_axis(axis)
    eff_bs = _normalize_below_surface(below_surface)
    tc = coerce_constants(constants)
    if is_xarray(wind):
        xr_mod = import_xarray()
        if is_dataset(wind):
            cands = (
                ("v", "V", "va", "northward_wind")
                if eff_axis == "meridional"
                else ("u", "U", "ua", "eastward_wind")
            )
            var = next((c for c in cands if c in wind.data_vars), None)
            if var is None:
                raise KeyError(
                    f"Dataset must contain {cands[0]!r} for axis={eff_axis!r}"
                )
            da = wind[var]
            ds_ctx = wind
        else:
            assert is_dataarray(wind)
            da = wind
            ds_ctx = None

        vdim = _detect_vertical_dim(da, vertical_dim)
        grid_spec, horiz_shape, eff_n_bins, eff_bin_edges, parsed_grid = (
            _resolve_msf_grid_spec_with_grid(
                grid,
                axis=eff_axis,
                lat=lat,
                lon=lon,
                cell_area=cell_area,
                n_bins=n_bins,
                bin_edges=bin_edges,
                radius=radius,
                reference_da=da,
            )
        )
        npoints = _prod(horiz_shape)
        try:
            hdims, lead_dims = extract_non_vertical_horiz_dims(
                da,
                vdim=vdim,
                expected_shape=horiz_shape,
                grid=parsed_grid,
                allow_flat_npoints=True,
            )
        except ValueError as exc:
            raise ValueError(
                f"DataArray shape {da.shape} dims {da.dims} do not match grid {horiz_shape} (npoints={npoints})"
            ) from exc
        ordered_dims = (*lead_dims, vdim, *hdims)
        da_ord = (
            da
            if tuple(str(d) for d in da.dims) == ordered_dims
            else da.transpose(*ordered_dims)
        )
        lead_shape = tuple(da_ord.sizes[d] for d in lead_dims)
        nlev = da_ord.sizes[vdim]
        w_dtype = (
            np.dtype(np.float32) if da_ord.dtype == np.float32 else np.dtype(np.float64)
        )

        if isinstance(chunks, Mapping):
            bad_h = sorted(set(str(k) for k in chunks) & set(hdims))
            if bad_h:
                raise ValueError(
                    f"mass_streamfunction cannot chunk along horizontal dimension(s): {bad_h}"
                )

        should_stream, v_chunk_explicit, lead_chunks, storage_chunk_levels = (
            _resolve_vertical_streaming_plan(
                da_ord,
                vdim=vdim,
                chunks=chunks,
                auto_stream=auto_stream,
                n_3d_fields=1,
                include_output_3d=False,
                exclude_dims=hdims,
                name="mass_streamfunction",
            )
        )

        # Resolve vertical coordinates
        has_mode = sum(
            x is not None for x in (pressure, half_pressures, hybrid_coefficients)
        )
        has_cf_hybrid = (
            ds_ctx is not None
            and _dataset_has_hybrid_coeffs(ds_ctx)
            and _find_hybrid_dim(da) == vdim
        )
        use_hybrid = hybrid_coefficients is not None
        auto_p = None
        if has_mode == 0:
            if "GRIB_pv" in da.attrs or has_cf_hybrid:
                use_hybrid = True
            elif vdim in da.coords:
                auto_p = _pressure_coord_in_pa(da.coords[vdim], vdim)
            else:
                raise ValueError(
                    "could not resolve vertical coordinate; pass pressure=..., half_pressures=..., or hybrid_coefficients=..."
                )

        def _prep_lazy_msf_surface(val: Any, *, allow_lnsp: bool) -> Any:
            if val is None or not is_dataarray(val):
                return val
            if allow_lnsp:
                val = normalize_surface_pressure_to_pa(
                    val, allow_lnsp=True, update_attrs=True
                )
            if val.ndim == 0:
                return val
            s_lead = [d for d in lead_dims if d in val.dims]
            if all(d in val.dims for d in hdims):
                s_horiz = list(hdims)
            else:
                try:
                    resolved_h, _ = extract_non_vertical_horiz_dims(
                        val,
                        vdim=None,
                        expected_shape=horiz_shape,
                        grid=parsed_grid,
                        allow_flat_npoints=True,
                        exclude_dims=tuple(s_lead),
                    )
                    s_horiz = list(resolved_h)
                except ValueError:
                    s_horiz = [d for d in hdims if d in val.dims]
            h_set = set(s_horiz)
            s_extra = [
                str(d) for d in val.dims if str(d) not in s_lead and str(d) not in h_set
            ]
            target_dims = (*s_lead, *s_extra, *s_horiz)
            if target_dims != tuple(str(d) for d in val.dims):
                val = val.transpose(*target_dims)
            return val

        reverse_stream_v = False
        reverse_native_v = False
        if use_hybrid:
            resolved = _resolve_hybrid_coeffs_from_context(
                da,
                hybrid_coefficients=hybrid_coefficients,
                dataset=ds_ctx,
                expected_half_levels=nlev + 1,
            )
            if resolved is None:
                raise ValueError(
                    "hybrid coefficients are required for hybrid mass_streamfunction"
                )
            ak, bk = resolved
            ak, bk = _select_hybrid_subset(
                da, vertical_dim=vdim, ak=ak, bk=bk, expected_half=nlev + 1
            )
            if surface_pressure is None and ds_ctx is not None:
                surface_pressure = _find_surface_pressure_in_dataset(
                    ds_ctx, vertical_dim=vdim
                )
            if surface_pressure is None:
                raise ValueError(
                    "surface_pressure is required for hybrid mass_streamfunction"
                )
            ps_src = _prep_lazy_msf_surface(surface_pressure, allow_lnsp=True)
            bw_src = _prep_lazy_msf_surface(barotropic_wind, allow_lnsp=False)
            if target_pressures is None:
                raise ValueError(
                    "target_pressures is required for hybrid mass_streamfunction"
                )
            tgt_pa_hyb = pressure_array_in_pa(target_pressures, ravel=True)
            ps_probe: np.ndarray | None
            if is_dataarray(ps_src):
                ps_data = getattr(ps_src, "data", None)
                ps_mag = getattr(ps_data, "magnitude", None)
                ps_is_lazy = (
                    is_streaming_dataarray(ps_src)
                    or is_dask_array(ps_data)
                    or is_dask_array(ps_mag)
                )
                ps_probe = (
                    None if ps_is_lazy else np.asarray(ps_src.values, dtype=np.float64)
                )
            elif is_dask_array(ps_src) or is_dask_array(
                getattr(ps_src, "magnitude", None)
            ):
                ps_probe = None
            else:
                norm_ps_probe = normalize_surface_pressure_to_pa(
                    ps_src, allow_lnsp=True
                )
                ps_probe = (
                    None
                    if is_dask_array(norm_ps_probe)
                    else np.asarray(norm_ps_probe, dtype=np.float64)
                )
            if hybrid_levels_reversed(ak, bk, ps_probe):
                ak_native = ak[::-1].copy()
                bk_native = bk[::-1].copy()
                reverse_native_v = True
                stream_dir_xr = "bottom_up"
            else:
                ak_native = ak
                bk_native = bk
                stream_dir_xr = "top_down"
            stream_coord_kw: dict[str, Any] = {"hybrid_coefficients": (ak, bk)}
            native_coord_kw: dict[str, Any] = {"ak": ak_native, "bk": bk_native}
            stream_targets = tgt_pa_hyb
            native_targets: np.ndarray | None = tgt_pa_hyb
            p_out_coord = tgt_pa_hyb
        else:
            ps_src = _prep_lazy_msf_surface(surface_pressure, allow_lnsp=True)
            bw_src = _prep_lazy_msf_surface(barotropic_wind, allow_lnsp=False)
            tgt_pa_opt: np.ndarray | None = (
                None
                if target_pressures is None
                else pressure_array_in_pa(target_pressures, ravel=True)
            )
            is_half_xr = half_pressures is not None
            if is_half_xr:
                p_vals = pressure_array_in_pa(half_pressures, ravel=True)
                native_coord_kw = {"p_half": p_vals}
            else:
                p_vals = (
                    auto_p
                    if auto_p is not None
                    else pressure_array_in_pa(pressure, ravel=True)
                )
                native_coord_kw = {"p_full": p_vals}
            p_stream, p_in_coord, default_stream_targets, reverse_stream_v = (
                _prepare_msf_stream_pressure_1d(p_vals, is_half=is_half_xr)
            )
            stream_coord_kw = {"half_pressures" if is_half_xr else "pressure": p_stream}
            stream_targets = (
                tgt_pa_opt if tgt_pa_opt is not None else default_stream_targets
            )
            native_targets = tgt_pa_opt
            p_out_coord = tgt_pa_opt if tgt_pa_opt is not None else p_in_coord
            stream_dir_xr = "top_down"

        selections = list(
            _leading_chunk_selections(da_ord, vertical_dim=vdim, chunks=lead_chunks)
        )
        single_chunk = len(selections) == 1
        psi_arr: np.ndarray | None = None
        ax_coords: np.ndarray | None = None
        for sel in selections:
            sub_da = da_ord.isel(sel) if sel else da_ord
            sub_lead_shape = tuple(sub_da.sizes[d] for d in lead_dims)
            ps_flat = _flatten_surface_for_msf(
                _slice_aligned(ps_src, sel),
                sub_lead_shape,
                horiz_shape,
                "surface_pressure",
            )
            bw_flat = _flatten_surface_for_msf(
                _slice_aligned(bw_src, sel),
                sub_lead_shape,
                horiz_shape,
                "barotropic_wind",
            )
            psi_sub, ax_coords = _run_msf_da_branch(
                sub_da,
                vdim=vdim,
                lead_shape=sub_lead_shape,
                lead_dims=lead_dims,
                nlev=nlev,
                npoints=npoints,
                w_dtype=w_dtype,
                should_stream=should_stream,
                v_chunk_explicit=v_chunk_explicit,
                storage_chunk_levels=storage_chunk_levels,
                grid_spec=grid_spec,
                horiz_shape=horiz_shape,
                eff_n_bins=eff_n_bins,
                eff_bin_edges=eff_bin_edges,
                eff_axis=eff_axis,
                eff_bs=eff_bs,
                skipna=skipna,
                radius=radius,
                lat=lat,
                lon=lon,
                cell_area=cell_area,
                lat_min=lat_min,
                lat_max=lat_max,
                ps_flat=ps_flat,
                bw_flat=bw_flat,
                stream_coord_kw=stream_coord_kw,
                stream_targets=stream_targets,
                native_coord_kw=native_coord_kw,
                native_targets=native_targets,
                tc=tc,
                reverse_v=reverse_stream_v,
                reverse_native_v=reverse_native_v,
                stream_dir=stream_dir_xr,
            )
            n_ax = int(np.asarray(ax_coords).size)
            sub_psi = np.asarray(psi_sub).reshape(
                sub_lead_shape + (p_out_coord.size, n_ax)
            )
            if single_chunk:
                psi_arr = sub_psi
            else:
                if psi_arr is None:
                    psi_arr = np.empty(
                        lead_shape + (p_out_coord.size, n_ax), dtype=sub_psi.dtype
                    )
                idx = tuple(sel.get(d, slice(None)) for d in lead_dims) + (
                    slice(None),
                    slice(None),
                )
                psi_arr[idx] = sub_psi

        assert psi_arr is not None and ax_coords is not None
        ax_name = "latitude" if eff_axis == "meridional" else "longitude"
        p_dim_name = (
            "pressure" if target_pressures is not None or not use_hybrid else vdim
        )
        out_dims = (*lead_dims, p_dim_name, ax_name)
        coords: dict[str, Any] = {}
        for d in lead_dims:
            if d in da_ord.coords and da_ord.coords[d].ndim == 1:
                c = da_ord.coords[d]
                coords[d] = (c.dims, c.values, dict(c.attrs))
        coords[p_dim_name] = ((p_dim_name,), p_out_coord, {"units": "Pa"})
        coords[ax_name] = (
            (ax_name,),
            np.asarray(ax_coords, dtype=np.float64),
            {"units": "degrees_north" if eff_axis == "meridional" else "degrees_east"},
        )
        attrs = _clean_surface_attrs(da.attrs, keep_attrs=keep_attrs)
        attrs["vertical_backend"] = "FULLPOS"
        attrs["units"] = "kg s-1"
        attrs["long_name"] = (
            "meridional overturning mass streamfunction"
            if eff_axis == "meridional"
            else "zonal overturning mass streamfunction"
        )
        if keep_attrs:
            attrs = append_history(
                attrs,
                format_history_with_constants(
                    f"fullpos mass_streamfunction axis={eff_axis} below_surface={eff_bs}",
                    tc,
                ),
            )
        return xr_mod.DataArray(
            psi_arr,
            dims=out_dims,
            coords=coords,
            attrs=attrs,
            name="msf" if eff_axis == "meridional" else "msf_zonal",
        )

    # NumPy path
    arr = np.asarray(wind)
    grid_spec, horiz_shape, eff_n_bins, eff_bin_edges, parsed_grid = (
        _resolve_msf_grid_spec_with_grid(
            grid,
            axis=eff_axis,
            lat=lat,
            lon=lon,
            cell_area=cell_area,
            n_bins=n_bins,
            bin_edges=bin_edges,
            radius=radius,
        )
    )
    npoints = _prod(horiz_shape)
    hndim = len(horiz_shape)
    if arr.shape[-hndim:] == horiz_shape and arr.ndim >= hndim + 1:
        lead_and_v = arr.shape[: arr.ndim - hndim]
        norm_v = vertical_axis + arr.ndim if vertical_axis < 0 else vertical_axis
        if norm_v < 0 or norm_v >= len(lead_and_v):
            if vertical_axis < 0:
                norm_v = len(lead_and_v) - 1
            else:
                raise ValueError(
                    f"vertical axis {vertical_axis} out of bounds for shape {arr.shape}"
                )
        tail_shape = horiz_shape
    elif arr.shape[-1] == npoints and arr.ndim >= 2:
        lead_and_v = arr.shape[:-1]
        norm_v = vertical_axis + len(lead_and_v) if vertical_axis < 0 else vertical_axis
        if norm_v < 0 or norm_v >= len(lead_and_v):
            raise ValueError(
                f"vertical axis {vertical_axis} out of bounds for shape {arr.shape}"
            )
        tail_shape = (npoints,)
    else:
        raise ValueError(
            f"wind shape {arr.shape} does not match grid horizontal shape {horiz_shape} (npoints={npoints})"
        )

    work_dtype = (
        np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)
    )
    should_stream, v_chunk_explicit = _resolve_eager_streaming_plan(
        arr.shape,
        axis=norm_v,
        itemsize=work_dtype.itemsize,
        chunks=chunks,
        auto_stream=auto_stream,
        n_3d_fields=1,
        include_output_3d=False,
    )
    if should_stream:
        lead_shape = tuple(lead_and_v[i] for i in range(len(lead_and_v)) if i != norm_v)
        nlev = int(lead_and_v[norm_v])
        ps_flat = _flatten_surface_for_msf(
            _align_msf_surface_da(
                surface_pressure, lead_shape, horiz_shape, grid=parsed_grid
            ),
            lead_shape,
            horiz_shape,
            "surface_pressure",
        )
        bw_flat = _flatten_surface_for_msf(
            _align_msf_surface_da(
                barotropic_wind, lead_shape, horiz_shape, grid=parsed_grid
            ),
            lead_shape,
            horiz_shape,
            "barotropic_wind",
        )
        tgt_pa_np = (
            None
            if target_pressures is None
            else pressure_array_in_pa(target_pressures, ravel=True)
        )
        mode_count = sum(
            x is not None for x in (pressure, half_pressures, hybrid_coefficients)
        )
        if mode_count != 1:
            raise ValueError(
                "specify exactly one of pressure, half_pressures, or hybrid_coefficients"
            )
        is_desc_np = False
        stream_dir_np = "top_down"
        if hybrid_coefficients is not None:
            ak, bk = _parse_hybrid_coeffs(hybrid_coefficients)
            if tgt_pa_np is None:
                raise ValueError(
                    "target_pressures is required for hybrid mass_streamfunction"
                )
            if hybrid_levels_reversed(ak, bk, ps_flat):
                stream_dir_np = "bottom_up"
            stream_coord_kw_np: dict[str, Any] = {"hybrid_coefficients": (ak, bk)}
            stream_targets_np = tgt_pa_np
        else:
            is_half_np = half_pressures is not None
            p_raw_np = half_pressures if is_half_np else pressure
            p_vals_np = pressure_array_in_pa(p_raw_np, ravel=True)
            p_stream_np, _, default_tgt_np, is_desc_np = (
                _prepare_msf_stream_pressure_1d(p_vals_np, is_half=is_half_np)
            )
            stream_coord_kw_np = {
                "half_pressures" if is_half_np else "pressure": p_stream_np
            }
            stream_targets_np = tgt_pa_np if tgt_pa_np is not None else default_tgt_np

        acc = StreamingMassStreamfunctionAccumulator(
            (*lead_shape, nlev, *tail_shape),
            _resolved_grid_spec=(grid_spec, horiz_shape, eff_n_bins, eff_bin_edges),
            target_pressures=stream_targets_np,
            axis=eff_axis,
            vertical_axis=len(lead_shape),
            **stream_coord_kw_np,
            _pre_flattened_ps=ps_flat,
            lat=lat,
            lon=lon,
            cell_area=cell_area,
            lat_min=lat_min,
            lat_max=lat_max,
            n_bins=eff_n_bins,
            bin_edges=eff_bin_edges,
            radius=float(radius),
            direction=stream_dir_np,
            below_surface=eff_bs,
            skipna=bool(skipna),
            dtype=work_dtype,
            constants=tc,
        )
        perm_slab: list[int] | None = None
        if norm_v != len(lead_and_v) - 1:
            perm_slab = (
                [i for i in range(len(lead_and_v)) if i != norm_v]
                + [norm_v]
                + list(range(len(lead_and_v), arr.ndim))
            )
        for k_start, k_stop in _iter_adaptive_vertical_ranges(
            acc,
            nlev=nlev,
            direction=stream_dir_np,
            explicit_chunk_levels=v_chunk_explicit,
        ):
            if is_desc_np:
                v_sl = (slice(None),) * norm_v + (slice(nlev - k_stop, nlev - k_start),)
                slab = arr[v_sl][(slice(None),) * norm_v + (slice(None, None, -1),)]
            else:
                v_sl = (slice(None),) * norm_v + (slice(k_start, k_stop),)
                slab = arr[v_sl]
            if perm_slab is not None:
                slab = np.transpose(slab, perm_slab)
            acc.update(slab, k_start=k_start, k_stop=k_stop)
        return acc.finalize(consume=True, _pre_flattened_bw=bw_flat)

    w_in, lead_shape, is_3d = _reshape_wind_to_3d(arr, horiz_shape, vertical_axis)
    ps_flat = _flatten_surface_for_msf(
        _align_msf_surface_da(
            surface_pressure, lead_shape, horiz_shape, grid=parsed_grid
        ),
        lead_shape,
        horiz_shape,
        "surface_pressure",
    )
    bw_flat = _flatten_surface_for_msf(
        _align_msf_surface_da(
            barotropic_wind, lead_shape, horiz_shape, grid=parsed_grid
        ),
        lead_shape,
        horiz_shape,
        "barotropic_wind",
    )
    tgt_pa_np_m: np.ndarray | None = (
        None
        if target_pressures is None
        else pressure_array_in_pa(target_pressures, ravel=True)
    )

    mode_count = sum(
        x is not None for x in (pressure, half_pressures, hybrid_coefficients)
    )
    if mode_count != 1:
        raise ValueError(
            "specify exactly one of pressure, half_pressures, or hybrid_coefficients"
        )
    coord_kw: dict[str, Any]
    if hybrid_coefficients is not None:
        ak, bk = _parse_hybrid_coeffs(hybrid_coefficients)
        if tgt_pa_np_m is None:
            raise ValueError(
                "target_pressures is required for hybrid mass_streamfunction"
            )
        if hybrid_levels_reversed(ak, bk, ps_flat):
            ak = ak[::-1].copy()
            bk = bk[::-1].copy()
            w_in = np.ascontiguousarray(w_in[:, ::-1, :] if is_3d else w_in[::-1, :])
        coord_kw = {"ak": ak, "bk": bk, "ps": ps_flat, "target_pressures": tgt_pa_np_m}
    elif half_pressures is not None:
        coord_kw = {
            "p_half": pressure_array_in_pa(half_pressures, ravel=True),
            "ps": ps_flat,
            "target_pressures": tgt_pa_np_m,
        }
    else:
        coord_kw = {
            "p_full": pressure_array_in_pa(pressure, ravel=True),
            "ps": ps_flat,
            "target_pressures": tgt_pa_np_m,
        }

    psi_raw, ax_coords = _native_col_fn("mass_streamfunction_native")(
        w_in,
        grid_spec=grid_spec,
        **coord_kw,
        axis=eff_axis,
        lat_min=float(lat_min),
        lat_max=float(lat_max),
        n_bins=eff_n_bins,
        bin_edges=eff_bin_edges,
        radius=float(radius),
        below_surface=eff_bs,
        skipna=bool(skipna),
        barotropic_wind=bw_flat,
        constants=tc,
    )
    psi_arr = np.asarray(psi_raw)
    if is_3d:
        psi_arr = psi_arr.reshape(lead_shape + psi_arr.shape[-2:])
    return psi_arr, np.asarray(ax_coords, dtype=np.float64)


class StreamingMassStreamfunctionAccumulator:
    """Zero-3D cross-chunk overturning mass streamfunction accumulator."""

    def __init__(
        self,
        shape: tuple[int, ...],
        *,
        grid=None,
        target_pressures,
        axis: str = "meridional",
        vertical_axis: int = -1,
        pressure=None,
        half_pressures=None,
        hybrid_coefficients=None,
        surface_pressure=None,
        lat=None,
        lon=None,
        cell_area=None,
        lat_min: float = -5.0,
        lat_max: float = 5.0,
        n_bins: int | None = None,
        bin_edges=None,
        radius: float = EARTH_RADIUS_ECMWF,
        direction: str = "top_down",
        below_surface: str = "mask",
        skipna: bool = False,
        dtype: Any = np.float64,
        constants: ThermodynamicConstantsLike = None,
        _resolved_grid_spec: tuple[dict[str, Any], tuple[int, ...], int | None, Any]
        | None = None,
        _pre_flattened_ps: np.ndarray | None = None,
    ) -> None:
        shape_t = tuple(int(s) for s in shape)
        eff_axis = _normalize_msf_axis(axis)
        eff_bs = _normalize_below_surface(below_surface)
        eff_dir = str(direction).strip().lower().replace("-", "_")
        if eff_dir not in {"top_down", "bottom_up"}:
            raise ValueError(
                f"direction must be 'top_down' or 'bottom_up', got {direction!r}"
            )
        self._dtype = np.dtype(dtype)
        self._constants = coerce_constants(constants)

        if _resolved_grid_spec is not None:
            grid_spec, horiz_shape, eff_n_bins, eff_bin_edges = _resolved_grid_spec
            parsed_grid = parse_grid(grid) if grid is not None else None
        else:
            grid_spec, horiz_shape, eff_n_bins, eff_bin_edges, parsed_grid = (
                _resolve_msf_grid_spec_with_grid(
                    grid,
                    axis=eff_axis,
                    lat=lat,
                    lon=lon,
                    cell_area=cell_area,
                    n_bins=n_bins,
                    bin_edges=bin_edges,
                    radius=radius,
                )
            )
        self._parsed_grid = parsed_grid
        self._horiz_shape = horiz_shape
        self._npoints = _prod(horiz_shape)
        hndim = len(horiz_shape)
        if len(shape_t) >= hndim + 1 and shape_t[-hndim:] == horiz_shape:
            lead_and_v = shape_t[:-hndim]
        elif len(shape_t) >= 2 and shape_t[-1] == self._npoints:
            lead_and_v = shape_t[:-1]
        else:
            raise ValueError(
                f"shape {shape_t} does not match grid horizontal shape {horiz_shape}"
            )
        norm_v = vertical_axis + len(lead_and_v) if vertical_axis < 0 else vertical_axis
        if norm_v != len(lead_and_v) - 1:
            raise ValueError(
                "StreamingMassStreamfunctionAccumulator expects vertical axis immediately preceding horizontal dimensions"
            )
        self._lead_shape = lead_and_v[:-1]
        self._n_outer = _prod(self._lead_shape) if self._lead_shape else 1
        self._nlev = lead_and_v[-1]
        self._is_3d = bool(self._lead_shape)

        tgt_pa = pressure_array_in_pa(target_pressures, ravel=True)
        ps_flat = (
            _pre_flattened_ps
            if _pre_flattened_ps is not None
            else _flatten_surface_for_msf(
                _align_msf_surface_da(
                    surface_pressure,
                    self._lead_shape,
                    horiz_shape,
                    grid=self._parsed_grid,
                ),
                self._lead_shape,
                horiz_shape,
                "surface_pressure",
            )
        )

        mode_count = sum(
            x is not None for x in (pressure, half_pressures, hybrid_coefficients)
        )
        if mode_count != 1:
            raise ValueError(
                "specify exactly one of pressure, half_pressures, or hybrid_coefficients"
            )
        coord_kw: dict[str, Any]
        if hybrid_coefficients is not None:
            if ps_flat is None:
                raise ValueError("surface_pressure is required for hybrid mode")
            ak, bk = _parse_hybrid_coeffs(hybrid_coefficients)
            coord_kw = {"ak": ak, "bk": bk, "ps": ps_flat}
        elif half_pressures is not None:
            coord_kw = {
                "p_half": pressure_array_in_pa(half_pressures, ravel=True),
                "ps": ps_flat,
            }
        else:
            coord_kw = {
                "p_full": pressure_array_in_pa(pressure, ravel=True),
                "ps": ps_flat,
            }

        rs_cls = _native_col_fn("StreamingMassStreamfunctionAccumulator")
        self._native = rs_cls(
            self._n_outer,
            self._nlev,
            grid_spec,
            tgt_pa,
            **coord_kw,
            axis=eff_axis,
            lat_min=float(lat_min),
            lat_max=float(lat_max),
            n_bins=eff_n_bins,
            bin_edges=eff_bin_edges,
            radius=float(radius),
            direction=eff_dir,
            below_surface=eff_bs,
            skipna=bool(skipna),
            dtype=self._dtype.name,
            is_3d=self._is_3d,
            constants=self._constants,
        )

    def estimate_memory_bytes(self, chunk_levels: int = 1) -> dict[str, int]:
        """Return pre-flight memory footprint breakdown [bytes] for ``chunk_levels``."""
        return dict(self._native.estimate_memory_bytes(int(chunk_levels)))

    def update(
        self,
        wind_chunk,
        *,
        k_start: int | None = None,
        k_stop: int | None = None,
    ) -> None:
        """Ingest a contiguous vertical wind chunk ``[k_start, k_stop)``."""
        raw = wind_chunk.values if is_dataarray(wind_chunk) else np.asarray(wind_chunk)
        w_in, lead_shape, _ = _reshape_wind_to_3d(raw, self._horiz_shape, -1)
        if lead_shape != self._lead_shape:
            raise ValueError(
                f"wind_chunk leading shape {lead_shape} does not match {self._lead_shape}"
            )
        self._native.update(w_in, k_start=k_start, k_stop=k_stop)

    def finalize(
        self,
        consume: bool = False,
        *,
        barotropic_wind=None,
        _pre_flattened_bw: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Finalize streamfunction ``(psi, axis_coords_deg)``, optionally with 2D ``(du/dv)``."""
        bw_flat = (
            _pre_flattened_bw
            if _pre_flattened_bw is not None
            else _flatten_surface_for_msf(
                _align_msf_surface_da(
                    barotropic_wind,
                    self._lead_shape,
                    self._horiz_shape,
                    grid=self._parsed_grid,
                ),
                self._lead_shape,
                self._horiz_shape,
                "barotropic_wind",
            )
        )
        psi_raw, ax_coords = self._native.finalize(
            consume=bool(consume), barotropic_wind=bw_flat
        )
        psi_arr = np.asarray(psi_raw)
        if self._is_3d:
            psi_arr = psi_arr.reshape(self._lead_shape + psi_arr.shape[-2:])
        return psi_arr, np.asarray(ax_coords, dtype=np.float64)

    def reset(self) -> None:
        """Zero accumulator state in place without freeing buffers."""
        self._native.reset()

    @property
    def axis_coords_deg(self) -> np.ndarray:
        return np.asarray(self._native.axis_coords_deg, dtype=np.float64)


__all__ = [
    "StreamingMassStreamfunctionAccumulator",
    "mass_streamfunction",
]
