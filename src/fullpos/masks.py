from __future__ import annotations

from typing import TYPE_CHECKING, Any, overload

import numpy as np

from ._grid_utils import _grid_name
from ._xarray_compat import import_xarray, is_xarray
from .grids import (
    GaussianGrid,
    RegularLatLonGrid,
    _packed_latitudes_ro,
    _packed_longitudes_ro,
    gaussian_latitudes,
    parse_grid,
    regular_longitudes,
)


if TYPE_CHECKING:
    import xarray as xr


@overload
def masked_surface_interpolate(
    field: xr.DataArray,
    *,
    land_sea_mask: xr.DataArray,
    source_grid: str | GaussianGrid | RegularLatLonGrid,
    target_grid: str | GaussianGrid | RegularLatLonGrid,
    kind: str = "sea",
    method: str = "average",
    average_radius: int = 1,
    shape_preserving: bool = False,
    fallback_radius: int | None = None,
    sea_threshold: float = 0.5,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    chunks: dict[str, int] | None = None,
    keep_attrs: bool = True,
) -> xr.DataArray: ...


@overload
def masked_surface_interpolate(
    field: xr.Dataset,
    *,
    land_sea_mask: xr.DataArray,
    source_grid: str | GaussianGrid | RegularLatLonGrid,
    target_grid: str | GaussianGrid | RegularLatLonGrid,
    kind: str = "sea",
    method: str = "average",
    average_radius: int = 1,
    shape_preserving: bool = False,
    fallback_radius: int | None = None,
    sea_threshold: float = 0.5,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    chunks: dict[str, int] | None = None,
    keep_attrs: bool = True,
) -> xr.Dataset: ...


@overload
def masked_surface_interpolate(
    field: np.ndarray[Any, Any],
    *,
    land_sea_mask: xr.DataArray,
    source_grid: str | GaussianGrid | RegularLatLonGrid,
    target_grid: str | GaussianGrid | RegularLatLonGrid,
    kind: str = "sea",
    method: str = "average",
    average_radius: int = 1,
    shape_preserving: bool = False,
    fallback_radius: int | None = None,
    sea_threshold: float = 0.5,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    chunks: dict[str, int] | None = None,
    keep_attrs: bool = True,
) -> np.ndarray[Any, Any]: ...


def masked_surface_interpolate(
    field: np.ndarray[Any, Any] | xr.DataArray | xr.Dataset,
    *,
    land_sea_mask: xr.DataArray,
    source_grid: str | GaussianGrid | RegularLatLonGrid,
    target_grid: str | GaussianGrid | RegularLatLonGrid,
    kind: str = "sea",
    method: str = "average",
    average_radius: int = 1,
    shape_preserving: bool = False,
    fallback_radius: int | None = None,
    sea_threshold: float = 0.5,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    chunks: dict[str, int] | None = None,
    keep_attrs: bool = True,
) -> np.ndarray[Any, Any] | xr.DataArray | xr.Dataset:
    """Interpolate a masked surface field (e.g. SST) on the native Pure-Rust OpenIFS engine.

    Samples a regular latitude/longitude land-sea mask to the source and target grids
    (Gaussian ``O*``/``N*``/``F*`` or regular lat/lon ``LL*``), then executes native
    OpenIFS CY49R1 ``SUHOWLSM``/``FPINT4X`` (for ``"bilinear"``/``"quadratic12"``) or
    ``FPAVG``/``FPNEAR`` (for ``"average"``/``"nearest"``) with automatic nearest-valid
    coastal fallback (``fallback_radius``, defaulting to ``max(2, average_radius + 1)``)
    and zero land/sea bleed.

    ``True`` in the generated masks means "valid for this field". With ERA5
    land-sea mask convention, ``kind="sea"`` uses ``lsm < 0.5`` and is the
    usual choice for SST; ``kind="land"`` uses ``lsm >= 0.5``.
    """
    from .interpolation.horizontal import horizontal_interpolate

    source_mask = land_sea_mask_to_grid(
        land_sea_mask,
        target_grid=source_grid,
        sea_threshold=sea_threshold,
        kind=kind,
    )
    target_mask = land_sea_mask_to_grid(
        land_sea_mask,
        target_grid=target_grid,
        sea_threshold=sea_threshold,
        kind=kind,
    )
    eff_fallback = max(2, int(average_radius) + 1) if fallback_radius is None else int(fallback_radius)
    out = horizontal_interpolate(
        field,
        source_grid=source_grid,
        target_grid=target_grid,
        method=method,
        shape_preserving=shape_preserving,
        average_radius=average_radius,
        fallback_radius=eff_fallback,
        missing_policy=missing_policy,
        nonlinear=nonlinear,
        source_mask=source_mask,
        target_mask=target_mask,
        chunks=chunks,
        keep_attrs=keep_attrs,
    )
    if is_xarray(out):
        out.attrs.update(
            {
                "fullpos_surface_mask_kind": str(kind).lower(),
                "fullpos_surface_mask_threshold": float(sea_threshold),
                "fullpos_surface_mask_source_grid": _grid_name(source_grid),
                "fullpos_surface_mask_target_grid": _grid_name(target_grid),
            }
        )
    return out


def land_sea_mask_to_grid(
    lsm: xr.DataArray,
    *,
    target_grid: str | GaussianGrid | RegularLatLonGrid,
    sea_threshold: float = 0.5,
    kind: str = "sea",
) -> xr.DataArray:
    """Sample a regular latitude/longitude land-sea mask to a Gaussian or regular LL grid.

    The helper prepares boolean masks for native FULLPOS horizontal
    interpolation. It does not interpolate meteorological fields. ``True``
    marks source or target points that should participate in interpolation.

    Parameters
    ----------
    lsm:
        Land-sea mask on a regular latitude/longitude grid. ERA5 convention is
        ``0`` over sea and ``1`` over land.
    target_grid:
        Gaussian or regular lat/lon grid such as ``"O96"``, ``"F480"``, or ``"LL1.0"``.
    sea_threshold:
        Values below this threshold are treated as sea.
    kind:
        ``"sea"`` returns sea points, and ``"land"`` returns land points.
    """
    grid = (
        target_grid
        if isinstance(target_grid, (GaussianGrid, RegularLatLonGrid))
        else parse_grid(target_grid)
    )
    if not isinstance(grid, (GaussianGrid, RegularLatLonGrid)):
        raise ValueError(f"land_sea_mask_to_grid requires a Gaussian or RegularLatLon grid, got {grid!r}")
    (target_lats, target_lons), dims, coords = _target_points(grid)
    values = _sample_regular_ll_nearest(
        lsm,
        target_lats,
        target_lons,
        separable=(len(dims) == 2),
    )
    normalized = str(kind).lower()
    if normalized == "sea":
        mask = values < float(sea_threshold)
    elif normalized == "land":
        mask = values >= float(sea_threshold)
    else:
        raise ValueError("kind must be 'sea' or 'land'")
    xr = import_xarray()
    return xr.DataArray(mask, dims=dims, coords=coords, name=f"{normalized}_mask")


def _target_points(grid: GaussianGrid | RegularLatLonGrid):
    if isinstance(grid, RegularLatLonGrid):
        lats = grid.lat_values()
        lons = grid.lon_values()
        coords = {"latitude": lats, "longitude": lons}
        return (lats, lons), ("latitude", "longitude"), coords

    if grid.is_reduced:
        lat_values = _packed_latitudes_ro(grid).copy()
        lon_values = _packed_longitudes_ro(grid).copy()
        packed_coords: dict[str, Any] = {
            "values": np.arange(grid.size),
            "latitude": ("values", lat_values),
            "longitude": ("values", lon_values),
        }
        return (lat_values, lon_values), ("values",), packed_coords

    lats = gaussian_latitudes(grid.nlat)
    lons = regular_longitudes(grid.work_nlon)
    coords = {"latitude": lats, "longitude": lons}
    return (lats, lons), ("latitude", "longitude"), coords


def _sample_regular_ll_nearest(
    lsm: xr.DataArray,
    target_lats: np.ndarray,
    target_lons: np.ndarray,
    *,
    separable: bool = False,
) -> np.ndarray:
    if "latitude" not in lsm.dims or "longitude" not in lsm.dims:
        raise ValueError("lsm must have latitude and longitude dimensions")
    source = lsm if lsm.dims == ("latitude", "longitude") else lsm.transpose("latitude", "longitude")
    src_lats = np.asarray(source["latitude"].values, dtype=np.float64)
    src_lons = np.asarray(source["longitude"].values, dtype=np.float64)
    values = np.asarray(source.values, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("lsm must be a 2D DataArray")

    if separable:
        lat_idx = _nearest_lat_indices(src_lats, np.asarray(target_lats, dtype=np.float64))
        lon_idx = _nearest_periodic_lon_indices(src_lons, np.asarray(target_lons, dtype=np.float64))
        return values[np.ix_(lat_idx, lon_idx)]

    lat_idx = _nearest_lat_indices(src_lats, np.asarray(target_lats, dtype=np.float64).reshape(-1))
    lon_idx = _nearest_periodic_lon_indices(src_lons, np.asarray(target_lons, dtype=np.float64).reshape(-1))
    sampled = values[lat_idx, lon_idx]
    return sampled.reshape(np.asarray(target_lats).shape)


def _nearest_lat_indices(source_lats: np.ndarray, target_lats: np.ndarray) -> np.ndarray:
    ascending = source_lats[0] < source_lats[-1]
    work_lats = source_lats if ascending else source_lats[::-1]
    idx = np.searchsorted(work_lats, target_lats, side="left")
    idx = np.clip(idx, 1, work_lats.size - 1)
    left = idx - 1
    right = idx
    choose_right = np.abs(work_lats[right] - target_lats) < np.abs(work_lats[left] - target_lats)
    out = np.where(choose_right, right, left)
    if not ascending:
        out = source_lats.size - 1 - out
    return out.astype(np.int64)


def _nearest_periodic_lon_indices(source_lons: np.ndarray, target_lons: np.ndarray) -> np.ndarray:
    lons = np.mod(source_lons, 360.0)
    order = np.argsort(lons)
    sorted_lons = lons[order]
    targets = np.mod(target_lons, 360.0)
    idx = np.searchsorted(sorted_lons, targets, side="left")
    left = (idx - 1) % sorted_lons.size
    right = idx % sorted_lons.size
    left_dist = np.abs(((targets - sorted_lons[left] + 180.0) % 360.0) - 180.0)
    right_dist = np.abs(((targets - sorted_lons[right] + 180.0) % 360.0) - 180.0)
    chosen = np.where(right_dist < left_dist, right, left)
    return order[chosen].astype(np.int64)
