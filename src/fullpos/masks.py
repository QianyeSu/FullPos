from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

from ._grid_utils import _chunk_slices, _grid_name
from ._param_aliases import resolve_required_alias
from ._resource_budget import (
    OperatorCostProfile,
    ResourceBudget,
    resolve_slab_chunk_size,
    resource_budget,
    scoped_threads,
)
from ._xarray_compat import import_xarray, is_dask_xarray, is_xarray
from .grids import (
    GaussianGrid,
    RegularLatLonGrid,
    _packed_latitudes_ro,
    _packed_longitudes_ro,
    gaussian_latitudes,
    parse_grid,
    regular_longitudes,
)
from .metadata import _DERIVED_VAR_ATTRS, wrap_xarray_dataarray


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
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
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
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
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
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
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
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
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
        chunk_size=chunk_size,
        budget=budget,
    )
    target_mask = land_sea_mask_to_grid(
        land_sea_mask,
        target_grid=target_grid,
        sea_threshold=sea_threshold,
        kind=kind,
        chunk_size=chunk_size,
        budget=budget,
    )
    eff_fallback = max(2, int(average_radius) + 1) if fallback_radius is None else int(fallback_radius)
    ctx = (
        resource_budget(
            max_mem=budget.max_mem,
            num_workers=budget.num_workers,
            num_threads=budget.threads_per_worker,
            policy=budget.policy,
            slab_min_chunk_bytes=budget.slab_min_chunk_bytes,
            slab_target_bytes=budget.slab_target_bytes,
            slab_budget_fraction=budget.slab_budget_fraction,
            slab_min_levels=budget.slab_min_levels,
            slab_max_levels=budget.slab_max_levels,
        )
        if budget is not None
        else contextlib.nullcontext()
    )
    with ctx:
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
            chunk_size=chunk_size,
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
    land_sea_mask: xr.DataArray | None = None,
    *,
    target_grid: str | GaussianGrid | RegularLatLonGrid,
    sea_threshold: float = 0.5,
    kind: str = "sea",
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
    keep_attrs: bool = True,
    lsm: xr.DataArray | None = None,
) -> xr.DataArray:
    """Sample a regular latitude/longitude land-sea mask to a Gaussian or regular LL grid.

    The helper prepares boolean masks for native FULLPOS horizontal
    interpolation. It does not interpolate meteorological fields. ``True``
    marks source or target points that should participate in interpolation.

    Parameters
    ----------
    land_sea_mask:
        Land-sea mask on a regular latitude/longitude grid. ERA5 convention is
        ``0`` over sea and ``1`` over land. (Deprecated alias: ``lsm``.)
    target_grid:
        Gaussian or regular lat/lon grid such as ``"O96"``, ``"F480"``, or ``"LL1.0"``.
    sea_threshold:
        Values below this threshold are treated as sea.
    kind:
        ``"sea"`` returns sea points, and ``"land"`` returns land points.
    keep_attrs:
        If ``True`` (default), attach ``target_grid`` GRIB attributes, mask
        metadata, and provenance history while stripping stale source-grid keys.
        If ``False``, return a ``DataArray`` with empty attributes.
    """
    eff_lsm = resolve_required_alias(
        land_sea_mask,
        lsm,
        canonical_name="land_sea_mask",
        alias_name="lsm",
        func_name="land_sea_mask_to_grid",
    )
    normalized = str(kind).lower()
    if normalized not in {"sea", "land"}:
        raise ValueError("kind must be 'sea' or 'land'")
    grid = (
        target_grid
        if isinstance(target_grid, (GaussianGrid, RegularLatLonGrid))
        else parse_grid(target_grid)
    )
    if not isinstance(grid, (GaussianGrid, RegularLatLonGrid)):
        raise ValueError(f"land_sea_mask_to_grid requires a Gaussian or RegularLatLon grid, got {grid!r}")
    (target_lats, target_lons), dims, coords = _target_points(grid)
    mask = _sample_regular_ll_nearest_mask(
        eff_lsm,
        target_lats,
        target_lons,
        separable=(len(dims) == 2),
        sea_threshold=float(sea_threshold),
        is_sea=(normalized == "sea"),
        chunk_size=chunk_size,
        budget=budget,
    )
    mask_attrs = {
        "long_name": f"{normalized} mask",
        "fullpos_surface_mask_kind": normalized,
        "fullpos_surface_mask_threshold": float(sea_threshold),
    }
    history_entry = (
        f"fullpos land_sea_mask_to_grid target_grid={_grid_name(grid)} "
        f"kind={normalized} sea_threshold={float(sea_threshold):g}"
    )
    return wrap_xarray_dataarray(
        mask,
        dims=dims,
        coords=coords,
        base_attrs=getattr(eff_lsm, "attrs", None),
        keep_attrs=keep_attrs,
        attrs=mask_attrs,
        name=f"{normalized}_mask",
        target_grid=grid,
        history_entry=history_entry,
        drop_attrs=_DERIVED_VAR_ATTRS,
    )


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


def _sample_regular_ll_nearest_mask(
    lsm: xr.DataArray,
    target_lats: np.ndarray,
    target_lons: np.ndarray,
    *,
    separable: bool = False,
    sea_threshold: float = 0.5,
    is_sea: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    budget: ResourceBudget | None = None,
) -> np.ndarray:
    if "latitude" not in lsm.dims or "longitude" not in lsm.dims:
        raise ValueError("lsm must have latitude and longitude dimensions")
    source = lsm if lsm.dims == ("latitude", "longitude") else lsm.transpose("latitude", "longitude")
    if source.ndim != 2:
        raise ValueError("lsm must be a 2D DataArray")
    src_lats = np.asarray(source["latitude"].values, dtype=np.float64)
    src_lons = np.asarray(source["longitude"].values, dtype=np.float64)
    src_is_dask = is_dask_xarray(source)
    values_data: Any = source.data if src_is_dask else np.asarray(source.values)
    itemsize = max(1, int(np.dtype(source.dtype).itemsize))

    with scoped_threads(budget.num_threads if budget is not None else None):
        if separable:
            t_lats = np.asarray(target_lats, dtype=np.float64)
            t_lons = np.asarray(target_lons, dtype=np.float64)
            lat_idx = _nearest_lat_indices(src_lats, t_lats)
            lon_idx = _nearest_periodic_lon_indices(src_lons, t_lons)
            n_rows = int(lat_idx.size)
            n_cols = int(lon_idx.size)
            op = OperatorCostProfile(
                name="land_sea_mask_to_grid",
                fixed_table_bytes=int(source.size) * itemsize,
                scratch_bytes_per_unit=max(1, n_cols * 8),
                output_state_bytes=n_rows * n_cols,
                optimal_min_batch=16,
                optimal_max_batch=256,
                batch_axis_kind="level",
            )
            slab_k = resolve_slab_chunk_size(
                max(1, n_rows),
                max(1, n_cols),
                itemsize,
                chunk_size=chunk_size,
                budget=budget,
                operator=op,
            )
            if not src_is_dask and slab_k >= n_rows:
                sampled = values_data[np.ix_(lat_idx, lon_idx)]
                return (sampled < sea_threshold) if is_sea else (sampled >= sea_threshold)
            mask = np.empty((n_rows, n_cols), dtype=bool)
            for s, e in _chunk_slices(n_rows, slab_k):
                sub = values_data[lat_idx[s:e], :]
                if src_is_dask:
                    sub = np.asarray(sub.compute())
                sampled = sub[:, lon_idx]
                mask[s:e] = (sampled < sea_threshold) if is_sea else (sampled >= sea_threshold)
            return mask

        t_lats = np.asarray(target_lats, dtype=np.float64)
        t_lons = np.asarray(target_lons, dtype=np.float64)
        lat_idx = _nearest_lat_indices(src_lats, t_lats.reshape(-1))
        lon_idx = _nearest_periodic_lon_indices(src_lons, t_lons.reshape(-1))
        n_pts = int(lat_idx.size)
        unit_pts = 16_384
        n_units = max(1, (n_pts + unit_pts - 1) // unit_pts)
        op = OperatorCostProfile(
            name="land_sea_mask_to_grid",
            fixed_table_bytes=int(source.size) * itemsize,
            scratch_bytes_per_unit=unit_pts * 8,
            output_state_bytes=n_pts,
            optimal_min_batch=1,
            optimal_max_batch=max(1, min(n_units, 128)),
            batch_axis_kind="point",
        )
        slab_units = resolve_slab_chunk_size(
            n_units,
            unit_pts,
            itemsize,
            chunk_size=chunk_size,
            budget=budget,
            operator=op,
        )
        slab_pts = max(1, slab_units * unit_pts)
        if not src_is_dask and slab_pts >= n_pts:
            sampled = values_data[lat_idx, lon_idx]
            mask = (sampled < sea_threshold) if is_sea else (sampled >= sea_threshold)
            return mask.reshape(t_lats.shape)
        if src_is_dask:
            values_data = np.asarray(values_data.compute())
        flat_mask = np.empty(n_pts, dtype=bool)
        for s, e in _chunk_slices(n_pts, slab_pts):
            sampled = values_data[lat_idx[s:e], lon_idx[s:e]]
            flat_mask[s:e] = (sampled < sea_threshold) if is_sea else (sampled >= sea_threshold)
        return flat_mask.reshape(t_lats.shape)


def _nearest_lat_indices(source_lats: np.ndarray, target_lats: np.ndarray) -> np.ndarray:
    src_lats = np.asarray(source_lats, dtype=np.float64)
    if src_lats.ndim != 1 or src_lats.size == 0:
        raise ValueError("source_lats must be a non-empty 1D array")
    if not np.all(np.isfinite(src_lats)):
        raise ValueError("source_lats must contain only finite values")
    t_lats = np.asarray(target_lats, dtype=np.float64)
    if src_lats.size == 1:
        return np.zeros(t_lats.shape, dtype=np.int64)
    diffs = np.diff(src_lats)
    if np.all(diffs > 0.0):
        ascending = True
    elif np.all(diffs < 0.0):
        ascending = False
    else:
        raise ValueError("source_lats must be strictly monotonic (ascending or descending)")
    work_lats = src_lats if ascending else src_lats[::-1]
    idx = np.searchsorted(work_lats, t_lats, side="left")
    idx = np.clip(idx, 1, work_lats.size - 1)
    left = idx - 1
    right = idx
    choose_right = np.abs(work_lats[right] - t_lats) < np.abs(work_lats[left] - t_lats)
    out = np.where(choose_right, right, left)
    if not ascending:
        out = src_lats.size - 1 - out
    return out.astype(np.int64)


def _nearest_periodic_lon_indices(source_lons: np.ndarray, target_lons: np.ndarray) -> np.ndarray:
    src_lons = np.asarray(source_lons, dtype=np.float64)
    if src_lons.ndim != 1 or src_lons.size == 0:
        raise ValueError("source_lons must be a non-empty 1D array")
    if not np.all(np.isfinite(src_lons)):
        raise ValueError("source_lons must contain only finite values")
    lons = np.mod(src_lons, 360.0)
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
