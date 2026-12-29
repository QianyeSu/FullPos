"""GRIB2, CF-1.8, and CDO-style provenance metadata helpers for xarray objects.

Preserves non-horizontal GRIB keys (parameter codes, vertical ``GRIB_pv``/``GRIB_NV``,
timestamps, missing values) while stripping stale Section 3 horizontal geometry and
CF-1.8 CRS references across regridding, cropping, and longitude-shifting operations.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
from typing import TYPE_CHECKING, Any

import numpy as np

from ._grid_utils import _grid_name
from ._grid_utils import is_grid_mapping_coord as is_grid_mapping_coord
from ._xarray_compat import import_xarray, is_dataarray, is_dataset
from .grids import (
    CubedSphereGrid,
    CurvilinearGrid,
    GaussianGrid,
    HealpixGrid,
    ProjectedGrid,
    RegularLatLonGrid,
    UnstructuredGrid,
    _int_attr,
    _normalize_grib_lon,
    classic_reduced_grid_from_pl,
    infer_grid_from_attrs,
    infer_grid_name_from_shape,
    parse_grid,
)

if TYPE_CHECKING:
    import xarray as xr


_GRID_DESCRIPTOR_TYPES = (
    GaussianGrid,
    HealpixGrid,
    RegularLatLonGrid,
    ProjectedGrid,
    UnstructuredGrid,
    CurvilinearGrid,
    CubedSphereGrid,
)


def _iter_attrs_mappings(obj):
    attrs = getattr(obj, "attrs", None)
    if attrs:
        yield attrs
    if is_dataset(obj):
        for data_array in obj.data_vars.values():
            if data_array.attrs:
                yield data_array.attrs


def _verify_regular_ll_coords(obj, grid: RegularLatLonGrid) -> None:
    coords = getattr(obj, "coords", None)
    if not coords:
        return
    for name in ("latitude", "lat"):
        if name in coords:
            coord = coords[name]
            if getattr(coord, "ndim", 0) == 1:
                if int(coord.size) != int(grid.nlat):
                    raise ValueError(
                        f"regular_ll GRIB attrs nlat={grid.nlat} contradicts "
                        f"DataArray coordinate {name!r} size {coord.size}"
                    )
                lat_vals = np.asarray(coord.values, dtype=np.float64)
                if not np.allclose(lat_vals, grid.lat_values(), rtol=0.0, atol=1.0e-3):
                    raise ValueError(
                        f"regular_ll GRIB attrs latitude order/extent contradicts "
                        f"DataArray coordinate {name!r}"
                    )
            break
    for name in ("longitude", "lon"):
        if name in coords:
            coord = coords[name]
            if getattr(coord, "ndim", 0) == 1:
                if int(coord.size) != int(grid.nlon):
                    raise ValueError(
                        f"regular_ll GRIB attrs nlon={grid.nlon} contradicts "
                        f"DataArray coordinate {name!r} size {coord.size}"
                    )
                lon_vals = np.asarray(coord.values, dtype=np.float64)
                dlon = ((lon_vals - grid.lon_values() + 180.0) % 360.0) - 180.0
                if not np.allclose(dlon, 0.0, rtol=0.0, atol=1.0e-3):
                    raise ValueError(
                        f"regular_ll GRIB attrs longitude order/extent contradicts "
                        f"DataArray coordinate {name!r}"
                    )
            break


def infer_source_grid(obj) -> str | GaussianGrid | HealpixGrid | RegularLatLonGrid:
    """Infer the source grid from xarray GRIB attributes or dimension sizes.

    Inspects ``obj.attrs`` (or scans ``data_vars`` of an ``xarray.Dataset``) via
    :func:`infer_grid_from_attrs`. Only falls back to shape-based ``F<n>`` inference
    when no GRIB grid hints are present (:func:`has_grid_metadata` is ``False``),
    so malformed or unsupported GRIB metadata fails loudly rather than silently
    guessing a regular Gaussian grid.
    """
    if is_dataarray(obj):
        try:
            inferred = infer_grid_from_attrs(obj.attrs)
        except ValueError as exc:
            if has_grid_metadata(obj.attrs):
                raise
            try:
                return infer_grid_name_from_shape(
                    {str(k): int(v) for k, v in obj.sizes.items()},
                    tuple(str(d) for d in obj.dims),
                )
            except ValueError:
                raise exc
        if isinstance(inferred, RegularLatLonGrid):
            _verify_regular_ll_coords(obj, inferred)
        return inferred
    if is_dataset(obj):
        first_grid = None
        first_canon = None
        last_exc: ValueError | None = None
        for data_array in obj.data_vars.values():
            try:
                inferred = infer_source_grid(data_array)
            except ValueError as exc:
                if has_grid_metadata(data_array.attrs):
                    raise
                last_exc = exc
                continue
            canon = parse_grid(inferred) if isinstance(inferred, str) else inferred
            if first_grid is None:
                first_grid = inferred
                first_canon = canon
            elif canon != first_canon:
                raise ValueError(
                    f"Dataset variables have conflicting source grids: {first_canon!r} vs {canon!r}"
                )
        if first_grid is not None:
            return first_grid
        if has_grid_metadata(obj.attrs):
            return infer_grid_from_attrs(obj.attrs)
        if last_exc is not None:
            raise last_exc
    raise ValueError("source_grid is required when it cannot be inferred from GRIB attrs")


def resolve_source_grid(obj, source_grid=None):
    """Resolve an explicit or inferred source grid, preserving packed ``N*`` ``pl`` tables.

    Unlike octahedral ``O<n>`` grids whose row lengths are deterministic, classic
    reduced ``N<n>`` grids vary by IFS cycle and cannot be reconstructed from a bare
    ``"N320"`` string alone. When ``source_grid`` is an ``"N*"`` string, this helper
    recovers ``GRIB_pl`` from ``obj`` only when ``obj`` carries matching classic-reduced
    metadata for that exact ``N``; otherwise it honors the explicit ``source_grid``.
    """
    if isinstance(source_grid, _GRID_DESCRIPTOR_TYPES):
        return source_grid
    if source_grid is None:
        return infer_source_grid(obj)
    if isinstance(source_grid, Mapping):
        return parse_grid(source_grid)
    if not isinstance(source_grid, str):
        return parse_grid(source_grid)
    text = source_grid.strip()
    if text.upper().startswith("N"):
        n = _resolution_from_name(text)
        if n is not None:
            try:
                inferred = infer_source_grid(obj)
            except ValueError:
                inferred = None
            if (
                isinstance(inferred, GaussianGrid)
                and inferred.kind == "classic_reduced"
                and inferred.n == int(n)
            ):
                return inferred
    return parse_grid(text)


def resolve_target_grid(obj, target_grid):
    """Resolve a target grid, recovering classic reduced ``N*`` ``pl`` context when available.

    For ``"N*"`` string targets matching the source truncation, inspects both current
    ``GRIB_pl`` attributes and ``fullpos_source_GRIB_pl`` markers written by
    :func:`preserve_source_grid_attrs` (across both ``obj.attrs`` and ``Dataset``
    variable attributes) so round-trip transforms recover the original ``pl`` table.
    """
    if isinstance(target_grid, _GRID_DESCRIPTOR_TYPES):
        return target_grid
    if isinstance(target_grid, Mapping):
        return parse_grid(target_grid)
    if not isinstance(target_grid, str):
        return parse_grid(target_grid)
    text = target_grid.strip()
    if text.upper().startswith("N"):
        n = _resolution_from_name(text)
        if n is not None:
            for attrs in _iter_attrs_mappings(obj):
                grid = _classic_reduced_grid_from_current_attrs(attrs, n)
                if grid is not None:
                    return grid
            for attrs in _iter_attrs_mappings(obj):
                grid = _classic_reduced_grid_from_preserved_source_attrs(attrs, n)
                if grid is not None:
                    return grid
    return parse_grid(text)


def preserve_source_grid_attrs(attrs, source_grid: GaussianGrid) -> dict:
    """Stash classic reduced ``N*`` ``GRIB_pl`` geometry for round-trip ``target_grid='N*'`` calls.

    When ``source_grid.kind == "classic_reduced"``, records ``fullpos_source_GRIB_*``
    keys on a shallow copy of ``attrs`` so :func:`resolve_target_grid` can restore the
    original packed row lengths after intermediate transforms on regular or spectral grids.
    """
    out = dict(attrs)
    if source_grid.kind == "classic_reduced" and source_grid.pl is not None:
        out["fullpos_source_grid"] = source_grid.name
        out["fullpos_source_grid_kind"] = source_grid.kind
        out["fullpos_source_GRIB_N"] = source_grid.n
        out["fullpos_source_GRIB_gridType"] = "reduced_gg"
        out["fullpos_source_GRIB_numberOfPoints"] = source_grid.size
        out["fullpos_source_GRIB_pl"] = np.asarray(source_grid.pl, dtype=np.int64)
    return out


_STALE_GRIB_GRID_ATTRS: frozenset[str] = frozenset(
    {
        # Grid identity, section hash, and point counts
        "GRIB_gridType",
        "GRIB_gridDefinitionDescription",
        "GRIB_md5GridSection",
        "GRIB_numberOfPoints",
        "GRIB_Ni",
        "GRIB_Nj",
        "GRIB_Nx",
        "GRIB_Ny",
        # Gaussian / reduced Gaussian
        "GRIB_N",
        "GRIB_pl",
        "GRIB_PLPresent",
        # HEALPix
        "GRIB_Nside",
        "GRIB_nside",
        "GRIB_orderingConvention",
        "GRIB_ordering",
        "GRIB_gridPointPosition",
        # Spatial bounds, increments, and scanning flags
        "GRIB_latitudeOfFirstGridPointInDegrees",
        "GRIB_latitudeOfLastGridPointInDegrees",
        "GRIB_longitudeOfFirstGridPointInDegrees",
        "GRIB_longitudeOfLastGridPointInDegrees",
        "GRIB_iDirectionIncrementInDegrees",
        "GRIB_jDirectionIncrementInDegrees",
        "GRIB_iScansNegatively",
        "GRIB_jScansPositively",
        "GRIB_jPointsAreConsecutive",
        "GRIB_alternativeRowScanning",
        "GRIB_scanningMode",
        "GRIB_uvRelativeToGrid",
        # Rotated / stretched / map-projection parameters
        "GRIB_latitudeOfSouthernPoleInDegrees",
        "GRIB_longitudeOfSouthernPoleInDegrees",
        "GRIB_angleOfRotationInDegrees",
        "GRIB_LaDInDegrees",
        "GRIB_LoVInDegrees",
        "GRIB_Latin1InDegrees",
        "GRIB_Latin2InDegrees",
        "GRIB_DxInMetres",
        "GRIB_DyInMetres",
        "GRIB_DiInMetres",
        "GRIB_DjInMetres",
        "GRIB_orientationOfTheGridInDegrees",
        "GRIB_orientationOfGridInDegrees",
        "GRIB_projectionCentreFlag",
        "GRIB_southPoleOnPlane",
        "GRIB_standardParallelInDegrees",
        "GRIB_centralLongitudeInDegrees",
        "GRIB_LapInDegrees",
        "GRIB_LopInDegrees",
        "GRIB_NrInRadiusOfEarth",
        "GRIB_XpInGridLengths",
        "GRIB_YpInGridLengths",
        "GRIB_Xo",
        "GRIB_Yo",
        "GRIB_dx",
        "GRIB_dy",
        "GRIB_stretchingFactor",
        "GRIB_latitudeOfStretchingPoleInDegrees",
        "GRIB_longitudeOfStretchingPoleInDegrees",
        # Spectral / unstructured / extended Section 3 descriptors
        "GRIB_J",
        "GRIB_K",
        "GRIB_M",
        "GRIB_pentagonalResolutionParameterJ",
        "GRIB_pentagonalResolutionParameterK",
        "GRIB_pentagonalResolutionParameterM",
        "GRIB_uuidOfHGrid",
        "GRIB_numberOfGridUsed",
        "GRIB_numberOfGridInReference",
        # FullPos target-grid markers from an earlier regrid step
        "fullpos_projection",
        "fullpos_sweep_axis",
        "fullpos_cubed_sphere_n",
        "fullpos_cubed_sphere_layout",
        "fullpos_grid_kind",
        # CF-1.8 / GDAL / rioxarray horizontal CRS references
        "grid_mapping",
        "crs_wkt",
        "spatial_ref",
    }
)


def clear_grid_grib_attrs(attrs) -> dict:
    """Return a shallow copy of ``attrs`` with source-grid horizontal GRIB/CRS geometry removed.

    Non-grid GRIB metadata (parameter identity, ``GRIB_missingValue``, vertical
    ``GRIB_pv``/``GRIB_NV``, timestamps, centre codes, non-grid CF attributes, and
    ``fullpos_source_*`` context) is preserved intact so downstream writers such as
    ``gribx.to_grib`` never inherit stale Section 3 bounds, dimensions, or CF-1.8
    ``grid_mapping`` references after horizontal regridding.
    """
    return {k: v for k, v in attrs.items() if k not in _STALE_GRIB_GRID_ATTRS}


_VAR_IDENTITY_GRIB_ATTRS: frozenset[str] = frozenset(
    {
        "GRIB_shortName",
        "GRIB_paramId",
        "GRIB_units",
        "GRIB_cfName",
        "GRIB_cfVarName",
        "GRIB_name",
    }
)

_DERIVED_VAR_ATTRS: frozenset[str] = _VAR_IDENTITY_GRIB_ATTRS | frozenset(
    {
        "units",
        "standard_name",
        "long_name",
    }
)


def clear_var_grib_attrs(attrs: Mapping[str, Any]) -> dict[str, Any]:
    """Return a shallow copy of ``attrs`` with variable-specific GRIB parameter identity removed."""
    return {k: v for k, v in attrs.items() if k not in _VAR_IDENTITY_GRIB_ATTRS}


def update_target_grid_attrs(attrs, target_grid) -> dict:
    """Strip stale source-grid GRIB/CRS geometry and attach ``target_grid`` metadata.

    Delegates stale-key pruning to :func:`clear_grid_grib_attrs`, then writes
    ``target_grid.to_grib_attrs()`` for structured/HEALPix/cubed-sphere grids or
    ``GRIB_numberOfPoints`` + ``fullpos_grid_kind`` for unstructured/curvilinear meshes.
    """
    out = clear_grid_grib_attrs(attrs)
    if isinstance(
        target_grid,
        (GaussianGrid, RegularLatLonGrid, HealpixGrid, ProjectedGrid, CubedSphereGrid),
    ):
        out.update(target_grid.to_grib_attrs())
    elif isinstance(target_grid, UnstructuredGrid):
        out["GRIB_numberOfPoints"] = int(target_grid.npoints)
        out["fullpos_grid_kind"] = "unstructured"
    elif isinstance(target_grid, CurvilinearGrid):
        out["GRIB_numberOfPoints"] = int(target_grid.npoints)
        out["fullpos_grid_kind"] = "curvilinear"
    return out


_CRS_PRESERVE_KEYS: tuple[str, ...] = ("grid_mapping", "crs_wkt", "spatial_ref")


def _preserve_crs_attrs(src_attrs, dst_attrs: dict) -> dict:
    for key in _CRS_PRESERVE_KEYS:
        if key in src_attrs:
            dst_attrs[key] = src_attrs[key]
    return dst_attrs


def update_cropped_grid_attrs(
    attrs,
    *,
    grid_kind: str,
    lats=None,
    lons=None,
    pl=None,
    grid=None,
    keep_crs: bool = False,
) -> dict:
    """Update GRIB2 Section 3 and CF metadata cleanly after ``crop_area``.

    Clears stale uncropped Section 3 hashes/dimensions while updating point
    counts, ``Ni``/``Nj``/``Nx``/``Ny``, ``pl``, and bounding corner degrees for
    compatibility with ``gribx>=0.6.0``.
    """
    out = clear_grid_grib_attrs(attrs)
    if keep_crs:
        _preserve_crs_attrs(attrs, out)

    if grid_kind in {"regular_ll", "regular_gg", "irregular_ll"}:
        assert lats is not None and lons is not None
        lat_arr = np.asarray(lats, dtype=np.float64).reshape(-1)
        lon_arr = np.asarray(lons, dtype=np.float64).reshape(-1)
        nlat = int(lat_arr.size)
        nlon = int(lon_arr.size)
        out["GRIB_gridType"] = grid_kind
        out["GRIB_Ni"] = nlon
        out["GRIB_Nx"] = nlon
        out["GRIB_Nj"] = nlat
        out["GRIB_Ny"] = nlat
        out["GRIB_numberOfPoints"] = nlat * nlon
        out["GRIB_latitudeOfFirstGridPointInDegrees"] = float(lat_arr[0])
        out["GRIB_latitudeOfLastGridPointInDegrees"] = float(lat_arr[-1])
        out["GRIB_longitudeOfFirstGridPointInDegrees"] = _normalize_grib_lon(float(lon_arr[0]))
        out["GRIB_longitudeOfLastGridPointInDegrees"] = _normalize_grib_lon(float(lon_arr[-1]))
        out["GRIB_iScansNegatively"] = (
            1
            if (grid_kind == "irregular_ll" and nlon > 1 and float(lon_arr[-1]) < float(lon_arr[0]))
            else 0
        )
        out["GRIB_jScansPositively"] = 1 if (nlat > 1 and float(lat_arr[-1]) > float(lat_arr[0])) else 0
        if grid_kind == "regular_ll":
            if nlon > 1:
                out["GRIB_iDirectionIncrementInDegrees"] = float(abs(lon_arr[1] - lon_arr[0]))
            if nlat > 1:
                out["GRIB_jDirectionIncrementInDegrees"] = float(abs(lat_arr[1] - lat_arr[0]))
        elif grid_kind == "regular_gg":
            if nlon > 1:
                out["GRIB_iDirectionIncrementInDegrees"] = float(abs(lon_arr[1] - lon_arr[0]))
            n_val = (
                int(grid.n)
                if isinstance(grid, GaussianGrid)
                else (_int_attr(attrs, "GRIB_N", "N") or (nlat // 2))
            )
            if n_val > 0:
                out["GRIB_N"] = n_val
            if nlon <= 1 and n_val > 0:
                out["GRIB_iDirectionIncrementInDegrees"] = float(360.0 / (4 * n_val))
        return out

    if grid_kind == "reduced_gg":
        assert lats is not None and lons is not None and pl is not None
        pl_arr = np.asarray(pl, dtype=np.int64).reshape(-1)
        lat_arr = np.asarray(lats, dtype=np.float64).reshape(-1)
        lon_arr = np.asarray(lons, dtype=np.float64).reshape(-1)
        nlat = int(pl_arr.size)
        npts = int(pl_arr.sum())
        out["GRIB_gridType"] = "reduced_gg"
        rgg_n: int | None = (
            int(grid.n) if isinstance(grid, GaussianGrid) else _int_attr(attrs, "GRIB_N", "N")
        )
        if rgg_n is not None and rgg_n > 0:
            out["GRIB_N"] = rgg_n
        out["GRIB_pl"] = pl_arr
        out["GRIB_PLPresent"] = 1
        out["GRIB_Nj"] = nlat
        out["GRIB_Ny"] = nlat
        out["GRIB_numberOfPoints"] = npts
        out["GRIB_latitudeOfFirstGridPointInDegrees"] = float(lat_arr[0])
        out["GRIB_latitudeOfLastGridPointInDegrees"] = float(lat_arr[-1])
        out["GRIB_longitudeOfFirstGridPointInDegrees"] = _normalize_grib_lon(float(lon_arr[0]))
        out["GRIB_longitudeOfLastGridPointInDegrees"] = _normalize_grib_lon(float(lon_arr[-1]))
        out["GRIB_iScansNegatively"] = 0
        out["GRIB_jScansPositively"] = 1 if (lat_arr.size > 1 and float(lat_arr[-1]) > float(lat_arr[0])) else 0
        return out

    if grid_kind == "projected":
        if isinstance(grid, ProjectedGrid):
            out.update(grid.to_grib_attrs())
        if lats is not None and lons is not None and (
            not isinstance(grid, ProjectedGrid) or grid.projection != "rotated_latlon"
        ):
            lat_2d: np.ndarray = np.asarray(lats, dtype=np.float64)
            lon_2d: np.ndarray = np.asarray(lons, dtype=np.float64)
            ny, nx = int(lat_2d.shape[0]), int(lat_2d.shape[1])
            out["GRIB_Ni"] = nx
            out["GRIB_Nx"] = nx
            out["GRIB_Nj"] = ny
            out["GRIB_Ny"] = ny
            out["GRIB_numberOfPoints"] = ny * nx
            out["GRIB_latitudeOfFirstGridPointInDegrees"] = float(lat_2d[0, 0])
            out["GRIB_longitudeOfFirstGridPointInDegrees"] = _normalize_grib_lon(float(lon_2d[0, 0]))
            out["GRIB_latitudeOfLastGridPointInDegrees"] = float(lat_2d[-1, -1])
            out["GRIB_longitudeOfLastGridPointInDegrees"] = _normalize_grib_lon(float(lon_2d[-1, -1]))
        return out

    if grid_kind == "curvilinear":
        assert lats is not None and lons is not None
        lat_curv: np.ndarray = np.asarray(lats, dtype=np.float64)
        lon_curv: np.ndarray = np.asarray(lons, dtype=np.float64)
        ny, nx = int(lat_curv.shape[0]), int(lat_curv.shape[1])
        out["GRIB_Ni"] = nx
        out["GRIB_Nx"] = nx
        out["GRIB_Nj"] = ny
        out["GRIB_Ny"] = ny
        out["GRIB_numberOfPoints"] = ny * nx
        out["GRIB_latitudeOfFirstGridPointInDegrees"] = float(lat_curv[0, 0])
        out["GRIB_longitudeOfFirstGridPointInDegrees"] = _normalize_grib_lon(float(lon_curv[0, 0]))
        out["GRIB_latitudeOfLastGridPointInDegrees"] = float(lat_curv[-1, -1])
        out["GRIB_longitudeOfLastGridPointInDegrees"] = _normalize_grib_lon(float(lon_curv[-1, -1]))
        out["fullpos_grid_kind"] = "curvilinear"
        return out

    # Unstructured / packed cutout (including cropped HEALPix and mode="packed")
    assert lats is not None
    npts = int(np.asarray(lats).size)
    src_gtype = attrs.get("GRIB_gridType")
    if src_gtype in {"unstructured_grid", "triangular_grid", "irregular_latlon"}:
        out["GRIB_gridType"] = src_gtype
    out["GRIB_numberOfPoints"] = npts
    out["fullpos_grid_kind"] = "unstructured"
    return out


def update_shifted_longitude_attrs(
    attrs,
    *,
    grid_kind: str,
    lons=None,
    grid=None,
    keep_crs: bool = True,
) -> dict:
    """Update GRIB2 longitude endpoints and clear stale Section 3 MD5 after ``shift_longitude``.

    Always removes ``GRIB_md5GridSection`` (invalidated by zonal roll), optionally
    strips CF-1.8 CRS attributes when ``keep_crs=False``, updates first/last longitude
    degrees in ``[0, 360)``, and normalizes ``GRIB_iScansNegatively = 0`` on regular
    and Gaussian grids.
    """
    out = dict(attrs)
    out.pop("GRIB_md5GridSection", None)
    if not keep_crs:
        for key in _CRS_PRESERVE_KEYS:
            out.pop(key, None)

    if isinstance(grid, (GaussianGrid, RegularLatLonGrid, HealpixGrid, ProjectedGrid)):
        # Preserve existing GRIB metadata while updating shifted longitude bounds
        for k, v in grid.to_grib_attrs().items():
            out.setdefault(k, v)

    if lons is not None and grid_kind in {
        "regular_ll",
        "irregular_ll",
        "regular_gg",
        "reduced_gg",
        "curvilinear",
        "projected",
    }:
        lon_arr = np.asarray(lons, dtype=np.float64).reshape(-1)
        if lon_arr.size > 0:
            out["GRIB_longitudeOfFirstGridPointInDegrees"] = _normalize_grib_lon(float(lon_arr[0]))
            out["GRIB_longitudeOfLastGridPointInDegrees"] = _normalize_grib_lon(float(lon_arr[-1]))
        if grid_kind in {"regular_ll", "irregular_ll", "regular_gg", "reduced_gg"}:
            out["GRIB_iScansNegatively"] = 0
    return out


def has_grid_metadata(attrs) -> bool:
    """Return ``True`` if ``attrs`` carries any GRIB grid-type, resolution, or ``pl`` hint.

    Used by :func:`infer_source_grid` to distinguish absent metadata (allowing shape
    fallback) from incomplete/unsupported GRIB metadata (which must raise).
    """
    keys = {
        "GRIB_gridType",
        "gridType",
        "GRIB_N",
        "N",
        "GRIB_Nside",
        "Nside",
        "GRIB_orderingConvention",
        "orderingConvention",
        "GRIB_pl",
        "pl",
        "GRIB_numberOfPoints",
        "numberOfPoints",
    }
    return any(key in attrs for key in keys)


def append_history(attrs, entry: str) -> dict:
    """Prepend a CDO-style timestamped ``history`` line while preserving prior provenance.

    Uses ``"%a %b %d %H:%M:%S %Y: <entry>"`` prepended newest-first with ``\\n``
    separation so CF/NetCDF provenance inspection surfaces the latest transform first.
    """
    out = dict(attrs)
    timestamp = datetime.now().strftime("%a %b %d %H:%M:%S %Y")
    line = f"{timestamp}: {entry}"
    previous = out.get("history")
    out["history"] = f"{line}\n{previous}" if previous else line
    return out


def _build_wrapped_attrs(
    base_attrs: Mapping[str, Any] | None,
    *,
    keep_attrs: bool = True,
    attrs: Mapping[str, Any] | None = None,
    target_grid: Any = None,
    history_entry: str | None = None,
    drop_attrs: Iterable[str] | None = None,
) -> dict[str, Any]:
    if not keep_attrs:
        return {}
    out: dict[str, Any] = dict(base_attrs) if base_attrs else {}
    if drop_attrs:
        drop_set = set(drop_attrs)
        out = {k: v for k, v in out.items() if k not in drop_set}
    if target_grid is not None:
        out = update_target_grid_attrs(out, target_grid)
    if attrs:
        out.update(attrs)
    if history_entry:
        out = append_history(out, history_entry)
    return out


def wrap_xarray_dataarray(
    values: Any,
    *,
    dims: Sequence[str] | None = None,
    coords: Mapping[str, Any] | None = None,
    template: Any = None,
    drop_dims: Sequence[str] = (),
    base_attrs: Mapping[str, Any] | None = None,
    keep_attrs: bool = True,
    attrs: Mapping[str, Any] | None = None,
    name: str | None = None,
    target_grid: Any = None,
    history_entry: str | None = None,
    drop_attrs: Iterable[str] | None = None,
) -> xr.DataArray:
    """Wrap ``values`` in an ``xarray.DataArray`` with consistent metadata and provenance.

    Supports both ``template``-based wrapping (preserving compatible coordinates after
    ``drop_dims``) and explicit ``dims``/``coords``/``base_attrs`` wrapping. When
    ``keep_attrs=False``, returns a ``DataArray`` with empty ``attrs``.
    """
    if template is not None:
        drop_set = {str(d) for d in drop_dims}
        out_dims: tuple[str, ...] = (
            tuple(str(d) for d in template.dims if str(d) not in drop_set)
            if dims is None
            else tuple(str(d) for d in dims)
        )
        if coords is None:
            out_dim_set = set(out_dims)
            out_coords: dict[str, Any] | None = {
                str(coord_name): coord
                for coord_name, coord in template.coords.items()
                if {str(cd) for cd in coord.dims}.issubset(out_dim_set)
            }
        else:
            out_coords = dict(coords)
        eff_base_attrs: Mapping[str, Any] | None = (
            template.attrs if base_attrs is None else base_attrs
        )
        out_name = template.name if name is None else name
    else:
        if dims is None:
            raise ValueError("wrap_xarray_dataarray requires either 'template' or 'dims'")
        out_dims = tuple(str(d) for d in dims)
        out_coords = dict(coords) if coords is not None else None
        eff_base_attrs = base_attrs
        out_name = name

    out_attrs = _build_wrapped_attrs(
        eff_base_attrs,
        keep_attrs=keep_attrs,
        attrs=attrs,
        target_grid=target_grid,
        history_entry=history_entry,
        drop_attrs=drop_attrs,
    )
    xr_mod = import_xarray()
    return xr_mod.DataArray(
        values,
        dims=out_dims,
        coords=out_coords,
        attrs=out_attrs,
        name=out_name,
    )


def wrap_xarray_dataset(
    data_vars: Mapping[str, Any],
    *,
    coords: Mapping[str, Any] | None = None,
    base_attrs: Mapping[str, Any] | None = None,
    keep_attrs: bool = True,
    attrs: Mapping[str, Any] | None = None,
    target_grid: Any = None,
    history_entry: str | None = None,
    drop_attrs: Iterable[str] | None = None,
) -> xr.Dataset:
    """Wrap ``data_vars`` in an ``xarray.Dataset`` with consistent metadata and provenance.

    When ``keep_attrs=False``, returns a ``Dataset`` with empty dataset ``attrs``.
    """
    out_attrs = _build_wrapped_attrs(
        base_attrs,
        keep_attrs=keep_attrs,
        attrs=attrs,
        target_grid=target_grid,
        history_entry=history_entry,
        drop_attrs=drop_attrs,
    )
    xr_mod = import_xarray()
    return xr_mod.Dataset(
        data_vars,
        coords=coords,
        attrs=out_attrs,
    )


def format_regrid_history(
    *,
    source_grid,
    target_grid,
    method: str,
    ntrunc=None,
    chunk_size=64,
    variables=None,
) -> str:
    """Format a compact history string for regridding/filtering operations."""
    parts = [
        "fullpos regrid",
        f"source_grid={_grid_name(source_grid)}",
        f"target_grid={_grid_name(target_grid)}",
        f"method={method}",
        f"chunk_size={chunk_size}",
    ]
    if ntrunc is not None:
        parts.append(f"ntrunc={ntrunc}")
    if variables is not None:
        parts.append("variables=" + ",".join(str(v) for v in variables))
    return " ".join(parts)


def format_area_history(
    *,
    area: tuple[float, float, float, float],
    grid_label: str,
    mode: str | None = None,
    mask_outside: bool = False,
) -> str:
    """Format a compact history string for ``crop_area``."""
    n, w, s, e = area
    parts = [
        "fullpos crop_area",
        f"area=({n:g},{w:g},{s:g},{e:g})",
        f"grid={grid_label}",
    ]
    if mode is not None:
        parts.append(f"mode={mode}")
    if mask_outside:
        parts.append("mask_outside=True")
    return " ".join(parts)


def format_shift_longitude_history(
    *,
    target_west: float,
    grid_label: str,
) -> str:
    """Format a compact history string for ``shift_longitude``."""
    return f"fullpos shift_longitude west={target_west:g} grid={grid_label}"


def _resolution_from_name(name: str) -> int | None:
    text = str(name).strip().upper()
    if len(text) < 2:
        return None
    try:
        return int(text[1:])
    except ValueError:
        return None


def _classic_reduced_grid_from_current_attrs(attrs, n: int | None) -> GaussianGrid | None:
    if n is None:
        return None
    try:
        grid = infer_grid_from_attrs(attrs)
    except ValueError:
        return None
    if (
        isinstance(grid, GaussianGrid)
        and grid.kind == "classic_reduced"
        and grid.n == int(n)
    ):
        return grid
    return None


def _classic_reduced_grid_from_preserved_source_attrs(
    attrs,
    n: int | None,
) -> GaussianGrid | None:
    if n is None or not attrs:
        return None
    if attrs.get("fullpos_source_grid_kind") != "classic_reduced":
        return None
    source_n = attrs.get("fullpos_source_GRIB_N")
    source_pl = attrs.get("fullpos_source_GRIB_pl")
    if source_n is None or source_pl is None:
        return None
    source_n = int(np.asarray(source_n).reshape(-1)[0])
    if source_n != int(n):
        return None
    return classic_reduced_grid_from_pl(source_n, source_pl)
