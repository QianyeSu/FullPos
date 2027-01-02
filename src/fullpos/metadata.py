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

from ._xarray_compat import import_xarray, is_dataarray, is_dataset, is_xarray

if TYPE_CHECKING:
    import xarray as xr

    from ._grid_utils import is_grid_mapping_coord as is_grid_mapping_coord
    from .grids import (
        CurvilinearGrid,
        GaussianGrid,
        HealpixGrid,
        RegularLatLonGrid,
        UnstructuredGrid,
    )


_GRIDS_MOD: Any = None
_GRID_DESCRIPTOR_TYPES_CACHE: tuple[type, ...] | None = None


def _grids() -> Any:
    """Lazily import ``fullpos.grids`` only when horizontal grid metadata is used."""
    global _GRIDS_MOD
    if _GRIDS_MOD is None:
        from . import grids as grids_mod

        _GRIDS_MOD = grids_mod
    return _GRIDS_MOD


def _grid_descriptor_types() -> tuple[type, ...]:
    global _GRID_DESCRIPTOR_TYPES_CACHE
    if _GRID_DESCRIPTOR_TYPES_CACHE is None:
        g = _grids()
        _GRID_DESCRIPTOR_TYPES_CACHE = (
            g.GaussianGrid,
            g.HealpixGrid,
            g.RegularLatLonGrid,
            g.ProjectedGrid,
            g.UnstructuredGrid,
            g.CurvilinearGrid,
            g.CubedSphereGrid,
        )
    return _GRID_DESCRIPTOR_TYPES_CACHE


def __getattr__(name: str) -> Any:
    if name == "is_grid_mapping_coord":
        from ._grid_utils import is_grid_mapping_coord as fn

        globals()["is_grid_mapping_coord"] = fn
        return fn
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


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


_CF_LAT_UNITS: frozenset[str] = frozenset(
    {"degrees_north", "degree_north", "degree_n", "degrees_n", "degreen", "degreesn"}
)
_CF_LON_UNITS: frozenset[str] = frozenset(
    {"degrees_east", "degree_east", "degree_e", "degrees_e", "degreee", "degreese"}
)
_PROJECTED_AXIS_UNITS: frozenset[str] = frozenset(
    {"m", "km", "meter", "meters", "metre", "metres"}
)
_NON_GEO_STANDARD_NAMES: frozenset[str] = frozenset(
    {
        "projection_x_coordinate",
        "projection_y_coordinate",
        "grid_latitude",
        "grid_longitude",
    }
)


def _match_coord_role_in_mapping(
    mapping,
) -> tuple[list[tuple[str, object]], list[tuple[str, object]]]:
    """Classify 1D/2D geographic variables in ``mapping`` into prioritized lat/lon candidates.

    Projected/rotated axes (``projection_x_coordinate``, ``projection_y_coordinate``,
    ``grid_latitude``, ``grid_longitude``, or ``axis="X"/"Y"`` with metric units) are
    intentionally excluded so 2D auxiliary geographic ``latitude``/``longitude`` coordinates
    take precedence. Auto-inferring a :class:`~fullpos.grids.ProjectedGrid` solely from CF
    ``grid_mapping`` + 1D projected ``x``/``y`` axes is out of scope; pass an explicit
    :class:`~fullpos.grids.ProjectedGrid` or attach 2D geographic coordinates.
    """
    cf_lat: list[tuple[str, object]] = []
    cf_lon: list[tuple[str, object]] = []
    name_lat: list[tuple[str, object]] = []
    name_lon: list[tuple[str, object]] = []
    axis_lat: list[tuple[str, object]] = []
    axis_lon: list[tuple[str, object]] = []

    for raw_name, var in mapping.items():
        ndim = getattr(var, "ndim", 0)
        if ndim not in (1, 2):
            continue
        name = str(raw_name)
        name_lower = name.lower()
        attrs = getattr(var, "attrs", None) or {}
        std_name = str(attrs.get("standard_name", "")).strip().lower()
        units = str(attrs.get("units", "")).strip().lower()
        axis = str(attrs.get("axis", "")).strip().upper()

        if std_name == "latitude" or units in _CF_LAT_UNITS:
            cf_lat.append((name, var))
            continue
        if std_name == "longitude" or units in _CF_LON_UNITS:
            cf_lon.append((name, var))
            continue

        if std_name in _NON_GEO_STANDARD_NAMES or std_name.startswith("projection_"):
            continue

        if name_lower in {"latitude", "lat"}:
            name_lat.append((name, var))
            continue
        if name_lower in {"longitude", "lon"}:
            name_lon.append((name, var))
            continue

        if units not in _PROJECTED_AXIS_UNITS:
            if axis == "Y":
                axis_lat.append((name, var))
            elif axis == "X":
                axis_lon.append((name, var))

    lat_candidates = cf_lat or name_lat or axis_lat
    lon_candidates = cf_lon or name_lon or axis_lon
    return lat_candidates, lon_candidates


def _locate_via_cf_accessor(obj) -> tuple[object, object] | None:
    """Optional lazy fallback to ``cf_xarray`` only when already installed."""
    try:
        import cf_xarray  # noqa: F401
    except ImportError:
        return None
    cf = getattr(obj, "cf", None)
    if cf is None:
        return None
    try:
        coords_map = cf.coordinates
    except Exception:
        return None
    lat_names = [
        str(n)
        for n in coords_map.get("latitude", ())
        if getattr(obj[n], "ndim", 0) in (1, 2)
    ]
    lon_names = [
        str(n)
        for n in coords_map.get("longitude", ())
        if getattr(obj[n], "ndim", 0) in (1, 2)
    ]
    if not lat_names and not lon_names:
        return None
    if len(lat_names) > 1:
        raise ValueError(
            f"ambiguous latitude coordinates found via cf_xarray: {lat_names}; "
            "pass source_grid or target_grid explicitly"
        )
    if len(lon_names) > 1:
        raise ValueError(
            f"ambiguous longitude coordinates found via cf_xarray: {lon_names}; "
            "pass source_grid or target_grid explicitly"
        )
    if not lat_names or not lon_names:
        return None
    return obj[lat_names[0]], obj[lon_names[0]]


def _mapping_has_projected_cf_coords(mapping) -> bool:
    for var in mapping.values():
        attrs = getattr(var, "attrs", None) or {}
        if "grid_mapping_name" in attrs:
            return True
        if getattr(var, "ndim", 0) not in (1, 2):
            continue
        std_name = str(attrs.get("standard_name", "")).strip().lower()
        units = str(attrs.get("units", "")).strip().lower()
        axis = str(attrs.get("axis", "")).strip().upper()
        if std_name in _NON_GEO_STANDARD_NAMES or std_name.startswith("projection_"):
            return True
        if axis in {"X", "Y"} and units in _PROJECTED_AXIS_UNITS:
            return True
    return False


def _has_projected_cf_coords(obj) -> bool:
    attrs = getattr(obj, "attrs", None) or {}
    if "grid_mapping" in attrs or "grid_mapping_name" in attrs:
        return True
    coords = getattr(obj, "coords", None)
    if coords and _mapping_has_projected_cf_coords(coords):
        return True
    if is_dataset(obj):
        for var in obj.data_vars.values():
            v_attrs = getattr(var, "attrs", None) or {}
            if "grid_mapping" in v_attrs or "grid_mapping_name" in v_attrs:
                return True
        if _mapping_has_projected_cf_coords(obj.data_vars):
            return True
    return False


def _locate_horiz_coords(obj) -> tuple[object, object] | None:
    """Locate a unique ``(lat_coord, lon_coord)`` pair on an xarray DataArray or Dataset.

    Returns ``None`` when no horizontal coordinate arrays are present at all (allowing
    shape-only fallback for bare coordinate-less objects). Raises ``ValueError`` when
    multiple ambiguous latitude/longitude coordinates exist, only one geographic axis is
    found, or only projected CF ``x``/``y`` / ``grid_mapping`` coordinates exist without
    2D geographic latitude/longitude coordinates (projected CF ``grid_mapping`` auto-parsing
    into :class:`~fullpos.grids.ProjectedGrid` is an explicit scope boundary).
    """
    coords = getattr(obj, "coords", None)
    lat_cands: list[tuple[str, object]] = []
    lon_cands: list[tuple[str, object]] = []
    if coords:
        lat_cands, lon_cands = _match_coord_role_in_mapping(coords)

    if is_dataset(obj) and (not lat_cands or not lon_cands):
        dv_lat, dv_lon = _match_coord_role_in_mapping(obj.data_vars)
        if not lat_cands:
            lat_cands = dv_lat
        if not lon_cands:
            lon_cands = dv_lon

    if not lat_cands and not lon_cands:
        cf_pair = _locate_via_cf_accessor(obj)
        if cf_pair is not None:
            return cf_pair
        if _has_projected_cf_coords(obj):
            raise ValueError(
                "projected CF coordinates / grid_mapping without 2D geographic "
                "latitude/longitude coordinates cannot be auto-inferred into a "
                "ProjectedGrid; pass an explicit ProjectedGrid (e.g. lambert_grid, "
                "mercator_grid, polar_stereographic_grid, rotated_latlon_grid, "
                "laea_grid, albers_grid, or space_view_grid) or attach 2D geographic "
                "latitude/longitude coordinates"
            )
        return None

    if len(lat_cands) > 1:
        names = [n for n, _ in lat_cands]
        raise ValueError(
            f"ambiguous latitude coordinates found: {names}; "
            "pass source_grid or target_grid explicitly"
        )
    if len(lon_cands) > 1:
        names = [n for n, _ in lon_cands]
        raise ValueError(
            f"ambiguous longitude coordinates found: {names}; "
            "pass source_grid or target_grid explicitly"
        )
    if not lat_cands or not lon_cands:
        missing = "latitude" if not lat_cands else "longitude"
        raise ValueError(
            f"missing {missing} coordinate; pass source_grid or target_grid explicitly"
        )
    return lat_cands[0][1], lon_cands[0][1]


def _is_uniform_1d(vals: np.ndarray, diffs: np.ndarray) -> bool:
    if vals.size < 2:
        return False
    step = float((vals[-1] - vals[0]) / (vals.size - 1))
    if not np.allclose(diffs, step, rtol=1.0e-3, atol=1.0e-5):
        return False
    expected = vals[0] + np.arange(vals.size, dtype=np.float64) * step
    max_drift = max(1.0e-4, 1.0e-2 * abs(step))
    return bool(np.allclose(vals, expected, rtol=0.0, atol=max_drift))


def _classify_coord_pair(
    lat_coord,
    lon_coord,
) -> GaussianGrid | RegularLatLonGrid | CurvilinearGrid | UnstructuredGrid:
    """Classify a located ``(lat_coord, lon_coord)`` pair into a FullPos grid descriptor."""
    lat_ndim = int(getattr(lat_coord, "ndim", 0))
    lon_ndim = int(getattr(lon_coord, "ndim", 0))
    if lat_ndim != lon_ndim:
        raise ValueError(
            f"latitude ({lat_ndim}D) and longitude ({lon_ndim}D) coordinates must have "
            "matching dimensionality"
        )

    lat_dims = tuple(str(d) for d in getattr(lat_coord, "dims", ()))
    lon_dims = tuple(str(d) for d in getattr(lon_coord, "dims", ()))

    g = _grids()

    if lat_ndim == 2:
        if lat_dims != lon_dims:
            if set(lat_dims) == set(lon_dims) and hasattr(lon_coord, "transpose"):
                lon_coord = lon_coord.transpose(*lat_dims)
            else:
                raise ValueError(
                    f"2D latitude dims {lat_dims} and longitude dims {lon_dims} must match"
                )
        lats_2d = np.asarray(lat_coord.values, dtype=np.float64)
        lons_2d = np.asarray(lon_coord.values, dtype=np.float64)
        if lats_2d.shape != lons_2d.shape:
            raise ValueError(
                f"2D latitude shape {lats_2d.shape} and longitude shape {lons_2d.shape} must match"
            )
        return g.curvilinear_grid(lats_2d, lons_2d)

    if lat_ndim != 1:
        raise ValueError(f"horizontal coordinates must be 1D or 2D, got {lat_ndim}D")

    lats = np.asarray(lat_coord.values, dtype=np.float64).reshape(-1)
    lons = np.asarray(lon_coord.values, dtype=np.float64).reshape(-1)

    if lat_dims == lon_dims:
        if lats.size != lons.size:
            raise ValueError(
                f"unstructured latitude size {lats.size} and longitude size {lons.size} must match"
            )
        return g.unstructured_grid(lats, lons)

    nlat = int(lats.size)
    nlon = int(lons.size)
    if nlat < 2 or nlon < 2:
        raise ValueError(
            "1D latitude and longitude coordinates must each have at least 2 points"
        )
    if not (np.all(np.isfinite(lats)) and np.all(np.isfinite(lons))):
        raise ValueError("1D latitude and longitude coordinates must be finite")
    if np.any(lats < -90.0) or np.any(lats > 90.0):
        raise ValueError("1D latitude coordinates must lie in [-90, 90] degrees")

    dlat = np.diff(lats)
    dlon = np.diff(lons)
    if not (np.all(dlat > 0.0) or np.all(dlat < 0.0)):
        raise ValueError("1D latitude coordinates must be strictly monotonic")
    if not (np.all(dlon > 0.0) or np.all(dlon < 0.0)):
        raise ValueError("1D longitude coordinates must be strictly monotonic")

    if nlat % 2 == 0 and nlon == 2 * nlat:
        gauss_tol = min(1.0e-3, 0.05 * (180.0 / nlat))
        expected_gauss_lats = g.gaussian_latitudes(nlat)
        expected_gauss_lons = g.regular_longitudes(nlon)
        if np.allclose(
            lats, expected_gauss_lats, rtol=0.0, atol=gauss_tol
        ) and np.allclose(lons, expected_gauss_lons, rtol=0.0, atol=gauss_tol):
            parsed_gauss = g.parse_grid(f"F{nlat // 2}")
            assert isinstance(parsed_gauss, g.GaussianGrid)
            return parsed_gauss

    if _is_uniform_1d(lats, dlat) and _is_uniform_1d(lons, dlon):
        return g.regular_latlon_grid(latitudes=lats, longitudes=lons)

    return g.irregular_latlon_grid(lats, lons)


_COORD_DEFINED_GRID_TYPES: frozenset[str] = frozenset(
    {
        "irregular_ll",
        "irregular_latlon",
        "unstructured_grid",
        "triangular_grid",
    }
)

_COORD_DEFINED_GRID_KINDS: frozenset[str] = frozenset(
    {
        "unstructured",
        "curvilinear",
    }
)

_POINT_COUNT_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "GRIB_numberOfPoints",
        "numberOfPoints",
    }
)

_SELF_DESCRIBING_GRIB_KEYS: frozenset[str] = frozenset(
    {
        "GRIB_N",
        "N",
        "GRIB_Nside",
        "Nside",
        "GRIB_orderingConvention",
        "orderingConvention",
        "GRIB_pl",
        "pl",
    }
)

_GRID_METADATA_KEYS: frozenset[str] = (
    frozenset({"GRIB_gridType", "gridType"})
    | _SELF_DESCRIBING_GRIB_KEYS
    | _POINT_COUNT_METADATA_KEYS
)


def _allows_coord_fallback(attrs: Mapping[str, Any] | None) -> bool:
    """Return ``True`` when ``attrs`` describes a coordinate-defined grid eligible for coordinate fallback."""
    if not attrs:
        return False
    if any(key in attrs for key in _SELF_DESCRIBING_GRIB_KEYS):
        return False
    g = _grids()
    grid_type = g._string_attr(attrs, "GRIB_gridType", "gridType")
    grid_kind = g._string_attr(attrs, "fullpos_grid_kind")
    if grid_kind and grid_kind not in _COORD_DEFINED_GRID_KINDS:
        return False
    if grid_type:
        return grid_type in _COORD_DEFINED_GRID_TYPES
    if grid_kind in _COORD_DEFINED_GRID_KINDS:
        return True
    present_grid_keys = {key for key in _GRID_METADATA_KEYS if key in attrs}
    return bool(present_grid_keys) and present_grid_keys <= _POINT_COUNT_METADATA_KEYS


def _validate_coord_fallback_grid(
    grid: GaussianGrid | RegularLatLonGrid | CurvilinearGrid | UnstructuredGrid,
    attrs: Mapping[str, Any],
) -> None:
    """Validate that a coordinate-inferred grid matches declared coordinate-defined metadata."""
    g = _grids()
    declared_npts = g._int_attr(attrs, "GRIB_numberOfPoints", "numberOfPoints")
    if declared_npts is not None and int(grid.size) != int(declared_npts):
        raise ValueError(
            f"coordinate-inferred grid point count {int(grid.size)} contradicts "
            f"GRIB_numberOfPoints={declared_npts}"
        )

    declared_kind = g._string_attr(attrs, "fullpos_grid_kind")
    if declared_kind == "unstructured":
        if not isinstance(grid, g.UnstructuredGrid):
            raise ValueError(
                f"fullpos_grid_kind='unstructured' contradicts coordinate-inferred "
                f"grid type {type(grid).__name__}"
            )
    elif declared_kind == "curvilinear":
        if not isinstance(grid, g.CurvilinearGrid):
            raise ValueError(
                f"fullpos_grid_kind='curvilinear' contradicts coordinate-inferred "
                f"grid type {type(grid).__name__}"
            )
    elif declared_kind:
        raise ValueError(
            f"unsupported fullpos_grid_kind={declared_kind!r} for coordinate fallback"
        )

    declared_grid_type = g._string_attr(attrs, "GRIB_gridType", "gridType")
    if declared_grid_type == "irregular_ll":
        if not isinstance(grid, g.RegularLatLonGrid):
            raise ValueError(
                f"GRIB_gridType='irregular_ll' contradicts coordinate-inferred "
                f"grid type {type(grid).__name__}"
            )
    elif declared_grid_type == "irregular_latlon":
        if not isinstance(grid, (g.RegularLatLonGrid, g.UnstructuredGrid)):
            raise ValueError(
                f"GRIB_gridType='irregular_latlon' contradicts coordinate-inferred "
                f"grid type {type(grid).__name__}"
            )
    elif declared_grid_type in {"unstructured_grid", "triangular_grid"}:
        if not isinstance(grid, g.UnstructuredGrid):
            raise ValueError(
                f"GRIB_gridType={declared_grid_type!r} contradicts coordinate-inferred "
                f"grid type {type(grid).__name__}"
            )


def _infer_grid_from_coords(
    obj,
) -> GaussianGrid | RegularLatLonGrid | CurvilinearGrid | UnstructuredGrid | None:
    pair = _locate_horiz_coords(obj)
    if pair is None:
        return None
    return _classify_coord_pair(pair[0], pair[1])


def infer_source_grid(
    obj,
) -> (
    str
    | GaussianGrid
    | HealpixGrid
    | RegularLatLonGrid
    | CurvilinearGrid
    | UnstructuredGrid
):
    """Infer the source grid from xarray GRIB attributes, horizontal coordinates, or shape.

    Precedence (enforced strictly across both ``DataArray`` and ``Dataset``):
    1. WMO GRIB2-style attributes on variables/attrs via :func:`infer_grid_from_attrs`
       (failing loudly when :func:`has_grid_metadata` is ``True`` for self-describing
       or unsupported GRIB metadata; coordinate-defined metadata such as
       ``irregular_ll``, ``unstructured_grid``, ``triangular_grid``,
       ``fullpos_grid_kind`` in ``{"unstructured", "curvilinear"}``, or bare
       ``GRIB_numberOfPoints`` falls back to horizontal coordinates with consistency
       validation and never falls through to shape-only ``F<n>`` inference).
    2. Geographic horizontal coordinate arrays on variables and Dataset (``coords`` and
       ``data_vars``, via CF ``standard_name``/``units``/``axis``, common names
       ``latitude``/``lat``/``longitude``/``lon``, or optional ``cf_xarray`` fallback),
       classifying Gaussian ``F<n>``, regular/irregular lat-lon, curvilinear, and
       unstructured grids. Projected CF ``grid_mapping`` + 1D ``x``/``y`` axes without
       2D geographic coordinates are intentionally out of scope and raise ``ValueError``
       rather than falling back to shape-only ``F<n>``.
    3. Shape-only ``F<n>`` fallback via :func:`infer_grid_name_from_shape` only when no
       geographic horizontal coordinate arrays exist anywhere on the object.
    """
    g = _grids()
    if is_dataarray(obj):
        try:
            inferred = g.infer_grid_from_attrs(obj.attrs)
        except ValueError as exc:
            if has_grid_metadata(obj.attrs):
                if not _allows_coord_fallback(obj.attrs):
                    raise
                coord_grid = _infer_grid_from_coords(obj)
                if coord_grid is None:
                    raise
                _validate_coord_fallback_grid(coord_grid, obj.attrs)
                return coord_grid
            coord_grid = _infer_grid_from_coords(obj)
            if coord_grid is not None:
                return coord_grid
            try:
                return g.infer_grid_name_from_shape(
                    {str(k): int(v) for k, v in obj.sizes.items()},
                    tuple(str(d) for d in obj.dims),
                )
            except ValueError:
                raise exc from None
        if isinstance(inferred, g.RegularLatLonGrid):
            _verify_regular_ll_coords(obj, inferred)
        return inferred
    if is_dataset(obj):
        # Pass 1: GRIB2 metadata on data_vars and Dataset attrs.
        first_grib: (
            str
            | GaussianGrid
            | HealpixGrid
            | RegularLatLonGrid
            | CurvilinearGrid
            | UnstructuredGrid
            | None
        ) = None
        first_grib_canon = None
        for data_array in obj.data_vars.values():
            try:
                var_grib: (
                    str
                    | GaussianGrid
                    | HealpixGrid
                    | RegularLatLonGrid
                    | CurvilinearGrid
                    | UnstructuredGrid
                ) = g.infer_grid_from_attrs(data_array.attrs)
            except ValueError:
                if not has_grid_metadata(data_array.attrs):
                    continue
                if not _allows_coord_fallback(data_array.attrs):
                    raise
                var_coord = _infer_grid_from_coords(data_array)
                if var_coord is None:
                    var_coord = _infer_grid_from_coords(obj)
                if var_coord is None:
                    raise
                _validate_coord_fallback_grid(var_coord, data_array.attrs)
                var_grib = var_coord
            else:
                if isinstance(var_grib, g.RegularLatLonGrid):
                    _verify_regular_ll_coords(data_array, var_grib)
            canon = g.parse_grid(var_grib) if isinstance(var_grib, str) else var_grib
            if first_grib is None:
                first_grib = var_grib
                first_grib_canon = canon
            elif canon != first_grib_canon:
                raise ValueError(
                    f"Dataset variables have conflicting source grids: "
                    f"{first_grib_canon!r} vs {canon!r}"
                )
        if first_grib is not None:
            return first_grib
        if has_grid_metadata(obj.attrs):
            try:
                return g.infer_grid_from_attrs(obj.attrs)
            except ValueError:
                if not _allows_coord_fallback(obj.attrs):
                    raise
                ds_coord = _infer_grid_from_coords(obj)
                if ds_coord is None:
                    raise
                _validate_coord_fallback_grid(ds_coord, obj.attrs)
                return ds_coord

        # Pass 2: Geographic coordinate inference on data_vars and Dataset (coords + data_vars).
        first_coord: (
            GaussianGrid | RegularLatLonGrid | CurvilinearGrid | UnstructuredGrid | None
        ) = None
        last_exc: ValueError | None = None
        for data_array in obj.data_vars.values():
            try:
                var_coord = _infer_grid_from_coords(data_array)
            except ValueError as exc:
                last_exc = exc
                continue
            if var_coord is None:
                continue
            if first_coord is None:
                first_coord = var_coord
            elif var_coord != first_coord:
                raise ValueError(
                    f"Dataset variables have conflicting source grids: "
                    f"{first_coord!r} vs {var_coord!r}"
                )
        if first_coord is not None:
            return first_coord
        ds_coord = _infer_grid_from_coords(obj)
        if ds_coord is not None:
            return ds_coord

        # Pass 3: Shape-only F<n> fallback only when no geographic coords exist anywhere.
        first_shape: str | None = None
        first_shape_canon = None
        for data_array in obj.data_vars.values():
            try:
                var_shape = g.infer_grid_name_from_shape(
                    {str(k): int(v) for k, v in data_array.sizes.items()},
                    tuple(str(d) for d in data_array.dims),
                )
            except ValueError as exc:
                last_exc = exc
                continue
            canon = g.parse_grid(var_shape)
            if first_shape is None:
                first_shape = var_shape
                first_shape_canon = canon
            elif canon != first_shape_canon:
                raise ValueError(
                    f"Dataset variables have conflicting source grids: "
                    f"{first_shape_canon!r} vs {canon!r}"
                )
        if first_shape is not None:
            return first_shape
        if last_exc is not None:
            raise last_exc
        raise ValueError(
            "could not infer grid from Dataset: missing horizontal coordinates or GRIB metadata"
        )
    raise ValueError(
        "source_grid is required when it cannot be inferred from GRIB attrs"
    )


def resolve_source_grid(obj, source_grid=None):
    """Resolve an explicit or inferred source grid, preserving packed ``N*`` ``pl`` tables.

    Unlike octahedral ``O<n>`` grids whose row lengths are deterministic, classic
    reduced ``N<n>`` grids vary by IFS cycle and cannot be reconstructed from a bare
    ``"N320"`` string alone. When ``source_grid`` is an ``"N*"`` string, this helper
    recovers ``GRIB_pl`` from ``obj`` only when ``obj`` carries matching classic-reduced
    metadata for that exact ``N``; otherwise it honors the explicit ``source_grid``.
    """
    g = _grids()
    if isinstance(source_grid, _grid_descriptor_types()):
        return source_grid
    if source_grid is None:
        return infer_source_grid(obj)
    if is_xarray(source_grid):
        return g.parse_grid(source_grid)
    if isinstance(source_grid, Mapping):
        return g.parse_grid(source_grid)
    if not isinstance(source_grid, str):
        return g.parse_grid(source_grid)
    text = source_grid.strip()
    if text.upper().startswith("N"):
        n = _resolution_from_name(text)
        if n is not None:
            try:
                inferred = infer_source_grid(obj)
            except ValueError:
                inferred = None
            if (
                isinstance(inferred, g.GaussianGrid)
                and inferred.kind == "classic_reduced"
                and inferred.n == int(n)
            ):
                return inferred
    return g.parse_grid(text)


def resolve_target_grid(obj, target_grid):
    """Resolve a target grid, recovering classic reduced ``N*`` ``pl`` context when available.

    For ``"N*"`` string targets matching the source truncation, inspects both current
    ``GRIB_pl`` attributes and ``fullpos_source_GRIB_pl`` markers written by
    :func:`preserve_source_grid_attrs` (across both ``obj.attrs`` and ``Dataset``
    variable attributes) so round-trip transforms recover the original ``pl`` table.
    """
    g = _grids()
    if isinstance(target_grid, _grid_descriptor_types()):
        return target_grid
    if is_xarray(target_grid):
        return g.parse_grid(target_grid)
    if isinstance(target_grid, Mapping):
        return g.parse_grid(target_grid)
    if not isinstance(target_grid, str):
        return g.parse_grid(target_grid)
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
    return g.parse_grid(text)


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
    g = _grids()
    out = clear_grid_grib_attrs(attrs)
    if isinstance(
        target_grid,
        (
            g.GaussianGrid,
            g.RegularLatLonGrid,
            g.HealpixGrid,
            g.ProjectedGrid,
            g.CubedSphereGrid,
        ),
    ):
        out.update(target_grid.to_grib_attrs())
    elif isinstance(target_grid, g.UnstructuredGrid):
        out["GRIB_numberOfPoints"] = int(target_grid.npoints)
        out["fullpos_grid_kind"] = "unstructured"
    elif isinstance(target_grid, g.CurvilinearGrid):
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
    g = _grids()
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
        out["GRIB_longitudeOfFirstGridPointInDegrees"] = g._normalize_grib_lon(
            float(lon_arr[0])
        )
        out["GRIB_longitudeOfLastGridPointInDegrees"] = g._normalize_grib_lon(
            float(lon_arr[-1])
        )
        out["GRIB_iScansNegatively"] = (
            1
            if (
                grid_kind == "irregular_ll"
                and nlon > 1
                and float(lon_arr[-1]) < float(lon_arr[0])
            )
            else 0
        )
        out["GRIB_jScansPositively"] = (
            1 if (nlat > 1 and float(lat_arr[-1]) > float(lat_arr[0])) else 0
        )
        if grid_kind == "regular_ll":
            if nlon > 1:
                out["GRIB_iDirectionIncrementInDegrees"] = float(
                    abs(lon_arr[1] - lon_arr[0])
                )
            if nlat > 1:
                out["GRIB_jDirectionIncrementInDegrees"] = float(
                    abs(lat_arr[1] - lat_arr[0])
                )
        elif grid_kind == "regular_gg":
            if nlon > 1:
                out["GRIB_iDirectionIncrementInDegrees"] = float(
                    abs(lon_arr[1] - lon_arr[0])
                )
            n_val = (
                int(grid.n)
                if isinstance(grid, g.GaussianGrid)
                else (g._int_attr(attrs, "GRIB_N", "N") or (nlat // 2))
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
            int(grid.n)
            if isinstance(grid, g.GaussianGrid)
            else g._int_attr(attrs, "GRIB_N", "N")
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
        out["GRIB_longitudeOfFirstGridPointInDegrees"] = g._normalize_grib_lon(
            float(lon_arr[0])
        )
        out["GRIB_longitudeOfLastGridPointInDegrees"] = g._normalize_grib_lon(
            float(lon_arr[-1])
        )
        out["GRIB_iScansNegatively"] = 0
        out["GRIB_jScansPositively"] = (
            1 if (lat_arr.size > 1 and float(lat_arr[-1]) > float(lat_arr[0])) else 0
        )
        return out

    if grid_kind == "projected":
        if isinstance(grid, g.ProjectedGrid):
            out.update(grid.to_grib_attrs())
        if (
            lats is not None
            and lons is not None
            and (
                not isinstance(grid, g.ProjectedGrid)
                or grid.projection != "rotated_latlon"
            )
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
            out["GRIB_longitudeOfFirstGridPointInDegrees"] = g._normalize_grib_lon(
                float(lon_2d[0, 0])
            )
            out["GRIB_latitudeOfLastGridPointInDegrees"] = float(lat_2d[-1, -1])
            out["GRIB_longitudeOfLastGridPointInDegrees"] = g._normalize_grib_lon(
                float(lon_2d[-1, -1])
            )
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
        out["GRIB_longitudeOfFirstGridPointInDegrees"] = g._normalize_grib_lon(
            float(lon_curv[0, 0])
        )
        out["GRIB_latitudeOfLastGridPointInDegrees"] = float(lat_curv[-1, -1])
        out["GRIB_longitudeOfLastGridPointInDegrees"] = g._normalize_grib_lon(
            float(lon_curv[-1, -1])
        )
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
    g = _grids()
    out = dict(attrs)
    out.pop("GRIB_md5GridSection", None)
    if not keep_crs:
        for key in _CRS_PRESERVE_KEYS:
            out.pop(key, None)

    if isinstance(
        grid, (g.GaussianGrid, g.RegularLatLonGrid, g.HealpixGrid, g.ProjectedGrid)
    ):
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
            out["GRIB_longitudeOfFirstGridPointInDegrees"] = g._normalize_grib_lon(
                float(lon_arr[0])
            )
            out["GRIB_longitudeOfLastGridPointInDegrees"] = g._normalize_grib_lon(
                float(lon_arr[-1])
            )
        if grid_kind in {"regular_ll", "irregular_ll", "regular_gg", "reduced_gg"}:
            out["GRIB_iScansNegatively"] = 0
    return out


def has_grid_metadata(attrs) -> bool:
    """Return ``True`` if ``attrs`` carries any GRIB grid-type, resolution, or ``pl`` hint.

    Used by :func:`infer_source_grid` to distinguish absent metadata (allowing shape
    fallback) from incomplete/unsupported GRIB metadata (which must raise).
    """
    return any(key in attrs for key in _GRID_METADATA_KEYS)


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


def finalize_attrs(
    base_attrs: Mapping[str, Any] | None = None,
    *,
    keep_attrs: bool = True,
    updates: Mapping[str, Any] | None = None,
    target_grid: Any = None,
    history_entry: str | None = None,
    drop_attrs: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Finalize output xarray ``attrs`` with consistent ``keep_attrs`` semantics.

    Returns ``{}`` immediately when ``keep_attrs=False`` so callers never leak
    stale attributes, CF metadata, or ``history`` entries. When ``keep_attrs=True``,
    copies ``base_attrs``, optionally drops ``drop_attrs``, updates target-grid
    metadata, merges ``updates``, and prepends ``history_entry`` via
    :func:`append_history`.
    """
    if not keep_attrs:
        return {}
    out: dict[str, Any] = dict(base_attrs) if base_attrs else {}
    if drop_attrs:
        drop_set = set(drop_attrs)
        out = {k: v for k, v in out.items() if k not in drop_set}
    if target_grid is not None:
        out = update_target_grid_attrs(out, target_grid)
    if updates:
        out.update(updates)
    if history_entry:
        out = append_history(out, history_entry)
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
    return finalize_attrs(
        base_attrs,
        keep_attrs=keep_attrs,
        updates=attrs,
        target_grid=target_grid,
        history_entry=history_entry,
        drop_attrs=drop_attrs,
    )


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
            raise ValueError(
                "wrap_xarray_dataarray requires either 'template' or 'dims'"
            )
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
    from ._grid_utils import _grid_name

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


def _classic_reduced_grid_from_current_attrs(
    attrs, n: int | None
) -> GaussianGrid | None:
    if n is None:
        return None
    g = _grids()
    try:
        grid = g.infer_grid_from_attrs(attrs)
    except ValueError:
        return None
    if (
        isinstance(grid, g.GaussianGrid)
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
    return _grids().classic_reduced_grid_from_pl(source_n, source_pl)
