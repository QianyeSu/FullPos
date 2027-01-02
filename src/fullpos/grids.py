"""Horizontal grid descriptors, coordinate generators, and GRIB2/CF metadata adapters.

Covers all seven FullPos horizontal grid families:

1. :class:`GaussianGrid` — regular (``F<n>``), octahedral reduced (``O<n>``), and
   classic reduced (``N<n>`` with explicit ``pl``). North-to-south ``SUGAW`` latitudes
   with ``nlat = 2 * n`` rings and ``[0, 360)`` longitudes.
2. :class:`RegularLatLonGrid` — rectangular ``LL`` grids (default cell-centered
   north-to-south, or pole-inclusive when ``include_poles=True``).
3. :class:`HealpixGrid` — ECMWF equal-area ``H<nside>`` (ring) and ``HN<nside>``
   (power-of-2 nested) meshes with ``12 * nside^2`` pixels.
4. :class:`CubedSphereGrid` — 6-panel gnomonic ``C<n>`` meshes of shape ``(6, n, n)``
   with ``equiangular`` or ``equidistant`` panel spacing.
5. :class:`CurvilinearGrid` — 2D ``(ny, nx)`` spherical meshes (e.g. NEMO/ORCA) with
   optional zonal periodicity (``periodic_x``) and Arctic tripolar fold (``tripolar_north``).
6. :class:`ProjectedGrid` — regional map projections (LCC, Mercator, Polar Stereographic,
   Rotated Lat-Lon, LAEA) and geostationary ``space_view``.
7. :class:`UnstructuredGrid` — 1D point clouds or finite-element meshes with ``uint32``
   triangle, quad, or mixed CSR cell connectivity.

Internal coordinate tables are cached read-only via ``lru_cache``; public coordinate
methods always return writable copies.
"""

from __future__ import annotations

import json
import math
import re
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib import import_module
from typing import TYPE_CHECKING, Any

import numpy as np

from ._option_coercion import get_opt_float, get_opt_str
from ._xarray_compat import is_xarray
from .errors import FullposFallbackWarning, FullposGridError, _external_stacklevel

EARTH_RADIUS_ECMWF = 6_371_229.0


def _first_non_none(mapping: Mapping[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping:
            val = mapping[key]
            if val is not None:
                return val
    return None


def _get_opt_float(mapping: Mapping[str, Any], *keys: str) -> float | None:
    val = _first_non_none(mapping, *keys)
    return None if val is None else float(val)


def _get_float(
    mapping: Mapping[str, Any], *keys: str, default: float | None = None
) -> float:
    val = _first_non_none(mapping, *keys)
    if val is not None:
        return float(val)
    if default is not None:
        return float(default)
    raise ValueError(f"missing required numeric field (expected one of {keys!r})")


def _get_opt_int(mapping: Mapping[str, Any], *keys: str) -> int | None:
    val = _first_non_none(mapping, *keys)
    return None if val is None else int(val)


def _get_int(mapping: Mapping[str, Any], *keys: str, default: int | None = None) -> int:
    val = _first_non_none(mapping, *keys)
    if val is not None:
        return int(val)
    if default is not None:
        return int(default)
    raise ValueError(f"missing required integer field (expected one of {keys!r})")


def _normalize_grib_lon(lon: float) -> float:
    """Normalize a longitude in degrees to the WMO GRIB2 ``[0.0, 360.0)`` range."""
    norm = float(lon) % 360.0
    if norm == 360.0 or norm == 0.0:
        return 0.0
    return norm


@dataclass(frozen=True)
class GaussianGrid:
    """ECMWF global Gaussian grid descriptor (regular ``F<n>``, octahedral ``O<n>``, or classic ``N<n>``).

    Latitude rings are ordered north-to-south (``nlat = 2 * n``) at exact ``SUGAW``
    Gaussian quadrature nodes excluding the poles. For reduced grids (``is_reduced``),
    ``pl`` stores the symmetric north-to-south per-ring longitude counts (length ``2 * n``),
    and ``work_nlon = max(pl)``; for regular grids, ``pl is None`` and ``work_nlon = 4 * n``.
    """

    name: str
    n: int
    kind: str
    nlat: int
    work_nlon: int
    pl: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        total = self.nlat * self.work_nlon if self.pl is None else int(sum(self.pl))
        object.__setattr__(self, "_cached_size", total)

    @property
    def is_reduced(self) -> bool:
        """Whether this grid is stored as a reduced packed Gaussian grid."""
        return self.pl is not None

    @property
    def is_regular_ll(self) -> bool:
        """Whether this grid is a regular latitude/longitude grid."""
        return False

    @property
    def size(self) -> int:
        """Total number of horizontal grid points."""
        cached = self.__dict__.get("_cached_size")
        if cached is not None:
            return cached
        if self.pl is None:
            return self.nlat * self.work_nlon
        return int(sum(self.pl))

    def to_grib_attrs(self) -> dict[str, object]:
        """Return WMO GRIB2 Section 3 metadata (``regular_gg`` or ``reduced_gg`` with ``GRIB_pl``)."""
        if self.is_reduced:
            assert self.pl is not None
            return {
                "GRIB_gridType": "reduced_gg",
                "GRIB_N": int(self.n),
                "GRIB_numberOfPoints": int(self.size),
                "GRIB_pl": np.asarray(self.pl, dtype=np.int64),
            }
        return {
            "GRIB_gridType": "regular_gg",
            "GRIB_N": int(self.n),
            "GRIB_numberOfPoints": int(self.size),
        }


@dataclass(frozen=True, slots=True)
class RegularLatLonGrid:
    """Rectangular latitude/longitude (``LL``) grid descriptor of shape ``(nlat, nlon)``.

    By default, grids built via :func:`regular_latlon_grid` are cell-centered
    north-to-south (``90 - (k + 0.5) * lat_step``) with longitudes starting at
    ``lon_start = 0.0`` degrees east; custom explicit 1D coordinate axes may run in
    either orientation.
    """

    name: str
    nlat: int
    nlon: int
    lat_step: float | None = None
    lon_step: float | None = None
    latitudes: tuple[float, ...] | None = None
    longitudes: tuple[float, ...] | None = None
    kind: str = "regular_ll"

    @property
    def work_nlon(self) -> int:
        """Number of longitude points per latitude row."""
        return self.nlon

    @property
    def pl(self) -> None:
        """Regular lat/lon grids are rectangular and have no reduced ``pl`` table."""
        return None

    @property
    def is_reduced(self) -> bool:
        """Regular lat/lon grids are rectangular, not reduced."""
        return False

    @property
    def is_regular_ll(self) -> bool:
        """Whether this grid is a regular latitude/longitude grid."""
        return self.kind == "regular_ll"

    @property
    def is_irregular_ll(self) -> bool:
        """Whether this grid is an irregular-axis latitude/longitude tensor-product grid."""
        return self.kind == "irregular_ll"

    @property
    def size(self) -> int:
        """Total number of horizontal grid points."""
        return self.nlat * self.nlon

    def lat_values(self) -> np.ndarray:
        """Return 1D latitude coordinates in degrees."""
        return _regular_latlon_axes_ro(self)[0].copy()

    def lon_values(self) -> np.ndarray:
        """Return 1D longitude coordinates in degrees."""
        return _regular_latlon_axes_ro(self)[1].copy()

    def to_grib_attrs(self) -> dict[str, object]:
        """Return WMO GRIB2 ``regular_ll`` or ``irregular_ll`` metadata with inferred scanning flags."""
        lats, lons = _regular_latlon_axes_ro(self)
        attrs: dict[str, object] = {
            "GRIB_gridType": self.kind,
            "GRIB_numberOfPoints": int(self.size),
            "GRIB_Ni": int(self.nlon),
            "GRIB_Nj": int(self.nlat),
            "GRIB_Nx": int(self.nlon),
            "GRIB_Ny": int(self.nlat),
            "GRIB_latitudeOfFirstGridPointInDegrees": float(lats[0]),
            "GRIB_latitudeOfLastGridPointInDegrees": float(lats[-1]),
            "GRIB_longitudeOfFirstGridPointInDegrees": _normalize_grib_lon(
                float(lons[0])
            ),
            "GRIB_longitudeOfLastGridPointInDegrees": _normalize_grib_lon(
                float(lons[-1])
            ),
            "GRIB_iScansNegatively": 1 if (lons.size > 1 and lons[-1] < lons[0]) else 0,
            "GRIB_jScansPositively": 1 if (lats.size > 1 and lats[-1] > lats[0]) else 0,
        }
        if self.kind != "irregular_ll":
            attrs["GRIB_iDirectionIncrementInDegrees"] = (
                float(abs(lons[1] - lons[0])) if lons.size > 1 else 360.0
            )
            attrs["GRIB_jDirectionIncrementInDegrees"] = (
                float(abs(lats[1] - lats[0])) if lats.size > 1 else 180.0
            )
        return attrs


def regular_latlon_grid(
    *,
    resolution: float | None = None,
    lat_step: float | None = None,
    lon_step: float | None = None,
    latitudes=None,
    longitudes=None,
    include_poles: bool = False,
    lon_start: float = 0.0,
    name: str | None = None,
) -> RegularLatLonGrid:
    """Build a :class:`RegularLatLonGrid` from uniform angular steps or explicit 1D axes.

    When uniform steps are given, ``lat_step`` and ``lon_step`` must divide ``180`` and
    ``360`` degrees exactly (within ``1e-10``):

    - ``include_poles=False`` (default): produces ``180 / lat_step`` cell-centered rows
      from ``90 - 0.5 * lat_step`` down to ``-90 + 0.5 * lat_step``.
    - ``include_poles=True``: produces ``180 / lat_step + 1`` node-centered rows from
      ``+90.0`` down to ``-90.0`` (clamping the final ring exactly to ``-90.0``).

    Longitudes span ``lon_start + k * lon_step`` for ``k = 0 .. nlon - 1``.
    """
    if latitudes is not None or longitudes is not None:
        if latitudes is None or longitudes is None:
            raise FullposGridError(
                "pass both latitudes and longitudes for custom RegularLatLonGrid",
                hint="Provide both 1D arrays, e.g. regular_latlon_grid(latitudes=lats, longitudes=lons).",
            )
        lat_arr = np.asarray(latitudes, dtype=np.float64).reshape(-1)
        lon_arr = np.asarray(longitudes, dtype=np.float64).reshape(-1)
        if lat_arr.size < 2 or lon_arr.size < 2:
            raise FullposGridError(
                "regular lat/lon grid requires at least 2 latitudes and 2 longitudes",
                hint="Supply at least two points along both latitude and longitude axes.",
            )
        if not (np.all(np.isfinite(lat_arr)) and np.all(np.isfinite(lon_arr))):
            raise FullposGridError(
                "regular lat/lon coordinates must be finite",
                hint="Remove NaN or infinite coordinate values before constructing the grid.",
            )
        if np.any(lat_arr < -90.0) or np.any(lat_arr > 90.0):
            raise FullposGridError(
                "regular lat/lon latitudes must lie in [-90, 90] degrees",
                hint="Convert radians to degrees or clamp latitudes to [-90, 90].",
            )
        dlat = np.diff(lat_arr)
        if not (np.all(dlat > 0.0) or np.all(dlat < 0.0)):
            raise FullposGridError(
                "regular lat/lon latitudes must be strictly monotonic",
                hint="Sort latitudes strictly ascending or strictly descending without duplicates.",
            )
        dlon = np.diff(lon_arr)
        if not (np.all(dlon > 0.0) or np.all(dlon < 0.0)):
            raise FullposGridError(
                "regular lat/lon longitudes must be strictly monotonic",
                hint="Unwrap or sort longitudes strictly ascending or descending without duplicates.",
            )
        inferred_lat_step = float(abs(lat_arr[1] - lat_arr[0]))
        inferred_lon_step = float(abs(lon_arr[1] - lon_arr[0]))
        grid_name = name or f"LL{lat_arr.size}x{lon_arr.size}"
        return RegularLatLonGrid(
            name=grid_name,
            nlat=int(lat_arr.size),
            nlon=int(lon_arr.size),
            lat_step=inferred_lat_step,
            lon_step=inferred_lon_step,
            latitudes=tuple(float(v) for v in lat_arr),
            longitudes=tuple(float(v) for v in lon_arr),
        )

    raw_lat_step = resolution if lat_step is None else lat_step
    raw_lon_step = resolution if lon_step is None else lon_step
    if raw_lat_step is None or raw_lon_step is None:
        raise FullposGridError(
            "regular_latlon_grid requires resolution or both lat_step and lon_step",
            hint="For example: regular_latlon_grid(resolution=0.25) or regular_latlon_grid(lat_step=0.5, lon_step=1.0).",
        )
    eff_lat_step = float(raw_lat_step)
    eff_lon_step = float(raw_lon_step)
    if eff_lat_step <= 0.0 or eff_lon_step <= 0.0:
        raise FullposGridError(
            "regular latitude/longitude resolution must be positive",
            hint="Pass a positive step in degrees such as resolution=0.25 or 1.0.",
        )

    n_lat_intervals = int(round(180.0 / eff_lat_step))
    if not np.isclose(n_lat_intervals * eff_lat_step, 180.0, rtol=0.0, atol=1.0e-10):
        raise FullposGridError(
            "regular latitude step must divide 180 degrees exactly",
            hint="Use a divisor of 180 (e.g. 0.25, 0.5, 1.0, 2.5) or pass explicit latitudes/longitudes.",
        )
    nlon = int(round(360.0 / eff_lon_step))
    if not np.isclose(nlon * eff_lon_step, 360.0, rtol=0.0, atol=1.0e-10):
        raise FullposGridError(
            "regular longitude step must divide 360 degrees exactly",
            hint="Use a divisor of 360 (e.g. 0.25, 0.5, 1.0, 2.5) or pass explicit latitudes/longitudes.",
        )

    if include_poles:
        lat_arr = 90.0 - np.arange(n_lat_intervals + 1, dtype=np.float64) * eff_lat_step
        lat_arr[-1] = -90.0
    else:
        lat_arr = (
            90.0 - (np.arange(n_lat_intervals, dtype=np.float64) + 0.5) * eff_lat_step
        )
    lon_arr = float(lon_start) + np.arange(nlon, dtype=np.float64) * eff_lon_step

    if name is None:
        if np.isclose(eff_lat_step, eff_lon_step, rtol=0.0, atol=1.0e-12):
            name = f"LL{eff_lat_step:g}"
        else:
            name = f"LL{eff_lat_step:g}x{eff_lon_step:g}"

    return RegularLatLonGrid(
        name=name,
        nlat=int(lat_arr.size),
        nlon=int(lon_arr.size),
        lat_step=eff_lat_step,
        lon_step=eff_lon_step,
        latitudes=tuple(float(v) for v in lat_arr),
        longitudes=tuple(float(v) for v in lon_arr),
    )


def is_regular_latlon_grid(spec) -> bool:
    """Return ``True`` if ``spec`` describes a regular latitude/longitude (``LL``) grid."""
    if isinstance(spec, RegularLatLonGrid):
        return spec.kind == "regular_ll"
    if isinstance(spec, str):
        stripped = spec.strip()
        if stripped.startswith("{"):
            try:
                parsed = parse_grid(stripped)
            except ValueError:
                return False
            return isinstance(parsed, RegularLatLonGrid) and parsed.kind == "regular_ll"
        return stripped.upper().startswith("LL")
    if isinstance(spec, Mapping):
        kind = str(spec.get("type", spec.get("grid_type", ""))).strip().lower()
        if kind in {"regular_ll", "latlon", "regular_latlon"}:
            return True
        if kind == "":
            if isinstance(spec.get("grid"), (list, tuple)):
                return True
            if isinstance(spec.get("grid"), str):
                return is_regular_latlon_grid(spec["grid"])
            if "resolution" in spec or "lat_step" in spec or "lon_step" in spec:
                return True
        return False
    return False


def irregular_latlon_grid(
    latitudes,
    longitudes,
    *,
    name: str | None = None,
) -> RegularLatLonGrid:
    """Build an ``irregular_ll`` tensor-product :class:`RegularLatLonGrid` from 1D coordinate axes.

    Validates strictly monotonic finite 1D ``latitudes`` in ``[-90, 90]`` deg and
    strictly monotonic finite 1D ``longitudes`` (length >= 2 each), permitting arbitrary
    non-uniform coordinate spacing matching ``eckit::geo::grid::IrregularLL``.
    """
    lat_arr = np.asarray(latitudes, dtype=np.float64).reshape(-1)
    lon_arr = np.asarray(longitudes, dtype=np.float64).reshape(-1)
    if lat_arr.size < 2 or lon_arr.size < 2:
        raise ValueError(
            "irregular lat/lon grid requires at least 2 latitudes and 2 longitudes"
        )
    if not (np.all(np.isfinite(lat_arr)) and np.all(np.isfinite(lon_arr))):
        raise ValueError("irregular lat/lon coordinates must be finite")
    if np.any(lat_arr < -90.0) or np.any(lat_arr > 90.0):
        raise ValueError("irregular lat/lon latitudes must lie in [-90, 90] degrees")
    dlat = np.diff(lat_arr)
    if not (np.all(dlat > 0.0) or np.all(dlat < 0.0)):
        raise ValueError("irregular lat/lon latitudes must be strictly monotonic")
    dlon = np.diff(lon_arr)
    if not (np.all(dlon > 0.0) or np.all(dlon < 0.0)):
        raise ValueError("irregular lat/lon longitudes must be strictly monotonic")
    return RegularLatLonGrid(
        name=name or f"ILL{lat_arr.size}x{lon_arr.size}",
        nlat=int(lat_arr.size),
        nlon=int(lon_arr.size),
        lat_step=None,
        lon_step=None,
        latitudes=tuple(float(v) for v in lat_arr),
        longitudes=tuple(float(v) for v in lon_arr),
        kind="irregular_ll",
    )


def is_irregular_latlon_grid(spec) -> bool:
    """Return ``True`` when ``spec`` describes an ``irregular_ll`` tensor-product grid."""
    if isinstance(spec, RegularLatLonGrid):
        return spec.kind == "irregular_ll"
    if isinstance(spec, str):
        stripped = spec.strip()
        if stripped.startswith("{"):
            try:
                parsed = parse_grid(stripped)
            except ValueError:
                return False
            return (
                isinstance(parsed, RegularLatLonGrid) and parsed.kind == "irregular_ll"
            )
        return stripped.lower() in {"irregular_ll", "irregular_latlon"}
    if isinstance(spec, Mapping):
        kind = str(spec.get("type", spec.get("grid_type", ""))).strip().lower()
        return kind in {"irregular_ll", "irregular_latlon", "varres_ll"}
    return False


@lru_cache(maxsize=64)
def _regular_latlon_axes_ro(grid: RegularLatLonGrid) -> tuple[np.ndarray, np.ndarray]:
    if grid.latitudes is not None:
        lats = np.asarray(grid.latitudes, dtype=np.float64)
    else:
        assert grid.lat_step is not None
        lats = 90.0 - (np.arange(grid.nlat, dtype=np.float64) + 0.5) * float(
            grid.lat_step
        )
    if grid.longitudes is not None:
        lons = np.asarray(grid.longitudes, dtype=np.float64)
    else:
        assert grid.lon_step is not None
        lons = np.arange(grid.nlon, dtype=np.float64) * float(grid.lon_step)
    lats.setflags(write=False)
    lons.setflags(write=False)
    return lats, lons


@lru_cache(maxsize=128)
def _parse_regular_latlon_str(spec: str) -> RegularLatLonGrid:
    text = spec.strip()
    upper = text.upper()
    if not upper.startswith("LL"):
        raise ValueError(f"invalid regular lat/lon grid name: {spec!r}")
    value = upper[2:].lstrip("_")
    if not value:
        raise ValueError(
            "regular latitude/longitude grid must include a resolution, e.g. 'LL1.0'"
        )
    if "X" in value:
        parts = value.split("X")
        if len(parts) != 2:
            raise ValueError(f"invalid regular lat/lon grid name: {spec!r}")
        lat_step = float(parts[0])
        lon_step = float(parts[1])
        return regular_latlon_grid(lat_step=lat_step, lon_step=lon_step)
    resolution = float(value)
    return regular_latlon_grid(resolution=resolution)


def _apply_regular_latlon_overrides(
    grid: RegularLatLonGrid,
    spec: Mapping[str, Any],
) -> RegularLatLonGrid:
    if grid.kind != "regular_ll":
        return grid
    raw_include_poles = spec.get("include_poles")
    raw_lon_start = spec.get("lon_start")
    raw_name = spec.get("name")
    if raw_include_poles is None and raw_lon_start is None and raw_name is None:
        return grid
    eff_name = grid.name if raw_name is None else str(raw_name)
    if raw_include_poles is None and raw_lon_start is None:
        return replace(grid, name=eff_name)
    lats, lons = _regular_latlon_axes_ro(grid)
    existing_include_poles = bool(
        lats.size >= 2
        and np.isclose(abs(float(lats[0])), 90.0, rtol=0.0, atol=1.0e-10)
        and np.isclose(abs(float(lats[-1])), 90.0, rtol=0.0, atol=1.0e-10)
    )
    existing_lon_start = float(lons[0]) if lons.size > 0 else 0.0
    lat_step = (
        float(grid.lat_step)
        if grid.lat_step is not None
        else float(abs(lats[1] - lats[0]))
    )
    lon_step = (
        float(grid.lon_step)
        if grid.lon_step is not None
        else float(abs(lons[1] - lons[0]))
    )
    return regular_latlon_grid(
        lat_step=lat_step,
        lon_step=lon_step,
        include_poles=(
            existing_include_poles
            if raw_include_poles is None
            else bool(raw_include_poles)
        ),
        lon_start=(
            existing_lon_start if raw_lon_start is None else float(raw_lon_start)
        ),
        name=eff_name,
    )


def parse_regular_latlon_grid(spec) -> RegularLatLonGrid:
    """Parse an ``LL`` grid string (e.g. ``'LL1.0'``, ``'LL0.25x0.5'``) or mapping descriptor.

    Mapping inputs accept either explicit ``latitudes``/``longitudes`` arrays or
    ``resolution`` / ``lat_step`` / ``lon_step`` with optional ``include_poles`` and
    ``lon_start``.
    """
    if isinstance(spec, RegularLatLonGrid):
        return spec
    if isinstance(spec, str):
        stripped = spec.strip()
        if stripped.startswith("{"):
            parsed = from_grid_spec(stripped)
            if not isinstance(parsed, RegularLatLonGrid) or parsed.kind != "regular_ll":
                raise ValueError(
                    f"expected regular_ll grid specification, got {type(parsed).__name__}"
                )
            return parsed
        return _parse_regular_latlon_str(stripped)
    if isinstance(spec, Mapping):
        if "family" in spec:
            parsed_gribx = _from_gribx_grid_spec(spec)
            if (
                not isinstance(parsed_gribx, RegularLatLonGrid)
                or parsed_gribx.kind != "regular_ll"
            ):
                raise ValueError(
                    f"expected regular_ll gribx grid_spec, got {type(parsed_gribx).__name__}"
                )
            return parsed_gribx
        kind = (
            str(spec.get("type", spec.get("grid_type", "")))
            .strip()
            .lower()
            .replace("-", "_")
        )
        if kind not in {"regular_ll", "latlon", "regular_latlon", ""}:
            raise ValueError(f"unsupported regular lat/lon grid mapping type: {kind!r}")
        if (
            _first_non_none(spec, "latitudes", "latitude", "longitudes", "longitude")
            is not None
            or "latitudes" in spec
            or "longitudes" in spec
            or "latitude" in spec
            or "longitude" in spec
        ):
            lats = _first_non_none(spec, "latitudes", "latitude")
            lons = _first_non_none(spec, "longitudes", "longitude")
            return regular_latlon_grid(
                latitudes=lats,
                longitudes=lons,
                name=spec.get("name"),
            )
        grid_inc = spec.get("grid")
        if isinstance(grid_inc, str):
            parsed_ll = parse_regular_latlon_grid(grid_inc)
            return _apply_regular_latlon_overrides(parsed_ll, spec)
        if isinstance(grid_inc, (list, tuple)):
            if len(grid_inc) == 2:
                lon_step_inc, lat_step_inc = grid_inc[0], grid_inc[1]
            elif len(grid_inc) == 1:
                lon_step_inc = lat_step_inc = grid_inc[0]
            else:
                raise ValueError(
                    f"regular lat/lon 'grid' increment must have 1 or 2 elements, got {grid_inc!r}"
                )
        else:
            lon_step_inc = None
            lat_step_inc = None
        resolution = spec.get("resolution")
        lat_step = _first_non_none(spec, "lat_step", "resolution")
        lon_step = _first_non_none(spec, "lon_step", "resolution")
        if lat_step is None:
            lat_step = lat_step_inc if lat_step_inc is not None else resolution
        if lon_step is None:
            lon_step = lon_step_inc if lon_step_inc is not None else resolution
        if lat_step is None or lon_step is None:
            raise ValueError(
                "regular lat/lon grid mapping requires resolution, 'grid', or lat_step/lon_step"
            )
        return regular_latlon_grid(
            lat_step=float(lat_step),
            lon_step=float(lon_step),
            include_poles=bool(spec.get("include_poles", False)),
            lon_start=float(
                spec.get("lon_start", 0.0) if spec.get("lon_start") is not None else 0.0
            ),
            name=spec.get("name"),
        )
    raise ValueError(f"unsupported regular lat/lon grid specification: {spec!r}")


def grid_latitudes(
    grid: str
    | GaussianGrid
    | RegularLatLonGrid
    | HealpixGrid
    | ProjectedGrid
    | UnstructuredGrid
    | CurvilinearGrid
    | CubedSphereGrid
    | Mapping,
) -> np.ndarray:
    """Return latitude coordinates in degrees across all seven supported grid families.

    Returns 1D ``(nlat,)`` for Gaussian and ``RegularLatLonGrid``, 1D ``(npoints,)``
    for ``HealpixGrid`` and ``UnstructuredGrid``, 2D ``(ny, nx)`` for ``ProjectedGrid``
    and ``CurvilinearGrid``, and 3D ``(6, n, n)`` cell centers for ``CubedSphereGrid``.
    """
    parsed = (
        grid
        if isinstance(
            grid,
            (
                GaussianGrid,
                RegularLatLonGrid,
                HealpixGrid,
                ProjectedGrid,
                UnstructuredGrid,
                CurvilinearGrid,
                CubedSphereGrid,
            ),
        )
        else parse_grid(grid)
    )
    if isinstance(
        parsed,
        (
            RegularLatLonGrid,
            HealpixGrid,
            ProjectedGrid,
            UnstructuredGrid,
            CurvilinearGrid,
            CubedSphereGrid,
        ),
    ):
        return parsed.lat_values()
    return gaussian_latitudes(parsed.nlat)


def grid_longitudes(
    grid: str
    | GaussianGrid
    | RegularLatLonGrid
    | HealpixGrid
    | ProjectedGrid
    | UnstructuredGrid
    | CurvilinearGrid
    | CubedSphereGrid
    | Mapping,
) -> np.ndarray:
    """Return longitude coordinates in degrees across non-reduced grid families.

    Shapes match :func:`grid_latitudes` (with 1D ``(nlon,)`` on regular Gaussian and
    ``RegularLatLonGrid``). Raises ``ValueError`` for reduced Gaussian grids (``O*`` or
    classic ``N*``), whose longitude counts vary per latitude ring.
    """
    parsed = (
        grid
        if isinstance(
            grid,
            (
                GaussianGrid,
                RegularLatLonGrid,
                HealpixGrid,
                ProjectedGrid,
                UnstructuredGrid,
                CurvilinearGrid,
                CubedSphereGrid,
            ),
        )
        else parse_grid(grid)
    )
    if isinstance(
        parsed,
        (
            RegularLatLonGrid,
            HealpixGrid,
            ProjectedGrid,
            UnstructuredGrid,
            CurvilinearGrid,
            CubedSphereGrid,
        ),
    ):
        return parsed.lon_values()
    if parsed.is_reduced:
        raise ValueError(
            f"reduced Gaussian grid {parsed.name!r} has varying longitudes per latitude ring"
        )
    return regular_longitudes(parsed.work_nlon)


def octahedral_pl(n: int) -> np.ndarray:
    """Return ECMWF octahedral reduced Gaussian row lengths ``pl`` (length ``2 * n``) for ``O<n>``.

    Follows the IFS octahedral progression ``pl[k] = 20 + 4 * k`` for northern rings
    ``k = 0 .. n - 1`` mirrored across the equator (total points ``4 * n * (n + 9)``).
    """
    if n <= 0:
        raise ValueError("octahedral resolution must be positive")
    north = 20 + 4 * np.arange(2 * n // 2, dtype=np.int64)
    return np.concatenate([north, north[::-1]])


def classic_reduced_grid_from_pl(n: int, pl) -> GaussianGrid:
    """Build a ``classic_reduced`` ``N<n>`` :class:`GaussianGrid` from explicit GRIB ``pl`` counts.

    Enforces ``len(pl) == 2 * n``, strictly positive counts, and exact north-south
    mirror symmetry (``pl == pl[::-1]``), setting ``work_nlon = max(pl)``.
    """
    if n <= 0:
        raise ValueError("grid resolution must be positive")
    arr = np.asarray(pl, dtype=np.int64)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    if arr.size == 0 or arr.size % 2:
        raise ValueError("GRIB_pl must be a non-empty 1D array with 2*N rows")
    if np.any(arr <= 0):
        raise ValueError("GRIB_pl values must be positive")
    inferred_n = int(arr.size // 2)
    if int(n) != inferred_n:
        raise ValueError(f"GRIB_N={n} is inconsistent with GRIB_pl length {arr.size}")
    if not np.array_equal(arr, arr[::-1]):
        raise ValueError("classic reduced Gaussian grid must be symmetric north/south")
    return GaussianGrid(
        name=f"N{int(n)}",
        n=int(n),
        kind="classic_reduced",
        nlat=2 * int(n),
        work_nlon=int(arr.max()),
        pl=tuple(int(v) for v in arr),
    )


@lru_cache(maxsize=64)
def _gaussian_latitudes_ecmwf_ro(nlat: int) -> np.ndarray:
    if nlat <= 0:
        raise ValueError("nlat must be positive")
    arr: np.ndarray | None = None
    fallback_reason: str | None = None
    fn: Any = None
    try:
        from . import _ectrans

        fn = _ectrans.gaussian_latitudes_ecmwf
    except (ImportError, AttributeError) as exc:
        fallback_reason = (
            f"Native '_ectrans.gaussian_latitudes_ecmwf' is unavailable "
            f"({type(exc).__name__}: {exc})"
        )
    if fn is None:
        if fallback_reason is None:
            fallback_reason = (
                "Native '_ectrans.gaussian_latitudes_ecmwf' is unavailable"
            )
    elif not callable(fn):
        fallback_reason = "Native '_ectrans.gaussian_latitudes_ecmwf' is not callable"
    else:
        try:
            arr = np.asarray(fn(int(nlat)), dtype=np.float64)
        except Exception as exc:
            arr = None
            fallback_reason = f"Native '_ectrans.gaussian_latitudes_ecmwf' raised {type(exc).__name__}: {exc}"
    if arr is None:
        warnings.warn(
            f"{fallback_reason}; falling back to numpy.polynomial.legendre.leggauss.",
            FullposFallbackWarning,
            stacklevel=_external_stacklevel(),
        )
        nodes, _weights = np.polynomial.legendre.leggauss(nlat)
        arr = np.ascontiguousarray(np.rad2deg(np.arcsin(nodes))[::-1], dtype=np.float64)
    else:
        arr = np.ascontiguousarray(arr, dtype=np.float64)
    arr.setflags(write=False)
    return arr


def gaussian_latitudes(nlat: int) -> np.ndarray:
    """Return north-to-south ECMWF ``SUGAW`` Gaussian quadrature latitudes in degrees.

    Delegates to the native OpenIFS ``SUGAW`` solver when available (falling back to
    ``numpy.polynomial.legendre.leggauss``) and returns a writable 1D ``float64`` copy.
    """
    return _gaussian_latitudes_ecmwf_ro(int(nlat)).copy()


@lru_cache(maxsize=64)
def _regular_longitudes_ro(nlon: int) -> np.ndarray:
    if nlon <= 0:
        raise ValueError("nlon must be positive")
    arr = np.arange(nlon, dtype=np.float64) * (360.0 / nlon)
    arr.setflags(write=False)
    return arr


def regular_longitudes(nlon: int) -> np.ndarray:
    """Return regular longitude coordinates in degrees east."""
    return _regular_longitudes_ro(int(nlon)).copy()


@lru_cache(maxsize=64)
def _native_pl_i32(grid: GaussianGrid) -> np.ndarray:
    if grid.is_reduced:
        assert grid.pl is not None
        arr = np.asarray(grid.pl, dtype=np.int32)
    else:
        arr = np.full(grid.nlat, grid.work_nlon, dtype=np.int32)
    arr = np.ascontiguousarray(arr, dtype=np.int32)
    arr.setflags(write=False)
    return arr


@lru_cache(maxsize=8)
def _packed_latitudes_ro(grid: GaussianGrid) -> np.ndarray:
    if not grid.is_reduced or grid.pl is None:
        raise ValueError(f"grid {grid.name!r} is not a reduced Gaussian grid")
    lats = _gaussian_latitudes_ecmwf_ro(grid.nlat)
    arr = np.repeat(lats, grid.pl)
    arr.setflags(write=False)
    return arr


@lru_cache(maxsize=8)
def _packed_longitudes_ro(grid: GaussianGrid) -> np.ndarray:
    if not grid.is_reduced or grid.pl is None:
        raise ValueError(f"grid {grid.name!r} is not a reduced Gaussian grid")
    row_cache: dict[int, np.ndarray] = {}
    rows: list[np.ndarray] = []
    for row_nlon in grid.pl:
        n = int(row_nlon)
        row = row_cache.get(n)
        if row is None:
            row = np.arange(n, dtype=np.float64) * (360.0 / n)
            row_cache[n] = row
        rows.append(row)
    arr = np.concatenate(rows)
    arr.setflags(write=False)
    return arr


@lru_cache(maxsize=8)
def _packed_latlon_rad_2pi_ro(grid: GaussianGrid) -> tuple[np.ndarray, np.ndarray]:
    if not grid.is_reduced or grid.pl is None:
        raise ValueError(f"grid {grid.name!r} is not a reduced Gaussian grid")
    lats_1d = np.deg2rad(_gaussian_latitudes_ecmwf_ro(grid.nlat))
    lats = np.repeat(lats_1d, np.asarray(grid.pl, dtype=np.int64))
    row_cache: dict[int, np.ndarray] = {}
    rows: list[np.ndarray] = []
    two_pi = 2.0 * np.pi
    for row_nlon in grid.pl:
        n = int(row_nlon)
        row = row_cache.get(n)
        if row is None:
            row = np.arange(n, dtype=np.float64) * (two_pi / n)
            row_cache[n] = row
        rows.append(row)
    lons = np.concatenate(rows)
    lats.setflags(write=False)
    lons.setflags(write=False)
    return lats, lons


def _parse_cubed_sphere_str(name: str) -> CubedSphereGrid:
    normalized = name.strip().upper()
    if not normalized.startswith("C") or len(normalized) < 2:
        raise FullposGridError(
            f"invalid cubed-sphere grid name: {name!r}",
            hint="Use 'C<n>' or 'C<n>_equidistant' (e.g. 'C48', 'C96_equidistant').",
        )
    body = normalized[1:]
    layout = "equiangular"
    for sep in ("_", ":"):
        if sep in body:
            n_part, layout_part = body.split(sep, 1)
            body = n_part
            layout = layout_part.strip().lower()
            break
    try:
        n = int(body)
    except ValueError as exc:
        raise FullposGridError(
            f"invalid cubed-sphere grid name: {name!r}",
            hint="Use 'C<n>' with a positive integer resolution (e.g. 'C48').",
        ) from exc
    return CubedSphereGrid(
        n=n, layout=layout, name=normalized if layout == "equiangular" else None
    )


@lru_cache(maxsize=128)
def _parse_grid_str(
    name: str,
) -> (
    GaussianGrid
    | RegularLatLonGrid
    | ProjectedGrid
    | HealpixGrid
    | UnstructuredGrid
    | CubedSphereGrid
):
    stripped = name.strip()
    normalized = stripped.upper()
    if not normalized:
        raise FullposGridError(
            "grid name must be a non-empty string",
            hint="Pass a valid grid specifier such as 'O320', 'F160', 'LL0.25', 'H64', or 'C48'.",
        )
    if normalized in {"LAEA-EFAS-5KM", "SMUFF-OPERA-2KM"}:
        return _resolve_named_preset(stripped)
    if normalized.startswith(("CS-LFR", "CS_LFR")):
        m = _CS_LFR_RE.match(stripped)
        if m is None:
            raise FullposGridError(
                f"invalid LFRic cubed-sphere grid name: {name!r}",
                hint="Use 'CS-LFR-<n>' or 'CS-LFR-<n>-C' (e.g. 'CS-LFR-48').",
            )
        return lfric_cubed_sphere_grid(
            int(m.group(1)), arrangement=(m.group(2) or "C").upper()
        )
    if normalized.startswith("LL"):
        return _parse_regular_latlon_str(name)
    if normalized.startswith("H"):
        return _parse_healpix_str(name)
    if normalized.startswith("C"):
        return _parse_cubed_sphere_str(name)

    prefix = normalized[0]
    if prefix not in {"O", "F", "N"}:
        raise FullposGridError(
            "Only O* octahedral, F*/N* Gaussian, LL* regular lat/lon, H*/HN* HEALPix, and C* cubed-sphere grids are supported",
            hint="Examples: 'O320', 'F160', 'N80', 'LL0.25', 'H64', 'HN64', 'C48', or pass a grid descriptor/spec mapping.",
        )

    try:
        n = int(normalized[1:])
    except ValueError as exc:
        raise FullposGridError(
            f"invalid Gaussian grid name: {name!r}",
            hint="Use 'O<n>', 'F<n>', or 'N<n>' with a positive integer n (e.g. 'O320', 'F160').",
        ) from exc
    if n <= 0:
        raise FullposGridError(
            f"grid resolution must be positive: {name!r}",
            hint="Pass a positive integer resolution, e.g. 'O320' or 'F160'.",
        )

    nlat = 2 * n
    if prefix == "O":
        pl = octahedral_pl(n)
        return GaussianGrid(
            name=normalized,
            n=n,
            kind="octahedral",
            nlat=nlat,
            work_nlon=int(pl.max()),
            pl=tuple(int(v) for v in pl),
        )

    regular_name = f"F{n}" if prefix == "F" else normalized
    return GaussianGrid(
        name=regular_name,
        n=n,
        kind="regular",
        nlat=nlat,
        work_nlon=4 * n,
        pl=None,
    )


def parse_grid(
    name: str
    | GaussianGrid
    | RegularLatLonGrid
    | ProjectedGrid
    | HealpixGrid
    | UnstructuredGrid
    | CurvilinearGrid
    | CubedSphereGrid
    | Mapping,
) -> (
    GaussianGrid
    | RegularLatLonGrid
    | ProjectedGrid
    | HealpixGrid
    | UnstructuredGrid
    | CurvilinearGrid
    | CubedSphereGrid
):
    """Parse a canonical grid string, descriptor mapping, or pass through a grid object.

    String conventions:
    - ``O<n>``: ECMWF octahedral reduced Gaussian (e.g. ``O320``, ``O1280``).
    - ``F<n>`` / ``N<n>``: regular ``2*n x 4*n`` Gaussian (for classic reduced ``N*`` with
      varying ``pl``, pass a ``GaussianGrid`` or use :func:`infer_grid_from_attrs`).
    - ``LL<deg>`` / ``LL<dlat>x<dlon>``: cell-centered regular lat/lon.
    - ``H<n>`` / ``HR<n>`` (ring) and ``HN<n>`` (nested): ECMWF HEALPix.
    - ``C<n>`` / ``C<n>_equidistant``: 6-panel gnomonic cubed-sphere.
    """
    if isinstance(
        name,
        (
            GaussianGrid,
            RegularLatLonGrid,
            ProjectedGrid,
            HealpixGrid,
            UnstructuredGrid,
            CurvilinearGrid,
            CubedSphereGrid,
        ),
    ):
        return name
    if isinstance(name, str):
        stripped = name.strip()
        if stripped.startswith("{"):
            return from_grid_spec(stripped)
        return _parse_grid_str(name)
    if is_xarray(name):
        from .metadata import infer_source_grid

        inferred = infer_source_grid(name)
        return parse_grid(inferred) if isinstance(inferred, str) else inferred
    if isinstance(name, Mapping):
        return from_grid_spec(name)
    raise FullposGridError(
        "grid name must be a non-empty string",
        hint="Pass a grid string ('O320', 'F160', 'LL0.25', 'H64', 'C48'), a grid descriptor object, or a grid_spec mapping.",
    )


def infer_grid_from_attrs(
    attrs: Mapping[str, Any] | None,
) -> str | GaussianGrid | HealpixGrid | RegularLatLonGrid:
    """Infer a grid specifier or descriptor from WMO GRIB2-style xarray attributes.

    Precedence handles ``healpix`` (via ``GRIB_Nside`` or ``12 * nside^2`` point count),
    ``reduced_gg`` (matching ``GRIB_pl`` against :func:`octahedral_pl` before falling back
    to :func:`classic_reduced_grid_from_pl`), ``regular_gg`` (validating ``8 * N^2``
    points), standalone ``GRIB_pl``, bare ``GRIB_N``, and ``regular_ll`` (inferring
    ``include_poles`` from ``GRIB_numberOfPoints``).
    """
    if not attrs:
        raise FullposGridError(
            "source_grid is required when it cannot be inferred from metadata",
            hint="Pass source_grid explicitly (e.g. source_grid='O320' or 'LL0.25') or attach GRIB2 grid attributes.",
        )

    grid_type = _string_attr(attrs, "GRIB_gridType", "gridType")
    n = _int_attr(attrs, "GRIB_N", "N")
    pl = _pl_attr(attrs, "GRIB_pl", "pl")

    if grid_type == "healpix":
        nside = _int_attr(
            attrs, "GRIB_Nside", "Nside", "GRIB_nside", "nside", "GRIB_N", "N"
        )
        if nside is None:
            npts = _int_attr(attrs, "GRIB_numberOfPoints", "numberOfPoints")
            if npts is not None and npts > 0 and npts % 12 == 0:
                root = int(round((npts // 12) ** 0.5))
                if 12 * root * root == npts:
                    nside = root
        if nside is None:
            raise ValueError(
                "HEALPix source grid requires GRIB_Nside/Nside metadata or explicit source_grid"
            )
        ordering = _string_attr(
            attrs,
            "GRIB_orderingConvention",
            "orderingConvention",
            "GRIB_ordering",
            "ordering",
        )
        return healpix_grid(nside=nside, order=ordering or "ring")

    if grid_type == "reduced_gg":
        if pl is None:
            raise ValueError(
                "reduced Gaussian source grid requires GRIB_pl metadata for safe inference"
            )
        return _infer_reduced_grid_from_pl(pl, n)

    if grid_type == "regular_gg":
        if n is None:
            raise ValueError("regular Gaussian source grid requires GRIB_N metadata")
        _validate_regular_point_count(attrs, n)
        return f"F{n}"

    if pl is not None:
        return _infer_reduced_grid_from_pl(pl, n)

    if n is not None and grid_type in {None, ""}:
        return f"N{n}"

    if grid_type == "regular_ll":
        lon_step = _float_attr(
            attrs, "GRIB_iDirectionIncrementInDegrees", "iDirectionIncrementInDegrees"
        )
        lat_step = _float_attr(
            attrs, "GRIB_jDirectionIncrementInDegrees", "jDirectionIncrementInDegrees"
        )
        if (
            lon_step is not None
            and lat_step is not None
            and lon_step > 0.0
            and lat_step > 0.0
        ):
            return _infer_regular_ll_from_grib_attrs(
                attrs,
                lon_step=lon_step,
                lat_step=lat_step,
            )
        raise ValueError(
            "regular_ll source grid requires GRIB_iDirectionIncrementInDegrees and "
            "GRIB_jDirectionIncrementInDegrees metadata or explicit source_grid"
        )

    if grid_type in {"irregular_ll", "irregular_latlon"}:
        lats_1d = _first_non_none(attrs, "latitudes", "GRIB_latitudes", "latitudes_1d")
        lons_1d = _first_non_none(
            attrs, "longitudes", "GRIB_longitudes", "longitudes_1d"
        )
        if lats_1d is not None and lons_1d is not None:
            return irregular_latlon_grid(lats_1d, lons_1d)
        raise ValueError(
            "irregular_ll source grid requires 1D latitude/longitude coordinate arrays or explicit source_grid"
        )

    if grid_type:
        raise ValueError(
            f"unsupported GRIB_gridType for spectral regridding: {grid_type!r}"
        )
    raise ValueError("source_grid is required when it cannot be inferred from metadata")


def infer_grid_name_from_attrs(attrs: Mapping | None) -> str:
    """Infer a supported grid name from GRIB-style xarray attributes."""
    grid = infer_grid_from_attrs(attrs)
    return grid.name if hasattr(grid, "name") else str(grid)


def infer_grid_name_from_shape(sizes: Mapping[str, int], dims: tuple[str, ...]) -> str:
    """Infer ``F<n>`` from rectangular ``('latitude', 'longitude')`` sizes when ``nlon == 2 * nlat``."""
    if "latitude" not in dims or "longitude" not in dims:
        raise ValueError(
            "source_grid is required when it cannot be inferred from metadata"
        )
    nlat = int(sizes["latitude"])
    nlon = int(sizes["longitude"])
    if nlat <= 0 or nlat % 2:
        raise ValueError(
            "regular Gaussian latitude dimension must be a positive even size"
        )
    n = nlat // 2
    if nlon != 4 * n:
        raise ValueError(
            "regular Gaussian longitude dimension must be 4*N for automatic inference"
        )
    return f"F{n}"


def _infer_octahedral_n_from_pl(pl: np.ndarray, n: int | None) -> int:
    if pl.ndim != 1 or pl.size == 0 or pl.size % 2:
        raise ValueError("GRIB_pl must be a non-empty 1D array with 2*N rows")
    inferred_n = int(pl.size // 2)
    if n is not None and int(n) != inferred_n:
        raise ValueError(f"GRIB_N={n} is inconsistent with GRIB_pl length {pl.size}")
    expected = octahedral_pl(inferred_n)
    if not np.array_equal(pl.astype(np.int64), expected):
        raise ValueError(
            "reduced Gaussian grid is not an ECMWF octahedral O-grid; "
            "only O* reduced and F* regular Gaussian grids are currently supported"
        )
    return inferred_n


def _infer_reduced_grid_from_pl(pl: np.ndarray, n: int | None) -> str | GaussianGrid:
    if pl.ndim != 1 or pl.size == 0 or pl.size % 2:
        raise ValueError("GRIB_pl must be a non-empty 1D array with 2*N rows")
    if np.any(pl <= 0):
        raise ValueError("GRIB_pl values must be positive")
    inferred_n = int(pl.size // 2) if n is None else int(n)
    if pl.size != 2 * inferred_n:
        raise ValueError(f"GRIB_N={n} is inconsistent with GRIB_pl length {pl.size}")
    if np.array_equal(pl.astype(np.int64), octahedral_pl(inferred_n)):
        return f"O{inferred_n}"
    return classic_reduced_grid_from_pl(inferred_n, pl)


def _infer_regular_ll_from_grib_attrs(
    attrs: Mapping[str, Any],
    *,
    lon_step: float,
    lat_step: float,
) -> RegularLatLonGrid:
    ni = _int_attr(attrs, "GRIB_Ni", "Ni", "GRIB_Nx", "Nx")
    nj = _int_attr(attrs, "GRIB_Nj", "Nj", "GRIB_Ny", "Ny")
    npts = _int_attr(attrs, "GRIB_numberOfPoints", "numberOfPoints")
    lat_first = _float_attr(
        attrs,
        "GRIB_latitudeOfFirstGridPointInDegrees",
        "latitudeOfFirstGridPointInDegrees",
    )
    lat_last = _float_attr(
        attrs,
        "GRIB_latitudeOfLastGridPointInDegrees",
        "latitudeOfLastGridPointInDegrees",
    )
    lon_first = _float_attr(
        attrs,
        "GRIB_longitudeOfFirstGridPointInDegrees",
        "longitudeOfFirstGridPointInDegrees",
    )
    lon_last = _float_attr(
        attrs,
        "GRIB_longitudeOfLastGridPointInDegrees",
        "longitudeOfLastGridPointInDegrees",
    )
    j_scans_pos = _int_attr(attrs, "GRIB_jScansPositively", "jScansPositively")
    i_scans_neg = _int_attr(attrs, "GRIB_iScansNegatively", "iScansNegatively")

    if ni is not None and ni < 2:
        raise ValueError(f"regular_ll GRIB_Ni must be >= 2, got {ni}")
    if nj is not None and nj < 2:
        raise ValueError(f"regular_ll GRIB_Nj must be >= 2, got {nj}")
    if (
        ni is not None
        and nj is not None
        and npts is not None
        and int(npts) != int(ni) * int(nj)
    ):
        raise ValueError(
            f"regular_ll GRIB_numberOfPoints={npts} is inconsistent with Ni={ni}, Nj={nj}"
        )
    if j_scans_pos is not None and j_scans_pos not in (0, 1):
        raise ValueError(
            f"regular_ll GRIB_jScansPositively must be 0 or 1, got {j_scans_pos}"
        )
    if i_scans_neg is not None and i_scans_neg not in (0, 1):
        raise ValueError(
            f"regular_ll GRIB_iScansNegatively must be 0 or 1, got {i_scans_neg}"
        )

    n_lat_div = int(round(180.0 / lat_step))
    n_lon_div = int(round(360.0 / lon_step))
    divides_sphere = bool(
        n_lat_div > 0
        and n_lon_div > 0
        and np.isclose(n_lat_div * lat_step, 180.0, rtol=0.0, atol=1.0e-10)
        and np.isclose(n_lon_div * lon_step, 360.0, rtol=0.0, atol=1.0e-10)
    )

    if ni is not None and nj is not None:
        nlat, nlon = int(nj), int(ni)
    elif nj is not None and npts is not None and int(npts) % int(nj) == 0:
        nlat, nlon = int(nj), int(npts) // int(nj)
    elif ni is not None and npts is not None and int(npts) % int(ni) == 0:
        nlon, nlat = int(ni), int(npts) // int(ni)
    else:
        include_poles_glob = bool(
            divides_sphere
            and npts is not None
            and int(npts) == (n_lat_div + 1) * n_lon_div
        )
        nlat = (n_lat_div + 1) if include_poles_glob else n_lat_div
        nlon = n_lon_div
        if npts is not None and int(npts) != nlat * nlon:
            if lat_first is not None and lat_last is not None:
                nj_est = int(round(abs(lat_last - lat_first) / lat_step)) + 1
                if nj_est >= 2 and int(npts) % nj_est == 0:
                    nlat, nlon = nj_est, int(npts) // nj_est
            if int(npts) != nlat * nlon:
                raise ValueError(
                    f"regular_ll GRIB_numberOfPoints={npts} is inconsistent with grid steps "
                    f"({lat_step}, {lon_step})"
                )
        if nj is not None:
            nlat = int(nj)
        if ni is not None:
            nlon = int(ni)

    if nlat < 2 or nlon < 2:
        raise ValueError(
            f"regular_ll grid requires at least 2x2 points, got {nlat}x{nlon}"
        )

    if j_scans_pos is not None:
        j_pos = bool(j_scans_pos == 1)
        if lat_first is not None and lat_last is not None:
            if (j_pos and lat_last < lat_first - 1.0e-5) or (
                not j_pos and lat_last > lat_first + 1.0e-5
            ):
                raise ValueError(
                    f"regular_ll GRIB_jScansPositively={j_scans_pos} conflicts with "
                    f"latitude bounds ({lat_first}, {lat_last})"
                )
    elif lat_first is not None and lat_last is not None:
        j_pos = bool(lat_last > lat_first)
    elif lat_first is not None:
        j_pos = bool(lat_first < 0.0)
    elif lat_last is not None:
        j_pos = bool(lat_last > 0.0)
    else:
        j_pos = False

    if i_scans_neg is not None:
        i_neg = bool(i_scans_neg == 1)
    elif lon_first is not None and lon_last is not None:
        fwd_err = abs(
            ((lon_first + (nlon - 1) * lon_step - lon_last + 180.0) % 360.0) - 180.0
        )
        bwd_err = abs(
            ((lon_first - (nlon - 1) * lon_step - lon_last + 180.0) % 360.0) - 180.0
        )
        i_neg = bool(bwd_err < fwd_err and bwd_err <= max(1.0e-4, 1.0e-3 * lon_step))
    else:
        i_neg = False

    lon_tol = max(1.0e-3, 1.0e-2 * lon_step)
    lat_tol = max(1.0e-3, 1.0e-2 * lat_step)

    if (
        divides_sphere
        and nlon == n_lon_div
        and nlat in (n_lat_div, n_lat_div + 1)
        and not j_pos
        and not i_neg
    ):
        include_poles = nlat == n_lat_div + 1
        exp_lat_first = 90.0 if include_poles else 90.0 - 0.5 * lat_step
        exp_lat_last = -exp_lat_first
        if (lat_first is None or abs(lat_first - exp_lat_first) <= 1.0e-5) and (
            lat_last is None or abs(lat_last - exp_lat_last) <= 1.0e-5
        ):
            eff_lon_start = 0.0 if lon_first is None else lon_first
            if lon_last is not None:
                end_err = abs(
                    ((eff_lon_start + (nlon - 1) * lon_step - lon_last + 180.0) % 360.0)
                    - 180.0
                )
                if end_err > lon_tol:
                    raise ValueError(
                        f"regular_ll longitude bounds ({eff_lon_start}, {lon_last}) conflict "
                        f"with Ni={nlon}, dlon={lon_step}"
                    )
            return regular_latlon_grid(
                lat_step=lat_step,
                lon_step=lon_step,
                include_poles=include_poles,
                lon_start=eff_lon_start,
            )

    lat_step_signed = lat_step if j_pos else -lat_step
    if lat_first is not None:
        lat_arr = lat_first + np.arange(nlat, dtype=np.float64) * lat_step_signed
        if lat_last is not None and abs(lat_arr[-1] - lat_last) > lat_tol:
            raise ValueError(
                f"regular_ll latitude bounds ({lat_first}, {lat_last}) conflict with "
                f"Nj={nlat}, dlat={lat_step}, jScansPositively={int(j_pos)}"
            )
    elif lat_last is not None:
        lat_arr = (
            lat_last - np.arange(nlat - 1, -1, -1, dtype=np.float64) * lat_step_signed
        )
    else:
        if divides_sphere and nlat == n_lat_div + 1:
            lat_arr = 90.0 - np.arange(nlat, dtype=np.float64) * lat_step
            lat_arr[-1] = -90.0
        else:
            lat_arr = 90.0 - (np.arange(nlat, dtype=np.float64) + 0.5) * lat_step
        if j_pos:
            lat_arr = lat_arr[::-1].copy()

    lon_step_signed = -lon_step if i_neg else lon_step
    if lon_first is None and lon_last is not None:
        lon_arr = (
            lon_last - np.arange(nlon - 1, -1, -1, dtype=np.float64) * lon_step_signed
        )
    else:
        eff_lon_first = 0.0 if lon_first is None else float(lon_first)
        lon_arr = eff_lon_first + np.arange(nlon, dtype=np.float64) * lon_step_signed
        if lon_last is not None:
            end_err = abs(((lon_arr[-1] - lon_last + 180.0) % 360.0) - 180.0)
            if end_err > lon_tol:
                raise ValueError(
                    f"regular_ll longitude bounds ({eff_lon_first}, {lon_last}) conflict "
                    f"with Ni={nlon}, dlon={lon_step}, iScansNegatively={int(i_neg)}"
                )

    return regular_latlon_grid(latitudes=lat_arr, longitudes=lon_arr)


def _validate_regular_point_count(attrs: Mapping, n: int) -> None:
    number_of_points = _int_attr(attrs, "GRIB_numberOfPoints", "numberOfPoints")
    if number_of_points is None:
        return
    expected = 8 * int(n) * int(n)
    if int(number_of_points) != expected:
        raise ValueError(
            f"regular Gaussian point count {number_of_points} is inconsistent with F{n} "
            f"(expected {expected})"
        )


def _string_attr(attrs: Mapping, *names: str) -> str | None:
    value = _first_attr(attrs, *names)
    if value is None:
        return None
    return str(value).strip()


def _int_attr(attrs: Mapping, *names: str) -> int | None:
    value = _first_attr(attrs, *names)
    if value is None:
        return None
    arr = np.asarray(value)
    if arr.size != 1:
        raise ValueError(f"{names[0]} must be scalar")
    return int(arr.reshape(-1)[0])


def _float_attr(attrs: Mapping, *names: str) -> float | None:
    value = _first_attr(attrs, *names)
    if value is None:
        return None
    arr = np.asarray(value)
    if arr.size != 1:
        raise ValueError(f"{names[0]} must be scalar")
    return float(arr.reshape(-1)[0])


def _pl_attr(attrs: Mapping, *names: str) -> np.ndarray | None:
    value = _first_attr(attrs, *names)
    if value is None:
        return None
    arr = np.asarray(value, dtype=np.int64)
    if arr.ndim != 1:
        arr = arr.reshape(-1)
    return arr


def _first_attr(attrs: Mapping, *names: str):
    for name in names:
        if name in attrs:
            return attrs[name]
    return None


def _validate_unrotated_lambert_south_pole(
    south_pole_lat: float, south_pole_lon: float
) -> None:
    splat = float(south_pole_lat)
    splon = float(south_pole_lon)
    if not math.isfinite(splat) or not math.isfinite(splon):
        raise ValueError("Lambert: southern pole coordinates must be finite")
    lon_rem = splon % 360.0
    lon_zero = min(lon_rem, 360.0 - lon_rem) <= 1.0e-9
    lat_ok = abs(splat + 90.0) <= 1.0e-9 or abs(splat) <= 1.0e-9
    if not lon_zero or not lat_ok:
        raise ValueError(
            "Lambert: rotation (southern pole other than [-90, 0] or [0, 0]) is not supported"
        )


def _validate_unrotated_grid_orientation(
    orientation_of_grid: float | None, projection: str
) -> None:
    if orientation_of_grid is None:
        return
    ang = float(orientation_of_grid)
    if not math.isfinite(ang):
        raise ValueError(f"{projection}: orientation_of_grid must be finite")
    rem = ang % 360.0
    if min(rem, 360.0 - rem) > 1.0e-9:
        raise ValueError(
            f"{projection}: non-zero orientation_of_grid ({ang}) is not supported"
        )


@dataclass(frozen=True, slots=True)
class ProjectedGrid:
    """Regional meteorological map-projection grid specification.

    Supports regional and space-view map projections backed by Pure-Rust exact
    forward/inverse mappings and analytical local meridian rotation angles:

    - ``"lambert_conformal"`` (Lambert Conformal Conic — tangent or secant)
    - ``"lambert_lam"`` (GRIB2 GDT 3.33 Lambert Conformal Limited-Area Model)
    - ``"mercator"`` (Spherical Mercator)
    - ``"polar_stereographic"`` (North or South Polar Stereographic)
    - ``"rotated_latlon"`` (WMO GRIB2 / COSMO / HARMONIE Rotated Lat-Lon)
    - ``"laea"`` (Lambert Azimuthal Equal Area — spherical and ellipsoidal, GDT 3.140)
    - ``"transverse_mercator"`` (Transverse Mercator — Karney 2011 6th-order Krüger, GDT 3.12)
    - ``"albers"`` (Albers Equal-Area Conic — spherical and ellipsoidal, GDT 3.31)
    - ``"space_view"`` (Geostationary Satellite View — spherical and ellipsoidal, GDT 3.90)
    """

    projection: str
    nx: int
    ny: int
    dx: float = 0.0
    dy: float = 0.0
    x0: float = 0.0
    y0: float = 0.0
    lat1: float | None = None
    lat2: float | None = None
    lat0: float = 0.0
    lon0: float = 0.0
    lat_ts: float = 0.0
    north_pole: bool = True
    south_pole_lat: float = -90.0
    south_pole_lon: float = 0.0
    angle_of_rotation: float = 0.0
    rlat_start: float = 0.0
    rlon_start: float = 0.0
    dlat: float = 0.0
    dlon: float = 0.0
    earth_radius: float = EARTH_RADIUS_ECMWF
    name: str | None = None
    altitude: float = 35_785_831.0
    sweep_axis: str = "y"
    semi_major_axis: float | None = None
    semi_minor_axis: float | None = None
    k0: float = 1.0

    def __post_init__(self) -> None:
        if int(self.nx) <= 0 or int(self.ny) <= 0:
            raise ValueError("ProjectedGrid nx and ny must be positive integers")
        if self.projection not in {
            "lambert_conformal",
            "lambert_lam",
            "mercator",
            "polar_stereographic",
            "rotated_latlon",
            "laea",
            "transverse_mercator",
            "albers",
            "space_view",
        }:
            raise ValueError(f"unsupported projection: {self.projection!r}")
        if self.projection in {"lambert_conformal", "lambert_lam"}:
            _validate_unrotated_lambert_south_pole(
                self.south_pole_lat, self.south_pole_lon
            )
            if (
                not math.isfinite(float(self.angle_of_rotation))
                or abs(float(self.angle_of_rotation)) > 1.0e-9
            ):
                raise ValueError(
                    "Lambert: rotation (non-zero angle_of_rotation) is not supported"
                )
        if not math.isfinite(float(self.k0)) or float(self.k0) <= 0.0:
            raise ValueError(
                f"ProjectedGrid scale factor k0 must be finite and > 0, got {self.k0}"
            )
        sweep = str(self.sweep_axis).strip().lower()
        if sweep not in {"x", "y"}:
            raise ValueError(f"sweep_axis must be 'x' or 'y', got {self.sweep_axis!r}")
        if sweep != self.sweep_axis:
            object.__setattr__(self, "sweep_axis", sweep)
        if self.projection == "space_view" and (
            not math.isfinite(float(self.altitude)) or float(self.altitude) <= 0.0
        ):
            raise ValueError("space_view altitude must be positive and finite")
        eff_a = (
            float(self.semi_major_axis)
            if self.semi_major_axis is not None
            else float(self.earth_radius)
        )
        eff_b = (
            float(self.semi_minor_axis) if self.semi_minor_axis is not None else eff_a
        )
        if (
            not math.isfinite(eff_a)
            or eff_a <= 0.0
            or not math.isfinite(eff_b)
            or eff_b <= 0.0
        ):
            raise ValueError(
                "earth_radius, semi_major_axis, and semi_minor_axis must be positive"
            )
        if eff_b > eff_a * (1.0 + 1.0e-12):
            raise ValueError("semi_minor_axis cannot exceed semi_major_axis")

    @classmethod
    def laea(
        cls,
        *,
        nx: int,
        ny: int,
        dx: float,
        dy: float | None = None,
        lat0: float = 0.0,
        lon0: float = 0.0,
        x0: float | None = None,
        y0: float | None = None,
        earth_radius: float = EARTH_RADIUS_ECMWF,
        semi_major_axis: float | None = None,
        semi_minor_axis: float | None = None,
        name: str | None = None,
    ) -> ProjectedGrid:
        """Construct a Lambert Azimuthal Equal Area (WMO GDT 3.140) :class:`ProjectedGrid`.

        Supports spherical (``earth_radius``) and ellipsoidal (``semi_major_axis`` /
        ``semi_minor_axis``) Snyder forward/inverse equations; ``x0``/``y0`` default to
        centering the grid around ``(lat0, lon0)``.
        """
        eff_dy = float(dx) if dy is None else float(dy)
        eff_x0 = -0.5 * (int(nx) - 1) * float(dx) if x0 is None else float(x0)
        eff_y0 = -0.5 * (int(ny) - 1) * eff_dy if y0 is None else float(y0)
        return cls(
            projection="laea",
            nx=int(nx),
            ny=int(ny),
            dx=float(dx),
            dy=eff_dy,
            x0=eff_x0,
            y0=eff_y0,
            lat0=float(lat0),
            lon0=float(lon0),
            earth_radius=float(earth_radius),
            semi_major_axis=None if semi_major_axis is None else float(semi_major_axis),
            semi_minor_axis=None if semi_minor_axis is None else float(semi_minor_axis),
            name=name,
        )

    @classmethod
    def space_view(
        cls,
        *,
        nx: int,
        ny: int,
        dx: float,
        dy: float | None = None,
        sat_lon: float = 0.0,
        sat_lat: float = 0.0,
        altitude: float = 35_785_831.0,
        sweep_axis: str = "y",
        x0: float | None = None,
        y0: float | None = None,
        earth_radius: float = EARTH_RADIUS_ECMWF,
        semi_major_axis: float | None = None,
        semi_minor_axis: float | None = None,
        name: str | None = None,
    ) -> ProjectedGrid:
        """Construct a Geostationary Satellite View (WMO GDT 3.90) :class:`ProjectedGrid`.

        ``dx``, ``dy``, ``x0``, and ``y0`` specify satellite scanning angles in radians,
        ``sweep_axis`` selects ``"x"`` (GOES-R) or ``"y"`` (Meteosat SEVIRI/MTG) gimbal
        sweep order, and ``altitude`` is height above the sub-satellite surface in meters.
        Off-disk pixels yield ``NaN`` coordinates (query via :meth:`earth_disk_mask`).
        """
        eff_dy = float(dx) if dy is None else float(dy)
        eff_x0 = -0.5 * (int(nx) - 1) * float(dx) if x0 is None else float(x0)
        eff_y0 = -0.5 * (int(ny) - 1) * eff_dy if y0 is None else float(y0)
        return cls(
            projection="space_view",
            nx=int(nx),
            ny=int(ny),
            dx=float(dx),
            dy=eff_dy,
            x0=eff_x0,
            y0=eff_y0,
            lat0=float(sat_lat),
            lon0=float(sat_lon),
            altitude=float(altitude),
            sweep_axis=str(sweep_axis).strip().lower(),
            earth_radius=float(earth_radius),
            semi_major_axis=None if semi_major_axis is None else float(semi_major_axis),
            semi_minor_axis=None if semi_minor_axis is None else float(semi_minor_axis),
            name=name,
        )

    @property
    def is_reduced(self) -> bool:
        return False

    @property
    def is_regular_ll(self) -> bool:
        return False

    @property
    def is_projected(self) -> bool:
        return True

    @property
    def kind(self) -> str:
        return self.projection

    @property
    def shape(self) -> tuple[int, int]:
        return (int(self.ny), int(self.nx))

    @property
    def size(self) -> int:
        return int(self.ny) * int(self.nx)

    @property
    def display_name(self) -> str:
        """Human-readable label (explicit ``name`` or ``{projection}({ny}x{nx})``)."""
        if self.name:
            return self.name
        return f"{self.projection}({self.ny}x{self.nx})"

    def x_values(self) -> np.ndarray:
        """Return 1D x-coordinates (meters; radians for ``space_view``; rotated lon deg for ``rotated_latlon``)."""
        if self.projection == "rotated_latlon":
            return self.rlon_start + np.arange(self.nx, dtype=np.float64) * self.dlon
        return self.x0 + np.arange(self.nx, dtype=np.float64) * self.dx

    def y_values(self) -> np.ndarray:
        """Return 1D y-coordinates (meters; radians for ``space_view``; rotated lat deg for ``rotated_latlon``)."""
        if self.projection == "rotated_latlon":
            return self.rlat_start + np.arange(self.ny, dtype=np.float64) * self.dlat
        return self.y0 + np.arange(self.ny, dtype=np.float64) * self.dy

    def latlon_and_rotation(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return cached ``(lats_deg, lons_deg, cos_alpha, sin_alpha, map_factor)`` of shape ``(ny, nx)``."""
        return _cached_projected_geometry(self)

    def lat_values(self) -> np.ndarray:
        """Return 2D geographic latitudes in degrees of shape ``(ny, nx)``."""
        return self.latlon_and_rotation()[0].copy()

    def lon_values(self) -> np.ndarray:
        """Return 2D geographic longitudes in degrees ``[0, 360)`` of shape ``(ny, nx)``."""
        return self.latlon_and_rotation()[1].copy()

    def rotation_angles(self) -> tuple[np.ndarray, np.ndarray]:
        """Return 2D ``(cos_alpha, sin_alpha)`` local meridian wind-rotation cosines ``(ny, nx)``.

        Satisfies ``u_geo = cos_alpha * u_grid - sin_alpha * v_grid``,
        ``v_geo = sin_alpha * u_grid + cos_alpha * v_grid`` via :func:`rotate_vector_field_kernel`.
        """
        _, _, ca, sa, _ = self.latlon_and_rotation()
        return ca.copy(), sa.copy()

    def map_factor(self) -> np.ndarray:
        """Return 2D map scale factor (or ``sqrt(h * k)``) of shape ``(ny, nx)``."""
        return self.latlon_and_rotation()[4].copy()

    def scale_factors(self) -> tuple[np.ndarray, np.ndarray]:
        """Return 2D principal map scale factors ``(h, k)`` of shape ``(ny, nx)``."""
        fn = _load_projection_fn("projected_grid_scale_factors")
        h, k = fn(
            self.projection,
            int(self.nx),
            int(self.ny),
            float(self.dx),
            float(self.dy),
            float(self.x0),
            float(self.y0),
            self.lat1,
            self.lat2,
            float(self.lat0),
            float(self.lon0),
            float(self.lat_ts),
            bool(self.north_pole),
            float(self.south_pole_lat),
            float(self.south_pole_lon),
            float(self.angle_of_rotation),
            float(self.rlat_start),
            float(self.rlon_start),
            float(self.dlat),
            float(self.dlon),
            float(self.earth_radius),
            float(self.altitude),
            str(self.sweep_axis),
            self.semi_major_axis,
            self.semi_minor_axis,
            float(self.k0),
        )
        return np.asarray(h, dtype=np.float64), np.asarray(k, dtype=np.float64)

    def earth_disk_mask(self) -> np.ndarray:
        """Return 2D boolean mask ``(ny, nx)`` of valid-domain points with finite coordinates."""
        if self.projection not in {"space_view", "albers", "laea"}:
            return np.ones(self.shape, dtype=bool)
        lats, lons, _, _, _ = self.latlon_and_rotation()
        return np.isfinite(lats) & np.isfinite(lons)

    def forward(self, lats_deg, lons_deg) -> tuple[np.ndarray, np.ndarray]:
        """Forward map geographic ``(lats_deg, lons_deg)`` to projection ``(x, y)``."""
        fn = _load_projection_fn("projected_grid_forward")
        return fn(
            self.projection,
            np.asarray(lats_deg, dtype=np.float64),
            np.asarray(lons_deg, dtype=np.float64),
            int(self.nx),
            int(self.ny),
            float(self.dx),
            float(self.dy),
            float(self.x0),
            float(self.y0),
            self.lat1,
            self.lat2,
            float(self.lat0),
            float(self.lon0),
            float(self.lat_ts),
            bool(self.north_pole),
            float(self.south_pole_lat),
            float(self.south_pole_lon),
            float(self.angle_of_rotation),
            float(self.rlat_start),
            float(self.rlon_start),
            float(self.dlat),
            float(self.dlon),
            float(self.earth_radius),
            float(self.altitude),
            str(self.sweep_axis),
            self.semi_major_axis,
            self.semi_minor_axis,
            float(self.k0),
        )

    def inverse(self, xs, ys) -> tuple[np.ndarray, np.ndarray]:
        """Inverse map projection coordinates ``(x, y)`` to geographic ``(lats_deg, lons_deg)``."""
        fn = _load_projection_fn("projected_grid_inverse")
        return fn(
            self.projection,
            np.asarray(xs, dtype=np.float64),
            np.asarray(ys, dtype=np.float64),
            int(self.nx),
            int(self.ny),
            float(self.dx),
            float(self.dy),
            float(self.x0),
            float(self.y0),
            self.lat1,
            self.lat2,
            float(self.lat0),
            float(self.lon0),
            float(self.lat_ts),
            bool(self.north_pole),
            float(self.south_pole_lat),
            float(self.south_pole_lon),
            float(self.angle_of_rotation),
            float(self.rlat_start),
            float(self.rlon_start),
            float(self.dlat),
            float(self.dlon),
            float(self.earth_radius),
            float(self.altitude),
            str(self.sweep_axis),
            self.semi_major_axis,
            self.semi_minor_axis,
            float(self.k0),
        )

    def to_cf_grid_mapping(self) -> dict[str, object]:
        """Return a CF-1.8 compliant ``grid_mapping`` attribute dictionary.

        Translates GRIB2 south-pole coordinates on ``rotated_latlon`` into CF-1.8
        ``grid_north_pole_latitude`` / ``grid_north_pole_longitude``, emits
        ``semi_major_axis`` / ``semi_minor_axis`` when ellipsoid axes are configured
        (or ``earth_radius`` for spheres), and raises ``ValueError`` if ``space_view``
        has non-zero ``sat_lat`` (since CF-1.8 ``geostationary`` requires an equatorial satellite).
        """
        eff_a = (
            float(self.semi_major_axis)
            if self.semi_major_axis is not None
            else float(self.earth_radius)
        )
        eff_b = (
            float(self.semi_minor_axis) if self.semi_minor_axis is not None else eff_a
        )
        ellipsoid: dict[str, object]
        if self.semi_major_axis is not None or self.semi_minor_axis is not None:
            ellipsoid = {"semi_major_axis": eff_a, "semi_minor_axis": eff_b}
        else:
            ellipsoid = {"earth_radius": float(self.earth_radius)}
        e2 = max(0.0, 1.0 - (eff_b / eff_a) ** 2)
        ecc = math.sqrt(e2)

        if self.projection == "laea":
            return {
                "grid_mapping_name": "lambert_azimuthal_equal_area",
                "latitude_of_projection_origin": float(self.lat0),
                "longitude_of_projection_origin": float(self.lon0),
                "false_easting": 0.0,
                "false_northing": 0.0,
                **ellipsoid,
            }
        if self.projection == "space_view":
            if abs(float(self.lat0)) > 1.0e-12:
                raise ValueError(
                    "CF-1.8 'geostationary' grid_mapping requires sat_lat == 0.0 "
                    f"(equatorial orbit); got sat_lat={self.lat0!r}"
                )
            return {
                "grid_mapping_name": "geostationary",
                "latitude_of_projection_origin": 0.0,
                "longitude_of_projection_origin": float(self.lon0),
                "perspective_point_height": float(self.altitude),
                "sweep_angle_axis": str(self.sweep_axis),
                "false_easting": 0.0,
                "false_northing": 0.0,
                **ellipsoid,
            }
        if self.projection in {"lambert_conformal", "lambert_lam"}:
            l1 = float(self.lat1 if self.lat1 is not None else self.lat0)
            l2 = float(self.lat2 if self.lat2 is not None else l1)
            return {
                "grid_mapping_name": "lambert_conformal_conic",
                "standard_parallel": (l1, l1) if l1 == l2 else (l1, l2),
                "latitude_of_projection_origin": float(self.lat0),
                "longitude_of_central_meridian": float(self.lon0),
                "false_easting": 0.0,
                "false_northing": 0.0,
                **ellipsoid,
            }
        if self.projection == "transverse_mercator":
            return {
                "grid_mapping_name": "transverse_mercator",
                "scale_factor_at_central_meridian": float(self.k0),
                "longitude_of_central_meridian": float(self.lon0),
                "latitude_of_projection_origin": float(self.lat0),
                "false_easting": 0.0,
                "false_northing": 0.0,
                **ellipsoid,
            }
        if self.projection == "albers":
            l1 = float(self.lat1 if self.lat1 is not None else self.lat0)
            l2 = float(self.lat2 if self.lat2 is not None else l1)
            return {
                "grid_mapping_name": "albers_conical_equal_area",
                "standard_parallel": (l1, l1) if l1 == l2 else (l1, l2),
                "latitude_of_projection_origin": float(self.lat0),
                "longitude_of_central_meridian": float(self.lon0),
                "false_easting": 0.0,
                "false_northing": 0.0,
                **ellipsoid,
            }
        if self.projection == "mercator":
            if float(self.lat0) != 0.0:
                phi_ts = math.radians(float(self.lat_ts))
                phi0 = math.radians(float(self.lat0))
                k0_m = math.cos(phi_ts) / math.sqrt(1.0 - e2 * math.sin(phi_ts) ** 2)
                ak0 = eff_a * k0_m
                psi0 = math.log(math.tan(0.25 * math.pi + 0.5 * phi0))
                if ecc >= 1.0e-12:
                    psi0 -= ecc * math.atanh(ecc * math.sin(phi0))
                y_off = ak0 * psi0
                false_northing = 0.0 if y_off == 0.0 else float(-y_off)
            else:
                false_northing = 0.0
            return {
                "grid_mapping_name": "mercator",
                "standard_parallel": float(self.lat_ts),
                "longitude_of_projection_origin": float(self.lon0),
                "false_easting": 0.0,
                "false_northing": false_northing,
                **ellipsoid,
            }
        if self.projection == "polar_stereographic":
            hemi = 1.0 if self.north_pole else -1.0
            ps_scale_param: dict[str, object]
            if hemi * float(self.lat_ts) <= 0.0:
                phi_ts = math.radians(float(self.lat_ts))
                if ecc < 1.0e-12:
                    k0_ps = 0.5 * (1.0 + hemi * math.sin(phi_ts))
                else:
                    sin_ts = math.sin(phi_ts)
                    m_c = math.cos(phi_ts) / math.sqrt(1.0 - e2 * sin_ts * sin_ts)
                    es = ecc * hemi * sin_ts
                    t_c = math.tan(0.25 * math.pi - 0.5 * hemi * phi_ts) / (
                        (1.0 - es) / (1.0 + es)
                    ) ** (0.5 * ecc)
                    e_factor = math.sqrt(
                        ((1.0 + ecc) ** (1.0 + ecc)) * ((1.0 - ecc) ** (1.0 - ecc))
                    )
                    k0_ps = 0.5 * (m_c / t_c) * e_factor
                ps_scale_param = {"scale_factor_at_projection_origin": float(k0_ps)}
            else:
                ps_scale_param = {"standard_parallel": float(self.lat_ts)}
            return {
                "grid_mapping_name": "polar_stereographic",
                "latitude_of_projection_origin": 90.0 if self.north_pole else -90.0,
                "straight_vertical_longitude_from_pole": float(self.lon0),
                **ps_scale_param,
                "false_easting": 0.0,
                "false_northing": 0.0,
                **ellipsoid,
            }
        return {
            "grid_mapping_name": "rotated_latitude_longitude",
            "grid_north_pole_latitude": float(-self.south_pole_lat),
            "grid_north_pole_longitude": float(
                _normalize_grib_lon(self.south_pole_lon + 180.0)
            ),
            "north_pole_grid_longitude": float(self.angle_of_rotation),
            **ellipsoid,
        }

    def to_grib_attrs(self) -> dict[str, object]:
        """Return GRIB2/CF-style projection metadata attributes for xarray outputs."""
        grib_type = {
            "lambert_conformal": "lambert",
            "lambert_lam": "lambert_lam",
            "mercator": "mercator",
            "polar_stereographic": "polar_stereographic",
            "rotated_latlon": "rotated_ll",
            "laea": "lambert_azimuthal_equal_area",
            "transverse_mercator": "transverse_mercator",
            "albers": "albers",
            "space_view": "space_view",
        }[self.projection]
        attrs: dict[str, object] = {
            "GRIB_gridType": grib_type,
            "GRIB_Nx": int(self.nx),
            "GRIB_Ny": int(self.ny),
            "GRIB_Ni": int(self.nx),
            "GRIB_Nj": int(self.ny),
            "GRIB_numberOfPoints": int(self.size),
            "fullpos_projection": self.projection,
        }
        if self.projection in {"lambert_conformal", "lambert_lam"}:
            attrs["GRIB_LaDInDegrees"] = float(self.lat0)
            attrs["GRIB_Latin1InDegrees"] = float(
                self.lat1 if self.lat1 is not None else self.lat0
            )
            attrs["GRIB_Latin2InDegrees"] = float(
                self.lat2
                if self.lat2 is not None
                else (self.lat1 if self.lat1 is not None else self.lat0)
            )
            attrs["GRIB_LoVInDegrees"] = float(self.lon0)
            attrs["GRIB_DxInMetres"] = float(abs(self.dx))
            attrs["GRIB_DyInMetres"] = float(abs(self.dy))
            attrs["GRIB_iScansNegatively"] = 0 if self.dx >= 0.0 else 1
            attrs["GRIB_jScansPositively"] = 1 if self.dy > 0.0 else 0
            if self.projection == "lambert_lam":
                attrs["GRIB_latitudeOfSouthernPoleInDegrees"] = float(
                    self.south_pole_lat
                )
                attrs["GRIB_longitudeOfSouthernPoleInDegrees"] = float(
                    self.south_pole_lon
                )
                attrs["GRIB_angleOfRotationInDegrees"] = float(self.angle_of_rotation)
        elif self.projection == "transverse_mercator":
            attrs["GRIB_LaDInDegrees"] = float(self.lat0)
            attrs["GRIB_LoVInDegrees"] = float(self.lon0)
            attrs["GRIB_scaleFactorAtReferencePoint"] = float(self.k0)
            attrs["GRIB_DiInMetres"] = float(abs(self.dx))
            attrs["GRIB_DjInMetres"] = float(abs(self.dy))
            attrs["GRIB_iScansNegatively"] = 0 if self.dx >= 0.0 else 1
            attrs["GRIB_jScansPositively"] = 1 if self.dy > 0.0 else 0
        elif self.projection == "albers":
            attrs["GRIB_LaDInDegrees"] = float(self.lat0)
            attrs["GRIB_Latin1InDegrees"] = float(
                self.lat1 if self.lat1 is not None else self.lat0
            )
            attrs["GRIB_Latin2InDegrees"] = float(
                self.lat2
                if self.lat2 is not None
                else (self.lat1 if self.lat1 is not None else self.lat0)
            )
            attrs["GRIB_LoVInDegrees"] = float(self.lon0)
            attrs["GRIB_DxInMetres"] = float(abs(self.dx))
            attrs["GRIB_DyInMetres"] = float(abs(self.dy))
            attrs["GRIB_iScansNegatively"] = 0 if self.dx >= 0.0 else 1
            attrs["GRIB_jScansPositively"] = 1 if self.dy > 0.0 else 0
        elif self.projection == "mercator":
            attrs["GRIB_LaDInDegrees"] = float(self.lat_ts)
            attrs["GRIB_LoVInDegrees"] = float(self.lon0)
            attrs["GRIB_DiInMetres"] = float(abs(self.dx))
            attrs["GRIB_DjInMetres"] = float(abs(self.dy))
            attrs["GRIB_iScansNegatively"] = 0 if self.dx >= 0.0 else 1
            attrs["GRIB_jScansPositively"] = 1 if self.dy > 0.0 else 0
        elif self.projection == "polar_stereographic":
            attrs["GRIB_LaDInDegrees"] = float(self.lat_ts)
            attrs["GRIB_orientationOfTheGridInDegrees"] = float(self.lon0)
            attrs["GRIB_projectionCentreFlag"] = 0 if self.north_pole else 128
            attrs["GRIB_DxInMetres"] = float(abs(self.dx))
            attrs["GRIB_DyInMetres"] = float(abs(self.dy))
            attrs["GRIB_iScansNegatively"] = 0 if self.dx >= 0.0 else 1
            attrs["GRIB_jScansPositively"] = 1 if self.dy > 0.0 else 0
        elif self.projection == "rotated_latlon":
            attrs["GRIB_latitudeOfSouthernPoleInDegrees"] = float(self.south_pole_lat)
            attrs["GRIB_longitudeOfSouthernPoleInDegrees"] = float(self.south_pole_lon)
            attrs["GRIB_angleOfRotationInDegrees"] = float(self.angle_of_rotation)
            attrs["GRIB_iDirectionIncrementInDegrees"] = float(abs(self.dlon))
            attrs["GRIB_jDirectionIncrementInDegrees"] = float(abs(self.dlat))
            attrs["GRIB_latitudeOfFirstGridPointInDegrees"] = float(self.rlat_start)
            attrs["GRIB_latitudeOfLastGridPointInDegrees"] = float(
                self.rlat_start + (self.ny - 1) * self.dlat
            )
            attrs["GRIB_longitudeOfFirstGridPointInDegrees"] = _normalize_grib_lon(
                self.rlon_start
            )
            attrs["GRIB_longitudeOfLastGridPointInDegrees"] = _normalize_grib_lon(
                self.rlon_start + (self.nx - 1) * self.dlon
            )
            attrs["GRIB_iScansNegatively"] = 0 if self.dlon >= 0.0 else 1
            attrs["GRIB_jScansPositively"] = 1 if self.dlat > 0.0 else 0
        elif self.projection == "laea":
            attrs["GRIB_standardParallelInDegrees"] = float(self.lat0)
            attrs["GRIB_centralLongitudeInDegrees"] = float(self.lon0)
            attrs["GRIB_DxInMetres"] = float(abs(self.dx))
            attrs["GRIB_DyInMetres"] = float(abs(self.dy))
            attrs["GRIB_iScansNegatively"] = 0 if self.dx >= 0.0 else 1
            attrs["GRIB_jScansPositively"] = 1 if self.dy > 0.0 else 0
        elif self.projection == "space_view":
            eff_a = (
                float(self.semi_major_axis)
                if self.semi_major_axis is not None
                else float(self.earth_radius)
            )
            eff_b = (
                float(self.semi_minor_axis)
                if self.semi_minor_axis is not None
                else eff_a
            )
            nr = (eff_a + float(self.altitude)) / eff_a
            earth_ang_diam = 2.0 * math.asin(min(1.0, 1.0 / nr))
            grib_dx = (
                max(1, int(round(earth_ang_diam / abs(self.dx))))
                if abs(self.dx) > 0.0
                else int(self.nx)
            )
            grib_dy = (
                max(1, int(round((eff_b / eff_a) * earth_ang_diam / abs(self.dy))))
                if abs(self.dy) > 0.0
                else int(self.ny)
            )
            xp = (
                -float(self.x0) / float(self.dx)
                if abs(self.dx) > 0.0
                else 0.5 * (self.nx - 1)
            )
            yp = (
                -float(self.y0) / float(self.dy)
                if abs(self.dy) > 0.0
                else 0.5 * (self.ny - 1)
            )
            attrs["GRIB_LapInDegrees"] = float(self.lat0)
            attrs["GRIB_LopInDegrees"] = float(self.lon0)
            attrs["GRIB_NrInRadiusOfEarth"] = float(nr)
            attrs["GRIB_XpInGridLengths"] = float(xp)
            attrs["GRIB_YpInGridLengths"] = float(yp)
            attrs["GRIB_Xo"] = 0
            attrs["GRIB_Yo"] = 0
            attrs["GRIB_dx"] = int(grib_dx)
            attrs["GRIB_dy"] = int(grib_dy)
            attrs["GRIB_orientationOfTheGridInDegrees"] = 0.0
            attrs["GRIB_iScansNegatively"] = 0 if self.dx >= 0.0 else 1
            attrs["GRIB_jScansPositively"] = 1 if self.dy > 0.0 else 0
            attrs["fullpos_sweep_axis"] = str(self.sweep_axis)
        return attrs


_PROJECTION_FN_CACHE: dict[str, object] = {}


def _load_projection_fn(name: str):
    cached = _PROJECTION_FN_CACHE.get(name)
    if cached is not None:
        return cached
    try:
        mod = import_module("fullpos._ectrans")
        fn = getattr(mod, name, None)
        if fn is not None:
            _PROJECTION_FN_CACHE[name] = fn
            return fn
    except Exception:
        pass
    mod = import_module("fullpos._fullpos_rs")
    fn = getattr(mod, name)
    _PROJECTION_FN_CACHE[name] = fn
    return fn


@lru_cache(maxsize=16)
def _cached_projected_geometry(
    grid: ProjectedGrid,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    fn = _load_projection_fn("projected_grid_latlon_and_rotation")
    result = fn(
        grid.projection,
        int(grid.nx),
        int(grid.ny),
        float(grid.dx),
        float(grid.dy),
        float(grid.x0),
        float(grid.y0),
        grid.lat1,
        grid.lat2,
        float(grid.lat0),
        float(grid.lon0),
        float(grid.lat_ts),
        bool(grid.north_pole),
        float(grid.south_pole_lat),
        float(grid.south_pole_lon),
        float(grid.angle_of_rotation),
        float(grid.rlat_start),
        float(grid.rlon_start),
        float(grid.dlat),
        float(grid.dlon),
        float(grid.earth_radius),
        float(grid.altitude),
        str(grid.sweep_axis),
        grid.semi_major_axis,
        grid.semi_minor_axis,
        float(grid.k0),
    )
    arrays = tuple(np.asarray(arr, dtype=np.float64) for arr in result)
    for arr in arrays:
        arr.setflags(write=False)
    return arrays  # type: ignore[return-value]


def is_projected_grid(grid: object) -> bool:
    """Return ``True`` when ``grid`` is a regional :class:`ProjectedGrid`."""
    return isinstance(grid, ProjectedGrid)


def lambert_conformal_grid(
    *,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    lat1: float,
    lat2: float | None = None,
    lat0: float | None = None,
    lon0: float = 0.0,
    x0: float | None = None,
    y0: float | None = None,
    south_pole_lat: float = -90.0,
    south_pole_lon: float = 0.0,
    earth_radius: float = EARTH_RADIUS_ECMWF,
    semi_major_axis: float | None = None,
    semi_minor_axis: float | None = None,
    name: str | None = None,
) -> ProjectedGrid:
    """Construct a spherical or ellipsoidal Lambert Conformal Conic :class:`ProjectedGrid` (tangent if ``lat2 is None``, else secant).

    ``lat0`` defaults to ``0.5 * (lat1 + lat2)`` and ``x0``/``y0`` default to centering
    around ``(lat0, lon0)``.
    """
    eff_lat2 = float(lat1) if lat2 is None else float(lat2)
    eff_lat0 = 0.5 * (float(lat1) + eff_lat2) if lat0 is None else float(lat0)
    eff_x0 = -0.5 * (int(nx) - 1) * float(dx) if x0 is None else float(x0)
    eff_y0 = -0.5 * (int(ny) - 1) * float(dy) if y0 is None else float(y0)
    return ProjectedGrid(
        projection="lambert_conformal",
        nx=int(nx),
        ny=int(ny),
        dx=float(dx),
        dy=float(dy),
        x0=eff_x0,
        y0=eff_y0,
        lat1=float(lat1),
        lat2=eff_lat2,
        lat0=eff_lat0,
        lon0=float(lon0),
        south_pole_lat=float(south_pole_lat),
        south_pole_lon=float(south_pole_lon),
        earth_radius=float(earth_radius),
        semi_major_axis=None if semi_major_axis is None else float(semi_major_axis),
        semi_minor_axis=None if semi_minor_axis is None else float(semi_minor_axis),
        name=name,
    )


def lambert_lam_grid(
    *,
    nx: int,
    ny: int,
    dx: float,
    dy: float | None = None,
    lat1: float,
    lat2: float | None = None,
    lat0: float | None = None,
    lon0: float = 0.0,
    x0: float | None = None,
    y0: float | None = None,
    south_pole_lat: float = -90.0,
    south_pole_lon: float = 0.0,
    angle_of_rotation: float = 0.0,
    earth_radius: float = EARTH_RADIUS_ECMWF,
    semi_major_axis: float | None = None,
    semi_minor_axis: float | None = None,
    name: str | None = None,
) -> ProjectedGrid:
    """Construct a WMO GRIB2 GDT 3.33 ``lambert_lam`` :class:`ProjectedGrid`."""
    eff_lat2 = float(lat1) if lat2 is None else float(lat2)
    eff_lat0 = 0.5 * (float(lat1) + eff_lat2) if lat0 is None else float(lat0)
    eff_dy = float(dx) if dy is None else float(dy)
    eff_x0 = -0.5 * (int(nx) - 1) * float(dx) if x0 is None else float(x0)
    eff_y0 = -0.5 * (int(ny) - 1) * eff_dy if y0 is None else float(y0)
    return ProjectedGrid(
        projection="lambert_lam",
        nx=int(nx),
        ny=int(ny),
        dx=float(dx),
        dy=eff_dy,
        x0=eff_x0,
        y0=eff_y0,
        lat1=float(lat1),
        lat2=eff_lat2,
        lat0=eff_lat0,
        lon0=float(lon0),
        south_pole_lat=float(south_pole_lat),
        south_pole_lon=float(south_pole_lon),
        angle_of_rotation=float(angle_of_rotation),
        earth_radius=float(earth_radius),
        semi_major_axis=None if semi_major_axis is None else float(semi_major_axis),
        semi_minor_axis=None if semi_minor_axis is None else float(semi_minor_axis),
        name=name,
    )


def transverse_mercator_grid(
    *,
    nx: int,
    ny: int,
    dx: float,
    dy: float | None = None,
    lat0: float = 0.0,
    lon0: float = 0.0,
    k0: float = 1.0,
    x0: float | None = None,
    y0: float | None = None,
    earth_radius: float = EARTH_RADIUS_ECMWF,
    semi_major_axis: float | None = None,
    semi_minor_axis: float | None = None,
    name: str | None = None,
) -> ProjectedGrid:
    """Construct a spherical or ellipsoidal Transverse Mercator (GDT 3.12) :class:`ProjectedGrid`."""
    eff_dy = float(dx) if dy is None else float(dy)
    eff_x0 = -0.5 * (int(nx) - 1) * float(dx) if x0 is None else float(x0)
    eff_y0 = -0.5 * (int(ny) - 1) * eff_dy if y0 is None else float(y0)
    return ProjectedGrid(
        projection="transverse_mercator",
        nx=int(nx),
        ny=int(ny),
        dx=float(dx),
        dy=eff_dy,
        x0=eff_x0,
        y0=eff_y0,
        lat0=float(lat0),
        lon0=float(lon0),
        k0=float(k0),
        earth_radius=float(earth_radius),
        semi_major_axis=None if semi_major_axis is None else float(semi_major_axis),
        semi_minor_axis=None if semi_minor_axis is None else float(semi_minor_axis),
        name=name,
    )


def albers_grid(
    *,
    nx: int,
    ny: int,
    dx: float,
    dy: float | None = None,
    lat1: float,
    lat2: float | None = None,
    lat0: float | None = None,
    lon0: float = 0.0,
    x0: float | None = None,
    y0: float | None = None,
    earth_radius: float = EARTH_RADIUS_ECMWF,
    semi_major_axis: float | None = None,
    semi_minor_axis: float | None = None,
    name: str | None = None,
) -> ProjectedGrid:
    """Construct a spherical or ellipsoidal Albers Equal-Area Conic (GDT 3.31) :class:`ProjectedGrid`."""
    eff_lat2 = float(lat1) if lat2 is None else float(lat2)
    eff_lat0 = 0.5 * (float(lat1) + eff_lat2) if lat0 is None else float(lat0)
    eff_dy = float(dx) if dy is None else float(dy)
    eff_x0 = -0.5 * (int(nx) - 1) * float(dx) if x0 is None else float(x0)
    eff_y0 = -0.5 * (int(ny) - 1) * eff_dy if y0 is None else float(y0)
    return ProjectedGrid(
        projection="albers",
        nx=int(nx),
        ny=int(ny),
        dx=float(dx),
        dy=eff_dy,
        x0=eff_x0,
        y0=eff_y0,
        lat1=float(lat1),
        lat2=eff_lat2,
        lat0=eff_lat0,
        lon0=float(lon0),
        earth_radius=float(earth_radius),
        semi_major_axis=None if semi_major_axis is None else float(semi_major_axis),
        semi_minor_axis=None if semi_minor_axis is None else float(semi_minor_axis),
        name=name,
    )


def mercator_grid(
    *,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    lat_ts: float = 0.0,
    lat0: float = 0.0,
    lon0: float = 0.0,
    x0: float | None = None,
    y0: float | None = None,
    earth_radius: float = EARTH_RADIUS_ECMWF,
    semi_major_axis: float | None = None,
    semi_minor_axis: float | None = None,
    name: str | None = None,
) -> ProjectedGrid:
    """Construct a spherical or ellipsoidal Mercator :class:`ProjectedGrid` with true-scale latitude ``lat_ts`` and centered defaults."""
    eff_x0 = -0.5 * (int(nx) - 1) * float(dx) if x0 is None else float(x0)
    eff_y0 = -0.5 * (int(ny) - 1) * float(dy) if y0 is None else float(y0)
    return ProjectedGrid(
        projection="mercator",
        nx=int(nx),
        ny=int(ny),
        dx=float(dx),
        dy=float(dy),
        x0=eff_x0,
        y0=eff_y0,
        lat_ts=float(lat_ts),
        lat0=float(lat0),
        lon0=float(lon0),
        earth_radius=float(earth_radius),
        semi_major_axis=None if semi_major_axis is None else float(semi_major_axis),
        semi_minor_axis=None if semi_minor_axis is None else float(semi_minor_axis),
        name=name,
    )


def polar_stereographic_grid(
    *,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    north_pole: bool = True,
    lat_ts: float | None = None,
    lon0: float = 0.0,
    x0: float | None = None,
    y0: float | None = None,
    earth_radius: float = EARTH_RADIUS_ECMWF,
    semi_major_axis: float | None = None,
    semi_minor_axis: float | None = None,
    name: str | None = None,
) -> ProjectedGrid:
    """Construct a spherical or ellipsoidal Polar Stereographic :class:`ProjectedGrid` (default ``lat_ts = +-60`` deg)."""
    eff_lat_ts = (60.0 if north_pole else -60.0) if lat_ts is None else float(lat_ts)
    eff_x0 = -0.5 * (int(nx) - 1) * float(dx) if x0 is None else float(x0)
    eff_y0 = -0.5 * (int(ny) - 1) * float(dy) if y0 is None else float(y0)
    return ProjectedGrid(
        projection="polar_stereographic",
        nx=int(nx),
        ny=int(ny),
        dx=float(dx),
        dy=float(dy),
        x0=eff_x0,
        y0=eff_y0,
        north_pole=bool(north_pole),
        lat_ts=eff_lat_ts,
        lon0=float(lon0),
        earth_radius=float(earth_radius),
        semi_major_axis=None if semi_major_axis is None else float(semi_major_axis),
        semi_minor_axis=None if semi_minor_axis is None else float(semi_minor_axis),
        name=name,
    )


def rotated_latlon_grid(
    *,
    nx: int,
    ny: int,
    dlat: float,
    dlon: float,
    south_pole_lat: float = -90.0,
    south_pole_lon: float = 0.0,
    angle_of_rotation: float = 0.0,
    rlat_start: float | None = None,
    rlon_start: float | None = None,
    earth_radius: float = EARTH_RADIUS_ECMWF,
    semi_major_axis: float | None = None,
    semi_minor_axis: float | None = None,
    name: str | None = None,
) -> ProjectedGrid:
    """Construct a WMO GRIB2 / COSMO / HARMONIE Rotated Lat-Lon :class:`ProjectedGrid` in rotated degrees."""
    eff_rlat_start = (
        -0.5 * (int(ny) - 1) * float(dlat) if rlat_start is None else float(rlat_start)
    )
    eff_rlon_start = (
        -0.5 * (int(nx) - 1) * float(dlon) if rlon_start is None else float(rlon_start)
    )
    return ProjectedGrid(
        projection="rotated_latlon",
        nx=int(nx),
        ny=int(ny),
        south_pole_lat=float(south_pole_lat),
        south_pole_lon=float(south_pole_lon),
        angle_of_rotation=float(angle_of_rotation),
        rlat_start=eff_rlat_start,
        rlon_start=eff_rlon_start,
        dlat=float(dlat),
        dlon=float(dlon),
        earth_radius=float(earth_radius),
        semi_major_axis=None if semi_major_axis is None else float(semi_major_axis),
        semi_minor_axis=None if semi_minor_axis is None else float(semi_minor_axis),
        name=name,
    )


def laea_grid(
    *,
    nx: int,
    ny: int,
    dx: float,
    dy: float | None = None,
    lat0: float = 0.0,
    lon0: float = 0.0,
    x0: float | None = None,
    y0: float | None = None,
    earth_radius: float = EARTH_RADIUS_ECMWF,
    semi_major_axis: float | None = None,
    semi_minor_axis: float | None = None,
    name: str | None = None,
) -> ProjectedGrid:
    """Convenience wrapper for :meth:`ProjectedGrid.laea`."""
    return ProjectedGrid.laea(
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        lat0=lat0,
        lon0=lon0,
        x0=x0,
        y0=y0,
        earth_radius=earth_radius,
        semi_major_axis=semi_major_axis,
        semi_minor_axis=semi_minor_axis,
        name=name,
    )


def space_view_grid(
    *,
    nx: int,
    ny: int,
    dx: float,
    dy: float | None = None,
    sat_lon: float = 0.0,
    sat_lat: float = 0.0,
    altitude: float = 35_785_831.0,
    sweep_axis: str = "y",
    x0: float | None = None,
    y0: float | None = None,
    earth_radius: float = EARTH_RADIUS_ECMWF,
    semi_major_axis: float | None = None,
    semi_minor_axis: float | None = None,
    name: str | None = None,
) -> ProjectedGrid:
    """Convenience wrapper for :meth:`ProjectedGrid.space_view`."""
    return ProjectedGrid.space_view(
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        sat_lon=sat_lon,
        sat_lat=sat_lat,
        altitude=altitude,
        sweep_axis=sweep_axis,
        x0=x0,
        y0=y0,
        earth_radius=earth_radius,
        semi_major_axis=semi_major_axis,
        semi_minor_axis=semi_minor_axis,
        name=name,
    )


def _normalize_healpix_order(order: str) -> str:
    norm = str(order).strip().lower()
    if norm in {"ring", "r"}:
        return "ring"
    if norm in {"nested", "nest", "n"}:
        return "nested"
    raise ValueError(
        f"unsupported HEALPix order {order!r}; expected 'ring' or 'nested'"
    )


@dataclass(frozen=True, slots=True)
class HealpixGrid:
    """ECMWF / ERA6 / Anemoi HEALPix global equal-area spherical grid (``H<N>`` / ``HN<N>``).

    Contains ``npoints = 12 * nside^2`` equal-area pixels of solid angle
    ``4 * pi / npoints`` steradians distributed over ``4 * nside - 1`` iso-latitude
    rings. Supports ``"ring"`` ordering (any ``nside >= 1``) and hierarchical Morton
    Z-order ``"nested"`` ordering (power-of-2 ``nside`` only).
    """

    nside: int
    order: str = "ring"

    def __post_init__(self) -> None:
        ns = int(self.nside)
        if ns <= 0:
            raise ValueError(f"HEALPix nside must be >= 1, got {self.nside}")
        norm_order = _normalize_healpix_order(self.order)
        if norm_order == "nested" and (ns & (ns - 1)) != 0:
            raise ValueError(
                f"HEALPix nested ordering requires power-of-2 nside, got {ns}"
            )
        object.__setattr__(self, "nside", ns)
        object.__setattr__(self, "order", norm_order)

    @property
    def name(self) -> str:
        return f"H{self.nside}" if self.order == "ring" else f"HN{self.nside}"

    @property
    def canonical_name(self) -> str:
        return self.name

    @property
    def kind(self) -> str:
        return "healpix"

    @property
    def is_reduced(self) -> bool:
        return True

    @property
    def is_healpix(self) -> bool:
        return True

    @property
    def is_regular_ll(self) -> bool:
        return False

    @property
    def is_projected(self) -> bool:
        return False

    @property
    def nrings(self) -> int:
        return 4 * self.nside - 1

    @property
    def npoints(self) -> int:
        return 12 * self.nside * self.nside

    @property
    def size(self) -> int:
        return self.npoints

    @property
    def shape(self) -> tuple[int]:
        return (self.npoints,)

    @property
    def pixel_area_sr(self) -> float:
        return float(4.0 * np.pi / self.npoints)

    def ring_nlons(self) -> np.ndarray:
        """Return 1D integer array of longitude pixel counts per iso-latitude ring."""
        return _cached_healpix_grid_info(self.nside, self.order)[0].copy()

    def ring_latitudes_deg(self) -> np.ndarray:
        """Return 1D north-to-south ring latitudes in degrees (length ``4 * nside - 1``)."""
        return _cached_healpix_grid_info(self.nside, self.order)[1].copy()

    def latlon_rad(self) -> tuple[np.ndarray, np.ndarray]:
        """Return per-pixel ``(lats_rad, lons_rad)`` in this grid's ordering."""
        lats, lons = _cached_healpix_latlon_rad(self.nside, self.order)
        return lats.copy(), lons.copy()

    def lat_values(self) -> np.ndarray:
        """Return 1D per-pixel latitudes in degrees in this grid's ordering."""
        lats_rad, _ = _cached_healpix_latlon_rad(self.nside, self.order)
        return np.rad2deg(lats_rad)

    def lon_values(self) -> np.ndarray:
        """Return 1D per-pixel longitudes in degrees ``[0, 360)`` in this grid's ordering."""
        _, lons_rad = _cached_healpix_latlon_rad(self.nside, self.order)
        return np.rad2deg(lons_rad)

    def to_conservative_spec(self) -> dict[str, object]:
        """Return the ``ConservativeGrid`` dictionary accepted by native MIR gridbox routines."""
        return {"kind": "healpix", "nside": int(self.nside), "order": self.order}

    def to_grib_attrs(self) -> dict[str, object]:
        """Return WMO GRIB2 / ECMWF HEALPix metadata attributes."""
        return {
            "GRIB_gridType": "healpix",
            "GRIB_Nside": int(self.nside),
            "GRIB_orderingConvention": self.order,
            "GRIB_numberOfPoints": int(self.npoints),
        }


@lru_cache(maxsize=16)
def _cached_healpix_grid_info(nside: int, order: str) -> tuple[np.ndarray, np.ndarray]:
    info = _load_projection_fn("healpix_grid_info")(nside=int(nside), order=order)
    ring_nlons = np.ascontiguousarray(info["ring_nlons"], dtype=np.int64)
    ring_lats = np.ascontiguousarray(info["ring_latitudes_deg"], dtype=np.float64)
    ring_nlons.setflags(write=False)
    ring_lats.setflags(write=False)
    return ring_nlons, ring_lats


@lru_cache(maxsize=4)
def _cached_healpix_latlon_rad(nside: int, order: str) -> tuple[np.ndarray, np.ndarray]:
    fn = _load_projection_fn("healpix_pixel_latlon_rad")
    lats, lons = fn(int(nside), order=order)
    lat_arr = np.ascontiguousarray(lats, dtype=np.float64)
    lon_arr = np.ascontiguousarray(lons, dtype=np.float64)
    lat_arr.setflags(write=False)
    lon_arr.setflags(write=False)
    return lat_arr, lon_arr


def clear_grid_caches() -> None:
    """Clear bounded Python-side grid parsing, latitude/longitude, HEALPix, projected, and cubed-sphere caches."""
    _cached_healpix_latlon_rad.cache_clear()
    _cached_healpix_grid_info.cache_clear()
    _cached_projected_geometry.cache_clear()
    _cached_cubed_sphere_geometry.cache_clear()
    _cached_cubed_sphere_connectivity.cache_clear()
    _gaussian_latitudes_ecmwf_ro.cache_clear()
    _regular_longitudes_ro.cache_clear()
    _regular_latlon_axes_ro.cache_clear()
    _native_pl_i32.cache_clear()
    _packed_latitudes_ro.cache_clear()
    _packed_longitudes_ro.cache_clear()
    _packed_latlon_rad_2pi_ro.cache_clear()
    _parse_grid_str.cache_clear()
    _parse_regular_latlon_str.cache_clear()
    _parse_healpix_str.cache_clear()


def healpix_grid(nside: int, order: str = "ring") -> HealpixGrid:
    """Construct a validated ECMWF :class:`HealpixGrid` (``H<nside>`` or ``HN<nside>``)."""
    return HealpixGrid(nside=int(nside), order=order)


def is_healpix_grid(grid: object) -> bool:
    """Return ``True`` when ``grid`` is a :class:`HealpixGrid` or canonical ``H*`` / ``HN*`` specifier."""
    if isinstance(grid, HealpixGrid):
        return True
    if isinstance(grid, Mapping):
        kind = (
            str(
                grid.get(
                    "gridType",
                    grid.get(
                        "kind",
                        grid.get("type", grid.get("grid_type", grid.get("family", ""))),
                    ),
                )
            )
            .strip()
            .lower()
        )
        if kind == "healpix":
            return True
        if isinstance(grid.get("grid"), str):
            return is_healpix_grid(grid["grid"])
        return "nside" in grid or "Nside" in grid
    if isinstance(grid, str):
        stripped = grid.strip()
        if stripped.startswith("{"):
            try:
                return isinstance(parse_grid(stripped), HealpixGrid)
            except ValueError:
                return False
        s = stripped.upper()
        if not s.startswith("H") or len(s) < 2:
            return False
        rest = s[1:]
        if rest.startswith(("N", "R")):
            rest = rest[1:]
        elif rest.endswith(("N", "R")):
            rest = rest[:-1]
        return bool(rest) and rest.isdigit()
    return False


@lru_cache(maxsize=128)
def _parse_healpix_str(spec: str) -> HealpixGrid:
    upper = spec.strip().upper()
    if not upper:
        raise ValueError(f"invalid HEALPix grid specifier: {spec!r}")
    if not upper.startswith("H"):
        raise ValueError(
            f"invalid HEALPix grid specifier {spec!r}: must start with 'H'"
        )
    rest = upper[1:]
    if rest.startswith("N"):
        order, digits = "nested", rest[1:]
    elif rest.startswith("R"):
        order, digits = "ring", rest[1:]
    elif rest.endswith("N"):
        order, digits = "nested", rest[:-1]
    elif rest.endswith("R"):
        order, digits = "ring", rest[:-1]
    else:
        order, digits = "ring", rest
    if not digits or not digits.isdigit():
        raise ValueError(f"invalid HEALPix grid specifier {spec!r}")
    return HealpixGrid(nside=int(digits), order=order)


def _apply_healpix_overrides(
    grid: HealpixGrid,
    spec: Mapping[str, Any],
) -> HealpixGrid:
    order_override = _string_attr(
        spec,
        "order",
        "orderingConvention",
        "GRIB_orderingConvention",
        "ordering",
    )
    if order_override is not None:
        return HealpixGrid(nside=grid.nside, order=order_override)
    return grid


def parse_healpix_grid(spec: str | HealpixGrid | Mapping) -> HealpixGrid:
    """Parse ``H<N>``, ``HR<N>``, ``H<N>R`` (ring), ``HN<N>``, ``H<N>N`` (nested),
    or a mapping with ``nside`` and optional ``order`` / ``orderingConvention``."""
    if isinstance(spec, HealpixGrid):
        return spec
    if isinstance(spec, str):
        stripped = spec.strip()
        if stripped.startswith("{"):
            parsed = from_grid_spec(stripped)
            if not isinstance(parsed, HealpixGrid):
                raise ValueError(
                    f"expected HEALPix grid specification, got {type(parsed).__name__}"
                )
            return parsed
        return _parse_healpix_str(stripped)
    if isinstance(spec, Mapping):
        grid_shorthand = spec.get("grid")
        if isinstance(grid_shorthand, str):
            parsed_hp = parse_healpix_grid(grid_shorthand)
            return _apply_healpix_overrides(parsed_hp, spec)
        nside = _int_attr(spec, "nside", "Nside", "GRIB_Nside", "GRIB_nside")
        if nside is None:
            raise ValueError("HEALPix mapping specification requires 'nside'")
        order = _string_attr(
            spec,
            "order",
            "orderingConvention",
            "GRIB_orderingConvention",
            "ordering",
        )
        return HealpixGrid(nside=nside, order=order or "ring")
    raise ValueError(f"invalid HEALPix grid specifier: {spec!r}")


def _coerce_u32_connectivity(
    arr,
    *,
    name: str,
    expected_ndim: int,
    expected_cols: int | None = None,
) -> np.ndarray:
    raw = np.asarray(arr)
    if raw.ndim != expected_ndim:
        raise ValueError(
            f"UnstructuredGrid {name} must be {expected_ndim}D, got shape {raw.shape}"
        )
    if expected_cols is not None and raw.shape[1] != expected_cols:
        raise ValueError(
            f"UnstructuredGrid {name} must have shape (n_cells, {expected_cols}), got {raw.shape}"
        )
    if not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(
            f"UnstructuredGrid {name} must have an integer dtype, got {raw.dtype}"
        )
    if raw.size > 0:
        if np.issubdtype(raw.dtype, np.signedinteger) and int(raw.min()) < 0:
            raise ValueError(
                f"UnstructuredGrid {name} contains negative index {int(raw.min())}"
            )
        if int(raw.max()) > 0xFFFF_FFFF:
            raise ValueError(
                f"UnstructuredGrid {name} index {int(raw.max())} exceeds uint32 range"
            )
    return np.ascontiguousarray(raw, dtype=np.uint32)


def _opt_array_equal(a: np.ndarray | None, b: np.ndarray | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return bool(a.shape == b.shape and np.array_equal(a, b, equal_nan=True))


@dataclass(frozen=True, eq=False, repr=False, slots=True)
class UnstructuredGrid:
    """Unstructured point cloud or finite-element mesh (triangles / quads / mixed CSR).

    Coordinates ``lats`` and ``lons`` are 1D arrays in degrees of length ``npoints``.
    Optional ``cell_areas`` [steradians or arbitrary positive weights] are used by
    ``voronoi_interpolate`` when explicit weights are not overridden.
    Optional ``triangles`` ``(n_tri, 3)``, ``quads`` ``(n_quad, 4)``, or mixed CSR
    ``(cell_offsets, cell_vertices)`` provide element connectivity for ``fe_interpolate``.
    """

    lats: np.ndarray
    lons: np.ndarray
    cell_areas: np.ndarray | None = None
    triangles: np.ndarray | None = None
    quads: np.ndarray | None = None
    cell_offsets: np.ndarray | None = None
    cell_vertices: np.ndarray | None = None
    name: str = "unstructured"
    _lfric_params: tuple[int, str, float | None, tuple[float, float] | None] | None = (
        None
    )

    def __post_init__(self) -> None:
        lats_arr = np.ascontiguousarray(np.asarray(self.lats, dtype=np.float64))
        lons_arr = np.ascontiguousarray(np.asarray(self.lons, dtype=np.float64))
        if lats_arr.ndim != 1 or lons_arr.ndim != 1 or lats_arr.size == 0:
            raise ValueError(
                "UnstructuredGrid requires non-empty 1D lats and lons arrays"
            )
        if lats_arr.shape != lons_arr.shape:
            raise ValueError(
                f"UnstructuredGrid lats shape {lats_arr.shape} must match lons shape {lons_arr.shape}"
            )
        object.__setattr__(self, "lats", lats_arr)
        object.__setattr__(self, "lons", lons_arr)
        if self.cell_areas is not None:
            areas = np.ascontiguousarray(np.asarray(self.cell_areas, dtype=np.float64))
            if areas.shape != lats_arr.shape:
                raise ValueError(
                    f"UnstructuredGrid cell_areas shape {areas.shape} must match lats shape {lats_arr.shape}"
                )
            object.__setattr__(self, "cell_areas", areas)
        if self.triangles is not None:
            tris = _coerce_u32_connectivity(
                self.triangles, name="triangles", expected_ndim=2, expected_cols=3
            )
            object.__setattr__(self, "triangles", tris)
        if self.quads is not None:
            qds = _coerce_u32_connectivity(
                self.quads, name="quads", expected_ndim=2, expected_cols=4
            )
            object.__setattr__(self, "quads", qds)
        if (self.cell_offsets is None) != (self.cell_vertices is None):
            raise ValueError(
                "UnstructuredGrid requires both cell_offsets and cell_vertices for mixed CSR connectivity"
            )
        if self.cell_offsets is not None and self.cell_vertices is not None:
            if self.triangles is not None or self.quads is not None:
                raise ValueError(
                    "UnstructuredGrid accepts either (cell_offsets, cell_vertices) OR triangles/quads, not both"
                )
            off = _coerce_u32_connectivity(
                self.cell_offsets, name="cell_offsets", expected_ndim=1
            )
            verts = _coerce_u32_connectivity(
                self.cell_vertices, name="cell_vertices", expected_ndim=1
            )
            object.__setattr__(self, "cell_offsets", off)
            object.__setattr__(self, "cell_vertices", verts)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, UnstructuredGrid):
            return NotImplemented
        return (
            self.name == other.name
            and _opt_array_equal(self.lats, other.lats)
            and _opt_array_equal(self.lons, other.lons)
            and _opt_array_equal(self.cell_areas, other.cell_areas)
            and _opt_array_equal(self.triangles, other.triangles)
            and _opt_array_equal(self.quads, other.quads)
            and _opt_array_equal(self.cell_offsets, other.cell_offsets)
            and _opt_array_equal(self.cell_vertices, other.cell_vertices)
        )

    def __repr__(self) -> str:
        parts = [f"npoints={self.npoints}", f"name={self.name!r}"]
        if self.triangles is not None:
            parts.append(f"triangles={self.triangles.shape[0]}")
        if self.quads is not None:
            parts.append(f"quads={self.quads.shape[0]}")
        if self.cell_offsets is not None:
            parts.append(f"cells={max(0, int(self.cell_offsets.size) - 1)}")
        if self.cell_areas is not None:
            parts.append("cell_areas=True")
        return f"UnstructuredGrid({', '.join(parts)})"

    @property
    def canonical_name(self) -> str:
        return self.name

    @property
    def kind(self) -> str:
        return "unstructured"

    @property
    def is_reduced(self) -> bool:
        return True

    @property
    def is_unstructured(self) -> bool:
        return True

    @property
    def is_curvilinear(self) -> bool:
        return False

    @property
    def is_healpix(self) -> bool:
        return False

    @property
    def is_regular_ll(self) -> bool:
        return False

    @property
    def is_projected(self) -> bool:
        return False

    @property
    def has_connectivity(self) -> bool:
        return (
            self.triangles is not None
            or self.quads is not None
            or (self.cell_offsets is not None and self.cell_vertices is not None)
        )

    @property
    def npoints(self) -> int:
        return int(self.lats.size)

    @property
    def size(self) -> int:
        return self.npoints

    @property
    def shape(self) -> tuple[int]:
        return (self.npoints,)

    def lat_values(self) -> np.ndarray:
        """Return a writable 1D copy of point latitudes in degrees, shape ``(npoints,)``."""
        return self.lats.copy()

    def lon_values(self) -> np.ndarray:
        """Return a writable 1D copy of point longitudes in degrees, shape ``(npoints,)``."""
        return self.lons.copy()

    def latlon_rad(self) -> tuple[np.ndarray, np.ndarray]:
        """Return 1D ``(lats_rad, lons_rad)`` coordinate arrays in radians, shape ``(npoints,)``."""
        return np.deg2rad(self.lats), np.deg2rad(self.lons)


@dataclass(frozen=True, eq=False, repr=False, slots=True)
class CurvilinearGrid:
    """2D curvilinear spherical mesh (e.g. NEMO / ``ORCA`` tripolar ocean grids).

    ``lats_2d`` and ``lons_2d`` have shape ``(ny, nx)`` in degrees. Setting
    ``periodic_x=True`` wraps the zonal east–west seam, and ``tripolar_north=True``
    closes the northern Arctic tripolar fold automatically inside ``fe_interpolate``.
    """

    lats_2d: np.ndarray
    lons_2d: np.ndarray
    periodic_x: bool = False
    tripolar_north: bool = False
    cell_areas: np.ndarray | None = None
    name: str = "curvilinear"

    def __post_init__(self) -> None:
        lats_arr = np.ascontiguousarray(np.asarray(self.lats_2d, dtype=np.float64))
        lons_arr = np.ascontiguousarray(np.asarray(self.lons_2d, dtype=np.float64))
        if lats_arr.ndim != 2 or lons_arr.ndim != 2 or lats_arr.shape != lons_arr.shape:
            raise ValueError(
                f"CurvilinearGrid requires matching 2D lats_2d and lons_2d arrays, got {lats_arr.shape} and {lons_arr.shape}"
            )
        if lats_arr.shape[0] < 2 or lats_arr.shape[1] < 2:
            raise ValueError(
                f"CurvilinearGrid requires ny >= 2 and nx >= 2, got {lats_arr.shape}"
            )
        object.__setattr__(self, "lats_2d", lats_arr)
        object.__setattr__(self, "lons_2d", lons_arr)
        object.__setattr__(self, "periodic_x", bool(self.periodic_x))
        object.__setattr__(self, "tripolar_north", bool(self.tripolar_north))
        if self.cell_areas is not None:
            areas = np.ascontiguousarray(np.asarray(self.cell_areas, dtype=np.float64))
            if areas.shape != lats_arr.shape and areas.shape != (lats_arr.size,):
                raise ValueError(
                    f"CurvilinearGrid cell_areas shape {areas.shape} must match {lats_arr.shape} or ({lats_arr.size},)"
                )
            object.__setattr__(self, "cell_areas", areas)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CurvilinearGrid):
            return NotImplemented
        return (
            self.name == other.name
            and self.periodic_x == other.periodic_x
            and self.tripolar_north == other.tripolar_north
            and _opt_array_equal(self.lats_2d, other.lats_2d)
            and _opt_array_equal(self.lons_2d, other.lons_2d)
            and _opt_array_equal(self.cell_areas, other.cell_areas)
        )

    def __repr__(self) -> str:
        return (
            f"CurvilinearGrid(shape={self.shape}, periodic_x={self.periodic_x}, "
            f"tripolar_north={self.tripolar_north}, name={self.name!r})"
        )

    @property
    def canonical_name(self) -> str:
        return self.name

    @property
    def kind(self) -> str:
        return "curvilinear"

    @property
    def ny(self) -> int:
        return int(self.lats_2d.shape[0])

    @property
    def nx(self) -> int:
        return int(self.lats_2d.shape[1])

    @property
    def is_reduced(self) -> bool:
        return False

    @property
    def is_curvilinear(self) -> bool:
        return True

    @property
    def is_unstructured(self) -> bool:
        return False

    @property
    def is_healpix(self) -> bool:
        return False

    @property
    def is_regular_ll(self) -> bool:
        return False

    @property
    def is_projected(self) -> bool:
        return False

    @property
    def npoints(self) -> int:
        return int(self.lats_2d.size)

    @property
    def size(self) -> int:
        return self.npoints

    @property
    def shape(self) -> tuple[int, int]:
        return (self.ny, self.nx)

    def lat_values(self) -> np.ndarray:
        """Return a writable 2D copy of geographic latitudes in degrees, shape ``(ny, nx)``."""
        return self.lats_2d.copy()

    def lon_values(self) -> np.ndarray:
        """Return a writable 2D copy of geographic longitudes in degrees, shape ``(ny, nx)``."""
        return self.lons_2d.copy()

    def latlon_rad(self) -> tuple[np.ndarray, np.ndarray]:
        """Return 2D ``(lats_rad, lons_rad)`` arrays in radians, shape ``(ny, nx)``."""
        return np.deg2rad(self.lats_2d), np.deg2rad(self.lons_2d)


def unstructured_grid(
    lats,
    lons,
    *,
    cell_areas=None,
    triangles=None,
    quads=None,
    cell_offsets=None,
    cell_vertices=None,
    name: str = "unstructured",
) -> UnstructuredGrid:
    """Construct a validated :class:`UnstructuredGrid` point cloud or FE mesh."""
    return UnstructuredGrid(
        lats=lats,
        lons=lons,
        cell_areas=cell_areas,
        triangles=triangles,
        quads=quads,
        cell_offsets=cell_offsets,
        cell_vertices=cell_vertices,
        name=name,
    )


def curvilinear_grid(
    lats_2d,
    lons_2d,
    *,
    periodic_x: bool = False,
    tripolar_north: bool = False,
    cell_areas=None,
    name: str = "curvilinear",
) -> CurvilinearGrid:
    """Construct a validated 2D :class:`CurvilinearGrid` (e.g. NEMO / ``ORCA`` ocean mesh)."""
    return CurvilinearGrid(
        lats_2d=lats_2d,
        lons_2d=lons_2d,
        periodic_x=periodic_x,
        tripolar_north=tripolar_north,
        cell_areas=cell_areas,
        name=name,
    )


def is_unstructured_grid(grid: object) -> bool:
    """Return ``True`` when ``grid`` is an :class:`UnstructuredGrid`."""
    return isinstance(grid, UnstructuredGrid)


def is_curvilinear_grid(grid: object) -> bool:
    """Return ``True`` when ``grid`` is a :class:`CurvilinearGrid`."""
    return isinstance(grid, CurvilinearGrid)


def _normalize_cubed_sphere_layout(layout: str) -> str:
    norm = str(layout).strip().lower()
    if norm not in {"equiangular", "equidistant"}:
        raise ValueError(
            f"cubed_sphere layout must be 'equiangular' or 'equidistant', got {layout!r}"
        )
    return norm


@lru_cache(maxsize=16)
def _cached_cubed_sphere_geometry(
    n: int,
    layout: str,
    earth_radius: float,
) -> dict[str, np.ndarray]:
    fn = _load_projection_fn("cubed_sphere_geometry")
    raw = fn(int(n), layout=str(layout), earth_radius=float(earth_radius))
    out: dict[str, np.ndarray] = {}
    for key, val in raw.items():
        arr = np.ascontiguousarray(val, dtype=np.float64)
        arr.setflags(write=False)
        out[str(key)] = arr
    return out


@lru_cache(maxsize=16)
def _cached_cubed_sphere_connectivity(
    n: int,
    layout: str,
    earth_radius: float,
) -> tuple[np.ndarray, np.ndarray]:
    fn = _load_projection_fn("cubed_sphere_dual_connectivity")
    offsets, vertices = fn(int(n), layout=str(layout), earth_radius=float(earth_radius))
    off_arr = np.ascontiguousarray(offsets, dtype=np.uint32)
    vert_arr = np.ascontiguousarray(vertices, dtype=np.uint32)
    off_arr.setflags(write=False)
    vert_arr.setflags(write=False)
    return off_arr, vert_arr


@dataclass(frozen=True, slots=True)
class CubedSphereGrid:
    """6-panel gnomonic cubed-sphere atmospheric/Earth-system grid (FV3 / GEOS / CAM-SE).

    Arranges ``6 * n * n`` cells in panel-major ``(6, n, n)`` order with ``(6, n + 1, n + 1)``
    vertices. Supports ``"equiangular"`` (Rancic/FV3 default, canonical ``C<n>``) and
    ``"equidistant"`` gnomonic projections; exact spherical areas and watertight dual
    mesh connectivity are cached in Rust geometry tables.
    """

    n: int
    layout: str = "equiangular"
    earth_radius: float = EARTH_RADIUS_ECMWF
    name: str | None = None

    def __post_init__(self) -> None:
        n_int = int(self.n)
        if n_int <= 0:
            raise ValueError(
                f"CubedSphereGrid resolution n must be positive, got {self.n!r}"
            )
        object.__setattr__(self, "n", n_int)
        norm_layout = _normalize_cubed_sphere_layout(self.layout)
        object.__setattr__(self, "layout", norm_layout)
        r = float(self.earth_radius)
        if not math.isfinite(r) or r <= 0.0:
            raise ValueError(
                f"CubedSphereGrid earth_radius must be positive, got {self.earth_radius!r}"
            )
        object.__setattr__(self, "earth_radius", r)
        if (
            self.name is None
            and norm_layout == "equiangular"
            and abs(r - EARTH_RADIUS_ECMWF) <= 1.0e-6
        ):
            object.__setattr__(self, "name", f"C{n_int}")

    @property
    def is_cubed_sphere(self) -> bool:
        return True

    @property
    def is_reduced(self) -> bool:
        return False

    @property
    def is_regular_ll(self) -> bool:
        return False

    @property
    def is_projected(self) -> bool:
        return False

    @property
    def kind(self) -> str:
        return f"cubed_sphere_{self.layout}"

    @property
    def shape(self) -> tuple[int, int, int]:
        return (6, self.n, self.n)

    @property
    def size(self) -> int:
        return 6 * self.n * self.n

    @property
    def npoints(self) -> int:
        return self.size

    @property
    def display_name(self) -> str:
        """Human-readable cubed-sphere identifier (explicit ``name`` or ``C{n}``)."""
        if self.name:
            return self.name
        return f"C{self.n}"

    def _geom(self) -> dict[str, np.ndarray]:
        return _cached_cubed_sphere_geometry(self.n, self.layout, self.earth_radius)

    def lat_values(self) -> np.ndarray:
        """Return cell-center latitudes in degrees of shape ``(6, n, n)``."""
        return self._geom()["lats_deg"].copy()

    def lon_values(self) -> np.ndarray:
        """Return cell-center longitudes in degrees ``[0, 360)`` of shape ``(6, n, n)``."""
        return self._geom()["lons_deg"].copy()

    def latlon_rad(self) -> tuple[np.ndarray, np.ndarray]:
        """Return cell-center ``(lats_rad, lons_rad)`` of shape ``(6, n, n)``."""
        geom = self._geom()
        return geom["lats_rad"].copy(), geom["lons_rad"].copy()

    def corner_lat_values(self) -> np.ndarray:
        """Return cell-corner latitudes in degrees of shape ``(6, n + 1, n + 1)``."""
        return self._geom()["corner_lats_deg"].copy()

    def corner_lon_values(self) -> np.ndarray:
        """Return cell-corner longitudes in degrees of shape ``(6, n + 1, n + 1)``."""
        return self._geom()["corner_lons_deg"].copy()

    def corner_latlon_deg(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(corner_lats_deg, corner_lons_deg)`` of shape ``(6, n + 1, n + 1)``."""
        geom = self._geom()
        return geom["corner_lats_deg"].copy(), geom["corner_lons_deg"].copy()

    def corner_latlon_rad(self) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(corner_lats_rad, corner_lons_rad)`` of shape ``(6, n + 1, n + 1)``."""
        geom = self._geom()
        return np.deg2rad(geom["corner_lats_deg"]), np.deg2rad(geom["corner_lons_deg"])

    def cell_areas_sr(self) -> np.ndarray:
        """Return exact spherical cell areas in steradians of shape ``(6, n, n)``."""
        return self._geom()["cell_areas_sr"].copy()

    def cell_areas(self) -> np.ndarray:
        """Return exact spherical cell areas in square meters of shape ``(6, n, n)``."""
        return self._geom()["cell_areas_m2"].copy()

    def dual_connectivity(self) -> tuple[np.ndarray, np.ndarray]:
        """Return watertight 6-panel dual mesh ``(offsets, vertices)`` over ``6*n*n`` cell centers."""
        offsets, vertices = _cached_cubed_sphere_connectivity(
            self.n, self.layout, self.earth_radius
        )
        return offsets.copy(), vertices.copy()

    def to_conservative_spec(self) -> dict[str, object]:
        """Return conservative remapping descriptor dict for Rust/Python bridges."""
        return {
            "kind": "cubed_sphere",
            "n": int(self.n),
            "layout": self.layout,
            "earth_radius": float(self.earth_radius),
        }

    def to_grib_attrs(self) -> dict[str, object]:
        """Return metadata attributes for xarray cubed-sphere outputs."""
        return {
            "fullpos_grid_kind": "cubed_sphere",
            "fullpos_cubed_sphere_n": int(self.n),
            "fullpos_cubed_sphere_layout": self.layout,
            "GRIB_numberOfPoints": int(self.size),
        }


def cubed_sphere_grid(
    n: int,
    *,
    layout: str = "equiangular",
    earth_radius: float = EARTH_RADIUS_ECMWF,
    name: str | None = None,
) -> CubedSphereGrid:
    """Construct a validated 6-panel :class:`CubedSphereGrid` (``C<n>``)."""
    return CubedSphereGrid(
        n=int(n),
        layout=layout,
        earth_radius=float(earth_radius),
        name=name,
    )


def is_cubed_sphere_grid(grid: object) -> bool:
    """Return ``True`` when ``grid`` is a :class:`CubedSphereGrid` or canonical ``C<n>`` string."""
    if isinstance(grid, CubedSphereGrid):
        return True
    if isinstance(grid, str):
        try:
            return isinstance(parse_grid(grid), CubedSphereGrid)
        except ValueError:
            return False
    return False


_STANDARD_FIGURES: dict[str, tuple[float, float]] = {
    "sphere": (EARTH_RADIUS_ECMWF, EARTH_RADIUS_ECMWF),
    "ecmwf": (EARTH_RADIUS_ECMWF, EARTH_RADIUS_ECMWF),
    "wgs84": (6_378_137.0, 6_378_137.0 * (1.0 - 1.0 / 298.257223563)),
    "grs80": (6_378_137.0, 6_378_137.0 * (1.0 - 1.0 / 298.257222101)),
    "wgs72": (6_378_135.0, 6_378_135.0 * (1.0 - 1.0 / 298.26)),
}

_LFRIC_FRAMES = np.array(
    [
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
        [[-1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]],
        [[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]],
        [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, -1.0, 0.0]],
        [[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        [[-1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]],
    ],
    dtype=np.float64,
)

_CS_LFR_RE = re.compile(r"^cs[-_]lfr[-_]([1-9][0-9]*)(?:[-_]([cve]))?$", re.IGNORECASE)


def _equiangular_tangents(n: int) -> np.ndarray:
    t = np.empty(n + 1, dtype=np.float64)
    step = 0.5 * math.pi / float(n)
    half = n // 2
    for k in range(half):
        val = math.tan(-0.25 * math.pi + float(k) * step)
        t[k] = val
        t[n - k] = -val
    if n % 2 == 0:
        t[half] = 0.0
    t[0] = -1.0
    t[-1] = 1.0
    return t


def _parse_lonlat_pair(raw: Any, key: str) -> tuple[float, float]:
    if isinstance(raw, Mapping):
        if "lon" in raw and "lat" in raw:
            return float(raw["lon"]), float(raw["lat"])
        if "longitude" in raw and "latitude" in raw:
            return float(raw["longitude"]), float(raw["latitude"])
    elif isinstance(raw, (list, tuple)) and len(raw) == 2:
        return float(raw[0]), float(raw[1])
    raise ValueError(
        f"LFRic '{key}' must be [lon, lat] or {{'lon': ..., 'lat': ...}}, got {raw!r}"
    )


def _normalise_angle_to_minimum(angle: float, minimum: float) -> float:
    return ((angle - minimum) % 360.0) + minimum


def _lfric_rotation_matrix(
    *,
    target_north_pole: Any = None,
    target_south_pole: Any = None,
    target_null_island: Any = None,
) -> np.ndarray | None:
    provided = sum(
        x is not None
        for x in (target_north_pole, target_south_pole, target_null_island)
    )
    if provided > 1:
        raise ValueError(
            "LFRic: 'target_south_pole', 'target_north_pole' and 'target_null_island' are exclusive"
        )
    if provided == 0:
        return None
    if target_south_pole is not None:
        slon, slat = _parse_lonlat_pair(target_south_pole, "target_south_pole")
    elif target_north_pole is not None:
        nlon, nlat = _parse_lonlat_pair(target_north_pole, "target_north_pole")
        slon, slat = nlon + 180.0, -nlat
    else:
        plon, plat = _parse_lonlat_pair(target_null_island, "target_null_island")
        if plat > 0.0:
            slon, slat = plon, plat - 90.0
        else:
            slon, slat = plon + 180.0, -90.0 - plat
    if (
        not math.isfinite(slat)
        or not math.isfinite(slon)
        or slat < -90.0
        or slat > 90.0
    ):
        raise ValueError(f"LFRic target pole coordinates invalid: ({slon}, {slat})")
    slon_norm = slon % 360.0
    lon_pm180 = _normalise_angle_to_minimum(slon_norm + 180.0, -180.0)
    angle = 180.0 + lon_pm180 if abs(math.radians(lon_pm180)) < 1.0e-4 else 0.0
    alpha = math.radians(angle)
    theta = math.radians(-(slat + 90.0))
    phi = math.radians(-slon_norm)
    ca, sa = math.cos(alpha), math.sin(alpha)
    ct, st = math.cos(theta), math.sin(theta)
    cp, sp = math.cos(phi), math.sin(phi)
    # Match `eckit::geo::projection::Rotation::inv_matrix_` (with `Rotation.cc:140` small-tilt branch).
    if abs(ct - 1.0) <= 1.0e-12:
        eff_angle = _normalise_angle_to_minimum(angle - slon_norm, -180.0)
        if abs(eff_angle) <= 1.0e-12:
            return None
        rad_a = math.radians(eff_angle)
        cza, sza = math.cos(rad_a), math.sin(rad_a)
        return np.array(
            [[cza, sza, 0.0], [-sza, cza, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
    return np.array(
        [
            [ca * cp * ct - sa * sp, sa * cp * ct + ca * sp, cp * st],
            [-sa * cp - ca * ct * sp, ca * cp - sa * ct * sp, -sp * st],
            [-ca * st, -sa * st, ct],
        ],
        dtype=np.float64,
    )


def _canonical_lfric_south_pole(
    *,
    target_north_pole: Any = None,
    target_south_pole: Any = None,
    target_null_island: Any = None,
) -> tuple[float, float] | None:
    provided = sum(
        x is not None
        for x in (target_north_pole, target_south_pole, target_null_island)
    )
    if provided == 0:
        return None
    if target_south_pole is not None:
        slon, slat = _parse_lonlat_pair(target_south_pole, "target_south_pole")
    elif target_north_pole is not None:
        nlon, nlat = _parse_lonlat_pair(target_north_pole, "target_north_pole")
        slon, slat = nlon + 180.0, -nlat
    else:
        plon, plat = _parse_lonlat_pair(target_null_island, "target_null_island")
        if plat > 0.0:
            slon, slat = plon, plat - 90.0
        else:
            slon, slat = plon + 180.0, -90.0 - plat
    slon_norm = ((float(slon) + 180.0) % 360.0) - 180.0
    if slon_norm == -180.0 and float(slon) > 0.0:
        slon_norm = 180.0
    return (0.0 if slon_norm == 0.0 else slon_norm, 0.0 if slat == 0.0 else float(slat))


def lfric_cubed_sphere_grid(
    n: int,
    *,
    arrangement: str = "C",
    equatorial_latitude: float | None = None,
    target_north_pole: Any = None,
    target_south_pole: Any = None,
    target_null_island: Any = None,
    name: str | None = None,
) -> UnstructuredGrid:
    """Build an LFRic cubed-sphere grid (``CS-LFR-<n>[-C|-V|-E]``) matching ``eckit::geo::grid::cubedsphere::LFRic``."""
    n_int = int(n)
    if n_int <= 0:
        raise ValueError(f"LFRic cubed-sphere n must be positive, got {n}")
    arr = str(arrangement).strip().upper()
    if arr not in {"C", "V", "E"}:
        raise ValueError(
            f"LFRic arrangement must be 'C', 'V', or 'E', got {arrangement!r}"
        )
    t = _equiangular_tangents(n_int)
    uu, vv = np.meshgrid(t, t, indexing="xy")
    ones = np.ones_like(uu)
    uv1 = np.stack([uu, vv, ones], axis=-1)
    inv_norm = 1.0 / np.sqrt(1.0 + uu * uu + vv * vv)
    # Vertex Cartesian coordinates per panel: shape (6, n + 1, n + 1, 3)
    verts = np.einsum("pdc,jic->pjid", _LFRIC_FRAMES, uv1) * inv_norm[None, :, :, None]

    eff_eq_lat: float | None = None
    if equatorial_latitude is not None:
        eq_lat = float(equatorial_latitude)
        if not math.isfinite(eq_lat) or abs(eq_lat) >= 90.0:
            raise ValueError(
                f"LFRic equatorial_latitude must lie in (-90, 90), got {eq_lat}"
            )
        if abs(eq_lat) > 0.0:
            eff_eq_lat = eq_lat
            s = math.sin(math.radians(eq_lat))
            c = math.sqrt((1.0 - s) / (1.0 + s))
            big_c = (1.0 - c * c) / (1.0 + c * c)
            big_s = 2.0 * c / (1.0 + c * c)
            d = 1.0 + big_c * verts[..., 2]
            f = big_s / d
            verts = np.stack(
                [f * verts[..., 0], f * verts[..., 1], (big_c + verts[..., 2]) / d],
                axis=-1,
            )

    rot_q = _lfric_rotation_matrix(
        target_north_pole=target_north_pole,
        target_south_pole=target_south_pole,
        target_null_island=target_null_island,
    )
    eff_sp: tuple[float, float] | None = None
    if rot_q is not None:
        verts = verts @ rot_q.T
        eff_sp = _canonical_lfric_south_pole(
            target_north_pole=target_north_pole,
            target_south_pole=target_south_pole,
            target_null_island=target_null_island,
        )

    if arr == "C":
        sum4 = (
            verts[:, :-1, :-1, :]
            + verts[:, :-1, 1:, :]
            + verts[:, 1:, 1:, :]
            + verts[:, 1:, :-1, :]
        )
        xyz = sum4.reshape(-1, 3)
        xyz = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)
    elif arr == "V":
        blocks = [
            verts[0, :n_int, :n_int, :].reshape(-1, 3),
            verts[1, :n_int, :n_int, :].reshape(-1, 3),
            verts[2, :n_int, :n_int, :].reshape(-1, 3),
            verts[3, :n_int, :n_int, :].reshape(-1, 3),
            verts[4, 1:n_int, 1:n_int, :].reshape(-1, 3),
            verts[5, :n_int, :n_int, :].reshape(-1, 3),
            verts[5, n_int : n_int + 1, :n_int, :].reshape(-1, 3),
            verts[5, : n_int + 1, n_int : n_int + 1, :].reshape(-1, 3),
        ]
        xyz = np.concatenate(blocks, axis=0)
    else:

        def _edge_side(
            panel: int, j0: int, j1: int, i0: int, i1: int, sides: str
        ) -> np.ndarray:
            out_cols: list[np.ndarray] = []
            for side in sides:
                if side == "N":
                    s_sum = (
                        verts[panel, j0:j1, i0:i1, :]
                        + verts[panel, j0:j1, i0 + 1 : i1 + 1, :]
                    )
                elif side == "W":
                    s_sum = (
                        verts[panel, j0:j1, i0:i1, :]
                        + verts[panel, j0 + 1 : j1 + 1, i0:i1, :]
                    )
                elif side == "S":
                    s_sum = (
                        verts[panel, j0 + 1 : j1 + 1, i0:i1, :]
                        + verts[panel, j0 + 1 : j1 + 1, i0 + 1 : i1 + 1, :]
                    )
                else:  # "E"
                    s_sum = (
                        verts[panel, j0:j1, i0 + 1 : i1 + 1, :]
                        + verts[panel, j0 + 1 : j1 + 1, i0 + 1 : i1 + 1, :]
                    )
                out_cols.append(s_sum.reshape(-1, 3))
            if len(out_cols) == 1:
                return out_cols[0]
            interleaved = np.stack(out_cols, axis=1)
            return interleaved.reshape(-1, 3)

        eblocks: list[np.ndarray] = []
        for p in range(4):
            eblocks.append(_edge_side(p, 0, 1, 0, n_int, "NWS"))
            if n_int > 1:
                eblocks.append(_edge_side(p, 1, n_int, 0, n_int, "WS"))
        for p in (4, 5):
            if n_int > 1:
                eblocks.append(_edge_side(p, 0, n_int - 1, 0, n_int, "S"))
                eblocks.append(_edge_side(p, 0, n_int, 0, n_int - 1, "E"))
        xyz = np.concatenate(eblocks, axis=0)
        xyz = xyz / np.linalg.norm(xyz, axis=1, keepdims=True)

    # Copy strided Cartesian columns into contiguous 1D buffers so SIMD hypot/arctan2
    # kernels remain bitwise deterministic across heap alignments.
    x = np.ascontiguousarray(xyz[:, 0], dtype=np.float64)
    y = np.ascontiguousarray(xyz[:, 1], dtype=np.float64)
    z = np.ascontiguousarray(xyz[:, 2], dtype=np.float64)
    lats = np.rad2deg(np.arctan2(z, np.hypot(x, y)))
    lons = np.mod(np.rad2deg(np.arctan2(y, x)), 360.0)
    lons[np.isclose(lons, 360.0, rtol=0.0, atol=1.0e-12)] = 0.0
    eff_name = name or f"CS-LFR-{n_int}-{arr}"
    return UnstructuredGrid(
        lats=lats,
        lons=lons,
        name=eff_name,
        _lfric_params=(n_int, arr, eff_eq_lat, eff_sp) if name is None else None,
    )


def _resolve_named_preset(name: str) -> ProjectedGrid:
    upper = str(name).strip().upper()
    if upper == "LAEA-EFAS-5KM":
        grs80_a, grs80_b = _STANDARD_FIGURES["grs80"]
        return ProjectedGrid.laea(
            nx=1000,
            ny=950,
            dx=5000.0,
            dy=-5000.0,
            lat0=52.0,
            lon0=10.0,
            x0=-1_818_500.021,
            y0=2_287_499.955,
            semi_major_axis=grs80_a,
            semi_minor_axis=grs80_b,
            name="LAEA-EFAS-5km",
        )
    if upper == "SMUFF-OPERA-2KM":
        wgs84_a, wgs84_b = _STANDARD_FIGURES["wgs84"]
        return ProjectedGrid.laea(
            nx=1900,
            ny=2200,
            dx=2000.0,
            dy=-2000.0,
            lat0=55.0,
            lon0=10.0,
            x0=-1_949_000.0,
            y0=2_101_000.0,
            semi_major_axis=wgs84_a,
            semi_minor_axis=wgs84_b,
            name="SMUFF-OPERA-2km",
        )
    raise ValueError(f"unknown preset grid name: {name!r}")


def named_grid(
    name: str,
    *,
    equatorial_latitude: float | None = None,
    target_north_pole: Any = None,
    target_south_pole: Any = None,
    target_null_island: Any = None,
) -> (
    ProjectedGrid
    | UnstructuredGrid
    | GaussianGrid
    | RegularLatLonGrid
    | HealpixGrid
    | CubedSphereGrid
):
    """Resolve an ``eckit::geo`` named grid (``LAEA-EFAS-5km``, ``SMUFF-OPERA-2km``, ``CS-LFR-<n>[-C|-V|-E]``, or standard shorthands)."""
    raw = str(name).strip()
    upper = raw.upper()
    has_lfric_opts = any(
        x is not None
        for x in (
            equatorial_latitude,
            target_north_pole,
            target_south_pole,
            target_null_island,
        )
    )
    if upper in {"LAEA-EFAS-5KM", "SMUFF-OPERA-2KM"}:
        if has_lfric_opts:
            raise ValueError(
                f"LFRic stretching/rotation options are invalid for preset {name!r}"
            )
        return _resolve_named_preset(raw)
    if upper.startswith(("CS-LFR", "CS_LFR")):
        m = _CS_LFR_RE.match(raw)
        if m is None:
            raise ValueError(f"invalid LFRic cubed-sphere grid name: {name!r}")
        n_val = int(m.group(1))
        arr = (m.group(2) or "C").upper()
        return lfric_cubed_sphere_grid(
            n_val,
            arrangement=arr,
            equatorial_latitude=equatorial_latitude,
            target_north_pole=target_north_pole,
            target_south_pole=target_south_pole,
            target_null_island=target_null_island,
        )
    if has_lfric_opts:
        raise ValueError(
            f"LFRic stretching/rotation options require a CS-LFR-* grid name, got {name!r}"
        )
    return _parse_grid_str(raw)


_MAX_FIGURE_SPEC_DEPTH = 16


def _parse_figure_spec(
    raw: Any,
    *,
    default_radius: float = EARTH_RADIUS_ECMWF,
) -> tuple[float, float | None, float | None]:
    seen_ids: set[int] = set()
    depth = 0
    while isinstance(raw, Mapping) and "name" in raw and len(raw) == 1:
        obj_id = id(raw)
        if obj_id in seen_ids:
            raise ValueError("cyclic figure specification detected")
        if depth >= _MAX_FIGURE_SPEC_DEPTH:
            raise ValueError(
                f"figure specification nesting exceeds maximum depth ({_MAX_FIGURE_SPEC_DEPTH})"
            )
        seen_ids.add(obj_id)
        depth += 1
        raw = raw["name"]
    if raw is None or (isinstance(raw, Mapping) and not raw):
        return float(default_radius), None, None
    if isinstance(raw, str):
        key = raw.strip().lower().replace("-", "_").replace(" ", "_")
        if key in _STANDARD_FIGURES:
            a, b = _STANDARD_FIGURES[key]
            return a, a, b
        raise ValueError(f"unsupported figure/ellipsoid name: {raw!r}")
    if isinstance(raw, Mapping):
        if "is_oblate" in raw:
            if raw["is_oblate"]:
                a = _get_float(raw, "major_axis_m", "semi_major_axis", "a")
                b = _get_float(raw, "minor_axis_m", "semi_minor_axis", "b")
                return a, a, b
            r = _get_float(
                raw, "radius_m", "radius", "r", "earth_radius", default=default_radius
            )
            return r, None, None
        a_val = _get_opt_float(raw, "a", "semi_major_axis", "major_axis_m")
        b_val = _get_opt_float(raw, "b", "semi_minor_axis", "minor_axis_m")
        r_val = _get_opt_float(raw, "r", "radius", "radius_m", "earth_radius")
        if a_val is None and r_val is not None:
            return r_val, None, None
        if a_val is not None:
            if b_val is not None:
                return a_val, a_val, b_val
            inv_f = _get_opt_float(raw, "inverse_flattening", "rf")
            f_val = _get_opt_float(raw, "flattening", "f")
            if inv_f is not None:
                b = a_val * (1.0 - 1.0 / inv_f)
                return a_val, a_val, b
            if f_val is not None:
                b = a_val * (1.0 - f_val)
                return a_val, a_val, b
            return a_val, a_val, a_val
    raise ValueError(f"unsupported figure specification: {raw!r}")


def _resolve_projected_origin_from_first_latlon(
    *,
    projection: str,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    lat_first: float,
    lon_first: float,
    **kwargs: Any,
) -> tuple[float, float]:
    probe = ProjectedGrid(
        projection=projection,
        nx=max(1, int(nx)),
        ny=max(1, int(ny)),
        dx=float(dx),
        dy=float(dy),
        x0=0.0,
        y0=0.0,
        **kwargs,
    )
    xs, ys = probe.forward([float(lat_first)], [float(lon_first)])
    return float(xs[0]), float(ys[0])


def _from_gribx_grid_spec(spec: Mapping[str, Any]) -> Any:
    family = str(spec.get("family", "")).strip().lower()
    gtype = str(spec.get("grid_type", "")).strip().lower()
    scan = spec.get("scanning") or {}
    i_neg = bool(scan.get("i_scans_negatively", False))
    j_pos = bool(scan.get("j_scans_positively", False))
    j_consec = bool(scan.get("j_points_are_consecutive", False))
    alt_row = bool(scan.get("alternative_row_scanning", False))
    if j_consec or alt_row:
        raise ValueError(
            "unsupported gribx scanning mode: "
            f"j_points_are_consecutive={j_consec}, alternative_row_scanning={alt_row}"
        )
    earth_r, semi_a, semi_b = _parse_figure_spec(spec.get("earth"))

    if family == "regular_ll":
        ni = _get_int(spec, "ni", "Ni", "Nx")
        nj = _get_int(spec, "nj", "Nj", "Ny")
        lat1 = _get_float(spec, "lat_first", "latitudeOfFirstGridPointInDegrees")
        lon1 = _get_float(spec, "lon_first", "longitudeOfFirstGridPointInDegrees")
        lat2 = _get_opt_float(spec, "lat_last", "latitudeOfLastGridPointInDegrees")
        lon2 = _get_opt_float(spec, "lon_last", "longitudeOfLastGridPointInDegrees")
        di_raw = _get_opt_float(spec, "di", "di_deg", "iDirectionIncrementInDegrees")
        dj_raw = _get_opt_float(spec, "dj", "dj_deg", "jDirectionIncrementInDegrees")
        if di_raw is not None and dj_raw is not None and di_raw > 0.0 and dj_raw > 0.0:
            di = -abs(di_raw) if i_neg else abs(di_raw)
            dj = abs(dj_raw) if j_pos else -abs(dj_raw)
            lats = lat1 + np.arange(nj, dtype=np.float64) * dj
            if lat2 is not None and nj >= 2 and abs(lat2 - lats[-1]) < abs(dj):
                lats[-1] = lat2
            elif nj >= 2 and (lats[-1] < -90.0 or lats[-1] > 90.0):
                if abs(lats[-1]) <= 90.0 + 1.0e-4:
                    lats[-1] = float(np.clip(lats[-1], -90.0, 90.0))
            lons = lon1 + np.arange(ni, dtype=np.float64) * di
            if lon2 is not None and ni >= 2:
                delta = ((lon2 - lons[-1] + 180.0) % 360.0) - 180.0
                if abs(delta) < abs(di):
                    lons[-1] = lons[-1] + delta
            return regular_latlon_grid(latitudes=lats, longitudes=lons)
        if lat2 is not None and lon2 is not None and ni >= 2 and nj >= 2:
            lats = np.linspace(lat1, lat2, nj, dtype=np.float64)
            span = ((lon1 - lon2) % 360.0) if i_neg else ((lon2 - lon1) % 360.0)
            if span <= 0.0:
                span = 360.0 * float(ni - 1) / float(ni)
            lons = lon1 + (-1.0 if i_neg else 1.0) * np.linspace(
                0.0, span, ni, dtype=np.float64
            )
            return regular_latlon_grid(latitudes=lats, longitudes=lons)
        if spec.get("latitudes") is not None and spec.get("longitudes") is not None:
            return irregular_latlon_grid(spec["latitudes"], spec["longitudes"])
        raise ValueError(
            "gribx regular_ll spec requires di/dj, lat_last/lon_last, or explicit axes"
        )

    if family == "regular_gg":
        n_val = _get_int(spec, "N", "n")
        npts = _get_opt_int(spec, "number_of_points", "numberOfPoints")
        if npts is not None and npts != 8 * n_val * n_val:
            sub_ni = _get_opt_int(spec, "ni", "Ni", "Nx")
            sub_nj = _get_opt_int(spec, "nj", "Nj", "Ny")
            sub_lat1 = _get_opt_float(
                spec, "lat_first", "latitudeOfFirstGridPointInDegrees"
            )
            sub_lat2 = _get_opt_float(
                spec, "lat_last", "latitudeOfLastGridPointInDegrees"
            )
            sub_lon1 = _get_opt_float(
                spec, "lon_first", "longitudeOfFirstGridPointInDegrees"
            )
            sub_lon2 = _get_opt_float(
                spec, "lon_last", "longitudeOfLastGridPointInDegrees"
            )
            sub_di = _get_opt_float(
                spec, "di", "di_deg", "iDirectionIncrementInDegrees"
            )
            if (
                sub_ni is not None
                and sub_nj is not None
                and sub_ni >= 2
                and sub_nj >= 2
                and sub_ni * sub_nj == npts
                and sub_lat1 is not None
                and sub_lon1 is not None
            ):
                glats = _gaussian_latitudes_ecmwf_ro(2 * n_val)
                j0 = int(np.argmin(np.abs(glats - sub_lat1)))
                if abs(float(glats[j0]) - sub_lat1) <= 1.0e-3:
                    if j_pos:
                        sub_lats = (
                            glats[j0 - sub_nj + 1 : j0 + 1][::-1]
                            if j0 - sub_nj + 1 >= 0
                            else None
                        )
                    else:
                        sub_lats = (
                            glats[j0 : j0 + sub_nj]
                            if j0 + sub_nj <= 2 * n_val
                            else None
                        )
                    if (
                        sub_lats is not None
                        and sub_lats.size == sub_nj
                        and (
                            sub_lat2 is None
                            or abs(float(sub_lats[-1]) - sub_lat2) <= 1.0e-3
                        )
                    ):
                        if sub_di is not None and sub_di > 0.0:
                            di = -abs(sub_di) if i_neg else abs(sub_di)
                            sub_lons = (
                                sub_lon1 + np.arange(sub_ni, dtype=np.float64) * di
                            )
                            if sub_lon2 is not None:
                                delta = (
                                    (sub_lon2 - sub_lons[-1] + 180.0) % 360.0
                                ) - 180.0
                                if abs(delta) < abs(di):
                                    sub_lons[-1] = sub_lons[-1] + delta
                        elif sub_lon2 is not None:
                            span = (
                                ((sub_lon1 - sub_lon2) % 360.0)
                                if i_neg
                                else ((sub_lon2 - sub_lon1) % 360.0)
                            )
                            if span <= 0.0:
                                span = 360.0 * float(sub_ni - 1) / float(sub_ni)
                            sub_lons = sub_lon1 + (
                                -1.0 if i_neg else 1.0
                            ) * np.linspace(0.0, span, sub_ni, dtype=np.float64)
                        else:
                            di = (-1.0 if i_neg else 1.0) * (360.0 / float(4 * n_val))
                            sub_lons = (
                                sub_lon1 + np.arange(sub_ni, dtype=np.float64) * di
                            )
                        return regular_latlon_grid(
                            latitudes=sub_lats, longitudes=sub_lons
                        )
            raise ValueError(
                f"regional regular_gg spec (number_of_points={npts} != {8 * n_val * n_val}) "
                "cannot be represented as global F-grid"
            )
        if i_neg or j_pos:
            raise ValueError(
                "unsupported gribx scanning mode for global regular_gg: "
                f"i_scans_negatively={i_neg}, j_scans_positively={j_pos}"
            )
        return _parse_grid_str(f"F{n_val}")

    if family == "reduced_gg":
        if i_neg or j_pos:
            raise ValueError(
                "unsupported gribx scanning mode for global reduced_gg: "
                f"i_scans_negatively={i_neg}, j_scans_positively={j_pos}"
            )
        n_val = _get_int(spec, "N", "n")
        pl = spec.get("pl")
        if pl is not None:
            pl_arr = np.asarray(pl, dtype=np.int64)
            if pl_arr.shape == (2 * n_val,) and np.array_equal(
                pl_arr, octahedral_pl(n_val)
            ):
                return _parse_grid_str(f"O{n_val}")
            return classic_reduced_grid_from_pl(n_val, pl_arr)
        return _parse_grid_str(f"O{n_val}")

    if family == "healpix":
        return healpix_grid(
            _get_int(spec, "nside", "Nside"), str(spec.get("ordering") or "ring")
        )

    if family == "projection":
        if gtype == "varres_ll":
            lats_1d = _first_non_none(spec, "latitudes_1d", "latitudes", "latitude")
            lons_1d = _first_non_none(spec, "longitudes_1d", "longitudes", "longitude")
            if lats_1d is None or lons_1d is None:
                raise ValueError(
                    "gribx varres_ll spec requires 'latitudes_1d' and 'longitudes_1d'"
                )
            return irregular_latlon_grid(lats_1d, lons_1d)

        ni = _get_int(spec, "ni", "Ni", "Nx", default=1)
        nj = _get_int(spec, "nj", "Nj", "Ny", default=1)
        if gtype in {"rotated_ll", "rotated_latlon"}:
            lat_first = _get_float(spec, "lat_first", default=0.0)
            lon_first = _get_float(spec, "lon_first", default=0.0)
            di_raw = _get_opt_float(spec, "di", "di_deg")
            dj_raw = _get_opt_float(spec, "dj", "dj_deg")
            if di_raw is not None and di_raw > 0.0:
                dlon = -abs(di_raw) if i_neg else abs(di_raw)
            else:
                lon_last = _get_opt_float(spec, "lon_last")
                if lon_last is None or ni < 2:
                    raise ValueError(
                        "gribx rotated_ll spec requires di/di_deg or lon_last with ni >= 2"
                    )
                lon_span = (
                    ((lon_first - lon_last) % 360.0)
                    if i_neg
                    else ((lon_last - lon_first) % 360.0)
                )
                if lon_span == 0.0:
                    raise ValueError(
                        "gribx rotated_ll spec has zero longitude span without di/di_deg"
                    )
                dlon = (-1.0 if i_neg else 1.0) * (lon_span / float(ni - 1))
            if dj_raw is not None and dj_raw > 0.0:
                dlat = abs(dj_raw) if j_pos else -abs(dj_raw)
            else:
                lat_last = _get_opt_float(spec, "lat_last")
                if lat_last is None or nj < 2:
                    raise ValueError(
                        "gribx rotated_ll spec requires dj/dj_deg or lat_last with nj >= 2"
                    )
                dlat = (lat_last - lat_first) / float(nj - 1)
            return rotated_latlon_grid(
                nx=ni,
                ny=nj,
                dlon=dlon,
                dlat=dlat,
                south_pole_lat=_get_float(
                    spec, "lat_south_pole", "south_pole_lat", default=-90.0
                ),
                south_pole_lon=_get_float(
                    spec, "lon_south_pole", "south_pole_lon", default=0.0
                ),
                angle_of_rotation=_get_float(spec, "angle_of_rotation", default=0.0),
                rlat_start=lat_first,
                rlon_start=lon_first,
                earth_radius=earth_r,
                semi_major_axis=semi_a,
                semi_minor_axis=semi_b,
            )

        if gtype == "space_view":
            _validate_unrotated_grid_orientation(
                _get_opt_float(spec, "orientation_of_grid"), "space_view"
            )
            nr = _get_float(spec, "nr", default=6.6107)
            eff_a = semi_a if semi_a is not None else earth_r
            eff_b = semi_b if semi_b is not None else eff_a
            alt = (nr - 1.0) * eff_a
            earth_ang = 2.0 * math.asin(min(1.0, 1.0 / nr))
            grib_dx = _get_float(spec, "dx", "dx_m")
            grib_dy = _get_float(spec, "dy", "dy_m")
            if grib_dx <= 0.0 or grib_dy <= 0.0:
                raise ValueError("gribx space_view spec requires positive dx and dy")
            dx_rad = earth_ang / grib_dx
            dy_rad = (eff_b / eff_a) * earth_ang / grib_dy
            dx = -dx_rad if i_neg else dx_rad
            dy = dy_rad if j_pos else -dy_rad
            xp_raw = _get_float(spec, "xp", default=0.5 * (ni - 1))
            yp_raw = _get_float(spec, "yp", default=0.5 * (nj - 1))
            xo = _get_float(spec, "xo", default=0.0)
            yo = _get_float(spec, "yo", default=0.0)
            x0 = -(xp_raw - xo) * dx
            y0 = -(yp_raw - yo) * dy
            return ProjectedGrid(
                projection="space_view",
                nx=ni,
                ny=nj,
                dx=dx,
                dy=dy,
                x0=x0,
                y0=y0,
                lat0=_get_float(spec, "lap", default=0.0),
                lon0=_get_float(spec, "lop", default=0.0),
                earth_radius=earth_r,
                altitude=alt,
                semi_major_axis=semi_a,
                semi_minor_axis=semi_b,
            )

        dx_m = abs(_get_float(spec, "dx_m", "di_m", default=0.0))
        dy_m = abs(_get_float(spec, "dy_m", "dj_m", default=0.0))
        lat_first = _get_float(spec, "lat_first", default=0.0)
        lon_first = _get_float(spec, "lon_first", default=0.0)

        if gtype in {"transverse_mercator", "tmerc"}:
            x1 = _get_opt_float(spec, "x1")
            y1 = _get_opt_float(spec, "y1")
            x2 = _get_opt_float(spec, "x2")
            y2 = _get_opt_float(spec, "y2")
            if dx_m == 0.0 and x1 is not None and x2 is not None and ni > 1:
                dx_m = abs(x2 - x1) / float(ni - 1)
            if dy_m == 0.0 and y1 is not None and y2 is not None and nj > 1:
                dy_m = abs(y2 - y1) / float(nj - 1)
            dx = -dx_m if i_neg else dx_m
            dy = dy_m if j_pos else -dy_m
            kw: dict[str, Any] = {
                "lat0": _get_float(spec, "lat0", "lad", default=0.0),
                "lon0": _get_float(
                    spec, "central_longitude", "lov", "lon0", default=0.0
                ),
                "k0": _get_float(spec, "scale_factor", "k0", default=1.0),
                "earth_radius": earth_r,
                "semi_major_axis": semi_a,
                "semi_minor_axis": semi_b,
            }
            if x1 is not None and y1 is not None:
                fe = _get_float(spec, "false_easting", default=0.0)
                fn = _get_float(spec, "false_northing", default=0.0)
                x0 = x1 - fe
                y0 = y1 - fn
            else:
                x0, y0 = _resolve_projected_origin_from_first_latlon(
                    projection="transverse_mercator",
                    nx=ni,
                    ny=nj,
                    dx=dx,
                    dy=dy,
                    lat_first=lat_first,
                    lon_first=lon_first,
                    **kw,
                )
            return ProjectedGrid(
                projection="transverse_mercator",
                nx=ni,
                ny=nj,
                dx=dx,
                dy=dy,
                x0=x0,
                y0=y0,
                **kw,
            )

        dx = -dx_m if i_neg else dx_m
        dy = dy_m if j_pos else -dy_m

        if gtype in {"lambert", "lambert_conformal", "lambert_lam"}:
            splat = _get_float(spec, "lat_south_pole", "south_pole_lat", default=-90.0)
            splon = _get_float(spec, "lon_south_pole", "south_pole_lon", default=0.0)
            _validate_unrotated_lambert_south_pole(splat, splon)
            proj_name = "lambert_lam" if gtype == "lambert_lam" else "lambert_conformal"
            lat1 = _get_float(spec, "latin1", "lad", default=0.0)
            lat2 = _get_float(spec, "latin2", default=lat1)
            lat0 = _get_float(spec, "lad", default=lat1)
            lon0 = _get_float(spec, "lov", "lon0", default=0.0)
            kw = {
                "lat1": lat1,
                "lat2": lat2,
                "lat0": lat0,
                "lon0": lon0,
                "south_pole_lat": splat,
                "south_pole_lon": splon,
                "angle_of_rotation": _get_float(spec, "angle_of_rotation", default=0.0),
                "earth_radius": earth_r,
                "semi_major_axis": semi_a,
                "semi_minor_axis": semi_b,
            }
            x0, y0 = _resolve_projected_origin_from_first_latlon(
                projection=proj_name,
                nx=ni,
                ny=nj,
                dx=dx,
                dy=dy,
                lat_first=lat_first,
                lon_first=lon_first,
                **kw,
            )
            return ProjectedGrid(
                projection=proj_name, nx=ni, ny=nj, dx=dx, dy=dy, x0=x0, y0=y0, **kw
            )

        if gtype in {"mercator", "mercator_lam"}:
            _validate_unrotated_grid_orientation(
                _get_opt_float(spec, "orientation_of_grid"), "mercator"
            )
            kw = {
                "lat_ts": _get_float(spec, "lad", "lat_ts", default=0.0),
                "lat0": _get_float(spec, "lat0", default=0.0),
                "lon0": _get_float(spec, "lov", "lon0", default=0.0),
                "earth_radius": earth_r,
                "semi_major_axis": semi_a,
                "semi_minor_axis": semi_b,
            }
            x0, y0 = _resolve_projected_origin_from_first_latlon(
                projection="mercator",
                nx=ni,
                ny=nj,
                dx=dx,
                dy=dy,
                lat_first=lat_first,
                lon_first=lon_first,
                **kw,
            )
            return ProjectedGrid(
                projection="mercator", nx=ni, ny=nj, dx=dx, dy=dy, x0=x0, y0=y0, **kw
            )

        if gtype in {"polar_stereographic", "polar_stereographic_lam"}:
            lat_ts_raw = _get_opt_float(spec, "lad", "lat_ts")
            if spec.get("north_pole") is not None:
                npole = bool(spec["north_pole"])
            elif spec.get("south_pole_on_plane") is not None:
                npole = not bool(spec["south_pole_on_plane"])
            elif (pcf := _get_opt_int(spec, "projection_centre_flag")) is not None:
                npole = (pcf & 0x80) == 0
            elif lat_ts_raw is not None:
                npole = lat_ts_raw >= 0.0
            else:
                npole = True
            if lat_ts_raw is not None:
                hemi = 1.0 if npole else -1.0
                if (
                    not math.isfinite(lat_ts_raw)
                    or not (-90.0 <= lat_ts_raw <= 90.0)
                    or hemi * lat_ts_raw < 0.0
                ):
                    raise ValueError(
                        f"GRIB polar_stereographic lat_ts={lat_ts_raw} is incompatible with north_pole={npole}"
                    )
            kw = {
                "north_pole": npole,
                "lat_ts": (
                    lat_ts_raw if lat_ts_raw is not None else (60.0 if npole else -60.0)
                ),
                "lon0": _get_float(
                    spec, "lov", "orientation_of_grid", "lon0", default=0.0
                ),
                "earth_radius": earth_r,
                "semi_major_axis": semi_a,
                "semi_minor_axis": semi_b,
            }
            x0, y0 = _resolve_projected_origin_from_first_latlon(
                projection="polar_stereographic",
                nx=ni,
                ny=nj,
                dx=dx,
                dy=dy,
                lat_first=lat_first,
                lon_first=lon_first,
                **kw,
            )
            return ProjectedGrid(
                projection="polar_stereographic",
                nx=ni,
                ny=nj,
                dx=dx,
                dy=dy,
                x0=x0,
                y0=y0,
                **kw,
            )

        if gtype in {"lambert_azimuthal_equal_area", "laea"}:
            kw = {
                "lat0": _get_float(
                    spec, "standard_parallel", "lad", "lat0", default=0.0
                ),
                "lon0": _get_float(
                    spec, "central_longitude", "lov", "lon0", default=0.0
                ),
                "earth_radius": earth_r,
                "semi_major_axis": semi_a,
                "semi_minor_axis": semi_b,
            }
            x0, y0 = _resolve_projected_origin_from_first_latlon(
                projection="laea",
                nx=ni,
                ny=nj,
                dx=dx,
                dy=dy,
                lat_first=lat_first,
                lon_first=lon_first,
                **kw,
            )
            return ProjectedGrid(
                projection="laea", nx=ni, ny=nj, dx=dx, dy=dy, x0=x0, y0=y0, **kw
            )

        if gtype in {"albers", "aea", "albers_equal_area"}:
            lat1 = _get_float(spec, "latin1", "lad", default=0.0)
            lat2 = _get_float(spec, "latin2", default=lat1)
            kw = {
                "lat1": lat1,
                "lat2": lat2,
                "lat0": _get_float(spec, "lad", default=lat1),
                "lon0": _get_float(
                    spec, "lov", "central_longitude", "lon0", default=0.0
                ),
                "earth_radius": earth_r,
                "semi_major_axis": semi_a,
                "semi_minor_axis": semi_b,
            }
            x0, y0 = _resolve_projected_origin_from_first_latlon(
                projection="albers",
                nx=ni,
                ny=nj,
                dx=dx,
                dy=dy,
                lat_first=lat_first,
                lon_first=lon_first,
                **kw,
            )
            return ProjectedGrid(
                projection="albers", nx=ni, ny=nj, dx=dx, dy=dy, x0=x0, y0=y0, **kw
            )

        raise ValueError(f"unsupported gribx projection grid_type: {gtype!r}")

    if family in {"unstructured", "irregular_latlon"} and (
        spec.get("latitudes") is not None and spec.get("longitudes") is not None
    ):
        return unstructured_grid(spec["latitudes"], spec["longitudes"])

    raise ValueError(
        f"unsupported gribx grid_spec family/grid_type: {family!r}/{gtype!r}"
    )


def _extract_axis_range(
    spec: Mapping[str, Any],
    axis_key: str,
    shape_idx: int,
    inc_idx: int,
    default_n: Any,
    default_d: Any,
) -> tuple[int, float, float]:
    axis = spec.get(axis_key)
    shape = spec.get("shape")
    inc = (
        spec.get("grid")
        if isinstance(spec.get("grid"), (list, tuple))
        else spec.get("increment")
    )
    n_hint = (
        shape[shape_idx]
        if isinstance(shape, (list, tuple)) and len(shape) >= 2
        else default_n
    )
    d_hint = (
        inc[inc_idx] if isinstance(inc, (list, tuple)) and len(inc) >= 2 else default_d
    )

    if isinstance(axis, (list, tuple)) and len(axis) == 3:
        start, stop, step = float(axis[0]), float(axis[1]), float(axis[2])
        if step == 0.0:
            raise ValueError(f"axis '{axis_key}' step cannot be zero")
        if (stop - start) != 0.0 and (stop - start) * step < 0.0:
            raise ValueError(
                f"axis '{axis_key}' range [{start}, {stop}] is incompatible with step {step}"
            )
        n_val = int(round((stop - start) / step)) + 1
        return n_val, start, step
    if isinstance(axis, (list, tuple)) and len(axis) == 2:
        start, stop = float(axis[0]), float(axis[1])
        if d_hint is not None:
            step = float(d_hint)
            if step == 0.0:
                raise ValueError(f"axis '{axis_key}' step cannot be zero")
            if (stop - start) != 0.0 and (stop - start) * step < 0.0:
                raise ValueError(
                    f"axis '{axis_key}' range [{start}, {stop}] is incompatible with step {step}"
                )
            n_val = int(round((stop - start) / step)) + 1
            return n_val, start, step
        if n_hint is not None:
            n_val = int(n_hint)
            if n_val <= 0:
                raise ValueError(
                    f"axis '{axis_key}' size must be positive, got {n_val}"
                )
            step = 0.0 if n_val <= 1 else (stop - start) / float(n_val - 1)
            return n_val, start, step
    start = float(axis) if isinstance(axis, (int, float)) else 0.0
    if n_hint is None or d_hint is None:
        raise ValueError(
            f"projection spec requires '{axis_key}' [start, stop, step] or 'shape' and increment"
        )
    return int(n_hint), start, float(d_hint)


def from_grid_spec(spec: Mapping[str, Any] | str) -> Any:
    """Construct a FullPos grid from an ``eckit::geo`` JSON/dict spec or a ``gribx.grid_spec(...)`` mapping."""
    if isinstance(spec, str):
        stripped = spec.strip()
        if stripped.startswith("{"):
            parsed_json = json.loads(stripped)
            if not isinstance(parsed_json, Mapping):
                raise FullposGridError(
                    "JSON grid_spec must decode to an object",
                    hint='Provide a JSON object such as \'{"grid": "O320"}\' or \'{"type": "regular_ll", "resolution": 1.0}\'.',
                )
            spec = parsed_json
        else:
            return named_grid(stripped)

    if not isinstance(spec, Mapping):
        raise FullposGridError(
            f"from_grid_spec expects a mapping or JSON/name string, got {type(spec).__name__}",
            hint="Pass a dict grid spec, a JSON object string, or a named grid string like 'O320'.",
        )

    if "family" in spec:
        return _from_gribx_grid_spec(spec)

    if isinstance(spec.get("grid"), str):
        parsed_named = named_grid(
            str(spec["grid"]),
            equatorial_latitude=spec.get("equatorial_latitude"),
            target_north_pole=spec.get("target_north_pole"),
            target_south_pole=spec.get("target_south_pole"),
            target_null_island=spec.get("target_null_island"),
        )
        if isinstance(parsed_named, HealpixGrid):
            return _apply_healpix_overrides(parsed_named, spec)
        if (
            isinstance(parsed_named, RegularLatLonGrid)
            and parsed_named.kind == "regular_ll"
        ):
            return _apply_regular_latlon_overrides(parsed_named, spec)
        return parsed_named

    raw_type = (
        str(spec.get("type", spec.get("grid_type", spec.get("gridType", ""))))
        .strip()
        .lower()
        .replace("-", "_")
    )
    if raw_type in {"cubed_sphere_lfric", "lfric"}:
        return lfric_cubed_sphere_grid(
            int(spec["n"]),
            arrangement=get_opt_str(spec, "arrangement", "C"),
            equatorial_latitude=spec.get("equatorial_latitude"),
            target_north_pole=spec.get("target_north_pole"),
            target_south_pole=spec.get("target_south_pole"),
            target_null_island=spec.get("target_null_island"),
            name=spec.get("name"),
        )
    if raw_type == "cubed_sphere" or ("n" in spec and "layout" in spec):
        return CubedSphereGrid(
            n=int(spec["n"]),
            layout=get_opt_str(spec, "layout", "equiangular"),
            earth_radius=get_opt_float(spec, "earth_radius", EARTH_RADIUS_ECMWF),
            name=spec.get("name"),
        )
    if raw_type == "healpix" or "nside" in spec or "Nside" in spec:
        return parse_healpix_grid(spec)
    if raw_type in {"regular_gg", "reduced_gg", "gaussian", "octahedral"}:
        pl = spec.get("pl")
        if pl is not None:
            pl_arr = np.asarray(pl, dtype=np.int64)
            n_raw = _first_non_none(spec, "n", "N")
            n_val = int(n_raw) if n_raw is not None else int(pl_arr.size // 2)
            if pl_arr.shape == (2 * n_val,) and np.array_equal(
                pl_arr, octahedral_pl(n_val)
            ):
                return _parse_grid_str(f"O{n_val}")
            return classic_reduced_grid_from_pl(n_val, pl_arr)
        n_raw = _first_non_none(spec, "n", "N")
        if n_raw is None:
            raise ValueError(f"{raw_type} grid_spec requires 'n'")
        n_val = int(n_raw)
        if raw_type == "reduced_gg" and not bool(spec.get("octahedral", False)):
            raise ValueError(
                "reduced_gg grid_spec requires 'pl' (or use type='octahedral')"
            )
        prefix = "O" if raw_type in {"octahedral", "reduced_gg"} else "F"
        return _parse_grid_str(f"{prefix}{n_val}")
    if raw_type in {"irregular_ll", "irregular_latlon"}:
        lats = _first_non_none(spec, "latitudes", "latitude", "lat")
        lons = _first_non_none(spec, "longitudes", "longitude", "lon")
        if lats is None or lons is None:
            raise ValueError(
                "irregular_ll grid_spec requires 'latitudes' and 'longitudes'"
            )
        return irregular_latlon_grid(lats, lons, name=spec.get("name"))
    if raw_type in {"unstructured", "unstructured_grid"}:
        lats = _first_non_none(spec, "latitudes", "latitude", "lat")
        lons = _first_non_none(spec, "longitudes", "longitude", "lon")
        if lats is None or lons is None:
            raise ValueError(
                "unstructured grid_spec requires 'latitudes' and 'longitudes'"
            )
        return unstructured_grid(
            lats,
            lons,
            cell_areas=spec.get("cell_areas"),
            triangles=spec.get("triangles"),
            quads=spec.get("quads"),
            cell_offsets=spec.get("cell_offsets"),
            cell_vertices=spec.get("cell_vertices"),
            name=str(spec.get("name") or "unstructured"),
        )
    if raw_type in {"curvilinear", "curvilinear_grid"}:
        lats = _first_non_none(spec, "latitudes", "latitude", "lats", "lats_2d")
        lons = _first_non_none(spec, "longitudes", "longitude", "lons", "lons_2d")
        if lats is None or lons is None:
            raise ValueError(
                "curvilinear grid_spec requires 'latitudes' and 'longitudes'"
            )
        return curvilinear_grid(
            lats,
            lons,
            periodic_x=bool(spec.get("periodic_x", False)),
            tripolar_north=bool(spec.get("tripolar_north", False)),
            cell_areas=spec.get("cell_areas"),
            name=str(spec.get("name") or "curvilinear"),
        )
    if raw_type in {"regular_ll", "latlon", "regular_latlon"} or (
        raw_type == ""
        and (
            _first_non_none(
                spec,
                "latitudes",
                "longitudes",
                "latitude",
                "longitude",
                "resolution",
                "lat_step",
                "lon_step",
            )
            is not None
            or isinstance(spec.get("grid"), (list, tuple))
        )
    ):
        return parse_regular_latlon_grid(spec)

    # Projected grid spec (eckit::geo or flat Projection dict)
    proj_map = spec.get("projection")
    if isinstance(proj_map, Mapping):
        merged = dict(spec)
        ptype_raw = (
            str(proj_map.get("type", raw_type)).strip().lower().replace("-", "_")
        )
    else:
        merged = dict(spec)
        ptype_raw = raw_type

    alias_proj = {
        "lambert": "lambert_conformal",
        "lambert_conformal": "lambert_conformal",
        "lcc": "lambert_conformal",
        "lambert_lam": "lambert_lam",
        "mercator": "mercator",
        "polar_stereographic": "polar_stereographic",
        "rotated_ll": "rotated_latlon",
        "rotated_latlon": "rotated_latlon",
        "rotated": "rotated_latlon",
        "laea": "laea",
        "lambert_azimuthal_equal_area": "laea",
        "transverse_mercator": "transverse_mercator",
        "tmerc": "transverse_mercator",
        "albers": "albers",
        "aea": "albers",
        "albers_equal_area": "albers",
        "space_view": "space_view",
        "geos": "space_view",
        "geostationary": "space_view",
    }
    if ptype_raw not in alias_proj:
        raise ValueError(
            f"unsupported grid_spec type/projection: {raw_type or ptype_raw!r}"
        )
    proj = alias_proj[ptype_raw]

    p_src = proj_map if isinstance(proj_map, Mapping) else merged
    earth_r, semi_a, semi_b = _parse_figure_spec(
        _first_non_none(p_src, "figure", "ellipsoid")
        or _first_non_none(merged, "figure", "ellipsoid", "earth")
    )
    if semi_a is None and (
        merged.get("semi_major_axis") is not None
        or merged.get("semi_minor_axis") is not None
    ):
        semi_a = (
            float(merged["semi_major_axis"])
            if merged.get("semi_major_axis") is not None
            else None
        )
        semi_b = (
            float(merged["semi_minor_axis"])
            if merged.get("semi_minor_axis") is not None
            else None
        )
    if merged.get("earth_radius") is not None:
        earth_r = float(merged["earth_radius"])

    lat0_explicit = False
    if "center" in p_src and isinstance(p_src["center"], (list, tuple)):
        lon0 = float(p_src["center"][0])
        lat0 = float(p_src["center"][1])
        lat0_explicit = True
    else:
        lon0 = _get_float(p_src, "lon0", "central_longitude", default=0.0)
        lat0_raw = _get_opt_float(p_src, "lat0", "latitude_of_projection_origin")
        if lat0_raw is not None:
            lat0 = lat0_raw
            lat0_explicit = True
        else:
            lat0 = 0.0

    dx_default = (
        _first_non_none(merged, "dx", "dlon")
        if proj == "rotated_latlon"
        else merged.get("dx")
    )
    dy_default = (
        _first_non_none(merged, "dy", "dlat")
        if proj == "rotated_latlon"
        else merged.get("dy")
    )
    nx, x_start, dx = _extract_axis_range(
        merged, "x", 1, 0, _first_non_none(merged, "nx", "Ni", "Nx"), dx_default
    )
    ny, y_start, dy = _extract_axis_range(
        merged, "y", 0, 1, _first_non_none(merged, "ny", "Nj", "Ny"), dy_default
    )

    if proj == "rotated_latlon":
        sp_pair = p_src.get("south_pole")
        splat_default = (
            float(sp_pair[1])
            if isinstance(sp_pair, (list, tuple)) and len(sp_pair) >= 2
            else -90.0
        )
        splon_default = (
            float(sp_pair[0])
            if isinstance(sp_pair, (list, tuple)) and len(sp_pair) >= 2
            else 0.0
        )
        splat = _get_float(p_src, "south_pole_lat", default=splat_default)
        splon = _get_float(p_src, "south_pole_lon", default=splon_default)
        return ProjectedGrid(
            projection="rotated_latlon",
            nx=nx,
            ny=ny,
            rlon_start=_get_float(merged, "rlon_start", default=x_start),
            rlat_start=_get_float(merged, "rlat_start", default=y_start),
            dlon=_get_float(merged, "dlon", default=dx),
            dlat=_get_float(merged, "dlat", default=dy),
            south_pole_lat=splat,
            south_pole_lon=splon,
            angle_of_rotation=_get_float(p_src, "angle_of_rotation", default=0.0),
            earth_radius=earth_r,
            semi_major_axis=semi_a,
            semi_minor_axis=semi_b,
            name=merged.get("name"),
        )

    sp = _first_non_none(p_src, "standard_parallel", "standard_parallels")
    lat1: float | None = None
    lat2: float | None = None
    if isinstance(sp, (list, tuple)):
        lat1 = float(sp[0])
        lat2 = float(sp[1] if len(sp) > 1 else sp[0])
    elif sp is not None:
        lat1 = float(sp)
        lat2 = lat1
    else:
        lat1 = _get_opt_float(p_src, "lat1")
        lat2 = _get_opt_float(p_src, "lat2")

    k0 = _get_float(
        p_src, "k0", "scale_factor", default=_get_float(merged, "k0", default=1.0)
    )
    lat_ts_raw = _get_opt_float(p_src, "lat_ts")
    lat_ts = (
        lat_ts_raw
        if lat_ts_raw is not None
        else (
            float(lat1)
            if lat1 is not None and proj in {"mercator", "polar_stereographic"}
            else 0.0
        )
    )
    if p_src.get("north_pole") is not None:
        north_pole = bool(p_src["north_pole"])
    elif p_src.get("south_pole_on_plane") is not None:
        north_pole = not bool(p_src["south_pole_on_plane"])
    elif lat0_explicit and lat0 != 0.0:
        north_pole = bool(lat0 > 0.0)
    elif lat_ts_raw is not None or lat1 is not None:
        north_pole = bool(lat_ts >= 0.0)
    else:
        north_pole = True
    splat = _get_float(p_src, "south_pole_lat", default=-90.0)
    splon = _get_float(p_src, "south_pole_lon", default=0.0)
    ang_rot = _get_float(p_src, "angle_of_rotation", default=0.0)
    alt = _get_float(p_src, "altitude", default=35_785_831.0)
    sweep = str(p_src.get("sweep_axis") or "y")

    if merged.get("false_xy") is not None:
        fx, fy = merged["false_xy"]
        x0 = x_start - float(fx)
        y0 = y_start - float(fy)
    elif merged.get("false_lonlat") is not None:
        flon, flat = merged["false_lonlat"]
        fx_fwd, fy_fwd = _resolve_projected_origin_from_first_latlon(
            projection=proj,
            nx=nx,
            ny=ny,
            dx=dx,
            dy=dy,
            lat_first=float(flat),
            lon_first=float(flon),
            lat1=lat1,
            lat2=lat2,
            lat0=lat0,
            lon0=lon0,
            lat_ts=lat_ts,
            north_pole=north_pole,
            south_pole_lat=splat,
            south_pole_lon=splon,
            angle_of_rotation=ang_rot,
            earth_radius=earth_r,
            altitude=alt,
            sweep_axis=sweep,
            semi_major_axis=semi_a,
            semi_minor_axis=semi_b,
            k0=k0,
        )
        x0 = x_start + fx_fwd
        y0 = y_start + fy_fwd
    else:
        x0 = _get_float(merged, "x0", default=x_start)
        y0 = _get_float(merged, "y0", default=y_start)

    return ProjectedGrid(
        projection=proj,
        nx=nx,
        ny=ny,
        dx=dx,
        dy=dy,
        x0=x0,
        y0=y0,
        lat1=lat1,
        lat2=lat2,
        lat0=lat0,
        lon0=lon0,
        lat_ts=lat_ts,
        north_pole=north_pole,
        south_pole_lat=splat,
        south_pole_lon=splon,
        angle_of_rotation=ang_rot,
        earth_radius=earth_r,
        altitude=alt,
        sweep_axis=sweep,
        semi_major_axis=semi_a,
        semi_minor_axis=semi_b,
        k0=k0,
        name=merged.get("name"),
    )


def to_grid_spec(grid: Any) -> dict[str, Any]:
    """Serialize any supported FullPos grid descriptor into an ``eckit::geo``-compatible dict."""
    if isinstance(grid, GaussianGrid):
        if grid.kind == "octahedral":
            return {"type": "octahedral", "n": int(grid.n)}
        if grid.kind == "classic_reduced" and grid.pl is not None:
            return {
                "type": "reduced_gg",
                "n": int(grid.n),
                "pl": [int(v) for v in grid.pl],
            }
        return {"type": "regular_gg", "n": int(grid.n)}
    if isinstance(grid, RegularLatLonGrid):
        if grid.is_irregular_ll:
            lats, lons = _regular_latlon_axes_ro(grid)
            return {
                "type": "irregular_ll",
                "latitudes": [float(v) for v in lats],
                "longitudes": [float(v) for v in lons],
                "name": grid.name,
            }
        lats, lons = _regular_latlon_axes_ro(grid)
        return {
            "type": "regular_ll",
            "latitudes": [float(v) for v in lats],
            "longitudes": [float(v) for v in lons],
            "name": grid.name,
        }
    if isinstance(grid, HealpixGrid):
        return {"type": "healpix", "nside": int(grid.nside), "order": grid.order}
    if isinstance(grid, CubedSphereGrid):
        return {
            "type": "cubed_sphere",
            "n": int(grid.n),
            "layout": grid.layout,
            "earth_radius": float(grid.earth_radius),
            "name": grid.name,
        }
    if isinstance(grid, CurvilinearGrid):
        spec_cg: dict[str, Any] = {
            "type": "curvilinear",
            "latitudes": [[float(v) for v in row] for row in grid.lats_2d],
            "longitudes": [[float(v) for v in row] for row in grid.lons_2d],
            "periodic_x": bool(grid.periodic_x),
            "tripolar_north": bool(grid.tripolar_north),
            "name": grid.name,
        }
        if grid.cell_areas is not None:
            spec_cg["cell_areas"] = grid.cell_areas.tolist()
        return spec_cg
    if isinstance(grid, ProjectedGrid):
        if grid.name in {
            "LAEA-EFAS-5km",
            "SMUFF-OPERA-2km",
        } and grid == _resolve_named_preset(grid.name):
            return {"grid": grid.name}
        spec: dict[str, Any] = {
            "type": grid.projection,
            "nx": int(grid.nx),
            "ny": int(grid.ny),
            "dx": float(grid.dx),
            "dy": float(grid.dy),
            "x0": float(grid.x0),
            "y0": float(grid.y0),
            "lat0": float(grid.lat0),
            "lon0": float(grid.lon0),
            "earth_radius": float(grid.earth_radius),
        }
        if grid.lat1 is not None:
            spec["lat1"] = float(grid.lat1)
        if grid.lat2 is not None:
            spec["lat2"] = float(grid.lat2)
        if grid.k0 != 1.0:
            spec["k0"] = float(grid.k0)
        if grid.lat_ts != 0.0:
            spec["lat_ts"] = float(grid.lat_ts)
        if grid.projection == "polar_stereographic":
            spec["north_pole"] = bool(grid.north_pole)
        if grid.projection in {"lambert_conformal", "lambert_lam", "rotated_latlon"}:
            if (
                grid.projection != "lambert_conformal"
                or grid.south_pole_lat != -90.0
                or grid.south_pole_lon != 0.0
                or grid.angle_of_rotation != 0.0
            ):
                spec["south_pole_lat"] = float(grid.south_pole_lat)
                spec["south_pole_lon"] = float(grid.south_pole_lon)
                spec["angle_of_rotation"] = float(grid.angle_of_rotation)
        if grid.projection == "rotated_latlon":
            spec["rlat_start"] = float(grid.rlat_start)
            spec["rlon_start"] = float(grid.rlon_start)
            spec["dlat"] = float(grid.dlat)
            spec["dlon"] = float(grid.dlon)
        if grid.projection == "space_view":
            spec["altitude"] = float(grid.altitude)
            spec["sweep_axis"] = str(grid.sweep_axis)
        if grid.semi_major_axis is not None:
            spec["semi_major_axis"] = float(grid.semi_major_axis)
        if grid.semi_minor_axis is not None:
            spec["semi_minor_axis"] = float(grid.semi_minor_axis)
        if grid.name is not None:
            spec["name"] = grid.name
        return spec
    if isinstance(grid, UnstructuredGrid):
        if (
            grid._lfric_params is not None
            and not grid.has_connectivity
            and grid.cell_areas is None
        ):
            n_val, arr, eq_lat, sp_pair = grid._lfric_params
            if grid.name == f"CS-LFR-{n_val}-{arr}":
                lfric_spec: dict[str, Any] = {"grid": grid.name}
                if eq_lat is not None:
                    lfric_spec["equatorial_latitude"] = float(eq_lat)
                if sp_pair is not None:
                    lfric_spec["target_south_pole"] = [
                        float(sp_pair[0]),
                        float(sp_pair[1]),
                    ]
                return lfric_spec
        m = _CS_LFR_RE.match(grid.name)
        if m and not grid.has_connectivity and grid.cell_areas is None:
            canon = lfric_cubed_sphere_grid(
                int(m.group(1)), arrangement=(m.group(2) or "C").upper()
            )
            if (
                grid.name == canon.name
                and np.array_equal(grid.lats, canon.lats)
                and np.array_equal(grid.lons, canon.lons)
            ):
                return {"grid": grid.name}
        spec_ug: dict[str, Any] = {
            "type": "unstructured",
            "latitudes": [float(v) for v in grid.lats],
            "longitudes": [float(v) for v in grid.lons],
            "name": grid.name,
        }
        if grid.cell_areas is not None:
            spec_ug["cell_areas"] = grid.cell_areas.tolist()
        if grid.triangles is not None:
            spec_ug["triangles"] = grid.triangles.tolist()
        if grid.quads is not None:
            spec_ug["quads"] = grid.quads.tolist()
        if grid.cell_offsets is not None:
            spec_ug["cell_offsets"] = grid.cell_offsets.tolist()
        if grid.cell_vertices is not None:
            spec_ug["cell_vertices"] = grid.cell_vertices.tolist()
        return spec_ug
    raise TypeError(f"unsupported grid type for to_grid_spec: {type(grid).__name__}")


_LAZY_AREA_EXPORTS: dict[str, tuple[str, str]] = {
    "crop_area": (".area", "crop_area"),
    "shift_longitude": (".area", "shift_longitude"),
}

if TYPE_CHECKING:
    from .area import (
        crop_area as crop_area,
        shift_longitude as shift_longitude,
    )


def __getattr__(name: str) -> Any:
    target = _LAZY_AREA_EXPORTS.get(name)
    if target is not None:
        mod_rel, attr_name = target
        value = getattr(import_module(mod_rel, __package__), attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
