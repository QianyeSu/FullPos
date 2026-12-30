"""Thread-safe lazy prepared target/source geometry cache shared on ``Regridder``."""

from __future__ import annotations

import contextlib
import contextvars
import threading
from collections.abc import Iterator, Mapping
from types import MappingProxyType
from typing import Any

import numpy as np

from ..grids import (
    GaussianGrid,
    ProjectedGrid,
    RegularLatLonGrid,
)
from ._grid_utils import (
    _CF_LAT_ATTRS,
    _CF_LON_ATTRS,
    _grid_horiz_shape,
    _target_horiz_coords,
)

_ACTIVE_PREPARED_GEOM: contextvars.ContextVar[_PreparedGeometryCache | None] = (
    contextvars.ContextVar("fullpos_active_prepared_geom", default=None)
)


def _freeze_ro_array(arr: Any) -> Any:
    """Return a read-only NumPy array (zero-copy view if writable) or pass non-arrays through."""
    if not isinstance(arr, np.ndarray):
        return arr
    if not arr.flags.writeable:
        return arr
    view = arr.view()
    view.setflags(write=False)
    return view


def _freeze_mapping_arrays(mapping: dict[str, Any]) -> dict[str, Any]:
    """Freeze all top-level NumPy arrays in ``mapping`` in-place as read-only."""
    for key, val in list(mapping.items()):
        if isinstance(val, np.ndarray):
            mapping[key] = _freeze_ro_array(val)
    return mapping


def _freeze_coord_entry(val: Any) -> Any:
    """Freeze a coordinate entry (ndarray, 2-tuple, or CF-1.8 3-tuple) for safe cache storage."""
    if isinstance(val, tuple):
        if len(val) == 3:
            dims, arr, attrs = val
            frozen_attrs: Any = (
                MappingProxyType(dict(attrs)) if isinstance(attrs, Mapping) else attrs
            )
            return (dims, _freeze_ro_array(arr), frozen_attrs)
        if len(val) == 2:
            return (val[0], _freeze_ro_array(val[1]))
        return val
    return _freeze_ro_array(val)


@contextlib.contextmanager
def use_prepared_geom(cache: _PreparedGeometryCache | None) -> Iterator[None]:
    """Bind ``cache`` to the active call context for nested leaf interpolation kernels."""
    if cache is None:
        yield
        return
    token = _ACTIVE_PREPARED_GEOM.set(cache)
    try:
        yield
    finally:
        _ACTIVE_PREPARED_GEOM.reset(token)


def get_active_prepared_geom() -> _PreparedGeometryCache | None:
    """Return the active ``_PreparedGeometryCache`` if inside a ``Regridder`` call."""
    return _ACTIVE_PREPARED_GEOM.get()


class _PreparedGeometryCache:
    """Thread-safe, read-only cache of prepared target/source geometry for one ``Regridder``.

    Shared safely across ``Regridder._clone_with_src_mask`` clones and concurrent Dask
    thread-pool workers, and stripped during ``__getstate__`` so pickled regridders stay
    lightweight.
    """

    def __init__(self, source_grid: Any, target_grid: Any) -> None:
        self.source_grid = source_grid
        self.target_grid = target_grid
        self.lock = threading.RLock()
        self._resolved_target: dict[str, Any] | None = None
        self._horiz_source_meta: dict[str, Any] | None = None
        self._horiz_prepared_source_meta: (
            tuple[bool, bool, bool, np.ndarray, float, np.ndarray, int] | None
        ) = None
        self._conservative_source_spec: dict[str, Any] | None = None
        self._conservative_target_spec: dict[str, Any] | None = None
        self._unstructured_source_geom: dict[str, Any] | None = None
        self._unstructured_target_geom: dict[str, Any] | None = None
        self._healpix_target_rad: (
            tuple[np.ndarray, np.ndarray, tuple[int, ...], np.ndarray | None] | None
        ) = None
        self._healpix_target_deg: tuple[np.ndarray, np.ndarray] | None = None
        self._target_coords: dict[str, Any] | None = None

    def matches_target(self, target_grid: Any) -> bool:
        return target_grid is self.target_grid

    def matches_source(self, source_grid: Any) -> bool:
        return source_grid is self.source_grid

    def clear(self) -> None:
        with self.lock:
            self._resolved_target = None
            self._horiz_source_meta = None
            self._horiz_prepared_source_meta = None
            self._conservative_source_spec = None
            self._conservative_target_spec = None
            self._unstructured_source_geom = None
            self._unstructured_target_geom = None
            self._healpix_target_rad = None
            self._healpix_target_deg = None
            self._target_coords = None

    def get_resolved_target(self, target_grid: Any) -> dict[str, Any] | None:
        if not self.matches_target(target_grid):
            return None
        cached = self._resolved_target
        if cached is not None:
            return cached
        with self.lock:
            cached = self._resolved_target
            if cached is not None:
                return cached
            from .horizontal import _resolve_target

            resolved = _resolve_target(
                target_lats=None,
                target_lons=None,
                target_grid=target_grid,
            )
            _freeze_mapping_arrays(resolved)
            resolved["_lock"] = self.lock
            self._resolved_target = resolved
            return resolved

    def get_horiz_source_meta(self, source_grid: Any) -> dict[str, Any] | None:
        if not self.matches_source(source_grid):
            return None
        if not isinstance(source_grid, (GaussianGrid, RegularLatLonGrid)):
            return None
        cached = self._horiz_source_meta
        if cached is not None:
            return cached
        with self.lock:
            cached = self._horiz_source_meta
            if cached is not None:
                return cached
            from .horizontal import (
                _resolve_source_geometry,
                _resolve_source_pl,
            )

            nloen = _resolve_source_pl(
                source_pl=None, source_grid=source_grid, attrs=None
            )
            source_shape, src_lats, src_lons = _resolve_source_geometry(
                source_pl=nloen,
                source_grid=source_grid,
                values=np.empty(0, dtype=np.float64),
            )
            meta = {
                "nloen": _freeze_ro_array(nloen),
                "source_shape": source_shape,
                "src_lats": _freeze_ro_array(src_lats),
                "src_lons": _freeze_ro_array(src_lons),
            }
            self._horiz_source_meta = meta
            return meta

    def get_horiz_prepared_source_meta(
        self, source_grid: Any
    ) -> tuple[bool, bool, bool, np.ndarray, float, np.ndarray, int] | None:
        if not self.matches_source(source_grid):
            return None
        if not isinstance(source_grid, (GaussianGrid, RegularLatLonGrid)):
            return None
        cached = self._horiz_prepared_source_meta
        if cached is not None:
            return cached
        with self.lock:
            cached = self._horiz_prepared_source_meta
            if cached is not None:
                return cached
            src_meta = self.get_horiz_source_meta(source_grid)
            if src_meta is None:
                return None
            from .horizontal import _prepare_source_for_prepared_kernels

            flip_lat, flip_lon, drop_seam, src_lats_rad, lon0, nloen_i32, nsrc_n = (
                _prepare_source_for_prepared_kernels(
                    src_lats=src_meta["src_lats"],
                    src_lons=src_meta["src_lons"],
                    nloen=src_meta["nloen"],
                )
            )
            prepared = (
                flip_lat,
                flip_lon,
                drop_seam,
                _freeze_ro_array(src_lats_rad),
                lon0,
                _freeze_ro_array(nloen_i32),
                nsrc_n,
            )
            self._horiz_prepared_source_meta = prepared
            return prepared

    def get_conservative_target_spec(self, target_grid: Any) -> dict[str, Any] | None:
        if not self.matches_target(target_grid):
            return None
        cached = self._conservative_target_spec
        if cached is not None:
            return cached
        with self.lock:
            cached = self._conservative_target_spec
            if cached is not None:
                return cached
            from .conservative import grid_to_conservative_spec

            spec = _freeze_mapping_arrays(grid_to_conservative_spec(target_grid))
            self._conservative_target_spec = spec
            return spec

    def get_conservative_source_spec(self, source_grid: Any) -> dict[str, Any] | None:
        if not self.matches_source(source_grid):
            return None
        cached = self._conservative_source_spec
        if cached is not None:
            return cached
        with self.lock:
            cached = self._conservative_source_spec
            if cached is not None:
                return cached
            from .conservative import grid_to_conservative_spec

            spec = _freeze_mapping_arrays(grid_to_conservative_spec(source_grid))
            self._conservative_source_spec = spec
            return spec

    def get_unstructured_target_geom(self, target_grid: Any) -> dict[str, Any] | None:
        if not self.matches_target(target_grid):
            return None
        cached = self._unstructured_target_geom
        if cached is not None:
            return cached
        with self.lock:
            cached = self._unstructured_target_geom
            if cached is not None:
                return cached
            if isinstance(target_grid, ProjectedGrid):
                resolved = self.get_resolved_target(target_grid)
                assert resolved is not None
                from .horizontal import _target_rad_arrays

                flat_lats_rad, flat_lons_rad = _target_rad_arrays(
                    resolved, lon0=0.0, nextafter_lon=False
                )
                shape = resolved["shape"]
                geom: dict[str, Any] = {
                    "grid": target_grid,
                    "shape": shape,
                    "npoints": int(np.prod(shape)),
                    "lats_rad": _freeze_ro_array(flat_lats_rad),
                    "lons_rad": _freeze_ro_array(flat_lons_rad),
                    "lats_deg": None,
                    "lons_deg": None,
                    "disk_mask": _freeze_ro_array(resolved.get("disk_mask")),
                }
            else:
                from .unstructured import _target_entry_from_grid

                geom = _target_entry_from_grid(target_grid)
                _freeze_mapping_arrays(geom)
            self._unstructured_target_geom = geom
            return geom

    def get_unstructured_source_geom(self, source_grid: Any) -> dict[str, Any] | None:
        if not self.matches_source(source_grid):
            return None
        cached = self._unstructured_source_geom
        if cached is not None:
            return cached
        with self.lock:
            cached = self._unstructured_source_geom
            if cached is not None:
                return cached
            from .unstructured import _source_entry_from_grid

            geom = _freeze_mapping_arrays(_source_entry_from_grid(source_grid))
            self._unstructured_source_geom = geom
            return geom

    def get_healpix_target_rad(
        self, target_grid: Any
    ) -> tuple[np.ndarray, np.ndarray, tuple[int, ...], np.ndarray | None] | None:
        if not self.matches_target(target_grid):
            return None
        cached = self._healpix_target_rad
        if cached is not None:
            return cached
        with self.lock:
            cached = self._healpix_target_rad
            if cached is not None:
                return cached
            if isinstance(target_grid, ProjectedGrid):
                resolved = self.get_resolved_target(target_grid)
                assert resolved is not None
                t_shape = resolved["shape"]
                t_lats_rad = np.deg2rad(resolved["lats"])
                t_lons_rad = np.deg2rad(resolved["lons"])
                disk_mask = resolved.get("disk_mask")
            else:
                from .conservative import _grid_packed_latlon_rad

                t_lats_rad, t_lons_rad = _grid_packed_latlon_rad(target_grid)
                t_shape = _grid_horiz_shape(target_grid)
                disk_mask = None
            entry = (
                _freeze_ro_array(t_lats_rad),
                _freeze_ro_array(t_lons_rad),
                t_shape,
                _freeze_ro_array(disk_mask),
            )
            self._healpix_target_rad = entry
            return entry

    def get_healpix_target_deg(
        self, target_grid: Any
    ) -> tuple[np.ndarray, np.ndarray] | None:
        if not self.matches_target(target_grid):
            return None
        cached = self._healpix_target_deg
        if cached is not None:
            return cached
        with self.lock:
            cached = self._healpix_target_deg
            if cached is not None:
                return cached
            entry = (
                _freeze_ro_array(target_grid.lat_values()),
                _freeze_ro_array(target_grid.lon_values()),
            )
            self._healpix_target_deg = entry
            return entry

    def get_target_coords(self, target_grid: Any) -> dict[str, Any]:
        if not self.matches_target(target_grid):
            return _target_horiz_coords(target_grid)[1]
        cached = self._target_coords
        if cached is not None:
            return cached
        with self.lock:
            cached = self._target_coords
            if cached is not None:
                return cached
            if isinstance(target_grid, ProjectedGrid):
                resolved = self.get_resolved_target(target_grid)
                assert resolved is not None
                raw_lats = _freeze_ro_array(resolved.get("raw_lats", resolved["lats"]))
                raw_lons = _freeze_ro_array(resolved.get("raw_lons", resolved["lons"]))
                coords: dict[str, Any] = {
                    "y": _freeze_ro_array(target_grid.y_values()),
                    "x": _freeze_ro_array(target_grid.x_values()),
                    "latitude": (
                        ("y", "x"),
                        raw_lats,
                        MappingProxyType(dict(_CF_LAT_ATTRS)),
                    ),
                    "longitude": (
                        ("y", "x"),
                        raw_lons,
                        MappingProxyType(dict(_CF_LON_ATTRS)),
                    ),
                }
            else:
                _, raw_coords = _target_horiz_coords(target_grid)
                coords = {k: _freeze_coord_entry(v) for k, v in raw_coords.items()}
            self._target_coords = coords
            return coords
