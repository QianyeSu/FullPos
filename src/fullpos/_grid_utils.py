"""Shared internal Gaussian-grid and array-layout helpers.

Intentionally keeps ``xarray`` and ``fullpos._fullpos_rs`` unloaded at import
time to preserve PEP 562 lazy startup and zero-xarray NumPy fast paths.
"""

from __future__ import annotations

import math
from collections.abc import Hashable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .errors import FullposArgumentError
from .grids import (
    EARTH_RADIUS_ECMWF,
    CubedSphereGrid,
    GaussianGrid,
    ProjectedGrid,
    RegularLatLonGrid,
    _native_pl_i32,
    _packed_latitudes_ro,
    _packed_longitudes_ro,
    parse_grid,
)

if TYPE_CHECKING:
    import xarray as xr


def _chunk_slices(nfield: int, chunk_size: int | None) -> Iterator[tuple[int, int]]:
    if chunk_size is None:
        yield 0, nfield
        return
    chunk = int(chunk_size)
    if chunk <= 0:
        raise ValueError("chunk_size must be a positive integer or None")
    for start in range(0, nfield, chunk):
        yield start, min(start + chunk, nfield)


def _native_pl(grid: GaussianGrid) -> np.ndarray:
    """Return the cached int32 row-length vector expected by native ECTRANS kernels."""
    return _native_pl_i32(grid)


def _resolve_input_horiz_shape(
    arr_shape: tuple[int, ...],
    default_shape: tuple[int, ...],
    grid,
    axis: int | tuple[int, ...],
) -> tuple[int, ...]:
    """Resolve input horizontal shape, supporting both ``(6, N, N)`` and ``(6*N*N,)`` for CubedSphereGrid."""
    if not isinstance(grid, CubedSphereGrid):
        return default_shape
    n = int(grid.n)
    npts = int(grid.size)
    if isinstance(axis, tuple):
        if len(axis) == 1:
            return (npts,)
        if len(axis) == 3:
            return (6, n, n)
        raise ValueError(
            f"CubedSphereGrid requires a 3-axis tuple (6, {n}, {n}) or 1-axis ({npts},), got {axis!r}"
        )
    if int(axis) == -1:
        if len(arr_shape) >= 3 and arr_shape[-3:] == (6, n, n):
            return (6, n, n)
        if len(arr_shape) >= 1 and arr_shape[-1] == npts:
            return (npts,)
        return (6, n, n)
    return (npts,)


def _extract_cubed_sphere_da_dims(
    da: xr.DataArray,
    grid: CubedSphereGrid,
) -> tuple[tuple[str, ...], list[str]]:
    """Identify 3D ``(panel, y, x)`` or 1D flattened ``(6*N*N,)`` cubed-sphere dims on a DataArray."""
    n = int(grid.n)
    npts = int(grid.size)
    for candidates in (("panel", "y", "x"), ("face", "y", "x"), ("nf", "Ydim", "Xdim")):
        if all(d in da.dims for d in candidates) and tuple(
            da.sizes[d] for d in candidates
        ) == (6, n, n):
            return candidates, [str(d) for d in da.dims if d not in candidates]
    if da.ndim >= 3 and da.shape[-3:] == (6, n, n):
        hdims = (str(da.dims[-3]), str(da.dims[-2]), str(da.dims[-1]))
        return hdims, [str(d) for d in da.dims if d not in hdims]
    for dim in ("values", "cell", "cells", "pixel", "pixels", "rgrid", *da.dims):
        if dim in da.dims and da.sizes[dim] == npts:
            dim_s = str(dim)
            return (dim_s,), [str(d) for d in da.dims if d != dim]
    raise ValueError(
        f"could not identify cubed-sphere dims (6, {n}, {n}) or ({npts},) in {da.dims}"
    )


def _horizontal_shape(grid) -> tuple[int, ...]:
    if isinstance(grid, str):
        grid = parse_grid(grid)
    shape = getattr(grid, "shape", None)
    if shape is not None:
        return tuple(int(dim) for dim in shape)
    if getattr(grid, "is_reduced", False):
        return (int(grid.size),)
    return (int(grid.nlat), int(grid.work_nlon))


def _find_packed_dim(obj: xr.DataArray, grid: GaussianGrid) -> str:
    for dim in obj.dims:
        if obj.sizes[dim] == grid.size:
            return str(dim)
    raise ValueError(f"could not find packed reduced dimension with size {grid.size}")


def _parse_grid_mapping_names(raw: object) -> set[str]:
    """Extract CF-1.8 ``grid_mapping`` coordinate names from simple or extended strings."""
    if not isinstance(raw, str):
        return set()
    text = raw.strip()
    if not text:
        return set()
    tokens = text.split()
    if len(tokens) == 1:
        name = tokens[0].rstrip(":")
        return {name} if name else set()
    colon_names = {tok[:-1] for tok in tokens if tok.endswith(":") and len(tok) > 1}
    if colon_names:
        return colon_names
    return set(tokens)


def _referenced_grid_mapping_names(obj) -> set[str] | None:
    """Collect any CF-1.8 ``grid_mapping`` coord names referenced by ``obj`` (or ``None``)."""
    refs: set[str] | None = None

    def _collect(mapping) -> None:
        nonlocal refs
        if not mapping:
            return
        raw = mapping.get("grid_mapping")
        if raw is None:
            return
        names = _parse_grid_mapping_names(raw)
        if names:
            if refs is None:
                refs = set(names)
            else:
                refs.update(names)

    _collect(getattr(obj, "attrs", None))
    _collect(getattr(obj, "encoding", None))
    data_vars = getattr(obj, "data_vars", None)
    if data_vars is not None:
        for da in data_vars.values():
            _collect(getattr(da, "attrs", None))
            _collect(getattr(da, "encoding", None))
    return refs


def is_grid_mapping_coord(
    name: Hashable,
    coord,
    *,
    referenced_names: set[str] | None = None,
) -> bool:
    """Return whether ``coord`` is a 0-D CF-1.8 ``grid_mapping`` / CRS scalar coordinate."""
    if getattr(coord, "ndim", None) != 0:
        return False
    attrs = getattr(coord, "attrs", None)
    if attrs and (
        "grid_mapping_name" in attrs or "crs_wkt" in attrs or "spatial_ref" in attrs
    ):
        return True
    return bool(referenced_names and str(name) in referenced_names)


def _strip_grid_mapping_coords(obj, referenced_names: set[str] | None = None):
    """Drop stale 0-D CF-1.8 ``grid_mapping``/CRS coordinates from an xarray object."""
    stale = [
        name
        for name, coord in obj.coords.items()
        if coord.ndim == 0
        and is_grid_mapping_coord(name, coord, referenced_names=referenced_names)
    ]
    if not stale:
        return obj
    return obj.drop_vars(stale)


def _leading_coords(
    obj: xr.DataArray,
    leading_dims: list[str],
    *,
    drop_grid_mapping: bool = True,
) -> dict:
    leading_set = set(leading_dims)
    referenced = _referenced_grid_mapping_names(obj) if drop_grid_mapping else None
    coords = {}
    for name, coord in obj.coords.items():
        if not set(coord.dims).issubset(leading_set):
            continue
        if (
            drop_grid_mapping
            and coord.ndim == 0
            and is_grid_mapping_coord(name, coord, referenced_names=referenced)
        ):
            continue
        coords[name] = getattr(coord, "variable", coord)
    return coords


def _packed_latitudes(grid: GaussianGrid) -> np.ndarray:
    return _packed_latitudes_ro(grid).copy()


def _packed_longitudes(grid: GaussianGrid) -> np.ndarray:
    return _packed_longitudes_ro(grid).copy()


def _grid_name(grid) -> str:
    return (
        getattr(grid, "display_name", None)
        or getattr(grid, "canonical_name", None)
        or getattr(grid, "name", None)
        or str(grid)
    )


def _normalize_horizontal_axes(
    ndim: int,
    horizontal_ndim: int,
    axis: int | tuple[int, ...] | None,
) -> tuple[int, ...]:
    axes: tuple[int, ...]
    if axis is None:
        axes = tuple(range(ndim - horizontal_ndim, ndim))
    elif horizontal_ndim == 1:
        if isinstance(axis, tuple):
            if len(axis) != 1:
                raise ValueError("1D horizontal input requires a single axis")
            axes = (int(axis[0]),)
        else:
            axes = (int(axis),)
    elif isinstance(axis, tuple):
        axes = tuple(int(v) for v in axis)
    elif int(axis) == -1:
        axes = tuple(range(ndim - horizontal_ndim, ndim))
    else:
        raise ValueError(
            "2D horizontal input uses two horizontal dimensions; "
            "pass axis=(row_axis, col_axis)"
        )

    axes = tuple(a + ndim if a < 0 else a for a in axes)
    if len(axes) != horizontal_ndim or len(set(axes)) != horizontal_ndim:
        raise ValueError(
            f"axis must identify {horizontal_ndim} horizontal dimension(s)"
        )
    if any(a < 0 or a >= ndim for a in axes):
        raise ValueError("axis is out of bounds")
    return axes


def _resolve_horizontal_axes(
    arr,
    expected_shape: tuple[int, ...],
    axis: int | tuple[int, ...] | None,
) -> tuple[int, ...]:
    axes = _normalize_horizontal_axes(arr.ndim, len(expected_shape), axis)
    actual_shape = tuple(arr.shape[a] for a in axes)
    if actual_shape != expected_shape:
        raise ValueError(
            f"horizontal shape must be {expected_shape}, got {actual_shape}"
        )
    return axes


def _move_horizontal_axes_to_end(
    arr: Any,
    expected_shape: tuple[int, ...],
    axis: int | tuple[int, ...] | None = -1,
) -> tuple[Any, tuple[Any, ...], tuple[int, ...], tuple[int, ...] | None]:
    """Move horizontal axes to trailing positions, returning ``(moved, leading_shape, axes, inv_perm)``."""
    axes = _resolve_horizontal_axes(arr, expected_shape, axis)
    leading_axes = tuple(i for i in range(arr.ndim) if i not in axes)
    perm = leading_axes + axes
    is_identity = perm == tuple(range(arr.ndim))
    moved = arr if is_identity else arr.transpose(*perm)
    leading_shape = moved.shape[: len(leading_axes)]
    inv_perm = None if is_identity else tuple(perm.index(i) for i in range(arr.ndim))
    return moved, leading_shape, axes, inv_perm


def _move_horizontal_to_end(
    arr: np.ndarray,
    expected_shape: tuple[int, ...],
    axis: int | tuple[int, ...] | None = -1,
) -> tuple[np.ndarray, tuple[int, ...], tuple[int, ...] | None]:
    moved, leading_shape, axes, inv_perm = _move_horizontal_axes_to_end(
        arr, expected_shape, axis
    )
    return moved, leading_shape, (None if inv_perm is None else axes)


def _move_horizontal_to_end_inv_perm(
    arr: Any,
    expected_shape: tuple[int, ...],
    axis: int | tuple[int, ...] | None = -1,
) -> tuple[Any, tuple[Any, ...], tuple[int, ...] | None]:
    moved, leading_shape, _, inv_perm = _move_horizontal_axes_to_end(
        arr, expected_shape, axis
    )
    return moved, leading_shape, inv_perm


def _restore_horizontal_order(
    leading_count: int,
    target_horizontal_ndim: int,
    original_axes: tuple[int, ...],
    source_horizontal_ndim: int,
) -> list[int]:
    input_ndim = leading_count + source_horizontal_ndim
    source_axes = tuple(
        axis if axis >= 0 else axis + input_ndim for axis in original_axes
    )
    leading_source_axes = [
        axis for axis in range(input_ndim) if axis not in source_axes
    ]
    leading_result_axes = list(range(leading_count))
    target_result_axes = list(
        range(leading_count, leading_count + target_horizontal_ndim)
    )

    result_axis_by_label = dict(
        zip(leading_source_axes, leading_result_axes, strict=False)
    )
    insert_at = min(source_axes)
    desired_labels: list[tuple[str, int]] = []
    inserted_target = False
    for axis in range(input_ndim):
        if axis == insert_at:
            desired_labels.extend(
                ("target", idx) for idx in range(target_horizontal_ndim)
            )
            inserted_target = True
        if axis not in source_axes:
            desired_labels.append(("leading", axis))
    if not inserted_target:
        desired_labels.extend(("target", idx) for idx in range(target_horizontal_ndim))

    return [
        target_result_axes[value] if kind == "target" else result_axis_by_label[value]
        for kind, value in desired_labels
    ]


def _infer_dataset_source_grid_fallback(ds, source_grid=None, *, parse_fn=None):
    """Best-effort Dataset-level source grid fallback when no explicit ``source_grid`` is given."""
    if source_grid is not None:
        return None
    from .metadata import infer_source_grid

    try:
        inferred = infer_source_grid(ds)
    except ValueError:
        return None
    return parse_fn(inferred) if parse_fn is not None else inferred


def _effective_dataset_var_source_grid(da, source_grid, ds_source_grid):
    """Return explicit ``source_grid`` or Dataset fallback only when ``da.attrs`` lacks GRIB grid metadata."""
    if source_grid is not None:
        return source_grid
    if ds_source_grid is not None:
        from .metadata import has_grid_metadata

        if not has_grid_metadata(da.attrs):
            return ds_source_grid
    return None


def _is_invalid_grid_metadata(da) -> bool:
    """Return ``True`` when ``da.attrs`` carries GRIB grid hints that fail grid inference."""
    from .metadata import has_grid_metadata, infer_source_grid

    if not has_grid_metadata(da.attrs):
        return False
    try:
        infer_source_grid(da)
    except ValueError:
        return True
    return False


def _match_lazy_chunks(
    raw: Any,
    ref_lazy: Any,
    *,
    horizontal_ndim: int | None = None,
) -> Any:
    """Convert ``raw`` to a lazy array matching ``ref_lazy`` chunks without single-chunk collapse."""
    import dask.array as lazy_mod

    if hasattr(raw, "chunks"):
        return raw
    arr = np.asarray(raw)
    if arr.shape == ref_lazy.shape:
        return lazy_mod.from_array(arr, chunks=ref_lazy.chunks)
    if (
        horizontal_ndim is not None
        and horizontal_ndim > 0
        and arr.ndim >= horizontal_ndim
    ):
        lead_n = arr.ndim - horizontal_ndim
        ref_lead_n = ref_lazy.ndim - horizontal_ndim
        if lead_n == ref_lead_n and arr.shape[:lead_n] == ref_lazy.shape[:lead_n]:
            target_chunks = ref_lazy.chunks[:lead_n] + tuple(
                (int(s),) for s in arr.shape[lead_n:]
            )
            return lazy_mod.from_array(arr, chunks=target_chunks)
    return lazy_mod.from_array(arr, chunks="auto")


def _move_horizontal_from_end(
    arr: np.ndarray,
    target_horizontal_shape: tuple[int, ...],
    original_axes: tuple[int, ...],
    source_horizontal_ndim: int,
) -> np.ndarray:
    target_horizontal_ndim = len(target_horizontal_shape)
    leading_count = arr.ndim - target_horizontal_ndim
    output_order = _restore_horizontal_order(
        leading_count, target_horizontal_ndim, original_axes, source_horizontal_ndim
    )
    return np.transpose(arr, output_order)


def _validate_positive_radius(value: object, name: str = "radius") -> float:
    """Validate that a planet radius is a finite, strictly positive real number (not ``bool``)."""
    hint = (
        "Use the default grid/Earth radius or pass a positive finite radius in meters."
    )
    if isinstance(value, (bool, np.bool_)):
        raise FullposArgumentError(
            f"{name} must be a positive finite float, got bool {value!r}",
            hint=hint,
        )
    try:
        r = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise FullposArgumentError(
            f"{name} must be a positive finite float, got {value!r}",
            hint=hint,
        ) from exc
    if not math.isfinite(r) or r <= 0.0:
        raise FullposArgumentError(
            f"{name} must be positive and finite, got {value!r}",
            hint=hint,
        )
    return r


def _authalic_radius_sq_from_axes(a: float, b: float | None) -> float:
    """Return squared authalic sphere radius [m^2] from semi-major/minor axes ``(a, b)``."""
    eff_b = a if b is None else b
    if eff_b >= a * (1.0 - 1.0e-15):
        return a * a
    e2 = 1.0 - (eff_b * eff_b) / (a * a)
    e = math.sqrt(max(e2, 0.0))
    if e < 1.0e-8:
        return a * a
    qp = 1.0 + ((1.0 - e2) / e) * math.atanh(e)
    return 0.5 * a * a * qp


def _authalic_radius_from_axes(a: float, b: float | None) -> float:
    """Return authalic sphere radius [m] from semi-major/minor axes ``(a, b)``."""
    if b is None or b >= a * (1.0 - 1.0e-15):
        return a
    return math.sqrt(_authalic_radius_sq_from_axes(a, b))


def _projected_authalic_radius_sq(grid: ProjectedGrid) -> float:
    """Return squared authalic sphere radius [m^2] matching a ProjectedGrid figure."""
    eff_a = (
        float(grid.semi_major_axis)
        if grid.semi_major_axis is not None
        else float(grid.earth_radius)
    )
    eff_b = float(grid.semi_minor_axis) if grid.semi_minor_axis is not None else eff_a
    return _authalic_radius_sq_from_axes(eff_a, eff_b)


def _extract_grid_figure_radius(grid: Any) -> float | None:
    """Extract planet radius [m] from a grid's figure attributes, or ``None`` if absent."""
    if grid is None:
        return None
    semi_major = getattr(grid, "semi_major_axis", None)
    semi_minor = getattr(grid, "semi_minor_axis", None)
    raw_a = (
        semi_major if semi_major is not None else getattr(grid, "earth_radius", None)
    )
    if raw_a is None:
        return None
    a_name = "grid.semi_major_axis" if semi_major is not None else "grid.earth_radius"
    a = _validate_positive_radius(raw_a, a_name)
    b = (
        _validate_positive_radius(semi_minor, "grid.semi_minor_axis")
        if semi_minor is not None
        else None
    )
    return _authalic_radius_from_axes(a, b)


def resolve_grid_radius(
    grid: Any = None,
    *,
    radius: float | None = None,
    default: float = EARTH_RADIUS_ECMWF,
    fallback_grid: Any = None,
) -> float:
    """Resolve planet radius [m] from explicit ``radius``, grid figure, or ``default``.

    Priority:
    1. Explicit ``radius`` when not ``None`` (validated finite and strictly positive).
    2. ``grid`` figure (``semi_major_axis`` / ``semi_minor_axis`` authalic radius, or
       ``earth_radius``).
    3. ``fallback_grid`` figure when ``grid`` defines no figure.
    4. ``default`` (defaults to ``EARTH_RADIUS_ECMWF = 6371229.0`` m).
    """
    if radius is not None:
        return _validate_positive_radius(radius, "radius")
    for candidate in (grid, fallback_grid):
        r = _extract_grid_figure_radius(candidate)
        if r is not None:
            return r
    return _validate_positive_radius(default, "radius")


@dataclass(frozen=True, slots=True)
class RegularGridOrient:
    """Forward and inverse orientation transform for regular ``(..., lat, lon)`` arrays."""

    flip_lat: bool = False
    flip_lon: bool = False
    drop_seam: bool = False
    lon_shift: int = 0

    @property
    def is_identity(self) -> bool:
        return not (
            self.flip_lat or self.flip_lon or self.drop_seam or self.lon_shift != 0
        )

    def canonical_shape(self, caller_horiz_shape: tuple[int, ...]) -> tuple[int, ...]:
        """Return canonical trailing horizontal shape corresponding to ``caller_horiz_shape``."""
        if self.drop_seam and len(caller_horiz_shape) == 2:
            return (caller_horiz_shape[0], caller_horiz_shape[1] - 1)
        return caller_horiz_shape

    def caller_shape(self, canonical_horiz_shape: tuple[int, ...]) -> tuple[int, ...]:
        """Return caller trailing horizontal shape corresponding to ``canonical_horiz_shape``."""
        if self.drop_seam and len(canonical_horiz_shape) == 2:
            return (canonical_horiz_shape[0], canonical_horiz_shape[1] + 1)
        return canonical_horiz_shape

    def to_canonical(self, arr: np.ndarray) -> np.ndarray:
        """Transform ``(..., lat, lon)`` from caller orientation to canonical N-to-S ``[0, 360)``."""
        if self.is_identity:
            return arr
        out = arr
        if self.flip_lat:
            out = out[..., ::-1, :]
        if self.flip_lon:
            out = out[..., :, ::-1]
        if self.drop_seam:
            out = out[..., :, :-1]
        if self.lon_shift:
            out = np.roll(out, self.lon_shift, axis=-1)
        return out

    def to_canonical_into(self, arr: np.ndarray, out: np.ndarray) -> np.ndarray:
        """Transform ``(..., lat, lon)`` from caller orientation into pre-allocated ``out``."""
        src = arr
        if self.flip_lat:
            src = src[..., ::-1, :]
        if self.flip_lon:
            src = src[..., :, ::-1]
        if self.drop_seam:
            src = src[..., :, :-1]
        nlon = src.shape[-1] if src.ndim >= 1 else 0
        shift = (self.lon_shift % nlon) if (self.lon_shift and nlon > 0) else 0
        if shift:
            out[..., :, shift:] = src[..., :, :-shift]
            out[..., :, :shift] = src[..., :, -shift:]
        else:
            out[...] = src
        return out

    def from_canonical(self, arr: np.ndarray) -> np.ndarray:
        """Invert :meth:`to_canonical`, restoring caller ``(..., lat, lon)`` orientation."""
        if self.is_identity:
            return arr
        out = arr
        if self.lon_shift:
            out = np.roll(out, -self.lon_shift, axis=-1)
        if self.drop_seam:
            out = np.concatenate([out, out[..., :, :1]], axis=-1)
        if self.flip_lon:
            out = out[..., :, ::-1]
        if self.flip_lat:
            out = out[..., ::-1, :]
        return out

    def from_canonical_into(self, arr: np.ndarray, out: np.ndarray) -> np.ndarray:
        """Invert :meth:`to_canonical` directly into pre-allocated caller-oriented ``out``."""
        dst = out
        if self.flip_lat:
            dst = dst[..., ::-1, :]
        if self.flip_lon:
            dst = dst[..., :, ::-1]
        nlon = arr.shape[-1] if arr.ndim >= 1 else 0
        dst_main = dst[..., :, :-1] if self.drop_seam else dst
        shift = ((-self.lon_shift) % nlon) if (self.lon_shift and nlon > 0) else 0
        if shift:
            dst_main[..., :, shift:] = arr[..., :, :-shift]
            dst_main[..., :, :shift] = arr[..., :, -shift:]
        else:
            dst_main[...] = arr
        if self.drop_seam and nlon > 0:
            seam_col = (self.lon_shift % nlon) if self.lon_shift else 0
            dst[..., :, -1:] = arr[..., :, seam_col : seam_col + 1]
        return out

    def extract_slab_into(
        self,
        arr: np.ndarray,
        start: int,
        stop: int,
        *,
        lead_shape: tuple[int, ...],
        out: np.ndarray,
    ) -> np.ndarray:
        """Extract flat leading slice ``[start:stop]`` of ``arr`` and orient into ``out``."""
        if not lead_shape:
            return self.to_canonical_into(arr, out)
        if len(lead_shape) == 1:
            return self.to_canonical_into(arr[start:stop], out)
        if arr.flags.c_contiguous:
            flat_lead = arr.reshape((-1, *arr.shape[len(lead_shape) :]))
            return self.to_canonical_into(flat_lead[start:stop], out)
        for loc, flat_idx in enumerate(range(start, stop)):
            idx_tup = np.unravel_index(flat_idx, lead_shape)
            self.to_canonical_into(arr[idx_tup], out[loc])
        return out


_IDENTITY_ORIENT = RegularGridOrient()


def _detect_axis_orient(
    src_lats: np.ndarray | None,
    src_lons: np.ndarray | None,
    *,
    require_global_lon: bool,
) -> tuple[RegularGridOrient, int, float | None]:
    """Detect ``(RegularGridOrient, nlon, global_lon0)`` from 1D numeric latitude/longitude arrays."""
    if src_lats is not None and src_lons is not None and require_global_lon:
        from .interpolation.kernels import _normalize_regular_axes_meta

        flip_lat, flip_lon, drop_seam, _, lon0, nlon = _normalize_regular_axes_meta(
            src_lats, src_lons
        )
        lon_shift = 0
        if nlon > 0 and abs(lon0) > 1.0e-12:
            dlon = 360.0 / float(nlon)
            shift_f = lon0 / dlon
            shift_i = round(shift_f)
            if abs(shift_f - shift_i) <= 1.0e-4:
                lon_shift = int(shift_i) % nlon
        return (
            RegularGridOrient(flip_lat, flip_lon, drop_seam, lon_shift),
            nlon,
            float(lon0) if nlon > 0 else None,
        )

    flip_lat = False
    if src_lats is not None and src_lats.size >= 2:
        if not np.all(np.isfinite(src_lats)):
            raise ValueError("source_lats must be finite")
        diffs = np.diff(src_lats)
        if np.all(diffs > 0.0):
            flip_lat = True
        elif not np.all(diffs < 0.0):
            raise ValueError(
                "source_lats must be strictly monotonic (ascending or descending)"
            )

    flip_lon = False
    drop_seam = False
    lon_shift = 0
    nlon = 0
    global_lon0: float | None = None
    if src_lons is not None and src_lons.size >= 1:
        if not np.all(np.isfinite(src_lons)):
            raise ValueError("source_lons must be finite")
        lons = src_lons
        if lons.size >= 2 and lons[1] < lons[0]:
            flip_lon = True
            lons = lons[::-1]
        if lons.size >= 3 and np.isclose(
            abs(lons[-1] - lons[0]), 360.0, rtol=0.0, atol=1.0e-5
        ):
            drop_seam = True
            lons = lons[:-1]
        nlon = int(lons.size)
        if nlon >= 2:
            expected_step = 360.0 / float(nlon)
            lon_diffs = np.diff(lons)
            is_global = bool(
                np.allclose(lon_diffs, expected_step, rtol=1.0e-4, atol=1.0e-4)
            )
            if require_global_lon and not is_global:
                raise ValueError(
                    "regular horizontal source_lons must be uniformly spaced over 360 degrees"
                )
            if is_global:
                global_lon0 = float(lons[0])
                if require_global_lon and abs(global_lon0) > 1.0e-12:
                    shift_f = global_lon0 / expected_step
                    shift_i = round(shift_f)
                    if abs(shift_f - shift_i) <= 1.0e-4:
                        lon_shift = int(shift_i) % nlon
    return (
        RegularGridOrient(flip_lat, flip_lon, drop_seam, lon_shift),
        nlon,
        global_lon0,
    )


def _extract_numeric_1d_coord(obj: Any, dim: str) -> np.ndarray | None:
    if dim not in obj.coords:
        return None
    coord = obj.coords[dim]
    if coord.ndim != 1 or not np.issubdtype(coord.dtype, np.number):
        return None
    return np.asarray(coord.values, dtype=np.float64)


def _resolve_regular_grid_orient(
    obj: Any,
    horizontal_dims: tuple[str, ...],
    grid: Any,
) -> RegularGridOrient:
    """Resolve the relative regular-grid orientation transform from ``obj`` to ``grid``."""
    if len(horizontal_dims) != 2:
        return _IDENTITY_ORIENT
    is_reg_gauss = isinstance(grid, GaussianGrid) and not grid.is_reduced
    is_reg_ll = isinstance(grid, RegularLatLonGrid)
    if not (is_reg_gauss or is_reg_ll):
        return _IDENTITY_ORIENT

    lat_dim, lon_dim = horizontal_dims
    src_lats = _extract_numeric_1d_coord(obj, lat_dim)
    src_lons = _extract_numeric_1d_coord(obj, lon_dim)
    if src_lats is None and src_lons is None:
        return _IDENTITY_ORIENT

    da_orient, nlon, da_lon0 = _detect_axis_orient(
        src_lats, src_lons, require_global_lon=is_reg_gauss
    )
    if is_reg_gauss:
        return da_orient

    assert isinstance(grid, RegularLatLonGrid)
    g_lats = grid.lat_values()
    g_lons = grid.lon_values()
    g_orient, g_nlon, g_lon0 = _detect_axis_orient(
        g_lats, g_lons, require_global_lon=False
    )
    drop_seam = bool(
        da_orient.drop_seam
        and not g_orient.drop_seam
        and (not nlon or nlon == int(grid.nlon))
    )
    rel_shift = 0
    if da_lon0 is not None and g_lon0 is not None and nlon > 0 and nlon == g_nlon:
        dlon = 360.0 / float(nlon)
        shift_f = (da_lon0 - g_lon0) / dlon
        shift_i = round(shift_f)
        if abs(shift_f - shift_i) <= 1.0e-4:
            asc_shift = int(shift_i) % nlon
            rel_shift = (-asc_shift) % nlon if g_orient.flip_lon else asc_shift
            if drop_seam and g_orient.flip_lon:
                rel_shift = (rel_shift - 1) % nlon
    rel_orient = RegularGridOrient(
        flip_lat=(da_orient.flip_lat ^ g_orient.flip_lat)
        if src_lats is not None
        else False,
        flip_lon=(da_orient.flip_lon ^ g_orient.flip_lon)
        if src_lons is not None
        else False,
        drop_seam=drop_seam,
        lon_shift=rel_shift,
    )
    return _IDENTITY_ORIENT if rel_orient.is_identity else rel_orient


def _resolve_mask_orient(
    raw_mask: Any,
    horizontal_dims: tuple[str, ...],
    source_grid: Any,
    *,
    fallback_orient: RegularGridOrient,
) -> RegularGridOrient:
    """Resolve regular-grid orientation for a source mask (labeled or positional)."""
    if raw_mask is None:
        return _IDENTITY_ORIENT
    from ._xarray_compat import is_dataarray

    if is_dataarray(raw_mask) and len(horizontal_dims) == 2:
        mask_hdims: tuple[str, ...] | None = None
        if all(d in raw_mask.dims for d in horizontal_dims):
            mask_hdims = horizontal_dims
        elif "latitude" in raw_mask.dims and "longitude" in raw_mask.dims:
            mask_hdims = ("latitude", "longitude")
        elif "lat" in raw_mask.dims and "lon" in raw_mask.dims:
            mask_hdims = ("lat", "lon")
        if mask_hdims is not None:
            lat_d, lon_d = mask_hdims
            has_lat = _extract_numeric_1d_coord(raw_mask, lat_d) is not None
            has_lon = _extract_numeric_1d_coord(raw_mask, lon_d) is not None
            if has_lat or has_lon:
                resolved = _resolve_regular_grid_orient(
                    raw_mask, mask_hdims, source_grid
                )
                return RegularGridOrient(
                    flip_lat=resolved.flip_lat if has_lat else fallback_orient.flip_lat,
                    flip_lon=resolved.flip_lon if has_lon else fallback_orient.flip_lon,
                    drop_seam=(
                        resolved.drop_seam if has_lon else fallback_orient.drop_seam
                    ),
                    lon_shift=(
                        resolved.lon_shift if has_lon else fallback_orient.lon_shift
                    ),
                )
    return fallback_orient


def _apply_regular_orient_block(
    block: np.ndarray,
    *,
    orient: RegularGridOrient,
) -> np.ndarray:
    """Apply a :class:`RegularGridOrient` transform to one eager ndarray block."""
    return orient.to_canonical(np.asarray(block))


def _apply_regular_grid_orient(arr: Any, orient: RegularGridOrient) -> Any:
    """Normalize trailing ``(..., lat, lon)`` orientation eagerly (NumPy) or lazily (Dask)."""
    if orient.is_identity:
        return arr

    from ._xarray_compat import is_dask_array

    if is_dask_array(arr):
        from ._resource_budget import map_blocks_with_context

        horiz_start = arr.ndim - 2
        rechunk_spec = {
            ax: -1 for ax in range(horiz_start, arr.ndim) if len(arr.chunks[ax]) > 1
        }
        d_in = arr.rechunk(rechunk_spec) if rechunk_spec else arr
        nlat_out = int(d_in.shape[-2])
        nlon_out = int(d_in.shape[-1]) - (1 if orient.drop_seam else 0)
        out_chunks = d_in.chunks[:horiz_start] + ((nlat_out,), (nlon_out,))
        return map_blocks_with_context(
            _apply_regular_orient_block,
            d_in,
            orient=orient,
            dtype=d_in.dtype,
            chunks=out_chunks,
            meta=np.empty((), dtype=d_in.dtype),
        )

    return _apply_regular_orient_block(np.asarray(arr), orient=orient)


def _extract_oriented_regular_da_data(
    da: Any,
    horizontal_dims: tuple[str, ...],
    grid: Any,
    *,
    keep_lazy: bool = False,
) -> tuple[Any, RegularGridOrient]:
    """Extract canonical-oriented array data from a transposed regular-grid ``DataArray``.

    Preserves lazy Dask arrays when ``keep_lazy=True`` and returns a zero-copy
    view when ``orient.is_identity`` is ``True``.
    """
    parsed_grid = parse_grid(grid) if isinstance(grid, str) else grid
    orient = (
        _resolve_regular_grid_orient(da, horizontal_dims, parsed_grid)
        if (parsed_grid is not None and len(horizontal_dims) == 2)
        else _IDENTITY_ORIENT
    )
    from ._xarray_compat import is_dask_array

    raw_data: Any = (
        da.data if (keep_lazy and is_dask_array(da.data)) else np.asarray(da.values)
    )
    if not orient.is_identity:
        raw_data = _apply_regular_grid_orient(raw_data, orient)
    return raw_data, orient


def _apply_regular_grid_orient_to_mask(
    mask: Any,
    orient: RegularGridOrient,
    *,
    horiz_shape: tuple[int, ...],
) -> Any:
    """Apply a :class:`RegularGridOrient` transform to a 2D/ND or flattened horizontal mask."""
    if mask is None or orient.is_identity or len(horiz_shape) != 2:
        return mask

    m_shape = tuple(int(s) for s in mask.shape)
    if len(m_shape) >= 2 and m_shape[-2:] == horiz_shape:
        return _apply_regular_grid_orient(mask, orient)

    n_src = int(horiz_shape[0]) * int(horiz_shape[1])
    if len(m_shape) >= 1 and m_shape[-1] == n_src:
        lead = m_shape[:-1]
        reshaped = mask.reshape((*lead, *horiz_shape))
        oriented = _apply_regular_grid_orient(reshaped, orient)
        new_n_src = int(oriented.shape[-2]) * int(oriented.shape[-1])
        return oriented.reshape((*lead, new_n_src))

    return mask


def _validate_regular_coord_alignment(
    ref: Any,
    other: Any,
    horizontal_dims: tuple[str, ...],
    *,
    ref_label: str = "u",
    other_label: str = "v",
    grid: Any = None,
) -> None:
    """Validate that paired DataArrays share identical regular horizontal coordinates/orientation."""
    if len(horizontal_dims) != 2:
        return
    if not (hasattr(ref, "coords") and hasattr(other, "coords")):
        return
    for dim in horizontal_dims:
        if dim not in ref.dims or dim not in other.dims:
            continue
        ref_vals = _extract_numeric_1d_coord(ref, dim)
        other_vals = _extract_numeric_1d_coord(other, dim)
        if ref_vals is not None and other_vals is not None:
            if ref_vals.shape != other_vals.shape or not np.allclose(
                ref_vals, other_vals, rtol=1.0e-6, atol=1.0e-6
            ):
                raise ValueError(
                    f"{ref_label} and {other_label} have mismatched {dim!r} coordinates/orientation"
                )
    if grid is not None and all(d in other.dims for d in horizontal_dims):
        ref_orient = _resolve_regular_grid_orient(ref, horizontal_dims, grid)
        other_orient = _resolve_regular_grid_orient(other, horizontal_dims, grid)
        if ref_orient != other_orient:
            raise ValueError(
                f"{ref_label} and {other_label} have mismatched regular horizontal coordinate orientation"
            )
