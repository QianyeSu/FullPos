"""Shared internal Gaussian-grid and array-layout helpers.

Intentionally keeps ``xarray`` and ``fullpos._fullpos_rs`` unloaded at import
time to preserve PEP 562 lazy startup and zero-xarray NumPy fast paths.
"""

from __future__ import annotations

from collections.abc import Hashable, Iterator, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from .grids import (
    CubedSphereGrid,
    GaussianGrid,
    RegularLatLonGrid,
    _native_pl_i32,
    _packed_latitudes_ro,
    _packed_longitudes_ro,
    _regular_latlon_axes_ro,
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


@dataclass(frozen=True, slots=True)
class RegularGridOrient:
    """Orientation transform mapping a regular 2D DataArray to canonical N->S [0, 360) order."""

    flip_lat: bool = False
    flip_lon: bool = False
    drop_seam: bool = False
    lon_shift: int = 0

    @property
    def is_canonical(self) -> bool:
        return not (self.flip_lat or self.flip_lon or self.drop_seam or self.lon_shift)


_CANONICAL_ORIENT = RegularGridOrient()


def resolve_regular_grid_orient(
    obj: xr.DataArray,
    horizontal_dims: tuple[str, ...],
    grid: Any,
) -> RegularGridOrient:
    """Detect latitude flips, longitude reversals, cyclic seams, and cyclic shifts on regular 2D DataArrays."""
    if len(horizontal_dims) != 2:
        return _CANONICAL_ORIENT
    if isinstance(grid, GaussianGrid):
        if grid.is_reduced:
            return _CANONICAL_ORIENT
    elif not isinstance(grid, RegularLatLonGrid):
        return _CANONICAL_ORIENT

    lat_dim, lon_dim = horizontal_dims
    if lat_dim not in obj.coords or lon_dim not in obj.coords:
        return _CANONICAL_ORIENT
    lat_coord = obj.coords[lat_dim]
    lon_coord = obj.coords[lon_dim]
    if lat_coord.ndim != 1 or lon_coord.ndim != 1:
        return _CANONICAL_ORIENT
    if not (
        np.issubdtype(lat_coord.dtype, np.number)
        and np.issubdtype(lon_coord.dtype, np.number)
    ):
        return _CANONICAL_ORIENT

    src_lats = np.asarray(lat_coord.values, dtype=np.float64)
    src_lons = np.asarray(lon_coord.values, dtype=np.float64)

    if isinstance(grid, RegularLatLonGrid):
        grid_lats, grid_lons = _regular_latlon_axes_ro(grid)
        if (
            src_lats.shape == grid_lats.shape
            and src_lons.shape == grid_lons.shape
            and np.allclose(src_lats, grid_lats, rtol=1.0e-5, atol=1.0e-5)
            and np.allclose(src_lons, grid_lons, rtol=1.0e-5, atol=1.0e-5)
        ):
            return _CANONICAL_ORIENT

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
    if not (flip_lat or flip_lon or drop_seam or lon_shift):
        return _CANONICAL_ORIENT
    return RegularGridOrient(
        flip_lat=flip_lat,
        flip_lon=flip_lon,
        drop_seam=drop_seam,
        lon_shift=lon_shift,
    )


def apply_regular_orient_forward(
    arr: np.ndarray,
    orient: RegularGridOrient,
) -> np.ndarray:
    """Transform trailing ``(..., nlat, nlon)`` array into canonical N->S [0, 360) order."""
    if orient.is_canonical:
        return arr
    out = arr
    if orient.flip_lat:
        out = out[..., ::-1, :]
    if orient.flip_lon:
        out = out[..., :, ::-1]
    if orient.drop_seam:
        out = out[..., :, :-1]
    if orient.lon_shift:
        out = np.roll(out, orient.lon_shift, axis=-1)
    return out


def apply_regular_orient_inverse(
    arr: np.ndarray,
    orient: RegularGridOrient,
) -> np.ndarray:
    """Restore trailing ``(..., nlat, nlon)`` array from canonical order back to input orientation."""
    if orient.is_canonical:
        return arr
    out = arr
    if orient.lon_shift:
        out = np.roll(out, -orient.lon_shift, axis=-1)
    if orient.drop_seam:
        out = np.concatenate([out, out[..., :, :1]], axis=-1)
    if orient.flip_lon:
        out = out[..., :, ::-1]
    if orient.flip_lat:
        out = out[..., ::-1, :]
    return out


def validate_same_regular_coords(
    a: xr.DataArray,
    b: xr.DataArray,
    dims: Sequence[str] | None = None,
    *,
    label: str = "u and v",
) -> None:
    """Require paired DataArrays to share identical 1D coordinate values on checked dims."""
    check_dims = a.dims if dims is None else dims
    a_coords = a.coords
    b_coords = b.coords
    for dim in check_dims:
        if dim in a_coords and dim in b_coords:
            ca = a_coords[dim]
            cb = b_coords[dim]
            if ca.ndim == 1 and cb.ndim == 1:
                av = ca.values
                bv = cb.values
                if av is bv:
                    continue
                if not np.array_equal(av, bv):
                    raise ValueError(f"{label} coordinate {dim!r} must match")
