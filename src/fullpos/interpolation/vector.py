"""3D spherical Cartesian vector wind regridding (ECMWF MIR ``vector``).

Transforms horizontal vector components ``(u, v)`` into 3D unit-sphere Cartesian
coordinates ``(vx, vy, vz)`` so spatial interpolation weights operate smoothly across
the North and South Poles without azimuth coordinate singularities, then projects
back onto target local tangent bases ``(u_out, v_out)``.

Supports:
- Fused target-row-tiled CSR execution (``apply_weights_csr_vector``) over both
  in-memory and ``mmap``ped ``.fpw`` CSR weights with zero intermediate full-grid
  Cartesian array allocations.
- All 6 FullPos grid families (``GaussianGrid``, ``RegularLatLonGrid``,
  ``HealpixGrid``, ``ProjectedGrid``, ``CurvilinearGrid``, ``UnstructuredGrid``).
- All horizontal weight engines (``bilinear``, ``quadratic12``, ``conservative``,
  ``conservative2``/``conservative_2nd``, ``voronoi``, ``knn``, ``fe``, ``nearest``,
  ``average``, ``restructure``, plus ``cubic_qm``/``weno``/``spectral``).
- Coupled ``(u, v)`` validity masking across all ECMWF MIR ``NonLinear`` policies.
- Optional ``rotate_from_grid`` and ``rotate_to_grid`` wind rotation for
  ``ProjectedGrid`` (all 4 projections) and ``CurvilinearGrid`` (2D spherical
  tangent differences).
- NumPy arrays, lazy ``dask.array`` inputs, ``xarray.DataArray`` pairs, and
  ``xarray.Dataset`` objects (with CF metadata & ``grid_mapping`` hygiene).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, overload

import numpy as np

from .._types import GridLike

from .._grid_utils import (
    _horizontal_shape,
    _move_horizontal_from_end,
    _move_horizontal_to_end,
    _resolve_input_horiz_shape,
)
from .._xarray_compat import import_xarray, is_dataarray, is_dataset
from ..grids import (
    CurvilinearGrid,
    ProjectedGrid,
    UnstructuredGrid,
    parse_grid,
)
from ..metadata import resolve_source_grid, resolve_target_grid

if TYPE_CHECKING:
    import xarray as xr


_CANONICAL_VECTOR_PAIRS: tuple[tuple[str, str], ...] = (
    ("u", "v"),
    ("u10", "v10"),
    ("10u", "10v"),
    ("u100", "v100"),
    ("100u", "100v"),
    ("uo", "vo"),
    ("u_wind", "v_wind"),
    ("eastward_wind", "northward_wind"),
)


def _load_vector_fn(name: str):
    from .. import _fullpos_rs

    return getattr(_fullpos_rs, name)


def _grid_rotation_cos_sin_1d(grid) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return 1D ``(cos_alpha, sin_alpha)`` for ``ProjectedGrid`` or ``CurvilinearGrid``."""
    if isinstance(grid, ProjectedGrid):
        _, _, ca, sa, _ = grid.latlon_and_rotation()
        return (
            np.ascontiguousarray(ca.ravel(), dtype=np.float64),
            np.ascontiguousarray(sa.ravel(), dtype=np.float64),
        )
    if isinstance(grid, CurvilinearGrid):
        lats_rad, lons_rad = grid.latlon_rad()
        fn = _load_vector_fn("curvilinear_rotation_angles")
        ca, sa = fn(
            np.ascontiguousarray(lats_rad, dtype=np.float64),
            np.ascontiguousarray(lons_rad, dtype=np.float64),
            periodic_x=bool(grid.periodic_x),
        )
        return (
            np.ascontiguousarray(np.asarray(ca).ravel(), dtype=np.float64),
            np.ascontiguousarray(np.asarray(sa).ravel(), dtype=np.float64),
        )
    return None, None


def _resolve_grid_latlon_rad_1d(
    *,
    grid=None,
    lats=None,
    lons=None,
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...], Any]:
    if grid is not None:
        if lats is not None or lons is not None:
            raise ValueError("pass either grid or lats/lons, not both")
        from .regridder import _target_latlon_rad_1d

        parsed = parse_grid(grid)
        lats_rad, lons_rad = _target_latlon_rad_1d(parsed)
        return lats_rad, lons_rad, _horizontal_shape(parsed), parsed

    if lats is None or lons is None:
        raise ValueError("grid or both lats and lons must be provided")
    lats_arr = np.asarray(lats, dtype=np.float64)
    lons_arr = np.asarray(lons, dtype=np.float64)
    if lats_arr.shape != lons_arr.shape:
        raise ValueError(f"lats shape {lats_arr.shape} must match lons shape {lons_arr.shape}")
    if lats_arr.ndim == 0 or lats_arr.size == 0:
        raise ValueError("lats and lons must be non-empty arrays")
    return (
        np.ascontiguousarray(np.deg2rad(lats_arr).ravel(), dtype=np.float64),
        np.ascontiguousarray(np.deg2rad(lons_arr).ravel(), dtype=np.float64),
        tuple(int(d) for d in lats_arr.shape),
        None,
    )


def _resolve_dataset_vector_pair(
    ds: xr.Dataset,
    u_name: str | None,
    v_name: str | None,
) -> tuple[str, str]:
    if (u_name is None) != (v_name is None):
        raise ValueError("both u_name and v_name must be provided together")
    if u_name is not None and v_name is not None:
        u_key = str(u_name)
        v_key = str(v_name)
        missing = [k for k in (u_key, v_key) if k not in ds.data_vars]
        if missing:
            raise KeyError(f"vector variable(s) not found in Dataset: {missing}")
        return u_key, v_key

    matches = [
        (un, vn)
        for un, vn in _CANONICAL_VECTOR_PAIRS
        if un in ds.data_vars and vn in ds.data_vars
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(
            f"multiple vector variable pairs found in Dataset {matches}; "
            "specify u_name= and v_name="
        )
    raise ValueError(
        "could not infer vector variable pair from Dataset; specify u_name= and v_name="
    )


def _rotate_flat_pair(
    u_flat: np.ndarray,
    v_flat: np.ndarray,
    ca: np.ndarray,
    sa: np.ndarray,
    *,
    inverse: bool,
) -> tuple[np.ndarray, np.ndarray]:
    from .kernels import rotate_vector_field_kernel

    if u_flat.ndim == 1:
        return rotate_vector_field_kernel(u_flat, v_flat, ca, sa, inverse=inverse)
    nfields, npts = u_flat.shape
    u_rot, v_rot = rotate_vector_field_kernel(
        u_flat.reshape(-1),
        v_flat.reshape(-1),
        ca,
        sa,
        inverse=inverse,
    )
    return np.asarray(u_rot).reshape((nfields, npts)), np.asarray(v_rot).reshape((nfields, npts))


@overload
def uv_to_cartesian_3d(
    u: xr.DataArray,
    v: xr.DataArray,
    *,
    grid: GridLike | None = None,
    lats: Any = None,
    lons: Any = None,
    axis: int | tuple[int, ...] = -1,
    rotate_from_grid: bool = False,
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]: ...


@overload
def uv_to_cartesian_3d(
    u: np.ndarray,
    v: np.ndarray,
    *,
    grid: GridLike | None = None,
    lats: Any = None,
    lons: Any = None,
    axis: int | tuple[int, ...] = -1,
    rotate_from_grid: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]: ...


def uv_to_cartesian_3d(
    u: Any,
    v: Any,
    *,
    grid: GridLike | None = None,
    lats: Any = None,
    lons: Any = None,
    axis: int | tuple[int, ...] = -1,
    rotate_from_grid: bool = False,
) -> tuple[Any, Any, Any]:
    """Convert local horizontal vectors ``(u, v)`` into 3D unit-sphere Cartesian ``(vx, vy, vz)``.

    Uses exact orthonormal spherical tangent vectors ``e_lon = (-sin(lon), cos(lon), 0)``
    and ``e_lat = (-sin(lat)cos(lon), -sin(lat)sin(lon), cos(lat))`` without polar
    ``1 / cos(lat)`` singularities, enforcing coupled ``(u, v)`` validity (any
    non-finite ``u`` or ``v`` produces ``NaN`` across all three Cartesian components).

    Accepts NumPy arrays or matching ``xarray.DataArray`` objects.
    """
    if is_dataarray(u) or is_dataarray(v):
        if not (is_dataarray(u) and is_dataarray(v)):
            raise TypeError("u and v must both be xarray.DataArray or both be NumPy arrays")
        if grid is None and lats is None and lons is None:
            grid = resolve_source_grid(u, None)
        from .regridder import _extract_da_horiz_dims

        parsed = parse_grid(grid) if grid is not None else None
        if parsed is not None:
            hdims, leading_dims = _extract_da_horiz_dims(u, parsed)
            target_order = (*leading_dims, *hdims)
            u_t = u if u.dims == target_order else u.transpose(*target_order)
            v_t = v if v.dims == target_order else v.transpose(*target_order)
            if u_t.shape != v_t.shape:
                raise ValueError(f"u shape {u_t.shape} does not match v shape {v_t.shape}")
            vx, vy, vz = uv_to_cartesian_3d(
                u_t.values,
                v_t.values,
                grid=parsed,
                axis=-1,
                rotate_from_grid=rotate_from_grid,
            )
        else:
            if set(u.dims) != set(v.dims):
                raise ValueError(f"u dims {u.dims} do not match v dims {v.dims}")
            u_t = u
            v_t = v if v.dims == u.dims else v.transpose(*u.dims)
            if u_t.shape != v_t.shape:
                raise ValueError(f"u shape {u_t.shape} does not match v shape {v_t.shape}")
            vx, vy, vz = uv_to_cartesian_3d(
                u_t.values,
                v_t.values,
                lats=lats,
                lons=lons,
                axis=axis,
                rotate_from_grid=rotate_from_grid,
            )
        xr = import_xarray()
        return (
            xr.DataArray(vx, dims=u_t.dims, coords=u_t.coords, name="vx"),
            xr.DataArray(vy, dims=u_t.dims, coords=u_t.coords, name="vy"),
            xr.DataArray(vz, dims=u_t.dims, coords=u_t.coords, name="vz"),
        )

    u_arr = np.asarray(u)
    v_arr = np.asarray(v)
    if u_arr.shape != v_arr.shape:
        raise ValueError(f"u shape {u_arr.shape} does not match v shape {v_arr.shape}")

    lats_rad, lons_rad, expected_shape, parsed = _resolve_grid_latlon_rad_1d(
        grid=grid, lats=lats, lons=lons
    )
    expected_shape = _resolve_input_horiz_shape(u_arr.shape, expected_shape, parsed, axis)
    horiz_ndim = len(expected_shape)
    u_m, leading_shape, moved_back = _move_horizontal_to_end(u_arr, expected_shape, axis)
    v_m, _, _ = _move_horizontal_to_end(v_arr, expected_shape, axis)

    work_dtype = np.float32 if (u_arr.dtype == np.float32 and v_arr.dtype == np.float32) else np.float64
    if not u_m.flags.c_contiguous or u_m.dtype != work_dtype:
        u_m = np.ascontiguousarray(u_m, dtype=work_dtype)
    if not v_m.flags.c_contiguous or v_m.dtype != work_dtype:
        v_m = np.ascontiguousarray(v_m, dtype=work_dtype)

    npts = int(lats_rad.size)
    if leading_shape and 0 in leading_shape:
        out_empty = np.empty(leading_shape + expected_shape, dtype=work_dtype)
        if moved_back is not None:
            out_empty = _move_horizontal_from_end(out_empty, expected_shape, moved_back, horiz_ndim)
        return out_empty, out_empty.copy(), out_empty.copy()
    u_flat = u_m.reshape((npts,)) if not leading_shape else u_m.reshape((-1, npts))
    v_flat = v_m.reshape((npts,)) if not leading_shape else v_m.reshape((-1, npts))

    if rotate_from_grid and parsed is not None:
        ca, sa = _grid_rotation_cos_sin_1d(parsed)
        if ca is not None and sa is not None:
            u_flat, v_flat = _rotate_flat_pair(u_flat, v_flat, ca, sa, inverse=True)

    fn = _load_vector_fn("uv_to_cartesian_3d")
    vx_flat, vy_flat, vz_flat = fn(u_flat, v_flat, lats_rad, lons_rad)

    out_shape = leading_shape + expected_shape
    vx = np.asarray(vx_flat).reshape(out_shape)
    vy = np.asarray(vy_flat).reshape(out_shape)
    vz = np.asarray(vz_flat).reshape(out_shape)
    if moved_back is not None:
        vx = _move_horizontal_from_end(vx, expected_shape, moved_back, horiz_ndim)
        vy = _move_horizontal_from_end(vy, expected_shape, moved_back, horiz_ndim)
        vz = _move_horizontal_from_end(vz, expected_shape, moved_back, horiz_ndim)
    return vx, vy, vz


@overload
def cartesian_3d_to_uv(
    vx: xr.DataArray,
    vy: xr.DataArray,
    vz: xr.DataArray,
    *,
    grid: GridLike | None = None,
    lats: Any = None,
    lons: Any = None,
    axis: int | tuple[int, ...] = -1,
    rotate_to_grid: bool = False,
) -> tuple[xr.DataArray, xr.DataArray]: ...


@overload
def cartesian_3d_to_uv(
    vx: np.ndarray,
    vy: np.ndarray,
    vz: np.ndarray,
    *,
    grid: GridLike | None = None,
    lats: Any = None,
    lons: Any = None,
    axis: int | tuple[int, ...] = -1,
    rotate_to_grid: bool = False,
) -> tuple[np.ndarray, np.ndarray]: ...


def cartesian_3d_to_uv(
    vx: Any,
    vy: Any,
    vz: Any,
    *,
    grid: GridLike | None = None,
    lats: Any = None,
    lons: Any = None,
    axis: int | tuple[int, ...] = -1,
    rotate_to_grid: bool = False,
) -> tuple[Any, Any]:
    """Project 3D unit-sphere Cartesian ``(vx, vy, vz)`` back to local horizontal ``(u, v)``.

    Accepts NumPy arrays or matching ``xarray.DataArray`` triples.
    """
    if is_dataarray(vx) or is_dataarray(vy) or is_dataarray(vz):
        if not (is_dataarray(vx) and is_dataarray(vy) and is_dataarray(vz)):
            raise TypeError("vx, vy, vz must all be xarray.DataArray or all be NumPy arrays")
        if grid is None and lats is None and lons is None:
            grid = resolve_source_grid(vx, None)
        from .regridder import _extract_da_horiz_dims

        parsed = parse_grid(grid) if grid is not None else None
        if parsed is not None:
            hdims, leading_dims = _extract_da_horiz_dims(vx, parsed)
            target_order = (*leading_dims, *hdims)
            vx_t = vx if vx.dims == target_order else vx.transpose(*target_order)
            vy_t = vy if vy.dims == target_order else vy.transpose(*target_order)
            vz_t = vz if vz.dims == target_order else vz.transpose(*target_order)
            if vx_t.shape != vy_t.shape or vx_t.shape != vz_t.shape:
                raise ValueError(
                    f"vx/vy/vz shapes must match: {vx_t.shape}, {vy_t.shape}, {vz_t.shape}"
                )
            u, v = cartesian_3d_to_uv(
                vx_t.values,
                vy_t.values,
                vz_t.values,
                grid=parsed,
                axis=-1,
                rotate_to_grid=rotate_to_grid,
            )
        else:
            if set(vx.dims) != set(vy.dims) or set(vx.dims) != set(vz.dims):
                raise ValueError("vx, vy, vz DataArrays must have matching dimensions")
            vx_t = vx
            vy_t = vy if vy.dims == vx.dims else vy.transpose(*vx.dims)
            vz_t = vz if vz.dims == vx.dims else vz.transpose(*vx.dims)
            if vx_t.shape != vy_t.shape or vx_t.shape != vz_t.shape:
                raise ValueError(
                    f"vx/vy/vz shapes must match: {vx_t.shape}, {vy_t.shape}, {vz_t.shape}"
                )
            u, v = cartesian_3d_to_uv(
                vx_t.values,
                vy_t.values,
                vz_t.values,
                lats=lats,
                lons=lons,
                axis=axis,
                rotate_to_grid=rotate_to_grid,
            )
        xr = import_xarray()
        return (
            xr.DataArray(u, dims=vx_t.dims, coords=vx_t.coords, name="u"),
            xr.DataArray(v, dims=vx_t.dims, coords=vx_t.coords, name="v"),
        )

    vx_arr = np.asarray(vx)
    vy_arr = np.asarray(vy)
    vz_arr = np.asarray(vz)
    if vx_arr.shape != vy_arr.shape or vx_arr.shape != vz_arr.shape:
        raise ValueError(
            f"vx/vy/vz shapes must match: {vx_arr.shape}, {vy_arr.shape}, {vz_arr.shape}"
        )

    lats_rad, lons_rad, expected_shape, parsed = _resolve_grid_latlon_rad_1d(
        grid=grid, lats=lats, lons=lons
    )
    expected_shape = _resolve_input_horiz_shape(vx_arr.shape, expected_shape, parsed, axis)
    horiz_ndim = len(expected_shape)
    vx_m, leading_shape, moved_back = _move_horizontal_to_end(vx_arr, expected_shape, axis)
    vy_m, _, _ = _move_horizontal_to_end(vy_arr, expected_shape, axis)
    vz_m, _, _ = _move_horizontal_to_end(vz_arr, expected_shape, axis)

    work_dtype = (
        np.float32
        if (vx_arr.dtype == np.float32 and vy_arr.dtype == np.float32 and vz_arr.dtype == np.float32)
        else np.float64
    )
    if not vx_m.flags.c_contiguous or vx_m.dtype != work_dtype:
        vx_m = np.ascontiguousarray(vx_m, dtype=work_dtype)
    if not vy_m.flags.c_contiguous or vy_m.dtype != work_dtype:
        vy_m = np.ascontiguousarray(vy_m, dtype=work_dtype)
    if not vz_m.flags.c_contiguous or vz_m.dtype != work_dtype:
        vz_m = np.ascontiguousarray(vz_m, dtype=work_dtype)

    npts = int(lats_rad.size)
    if leading_shape and 0 in leading_shape:
        out_empty = np.empty(leading_shape + expected_shape, dtype=work_dtype)
        if moved_back is not None:
            out_empty = _move_horizontal_from_end(out_empty, expected_shape, moved_back, horiz_ndim)
        return out_empty, out_empty.copy()
    vx_flat = vx_m.reshape((npts,)) if not leading_shape else vx_m.reshape((-1, npts))
    vy_flat = vy_m.reshape((npts,)) if not leading_shape else vy_m.reshape((-1, npts))
    vz_flat = vz_m.reshape((npts,)) if not leading_shape else vz_m.reshape((-1, npts))

    fn = _load_vector_fn("cartesian_3d_to_uv")
    u_flat, v_flat = fn(vx_flat, vy_flat, vz_flat, lats_rad, lons_rad)
    u_arr = np.asarray(u_flat)
    v_arr = np.asarray(v_flat)

    if rotate_to_grid and parsed is not None:
        ca, sa = _grid_rotation_cos_sin_1d(parsed)
        if ca is not None and sa is not None:
            u_arr, v_arr = _rotate_flat_pair(u_arr, v_arr, ca, sa, inverse=False)

    out_shape = leading_shape + expected_shape
    u_out = u_arr.reshape(out_shape)
    v_out = v_arr.reshape(out_shape)
    if moved_back is not None:
        u_out = _move_horizontal_from_end(u_out, expected_shape, moved_back, horiz_ndim)
        v_out = _move_horizontal_from_end(v_out, expected_shape, moved_back, horiz_ndim)
    return u_out, v_out


@overload
def regrid_vector(
    u: xr.Dataset,
    v: None = None,
    *,
    source_grid: GridLike | None = None,
    target_grid: GridLike | None = None,
    source_lats: Any = None,
    source_lons: Any = None,
    target_lats: Any = None,
    target_lons: Any = None,
    method: str = "bilinear",
    u_name: str | None = None,
    v_name: str | None = None,
    polar_mode: str = "legacy",
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    rotate_from_grid: bool = False,
    rotate_to_grid: bool = False,
    src_mask: Any = None,
    source_mask: Any = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | None = 64,
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
    **method_kwargs: Any,
) -> xr.Dataset: ...


@overload
def regrid_vector(
    u: xr.DataArray,
    v: xr.DataArray,
    *,
    source_grid: GridLike | None = None,
    target_grid: GridLike | None = None,
    source_lats: Any = None,
    source_lons: Any = None,
    target_lats: Any = None,
    target_lons: Any = None,
    method: str = "bilinear",
    u_name: str | None = None,
    v_name: str | None = None,
    polar_mode: str = "legacy",
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    rotate_from_grid: bool = False,
    rotate_to_grid: bool = False,
    src_mask: Any = None,
    source_mask: Any = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | None = 64,
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
    **method_kwargs: Any,
) -> tuple[xr.DataArray, xr.DataArray]: ...


@overload
def regrid_vector(
    u: np.ndarray,
    v: np.ndarray,
    *,
    source_grid: GridLike | None = None,
    target_grid: GridLike | None = None,
    source_lats: Any = None,
    source_lons: Any = None,
    target_lats: Any = None,
    target_lons: Any = None,
    method: str = "bilinear",
    u_name: str | None = None,
    v_name: str | None = None,
    polar_mode: str = "legacy",
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    rotate_from_grid: bool = False,
    rotate_to_grid: bool = False,
    src_mask: Any = None,
    source_mask: Any = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | None = 64,
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
    **method_kwargs: Any,
) -> tuple[np.ndarray, np.ndarray]: ...


def regrid_vector(
    u: Any,
    v: Any = None,
    *,
    source_grid: GridLike | None = None,
    target_grid: GridLike | None = None,
    source_lats: Any = None,
    source_lons: Any = None,
    target_lats: Any = None,
    target_lons: Any = None,
    method: str = "bilinear",
    u_name: str | None = None,
    v_name: str | None = None,
    polar_mode: str = "legacy",
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    rotate_from_grid: bool = False,
    rotate_to_grid: bool = False,
    src_mask: Any = None,
    source_mask: Any = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | None = 64,
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
    **method_kwargs: Any,
) -> Any:
    """Regrid horizontal vector wind fields ``(u, v)`` via 3D spherical Cartesian space.

    Avoids polar azimuth singularities near ``±90°`` by executing spatial interpolation
    weights on smooth 3D unit-sphere Cartesian components ``(vx, vy, vz)`` before
    projecting back onto target local tangent bases.

    Parameters
    ----------
    u, v:
        Either a pair of NumPy / Dask / ``xarray.DataArray`` components ``(u, v)``,
        or an ``xarray.Dataset`` passed as ``u`` with ``v=None``.
    source_grid, target_grid:
        Any supported FullPos grid specifier or object (``GaussianGrid``,
        ``RegularLatLonGrid``, ``HealpixGrid``, ``ProjectedGrid``, ``CurvilinearGrid``,
        ``UnstructuredGrid``). ``source_grid`` is inferred automatically for xarray
        inputs when omitted.
    method:
        Horizontal weight engine (default ``"bilinear"``): ``"bilinear"``,
        ``"quadratic12"``, ``"conservative"``, ``"conservative2"``/``"conservative_2nd"``,
        ``"voronoi"``, ``"knn"``, ``"nearest_lsm"``, ``"fe"``, ``"nearest"``,
        ``"average"``, ``"restructure"``, ``"cubic_qm"``, ``"weno"``, or ``"spectral"``.
    rotate_from_grid, rotate_to_grid:
        When ``True``, rotate grid-relative ``(u, v)`` from ``source_grid`` or into
        ``target_grid`` local axes for ``ProjectedGrid`` and ``CurvilinearGrid``.
    nonlinear, missing_policy:
        ECMWF MIR ``NonLinear`` missing-value policy with coupled ``(u, v)`` validity
        (a source point is missing if either ``u`` or ``v`` is non-finite or masked).
    """
    from .regridder import Regridder

    if src_mask is not None and source_mask is not None:
        raise ValueError("pass either src_mask or source_mask, not both")
    eff_mask = src_mask if src_mask is not None else source_mask

    if target_grid is None:
        if target_lats is not None and target_lons is not None:
            target_grid = UnstructuredGrid(target_lats, target_lons)
        else:
            raise ValueError("target_grid is required")
    elif target_lats is not None or target_lons is not None:
        raise ValueError("pass either target_grid or target_lats/target_lons, not both")

    if source_grid is None and source_lats is not None and source_lons is not None:
        source_grid = UnstructuredGrid(source_lats, source_lons)
    elif source_grid is not None and (source_lats is not None or source_lons is not None):
        raise ValueError("pass either source_grid or source_lats/source_lons, not both")

    if is_dataset(u):
        if v is not None:
            raise ValueError("pass v=None when u is an xarray.Dataset")
        un, vn = _resolve_dataset_vector_pair(u, u_name, v_name)
        resolved_src = resolve_source_grid(u[un], source_grid)
        resolved_tgt = resolve_target_grid(u[un], target_grid)
    elif is_dataarray(u):
        if not is_dataarray(v):
            raise TypeError("u and v must both be xarray.DataArray when u is a DataArray")
        resolved_src = resolve_source_grid(u, source_grid)
        resolved_tgt = resolve_target_grid(u, target_grid)
    else:
        if v is None:
            raise ValueError("v is required when u is an array")
        if source_grid is None:
            raise ValueError("source_grid is required for array inputs")
        resolved_src = parse_grid(source_grid)
        resolved_tgt = parse_grid(target_grid)

    norm_method = str(method).strip().lower().replace("-", "_")
    eff_method = "bilinear" if norm_method == "linear" else method
    eff_missing_policy = "error" if missing_policy is None else missing_policy

    rg = Regridder(
        resolved_src,
        resolved_tgt,
        method=eff_method,
        polar_mode=polar_mode,
        missing_policy=eff_missing_policy,
        nonlinear=nonlinear,
        chunk_size=chunk_size,
        **method_kwargs,
    )
    return rg.apply_vector(
        u,
        v,
        u_name=u_name,
        v_name=v_name,
        rotate_from_grid=rotate_from_grid,
        rotate_to_grid=rotate_to_grid,
        src_mask=eff_mask,
        axis=axis,
        keep_attrs=keep_attrs,
        skip_non_horizontal=skip_non_horizontal,
        chunk_size=chunk_size,
    )


def vector_interpolate(
    u,
    v=None,
    *,
    source_grid=None,
    target_grid=None,
    source_lats=None,
    source_lons=None,
    target_lats=None,
    target_lons=None,
    method: str = "bilinear",
    u_name: str | None = None,
    v_name: str | None = None,
    polar_mode: str = "legacy",
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    rotate_from_grid: bool = False,
    rotate_to_grid: bool = False,
    src_mask=None,
    source_mask=None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | None = 64,
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
    **method_kwargs,
):
    """Alias for :func:`regrid_vector` performing 3D spherical Cartesian vector regridding."""
    return regrid_vector(
        u,
        v,
        source_grid=source_grid,
        target_grid=target_grid,
        source_lats=source_lats,
        source_lons=source_lons,
        target_lats=target_lats,
        target_lons=target_lons,
        method=method,
        u_name=u_name,
        v_name=v_name,
        polar_mode=polar_mode,
        missing_policy=missing_policy,
        nonlinear=nonlinear,
        rotate_from_grid=rotate_from_grid,
        rotate_to_grid=rotate_to_grid,
        src_mask=src_mask,
        source_mask=source_mask,
        axis=axis,
        chunk_size=chunk_size,
        keep_attrs=keep_attrs,
        skip_non_horizontal=skip_non_horizontal,
        **method_kwargs,
    )


__all__ = [
    "cartesian_3d_to_uv",
    "regrid_vector",
    "uv_to_cartesian_3d",
    "vector_interpolate",
]
