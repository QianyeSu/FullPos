"""ECMWF MIR ``FrameFilter`` lateral boundary condition (LBC) perimeter ring extraction,
interior masking, and expansion (``frame=N``).

Supports 2D structured grids (regular lat/lon ``LL*``, regular Gaussian ``F*``,
all 4 regional map projections in :class:`~fullpos.grids.ProjectedGrid`, and 2D
:class:`~fullpos.grids.CurvilinearGrid`) as well as packed reduced Gaussian grids
(octahedral ``O*`` and classic reduced ``N*`` with ``pl``), across NumPy arrays
(native ``float32`` / ``float64``) and ``xarray.DataArray`` / ``xarray.Dataset``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

if TYPE_CHECKING:
    import xarray as xr

from .._grid_utils import (
    _chunk_slices,
    _leading_coords,
    _move_horizontal_to_end_inv_perm,
    _native_pl,
    _packed_latitudes,
    _packed_longitudes,
    _referenced_grid_mapping_names,
    is_grid_mapping_coord,
)
from .._resource_budget import OperatorCostProfile, resolve_slab_chunk_size, scoped_threads
from .._xarray_compat import import_xarray, is_dask_array, is_dataarray, is_dataset
from ..grids import (
    CurvilinearGrid,
    GaussianGrid,
    HealpixGrid,
    ProjectedGrid,
    RegularLatLonGrid,
    UnstructuredGrid,
    _gaussian_latitudes_ecmwf_ro,
    _regular_latlon_axes_ro,
    _regular_longitudes_ro,
    gaussian_latitudes,
    infer_grid_from_attrs,
    parse_grid,
    regular_longitudes,
)
from ..metadata import (
    append_history,
    clear_grid_grib_attrs,
    has_grid_metadata,
    update_target_grid_attrs,
)
from ..native import add_native_runtime_dir

if TYPE_CHECKING:
    import xarray as xr

_NATIVE_FN_CACHE: dict[str, Any] = {}

_PREFERRED_2D_DIM_PAIRS: tuple[tuple[str, str], ...] = (
    ("latitude", "longitude"),
    ("lat", "lon"),
    ("y", "x"),
    ("rlat", "rlon"),
    ("j", "i"),
)

_PREFERRED_1D_DIMS: tuple[str, ...] = (
    "values",
    "point",
    "points",
    "cell",
    "cells",
    "ncells",
    "rgrid",
)

_FRAME_ATTR_KEYS: frozenset[str] = frozenset(
    {
        "fullpos_frame_width",
        "fullpos_frame_mode",
        "fullpos_frame_grid_kind",
        "fullpos_frame_ny",
        "fullpos_frame_nx",
        "fullpos_frame_y_dim",
        "fullpos_frame_x_dim",
        "fullpos_frame_pl",
        "fullpos_frame_dim",
    }
)


def _load_native_fn(name: str):
    cached = _NATIVE_FN_CACHE.get(name)
    if cached is not None:
        return cached
    add_native_runtime_dir()
    from .. import _fullpos_rs

    fn = getattr(_fullpos_rs, name)
    _NATIVE_FN_CACHE[name] = fn
    return fn


def _parse_frame(frame: Any) -> int:
    if isinstance(frame, bool) or not isinstance(frame, (int, np.integer)):
        raise ValueError(f"frame must be an integer >= 1, got {frame!r}")
    iv = int(frame)
    if iv <= 0:
        raise ValueError(f"frame must be >= 1, got {iv}")
    return iv


def _parse_mode(mode: str) -> str:
    if not isinstance(mode, str):
        raise ValueError(f"mode must be a string, got {type(mode).__name__}")
    norm = mode.strip().lower()
    if norm == "mask":
        return "mask"
    if norm in {"compact", "extract"}:
        return "compact"
    raise ValueError(f"mode must be 'mask' or 'compact', got {mode!r}")


def _parse_fill_value(fill_value: Any) -> float:
    if isinstance(fill_value, bool):
        raise ValueError(f"fill_value must be a real scalar, got {fill_value!r}")
    try:
        return float(fill_value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"fill_value must be a real scalar, got {fill_value!r}") from exc


def _resolve_grid_obj(grid: Any):
    if grid is None:
        return None
    parsed = (
        grid
        if isinstance(
            grid,
            (
                GaussianGrid,
                RegularLatLonGrid,
                ProjectedGrid,
                CurvilinearGrid,
                HealpixGrid,
                UnstructuredGrid,
            ),
        )
        else parse_grid(grid)
    )
    if isinstance(parsed, (HealpixGrid, UnstructuredGrid)):
        raise ValueError(
            f"frame_filter does not support {type(parsed).__name__}; expected a 2D structured "
            "grid (LL, F*, ProjectedGrid, CurvilinearGrid) or reduced Gaussian grid (O*, N*)"
        )
    return parsed


def _infer_grid_for_obj(obj: Any, explicit_grid: Any):
    if explicit_grid is not None:
        return _resolve_grid_obj(explicit_grid)
    if is_dataarray(obj) and has_grid_metadata(obj.attrs):
        try:
            inferred = infer_grid_from_attrs(obj.attrs)
        except ValueError:
            return None
        return _resolve_grid_obj(inferred)
    if is_dataset(obj):
        for da in obj.data_vars.values():
            if has_grid_metadata(da.attrs):
                try:
                    inferred = infer_grid_from_attrs(da.attrs)
                    return _resolve_grid_obj(inferred)
                except ValueError:
                    return None
    return None


def _grid_2d_shape(grid: Any) -> tuple[int, int] | None:
    if grid is None:
        return None
    if isinstance(grid, GaussianGrid):
        if grid.is_reduced:
            return None
        return (int(grid.nlat), int(grid.work_nlon))
    if isinstance(grid, RegularLatLonGrid):
        return (int(grid.nlat), int(grid.nlon))
    if isinstance(grid, (ProjectedGrid, CurvilinearGrid)):
        return (int(grid.ny), int(grid.nx))
    raise ValueError(f"unsupported grid type: {type(grid).__name__}")


def _grid_label(grid: Any) -> str:
    if isinstance(grid, ProjectedGrid):
        return grid.display_name
    return str(getattr(grid, "canonical_name", getattr(grid, "name", type(grid).__name__)))


def _detect_da_2d_dims(
    da: xr.DataArray,
    *,
    expected_shape: tuple[int, int] | None = None,
    dims: tuple[str, str] | None = None,
) -> tuple[str, str]:
    da_dims = tuple(str(d) for d in da.dims)
    if len(da_dims) < 2:
        raise ValueError(f"expected DataArray with at least 2 dimensions, got dims={da_dims!r}")
    if dims is not None:
        if len(dims) != 2:
            raise ValueError(f"dims must be a 2-tuple (y_dim, x_dim), got {dims!r}")
        yd, xd = str(dims[0]), str(dims[1])
        if yd == xd:
            raise ValueError(f"y_dim and x_dim must be distinct, got {dims!r}")
        if yd not in da_dims or xd not in da_dims:
            raise ValueError(f"dims {dims!r} not found in DataArray dims {da_dims!r}")
        if expected_shape is not None and (int(da.sizes[yd]), int(da.sizes[xd])) != expected_shape:
            raise ValueError(
                f"DataArray spatial shape {(int(da.sizes[yd]), int(da.sizes[xd]))} "
                f"does not match grid shape {expected_shape}"
            )
        return yd, xd

    dim_set = set(da_dims)
    for yd, xd in _PREFERRED_2D_DIM_PAIRS:
        if yd in dim_set and xd in dim_set:
            if expected_shape is None or (int(da.sizes[yd]), int(da.sizes[xd])) == expected_shape:
                return yd, xd
    if expected_shape is not None:
        if tuple(int(s) for s in da.shape[-2:]) == expected_shape:
            return da_dims[-2], da_dims[-1]
        raise ValueError(
            f"DataArray dims {da_dims} with shape {da.shape} do not match grid shape {expected_shape}"
        )
    return da_dims[-2], da_dims[-1]


def _detect_da_1d_dim(da: xr.DataArray, expected_size: int, preferred: str | None = None) -> str:
    da_dims = tuple(str(d) for d in da.dims)
    if preferred and preferred in da_dims and int(da.sizes[preferred]) == expected_size:
        return preferred
    for cand in _PREFERRED_1D_DIMS:
        if cand in da_dims and int(da.sizes[cand]) == expected_size:
            return cand
    for d in da_dims:
        if int(da.sizes[d]) == expected_size:
            return d
    raise ValueError(
        f"DataArray dims {da_dims} with shape {da.shape} has no dimension of size {expected_size}"
    )


def _grid_boundary_latlon(
    grid: Any,
    flat_idx: np.ndarray,
    row_idx: np.ndarray,
    col_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(grid, GaussianGrid):
        lats_1d = _gaussian_latitudes_ecmwf_ro(grid.nlat)
        lats = lats_1d[row_idx].copy()
        if grid.is_reduced:
            assert grid.pl is not None
            pl_arr = np.asarray(grid.pl, dtype=np.float64)
            lons = col_idx.astype(np.float64) * (360.0 / pl_arr[row_idx])
        else:
            lons = _regular_longitudes_ro(grid.work_nlon)[col_idx].copy()
        return lats, lons
    if isinstance(grid, RegularLatLonGrid):
        lats_1d, lons_1d = _regular_latlon_axes_ro(grid)
        return lats_1d[row_idx].copy(), lons_1d[col_idx].copy()
    if isinstance(grid, ProjectedGrid):
        lats_2d, lons_2d, _, _, _ = grid.latlon_and_rotation()
        return lats_2d[row_idx, col_idx].copy(), lons_2d[row_idx, col_idx].copy()
    if isinstance(grid, CurvilinearGrid):
        return grid.lats_2d[row_idx, col_idx].copy(), grid.lons_2d[row_idx, col_idx].copy()
    raise ValueError(f"cannot extract boundary coordinates for {type(grid).__name__}")


def _extract_da_boundary_latlon(
    da: xr.DataArray,
    *,
    grid: Any,
    flat_idx: np.ndarray,
    row_idx: np.ndarray,
    col_idx: np.ndarray,
    spatial_dims: tuple[str, ...],
) -> tuple[np.ndarray | None, np.ndarray | None]:
    lat_name = "latitude" if "latitude" in da.coords else ("lat" if "lat" in da.coords else None)
    lon_name = "longitude" if "longitude" in da.coords else ("lon" if "lon" in da.coords else None)
    if lat_name is not None and lon_name is not None:
        lat_c = da.coords[lat_name]
        lon_c = da.coords[lon_name]
        if len(spatial_dims) == 1:
            pdim = spatial_dims[0]
            if lat_c.dims == (pdim,) and lon_c.dims == (pdim,):
                return (
                    np.asarray(lat_c.values, dtype=np.float64)[flat_idx].copy(),
                    np.asarray(lon_c.values, dtype=np.float64)[flat_idx].copy(),
                )
        else:
            y_dim, x_dim = spatial_dims
            if lat_c.dims == (y_dim,) and lon_c.dims == (x_dim,):
                return (
                    np.asarray(lat_c.values, dtype=np.float64)[row_idx].copy(),
                    np.asarray(lon_c.values, dtype=np.float64)[col_idx].copy(),
                )
            if set(lat_c.dims) == {y_dim, x_dim} and set(lon_c.dims) == {y_dim, x_dim}:
                lat_2d = np.asarray(lat_c.transpose(y_dim, x_dim).values, dtype=np.float64)
                lon_2d = np.asarray(lon_c.transpose(y_dim, x_dim).values, dtype=np.float64)
                return lat_2d[row_idx, col_idx].copy(), lon_2d[row_idx, col_idx].copy()

    if grid is not None:
        return _grid_boundary_latlon(grid, flat_idx, row_idx, col_idx)
    return None, None


def _coerce_pl_1d(pl: Any) -> np.ndarray:
    arr = np.asarray(pl, dtype=np.int64).reshape(-1)
    if arr.size == 0 or np.any(arr <= 0):
        raise ValueError("pl must be a non-empty 1D sequence of positive integers")
    return np.ascontiguousarray(arr, dtype=np.int64)


def frame_indices(
    grid_or_shape: Any,
    frame: int,
    *,
    return_latlon: bool | None = None,
) -> dict[str, np.ndarray]:
    """Return deterministic row-major boundary ring indices (and optional coordinates).

    Parameters
    ----------
    grid_or_shape : tuple[int, int], str, grid object, or xarray.DataArray
        Either a 2D shape ``(ny, nx)``, a grid specifier/object (``"LL1.0"``,
        ``"F16"``, ``"O16"``, :class:`~fullpos.grids.RegularLatLonGrid`,
        :class:`~fullpos.grids.GaussianGrid`, :class:`~fullpos.grids.ProjectedGrid`,
        :class:`~fullpos.grids.CurvilinearGrid`), or an ``xarray.DataArray``.
    frame : int
        Boundary ring width ``>= 1`` in grid rows/columns.
    return_latlon : bool, optional
        Whether to include ``"latitude"`` and ``"longitude"`` 1D arrays in the result.
        Defaults to ``True`` when a grid object/specifier is provided and ``False``
        for a bare ``(ny, nx)`` shape tuple.

    Returns
    -------
    dict[str, numpy.ndarray]
        Dictionary containing ``"flat_index"``, ``"row_index"``, ``"col_index"``
        (``int64``), and (when available) ``"latitude"`` and ``"longitude"`` (``float64``).
    """
    f = _parse_frame(frame)
    grid_obj = None
    shape_2d: tuple[int, int] | None = None
    da_obj = grid_or_shape if is_dataarray(grid_or_shape) else None

    if da_obj is not None:
        grid_obj = _infer_grid_for_obj(da_obj, None)
        if grid_obj is None:
            y_dim, x_dim = _detect_da_2d_dims(da_obj)
            shape_2d = (int(da_obj.sizes[y_dim]), int(da_obj.sizes[x_dim]))
    elif isinstance(grid_or_shape, tuple) and len(grid_or_shape) == 2 and all(
        not isinstance(v, bool) and isinstance(v, (int, np.integer)) for v in grid_or_shape
    ):
        ny, nx = int(grid_or_shape[0]), int(grid_or_shape[1])
        if ny <= 0 or nx <= 0:
            raise ValueError(f"shape dimensions must be positive, got {(ny, nx)}")
        shape_2d = (ny, nx)
    else:
        grid_obj = _resolve_grid_obj(grid_or_shape)

    if grid_obj is not None and isinstance(grid_obj, GaussianGrid) and grid_obj.is_reduced:
        pl_arr = _native_pl(grid_obj).astype(np.int64)
        flat, rows, cols = _load_native_fn("frame_indices_reduced")(pl_arr, f)
        spatial_dims: tuple[str, ...] = (
            (_detect_da_1d_dim(da_obj, grid_obj.size),) if da_obj is not None else ("values",)
        )
    else:
        if shape_2d is None:
            shape_2d = _grid_2d_shape(grid_obj)
            assert shape_2d is not None
        ny, nx = shape_2d
        flat, rows, cols = _load_native_fn("frame_indices_2d")(ny, nx, f)
        spatial_dims = (
            _detect_da_2d_dims(da_obj, expected_shape=shape_2d) if da_obj is not None else ("y", "x")
        )

    out: dict[str, np.ndarray] = {
        "flat_index": np.asarray(flat, dtype=np.int64),
        "row_index": np.asarray(rows, dtype=np.int64),
        "col_index": np.asarray(cols, dtype=np.int64),
    }

    want_latlon = (grid_obj is not None or da_obj is not None) if return_latlon is None else bool(return_latlon)
    if want_latlon:
        if da_obj is not None:
            lats, lons = _extract_da_boundary_latlon(
                da_obj,
                grid=grid_obj,
                flat_idx=out["flat_index"],
                row_idx=out["row_index"],
                col_idx=out["col_index"],
                spatial_dims=spatial_dims,
            )
            if lats is None or lons is None:
                if return_latlon is True:
                    raise ValueError(
                        "cannot extract boundary latitude/longitude coordinates without grid or 1D/2D lat/lon coords"
                    )
                return out
        elif grid_obj is not None:
            lats, lons = _grid_boundary_latlon(
                grid_obj, out["flat_index"], out["row_index"], out["col_index"]
            )
        else:
            raise ValueError(
                "cannot compute latitude/longitude coordinates from a bare shape tuple; pass a grid object"
            )
        out["latitude"] = lats
        out["longitude"] = lons

    return out


def _frame_count_2d(ny: int, nx: int, frame: int) -> int:
    two_f = 2 * frame
    if two_f >= ny or two_f >= nx:
        return ny * nx
    return ny * nx - (ny - two_f) * (nx - two_f)


def _frame_count_reduced(pl_arr: np.ndarray, frame: int) -> int:
    nlat = int(pl_arr.size)
    two_f = 2 * frame
    if two_f >= nlat:
        return int(pl_arr.sum())
    top = int(pl_arr[:frame].sum())
    bot = int(pl_arr[nlat - frame :].sum())
    mid = int(np.minimum(pl_arr[frame : nlat - frame], two_f).sum())
    return top + mid + bot


def _transpose_array_or_dask(arr: Any, perm: tuple[int, ...], *, contiguous_np: bool = False) -> Any:
    if is_dask_array(arr):
        import dask.array as dask_da

        return dask_da.transpose(arr, perm)
    out = np.transpose(arr, perm)
    return np.ascontiguousarray(out) if contiguous_np else out


def _moveaxis_array_or_dask(arr: Any, src: int, dst: int) -> Any:
    if is_dask_array(arr):
        import dask.array as dask_da

        return dask_da.moveaxis(arr, src, dst)
    return np.moveaxis(arr, src, dst)


def _run_frame_op(
    data: Any,
    *,
    n_tail: int,
    out_spatial_shape: tuple[int, ...],
    native_fn: Any,
    op_name: str,
    fixed_table_bytes: int,
    chunk_size: int | Literal["auto"] | None,
    num_threads: int | None,
) -> Any:
    """Execute a frame mask/extract/expand kernel with budget-aware slabbing and Dask safety."""
    lead_shape = tuple(int(s) for s in data.shape[: data.ndim - n_tail])
    in_spatial_shape = tuple(int(s) for s in data.shape[data.ndim - n_tail :])
    in_cols = int(np.prod(in_spatial_shape)) if in_spatial_shape else 1
    out_cols = int(np.prod(out_spatial_shape)) if out_spatial_shape else 1
    nfields = 1 if not lead_shape else int(np.prod(lead_shape))
    work_dtype = np.dtype(np.float32) if np.dtype(data.dtype) == np.float32 else np.dtype(np.float64)

    op_profile = OperatorCostProfile(
        name=op_name,
        fixed_table_bytes=max(0, int(fixed_table_bytes)),
        scratch_bytes_per_unit=0,
        output_state_bytes=0,
        optimal_min_batch=16,
        optimal_max_batch=64,
        batch_axis_kind="level",
    )
    eff_chunk_size = resolve_slab_chunk_size(
        max(1, nfields),
        max(in_cols, out_cols),
        work_dtype.itemsize,
        n_active_fields=2,
        chunk_size=chunk_size,
        operator=op_profile,
    )
    if nfields <= 1:
        eff_chunk_size = max(1, nfields)

    def _exec_np(arr_np: np.ndarray, arr_lead: tuple[int, ...]) -> np.ndarray:
        arr_nfields = 1 if not arr_lead else int(np.prod(arr_lead))
        if arr_lead and 0 in arr_lead:
            return np.empty(arr_lead + out_spatial_shape, dtype=work_dtype)
        slab_k = arr_nfields if arr_nfields <= 1 else min(arr_nfields, eff_chunk_size)
        with scoped_threads(num_threads):
            if arr_nfields <= slab_k:
                arr_c = (
                    arr_np
                    if (arr_np.dtype == work_dtype and arr_np.flags.c_contiguous)
                    else np.ascontiguousarray(arr_np, dtype=work_dtype)
                )
                return np.asarray(native_fn(arr_c), dtype=work_dtype)
            out = np.empty(arr_lead + out_spatial_shape, dtype=work_dtype)
            out_flat = out.reshape((arr_nfields, *out_spatial_shape))
            if len(arr_lead) == 1:
                for start, stop in _chunk_slices(arr_nfields, slab_k):
                    slab = arr_np[start:stop]
                    slab_c = (
                        slab
                        if (slab.dtype == work_dtype and slab.flags.c_contiguous)
                        else np.ascontiguousarray(slab, dtype=work_dtype)
                    )
                    out_flat[start:stop] = np.asarray(native_fn(slab_c), dtype=work_dtype)
            elif arr_np.flags.c_contiguous:
                in_flat = arr_np.reshape((arr_nfields, *in_spatial_shape))
                for start, stop in _chunk_slices(arr_nfields, slab_k):
                    slab = in_flat[start:stop]
                    slab_c = slab if slab.dtype == work_dtype else np.ascontiguousarray(slab, dtype=work_dtype)
                    out_flat[start:stop] = np.asarray(native_fn(slab_c), dtype=work_dtype)
            else:
                for start, stop in _chunk_slices(arr_nfields, slab_k):
                    cnt = stop - start
                    buf = np.empty((cnt, *in_spatial_shape), dtype=work_dtype)
                    for idx_i, flat_idx in enumerate(range(start, stop)):
                        buf[idx_i] = arr_np[np.unravel_index(flat_idx, arr_lead)]
                    out_flat[start:stop] = np.asarray(native_fn(buf), dtype=work_dtype)
            return out

    if is_dask_array(data):
        import dask.array as dask_da

        rechunk_spec = {i: -1 for i in range(data.ndim - n_tail, data.ndim)}
        d_in = data.rechunk(rechunk_spec)
        d_lead_ndim = d_in.ndim - n_tail
        out_chunks = (*d_in.chunks[:d_lead_ndim], *((c,) for c in out_spatial_shape))

        def _block(blk: np.ndarray) -> np.ndarray:
            b_arr = np.asarray(blk)
            return _exec_np(b_arr, b_arr.shape[:d_lead_ndim])

        map_kwargs: dict[str, Any] = {
            "chunks": out_chunks,
            "dtype": work_dtype,
            "meta": np.empty((), dtype=work_dtype),
        }
        if n_tail == 2 and len(out_spatial_shape) == 1:
            map_kwargs["drop_axis"] = d_in.ndim - 1
        elif n_tail == 1 and len(out_spatial_shape) == 2:
            map_kwargs["new_axis"] = d_in.ndim
        return dask_da.map_blocks(_block, d_in, **map_kwargs)

    return _exec_np(np.asarray(data), lead_shape)


def _mask_da_attrs(
    attrs: Mapping[str, Any],
    *,
    frame: int,
    out_data: Any,
    keep_attrs: bool,
    known_has_nan: bool | None = None,
) -> dict[str, Any]:
    out = dict(attrs) if keep_attrs else {}
    if keep_attrs:
        out["fullpos_frame_width"] = int(frame)
        out["fullpos_frame_mode"] = "mask"
        if "GRIB_bitmapPresent" in out or "GRIB_numberOfMissing" in out:
            if known_has_nan is not None:
                out["GRIB_bitmapPresent"] = 1 if known_has_nan else 0
            elif not is_dask_array(out_data):
                has_nan = (
                    bool(np.isnan(out_data).any())
                    if np.issubdtype(out_data.dtype, np.floating)
                    else False
                )
                out["GRIB_bitmapPresent"] = 1 if has_nan else 0
            out.pop("GRIB_numberOfMissing", None)
    return append_history(out, f"fullpos frame_filter frame={frame} mode=mask")


def _compact_da_attrs(
    attrs: Mapping[str, Any],
    *,
    frame: int,
    n_frame: int,
    keep_attrs: bool,
    extra: Mapping[str, Any],
) -> dict[str, Any]:
    out = clear_grid_grib_attrs(attrs) if keep_attrs else {}
    out["GRIB_numberOfPoints"] = int(n_frame)
    out["fullpos_grid_kind"] = "frame"
    out["fullpos_frame_width"] = int(frame)
    out["fullpos_frame_mode"] = "compact"
    out.update(extra)
    return append_history(out, f"fullpos frame_filter frame={frame} mode=compact n_frame={n_frame}")


def _da_latlon_refs(da: xr.DataArray) -> tuple[Any, Any]:
    lat_name = "latitude" if "latitude" in da.coords else ("lat" if "lat" in da.coords else None)
    lon_name = "longitude" if "longitude" in da.coords else ("lon" if "lon" in da.coords else None)
    lat_ref = da.coords[lat_name].data if lat_name is not None else None
    lon_ref = da.coords[lon_name].data if lon_name is not None else None
    return lat_ref, lon_ref


def _build_compact_coord_vars(
    xr: Any,
    *,
    pdim: str,
    n_frame: int,
    lats: np.ndarray | None,
    lons: np.ndarray | None,
) -> dict[str, Any]:
    out: dict[str, Any] = {pdim: xr.IndexVariable(pdim, np.arange(n_frame, dtype=np.int64))}
    if lats is not None and lons is not None:
        out["latitude"] = xr.Variable(
            (pdim,),
            lats,
            {"units": "degrees_north", "standard_name": "latitude", "long_name": "latitude"},
        )
        out["longitude"] = xr.Variable(
            (pdim,),
            lons,
            {"units": "degrees_east", "standard_name": "longitude", "long_name": "longitude"},
        )
    return out


def _frame_filter_da_core(
    da: xr.DataArray,
    *,
    frame: int,
    mode: str,
    fill_value: float,
    grid: Any,
    dims: tuple[str, str] | None,
    keep_attrs: bool,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
    compact_cache: dict[
        tuple[Any, ...],
        tuple[Any, Any, Any, dict[str, Any]],
    ]
    | None = None,
) -> tuple[tuple[str, ...], Any, dict[str, Any], dict[str, Any] | None]:
    xr = import_xarray()
    grid_obj = _infer_grid_for_obj(da, grid)
    is_reduced = isinstance(grid_obj, GaussianGrid) and grid_obj.is_reduced

    if is_reduced:
        assert grid_obj is not None and grid_obj.pl is not None
        pdim = _detect_da_1d_dim(da, grid_obj.size)
        orig_dims = tuple(str(d) for d in da.dims)
        lead_dims = [d for d in orig_dims if d != pdim]
        ordered_dims = (*lead_dims, pdim)
        da_ord = da if orig_dims == ordered_dims else da.transpose(*ordered_dims)
        arr = da_ord.data if is_dask_array(da_ord.data) else np.asarray(da_ord.data)
        pl_arr = _native_pl(grid_obj).astype(np.int64)

        if mode == "mask":
            raw_out = _run_frame_op(
                arr,
                n_tail=1,
                out_spatial_shape=(grid_obj.size,),
                native_fn=lambda a: _load_native_fn("frame_mask_reduced")(
                    a, pl_arr, frame, fill_value=fill_value
                ),
                op_name="frame_mask_reduced",
                fixed_table_bytes=pl_arr.nbytes,
                chunk_size=chunk_size,
                num_threads=num_threads,
            )
            nlat = int(pl_arr.size)
            known_nan = (
                True
                if (
                    np.isnan(fill_value)
                    and 2 * frame < nlat
                    and any(2 * frame < int(v) for v in pl_arr[frame : nlat - frame])
                )
                else None
            )
            out_attrs = _mask_da_attrs(
                da.attrs,
                frame=frame,
                out_data=raw_out,
                keep_attrs=keep_attrs,
                known_has_nan=known_nan,
            )
            if orig_dims != ordered_dims:
                perm = tuple(ordered_dims.index(d) for d in orig_dims)
                raw_out = _transpose_array_or_dask(raw_out, perm, contiguous_np=True)
            return orig_dims, raw_out, out_attrs, None

        n_frame = _frame_count_reduced(pl_arr, frame)
        raw_out = _run_frame_op(
            arr,
            n_tail=1,
            out_spatial_shape=(n_frame,),
            native_fn=lambda a: _load_native_fn("frame_extract_reduced")(a, pl_arr, frame),
            op_name="frame_extract_reduced",
            fixed_table_bytes=pl_arr.nbytes,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )
        out_pdim = pdim if pdim in _PREFERRED_1D_DIMS else "values"
        cache_key = ("reduced", tuple(int(v) for v in pl_arr), pdim, out_pdim)
        lat_ref, lon_ref = _da_latlon_refs(da_ord)
        cached = compact_cache.get(cache_key) if compact_cache is not None else None
        if cached is not None and cached[0] is lat_ref and cached[1] is lon_ref and cached[2] == grid_obj:
            compact_coord_vars = cached[3]
        else:
            flat, rows, cols = _load_native_fn("frame_indices_reduced")(pl_arr, frame)
            flat_i = np.asarray(flat, dtype=np.int64)
            row_i = np.asarray(rows, dtype=np.int64)
            col_i = np.asarray(cols, dtype=np.int64)
            lats, lons = _extract_da_boundary_latlon(
                da_ord,
                grid=grid_obj,
                flat_idx=flat_i,
                row_idx=row_i,
                col_idx=col_i,
                spatial_dims=(pdim,),
            )
            compact_coord_vars = _build_compact_coord_vars(
                xr, pdim=out_pdim, n_frame=n_frame, lats=lats, lons=lons
            )
            if compact_cache is not None:
                compact_cache[cache_key] = (lat_ref, lon_ref, grid_obj, compact_coord_vars)

        attrs = _compact_da_attrs(
            da.attrs,
            frame=frame,
            n_frame=n_frame,
            keep_attrs=keep_attrs,
            extra={
                "fullpos_frame_grid_kind": "reduced",
                "fullpos_frame_pl": pl_arr.copy(),
                "fullpos_frame_dim": pdim,
            },
        )
        return (*lead_dims, out_pdim), raw_out, attrs, compact_coord_vars

    # 2D structured grid
    expected_shape = _grid_2d_shape(grid_obj)
    y_dim, x_dim = _detect_da_2d_dims(da, expected_shape=expected_shape, dims=dims)
    orig_dims = tuple(str(d) for d in da.dims)
    lead_dims = [d for d in orig_dims if d not in (y_dim, x_dim)]
    ordered_dims = (*lead_dims, y_dim, x_dim)
    da_ord = da if orig_dims == ordered_dims else da.transpose(*ordered_dims)
    ny = int(da_ord.sizes[y_dim])
    nx = int(da_ord.sizes[x_dim])
    arr = da_ord.data if is_dask_array(da_ord.data) else np.asarray(da_ord.data)

    if mode == "mask":
        raw_out = _run_frame_op(
            arr,
            n_tail=2,
            out_spatial_shape=(ny, nx),
            native_fn=lambda a: _load_native_fn("frame_mask_2d")(a, frame, fill_value=fill_value),
            op_name="frame_mask_2d",
            fixed_table_bytes=0,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )
        known_nan = True if (np.isnan(fill_value) and 2 * frame < ny and 2 * frame < nx) else None
        out_attrs = _mask_da_attrs(
            da.attrs,
            frame=frame,
            out_data=raw_out,
            keep_attrs=keep_attrs,
            known_has_nan=known_nan,
        )
        if orig_dims != ordered_dims:
            perm = tuple(ordered_dims.index(d) for d in orig_dims)
            raw_out = _transpose_array_or_dask(raw_out, perm, contiguous_np=True)
        return orig_dims, raw_out, out_attrs, None

    n_frame = _frame_count_2d(ny, nx, frame)
    raw_out = _run_frame_op(
        arr,
        n_tail=2,
        out_spatial_shape=(n_frame,),
        native_fn=lambda a: _load_native_fn("frame_extract_2d")(a, frame),
        op_name="frame_extract_2d",
        fixed_table_bytes=0,
        chunk_size=chunk_size,
        num_threads=num_threads,
    )
    cache_key_2d = ("2d", ny, nx, y_dim, x_dim)
    lat_ref, lon_ref = _da_latlon_refs(da_ord)
    cached = compact_cache.get(cache_key_2d) if compact_cache is not None else None
    if cached is not None and cached[0] is lat_ref and cached[1] is lon_ref and cached[2] == grid_obj:
        compact_coord_vars = cached[3]
    else:
        flat, rows, cols = _load_native_fn("frame_indices_2d")(ny, nx, frame)
        flat_i = np.asarray(flat, dtype=np.int64)
        row_i = np.asarray(rows, dtype=np.int64)
        col_i = np.asarray(cols, dtype=np.int64)
        lats, lons = _extract_da_boundary_latlon(
            da_ord,
            grid=grid_obj,
            flat_idx=flat_i,
            row_idx=row_i,
            col_idx=col_i,
            spatial_dims=(y_dim, x_dim),
        )
        compact_coord_vars = _build_compact_coord_vars(
            xr, pdim="values", n_frame=n_frame, lats=lats, lons=lons
        )
        if compact_cache is not None:
            compact_cache[cache_key_2d] = (lat_ref, lon_ref, grid_obj, compact_coord_vars)

    attrs = _compact_da_attrs(
        da.attrs,
        frame=frame,
        n_frame=n_frame,
        keep_attrs=keep_attrs,
        extra={
            "fullpos_frame_grid_kind": "2d",
            "fullpos_frame_ny": ny,
            "fullpos_frame_nx": nx,
            "fullpos_frame_y_dim": y_dim,
            "fullpos_frame_x_dim": x_dim,
        },
    )
    return (*lead_dims, "values"), raw_out, attrs, compact_coord_vars


def _frame_filter_dataarray(
    da: xr.DataArray,
    *,
    frame: int,
    mode: str,
    fill_value: float,
    grid: Any,
    dims: tuple[str, str] | None,
    keep_attrs: bool,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> xr.DataArray:
    xr = import_xarray()
    out_dims, raw_out, out_attrs, compact_coord_vars = _frame_filter_da_core(
        da,
        frame=frame,
        mode=mode,
        fill_value=fill_value,
        grid=grid,
        dims=dims,
        keep_attrs=keep_attrs,
        chunk_size=chunk_size,
        num_threads=num_threads,
    )
    if compact_coord_vars is None:
        coords = {k: getattr(c, "variable", c) for k, c in da.coords.items()}
    else:
        lead_dims = list(out_dims[:-1])
        coords = _leading_coords(da, lead_dims, drop_grid_mapping=True)
        coords.update(compact_coord_vars)
    return xr.DataArray(raw_out, dims=out_dims, coords=coords, name=da.name, attrs=out_attrs)


def _da_has_horizontal_dims(da: xr.DataArray, *, grid_obj: Any, dims: tuple[str, str] | None) -> bool:
    if isinstance(grid_obj, GaussianGrid) and grid_obj.is_reduced:
        return any(int(da.sizes[d]) == grid_obj.size for d in da.dims)
    expected = _grid_2d_shape(grid_obj)
    try:
        _detect_da_2d_dims(da, expected_shape=expected, dims=dims)
        return True
    except ValueError:
        return False


def _frame_filter_dataset(
    ds: xr.Dataset,
    *,
    frame: int,
    mode: str,
    fill_value: float,
    grid: Any,
    dims: tuple[str, str] | None,
    keep_attrs: bool,
    variables: Sequence[str] | None,
    skip_non_horizontal: bool,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> xr.Dataset:
    xr_mod = import_xarray()
    base_grid = _infer_grid_for_obj(ds, grid)

    if variables is not None:
        selected = list(variables)
        missing = [v for v in selected if v not in ds.data_vars]
        if missing:
            raise ValueError(f"variables not found in Dataset: {missing}")
    else:
        selected = [str(v) for v in ds.data_vars]

    data_vars: dict[str, Any] = {}
    used_dims: set[str] = set()
    ds_coords: dict[str, Any] = {}
    compact_cache: dict[
        tuple[Any, ...],
        tuple[Any, Any, Any, dict[str, Any]],
    ] = {}

    def _run_var(name: str, da: xr.DataArray, var_grid: Any) -> None:
        out_dims, raw_out, out_attrs, compact_coord_vars = _frame_filter_da_core(
            da,
            frame=frame,
            mode=mode,
            fill_value=fill_value,
            grid=var_grid,
            dims=dims,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            num_threads=num_threads,
            compact_cache=compact_cache,
        )
        data_vars[name] = xr_mod.Variable(out_dims, raw_out, out_attrs)
        used_dims.update(out_dims)
        if compact_coord_vars is not None:
            for ck, cv in compact_coord_vars.items():
                if ck not in ds_coords:
                    ds_coords[ck] = cv

    if variables is None:
        for name, da in ds.data_vars.items():
            name_s = str(name)
            var_grid = _infer_grid_for_obj(da, base_grid)
            if _da_has_horizontal_dims(da, grid_obj=var_grid, dims=dims):
                _run_var(name_s, da, var_grid)
            elif skip_non_horizontal:
                data_vars[name_s] = da.variable
                used_dims.update(str(d) for d in da.dims)
            else:
                raise ValueError(
                    f"variable {name!r} with dims {da.dims} is not a horizontal field for frame_filter"
                )
    else:
        for name in selected:
            da = ds[name]
            var_grid = _infer_grid_for_obj(da, base_grid)
            _run_var(name, da, var_grid)

    gm_refs = _referenced_grid_mapping_names(ds)
    for cname, coord in ds.coords.items():
        if cname in ds_coords:
            continue
        c_dims = {str(d) for d in coord.dims}
        if not c_dims.issubset(used_dims):
            continue
        if (
            mode == "compact"
            and coord.ndim == 0
            and is_grid_mapping_coord(str(cname), coord, referenced_names=gm_refs)
        ):
            continue
        ds_coords[str(cname)] = coord.variable

    if mode == "mask":
        ds_attrs = dict(ds.attrs) if keep_attrs else {}
        ds_attrs = append_history(ds_attrs, f"fullpos frame_filter frame={frame} mode=mask")
        return xr_mod.Dataset(data_vars, coords=ds_coords, attrs=ds_attrs)

    ds_attrs = clear_grid_grib_attrs(ds.attrs) if keep_attrs else {}
    ds_attrs["fullpos_frame_width"] = int(frame)
    ds_attrs["fullpos_frame_mode"] = "compact"
    ds_attrs = append_history(ds_attrs, f"fullpos frame_filter frame={frame} mode=compact")
    return xr_mod.Dataset(data_vars, coords=ds_coords, attrs=ds_attrs)


@overload
def frame_filter(
    obj: xr.DataArray,
    frame: int,
    *,
    mode: str = "mask",
    fill_value: float = ...,
    grid: str | GaussianGrid | RegularLatLonGrid | ProjectedGrid | CurvilinearGrid | Mapping | None = None,
    axis: int | tuple[int, int] | None = None,
    dims: tuple[str, str] | None = None,
    return_coords: bool = False,
    keep_attrs: bool = True,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> xr.DataArray: ...


@overload
def frame_filter(
    obj: xr.Dataset,
    frame: int,
    *,
    mode: str = "mask",
    fill_value: float = ...,
    grid: str | GaussianGrid | RegularLatLonGrid | ProjectedGrid | CurvilinearGrid | Mapping | None = None,
    axis: int | tuple[int, int] | None = None,
    dims: tuple[str, str] | None = None,
    return_coords: bool = False,
    keep_attrs: bool = True,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> xr.Dataset: ...


@overload
def frame_filter(
    obj: np.ndarray[Any, Any],
    frame: int,
    *,
    mode: str = "mask",
    fill_value: float = ...,
    grid: str | GaussianGrid | RegularLatLonGrid | ProjectedGrid | CurvilinearGrid | Mapping | None = None,
    axis: int | tuple[int, int] | None = None,
    dims: tuple[str, str] | None = None,
    return_coords: bool = False,
    keep_attrs: bool = True,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> np.ndarray[Any, Any] | tuple[np.ndarray[Any, Any], np.ndarray[Any, Any], np.ndarray[Any, Any]]: ...


def frame_filter(
    obj: np.ndarray | xr.DataArray | xr.Dataset,
    frame: int,
    *,
    mode: str = "mask",
    fill_value: float = np.nan,
    grid: str | GaussianGrid | RegularLatLonGrid | ProjectedGrid | CurvilinearGrid | Mapping | None = None,
    axis: int | tuple[int, int] | None = None,
    dims: tuple[str, str] | None = None,
    return_coords: bool = False,
    keep_attrs: bool = True,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> np.ndarray | tuple[np.ndarray, np.ndarray, np.ndarray] | xr.DataArray | xr.Dataset:
    """Apply ECMWF ``MIR`` ``FrameFilter`` perimeter ring extraction or interior masking.

    Retains an outer boundary frame of ``frame >= 1`` grid rings/rows/columns and either
    masks the interior domain with ``fill_value`` (``mode="mask"``) or packs the boundary
    ring points into deterministic row-major 1D LBC vectors ``(..., n_frame)``
    (``mode="compact"``).

    When ``2 * frame >= ny`` or ``2 * frame >= nx`` (or ``2 * frame >= pl[j]`` on a
    reduced Gaussian ring), all points along that axis/ring belong to the frame and are
    preserved verbatim.

    Parameters
    ----------
    obj : numpy.ndarray, xarray.DataArray, or xarray.Dataset
        Input field(s). Supports native ``float32`` and ``float64`` with arbitrary
        leading batch dimensions.
    frame : int
        Boundary ring width ``>= 1``.
    mode : {"mask", "compact"}, default "mask"
        - ``"mask"``: preserves full horizontal grid shape and fills interior points
          with ``fill_value`` in a single Rayon-parallel pass.
        - ``"compact"``: extracts boundary ring points in row-major order into trailing
          dimension ``n_frame``.
    fill_value : float, default numpy.nan
        Scalar fill value for interior points when ``mode="mask"``.
    grid : str or grid object, optional
        Explicit grid specification (required for reduced Gaussian NumPy arrays and
        for ``return_coords=True`` on NumPy arrays). Automatically inferred from
        GRIB metadata on ``xarray`` inputs when available.
    axis : int or tuple[int, int], optional
        Horizontal axis index (for reduced Gaussian NumPy arrays) or ``(y_axis, x_axis)``
        (for 2D NumPy arrays). Defaults to trailing axis/axes.
    dims : tuple[str, str], optional
        Explicit ``(y_dim, x_dim)`` names for 2D ``xarray`` inputs.
    return_coords : bool, default False
        For NumPy inputs with ``grid`` supplied, return ``(result, latitude, longitude)``.
    keep_attrs : bool, default True
        Preserve non-stale GRIB and CF metadata on ``xarray`` outputs.
    variables : sequence of str, optional
        Subset of variables to filter when ``obj`` is an ``xarray.Dataset``.
    skip_non_horizontal : bool, default True
        Preserve non-horizontal variables untouched in ``xarray.Dataset`` inputs.

    Returns
    -------
    numpy.ndarray, tuple, xarray.DataArray, or xarray.Dataset
        Filtered field(s) preserving native ``float32``/``float64`` precision.
    """
    f = _parse_frame(frame)
    canon_mode = _parse_mode(mode)
    fill = _parse_fill_value(fill_value)

    if is_dataset(obj):
        if return_coords:
            raise ValueError("return_coords=True is only supported for NumPy array inputs")
        return _frame_filter_dataset(
            obj,
            frame=f,
            mode=canon_mode,
            fill_value=fill,
            grid=grid,
            dims=dims,
            keep_attrs=keep_attrs,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )

    if is_dataarray(obj):
        if return_coords:
            raise ValueError("return_coords=True is only supported for NumPy array inputs")
        return _frame_filter_dataarray(
            obj,
            frame=f,
            mode=canon_mode,
            fill_value=fill,
            grid=grid,
            dims=dims,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )

    grid_obj = _resolve_grid_obj(grid)
    arr: Any = obj if is_dask_array(obj) else np.asarray(obj)

    if isinstance(grid_obj, GaussianGrid) and grid_obj.is_reduced:
        if arr.ndim < 1:
            raise ValueError(f"frame_filter expects at least a 1D array for reduced Gaussian grid, got {arr.ndim}D")
        if axis is None:
            ax = -1
        elif isinstance(axis, bool) or not isinstance(axis, (int, np.integer)):
            raise ValueError("reduced Gaussian NumPy input expects a single integer axis")
        else:
            ax = int(axis)
        norm_ax = ax + arr.ndim if ax < 0 else ax
        if norm_ax < 0 or norm_ax >= arr.ndim:
            raise ValueError(f"axis {ax} is out of bounds for {arr.ndim}D array")
        if arr.shape[norm_ax] != grid_obj.size:
            raise ValueError(
                f"array axis {norm_ax} has length {arr.shape[norm_ax]}, expected {grid_obj.name} size {grid_obj.size}"
            )
        moved = arr if norm_ax == arr.ndim - 1 else _moveaxis_array_or_dask(arr, norm_ax, -1)
        pl_arr = _native_pl(grid_obj).astype(np.int64)
        if canon_mode == "mask":
            raw_out = _run_frame_op(
                moved,
                n_tail=1,
                out_spatial_shape=(grid_obj.size,),
                native_fn=lambda a: _load_native_fn("frame_mask_reduced")(
                    a, pl_arr, f, fill_value=fill
                ),
                op_name="frame_mask_reduced",
                fixed_table_bytes=pl_arr.nbytes,
                chunk_size=chunk_size,
                num_threads=num_threads,
            )
            out = raw_out if norm_ax == arr.ndim - 1 else _moveaxis_array_or_dask(raw_out, -1, norm_ax)
        else:
            n_frame = _frame_count_reduced(pl_arr, f)
            out = _run_frame_op(
                moved,
                n_tail=1,
                out_spatial_shape=(n_frame,),
                native_fn=lambda a: _load_native_fn("frame_extract_reduced")(a, pl_arr, f),
                op_name="frame_extract_reduced",
                fixed_table_bytes=pl_arr.nbytes,
                chunk_size=chunk_size,
                num_threads=num_threads,
            )
        if not return_coords:
            return out
        if canon_mode == "mask":
            return out, _packed_latitudes(grid_obj), _packed_longitudes(grid_obj)
        idx = frame_indices(grid_obj, f, return_latlon=True)
        return out, idx["latitude"], idx["longitude"]

    # 2D structured NumPy/Dask input
    if arr.ndim < 2:
        raise ValueError(f"frame_filter expects at least a 2D array (..., ny, nx), got {arr.ndim}D")
    expected_shape = _grid_2d_shape(grid_obj)
    if axis is None:
        axes: tuple[int, int] = (arr.ndim - 2, arr.ndim - 1)
    elif isinstance(axis, tuple) and len(axis) == 2:
        axes = (int(axis[0]), int(axis[1]))
    else:
        raise ValueError("2D frame_filter axis must be None or a 2-tuple (y_axis, x_axis)")

    if expected_shape is None:
        norm_axes = tuple(a + arr.ndim if a < 0 else a for a in axes)
        if len(set(norm_axes)) != 2 or any(a < 0 or a >= arr.ndim for a in norm_axes):
            raise ValueError(f"invalid 2D axis {axis!r} for {arr.ndim}D array")
        expected_shape = (int(arr.shape[norm_axes[0]]), int(arr.shape[norm_axes[1]]))

    moved, _, inv_perm = _move_horizontal_to_end_inv_perm(arr, expected_shape, axes)
    ny, nx = expected_shape
    if canon_mode == "mask":
        raw_out = _run_frame_op(
            moved,
            n_tail=2,
            out_spatial_shape=(ny, nx),
            native_fn=lambda a: _load_native_fn("frame_mask_2d")(a, f, fill_value=fill),
            op_name="frame_mask_2d",
            fixed_table_bytes=0,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )
        out = raw_out if inv_perm is None else _transpose_array_or_dask(raw_out, inv_perm)
    else:
        n_frame = _frame_count_2d(ny, nx, f)
        out = _run_frame_op(
            moved,
            n_tail=2,
            out_spatial_shape=(n_frame,),
            native_fn=lambda a: _load_native_fn("frame_extract_2d")(a, f),
            op_name="frame_extract_2d",
            fixed_table_bytes=0,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )

    if not return_coords:
        return out
    if grid_obj is None:
        raise ValueError("grid is required when return_coords=True on NumPy arrays")
    if canon_mode == "mask":
        lats = grid_obj.lat_values() if not isinstance(grid_obj, GaussianGrid) else gaussian_latitudes(grid_obj.nlat)
        lons = grid_obj.lon_values() if not isinstance(grid_obj, GaussianGrid) else regular_longitudes(grid_obj.work_nlon)
        return out, lats, lons
    idx = frame_indices(grid_obj, f, return_latlon=True)
    return out, idx["latitude"], idx["longitude"]


def _build_full_coords_from_grid(
    grid_obj: Any,
    *,
    lead_coords: dict[str, Any],
    dims: tuple[str, str] | tuple[str],
) -> dict[str, Any]:
    coords = dict(lead_coords)
    if isinstance(grid_obj, GaussianGrid) and grid_obj.is_reduced:
        pdim = dims[0]
        coords[pdim] = np.arange(grid_obj.size, dtype=np.int64)
        coords["latitude"] = (
            (pdim,),
            _packed_latitudes(grid_obj),
            {"units": "degrees_north", "standard_name": "latitude", "long_name": "latitude"},
        )
        coords["longitude"] = (
            (pdim,),
            _packed_longitudes(grid_obj),
            {"units": "degrees_east", "standard_name": "longitude", "long_name": "longitude"},
        )
        return coords

    assert len(dims) == 2
    y_dim, x_dim = dims[0], dims[1]
    if isinstance(grid_obj, GaussianGrid):
        coords[y_dim] = (
            (y_dim,),
            gaussian_latitudes(grid_obj.nlat),
            {"units": "degrees_north", "standard_name": "latitude", "long_name": "latitude"},
        )
        coords[x_dim] = (
            (x_dim,),
            regular_longitudes(grid_obj.work_nlon),
            {"units": "degrees_east", "standard_name": "longitude", "long_name": "longitude"},
        )
    elif isinstance(grid_obj, RegularLatLonGrid):
        coords[y_dim] = (
            (y_dim,),
            grid_obj.lat_values(),
            {"units": "degrees_north", "standard_name": "latitude", "long_name": "latitude"},
        )
        coords[x_dim] = (
            (x_dim,),
            grid_obj.lon_values(),
            {"units": "degrees_east", "standard_name": "longitude", "long_name": "longitude"},
        )
    elif isinstance(grid_obj, ProjectedGrid):
        lats_2d, lons_2d, _, _, _ = grid_obj.latlon_and_rotation()
        coords[y_dim] = grid_obj.y_values()
        coords[x_dim] = grid_obj.x_values()
        coords["latitude"] = (
            (y_dim, x_dim),
            lats_2d.copy(),
            {"units": "degrees_north", "standard_name": "latitude", "long_name": "latitude"},
        )
        coords["longitude"] = (
            (y_dim, x_dim),
            lons_2d.copy(),
            {"units": "degrees_east", "standard_name": "longitude", "long_name": "longitude"},
        )
    elif isinstance(grid_obj, CurvilinearGrid):
        coords["latitude"] = (
            (y_dim, x_dim),
            grid_obj.lat_values(),
            {"units": "degrees_north", "standard_name": "latitude", "long_name": "latitude"},
        )
        coords["longitude"] = (
            (y_dim, x_dim),
            grid_obj.lon_values(),
            {"units": "degrees_east", "standard_name": "longitude", "long_name": "longitude"},
        )
    return coords


def _frame_expand_dataarray(
    da: xr.DataArray,
    *,
    frame: int | None,
    grid: Any,
    shape: tuple[int, int] | None,
    pl: Any,
    fill_value: float,
    dims: tuple[str, str] | None,
    keep_attrs: bool,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> xr.DataArray:
    xr = import_xarray()
    f = _parse_frame(da.attrs["fullpos_frame_width"] if frame is None and "fullpos_frame_width" in da.attrs else frame)

    if sum(x is not None for x in (grid, shape, pl)) > 1:
        raise ValueError("specify at most one of grid, shape, or pl")

    grid_obj = _resolve_grid_obj(grid) if grid is not None else None
    eff_pl: np.ndarray | None = None
    eff_shape: tuple[int, int] | None = None

    if grid_obj is not None:
        if isinstance(grid_obj, GaussianGrid) and grid_obj.is_reduced:
            eff_pl = _native_pl(grid_obj).astype(np.int64)
        else:
            eff_shape = _grid_2d_shape(grid_obj)
    elif pl is not None:
        eff_pl = _coerce_pl_1d(pl)
    elif shape is not None:
        if len(shape) != 2 or int(shape[0]) <= 0 or int(shape[1]) <= 0:
            raise ValueError(f"shape must be a pair of positive integers (ny, nx), got {shape!r}")
        eff_shape = (int(shape[0]), int(shape[1]))
    elif "fullpos_frame_pl" in da.attrs:
        eff_pl = _coerce_pl_1d(da.attrs["fullpos_frame_pl"])
    elif "fullpos_frame_ny" in da.attrs and "fullpos_frame_nx" in da.attrs:
        eff_shape = (int(da.attrs["fullpos_frame_ny"]), int(da.attrs["fullpos_frame_nx"]))
    else:
        raise ValueError(
            "grid, shape, or pl is required when fullpos_frame_* metadata is not present on DataArray"
        )

    da_dims = tuple(str(d) for d in da.dims)
    pref_pdim = da.attrs.get("fullpos_frame_dim")
    pdim = (
        pref_pdim
        if isinstance(pref_pdim, str) and pref_pdim in da_dims
        else next((c for c in _PREFERRED_1D_DIMS if c in da_dims), da_dims[-1])
    )
    lead_dims = [d for d in da_dims if d != pdim]
    ordered_dims = (*lead_dims, pdim)
    da_ord = da if da_dims == ordered_dims else da.transpose(*ordered_dims)
    arr = da_ord.data if is_dask_array(da_ord.data) else np.asarray(da_ord.data)

    lead_coords = _leading_coords(da_ord, lead_dims, drop_grid_mapping=True)
    base_attrs = {k: v for k, v in da.attrs.items() if k not in _FRAME_ATTR_KEYS} if keep_attrs else {}

    if eff_pl is not None:
        npoints = int(eff_pl.sum())
        raw_out = _run_frame_op(
            arr,
            n_tail=1,
            out_spatial_shape=(npoints,),
            native_fn=lambda a: _load_native_fn("frame_expand_reduced")(
                a, eff_pl, f, fill_value=fill_value
            ),
            op_name="frame_expand_reduced",
            fixed_table_bytes=eff_pl.nbytes,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )
        out_pdim = pdim if pdim in _PREFERRED_1D_DIMS else "values"
        if grid_obj is not None:
            coords = _build_full_coords_from_grid(grid_obj, lead_coords=lead_coords, dims=(out_pdim,))
            attrs = update_target_grid_attrs(base_attrs, grid_obj) if keep_attrs else {}
        else:
            coords = dict(lead_coords)
            coords[out_pdim] = np.arange(npoints, dtype=np.int64)
            attrs = clear_grid_grib_attrs(base_attrs) if keep_attrs else {}
        attrs = append_history(attrs, f"fullpos frame_expand frame={f} npoints={npoints}")
        return xr.DataArray(
            raw_out,
            dims=(*lead_dims, out_pdim),
            coords=coords,
            name=da.name,
            attrs=attrs,
        )

    assert eff_shape is not None
    ny, nx = eff_shape
    raw_out = _run_frame_op(
        arr,
        n_tail=1,
        out_spatial_shape=(ny, nx),
        native_fn=lambda a: _load_native_fn("frame_expand_2d")(
            a, ny, nx, f, fill_value=fill_value
        ),
        op_name="frame_expand_2d",
        fixed_table_bytes=0,
        chunk_size=chunk_size,
        num_threads=num_threads,
    )

    if dims is not None:
        if len(dims) != 2 or dims[0] == dims[1]:
            raise ValueError(f"dims must be 2 distinct dimension names, got {dims!r}")
        y_dim, x_dim = str(dims[0]), str(dims[1])
    elif isinstance(da.attrs.get("fullpos_frame_y_dim"), str) and isinstance(
        da.attrs.get("fullpos_frame_x_dim"), str
    ):
        y_dim = str(da.attrs["fullpos_frame_y_dim"])
        x_dim = str(da.attrs["fullpos_frame_x_dim"])
    elif isinstance(grid_obj, (ProjectedGrid, CurvilinearGrid)):
        y_dim, x_dim = "y", "x"
    else:
        y_dim, x_dim = "latitude", "longitude"

    if grid_obj is not None:
        coords = _build_full_coords_from_grid(grid_obj, lead_coords=lead_coords, dims=(y_dim, x_dim))
        attrs = update_target_grid_attrs(base_attrs, grid_obj) if keep_attrs else {}
    else:
        coords = dict(lead_coords)
        attrs = clear_grid_grib_attrs(base_attrs) if keep_attrs else {}
    attrs = append_history(attrs, f"fullpos frame_expand frame={f} shape=({ny},{nx})")
    return xr.DataArray(
        raw_out,
        dims=(*lead_dims, y_dim, x_dim),
        coords=coords,
        name=da.name,
        attrs=attrs,
    )


@overload
def frame_expand(
    obj: xr.DataArray,
    frame: int | None = None,
    *,
    grid: str | GaussianGrid | RegularLatLonGrid | ProjectedGrid | CurvilinearGrid | Mapping | None = None,
    shape: tuple[int, int] | None = None,
    pl: Any = None,
    fill_value: float = ...,
    dims: tuple[str, str] | None = None,
    keep_attrs: bool = True,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> xr.DataArray: ...


@overload
def frame_expand(
    obj: xr.Dataset,
    frame: int | None = None,
    *,
    grid: str | GaussianGrid | RegularLatLonGrid | ProjectedGrid | CurvilinearGrid | Mapping | None = None,
    shape: tuple[int, int] | None = None,
    pl: Any = None,
    fill_value: float = ...,
    dims: tuple[str, str] | None = None,
    keep_attrs: bool = True,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> xr.Dataset: ...


@overload
def frame_expand(
    obj: np.ndarray[Any, Any],
    frame: int | None = None,
    *,
    grid: str | GaussianGrid | RegularLatLonGrid | ProjectedGrid | CurvilinearGrid | Mapping | None = None,
    shape: tuple[int, int] | None = None,
    pl: Any = None,
    fill_value: float = ...,
    dims: tuple[str, str] | None = None,
    keep_attrs: bool = True,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> np.ndarray[Any, Any]: ...


def frame_expand(
    obj: np.ndarray | xr.DataArray | xr.Dataset,
    frame: int | None = None,
    *,
    grid: str | GaussianGrid | RegularLatLonGrid | ProjectedGrid | CurvilinearGrid | Mapping | None = None,
    shape: tuple[int, int] | None = None,
    pl: Any = None,
    fill_value: float = np.nan,
    dims: tuple[str, str] | None = None,
    keep_attrs: bool = True,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> np.ndarray | xr.DataArray | xr.Dataset:
    """Expand compact 1D boundary-ring values ``(..., n_frame)`` back into a full grid domain.

    Inverts ``frame_filter(..., mode="compact")`` by scattering boundary ring points back into
    their original 2D structured ``(..., ny, nx)`` or reduced Gaussian ``(..., npoints)``
    positions and filling interior points with ``fill_value``.

    When ``obj`` is an ``xarray.DataArray`` produced by ``frame_filter(..., mode="compact")``,
    ``frame`` and target dimensions/``pl`` are read automatically from ``fullpos_frame_*``
    attributes unless explicitly overridden.
    """
    fill = _parse_fill_value(fill_value)

    if is_dataset(obj):
        xr_mod = import_xarray()
        if variables is not None:
            selected = list(variables)
            missing = [v for v in selected if v not in obj.data_vars]
            if missing:
                raise ValueError(f"variables not found in Dataset: {missing}")
        else:
            selected = [str(v) for v in obj.data_vars]

        out_vars: dict[str, xr.DataArray] = {}
        if variables is None:
            for name, da in obj.data_vars.items():
                name_s = str(name)
                is_target = "fullpos_frame_mode" in da.attrs or any(
                    d in _PREFERRED_1D_DIMS for d in da.dims
                )
                if is_target:
                    out_vars[name_s] = _frame_expand_dataarray(
                        da,
                        frame=frame,
                        grid=grid,
                        shape=shape,
                        pl=pl,
                        fill_value=fill,
                        dims=dims,
                        keep_attrs=keep_attrs,
                        chunk_size=chunk_size,
                        num_threads=num_threads,
                    )
                elif skip_non_horizontal:
                    out_vars[name_s] = da
                else:
                    raise ValueError(f"variable {name!r} is not a compact frame variable")
        else:
            for name in selected:
                out_vars[name] = _frame_expand_dataarray(
                    obj[name],
                    frame=frame,
                    grid=grid,
                    shape=shape,
                    pl=pl,
                    fill_value=fill,
                    dims=dims,
                    keep_attrs=keep_attrs,
                    chunk_size=chunk_size,
                    num_threads=num_threads,
                )

        ds_attrs = (
            {k: v for k, v in obj.attrs.items() if k not in _FRAME_ATTR_KEYS} if keep_attrs else {}
        )
        if keep_attrs and grid is not None:
            ds_attrs = update_target_grid_attrs(ds_attrs, _resolve_grid_obj(grid))
        ds_attrs = append_history(ds_attrs, "fullpos frame_expand")
        return xr_mod.Dataset(out_vars, attrs=ds_attrs)

    if is_dataarray(obj):
        return _frame_expand_dataarray(
            obj,
            frame=frame,
            grid=grid,
            shape=shape,
            pl=pl,
            fill_value=fill,
            dims=dims,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )

    f = _parse_frame(frame)
    if sum(x is not None for x in (grid, shape, pl)) != 1:
        raise ValueError("NumPy frame_expand requires exactly one of grid, shape, or pl")

    arr = obj if is_dask_array(obj) else np.asarray(obj)
    if arr.ndim < 1:
        raise ValueError(f"frame_expand expects at least a 1D array (..., n_frame), got {arr.ndim}D")

    if grid is not None:
        grid_obj = _resolve_grid_obj(grid)
        if isinstance(grid_obj, GaussianGrid) and grid_obj.is_reduced:
            pl_arr = _native_pl(grid_obj).astype(np.int64)
            return _run_frame_op(
                arr,
                n_tail=1,
                out_spatial_shape=(int(pl_arr.sum()),),
                native_fn=lambda a: _load_native_fn("frame_expand_reduced")(
                    a, pl_arr, f, fill_value=fill
                ),
                op_name="frame_expand_reduced",
                fixed_table_bytes=pl_arr.nbytes,
                chunk_size=chunk_size,
                num_threads=num_threads,
            )
        s2d = _grid_2d_shape(grid_obj)
        assert s2d is not None
        return _run_frame_op(
            arr,
            n_tail=1,
            out_spatial_shape=s2d,
            native_fn=lambda a: _load_native_fn("frame_expand_2d")(
                a, s2d[0], s2d[1], f, fill_value=fill
            ),
            op_name="frame_expand_2d",
            fixed_table_bytes=0,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )

    if pl is not None:
        pl_arr = _coerce_pl_1d(pl)
        return _run_frame_op(
            arr,
            n_tail=1,
            out_spatial_shape=(int(pl_arr.sum()),),
            native_fn=lambda a: _load_native_fn("frame_expand_reduced")(
                a, pl_arr, f, fill_value=fill
            ),
            op_name="frame_expand_reduced",
            fixed_table_bytes=pl_arr.nbytes,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )

    assert shape is not None
    if len(shape) != 2 or int(shape[0]) <= 0 or int(shape[1]) <= 0:
        raise ValueError(f"shape must be a pair of positive integers (ny, nx), got {shape!r}")
    ny_s, nx_s = int(shape[0]), int(shape[1])
    return _run_frame_op(
        arr,
        n_tail=1,
        out_spatial_shape=(ny_s, nx_s),
        native_fn=lambda a: _load_native_fn("frame_expand_2d")(a, ny_s, nx_s, f, fill_value=fill),
        op_name="frame_expand_2d",
        fixed_table_bytes=0,
        chunk_size=chunk_size,
        num_threads=num_threads,
    )


__all__ = [
    "frame_expand",
    "frame_filter",
    "frame_indices",
]
