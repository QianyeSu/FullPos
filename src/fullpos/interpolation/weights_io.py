"""ESMF and SCRIP / CDO sparse NetCDF weight-file interoperability.

Provides fast pure-Rust 1-based COO <-> 0-based CSR weight conversion without any
``scipy`` runtime dependency, automatic coordinate/grid inference across
``RegularLatLonGrid``, ``CurvilinearGrid``, and ``UnstructuredGrid``, and
round-trip ``xarray.Dataset`` / NetCDF export for all linear CSR-capable
``Regridder`` methods.
"""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .._grid_utils import _horizontal_shape
from .._resource_budget import (
    DataFootprint,
    OperatorCostProfile,
    ResourceBudget,
    get_active_resource_budget,
    plan_dynamic_batch_size,
    scoped_threads,
)
from .._xarray_compat import import_xarray, is_dataset
from ..grids import (
    CubedSphereGrid,
    CurvilinearGrid,
    GaussianGrid,
    HealpixGrid,
    ProjectedGrid,
    RegularLatLonGrid,
    UnstructuredGrid,
    parse_grid,
    regular_latlon_grid,
)
from ._policy import resolve_optional_nonlinear_policy
from ._weights import LoadedFpwWeights

if TYPE_CHECKING:
    import xarray as xr


_AUX_FIELDS: tuple[tuple[str, str, str, Any], ...] = (
    ("area_a", "area_a", "src_grid_area", np.float64),
    ("area_b", "area_b", "dst_grid_area", np.float64),
    ("frac_a", "frac_a", "src_grid_frac", np.float64),
    ("frac_b", "frac_b", "dst_grid_frac", np.float64),
    ("mask_a", "mask_a", "src_grid_imask", np.int32),
    ("mask_b", "mask_b", "dst_grid_imask", np.int32),
)


def _load_interop_rs(name: str):
    from ..native import get_native_module

    return getattr(get_native_module(), name)


def _pick_netcdf_engine(
    engine: str | None = None,
) -> Literal["netcdf4", "h5netcdf", "scipy"]:
    if engine is not None:
        norm = str(engine)
        if norm == "netcdf4":
            return "netcdf4"
        if norm == "h5netcdf":
            return "h5netcdf"
        if norm == "scipy":
            return "scipy"
        raise ValueError(f"unsupported NetCDF engine {engine!r}")
    if importlib.util.find_spec("netCDF4") is not None:
        return "netcdf4"
    if importlib.util.find_spec("h5netcdf") is not None:
        return "h5netcdf"
    if importlib.util.find_spec("scipy") is not None:
        return "scipy"
    raise ImportError(
        "writing NetCDF weight files requires one of 'netCDF4', 'h5netcdf', or 'scipy'"
    )


def _has_any_netcdf_engine() -> bool:
    return any(
        importlib.util.find_spec(m) is not None for m in ("netCDF4", "h5netcdf", "scipy")
    )


def _open_weights_dataset(source: str | os.PathLike[str] | Any) -> tuple[xr.Dataset, bool]:
    if is_dataset(source):
        return source, False
    if isinstance(source, (str, os.PathLike)):
        src_path = Path(source)
        if not src_path.is_file():
            raise FileNotFoundError(f"weight file not found: {src_path}")
        xr = import_xarray()
        try:
            ds = xr.open_dataset(src_path, mask_and_scale=False, decode_times=False)
            return ds, True
        except ImportError:
            raise
        except ValueError as exc:
            if not _has_any_netcdf_engine():
                raise ImportError(
                    "reading NetCDF weight files requires one of 'netCDF4', 'h5netcdf', or 'scipy'"
                ) from exc
            raise
    raise TypeError(
        f"expected a NetCDF file path or xarray.Dataset, got {type(source).__name__}"
    )


def _detect_weights_format(ds: xr.Dataset) -> str:
    vars_set = set(ds.variables)
    if {"row", "col", "S"}.issubset(vars_set):
        return "esmf"
    if {"dst_address", "src_address", "remap_matrix"}.issubset(vars_set):
        return "scrip"
    raise ValueError(
        "unrecognized sparse weight dataset: expected ESMF variables ('row', 'col', 'S') "
        "or SCRIP/CDO variables ('dst_address', 'src_address', 'remap_matrix')"
    )


def _coerce_int_index_array(
    var: Any,
    *,
    name: str,
    allow_bool: bool = False,
    values: np.ndarray | None = None,
) -> np.ndarray:
    arr = np.asarray(var.values if values is None else values)
    if np.issubdtype(arr.dtype, np.integer):
        return arr
    if allow_bool and np.issubdtype(arr.dtype, np.bool_):
        return arr.astype(np.int32, copy=False)
    if np.issubdtype(arr.dtype, np.floating):
        enc_dtype = getattr(var, "encoding", {}).get("dtype")
        if enc_dtype is not None and np.issubdtype(np.dtype(enc_dtype), np.integer):
            if not np.all(np.isfinite(arr)):
                raise ValueError(
                    f"{name!r} contains masked/non-finite values from _FillValue"
                )
            if not np.array_equal(arr, np.trunc(arr)):
                raise ValueError(f"{name!r} contains non-integer floating values")
            return arr.astype(np.int64, copy=False)
    raise ValueError(f"{name!r} must be an integer index array, got dtype={arr.dtype}")


def _to_degrees(var: Any, *, name: str) -> np.ndarray:
    arr = np.asarray(var.values, dtype=np.float64)
    raw_units = var.attrs.get("units", "degrees")
    units = str(raw_units).strip().lower()
    if units in {"rad", "radian", "radians"} or units.startswith("rad"):
        return np.rad2deg(arr)
    if (
        units
        in {
            "",
            "deg",
            "degree",
            "degrees",
            "degrees_north",
            "degrees_east",
            "degree_north",
            "degree_east",
        }
        or units.startswith("deg")
    ):
        return arr
    raise ValueError(
        f"unsupported coordinate units {raw_units!r} on {name!r}; expected radians or degrees"
    )


def _normalize_map_method(raw_method: Any, *, fallback: str) -> str:
    if raw_method is None:
        return fallback
    text = str(raw_method).strip().lower().replace("-", "_").replace(" ", "_")
    if not text:
        return fallback
    if "conservative_2nd" in text or "second_order" in text:
        return "conservative_2nd"
    if "conserv" in text:
        return "conservative"
    if "bilinear" in text or "bil" == text:
        return "bilinear"
    if "nearest" in text or text in {"nn", "dis"}:
        return "nearest"
    if "knn" in text or "distance" in text:
        return "knn"
    if "voronoi" in text:
        return "voronoi"
    if "patch" in text or "finite_element" in text or text == "fe":
        return "fe"
    if "quadratic" in text:
        return "quadratic12"
    if "average" in text:
        return "average"
    return fallback


def _esmf_method_label(method: str) -> str:
    labels = {
        "conservative": "Conservative",
        "bilinear": "Bilinear",
        "linear": "Bilinear",
        "quadratic12": "Higher-order",
        "nearest": "Nearest source to destination",
        "knn": "Nearest neighbor",
        "voronoi": "Conservative",
        "fe": "Finite element",
        "average": "Average",
        "restructure": "Nearest source to destination",
    }
    return labels.get(method, str(method))


def _scrip_method_label(method: str) -> str:
    labels = {
        "conservative": "Conservative remapping",
        "bilinear": "Bilinear remapping",
        "linear": "Bilinear remapping",
        "quadratic12": "Bicubic remapping",
        "nearest": "Nearest neighbor remapping",
        "knn": "Distance-weighted remapping",
        "voronoi": "Conservative remapping",
        "fe": "Finite-element remapping",
        "average": "Average remapping",
        "restructure": "Nearest neighbor remapping",
    }
    return labels.get(method, str(method))


def _grid_kind_label(grid: Any) -> str:
    if isinstance(grid, RegularLatLonGrid):
        return "lonlat"
    if isinstance(grid, GaussianGrid):
        return "gaussian_reduced" if grid.is_reduced else "gaussian"
    if isinstance(grid, HealpixGrid):
        return "healpix"
    if isinstance(grid, CubedSphereGrid):
        return "cubed_sphere"
    if isinstance(grid, (CurvilinearGrid, ProjectedGrid)):
        return "curvilinear"
    return "unstructured"


def _resolve_side_size(
    ds: xr.Dataset,
    *,
    role: str,
    explicit_grid: Any,
    dim_name: str,
    var_candidates: tuple[str, ...],
    dims_var_name: str,
    attr_candidates: tuple[str, ...],
) -> tuple[Any | None, int]:
    parsed_explicit = parse_grid(explicit_grid) if explicit_grid is not None else None
    explicit_size = (
        int(getattr(parsed_explicit, "size", int(np.prod(_horizontal_shape(parsed_explicit)))))
        if parsed_explicit is not None
        else None
    )

    ds_size: int | None = None
    if dim_name in ds.sizes:
        ds_size = int(ds.sizes[dim_name])
    else:
        for vname in var_candidates:
            if vname in ds.variables:
                ds_size = int(ds[vname].size)
                break
    if ds_size is None and dims_var_name in ds.variables:
        dims_arr = (
            _coerce_int_index_array(ds[dims_var_name], name=dims_var_name)
            .astype(np.int64, copy=False)
            .reshape(-1)
        )
        if dims_arr.size > 0:
            ds_size = int(np.prod(dims_arr))
    if ds_size is None:
        for aname in attr_candidates:
            if aname in ds.attrs:
                ds_size = int(ds.attrs[aname])
                break

    if explicit_size is not None and ds_size is not None and explicit_size != ds_size:
        raise ValueError(
            f"explicit {role}_grid size {explicit_size} does not match weight file "
            f"{dim_name}={ds_size}"
        )
    resolved_size = explicit_size if explicit_size is not None else ds_size
    if resolved_size is None:
        raise ValueError(
            f"cannot determine {role} grid size from weight dataset (missing {dim_name!r}, "
            f"coordinates, or {dims_var_name!r}); pass {role}_grid explicitly"
        )
    return parsed_explicit, resolved_size


def _extract_aux_metadata(ds: xr.Dataset, *, n_src: int, n_tgt: int) -> dict[str, Any]:
    aux: dict[str, Any] = {}
    for canonical, esmf_name, scrip_name, dtype in _AUX_FIELDS:
        expected_n = n_src if canonical.endswith("_a") else n_tgt
        vname = (
            esmf_name
            if esmf_name in ds.variables
            else (scrip_name if scrip_name in ds.variables else None)
        )
        if vname is None:
            continue
        if dtype == np.int32:
            arr = np.ascontiguousarray(
                _coerce_int_index_array(ds[vname], name=vname, allow_bool=True)
                .astype(np.int32, copy=False)
                .reshape(-1)
            )
        else:
            arr = np.ascontiguousarray(np.asarray(ds[vname].values, dtype=dtype).reshape(-1))
        if arr.size != expected_n:
            raise ValueError(
                f"auxiliary variable {vname!r} length {arr.size} does not match expected size {expected_n}"
            )
        aux[canonical] = arr
    if ds.attrs:
        aux["attrs"] = dict(ds.attrs)
    return aux


def _infer_grid_from_weights_ds(
    ds: xr.Dataset,
    *,
    role: str,
    n_pts: int,
    lat_name: str,
    lon_name: str,
    dims_var_name: str,
    area_arr: np.ndarray | None,
) -> Any:
    grid_dims: tuple[int, ...] | None = None
    if dims_var_name in ds.variables:
        dims_vals = (
            _coerce_int_index_array(ds[dims_var_name], name=dims_var_name)
            .astype(np.int64, copy=False)
            .reshape(-1)
        )
        if dims_vals.size > 0:
            if np.any(dims_vals <= 0):
                raise ValueError(f"{dims_var_name} must contain positive dimensions, got {dims_vals.tolist()}")
            if int(np.prod(dims_vals)) != n_pts:
                raise ValueError(
                    f"{dims_var_name}={dims_vals.tolist()} product {int(np.prod(dims_vals))} "
                    f"does not match grid size {n_pts}"
                )
            grid_dims = tuple(int(v) for v in dims_vals)

    has_coords = lat_name in ds.variables and lon_name in ds.variables
    hint_key = "source_grid" if role == "source" else "dest_grid"
    alt_hint_key = "src_grid" if role == "source" else "dst_grid"
    hint = str(ds.attrs.get(hint_key, ds.attrs.get(alt_hint_key, ""))).strip().lower()
    hint_curv = "curv" in hint or "orca" in hint or "projected" in hint

    if has_coords:
        lat_deg = _to_degrees(ds[lat_name], name=lat_name)
        lon_deg = _to_degrees(ds[lon_name], name=lon_name)
        if lat_deg.size != n_pts or lon_deg.size != n_pts:
            raise ValueError(
                f"coordinate arrays ({lat_name}, {lon_name}) sizes ({lat_deg.size}, {lon_deg.size}) "
                f"do not match grid size {n_pts}"
            )

        ny_nx: tuple[int, int] | None = None
        if grid_dims is not None and len(grid_dims) == 2:
            # ESMF / SCRIP / CDO store *_grid_dims in [nx, ny] Fortran axis order.
            ny_nx = (grid_dims[1], grid_dims[0])
        elif lat_deg.ndim == 2 and lon_deg.ndim == 2 and lat_deg.shape == lon_deg.shape:
            ny_nx = (int(lat_deg.shape[0]), int(lat_deg.shape[1]))

        if ny_nx is not None and ny_nx[0] >= 2 and ny_nx[1] >= 2:
            ny, nx = ny_nx
            lats_2d = np.ascontiguousarray(lat_deg.reshape((ny, nx)), dtype=np.float64)
            lons_2d = np.ascontiguousarray(lon_deg.reshape((ny, nx)), dtype=np.float64)
            if hint_curv:
                is_rect = False
            else:
                lat_min = lats_2d.min(axis=1)
                lat_max = lats_2d.max(axis=1)
                lon_min = lons_2d.min(axis=0)
                lon_max = lons_2d.max(axis=0)
                lat0 = lats_2d[:, 0]
                lon0 = lons_2d[0, :]
                lat_diffs = np.diff(lat0)
                lon_diffs = np.diff(lon0)
                is_rect = (
                    bool(np.all(np.isfinite(lat_min)))
                    and bool(np.all(np.isfinite(lat_max)))
                    and bool(np.all(np.isfinite(lon_min)))
                    and bool(np.all(np.isfinite(lon_max)))
                    and bool(np.all(lat0 >= -90.0) and np.all(lat0 <= 90.0))
                    and bool(np.all(lat_diffs > 0.0) or np.all(lat_diffs < 0.0))
                    and bool(np.all(lon_diffs > 0.0) or np.all(lon_diffs < 0.0))
                    and bool(np.all(np.abs(lat_min - lat0) <= 1.0e-10))
                    and bool(np.all(np.abs(lat_max - lat0) <= 1.0e-10))
                    and bool(np.all(np.abs(lon_min - lon0) <= 1.0e-10))
                    and bool(np.all(np.abs(lon_max - lon0) <= 1.0e-10))
                )
            if is_rect:
                return regular_latlon_grid(
                    latitudes=lats_2d[:, 0],
                    longitudes=lons_2d[0, :],
                    name=f"LL{ny}x{nx}",
                )
            areas_2d = (
                np.ascontiguousarray(area_arr.reshape((ny, nx)), dtype=np.float64)
                if area_arr is not None
                else None
            )
            return CurvilinearGrid(
                lats_2d=lats_2d,
                lons_2d=lons_2d,
                cell_areas=areas_2d,
                name=f"{role}_curvilinear",
            )

        if n_pts == 0:
            raise ValueError(
                f"cannot infer zero-size {role} grid without explicit {role}_grid"
            )
        return UnstructuredGrid(
            lats=np.ascontiguousarray(lat_deg.reshape((-1,)), dtype=np.float64),
            lons=np.ascontiguousarray(lon_deg.reshape((-1,)), dtype=np.float64),
            cell_areas=area_arr,
            name=f"{role}_unstructured",
        )

    if grid_dims is not None and len(grid_dims) == 2 and grid_dims[1] >= 2 and grid_dims[0] >= 2:
        nx, ny = grid_dims[0], grid_dims[1]
        areas_2d = (
            np.ascontiguousarray(area_arr.reshape((ny, nx)), dtype=np.float64)
            if area_arr is not None
            else None
        )
        return CurvilinearGrid(
            lats_2d=np.zeros((ny, nx), dtype=np.float64),
            lons_2d=np.zeros((ny, nx), dtype=np.float64),
            cell_areas=areas_2d,
            name=f"{role}_curvilinear",
        )

    if n_pts == 0:
        raise ValueError(
            f"cannot infer zero-size {role} grid without explicit {role}_grid"
        )
    return UnstructuredGrid(
        lats=np.zeros(n_pts, dtype=np.float64),
        lons=np.zeros(n_pts, dtype=np.float64),
        cell_areas=area_arr,
        name=f"{role}_unstructured",
    )


_COO_STREAM_UNIT_LINKS = 16_384


def _resolve_coo_stream_chunk_links(
    n_links: int,
    n_tgt: int,
    *,
    budget: ResourceBudget | None = None,
    link_chunk_size: int | None = None,
) -> int:
    if n_links <= 0:
        return 1
    if link_chunk_size is not None:
        val = int(link_chunk_size)
        if val <= 0:
            raise ValueError(f"link_chunk_size must be positive, got {link_chunk_size!r}")
        return min(n_links, val)
    eff_budget = budget if budget is not None else get_active_resource_budget()
    n_units = (n_links + _COO_STREAM_UNIT_LINKS - 1) // _COO_STREAM_UNIT_LINKS
    op = OperatorCostProfile(
        name="sparse_weights_io",
        fixed_table_bytes=max(0, int(n_tgt) * 8),
        scratch_bytes_per_unit=_COO_STREAM_UNIT_LINKS * 24,
        output_state_bytes=0,
        optimal_min_batch=1,
        optimal_max_batch=max(1, min(n_units, 128)),
        batch_axis_kind="point",
    )
    k_units = plan_dynamic_batch_size(
        DataFootprint(
            n_units=max(1, n_units),
            cols_per_unit=_COO_STREAM_UNIT_LINKS,
            itemsize=24,
            n_active_fields=1,
        ),
        operator=op,
        chunk_size="auto",
        budget=eff_budget,
    )
    return max(1, min(n_links, k_units * _COO_STREAM_UNIT_LINKS))


def _extract_scrip_weights_1d(w_slice: Any) -> np.ndarray:
    w_raw = np.asarray(w_slice, dtype=np.float64)
    if w_raw.ndim == 2:
        if w_raw.shape[1] != 1:
            raise ValueError(
                f"SCRIP remap_matrix with num_wgts={w_raw.shape[1]} != 1 is not supported "
                "as a scalar CSR weight matrix"
            )
        return np.ascontiguousarray(w_raw[:, 0], dtype=np.float64)
    if w_raw.ndim == 1:
        return np.ascontiguousarray(w_raw, dtype=np.float64)
    raise ValueError(
        f"SCRIP remap_matrix must be 1D or 2D (num_links, 1), got shape {w_raw.shape}"
    )


def _canonicalize_csr_rows(
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    total_nnz = int(col_idx.size)
    if total_nnz <= 1:
        return row_ptr, col_idx, weights
    diffs_ok = col_idx[:-1] < col_idx[1:]
    bounds = row_ptr[1:-1]
    valid_bounds = bounds[(bounds > 0) & (bounds < total_nnz)]
    if valid_bounds.size > 0:
        diffs_ok[valid_bounds - 1] = True
    if bool(np.all(diffs_ok)):
        return row_ptr, col_idx, weights

    n_tgt = int(row_ptr.size) - 1
    new_counts = np.empty(n_tgt, dtype=np.uint64)
    has_dups = False
    for t in range(n_tgt):
        s = int(row_ptr[t])
        e = int(row_ptr[t + 1])
        cnt = e - s
        if cnt <= 1:
            new_counts[t] = cnt
            continue
        c_row = col_idx[s:e]
        w_row = weights[s:e]
        if bool(np.any(c_row[:-1] >= c_row[1:])):
            order = np.argsort(c_row, kind="mergesort")
            c_sorted = c_row[order]
            w_sorted = w_row[order]
            uniq_mask = np.empty(cnt, dtype=bool)
            uniq_mask[0] = True
            np.not_equal(c_sorted[1:], c_sorted[:-1], out=uniq_mask[1:])
            if bool(np.all(uniq_mask)):
                c_row[:] = c_sorted
                w_row[:] = w_sorted
                new_counts[t] = cnt
            else:
                has_dups = True
                uniq_idx = np.flatnonzero(uniq_mask)
                c_merged = c_sorted[uniq_idx]
                w_merged = np.add.reduceat(w_sorted, uniq_idx)
                u_cnt = int(c_merged.size)
                c_row[:u_cnt] = c_merged
                w_row[:u_cnt] = w_merged
                new_counts[t] = u_cnt
        else:
            new_counts[t] = cnt

    if not has_dups:
        return row_ptr, col_idx, weights

    new_total = int(new_counts.sum())
    out_ci = np.empty(new_total, dtype=np.uint32)
    out_w = np.empty(new_total, dtype=np.float64)
    new_rp = np.empty(n_tgt + 1, dtype=np.uint64)
    new_rp[0] = 0
    write = 0
    for t in range(n_tgt):
        s = int(row_ptr[t])
        cnt = int(new_counts[t])
        if cnt > 0:
            out_ci[write : write + cnt] = col_idx[s : s + cnt]
            out_w[write : write + cnt] = weights[s : s + cnt]
        write += cnt
        new_rp[t + 1] = write
    return new_rp, out_ci, out_w


def _stream_coo_1based_to_csr(
    row_var: Any,
    col_var: Any,
    w_var: Any,
    *,
    fmt: str,
    row_var_name: str,
    col_var_name: str,
    n_links: int,
    n_tgt: int,
    n_src: int,
    chunk_links: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    row_counts = np.zeros(n_tgt, dtype=np.int64)
    for s in range(0, n_links, chunk_links):
        e = min(n_links, s + chunk_links)
        r_chunk = _coerce_int_index_array(row_var, name=row_var_name, values=row_var[s:e].values)
        r_i64 = r_chunk.astype(np.int64, copy=False)
        if r_i64.size > 0 and (int(np.min(r_i64)) < 1 or int(np.max(r_i64)) > n_tgt):
            raise ValueError(
                f"1-based target row index in {row_var_name!r} out of range [1, {n_tgt}]"
            )
        row_counts += np.bincount(r_i64 - 1, minlength=n_tgt)
        del r_chunk, r_i64

    row_ptr = np.empty(n_tgt + 1, dtype=np.uint64)
    row_ptr[0] = 0
    np.cumsum(row_counts, out=row_ptr[1:])
    del row_counts
    total_nnz = int(row_ptr[-1])
    if total_nnz == 0:
        return row_ptr, np.empty(0, dtype=np.uint32), np.empty(0, dtype=np.float64)
    if n_src > int(np.iinfo(np.uint32).max):
        raise ValueError(
            f"source grid size {n_src} exceeds uint32 CSR index range [0, {np.iinfo(np.uint32).max}]"
        )

    col_idx = np.empty(total_nnz, dtype=np.uint32)
    weights = np.empty(total_nnz, dtype=np.float64)
    write_pos = row_ptr[:-1].astype(np.int64, copy=True)

    for s in range(0, n_links, chunk_links):
        e = min(n_links, s + chunk_links)
        r0 = (
            _coerce_int_index_array(row_var, name=row_var_name, values=row_var[s:e].values)
            .astype(np.int64, copy=False)
            - 1
        )
        c_i64 = _coerce_int_index_array(
            col_var, name=col_var_name, values=col_var[s:e].values
        ).astype(np.int64, copy=False)
        if c_i64.size > 0 and (int(np.min(c_i64)) < 1 or int(np.max(c_i64)) > n_src):
            raise ValueError(
                f"1-based source col index in {col_var_name!r} out of range [1, {n_src}]"
            )
        c0 = (c_i64 - 1).astype(np.uint32, copy=False)
        w0 = (
            np.ascontiguousarray(w_var[s:e].values, dtype=np.float64)
            if fmt == "esmf"
            else _extract_scrip_weights_1d(w_var[s:e].values)
        )
        if r0.size > 1 and bool(np.any(r0[:-1] > r0[1:])):
            order = np.argsort(r0, kind="mergesort")
            r0 = r0[order]
            c0 = c0[order]
            w0 = w0[order]
        counts_c = np.bincount(r0, minlength=n_tgt)
        starts_c = np.empty_like(counts_c)
        starts_c[0] = 0
        if n_tgt > 1:
            np.cumsum(counts_c[:-1], out=starts_c[1:])
        dst_pos = write_pos[r0] + (np.arange(r0.size, dtype=np.int64) - starts_c[r0])
        col_idx[dst_pos] = c0
        weights[dst_pos] = w0
        write_pos += counts_c
        del r0, c_i64, c0, w0, counts_c, starts_c, dst_pos

    del write_pos
    return _canonicalize_csr_rows(row_ptr, col_idx, weights)


def _build_regridder_from_sparse_ds(
    source: str | os.PathLike[str] | xr.Dataset,
    *,
    source_grid=None,
    target_grid=None,
    nonlinear: str | None = None,
    missing_policy: str | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    method: str | None = None,
    budget: ResourceBudget | None = None,
    link_chunk_size: int | None = None,
) -> Any:
    from .regridder import Regridder

    coo_fn = _load_interop_rs("coo_1based_to_csr")
    ds, should_close = _open_weights_dataset(source)
    try:
        fmt = _detect_weights_format(ds)
        if fmt == "esmf":
            row_var, col_var, w_var = ds["row"], ds["col"], ds["S"]
            if row_var.ndim != 1 or col_var.ndim != 1 or w_var.ndim != 1:
                raise ValueError(
                    f"ESMF weights ('row', 'col', 'S') must be 1D, got shapes "
                    f"{row_var.shape}, {col_var.shape}, {w_var.shape}"
                )
            row_var_name, col_var_name = "row", "col"
            src_dim_name, tgt_dim_name = "n_a", "n_b"
            src_var_cands = ("yc_a", "xc_a", "area_a", "frac_a", "mask_a")
            tgt_var_cands = ("yc_b", "xc_b", "area_b", "frac_b", "mask_b")
            src_attr_cands = ("n_a", "src_grid_size")
            tgt_attr_cands = ("n_b", "dst_grid_size")
            src_lat_name, src_lon_name = "yc_a", "xc_a"
            tgt_lat_name, tgt_lon_name = "yc_b", "xc_b"
        else:
            row_var, col_var, w_var = ds["dst_address"], ds["src_address"], ds["remap_matrix"]
            if row_var.ndim != 1 or col_var.ndim != 1:
                raise ValueError(
                    f"SCRIP ('dst_address', 'src_address') must be 1D, got {row_var.shape}, {col_var.shape}"
                )
            if w_var.ndim == 2 and w_var.shape[1] != 1:
                raise ValueError(
                    f"SCRIP remap_matrix with num_wgts={w_var.shape[1]} != 1 is not supported "
                    "as a scalar CSR weight matrix"
                )
            if w_var.ndim not in (1, 2):
                raise ValueError(
                    f"SCRIP remap_matrix must be 1D or 2D (num_links, 1), got shape {w_var.shape}"
                )
            row_var_name, col_var_name = "dst_address", "src_address"
            src_dim_name, tgt_dim_name = "src_grid_size", "dst_grid_size"
            src_var_cands = (
                "src_grid_center_lat",
                "src_grid_center_lon",
                "src_grid_area",
                "src_grid_frac",
                "src_grid_imask",
            )
            tgt_var_cands = (
                "dst_grid_center_lat",
                "dst_grid_center_lon",
                "dst_grid_area",
                "dst_grid_frac",
                "dst_grid_imask",
            )
            src_attr_cands = ("src_grid_size", "n_a")
            tgt_attr_cands = ("dst_grid_size", "n_b")
            src_lat_name, src_lon_name = "src_grid_center_lat", "src_grid_center_lon"
            tgt_lat_name, tgt_lon_name = "dst_grid_center_lat", "dst_grid_center_lon"

        parsed_src, n_src = _resolve_side_size(
            ds,
            role="source",
            explicit_grid=source_grid,
            dim_name=src_dim_name,
            var_candidates=src_var_cands,
            dims_var_name="src_grid_dims",
            attr_candidates=src_attr_cands,
        )
        parsed_tgt, n_tgt = _resolve_side_size(
            ds,
            role="target",
            explicit_grid=target_grid,
            dim_name=tgt_dim_name,
            var_candidates=tgt_var_cands,
            dims_var_name="dst_grid_dims",
            attr_candidates=tgt_attr_cands,
        )

        n_links = int(row_var.size)
        if int(col_var.size) != n_links or int(w_var.shape[0]) != n_links:
            raise ValueError(
                f"sparse weight link lengths do not match: row={n_links}, col={col_var.size}, w={w_var.shape[0]}"
            )
        eff_link_chunk = _resolve_coo_stream_chunk_links(
            n_links,
            n_tgt,
            budget=budget,
            link_chunk_size=link_chunk_size,
        )
        with scoped_threads(budget.num_threads if budget is not None else None):
            if n_links > 0 and eff_link_chunk < n_links:
                row_ptr, col_idx, weights = _stream_coo_1based_to_csr(
                    row_var,
                    col_var,
                    w_var,
                    fmt=fmt,
                    row_var_name=row_var_name,
                    col_var_name=col_var_name,
                    n_links=n_links,
                    n_tgt=n_tgt,
                    n_src=n_src,
                    chunk_links=eff_link_chunk,
                )
            else:
                # Single-shot native Rust COO -> CSR for small/unconstrained files.
                row_1 = _coerce_int_index_array(row_var, name=row_var_name)
                col_1 = _coerce_int_index_array(col_var, name=col_var_name)
                w_1d = (
                    np.asarray(w_var.values)
                    if fmt == "esmf"
                    else _extract_scrip_weights_1d(w_var.values)
                )
                row_ptr, col_idx, weights, _ = coo_fn(row_1, col_1, w_1d, n_tgt, n_src)
                del row_1, col_1, w_1d
        del row_var, col_var, w_var

        aux = _extract_aux_metadata(ds, n_src=n_src, n_tgt=n_tgt)
        if parsed_src is None:
            parsed_src = _infer_grid_from_weights_ds(
                ds,
                role="source",
                n_pts=n_src,
                lat_name=src_lat_name,
                lon_name=src_lon_name,
                dims_var_name="src_grid_dims",
                area_arr=aux.get("area_a"),
            )
        if parsed_tgt is None:
            parsed_tgt = _infer_grid_from_weights_ds(
                ds,
                role="target",
                n_pts=n_tgt,
                lat_name=tgt_lat_name,
                lon_name=tgt_lon_name,
                dims_var_name="dst_grid_dims",
                area_arr=aux.get("area_b"),
            )

        raw_map_method = ds.attrs.get("map_method", ds.attrs.get("regrid_method"))
        inferred_method = (
            str(method) if method is not None else _normalize_map_method(raw_map_method, fallback=fmt)
        )
        resolved_nl = resolve_optional_nonlinear_policy(
            nonlinear=nonlinear,
            missing_policy=missing_policy,
            allow_spectral_default=True,
        )
        eff_mp = resolved_nl if resolved_nl is not None else str(missing_policy or "error")
    finally:
        if should_close:
            ds.close()

    loaded = LoadedFpwWeights(
        path=Path(f"<{fmt}>"),
        source_grid=parsed_src,
        target_grid=parsed_tgt,
        method=inferred_method,
        method_kwargs={},
        polar_mode="legacy",
        missing_policy=eff_mp,
        nonlinear=resolved_nl,
        n_src=n_src,
        n_tgt=n_tgt,
        nnz=int(col_idx.size),
        row_ptr=np.asarray(row_ptr, dtype=np.uint64),
        col_idx=np.asarray(col_idx, dtype=np.uint32),
        weights=np.asarray(weights, dtype=np.float64),
        mmap_enabled=False,
        weight_metadata=aux,
    )

    obj = Regridder.__new__(Regridder)
    obj.source_grid = parsed_src
    obj.target_grid = parsed_tgt
    obj.ntrunc = None
    obj.chunk_size = chunk_size
    obj.method = inferred_method
    obj.polar_mode = "legacy"
    obj.missing_value = None
    obj.method_kwargs = {}
    obj._fpw = loaded
    obj._weight_metadata = aux
    obj._vec_coord_cache = None
    obj._vec_rot_cache = {}
    obj.nonlinear = resolved_nl
    obj.missing_policy = eff_mp
    return obj


def _grid_dims_array(grid: Any) -> np.ndarray:
    shape = _horizontal_shape(grid)
    if len(shape) == 2:
        return np.asarray([int(shape[1]), int(shape[0])], dtype=np.int32)
    return np.asarray([int(np.prod(shape))], dtype=np.int32)


def _grid_coords_1d(
    grid: Any,
    *,
    units: str,
) -> tuple[np.ndarray, np.ndarray]:
    from .regridder import _target_latlon_rad_1d

    lats_rad, lons_rad = _target_latlon_rad_1d(grid)
    u_norm = str(units).strip().lower()
    if u_norm in {"rad", "radian", "radians"}:
        return (
            np.ascontiguousarray(lats_rad, dtype=np.float64),
            np.ascontiguousarray(lons_rad, dtype=np.float64),
        )
    if u_norm in {"deg", "degree", "degrees"}:
        return (
            np.ascontiguousarray(np.rad2deg(lats_rad), dtype=np.float64),
            np.ascontiguousarray(np.rad2deg(lons_rad), dtype=np.float64),
        )
    raise ValueError(f"unsupported units {units!r}; expected 'degrees' or 'radians'")


def _write_netcdf_dataset(
    ds: xr.Dataset,
    path: str | os.PathLike[str],
    *,
    engine: str | None = None,
) -> Path:
    chosen_engine = _pick_netcdf_engine(engine)
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(f".{dest.name}.{os.getpid()}.tmp")
    try:
        ds.to_netcdf(tmp, engine=chosen_engine)
        os.replace(tmp, dest)
    except BaseException:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise
    return dest


def _grid_cell_areas_1d(grid: Any) -> np.ndarray | None:
    if isinstance(grid, CubedSphereGrid) or hasattr(grid, "cell_areas_sr"):
        sr_attr = getattr(grid, "cell_areas_sr", None)
        if sr_attr is not None:
            raw = sr_attr() if callable(sr_attr) else sr_attr
            if raw is not None:
                return np.ascontiguousarray(np.asarray(raw, dtype=np.float64).reshape(-1))
    areas_attr = getattr(grid, "cell_areas", None)
    if areas_attr is not None:
        raw = areas_attr() if callable(areas_attr) else areas_attr
        if raw is not None:
            return np.ascontiguousarray(np.asarray(raw, dtype=np.float64).reshape(-1))
    return None


def _collect_export_aux(regridder: Any, *, n_src: int, n_tgt: int) -> dict[str, np.ndarray]:
    meta = getattr(regridder, "_weight_metadata", None) or {}
    out: dict[str, np.ndarray] = {}
    for canonical, _, _, dtype in _AUX_FIELDS:
        if canonical in meta and meta[canonical] is not None:
            arr = np.ascontiguousarray(np.asarray(meta[canonical], dtype=dtype).reshape(-1))
            expected = n_src if canonical.endswith("_a") else n_tgt
            if arr.size == expected:
                out[canonical] = arr
    for canonical, grid, expected_n in (
        ("area_a", regridder.source_grid, n_src),
        ("area_b", regridder.target_grid, n_tgt),
    ):
        if canonical not in out:
            area_arr = _grid_cell_areas_1d(grid)
            if area_arr is not None and area_arr.size == expected_n:
                out[canonical] = area_arr
    return out


def export_esmf_weights(
    regridder: Any,
    path: str | os.PathLike[str] | None = None,
    *,
    include_coords: bool = True,
    units: str = "degrees",
    engine: str | None = None,
) -> xr.Dataset | Path:
    """Export a ``Regridder`` sparse weight matrix to an ESMF ``xarray.Dataset`` or NetCDF file."""
    row_ptr, col_idx, weights, (n_tgt, n_src) = regridder.to_csr_buffers()
    index_dtype = "int32" if (n_tgt <= 2**31 - 1 and n_src <= 2**31 - 1) else "int64"
    row_1, col_1 = _load_interop_rs("csr_to_coo_1based")(
        row_ptr, col_idx, n_src, index_dtype=index_dtype
    )

    xr = import_xarray()
    data_vars: dict[str, Any] = {
        "row": ("n_s", np.asarray(row_1), {"long_name": "destination grid cell indices (1-based)"}),
        "col": ("n_s", np.asarray(col_1), {"long_name": "source grid cell indices (1-based)"}),
        "S": (
            "n_s",
            np.ascontiguousarray(weights, dtype=np.float64),
            {"long_name": "interpolation weights"},
        ),
        "src_grid_dims": ("src_grid_rank", _grid_dims_array(regridder.source_grid)),
        "dst_grid_dims": ("dst_grid_rank", _grid_dims_array(regridder.target_grid)),
    }

    if include_coords:
        u_norm = "radians" if str(units).strip().lower().startswith("rad") else "degrees"
        src_lat, src_lon = _grid_coords_1d(regridder.source_grid, units=units)
        tgt_lat, tgt_lon = _grid_coords_1d(regridder.target_grid, units=units)
        data_vars["yc_a"] = ("n_a", src_lat, {"units": u_norm})
        data_vars["xc_a"] = ("n_a", src_lon, {"units": u_norm})
        data_vars["yc_b"] = ("n_b", tgt_lat, {"units": u_norm})
        data_vars["xc_b"] = ("n_b", tgt_lon, {"units": u_norm})

    aux = _collect_export_aux(regridder, n_src=n_src, n_tgt=n_tgt)
    for canonical, esmf_name, _, _ in _AUX_FIELDS:
        if canonical in aux:
            dim = "n_a" if canonical.endswith("_a") else "n_b"
            data_vars[esmf_name] = (dim, aux[canonical])

    attrs: dict[str, Any] = {
        "title": "ESMF sparse regridding weights (fullpos)",
        "conventions": "ESMF",
        "map_method": _esmf_method_label(regridder.method),
        "source_grid": _grid_kind_label(regridder.source_grid),
        "dest_grid": _grid_kind_label(regridder.target_grid),
        "n_a": int(n_src),
        "n_b": int(n_tgt),
    }
    ds = xr.Dataset(data_vars=data_vars, attrs=attrs)
    if path is None:
        return ds
    return _write_netcdf_dataset(ds, path, engine=engine)


def export_scrip_weights(
    regridder: Any,
    path: str | os.PathLike[str] | None = None,
    *,
    include_coords: bool = True,
    units: str = "radians",
    engine: str | None = None,
) -> xr.Dataset | Path:
    """Export a ``Regridder`` sparse weight matrix to a SCRIP/CDO ``xarray.Dataset`` or NetCDF file."""
    row_ptr, col_idx, weights, (n_tgt, n_src) = regridder.to_csr_buffers()
    index_dtype = "int32" if (n_tgt <= 2**31 - 1 and n_src <= 2**31 - 1) else "int64"
    row_1, col_1 = _load_interop_rs("csr_to_coo_1based")(
        row_ptr, col_idx, n_src, index_dtype=index_dtype
    )

    xr = import_xarray()
    w_col = np.ascontiguousarray(weights, dtype=np.float64).reshape((-1, 1))
    data_vars: dict[str, Any] = {
        "src_address": ("num_links", np.asarray(col_1)),
        "dst_address": ("num_links", np.asarray(row_1)),
        "remap_matrix": (("num_links", "num_wgts"), w_col),
        "src_grid_dims": ("src_grid_rank", _grid_dims_array(regridder.source_grid)),
        "dst_grid_dims": ("dst_grid_rank", _grid_dims_array(regridder.target_grid)),
    }

    if include_coords:
        u_norm = "radians" if str(units).strip().lower().startswith("rad") else "degrees"
        src_lat, src_lon = _grid_coords_1d(regridder.source_grid, units=units)
        tgt_lat, tgt_lon = _grid_coords_1d(regridder.target_grid, units=units)
        data_vars["src_grid_center_lat"] = ("src_grid_size", src_lat, {"units": u_norm})
        data_vars["src_grid_center_lon"] = ("src_grid_size", src_lon, {"units": u_norm})
        data_vars["dst_grid_center_lat"] = ("dst_grid_size", tgt_lat, {"units": u_norm})
        data_vars["dst_grid_center_lon"] = ("dst_grid_size", tgt_lon, {"units": u_norm})

    aux = _collect_export_aux(regridder, n_src=n_src, n_tgt=n_tgt)
    for canonical, _, scrip_name, _ in _AUX_FIELDS:
        if canonical in aux:
            dim = "src_grid_size" if canonical.endswith("_a") else "dst_grid_size"
            data_vars[scrip_name] = (dim, aux[canonical])

    attrs: dict[str, Any] = {
        "title": "SCRIP remapping weights (fullpos)",
        "conventions": "SCRIP",
        "normalization": "fracarea" if regridder.method == "conservative" else "none",
        "map_method": _scrip_method_label(regridder.method),
        "source_grid": _grid_kind_label(regridder.source_grid),
        "dest_grid": _grid_kind_label(regridder.target_grid),
        "src_grid_size": int(n_src),
        "dst_grid_size": int(n_tgt),
    }
    ds = xr.Dataset(data_vars=data_vars, attrs=attrs)
    if path is None:
        return ds
    return _write_netcdf_dataset(ds, path, engine=engine)


def load_esmf_weights(
    source: str | os.PathLike[str] | xr.Dataset,
    *,
    source_grid=None,
    target_grid=None,
    nonlinear: str | None = None,
    missing_policy: str | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    method: str | None = None,
    budget: ResourceBudget | None = None,
    link_chunk_size: int | None = None,
) -> Any:
    """Load a :class:`~fullpos.Regridder` from an ESMF or SCRIP/CDO weight file or Dataset."""
    return _build_regridder_from_sparse_ds(
        source,
        source_grid=source_grid,
        target_grid=target_grid,
        nonlinear=nonlinear,
        missing_policy=missing_policy,
        chunk_size=chunk_size,
        method=method,
        budget=budget,
        link_chunk_size=link_chunk_size,
    )


def load_scrip_weights(
    source: str | os.PathLike[str] | xr.Dataset,
    *,
    source_grid=None,
    target_grid=None,
    nonlinear: str | None = None,
    missing_policy: str | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    method: str | None = None,
    budget: ResourceBudget | None = None,
    link_chunk_size: int | None = None,
) -> Any:
    """Load a :class:`~fullpos.Regridder` from a SCRIP/CDO or ESMF weight file or Dataset."""
    return _build_regridder_from_sparse_ds(
        source,
        source_grid=source_grid,
        target_grid=target_grid,
        nonlinear=nonlinear,
        missing_policy=missing_policy,
        chunk_size=chunk_size,
        method=method,
        budget=budget,
        link_chunk_size=link_chunk_size,
    )


def save_esmf_weights(
    regridder: Any,
    path: str | os.PathLike[str] | None = None,
    *,
    include_coords: bool = True,
    units: str = "degrees",
    engine: str | None = None,
) -> xr.Dataset | Path:
    """Export a :class:`~fullpos.Regridder` to an ESMF ``xarray.Dataset`` or NetCDF file."""
    return export_esmf_weights(
        regridder,
        path,
        include_coords=include_coords,
        units=units,
        engine=engine,
    )


def save_scrip_weights(
    regridder: Any,
    path: str | os.PathLike[str] | None = None,
    *,
    include_coords: bool = True,
    units: str = "radians",
    engine: str | None = None,
) -> xr.Dataset | Path:
    """Export a :class:`~fullpos.Regridder` to a SCRIP/CDO ``xarray.Dataset`` or NetCDF file."""
    return export_scrip_weights(
        regridder,
        path,
        include_coords=include_coords,
        units=units,
        engine=engine,
    )


__all__ = [
    "export_esmf_weights",
    "export_scrip_weights",
    "load_esmf_weights",
    "load_scrip_weights",
    "save_esmf_weights",
    "save_scrip_weights",
]
