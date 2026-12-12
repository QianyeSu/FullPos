"""High-level ECMWF MIR 1.30.2 unstructured & curvilinear interpolation helpers.

Exposes zero-copy native ``float32``/``float64`` NumPy and ``xarray`` wrappers for all
four MIR Pure-Rust engines:

- :func:`knn_interpolate` — ``MIR`` ``KNearest`` (6 pickers, 11 distance weightings,
  coastal LSM weight adjustment & ``nearest_lsm``, 4 missing-value policies).
- :func:`restructure_interpolate` — ``MIR#102`` ``Restructure`` inverse nearest-target
  scatter for sparse observations and satellite swaths.
- :func:`voronoi_interpolate` — ``MIR`` ``VoronoiMethod`` & ``VoronoiStatistics``
  (weighted/unweighted cell aggregation + all 13 statistical reductions).
- :func:`fe_interpolate` & :func:`fe_longest_diagonal` — ``MIR`` ``FiniteElement``
  unstructured triangle/quad/mixed meshes and curvilinear 2D ocean (``ORCA``/NEMO) grids.

Every function supports structured grids (``GaussianGrid``, ``RegularLatLonGrid``,
``HealpixGrid``, ``ProjectedGrid``), :class:`~fullpos.grids.UnstructuredGrid`,
:class:`~fullpos.grids.CurvilinearGrid`, and explicit ``(lats, lons)`` coordinate arrays
seamlessly.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, overload

import numpy as np

from .._grid_utils import (
    _leading_coords,
    _referenced_grid_mapping_names,
    _resolve_input_horiz_shape,
    _strip_grid_mapping_coords,
    is_grid_mapping_coord,
)
from .._resource_budget import _validate_chunk_size_arg
from .._xarray_compat import (
    import_xarray,
    is_dataarray,
    is_dask_array,
    is_dask_xarray,
    is_dataset,
)
from ..grids import (
    CubedSphereGrid,
    CurvilinearGrid,
    GaussianGrid,
    ProjectedGrid,
    RegularLatLonGrid,
    UnstructuredGrid,
    is_cubed_sphere_grid,
    is_curvilinear_grid,
    is_projected_grid,
    is_unstructured_grid,
    parse_grid,
)
from ..metadata import (
    append_history,
    clear_grid_grib_attrs,
    format_regrid_history,
    infer_source_grid,
    preserve_source_grid_attrs,
    update_target_grid_attrs,
)
from ._grid_utils import (
    _extract_da_horiz_dims,
    _grid_horiz_shape,
    _grid_latlon_rad_1d,
    _move_horiz_to_end,
    _prepare_horiz_aux_or_mask,
    _prepare_horiz_batch_mask as _prepare_src_mask,
    _restore_horiz_axes,
    _target_horiz_coords,
)
from ._policy import normalize_nonlinear_policy
from .conservative import (
    ChunkSizeSpec,
    _apply_lazy_da_named_chunks,
    _execute_da_chunks_or_slabs,
    _load_native_fn,
    _run_horiz_lazy_array,
    _run_horiz_slabbed_moved,
    _slice_box_mask,
)


def _resolve_unstructured_policy(
    *,
    missing_mode: str,
    missing_policy: str | None,
    nonlinear: str | None,
    default_mode: str = "missing_if_heaviest",
) -> str:
    if nonlinear is not None or missing_policy is not None:
        policy = normalize_nonlinear_policy(nonlinear=nonlinear, missing_policy=missing_policy)
        if missing_mode != default_mode:
            norm_mm = normalize_nonlinear_policy(missing_mode)
            if norm_mm != policy:
                raise ValueError(
                    f"conflicting missing_mode={missing_mode!r} and "
                    f"nonlinear/missing_policy={policy!r}"
                )
        return policy
    return normalize_nonlinear_policy(missing_mode)


if TYPE_CHECKING:
    import xarray as xr


UNSTRUCTURED_METHOD_ALIASES: dict[str, str] = {
    "knn": "knn",
    "k_nearest": "knn",
    "knearest": "knn",
    "nearest_lsm": "nearest_lsm",
    "nearest_lsm_lowest_index": "nearest_lsm_lowest_index",
    "nearest_lsm_with_lowest_index": "nearest_lsm_lowest_index",
    "voronoi": "voronoi",
    "voronoi_method": "voronoi",
    "voronoi_stats": "voronoi",
    "voronoi_statistics": "voronoi",
    "fe": "fe",
    "finite_element": "fe",
    "finite_elements": "fe",
    "restructure": "restructure",
}


def is_unstructured_method(method: object) -> bool:
    """Return ``True`` when ``method`` names a MIR unstructured/curvilinear engine."""
    key = str(method).strip().lower().replace("-", "_")
    return key in UNSTRUCTURED_METHOD_ALIASES


def resolve_unstructured_dispatch(
    source_grid: Any,
    method: str,
    method_kwargs: dict[str, Any] | None = None,
) -> tuple[str, dict[str, Any]] | None:
    """Resolve ``(effective_method, effective_kwargs)`` if ``method``/``source_grid`` targets MIR unstructured."""
    normalized = str(method).strip().lower().replace("-", "_")
    kw = dict(method_kwargs or {})
    if is_unstructured_method(normalized):
        return str(method), kw
    if source_grid is not None and (
        is_unstructured_grid(source_grid)
        or is_curvilinear_grid(source_grid)
        or is_projected_grid(source_grid)
        or is_cubed_sphere_grid(source_grid)
    ):
        if normalized in {"linear", "bilinear"} and (
            is_curvilinear_grid(source_grid)
            or is_projected_grid(source_grid)
            or is_cubed_sphere_grid(source_grid)
            or (isinstance(source_grid, UnstructuredGrid) and source_grid.has_connectivity)
        ):
            return "fe", kw
        if normalized in {"nearest", "nearest_neighbour", "nearest_neighbor"}:
            kw.setdefault("pick", "nearest_lowest_index")
            kw.setdefault("weighting", "nearest_neighbour")
            return "knn", kw
        raise ValueError(
            f"unstructured/curvilinear/projected source_grid does not support method={method!r}; "
            "use 'knn', 'nearest', 'nearest_lsm', 'voronoi', 'fe', 'finite_element', or 'restructure'"
        )
    return None


def _canonical_unstructured_method(method: object) -> str:
    key = str(method).strip().lower().replace("-", "_")
    if key not in UNSTRUCTURED_METHOD_ALIASES:
        raise ValueError(
            f"unknown unstructured interpolation method {method!r}; expected one of "
            "'knn', 'nearest_lsm', 'voronoi', 'fe', 'finite_element', or 'restructure'"
        )
    return UNSTRUCTURED_METHOD_ALIASES[key]


def _infer_coords_from_dataarray(
    da: xr.DataArray,
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], tuple[int, ...]] | None:
    """Infer horizontal ``(lats_deg, lons_deg, hdims, shape)`` from DataArray coordinates."""
    lat_name = "latitude" if "latitude" in da.coords else ("lat" if "lat" in da.coords else None)
    lon_name = "longitude" if "longitude" in da.coords else ("lon" if "lon" in da.coords else None)
    if lat_name is None or lon_name is None:
        return None
    lat_c = da.coords[lat_name]
    lon_c = da.coords[lon_name]
    if lat_c.ndim == 1 and lon_c.ndim == 1:
        if lat_c.dims == lon_c.dims and lat_c.dims[0] in da.dims:
            hdim = lat_c.dims[0]
            lats = np.asarray(lat_c.values, dtype=np.float64)
            lons = np.asarray(lon_c.values, dtype=np.float64)
            return lats, lons, (hdim,), (int(lats.size),)
        if (
            lat_c.dims != lon_c.dims
            and lat_c.dims[0] in da.dims
            and lon_c.dims[0] in da.dims
        ):
            la, lo = np.meshgrid(
                np.asarray(lat_c.values, dtype=np.float64),
                np.asarray(lon_c.values, dtype=np.float64),
                indexing="ij",
            )
            return la, lo, (lat_c.dims[0], lon_c.dims[0]), tuple(la.shape)
    if (
        lat_c.ndim == 2
        and lon_c.ndim == 2
        and lat_c.dims == lon_c.dims
        and set(lat_c.dims).issubset(set(da.dims))
    ):
        lats = np.asarray(lat_c.values, dtype=np.float64)
        lons = np.asarray(lon_c.values, dtype=np.float64)
        return lats, lons, tuple(lat_c.dims), tuple(lats.shape)
    return None


def _resolve_source_geometry(
    obj,
    *,
    source_grid,
    source_lats,
    source_lons,
) -> dict[str, object]:
    if source_grid is not None and (source_lats is not None or source_lons is not None):
        raise ValueError("pass either source_grid or source_lats/source_lons, not both")
    if (source_lats is None) != (source_lons is None):
        raise ValueError("source_lats and source_lons must both be provided together")

    if source_grid is not None:
        parsed = parse_grid(source_grid)
        lats_rad, lons_rad = _grid_latlon_rad_1d(parsed)
        shape = _grid_horiz_shape(parsed)
        valid_idx = None
        if isinstance(parsed, ProjectedGrid) and parsed.projection == "space_view":
            disk_mask = np.isfinite(lats_rad) & np.isfinite(lons_rad)
            if not bool(disk_mask.all()):
                valid_idx = np.flatnonzero(disk_mask)
                lats_rad = np.where(disk_mask, lats_rad, 0.0)
                lons_rad = np.where(disk_mask, lons_rad, 0.0)
        return {
            "grid": parsed,
            "shape": shape,
            "npoints": int(np.prod(shape)),
            "lats_rad": lats_rad,
            "lons_rad": lons_rad,
            "valid_idx": valid_idx,
            "da_hdims": None,
        }

    if source_lats is not None and source_lons is not None:
        lats_arr = np.asarray(source_lats, dtype=np.float64)
        lons_arr = np.asarray(source_lons, dtype=np.float64)
        if lats_arr.shape != lons_arr.shape:
            raise ValueError(
                f"source_lats shape {lats_arr.shape} must match source_lons shape {lons_arr.shape}"
            )
        if lats_arr.ndim == 0 or lats_arr.size == 0:
            raise ValueError("source_lats and source_lons must be non-empty >=1D arrays")
        return {
            "grid": None,
            "shape": tuple(lats_arr.shape),
            "npoints": int(lats_arr.size),
            "lats_rad": np.ascontiguousarray(np.deg2rad(lats_arr).reshape(-1), dtype=np.float64),
            "lons_rad": np.ascontiguousarray(np.deg2rad(lons_arr).reshape(-1), dtype=np.float64),
            "valid_idx": None,
            "da_hdims": None,
        }

    if is_dataarray(obj):
        try:
            inferred = parse_grid(infer_source_grid(obj))
        except ValueError:
            inferred = None
        if inferred is not None:
            lats_rad, lons_rad = _grid_latlon_rad_1d(inferred)
            shape = _grid_horiz_shape(inferred)
            valid_idx = None
            if isinstance(inferred, ProjectedGrid) and inferred.projection == "space_view":
                disk_mask = np.isfinite(lats_rad) & np.isfinite(lons_rad)
                if not bool(disk_mask.all()):
                    valid_idx = np.flatnonzero(disk_mask)
                    lats_rad = np.where(disk_mask, lats_rad, 0.0)
                    lons_rad = np.where(disk_mask, lons_rad, 0.0)
            return {
                "grid": inferred,
                "shape": shape,
                "npoints": int(np.prod(shape)),
                "lats_rad": lats_rad,
                "lons_rad": lons_rad,
                "valid_idx": valid_idx,
                "da_hdims": None,
            }
        coord_info = _infer_coords_from_dataarray(obj)
        if coord_info is not None:
            lats_deg, lons_deg, hdims, shape = coord_info
            return {
                "grid": None,
                "shape": shape,
                "npoints": int(np.prod(shape)),
                "lats_rad": np.ascontiguousarray(
                    np.deg2rad(lats_deg).reshape(-1), dtype=np.float64
                ),
                "lons_rad": np.ascontiguousarray(
                    np.deg2rad(lons_deg).reshape(-1), dtype=np.float64
                ),
                "valid_idx": None,
                "da_hdims": hdims,
            }

    raise ValueError(
        "source_grid or (source_lats, source_lons) is required when source coordinates cannot be inferred"
    )


def _resolve_target_geometry(
    *,
    target_grid,
    target_lats,
    target_lons,
) -> dict[str, object]:
    if target_grid is not None and (target_lats is not None or target_lons is not None):
        raise ValueError("pass either target_grid or target_lats/target_lons, not both")
    if target_grid is None and (target_lats is None or target_lons is None):
        raise ValueError("either target_grid or both target_lats and target_lons are required")
    if target_grid is not None:
        parsed = parse_grid(target_grid)
        lats_rad, lons_rad = _grid_latlon_rad_1d(parsed)
        shape = _grid_horiz_shape(parsed)
        disk_mask = None
        if isinstance(parsed, ProjectedGrid) and parsed.projection == "space_view":
            valid = np.isfinite(lats_rad) & np.isfinite(lons_rad)
            if not bool(valid.all()):
                disk_mask = valid.reshape(shape)
                lats_rad = np.where(valid, lats_rad, 0.0)
                lons_rad = np.where(valid, lons_rad, 0.0)
        return {
            "grid": parsed,
            "shape": shape,
            "npoints": int(np.prod(shape)),
            "lats_rad": lats_rad,
            "lons_rad": lons_rad,
            "lats_deg": None,
            "lons_deg": None,
            "disk_mask": disk_mask,
        }
    lats_arr = np.asarray(target_lats, dtype=np.float64)
    lons_arr = np.asarray(target_lons, dtype=np.float64)
    if lats_arr.shape != lons_arr.shape:
        raise ValueError(
            f"target_lats shape {lats_arr.shape} must match target_lons shape {lons_arr.shape}"
        )
    if lats_arr.ndim == 0 or lats_arr.size == 0:
        raise ValueError("target_lats and target_lons must be non-empty >=1D arrays")
    return {
        "grid": None,
        "shape": tuple(lats_arr.shape),
        "npoints": int(lats_arr.size),
        "lats_rad": np.ascontiguousarray(np.deg2rad(lats_arr).reshape(-1), dtype=np.float64),
        "lons_rad": np.ascontiguousarray(np.deg2rad(lons_arr).reshape(-1), dtype=np.float64),
        "lats_deg": lats_arr,
        "lons_deg": lons_arr,
    }


def _prepare_bool_1d_lsm(
    raw,
    *,
    expected_shape: tuple[int, ...],
    npoints: int,
    name: str,
) -> np.ndarray | None:
    """Prepare a 1D C-contiguous boolean LSM vector (zero-copy when already bool)."""
    return _prepare_horiz_aux_or_mask(
        raw,
        expected_shape=expected_shape,
        npoints=npoints,
        name=name,
        dtype=bool,
        threshold_float=True,
    )


def _prepare_1d_f64_weights(
    raw,
    *,
    expected_shape: tuple[int, ...],
    npoints: int,
    name: str,
) -> np.ndarray | None:
    return _prepare_horiz_aux_or_mask(
        raw,
        expected_shape=expected_shape,
        npoints=npoints,
        name=name,
        dtype=np.float64,
    )


def _wrap_da_output(
    out_arr: np.ndarray,
    source_da: xr.DataArray,
    leading_dims: list[str],
    source_grid,
    tgt: dict[str, object],
    *,
    method: str,
    keep_attrs: bool,
) -> xr.DataArray:
    coords = _leading_coords(source_da, leading_dims)
    attrs = dict(source_da.attrs) if keep_attrs else {}
    if isinstance(source_grid, GaussianGrid):
        attrs = preserve_source_grid_attrs(attrs, source_grid)

    target_grid: Any = tgt["grid"]
    if target_grid is not None:
        hdims, hcoords = _target_horiz_coords(target_grid)
        dims = tuple(leading_dims) + hdims
        coords.update(hcoords)
        attrs = update_target_grid_attrs(attrs, target_grid)
        if isinstance(target_grid, (UnstructuredGrid, CurvilinearGrid)):
            target_label: Any = target_grid.canonical_name
        elif isinstance(target_grid, (CubedSphereGrid, ProjectedGrid)):
            target_label = target_grid.display_name
        else:
            target_label = target_grid
    else:
        lats_deg = tgt["lats_deg"]
        lons_deg = tgt["lons_deg"]
        assert isinstance(lats_deg, np.ndarray) and isinstance(lons_deg, np.ndarray)
        if lats_deg.ndim == 1:
            tgt_dims: tuple[str, ...] = ("points",)
        elif lats_deg.ndim == 2:
            tgt_dims = ("target_y", "target_x")
        else:
            tgt_dims = tuple(f"target_{i}" for i in range(lats_deg.ndim))
        dims = tuple(leading_dims) + tgt_dims
        coords["latitude"] = (tgt_dims, lats_deg)
        coords["longitude"] = (tgt_dims, lons_deg)
        attrs = clear_grid_grib_attrs(attrs)
        target_label = f"points({lats_deg.size})"

    attrs["fullpos_regrid_method"] = method
    attrs = append_history(
        attrs,
        format_regrid_history(
            source_grid=source_grid if source_grid is not None else "coordinates",
            target_grid=target_label,
            method=method,
            chunk_size=None,
        ),
    )
    xr = import_xarray()
    return xr.DataArray(out_arr, dims=dims, coords=coords, name=source_da.name, attrs=attrs)


def _run_dataset_loop(
    ds: xr.Dataset,
    *,
    variables,
    skip_non_horizontal: bool,
    keep_attrs: bool,
    source_grid,
    source_lats,
    source_lons,
    per_var_fn,
) -> xr.Dataset:
    xr = import_xarray()
    selected = list(ds.data_vars) if variables is None else [str(v) for v in variables]
    missing = [name for name in selected if name not in ds.data_vars]
    if missing:
        raise KeyError(f"variables not found in dataset: {missing}")
    out = xr.Dataset(attrs=clear_grid_grib_attrs(ds.attrs) if keep_attrs else {})
    shared_src: dict[str, object] | None = None
    if source_grid is not None or source_lats is not None or source_lons is not None:
        shared_src = _resolve_source_geometry(
            None,
            source_grid=source_grid,
            source_lats=source_lats,
            source_lons=source_lons,
        )
    for name in selected:
        da = ds[name]
        try:
            src_info = (
                shared_src
                if shared_src is not None
                else _resolve_source_geometry(
                    da,
                    source_grid=source_grid,
                    source_lats=source_lats,
                    source_lons=source_lons,
                )
            )
            if src_info["da_hdims"] is None:
                hdims, leading_dims = _extract_da_horiz_dims(
                    da,
                    grid=src_info["grid"],
                    expected_shape=src_info["shape"],  # type: ignore[arg-type]
                )
            else:
                hdims = src_info["da_hdims"]  # type: ignore[assignment]
                leading_dims = [str(d) for d in da.dims if d not in hdims]
        except ValueError:
            if variables is None and skip_non_horizontal:
                continue
            raise
        out[name] = per_var_fn(da, src_info, hdims, leading_dims)
    if variables is None and skip_non_horizontal:
        ds_refs = _referenced_grid_mapping_names(ds)
        for name, da in ds.data_vars.items():
            if name not in out.data_vars:
                if is_grid_mapping_coord(name, da, referenced_names=ds_refs):
                    continue
                out[name] = _strip_grid_mapping_coords(da, referenced_names=ds_refs)
    return out


def _mask_target_disk(
    out_arr: np.ndarray,
    leading_shape: tuple[int, ...],
    tgt: dict[str, object],
) -> np.ndarray:
    disk_mask = tgt.get("disk_mask")
    if disk_mask is None:
        return out_arr
    assert isinstance(disk_mask, np.ndarray)
    bmask = disk_mask.reshape((1,) * len(leading_shape) + disk_mask.shape)
    return np.where(bmask, out_arr, out_arr.dtype.type(np.nan))


def _subset_valid_source(
    src: dict[str, object],
    flat: np.ndarray,
    mask_arg: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    valid_idx: Any = src.get("valid_idx")
    s_lats: np.ndarray = src["lats_rad"]  # type: ignore[assignment]
    s_lons: np.ndarray = src["lons_rad"]  # type: ignore[assignment]
    if valid_idx is None:
        return s_lats, s_lons, flat, mask_arg, None
    idx = np.asarray(valid_idx)
    flat_sub = np.ascontiguousarray(flat[..., idx])
    mask_sub = None if mask_arg is None else np.ascontiguousarray(mask_arg[..., idx])
    return s_lats[idx], s_lons[idx], flat_sub, mask_sub, idx


def _execute_array_or_da(
    values,
    *,
    src: dict[str, object],
    tgt: dict[str, object],
    raw_mask,
    axis: int | tuple[int, ...],
    method_label: str,
    keep_attrs: bool,
    kernel_call,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    pre_hdims: tuple[tuple[str, ...], list[str]] | None = None,
):
    _validate_chunk_size_arg(chunk_size, 1)
    src_shape: tuple[int, ...] = src["shape"]  # type: ignore[assignment]
    tgt_shape: tuple[int, ...] = tgt["shape"]  # type: ignore[assignment]
    n_src: int = src["npoints"]  # type: ignore[assignment]

    def _run_unstructured_moved(
        moved: np.ndarray,
        leading_shape: tuple[int, ...],
        eff_src_shape: tuple[int, ...],
        mask_arg: np.ndarray | None,
    ) -> np.ndarray:
        work_dtype = np.dtype(np.float32) if moved.dtype == np.float32 else np.dtype(np.float64)
        out_arr = _run_horiz_slabbed_moved(
            moved,
            leading_shape=leading_shape,
            horiz_shape=eff_src_shape,
            tgt_shape=tgt_shape,
            work_dtype=work_dtype,
            chunk_size=chunk_size,
            num_threads=num_threads,
            operator_name=method_label,
            mask_arg=mask_arg,
            rust_self_chunked=True,
            run_slab=lambda flat_s, m_s: _mask_target_disk(
                np.asarray(kernel_call(flat_s, m_s)).reshape(
                    (() if flat_s.ndim == 1 else (flat_s.shape[0],)) + tgt_shape
                ),
                () if flat_s.ndim == 1 else (flat_s.shape[0],),
                tgt,
            ),
        )
        return out_arr

    if is_dataarray(values):
        if pre_hdims is not None:
            hdims, leading_dims = pre_hdims
        elif src["da_hdims"] is not None:
            hdims = src["da_hdims"]  # type: ignore[assignment]
            leading_dims = [str(d) for d in values.dims if d not in hdims]
        else:
            hdims, leading_dims = _extract_da_horiz_dims(
                values, grid=src["grid"], expected_shape=src_shape
            )
        eff_src_shape = tuple(int(values.sizes[d]) for d in hdims)
        target_dims = (*leading_dims, *hdims)
        transposed = values if values.dims == target_dims else values.transpose(*target_dims)
        leading_shape = transposed.shape[: len(leading_dims)]

        if is_dask_xarray(transposed):
            if is_dask_xarray(raw_mask) or is_dask_array(raw_mask):
                raise ValueError("Dask-backed src_mask is not supported; pass NumPy/eager mask")
            mask_arg = _prepare_src_mask(
                raw_mask,
                src_shape=eff_src_shape,
                leading_shape=leading_shape,
                n_src=n_src,
                da_dims=tuple(str(d) for d in values.dims),
                leading_dims=leading_dims,
                hdims=hdims,
            )
            aligned = _apply_lazy_da_named_chunks(transposed, leading_dims, hdims, chunks)
            aux_lead: tuple[Any, ...] = (
                (mask_arg.reshape((*leading_shape, *eff_src_shape)),)
                if (mask_arg is not None and mask_arg.ndim >= 2)
                else ()
            )

            def _lazy_unstr_block(blk: np.ndarray, *aux_blks: np.ndarray) -> np.ndarray:
                blk_lead = blk.shape[: blk.ndim - len(hdims)]
                blk_mask = (
                    aux_blks[0].reshape((-1, n_src)).astype(bool, copy=False)
                    if aux_blks
                    else mask_arg
                )
                return _run_unstructured_moved(blk, blk_lead, eff_src_shape, blk_mask)

            out_arr = _run_horiz_lazy_array(
                aligned.data,
                horiz_shape=eff_src_shape,
                tgt_shape=tgt_shape,
                axis=-1,
                chunk_size=chunk_size,
                num_threads=num_threads,
                aux_leading_arrays=aux_lead,
                run_block=_lazy_unstr_block,
            )
        else:
            mask_arg = _prepare_src_mask(
                raw_mask,
                src_shape=eff_src_shape,
                leading_shape=leading_shape,
                n_src=n_src,
                da_dims=tuple(str(d) for d in values.dims),
                leading_dims=leading_dims,
                hdims=hdims,
            )
            out_arr = _execute_da_chunks_or_slabs(
                transposed,
                leading_dims=leading_dims,
                hdims=hdims,
                tgt_shape=tgt_shape,
                chunks=chunks,
                chunk_size=chunk_size,
                num_threads=num_threads,
                operator_name=method_label,
                run_eager_slab=lambda sub_data, sub_lead, lead_slice: _run_unstructured_moved(
                    sub_data,
                    sub_lead,
                    eff_src_shape,
                    _slice_box_mask(mask_arg, leading_shape, lead_slice, n_src),
                ),
            )
        return _wrap_da_output(
            out_arr,
            values,
            leading_dims,
            src["grid"],
            tgt,
            method=method_label,
            keep_attrs=keep_attrs,
        )

    if is_dask_array(values):
        eff_src_shape = _resolve_input_horiz_shape(values.shape, src_shape, src["grid"], axis)
        mask_arg = _prepare_src_mask(
            raw_mask,
            src_shape=eff_src_shape,
            leading_shape=(),
            n_src=n_src,
            axis=axis,
        )
        return _run_horiz_lazy_array(
            values,
            horiz_shape=eff_src_shape,
            tgt_shape=tgt_shape,
            axis=axis,
            chunk_size=chunk_size,
            chunks=chunks,
            num_threads=num_threads,
            run_block=lambda blk: _run_unstructured_moved(
                blk, blk.shape[: blk.ndim - len(eff_src_shape)], eff_src_shape, mask_arg
            ),
        )

    arr = np.asarray(values)
    eff_src_shape = _resolve_input_horiz_shape(arr.shape, src_shape, src["grid"], axis)
    moved, leading_shape, orig_axes = _move_horiz_to_end(arr, eff_src_shape, axis)
    mask_arg = _prepare_src_mask(
        raw_mask,
        src_shape=eff_src_shape,
        leading_shape=leading_shape,
        n_src=n_src,
        axis=axis,
    )
    result = _run_unstructured_moved(moved, leading_shape, eff_src_shape, mask_arg)
    return _restore_horiz_axes(result, tgt_shape, orig_axes, len(eff_src_shape))


@overload
def knn_interpolate(
    values: xr.DataArray,
    *,
    source_grid: Any = None,
    target_grid: Any = None,
    source_lats: Any = None,
    source_lons: Any = None,
    target_lats: Any = None,
    target_lons: Any = None,
    pick: str = "n_closest",
    k: int = 4,
    radius_m: float | None = None,
    weighting: str = "inverse_distance",
    weight_radius_m: float | None = None,
    power: float | None = None,
    sigma_m: float | None = None,
    delta_m: float | None = None,
    src_lsm: Any = None,
    tgt_lsm: Any = None,
    lsm_adjustment: float = 0.2,
    src_mask: Any = None,
    source_mask: Any = None,
    missing_mode: str = "missing_if_heaviest",
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> xr.DataArray: ...


@overload
def knn_interpolate(
    values: xr.Dataset,
    *,
    source_grid: Any = None,
    target_grid: Any = None,
    source_lats: Any = None,
    source_lons: Any = None,
    target_lats: Any = None,
    target_lons: Any = None,
    pick: str = "n_closest",
    k: int = 4,
    radius_m: float | None = None,
    weighting: str = "inverse_distance",
    weight_radius_m: float | None = None,
    power: float | None = None,
    sigma_m: float | None = None,
    delta_m: float | None = None,
    src_lsm: Any = None,
    tgt_lsm: Any = None,
    lsm_adjustment: float = 0.2,
    src_mask: Any = None,
    source_mask: Any = None,
    missing_mode: str = "missing_if_heaviest",
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> xr.Dataset: ...


@overload
def knn_interpolate(
    values: np.ndarray[Any, Any],
    *,
    source_grid: Any = None,
    target_grid: Any = None,
    source_lats: Any = None,
    source_lons: Any = None,
    target_lats: Any = None,
    target_lons: Any = None,
    pick: str = "n_closest",
    k: int = 4,
    radius_m: float | None = None,
    weighting: str = "inverse_distance",
    weight_radius_m: float | None = None,
    power: float | None = None,
    sigma_m: float | None = None,
    delta_m: float | None = None,
    src_lsm: Any = None,
    tgt_lsm: Any = None,
    lsm_adjustment: float = 0.2,
    src_mask: Any = None,
    source_mask: Any = None,
    missing_mode: str = "missing_if_heaviest",
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> np.ndarray[Any, Any]: ...


def knn_interpolate(
    values,
    *,
    source_grid=None,
    target_grid=None,
    source_lats=None,
    source_lons=None,
    target_lats=None,
    target_lons=None,
    pick: str = "n_closest",
    k: int = 4,
    radius_m: float | None = None,
    weighting: str = "inverse_distance",
    weight_radius_m: float | None = None,
    power: float | None = None,
    sigma_m: float | None = None,
    delta_m: float | None = None,
    src_lsm=None,
    tgt_lsm=None,
    lsm_adjustment: float = 0.2,
    src_mask=None,
    source_mask=None,
    missing_mode: str = "missing_if_heaviest",
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables=None,
    skip_non_horizontal: bool = True,
):
    """ECMWF ``MIR 1.30.2`` K-Nearest Neighbors interpolation (native ``f32``/``f64``).

    Supports all 6 ``KnnPick`` modes (``"n_closest"``, ``"distance"``,
    ``"distance_and_n_closest"``, ``"distance_or_n_closest"``,
    ``"n_closest_or_nearest"``, ``"nearest_lowest_index"``), all 11
    ``DistanceWeighting`` schemes (including ``"inverse_distance"``,
    ``"inverse_distance_squared"``, ``"shepard"``/``"reciprocal"``, ``"gaussian"``,
    ``"cressman"``, ``"climate_filter"``, ``"no_weighting"``, ``"pseudo_laplace"``,
    ``"nearest_neighbour"``, ``"nearest_lsm"``, ``"nearest_lsm_lowest_index"``),
    coastal land-sea mask weighting (``src_lsm``/``tgt_lsm`` + ``lsm_adjustment``),
    and 1D/2D per-field ``src_mask`` with all 4 ``missing_mode`` policies.
    """
    if src_mask is not None and source_mask is not None:
        raise ValueError("pass either src_mask or source_mask, not both")
    _validate_chunk_size_arg(chunk_size, 1)
    raw_mask = src_mask if src_mask is not None else source_mask
    policy = _resolve_unstructured_policy(
        missing_mode=missing_mode,
        missing_policy=missing_policy,
        nonlinear=nonlinear,
        default_mode="missing_if_heaviest",
    )

    tgt = _resolve_target_geometry(
        target_grid=target_grid, target_lats=target_lats, target_lons=target_lons
    )
    t_lsm = _prepare_bool_1d_lsm(
        tgt_lsm,
        expected_shape=tgt["shape"],  # type: ignore[arg-type]
        npoints=tgt["npoints"],  # type: ignore[arg-type]
        name="tgt_lsm",
    )
    fn = _load_native_fn("knn_interpolate_batch")
    w_key = str(weighting).strip().lower().replace("-", "_")
    method_label = (
        "nearest_lsm"
        if w_key in {"nearest_lsm", "nearest_lsm_lowest_index", "nearest_lsm_with_lowest_index"}
        else "knn"
    )

    def _run_one_knn(obj, src_info, pre_hdims=None):
        s_lsm = _prepare_bool_1d_lsm(
            src_lsm,
            expected_shape=src_info["shape"],
            npoints=src_info["npoints"],
            name="src_lsm",
        )
        def _knn_kernel(flat, mask_arg):
            s_lats, s_lons, flat_s, mask_s, idx = _subset_valid_source(src_info, flat, mask_arg)
            eff_lsm = None if (s_lsm is None or idx is None) else s_lsm[idx]
            return fn(
                flat_s,
                s_lats,
                s_lons,
                tgt["lats_rad"],
                tgt["lons_rad"],
                pick=pick,
                k=int(k),
                radius_m=radius_m,
                weighting=weighting,
                weight_radius_m=weight_radius_m,
                power=power,
                sigma_m=sigma_m,
                delta_m=delta_m,
                src_lsm=s_lsm if idx is None else eff_lsm,
                tgt_lsm=t_lsm,
                lsm_adjustment=float(lsm_adjustment),
                src_mask=mask_s,
                missing_mode=policy,
            )

        return _execute_array_or_da(
            obj,
            src=src_info,
            tgt=tgt,
            raw_mask=raw_mask,
            axis=axis,
            method_label=method_label,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            chunks=chunks,
            num_threads=num_threads,
            pre_hdims=pre_hdims,
            kernel_call=_knn_kernel,
        )

    if is_dataset(values):
        return _run_dataset_loop(
            values,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            keep_attrs=keep_attrs,
            source_grid=source_grid,
            source_lats=source_lats,
            source_lons=source_lons,
            per_var_fn=lambda da, src_info, hdims, leading_dims: _run_one_knn(
                da, src_info, pre_hdims=(hdims, leading_dims)
            ),
        )

    src = _resolve_source_geometry(
        values, source_grid=source_grid, source_lats=source_lats, source_lons=source_lons
    )
    return _run_one_knn(values, src)


@overload
def restructure_interpolate(
    values: xr.DataArray,
    *,
    source_grid: Any = None,
    target_grid: Any = None,
    source_lats: Any = None,
    source_lons: Any = None,
    target_lats: Any = None,
    target_lons: Any = None,
    max_distance_m: float | None = None,
    src_mask: Any = None,
    source_mask: Any = None,
    fill_value: float = float("nan"),
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> xr.DataArray: ...


@overload
def restructure_interpolate(
    values: xr.Dataset,
    *,
    source_grid: Any = None,
    target_grid: Any = None,
    source_lats: Any = None,
    source_lons: Any = None,
    target_lats: Any = None,
    target_lons: Any = None,
    max_distance_m: float | None = None,
    src_mask: Any = None,
    source_mask: Any = None,
    fill_value: float = float("nan"),
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> xr.Dataset: ...


@overload
def restructure_interpolate(
    values: np.ndarray[Any, Any],
    *,
    source_grid: Any = None,
    target_grid: Any = None,
    source_lats: Any = None,
    source_lons: Any = None,
    target_lats: Any = None,
    target_lons: Any = None,
    max_distance_m: float | None = None,
    src_mask: Any = None,
    source_mask: Any = None,
    fill_value: float = float("nan"),
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> np.ndarray[Any, Any]: ...


def restructure_interpolate(
    values,
    *,
    source_grid=None,
    target_grid=None,
    source_lats=None,
    source_lons=None,
    target_lats=None,
    target_lons=None,
    max_distance_m: float | None = None,
    src_mask=None,
    source_mask=None,
    fill_value: float = float("nan"),
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables=None,
    skip_non_horizontal: bool = True,
):
    """ECMWF ``MIR#102`` ``Restructure`` inverse nearest-target placement (native ``f32``/``f64``).

    Maps sparse source observations or satellite swath samples onto their nearest target
    grid points within optional ``max_distance_m`` [meters], leaving untouched target
    cells at ``fill_value`` (default ``NaN``).
    """
    if src_mask is not None and source_mask is not None:
        raise ValueError("pass either src_mask or source_mask, not both")
    _validate_chunk_size_arg(chunk_size, 1)
    raw_mask = src_mask if src_mask is not None else source_mask

    tgt = _resolve_target_geometry(
        target_grid=target_grid, target_lats=target_lats, target_lons=target_lons
    )
    fn = _load_native_fn("restructure_batch")

    def _run_one_restructure(obj, src_info, pre_hdims=None):
        def _restructure_kernel(flat, mask_arg):
            s_lats, s_lons, flat_s, mask_s, _ = _subset_valid_source(src_info, flat, mask_arg)
            return fn(
                flat_s,
                s_lats,
                s_lons,
                tgt["lats_rad"],
                tgt["lons_rad"],
                max_distance_m=max_distance_m,
                src_mask=mask_s,
                fill_value=float(fill_value),
            )

        return _execute_array_or_da(
            obj,
            src=src_info,
            tgt=tgt,
            raw_mask=raw_mask,
            axis=axis,
            method_label="restructure",
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            chunks=chunks,
            num_threads=num_threads,
            pre_hdims=pre_hdims,
            kernel_call=_restructure_kernel,
        )

    if is_dataset(values):
        return _run_dataset_loop(
            values,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            keep_attrs=keep_attrs,
            source_grid=source_grid,
            source_lats=source_lats,
            source_lons=source_lons,
            per_var_fn=lambda da, src_info, hdims, leading_dims: _run_one_restructure(
                da, src_info, pre_hdims=(hdims, leading_dims)
            ),
        )

    src = _resolve_source_geometry(
        values, source_grid=source_grid, source_lats=source_lats, source_lons=source_lons
    )
    return _run_one_restructure(values, src)


@overload
def voronoi_interpolate(
    values: xr.DataArray,
    *,
    source_grid: Any = None,
    target_grid: Any = None,
    source_lats: Any = None,
    source_lons: Any = None,
    target_lats: Any = None,
    target_lons: Any = None,
    stat: str | None = None,
    src_areas: Any = None,
    src_weights: Any = None,
    src_lsm: Any = None,
    tgt_lsm: Any = None,
    src_mask: Any = None,
    source_mask: Any = None,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    max_distance_m: float | None = None,
    fill_unassigned_nearest: bool | None = None,
    mir_tie_tolerance_m: float | None = None,
    lsm_weight_adjustment: float | None = None,
    disambiguate_max: bool | None = None,
    mir_default: bool = False,
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> xr.DataArray: ...


@overload
def voronoi_interpolate(
    values: xr.Dataset,
    *,
    source_grid: Any = None,
    target_grid: Any = None,
    source_lats: Any = None,
    source_lons: Any = None,
    target_lats: Any = None,
    target_lons: Any = None,
    stat: str | None = None,
    src_areas: Any = None,
    src_weights: Any = None,
    src_lsm: Any = None,
    tgt_lsm: Any = None,
    src_mask: Any = None,
    source_mask: Any = None,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    max_distance_m: float | None = None,
    fill_unassigned_nearest: bool | None = None,
    mir_tie_tolerance_m: float | None = None,
    lsm_weight_adjustment: float | None = None,
    disambiguate_max: bool | None = None,
    mir_default: bool = False,
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> xr.Dataset: ...


@overload
def voronoi_interpolate(
    values: np.ndarray[Any, Any],
    *,
    source_grid: Any = None,
    target_grid: Any = None,
    source_lats: Any = None,
    source_lons: Any = None,
    target_lats: Any = None,
    target_lons: Any = None,
    stat: str | None = None,
    src_areas: Any = None,
    src_weights: Any = None,
    src_lsm: Any = None,
    tgt_lsm: Any = None,
    src_mask: Any = None,
    source_mask: Any = None,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    max_distance_m: float | None = None,
    fill_unassigned_nearest: bool | None = None,
    mir_tie_tolerance_m: float | None = None,
    lsm_weight_adjustment: float | None = None,
    disambiguate_max: bool | None = None,
    mir_default: bool = False,
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> np.ndarray[Any, Any]: ...


def voronoi_interpolate(
    values,
    *,
    source_grid=None,
    target_grid=None,
    source_lats=None,
    source_lons=None,
    target_lats=None,
    target_lons=None,
    stat: str | None = None,
    src_areas=None,
    src_weights=None,
    src_lsm=None,
    tgt_lsm=None,
    src_mask=None,
    source_mask=None,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    max_distance_m: float | None = None,
    fill_unassigned_nearest: bool | None = None,
    mir_tie_tolerance_m: float | None = None,
    lsm_weight_adjustment: float | None = None,
    disambiguate_max: bool | None = None,
    mir_default: bool = False,
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables=None,
    skip_non_horizontal: bool = True,
):
    """ECMWF ``MIR 1.30.2`` ``VoronoiMethod`` & ``VoronoiStatistics`` (native ``f32``/``f64``).

    When ``stat is None``, computes Voronoi cell weighted/unweighted mean
    (``VoronoiMethod``). When ``stat`` is provided, computes any of the 13
    ``VoronoiStatistics`` reductions: ``"mean"``, ``"weighted_mean"``, ``"sum"``,
    ``"min"``, ``"max"``, ``"count"``, ``"variance"``, ``"stddev"``, ``"median"``,
    ``"median_integral"``, ``"mode"``, ``"mode_integral"``, or ``"mode_boolean"``.
    Automatically uses ``source_grid.cell_areas`` on :class:`UnstructuredGrid` and
    :class:`CurvilinearGrid` when explicit ``src_weights``/``src_areas`` are omitted.
    """
    if src_mask is not None and source_mask is not None:
        raise ValueError("pass either src_mask or source_mask, not both")
    if src_areas is not None and src_weights is not None:
        raise ValueError("pass either src_areas or src_weights, not both")
    _validate_chunk_size_arg(chunk_size, 1)
    raw_mask = src_mask if src_mask is not None else source_mask
    policy = normalize_nonlinear_policy(
        nonlinear=nonlinear,
        missing_policy=missing_policy,
        default="missing_if_all_missing",
    )

    tgt = _resolve_target_geometry(
        target_grid=target_grid, target_lats=target_lats, target_lons=target_lons
    )
    t_lsm = _prepare_bool_1d_lsm(
        tgt_lsm,
        expected_shape=tgt["shape"],  # type: ignore[arg-type]
        npoints=tgt["npoints"],  # type: ignore[arg-type]
        name="tgt_lsm",
    )
    fn = _load_native_fn("voronoi_interpolate_batch" if stat is None else "voronoi_stats_batch")
    method_label = "voronoi" if stat is None else f"voronoi:{stat}"

    def _run_one_voronoi(obj, src_info, pre_hdims=None):
        src_grid_obj = src_info["grid"]
        eff_areas = src_areas
        if (
            src_weights is None
            and eff_areas is None
            and isinstance(src_grid_obj, (UnstructuredGrid, CurvilinearGrid))
            and src_grid_obj.cell_areas is not None
        ):
            eff_areas = src_grid_obj.cell_areas
        elif (
            src_weights is None
            and eff_areas is None
            and isinstance(src_grid_obj, CubedSphereGrid)
        ):
            eff_areas = src_grid_obj.cell_areas()
        weights_1d = _prepare_1d_f64_weights(
            src_weights,
            expected_shape=src_info["shape"],
            npoints=src_info["npoints"],
            name="src_weights",
        )
        areas_1d = _prepare_1d_f64_weights(
            eff_areas,
            expected_shape=src_info["shape"],
            npoints=src_info["npoints"],
            name="src_areas",
        )
        s_lsm = _prepare_bool_1d_lsm(
            src_lsm,
            expected_shape=src_info["shape"],
            npoints=src_info["npoints"],
            name="src_lsm",
        )

        def _voronoi_kernel(flat, mask_arg):
            s_lats, s_lons, flat_s, mask_s, idx = _subset_valid_source(src_info, flat, mask_arg)
            a_sub = areas_1d if (areas_1d is None or idx is None) else areas_1d[idx]
            w_sub = weights_1d if (weights_1d is None or idx is None) else weights_1d[idx]
            l_sub = s_lsm if (s_lsm is None or idx is None) else s_lsm[idx]
            common = dict(
                src_areas=a_sub,
                src_weights=w_sub,
                src_lsm=l_sub,
                tgt_lsm=t_lsm,
                src_mask=mask_s,
                missing_mode=policy,
                max_distance_m=max_distance_m,
                fill_unassigned_nearest=fill_unassigned_nearest,
                mir_tie_tolerance_m=mir_tie_tolerance_m,
                lsm_weight_adjustment=lsm_weight_adjustment,
                disambiguate_max=disambiguate_max,
                mir_default=bool(mir_default),
            )
            if stat is None:
                return fn(flat_s, s_lats, s_lons, tgt["lats_rad"], tgt["lons_rad"], **common)
            return fn(
                flat_s,
                s_lats,
                s_lons,
                tgt["lats_rad"],
                tgt["lons_rad"],
                stat=str(stat),
                **common,
            )

        return _execute_array_or_da(
            obj,
            src=src_info,
            tgt=tgt,
            raw_mask=raw_mask,
            axis=axis,
            method_label=method_label,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            chunks=chunks,
            num_threads=num_threads,
            pre_hdims=pre_hdims,
            kernel_call=_voronoi_kernel,
        )

    if is_dataset(values):
        return _run_dataset_loop(
            values,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            keep_attrs=keep_attrs,
            source_grid=source_grid,
            source_lats=source_lats,
            source_lons=source_lons,
            per_var_fn=lambda da, src_info, hdims, leading_dims: _run_one_voronoi(
                da, src_info, pre_hdims=(hdims, leading_dims)
            ),
        )

    src = _resolve_source_geometry(
        values, source_grid=source_grid, source_lats=source_lats, source_lons=source_lons
    )
    return _run_one_voronoi(values, src)


def _resolve_fe_connectivity_kwargs(
    src: dict[str, object],
    *,
    triangles,
    quads,
    cell_offsets,
    cell_vertices,
    ny: int | None,
    nx: int | None,
    periodic_x: bool | None,
    tripolar_north: bool | None,
) -> dict[str, object]:
    has_explicit = any(
        x is not None for x in (triangles, quads, cell_offsets, cell_vertices, ny, nx)
    )
    if has_explicit:
        return {
            "triangles": triangles,
            "quads": quads,
            "cell_offsets": cell_offsets,
            "cell_vertices": cell_vertices,
            "ny": ny,
            "nx": nx,
            "periodic_x": bool(False if periodic_x is None else periodic_x),
            "tripolar_north": bool(False if tripolar_north is None else tripolar_north),
        }

    grid = src["grid"]
    src_shape: tuple[int, ...] = src["shape"]  # type: ignore[assignment]
    if isinstance(grid, CurvilinearGrid):
        return {
            "triangles": None,
            "quads": None,
            "cell_offsets": None,
            "cell_vertices": None,
            "ny": grid.ny,
            "nx": grid.nx,
            "periodic_x": grid.periodic_x if periodic_x is None else bool(periodic_x),
            "tripolar_north": (
                grid.tripolar_north if tripolar_north is None else bool(tripolar_north)
            ),
        }
    if isinstance(grid, UnstructuredGrid):
        if not grid.has_connectivity:
            raise ValueError(
                "fe_interpolate requires mesh connectivity (`triangles`, `quads`, or "
                "`cell_offsets`/`cell_vertices`) on UnstructuredGrid or as keyword arguments"
            )
        return {
            "triangles": grid.triangles,
            "quads": grid.quads,
            "cell_offsets": grid.cell_offsets,
            "cell_vertices": grid.cell_vertices,
            "ny": None,
            "nx": None,
            "periodic_x": False,
            "tripolar_north": False,
        }
    if isinstance(grid, RegularLatLonGrid):
        is_global_lon = (
            grid.lon_step is not None and abs(grid.nlon * grid.lon_step - 360.0) < 1.0e-6
        )
        return {
            "triangles": None,
            "quads": None,
            "cell_offsets": None,
            "cell_vertices": None,
            "ny": grid.nlat,
            "nx": grid.nlon,
            "periodic_x": is_global_lon if periodic_x is None else bool(periodic_x),
            "tripolar_north": False if tripolar_north is None else bool(tripolar_north),
        }
    if isinstance(grid, GaussianGrid) and not grid.is_reduced:
        return {
            "triangles": None,
            "quads": None,
            "cell_offsets": None,
            "cell_vertices": None,
            "ny": grid.nlat,
            "nx": grid.work_nlon,
            "periodic_x": True if periodic_x is None else bool(periodic_x),
            "tripolar_north": False if tripolar_north is None else bool(tripolar_north),
        }
    if isinstance(grid, CubedSphereGrid):
        offsets, vertices = grid.dual_connectivity()
        return {
            "triangles": None,
            "quads": None,
            "cell_offsets": offsets,
            "cell_vertices": vertices,
            "ny": None,
            "nx": None,
            "periodic_x": False,
            "tripolar_north": False,
        }
    if isinstance(grid, ProjectedGrid):
        if grid.projection == "space_view" and src.get("valid_idx") is not None:
            valid_2d = grid.earth_disk_mask()
            cell_ok = (
                valid_2d[:-1, :-1] & valid_2d[:-1, 1:] & valid_2d[1:, 1:] & valid_2d[1:, :-1]
            )
            jj, ii = np.nonzero(cell_ok)
            if jj.size > 0:
                v00 = jj * int(grid.nx) + ii
                quads_arr = np.column_stack(
                    [v00, v00 + 1, v00 + int(grid.nx) + 1, v00 + int(grid.nx)]
                ).astype(np.uint32, copy=False)
                return {
                    "triangles": None,
                    "quads": quads_arr,
                    "cell_offsets": None,
                    "cell_vertices": None,
                    "ny": None,
                    "nx": None,
                    "periodic_x": False,
                    "tripolar_north": False,
                }
        return {
            "triangles": None,
            "quads": None,
            "cell_offsets": None,
            "cell_vertices": None,
            "ny": grid.ny,
            "nx": grid.nx,
            "periodic_x": False if periodic_x is None else bool(periodic_x),
            "tripolar_north": False if tripolar_north is None else bool(tripolar_north),
        }
    if grid is None and len(src_shape) == 2:
        return {
            "triangles": None,
            "quads": None,
            "cell_offsets": None,
            "cell_vertices": None,
            "ny": int(src_shape[0]),
            "nx": int(src_shape[1]),
            "periodic_x": bool(False if periodic_x is None else periodic_x),
            "tripolar_north": bool(False if tripolar_north is None else tripolar_north),
        }
    raise ValueError(
        "fe_interpolate requires mesh connectivity (`triangles`, `quads`, `cell_offsets`/`cell_vertices`) "
        "or a 2D curvilinear/regular source grid"
    )


@overload
def fe_interpolate(
    values: xr.DataArray,
    *,
    source_grid: Any = None,
    target_grid: Any = None,
    source_lats: Any = None,
    source_lons: Any = None,
    target_lats: Any = None,
    target_lons: Any = None,
    triangles: Any = None,
    quads: Any = None,
    cell_offsets: Any = None,
    cell_vertices: Any = None,
    ny: int | None = None,
    nx: int | None = None,
    periodic_x: bool | None = None,
    tripolar_north: bool | None = None,
    src_lsm: Any = None,
    tgt_lsm: Any = None,
    src_mask: Any = None,
    source_mask: Any = None,
    quad_mode: str = "isoparametric",
    projection_fail: str = "missing_value",
    missing_mode: str = "missing_if_heaviest",
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    lsm_weight_adjustment: float = 0.0,
    validate_mesh: bool = False,
    epsilon: float | None = None,
    max_epsilon_attempts: int | None = None,
    quad_newton_max_iters: int | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> xr.DataArray: ...


@overload
def fe_interpolate(
    values: xr.Dataset,
    *,
    source_grid: Any = None,
    target_grid: Any = None,
    source_lats: Any = None,
    source_lons: Any = None,
    target_lats: Any = None,
    target_lons: Any = None,
    triangles: Any = None,
    quads: Any = None,
    cell_offsets: Any = None,
    cell_vertices: Any = None,
    ny: int | None = None,
    nx: int | None = None,
    periodic_x: bool | None = None,
    tripolar_north: bool | None = None,
    src_lsm: Any = None,
    tgt_lsm: Any = None,
    src_mask: Any = None,
    source_mask: Any = None,
    quad_mode: str = "isoparametric",
    projection_fail: str = "missing_value",
    missing_mode: str = "missing_if_heaviest",
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    lsm_weight_adjustment: float = 0.0,
    validate_mesh: bool = False,
    epsilon: float | None = None,
    max_epsilon_attempts: int | None = None,
    quad_newton_max_iters: int | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> xr.Dataset: ...


@overload
def fe_interpolate(
    values: np.ndarray[Any, Any],
    *,
    source_grid: Any = None,
    target_grid: Any = None,
    source_lats: Any = None,
    source_lons: Any = None,
    target_lats: Any = None,
    target_lons: Any = None,
    triangles: Any = None,
    quads: Any = None,
    cell_offsets: Any = None,
    cell_vertices: Any = None,
    ny: int | None = None,
    nx: int | None = None,
    periodic_x: bool | None = None,
    tripolar_north: bool | None = None,
    src_lsm: Any = None,
    tgt_lsm: Any = None,
    src_mask: Any = None,
    source_mask: Any = None,
    quad_mode: str = "isoparametric",
    projection_fail: str = "missing_value",
    missing_mode: str = "missing_if_heaviest",
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    lsm_weight_adjustment: float = 0.0,
    validate_mesh: bool = False,
    epsilon: float | None = None,
    max_epsilon_attempts: int | None = None,
    quad_newton_max_iters: int | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> np.ndarray[Any, Any]: ...


def fe_interpolate(
    values,
    *,
    source_grid=None,
    target_grid=None,
    source_lats=None,
    source_lons=None,
    target_lats=None,
    target_lons=None,
    triangles=None,
    quads=None,
    cell_offsets=None,
    cell_vertices=None,
    ny: int | None = None,
    nx: int | None = None,
    periodic_x: bool | None = None,
    tripolar_north: bool | None = None,
    src_lsm=None,
    tgt_lsm=None,
    src_mask=None,
    source_mask=None,
    quad_mode: str = "isoparametric",
    projection_fail: str = "missing_value",
    missing_mode: str = "missing_if_heaviest",
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    lsm_weight_adjustment: float = 0.0,
    validate_mesh: bool = False,
    epsilon: float | None = None,
    max_epsilon_attempts: int | None = None,
    quad_newton_max_iters: int | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables=None,
    skip_non_horizontal: bool = True,
):
    """ECMWF ``MIR 1.30.2`` ``FiniteElement`` interpolation (native ``f32``/``f64``).

    Supports unstructured triangle/quad/mixed meshes (:class:`UnstructuredGrid` or explicit
    ``triangles`` / ``quads`` / ``(cell_offsets, cell_vertices)``) and 2D curvilinear
    spherical meshes such as NEMO / ``ORCA`` tripolar ocean grids
    (:class:`CurvilinearGrid` with ``periodic_x`` and ``tripolar_north``).
    """
    if src_mask is not None and source_mask is not None:
        raise ValueError("pass either src_mask or source_mask, not both")
    _validate_chunk_size_arg(chunk_size, 1)
    raw_mask = src_mask if src_mask is not None else source_mask
    policy = _resolve_unstructured_policy(
        missing_mode=missing_mode,
        missing_policy=missing_policy,
        nonlinear=nonlinear,
        default_mode="missing_if_heaviest",
    )

    tgt = _resolve_target_geometry(
        target_grid=target_grid, target_lats=target_lats, target_lons=target_lons
    )
    t_lsm = _prepare_bool_1d_lsm(
        tgt_lsm,
        expected_shape=tgt["shape"],  # type: ignore[arg-type]
        npoints=tgt["npoints"],  # type: ignore[arg-type]
        name="tgt_lsm",
    )
    fn = _load_native_fn("fe_interpolate_batch")

    def _run_one_fe(obj, src_info, pre_hdims=None):
        conn = _resolve_fe_connectivity_kwargs(
            src_info,
            triangles=triangles,
            quads=quads,
            cell_offsets=cell_offsets,
            cell_vertices=cell_vertices,
            ny=ny,
            nx=nx,
            periodic_x=periodic_x,
            tripolar_north=tripolar_north,
        )
        s_lsm = _prepare_bool_1d_lsm(
            src_lsm,
            expected_shape=src_info["shape"],
            npoints=src_info["npoints"],
            name="src_lsm",
        )
        return _execute_array_or_da(
            obj,
            src=src_info,
            tgt=tgt,
            raw_mask=raw_mask,
            axis=axis,
            method_label="fe",
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            chunks=chunks,
            num_threads=num_threads,
            pre_hdims=pre_hdims,
            kernel_call=lambda flat, mask_arg: fn(
                flat,
                src_info["lats_rad"],
                src_info["lons_rad"],
                tgt["lats_rad"],
                tgt["lons_rad"],
                triangles=conn["triangles"],
                quads=conn["quads"],
                cell_offsets=conn["cell_offsets"],
                cell_vertices=conn["cell_vertices"],
                ny=conn["ny"],
                nx=conn["nx"],
                periodic_x=conn["periodic_x"],
                tripolar_north=conn["tripolar_north"],
                src_lsm=s_lsm,
                tgt_lsm=t_lsm,
                src_mask=mask_arg,
                quad_mode=quad_mode,
                projection_fail=projection_fail,
                missing_mode=policy,
                lsm_weight_adjustment=float(lsm_weight_adjustment),
                validate_mesh=bool(validate_mesh),
                epsilon=None if epsilon is None else float(epsilon),
                max_epsilon_attempts=(
                    None if max_epsilon_attempts is None else int(max_epsilon_attempts)
                ),
                quad_newton_max_iters=(
                    None if quad_newton_max_iters is None else int(quad_newton_max_iters)
                ),
            ),
        )

    if is_dataset(values):
        return _run_dataset_loop(
            values,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            keep_attrs=keep_attrs,
            source_grid=source_grid,
            source_lats=source_lats,
            source_lons=source_lons,
            per_var_fn=lambda da, src_info, hdims, leading_dims: _run_one_fe(
                da, src_info, pre_hdims=(hdims, leading_dims)
            ),
        )

    src = _resolve_source_geometry(
        values, source_grid=source_grid, source_lats=source_lats, source_lons=source_lons
    )
    return _run_one_fe(values, src)


def fe_longest_diagonal(
    source_grid=None,
    *,
    source_lats=None,
    source_lons=None,
    triangles=None,
    quads=None,
    cell_offsets=None,
    cell_vertices=None,
    ny: int | None = None,
    nx: int | None = None,
    periodic_x: bool | None = None,
    tripolar_north: bool | None = None,
) -> float:
    """Compute ``MIR 1.30.2`` ``CalculateCellLongestDiagonal`` [meters] on a mesh."""
    src = _resolve_source_geometry(
        None, source_grid=source_grid, source_lats=source_lats, source_lons=source_lons
    )
    conn = _resolve_fe_connectivity_kwargs(
        src,
        triangles=triangles,
        quads=quads,
        cell_offsets=cell_offsets,
        cell_vertices=cell_vertices,
        ny=ny,
        nx=nx,
        periodic_x=periodic_x,
        tripolar_north=tripolar_north,
    )
    fn = _load_native_fn("fe_longest_diagonal")
    return float(
        fn(
            src["lats_rad"],
            src["lons_rad"],
            triangles=conn["triangles"],
            quads=conn["quads"],
            cell_offsets=conn["cell_offsets"],
            cell_vertices=conn["cell_vertices"],
            ny=conn["ny"],
            nx=conn["nx"],
            periodic_x=conn["periodic_x"],
            tripolar_north=conn["tripolar_north"],
        )
    )


def dispatch_unstructured_method(
    values,
    *,
    method: str,
    source_grid=None,
    target_grid=None,
    source_lats=None,
    source_lons=None,
    target_lats=None,
    target_lons=None,
    source_mask=None,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables=None,
    skip_non_horizontal: bool = True,
    **kwargs,
):
    """Unified dispatcher for ``horizontal_interpolate``, ``regrid``, and ``regrid_values``."""
    canonical = _canonical_unstructured_method(method)
    common = dict(
        source_grid=source_grid,
        target_grid=target_grid,
        source_lats=source_lats,
        source_lons=source_lons,
        target_lats=target_lats,
        target_lons=target_lons,
        axis=axis,
        chunk_size=chunk_size,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        variables=variables,
        skip_non_horizontal=skip_non_horizontal,
    )
    if source_mask is not None and "src_mask" not in kwargs and "source_mask" not in kwargs:
        common["src_mask"] = source_mask

    if canonical == "restructure":
        if nonlinear is not None or (missing_policy is not None and missing_policy != "error"):
            raise ValueError("nonlinear/missing_policy is not supported for method='restructure'")
        return restructure_interpolate(values, **common, **kwargs)
    if missing_policy is not None:
        common["missing_policy"] = missing_policy
    if nonlinear is not None:
        common["nonlinear"] = nonlinear
    if canonical == "knn":
        return knn_interpolate(values, **common, **kwargs)
    if canonical in {"nearest_lsm", "nearest_lsm_lowest_index"}:
        kwargs.setdefault("weighting", canonical)
        return knn_interpolate(values, **common, **kwargs)
    if canonical == "voronoi":
        return voronoi_interpolate(values, **common, **kwargs)
    return fe_interpolate(values, **common, **kwargs)


__all__ = [
    "fe_interpolate",
    "fe_longest_diagonal",
    "knn_interpolate",
    "restructure_interpolate",
    "voronoi_interpolate",
]
