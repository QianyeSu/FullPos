from __future__ import annotations

from typing import TYPE_CHECKING, Any, overload

import numpy as np

from .._grid_utils import (
    _leading_coords,
    _move_horizontal_from_end,
    _referenced_grid_mapping_names,
    _strip_grid_mapping_coords,
    is_grid_mapping_coord,
)
from .._types import GridLike
from .._xarray_compat import import_xarray, is_dataarray, is_dataset, is_xarray
from ..grids import (
    CubedSphereGrid,
    CurvilinearGrid,
    GaussianGrid,
    HealpixGrid,
    ProjectedGrid,
    RegularLatLonGrid,
    UnstructuredGrid,
    _gaussian_latitudes_ecmwf_ro,
    _native_pl_i32,
    _packed_latitudes_ro,
    _packed_longitudes_ro,
    _regular_latlon_axes_ro,
    _regular_longitudes_ro,
    gaussian_latitudes,
    grid_latitudes,
    grid_longitudes,
    is_curvilinear_grid,
    is_healpix_grid,
    is_projected_grid,
    is_regular_latlon_grid,
    is_unstructured_grid,
    parse_grid,
    regular_longitudes,
)
from ..metadata import (
    append_history,
    clear_grid_grib_attrs,
    format_regrid_history,
    infer_source_grid,
    update_target_grid_attrs,
)
from ._policy import resolve_optional_nonlinear_policy
from .conservative import conservative_interpolate, healpix_interpolate
from .unstructured import dispatch_unstructured_method, is_unstructured_method
from .kernels import (
    _horizontal_halo_kernel_batch_prepared,
    _horizontal_halo_kernel_single_prepared,
    _horizontal_masked_regular_kernel_batch_prepared,
    _horizontal_masked_regular_kernel_single_prepared,
    _horizontal_regular_kernel_batch_prepared,
    _horizontal_regular_kernel_single_prepared,
    _normalize_any_method,
    _normalize_halo_method,
    _normalize_polar_mode,
    _normalize_regular_method,
    _prepare_regular_source_meta,
    horizontal_halo_kernel,
    horizontal_halo_kernel_batch,
    horizontal_masked_regular_kernel,
    horizontal_masked_regular_kernel_batch,
    horizontal_regular_kernel,
    horizontal_regular_kernel_batch,
    rotate_tensor_field_kernel,
    rotate_vector_field_kernel,
)

_ORIG_HALO_SINGLE = horizontal_halo_kernel
_ORIG_HALO_BATCH = horizontal_halo_kernel_batch
_ORIG_MASKED_SINGLE = horizontal_masked_regular_kernel
_ORIG_MASKED_BATCH = horizontal_masked_regular_kernel_batch
_ORIG_REGULAR_SINGLE = horizontal_regular_kernel
_ORIG_REGULAR_BATCH = horizontal_regular_kernel_batch


if TYPE_CHECKING:
    import xarray as xr


@overload
def horizontal_interpolate(
    values: xr.DataArray,
    *,
    source_grid: GridLike | None = None,
    source_pl: Any = None,
    source_lats: Any = None,
    source_lons: Any = None,
    target_lats: Any = None,
    target_lons: Any = None,
    target_grid: GridLike | None = None,
    method: str = "bilinear",
    shape_preserving: bool = False,
    polar_mode: str = "legacy",
    axis: int | tuple[int, int] | None = None,
    missing_value: Any = None,
    source_mask: Any = None,
    target_mask: Any = None,
    average_radius: int = 1,
    fallback_radius: int = 0,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    chunks: dict[str, int] | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
    **method_kwargs: Any,
) -> xr.DataArray: ...


@overload
def horizontal_interpolate(
    values: xr.Dataset,
    *,
    source_grid: GridLike | None = None,
    source_pl: Any = None,
    source_lats: Any = None,
    source_lons: Any = None,
    target_lats: Any = None,
    target_lons: Any = None,
    target_grid: GridLike | None = None,
    method: str = "bilinear",
    shape_preserving: bool = False,
    polar_mode: str = "legacy",
    axis: int | tuple[int, int] | None = None,
    missing_value: Any = None,
    source_mask: Any = None,
    target_mask: Any = None,
    average_radius: int = 1,
    fallback_radius: int = 0,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    chunks: dict[str, int] | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
    **method_kwargs: Any,
) -> xr.Dataset: ...


@overload
def horizontal_interpolate(
    values: np.ndarray,
    *,
    source_grid: GridLike | None = None,
    source_pl: Any = None,
    source_lats: Any = None,
    source_lons: Any = None,
    target_lats: Any = None,
    target_lons: Any = None,
    target_grid: GridLike | None = None,
    method: str = "bilinear",
    shape_preserving: bool = False,
    polar_mode: str = "legacy",
    axis: int | tuple[int, int] | None = None,
    missing_value: Any = None,
    source_mask: Any = None,
    target_mask: Any = None,
    average_radius: int = 1,
    fallback_radius: int = 0,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    chunks: dict[str, int] | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
    **method_kwargs: Any,
) -> np.ndarray: ...


def horizontal_interpolate(
    values: Any,
    *,
    source_grid: GridLike | None = None,
    source_pl: Any = None,
    source_lats: Any = None,
    source_lons: Any = None,
    target_lats: Any = None,
    target_lons: Any = None,
    target_grid: GridLike | None = None,
    method: str = "bilinear",
    shape_preserving: bool = False,
    polar_mode: str = "legacy",
    axis: int | tuple[int, int] | None = None,
    missing_value: Any = None,
    source_mask: Any = None,
    target_mask: Any = None,
    average_radius: int = 1,
    fallback_radius: int = 0,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    chunks: dict[str, int] | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
    **method_kwargs: Any,
) -> xr.DataArray | xr.Dataset | np.ndarray:
    """Interpolate horizontal fields with the native Pure-Rust OpenIFS CY49R1 / MIR path.

    Supports all OpenIFS/FULLPOS horizontal routines (``FPINT4``, ``FPINT12``,
    ``FPINT4X``/``SUHOWLSM``, ``LAQMLIMITER`` ``"cubic_qm"``, ``LAITRI_WENO`` ``"weno"``,
    ``FPNEAR``, ``FPAVG``, ``SLEXTPOL``), ECMWF MIR conservative (``"conservative"``)
    and HEALPix routines, as well as Phase 7 MIR 1.30.2 unstructured/curvilinear methods
    (``"knn"``, ``"nearest_lsm"``, ``"voronoi"``, ``"fe"``/``"finite_element"``, and
    ``"restructure"``) across:

    * regular Gaussian (``F*``) and regular latitude/longitude (``LL*``) grids
      (ascending or descending latitudes, ``0..360`` or ``-180..180`` longitudes,
      cell-centered or pole-inclusive ``±90°``);
    * packed reduced/octahedral Gaussian grids (``O*``, classic ``N*`` with ``pl``)
      and HEALPix (``H<N>`` / ``HN<N>``) grids;
    * regional map-projection grids (:class:`~fullpos.grids.ProjectedGrid`);
    * unstructured meshes/point clouds (:class:`~fullpos.grids.UnstructuredGrid`)
      and 2D curvilinear ocean meshes (:class:`~fullpos.grids.CurvilinearGrid`).

    ``polar_mode="slextpol"`` enables smooth across-pole ``SLEXTPOL`` virtual rows for
    ``"bilinear"`` and ``"quadratic12"`` (while default ``polar_mode="legacy"`` keeps
    100% backward compatibility with Phase 2/3). ``"cubic_qm"`` and ``"weno"`` always use
    full across-pole ``SLEXTPOL`` virtual rows.
    """
    norm_method_early = str(method).strip().lower().replace("-", "_")
    policy = resolve_optional_nonlinear_policy(
        nonlinear=nonlinear,
        missing_policy=missing_policy,
        allow_spectral_default=False,
    )
    if is_unstructured_method(norm_method_early):
        if target_mask is not None:
            raise ValueError(
                f"use src_lsm/tgt_lsm rather than target_mask with method={method!r}"
            )
        if policy is not None:
            method_kwargs["missing_policy"] = policy
        return dispatch_unstructured_method(
            values,
            method=method,
            source_grid=source_grid,
            target_grid=target_grid,
            source_lats=source_lats,
            source_lons=source_lons,
            target_lats=target_lats,
            target_lons=target_lons,
            source_mask=source_mask,
            axis=-1 if axis is None else axis,
            keep_attrs=keep_attrs,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            **method_kwargs,
        )
    if source_grid is not None and (
        is_unstructured_grid(source_grid) or is_curvilinear_grid(source_grid)
    ):
        if norm_method_early in {"linear", "bilinear"} and (
            is_curvilinear_grid(source_grid)
            or (isinstance(source_grid, UnstructuredGrid) and source_grid.has_connectivity)
        ):
            if target_mask is not None:
                raise ValueError(
                    "use src_lsm/tgt_lsm rather than target_mask for FiniteElement interpolation"
                )
            if policy is not None:
                method_kwargs["missing_policy"] = policy
            return dispatch_unstructured_method(
                values,
                method="fe",
                source_grid=source_grid,
                target_grid=target_grid,
                target_lats=target_lats,
                target_lons=target_lons,
                source_mask=source_mask,
                axis=-1 if axis is None else axis,
                keep_attrs=keep_attrs,
                variables=variables,
                skip_non_horizontal=skip_non_horizontal,
                **method_kwargs,
            )
        if norm_method_early in {"nearest", "nearest_neighbour", "nearest_neighbor"}:
            if target_mask is not None:
                raise ValueError(
                    "use src_lsm/tgt_lsm rather than target_mask for unstructured nearest interpolation"
                )
            method_kwargs.setdefault("pick", "nearest_lowest_index")
            method_kwargs.setdefault("weighting", "nearest_neighbour")
            if policy is not None:
                method_kwargs["missing_policy"] = policy
            return dispatch_unstructured_method(
                values,
                method="knn",
                source_grid=source_grid,
                target_grid=target_grid,
                target_lats=target_lats,
                target_lons=target_lons,
                source_mask=source_mask,
                axis=-1 if axis is None else axis,
                keep_attrs=keep_attrs,
                variables=variables,
                skip_non_horizontal=skip_non_horizontal,
                **method_kwargs,
            )
        raise ValueError(
            f"unstructured/curvilinear source_grid does not support method={method!r}; "
            "use 'knn', 'nearest_lsm', 'voronoi', 'fe', 'finite_element', or 'restructure'"
        )
    if source_lats is not None or source_lons is not None:
        raise ValueError(
            f"source_lats/source_lons require an unstructured method ('knn', 'nearest_lsm', 'voronoi', 'fe', or 'restructure'), got method={method!r}"
        )
    if method_kwargs:
        bad = ", ".join(sorted(method_kwargs))
        raise TypeError(
            f"horizontal_interpolate() got unexpected keyword argument(s) for method={method!r}: {bad}"
        )
    if norm_method_early in {"conservative", "gridbox", "area_weighted"}:
        if target_grid is None:
            raise ValueError("target_grid is required for method='conservative'")
        return conservative_interpolate(
            values,
            source_grid=source_grid,
            target_grid=target_grid,
            source_mask=source_mask,
            missing_policy=policy,
            axis=-1 if axis is None else axis,
            keep_attrs=keep_attrs,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
        )
    src_is_hp = source_grid is not None and is_healpix_grid(source_grid)
    if not src_is_hp and source_grid is None and is_xarray(values):
        try:
            src_is_hp = isinstance(infer_source_grid(values), HealpixGrid)
        except ValueError:
            src_is_hp = False
    tgt_is_hp = target_grid is not None and is_healpix_grid(target_grid)
    if src_is_hp or tgt_is_hp:
        return healpix_interpolate(
            values,
            source_grid=source_grid,
            target_grid=target_grid,
            target_lats=target_lats,
            target_lons=target_lons,
            method=method,
            polar_mode=polar_mode,
            missing_policy=policy,
            axis=-1 if axis is None else axis,
            keep_attrs=keep_attrs,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
        )
    resolved_target = _resolve_target(
        target_lats=target_lats,
        target_lons=target_lons,
        target_grid=target_grid,
    )
    validated_sources = _validate_horizontal_request(
        values,
        source_grid=source_grid,
        source_pl=source_pl,
        resolved_target=resolved_target,
        method=method,
        shape_preserving=shape_preserving,
        polar_mode=polar_mode,
        axis=axis,
        chunks=chunks,
        variables=variables,
        skip_non_horizontal=skip_non_horizontal,
    )
    if int(fallback_radius) < 0:
        raise ValueError("fallback_radius must be non-negative")
    _validate_source_mask_method(method, source_mask)
    if is_dataset(values):
        return _horizontal_interpolate_dataset(
            values,
            resolved_target=resolved_target,
            validated_sources=validated_sources,
            method=method,
            source_grid=source_grid,
            source_pl=source_pl,
            chunks=chunks,
            keep_attrs=keep_attrs,
            average_radius=average_radius,
            fallback_radius=int(fallback_radius),
            shape_preserving=shape_preserving,
            polar_mode=polar_mode,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            source_mask=source_mask,
            target_mask=target_mask,
            missing_value=missing_value,
            missing_mode=policy,
        )
    if is_dataarray(values):
        return _horizontal_interpolate_data_array(
            values,
            resolved_target=resolved_target,
            method=method,
            source_grid=source_grid,
            source_pl=source_pl,
            chunks=chunks,
            keep_attrs=keep_attrs,
            average_radius=average_radius,
            fallback_radius=int(fallback_radius),
            shape_preserving=shape_preserving,
            polar_mode=polar_mode,
            source_mask=source_mask,
            target_mask=target_mask,
            missing_value=missing_value,
            missing_mode=policy,
            pre_resolved_source=validated_sources,
        )
    return _horizontal_interpolate_numpy(
        values,
        source_grid=source_grid,
        source_pl=source_pl,
        resolved_target=resolved_target,
        method=method,
        shape_preserving=shape_preserving,
        polar_mode=polar_mode,
        axis=axis,
        average_radius=average_radius,
        fallback_radius=int(fallback_radius),
        source_mask=source_mask,
        target_mask=target_mask,
        missing_value=missing_value,
        missing_mode=policy,
    )


@overload
def nearest_interpolate(values: xr.DataArray, **kwargs: Any) -> xr.DataArray: ...


@overload
def nearest_interpolate(values: xr.Dataset, **kwargs: Any) -> xr.Dataset: ...


@overload
def nearest_interpolate(values: np.ndarray, **kwargs: Any) -> np.ndarray: ...


def nearest_interpolate(values: Any, **kwargs: Any) -> xr.DataArray | xr.Dataset | np.ndarray:
    """Interpolate using nearest-neighbour selection.

    See ``horizontal_interpolate`` for packed reduced Gaussian metadata and
    source-mask handling.
    """
    return horizontal_interpolate(values, method="nearest", **kwargs)


@overload
def bilinear_interpolate(values: xr.DataArray, **kwargs: Any) -> xr.DataArray: ...


@overload
def bilinear_interpolate(values: xr.Dataset, **kwargs: Any) -> xr.Dataset: ...


@overload
def bilinear_interpolate(values: np.ndarray, **kwargs: Any) -> np.ndarray: ...


def bilinear_interpolate(values: Any, **kwargs: Any) -> xr.DataArray | xr.Dataset | np.ndarray:
    """Interpolate using 4-point bilinear weights.

    See ``horizontal_interpolate`` for packed reduced Gaussian metadata
    requirements.
    """
    return horizontal_interpolate(values, method="bilinear", **kwargs)


@overload
def quadratic12_interpolate(values: xr.DataArray, **kwargs: Any) -> xr.DataArray: ...


@overload
def quadratic12_interpolate(values: xr.Dataset, **kwargs: Any) -> xr.Dataset: ...


@overload
def quadratic12_interpolate(values: np.ndarray, **kwargs: Any) -> np.ndarray: ...


def quadratic12_interpolate(values: Any, **kwargs: Any) -> xr.DataArray | xr.Dataset | np.ndarray:
    """Interpolate using a 12-point high-order regular-grid stencil.

    See ``horizontal_interpolate`` for packed reduced Gaussian metadata
    requirements and the ``shape_preserving`` monotonic option.
    """
    return horizontal_interpolate(values, method="quadratic12", **kwargs)


@overload
def average_interpolate(values: xr.DataArray, **kwargs: Any) -> xr.DataArray: ...


@overload
def average_interpolate(values: xr.Dataset, **kwargs: Any) -> xr.Dataset: ...


@overload
def average_interpolate(values: np.ndarray, **kwargs: Any) -> np.ndarray: ...


def average_interpolate(values: Any, **kwargs: Any) -> xr.DataArray | xr.Dataset | np.ndarray:
    """Interpolate using an average over a square source-grid halo.

    See ``horizontal_interpolate`` for packed reduced Gaussian metadata and
    source-mask handling.
    """
    return horizontal_interpolate(values, method="average", **kwargs)


def _should_use_masked_engine(
    *,
    method: str,
    source_mask,
    target_mask,
    missing_value,
    fallback_radius: int,
    missing_mode: str | None = None,
    source_grid=None,
    src_lats=None,
    attrs=None,
) -> bool:
    normalized = _normalize_method(method)
    if normalized in {"cubic_qm", "weno"}:
        if (
            source_mask is not None
            or missing_value is not None
            or int(fallback_radius) > 0
            or missing_mode is not None
        ):
            raise ValueError(
                f"source_mask/missing_value/fallback_radius/nonlinear are not supported with method={method!r}; "
                "use 'bilinear', 'quadratic12', 'average', or 'nearest' for masked/nonlinear interpolation"
            )
        return False
    if missing_mode == "heaviest":
        return True
    if (
        source_mask is not None
        or target_mask is not None
        or missing_value is not None
        or int(fallback_radius) > 0
    ):
        return True
    if source_grid is not None and is_regular_latlon_grid(source_grid):
        return True
    if attrs and str(attrs.get("GRIB_gridType", attrs.get("gridType", ""))).strip() == "regular_ll":
        return True
    if src_lats is not None:
        arr = np.asarray(src_lats, dtype=np.float64)
        if arr.size >= 2 and (arr[0] < arr[-1] or float(np.max(np.abs(arr))) >= 89.999):
            return True
        if arr.size >= 4:
            diffs = np.diff(arr)
            if np.allclose(diffs, diffs[0], rtol=1.0e-5, atol=1.0e-6):
                return True
    return False


def _extract_target_mask_array(target_mask, target_shape: tuple[int, ...]) -> np.ndarray | None:
    if target_mask is None:
        return None
    raw = target_mask.values if is_dataarray(target_mask) else target_mask
    mask = np.asarray(raw, dtype=bool)
    if mask.shape != target_shape:
        raise ValueError(
            f"target_mask must have target horizontal shape {target_shape}, got {mask.shape}"
        )
    return mask


def _target_deg_arrays(resolved_target: dict) -> tuple[np.ndarray, np.ndarray]:
    lats = resolved_target.get("lats")
    lons = resolved_target.get("lons")
    if lats is None or lons is None:
        lats_2d, lons_2d = np.meshgrid(
            resolved_target["lats_1d"], resolved_target["lons_1d"], indexing="ij"
        )
        resolved_target["lats"] = lats_2d
        resolved_target["lons"] = lons_2d
        return lats_2d, lons_2d
    return lats, lons


def _target_rad_arrays(
    resolved_target: dict,
    *,
    lon0: float,
    nextafter_lon: bool,
) -> tuple[np.ndarray, np.ndarray]:
    cache = resolved_target["rad_cache"]
    key = (float(lon0), bool(nextafter_lon))
    cached = cache.get(key)
    if cached is not None:
        return cached

    lats_1d = resolved_target.get("lats_1d")
    if lats_1d is not None:
        lons_1d = resolved_target["lons_1d"]
        lats_rad_1d = np.deg2rad(lats_1d)
        eff_lons_1d = np.mod(lons_1d - lon0, 360.0) if lon0 != 0.0 else lons_1d
        if nextafter_lon:
            eff_lons_1d = np.nextafter(eff_lons_1d, np.inf)
        lons_rad_1d = np.deg2rad(eff_lons_1d)
        flat_lats = np.repeat(lats_rad_1d, lons_1d.size)
        flat_lons = np.tile(lons_rad_1d, lats_1d.size)
    else:
        tgt_lats, tgt_lons = _target_deg_arrays(resolved_target)
        eff_lons = np.mod(tgt_lons - lon0, 360.0) if lon0 != 0.0 else tgt_lons
        if nextafter_lon:
            eff_lons = np.nextafter(eff_lons, np.inf)
        flat_lats = np.ascontiguousarray(np.deg2rad(tgt_lats.reshape(-1)), dtype=np.float64)
        flat_lons = np.ascontiguousarray(np.deg2rad(eff_lons.reshape(-1)), dtype=np.float64)

    pair = (flat_lats, flat_lons)
    cache[key] = pair
    return pair


def _prepare_source_for_prepared_kernels(
    *,
    src_lats: np.ndarray | None,
    src_lons: np.ndarray | None,
    nloen: np.ndarray | None,
) -> tuple[bool, bool, bool, np.ndarray, float, np.ndarray, int]:
    if nloen is not None:
        nloen_i32 = np.ascontiguousarray(nloen, dtype=np.int32)
        lats_deg = (
            _gaussian_latitudes_ecmwf_ro(nloen_i32.size)
            if src_lats is None
            else np.asarray(src_lats, dtype=np.float64)
        )
        if lats_deg.ndim != 1 or lats_deg.size != nloen_i32.size:
            raise ValueError("source_lats must have one latitude per source row")
        src_lats_rad = np.ascontiguousarray(np.deg2rad(lats_deg), dtype=np.float64)
        return False, False, False, src_lats_rad, 0.0, nloen_i32, int(nloen_i32.sum())

    assert src_lats is not None and src_lons is not None
    flip_lat, flip_lon, drop_seam, src_lats_rad, lon0, nloen_i32, nlat_n, nlon_n = (
        _prepare_regular_source_meta(src_lats, src_lons)
    )
    return flip_lat, flip_lon, drop_seam, src_lats_rad, lon0, nloen_i32, nlat_n * nlon_n


def _apply_regular_orient(
    arr: np.ndarray,
    flip_lat: bool,
    flip_lon: bool,
    drop_seam: bool,
) -> np.ndarray:
    if flip_lat:
        arr = arr[..., ::-1, :]
    if flip_lon:
        arr = arr[..., :, ::-1]
    if drop_seam:
        arr = arr[..., :, :-1]
    return arr


def _horizontal_interpolate_numpy(
    values,
    *,
    source_grid,
    source_pl,
    resolved_target: dict,
    method: str,
    shape_preserving: bool,
    polar_mode: str,
    axis: int | tuple[int, int] | None,
    average_radius: int,
    fallback_radius: int,
    source_mask,
    target_mask,
    missing_value,
    missing_mode: str | None = None,
) -> np.ndarray:
    arr = np.asarray(values)
    nloen = _resolve_source_pl(source_pl=source_pl, source_grid=source_grid, attrs=None)
    source_shape, src_lats, src_lons = _resolve_numpy_source_geometry(
        source_pl=nloen,
        source_grid=source_grid,
        values=arr,
    )
    tgt_shape = resolved_target["shape"]
    tgt_mask_arr = _extract_target_mask_array(target_mask, tgt_shape)
    disk_mask = resolved_target.get("disk_mask")
    if disk_mask is not None:
        tgt_mask_arr = disk_mask if tgt_mask_arr is None else (tgt_mask_arr & disk_mask)
    moved, leading_shape, original_axes = _move_source_to_end(
        arr,
        source_shape,
        axis,
    )
    out_dtype = np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)
    if not moved.flags.c_contiguous:
        moved = np.ascontiguousarray(moved, dtype=out_dtype)
    flat: np.ndarray = moved.reshape((-1, int(np.prod(source_shape))))
    if flat.shape[0] == 0:
        empty = np.empty(leading_shape + tgt_shape, dtype=out_dtype)
        if original_axes is None:
            return empty
        return _move_horizontal_from_end(empty, tgt_shape, original_axes, len(source_shape))
    flat_mask = _prepare_numpy_source_mask(
        source_mask,
        values=arr,
        source_shape=source_shape,
        axis=axis,
        flat_count=flat.shape[0],
    )
    use_masked = _should_use_masked_engine(
        method=method,
        source_mask=source_mask,
        target_mask=target_mask,
        missing_value=missing_value,
        fallback_radius=fallback_radius,
        missing_mode=missing_mode,
        source_grid=source_grid,
        src_lats=src_lats,
    )
    if not use_masked and missing_mode is not None and not np.isfinite(flat).all():
        use_masked = True
    eff_missing_mode = missing_mode or "renormalize"
    normalized_method = _normalize_method(method)
    mono = bool(shape_preserving or _method_implies_shape_preserving(method))
    kslw = int(average_radius) if normalized_method in {"nearest", "average"} else 1
    kernel = _select_horizontal_kernel(method)
    batch_kernel = _select_horizontal_batch_kernel(method)

    use_prepared_masked = (
        use_masked
        and horizontal_masked_regular_kernel is _ORIG_MASKED_SINGLE
        and horizontal_masked_regular_kernel_batch is _ORIG_MASKED_BATCH
    )
    use_prepared_regular = (
        not use_masked
        and normalized_method not in {"nearest", "average"}
        and kernel is _ORIG_REGULAR_SINGLE
        and batch_kernel is _ORIG_REGULAR_BATCH
    )
    use_prepared_halo = (
        not use_masked
        and normalized_method in {"nearest", "average"}
        and kernel is _ORIG_HALO_SINGLE
        and batch_kernel is _ORIG_HALO_BATCH
    )

    if use_prepared_masked or use_prepared_regular or use_prepared_halo:
        flip_lat, flip_lon, drop_seam, src_lats_rad, lon0, nloen_i32, nsrc_n = (
            _prepare_source_for_prepared_kernels(
                src_lats=src_lats, src_lons=src_lons, nloen=nloen
            )
        )
        nextafter_lon = normalized_method in {"nearest", "average"}
        flat_tgt_lats_rad, flat_tgt_lons_rad = _target_rad_arrays(
            resolved_target, lon0=lon0, nextafter_lon=nextafter_lon
        )
        flat_tgt_mask = (
            None
            if tgt_mask_arr is None
            else np.ascontiguousarray(tgt_mask_arr.reshape(-1), dtype=bool)
        )
        fields_c: np.ndarray
        mask_c: np.ndarray | None
        if nloen is None and (flip_lat or flip_lon or drop_seam):
            reg = _apply_regular_orient(
                flat.reshape((flat.shape[0],) + source_shape), flip_lat, flip_lon, drop_seam
            )
            fields_c = np.ascontiguousarray(reg, dtype=out_dtype).reshape((flat.shape[0], nsrc_n))
            if flat_mask is not None:
                if flat_mask.ndim == 1:
                    mreg = _apply_regular_orient(
                        flat_mask.reshape(source_shape), flip_lat, flip_lon, drop_seam
                    )
                    mask_c = np.ascontiguousarray(mreg, dtype=bool).reshape(-1)
                else:
                    mreg = _apply_regular_orient(
                        flat_mask.reshape((flat_mask.shape[0],) + source_shape),
                        flip_lat,
                        flip_lon,
                        drop_seam,
                    )
                    mask_c = np.ascontiguousarray(mreg, dtype=bool).reshape((flat_mask.shape[0], nsrc_n))
            else:
                mask_c = None
        else:
            fields_c = (
                flat
                if (flat.dtype == out_dtype and flat.flags.c_contiguous)
                else np.ascontiguousarray(flat, dtype=out_dtype)
            )
            mask_c = None if flat_mask is None else np.ascontiguousarray(flat_mask, dtype=bool)

        if use_prepared_masked:
            norm_m = _normalize_any_method(normalized_method)
            if fields_c.shape[0] == 1:
                sm1 = None if mask_c is None else (mask_c if mask_c.ndim == 1 else mask_c[0])
                out = _horizontal_masked_regular_kernel_single_prepared(
                    fields_c[0],
                    nloen_i32,
                    src_lats_rad,
                    flat_tgt_lats_rad,
                    flat_tgt_lons_rad,
                    tgt_shape,
                    normalized_method=norm_m,
                    monotonic=mono,
                    kslwide=kslw,
                    flat_src_mask=sm1,
                    flat_tgt_mask=flat_tgt_mask,
                    missing_value=missing_value,
                    fallback_radius=fallback_radius,
                    fill_value=float("nan"),
                    missing_mode=eff_missing_mode,
                ).reshape((1,) + tgt_shape)
            else:
                out = _horizontal_masked_regular_kernel_batch_prepared(
                    fields_c,
                    nloen_i32,
                    src_lats_rad,
                    flat_tgt_lats_rad,
                    flat_tgt_lons_rad,
                    tgt_shape,
                    normalized_method=norm_m,
                    monotonic=mono,
                    kslwide=kslw,
                    flat_src_mask=mask_c,
                    flat_tgt_mask=flat_tgt_mask,
                    missing_value=missing_value,
                    fallback_radius=fallback_radius,
                    fill_value=float("nan"),
                    missing_mode=eff_missing_mode,
                )
        elif use_prepared_regular:
            norm_m = _normalize_regular_method(normalized_method)
            norm_p = _normalize_polar_mode(polar_mode)
            if fields_c.shape[0] == 1:
                out = _horizontal_regular_kernel_single_prepared(
                    fields_c[0],
                    nloen_i32,
                    src_lats_rad,
                    flat_tgt_lats_rad,
                    flat_tgt_lons_rad,
                    tgt_shape,
                    normalized_method=norm_m,
                    monotonic=mono,
                    normalized_polar=norm_p,
                ).reshape((1,) + tgt_shape)
            else:
                out = _horizontal_regular_kernel_batch_prepared(
                    fields_c,
                    nloen_i32,
                    src_lats_rad,
                    flat_tgt_lats_rad,
                    flat_tgt_lons_rad,
                    tgt_shape,
                    normalized_method=norm_m,
                    monotonic=mono,
                    normalized_polar=norm_p,
                )
        else:
            norm_m = _normalize_halo_method(normalized_method)
            radius = int(average_radius)
            if radius <= 0:
                raise ValueError("average_radius must be positive for nearest/average interpolation")
            if fields_c.shape[0] == 1:
                out = _horizontal_halo_kernel_single_prepared(
                    fields_c[0],
                    nloen_i32,
                    src_lats_rad,
                    flat_tgt_lats_rad,
                    flat_tgt_lons_rad,
                    tgt_shape,
                    normalized_method=norm_m,
                    kslwide=radius,
                ).reshape((1,) + tgt_shape)
            else:
                out = _horizontal_halo_kernel_batch_prepared(
                    fields_c,
                    nloen_i32,
                    src_lats_rad,
                    flat_tgt_lats_rad,
                    flat_tgt_lons_rad,
                    tgt_shape,
                    normalized_method=norm_m,
                    kslwide=radius,
                )
    else:
        tgt_lats, tgt_lons = _target_deg_arrays(resolved_target)
        if use_masked:
            if flat.shape[0] == 1:
                field_in = flat[0] if nloen is not None else flat[0].reshape(source_shape)
                if flat_mask is None:
                    mask_in = None
                elif flat_mask.ndim == 1:
                    mask_in = flat_mask if nloen is not None else flat_mask.reshape(source_shape)
                else:
                    mask_in = flat_mask[0] if nloen is not None else flat_mask[0].reshape(source_shape)
                out = horizontal_masked_regular_kernel(
                    field_in,
                    source_lats=src_lats,
                    source_lons=src_lons,
                    source_pl=nloen,
                    target_lats=tgt_lats,
                    target_lons=tgt_lons,
                    method=normalized_method,
                    monotonic=mono,
                    kslwide=kslw,
                    source_mask=mask_in,
                    target_mask=tgt_mask_arr,
                    missing_value=missing_value,
                    fallback_radius=fallback_radius,
                    missing_mode=eff_missing_mode,
                ).reshape((1,) + tgt_shape)
            else:
                batch_in = flat if nloen is not None else flat.reshape((flat.shape[0],) + source_shape)
                if flat_mask is None:
                    mask_in = None
                elif flat_mask.ndim == 1:
                    mask_in = flat_mask if nloen is not None else flat_mask.reshape(source_shape)
                else:
                    mask_in = (
                        flat_mask
                        if nloen is not None
                        else flat_mask.reshape((flat_mask.shape[0],) + source_shape)
                    )
                out = horizontal_masked_regular_kernel_batch(
                    batch_in,
                    source_lats=src_lats,
                    source_lons=src_lons,
                    source_pl=nloen,
                    target_lats=tgt_lats,
                    target_lons=tgt_lons,
                    method=normalized_method,
                    monotonic=mono,
                    kslwide=kslw,
                    source_mask=mask_in,
                    target_mask=tgt_mask_arr,
                    missing_value=missing_value,
                    fallback_radius=fallback_radius,
                    missing_mode=eff_missing_mode,
                )
        elif flat.shape[0] == 1:
            field_in = flat[0] if nloen is not None else flat[0].reshape(source_shape)
            out = kernel(
                field_in,
                source_lats=src_lats,
                source_lons=src_lons,
                source_pl=nloen,
                target_lats=tgt_lats,
                target_lons=tgt_lons,
                method=normalized_method,
                **_regular_kwargs(method, shape_preserving, polar_mode),
                **_halo_kwargs(method, average_radius),
            ).reshape((1,) + tgt_shape)
        else:
            batch_in = flat if nloen is not None else flat.reshape((flat.shape[0],) + source_shape)
            out = batch_kernel(
                batch_in,
                source_lats=src_lats,
                source_lons=src_lons,
                source_pl=nloen,
                target_lats=tgt_lats,
                target_lons=tgt_lons,
                method=normalized_method,
                **_regular_kwargs(method, shape_preserving, polar_mode),
                **_halo_kwargs(method, average_radius),
            )
    if not use_masked and tgt_mask_arr is not None:
        out = np.where(tgt_mask_arr.reshape((1,) + tgt_shape), out, out_dtype.type(np.nan))
    if out.dtype != out_dtype:
        out = np.asarray(out, dtype=out_dtype)
    result = out.reshape(leading_shape + tgt_shape)
    if original_axes is None:
        return result
    return _move_horizontal_from_end(result, tgt_shape, original_axes, len(source_shape))


def _horizontal_interpolate_data_array(
    obj: xr.DataArray,
    *,
    resolved_target: dict,
    method: str,
    source_grid: GridLike | None,
    source_pl,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    average_radius: int = 1,
    fallback_radius: int = 0,
    shape_preserving: bool = False,
    polar_mode: str = "legacy",
    source_mask=None,
    target_mask=None,
    missing_value=None,
    missing_mode: str | None = None,
    pre_resolved_source: dict | None = None,
) -> xr.DataArray:
    source = (
        pre_resolved_source
        if pre_resolved_source is not None
        else _resolve_xarray_source(
            obj,
            source_grid=source_grid,
            source_pl=source_pl,
        )
    )
    leading_dims = [str(dim) for dim in obj.dims if dim not in source["dims"]]
    target_transpose_dims = (*leading_dims, *source["dims"])
    transposed = obj if obj.dims == target_transpose_dims else obj.transpose(*target_transpose_dims)
    src_lats = source["lats"]
    src_lons = source["lons"]
    nloen = source["pl"]
    target_grid = resolved_target["grid"]
    tgt_shape = resolved_target["shape"]
    tgt_mask_arr = _extract_target_mask_array(target_mask, tgt_shape)
    disk_mask = resolved_target.get("disk_mask")
    if disk_mask is not None:
        tgt_mask_arr = disk_mask if tgt_mask_arr is None else (tgt_mask_arr & disk_mask)
    leading_chunks = _resolve_named_chunks(transposed, leading_dims, chunks)
    prepared_mask = _prepare_xarray_source_mask(source_mask, transposed, source, leading_dims)
    out_shape = transposed.shape[: len(leading_dims)] + tgt_shape
    out_dtype = np.dtype(np.float32) if transposed.dtype == np.float32 else np.dtype(np.float64)
    use_masked = _should_use_masked_engine(
        method=method,
        source_mask=source_mask,
        target_mask=target_mask,
        missing_value=missing_value,
        fallback_radius=fallback_radius,
        missing_mode=missing_mode,
        source_grid=source_grid,
        src_lats=src_lats,
        attrs=obj.attrs,
    )
    data_arr = np.asarray(transposed.values)
    if not use_masked and missing_mode is not None and not np.isfinite(data_arr).all():
        use_masked = True
    eff_missing_mode = missing_mode or "renormalize"
    normalized_method = _normalize_method(method)
    mono = bool(shape_preserving or _method_implies_shape_preserving(method))
    kslw = int(average_radius) if normalized_method in {"nearest", "average"} else 1
    kernel = _select_horizontal_kernel(method)
    batch_kernel = _select_horizontal_batch_kernel(method)

    use_prepared_masked = (
        use_masked
        and horizontal_masked_regular_kernel is _ORIG_MASKED_SINGLE
        and horizontal_masked_regular_kernel_batch is _ORIG_MASKED_BATCH
    )
    use_prepared_regular = (
        not use_masked
        and normalized_method not in {"nearest", "average"}
        and kernel is _ORIG_REGULAR_SINGLE
        and batch_kernel is _ORIG_REGULAR_BATCH
    )
    use_prepared_halo = (
        not use_masked
        and normalized_method in {"nearest", "average"}
        and kernel is _ORIG_HALO_SINGLE
        and batch_kernel is _ORIG_HALO_BATCH
    )
    use_prepared = use_prepared_masked or use_prepared_regular or use_prepared_halo

    if use_prepared:
        flip_lat, flip_lon, drop_seam, src_lats_rad, lon0, nloen_i32, nsrc_n = (
            _prepare_source_for_prepared_kernels(
                src_lats=src_lats, src_lons=src_lons, nloen=nloen
            )
        )
        nextafter_lon = normalized_method in {"nearest", "average"}
        flat_tgt_lats_rad, flat_tgt_lons_rad = _target_rad_arrays(
            resolved_target, lon0=lon0, nextafter_lon=nextafter_lon
        )
        flat_tgt_mask = (
            None
            if tgt_mask_arr is None
            else np.ascontiguousarray(tgt_mask_arr.reshape(-1), dtype=bool)
        )
        norm_m_masked = _normalize_any_method(normalized_method) if use_prepared_masked else ""
        norm_m_reg = _normalize_regular_method(normalized_method) if use_prepared_regular else ""
        norm_p_reg = _normalize_polar_mode(polar_mode) if use_prepared_regular else ""
        norm_m_halo = _normalize_halo_method(normalized_method) if use_prepared_halo else ""
        if use_prepared_halo and kslw <= 0:
            raise ValueError("average_radius must be positive for nearest/average interpolation")
        tgt_lats_deg = None
        tgt_lons_deg = None
    else:
        tgt_lats_deg, tgt_lons_deg = _target_deg_arrays(resolved_target)

    if not leading_dims:
        if use_prepared:
            if nloen is None and (flip_lat or flip_lon or drop_seam):
                field_c = np.ascontiguousarray(
                    _apply_regular_orient(data_arr, flip_lat, flip_lon, drop_seam),
                    dtype=out_dtype,
                ).reshape(-1)
            else:
                field_c = (
                    data_arr.reshape(-1)
                    if (data_arr.dtype == out_dtype and data_arr.flags.c_contiguous)
                    else np.ascontiguousarray(data_arr, dtype=out_dtype).reshape(-1)
                )
            if use_prepared_masked:
                src_mask_arr = (
                    None
                    if prepared_mask is None
                    else np.asarray(
                        prepared_mask.values if is_dataarray(prepared_mask) else prepared_mask,
                        dtype=bool,
                    )
                )
                if src_mask_arr is not None:
                    if nloen is None and (flip_lat or flip_lon or drop_seam):
                        src_mask_arr = _apply_regular_orient(
                            src_mask_arr, flip_lat, flip_lon, drop_seam
                        )
                    src_mask_arr = np.ascontiguousarray(src_mask_arr, dtype=bool).reshape(-1)
                out_values = _horizontal_masked_regular_kernel_single_prepared(
                    field_c,
                    nloen_i32,
                    src_lats_rad,
                    flat_tgt_lats_rad,
                    flat_tgt_lons_rad,
                    tgt_shape,
                    normalized_method=norm_m_masked,
                    monotonic=mono,
                    kslwide=kslw,
                    flat_src_mask=src_mask_arr,
                    flat_tgt_mask=flat_tgt_mask,
                    missing_value=missing_value,
                    fallback_radius=fallback_radius,
                    fill_value=float("nan"),
                    missing_mode=eff_missing_mode,
                )
            elif use_prepared_regular:
                out_values = _horizontal_regular_kernel_single_prepared(
                    field_c,
                    nloen_i32,
                    src_lats_rad,
                    flat_tgt_lats_rad,
                    flat_tgt_lons_rad,
                    tgt_shape,
                    normalized_method=norm_m_reg,
                    monotonic=mono,
                    normalized_polar=norm_p_reg,
                )
                if tgt_mask_arr is not None:
                    out_values = np.where(tgt_mask_arr, out_values, out_dtype.type(np.nan))
            else:
                out_values = _horizontal_halo_kernel_single_prepared(
                    field_c,
                    nloen_i32,
                    src_lats_rad,
                    flat_tgt_lats_rad,
                    flat_tgt_lons_rad,
                    tgt_shape,
                    normalized_method=norm_m_halo,
                    kslwide=kslw,
                )
                if tgt_mask_arr is not None:
                    out_values = np.where(tgt_mask_arr, out_values, out_dtype.type(np.nan))
        else:
            field = _native_source_field(data_arr, nloen)
            if use_masked:
                src_mask_arr = (
                    None
                    if prepared_mask is None
                    else np.asarray(
                        prepared_mask.values if is_dataarray(prepared_mask) else prepared_mask,
                        dtype=bool,
                    )
                )
                if src_mask_arr is not None and nloen is not None:
                    src_mask_arr = src_mask_arr.reshape(int(nloen.sum()))
                out_values = horizontal_masked_regular_kernel(
                    field,
                    source_lats=src_lats,
                    source_lons=src_lons,
                    source_pl=nloen,
                    target_lats=tgt_lats_deg,
                    target_lons=tgt_lons_deg,
                    method=normalized_method,
                    monotonic=mono,
                    kslwide=kslw,
                    source_mask=src_mask_arr,
                    target_mask=tgt_mask_arr,
                    missing_value=missing_value,
                    fallback_radius=fallback_radius,
                    missing_mode=eff_missing_mode,
                )
            else:
                out_values = kernel(
                    field,
                    source_lats=src_lats,
                    source_lons=src_lons,
                    source_pl=nloen,
                    target_lats=tgt_lats_deg,
                    target_lons=tgt_lons_deg,
                    method=normalized_method,
                    **_regular_kwargs(method, shape_preserving, polar_mode),
                    **_halo_kwargs(method, average_radius),
                )
                if tgt_mask_arr is not None:
                    out_values = np.where(tgt_mask_arr, out_values, out_dtype.type(np.nan))
    else:
        leading_shape = transposed.shape[: len(leading_dims)]
        chunk_sizes = leading_chunks or tuple(transposed.sizes[dim] for dim in leading_dims)
        slices = list(_iter_leading_slices(leading_shape, chunk_sizes))
        single_chunk = len(slices) == 1
        out_buf: np.ndarray | None = None if single_chunk else np.empty(out_shape, dtype=out_dtype)
        packed_size = int(nloen.sum()) if nloen is not None else 0
        n_hdims = len(source["dims"])
        trailing_slices = (slice(None),) * n_hdims
        tgt_slices = (slice(None),) * len(tgt_shape)
        for leading_slice in slices:
            block = data_arr[leading_slice + trailing_slices]
            if nloen is not None:
                flat = block.reshape((-1, packed_size))
            else:
                flat = block.reshape((-1, src_lats.size, src_lons.size))
            block_mask = _mask_for_xarray_block_native(prepared_mask, leading_slice, flat.shape)
            if use_prepared:
                if nloen is None and (flip_lat or flip_lon or drop_seam):
                    fields_c = np.ascontiguousarray(
                        _apply_regular_orient(flat, flip_lat, flip_lon, drop_seam),
                        dtype=out_dtype,
                    ).reshape((flat.shape[0], nsrc_n))
                    if block_mask is not None:
                        mask_c = np.ascontiguousarray(
                            _apply_regular_orient(block_mask, flip_lat, flip_lon, drop_seam),
                            dtype=bool,
                        )
                        mask_c = (
                            mask_c.reshape(-1)
                            if mask_c.ndim == 2
                            else mask_c.reshape((mask_c.shape[0], nsrc_n))
                        )
                    else:
                        mask_c = None
                else:
                    fields_c = (
                        flat.reshape((flat.shape[0], nsrc_n))
                        if (flat.dtype == out_dtype and flat.flags.c_contiguous)
                        else np.ascontiguousarray(flat, dtype=out_dtype).reshape((flat.shape[0], nsrc_n))
                    )
                    if block_mask is None:
                        mask_c = None
                    elif nloen is None:
                        mask_c = np.ascontiguousarray(block_mask, dtype=bool)
                        mask_c = (
                            mask_c.reshape(-1)
                            if mask_c.ndim == 2
                            else mask_c.reshape((mask_c.shape[0], nsrc_n))
                        )
                    else:
                        mask_c = np.ascontiguousarray(block_mask, dtype=bool)

                if use_prepared_masked:
                    if fields_c.shape[0] == 1:
                        sm1 = None if mask_c is None else (mask_c if mask_c.ndim == 1 else mask_c[0])
                        block_out = _horizontal_masked_regular_kernel_single_prepared(
                            fields_c[0],
                            nloen_i32,
                            src_lats_rad,
                            flat_tgt_lats_rad,
                            flat_tgt_lons_rad,
                            tgt_shape,
                            normalized_method=norm_m_masked,
                            monotonic=mono,
                            kslwide=kslw,
                            flat_src_mask=sm1,
                            flat_tgt_mask=flat_tgt_mask,
                            missing_value=missing_value,
                            fallback_radius=fallback_radius,
                            fill_value=float("nan"),
                            missing_mode=eff_missing_mode,
                        ).reshape((1,) + tgt_shape)
                    else:
                        block_out = _horizontal_masked_regular_kernel_batch_prepared(
                            fields_c,
                            nloen_i32,
                            src_lats_rad,
                            flat_tgt_lats_rad,
                            flat_tgt_lons_rad,
                            tgt_shape,
                            normalized_method=norm_m_masked,
                            monotonic=mono,
                            kslwide=kslw,
                            flat_src_mask=mask_c,
                            flat_tgt_mask=flat_tgt_mask,
                            missing_value=missing_value,
                            fallback_radius=fallback_radius,
                            fill_value=float("nan"),
                            missing_mode=eff_missing_mode,
                        )
                elif use_prepared_regular:
                    if fields_c.shape[0] == 1:
                        block_out = _horizontal_regular_kernel_single_prepared(
                            fields_c[0],
                            nloen_i32,
                            src_lats_rad,
                            flat_tgt_lats_rad,
                            flat_tgt_lons_rad,
                            tgt_shape,
                            normalized_method=norm_m_reg,
                            monotonic=mono,
                            normalized_polar=norm_p_reg,
                        ).reshape((1,) + tgt_shape)
                    else:
                        block_out = _horizontal_regular_kernel_batch_prepared(
                            fields_c,
                            nloen_i32,
                            src_lats_rad,
                            flat_tgt_lats_rad,
                            flat_tgt_lons_rad,
                            tgt_shape,
                            normalized_method=norm_m_reg,
                            monotonic=mono,
                            normalized_polar=norm_p_reg,
                        )
                else:
                    if fields_c.shape[0] == 1:
                        block_out = _horizontal_halo_kernel_single_prepared(
                            fields_c[0],
                            nloen_i32,
                            src_lats_rad,
                            flat_tgt_lats_rad,
                            flat_tgt_lons_rad,
                            tgt_shape,
                            normalized_method=norm_m_halo,
                            kslwide=kslw,
                        ).reshape((1,) + tgt_shape)
                    else:
                        block_out = _horizontal_halo_kernel_batch_prepared(
                            fields_c,
                            nloen_i32,
                            src_lats_rad,
                            flat_tgt_lats_rad,
                            flat_tgt_lons_rad,
                            tgt_shape,
                            normalized_method=norm_m_halo,
                            kslwide=kslw,
                        )
            elif use_masked:
                if flat.shape[0] == 1:
                    single_mask = (
                        None
                        if block_mask is None
                        else (block_mask if block_mask.ndim == flat.ndim - 1 else block_mask[0])
                    )
                    block_out = horizontal_masked_regular_kernel(
                        flat[0],
                        source_lats=src_lats,
                        source_lons=src_lons,
                        source_pl=nloen,
                        target_lats=tgt_lats_deg,
                        target_lons=tgt_lons_deg,
                        method=normalized_method,
                        monotonic=mono,
                        kslwide=kslw,
                        source_mask=single_mask,
                        target_mask=tgt_mask_arr,
                        missing_value=missing_value,
                        fallback_radius=fallback_radius,
                        missing_mode=eff_missing_mode,
                    ).reshape((1,) + tgt_shape)
                else:
                    block_out = horizontal_masked_regular_kernel_batch(
                        flat,
                        source_lats=src_lats,
                        source_lons=src_lons,
                        source_pl=nloen,
                        target_lats=tgt_lats_deg,
                        target_lons=tgt_lons_deg,
                        method=normalized_method,
                        monotonic=mono,
                        kslwide=kslw,
                        source_mask=block_mask,
                        target_mask=tgt_mask_arr,
                        missing_value=missing_value,
                        fallback_radius=fallback_radius,
                        missing_mode=eff_missing_mode,
                    )
            elif flat.shape[0] == 1:
                block_out = kernel(
                    flat[0],
                    source_lats=src_lats,
                    source_lons=src_lons,
                    source_pl=nloen,
                    target_lats=tgt_lats_deg,
                    target_lons=tgt_lons_deg,
                    method=normalized_method,
                    **_regular_kwargs(method, shape_preserving, polar_mode),
                    **_halo_kwargs(method, average_radius),
                ).reshape((1,) + tgt_shape)
            else:
                block_out = batch_kernel(
                    flat,
                    source_lats=src_lats,
                    source_lons=src_lons,
                    source_pl=nloen,
                    target_lats=tgt_lats_deg,
                    target_lons=tgt_lons_deg,
                    method=normalized_method,
                    **_regular_kwargs(method, shape_preserving, polar_mode),
                    **_halo_kwargs(method, average_radius),
                )
            if not use_masked and tgt_mask_arr is not None:
                block_out = np.where(
                    tgt_mask_arr.reshape((1,) + tgt_shape), block_out, out_dtype.type(np.nan)
                )
            reshaped = block_out.reshape(block.shape[:-n_hdims] + tgt_shape)
            if single_chunk:
                out_buf = reshaped
            else:
                assert out_buf is not None
                out_buf[leading_slice + tgt_slices] = reshaped
        assert out_buf is not None
        out_values = out_buf

    target_dims, coords = _target_dims_and_coords(
        obj,
        leading_dims,
        resolved_target,
        target_grid=target_grid,
    )
    attrs = _output_attrs(
        obj.attrs,
        source_grid=source_grid,
        target_grid=target_grid,
        method=method,
        chunks=chunks,
        keep_attrs=keep_attrs,
    )
    xr = import_xarray()
    return xr.DataArray(out_values, dims=target_dims, coords=coords, name=obj.name, attrs=attrs)


def _horizontal_interpolate_dataset(
    obj: xr.Dataset,
    *,
    resolved_target: dict,
    validated_sources: dict[str, dict | None],
    method: str,
    source_grid: GridLike | None,
    source_pl,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    average_radius: int,
    fallback_radius: int,
    shape_preserving: bool,
    polar_mode: str,
    variables,
    skip_non_horizontal: bool,
    source_mask,
    target_mask,
    missing_value,
    missing_mode: str | None = None,
) -> xr.Dataset:
    selected_set = set(obj.data_vars) if variables is None else {str(v) for v in variables}
    xr = import_xarray()
    out = xr.Dataset(attrs=clear_grid_grib_attrs(obj.attrs) if keep_attrs else {})
    ds_refs = _referenced_grid_mapping_names(obj)
    for name, data_array in obj.data_vars.items():
        if name not in selected_set:
            out[name] = data_array
            continue
        pre_source = validated_sources.get(str(name))
        if pre_source is None:
            if is_grid_mapping_coord(name, data_array, referenced_names=ds_refs):
                continue
            out[name] = _strip_grid_mapping_coords(data_array, referenced_names=ds_refs)
            continue
        out[name] = _horizontal_interpolate_data_array(
            data_array,
            resolved_target=resolved_target,
            method=method,
            source_grid=source_grid,
            source_pl=source_pl,
            chunks=chunks,
            keep_attrs=keep_attrs,
            average_radius=average_radius,
            fallback_radius=fallback_radius,
            shape_preserving=shape_preserving,
            polar_mode=polar_mode,
            source_mask=source_mask,
            target_mask=target_mask,
            missing_value=missing_value,
            missing_mode=missing_mode,
            pre_resolved_source=pre_source,
        )
    return out


def _resolve_target(
    *,
    target_lats,
    target_lons,
    target_grid: GridLike | None,
) -> dict:
    if target_grid is None:
        if target_lats is None or target_lons is None:
            raise ValueError("target_lats/target_lons or target_grid is required")
        lats_arr = np.asarray(target_lats, dtype=np.float64)
        lons_arr = np.asarray(target_lons, dtype=np.float64)
        if lats_arr.shape != lons_arr.shape:
            raise ValueError("target_lats and target_lons must have matching shapes")
        return {
            "lats": lats_arr,
            "lons": lons_arr,
            "shape": lats_arr.shape,
            "grid": None,
            "rad_cache": {},
        }
    if target_lats is not None or target_lons is not None:
        raise ValueError("pass either target_grid or target_lats/target_lons, not both")
    grid = (
        target_grid
        if isinstance(
            target_grid,
            (
                GaussianGrid,
                RegularLatLonGrid,
                ProjectedGrid,
                UnstructuredGrid,
                CurvilinearGrid,
                CubedSphereGrid,
            ),
        )
        else parse_grid(target_grid)
    )
    if isinstance(grid, (UnstructuredGrid, CurvilinearGrid, CubedSphereGrid)):
        lats = grid.lat_values()
        lons = grid.lon_values()
        return {"lats": lats, "lons": lons, "shape": lats.shape, "grid": grid, "rad_cache": {}}
    if isinstance(grid, ProjectedGrid):
        lats_2d, lons_2d, _, _, _ = grid.latlon_and_rotation()
        disk_mask = None
        safe_lats = lats_2d
        safe_lons = lons_2d
        if grid.projection == "space_view":
            valid = np.isfinite(lats_2d) & np.isfinite(lons_2d)
            if not bool(valid.all()):
                disk_mask = valid
                safe_lats = np.where(valid, lats_2d, 0.0)
                safe_lons = np.where(valid, lons_2d, 0.0)
        return {
            "lats": safe_lats,
            "lons": safe_lons,
            "shape": lats_2d.shape,
            "grid": grid,
            "disk_mask": disk_mask,
            "rad_cache": {},
        }
    if isinstance(grid, RegularLatLonGrid):
        lats, lons = _regular_latlon_axes_ro(grid)
        return {
            "lats": None,
            "lons": None,
            "lats_1d": lats,
            "lons_1d": lons,
            "shape": (int(lats.size), int(lons.size)),
            "grid": grid,
            "rad_cache": {},
        }
    if not isinstance(grid, GaussianGrid):
        raise ValueError(f"unsupported target grid for regular horizontal interpolation: {grid!r}")
    if grid.is_reduced:
        assert grid.pl is not None
        target_lats_1d = _packed_latitudes_ro(grid)
        target_lons_1d = _packed_longitudes_ro(grid)
        return {
            "lats": target_lats_1d,
            "lons": target_lons_1d,
            "shape": (grid.size,),
            "grid": grid,
            "rad_cache": {},
        }
    lats = _gaussian_latitudes_ecmwf_ro(grid.nlat)
    lons = _regular_longitudes_ro(grid.work_nlon)
    return {
        "lats": None,
        "lons": None,
        "lats_1d": lats,
        "lons_1d": lons,
        "shape": (int(lats.size), int(lons.size)),
        "grid": grid,
        "rad_cache": {},
    }


def _normalize_method(method: str) -> str:
    normalized = str(method).lower().replace("-", "_")
    aliases = {
        "4": "bilinear",
        "fpint4": "bilinear",
        "fpint4x": "bilinear",
        "linear": "bilinear",
        "12": "quadratic12",
        "fpint12": "quadratic12",
        "fpint12_monotonic": "quadratic12",
        "monotonic": "quadratic12",
        "monotonic12": "quadratic12",
        "quadratic12_monotonic": "quadratic12",
        "quadratic": "quadratic12",
        "bicubic_qm": "cubic_qm",
        "laqmlimiter": "cubic_qm",
        "cubic": "cubic_qm",
        "bicubic": "cubic_qm",
        "laitri_weno": "weno",
        "cubic_weno": "weno",
        "nearest_neighbour": "nearest",
        "nearest_neighbor": "nearest",
        "fpnear": "nearest",
        "avg": "average",
        "fpavg": "average",
        "masked_average": "average",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in {"nearest", "bilinear", "quadratic12", "cubic_qm", "weno", "average"}:
        raise ValueError(
            "method must be 'nearest', 'bilinear', 'quadratic12', 'cubic_qm', 'weno', or 'average'"
        )
    return normalized


def _method_implies_shape_preserving(method: str) -> bool:
    normalized = str(method).lower().replace("-", "_")
    return normalized in {
        "fpint12_monotonic",
        "monotonic",
        "monotonic12",
        "quadratic12_monotonic",
    }


def _validate_source_mask_method(method: str, source_mask) -> None:
    if source_mask is None:
        return
    _normalize_method(method)


def _select_horizontal_kernel(method: str):
    normalized = _normalize_method(method)
    if normalized in {"nearest", "average"}:
        return horizontal_halo_kernel
    return horizontal_regular_kernel


def _select_horizontal_batch_kernel(method: str):
    normalized = _normalize_method(method)
    if normalized in {"nearest", "average"}:
        return horizontal_halo_kernel_batch
    return horizontal_regular_kernel_batch


def _halo_kwargs(method: str, average_radius: int) -> dict:
    if _normalize_method(method) not in {"nearest", "average"}:
        return {}
    radius = int(average_radius)
    if radius <= 0:
        raise ValueError("average_radius must be positive for nearest/average interpolation")
    return {"kslwide": radius}


def _regular_kwargs(method: str, shape_preserving: bool, polar_mode: str = "legacy") -> dict:
    normalized = _normalize_method(method)
    if normalized in {"nearest", "average"}:
        return {}
    kwargs: dict = {"polar_mode": polar_mode}
    if normalized == "quadratic12":
        kwargs["monotonic"] = bool(shape_preserving or _method_implies_shape_preserving(method))
    return kwargs


def _resolve_pundef(missing_value) -> float:
    _ = missing_value
    return 1.0e20


def _prepare_numpy_source_mask(
    source_mask,
    *,
    values: np.ndarray,
    source_shape: tuple[int, ...],
    axis,
    flat_count: int,
) -> np.ndarray | None:
    if source_mask is None:
        return None
    mask = np.asarray(source_mask, dtype=bool)
    if mask.shape == source_shape:
        return mask.reshape((int(np.prod(source_shape)),))
    if mask.shape == values.shape:
        moved, _, _ = _move_source_to_end(mask, source_shape, axis)
        return moved.reshape((flat_count, int(np.prod(source_shape))))
    raise ValueError(
        "source_mask must have the horizontal source shape or the same shape as values"
    )


def _prepare_xarray_source_mask(
    source_mask,
    transposed: xr.DataArray,
    source: dict,
    leading_dims: list[str],
):
    if source_mask is None:
        return None
    if is_dataarray(source_mask):
        allowed_dims = tuple(leading_dims) + tuple(source["dims"])
        extra = set(source_mask.dims) - set(allowed_dims)
        if extra:
            raise ValueError(
                f"source_mask contains unsupported dimensions: {sorted(str(d) for d in extra)}"
            )
        return source_mask.transpose(*[dim for dim in allowed_dims if dim in source_mask.dims])
    mask = np.asarray(source_mask, dtype=bool)
    source_shape = tuple(transposed.sizes[dim] for dim in source["dims"])
    full_shape = tuple(transposed.sizes[dim] for dim in leading_dims) + source_shape
    if mask.shape not in {source_shape, full_shape}:
        raise ValueError(
            "source_mask must have horizontal source dimensions or the same shape as values"
        )
    return mask


def _mask_for_xarray_block_native(
    prepared_mask,
    leading_slice: tuple[slice, ...],
    flat_shape: tuple[int, ...],
) -> np.ndarray | None:
    """Return a zero-broadcast boolean mask matching either shared horizontal shape
    or per-field batch shape ``flat_shape`` without unnecessary tiling."""
    if prepared_mask is None:
        return None
    horiz_shape = flat_shape[1:]
    if is_dataarray(prepared_mask):
        if prepared_mask.ndim == len(leading_slice) + len(horiz_shape):
            mask = prepared_mask.values[leading_slice + tuple(slice(None) for _ in horiz_shape)]
            return np.asarray(mask, dtype=bool).reshape(flat_shape)
        return np.asarray(prepared_mask.values, dtype=bool).reshape(horiz_shape)
    mask_arr = np.asarray(prepared_mask, dtype=bool)
    if mask_arr.shape == horiz_shape:
        return mask_arr
    if mask_arr.ndim == len(leading_slice) + len(horiz_shape):
        sliced = mask_arr[leading_slice + tuple(slice(None) for _ in horiz_shape)]
        return sliced.reshape(flat_shape)
    if mask_arr.size == int(np.prod(flat_shape)):
        return mask_arr.reshape(flat_shape)
    raise ValueError("source_mask shape is not compatible with the current xarray chunk")


def _mask_for_xarray_block(prepared_mask, leading_slice: tuple[slice, ...], flat_shape: tuple[int, ...]):
    if prepared_mask is None:
        return None
    if is_dataarray(prepared_mask):
        if prepared_mask.ndim == len(leading_slice) + len(flat_shape[1:]):
            mask = prepared_mask.values[leading_slice + tuple(slice(None) for _ in flat_shape[1:])]
        else:
            mask = prepared_mask.values
    else:
        mask = prepared_mask

    mask_arr = np.asarray(mask, dtype=bool)
    if mask_arr.shape == flat_shape[1:]:
        return np.broadcast_to(mask_arr.reshape((1, -1)), (flat_shape[0], int(np.prod(flat_shape[1:]))))
    if mask_arr.size == int(np.prod(flat_shape)):
        return mask_arr.reshape((flat_shape[0], int(np.prod(flat_shape[1:]))))
    raise ValueError("source_mask shape is not compatible with the current xarray chunk")


def _apply_source_mask_to_native_field(
    field: np.ndarray,
    source_mask,
    *,
    source_pl: np.ndarray | None,
    pundef: float,
) -> np.ndarray:
    if source_mask is None:
        return field
    val_dtype = np.float32 if np.asarray(field).dtype == np.float32 else np.float64
    field = np.asarray(field, dtype=val_dtype)
    mask = np.asarray(source_mask.values if is_dataarray(source_mask) else source_mask, dtype=bool)
    if source_pl is not None:
        mask = mask.reshape(int(source_pl.sum()))
    elif mask.shape != field.shape:
        mask = mask.reshape(field.shape)
    return np.where(mask & np.isfinite(field), field, val_dtype(pundef))


def _apply_flat_source_mask(field: np.ndarray, source_mask, pundef: float) -> np.ndarray:
    if source_mask is None:
        return field
    val_dtype = np.float32 if np.asarray(field).dtype == np.float32 else np.float64
    arr = np.asarray(field, dtype=val_dtype)
    mask = np.asarray(source_mask, dtype=bool)
    pundef_val = val_dtype(pundef)
    if arr.ndim == 1:
        if mask.shape != arr.shape:
            mask = mask.reshape(arr.shape)
        return np.where(mask & np.isfinite(arr), arr, pundef_val)
    flat_mask = mask.reshape((arr.shape[0], int(np.prod(arr.shape[1:]))))
    flat_arr = arr.reshape((arr.shape[0], int(np.prod(arr.shape[1:]))))
    masked = np.where(flat_mask & np.isfinite(flat_arr), flat_arr, pundef_val)
    return masked.reshape(arr.shape)


def _finalize_masked_output(
    values: np.ndarray,
    *,
    source_mask,
    target_mask,
    target_shape: tuple[int, ...],
    pundef: float,
) -> np.ndarray:
    if source_mask is None and target_mask is None:
        return values
    val_dtype = np.float32 if np.asarray(values).dtype == np.float32 else np.float64
    out = np.asarray(values, dtype=val_dtype).copy()
    out[np.abs(out) >= 1.0e10] = np.nan
    if target_mask is None:
        return out
    mask = np.asarray(target_mask.values if is_dataarray(target_mask) else target_mask, dtype=bool)
    if mask.shape != target_shape:
        raise ValueError(f"target_mask must have target horizontal shape {target_shape}, got {mask.shape}")
    broadcast_shape = (1,) * (out.ndim - len(target_shape)) + target_shape
    out = np.where(mask.reshape(broadcast_shape), out, val_dtype(np.nan))
    return out


def _validate_horizontal_request(
    values,
    *,
    source_grid,
    source_pl,
    resolved_target: dict,
    method: str,
    shape_preserving: bool,
    polar_mode: str = "legacy",
    axis: int | tuple[int, int] | None,
    chunks: dict[str, int] | None,
    variables,
    skip_non_horizontal: bool,
):
    norm_method = _normalize_method(method)
    resolved_shape_preserving = bool(shape_preserving or _method_implies_shape_preserving(method))
    if resolved_shape_preserving and norm_method not in {"quadratic12", "cubic_qm", "weno"}:
        raise ValueError(
            "shape_preserving=True is only supported with method='quadratic12', 'cubic_qm', or 'weno'"
        )
    if str(polar_mode).strip().lower().replace("-", "_") not in {
        "legacy",
        "guard",
        "default",
        "slextpol",
        "across_pole",
        "polar",
    }:
        raise ValueError(f"polar_mode must be 'legacy' or 'slextpol', got {polar_mode!r}")
    if resolved_target.get("lats_1d") is None:
        target_lats_arr = np.asarray(resolved_target["lats"])
        target_lons_arr = np.asarray(resolved_target["lons"])
        if target_lats_arr.shape != target_lons_arr.shape:
            raise ValueError("target_lats and target_lons must have matching shapes")
    if is_dataset(values):
        return _validate_dataset_request(
            values,
            source_grid=source_grid,
            source_pl=source_pl,
            chunks=chunks,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
        )
    if is_dataarray(values):
        return _validate_data_array_request(
            values, source_grid=source_grid, source_pl=source_pl, chunks=chunks
        )
    if chunks is not None:
        raise TypeError("chunks is only supported for xarray inputs with named dimensions")
    resolved_pl = _resolve_source_pl(source_pl=source_pl, source_grid=source_grid, attrs=None)
    arr = np.asarray(values)
    if resolved_pl is not None:
        axes = _normalize_axis(axis, arr.ndim, 1)
        if tuple(arr.shape[a] for a in axes) != (int(resolved_pl.sum()),):
            raise ValueError(
                f"packed horizontal shape must be {(int(resolved_pl.sum()),)}, "
                f"got {tuple(arr.shape[a] for a in axes)}"
            )
        return None
    if source_grid is not None:
        parsed = (
            source_grid
            if isinstance(source_grid, (GaussianGrid, RegularLatLonGrid))
            else parse_grid(source_grid)
        )
        if not isinstance(parsed, (GaussianGrid, RegularLatLonGrid)):
            raise ValueError(f"unsupported source grid for NumPy regular horizontal interpolation: {parsed!r}")
        expected = (parsed.nlat, parsed.work_nlon)
        axes = _normalize_axis(axis, arr.ndim, 2)
        if tuple(arr.shape[a] for a in axes) != expected:
            raise ValueError(
                f"regular horizontal shape must be {expected}, "
                f"got {tuple(arr.shape[a] for a in axes)}"
            )
        return None
    raise ValueError(
        "NumPy inputs require source_pl or explicit source_grid; "
        "use xarray DataArray/Dataset for inferred regular-row horizontal interpolation"
    )


def _validate_data_array_request(
    obj: xr.DataArray,
    *,
    source_grid: GridLike | None,
    source_pl,
    chunks: dict[str, int] | None,
) -> dict:
    source = _resolve_xarray_source(obj, source_grid=source_grid, source_pl=source_pl)
    _resolve_named_chunks(obj, [str(dim) for dim in obj.dims if dim not in source["dims"]], chunks)
    return source


def _validate_dataset_request(
    obj: xr.Dataset,
    *,
    source_grid: GridLike | None,
    source_pl,
    chunks: dict[str, int] | None,
    variables,
    skip_non_horizontal: bool,
) -> dict[str, dict | None]:
    selected = list(obj.data_vars) if variables is None else [str(v) for v in variables]
    missing = [name for name in selected if name not in obj.data_vars]
    if missing:
        raise KeyError(f"variables not found in dataset: {missing}")
    resolved: dict[str, dict | None] = {}
    for name in selected:
        name_key = str(name)
        data_array = obj[name_key]
        try:
            source = _resolve_xarray_source(
                data_array, source_grid=source_grid, source_pl=source_pl
            )
        except ValueError:
            if variables is None and skip_non_horizontal:
                resolved[name_key] = None
                continue
            raise ValueError(f"variable {name!r} does not have supported horizontal dimensions")
        _resolve_named_chunks(
            data_array, [str(dim) for dim in data_array.dims if dim not in source["dims"]], chunks
        )
        resolved[name_key] = source
    return resolved


def _resolve_named_chunks(
    obj: xr.DataArray,
    leading_dims: list[str],
    chunks: dict[str, int] | None,
) -> tuple[int, ...] | None:
    if chunks is None:
        return None
    unknown = set(chunks) - set(obj.dims)
    if unknown:
        raise ValueError(f"chunks contains dimensions not present in object: {sorted(unknown)}")
    resolved = []
    for dim in leading_dims:
        size = int(chunks.get(dim, obj.sizes[dim]))
        if size <= 0:
            raise ValueError("chunk sizes must be positive")
        resolved.append(size)
    return tuple(resolved)


def _iter_leading_slices(
    leading_shape: tuple[int, ...],
    leading_chunks: tuple[int, ...],
):
    ranges = [
        [slice(start, min(length, start + chunk)) for start in range(0, length, chunk)]
        for length, chunk in zip(leading_shape, leading_chunks)
    ]
    if not ranges:
        yield ()
        return
    yield from _slice_product(ranges, 0, [])


def _slice_product(ranges: list[list[slice]], idx: int, current: list[slice]):
    if idx == len(ranges):
        yield tuple(current)
        return
    for item in ranges[idx]:
        current.append(item)
        yield from _slice_product(ranges, idx + 1, current)
        current.pop()


def _target_dims_and_coords(
    obj: xr.DataArray,
    leading_dims: list[str],
    resolved_target: dict,
    target_grid: GridLike | None,
) -> tuple[tuple[str, ...], dict]:
    coords = _leading_coords(obj, leading_dims)
    if target_grid is not None:
        if isinstance(target_grid, UnstructuredGrid):
            dims = tuple(leading_dims) + ("values",)
            coords["values"] = np.arange(target_grid.npoints)
            coords["latitude"] = ("values", resolved_target["lats"])
            coords["longitude"] = ("values", resolved_target["lons"])
            return dims, coords
        if isinstance(target_grid, CurvilinearGrid):
            dims = tuple(leading_dims) + ("y", "x")
            coords["y"] = np.arange(target_grid.ny)
            coords["x"] = np.arange(target_grid.nx)
            coords["latitude"] = (("y", "x"), resolved_target["lats"])
            coords["longitude"] = (("y", "x"), resolved_target["lons"])
            return dims, coords
        if isinstance(target_grid, ProjectedGrid):
            dims = tuple(leading_dims) + ("y", "x")
            coords["y"] = target_grid.y_values()
            coords["x"] = target_grid.x_values()
            coords["latitude"] = (("y", "x"), target_grid.lat_values())
            coords["longitude"] = (("y", "x"), target_grid.lon_values())
            return dims, coords
        if isinstance(target_grid, CubedSphereGrid):
            dims = tuple(leading_dims) + ("panel", "y", "x")
            coords["panel"] = np.arange(6)
            coords["y"] = np.arange(target_grid.n)
            coords["x"] = np.arange(target_grid.n)
            coords["latitude"] = (("panel", "y", "x"), target_grid.lat_values())
            coords["longitude"] = (("panel", "y", "x"), target_grid.lon_values())
            return dims, coords
        if isinstance(target_grid, RegularLatLonGrid):
            dims = tuple(leading_dims) + ("latitude", "longitude")
            coords["latitude"] = target_grid.lat_values()
            coords["longitude"] = target_grid.lon_values()
            return dims, coords
        if not isinstance(target_grid, GaussianGrid):
            raise ValueError(f"unsupported target grid for horizontal interpolation: {target_grid!r}")
        if target_grid.is_reduced:
            dims = tuple(leading_dims) + ("values",)
            coords["values"] = np.arange(target_grid.size)
            coords["latitude"] = ("values", resolved_target["lats"].copy())
            coords["longitude"] = ("values", resolved_target["lons"].copy())
            return dims, coords
        dims = tuple(leading_dims) + ("latitude", "longitude")
        coords["latitude"] = gaussian_latitudes(target_grid.nlat)
        coords["longitude"] = regular_longitudes(target_grid.work_nlon)
        return dims, coords
    target_lats, target_lons = _target_deg_arrays(resolved_target)
    if target_lats.ndim == 1:
        dims = tuple(leading_dims) + ("points",)
        coords["latitude"] = ("points", target_lats)
        coords["longitude"] = ("points", target_lons)
        return dims, coords
    if target_lats.ndim == 2:
        dims = tuple(leading_dims) + ("target_y", "target_x")
        coords["latitude"] = (("target_y", "target_x"), target_lats)
        coords["longitude"] = (("target_y", "target_x"), target_lons)
        return dims, coords
    target_dims = tuple(f"target_{idx}" for idx in range(target_lats.ndim))
    dims = tuple(leading_dims) + target_dims
    coords["latitude"] = (target_dims, target_lats)
    coords["longitude"] = (target_dims, target_lons)
    return dims, coords


def _output_attrs(
    attrs,
    *,
    source_grid,
    target_grid: GridLike | None,
    method: str,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
) -> dict:
    out = dict(attrs) if keep_attrs else {}
    if target_grid is None:
        return clear_grid_grib_attrs(out)
    out = update_target_grid_attrs(out, target_grid)
    target_label: str | GridLike
    if isinstance(target_grid, (UnstructuredGrid, CurvilinearGrid)):
        target_label = target_grid.canonical_name
    elif isinstance(target_grid, (ProjectedGrid, CubedSphereGrid)):
        target_label = target_grid.display_name
    else:
        target_label = target_grid
    return append_history(
        out,
        format_regrid_history(
            source_grid=source_grid or "inferred",
            target_grid=target_label,
            method=method,
            chunk_size=chunks,
        ),
    )


def _resolve_numpy_source_geometry(
    *,
    source_pl: np.ndarray | None,
    source_grid,
    values: np.ndarray,
) -> tuple[tuple[int, ...], np.ndarray | None, np.ndarray | None]:
    if source_pl is not None:
        return (int(source_pl.sum()),), None, None
    if source_grid is not None:
        parsed = (
            source_grid
            if isinstance(source_grid, (GaussianGrid, RegularLatLonGrid))
            else parse_grid(source_grid)
        )
        if not isinstance(parsed, (GaussianGrid, RegularLatLonGrid)):
            raise ValueError(f"unsupported source grid for NumPy regular horizontal interpolation: {parsed!r}")
        return (parsed.nlat, parsed.work_nlon), grid_latitudes(parsed), grid_longitudes(parsed)
    raise ValueError(
        "NumPy inputs require source_pl or explicit source_grid; "
        f"got regular array shape {values.shape}"
    )


def _resolve_xarray_source(
    obj: xr.DataArray,
    *,
    source_grid: GridLike | None,
    source_pl,
) -> dict:
    pl = _resolve_source_pl(source_pl=source_pl, source_grid=source_grid, attrs=obj.attrs)
    dims = _find_xarray_source_dims(obj, source_grid=source_grid, source_pl=source_pl, resolved_pl=pl)
    if len(dims) == 1:
        assert pl is not None
        return {
            "dims": dims,
            "pl": pl,
            "lats": _gaussian_latitudes_ecmwf_ro(pl.size),
            "lons": None,
        }
    parsed_grid = None
    if source_grid is not None:
        parsed_grid = (
            source_grid
            if isinstance(source_grid, (GaussianGrid, RegularLatLonGrid))
            else parse_grid(source_grid)
        )
    if "latitude" in obj.coords:
        lats = obj["latitude"].values
    elif isinstance(parsed_grid, RegularLatLonGrid):
        lats = _regular_latlon_axes_ro(parsed_grid)[0]
    elif isinstance(parsed_grid, GaussianGrid):
        lats = _gaussian_latitudes_ecmwf_ro(parsed_grid.nlat)
    elif parsed_grid is not None:
        lats = grid_latitudes(parsed_grid)
    else:
        lats = obj["latitude"].values

    if "longitude" in obj.coords:
        lons = obj["longitude"].values
    elif isinstance(parsed_grid, RegularLatLonGrid):
        lons = _regular_latlon_axes_ro(parsed_grid)[1]
    elif isinstance(parsed_grid, GaussianGrid):
        lons = _regular_longitudes_ro(parsed_grid.work_nlon)
    elif parsed_grid is not None:
        lons = grid_longitudes(parsed_grid)
    else:
        lons = obj["longitude"].values
    return {
        "dims": dims,
        "pl": None,
        "lats": lats,
        "lons": lons,
    }


def _find_xarray_source_dims(
    obj: xr.DataArray,
    *,
    source_grid: GridLike | None,
    source_pl,
    resolved_pl: np.ndarray | None = None,
) -> tuple[str, ...]:
    pl = (
        resolved_pl
        if resolved_pl is not None
        else _resolve_source_pl(source_pl=source_pl, source_grid=source_grid, attrs=obj.attrs)
    )
    if pl is not None:
        packed_size = int(pl.sum())
        if "values" in obj.dims and obj.sizes["values"] == packed_size:
            return ("values",)
        matches = [str(dim) for dim in obj.dims if obj.sizes[dim] == packed_size]
        if len(matches) == 1:
            return (matches[0],)
        raise ValueError(
            "xarray packed reduced interpolation requires one dimension "
            f"with size {packed_size}"
        )
    if "latitude" in obj.dims and "longitude" in obj.dims:
        return ("latitude", "longitude")
    raise ValueError("xarray horizontal interpolation requires latitude/longitude or packed values")


def _resolve_source_pl(
    *,
    source_pl,
    source_grid: GridLike | None,
    attrs,
) -> np.ndarray | None:
    if source_pl is not None:
        return _validate_source_pl(source_pl)
    if source_grid is not None:
        grid = (
            source_grid
            if isinstance(source_grid, (GaussianGrid, RegularLatLonGrid))
            else parse_grid(source_grid)
        )
        if isinstance(grid, GaussianGrid) and grid.pl is not None:
            return _native_pl_i32(grid)
        if not isinstance(grid, RegularLatLonGrid) and attrs:
            for key in ("GRIB_pl", "pl"):
                if key in attrs:
                    return _validate_source_pl(attrs[key])
        return None
    if attrs:
        for key in ("GRIB_pl", "pl"):
            if key in attrs:
                return _validate_source_pl(attrs[key])
    return None


def _validate_source_pl(source_pl) -> np.ndarray:
    pl = np.asarray(source_pl, dtype=np.int32).reshape(-1)
    if pl.size == 0 or np.any(pl <= 0):
        raise ValueError("source_pl must contain positive row lengths")
    return pl


def _native_source_field(values: np.ndarray, source_pl: np.ndarray | None) -> np.ndarray:
    arr = np.asarray(values)
    if source_pl is None:
        return arr
    return arr.reshape(int(source_pl.sum()))


def _normalize_axis(axis, ndim: int, horizontal_ndim: int) -> tuple[int, ...]:
    if axis is None:
        return tuple(range(ndim - horizontal_ndim, ndim))
    if horizontal_ndim == 1:
        if isinstance(axis, tuple):
            axes = tuple(int(v) for v in axis)
        else:
            axes = (int(axis),)
    else:
        if not isinstance(axis, tuple):
            if int(axis) != -1:
                raise ValueError("regular horizontal interpolation requires axis=(lat_axis, lon_axis)")
            axes = tuple(range(ndim - horizontal_ndim, ndim))
        else:
            axes = tuple(int(v) for v in axis)
    axes = tuple(a + ndim if a < 0 else a for a in axes)
    if len(axes) != horizontal_ndim or len(set(axes)) != horizontal_ndim:
        raise ValueError(f"axis must identify {horizontal_ndim} horizontal dimension(s)")
    if any(a < 0 or a >= ndim for a in axes):
        raise ValueError("axis is out of bounds")
    return axes


def _move_source_to_end(
    arr: np.ndarray,
    expected_shape: tuple[int, ...],
    axis,
) -> tuple[np.ndarray, tuple[int, ...], tuple[int, ...] | None]:
    axes = _normalize_axis(axis, arr.ndim, len(expected_shape))
    actual_shape = tuple(arr.shape[a] for a in axes)
    if actual_shape != expected_shape:
        raise ValueError(f"horizontal shape must be {expected_shape}, got {actual_shape}")
    leading_axes = tuple(i for i in range(arr.ndim) if i not in axes)
    perm = leading_axes + axes
    if perm == tuple(range(arr.ndim)):
        leading_shape = arr.shape[: arr.ndim - len(expected_shape)]
        return arr, leading_shape, None
    moved = np.transpose(arr, perm)
    leading_shape = moved.shape[: arr.ndim - len(expected_shape)]
    return moved, leading_shape, axes


def rotate_vector_field(u, v, cos_alpha, sin_alpha, *, inverse: bool = False):
    """Rotate horizontal vector components ``(u, v)`` via OpenIFS ``FPGEO``/``FPTENSOR``.

    Accepts NumPy arrays or xarray DataArrays (preserving dims/coords/attrs on xarray inputs).
    """
    is_xr = is_dataarray(u) and is_dataarray(v)
    u_arr = u.values if is_dataarray(u) else np.asarray(u)
    v_arr = v.values if is_dataarray(v) else np.asarray(v)
    c_arr = cos_alpha.values if is_dataarray(cos_alpha) else np.asarray(cos_alpha)
    s_arr = sin_alpha.values if is_dataarray(sin_alpha) else np.asarray(sin_alpha)
    u_rot, v_rot = rotate_vector_field_kernel(u_arr, v_arr, c_arr, s_arr, inverse=inverse)
    if is_xr:
        xr = import_xarray()
        return (
            xr.DataArray(u_rot, dims=u.dims, coords=u.coords, name=u.name, attrs=dict(u.attrs)),
            xr.DataArray(v_rot, dims=v.dims, coords=v.coords, name=v.name, attrs=dict(v.attrs)),
        )
    return u_rot, v_rot


def rotate_tensor_field(t11, t12, t22, cos_alpha, sin_alpha, *, inverse: bool = False):
    """Rotate symmetric 2nd-order horizontal tensor ``(t11, t12, t22)`` via OpenIFS ``FPTENSOR``.

    Accepts NumPy arrays or xarray DataArrays (preserving dims/coords/attrs on xarray inputs).
    """
    is_xr = is_dataarray(t11) and is_dataarray(t12) and is_dataarray(t22)
    a11 = t11.values if is_dataarray(t11) else np.asarray(t11)
    a12 = t12.values if is_dataarray(t12) else np.asarray(t12)
    a22 = t22.values if is_dataarray(t22) else np.asarray(t22)
    c_arr = cos_alpha.values if is_dataarray(cos_alpha) else np.asarray(cos_alpha)
    s_arr = sin_alpha.values if is_dataarray(sin_alpha) else np.asarray(sin_alpha)
    r11, r12, r22 = rotate_tensor_field_kernel(a11, a12, a22, c_arr, s_arr, inverse=inverse)
    if is_xr:
        xr = import_xarray()
        return (
            xr.DataArray(r11, dims=t11.dims, coords=t11.coords, name=t11.name, attrs=dict(t11.attrs)),
            xr.DataArray(r12, dims=t12.dims, coords=t12.coords, name=t12.name, attrs=dict(t12.attrs)),
            xr.DataArray(r22, dims=t22.dims, coords=t22.coords, name=t22.name, attrs=dict(t22.attrs)),
        )
    return r11, r12, r22


def rotate_winds_to_grid(u, v, target_grid: ProjectedGrid, *, inverse: bool = False):
    """Rotate geographic winds ``(u, v)`` into (or back from) a regional :class:`ProjectedGrid` basis."""
    if not is_projected_grid(target_grid):
        raise TypeError("target_grid must be a ProjectedGrid")
    cos_alpha, sin_alpha = target_grid.rotation_angles()
    return rotate_vector_field(u, v, cos_alpha, sin_alpha, inverse=inverse)
