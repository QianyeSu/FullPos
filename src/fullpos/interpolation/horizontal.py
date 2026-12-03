from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .._xarray_compat import import_xarray, is_dataarray, is_dataset, is_xarray
from ..grids import (
    CurvilinearGrid,
    GaussianGrid,
    HealpixGrid,
    ProjectedGrid,
    RegularLatLonGrid,
    UnstructuredGrid,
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
from ..metadata import append_history, format_regrid_history, infer_source_grid
from .conservative import conservative_interpolate, healpix_interpolate
from .unstructured import dispatch_unstructured_method, is_unstructured_method
from .kernels import (
    horizontal_halo_kernel,
    horizontal_halo_kernel_batch,
    horizontal_masked_regular_kernel,
    horizontal_masked_regular_kernel_batch,
    horizontal_regular_kernel,
    horizontal_regular_kernel_batch,
    rotate_tensor_field_kernel,
    rotate_vector_field_kernel,
)


if TYPE_CHECKING:
    import xarray as xr


def horizontal_interpolate(
    values,
    *,
    source_grid: str
    | GaussianGrid
    | RegularLatLonGrid
    | HealpixGrid
    | UnstructuredGrid
    | CurvilinearGrid
    | None = None,
    source_pl=None,
    source_lats=None,
    source_lons=None,
    target_lats=None,
    target_lons=None,
    target_grid: str
    | GaussianGrid
    | RegularLatLonGrid
    | ProjectedGrid
    | HealpixGrid
    | UnstructuredGrid
    | CurvilinearGrid
    | None = None,
    method: str = "bilinear",
    shape_preserving: bool = False,
    polar_mode: str = "legacy",
    axis: int | tuple[int, int] | None = None,
    missing_value=None,
    source_mask=None,
    target_mask=None,
    average_radius: int = 1,
    fallback_radius: int = 0,
    chunks: dict[str, int] | None = None,
    keep_attrs: bool = True,
    variables=None,
    skip_non_horizontal: bool = True,
    **method_kwargs,
) -> np.ndarray:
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
    if is_unstructured_method(norm_method_early):
        if target_mask is not None:
            raise ValueError(
                f"use src_lsm/tgt_lsm rather than target_mask with method={method!r}"
            )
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
            is_curvilinear_grid(source_grid) or source_grid.has_connectivity
        ):
            if target_mask is not None:
                raise ValueError(
                    "use src_lsm/tgt_lsm rather than target_mask for FiniteElement interpolation"
                )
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
    _validate_horizontal_request(
        values,
        source_grid=source_grid,
        source_pl=source_pl,
        target_lats=resolved_target["lats"],
        target_lons=resolved_target["lons"],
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
            target_lats=resolved_target["lats"],
            target_lons=resolved_target["lons"],
            target_grid=resolved_target["grid"],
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
        )
    if is_dataarray(values):
        return _horizontal_interpolate_data_array(
            values,
            target_lats=resolved_target["lats"],
            target_lons=resolved_target["lons"],
            target_grid=resolved_target["grid"],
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
        )
    return _horizontal_interpolate_numpy(
        values,
        source_grid=source_grid,
        source_pl=source_pl,
        target_lats=resolved_target["lats"],
        target_lons=resolved_target["lons"],
        method=method,
        shape_preserving=shape_preserving,
        polar_mode=polar_mode,
        axis=axis,
        average_radius=average_radius,
        fallback_radius=int(fallback_radius),
        source_mask=source_mask,
        target_mask=target_mask,
        missing_value=missing_value,
    )


def nearest_interpolate(values, **kwargs) -> np.ndarray:
    """Interpolate using nearest-neighbour selection.

    See ``horizontal_interpolate`` for packed reduced Gaussian metadata and
    source-mask handling.
    """
    return horizontal_interpolate(values, method="nearest", **kwargs)


def bilinear_interpolate(values, **kwargs) -> np.ndarray:
    """Interpolate using 4-point bilinear weights.

    See ``horizontal_interpolate`` for packed reduced Gaussian metadata
    requirements.
    """
    return horizontal_interpolate(values, method="bilinear", **kwargs)


def quadratic12_interpolate(values, **kwargs) -> np.ndarray:
    """Interpolate using a 12-point high-order regular-grid stencil.

    See ``horizontal_interpolate`` for packed reduced Gaussian metadata
    requirements and the ``shape_preserving`` monotonic option.
    """
    return horizontal_interpolate(values, method="quadratic12", **kwargs)


def average_interpolate(values, **kwargs) -> np.ndarray:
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
    source_grid=None,
    src_lats=None,
    attrs=None,
) -> bool:
    normalized = _normalize_method(method)
    if normalized in {"cubic_qm", "weno"}:
        if source_mask is not None or missing_value is not None or int(fallback_radius) > 0:
            raise ValueError(
                f"source_mask/missing_value/fallback_radius are not supported with method={method!r}; "
                "use 'bilinear', 'quadratic12', 'average', or 'nearest' for masked interpolation"
            )
        return False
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


def _horizontal_interpolate_numpy(
    values,
    *,
    source_grid,
    source_pl,
    target_lats,
    target_lons,
    method: str,
    shape_preserving: bool,
    polar_mode: str,
    axis: int | tuple[int, int] | None,
    average_radius: int,
    fallback_radius: int,
    source_mask,
    target_mask,
    missing_value,
) -> np.ndarray:
    arr = np.asarray(values)
    nloen = _resolve_source_pl(source_pl=source_pl, source_grid=source_grid, attrs=None)
    source_shape, src_lats, src_lons = _resolve_numpy_source_geometry(
        source_pl=nloen,
        source_grid=source_grid,
        values=arr,
    )
    tgt_lats = np.asarray(target_lats, dtype=np.float64)
    tgt_lons = np.asarray(target_lons, dtype=np.float64)
    tgt_mask_arr = _extract_target_mask_array(target_mask, tgt_lats.shape)
    moved, leading_shape, original_axes = _move_source_to_end(
        arr,
        source_shape,
        axis,
    )
    flat = moved.reshape((-1, int(np.prod(source_shape))))
    flat_mask = _prepare_numpy_source_mask(
        source_mask,
        values=arr,
        source_shape=source_shape,
        axis=axis,
        flat_count=flat.shape[0],
    )
    out_dtype = np.float32 if arr.dtype == np.float32 else np.float64
    use_masked = _should_use_masked_engine(
        method=method,
        source_mask=source_mask,
        target_mask=target_mask,
        missing_value=missing_value,
        fallback_radius=fallback_radius,
        source_grid=source_grid,
        src_lats=src_lats,
    )
    normalized_method = _normalize_method(method)
    mono = bool(shape_preserving or _method_implies_shape_preserving(method))
    kslw = int(average_radius) if normalized_method in {"nearest", "average"} else 1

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
            ).reshape((1,) + tgt_lats.shape)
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
            )
    elif flat.shape[0] == 1:
        kernel = _select_horizontal_kernel(method)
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
        ).reshape((1,) + tgt_lats.shape)
    else:
        batch_kernel = _select_horizontal_batch_kernel(method)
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
        out = np.where(tgt_mask_arr.reshape((1,) + tgt_lats.shape), out, out_dtype(np.nan))
    if out.dtype != out_dtype:
        out = np.asarray(out, dtype=out_dtype)
    result = out.reshape(leading_shape + tgt_lats.shape)
    if original_axes is None:
        return result
    return _move_horizontal_from_end(result, tgt_lats.shape, original_axes, len(source_shape))


def _horizontal_interpolate_data_array(
    obj: xr.DataArray,
    *,
    target_lats,
    target_lons,
    target_grid: GaussianGrid | RegularLatLonGrid | ProjectedGrid | None,
    method: str,
    source_grid: str | GaussianGrid | RegularLatLonGrid | None,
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
) -> xr.DataArray:
    source = _resolve_xarray_source(
        obj,
        source_grid=source_grid,
        source_pl=source_pl,
    )
    leading_dims = [dim for dim in obj.dims if dim not in source["dims"]]
    transposed = obj.transpose(*leading_dims, *source["dims"])
    src_lats = source["lats"]
    src_lons = source["lons"]
    nloen = source["pl"]
    tgt_lats = np.asarray(target_lats, dtype=np.float64)
    tgt_lons = np.asarray(target_lons, dtype=np.float64)
    tgt_mask_arr = _extract_target_mask_array(target_mask, tgt_lats.shape)
    leading_chunks = _resolve_named_chunks(transposed, leading_dims, chunks)
    prepared_mask = _prepare_xarray_source_mask(source_mask, transposed, source, leading_dims)
    out_shape = transposed.shape[: len(leading_dims)] + tgt_lats.shape
    out_dtype = np.float32 if transposed.dtype == np.float32 else np.float64
    use_masked = _should_use_masked_engine(
        method=method,
        source_mask=source_mask,
        target_mask=target_mask,
        missing_value=missing_value,
        fallback_radius=fallback_radius,
        source_grid=source_grid,
        src_lats=src_lats,
        attrs=obj.attrs,
    )
    normalized_method = _normalize_method(method)
    mono = bool(shape_preserving or _method_implies_shape_preserving(method))
    kslw = int(average_radius) if normalized_method in {"nearest", "average"} else 1

    if not leading_dims:
        field = _native_source_field(transposed.values, nloen)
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
                target_lats=tgt_lats,
                target_lons=tgt_lons,
                method=normalized_method,
                monotonic=mono,
                kslwide=kslw,
                source_mask=src_mask_arr,
                target_mask=tgt_mask_arr,
                missing_value=missing_value,
                fallback_radius=fallback_radius,
            )
        else:
            kernel = _select_horizontal_kernel(method)
            out_values = kernel(
                field,
                source_lats=src_lats,
                source_lons=src_lons,
                source_pl=nloen,
                target_lats=tgt_lats,
                target_lons=tgt_lons,
                method=normalized_method,
                **_regular_kwargs(method, shape_preserving, polar_mode),
                **_halo_kwargs(method, average_radius),
            )
            if tgt_mask_arr is not None:
                out_values = np.where(tgt_mask_arr, out_values, out_dtype(np.nan))
    else:
        kernel = _select_horizontal_kernel(method)
        batch_kernel = _select_horizontal_batch_kernel(method)
        leading_shape = transposed.shape[: len(leading_dims)]
        chunk_sizes = leading_chunks or tuple(transposed.sizes[dim] for dim in leading_dims)
        slices = list(_iter_leading_slices(leading_shape, chunk_sizes))
        single_chunk = len(slices) == 1
        out_values = None if single_chunk else np.empty(out_shape, dtype=out_dtype)
        for leading_slice in slices:
            if nloen is not None:
                block = transposed.values[leading_slice + (slice(None),)]
                flat = block.reshape((-1, int(nloen.sum())))
            else:
                block = transposed.values[leading_slice + (slice(None), slice(None))]
                flat = block.reshape((-1, src_lats.size, src_lons.size))
            block_mask = _mask_for_xarray_block_native(prepared_mask, leading_slice, flat.shape)
            if use_masked:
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
                        target_lats=tgt_lats,
                        target_lons=tgt_lons,
                        method=normalized_method,
                        monotonic=mono,
                        kslwide=kslw,
                        source_mask=single_mask,
                        target_mask=tgt_mask_arr,
                        missing_value=missing_value,
                        fallback_radius=fallback_radius,
                    ).reshape((1,) + tgt_lats.shape)
                else:
                    block_out = horizontal_masked_regular_kernel_batch(
                        flat,
                        source_lats=src_lats,
                        source_lons=src_lons,
                        source_pl=nloen,
                        target_lats=tgt_lats,
                        target_lons=tgt_lons,
                        method=normalized_method,
                        monotonic=mono,
                        kslwide=kslw,
                        source_mask=block_mask,
                        target_mask=tgt_mask_arr,
                        missing_value=missing_value,
                        fallback_radius=fallback_radius,
                    )
            elif flat.shape[0] == 1:
                block_out = kernel(
                    flat[0],
                    source_lats=src_lats,
                    source_lons=src_lons,
                    source_pl=nloen,
                    target_lats=tgt_lats,
                    target_lons=tgt_lons,
                    method=normalized_method,
                    **_regular_kwargs(method, shape_preserving, polar_mode),
                    **_halo_kwargs(method, average_radius),
                ).reshape((1,) + tgt_lats.shape)
            else:
                block_out = batch_kernel(
                    flat,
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
                block_out = np.where(
                    tgt_mask_arr.reshape((1,) + tgt_lats.shape), block_out, out_dtype(np.nan)
                )
            reshaped = block_out.reshape(block.shape[: -len(source["dims"])] + tgt_lats.shape)
            if single_chunk:
                out_values = reshaped
            else:
                assert out_values is not None
                out_values[leading_slice + tuple(slice(None) for _ in tgt_lats.shape)] = reshaped
        assert out_values is not None

    target_dims, coords = _target_dims_and_coords(
        obj,
        leading_dims,
        tgt_lats,
        tgt_lons,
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
    target_lats,
    target_lons,
    target_grid: GaussianGrid | RegularLatLonGrid | ProjectedGrid | None,
    method: str,
    source_grid: str | GaussianGrid | RegularLatLonGrid | None,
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
) -> xr.Dataset:
    selected = list(obj.data_vars) if variables is None else [str(v) for v in variables]
    xr = import_xarray()
    out = xr.Dataset(attrs=dict(obj.attrs) if keep_attrs else {})
    for name, data_array in obj.data_vars.items():
        if name not in selected:
            out[name] = data_array
            continue
        try:
            _find_xarray_source_dims(data_array, source_grid=source_grid, source_pl=source_pl)
        except ValueError:
            if variables is None and skip_non_horizontal:
                out[name] = data_array
                continue
            raise ValueError(f"variable {name!r} does not have supported horizontal dimensions")
        out[name] = _horizontal_interpolate_data_array(
            data_array,
            target_lats=target_lats,
            target_lons=target_lons,
            target_grid=target_grid,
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
        )
    return out


def _resolve_target(
    *,
    target_lats,
    target_lons,
    target_grid: str | GaussianGrid | RegularLatLonGrid | ProjectedGrid | None,
) -> dict:
    if target_grid is None:
        if target_lats is None or target_lons is None:
            raise ValueError("target_lats/target_lons or target_grid is required")
        return {
            "lats": np.asarray(target_lats, dtype=np.float64),
            "lons": np.asarray(target_lons, dtype=np.float64),
            "grid": None,
        }
    if target_lats is not None or target_lons is not None:
        raise ValueError("pass either target_grid or target_lats/target_lons, not both")
    grid = (
        target_grid
        if isinstance(
            target_grid,
            (GaussianGrid, RegularLatLonGrid, ProjectedGrid, UnstructuredGrid, CurvilinearGrid),
        )
        else parse_grid(target_grid)
    )
    if isinstance(grid, (UnstructuredGrid, CurvilinearGrid)):
        return {"lats": grid.lat_values(), "lons": grid.lon_values(), "grid": grid}
    if isinstance(grid, ProjectedGrid):
        lats_2d, lons_2d, _, _, _ = grid.latlon_and_rotation()
        return {"lats": lats_2d, "lons": lons_2d, "grid": grid}
    if isinstance(grid, RegularLatLonGrid):
        lats = grid.lat_values()
        lons = grid.lon_values()
        target_lats_2d, target_lons_2d = np.meshgrid(lats, lons, indexing="ij")
        return {"lats": target_lats_2d, "lons": target_lons_2d, "grid": grid}
    if grid.is_reduced:
        assert grid.pl is not None
        pl = np.asarray(grid.pl, dtype=np.int64)
        row_lats = gaussian_latitudes(grid.nlat)
        target_lats_1d = np.repeat(row_lats, pl)
        target_lons_1d = np.concatenate([regular_longitudes(int(nlon)) for nlon in pl])
        return {"lats": target_lats_1d, "lons": target_lons_1d, "grid": grid}
    lats = gaussian_latitudes(grid.nlat)
    lons = regular_longitudes(grid.work_nlon)
    target_lats_2d, target_lons_2d = np.meshgrid(lats, lons, indexing="ij")
    return {"lats": target_lats_2d, "lons": target_lons_2d, "grid": grid}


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
            raise ValueError(f"source_mask contains unsupported dimensions: {sorted(extra)}")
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
    target_lats,
    target_lons,
    method: str,
    shape_preserving: bool,
    polar_mode: str = "legacy",
    axis: int | tuple[int, int],
    chunks: dict[str, int] | None,
    variables,
    skip_non_horizontal: bool,
) -> None:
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
    target_lats_arr = np.asarray(target_lats)
    target_lons_arr = np.asarray(target_lons)
    if target_lats_arr.shape != target_lons_arr.shape:
        raise ValueError("target_lats and target_lons must have matching shapes")
    if is_dataset(values):
        _validate_dataset_request(
            values,
            source_grid=source_grid,
            source_pl=source_pl,
            chunks=chunks,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
        )
        return
    if is_dataarray(values):
        _validate_data_array_request(values, source_grid=source_grid, source_pl=source_pl, chunks=chunks)
        return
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
        return
    if source_grid is not None:
        parsed = (
            source_grid
            if isinstance(source_grid, (GaussianGrid, RegularLatLonGrid))
            else parse_grid(source_grid)
        )
        expected = (parsed.nlat, parsed.work_nlon)
        axes = _normalize_axis(axis, arr.ndim, 2)
        if tuple(arr.shape[a] for a in axes) != expected:
            raise ValueError(
                f"regular horizontal shape must be {expected}, "
                f"got {tuple(arr.shape[a] for a in axes)}"
            )
        return
    raise ValueError(
        "NumPy inputs require source_pl or explicit source_grid; "
        "use xarray DataArray/Dataset for inferred regular-row horizontal interpolation"
    )


def _validate_data_array_request(
    obj: xr.DataArray,
    *,
    source_grid: str | GaussianGrid | None,
    source_pl,
    chunks: dict[str, int] | None,
) -> None:
    source_dims = _find_xarray_source_dims(obj, source_grid=source_grid, source_pl=source_pl)
    _resolve_named_chunks(obj, [dim for dim in obj.dims if dim not in source_dims], chunks)


def _validate_dataset_request(
    obj: xr.Dataset,
    *,
    source_grid: str | GaussianGrid | None,
    source_pl,
    chunks: dict[str, int] | None,
    variables,
    skip_non_horizontal: bool,
) -> None:
    selected = list(obj.data_vars) if variables is None else [str(v) for v in variables]
    missing = [name for name in selected if name not in obj.data_vars]
    if missing:
        raise KeyError(f"variables not found in dataset: {missing}")
    for name in selected:
        data_array = obj[name]
        try:
            _find_xarray_source_dims(data_array, source_grid=source_grid, source_pl=source_pl)
        except ValueError:
            if variables is None and skip_non_horizontal:
                continue
            raise ValueError(f"variable {name!r} does not have supported horizontal dimensions")
        _validate_data_array_request(
            data_array,
            source_grid=source_grid,
            source_pl=source_pl,
            chunks=chunks,
        )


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
    target_lats: np.ndarray,
    target_lons: np.ndarray,
    target_grid: GaussianGrid | RegularLatLonGrid | ProjectedGrid | None,
) -> tuple[tuple[str, ...], dict]:
    coords = {}
    leading_set = set(leading_dims)
    for name, coord in obj.coords.items():
        if set(coord.dims).issubset(leading_set):
            coords[name] = coord
    if target_grid is not None:
        if isinstance(target_grid, UnstructuredGrid):
            dims = tuple(leading_dims) + ("values",)
            coords["values"] = np.arange(target_grid.npoints)
            coords["latitude"] = ("values", target_lats)
            coords["longitude"] = ("values", target_lons)
            return dims, coords
        if isinstance(target_grid, CurvilinearGrid):
            dims = tuple(leading_dims) + ("y", "x")
            coords["y"] = np.arange(target_grid.ny)
            coords["x"] = np.arange(target_grid.nx)
            coords["latitude"] = (("y", "x"), target_lats)
            coords["longitude"] = (("y", "x"), target_lons)
            return dims, coords
        if isinstance(target_grid, ProjectedGrid):
            dims = tuple(leading_dims) + ("y", "x")
            coords["y"] = target_grid.y_values()
            coords["x"] = target_grid.x_values()
            coords["latitude"] = (("y", "x"), target_lats)
            coords["longitude"] = (("y", "x"), target_lons)
            return dims, coords
        if isinstance(target_grid, RegularLatLonGrid):
            dims = tuple(leading_dims) + ("latitude", "longitude")
            coords["latitude"] = target_grid.lat_values()
            coords["longitude"] = target_grid.lon_values()
            return dims, coords
        if target_grid.is_reduced:
            dims = tuple(leading_dims) + ("values",)
            coords["values"] = np.arange(target_grid.size)
            coords["latitude"] = ("values", target_lats)
            coords["longitude"] = ("values", target_lons)
            return dims, coords
        dims = tuple(leading_dims) + ("latitude", "longitude")
        coords["latitude"] = gaussian_latitudes(target_grid.nlat)
        coords["longitude"] = regular_longitudes(target_grid.work_nlon)
        return dims, coords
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
    target_grid: GaussianGrid | RegularLatLonGrid | ProjectedGrid | None,
    method: str,
    chunks: dict[str, int] | None,
    keep_attrs: bool,
) -> dict:
    out = dict(attrs) if keep_attrs else {}
    if target_grid is None:
        return out
    if isinstance(target_grid, UnstructuredGrid):
        out["GRIB_numberOfPoints"] = target_grid.npoints
        out["fullpos_grid_kind"] = "unstructured"
        out.pop("GRIB_gridType", None)
        out.pop("GRIB_pl", None)
        out.pop("GRIB_N", None)
        target_label = target_grid.canonical_name
    elif isinstance(target_grid, CurvilinearGrid):
        out["GRIB_numberOfPoints"] = target_grid.npoints
        out["fullpos_grid_kind"] = "curvilinear"
        out.pop("GRIB_gridType", None)
        out.pop("GRIB_pl", None)
        out.pop("GRIB_N", None)
        target_label = target_grid.canonical_name
    elif isinstance(target_grid, ProjectedGrid):
        out.update(target_grid.to_grib_attrs())
        out.pop("GRIB_pl", None)
        out.pop("GRIB_N", None)
        target_label = target_grid.display_name
    elif isinstance(target_grid, RegularLatLonGrid):
        lats = target_grid.lat_values()
        lons = target_grid.lon_values()
        out["GRIB_gridType"] = "regular_ll"
        out["GRIB_numberOfPoints"] = target_grid.size
        out["GRIB_iDirectionIncrementInDegrees"] = (
            float(abs(lons[1] - lons[0])) if lons.size > 1 else 360.0
        )
        out["GRIB_jDirectionIncrementInDegrees"] = (
            float(abs(lats[1] - lats[0])) if lats.size > 1 else 180.0
        )
        out.pop("GRIB_pl", None)
        out.pop("GRIB_N", None)
        target_label = target_grid
    elif target_grid.is_reduced:
        assert target_grid.pl is not None
        out["GRIB_N"] = target_grid.n
        out["GRIB_gridType"] = "reduced_gg"
        out["GRIB_numberOfPoints"] = target_grid.size
        out["GRIB_pl"] = np.asarray(target_grid.pl, dtype=np.int64)
        target_label = target_grid
    else:
        out["GRIB_N"] = target_grid.n
        out["GRIB_gridType"] = "regular_gg"
        out["GRIB_numberOfPoints"] = target_grid.size
        out.pop("GRIB_pl", None)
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
        return (parsed.nlat, parsed.work_nlon), grid_latitudes(parsed), grid_longitudes(parsed)
    raise ValueError(
        "NumPy inputs require source_pl or explicit source_grid; "
        f"got regular array shape {values.shape}"
    )


def _resolve_xarray_source(
    obj: xr.DataArray,
    *,
    source_grid: str | GaussianGrid | RegularLatLonGrid | None,
    source_pl,
) -> dict:
    dims = _find_xarray_source_dims(obj, source_grid=source_grid, source_pl=source_pl)
    pl = _resolve_source_pl(source_pl=source_pl, source_grid=source_grid, attrs=obj.attrs)
    if len(dims) == 1:
        assert pl is not None
        return {
            "dims": dims,
            "pl": pl,
            "lats": gaussian_latitudes(pl.size),
            "lons": None,
        }
    parsed_grid = None
    if source_grid is not None:
        parsed_grid = (
            source_grid
            if isinstance(source_grid, (GaussianGrid, RegularLatLonGrid))
            else parse_grid(source_grid)
        )
    lats = (
        obj["latitude"].values
        if "latitude" in obj.coords
        else (grid_latitudes(parsed_grid) if parsed_grid is not None else obj["latitude"].values)
    )
    lons = (
        obj["longitude"].values
        if "longitude" in obj.coords
        else (grid_longitudes(parsed_grid) if parsed_grid is not None else obj["longitude"].values)
    )
    return {
        "dims": dims,
        "pl": None,
        "lats": lats,
        "lons": lons,
    }


def _find_xarray_source_dims(
    obj: xr.DataArray,
    *,
    source_grid: str | GaussianGrid | RegularLatLonGrid | None,
    source_pl,
) -> tuple[str, ...]:
    pl = _resolve_source_pl(source_pl=source_pl, source_grid=source_grid, attrs=obj.attrs)
    if pl is not None:
        packed_size = int(pl.sum())
        if "values" in obj.dims and obj.sizes["values"] == packed_size:
            return ("values",)
        matches = [dim for dim in obj.dims if obj.sizes[dim] == packed_size]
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
    source_grid: str | GaussianGrid | RegularLatLonGrid | None,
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
        if grid.pl is not None:
            return _validate_source_pl(grid.pl)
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
    moved = np.transpose(arr, leading_axes + axes)
    leading_shape = moved.shape[: arr.ndim - len(expected_shape)]
    if axes == tuple(range(arr.ndim - len(expected_shape), arr.ndim)):
        return moved, leading_shape, None
    return moved, leading_shape, axes


def _move_horizontal_from_end(
    arr: np.ndarray,
    target_horizontal_shape: tuple[int, ...],
    original_axes: tuple[int, int],
    source_horizontal_ndim: int,
) -> np.ndarray:
    leading_count = arr.ndim - len(target_horizontal_shape)
    input_ndim = leading_count + source_horizontal_ndim
    source_axes = tuple(axis if axis >= 0 else axis + input_ndim for axis in original_axes)
    leading_source_axes = [axis for axis in range(input_ndim) if axis not in source_axes]
    leading_result_axes = list(range(leading_count))
    target_result_axes = list(range(leading_count, arr.ndim))
    result_axis_by_label = dict(zip(leading_source_axes, leading_result_axes))
    insert_at = min(source_axes)
    desired_labels = []
    inserted_target = False
    for axis in range(input_ndim):
        if axis == insert_at:
            desired_labels.extend(("target", idx) for idx in range(len(target_horizontal_shape)))
            inserted_target = True
        if axis not in source_axes:
            desired_labels.append(("leading", axis))
    if not inserted_target:
        desired_labels.extend(("target", idx) for idx in range(len(target_horizontal_shape)))
    output_order = []
    for kind, value in desired_labels:
        output_order.append(target_result_axes[value] if kind == "target" else result_axis_by_label[value])
    return np.transpose(arr, output_order)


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
