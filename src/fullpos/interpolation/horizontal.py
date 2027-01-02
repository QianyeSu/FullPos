from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, overload

import numpy as np

from .._grid_utils import (
    _effective_dataset_var_source_grid,
    _infer_dataset_source_grid_fallback,
    _is_invalid_grid_metadata,
    _leading_coords,
    _move_horizontal_from_end,
    _referenced_grid_mapping_names,
    _strip_grid_mapping_coords,
    is_grid_mapping_coord,
)
from .._mask_validation import coerce_bool_mask, coerce_lazy_bool_mask
from .._resource_budget import _validate_chunk_size_arg, map_blocks_with_context
from .._types import GridLike
from .._xarray_compat import (
    import_xarray,
    is_dask_array,
    is_dask_xarray,
    is_dataarray,
    is_dataset,
    is_xarray,
)
from ..errors import FullposNotImplementedError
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
    grid_latitudes,
    grid_longitudes,
    is_healpix_grid,
    is_projected_grid,
    is_regular_latlon_grid,
    parse_grid,
)
from ..metadata import (
    append_history,
    clear_grid_grib_attrs,
    format_regrid_history,
    infer_source_grid,
    update_target_grid_attrs,
)
from ._geom_cache import _freeze_ro_array, use_prepared_geom
from ._grid_utils import (
    _align_labeled_mask,
    _grid_horiz_shape,
    _move_source_to_end,
    _normalize_axis,
    _target_horiz_coords,
)
from ._policy import resolve_optional_nonlinear_policy
from .conservative import (
    ChunkSizeSpec,
    _apply_lazy_da_named_chunks,
    _execute_da_chunks_or_slabs,
    _run_horiz_lazy_array,
    _run_horiz_slabbed_moved,
    conservative_interpolate,
    healpix_interpolate,
)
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
from .unstructured import (
    dispatch_unstructured_method,
    is_unstructured_method,
    resolve_unstructured_dispatch,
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
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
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
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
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
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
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
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
    **method_kwargs: Any,
) -> xr.DataArray | xr.Dataset | np.ndarray:
    """Interpolate horizontal fields with the native Pure-Rust OpenIFS CY49R1 / MIR path.

    Supports all OpenIFS/FULLPOS horizontal routines (``FPINT4``, ``FPINT12``,
    ``FPINT4X``/``SUHOWLSM``, ``LAQMLIMITER`` ``"cubic_qm"``, ``LAITRI_WENO`` ``"weno"``,
    ``FPNEAR``, ``FPAVG``, ``SLEXTPOL``), ECMWF MIR conservative (``"conservative"``)
    and HEALPix routines, as well as MIR 1.30.2 unstructured/curvilinear methods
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
    100% backward compatibility with default legacy polar guards). ``"cubic_qm"`` and ``"weno"`` always use
    full across-pole ``SLEXTPOL`` virtual rows.
    """
    _validate_chunk_size_arg(chunk_size, 1)
    _prepared_geom = method_kwargs.pop("_prepared_geom", None)
    norm_method_early = str(method).strip().lower().replace("-", "_")
    policy = resolve_optional_nonlinear_policy(
        nonlinear=nonlinear,
        missing_policy=missing_policy,
        allow_spectral_default=False,
    )

    def _call_unstructured(eff_method: str, *, pass_source_coords: bool) -> Any:
        if target_mask is not None:
            raise ValueError(
                f"use src_lsm/tgt_lsm rather than target_mask with method={method!r}"
            )
        if policy is not None:
            method_kwargs["missing_policy"] = policy
        extra_coords = (
            {"source_lats": source_lats, "source_lons": source_lons}
            if pass_source_coords
            else {}
        )
        return dispatch_unstructured_method(
            values,
            method=eff_method,
            source_grid=source_grid,
            target_grid=target_grid,
            target_lats=target_lats,
            target_lons=target_lons,
            source_mask=source_mask,
            axis=-1 if axis is None else axis,
            chunk_size=chunk_size,
            chunks=chunks,
            num_threads=num_threads,
            keep_attrs=keep_attrs,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            _prepared_geom=_prepared_geom,
            **extra_coords,
            **method_kwargs,
        )

    if norm_method_early in {"conservative", "gridbox", "area_weighted"}:
        if source_lats is not None or source_lons is not None:
            raise ValueError(
                f"source_lats/source_lons require an unstructured method ('knn', 'nearest_lsm', 'voronoi', 'fe', or 'restructure'), got method={method!r}"
            )
        if method_kwargs:
            bad = ", ".join(sorted(method_kwargs))
            raise TypeError(
                f"horizontal_interpolate() got unexpected keyword argument(s) for method={method!r}: {bad}"
            )
        unsupported_cons = [
            name
            for name, active in (
                ("fallback_radius", int(fallback_radius) > 0),
                ("average_radius", int(average_radius) != 1),
                ("shape_preserving", bool(shape_preserving)),
            )
            if active
        ]
        if unsupported_cons:
            raise FullposNotImplementedError(
                f"horizontal_interpolate() does not support {', '.join(unsupported_cons)} "
                f"with method={method!r}"
            )
        if target_grid is None:
            raise ValueError("target_grid is required for method='conservative'")
        eff_cons_values = _replace_missing_sentinel_with_nan(
            values,
            missing_value,
            is_xarray_mode=is_xarray(values),
            source_grid=source_grid,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
        )
        eff_axis = -1 if axis is None else axis
        with use_prepared_geom(_prepared_geom):
            out = conservative_interpolate(
                eff_cons_values,
                source_grid=source_grid,
                target_grid=target_grid,
                source_mask=source_mask,
                missing_policy=policy,
                axis=eff_axis,
                chunk_size=chunk_size,
                chunks=chunks,
                num_threads=num_threads,
                keep_attrs=keep_attrs,
                variables=variables,
                skip_non_horizontal=skip_non_horizontal,
            )
        if target_mask is not None:
            out = _apply_target_mask_to_output(
                out,
                target_mask=target_mask,
                target_grid=target_grid,
                input_obj=values,
                source_grid=source_grid,
                axis=eff_axis,
                is_xarray_mode=is_xarray(values),
                variables=variables,
                skip_non_horizontal=skip_non_horizontal,
                keep_attrs=keep_attrs,
            )
        return out

    unstructured_dispatch = resolve_unstructured_dispatch(
        source_grid, method, method_kwargs
    )
    if unstructured_dispatch is not None:
        eff_method, eff_kwargs = unstructured_dispatch
        method_kwargs.clear()
        method_kwargs.update(eff_kwargs)
        pass_coords = is_unstructured_method(norm_method_early)
        return _call_unstructured(eff_method, pass_source_coords=pass_coords)
    if source_lats is not None or source_lons is not None:
        raise ValueError(
            f"source_lats/source_lons require an unstructured method ('knn', 'nearest_lsm', 'voronoi', 'fe', or 'restructure'), got method={method!r}"
        )
    if method_kwargs:
        bad = ", ".join(sorted(method_kwargs))
        raise TypeError(
            f"horizontal_interpolate() got unexpected keyword argument(s) for method={method!r}: {bad}"
        )
    src_is_hp = source_grid is not None and is_healpix_grid(source_grid)
    if not src_is_hp and source_grid is None and is_xarray(values):
        try:
            src_is_hp = isinstance(infer_source_grid(values), HealpixGrid)
        except ValueError:
            src_is_hp = False
    tgt_is_hp = target_grid is not None and is_healpix_grid(target_grid)
    if src_is_hp or tgt_is_hp:
        has_masked_or_nonlinear = (
            missing_value is not None
            or policy is not None
            or source_mask is not None
            or target_mask is not None
            or int(fallback_radius) > 0
            or _normalize_method(method)
            in {"quadratic12", "cubic_qm", "weno", "average"}
        )
        if src_is_hp:
            ignored = [
                name
                for name, active in (
                    ("source_mask", source_mask is not None),
                    ("target_mask", target_mask is not None),
                    ("missing_value", missing_value is not None),
                    ("fallback_radius", int(fallback_radius) > 0),
                    ("average_radius", int(average_radius) != 1),
                    ("shape_preserving", bool(shape_preserving)),
                )
                if active
            ]
            if ignored:
                raise FullposNotImplementedError(
                    f"horizontal_interpolate() does not support {', '.join(ignored)} "
                    "for HEALPix sources; use regrid(..., method='masked') with "
                    "source_mask/target_mask/missing_value instead"
                )
        if src_is_hp or not has_masked_or_nonlinear:
            with use_prepared_geom(_prepared_geom):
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
                    chunk_size=chunk_size,
                    chunks=chunks,
                    num_threads=num_threads,
                    keep_attrs=keep_attrs,
                    variables=variables,
                    skip_non_horizontal=skip_non_horizontal,
                )
    cached_target = (
        _prepared_geom.get_resolved_target(target_grid)
        if (
            _prepared_geom is not None
            and target_grid is not None
            and target_lats is None
            and target_lons is None
        )
        else None
    )
    resolved_target = (
        cached_target
        if cached_target is not None
        else _resolve_target(
            target_lats=target_lats,
            target_lons=target_lons,
            target_grid=target_grid,
        )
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
            chunk_size=chunk_size,
            chunks=chunks,
            num_threads=num_threads,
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
            chunk_size=chunk_size,
            chunks=chunks,
            num_threads=num_threads,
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
    return _horizontal_interpolate(
        values,
        source_grid=source_grid,
        source_pl=source_pl,
        resolved_target=resolved_target,
        method=method,
        shape_preserving=shape_preserving,
        polar_mode=polar_mode,
        axis=axis,
        chunk_size=chunk_size,
        num_threads=num_threads,
        average_radius=average_radius,
        fallback_radius=int(fallback_radius),
        source_mask=source_mask,
        target_mask=target_mask,
        missing_value=missing_value,
        missing_mode=policy,
        _prepared_geom=_prepared_geom,
    )


@overload
def nearest_interpolate(values: xr.DataArray, **kwargs: Any) -> xr.DataArray: ...


@overload
def nearest_interpolate(values: xr.Dataset, **kwargs: Any) -> xr.Dataset: ...


@overload
def nearest_interpolate(values: np.ndarray, **kwargs: Any) -> np.ndarray: ...


def nearest_interpolate(
    values: Any, **kwargs: Any
) -> xr.DataArray | xr.Dataset | np.ndarray:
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


def bilinear_interpolate(
    values: Any, **kwargs: Any
) -> xr.DataArray | xr.Dataset | np.ndarray:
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


def quadratic12_interpolate(
    values: Any, **kwargs: Any
) -> xr.DataArray | xr.Dataset | np.ndarray:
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


def average_interpolate(
    values: Any, **kwargs: Any
) -> xr.DataArray | xr.Dataset | np.ndarray:
    """Interpolate using an average over a square source-grid halo.

    See ``horizontal_interpolate`` for packed reduced Gaussian metadata and
    source-mask handling.
    """
    return horizontal_interpolate(values, method="average", **kwargs)


def _source_is_latlon_like(*, source_grid=None, src_lats=None, attrs=None) -> bool:
    """Return ``True`` when the source behaves as a regular lat/lon grid (pole-inclusive rows)."""
    if source_grid is not None and is_regular_latlon_grid(source_grid):
        return True
    if (
        attrs
        and str(attrs.get("GRIB_gridType", attrs.get("gridType", ""))).strip()
        == "regular_ll"
    ):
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
    return _source_is_latlon_like(
        source_grid=source_grid, src_lats=src_lats, attrs=attrs
    )


_PACKED_1D_MASK_DIMS: tuple[tuple[str, ...], ...] = (
    ("values",),
    ("points",),
    ("cell",),
    ("cells",),
    ("node",),
    ("nodes",),
    ("pixel",),
    ("pixels",),
    ("rgrid",),
    ("ncells",),
)


def _extract_target_mask_array(
    target_mask: Any,
    target_shape: tuple[int, ...],
    *,
    target_dims: tuple[str, ...] | None = None,
    target_grid: Any = None,
    allow_flat_1d: bool = False,
    keep_lazy: bool = False,
) -> Any:
    """Validate and align a NumPy or xarray.DataArray target_mask to target horizontal dims."""
    if target_mask is None:
        return None
    if target_dims is None and target_grid is not None:
        target_dims, _ = _target_horiz_coords(target_grid)
    if is_dataarray(target_mask):
        tm_dims = tuple(str(d) for d in target_mask.dims)
        if len(target_shape) == 1:
            if target_dims is not None and len(target_dims) == 1:
                candidates: tuple[tuple[str, ...], ...] = (
                    _PACKED_1D_MASK_DIMS
                    if target_dims == ("values",)
                    else (target_dims,)
                )
            else:
                candidates = _PACKED_1D_MASK_DIMS
        elif target_dims is not None:
            if target_dims == ("latitude", "longitude"):
                candidates = (("latitude", "longitude"), ("lat", "lon"))
            else:
                candidates = (target_dims,)
        elif len(target_shape) == 2:
            candidates = (
                ("latitude", "longitude"),
                ("lat", "lon"),
                ("target_y", "target_x"),
            )
        else:
            candidates = (tuple(f"target_{idx}" for idx in range(len(target_shape))),)

        aligned_da = None
        for expected_dims in candidates:
            if target_mask.ndim == len(expected_dims) and set(tm_dims) == set(
                expected_dims
            ):
                aligned_da = (
                    target_mask
                    if tm_dims == expected_dims
                    else target_mask.transpose(*expected_dims)
                )
                break
        if aligned_da is None:
            expected_desc = " or ".join(repr(c) for c in candidates)
            raise ValueError(
                f"target_mask dims {tm_dims} must match target horizontal dims {expected_desc}"
            )
        if keep_lazy and is_dask_xarray(aligned_da):
            mask_lazy = coerce_lazy_bool_mask(aligned_da.data, name="target_mask")
            if mask_lazy.shape != target_shape:
                raise ValueError(
                    f"target_mask must have target horizontal shape {target_shape}, got {mask_lazy.shape}"
                )
            return mask_lazy
        mask = coerce_bool_mask(aligned_da.values, name="target_mask")
        if mask.shape != target_shape:
            raise ValueError(
                f"target_mask must have target horizontal shape {target_shape}, got {mask.shape}"
            )
        return mask

    if keep_lazy and is_dask_array(target_mask):
        mask_lazy = coerce_lazy_bool_mask(target_mask, name="target_mask")
        if mask_lazy.shape != target_shape and not (
            allow_flat_1d and mask_lazy.shape == (int(math.prod(target_shape)),)
        ):
            raise ValueError(
                f"target_mask must have target horizontal shape {target_shape}, got {mask_lazy.shape}"
            )
        return mask_lazy

    mask = coerce_bool_mask(target_mask, name="target_mask")
    if mask.shape != target_shape and not (
        allow_flat_1d and mask.shape == (int(math.prod(target_shape)),)
    ):
        raise ValueError(
            f"target_mask must have target horizontal shape {target_shape}, got {mask.shape}"
        )
    return mask


def _should_skip_dataset_var(
    name: str,
    input_obj: Any,
    *,
    selected_set: set[str] | None,
    skip_non_horizontal: bool,
    source_grid: Any,
    ds_source_grid: Any,
) -> bool:
    if selected_set is not None:
        return name not in selected_set
    if skip_non_horizontal and is_dataset(input_obj) and name in input_obj.data_vars:
        from .regridder import _has_horizontal_dims_for_grid

        src_da = input_obj[name]
        eff_src = _effective_dataset_var_source_grid(
            src_da, source_grid, ds_source_grid
        )
        if eff_src is None:
            try:
                eff_src = infer_source_grid(src_da)
            except ValueError:
                eff_src = None
        if eff_src is not None:
            return not _has_horizontal_dims_for_grid(src_da, parse_grid(eff_src))
        return not (
            ("latitude" in src_da.coords or "lat" in src_da.coords)
            and ("longitude" in src_da.coords or "lon" in src_da.coords)
        )
    return False


def _replace_missing_sentinel_with_nan(
    obj: Any,
    missing_value: Any,
    *,
    is_xarray_mode: bool,
    src_hp_npoints: int | None = None,
    source_grid: Any = None,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> Any:
    if missing_value is None:
        return obj
    mv = float(missing_value)
    if np.isnan(mv):
        return obj
    if is_xarray_mode and is_dataset(obj):
        selected_set = None if variables is None else {str(v) for v in variables}
        ds_source_grid = (
            _infer_dataset_source_grid_fallback(obj)
            if (selected_set is None and skip_non_horizontal and source_grid is None)
            else None
        )
        out_vars: dict[str, Any] = {}
        for name, da in obj.data_vars.items():
            name_s = str(name)
            if _should_skip_dataset_var(
                name_s,
                obj,
                selected_set=selected_set,
                skip_non_horizontal=skip_non_horizontal,
                source_grid=source_grid,
                ds_source_grid=ds_source_grid,
            ):
                out_vars[name_s] = da
            elif da.ndim > 0 and (
                src_hp_npoints is None
                or any(int(s) == src_hp_npoints for s in da.shape)
            ):
                out_vars[name_s] = da.where(da != mv)
            else:
                out_vars[name_s] = da
        return obj.assign(out_vars)
    if is_xarray_mode and is_dataarray(obj):
        return obj.where(obj != mv)
    if is_dask_array(obj):
        import dask.array as lazy_mod

        dt = np.float32 if np.dtype(obj.dtype) == np.float32 else np.float64
        arr_f = obj.astype(dt) if np.dtype(obj.dtype) != dt else obj
        return lazy_mod.where(arr_f == mv, dt(np.nan), arr_f)
    arr = np.asarray(obj)
    dt = np.float32 if arr.dtype == np.float32 else np.float64
    arr_f = np.asarray(arr, dtype=dt)
    return np.where(arr_f == mv, dt(np.nan), arr_f)


def _apply_target_mask_to_output(
    out: Any,
    *,
    target_mask: Any,
    target_grid: Any,
    input_obj: Any,
    source_grid: Any = None,
    axis: int | tuple[int, ...] | None = -1,
    is_xarray_mode: bool = False,
    variables: Any = None,
    skip_non_horizontal: bool = True,
    keep_attrs: bool = True,
) -> Any:
    if target_mask is None:
        return out
    tgt_parsed = parse_grid(target_grid)
    t_shape = _grid_horiz_shape(tgt_parsed)
    t_mask = _extract_target_mask_array(target_mask, t_shape, target_grid=tgt_parsed)
    if t_mask is None:
        return out
    if is_xarray_mode and is_dataarray(out):
        t_hdims, _ = _target_horiz_coords(tgt_parsed)
        xr = import_xarray()
        saved_attrs = dict(out.attrs) if keep_attrs else {}
        saved_name = out.name
        masked = out.where(xr.DataArray(t_mask, dims=t_hdims))
        masked.attrs = saved_attrs
        masked.name = saved_name
        return masked
    if is_xarray_mode and is_dataset(out):
        t_hdims, _ = _target_horiz_coords(tgt_parsed)
        xr = import_xarray()
        t_mask_da = xr.DataArray(t_mask, dims=t_hdims)
        selected_set = None if variables is None else {str(v) for v in variables}
        ds_source_grid = (
            _infer_dataset_source_grid_fallback(input_obj)
            if (
                selected_set is None
                and skip_non_horizontal
                and source_grid is None
                and is_dataset(input_obj)
            )
            else None
        )
        for _name in list(out.data_vars):
            da = out[_name]
            if _should_skip_dataset_var(
                str(_name),
                input_obj,
                selected_set=selected_set,
                skip_non_horizontal=skip_non_horizontal,
                source_grid=source_grid,
                ds_source_grid=ds_source_grid,
            ):
                continue
            if all(d in da.dims for d in t_hdims) and (
                tuple(int(da.sizes[d]) for d in t_hdims) == t_shape
            ):
                saved_var_attrs = dict(da.attrs) if keep_attrs else {}
                masked_da = da.where(t_mask_da)
                masked_da.attrs = saved_var_attrs
                out[_name] = masked_da
        return out

    in_ndim = (
        int(input_obj.ndim)
        if hasattr(input_obj, "ndim")
        else int(np.asarray(input_obj).ndim)
    )
    out_ndim = int(out.ndim)
    if axis is None or axis == -1:
        tgt_start = out_ndim - len(t_shape)
    elif isinstance(axis, tuple):
        norm_axes = tuple(a if a >= 0 else a + in_ndim for a in axis)
        tgt_start = min(norm_axes)
    else:
        tgt_start = axis if axis >= 0 else axis + in_ndim
    b_shape = (1,) * tgt_start + t_shape + (1,) * (out_ndim - tgt_start - len(t_shape))
    t_mask_b = t_mask.reshape(b_shape)
    fill_nan = np.dtype(out.dtype).type(np.nan)
    if is_dask_array(out):
        import dask.array as lazy_mod

        return lazy_mod.where(t_mask_b, out, fill_nan)
    return np.where(t_mask_b, out, fill_nan)


def _target_deg_arrays(resolved_target: dict) -> tuple[np.ndarray, np.ndarray]:
    lats = resolved_target.get("lats")
    lons = resolved_target.get("lons")
    if lats is not None and lons is not None:
        return lats, lons
    lock = resolved_target.get("_lock")
    if lock is not None:
        with lock:
            lats = resolved_target.get("lats")
            lons = resolved_target.get("lons")
            if lats is not None and lons is not None:
                return lats, lons
            lats_2d, lons_2d = np.meshgrid(
                resolved_target["lats_1d"], resolved_target["lons_1d"], indexing="ij"
            )
            lats_2d = _freeze_ro_array(lats_2d)
            lons_2d = _freeze_ro_array(lons_2d)
            resolved_target["lats"] = lats_2d
            resolved_target["lons"] = lons_2d
            return lats_2d, lons_2d
    lats_2d, lons_2d = np.meshgrid(
        resolved_target["lats_1d"], resolved_target["lons_1d"], indexing="ij"
    )
    resolved_target["lats"] = lats_2d
    resolved_target["lons"] = lons_2d
    return lats_2d, lons_2d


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

    def _compute() -> tuple[np.ndarray, np.ndarray]:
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
            flat_lats = np.ascontiguousarray(
                np.deg2rad(tgt_lats.reshape(-1)), dtype=np.float64
            )
            flat_lons = np.ascontiguousarray(
                np.deg2rad(eff_lons.reshape(-1)), dtype=np.float64
            )
        return flat_lats, flat_lons

    lock = resolved_target.get("_lock")
    if lock is not None:
        with lock:
            cached = cache.get(key)
            if cached is not None:
                return cached
            flat_lats, flat_lons = _compute()
            pair = (_freeze_ro_array(flat_lats), _freeze_ro_array(flat_lons))
            cache[key] = pair
            return pair

    pair = _compute()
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


def _build_horizontal_slab_runner(
    *,
    src_lats: np.ndarray | None,
    src_lons: np.ndarray | None,
    nloen: np.ndarray | None,
    source_shape: tuple[int, ...],
    resolved_target: dict,
    method: str,
    shape_preserving: bool,
    polar_mode: str,
    average_radius: int,
    fallback_radius: int,
    source_mask: Any,
    target_mask: Any,
    tgt_mask_arr: np.ndarray | None,
    missing_value: Any,
    missing_mode: str | None,
    source_grid: Any,
    attrs: Any,
    out_dtype: np.dtype[Any],
    _prepared_geom: Any = None,
):
    """Build a shared slab-level kernel runner for regular/reduced/masked horizontal interpolation."""
    tgt_shape = resolved_target["shape"]
    use_masked_base = _should_use_masked_engine(
        method=method,
        source_mask=source_mask,
        target_mask=target_mask,
        missing_value=missing_value,
        fallback_radius=fallback_radius,
        missing_mode=missing_mode,
        source_grid=source_grid,
        src_lats=src_lats,
        attrs=attrs,
    )
    eff_missing_mode = missing_mode or "renormalize"
    # Regular lat/lon sources keep pole-inclusive SLEXTPOL rows on the masked engine; every
    # other source honors the requested polar_mode so finite planes are invariant to NaN siblings.
    masked_polar_mode = (
        "slextpol"
        if _source_is_latlon_like(
            source_grid=source_grid, src_lats=src_lats, attrs=attrs
        )
        else polar_mode
    )
    normalized_method = _normalize_method(method)
    mono = bool(shape_preserving or _method_implies_shape_preserving(method))
    kslw = int(average_radius) if normalized_method in {"nearest", "average"} else 1
    kernel = _select_horizontal_kernel(method)
    batch_kernel = _select_horizontal_batch_kernel(method)

    use_prepared_regular = (
        normalized_method not in {"nearest", "average"}
        and kernel is _ORIG_REGULAR_SINGLE
        and batch_kernel is _ORIG_REGULAR_BATCH
    )
    use_prepared_halo = (
        normalized_method in {"nearest", "average"}
        and kernel is _ORIG_HALO_SINGLE
        and batch_kernel is _ORIG_HALO_BATCH
    )
    use_prepared_masked = (
        horizontal_masked_regular_kernel is _ORIG_MASKED_SINGLE
        and horizontal_masked_regular_kernel_batch is _ORIG_MASKED_BATCH
    )
    can_use_prepared = (
        use_prepared_masked
        if use_masked_base
        else (use_prepared_regular or use_prepared_halo)
    )
    if (
        not use_masked_base
        and missing_mode is not None
        and not use_prepared_masked
        and can_use_prepared
    ):
        can_use_prepared = True

    prepared_meta = None
    if can_use_prepared or (
        not use_masked_base and missing_mode is not None and use_prepared_masked
    ):
        prepared_source_meta = (
            _prepared_geom.get_horiz_prepared_source_meta(source_grid)
            if _prepared_geom is not None
            else None
        )
        if prepared_source_meta is not None:
            flip_lat, flip_lon, drop_seam, src_lats_rad, lon0, nloen_i32, nsrc_n = (
                prepared_source_meta
            )
        else:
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
        if use_prepared_halo and kslw <= 0:
            raise ValueError(
                "average_radius must be positive for nearest/average interpolation"
            )
        prepared_meta = (
            flip_lat,
            flip_lon,
            drop_seam,
            src_lats_rad,
            nloen_i32,
            nsrc_n,
            flat_tgt_lats_rad,
            flat_tgt_lons_rad,
            flat_tgt_mask,
        )

    tgt_deg_cache: tuple[np.ndarray, np.ndarray] | None = None

    def _run_slab(
        flat_slab: np.ndarray,
        mask_slab: np.ndarray | None,
        tgt_mask_override: np.ndarray | None = None,
    ) -> np.ndarray:
        nonlocal tgt_deg_cache
        eff_tgt_mask = tgt_mask_arr if tgt_mask_override is None else tgt_mask_override
        is_single = flat_slab.ndim == 1
        n_rows = 1 if is_single else flat_slab.shape[0]
        use_masked = use_masked_base
        if (
            not use_masked
            and missing_mode is not None
            and not np.isfinite(flat_slab).all()
        ):
            use_masked = True

        use_prep = (
            use_prepared_masked
            if use_masked
            else (use_prepared_regular or use_prepared_halo)
        ) and prepared_meta is not None
        if use_prep:
            assert prepared_meta is not None
            (
                flip_lat,
                flip_lon,
                drop_seam,
                src_lats_rad,
                nloen_i32,
                nsrc_n,
                flat_tgt_lats_rad,
                flat_tgt_lons_rad,
                flat_tgt_mask,
            ) = prepared_meta
            eff_flat_tgt_mask = (
                flat_tgt_mask
                if tgt_mask_override is None
                else np.ascontiguousarray(tgt_mask_override.reshape(-1), dtype=bool)
            )

            def _orient_flat(arr_in: np.ndarray, target_dt: Any) -> np.ndarray:
                row_single = arr_in.ndim == 1
                nd = (
                    arr_in.reshape(source_shape)
                    if row_single
                    else arr_in.reshape((arr_in.shape[0],) + source_shape)
                )
                reg = _apply_regular_orient(nd, flip_lat, flip_lon, drop_seam)
                contig = np.ascontiguousarray(reg, dtype=target_dt)
                return (
                    contig.reshape(-1)
                    if row_single
                    else contig.reshape((arr_in.shape[0], nsrc_n))
                )

            if nloen is None and (flip_lat or flip_lon or drop_seam):
                fields_c = _orient_flat(flat_slab, out_dtype)
                mask_c = None if mask_slab is None else _orient_flat(mask_slab, bool)
            else:
                fields_c = (
                    flat_slab
                    if (flat_slab.dtype == out_dtype and flat_slab.flags.c_contiguous)
                    else np.ascontiguousarray(flat_slab, dtype=out_dtype)
                )
                mask_c = (
                    None
                    if mask_slab is None
                    else np.ascontiguousarray(mask_slab, dtype=bool)
                )

            f1 = fields_c if is_single else fields_c[0]
            if use_masked:
                norm_m = _normalize_any_method(normalized_method)
                norm_p = _normalize_polar_mode(masked_polar_mode)
                if n_rows == 1:
                    sm1 = (
                        None
                        if mask_c is None
                        else (mask_c if mask_c.ndim == 1 else mask_c[0])
                    )
                    out = _horizontal_masked_regular_kernel_single_prepared(
                        f1,
                        nloen_i32,
                        src_lats_rad,
                        flat_tgt_lats_rad,
                        flat_tgt_lons_rad,
                        tgt_shape,
                        normalized_method=norm_m,
                        monotonic=mono,
                        kslwide=kslw,
                        flat_src_mask=sm1,
                        flat_tgt_mask=eff_flat_tgt_mask,
                        missing_value=missing_value,
                        fallback_radius=fallback_radius,
                        fill_value=float("nan"),
                        missing_mode=eff_missing_mode,
                        polar_mode=norm_p,
                    )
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
                        flat_tgt_mask=eff_flat_tgt_mask,
                        missing_value=missing_value,
                        fallback_radius=fallback_radius,
                        fill_value=float("nan"),
                        missing_mode=eff_missing_mode,
                        polar_mode=norm_p,
                    )
            elif use_prepared_regular:
                norm_m = _normalize_regular_method(normalized_method)
                norm_p = _normalize_polar_mode(polar_mode)
                if n_rows == 1:
                    out = _horizontal_regular_kernel_single_prepared(
                        f1,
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
                if n_rows == 1:
                    out = _horizontal_halo_kernel_single_prepared(
                        f1,
                        nloen_i32,
                        src_lats_rad,
                        flat_tgt_lats_rad,
                        flat_tgt_lons_rad,
                        tgt_shape,
                        normalized_method=norm_m,
                        kslwide=kslw,
                    )
                else:
                    out = _horizontal_halo_kernel_batch_prepared(
                        fields_c,
                        nloen_i32,
                        src_lats_rad,
                        flat_tgt_lats_rad,
                        flat_tgt_lons_rad,
                        tgt_shape,
                        normalized_method=norm_m,
                        kslwide=kslw,
                    )
            if n_rows == 1 and not is_single:
                out = out.reshape((1,) + tgt_shape)
        else:
            if tgt_deg_cache is None:
                tgt_deg_cache = _target_deg_arrays(resolved_target)
            tgt_lats, tgt_lons = tgt_deg_cache

            def _shape_for_kernel(arr: np.ndarray, row_single: bool) -> np.ndarray:
                if nloen is not None:
                    return arr
                return (
                    arr.reshape(source_shape)
                    if row_single
                    else arr.reshape((arr.shape[0],) + source_shape)
                )

            field_in = (
                _shape_for_kernel(flat_slab if is_single else flat_slab[0], True)
                if n_rows == 1
                else _shape_for_kernel(flat_slab, False)
            )
            if use_masked:
                if mask_slab is None:
                    mask_in = None
                elif n_rows == 1:
                    m_raw = mask_slab if mask_slab.ndim == 1 else mask_slab[0]
                    mask_in = _shape_for_kernel(m_raw, True)
                else:
                    mask_in = _shape_for_kernel(mask_slab, mask_slab.ndim == 1)
                masked_fn = (
                    horizontal_masked_regular_kernel
                    if n_rows == 1
                    else horizontal_masked_regular_kernel_batch
                )
                out = masked_fn(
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
                    target_mask=eff_tgt_mask,
                    missing_value=missing_value,
                    fallback_radius=fallback_radius,
                    missing_mode=eff_missing_mode,
                    polar_mode=masked_polar_mode,
                )
            else:
                active_fn = kernel if n_rows == 1 else batch_kernel
                out = active_fn(
                    field_in,
                    source_lats=src_lats,
                    source_lons=src_lons,
                    source_pl=nloen,
                    target_lats=tgt_lats,
                    target_lons=tgt_lons,
                    method=normalized_method,
                    **_regular_kwargs(method, shape_preserving, polar_mode),
                    **_halo_kwargs(method, average_radius),
                )
            if n_rows == 1 and not is_single:
                out = out.reshape((1,) + tgt_shape)

        if not use_masked and eff_tgt_mask is not None:
            mask_b = (
                eff_tgt_mask if is_single else eff_tgt_mask.reshape((1,) + tgt_shape)
            )
            out = np.where(mask_b, out, out_dtype.type(np.nan))
        if out.dtype != out_dtype:
            out = np.asarray(out, dtype=out_dtype)
        return out

    return _run_slab


def _horizontal_interpolate(
    values,
    *,
    source_grid,
    source_pl,
    resolved_target: dict,
    method: str,
    shape_preserving: bool,
    polar_mode: str,
    axis: int | tuple[int, int] | None,
    chunk_size: ChunkSizeSpec,
    num_threads: int | None,
    average_radius: int,
    fallback_radius: int,
    source_mask,
    target_mask,
    missing_value,
    missing_mode: str | None = None,
    _prepared_geom: Any = None,
) -> Any:
    is_dask = is_dask_array(values)
    cached_src_meta = (
        _prepared_geom.get_horiz_source_meta(source_grid)
        if (
            _prepared_geom is not None and source_pl is None and source_grid is not None
        )
        else None
    )
    if cached_src_meta is not None:
        nloen = cached_src_meta["nloen"]
        source_shape = cached_src_meta["source_shape"]
        src_lats = cached_src_meta["src_lats"]
        src_lons = cached_src_meta["src_lons"]
        runner_prepared_geom = _prepared_geom
    else:
        nloen = _resolve_source_pl(
            source_pl=source_pl, source_grid=source_grid, attrs=None
        )
        source_shape, src_lats, src_lons = _resolve_source_geometry(
            source_pl=nloen,
            source_grid=source_grid,
            values=values,
        )
        runner_prepared_geom = None
    tgt_shape = resolved_target["shape"]
    tgt_mask_arr = _extract_target_mask_array(
        target_mask, tgt_shape, target_grid=resolved_target.get("grid"), keep_lazy=True
    )
    tgt_mask_is_dask = is_dask_array(tgt_mask_arr)
    disk_mask = resolved_target.get("disk_mask")
    static_tgt_mask: np.ndarray | None = None if tgt_mask_is_dask else tgt_mask_arr
    if not tgt_mask_is_dask and disk_mask is not None:
        static_tgt_mask = (
            disk_mask if static_tgt_mask is None else (static_tgt_mask & disk_mask)
        )
    val_dtype = np.dtype(values.dtype) if is_dask else np.asarray(values).dtype
    out_dtype = (
        np.dtype(np.float32) if val_dtype == np.float32 else np.dtype(np.float64)
    )
    run_slab = _build_horizontal_slab_runner(
        src_lats=src_lats,
        src_lons=src_lons,
        nloen=nloen,
        source_shape=source_shape,
        resolved_target=resolved_target,
        method=method,
        shape_preserving=shape_preserving,
        polar_mode=polar_mode,
        average_radius=average_radius,
        fallback_radius=fallback_radius,
        source_mask=source_mask,
        target_mask=target_mask,
        tgt_mask_arr=static_tgt_mask,
        missing_value=missing_value,
        missing_mode=missing_mode,
        source_grid=source_grid,
        attrs=None,
        out_dtype=out_dtype,
        _prepared_geom=runner_prepared_geom,
    )

    def _exec_moved(
        arr_in: np.ndarray,
        lead_shape: tuple[int, ...],
        mask_arg: np.ndarray | None,
        tgt_mask_block: np.ndarray | None = None,
    ) -> np.ndarray:
        slab_fn = (
            run_slab
            if tgt_mask_block is None
            else (
                lambda flat_s, mask_s: run_slab(
                    flat_s, mask_s, tgt_mask_override=tgt_mask_block
                )
            )
        )
        return _run_horiz_slabbed_moved(
            arr_in,
            leading_shape=lead_shape,
            horiz_shape=source_shape,
            tgt_shape=tgt_shape,
            work_dtype=out_dtype,
            out_dtype=out_dtype,
            chunk_size=chunk_size,
            num_threads=num_threads,
            operator_name=f"horizontal_{method}",
            mask_arg=mask_arg,
            rust_self_chunked=True,
            run_slab=slab_fn,
        )

    if is_dask or tgt_mask_is_dask:
        if is_dask_xarray(source_mask) or is_dask_array(source_mask):
            raise ValueError(
                "Dask-backed source_mask is not supported; pass NumPy mask"
            )
        if is_dask:
            d_values: Any = values
        else:
            import dask.array as dask_da

            vals_np = np.asarray(values)
            d_values = dask_da.from_array(vals_np, chunks=vals_np.shape)
        axes = _normalize_axis(axis, d_values.ndim, len(source_shape))
        lead_count = math.prod(
            int(d_values.shape[i]) for i in range(d_values.ndim) if i not in axes
        )
        static_mask = _prepare_source_mask(
            source_mask,
            values_shape=d_values.shape,
            source_shape=source_shape,
            axis=axis,
            flat_count=lead_count,
        )
        if static_mask is not None and static_mask.ndim >= 2:
            raise ValueError("Dask horizontal_interpolate requires spatial source_mask")

        def _run_lazy_block(blk: np.ndarray, *aux_blks: np.ndarray) -> np.ndarray:
            tm_blk: np.ndarray | None = None
            if tgt_mask_is_dask:
                tm_blk = np.asarray(aux_blks[0], dtype=bool).reshape(tgt_shape)
                if disk_mask is not None:
                    tm_blk = tm_blk & disk_mask
            return _exec_moved(
                blk, blk.shape[: blk.ndim - len(source_shape)], static_mask, tm_blk
            )

        return _run_horiz_lazy_array(
            d_values,
            horiz_shape=source_shape,
            tgt_shape=tgt_shape,
            axis=-1 if axis is None else axis,
            chunk_size=chunk_size,
            num_threads=num_threads,
            out_dtype_override=out_dtype,
            aux_spatial_arrays=(tgt_mask_arr,) if tgt_mask_is_dask else (),
            run_block=_run_lazy_block,
        )

    arr = np.asarray(values)
    moved, leading_shape, original_axes = _move_source_to_end(arr, source_shape, axis)
    flat_count = 1 if not leading_shape else int(np.prod(leading_shape))
    flat_mask = _prepare_source_mask(
        source_mask,
        values_shape=arr.shape,
        source_shape=source_shape,
        axis=axis,
        flat_count=flat_count,
    )
    result = _exec_moved(moved, leading_shape, flat_mask)
    if original_axes is None:
        return result
    return _move_horizontal_from_end(
        result, tgt_shape, original_axes, len(source_shape)
    )


def _horizontal_interpolate_data_array(
    obj: xr.DataArray,
    *,
    resolved_target: dict,
    method: str,
    source_grid: GridLike | None,
    source_pl,
    chunk_size: ChunkSizeSpec,
    chunks: dict[str, int] | None,
    num_threads: int | None,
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
        else _resolve_labeled_source(
            obj,
            source_grid=source_grid,
            source_pl=source_pl,
        )
    )
    leading_dims = [str(dim) for dim in obj.dims if dim not in source["dims"]]
    target_transpose_dims = (*leading_dims, *source["dims"])
    transposed = (
        obj
        if obj.dims == target_transpose_dims
        else obj.transpose(*target_transpose_dims)
    )
    src_lats = source["lats"]
    src_lons = source["lons"]
    nloen = source["pl"]
    source_shape = tuple(int(transposed.sizes[d]) for d in source["dims"])
    target_grid = resolved_target["grid"]
    tgt_shape = resolved_target["shape"]
    tgt_mask_arr = _extract_target_mask_array(
        target_mask, tgt_shape, target_grid=target_grid, keep_lazy=True
    )
    tgt_mask_is_dask = is_dask_array(tgt_mask_arr)
    disk_mask = resolved_target.get("disk_mask")
    static_tgt_mask: np.ndarray | None = None if tgt_mask_is_dask else tgt_mask_arr
    if not tgt_mask_is_dask and disk_mask is not None:
        static_tgt_mask = (
            disk_mask if static_tgt_mask is None else (static_tgt_mask & disk_mask)
        )
    prepared_mask = _prepare_da_source_mask(
        source_mask, transposed, source, leading_dims, orig_obj=obj
    )
    out_dtype = (
        np.dtype(np.float32) if transposed.dtype == np.float32 else np.dtype(np.float64)
    )
    run_slab = _build_horizontal_slab_runner(
        src_lats=src_lats,
        src_lons=src_lons,
        nloen=nloen,
        source_shape=source_shape,
        resolved_target=resolved_target,
        method=method,
        shape_preserving=shape_preserving,
        polar_mode=polar_mode,
        average_radius=average_radius,
        fallback_radius=fallback_radius,
        source_mask=source_mask,
        target_mask=target_mask,
        tgt_mask_arr=static_tgt_mask,
        missing_value=missing_value,
        missing_mode=missing_mode,
        source_grid=source_grid,
        attrs=obj.attrs,
        out_dtype=out_dtype,
    )

    def _exec_da_moved(
        arr_in: np.ndarray,
        lead_shape: tuple[int, ...],
        mask_arg: np.ndarray | None,
        tgt_mask_block: np.ndarray | None = None,
    ) -> np.ndarray:
        slab_fn = (
            run_slab
            if tgt_mask_block is None
            else (
                lambda flat_s, mask_s: run_slab(
                    flat_s, mask_s, tgt_mask_override=tgt_mask_block
                )
            )
        )
        return _run_horiz_slabbed_moved(
            arr_in,
            leading_shape=lead_shape,
            horiz_shape=source_shape,
            tgt_shape=tgt_shape,
            work_dtype=out_dtype,
            out_dtype=out_dtype,
            chunk_size=chunk_size,
            num_threads=num_threads,
            operator_name=f"horizontal_{method}",
            mask_arg=mask_arg,
            rust_self_chunked=True,
            run_slab=slab_fn,
        )

    if is_dask_xarray(transposed) or tgt_mask_is_dask:
        if is_dask_xarray(source_mask) or is_dask_array(source_mask):
            raise ValueError(
                "Dask-backed source_mask is not supported; pass NumPy/eager mask"
            )
        if is_dask_xarray(transposed):
            aligned = _apply_lazy_da_named_chunks(
                transposed, leading_dims, tuple(source["dims"]), chunks
            )
            aligned_data: Any = aligned.data
        else:
            import dask.array as dask_da

            t_np = np.asarray(transposed.values)
            aligned_data = dask_da.from_array(t_np, chunks=t_np.shape)
        src_hdims = tuple(source["dims"])
        n_src_pts = math.prod(source_shape)
        if prepared_mask is None:
            static_mask = None
        elif (
            prepared_mask.ndim == len(src_hdims) and prepared_mask.shape == source_shape
        ) or (prepared_mask.ndim == 1 and prepared_mask.shape == (n_src_pts,)):
            if (
                is_dataarray(prepared_mask)
                and tuple(str(d) for d in prepared_mask.dims) != src_hdims
            ):
                static_mask = None
            else:
                static_mask = coerce_bool_mask(
                    prepared_mask.values
                    if is_dataarray(prepared_mask)
                    else prepared_mask,
                    name="source_mask",
                ).reshape((n_src_pts,))
        else:
            static_mask = None
        if prepared_mask is not None and static_mask is None:
            raise ValueError("Dask horizontal_interpolate requires spatial source_mask")

        def _run_da_lazy_block(blk: np.ndarray, *aux_blks: np.ndarray) -> np.ndarray:
            tm_blk: np.ndarray | None = None
            if tgt_mask_is_dask:
                tm_blk = np.asarray(aux_blks[0], dtype=bool).reshape(tgt_shape)
                if disk_mask is not None:
                    tm_blk = tm_blk & disk_mask
            return _exec_da_moved(
                blk, blk.shape[: blk.ndim - len(source_shape)], static_mask, tm_blk
            )

        out_values: Any = _run_horiz_lazy_array(
            aligned_data,
            horiz_shape=source_shape,
            tgt_shape=tgt_shape,
            axis=-1,
            chunk_size=chunk_size,
            num_threads=num_threads,
            out_dtype_override=out_dtype,
            aux_spatial_arrays=(tgt_mask_arr,) if tgt_mask_is_dask else (),
            run_block=_run_da_lazy_block,
        )
    else:
        leading_shape_full = transposed.shape[: len(leading_dims)]

        def _run_eager_box(
            sub_data: np.ndarray,
            sub_lead: tuple[int, ...],
            lead_slice: tuple[slice, ...] | None,
        ) -> np.ndarray:
            box_mask: np.ndarray | None = None
            if prepared_mask is None:
                box_mask = None
            elif not sub_lead:
                box_mask = coerce_bool_mask(
                    prepared_mask.values
                    if is_dataarray(prepared_mask)
                    else prepared_mask,
                    name="source_mask",
                ).reshape((-1,))
            else:
                eff_slice = (
                    lead_slice
                    if lead_slice is not None
                    else tuple(slice(0, s) for s in leading_shape_full)
                )
                flat_shape_box = (int(np.prod(sub_lead)),) + source_shape
                bm = _mask_for_labeled_block_native(
                    prepared_mask, eff_slice, flat_shape_box
                )
                n_src_pts = int(np.prod(source_shape))
                if bm is None:
                    box_mask = None
                elif bm.shape == source_shape:
                    box_mask = bm.reshape((n_src_pts,))
                else:
                    box_mask = bm.reshape((flat_shape_box[0], n_src_pts))
            return _exec_da_moved(sub_data, sub_lead, box_mask)

        out_values = _execute_da_chunks_or_slabs(
            transposed,
            leading_dims=leading_dims,
            hdims=tuple(source["dims"]),
            tgt_shape=tgt_shape,
            chunks=chunks,
            chunk_size=chunk_size,
            num_threads=num_threads,
            operator_name=f"horizontal_{method}",
            run_eager_slab=_run_eager_box,
            out_dtype_override=out_dtype,
        )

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
    return xr.DataArray(
        out_values, dims=target_dims, coords=coords, name=obj.name, attrs=attrs
    )


def _horizontal_interpolate_dataset(
    obj: xr.Dataset,
    *,
    resolved_target: dict,
    validated_sources: dict[str, dict | None],
    method: str,
    source_grid: GridLike | None,
    source_pl,
    chunk_size: ChunkSizeSpec,
    chunks: dict[str, int] | None,
    num_threads: int | None,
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
    selected_set = (
        set(obj.data_vars) if variables is None else {str(v) for v in variables}
    )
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
        eff_var_source_grid = pre_source.get("source_grid", source_grid)
        out[name] = _horizontal_interpolate_data_array(
            data_array,
            resolved_target=resolved_target,
            method=method,
            source_grid=eff_var_source_grid,
            source_pl=source_pl,
            chunk_size=chunk_size,
            chunks=chunks,
            num_threads=num_threads,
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
                HealpixGrid,
                ProjectedGrid,
                UnstructuredGrid,
                CurvilinearGrid,
                CubedSphereGrid,
            ),
        )
        else parse_grid(target_grid)
    )
    if isinstance(
        grid, (HealpixGrid, UnstructuredGrid, CurvilinearGrid, CubedSphereGrid)
    ):
        lats = grid.lat_values()
        lons = grid.lon_values()
        return {
            "lats": lats,
            "lons": lons,
            "shape": lats.shape,
            "grid": grid,
            "rad_cache": {},
        }
    if isinstance(grid, ProjectedGrid):
        lats_2d, lons_2d, cos_a, sin_a, _ = grid.latlon_and_rotation()
        disk_mask = None
        safe_lats = lats_2d
        safe_lons = lons_2d
        if grid.projection in {"space_view", "albers", "laea"}:
            valid = np.isfinite(lats_2d) & np.isfinite(lons_2d)
            if not bool(valid.all()):
                disk_mask = valid
                safe_lats = np.where(valid, lats_2d, 0.0)
                safe_lons = np.where(valid, lons_2d, 0.0)
        return {
            "lats": safe_lats,
            "lons": safe_lons,
            "raw_lats": lats_2d,
            "raw_lons": lons_2d,
            "rot_cos": cos_a,
            "rot_sin": sin_a,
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
        raise ValueError(
            f"unsupported target grid for regular horizontal interpolation: {grid!r}"
        )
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
        "nn": "nearest",
        "avg": "average",
        "fpavg": "average",
        "masked_average": "average",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in {
        "nearest",
        "bilinear",
        "quadratic12",
        "cubic_qm",
        "weno",
        "average",
    }:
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
        raise ValueError(
            "average_radius must be positive for nearest/average interpolation"
        )
    return {"kslwide": radius}


def _regular_kwargs(
    method: str, shape_preserving: bool, polar_mode: str = "legacy"
) -> dict:
    normalized = _normalize_method(method)
    if normalized in {"nearest", "average"}:
        return {}
    kwargs: dict = {"polar_mode": polar_mode}
    if normalized == "quadratic12":
        kwargs["monotonic"] = bool(
            shape_preserving or _method_implies_shape_preserving(method)
        )
    return kwargs


def _prepare_source_mask(
    source_mask,
    *,
    values_shape: tuple[int, ...],
    source_shape: tuple[int, ...],
    axis,
    flat_count: int,
) -> np.ndarray | None:
    if source_mask is None:
        return None
    mask = coerce_bool_mask(source_mask, name="source_mask")
    if mask.shape == source_shape:
        return mask.reshape((int(np.prod(source_shape)),))
    if mask.shape == values_shape:
        moved, _, _ = _move_source_to_end(mask, source_shape, axis)
        return moved.reshape((flat_count, int(np.prod(source_shape))))
    raise ValueError(
        "source_mask must have the horizontal source shape or the same shape as values"
    )


def _prepare_da_source_mask(
    source_mask,
    transposed: xr.DataArray,
    source: dict,
    leading_dims: list[str],
    orig_obj: xr.DataArray | None = None,
):
    if source_mask is None:
        return None
    source_shape = tuple(transposed.sizes[dim] for dim in source["dims"])
    leading_shape = tuple(transposed.sizes[dim] for dim in leading_dims)
    full_shape = leading_shape + source_shape
    if is_dataarray(source_mask):
        allowed_dims = tuple(leading_dims) + tuple(source["dims"])
        hdims = tuple(str(d) for d in source["dims"])
        if set(source_mask.dims).issubset(set(allowed_dims)):
            aligned_raw, _ = _align_labeled_mask(
                source_mask,
                expected_shape=source_shape,
                leading_shape=leading_shape,
                hdims=hdims,
                leading_dims=leading_dims,
                grid=source.get("source_grid"),
                keep_lazy=False,
            )
            return coerce_bool_mask(aligned_raw, name="source_mask")
        n_src_pts = int(np.prod(source_shape))
        if (
            leading_dims
            and source_mask.ndim >= 2
            and int(source_mask.shape[-1]) == n_src_pts
            and set(str(d) for d in source_mask.dims[:-1]).issubset(set(leading_dims))
        ):
            # ``(leading..., "values")`` mask: flat horizontal axis is the last dim.
            lead_sub = tuple(str(d) for d in source_mask.dims[:-1])
            eff_lead = tuple(d for d in leading_dims if d in lead_sub)
            flat_dim = source_mask.dims[-1]
            m_flat = coerce_bool_mask(
                source_mask.transpose(*eff_lead, flat_dim).values, name="source_mask"
            )
            idx = tuple(slice(None) if d in lead_sub else None for d in leading_dims)
            full = np.broadcast_to(
                m_flat[idx + (slice(None),)], leading_shape + (n_src_pts,)
            )
            return np.ascontiguousarray(full.reshape(full_shape))
        aligned_raw, has_lead = _align_labeled_mask(
            source_mask,
            expected_shape=source_shape,
            leading_shape=leading_shape,
            hdims=None,
            leading_dims=leading_dims if leading_dims else None,
            grid=source.get("source_grid"),
            keep_lazy=False,
        )
        arr_aligned = coerce_bool_mask(aligned_raw, name="source_mask")
        valid_shapes = {source_shape, (int(np.prod(source_shape)),)}
        if leading_shape:
            valid_shapes.add(full_shape)
        if arr_aligned.shape in valid_shapes and (not has_lead or bool(leading_shape)):
            return arr_aligned
        extra = set(source_mask.dims) - set(allowed_dims)
        raise ValueError(
            f"source_mask contains unsupported dimensions: {sorted(str(d) for d in extra)}"
        )
    mask = coerce_bool_mask(source_mask, name="source_mask")
    if mask.shape in {source_shape, (int(np.prod(source_shape)),)}:
        return mask
    if (
        orig_obj is not None
        and leading_dims
        and orig_obj.dims != transposed.dims
        and mask.shape == orig_obj.shape
    ):
        perm = tuple(orig_obj.get_axis_num(d) for d in transposed.dims)
        mask = np.transpose(mask, perm)
    if mask.shape != full_shape:
        raise ValueError(
            "source_mask must have horizontal source dimensions or the same shape as values"
        )
    return mask


def _mask_for_labeled_block_native(
    prepared_mask,
    leading_slice: tuple[slice, ...],
    flat_shape: tuple[int, ...],
) -> np.ndarray | None:
    """Return a zero-broadcast boolean mask matching either shared horizontal shape
    or per-field batch shape ``flat_shape`` without unnecessary tiling."""
    if prepared_mask is None:
        return None
    horiz_shape = flat_shape[1:]
    n_src_pts = int(np.prod(horiz_shape))
    if is_dataarray(prepared_mask):
        if prepared_mask.ndim == len(leading_slice) + len(horiz_shape):
            mask = prepared_mask.values[
                leading_slice + tuple(slice(None) for _ in horiz_shape)
            ]
            return coerce_bool_mask(mask, name="source_mask").reshape(flat_shape)
        if (
            prepared_mask.ndim == len(leading_slice) + 1
            and prepared_mask.shape[-1] == n_src_pts
        ):
            mask = prepared_mask.values[leading_slice + (slice(None),)]
            return coerce_bool_mask(mask, name="source_mask").reshape(flat_shape)
        return coerce_bool_mask(prepared_mask.values, name="source_mask").reshape(
            horiz_shape
        )
    mask_arr = coerce_bool_mask(prepared_mask, name="source_mask")
    if mask_arr.shape == horiz_shape:
        return mask_arr
    if mask_arr.shape == (n_src_pts,):
        return mask_arr.reshape(horiz_shape)
    if mask_arr.ndim == len(leading_slice) + 1 and mask_arr.shape[-1] == n_src_pts:
        return mask_arr[leading_slice + (slice(None),)].reshape(flat_shape)
    if mask_arr.ndim == len(leading_slice) + len(horiz_shape):
        sliced = mask_arr[leading_slice + tuple(slice(None) for _ in horiz_shape)]
        return sliced.reshape(flat_shape)
    if mask_arr.size == int(np.prod(flat_shape)):
        return mask_arr.reshape(flat_shape)
    raise ValueError(
        "source_mask shape is not compatible with the current xarray chunk"
    )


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
    resolved_shape_preserving = bool(
        shape_preserving or _method_implies_shape_preserving(method)
    )
    if resolved_shape_preserving and norm_method not in {
        "quadratic12",
        "cubic_qm",
        "weno",
    }:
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
        raise ValueError(
            f"polar_mode must be 'legacy' or 'slextpol', got {polar_mode!r}"
        )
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
        raise TypeError(
            "chunks is only supported for xarray inputs with named dimensions"
        )
    resolved_pl = _resolve_source_pl(
        source_pl=source_pl, source_grid=source_grid, attrs=None
    )
    if is_dask_array(values):
        arr_ndim = values.ndim
        arr_shape = tuple(int(d) for d in values.shape)
    else:
        arr = np.asarray(values)
        arr_ndim = arr.ndim
        arr_shape = tuple(int(d) for d in arr.shape)
    if resolved_pl is not None:
        axes = _normalize_axis(axis, arr_ndim, 1)
        if tuple(arr_shape[a] for a in axes) != (int(resolved_pl.sum()),):
            raise ValueError(
                f"packed horizontal shape must be {(int(resolved_pl.sum()),)}, "
                f"got {tuple(arr_shape[a] for a in axes)}"
            )
        return None
    if source_grid is not None:
        parsed = (
            source_grid
            if isinstance(source_grid, (GaussianGrid, RegularLatLonGrid))
            else parse_grid(source_grid)
        )
        if not isinstance(parsed, (GaussianGrid, RegularLatLonGrid)):
            raise ValueError(
                f"unsupported source grid for NumPy regular horizontal interpolation: {parsed!r}"
            )
        expected = (parsed.nlat, parsed.work_nlon)
        axes = _normalize_axis(axis, arr_ndim, 2)
        if tuple(arr_shape[a] for a in axes) != expected:
            raise ValueError(
                f"regular horizontal shape must be {expected}, "
                f"got {tuple(arr_shape[a] for a in axes)}"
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
    source = _resolve_labeled_source(obj, source_grid=source_grid, source_pl=source_pl)
    _resolve_named_chunks(
        obj, [str(dim) for dim in obj.dims if dim not in source["dims"]], chunks
    )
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
    ds_source_grid = (
        _infer_dataset_source_grid_fallback(obj)
        if (source_grid is None and source_pl is None)
        else None
    )
    resolved: dict[str, dict | None] = {}
    for name in selected:
        name_key = str(name)
        data_array = obj[name_key]
        eff_src = (
            _effective_dataset_var_source_grid(data_array, source_grid, ds_source_grid)
            if source_pl is None
            else source_grid
        )
        try:
            source = _resolve_labeled_source(
                data_array, source_grid=eff_src, source_pl=source_pl
            )
        except ValueError as exc:
            if (
                variables is None
                and skip_non_horizontal
                and not _is_invalid_grid_metadata(data_array)
            ):
                resolved[name_key] = None
                continue
            raise ValueError(
                f"variable {name!r} does not have supported horizontal dimensions"
            ) from exc
        _resolve_named_chunks(
            data_array,
            [str(dim) for dim in data_array.dims if dim not in source["dims"]],
            chunks,
        )
        if eff_src is not None:
            source["source_grid"] = eff_src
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
        raise ValueError(
            f"chunks contains dimensions not present in object: {sorted(unknown)}"
        )
    resolved = []
    for dim in leading_dims:
        size = int(chunks.get(dim, obj.sizes[dim]))
        if size <= 0:
            raise ValueError("chunk sizes must be positive")
        resolved.append(size)
    return tuple(resolved)


def _target_dims_and_coords(
    obj: xr.DataArray,
    leading_dims: list[str],
    resolved_target: dict,
    target_grid: GridLike | None,
) -> tuple[tuple[str, ...], dict]:
    coords = _leading_coords(obj, leading_dims)
    if target_grid is not None:
        if not isinstance(
            target_grid,
            (
                HealpixGrid,
                UnstructuredGrid,
                CurvilinearGrid,
                ProjectedGrid,
                CubedSphereGrid,
                RegularLatLonGrid,
                GaussianGrid,
            ),
        ):
            raise ValueError(
                f"unsupported target grid for horizontal interpolation: {target_grid!r}"
            )
        hdims, hcoords = _target_horiz_coords(target_grid)
        coords.update(hcoords)
        return tuple(leading_dims) + hdims, coords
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


def _resolve_source_geometry(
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
            raise ValueError(
                f"unsupported source grid for NumPy regular horizontal interpolation: {parsed!r}"
            )
        return (
            (parsed.nlat, parsed.work_nlon),
            grid_latitudes(parsed),
            grid_longitudes(parsed),
        )
    raise ValueError(
        "NumPy inputs require source_pl or explicit source_grid; "
        f"got regular array shape {values.shape}"
    )


def _resolve_labeled_source(
    obj: xr.DataArray,
    *,
    source_grid: GridLike | None,
    source_pl,
) -> dict:
    pl = _resolve_source_pl(
        source_pl=source_pl, source_grid=source_grid, attrs=obj.attrs
    )
    dims, lat_coord, lon_coord = _find_labeled_source_dims_and_coords(
        obj, source_grid=source_grid, source_pl=source_pl, resolved_pl=pl
    )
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
    lat_dim, lon_dim = dims
    if lat_coord is not None:
        lats = lat_coord.values
    elif lat_dim in obj.coords:
        lats = obj[lat_dim].values
    elif "latitude" in obj.coords:
        lats = obj["latitude"].values
    elif isinstance(parsed_grid, RegularLatLonGrid):
        lats = _regular_latlon_axes_ro(parsed_grid)[0]
    elif isinstance(parsed_grid, GaussianGrid):
        lats = _gaussian_latitudes_ecmwf_ro(parsed_grid.nlat)
    elif parsed_grid is not None:
        lats = grid_latitudes(parsed_grid)
    else:
        lats = obj[lat_dim].values

    if lon_coord is not None:
        lons = lon_coord.values
    elif lon_dim in obj.coords:
        lons = obj[lon_dim].values
    elif "longitude" in obj.coords:
        lons = obj["longitude"].values
    elif isinstance(parsed_grid, RegularLatLonGrid):
        lons = _regular_latlon_axes_ro(parsed_grid)[1]
    elif isinstance(parsed_grid, GaussianGrid):
        lons = _regular_longitudes_ro(parsed_grid.work_nlon)
    elif parsed_grid is not None:
        lons = grid_longitudes(parsed_grid)
    else:
        lons = obj[lon_dim].values
    return {
        "dims": dims,
        "pl": None,
        "lats": lats,
        "lons": lons,
    }


def _find_labeled_source_dims_and_coords(
    obj: xr.DataArray,
    *,
    source_grid: GridLike | None,
    source_pl,
    resolved_pl: np.ndarray | None = None,
) -> tuple[tuple[str, ...], Any, Any]:
    pl = (
        resolved_pl
        if resolved_pl is not None
        else _resolve_source_pl(
            source_pl=source_pl, source_grid=source_grid, attrs=obj.attrs
        )
    )
    if pl is not None:
        packed_size = int(pl.sum())
        if "values" in obj.dims and obj.sizes["values"] == packed_size:
            return ("values",), None, None
        matches = [str(dim) for dim in obj.dims if obj.sizes[dim] == packed_size]
        if len(matches) == 1:
            return (matches[0],), None, None
        raise ValueError(
            "xarray packed reduced interpolation requires one dimension "
            f"with size {packed_size}"
        )

    from ..metadata import _locate_horiz_coords

    try:
        pair = _locate_horiz_coords(obj)
    except ValueError:
        pair = None
    if pair is not None:
        lat_c, lon_c = pair
        if getattr(lat_c, "ndim", 0) == 1 and getattr(lon_c, "ndim", 0) == 1:
            lat_d = str(getattr(lat_c, "dims", ("",))[0])
            lon_d = str(getattr(lon_c, "dims", ("",))[0])
            if lat_d != lon_d and lat_d in obj.dims and lon_d in obj.dims:
                return (lat_d, lon_d), lat_c, lon_c

    if "latitude" in obj.dims and "longitude" in obj.dims:
        return ("latitude", "longitude"), None, None
    if "lat" in obj.dims and "lon" in obj.dims:
        return ("lat", "lon"), None, None
    raise ValueError(
        "xarray horizontal interpolation requires latitude/longitude or packed values"
    )


def _find_labeled_source_dims(
    obj: xr.DataArray,
    *,
    source_grid: GridLike | None,
    source_pl,
    resolved_pl: np.ndarray | None = None,
) -> tuple[str, ...]:
    dims, _, _ = _find_labeled_source_dims_and_coords(
        obj, source_grid=source_grid, source_pl=source_pl, resolved_pl=resolved_pl
    )
    return dims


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


def _native_source_field(
    values: np.ndarray, source_pl: np.ndarray | None
) -> np.ndarray:
    arr = np.asarray(values)
    if source_pl is None:
        return arr
    return arr.reshape(int(source_pl.sum()))


def _align_rotation_factor(factor: Any, ref_da: Any | None) -> tuple[Any, bool]:
    """Align a rotation factor ``cos_alpha``/``sin_alpha`` to ``ref_da.dims`` lazily.

    Returns ``(factor_obj, needs_broadcast)`` without materializing Dask arrays.
    When ``factor`` is a DataArray whose dims form a trailing suffix of
    ``ref_da.dims``, returns the transposed underlying array (NumPy or Dask) with
    ``needs_broadcast=False`` so the native kernel uses its zero-copy
    trailing-suffix modulo path. When ``factor`` omits trailing or intermediate
    dims of ``ref_da.dims``, inserts singleton axes (keeping Dask arrays lazy)
    and sets ``needs_broadcast=True``.
    """
    if (
        ref_da is not None
        and is_dataarray(factor)
        and set(factor.dims).issubset(ref_da.dims)
    ):
        ref_dims = tuple(str(d) for d in ref_da.dims)
        f_dims = tuple(d for d in ref_dims if d in factor.dims)
        aligned = (
            factor
            if tuple(str(d) for d in factor.dims) == f_dims
            else factor.transpose(*f_dims)
        )
        raw = aligned.data
        arr_obj: Any = raw if is_dask_array(raw) else np.asarray(raw)
        if not f_dims or ref_dims[-len(f_dims) :] == f_dims:
            return arr_obj, False
        if is_dask_array(arr_obj):
            indexer = tuple(slice(None) if d in f_dims else None for d in ref_dims)
            return arr_obj[indexer], True
        expanded_shape = tuple(
            int(ref_da.sizes[d]) if d in f_dims else 1 for d in ref_dims
        )
        return arr_obj.reshape(expanded_shape), True
    raw = factor.data if is_dataarray(factor) else factor
    return (raw if is_dask_array(raw) else np.asarray(raw)), False


def _rotate_field_tuple(
    fields: tuple[Any, ...],
    cos_alpha: Any,
    sin_alpha: Any,
    *,
    kernel,
    inverse: bool = False,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
) -> tuple[Any, ...]:
    from .._resource_budget import scoped_threads
    from ..metadata import finalize_attrs
    from .conservative import _resolve_horiz_slab_size

    _validate_chunk_size_arg(chunk_size, 1)
    is_xr = all(is_dataarray(f) for f in fields)
    ref_da = next((f for f in fields if is_dataarray(f)), None)
    aligned_fields: tuple[Any, ...]
    if ref_da is not None:
        aligned_list: list[Any] = []
        for f in fields:
            if f is ref_da:
                aligned_list.append(ref_da)
            elif is_dataarray(f):
                if set(f.dims) != set(ref_da.dims):
                    raise ValueError(
                        f"all fields must have matching dimensions, got {ref_da.dims} and {f.dims}"
                    )
                f_aligned = f if f.dims == ref_da.dims else f.transpose(*ref_da.dims)
                if f_aligned.shape != ref_da.shape:
                    raise ValueError(
                        f"all fields must have matching shapes, got {ref_da.shape} and {f_aligned.shape}"
                    )
                aligned_list.append(f_aligned)
            else:
                if hasattr(f, "shape") and tuple(f.shape) != tuple(ref_da.shape):
                    raise ValueError(
                        f"all fields must have matching shapes, got {ref_da.shape} and {f.shape}"
                    )
                aligned_list.append(f)
        aligned_fields = tuple(aligned_list)
    else:
        aligned_fields = fields

    c_raw, c_needs_bcast = _align_rotation_factor(cos_alpha, ref_da)
    s_raw, s_needs_bcast = _align_rotation_factor(sin_alpha, ref_da)
    factors_need_bcast = c_needs_bcast or s_needs_bcast
    c_is_dask = is_dask_array(c_raw)
    s_is_dask = is_dask_array(s_raw)
    has_dask = (
        any(is_dask_xarray(f) or is_dask_array(f) for f in aligned_fields)
        or c_is_dask
        or s_is_dask
    )

    def _wrap_out(raw_outs: tuple[Any, ...]) -> tuple[Any, ...]:
        if not is_xr:
            return raw_outs
        xr = import_xarray()
        return tuple(
            xr.DataArray(
                r,
                dims=f.dims,
                coords=f.coords,
                name=f.name,
                attrs=finalize_attrs(f.attrs, keep_attrs=keep_attrs),
            )
            for r, f in zip(raw_outs, aligned_fields, strict=False)
        )

    if has_dask:
        import dask.array as da

        c_obj: Any = c_raw if c_is_dask else np.asarray(c_raw)
        s_obj: Any = s_raw if s_is_dask else np.asarray(s_raw)
        raws = [f.data if is_dataarray(f) else f for f in aligned_fields]
        if is_xr and chunks:
            first_da = aligned_fields[0]
            rechunk_named = {k: v for k, v in chunks.items() if k in first_da.dims}
            if rechunk_named:
                raws = [
                    aligned_fields[i].chunk(rechunk_named).data
                    if is_dataarray(aligned_fields[i])
                    else raws[i]
                    for i in range(len(aligned_fields))
                ]
        ref = next((r for r in raws if is_dask_array(r)), raws[0])
        if any(r.shape != ref.shape for r in raws):
            raise ValueError(
                f"all fields must have matching shapes, got {[r.shape for r in raws]}"
            )
        if is_dask_array(ref):
            dask_inputs = [
                r
                if is_dask_array(r)
                else da.from_array(np.asarray(r), chunks=ref.chunks)
                for r in raws
            ]
        else:
            cs_ref = c_obj if c_is_dask else s_obj
            base_chunks: Any = cs_ref.chunks if cs_ref.shape == ref.shape else "auto"
            dask_inputs = [
                da.from_array(np.asarray(r), chunks=base_chunks) for r in raws
            ]
        ref_chunks = dask_inputs[0].chunks
        dask_inputs = [
            inp if inp.chunks == ref_chunks else inp.rechunk(ref_chunks)
            for inp in dask_inputs
        ]
        out_dtype = (
            np.dtype(np.float32)
            if all(np.dtype(inp.dtype) == np.float32 for inp in dask_inputs)
            else np.dtype(np.float64)
        )
        dask_inputs = [
            inp if np.dtype(inp.dtype) == out_dtype else inp.astype(out_dtype)
            for inp in dask_inputs
        ]
        stacked = da.stack(dask_inputs, axis=0).rechunk({0: -1})

        def _prep_lazy_factor(f_obj: Any) -> tuple[Any, bool]:
            if f_obj.ndim == 0:
                return f_obj, is_dask_array(f_obj)
            is_bcastable = f_obj.ndim <= ref.ndim and all(
                f_obj.shape[-ax] in (1, ref.shape[-ax])
                for ax in range(1, f_obj.ndim + 1)
            )
            if not is_bcastable:
                flat_k = next(
                    (
                        k
                        for k in range(1, ref.ndim + 1)
                        if math.prod(ref.shape[-k:]) == f_obj.size
                    ),
                    None,
                )
                if flat_k is None:
                    raise ValueError(
                        f"rotation factor shape {f_obj.shape} is not broadcastable to field shape {ref.shape}"
                    )
                target_shape = ref.shape[-flat_k:]
                if is_dask_array(f_obj):
                    try:
                        f_obj = f_obj.reshape(target_shape)
                    except ValueError:
                        f_obj = f_obj.rechunk(-1).reshape(target_shape)
                else:
                    f_obj = f_obj.reshape(target_shape)
            offset = ref.ndim - f_obj.ndim
            native_chunks = tuple(
                (1,) if f_obj.shape[i] == 1 else ref_chunks[offset + i]
                for i in range(f_obj.ndim)
            )
            if is_dask_array(f_obj):
                f_d = (
                    f_obj
                    if f_obj.chunks == native_chunks
                    else f_obj.rechunk(native_chunks)
                )
            else:
                f_d = da.from_array(np.asarray(f_obj), chunks=native_chunks)
            if f_d.shape != ref.shape or f_d.chunks != ref_chunks:
                f_d = da.broadcast_to(f_d, ref.shape, chunks=ref_chunks)
            return f_d, True

        c_arg, c_is_block = _prep_lazy_factor(c_obj)
        s_arg, s_is_block = _prep_lazy_factor(s_obj)
        extra_args: list[Any] = []
        if c_is_block:
            extra_args.append(c_arg)
        if s_is_block:
            extra_args.append(s_arg)

        def _rot_block(blk: np.ndarray, *factor_blks: np.ndarray) -> np.ndarray:
            if blk.size == 0:
                return np.empty(blk.shape, dtype=out_dtype)
            f_idx = 0
            if c_is_block:
                c_blk = np.asarray(factor_blks[f_idx])
                f_idx += 1
            else:
                c_blk = c_arg
            if s_is_block:
                s_blk = np.asarray(factor_blks[f_idx])
            else:
                s_blk = s_arg
            if c_blk.shape != s_blk.shape:
                blk_shape = blk.shape[1:]
                c_blk = np.ascontiguousarray(np.broadcast_to(c_blk, blk_shape))
                s_blk = np.ascontiguousarray(np.broadcast_to(s_blk, blk_shape))
            with scoped_threads(num_threads):
                res = kernel(
                    *(blk[i] for i in range(len(aligned_fields))),
                    c_blk,
                    s_blk,
                    inverse=inverse,
                )
                return np.stack([np.asarray(x, dtype=out_dtype) for x in res], axis=0)

        mapped = map_blocks_with_context(
            _rot_block,
            stacked,
            *extra_args,
            context_num_threads=num_threads,
            dtype=out_dtype,
            chunks=stacked.chunks,
            meta=np.empty((), dtype=out_dtype),
        )
        return _wrap_out(tuple(mapped[i] for i in range(len(aligned_fields))))

    c_arr = np.asarray(c_raw)
    s_arr = np.asarray(s_raw)

    arrs = [np.asarray(f.data if is_dataarray(f) else f) for f in aligned_fields]
    ref_arr = arrs[0]
    work_dtype = (
        np.dtype(np.float32)
        if all(a.dtype == np.float32 for a in arrs)
        else np.dtype(np.float64)
    )
    arrs = [
        a if a.dtype == work_dtype else np.asarray(a, dtype=work_dtype) for a in arrs
    ]
    c_eval = np.broadcast_to(c_arr, ref_arr.shape) if factors_need_bcast else c_arr
    s_eval = np.broadcast_to(s_arr, ref_arr.shape) if factors_need_bcast else s_arr
    horiz_ndim = c_arr.ndim
    can_slab = (
        (ref_arr.ndim > horiz_ndim or factors_need_bcast)
        and ref_arr.ndim > 1
        and ref_arr.shape[0] > 1
    )
    if can_slab:
        n_outer = int(ref_arr.shape[0])
        tail_pts = max(1, int(np.prod(ref_arr.shape[1:])))
        inputs_contig = all(
            a.flags.c_contiguous and a.dtype == work_dtype for a in arrs
        )
        eff_k = _resolve_horiz_slab_size(
            n_outer,
            n_src=tail_pts,
            n_tgt=tail_pts,
            itemsize=work_dtype.itemsize,
            chunk_size=chunk_size,
            operator_name="rotate_field",
            n_active_fields=len(arrs),
            fixed_table_bytes=0,
            inputs_contiguous=inputs_contig,
            rust_self_chunked=True,
        )
        if eff_k < n_outer:
            with scoped_threads(num_threads):
                outs: list[np.ndarray] | None = None
                for start in range(0, n_outer, eff_k):
                    stop = min(n_outer, start + eff_k)
                    c_slab = c_eval[start:stop] if factors_need_bcast else c_eval
                    s_slab = s_eval[start:stop] if factors_need_bcast else s_eval
                    res = kernel(
                        *(a[start:stop] for a in arrs), c_slab, s_slab, inverse=inverse
                    )
                    if outs is None:
                        outs = [
                            np.empty(ref_arr.shape, dtype=np.asarray(r).dtype)
                            for r in res
                        ]
                    for idx, r in enumerate(res):
                        outs[idx][start:stop] = r
                assert outs is not None
                return _wrap_out(tuple(outs))

    with scoped_threads(num_threads):
        return _wrap_out(tuple(kernel(*arrs, c_eval, s_eval, inverse=inverse)))


def rotate_vector_field(
    u,
    v,
    cos_alpha,
    sin_alpha,
    *,
    inverse: bool = False,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
):
    """Rotate horizontal vector components ``(u, v)`` via OpenIFS ``FPGEO``/``FPTENSOR``.

    Accepts NumPy arrays, Dask arrays, or xarray DataArrays (preserving dims/coords/attrs on xarray inputs).
    """
    return _rotate_field_tuple(
        (u, v),
        cos_alpha,
        sin_alpha,
        kernel=rotate_vector_field_kernel,
        inverse=inverse,
        chunk_size=chunk_size,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
    )


def rotate_tensor_field(
    t11,
    t12,
    t22,
    cos_alpha,
    sin_alpha,
    *,
    inverse: bool = False,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
):
    """Rotate symmetric 2nd-order horizontal tensor ``(t11, t12, t22)`` via OpenIFS ``FPTENSOR``.

    Accepts NumPy arrays, Dask arrays, or xarray DataArrays (preserving dims/coords/attrs on xarray inputs).
    """
    return _rotate_field_tuple(
        (t11, t12, t22),
        cos_alpha,
        sin_alpha,
        kernel=rotate_tensor_field_kernel,
        inverse=inverse,
        chunk_size=chunk_size,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
    )


def rotate_winds_to_grid(
    u,
    v,
    target_grid: ProjectedGrid,
    *,
    inverse: bool = False,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
):
    """Rotate geographic winds ``(u, v)`` into (or back from) a regional :class:`ProjectedGrid` basis."""
    if not is_projected_grid(target_grid):
        raise TypeError("target_grid must be a ProjectedGrid")
    cos_alpha, sin_alpha = target_grid.rotation_angles()
    return rotate_vector_field(
        u,
        v,
        cos_alpha,
        sin_alpha,
        inverse=inverse,
        chunk_size=chunk_size,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
    )
