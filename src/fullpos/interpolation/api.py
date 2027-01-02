from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, overload

import numpy as np

from .._dataset_dispatch import project_chunks_for_var, validate_dataset_chunks
from .._grid_utils import (
    _effective_dataset_var_source_grid,
    _grid_name,
    _infer_dataset_source_grid_fallback,
    _is_invalid_grid_metadata,
)
from .._option_coercion import get_opt_bool, get_opt_int
from .._resource_budget import _validate_chunk_size_arg, scoped_threads
from .._types import GridLike
from .._xarray_compat import import_xarray, is_dataarray, is_dataset, is_xarray
from ..errors import FullposNotImplementedError
from ..grids import (
    CubedSphereGrid,
    GaussianGrid,
    HealpixGrid,
    ProjectedGrid,
    RegularLatLonGrid,
    gaussian_latitudes,
    is_cubed_sphere_grid,
    is_curvilinear_grid,
    is_healpix_grid,
    is_irregular_latlon_grid,
    is_projected_grid,
    is_regular_latlon_grid,
    is_unstructured_grid,
    parse_grid,
    parse_regular_latlon_grid,
    regular_latlon_grid,
)
from ..metadata import (
    append_history,
    clear_grid_grib_attrs,
    format_regrid_history,
    infer_source_grid,
    resolve_source_grid,
    update_target_grid_attrs,
)
from ..surface import masked_regrid_values
from ._geom_cache import use_prepared_geom
from ._grid_utils import (
    _CF_LAT_ATTRS,
    _CF_LON_ATTRS,
    _copy_non_horiz_coords,
    _copy_skipped_non_horiz_vars,
)
from ._policy import resolve_optional_nonlinear_policy
from .conservative import ChunkSizeSpec, conservative_interpolate, healpix_interpolate
from .horizontal import (
    _apply_target_mask_to_output,
    _replace_missing_sentinel_with_nan,
    horizontal_interpolate,
)
from .regridder import (
    Regridder,
    _has_horizontal_dims_for_grid,
    _is_dask_array,
    _is_dask_xarray,
    _normalize_method,
)
from .unstructured import (
    dispatch_unstructured_method,
    knn_interpolate,
    resolve_unstructured_dispatch,
)

if TYPE_CHECKING:
    import xarray as xr


_HORIZONTAL_DIM_NAMES = {"values", "latitude", "longitude"}

_CONSERVATIVE_1ST_METHODS = frozenset(
    {"conservative", "gridbox", "area_weighted", "gridbox_statistics", "gridbox_stats"}
)
_CONSERVATIVE_2ND_METHODS = frozenset(
    {
        "conservative_2nd",
        "conservative2",
        "conservative2nd",
        "gridbox_2nd",
        "area_weighted_2nd",
    }
)


def _extract_horiz_pass_kwargs(normalized: str, method_kwargs: dict) -> dict:
    """Extract horizontal interpolation kwargs accepted by ``horizontal_interpolate``."""
    out: dict = {}
    if (
        normalized in {"average", "avg", "fpavg", "masked"}
        and "average_radius" in method_kwargs
    ):
        avg_r = method_kwargs.pop("average_radius")
        if avg_r is not None:
            out["average_radius"] = int(avg_r)
    if (
        normalized
        in {
            "quadratic12",
            "fpint12",
            "12",
            "quadratic",
            "fpint12_monotonic",
            "quadratic12_monotonic",
            "masked",
        }
        and "shape_preserving" in method_kwargs
    ):
        out["shape_preserving"] = bool(method_kwargs.pop("shape_preserving"))
    if (
        normalized
        in {
            "quadratic12",
            "fpint12",
            "12",
            "quadratic",
            "fpint12_monotonic",
            "quadratic12_monotonic",
            "masked",
        }
        and "monotonic" in method_kwargs
    ):
        out["shape_preserving"] = bool(method_kwargs.pop("monotonic"))
    if "fallback_radius" in method_kwargs:
        fb_r = method_kwargs.pop("fallback_radius")
        if fb_r is not None:
            out["fallback_radius"] = int(fb_r)
    if "source_mask" in method_kwargs:
        out["source_mask"] = method_kwargs.pop("source_mask")
    if "src_mask" in method_kwargs:
        sm = method_kwargs.pop("src_mask")
        if sm is not None:
            if out.get("source_mask") is not None:
                raise ValueError("pass either src_mask or source_mask, not both")
            out["source_mask"] = sm
    if "target_mask" in method_kwargs:
        out["target_mask"] = method_kwargs.pop("target_mask")
    return out


def _extract_conservative_kwargs(
    normalized: str,
    method: str,
    method_kwargs: dict,
    *,
    caller: str,
) -> dict[str, Any]:
    order = method_kwargs.pop("order", None)
    limiter = method_kwargs.pop("limiter", "barth_jespersen")
    property_preservation = method_kwargs.pop("property_preservation", None)
    bounds = method_kwargs.pop("bounds", "local")
    min_val = method_kwargs.pop("min_val", None)
    max_val = method_kwargs.pop("max_val", None)
    src_mask = method_kwargs.pop("src_mask", None)
    source_mask = method_kwargs.pop("source_mask", None)
    target_mask = method_kwargs.pop("target_mask", None)
    stat = method_kwargs.pop("stat", None)
    quantile = method_kwargs.pop("quantile", None)
    weighted_quantile = bool(method_kwargs.pop("weighted_quantile", False))
    disambiguate_max = bool(method_kwargs.pop("disambiguate_max", True))
    if method_kwargs:
        bad = ", ".join(sorted(method_kwargs))
        raise TypeError(
            f"{caller}() got unexpected keyword argument(s) for method={method!r}: {bad}"
        )
    if normalized in _CONSERVATIVE_2ND_METHODS:
        if order is not None and int(order) != 2:
            raise ValueError(f"method={method!r} requires order=2, got order={order!r}")
        if stat is not None or quantile is not None:
            raise ValueError(
                f"method={method!r} (order=2) does not support stat/quantile; use method='conservative'"
            )
        resolved_order = 2
    else:
        resolved_order = 1 if order is None else int(order)
        if (
            normalized in {"gridbox_statistics", "gridbox_stats"}
            and stat is None
            and quantile is None
        ):
            stat = "mean"
    return {
        "order": resolved_order,
        "limiter": limiter,
        "property_preservation": property_preservation,
        "bounds": bounds,
        "min_val": min_val,
        "max_val": max_val,
        "src_mask": src_mask,
        "source_mask": source_mask,
        "target_mask": target_mask,
        "stat": stat,
        "quantile": quantile,
        "weighted_quantile": weighted_quantile,
        "disambiguate_max": disambiguate_max,
    }


@overload
def regrid(
    obj: xr.DataArray,
    *,
    source_grid: GridLike | None = None,
    target_grid: GridLike | None = None,
    method: str = "linear",
    polar_mode: str = "legacy",
    variables: Any = None,
    missing_value: Any = None,
    ntrunc: int | None = None,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    missing_policy: str = "error",
    nonlinear: str | None = None,
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
    num_threads: int | None = None,
    **method_kwargs: Any,
) -> xr.DataArray: ...


@overload
def regrid(
    obj: xr.Dataset,
    *,
    source_grid: GridLike | None = None,
    target_grid: GridLike | None = None,
    method: str = "linear",
    polar_mode: str = "legacy",
    variables: Any = None,
    missing_value: Any = None,
    ntrunc: int | None = None,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    missing_policy: str = "error",
    nonlinear: str | None = None,
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
    num_threads: int | None = None,
    **method_kwargs: Any,
) -> xr.Dataset: ...


@overload
def regrid(
    obj: np.ndarray,
    *,
    source_grid: GridLike | None = None,
    target_grid: GridLike | None = None,
    method: str = "linear",
    polar_mode: str = "legacy",
    variables: Any = None,
    missing_value: Any = None,
    ntrunc: int | None = None,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    missing_policy: str = "error",
    nonlinear: str | None = None,
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
    num_threads: int | None = None,
    **method_kwargs: Any,
) -> np.ndarray: ...


def regrid(
    obj: Any,
    *,
    source_grid: GridLike | None = None,
    target_grid: GridLike | None = None,
    method: str = "linear",
    polar_mode: str = "legacy",
    variables: Any = None,
    missing_value: Any = None,
    ntrunc: int | None = None,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    missing_policy: str = "error",
    nonlinear: str | None = None,
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
    num_threads: int | None = None,
    **method_kwargs: Any,
) -> Any:
    """Regrid xarray data between supported ECMWF Gaussian, regular lat/lon, regional projection, HEALPix, unstructured, and curvilinear grids.

    Parameters
    ----------
    obj:
        Input ``xarray.DataArray`` or ``xarray.Dataset``. Horizontal dimensions
        are inferred from GRIB metadata when possible, or from explicit
        ``source_grid``.
    source_grid, target_grid:
        Grid names such as ``"O320"``, ``"O480"``, ``"F320"``, ``"LL0.25"``,
        ``"H64"``, or parsed grid objects including regional
        :class:`~fullpos.grids.ProjectedGrid`, :class:`~fullpos.grids.UnstructuredGrid`,
        and :class:`~fullpos.grids.CurvilinearGrid` (e.g. ``ORCA``/NEMO ocean meshes).
    method:
        ``"linear"``/``"spectral"`` uses the native ECTRANS spectral path for Gaussian pairs.
        ``"masked"`` uses the NaN-aware surface helper for fields with bitmaps.
        Native horizontal methods ``"nearest"``, ``"bilinear"``, ``"quadratic12"``,
        ``"cubic_qm"``, ``"weno"``, ``"average"``, ``"conservative"``, ``"conservative_2nd"``,
        and MIR
        unstructured methods ``"knn"``, ``"nearest_lsm"``, ``"voronoi"``, ``"fe"`` /
        ``"finite_element"``, and ``"restructure"`` are supported directly.
    polar_mode:
        ``"legacy"`` (default) or ``"slextpol"`` for smooth across-pole virtual rows.
    variables:
        Optional dataset variable subset. Non-horizontal variables are skipped
        by default when ``variables`` is not explicit.
    ntrunc:
        Optional triangular truncation used by the spectral backend.
    chunk_size:
        Number of flattened leading fields transformed per native backend call.
    chunks:
        Optional named leading-dimension chunk sizes for native FULLPOS
        horizontal interpolation, for example ``{"time": 1, "hybrid": 10}``.

    Returns
    -------
    xarray.DataArray or xarray.Dataset
        Regridded object with updated grid metadata and appended ``history``.
    """
    if target_grid is None:
        raise ValueError("target_grid is required")
    _validate_chunk_size_arg(chunk_size, 1)
    with scoped_threads(num_threads):
        return _regrid_impl(
            obj,
            source_grid=source_grid,
            target_grid=target_grid,
            method=method,
            polar_mode=polar_mode,
            variables=variables,
            missing_value=missing_value,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            chunks=chunks,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            keep_attrs=keep_attrs,
            skip_non_horizontal=skip_non_horizontal,
            num_threads=num_threads,
            **method_kwargs,
        )


_UNSET = object()


def _try_dispatch_unstructured_or_conservative(
    obj_or_values: Any,
    *,
    source_grid: Any,
    target_grid: Any,
    method: str,
    missing_policy: str,
    nonlinear: str | None,
    caller: str,
    is_xarray_mode: bool,
    missing_value: Any = None,
    axis: Any = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
    method_kwargs: dict[str, Any],
    _prepared_geom: Any = None,
) -> Any:
    normalized = str(method).strip().lower().replace("-", "_")
    if (
        normalized in _CONSERVATIVE_1ST_METHODS
        or normalized in _CONSERVATIVE_2ND_METHODS
    ):
        cons_kw = _extract_conservative_kwargs(
            normalized, method, method_kwargs, caller=caller
        )
        tgt_mask = cons_kw.pop("target_mask", None)
        policy = resolve_optional_nonlinear_policy(
            nonlinear=nonlinear,
            missing_policy=missing_policy,
            allow_spectral_default=True,
        )
        eff_cons_input = _replace_missing_sentinel_with_nan(
            obj_or_values,
            missing_value,
            is_xarray_mode=is_xarray_mode,
            source_grid=source_grid,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
        )
        with use_prepared_geom(_prepared_geom):
            if is_xarray_mode:
                out = conservative_interpolate(
                    eff_cons_input,
                    source_grid=source_grid,
                    target_grid=target_grid,
                    missing_policy=policy,
                    chunk_size=chunk_size,
                    chunks=chunks,
                    keep_attrs=keep_attrs,
                    variables=variables,
                    skip_non_horizontal=skip_non_horizontal,
                    num_threads=num_threads,
                    **cons_kw,
                )
            else:
                out = conservative_interpolate(
                    eff_cons_input,
                    source_grid=source_grid,
                    target_grid=target_grid,
                    missing_policy=policy,
                    axis=axis,
                    chunk_size=chunk_size,
                    num_threads=num_threads,
                    **cons_kw,
                )
        if tgt_mask is not None:
            out = _apply_target_mask_to_output(
                out,
                target_mask=tgt_mask,
                target_grid=target_grid,
                input_obj=obj_or_values,
                source_grid=source_grid,
                axis=axis,
                is_xarray_mode=is_xarray_mode,
                variables=variables,
                skip_non_horizontal=skip_non_horizontal,
                keep_attrs=keep_attrs,
            )
        return out

    dispatched = resolve_unstructured_dispatch(source_grid, method, method_kwargs)
    if dispatched is None:
        return _UNSET
    eff_method, eff_kwargs = dispatched
    policy = resolve_optional_nonlinear_policy(
        nonlinear=nonlinear,
        missing_policy=missing_policy,
        allow_spectral_default=True,
    )
    if policy is not None:
        eff_kwargs["missing_policy"] = policy
    if is_xarray_mode:
        return dispatch_unstructured_method(
            obj_or_values,
            method=eff_method,
            source_grid=source_grid,
            target_grid=target_grid,
            chunk_size=chunk_size,
            chunks=chunks,
            keep_attrs=keep_attrs,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            num_threads=num_threads,
            _prepared_geom=_prepared_geom,
            **eff_kwargs,
        )
    return dispatch_unstructured_method(
        obj_or_values,
        method=eff_method,
        source_grid=source_grid,
        target_grid=target_grid,
        axis=axis,
        chunk_size=chunk_size,
        num_threads=num_threads,
        _prepared_geom=_prepared_geom,
        **eff_kwargs,
    )


def _regrid_dataset_with_cache(
    obj: xr.Dataset,
    *,
    source_grid: Any,
    target_grid: Any,
    ntrunc: int | None,
    chunk_size: ChunkSizeSpec,
    chunks: dict[str, int] | None = None,
    missing_policy: str,
    nonlinear: str | None,
    method: str,
    polar_mode: str | None = None,
    missing_value: Any = None,
    variables: Any = None,
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
    num_threads: int | None = None,
    **method_kwargs: Any,
) -> xr.Dataset:
    xr = import_xarray()
    selected = list(obj.data_vars) if variables is None else [str(v) for v in variables]
    missing = [name for name in selected if name not in obj.data_vars]
    if missing:
        raise KeyError(f"variables not found in dataset: {missing}")
    out = xr.Dataset(attrs=clear_grid_grib_attrs(obj.attrs) if keep_attrs else {})
    _copy_non_horiz_coords(
        obj, out, horiz_dims=_HORIZONTAL_DIM_NAMES, drop_grid_mapping=True
    )
    regridder_cache: dict[tuple[object, object], Regridder] = {}
    from ..metadata import resolve_target_grid

    def _hashable_key(g: Any) -> object:
        return (
            g
            if isinstance(
                g,
                (
                    GaussianGrid,
                    RegularLatLonGrid,
                    HealpixGrid,
                    ProjectedGrid,
                    CubedSphereGrid,
                    str,
                ),
            )
            else id(g)
        )

    resolved_tgt = resolve_target_grid(obj, target_grid)
    ds_source_grid = _infer_dataset_source_grid_fallback(obj, source_grid)
    for name in selected:
        da = obj[name]
        eff_src = _effective_dataset_var_source_grid(da, source_grid, ds_source_grid)
        try:
            resolved_src = resolve_source_grid(da, eff_src)
        except ValueError as exc:
            if (
                variables is None
                and skip_non_horizontal
                and not _is_invalid_grid_metadata(da)
            ):
                continue
            raise ValueError(f"cannot infer source grid for variable {name!r}") from exc

        if not _has_horizontal_dims_for_grid(da, resolved_src):
            if variables is None and skip_non_horizontal:
                continue
            raise ValueError(
                f"variable {name!r} does not have horizontal dimensions for "
                f"source grid {resolved_src!r}"
            )

        eff_da = da
        eff_src = resolved_src
        if isinstance(resolved_tgt, RegularLatLonGrid):
            eff_da, eff_src = _maybe_promote_regular_ll_source(
                da,
                source_grid=resolved_src,
                target_latitudes=resolved_tgt.lat_values(),
                method=method,
                polar_mode="legacy" if polar_mode is None else polar_mode,
                missing_value=missing_value,
                missing_policy=missing_policy,
                nonlinear=nonlinear,
                variables=None,
                ntrunc=ntrunc,
                chunk_size=chunk_size,
                keep_attrs=keep_attrs,
                skip_non_horizontal=skip_non_horizontal,
                num_threads=num_threads,
                method_kwargs=method_kwargs,
            )

        cache_key = (_hashable_key(eff_src), _hashable_key(resolved_tgt))
        cached_regridder = regridder_cache.get(cache_key)
        if cached_regridder is None:
            regridder = Regridder(
                eff_src,
                resolved_tgt,
                ntrunc=ntrunc,
                chunk_size=chunk_size,
                missing_policy=missing_policy,
                nonlinear=nonlinear,
                method=method,
                **(
                    {"polar_mode": polar_mode, **method_kwargs}
                    if polar_mode is not None
                    else method_kwargs
                ),
                missing_value=missing_value,
            )
            regridder_cache[cache_key] = regridder
        else:
            regridder = cached_regridder

        variable_source_grid = regridder.source_grid
        try:
            if chunks is not None:
                out[name] = regridder.apply_chunked(
                    eff_da,
                    chunks=project_chunks_for_var(eff_da, chunks),
                    keep_attrs=keep_attrs,
                    chunk_size=chunk_size,
                    num_threads=num_threads,
                )
            else:
                out[name] = regridder.regrid_data_array(
                    eff_da, keep_attrs=keep_attrs, num_threads=num_threads
                )
        except Exception as exc:
            raise type(exc)(
                f"failed to regrid variable {name!r} "
                f"from {variable_source_grid!r} to {target_grid!r}: {exc}"
            ) from exc

    if variables is None and skip_non_horizontal:
        _copy_skipped_non_horiz_vars(obj, out, keep_attrs=keep_attrs)
    if keep_attrs:
        out.attrs = update_target_grid_attrs(out.attrs, resolved_tgt)
        out.attrs = append_history(
            out.attrs,
            format_regrid_history(
                source_grid=source_grid or "inferred",
                target_grid=resolved_tgt,
                method=method,
                ntrunc=ntrunc,
                chunk_size=chunk_size,
                variables=selected,
            ),
        )
    return out


_HEALPIX_FAST_METHODS = frozenset(
    {
        "linear",
        "bilinear",
        "fpint4",
        "fpint4x",
        "4",
        "nearest",
        "nearest_neighbour",
        "nearest_neighbor",
        "fpnear",
        "nn",
    }
)


def _merge_fallback_output(
    primary: Any,
    fallback: Any,
    *,
    is_xarray_mode: bool,
    keep_attrs: bool,
) -> Any:
    if is_xarray_mode and is_dataarray(primary):
        saved_attrs = dict(primary.attrs) if keep_attrs else {}
        saved_name = primary.name
        merged = primary.where(primary.notnull(), fallback)
        merged.attrs = saved_attrs
        merged.name = saved_name
        return merged
    if is_xarray_mode and is_dataset(primary):
        for name in list(primary.data_vars):
            if name in fallback.data_vars:
                da = primary[name]
                fb_da = fallback[name]
                if da.dims == fb_da.dims and da.shape == fb_da.shape:
                    saved_var_attrs = dict(da.attrs) if keep_attrs else {}
                    merged_da = da.where(da.notnull(), fb_da)
                    merged_da.attrs = saved_var_attrs
                    primary[name] = merged_da
        return primary
    if _is_dask_array(primary):
        import dask.array as lazy_mod

        return lazy_mod.where(lazy_mod.isnan(primary), fallback, primary)
    return np.where(np.isnan(primary), fallback, primary)


def _dispatch_healpix_route(
    obj_or_values: Any,
    *,
    src_is_hp: bool,
    source_grid: Any,
    target_grid: Any,
    method: str,
    normalized: str,
    polar_mode: str,
    missing_value: Any,
    missing_policy: str,
    nonlinear: str | None,
    axis: Any = -1,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
    num_threads: int | None = None,
    is_xarray_mode: bool,
    horiz_pass_kwargs: dict[str, Any],
    _prepared_geom: Any = None,
) -> Any:
    policy = resolve_optional_nonlinear_policy(
        nonlinear=nonlinear,
        missing_policy=missing_policy,
        allow_spectral_default=True,
    )
    if normalized != "masked":
        hp_method = "bilinear" if normalized == "linear" else method
        has_masked_or_higher_order = (
            missing_value is not None
            or policy is not None
            or horiz_pass_kwargs.get("source_mask") is not None
            or horiz_pass_kwargs.get("target_mask") is not None
            or get_opt_int(horiz_pass_kwargs, "fallback_radius", 0) > 0
            or get_opt_bool(horiz_pass_kwargs, "shape_preserving", False)
            or get_opt_int(horiz_pass_kwargs, "average_radius", 1) != 1
            or normalized not in _HEALPIX_FAST_METHODS
        )
        clean_pass_kwargs = {
            k: v
            for k, v in horiz_pass_kwargs.items()
            if not (
                v is None
                and k in {"fallback_radius", "average_radius", "shape_preserving"}
            )
        }
        if not src_is_hp and has_masked_or_higher_order:
            if is_xarray_mode:
                return horizontal_interpolate(
                    obj_or_values,
                    source_grid=source_grid,
                    target_grid=target_grid,
                    method=hp_method,
                    polar_mode=polar_mode,
                    missing_value=missing_value,
                    missing_policy=policy,
                    variables=variables,
                    chunk_size=chunk_size,
                    chunks=chunks,
                    keep_attrs=keep_attrs,
                    skip_non_horizontal=skip_non_horizontal,
                    num_threads=num_threads,
                    _prepared_geom=_prepared_geom,
                    **clean_pass_kwargs,
                )
            return horizontal_interpolate(
                obj_or_values,
                source_grid=parse_grid(source_grid),
                target_grid=target_grid,
                method=hp_method,
                polar_mode=polar_mode,
                axis=axis,
                chunk_size=chunk_size,
                missing_value=missing_value,
                missing_policy=policy,
                num_threads=num_threads,
                _prepared_geom=_prepared_geom,
                **clean_pass_kwargs,
            )
        if src_is_hp and missing_value is not None:
            raise FullposNotImplementedError(
                "missing_value is not supported for HEALPix sources with "
                f"method={method!r}; use method='masked' instead"
            )
        with use_prepared_geom(_prepared_geom):
            if is_xarray_mode:
                return healpix_interpolate(
                    obj_or_values,
                    source_grid=source_grid,
                    target_grid=target_grid,
                    method=hp_method,
                    polar_mode=polar_mode,
                    missing_policy=policy,
                    chunk_size=chunk_size,
                    chunks=chunks,
                    keep_attrs=keep_attrs,
                    variables=variables,
                    skip_non_horizontal=skip_non_horizontal,
                    num_threads=num_threads,
                    **clean_pass_kwargs,
                )
            return healpix_interpolate(
                obj_or_values,
                source_grid=source_grid,
                target_grid=target_grid,
                method=hp_method,
                polar_mode=polar_mode,
                missing_policy=policy,
                axis=axis,
                chunk_size=chunk_size,
                num_threads=num_threads,
                **clean_pass_kwargs,
            )

    eff_mv = missing_value if missing_value is not None else float("nan")
    if not src_is_hp:
        if is_xarray_mode:
            out = horizontal_interpolate(
                obj_or_values,
                source_grid=source_grid,
                target_grid=target_grid,
                method="bilinear",
                polar_mode=polar_mode,
                missing_value=eff_mv,
                missing_policy=policy,
                variables=variables,
                chunk_size=chunk_size,
                chunks=chunks,
                keep_attrs=keep_attrs,
                skip_non_horizontal=skip_non_horizontal,
                num_threads=num_threads,
                _prepared_geom=_prepared_geom,
                **horiz_pass_kwargs,
            )
            if keep_attrs and is_xarray(out):
                out.attrs["fullpos_regrid_method"] = "masked"
            return out
        return horizontal_interpolate(
            obj_or_values,
            source_grid=parse_grid(source_grid),
            target_grid=target_grid,
            method="bilinear",
            polar_mode=polar_mode,
            axis=axis,
            chunk_size=chunk_size,
            missing_value=eff_mv,
            missing_policy=policy,
            num_threads=num_threads,
            _prepared_geom=_prepared_geom,
            **horiz_pass_kwargs,
        )

    kw = dict(horiz_pass_kwargs)
    fb_rad = int(kw.pop("fallback_radius", 0))
    if fb_rad < 0:
        raise ValueError(f"fallback_radius must be non-negative, got {fb_rad!r}")
    avg_rad = kw.pop("average_radius", None)
    shape_pres = kw.pop("shape_preserving", None)
    tgt_mask = kw.pop("target_mask", None)
    src_mask = kw.pop("source_mask", None)
    unsupported_hp_masked = [
        name
        for name, active in (
            ("average_radius", avg_rad is not None and int(avg_rad) != 1),
            ("shape_preserving", bool(shape_pres)),
        )
        if active
    ]
    unsupported_hp_masked.extend(sorted(kw))
    if unsupported_hp_masked:
        raise FullposNotImplementedError(
            f"HEALPix-source masked regridding does not support "
            f"{', '.join(unsupported_hp_masked)}"
        )

    src_npoints: int | None = None
    if source_grid is not None:
        src_npoints = int(parse_grid(source_grid).size)
    elif is_xarray_mode and is_xarray(obj_or_values):
        try:
            src_npoints = int(parse_grid(infer_source_grid(obj_or_values)).size)
        except ValueError:
            src_npoints = None

    eff_input = _replace_missing_sentinel_with_nan(
        obj_or_values,
        eff_mv,
        is_xarray_mode=is_xarray_mode,
        src_hp_npoints=src_npoints,
        source_grid=source_grid,
        variables=variables,
        skip_non_horizontal=skip_non_horizontal,
    )
    eff_policy = policy if policy is not None else "renormalize"
    knn_kw: dict[str, Any] = {
        "pick": "n_closest",
        "k": 4,
        "weighting": "inverse_distance",
    }

    out = knn_interpolate(
        eff_input,
        source_grid=source_grid,
        target_grid=target_grid,
        src_mask=src_mask,
        missing_policy=eff_policy,
        axis=axis,
        chunk_size=chunk_size,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        variables=variables,
        skip_non_horizontal=skip_non_horizontal,
        **knn_kw,
    )
    if fb_rad > 0 and eff_policy in {"renormalize", "missing_if_all_missing"}:
        fb_k = 4 * (fb_rad + 1) ** 2
        if src_npoints is not None:
            fb_k = min(src_npoints, fb_k)
        if fb_k > 4:
            fb_out = knn_interpolate(
                eff_input,
                source_grid=source_grid,
                target_grid=target_grid,
                src_mask=src_mask,
                missing_policy="renormalize",
                axis=axis,
                chunk_size=chunk_size,
                chunks=chunks,
                num_threads=num_threads,
                keep_attrs=keep_attrs,
                variables=variables,
                skip_non_horizontal=skip_non_horizontal,
                pick="n_closest",
                k=fb_k,
                weighting="inverse_distance",
            )
            out = _merge_fallback_output(
                out, fb_out, is_xarray_mode=is_xarray_mode, keep_attrs=keep_attrs
            )
    if tgt_mask is not None:
        out = _apply_target_mask_to_output(
            out,
            target_mask=tgt_mask,
            target_grid=target_grid,
            input_obj=eff_input,
            source_grid=source_grid,
            axis=axis,
            is_xarray_mode=is_xarray_mode,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            keep_attrs=keep_attrs,
        )
    if keep_attrs and is_xarray_mode and is_xarray(out):
        out.attrs["fullpos_regrid_method"] = "masked"
    return out


def _regrid_impl(
    obj: Any,
    *,
    source_grid: GridLike | None = None,
    target_grid: GridLike,
    method: str = "linear",
    polar_mode: str = "legacy",
    variables: Any = None,
    missing_value: Any = None,
    ntrunc: int | None = None,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    missing_policy: str = "error",
    nonlinear: str | None = None,
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
    num_threads: int | None = None,
    **method_kwargs: Any,
) -> Any:
    if is_xarray(target_grid):
        from ..metadata import resolve_target_grid

        target_grid = resolve_target_grid(obj, target_grid)
    if source_grid is not None and is_xarray(source_grid):
        source_grid = resolve_source_grid(obj, source_grid)
    if is_xarray(obj) and _is_dask_xarray(obj):
        return _regrid_chunked(
            obj,
            source_grid=source_grid,
            target_grid=target_grid,
            method=method,
            polar_mode=polar_mode,
            variables=variables,
            missing_value=missing_value,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            chunks=chunks,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            keep_attrs=keep_attrs,
            skip_non_horizontal=skip_non_horizontal,
            num_threads=num_threads,
            **method_kwargs,
        )
    early = _try_dispatch_unstructured_or_conservative(
        obj,
        source_grid=source_grid,
        target_grid=target_grid,
        method=method,
        missing_policy=missing_policy,
        nonlinear=nonlinear,
        caller="regrid",
        is_xarray_mode=True,
        missing_value=missing_value,
        chunk_size=chunk_size,
        chunks=chunks,
        num_threads=num_threads,
        keep_attrs=keep_attrs,
        variables=variables,
        skip_non_horizontal=skip_non_horizontal,
        method_kwargs=method_kwargs,
    )
    if early is not _UNSET:
        return early
    normalized_top = str(method).strip().lower().replace("-", "_")
    horiz_pass_kwargs = _extract_horiz_pass_kwargs(normalized_top, method_kwargs)
    if method_kwargs:
        bad = ", ".join(sorted(method_kwargs))
        raise TypeError(
            f"regrid() got unexpected keyword argument(s) for method={method!r}: {bad}"
        )
    src_is_hp = source_grid is not None and is_healpix_grid(source_grid)
    if not src_is_hp and source_grid is None and is_xarray(obj):
        try:
            src_is_hp = isinstance(infer_source_grid(obj), HealpixGrid)
        except ValueError:
            src_is_hp = False
    if src_is_hp or is_healpix_grid(target_grid):
        return _dispatch_healpix_route(
            obj,
            src_is_hp=src_is_hp,
            source_grid=source_grid,
            target_grid=target_grid,
            method=method,
            normalized=normalized_top,
            polar_mode=polar_mode,
            missing_value=missing_value,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            chunk_size=chunk_size,
            chunks=chunks,
            keep_attrs=keep_attrs,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            num_threads=num_threads,
            is_xarray_mode=True,
            horiz_pass_kwargs=horiz_pass_kwargs,
        )
    if (
        is_projected_grid(target_grid)
        or is_unstructured_grid(target_grid)
        or is_curvilinear_grid(target_grid)
        or is_cubed_sphere_grid(target_grid)
    ):
        normalized = str(method).lower().replace("-", "_")
        if normalized == "spectral":
            raise ValueError(
                "ProjectedGrid / UnstructuredGrid / CurvilinearGrid / CubedSphereGrid targets use native horizontal methods, not method='spectral'"
            )
        policy = resolve_optional_nonlinear_policy(
            nonlinear=nonlinear,
            missing_policy=missing_policy,
            allow_spectral_default=True,
        )
        horiz_method = "bilinear" if normalized in {"linear", "masked"} else method
        return horizontal_interpolate(
            obj,
            source_grid=source_grid,
            target_grid=target_grid,
            method=horiz_method,
            polar_mode=polar_mode,
            missing_value=missing_value
            if normalized != "masked"
            else (missing_value if missing_value is not None else float("nan")),
            missing_policy=policy,
            variables=variables,
            chunk_size=chunk_size,
            chunks=chunks,
            keep_attrs=keep_attrs,
            skip_non_horizontal=skip_non_horizontal,
            num_threads=num_threads,
            **horiz_pass_kwargs,
        )
    regular_ll = _parse_regular_latlon_target(target_grid)
    if regular_ll is not None:
        return _regrid_regular_latlon(
            obj,
            source_grid=source_grid,
            target=regular_ll,
            method=method,
            polar_mode=polar_mode,
            variables=variables,
            missing_value=missing_value,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            chunks=chunks,
            keep_attrs=keep_attrs,
            skip_non_horizontal=skip_non_horizontal,
            num_threads=num_threads,
            **horiz_pass_kwargs,
        )
    ll_source = _detect_regular_latlon_source(obj, source_grid)
    if ll_source is not None:
        policy = resolve_optional_nonlinear_policy(
            nonlinear=nonlinear,
            missing_policy=missing_policy,
            allow_spectral_default=True,
        )
        return _regrid_from_regular_latlon(
            obj,
            source_grid=ll_source,
            target_grid=target_grid,
            method=method,
            polar_mode=polar_mode,
            variables=variables,
            missing_value=missing_value,
            missing_policy=policy,
            chunk_size=chunk_size,
            chunks=chunks,
            keep_attrs=keep_attrs,
            skip_non_horizontal=skip_non_horizontal,
            num_threads=num_threads,
            **horiz_pass_kwargs,
        )
    if normalized_top in {
        "bilinear",
        "fpint4",
        "fpint4x",
        "4",
        "quadratic12",
        "fpint12",
        "12",
        "quadratic",
        "fpint12_monotonic",
        "quadratic12_monotonic",
        "average",
        "avg",
        "fpavg",
        "cubic_qm",
        "bicubic_qm",
        "laqmlimiter",
        "weno",
        "laitri_weno",
    } or (
        is_xarray(obj)
        and normalized_top
        in {"nearest", "nearest_neighbour", "nearest_neighbor", "fpnear", "nn"}
    ):
        policy = resolve_optional_nonlinear_policy(
            nonlinear=nonlinear,
            missing_policy=missing_policy,
            allow_spectral_default=True,
        )
        return horizontal_interpolate(
            obj,
            source_grid=source_grid,
            target_grid=target_grid,
            method=method,
            polar_mode=polar_mode,
            missing_value=missing_value,
            missing_policy=policy,
            variables=variables,
            chunk_size=chunk_size,
            chunks=chunks,
            keep_attrs=keep_attrs,
            skip_non_horizontal=skip_non_horizontal,
            num_threads=num_threads,
            **horiz_pass_kwargs,
        )
    if method not in {"linear", "spectral", "masked"}:
        raise ValueError(
            "method must be 'linear', 'spectral', 'masked', 'cubic_qm', or 'weno'"
        )

    if is_dataarray(obj):
        regridder = Regridder.from_dataarray(
            obj,
            target_grid=target_grid,
            source_grid=source_grid,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            method=method,
            polar_mode=polar_mode,
            missing_value=missing_value,
            **horiz_pass_kwargs,
        )
        if chunks is not None:
            return regridder.apply_chunked(
                obj,
                chunks=chunks,
                keep_attrs=keep_attrs,
                chunk_size=chunk_size,
                num_threads=num_threads,
            )
        return regridder.regrid_data_array(
            obj, keep_attrs=keep_attrs, num_threads=num_threads
        )

    if is_dataset(obj):
        return _regrid_dataset_with_cache(
            obj,
            source_grid=source_grid,
            target_grid=target_grid,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            chunks=chunks,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            method=method,
            polar_mode=polar_mode,
            missing_value=missing_value,
            variables=variables,
            keep_attrs=keep_attrs,
            skip_non_horizontal=skip_non_horizontal,
            num_threads=num_threads,
            **horiz_pass_kwargs,
        )

    raise TypeError("obj must be an xarray DataArray or Dataset")


def regrid_values(
    values,
    *,
    source_grid,
    target_grid,
    ntrunc=None,
    axis=-1,
    chunk_size: ChunkSizeSpec = "auto",
    missing_policy="error",
    nonlinear: str | None = None,
    method="linear",
    polar_mode="legacy",
    missing_value=None,
    num_threads: int | None = None,
    **method_kwargs,
):
    """Regrid NumPy-like values between supported ECMWF Gaussian, regular lat/lon, regional projection, HEALPix, unstructured, and curvilinear grids.

    ``axis`` identifies the horizontal dimension(s): a single packed reduced
    dimension for O/H/unstructured grids, or ``(lat_axis, lon_axis)`` for regular
    F/LL or curvilinear 2D grids. Leading dimensions are treated as independent
    fields and processed in chunks.
    """
    _validate_chunk_size_arg(chunk_size, 1)
    with scoped_threads(num_threads):
        return _regrid_values_impl(
            values,
            source_grid=source_grid,
            target_grid=target_grid,
            ntrunc=ntrunc,
            axis=axis,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            method=method,
            polar_mode=polar_mode,
            missing_value=missing_value,
            num_threads=num_threads,
            **method_kwargs,
        )


def _regrid_values_impl(
    values,
    *,
    source_grid,
    target_grid,
    ntrunc=None,
    axis=-1,
    chunk_size: ChunkSizeSpec = "auto",
    missing_policy="error",
    nonlinear: str | None = None,
    method="linear",
    polar_mode="legacy",
    missing_value=None,
    num_threads: int | None = None,
    _prepared_geom: Any = None,
    **method_kwargs,
):
    if _is_dask_array(values):
        regridder = Regridder(
            source_grid,
            target_grid,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            method=method,
            polar_mode=polar_mode,
            missing_value=missing_value,
            **method_kwargs,
        )
        return regridder.regrid_values(values, axis=axis, num_threads=num_threads)
    early = _try_dispatch_unstructured_or_conservative(
        values,
        source_grid=source_grid,
        target_grid=target_grid,
        method=method,
        missing_policy=missing_policy,
        nonlinear=nonlinear,
        caller="regrid_values",
        is_xarray_mode=False,
        missing_value=missing_value,
        axis=axis,
        chunk_size=chunk_size,
        num_threads=num_threads,
        method_kwargs=method_kwargs,
        _prepared_geom=_prepared_geom,
    )
    if early is not _UNSET:
        return early
    normalized = str(method).strip().lower().replace("-", "_")
    horiz_pass_kwargs = _extract_horiz_pass_kwargs(normalized, method_kwargs)

    if method_kwargs:
        bad = ", ".join(sorted(method_kwargs))
        raise TypeError(
            f"regrid_values() got unexpected keyword argument(s) for method={method!r}: {bad}"
        )
    if is_healpix_grid(source_grid) or is_healpix_grid(target_grid):
        return _dispatch_healpix_route(
            values,
            src_is_hp=is_healpix_grid(source_grid),
            source_grid=source_grid,
            target_grid=target_grid,
            method=method,
            normalized=normalized,
            polar_mode=polar_mode,
            missing_value=missing_value,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            axis=axis,
            chunk_size=chunk_size,
            num_threads=num_threads,
            is_xarray_mode=False,
            horiz_pass_kwargs=horiz_pass_kwargs,
            _prepared_geom=_prepared_geom,
        )
    if (
        is_projected_grid(target_grid)
        or is_unstructured_grid(target_grid)
        or is_curvilinear_grid(target_grid)
        or is_cubed_sphere_grid(target_grid)
    ):
        if normalized == "spectral":
            raise ValueError(
                "ProjectedGrid / UnstructuredGrid / CurvilinearGrid / CubedSphereGrid targets use native horizontal methods, not method='spectral'"
            )
        policy = resolve_optional_nonlinear_policy(
            nonlinear=nonlinear,
            missing_policy=missing_policy,
            allow_spectral_default=True,
        )
        horiz_method = "bilinear" if normalized in {"linear", "masked"} else method
        return horizontal_interpolate(
            values,
            source_grid=parse_grid(source_grid),
            target_grid=target_grid,
            method=horiz_method,
            polar_mode=polar_mode,
            axis=axis,
            chunk_size=chunk_size,
            missing_value=missing_value
            if normalized != "masked"
            else (missing_value if missing_value is not None else float("nan")),
            missing_policy=policy,
            num_threads=num_threads,
            _prepared_geom=_prepared_geom,
            **horiz_pass_kwargs,
        )
    if _is_latlon_grid_spec(source_grid) or _is_latlon_grid_spec(target_grid):
        if normalized == "spectral":
            raise ValueError(
                "regular latitude/longitude grids use native FULLPOS horizontal "
                "methods, not method='spectral'"
            )
        policy = resolve_optional_nonlinear_policy(
            nonlinear=nonlinear,
            missing_policy=missing_policy,
            allow_spectral_default=True,
        )
        src_parsed = parse_grid(source_grid)
        tgt_parsed = parse_grid(target_grid)
        if normalized == "masked":
            if not isinstance(
                src_parsed, (GaussianGrid, RegularLatLonGrid)
            ) or not isinstance(tgt_parsed, (GaussianGrid, RegularLatLonGrid)):
                raise ValueError(
                    "masked_regrid_values requires Gaussian or RegularLatLon grids"
                )
            with scoped_threads(num_threads):
                return masked_regrid_values(
                    values,
                    source_grid=src_parsed,
                    target_grid=tgt_parsed,
                    axis=axis,
                    chunk_size=chunk_size,
                    missing_value=missing_value,
                    missing_policy=policy,
                    **horiz_pass_kwargs,
                )
        horiz_method = "bilinear" if normalized == "linear" else method
        return horizontal_interpolate(
            values,
            source_grid=src_parsed,
            target_grid=tgt_parsed,
            method=horiz_method,
            polar_mode=polar_mode,
            axis=axis,
            chunk_size=chunk_size,
            missing_value=missing_value,
            missing_policy=policy,
            num_threads=num_threads,
            _prepared_geom=_prepared_geom,
            **horiz_pass_kwargs,
        )
    if normalized in {
        "nearest",
        "nearest_neighbour",
        "nearest_neighbor",
        "fpnear",
        "nn",
        "bilinear",
        "fpint4",
        "fpint4x",
        "4",
        "quadratic12",
        "fpint12",
        "12",
        "quadratic",
        "fpint12_monotonic",
        "quadratic12_monotonic",
        "average",
        "avg",
        "fpavg",
        "cubic_qm",
        "bicubic_qm",
        "laqmlimiter",
        "weno",
        "laitri_weno",
    }:
        policy = resolve_optional_nonlinear_policy(
            nonlinear=nonlinear,
            missing_policy=missing_policy,
            allow_spectral_default=True,
        )
        return horizontal_interpolate(
            values,
            source_grid=parse_grid(source_grid),
            target_grid=parse_grid(target_grid),
            method=method,
            polar_mode=polar_mode,
            axis=axis,
            chunk_size=chunk_size,
            missing_value=missing_value,
            missing_policy=policy,
            num_threads=num_threads,
            _prepared_geom=_prepared_geom,
            **horiz_pass_kwargs,
        )
    if method not in {"linear", "spectral", "masked"}:
        raise ValueError(
            "method must be 'linear', 'spectral', 'masked', 'cubic_qm', or 'weno'"
        )
    regridder = Regridder(
        source_grid,
        target_grid,
        ntrunc=ntrunc,
        chunk_size=chunk_size,
        missing_policy=missing_policy,
        nonlinear=nonlinear,
        method=method,
        polar_mode=polar_mode,
        missing_value=missing_value,
        **horiz_pass_kwargs,
    )
    return regridder.regrid_values(values, axis=axis, num_threads=num_threads)


def _is_non_gaussian_spectral_grid(source_grid, target_grid) -> bool:
    return bool(
        is_projected_grid(target_grid)
        or (source_grid is not None and is_projected_grid(source_grid))
        or is_unstructured_grid(target_grid)
        or (source_grid is not None and is_unstructured_grid(source_grid))
        or is_curvilinear_grid(target_grid)
        or (source_grid is not None and is_curvilinear_grid(source_grid))
        or is_cubed_sphere_grid(target_grid)
        or (source_grid is not None and is_cubed_sphere_grid(source_grid))
        or _parse_regular_latlon_target(target_grid) is not None
        or (source_grid is not None and is_regular_latlon_grid(source_grid))
    )


@overload
def spectral_regrid(
    obj: xr.DataArray,
    *,
    source_grid: GridLike | None = None,
    target_grid: GridLike | None = None,
    variables: Any = None,
    missing_value: Any = None,
    ntrunc: int | None = None,
    chunk_size: ChunkSizeSpec = "auto",
    missing_policy: str = "error",
    nonlinear: str | None = None,
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
    num_threads: int | None = None,
) -> xr.DataArray: ...


@overload
def spectral_regrid(
    obj: xr.Dataset,
    *,
    source_grid: GridLike | None = None,
    target_grid: GridLike | None = None,
    variables: Any = None,
    missing_value: Any = None,
    ntrunc: int | None = None,
    chunk_size: ChunkSizeSpec = "auto",
    missing_policy: str = "error",
    nonlinear: str | None = None,
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
    num_threads: int | None = None,
) -> xr.Dataset: ...


def spectral_regrid(
    obj: Any,
    *,
    source_grid: GridLike | None = None,
    target_grid: GridLike | None = None,
    variables: Any = None,
    missing_value: Any = None,
    ntrunc: int | None = None,
    chunk_size: ChunkSizeSpec = "auto",
    missing_policy: str = "error",
    nonlinear: str | None = None,
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
    num_threads: int | None = None,
) -> Any:
    """Regrid xarray data between Gaussian grids with native ECTRANS.

    This is the explicit spectral-regridding entry point for Gaussian
    ``O*``/``F*``/``N*`` grids. It is equivalent to ``regrid(...,
    method="spectral")`` for Gaussian targets, but rejects regular
    latitude/longitude, regional projection, unstructured, and curvilinear grids.
    """
    if target_grid is None:
        raise ValueError("target_grid is required")
    if _is_non_gaussian_spectral_grid(source_grid, target_grid):
        raise ValueError(
            "spectral_regrid only supports Gaussian O*/F*/N* grids; "
            "use regrid(...) or horizontal_interpolate(...) for LL, ProjectedGrid, UnstructuredGrid, CurvilinearGrid, or CubedSphereGrid"
        )
    return regrid(
        obj,
        source_grid=source_grid,
        target_grid=target_grid,
        method="spectral",
        variables=variables,
        missing_value=missing_value,
        ntrunc=ntrunc,
        chunk_size=chunk_size,
        missing_policy=missing_policy,
        nonlinear=nonlinear,
        keep_attrs=keep_attrs,
        skip_non_horizontal=skip_non_horizontal,
        num_threads=num_threads,
    )


def spectral_regrid_values(
    values,
    *,
    source_grid,
    target_grid,
    ntrunc=None,
    axis=-1,
    chunk_size: ChunkSizeSpec = "auto",
    missing_policy="error",
    missing_value=None,
    num_threads: int | None = None,
):
    """Regrid NumPy-like values between Gaussian grids with native ECTRANS."""
    if _is_non_gaussian_spectral_grid(source_grid, target_grid):
        raise ValueError("spectral_regrid_values only supports Gaussian O*/F*/N* grids")
    return regrid_values(
        values,
        source_grid=source_grid,
        target_grid=target_grid,
        ntrunc=ntrunc,
        axis=axis,
        chunk_size=chunk_size,
        missing_policy=missing_policy,
        method="spectral",
        missing_value=missing_value,
        num_threads=num_threads,
    )


def _detect_regular_latlon_source(obj, source_grid) -> RegularLatLonGrid | None:
    if source_grid is not None:
        if is_regular_latlon_grid(source_grid):
            return parse_regular_latlon_grid(source_grid)
        return None
    if is_dataarray(obj):
        try:
            inferred = infer_source_grid(obj)
        except ValueError:
            return None
        return inferred if isinstance(inferred, RegularLatLonGrid) else None
    if is_dataset(obj):
        for da in obj.data_vars.values():
            try:
                inferred = infer_source_grid(da)
            except ValueError:
                continue
            if isinstance(inferred, RegularLatLonGrid):
                return inferred
    return None


def _regrid_from_regular_latlon(
    obj,
    *,
    source_grid: RegularLatLonGrid,
    target_grid,
    method: str,
    polar_mode: str = "legacy",
    variables,
    missing_value,
    missing_policy: str | None = None,
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    skip_non_horizontal: bool,
    num_threads: int | None = None,
    **horiz_pass_kwargs: Any,
):
    normalized = str(method).lower().replace("-", "_")
    if normalized == "spectral":
        raise ValueError(
            "regular latitude/longitude sources use native FULLPOS horizontal "
            "methods, not method='spectral'"
        )
    if not is_xarray(obj):
        raise TypeError("obj must be an xarray DataArray or Dataset")
    resolved_target = (
        target_grid
        if isinstance(
            target_grid,
            (GaussianGrid, RegularLatLonGrid, ProjectedGrid, CubedSphereGrid),
        )
        else parse_grid(target_grid)
    )
    if normalized == "masked":
        out = horizontal_interpolate(
            obj,
            source_grid=source_grid,
            target_grid=resolved_target,
            method="bilinear",
            polar_mode=polar_mode,
            missing_value=missing_value,
            missing_policy=missing_policy,
            variables=variables,
            chunk_size=chunk_size,
            chunks=chunks,
            keep_attrs=keep_attrs,
            skip_non_horizontal=skip_non_horizontal,
            num_threads=num_threads,
            **horiz_pass_kwargs,
        )
        if keep_attrs:
            out.attrs["fullpos_regrid_method"] = "masked"
        return out
    horizontal_method = "bilinear" if normalized == "linear" else method
    return horizontal_interpolate(
        obj,
        source_grid=source_grid,
        target_grid=resolved_target,
        method=horizontal_method,
        polar_mode=polar_mode,
        missing_value=missing_value,
        missing_policy=missing_policy,
        variables=variables,
        chunk_size=chunk_size,
        chunks=chunks,
        keep_attrs=keep_attrs,
        skip_non_horizontal=skip_non_horizontal,
        num_threads=num_threads,
        **horiz_pass_kwargs,
    )


def _regrid_regular_latlon(
    obj,
    *,
    source_grid,
    target: dict,
    method: str,
    polar_mode: str = "legacy",
    variables,
    missing_value=None,
    ntrunc=None,
    chunk_size: ChunkSizeSpec = "auto",
    missing_policy: str = "error",
    nonlinear: str | None = None,
    chunks: dict[str, int] | None = None,
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
    num_threads: int | None = None,
    **horiz_pass_kwargs: Any,
):
    normalized = str(method).lower().replace("-", "_")
    if normalized == "spectral":
        raise ValueError(
            "regular latitude/longitude targets use native FULLPOS horizontal "
            "methods, not method='spectral'"
        )
    policy = resolve_optional_nonlinear_policy(
        nonlinear=nonlinear,
        missing_policy=missing_policy,
        allow_spectral_default=True,
    )
    if not is_xarray(obj):
        raise TypeError(
            "regular latitude/longitude regridding requires xarray DataArray "
            "or Dataset input"
        )

    latitudes = target["latitude"]
    longitudes = target["longitude"]
    target_lats, target_lons = np.meshgrid(latitudes, longitudes, indexing="ij")
    is_masked = normalized == "masked"
    horizontal_method = "bilinear" if normalized in {"linear", "masked"} else method
    resolved_source_grid = None
    if source_grid is None:
        try:
            inferred = infer_source_grid(obj)
        except ValueError:
            inferred = None
        resolved_source_grid = (
            inferred
            if isinstance(inferred, (GaussianGrid, RegularLatLonGrid))
            else (parse_grid(inferred) if inferred is not None else None)
        )
    else:
        if is_regular_latlon_grid(source_grid):
            resolved_source_grid = parse_regular_latlon_grid(source_grid)
        else:
            resolved_source_grid = resolve_source_grid(obj, source_grid)
            if not isinstance(resolved_source_grid, (GaussianGrid, RegularLatLonGrid)):
                resolved_source_grid = parse_grid(resolved_source_grid)

    obj, resolved_source_grid = _maybe_promote_regular_ll_source(
        obj,
        source_grid=resolved_source_grid,
        target_latitudes=latitudes,
        method=method,
        polar_mode=polar_mode,
        missing_value=missing_value,
        missing_policy=missing_policy,
        nonlinear=nonlinear,
        variables=variables,
        ntrunc=ntrunc,
        chunk_size=chunk_size,
        keep_attrs=keep_attrs,
        skip_non_horizontal=skip_non_horizontal,
        num_threads=num_threads,
        method_kwargs=horiz_pass_kwargs,
    )

    if horiz_pass_kwargs.get("target_mask") is not None:
        from .horizontal import _extract_target_mask_array

        horiz_pass_kwargs["target_mask"] = _extract_target_mask_array(
            horiz_pass_kwargs["target_mask"],
            (int(latitudes.size), int(longitudes.size)),
            target_dims=("latitude", "longitude"),
            target_grid=target.get("grid"),
        )

    out = horizontal_interpolate(
        obj,
        source_grid=resolved_source_grid,
        target_lats=target_lats,
        target_lons=target_lons,
        method=horizontal_method,
        polar_mode=polar_mode,
        missing_value=missing_value
        if not is_masked
        else (missing_value if missing_value is not None else float("nan")),
        missing_policy=policy,
        variables=variables,
        chunk_size=chunk_size,
        chunks=chunks,
        keep_attrs=keep_attrs,
        skip_non_horizontal=skip_non_horizontal,
        num_threads=num_threads,
        **horiz_pass_kwargs,
    )
    finalized = _finalize_regular_latlon_output(
        out,
        latitudes=latitudes,
        longitudes=longitudes,
        source_grid=resolved_source_grid or source_grid or "inferred",
        target_name=target["name"],
        method="masked" if is_masked else horizontal_method,
        keep_attrs=keep_attrs,
        grid=target.get("grid"),
    )
    if is_masked and keep_attrs:
        finalized.attrs["fullpos_regrid_method"] = "masked"
    return finalized


def _maybe_promote_regular_ll_source(
    obj,
    *,
    source_grid,
    target_latitudes: np.ndarray,
    method: str,
    polar_mode: str,
    missing_value: Any,
    missing_policy: str,
    nonlinear: str | None,
    variables,
    ntrunc,
    chunk_size,
    keep_attrs: bool,
    skip_non_horizontal: bool,
    num_threads: int | None = None,
    method_kwargs: dict[str, Any] | None = None,
):
    if source_grid is None or is_regular_latlon_grid(source_grid):
        return obj, source_grid
    kw = method_kwargs or {}
    raw_norm = str(method).strip().lower().replace("-", "_")
    canon_method, implied_mono = _normalize_method(method)
    is_shape_preserving = implied_mono or bool(
        kw.get("shape_preserving") or kw.get("monotonic")
    )
    policy = resolve_optional_nonlinear_policy(
        nonlinear=nonlinear,
        missing_policy=missing_policy,
        allow_spectral_default=True,
    )
    if (
        missing_value is not None
        or policy is not None
        or raw_norm == "spectral"
        or str(polar_mode).strip().lower().replace("-", "_") != "legacy"
        or canon_method not in {"linear", "bilinear", "quadratic12"}
        or is_shape_preserving
        or any(
            kw.get(k) is not None for k in ("source_mask", "src_mask", "target_mask")
        )
    ):
        return obj, source_grid
    target_abs_lat = float(np.max(np.abs(target_latitudes)))
    if not np.isfinite(target_abs_lat) or target_abs_lat >= 90.0:
        return obj, source_grid
    resolved = (
        source_grid
        if isinstance(source_grid, GaussianGrid)
        else parse_grid(source_grid)
    )
    if not isinstance(resolved, GaussianGrid):
        return obj, source_grid
    return _promote_source_if_regular_ll_needs_polar_coverage(
        obj,
        source_grid=resolved,
        target_latitudes=target_latitudes,
        variables=variables,
        ntrunc=ntrunc,
        chunk_size=chunk_size,
        missing_policy="ignore" if missing_policy == "ignore" else "error",
        keep_attrs=keep_attrs,
        skip_non_horizontal=skip_non_horizontal,
        num_threads=num_threads,
    )


def _promote_source_if_regular_ll_needs_polar_coverage(
    obj,
    *,
    source_grid,
    target_latitudes: np.ndarray,
    variables,
    ntrunc,
    chunk_size,
    missing_policy: str,
    keep_attrs: bool,
    skip_non_horizontal: bool,
    num_threads: int | None = None,
):
    if source_grid is None or is_regular_latlon_grid(source_grid):
        return obj, source_grid
    grid = (
        source_grid
        if isinstance(source_grid, GaussianGrid)
        else parse_grid(source_grid)
    )
    if not isinstance(grid, GaussianGrid):
        return obj, grid
    source_n = grid.n
    target_abs_lat = float(np.max(np.abs(target_latitudes)))
    if not np.isfinite(target_abs_lat) or target_abs_lat >= 90.0:
        return obj, grid
    source_abs_lat = _regular_kernel_safe_abs_lat(grid.n)
    if target_abs_lat <= source_abs_lat:
        return obj, grid
    promoted_n = source_n
    while target_abs_lat > _regular_kernel_safe_abs_lat(promoted_n):
        promoted_n *= 2
        if promoted_n > 4096:
            raise ValueError(
                "regular latitude/longitude target is too close to the poles "
                "for the available automatic Gaussian promotion limit"
            )
    promoted_grid = f"F{promoted_n}"
    promoted = regrid(
        obj,
        source_grid=grid,
        target_grid=promoted_grid,
        method="linear",
        variables=variables,
        ntrunc=ntrunc,
        chunk_size=chunk_size,
        missing_policy=missing_policy,
        keep_attrs=keep_attrs,
        skip_non_horizontal=skip_non_horizontal,
        num_threads=num_threads,
    )
    return promoted, parse_grid(promoted_grid)


def _regular_kernel_safe_abs_lat(n: int) -> float:
    """Maximum target latitude that keeps FULLPOS FPINT4/FPINT12 stencil valid."""
    lats = gaussian_latitudes(2 * int(n))
    return float(lats[2])


def _is_latlon_grid_spec(spec: Any) -> bool:
    if is_regular_latlon_grid(spec) or is_irregular_latlon_grid(spec):
        return True
    if isinstance(spec, Mapping) or (
        isinstance(spec, str) and spec.strip().startswith("{")
    ):
        try:
            return isinstance(parse_grid(spec), RegularLatLonGrid)
        except ValueError:
            return False
    return False


def _parse_regular_latlon_target(target_grid) -> dict | None:
    if isinstance(target_grid, RegularLatLonGrid):
        grid = target_grid
    elif is_regular_latlon_grid(target_grid):
        grid = parse_regular_latlon_grid(target_grid)
    elif is_irregular_latlon_grid(target_grid):
        parsed_ill = parse_grid(target_grid)
        if not isinstance(parsed_ill, RegularLatLonGrid):
            return None
        grid = parsed_ill
    elif isinstance(target_grid, Mapping) or (
        isinstance(target_grid, str) and target_grid.strip().startswith("{")
    ):
        try:
            parsed = parse_grid(target_grid)
        except ValueError:
            return None
        if not isinstance(parsed, RegularLatLonGrid):
            return None
        grid = parsed
    else:
        return None
    latitude = grid.lat_values()
    longitude = grid.lon_values()
    return {
        "grid": grid,
        "name": grid.name,
        "lat_step": grid.lat_step,
        "lon_step": grid.lon_step,
        "latitude": latitude,
        "longitude": longitude,
    }


def _finalize_regular_latlon_output(
    out,
    *,
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    source_grid,
    target_name: str,
    method: str,
    keep_attrs: bool,
    grid: RegularLatLonGrid | None = None,
):
    from .._grid_utils import _referenced_grid_mapping_names, _strip_grid_mapping_coords

    refs = _referenced_grid_mapping_names(out)
    out = _strip_grid_mapping_coords(out, referenced_names=refs)
    if is_dataset(out):
        out = _assign_regular_latlon_dims(
            out, latitudes=latitudes, longitudes=longitudes
        )
        if keep_attrs:
            ll_attrs = _regular_ll_attrs(
                latitudes=latitudes, longitudes=longitudes, grid=grid
            )
            attrs = clear_grid_grib_attrs(out.attrs)
            attrs.update(ll_attrs)
            attrs = append_history(
                attrs,
                _regular_ll_history(
                    source_grid=source_grid,
                    target_name=target_name,
                    method=method,
                ),
            )
            out.attrs = attrs
            for name in out.data_vars:
                if {"latitude", "longitude"}.issubset(out[name].dims):
                    var_attrs = clear_grid_grib_attrs(out[name].attrs)
                    var_attrs.update(ll_attrs)
                    out[name].attrs = var_attrs
        else:
            out.attrs = {}
            for name in out.data_vars:
                out[name].attrs = {}
        return out
    out = _assign_regular_latlon_dims(out, latitudes=latitudes, longitudes=longitudes)
    if keep_attrs:
        attrs = clear_grid_grib_attrs(out.attrs)
        attrs.update(
            _regular_ll_attrs(latitudes=latitudes, longitudes=longitudes, grid=grid)
        )
        attrs = append_history(
            attrs,
            _regular_ll_history(
                source_grid=source_grid, target_name=target_name, method=method
            ),
        )
        out.attrs = attrs
    else:
        out.attrs = {}
    return out


def _assign_regular_latlon_dims(out, *, latitudes: np.ndarray, longitudes: np.ndarray):
    rename = {}
    if "target_y" in out.dims:
        rename["target_y"] = "latitude"
    if "target_x" in out.dims:
        rename["target_x"] = "longitude"
    if rename:
        out = out.drop_vars(["latitude", "longitude"], errors="ignore").rename(rename)
    return out.assign_coords(
        latitude=("latitude", latitudes, dict(_CF_LAT_ATTRS)),
        longitude=("longitude", longitudes, dict(_CF_LON_ATTRS)),
    )


def _regular_ll_attrs(
    *,
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    grid: RegularLatLonGrid | None = None,
) -> dict:
    resolved = (
        grid
        if grid is not None
        else regular_latlon_grid(latitudes=latitudes, longitudes=longitudes)
    )
    return resolved.to_grib_attrs()


def _copy_safe_coords(source: xr.Dataset, target: xr.Dataset) -> None:
    _copy_non_horiz_coords(
        source, target, horiz_dims=_HORIZONTAL_DIM_NAMES, drop_grid_mapping=True
    )


def _regular_ll_history(*, source_grid, target_name: str, method: str) -> str:
    return (
        f"fullpos regrid source_grid={_grid_name(source_grid)} "
        f"target_grid={target_name} method={method}"
    )


def _regrid_chunked(
    obj,
    *,
    source_grid,
    target_grid,
    method: str,
    polar_mode: str,
    variables,
    missing_value,
    ntrunc,
    chunk_size,
    chunks: dict[str, int] | None,
    missing_policy: str,
    nonlinear: str | None,
    keep_attrs: bool,
    skip_non_horizontal: bool,
    num_threads: int | None = None,
    **method_kwargs,
):
    if chunks is not None:
        validate_dataset_chunks(obj, chunks)
        if chunks:
            obj = obj.chunk(chunks)

    if is_dataarray(obj):
        regular_ll = _parse_regular_latlon_target(target_grid)
        eff_obj = obj
        eff_source_grid = source_grid
        if regular_ll is not None:
            resolved_src = resolve_source_grid(obj, source_grid)
            if isinstance(resolved_src, str):
                resolved_src = parse_grid(resolved_src)
            eff_obj, eff_source_grid = _maybe_promote_regular_ll_source(
                obj,
                source_grid=resolved_src,
                target_latitudes=regular_ll["latitude"],
                method=method,
                polar_mode=polar_mode,
                missing_value=missing_value,
                missing_policy=missing_policy,
                nonlinear=nonlinear,
                variables=variables,
                ntrunc=ntrunc,
                chunk_size=chunk_size,
                keep_attrs=keep_attrs,
                skip_non_horizontal=skip_non_horizontal,
                num_threads=num_threads,
                method_kwargs=method_kwargs,
            )
        regridder = Regridder.from_dataarray(
            eff_obj,
            target_grid=target_grid,
            source_grid=eff_source_grid,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            method=method,
            polar_mode=polar_mode,
            missing_value=missing_value,
            **method_kwargs,
        )
        return regridder.apply_chunked(
            eff_obj,
            chunks=chunks,
            keep_attrs=keep_attrs,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )

    if is_dataset(obj):
        return _regrid_dataset_with_cache(
            obj,
            source_grid=source_grid,
            target_grid=target_grid,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            chunks=chunks,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            method=method,
            polar_mode=polar_mode,
            missing_value=missing_value,
            variables=variables,
            keep_attrs=keep_attrs,
            skip_non_horizontal=skip_non_horizontal,
            num_threads=num_threads,
            **method_kwargs,
        )
    raise TypeError("obj must be an xarray DataArray or Dataset")
