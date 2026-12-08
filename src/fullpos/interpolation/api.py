from __future__ import annotations

from typing import TYPE_CHECKING, Any, overload

import numpy as np

from .._grid_utils import (
    _grid_name,
    _referenced_grid_mapping_names,
    _strip_grid_mapping_coords,
    is_grid_mapping_coord,
)
from .._resource_budget import scoped_threads
from .._types import GridLike
from .._xarray_compat import import_xarray, is_dataarray, is_dataset, is_xarray
from ..grids import (
    CubedSphereGrid,
    GaussianGrid,
    HealpixGrid,
    ProjectedGrid,
    RegularLatLonGrid,
    UnstructuredGrid,
    gaussian_latitudes,
    is_cubed_sphere_grid,
    is_curvilinear_grid,
    is_healpix_grid,
    is_projected_grid,
    is_regular_latlon_grid,
    is_unstructured_grid,
    parse_grid,
    parse_regular_latlon_grid,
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
from ._policy import resolve_optional_nonlinear_policy
from .conservative import conservative_interpolate, healpix_interpolate
from .horizontal import horizontal_interpolate
from .regridder import (
    DEFAULT_CHUNK_SIZE,
    Regridder,
    _has_horizontal_dims_for_grid,
    _is_dask_array,
    _is_dask_xarray,
)
from .unstructured import dispatch_unstructured_method, is_unstructured_method


if TYPE_CHECKING:
    import xarray as xr


_HORIZONTAL_DIM_NAMES = {"values", "latitude", "longitude"}

_CONSERVATIVE_1ST_METHODS = frozenset(
    {"conservative", "gridbox", "area_weighted", "gridbox_statistics", "gridbox_stats"}
)
_CONSERVATIVE_2ND_METHODS = frozenset(
    {"conservative_2nd", "conservative2", "conservative2nd", "gridbox_2nd", "area_weighted_2nd"}
)


def _extract_horiz_pass_kwargs(normalized: str, method_kwargs: dict) -> dict:
    """Extract horizontal interpolation kwargs accepted by ``horizontal_interpolate``."""
    out: dict = {}
    if normalized in {"average", "avg", "fpavg", "masked"} and "average_radius" in method_kwargs:
        out["average_radius"] = int(method_kwargs.pop("average_radius"))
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
        out["fallback_radius"] = int(method_kwargs.pop("fallback_radius"))
    if "source_mask" in method_kwargs:
        out["source_mask"] = method_kwargs.pop("source_mask")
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
        if normalized in {"gridbox_statistics", "gridbox_stats"} and stat is None and quantile is None:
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
    chunk_size: int | None = DEFAULT_CHUNK_SIZE,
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
    chunk_size: int | None = DEFAULT_CHUNK_SIZE,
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
    chunk_size: int | None = DEFAULT_CHUNK_SIZE,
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
    chunk_size: int | None = DEFAULT_CHUNK_SIZE,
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
        and Phase 7 MIR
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
    chunk_size: int | None = DEFAULT_CHUNK_SIZE,
    chunks: dict[str, int] | None = None,
    missing_policy: str = "error",
    nonlinear: str | None = None,
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
    num_threads: int | None = None,
    **method_kwargs: Any,
) -> Any:
    if is_xarray(obj) and _is_dask_xarray(obj):
        return _regrid_dask_xarray(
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
    normalized_top = str(method).strip().lower().replace("-", "_")
    if is_unstructured_method(normalized_top):
        policy = resolve_optional_nonlinear_policy(
            nonlinear=nonlinear,
            missing_policy=missing_policy,
            allow_spectral_default=True,
        )
        if policy is not None:
            method_kwargs["missing_policy"] = policy
        return dispatch_unstructured_method(
            obj,
            method=method,
            source_grid=source_grid,
            target_grid=target_grid,
            keep_attrs=keep_attrs,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            **method_kwargs,
        )
    if (
        source_grid is not None
        and normalized_top not in _CONSERVATIVE_1ST_METHODS
        and normalized_top not in _CONSERVATIVE_2ND_METHODS
        and (
            is_unstructured_grid(source_grid)
            or is_curvilinear_grid(source_grid)
            or is_projected_grid(source_grid)
            or is_cubed_sphere_grid(source_grid)
        )
    ):
        policy = resolve_optional_nonlinear_policy(
            nonlinear=nonlinear,
            missing_policy=missing_policy,
            allow_spectral_default=True,
        )
        if policy is not None:
            method_kwargs["missing_policy"] = policy
        if normalized_top in {"linear", "bilinear"} and (
            is_curvilinear_grid(source_grid)
            or is_projected_grid(source_grid)
            or is_cubed_sphere_grid(source_grid)
            or (isinstance(source_grid, UnstructuredGrid) and source_grid.has_connectivity)
        ):
            return dispatch_unstructured_method(
                obj,
                method="fe",
                source_grid=source_grid,
                target_grid=target_grid,
                keep_attrs=keep_attrs,
                variables=variables,
                skip_non_horizontal=skip_non_horizontal,
                **method_kwargs,
            )
        if normalized_top in {"nearest", "nearest_neighbour", "nearest_neighbor"}:
            method_kwargs.setdefault("pick", "nearest_lowest_index")
            method_kwargs.setdefault("weighting", "nearest_neighbour")
            return dispatch_unstructured_method(
                obj,
                method="knn",
                source_grid=source_grid,
                target_grid=target_grid,
                keep_attrs=keep_attrs,
                variables=variables,
                skip_non_horizontal=skip_non_horizontal,
                **method_kwargs,
            )
        raise ValueError(
            f"unstructured/curvilinear/projected source_grid does not support method={method!r}; "
            "use 'knn', 'nearest', 'nearest_lsm', 'voronoi', 'fe', 'finite_element', or 'restructure'"
        )
    if normalized_top in _CONSERVATIVE_1ST_METHODS or normalized_top in _CONSERVATIVE_2ND_METHODS:
        cons_kw = _extract_conservative_kwargs(
            normalized_top, method, method_kwargs, caller="regrid"
        )
        policy = resolve_optional_nonlinear_policy(
            nonlinear=nonlinear,
            missing_policy=missing_policy,
            allow_spectral_default=True,
        )
        return conservative_interpolate(
            obj,
            source_grid=source_grid,
            target_grid=target_grid,
            missing_policy=policy,
            keep_attrs=keep_attrs,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            **cons_kw,
        )
    horiz_pass_kwargs = _extract_horiz_pass_kwargs(normalized_top, method_kwargs)
    if method_kwargs:
        bad = ", ".join(sorted(method_kwargs))
        raise TypeError(f"regrid() got unexpected keyword argument(s) for method={method!r}: {bad}")
    src_is_hp = source_grid is not None and is_healpix_grid(source_grid)
    if not src_is_hp and source_grid is None and is_xarray(obj):
        try:
            src_is_hp = isinstance(infer_source_grid(obj), HealpixGrid)
        except ValueError:
            src_is_hp = False
    if src_is_hp or is_healpix_grid(target_grid):
        hp_method = "bilinear" if normalized_top in {"linear", "masked"} else method
        policy = resolve_optional_nonlinear_policy(
            nonlinear=nonlinear,
            missing_policy=missing_policy,
            allow_spectral_default=True,
        )
        return healpix_interpolate(
            obj,
            source_grid=source_grid,
            target_grid=target_grid,
            method=hp_method,
            polar_mode=polar_mode,
            missing_policy=policy,
            keep_attrs=keep_attrs,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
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
            chunks=chunks,
            keep_attrs=keep_attrs,
            skip_non_horizontal=skip_non_horizontal,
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
            chunks=chunks,
            keep_attrs=keep_attrs,
            skip_non_horizontal=skip_non_horizontal,
        )
    if (
        normalized_top
        in {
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
        }
        or (
            is_xarray(obj)
            and normalized_top in {"nearest", "nearest_neighbour", "nearest_neighbor", "fpnear", "nn"}
        )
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
            chunks=chunks,
            keep_attrs=keep_attrs,
            skip_non_horizontal=skip_non_horizontal,
            **horiz_pass_kwargs,
        )
    if method not in {"linear", "spectral", "masked"}:
        raise ValueError("method must be 'linear', 'spectral', 'masked', 'cubic_qm', or 'weno'")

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
            missing_value=missing_value,
        )
        return regridder.regrid_data_array(
            obj, keep_attrs=keep_attrs, num_threads=num_threads
        )

    if is_dataset(obj):
        xr = import_xarray()
        selected = list(obj.data_vars) if variables is None else [str(v) for v in variables]
        missing = [name for name in selected if name not in obj.data_vars]
        if missing:
            raise KeyError(f"variables not found in dataset: {missing}")
        out = xr.Dataset(attrs=clear_grid_grib_attrs(obj.attrs) if keep_attrs else {})
        _copy_safe_coords(obj, out)
        regridder_cache: dict[tuple[object, object], Regridder] = {}
        from ..metadata import resolve_target_grid

        for name in selected:
            data_array = obj[name]
            try:
                resolved_src = resolve_source_grid(data_array, source_grid)
                resolved_tgt = resolve_target_grid(data_array, target_grid)
                cache_key = (resolved_src, resolved_tgt)
                cached_regridder = regridder_cache.get(cache_key)
                if cached_regridder is None:
                    regridder = Regridder(
                        resolved_src,
                        resolved_tgt,
                        ntrunc=ntrunc,
                        chunk_size=chunk_size,
                        missing_policy=missing_policy,
                        nonlinear=nonlinear,
                        method=method,
                        missing_value=missing_value,
                    )
                    regridder_cache[cache_key] = regridder
                else:
                    regridder = cached_regridder
                variable_source_grid = regridder.source_grid
            except ValueError as exc:
                if variables is None and skip_non_horizontal:
                    continue
                raise ValueError(f"cannot infer source grid for variable {name!r}") from exc
            if not _has_horizontal_dims(data_array, variable_source_grid):
                if variables is None and skip_non_horizontal:
                    continue
                raise ValueError(
                    f"variable {name!r} does not have horizontal dimensions for "
                    f"source grid {variable_source_grid!r}"
                )
            try:
                out[name] = regridder.regrid_data_array(
                    data_array, keep_attrs=keep_attrs, num_threads=num_threads
                )
            except Exception as exc:
                raise type(exc)(
                    f"failed to regrid variable {name!r} "
                    f"from {variable_source_grid!r} to {target_grid!r}: {exc}"
                ) from exc
        if variables is None and skip_non_horizontal:
            ds_refs = _referenced_grid_mapping_names(obj)
            for name, data_array in obj.data_vars.items():
                if name not in out.data_vars:
                    if is_grid_mapping_coord(name, data_array, referenced_names=ds_refs):
                        continue
                    nh = _strip_grid_mapping_coords(
                        data_array, referenced_names=ds_refs
                    )
                    if not keep_attrs:
                        nh = nh.copy(deep=False)
                        nh.attrs = {}
                    out[name] = nh
        if keep_attrs:
            out.attrs = update_target_grid_attrs(out.attrs, target_grid)
            out.attrs = append_history(
                out.attrs,
                format_regrid_history(
                    source_grid=source_grid or "inferred",
                    target_grid=target_grid,
                    method=method,
                    ntrunc=ntrunc,
                    chunk_size=chunk_size,
                    variables=selected,
                ),
            )
        return out

    raise TypeError("obj must be an xarray DataArray or Dataset")


def regrid_values(
    values,
    *,
    source_grid,
    target_grid,
    ntrunc=None,
    axis=-1,
    chunk_size=DEFAULT_CHUNK_SIZE,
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
    chunk_size=DEFAULT_CHUNK_SIZE,
    missing_policy="error",
    nonlinear: str | None = None,
    method="linear",
    polar_mode="legacy",
    missing_value=None,
    num_threads: int | None = None,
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
    normalized = str(method).strip().lower().replace("-", "_")
    if is_unstructured_method(normalized):
        policy = resolve_optional_nonlinear_policy(
            nonlinear=nonlinear,
            missing_policy=missing_policy,
            allow_spectral_default=True,
        )
        if policy is not None:
            method_kwargs["missing_policy"] = policy
        return dispatch_unstructured_method(
            values,
            method=method,
            source_grid=source_grid,
            target_grid=target_grid,
            axis=axis,
            **method_kwargs,
        )
    if (
        normalized not in _CONSERVATIVE_1ST_METHODS
        and normalized not in _CONSERVATIVE_2ND_METHODS
        and (
            is_unstructured_grid(source_grid)
            or is_curvilinear_grid(source_grid)
            or is_projected_grid(source_grid)
            or is_cubed_sphere_grid(source_grid)
        )
    ):
        policy = resolve_optional_nonlinear_policy(
            nonlinear=nonlinear,
            missing_policy=missing_policy,
            allow_spectral_default=True,
        )
        if policy is not None:
            method_kwargs["missing_policy"] = policy
        if normalized in {"linear", "bilinear"} and (
            is_curvilinear_grid(source_grid)
            or is_projected_grid(source_grid)
            or is_cubed_sphere_grid(source_grid)
            or (isinstance(source_grid, UnstructuredGrid) and source_grid.has_connectivity)
        ):
            return dispatch_unstructured_method(
                values,
                method="fe",
                source_grid=source_grid,
                target_grid=target_grid,
                axis=axis,
                **method_kwargs,
            )
        if normalized in {"nearest", "nearest_neighbour", "nearest_neighbor"}:
            method_kwargs.setdefault("pick", "nearest_lowest_index")
            method_kwargs.setdefault("weighting", "nearest_neighbour")
            return dispatch_unstructured_method(
                values,
                method="knn",
                source_grid=source_grid,
                target_grid=target_grid,
                axis=axis,
                **method_kwargs,
            )
        raise ValueError(
            f"unstructured/curvilinear/projected source_grid does not support method={method!r}; "
            "use 'knn', 'nearest', 'nearest_lsm', 'voronoi', 'fe', 'finite_element', or 'restructure'"
        )
    if normalized in _CONSERVATIVE_1ST_METHODS or normalized in _CONSERVATIVE_2ND_METHODS:
        cons_kw = _extract_conservative_kwargs(
            normalized, method, method_kwargs, caller="regrid_values"
        )
        policy = resolve_optional_nonlinear_policy(
            nonlinear=nonlinear,
            missing_policy=missing_policy,
            allow_spectral_default=True,
        )
        return conservative_interpolate(
            values,
            source_grid=source_grid,
            target_grid=target_grid,
            missing_policy=policy,
            axis=axis,
            **cons_kw,
        )
    horiz_pass_kwargs = _extract_horiz_pass_kwargs(normalized, method_kwargs)

    if method_kwargs:
        bad = ", ".join(sorted(method_kwargs))
        raise TypeError(
            f"regrid_values() got unexpected keyword argument(s) for method={method!r}: {bad}"
        )
    if is_healpix_grid(source_grid) or is_healpix_grid(target_grid):
        hp_method = "bilinear" if normalized in {"linear", "masked"} else method
        policy = resolve_optional_nonlinear_policy(
            nonlinear=nonlinear,
            missing_policy=missing_policy,
            allow_spectral_default=True,
        )
        return healpix_interpolate(
            values,
            source_grid=source_grid,
            target_grid=target_grid,
            method=hp_method,
            polar_mode=polar_mode,
            missing_policy=policy,
            axis=axis,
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
            missing_value=missing_value
            if normalized != "masked"
            else (missing_value if missing_value is not None else float("nan")),
            missing_policy=policy,
            **horiz_pass_kwargs,
        )
    if is_regular_latlon_grid(source_grid) or is_regular_latlon_grid(target_grid):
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
            if not isinstance(src_parsed, (GaussianGrid, RegularLatLonGrid)) or not isinstance(
                tgt_parsed, (GaussianGrid, RegularLatLonGrid)
            ):
                raise ValueError(
                    "masked_regrid_values requires Gaussian or RegularLatLon grids"
                )
            return masked_regrid_values(
                values,
                source_grid=src_parsed,
                target_grid=tgt_parsed,
                axis=axis,
                chunk_size=chunk_size,
                missing_value=missing_value,
                missing_policy=policy,
            )
        horiz_method = "bilinear" if normalized == "linear" else method
        return horizontal_interpolate(
            values,
            source_grid=src_parsed,
            target_grid=tgt_parsed,
            method=horiz_method,
            polar_mode=polar_mode,
            axis=axis,
            missing_value=missing_value,
            missing_policy=policy,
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
            missing_value=missing_value,
            missing_policy=policy,
            **horiz_pass_kwargs,
        )
    if method not in {"linear", "spectral", "masked"}:
        raise ValueError("method must be 'linear', 'spectral', 'masked', 'cubic_qm', or 'weno'")
    regridder = Regridder(
        source_grid,
        target_grid,
        ntrunc=ntrunc,
        chunk_size=chunk_size,
        missing_policy=missing_policy,
        nonlinear=nonlinear,
        method=method,
        missing_value=missing_value,
    )
    return regridder.regrid_values(values, axis=axis, num_threads=num_threads)


@overload
def spectral_regrid(
    obj: xr.DataArray,
    *,
    source_grid: GridLike | None = None,
    target_grid: GridLike | None = None,
    variables: Any = None,
    missing_value: Any = None,
    ntrunc: int | None = None,
    chunk_size: int | None = DEFAULT_CHUNK_SIZE,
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
    chunk_size: int | None = DEFAULT_CHUNK_SIZE,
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
    chunk_size: int | None = DEFAULT_CHUNK_SIZE,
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
    if (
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
    ):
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
    chunk_size=DEFAULT_CHUNK_SIZE,
    missing_policy="error",
    missing_value=None,
    num_threads: int | None = None,
):
    """Regrid NumPy-like values between Gaussian grids with native ECTRANS."""
    if (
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
    ):
        raise ValueError(
            "spectral_regrid_values only supports Gaussian O*/F*/N* grids"
        )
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
    chunks: dict[str, int] | None,
    keep_attrs: bool,
    skip_non_horizontal: bool,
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
            chunks=chunks,
            keep_attrs=keep_attrs,
            skip_non_horizontal=skip_non_horizontal,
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
        chunks=chunks,
        keep_attrs=keep_attrs,
        skip_non_horizontal=skip_non_horizontal,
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
    chunk_size=DEFAULT_CHUNK_SIZE,
    missing_policy: str = "error",
    nonlinear: str | None = None,
    chunks: dict[str, int] | None = None,
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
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

    if (
        not is_masked
        and policy is None
        and str(polar_mode).lower() == "legacy"
        and horizontal_method not in {"cubic_qm", "bicubic_qm", "laqmlimiter", "weno", "laitri_weno"}
        and isinstance(resolved_source_grid, GaussianGrid)
    ):
        obj, resolved_source_grid = _promote_source_if_regular_ll_needs_polar_coverage(
            obj,
            source_grid=resolved_source_grid,
            target_latitudes=latitudes,
            variables=variables,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            missing_policy="ignore" if missing_policy == "ignore" else "error",
            keep_attrs=keep_attrs,
            skip_non_horizontal=skip_non_horizontal,
        )

    out = horizontal_interpolate(
        obj,
        source_grid=resolved_source_grid,
        target_lats=target_lats,
        target_lons=target_lons,
        method=horizontal_method,
        polar_mode=polar_mode,
        missing_value=missing_value if not is_masked else (missing_value if missing_value is not None else float("nan")),
        missing_policy=policy,
        variables=variables,
        chunks=chunks,
        keep_attrs=keep_attrs,
        skip_non_horizontal=skip_non_horizontal,
    )
    finalized = _finalize_regular_latlon_output(
        out,
        latitudes=latitudes,
        longitudes=longitudes,
        source_grid=resolved_source_grid or source_grid or "inferred",
        target_name=target["name"],
        method="masked" if is_masked else horizontal_method,
        keep_attrs=keep_attrs,
    )
    if is_masked and keep_attrs:
        finalized.attrs["fullpos_regrid_method"] = "masked"
    return finalized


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
):
    if source_grid is None or is_regular_latlon_grid(source_grid):
        return obj, source_grid
    grid = source_grid if isinstance(source_grid, GaussianGrid) else parse_grid(source_grid)
    if not isinstance(grid, GaussianGrid):
        return obj, grid
    source_n = grid.n
    target_abs_lat = float(np.max(np.abs(target_latitudes)))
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
        source_grid=grid.name,
        target_grid=promoted_grid,
        method="linear",
        variables=variables,
        ntrunc=ntrunc,
        chunk_size=chunk_size,
        missing_policy=missing_policy,
        keep_attrs=keep_attrs,
        skip_non_horizontal=skip_non_horizontal,
    )
    return promoted, promoted_grid


def _regular_kernel_safe_abs_lat(n: int) -> float:
    """Maximum target latitude that keeps FULLPOS FPINT4/FPINT12 stencil valid."""
    lats = gaussian_latitudes(2 * int(n))
    return float(lats[2])


def _parse_regular_latlon_target(target_grid) -> dict | None:
    if not is_regular_latlon_grid(target_grid):
        return None
    grid = parse_regular_latlon_grid(target_grid)
    latitude = grid.lat_values()
    longitude = grid.lon_values()
    return {
        "name": grid.name,
        "lat_step": grid.lat_step,
        "lon_step": grid.lon_step,
        "latitude": latitude,
        "longitude": longitude,
    }


def _regular_latitudes(step: float) -> np.ndarray:
    n_intervals = int(round(180.0 / step))
    if not np.isclose(n_intervals * step, 180.0, rtol=0.0, atol=1.0e-10):
        raise ValueError("regular latitude step must divide 180 degrees exactly")
    return 90.0 - (np.arange(n_intervals, dtype=np.float64) + 0.5) * step


def _regular_longitudes(step: float) -> np.ndarray:
    nlon = int(round(360.0 / step))
    if not np.isclose(nlon * step, 360.0, rtol=0.0, atol=1.0e-10):
        raise ValueError("regular longitude step must divide 360 degrees exactly")
    return np.arange(nlon, dtype=np.float64) * step


def _finalize_regular_latlon_output(
    out,
    *,
    latitudes: np.ndarray,
    longitudes: np.ndarray,
    source_grid,
    target_name: str,
    method: str,
    keep_attrs: bool,
):
    refs = _referenced_grid_mapping_names(out)
    out = _strip_grid_mapping_coords(out, referenced_names=refs)
    if is_dataset(out):
        out = _assign_regular_latlon_dims(out, latitudes=latitudes, longitudes=longitudes)
        if keep_attrs:
            ll_attrs = _regular_ll_attrs(latitudes=latitudes, longitudes=longitudes)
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
        attrs.update(_regular_ll_attrs(latitudes=latitudes, longitudes=longitudes))
        attrs = append_history(
            attrs,
            _regular_ll_history(source_grid=source_grid, target_name=target_name, method=method),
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
    return out.assign_coords(latitude=latitudes, longitude=longitudes)


def _regular_ll_attrs(*, latitudes: np.ndarray, longitudes: np.ndarray) -> dict:
    return {
        "GRIB_gridType": "regular_ll",
        "GRIB_numberOfPoints": int(latitudes.size * longitudes.size),
        "GRIB_Ni": int(longitudes.size),
        "GRIB_Nj": int(latitudes.size),
        "GRIB_Nx": int(longitudes.size),
        "GRIB_Ny": int(latitudes.size),
        "GRIB_latitudeOfFirstGridPointInDegrees": float(latitudes[0]),
        "GRIB_latitudeOfLastGridPointInDegrees": float(latitudes[-1]),
        "GRIB_longitudeOfFirstGridPointInDegrees": float(longitudes[0]),
        "GRIB_longitudeOfLastGridPointInDegrees": float(longitudes[-1]),
        "GRIB_iDirectionIncrementInDegrees": (
            float(abs(longitudes[1] - longitudes[0]))
            if longitudes.size > 1
            else 360.0
        ),
        "GRIB_jDirectionIncrementInDegrees": (
            float(abs(latitudes[1] - latitudes[0]))
            if latitudes.size > 1
            else 180.0
        ),
        "GRIB_iScansNegatively": 1 if (longitudes.size > 1 and longitudes[-1] < longitudes[0]) else 0,
        "GRIB_jScansPositively": 1 if (latitudes.size > 1 and latitudes[-1] > latitudes[0]) else 0,
    }


def _regular_ll_history(*, source_grid, target_name: str, method: str) -> str:
    return (
        f"fullpos regrid source_grid={_grid_name(source_grid)} "
        f"target_grid={target_name} method={method}"
    )


def _copy_safe_coords(source: xr.Dataset, target: xr.Dataset) -> None:
    referenced = _referenced_grid_mapping_names(source)
    for name, coord in source.coords.items():
        if not set(coord.dims).isdisjoint(_HORIZONTAL_DIM_NAMES):
            continue
        if coord.ndim == 0 and is_grid_mapping_coord(
            name, coord, referenced_names=referenced
        ):
            continue
        target.coords[name] = getattr(coord, "variable", coord)


def _has_horizontal_dims(obj: xr.DataArray, source_grid) -> bool:
    grid = source_grid if hasattr(source_grid, "is_reduced") else parse_grid(source_grid)
    if grid.is_reduced:
        return any(obj.sizes[dim] == grid.size for dim in obj.dims)
    return "latitude" in obj.dims and "longitude" in obj.dims


def _regrid_dask_xarray(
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
    if chunks:
        valid_chunks = {k: v for k, v in chunks.items() if k in obj.dims}
        if valid_chunks:
            obj = obj.chunk(valid_chunks)

    if is_dataarray(obj):
        regular_ll = _parse_regular_latlon_target(target_grid)
        eff_obj = obj
        eff_source_grid = source_grid
        if regular_ll is not None:
            policy = resolve_optional_nonlinear_policy(
                nonlinear=nonlinear,
                missing_policy=missing_policy,
                allow_spectral_default=True,
            )
            norm_m = str(method).strip().lower().replace("-", "_")
            if (
                norm_m != "masked"
                and not is_unstructured_method(norm_m)
                and policy is None
                and str(polar_mode).lower() == "legacy"
                and norm_m not in {"cubic_qm", "bicubic_qm", "laqmlimiter", "weno", "laitri_weno", "conservative", "conservative_2nd", "conservative2", "conservative2nd", "gridbox", "gridbox_2nd", "area_weighted", "area_weighted_2nd"}
            ):
                resolved_src = resolve_source_grid(obj, source_grid)
                if isinstance(resolved_src, GaussianGrid):
                    eff_obj, eff_source_grid = _promote_source_if_regular_ll_needs_polar_coverage(
                        obj,
                        source_grid=resolved_src,
                        target_latitudes=regular_ll["latitude"],
                        variables=variables,
                        ntrunc=ntrunc,
                        chunk_size=chunk_size,
                        missing_policy="ignore" if missing_policy == "ignore" else "error",
                        keep_attrs=keep_attrs,
                        skip_non_horizontal=skip_non_horizontal,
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
        return regridder.regrid_data_array(
            eff_obj, keep_attrs=keep_attrs, num_threads=num_threads
        )

    if is_dataset(obj):
        xr = import_xarray()
        selected = list(obj.data_vars) if variables is None else [str(v) for v in variables]
        missing = [name for name in selected if name not in obj.data_vars]
        if missing:
            raise KeyError(f"variables not found in dataset: {missing}")
        out = xr.Dataset(attrs=clear_grid_grib_attrs(obj.attrs) if keep_attrs else {})
        _copy_safe_coords(obj, out)
        regridder_cache: dict[tuple[object, object], Regridder] = {}
        from ..metadata import resolve_target_grid

        for name in selected:
            da = obj[name]
            try:
                resolved_src = resolve_source_grid(da, source_grid)
                resolved_tgt = resolve_target_grid(da, target_grid)
            except ValueError as exc:
                if variables is None and skip_non_horizontal:
                    continue
                raise ValueError(f"cannot infer source grid for variable {name!r}") from exc
            if not _has_horizontal_dims_for_grid(da, resolved_src):
                if variables is None and skip_non_horizontal:
                    continue
                raise ValueError(
                    f"variable {name!r} does not have horizontal dimensions for "
                    f"source grid {resolved_src!r}"
                )
            cache_key = (
                resolved_src
                if isinstance(
                    resolved_src,
                    (GaussianGrid, RegularLatLonGrid, HealpixGrid, ProjectedGrid, CubedSphereGrid),
                )
                else id(resolved_src),
                resolved_tgt
                if isinstance(
                    resolved_tgt,
                    (GaussianGrid, RegularLatLonGrid, HealpixGrid, ProjectedGrid, CubedSphereGrid),
                )
                else id(resolved_tgt),
            )
            cached_regridder = regridder_cache.get(cache_key)
            if cached_regridder is None:
                regridder = Regridder(
                    resolved_src,
                    resolved_tgt,
                    ntrunc=ntrunc,
                    chunk_size=chunk_size,
                    missing_policy=missing_policy,
                    nonlinear=nonlinear,
                    method=method,
                    polar_mode=polar_mode,
                    missing_value=missing_value,
                    **method_kwargs,
                )
                regridder_cache[cache_key] = regridder
            else:
                regridder = cached_regridder
            out[name] = regridder.regrid_data_array(
                da, keep_attrs=keep_attrs, num_threads=num_threads
            )
        if variables is None and skip_non_horizontal:
            ds_refs = _referenced_grid_mapping_names(obj)
            for name, da in obj.data_vars.items():
                if name not in out.data_vars:
                    if is_grid_mapping_coord(name, da, referenced_names=ds_refs):
                        continue
                    nh = _strip_grid_mapping_coords(da, referenced_names=ds_refs)
                    if not keep_attrs:
                        nh = nh.copy(deep=False)
                        nh.attrs = {}
                    out[name] = nh
        if keep_attrs:
            out.attrs = update_target_grid_attrs(out.attrs, target_grid)
            out.attrs = append_history(
                out.attrs,
                format_regrid_history(
                    source_grid=source_grid or "inferred",
                    target_grid=target_grid,
                    method=method,
                    ntrunc=ntrunc,
                    chunk_size=chunk_size,
                    variables=selected,
                ),
            )
        return out
    raise TypeError("obj must be an xarray DataArray or Dataset")
