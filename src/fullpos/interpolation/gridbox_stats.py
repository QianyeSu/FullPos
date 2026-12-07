"""ECMWF MIR 1.30.2 GridBoxStatistics area-overlap statistical reductions."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, overload

import numpy as np

from .._grid_utils import (
    _referenced_grid_mapping_names,
    _strip_grid_mapping_coords,
    is_grid_mapping_coord,
)
from .._xarray_compat import import_xarray, is_dataarray, is_dataset
from ..grids import (
    GaussianGrid,
    HealpixGrid,
    _packed_latitudes_ro,
    _packed_longitudes_ro,
    grid_latitudes,
    grid_longitudes,
    parse_grid,
)
from ..metadata import (
    append_history,
    clear_grid_grib_attrs,
    format_regrid_history,
    preserve_source_grid_attrs,
    update_target_grid_attrs,
)
from ._policy import normalize_nonlinear_policy
from .conservative import (
    _ensure_contiguous_typed,
    _extract_da_horiz_dims,
    _grid_horiz_shape,
    _grid_size,
    _load_native_fn,
    _move_horiz_to_end,
    _prepare_conservative_mask,
    _resolve_source_for_obj,
    _restore_horiz_axes,
    _wrap_da_target,
    grid_to_conservative_spec,
)

if TYPE_CHECKING:
    import xarray as xr

    from .._types import GridBoxStat, GridLike, MissingValuePolicy


_SUPPORTED_GRIDBOX_STATS: frozenset[str] = frozenset(
    {
        "mean",
        "average",
        "avg",
        "weighted_mean",
        "weighted",
        "area_mean",
        "gridbox_average",
        "sum",
        "min",
        "minimum",
        "max",
        "maximum",
        "count",
        "variance",
        "var",
        "stddev",
        "std",
        "standard_deviation",
        "median",
        "median_integral",
        "mode",
        "mode_integral",
        "mode_boolean",
        "median_boolean",
        "quantile",
    }
)


def _normalize_gridbox_stat_and_quantile(
    stat: str | None,
    quantile: float | None,
) -> tuple[str, float | None, str]:
    if stat is None:
        eff_stat = "quantile" if quantile is not None else "mean"
    else:
        if not isinstance(stat, str):
            raise ValueError(f"stat must be a string, got {stat!r}")
        eff_stat = stat.strip().lower().replace("-", "_")
    if eff_stat not in _SUPPORTED_GRIDBOX_STATS:
        raise ValueError(
            f"unknown gridbox statistic {stat!r}; expected one of: "
            "mean, weighted_mean, sum, min, max, count, variance, stddev, "
            "median, median_integral, mode, mode_integral, mode_boolean, quantile"
        )
    if eff_stat == "quantile":
        if quantile is None:
            raise ValueError("stat='quantile' requires quantile in [0.0, 1.0]")
        q = float(quantile)
        if not np.isfinite(q) or q < 0.0 or q > 1.0:
            raise ValueError(f"quantile must be finite and in [0.0, 1.0], got {quantile!r}")
        method_label = f"gridbox:quantile({q:g})"
        return eff_stat, q, method_label
    if quantile is not None:
        raise ValueError(f"quantile is only valid with stat='quantile', got stat={stat!r}")
    return eff_stat, None, f"gridbox:{eff_stat}"


def _target_horiz_vars(xr, target_grid) -> tuple[tuple[str, ...], dict[str, Any]]:
    if isinstance(target_grid, HealpixGrid):
        dims: tuple[str, ...] = ("values",)
        coord_vars: dict[str, Any] = {
            "values": xr.Variable(("values",), np.arange(target_grid.npoints)),
            "latitude": xr.Variable(("values",), target_grid.lat_values()),
            "longitude": xr.Variable(("values",), target_grid.lon_values()),
        }
        return dims, coord_vars
    if isinstance(target_grid, GaussianGrid) and target_grid.is_reduced:
        dims = ("values",)
        coord_vars = {
            "values": xr.Variable(("values",), np.arange(target_grid.size)),
            "latitude": xr.Variable(("values",), _packed_latitudes_ro(target_grid).copy()),
            "longitude": xr.Variable(("values",), _packed_longitudes_ro(target_grid).copy()),
        }
        return dims, coord_vars
    dims = ("latitude", "longitude")
    coord_vars = {
        "latitude": xr.Variable(("latitude",), grid_latitudes(target_grid)),
        "longitude": xr.Variable(("longitude",), grid_longitudes(target_grid)),
    }
    return dims, coord_vars


def _build_grid_attr_patch(
    src_parsed,
    tgt_parsed,
    *,
    tgt_patch: dict[str, Any],
    method_label: str,
) -> tuple[dict[str, Any], str]:
    patch: dict[str, Any] = {}
    if isinstance(src_parsed, GaussianGrid):
        patch.update(preserve_source_grid_attrs({}, src_parsed))
    patch.update(tgt_patch)
    patch["fullpos_regrid_method"] = method_label
    history_line = append_history(
        {},
        format_regrid_history(
            source_grid=src_parsed,
            target_grid=tgt_parsed,
            method=method_label,
            chunk_size=None,
        ),
    )["history"]
    return patch, history_line


def _apply_var_attrs_patch(
    source_attrs: Mapping[str, Any],
    *,
    grid_patch: dict[str, Any],
    history_line: str,
    keep_attrs: bool,
) -> dict[str, Any]:
    if not keep_attrs or not source_attrs:
        out = dict(grid_patch)
        out["history"] = history_line
        return out
    out = clear_grid_grib_attrs(source_attrs)
    out.update(grid_patch)
    prev = out.get("history")
    out["history"] = f"{history_line}\n{prev}" if prev else history_line
    return out


@overload
def gridbox_statistics(
    values: xr.DataArray,
    *,
    source_grid: GridLike | None = None,
    target_grid: GridLike,
    stat: GridBoxStat | str | None = "mean",
    quantile: float | None = None,
    weighted_quantile: bool = False,
    disambiguate_max: bool = True,
    src_mask: Any = None,
    source_mask: Any = None,
    missing_policy: MissingValuePolicy | str | None = None,
    nonlinear: MissingValuePolicy | str | None = None,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> xr.DataArray: ...


@overload
def gridbox_statistics(
    values: xr.Dataset,
    *,
    source_grid: GridLike | None = None,
    target_grid: GridLike,
    stat: GridBoxStat | str | None = "mean",
    quantile: float | None = None,
    weighted_quantile: bool = False,
    disambiguate_max: bool = True,
    src_mask: Any = None,
    source_mask: Any = None,
    missing_policy: MissingValuePolicy | str | None = None,
    nonlinear: MissingValuePolicy | str | None = None,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> xr.Dataset: ...


@overload
def gridbox_statistics(
    values: np.ndarray[Any, Any],
    *,
    source_grid: GridLike | None = None,
    target_grid: GridLike,
    stat: GridBoxStat | str | None = "mean",
    quantile: float | None = None,
    weighted_quantile: bool = False,
    disambiguate_max: bool = True,
    src_mask: Any = None,
    source_mask: Any = None,
    missing_policy: MissingValuePolicy | str | None = None,
    nonlinear: MissingValuePolicy | str | None = None,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> np.ndarray[Any, Any]: ...


def gridbox_statistics(
    values: Any,
    *,
    source_grid: GridLike | None = None,
    target_grid: GridLike,
    stat: GridBoxStat | str | None = "mean",
    quantile: float | None = None,
    weighted_quantile: bool = False,
    disambiguate_max: bool = True,
    src_mask: Any = None,
    source_mask: Any = None,
    missing_policy: MissingValuePolicy | str | None = None,
    nonlinear: MissingValuePolicy | str | None = None,
    axis: int | tuple[int, ...] = -1,
    keep_attrs: bool = True,
    variables: Any = None,
    skip_non_horizontal: bool = True,
) -> Any:
    """ECMWF ``MIR 1.30.2`` ``GridBoxStatistics`` area-overlap statistical reductions.

    Computes cell-level statistical reductions over the exact spherical cell-overlap
    footprints of :func:`conservative_interpolate` across Gaussian (``F``/``O``/``N``),
    Regular Lat-Lon (``LL``), and HEALPix (``H<N>`` / ``HN<N>``) grids, reusing cached
    ``ConservativePlan`` geometry in Pure Rust (native ``float32`` / ``float64``).

    Supported reductions (``stat=``):
    - All 13 ECMWF MIR reductions: ``"mean"``, ``"weighted_mean"``, ``"sum"``, ``"min"``,
      ``"max"``, ``"count"``, ``"variance"``, ``"stddev"``, ``"median"``,
      ``"median_integral"``, ``"mode"``, ``"mode_integral"``, ``"mode_boolean"``.
    - ``"quantile"`` with ``quantile=q`` (``0.0 <= q <= 1.0``), supporting both
      unweighted sample quantiles (``weighted_quantile=False``) and spherical
      overlap-area-weighted quantiles (``weighted_quantile=True``).
    """
    if target_grid is None:
        raise ValueError("target_grid is required")
    if src_mask is not None and source_mask is not None:
        raise ValueError("pass either src_mask or source_mask, not both")
    norm_stat, resolved_q, method_label = _normalize_gridbox_stat_and_quantile(stat, quantile)
    raw_mask = src_mask if src_mask is not None else source_mask
    policy = normalize_nonlinear_policy(
        nonlinear=nonlinear,
        missing_policy=missing_policy,
        default="missing_if_all_missing",
    )
    tgt_parsed = parse_grid(target_grid)
    tgt_spec = grid_to_conservative_spec(tgt_parsed)
    tgt_shape = _grid_horiz_shape(tgt_parsed)
    native_fn = _load_native_fn("gridbox_statistics_batch")

    def _run_da_arrays(
        da: xr.DataArray,
        src_parsed,
        src_spec: dict[str, object],
        hdims: tuple[str, ...],
        leading_dims: list[str],
    ) -> tuple[np.ndarray, tuple[int, ...]]:
        src_shape = _grid_horiz_shape(src_parsed)
        target_dims = (*leading_dims, *hdims)
        transposed = da if da.dims == target_dims else da.transpose(*target_dims)
        leading_shape = transposed.shape[: len(leading_dims)]
        arr, _ = _ensure_contiguous_typed(np.asarray(transposed.values))
        n_src = _grid_size(src_parsed)
        flat = arr.reshape((n_src,)) if not leading_shape else arr.reshape((-1, n_src))
        mask_arg = _prepare_conservative_mask(
            raw_mask,
            src_shape=src_shape,
            leading_shape=leading_shape,
            n_src=n_src,
            da_dims=tuple(str(d) for d in da.dims),
            leading_dims=leading_dims,
            hdims=hdims,
        )
        out_raw = np.asarray(
            native_fn(
                flat,
                src_spec,
                tgt_spec,
                stat=norm_stat,
                quantile=resolved_q,
                weighted_quantile=bool(weighted_quantile),
                disambiguate_max=bool(disambiguate_max),
                src_mask=mask_arg,
                missing_mode=policy,
            )
        )
        return out_raw.reshape(leading_shape + tgt_shape), leading_shape

    if is_dataset(values):
        xr = import_xarray()
        selected = list(values.data_vars) if variables is None else [str(v) for v in variables]
        missing = [name for name in selected if name not in values.data_vars]
        if missing:
            raise KeyError(f"variables not found in dataset: {missing}")

        data_vars: dict[str, Any] = {}
        used_dims: set[str] = set()
        replaced_hdims: set[str] = set()
        ds_coords: dict[str, Any] = {}
        src_spec_cache: dict[object, dict[str, object]] = {}
        var_patch_cache: dict[object, tuple[dict[str, Any], str]] = {}
        explicit_src = parse_grid(source_grid) if source_grid is not None else None
        tgt_horiz_dims, tgt_horiz_vars = _target_horiz_vars(xr, tgt_parsed)
        tgt_patch = update_target_grid_attrs({}, tgt_parsed)
        any_transformed = False

        for name in selected:
            da = values[name]
            try:
                src_parsed = (
                    explicit_src
                    if explicit_src is not None
                    else _resolve_source_for_obj(da, None)
                )
                hdims, leading_dims = _extract_da_horiz_dims(da, src_parsed)
            except ValueError:
                if variables is None and skip_non_horizontal:
                    continue
                raise
            src_spec = src_spec_cache.get(src_parsed)
            if src_spec is None:
                src_spec = grid_to_conservative_spec(src_parsed)
                src_spec_cache[src_parsed] = src_spec
            meta_entry = var_patch_cache.get(src_parsed)
            if meta_entry is None:
                meta_entry = _build_grid_attr_patch(
                    src_parsed,
                    tgt_parsed,
                    tgt_patch=tgt_patch,
                    method_label=method_label,
                )
                var_patch_cache[src_parsed] = meta_entry
            grid_patch, history_line = meta_entry
            out_arr, _ = _run_da_arrays(da, src_parsed, src_spec, hdims, leading_dims)
            out_dims = (*leading_dims, *tgt_horiz_dims)
            var_attrs = _apply_var_attrs_patch(
                da.attrs,
                grid_patch=grid_patch,
                history_line=history_line,
                keep_attrs=keep_attrs,
            )
            data_vars[str(name)] = xr.Variable(out_dims, out_arr, var_attrs)
            used_dims.update(out_dims)
            replaced_hdims.update(hdims)
            any_transformed = True

        ds_refs = _referenced_grid_mapping_names(values)
        if variables is None and skip_non_horizontal:
            for name, da in values.data_vars.items():
                name_s = str(name)
                if name_s not in data_vars:
                    if is_grid_mapping_coord(name, da, referenced_names=ds_refs):
                        continue
                    cleaned = _strip_grid_mapping_coords(da, referenced_names=ds_refs)
                    data_vars[name_s] = cleaned.variable
                    used_dims.update(str(d) for d in cleaned.dims)

        if any_transformed:
            ds_coords.update(tgt_horiz_vars)

        for cname, coord in values.coords.items():
            cname_str = str(cname)
            if cname_str in ds_coords:
                continue
            c_dims = {str(d) for d in coord.dims}
            if c_dims & replaced_hdims:
                continue
            if not c_dims.issubset(used_dims):
                continue
            if coord.ndim == 0 and is_grid_mapping_coord(
                cname_str, coord, referenced_names=ds_refs
            ):
                continue
            ds_coords[cname_str] = coord.variable

        ds_attrs = clear_grid_grib_attrs(values.attrs) if keep_attrs else {}
        ds_attrs = append_history(
            ds_attrs,
            format_regrid_history(
                source_grid=source_grid or "inferred",
                target_grid=tgt_parsed,
                method=method_label,
                chunk_size=None,
                variables=list(data_vars),
            ),
        )
        return xr.Dataset(data_vars, coords=ds_coords, attrs=ds_attrs)

    if is_dataarray(values):
        src_parsed = _resolve_source_for_obj(values, source_grid)
        src_spec = grid_to_conservative_spec(src_parsed)
        hdims, leading_dims = _extract_da_horiz_dims(values, src_parsed)
        out_arr, _ = _run_da_arrays(values, src_parsed, src_spec, hdims, leading_dims)
        return _wrap_da_target(
            out_arr,
            values,
            leading_dims,
            src_parsed,
            tgt_parsed,
            method=method_label,
            keep_attrs=keep_attrs,
        )

    src_parsed = _resolve_source_for_obj(values, source_grid)
    src_spec = grid_to_conservative_spec(src_parsed)
    src_shape = _grid_horiz_shape(src_parsed)
    n_src = _grid_size(src_parsed)
    arr = np.asarray(values)
    moved, leading_shape, orig_axes = _move_horiz_to_end(arr, src_shape, axis)
    moved_c, _ = _ensure_contiguous_typed(moved)
    flat = moved_c.reshape((n_src,)) if not leading_shape else moved_c.reshape((-1, n_src))
    mask_arg = _prepare_conservative_mask(
        raw_mask,
        src_shape=src_shape,
        leading_shape=leading_shape,
        n_src=n_src,
        axis=axis,
    )
    out_raw = np.asarray(
        native_fn(
            flat,
            src_spec,
            tgt_spec,
            stat=norm_stat,
            quantile=resolved_q,
            weighted_quantile=bool(weighted_quantile),
            disambiguate_max=bool(disambiguate_max),
            src_mask=mask_arg,
            missing_mode=policy,
        )
    )
    result = out_raw.reshape(leading_shape + tgt_shape)
    return _restore_horiz_axes(result, tgt_shape, orig_axes, len(src_shape))


__all__ = ["gridbox_statistics"]
