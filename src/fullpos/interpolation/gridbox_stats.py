"""ECMWF MIR 1.30.2 GridBoxStatistics area-overlap statistical reductions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, overload

import numpy as np

from .._grid_utils import (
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
from ..grids import parse_grid
from ..metadata import update_target_grid_attrs
from ._grid_utils import (
    _apply_var_attrs_patch,
    _build_grid_attr_patch,
    _extract_da_horiz_dims,
    _finalize_dataset_coords_and_attrs,
    _grid_horiz_shape,
    _grid_size,
    _move_horiz_to_end,
    _prepare_horiz_batch_mask as _prepare_conservative_mask,
    _restore_horiz_axes,
    _target_horiz_vars,
)
from ._policy import normalize_nonlinear_policy
from .conservative import (
    ChunkSizeSpec,
    _apply_dask_da_named_chunks,
    _execute_da_chunks_or_slabs,
    _load_native_fn,
    _resolve_source_for_obj,
    _run_horiz_dask_array,
    _run_horiz_slabbed_moved,
    _slice_box_mask,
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
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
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
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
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
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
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
    chunk_size: ChunkSizeSpec = "auto",
    chunks: dict[str, int] | None = None,
    num_threads: int | None = None,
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
    _validate_chunk_size_arg(chunk_size, 1)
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

    def _run_gb_moved(
        moved: np.ndarray,
        leading_shape: tuple[int, ...],
        src_shape: tuple[int, ...],
        src_spec: dict[str, object],
        mask_arg: np.ndarray | None,
    ) -> np.ndarray:
        work_dtype = np.dtype(np.float32) if moved.dtype == np.float32 else np.dtype(np.float64)
        return _run_horiz_slabbed_moved(
            moved,
            leading_shape=leading_shape,
            horiz_shape=src_shape,
            tgt_shape=tgt_shape,
            work_dtype=work_dtype,
            chunk_size=chunk_size,
            num_threads=num_threads,
            operator_name=method_label,
            mask_arg=mask_arg,
            rust_self_chunked=True,
            run_slab=lambda flat_s, m_s: native_fn(
                flat_s,
                src_spec,
                tgt_spec,
                stat=norm_stat,
                quantile=resolved_q,
                weighted_quantile=bool(weighted_quantile),
                disambiguate_max=bool(disambiguate_max),
                src_mask=m_s,
                missing_mode=policy,
            ),
        )

    def _run_da_arrays(
        da: xr.DataArray,
        src_parsed,
        src_spec: dict[str, object],
        hdims: tuple[str, ...],
        leading_dims: list[str],
    ) -> tuple[Any, tuple[int, ...]]:
        src_shape = _grid_horiz_shape(src_parsed)
        target_dims = (*leading_dims, *hdims)
        transposed = da if da.dims == target_dims else da.transpose(*target_dims)
        leading_shape = transposed.shape[: len(leading_dims)]
        n_src = _grid_size(src_parsed)
        if is_dask_xarray(transposed):
            if is_dask_xarray(raw_mask) or is_dask_array(raw_mask):
                raise ValueError("Dask-backed src_mask is not supported; pass NumPy/eager mask")
            mask_arg = _prepare_conservative_mask(
                raw_mask,
                src_shape=src_shape,
                leading_shape=leading_shape,
                n_src=n_src,
                da_dims=tuple(str(d) for d in da.dims),
                leading_dims=leading_dims,
                hdims=hdims,
            )
            aligned = _apply_dask_da_named_chunks(transposed, leading_dims, hdims, chunks)
            aux_lead: tuple[Any, ...] = (
                (mask_arg.reshape((*leading_shape, *src_shape)),)
                if (mask_arg is not None and mask_arg.ndim >= 2)
                else ()
            )

            def _dask_gb_block(blk: np.ndarray, *aux_blks: np.ndarray) -> np.ndarray:
                blk_lead = blk.shape[: blk.ndim - len(hdims)]
                blk_mask = (
                    aux_blks[0].reshape((-1, n_src)).astype(bool, copy=False)
                    if aux_blks
                    else mask_arg
                )
                return _run_gb_moved(blk, blk_lead, src_shape, src_spec, blk_mask)

            out_dask = _run_horiz_dask_array(
                aligned.data,
                horiz_shape=src_shape,
                tgt_shape=tgt_shape,
                axis=-1,
                chunk_size=chunk_size,
                num_threads=num_threads,
                aux_leading_arrays=aux_lead,
                run_block=_dask_gb_block,
            )
            return out_dask, leading_shape

        mask_arg = _prepare_conservative_mask(
            raw_mask,
            src_shape=src_shape,
            leading_shape=leading_shape,
            n_src=n_src,
            da_dims=tuple(str(d) for d in da.dims),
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
            run_eager_slab=lambda sub_data, sub_lead, lead_slice: _run_gb_moved(
                sub_data,
                sub_lead,
                src_shape,
                src_spec,
                _slice_box_mask(mask_arg, leading_shape, lead_slice, n_src),
            ),
        )
        return out_arr, leading_shape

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

        ds_attrs = _finalize_dataset_coords_and_attrs(
            values,
            data_vars=data_vars,
            used_dims=used_dims,
            replaced_hdims=replaced_hdims,
            ds_coords=ds_coords,
            ds_refs=ds_refs,
            source_grid=source_grid,
            tgt_parsed=tgt_parsed,
            method_label=method_label,
            keep_attrs=keep_attrs,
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
    src_horiz_shape = _grid_horiz_shape(src_parsed)
    n_src = _grid_size(src_parsed)
    if is_dask_array(values):
        src_shape = _resolve_input_horiz_shape(values.shape, src_horiz_shape, src_parsed, axis)
        mask_arg = _prepare_conservative_mask(
            raw_mask, src_shape=src_shape, leading_shape=(), n_src=n_src, axis=axis
        )
        return _run_horiz_dask_array(
            values,
            horiz_shape=src_shape,
            tgt_shape=tgt_shape,
            axis=axis,
            chunk_size=chunk_size,
            chunks=chunks,
            num_threads=num_threads,
            run_block=lambda blk: _run_gb_moved(
                blk, blk.shape[: blk.ndim - len(src_shape)], src_shape, src_spec, mask_arg
            ),
        )

    arr = np.asarray(values)
    src_shape = _resolve_input_horiz_shape(arr.shape, src_horiz_shape, src_parsed, axis)
    moved, leading_shape, orig_axes = _move_horiz_to_end(arr, src_shape, axis)
    mask_arg = _prepare_conservative_mask(
        raw_mask,
        src_shape=src_shape,
        leading_shape=leading_shape,
        n_src=n_src,
        axis=axis,
    )
    result = _run_gb_moved(moved, leading_shape, src_shape, src_spec, mask_arg)
    return _restore_horiz_axes(result, tgt_shape, orig_axes, len(src_shape))


__all__ = ["gridbox_statistics"]
