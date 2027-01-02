"""ECMWF MIR 1.30.2 GridBoxStatistics area-overlap statistical reductions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, overload

import numpy as np

from .._dataset_dispatch import project_chunks_for_var
from .._resource_budget import _validate_chunk_size_arg
from .._xarray_compat import is_dataset
from ..grids import parse_grid
from ._geom_cache import get_active_prepared_geom
from ._grid_utils import _grid_horiz_shape, _grid_size
from ._policy import normalize_nonlinear_policy
from .conservative import (
    ChunkSizeSpec,
    _dispatch_horiz_masked_values,
    _load_native_fn,
    _resolve_source_for_obj,
    _run_conservative_dataset,
    _run_horiz_slabbed_moved,
    _run_masked_da_arrays,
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
            raise ValueError(
                f"quantile must be finite and in [0.0, 1.0], got {quantile!r}"
            )
        method_label = f"gridbox:quantile({q:g})"
        return eff_stat, q, method_label
    if quantile is not None:
        raise ValueError(
            f"quantile is only valid with stat='quantile', got stat={stat!r}"
        )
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
    norm_stat, resolved_q, method_label = _normalize_gridbox_stat_and_quantile(
        stat, quantile
    )
    raw_mask = src_mask if src_mask is not None else source_mask
    policy = normalize_nonlinear_policy(
        nonlinear=nonlinear,
        missing_policy=missing_policy,
        default="missing_if_all_missing",
    )
    tgt_parsed = parse_grid(target_grid)
    geom_cache = get_active_prepared_geom()
    cached_tgt_spec = (
        geom_cache.get_conservative_target_spec(tgt_parsed)
        if geom_cache is not None
        else None
    )
    tgt_spec = (
        cached_tgt_spec
        if cached_tgt_spec is not None
        else grid_to_conservative_spec(tgt_parsed)
    )
    tgt_shape = _grid_horiz_shape(tgt_parsed)
    native_fn = _load_native_fn("gridbox_statistics_batch")

    def _run_gb_moved(
        moved: np.ndarray,
        leading_shape: tuple[int, ...],
        src_shape: tuple[int, ...],
        src_spec: dict[str, object],
        mask_arg: np.ndarray | None,
    ) -> np.ndarray:
        work_dtype = (
            np.dtype(np.float32) if moved.dtype == np.float32 else np.dtype(np.float64)
        )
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
    ) -> Any:
        src_shape = tuple(int(da.sizes[d]) for d in hdims)
        return _run_masked_da_arrays(
            da,
            src_shape=src_shape,
            n_src=_grid_size(src_parsed),
            tgt_shape=tgt_shape,
            hdims=hdims,
            leading_dims=leading_dims,
            raw_mask=raw_mask,
            chunks=project_chunks_for_var(da, chunks),
            chunk_size=chunk_size,
            num_threads=num_threads,
            operator_name=method_label,
            run_moved=lambda blk, blk_lead, blk_mask: _run_gb_moved(
                blk, blk_lead, src_shape, src_spec, blk_mask
            ),
            src_parsed=src_parsed,
        )

    if is_dataset(values):
        return _run_conservative_dataset(
            values,
            source_grid=source_grid,
            tgt_parsed=tgt_parsed,
            method_label=method_label,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            keep_attrs=keep_attrs,
            run_da_arrays=_run_da_arrays,
            chunks=chunks,
            parse_grid_fn=parse_grid,
            resolve_source_fn=_resolve_source_for_obj,
            to_spec_fn=grid_to_conservative_spec,
        )

    src_parsed = _resolve_source_for_obj(values, source_grid)
    cached_src_spec = (
        geom_cache.get_conservative_source_spec(src_parsed)
        if geom_cache is not None
        else None
    )
    src_spec = (
        cached_src_spec
        if cached_src_spec is not None
        else grid_to_conservative_spec(src_parsed)
    )
    return _dispatch_horiz_masked_values(
        values,
        src_parsed=src_parsed,
        src_shape=_grid_horiz_shape(src_parsed),
        n_src=_grid_size(src_parsed),
        tgt_shape=tgt_shape,
        raw_mask=raw_mask,
        axis=axis,
        chunk_size=chunk_size,
        chunks=chunks,
        num_threads=num_threads,
        operator_name=method_label,
        run_moved=lambda moved, lead, s_shape, mask_arg: _run_gb_moved(
            moved, lead, s_shape, src_spec, mask_arg
        ),
        wrap_da=lambda out_arr, da_in, lead_dims: _wrap_da_target(
            out_arr,
            da_in,
            lead_dims,
            src_parsed,
            tgt_parsed,
            method=method_label,
            keep_attrs=keep_attrs,
        ),
    )


__all__ = ["gridbox_statistics"]
