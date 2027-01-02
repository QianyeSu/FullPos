from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

from .._dataset_dispatch import dispatch_dataset_variables
from .._grid_utils import (
    _IDENTITY_ORIENT,
    RegularGridOrient,
    _chunk_slices,
    _effective_dataset_var_source_grid,
    _horizontal_shape,
    _infer_dataset_source_grid_fallback,
    _is_invalid_grid_metadata,
    _leading_coords,
    _move_horizontal_to_end_inv_perm as _move_horizontal_to_end,
    _native_pl,
    _normalize_horizontal_axes,
    _resolve_horizontal_axes,
    _resolve_regular_grid_orient,
)
from .._resource_budget import (
    OperatorCostProfile,
    ResourceBudget,
    _resolve_per_worker_budget_bytes,
    _validate_chunk_size_arg,
    get_active_resource_budget,
    map_blocks_with_context,
    resolve_slab_chunk_size,
    scoped_threads,
)
from .._runtime_config import get_runtime_config
from .._spectral_common import (
    _default_fit_ntrunc as _default_ntrunc,
    _ensure_grid as _ensure_spectral_grid,
    _validate_grid_batch,
)
from .._xarray_compat import import_xarray, is_dask_array, is_dataarray, is_dataset
from ..errors import (
    FullposBackendError,
    FullposNotImplementedError,
    FullposNumericalError,
    FullposTypeError,
    FullposValueError,
)
from ..grids import GaussianGrid
from ..interpolation._grid_utils import (
    _extract_da_horiz_dims,
    _target_horiz_coords,
)
from ..metadata import (
    append_history,
    format_regrid_history,
    preserve_source_grid_attrs,
    resolve_source_grid,
)
from ..native import add_native_runtime_dir
from ..spectral import _can_monolithic_auto_slab, _slice_batch_contiguous
from .core import SpectralFilter
from .profiles import (
    cesaro_filter_profile,
    expand_profile_to_coefficients,
    fpfilter_profile,
    infer_ntrunc_from_nspec2,
)

if TYPE_CHECKING:
    import xarray as xr


_NATIVE_FILTER_BACKEND = None
_NATIVE_CESARO_SPECTRAL_FN = None
_NATIVE_BANDPASS_SPECTRAL_FN = None
_NATIVE_BANDPASS_FUSED_FN = None


def _get_native_filter_fn(attr: str):
    backend = _import_native_filter_backend()
    fn = getattr(backend, attr, None)
    if fn is None:
        raise FullposBackendError(
            f"native FULLPOS/ECTRANS spectral filter backend does not expose {attr!r}"
        )
    return fn


def _import_native_filter_backend():
    """Return the native Pure-Rust module exposing fused `FPFILTER` kernels."""
    global _NATIVE_FILTER_BACKEND
    if _NATIVE_FILTER_BACKEND is not None:
        return _NATIVE_FILTER_BACKEND
    add_native_runtime_dir()
    try:
        from .. import _ectrans

        if hasattr(_ectrans, "spectral_filter_fused"):
            _NATIVE_FILTER_BACKEND = _ectrans
            return _ectrans
    except Exception:
        pass
    try:
        from .. import _fullpos_rs

        _NATIVE_FILTER_BACKEND = _fullpos_rs
        return _fullpos_rs
    except Exception as exc:
        raise FullposBackendError(
            "native FULLPOS/ECTRANS spectral filter backend could not be imported"
        ) from exc


def _ensure_grid(grid: str | GaussianGrid) -> GaussianGrid:
    return _ensure_spectral_grid(grid, context="spectral filter")


def _build_diagonal_profile(
    ntrunc: int,
    *,
    filter_kind: str | SpectralFilter | np.ndarray,
    cutoff: int | None = None,
    selectivity: float = 1.0,
    low_pass_exponent: float = 1.0,
    gaussian_exponent: float = 1.0,
) -> np.ndarray | None:
    """Resolve a 1D diagonal profile of length `ntrunc + 1`, or `None` for pure truncation."""
    if isinstance(filter_kind, SpectralFilter):
        if filter_kind.ntrunc != ntrunc:
            raise ValueError(
                f"SpectralFilter has truncation T{filter_kind.ntrunc}, expected T{ntrunc}"
            )
        return np.ascontiguousarray(filter_kind.profile, dtype=np.float64)
    if isinstance(filter_kind, (np.ndarray, list, tuple)):
        prof = np.ascontiguousarray(filter_kind, dtype=np.float64)
        if prof.ndim != 1 or prof.size != ntrunc + 1:
            raise ValueError(
                f"explicit profile must be 1D with length {ntrunc + 1}, got shape {prof.shape}"
            )
        return prof

    normalized = str(filter_kind).strip().lower().replace("-", "_")
    if normalized in {"truncation", "trunc", "cutoff"}:
        if cutoff is None or int(cutoff) == ntrunc:
            return None
        cut = int(cutoff)
        if cut < 0 or cut > ntrunc:
            raise ValueError(f"cutoff must be between 0 and {ntrunc}, got {cutoff}")
        prof = np.zeros(ntrunc + 1, dtype=np.float64)
        prof[: cut + 1] = 1.0
        return prof

    return np.ascontiguousarray(
        fpfilter_profile(
            ntrunc,
            kind=normalized,
            cutoff=cutoff,
            selectivity=selectivity,
            low_pass_exponent=low_pass_exponent,
            gaussian_exponent=gaussian_exponent,
        ),
        dtype=np.float64,
    )


def _filter_operator_cost_profile(
    backend: Any,
    grid: GaussianGrid,
    pl: np.ndarray,
    ntrunc: int,
    *,
    name: str,
    extra_fixed_bytes: int = 0,
) -> OperatorCostProfile:
    """Build an :class:`OperatorCostProfile` for fused spectral filters."""
    fixed_bytes: int | None = None
    probe_fn = getattr(backend, "spectral_plan_footprint_bytes", None)
    if probe_fn is not None:
        try:
            fixed_bytes = int(probe_fn(pl, int(ntrunc)))
        except Exception:
            fixed_bytes = None
    if fixed_bytes is None:
        fixed_bytes = int(grid.nlat) * (int(ntrunc) + 1) * 16 + int(grid.size) * 16
    try:
        cfg_fourier = int(
            getattr(get_runtime_config(), "fourier_scratch_bytes", 384 * 1024 * 1024)
        )
    except Exception:
        cfg_fourier = 384 * 1024 * 1024
    per_level_fourier = max(1, int(grid.nlat)) * 16
    scratch_per_level = min(per_level_fourier, max(1, cfg_fourier // 64))
    est_fourier_cap = min(
        cfg_fourier, max(1, int(grid.nlat)) * max(1, int(ntrunc) + 1) * 16
    )
    return OperatorCostProfile(
        name=name,
        fixed_table_bytes=max(0, int(fixed_bytes) + max(0, int(extra_fixed_bytes))),
        scratch_bytes_per_unit=int(scratch_per_level),
        output_state_bytes=int(est_fourier_cap),
        optimal_min_batch=16,
        optimal_max_batch=64,
        batch_axis_kind="level",
    )


def _resolve_grid_filter_chunk_size(
    backend: Any,
    *,
    grid: GaussianGrid,
    pl: np.ndarray,
    ntrunc: int,
    nfields: int,
    itemsize: int,
    chunk_size: int | Literal["auto"] | None,
    op_name: str,
    extra_fixed_bytes: int = 0,
) -> int:
    op_profile = _filter_operator_cost_profile(
        backend,
        grid,
        pl,
        ntrunc,
        name=op_name,
        extra_fixed_bytes=extra_fixed_bytes,
    )
    eff = resolve_slab_chunk_size(
        max(1, int(nfields)),
        grid.size,
        itemsize,
        n_active_fields=2,
        chunk_size=chunk_size,
        operator=op_profile,
    )
    return max(1, int(nfields)) if nfields <= 1 else eff


def _resolve_eager_filter_chunk_size(
    arr: np.ndarray,
    *,
    grid: GaussianGrid,
    ntrunc: int,
    nfields: int,
    work_dtype: np.dtype[Any],
    chunk_size: int | Literal["auto"] | None,
    op_name: str,
    extra_fixed_bytes: int = 0,
    orient: RegularGridOrient = _IDENTITY_ORIENT,
) -> int:
    """Resolve slab chunk size for eager grid filters, skipping budget planning when monolithic."""
    if nfields <= 1:
        _validate_chunk_size_arg(chunk_size, max(1, nfields))
        return max(1, int(nfields))
    if chunk_size is None or (
        isinstance(chunk_size, int)
        and not isinstance(chunk_size, bool)
        and chunk_size >= nfields
    ):
        _validate_chunk_size_arg(chunk_size, max(1, nfields))
        return nfields
    if orient.is_identity and _can_monolithic_auto_slab(
        arr,
        nfield=nfields,
        work_dtype=work_dtype,
        chunk_size=chunk_size,
    ):
        return nfields
    backend = _import_native_filter_backend()
    pl = _native_pl(grid)
    return _resolve_grid_filter_chunk_size(
        backend,
        grid=grid,
        pl=pl,
        ntrunc=ntrunc,
        nfields=nfields,
        itemsize=work_dtype.itemsize,
        chunk_size=chunk_size,
        op_name=op_name,
        extra_fixed_bytes=extra_fixed_bytes,
    )


def _run_fused_grid_slabs(
    arr_moved: np.ndarray,
    *,
    lead_shape: tuple[int, ...],
    horiz_shape: tuple[int, ...],
    grid: GaussianGrid,
    eff_chunk_size: int,
    missing_policy: str,
    kernel_fn: Any,
    orient: RegularGridOrient = _IDENTITY_ORIENT,
) -> np.ndarray:
    """Run a fused Rust grid kernel over ``arr_moved`` in bounded slabs without full-3D copies."""
    nfields = 1 if not lead_shape else int(np.prod(lead_shape))
    if nfields == 0:
        raise ValueError("cannot filter an empty field batch")
    work_dtype = (
        np.dtype(np.float32) if arr_moved.dtype == np.float32 else np.dtype(np.float64)
    )
    npoints = grid.size
    caller_shape = orient.caller_shape(horiz_shape)
    slab_k = nfields if nfields <= 1 else min(nfields, eff_chunk_size)

    if nfields <= slab_k:
        if orient.is_identity:
            slab_in = _slice_batch_contiguous(
                arr_moved, lead_shape, 0, nfields, work_dtype, flatten_tail=True
            )
            _validate_grid_batch(slab_in, grid, missing_policy=missing_policy)
            out_chunk = np.asarray(kernel_fn(slab_in, 0, nfields), dtype=work_dtype)
            return out_chunk.reshape(lead_shape + horiz_shape)
        scratch = np.empty(
            (nfields, *horiz_shape) if lead_shape else horiz_shape,
            dtype=work_dtype,
        )
        orient.extract_slab_into(
            arr_moved, 0, nfields, lead_shape=lead_shape, out=scratch
        )
        slab_in = scratch.reshape((nfields, npoints))
        _validate_grid_batch(slab_in, grid, missing_policy=missing_policy)
        out_chunk = np.asarray(
            kernel_fn(slab_in, 0, nfields), dtype=work_dtype
        ).reshape(lead_shape + horiz_shape)
        out = np.empty(lead_shape + caller_shape, dtype=work_dtype)
        orient.from_canonical_into(out_chunk, out)
        return out

    out = np.empty(lead_shape + caller_shape, dtype=work_dtype)
    if orient.is_identity:
        out_flat = out.reshape((nfields, npoints))
        for start, stop in _chunk_slices(nfields, slab_k):
            slab_in = _slice_batch_contiguous(
                arr_moved, lead_shape, start, stop, work_dtype, flatten_tail=True
            )
            _validate_grid_batch(slab_in, grid, missing_policy=missing_policy)
            out_flat[start:stop] = np.asarray(
                kernel_fn(slab_in, start, stop), dtype=work_dtype
            )
        return out

    out_view = out.reshape((nfields, *caller_shape))
    scratch = np.empty((slab_k, *horiz_shape), dtype=work_dtype)
    for start, stop in _chunk_slices(nfields, slab_k):
        cnt = stop - start
        buf = scratch[:cnt]
        orient.extract_slab_into(arr_moved, start, stop, lead_shape=lead_shape, out=buf)
        slab_in = buf.reshape((cnt, npoints))
        _validate_grid_batch(slab_in, grid, missing_policy=missing_policy)
        out_chunk = np.asarray(
            kernel_fn(slab_in, start, stop), dtype=work_dtype
        ).reshape((cnt, *horiz_shape))
        orient.from_canonical_into(out_chunk, out_view[start:stop])
    return out


def _fused_diagonal_chunks(
    arr_moved: np.ndarray,
    *,
    lead_shape: tuple[int, ...],
    horiz_shape: tuple[int, ...],
    grid: GaussianGrid,
    ntrunc: int,
    weights: np.ndarray | None,
    eff_chunk_size: int,
    missing_policy: str,
    orient: RegularGridOrient = _IDENTITY_ORIENT,
) -> np.ndarray:
    """Run fused Rust `spectral_filter_fused` over a grid batch in bounded slabs."""
    backend = _import_native_filter_backend()
    pl = _native_pl(grid)
    nfields = 1 if not lead_shape else int(np.prod(lead_shape))
    per_field_weights = (
        weights is not None and weights.ndim == 2 and weights.shape[0] > 1
    )
    weights_c = (
        np.ascontiguousarray(weights, dtype=np.float64) if weights is not None else None
    )
    if (
        weights_c is not None
        and weights_c.ndim == 2
        and weights_c.shape[0] not in {1, nfields}
    ):
        raise ValueError(
            f"weights has {weights_c.shape[0]} profiles, expected 1 or nfield ({nfields})"
        )

    def _diag_kernel(chunk_in: np.ndarray, start: int, stop: int) -> np.ndarray:
        chunk_w = (
            weights_c[start:stop]
            if (weights_c is not None and per_field_weights)
            else weights_c
        )
        try:
            return backend.spectral_filter_fused(chunk_in, pl, int(ntrunc), chunk_w)
        except (
            ValueError,
            TypeError,
            FullposValueError,
            FullposTypeError,
            FullposNumericalError,
            FullposNotImplementedError,
            FullposBackendError,
        ):
            raise
        except Exception as exc:
            raise FullposBackendError(
                f"native FULLPOS/ECTRANS backend failed during fused spectral filtering: {exc}"
            ) from exc

    return _run_fused_grid_slabs(
        arr_moved,
        lead_shape=lead_shape,
        horiz_shape=horiz_shape,
        grid=grid,
        eff_chunk_size=eff_chunk_size,
        missing_policy=missing_policy,
        kernel_fn=_diag_kernel,
        orient=orient,
    )


def _lazy_resolve_axes(
    ndim: int,
    shape: tuple[int, ...],
    expected_shape: tuple[int, ...],
    axis: int | tuple[int, ...] | None,
) -> tuple[int, ...]:
    axes = _normalize_horizontal_axes(ndim, len(expected_shape), axis)
    actual_shape = tuple(shape[a] for a in axes)
    if actual_shape != expected_shape:
        raise ValueError(
            f"horizontal shape must be {expected_shape}, got {actual_shape}"
        )
    return axes


def _lazy_map_tail(
    darr: Any,
    *,
    n_tail: int,
    block_fn: Any,
    out_dtype: np.dtype,
) -> Any:
    rechunk_spec = {i: -1 for i in range(darr.ndim - n_tail, darr.ndim)}
    d_in = darr.rechunk(rechunk_spec) if n_tail > 0 else darr
    return map_blocks_with_context(
        block_fn,
        d_in,
        chunks=d_in.chunks,
        dtype=out_dtype,
        meta=np.empty((), dtype=out_dtype),
    )


def _lazy_map_horizontal(
    darr: Any,
    expected_shape: tuple[int, ...],
    axis: int | tuple[int, ...],
    block_fn: Any,
) -> Any:
    import dask.array as dask_da

    h_axes = _lazy_resolve_axes(darr.ndim, darr.shape, expected_shape, axis)
    n_h = len(expected_shape)
    other_axes = tuple(i for i in range(darr.ndim) if i not in h_axes)
    perm = other_axes + h_axes
    moved = darr if perm == tuple(range(darr.ndim)) else dask_da.transpose(darr, perm)
    out_dtype = (
        np.dtype(np.float32) if moved.dtype == np.float32 else np.dtype(np.float64)
    )
    mapped = _lazy_map_tail(moved, n_tail=n_h, block_fn=block_fn, out_dtype=out_dtype)
    if perm == tuple(range(darr.ndim)):
        return mapped
    inv_perm = tuple(int(v) for v in np.argsort(perm))
    return dask_da.transpose(mapped, inv_perm)


def _make_lazy_grid_block_fn(
    *,
    chunk_fn: Any,
    eff_chunk_size: int,
    lead_shape: tuple[int, ...],
    n_horiz: int,
    work_dtype: np.dtype[Any],
    num_threads: int | None,
    weights: np.ndarray | None = None,
    orient: Any = None,
) -> Any:
    """Build a Dask ``map_blocks`` block callback for grid-space spectral filters."""
    per_field_2d = weights is not None and weights.ndim == 2 and weights.shape[0] > 1
    if per_field_2d and weights is not None:
        weights_nd: np.ndarray[Any, Any] = np.ascontiguousarray(
            weights, dtype=np.float64
        ).reshape(lead_shape + (weights.shape[1],))
        n_lead = len(lead_shape)
        n_cols = int(weights.shape[1])

        def _grid_block_weighted(blk: np.ndarray, block_info: Any = None) -> np.ndarray:
            b_arr = np.asarray(blk)
            lead_b = b_arr.shape[: b_arr.ndim - n_horiz]
            if b_arr.size == 0:
                return np.empty(b_arr.shape, dtype=work_dtype)
            if block_info is not None and 0 in block_info:
                locs = block_info[0]["array-location"][:n_lead]
                w_slice: np.ndarray[Any, Any] = weights_nd[
                    tuple(slice(lo, hi) for lo, hi in locs)
                ]
                blk_w = np.ascontiguousarray(
                    w_slice.reshape((-1, n_cols)),
                    dtype=np.float64,
                )
            else:
                blk_w = weights
            with scoped_threads(num_threads):
                if orient is not None and not orient.is_identity:
                    return chunk_fn(b_arr, lead_b, eff_chunk_size, blk_w, orient=orient)
                return chunk_fn(b_arr, lead_b, eff_chunk_size, blk_w)

        return _grid_block_weighted

    def _grid_block_plain(blk: np.ndarray) -> np.ndarray:
        b_arr = np.asarray(blk)
        lead_b = b_arr.shape[: b_arr.ndim - n_horiz]
        with scoped_threads(num_threads):
            if orient is not None and not orient.is_identity:
                return chunk_fn(b_arr, lead_b, eff_chunk_size, orient=orient)
            return chunk_fn(b_arr, lead_b, eff_chunk_size)

    return _grid_block_plain


def _filter_data_array_gaussian(
    obj: xr.DataArray,
    *,
    grid: GaussianGrid,
    ntrunc: int,
    chunk_fn,
    chunk_size: int | Literal["auto"] | None,
    keep_attrs: bool,
    history_method: str,
    num_threads: int | None = None,
    extra_fixed_bytes: int = 0,
    weights: np.ndarray | None = None,
) -> xr.DataArray:
    horizontal_dims, leading_dims = _extract_da_horiz_dims(obj, grid)
    target_dims = (*leading_dims, *horizontal_dims)
    transposed = obj if obj.dims == target_dims else obj.transpose(*target_dims)
    orient = _resolve_regular_grid_orient(transposed, horizontal_dims, grid)
    leading_shape = transposed.shape[: len(leading_dims)]
    nfields = 1 if not leading_shape else int(np.prod(leading_shape))
    if weights is not None and weights.ndim == 2:
        if nfields == 0:
            raise ValueError("cannot filter an empty field batch")
        if weights.shape[0] not in {1, nfields}:
            raise ValueError(
                f"weights has {weights.shape[0]} profiles, expected 1 or nfield ({nfields})"
            )
    work_dtype = (
        np.dtype(np.float32) if transposed.dtype == np.float32 else np.dtype(np.float64)
    )

    if is_dask_array(transposed.data):
        backend = _import_native_filter_backend()
        pl = _native_pl(grid)
        eff_chunk_size = _resolve_grid_filter_chunk_size(
            backend,
            grid=grid,
            pl=pl,
            ntrunc=ntrunc,
            nfields=nfields,
            itemsize=work_dtype.itemsize,
            chunk_size=chunk_size,
            op_name=history_method,
            extra_fixed_bytes=extra_fixed_bytes,
        )
        block_fn = _make_lazy_grid_block_fn(
            chunk_fn=chunk_fn,
            eff_chunk_size=eff_chunk_size,
            lead_shape=leading_shape,
            n_horiz=len(horizontal_dims),
            work_dtype=work_dtype,
            num_threads=num_threads,
            weights=weights,
            orient=orient,
        )
        stacked: Any = _lazy_map_tail(
            transposed.data,
            n_tail=len(horizontal_dims),
            block_fn=block_fn,
            out_dtype=work_dtype,
        )
    else:
        vals = np.asarray(transposed.data)
        mono_chunk_size = _resolve_eager_filter_chunk_size(
            vals,
            grid=grid,
            ntrunc=ntrunc,
            nfields=nfields,
            work_dtype=work_dtype,
            chunk_size=chunk_size,
            op_name=history_method,
            extra_fixed_bytes=extra_fixed_bytes,
            orient=orient,
        )
        with scoped_threads(num_threads):
            stacked = chunk_fn(vals, leading_shape, mono_chunk_size, orient=orient)

    coords = _leading_coords(obj, leading_dims, drop_grid_mapping=not keep_attrs)
    tgt_hdims, tgt_hcoords = _target_horiz_coords(grid)
    if (
        not grid.is_reduced
        and len(horizontal_dims) == 2
        and any(d in obj.coords for d in horizontal_dims)
    ):
        out_dims = tuple(leading_dims) + tuple(horizontal_dims)
        for idx_h, d in enumerate(horizontal_dims):
            if d in obj.coords:
                coords[d] = getattr(obj.coords[d], "variable", obj.coords[d])
            else:
                tgt_val = tgt_hcoords[tgt_hdims[idx_h]]
                coords[d] = (
                    (d, tgt_val[1], tgt_val[2])
                    if isinstance(tgt_val, tuple)
                    else tgt_val
                )
    else:
        out_dims = tuple(leading_dims) + tgt_hdims
        coords.update(tgt_hcoords)

    if keep_attrs:
        attrs = dict(obj.attrs)
        attrs = preserve_source_grid_attrs(attrs, grid)
        attrs.update(grid.to_grib_attrs())
        if not grid.is_reduced:
            attrs.pop("GRIB_pl", None)
        attrs = append_history(
            attrs,
            format_regrid_history(
                source_grid=grid,
                target_grid=grid,
                method=history_method,
                ntrunc=ntrunc,
                chunk_size=chunk_size,
            ),
        )
    else:
        attrs = {}

    xr = import_xarray()
    return xr.DataArray(
        stacked,
        dims=out_dims,
        coords=coords,
        name=obj.name,
        attrs=attrs,
    )


def _filter_data_array_fused(
    obj: xr.DataArray,
    *,
    grid: GaussianGrid,
    ntrunc: int,
    weights: np.ndarray | None,
    chunk_size: int | Literal["auto"] | None,
    missing_policy: str,
    keep_attrs: bool,
    history_method: str = "linear",
    num_threads: int | None = None,
) -> xr.DataArray:
    h_shape = _horizontal_shape(grid)
    return _filter_data_array_gaussian(
        obj,
        grid=grid,
        ntrunc=ntrunc,
        chunk_fn=lambda arr_m, lead_s, eff_k, blk_w=weights, orient=_IDENTITY_ORIENT: (
            _fused_diagonal_chunks(
                arr_m,
                lead_shape=lead_s,
                horiz_shape=h_shape,
                grid=grid,
                ntrunc=ntrunc,
                weights=blk_w,
                eff_chunk_size=eff_k,
                missing_policy=missing_policy,
                orient=orient,
            )
        ),
        chunk_size=chunk_size,
        keep_attrs=keep_attrs,
        history_method=history_method,
        num_threads=num_threads,
        weights=weights,
    )


def _can_filter_dataset_var(
    data_array: xr.DataArray,
    explicit_grid: GaussianGrid | None,
    ds_source_grid: GaussianGrid | None,
    *,
    allow_spectral_coeffs: bool = False,
    axis: int | tuple[int, ...] = -1,
    ntrunc: int | None = None,
) -> bool:
    """Return True if ``data_array`` is eligible for spectral filtering (or has invalid grid metadata)."""
    if _is_invalid_grid_metadata(data_array):
        return True
    try:
        eff_grid = _effective_dataset_var_source_grid(
            data_array, explicit_grid, ds_source_grid
        )
        resolved_grid = (
            eff_grid
            if eff_grid is not None
            else _ensure_grid(resolve_source_grid(data_array, None))
        )
        _extract_da_horiz_dims(data_array, resolved_grid)
        return True
    except ValueError:
        pass
    if allow_spectral_coeffs and explicit_grid is None and ds_source_grid is None:
        if data_array.ndim >= 1 and isinstance(axis, int):
            ax = axis + data_array.ndim if axis < 0 else axis
            if 0 <= ax < data_array.ndim:
                n_coeff = int(data_array.shape[ax])
                if ntrunc is not None:
                    return n_coeff == (int(ntrunc) + 1) * (int(ntrunc) + 2)
                try:
                    infer_ntrunc_from_nspec2(n_coeff)
                    return True
                except ValueError:
                    return False
    return False


@overload
def spectral_filter(
    obj: xr.DataArray,
    *,
    grid: str | GaussianGrid | None = None,
    ntrunc: int,
    variables: Any = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
    num_threads: int | None = None,
) -> xr.DataArray: ...


@overload
def spectral_filter(
    obj: xr.Dataset,
    *,
    grid: str | GaussianGrid | None = None,
    ntrunc: int,
    variables: Any = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
    num_threads: int | None = None,
) -> xr.Dataset: ...


@overload
def spectral_filter(
    obj: np.ndarray[Any, Any],
    *,
    grid: str | GaussianGrid | None = None,
    ntrunc: int,
    variables: Any = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    keep_attrs: bool = True,
    skip_non_horizontal: bool = True,
    num_threads: int | None = None,
) -> np.ndarray[Any, Any]: ...


def spectral_filter(
    obj,
    *,
    grid=None,
    ntrunc: int,
    variables=None,
    axis=-1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy="error",
    keep_attrs=True,
    skip_non_horizontal=True,
    num_threads: int | None = None,
):
    """Apply triangular spectral truncation and return grid-point values.

    Executes ``fit -> truncation -> synthesis`` in a single fused bounded-chunk
    Rust pass with zero intermediate full-3D spectral array allocation.
    """
    if ntrunc is None:
        raise ValueError("ntrunc is required for spectral_filter")

    if is_dataarray(obj):
        resolved_grid = _ensure_grid(resolve_source_grid(obj, grid))
        resolved_ntrunc = _default_ntrunc(resolved_grid, ntrunc)
        return _filter_data_array_fused(
            obj,
            grid=resolved_grid,
            ntrunc=resolved_ntrunc,
            weights=None,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
            keep_attrs=keep_attrs,
            num_threads=num_threads,
        )

    if is_dataset(obj):
        explicit_grid = _ensure_grid(grid) if grid is not None else None
        ds_source_grid = _infer_dataset_source_grid_fallback(
            obj, explicit_grid, parse_fn=_ensure_grid
        )

        def _transform_sf_var(_name: str, data_array: xr.DataArray) -> xr.DataArray:
            eff_grid = _effective_dataset_var_source_grid(
                data_array, explicit_grid, ds_source_grid
            )
            resolved_grid = (
                eff_grid
                if eff_grid is not None
                else _ensure_grid(resolve_source_grid(data_array, None))
            )
            _extract_da_horiz_dims(data_array, resolved_grid)
            resolved_ntrunc = _default_ntrunc(resolved_grid, ntrunc)
            return _filter_data_array_fused(
                data_array,
                grid=resolved_grid,
                ntrunc=resolved_ntrunc,
                weights=None,
                chunk_size=chunk_size,
                missing_policy=missing_policy,
                keep_attrs=keep_attrs,
                num_threads=num_threads,
            )

        return dispatch_dataset_variables(
            obj,
            transform_var=_transform_sf_var,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            keep_unselected=True,
            should_transform=lambda _name, da: _can_filter_dataset_var(
                da, explicit_grid, ds_source_grid
            ),
            skip_error_types=(),
            keep_attrs=keep_attrs,
            history_entry=lambda sel: format_regrid_history(
                source_grid=grid or "inferred",
                target_grid=grid or "inferred",
                method="spectral_filter",
                ntrunc=ntrunc,
                chunk_size=chunk_size,
                variables=sel,
            ),
        )

    if grid is None:
        raise ValueError("grid is required when filtering NumPy arrays")
    return spectral_filter_fused(
        obj,
        grid=grid,
        ntrunc=ntrunc,
        weights=None,
        filter_kind="truncation",
        axis=axis,
        chunk_size=chunk_size,
        missing_policy=missing_policy,
        num_threads=num_threads,
    )


def _resolve_fused_profile(
    source_grid: GaussianGrid,
    *,
    ntrunc: int | None,
    weights: Any,
    filter_kind: str | SpectralFilter | np.ndarray,
    cutoff: int | None,
    selectivity: float,
    low_pass_exponent: float,
    gaussian_exponent: float,
) -> tuple[int, np.ndarray | None]:
    if weights is not None:
        w_arr = np.ascontiguousarray(weights, dtype=np.float64)
        if w_arr.ndim not in {1, 2} or w_arr.shape[-1] == 0:
            raise ValueError(
                "weights must be a 1D (ntrunc + 1,) or 2D (nfield, ntrunc + 1) array"
            )
        inferred_ntrunc = w_arr.shape[-1] - 1
        resolved_ntrunc = (
            _default_ntrunc(source_grid, inferred_ntrunc)
            if ntrunc is None
            else _default_ntrunc(source_grid, ntrunc)
        )
        if w_arr.shape[-1] != resolved_ntrunc + 1:
            raise ValueError(
                f"weights has {w_arr.shape[-1]} entries, expected {resolved_ntrunc + 1} for T{resolved_ntrunc}"
            )
        return resolved_ntrunc, w_arr
    if isinstance(filter_kind, SpectralFilter):
        resolved_ntrunc = (
            _default_ntrunc(source_grid, filter_kind.ntrunc)
            if ntrunc is None
            else _default_ntrunc(source_grid, ntrunc)
        )
        return resolved_ntrunc, _build_diagonal_profile(
            resolved_ntrunc, filter_kind=filter_kind
        )
    resolved_ntrunc = _default_ntrunc(source_grid, ntrunc)
    return resolved_ntrunc, _build_diagonal_profile(
        resolved_ntrunc,
        filter_kind=filter_kind,
        cutoff=cutoff,
        selectivity=selectivity,
        low_pass_exponent=low_pass_exponent,
        gaussian_exponent=gaussian_exponent,
    )


def _spectral_filter_fused_impl(
    values: Any,
    *,
    grid: str | GaussianGrid | None,
    ntrunc: int | None,
    weights: Any,
    filter_kind: str | SpectralFilter | np.ndarray,
    cutoff: int | None,
    axis: int | tuple[int, ...],
    chunk_size: int | Literal["auto"] | None,
    missing_policy: str,
    selectivity: float,
    low_pass_exponent: float,
    gaussian_exponent: float,
    keep_attrs: bool,
    variables: Sequence[str] | None,
    skip_non_horizontal: bool,
    num_threads: int | None,
    history_method: str,
) -> Any:
    if is_dataset(values):
        explicit_grid = _ensure_grid(grid) if grid is not None else None
        ds_source_grid = _infer_dataset_source_grid_fallback(
            values, explicit_grid, parse_fn=_ensure_grid
        )

        def _transform_fused_var(_name: str, data_array: xr.DataArray) -> xr.DataArray:
            eff_grid = _effective_dataset_var_source_grid(
                data_array, explicit_grid, ds_source_grid
            )
            resolved_grid = (
                eff_grid
                if eff_grid is not None
                else _ensure_grid(resolve_source_grid(data_array, None))
            )
            _extract_da_horiz_dims(data_array, resolved_grid)
            resolved_ntrunc, profile_arr = _resolve_fused_profile(
                resolved_grid,
                ntrunc=ntrunc,
                weights=weights,
                filter_kind=filter_kind,
                cutoff=cutoff,
                selectivity=selectivity,
                low_pass_exponent=low_pass_exponent,
                gaussian_exponent=gaussian_exponent,
            )
            return _filter_data_array_fused(
                data_array,
                grid=resolved_grid,
                ntrunc=resolved_ntrunc,
                weights=profile_arr,
                chunk_size=chunk_size,
                missing_policy=missing_policy,
                keep_attrs=keep_attrs,
                history_method=history_method,
                num_threads=num_threads,
            )

        return dispatch_dataset_variables(
            values,
            transform_var=_transform_fused_var,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            keep_unselected=True,
            should_transform=lambda _name, da: _can_filter_dataset_var(
                da, explicit_grid, ds_source_grid
            ),
            skip_error_types=(),
            keep_attrs=keep_attrs,
            history_entry=lambda sel: format_regrid_history(
                source_grid=grid or ds_source_grid or "inferred",
                target_grid=grid or ds_source_grid or "inferred",
                method=history_method,
                ntrunc=ntrunc,
                chunk_size=chunk_size,
                variables=sel,
            ),
        )

    if is_dataarray(values):
        resolved_grid = _ensure_grid(resolve_source_grid(values, grid))
        resolved_ntrunc, profile_arr = _resolve_fused_profile(
            resolved_grid,
            ntrunc=ntrunc,
            weights=weights,
            filter_kind=filter_kind,
            cutoff=cutoff,
            selectivity=selectivity,
            low_pass_exponent=low_pass_exponent,
            gaussian_exponent=gaussian_exponent,
        )
        return _filter_data_array_fused(
            values,
            grid=resolved_grid,
            ntrunc=resolved_ntrunc,
            weights=profile_arr,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
            keep_attrs=keep_attrs,
            history_method=history_method,
            num_threads=num_threads,
        )

    if grid is None:
        raise ValueError("grid is required when filtering NumPy arrays")
    source_grid = _ensure_grid(grid)
    resolved_ntrunc, profile_arr = _resolve_fused_profile(
        source_grid,
        ntrunc=ntrunc,
        weights=weights,
        filter_kind=filter_kind,
        cutoff=cutoff,
        selectivity=selectivity,
        low_pass_exponent=low_pass_exponent,
        gaussian_exponent=gaussian_exponent,
    )
    expected_shape = _horizontal_shape(source_grid)
    return _filter_grid_array(
        values,
        source_grid=source_grid,
        ntrunc=resolved_ntrunc,
        axis=axis,
        chunk_size=chunk_size,
        op_name=history_method,
        weights=profile_arr,
        chunk_fn=lambda arr_m, lead_s, eff_k, blk_w=profile_arr: _fused_diagonal_chunks(
            arr_m,
            lead_shape=lead_s,
            horiz_shape=expected_shape,
            grid=source_grid,
            ntrunc=resolved_ntrunc,
            weights=blk_w,
            eff_chunk_size=eff_k,
            missing_policy=missing_policy,
        ),
        num_threads=num_threads,
    )


@overload
def spectral_filter_fused(
    values: xr.DataArray,
    *,
    grid: str | GaussianGrid | None = None,
    ntrunc: int | None = None,
    weights: Any = None,
    filter_kind: str | SpectralFilter | np.ndarray = "truncation",
    cutoff: int | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    selectivity: float = 1.0,
    low_pass_exponent: float = 1.0,
    gaussian_exponent: float = 1.0,
    keep_attrs: bool = True,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
    num_threads: int | None = None,
) -> xr.DataArray: ...


@overload
def spectral_filter_fused(
    values: xr.Dataset,
    *,
    grid: str | GaussianGrid | None = None,
    ntrunc: int | None = None,
    weights: Any = None,
    filter_kind: str | SpectralFilter | np.ndarray = "truncation",
    cutoff: int | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    selectivity: float = 1.0,
    low_pass_exponent: float = 1.0,
    gaussian_exponent: float = 1.0,
    keep_attrs: bool = True,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
    num_threads: int | None = None,
) -> xr.Dataset: ...


@overload
def spectral_filter_fused(
    values: np.ndarray[Any, Any],
    *,
    grid: str | GaussianGrid | None = None,
    ntrunc: int | None = None,
    weights: Any = None,
    filter_kind: str | SpectralFilter | np.ndarray = "truncation",
    cutoff: int | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    selectivity: float = 1.0,
    low_pass_exponent: float = 1.0,
    gaussian_exponent: float = 1.0,
    keep_attrs: bool = True,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
    num_threads: int | None = None,
) -> np.ndarray[Any, Any]: ...


def spectral_filter_fused(
    values,
    *,
    grid=None,
    ntrunc: int | None = None,
    weights=None,
    filter_kind: str | SpectralFilter | np.ndarray = "truncation",
    cutoff: int | None = None,
    axis=-1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy="error",
    selectivity: float = 1.0,
    low_pass_exponent: float = 1.0,
    gaussian_exponent: float = 1.0,
    keep_attrs: bool = True,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
    num_threads: int | None = None,
):
    """Execute a fused single-pass diagonal spectral filter directly on grid values.

    Performs ``FTDIR -> LEDIR -> diagonal spectral weighting -> LEINV -> FTINV``
    inside Rust in bounded chunks with zero intermediate full-3D spectral array
    returned to Python. Preserves ``float32`` / ``float64`` precision.
    """
    return _spectral_filter_fused_impl(
        values,
        grid=grid,
        ntrunc=ntrunc,
        weights=weights,
        filter_kind=filter_kind,
        cutoff=cutoff,
        axis=axis,
        chunk_size=chunk_size,
        missing_policy=missing_policy,
        selectivity=selectivity,
        low_pass_exponent=low_pass_exponent,
        gaussian_exponent=gaussian_exponent,
        keep_attrs=keep_attrs,
        variables=variables,
        skip_non_horizontal=skip_non_horizontal,
        num_threads=num_threads,
        history_method="spectral_filter_fused",
    )


@overload
def generic_spectral_filter(
    values: xr.DataArray,
    *,
    grid: str | GaussianGrid | None = None,
    filter_kind: str | SpectralFilter | np.ndarray = "gaussian",
    ntrunc: int | None = None,
    cutoff: int | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    selectivity: float = 1.0,
    low_pass_exponent: float = 1.0,
    gaussian_exponent: float = 1.0,
    keep_attrs: bool = True,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
    num_threads: int | None = None,
) -> xr.DataArray: ...


@overload
def generic_spectral_filter(
    values: xr.Dataset,
    *,
    grid: str | GaussianGrid | None = None,
    filter_kind: str | SpectralFilter | np.ndarray = "gaussian",
    ntrunc: int | None = None,
    cutoff: int | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    selectivity: float = 1.0,
    low_pass_exponent: float = 1.0,
    gaussian_exponent: float = 1.0,
    keep_attrs: bool = True,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
    num_threads: int | None = None,
) -> xr.Dataset: ...


@overload
def generic_spectral_filter(
    values: np.ndarray[Any, Any],
    *,
    grid: str | GaussianGrid | None = None,
    filter_kind: str | SpectralFilter | np.ndarray = "gaussian",
    ntrunc: int | None = None,
    cutoff: int | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    selectivity: float = 1.0,
    low_pass_exponent: float = 1.0,
    gaussian_exponent: float = 1.0,
    keep_attrs: bool = True,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
    num_threads: int | None = None,
) -> np.ndarray[Any, Any]: ...


def generic_spectral_filter(
    values,
    *,
    grid=None,
    filter_kind: str | SpectralFilter | np.ndarray = "gaussian",
    ntrunc: int | None = None,
    cutoff: int | None = None,
    axis=-1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy="error",
    selectivity: float = 1.0,
    low_pass_exponent: float = 1.0,
    gaussian_exponent: float = 1.0,
    keep_attrs: bool = True,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
    num_threads: int | None = None,
):
    """Apply a FULLPOS-style diagonal spectral filter profile to grid values.

    Uses the single-pass fused Pure-Rust ``spectral_filter_fused`` kernel
    (zero intermediate full-3D spectral array). ``filter_kind`` may be
    ``"gaussian"``, ``"low_pass"``, ``"truncation"``, a prebuilt
    :class:`fullpos.filters.SpectralFilter`, or an explicit 1D profile array.
    """
    return _spectral_filter_fused_impl(
        values,
        grid=grid,
        ntrunc=ntrunc,
        weights=None,
        filter_kind=filter_kind,
        cutoff=cutoff,
        axis=axis,
        chunk_size=chunk_size,
        missing_policy=missing_policy,
        selectivity=selectivity,
        low_pass_exponent=low_pass_exponent,
        gaussian_exponent=gaussian_exponent,
        keep_attrs=keep_attrs,
        variables=variables,
        skip_non_horizontal=skip_non_horizontal,
        num_threads=num_threads,
        history_method="generic_spectral_filter",
    )


def _run_level_specific_outer_batch(
    arr_moved: np.ndarray,
    *,
    outer_shape: tuple[int, ...],
    nlevels: int,
    expected_shape: tuple[int, ...],
    work_dtype: np.dtype[Any],
    source_grid: GaussianGrid,
    resolved_ntrunc: int,
    prof_2d: np.ndarray,
    eff_chunk_size: int,
    missing_policy: str,
    num_threads: int | None,
    orient: RegularGridOrient = _IDENTITY_ORIENT,
) -> np.ndarray:
    n_outer = int(np.prod(outer_shape, dtype=np.int64)) if outer_shape else 1
    caller_shape = orient.caller_shape(expected_shape)
    with scoped_threads(num_threads):
        if n_outer == 1:
            slice_in = (
                arr_moved if not outer_shape else arr_moved[(0,) * len(outer_shape)]
            )
            out_lvl = _fused_diagonal_chunks(
                slice_in,
                lead_shape=(nlevels,),
                horiz_shape=expected_shape,
                grid=source_grid,
                ntrunc=resolved_ntrunc,
                weights=prof_2d,
                eff_chunk_size=eff_chunk_size,
                missing_policy=missing_policy,
                orient=orient,
            )
            return out_lvl.reshape(outer_shape + (nlevels,) + caller_shape)

        out_buf = np.empty((n_outer, nlevels, *caller_shape), dtype=work_dtype)
        for outer_idx in range(n_outer):
            idx_tup = np.unravel_index(outer_idx, outer_shape)
            out_buf[outer_idx] = _fused_diagonal_chunks(
                arr_moved[idx_tup],
                lead_shape=(nlevels,),
                horiz_shape=expected_shape,
                grid=source_grid,
                ntrunc=resolved_ntrunc,
                weights=prof_2d,
                eff_chunk_size=eff_chunk_size,
                missing_policy=missing_policy,
                orient=orient,
            )
        return out_buf.reshape(outer_shape + (nlevels,) + caller_shape)


@overload
def level_specific_spectral_filter(
    values: xr.DataArray,
    *,
    grid: str | GaussianGrid | None = None,
    ntrunc: int | None = None,
    profiles: Any = None,
    cutoffs: Any = None,
    filters: Any = None,
    filter_kind: str = "gaussian",
    selectivity: float | np.ndarray = 1.0,
    low_pass_exponent: float = 1.0,
    gaussian_exponent: float = 1.0,
    level_axis: int | str = 0,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    keep_attrs: bool = True,
    num_threads: int | None = None,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
) -> xr.DataArray: ...


@overload
def level_specific_spectral_filter(
    values: xr.Dataset,
    *,
    grid: str | GaussianGrid | None = None,
    ntrunc: int | None = None,
    profiles: Any = None,
    cutoffs: Any = None,
    filters: Any = None,
    filter_kind: str = "gaussian",
    selectivity: float | np.ndarray = 1.0,
    low_pass_exponent: float = 1.0,
    gaussian_exponent: float = 1.0,
    level_axis: int | str = 0,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    keep_attrs: bool = True,
    num_threads: int | None = None,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
) -> xr.Dataset: ...


@overload
def level_specific_spectral_filter(
    values: np.ndarray[Any, Any],
    *,
    grid: str | GaussianGrid | None = None,
    ntrunc: int | None = None,
    profiles: Any = None,
    cutoffs: Any = None,
    filters: Any = None,
    filter_kind: str = "gaussian",
    selectivity: float | np.ndarray = 1.0,
    low_pass_exponent: float = 1.0,
    gaussian_exponent: float = 1.0,
    level_axis: int | str = 0,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    keep_attrs: bool = True,
    num_threads: int | None = None,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
) -> np.ndarray[Any, Any]: ...


def level_specific_spectral_filter(
    values,
    *,
    grid=None,
    ntrunc: int | None = None,
    profiles=None,
    cutoffs=None,
    filters=None,
    filter_kind: str = "gaussian",
    selectivity: float | np.ndarray = 1.0,
    low_pass_exponent: float = 1.0,
    gaussian_exponent: float = 1.0,
    level_axis: int | str = 0,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    keep_attrs: bool = True,
    num_threads: int | None = None,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
):
    """Apply per-level diagonal spectral filters across a multi-level field in ONE fused Rust pass.

    Provide exactly one of:
    - ``profiles``: 2D array of shape ``(nlevels, ntrunc + 1)``
    - ``cutoffs``: sequence of length ``nlevels`` (entries may be ``int`` or ``None`` for no damping)
    - ``filters``: sequence of length ``nlevels`` of :class:`SpectralFilter` or 1D profile arrays

    Supports NumPy arrays (with arbitrary outer leading dimensions such as
    ``(time, level, lat, lon)``), ``xarray.DataArray``, and ``xarray.Dataset`` objects.
    """
    provided = sum(x is not None for x in (profiles, cutoffs, filters))
    if provided != 1:
        raise ValueError("provide exactly one of profiles, cutoffs, or filters")

    if is_dataset(values):
        explicit_grid = _ensure_grid(grid) if grid is not None else None
        ds_source_grid = _infer_dataset_source_grid_fallback(
            values, explicit_grid, parse_fn=_ensure_grid
        )

        def _transform_lvl_var(_name: str, data_array: xr.DataArray) -> xr.DataArray:
            eff_grid = _effective_dataset_var_source_grid(
                data_array, explicit_grid, ds_source_grid
            )
            resolved_grid = (
                eff_grid
                if eff_grid is not None
                else _ensure_grid(resolve_source_grid(data_array, None))
            )
            return level_specific_spectral_filter(
                data_array,
                grid=resolved_grid,
                ntrunc=ntrunc,
                profiles=profiles,
                cutoffs=cutoffs,
                filters=filters,
                filter_kind=filter_kind,
                selectivity=selectivity,
                low_pass_exponent=low_pass_exponent,
                gaussian_exponent=gaussian_exponent,
                level_axis=level_axis,
                axis=axis,
                chunk_size=chunk_size,
                missing_policy=missing_policy,
                keep_attrs=keep_attrs,
                num_threads=num_threads,
            )

        return dispatch_dataset_variables(
            values,
            transform_var=_transform_lvl_var,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            keep_unselected=True,
            should_transform=lambda _name, da: _can_filter_dataset_var(
                da, explicit_grid, ds_source_grid
            ),
            skip_error_types=(),
            keep_attrs=keep_attrs,
            history_entry=lambda sel: format_regrid_history(
                source_grid=grid or "inferred",
                target_grid=grid or "inferred",
                method="level_specific_spectral_filter",
                ntrunc=ntrunc,
                chunk_size=chunk_size,
                variables=sel,
            ),
        )

    if is_dataarray(values):
        resolved_grid = _ensure_grid(resolve_source_grid(values, grid))
        horizontal_dims, _ = _extract_da_horiz_dims(values, resolved_grid)
        if isinstance(level_axis, str):
            if level_axis not in values.dims:
                raise ValueError(
                    f"level_axis {level_axis!r} not found in dims {values.dims}"
                )
            level_dim = level_axis
        else:
            lvl_idx = int(level_axis)
            if lvl_idx < 0:
                lvl_idx += values.ndim
            if lvl_idx < 0 or lvl_idx >= values.ndim:
                raise ValueError("level_axis is out of bounds")
            level_dim = str(values.dims[lvl_idx])
        if level_dim in horizontal_dims:
            raise ValueError("level_axis must not overlap horizontal dimensions")

        other_dims = [
            d for d in values.dims if d != level_dim and d not in horizontal_dims
        ]
        target_dims = (*other_dims, level_dim, *horizontal_dims)
        transposed = (
            values if values.dims == target_dims else values.transpose(*target_dims)
        )
        orient = _resolve_regular_grid_orient(
            transposed, horizontal_dims, resolved_grid
        )
        lvl_pos = len(other_dims)
        horiz_axis: int | tuple[int, ...] = -1 if resolved_grid.is_reduced else (-2, -1)
        filtered = _level_specific_spectral_filter_array(
            transposed.data,
            grid=resolved_grid,
            ntrunc=ntrunc,
            profiles=profiles,
            cutoffs=cutoffs,
            filters=filters,
            filter_kind=filter_kind,
            selectivity=selectivity,
            low_pass_exponent=low_pass_exponent,
            gaussian_exponent=gaussian_exponent,
            level_axis=lvl_pos,
            axis=horiz_axis,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
            num_threads=num_threads,
            orient=orient,
        )
        xr = import_xarray()
        out_da = xr.DataArray(
            filtered,
            dims=transposed.dims,
            coords=transposed.coords,
            name=values.name,
            attrs=dict(values.attrs) if keep_attrs else {},
        )
        if out_da.dims != values.dims:
            out_da = out_da.transpose(*values.dims)
        if keep_attrs:
            out_da.attrs = append_history(
                out_da.attrs,
                format_regrid_history(
                    source_grid=resolved_grid,
                    target_grid=resolved_grid,
                    method="level_specific_spectral_filter",
                    ntrunc=ntrunc,
                    chunk_size=chunk_size,
                ),
            )
        return out_da

    return _level_specific_spectral_filter_array(
        values,
        grid=grid,
        ntrunc=ntrunc,
        profiles=profiles,
        cutoffs=cutoffs,
        filters=filters,
        filter_kind=filter_kind,
        selectivity=selectivity,
        low_pass_exponent=low_pass_exponent,
        gaussian_exponent=gaussian_exponent,
        level_axis=level_axis,
        axis=axis,
        chunk_size=chunk_size,
        missing_policy=missing_policy,
        num_threads=num_threads,
        orient=_IDENTITY_ORIENT,
    )


def _level_specific_spectral_filter_array(
    values: Any,
    *,
    grid: Any,
    ntrunc: int | None,
    profiles: Any,
    cutoffs: Any,
    filters: Any,
    filter_kind: str,
    selectivity: float | np.ndarray,
    low_pass_exponent: float,
    gaussian_exponent: float,
    level_axis: int | str,
    axis: int | tuple[int, ...],
    chunk_size: int | Literal["auto"] | None,
    missing_policy: str,
    num_threads: int | None,
    orient: RegularGridOrient = _IDENTITY_ORIENT,
) -> Any:
    if grid is None:
        raise ValueError("grid is required when filtering NumPy arrays")
    source_grid = _ensure_grid(grid)
    expected_shape = _horizontal_shape(source_grid)
    caller_shape = orient.caller_shape(expected_shape)
    is_dask = is_dask_array(values)
    h_axes = (
        _lazy_resolve_axes(values.ndim, values.shape, caller_shape, axis)
        if is_dask
        else _resolve_horizontal_axes(np.asarray(values), caller_shape, axis)
    )

    if isinstance(level_axis, str):
        raise ValueError(
            "string level_axis is only supported for xarray.DataArray inputs"
        )
    lvl_ax = int(level_axis)
    if lvl_ax < 0:
        lvl_ax += values.ndim
    if lvl_ax < 0 or lvl_ax >= values.ndim:
        raise ValueError("level_axis is out of bounds")
    if lvl_ax in h_axes:
        raise ValueError("level_axis must not overlap horizontal dimensions")

    nlevels = values.shape[lvl_ax]
    if nlevels <= 0:
        raise ValueError("cannot filter an empty level dimension")

    # Resolve 2D per-level profile table `(nlevels, resolved_ntrunc + 1)`.
    if profiles is not None:
        prof_2d = np.ascontiguousarray(profiles, dtype=np.float64)
        if prof_2d.ndim != 2 or prof_2d.shape[0] != nlevels or prof_2d.shape[1] == 0:
            raise ValueError(
                f"profiles must have shape ({nlevels}, ntrunc + 1), got {prof_2d.shape}"
            )
        resolved_ntrunc = (
            _default_ntrunc(source_grid, prof_2d.shape[1] - 1)
            if ntrunc is None
            else _default_ntrunc(source_grid, ntrunc)
        )
        if prof_2d.shape[1] != resolved_ntrunc + 1:
            raise ValueError(
                f"profiles has {prof_2d.shape[1]} columns, expected {resolved_ntrunc + 1} for T{resolved_ntrunc}"
            )
    elif filters is not None:
        filt_list = list(filters)
        if len(filt_list) != nlevels:
            raise ValueError(
                f"filters must have length {nlevels}, got {len(filt_list)}"
            )
        first = filt_list[0]
        inferred = (
            first.ntrunc
            if isinstance(first, SpectralFilter)
            else np.asarray(first).size - 1
        )
        resolved_ntrunc = (
            _default_ntrunc(source_grid, inferred)
            if ntrunc is None
            else _default_ntrunc(source_grid, ntrunc)
        )
        rows = []
        for idx, item in enumerate(filt_list):
            if isinstance(item, SpectralFilter):
                if item.ntrunc != resolved_ntrunc:
                    raise ValueError(
                        f"filters[{idx}] has truncation T{item.ntrunc}, expected T{resolved_ntrunc}"
                    )
                rows.append(np.asarray(item.profile, dtype=np.float64))
            else:
                row = np.asarray(item, dtype=np.float64)
                if row.ndim != 1 or row.size != resolved_ntrunc + 1:
                    raise ValueError(
                        f"filters[{idx}] must be 1D of length {resolved_ntrunc + 1}, got shape {row.shape}"
                    )
                rows.append(row)
        prof_2d = np.ascontiguousarray(np.stack(rows, axis=0), dtype=np.float64)
    else:
        cutoff_list = list(cutoffs)
        if len(cutoff_list) != nlevels:
            raise ValueError(
                f"cutoffs must have length {nlevels}, got {len(cutoff_list)}"
            )
        resolved_ntrunc = _default_ntrunc(source_grid, ntrunc)
        sel_arr = np.broadcast_to(np.asarray(selectivity, dtype=np.float64), (nlevels,))
        rows = []
        for lev, cut in enumerate(cutoff_list):
            if cut is None:
                rows.append(np.ones(resolved_ntrunc + 1, dtype=np.float64))
            else:
                prof = _build_diagonal_profile(
                    resolved_ntrunc,
                    filter_kind=filter_kind,
                    cutoff=int(cut),
                    selectivity=float(sel_arr[lev]),
                    low_pass_exponent=low_pass_exponent,
                    gaussian_exponent=gaussian_exponent,
                )
                rows.append(
                    np.ones(resolved_ntrunc + 1, dtype=np.float64)
                    if prof is None
                    else prof
                )
        prof_2d = np.ascontiguousarray(np.stack(rows, axis=0), dtype=np.float64)

    other_axes = tuple(i for i in range(values.ndim) if i != lvl_ax and i not in h_axes)
    perm = other_axes + (lvl_ax,) + h_axes
    backend = _import_native_filter_backend()
    pl = _native_pl(source_grid)
    work_dtype = (
        np.dtype(np.float32)
        if np.dtype(values.dtype) == np.float32
        else np.dtype(np.float64)
    )
    eff_chunk_size = _resolve_grid_filter_chunk_size(
        backend,
        grid=source_grid,
        pl=pl,
        ntrunc=resolved_ntrunc,
        nfields=nlevels,
        itemsize=work_dtype.itemsize,
        chunk_size=chunk_size,
        op_name="level_specific_spectral_filter",
    )

    if is_dask:
        import dask.array as dask_da

        moved_d = (
            values
            if perm == tuple(range(values.ndim))
            else dask_da.transpose(values, perm)
        )
        n_tail = 1 + len(expected_shape)

        def _lvl_block(blk: np.ndarray) -> np.ndarray:
            arr_b = np.asarray(blk)
            lead_b = arr_b.shape[: arr_b.ndim - n_tail]
            lvl_b = arr_b.shape[len(lead_b)]
            return _run_level_specific_outer_batch(
                arr_b,
                outer_shape=lead_b,
                nlevels=lvl_b,
                expected_shape=expected_shape,
                work_dtype=work_dtype,
                source_grid=source_grid,
                resolved_ntrunc=resolved_ntrunc,
                prof_2d=prof_2d,
                eff_chunk_size=eff_chunk_size,
                missing_policy=missing_policy,
                num_threads=num_threads,
                orient=orient,
            )

        mapped = _lazy_map_tail(
            moved_d, n_tail=n_tail, block_fn=_lvl_block, out_dtype=work_dtype
        )
        if perm == tuple(range(values.ndim)):
            return mapped
        inv_perm_d = tuple(int(v) for v in np.argsort(perm))
        return dask_da.transpose(mapped, inv_perm_d)

    arr = np.asarray(values)
    if perm == tuple(range(arr.ndim)):
        moved = arr
        inv_perm = None
    else:
        moved = np.transpose(arr, perm)
        inv_perm = tuple(int(v) for v in np.argsort(perm))

    outer_shape = moved.shape[: len(other_axes)]
    # Process each outer batch slice with the shared `(nlevels, ntrunc + 1)` profile table
    # without forcing a full-4D contiguous transpose copy beforehand.
    result = _run_level_specific_outer_batch(
        moved,
        outer_shape=outer_shape,
        nlevels=nlevels,
        expected_shape=expected_shape,
        work_dtype=work_dtype,
        source_grid=source_grid,
        resolved_ntrunc=resolved_ntrunc,
        prof_2d=prof_2d,
        eff_chunk_size=eff_chunk_size,
        missing_policy=missing_policy,
        num_threads=num_threads,
        orient=orient,
    )

    if inv_perm is not None:
        result = np.transpose(result, inv_perm)
    return result


@dataclass(frozen=True, slots=True)
class StretchedSpectralFilter:
    """OpenIFS ``CPFPFILTER`` Schmidt-stretched spectral filter matrix (`RSTRET >= 1.0`).

    Stores per-wavenumber `(nsmax + 1 - m, nsmax + 1 - m)` row-major filter blocks
    ``F^(m) = (C^(m))^T * diag(profile[m..=icmax]) * D^(m)`` packed contiguously
    for zero-copy Pure-Rust ``SPOS`` application in spectral or fused grid space.
    """

    nsmax: int
    icmax: int
    ndgl: int
    rstret: float
    max_deviation: float
    profile: np.ndarray
    packed_matrix: np.ndarray
    block_offsets: np.ndarray
    kind: str = "custom"
    cutoff: int | None = None
    selectivity: float | None = None
    low_pass_exponent: float | None = None
    gaussian_exponent: float | None = None

    @property
    def nspec2(self) -> int:
        """Number of real-valued ECTRANS coefficients for this truncation."""
        return (self.nsmax + 1) * (self.nsmax + 2)

    def block(self, m: int) -> np.ndarray:
        """Return a zero-copy 2D `(nsmax + 1 - m, nsmax + 1 - m)` view of block `F^(m)`."""
        jm = int(m)
        if jm < 0 or jm > self.nsmax:
            raise ValueError(f"zonal wavenumber m must be in 0..={self.nsmax}, got {m}")
        n_deg = self.nsmax + 1 - jm
        start = int(self.block_offsets[jm])
        stop = int(self.block_offsets[jm + 1])
        return self.packed_matrix[start:stop].reshape((n_deg, n_deg))

    def apply_coefficients(
        self,
        coefficients,
        *,
        axis: int = -1,
        chunk_size: int | Literal["auto"] | None = "auto",
        num_threads: int | None = None,
    ) -> np.ndarray:
        """Apply this stretched filter matrix directly to ECTRANS spectral coefficients."""
        return apply_stretched_filter(
            coefficients,
            self,
            axis=axis,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )

    def apply(
        self,
        values,
        *,
        grid,
        axis=-1,
        chunk_size: int | Literal["auto"] | None = "auto",
        missing_policy="error",
        num_threads: int | None = None,
    ) -> np.ndarray:
        """Apply this stretched filter matrix to grid-point values in a single fused Rust pass."""
        return apply_stretched_filter(
            values,
            self,
            grid=grid,
            axis=axis,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
            num_threads=num_threads,
        )

    def to_metadata(self) -> dict:
        """Return serializable metadata describing this stretched spectral filter."""
        return {
            "version": 1,
            "kind": self.kind,
            "nsmax": int(self.nsmax),
            "icmax": int(self.icmax),
            "ndgl": int(self.ndgl),
            "rstret": float(self.rstret),
            "max_deviation": float(self.max_deviation),
            "cutoff": self.cutoff,
            "selectivity": self.selectivity,
            "low_pass_exponent": self.low_pass_exponent,
            "gaussian_exponent": self.gaussian_exponent,
            "layout": "cpfpfilter_row_major_blocks_by_zonal_wavenumber",
        }


def _estimate_stretched_filter_bytes(
    nsmax: int,
    rstret: float,
    kfpcmax: int | None = None,
) -> tuple[int, int]:
    """Return ``(blocks_bytes, peak_bytes)`` for ``build_stretched_filter_matrix`` before allocation."""
    if nsmax < 0 or not math.isfinite(rstret) or rstret < 1.0:
        return (0, 0)
    packed_elems = ((nsmax + 1) * (nsmax + 2) * (2 * nsmax + 3)) // 6
    blocks_bytes = packed_elems * 8
    unit_tol = 100.0 * sys.float_info.epsilon
    if abs(rstret - 1.0) <= unit_tol and (kfpcmax is None or int(kfpcmax) <= nsmax):
        return (blocks_bytes, 2 * blocks_bytes)

    rho = (rstret + 1.0) / (rstret - 1.0) if rstret > 1.0 else 1.0
    if rho > 1.0:
        bernstein_margin = min(
            512,
            max(8, int(math.ceil(14.0 * math.log(10.0) / math.log(rho)))),
        )
    else:
        bernstein_margin = 512
    min_icmax = int(math.ceil(float(nsmax) * rstret))
    icmax = (
        max(int(kfpcmax), min_icmax)
        if kfpcmax is not None
        else min_icmax + bernstein_margin
    )
    cpfp_idgl = 4 * (((icmax + 1) // 2 + 1) // 2)
    min_quad_ndgl = ((icmax + bernstein_margin // 2 + 2 + 3) // 4) * 4
    ndgl = max(4, cpfp_idgl, min_quad_ndgl)
    ndgnh = ndgl // 2
    geo_elems = ndgnh * (nsmax + 1) * max(1, 2 * icmax + 2 - nsmax) // 2
    stret_elems = ndgl * (nsmax + 1) * (nsmax + 2) // 2
    peak_bytes = (geo_elems + stret_elems) * 8 + 2 * blocks_bytes
    return (blocks_bytes, peak_bytes)


def _guard_stretched_filter_budget(
    nsmax: int,
    rstret: float,
    *,
    kfpcmax: int | None = None,
    budget: ResourceBudget | None = None,
) -> tuple[int, int]:
    """Fail fast before ``O(nsmax^3)`` stretched-filter allocation if budget would overflow."""
    blocks_bytes, peak_bytes = _estimate_stretched_filter_bytes(
        nsmax, rstret, kfpcmax=kfpcmax
    )
    if blocks_bytes == 0:
        return (0, 0)
    eff_budget = budget if budget is not None else get_active_resource_budget()
    max_mem_bytes = _resolve_per_worker_budget_bytes(eff_budget)
    if max_mem_bytes is not None and peak_bytes > max_mem_bytes:
        raise MemoryError(
            f"build_stretched_filter_matrix(nsmax={nsmax}, rstret={rstret}) estimated peak "
            f"{peak_bytes / (1024**2):.2f} MiB exceeds configured max_mem budget "
            f"{max_mem_bytes / (1024**2):.2f} MiB"
        )
    try:
        cache_max_bytes = int(get_runtime_config().spectral_cache_max_bytes)
    except Exception:
        cache_max_bytes = 0
    if cache_max_bytes > 0 and blocks_bytes > cache_max_bytes:
        raise MemoryError(
            f"build_stretched_filter_matrix(nsmax={nsmax}, rstret={rstret}) matrix size "
            f"{blocks_bytes / (1024**2):.2f} MiB exceeds spectral_cache_max_bytes "
            f"{cache_max_bytes / (1024**2):.2f} MiB"
        )
    return (blocks_bytes, peak_bytes)


def build_stretched_filter_matrix(
    nsmax: int,
    rstret: float = 1.0,
    *,
    filter_kind: str | SpectralFilter = "gaussian",
    cutoff: int | None = None,
    selectivity: float = 1.0,
    low_pass_exponent: float = 1.0,
    gaussian_exponent: float = 1.0,
    profile=None,
    kfpcmax: int | None = None,
    max_deviation: float | None = None,
    num_threads: int | None = None,
    budget: ResourceBudget | None = None,
) -> StretchedSpectralFilter:
    """Construct an authentic OpenIFS ``CPFPFILTER`` stretched-geometry filter matrix.

    Uses Schmidt conformal latitude stretching (``RSTRET >= 1.0``), ``SUGAW``
    Gaussian quadrature, Belousov Legendre polynomials on both hemispheres, and
    ``faer`` DGEMM with a process-wide bounded LRU cache. Guards against
    explicit ``max_mem`` / ``spectral_cache_max_bytes`` overflow before
    ``O(nsmax^3)`` allocation.
    """
    _guard_stretched_filter_budget(
        int(nsmax),
        float(rstret),
        kfpcmax=None if kfpcmax is None else int(kfpcmax),
        budget=budget,
    )
    backend = _import_native_filter_backend()
    kind_str = "custom"
    profile_arg = profile
    if isinstance(filter_kind, SpectralFilter):
        profile_arg = np.ascontiguousarray(filter_kind.profile, dtype=np.float64)
        kind_str = filter_kind.kind
    else:
        kind_str = str(filter_kind)

    with scoped_threads(num_threads):
        raw = backend.build_stretched_filter_matrix(
            int(nsmax),
            float(rstret),
            profile=None
            if profile_arg is None
            else np.ascontiguousarray(profile_arg, dtype=np.float64),
            filter_kind=kind_str,
            cutoff=None if cutoff is None else int(cutoff),
            selectivity=float(selectivity),
            low_pass_exponent=float(low_pass_exponent),
            gaussian_exponent=float(gaussian_exponent),
            kfpcmax=None if kfpcmax is None else int(kfpcmax),
            max_deviation=None if max_deviation is None else float(max_deviation),
        )
    return StretchedSpectralFilter(
        nsmax=int(raw["nsmax"]),
        icmax=int(raw["icmax"]),
        ndgl=int(raw["ndgl"]),
        rstret=float(raw["rstret"]),
        max_deviation=float(raw["max_deviation"]),
        profile=np.asarray(raw["profile"], dtype=np.float64),
        packed_matrix=np.asarray(raw["packed_matrix"], dtype=np.float64),
        block_offsets=np.asarray(raw["block_offsets"], dtype=np.int64),
        kind=kind_str if profile_arg is None else "custom",
        cutoff=None if cutoff is None else int(cutoff),
        selectivity=float(selectivity),
        low_pass_exponent=float(low_pass_exponent),
        gaussian_exponent=float(gaussian_exponent),
    )


def _resolve_spectral_axis(ndim: int, axis: int | tuple[int, ...]) -> int:
    if ndim == 0:
        raise ValueError("coefficients must have at least one dimension")
    if isinstance(axis, tuple):
        raise ValueError("spectral axis must be an integer")
    coeff_axis = int(axis) + ndim if int(axis) < 0 else int(axis)
    if coeff_axis < 0 or coeff_axis >= ndim:
        raise ValueError("axis is out of bounds")
    return coeff_axis


def _unpack_stretched_filter_matrix(
    filter_matrix: StretchedSpectralFilter | dict,
) -> tuple[np.ndarray, int]:
    if isinstance(filter_matrix, StretchedSpectralFilter):
        return filter_matrix.packed_matrix, filter_matrix.nsmax
    if isinstance(filter_matrix, dict):
        return np.ascontiguousarray(
            filter_matrix["packed_matrix"], dtype=np.float64
        ), int(filter_matrix["nsmax"])
    raise TypeError("filter_matrix must be a StretchedSpectralFilter or dict")


def _format_stretched_spectral_history(
    *,
    nsmax: int | None,
    rstret: float | None,
    filter_matrix: StretchedSpectralFilter | dict | None,
) -> str:
    parts = ["fullpos apply_stretched_filter"]
    resolved_nsmax = nsmax
    resolved_rstret = rstret
    if isinstance(filter_matrix, StretchedSpectralFilter):
        if resolved_nsmax is None:
            resolved_nsmax = int(filter_matrix.nsmax)
        if resolved_rstret is None:
            resolved_rstret = float(filter_matrix.rstret)
    elif isinstance(filter_matrix, dict):
        if resolved_nsmax is None and "nsmax" in filter_matrix:
            resolved_nsmax = int(filter_matrix["nsmax"])
        if resolved_rstret is None and "rstret" in filter_matrix:
            resolved_rstret = float(filter_matrix["rstret"])
    if resolved_nsmax is not None:
        parts.append(f"nsmax={int(resolved_nsmax)}")
    if resolved_rstret is not None:
        parts.append(f"rstret={float(resolved_rstret):g}")
    return " ".join(parts)


def _prepare_stretched_grid_kernel(
    backend: Any,
    source_grid: GaussianGrid,
    *,
    filter_matrix: StretchedSpectralFilter | dict | None,
    nsmax: int | None,
    rstret: float | None,
    filter_kind: str | SpectralFilter,
    cutoff: int | None,
    selectivity: float,
    low_pass_exponent: float,
    gaussian_exponent: float,
    profile: Any,
    kfpcmax: int | None,
    max_deviation: float | None,
) -> tuple[int, int, Any]:
    pl = _native_pl(source_grid)
    if filter_matrix is not None:
        packed_g, mat_nsmax_g = _unpack_stretched_filter_matrix(filter_matrix)
        resolved_nsmax_g = _default_ntrunc(source_grid, mat_nsmax_g)
        extra_bytes = int(packed_g.nbytes)

        def _stretched_kernel(chunk_in: np.ndarray, _s: int, _e: int) -> np.ndarray:
            return backend.apply_stretched_filter_grid(
                chunk_in, pl, int(resolved_nsmax_g), packed_g
            )

        return resolved_nsmax_g, extra_bytes, _stretched_kernel

    if rstret is None:
        raise ValueError("filter_matrix or rstret must be provided")
    resolved_nsmax_g = _default_ntrunc(source_grid, nsmax)
    extra_bytes, _ = _guard_stretched_filter_budget(
        resolved_nsmax_g,
        float(rstret),
        kfpcmax=None if kfpcmax is None else int(kfpcmax),
    )
    profile_arg = profile
    if isinstance(filter_kind, SpectralFilter):
        profile_arg = np.ascontiguousarray(filter_kind.profile, dtype=np.float64)
        kind_str = filter_kind.kind
    else:
        kind_str = str(filter_kind)
    profile_c = (
        None
        if profile_arg is None
        else np.ascontiguousarray(profile_arg, dtype=np.float64)
    )

    def _stretched_kernel_inline(chunk_in: np.ndarray, _s: int, _e: int) -> np.ndarray:
        return backend.stretched_filter_fused(
            chunk_in,
            pl,
            int(resolved_nsmax_g),
            float(rstret),
            profile=profile_c,
            filter_kind=kind_str,
            cutoff=None if cutoff is None else int(cutoff),
            selectivity=float(selectivity),
            low_pass_exponent=float(low_pass_exponent),
            gaussian_exponent=float(gaussian_exponent),
            kfpcmax=None if kfpcmax is None else int(kfpcmax),
            max_deviation=None if max_deviation is None else float(max_deviation),
        )

    return resolved_nsmax_g, extra_bytes, _stretched_kernel_inline


@overload
def apply_stretched_filter(
    values: xr.DataArray,
    filter_matrix: StretchedSpectralFilter | dict | None = None,
    *,
    grid: str | GaussianGrid | None = None,
    nsmax: int | None = None,
    rstret: float | None = None,
    filter_kind: str | SpectralFilter = "gaussian",
    cutoff: int | None = None,
    selectivity: float = 1.0,
    low_pass_exponent: float = 1.0,
    gaussian_exponent: float = 1.0,
    profile: Any = None,
    kfpcmax: int | None = None,
    max_deviation: float | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    keep_attrs: bool = True,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
    num_threads: int | None = None,
) -> xr.DataArray: ...


@overload
def apply_stretched_filter(
    values: xr.Dataset,
    filter_matrix: StretchedSpectralFilter | dict | None = None,
    *,
    grid: str | GaussianGrid | None = None,
    nsmax: int | None = None,
    rstret: float | None = None,
    filter_kind: str | SpectralFilter = "gaussian",
    cutoff: int | None = None,
    selectivity: float = 1.0,
    low_pass_exponent: float = 1.0,
    gaussian_exponent: float = 1.0,
    profile: Any = None,
    kfpcmax: int | None = None,
    max_deviation: float | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    keep_attrs: bool = True,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
    num_threads: int | None = None,
) -> xr.Dataset: ...


@overload
def apply_stretched_filter(
    values: np.ndarray[Any, Any],
    filter_matrix: StretchedSpectralFilter | dict | None = None,
    *,
    grid: str | GaussianGrid | None = None,
    nsmax: int | None = None,
    rstret: float | None = None,
    filter_kind: str | SpectralFilter = "gaussian",
    cutoff: int | None = None,
    selectivity: float = 1.0,
    low_pass_exponent: float = 1.0,
    gaussian_exponent: float = 1.0,
    profile: Any = None,
    kfpcmax: int | None = None,
    max_deviation: float | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    keep_attrs: bool = True,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
    num_threads: int | None = None,
) -> np.ndarray[Any, Any]: ...


def apply_stretched_filter(
    values,
    filter_matrix: StretchedSpectralFilter | dict | None = None,
    *,
    grid=None,
    nsmax: int | None = None,
    rstret: float | None = None,
    filter_kind: str | SpectralFilter = "gaussian",
    cutoff: int | None = None,
    selectivity: float = 1.0,
    low_pass_exponent: float = 1.0,
    gaussian_exponent: float = 1.0,
    profile=None,
    kfpcmax: int | None = None,
    max_deviation: float | None = None,
    axis=-1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    keep_attrs: bool = True,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
    num_threads: int | None = None,
):
    """Apply a Schmidt-stretched spectral filter in spectral space or fused grid space.

    - When ``grid is None`` (and an ``xarray.DataArray`` carries no GRIB Gaussian grid
      metadata): ``values`` is interpreted as ECTRANS spectral coefficients along
      ``axis`` and multiplied per zonal wavenumber via ``SPOS``.
    - When ``grid`` is provided (or inferred from ``xarray.DataArray`` GRIB attributes):
      executes fused single-pass ``grid -> F^(m) -> grid`` inside Rust with bounded
      Fourier scratch and zero full-3D spectral allocation.
    """
    if is_dataset(values):
        explicit_grid = _ensure_grid(grid) if grid is not None else None
        ds_source_grid = _infer_dataset_source_grid_fallback(
            values, explicit_grid, parse_fn=_ensure_grid
        )
        expected_spec_nsmax = (
            _unpack_stretched_filter_matrix(filter_matrix)[1]
            if filter_matrix is not None
            else nsmax
        )

        def _transform_stretched_var(
            _name: str, data_array: xr.DataArray
        ) -> xr.DataArray:
            eff_grid = _effective_dataset_var_source_grid(
                data_array, explicit_grid, ds_source_grid
            )
            return apply_stretched_filter(
                data_array,
                filter_matrix,
                grid=eff_grid if eff_grid is not None else grid,
                nsmax=nsmax,
                rstret=rstret,
                filter_kind=filter_kind,
                cutoff=cutoff,
                selectivity=selectivity,
                low_pass_exponent=low_pass_exponent,
                gaussian_exponent=gaussian_exponent,
                profile=profile,
                kfpcmax=kfpcmax,
                max_deviation=max_deviation,
                axis=axis,
                chunk_size=chunk_size,
                missing_policy=missing_policy,
                keep_attrs=keep_attrs,
                num_threads=num_threads,
            )

        return dispatch_dataset_variables(
            values,
            transform_var=_transform_stretched_var,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            keep_unselected=True,
            should_transform=lambda _name, da: _can_filter_dataset_var(
                da,
                explicit_grid,
                ds_source_grid,
                allow_spectral_coeffs=True,
                axis=axis,
                ntrunc=expected_spec_nsmax,
            ),
            skip_error_types=(),
            keep_attrs=keep_attrs,
            history_entry=lambda sel: (
                format_regrid_history(
                    source_grid=grid or ds_source_grid or "inferred",
                    target_grid=grid or ds_source_grid or "inferred",
                    method="apply_stretched_filter",
                    ntrunc=expected_spec_nsmax,
                    chunk_size=chunk_size,
                    variables=sel,
                )
                if (grid is not None or ds_source_grid is not None)
                else _format_stretched_spectral_history(
                    nsmax=expected_spec_nsmax,
                    rstret=rstret,
                    filter_matrix=filter_matrix,
                )
            ),
        )

    if is_dataarray(values):
        resolved_grid = _try_infer_dataarray_grid(values, grid)
        if resolved_grid is not None:
            backend = _import_native_filter_backend()
            expected_shape = _horizontal_shape(resolved_grid)
            resolved_nsmax_g, extra_bytes, stretched_kernel = (
                _prepare_stretched_grid_kernel(
                    backend,
                    resolved_grid,
                    filter_matrix=filter_matrix,
                    nsmax=nsmax,
                    rstret=rstret,
                    filter_kind=filter_kind,
                    cutoff=cutoff,
                    selectivity=selectivity,
                    low_pass_exponent=low_pass_exponent,
                    gaussian_exponent=gaussian_exponent,
                    profile=profile,
                    kfpcmax=kfpcmax,
                    max_deviation=max_deviation,
                )
            )
            return _filter_data_array_gaussian(
                values,
                grid=resolved_grid,
                ntrunc=resolved_nsmax_g,
                chunk_fn=lambda arr_m, lead_s, eff_k, orient=_IDENTITY_ORIENT: (
                    _run_fused_grid_slabs(
                        arr_m,
                        lead_shape=lead_s,
                        horiz_shape=expected_shape,
                        grid=resolved_grid,
                        eff_chunk_size=eff_k,
                        missing_policy=missing_policy,
                        kernel_fn=stretched_kernel,
                        orient=orient,
                    )
                ),
                chunk_size=chunk_size,
                keep_attrs=keep_attrs,
                history_method="apply_stretched_filter",
                num_threads=num_threads,
                extra_fixed_bytes=extra_bytes,
            )

        filtered = apply_stretched_filter(
            values.data,
            filter_matrix,
            grid=None,
            nsmax=nsmax,
            rstret=rstret,
            filter_kind=filter_kind,
            cutoff=cutoff,
            selectivity=selectivity,
            low_pass_exponent=low_pass_exponent,
            gaussian_exponent=gaussian_exponent,
            profile=profile,
            kfpcmax=kfpcmax,
            max_deviation=max_deviation,
            axis=axis,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
            num_threads=num_threads,
        )
        return _wrap_da_same_dims(
            values,
            filtered,
            keep_attrs=keep_attrs,
            history_msg=_format_stretched_spectral_history(
                nsmax=nsmax,
                rstret=rstret,
                filter_matrix=filter_matrix,
            ),
        )

    backend = _import_native_filter_backend()

    if grid is None:
        # Spectral-space application (`SPOS`).
        coeff_axis = _resolve_spectral_axis(values.ndim, axis)
        nspec2 = values.shape[coeff_axis]
        inferred_nsmax = infer_ntrunc_from_nspec2(nspec2)

        if filter_matrix is None:
            if rstret is None:
                raise ValueError("filter_matrix or rstret must be provided")
            resolved_nsmax = inferred_nsmax if nsmax is None else int(nsmax)
            filt = build_stretched_filter_matrix(
                resolved_nsmax,
                rstret,
                filter_kind=filter_kind,
                cutoff=cutoff,
                selectivity=selectivity,
                low_pass_exponent=low_pass_exponent,
                gaussian_exponent=gaussian_exponent,
                profile=profile,
                kfpcmax=kfpcmax,
                max_deviation=max_deviation,
                num_threads=num_threads,
            )
            packed, mat_nsmax = filt.packed_matrix, filt.nsmax
        else:
            packed, mat_nsmax = _unpack_stretched_filter_matrix(filter_matrix)

        if mat_nsmax != inferred_nsmax:
            raise ValueError(
                f"stretched filter is T{mat_nsmax}, but coefficients are T{inferred_nsmax}"
            )

        return _filter_spectral_coeffs_array(
            values,
            ntrunc=mat_nsmax,
            axis=coeff_axis,
            run_kernel=lambda _trunc: (
                lambda arr_in: backend.apply_stretched_filter_spectral(
                    arr_in, int(mat_nsmax), packed
                )
            ),
            chunk_size=chunk_size,
            num_threads=num_threads,
            op_name="apply_stretched_filter_spectral",
            fixed_table_bytes=int(packed.nbytes),
        )

    # Fused grid-space application (`grid -> F^(m) -> grid`).
    source_grid = _ensure_grid(grid)
    expected_shape = _horizontal_shape(source_grid)
    resolved_nsmax_g, extra_bytes, stretched_kernel = _prepare_stretched_grid_kernel(
        backend,
        source_grid,
        filter_matrix=filter_matrix,
        nsmax=nsmax,
        rstret=rstret,
        filter_kind=filter_kind,
        cutoff=cutoff,
        selectivity=selectivity,
        low_pass_exponent=low_pass_exponent,
        gaussian_exponent=gaussian_exponent,
        profile=profile,
        kfpcmax=kfpcmax,
        max_deviation=max_deviation,
    )

    return _filter_grid_array(
        values,
        source_grid=source_grid,
        ntrunc=resolved_nsmax_g,
        axis=axis,
        chunk_size=chunk_size,
        op_name="apply_stretched_filter_grid",
        extra_fixed_bytes=extra_bytes,
        chunk_fn=lambda arr_m, lead_s, eff_k: _run_fused_grid_slabs(
            arr_m,
            lead_shape=lead_s,
            horiz_shape=expected_shape,
            grid=source_grid,
            eff_chunk_size=eff_k,
            missing_policy=missing_policy,
            kernel_fn=stretched_kernel,
        ),
        num_threads=num_threads,
    )


def filter_spectral_coefficients(
    coefficients,
    *,
    filter_kind: str = "gaussian",
    ntrunc: int | None = None,
    cutoff: int | None = None,
    axis: int = -1,
    selectivity: float = 1.0,
    low_pass_exponent: float = 1.0,
    gaussian_exponent: float = 1.0,
) -> np.ndarray:
    """Apply a FULLPOS-style profile directly to ECTRANS spectral coefficients."""
    arr = np.asarray(coefficients)
    coeff_axis = _resolve_spectral_axis(arr.ndim, axis)
    nspec2 = arr.shape[coeff_axis]
    resolved_ntrunc = (
        infer_ntrunc_from_nspec2(nspec2) if ntrunc is None else int(ntrunc)
    )
    expected = (resolved_ntrunc + 1) * (resolved_ntrunc + 2)
    if nspec2 != expected:
        raise ValueError(
            f"coefficients have {nspec2} values, but T{resolved_ntrunc} expects {expected}"
        )
    profile = fpfilter_profile(
        resolved_ntrunc,
        kind=filter_kind,
        cutoff=cutoff,
        selectivity=selectivity,
        low_pass_exponent=low_pass_exponent,
        gaussian_exponent=gaussian_exponent,
    )
    weights = expand_profile_to_coefficients(profile)
    shape = [1] * arr.ndim
    shape[coeff_axis] = weights.size
    return arr * weights.reshape(shape)


def _try_infer_dataarray_grid(obj: xr.DataArray, grid) -> GaussianGrid | None:
    if grid is not None:
        return _ensure_grid(grid)
    try:
        return _ensure_grid(resolve_source_grid(obj, None))
    except ValueError:
        return None


def _validate_bandpass_bounds(
    ntrunc: int,
    min_m: int,
    max_m: int,
    min_n: int,
    max_n: int,
) -> tuple[int, int, int, int]:
    lo_m = int(min_m)
    hi_m = int(max_m)
    lo_n = int(min_n)
    hi_n = int(max_n)
    if lo_m < 0 or lo_m > hi_m or hi_m > ntrunc:
        raise ValueError(
            f"bandpass zonal bounds must satisfy 0 <= min_m <= max_m <= {ntrunc}, "
            f"got min_m={min_m}, max_m={max_m}"
        )
    if lo_n < 0 or lo_n > hi_n or hi_n > ntrunc:
        raise ValueError(
            f"bandpass total bounds must satisfy 0 <= min_n <= max_n <= {ntrunc}, "
            f"got min_n={min_n}, max_n={max_n}"
        )
    return lo_m, hi_m, lo_n, hi_n


def _fused_bandpass_chunks(
    arr_moved: np.ndarray,
    *,
    lead_shape: tuple[int, ...],
    horiz_shape: tuple[int, ...],
    grid: GaussianGrid,
    ntrunc: int,
    min_m: int,
    max_m: int,
    min_n: int,
    max_n: int,
    eff_chunk_size: int,
    missing_policy: str,
    orient: RegularGridOrient = _IDENTITY_ORIENT,
) -> np.ndarray:
    """Run fused Rust ``bandpass_filter_fused`` over a grid batch in bounded slabs."""
    global _NATIVE_BANDPASS_FUSED_FN
    fn = _NATIVE_BANDPASS_FUSED_FN
    if fn is None:
        fn = _get_native_filter_fn("bandpass_filter_fused")
        _NATIVE_BANDPASS_FUSED_FN = fn
    pl = _native_pl(grid)
    return _run_fused_grid_slabs(
        arr_moved,
        lead_shape=lead_shape,
        horiz_shape=horiz_shape,
        grid=grid,
        eff_chunk_size=eff_chunk_size,
        missing_policy=missing_policy,
        kernel_fn=lambda chunk_in, _s, _e: fn(
            chunk_in,
            pl,
            int(ntrunc),
            int(min_m),
            int(max_m),
            int(min_n),
            int(max_n),
        ),
        orient=orient,
    )


def _filter_data_array_bandpass(
    obj: xr.DataArray,
    *,
    grid: GaussianGrid,
    ntrunc: int,
    min_m: int,
    max_m: int,
    min_n: int,
    max_n: int,
    chunk_size: int | Literal["auto"] | None,
    missing_policy: str,
    keep_attrs: bool,
    num_threads: int | None = None,
) -> xr.DataArray:
    h_shape = _horizontal_shape(grid)
    return _filter_data_array_gaussian(
        obj,
        grid=grid,
        ntrunc=ntrunc,
        chunk_fn=lambda arr_m, lead_s, eff_k, orient=_IDENTITY_ORIENT: (
            _fused_bandpass_chunks(
                arr_m,
                lead_shape=lead_s,
                horiz_shape=h_shape,
                grid=grid,
                ntrunc=ntrunc,
                min_m=min_m,
                max_m=max_m,
                min_n=min_n,
                max_n=max_n,
                eff_chunk_size=eff_k,
                missing_policy=missing_policy,
                orient=orient,
            )
        ),
        chunk_size=chunk_size,
        keep_attrs=keep_attrs,
        history_method="bandpass_spectral_filter",
        num_threads=num_threads,
    )


def _filter_spectral_coeffs_array(
    values_or_coeffs,
    *,
    ntrunc: int | None,
    axis: int | tuple[int, ...],
    run_kernel,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
    op_name: str = "spectral_filter_coefficients",
    fixed_table_bytes: int = 0,
):
    if is_dataarray(values_or_coeffs):
        values_or_coeffs = values_or_coeffs.data
    coeff_axis = _resolve_spectral_axis(values_or_coeffs.ndim, axis)
    nspec2 = values_or_coeffs.shape[coeff_axis]
    resolved_ntrunc = (
        infer_ntrunc_from_nspec2(nspec2) if ntrunc is None else int(ntrunc)
    )
    expected = (resolved_ntrunc + 1) * (resolved_ntrunc + 2)
    if nspec2 != expected:
        raise ValueError(
            f"coefficients have {nspec2} values, but T{resolved_ntrunc} expects {expected}"
        )
    kernel_fn = run_kernel(resolved_ntrunc)
    lead_shape = tuple(
        s for i, s in enumerate(values_or_coeffs.shape) if i != coeff_axis
    )
    nfields = 1 if not lead_shape else int(np.prod(lead_shape))
    work_dtype = (
        np.dtype(np.float32)
        if np.dtype(values_or_coeffs.dtype) == np.float32
        else np.dtype(np.float64)
    )
    op_profile = OperatorCostProfile(
        name=op_name,
        fixed_table_bytes=max(0, int(fixed_table_bytes)),
        scratch_bytes_per_unit=nspec2 * work_dtype.itemsize,
        optimal_min_batch=16,
        optimal_max_batch=64,
        batch_axis_kind="field",
    )
    eff_chunk_size = resolve_slab_chunk_size(
        max(1, nfields),
        nspec2,
        work_dtype.itemsize,
        n_active_fields=2,
        chunk_size=chunk_size,
        operator=op_profile,
    )
    if nfields <= 1:
        eff_chunk_size = max(1, nfields)

    def _run_coeff_slabs(
        arr_moved: np.ndarray, arr_lead: tuple[int, ...]
    ) -> np.ndarray:
        c_nfields = 1 if not arr_lead else int(np.prod(arr_lead))
        if c_nfields == 0:
            return np.empty(arr_moved.shape, dtype=work_dtype)
        slab_k = c_nfields if c_nfields <= 1 else min(c_nfields, eff_chunk_size)
        if c_nfields <= slab_k:
            if not arr_lead:
                c_in = (
                    arr_moved
                    if (arr_moved.dtype == work_dtype and arr_moved.flags.c_contiguous)
                    else np.ascontiguousarray(arr_moved, dtype=work_dtype)
                )
                out_c = kernel_fn(c_in)
                return np.asarray(out_c, dtype=work_dtype)
            c_in = _slice_batch_contiguous(
                arr_moved, arr_lead, 0, c_nfields, work_dtype, flatten_tail=True
            )
            return np.asarray(kernel_fn(c_in), dtype=work_dtype).reshape(
                arr_lead + (nspec2,)
            )
        out = np.empty(arr_lead + (nspec2,), dtype=work_dtype)
        out_flat = out.reshape((c_nfields, nspec2))
        for start, stop in _chunk_slices(c_nfields, slab_k):
            c_in = _slice_batch_contiguous(
                arr_moved, arr_lead, start, stop, work_dtype, flatten_tail=True
            )
            out_flat[start:stop] = np.asarray(kernel_fn(c_in), dtype=work_dtype)
        return out

    if is_dask_array(values_or_coeffs):
        import dask.array as dask_da

        moved_d = (
            values_or_coeffs
            if coeff_axis == values_or_coeffs.ndim - 1
            else dask_da.moveaxis(values_or_coeffs, coeff_axis, -1)
        )

        def _spec_block(blk: np.ndarray) -> np.ndarray:
            b_arr = np.asarray(blk)
            with scoped_threads(num_threads):
                return _run_coeff_slabs(b_arr, b_arr.shape[:-1])

        mapped = _lazy_map_tail(
            moved_d, n_tail=1, block_fn=_spec_block, out_dtype=work_dtype
        )
        return (
            mapped
            if coeff_axis == values_or_coeffs.ndim - 1
            else dask_da.moveaxis(mapped, -1, coeff_axis)
        )

    arr = np.asarray(values_or_coeffs)
    moved = arr if coeff_axis == arr.ndim - 1 else np.moveaxis(arr, coeff_axis, -1)
    with scoped_threads(num_threads):
        out_moved = _run_coeff_slabs(moved, moved.shape[:-1])
    return (
        out_moved
        if coeff_axis == arr.ndim - 1
        else np.moveaxis(out_moved, -1, coeff_axis)
    )


def _filter_grid_array(
    values_or_coeffs,
    *,
    source_grid: GaussianGrid,
    ntrunc: int,
    axis: int | tuple[int, ...],
    chunk_size: int | Literal["auto"] | None,
    chunk_fn,
    num_threads: int | None,
    op_name: str = "spectral_filter",
    extra_fixed_bytes: int = 0,
    weights: np.ndarray | None = None,
):
    if is_dataarray(values_or_coeffs):
        values_or_coeffs = values_or_coeffs.data
    expected_shape = _horizontal_shape(source_grid)
    is_dask = is_dask_array(values_or_coeffs)
    arr_or_dask = values_or_coeffs if is_dask else np.asarray(values_or_coeffs)
    h_axes = (
        _lazy_resolve_axes(arr_or_dask.ndim, arr_or_dask.shape, expected_shape, axis)
        if is_dask
        else _resolve_horizontal_axes(arr_or_dask, expected_shape, axis)
    )
    lead_shape = tuple(s for i, s in enumerate(arr_or_dask.shape) if i not in h_axes)
    nfields = 1 if not lead_shape else int(np.prod(lead_shape))
    if weights is not None and weights.ndim == 2:
        if nfields == 0:
            raise ValueError("cannot filter an empty field batch")
        if weights.shape[0] not in {1, nfields}:
            raise ValueError(
                f"weights has {weights.shape[0]} profiles, expected 1 or nfield ({nfields})"
            )
    work_dtype = (
        np.dtype(np.float32)
        if np.dtype(arr_or_dask.dtype) == np.float32
        else np.dtype(np.float64)
    )
    if is_dask:
        backend = _import_native_filter_backend()
        pl = _native_pl(source_grid)
        eff_chunk_size = _resolve_grid_filter_chunk_size(
            backend,
            grid=source_grid,
            pl=pl,
            ntrunc=ntrunc,
            nfields=nfields,
            itemsize=work_dtype.itemsize,
            chunk_size=chunk_size,
            op_name=op_name,
            extra_fixed_bytes=extra_fixed_bytes,
        )
        block_fn = _make_lazy_grid_block_fn(
            chunk_fn=chunk_fn,
            eff_chunk_size=eff_chunk_size,
            lead_shape=lead_shape,
            n_horiz=len(expected_shape),
            work_dtype=work_dtype,
            num_threads=num_threads,
            weights=weights,
        )
        return _lazy_map_horizontal(arr_or_dask, expected_shape, axis, block_fn)

    moved, leading_shape, inv_perm = _move_horizontal_to_end(
        arr_or_dask, expected_shape, axis
    )
    mono_chunk_size = _resolve_eager_filter_chunk_size(
        moved,
        grid=source_grid,
        ntrunc=ntrunc,
        nfields=nfields,
        work_dtype=work_dtype,
        chunk_size=chunk_size,
        op_name=op_name,
        extra_fixed_bytes=extra_fixed_bytes,
    )
    with scoped_threads(num_threads):
        result = chunk_fn(moved, leading_shape, mono_chunk_size)
    if inv_perm is not None:
        result = np.transpose(result, inv_perm)
    return result


def _wrap_da_same_dims(
    template: xr.DataArray,
    data: Any,
    *,
    keep_attrs: bool,
    history_msg: str,
) -> xr.DataArray:
    xr = import_xarray()
    attrs = append_history(dict(template.attrs), history_msg) if keep_attrs else {}
    return xr.DataArray(
        data,
        dims=template.dims,
        coords=template.coords,
        name=template.name,
        attrs=attrs,
    )


@overload
def cesaro_summation_filter(
    values_or_coeffs: xr.DataArray,
    *,
    k: float = 2.0,
    tmin: int = 1,
    grid: str | GaussianGrid | None = None,
    ntrunc: int | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    keep_attrs: bool = True,
    num_threads: int | None = None,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
) -> xr.DataArray: ...


@overload
def cesaro_summation_filter(
    values_or_coeffs: xr.Dataset,
    *,
    k: float = 2.0,
    tmin: int = 1,
    grid: str | GaussianGrid | None = None,
    ntrunc: int | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    keep_attrs: bool = True,
    num_threads: int | None = None,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
) -> xr.Dataset: ...


@overload
def cesaro_summation_filter(
    values_or_coeffs: np.ndarray[Any, Any],
    *,
    k: float = 2.0,
    tmin: int = 1,
    grid: str | GaussianGrid | None = None,
    ntrunc: int | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    keep_attrs: bool = True,
    num_threads: int | None = None,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
) -> np.ndarray[Any, Any]: ...


def cesaro_summation_filter(
    values_or_coeffs,
    *,
    k: float = 2.0,
    tmin: int = 1,
    grid=None,
    ntrunc: int | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    keep_attrs: bool = True,
    num_threads: int | None = None,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
):
    """Apply the ECMWF MIR ``CesaroSummationFilter`` in spectral or fused grid-point space.

    Matches ``ecmwf/mir`` ``src/mir/action/filter/CesaroSummationFilter.cc``
    (``filter.sh-cesaro-summation-filter``) verbatim:

    - When ``grid is None`` (and an ``xarray.DataArray`` carries no GRIB Gaussian grid
      metadata): interprets input as ECTRANS spectral coefficients along ``axis`` and
      scales in one GIL-released Rust pass.
    - When ``grid`` is given (or inferred from ``xarray.DataArray`` GRIB attributes):
      executes a single fused ``FTDIR -> LEDIR -> Cesaro weights -> LEINV -> FTINV`` pass
      with zero intermediate full-3D spectral array returned to Python.
    """
    global _NATIVE_CESARO_SPECTRAL_FN

    if is_dataset(values_or_coeffs):
        explicit_grid = _ensure_grid(grid) if grid is not None else None
        ds_source_grid = _infer_dataset_source_grid_fallback(
            values_or_coeffs, explicit_grid, parse_fn=_ensure_grid
        )

        def _transform_cesaro_var(_name: str, data_array: xr.DataArray) -> xr.DataArray:
            eff_grid = _effective_dataset_var_source_grid(
                data_array, explicit_grid, ds_source_grid
            )
            return cesaro_summation_filter(
                data_array,
                k=k,
                tmin=tmin,
                grid=eff_grid if eff_grid is not None else grid,
                ntrunc=ntrunc,
                axis=axis,
                chunk_size=chunk_size,
                missing_policy=missing_policy,
                keep_attrs=keep_attrs,
                num_threads=num_threads,
            )

        return dispatch_dataset_variables(
            values_or_coeffs,
            transform_var=_transform_cesaro_var,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            keep_unselected=True,
            should_transform=lambda _name, da: _can_filter_dataset_var(
                da,
                explicit_grid,
                ds_source_grid,
                allow_spectral_coeffs=True,
                axis=axis,
                ntrunc=ntrunc,
            ),
            skip_error_types=(),
            keep_attrs=keep_attrs,
            history_entry=lambda sel: (
                format_regrid_history(
                    source_grid=grid or ds_source_grid or "inferred",
                    target_grid=grid or ds_source_grid or "inferred",
                    method="cesaro_summation_filter",
                    ntrunc=ntrunc,
                    chunk_size=chunk_size,
                    variables=sel,
                )
                if (grid is not None or ds_source_grid is not None)
                else f"fullpos cesaro_summation_filter k={k:g} tmin={tmin}"
            ),
        )

    if is_dataarray(values_or_coeffs):
        resolved_grid = _try_infer_dataarray_grid(values_or_coeffs, grid)
        if resolved_grid is not None:
            resolved_ntrunc = _default_ntrunc(resolved_grid, ntrunc)
            profile = cesaro_filter_profile(resolved_ntrunc, k=k, tmin=tmin)
            return _filter_data_array_fused(
                values_or_coeffs,
                grid=resolved_grid,
                ntrunc=resolved_ntrunc,
                weights=profile,
                chunk_size=chunk_size,
                missing_policy=missing_policy,
                keep_attrs=keep_attrs,
                history_method="cesaro_summation_filter",
                num_threads=num_threads,
            )
        filtered = cesaro_summation_filter(
            values_or_coeffs.data,
            k=k,
            tmin=tmin,
            grid=None,
            ntrunc=ntrunc,
            axis=axis,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
            num_threads=num_threads,
        )
        return _wrap_da_same_dims(
            values_or_coeffs,
            filtered,
            keep_attrs=keep_attrs,
            history_msg=f"fullpos cesaro_summation_filter k={k:g} tmin={tmin}",
        )

    if grid is None:
        fn = _NATIVE_CESARO_SPECTRAL_FN
        if fn is None:
            fn = _get_native_filter_fn("apply_cesaro_spectral")
            _NATIVE_CESARO_SPECTRAL_FN = fn
        return _filter_spectral_coeffs_array(
            values_or_coeffs,
            ntrunc=ntrunc,
            axis=axis,
            run_kernel=lambda trunc: (
                lambda arr_in: fn(arr_in, int(trunc), float(k), int(tmin))
            ),
            chunk_size=chunk_size,
            num_threads=num_threads,
            op_name="cesaro_summation_filter_spectral",
        )

    source_grid = _ensure_grid(grid)
    resolved_ntrunc = _default_ntrunc(source_grid, ntrunc)
    profile = cesaro_filter_profile(resolved_ntrunc, k=k, tmin=tmin)
    expected_shape = _horizontal_shape(source_grid)
    return _filter_grid_array(
        values_or_coeffs,
        source_grid=source_grid,
        ntrunc=resolved_ntrunc,
        axis=axis,
        chunk_size=chunk_size,
        op_name="cesaro_summation_filter",
        chunk_fn=lambda arr_m, lead_s, eff_k: _fused_diagonal_chunks(
            arr_m,
            lead_shape=lead_s,
            horiz_shape=expected_shape,
            grid=source_grid,
            ntrunc=resolved_ntrunc,
            weights=profile,
            eff_chunk_size=eff_k,
            missing_policy=missing_policy,
        ),
        num_threads=num_threads,
    )


@overload
def bandpass_spectral_filter(
    values_or_coeffs: xr.DataArray,
    *,
    min_m: int = 0,
    max_m: int | None = None,
    min_n: int = 0,
    max_n: int | None = None,
    grid: str | GaussianGrid | None = None,
    ntrunc: int | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    keep_attrs: bool = True,
    num_threads: int | None = None,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
) -> xr.DataArray: ...


@overload
def bandpass_spectral_filter(
    values_or_coeffs: xr.Dataset,
    *,
    min_m: int = 0,
    max_m: int | None = None,
    min_n: int = 0,
    max_n: int | None = None,
    grid: str | GaussianGrid | None = None,
    ntrunc: int | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    keep_attrs: bool = True,
    num_threads: int | None = None,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
) -> xr.Dataset: ...


@overload
def bandpass_spectral_filter(
    values_or_coeffs: np.ndarray[Any, Any],
    *,
    min_m: int = 0,
    max_m: int | None = None,
    min_n: int = 0,
    max_n: int | None = None,
    grid: str | GaussianGrid | None = None,
    ntrunc: int | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    keep_attrs: bool = True,
    num_threads: int | None = None,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
) -> np.ndarray[Any, Any]: ...


def bandpass_spectral_filter(
    values_or_coeffs,
    *,
    min_m: int = 0,
    max_m: int | None = None,
    min_n: int = 0,
    max_n: int | None = None,
    grid=None,
    ntrunc: int | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    keep_attrs: bool = True,
    num_threads: int | None = None,
    variables: Sequence[str] | None = None,
    skip_non_horizontal: bool = True,
):
    """Apply the ECMWF MIR spherical-harmonic ``Bandpass`` filter in spectral or fused grid space.

    Matches ``ecmwf/mir`` ``src/mir/action/filter/Bandpass.cc`` (``filter.sh-bandpass``)
    verbatim: retains modes with ``min_m <= m <= max_m`` and ``min_n <= n <= max_n`` and
    zeroes all others.

    - When ``grid is None`` (and an ``xarray.DataArray`` carries no GRIB Gaussian grid
      metadata): filters ECTRANS spectral coefficients along ``axis`` in one GIL-released pass.
    - When ``grid`` is given (or inferred from ``xarray.DataArray`` GRIB attributes):
      executes a single fused ``FTDIR -> band-restricted LEDIR/LEINV -> sparse FTINV`` pass
      reusing the cached Rust ``SpectralPlan``.
    """
    global _NATIVE_BANDPASS_SPECTRAL_FN

    if is_dataset(values_or_coeffs):
        explicit_grid = _ensure_grid(grid) if grid is not None else None
        ds_source_grid = _infer_dataset_source_grid_fallback(
            values_or_coeffs, explicit_grid, parse_fn=_ensure_grid
        )

        def _transform_bandpass_var(
            _name: str, data_array: xr.DataArray
        ) -> xr.DataArray:
            eff_grid = _effective_dataset_var_source_grid(
                data_array, explicit_grid, ds_source_grid
            )
            return bandpass_spectral_filter(
                data_array,
                min_m=min_m,
                max_m=max_m,
                min_n=min_n,
                max_n=max_n,
                grid=eff_grid if eff_grid is not None else grid,
                ntrunc=ntrunc,
                axis=axis,
                chunk_size=chunk_size,
                missing_policy=missing_policy,
                keep_attrs=keep_attrs,
                num_threads=num_threads,
            )

        return dispatch_dataset_variables(
            values_or_coeffs,
            transform_var=_transform_bandpass_var,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            keep_unselected=True,
            should_transform=lambda _name, da: _can_filter_dataset_var(
                da,
                explicit_grid,
                ds_source_grid,
                allow_spectral_coeffs=True,
                axis=axis,
                ntrunc=ntrunc,
            ),
            skip_error_types=(),
            keep_attrs=keep_attrs,
            history_entry=lambda sel: (
                format_regrid_history(
                    source_grid=grid or ds_source_grid or "inferred",
                    target_grid=grid or ds_source_grid or "inferred",
                    method="bandpass_spectral_filter",
                    ntrunc=ntrunc,
                    chunk_size=chunk_size,
                    variables=sel,
                )
                if (grid is not None or ds_source_grid is not None)
                else f"fullpos bandpass_spectral_filter m={min_m}..{max_m} n={min_n}..{max_n}"
            ),
        )

    if is_dataarray(values_or_coeffs):
        resolved_grid = _try_infer_dataarray_grid(values_or_coeffs, grid)
        if resolved_grid is not None:
            resolved_ntrunc = _default_ntrunc(resolved_grid, ntrunc)
            lo_m, hi_m, lo_n, hi_n = _validate_bandpass_bounds(
                resolved_ntrunc,
                min_m,
                resolved_ntrunc if max_m is None else max_m,
                min_n,
                resolved_ntrunc if max_n is None else max_n,
            )
            return _filter_data_array_bandpass(
                values_or_coeffs,
                grid=resolved_grid,
                ntrunc=resolved_ntrunc,
                min_m=lo_m,
                max_m=hi_m,
                min_n=lo_n,
                max_n=hi_n,
                chunk_size=chunk_size,
                missing_policy=missing_policy,
                keep_attrs=keep_attrs,
                num_threads=num_threads,
            )
        filtered = bandpass_spectral_filter(
            values_or_coeffs.data,
            min_m=min_m,
            max_m=max_m,
            min_n=min_n,
            max_n=max_n,
            grid=None,
            ntrunc=ntrunc,
            axis=axis,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
            num_threads=num_threads,
        )
        return _wrap_da_same_dims(
            values_or_coeffs,
            filtered,
            keep_attrs=keep_attrs,
            history_msg=f"fullpos bandpass_spectral_filter m={min_m}..{max_m} n={min_n}..{max_n}",
        )

    if grid is None:
        fn = _NATIVE_BANDPASS_SPECTRAL_FN
        if fn is None:
            fn = _get_native_filter_fn("apply_bandpass_spectral")
            _NATIVE_BANDPASS_SPECTRAL_FN = fn

        def _make_bp_kernel(trunc: int):
            lo_m, hi_m, lo_n, hi_n = _validate_bandpass_bounds(
                trunc,
                min_m,
                trunc if max_m is None else max_m,
                min_n,
                trunc if max_n is None else max_n,
            )
            return lambda arr_in: fn(arr_in, int(trunc), lo_m, hi_m, lo_n, hi_n)

        return _filter_spectral_coeffs_array(
            values_or_coeffs,
            ntrunc=ntrunc,
            axis=axis,
            run_kernel=_make_bp_kernel,
            chunk_size=chunk_size,
            num_threads=num_threads,
            op_name="bandpass_spectral_filter_spectral",
        )

    source_grid = _ensure_grid(grid)
    resolved_ntrunc = _default_ntrunc(source_grid, ntrunc)
    lo_m, hi_m, lo_n, hi_n = _validate_bandpass_bounds(
        resolved_ntrunc,
        min_m,
        resolved_ntrunc if max_m is None else max_m,
        min_n,
        resolved_ntrunc if max_n is None else max_n,
    )
    expected_shape = _horizontal_shape(source_grid)
    return _filter_grid_array(
        values_or_coeffs,
        source_grid=source_grid,
        ntrunc=resolved_ntrunc,
        axis=axis,
        chunk_size=chunk_size,
        op_name="bandpass_spectral_filter",
        chunk_fn=lambda arr_m, lead_s, eff_k: _fused_bandpass_chunks(
            arr_m,
            lead_shape=lead_s,
            horiz_shape=expected_shape,
            grid=source_grid,
            ntrunc=resolved_ntrunc,
            min_m=lo_m,
            max_m=hi_m,
            min_n=lo_n,
            max_n=hi_n,
            eff_chunk_size=eff_k,
            missing_policy=missing_policy,
        ),
        num_threads=num_threads,
    )
