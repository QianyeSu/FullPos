from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
import math
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from .._grid_utils import _leading_coords
from .._resource_budget import resource_budget, scoped_threads
from .._xarray_compat import import_xarray, is_dask_xarray
from ..grids import GaussianGrid
from ..metadata import (
    append_history,
    format_regrid_history,
    preserve_source_grid_attrs,
    update_target_grid_attrs,
)
from ..spectral import spectral_regrid_chunks
from ._grid_utils import _extract_da_horiz_dims, _target_horiz_coords

if TYPE_CHECKING:
    import xarray as xr


def _lazy_spectral_regrid_block(
    block: np.ndarray,
    *,
    source_grid: GaussianGrid,
    target_grid: GaussianGrid,
    ntrunc: int | None,
    chunk_size: int | Literal["auto"] | None,
    missing_policy: str,
    num_threads: int | None,
    horiz_ndim: int,
    tgt_horiz_shape: tuple[int, ...],
) -> np.ndarray:
    """Execute one Dask chunk through :func:`spectral_regrid_chunks`."""
    leading_shape = block.shape[: block.ndim - horiz_ndim]
    work_dtype = np.float32 if block.dtype == np.float32 else np.float64
    if block.size == 0:
        return np.empty(leading_shape + tgt_horiz_shape, dtype=work_dtype)
    arr = np.asarray(block)
    if not arr.flags.c_contiguous or arr.dtype != work_dtype:
        arr = np.ascontiguousarray(arr, dtype=work_dtype)
    flat = arr.reshape((-1, source_grid.size))
    batched = spectral_regrid_chunks(
        flat,
        source_grid=source_grid,
        target_grid=target_grid,
        ntrunc=ntrunc,
        chunk_size=chunk_size,
        missing_policy=missing_policy,
        num_threads=num_threads,
    )
    return batched.reshape(leading_shape + tgt_horiz_shape)


def _derive_chunk_size_from_mapping(
    obj: xr.DataArray,
    leading_dims: list[str] | tuple[str, ...],
    chunks: Mapping[str, int] | None,
) -> int | None:
    if not chunks or not leading_dims:
        return None
    if not any(d in chunks for d in leading_dims):
        return None
    return max(
        1,
        math.prod(
            min(int(obj.sizes[d]), max(1, int(chunks[d]))) if d in chunks else int(obj.sizes[d])
            for d in leading_dims
        ),
    )


def regrid_data_array(
    obj: xr.DataArray,
    *,
    source_grid: GaussianGrid,
    target_grid: GaussianGrid,
    ntrunc: int | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    chunks: Mapping[str, int] | None = None,
    missing_policy: str = "error",
    keep_attrs: bool = True,
    max_mem: int | float | str | None = None,
    num_threads: int | None = None,
) -> xr.DataArray:
    """Regrid an ``xarray.DataArray`` between supported Gaussian grids."""
    horizontal_dims, leading_dims = _extract_da_horiz_dims(obj, source_grid)
    target_dims = (*leading_dims, *horizontal_dims)
    transposed = obj if obj.dims == target_dims else obj.transpose(*target_dims)
    tgt_horiz_shape: tuple[int, ...] = (
        (target_grid.size,)
        if target_grid.is_reduced
        else (target_grid.nlat, target_grid.work_nlon)
    )

    budget_ctx: Any = resource_budget(max_mem=max_mem) if max_mem is not None else nullcontext()
    with budget_ctx, scoped_threads(num_threads):
        if is_dask_xarray(transposed):
            import dask.array as da_mod

            if chunks:
                valid = {k: v for k, v in chunks.items() if k in transposed.dims}
                if valid:
                    transposed = transposed.chunk(valid)
            horiz_start = len(leading_dims)
            d_in = transposed.data
            rechunk_spec = {
                ax: -1 for ax in range(horiz_start, d_in.ndim) if len(d_in.chunks[ax]) > 1
            }
            if rechunk_spec:
                d_in = d_in.rechunk(rechunk_spec)
            work_dtype = np.float32 if np.dtype(d_in.dtype) == np.float32 else np.float64
            out_chunks = d_in.chunks[:horiz_start] + tuple((int(s),) for s in tgt_horiz_shape)
            stacked: Any = da_mod.map_blocks(
                _lazy_spectral_regrid_block,
                d_in,
                source_grid=source_grid,
                target_grid=target_grid,
                ntrunc=ntrunc,
                chunk_size=chunk_size,
                missing_policy=missing_policy,
                num_threads=num_threads,
                horiz_ndim=len(horizontal_dims),
                tgt_horiz_shape=tgt_horiz_shape,
                dtype=work_dtype,
                chunks=out_chunks,
                drop_axis=list(range(horiz_start, d_in.ndim)),
                new_axis=list(range(horiz_start, horiz_start + len(tgt_horiz_shape))),
            )
        else:
            eff_chunk_size = chunk_size
            if eff_chunk_size == "auto" and chunks is not None:
                derived = _derive_chunk_size_from_mapping(transposed, leading_dims, chunks)
                if derived is not None:
                    eff_chunk_size = derived
            leading_shape = transposed.shape[: len(leading_dims)]
            raw_vals = np.asarray(transposed.data)
            work_dtype = np.float32 if raw_vals.dtype == np.float32 else np.float64
            if not raw_vals.flags.c_contiguous or raw_vals.dtype != work_dtype:
                raw_vals = np.ascontiguousarray(raw_vals, dtype=work_dtype)
            flat = raw_vals.reshape((-1, source_grid.size))
            batched = spectral_regrid_chunks(
                flat,
                source_grid=source_grid,
                target_grid=target_grid,
                ntrunc=ntrunc,
                chunk_size=eff_chunk_size,
                missing_policy=missing_policy,
                num_threads=num_threads,
            )
            stacked = batched.reshape(leading_shape + tgt_horiz_shape)

    tgt_hdims, tgt_hcoords = _target_horiz_coords(target_grid)
    out_dims = tuple(leading_dims) + tgt_hdims
    coords = _leading_coords(obj, leading_dims)
    coords.update(tgt_hcoords)

    xr = import_xarray()
    return xr.DataArray(
        stacked,
        dims=out_dims,
        coords=coords,
        name=obj.name,
        attrs=_output_attrs(
            obj.attrs,
            source_grid,
            target_grid,
            keep_attrs=keep_attrs,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
        ),
    )


def _output_attrs(
    attrs,
    source_grid: GaussianGrid,
    target_grid: GaussianGrid,
    *,
    keep_attrs: bool,
    ntrunc: int | None,
    chunk_size: int | Literal["auto"] | None,
) -> dict:
    if not keep_attrs:
        return {}
    out = dict(attrs)
    out = preserve_source_grid_attrs(out, source_grid)
    out = update_target_grid_attrs(out, target_grid)
    out = append_history(
        out,
        format_regrid_history(
            source_grid=source_grid,
            target_grid=target_grid,
            method="linear",
            ntrunc=ntrunc,
            chunk_size=chunk_size,
        ),
    )
    return out
