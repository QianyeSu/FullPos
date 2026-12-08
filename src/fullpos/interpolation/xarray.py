from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .._xarray_compat import import_xarray

from .._grid_utils import (
    _find_packed_dim,
    _leading_coords,
    _packed_latitudes,
    _packed_longitudes,
)
from ..grids import (
    GaussianGrid,
    gaussian_latitudes,
    regular_longitudes,
)
from ..metadata import (
    append_history,
    format_regrid_history,
    preserve_source_grid_attrs,
    update_target_grid_attrs,
)
from ..spectral import spectral_regrid_chunks

if TYPE_CHECKING:
    import xarray as xr


def regrid_data_array(
    obj: xr.DataArray,
    *,
    source_grid: GaussianGrid,
    target_grid: GaussianGrid,
    ntrunc: int | None = None,
    chunk_size: int | None = 64,
    missing_policy: str = "error",
    keep_attrs: bool = True,
) -> xr.DataArray:
    """Regrid an ``xarray.DataArray`` between supported Gaussian grids."""
    if source_grid.is_reduced:
        horizontal_dims: tuple[str, ...] = (_find_packed_dim(obj, source_grid),)
        leading_dims = [str(dim) for dim in obj.dims if dim != horizontal_dims[0]]
    else:
        leading_dims = [str(dim) for dim in obj.dims if dim not in {"latitude", "longitude"}]
        if "latitude" not in obj.dims or "longitude" not in obj.dims:
            raise ValueError("regular Gaussian input must have latitude and longitude dims")
        horizontal_dims = ("latitude", "longitude")

    target_dims = (*leading_dims, *horizontal_dims)
    transposed = obj if obj.dims == target_dims else obj.transpose(*target_dims)
    leading_shape = transposed.shape[: len(leading_dims)]
    raw_vals = np.asarray(transposed.values)
    if not raw_vals.flags.c_contiguous:
        work_dtype = np.float32 if raw_vals.dtype == np.float32 else np.float64
        raw_vals = np.ascontiguousarray(raw_vals, dtype=work_dtype)
    flat = raw_vals.reshape((-1, source_grid.size))
    batched = spectral_regrid_chunks(
        flat,
        source_grid=source_grid,
        target_grid=target_grid,
        ntrunc=ntrunc,
        chunk_size=chunk_size,
        missing_policy=missing_policy,
    )

    if target_grid.is_reduced:
        stacked = batched.reshape(leading_shape + (target_grid.size,))
    else:
        stacked = batched.reshape(leading_shape + (target_grid.nlat, target_grid.work_nlon))

    if target_grid.is_reduced:
        out_dims = tuple(leading_dims) + ("values",)
        coords = _leading_coords(obj, leading_dims)
        coords["values"] = np.arange(target_grid.size)
        coords["latitude"] = ("values", _packed_latitudes(target_grid))
        coords["longitude"] = ("values", _packed_longitudes(target_grid))
    else:
        out_dims = tuple(leading_dims) + ("latitude", "longitude")
        coords = _leading_coords(obj, leading_dims)
        coords["latitude"] = gaussian_latitudes(target_grid.nlat)
        coords["longitude"] = regular_longitudes(target_grid.work_nlon)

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


def _horizontal_dims(obj: xr.DataArray, grid: GaussianGrid) -> tuple[str, ...]:
    if grid.is_reduced:
        return (_find_packed_dim(obj, grid),)
    return ("latitude", "longitude")


def _output_attrs(
    attrs,
    source_grid: GaussianGrid,
    target_grid: GaussianGrid,
    *,
    keep_attrs: bool,
    ntrunc: int | None,
    chunk_size: int | None,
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
