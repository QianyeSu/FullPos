from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .._grid_utils import (
    _horizontal_shape,
    _move_horizontal_from_end,
    _move_horizontal_to_end,
    _packed_latitudes,
    _packed_longitudes,
)
from ..grids import (
    GaussianGrid,
    gaussian_latitudes,
    parse_grid,
    regular_longitudes,
)
from ..metadata import resolve_source_grid, resolve_target_grid
from ..spectral import spectral_regrid_chunks
from ..surface import masked_regrid_data_array, masked_regrid_values

if TYPE_CHECKING:
    import xarray as xr


DEFAULT_CHUNK_SIZE = 64
_USE_INSTANCE_CHUNK_SIZE = object()


class Regridder:
    """Reusable interpolation object for one source/target Gaussian grid pair.

    The object stores parsed grid metadata and backend options so repeated
    calls over many fields avoid rebuilding user-facing configuration.
    """

    def __init__(
        self,
        source_grid: str | GaussianGrid,
        target_grid: str | GaussianGrid,
        *,
        ntrunc: int | None = None,
        chunk_size: int | None = DEFAULT_CHUNK_SIZE,
        missing_policy: str = "error",
        method: str = "linear",
        missing_value=None,
    ) -> None:
        """Create a regridder for a fixed source and target grid."""
        self.source_grid = _ensure_grid(source_grid)
        self.target_grid = _ensure_grid(target_grid)
        self.ntrunc = ntrunc
        self.chunk_size = chunk_size
        self.missing_policy = missing_policy
        self.method = _normalize_method(method)
        self.missing_value = missing_value

    @classmethod
    def from_dataarray(
        cls,
        obj: xr.DataArray,
        *,
        target_grid: str | GaussianGrid,
        source_grid: str | GaussianGrid | None = None,
        ntrunc: int | None = None,
        chunk_size: int | None = DEFAULT_CHUNK_SIZE,
        missing_policy: str = "error",
        method: str = "linear",
        missing_value=None,
    ) -> Regridder:
        """Build a regridder by inferring the source grid from a DataArray."""
        return cls(
            resolve_source_grid(obj, source_grid),
            resolve_target_grid(obj, target_grid),
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
            method=method,
            missing_value=missing_value,
        )

    @classmethod
    def from_dataset(
        cls,
        obj: xr.Dataset,
        *,
        target_grid: str | GaussianGrid,
        source_grid: str | GaussianGrid | None = None,
        ntrunc: int | None = None,
        chunk_size: int | None = DEFAULT_CHUNK_SIZE,
        missing_policy: str = "error",
        method: str = "linear",
        missing_value=None,
    ) -> Regridder:
        """Build a regridder by inferring the source grid from a Dataset."""
        return cls(
            resolve_source_grid(obj, source_grid),
            resolve_target_grid(obj, target_grid),
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
            method=method,
            missing_value=missing_value,
        )

    @property
    def source_shape(self) -> tuple[int, ...]:
        """Horizontal input shape expected by :meth:`regrid_values`."""
        return _horizontal_shape(self.source_grid)

    @property
    def target_shape(self) -> tuple[int, ...]:
        """Horizontal output shape produced by this regridder."""
        return _horizontal_shape(self.target_grid)

    @property
    def source_dims(self) -> tuple[str, ...]:
        """Canonical horizontal dimension names for the source grid."""
        return _horizontal_dims(self.source_grid)

    @property
    def target_dims(self) -> tuple[str, ...]:
        """Canonical horizontal dimension names for the target grid."""
        return _horizontal_dims(self.target_grid)

    @property
    def target_coords(self) -> dict:
        """Coordinate arrays suitable for constructing target xarray objects."""
        if self.target_grid.is_reduced:
            return {
                "values": np.arange(self.target_grid.size),
                "latitude": ("values", _packed_latitudes(self.target_grid)),
                "longitude": ("values", _packed_longitudes(self.target_grid)),
            }
        return {
            "latitude": gaussian_latitudes(self.target_grid.nlat),
            "longitude": regular_longitudes(self.target_grid.work_nlon),
        }

    @property
    def info(self) -> dict:
        """Return a serializable summary of grids and backend options."""
        return {
            "source_grid": self.source_grid.name,
            "target_grid": self.target_grid.name,
            "method": self.method,
            "source_shape": self.source_shape,
            "target_shape": self.target_shape,
            "source_size": self.source_grid.size,
            "target_size": self.target_grid.size,
            "ntrunc": self.ntrunc,
            "chunk_size": self.chunk_size,
            "missing_policy": self.missing_policy,
        }

    def regrid_values(
        self,
        values,
        *,
        axis: int | tuple[int, ...] = -1,
        chunk_size: int | None | object = _USE_INSTANCE_CHUNK_SIZE,
    ) -> np.ndarray:
        """Regrid NumPy-like values using this object's configured grid pair."""
        resolved_chunk_size = self._resolve_chunk_size(chunk_size)
        if self.method == "masked":
            return masked_regrid_values(
                values,
                source_grid=self.source_grid,
                target_grid=self.target_grid,
                axis=axis,
                chunk_size=resolved_chunk_size,
                missing_value=self.missing_value,
            )

        arr = np.asarray(values)
        expected_shape = _horizontal_shape(self.source_grid)

        horizontal_ndim = len(expected_shape)
        arr, leading_shape, moved_back = _move_horizontal_to_end(arr, expected_shape, axis)
        if not arr.flags.c_contiguous:
            work_dtype = np.float32 if arr.dtype == np.float32 else np.float64
            arr = np.ascontiguousarray(arr, dtype=work_dtype)
        flat = arr.reshape((-1, self.source_grid.size))
        out = spectral_regrid_chunks(
            flat,
            source_grid=self.source_grid,
            target_grid=self.target_grid,
            ntrunc=self.ntrunc,
            chunk_size=resolved_chunk_size,
            missing_policy=self.missing_policy,
        )

        target_shape = _horizontal_shape(self.target_grid)
        result = out.reshape(leading_shape + target_shape)
        if moved_back is None:
            return result
        return _move_horizontal_from_end(result, target_shape, moved_back, horizontal_ndim)

    def regrid_data_array(
        self,
        obj: xr.DataArray,
        *,
        keep_attrs: bool = True,
        chunk_size: int | None | object = _USE_INSTANCE_CHUNK_SIZE,
    ) -> xr.DataArray:
        """Regrid an ``xarray.DataArray`` using this object's grid pair."""
        resolved_chunk_size = self._resolve_chunk_size(chunk_size)
        if self.method == "masked":
            return masked_regrid_data_array(
                obj,
                source_grid=self.source_grid,
                target_grid=self.target_grid,
                chunk_size=resolved_chunk_size,
                missing_value=self.missing_value,
                keep_attrs=keep_attrs,
            )

        from .xarray import regrid_data_array

        return regrid_data_array(
            obj,
            source_grid=self.source_grid,
            target_grid=self.target_grid,
            ntrunc=self.ntrunc,
            chunk_size=resolved_chunk_size,
            missing_policy=self.missing_policy,
            keep_attrs=keep_attrs,
        )

    def _resolve_chunk_size(self, chunk_size: int | None | object) -> int | None:
        if chunk_size is _USE_INSTANCE_CHUNK_SIZE:
            return self.chunk_size
        return chunk_size  # type: ignore[return-value]


def _ensure_grid(grid: str | GaussianGrid) -> GaussianGrid:
    if isinstance(grid, GaussianGrid):
        return grid
    return parse_grid(grid)


def _normalize_method(method: str) -> str:
    normalized = str(method).lower()
    if normalized == "spectral":
        return "linear"
    if normalized not in {"linear", "masked"}:
        raise ValueError("method must be 'linear', 'spectral', or 'masked'")
    return normalized


def _horizontal_dims(grid: GaussianGrid) -> tuple[str, ...]:
    if grid.is_reduced:
        return ("values",)
    return ("latitude", "longitude")
