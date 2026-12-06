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
from .._xarray_compat import is_xarray
from ..grids import (
    GaussianGrid,
    gaussian_latitudes,
    parse_grid,
    regular_longitudes,
)
from ..metadata import resolve_source_grid, resolve_target_grid
from ..spectral import spectral_regrid_chunks
from ..surface import masked_regrid_data_array, masked_regrid_values
from ._policy import resolve_optional_nonlinear_policy

if TYPE_CHECKING:
    import xarray as xr


DEFAULT_CHUNK_SIZE = 64
_USE_INSTANCE_CHUNK_SIZE = object()


class Regridder:
    """Reusable interpolation object for one source/target grid pair.

    The object stores parsed grid metadata and backend options so repeated
    calls over many fields avoid rebuilding user-facing configuration.
    """

    def __init__(
        self,
        source_grid,
        target_grid,
        *,
        ntrunc: int | None = None,
        chunk_size: int | None = DEFAULT_CHUNK_SIZE,
        missing_policy: str = "error",
        nonlinear: str | None = None,
        method: str = "linear",
        polar_mode: str = "legacy",
        missing_value=None,
        **method_kwargs,
    ) -> None:
        """Create a regridder for a fixed source and target grid."""
        self.source_grid = _ensure_grid(source_grid)
        self.target_grid = _ensure_grid(target_grid)
        self.ntrunc = ntrunc
        self.chunk_size = chunk_size
        self.method = _normalize_method(method)
        self.polar_mode = polar_mode
        self.missing_value = missing_value
        self.method_kwargs = dict(method_kwargs)

        is_spectral = (
            self.method == "linear"
            and isinstance(self.source_grid, GaussianGrid)
            and isinstance(self.target_grid, GaussianGrid)
        )
        if is_spectral:
            if method_kwargs:
                bad = ", ".join(sorted(method_kwargs))
                raise TypeError(
                    f"Regridder() got unexpected keyword argument(s) for spectral method: {bad}"
                )
            if nonlinear is not None:
                raise ValueError(
                    "nonlinear missing-value policies are only supported for weighted horizontal "
                    "methods, not spectral regridding"
                )
            if str(missing_policy).lower() not in {"error", "ignore"}:
                raise ValueError(
                    "spectral missing_policy must be 'error' or 'ignore'; use a weighted "
                    "horizontal method ('conservative', 'bilinear', 'voronoi', 'knn', 'fe') "
                    "for MIR NonLinear policies"
                )
            self.nonlinear: str | None = None
            self.missing_policy = str(missing_policy).lower()
        else:
            self.nonlinear = resolve_optional_nonlinear_policy(
                nonlinear=nonlinear,
                missing_policy=missing_policy,
                allow_spectral_default=True,
            )
            self.missing_policy = self.nonlinear if self.nonlinear is not None else missing_policy

    @classmethod
    def from_dataarray(
        cls,
        obj: xr.DataArray,
        *,
        target_grid,
        source_grid=None,
        ntrunc: int | None = None,
        chunk_size: int | None = DEFAULT_CHUNK_SIZE,
        missing_policy: str = "error",
        nonlinear: str | None = None,
        method: str = "linear",
        polar_mode: str = "legacy",
        missing_value=None,
        **method_kwargs,
    ) -> Regridder:
        """Build a regridder by inferring the source grid from a DataArray."""
        return cls(
            resolve_source_grid(obj, source_grid),
            resolve_target_grid(obj, target_grid),
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            method=method,
            polar_mode=polar_mode,
            missing_value=missing_value,
            **method_kwargs,
        )

    @classmethod
    def from_dataset(
        cls,
        obj: xr.Dataset,
        *,
        target_grid,
        source_grid=None,
        ntrunc: int | None = None,
        chunk_size: int | None = DEFAULT_CHUNK_SIZE,
        missing_policy: str = "error",
        nonlinear: str | None = None,
        method: str = "linear",
        polar_mode: str = "legacy",
        missing_value=None,
        **method_kwargs,
    ) -> Regridder:
        """Build a regridder by inferring the source grid from a Dataset."""
        return cls(
            resolve_source_grid(obj, source_grid),
            resolve_target_grid(obj, target_grid),
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
            nonlinear=nonlinear,
            method=method,
            polar_mode=polar_mode,
            missing_value=missing_value,
            **method_kwargs,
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
        if isinstance(self.target_grid, GaussianGrid):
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
        raise TypeError("target_coords is only defined for GaussianGrid targets")

    @property
    def info(self) -> dict:
        """Return a serializable summary of grids and backend options."""
        return {
            "source_grid": getattr(self.source_grid, "name", type(self.source_grid).__name__),
            "target_grid": getattr(self.target_grid, "name", type(self.target_grid).__name__),
            "method": self.method,
            "source_shape": self.source_shape,
            "target_shape": self.target_shape,
            "source_size": getattr(self.source_grid, "size", int(np.prod(self.source_shape))),
            "target_size": getattr(self.target_grid, "size", int(np.prod(self.target_shape))),
            "ntrunc": self.ntrunc,
            "chunk_size": self.chunk_size,
            "missing_policy": self.missing_policy,
            "nonlinear": self.nonlinear,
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
        if self.method == "masked" and isinstance(self.source_grid, GaussianGrid) and isinstance(self.target_grid, GaussianGrid):
            return masked_regrid_values(
                values,
                source_grid=self.source_grid,
                target_grid=self.target_grid,
                axis=axis,
                chunk_size=resolved_chunk_size,
                missing_value=self.missing_value,
                nonlinear=self.nonlinear,
            )

        if self.method == "linear" and isinstance(self.source_grid, GaussianGrid) and isinstance(self.target_grid, GaussianGrid):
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

        from .api import regrid_values as _regrid_values

        return _regrid_values(
            values,
            source_grid=self.source_grid,
            target_grid=self.target_grid,
            ntrunc=self.ntrunc,
            axis=axis,
            chunk_size=resolved_chunk_size,
            missing_policy=self.missing_policy,
            nonlinear=self.nonlinear,
            method=self.method,
            polar_mode=self.polar_mode,
            missing_value=self.missing_value,
            **self.method_kwargs,
        )

    def regrid_data_array(
        self,
        obj: xr.DataArray,
        *,
        keep_attrs: bool = True,
        chunk_size: int | None | object = _USE_INSTANCE_CHUNK_SIZE,
    ) -> xr.DataArray:
        """Regrid an ``xarray.DataArray`` using this object's grid pair."""
        resolved_chunk_size = self._resolve_chunk_size(chunk_size)
        if self.method == "masked" and isinstance(self.source_grid, GaussianGrid) and isinstance(self.target_grid, GaussianGrid):
            return masked_regrid_data_array(
                obj,
                source_grid=self.source_grid,
                target_grid=self.target_grid,
                chunk_size=resolved_chunk_size,
                missing_value=self.missing_value,
                keep_attrs=keep_attrs,
                nonlinear=self.nonlinear,
            )

        if self.method == "linear" and isinstance(self.source_grid, GaussianGrid) and isinstance(self.target_grid, GaussianGrid):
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

        from .api import regrid as _regrid

        return _regrid(
            obj,
            source_grid=self.source_grid,
            target_grid=self.target_grid,
            method=self.method,
            polar_mode=self.polar_mode,
            missing_value=self.missing_value,
            ntrunc=self.ntrunc,
            chunk_size=resolved_chunk_size,
            missing_policy=self.missing_policy,
            nonlinear=self.nonlinear,
            keep_attrs=keep_attrs,
            **self.method_kwargs,
        )

    def apply(
        self,
        obj,
        *,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
        chunk_size: int | None | object = _USE_INSTANCE_CHUNK_SIZE,
    ):
        """Apply this regridder to an ``xarray`` object or NumPy array."""
        if is_xarray(obj):
            if hasattr(obj, "data_vars"):
                from .api import regrid as _regrid

                resolved_chunk_size = self._resolve_chunk_size(chunk_size)
                return _regrid(
                    obj,
                    source_grid=self.source_grid,
                    target_grid=self.target_grid,
                    method=self.method,
                    polar_mode=self.polar_mode,
                    missing_value=self.missing_value,
                    ntrunc=self.ntrunc,
                    chunk_size=resolved_chunk_size,
                    missing_policy=self.missing_policy,
                    nonlinear=self.nonlinear,
                    keep_attrs=keep_attrs,
                    **self.method_kwargs,
                )
            return self.regrid_data_array(obj, keep_attrs=keep_attrs, chunk_size=chunk_size)
        return self.regrid_values(obj, axis=axis, chunk_size=chunk_size)

    def apply_values(
        self,
        values,
        *,
        axis: int | tuple[int, ...] = -1,
        chunk_size: int | None | object = _USE_INSTANCE_CHUNK_SIZE,
    ) -> np.ndarray:
        """Alias for :meth:`regrid_values`."""
        return self.regrid_values(values, axis=axis, chunk_size=chunk_size)

    def _resolve_chunk_size(self, chunk_size: int | None | object) -> int | None:
        if chunk_size is _USE_INSTANCE_CHUNK_SIZE:
            return self.chunk_size
        return chunk_size  # type: ignore[return-value]


def _ensure_grid(grid):
    return parse_grid(grid)


def _normalize_method(method: str) -> str:
    normalized = str(method).strip().lower().replace("-", "_")
    if normalized == "spectral":
        return "linear"
    if normalized in {"conservative2nd", "gridbox_2nd", "area_weighted_2nd"}:
        return "conservative_2nd"
    return normalized


def _horizontal_dims(grid) -> tuple[str, ...]:
    if getattr(grid, "is_reduced", False) or len(_horizontal_shape(grid)) == 1:
        return ("values",)
    return ("latitude", "longitude")
