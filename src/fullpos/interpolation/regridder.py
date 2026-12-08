"""Reusable ``Regridder`` across all supported grids, CSR weight persistence, and Dask."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, overload

import numpy as np

from .._grid_utils import (
    _extract_cubed_sphere_da_dims,
    _find_packed_dim,
    _grid_name,
    _horizontal_shape,
    _leading_coords,
    _move_horizontal_from_end,
    _move_horizontal_to_end,
    _packed_latitudes,
    _packed_longitudes,
    _referenced_grid_mapping_names,
    _resolve_horizontal_axes,
    _resolve_input_horiz_shape,
    _strip_grid_mapping_coords,
    is_grid_mapping_coord,
)
from .._resource_budget import scoped_threads
from .._xarray_compat import (
    import_xarray,
    is_dataarray,
    is_dask_array as _is_dask_array,
    is_dask_xarray as _is_dask_xarray,
    is_dataset,
    is_xarray,
)
from ..grids import (
    CubedSphereGrid,
    CurvilinearGrid,
    GaussianGrid,
    HealpixGrid,
    ProjectedGrid,
    RegularLatLonGrid,
    UnstructuredGrid,
    _gaussian_latitudes_ecmwf_ro,
    _native_pl_i32,
    _packed_latitudes_ro,
    _packed_latlon_rad_2pi_ro,
    _packed_longitudes_ro,
    _regular_latlon_axes_ro,
    _regular_longitudes_ro,
    gaussian_latitudes,
    parse_grid,
    regular_longitudes,
)
from ..metadata import (
    append_history,
    clear_grid_grib_attrs,
    format_regrid_history,
    preserve_source_grid_attrs,
    resolve_source_grid,
    resolve_target_grid,
    update_target_grid_attrs,
)
from ..spectral import spectral_regrid_chunks
from ..surface import masked_regrid_data_array, masked_regrid_values
from ._policy import normalize_nonlinear_policy, resolve_optional_nonlinear_policy
from ._weights import LoadedFpwWeights, read_fpw, write_fpw

if TYPE_CHECKING:
    import xarray as xr


DEFAULT_CHUNK_SIZE = 64
_USE_INSTANCE_CHUNK_SIZE = object()

_UNSTRUCTURED_METHODS = frozenset(
    {
        "knn",
        "k_nearest",
        "knearest",
        "nearest_lsm",
        "nearest_lsm_lowest_index",
        "voronoi",
        "voronoi_statistics",
        "voronoi_stats",
        "fe",
        "finite_element",
        "restructure",
    }
)

_LINEAR_VORONOI_STATS = frozenset({None, "mean", "weighted_mean"})


def _dask_regrid_block(
    block: np.ndarray,
    *,
    regridder: Regridder,
    chunk_size: int | None,
    num_threads: int | None = None,
) -> np.ndarray:
    """Execute one concrete chunk inside ``dask.array.map_blocks``."""
    if block.size == 0:
        horiz_ndim = len(regridder.source_shape)
        leading_shape = block.shape[: block.ndim - horiz_ndim]
        work_dtype = np.float32 if block.dtype == np.float32 else np.float64
        return np.empty(leading_shape + regridder.target_shape, dtype=work_dtype)
    return regridder.regrid_values(
        block,
        axis=-1,
        chunk_size=chunk_size,
        num_threads=num_threads,
    )


def _dask_regrid_vector_block(
    block: np.ndarray,
    *,
    regridder: Regridder,
    rotate_from_grid: bool,
    rotate_to_grid: bool,
    src_mask: np.ndarray | None,
    chunk_size: int | None,
    num_threads: int | None = None,
) -> np.ndarray:
    """Execute one stacked ``(2, ..., *source_shape)`` vector chunk inside ``map_blocks``."""
    if block.size == 0:
        horiz_ndim = len(regridder.source_shape)
        leading_shape = block.shape[1 : block.ndim - horiz_ndim]
        work_dtype = np.float32 if block.dtype == np.float32 else np.float64
        return np.empty((2, *leading_shape, *regridder.target_shape), dtype=work_dtype)
    with scoped_threads(num_threads):
        u_out, v_out = regridder._apply_vector_numpy(
            block[0],
            block[1],
            rotate_from_grid=rotate_from_grid,
            rotate_to_grid=rotate_to_grid,
            src_mask=src_mask,
            axis=-1,
            chunk_size=chunk_size,
        )
    return np.stack([u_out, v_out], axis=0)


def _load_rs_fn(name: str):
    from importlib import import_module

    from .. import _ectrans

    fn = getattr(_ectrans, name, None)
    if fn is not None:
        return fn
    return getattr(import_module("fullpos._fullpos_rs"), name)


class Regridder:
    """Reusable interpolation object for one source/target grid pair.

    Supports all FullPos grid families (``GaussianGrid``, ``RegularLatLonGrid``,
    ``HealpixGrid``, ``ProjectedGrid``, ``CurvilinearGrid``, ``UnstructuredGrid``),
    all spectral, horizontal, conservative, and unstructured methods, sparse CSR
    weight extraction / ``.fpw`` persistence with read-only ``mmap``, and native
    lazy ``dask.array.map_blocks`` execution.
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
        self.polar_mode = polar_mode
        self.missing_value = missing_value
        kwargs = dict(method_kwargs)
        raw_method_norm = str(method).strip().lower().replace("-", "_")
        self.method, implied_mono = _normalize_method(
            method,
            source_grid=self.source_grid,
            target_grid=self.target_grid,
        )
        if (
            raw_method_norm in {"gridbox_statistics", "gridbox_stats"}
            and kwargs.get("stat") is None
            and kwargs.get("quantile") is None
        ):
            kwargs["stat"] = "mean"
        if implied_mono:
            kwargs.setdefault("shape_preserving", True)
        if "monotonic" in kwargs:
            mono_flag = bool(kwargs.pop("monotonic"))
            if "shape_preserving" in kwargs and bool(kwargs["shape_preserving"]) != mono_flag:
                raise ValueError("conflicting monotonic and shape_preserving arguments")
            kwargs["shape_preserving"] = mono_flag
        if self.method == "conservative" and kwargs.get("order") is not None:
            if int(kwargs["order"]) == 2:
                self.method = "conservative_2nd"
        self.method_kwargs = kwargs
        self._fpw: LoadedFpwWeights | None = None
        self._weight_metadata: dict[str, Any] = {}
        self._vec_coord_cache: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None
        self._vec_rot_cache: dict[
            tuple[bool, bool],
            tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None],
        ] = {}

        is_spectral = (
            self.method == "linear"
            and isinstance(self.source_grid, GaussianGrid)
            and isinstance(self.target_grid, GaussianGrid)
        )
        if is_spectral:
            if self.method_kwargs:
                bad = ", ".join(sorted(self.method_kwargs))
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
        elif self.method == "restructure":
            if nonlinear is not None or (
                missing_policy is not None and str(missing_policy).lower() != "error"
            ):
                raise ValueError(
                    "nonlinear/missing_policy is not supported for method='restructure'"
                )
            self.nonlinear = None
            self.missing_policy = "error"
        else:
            self.nonlinear = resolve_optional_nonlinear_policy(
                nonlinear=nonlinear,
                missing_policy=missing_policy,
                allow_spectral_default=True,
            )
            self.missing_policy = (
                self.nonlinear if self.nonlinear is not None else str(missing_policy)
            )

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

    @classmethod
    def from_weights(
        cls,
        path: str | os.PathLike[str],
        *,
        mmap: bool = True,
        verify_checksum: bool = True,
        missing_policy: str | None = None,
        nonlinear: str | None = None,
        chunk_size: int | None | object = _USE_INSTANCE_CHUNK_SIZE,
    ) -> Regridder:
        """Load a precomputed CSR ``Regridder`` from a ``.fpw`` weight file."""
        loaded = read_fpw(path, mmap_mode=mmap, verify_checksum=verify_checksum)
        obj = cls.__new__(cls)
        obj.source_grid = loaded.source_grid
        obj.target_grid = loaded.target_grid
        obj.ntrunc = None
        obj.chunk_size = (
            DEFAULT_CHUNK_SIZE if chunk_size is _USE_INSTANCE_CHUNK_SIZE else chunk_size  # type: ignore[assignment]
        )
        obj.method = loaded.method
        obj.polar_mode = loaded.polar_mode
        obj.missing_value = None
        obj.method_kwargs = dict(loaded.method_kwargs)
        obj._fpw = loaded
        obj._weight_metadata = dict(loaded.weight_metadata)
        obj._vec_coord_cache = None
        obj._vec_rot_cache = {}

        if nonlinear is not None or missing_policy is not None:
            resolved_nl = resolve_optional_nonlinear_policy(
                nonlinear=nonlinear,
                missing_policy=missing_policy,
                allow_spectral_default=True,
            )
            obj.nonlinear = resolved_nl
            obj.missing_policy = (
                resolved_nl
                if resolved_nl is not None
                else str(missing_policy or loaded.missing_policy)
            )
        else:
            obj.nonlinear = loaded.nonlinear
            obj.missing_policy = loaded.missing_policy
        return obj

    @classmethod
    def from_esmf_weights(
        cls,
        source: str | os.PathLike[str] | xr.Dataset,
        *,
        source_grid=None,
        target_grid=None,
        nonlinear: str | None = None,
        missing_policy: str | None = None,
        chunk_size: int | None = DEFAULT_CHUNK_SIZE,
        method: str | None = None,
    ) -> Regridder:
        """Load a precomputed CSR ``Regridder`` from an ESMF (or SCRIP/CDO) NetCDF file or Dataset."""
        from .weights_io import load_esmf_weights

        return load_esmf_weights(
            source,
            source_grid=source_grid,
            target_grid=target_grid,
            nonlinear=nonlinear,
            missing_policy=missing_policy,
            chunk_size=chunk_size,
            method=method,
        )

    @classmethod
    def from_scrip_weights(
        cls,
        source: str | os.PathLike[str] | xr.Dataset,
        *,
        source_grid=None,
        target_grid=None,
        nonlinear: str | None = None,
        missing_policy: str | None = None,
        chunk_size: int | None = DEFAULT_CHUNK_SIZE,
        method: str | None = None,
    ) -> Regridder:
        """Load a precomputed CSR ``Regridder`` from a SCRIP/CDO (or ESMF) NetCDF file or Dataset."""
        from .weights_io import load_scrip_weights

        return load_scrip_weights(
            source,
            source_grid=source_grid,
            target_grid=target_grid,
            nonlinear=nonlinear,
            missing_policy=missing_policy,
            chunk_size=chunk_size,
            method=method,
        )

    def close(self) -> None:
        """Close any open ``mmap`` handle backing this regridder."""
        self._vec_coord_cache = None
        rot_cache = getattr(self, "_vec_rot_cache", None)
        if rot_cache is not None:
            rot_cache.clear()
        if self._fpw is not None:
            self._fpw.close()

    def __del__(self) -> None:
        fpw = getattr(self, "_fpw", None)
        if fpw is not None:
            try:
                fpw.close()
            except Exception:
                pass

    def __getstate__(self) -> dict[str, Any]:
        fpw = self._fpw
        if fpw is not None and fpw.mmap_enabled and fpw.path.is_file():
            return {
                "_fpw_path": str(fpw.path),
                "_fpw_mmap": fpw.mmap_enabled,
                "chunk_size": self.chunk_size,
                "missing_policy": self.missing_policy,
                "nonlinear": self.nonlinear,
                "missing_value": self.missing_value,
            }
        state = self.__dict__.copy()
        state.pop("_vec_coord_cache", None)
        state.pop("_vec_rot_cache", None)
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        if "_fpw_path" in state:
            reopened = type(self).from_weights(
                state["_fpw_path"],
                mmap=bool(state.get("_fpw_mmap", True)),
                verify_checksum=False,
                missing_policy=state.get("missing_policy"),
                nonlinear=state.get("nonlinear"),
                chunk_size=state.get("chunk_size", DEFAULT_CHUNK_SIZE),
            )
            self.__dict__.update(reopened.__dict__)
            # Prevent the temporary `reopened` wrapper from closing our newly acquired mmap on GC.
            reopened._fpw = None
            self.missing_value = state.get("missing_value")
            return
        self.__dict__.update(state)
        self._vec_coord_cache = None
        self._vec_rot_cache = {}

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
    def target_coords(self) -> dict[str, Any]:
        """Coordinate arrays suitable for constructing target xarray objects."""
        tgt = self.target_grid
        if isinstance(tgt, GaussianGrid):
            if tgt.is_reduced:
                return {
                    "values": np.arange(tgt.size),
                    "latitude": ("values", _packed_latitudes(tgt)),
                    "longitude": ("values", _packed_longitudes(tgt)),
                }
            return {
                "latitude": gaussian_latitudes(tgt.nlat),
                "longitude": regular_longitudes(tgt.work_nlon),
            }
        if isinstance(tgt, RegularLatLonGrid):
            return {
                "latitude": tgt.lat_values(),
                "longitude": tgt.lon_values(),
            }
        if isinstance(tgt, HealpixGrid):
            return {
                "values": np.arange(tgt.npoints),
                "latitude": ("values", tgt.lat_values()),
                "longitude": ("values", tgt.lon_values()),
            }
        if isinstance(tgt, ProjectedGrid):
            return {
                "y": tgt.y_values(),
                "x": tgt.x_values(),
                "latitude": (("y", "x"), tgt.lat_values()),
                "longitude": (("y", "x"), tgt.lon_values()),
            }
        if isinstance(tgt, CurvilinearGrid):
            return {
                "y": np.arange(tgt.ny),
                "x": np.arange(tgt.nx),
                "latitude": (("y", "x"), tgt.lat_values()),
                "longitude": (("y", "x"), tgt.lon_values()),
            }
        if isinstance(tgt, CubedSphereGrid):
            return {
                "panel": np.arange(6),
                "y": np.arange(tgt.n),
                "x": np.arange(tgt.n),
                "latitude": (("panel", "y", "x"), tgt.lat_values()),
                "longitude": (("panel", "y", "x"), tgt.lon_values()),
            }
        if isinstance(tgt, UnstructuredGrid):
            return {
                "values": np.arange(tgt.npoints),
                "latitude": ("values", tgt.lat_values()),
                "longitude": ("values", tgt.lon_values()),
            }
        raise TypeError(f"target_coords is not defined for {type(tgt).__name__}")

    @property
    def info(self) -> dict[str, Any]:
        """Return a serializable summary of grids and backend options."""
        return {
            "source_grid": _grid_name(self.source_grid),
            "target_grid": _grid_name(self.target_grid),
            "method": self.method,
            "source_shape": self.source_shape,
            "target_shape": self.target_shape,
            "source_size": getattr(self.source_grid, "size", int(np.prod(self.source_shape))),
            "target_size": getattr(self.target_grid, "size", int(np.prod(self.target_shape))),
            "ntrunc": self.ntrunc,
            "chunk_size": self.chunk_size,
            "missing_policy": self.missing_policy,
            "nonlinear": self.nonlinear,
            "polar_mode": self.polar_mode,
            "has_weights": self._fpw is not None,
            "mmap": bool(self._fpw is not None and self._fpw.mmap_enabled),
        }

    @property
    def weights_metadata(self) -> dict[str, Any]:
        """Optional auxiliary arrays/attributes loaded from ESMF or SCRIP weight files."""
        return dict(getattr(self, "_weight_metadata", {}))

    @property
    def area_a(self) -> np.ndarray | None:
        """Optional source cell areas preserved from ESMF/SCRIP weight metadata."""
        return getattr(self, "_weight_metadata", {}).get("area_a")

    @property
    def area_b(self) -> np.ndarray | None:
        """Optional target cell areas preserved from ESMF/SCRIP weight metadata."""
        return getattr(self, "_weight_metadata", {}).get("area_b")

    @property
    def frac_a(self) -> np.ndarray | None:
        """Optional source grid fractions preserved from ESMF/SCRIP weight metadata."""
        return getattr(self, "_weight_metadata", {}).get("frac_a")

    @property
    def frac_b(self) -> np.ndarray | None:
        """Optional target grid fractions preserved from ESMF/SCRIP weight metadata."""
        return getattr(self, "_weight_metadata", {}).get("frac_b")

    @property
    def mask_a(self) -> np.ndarray | None:
        """Optional source integer masks preserved from ESMF/SCRIP weight metadata."""
        return getattr(self, "_weight_metadata", {}).get("mask_a")

    @property
    def mask_b(self) -> np.ndarray | None:
        """Optional target integer masks preserved from ESMF/SCRIP weight metadata."""
        return getattr(self, "_weight_metadata", {}).get("mask_b")

    def to_csr_buffers(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
        """Extract or return CSR buffers ``(row_ptr, col_idx, weights, (n_tgt, n_src))``.

        Works without ``scipy`` installed. Raises ``ValueError`` for non-linear or
        data-dependent methods (``spectral``, ``masked``, ``cubic_qm``, ``weno``,
        ``conservative_2nd``, monotonic ``quadratic12``, or non-mean ``voronoi`` stats).
        """
        if self._fpw is not None:
            if self._fpw.is_stencil_monotonic:
                raise ValueError(
                    "method='quadratic12' with shape_preserving/monotonic=True is non-linear "
                    "(data-dependent clamping) and cannot be exported as a static CSR matrix"
                )
            return (
                self._fpw.row_ptr,
                self._fpw.col_idx,
                self._fpw.weights,
                (self._fpw.n_tgt, self._fpw.n_src),
            )
        return _extract_csr_for_regridder(self)

    def weights_csr(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
        """Alias for :meth:`to_csr_buffers` returning ``(row_ptr, col_idx, weights, shape)``."""
        return self.to_csr_buffers()

    def to_scipy_csr(self):
        """Return the weight matrix as a ``scipy.sparse.csr_matrix`` (imported lazily)."""
        row_ptr, col_idx, weights, shape = self.to_csr_buffers()
        import scipy.sparse as sp

        idx_dtype = np.int32 if (shape[1] < 2**31 and col_idx.size < 2**31) else np.int64
        return sp.csr_matrix(
            (
                np.asarray(weights, dtype=np.float64),
                np.asarray(col_idx, dtype=idx_dtype),
                np.asarray(row_ptr, dtype=idx_dtype),
            ),
            shape=shape,
        )

    def save_weights(self, path: str | os.PathLike[str]) -> Path:
        """Persist this regridder's CSR or fixed-stencil weights to a 64-byte-aligned ``.fpw`` file."""
        from .. import __version__
        from ._weights import FPW_FLAG_CSR, FPW_FLAG_STENCIL_QUAD12_MONOTONIC

        flags = FPW_FLAG_CSR
        if self._fpw is not None:
            row_ptr, col_idx, weights, (n_tgt, n_src) = (
                self._fpw.row_ptr,
                self._fpw.col_idx,
                self._fpw.weights,
                (self._fpw.n_tgt, self._fpw.n_src),
            )
            flags = self._fpw.flags
        elif (
            self.method == "quadratic12"
            and bool(self.method_kwargs.get("shape_preserving", False))
            and isinstance(self.source_grid, (GaussianGrid, RegularLatLonGrid))
            and not isinstance(self.target_grid, HealpixGrid)
            and not any(k in self.method_kwargs for k in ("src_mask", "source_mask", "target_mask"))
        ):
            row_ptr, col_idx, weights, (n_tgt, n_src) = _extract_regular_or_halo_csr(
                self.source_grid,
                self.target_grid,
                self.method,
                dict(self.method_kwargs),
                polar_mode=self.polar_mode,
                extract_stencil=True,
            )
            flags = FPW_FLAG_STENCIL_QUAD12_MONOTONIC
        else:
            row_ptr, col_idx, weights, (n_tgt, n_src) = self.to_csr_buffers()
        return write_fpw(
            path,
            source_grid=self.source_grid,
            target_grid=self.target_grid,
            method=self.method,
            method_kwargs=self.method_kwargs,
            polar_mode=self.polar_mode,
            missing_policy=self.missing_policy,
            nonlinear=self.nonlinear,
            row_ptr=row_ptr,
            col_idx=col_idx,
            weights=weights,
            n_src=n_src,
            n_tgt=n_tgt,
            fullpos_version=__version__,
            weight_metadata=getattr(self, "_weight_metadata", None),
            flags=flags,
        )

    def to_esmf_weights(
        self,
        path: str | os.PathLike[str] | None = None,
        *,
        include_coords: bool = True,
        units: str = "degrees",
        engine: str | None = None,
    ) -> xr.Dataset | Path:
        """Export this regridder's CSR matrix in ESMF NetCDF / ``xarray.Dataset`` format."""
        from .weights_io import export_esmf_weights

        return export_esmf_weights(
            self,
            path,
            include_coords=include_coords,
            units=units,
            engine=engine,
        )

    def to_scrip_weights(
        self,
        path: str | os.PathLike[str] | None = None,
        *,
        include_coords: bool = True,
        units: str = "radians",
        engine: str | None = None,
    ) -> xr.Dataset | Path:
        """Export this regridder's CSR matrix in SCRIP / CDO NetCDF / ``xarray.Dataset`` format."""
        from .weights_io import export_scrip_weights

        return export_scrip_weights(
            self,
            path,
            include_coords=include_coords,
            units=units,
            engine=engine,
        )

    def _effective_csr_missing_mode(self) -> str:
        if self.nonlinear is not None:
            return normalize_nonlinear_policy(self.nonlinear)
        if self.method in {"conservative", "voronoi"}:
            return "missing_if_all_missing"
        if self.method in {"knn", "nearest_lsm", "nearest_lsm_lowest_index", "restructure"}:
            return "missing_if_heaviest_missing"
        return "missing_if_any_missing"

    def _regrid_csr_numpy(
        self,
        values,
        *,
        axis: int | tuple[int, ...] = -1,
    ) -> np.ndarray:
        assert self._fpw is not None
        arr = np.asarray(values)
        expected_shape = _resolve_input_horiz_shape(arr.shape, self.source_shape, self.source_grid, axis)
        horizontal_ndim = len(expected_shape)
        arr, leading_shape, moved_back = _move_horizontal_to_end(arr, expected_shape, axis)
        work_dtype = np.float32 if arr.dtype == np.float32 else np.float64
        if not arr.flags.c_contiguous or arr.dtype != work_dtype:
            arr = np.ascontiguousarray(arr, dtype=work_dtype)
        n_src = self._fpw.n_src
        raw_mask = self.method_kwargs.get("src_mask", self.method_kwargs.get("source_mask"))
        mask_arg = None
        if raw_mask is not None:
            mask_arr = np.ascontiguousarray(np.asarray(raw_mask, dtype=bool))
            if mask_arr.shape == expected_shape:
                mask_arg = mask_arr.reshape((n_src,))
            elif mask_arr.shape == (n_src,):
                mask_arg = mask_arr
            else:
                raise ValueError(
                    f"src_mask shape {mask_arr.shape} does not match source shape {expected_shape}"
                )
        target_shape = self.target_shape
        if leading_shape and 0 in leading_shape:
            result = np.empty(leading_shape + target_shape, dtype=work_dtype)
            if moved_back is None:
                return result
            return _move_horizontal_from_end(result, target_shape, moved_back, horizontal_ndim)
        flat = arr.reshape((n_src,)) if not leading_shape else arr.reshape((-1, n_src))
        if self._fpw.is_stencil_monotonic:
            stencil_fn = _load_rs_fn("stencil_apply_quadratic12_monotonic_batch")
            out = np.asarray(
                stencil_fn(
                    flat,
                    self._fpw.col_idx,
                    self._fpw.weights,
                    n_src,
                    src_mask=mask_arg,
                    missing_mode=self._effective_csr_missing_mode(),
                )
            )
        else:
            csr_fn = _load_rs_fn("csr_apply_batch")
            out = np.asarray(
                csr_fn(
                    flat,
                    self._fpw.row_ptr,
                    self._fpw.col_idx,
                    self._fpw.weights,
                    n_src,
                    src_mask=mask_arg,
                    missing_mode=self._effective_csr_missing_mode(),
                )
            )
        result = out.reshape(leading_shape + target_shape)
        if moved_back is None:
            return result
        return _move_horizontal_from_end(result, target_shape, moved_back, horizontal_ndim)

    def _regrid_dask_values(
        self,
        values,
        *,
        axis: int | tuple[int, ...] = -1,
        chunk_size: int | None = None,
        num_threads: int | None = None,
    ):
        import dask.array as da

        expected_shape = self.source_shape
        horizontal_ndim = len(expected_shape)
        axes = _resolve_horizontal_axes(values, expected_shape, axis)
        leading_axes = tuple(i for i in range(values.ndim) if i not in axes)
        perm = leading_axes + axes
        if perm != tuple(range(values.ndim)):
            moved = values.transpose(perm)
            moved_back: tuple[int, ...] | None = axes
        else:
            moved = values
            moved_back = None

        horiz_start = moved.ndim - horizontal_ndim
        rechunk_spec = {
            ax: -1 for ax in range(horiz_start, moved.ndim) if len(moved.chunks[ax]) > 1
        }
        if rechunk_spec:
            moved = moved.rechunk(rechunk_spec)

        work_dtype = np.float32 if np.dtype(moved.dtype) == np.float32 else np.float64
        target_shape = self.target_shape
        target_ndim = len(target_shape)
        leading_chunks = moved.chunks[:horiz_start]
        out_chunks = leading_chunks + tuple((int(dim),) for dim in target_shape)
        drop_axis = list(range(horiz_start, moved.ndim))
        new_axis = list(range(horiz_start, horiz_start + target_ndim))

        out = da.map_blocks(
            _dask_regrid_block,
            moved,
            regridder=self,
            chunk_size=chunk_size,
            num_threads=num_threads,
            dtype=work_dtype,
            chunks=out_chunks,
            drop_axis=drop_axis,
            new_axis=new_axis,
            meta=np.empty((), dtype=work_dtype),
        )
        if moved_back is None:
            return out

        leading_count = len(leading_axes)
        input_ndim = leading_count + horizontal_ndim
        source_axes = tuple(a if a >= 0 else a + input_ndim for a in moved_back)
        leading_source_axes = [a for a in range(input_ndim) if a not in source_axes]
        result_axis_by_label = dict(zip(leading_source_axes, range(leading_count)))
        target_result_axes = list(range(leading_count, out.ndim))
        insert_at = min(source_axes)
        desired_labels: list[tuple[str, int]] = []
        inserted_target = False
        for ax_idx in range(input_ndim):
            if ax_idx == insert_at:
                desired_labels.extend(("target", idx) for idx in range(target_ndim))
                inserted_target = True
            if ax_idx not in source_axes:
                desired_labels.append(("leading", ax_idx))
        if not inserted_target:
            desired_labels.extend(("target", idx) for idx in range(target_ndim))
        output_order = [
            target_result_axes[val] if kind == "target" else result_axis_by_label[val]
            for kind, val in desired_labels
        ]
        return out.transpose(output_order)

    def regrid_values(
        self,
        values,
        *,
        axis: int | tuple[int, ...] = -1,
        chunk_size: int | None | object = _USE_INSTANCE_CHUNK_SIZE,
        num_threads: int | None = None,
    ):
        """Regrid NumPy or lazy Dask array values using this object's configured grid pair."""
        with scoped_threads(num_threads):
            resolved_chunk_size = self._resolve_chunk_size(chunk_size)
            if _is_dask_array(values):
                return self._regrid_dask_values(
                    values,
                    axis=axis,
                    chunk_size=resolved_chunk_size,
                    num_threads=num_threads,
                )

            arr_probe = np.asarray(values)
            if arr_probe.ndim > len(self.source_shape):
                axes_probe = _resolve_horizontal_axes(arr_probe, self.source_shape, axis)
                leading_probe = tuple(
                    arr_probe.shape[i] for i in range(arr_probe.ndim) if i not in axes_probe
                )
                if 0 in leading_probe:
                    work_dtype = np.float32 if arr_probe.dtype == np.float32 else np.float64
                    _, _, moved_back_probe = _move_horizontal_to_end(
                        arr_probe, self.source_shape, axis
                    )
                    empty_res = np.empty(leading_probe + self.target_shape, dtype=work_dtype)
                    if moved_back_probe is None:
                        return empty_res
                    return _move_horizontal_from_end(
                        empty_res, self.target_shape, moved_back_probe, len(self.source_shape)
                    )

            if self._fpw is not None:
                return self._regrid_csr_numpy(values, axis=axis)

            if (
                self.method == "masked"
                and isinstance(self.source_grid, GaussianGrid)
                and isinstance(self.target_grid, GaussianGrid)
            ):
                return masked_regrid_values(
                    values,
                    source_grid=self.source_grid,
                    target_grid=self.target_grid,
                    axis=axis,
                    chunk_size=resolved_chunk_size,
                    missing_value=self.missing_value,
                    nonlinear=self.nonlinear,
                )

            if (
                self.method == "linear"
                and isinstance(self.source_grid, GaussianGrid)
                and isinstance(self.target_grid, GaussianGrid)
            ):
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
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Regrid an ``xarray.DataArray`` (eager or Dask-backed) lazily if Dask-backed."""
        with scoped_threads(num_threads):
            resolved_chunk_size = self._resolve_chunk_size(chunk_size)
            is_dask = _is_dask_xarray(obj)

            if (
                not is_dask
                and self._fpw is None
                and self.method == "masked"
                and isinstance(self.source_grid, GaussianGrid)
                and isinstance(self.target_grid, GaussianGrid)
            ):
                return masked_regrid_data_array(
                    obj,
                    source_grid=self.source_grid,
                    target_grid=self.target_grid,
                    chunk_size=resolved_chunk_size,
                    missing_value=self.missing_value,
                    keep_attrs=keep_attrs,
                    nonlinear=self.nonlinear,
                )

            if (
                not is_dask
                and self._fpw is None
                and self.method == "linear"
                and isinstance(self.source_grid, GaussianGrid)
                and isinstance(self.target_grid, GaussianGrid)
            ):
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

            hdims, leading_dims = _extract_da_horiz_dims(obj, self.source_grid)
            target_order = (*leading_dims, *hdims)
            transposed = obj if obj.dims == target_order else obj.transpose(*target_order)
            data_in = transposed.data if is_dask else np.asarray(transposed.values)
            if is_dask or not (leading_dims and 0 in transposed.shape[: len(leading_dims)]):
                data_out = self.regrid_values(
                    data_in,
                    axis=-1,
                    chunk_size=resolved_chunk_size,
                    num_threads=num_threads,
                )
            else:
                work_dtype = np.float32 if data_in.dtype == np.float32 else np.float64
                data_out = np.empty(
                    transposed.shape[: len(leading_dims)] + self.target_shape,
                    dtype=work_dtype,
                )

            xr = import_xarray()
            out_dims = tuple(leading_dims) + self.target_dims
            coords = _leading_coords(obj, leading_dims)
            coords.update(self.target_coords)

            attrs = self._build_scalar_da_attrs(
                obj.attrs,
                keep_attrs=keep_attrs,
                chunk_size=resolved_chunk_size,
            )
            return xr.DataArray(
                data_out,
                dims=out_dims,
                coords=coords,
                name=obj.name,
                attrs=attrs,
            )

    def _build_scalar_da_attrs(
        self,
        src_attrs,
        *,
        keep_attrs: bool,
        chunk_size: int | None,
    ) -> dict[str, Any]:
        if not keep_attrs:
            return {}
        attrs = dict(src_attrs)
        if isinstance(self.source_grid, GaussianGrid):
            attrs = preserve_source_grid_attrs(attrs, self.source_grid)
        attrs = update_target_grid_attrs(attrs, self.target_grid)
        if self.method != "linear" or not (
            isinstance(self.source_grid, GaussianGrid)
            and isinstance(self.target_grid, GaussianGrid)
        ):
            attrs["fullpos_regrid_method"] = self.method
        return append_history(
            attrs,
            format_regrid_history(
                source_grid=self.source_grid,
                target_grid=self.target_grid,
                method=self.method,
                ntrunc=self.ntrunc,
                chunk_size=chunk_size,
            ),
        )

    def _build_vector_da_attrs(
        self,
        src_attrs,
        *,
        keep_attrs: bool,
        rotate_to_grid: bool,
        hist_entry: str,
    ) -> dict[str, Any]:
        if not keep_attrs:
            return {}
        attrs = dict(src_attrs)
        if isinstance(self.source_grid, GaussianGrid):
            attrs = preserve_source_grid_attrs(attrs, self.source_grid)
        attrs = update_target_grid_attrs(attrs, self.target_grid)
        if isinstance(self.target_grid, (ProjectedGrid, CurvilinearGrid)):
            attrs["GRIB_uvRelativeToGrid"] = 1 if rotate_to_grid else 0
        attrs["fullpos_regrid_method"] = self.method
        attrs["fullpos_vector_space"] = "cartesian_3d"
        return append_history(attrs, hist_entry)

    def regrid_dataset(
        self,
        obj: xr.Dataset,
        *,
        variables=None,
        keep_attrs: bool = True,
        skip_non_horizontal: bool = True,
        chunk_size: int | None | object = _USE_INSTANCE_CHUNK_SIZE,
        num_threads: int | None = None,
    ) -> xr.Dataset:
        """Regrid an ``xarray.Dataset`` (eager or Dask-backed) using this regridder."""
        with scoped_threads(num_threads):
            xr = import_xarray()
            selected = list(obj.data_vars) if variables is None else [str(v) for v in variables]
            missing = [name for name in selected if name not in obj.data_vars]
            if missing:
                raise KeyError(f"variables not found in dataset: {missing}")

            resolved_chunk_size = self._resolve_chunk_size(chunk_size)
            if keep_attrs:
                ds_attrs = clear_grid_grib_attrs(obj.attrs)
                ds_attrs = update_target_grid_attrs(ds_attrs, self.target_grid)
                ds_attrs = append_history(
                    ds_attrs,
                    format_regrid_history(
                        source_grid=self.source_grid,
                        target_grid=self.target_grid,
                        method=self.method,
                        ntrunc=self.ntrunc,
                        chunk_size=resolved_chunk_size,
                        variables=selected,
                    ),
                )
            else:
                ds_attrs = {}
            out = xr.Dataset(attrs=ds_attrs)

            src_hnames = set(self.source_dims) | {"values", "latitude", "longitude", "lat", "lon", "y", "x"}
            referenced = _referenced_grid_mapping_names(obj)
            for name, coord in obj.coords.items():
                if not set(coord.dims).isdisjoint(src_hnames):
                    continue
                if coord.ndim == 0 and is_grid_mapping_coord(
                    name, coord, referenced_names=referenced
                ):
                    continue
                out.coords[name] = getattr(coord, "variable", coord)

            for name in selected:
                da = obj[name]
                if not _has_horizontal_dims_for_grid(da, self.source_grid):
                    if variables is None and skip_non_horizontal:
                        continue
                    raise ValueError(
                        f"variable {name!r} does not have horizontal dimensions matching "
                        f"source grid {_grid_name(self.source_grid)!r} {self.source_shape}"
                    )
                out[name] = self.regrid_data_array(
                    da,
                    keep_attrs=keep_attrs,
                    chunk_size=resolved_chunk_size,
                    num_threads=num_threads,
                )

            if variables is None and skip_non_horizontal:
                for name, da in obj.data_vars.items():
                    if name not in out.data_vars:
                        if is_grid_mapping_coord(name, da, referenced_names=referenced):
                            continue
                        nh = _strip_grid_mapping_coords(da, referenced_names=referenced)
                        if not keep_attrs:
                            nh = nh.copy(deep=False)
                            nh.attrs = {}
                        out[name] = nh
            return out

    @overload
    def apply(
        self,
        obj: xr.DataArray,
        *,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
        variables: Any = None,
        skip_non_horizontal: bool = True,
        chunk_size: int | None | object = _USE_INSTANCE_CHUNK_SIZE,
        num_threads: int | None = None,
    ) -> xr.DataArray: ...

    @overload
    def apply(
        self,
        obj: xr.Dataset,
        *,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
        variables: Any = None,
        skip_non_horizontal: bool = True,
        chunk_size: int | None | object = _USE_INSTANCE_CHUNK_SIZE,
        num_threads: int | None = None,
    ) -> xr.Dataset: ...

    @overload
    def apply(
        self,
        obj: np.ndarray,
        *,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
        variables: Any = None,
        skip_non_horizontal: bool = True,
        chunk_size: int | None | object = _USE_INSTANCE_CHUNK_SIZE,
        num_threads: int | None = None,
    ) -> np.ndarray: ...

    def apply(
        self,
        obj: Any,
        *,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
        variables: Any = None,
        skip_non_horizontal: bool = True,
        chunk_size: int | None | object = _USE_INSTANCE_CHUNK_SIZE,
        num_threads: int | None = None,
    ) -> Any:
        """Apply this regridder to an ``xarray.DataArray``, ``xarray.Dataset``, NumPy array, or Dask array."""
        with scoped_threads(num_threads):
            if is_xarray(obj):
                if is_dataset(obj):
                    return self.regrid_dataset(
                        obj,
                        variables=variables,
                        keep_attrs=keep_attrs,
                        skip_non_horizontal=skip_non_horizontal,
                        chunk_size=chunk_size,
                        num_threads=num_threads,
                    )
                if is_dataarray(obj):
                    return self.regrid_data_array(
                        obj,
                        keep_attrs=keep_attrs,
                        chunk_size=chunk_size,
                        num_threads=num_threads,
                    )
            return self.regrid_values(obj, axis=axis, chunk_size=chunk_size, num_threads=num_threads)

    @overload
    def __call__(
        self,
        obj: xr.DataArray,
        *,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
        variables: Any = None,
        skip_non_horizontal: bool = True,
        chunk_size: int | None | object = _USE_INSTANCE_CHUNK_SIZE,
        num_threads: int | None = None,
    ) -> xr.DataArray: ...

    @overload
    def __call__(
        self,
        obj: xr.Dataset,
        *,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
        variables: Any = None,
        skip_non_horizontal: bool = True,
        chunk_size: int | None | object = _USE_INSTANCE_CHUNK_SIZE,
        num_threads: int | None = None,
    ) -> xr.Dataset: ...

    @overload
    def __call__(
        self,
        obj: np.ndarray,
        *,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
        variables: Any = None,
        skip_non_horizontal: bool = True,
        chunk_size: int | None | object = _USE_INSTANCE_CHUNK_SIZE,
        num_threads: int | None = None,
    ) -> np.ndarray: ...

    def __call__(
        self,
        obj: Any,
        *,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
        variables: Any = None,
        skip_non_horizontal: bool = True,
        chunk_size: int | None | object = _USE_INSTANCE_CHUNK_SIZE,
        num_threads: int | None = None,
    ) -> Any:
        """Callable shortcut dispatching to :meth:`regrid_data_array`, :meth:`regrid_dataset`, or :meth:`regrid_values`."""
        return self.apply(
            obj,
            axis=axis,
            keep_attrs=keep_attrs,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )

    def apply_values(
        self,
        values,
        *,
        axis: int | tuple[int, ...] = -1,
        chunk_size: int | None | object = _USE_INSTANCE_CHUNK_SIZE,
        num_threads: int | None = None,
    ):
        """Alias for :meth:`regrid_values`."""
        return self.regrid_values(
            values,
            axis=axis,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )

    def _is_csr_vector_supported(self) -> bool:
        if self._fpw is not None:
            return not self._fpw.is_stencil_monotonic
        if (
            self.method == "linear"
            and isinstance(self.source_grid, GaussianGrid)
            and isinstance(self.target_grid, GaussianGrid)
        ):
            return False
        if self.method in {"masked", "cubic_qm", "weno", "conservative_2nd"}:
            return False
        if self.method == "quadratic12" and bool(self.method_kwargs.get("shape_preserving", False)):
            return False
        if self.method == "conservative" and int(self.method_kwargs.get("order", 1)) == 2:
            return False
        if self.method == "conservative" and (
            self.method_kwargs.get("stat") is not None
            or self.method_kwargs.get("quantile") is not None
        ):
            stat = self.method_kwargs.get("stat")
            norm_stat = None if stat is None else str(stat).strip().lower().replace("-", "_")
            if norm_stat not in {"weighted_mean", "weighted", "area_mean", "gridbox_average"}:
                return False
        if self.method == "conservative" and self.method_kwargs.get("property_preservation") not in (None, "none", "off"):
            return False
        if self.method == "voronoi":
            stat = self.method_kwargs.get("stat")
            norm_stat = None if stat is None else str(stat).strip().lower().replace("-", "_")
            if norm_stat not in _LINEAR_VORONOI_STATS:
                return False
        if any(k in self.method_kwargs for k in ("src_mask", "source_mask", "target_mask")):
            return False
        return True

    def _prepare_vector_mask_arg(
        self,
        raw_mask,
        *,
        expected_shape: tuple[int, ...],
        leading_shape: tuple[int, ...],
        n_src: int,
    ) -> np.ndarray | None:
        if raw_mask is None:
            return None
        mask_arr = np.ascontiguousarray(np.asarray(raw_mask, dtype=bool))
        if mask_arr.shape == expected_shape or mask_arr.shape == (n_src,):
            return mask_arr.reshape((n_src,))
        nfields = 1 if not leading_shape else int(np.prod(leading_shape))
        if leading_shape and (
            mask_arr.shape == leading_shape + expected_shape or mask_arr.shape == (nfields, n_src)
        ):
            return mask_arr.reshape((nfields, n_src))
        raise ValueError(
            f"src_mask shape {mask_arr.shape} does not match source shape {expected_shape}"
        )

    def _get_vector_latlon_rad(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cached = getattr(self, "_vec_coord_cache", None)
        if cached is None:
            src_lats_rad, src_lons_rad = _target_latlon_rad_1d(self.source_grid)
            tgt_lats_rad, tgt_lons_rad = _target_latlon_rad_1d(self.target_grid)
            cached = (src_lats_rad, src_lons_rad, tgt_lats_rad, tgt_lons_rad)
            self._vec_coord_cache = cached
        return cached

    def _get_vector_rot_cos_sin(
        self,
        rotate_from_grid: bool,
        rotate_to_grid: bool,
    ) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        key = (bool(rotate_from_grid), bool(rotate_to_grid))
        if not key[0] and not key[1]:
            return None, None, None, None
        rot_cache = getattr(self, "_vec_rot_cache", None)
        if rot_cache is None:
            rot_cache = {}
            self._vec_rot_cache = rot_cache
        cached = rot_cache.get(key)
        if cached is None:
            from .vector import _grid_rotation_cos_sin_1d

            src_ca, src_sa = (
                _grid_rotation_cos_sin_1d(self.source_grid) if key[0] else (None, None)
            )
            tgt_ca, tgt_sa = (
                _grid_rotation_cos_sin_1d(self.target_grid) if key[1] else (None, None)
            )
            cached = (src_ca, src_sa, tgt_ca, tgt_sa)
            rot_cache[key] = cached
        return cached

    def _apply_vector_numpy(
        self,
        u,
        v,
        *,
        rotate_from_grid: bool = False,
        rotate_to_grid: bool = False,
        src_mask=None,
        axis: int | tuple[int, ...] = -1,
        chunk_size: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        from .vector import _load_vector_fn, _rotate_flat_pair

        u_arr = np.asarray(u)
        v_arr = np.asarray(v)
        expected_shape = _resolve_input_horiz_shape(u_arr.shape, self.source_shape, self.source_grid, axis)
        horizontal_ndim = len(expected_shape)
        u_m, leading_shape, moved_back = _move_horizontal_to_end(u_arr, expected_shape, axis)
        v_m, leading_shape_v, moved_back_v = _move_horizontal_to_end(v_arr, expected_shape, axis)
        if leading_shape != leading_shape_v or moved_back != moved_back_v:
            raise ValueError(
                f"u shape {u_arr.shape} does not match v shape {v_arr.shape} along axis={axis!r}"
            )

        work_dtype = (
            np.float32 if (u_arr.dtype == np.float32 and v_arr.dtype == np.float32) else np.float64
        )
        if not u_m.flags.c_contiguous or u_m.dtype != work_dtype:
            u_m = np.ascontiguousarray(u_m, dtype=work_dtype)
        if not v_m.flags.c_contiguous or v_m.dtype != work_dtype:
            v_m = np.ascontiguousarray(v_m, dtype=work_dtype)

        n_src = int(np.prod(expected_shape))
        target_shape = self.target_shape
        n_tgt = int(np.prod(target_shape))
        u_flat = u_m.reshape((n_src,)) if not leading_shape else u_m.reshape((-1, n_src))
        v_flat = v_m.reshape((n_src,)) if not leading_shape else v_m.reshape((-1, n_src))

        raw_mask = src_mask if src_mask is not None else self.method_kwargs.get(
            "src_mask", self.method_kwargs.get("source_mask")
        )
        mask_arg = self._prepare_vector_mask_arg(
            raw_mask,
            expected_shape=expected_shape,
            leading_shape=leading_shape,
            n_src=n_src,
        )
        if leading_shape and 0 in leading_shape:
            u_res = np.empty(leading_shape + target_shape, dtype=work_dtype)
            v_res = np.empty(leading_shape + target_shape, dtype=work_dtype)
            if moved_back is None:
                return u_res, v_res
            return (
                _move_horizontal_from_end(u_res, target_shape, moved_back, horizontal_ndim),
                _move_horizontal_from_end(v_res, target_shape, moved_back, horizontal_ndim),
            )

        if leading_shape and 0 in leading_shape:
            u_res = np.empty(leading_shape + target_shape, dtype=work_dtype)
            v_res = np.empty(leading_shape + target_shape, dtype=work_dtype)
            if moved_back is None:
                return u_res, v_res
            return (
                _move_horizontal_from_end(u_res, target_shape, moved_back, horizontal_ndim),
                _move_horizontal_from_end(v_res, target_shape, moved_back, horizontal_ndim),
            )

        src_lats_rad, src_lons_rad, tgt_lats_rad, tgt_lons_rad = self._get_vector_latlon_rad()
        src_ca, src_sa, tgt_ca, tgt_sa = self._get_vector_rot_cos_sin(
            rotate_from_grid, rotate_to_grid
        )

        if self._is_csr_vector_supported():
            row_ptr, col_idx, weights, _ = self.to_csr_buffers()
            fn = _load_vector_fn("apply_weights_csr_vector")
            u_out_flat, v_out_flat = fn(
                u_flat,
                v_flat,
                row_ptr,
                col_idx,
                weights,
                n_src,
                src_lats_rad,
                src_lons_rad,
                tgt_lats_rad,
                tgt_lons_rad,
                src_mask=mask_arg,
                missing_mode=self._effective_csr_missing_mode(),
                src_cos_alpha=src_ca,
                src_sin_alpha=src_sa,
                tgt_cos_alpha=tgt_ca,
                tgt_sin_alpha=tgt_sa,
            )
            u_out_arr = np.asarray(u_out_flat)
            v_out_arr = np.asarray(v_out_flat)
        else:
            if src_ca is not None and src_sa is not None:
                u_flat, v_flat = _rotate_flat_pair(u_flat, v_flat, src_ca, src_sa, inverse=True)
            uv_to_cart = _load_vector_fn("uv_to_cartesian_3d")
            cart_to_uv = _load_vector_fn("cartesian_3d_to_uv")
            vx_flat, vy_flat, vz_flat = uv_to_cart(u_flat, v_flat, src_lats_rad, src_lons_rad)
            vx_arr = np.asarray(vx_flat)
            vy_arr = np.asarray(vy_flat)
            vz_arr = np.asarray(vz_flat)
            if mask_arg is not None:
                nan_val = work_dtype(np.nan)
                inv_mask = ~mask_arg
                vx_arr = np.where(inv_mask, nan_val, vx_arr)
                vy_arr = np.where(inv_mask, nan_val, vy_arr)
                vz_arr = np.where(inv_mask, nan_val, vz_arr)
            nfields = 1 if not leading_shape else int(np.prod(leading_shape))
            stacked_src = np.stack(
                [
                    vx_arr.reshape((nfields, *expected_shape)),
                    vy_arr.reshape((nfields, *expected_shape)),
                    vz_arr.reshape((nfields, *expected_shape)),
                ],
                axis=0,
            ).reshape((3 * nfields, *expected_shape))
            out_stacked = np.asarray(
                self.regrid_values(stacked_src, axis=-1, chunk_size=chunk_size)
            ).reshape((3, nfields, n_tgt))
            if not leading_shape:
                vx_out, vy_out, vz_out = out_stacked[0, 0], out_stacked[1, 0], out_stacked[2, 0]
            else:
                vx_out, vy_out, vz_out = out_stacked[0], out_stacked[1], out_stacked[2]
            u_out_flat, v_out_flat = cart_to_uv(vx_out, vy_out, vz_out, tgt_lats_rad, tgt_lons_rad)
            u_out_arr = np.asarray(u_out_flat)
            v_out_arr = np.asarray(v_out_flat)
            if tgt_ca is not None and tgt_sa is not None:
                u_out_arr, v_out_arr = _rotate_flat_pair(
                    u_out_arr, v_out_arr, tgt_ca, tgt_sa, inverse=False
                )

        if isinstance(self.target_grid, ProjectedGrid) and self.target_grid.projection == "space_view":
            disk_flat = self.target_grid.earth_disk_mask().reshape(-1)
            if not bool(disk_flat.all()):
                nan_v = work_dtype(np.nan)
                b_disk = disk_flat if not leading_shape else disk_flat.reshape((1, -1))
                u_out_arr = np.where(b_disk, u_out_arr, nan_v)
                v_out_arr = np.where(b_disk, v_out_arr, nan_v)

        u_res = u_out_arr.reshape(leading_shape + target_shape)
        v_res = v_out_arr.reshape(leading_shape + target_shape)
        if moved_back is None:
            return u_res, v_res
        return (
            _move_horizontal_from_end(u_res, target_shape, moved_back, horizontal_ndim),
            _move_horizontal_from_end(v_res, target_shape, moved_back, horizontal_ndim),
        )

    def _regrid_dask_vector(
        self,
        u,
        v,
        *,
        rotate_from_grid: bool = False,
        rotate_to_grid: bool = False,
        src_mask=None,
        axis: int | tuple[int, ...] = -1,
        chunk_size: int | None = None,
        num_threads: int | None = None,
    ):
        import dask.array as da

        expected_shape = self.source_shape
        horizontal_ndim = len(expected_shape)
        axes_u = _resolve_horizontal_axes(u, expected_shape, axis)
        axes_v = _resolve_horizontal_axes(v, expected_shape, axis)
        if axes_u != axes_v or u.shape != v.shape:
            raise ValueError(
                f"u shape {u.shape} (axes={axes_u}) must match v shape {v.shape} (axes={axes_v})"
            )

        leading_axes = tuple(i for i in range(u.ndim) if i not in axes_u)
        perm = leading_axes + axes_u
        if perm != tuple(range(u.ndim)):
            u_moved = u.transpose(perm)
            v_moved = v.transpose(perm)
            moved_back: tuple[int, ...] | None = axes_u
        else:
            u_moved = u
            v_moved = v
            moved_back = None

        horiz_start = u_moved.ndim - horizontal_ndim
        rechunk_u = {ax: -1 for ax in range(horiz_start, u_moved.ndim) if len(u_moved.chunks[ax]) > 1}
        if rechunk_u:
            u_moved = u_moved.rechunk(rechunk_u)
        rechunk_v = {ax: -1 for ax in range(horiz_start, v_moved.ndim) if len(v_moved.chunks[ax]) > 1}
        if rechunk_v:
            v_moved = v_moved.rechunk(rechunk_v)
        if u_moved.chunks[:horiz_start] != v_moved.chunks[:horiz_start]:
            v_moved = v_moved.rechunk(u_moved.chunks[:horiz_start] + (-1,) * horizontal_ndim)

        work_dtype = (
            np.float32
            if (np.dtype(u_moved.dtype) == np.float32 and np.dtype(v_moved.dtype) == np.float32)
            else np.float64
        )
        target_shape = self.target_shape
        target_ndim = len(target_shape)
        leading_chunks = u_moved.chunks[:horiz_start]
        out_chunks = ((2,),) + leading_chunks + tuple((int(dim),) for dim in target_shape)

        uv = da.stack([u_moved, v_moved], axis=0).rechunk({0: -1})
        horiz_start_uv = uv.ndim - horizontal_ndim
        drop_axis = list(range(horiz_start_uv, uv.ndim))
        new_axis = list(range(horiz_start_uv, horiz_start_uv + target_ndim))

        mask_arr = None if src_mask is None else np.ascontiguousarray(np.asarray(src_mask, dtype=bool))
        out = da.map_blocks(
            _dask_regrid_vector_block,
            uv,
            regridder=self,
            rotate_from_grid=rotate_from_grid,
            rotate_to_grid=rotate_to_grid,
            src_mask=mask_arr,
            chunk_size=chunk_size,
            num_threads=num_threads,
            dtype=work_dtype,
            chunks=out_chunks,
            drop_axis=drop_axis,
            new_axis=new_axis,
            meta=np.empty((), dtype=work_dtype),
        )
        u_out = out[0]
        v_out = out[1]
        if moved_back is None:
            return u_out, v_out

        leading_count = len(leading_axes)
        input_ndim = leading_count + horizontal_ndim
        source_axes = tuple(a if a >= 0 else a + input_ndim for a in moved_back)
        leading_source_axes = [a for a in range(input_ndim) if a not in source_axes]
        result_axis_by_label = dict(zip(leading_source_axes, range(leading_count)))
        target_result_axes = list(range(leading_count, u_out.ndim))
        insert_at = min(source_axes)
        desired_labels: list[tuple[str, int]] = []
        inserted_target = False
        for ax_idx in range(input_ndim):
            if ax_idx == insert_at:
                desired_labels.extend(("target", idx) for idx in range(target_ndim))
                inserted_target = True
            if ax_idx not in source_axes:
                desired_labels.append(("leading", ax_idx))
        if not inserted_target:
            desired_labels.extend(("target", idx) for idx in range(target_ndim))
        output_order = [
            target_result_axes[val] if kind == "target" else result_axis_by_label[val]
            for kind, val in desired_labels
        ]
        return u_out.transpose(output_order), v_out.transpose(output_order)

    def _apply_vector_array(
        self,
        u,
        v,
        *,
        rotate_from_grid: bool = False,
        rotate_to_grid: bool = False,
        src_mask=None,
        axis: int | tuple[int, ...] = -1,
        chunk_size: int | None = None,
        num_threads: int | None = None,
    ):
        with scoped_threads(num_threads):
            if _is_dask_array(u) or _is_dask_array(v):
                import dask.array as da

                u_da = u if _is_dask_array(u) else da.from_array(np.asarray(u), chunks="auto")
                v_da = v if _is_dask_array(v) else da.from_array(np.asarray(v), chunks="auto")
                return self._regrid_dask_vector(
                    u_da,
                    v_da,
                    rotate_from_grid=rotate_from_grid,
                    rotate_to_grid=rotate_to_grid,
                    src_mask=src_mask,
                    axis=axis,
                    chunk_size=chunk_size,
                    num_threads=num_threads,
                )
            return self._apply_vector_numpy(
                u,
                v,
                rotate_from_grid=rotate_from_grid,
                rotate_to_grid=rotate_to_grid,
                src_mask=src_mask,
                axis=axis,
                chunk_size=chunk_size,
            )

    def apply_vector(
        self,
        u,
        v=None,
        *,
        u_name: str | None = None,
        v_name: str | None = None,
        rotate_from_grid: bool = False,
        rotate_to_grid: bool = False,
        src_mask=None,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
        skip_non_horizontal: bool = True,
        chunk_size: int | None | object = _USE_INSTANCE_CHUNK_SIZE,
        num_threads: int | None = None,
    ):
        """Regrid horizontal vector wind fields ``(u, v)`` in 3D spherical Cartesian space.

        Reuses precomputed or ``mmap``ped ``.fpw`` CSR weights via the fused Rust
        ``apply_weights_csr_vector`` kernel when available, supports lazy ``dask.array``
        inputs via ``map_blocks``, and preserves CF metadata & ``grid_mapping`` hygiene
        for ``xarray.DataArray`` and ``xarray.Dataset`` inputs.
        """
        with scoped_threads(num_threads):
            resolved_chunk_size = self._resolve_chunk_size(chunk_size)

            if is_dataset(u):
                if v is not None:
                    raise ValueError("pass v=None when u is an xarray.Dataset")
                from .vector import _resolve_dataset_vector_pair

                xr_mod = import_xarray()
                un, vn = _resolve_dataset_vector_pair(u, u_name, v_name)
                u_out_da, v_out_da = self.apply_vector(
                    u[un],
                    u[vn],
                    rotate_from_grid=rotate_from_grid,
                    rotate_to_grid=rotate_to_grid,
                    src_mask=src_mask,
                    keep_attrs=keep_attrs,
                    chunk_size=resolved_chunk_size,
                    num_threads=num_threads,
                )
                if keep_attrs:
                    ds_attrs = clear_grid_grib_attrs(u.attrs)
                    ds_attrs = update_target_grid_attrs(ds_attrs, self.target_grid)
                    ds_attrs = append_history(
                        ds_attrs,
                        format_regrid_history(
                            source_grid=self.source_grid,
                            target_grid=self.target_grid,
                            method=f"{self.method}:vector_3d",
                            ntrunc=self.ntrunc,
                            chunk_size=resolved_chunk_size,
                            variables=[un, vn],
                        ),
                    )
                else:
                    ds_attrs = {}
                out = xr_mod.Dataset(attrs=ds_attrs)
                src_hnames = set(self.source_dims) | {
                    "values",
                    "latitude",
                    "longitude",
                    "lat",
                    "lon",
                    "y",
                    "x",
                }
                referenced = _referenced_grid_mapping_names(u)
                for name, coord in u.coords.items():
                    if not set(coord.dims).isdisjoint(src_hnames):
                        continue
                    if coord.ndim == 0 and is_grid_mapping_coord(
                        name, coord, referenced_names=referenced
                    ):
                        continue
                    out.coords[name] = getattr(coord, "variable", coord)
                out[un] = u_out_da
                out[vn] = v_out_da
                if skip_non_horizontal:
                    for name, da in u.data_vars.items():
                        if name not in (un, vn) and not _has_horizontal_dims_for_grid(da, self.source_grid):
                            if is_grid_mapping_coord(name, da, referenced_names=referenced):
                                continue
                            nh = _strip_grid_mapping_coords(da, referenced_names=referenced)
                            if not keep_attrs:
                                nh = nh.copy(deep=False)
                                nh.attrs = {}
                            out[name] = nh
                return out

            if is_dataarray(u) or is_dataarray(v):
                if not (is_dataarray(u) and is_dataarray(v)):
                    raise TypeError("u and v must both be xarray.DataArray")
                hdims, leading_dims = _extract_da_horiz_dims(u, self.source_grid)
                target_order = (*leading_dims, *hdims)
                if set(v.dims) != set(target_order):
                    raise ValueError(f"v dims {v.dims} do not match u dims {u.dims}")
                u_t = u if u.dims == target_order else u.transpose(*target_order)
                v_t = v if v.dims == target_order else v.transpose(*target_order)
                if u_t.shape != v_t.shape:
                    raise ValueError(f"u shape {u_t.shape} does not match v shape {v_t.shape}")

                is_dask = _is_dask_xarray(u_t) or _is_dask_xarray(v_t)
                u_data = u_t.data if is_dask else np.asarray(u_t.values)
                v_data = v_t.data if is_dask else np.asarray(v_t.values)
                mask_in = src_mask
                if is_dataarray(src_mask):
                    if set(src_mask.dims) == set(target_order):
                        mask_in = np.asarray(
                            (src_mask if src_mask.dims == target_order else src_mask.transpose(*target_order)).values
                        )
                    elif set(src_mask.dims) == set(hdims):
                        mask_in = np.asarray(
                            (src_mask if src_mask.dims == hdims else src_mask.transpose(*hdims)).values
                        )
                    else:
                        mask_in = np.asarray(src_mask.values)

                u_out_arr, v_out_arr = self._apply_vector_array(
                    u_data,
                    v_data,
                    rotate_from_grid=rotate_from_grid,
                    rotate_to_grid=rotate_to_grid,
                    src_mask=mask_in,
                    axis=-1,
                    chunk_size=resolved_chunk_size,
                    num_threads=num_threads,
                )

                xr_mod = import_xarray()
                out_dims = tuple(leading_dims) + self.target_dims
                coords = _leading_coords(u_t, leading_dims)
                coords.update(self.target_coords)
                hist_entry = format_regrid_history(
                    source_grid=self.source_grid,
                    target_grid=self.target_grid,
                    method=f"{self.method}:vector_3d",
                    ntrunc=self.ntrunc,
                    chunk_size=resolved_chunk_size,
                )

                def _build_da(src_da: xr.DataArray, out_arr) -> xr.DataArray:
                    attrs = self._build_vector_da_attrs(
                        src_da.attrs,
                        keep_attrs=keep_attrs,
                        rotate_to_grid=rotate_to_grid,
                        hist_entry=hist_entry,
                    )
                    return xr_mod.DataArray(
                        out_arr,
                        dims=out_dims,
                        coords=coords,
                        name=src_da.name,
                        attrs=attrs,
                    )

                return _build_da(u_t, u_out_arr), _build_da(v_t, v_out_arr)

            if v is None:
                raise ValueError("v is required when u is an array")
            return self._apply_vector_array(
                u,
                v,
                rotate_from_grid=rotate_from_grid,
                rotate_to_grid=rotate_to_grid,
                src_mask=src_mask,
                axis=axis,
                chunk_size=resolved_chunk_size,
                num_threads=num_threads,
            )

    def _align_dask_dataarray_chunks(
        self,
        obj: xr.DataArray,
        *,
        chunks=None,
        batch_size: int | None = None,
    ) -> xr.DataArray:
        from .zarr_io import _resolve_outer_chunk_sizes

        hdims, leading_dims = _extract_da_horiz_dims(obj, self.source_grid)
        rechunk_map: dict[str, int] = {}
        for h in hdims:
            if obj.chunks is not None and len(obj.chunksizes[h]) > 1:
                rechunk_map[h] = -1
        if leading_dims and (chunks is not None or batch_size is not None):
            leading_shape = tuple(int(obj.sizes[d]) for d in leading_dims)
            eff_sizes = _resolve_outer_chunk_sizes(
                tuple(leading_dims),
                leading_shape,
                chunks=chunks,
                batch_size=batch_size,
                default_batch=self.chunk_size or DEFAULT_CHUNK_SIZE,
            )
            for d, csz in zip(leading_dims, eff_sizes):
                if chunks is not None or d == leading_dims[0] or csz < obj.sizes[d]:
                    rechunk_map[d] = csz
            for h in hdims:
                rechunk_map[h] = -1
        return obj.chunk(rechunk_map) if rechunk_map else obj

    def _regrid_da_chunked_eager(
        self,
        obj: xr.DataArray,
        *,
        chunks=None,
        batch_size: int | None = None,
        keep_attrs: bool = True,
        chunk_size: int | None = None,
    ) -> xr.DataArray:
        from .zarr_io import _iter_dim_slices, _resolve_outer_chunk_sizes

        hdims, leading_dims = _extract_da_horiz_dims(obj, self.source_grid)
        if not leading_dims or any(int(obj.sizes[d]) == 0 for d in leading_dims):
            return self.regrid_data_array(obj, keep_attrs=keep_attrs, chunk_size=chunk_size)

        leading_shape = tuple(int(obj.sizes[d]) for d in leading_dims)
        default_batch = chunk_size if isinstance(chunk_size, int) and chunk_size > 0 else DEFAULT_CHUNK_SIZE
        outer_chunks = _resolve_outer_chunk_sizes(
            tuple(leading_dims),
            leading_shape,
            chunks=chunks,
            batch_size=batch_size,
            default_batch=default_batch,
        )
        target_order = (*leading_dims, *hdims)
        out_arr: np.ndarray | None = None
        for slice_tuple in _iter_dim_slices(leading_shape, outer_chunks):
            sub = obj.isel(dict(zip(leading_dims, slice_tuple)))
            if sub.dims != target_order:
                sub = sub.transpose(*target_order)
            chunk_out = self.regrid_values(
                np.asarray(sub.values),
                axis=-1,
                chunk_size=chunk_size,
            )
            if out_arr is None:
                out_arr = np.empty(leading_shape + self.target_shape, dtype=chunk_out.dtype)
            out_arr[slice_tuple] = chunk_out

        assert out_arr is not None
        xr = import_xarray()
        out_dims = tuple(leading_dims) + self.target_dims
        coords = _leading_coords(obj, leading_dims)
        coords.update(self.target_coords)
        attrs = self._build_scalar_da_attrs(obj.attrs, keep_attrs=keep_attrs, chunk_size=chunk_size)
        return xr.DataArray(out_arr, dims=out_dims, coords=coords, name=obj.name, attrs=attrs)

    def _apply_vector_da_chunked_eager(
        self,
        u: xr.DataArray,
        v: xr.DataArray,
        *,
        chunks=None,
        batch_size: int | None = None,
        rotate_from_grid: bool = False,
        rotate_to_grid: bool = False,
        src_mask=None,
        keep_attrs: bool = True,
        chunk_size: int | None = None,
    ) -> tuple[xr.DataArray, xr.DataArray]:
        from .zarr_io import _iter_dim_slices, _resolve_outer_chunk_sizes

        hdims, leading_dims = _extract_da_horiz_dims(u, self.source_grid)
        target_order = (*leading_dims, *hdims)
        if set(v.dims) != set(target_order):
            raise ValueError(f"v dims {v.dims} do not match u dims {u.dims}")
        if not leading_dims or any(int(u.sizes[d]) == 0 for d in leading_dims):
            return self.apply_vector(
                u,
                v,
                rotate_from_grid=rotate_from_grid,
                rotate_to_grid=rotate_to_grid,
                src_mask=src_mask,
                keep_attrs=keep_attrs,
                chunk_size=chunk_size,
            )

        u_t = u if u.dims == target_order else u.transpose(*target_order)
        v_t = v if v.dims == target_order else v.transpose(*target_order)
        if u_t.shape != v_t.shape:
            raise ValueError(f"u shape {u_t.shape} does not match v shape {v_t.shape}")

        mask_is_leading = False
        mask_arr = src_mask
        if is_dataarray(src_mask):
            if set(src_mask.dims) == set(target_order):
                mask_arr = np.asarray(
                    (src_mask if src_mask.dims == target_order else src_mask.transpose(*target_order)).values
                )
                mask_is_leading = True
            elif set(src_mask.dims) == set(hdims):
                mask_arr = np.asarray(
                    (src_mask if src_mask.dims == hdims else src_mask.transpose(*hdims)).values
                )
            else:
                mask_arr = np.asarray(src_mask.values)
        elif src_mask is not None:
            mask_np = np.asarray(src_mask)
            if mask_np.shape == u_t.shape:
                mask_arr = mask_np
                mask_is_leading = True

        leading_shape = tuple(int(u_t.sizes[d]) for d in leading_dims)
        default_batch = chunk_size if isinstance(chunk_size, int) and chunk_size > 0 else DEFAULT_CHUNK_SIZE
        outer_chunks = _resolve_outer_chunk_sizes(
            tuple(leading_dims),
            leading_shape,
            chunks=chunks,
            batch_size=batch_size,
            default_batch=default_batch,
        )

        u_out_arr: np.ndarray | None = None
        v_out_arr: np.ndarray | None = None
        for slice_tuple in _iter_dim_slices(leading_shape, outer_chunks):
            idx = dict(zip(leading_dims, slice_tuple))
            u_sub = np.asarray(u_t.isel(idx).values)
            v_sub = np.asarray(v_t.isel(idx).values)
            sub_mask = mask_arr[slice_tuple] if mask_is_leading else mask_arr
            uc, vc = self._apply_vector_numpy(
                u_sub,
                v_sub,
                rotate_from_grid=rotate_from_grid,
                rotate_to_grid=rotate_to_grid,
                src_mask=sub_mask,
                axis=-1,
                chunk_size=chunk_size,
            )
            if u_out_arr is None:
                u_out_arr = np.empty(leading_shape + self.target_shape, dtype=uc.dtype)
                v_out_arr = np.empty(leading_shape + self.target_shape, dtype=vc.dtype)
            assert v_out_arr is not None
            u_out_arr[slice_tuple] = uc
            v_out_arr[slice_tuple] = vc

        assert u_out_arr is not None and v_out_arr is not None
        xr = import_xarray()
        out_dims = tuple(leading_dims) + self.target_dims
        coords = _leading_coords(u_t, leading_dims)
        coords.update(self.target_coords)
        hist_entry = format_regrid_history(
            source_grid=self.source_grid,
            target_grid=self.target_grid,
            method=f"{self.method}:vector_3d",
            ntrunc=self.ntrunc,
            chunk_size=chunk_size,
        )
        return (
            xr.DataArray(
                u_out_arr,
                dims=out_dims,
                coords=coords,
                name=u_t.name,
                attrs=self._build_vector_da_attrs(
                    u_t.attrs,
                    keep_attrs=keep_attrs,
                    rotate_to_grid=rotate_to_grid,
                    hist_entry=hist_entry,
                ),
            ),
            xr.DataArray(
                v_out_arr,
                dims=out_dims,
                coords=coords,
                name=v_t.name,
                attrs=self._build_vector_da_attrs(
                    v_t.attrs,
                    keep_attrs=keep_attrs,
                    rotate_to_grid=rotate_to_grid,
                    hist_entry=hist_entry,
                ),
            ),
        )

    def apply_chunked(
        self,
        obj,
        *,
        chunks=None,
        batch_size: int | None = None,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
        variables=None,
        skip_non_horizontal: bool = True,
        vector_pairs=None,
        rotate_from_grid: bool = False,
        rotate_to_grid: bool = False,
        src_mask=None,
        chunk_size: int | None | object = _USE_INSTANCE_CHUNK_SIZE,
        num_threads: int | None = None,
    ):
        """Regrid arrays, DataArrays, or Datasets in chunk-aligned outer batches.

        Keeps horizontal planes intact (``-1`` chunk) so native Rust kernels
        execute without splitting spatial stencils:

        * For Dask-backed arrays/xarray objects, aligns horizontal chunks to
          ``-1`` while preserving/applying non-horizontal ``chunks`` (or
          ``batch_size``) lazily via ``dask.array.map_blocks``.
        * For eager NumPy/xarray objects, streams slices along non-horizontal
          dimensions in bounded ``batch_size`` / ``chunks`` windows without
          requiring ``dask``.
        """
        from .zarr_io import (
            _iter_dim_slices,
            _resolve_outer_chunk_sizes,
            _select_dataset_plan,
        )

        with scoped_threads(num_threads):
            resolved_chunk_size = self._resolve_chunk_size(chunk_size)
            default_batch = (
                resolved_chunk_size
                if isinstance(resolved_chunk_size, int) and resolved_chunk_size > 0
                else DEFAULT_CHUNK_SIZE
            )

            if _is_dask_array(obj):
                axes = _resolve_horizontal_axes(obj, self.source_shape, axis)
                rechunk_spec: dict[int, int] = {
                    ax: -1 for ax in axes if len(obj.chunks[ax]) > 1
                }
                leading_axes = tuple(i for i in range(obj.ndim) if i not in axes)
                if leading_axes and (chunks is not None or batch_size is not None):
                    if isinstance(chunks, dict):
                        for ax_key, cval in chunks.items():
                            ax_i = int(ax_key)
                            ax_norm = ax_i + obj.ndim if ax_i < 0 else ax_i
                            if ax_norm not in axes:
                                rechunk_spec[ax_norm] = -1 if cval is None else int(cval)
                    elif isinstance(chunks, tuple):
                        if len(chunks) == obj.ndim:
                            for ax_norm in leading_axes:
                                cval = chunks[ax_norm]
                                rechunk_spec[ax_norm] = -1 if cval is None else int(cval)
                        elif len(chunks) == len(leading_axes):
                            for ax_norm, cval in zip(leading_axes, chunks):
                                rechunk_spec[ax_norm] = -1 if cval is None else int(cval)
                        else:
                            raise ValueError(
                                f"chunks tuple length {len(chunks)} does not match array ndim {obj.ndim}"
                            )
                    else:
                        leading_shape = tuple(int(obj.shape[ax]) for ax in leading_axes)
                        eff_sizes = _resolve_outer_chunk_sizes(
                            tuple(f"d{i}" for i in leading_axes),
                            leading_shape,
                            chunks=chunks,
                            batch_size=batch_size,
                            default_batch=default_batch,
                        )
                        for ax_norm, csz in zip(leading_axes, eff_sizes):
                            if chunks is not None or ax_norm == leading_axes[0] or csz < obj.shape[ax_norm]:
                                rechunk_spec[ax_norm] = csz
                    for ax in axes:
                        rechunk_spec[ax] = -1
                arr_dask = obj.rechunk(rechunk_spec) if rechunk_spec else obj
                return self.regrid_values(
                    arr_dask,
                    axis=axis,
                    chunk_size=resolved_chunk_size,
                    num_threads=num_threads,
                )

            if is_dataarray(obj):
                if vector_pairs is not None:
                    raise ValueError("vector_pairs is only supported for xarray.Dataset inputs")
                if _is_dask_xarray(obj):
                    aligned = self._align_dask_dataarray_chunks(
                        obj, chunks=chunks, batch_size=batch_size
                    )
                    return self.regrid_data_array(
                        aligned,
                        keep_attrs=keep_attrs,
                        chunk_size=resolved_chunk_size,
                        num_threads=num_threads,
                    )
                return self._regrid_da_chunked_eager(
                    obj,
                    chunks=chunks,
                    batch_size=batch_size,
                    keep_attrs=keep_attrs,
                    chunk_size=resolved_chunk_size,
                )

            if is_dataset(obj):
                xr = import_xarray()
                scalar_vars, pairs, non_horiz_vars, horiz_specs = _select_dataset_plan(
                    obj,
                    self,
                    variables=variables,
                    vector_pairs=vector_pairs,
                    skip_non_horizontal=skip_non_horizontal,
                )
                selected_all = [*scalar_vars, *(n for pair in pairs for n in pair)]
                if keep_attrs:
                    ds_attrs = clear_grid_grib_attrs(obj.attrs)
                    ds_attrs = update_target_grid_attrs(ds_attrs, self.target_grid)
                    ds_attrs = append_history(
                        ds_attrs,
                        format_regrid_history(
                            source_grid=self.source_grid,
                            target_grid=self.target_grid,
                            method=self.method if not pairs else f"{self.method}:chunked",
                            ntrunc=self.ntrunc,
                            chunk_size=resolved_chunk_size,
                            variables=selected_all,
                        ),
                    )
                else:
                    ds_attrs = {}
                out = xr.Dataset(attrs=ds_attrs)

                src_hnames = set(self.source_dims) | {
                    "values",
                    "latitude",
                    "longitude",
                    "lat",
                    "lon",
                    "y",
                    "x",
                }
                for hdims, _ in horiz_specs.values():
                    src_hnames.update(hdims)
                referenced = _referenced_grid_mapping_names(obj)
                for cname, coord in obj.coords.items():
                    if not set(coord.dims).isdisjoint(src_hnames):
                        continue
                    if coord.ndim == 0 and is_grid_mapping_coord(
                        cname, coord, referenced_names=referenced
                    ):
                        continue
                    out.coords[cname] = getattr(coord, "variable", coord)

                for name in scalar_vars:
                    da = obj[name]
                    if _is_dask_xarray(da):
                        aligned = self._align_dask_dataarray_chunks(
                            da, chunks=chunks, batch_size=batch_size
                        )
                        out[name] = self.regrid_data_array(
                            aligned,
                            keep_attrs=keep_attrs,
                            chunk_size=resolved_chunk_size,
                            num_threads=num_threads,
                        )
                    else:
                        out[name] = self._regrid_da_chunked_eager(
                            da,
                            chunks=chunks,
                            batch_size=batch_size,
                            keep_attrs=keep_attrs,
                            chunk_size=resolved_chunk_size,
                        )

                for u_name, v_name in pairs:
                    u_da = obj[u_name]
                    v_da = obj[v_name]
                    if _is_dask_xarray(u_da) or _is_dask_xarray(v_da):
                        u_aligned = (
                            self._align_dask_dataarray_chunks(u_da, chunks=chunks, batch_size=batch_size)
                            if _is_dask_xarray(u_da)
                            else u_da
                        )
                        v_aligned = (
                            self._align_dask_dataarray_chunks(v_da, chunks=chunks, batch_size=batch_size)
                            if _is_dask_xarray(v_da)
                            else v_da
                        )
                        u_out, v_out = self.apply_vector(
                            u_aligned,
                            v_aligned,
                            rotate_from_grid=rotate_from_grid,
                            rotate_to_grid=rotate_to_grid,
                            src_mask=src_mask,
                            keep_attrs=keep_attrs,
                            chunk_size=resolved_chunk_size,
                            num_threads=num_threads,
                        )
                    else:
                        u_out, v_out = self._apply_vector_da_chunked_eager(
                            u_da,
                            v_da,
                            chunks=chunks,
                            batch_size=batch_size,
                            rotate_from_grid=rotate_from_grid,
                            rotate_to_grid=rotate_to_grid,
                            src_mask=src_mask,
                            keep_attrs=keep_attrs,
                            chunk_size=resolved_chunk_size,
                        )
                    out[u_name] = u_out
                    out[v_name] = v_out

                for name in non_horiz_vars:
                    nh = _strip_grid_mapping_coords(obj[name], referenced_names=referenced)
                    if not keep_attrs:
                        nh = nh.copy(deep=False)
                        nh.attrs = {}
                    out[name] = nh
                return out

            # Eager NumPy / array-like path (zero Dask dependency)
            arr = np.asarray(obj)
            expected_shape = self.source_shape
            horizontal_ndim = len(expected_shape)
            moved, leading_shape, moved_back = _move_horizontal_to_end(arr, expected_shape, axis)
            if not leading_shape:
                return self.regrid_values(arr, axis=axis, chunk_size=resolved_chunk_size)
            if 0 in leading_shape:
                work_dtype = np.float32 if arr.dtype == np.float32 else np.float64
                empty_res = np.empty(leading_shape + self.target_shape, dtype=work_dtype)
                if moved_back is None:
                    return empty_res
                return _move_horizontal_from_end(
                    empty_res, self.target_shape, moved_back, horizontal_ndim
                )

            leading_axes = tuple(i for i in range(arr.ndim) if i not in _resolve_horizontal_axes(arr, expected_shape, axis))
            outer_chunks_in = chunks
            if isinstance(chunks, tuple):
                if len(chunks) == arr.ndim:
                    outer_chunks_in = tuple(chunks[ax] for ax in leading_axes)
                elif len(chunks) != len(leading_axes):
                    raise ValueError(
                        f"chunks tuple length {len(chunks)} does not match array ndim {arr.ndim}"
                    )
            elif isinstance(chunks, dict):
                outer_chunks_in = {
                    f"d{int(k) + arr.ndim if int(k) < 0 else int(k)}": v
                    for k, v in chunks.items()
                }
                dim_names = tuple(f"d{i}" for i in leading_axes)
            else:
                dim_names = tuple(f"d{i}" for i in range(len(leading_shape)))
            if not isinstance(chunks, dict):
                dim_names = tuple(f"d{i}" for i in range(len(leading_shape)))

            outer_chunk_sizes = _resolve_outer_chunk_sizes(
                dim_names,
                leading_shape,
                chunks=outer_chunks_in,
                batch_size=batch_size,
                default_batch=default_batch,
            )
            out_arr: np.ndarray | None = None
            for slice_tuple in _iter_dim_slices(leading_shape, outer_chunk_sizes):
                chunk_out = self.regrid_values(
                    moved[slice_tuple],
                    axis=-1,
                    chunk_size=resolved_chunk_size,
                )
                if out_arr is None:
                    out_arr = np.empty(leading_shape + self.target_shape, dtype=chunk_out.dtype)
                out_arr[slice_tuple] = chunk_out

            assert out_arr is not None
            if moved_back is None:
                return out_arr
            return _move_horizontal_from_end(out_arr, self.target_shape, moved_back, horizontal_ndim)

    def _resolve_chunk_size(self, chunk_size: int | None | object) -> int | None:
        if chunk_size is _USE_INSTANCE_CHUNK_SIZE:
            return self.chunk_size
        return chunk_size  # type: ignore[return-value]


def save_weights(regridder: Regridder, path: str | os.PathLike[str]) -> Path:
    """Save a :class:`Regridder`'s sparse CSR weight matrix to a binary ``.fpw`` file."""
    if not isinstance(regridder, Regridder):
        raise TypeError(f"save_weights expects a Regridder instance, got {type(regridder).__name__}")
    return regridder.save_weights(path)


def load_weights(
    path: str | os.PathLike[str],
    *,
    mmap: bool = True,
    verify_checksum: bool = True,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    chunk_size: int | None | object = _USE_INSTANCE_CHUNK_SIZE,
) -> Regridder:
    """Load a :class:`Regridder` from a binary ``.fpw`` weight file (read-only ``mmap`` by default)."""
    return Regridder.from_weights(
        path,
        mmap=mmap,
        verify_checksum=verify_checksum,
        missing_policy=missing_policy,
        nonlinear=nonlinear,
        chunk_size=chunk_size,
    )


def _ensure_grid(grid):
    return parse_grid(grid)


def _normalize_method(
    method: str,
    *,
    source_grid=None,
    target_grid=None,
) -> tuple[str, bool]:
    normalized = str(method).strip().lower().replace("-", "_")
    if normalized == "spectral":
        if source_grid is not None and target_grid is not None:
            if not (isinstance(source_grid, GaussianGrid) and isinstance(target_grid, GaussianGrid)):
                raise ValueError("method='spectral' only supports Gaussian O*/F*/N* grid pairs")
        return "linear", False
    implied_mono = normalized in {
        "fpint12_monotonic",
        "quadratic12_monotonic",
        "monotonic",
        "monotonic12",
    }
    aliases = {
        "4": "bilinear",
        "fpint4": "bilinear",
        "fpint4x": "bilinear",
        "12": "quadratic12",
        "fpint12": "quadratic12",
        "fpint12_monotonic": "quadratic12",
        "quadratic12_monotonic": "quadratic12",
        "monotonic": "quadratic12",
        "monotonic12": "quadratic12",
        "quadratic": "quadratic12",
        "bicubic_qm": "cubic_qm",
        "laqmlimiter": "cubic_qm",
        "cubic": "cubic_qm",
        "bicubic": "cubic_qm",
        "laitri_weno": "weno",
        "cubic_weno": "weno",
        "nearest_neighbour": "nearest",
        "nearest_neighbor": "nearest",
        "fpnear": "nearest",
        "nn": "nearest",
        "avg": "average",
        "fpavg": "average",
        "masked_average": "average",
        "gridbox": "conservative",
        "area_weighted": "conservative",
        "gridbox_statistics": "conservative",
        "gridbox_stats": "conservative",
        "conservative2": "conservative_2nd",
        "conservative2nd": "conservative_2nd",
        "gridbox_2nd": "conservative_2nd",
        "area_weighted_2nd": "conservative_2nd",
        "finite_element": "fe",
    }
    return aliases.get(normalized, normalized), implied_mono


def _horizontal_dims(grid) -> tuple[str, ...]:
    if isinstance(grid, CubedSphereGrid):
        return ("panel", "y", "x")
    if isinstance(grid, (ProjectedGrid, CurvilinearGrid)):
        return ("y", "x")
    if getattr(grid, "is_reduced", False) or len(_horizontal_shape(grid)) == 1:
        return ("values",)
    return ("latitude", "longitude")


def _extract_da_horiz_dims(obj: xr.DataArray, grid) -> tuple[tuple[str, ...], list[str]]:
    if isinstance(grid, CubedSphereGrid):
        return _extract_cubed_sphere_da_dims(obj, grid)
    shape = _horizontal_shape(grid)
    if len(shape) == 1:
        if isinstance(grid, GaussianGrid):
            hdim = _find_packed_dim(obj, grid)
            return (hdim,), [str(d) for d in obj.dims if d != hdim]
        size = shape[0]
        for dim in ("values", "cell", "cells", "pixel", "pixels", "node", "nodes", "rgrid", *obj.dims):
            if dim in obj.dims and obj.sizes[dim] == size:
                return (str(dim),), [str(d) for d in obj.dims if d != dim]
        raise ValueError(f"could not find 1D horizontal dimension of size {size} in {obj.dims}")

    candidates: tuple[tuple[str, str], ...]
    if isinstance(grid, (ProjectedGrid, CurvilinearGrid)):
        candidates = (("y", "x"), ("rlat", "rlon"), ("latitude", "longitude"), ("lat", "lon"))
    else:
        candidates = (("latitude", "longitude"), ("lat", "lon"))
    for d0, d1 in candidates:
        if d0 in obj.dims and d1 in obj.dims and (obj.sizes[d0], obj.sizes[d1]) == shape:
            return (d0, d1), [str(d) for d in obj.dims if d not in (d0, d1)]
    if obj.ndim >= 2 and obj.shape[-2:] == shape:
        hdims = (str(obj.dims[-2]), str(obj.dims[-1]))
        return hdims, [str(d) for d in obj.dims if str(d) not in hdims]
    raise ValueError(
        f"could not find 2D horizontal dimensions matching shape {shape} in {obj.dims}"
    )


def _has_horizontal_dims_for_grid(obj: xr.DataArray, grid) -> bool:
    try:
        _extract_da_horiz_dims(obj, grid)
        return True
    except ValueError:
        return False


def _apply_lon_shift_and_nextafter_deg(
    lons_deg: np.ndarray, *, lon0: float, nextafter_lon: bool
) -> np.ndarray:
    eff = np.mod(lons_deg - lon0, 360.0) if lon0 != 0.0 else lons_deg
    if nextafter_lon:
        eff = np.nextafter(eff, np.inf)
    return eff


def _target_latlon_rad_1d(
    grid, *, lon0: float = 0.0, nextafter_lon: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    if isinstance(grid, GaussianGrid):
        if grid.is_reduced:
            if lon0 == 0.0 and not nextafter_lon:
                return _packed_latlon_rad_2pi_ro(grid)
            lats_deg = _packed_latitudes_ro(grid)
            lons_deg = _apply_lon_shift_and_nextafter_deg(
                _packed_longitudes_ro(grid), lon0=lon0, nextafter_lon=nextafter_lon
            )
            return np.ascontiguousarray(np.deg2rad(lats_deg)), np.ascontiguousarray(
                np.deg2rad(lons_deg)
            )
        lats = np.deg2rad(_gaussian_latitudes_ecmwf_ro(grid.nlat))
        lons_deg = _apply_lon_shift_and_nextafter_deg(
            _regular_longitudes_ro(grid.work_nlon), lon0=lon0, nextafter_lon=nextafter_lon
        )
        lons = np.deg2rad(lons_deg)
        return np.repeat(lats, lons.size), np.tile(lons, lats.size)
    if isinstance(grid, RegularLatLonGrid):
        lats_deg, lons_deg = _regular_latlon_axes_ro(grid)
        lons_deg = _apply_lon_shift_and_nextafter_deg(
            lons_deg, lon0=lon0, nextafter_lon=nextafter_lon
        )
        return np.repeat(np.deg2rad(lats_deg), lons_deg.size), np.tile(
            np.deg2rad(lons_deg), lats_deg.size
        )
    if isinstance(grid, HealpixGrid):
        lats_rad, lons_rad = grid.latlon_rad()
        if lon0 != 0.0 or nextafter_lon:
            lons_deg = _apply_lon_shift_and_nextafter_deg(
                np.rad2deg(lons_rad), lon0=lon0, nextafter_lon=nextafter_lon
            )
            lons_rad = np.ascontiguousarray(np.deg2rad(lons_deg))
        return lats_rad, lons_rad
    if isinstance(grid, ProjectedGrid):
        lats_deg, lons_deg, _, _, _ = grid.latlon_and_rotation()
        lons_deg = _apply_lon_shift_and_nextafter_deg(
            lons_deg, lon0=lon0, nextafter_lon=nextafter_lon
        )
        return (
            np.ascontiguousarray(np.deg2rad(lats_deg).ravel()),
            np.ascontiguousarray(np.deg2rad(lons_deg).ravel()),
        )
    if isinstance(grid, CurvilinearGrid):
        lats_rad, lons_rad = grid.latlon_rad()
        if lon0 != 0.0 or nextafter_lon:
            lons_deg = _apply_lon_shift_and_nextafter_deg(
                np.rad2deg(lons_rad), lon0=lon0, nextafter_lon=nextafter_lon
            )
            lons_rad = np.deg2rad(lons_deg)
        return np.ascontiguousarray(lats_rad.ravel()), np.ascontiguousarray(lons_rad.ravel())
    if isinstance(grid, CubedSphereGrid):
        lats_rad, lons_rad = grid.latlon_rad()
        if lon0 != 0.0 or nextafter_lon:
            lons_deg = _apply_lon_shift_and_nextafter_deg(
                np.rad2deg(lons_rad), lon0=lon0, nextafter_lon=nextafter_lon
            )
            lons_rad = np.deg2rad(lons_deg)
        return np.ascontiguousarray(lats_rad.ravel()), np.ascontiguousarray(lons_rad.ravel())
    if isinstance(grid, UnstructuredGrid):
        lats_rad, lons_rad = grid.latlon_rad()
        if lon0 != 0.0 or nextafter_lon:
            lons_deg = _apply_lon_shift_and_nextafter_deg(
                np.rad2deg(lons_rad), lon0=lon0, nextafter_lon=nextafter_lon
            )
            lons_rad = np.ascontiguousarray(np.deg2rad(lons_deg))
        return np.ascontiguousarray(lats_rad), np.ascontiguousarray(lons_rad)
    raise TypeError(f"unsupported grid type: {type(grid).__name__}")


def _safe_latlon_rad_with_disk_mask(
    grid,
    *,
    lon0: float = 0.0,
    nextafter_lon: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    lats_rad, lons_rad = _target_latlon_rad_1d(grid, lon0=lon0, nextafter_lon=nextafter_lon)
    if isinstance(grid, ProjectedGrid) and grid.projection == "space_view":
        valid = np.isfinite(lats_rad) & np.isfinite(lons_rad)
        if not bool(valid.all()):
            return (
                np.where(valid, lats_rad, 0.0),
                np.where(valid, lons_rad, 0.0),
                valid,
            )
    return lats_rad, lons_rad, None


def _mask_csr_offdisk_rows(
    row_ptr: np.ndarray,
    col_idx: np.ndarray,
    weights: np.ndarray,
    shape: tuple[int, int],
    tgt_disk_mask: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    if tgt_disk_mask is None:
        return row_ptr, col_idx, weights, shape
    counts = np.diff(row_ptr)
    row_keep = tgt_disk_mask.astype(bool, copy=False)
    new_counts = np.where(row_keep, counts, 0)
    nnz_keep = np.repeat(row_keep, counts.astype(np.intp, copy=False))
    new_row_ptr = np.empty(row_ptr.size, dtype=row_ptr.dtype)
    new_row_ptr[0] = 0
    np.cumsum(new_counts, out=new_row_ptr[1:])
    return (
        new_row_ptr,
        np.ascontiguousarray(col_idx[nnz_keep]),
        np.ascontiguousarray(weights[nnz_keep]),
        shape,
    )


def _extract_csr_for_regridder(
    regridder: Regridder,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    src = regridder.source_grid
    tgt = regridder.target_grid
    method = regridder.method
    kw = dict(regridder.method_kwargs)

    # Reject non-linear / data-dependent methods cleanly.
    if method == "linear" and isinstance(src, GaussianGrid) and isinstance(tgt, GaussianGrid):
        raise ValueError(
            "spectral Gaussian regridding (method='linear'/'spectral' between Gaussian grids) "
            "operates in spherical harmonic space and has no static CSR spatial weight matrix; "
            "use a spatial method such as 'bilinear', 'quadratic12', 'nearest', 'average', or 'conservative'"
        )
    if method == "masked":
        raise ValueError(
            "method='masked' performs dynamic data-dependent masked fallback and has no static CSR weight matrix"
        )
    if method in {"cubic_qm", "weno"}:
        raise ValueError(
            f"method={method!r} is non-linear (data-dependent limiting/weights) and cannot be represented as a static CSR weight matrix"
        )
    if method == "quadratic12" and bool(kw.get("shape_preserving", False)):
        raise ValueError(
            "method='quadratic12' with shape_preserving/monotonic=True is non-linear (data-dependent clamping) "
            "and cannot be represented as a static CSR weight matrix"
        )
    if method == "conservative_2nd" or (method == "conservative" and int(kw.get("order", 1)) == 2):
        raise ValueError(
            "method='conservative_2nd' (order=2) uses gradient reconstruction/slope limiting; "
            "use method='conservative' (order=1) for static CSR weight extraction and .fpw persistence"
        )
    if "src_mask" in kw or "source_mask" in kw or "target_mask" in kw:
        raise ValueError(
            "runtime src_mask/target_mask in Regridder cannot be serialized into static CSR weights; "
            "encode missing cells as NaN at runtime or use src_lsm/tgt_lsm for unstructured coastal weighting"
        )

    # 1. Conservative (order=1)
    if method == "conservative":
        from .conservative import grid_to_conservative_spec

        pp = kw.get("property_preservation")
        if pp is not None and str(pp).strip().lower().replace("-", "_") not in {"none", "off"}:
            raise ValueError(
                f"conservative property_preservation={pp!r} is a non-linear data-dependent filter and has no static CSR weight matrix"
            )
        stat = kw.get("stat")
        if stat is not None or kw.get("quantile") is not None:
            norm_stat = None if stat is None else str(stat).strip().lower().replace("-", "_")
            if norm_stat not in {"weighted_mean", "weighted", "area_mean", "gridbox_average"}:
                raise ValueError(
                    f"conservative stat={stat!r} is a non-linear reduction and has no static CSR weight matrix; "
                    "use stat='weighted_mean' (or omit stat) for CSR extraction and .fpw persistence"
                )
        bad_kw = {
            k
            for k in kw
            if k
            not in {
                "order",
                "limiter",
                "property_preservation",
                "bounds",
                "min_val",
                "max_val",
                "stat",
                "quantile",
                "weighted_quantile",
                "disambiguate_max",
            }
        }
        if bad_kw:
            raise TypeError(f"unexpected kwargs for conservative CSR extraction: {sorted(bad_kw)}")
        src_spec = grid_to_conservative_spec(src)
        tgt_spec = grid_to_conservative_spec(tgt)
        if isinstance(src, CubedSphereGrid) or isinstance(tgt, CubedSphereGrid):
            return _load_rs_fn("csr_extract_cubed_sphere_conservative")(src_spec, tgt_spec)
        return _load_rs_fn("csr_extract_conservative")(src_spec, tgt_spec)

    # 2. Unstructured methods & Unstructured/Curvilinear/Projected/CubedSphere sources
    if (
        method in _UNSTRUCTURED_METHODS
        or isinstance(src, (UnstructuredGrid, CurvilinearGrid, ProjectedGrid, CubedSphereGrid))
    ):
        return _extract_unstructured_csr(src, tgt, method, kw)

    # 3. HEALPix source or target
    if isinstance(src, HealpixGrid) or isinstance(tgt, HealpixGrid):
        return _extract_healpix_csr(src, tgt, method, kw, polar_mode=regridder.polar_mode)

    # 4. Regular/Reduced Gaussian or RegularLatLon source -> any non-HEALPix target
    return _extract_regular_or_halo_csr(src, tgt, method, kw, polar_mode=regridder.polar_mode)


def _extract_unstructured_csr(
    src,
    tgt,
    method: str,
    kw: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    from .unstructured import _prepare_1d_f64_weights, _prepare_bool_1d_lsm

    eff_method = method
    if isinstance(src, (UnstructuredGrid, CurvilinearGrid, ProjectedGrid, CubedSphereGrid)) and method not in _UNSTRUCTURED_METHODS:
        if method in {"linear", "bilinear"} and (
            isinstance(src, (CurvilinearGrid, ProjectedGrid, CubedSphereGrid)) or src.has_connectivity
        ):
            eff_method = "fe"
        elif method == "nearest":
            eff_method = "knn"
            kw = dict(kw)
            kw.setdefault("pick", "nearest_lowest_index")
            kw.setdefault("weighting", "nearest_neighbour")
        else:
            raise ValueError(
                f"unstructured/curvilinear/projected/cubed-sphere source_grid does not support method={method!r}"
            )

    s_lats_rad, s_lons_rad, src_disk_mask = _safe_latlon_rad_with_disk_mask(src)
    t_lats_rad, t_lons_rad, tgt_disk_mask = _safe_latlon_rad_with_disk_mask(tgt)
    src_shape = _horizontal_shape(src)
    tgt_shape = _horizontal_shape(tgt)
    src_n = int(np.prod(src_shape))
    tgt_n = int(np.prod(tgt_shape))
    src_valid_idx = None if src_disk_mask is None else np.flatnonzero(src_disk_mask)

    if eff_method in {"knn", "k_nearest", "knearest", "nearest_lsm", "nearest_lsm_lowest_index"}:
        weighting = kw.get("weighting", "inverse_distance")
        if eff_method in {"nearest_lsm", "nearest_lsm_lowest_index"}:
            weighting = kw.get("weighting", eff_method)
        s_lsm = _prepare_bool_1d_lsm(
            kw.get("src_lsm"), expected_shape=src_shape, npoints=src_n, name="src_lsm"
        )
        t_lsm = _prepare_bool_1d_lsm(
            kw.get("tgt_lsm"), expected_shape=tgt_shape, npoints=tgt_n, name="tgt_lsm"
        )
        eff_s_lats = s_lats_rad if src_valid_idx is None else s_lats_rad[src_valid_idx]
        eff_s_lons = s_lons_rad if src_valid_idx is None else s_lons_rad[src_valid_idx]
        eff_s_lsm = s_lsm if (s_lsm is None or src_valid_idx is None) else s_lsm[src_valid_idx]
        rp, ci, ws, sh = _load_rs_fn("csr_extract_knn")(
            eff_s_lats,
            eff_s_lons,
            t_lats_rad,
            t_lons_rad,
            pick=kw.get("pick", "n_closest"),
            k=int(kw.get("k", 4)),
            radius_m=kw.get("radius_m"),
            weighting=weighting,
            weight_radius_m=kw.get("weight_radius_m"),
            power=kw.get("power"),
            sigma_m=kw.get("sigma_m"),
            delta_m=kw.get("delta_m"),
            src_lsm=eff_s_lsm,
            tgt_lsm=t_lsm,
            lsm_adjustment=float(kw.get("lsm_adjustment", 0.2)),
        )
        if src_valid_idx is not None:
            ci = np.ascontiguousarray(src_valid_idx[ci], dtype=ci.dtype)
            sh = (sh[0], src_n)
        return _mask_csr_offdisk_rows(rp, ci, ws, sh, tgt_disk_mask)

    if eff_method == "restructure":
        eff_s_lats = s_lats_rad if src_valid_idx is None else s_lats_rad[src_valid_idx]
        eff_s_lons = s_lons_rad if src_valid_idx is None else s_lons_rad[src_valid_idx]
        rp, ci, ws, sh = _load_rs_fn("csr_extract_restructure")(
            eff_s_lats,
            eff_s_lons,
            t_lats_rad,
            t_lons_rad,
            max_distance_m=kw.get("max_distance_m"),
        )
        if src_valid_idx is not None:
            ci = np.ascontiguousarray(src_valid_idx[ci], dtype=ci.dtype)
            sh = (sh[0], src_n)
        return _mask_csr_offdisk_rows(rp, ci, ws, sh, tgt_disk_mask)

    if eff_method in {"voronoi", "voronoi_statistics", "voronoi_stats"}:
        stat = kw.get("stat")
        norm_stat = None if stat is None else str(stat).strip().lower().replace("-", "_")
        if norm_stat not in _LINEAR_VORONOI_STATS:
            raise ValueError(
                f"voronoi stat={stat!r} is a non-linear reduction and has no static CSR weight matrix; "
                "use stat=None, 'mean', or 'weighted_mean'"
            )
        s_lsm = _prepare_bool_1d_lsm(
            kw.get("src_lsm"), expected_shape=src_shape, npoints=src_n, name="src_lsm"
        )
        t_lsm = _prepare_bool_1d_lsm(
            kw.get("tgt_lsm"), expected_shape=tgt_shape, npoints=tgt_n, name="tgt_lsm"
        )
        src_areas = kw.get("src_areas")
        src_weights = kw.get("src_weights")
        if (
            src_areas is None
            and src_weights is None
            and isinstance(src, (UnstructuredGrid, CurvilinearGrid))
            and src.cell_areas is not None
        ):
            src_areas = src.cell_areas
        elif (
            src_areas is None
            and src_weights is None
            and isinstance(src, CubedSphereGrid)
        ):
            src_areas = src.cell_areas()
        s_areas = _prepare_1d_f64_weights(
            src_areas, expected_shape=src_shape, npoints=src_n, name="src_areas"
        )
        s_weights = _prepare_1d_f64_weights(
            src_weights, expected_shape=src_shape, npoints=src_n, name="src_weights"
        )
        eff_s_lats = s_lats_rad if src_valid_idx is None else s_lats_rad[src_valid_idx]
        eff_s_lons = s_lons_rad if src_valid_idx is None else s_lons_rad[src_valid_idx]
        eff_s_areas = s_areas if (s_areas is None or src_valid_idx is None) else s_areas[src_valid_idx]
        eff_s_weights = s_weights if (s_weights is None or src_valid_idx is None) else s_weights[src_valid_idx]
        eff_s_lsm = s_lsm if (s_lsm is None or src_valid_idx is None) else s_lsm[src_valid_idx]
        rp, ci, ws, sh = _load_rs_fn("csr_extract_voronoi")(
            eff_s_lats,
            eff_s_lons,
            t_lats_rad,
            t_lons_rad,
            src_areas=eff_s_areas,
            src_weights=eff_s_weights,
            src_lsm=eff_s_lsm,
            tgt_lsm=t_lsm,
            max_distance_m=kw.get("max_distance_m"),
            fill_unassigned_nearest=kw.get("fill_unassigned_nearest"),
            mir_tie_tolerance_m=kw.get("mir_tie_tolerance_m"),
            lsm_weight_adjustment=kw.get("lsm_weight_adjustment"),
            disambiguate_max=kw.get("disambiguate_max"),
            mir_default=bool(kw.get("mir_default", False)),
        )
        if src_valid_idx is not None:
            ci = np.ascontiguousarray(src_valid_idx[ci], dtype=ci.dtype)
            sh = (sh[0], src_n)
        return _mask_csr_offdisk_rows(rp, ci, ws, sh, tgt_disk_mask)

    # FiniteElement ("fe" / "finite_element")
    from .unstructured import _resolve_fe_connectivity_kwargs

    conn = _resolve_fe_connectivity_kwargs(
        {"grid": src, "shape": src_shape, "valid_idx": src_valid_idx},
        triangles=kw.get("triangles"),
        quads=kw.get("quads"),
        cell_offsets=kw.get("cell_offsets"),
        cell_vertices=kw.get("cell_vertices"),
        ny=kw.get("ny"),
        nx=kw.get("nx"),
        periodic_x=kw.get("periodic_x"),
        tripolar_north=kw.get("tripolar_north"),
    )
    s_lsm = _prepare_bool_1d_lsm(
        kw.get("src_lsm"), expected_shape=src_shape, npoints=src_n, name="src_lsm"
    )
    t_lsm = _prepare_bool_1d_lsm(
        kw.get("tgt_lsm"), expected_shape=tgt_shape, npoints=tgt_n, name="tgt_lsm"
    )
    rp, ci, ws, sh = _load_rs_fn("csr_extract_fe")(
        s_lats_rad,
        s_lons_rad,
        t_lats_rad,
        t_lons_rad,
        triangles=conn["triangles"],
        quads=conn["quads"],
        cell_offsets=conn["cell_offsets"],
        cell_vertices=conn["cell_vertices"],
        ny=conn["ny"],
        nx=conn["nx"],
        periodic_x=bool(conn["periodic_x"]),
        tripolar_north=bool(conn["tripolar_north"]),
        src_lsm=s_lsm,
        tgt_lsm=t_lsm,
        quad_mode=str(kw.get("quad_mode", "isoparametric")),
        projection_fail=str(kw.get("projection_fail", "missing_value")),
        missing_mode=str(kw.get("missing_mode", "missing_if_heaviest")),
        lsm_weight_adjustment=float(kw.get("lsm_weight_adjustment", 0.0)),
        validate_mesh=bool(kw.get("validate_mesh", False)),
    )
    return _mask_csr_offdisk_rows(rp, ci, ws, sh, tgt_disk_mask)


def _extract_healpix_csr(
    src,
    tgt,
    method: str,
    kw: dict[str, Any],
    *,
    polar_mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    hp_method = "bilinear" if method == "linear" else method
    if hp_method not in {"bilinear", "nearest"}:
        raise ValueError(
            f"HEALPix CSR extraction supports 'bilinear', 'nearest', or 'conservative', got {method!r}"
        )
    if isinstance(src, HealpixGrid) and isinstance(tgt, HealpixGrid):
        return _load_rs_fn("csr_extract_healpix_to_healpix")(
            src.nside,
            tgt.nside,
            source_order=src.order,
            target_order=tgt.order,
            method=hp_method,
        )
    if isinstance(src, HealpixGrid):
        t_lats_rad, t_lons_rad, tgt_disk_mask = _safe_latlon_rad_with_disk_mask(tgt)
        rp, ci, ws, sh = _load_rs_fn("csr_extract_healpix")(
            src.nside,
            t_lats_rad,
            t_lons_rad,
            order=src.order,
            method=hp_method,
        )
        return _mask_csr_offdisk_rows(rp, ci, ws, sh, tgt_disk_mask)
    return _extract_regular_or_halo_csr(src, tgt, hp_method, kw, polar_mode=polar_mode)


def _extract_regular_or_halo_csr(
    src,
    tgt,
    method: str,
    kw: dict[str, Any],
    *,
    polar_mode: str,
    extract_stencil: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    eff_method = "bilinear" if method == "linear" else method
    if eff_method not in {"bilinear", "quadratic12", "nearest", "average"}:
        raise ValueError(
            f"method={method!r} does not have a static CSR matrix representation"
        )

    flip_lat = False
    flip_lon = False
    orig_nlat = 0
    orig_nlon = 0
    eff_nlon = 0
    lon0 = 0.0

    if isinstance(src, GaussianGrid):
        s_lats_rad = np.deg2rad(_gaussian_latitudes_ecmwf_ro(src.nlat))
        nloen = (
            _native_pl_i32(src)
            if src.is_reduced
            else np.full(src.nlat, src.work_nlon, dtype=np.int32)
        )
    elif isinstance(src, RegularLatLonGrid):
        lats_deg, lons_deg = _regular_latlon_axes_ro(src)
        orig_nlat = int(lats_deg.size)
        orig_nlon = int(lons_deg.size)
        if lats_deg.size >= 2 and lats_deg[1] > lats_deg[0]:
            flip_lat = True
            lats_deg = lats_deg[::-1].copy()
        if lons_deg.size >= 2 and lons_deg[1] < lons_deg[0]:
            flip_lon = True
            lons_deg = lons_deg[::-1].copy()
        if lons_deg.size >= 3 and np.isclose(abs(lons_deg[-1] - lons_deg[0]), 360.0, rtol=0.0, atol=1.0e-5):
            lons_deg = lons_deg[:-1]
        lon0 = float(lons_deg[0])
        eff_nlon = int(lons_deg.size)
        s_lats_rad = np.deg2rad(lats_deg)
        nloen = np.full(orig_nlat, eff_nlon, dtype=np.int32)
    else:  # pragma: no cover - defensive
        raise TypeError(f"unsupported source grid type {type(src).__name__}")

    t_lats_rad, t_lons_rad, tgt_disk_mask = _safe_latlon_rad_with_disk_mask(
        tgt,
        lon0=lon0,
        nextafter_lon=eff_method in {"nearest", "average"},
    )

    if extract_stencil and eff_method == "quadratic12":
        # RegularLatLon sources always execute on MaskedHorizontalPlan (slextpol polar rows).
        eff_polar = "slextpol" if isinstance(src, RegularLatLonGrid) else polar_mode
        row_ptr, col_idx, weights, shape = _load_rs_fn("stencil_extract_quadratic12_monotonic")(
            nloen,
            s_lats_rad,
            t_lats_rad,
            t_lons_rad,
            monotonic=True,
            polar_mode=eff_polar,
        )
    elif eff_method in {"bilinear", "quadratic12"}:
        # RegularLatLon sources always execute on MaskedHorizontalPlan (slextpol polar rows).
        eff_polar = "slextpol" if isinstance(src, RegularLatLonGrid) else polar_mode
        row_ptr, col_idx, weights, shape = _load_rs_fn("csr_extract_regular")(
            nloen,
            s_lats_rad,
            t_lats_rad,
            t_lons_rad,
            method=eff_method,
            monotonic=False,
            polar_mode=eff_polar,
        )
    else:
        kslwide = int(kw.get("average_radius", 1)) if eff_method == "average" else 1
        row_ptr, col_idx, weights, shape = _load_rs_fn("csr_extract_halo")(
            nloen,
            s_lats_rad,
            t_lats_rad,
            t_lons_rad,
            method=eff_method,
            kslwide=kslwide,
        )

    if flip_lat or flip_lon or (orig_nlon > 0 and eff_nlon != orig_nlon):
        r_norm = col_idx // eff_nlon
        c_norm = col_idx % eff_nlon
        r_orig = (orig_nlat - 1 - r_norm) if flip_lat else r_norm
        c_orig = (orig_nlon - 1 - c_norm) if flip_lon else c_norm
        col_idx = (r_orig * orig_nlon + c_orig).astype(np.uint32, copy=False)
        shape = (shape[0], orig_nlat * orig_nlon)

    if extract_stencil:
        if tgt_disk_mask is not None:
            row_keep = tgt_disk_mask.astype(bool, copy=False)
            weights_2d = np.array(weights, dtype=np.float64, copy=True).reshape((-1, 12))
            weights_2d[~row_keep, :] = 0.0
            weights = np.ascontiguousarray(weights_2d.reshape((-1,)))
        return row_ptr, col_idx, weights, shape

    return _mask_csr_offdisk_rows(row_ptr, col_idx, weights, shape, tgt_disk_mask)


__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "Regridder",
    "load_weights",
    "save_weights",
]
