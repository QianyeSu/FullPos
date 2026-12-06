"""Reusable ``Regridder`` across all supported grids, CSR weight persistence, and Dask."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from .._grid_utils import (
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
    _strip_grid_mapping_coords,
    is_grid_mapping_coord,
)
from .._xarray_compat import import_xarray, is_dataarray, is_dataset, is_xarray
from ..grids import (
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

_FAST_NON_DASK_MODULES = frozenset({"numpy", "builtins"})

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


def _is_dask_array(obj: Any) -> bool:
    """Return ``True`` if ``obj`` is a Dask array without eagerly importing ``dask``."""
    if type(obj).__module__ in _FAST_NON_DASK_MODULES:
        return False
    da_mod = sys.modules.get("dask.array")
    if da_mod is not None and isinstance(obj, da_mod.Array):
        return True
    return (
        hasattr(obj, "dask")
        and hasattr(obj, "chunks")
        and callable(getattr(obj, "map_blocks", None))
    )


def _is_dask_xarray(obj: Any) -> bool:
    """Return ``True`` if an xarray object holds Dask-backed data."""
    if is_dataarray(obj):
        return getattr(obj, "chunks", None) is not None or _is_dask_array(obj.data)
    if is_dataset(obj):
        return any(
            getattr(da, "chunks", None) is not None or _is_dask_array(da.data)
            for da in obj.data_vars.values()
        )
    return False


def _dask_regrid_block(
    block: np.ndarray,
    *,
    regridder: Regridder,
    chunk_size: int | None,
) -> np.ndarray:
    """Execute one concrete chunk inside ``dask.array.map_blocks``."""
    if block.size == 0:
        horiz_ndim = len(regridder.source_shape)
        leading_shape = block.shape[: block.ndim - horiz_ndim]
        work_dtype = np.float32 if block.dtype == np.float32 else np.float64
        return np.empty(leading_shape + regridder.target_shape, dtype=work_dtype)
    return regridder.regrid_values(block, axis=-1, chunk_size=chunk_size)


def _load_rs_fn(name: str):
    from .. import _ectrans

    return getattr(_ectrans, name)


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
        self.method, implied_mono = _normalize_method(
            method,
            source_grid=self.source_grid,
            target_grid=self.target_grid,
        )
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

    def close(self) -> None:
        """Close any open ``mmap`` handle backing this regridder."""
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
        if fpw is not None and fpw.path.is_file():
            return {
                "_fpw_path": str(fpw.path),
                "_fpw_mmap": fpw.mmap_enabled,
                "chunk_size": self.chunk_size,
                "missing_policy": self.missing_policy,
                "nonlinear": self.nonlinear,
                "missing_value": self.missing_value,
            }
        state = self.__dict__.copy()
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

    def to_csr_buffers(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
        """Extract or return CSR buffers ``(row_ptr, col_idx, weights, (n_tgt, n_src))``.

        Works without ``scipy`` installed. Raises ``ValueError`` for non-linear or
        data-dependent methods (``spectral``, ``masked``, ``cubic_qm``, ``weno``,
        ``conservative_2nd``, monotonic ``quadratic12``, or non-mean ``voronoi`` stats).
        """
        if self._fpw is not None:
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
        """Persist this regridder's CSR weights and metadata to a 64-byte-aligned ``.fpw`` file."""
        from .. import __version__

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
        expected_shape = self.source_shape
        horizontal_ndim = len(expected_shape)
        arr, leading_shape, moved_back = _move_horizontal_to_end(arr, expected_shape, axis)
        work_dtype = np.float32 if arr.dtype == np.float32 else np.float64
        if not arr.flags.c_contiguous or arr.dtype != work_dtype:
            arr = np.ascontiguousarray(arr, dtype=work_dtype)
        n_src = self._fpw.n_src
        flat = arr.reshape((n_src,)) if not leading_shape else arr.reshape((-1, n_src))
        csr_fn = _load_rs_fn("csr_apply_batch")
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
        target_shape = self.target_shape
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
        desired_labels = []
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
    ):
        """Regrid NumPy or lazy Dask array values using this object's configured grid pair."""
        resolved_chunk_size = self._resolve_chunk_size(chunk_size)
        if _is_dask_array(values):
            return self._regrid_dask_values(
                values, axis=axis, chunk_size=resolved_chunk_size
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
    ) -> xr.DataArray:
        """Regrid an ``xarray.DataArray`` (eager or Dask-backed) lazily if Dask-backed."""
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
        data_out = self.regrid_values(data_in, axis=-1, chunk_size=resolved_chunk_size)

        xr = import_xarray()
        out_dims = tuple(leading_dims) + self.target_dims
        coords = _leading_coords(obj, leading_dims)
        coords.update(self.target_coords)

        attrs = dict(obj.attrs) if keep_attrs else {}
        if isinstance(self.source_grid, GaussianGrid) and keep_attrs:
            attrs = preserve_source_grid_attrs(attrs, self.source_grid)
        attrs = update_target_grid_attrs(attrs, self.target_grid)
        if self.method != "linear" or not (
            isinstance(self.source_grid, GaussianGrid)
            and isinstance(self.target_grid, GaussianGrid)
        ):
            attrs["fullpos_regrid_method"] = self.method
        attrs = append_history(
            attrs,
            format_regrid_history(
                source_grid=self.source_grid,
                target_grid=self.target_grid,
                method=self.method,
                ntrunc=self.ntrunc,
                chunk_size=resolved_chunk_size,
            ),
        )
        return xr.DataArray(
            data_out,
            dims=out_dims,
            coords=coords,
            name=obj.name,
            attrs=attrs,
        )

    def regrid_dataset(
        self,
        obj: xr.Dataset,
        *,
        variables=None,
        keep_attrs: bool = True,
        skip_non_horizontal: bool = True,
        chunk_size: int | None | object = _USE_INSTANCE_CHUNK_SIZE,
    ) -> xr.Dataset:
        """Regrid an ``xarray.Dataset`` (eager or Dask-backed) using this regridder."""
        xr = import_xarray()
        selected = list(obj.data_vars) if variables is None else [str(v) for v in variables]
        missing = [name for name in selected if name not in obj.data_vars]
        if missing:
            raise KeyError(f"variables not found in dataset: {missing}")

        resolved_chunk_size = self._resolve_chunk_size(chunk_size)
        ds_attrs = clear_grid_grib_attrs(obj.attrs) if keep_attrs else {}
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
                da, keep_attrs=keep_attrs, chunk_size=resolved_chunk_size
            )

        if variables is None and skip_non_horizontal:
            for name, da in obj.data_vars.items():
                if name not in out.data_vars:
                    if is_grid_mapping_coord(name, da, referenced_names=referenced):
                        continue
                    out[name] = _strip_grid_mapping_coords(da, referenced_names=referenced)
        return out

    def apply(
        self,
        obj,
        *,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
        variables=None,
        skip_non_horizontal: bool = True,
        chunk_size: int | None | object = _USE_INSTANCE_CHUNK_SIZE,
    ):
        """Apply this regridder to an ``xarray.DataArray``, ``xarray.Dataset``, NumPy array, or Dask array."""
        if is_xarray(obj):
            if is_dataset(obj):
                return self.regrid_dataset(
                    obj,
                    variables=variables,
                    keep_attrs=keep_attrs,
                    skip_non_horizontal=skip_non_horizontal,
                    chunk_size=chunk_size,
                )
            return self.regrid_data_array(obj, keep_attrs=keep_attrs, chunk_size=chunk_size)
        return self.regrid_values(obj, axis=axis, chunk_size=chunk_size)

    def __call__(
        self,
        obj,
        *,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
        variables=None,
        skip_non_horizontal: bool = True,
        chunk_size: int | None | object = _USE_INSTANCE_CHUNK_SIZE,
    ):
        """Callable shortcut dispatching to :meth:`regrid_data_array`, :meth:`regrid_dataset`, or :meth:`regrid_values`."""
        return self.apply(
            obj,
            axis=axis,
            keep_attrs=keep_attrs,
            variables=variables,
            skip_non_horizontal=skip_non_horizontal,
            chunk_size=chunk_size,
        )

    def apply_values(
        self,
        values,
        *,
        axis: int | tuple[int, ...] = -1,
        chunk_size: int | None | object = _USE_INSTANCE_CHUNK_SIZE,
    ):
        """Alias for :meth:`regrid_values`."""
        return self.regrid_values(values, axis=axis, chunk_size=chunk_size)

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
        "conservative2nd": "conservative_2nd",
        "gridbox_2nd": "conservative_2nd",
        "area_weighted_2nd": "conservative_2nd",
        "finite_element": "fe",
    }
    return aliases.get(normalized, normalized), implied_mono


def _horizontal_dims(grid) -> tuple[str, ...]:
    if isinstance(grid, (ProjectedGrid, CurvilinearGrid)):
        return ("y", "x")
    if getattr(grid, "is_reduced", False) or len(_horizontal_shape(grid)) == 1:
        return ("values",)
    return ("latitude", "longitude")


def _extract_da_horiz_dims(obj: xr.DataArray, grid) -> tuple[tuple[str, ...], list[str]]:
    shape = _horizontal_shape(grid)
    if len(shape) == 1:
        if isinstance(grid, GaussianGrid):
            hdim = _find_packed_dim(obj, grid)
            return (hdim,), [d for d in obj.dims if d != hdim]
        size = shape[0]
        for dim in ("values", "cell", "cells", "pixel", "pixels", "node", "nodes", "rgrid", *obj.dims):
            if dim in obj.dims and obj.sizes[dim] == size:
                return (dim,), [d for d in obj.dims if d != dim]
        raise ValueError(f"could not find 1D horizontal dimension of size {size} in {obj.dims}")

    if isinstance(grid, (ProjectedGrid, CurvilinearGrid)):
        candidates = (("y", "x"), ("rlat", "rlon"), ("latitude", "longitude"), ("lat", "lon"))
    else:
        candidates = (("latitude", "longitude"), ("lat", "lon"))
    for d0, d1 in candidates:
        if d0 in obj.dims and d1 in obj.dims and (obj.sizes[d0], obj.sizes[d1]) == shape:
            return (d0, d1), [d for d in obj.dims if d not in (d0, d1)]
    if obj.ndim >= 2 and obj.shape[-2:] == shape:
        hdims = (obj.dims[-2], obj.dims[-1])
        return hdims, [d for d in obj.dims if d not in hdims]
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
        lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")
        return np.ascontiguousarray(lat2d.ravel()), np.ascontiguousarray(lon2d.ravel())
    if isinstance(grid, RegularLatLonGrid):
        lats_deg, lons_deg = _regular_latlon_axes_ro(grid)
        lons_deg = _apply_lon_shift_and_nextafter_deg(
            lons_deg, lon0=lon0, nextafter_lon=nextafter_lon
        )
        lat2d, lon2d = np.meshgrid(np.deg2rad(lats_deg), np.deg2rad(lons_deg), indexing="ij")
        return np.ascontiguousarray(lat2d.ravel()), np.ascontiguousarray(lon2d.ravel())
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
    if isinstance(grid, UnstructuredGrid):
        lats_rad, lons_rad = grid.latlon_rad()
        if lon0 != 0.0 or nextafter_lon:
            lons_deg = _apply_lon_shift_and_nextafter_deg(
                np.rad2deg(lons_rad), lon0=lon0, nextafter_lon=nextafter_lon
            )
            lons_rad = np.ascontiguousarray(np.deg2rad(lons_deg))
        return np.ascontiguousarray(lats_rad), np.ascontiguousarray(lons_rad)
    raise TypeError(f"unsupported grid type: {type(grid).__name__}")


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

        bad_kw = {k for k in kw if k not in {"order", "limiter"}}
        if bad_kw:
            raise TypeError(f"unexpected kwargs for conservative CSR extraction: {sorted(bad_kw)}")
        src_spec = grid_to_conservative_spec(src)
        tgt_spec = grid_to_conservative_spec(tgt)
        return _load_rs_fn("csr_extract_conservative")(src_spec, tgt_spec)

    # 2. Unstructured methods & Unstructured/Curvilinear/Projected sources
    if (
        method in _UNSTRUCTURED_METHODS
        or isinstance(src, (UnstructuredGrid, CurvilinearGrid, ProjectedGrid))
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
    if isinstance(src, (UnstructuredGrid, CurvilinearGrid, ProjectedGrid)) and method not in _UNSTRUCTURED_METHODS:
        if method in {"linear", "bilinear"} and (
            isinstance(src, (CurvilinearGrid, ProjectedGrid)) or src.has_connectivity
        ):
            eff_method = "fe"
        elif method == "nearest":
            eff_method = "knn"
            kw = dict(kw)
            kw.setdefault("pick", "nearest_lowest_index")
            kw.setdefault("weighting", "nearest_neighbour")
        else:
            raise ValueError(
                f"unstructured/curvilinear/projected source_grid does not support method={method!r}"
            )

    s_lats_rad, s_lons_rad = _target_latlon_rad_1d(src)
    t_lats_rad, t_lons_rad = _target_latlon_rad_1d(tgt)
    src_shape = _horizontal_shape(src)
    tgt_shape = _horizontal_shape(tgt)
    src_n = int(np.prod(src_shape))
    tgt_n = int(np.prod(tgt_shape))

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
        return _load_rs_fn("csr_extract_knn")(
            s_lats_rad,
            s_lons_rad,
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
            src_lsm=s_lsm,
            tgt_lsm=t_lsm,
            lsm_adjustment=float(kw.get("lsm_adjustment", 0.2)),
        )

    if eff_method == "restructure":
        return _load_rs_fn("csr_extract_restructure")(
            s_lats_rad,
            s_lons_rad,
            t_lats_rad,
            t_lons_rad,
            max_distance_m=kw.get("max_distance_m"),
        )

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
        s_areas = _prepare_1d_f64_weights(
            src_areas, expected_shape=src_shape, npoints=src_n, name="src_areas"
        )
        s_weights = _prepare_1d_f64_weights(
            src_weights, expected_shape=src_shape, npoints=src_n, name="src_weights"
        )
        return _load_rs_fn("csr_extract_voronoi")(
            s_lats_rad,
            s_lons_rad,
            t_lats_rad,
            t_lons_rad,
            src_areas=s_areas,
            src_weights=s_weights,
            src_lsm=s_lsm,
            tgt_lsm=t_lsm,
            max_distance_m=kw.get("max_distance_m"),
            fill_unassigned_nearest=kw.get("fill_unassigned_nearest"),
            mir_tie_tolerance_m=kw.get("mir_tie_tolerance_m"),
            lsm_weight_adjustment=kw.get("lsm_weight_adjustment"),
            disambiguate_max=kw.get("disambiguate_max"),
            mir_default=bool(kw.get("mir_default", False)),
        )

    # FiniteElement ("fe" / "finite_element")
    from .unstructured import _resolve_fe_connectivity_kwargs

    conn = _resolve_fe_connectivity_kwargs(
        {"grid": src, "shape": src_shape},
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
    return _load_rs_fn("csr_extract_fe")(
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
        t_lats_rad, t_lons_rad = _target_latlon_rad_1d(tgt)
        return _load_rs_fn("csr_extract_healpix")(
            src.nside,
            t_lats_rad,
            t_lons_rad,
            order=src.order,
            method=hp_method,
        )
    return _extract_regular_or_halo_csr(src, tgt, hp_method, kw, polar_mode=polar_mode)


def _extract_regular_or_halo_csr(
    src,
    tgt,
    method: str,
    kw: dict[str, Any],
    *,
    polar_mode: str,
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

    t_lats_rad, t_lons_rad = _target_latlon_rad_1d(
        tgt,
        lon0=lon0,
        nextafter_lon=eff_method in {"nearest", "average"},
    )

    if eff_method in {"bilinear", "quadratic12"}:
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

    return row_ptr, col_idx, weights, shape


__all__ = [
    "DEFAULT_CHUNK_SIZE",
    "Regridder",
    "load_weights",
    "save_weights",
]
