"""Reusable ``Regridder`` across all supported grids, CSR/stencil ``.fpw`` persistence, and Dask.

Coordinates spectral Gaussian transforms, OpenIFS ``SUHOW``/``SUHOX`` horizontal
stencils, MIR 1st/2nd-order conservative & ``FCT``/``CAAS`` remapping, unstructured
(``knn``, ``voronoi``, ``fe``, ``restructure``) interpolation, 3D Cartesian vector
regridding, sparse CSR weight export/import (``.fpw``, ESMF, SCRIP), and lazy
``dask.array.map_blocks`` execution.
"""

from __future__ import annotations

import copy
import math
import os
import warnings
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

from .._grid_utils import (
    _IDENTITY_ORIENT,
    RegularGridOrient,
    _apply_regular_grid_orient,
    _apply_regular_grid_orient_to_mask,
    _chunk_slices,
    _grid_name,
    _horizontal_shape,
    _leading_coords,
    _match_lazy_chunks,
    _move_horizontal_to_end,
    _referenced_grid_mapping_names,
    _resolve_horizontal_axes,
    _resolve_input_horiz_shape,
    _resolve_mask_orient,
    _resolve_regular_grid_orient,
    _restore_horizontal_order,
    _strip_grid_mapping_coords,
    is_grid_mapping_coord,
    resolve_grid_radius,
)
from .._mask_validation import coerce_bool_mask, coerce_lazy_bool_mask
from .._option_coercion import get_opt_bool, get_opt_float, get_opt_int, get_opt_str
from .._resource_budget import (
    OperatorCostProfile,
    _validate_chunk_size_arg,
    active_num_threads,
    map_blocks_with_context,
    resolve_slab_chunk_size,
    scoped_threads,
)
from .._xarray_compat import (
    import_xarray,
    is_dask_array as _is_dask_array,
    is_dask_xarray as _is_dask_xarray,
    is_dataarray,
    is_dataset,
    is_xarray,
)
from ..errors import (
    FullposArgumentError,
    FullposBackendError,
    FullposDimensionError,
    FullposFallbackWarning,
    FullposGridError,
    FullposTypeError,
    _external_stacklevel,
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
    _regular_latlon_axes_ro,
    is_regular_latlon_grid,
    parse_grid,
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
from ..native import load_native_fn
from ..spectral import _slab_ranges, spectral_regrid_chunks
from ..surface import masked_regrid_data_array, masked_regrid_values
from ._geom_cache import _freeze_ro_array, _PreparedGeometryCache
from ._grid_utils import (
    _align_labeled_mask,
    _copy_non_horiz_coords,
    _copy_skipped_non_horiz_vars,
    _extract_da_horiz_dims,
    _grid_latlon_rad_1d as _target_latlon_rad_1d,
    _prepare_horiz_batch_mask,
    _target_horiz_coords,
)
from ._policy import normalize_nonlinear_policy, resolve_optional_nonlinear_policy
from ._weights import LoadedFpwWeights, read_fpw, write_fpw
from .unstructured import (
    _canonical_unstructured_method,
    is_unstructured_method,
    resolve_unstructured_dispatch,
)

if TYPE_CHECKING:
    import xarray as xr


DEFAULT_CHUNK_SIZE = 64
_USE_INSTANCE_CHUNK_SIZE = object()

ChunkSizeSpec = int | Literal["auto"] | None

_LINEAR_VORONOI_STATS = frozenset({None, "mean", "weighted_mean"})


def _restore_regrid_axis_order(
    leading_count: int,
    target_horizontal_ndim: int,
    original_axes: tuple[int, ...],
    source_horizontal_ndim: int,
) -> list[int]:
    if target_horizontal_ndim == source_horizontal_ndim:
        input_ndim = leading_count + source_horizontal_ndim
        norm_axes = tuple(a if a >= 0 else a + input_ndim for a in original_axes)
        leading_axes = tuple(i for i in range(input_ndim) if i not in norm_axes)
        perm = leading_axes + norm_axes
        return [perm.index(i) for i in range(input_ndim)]
    return _restore_horizontal_order(
        leading_count, target_horizontal_ndim, original_axes, source_horizontal_ndim
    )


def _move_regrid_horizontal_from_end(
    arr: np.ndarray,
    target_horizontal_shape: tuple[int, ...],
    original_axes: tuple[int, ...],
    source_horizontal_ndim: int,
) -> np.ndarray:
    target_horizontal_ndim = len(target_horizontal_shape)
    leading_count = arr.ndim - target_horizontal_ndim
    output_order = _restore_regrid_axis_order(
        leading_count, target_horizontal_ndim, original_axes, source_horizontal_ndim
    )
    return np.transpose(arr, output_order)


def _move_mask_if_matching_input(
    raw_mask: Any,
    *,
    input_shape: tuple[int, ...],
    expected_shape: tuple[int, ...],
    axis: int | tuple[int, ...],
    moved_back: tuple[int, ...] | None,
) -> Any:
    if raw_mask is None or moved_back is None:
        return raw_mask
    raw_vals = raw_mask.values if is_dataarray(raw_mask) else raw_mask
    raw_arr = np.asarray(raw_vals)
    if raw_arr.shape == input_shape:
        moved_m, _, _ = _move_horizontal_to_end(raw_arr, expected_shape, axis)
        return moved_m
    return raw_mask


def _prepare_lazy_mask_arg(
    raw_mask: Any,
    *,
    input_shape: tuple[int, ...],
    expected_shape: tuple[int, ...],
    leading_shape: tuple[int, ...],
    leading_chunks: tuple[tuple[int, ...], ...],
    perm: tuple[int, ...],
    is_identity_perm: bool,
    grid: Any = None,
) -> tuple[np.ndarray | None, Any, bool]:
    """Split ``raw_mask`` into ``(static_spatial_mask, dask_mask, mask_is_static_dask)``."""
    if raw_mask is None:
        return None, None, False
    n_src = int(math.prod(expected_shape))
    is_da_mask = is_dataarray(raw_mask)
    if is_da_mask:
        raw_mask, _ = _align_labeled_mask(
            raw_mask,
            expected_shape=expected_shape,
            leading_shape=leading_shape,
            grid=grid,
            keep_lazy=True,
        )
    is_dask_m = _is_dask_array(raw_mask)
    m_obj: Any = raw_mask if is_dask_m else np.asarray(raw_mask)
    m_shape = tuple(int(s) for s in m_obj.shape)

    def _pack_static_lazy_mask(m_arr: Any) -> Any:
        m_spatial = (
            m_arr
            if tuple(int(s) for s in m_arr.shape) == expected_shape
            else m_arr.reshape(expected_shape)
        )
        m_bool = coerce_lazy_bool_mask(m_spatial, name="src_mask").rechunk(
            {i: -1 for i in range(len(expected_shape))}
        )
        if leading_shape:
            return m_bool[
                (None,) * len(leading_shape) + (slice(None),) * len(expected_shape)
            ]
        return m_bool

    if not leading_shape:
        if not is_da_mask and m_shape == input_shape:
            m_static = m_obj if is_identity_perm else m_obj.transpose(perm)
            if _is_dask_array(m_static):
                return None, _pack_static_lazy_mask(m_static), True
            m_np = coerce_bool_mask(m_static, name="src_mask")
            return m_np, None, False
        if m_shape == expected_shape or m_shape == (n_src,):
            if is_dask_m:
                return None, _pack_static_lazy_mask(m_obj), True
            m_np = coerce_bool_mask(m_obj, name="src_mask")
            if m_np.shape != expected_shape:
                m_np = m_np.reshape(expected_shape)
            return m_np, None, False
        raise FullposDimensionError(
            f"src_mask shape {m_shape} does not match source horizontal shape {expected_shape}",
            hint=f"Reshape src_mask to {expected_shape} or ({n_src},).",
        )

    if m_shape == expected_shape or m_shape == (n_src,):
        if is_dask_m:
            return None, _pack_static_lazy_mask(m_obj), True
        m_np = coerce_bool_mask(m_obj, name="src_mask")
        if m_np.shape != expected_shape:
            m_np = m_np.reshape(expected_shape)
        return m_np, None, False

    nfields = int(math.prod(leading_shape))
    full_expected = leading_shape + expected_shape
    m_moved: Any
    if not is_da_mask and m_shape == input_shape:
        m_moved = m_obj if is_identity_perm else m_obj.transpose(perm)
    elif m_shape == full_expected:
        m_moved = m_obj
    elif m_shape == (nfields, *expected_shape):
        m_moved = m_obj.reshape(full_expected)
    elif m_shape == (nfields, n_src) or m_shape == (*leading_shape, n_src):
        m_moved = m_obj.reshape(full_expected)
    else:
        raise FullposDimensionError(
            f"src_mask shape {m_shape} does not match source horizontal shape {expected_shape} "
            f"or full batch shape {full_expected}",
            hint=f"Pass a static spatial mask of shape {expected_shape} or a per-field mask of shape {full_expected}.",
        )

    import dask.array as da

    target_chunks = leading_chunks + tuple((int(dim),) for dim in expected_shape)
    if _is_dask_array(m_moved):
        m_da = coerce_lazy_bool_mask(m_moved, name="src_mask").rechunk(target_chunks)
    else:
        m_da = da.from_array(
            coerce_bool_mask(m_moved, name="src_mask"),
            chunks=target_chunks,
        )
    return None, m_da, False


def _lazy_regrid_block(
    block: np.ndarray,
    block_mask: np.ndarray | None = None,
    *,
    regridder: Regridder,
    chunk_size: ChunkSizeSpec,
    num_threads: int | None = None,
    static_dask_mask: bool = False,
    orient: RegularGridOrient = _IDENTITY_ORIENT,
    mask_orient: RegularGridOrient = _IDENTITY_ORIENT,
) -> np.ndarray:
    """Execute one concrete chunk inside ``dask.array.map_blocks``."""
    if block.size == 0:
        horiz_ndim = len(regridder.source_shape)
        leading_shape = block.shape[: block.ndim - horiz_ndim]
        work_dtype = np.float32 if block.dtype == np.float32 else np.float64
        return np.empty(leading_shape + regridder.target_shape, dtype=work_dtype)
    if block_mask is not None:
        if not mask_orient.is_identity:
            block_mask = mask_orient.to_canonical(np.asarray(block_mask))
        if static_dask_mask:
            block_mask = np.asarray(block_mask, dtype=bool).reshape(
                regridder.source_shape
            )
    eff_regridder = (
        regridder if block_mask is None else regridder._clone_with_src_mask(block_mask)
    )
    if not orient.is_identity:
        horiz_ndim = len(regridder.source_shape)
        blk_lead = block.shape[: block.ndim - horiz_ndim]
        return eff_regridder._regrid_values_eager_oriented(
            np.asarray(block),
            orient=orient,
            lead_shape=blk_lead,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )
    return eff_regridder.regrid_values(
        block,
        axis=-1,
        chunk_size=chunk_size,
        num_threads=num_threads,
    )


def _lazy_regrid_vector_block(
    block: np.ndarray,
    block_mask: np.ndarray | None = None,
    *,
    regridder: Regridder,
    rotate_from_grid: bool,
    rotate_to_grid: bool,
    src_mask: np.ndarray | None,
    chunk_size: ChunkSizeSpec,
    num_threads: int | None = None,
    static_dask_mask: bool = False,
    orient: RegularGridOrient = _IDENTITY_ORIENT,
    mask_orient: RegularGridOrient = _IDENTITY_ORIENT,
) -> np.ndarray:
    """Execute one stacked ``(2, ..., *source_shape)`` vector chunk inside ``map_blocks``."""
    if block.size == 0:
        horiz_ndim = len(regridder.source_shape)
        leading_shape = block.shape[1 : block.ndim - horiz_ndim]
        work_dtype = np.float32 if block.dtype == np.float32 else np.float64
        return np.empty((2, *leading_shape, *regridder.target_shape), dtype=work_dtype)
    if block_mask is not None:
        if not mask_orient.is_identity:
            block_mask = mask_orient.to_canonical(np.asarray(block_mask))
        if static_dask_mask:
            block_mask = np.asarray(block_mask, dtype=bool).reshape(
                regridder.source_shape
            )
    eff_mask = block_mask if block_mask is not None else src_mask
    with scoped_threads(num_threads):
        u_out, v_out = regridder._apply_vector_eager(
            block[0],
            block[1],
            rotate_from_grid=rotate_from_grid,
            rotate_to_grid=rotate_to_grid,
            src_mask=eff_mask,
            axis=-1,
            chunk_size=chunk_size,
            orient=orient,
        )
    return np.stack([u_out, v_out], axis=0)


def _load_rs_fn(name: str):
    from .. import _ectrans

    fn = getattr(_ectrans, name, None)
    if fn is not None:
        return fn
    return load_native_fn(name)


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
        chunk_size: ChunkSizeSpec = "auto",
        missing_policy: str = "error",
        nonlinear: str | None = None,
        method: str = "linear",
        polar_mode: str = "legacy",
        missing_value=None,
        **method_kwargs,
    ) -> None:
        """Create a regridder for a fixed source and target grid pair.

        ``method="linear"`` selects exact spherical-harmonic spectral regridding when
        both grids are :class:`GaussianGrid` (accepting only ``missing_policy="error"``
        or ``"ignore"`` with no ``nonlinear`` policy), and otherwise routes to bilinear
        horizontal interpolation. ``"quadratic12_monotonic"`` (or ``monotonic=True``)
        enables local 4-point min/max clamping; ``method="conservative", order=2``
        promotes to 2nd-order piecewise-linear conservative remapping.
        """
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
            if (
                "shape_preserving" in kwargs
                and bool(kwargs["shape_preserving"]) != mono_flag
            ):
                raise FullposArgumentError(
                    "conflicting monotonic and shape_preserving arguments",
                    hint="Pass only one of monotonic=... or shape_preserving=..., or set both to the same boolean.",
                )
            kwargs["shape_preserving"] = mono_flag
        if self.method == "conservative" and kwargs.get("order") is not None:
            if int(kwargs["order"]) == 2:
                self.method = "conservative_2nd"
        self.method_kwargs = kwargs
        if (
            isinstance(self.source_grid, RegularLatLonGrid)
            and self.source_grid.is_irregular_ll
            and self.method
            not in {"linear", "bilinear", "nearest", "conservative", "conservative_2nd"}
            and not is_unstructured_method(self.method)
        ):
            raise FullposArgumentError(
                f"irregular_ll source_grid does not support method={method!r}; "
                "use 'linear'/'bilinear', 'nearest', 'conservative', 'conservative_2nd', "
                "'knn', 'nearest_lsm', 'voronoi', 'fe', or 'restructure'"
            )
        self._fpw: LoadedFpwWeights | None = None
        self._fpw_max_metadata_bytes: int | None = None
        self._fpw_max_grid_metadata_bytes: int | None = None
        self._weight_metadata: dict[str, Any] = {}
        self._vec_coord_cache: (
            tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None
        ) = None
        self._vec_rot_cache: dict[
            tuple[bool, bool],
            tuple[
                np.ndarray | None,
                np.ndarray | None,
                np.ndarray | None,
                np.ndarray | None,
            ],
        ] = {}
        self._regular_into_geom: (
            tuple[
                np.ndarray,
                np.ndarray,
                np.ndarray,
                np.ndarray,
                str,
                int,
                str,
                np.ndarray | None,
            ]
            | None
        ) = None
        self._geom_cache: _PreparedGeometryCache = _PreparedGeometryCache(
            self.source_grid, self.target_grid
        )

        is_spectral = (
            self.method == "linear"
            and isinstance(self.source_grid, GaussianGrid)
            and isinstance(self.target_grid, GaussianGrid)
        )
        if is_spectral:
            if self.method_kwargs:
                bad = ", ".join(sorted(self.method_kwargs))
                raise FullposTypeError(
                    f"Regridder() got unexpected keyword argument(s) for spectral method: {bad}",
                    hint="Remove horizontal-only keyword arguments or choose a horizontal method such as method='bilinear' or 'conservative'.",
                )
            if nonlinear is not None:
                raise FullposArgumentError(
                    "nonlinear missing-value policies are only supported for weighted horizontal "
                    "methods, not spectral regridding",
                    hint="Use method='bilinear', 'conservative', or 'masked' when specifying nonlinear=...",
                )
            if str(missing_policy).lower() not in {"error", "ignore"}:
                raise FullposArgumentError(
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
                raise FullposArgumentError(
                    "nonlinear/missing_policy is not supported for method='restructure'",
                    hint="Omit nonlinear/missing_policy or switch to a weighted horizontal method.",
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
        chunk_size: ChunkSizeSpec = "auto",
        missing_policy: str = "error",
        nonlinear: str | None = None,
        method: str = "linear",
        polar_mode: str = "legacy",
        missing_value=None,
        **method_kwargs,
    ) -> Regridder:
        """Build a :class:`Regridder` by inferring ``source_grid`` from a ``DataArray``.

        Delegates grid inference and classic reduced ``N*`` ``GRIB_pl`` recovery to
        :func:`resolve_source_grid` and :func:`resolve_target_grid`.
        """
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
        chunk_size: ChunkSizeSpec = "auto",
        missing_policy: str = "error",
        nonlinear: str | None = None,
        method: str = "linear",
        polar_mode: str = "legacy",
        missing_value=None,
        **method_kwargs,
    ) -> Regridder:
        """Build a :class:`Regridder` by inferring ``source_grid`` from a ``Dataset``'s first variable; see :meth:`from_dataarray`."""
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
        chunk_size: ChunkSizeSpec | object = _USE_INSTANCE_CHUNK_SIZE,
        max_metadata_bytes: int | None = None,
        max_grid_metadata_bytes: int | None = None,
    ) -> Regridder:
        """Load a precomputed CSR or 12-point monotonic stencil :class:`Regridder` from ``.fpw``.

        By default opens ``path`` via zero-copy read-only ``mmap`` and verifies SHA-256
        header, metadata, geometry, and payload checksums. Pickled ``mmap``-backed
        instances serialize only ``_fpw_path`` and re-open with ``verify_checksum=False``
        in workers. Pass ``max_metadata_bytes`` and/or ``max_grid_metadata_bytes`` to
        override the independent zlib decompression caps for metadata and embedded grid
        coordinate arrays.
        """
        loaded = read_fpw(
            path,
            mmap_mode=mmap,
            verify_checksum=verify_checksum,
            max_metadata_bytes=max_metadata_bytes,
            max_grid_metadata_bytes=max_grid_metadata_bytes,
        )
        obj = cls.__new__(cls)
        obj.source_grid = loaded.source_grid
        obj.target_grid = loaded.target_grid
        obj.ntrunc = None
        obj.chunk_size = (
            "auto" if chunk_size is _USE_INSTANCE_CHUNK_SIZE else chunk_size  # type: ignore[assignment]
        )
        obj.method = loaded.method
        obj.polar_mode = loaded.polar_mode
        obj.missing_value = None
        obj.method_kwargs = dict(loaded.method_kwargs)
        obj._fpw = loaded
        obj._fpw_max_metadata_bytes = max_metadata_bytes
        obj._fpw_max_grid_metadata_bytes = max_grid_metadata_bytes
        obj._weight_metadata = dict(loaded.weight_metadata)
        obj._vec_coord_cache = None
        obj._vec_rot_cache = {}
        obj._regular_into_geom = None
        obj._geom_cache = _PreparedGeometryCache(obj.source_grid, obj.target_grid)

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
        chunk_size: ChunkSizeSpec = "auto",
        method: str | None = None,
    ) -> Regridder:
        """Load a precomputed CSR :class:`Regridder` from an ESMF (or SCRIP/CDO) NetCDF file or Dataset, preserving auxiliary ``area_*``/``frac_*``/``mask_*`` metadata."""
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
        chunk_size: ChunkSizeSpec = "auto",
        method: str | None = None,
    ) -> Regridder:
        """Load a precomputed CSR :class:`Regridder` from a SCRIP/CDO (or ESMF) NetCDF file or Dataset, preserving auxiliary ``area_*``/``frac_*``/``mask_*`` metadata."""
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

    def _get_geom_cache(self) -> _PreparedGeometryCache:
        cache = getattr(self, "_geom_cache", None)
        if cache is None:
            cache = _PreparedGeometryCache(self.source_grid, self.target_grid)
            self._geom_cache = cache
        return cache

    def close(self) -> None:
        """Release any open ``mmap`` handle and clear cached geometry/rotation buffers."""
        self._vec_coord_cache = None
        self._regular_into_geom = None
        rot_cache = getattr(self, "_vec_rot_cache", None)
        if rot_cache is not None:
            rot_cache.clear()
        geom_cache = getattr(self, "_geom_cache", None)
        if geom_cache is not None:
            geom_cache.clear()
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
            state_out: dict[str, Any] = {
                "_fpw_path": str(fpw.path),
                "_fpw_mmap": fpw.mmap_enabled,
                "chunk_size": self.chunk_size,
                "missing_policy": self.missing_policy,
                "nonlinear": self.nonlinear,
                "missing_value": self.missing_value,
            }
            max_meta = getattr(self, "_fpw_max_metadata_bytes", None)
            if max_meta is not None:
                state_out["_fpw_max_metadata_bytes"] = max_meta
            max_grid_meta = getattr(self, "_fpw_max_grid_metadata_bytes", None)
            if max_grid_meta is not None:
                state_out["_fpw_max_grid_metadata_bytes"] = max_grid_meta
            return state_out
        state = self.__dict__.copy()
        state.pop("_vec_coord_cache", None)
        state.pop("_vec_rot_cache", None)
        state.pop("_regular_into_geom", None)
        state.pop("_geom_cache", None)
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
                max_metadata_bytes=state.get("_fpw_max_metadata_bytes"),
                max_grid_metadata_bytes=state.get("_fpw_max_grid_metadata_bytes"),
            )
            self.__dict__.update(reopened.__dict__)
            # Prevent the temporary `reopened` wrapper from closing our newly acquired mmap on GC.
            reopened._fpw = None
            self.missing_value = state.get("missing_value")
            return
        self.__dict__.update(state)
        self._vec_coord_cache = None
        self._vec_rot_cache = {}
        self._regular_into_geom = None
        self._geom_cache = _PreparedGeometryCache(self.source_grid, self.target_grid)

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
        cached = self._get_geom_cache().get_target_coords(self.target_grid)
        out: dict[str, Any] = {}
        for key, val in cached.items():
            if isinstance(val, tuple):
                if len(val) == 3 and isinstance(val[1], np.ndarray):
                    attrs = dict(val[2]) if isinstance(val[2], Mapping) else val[2]
                    out[key] = (val[0], val[1].copy(), attrs)
                elif len(val) == 2 and isinstance(val[1], np.ndarray):
                    out[key] = (val[0], val[1].copy())
                else:
                    out[key] = val
            elif isinstance(val, np.ndarray):
                out[key] = val.copy()
            else:
                out[key] = val
        return out

    @property
    def info(self) -> dict[str, Any]:
        """Return a serializable summary of grids and backend options."""
        return {
            "source_grid": _grid_name(self.source_grid),
            "target_grid": _grid_name(self.target_grid),
            "method": self.method,
            "source_shape": self.source_shape,
            "target_shape": self.target_shape,
            "source_size": getattr(
                self.source_grid, "size", int(np.prod(self.source_shape))
            ),
            "target_size": getattr(
                self.target_grid, "size", int(np.prod(self.target_shape))
            ),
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

    def to_csr_buffers(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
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

        idx_dtype = (
            np.int32 if (shape[1] < 2**31 and col_idx.size < 2**31) else np.int64
        )
        return sp.csr_matrix(
            (
                np.asarray(weights, dtype=np.float64),
                np.asarray(col_idx, dtype=idx_dtype),
                np.asarray(row_ptr, dtype=idx_dtype),
            ),
            shape=shape,
        )

    def save_weights(self, path: str | os.PathLike[str]) -> Path:
        """Persist this regridder's CSR or 12-point stencil weights to a 64-byte-aligned ``.fpw`` file.

        Linear methods write static CSR buffers (``FPW_FLAG_CSR``). For
        ``method="quadratic12"`` with ``shape_preserving=True`` on unmasked regular/Gaussian
        sources, writes a fixed 12-point ``SUHOW`` stencil (``FPW_FLAG_STENCIL_QUAD12_MONOTONIC``)
        so reloaded ``mmap`` regridders still perform data-dependent monotonic clamping.
        """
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
            and not (
                isinstance(self.source_grid, RegularLatLonGrid)
                and self.source_grid.is_irregular_ll
            )
            and not isinstance(self.target_grid, HealpixGrid)
            and not any(
                k in self.method_kwargs
                for k in ("src_mask", "source_mask", "target_mask")
            )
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

    def operator_cost_profile(
        self,
        itemsize: int,
        n_active_fields: int = 1,
    ) -> OperatorCostProfile:
        """Build an :class:`OperatorCostProfile` for this regridder's plan/CSR tables."""
        eff_itemsize = max(1, int(itemsize))
        eff_fields = max(1, int(n_active_fields))
        n_src = getattr(self.source_grid, "size", int(math.prod(self.source_shape)))
        n_tgt = getattr(self.target_grid, "size", int(math.prod(self.target_shape)))
        if self._fpw is not None:
            fixed_table_bytes = int(
                self._fpw.row_ptr.nbytes
                + self._fpw.col_idx.nbytes
                + self._fpw.weights.nbytes
            )
            op_name = f"regridder_fpw_{self.method}"
        elif (
            self.method == "linear"
            and isinstance(self.source_grid, GaussianGrid)
            and isinstance(self.target_grid, GaussianGrid)
        ):
            from .._grid_utils import _native_pl
            from ..spectral import (
                _analytic_spectral_plan_footprint_bytes,
                _default_ntrunc,
                _import_native_backend,
                _resolve_spectral_native_fn,
            )

            resolved_ntrunc = _default_ntrunc(
                self.source_grid, self.target_grid, self.ntrunc
            )
            spectral_fallback_reason: str | None = None
            try:
                _ectrans = _import_native_backend()
                probe_fn = _resolve_spectral_native_fn(
                    _ectrans, "spectral_plan_footprint_bytes"
                )
                if probe_fn is None:
                    spectral_fallback_reason = (
                        "Native 'spectral_plan_footprint_bytes' is unavailable"
                    )
            except (ImportError, AttributeError, FullposBackendError) as exc:
                probe_fn = None
                spectral_fallback_reason = (
                    f"Native 'spectral_plan_footprint_bytes' is unavailable "
                    f"({type(exc).__name__}: {exc})"
                )
            src_pl = _native_pl(self.source_grid)
            tgt_pl = _native_pl(self.target_grid)
            if probe_fn is not None:
                try:
                    fixed_table_bytes = int(
                        probe_fn(src_pl, int(resolved_ntrunc))
                    ) + int(probe_fn(tgt_pl, int(resolved_ntrunc)))
                except Exception as exc:
                    warnings.warn(
                        f"Native 'spectral_plan_footprint_bytes' raised "
                        f"{type(exc).__name__}: {exc}; falling back to analytic spectral "
                        "footprint estimate.",
                        FullposFallbackWarning,
                        stacklevel=_external_stacklevel(),
                    )
                    fixed_table_bytes = _analytic_spectral_plan_footprint_bytes(
                        src_pl, int(resolved_ntrunc)
                    ) + _analytic_spectral_plan_footprint_bytes(
                        tgt_pl, int(resolved_ntrunc)
                    )
            else:
                warnings.warn(
                    f"{spectral_fallback_reason}; falling back to analytic spectral "
                    "footprint estimate.",
                    FullposFallbackWarning,
                    stacklevel=_external_stacklevel(),
                )
                fixed_table_bytes = _analytic_spectral_plan_footprint_bytes(
                    src_pl, int(resolved_ntrunc)
                ) + _analytic_spectral_plan_footprint_bytes(
                    tgt_pl, int(resolved_ntrunc)
                )
            op_name = "regridder_spectral"
        else:
            op_name = f"regridder_{self.method}"
            n_slat = getattr(self.source_grid, "nlat", None)
            horiz_src_pl = getattr(self.source_grid, "pl", None)
            if horiz_src_pl is not None:
                n_unique_rings: int | None = len(set(int(x) for x in horiz_src_pl))
            elif isinstance(self.source_grid, RegularLatLonGrid):
                n_unique_rings = 1
            else:
                n_unique_rings = None
            n_tlat = int(self.target_shape[0]) if len(self.target_shape) == 2 else None
            n_tlon = int(self.target_shape[1]) if len(self.target_shape) == 2 else None
            fixed_table_bytes_opt: int | None = None
            horiz_fallback_reason: str | None = None
            try:
                probe_fn = _load_rs_fn("horizontal_plan_footprint_bytes")
            except (ImportError, AttributeError, KeyError, FullposBackendError) as exc:
                probe_fn = None
                horiz_fallback_reason = (
                    f"Native 'horizontal_plan_footprint_bytes' is unavailable "
                    f"({type(exc).__name__}: {exc})"
                )
            if probe_fn is not None:
                try:
                    fixed_table_bytes_opt = int(
                        probe_fn(
                            int(n_src),
                            int(n_tgt),
                            self.method,
                            n_slat=int(n_slat) if n_slat is not None else None,
                            n_unique_rings=n_unique_rings,
                            n_tlat=n_tlat,
                            n_tlon=n_tlon,
                        )
                    )
                except Exception as exc:
                    fixed_table_bytes_opt = None
                    horiz_fallback_reason = (
                        f"Native 'horizontal_plan_footprint_bytes' raised "
                        f"{type(exc).__name__}: {exc}"
                    )
            if fixed_table_bytes_opt is None:
                warnings.warn(
                    f"{horiz_fallback_reason or 'Native horizontal_plan_footprint_bytes is unavailable'}; "
                    "falling back to heuristic horizontal footprint estimate.",
                    FullposFallbackWarning,
                    stacklevel=_external_stacklevel(),
                )
                # Analytic fallback when native extension is absent in Python-only tests.
                fixed_table_bytes = max(int(n_tgt) * 48, int(n_src) * 8)
            else:
                fixed_table_bytes = fixed_table_bytes_opt

        scratch_per_unit = min(int(n_src), int(n_tgt)) * eff_itemsize * eff_fields
        return OperatorCostProfile(
            name=op_name,
            fixed_table_bytes=max(0, int(fixed_table_bytes)),
            scratch_bytes_per_unit=max(0, int(scratch_per_unit)),
            output_state_bytes=0,
            optimal_min_batch=16,
            optimal_max_batch=64,
            batch_axis_kind="level",
        )

    def _effective_csr_missing_mode(self) -> str:
        if self.nonlinear is not None:
            return normalize_nonlinear_policy(self.nonlinear)
        eff_method = (
            _canonical_unstructured_method(self.method)
            if is_unstructured_method(self.method)
            else self.method
        )
        if eff_method in {"conservative", "voronoi"}:
            return "missing_if_all_missing"
        if eff_method in {
            "fe",
            "knn",
            "nearest_lsm",
            "nearest_lsm_lowest_index",
            "restructure",
        }:
            return "missing_if_heaviest_missing"
        if eff_method in {
            "linear",
            "bilinear",
            "quadratic12",
        } and is_regular_latlon_grid(self.source_grid):
            return "renormalize"
        return "missing_if_any_missing"

    def _regrid_csr(
        self,
        values,
        *,
        axis: int | tuple[int, ...] = -1,
        chunk_size: ChunkSizeSpec | object = _USE_INSTANCE_CHUNK_SIZE,
    ) -> np.ndarray:
        from .conservative import (
            _extract_contiguous_slab_flat,
            _resolve_horiz_slab_size,
            _slice_per_field_arg,
        )

        assert self._fpw is not None
        arr = np.asarray(values)
        expected_shape = _resolve_input_horiz_shape(
            arr.shape, self.source_shape, self.source_grid, axis
        )
        horizontal_ndim = len(expected_shape)
        arr_m, leading_shape, moved_back = _move_horizontal_to_end(
            arr, expected_shape, axis
        )
        work_dtype = (
            np.dtype(np.float32) if arr_m.dtype == np.float32 else np.dtype(np.float64)
        )
        n_src = self._fpw.n_src
        target_shape = self.target_shape
        n_tgt = int(math.prod(target_shape))
        if leading_shape and 0 in leading_shape:
            _validate_chunk_size_arg(self._resolve_chunk_size(chunk_size), 1)
            result = np.empty(leading_shape + target_shape, dtype=work_dtype)
            if moved_back is None:
                return result
            return _move_regrid_horizontal_from_end(
                result, target_shape, moved_back, horizontal_ndim
            )

        raw_mask = self.method_kwargs.get(
            "src_mask", self.method_kwargs.get("source_mask")
        )
        mask_arg = _prepare_horiz_batch_mask(
            raw_mask,
            src_shape=expected_shape,
            leading_shape=leading_shape,
            n_src=n_src,
            axis=axis,
        )
        eff_spec = self._resolve_chunk_size(chunk_size)
        missing_mode = self._effective_csr_missing_mode()
        is_stencil = bool(self._fpw.is_stencil_monotonic)
        fixed_bytes = int(
            self._fpw.row_ptr.nbytes
            + self._fpw.col_idx.nbytes
            + self._fpw.weights.nbytes
        )

        if not leading_shape:
            _validate_chunk_size_arg(eff_spec, 1)
            arr_c = (
                arr_m
                if (arr_m.flags.c_contiguous and arr_m.dtype == work_dtype)
                else np.ascontiguousarray(arr_m, dtype=work_dtype)
            )
            flat_1d = arr_c.reshape((n_src,))
            if is_stencil:
                stencil_fn = _load_rs_fn("stencil_apply_quadratic12_monotonic_batch")
                out = np.asarray(
                    stencil_fn(
                        flat_1d,
                        self._fpw.col_idx,
                        self._fpw.weights,
                        n_src,
                        src_mask=mask_arg,
                        missing_mode=missing_mode,
                    )
                )
            else:
                csr_fn = _load_rs_fn("csr_apply_batch")
                out = np.asarray(
                    csr_fn(
                        flat_1d,
                        self._fpw.row_ptr,
                        self._fpw.col_idx,
                        self._fpw.weights,
                        n_src,
                        src_mask=mask_arg,
                        missing_mode=missing_mode,
                    )
                )
            result = out.reshape(target_shape)
            if moved_back is None:
                return result
            return _move_regrid_horizontal_from_end(
                result, target_shape, moved_back, horizontal_ndim
            )

        n_fields = math.prod(leading_shape)
        inputs_contig = bool(arr_m.flags.c_contiguous and arr_m.dtype == work_dtype)
        eff_k = _resolve_horiz_slab_size(
            n_fields,
            n_src=n_src,
            n_tgt=n_tgt,
            itemsize=work_dtype.itemsize,
            chunk_size=eff_spec,
            operator_name=f"regridder_fpw_{self.method}",
            fixed_table_bytes=fixed_bytes,
            inputs_contiguous=inputs_contig,
            rust_self_chunked=True,
        )
        if eff_k >= n_fields:
            arr_c = (
                arr_m
                if inputs_contig
                else np.ascontiguousarray(arr_m, dtype=work_dtype)
            )
            flat_2d = arr_c.reshape((n_fields, n_src))
            if is_stencil:
                stencil_fn = _load_rs_fn("stencil_apply_quadratic12_monotonic_batch")
                out = np.asarray(
                    stencil_fn(
                        flat_2d,
                        self._fpw.col_idx,
                        self._fpw.weights,
                        n_src,
                        src_mask=mask_arg,
                        missing_mode=missing_mode,
                    )
                )
            else:
                csr_fn = _load_rs_fn("csr_apply_batch")
                out = np.asarray(
                    csr_fn(
                        flat_2d,
                        self._fpw.row_ptr,
                        self._fpw.col_idx,
                        self._fpw.weights,
                        n_src,
                        src_mask=mask_arg,
                        missing_mode=missing_mode,
                    )
                )
            result = out.reshape(leading_shape + target_shape)
        else:
            out_buf = np.empty((n_fields, *target_shape), dtype=work_dtype)
            if is_stencil:
                stencil_fn = _load_rs_fn("stencil_apply_quadratic12_monotonic_batch")
                for start in range(0, n_fields, eff_k):
                    stop = min(n_fields, start + eff_k)
                    sub_flat = _extract_contiguous_slab_flat(
                        arr_m, leading_shape, n_src, work_dtype, start, stop
                    )
                    sub_mask = _slice_per_field_arg(
                        mask_arg, n_fields=n_fields, start=start, stop=stop
                    )
                    out_buf[start:stop] = np.asarray(
                        stencil_fn(
                            sub_flat,
                            self._fpw.col_idx,
                            self._fpw.weights,
                            n_src,
                            src_mask=sub_mask,
                            missing_mode=missing_mode,
                        )
                    ).reshape((stop - start, *target_shape))
            else:
                try:
                    csr_into_fn = _load_rs_fn("csr_apply_batch_into")
                except (ImportError, AttributeError):
                    csr_into_fn = None
                csr_fn = (
                    None if csr_into_fn is not None else _load_rs_fn("csr_apply_batch")
                )
                for start in range(0, n_fields, eff_k):
                    stop = min(n_fields, start + eff_k)
                    sub_flat = _extract_contiguous_slab_flat(
                        arr_m, leading_shape, n_src, work_dtype, start, stop
                    )
                    sub_mask = _slice_per_field_arg(
                        mask_arg, n_fields=n_fields, start=start, stop=stop
                    )
                    if csr_into_fn is not None:
                        csr_into_fn(
                            sub_flat,
                            self._fpw.row_ptr,
                            self._fpw.col_idx,
                            self._fpw.weights,
                            n_src,
                            out_buf[start:stop],
                            src_mask=sub_mask,
                            missing_mode=missing_mode,
                        )
                    else:
                        assert csr_fn is not None
                        out_buf[start:stop] = np.asarray(
                            csr_fn(
                                sub_flat,
                                self._fpw.row_ptr,
                                self._fpw.col_idx,
                                self._fpw.weights,
                                n_src,
                                src_mask=sub_mask,
                                missing_mode=missing_mode,
                            )
                        ).reshape((stop - start, *target_shape))
            result = out_buf.reshape(leading_shape + target_shape)

        if moved_back is None:
            return result
        return _move_regrid_horizontal_from_end(
            result, target_shape, moved_back, horizontal_ndim
        )

    def _validate_src_mask_supported(self) -> None:
        if (
            self.method == "linear"
            and isinstance(self.source_grid, GaussianGrid)
            and isinstance(self.target_grid, GaussianGrid)
        ):
            raise ValueError(
                "src_mask is not supported for spectral Gaussian regridding (method='linear'/'spectral' "
                "between Gaussian grids); use a spatial method such as 'bilinear', 'quadratic12', "
                "'nearest', 'average', or 'conservative'"
            )
        if self.method == "restructure":
            raise ValueError("src_mask is not supported for method='restructure'")

    def _clone_with_src_mask(self, src_mask: Any) -> Regridder:
        if src_mask is not None:
            self._validate_src_mask_supported()
        shared_cache = self._get_geom_cache()
        cloned = copy.copy(self)
        cloned._geom_cache = shared_cache
        kw = dict(self.method_kwargs)
        kw.pop("source_mask", None)
        if src_mask is None:
            kw.pop("src_mask", None)
        else:
            kw["src_mask"] = src_mask
        cloned.method_kwargs = kw
        cloned._regular_into_geom = None
        return cloned

    def _get_regular_into_geom(
        self,
    ) -> (
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            str,
            int,
            str,
            np.ndarray | None,
        ]
        | None
    ):
        """Lazily prepare native coordinates for zero-alloc ``horizontal_regular_kernel_batch_field_major_into``."""
        cached = getattr(self, "_regular_into_geom", None)
        if cached is not None:
            return cached
        if (
            self._fpw is not None
            or self.method not in {"bilinear", "quadratic12", "cubic_qm", "weno"}
            or not isinstance(self.source_grid, GaussianGrid)
            or isinstance(self.target_grid, (HealpixGrid, CubedSphereGrid))
            or self.nonlinear is not None
            or self.missing_policy != "error"
            or self.missing_value is not None
            or any(
                k in self.method_kwargs
                for k in ("src_mask", "source_mask", "target_mask", "fallback_radius")
            )
        ):
            return None
        geom_cache = self._get_geom_cache()
        with geom_cache.lock:
            cached = getattr(self, "_regular_into_geom", None)
            if cached is not None:
                return cached
            resolved = geom_cache.get_resolved_target(self.target_grid)
            assert resolved is not None
            from .horizontal import _target_rad_arrays

            tgt_lats_rad, tgt_lons_rad = _target_rad_arrays(
                resolved, lon0=0.0, nextafter_lon=False
            )
            tgt_disk_mask = resolved.get("disk_mask")
            nloen_i32 = _freeze_ro_array(_native_pl_i32(self.source_grid))
            src_lats_rad = _freeze_ro_array(
                np.ascontiguousarray(
                    np.deg2rad(_gaussian_latitudes_ecmwf_ro(self.source_grid.nlat)),
                    dtype=np.float64,
                )
            )
            inv_disk_mask = (
                None
                if tgt_disk_mask is None
                else _freeze_ro_array(
                    np.ascontiguousarray(
                        ~tgt_disk_mask.reshape(self.target_shape), dtype=bool
                    )
                )
            )
            mono = int(bool(self.method_kwargs.get("shape_preserving", False)))
            geom = (
                nloen_i32,
                src_lats_rad,
                _freeze_ro_array(np.ascontiguousarray(tgt_lats_rad, dtype=np.float64)),
                _freeze_ro_array(np.ascontiguousarray(tgt_lons_rad, dtype=np.float64)),
                self.method,
                mono,
                self.polar_mode,
                inv_disk_mask,
            )
            self._regular_into_geom = geom
            return geom

    def _regrid_output_dtype(self, input_dtype: np.dtype[Any]) -> np.dtype[Any]:
        if (
            self._fpw is None
            and self.method == "linear"
            and isinstance(self.source_grid, GaussianGrid)
            and isinstance(self.target_grid, GaussianGrid)
        ):
            return np.dtype(np.float32)
        return (
            np.dtype(np.float32)
            if np.dtype(input_dtype) == np.float32
            else np.dtype(np.float64)
        )

    def _regrid_into(
        self,
        values: np.ndarray,
        *,
        out: np.ndarray,
        axis: int | tuple[int, ...] = -1,
        chunk_size: ChunkSizeSpec | object = _USE_INSTANCE_CHUNK_SIZE,
        num_threads: int | None = None,
    ) -> np.ndarray:
        """Regrid ``values`` directly into caller-provided C-contiguous ``out`` when supported."""
        with scoped_threads(num_threads):
            arr = np.asarray(values)
            expected_shape = _resolve_input_horiz_shape(
                arr.shape, self.source_shape, self.source_grid, axis
            )
            arr_moved, leading_shape, moved_back = _move_horizontal_to_end(
                arr, expected_shape, axis
            )
            work_dtype = np.float32 if arr_moved.dtype == np.float32 else np.float64
            out_dtype = self._regrid_output_dtype(arr_moved.dtype)
            if not arr_moved.flags.c_contiguous or arr_moved.dtype != work_dtype:
                arr_moved = np.ascontiguousarray(arr_moved, dtype=work_dtype)
            target_shape = self.target_shape
            expected_out_shape = leading_shape + target_shape
            if out.shape != expected_out_shape:
                raise ValueError(
                    f"out must have shape {expected_out_shape}, got {out.shape}"
                )
            if (
                out.dtype != out_dtype
                or not out.flags.c_contiguous
                or not out.flags.writeable
            ):
                raise ValueError(
                    "out must be a C-contiguous writable array matching output dtype"
                )
            if leading_shape and 0 in leading_shape:
                return out

            if self._fpw is not None and not self._fpw.is_stencil_monotonic:
                n_src = self._fpw.n_src
                raw_mask = self.method_kwargs.get(
                    "src_mask", self.method_kwargs.get("source_mask")
                )
                mask_arg = _prepare_horiz_batch_mask(
                    raw_mask,
                    src_shape=expected_shape,
                    leading_shape=leading_shape,
                    n_src=n_src,
                    axis=axis,
                )
                flat = (
                    arr_moved.reshape((n_src,))
                    if not leading_shape
                    else arr_moved.reshape((-1, n_src))
                )
                try:
                    csr_into_fn = _load_rs_fn("csr_apply_batch_into")
                except (ImportError, AttributeError):
                    csr_into_fn = None
                if csr_into_fn is not None:
                    csr_into_fn(
                        flat,
                        self._fpw.row_ptr,
                        self._fpw.col_idx,
                        self._fpw.weights,
                        n_src,
                        out,
                        src_mask=mask_arg,
                        missing_mode=self._effective_csr_missing_mode(),
                    )
                    return out

            reg_geom = self._get_regular_into_geom()
            if reg_geom is not None:
                try:
                    reg_into_fn = _load_rs_fn(
                        "horizontal_regular_kernel_batch_field_major_into"
                    )
                except (ImportError, AttributeError):
                    reg_into_fn = None
                if reg_into_fn is not None:
                    (
                        nloen_i32,
                        src_lats_rad,
                        tgt_lats_rad,
                        tgt_lons_rad,
                        method_s,
                        mono,
                        polar,
                        inv_disk_mask,
                    ) = reg_geom
                    n_src = int(math.prod(expected_shape))
                    flat = arr_moved.reshape((-1, n_src))
                    reg_into_fn(
                        flat,
                        nloen_i32,
                        src_lats_rad,
                        tgt_lats_rad,
                        tgt_lons_rad,
                        out,
                        method=method_s,
                        monotonic=mono,
                        polar_mode=polar,
                    )
                    if inv_disk_mask is not None:
                        out[..., inv_disk_mask] = np.nan
                    return out

            eff_regridder = self
            if moved_back is not None:
                for mk in ("src_mask", "source_mask"):
                    if mk in self.method_kwargs and self.method_kwargs[mk] is not None:
                        moved_m = _move_mask_if_matching_input(
                            self.method_kwargs[mk],
                            input_shape=arr.shape,
                            expected_shape=expected_shape,
                            axis=axis,
                            moved_back=moved_back,
                        )
                        if moved_m is not self.method_kwargs[mk]:
                            eff_regridder = self._clone_with_src_mask(moved_m)
                        break

            res = eff_regridder.regrid_values(
                arr_moved,
                axis=-1,
                chunk_size=chunk_size,
                num_threads=num_threads,
            )
            out[...] = np.asarray(res, dtype=out_dtype).reshape(out.shape)
            return out

    def _regrid_values_eager_oriented(
        self,
        data_in: np.ndarray,
        *,
        orient: RegularGridOrient,
        lead_shape: tuple[int, ...],
        chunk_size: ChunkSizeSpec,
        num_threads: int | None = None,
    ) -> np.ndarray:
        """Regrid eager ``(*lead_shape, *caller_shape)`` array by orienting per slab."""
        work_dtype = np.float32 if data_in.dtype == np.float32 else np.float64
        nfields = 1 if not lead_shape else int(math.prod(lead_shape))
        if nfields == 0:
            return np.empty(lead_shape + self.target_shape, dtype=work_dtype)
        eff_k = self._resolve_concrete_chunk_size(
            chunk_size,
            nlev=nfields,
            itemsize=np.dtype(work_dtype).itemsize,
            n_active_fields=1,
        )
        slab_k = eff_k if (isinstance(eff_k, int) and eff_k > 0) else nfields
        if not lead_shape or slab_k >= nfields:
            scratch = np.empty(
                (nfields, *self.source_shape) if lead_shape else self.source_shape,
                dtype=work_dtype,
            )
            orient.extract_slab_into(
                data_in, 0, nfields, lead_shape=lead_shape, out=scratch
            )
            return self.regrid_values(
                scratch.reshape(lead_shape + self.source_shape),
                axis=-1,
                chunk_size=None,
                num_threads=num_threads,
            )

        raw_mask = self.method_kwargs.get(
            "src_mask", self.method_kwargs.get("source_mask")
        )
        per_field_mask: np.ndarray | None = None
        if raw_mask is not None:
            m_arr = np.asarray(raw_mask)
            n_src = int(math.prod(self.source_shape))
            if m_arr.shape == lead_shape + self.source_shape:
                per_field_mask = m_arr.reshape((nfields, *self.source_shape))
            elif m_arr.shape == (nfields, *self.source_shape):
                per_field_mask = m_arr
            elif m_arr.shape == (nfields, n_src) or m_arr.shape == (*lead_shape, n_src):
                per_field_mask = m_arr.reshape((nfields, *self.source_shape))

        scratch = np.empty((slab_k, *self.source_shape), dtype=work_dtype)
        out_buf: np.ndarray | None = None
        with scoped_threads(num_threads):
            for start, stop in _chunk_slices(nfields, slab_k):
                cnt = stop - start
                buf = scratch[:cnt]
                orient.extract_slab_into(
                    data_in, start, stop, lead_shape=lead_shape, out=buf
                )
                slab_rg = (
                    self._clone_with_src_mask(per_field_mask[start:stop])
                    if per_field_mask is not None
                    else self
                )
                slab_out = np.asarray(
                    slab_rg.regrid_values(
                        buf,
                        axis=-1,
                        chunk_size=None,
                        num_threads=num_threads,
                    )
                )
                if out_buf is None:
                    out_buf = np.empty(
                        (nfields, *self.target_shape), dtype=slab_out.dtype
                    )
                out_buf[start:stop] = slab_out.reshape((cnt, *self.target_shape))
        assert out_buf is not None
        return out_buf.reshape(lead_shape + self.target_shape)

    def _regrid_lazy_values(
        self,
        values,
        *,
        axis: int | tuple[int, ...] = -1,
        chunk_size: ChunkSizeSpec = None,
        num_threads: int | None = None,
        orient: RegularGridOrient = _IDENTITY_ORIENT,
        mask_orient: RegularGridOrient = _IDENTITY_ORIENT,
    ):

        expected_shape = orient.caller_shape(self.source_shape)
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

        raw_mask = self.method_kwargs.get(
            "src_mask", self.method_kwargs.get("source_mask")
        )
        mask_expected = (
            mask_orient.caller_shape(self.source_shape)
            if not mask_orient.is_identity
            else self.source_shape
        )
        static_mask, mask_da, mask_is_static_dask = _prepare_lazy_mask_arg(
            raw_mask,
            input_shape=tuple(int(s) for s in values.shape),
            expected_shape=mask_expected,
            leading_shape=tuple(int(s) for s in moved.shape[:horiz_start]),
            leading_chunks=leading_chunks,
            perm=perm,
            is_identity_perm=(moved_back is None),
            grid=self.source_grid,
        )
        if static_mask is not None and not mask_orient.is_identity:
            static_mask = _apply_regular_grid_orient_to_mask(
                static_mask, mask_orient, horiz_shape=mask_expected
            )
        eff_regridder = (
            self if static_mask is None else self._clone_with_src_mask(static_mask)
        )
        map_inputs = (moved, mask_da) if mask_da is not None else (moved,)
        eff_threads = active_num_threads(num_threads)
        out = map_blocks_with_context(
            _lazy_regrid_block,
            *map_inputs,
            context_num_threads=eff_threads,
            regridder=eff_regridder,
            chunk_size=chunk_size,
            num_threads=eff_threads,
            static_dask_mask=mask_is_static_dask,
            orient=orient,
            mask_orient=mask_orient if mask_da is not None else _IDENTITY_ORIENT,
            dtype=work_dtype,
            chunks=out_chunks,
            drop_axis=drop_axis,
            new_axis=new_axis,
            meta=np.empty((), dtype=work_dtype),
        )
        if moved_back is None:
            return out

        output_order = _restore_regrid_axis_order(
            len(leading_axes), target_ndim, moved_back, horizontal_ndim
        )
        return out.transpose(output_order)

    def regrid_values(
        self,
        values,
        *,
        axis: int | tuple[int, ...] = -1,
        chunk_size: ChunkSizeSpec | object = _USE_INSTANCE_CHUNK_SIZE,
        num_threads: int | None = None,
    ):
        """Regrid NumPy or lazy Dask array values along ``axis`` using the configured plan.

        Preserves native ``float32``/``float64`` dtype, dispatches preloaded ``.fpw``
        weights directly to Rust CSR/stencil kernels, and executes Dask arrays lazily
        via ``dask.array.map_blocks`` without forcing computation.
        """
        with scoped_threads(num_threads):
            resolved_chunk_size = self._resolve_chunk_size(chunk_size)
            if _is_dask_array(values):
                return self._regrid_lazy_values(
                    values,
                    axis=axis,
                    chunk_size=resolved_chunk_size,
                    num_threads=num_threads,
                )

            arr_probe = np.asarray(values)
            if arr_probe.ndim > len(self.source_shape):
                axes_probe = _resolve_horizontal_axes(
                    arr_probe, self.source_shape, axis
                )
                leading_probe = tuple(
                    arr_probe.shape[i]
                    for i in range(arr_probe.ndim)
                    if i not in axes_probe
                )
                if 0 in leading_probe:
                    work_dtype = (
                        np.float32 if arr_probe.dtype == np.float32 else np.float64
                    )
                    _, _, moved_back_probe = _move_horizontal_to_end(
                        arr_probe, self.source_shape, axis
                    )
                    empty_res = np.empty(
                        leading_probe + self.target_shape, dtype=work_dtype
                    )
                    if moved_back_probe is None:
                        return empty_res
                    return _move_regrid_horizontal_from_end(
                        empty_res,
                        self.target_shape,
                        moved_back_probe,
                        len(self.source_shape),
                    )

            if self._fpw is not None:
                return self._regrid_csr(
                    values, axis=axis, chunk_size=resolved_chunk_size
                )

            if (
                self.method == "masked"
                and isinstance(self.source_grid, GaussianGrid)
                and isinstance(self.target_grid, GaussianGrid)
            ):
                expected_m = _resolve_input_horiz_shape(
                    arr_probe.shape, self.source_shape, self.source_grid, axis
                )
                arr_m, _, moved_back_m = _move_horizontal_to_end(
                    arr_probe, expected_m, axis
                )
                eff_m_kw = self._masked_regrid_kwargs(
                    input_shape=arr_probe.shape,
                    expected_shape=expected_m,
                    axis=axis,
                    moved_back=moved_back_m,
                )
                res_m = masked_regrid_values(
                    arr_m,
                    source_grid=self.source_grid,
                    target_grid=self.target_grid,
                    axis=-1,
                    chunk_size=resolved_chunk_size,
                    missing_value=self.missing_value,
                    nonlinear=self.nonlinear,
                    **eff_m_kw,
                )
                if moved_back_m is None:
                    return res_m
                return _move_regrid_horizontal_from_end(
                    res_m, self.target_shape, moved_back_m, len(expected_m)
                )

            if (
                self.method == "linear"
                and isinstance(self.source_grid, GaussianGrid)
                and isinstance(self.target_grid, GaussianGrid)
            ):
                arr = arr_probe
                expected_shape = _horizontal_shape(self.source_grid)
                horizontal_ndim = len(expected_shape)
                arr, leading_shape, moved_back = _move_horizontal_to_end(
                    arr, expected_shape, axis
                )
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
                return _move_regrid_horizontal_from_end(
                    result, target_shape, moved_back, horizontal_ndim
                )

            from .api import _regrid_values_impl

            _validate_chunk_size_arg(resolved_chunk_size, 1)
            expected_api = _resolve_input_horiz_shape(
                arr_probe.shape, self.source_shape, self.source_grid, axis
            )
            arr_api, _, moved_back_api = _move_horizontal_to_end(
                arr_probe, expected_api, axis
            )
            eff_kw = dict(self.method_kwargs)
            if moved_back_api is not None:
                for mk in ("src_mask", "source_mask"):
                    if mk in eff_kw and eff_kw[mk] is not None:
                        eff_kw[mk] = _move_mask_if_matching_input(
                            eff_kw[mk],
                            input_shape=arr_probe.shape,
                            expected_shape=expected_api,
                            axis=axis,
                            moved_back=moved_back_api,
                        )
            eff_api_method = "bilinear" if self.method == "linear" else self.method
            res_api = _regrid_values_impl(
                arr_api if moved_back_api is not None else values,
                source_grid=self.source_grid,
                target_grid=self.target_grid,
                ntrunc=self.ntrunc,
                axis=-1 if moved_back_api is not None else axis,
                chunk_size=resolved_chunk_size,
                missing_policy=self.missing_policy,
                nonlinear=self.nonlinear,
                method=eff_api_method,
                polar_mode=self.polar_mode,
                missing_value=self.missing_value,
                num_threads=num_threads,
                _prepared_geom=self._get_geom_cache(),
                **eff_kw,
            )
            if moved_back_api is None:
                return res_api
            return _move_regrid_horizontal_from_end(
                res_api, self.target_shape, moved_back_api, len(expected_api)
            )

    def _masked_regrid_kwargs(
        self,
        *,
        input_shape: tuple[int, ...] | None = None,
        expected_shape: tuple[int, ...] | None = None,
        axis: int | tuple[int, ...] = -1,
        moved_back: tuple[int, ...] | None = None,
    ) -> dict[str, Any]:
        eff_kw = dict(self.method_kwargs)
        if "src_mask" in eff_kw:
            src_m = eff_kw.pop("src_mask")
            if src_m is not None:
                if eff_kw.get("source_mask") is not None:
                    raise ValueError("pass either src_mask or source_mask, not both")
                eff_kw["source_mask"] = src_m
        if (
            moved_back is not None
            and input_shape is not None
            and expected_shape is not None
            and eff_kw.get("source_mask") is not None
        ):
            eff_kw["source_mask"] = _move_mask_if_matching_input(
                eff_kw["source_mask"],
                input_shape=input_shape,
                expected_shape=expected_shape,
                axis=axis,
                moved_back=moved_back,
            )
        return eff_kw

    def regrid_data_array(
        self,
        obj: xr.DataArray,
        *,
        keep_attrs: bool = True,
        chunk_size: ChunkSizeSpec | object = _USE_INSTANCE_CHUNK_SIZE,
        num_threads: int | None = None,
    ) -> xr.DataArray:
        """Regrid an ``xarray.DataArray`` while preserving Dask laziness, non-horizontal coords, and GRIB/CF attrs.

        Stashes classic reduced ``N*`` source ``pl`` context via
        :func:`preserve_source_grid_attrs`, strips stale Section 3 / CF-1.8 CRS attrs,
        and prepends a CDO-style ``history`` provenance line when ``keep_attrs=True``.
        """
        with scoped_threads(num_threads):
            resolved_chunk_size = self._resolve_chunk_size(chunk_size)
            is_dask = _is_dask_xarray(obj)
            hdims, leading_dims = _extract_da_horiz_dims(obj, self.source_grid)
            leading_shape = tuple(int(obj.sizes[d]) for d in leading_dims)
            if (
                not is_dask
                and self._fpw is None
                and self.method == "masked"
                and isinstance(self.source_grid, GaussianGrid)
                and isinstance(self.target_grid, GaussianGrid)
            ):
                concrete_chunk_size = self._resolve_concrete_chunk_size(
                    resolved_chunk_size,
                    nlev=math.prod(leading_shape) if leading_shape else 1,
                    itemsize=4 if np.dtype(obj.dtype) == np.float32 else 8,
                )
                assert not isinstance(concrete_chunk_size, str)
                eff_m_kw = self._masked_regrid_kwargs()
                return masked_regrid_data_array(
                    obj,
                    source_grid=self.source_grid,
                    target_grid=self.target_grid,
                    chunk_size=concrete_chunk_size,
                    missing_value=self.missing_value,
                    keep_attrs=keep_attrs,
                    nonlinear=self.nonlinear,
                    **eff_m_kw,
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

            target_order = (*leading_dims, *hdims)
            transposed = (
                obj if obj.dims == target_order else obj.transpose(*target_order)
            )
            orient = _resolve_regular_grid_orient(transposed, hdims, self.source_grid)
            hshape = tuple(int(transposed.sizes[d]) for d in hdims)
            data_in = transposed.data if is_dask else np.asarray(transposed.values)
            eff_rg = self
            lazy_mask_orient = _IDENTITY_ORIENT
            raw_mask = self.method_kwargs.get(
                "src_mask", self.method_kwargs.get("source_mask")
            )
            if raw_mask is not None:
                norm_mask, _ = self._normalize_da_mask_for_chunking(
                    raw_mask, obj, hdims, leading_dims, keep_lazy=is_dask
                )
                mask_orient = _resolve_mask_orient(
                    raw_mask, hdims, self.source_grid, fallback_orient=orient
                )
                if not mask_orient.is_identity:
                    if is_dask and _is_dask_array(norm_mask):
                        lazy_mask_orient = mask_orient
                    else:
                        norm_mask = _apply_regular_grid_orient_to_mask(
                            norm_mask, mask_orient, horiz_shape=hshape
                        )
                if norm_mask is not raw_mask:
                    eff_rg = self._clone_with_src_mask(norm_mask)
            leading_shape = tuple(int(transposed.sizes[d]) for d in leading_dims)
            if is_dask:
                data_out = eff_rg._regrid_lazy_values(
                    data_in,
                    axis=-1,
                    chunk_size=resolved_chunk_size,
                    num_threads=num_threads,
                    orient=orient,
                    mask_orient=lazy_mask_orient,
                )
            elif leading_dims and 0 in leading_shape:
                work_dtype = np.float32 if data_in.dtype == np.float32 else np.float64
                data_out = np.empty(
                    leading_shape + self.target_shape,
                    dtype=work_dtype,
                )
            elif not orient.is_identity:
                data_out = eff_rg._regrid_values_eager_oriented(
                    data_in,
                    orient=orient,
                    lead_shape=leading_shape,
                    chunk_size=resolved_chunk_size,
                    num_threads=num_threads,
                )
            else:
                data_out = eff_rg.regrid_values(
                    data_in,
                    axis=-1,
                    chunk_size=resolved_chunk_size,
                    num_threads=num_threads,
                )

            return self._wrap_scalar_da(
                obj,
                data_out,
                leading_dims,
                keep_attrs=keep_attrs,
                chunk_size=resolved_chunk_size,
            )

    def _wrap_scalar_da(
        self,
        obj: xr.DataArray,
        data_out: Any,
        leading_dims: list[str],
        *,
        keep_attrs: bool,
        chunk_size: ChunkSizeSpec,
    ) -> xr.DataArray:
        xr = import_xarray()
        out_dims = tuple(leading_dims) + self.target_dims
        coords = _leading_coords(obj, leading_dims)
        coords.update(self.target_coords)
        attrs = self._build_scalar_da_attrs(
            obj.attrs, keep_attrs=keep_attrs, chunk_size=chunk_size
        )
        return xr.DataArray(
            data_out, dims=out_dims, coords=coords, name=obj.name, attrs=attrs
        )

    def _base_da_attrs(self, src_attrs, *, keep_attrs: bool) -> dict[str, Any]:
        if not keep_attrs:
            return {}
        attrs = dict(src_attrs)
        if isinstance(self.source_grid, GaussianGrid):
            attrs = preserve_source_grid_attrs(attrs, self.source_grid)
        return update_target_grid_attrs(attrs, self.target_grid)

    def _build_scalar_da_attrs(
        self,
        src_attrs,
        *,
        keep_attrs: bool,
        chunk_size: ChunkSizeSpec,
    ) -> dict[str, Any]:
        if not keep_attrs:
            return {}
        attrs = self._base_da_attrs(src_attrs, keep_attrs=True)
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
        attrs = self._base_da_attrs(src_attrs, keep_attrs=True)
        if isinstance(self.target_grid, (ProjectedGrid, CurvilinearGrid)):
            attrs["GRIB_uvRelativeToGrid"] = 1 if rotate_to_grid else 0
        attrs["fullpos_regrid_method"] = self.method
        attrs["fullpos_vector_space"] = "cartesian_3d"
        return append_history(attrs, hist_entry)

    def _init_output_dataset(
        self,
        obj: xr.Dataset,
        *,
        method_label: str,
        variables: Sequence[Any] | None,
        chunk_size: ChunkSizeSpec,
        keep_attrs: bool,
        extra_hnames: Sequence[str] = (),
    ) -> xr.Dataset:
        xr = import_xarray()
        if keep_attrs:
            ds_attrs = clear_grid_grib_attrs(obj.attrs)
            ds_attrs = update_target_grid_attrs(ds_attrs, self.target_grid)
            ds_attrs = append_history(
                ds_attrs,
                format_regrid_history(
                    source_grid=self.source_grid,
                    target_grid=self.target_grid,
                    method=method_label,
                    ntrunc=self.ntrunc,
                    chunk_size=chunk_size,
                    variables=list(variables) if variables is not None else None,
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
            *extra_hnames,
        }
        _copy_non_horiz_coords(obj, out, horiz_dims=src_hnames, drop_grid_mapping=True)
        return out

    def regrid_dataset(
        self,
        obj: xr.Dataset,
        *,
        variables=None,
        keep_attrs: bool = True,
        skip_non_horizontal: bool = True,
        chunk_size: ChunkSizeSpec | object = _USE_INSTANCE_CHUNK_SIZE,
        num_threads: int | None = None,
    ) -> xr.Dataset:
        """Regrid an ``xarray.Dataset`` across gridded variables, preserving non-horizontal coords and attrs.

        Variables lacking source horizontal dimensions are skipped and copied untouched
        when ``variables is None and skip_non_horizontal=True``; CF-1.8 ``grid_mapping``
        coordinate variables referencing the old grid are stripped cleanly.
        """
        with scoped_threads(num_threads):
            selected = (
                list(obj.data_vars)
                if variables is None
                else [str(v) for v in variables]
            )
            missing = [name for name in selected if name not in obj.data_vars]
            if missing:
                raise KeyError(f"variables not found in dataset: {missing}")

            resolved_chunk_size = self._resolve_chunk_size(chunk_size)
            out = self._init_output_dataset(
                obj,
                method_label=self.method,
                variables=selected,
                chunk_size=resolved_chunk_size,
                keep_attrs=keep_attrs,
            )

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
                _copy_skipped_non_horiz_vars(obj, out, keep_attrs=keep_attrs)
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
        chunk_size: ChunkSizeSpec | object = _USE_INSTANCE_CHUNK_SIZE,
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
        chunk_size: ChunkSizeSpec | object = _USE_INSTANCE_CHUNK_SIZE,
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
        chunk_size: ChunkSizeSpec | object = _USE_INSTANCE_CHUNK_SIZE,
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
        chunk_size: ChunkSizeSpec | object = _USE_INSTANCE_CHUNK_SIZE,
        num_threads: int | None = None,
    ) -> Any:
        """Regrid an ``xarray.DataArray``, ``xarray.Dataset``, NumPy array, or Dask array (alias target for :meth:`__call__`)."""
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
            return self.regrid_values(
                obj, axis=axis, chunk_size=chunk_size, num_threads=num_threads
            )

    @overload
    def __call__(
        self,
        obj: xr.DataArray,
        *,
        axis: int | tuple[int, ...] = -1,
        keep_attrs: bool = True,
        variables: Any = None,
        skip_non_horizontal: bool = True,
        chunk_size: ChunkSizeSpec | object = _USE_INSTANCE_CHUNK_SIZE,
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
        chunk_size: ChunkSizeSpec | object = _USE_INSTANCE_CHUNK_SIZE,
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
        chunk_size: ChunkSizeSpec | object = _USE_INSTANCE_CHUNK_SIZE,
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
        chunk_size: ChunkSizeSpec | object = _USE_INSTANCE_CHUNK_SIZE,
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
        chunk_size: ChunkSizeSpec | object = _USE_INSTANCE_CHUNK_SIZE,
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
        if self.method == "quadratic12" and get_opt_bool(
            self.method_kwargs, "shape_preserving", False
        ):
            return False
        if (
            self.method == "conservative"
            and get_opt_int(self.method_kwargs, "order", 1) == 2
        ):
            return False
        if self.method == "conservative" and (
            self.method_kwargs.get("stat") is not None
            or self.method_kwargs.get("quantile") is not None
        ):
            stat = self.method_kwargs.get("stat")
            norm_stat = (
                None if stat is None else str(stat).strip().lower().replace("-", "_")
            )
            if norm_stat not in {
                "weighted_mean",
                "weighted",
                "area_mean",
                "gridbox_average",
            }:
                return False
        if self.method == "conservative" and self.method_kwargs.get(
            "property_preservation"
        ) not in (None, "none", "off"):
            return False
        if (
            is_unstructured_method(self.method)
            and _canonical_unstructured_method(self.method) == "voronoi"
        ):
            stat = self.method_kwargs.get("stat")
            norm_stat = (
                None if stat is None else str(stat).strip().lower().replace("-", "_")
            )
            if norm_stat not in _LINEAR_VORONOI_STATS:
                return False
        if any(
            k in self.method_kwargs for k in ("src_mask", "source_mask", "target_mask")
        ):
            return False
        return True

    def _prepare_vector_mask_arg(
        self,
        raw_mask,
        *,
        expected_shape: tuple[int, ...],
        leading_shape: tuple[int, ...],
        n_src: int,
        axis: int | tuple[int, ...] = -1,
    ) -> np.ndarray | None:
        return _prepare_horiz_batch_mask(
            raw_mask,
            src_shape=expected_shape,
            leading_shape=leading_shape,
            n_src=n_src,
            axis=axis,
        )

    def _get_vector_latlon_rad(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cached = getattr(self, "_vec_coord_cache", None)
        if cached is None:
            src_lats_rad, src_lons_rad, _ = _safe_latlon_rad_with_disk_mask(
                self.source_grid
            )
            tgt_lats_rad, tgt_lons_rad, _ = _safe_latlon_rad_with_disk_mask(
                self.target_grid
            )
            cached = (src_lats_rad, src_lons_rad, tgt_lats_rad, tgt_lons_rad)
            self._vec_coord_cache = cached
        return cached

    def _get_vector_rot_cos_sin(
        self,
        rotate_from_grid: bool,
        rotate_to_grid: bool,
    ) -> tuple[
        np.ndarray | None, np.ndarray | None, np.ndarray | None, np.ndarray | None
    ]:
        key = (bool(rotate_from_grid), bool(rotate_to_grid))
        if not key[0] and not key[1]:
            return None, None, None, None
        geom_cache = self._get_geom_cache()
        with geom_cache.lock:
            rot_cache = getattr(self, "_vec_rot_cache", None)
            if rot_cache is None:
                rot_cache = {}
                self._vec_rot_cache = rot_cache
            cached = rot_cache.get(key)
            if cached is None:
                from .vector import _grid_rotation_cos_sin_1d

                src_ca, src_sa = (
                    _grid_rotation_cos_sin_1d(self.source_grid)
                    if key[0]
                    else (None, None)
                )
                if key[1] and isinstance(self.target_grid, ProjectedGrid):
                    resolved = geom_cache.get_resolved_target(self.target_grid)
                    assert resolved is not None
                    tgt_ca = _freeze_ro_array(
                        np.ascontiguousarray(
                            resolved["rot_cos"].ravel(), dtype=np.float64
                        )
                    )
                    tgt_sa = _freeze_ro_array(
                        np.ascontiguousarray(
                            resolved["rot_sin"].ravel(), dtype=np.float64
                        )
                    )
                else:
                    tgt_ca, tgt_sa = (
                        _grid_rotation_cos_sin_1d(self.target_grid)
                        if key[1]
                        else (None, None)
                    )
                cached = (
                    _freeze_ro_array(src_ca),
                    _freeze_ro_array(src_sa),
                    _freeze_ro_array(tgt_ca),
                    _freeze_ro_array(tgt_sa),
                )
                rot_cache[key] = cached
            return cached

    def _apply_vector_eager(
        self,
        u,
        v,
        *,
        rotate_from_grid: bool = False,
        rotate_to_grid: bool = False,
        src_mask=None,
        axis: int | tuple[int, ...] = -1,
        chunk_size: ChunkSizeSpec = None,
        orient: RegularGridOrient = _IDENTITY_ORIENT,
    ) -> tuple[np.ndarray, np.ndarray]:
        from .conservative import (
            _extract_contiguous_slab_flat,
            _resolve_horiz_slab_size,
            _slice_per_field_arg,
        )
        from .vector import _load_vector_fn, _rotate_flat_pair

        u_arr = np.asarray(u)
        v_arr = np.asarray(v)
        caller_shape = (
            orient.caller_shape(self.source_shape)
            if not orient.is_identity
            else _resolve_input_horiz_shape(
                u_arr.shape, self.source_shape, self.source_grid, axis
            )
        )
        expected_shape = self.source_shape if not orient.is_identity else caller_shape
        horizontal_ndim = len(caller_shape)
        u_m, leading_shape, moved_back = _move_horizontal_to_end(
            u_arr, caller_shape, axis
        )
        v_m, leading_shape_v, moved_back_v = _move_horizontal_to_end(
            v_arr, caller_shape, axis
        )
        if leading_shape != leading_shape_v or moved_back != moved_back_v:
            raise ValueError(
                f"u shape {u_arr.shape} does not match v shape {v_arr.shape} along axis={axis!r}"
            )

        work_dtype = (
            np.float32
            if (u_arr.dtype == np.float32 and v_arr.dtype == np.float32)
            else np.float64
        )
        target_shape = self.target_shape
        if leading_shape and 0 in leading_shape:
            u_res = np.empty(leading_shape + target_shape, dtype=work_dtype)
            v_res = np.empty(leading_shape + target_shape, dtype=work_dtype)
            if moved_back is None:
                return u_res, v_res
            return (
                _move_regrid_horizontal_from_end(
                    u_res, target_shape, moved_back, horizontal_ndim
                ),
                _move_regrid_horizontal_from_end(
                    v_res, target_shape, moved_back, horizontal_ndim
                ),
            )

        n_src = int(np.prod(expected_shape))
        n_tgt = int(np.prod(target_shape))
        nfields = 1 if not leading_shape else int(np.prod(leading_shape))
        inputs_contiguous = (
            orient.is_identity
            and u_m.flags.c_contiguous
            and u_m.dtype == work_dtype
            and v_m.flags.c_contiguous
            and v_m.dtype == work_dtype
        )

        raw_mask = (
            src_mask
            if src_mask is not None
            else self.method_kwargs.get(
                "src_mask", self.method_kwargs.get("source_mask")
            )
        )
        mask_arg = self._prepare_vector_mask_arg(
            raw_mask,
            expected_shape=expected_shape,
            leading_shape=leading_shape,
            n_src=n_src,
            axis=axis,
        )

        src_lats_rad, src_lons_rad, tgt_lats_rad, tgt_lons_rad = (
            self._get_vector_latlon_rad()
        )
        src_ca, src_sa, tgt_ca, tgt_sa = self._get_vector_rot_cos_sin(
            rotate_from_grid, rotate_to_grid
        )

        is_csr_vec = self._is_csr_vector_supported()
        fixed_bytes = (
            int(
                self._fpw.row_ptr.nbytes
                + self._fpw.col_idx.nbytes
                + self._fpw.weights.nbytes
            )
            if self._fpw is not None
            else None
        )
        eff_k = _resolve_horiz_slab_size(
            nfields,
            n_src=n_src,
            n_tgt=n_tgt,
            itemsize=np.dtype(work_dtype).itemsize,
            chunk_size=chunk_size,
            operator_name=f"regridder_vector_{self.method}",
            n_active_fields=2,
            fixed_table_bytes=fixed_bytes,
            scratch_multiplier=(1 if is_csr_vec else 3),
            inputs_contiguous=inputs_contiguous,
            rust_self_chunked=is_csr_vec,
        )

        if is_csr_vec:
            row_ptr, col_idx, weights, _ = self.to_csr_buffers()
            csr_vec_fn = _load_vector_fn("apply_weights_csr_vector")
            missing_mode = self._effective_csr_missing_mode()
        else:
            uv_to_cart = _load_vector_fn("uv_to_cartesian_3d")
            cart_to_uv = _load_vector_fn("cartesian_3d_to_uv")

        def _run_vector_slab(
            u_flat_slab: np.ndarray,
            v_flat_slab: np.ndarray,
            mask_slab: np.ndarray | None,
            slab_fields: int,
        ) -> tuple[np.ndarray, np.ndarray]:
            if is_csr_vec:
                u_o, v_o = csr_vec_fn(
                    u_flat_slab,
                    v_flat_slab,
                    row_ptr,
                    col_idx,
                    weights,
                    n_src,
                    src_lats_rad,
                    src_lons_rad,
                    tgt_lats_rad,
                    tgt_lons_rad,
                    src_mask=mask_slab,
                    missing_mode=missing_mode,
                    src_cos_alpha=src_ca,
                    src_sin_alpha=src_sa,
                    tgt_cos_alpha=tgt_ca,
                    tgt_sin_alpha=tgt_sa,
                )
                return np.asarray(u_o), np.asarray(v_o)

            u_in_s, v_in_s = (
                _rotate_flat_pair(
                    u_flat_slab, v_flat_slab, src_ca, src_sa, inverse=True
                )
                if (src_ca is not None and src_sa is not None)
                else (u_flat_slab, v_flat_slab)
            )
            vx_f, vy_f, vz_f = uv_to_cart(u_in_s, v_in_s, src_lats_rad, src_lons_rad)
            vx_a = np.asarray(vx_f)
            vy_a = np.asarray(vy_f)
            vz_a = np.asarray(vz_f)
            if mask_slab is not None:
                nan_val = work_dtype(np.nan)
                inv_mask = ~mask_slab
                vx_a = np.where(inv_mask, nan_val, vx_a)
                vy_a = np.where(inv_mask, nan_val, vy_a)
                vz_a = np.where(inv_mask, nan_val, vz_a)
                if mask_slab.ndim == 1:
                    tiled_mask = mask_slab.reshape(expected_shape)
                else:
                    tiled_mask = np.tile(
                        mask_slab.reshape((slab_fields, *expected_shape)),
                        (3, *([1] * len(expected_shape))),
                    )
                eff_regridder = self._clone_with_src_mask(tiled_mask)
            else:
                eff_regridder = self
            stacked_src = np.stack(
                [
                    vx_a.reshape((slab_fields, *expected_shape)),
                    vy_a.reshape((slab_fields, *expected_shape)),
                    vz_a.reshape((slab_fields, *expected_shape)),
                ],
                axis=0,
            ).reshape((3 * slab_fields, *expected_shape))
            out_stacked = np.asarray(
                eff_regridder.regrid_values(stacked_src, axis=-1, chunk_size=None)
            ).reshape((3, slab_fields, n_tgt))
            vx_out: np.ndarray
            vy_out: np.ndarray
            vz_out: np.ndarray
            if u_flat_slab.ndim == 1:
                vx_out, vy_out, vz_out = (
                    out_stacked[0, 0],
                    out_stacked[1, 0],
                    out_stacked[2, 0],
                )
            else:
                vx_out, vy_out, vz_out = out_stacked[0], out_stacked[1], out_stacked[2]
            u_o, v_o = cart_to_uv(vx_out, vy_out, vz_out, tgt_lats_rad, tgt_lons_rad)
            u_oa = np.asarray(u_o)
            v_oa = np.asarray(v_o)
            if tgt_ca is not None and tgt_sa is not None:
                u_oa, v_oa = _rotate_flat_pair(
                    u_oa, v_oa, tgt_ca, tgt_sa, inverse=False
                )
            return u_oa, v_oa

        if not leading_shape or eff_k >= nfields:
            if not orient.is_identity:
                u_sc = np.empty(
                    (nfields, *expected_shape) if leading_shape else expected_shape,
                    dtype=work_dtype,
                )
                v_sc = np.empty(
                    (nfields, *expected_shape) if leading_shape else expected_shape,
                    dtype=work_dtype,
                )
                orient.extract_slab_into(
                    u_m, 0, nfields, lead_shape=leading_shape, out=u_sc
                )
                orient.extract_slab_into(
                    v_m, 0, nfields, lead_shape=leading_shape, out=v_sc
                )
                u_flat = (
                    u_sc.reshape((n_src,))
                    if not leading_shape
                    else u_sc.reshape((nfields, n_src))
                )
                v_flat = (
                    v_sc.reshape((n_src,))
                    if not leading_shape
                    else v_sc.reshape((nfields, n_src))
                )
            else:
                if not u_m.flags.c_contiguous or u_m.dtype != work_dtype:
                    u_m = np.ascontiguousarray(u_m, dtype=work_dtype)
                if not v_m.flags.c_contiguous or v_m.dtype != work_dtype:
                    v_m = np.ascontiguousarray(v_m, dtype=work_dtype)
                u_flat = (
                    u_m.reshape((n_src,))
                    if not leading_shape
                    else u_m.reshape((-1, n_src))
                )
                v_flat = (
                    v_m.reshape((n_src,))
                    if not leading_shape
                    else v_m.reshape((-1, n_src))
                )
            u_out_arr, v_out_arr = _run_vector_slab(u_flat, v_flat, mask_arg, nfields)
        else:
            u_out_arr = np.empty((nfields, n_tgt), dtype=work_dtype)
            v_out_arr = np.empty((nfields, n_tgt), dtype=work_dtype)
            wd = np.dtype(work_dtype)
            u_scratch = (
                None
                if orient.is_identity
                else np.empty((eff_k, *expected_shape), dtype=wd)
            )
            v_scratch = (
                None
                if orient.is_identity
                else np.empty((eff_k, *expected_shape), dtype=wd)
            )
            for start in range(0, nfields, eff_k):
                stop = min(nfields, start + eff_k)
                cnt = stop - start
                if u_scratch is not None and v_scratch is not None:
                    u_buf = u_scratch[:cnt]
                    v_buf = v_scratch[:cnt]
                    orient.extract_slab_into(
                        u_m, start, stop, lead_shape=leading_shape, out=u_buf
                    )
                    orient.extract_slab_into(
                        v_m, start, stop, lead_shape=leading_shape, out=v_buf
                    )
                    u_sub = u_buf.reshape((cnt, n_src))
                    v_sub = v_buf.reshape((cnt, n_src))
                else:
                    u_sub = _extract_contiguous_slab_flat(
                        u_m, leading_shape, n_src, wd, start, stop
                    )
                    v_sub = _extract_contiguous_slab_flat(
                        v_m, leading_shape, n_src, wd, start, stop
                    )
                mask_sub = _slice_per_field_arg(
                    mask_arg, n_fields=nfields, start=start, stop=stop
                )
                u_out_arr[start:stop], v_out_arr[start:stop] = _run_vector_slab(
                    u_sub, v_sub, mask_sub, cnt
                )

        if isinstance(
            self.target_grid, ProjectedGrid
        ) and self.target_grid.projection in {
            "space_view",
            "albers",
            "laea",
        }:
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
            _move_regrid_horizontal_from_end(
                u_res, target_shape, moved_back, horizontal_ndim
            ),
            _move_regrid_horizontal_from_end(
                v_res, target_shape, moved_back, horizontal_ndim
            ),
        )

    def _regrid_lazy_vector(
        self,
        u,
        v,
        *,
        rotate_from_grid: bool = False,
        rotate_to_grid: bool = False,
        src_mask=None,
        axis: int | tuple[int, ...] = -1,
        chunk_size: ChunkSizeSpec = None,
        num_threads: int | None = None,
        orient: RegularGridOrient = _IDENTITY_ORIENT,
        mask_orient: RegularGridOrient = _IDENTITY_ORIENT,
    ):
        import dask.array as da

        expected_shape = orient.caller_shape(self.source_shape)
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
        rechunk_u = {
            ax: -1
            for ax in range(horiz_start, u_moved.ndim)
            if len(u_moved.chunks[ax]) > 1
        }
        if rechunk_u:
            u_moved = u_moved.rechunk(rechunk_u)
        rechunk_v = {
            ax: -1
            for ax in range(horiz_start, v_moved.ndim)
            if len(v_moved.chunks[ax]) > 1
        }
        if rechunk_v:
            v_moved = v_moved.rechunk(rechunk_v)
        if u_moved.chunks[:horiz_start] != v_moved.chunks[:horiz_start]:
            v_moved = v_moved.rechunk(
                u_moved.chunks[:horiz_start] + (-1,) * horizontal_ndim
            )

        work_dtype = (
            np.float32
            if (
                np.dtype(u_moved.dtype) == np.float32
                and np.dtype(v_moved.dtype) == np.float32
            )
            else np.float64
        )
        target_shape = self.target_shape
        target_ndim = len(target_shape)
        leading_chunks = u_moved.chunks[:horiz_start]
        out_chunks = (
            ((2,),) + leading_chunks + tuple((int(dim),) for dim in target_shape)
        )

        uv = da.stack([u_moved, v_moved], axis=0).rechunk({0: -1})
        horiz_start_uv = uv.ndim - horizontal_ndim
        drop_axis = list(range(horiz_start_uv, uv.ndim))
        new_axis = list(range(horiz_start_uv, horiz_start_uv + target_ndim))

        eff_mask = (
            src_mask
            if src_mask is not None
            else self.method_kwargs.get(
                "src_mask", self.method_kwargs.get("source_mask")
            )
        )
        mask_expected = (
            mask_orient.caller_shape(self.source_shape)
            if not mask_orient.is_identity
            else self.source_shape
        )
        static_mask, mask_da, mask_is_static_dask = _prepare_lazy_mask_arg(
            eff_mask,
            input_shape=tuple(int(s) for s in u.shape),
            expected_shape=mask_expected,
            leading_shape=tuple(int(s) for s in u_moved.shape[:horiz_start]),
            leading_chunks=leading_chunks,
            perm=perm,
            is_identity_perm=(moved_back is None),
            grid=self.source_grid,
        )
        if static_mask is not None and not mask_orient.is_identity:
            static_mask = _apply_regular_grid_orient_to_mask(
                static_mask, mask_orient, horiz_shape=mask_expected
            )
        map_inputs = (uv, mask_da) if mask_da is not None else (uv,)
        eff_threads = active_num_threads(num_threads)
        out = map_blocks_with_context(
            _lazy_regrid_vector_block,
            *map_inputs,
            context_num_threads=eff_threads,
            regridder=self,
            rotate_from_grid=rotate_from_grid,
            rotate_to_grid=rotate_to_grid,
            src_mask=static_mask,
            chunk_size=chunk_size,
            num_threads=eff_threads,
            static_dask_mask=mask_is_static_dask,
            orient=orient,
            mask_orient=mask_orient if mask_da is not None else _IDENTITY_ORIENT,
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

        output_order = _restore_regrid_axis_order(
            len(leading_axes), target_ndim, moved_back, horizontal_ndim
        )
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
        chunk_size: ChunkSizeSpec | object = _USE_INSTANCE_CHUNK_SIZE,
        num_threads: int | None = None,
        orient: RegularGridOrient = _IDENTITY_ORIENT,
        mask_orient: RegularGridOrient = _IDENTITY_ORIENT,
    ):
        with scoped_threads(num_threads):
            resolved_chunk_size = self._resolve_chunk_size(chunk_size)
            if _is_dask_array(u) or _is_dask_array(v):
                u_da = u if _is_dask_array(u) else _match_lazy_chunks(u, v)
                v_da = v if _is_dask_array(v) else _match_lazy_chunks(v, u)
                return self._regrid_lazy_vector(
                    u_da,
                    v_da,
                    rotate_from_grid=rotate_from_grid,
                    rotate_to_grid=rotate_to_grid,
                    src_mask=src_mask,
                    axis=axis,
                    chunk_size=resolved_chunk_size,
                    num_threads=num_threads,
                    orient=orient,
                    mask_orient=mask_orient,
                )
            return self._apply_vector_eager(
                u,
                v,
                rotate_from_grid=rotate_from_grid,
                rotate_to_grid=rotate_to_grid,
                src_mask=src_mask,
                axis=axis,
                chunk_size=resolved_chunk_size,
                orient=orient,
            )

    def _prepare_vector_da_pair(
        self,
        u: xr.DataArray,
        v: xr.DataArray,
        src_mask: Any,
        *,
        defer_dask_mask_orient: bool = False,
    ) -> tuple[
        xr.DataArray,
        xr.DataArray,
        tuple[str, ...],
        list[str],
        Any,
        bool,
        RegularGridOrient,
    ]:
        hdims, leading_dims = _extract_da_horiz_dims(u, self.source_grid)
        target_order = (*leading_dims, *hdims)
        if set(v.dims) != set(target_order):
            raise ValueError(f"v dims {v.dims} do not match u dims {u.dims}")
        u_t = u if u.dims == target_order else u.transpose(*target_order)
        v_t = v if v.dims == target_order else v.transpose(*target_order)
        if u_t.shape != v_t.shape:
            raise ValueError(f"u shape {u_t.shape} does not match v shape {v_t.shape}")

        orient_u = _resolve_regular_grid_orient(u_t, hdims, self.source_grid)
        orient_v = _resolve_regular_grid_orient(v_t, hdims, self.source_grid)
        if orient_u != orient_v:
            raise ValueError(
                "u and v DataArrays have conflicting regular-grid coordinate orientations "
                f"(u={orient_u}, v={orient_v}); align latitude and longitude coordinates "
                "before apply_vector()"
            )

        hshape = tuple(int(u_t.sizes[d]) for d in hdims)
        leading_shape = tuple(int(u_t.sizes[d]) for d in leading_dims)
        n_src = int(math.prod(hshape))
        mask_is_leading = False
        raw_mask = (
            src_mask
            if src_mask is not None
            else self.method_kwargs.get(
                "src_mask", self.method_kwargs.get("source_mask")
            )
        )
        mask_arr = raw_mask
        if is_dataarray(raw_mask):
            mask_arr, mask_is_leading = _align_labeled_mask(
                raw_mask,
                expected_shape=hshape,
                leading_shape=leading_shape,
                hdims=hdims,
                leading_dims=leading_dims,
                grid=self.source_grid,
                keep_lazy=True,
            )
            a_shape = tuple(int(s) for s in mask_arr.shape)
            if not mask_is_leading and a_shape == (n_src,) and a_shape != hshape:
                mask_arr = mask_arr.reshape(hshape)
            elif (
                mask_is_leading
                and leading_dims
                and a_shape == (*leading_shape, n_src)
                and a_shape != u_t.shape
            ):
                mask_arr = mask_arr.reshape(u_t.shape)
        elif raw_mask is not None:
            mask_np: Any = (
                raw_mask if _is_dask_array(raw_mask) else np.asarray(raw_mask)
            )
            m_shape = tuple(int(s) for s in mask_np.shape)
            if m_shape == hshape or m_shape == (n_src,):
                mask_arr = mask_np if m_shape == hshape else mask_np.reshape(hshape)
            elif leading_dims and u.dims != target_order and m_shape == u.shape:
                perm = tuple(u.get_axis_num(d) for d in target_order)
                mask_arr = mask_np.transpose(perm)
                mask_is_leading = True
            elif leading_dims and m_shape in {
                u_t.shape,
                (*leading_shape, n_src),
                (int(math.prod(leading_shape)), n_src),
                (int(math.prod(leading_shape)), *hshape),
            }:
                mask_arr = (
                    mask_np if m_shape == u_t.shape else mask_np.reshape(u_t.shape)
                )
                mask_is_leading = True
            else:
                mask_arr = mask_np
        if mask_arr is not None:
            mask_orient = _resolve_mask_orient(
                raw_mask, hdims, self.source_grid, fallback_orient=orient_u
            )
            if not mask_orient.is_identity and not (
                defer_dask_mask_orient and _is_dask_array(mask_arr)
            ):
                mask_arr = _apply_regular_grid_orient_to_mask(
                    mask_arr, mask_orient, horiz_shape=hshape
                )
        return u_t, v_t, hdims, leading_dims, mask_arr, mask_is_leading, orient_u

    def _wrap_vector_da_pair(
        self,
        u_t: xr.DataArray,
        v_t: xr.DataArray,
        u_out_arr: Any,
        v_out_arr: Any,
        leading_dims: list[str],
        *,
        keep_attrs: bool,
        rotate_to_grid: bool,
        chunk_size: ChunkSizeSpec,
    ) -> tuple[xr.DataArray, xr.DataArray]:
        xr_mod = import_xarray()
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

        def _make_da(src_da: xr.DataArray, arr: Any) -> xr.DataArray:
            return xr_mod.DataArray(
                arr,
                dims=out_dims,
                coords=coords,
                name=src_da.name,
                attrs=self._build_vector_da_attrs(
                    src_da.attrs,
                    keep_attrs=keep_attrs,
                    rotate_to_grid=rotate_to_grid,
                    hist_entry=hist_entry,
                ),
            )

        return _make_da(u_t, u_out_arr), _make_da(v_t, v_out_arr)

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
        chunk_size: ChunkSizeSpec | object = _USE_INSTANCE_CHUNK_SIZE,
        chunks: dict[str, int] | None = None,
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

                un, vn = _resolve_dataset_vector_pair(u, u_name, v_name)
                u_out_da, v_out_da = self.apply_vector(
                    u[un],
                    u[vn],
                    rotate_from_grid=rotate_from_grid,
                    rotate_to_grid=rotate_to_grid,
                    src_mask=src_mask,
                    keep_attrs=keep_attrs,
                    chunk_size=resolved_chunk_size,
                    chunks=chunks,
                    num_threads=num_threads,
                )
                out = self._init_output_dataset(
                    u,
                    method_label=f"{self.method}:vector_3d",
                    variables=[un, vn],
                    chunk_size=resolved_chunk_size,
                    keep_attrs=keep_attrs,
                )
                out[un] = u_out_da
                out[vn] = v_out_da
                if skip_non_horizontal:
                    referenced = _referenced_grid_mapping_names(u)
                    for name, da in u.data_vars.items():
                        if name not in (un, vn) and not _has_horizontal_dims_for_grid(
                            da, self.source_grid
                        ):
                            if is_grid_mapping_coord(
                                name, da, referenced_names=referenced
                            ):
                                continue
                            nh = _strip_grid_mapping_coords(
                                da, referenced_names=referenced
                            )
                            if not keep_attrs:
                                nh = nh.copy(deep=False)
                                nh.attrs = {}
                            out[name] = nh
                return out

            if is_dataarray(u) or is_dataarray(v):
                if not (is_dataarray(u) and is_dataarray(v)):
                    raise TypeError("u and v must both be xarray.DataArray")
                u_t, v_t, hdims_v, leading_dims, mask_in, _, orient = (
                    self._prepare_vector_da_pair(
                        u, v, src_mask, defer_dask_mask_orient=True
                    )
                )

                is_dask = _is_dask_xarray(u_t) or _is_dask_xarray(v_t)
                if not is_dask and chunks is not None:
                    return self._apply_vector_da_chunked_eager(
                        u,
                        v,
                        chunks=chunks,
                        rotate_from_grid=rotate_from_grid,
                        rotate_to_grid=rotate_to_grid,
                        src_mask=src_mask,
                        keep_attrs=keep_attrs,
                        chunk_size=resolved_chunk_size,
                    )
                if is_dask and chunks is not None:
                    u_t = self._align_lazy_da_chunks(
                        u_t, chunks=chunks, chunk_size=resolved_chunk_size
                    )
                    v_t = self._align_lazy_da_chunks(
                        v_t, chunks=chunks, chunk_size=resolved_chunk_size
                    )
                u_data = u_t.data if is_dask else np.asarray(u_t.data)
                v_data = v_t.data if is_dask else np.asarray(v_t.data)
                vec_mask_orient = _IDENTITY_ORIENT
                if mask_in is not None and _is_dask_array(mask_in):
                    raw_m = (
                        src_mask
                        if src_mask is not None
                        else self.method_kwargs.get(
                            "src_mask", self.method_kwargs.get("source_mask")
                        )
                    )
                    vec_mask_orient = _resolve_mask_orient(
                        raw_m, hdims_v, self.source_grid, fallback_orient=orient
                    )
                    if not is_dask and not vec_mask_orient.is_identity:
                        hshape_v = tuple(int(u_t.sizes[d]) for d in hdims_v)
                        mask_in = _apply_regular_grid_orient_to_mask(
                            mask_in, vec_mask_orient, horiz_shape=hshape_v
                        )
                        vec_mask_orient = _IDENTITY_ORIENT
                u_out_arr, v_out_arr = self._apply_vector_array(
                    u_data,
                    v_data,
                    rotate_from_grid=rotate_from_grid,
                    rotate_to_grid=rotate_to_grid,
                    src_mask=mask_in,
                    axis=-1,
                    chunk_size=resolved_chunk_size,
                    num_threads=num_threads,
                    orient=orient,
                    mask_orient=vec_mask_orient,
                )
                return self._wrap_vector_da_pair(
                    u_t,
                    v_t,
                    u_out_arr,
                    v_out_arr,
                    leading_dims,
                    keep_attrs=keep_attrs,
                    rotate_to_grid=rotate_to_grid,
                    chunk_size=resolved_chunk_size,
                )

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

    def _align_lazy_da_chunks(
        self,
        obj: xr.DataArray,
        *,
        chunks=None,
        batch_size: int | None = None,
        chunk_size: ChunkSizeSpec | object = _USE_INSTANCE_CHUNK_SIZE,
    ) -> xr.DataArray:
        from .conservative import _has_explicit_horiz_budget_override
        from .zarr_io import _resolve_outer_chunk_sizes

        hdims, leading_dims = _extract_da_horiz_dims(obj, self.source_grid)
        rechunk_map: dict[str, int] = {}
        for h in hdims:
            if obj.chunks is not None and len(obj.chunksizes[h]) > 1:
                rechunk_map[h] = -1
        if leading_dims and (
            chunks is not None
            or batch_size is not None
            or _has_explicit_horiz_budget_override()
        ):
            leading_shape = tuple(int(obj.sizes[d]) for d in leading_dims)
            itemsize = 4 if np.dtype(obj.dtype) == np.float32 else 8
            concrete_cs = self._resolve_concrete_chunk_size(
                chunk_size,
                nlev=max(1, math.prod(leading_shape)),
                itemsize=itemsize,
            )
            default_batch = (
                concrete_cs
                if isinstance(concrete_cs, int) and concrete_cs > 0
                else DEFAULT_CHUNK_SIZE
            )
            eff_sizes = _resolve_outer_chunk_sizes(
                tuple(leading_dims),
                leading_shape,
                chunks=chunks,
                batch_size=batch_size,
                default_batch=default_batch,
            )
            for d, csz in zip(leading_dims, eff_sizes, strict=False):
                if chunks is not None or d == leading_dims[0] or csz < obj.sizes[d]:
                    rechunk_map[d] = csz
            for h in hdims:
                rechunk_map[h] = -1
        return obj.chunk(rechunk_map) if rechunk_map else obj

    def _normalize_da_mask_for_chunking(
        self,
        src_mask: Any,
        da: xr.DataArray,
        hdims: tuple[str, ...],
        leading_dims: list[str],
        *,
        keep_lazy: bool = False,
    ) -> tuple[Any, bool]:
        if src_mask is None:
            return None, False
        target_order = (*leading_dims, *hdims)
        hshape = tuple(int(da.sizes[d]) for d in hdims)
        n_src = int(math.prod(hshape))
        leading_shape = tuple(int(da.sizes[d]) for d in leading_dims)

        if is_dataarray(src_mask):
            aligned_raw, has_lead = _align_labeled_mask(
                src_mask,
                expected_shape=hshape,
                leading_shape=leading_shape,
                hdims=hdims,
                leading_dims=leading_dims,
                grid=self.source_grid,
                keep_lazy=True,
            )
            aligned_shape = tuple(int(s) for s in aligned_raw.shape)
            if aligned_shape == hshape or aligned_shape == (n_src,):
                if aligned_shape != hshape:
                    aligned_raw = aligned_raw.reshape(hshape)
                return aligned_raw, False
            if leading_shape and (
                aligned_shape == leading_shape + hshape
                or aligned_shape == (*leading_shape, n_src)
            ):
                if aligned_shape != leading_shape + hshape:
                    aligned_raw = aligned_raw.reshape(leading_shape + hshape)
                return aligned_raw, bool(has_lead or leading_dims)
            raise ValueError(
                f"src_mask dims {src_mask.dims} do not match DataArray dims {da.dims} or horizontal dims {hdims}"
            )

        m: Any = src_mask if _is_dask_array(src_mask) else np.asarray(src_mask)
        m_shape = tuple(int(s) for s in m.shape)
        full_expected = leading_shape + hshape
        nfields = 1 if not leading_shape else int(math.prod(leading_shape))
        if da.dims != target_order and m_shape == da.shape:
            perm = tuple(da.get_axis_num(d) for d in target_order)
            m = m.transpose(perm)
            if not keep_lazy and not leading_shape and _is_dask_array(m):
                return np.asarray(m.compute()), False
            return m, bool(leading_shape)
        if m_shape == hshape or m_shape == (n_src,):
            if m_shape != hshape:
                m = m.reshape(hshape)
            if not keep_lazy and _is_dask_array(m):
                return np.asarray(m.compute()), False
            return m, False
        if leading_shape and m_shape == full_expected:
            return m, True
        if leading_shape and (
            m_shape == (nfields, n_src) or m_shape == (*leading_shape, n_src)
        ):
            return m.reshape(full_expected), True
        if leading_shape and m_shape == (nfields, *hshape):
            return m.reshape(full_expected), True
        raise ValueError(
            f"src_mask shape {m_shape} does not match horizontal shape {hshape} or full shape {da.shape}"
        )

    def _regrid_da_chunked_eager(
        self,
        obj: xr.DataArray,
        *,
        chunks=None,
        batch_size: int | None = None,
        src_mask=None,
        keep_attrs: bool = True,
        chunk_size: ChunkSizeSpec = None,
    ) -> xr.DataArray:
        from .zarr_io import _iter_dim_slices, _resolve_outer_chunk_sizes

        hdims, leading_dims = _extract_da_horiz_dims(obj, self.source_grid)
        eff_mask = (
            src_mask
            if src_mask is not None
            else self.method_kwargs.get(
                "src_mask", self.method_kwargs.get("source_mask")
            )
        )
        if not leading_dims or any(int(obj.sizes[d]) == 0 for d in leading_dims):
            eff_rg = self if src_mask is None else self._clone_with_src_mask(src_mask)
            return eff_rg.regrid_data_array(
                obj, keep_attrs=keep_attrs, chunk_size=chunk_size
            )

        mask_arr, mask_is_leading = self._normalize_da_mask_for_chunking(
            eff_mask, obj, hdims, leading_dims
        )
        orient = _resolve_regular_grid_orient(obj, hdims, self.source_grid)
        hshape = tuple(int(obj.sizes[d]) for d in hdims)
        if mask_arr is not None:
            mask_orient = _resolve_mask_orient(
                eff_mask, hdims, self.source_grid, fallback_orient=orient
            )
            if not mask_orient.is_identity:
                mask_arr = _apply_regular_grid_orient_to_mask(
                    mask_arr, mask_orient, horiz_shape=hshape
                )

        leading_shape = tuple(int(obj.sizes[d]) for d in leading_dims)
        concrete_cs = self._resolve_concrete_chunk_size(
            chunk_size,
            nlev=math.prod(leading_shape),
            itemsize=4 if np.dtype(obj.dtype) == np.float32 else 8,
        )
        default_batch = (
            concrete_cs
            if isinstance(concrete_cs, int) and concrete_cs > 0
            else DEFAULT_CHUNK_SIZE
        )
        outer_chunks = _resolve_outer_chunk_sizes(
            tuple(leading_dims),
            leading_shape,
            chunks=chunks,
            batch_size=batch_size,
            default_batch=default_batch,
        )
        target_order = (*leading_dims, *hdims)
        static_rg = (
            self._clone_with_src_mask(mask_arr)
            if (eff_mask is not None and not mask_is_leading)
            else self
        )
        out_arr: np.ndarray | None = None
        for slice_tuple in _iter_dim_slices(leading_shape, outer_chunks):
            sub = obj.isel(dict(zip(leading_dims, slice_tuple, strict=False)))
            if sub.dims != target_order:
                sub = sub.transpose(*target_order)
            if mask_is_leading:
                sub_mask = mask_arr[slice_tuple]
                eff_rg = self._clone_with_src_mask(sub_mask)
            else:
                eff_rg = static_rg
            sub_vals = np.asarray(sub.values)
            if not orient.is_identity:
                sub_vals = _apply_regular_grid_orient(sub_vals, orient)
            chunk_out = eff_rg.regrid_values(
                sub_vals,
                axis=-1,
                chunk_size=concrete_cs,
            )
            if out_arr is None:
                out_arr = np.empty(
                    leading_shape + self.target_shape, dtype=chunk_out.dtype
                )
            out_arr[slice_tuple] = chunk_out

        assert out_arr is not None
        return self._wrap_scalar_da(
            obj, out_arr, leading_dims, keep_attrs=keep_attrs, chunk_size=concrete_cs
        )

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
        chunk_size: ChunkSizeSpec = None,
    ) -> tuple[xr.DataArray, xr.DataArray]:
        from .zarr_io import _iter_dim_slices, _resolve_outer_chunk_sizes

        u_t, v_t, _, leading_dims, mask_arr, mask_is_leading, orient = (
            self._prepare_vector_da_pair(u, v, src_mask)
        )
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

        leading_shape = tuple(int(u_t.sizes[d]) for d in leading_dims)
        vec_itemsize = (
            4
            if (np.dtype(u_t.dtype) == np.float32 and np.dtype(v_t.dtype) == np.float32)
            else 8
        )
        concrete_cs = self._resolve_concrete_chunk_size(
            chunk_size,
            nlev=math.prod(leading_shape),
            itemsize=vec_itemsize,
            n_active_fields=2,
        )
        default_batch = (
            concrete_cs
            if isinstance(concrete_cs, int) and concrete_cs > 0
            else DEFAULT_CHUNK_SIZE
        )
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
            idx = dict(zip(leading_dims, slice_tuple, strict=False))
            u_sub = np.asarray(u_t.isel(idx).values)
            v_sub = np.asarray(v_t.isel(idx).values)
            if not orient.is_identity:
                u_sub = _apply_regular_grid_orient(u_sub, orient)
                v_sub = _apply_regular_grid_orient(v_sub, orient)
            sub_mask = mask_arr[slice_tuple] if mask_is_leading else mask_arr
            uc, vc = self._apply_vector_eager(
                u_sub,
                v_sub,
                rotate_from_grid=rotate_from_grid,
                rotate_to_grid=rotate_to_grid,
                src_mask=sub_mask,
                axis=-1,
                chunk_size=concrete_cs,
            )
            if u_out_arr is None:
                u_out_arr = np.empty(leading_shape + self.target_shape, dtype=uc.dtype)
                v_out_arr = np.empty(leading_shape + self.target_shape, dtype=vc.dtype)
            assert v_out_arr is not None
            u_out_arr[slice_tuple] = uc
            v_out_arr[slice_tuple] = vc

        assert u_out_arr is not None and v_out_arr is not None
        return self._wrap_vector_da_pair(
            u_t,
            v_t,
            u_out_arr,
            v_out_arr,
            leading_dims,
            keep_attrs=keep_attrs,
            rotate_to_grid=rotate_to_grid,
            chunk_size=chunk_size,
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
        chunk_size: ChunkSizeSpec | object = _USE_INSTANCE_CHUNK_SIZE,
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
            from .conservative import _has_explicit_horiz_budget_override

            resolved_chunk_size = self._resolve_chunk_size(chunk_size)

            eff_mask = (
                src_mask
                if src_mask is not None
                else self.method_kwargs.get(
                    "src_mask", self.method_kwargs.get("source_mask")
                )
            )
            if eff_mask is not None:
                self._validate_src_mask_supported()

            if _is_dask_array(obj):
                axes = _resolve_horizontal_axes(obj, self.source_shape, axis)
                rechunk_spec: dict[int, int] = {
                    ax: -1 for ax in axes if len(obj.chunks[ax]) > 1
                }
                leading_axes = tuple(i for i in range(obj.ndim) if i not in axes)
                if leading_axes and (
                    chunks is not None
                    or batch_size is not None
                    or _has_explicit_horiz_budget_override()
                ):
                    leading_shape = tuple(int(obj.shape[ax]) for ax in leading_axes)
                    concrete_cs = self._resolve_concrete_chunk_size(
                        resolved_chunk_size,
                        nlev=max(1, math.prod(leading_shape)),
                        itemsize=4 if np.dtype(obj.dtype) == np.float32 else 8,
                    )
                    default_batch = (
                        concrete_cs
                        if isinstance(concrete_cs, int) and concrete_cs > 0
                        else DEFAULT_CHUNK_SIZE
                    )
                    if isinstance(chunks, dict):
                        for ax_key, cval in chunks.items():
                            ax_i = int(ax_key)
                            ax_norm = ax_i + obj.ndim if ax_i < 0 else ax_i
                            if ax_norm not in axes:
                                rechunk_spec[ax_norm] = (
                                    -1 if cval is None else int(cval)
                                )
                    elif isinstance(chunks, tuple):
                        if len(chunks) == obj.ndim:
                            for ax_norm in leading_axes:
                                cval = chunks[ax_norm]
                                rechunk_spec[ax_norm] = (
                                    -1 if cval is None else int(cval)
                                )
                        elif len(chunks) == len(leading_axes):
                            for ax_norm, cval in zip(
                                leading_axes, chunks, strict=False
                            ):
                                rechunk_spec[ax_norm] = (
                                    -1 if cval is None else int(cval)
                                )
                        else:
                            raise ValueError(
                                f"chunks tuple length {len(chunks)} does not match array ndim {obj.ndim}"
                            )
                    else:
                        eff_sizes = _resolve_outer_chunk_sizes(
                            tuple(f"d{i}" for i in leading_axes),
                            leading_shape,
                            chunks=chunks,
                            batch_size=batch_size,
                            default_batch=default_batch,
                        )
                        for ax_norm, csz in zip(leading_axes, eff_sizes, strict=False):
                            if (
                                chunks is not None
                                or ax_norm == leading_axes[0]
                                or csz < obj.shape[ax_norm]
                            ):
                                rechunk_spec[ax_norm] = csz
                    for ax in axes:
                        rechunk_spec[ax] = -1
                arr_dask = obj.rechunk(rechunk_spec) if rechunk_spec else obj
                eff_rg = (
                    self._clone_with_src_mask(src_mask)
                    if src_mask is not None
                    else self
                )
                return eff_rg.regrid_values(
                    arr_dask,
                    axis=axis,
                    chunk_size=resolved_chunk_size,
                    num_threads=num_threads,
                )

            if is_dataarray(obj):
                if vector_pairs is not None:
                    raise ValueError(
                        "vector_pairs is only supported for xarray.Dataset inputs"
                    )
                if _is_dask_xarray(obj):
                    aligned = self._align_lazy_da_chunks(
                        obj,
                        chunks=chunks,
                        batch_size=batch_size,
                        chunk_size=resolved_chunk_size,
                    )
                    eff_rg = (
                        self
                        if src_mask is None
                        else self._clone_with_src_mask(src_mask)
                    )
                    return eff_rg.regrid_data_array(
                        aligned,
                        keep_attrs=keep_attrs,
                        chunk_size=resolved_chunk_size,
                        num_threads=num_threads,
                    )
                return self._regrid_da_chunked_eager(
                    obj,
                    chunks=chunks,
                    batch_size=batch_size,
                    src_mask=src_mask,
                    keep_attrs=keep_attrs,
                    chunk_size=resolved_chunk_size,
                )

            if is_dataset(obj):
                scalar_vars, pairs, non_horiz_vars, horiz_specs = _select_dataset_plan(
                    obj,
                    self,
                    variables=variables,
                    vector_pairs=vector_pairs,
                    skip_non_horizontal=skip_non_horizontal,
                )
                selected_all = [*scalar_vars, *(n for pair in pairs for n in pair)]
                extra_hnames = [d for hdims, _ in horiz_specs.values() for d in hdims]
                out = self._init_output_dataset(
                    obj,
                    method_label=self.method if not pairs else f"{self.method}:chunked",
                    variables=selected_all,
                    chunk_size=resolved_chunk_size,
                    keep_attrs=keep_attrs,
                    extra_hnames=extra_hnames,
                )

                for name in scalar_vars:
                    da = obj[name]
                    if _is_dask_xarray(da):
                        aligned = self._align_lazy_da_chunks(
                            da,
                            chunks=chunks,
                            batch_size=batch_size,
                            chunk_size=resolved_chunk_size,
                        )
                        eff_rg = (
                            self
                            if src_mask is None
                            else self._clone_with_src_mask(src_mask)
                        )
                        out[name] = eff_rg.regrid_data_array(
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
                            src_mask=src_mask,
                            keep_attrs=keep_attrs,
                            chunk_size=resolved_chunk_size,
                        )

                for u_name, v_name in pairs:
                    u_da = obj[u_name]
                    v_da = obj[v_name]
                    if _is_dask_xarray(u_da) or _is_dask_xarray(v_da):
                        u_aligned = (
                            self._align_lazy_da_chunks(
                                u_da,
                                chunks=chunks,
                                batch_size=batch_size,
                                chunk_size=resolved_chunk_size,
                            )
                            if _is_dask_xarray(u_da)
                            else u_da
                        )
                        v_aligned = (
                            self._align_lazy_da_chunks(
                                v_da,
                                chunks=chunks,
                                batch_size=batch_size,
                                chunk_size=resolved_chunk_size,
                            )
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

                referenced = _referenced_grid_mapping_names(obj)
                for name in non_horiz_vars:
                    nh = _strip_grid_mapping_coords(
                        obj[name], referenced_names=referenced
                    )
                    if not keep_attrs:
                        nh = nh.copy(deep=False)
                        nh.attrs = {}
                    out[name] = nh
                return out

            # Eager NumPy / array-like path (zero Dask dependency)
            arr = np.asarray(obj)
            expected_shape = _resolve_input_horiz_shape(
                arr.shape, self.source_shape, self.source_grid, axis
            )
            horizontal_ndim = len(expected_shape)
            moved, leading_shape, moved_back = _move_horizontal_to_end(
                arr, expected_shape, axis
            )
            if not leading_shape:
                eff_rg = (
                    self._clone_with_src_mask(src_mask)
                    if src_mask is not None
                    else self
                )
                return eff_rg.regrid_values(
                    arr, axis=axis, chunk_size=resolved_chunk_size
                )
            if 0 in leading_shape:
                work_dtype = np.float32 if arr.dtype == np.float32 else np.float64
                empty_res = np.empty(
                    leading_shape + self.target_shape, dtype=work_dtype
                )
                if moved_back is None:
                    return empty_res
                return _move_regrid_horizontal_from_end(
                    empty_res, self.target_shape, moved_back, horizontal_ndim
                )

            leading_axes = tuple(
                i
                for i in range(arr.ndim)
                if i not in _resolve_horizontal_axes(arr, expected_shape, axis)
            )
            concrete_numpy_cs = self._resolve_concrete_chunk_size(
                resolved_chunk_size,
                nlev=math.prod(leading_shape),
                itemsize=4 if arr.dtype == np.float32 else 8,
            )
            numpy_default_batch = (
                concrete_numpy_cs
                if isinstance(concrete_numpy_cs, int) and concrete_numpy_cs > 0
                else DEFAULT_CHUNK_SIZE
            )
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
                default_batch=numpy_default_batch,
            )
            mask_moved = None
            mask_is_leading = False
            if eff_mask is not None:
                n_src = int(math.prod(expected_shape))
                nfields = int(math.prod(leading_shape))
                if is_dataarray(eff_mask):
                    aligned_m, _ = _align_labeled_mask(
                        eff_mask,
                        expected_shape=expected_shape,
                        leading_shape=leading_shape,
                        grid=self.source_grid,
                        keep_lazy=False,
                    )
                    m_np = np.asarray(aligned_m)
                else:
                    m_raw = _move_mask_if_matching_input(
                        eff_mask,
                        input_shape=arr.shape,
                        expected_shape=expected_shape,
                        axis=axis,
                        moved_back=moved_back,
                    )
                    m_np = np.asarray(m_raw)
                if m_np.shape == expected_shape or m_np.shape == (n_src,):
                    mask_moved = (
                        m_np
                        if m_np.shape == expected_shape
                        else m_np.reshape(expected_shape)
                    )
                elif m_np.shape == leading_shape + expected_shape:
                    mask_moved = m_np
                    mask_is_leading = True
                elif m_np.shape == (nfields, *expected_shape):
                    mask_moved = m_np.reshape(leading_shape + expected_shape)
                    mask_is_leading = True
                elif m_np.shape == (nfields, n_src) or m_np.shape == (
                    *leading_shape,
                    n_src,
                ):
                    mask_moved = m_np.reshape(leading_shape + expected_shape)
                    mask_is_leading = True
                else:
                    raise ValueError(
                        f"src_mask shape {m_np.shape} does not match source horizontal shape {expected_shape} "
                        f"or full batch shape {leading_shape + expected_shape}"
                    )
            static_rg = (
                self._clone_with_src_mask(mask_moved)
                if (eff_mask is not None and not mask_is_leading)
                else self
            )
            out_arr: np.ndarray | None = None
            for slice_tuple in _iter_dim_slices(leading_shape, outer_chunk_sizes):
                eff_rg = (
                    self._clone_with_src_mask(mask_moved[slice_tuple])
                    if (mask_is_leading and mask_moved is not None)
                    else static_rg
                )
                chunk_out = eff_rg.regrid_values(
                    moved[slice_tuple],
                    axis=-1,
                    chunk_size=concrete_numpy_cs,
                )
                if out_arr is None:
                    out_arr = np.empty(
                        leading_shape + self.target_shape, dtype=chunk_out.dtype
                    )
                out_arr[slice_tuple] = chunk_out

            assert out_arr is not None
            if moved_back is None:
                return out_arr
            return _move_regrid_horizontal_from_end(
                out_arr, self.target_shape, moved_back, horizontal_ndim
            )

    def _normalize_regrid_slab_source(
        self,
        obj: Any,
        *,
        axis: int | tuple[int, ...],
    ) -> tuple[Any, tuple[int, ...], tuple[int, ...], tuple[int, ...] | None]:
        """Move horizontal dimension(s) of ``obj`` to the trailing axes."""
        if is_dataarray(obj):
            hdims, leading_dims = _extract_da_horiz_dims(obj, self.source_grid)
            target_order = (*leading_dims, *hdims)
            transposed = (
                obj if obj.dims == target_order else obj.transpose(*target_order)
            )
            moved = (
                transposed.data
                if _is_dask_xarray(transposed)
                else np.asarray(transposed.data)
            )
            leading_shape = tuple(int(transposed.sizes[d]) for d in leading_dims)
            expected_shape = tuple(int(transposed.sizes[d]) for d in hdims)
            moved_back = (
                tuple(obj.get_axis_num(d) for d in hdims)
                if obj.dims != target_order
                else None
            )
            return moved, leading_shape, expected_shape, moved_back
        arr = obj if _is_dask_array(obj) else np.asarray(obj)
        expected_shape = _resolve_input_horiz_shape(
            arr.shape, self.source_shape, self.source_grid, axis
        )
        axes = _resolve_horizontal_axes(arr, expected_shape, axis)
        leading_axes = tuple(i for i in range(arr.ndim) if i not in axes)
        perm = leading_axes + axes
        moved_back_arr: tuple[int, ...] | None
        if perm == tuple(range(arr.ndim)):
            moved = arr
            moved_back_arr = None
        elif _is_dask_array(arr):
            moved = arr.transpose(perm)
            moved_back_arr = axes
        else:
            moved = np.transpose(arr, perm)
            moved_back_arr = axes
        leading_shape = tuple(int(moved.shape[i]) for i in range(len(leading_axes)))
        return moved, leading_shape, expected_shape, moved_back_arr

    def _plan_slab_ranges(
        self,
        leading_shape: tuple[int, ...],
        *,
        itemsize: int,
        chunk_size: ChunkSizeSpec | object,
        bottom_up: bool,
        cost_n_fields: int,
        budget_n_fields: int,
    ) -> tuple[ChunkSizeSpec, list[tuple[int, int]], tuple[int, ...]]:
        eff_spec = self._resolve_chunk_size(chunk_size)
        if leading_shape and 0 in leading_shape:
            self._resolve_concrete_chunk_size(
                eff_spec, nlev=1, itemsize=itemsize, n_active_fields=budget_n_fields
            )
            return eff_spec, [], ()
        nlev = leading_shape[0] if leading_shape else 1
        inner_leading = leading_shape[1:]
        inner_planes = math.prod(inner_leading) if inner_leading else 1
        ncol_per_slab_level = inner_planes * max(
            int(np.prod(self.source_shape)),
            int(np.prod(self.target_shape)),
        )
        op_profile = self.operator_cost_profile(itemsize, n_active_fields=cost_n_fields)
        eff_chunk_size = resolve_slab_chunk_size(
            nlev,
            ncol_per_slab_level,
            itemsize,
            n_active_fields=budget_n_fields,
            chunk_size=eff_spec,
            operator=op_profile,
        )
        return (
            eff_spec,
            _slab_ranges(nlev, eff_chunk_size, bottom_up=bottom_up),
            inner_leading,
        )

    @staticmethod
    def _materialize_slab_slice(
        moved: Any, leading_shape: tuple[int, ...], k_start: int, k_stop: int
    ) -> Any:
        sub: Any = moved[k_start:k_stop] if leading_shape else moved
        return np.asarray(sub.compute()) if _is_dask_array(sub) else sub

    @staticmethod
    def _is_known_zero_size(shape: Sequence[Any], size: Any = None) -> bool:
        has_unknown = any(
            isinstance(sz, (float, np.floating)) and math.isnan(sz) for sz in shape
        ) or (isinstance(size, (float, np.floating)) and math.isnan(size))
        return not has_unknown and (size == 0 or any(sz == 0 for sz in shape))

    @staticmethod
    def _materialize_slab_slices(
        moved_list: Sequence[Any],
        leading_shape: tuple[int, ...],
        k_start: int,
        k_stop: int,
    ) -> list[Any]:
        subs: list[Any] = [
            moved[k_start:k_stop] if leading_shape else moved for moved in moved_list
        ]
        dask_indices: list[int] = []
        dask_subs: list[Any] = []
        for idx, sub in enumerate(subs):
            if _is_dask_array(sub):
                if Regridder._is_known_zero_size(sub.shape, getattr(sub, "size", 1)):
                    subs[idx] = np.empty(sub.shape, dtype=sub.dtype)
                else:
                    dask_indices.append(idx)
                    dask_subs.append(sub)
        if dask_subs:
            import dask

            computed = dask.compute(*dask_subs)
            for idx, arr in zip(dask_indices, computed, strict=False):
                subs[idx] = np.asarray(arr)
        return subs

    def iter_regrid_slabs(
        self,
        obj: Any,
        *,
        axis: int | tuple[int, ...] = -1,
        chunk_size: ChunkSizeSpec | object = _USE_INSTANCE_CHUNK_SIZE,
        bottom_up: bool = False,
        reuse_buffer: bool = False,
        out: np.ndarray | None = None,
        num_threads: int | None = None,
    ) -> Iterator[tuple[int, int, np.ndarray]]:
        """Yield ``(k_start, k_stop, slab)`` regridded slices without full 3D materialization.

        Moves horizontal dimension(s) to the end and iterates contiguous slabs along
        the leading outer dimension (supporting NumPy arrays, Dask arrays, and
        ``xarray.DataArray`` objects). When ``bottom_up=True``, ``k_stop`` descends
        from ``nlev`` down to ``0`` for direct chaining into
        :class:`~fullpos.StreamingVerticalInterpAccumulator` or
        :class:`~fullpos.StreamingColumnIntegralAccumulator`. When ``reuse_buffer=True``
        (or ``out`` is supplied), a single slab workspace is allocated once and
        reused across iterations via ``*_into`` kernels or in-place writes.
        """
        moved, leading_shape, _, _ = self._normalize_regrid_slab_source(obj, axis=axis)

        work_dtype = (
            np.dtype(np.float32)
            if np.dtype(moved.dtype) == np.float32
            else np.dtype(np.float64)
        )
        out_dtype = self._regrid_output_dtype(work_dtype)
        eff_spec, ranges, inner_leading = self._plan_slab_ranges(
            leading_shape,
            itemsize=work_dtype.itemsize,
            chunk_size=chunk_size,
            bottom_up=bottom_up,
            cost_n_fields=math.prod(leading_shape[1:]) if len(leading_shape) > 1 else 1,
            budget_n_fields=1,
        )
        if not ranges:
            return iter(())
        inner_cs: ChunkSizeSpec = None if len(leading_shape) <= 1 else eff_spec
        use_buf = bool(reuse_buffer or out is not None)
        max_k = max((k1 - k0 for k0, k1 in ranges), default=1)
        expected_buf_shape = (
            (max_k, *inner_leading, *self.target_shape)
            if leading_shape
            else self.target_shape
        )
        shared_buf: np.ndarray | None = None
        if use_buf:
            if out is None:
                shared_buf = np.empty(expected_buf_shape, dtype=out_dtype)
            else:
                if not isinstance(out, np.ndarray):
                    raise ValueError(
                        f"out must be a numpy.ndarray, got {type(out).__name__}"
                    )
                if (
                    out.dtype != out_dtype
                    or not out.flags.c_contiguous
                    or not out.flags.writeable
                ):
                    raise ValueError(
                        "out must be a C-contiguous writable array matching output dtype"
                    )
                if leading_shape:
                    if (
                        out.ndim != len(expected_buf_shape)
                        or out.shape[0] < max_k
                        or out.shape[1:] != expected_buf_shape[1:]
                    ):
                        raise ValueError(
                            f"out must have shape (>= {max_k}, *{expected_buf_shape[1:]}), got {out.shape}"
                        )
                elif out.shape != self.target_shape:
                    raise ValueError(
                        f"out must have shape {self.target_shape}, got {out.shape}"
                    )
                shared_buf = out

        def _iter() -> Iterator[tuple[int, int, np.ndarray]]:
            for k_start, k_stop in ranges:
                sub = self._materialize_slab_slice(
                    moved, leading_shape, k_start, k_stop
                )
                if shared_buf is not None:
                    slab_buf = (
                        shared_buf[: k_stop - k_start] if leading_shape else shared_buf
                    )
                    self._regrid_into(
                        sub,
                        out=slab_buf,
                        axis=-1,
                        chunk_size=inner_cs,
                        num_threads=num_threads,
                    )
                    yield k_start, k_stop, slab_buf
                else:
                    slab = self.regrid_values(
                        sub,
                        axis=-1,
                        chunk_size=inner_cs,
                        num_threads=num_threads,
                    )
                    yield k_start, k_stop, np.asarray(slab)

        return _iter()

    def _prepare_multi_field_inputs(
        self,
        fields: Sequence[Any],
        *,
        axis: int | tuple[int, ...],
    ) -> tuple[
        list[Any],
        tuple[int, ...],
        tuple[int, ...],
        tuple[int, ...] | None,
        np.dtype[Any],
    ]:
        fields_seq = tuple(fields)
        if not fields_seq:
            raise ValueError("fields must not be empty")
        moved_list: list[Any] = []
        ref_leading: tuple[int, ...] | None = None
        ref_expected: tuple[int, ...] | None = None
        ref_moved_back: tuple[int, ...] | None = None
        for idx, fld in enumerate(fields_seq):
            moved, leading_shape, expected_shape, moved_back = (
                self._normalize_regrid_slab_source(fld, axis=axis)
            )
            if idx == 0:
                ref_leading = leading_shape
                ref_expected = expected_shape
                ref_moved_back = moved_back
            else:
                if leading_shape != ref_leading:
                    raise ValueError(
                        f"all fields must have identical non-horizontal shapes; "
                        f"field 0 has {ref_leading}, field {idx} has {leading_shape}"
                    )
                if expected_shape != ref_expected or moved_back != ref_moved_back:
                    raise ValueError(
                        "all fields must share identical horizontal layout and axis ordering"
                    )
            moved_list.append(moved)
        assert ref_leading is not None and ref_expected is not None
        all_f32 = all(np.dtype(m.dtype) == np.float32 for m in moved_list)
        work_dtype = np.dtype(np.float32) if all_f32 else np.dtype(np.float64)
        return moved_list, ref_leading, ref_expected, ref_moved_back, work_dtype

    def regrid_fields_batch(
        self,
        fields: Sequence[Any],
        *,
        axis: int | tuple[int, ...] = -1,
        chunk_size: ChunkSizeSpec | object = _USE_INSTANCE_CHUNK_SIZE,
        num_threads: int | None = None,
    ) -> tuple[np.ndarray, ...]:
        """Regrid multiple identically shaped fields in ONE packed plan/CSR sweep per slab.

        Stacks ``fields`` (e.g., ``[u, v, q]``) along the batch axis so CSR weight
        tables or horizontal regular/spectral plans are swept once instead of
        ``len(fields)`` separate times, returning ``tuple[np.ndarray, ...]`` with
        matching shapes and original axis order.
        """
        with scoped_threads(num_threads):
            moved_list, leading_shape, expected_shape, moved_back, work_dtype = (
                self._prepare_multi_field_inputs(fields, axis=axis)
            )
            n_fields = len(moved_list)
            horiz_ndim = len(expected_shape)

            def _restore(arr_out: np.ndarray) -> np.ndarray:
                if moved_back is None:
                    return arr_out
                return _move_regrid_horizontal_from_end(
                    arr_out, self.target_shape, moved_back, horiz_ndim
                )

            out_dtype = self._regrid_output_dtype(work_dtype)
            if leading_shape and 0 in leading_shape:
                return tuple(
                    _restore(
                        np.empty(leading_shape + self.target_shape, dtype=out_dtype)
                    )
                    for _ in range(n_fields)
                )

            if any(_is_dask_array(m) for m in moved_list):
                import dask.array as da

                dask_inputs = [
                    m if _is_dask_array(m) else da.from_array(m, chunks=m.shape)
                    for m in moved_list
                ]
                stacked_da = da.stack(dask_inputs, axis=0)
                resolved_cs = self._resolve_chunk_size(chunk_size)
                out_da = self._regrid_lazy_values(
                    stacked_da,
                    axis=tuple(range(stacked_da.ndim - horiz_ndim, stacked_da.ndim)),
                    chunk_size=resolved_cs,
                    num_threads=num_threads,
                )
                return tuple(_restore(out_da[i]) for i in range(n_fields))

            use_direct_per_field = (
                self._fpw is None and self._get_regular_into_geom() is not None
            )
            nlev = leading_shape[0] if leading_shape else 1
            eff_chunk_size = self._resolve_concrete_chunk_size(
                chunk_size,
                nlev=nlev,
                itemsize=work_dtype.itemsize,
                n_active_fields=n_fields,
            )
            if eff_chunk_size is None or eff_chunk_size >= nlev or not leading_shape:
                out_stacked = np.empty(
                    (n_fields, *leading_shape, *self.target_shape), dtype=out_dtype
                )
                if use_direct_per_field:
                    for idx, m in enumerate(moved_list):
                        m_in = (
                            m
                            if np.dtype(m.dtype) == work_dtype
                            else np.ascontiguousarray(m, dtype=work_dtype)
                        )
                        self._regrid_into(
                            m_in,
                            out=out_stacked[idx],
                            axis=-1,
                            chunk_size=None,
                            num_threads=num_threads,
                        )
                else:
                    in_stacked = np.empty(
                        (n_fields, *leading_shape, *expected_shape), dtype=work_dtype
                    )
                    for idx, m in enumerate(moved_list):
                        in_stacked[idx] = m
                    self._regrid_into(
                        in_stacked,
                        out=out_stacked,
                        axis=-1,
                        chunk_size=None,
                        num_threads=num_threads,
                    )
                return tuple(_restore(out_stacked[i]) for i in range(n_fields))

            outs = [
                np.empty(leading_shape + self.target_shape, dtype=out_dtype)
                for _ in range(n_fields)
            ]
            for k_start, k_stop, slabs in self.iter_regrid_fields_slabs(
                moved_list,
                axis=-1,
                chunk_size=eff_chunk_size,
                bottom_up=False,
                reuse_buffer=True,
                num_threads=num_threads,
            ):
                for idx in range(n_fields):
                    outs[idx][k_start:k_stop] = slabs[idx]
            return tuple(_restore(arr_out) for arr_out in outs)

    def iter_regrid_fields_slabs(
        self,
        fields: Sequence[Any],
        *,
        axis: int | tuple[int, ...] = -1,
        chunk_size: ChunkSizeSpec | object = _USE_INSTANCE_CHUNK_SIZE,
        bottom_up: bool = False,
        reuse_buffer: bool = False,
        num_threads: int | None = None,
    ) -> Iterator[tuple[int, int, tuple[np.ndarray, ...]]]:
        """Yield ``(k_start, k_stop, (slab_0, slab_1, ...))`` for stacked multi-field regridding.

        Stacks ``(n_fields * slab_k, ...)`` per slab into one ``*_into`` / ``regrid_values``
        sweep, cutting CSR/plan table traversals from ``len(fields)`` to ``1``.
        """
        moved_list, leading_shape, expected_shape, _, work_dtype = (
            self._prepare_multi_field_inputs(fields, axis=axis)
        )
        n_fields = len(moved_list)
        _, ranges, inner_leading = self._plan_slab_ranges(
            leading_shape,
            itemsize=work_dtype.itemsize,
            chunk_size=chunk_size,
            bottom_up=bottom_up,
            cost_n_fields=n_fields,
            budget_n_fields=n_fields,
        )
        if not ranges:
            return iter(())
        max_k = max((k1 - k0 for k0, k1 in ranges), default=1)
        use_direct_per_field = (
            self._fpw is None and self._get_regular_into_geom() is not None
        )
        out_dtype = self._regrid_output_dtype(work_dtype)

        if use_direct_per_field:
            direct_out_buf: np.ndarray | None = None
            if reuse_buffer:
                direct_out_shape = (
                    (n_fields, max_k, *inner_leading, *self.target_shape)
                    if leading_shape
                    else (n_fields, *self.target_shape)
                )
                direct_out_buf = np.empty(direct_out_shape, dtype=out_dtype)

            def _iter_direct() -> Iterator[tuple[int, int, tuple[np.ndarray, ...]]]:
                for k_start, k_stop in ranges:
                    actual_k = k_stop - k_start
                    sub_list = self._materialize_slab_slices(
                        moved_list, leading_shape, k_start, k_stop
                    )
                    slabs: list[np.ndarray] = []
                    for idx, sub_m in enumerate(sub_list):
                        if np.dtype(sub_m.dtype) != work_dtype:
                            sub_m = np.ascontiguousarray(sub_m, dtype=work_dtype)
                        if direct_out_buf is not None:
                            out_slice = (
                                direct_out_buf[idx, :actual_k]
                                if leading_shape
                                else direct_out_buf[idx]
                            )
                            self._regrid_into(
                                sub_m,
                                out=out_slice,
                                axis=-1,
                                chunk_size=None,
                                num_threads=num_threads,
                            )
                            slabs.append(out_slice)
                        else:
                            slabs.append(
                                np.asarray(
                                    self.regrid_values(
                                        sub_m,
                                        axis=-1,
                                        chunk_size=None,
                                        num_threads=num_threads,
                                    )
                                )
                            )
                    yield k_start, k_stop, tuple(slabs)

            return _iter_direct()

        in_buf_shape = (
            (n_fields * max_k, *inner_leading, *expected_shape)
            if leading_shape
            else (n_fields, *expected_shape)
        )
        in_buf = np.empty(in_buf_shape, dtype=work_dtype)
        out_buf: np.ndarray | None = None
        if reuse_buffer:
            out_buf_shape = (
                (n_fields * max_k, *inner_leading, *self.target_shape)
                if leading_shape
                else (n_fields, *self.target_shape)
            )
            out_buf = np.empty(out_buf_shape, dtype=out_dtype)

        def _iter() -> Iterator[tuple[int, int, tuple[np.ndarray, ...]]]:
            for k_start, k_stop in ranges:
                actual_k = k_stop - k_start
                n_rows = n_fields * actual_k
                in_view = in_buf[:n_rows]
                in_reshaped = (
                    in_view.reshape(
                        (n_fields, actual_k, *inner_leading, *expected_shape)
                    )
                    if leading_shape
                    else in_view
                )
                sub_list = self._materialize_slab_slices(
                    moved_list, leading_shape, k_start, k_stop
                )
                for idx, sub_m in enumerate(sub_list):
                    in_reshaped[idx] = sub_m

                if out_buf is not None:
                    out_view = out_buf[:n_rows]
                    self._regrid_into(
                        in_view,
                        out=out_view,
                        axis=-1,
                        chunk_size=None,
                        num_threads=num_threads,
                    )
                    out_raw: Any = out_view
                else:
                    out_raw = np.asarray(
                        self.regrid_values(
                            in_view,
                            axis=-1,
                            chunk_size=None,
                            num_threads=num_threads,
                        )
                    )
                out_reshaped = (
                    out_raw.reshape(
                        (n_fields, actual_k, *inner_leading, *self.target_shape)
                    )
                    if leading_shape
                    else out_raw
                )
                yield (
                    k_start,
                    k_stop,
                    tuple(out_reshaped[idx] for idx in range(n_fields)),
                )

        return _iter()

    def _resolve_chunk_size(self, chunk_size: ChunkSizeSpec | object) -> ChunkSizeSpec:
        if chunk_size is _USE_INSTANCE_CHUNK_SIZE:
            return self.chunk_size
        return chunk_size  # type: ignore[return-value]

    def _resolve_concrete_chunk_size(
        self,
        chunk_size: ChunkSizeSpec | object,
        *,
        nlev: int,
        itemsize: int,
        n_active_fields: int = 1,
    ) -> int | None:
        spec = self._resolve_chunk_size(chunk_size)
        if spec is None:
            return None
        ncol = max(int(np.prod(self.source_shape)), int(np.prod(self.target_shape)))
        op_profile = self.operator_cost_profile(
            max(1, int(itemsize)), n_active_fields=n_active_fields
        )
        return resolve_slab_chunk_size(
            max(1, int(nlev)),
            ncol,
            max(1, int(itemsize)),
            n_active_fields=n_active_fields,
            chunk_size=spec,
            operator=op_profile,
        )


def save_weights(regridder: Regridder, path: str | os.PathLike[str]) -> Path:
    """Save a :class:`Regridder`'s CSR or 12-point monotonic stencil weights to ``.fpw``; see :meth:`Regridder.save_weights`."""
    if not isinstance(regridder, Regridder):
        raise TypeError(
            f"save_weights expects a Regridder instance, got {type(regridder).__name__}"
        )
    return regridder.save_weights(path)


def load_weights(
    path: str | os.PathLike[str],
    *,
    mmap: bool = True,
    verify_checksum: bool = True,
    missing_policy: str | None = None,
    nonlinear: str | None = None,
    chunk_size: int | None | object = _USE_INSTANCE_CHUNK_SIZE,
    max_metadata_bytes: int | None = None,
    max_grid_metadata_bytes: int | None = None,
) -> Regridder:
    """Load a :class:`Regridder` from a binary ``.fpw`` file (read-only ``mmap`` by default); see :meth:`Regridder.from_weights`."""
    return Regridder.from_weights(
        path,
        mmap=mmap,
        verify_checksum=verify_checksum,
        missing_policy=missing_policy,
        nonlinear=nonlinear,
        chunk_size=chunk_size,
        max_metadata_bytes=max_metadata_bytes,
        max_grid_metadata_bytes=max_grid_metadata_bytes,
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
            if not (
                isinstance(source_grid, GaussianGrid)
                and isinstance(target_grid, GaussianGrid)
            ):
                raise FullposGridError(
                    "method='spectral' only supports Gaussian O*/F*/N* grid pairs",
                    hint="Use method='bilinear' or 'conservative' for non-Gaussian grids.",
                )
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
    }
    if is_unstructured_method(normalized):
        return _canonical_unstructured_method(normalized), implied_mono
    return aliases.get(normalized, normalized), implied_mono


def _horizontal_dims(grid) -> tuple[str, ...]:
    if isinstance(grid, GaussianGrid):
        return ("values",) if grid.is_reduced else ("latitude", "longitude")
    if isinstance(grid, RegularLatLonGrid):
        return ("latitude", "longitude")
    if isinstance(grid, (HealpixGrid, UnstructuredGrid)):
        return ("values",)
    if isinstance(grid, (ProjectedGrid, CurvilinearGrid)):
        return ("y", "x")
    if isinstance(grid, CubedSphereGrid):
        return ("panel", "y", "x")
    return _target_horiz_coords(grid)[0]


def _has_horizontal_dims_for_grid(obj: xr.DataArray, grid) -> bool:
    try:
        _extract_da_horiz_dims(obj, grid)
        return True
    except ValueError:
        return False


def _safe_latlon_rad_with_disk_mask(
    grid,
    *,
    lon0: float = 0.0,
    nextafter_lon: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    lats_rad, lons_rad = _target_latlon_rad_1d(
        grid, lon0=lon0, nextafter_lon=nextafter_lon
    )
    if isinstance(grid, ProjectedGrid) and grid.projection in {
        "space_view",
        "albers",
        "laea",
    }:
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
    if (
        method == "linear"
        and isinstance(src, GaussianGrid)
        and isinstance(tgt, GaussianGrid)
    ):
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
    if method == "quadratic12" and get_opt_bool(kw, "shape_preserving", False):
        raise ValueError(
            "method='quadratic12' with shape_preserving/monotonic=True is non-linear (data-dependent clamping) "
            "and cannot be represented as a static CSR weight matrix"
        )
    if method == "conservative_2nd" or (
        method == "conservative" and get_opt_int(kw, "order", 1) == 2
    ):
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
        if pp is not None and str(pp).strip().lower().replace("-", "_") not in {
            "none",
            "off",
        }:
            raise ValueError(
                f"conservative property_preservation={pp!r} is a non-linear data-dependent filter and has no static CSR weight matrix"
            )
        stat = kw.get("stat")
        if stat is not None or kw.get("quantile") is not None:
            norm_stat = (
                None if stat is None else str(stat).strip().lower().replace("-", "_")
            )
            if norm_stat not in {
                "weighted_mean",
                "weighted",
                "area_mean",
                "gridbox_average",
            }:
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
            raise TypeError(
                f"unexpected kwargs for conservative CSR extraction: {sorted(bad_kw)}"
            )
        src_spec = grid_to_conservative_spec(src)
        tgt_spec = grid_to_conservative_spec(tgt)
        if isinstance(src, CubedSphereGrid) or isinstance(tgt, CubedSphereGrid):
            return _load_rs_fn("csr_extract_cubed_sphere_conservative")(
                src_spec, tgt_spec
            )
        return _load_rs_fn("csr_extract_conservative")(src_spec, tgt_spec)

    # 2. Unstructured methods & Unstructured/Curvilinear/Projected/CubedSphere sources
    if (
        is_unstructured_method(method)
        or isinstance(
            src, (UnstructuredGrid, CurvilinearGrid, ProjectedGrid, CubedSphereGrid)
        )
        or (isinstance(src, RegularLatLonGrid) and src.is_irregular_ll)
    ):
        return _extract_unstructured_csr(src, tgt, method, kw)

    # 3. HEALPix source or target
    if isinstance(src, HealpixGrid) or isinstance(tgt, HealpixGrid):
        return _extract_healpix_csr(
            src, tgt, method, kw, polar_mode=regridder.polar_mode
        )

    # 4. Regular/Reduced Gaussian or RegularLatLon source -> any non-HEALPix target
    return _extract_regular_or_halo_csr(
        src, tgt, method, kw, polar_mode=regridder.polar_mode
    )


def _extract_unstructured_csr(
    src,
    tgt,
    method: str,
    kw: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[int, int]]:
    from .unstructured import (
        _prepare_1d_f64_weights,
        _prepare_bool_1d_lsm,
    )

    dispatched = resolve_unstructured_dispatch(src, method, kw)
    if dispatched is None:
        raise ValueError(
            f"unsupported unstructured method {method!r} for CSR extraction"
        )
    eff_method, kw = dispatched
    if is_unstructured_method(eff_method):
        eff_method = _canonical_unstructured_method(eff_method)

    s_lats_rad, s_lons_rad, src_disk_mask = _safe_latlon_rad_with_disk_mask(src)
    t_lats_rad, t_lons_rad, tgt_disk_mask = _safe_latlon_rad_with_disk_mask(tgt)
    src_shape = _horizontal_shape(src)
    tgt_shape = _horizontal_shape(tgt)
    src_n = int(np.prod(src_shape))
    tgt_n = int(np.prod(tgt_shape))
    src_valid_idx = None if src_disk_mask is None else np.flatnonzero(src_disk_mask)

    if eff_method in {"knn", "nearest_lsm", "nearest_lsm_lowest_index"}:
        weighting = kw.get("weighting", "inverse_distance")
        if eff_method in {"nearest_lsm", "nearest_lsm_lowest_index"}:
            weighting = kw.get("weighting", eff_method)
        s_lsm = _prepare_bool_1d_lsm(
            kw.get("src_lsm"),
            expected_shape=src_shape,
            npoints=src_n,
            name="src_lsm",
            grid=src,
        )
        t_lsm = _prepare_bool_1d_lsm(
            kw.get("tgt_lsm"),
            expected_shape=tgt_shape,
            npoints=tgt_n,
            name="tgt_lsm",
            grid=tgt,
        )
        eff_s_lats = s_lats_rad if src_valid_idx is None else s_lats_rad[src_valid_idx]
        eff_s_lons = s_lons_rad if src_valid_idx is None else s_lons_rad[src_valid_idx]
        eff_s_lsm = (
            s_lsm if (s_lsm is None or src_valid_idx is None) else s_lsm[src_valid_idx]
        )
        eff_planet_radius = resolve_grid_radius(
            src, radius=kw.get("radius"), fallback_grid=tgt
        )
        rp, ci, ws, sh = _load_rs_fn("csr_extract_knn")(
            eff_s_lats,
            eff_s_lons,
            t_lats_rad,
            t_lons_rad,
            pick=kw.get("pick", "n_closest"),
            k=get_opt_int(kw, "k", 4),
            radius_m=kw.get("radius_m"),
            weighting=weighting,
            weight_radius_m=kw.get("weight_radius_m"),
            power=kw.get("power"),
            sigma_m=kw.get("sigma_m"),
            delta_m=kw.get("delta_m"),
            src_lsm=eff_s_lsm,
            tgt_lsm=t_lsm,
            lsm_adjustment=get_opt_float(kw, "lsm_adjustment", 0.2, reject_bool=True),
            cressman_fallback_nearest=get_opt_bool(
                kw, "cressman_fallback_nearest", True
            ),
            stable_ties=get_opt_bool(kw, "stable_ties", True),
            distance_tolerance_m=kw.get("distance_tolerance_m"),
            weight_prune_epsilon=kw.get("weight_prune_epsilon"),
            planet_radius_m=eff_planet_radius,
        )
        if src_valid_idx is not None:
            ci = np.ascontiguousarray(src_valid_idx[ci], dtype=ci.dtype)
            sh = (sh[0], src_n)
        return _mask_csr_offdisk_rows(rp, ci, ws, sh, tgt_disk_mask)

    if eff_method == "restructure":
        eff_planet_radius = resolve_grid_radius(
            src, radius=kw.get("radius"), fallback_grid=tgt
        )
        eff_s_lats = s_lats_rad if src_valid_idx is None else s_lats_rad[src_valid_idx]
        eff_s_lons = s_lons_rad if src_valid_idx is None else s_lons_rad[src_valid_idx]
        rp, ci, ws, sh = _load_rs_fn("csr_extract_restructure")(
            eff_s_lats,
            eff_s_lons,
            t_lats_rad,
            t_lons_rad,
            max_distance_m=kw.get("max_distance_m"),
            planet_radius_m=eff_planet_radius,
        )
        if src_valid_idx is not None:
            ci = np.ascontiguousarray(src_valid_idx[ci], dtype=ci.dtype)
            sh = (sh[0], src_n)
        return _mask_csr_offdisk_rows(rp, ci, ws, sh, tgt_disk_mask)

    if eff_method == "voronoi":
        eff_planet_radius = resolve_grid_radius(
            src, radius=kw.get("radius"), fallback_grid=tgt
        )
        stat = kw.get("stat")
        norm_stat = (
            None if stat is None else str(stat).strip().lower().replace("-", "_")
        )
        if norm_stat not in _LINEAR_VORONOI_STATS:
            raise ValueError(
                f"voronoi stat={stat!r} is a non-linear reduction and has no static CSR weight matrix; "
                "use stat=None, 'mean', or 'weighted_mean'"
            )
        s_lsm = _prepare_bool_1d_lsm(
            kw.get("src_lsm"),
            expected_shape=src_shape,
            npoints=src_n,
            name="src_lsm",
            grid=src,
        )
        t_lsm = _prepare_bool_1d_lsm(
            kw.get("tgt_lsm"),
            expected_shape=tgt_shape,
            npoints=tgt_n,
            name="tgt_lsm",
            grid=tgt,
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
            src_areas,
            expected_shape=src_shape,
            npoints=src_n,
            name="src_areas",
            grid=src,
        )
        s_weights = _prepare_1d_f64_weights(
            src_weights,
            expected_shape=src_shape,
            npoints=src_n,
            name="src_weights",
            grid=src,
        )
        eff_s_lats = s_lats_rad if src_valid_idx is None else s_lats_rad[src_valid_idx]
        eff_s_lons = s_lons_rad if src_valid_idx is None else s_lons_rad[src_valid_idx]
        eff_s_areas = (
            s_areas
            if (s_areas is None or src_valid_idx is None)
            else s_areas[src_valid_idx]
        )
        eff_s_weights = (
            s_weights
            if (s_weights is None or src_valid_idx is None)
            else s_weights[src_valid_idx]
        )
        eff_s_lsm = (
            s_lsm if (s_lsm is None or src_valid_idx is None) else s_lsm[src_valid_idx]
        )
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
            planet_radius_m=eff_planet_radius,
        )
        if src_valid_idx is not None:
            ci = np.ascontiguousarray(src_valid_idx[ci], dtype=ci.dtype)
            sh = (sh[0], src_n)
        return _mask_csr_offdisk_rows(rp, ci, ws, sh, tgt_disk_mask)

    if eff_method == "fe":
        # FiniteElement ("fe" / "finite_element" / "finite_elements")
        from .unstructured import (
            _resolve_fe_connectivity_kwargs,
            _resolve_fe_figure_axes,
        )

        conn = _resolve_fe_connectivity_kwargs(
            {
                "grid": src,
                "shape": src_shape,
                "npoints": src_n,
                "valid_idx": src_valid_idx,
            },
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
            kw.get("src_lsm"),
            expected_shape=src_shape,
            npoints=src_n,
            name="src_lsm",
            grid=src,
        )
        t_lsm = _prepare_bool_1d_lsm(
            kw.get("tgt_lsm"),
            expected_shape=tgt_shape,
            npoints=tgt_n,
            name="tgt_lsm",
            grid=tgt,
        )
        eff_s_lats = s_lats_rad if src_valid_idx is None else s_lats_rad[src_valid_idx]
        eff_s_lons = s_lons_rad if src_valid_idx is None else s_lons_rad[src_valid_idx]
        eff_s_lsm = (
            s_lsm if (s_lsm is None or src_valid_idx is None) else s_lsm[src_valid_idx]
        )
        eff_a, eff_b = _resolve_fe_figure_axes(
            src, kw.get("semi_major_axis"), kw.get("semi_minor_axis")
        )
        rp, ci, ws, sh = _load_rs_fn("csr_extract_fe")(
            eff_s_lats,
            eff_s_lons,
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
            src_lsm=eff_s_lsm,
            tgt_lsm=t_lsm,
            quad_mode=get_opt_str(kw, "quad_mode", "isoparametric"),
            projection_fail=get_opt_str(kw, "projection_fail", "missing_value"),
            missing_mode=get_opt_str(kw, "missing_mode", "missing_if_heaviest"),
            lsm_weight_adjustment=get_opt_float(
                kw, "lsm_weight_adjustment", 0.0, reject_bool=True
            ),
            validate_mesh=get_opt_bool(kw, "validate_mesh", False),
            epsilon=kw.get("epsilon"),
            max_epsilon_attempts=kw.get("max_epsilon_attempts"),
            quad_newton_max_iters=kw.get("quad_newton_max_iters"),
            semi_major_axis=eff_a,
            semi_minor_axis=eff_b,
            weight_prune_epsilon=kw.get("weight_prune_epsilon"),
        )
        if src_valid_idx is not None:
            ci = np.ascontiguousarray(src_valid_idx[ci], dtype=ci.dtype)
            sh = (sh[0], src_n)
        return _mask_csr_offdisk_rows(rp, ci, ws, sh, tgt_disk_mask)

    raise ValueError(
        f"unsupported unstructured method {method!r} (canonical {eff_method!r}) for CSR extraction"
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
        raise FullposArgumentError(
            f"method={method!r} does not have a static CSR matrix representation",
            hint="Use 'bilinear', 'quadratic12', 'nearest', 'average', or 'conservative' for weight extraction.",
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
        from .kernels import _normalize_regular_axes_meta

        lats_deg, lons_deg = _regular_latlon_axes_ro(src)
        orig_nlat = int(lats_deg.size)
        orig_nlon = int(lons_deg.size)
        flip_lat, flip_lon, _, norm_lats_deg, lon0, eff_nlon = (
            _normalize_regular_axes_meta(lats_deg, lons_deg)
        )
        s_lats_rad = np.deg2rad(norm_lats_deg)
        nloen = np.full(orig_nlat, eff_nlon, dtype=np.int32)
    else:  # pragma: no cover - defensive
        raise FullposTypeError(f"unsupported source grid type {type(src).__name__}")

    t_lats_rad, t_lons_rad, tgt_disk_mask = _safe_latlon_rad_with_disk_mask(
        tgt,
        lon0=lon0,
        nextafter_lon=eff_method in {"nearest", "average"},
    )

    if extract_stencil and eff_method == "quadratic12":
        # RegularLatLon sources always execute on MaskedHorizontalPlan (slextpol polar rows).
        eff_polar = "slextpol" if isinstance(src, RegularLatLonGrid) else polar_mode
        row_ptr, col_idx, weights, shape = _load_rs_fn(
            "stencil_extract_quadratic12_monotonic"
        )(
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
        kslwide = get_opt_int(kw, "average_radius", 1) if eff_method == "average" else 1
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
            weights_2d = np.array(weights, dtype=np.float64, copy=True).reshape(
                (-1, 12)
            )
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
