"""Stateful cross-chunk vertical streaming accumulators
and memory-budget co-sizing helpers.

Design invariants
-----------------
* **Zero upfront upcasting**: wrappers accept native ``float32`` / ``float64`` NumPy
  arrays (and optional ``xarray.DataArray`` inputs) without promoting ``float32``
  slabs to ``float64`` in Python; scalars are promoted in-register inside
  cache-resident Rust tiles (``<= 4096`` columns).
* **Bounded-memory chunk lifecycle**: every accumulator exposes
  ``estimate_memory_bytes(chunk_levels)``, ``update*(k_start, k_stop, ...)``,
  ``finalize(consume=False)``, and ``reset()``. Passing ``consume=True`` moves
  internal Rust buffers directly into the output without cloning (preventing
  further updates until ``reset()``).
* **Early-exit weather accumulators**: bottom-up severe-weather accumulators
  return ``bool`` from ``update()``; ``True`` signals all columns have converged
  so callers can ``break`` before reading upper-level slabs.
"""

from __future__ import annotations

import numbers
from collections.abc import Callable, Iterator, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field, replace as dc_replace
from typing import Any, Generic, Literal, TypeVar

import numpy as np

from .._resource_budget import (
    _parse_positive_int,
    _validate_non_negative_int,
    active_num_threads,
    coerce_planner_policy,
    get_active_resource_budget,
    resolve_budget_value,
    resolve_planner_policy_dict,
    resource_budget,
    scoped_threads,
    unwrap_memory_estimate,
)
from .._xarray_compat import is_dataarray, is_dataset
from ..errors import FullposDimensionError
from ..metadata import (
    _DERIVED_VAR_ATTRS,
    wrap_xarray_dataarray,
    wrap_xarray_dataset,
)
from ..native import add_native_runtime_dir
from ._common import (
    normalize_pressure_input,
    normalize_surface_pressure_to_pa,
    pressure_array_in_pa,
    pressure_coord_in_pa,
    pressure_to_pa_obj,
)
from .config import (
    PpExtrapConfigLike,
    WindGustConfigLike,
    coerce_pp_extrap_config,
    coerce_wind_gust_config,
    resolve_config_fields,
)
from .constants import ThermodynamicConstantsLike, coerce_constants

_NATIVE_CACHE: dict[str, Any] = {}


def _native_sym(name: str) -> Any:
    cached = _NATIVE_CACHE.get(name)
    if cached is not None:
        return cached
    add_native_runtime_dir()
    from .. import _fullpos_rs

    sym = getattr(_fullpos_rs, name)
    _NATIVE_CACHE[name] = sym
    return sym


def _as_array(arr: Any) -> np.ndarray:
    """Borrow an underlying NumPy view when given a DataArray without casting dtype."""
    if is_dataarray(arr):
        return np.asarray(arr.data)
    return np.asarray(arr)


_KNOWN_VERTICAL_DIM_NAMES = frozenset(
    {
        "hybrid",
        "level",
        "lev",
        "model_level",
        "full_level",
        "half_level",
        "isobaricinhpa",
        "isobaricinpa",
        "plev",
        "pressure",
        "depth",
        "sigma",
        "z",
        "k",
        "nlev",
        "nz",
    }
)


def _extract_surface_dims_shape(
    arr: Any,
) -> tuple[tuple[str, ...] | None, tuple[int, ...] | None]:
    """Return DataArray ``(dims, shape)`` for a surface field, or ``(None, None)`` for raw arrays."""
    if is_dataarray(arr):
        return tuple(str(d) for d in arr.dims), tuple(int(s) for s in arr.shape)
    return None, None


def _flatten_surface(
    arr: Any,
    *,
    expected_dims: tuple[str, ...] | None = None,
    expected_shape: tuple[int, ...] | None = None,
) -> tuple[
    np.ndarray,
    tuple[str, ...] | None,
    dict[str, Any] | None,
    tuple[int, ...] | None,
    dict[str, Any] | None,
]:
    """Flatten a 1D/2D surface field cleanly while remembering spatial shape/coords/attrs."""
    if arr is None:
        return np.empty(0, dtype=np.float64), None, None, None, None
    dims: tuple[str, ...] | None = None
    coords: dict[str, Any] | None = None
    attrs: dict[str, Any] | None = None
    if is_dataarray(arr):
        dims = tuple(str(d) for d in arr.dims)
        if expected_dims is not None:
            if len(dims) != len(expected_dims) or set(dims) != set(expected_dims):
                raise FullposDimensionError(
                    f"surface DataArray dims {dims} do not match expected spatial dims {expected_dims}"
                )
            if dims != expected_dims:
                arr = arr.transpose(*expected_dims)
                dims = expected_dims
            if expected_shape is not None and len(expected_shape) == len(expected_dims):
                actual_shape = tuple(int(s) for s in arr.shape)
                if actual_shape != expected_shape:
                    raise FullposDimensionError(
                        f"surface DataArray shape {actual_shape} for spatial dims {dims} "
                        f"does not match expected spatial shape {expected_shape}"
                    )
        coords = {
            str(k): v for k, v in arr.coords.items() if set(v.dims).issubset(dims)
        }
        attrs = dict(arr.attrs)
    raw = _as_array(arr)
    shape = raw.shape
    flat = np.ascontiguousarray(raw, dtype=np.float64).ravel()
    return flat, dims, coords, shape, attrs


def _flatten_opt_pressure_bound(
    val: Any,
    *,
    expected_dims: tuple[str, ...] | None = None,
    expected_shape: tuple[int, ...] | None = None,
) -> Any:
    if val is None:
        return None
    norm = normalize_surface_pressure_to_pa(val, allow_lnsp=False, update_attrs=True)
    if np.ndim(norm) == 0:
        return float(norm.values if is_dataarray(norm) else norm)
    return _flatten_surface(
        norm, expected_dims=expected_dims, expected_shape=expected_shape
    )[0]


def _chunk_vertical_axis(
    chunk: Any,
    explicit_axis: int | None,
    resolved_axis: int,
    spatial_dims: tuple[str, ...] | None,
) -> int | None:
    """Resolve per-chunk vertical_axis, letting labeled DataArrays resolve by dim name when implicit."""
    if explicit_axis is None and spatial_dims is not None and is_dataarray(chunk):
        return None
    return resolved_axis


def _resolve_vertical_axis(
    chunk: Any,
    ncol: int,
    expected_levels: int,
    vertical_axis: int | None = None,
    *,
    secondary: Any = None,
    secondary_levels: int | None = None,
    spatial_dims: tuple[str, ...] | None = None,
    spatial_shape: tuple[int, ...] | None = None,
) -> int:
    """Resolve the vertical axis index for a chunk, disambiguating square shapes via dims or paired coord arrays."""
    is_da = is_dataarray(chunk)
    da_dims = tuple(str(d) for d in chunk.dims) if is_da else None
    raw = _as_array(chunk)

    if vertical_axis is not None:
        norm_ax = vertical_axis + raw.ndim if vertical_axis < 0 else vertical_axis
        if (
            raw.ndim < 2
            or norm_ax < 0
            or norm_ax >= raw.ndim
            or raw.shape[norm_ax] != expected_levels
        ):
            raise ValueError(
                f"chunk shape {raw.shape} at axis {norm_ax} does not match expected levels {expected_levels}"
            )
        if da_dims is not None and spatial_dims is not None:
            rem_dims = da_dims[:norm_ax] + da_dims[norm_ax + 1 :]
            if len(rem_dims) != len(spatial_dims) or set(rem_dims) != set(spatial_dims):
                raise FullposDimensionError(
                    f"chunk dims {da_dims} with vertical_axis={norm_ax} have spatial dims {rem_dims} "
                    f"incompatible with expected spatial dims {spatial_dims}"
                )
            if spatial_shape is not None and len(spatial_shape) == len(spatial_dims):
                dim_sizes = {
                    d: int(raw.shape[ax])
                    for ax, d in enumerate(da_dims)
                    if ax != norm_ax
                }
                actual_sp_shape = tuple(dim_sizes[d] for d in spatial_dims)
                if actual_sp_shape != spatial_shape:
                    raise FullposDimensionError(
                        f"chunk dims {da_dims} with vertical_axis={norm_ax} have spatial shape "
                        f"{actual_sp_shape} for spatial dims {spatial_dims}, expected {spatial_shape}"
                    )
        return norm_ax

    if da_dims is not None and spatial_dims is not None:
        spatial_set = set(spatial_dims)
        spatial_in_chunk = [d for d in da_dims if d in spatial_set]
        non_spatial = [ax for ax, d in enumerate(da_dims) if d not in spatial_set]
        if len(spatial_in_chunk) != len(spatial_dims) or len(non_spatial) != 1:
            raise FullposDimensionError(
                f"chunk dims {da_dims} cannot be aligned to spatial dims {spatial_dims} "
                f"with expected levels {expected_levels}"
            )
        v_ax = non_spatial[0]
        if raw.shape[v_ax] != expected_levels:
            raise FullposDimensionError(
                f"chunk dim {da_dims[v_ax]!r} (axis {v_ax}) has length {raw.shape[v_ax]}, "
                f"expected levels {expected_levels}"
            )
        if spatial_shape is not None and len(spatial_shape) == len(spatial_dims):
            dim_sizes = {
                d: int(raw.shape[ax]) for ax, d in enumerate(da_dims) if ax != v_ax
            }
            actual_sp_shape = tuple(dim_sizes[d] for d in spatial_dims)
            if actual_sp_shape != spatial_shape:
                raise FullposDimensionError(
                    f"chunk dims {da_dims} have spatial shape {actual_sp_shape} "
                    f"for spatial dims {spatial_dims}, expected {spatial_shape}"
                )
        return v_ax

    if (
        secondary is not None
        and secondary_levels is not None
        and secondary_levels != expected_levels
    ):
        sec = _as_array(secondary)
        if sec.ndim == raw.ndim and raw.ndim >= 2:
            sec_matches = [
                ax
                for ax, sz in enumerate(sec.shape)
                if sz == secondary_levels and raw.shape[ax] == expected_levels
            ]
            if len(sec_matches) == 1:
                return sec_matches[0]

    if da_dims is not None and raw.ndim >= 2:
        known_matches = []
        for ax, d in enumerate(da_dims):
            if (
                d.lower() in _KNOWN_VERTICAL_DIM_NAMES
                and raw.shape[ax] == expected_levels
            ):
                other_prod = 1
                for oax, sz in enumerate(raw.shape):
                    if oax != ax:
                        other_prod *= int(sz)
                if other_prod == ncol:
                    known_matches.append(ax)
        if len(known_matches) == 1:
            return known_matches[0]

    if raw.ndim == 2 and raw.shape == (ncol, expected_levels):
        return 1
    if (
        raw.ndim == 3
        and raw.shape[1] == expected_levels
        and (raw.shape[0] * raw.shape[2]) == ncol
    ):
        return 1
    if raw.ndim == 2 and raw.shape == (expected_levels, ncol):
        return 0

    matches = [ax for ax, sz in enumerate(raw.shape) if sz == expected_levels]
    if len(matches) == 1:
        return matches[0]
    if raw.ndim >= 2:
        return 0 if raw.shape[0] == expected_levels else 1
    raise ValueError(
        f"chunk shape {raw.shape} cannot be aligned to ncol={ncol}, levels={expected_levels}"
    )


def _reshape_chunk_Preserve_dtype(
    chunk: Any,
    ncol: int,
    expected_levels: int,
    *,
    vertical_axis: int | None = None,
    spatial_dims: tuple[str, ...] | None = None,
    spatial_shape: tuple[int, ...] | None = None,
) -> np.ndarray:
    """Normalize a chunk to 2D ``(ncol, expected_levels)`` or 3D ``(n_outer, expected_levels, n_inner)``
    while strictly preserving ``float32`` / ``float64`` native dtype."""
    norm_ax = _resolve_vertical_axis(
        chunk,
        ncol,
        expected_levels,
        vertical_axis,
        spatial_dims=spatial_dims,
        spatial_shape=spatial_shape,
    )
    if is_dataarray(chunk) and spatial_dims is not None:
        da_dims = tuple(str(d) for d in chunk.dims)
        rem_dims = da_dims[:norm_ax] + da_dims[norm_ax + 1 :]
        if rem_dims != spatial_dims:
            vdim = da_dims[norm_ax]
            chunk = chunk.transpose(*spatial_dims, vdim)
            norm_ax = len(spatial_dims)
    raw = _as_array(chunk)
    work_dtype = (
        np.dtype(np.float32) if raw.dtype == np.float32 else np.dtype(np.float64)
    )
    if norm_ax == 1:
        if raw.ndim == 2 and raw.shape == (ncol, expected_levels):
            return (
                raw
                if (raw.dtype == work_dtype and raw.flags.c_contiguous)
                else np.ascontiguousarray(raw, dtype=work_dtype)
            )
        if (
            raw.ndim == 3
            and raw.shape[1] == expected_levels
            and (raw.shape[0] * raw.shape[2]) == ncol
        ):
            return (
                raw
                if (raw.dtype == work_dtype and raw.flags.c_contiguous)
                else np.ascontiguousarray(raw, dtype=work_dtype)
            )

    if raw.ndim < 2 or raw.shape[norm_ax] != expected_levels:
        raise ValueError(
            f"chunk shape {raw.shape} at axis {norm_ax} does not match expected levels {expected_levels}"
        )
    outer = 1
    for sz in raw.shape[:norm_ax]:
        outer *= int(sz)
    inner = 1
    for sz in raw.shape[norm_ax + 1 :]:
        inner *= int(sz)
    if outer * inner != ncol:
        raise ValueError(f"chunk spatial product {outer * inner} != ncol={ncol}")
    contig = (
        raw
        if (raw.dtype == work_dtype and raw.flags.c_contiguous)
        else np.ascontiguousarray(raw, dtype=work_dtype)
    )
    if inner == 1:
        return contig.reshape((outer, expected_levels))
    return contig.reshape((outer, expected_levels, inner))


def _coerce_const_dict(
    constants: ThermodynamicConstantsLike | None,
) -> dict[str, float] | None:
    if constants is None:
        return None
    coerced = coerce_constants(constants)
    return None if coerced is None else coerced.to_dict()


def _wrap_output(
    values: np.ndarray,
    spatial_shape: tuple[int, ...] | None,
    spatial_dims: tuple[str, ...] | None,
    spatial_coords: Mapping[str, Any] | None,
    *,
    spatial_attrs: Mapping[str, Any] | None = None,
    name: str | None = None,
    extra_dim: tuple[str, int] | None = None,
    as_xarray: bool = False,
    keep_attrs: bool = True,
    history_entry: str | None = None,
) -> Any:
    arr = np.asarray(values)
    if extra_dim is not None and spatial_shape is not None and len(spatial_shape) > 0:
        arr = arr.reshape((*spatial_shape, extra_dim[1]))
    elif extra_dim is None and spatial_shape is not None and len(spatial_shape) > 0:
        arr = arr.reshape(spatial_shape)

    if as_xarray and spatial_dims is not None:
        dims = (*spatial_dims, extra_dim[0]) if extra_dim is not None else spatial_dims
        coords = dict(spatial_coords or {})
        return wrap_xarray_dataarray(
            arr,
            dims=dims,
            coords=coords,
            base_attrs=spatial_attrs,
            keep_attrs=keep_attrs,
            name=name,
            history_entry=history_entry,
            drop_attrs=_DERIVED_VAR_ATTRS,
        )
    return arr


def _native_cls_proxy(cls_name: str):
    class _LazyNativeType:
        def __getattr__(self, item: str) -> Any:
            return getattr(_native_sym(cls_name), item)

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return _native_sym(cls_name)(*args, **kwargs)

    return _native_sym(cls_name)


class _AccumulatorMixin:
    _rs: Any
    _spatial_shape: tuple[int, ...] | None
    _spatial_dims: tuple[str, ...] | None
    _spatial_coords: dict[str, Any] | None
    _spatial_attrs: dict[str, Any] | None = None
    _vertical_axis: int | None = None

    @property
    def ncol(self) -> int:
        return int(self._rs.ncol)

    @property
    def nlev(self) -> int:
        return int(self._rs.nlev)

    def _reshape_chunk_group(
        self,
        cl: int,
        primary: Any,
        *aux: Any,
        secondary: Any = None,
        secondary_levels: int | None = None,
    ) -> tuple[int, np.ndarray, list[np.ndarray | None]]:
        eff_ax = _resolve_vertical_axis(
            primary,
            self.ncol,
            cl,
            self._vertical_axis,
            secondary=secondary,
            secondary_levels=secondary_levels,
            spatial_dims=self._spatial_dims,
            spatial_shape=self._spatial_shape,
        )
        p_norm = _reshape_chunk_Preserve_dtype(
            primary,
            self.ncol,
            cl,
            vertical_axis=eff_ax,
            spatial_dims=self._spatial_dims,
            spatial_shape=self._spatial_shape,
        )
        aux_norms: list[np.ndarray | None] = [
            (
                _reshape_chunk_Preserve_dtype(
                    item,
                    self.ncol,
                    cl,
                    vertical_axis=_chunk_vertical_axis(
                        item, self._vertical_axis, eff_ax, self._spatial_dims
                    ),
                    spatial_dims=self._spatial_dims,
                    spatial_shape=self._spatial_shape,
                )
                if item is not None
                else None
            )
            for item in aux
        ]
        return eff_ax, p_norm, aux_norms

    def estimate_memory_bytes(self, chunk_levels: int) -> Any:
        """Return :class:`StreamingMemoryEstimate` for ``chunk_levels``-thick chunks.

        Rationale: lets :func:`plan_vertical_chunk_levels` and
        :class:`AdaptiveVerticalChunker` size worker pools from resident
        accumulator state, per-level input footprint, and tile scratch.
        """
        return self._rs.estimate_memory_bytes(int(chunk_levels))

    def reset(self) -> None:
        """Clear accumulated chunk state and release consumed flags for reuse."""
        self._rs.reset()


class StreamingMemoryEstimate:
    """Pre-flight byte footprint breakdown returned by ``estimate_memory_bytes(chunk_levels)``.

    Exposes ``state_bytes`` (resident seams/outputs), ``per_level_input_bytes``
    (driven by ``input_itemsize``), ``per_chunk_input_bytes``, ``tile_scratch_bytes``,
    and ``peak_bytes`` so :func:`plan_vertical_chunk_levels` and
    :class:`AdaptiveVerticalChunker` can co-size workers without OOM or OS swap.
    """

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        return _native_sym("StreamingMemoryEstimate")(*args, **kwargs)


class HydrostaticStreamState:
    """Bottom-up cross-chunk OpenIFS ``GPHPRE``/``GPGEO`` hydrostatic state.

    Integrates half-level geopotential ``phi_half`` upward from ``phis`` across
    chunk seams without materializing 3D pressure or geopotential arrays.
    """

    @classmethod
    def new_hybrid(
        cls,
        ak: Any,
        bk: Any,
        ps: Any,
        phis: Any = None,
        *,
        constants: ThermodynamicConstantsLike | None = None,
    ) -> Any:
        """Initialize bottom-up hybrid hydrostatic state from ``p_half = ak + bk * ps``.

        Parameters
        ----------
        ak, bk : array-like
            1D hybrid half-level coefficients of length ``nlev + 1``.
        ps : array-like
            Surface pressure [Pa] of arbitrary spatial shape (flattened to ``ncol``).
        phis : array-like, optional
            Surface geopotential [m^2 s^-2]; defaults to ``0.0`` when omitted.
        constants : ThermodynamicConstantsLike, optional
            Custom thermodynamic constants; defaults to OpenIFS CY49R1 values.
        """
        ps_norm = normalize_surface_pressure_to_pa(
            ps, allow_lnsp=True, update_attrs=True
        )
        ps_flat, dims, _, shape, _ = _flatten_surface(ps_norm)
        phis_flat, _, _, _, _ = _flatten_surface(
            phis, expected_dims=dims, expected_shape=shape if dims is not None else None
        )
        return _native_sym("HydrostaticStreamState").new_hybrid(
            np.ascontiguousarray(_as_array(ak), dtype=np.float64),
            np.ascontiguousarray(_as_array(bk), dtype=np.float64),
            ps_flat,
            phis_flat if phis is not None else None,
            _coerce_const_dict(constants),
        )

    @classmethod
    def new_pressure(
        cls,
        ncol: int,
        nlev: int,
        *,
        reversed: bool = False,
        phis: Any = None,
        constants: ThermodynamicConstantsLike | None = None,
    ) -> Any:
        """Initialize cross-chunk hydrostatic state for explicit pressure-level chunks.

        Set ``reversed=True`` when level index ``0`` is surface/bottom rather than TOA.
        """
        phis_flat, _, _, _, _ = _flatten_surface(phis)
        return _native_sym("HydrostaticStreamState").new_pressure(
            int(ncol),
            int(nlev),
            bool(reversed),
            phis_flat if phis is not None else None,
            _coerce_const_dict(constants),
        )


class ChunkSeamState:
    """Boundary-overlap and completion-mask tracker across contiguous ``[k_start, k_stop)`` slabs.

    Enforces strictly contiguous top-down or bottom-up chunk progression, retains
    1-level interface values across seams, and tracks per-column ``done`` flags for
    early-exit accumulators.
    """

    def __new__(
        cls,
        ncol: int,
        nlev: int,
        *,
        overlap_levels: int = 1,
        n_fields: int = 1,
        direction: str = "bottom_up",
        track_done: bool = False,
        half_seam: bool = False,
    ) -> Any:
        return _native_sym("ChunkSeamState")(
            int(ncol),
            int(nlev),
            int(overlap_levels),
            int(n_fields),
            str(direction),
            bool(track_done),
            bool(half_seam),
        )


class StreamingColumnIntegralAccumulator(_AccumulatorMixin):
    """Cross-chunk streaming accumulator for ``column_integral``, ``diagnose_tcwv``,
    ``diagnose_ivt``, and ``diagnose_column_energy``.

    Unlike directional accumulators, chunks may arrive in arbitrary contiguous
    ``[k_start, k_stop)`` order (except bottom-up ``column_energy`` when geopotential
    ``phi`` is reconstructed hydrostatically on the fly from ``phis``). Supports
    ``merge(other)`` across disjoint level or column partitions.
    """

    def __init__(
        self,
        rs_obj: Any,
        *,
        spatial_shape: tuple[int, ...] | None = None,
        spatial_dims: tuple[str, ...] | None = None,
        spatial_coords: dict[str, Any] | None = None,
        spatial_attrs: Mapping[str, Any] | None = None,
        mode: str = "generic",
        vertical_axis: int | None = None,
        p_level_offset: int = 0,
    ) -> None:
        self._rs = rs_obj
        self._spatial_shape = spatial_shape
        self._spatial_dims = spatial_dims
        self._spatial_coords = spatial_coords
        self._spatial_attrs = dict(spatial_attrs) if spatial_attrs is not None else None
        self._mode = mode
        self._vertical_axis = vertical_axis
        self._p_level_offset = p_level_offset

    @classmethod
    def hybrid(
        cls,
        mode: str,
        ak: Any,
        bk: Any,
        ps: Any,
        phis: Any = None,
        *,
        p_top: Any = None,
        p_bottom: Any = None,
        constants: ThermodynamicConstantsLike | None = None,
        input_itemsize: int = 8,
        divide_by_g: bool = True,
        skipna: bool = False,
        has_q: bool = True,
        has_ke: bool = False,
        vertical_axis: int | None = None,
    ) -> StreamingColumnIntegralAccumulator:
        """Build a hybrid-level column-integral accumulator (``p_half = ak + bk * ps``).

        Parameters
        ----------
        mode : {"generic", "tcwv", "ivt", "column_energy", "energy"}
            Diagnostic kernel: scalar integral, water vapor, vapor transport, or
            total column static/kinetic energy.
        ak, bk : array-like
            1D half-level hybrid coefficients of length ``nlev + 1``.
        ps : array-like
            Surface pressure [Pa]; spatial shape/coords are retained for ``finalize``.
        phis : array-like, optional
            Surface geopotential [m^2 s^-2] used when integrating bottom-up energy.
        p_top, p_bottom : float or array-like, optional
            Scalar or per-column pressure bounds [Pa] clamping ``dp`` overlaps.
        constants : ThermodynamicConstantsLike, optional
            Custom thermodynamic constants (defaults to OpenIFS CY49R1).
        input_itemsize : int, default 8
            Expected input scalar width in bytes (``4`` for ``float32``, ``8`` for ``float64``)
            used by ``estimate_memory_bytes`` without upcasting chunks upfront.
        divide_by_g : bool, default True
            Scale ``integral dp`` by ``1 / g`` for mass-weighted integrals in ``generic`` mode.
        skipna : bool, default False
            Skip non-finite layer values instead of propagating ``NaN`` across the column.
        has_q, has_ke : bool
            In ``column_energy`` mode, toggle moist enthalpy and kinetic energy terms.
        vertical_axis : int, optional
            Explicit vertical axis index when chunk arrays are not ``(ncol, k)`` or ``(o, k, i)``.
        """
        ps_norm = normalize_surface_pressure_to_pa(
            ps, allow_lnsp=True, update_attrs=True
        )
        ps_flat, dims, coords, shape, attrs = _flatten_surface(ps_norm)
        exp_shape = shape if dims is not None else None
        phis_flat, _, _, _, phis_attrs = _flatten_surface(
            phis, expected_dims=dims, expected_shape=exp_shape
        )
        pt_arg = _flatten_opt_pressure_bound(
            p_top, expected_dims=dims, expected_shape=exp_shape
        )
        pb_arg = _flatten_opt_pressure_bound(
            p_bottom, expected_dims=dims, expected_shape=exp_shape
        )
        rs_obj = _native_sym("StreamingColumnIntegralAccumulator").hybrid(
            mode,
            np.ascontiguousarray(_as_array(ak), dtype=np.float64),
            np.ascontiguousarray(_as_array(bk), dtype=np.float64),
            ps_flat,
            phis_flat if phis is not None else None,
            pt_arg,
            pb_arg,
            _coerce_const_dict(constants),
            int(input_itemsize),
            bool(divide_by_g),
            bool(skipna),
            bool(has_q),
            bool(has_ke),
        )
        return cls(
            rs_obj,
            spatial_shape=shape,
            spatial_dims=dims,
            spatial_coords=coords,
            spatial_attrs=attrs if attrs is not None else phis_attrs,
            mode=mode,
            vertical_axis=vertical_axis,
        )

    @classmethod
    def _create_pressure(
        cls,
        rs_method: str,
        mode: str,
        ncol: int,
        coord_arg: Any,
        *,
        ps: Any = None,
        phis: Any = None,
        p_top: Any = None,
        p_bottom: Any = None,
        constants: ThermodynamicConstantsLike | None = None,
        input_itemsize: int = 8,
        divide_by_g: bool = True,
        skipna: bool = False,
        has_q: bool = True,
        has_ke: bool = False,
        vertical_axis: int | None = None,
        p_level_offset: int = 0,
        **extra_rs_kw: Any,
    ) -> StreamingColumnIntegralAccumulator:
        ps_norm = normalize_surface_pressure_to_pa(
            ps, allow_lnsp=True, update_attrs=True
        )
        ps_flat, dims, coords, shape, attrs = _flatten_surface(ps_norm)
        phis_flat, phis_dims, phis_coords, phis_shape, phis_attrs = _flatten_surface(
            phis, expected_dims=dims, expected_shape=shape if dims is not None else None
        )
        eff_dims = dims if dims is not None else phis_dims
        eff_shape = shape if dims is not None else phis_shape
        pt_arg = _flatten_opt_pressure_bound(
            p_top, expected_dims=eff_dims, expected_shape=eff_shape
        )
        pb_arg = _flatten_opt_pressure_bound(
            p_bottom, expected_dims=eff_dims, expected_shape=eff_shape
        )
        rs_fn = getattr(_native_sym("StreamingColumnIntegralAccumulator"), rs_method)
        rs_obj = rs_fn(
            mode,
            int(ncol),
            coord_arg,
            ps=ps_flat if ps is not None else None,
            phis=phis_flat if phis is not None else None,
            p_top=pt_arg,
            p_bottom=pb_arg,
            constants=_coerce_const_dict(constants),
            input_itemsize=int(input_itemsize),
            divide_by_g=bool(divide_by_g),
            skipna=bool(skipna),
            has_q=bool(has_q),
            has_ke=bool(has_ke),
            **extra_rs_kw,
        )
        return cls(
            rs_obj,
            spatial_shape=shape if shape is not None else phis_shape,
            spatial_dims=dims if dims is not None else phis_dims,
            spatial_coords=coords if coords is not None else phis_coords,
            spatial_attrs=attrs if attrs is not None else phis_attrs,
            mode=mode,
            vertical_axis=vertical_axis,
            p_level_offset=p_level_offset,
        )

    @classmethod
    def half_pressure_1d(
        cls,
        mode: str,
        ncol: int,
        p_half_1d: Any,
        *,
        ps: Any = None,
        phis: Any = None,
        p_top: Any = None,
        p_bottom: Any = None,
        constants: ThermodynamicConstantsLike | None = None,
        input_itemsize: int = 8,
        divide_by_g: bool = True,
        skipna: bool = False,
        has_q: bool = True,
        has_ke: bool = False,
        vertical_axis: int | None = None,
    ) -> StreamingColumnIntegralAccumulator:
        """Build a column-integral accumulator from time-invariant 1D half-level pressures ``p_half_1d`` (length ``nlev + 1``)."""
        p_arg = (
            pressure_coord_in_pa(
                p_half_1d, str(p_half_1d.dims[0]) if p_half_1d.ndim == 1 else None
            )
            if is_dataarray(p_half_1d)
            else np.ascontiguousarray(_as_array(p_half_1d), dtype=np.float64)
        )
        return cls._create_pressure(
            "half_pressure_1d",
            mode,
            ncol,
            p_arg,
            ps=ps,
            phis=phis,
            p_top=p_top,
            p_bottom=p_bottom,
            constants=constants,
            input_itemsize=input_itemsize,
            divide_by_g=divide_by_g,
            skipna=skipna,
            has_q=has_q,
            has_ke=has_ke,
            vertical_axis=vertical_axis,
        )

    @classmethod
    def half_pressure_chunked(
        cls,
        mode: str,
        ncol: int,
        nlev: int,
        *,
        reversed: bool = False,
        ps: Any = None,
        phis: Any = None,
        p_top: Any = None,
        p_bottom: Any = None,
        constants: ThermodynamicConstantsLike | None = None,
        input_itemsize: int = 8,
        divide_by_g: bool = True,
        skipna: bool = False,
        has_q: bool = True,
        has_ke: bool = False,
        vertical_axis: int | None = None,
    ) -> StreamingColumnIntegralAccumulator:
        """Build an accumulator expecting ``(cl + 1)`` half-level pressure chunks via ``p_chunk`` in ``update*``."""
        return cls._create_pressure(
            "half_pressure_chunked",
            mode,
            ncol,
            int(nlev),
            reversed=bool(reversed),
            ps=ps,
            phis=phis,
            p_top=p_top,
            p_bottom=p_bottom,
            constants=constants,
            input_itemsize=input_itemsize,
            divide_by_g=divide_by_g,
            skipna=skipna,
            has_q=has_q,
            has_ke=has_ke,
            vertical_axis=vertical_axis,
            p_level_offset=1,
        )

    @classmethod
    def full_pressure_1d(
        cls,
        mode: str,
        ncol: int,
        p_full_1d: Any,
        *,
        ps: Any = None,
        phis: Any = None,
        p_top: Any = None,
        p_bottom: Any = None,
        constants: ThermodynamicConstantsLike | None = None,
        input_itemsize: int = 8,
        divide_by_g: bool = True,
        skipna: bool = False,
        has_q: bool = True,
        has_ke: bool = False,
        vertical_axis: int | None = None,
    ) -> StreamingColumnIntegralAccumulator:
        """Build an accumulator from 1D full-level pressures ``p_full_1d`` (length ``nlev``), inferring half-level interfaces at midpoints."""
        p_arg = (
            pressure_coord_in_pa(
                p_full_1d, str(p_full_1d.dims[0]) if p_full_1d.ndim == 1 else None
            )
            if is_dataarray(p_full_1d)
            else np.ascontiguousarray(_as_array(p_full_1d), dtype=np.float64)
        )
        return cls._create_pressure(
            "full_pressure_1d",
            mode,
            ncol,
            p_arg,
            ps=ps,
            phis=phis,
            p_top=p_top,
            p_bottom=p_bottom,
            constants=constants,
            input_itemsize=input_itemsize,
            divide_by_g=divide_by_g,
            skipna=skipna,
            has_q=has_q,
            has_ke=has_ke,
            vertical_axis=vertical_axis,
        )

    @classmethod
    def full_pressure_chunked(
        cls,
        mode: str,
        ncol: int,
        nlev: int,
        *,
        direction: str = "bottom_up",
        ps: Any = None,
        phis: Any = None,
        p_top: Any = None,
        p_bottom: Any = None,
        constants: ThermodynamicConstantsLike | None = None,
        input_itemsize: int = 8,
        divide_by_g: bool = True,
        skipna: bool = False,
        has_q: bool = True,
        has_ke: bool = False,
        vertical_axis: int | None = None,
    ) -> StreamingColumnIntegralAccumulator:
        """Build an accumulator accepting chunked full-level pressures ``p_chunk`` streamed in ``direction`` (``"bottom_up"`` or ``"top_down"``) across chunk seams."""
        return cls._create_pressure(
            "full_pressure_chunked",
            mode,
            ncol,
            int(nlev),
            direction=direction,
            ps=ps,
            phis=phis,
            p_top=p_top,
            p_bottom=p_bottom,
            constants=constants,
            input_itemsize=input_itemsize,
            divide_by_g=divide_by_g,
            skipna=skipna,
            has_q=has_q,
            has_ke=has_ke,
            vertical_axis=vertical_axis,
            p_level_offset=0,
        )

    @property
    def levels_accumulated(self) -> int:
        return int(self._rs.levels_accumulated)

    @property
    def is_complete(self) -> bool:
        return bool(self._rs.is_complete)

    def _norm_p(
        self,
        p_chunk: Any,
        *,
        expected_levels: int | None = None,
        vertical_axis: int | None = None,
    ) -> Any:
        if p_chunk is None:
            return None
        norm_p = normalize_pressure_input(p_chunk)
        arr = _as_array(norm_p)
        if arr.ndim == 1:
            return arr
        eff_ax = self._vertical_axis if vertical_axis is None else vertical_axis
        if expected_levels is None:
            if (
                is_dataarray(norm_p)
                and self._spatial_dims is not None
                and eff_ax is None
            ):
                p_dims = tuple(str(d) for d in norm_p.dims)
                non_spatial = [
                    ax for ax, d in enumerate(p_dims) if d not in self._spatial_dims
                ]
                if len(non_spatial) == 1:
                    expected_levels = int(arr.shape[non_spatial[0]])
            if expected_levels is None:
                if eff_ax is not None:
                    norm_ax = eff_ax + arr.ndim if eff_ax < 0 else eff_ax
                    expected_levels = arr.shape[norm_ax]
                elif arr.ndim == 2 and arr.shape[1] == self.ncol:
                    expected_levels = arr.shape[0]
                else:
                    expected_levels = arr.shape[1] if arr.ndim >= 2 else arr.shape[0]
        return _reshape_chunk_Preserve_dtype(
            norm_p,
            self.ncol,
            expected_levels,
            vertical_axis=eff_ax,
            spatial_dims=self._spatial_dims,
            spatial_shape=self._spatial_shape,
        )

    def update_scalar(
        self,
        k_start: int,
        k_stop: int,
        values: Any,
        *,
        p_chunk: Any = None,
    ) -> None:
        """Accumulate a scalar chunk ``values`` over ``[k_start, k_stop)`` (``generic``/``tcwv`` modes), preserving native ``float32``/``float64`` dtype."""
        cl = int(k_stop) - int(k_start)
        p_levels = cl + self._p_level_offset
        eff_ax, v_norm, _ = self._reshape_chunk_group(
            cl,
            values,
            secondary=p_chunk if self._p_level_offset > 0 else None,
            secondary_levels=p_levels if self._p_level_offset > 0 else None,
        )
        p_ax = _chunk_vertical_axis(
            p_chunk, self._vertical_axis, eff_ax, self._spatial_dims
        )
        p_norm = self._norm_p(p_chunk, expected_levels=p_levels, vertical_axis=p_ax)
        self._rs.update_scalar(int(k_start), int(k_stop), v_norm, p_norm)

    def update_ivt(
        self,
        k_start: int,
        k_stop: int,
        q: Any,
        u: Any,
        v: Any,
        *,
        p_chunk: Any = None,
    ) -> None:
        """Accumulate specific humidity ``q`` and wind ``(u, v)`` over ``[k_start, k_stop)`` for ``ivt`` mode."""
        cl = int(k_stop) - int(k_start)
        p_levels = cl + self._p_level_offset
        eff_ax, qn, (un, vn) = self._reshape_chunk_group(
            cl,
            q,
            u,
            v,
            secondary=p_chunk if self._p_level_offset > 0 else None,
            secondary_levels=p_levels if self._p_level_offset > 0 else None,
        )
        p_ax = _chunk_vertical_axis(
            p_chunk, self._vertical_axis, eff_ax, self._spatial_dims
        )
        p_norm = self._norm_p(p_chunk, expected_levels=p_levels, vertical_axis=p_ax)
        self._rs.update_ivt(int(k_start), int(k_stop), qn, un, vn, p_norm)

    def update_energy(
        self,
        k_start: int,
        k_stop: int,
        t: Any,
        *,
        q: Any = None,
        phi: Any = None,
        u: Any = None,
        v: Any = None,
        p_chunk: Any = None,
    ) -> None:
        """Accumulate temperature ``t`` and optional ``q``, geopotential ``phi``, and ``(u, v)`` over ``[k_start, k_stop)`` for ``column_energy`` mode."""
        cl = int(k_stop) - int(k_start)
        p_levels = cl + self._p_level_offset
        eff_ax, tn, (qn, pn, un, vn) = self._reshape_chunk_group(
            cl,
            t,
            q,
            phi,
            u,
            v,
            secondary=p_chunk if self._p_level_offset > 0 else None,
            secondary_levels=p_levels if self._p_level_offset > 0 else None,
        )
        p_ax = _chunk_vertical_axis(
            p_chunk, self._vertical_axis, eff_ax, self._spatial_dims
        )
        p_norm = self._norm_p(p_chunk, expected_levels=p_levels, vertical_axis=p_ax)
        self._rs.update_energy(int(k_start), int(k_stop), tn, qn, pn, un, vn, p_norm)

    def update(self, k_start: int, k_stop: int, *args: Any, **kwargs: Any) -> None:
        """Dispatch chunk ingestion over ``[k_start, k_stop)`` to ``update_scalar``, ``update_ivt``, or ``update_energy`` per ``mode``."""
        if self._mode == "ivt":
            self.update_ivt(k_start, k_stop, *args, **kwargs)
        elif self._mode in ("column_energy", "energy"):
            self.update_energy(k_start, k_stop, *args, **kwargs)
        else:
            self.update_scalar(k_start, k_stop, *args, **kwargs)

    def merge(self, other: StreamingColumnIntegralAccumulator) -> None:
        """Combine disjoint horizontal/vertical partial sums from ``other`` into ``self`` (fails if mode or constants differ)."""
        self._rs.merge(other._rs)

    def finalize(
        self,
        consume: bool = False,
        *,
        as_xarray: bool = False,
        keep_attrs: bool = True,
    ) -> Any:
        """Return the finalized integral reshaped to the surface spatial grid.

        Set ``consume=True`` to move Rust buffers without cloning (invalidating
        further updates until ``reset()``), ``as_xarray=True`` to wrap output
        arrays/dicts in lazily imported ``xarray`` objects when spatial dims exist,
        and ``keep_attrs=False`` to omit preserved spatial attributes and history.
        """
        history_entry = (
            f"fullpos StreamingColumnIntegralAccumulator.finalize mode={self._mode}"
        )
        out = self._rs.finalize(consume=bool(consume))
        if isinstance(out, tuple):
            return tuple(
                _wrap_output(
                    a,
                    self._spatial_shape,
                    self._spatial_dims,
                    self._spatial_coords,
                    spatial_attrs=self._spatial_attrs,
                    as_xarray=as_xarray,
                    keep_attrs=keep_attrs,
                    history_entry=history_entry,
                )
                for a in out
            )
        if isinstance(out, dict):
            res = {
                k: (
                    _wrap_output(
                        v,
                        self._spatial_shape,
                        self._spatial_dims,
                        self._spatial_coords,
                        spatial_attrs=self._spatial_attrs,
                        name=k,
                        as_xarray=as_xarray,
                        keep_attrs=keep_attrs,
                        history_entry=history_entry,
                    )
                    if v is not None
                    else None
                )
                for k, v in out.items()
            }
            if as_xarray and self._spatial_dims is not None:
                return wrap_xarray_dataset(
                    {k: v for k, v in res.items() if v is not None},
                    base_attrs=self._spatial_attrs,
                    keep_attrs=keep_attrs,
                    history_entry=history_entry,
                    drop_attrs=_DERIVED_VAR_ATTRS,
                )
            return res
        return _wrap_output(
            out,
            self._spatial_shape,
            self._spatial_dims,
            self._spatial_coords,
            spatial_attrs=self._spatial_attrs,
            as_xarray=as_xarray,
            keep_attrs=keep_attrs,
            history_entry=history_entry,
        )


def _wrap_budget_output(
    raw: Mapping[str, np.ndarray],
    spatial_shape: tuple[int, ...] | None,
    spatial_dims: tuple[str, ...] | None,
    spatial_coords: Mapping[str, Any] | None,
    *,
    spatial_attrs: Mapping[str, Any] | None = None,
    as_xarray: bool,
    keep_attrs: bool = True,
    history_entry: str | None = None,
) -> Any:
    if as_xarray and spatial_dims is not None:
        data_vars = {
            k: _wrap_output(
                val,
                spatial_shape,
                spatial_dims,
                spatial_coords,
                spatial_attrs=spatial_attrs,
                name=k,
                as_xarray=True,
                keep_attrs=keep_attrs,
                history_entry=history_entry,
            )
            for k, val in raw.items()
        }
        return wrap_xarray_dataset(
            data_vars,
            base_attrs=spatial_attrs,
            keep_attrs=keep_attrs,
            history_entry=history_entry,
            drop_attrs=_DERIVED_VAR_ATTRS,
        )
    return {
        k: _wrap_output(
            val, spatial_shape, spatial_dims, spatial_coords, as_xarray=False
        )
        for k, val in raw.items()
    }


BudgetFormulationLike = Literal["coupled", "atmospheric", "classic"]


class StreamingBudgetAccumulator(_AccumulatorMixin):
    """Single-pass cache-tiled streaming accumulator for the 18 column moisture/energy
    moments with closed-form ``(du, dv)`` reconstruction via ``finalize_budget``.

    Accumulates the 18 column-integrated ``float64`` moments required to reconstruct
    mass-consistent atmospheric moisture and total energy budgets without allocating 3D
    temporary buffers or promoting ``float32`` chunks upfront:

    * Mass and thermodynamic moments: ``m_dry``, ``m_q``, ``m_lq``, ``m_h``, ``m_h_storage``
    * Unadjusted flux moments: ``f_dry_{u,v}``, ``f_q_{u,v}``, ``f_lq_{u,v}``, ``f_h_{u,v}``
    * Kinetic moments: ``m_uu``, ``m_uv``, ``m_vv``, ``f_ku``, ``f_kv``

    Parameters
    ----------
    rs_obj : Any
        Underlying native Rust ``StreamingBudgetAccumulator`` instance. Usually
        constructed via :meth:`hybrid` or :meth:`pressure`.
    spatial_shape : tuple[int, ...] | None, optional
        Original spatial shape extracted from surface inputs for reshaping outputs.
    spatial_dims : tuple[str, ...] | None, optional
        Dimension names corresponding to ``spatial_shape`` for xarray outputs.
    spatial_coords : dict[str, Any] | None, optional
        Coordinate mapping associated with ``spatial_dims``.
    vertical_axis : int | None, optional
        Axis index of the vertical dimension in input chunks. When ``None``,
        inferred from chunk shape against ``(ncol, chunk_levels)``.

    Notes
    -----
    Three thermodynamic formulations are selectable via ``formulation=``:

    * ``"coupled"`` (default, OpenIFS / Mayer et al. 2017 Eq. 20):

      .. math::
          h = \\left[(1 - q) c_{pd} + q c_w\\right](T - T_0) + \\Phi, \\qquad
          L_v(T) = L_{v0} + (c_{pv} - c_w)(T - T_{\\mathrm{ref}})

      Intended for coupled atmosphere-ocean budgets paired with surface water
      enthalpy fluxes :math:`F_p, F_e`. Reproduces v0.4.0 bit-for-bit.
    * ``"atmospheric"`` (Mayer et al. 2017 Eq. 24; Mayer et al. 2021 Eq. 3):

      .. math::
          h = (1 - q) c_{pd}(T - T_0) + \\Phi, \\qquad
          L_v(T) = L_{v0} + (c_{pv} - c_w)(T - T_{\\mathrm{ref}})

      Self-consistent, reference-temperature-independent formulation for
      pure-atmosphere horizontal energy flux divergence when :math:`F_p, F_e`
      are not subtracted.
    * ``"classic"`` (Peixoto & Oort 1992; Trenberth 1997):

      .. math::
          h = c_{pd}(T - T_0) + \\Phi, \\qquad
          L_v = L_{v0}

      Uses dry-air specific heat and constant latent heat ``lv`` at ``t_ref``.

    In all formulations, ``T_0`` is ``enthalpy_reference_temp`` (``None`` defaults
    to ``0.0`` K) and ``c_pd`` (``cp_dry``), ``c_pv`` (``cp_vapor``), ``c_w``
    (``c_liquid``), ``L_v0`` (``lv``), and ``T_ref`` (``t_ref``) come from
    ``constants`` (:class:`~fullpos.ThermodynamicConstants`).

    The storage moment ``m_h_storage`` integrates :math:`h - R_m T` using
    absolute temperature :math:`T` (K) and the exact moist gas constant
    :math:`R_m = (1 - q) R_d + q R_v` (honoring explicit ``retv`` overrides,
    consistent with hydrostatic :math:`\\Phi` integration). Under hydrostatic
    balance with :math:`p_{\\mathrm{top}} = 0`, subtracting :math:`R_m T`
    eliminates water-vapor expansion-work double-counting and matches
    :math:`h_{\\mathrm{sens}} + \\Phi_s` while remaining exact for truncated
    columns (:math:`p_{\\mathrm{top}} > 0`, yielding the boundary term
    :math:`-p_{\\mathrm{top}} (\\Phi_{\\mathrm{top}} - \\Phi_s) / g`) and
    explicit 3D :math:`\\Phi`.

    Exact :math:`T_0`-invariance of the energy budget
    :math:`\\partial E / \\partial t + \\nabla \\cdot \\mathbf{F}_E` under
    dry-mass continuity (:math:`\\partial M_d / \\partial t + \\nabla \\cdot \\mathbf{F}_d = 0`)
    holds specifically for ``"atmospheric"``; ``"coupled"`` requires paired
    surface water enthalpy fluxes :math:`F_e, F_p`, and ``"classic"`` uses
    total-air :math:`c_{pd}`. Relative to ``"atmospheric"``
    ``m_total_storage``, Mayer CDS v1.0 omits both :math:`-R_d T_0 M_d` and
    :math:`-\\frac{1}{g} \\int q R_v T \\, dp`.
    """

    def __init__(
        self,
        rs_obj: Any,
        *,
        spatial_shape: tuple[int, ...] | None = None,
        spatial_dims: tuple[str, ...] | None = None,
        spatial_coords: dict[str, Any] | None = None,
        spatial_attrs: Mapping[str, Any] | None = None,
        vertical_axis: int | None = None,
    ) -> None:
        self._rs = rs_obj
        self._spatial_shape = spatial_shape
        self._spatial_dims = spatial_dims
        self._spatial_coords = spatial_coords
        self._spatial_attrs = dict(spatial_attrs) if spatial_attrs is not None else None
        self._vertical_axis = vertical_axis

    @classmethod
    def hybrid(
        cls,
        ak: Any,
        bk: Any,
        ps: Any,
        phis: Any = None,
        *,
        constants: ThermodynamicConstantsLike | None = None,
        skipna: bool = False,
        enthalpy_reference_temp: float | None = None,
        formulation: BudgetFormulationLike = "coupled",
        vertical_axis: int | None = None,
    ) -> StreamingBudgetAccumulator:
        """Create a hybrid sigma-pressure :class:`StreamingBudgetAccumulator`.

        Constructs an accumulator with on-the-fly hydrostatic geopotential
        reconstruction (``GPHPRE`` + ``GPGEO``) from ``(ak, bk, ps, phis)``, or
        accepts explicit per-chunk geopotential ``phi`` in :meth:`update`.

        Parameters
        ----------
        ak : array_like
            Hybrid A interface coefficients of length ``nlev + 1`` [Pa].
        bk : array_like
            Hybrid B interface coefficients of length ``nlev + 1`` [1].
        ps : array_like or xarray.DataArray
            Surface pressure [Pa] with spatial shape ``(...)`` (flattened to ``ncol``).
        phis : array_like or xarray.DataArray or None, optional
            Surface geopotential [m2 s-2]. Defaults to ``None`` (zero surface
            geopotential).
        constants : ThermodynamicConstants or Mapping[str, float] or None, optional
            Thermodynamic and gravitational constants overriding OpenIFS CY49R1
            ``YOMCST`` defaults (``cp_dry``, ``cp_vapor``, ``c_liquid``, ``lv``,
            ``t_ref``, ``g``, ``rd``, ``rv``, ``retv``). Defaults to ``None``.
        skipna : bool, default False
            If ``True``, skip non-finite layer samples instead of propagating ``NaN``
            across the column (interpolating hydrostatic thickness across ``T = NaN``
            gaps in ``ln(p_mid)`` to match :class:`StreamingColumnIntegralAccumulator`).
            Finalizing an empty accumulator (``levels_accumulated == 0``) emits ``0.0``
            under both ``skipna=False`` and ``skipna=True``.
        enthalpy_reference_temp : float or None, optional
            Reference temperature ``T_0`` [K] subtracted in sensible enthalpy
            ``(T - T_0)``. ``None`` defaults to ``0.0`` K.
        formulation : {"coupled", "atmospheric", "classic"}, default "coupled"
            Thermodynamic enthalpy and latent-heat formulation (case-insensitive):

            * ``"coupled"`` (OpenIFS / Mayer et al. 2017 Eq. 20):
              ``h = ((1 - q) * cp_dry + q * c_liquid) * (T - T_0) + Phi``,
              ``L_v(T) = L_v0 + (cp_vapor - c_liquid) * (T - T_ref)``. Use for
              coupled atmosphere-ocean budgets paired with surface water enthalpy
              fluxes ``F_p, F_e``. Reproduces v0.4.0 bit-for-bit.
            * ``"atmospheric"`` (Mayer et al. 2017 Eq. 24; Mayer et al. 2021 Eq. 3):
              ``h = (1 - q) * cp_dry * (T - T_0) + Phi``,
              ``L_v(T) = L_v0 + (cp_vapor - c_liquid) * (T - T_ref)``. Self-consistent,
              reference-temperature-independent formulation for pure-atmosphere
              horizontal energy flux divergence when ``F_p, F_e`` are not subtracted.
            * ``"classic"`` (Peixoto & Oort 1992; Trenberth 1997):
              ``h = cp_dry * (T - T_0) + Phi``, ``L_v = lv`` (constant at ``t_ref``).
        vertical_axis : int or None, optional
            Vertical axis index in subsequent :meth:`update` chunk arrays.
            Defaults to ``None`` (auto-detected).

        Returns
        -------
        StreamingBudgetAccumulator
            Initialized hybrid-coordinate streaming budget accumulator.

        Raises
        ------
        ValueError
            If ``formulation`` is unrecognized, ``enthalpy_reference_temp`` is
            non-finite, or coordinate dimensions/constants are invalid.
        """
        ps_norm = normalize_surface_pressure_to_pa(
            ps, allow_lnsp=True, update_attrs=True
        )
        ps_flat, dims, coords, shape, attrs = _flatten_surface(ps_norm)
        phis_flat, _, _, _, phis_attrs = _flatten_surface(
            phis, expected_dims=dims, expected_shape=shape if dims is not None else None
        )
        rs_obj = _native_sym("StreamingBudgetAccumulator").hybrid(
            np.ascontiguousarray(_as_array(ak), dtype=np.float64),
            np.ascontiguousarray(_as_array(bk), dtype=np.float64),
            ps_flat,
            phis_flat if phis is not None else None,
            _coerce_const_dict(constants),
            bool(skipna),
            enthalpy_reference_temp,
            formulation=str(formulation),
        )
        return cls(
            rs_obj,
            spatial_shape=shape,
            spatial_dims=dims,
            spatial_coords=coords,
            spatial_attrs=attrs if attrs is not None else phis_attrs,
            vertical_axis=vertical_axis,
        )

    @classmethod
    def pressure(
        cls,
        ncol: int,
        nlev: int,
        *,
        reversed: bool = False,
        phis: Any = None,
        constants: ThermodynamicConstantsLike | None = None,
        skipna: bool = False,
        enthalpy_reference_temp: float | None = None,
        formulation: BudgetFormulationLike = "coupled",
        spatial_shape: tuple[int, ...] | None = None,
        spatial_dims: tuple[str, ...] | None = None,
        spatial_coords: dict[str, Any] | None = None,
        spatial_attrs: Mapping[str, Any] | None = None,
        vertical_axis: int | None = None,
    ) -> StreamingBudgetAccumulator:
        """Create a pressure-coordinate :class:`StreamingBudgetAccumulator`.

        Constructs an accumulator that accepts explicit half-level pressure chunks
        ``p_half`` (shape ``(chunk_levels + 1,)`` or ``(..., chunk_levels + 1)``)
        and optional explicit geopotential ``phi`` in :meth:`update`.

        Parameters
        ----------
        ncol : int
            Total number of horizontal columns.
        nlev : int
            Total number of vertical layers.
        reversed : bool, default False
            Set ``True`` if vertical levels are ordered bottom-to-top (decreasing
            pressure with increasing level index). Defaults to ``False`` (top-to-bottom).
        phis : array_like or xarray.DataArray or None, optional
            Surface geopotential [m2 s-2]. Defaults to ``None`` (zero surface
            geopotential).
        constants : ThermodynamicConstants or Mapping[str, float] or None, optional
            Thermodynamic and gravitational constants overriding OpenIFS CY49R1
            ``YOMCST`` defaults (``cp_dry``, ``cp_vapor``, ``c_liquid``, ``lv``,
            ``t_ref``, ``g``, ``rd``, ``rv``, ``retv``). Defaults to ``None``.
        skipna : bool, default False
            If ``True``, skip non-finite layer samples instead of propagating ``NaN``
            across the column (interpolating hydrostatic thickness across ``T = NaN``
            gaps in ``ln(p_mid)`` to match :class:`StreamingColumnIntegralAccumulator`).
            Finalizing an empty accumulator (``levels_accumulated == 0``) emits ``0.0``
            under both ``skipna=False`` and ``skipna=True``.
        enthalpy_reference_temp : float or None, optional
            Reference temperature ``T_0`` [K] subtracted in sensible enthalpy
            ``(T - T_0)``. ``None`` defaults to ``0.0`` K.
        formulation : {"coupled", "atmospheric", "classic"}, default "coupled"
            Thermodynamic enthalpy and latent-heat formulation (case-insensitive):

            * ``"coupled"`` (OpenIFS / Mayer et al. 2017 Eq. 20):
              ``h = ((1 - q) * cp_dry + q * c_liquid) * (T - T_0) + Phi``,
              ``L_v(T) = L_v0 + (cp_vapor - c_liquid) * (T - T_ref)``. Use for
              coupled atmosphere-ocean budgets paired with surface water enthalpy
              fluxes ``F_p, F_e``. Reproduces v0.4.0 bit-for-bit.
            * ``"atmospheric"`` (Mayer et al. 2017 Eq. 24; Mayer et al. 2021 Eq. 3):
              ``h = (1 - q) * cp_dry * (T - T_0) + Phi``,
              ``L_v(T) = L_v0 + (cp_vapor - c_liquid) * (T - T_ref)``. Self-consistent,
              reference-temperature-independent formulation for pure-atmosphere
              horizontal energy flux divergence when ``F_p, F_e`` are not subtracted.
            * ``"classic"`` (Peixoto & Oort 1992; Trenberth 1997):
              ``h = cp_dry * (T - T_0) + Phi``, ``L_v = lv`` (constant at ``t_ref``).
        spatial_shape : tuple[int, ...] | None, optional
            Explicit spatial output shape overriding any shape inferred from ``phis``.
        spatial_dims : tuple[str, ...] | None, optional
            Spatial dimension names used when ``as_xarray=True`` in ``finalize``.
        spatial_coords : dict[str, Any] | None, optional
            Spatial coordinates attached when ``as_xarray=True`` in ``finalize``.
        vertical_axis : int | None, optional
            Vertical axis index in subsequent :meth:`update` chunk arrays.
            Defaults to ``None`` (auto-detected).

        Returns
        -------
        StreamingBudgetAccumulator
            Initialized pressure-coordinate streaming budget accumulator.

        Raises
        ------
        ValueError
            If ``formulation`` is unrecognized, ``enthalpy_reference_temp`` is
            non-finite, or coordinate dimensions/constants are invalid.
        """
        phis_flat, dims, coords, shape, attrs = _flatten_surface(
            phis, expected_dims=spatial_dims, expected_shape=spatial_shape
        )
        rs_obj = _native_sym("StreamingBudgetAccumulator").pressure(
            int(ncol),
            int(nlev),
            bool(reversed),
            phis_flat if phis is not None else None,
            _coerce_const_dict(constants),
            bool(skipna),
            enthalpy_reference_temp,
            formulation=str(formulation),
        )
        return cls(
            rs_obj,
            spatial_shape=spatial_shape or shape,
            spatial_dims=spatial_dims or dims,
            spatial_coords=spatial_coords or coords,
            spatial_attrs=spatial_attrs if spatial_attrs is not None else attrs,
            vertical_axis=vertical_axis,
        )

    @property
    def formulation(self) -> str:
        """Canonical thermodynamic formulation (``"coupled"``, ``"atmospheric"``, or ``"classic"``)."""
        return str(self._rs.formulation)

    @property
    def levels_accumulated(self) -> int:
        return int(self._rs.levels_accumulated)

    @property
    def is_complete(self) -> bool:
        return bool(self._rs.is_complete)

    def update(
        self,
        k_start: int,
        k_stop: int,
        u: Any,
        v: Any,
        q: Any,
        t: Any,
        *,
        phi: Any = None,
        p_half: Any = None,
    ) -> None:
        cl = int(k_stop) - int(k_start)
        eff_ax, un, (vn, qn, tn, pn) = self._reshape_chunk_group(
            cl, u, v, q, t, phi, secondary=p_half, secondary_levels=cl + 1
        )
        ph_norm = None
        if p_half is not None:
            p_half_norm = normalize_pressure_input(p_half)
            pa = _as_array(p_half_norm)
            ph_norm = (
                pa
                if pa.ndim == 1
                else _reshape_chunk_Preserve_dtype(
                    p_half_norm,
                    self.ncol,
                    cl + 1,
                    vertical_axis=_chunk_vertical_axis(
                        p_half_norm, self._vertical_axis, eff_ax, self._spatial_dims
                    ),
                    spatial_dims=self._spatial_dims,
                    spatial_shape=self._spatial_shape,
                )
            )
        self._rs.update(int(k_start), int(k_stop), un, vn, qn, tn, pn, ph_norm)

    def merge(self, other: StreamingBudgetAccumulator) -> None:
        self._rs.merge(other._rs)

    def finalize(
        self,
        consume: bool = False,
        *,
        as_xarray: bool = False,
        keep_attrs: bool = True,
    ) -> Any:
        """Finalize and return the 18 column moments.

        When no levels have been accumulated (``levels_accumulated == 0``), all
        moments are returned as ``0.0`` consistently under both ``skipna=False``
        and ``skipna=True``. Once levels have been ingested, columns with no
        finite layers emit ``NaN``.
        """
        raw = self._rs.finalize(consume=bool(consume))
        return _wrap_budget_output(
            raw,
            self._spatial_shape,
            self._spatial_dims,
            self._spatial_coords,
            spatial_attrs=self._spatial_attrs,
            as_xarray=as_xarray,
            keep_attrs=keep_attrs,
            history_entry=f"fullpos StreamingBudgetAccumulator.finalize formulation={self.formulation}",
        )

    def finalize_budget(
        self,
        du: Any,
        dv: Any,
        consume: bool = False,
        *,
        as_xarray: bool = False,
        keep_attrs: bool = True,
    ) -> Any:
        du_flat, _, _, _, _ = _flatten_surface(
            du, expected_dims=self._spatial_dims, expected_shape=self._spatial_shape
        )
        dv_flat, _, _, _, _ = _flatten_surface(
            dv, expected_dims=self._spatial_dims, expected_shape=self._spatial_shape
        )
        raw = self._rs.finalize_budget(du_flat, dv_flat, consume=bool(consume))
        return _wrap_budget_output(
            raw,
            self._spatial_shape,
            self._spatial_dims,
            self._spatial_coords,
            spatial_attrs=self._spatial_attrs,
            as_xarray=as_xarray,
            keep_attrs=keep_attrs,
            history_entry=f"fullpos StreamingBudgetAccumulator.finalize_budget formulation={self.formulation}",
        )


def finalize_budget(
    moments: Mapping[str, Any],
    du: Any,
    dv: Any,
    *,
    as_xarray: bool = False,
    keep_attrs: bool = True,
) -> Any:
    """Reconstruct exact barotropically adjusted column budgets from 18 moments and ``(du, dv)``.

    Rationale: barotropic mass-flux correction ``(du, dv)`` is only known after
    integrating the full column; closing the quadratic kinetic/moisture/enthalpy
    terms analytically from the stored column moments avoids a second 3D disk pass.
    Includes ``m_total_storage`` (``m_h_storage + m_lq + m_k``, where
    ``m_h_storage`` integrates ``h - R_m * T`` using absolute temperature
    ``T`` in K and moist gas constant ``R_m = (1 - q) * R_d + q * R_v``,
    consistent with hydrostatic ``Phi``) when ``m_h_storage`` is present in
    ``moments``, while preserving compatibility with 17-moment inputs. Exact
    ``T_0``-invariance of ``dE/dt + div(F_E)`` under dry-mass continuity holds
    for ``"atmospheric"`` (``"coupled"`` requires paired surface water enthalpy
    fluxes ``F_e, F_p``; ``"classic"`` uses total-air ``c_pd``). Relative to
    ``"atmospheric"`` ``m_total_storage``, Mayer CDS v1.0 omits both
    ``-R_d * T_0 * M_dry`` and ``-(1/g) * int(q * R_v * T dp)``.
    """
    spatial_dims: tuple[str, ...] | None = None
    spatial_coords: dict[str, Any] | None = None
    spatial_shape: tuple[int, ...] | None = None
    spatial_attrs: dict[str, Any] | None = None
    if is_dataset(moments):
        m0 = next(iter(moments.data_vars.values()))
        spatial_dims = tuple(str(d) for d in m0.dims)
        spatial_coords = {
            str(k): v
            for k, v in moments.coords.items()
            if set(v.dims).issubset(spatial_dims)
        }
        spatial_shape = m0.shape
        spatial_attrs = {**dict(m0.attrs), **dict(moments.attrs)}
        raw_moments = {
            k: _flatten_surface(
                v, expected_dims=spatial_dims, expected_shape=spatial_shape
            )[0]
            for k, v in moments.data_vars.items()
        }
    else:
        raw_moments = {}
        for k, v in moments.items():
            flat, v_dims, v_coords, v_shape, v_attrs = _flatten_surface(
                v,
                expected_dims=spatial_dims,
                expected_shape=spatial_shape if spatial_dims is not None else None,
            )
            if spatial_shape is None:
                spatial_shape = v_shape
            if v_dims is not None and spatial_dims is None:
                spatial_dims = v_dims
                spatial_coords = v_coords
                spatial_attrs = v_attrs
            raw_moments[k] = flat
    du_flat, _, _, _, _ = _flatten_surface(
        du,
        expected_dims=spatial_dims,
        expected_shape=spatial_shape if spatial_dims is not None else None,
    )
    dv_flat, _, _, _, _ = _flatten_surface(
        dv,
        expected_dims=spatial_dims,
        expected_shape=spatial_shape if spatial_dims is not None else None,
    )
    raw = _native_sym("finalize_budget")(raw_moments, du_flat, dv_flat)
    return _wrap_budget_output(
        raw,
        spatial_shape,
        spatial_dims,
        spatial_coords,
        spatial_attrs=spatial_attrs,
        as_xarray=as_xarray,
        keep_attrs=keep_attrs,
        history_entry="fullpos finalize_budget",
    )


class StreamingConservativeRemapAccumulator(_AccumulatorMixin):
    """Cross-chunk conservative vertical remapping accumulator (``pwc`` & ``ppm``).

    Maintains a rolling 2-level seam window for 2nd/3rd-order piecewise-parabolic
    (``ppm``) slope/curvature limiting across chunk boundaries while accumulating
    mass-weighted integrals directly into target pressure bins ``(ncol, nout)``.
    """

    def __init__(
        self,
        rs_obj: Any,
        *,
        spatial_shape: tuple[int, ...] | None = None,
        spatial_dims: tuple[str, ...] | None = None,
        vertical_axis: int | None = None,
    ) -> None:
        self._rs = rs_obj
        self._spatial_shape = spatial_shape
        self._spatial_dims = spatial_dims
        self._spatial_coords = None
        self._vertical_axis = vertical_axis

    @classmethod
    def hybrid_to_pressures(
        cls,
        ak: Any,
        bk: Any,
        ps: Any,
        tgt_p_half: Any,
        *,
        method: str = "ppm",
        out_of_bounds: str = "nan",
        positive_definite: bool = False,
        input_itemsize: int = 8,
        vertical_axis: int | None = None,
    ) -> StreamingConservativeRemapAccumulator:
        ps_norm = normalize_surface_pressure_to_pa(
            ps, allow_lnsp=True, update_attrs=True
        )
        ps_flat, dims, _, shape, _ = _flatten_surface(ps_norm)
        tgt_arr = (
            pressure_to_pa_obj(
                tgt_p_half,
                dim_name=str(tgt_p_half.dims[0]) if tgt_p_half.ndim == 1 else None,
            )
            if is_dataarray(tgt_p_half)
            else _as_array(tgt_p_half)
        )
        return cls(
            _native_sym("StreamingConservativeRemapAccumulator").hybrid_to_pressures(
                np.ascontiguousarray(_as_array(ak), dtype=np.float64),
                np.ascontiguousarray(_as_array(bk), dtype=np.float64),
                ps_flat,
                np.ascontiguousarray(tgt_arr, dtype=np.float64),
                str(method),
                str(out_of_bounds),
                bool(positive_definite),
                int(input_itemsize),
            ),
            spatial_shape=shape if dims is not None else None,
            spatial_dims=dims,
            vertical_axis=vertical_axis,
        )

    @classmethod
    def hybrid_to_hybrid(
        cls,
        ak_src: Any,
        bk_src: Any,
        ps_src: Any,
        ak_tgt: Any,
        bk_tgt: Any,
        *,
        ps_tgt: Any = None,
        method: str = "ppm",
        out_of_bounds: str = "nan",
        positive_definite: bool = False,
        input_itemsize: int = 8,
        vertical_axis: int | None = None,
    ) -> StreamingConservativeRemapAccumulator:
        ps_src_norm = normalize_surface_pressure_to_pa(
            ps_src, allow_lnsp=True, update_attrs=True
        )
        ps_src_flat, dims, _, shape, _ = _flatten_surface(ps_src_norm)
        exp_shape = shape if dims is not None else None
        ps_tgt_flat = None
        if ps_tgt is not None:
            ps_tgt_norm = normalize_surface_pressure_to_pa(
                ps_tgt, allow_lnsp=True, update_attrs=True
            )
            ps_tgt_flat, _, _, _, _ = _flatten_surface(
                ps_tgt_norm, expected_dims=dims, expected_shape=exp_shape
            )
        return cls(
            _native_sym("StreamingConservativeRemapAccumulator").hybrid_to_hybrid(
                np.ascontiguousarray(_as_array(ak_src), dtype=np.float64),
                np.ascontiguousarray(_as_array(bk_src), dtype=np.float64),
                ps_src_flat,
                np.ascontiguousarray(_as_array(ak_tgt), dtype=np.float64),
                np.ascontiguousarray(_as_array(bk_tgt), dtype=np.float64),
                ps_tgt_flat,
                str(method),
                str(out_of_bounds),
                bool(positive_definite),
                int(input_itemsize),
            ),
            spatial_shape=exp_shape,
            spatial_dims=dims,
            vertical_axis=vertical_axis,
        )

    @classmethod
    def pressures_to_hybrid(
        cls,
        ncol: int,
        nlev: int,
        ak_tgt: Any,
        bk_tgt: Any,
        ps_tgt: Any,
        *,
        src_p_half_1d: Any = None,
        method: str = "ppm",
        out_of_bounds: str = "nan",
        positive_definite: bool = False,
        input_itemsize: int = 8,
        vertical_axis: int | None = None,
    ) -> StreamingConservativeRemapAccumulator:
        ps_tgt_norm = normalize_surface_pressure_to_pa(
            ps_tgt, allow_lnsp=True, update_attrs=True
        )
        ps_tgt_flat, dims, _, shape, _ = _flatten_surface(ps_tgt_norm)
        src_arr = (
            pressure_coord_in_pa(
                src_p_half_1d,
                str(src_p_half_1d.dims[0]) if src_p_half_1d.ndim == 1 else None,
            )
            if is_dataarray(src_p_half_1d)
            else (
                np.ascontiguousarray(_as_array(src_p_half_1d), dtype=np.float64)
                if src_p_half_1d is not None
                else None
            )
        )
        return cls(
            _native_sym("StreamingConservativeRemapAccumulator").pressures_to_hybrid(
                int(ncol),
                int(nlev),
                np.ascontiguousarray(_as_array(ak_tgt), dtype=np.float64),
                np.ascontiguousarray(_as_array(bk_tgt), dtype=np.float64),
                ps_tgt_flat,
                src_arr,
                str(method),
                str(out_of_bounds),
                bool(positive_definite),
                int(input_itemsize),
            ),
            spatial_shape=shape if dims is not None else None,
            spatial_dims=dims,
            vertical_axis=vertical_axis,
        )

    @classmethod
    def pressures(
        cls,
        ncol: int,
        nlev: int,
        tgt_p_half: Any,
        *,
        src_p_half_1d: Any = None,
        method: str = "ppm",
        out_of_bounds: str = "nan",
        positive_definite: bool = False,
        input_itemsize: int = 8,
        vertical_axis: int | None = None,
    ) -> StreamingConservativeRemapAccumulator:
        tgt_arr = (
            pressure_to_pa_obj(
                tgt_p_half,
                dim_name=str(tgt_p_half.dims[0]) if tgt_p_half.ndim == 1 else None,
            )
            if is_dataarray(tgt_p_half)
            else _as_array(tgt_p_half)
        )
        src_arr = (
            pressure_coord_in_pa(
                src_p_half_1d,
                str(src_p_half_1d.dims[0]) if src_p_half_1d.ndim == 1 else None,
            )
            if is_dataarray(src_p_half_1d)
            else (
                np.ascontiguousarray(_as_array(src_p_half_1d), dtype=np.float64)
                if src_p_half_1d is not None
                else None
            )
        )
        return cls(
            _native_sym("StreamingConservativeRemapAccumulator").pressures(
                int(ncol),
                int(nlev),
                np.ascontiguousarray(tgt_arr, dtype=np.float64),
                src_arr,
                str(method),
                str(out_of_bounds),
                bool(positive_definite),
                int(input_itemsize),
            ),
            vertical_axis=vertical_axis,
        )

    @property
    def nout(self) -> int:
        return int(self._rs.nout)

    def update(
        self, k_start: int, k_stop: int, values: Any, *, src_p_half: Any = None
    ) -> None:
        cl = int(k_stop) - int(k_start)
        eff_ax, vn, _ = self._reshape_chunk_group(
            cl, values, secondary=src_p_half, secondary_levels=cl + 1
        )
        pn = None
        if src_p_half is not None:
            p_norm_obj = normalize_pressure_input(src_p_half)
            pa = _as_array(p_norm_obj)
            pn = (
                pa
                if pa.ndim == 1
                else _reshape_chunk_Preserve_dtype(
                    p_norm_obj,
                    self.ncol,
                    cl + 1,
                    vertical_axis=_chunk_vertical_axis(
                        p_norm_obj, self._vertical_axis, eff_ax, self._spatial_dims
                    ),
                    spatial_dims=self._spatial_dims,
                    spatial_shape=self._spatial_shape,
                )
            )
        self._rs.update(int(k_start), int(k_stop), vn, pn)

    def finalize(self, consume: bool = False) -> np.ndarray:
        return self._rs.finalize(consume=bool(consume))


class StreamingVerticalInterpAccumulator(_AccumulatorMixin):
    """Cross-chunk OpenIFS vertical interpolation (``ppq``, ``ppt``, ``ppuv``, ``ppgeop``).

    Evaluates OpenIFS bracket interpolation across chunk seams using a 1-level
    overlap buffer, reconstructing ``phi`` bottom-up on the fly for ``ppgeop``
    without materializing 3D pressure or geopotential arrays.
    """

    def __init__(
        self,
        rs_obj: Any,
        *,
        spatial_shape: tuple[int, ...] | None = None,
        spatial_dims: tuple[str, ...] | None = None,
        vertical_axis: int | None = None,
    ) -> None:
        self._rs = rs_obj
        self._spatial_shape = spatial_shape
        self._spatial_dims = spatial_dims
        self._spatial_coords = None
        self._vertical_axis = vertical_axis

    @classmethod
    def hybrid(
        cls,
        mode: str,
        ak: Any,
        bk: Any,
        ps: Any,
        target_pressures: Any,
        *,
        orog: Any = None,
        extrapolate: bool = True,
        constants: ThermodynamicConstantsLike | None = None,
        input_itemsize: int = 8,
        vertical_axis: int | None = None,
        extrap_config: PpExtrapConfigLike = None,
    ) -> StreamingVerticalInterpAccumulator:
        ps_norm = normalize_surface_pressure_to_pa(
            ps, allow_lnsp=True, update_attrs=True
        )
        ps_flat, dims, _, shape, _ = _flatten_surface(ps_norm)
        exp_shape = shape if dims is not None else None
        orog_flat, _, _, _, _ = _flatten_surface(
            orog, expected_dims=dims, expected_shape=exp_shape
        )
        extrap = coerce_pp_extrap_config(extrap_config)
        return cls(
            _native_sym("StreamingVerticalInterpAccumulator").hybrid(
                str(mode),
                np.ascontiguousarray(_as_array(ak), dtype=np.float64),
                np.ascontiguousarray(_as_array(bk), dtype=np.float64),
                ps_flat,
                pressure_array_in_pa(target_pressures),
                orog_flat if orog is not None else None,
                bool(extrapolate),
                _coerce_const_dict(constants),
                int(input_itemsize),
                extrap_config=None if extrap is None else extrap.to_dict(),
            ),
            spatial_shape=exp_shape,
            spatial_dims=dims,
            vertical_axis=vertical_axis,
        )

    @property
    def nout(self) -> int:
        return int(self._rs.nout)

    def update(self, k_start: int, k_stop: int, f0: Any, f1: Any = None) -> None:
        cl = int(k_stop) - int(k_start)
        _, b0, (b1,) = self._reshape_chunk_group(cl, f0, f1)
        self._rs.update(int(k_start), int(k_stop), b0, b1)

    def finalize(self, consume: bool = False) -> Any:
        return self._rs.finalize(consume=bool(consume))


class StreamingOceanVerticalAccumulator(_AccumulatorMixin):
    """Cross-chunk ocean vertical interpolation and conservative depth remapping accumulator.

    Streams surface-to-bottom ocean chunks across a 4-level rolling window for
    online PCHIP monotonicity, running density-envelope clamping for isopycnal
    inversions, and bathymetry-masked cell averaging without 3D depth/sigma buffers.
    """

    def __init__(
        self,
        rs_obj: Any,
        *,
        mode: str = "depth",
        spatial_shape: tuple[int, ...] | None = None,
        spatial_dims: tuple[str, ...] | None = None,
        vertical_axis: int | None = None,
    ) -> None:
        self._rs = rs_obj
        self._spatial_shape = spatial_shape
        self._spatial_dims = spatial_dims
        self._spatial_coords = None
        self._vertical_axis = vertical_axis
        self._coord_level_offset = (
            1
            if str(mode).strip().lower() in {"conservative", "conservative_depth"}
            else 0
        )

    @classmethod
    def create(
        cls,
        mode: str,
        ncol: int,
        nlev: int,
        dst_coords: Any,
        *,
        bottom_depth: Any = None,
        positive_down: bool = True,
        method: str = "linear",
        extrapolate: str = "nan",
        eos: str = "teos10",
        p_ref: float = 0.0,
        inversion_mode: str = "first_crossing",
        input_itemsize: int = 8,
        vertical_axis: int | None = None,
    ) -> StreamingOceanVerticalAccumulator:
        """Create an ocean vertical streaming accumulator.

        When ``mode="isopycnal"``, streamed depth coordinates must be strictly
        ordered surface-to-bottom according to ``positive_down`` (strictly
        increasing when ``positive_down=True``, strictly decreasing when
        ``positive_down=False``), both within each chunk and across chunk
        boundaries. For 3D depth arrays, land columns and non-finite or
        below-seafloor coordinates are masked.
        """
        bd_flat, dims, _, shape, _ = _flatten_surface(bottom_depth)
        return cls(
            _native_sym("StreamingOceanVerticalAccumulator").create(
                str(mode),
                int(ncol),
                int(nlev),
                np.ascontiguousarray(_as_array(dst_coords), dtype=np.float64),
                bd_flat if bottom_depth is not None else None,
                bool(positive_down),
                str(method),
                str(extrapolate),
                str(eos),
                float(p_ref),
                str(inversion_mode),
                int(input_itemsize),
            ),
            mode=str(mode),
            spatial_shape=shape if dims is not None else None,
            spatial_dims=dims,
            vertical_axis=vertical_axis,
        )

    @property
    def nout(self) -> int:
        return int(self._rs.nout)

    def update(
        self,
        k_start: int,
        k_stop: int,
        values: Any,
        coord: Any,
        *,
        temp: Any = None,
        sal: Any = None,
    ) -> None:
        cl = int(k_stop) - int(k_start)
        coord_levels = cl + self._coord_level_offset
        eff_ax, vn, (tn, sn) = self._reshape_chunk_group(
            cl,
            values,
            temp,
            sal,
            secondary=coord if self._coord_level_offset > 0 else None,
            secondary_levels=coord_levels if self._coord_level_offset > 0 else None,
        )
        ca = _as_array(coord)
        cn = (
            ca
            if ca.ndim == 1
            else _reshape_chunk_Preserve_dtype(
                coord,
                self.ncol,
                coord_levels,
                vertical_axis=_chunk_vertical_axis(
                    coord, self._vertical_axis, eff_ax, self._spatial_dims
                ),
                spatial_dims=self._spatial_dims,
                spatial_shape=self._spatial_shape,
            )
        )
        self._rs.update(int(k_start), int(k_stop), vn, cn, tn, sn)

    def finalize(self, consume: bool = False) -> np.ndarray:
        return self._rs.finalize(consume=bool(consume))


_FinalizeOut = TypeVar("_FinalizeOut")
_SelfEarlyExit = TypeVar(
    "_SelfEarlyExit", bound="_EarlyExitHybridAccumulatorMixin[Any]"
)


class _EarlyExitHybridAccumulatorMixin(Generic[_FinalizeOut]):
    _rs_cls_name: str = ""

    def __init__(
        self,
        rs_obj: Any,
        ncol: int,
        nlev: int,
        *,
        spatial_shape: tuple[int, ...] | None = None,
        spatial_dims: tuple[str, ...] | None = None,
        vertical_axis: int | None = None,
    ) -> None:
        self._rs = rs_obj
        self._ncol = ncol
        self._nlev = nlev
        self._spatial_shape = spatial_shape
        self._spatial_dims = spatial_dims
        self._vertical_axis = vertical_axis

    @classmethod
    def _from_hybrid(
        cls: type[_SelfEarlyExit],
        ak: Any,
        bk: Any,
        ps: Any,
        *extra_args: Any,
        **extra_kwargs: Any,
    ) -> _SelfEarlyExit:
        vertical_axis = extra_kwargs.pop("vertical_axis", None)
        explicit_spatial_dims = extra_kwargs.pop("spatial_dims", None)
        explicit_spatial_shape = extra_kwargs.pop("spatial_shape", None)
        ps_norm = normalize_surface_pressure_to_pa(
            ps, allow_lnsp=True, update_attrs=True
        )
        ps_flat, dims, _, shape, _ = _flatten_surface(ps_norm)
        ak_arr = np.ascontiguousarray(_as_array(ak), dtype=np.float64)
        rs_obj = _native_sym(cls._rs_cls_name).hybrid(
            ak_arr,
            np.ascontiguousarray(_as_array(bk), dtype=np.float64),
            ps_flat,
            *extra_args,
            **extra_kwargs,
        )
        eff_dims = explicit_spatial_dims if explicit_spatial_dims is not None else dims
        eff_shape = (
            explicit_spatial_shape
            if explicit_spatial_shape is not None
            else (shape if dims is not None else None)
        )
        return cls(
            rs_obj,
            len(ps_flat),
            max(0, len(ak_arr) - 1),
            spatial_shape=eff_shape,
            spatial_dims=eff_dims,
            vertical_axis=vertical_axis,
        )

    @property
    def ncol(self) -> int:
        return self._ncol

    @property
    def nlev(self) -> int:
        return self._nlev

    def finalize(self, consume: bool = False) -> _FinalizeOut:
        """Finalize early-exit diagnostic arrays/dicts; ``consume=True`` transfers Rust buffer ownership."""
        return self._rs.finalize(consume=bool(consume))

    def estimate_memory_bytes(self, chunk_levels: int) -> Any:
        """See :meth:`_AccumulatorMixin.estimate_memory_bytes`."""
        return self._rs.estimate_memory_bytes(int(chunk_levels))

    def _align_chunks(
        self, k_start: int, k_stop: int, primary: Any, *aux: Any
    ) -> tuple[np.ndarray, list[np.ndarray | None]]:
        cl = int(k_stop) - int(k_start)
        eff_ax = _resolve_vertical_axis(
            primary,
            self._ncol,
            cl,
            self._vertical_axis,
            spatial_dims=self._spatial_dims,
            spatial_shape=self._spatial_shape,
        )
        p_norm = _reshape_chunk_Preserve_dtype(
            primary,
            self._ncol,
            cl,
            vertical_axis=eff_ax,
            spatial_dims=self._spatial_dims,
            spatial_shape=self._spatial_shape,
        )
        aux_norms: list[np.ndarray | None] = [
            (
                _reshape_chunk_Preserve_dtype(
                    item,
                    self._ncol,
                    cl,
                    vertical_axis=_chunk_vertical_axis(
                        item, self._vertical_axis, eff_ax, self._spatial_dims
                    ),
                    spatial_dims=self._spatial_dims,
                    spatial_shape=self._spatial_shape,
                )
                if item is not None
                else None
            )
            for item in aux
        ]
        return p_norm, aux_norms

    def reset(self) -> None:
        """See :meth:`_AccumulatorMixin.reset`."""
        self._rs.reset()


class StreamingFreezingLevelAccumulator(
    _EarlyExitHybridAccumulatorMixin[dict[str, np.ndarray]]
):
    """Bottom-up cross-chunk freezing-level accumulator with early exit."""

    _rs_cls_name = "StreamingFreezingLevelAccumulator"

    @classmethod
    def hybrid(
        cls,
        ak: Any,
        bk: Any,
        ps: Any,
        *,
        z_sfc: Any = None,
        target_temp: float = 273.15,
        crossing_mode: str = "highest",
        subfreezing_mode: str = "nan",
        constants: ThermodynamicConstantsLike | None = None,
        input_itemsize: int = 8,
        vertical_axis: int | None = None,
    ) -> StreamingFreezingLevelAccumulator:
        """Construct a bottom-up hybrid freezing-level (``FPZ0``) accumulator.

        ``crossing_mode="lowest"`` or ``"surface_zero"`` permits early termination
        on ``update()`` once every column resolves its first crossing; ``"highest"``
        scans all levels to locate the uppermost crossing.
        """
        ps_dims, ps_shape = _extract_surface_dims_shape(ps)
        zs_flat, _, _, _, _ = _flatten_surface(
            z_sfc, expected_dims=ps_dims, expected_shape=ps_shape
        )
        return cls._from_hybrid(
            ak,
            bk,
            ps,
            zs_flat if z_sfc is not None else None,
            float(target_temp),
            str(crossing_mode),
            str(subfreezing_mode),
            _coerce_const_dict(constants),
            int(input_itemsize),
            vertical_axis=vertical_axis,
        )

    def update(self, k_start: int, k_stop: int, t: Any, q: Any = None) -> bool:
        """Ingest bottom-up temperature ``t`` [K] (and optional ``q`` [kg kg^-1]) over ``[k_start, k_stop)``; returns ``True`` when all columns are done."""
        tn, (qn,) = self._align_chunks(k_start, k_stop, t, q)
        return bool(self._rs.update(int(k_start), int(k_stop), tn, qn))


class StreamingCloudBaseAccumulator(
    _EarlyExitHybridAccumulatorMixin[dict[str, np.ndarray]]
):
    """Bottom-up cross-chunk cloud-base/ceiling accumulator with early exit."""

    _rs_cls_name = "StreamingCloudBaseAccumulator"

    @classmethod
    def hybrid(
        cls,
        ak: Any,
        bk: Any,
        ps: Any,
        *,
        z_sfc: Any = None,
        base_threshold: float = 0.01,
        ceiling_threshold: float = 0.5,
        constants: ThermodynamicConstantsLike | None = None,
        input_itemsize: int = 8,
        vertical_axis: int | None = None,
    ) -> StreamingCloudBaseAccumulator:
        """Construct a bottom-up hybrid cloud-base & BKN ceiling accumulator from cloud-fraction thresholds."""
        ps_dims, ps_shape = _extract_surface_dims_shape(ps)
        zs_flat, _, _, _, _ = _flatten_surface(
            z_sfc, expected_dims=ps_dims, expected_shape=ps_shape
        )
        return cls._from_hybrid(
            ak,
            bk,
            ps,
            zs_flat if z_sfc is not None else None,
            float(base_threshold),
            float(ceiling_threshold),
            _coerce_const_dict(constants),
            int(input_itemsize),
            vertical_axis=vertical_axis,
        )

    def update(self, k_start: int, k_stop: int, cc: Any, t: Any, q: Any = None) -> bool:
        """Ingest bottom-up cloud cover ``cc`` [0–1], ``t`` [K], and optional ``q`` over ``[k_start, k_stop)``; returns ``True`` once base and ceiling resolve everywhere."""
        ccn, (tn, qn) = self._align_chunks(k_start, k_stop, cc, t, q)
        return bool(self._rs.update(int(k_start), int(k_stop), ccn, tn, qn))


class StreamingSrhAccumulator(_EarlyExitHybridAccumulatorMixin[dict[str, np.ndarray]]):
    """Bottom-up cross-chunk Storm-Relative Helicity accumulator with early exit."""

    _rs_cls_name = "StreamingSrhAccumulator"

    @classmethod
    def hybrid(
        cls,
        ak: Any,
        bk: Any,
        ps: Any,
        storm_u: Any,
        storm_v: Any,
        *,
        orog: Any = None,
        top_height_m: float = 3000.0,
        constants: ThermodynamicConstantsLike | None = None,
        input_itemsize: int = 8,
        vertical_axis: int | None = None,
    ) -> StreamingSrhAccumulator:
        """Construct a bottom-up Storm-Relative Helicity (``FPSRH``) accumulator up to ``top_height_m`` [m] AGL using storm motion ``(storm_u, storm_v)``."""
        ps_dims, ps_shape = _extract_surface_dims_shape(ps)
        su_flat, _, _, _, _ = _flatten_surface(
            storm_u, expected_dims=ps_dims, expected_shape=ps_shape
        )
        sv_flat, _, _, _, _ = _flatten_surface(
            storm_v, expected_dims=ps_dims, expected_shape=ps_shape
        )
        orog_flat, _, _, _, _ = _flatten_surface(
            orog, expected_dims=ps_dims, expected_shape=ps_shape
        )
        return cls._from_hybrid(
            ak,
            bk,
            ps,
            su_flat,
            sv_flat,
            orog_flat if orog is not None else None,
            float(top_height_m),
            _coerce_const_dict(constants),
            int(input_itemsize),
            vertical_axis=vertical_axis,
        )

    def update(
        self, k_start: int, k_stop: int, u: Any, v: Any, t: Any, q: Any = None
    ) -> bool:
        """Ingest bottom-up ``(u, v, t)`` and optional ``q`` over ``[k_start, k_stop)``; returns ``True`` once every column exceeds ``top_height_m`` AGL."""
        un, (vn, tn, qn) = self._align_chunks(k_start, k_stop, u, v, t, q)
        return bool(self._rs.update(int(k_start), int(k_stop), un, vn, tn, qn))


def _flatten_optional_surface(
    arr: Any,
    ncol: int,
    *,
    expected_dims: tuple[str, ...] | None = None,
    expected_shape: tuple[int, ...] | None = None,
) -> np.ndarray | None:
    if arr is None:
        return None
    if np.ndim(arr) == 0:
        val = float(arr.values if is_dataarray(arr) else arr)
        return (
            np.full((ncol,), val, dtype=np.float64)
            if ncol > 1
            else np.asarray([val], dtype=np.float64)
        )
    flat, _, _, shape, _ = _flatten_surface(
        arr, expected_dims=expected_dims, expected_shape=expected_shape
    )
    if shape == () and ncol > 1:
        return np.full((ncol,), float(flat[0]), dtype=np.float64)
    return flat


class StreamingWindGustAccumulator(_EarlyExitHybridAccumulatorMixin[np.ndarray]):
    """Bottom-up cross-chunk ``SPPGUST`` wind-gust accumulator with early exit above 850 hPa."""

    _rs_cls_name = "StreamingWindGustAccumulator"

    @classmethod
    def hybrid(
        cls,
        ak: Any,
        bk: Any,
        ps: Any,
        u10: Any,
        v10: Any,
        *,
        c_conv: float = 0.3,
        input_itemsize: int = 8,
        u_star: Any = None,
        roughness_length: Any = None,
        obukhov_length: Any = None,
        t2m: Any = None,
        t_skin: Any = None,
        convective_precip: Any = None,
        c_ugn: float = 7.71,
        pbl_height: float = 1000.0,
        default_roughness: float = 0.03,
        conv_precip_threshold: float = 0.0,
        conv_precip_scale: float = 0.0,
        constants: ThermodynamicConstantsLike | None = None,
        von_karman: float = 0.4,
        vertical_axis: int | None = None,
        config: WindGustConfigLike = None,
    ) -> StreamingWindGustAccumulator:
        """Construct a bottom-up OpenIFS ``SPPGUST`` accumulator (10 m speed + turbulence + ``c_conv * max(0, |V850| - |V950|)``)."""
        cfg = coerce_wind_gust_config(config)
        cfg_vals = resolve_config_fields(
            cfg,
            (
                ("c_ugn", float(c_ugn), 7.71, "c_ugn"),
                ("c_conv", float(c_conv), 0.3, "c_conv"),
                ("pbl_height", float(pbl_height), 1000.0, "pbl_height"),
                (
                    "default_roughness",
                    float(default_roughness),
                    0.03,
                    "default_roughness",
                ),
                (
                    "conv_precip_threshold",
                    float(conv_precip_threshold),
                    0.0,
                    "conv_precip_threshold",
                ),
                (
                    "conv_precip_scale",
                    float(conv_precip_scale),
                    0.0,
                    "conv_precip_scale",
                ),
                ("von_karman", float(von_karman), 0.4, "von_karman"),
            ),
            config_name="config",
        )
        ps_norm = normalize_surface_pressure_to_pa(
            ps, allow_lnsp=True, update_attrs=True
        )
        ps_flat, dims, _, shape, _ = _flatten_surface(ps_norm)
        exp_shape = shape if dims is not None else None
        ncol = len(ps_flat)
        return cls._from_hybrid(
            ak,
            bk,
            ps_flat,
            _flatten_surface(u10, expected_dims=dims, expected_shape=exp_shape)[0],
            _flatten_surface(v10, expected_dims=dims, expected_shape=exp_shape)[0],
            float(cfg_vals["c_conv"]),
            int(input_itemsize),
            u_star=_flatten_optional_surface(
                u_star, ncol, expected_dims=dims, expected_shape=exp_shape
            ),
            roughness_length=_flatten_optional_surface(
                roughness_length, ncol, expected_dims=dims, expected_shape=exp_shape
            ),
            obukhov_length=_flatten_optional_surface(
                obukhov_length, ncol, expected_dims=dims, expected_shape=exp_shape
            ),
            t2m=_flatten_optional_surface(
                t2m, ncol, expected_dims=dims, expected_shape=exp_shape
            ),
            t_skin=_flatten_optional_surface(
                t_skin, ncol, expected_dims=dims, expected_shape=exp_shape
            ),
            convective_precip=_flatten_optional_surface(
                convective_precip, ncol, expected_dims=dims, expected_shape=exp_shape
            ),
            c_ugn=float(cfg_vals["c_ugn"]),
            pbl_height=float(cfg_vals["pbl_height"]),
            default_roughness=float(cfg_vals["default_roughness"]),
            conv_precip_threshold=float(cfg_vals["conv_precip_threshold"]),
            conv_precip_scale=float(cfg_vals["conv_precip_scale"]),
            constants=_coerce_const_dict(constants),
            von_karman=float(cfg_vals["von_karman"]),
            config=None if cfg is None else cfg.to_dict(),
            spatial_shape=exp_shape,
            spatial_dims=dims,
            vertical_axis=vertical_axis,
        )

    def update(self, k_start: int, k_stop: int, u: Any, v: Any) -> bool:
        """Ingest bottom-up ``(u, v)`` over ``[k_start, k_stop)``; returns ``True`` when all columns cross 850 hPa."""
        un, (vn,) = self._align_chunks(k_start, k_stop, u, v)
        return bool(self._rs.update(int(k_start), int(k_stop), un, vn))


class StreamingPrecipitationTypeAccumulator(
    _EarlyExitHybridAccumulatorMixin[np.ndarray]
):
    """Bottom-up cross-chunk precipitation type accumulator with early exit."""

    _rs_cls_name = "StreamingPrecipitationTypeAccumulator"

    @classmethod
    def hybrid(
        cls,
        ak: Any,
        bk: Any,
        ps: Any,
        *,
        top_pressure_pa: float = 0.0,
        constants: ThermodynamicConstantsLike | None = None,
        input_itemsize: int = 8,
        t_melt: float | None = None,
        warm_nose_offset: float | None = None,
        t_sfc: Any = None,
        use_wet_bulb: bool = False,
        precip_threshold: float = 0.0,
        thresholds: Any = None,
        vertical_axis: int | None = None,
    ) -> StreamingPrecipitationTypeAccumulator:
        """Construct a bottom-up WMO 4.201 precipitation-type accumulator stopping above ``top_pressure_pa`` [Pa]."""
        from .config import coerce_ptype_thresholds

        ps_dims, ps_shape = _extract_surface_dims_shape(ps)
        ts_flat = (
            _flatten_surface(t_sfc, expected_dims=ps_dims, expected_shape=ps_shape)[0]
            if t_sfc is not None
            else None
        )
        thresh_obj = None if thresholds is None else coerce_ptype_thresholds(thresholds)
        thresh_dict = None if thresh_obj is None else thresh_obj.to_dict()
        return cls._from_hybrid(
            ak,
            bk,
            ps,
            float(top_pressure_pa),
            _coerce_const_dict(constants),
            int(input_itemsize),
            None if t_melt is None else float(t_melt),
            None if warm_nose_offset is None else float(warm_nose_offset),
            ts_flat,
            bool(use_wet_bulb),
            float(precip_threshold),
            thresh_dict,
            vertical_axis=vertical_axis,
        )

    def update(
        self,
        k_start: int,
        k_stop: int,
        t: Any,
        precip: Any = None,
        q: Any = None,
    ) -> bool:
        """Ingest bottom-up ``t`` [K] and optional ``precip`` / ``q`` over ``[k_start, k_stop)``; returns ``True`` when done."""
        tn, (qn,) = self._align_chunks(k_start, k_stop, t, q)
        pr = (
            _flatten_surface(
                precip,
                expected_dims=self._spatial_dims,
                expected_shape=self._spatial_shape,
            )[0]
            if precip is not None
            else None
        )
        return bool(self._rs.update(int(k_start), int(k_stop), tn, pr, qn))


class StreamingCapeCinAccumulator(
    _EarlyExitHybridAccumulatorMixin[dict[str, np.ndarray]]
):
    """Bottom-up cross-chunk CAPE/CIN accumulator with early exit."""

    _rs_cls_name = "StreamingCapeCinAccumulator"

    @classmethod
    def hybrid(
        cls,
        ak: Any,
        bk: Any,
        ps: Any,
        *,
        orog: Any = None,
        top_pressure_pa: float = 10000.0,
        constants: ThermodynamicConstantsLike | None = None,
        input_itemsize: int = 8,
        vertical_axis: int | None = None,
        ladae_rh_factor: float = 1.3,
    ) -> StreamingCapeCinAccumulator:
        """Construct a bottom-up surface-parcel CAPE/CIN accumulator integrated from surface up to ``top_pressure_pa`` [Pa]."""
        ps_dims, ps_shape = _extract_surface_dims_shape(ps)
        orog_flat, _, _, _, _ = _flatten_surface(
            orog, expected_dims=ps_dims, expected_shape=ps_shape
        )
        return cls._from_hybrid(
            ak,
            bk,
            ps,
            orog_flat if orog is not None else None,
            float(top_pressure_pa),
            _coerce_const_dict(constants),
            int(input_itemsize),
            ladae_rh_factor=float(ladae_rh_factor),
            vertical_axis=vertical_axis,
        )

    def update(self, k_start: int, k_stop: int, t: Any, q: Any) -> bool:
        """Ingest bottom-up ``(t, q)`` over ``[k_start, k_stop)``; returns ``True`` once every column rises past ``top_pressure_pa``."""
        tn, (qn,) = self._align_chunks(k_start, k_stop, t, q)
        return bool(self._rs.update(int(k_start), int(k_stop), tn, qn))


class StreamingTropopauseAccumulator(
    _EarlyExitHybridAccumulatorMixin[dict[str, np.ndarray]]
):
    """Bottom-up cross-chunk tropopause accumulator (``wmo``, ``troplev``, ``humidity``, ``troplev_layer``, ``troplev_wmo``) with early exit."""

    _rs_cls_name = "StreamingTropopauseAccumulator"
    _MODE_MAP: dict[str, int] = {
        "troplev": 0,
        "simmons": 0,
        "humidity": 1,
        "wmo": 2,
        "tropopause_layer": 3,
        "troplev_layer": 3,
        "stability_humidity": 3,
        "troplev_wmo": 4,
        "openifs_wmo": 4,
        "wmo_discrete": 4,
    }

    @classmethod
    def hybrid(
        cls,
        ak: Any,
        bk: Any,
        ps: Any,
        *,
        p_min_pa: float | None = None,
        p_max_pa: float | None = None,
        constants: ThermodynamicConstantsLike | None = None,
        input_itemsize: int = 8,
        lapse_rate: float | None = None,
        mode: int | str = 2,
        orog: Any = None,
        config: Any = None,
        vertical_axis: int | None = None,
    ) -> StreamingTropopauseAccumulator:
        """Construct a bottom-up tropopause accumulator (``wmo``, ``troplev``, ``humidity``, ``troplev_layer``, or ``troplev_wmo``) with early exit."""
        from .config import coerce_tropopause_config

        if isinstance(mode, str):
            norm = mode.strip().lower()
            if norm not in cls._MODE_MAP:
                raise ValueError(
                    f"unsupported tropopause mode {mode!r}; expected 'wmo', 'troplev', 'humidity', 'tropopause_layer', or 'troplev_wmo'"
                )
            mode_id = cls._MODE_MAP[norm]
        else:
            mode_id = int(mode)

        ps_dims, ps_shape = _extract_surface_dims_shape(ps)
        orog_flat = (
            _flatten_surface(orog, expected_dims=ps_dims, expected_shape=ps_shape)[0]
            if orog is not None
            else None
        )
        cfg_obj = None if config is None else coerce_tropopause_config(config)
        cfg_dict = None if cfg_obj is None else cfg_obj.to_dict()
        return cls._from_hybrid(
            ak,
            bk,
            ps,
            None if p_min_pa is None else float(p_min_pa),
            None if p_max_pa is None else float(p_max_pa),
            _coerce_const_dict(constants),
            int(input_itemsize),
            None if lapse_rate is None else float(lapse_rate),
            mode_id,
            orog_flat,
            cfg_dict,
            vertical_axis=vertical_axis,
        )

    def update(self, k_start: int, k_stop: int, t: Any, q: Any = None) -> bool:
        """Ingest bottom-up ``t`` [K] and optional ``q`` [kg kg-1] over ``[k_start, k_stop)``."""
        tn, (qn,) = self._align_chunks(k_start, k_stop, t, q)
        return bool(self._rs.update(int(k_start), int(k_stop), tn, qn))


def adjust_vertical_chunk_levels(
    current_chunk_levels: int,
    total_levels: int,
    *,
    storage_chunk_levels: int | None = None,
    baseline_rss_bytes: int | None = None,
    current_rss_bytes: int | None = None,
    available_bytes: int | None = None,
    budget_bytes: int,
    per_level_bytes: int,
    prefetch_buffers: int = 1,
    allow_grow: bool = False,
    num_workers: int | None = None,
    extra_private_bytes: int = 0,
    shared_mmap_bytes: int = 0,
    mem_info_override: Mapping[str, Any] | None = None,
    policy: Any = None,
) -> dict[str, Any]:
    """Adjust ``vertical_chunk_levels`` between chunks under live RSS pressure."""
    _, policy_dict = resolve_planner_policy_dict(policy, get_active_resource_budget())
    if (
        current_rss_bytes is None
        or available_bytes is None
        or baseline_rss_bytes is None
    ):
        probe = (
            dict(mem_info_override)
            if mem_info_override is not None
            else dict(_native_sym("probe_system_memory")())
        )
        if current_rss_bytes is None:
            current_rss_bytes = int(probe["process_rss_bytes"])
        if available_bytes is None:
            available_bytes = int(probe["available_bytes"])
        if baseline_rss_bytes is None:
            baseline_rss_bytes = int(current_rss_bytes)
    raw = _native_sym("adjust_vertical_chunk_levels")(
        int(current_chunk_levels),
        int(total_levels),
        int(storage_chunk_levels) if storage_chunk_levels is not None else None,
        int(baseline_rss_bytes),
        int(current_rss_bytes),
        int(available_bytes),
        int(budget_bytes),
        max(1, int(per_level_bytes)),
        max(1, int(prefetch_buffers)),
        bool(allow_grow),
        int(num_workers) if num_workers is not None else None,
        max(0, int(extra_private_bytes)),
        max(0, int(shared_mmap_bytes)),
        policy=policy_dict,
    )
    return {
        "next_chunk_levels": int(raw["next_chunk_levels"]),
        "action": str(raw["action"]),
        "rss_delta_bytes": int(raw["rss_delta_bytes"]),
        "effective_budget_bytes": int(raw["effective_budget_bytes"]),
    }


@dataclass
class AdaptiveVerticalChunker:
    """Closed-loop vertical chunk stepper sampling memory pressure between chunks."""

    total_levels: int
    per_level_bytes: int
    initial_chunk_levels: int
    budget_bytes: int
    direction: str = "top_down"
    storage_chunk_levels: int | None = None
    prefetch_buffers: int = 1
    allow_grow: bool = False
    num_workers: int = 1
    extra_private_bytes: int = 0
    shared_mmap_bytes: int = 0
    baseline_rss_bytes: int = 0
    probe_fn: Callable[[], Mapping[str, Any]] | None = None
    policy: Any = None
    rayon_threads_per_worker: int | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    chunk_levels: int = field(init=False)

    def __post_init__(self) -> None:
        if self.total_levels <= 0:
            raise ValueError("total_levels must be positive")
        if self.per_level_bytes <= 0:
            raise ValueError("per_level_bytes must be positive")
        if self.initial_chunk_levels <= 0:
            raise ValueError("initial_chunk_levels must be positive")
        if self.direction not in {"top_down", "bottom_up"}:
            raise ValueError(
                f"direction must be 'top_down' or 'bottom_up', got {self.direction!r}"
            )
        if self.storage_chunk_levels is not None and self.storage_chunk_levels <= 0:
            raise ValueError("storage_chunk_levels must be positive")
        if self.prefetch_buffers <= 0:
            raise ValueError("prefetch_buffers must be positive")
        if self.rayon_threads_per_worker is not None and (
            isinstance(self.rayon_threads_per_worker, bool)
            or int(self.rayon_threads_per_worker) <= 0
        ):
            raise ValueError("rayon_threads_per_worker must be positive")
        self.chunk_levels = min(int(self.initial_chunk_levels), int(self.total_levels))

    @classmethod
    def from_accumulator(
        cls,
        accumulator: Any,
        *,
        direction: str = "top_down",
        storage_chunk_levels: int | None = None,
        prefetch_buffers: int | None = None,
        allow_grow: bool = False,
        shared_mmap_bytes: int | None = None,
        extra_private_bytes: int | None = None,
        max_mem: int | float | str | None = "auto",
        clamp_low_ram: bool | None = None,
        mem_info_override: Mapping[str, Any] | None = None,
        probe_fn: Callable[[], Mapping[str, Any]] | None = None,
        policy: Any = None,
    ) -> AdaptiveVerticalChunker:
        """Construct an :class:`AdaptiveVerticalChunker` directly from an accumulator."""
        budget = get_active_resource_budget()
        eff_extra = _validate_non_negative_int(
            resolve_budget_value(extra_private_bytes, budget, "extra_private_bytes", 0),
            "extra_private_bytes",
        )
        eff_shared = _validate_non_negative_int(
            resolve_budget_value(shared_mmap_bytes, budget, "shared_mmap_bytes", 0),
            "shared_mmap_bytes",
        )
        eff_prefetch = _parse_positive_int(
            resolve_budget_value(prefetch_buffers, budget, "prefetch_buffers", 1),
            "prefetch_buffers",
        )
        eff_sc = resolve_budget_value(
            storage_chunk_levels, budget, "storage_chunk_levels"
        )
        eff_policy = coerce_planner_policy(
            resolve_budget_value(policy, budget, "policy")
        )
        est = unwrap_memory_estimate(accumulator.estimate_memory_bytes(1))
        total_extra = eff_extra + est["state_bytes"] + est["tile_scratch_bytes"]
        plan = plan_vertical_chunk_levels(
            accumulator,
            extra_private_bytes=extra_private_bytes,
            shared_mmap_bytes=shared_mmap_bytes,
            storage_chunk_levels=eff_sc,
            prefetch_buffers=eff_prefetch,
            max_mem=max_mem,
            clamp_low_ram=clamp_low_ram,
            mem_info_override=mem_info_override,
            policy=eff_policy,
            _memory_estimate=est,
        )
        baseline_rss = (
            int(mem_info_override["process_rss_bytes"])
            if mem_info_override is not None
            and "process_rss_bytes" in mem_info_override
            else int(_native_sym("probe_system_memory")()["process_rss_bytes"])
        )
        init_levels = (
            int(plan.vertical_chunk_levels)
            if getattr(plan, "vertical_chunk_levels", None) is not None
            else (
                int(budget.vertical_chunk_levels)
                if budget is not None and budget.vertical_chunk_levels is not None
                else int(est["nlev"])
            )
        )
        raw_threads = getattr(plan, "rayon_threads_per_worker", None)
        eff_threads = (
            int(raw_threads)
            if raw_threads is not None
            and not isinstance(raw_threads, bool)
            and int(raw_threads) > 0
            else None
        )
        return cls(
            total_levels=est["nlev"],
            per_level_bytes=max(1, est["per_level_input_bytes"]),
            initial_chunk_levels=max(1, init_levels),
            budget_bytes=max(1, int(plan.per_worker_budget_bytes)),
            direction=direction,
            storage_chunk_levels=eff_sc,
            prefetch_buffers=max(1, eff_prefetch),
            allow_grow=allow_grow,
            num_workers=max(1, int(plan.num_workers)),
            extra_private_bytes=total_extra,
            shared_mmap_bytes=eff_shared,
            baseline_rss_bytes=baseline_rss,
            probe_fn=probe_fn,
            policy=eff_policy,
            rayon_threads_per_worker=eff_threads,
        )

    def _sample(self) -> Mapping[str, Any]:
        if self.probe_fn is not None:
            return self.probe_fn()
        return dict(_native_sym("probe_system_memory")())

    def adapt(self, mem_info: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Re-evaluate ``chunk_levels`` against live or provided memory telemetry."""
        probe = mem_info if mem_info is not None else self._sample()
        adj = adjust_vertical_chunk_levels(
            self.chunk_levels,
            self.total_levels,
            storage_chunk_levels=self.storage_chunk_levels,
            baseline_rss_bytes=self.baseline_rss_bytes,
            current_rss_bytes=int(probe["process_rss_bytes"]),
            available_bytes=int(probe["available_bytes"]),
            budget_bytes=self.budget_bytes,
            per_level_bytes=self.per_level_bytes,
            prefetch_buffers=self.prefetch_buffers,
            allow_grow=self.allow_grow,
            num_workers=self.num_workers,
            extra_private_bytes=self.extra_private_bytes,
            shared_mmap_bytes=self.shared_mmap_bytes,
            policy=self.policy,
        )
        if adj["next_chunk_levels"] != self.chunk_levels or adj["action"] != "hold":
            self.history.append({"prev_chunk_levels": self.chunk_levels, **adj})
        self.chunk_levels = max(1, int(adj["next_chunk_levels"]))
        return adj

    def __iter__(self) -> Iterator[tuple[int, int]]:
        ctx = (
            scoped_threads(self.rayon_threads_per_worker)
            if active_num_threads() is None
            and self.rayon_threads_per_worker is not None
            else nullcontext()
        )
        with ctx:
            if self.direction == "top_down":
                pos = 0
                while pos < self.total_levels:
                    step = min(self.chunk_levels, self.total_levels - pos)
                    k_start, k_stop = pos, pos + step
                    yield (k_start, k_stop)
                    pos = k_stop
                    if pos < self.total_levels:
                        self.adapt()
            else:
                rem = self.total_levels
                while rem > 0:
                    step = min(self.chunk_levels, rem)
                    k_start, k_stop = rem - step, rem
                    yield (k_start, k_stop)
                    rem = k_start
                    if rem > 0:
                        self.adapt()


def plan_vertical_chunk_levels(
    accumulator: Any,
    *,
    task_count: int | None = None,
    per_worker_base_bytes: int = 0,
    extra_private_bytes: int | None = None,
    max_workers: int | None = None,
    threads_per_worker: int | None = None,
    max_mem: int | float | str | None = "auto",
    mem_info_override: Mapping[str, Any] | None = None,
    shared_mmap_bytes: int | None = None,
    storage_chunk_levels: int | None = None,
    prefetch_buffers: int | None = None,
    prefer_physical_cores: bool | None = None,
    clamp_low_ram: bool | None = None,
    cooperative_ledger: Any = None,
    policy: Any = None,
    vertical_chunk_levels: int | None = None,
    budget: Any = None,
    _memory_estimate: Mapping[str, int] | None = None,
) -> Any:
    """Co-size ``num_workers``, ``rayon_threads_per_worker``, and ``vertical_chunk_levels``
    directly from ``accumulator.estimate_memory_bytes(1)`` via :func:`fullpos.plan_worker_pool`."""
    from ..interpolation.zarr_io import plan_worker_pool

    active_budget = get_active_resource_budget()
    eff_budget = budget if budget is not None else active_budget
    raw_extra = _validate_non_negative_int(
        resolve_budget_value(extra_private_bytes, eff_budget, "extra_private_bytes", 0),
        "extra_private_bytes",
    )
    raw_vcl = resolve_budget_value(
        vertical_chunk_levels, eff_budget, "vertical_chunk_levels"
    )
    if raw_vcl is not None:
        if (
            isinstance(raw_vcl, bool)
            or not isinstance(raw_vcl, numbers.Integral)
            or int(raw_vcl) <= 0
        ):
            raise ValueError(
                f"vertical_chunk_levels must be a positive integer, got {raw_vcl!r}"
            )
        raw_vcl = int(raw_vcl)
    eff_threads = threads_per_worker
    if eff_threads is None and (
        eff_budget is None or getattr(eff_budget, "threads_per_worker", None) is None
    ):
        eff_threads = active_num_threads()
    est = (
        unwrap_memory_estimate(_memory_estimate)
        if _memory_estimate is not None
        else unwrap_memory_estimate(accumulator.estimate_memory_bytes(1))
    )
    budget_ctx = resource_budget(budget) if budget is not None else nullcontext()
    with budget_ctx:
        plan = plan_worker_pool(
            task_count=task_count,
            per_worker_base_bytes=_validate_non_negative_int(
                per_worker_base_bytes, "per_worker_base_bytes"
            ),
            extra_private_bytes=raw_extra,
            total_levels=est["nlev"],
            per_level_bytes=max(1, est["per_level_input_bytes"]),
            max_workers=max_workers,
            threads_per_worker=eff_threads,
            max_mem=max_mem,
            mem_info_override=mem_info_override,
            shared_mmap_bytes=shared_mmap_bytes,
            storage_chunk_levels=storage_chunk_levels,
            prefetch_buffers=prefetch_buffers,
            prefer_physical_cores=prefer_physical_cores,
            clamp_low_ram=clamp_low_ram,
            cooperative_ledger=cooperative_ledger,
            state_bytes=est["state_bytes"],
            per_level_input_bytes=est["per_level_input_bytes"],
            tile_scratch_bytes=est["tile_scratch_bytes"],
            policy=policy,
        )
    if raw_vcl is not None:
        nlev = int(est["nlev"])
        clamped_vcl = min(nlev, raw_vcl) if nlev > 0 else raw_vcl
        old_vcl = (
            int(plan.vertical_chunk_levels)
            if plan.vertical_chunk_levels is not None
            else 1
        )
        chunk_unit = max(1, int(est["per_level_input_bytes"]))
        prefetch_mult = max(1, int(plan.prefetch_buffers))
        rss_delta = (
            int(plan.num_workers) * (clamped_vcl - old_vcl) * chunk_unit * prefetch_mult
        )
        new_rss = max(1, int(plan.estimated_total_rss_bytes) + rss_delta)
        plan = dc_replace(
            plan,
            vertical_chunk_levels=clamped_vcl,
            estimated_total_rss_bytes=new_rss,
        )
    return plan


__all__ = [
    "AdaptiveVerticalChunker",
    "BudgetFormulationLike",
    "ChunkSeamState",
    "HydrostaticStreamState",
    "StreamingBudgetAccumulator",
    "StreamingCapeCinAccumulator",
    "StreamingCloudBaseAccumulator",
    "StreamingColumnIntegralAccumulator",
    "StreamingConservativeRemapAccumulator",
    "StreamingFreezingLevelAccumulator",
    "StreamingMemoryEstimate",
    "StreamingOceanVerticalAccumulator",
    "StreamingPrecipitationTypeAccumulator",
    "StreamingSrhAccumulator",
    "StreamingTropopauseAccumulator",
    "StreamingVerticalInterpAccumulator",
    "StreamingWindGustAccumulator",
    "adjust_vertical_chunk_levels",
    "finalize_budget",
    "plan_vertical_chunk_levels",
]
