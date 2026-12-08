from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING, Any, overload

import numpy as np

from .._grid_utils import (
    _chunk_slices,
    _find_packed_dim,
    _horizontal_shape,
    _leading_coords,
    _move_horizontal_to_end_inv_perm as _move_horizontal_to_end,
    _native_pl,
    _packed_latitudes,
    _packed_longitudes,
    _resolve_horizontal_axes,
)
from .._resource_budget import scoped_threads
from .._xarray_compat import import_xarray, is_dask_array, is_dataarray, is_dataset
from ..errors import FullposBackendError
from ..grids import (
    GaussianGrid,
    gaussian_latitudes,
    parse_grid,
    regular_longitudes,
)
from ..interpolation import DEFAULT_CHUNK_SIZE
from ..metadata import (
    append_history,
    format_regrid_history,
    preserve_source_grid_attrs,
    resolve_source_grid,
)
from ..native import add_native_runtime_dir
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
    if isinstance(grid, GaussianGrid):
        return grid
    parsed = parse_grid(grid)
    if not isinstance(parsed, GaussianGrid):
        raise ValueError(f"spectral filter requires a Gaussian grid, got {parsed!r}")
    return parsed


def _default_ntrunc(grid: GaussianGrid, ntrunc: int | None) -> int:
    from ..spectral import _default_fit_ntrunc

    return _default_fit_ntrunc(grid, ntrunc)


def _normalize_missing_policy(missing_policy: str) -> str:
    policy = str(missing_policy).lower()
    if policy not in {"error", "ignore"}:
        raise ValueError("missing_policy must be 'error' or 'ignore'")
    return policy


def _has_nonfinite(arr: np.ndarray) -> bool:
    if arr.size == 0 or np.issubdtype(arr.dtype, np.integer) or arr.dtype == np.bool_:
        return False
    if arr.flags.c_contiguous or arr.flags.f_contiguous:
        flat = arr.ravel(order="K")
        n = flat.size
        tile = 65536
        for start in range(0, n, tile):
            if not bool(np.isfinite(flat[start : start + tile]).all()):
                return True
        return False
    if np.issubdtype(arr.dtype, np.floating):
        return not (math.isfinite(float(arr.min())) and math.isfinite(float(arr.max())))
    return not bool(np.isfinite(arr).all())


def _validate_grid_batch(
    values: np.ndarray,
    grid: GaussianGrid,
    *,
    missing_policy: str,
) -> None:
    arr = np.asarray(values)
    if arr.ndim != 2:
        raise ValueError("batch values must have shape (nfield, npoints)")
    if arr.shape[0] == 0:
        raise ValueError("cannot filter an empty field batch")
    if arr.shape[1] != grid.size:
        raise ValueError(f"batch fields have {arr.shape[1]} points, expected {grid.size}")
    policy = _normalize_missing_policy(missing_policy)
    if policy == "error" and _has_nonfinite(arr):
        missing_count = int(arr.size - np.isfinite(arr).sum())
        raise ValueError(
            "spectral filtering requires finite input; "
            f"found {missing_count} non-finite value(s) out of {arr.size}. "
            "Pass missing_policy='ignore' only to preserve NaN-propagating behavior."
        )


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


def _fused_diagonal_chunks(
    flat: np.ndarray,
    *,
    grid: GaussianGrid,
    ntrunc: int,
    weights: np.ndarray | None,
    chunk_size: int | None,
    missing_policy: str,
) -> np.ndarray:
    """Run fused Rust `spectral_filter_fused` over a `(nfield, npoints)` batch in bounded chunks."""
    _validate_grid_batch(flat, grid, missing_policy=missing_policy)
    backend = _import_native_filter_backend()
    pl = _native_pl(grid)
    arr = np.asarray(flat)
    work_dtype = np.float32 if arr.dtype == np.float32 else np.float64

    per_field_weights = weights is not None and weights.ndim == 2 and weights.shape[0] > 1
    if weights is not None:
        weights_c = np.ascontiguousarray(weights, dtype=np.float64)
    else:
        weights_c = None

    slices = list(_chunk_slices(arr.shape[0], chunk_size))
    if len(slices) == 1:
        start, stop = slices[0]
        chunk_in = np.ascontiguousarray(arr[start:stop], dtype=work_dtype)
        chunk_w = weights_c[start:stop] if (weights_c is not None and per_field_weights) else weights_c
        try:
            out_chunk = backend.spectral_filter_fused(chunk_in, pl, int(ntrunc), chunk_w)
        except Exception as exc:
            raise FullposBackendError(
                "native FULLPOS/ECTRANS backend failed during fused spectral filtering"
            ) from exc
        return np.asarray(out_chunk, dtype=work_dtype)

    out = np.empty((arr.shape[0], arr.shape[1]), dtype=work_dtype)
    for start, stop in slices:
        chunk_in = np.ascontiguousarray(arr[start:stop], dtype=work_dtype)
        chunk_w = weights_c[start:stop] if (weights_c is not None and per_field_weights) else weights_c
        try:
            out_chunk = backend.spectral_filter_fused(chunk_in, pl, int(ntrunc), chunk_w)
        except Exception as exc:
            raise FullposBackendError(
                "native FULLPOS/ECTRANS backend failed during fused spectral filtering"
            ) from exc
        out[start:stop] = np.asarray(out_chunk, dtype=work_dtype)
    return out


def _dask_resolve_axes(ndim: int, shape: tuple[int, ...], expected_shape: tuple[int, ...], axis: int | tuple[int, ...]) -> tuple[int, ...]:
    axes: tuple[int, ...]
    if isinstance(axis, int):
        if len(expected_shape) == 1:
            axes = (axis % ndim,)
        elif len(expected_shape) == 2 and axis == -1 and ndim >= 2 and shape[-2:] == expected_shape:
            axes = (ndim - 2, ndim - 1)
        else:
            axes = _resolve_horizontal_axes(np.empty(shape, dtype=np.uint8), expected_shape, axis)
    else:
        axes = tuple(int(a) % ndim for a in axis)
    if len(set(axes)) != len(axes) or tuple(shape[a] for a in axes) != expected_shape:
        raise ValueError(f"horizontal axes {axes} on shape {shape} do not match expected {expected_shape}")
    return axes


def _dask_map_tail(
    darr: Any,
    *,
    n_tail: int,
    block_fn: Any,
    out_dtype: np.dtype,
) -> Any:
    import dask.array as dask_da

    rechunk_spec = {i: -1 for i in range(darr.ndim - n_tail, darr.ndim)}
    d_in = darr.rechunk(rechunk_spec) if n_tail > 0 else darr
    return dask_da.map_blocks(
        block_fn,
        d_in,
        chunks=d_in.chunks,
        dtype=out_dtype,
        meta=np.empty((), dtype=out_dtype),
    )


def _dask_map_horizontal(
    darr: Any,
    expected_shape: tuple[int, ...],
    axis: int | tuple[int, ...],
    block_fn: Any,
) -> Any:
    import dask.array as dask_da

    h_axes = _dask_resolve_axes(darr.ndim, darr.shape, expected_shape, axis)
    n_h = len(expected_shape)
    other_axes = tuple(i for i in range(darr.ndim) if i not in h_axes)
    perm = other_axes + h_axes
    moved = darr if perm == tuple(range(darr.ndim)) else dask_da.transpose(darr, perm)
    out_dtype = np.dtype(np.float32) if moved.dtype == np.float32 else np.dtype(np.float64)
    mapped = _dask_map_tail(moved, n_tail=n_h, block_fn=block_fn, out_dtype=out_dtype)
    if perm == tuple(range(darr.ndim)):
        return mapped
    inv_perm = tuple(int(v) for v in np.argsort(perm))
    return dask_da.transpose(mapped, inv_perm)


def _filter_data_array_fused(
    obj: xr.DataArray,
    *,
    grid: GaussianGrid,
    ntrunc: int,
    weights: np.ndarray | None,
    chunk_size: int | None,
    missing_policy: str,
    keep_attrs: bool,
    history_method: str = "linear",
    num_threads: int | None = None,
) -> xr.DataArray:
    if grid.is_reduced:
        horizontal_dims: tuple[str, ...] = (_find_packed_dim(obj, grid),)
        leading_dims = [str(dim) for dim in obj.dims if dim != horizontal_dims[0]]
    else:
        if "latitude" not in obj.dims or "longitude" not in obj.dims:
            raise ValueError("regular Gaussian input must have latitude and longitude dims")
        horizontal_dims = ("latitude", "longitude")
        leading_dims = [str(dim) for dim in obj.dims if dim not in {"latitude", "longitude"}]

    target_dims = (*leading_dims, *horizontal_dims)
    transposed = obj if obj.dims == target_dims else obj.transpose(*target_dims)
    leading_shape = transposed.shape[: len(leading_dims)]
    h_shape = _horizontal_shape(grid)

    if is_dask_array(transposed.data):
        out_dtype = np.dtype(np.float32) if transposed.dtype == np.float32 else np.dtype(np.float64)

        def _fused_block(blk: np.ndarray) -> np.ndarray:
            arr_b = np.asarray(blk)
            lead_b = arr_b.shape[: len(leading_dims)]
            flat_b = arr_b.reshape((-1, grid.size))
            with scoped_threads(num_threads):
                batched_b = _fused_diagonal_chunks(
                    flat_b,
                    grid=grid,
                    ntrunc=ntrunc,
                    weights=weights,
                    chunk_size=chunk_size,
                    missing_policy=missing_policy,
                )
            return batched_b.reshape(lead_b + h_shape)

        stacked: Any = _dask_map_tail(
            transposed.data,
            n_tail=len(horizontal_dims),
            block_fn=_fused_block,
            out_dtype=out_dtype,
        )
    else:
        flat = np.asarray(transposed.values).reshape((-1, grid.size))
        with scoped_threads(num_threads):
            batched = _fused_diagonal_chunks(
                flat,
                grid=grid,
                ntrunc=ntrunc,
                weights=weights,
                chunk_size=chunk_size,
                missing_policy=missing_policy,
            )
        stacked = batched.reshape(leading_shape + h_shape)

    coords = _leading_coords(obj, leading_dims, drop_grid_mapping=not keep_attrs)
    if grid.is_reduced:
        out_dims = tuple(leading_dims) + ("values",)
        coords["values"] = np.arange(grid.size)
        coords["latitude"] = ("values", _packed_latitudes(grid))
        coords["longitude"] = ("values", _packed_longitudes(grid))
    else:
        out_dims = tuple(leading_dims) + ("latitude", "longitude")
        coords["latitude"] = gaussian_latitudes(grid.nlat)
        coords["longitude"] = regular_longitudes(grid.work_nlon)

    if keep_attrs:
        attrs = dict(obj.attrs)
        attrs = preserve_source_grid_attrs(attrs, grid)
        attrs["GRIB_N"] = grid.n
        attrs["GRIB_gridType"] = "reduced_gg" if grid.is_reduced else "regular_gg"
        attrs["GRIB_numberOfPoints"] = grid.size
        if grid.is_reduced:
            attrs["GRIB_pl"] = np.asarray(grid.pl, dtype=np.int64)
        else:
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


@overload
def spectral_filter(
    obj: xr.DataArray,
    *,
    grid: str | GaussianGrid | None = None,
    ntrunc: int,
    variables: Any = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | None = DEFAULT_CHUNK_SIZE,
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
    chunk_size: int | None = DEFAULT_CHUNK_SIZE,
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
    chunk_size: int | None = DEFAULT_CHUNK_SIZE,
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
    chunk_size=DEFAULT_CHUNK_SIZE,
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
        xr = import_xarray()
        selected = list(obj.data_vars) if variables is None else [str(v) for v in variables]
        missing = [name for name in selected if name not in obj.data_vars]
        if missing:
            raise KeyError(f"variables not found in dataset: {missing}")
        out = xr.Dataset(attrs=dict(obj.attrs) if keep_attrs else {})
        for name, data_array in obj.data_vars.items():
            if name not in selected:
                da_keep = data_array if keep_attrs else data_array.copy(deep=False)
                if not keep_attrs:
                    da_keep.attrs = {}
                out[name] = da_keep
                continue
            try:
                resolved_grid = _ensure_grid(resolve_source_grid(data_array, grid))
                resolved_ntrunc = _default_ntrunc(resolved_grid, ntrunc)
                out[name] = _filter_data_array_fused(
                    data_array,
                    grid=resolved_grid,
                    ntrunc=resolved_ntrunc,
                    weights=None,
                    chunk_size=chunk_size,
                    missing_policy=missing_policy,
                    keep_attrs=keep_attrs,
                    num_threads=num_threads,
                )
            except ValueError:
                if variables is None and skip_non_horizontal:
                    da_skip = data_array if keep_attrs else data_array.copy(deep=False)
                    if not keep_attrs:
                        da_skip.attrs = {}
                    out[name] = da_skip
                    continue
                raise
        if keep_attrs:
            out.attrs = append_history(
                out.attrs,
                format_regrid_history(
                    source_grid=grid or "inferred",
                    target_grid=grid or "inferred",
                    method="spectral_filter",
                    ntrunc=ntrunc,
                    chunk_size=chunk_size,
                    variables=selected,
                ),
            )
        return out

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


def spectral_filter_fused(
    values,
    *,
    grid,
    ntrunc: int | None = None,
    weights=None,
    filter_kind: str | SpectralFilter | np.ndarray = "truncation",
    cutoff: int | None = None,
    axis=-1,
    chunk_size=DEFAULT_CHUNK_SIZE,
    missing_policy="error",
    selectivity: float = 1.0,
    low_pass_exponent: float = 1.0,
    gaussian_exponent: float = 1.0,
    num_threads: int | None = None,
) -> np.ndarray:
    """Execute a fused single-pass diagonal spectral filter directly on grid values.

    Performs ``FTDIR -> LEDIR -> diagonal spectral weighting -> LEINV -> FTINV``
    inside Rust in bounded chunks with zero intermediate full-3D spectral array
    returned to Python. Preserves ``float32`` / ``float64`` precision.
    """
    source_grid = _ensure_grid(grid)
    if weights is not None:
        w_arr = np.ascontiguousarray(weights, dtype=np.float64)
        if w_arr.ndim not in {1, 2} or w_arr.shape[-1] == 0:
            raise ValueError("weights must be a 1D (ntrunc + 1,) or 2D (nfield, ntrunc + 1) array")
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
        profile_arr: np.ndarray | None = w_arr
    elif isinstance(filter_kind, SpectralFilter):
        resolved_ntrunc = (
            _default_ntrunc(source_grid, filter_kind.ntrunc)
            if ntrunc is None
            else _default_ntrunc(source_grid, ntrunc)
        )
        profile_arr = _build_diagonal_profile(resolved_ntrunc, filter_kind=filter_kind)
    else:
        resolved_ntrunc = _default_ntrunc(source_grid, ntrunc)
        profile_arr = _build_diagonal_profile(
            resolved_ntrunc,
            filter_kind=filter_kind,
            cutoff=cutoff,
            selectivity=selectivity,
            low_pass_exponent=low_pass_exponent,
            gaussian_exponent=gaussian_exponent,
        )

    expected_shape = _horizontal_shape(source_grid)
    if is_dask_array(values):
        def _fused_np_block(blk: np.ndarray) -> np.ndarray:
            b_arr = np.asarray(blk)
            lead_b = b_arr.shape[: b_arr.ndim - len(expected_shape)]
            with scoped_threads(num_threads):
                out_b = _fused_diagonal_chunks(
                    b_arr.reshape((-1, source_grid.size)),
                    grid=source_grid,
                    ntrunc=resolved_ntrunc,
                    weights=profile_arr,
                    chunk_size=chunk_size,
                    missing_policy=missing_policy,
                )
            return out_b.reshape(lead_b + expected_shape)

        return _dask_map_horizontal(values, expected_shape, axis, _fused_np_block)

    arr = np.asarray(values)
    moved, leading_shape, inv_perm = _move_horizontal_to_end(arr, expected_shape, axis)
    flat = moved.reshape((-1, source_grid.size))

    with scoped_threads(num_threads):
        out_flat = _fused_diagonal_chunks(
            flat,
            grid=source_grid,
            ntrunc=resolved_ntrunc,
            weights=profile_arr,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
        )
    result = out_flat.reshape(leading_shape + expected_shape)
    if inv_perm is not None:
        result = np.transpose(result, inv_perm)
    return result


def generic_spectral_filter(
    values,
    *,
    grid,
    filter_kind: str | SpectralFilter | np.ndarray = "gaussian",
    ntrunc: int | None = None,
    cutoff: int | None = None,
    axis=-1,
    chunk_size=DEFAULT_CHUNK_SIZE,
    missing_policy="error",
    selectivity: float = 1.0,
    low_pass_exponent: float = 1.0,
    gaussian_exponent: float = 1.0,
    num_threads: int | None = None,
) -> np.ndarray:
    """Apply a FULLPOS-style diagonal spectral filter profile to grid values.

    Uses the single-pass fused Pure-Rust ``spectral_filter_fused`` kernel
    (zero intermediate full-3D spectral array). ``filter_kind`` may be
    ``"gaussian"``, ``"low_pass"``, ``"truncation"``, a prebuilt
    :class:`fullpos.filters.SpectralFilter`, or an explicit 1D profile array.
    """
    return spectral_filter_fused(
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
        num_threads=num_threads,
    )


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
    chunk_size: int | None = DEFAULT_CHUNK_SIZE,
    missing_policy: str = "error",
    keep_attrs: bool = True,
    num_threads: int | None = None,
) -> xr.DataArray: ...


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
    chunk_size: int | None = DEFAULT_CHUNK_SIZE,
    missing_policy: str = "error",
    keep_attrs: bool = True,
    num_threads: int | None = None,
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
    chunk_size=DEFAULT_CHUNK_SIZE,
    missing_policy: str = "error",
    keep_attrs: bool = True,
    num_threads: int | None = None,
):
    """Apply per-level diagonal spectral filters across a multi-level field in ONE fused Rust pass.

    Provide exactly one of:
    - ``profiles``: 2D array of shape ``(nlevels, ntrunc + 1)``
    - ``cutoffs``: sequence of length ``nlevels`` (entries may be ``int`` or ``None`` for no damping)
    - ``filters``: sequence of length ``nlevels`` of :class:`SpectralFilter` or 1D profile arrays

    Supports both NumPy arrays (with arbitrary outer leading dimensions such as
    ``(time, level, lat, lon)``) and ``xarray.DataArray`` objects.
    """
    provided = sum(x is not None for x in (profiles, cutoffs, filters))
    if provided != 1:
        raise ValueError("provide exactly one of profiles, cutoffs, or filters")

    if is_dataarray(values):
        resolved_grid = _ensure_grid(resolve_source_grid(values, grid))
        if resolved_grid.is_reduced:
            horizontal_dims: tuple[str, ...] = (_find_packed_dim(values, resolved_grid),)
        else:
            if "latitude" not in values.dims or "longitude" not in values.dims:
                raise ValueError("regular Gaussian input must have latitude and longitude dims")
            horizontal_dims = ("latitude", "longitude")
        if isinstance(level_axis, str):
            if level_axis not in values.dims:
                raise ValueError(f"level_axis {level_axis!r} not found in dims {values.dims}")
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

        other_dims = [d for d in values.dims if d != level_dim and d not in horizontal_dims]
        target_dims = (*other_dims, level_dim, *horizontal_dims)
        transposed = values if values.dims == target_dims else values.transpose(*target_dims)
        lvl_pos = len(other_dims)
        horiz_axis: int | tuple[int, ...] = (
            -1 if resolved_grid.is_reduced else (-2, -1)
        )
        filtered = level_specific_spectral_filter(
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

    if grid is None:
        raise ValueError("grid is required when filtering NumPy arrays")
    source_grid = _ensure_grid(grid)
    expected_shape = _horizontal_shape(source_grid)
    is_dask = is_dask_array(values)
    h_axes = _dask_resolve_axes(values.ndim, values.shape, expected_shape, axis) if is_dask else _resolve_horizontal_axes(np.asarray(values), expected_shape, axis)

    if isinstance(level_axis, str):
        raise ValueError("string level_axis is only supported for xarray.DataArray inputs")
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
            raise ValueError(f"filters must have length {nlevels}, got {len(filt_list)}")
        first = filt_list[0]
        inferred = first.ntrunc if isinstance(first, SpectralFilter) else np.asarray(first).size - 1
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
            raise ValueError(f"cutoffs must have length {nlevels}, got {len(cutoff_list)}")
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
                    np.ones(resolved_ntrunc + 1, dtype=np.float64) if prof is None else prof
                )
        prof_2d = np.ascontiguousarray(np.stack(rows, axis=0), dtype=np.float64)

    other_axes = tuple(i for i in range(values.ndim) if i != lvl_ax and i not in h_axes)
    perm = other_axes + (lvl_ax,) + h_axes

    if is_dask:
        import dask.array as dask_da

        moved_d = values if perm == tuple(range(values.ndim)) else dask_da.transpose(values, perm)
        out_dtype = np.dtype(np.float32) if moved_d.dtype == np.float32 else np.dtype(np.float64)
        n_tail = 1 + len(expected_shape)

        def _lvl_block(blk: np.ndarray) -> np.ndarray:
            arr_b = np.asarray(blk)
            lead_b = arr_b.shape[: arr_b.ndim - n_tail]
            n_out_b = int(np.prod(lead_b, dtype=np.int64)) if lead_b else 1
            lvl_b = arr_b.shape[len(lead_b)]
            with scoped_threads(num_threads):
                if n_out_b == 1:
                    out_flat_b = _fused_diagonal_chunks(
                        arr_b.reshape((lvl_b, source_grid.size)),
                        grid=source_grid,
                        ntrunc=resolved_ntrunc,
                        weights=prof_2d,
                        chunk_size=chunk_size,
                        missing_policy=missing_policy,
                    )
                    return out_flat_b.reshape(lead_b + (lvl_b,) + expected_shape)
                reshaped_b = arr_b.reshape((n_out_b, lvl_b, source_grid.size))
                out_buf_b = np.empty_like(reshaped_b, dtype=out_dtype)
                for outer_idx in range(n_out_b):
                    out_buf_b[outer_idx] = _fused_diagonal_chunks(
                        reshaped_b[outer_idx],
                        grid=source_grid,
                        ntrunc=resolved_ntrunc,
                        weights=prof_2d,
                        chunk_size=chunk_size,
                        missing_policy=missing_policy,
                    )
                return out_buf_b.reshape(lead_b + (lvl_b,) + expected_shape)

        mapped = _dask_map_tail(moved_d, n_tail=n_tail, block_fn=_lvl_block, out_dtype=out_dtype)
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
    n_outer = int(np.prod(outer_shape, dtype=np.int64)) if outer_shape else 1
    work_dtype = np.float32 if moved.dtype == np.float32 else np.float64

    with scoped_threads(num_threads):
        if n_outer == 1:
            flat = moved.reshape((nlevels, source_grid.size))
            out_flat = _fused_diagonal_chunks(
                flat,
                grid=source_grid,
                ntrunc=resolved_ntrunc,
                weights=prof_2d,
                chunk_size=chunk_size,
                missing_policy=missing_policy,
            )
            result = out_flat.reshape(outer_shape + (nlevels,) + expected_shape)
        else:
            # Process each outer batch slice with the shared `(nlevels, ntrunc + 1)` profile table
            # so we never replicate `prof_2d` across outer dimensions.
            reshaped = moved.reshape((n_outer, nlevels, source_grid.size))
            out_buf = np.empty_like(reshaped, dtype=work_dtype)
            for outer_idx in range(n_outer):
                out_buf[outer_idx] = _fused_diagonal_chunks(
                    reshaped[outer_idx],
                    grid=source_grid,
                    ntrunc=resolved_ntrunc,
                    weights=prof_2d,
                    chunk_size=chunk_size,
                    missing_policy=missing_policy,
                )
            result = out_buf.reshape(outer_shape + (nlevels,) + expected_shape)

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
        num_threads: int | None = None,
    ) -> np.ndarray:
        """Apply this stretched filter matrix directly to ECTRANS spectral coefficients."""
        return apply_stretched_filter(coefficients, self, axis=axis, num_threads=num_threads)

    def apply(
        self,
        values,
        *,
        grid,
        axis=-1,
        chunk_size=DEFAULT_CHUNK_SIZE,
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
) -> StretchedSpectralFilter:
    """Construct an authentic OpenIFS ``CPFPFILTER`` stretched-geometry filter matrix.

    Uses Schmidt conformal latitude stretching (``RSTRET >= 1.0``), ``SUGAW``
    Gaussian quadrature, Belousov Legendre polynomials on both hemispheres, and
    ``faer`` DGEMM with a process-wide bounded LRU cache.
    """
    backend = _import_native_filter_backend()
    kind_str = "custom"
    profile_arg = profile
    if isinstance(filter_kind, SpectralFilter):
        profile_arg = np.ascontiguousarray(filter_kind.profile, dtype=np.float64)
        kind_str = filter_kind.kind
    else:
        kind_str = str(filter_kind)

    raw = backend.build_stretched_filter_matrix(
        int(nsmax),
        float(rstret),
        profile=None if profile_arg is None else np.ascontiguousarray(profile_arg, dtype=np.float64),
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
    chunk_size=DEFAULT_CHUNK_SIZE,
    missing_policy: str = "error",
    num_threads: int | None = None,
) -> np.ndarray:
    """Apply a Schmidt-stretched spectral filter in spectral space or fused grid space.

    - When ``grid is None``: ``values`` is interpreted as ECTRANS spectral
      coefficients along ``axis`` and multiplied per zonal wavenumber via ``SPOS``.
    - When ``grid`` is provided: executes fused single-pass ``grid -> F^(m) -> grid``
      inside Rust with bounded Fourier scratch and zero full-3D spectral allocation.
    """
    backend = _import_native_filter_backend()

    if grid is None:
        # Spectral-space application (`SPOS`).
        if values.ndim == 0:
            raise ValueError("coefficients must have at least one dimension")
        coeff_axis = int(axis)
        if coeff_axis < 0:
            coeff_axis += values.ndim
        if coeff_axis < 0 or coeff_axis >= values.ndim:
            raise ValueError("axis is out of bounds")
        nspec2 = values.shape[coeff_axis]
        inferred_nsmax = infer_ntrunc_from_nspec2(nspec2)

        if filter_matrix is None:
            if rstret is None:
                raise ValueError("filter_matrix or rstret must be provided")
            resolved_nsmax = inferred_nsmax if nsmax is None else int(nsmax)
            with scoped_threads(num_threads):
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
                )
            packed = filt.packed_matrix
            mat_nsmax = filt.nsmax
        elif isinstance(filter_matrix, StretchedSpectralFilter):
            packed = filter_matrix.packed_matrix
            mat_nsmax = filter_matrix.nsmax
        elif isinstance(filter_matrix, dict):
            packed = np.ascontiguousarray(filter_matrix["packed_matrix"], dtype=np.float64)
            mat_nsmax = int(filter_matrix["nsmax"])
        else:
            raise TypeError("filter_matrix must be a StretchedSpectralFilter or dict")

        if mat_nsmax != inferred_nsmax:
            raise ValueError(
                f"stretched filter is T{mat_nsmax}, but coefficients are T{inferred_nsmax}"
            )

        if is_dask_array(values):
            import dask.array as dask_da

            moved_d = values if coeff_axis == values.ndim - 1 else dask_da.moveaxis(values, coeff_axis, -1)
            work_dtype = np.dtype(np.float32) if moved_d.dtype == np.float32 else np.dtype(np.float64)

            def _spec_block(blk: np.ndarray) -> np.ndarray:
                b_arr = np.asarray(blk)
                lead_b = b_arr.shape[:-1]
                flat_b = np.ascontiguousarray(b_arr, dtype=work_dtype).reshape((-1, nspec2))
                with scoped_threads(num_threads):
                    out_b = np.asarray(
                        backend.apply_stretched_filter_spectral(flat_b, int(mat_nsmax), packed),
                        dtype=work_dtype,
                    )
                return out_b.reshape(lead_b + (nspec2,))

            mapped = _dask_map_tail(moved_d, n_tail=1, block_fn=_spec_block, out_dtype=work_dtype)
            return mapped if coeff_axis == values.ndim - 1 else dask_da.moveaxis(mapped, -1, coeff_axis)

        arr = np.asarray(values)
        moved = arr if coeff_axis == arr.ndim - 1 else np.moveaxis(arr, coeff_axis, -1)
        leading_shape = moved.shape[:-1]
        work_dtype = np.dtype(np.float32) if moved.dtype == np.float32 else np.dtype(np.float64)
        flat = np.ascontiguousarray(moved, dtype=work_dtype).reshape((-1, nspec2))
        with scoped_threads(num_threads):
            out_flat = np.asarray(
                backend.apply_stretched_filter_spectral(flat, int(mat_nsmax), packed),
                dtype=work_dtype,
            )
        reshaped = out_flat.reshape(leading_shape + (nspec2,))
        return reshaped if coeff_axis == arr.ndim - 1 else np.moveaxis(reshaped, -1, coeff_axis)

    # Fused grid-space application (`grid -> F^(m) -> grid`).
    source_grid = _ensure_grid(grid)
    pl = _native_pl(source_grid)
    expected_shape = _horizontal_shape(source_grid)

    def _run_grid_flat(grid_flat: np.ndarray, work_dtype: np.dtype) -> np.ndarray:
        _validate_grid_batch(grid_flat, source_grid, missing_policy=missing_policy)
        slices = list(_chunk_slices(grid_flat.shape[0], chunk_size))
        single_chunk = len(slices) == 1
        grid_out_flat: np.ndarray | None = (
            None if single_chunk else np.empty((grid_flat.shape[0], grid_flat.shape[1]), dtype=work_dtype)
        )
        if filter_matrix is not None:
            if isinstance(filter_matrix, StretchedSpectralFilter):
                packed_g = filter_matrix.packed_matrix
                mat_nsmax_g = filter_matrix.nsmax
            elif isinstance(filter_matrix, dict):
                packed_g = np.ascontiguousarray(filter_matrix["packed_matrix"], dtype=np.float64)
                mat_nsmax_g = int(filter_matrix["nsmax"])
            else:
                raise TypeError("filter_matrix must be a StretchedSpectralFilter or dict")
            resolved_nsmax_g = _default_ntrunc(source_grid, mat_nsmax_g)
            for start, stop in slices:
                chunk_in = np.ascontiguousarray(grid_flat[start:stop], dtype=work_dtype)
                out_chunk = np.asarray(
                    backend.apply_stretched_filter_grid(chunk_in, pl, int(resolved_nsmax_g), packed_g),
                    dtype=work_dtype,
                )
                if single_chunk:
                    grid_out_flat = out_chunk
                else:
                    assert grid_out_flat is not None
                    grid_out_flat[start:stop] = out_chunk
        else:
            if rstret is None:
                raise ValueError("filter_matrix or rstret must be provided")
            resolved_nsmax_g = _default_ntrunc(source_grid, nsmax)
            profile_arg = profile
            if isinstance(filter_kind, SpectralFilter):
                profile_arg = np.ascontiguousarray(filter_kind.profile, dtype=np.float64)
                kind_str = filter_kind.kind
            else:
                kind_str = str(filter_kind)
            profile_c = (
                None if profile_arg is None else np.ascontiguousarray(profile_arg, dtype=np.float64)
            )
            for start, stop in slices:
                chunk_in = np.ascontiguousarray(grid_flat[start:stop], dtype=work_dtype)
                out_chunk = np.asarray(
                    backend.stretched_filter_fused(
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
                    ),
                    dtype=work_dtype,
                )
                if single_chunk:
                    grid_out_flat = out_chunk
                else:
                    assert grid_out_flat is not None
                    grid_out_flat[start:stop] = out_chunk
        assert grid_out_flat is not None
        return grid_out_flat

    if is_dask_array(values):
        def _stretched_grid_block(blk: np.ndarray) -> np.ndarray:
            b_arr = np.asarray(blk)
            lead_b = b_arr.shape[: b_arr.ndim - len(expected_shape)]
            w_dt = np.dtype(np.float32) if b_arr.dtype == np.float32 else np.dtype(np.float64)
            with scoped_threads(num_threads):
                out_b = _run_grid_flat(b_arr.reshape((-1, source_grid.size)), w_dt)
            return out_b.reshape(lead_b + expected_shape)

        return _dask_map_horizontal(values, expected_shape, axis, _stretched_grid_block)

    arr = np.asarray(values)
    moved, leading_shape, inv_perm = _move_horizontal_to_end(arr, expected_shape, axis)
    grid_flat: np.ndarray = moved.reshape((-1, source_grid.size))
    work_dtype = np.dtype(np.float32) if grid_flat.dtype == np.float32 else np.dtype(np.float64)
    with scoped_threads(num_threads):
        grid_out_flat = _run_grid_flat(grid_flat, work_dtype)
    result = grid_out_flat.reshape(leading_shape + expected_shape)
    if inv_perm is not None:
        result = np.transpose(result, inv_perm)
    return result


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
    if arr.ndim == 0:
        raise ValueError("coefficients must have at least one dimension")
    coeff_axis = int(axis)
    if coeff_axis < 0:
        coeff_axis += arr.ndim
    if coeff_axis < 0 or coeff_axis >= arr.ndim:
        raise ValueError("axis is out of bounds")
    nspec2 = arr.shape[coeff_axis]
    resolved_ntrunc = infer_ntrunc_from_nspec2(nspec2) if ntrunc is None else int(ntrunc)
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
    flat: np.ndarray,
    *,
    grid: GaussianGrid,
    ntrunc: int,
    min_m: int,
    max_m: int,
    min_n: int,
    max_n: int,
    chunk_size: int | None,
    missing_policy: str,
) -> np.ndarray:
    """Run fused Rust ``bandpass_filter_fused`` over a ``(nfield, npoints)`` batch."""
    global _NATIVE_BANDPASS_FUSED_FN
    _validate_grid_batch(flat, grid, missing_policy=missing_policy)
    fn = _NATIVE_BANDPASS_FUSED_FN
    if fn is None:
        fn = _get_native_filter_fn("bandpass_filter_fused")
        _NATIVE_BANDPASS_FUSED_FN = fn
    pl = _native_pl(grid)
    arr = np.asarray(flat)
    work_dtype = np.float32 if arr.dtype == np.float32 else np.float64

    slices = list(_chunk_slices(arr.shape[0], chunk_size))
    if len(slices) == 1:
        start, stop = slices[0]
        chunk_view = arr[start:stop]
        chunk_in = (
            chunk_view
            if (chunk_view.dtype == work_dtype and chunk_view.flags.c_contiguous)
            else np.ascontiguousarray(chunk_view, dtype=work_dtype)
        )
        out_chunk = fn(
            chunk_in,
            pl,
            int(ntrunc),
            int(min_m),
            int(max_m),
            int(min_n),
            int(max_n),
        )
        return out_chunk if out_chunk.dtype == work_dtype else np.asarray(out_chunk, dtype=work_dtype)

    out = np.empty((arr.shape[0], arr.shape[1]), dtype=work_dtype)
    for start, stop in slices:
        chunk_view = arr[start:stop]
        chunk_in = (
            chunk_view
            if (chunk_view.dtype == work_dtype and chunk_view.flags.c_contiguous)
            else np.ascontiguousarray(chunk_view, dtype=work_dtype)
        )
        out_chunk = fn(
            chunk_in,
            pl,
            int(ntrunc),
            int(min_m),
            int(max_m),
            int(min_n),
            int(max_n),
        )
        out[start:stop] = (
            out_chunk if out_chunk.dtype == work_dtype else np.asarray(out_chunk, dtype=work_dtype)
        )
    return out


def _filter_data_array_bandpass(
    obj: xr.DataArray,
    *,
    grid: GaussianGrid,
    ntrunc: int,
    min_m: int,
    max_m: int,
    min_n: int,
    max_n: int,
    chunk_size: int | None,
    missing_policy: str,
    keep_attrs: bool,
    num_threads: int | None = None,
) -> xr.DataArray:
    if grid.is_reduced:
        horizontal_dims: tuple[str, ...] = (_find_packed_dim(obj, grid),)
        leading_dims = [str(dim) for dim in obj.dims if dim != horizontal_dims[0]]
    else:
        if "latitude" not in obj.dims or "longitude" not in obj.dims:
            raise ValueError("regular Gaussian input must have latitude and longitude dims")
        horizontal_dims = ("latitude", "longitude")
        leading_dims = [str(dim) for dim in obj.dims if dim not in {"latitude", "longitude"}]

    target_dims = (*leading_dims, *horizontal_dims)
    transposed = obj if obj.dims == target_dims else obj.transpose(*target_dims)
    leading_shape = transposed.shape[: len(leading_dims)]
    h_shape = _horizontal_shape(grid)

    if is_dask_array(transposed.data):
        out_dtype = np.dtype(np.float32) if transposed.dtype == np.float32 else np.dtype(np.float64)

        def _bp_block(blk: np.ndarray) -> np.ndarray:
            arr_b = np.asarray(blk)
            lead_b = arr_b.shape[: len(leading_dims)]
            w_dt = np.dtype(np.float32) if arr_b.dtype == np.float32 else np.dtype(np.float64)
            if not arr_b.flags.c_contiguous:
                arr_b = np.ascontiguousarray(arr_b, dtype=w_dt)
            with scoped_threads(num_threads):
                batched_b = _fused_bandpass_chunks(
                    arr_b.reshape((-1, grid.size)),
                    grid=grid,
                    ntrunc=ntrunc,
                    min_m=min_m,
                    max_m=max_m,
                    min_n=min_n,
                    max_n=max_n,
                    chunk_size=chunk_size,
                    missing_policy=missing_policy,
                )
            return batched_b.reshape(lead_b + h_shape)

        stacked: Any = _dask_map_tail(
            transposed.data,
            n_tail=len(horizontal_dims),
            block_fn=_bp_block,
            out_dtype=out_dtype,
        )
    else:
        vals = np.asarray(transposed.values)
        work_dtype = np.float32 if vals.dtype == np.float32 else np.float64
        if not vals.flags.c_contiguous:
            vals = np.ascontiguousarray(vals, dtype=work_dtype)
        flat = vals.reshape((-1, grid.size))
        with scoped_threads(num_threads):
            batched = _fused_bandpass_chunks(
                flat,
                grid=grid,
                ntrunc=ntrunc,
                min_m=min_m,
                max_m=max_m,
                min_n=min_n,
                max_n=max_n,
                chunk_size=chunk_size,
                missing_policy=missing_policy,
            )
        stacked = batched.reshape(leading_shape + h_shape)

    coords = _leading_coords(obj, leading_dims, drop_grid_mapping=not keep_attrs)
    if grid.is_reduced:
        out_dims = tuple(leading_dims) + ("values",)
        coords["values"] = np.arange(grid.size)
        coords["latitude"] = ("values", _packed_latitudes(grid))
        coords["longitude"] = ("values", _packed_longitudes(grid))
    else:
        out_dims = tuple(leading_dims) + ("latitude", "longitude")
        coords["latitude"] = gaussian_latitudes(grid.nlat)
        coords["longitude"] = regular_longitudes(grid.work_nlon)

    if keep_attrs:
        attrs = dict(obj.attrs)
        attrs = preserve_source_grid_attrs(attrs, grid)
        attrs["GRIB_N"] = grid.n
        attrs["GRIB_gridType"] = "reduced_gg" if grid.is_reduced else "regular_gg"
        attrs["GRIB_numberOfPoints"] = grid.size
        if grid.is_reduced:
            attrs["GRIB_pl"] = np.asarray(grid.pl, dtype=np.int64)
        else:
            attrs.pop("GRIB_pl", None)
        attrs = append_history(
            attrs,
            format_regrid_history(
                source_grid=grid,
                target_grid=grid,
                method="bandpass_spectral_filter",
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


@overload
def cesaro_summation_filter(
    values_or_coeffs: xr.DataArray,
    *,
    k: float = 2.0,
    tmin: int = 1,
    grid: str | GaussianGrid | None = None,
    ntrunc: int | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | None = DEFAULT_CHUNK_SIZE,
    missing_policy: str = "error",
    keep_attrs: bool = True,
    num_threads: int | None = None,
) -> xr.DataArray: ...


@overload
def cesaro_summation_filter(
    values_or_coeffs: np.ndarray[Any, Any],
    *,
    k: float = 2.0,
    tmin: int = 1,
    grid: str | GaussianGrid | None = None,
    ntrunc: int | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | None = DEFAULT_CHUNK_SIZE,
    missing_policy: str = "error",
    keep_attrs: bool = True,
    num_threads: int | None = None,
) -> np.ndarray[Any, Any]: ...


def cesaro_summation_filter(
    values_or_coeffs,
    *,
    k: float = 2.0,
    tmin: int = 1,
    grid=None,
    ntrunc: int | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | None = DEFAULT_CHUNK_SIZE,
    missing_policy: str = "error",
    keep_attrs: bool = True,
    num_threads: int | None = None,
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
        xr = import_xarray()
        attrs = dict(values_or_coeffs.attrs) if keep_attrs else {}
        if keep_attrs:
            attrs = append_history(attrs, f"fullpos cesaro_summation_filter k={k:g} tmin={tmin}")
        return xr.DataArray(
            filtered,
            dims=values_or_coeffs.dims,
            coords=values_or_coeffs.coords,
            name=values_or_coeffs.name,
            attrs=attrs,
        )

    if grid is None:
        if values_or_coeffs.ndim == 0:
            raise ValueError("coefficients must have at least one dimension")
        if isinstance(axis, tuple):
            raise ValueError("spectral axis must be an integer")
        coeff_axis = int(axis) + values_or_coeffs.ndim if int(axis) < 0 else int(axis)
        if coeff_axis < 0 or coeff_axis >= values_or_coeffs.ndim:
            raise ValueError("axis is out of bounds")
        nspec2 = values_or_coeffs.shape[coeff_axis]
        resolved_ntrunc = infer_ntrunc_from_nspec2(nspec2) if ntrunc is None else int(ntrunc)
        expected = (resolved_ntrunc + 1) * (resolved_ntrunc + 2)
        if nspec2 != expected:
            raise ValueError(
                f"coefficients have {nspec2} values, but T{resolved_ntrunc} expects {expected}"
            )
        fn = _NATIVE_CESARO_SPECTRAL_FN
        if fn is None:
            fn = _get_native_filter_fn("apply_cesaro_spectral")
            _NATIVE_CESARO_SPECTRAL_FN = fn

        if is_dask_array(values_or_coeffs):
            import dask.array as dask_da

            moved_d = (
                values_or_coeffs
                if coeff_axis == values_or_coeffs.ndim - 1
                else dask_da.moveaxis(values_or_coeffs, coeff_axis, -1)
            )
            work_dtype = np.dtype(np.float32) if moved_d.dtype == np.float32 else np.dtype(np.float64)

            def _cesaro_spec_block(blk: np.ndarray) -> np.ndarray:
                b_arr = np.asarray(blk)
                lead_b = b_arr.shape[:-1]
                flat_b = (
                    b_arr
                    if (b_arr.dtype == work_dtype and b_arr.flags.c_contiguous)
                    else np.ascontiguousarray(b_arr, dtype=work_dtype)
                ).reshape((-1, nspec2))
                with scoped_threads(num_threads):
                    out_b = fn(flat_b, int(resolved_ntrunc), float(k), int(tmin))
                return (
                    out_b if out_b.dtype == work_dtype else np.asarray(out_b, dtype=work_dtype)
                ).reshape(lead_b + (nspec2,))

            mapped = _dask_map_tail(moved_d, n_tail=1, block_fn=_cesaro_spec_block, out_dtype=work_dtype)
            return mapped if coeff_axis == values_or_coeffs.ndim - 1 else dask_da.moveaxis(mapped, -1, coeff_axis)

        arr = np.asarray(values_or_coeffs)
        work_dtype = np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)
        if coeff_axis == arr.ndim - 1 and arr.ndim <= 2:
            arr_c = (
                arr
                if (arr.dtype == work_dtype and arr.flags.c_contiguous)
                else np.ascontiguousarray(arr, dtype=work_dtype)
            )
            with scoped_threads(num_threads):
                out = fn(arr_c, int(resolved_ntrunc), float(k), int(tmin))
            return out if out.dtype == work_dtype else np.asarray(out, dtype=work_dtype)

        moved = arr if coeff_axis == arr.ndim - 1 else np.moveaxis(arr, coeff_axis, -1)
        leading_shape = moved.shape[:-1]
        flat = (
            moved
            if (moved.dtype == work_dtype and moved.flags.c_contiguous)
            else np.ascontiguousarray(moved, dtype=work_dtype)
        ).reshape((-1, nspec2))
        with scoped_threads(num_threads):
            out_flat = fn(flat, int(resolved_ntrunc), float(k), int(tmin))
        out_typed = (
            out_flat if out_flat.dtype == work_dtype else np.asarray(out_flat, dtype=work_dtype)
        ).reshape(leading_shape + (nspec2,))
        return out_typed if coeff_axis == arr.ndim - 1 else np.moveaxis(out_typed, -1, coeff_axis)

    source_grid = _ensure_grid(grid)
    resolved_ntrunc = _default_ntrunc(source_grid, ntrunc)
    profile = cesaro_filter_profile(resolved_ntrunc, k=k, tmin=tmin)
    expected_shape = _horizontal_shape(source_grid)

    if is_dask_array(values_or_coeffs):
        def _cesaro_grid_block(blk: np.ndarray) -> np.ndarray:
            b_arr = np.asarray(blk)
            lead_b = b_arr.shape[: b_arr.ndim - len(expected_shape)]
            w_dt = np.dtype(np.float32) if b_arr.dtype == np.float32 else np.dtype(np.float64)
            if not b_arr.flags.c_contiguous:
                b_arr = np.ascontiguousarray(b_arr, dtype=w_dt)
            with scoped_threads(num_threads):
                out_b = _fused_diagonal_chunks(
                    b_arr.reshape((-1, source_grid.size)),
                    grid=source_grid,
                    ntrunc=resolved_ntrunc,
                    weights=profile,
                    chunk_size=chunk_size,
                    missing_policy=missing_policy,
                )
            return out_b.reshape(lead_b + expected_shape)

        return _dask_map_horizontal(values_or_coeffs, expected_shape, axis, _cesaro_grid_block)

    arr = np.asarray(values_or_coeffs)
    moved, leading_shape, inv_perm = _move_horizontal_to_end(arr, expected_shape, axis)
    work_dtype = np.dtype(np.float32) if moved.dtype == np.float32 else np.dtype(np.float64)
    if not moved.flags.c_contiguous:
        moved = np.ascontiguousarray(moved, dtype=work_dtype)
    flat = moved.reshape((-1, source_grid.size))

    with scoped_threads(num_threads):
        out_flat = _fused_diagonal_chunks(
            flat,
            grid=source_grid,
            ntrunc=resolved_ntrunc,
            weights=profile,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
        )
    result = out_flat.reshape(leading_shape + expected_shape)
    if inv_perm is not None:
        result = np.transpose(result, inv_perm)
    return result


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
    chunk_size: int | None = DEFAULT_CHUNK_SIZE,
    missing_policy: str = "error",
    keep_attrs: bool = True,
    num_threads: int | None = None,
) -> xr.DataArray: ...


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
    chunk_size: int | None = DEFAULT_CHUNK_SIZE,
    missing_policy: str = "error",
    keep_attrs: bool = True,
    num_threads: int | None = None,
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
    chunk_size: int | None = DEFAULT_CHUNK_SIZE,
    missing_policy: str = "error",
    keep_attrs: bool = True,
    num_threads: int | None = None,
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
        xr = import_xarray()
        attrs = dict(values_or_coeffs.attrs) if keep_attrs else {}
        if keep_attrs:
            attrs = append_history(attrs, f"fullpos bandpass_spectral_filter m={min_m}..{max_m} n={min_n}..{max_n}")
        return xr.DataArray(
            filtered,
            dims=values_or_coeffs.dims,
            coords=values_or_coeffs.coords,
            name=values_or_coeffs.name,
            attrs=attrs,
        )

    if grid is None:
        if values_or_coeffs.ndim == 0:
            raise ValueError("coefficients must have at least one dimension")
        if isinstance(axis, tuple):
            raise ValueError("spectral axis must be an integer")
        coeff_axis = int(axis) + values_or_coeffs.ndim if int(axis) < 0 else int(axis)
        if coeff_axis < 0 or coeff_axis >= values_or_coeffs.ndim:
            raise ValueError("axis is out of bounds")
        nspec2 = values_or_coeffs.shape[coeff_axis]
        resolved_ntrunc = infer_ntrunc_from_nspec2(nspec2) if ntrunc is None else int(ntrunc)
        expected = (resolved_ntrunc + 1) * (resolved_ntrunc + 2)
        if nspec2 != expected:
            raise ValueError(
                f"coefficients have {nspec2} values, but T{resolved_ntrunc} expects {expected}"
            )
        lo_m, hi_m, lo_n, hi_n = _validate_bandpass_bounds(
            resolved_ntrunc,
            min_m,
            resolved_ntrunc if max_m is None else max_m,
            min_n,
            resolved_ntrunc if max_n is None else max_n,
        )
        fn = _NATIVE_BANDPASS_SPECTRAL_FN
        if fn is None:
            fn = _get_native_filter_fn("apply_bandpass_spectral")
            _NATIVE_BANDPASS_SPECTRAL_FN = fn

        if is_dask_array(values_or_coeffs):
            import dask.array as dask_da

            moved_d = (
                values_or_coeffs
                if coeff_axis == values_or_coeffs.ndim - 1
                else dask_da.moveaxis(values_or_coeffs, coeff_axis, -1)
            )
            work_dtype = np.dtype(np.float32) if moved_d.dtype == np.float32 else np.dtype(np.float64)

            def _bp_spec_block(blk: np.ndarray) -> np.ndarray:
                b_arr = np.asarray(blk)
                lead_b = b_arr.shape[:-1]
                flat_b = (
                    b_arr
                    if (b_arr.dtype == work_dtype and b_arr.flags.c_contiguous)
                    else np.ascontiguousarray(b_arr, dtype=work_dtype)
                ).reshape((-1, nspec2))
                with scoped_threads(num_threads):
                    out_b = fn(flat_b, int(resolved_ntrunc), lo_m, hi_m, lo_n, hi_n)
                return (
                    out_b if out_b.dtype == work_dtype else np.asarray(out_b, dtype=work_dtype)
                ).reshape(lead_b + (nspec2,))

            mapped = _dask_map_tail(moved_d, n_tail=1, block_fn=_bp_spec_block, out_dtype=work_dtype)
            return mapped if coeff_axis == values_or_coeffs.ndim - 1 else dask_da.moveaxis(mapped, -1, coeff_axis)

        arr = np.asarray(values_or_coeffs)
        work_dtype = np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)
        if coeff_axis == arr.ndim - 1 and arr.ndim <= 2:
            arr_c = (
                arr
                if (arr.dtype == work_dtype and arr.flags.c_contiguous)
                else np.ascontiguousarray(arr, dtype=work_dtype)
            )
            with scoped_threads(num_threads):
                out = fn(arr_c, int(resolved_ntrunc), lo_m, hi_m, lo_n, hi_n)
            return out if out.dtype == work_dtype else np.asarray(out, dtype=work_dtype)

        moved = arr if coeff_axis == arr.ndim - 1 else np.moveaxis(arr, coeff_axis, -1)
        leading_shape = moved.shape[:-1]
        flat = (
            moved
            if (moved.dtype == work_dtype and moved.flags.c_contiguous)
            else np.ascontiguousarray(moved, dtype=work_dtype)
        ).reshape((-1, nspec2))
        with scoped_threads(num_threads):
            out_flat = fn(flat, int(resolved_ntrunc), lo_m, hi_m, lo_n, hi_n)
        out_typed = (
            out_flat if out_flat.dtype == work_dtype else np.asarray(out_flat, dtype=work_dtype)
        ).reshape(leading_shape + (nspec2,))
        return out_typed if coeff_axis == arr.ndim - 1 else np.moveaxis(out_typed, -1, coeff_axis)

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

    if is_dask_array(values_or_coeffs):
        def _bp_grid_block(blk: np.ndarray) -> np.ndarray:
            b_arr = np.asarray(blk)
            lead_b = b_arr.shape[: b_arr.ndim - len(expected_shape)]
            w_dt = np.dtype(np.float32) if b_arr.dtype == np.float32 else np.dtype(np.float64)
            if not b_arr.flags.c_contiguous:
                b_arr = np.ascontiguousarray(b_arr, dtype=w_dt)
            with scoped_threads(num_threads):
                out_b = _fused_bandpass_chunks(
                    b_arr.reshape((-1, source_grid.size)),
                    grid=source_grid,
                    ntrunc=resolved_ntrunc,
                    min_m=lo_m,
                    max_m=hi_m,
                    min_n=lo_n,
                    max_n=hi_n,
                    chunk_size=chunk_size,
                    missing_policy=missing_policy,
                )
            return out_b.reshape(lead_b + expected_shape)

        return _dask_map_horizontal(values_or_coeffs, expected_shape, axis, _bp_grid_block)

    arr = np.asarray(values_or_coeffs)
    moved, leading_shape, inv_perm = _move_horizontal_to_end(arr, expected_shape, axis)
    work_dtype = np.dtype(np.float32) if moved.dtype == np.float32 else np.dtype(np.float64)
    if not moved.flags.c_contiguous:
        moved = np.ascontiguousarray(moved, dtype=work_dtype)
    flat = moved.reshape((-1, source_grid.size))

    with scoped_threads(num_threads):
        out_flat = _fused_bandpass_chunks(
            flat,
            grid=source_grid,
            ntrunc=resolved_ntrunc,
            min_m=lo_m,
            max_m=hi_m,
            min_n=lo_n,
            max_n=hi_n,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
        )
    result = out_flat.reshape(leading_shape + expected_shape)
    if inv_perm is not None:
        result = np.transpose(result, inv_perm)
    return result
