from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from ._grid_utils import (
    _chunk_slices,
    _horizontal_shape,
    _move_horizontal_to_end,
    _native_pl,
)
from ._resource_budget import scoped_threads
from ._xarray_compat import is_dask_array
from .errors import FullposBackendError
from .grids import GaussianGrid, parse_grid
from .native import add_native_runtime_dir, native_runtime_info


_NATIVE_FAILURE = None
_NATIVE_LAST_OK = False
_NATIVE_BACKEND = None
_HELMHOLTZ_BACKEND = None


def spectral_regrid_batch(
    values: np.ndarray,
    *,
    source_grid: GaussianGrid,
    target_grid: GaussianGrid,
    ntrunc: int | None = None,
    missing_policy: str = "error",
) -> np.ndarray:
    """Regrid a ``(nfield, npoints)`` batch using the native ECTRANS backend."""
    source_grid = _ensure_grid(source_grid)
    target_grid = _ensure_grid(target_grid)
    ntrunc = _default_ntrunc(source_grid, target_grid, ntrunc)
    _validate_batch(values, source_grid, missing_policy=missing_policy)
    _ectrans = _import_native_backend()

    global _NATIVE_FAILURE, _NATIVE_LAST_OK
    arr = np.asarray(values)
    work_dtype = np.float32 if arr.dtype == np.float32 else np.float64
    arr_c = arr if (arr.dtype == work_dtype and arr.flags.c_contiguous) else np.ascontiguousarray(arr, dtype=work_dtype)
    try:
        out = _ectrans.regrid(
            arr_c,
            _native_pl(source_grid),
            _native_pl(target_grid),
            int(ntrunc),
        )
    except Exception as exc:
        _NATIVE_FAILURE = exc
        _NATIVE_LAST_OK = False
        raise FullposBackendError(
            "native FULLPOS/ECTRANS backend failed during spectral regridding"
        ) from exc

    _NATIVE_FAILURE = None
    _NATIVE_LAST_OK = True
    out = np.asarray(out, dtype=np.float32)
    if target_grid.is_reduced:
        return out
    return out.reshape((arr.shape[0], target_grid.nlat, target_grid.work_nlon))


def spectral_regrid_chunks(
    values: np.ndarray,
    *,
    source_grid: GaussianGrid,
    target_grid: GaussianGrid,
    ntrunc: int | None = None,
    chunk_size: int | None = 64,
    missing_policy: str = "error",
) -> np.ndarray:
    """Chunk a flattened field batch and concatenate native spectral regridding results."""
    arr = np.asarray(values)
    if arr.ndim != 2:
        raise ValueError("chunked values must have shape (nfield, npoints)")
    if arr.shape[0] == 0:
        raise ValueError("cannot regrid an empty field batch")

    source_grid = _ensure_grid(source_grid)
    target_grid = _ensure_grid(target_grid)
    resolved_ntrunc = _default_ntrunc(source_grid, target_grid, ntrunc)
    _validate_batch(arr, source_grid, missing_policy=missing_policy)
    _ectrans = _import_native_backend()
    src_pl = _native_pl(source_grid)
    tgt_pl = _native_pl(target_grid)
    work_dtype = np.float32 if arr.dtype == np.float32 else np.float64

    global _NATIVE_FAILURE, _NATIVE_LAST_OK
    slices = list(_chunk_slices(arr.shape[0], chunk_size))
    if len(slices) == 1:
        start, stop = slices[0]
        chunk = arr[start:stop]
        chunk_c = (
            chunk
            if (chunk.dtype == work_dtype and chunk.flags.c_contiguous)
            else np.ascontiguousarray(chunk, dtype=work_dtype)
        )
        try:
            native = _ectrans.regrid(chunk_c, src_pl, tgt_pl, int(resolved_ntrunc))
        except Exception as exc:
            _NATIVE_FAILURE = exc
            _NATIVE_LAST_OK = False
            raise FullposBackendError(
                "native FULLPOS/ECTRANS backend failed during spectral regridding"
            ) from exc
        _NATIVE_FAILURE = None
        _NATIVE_LAST_OK = True
        out_arr = np.asarray(native, dtype=np.float32)
        if out_arr.ndim > 2:
            out_arr = out_arr.reshape((out_arr.shape[0], -1))
        return out_arr

    out = np.empty((arr.shape[0], target_grid.size), dtype=np.float32)
    for start, stop in slices:
        chunk = arr[start:stop]
        chunk_c = (
            chunk
            if (chunk.dtype == work_dtype and chunk.flags.c_contiguous)
            else np.ascontiguousarray(chunk, dtype=work_dtype)
        )
        try:
            native = _ectrans.regrid(chunk_c, src_pl, tgt_pl, int(resolved_ntrunc))
        except Exception as exc:
            _NATIVE_FAILURE = exc
            _NATIVE_LAST_OK = False
            raise FullposBackendError(
                "native FULLPOS/ECTRANS backend failed during spectral regridding"
            ) from exc
        _NATIVE_FAILURE = None
        _NATIVE_LAST_OK = True
        out_chunk = np.asarray(native, dtype=np.float32)
        if out_chunk.ndim > 2:
            out_chunk = out_chunk.reshape((out_chunk.shape[0], -1))
        out[start:stop] = out_chunk
    return out


def spectral_fit(
    values: np.ndarray,
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | None = 64,
    missing_policy: str = "error",
    num_threads: int | None = None,
) -> np.ndarray:
    """Fit grid-point field(s) to native ECTRANS spectral coefficients.

    The returned last dimension is the ECTRANS global real/imag coefficient
    layout with length ``(ntrunc + 1) * (ntrunc + 2)``. Leading dimensions are
    preserved.
    """
    with scoped_threads(num_threads):
        source_grid = _ensure_grid(grid)
        ntrunc = _default_fit_ntrunc(source_grid, ntrunc)
        arr = np.asarray(values)
        expected_shape = _horizontal_shape(source_grid)
        moved, leading_shape, _ = _move_horizontal_to_end(arr, expected_shape, axis)
        if not moved.flags.c_contiguous:
            work_dtype = np.float32 if moved.dtype == np.float32 else np.float64
            moved = np.ascontiguousarray(moved, dtype=work_dtype)
        flat = moved.reshape((-1, source_grid.size))
        coeffs = spectral_fit_chunks(
            flat,
            grid=source_grid,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
        )
        return coeffs.reshape(leading_shape + (coeffs.shape[-1],))


def spectral_synthesis(
    coefficients: np.ndarray,
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None = None,
    axis: int = -1,
    chunk_size: int | None = 64,
    num_threads: int | None = None,
) -> np.ndarray:
    """Synthesize grid-point field(s) from native ECTRANS spectral coefficients.

    ``coefficients`` must use the same global real/imag layout returned by
    :func:`spectral_fit`.
    """
    with scoped_threads(num_threads):
        target_grid = _ensure_grid(grid)
        arr = np.asarray(coefficients)
        if arr.ndim == 0:
            raise ValueError("coefficients must have at least one dimension")
        coeff_axis = int(axis)
        if coeff_axis < 0:
            coeff_axis += arr.ndim
        if coeff_axis < 0 or coeff_axis >= arr.ndim:
            raise ValueError("axis is out of bounds")
        moved = arr if coeff_axis == arr.ndim - 1 else np.moveaxis(arr, coeff_axis, -1)
        leading_shape = moved.shape[:-1]
        coeff_count = moved.shape[-1]
        ntrunc = _default_synthesis_ntrunc(target_grid, ntrunc, coeff_count)
        if not moved.flags.c_contiguous:
            work_dtype = np.float32 if moved.dtype == np.float32 else np.float64
            moved = np.ascontiguousarray(moved, dtype=work_dtype)
        flat = moved.reshape((-1, coeff_count))
        values = spectral_synthesis_chunks(
            flat,
            grid=target_grid,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
        )
        target_shape = _horizontal_shape(target_grid)
        return values.reshape(leading_shape + target_shape)


def spectral_fit_values(
    values: np.ndarray,
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None = None,
    missing_policy: str = "error",
) -> np.ndarray:
    """Fit one native-layout field and return a 1D coefficient vector."""
    source_grid = _ensure_grid(grid)
    arr = _to_native_global(values, source_grid)
    out = spectral_fit_batch(
        arr.reshape(1, -1),
        grid=source_grid,
        ntrunc=ntrunc,
        missing_policy=missing_policy,
    )
    return out.reshape(-1)


def spectral_synthesis_values(
    coefficients: np.ndarray,
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None = None,
) -> np.ndarray:
    """Synthesize one coefficient vector to native-layout grid-point values."""
    target_grid = _ensure_grid(grid)
    arr = np.asarray(coefficients)
    if arr.ndim != 1:
        raise ValueError("single-field coefficients must be a 1D array")
    out = spectral_synthesis_batch(arr.reshape(1, -1), grid=target_grid, ntrunc=ntrunc)
    if target_grid.is_reduced:
        return out.reshape(-1)
    return out.reshape(target_grid.nlat, target_grid.work_nlon)


def spectral_fit_batch(
    values: np.ndarray,
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None = None,
    missing_policy: str = "error",
) -> np.ndarray:
    """Fit a flattened ``(nfield, npoints)`` batch to spectral coefficients."""
    source_grid = _ensure_grid(grid)
    ntrunc = _default_fit_ntrunc(source_grid, ntrunc)
    _validate_batch(values, source_grid, missing_policy=missing_policy)
    _ectrans = _import_native_backend()

    global _NATIVE_FAILURE, _NATIVE_LAST_OK
    arr = np.asarray(values)
    work_dtype = np.float32 if arr.dtype == np.float32 else np.float64
    arr_c = arr if (arr.dtype == work_dtype and arr.flags.c_contiguous) else np.ascontiguousarray(arr, dtype=work_dtype)
    try:
        out = _ectrans.fit(
            arr_c,
            _native_pl(source_grid),
            int(ntrunc),
        )
    except Exception as exc:
        _NATIVE_FAILURE = exc
        _NATIVE_LAST_OK = False
        raise FullposBackendError(
            "native FULLPOS/ECTRANS backend failed during spectral fitting"
        ) from exc

    _NATIVE_FAILURE = None
    _NATIVE_LAST_OK = True
    return np.asarray(out, dtype=work_dtype)


def spectral_synthesis_batch(
    coefficients: np.ndarray,
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None = None,
) -> np.ndarray:
    """Synthesize a flattened coefficient batch to grid-point values."""
    target_grid = _ensure_grid(grid)
    arr = np.asarray(coefficients)
    if arr.ndim != 2:
        raise ValueError("batch coefficients must have shape (nfield, nspec2)")
    if arr.shape[0] == 0:
        raise ValueError("cannot synthesize an empty field batch")
    ntrunc = _default_synthesis_ntrunc(target_grid, ntrunc, arr.shape[1])
    _ectrans = _import_native_backend()

    global _NATIVE_FAILURE, _NATIVE_LAST_OK
    work_dtype = np.float32 if arr.dtype == np.float32 else np.float64
    arr_c = arr if (arr.dtype == work_dtype and arr.flags.c_contiguous) else np.ascontiguousarray(arr, dtype=work_dtype)
    try:
        out = _ectrans.synthesis(
            arr_c,
            _native_pl(target_grid),
            int(ntrunc),
        )
    except Exception as exc:
        _NATIVE_FAILURE = exc
        _NATIVE_LAST_OK = False
        raise FullposBackendError(
            "native FULLPOS/ECTRANS backend failed during spectral synthesis"
        ) from exc

    _NATIVE_FAILURE = None
    _NATIVE_LAST_OK = True
    out_arr = np.asarray(out, dtype=work_dtype)
    if target_grid.is_reduced:
        return out_arr
    return out_arr.reshape((arr.shape[0], target_grid.nlat, target_grid.work_nlon))


def spectral_wind_synthesis(
    vorticity: np.ndarray,
    divergence: np.ndarray,
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize U/V wind from vorticity/divergence spectral coefficients.

    This is a native ECTRANS ``nvordiv`` inverse-transform path. Inputs must be
    flattened coefficient batches with shape ``(nfield, nspec2)`` using the
    ECMWF/FULLPOS global real/imaginary coefficient layout accepted by
    :func:`spectral_synthesis_batch`. The returned arrays are ``(nfield,
    npoints)`` for reduced grids and ``(nfield, nlat, nlon)`` for regular
    Gaussian grids.
    """
    target_grid = _ensure_grid(grid)
    vor = np.asarray(vorticity)
    div = np.asarray(divergence)
    if vor.ndim != 2 or div.ndim != 2:
        raise ValueError("vorticity and divergence must have shape (nfield, nspec2)")
    if vor.shape != div.shape:
        raise ValueError("vorticity and divergence must have the same shape")
    if vor.shape[0] == 0:
        raise ValueError("cannot synthesize an empty vorticity/divergence batch")

    ntrunc = _default_synthesis_ntrunc(target_grid, ntrunc, vor.shape[1])
    _ectrans = _import_native_backend()

    global _NATIVE_FAILURE, _NATIVE_LAST_OK
    work_dtype = (
        np.float32 if (vor.dtype == np.float32 and div.dtype == np.float32) else np.float64
    )
    vor_c = vor if (vor.dtype == work_dtype and vor.flags.c_contiguous) else np.ascontiguousarray(vor, dtype=work_dtype)
    div_c = div if (div.dtype == work_dtype and div.flags.c_contiguous) else np.ascontiguousarray(div, dtype=work_dtype)
    try:
        out = _ectrans.vordiv_synthesis(
            vor_c,
            div_c,
            _native_pl(target_grid),
            int(ntrunc),
        )
    except Exception as exc:
        _NATIVE_FAILURE = exc
        _NATIVE_LAST_OK = False
        raise FullposBackendError(
            "native FULLPOS/ECTRANS backend failed during wind synthesis"
        ) from exc

    _NATIVE_FAILURE = None
    _NATIVE_LAST_OK = True
    out = np.asarray(out, dtype=work_dtype)
    nfield = vor.shape[0]
    u = out[:nfield]
    v = out[nfield:]
    if target_grid.is_reduced:
        return u, v
    shape = (nfield, target_grid.nlat, target_grid.work_nlon)
    return u.reshape(shape), v.reshape(shape)


def spectral_fit_chunks(
    values: np.ndarray,
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None = None,
    chunk_size: int | None = 64,
    missing_policy: str = "error",
) -> np.ndarray:
    """Chunk a flattened field batch and fit each chunk to coefficients."""
    source_grid = _ensure_grid(grid)
    arr = np.asarray(values)
    if arr.ndim != 2:
        raise ValueError("chunked values must have shape (nfield, npoints)")
    if arr.shape[0] == 0:
        raise ValueError("cannot fit an empty field batch")

    resolved_ntrunc = _default_fit_ntrunc(source_grid, ntrunc)
    _validate_batch(arr, source_grid, missing_policy=missing_policy)
    _ectrans = _import_native_backend()
    pl = _native_pl(source_grid)
    work_dtype = np.float32 if arr.dtype == np.float32 else np.float64

    global _NATIVE_FAILURE, _NATIVE_LAST_OK
    slices = list(_chunk_slices(arr.shape[0], chunk_size))
    if len(slices) == 1:
        start, stop = slices[0]
        chunk = arr[start:stop]
        chunk_c = (
            chunk
            if (chunk.dtype == work_dtype and chunk.flags.c_contiguous)
            else np.ascontiguousarray(chunk, dtype=work_dtype)
        )
        try:
            out_chunk = _ectrans.fit(chunk_c, pl, int(resolved_ntrunc))
        except Exception as exc:
            _NATIVE_FAILURE = exc
            _NATIVE_LAST_OK = False
            raise FullposBackendError(
                "native FULLPOS/ECTRANS backend failed during spectral fitting"
            ) from exc
        _NATIVE_FAILURE = None
        _NATIVE_LAST_OK = True
        return np.asarray(out_chunk, dtype=work_dtype)

    out = np.empty((arr.shape[0], _nspec2_from_ntrunc(resolved_ntrunc)), dtype=work_dtype)
    for start, stop in slices:
        chunk = arr[start:stop]
        chunk_c = (
            chunk
            if (chunk.dtype == work_dtype and chunk.flags.c_contiguous)
            else np.ascontiguousarray(chunk, dtype=work_dtype)
        )
        try:
            out_chunk = _ectrans.fit(chunk_c, pl, int(resolved_ntrunc))
        except Exception as exc:
            _NATIVE_FAILURE = exc
            _NATIVE_LAST_OK = False
            raise FullposBackendError(
                "native FULLPOS/ECTRANS backend failed during spectral fitting"
            ) from exc
        _NATIVE_FAILURE = None
        _NATIVE_LAST_OK = True
        out[start:stop] = np.asarray(out_chunk, dtype=work_dtype)
    return out


def spectral_synthesis_chunks(
    coefficients: np.ndarray,
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None = None,
    chunk_size: int | None = 64,
) -> np.ndarray:
    """Chunk a coefficient batch and synthesize each chunk to grid-point values."""
    target_grid = _ensure_grid(grid)
    arr = np.asarray(coefficients)
    if arr.ndim != 2:
        raise ValueError("chunked coefficients must have shape (nfield, nspec2)")
    if arr.shape[0] == 0:
        raise ValueError("cannot synthesize an empty coefficient batch")

    resolved_ntrunc = _default_synthesis_ntrunc(target_grid, ntrunc, arr.shape[1])
    _ectrans = _import_native_backend()
    pl = _native_pl(target_grid)
    work_dtype = np.float32 if arr.dtype == np.float32 else np.float64

    global _NATIVE_FAILURE, _NATIVE_LAST_OK
    slices = list(_chunk_slices(arr.shape[0], chunk_size))
    if len(slices) == 1:
        start, stop = slices[0]
        chunk = arr[start:stop]
        chunk_c = (
            chunk
            if (chunk.dtype == work_dtype and chunk.flags.c_contiguous)
            else np.ascontiguousarray(chunk, dtype=work_dtype)
        )
        try:
            native = _ectrans.synthesis(chunk_c, pl, int(resolved_ntrunc))
        except Exception as exc:
            _NATIVE_FAILURE = exc
            _NATIVE_LAST_OK = False
            raise FullposBackendError(
                "native FULLPOS/ECTRANS backend failed during spectral synthesis"
            ) from exc
        _NATIVE_FAILURE = None
        _NATIVE_LAST_OK = True
        out_arr = np.asarray(native, dtype=work_dtype)
        if out_arr.ndim > 2:
            out_arr = out_arr.reshape((out_arr.shape[0], -1))
        return out_arr

    out = np.empty((arr.shape[0], target_grid.size), dtype=work_dtype)
    for start, stop in slices:
        chunk = arr[start:stop]
        chunk_c = (
            chunk
            if (chunk.dtype == work_dtype and chunk.flags.c_contiguous)
            else np.ascontiguousarray(chunk, dtype=work_dtype)
        )
        try:
            native = _ectrans.synthesis(chunk_c, pl, int(resolved_ntrunc))
        except Exception as exc:
            _NATIVE_FAILURE = exc
            _NATIVE_LAST_OK = False
            raise FullposBackendError(
                "native FULLPOS/ECTRANS backend failed during spectral synthesis"
            ) from exc
        _NATIVE_FAILURE = None
        _NATIVE_LAST_OK = True
        out_chunk = np.asarray(native, dtype=work_dtype)
        if out_chunk.ndim > 2:
            out_chunk = out_chunk.reshape((out_chunk.shape[0], -1))
        out[start:stop] = out_chunk
    return out


def native_backend_status() -> dict:
    """Return import/runtime status for the required native ECTRANS backend."""
    runtime = native_runtime_info()
    importable = False
    import_error = None
    rust_info: dict = {}
    try:
        add_native_runtime_dir()
        _ectrans = _import_native_backend()
        importable = True
        info_fn = getattr(_ectrans, "backend_info", None)
        if callable(info_fn):
            rust_info = dict(info_fn())
    except Exception as exc:
        import_error = f"{type(exc).__name__}: {exc}"

    standalone = bool(rust_info.get("standalone", False))
    status = {
        "backend": "native",
        "native_available": importable,
        "native_module": "fullpos._ectrans",
        "standalone": standalone,
        **runtime,
        # Backward-compatible Windows-oriented aliases for existing diagnostics consumers.
        "native_dll_dir": runtime["native_runtime_dir"],
        "native_dll_dir_exists": runtime["native_runtime_dir_exists"],
        "required_native_dlls": runtime["required_native_libraries"],
        "required_native_dlls_present": runtime["required_native_libraries_present"],
        "last_native_ok": _NATIVE_LAST_OK,
        "last_native_failure": None
        if _NATIVE_FAILURE is None
        else f"{type(_NATIVE_FAILURE).__name__}: {_NATIVE_FAILURE}",
        "import_error": import_error,
    }
    if rust_info:
        status["native_implementation"] = rust_info.get("backend", "rust")
        status["native_extension"] = rust_info.get("extension", "fullpos._fullpos_rs")
        status["openifs_cycle"] = rust_info.get("openifs_cycle", "CY49R1")
        status["precisions"] = rust_info.get("precisions", ["float32", "float64"])
    return status


def _import_native_backend():
    global _NATIVE_BACKEND, _NATIVE_FAILURE, _NATIVE_LAST_OK
    if _NATIVE_BACKEND is not None:
        return _NATIVE_BACKEND
    add_native_runtime_dir()
    try:
        from . import _ectrans
    except Exception as exc:
        _NATIVE_FAILURE = exc
        _NATIVE_LAST_OK = False
        raise FullposBackendError(
            "native FULLPOS/ECTRANS backend is required but could not be imported"
        ) from exc
    _NATIVE_BACKEND = _ectrans
    return _ectrans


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


def _validate_batch(
    values: np.ndarray,
    source_grid: GaussianGrid,
    *,
    missing_policy: str,
) -> None:
    arr = np.asarray(values)
    if arr.ndim != 2:
        raise ValueError("batch values must have shape (nfield, npoints)")
    expected = source_grid.size
    if arr.shape[1] != expected:
        raise ValueError(f"batch fields have {arr.shape[1]} points, expected {expected}")
    policy = _normalize_missing_policy(missing_policy)
    if policy == "error" and _has_nonfinite(arr):
        missing_count = int(arr.size - np.isfinite(arr).sum())
        raise ValueError(
            "spectral regridding requires finite input; "
            f"found {missing_count} non-finite value(s) out of {arr.size}. "
            "Fields with GRIB bitmap or missing values, for example SST over land, "
            "need masked surface interpolation instead of global spectral interpolation. "
            "Pass missing_policy='ignore' only to preserve NaN-propagating behavior."
        )


def _normalize_missing_policy(missing_policy: str) -> str:
    policy = str(missing_policy).lower()
    if policy not in {"error", "ignore"}:
        raise ValueError("missing_policy must be 'error' or 'ignore'")
    return policy


def _to_native_global(values: np.ndarray, grid: GaussianGrid) -> np.ndarray:
    arr = np.asarray(values)
    if grid.is_reduced:
        if arr.ndim != 1:
            raise ValueError(f"reduced {grid.name} input must be a 1D packed field")
        expected = grid.size
        if arr.size != expected:
            raise ValueError(f"packed field has {arr.size} points, expected {expected}")
        return np.ascontiguousarray(arr, dtype=np.float64)

    expected_shape = (grid.nlat, grid.work_nlon)
    if arr.shape != expected_shape:
        raise ValueError(f"regular {grid.name} input must have shape {expected_shape}, got {arr.shape}")
    return np.ascontiguousarray(arr.reshape(-1), dtype=np.float64)


def _ensure_grid(grid: str | GaussianGrid) -> GaussianGrid:
    if isinstance(grid, GaussianGrid):
        return grid
    parsed = parse_grid(grid)
    if not isinstance(parsed, GaussianGrid):
        raise ValueError(f"spectral transforms require a Gaussian grid, got {parsed!r}")
    return parsed


def _max_gaussian_ntrunc(grid: str | GaussianGrid) -> int:
    """Return the maximum triangular truncation supported by ``grid``'s Gaussian transform."""
    resolved = _ensure_grid(grid)
    max_nlon = max(resolved.pl) if resolved.pl is not None else resolved.work_nlon
    return min(resolved.nlat - 1, max_nlon // 2 - 1)


def _default_fit_ntrunc(grid: GaussianGrid, ntrunc: int | None) -> int:
    if ntrunc is None:
        return grid.n - 1
    value = int(ntrunc)
    max_ntrunc = _max_gaussian_ntrunc(grid)
    if value < 0 or value > max_ntrunc:
        raise ValueError(f"ntrunc must be between 0 and {max_ntrunc}, got {ntrunc}")
    return value


def _default_synthesis_ntrunc(
    grid: GaussianGrid,
    ntrunc: int | None,
    coeff_count: int,
) -> int:
    if ntrunc is None:
        ntrunc = _infer_ntrunc_from_nspec2(coeff_count)
    ntrunc = _default_fit_ntrunc(grid, int(ntrunc))
    expected = _nspec2_from_ntrunc(ntrunc)
    if coeff_count != expected:
        raise ValueError(
            f"coefficients have {coeff_count} values per field, "
            f"but T{ntrunc} expects {expected}"
        )
    return ntrunc


def _default_coefficient_ntrunc(ntrunc: int | None, coeff_count: int) -> int:
    if ntrunc is None:
        ntrunc = _infer_ntrunc_from_nspec2(coeff_count)
    ntrunc = int(ntrunc)
    if ntrunc < 0:
        raise ValueError(f"ntrunc must be non-negative, got {ntrunc}")
    expected = _nspec2_from_ntrunc(ntrunc)
    if coeff_count != expected:
        raise ValueError(
            f"coefficients have {coeff_count} values per field, "
            f"but T{ntrunc} expects {expected}"
        )
    return ntrunc


def _infer_ntrunc_from_nspec2(coeff_count: int) -> int:
    count = int(coeff_count)
    if count <= 0:
        raise ValueError("coefficient count must be positive")
    root = (math.isqrt(1 + 4 * count) - 3) // 2
    if _nspec2_from_ntrunc(root) != count:
        raise ValueError("ntrunc is required when coefficient count is not triangular")
    return root


def _nspec2_from_ntrunc(ntrunc: int) -> int:
    return (int(ntrunc) + 1) * (int(ntrunc) + 2)


def _default_ntrunc(
    source_grid: GaussianGrid,
    target_grid: GaussianGrid,
    ntrunc: int | None,
) -> int:
    if ntrunc is None:
        return min(source_grid.n - 1, target_grid.n - 1)
    value = int(ntrunc)
    max_ntrunc = min(_max_gaussian_ntrunc(source_grid), _max_gaussian_ntrunc(target_grid))
    if value < 0 or value > max_ntrunc:
        raise ValueError(f"ntrunc must be between 0 and {max_ntrunc}, got {ntrunc}")
    return value


def _import_helmholtz_backend():
    """Return the native Pure-Rust module exposing Phase 4B Helmholtz/`FPUV2KP`/`SPECNORM` kernels."""
    global _HELMHOLTZ_BACKEND
    if _HELMHOLTZ_BACKEND is not None:
        return _HELMHOLTZ_BACKEND
    add_native_runtime_dir()
    try:
        from . import _ectrans

        if hasattr(_ectrans, "helmholtz_decomposition"):
            _HELMHOLTZ_BACKEND = _ectrans
            return _ectrans
    except Exception:
        pass
    try:
        from . import _fullpos_rs

        _HELMHOLTZ_BACKEND = _fullpos_rs
        return _fullpos_rs
    except Exception as exc:
        raise FullposBackendError(
            "native FULLPOS/ECTRANS spectral Helmholtz backend could not be imported"
        ) from exc


def _move_horizontal_with_inverse(
    arr: np.ndarray,
    expected_shape: tuple[int, ...],
    axis: int | tuple[int, ...],
) -> tuple[np.ndarray, tuple[int, ...], tuple[int, ...] | None]:
    horizontal_ndim = len(expected_shape)
    axes: tuple[int, ...]
    if horizontal_ndim == 1:
        if isinstance(axis, tuple):
            if len(axis) != 1:
                raise ValueError("1D horizontal input requires a single axis")
            axes = (int(axis[0]),)
        else:
            axes = (int(axis),)
    else:
        if not isinstance(axis, tuple):
            if int(axis) != -1:
                raise ValueError(
                    "regular Gaussian input uses two horizontal dimensions; "
                    "pass axis=(lat_axis, lon_axis)"
                )
            axes = tuple(range(arr.ndim - horizontal_ndim, arr.ndim))
        else:
            axes = tuple(int(v) for v in axis)
    axes = tuple(a + arr.ndim if a < 0 else a for a in axes)
    if len(axes) != horizontal_ndim or len(set(axes)) != horizontal_ndim:
        raise ValueError(f"axis must identify {horizontal_ndim} horizontal dimension(s)")
    if any(a < 0 or a >= arr.ndim for a in axes):
        raise ValueError("axis is out of bounds")
    actual_shape = tuple(arr.shape[a] for a in axes)
    if actual_shape != expected_shape:
        raise ValueError(f"horizontal shape must be {expected_shape}, got {actual_shape}")
    leading_axes = tuple(i for i in range(arr.ndim) if i not in axes)
    perm = leading_axes + axes
    if perm == tuple(range(arr.ndim)):
        return arr, arr.shape[: len(leading_axes)], None
    moved = np.transpose(arr, perm)
    inv_perm = tuple(int(v) for v in np.argsort(perm))
    return moved, moved.shape[: len(leading_axes)], inv_perm


def _prepare_gm_arg(gm, grid: GaussianGrid) -> np.ndarray | None:
    if gm is None:
        return None
    arr = np.ascontiguousarray(gm, dtype=np.float64)
    if arr.ndim == 2 and not grid.is_reduced and arr.shape == (grid.nlat, grid.work_nlon):
        return arr.reshape(-1)
    if arr.ndim == 1 and arr.size in {grid.nlat, grid.size}:
        return arr
    raise ValueError(
        f"gm must have shape ({grid.nlat},), ({grid.size},), or regular ({grid.nlat}, {grid.work_nlon}); "
        f"got {arr.shape}"
    )


def _prepare_wind_pair(
    u,
    v,
    *,
    grid: GaussianGrid,
    axis: int | tuple[int, ...],
    missing_policy: str,
) -> tuple[np.ndarray, np.ndarray, tuple[int, ...], tuple[int, ...] | None, np.dtype]:
    u_arr = np.asarray(u)
    v_arr = np.asarray(v)
    if u_arr.shape != v_arr.shape:
        raise ValueError(f"v shape {v_arr.shape} must match u shape {u_arr.shape}")
    expected_shape = _horizontal_shape(grid)
    u_moved, leading_shape, inv_perm = _move_horizontal_with_inverse(u_arr, expected_shape, axis)
    v_moved, _, _ = _move_horizontal_with_inverse(v_arr, expected_shape, axis)
    work_dtype = (
        np.dtype(np.float32)
        if (u_arr.dtype == np.float32 and v_arr.dtype == np.float32)
        else np.dtype(np.float64)
    )
    if not u_moved.flags.c_contiguous:
        u_moved = np.ascontiguousarray(u_moved, dtype=work_dtype)
    if not v_moved.flags.c_contiguous:
        v_moved = np.ascontiguousarray(v_moved, dtype=work_dtype)
    u_flat = u_moved.reshape((-1, grid.size))
    v_flat = v_moved.reshape((-1, grid.size))
    if u_moved.size == 0:
        raise ValueError("cannot process an empty wind batch")
    _validate_batch(u_flat, grid, missing_policy=missing_policy)
    _validate_batch(v_flat, grid, missing_policy=missing_policy)
    return u_flat, v_flat, leading_shape, inv_perm, work_dtype


def stretched_map_factor(grid: str | GaussianGrid, rstret: float) -> np.ndarray:
    """Return computational-sphere Schmidt conformal map factor ``M(mu')`` on ``grid``.

    Returns shape ``(nlat, nlon)`` for regular Gaussian grids and ``(npoints,)``
    for reduced/octahedral grids. Equals ``1.0`` identically when ``rstret == 1.0``.
    """
    source_grid = _ensure_grid(grid)
    backend = _import_helmholtz_backend()
    gm = np.asarray(backend.stretched_map_factor(_native_pl(source_grid), float(rstret)), dtype=np.float64)
    if source_grid.is_reduced:
        return gm
    return gm.reshape((source_grid.nlat, source_grid.work_nlon))


def spectral_vordiv(
    u: np.ndarray,
    v: np.ndarray,
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | None = 64,
    missing_policy: str = "error",
    gm: np.ndarray | None = None,
    rstret: float | None = None,
    num_threads: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform grid-point horizontal wind ``(u, v)`` to spectral ``(vorticity, divergence)``.

    Supports arbitrary leading dimensions, regular (``F*``) and reduced (``O*``/``N*``)
    Gaussian grids, native ``float32``/``float64`` I/O, and optional conformal map-factor
    scaling (``gm`` or ``rstret >= 1.0``).
    """
    with scoped_threads(num_threads):
        source_grid = _ensure_grid(grid)
        resolved_ntrunc = _default_fit_ntrunc(source_grid, ntrunc)
        u_flat, v_flat, leading_shape, _inv_perm, work_dtype = _prepare_wind_pair(
            u, v, grid=source_grid, axis=axis, missing_policy=missing_policy
        )
        gm_arg = _prepare_gm_arg(gm, source_grid)
        pl = _native_pl(source_grid)
        backend = _import_helmholtz_backend()

        slices = list(_chunk_slices(u_flat.shape[0], chunk_size))
        if len(slices) == 1:
            start, stop = slices[0]
            u_slice = u_flat[start:stop]
            v_slice = v_flat[start:stop]
            u_c = (
                u_slice
                if (u_slice.dtype == work_dtype and u_slice.flags.c_contiguous)
                else np.ascontiguousarray(u_slice, dtype=work_dtype)
            )
            v_c = (
                v_slice
                if (v_slice.dtype == work_dtype and v_slice.flags.c_contiguous)
                else np.ascontiguousarray(v_slice, dtype=work_dtype)
            )
            vor_c, div_c = backend.uv_to_vordiv(
                u_c,
                v_c,
                pl,
                int(resolved_ntrunc),
                gm=gm_arg,
                rstret=None if rstret is None else float(rstret),
            )
            vor_all = np.asarray(vor_c, dtype=work_dtype)
            div_all = np.asarray(div_c, dtype=work_dtype)
        else:
            nspec2 = _nspec2_from_ntrunc(resolved_ntrunc)
            vor_all = np.empty((u_flat.shape[0], nspec2), dtype=work_dtype)
            div_all = np.empty((u_flat.shape[0], nspec2), dtype=work_dtype)
            for start, stop in slices:
                u_slice = u_flat[start:stop]
                v_slice = v_flat[start:stop]
                u_c = (
                    u_slice
                    if (u_slice.dtype == work_dtype and u_slice.flags.c_contiguous)
                    else np.ascontiguousarray(u_slice, dtype=work_dtype)
                )
                v_c = (
                    v_slice
                    if (v_slice.dtype == work_dtype and v_slice.flags.c_contiguous)
                    else np.ascontiguousarray(v_slice, dtype=work_dtype)
                )
                vor_c, div_c = backend.uv_to_vordiv(
                    u_c,
                    v_c,
                    pl,
                    int(resolved_ntrunc),
                    gm=gm_arg,
                    rstret=None if rstret is None else float(rstret),
                )
                vor_all[start:stop] = np.asarray(vor_c, dtype=work_dtype)
                div_all[start:stop] = np.asarray(div_c, dtype=work_dtype)

        out_shape = leading_shape + (vor_all.shape[-1],)
        return vor_all.reshape(out_shape), div_all.reshape(out_shape)


def spectral_streamfunction_velocity_potential(
    u_or_vor: np.ndarray,
    v_or_div: np.ndarray,
    *,
    grid: str | GaussianGrid | None = None,
    ntrunc: int | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | None = 64,
    missing_policy: str = "error",
    gm: np.ndarray | None = None,
    rstret: float | None = None,
    spectral_input: bool = False,
    num_threads: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute streamfunction ``psi`` and velocity potential ``chi`` via OpenIFS ``FPUV2KP``.

    - When ``grid`` is provided and ``spectral_input=False``: transforms grid-point
      ``(u, v)`` directly to grid-point ``(psi, chi)`` in a single bounded-chunk Rust pass.
    - When ``grid is None`` or ``spectral_input=True``: transforms spectral
      ``(vorticity, divergence)`` to spectral ``(psi, chi)`` using ``RLAPIN[n] = -RA^2/(n(n+1))``.
    """
    backend = _import_helmholtz_backend()
    if spectral_input or grid is None:
        vor_arr = np.asarray(u_or_vor)
        div_arr = np.asarray(v_or_div)
        if vor_arr.ndim == 0 or vor_arr.shape != div_arr.shape:
            raise ValueError("spectral vorticity and divergence must have identical non-scalar shapes")
        if isinstance(axis, tuple):
            raise ValueError("spectral axis must be an integer")
        coeff_axis = int(axis) + vor_arr.ndim if int(axis) < 0 else int(axis)
        if coeff_axis < 0 or coeff_axis >= vor_arr.ndim:
            raise ValueError("axis is out of bounds")
        nspec2 = vor_arr.shape[coeff_axis]
        resolved_ntrunc = _default_coefficient_ntrunc(ntrunc, nspec2)
        work_dtype = (
            np.dtype(np.float32)
            if (vor_arr.dtype == np.float32 and div_arr.dtype == np.float32)
            else np.dtype(np.float64)
        )
        if coeff_axis == vor_arr.ndim - 1 and vor_arr.ndim <= 2:
            vor_c = (
                vor_arr
                if (vor_arr.dtype == work_dtype and vor_arr.flags.c_contiguous)
                else np.ascontiguousarray(vor_arr, dtype=work_dtype)
            )
            div_c = (
                div_arr
                if (div_arr.dtype == work_dtype and div_arr.flags.c_contiguous)
                else np.ascontiguousarray(div_arr, dtype=work_dtype)
            )
            with scoped_threads(num_threads):
                psi_out, chi_out = backend.fpuv2kp_spectral(vor_c, div_c, int(resolved_ntrunc))
            if psi_out.dtype != work_dtype:
                psi_out = np.asarray(psi_out, dtype=work_dtype)
            if chi_out.dtype != work_dtype:
                chi_out = np.asarray(chi_out, dtype=work_dtype)
            return psi_out, chi_out

        vor_moved = vor_arr if coeff_axis == vor_arr.ndim - 1 else np.moveaxis(vor_arr, coeff_axis, -1)
        div_moved = div_arr if coeff_axis == div_arr.ndim - 1 else np.moveaxis(div_arr, coeff_axis, -1)
        leading_shape = vor_moved.shape[:-1]
        vor_c = (
            vor_moved
            if (vor_moved.dtype == work_dtype and vor_moved.flags.c_contiguous)
            else np.ascontiguousarray(vor_moved, dtype=work_dtype)
        ).reshape((-1, nspec2))
        div_c = (
            div_moved
            if (div_moved.dtype == work_dtype and div_moved.flags.c_contiguous)
            else np.ascontiguousarray(div_moved, dtype=work_dtype)
        ).reshape((-1, nspec2))
        with scoped_threads(num_threads):
            psi_flat, chi_flat = backend.fpuv2kp_spectral(vor_c, div_c, int(resolved_ntrunc))
        out_shape = leading_shape + (nspec2,)
        psi_out = (
            psi_flat if psi_flat.dtype == work_dtype else np.asarray(psi_flat, dtype=work_dtype)
        ).reshape(out_shape)
        chi_out = (
            chi_flat if chi_flat.dtype == work_dtype else np.asarray(chi_flat, dtype=work_dtype)
        ).reshape(out_shape)
        if coeff_axis == vor_arr.ndim - 1:
            return psi_out, chi_out
        return np.moveaxis(psi_out, -1, coeff_axis), np.moveaxis(chi_out, -1, coeff_axis)

    source_grid = _ensure_grid(grid)
    resolved_ntrunc = _default_fit_ntrunc(source_grid, ntrunc)
    u_flat, v_flat, leading_shape, inv_perm, work_dtype = _prepare_wind_pair(
        u_or_vor, v_or_div, grid=source_grid, axis=axis, missing_policy=missing_policy
    )
    gm_arg = _prepare_gm_arg(gm, source_grid)
    pl = _native_pl(source_grid)
    expected_shape = _horizontal_shape(source_grid)

    slices = list(_chunk_slices(u_flat.shape[0], chunk_size))
    with scoped_threads(num_threads):
        if len(slices) == 1:
            start, stop = slices[0]
            u_slice = u_flat[start:stop]
            v_slice = v_flat[start:stop]
            u_c = (
                u_slice
                if (u_slice.dtype == work_dtype and u_slice.flags.c_contiguous)
                else np.ascontiguousarray(u_slice, dtype=work_dtype)
            )
            v_c = (
                v_slice
                if (v_slice.dtype == work_dtype and v_slice.flags.c_contiguous)
                else np.ascontiguousarray(v_slice, dtype=work_dtype)
            )
            psi_c, chi_c = backend.streamfunction_velocity_potential(
                u_c,
                v_c,
                pl,
                int(resolved_ntrunc),
                gm=gm_arg,
                rstret=None if rstret is None else float(rstret),
            )
            psi_all = np.asarray(psi_c, dtype=work_dtype)
            chi_all = np.asarray(chi_c, dtype=work_dtype)
        else:
            psi_all = np.empty((u_flat.shape[0], source_grid.size), dtype=work_dtype)
            chi_all = np.empty((u_flat.shape[0], source_grid.size), dtype=work_dtype)
            for start, stop in slices:
                u_slice = u_flat[start:stop]
                v_slice = v_flat[start:stop]
                u_c = (
                    u_slice
                    if (u_slice.dtype == work_dtype and u_slice.flags.c_contiguous)
                    else np.ascontiguousarray(u_slice, dtype=work_dtype)
                )
                v_c = (
                    v_slice
                    if (v_slice.dtype == work_dtype and v_slice.flags.c_contiguous)
                    else np.ascontiguousarray(v_slice, dtype=work_dtype)
                )
                psi_c, chi_c = backend.streamfunction_velocity_potential(
                    u_c,
                    v_c,
                    pl,
                    int(resolved_ntrunc),
                    gm=gm_arg,
                    rstret=None if rstret is None else float(rstret),
                )
                psi_all[start:stop] = np.asarray(psi_c, dtype=work_dtype)
                chi_all[start:stop] = np.asarray(chi_c, dtype=work_dtype)

    psi_res = psi_all.reshape(leading_shape + expected_shape)
    chi_res = chi_all.reshape(leading_shape + expected_shape)
    if inv_perm is not None:
        psi_res = np.transpose(psi_res, inv_perm)
        chi_res = np.transpose(chi_res, inv_perm)
    return psi_res, chi_res


def helmholtz_decomposition(
    u: np.ndarray,
    v: np.ndarray,
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None = None,
    include_potentials: bool = True,
    include_vordiv: bool = False,
    include_ke: bool = False,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | None = 64,
    missing_policy: str = "error",
    gm: np.ndarray | None = None,
    rstret: float | None = None,
    num_threads: int | None = None,
) -> dict[str, np.ndarray]:
    """Decompose horizontal wind ``(u, v)`` into rotational and divergent components.

    Executes ``UVTVD -> RLAPIN / VDTUV -> LEINV -> FTINV`` in a single bounded-chunk
    Pure-Rust pass returning a dict with keys ``"u_rot"``, ``"v_rot"``, ``"u_div"``,
    ``"v_div"``, and optionally ``"psi"``, ``"chi"``, ``"vo"``, ``"div"``, ``"ke"``.
    Satisfies ``u_rot + u_div == u`` and ``v_rot + v_div == v`` to ``< 1e-13`` on
    band-limited fields.
    """
    source_grid = _ensure_grid(grid)
    resolved_ntrunc = _default_fit_ntrunc(source_grid, ntrunc)
    u_flat, v_flat, leading_shape, inv_perm, work_dtype = _prepare_wind_pair(
        u, v, grid=source_grid, axis=axis, missing_policy=missing_policy
    )
    gm_arg = _prepare_gm_arg(gm, source_grid)
    pl = _native_pl(source_grid)
    expected_shape = _horizontal_shape(source_grid)
    backend = _import_helmholtz_backend()

    slices = list(_chunk_slices(u_flat.shape[0], chunk_size))
    single_chunk = len(slices) == 1
    merged_bufs: dict[str, np.ndarray] = {}
    with scoped_threads(num_threads):
        for start, stop in slices:
            u_slice = u_flat[start:stop]
            v_slice = v_flat[start:stop]
            u_c = (
                u_slice
                if (u_slice.dtype == work_dtype and u_slice.flags.c_contiguous)
                else np.ascontiguousarray(u_slice, dtype=work_dtype)
            )
            v_c = (
                v_slice
                if (v_slice.dtype == work_dtype and v_slice.flags.c_contiguous)
                else np.ascontiguousarray(v_slice, dtype=work_dtype)
            )
            raw = backend.helmholtz_decomposition(
                u_c,
                v_c,
                pl,
                int(resolved_ntrunc),
                include_potentials=bool(include_potentials),
                include_vordiv=bool(include_vordiv),
                include_ke=bool(include_ke),
                gm=gm_arg,
                rstret=None if rstret is None else float(rstret),
            )
            if single_chunk:
                for key, arr_c in raw.items():
                    merged_bufs[key] = np.asarray(arr_c, dtype=work_dtype)
            else:
                for key, arr_c in raw.items():
                    arr_typed = np.asarray(arr_c, dtype=work_dtype)
                    buf = merged_bufs.get(key)
                    if buf is None:
                        buf = np.empty((u_flat.shape[0],) + arr_typed.shape[1:], dtype=work_dtype)
                        merged_bufs[key] = buf
                    buf[start:stop] = arr_typed

    out: dict[str, np.ndarray] = {}
    target_shape = leading_shape + expected_shape
    for key, merged in merged_bufs.items():
        reshaped = merged.reshape(target_shape)
        if inv_perm is not None:
            reshaped = np.transpose(reshaped, inv_perm)
        out[key] = reshaped
    return out


def fpuv2kp(
    u_or_vor: np.ndarray,
    v_or_div: np.ndarray,
    *,
    grid: str | GaussianGrid | None = None,
    ntrunc: int | None = None,
    include_vordiv: bool = True,
    include_ke: bool = True,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | None = 64,
    missing_policy: str = "error",
    gm: np.ndarray | None = None,
    rstret: float | None = None,
    num_threads: int | None = None,
) -> dict[str, np.ndarray]:
    """OpenIFS ``FPUV2KP`` conversion between ``(u, v)`` and ``(psi, chi, vo, div, ke)``.

    - When ``grid is None``: transforms spectral ``(vorticity, divergence)`` into
      ``{"psi": psi_spec, "chi": chi_spec}`` via ``RLAPIN[n] = -RA^2 / (n*(n+1))``.
    - When ``grid`` is provided: transforms grid-point ``(u, v)`` into grid-point
      ``{"psi", "chi", "vo", "div", "ke"}`` (with optional ``vo``/``div``/``ke`` toggles
      and stretched map-factor ``gm``/``rstret`` scaling) in a single fused Rust pass.
    """
    if grid is None:
        psi_s, chi_s = spectral_streamfunction_velocity_potential(
            u_or_vor,
            v_or_div,
            grid=None,
            ntrunc=ntrunc,
            axis=axis,
            spectral_input=True,
            num_threads=num_threads,
        )
        return {"psi": psi_s, "chi": chi_s}

    source_grid = _ensure_grid(grid)
    resolved_ntrunc = _default_fit_ntrunc(source_grid, ntrunc)
    u_flat, v_flat, leading_shape, inv_perm, work_dtype = _prepare_wind_pair(
        u_or_vor, v_or_div, grid=source_grid, axis=axis, missing_policy=missing_policy
    )
    gm_arg = _prepare_gm_arg(gm, source_grid)
    pl = _native_pl(source_grid)
    expected_shape = _horizontal_shape(source_grid)
    backend = _import_helmholtz_backend()

    slices = list(_chunk_slices(u_flat.shape[0], chunk_size))
    single_chunk = len(slices) == 1
    merged_bufs: dict[str, np.ndarray] = {}
    with scoped_threads(num_threads):
        for start, stop in slices:
            u_slice = u_flat[start:stop]
            v_slice = v_flat[start:stop]
            u_c = (
                u_slice
                if (u_slice.dtype == work_dtype and u_slice.flags.c_contiguous)
                else np.ascontiguousarray(u_slice, dtype=work_dtype)
            )
            v_c = (
                v_slice
                if (v_slice.dtype == work_dtype and v_slice.flags.c_contiguous)
                else np.ascontiguousarray(v_slice, dtype=work_dtype)
            )
            raw = backend.fpuv2kp_grid(
                u_c,
                v_c,
                pl,
                int(resolved_ntrunc),
                include_vordiv=bool(include_vordiv),
                include_ke=bool(include_ke),
                gm=gm_arg,
                rstret=None if rstret is None else float(rstret),
            )
            if single_chunk:
                for key, arr_c in raw.items():
                    merged_bufs[key] = np.asarray(arr_c, dtype=work_dtype)
            else:
                for key, arr_c in raw.items():
                    arr_typed = np.asarray(arr_c, dtype=work_dtype)
                    buf = merged_bufs.get(key)
                    if buf is None:
                        buf = np.empty((u_flat.shape[0],) + arr_typed.shape[1:], dtype=work_dtype)
                        merged_bufs[key] = buf
                    buf[start:stop] = arr_typed

    out: dict[str, np.ndarray] = {}
    target_shape = leading_shape + expected_shape
    for key, merged in merged_bufs.items():
        reshaped = merged.reshape(target_shape)
        if inv_perm is not None:
            reshaped = np.transpose(reshaped, inv_perm)
        out[key] = reshaped
    return out


def spectral_norms(
    coefficients: np.ndarray,
    *,
    ntrunc: int | None = None,
    axis: int = -1,
    metric: np.ndarray | None = None,
    zero_below_eps: bool = False,
    num_threads: int | None = None,
) -> dict[str, np.ndarray | float]:
    """Compute exact OpenIFS ``SPECNORM`` / ``FPSPNORMS`` total and per-wavenumber norms.

    Returns a dictionary containing ``"rms"``, ``"total_energy"``, ``"energy_by_n"``,
    ``"rms_by_n"``, and ``"energy_by_m"`` in ``float64``. Under IFS normalization with
    default unit metric, ``rms`` equals the exact global area-weighted RMS of the
    synthesized grid-point field (Parseval's theorem).
    """
    arr = np.asarray(coefficients)
    if arr.ndim == 0:
        raise ValueError("coefficients must have at least one dimension")
    coeff_axis = int(axis) + arr.ndim if int(axis) < 0 else int(axis)
    if coeff_axis < 0 or coeff_axis >= arr.ndim:
        raise ValueError("axis is out of bounds")
    nspec2 = arr.shape[coeff_axis]
    resolved_ntrunc = _default_coefficient_ntrunc(ntrunc, nspec2)
    metric_arg = None if metric is None else np.ascontiguousarray(metric, dtype=np.float64)
    backend = _import_helmholtz_backend()

    moved = arr if coeff_axis == arr.ndim - 1 else np.moveaxis(arr, coeff_axis, -1)
    leading_shape = moved.shape[:-1]
    work_dtype = np.float32 if moved.dtype == np.float32 else np.float64

    if arr.ndim == 1:
        moved_c = (
            moved
            if (moved.dtype == work_dtype and moved.flags.c_contiguous)
            else np.ascontiguousarray(moved, dtype=work_dtype)
        )
        with scoped_threads(num_threads):
            raw = backend.spectral_norms(
                moved_c,
                int(resolved_ntrunc),
                metric=metric_arg,
                zero_below_eps=bool(zero_below_eps),
            )
        return {
            "rms": float(raw["rms"]),
            "total_energy": float(raw["total_energy"]),
            "energy_by_n": np.asarray(raw["energy_by_n"], dtype=np.float64),
            "rms_by_n": np.asarray(raw["rms_by_n"], dtype=np.float64),
            "energy_by_m": np.asarray(raw["energy_by_m"], dtype=np.float64),
        }

    flat = (
        moved
        if (moved.dtype == work_dtype and moved.flags.c_contiguous)
        else np.ascontiguousarray(moved, dtype=work_dtype)
    ).reshape((-1, nspec2))
    with scoped_threads(num_threads):
        raw = backend.spectral_norms(
            flat,
            int(resolved_ntrunc),
            metric=metric_arg,
            zero_below_eps=bool(zero_below_eps),
        )
    stride = resolved_ntrunc + 1
    return {
        "rms": np.asarray(raw["rms"], dtype=np.float64).reshape(leading_shape),
        "total_energy": np.asarray(raw["total_energy"], dtype=np.float64).reshape(leading_shape),
        "energy_by_n": np.asarray(raw["energy_by_n"], dtype=np.float64).reshape(
            leading_shape + (stride,)
        ),
        "rms_by_n": np.asarray(raw["rms_by_n"], dtype=np.float64).reshape(
            leading_shape + (stride,)
        ),
        "energy_by_m": np.asarray(raw["energy_by_m"], dtype=np.float64).reshape(
            leading_shape + (stride,)
        ),
    }


def kinetic_energy_spectrum(
    u_or_vor: np.ndarray,
    v_or_div: np.ndarray,
    *,
    grid: str | GaussianGrid | None = None,
    ntrunc: int | None = None,
    spectral_input: bool = False,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | None = 64,
    missing_policy: str = "error",
    gm: np.ndarray | None = None,
    rstret: float | None = None,
    num_threads: int | None = None,
) -> dict[str, np.ndarray]:
    """Compute 2D total-wavenumber kinetic energy spectra ``(total, rotational, divergent)``.

    Decomposes horizontal kinetic energy by total spherical-harmonic wavenumber ``n = 0..ntrunc``
    into rotational (``E_psi(n)``) and divergent (``E_chi(n)``) components using exact ECMWF
    ``ecTrans`` normalization and OpenIFS radius ``RA = 6,371,229.0 m``:

    .. code-block:: text

       sum_n total[n] == (1 / (4*pi)) * integral_{S^2} 0.5 * (u^2 + v^2) dOmega
       total[n] == rotational[n] + divergent[n]  (bit-exact)

    - When ``spectral_input=True`` or ``grid is None``: interprets inputs as spectral
      ``(vorticity, divergence)`` along ``axis``.
    - When ``grid`` is provided and ``spectral_input=False``: transforms grid-point ``(u, v)``
      in a single fused bounded-chunk Rust pass without allocating full-3D intermediate
      spectral arrays in Python.

    Returns a dictionary with keys ``"wavenumber"`` (1D ``int64``), ``"total"``,
    ``"rotational"``, and ``"divergent"`` (``float64``, shape ``leading_shape + (ntrunc + 1,)``).
    """
    backend = _import_helmholtz_backend()
    if spectral_input or grid is None:
        vor_arr = np.asarray(u_or_vor)
        div_arr = np.asarray(v_or_div)
        if vor_arr.ndim == 0 or vor_arr.shape != div_arr.shape:
            raise ValueError(
                "spectral vorticity and divergence must have identical non-scalar shapes"
            )
        if isinstance(axis, tuple):
            raise ValueError("spectral axis must be an integer")
        coeff_axis = int(axis) + vor_arr.ndim if int(axis) < 0 else int(axis)
        if coeff_axis < 0 or coeff_axis >= vor_arr.ndim:
            raise ValueError("axis is out of bounds")
        nspec2 = vor_arr.shape[coeff_axis]
        resolved_ntrunc = _default_coefficient_ntrunc(ntrunc, nspec2)
        work_dtype = (
            np.dtype(np.float32)
            if (vor_arr.dtype == np.float32 and div_arr.dtype == np.float32)
            else np.dtype(np.float64)
        )
        if coeff_axis == vor_arr.ndim - 1 and vor_arr.ndim <= 2:
            vor_c = (
                vor_arr
                if (vor_arr.dtype == work_dtype and vor_arr.flags.c_contiguous)
                else np.ascontiguousarray(vor_arr, dtype=work_dtype)
            )
            div_c = (
                div_arr
                if (div_arr.dtype == work_dtype and div_arr.flags.c_contiguous)
                else np.ascontiguousarray(div_arr, dtype=work_dtype)
            )
            with scoped_threads(num_threads):
                raw = backend.kinetic_energy_spectrum_spectral(vor_c, div_c, int(resolved_ntrunc))
            return {
                "wavenumber": np.asarray(raw["wavenumber"], dtype=np.int64),
                "total": np.asarray(raw["total"], dtype=np.float64),
                "rotational": np.asarray(raw["rotational"], dtype=np.float64),
                "divergent": np.asarray(raw["divergent"], dtype=np.float64),
            }

        vor_moved = vor_arr if coeff_axis == vor_arr.ndim - 1 else np.moveaxis(vor_arr, coeff_axis, -1)
        div_moved = div_arr if coeff_axis == div_arr.ndim - 1 else np.moveaxis(div_arr, coeff_axis, -1)
        leading_shape = vor_moved.shape[:-1]
        vor_c = (
            vor_moved
            if (vor_moved.dtype == work_dtype and vor_moved.flags.c_contiguous)
            else np.ascontiguousarray(vor_moved, dtype=work_dtype)
        ).reshape((-1, nspec2))
        div_c = (
            div_moved
            if (div_moved.dtype == work_dtype and div_moved.flags.c_contiguous)
            else np.ascontiguousarray(div_moved, dtype=work_dtype)
        ).reshape((-1, nspec2))
        with scoped_threads(num_threads):
            raw = backend.kinetic_energy_spectrum_spectral(vor_c, div_c, int(resolved_ntrunc))
        stride = resolved_ntrunc + 1
        out_shape = leading_shape + (stride,)
        return {
            "wavenumber": np.asarray(raw["wavenumber"], dtype=np.int64),
            "total": np.asarray(raw["total"], dtype=np.float64).reshape(out_shape),
            "rotational": np.asarray(raw["rotational"], dtype=np.float64).reshape(out_shape),
            "divergent": np.asarray(raw["divergent"], dtype=np.float64).reshape(out_shape),
        }

    source_grid = _ensure_grid(grid)
    resolved_ntrunc = _default_fit_ntrunc(source_grid, ntrunc)
    u_flat, v_flat, leading_shape, _inv_perm, work_dtype = _prepare_wind_pair(
        u_or_vor, v_or_div, grid=source_grid, axis=axis, missing_policy=missing_policy
    )
    gm_arg = _prepare_gm_arg(gm, source_grid)
    pl = _native_pl(source_grid)
    stride = resolved_ntrunc + 1
    out_shape = leading_shape + (stride,)

    slices = list(_chunk_slices(u_flat.shape[0], chunk_size))
    if len(slices) == 1:
        start, stop = slices[0]
        u_slice = u_flat[start:stop]
        v_slice = v_flat[start:stop]
        u_c = (
            u_slice
            if (u_slice.dtype == work_dtype and u_slice.flags.c_contiguous)
            else np.ascontiguousarray(u_slice, dtype=work_dtype)
        )
        v_c = (
            v_slice
            if (v_slice.dtype == work_dtype and v_slice.flags.c_contiguous)
            else np.ascontiguousarray(v_slice, dtype=work_dtype)
        )
        with scoped_threads(num_threads):
            raw = backend.kinetic_energy_spectrum_grid(
                u_c,
                v_c,
                pl,
                int(resolved_ntrunc),
                gm=gm_arg,
                rstret=None if rstret is None else float(rstret),
            )
        return {
            "wavenumber": np.asarray(raw["wavenumber"], dtype=np.int64),
            "total": np.asarray(raw["total"], dtype=np.float64).reshape(out_shape),
            "rotational": np.asarray(raw["rotational"], dtype=np.float64).reshape(out_shape),
            "divergent": np.asarray(raw["divergent"], dtype=np.float64).reshape(out_shape),
        }

    nfield = u_flat.shape[0]
    tot_all = np.empty((nfield, stride), dtype=np.float64)
    rot_all = np.empty((nfield, stride), dtype=np.float64)
    div_all = np.empty((nfield, stride), dtype=np.float64)
    wavenumbers: np.ndarray | None = None
    with scoped_threads(num_threads):
        for start, stop in slices:
            u_slice = u_flat[start:stop]
            v_slice = v_flat[start:stop]
            u_c = (
                u_slice
                if (u_slice.dtype == work_dtype and u_slice.flags.c_contiguous)
                else np.ascontiguousarray(u_slice, dtype=work_dtype)
            )
            v_c = (
                v_slice
                if (v_slice.dtype == work_dtype and v_slice.flags.c_contiguous)
                else np.ascontiguousarray(v_slice, dtype=work_dtype)
            )
            raw = backend.kinetic_energy_spectrum_grid(
                u_c,
                v_c,
                pl,
                int(resolved_ntrunc),
                gm=gm_arg,
                rstret=None if rstret is None else float(rstret),
            )
            if wavenumbers is None:
                wavenumbers = np.asarray(raw["wavenumber"], dtype=np.int64)
            tot_all[start:stop] = np.asarray(raw["total"], dtype=np.float64)
            rot_all[start:stop] = np.asarray(raw["rotational"], dtype=np.float64)
            div_all[start:stop] = np.asarray(raw["divergent"], dtype=np.float64)

    return {
        "wavenumber": (
            np.arange(stride, dtype=np.int64) if wavenumbers is None else wavenumbers
        ),
        "total": tot_all.reshape(out_shape),
        "rotational": rot_all.reshape(out_shape),
        "divergent": div_all.reshape(out_shape),
    }


# ---------------------------------------------------------------------------
# Phase 6: Biperiodic 2D LAM (etrans) & HEALPix Spherical Harmonic API
# ---------------------------------------------------------------------------


def _ensure_c_spectral(arr: np.ndarray) -> tuple[np.ndarray, np.dtype]:
    work_dtype = np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)
    if arr.dtype == work_dtype and arr.flags.c_contiguous:
        return arr, work_dtype
    return np.ascontiguousarray(arr, dtype=work_dtype), work_dtype


def lam_geometry_info(
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    nmsmax: int,
    nsmax: int,
) -> dict[str, Any]:
    """Return LAM elliptic spectral geometry metadata (``exwn``, ``eywn``, ``nspec2``, wavenumbers)."""
    backend = _import_helmholtz_backend()
    return dict(backend.lam_geometry_info(int(nx), int(ny), float(dx), float(dy), int(nmsmax), int(nsmax)))


def lam_fit(
    values: np.ndarray,
    *,
    dx: float,
    dy: float,
    nmsmax: int,
    nsmax: int,
    num_threads: int | None = None,
) -> np.ndarray:
    """Direct 2D biperiodic LAM spectral transform (``EDIR_TRANS``): ``(..., ny, nx) -> (..., nspec2)``."""
    arr = np.asarray(values)
    if arr.ndim < 2:
        raise ValueError("lam_fit expects at least 2D array (..., ny, nx)")
    arr_c, work_dtype = _ensure_c_spectral(arr)
    lead_shape = arr_c.shape[:-2]
    ny, nx = arr_c.shape[-2], arr_c.shape[-1]
    backend = _import_helmholtz_backend()
    inp = arr_c if not lead_shape else arr_c.reshape((-1, ny, nx))
    with scoped_threads(num_threads):
        out = np.asarray(
            backend.lam_fit(inp, float(dx), float(dy), int(nmsmax), int(nsmax)),
            dtype=work_dtype,
        )
    return out if not lead_shape else out.reshape(lead_shape + (out.shape[-1],))


def lam_synthesis(
    coefficients: np.ndarray,
    *,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    nmsmax: int,
    nsmax: int,
    num_threads: int | None = None,
) -> np.ndarray:
    """Inverse 2D biperiodic LAM spectral transform (``EINV_TRANS``): ``(..., nspec2) -> (..., ny, nx)``."""
    arr = np.asarray(coefficients)
    if arr.ndim < 1:
        raise ValueError("lam_synthesis expects at least 1D array (..., nspec2)")
    arr_c, work_dtype = _ensure_c_spectral(arr)
    lead_shape, nspec2 = arr_c.shape[:-1], arr_c.shape[-1]
    backend = _import_helmholtz_backend()
    inp = arr_c if not lead_shape else arr_c.reshape((-1, nspec2))
    with scoped_threads(num_threads):
        out = np.asarray(
            backend.lam_synthesis(inp, int(nx), int(ny), float(dx), float(dy), int(nmsmax), int(nsmax)),
            dtype=work_dtype,
        )
    return out if not lead_shape else out.reshape(lead_shape + (int(ny), int(nx)))


def lam_derivatives(
    values: np.ndarray,
    *,
    dx: float,
    dy: float,
    nmsmax: int,
    nsmax: int,
    num_threads: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute fused grid-space 2D LAM spectral derivatives ``(df/dx, df/dy)`` (``ESPNSDE`` + E-W)."""
    arr = np.asarray(values)
    if arr.ndim < 2:
        raise ValueError("lam_derivatives expects at least 2D array (..., ny, nx)")
    arr_c, work_dtype = _ensure_c_spectral(arr)
    lead_shape = arr_c.shape[:-2]
    ny, nx = arr_c.shape[-2], arr_c.shape[-1]
    backend = _import_helmholtz_backend()
    inp = arr_c if not lead_shape else arr_c.reshape((-1, ny, nx))
    with scoped_threads(num_threads):
        df_dx, df_dy = backend.lam_derivatives(inp, float(dx), float(dy), int(nmsmax), int(nsmax))
    out_dx = np.asarray(df_dx, dtype=work_dtype)
    out_dy = np.asarray(df_dy, dtype=work_dtype)
    if lead_shape:
        out_dx = out_dx.reshape(lead_shape + (ny, nx))
        out_dy = out_dy.reshape(lead_shape + (ny, nx))
    return out_dx, out_dy


def lam_derivatives_spectral(
    coefficients: np.ndarray,
    *,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    nmsmax: int,
    nsmax: int,
    num_threads: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute spectral-space 2D LAM derivatives ``(d/dx, d/dy)`` via ``i k_x``, ``i k_y``."""
    arr = np.asarray(coefficients)
    if arr.ndim < 1:
        raise ValueError("lam_derivatives_spectral expects at least 1D array (..., nspec2)")
    arr_c, work_dtype = _ensure_c_spectral(arr)
    lead_shape, nspec2 = arr_c.shape[:-1], arr_c.shape[-1]
    backend = _import_helmholtz_backend()
    inp = arr_c if not lead_shape else arr_c.reshape((-1, nspec2))
    with scoped_threads(num_threads):
        df_dx, df_dy = backend.lam_derivatives_spectral(
            inp, int(nx), int(ny), float(dx), float(dy), int(nmsmax), int(nsmax)
        )
    out_dx = np.asarray(df_dx, dtype=work_dtype)
    out_dy = np.asarray(df_dy, dtype=work_dtype)
    if lead_shape:
        out_dx = out_dx.reshape(lead_shape + (nspec2,))
        out_dy = out_dy.reshape(lead_shape + (nspec2,))
    return out_dx, out_dy


def lam_uv_to_vordiv(
    u_spec: np.ndarray,
    v_spec: np.ndarray,
    *,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    nmsmax: int,
    nsmax: int,
    num_threads: int | None = None,
) -> tuple[np.ndarray, np.ndarray, float | np.ndarray, float | np.ndarray]:
    """Convert spectral LAM ``(u, v)`` to ``(vorticity, divergence, mean_u, mean_v)`` (``EUVTVD``)."""
    u_arr = np.asarray(u_spec)
    v_arr = np.asarray(v_spec)
    if u_arr.shape != v_arr.shape or u_arr.ndim < 1:
        raise ValueError("u_spec and v_spec must have identical >=1D shapes (..., nspec2)")
    work_dtype = np.dtype(np.float32) if (u_arr.dtype == np.float32 and v_arr.dtype == np.float32) else np.dtype(np.float64)
    u_c = u_arr if (u_arr.dtype == work_dtype and u_arr.flags.c_contiguous) else np.ascontiguousarray(u_arr, dtype=work_dtype)
    v_c = v_arr if (v_arr.dtype == work_dtype and v_arr.flags.c_contiguous) else np.ascontiguousarray(v_arr, dtype=work_dtype)
    lead_shape, nspec2 = u_c.shape[:-1], u_c.shape[-1]
    backend = _import_helmholtz_backend()
    u_in = u_c if not lead_shape else u_c.reshape((-1, nspec2))
    v_in = v_c if not lead_shape else v_c.reshape((-1, nspec2))
    with scoped_threads(num_threads):
        vor, div, mean_u, mean_v = backend.lam_uv_to_vordiv(
            u_in, v_in, int(nx), int(ny), float(dx), float(dy), int(nmsmax), int(nsmax)
        )
    vor_out = np.asarray(vor, dtype=work_dtype)
    div_out = np.asarray(div, dtype=work_dtype)
    if not lead_shape:
        return vor_out, div_out, float(mean_u), float(mean_v)
    return (
        vor_out.reshape(lead_shape + (nspec2,)),
        div_out.reshape(lead_shape + (nspec2,)),
        np.asarray(mean_u, dtype=np.float64).reshape(lead_shape),
        np.asarray(mean_v, dtype=np.float64).reshape(lead_shape),
    )


def lam_vordiv_to_uv(
    vor_spec: np.ndarray,
    div_spec: np.ndarray,
    *,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    nmsmax: int,
    nsmax: int,
    mean_u=None,
    mean_v=None,
    num_threads: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert spectral LAM ``(vorticity, divergence)`` + optional ``(mean_u, mean_v)`` to ``(u, v)`` (``EVDTUV``)."""
    vor_arr = np.asarray(vor_spec)
    div_arr = np.asarray(div_spec)
    if vor_arr.shape != div_arr.shape or vor_arr.ndim < 1:
        raise ValueError("vor_spec and div_spec must have identical >=1D shapes (..., nspec2)")
    work_dtype = np.dtype(np.float32) if (vor_arr.dtype == np.float32 and div_arr.dtype == np.float32) else np.dtype(np.float64)
    vor_c = vor_arr if (vor_arr.dtype == work_dtype and vor_arr.flags.c_contiguous) else np.ascontiguousarray(vor_arr, dtype=work_dtype)
    div_c = div_arr if (div_arr.dtype == work_dtype and div_arr.flags.c_contiguous) else np.ascontiguousarray(div_arr, dtype=work_dtype)
    lead_shape, nspec2 = vor_c.shape[:-1], vor_c.shape[-1]
    backend = _import_helmholtz_backend()
    vor_in = vor_c if not lead_shape else vor_c.reshape((-1, nspec2))
    div_in = div_c if not lead_shape else div_c.reshape((-1, nspec2))
    mu_arg = None if mean_u is None else (float(mean_u) if not lead_shape else np.ascontiguousarray(mean_u, dtype=np.float64).reshape(-1))
    mv_arg = None if mean_v is None else (float(mean_v) if not lead_shape else np.ascontiguousarray(mean_v, dtype=np.float64).reshape(-1))
    with scoped_threads(num_threads):
        u_out, v_out = backend.lam_vordiv_to_uv(
            vor_in,
            div_in,
            int(nx),
            int(ny),
            float(dx),
            float(dy),
            int(nmsmax),
            int(nsmax),
            mean_u=mu_arg,
            mean_v=mv_arg,
        )
    u_res = np.asarray(u_out, dtype=work_dtype)
    v_res = np.asarray(v_out, dtype=work_dtype)
    if lead_shape:
        u_res = u_res.reshape(lead_shape + (nspec2,))
        v_res = v_res.reshape(lead_shape + (nspec2,))
    return u_res, v_res


def lam_spectral_filter(
    values: np.ndarray,
    *,
    dx: float,
    dy: float,
    nmsmax: int,
    nsmax: int,
    kind: str = "elliptic",
    cutoff: float = 0.7,
    exponent: float = 1.0,
    order: float = 4.0,
    strength: float = 36.0,
    weights: np.ndarray | None = None,
    num_threads: int | None = None,
) -> np.ndarray:
    """Apply fused grid-space 2D LAM elliptic/Gaussian/exponential/custom spectral filter."""
    arr = np.asarray(values)
    if arr.ndim < 2:
        raise ValueError("lam_spectral_filter expects at least 2D array (..., ny, nx)")
    arr_c, work_dtype = _ensure_c_spectral(arr)
    lead_shape = arr_c.shape[:-2]
    ny, nx = arr_c.shape[-2], arr_c.shape[-1]
    backend = _import_helmholtz_backend()
    inp = arr_c if not lead_shape else arr_c.reshape((-1, ny, nx))
    with scoped_threads(num_threads):
        out = np.asarray(
            backend.lam_spectral_filter(
                inp,
                float(dx),
                float(dy),
                int(nmsmax),
                int(nsmax),
                kind=str(kind),
                cutoff=float(cutoff),
                exponent=float(exponent),
                order=float(order),
                strength=float(strength),
                weights=weights,
            ),
            dtype=work_dtype,
        )
    return out if not lead_shape else out.reshape(lead_shape + (ny, nx))


def lam_spectral_filter_coeffs(
    coefficients: np.ndarray,
    *,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    nmsmax: int,
    nsmax: int,
    kind: str = "elliptic",
    cutoff: float = 0.7,
    exponent: float = 1.0,
    order: float = 4.0,
    strength: float = 36.0,
    weights: np.ndarray | None = None,
    num_threads: int | None = None,
) -> np.ndarray:
    """Apply spectral-space 2D LAM filter to elliptic spectral coefficients."""
    arr = np.asarray(coefficients)
    if arr.ndim < 1:
        raise ValueError("lam_spectral_filter_coeffs expects at least 1D array (..., nspec2)")
    arr_c, work_dtype = _ensure_c_spectral(arr)
    lead_shape, nspec2 = arr_c.shape[:-1], arr_c.shape[-1]
    backend = _import_helmholtz_backend()
    inp = arr_c if not lead_shape else arr_c.reshape((-1, nspec2))
    with scoped_threads(num_threads):
        out = np.asarray(
            backend.lam_spectral_filter_coeffs(
                inp,
                int(nx),
                int(ny),
                float(dx),
                float(dy),
                int(nmsmax),
                int(nsmax),
                kind=str(kind),
                cutoff=float(cutoff),
                exponent=float(exponent),
                order=float(order),
                strength=float(strength),
                weights=weights,
            ),
            dtype=work_dtype,
        )
    return out if not lead_shape else out.reshape(lead_shape + (nspec2,))


def lam_spectral_norms(
    coefficients: np.ndarray,
    *,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    nmsmax: int,
    nsmax: int,
    num_threads: int | None = None,
) -> dict[str, float | np.ndarray]:
    """Compute exact Parseval L2 RMS, total energy, domain mean, and max amplitude for LAM spectra."""
    arr = np.asarray(coefficients)
    if arr.ndim < 1:
        raise ValueError("lam_spectral_norms expects at least 1D array (..., nspec2)")
    arr_c, _ = _ensure_c_spectral(arr)
    lead_shape, nspec2 = arr_c.shape[:-1], arr_c.shape[-1]
    backend = _import_helmholtz_backend()
    inp = arr_c if not lead_shape else arr_c.reshape((-1, nspec2))
    with scoped_threads(num_threads):
        raw = backend.lam_spectral_norms(inp, int(nx), int(ny), float(dx), float(dy), int(nmsmax), int(nsmax))
    if not lead_shape:
        return {k: float(v) for k, v in raw.items()}
    return {k: np.asarray(v, dtype=np.float64).reshape(lead_shape) for k, v in raw.items()}


class LamSpectralTransform:
    """Reusable biperiodic 2D LAM spectral transform handle (ECMWF ``ecTrans`` / ALADIN)."""

    def __init__(
        self,
        nx: int,
        ny: int,
        dx: float,
        dy: float,
        nmsmax: int | None = None,
        nsmax: int | None = None,
    ) -> None:
        self.nx = int(nx)
        self.ny = int(ny)
        self.dx = float(dx)
        self.dy = float(dy)
        self.nmsmax = self.nx // 2 if nmsmax is None else int(nmsmax)
        self.nsmax = self.ny // 2 if nsmax is None else int(nsmax)
        self.geometry = lam_geometry_info(self.nx, self.ny, self.dx, self.dy, self.nmsmax, self.nsmax)
        self.nx_ci = self.nx
        self.ny_ci = self.ny
        self.ex = 0
        self.ey = 0
        self.ezone_method = "boyd"
        self.boyd_scale: float | None = None

    @classmethod
    def with_ezone(
        cls,
        nx_ci: int,
        ny_ci: int,
        dx: float,
        dy: float,
        *,
        e_width: int | tuple[int, int] | None = None,
        target_shape: tuple[int, int] | None = None,
        method: str = "boyd",
        boyd_scale: float | None = None,
        fft_friendly: bool | None = None,
        nmsmax: int | None = None,
        nsmax: int | None = None,
    ) -> LamSpectralTransform:
        """Construct a :class:`LamSpectralTransform` on the bi-periodic ``C+I+E`` domain for a ``C+I`` grid."""
        from .lam_ezone import _canonical_method, _resolve_ezone_dims

        canon = _canonical_method(method)
        scale_arg = None if boyd_scale is None else float(boyd_scale)
        if scale_arg is not None and (not np.isfinite(scale_arg) or scale_arg <= 0.0):
            raise ValueError(f"boyd_scale must be finite and > 0, got {boyd_scale!r}")
        ey, ex, ny_ext, nx_ext = _resolve_ezone_dims(
            int(ny_ci),
            int(nx_ci),
            e_width=e_width,
            target_shape=target_shape,
            fft_friendly=fft_friendly,
        )
        obj = cls(nx_ext, ny_ext, dx, dy, nmsmax=nmsmax, nsmax=nsmax)
        obj.nx_ci = int(nx_ci)
        obj.ny_ci = int(ny_ci)
        obj.ex = int(ex)
        obj.ey = int(ey)
        obj.ezone_method = canon
        obj.boyd_scale = scale_arg
        return obj

    @property
    def ci_shape(self) -> tuple[int, int]:
        """Physical ``C+I`` spatial shape ``(ny_ci, nx_ci)``."""
        return (self.ny_ci, self.nx_ci)

    @property
    def ext_shape(self) -> tuple[int, int]:
        """Extended ``C+I+E`` spatial shape ``(ny, nx)``."""
        return (self.ny, self.nx)

    @property
    def ezone_width(self) -> tuple[int, int]:
        """E-zone width ``(ey, ex)``."""
        return (self.ey, self.ex)

    @property
    def nspec2(self) -> int:
        return int(self.geometry["nspec2"])

    @property
    def n_modes(self) -> int:
        return int(self.geometry["n_modes"])

    def fit(self, values: np.ndarray, *, num_threads: int | None = None) -> np.ndarray:
        return lam_fit(
            values,
            dx=self.dx,
            dy=self.dy,
            nmsmax=self.nmsmax,
            nsmax=self.nsmax,
            num_threads=num_threads,
        )

    def synthesis(self, coefficients: np.ndarray, *, num_threads: int | None = None) -> np.ndarray:
        return lam_synthesis(
            coefficients,
            nx=self.nx,
            ny=self.ny,
            dx=self.dx,
            dy=self.dy,
            nmsmax=self.nmsmax,
            nsmax=self.nsmax,
            num_threads=num_threads,
        )

    def derivatives(self, values: np.ndarray, *, num_threads: int | None = None) -> tuple[np.ndarray, np.ndarray]:
        return lam_derivatives(
            values,
            dx=self.dx,
            dy=self.dy,
            nmsmax=self.nmsmax,
            nsmax=self.nsmax,
            num_threads=num_threads,
        )

    def derivatives_spectral(
        self, coefficients: np.ndarray, *, num_threads: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        return lam_derivatives_spectral(
            coefficients,
            nx=self.nx,
            ny=self.ny,
            dx=self.dx,
            dy=self.dy,
            nmsmax=self.nmsmax,
            nsmax=self.nsmax,
            num_threads=num_threads,
        )

    def uv_to_vordiv(
        self, u_spec: np.ndarray, v_spec: np.ndarray, *, num_threads: int | None = None
    ) -> tuple[np.ndarray, np.ndarray, float | np.ndarray, float | np.ndarray]:
        return lam_uv_to_vordiv(
            u_spec,
            v_spec,
            nx=self.nx,
            ny=self.ny,
            dx=self.dx,
            dy=self.dy,
            nmsmax=self.nmsmax,
            nsmax=self.nsmax,
            num_threads=num_threads,
        )

    def vordiv_to_uv(
        self,
        vor_spec: np.ndarray,
        div_spec: np.ndarray,
        *,
        mean_u=None,
        mean_v=None,
        num_threads: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        return lam_vordiv_to_uv(
            vor_spec,
            div_spec,
            nx=self.nx,
            ny=self.ny,
            dx=self.dx,
            dy=self.dy,
            nmsmax=self.nmsmax,
            nsmax=self.nsmax,
            mean_u=mean_u,
            mean_v=mean_v,
            num_threads=num_threads,
        )

    def filter(
        self,
        values: np.ndarray,
        *,
        kind: str = "elliptic",
        cutoff: float = 0.7,
        exponent: float = 1.0,
        order: float = 4.0,
        strength: float = 36.0,
        weights: np.ndarray | None = None,
        num_threads: int | None = None,
    ) -> np.ndarray:
        return lam_spectral_filter(
            values,
            dx=self.dx,
            dy=self.dy,
            nmsmax=self.nmsmax,
            nsmax=self.nsmax,
            kind=kind,
            cutoff=cutoff,
            exponent=exponent,
            order=order,
            strength=strength,
            weights=weights,
            num_threads=num_threads,
        )

    def filter_coeffs(
        self,
        coefficients: np.ndarray,
        *,
        kind: str = "elliptic",
        cutoff: float = 0.7,
        exponent: float = 1.0,
        order: float = 4.0,
        strength: float = 36.0,
        weights: np.ndarray | None = None,
        num_threads: int | None = None,
    ) -> np.ndarray:
        return lam_spectral_filter_coeffs(
            coefficients,
            nx=self.nx,
            ny=self.ny,
            dx=self.dx,
            dy=self.dy,
            nmsmax=self.nmsmax,
            nsmax=self.nsmax,
            kind=kind,
            cutoff=cutoff,
            exponent=exponent,
            order=order,
            strength=strength,
            weights=weights,
            num_threads=num_threads,
        )

    def norms(
        self, coefficients: np.ndarray, *, num_threads: int | None = None
    ) -> dict[str, float | np.ndarray]:
        return lam_spectral_norms(
            coefficients,
            nx=self.nx,
            ny=self.ny,
            dx=self.dx,
            dy=self.dy,
            nmsmax=self.nmsmax,
            nsmax=self.nsmax,
            num_threads=num_threads,
        )

    def extend_ezone(
        self,
        values,
        *,
        method: str | None = None,
        boyd_scale: float | None = None,
        dims: tuple[str, str] | None = None,
    ):
        """Extend a ``C+I`` field to this transform's bi-periodic ``C+I+E`` shape ``(ny, nx)``."""
        from .lam_ezone import lam_extend_ezone

        return lam_extend_ezone(
            values,
            target_shape=(self.ny, self.nx),
            method=self.ezone_method if method is None else method,
            boyd_scale=self.boyd_scale if boyd_scale is None else boyd_scale,
            fft_friendly=False,
            dims=dims,
        )

    def crop_ci(
        self,
        values,
        ci_shape: tuple[int, int] | None = None,
        *,
        offset: tuple[int, int] = (0, 0),
        dims: tuple[str, str] | None = None,
    ):
        """Crop a ``C+I+E`` field back to ``ci_shape`` (defaulting to ``self.ci_shape``)."""
        from .lam_ezone import lam_crop_ci_domain

        return lam_crop_ci_domain(
            values,
            ci_shape=self.ci_shape if ci_shape is None else ci_shape,
            offset=offset,
            dims=dims,
        )

    def filter_ci(
        self,
        values,
        *,
        kind: str = "elliptic",
        cutoff: float = 0.7,
        exponent: float = 1.0,
        order: float = 4.0,
        strength: float = 36.0,
        weights: np.ndarray | None = None,
        method: str | None = None,
        boyd_scale: float | None = None,
        dims: tuple[str, str] | None = None,
        num_threads: int | None = None,
    ):
        """End-to-end non-periodic regional filtering: ``extend_ezone -> filter -> crop_ci``."""
        from ._xarray_compat import import_xarray, is_dataarray
        from .lam_ezone import _detect_spatial_dims, lam_crop_ci_domain, lam_extend_ezone
        from .metadata import append_history

        use_method = self.ezone_method if method is None else method
        use_scale = self.boyd_scale if boyd_scale is None else boyd_scale

        if is_dataarray(values):
            xr = import_xarray()
            da = values
            y_dim, x_dim = _detect_spatial_dims(da, dims=dims, attrs_hint=False)
            orig_dims = tuple(da.dims)
            lead_dims = tuple(d for d in orig_dims if d not in (y_dim, x_dim))
            ordered_dims = lead_dims + (y_dim, x_dim)
            da_ord = da if ordered_dims == orig_dims else da.transpose(*ordered_dims)
            ci_out = self.filter_ci(
                da_ord.data,
                kind=kind,
                cutoff=cutoff,
                exponent=exponent,
                order=order,
                strength=strength,
                weights=weights,
                method=use_method,
                boyd_scale=use_scale,
                num_threads=num_threads,
            )
            attrs = append_history(
                da.attrs,
                f"fullpos LamSpectralTransform.filter_ci kind={kind} ezone={use_method}",
            )
            out_da = xr.DataArray(
                ci_out,
                dims=ordered_dims,
                coords=da_ord.coords,
                name=da.name,
                attrs=attrs,
            )
            return out_da if ordered_dims == orig_dims else out_da.transpose(*orig_dims)

        if is_dask_array(values):
            import dask.array as dask_da

            if values.ndim < 2:
                raise ValueError("filter_ci expects at least a 2D array (..., ny, nx)")
            d_in = values.rechunk({values.ndim - 2: -1, values.ndim - 1: -1})
            out_dtype = np.dtype(np.float32) if d_in.dtype == np.float32 else np.dtype(np.float64)

            def _filter_ci_blk(blk: np.ndarray) -> np.ndarray:
                return self.filter_ci(
                    np.asarray(blk),
                    kind=kind,
                    cutoff=cutoff,
                    exponent=exponent,
                    order=order,
                    strength=strength,
                    weights=weights,
                    method=use_method,
                    boyd_scale=use_scale,
                    num_threads=num_threads,
                )

            return dask_da.map_blocks(
                _filter_ci_blk,
                d_in,
                chunks=d_in.chunks,
                dtype=out_dtype,
                meta=np.empty((), dtype=out_dtype),
            )

        arr = np.asarray(values)
        if arr.ndim < 2:
            raise ValueError("filter_ci expects at least a 2D array (..., ny, nx)")
        ny_in, nx_in = int(arr.shape[-2]), int(arr.shape[-1])
        ext = lam_extend_ezone(
            arr,
            target_shape=(self.ny, self.nx),
            method=use_method,
            boyd_scale=use_scale,
            fft_friendly=False,
        )
        filt_ext = self.filter(
            ext,
            kind=kind,
            cutoff=cutoff,
            exponent=exponent,
            order=order,
            strength=strength,
            weights=weights,
            num_threads=num_threads,
        )
        return lam_crop_ci_domain(filt_ext, (ny_in, nx_in))

    def derivatives_ci(
        self,
        values,
        *,
        method: str | None = None,
        boyd_scale: float | None = None,
        dims: tuple[str, str] | None = None,
        num_threads: int | None = None,
    ):
        """End-to-end non-periodic regional spectral derivatives: ``extend_ezone -> derivatives -> crop_ci``."""
        from ._xarray_compat import import_xarray, is_dataarray
        from .lam_ezone import _detect_spatial_dims, lam_crop_ci_domain, lam_extend_ezone
        from .metadata import append_history

        use_method = self.ezone_method if method is None else method
        use_scale = self.boyd_scale if boyd_scale is None else boyd_scale

        if is_dataarray(values):
            xr = import_xarray()
            da = values
            y_dim, x_dim = _detect_spatial_dims(da, dims=dims, attrs_hint=False)
            orig_dims = tuple(da.dims)
            lead_dims = tuple(d for d in orig_dims if d not in (y_dim, x_dim))
            ordered_dims = lead_dims + (y_dim, x_dim)
            da_ord = da if ordered_dims == orig_dims else da.transpose(*ordered_dims)
            dx_ci, dy_ci = self.derivatives_ci(
                da_ord.data,
                method=use_method,
                boyd_scale=use_scale,
                num_threads=num_threads,
            )
            attrs = append_history(
                da.attrs,
                f"fullpos LamSpectralTransform.derivatives_ci ezone={use_method}",
            )
            out_dx = xr.DataArray(
                dx_ci,
                dims=ordered_dims,
                coords=da_ord.coords,
                name=None if da.name is None else f"d{da.name}_dx",
                attrs=attrs,
            )
            out_dy = xr.DataArray(
                dy_ci,
                dims=ordered_dims,
                coords=da_ord.coords,
                name=None if da.name is None else f"d{da.name}_dy",
                attrs=attrs,
            )
            if ordered_dims != orig_dims:
                out_dx = out_dx.transpose(*orig_dims)
                out_dy = out_dy.transpose(*orig_dims)
            return out_dx, out_dy

        if is_dask_array(values):
            import dask.array as dask_da

            if values.ndim < 2:
                raise ValueError("derivatives_ci expects at least a 2D array (..., ny, nx)")
            d_in = values.rechunk({values.ndim - 2: -1, values.ndim - 1: -1})
            out_dtype = np.dtype(np.float32) if d_in.dtype == np.float32 else np.dtype(np.float64)

            def _deriv_ci_blk(blk: np.ndarray) -> np.ndarray:
                dx_b, dy_b = self.derivatives_ci(
                    np.asarray(blk),
                    method=use_method,
                    boyd_scale=use_scale,
                    num_threads=num_threads,
                )
                return np.stack([dx_b, dy_b], axis=0)

            stacked = dask_da.map_blocks(
                _deriv_ci_blk,
                d_in,
                new_axis=0,
                chunks=((2,), *d_in.chunks),
                dtype=out_dtype,
                meta=np.empty((), dtype=out_dtype),
            )
            return stacked[0], stacked[1]

        arr = np.asarray(values)
        if arr.ndim < 2:
            raise ValueError("derivatives_ci expects at least a 2D array (..., ny, nx)")
        ny_in, nx_in = int(arr.shape[-2]), int(arr.shape[-1])
        ext = lam_extend_ezone(
            arr,
            target_shape=(self.ny, self.nx),
            method=use_method,
            boyd_scale=use_scale,
            fft_friendly=False,
        )
        df_dx_ext, df_dy_ext = self.derivatives(ext, num_threads=num_threads)
        return (
            lam_crop_ci_domain(df_dx_ext, (ny_in, nx_in)),
            lam_crop_ci_domain(df_dy_ext, (ny_in, nx_in)),
        )

    def vordiv_ci(
        self,
        u,
        v,
        *,
        method: str | None = None,
        boyd_scale: float | None = None,
        dims: tuple[str, str] | None = None,
        num_threads: int | None = None,
    ):
        """End-to-end non-periodic regional wind vorticity/divergence: ``extend_ezone -> EUVTVD -> synthesis -> crop_ci``."""
        from ._xarray_compat import import_xarray, is_dataarray
        from .lam_ezone import _detect_spatial_dims, lam_crop_ci_domain, lam_extend_ezone
        from .metadata import append_history

        use_method = self.ezone_method if method is None else method
        use_scale = self.boyd_scale if boyd_scale is None else boyd_scale

        if is_dataarray(u) or is_dataarray(v):
            if not (is_dataarray(u) and is_dataarray(v)):
                raise ValueError("u and v must both be xarray.DataArray or both be NumPy arrays")
            xr = import_xarray()
            y_dim, x_dim = _detect_spatial_dims(u, dims=dims, attrs_hint=False)
            orig_dims = tuple(u.dims)
            if tuple(v.dims) != orig_dims or u.shape != v.shape:
                raise ValueError("u and v DataArrays must have identical dims and shape")
            lead_dims = tuple(d for d in orig_dims if d not in (y_dim, x_dim))
            ordered_dims = lead_dims + (y_dim, x_dim)
            u_ord = u if ordered_dims == orig_dims else u.transpose(*ordered_dims)
            v_ord = v if ordered_dims == orig_dims else v.transpose(*ordered_dims)
            vor_ci, div_ci = self.vordiv_ci(
                u_ord.data,
                v_ord.data,
                method=use_method,
                boyd_scale=use_scale,
                num_threads=num_threads,
            )
            base_attrs = append_history(
                u.attrs,
                f"fullpos LamSpectralTransform.vordiv_ci ezone={use_method}",
            )
            vor_da = xr.DataArray(
                vor_ci,
                dims=ordered_dims,
                coords=u_ord.coords,
                name="vorticity",
                attrs={**base_attrs, "units": "s-1", "standard_name": "atmosphere_relative_vorticity"},
            )
            div_da = xr.DataArray(
                div_ci,
                dims=ordered_dims,
                coords=u_ord.coords,
                name="divergence",
                attrs={**base_attrs, "units": "s-1", "standard_name": "divergence_of_wind"},
            )
            if ordered_dims != orig_dims:
                vor_da = vor_da.transpose(*orig_dims)
                div_da = div_da.transpose(*orig_dims)
            return vor_da, div_da

        if is_dask_array(u) or is_dask_array(v):
            import dask.array as dask_da

            u_d_in = u if is_dask_array(u) else dask_da.from_array(np.asarray(u))
            v_d_in = v if is_dask_array(v) else dask_da.from_array(np.asarray(v))
            if u_d_in.ndim < 2 or u_d_in.shape != v_d_in.shape:
                raise ValueError("vordiv_ci expects u and v with identical >=2D shapes (..., ny, nx)")
            h_spec = {u_d_in.ndim - 2: -1, u_d_in.ndim - 1: -1}
            u_d = u_d_in.rechunk(h_spec)
            v_d = v_d_in.rechunk(u_d.chunks)
            out_dtype = (
                np.dtype(np.float32)
                if (u_d.dtype == np.float32 and v_d.dtype == np.float32)
                else np.dtype(np.float64)
            )

            def _vordiv_ci_blk(ub: np.ndarray, vb: np.ndarray) -> np.ndarray:
                vor_b, div_b = self.vordiv_ci(
                    np.asarray(ub),
                    np.asarray(vb),
                    method=use_method,
                    boyd_scale=use_scale,
                    num_threads=num_threads,
                )
                return np.stack([vor_b, div_b], axis=0)

            stacked = dask_da.map_blocks(
                _vordiv_ci_blk,
                u_d,
                v_d,
                new_axis=0,
                chunks=((2,), *u_d.chunks),
                dtype=out_dtype,
                meta=np.empty((), dtype=out_dtype),
            )
            return stacked[0], stacked[1]

        u_arr = np.asarray(u)
        v_arr = np.asarray(v)
        if u_arr.ndim < 2 or u_arr.shape != v_arr.shape:
            raise ValueError("vordiv_ci expects u and v with identical >=2D shapes (..., ny, nx)")
        ny_in, nx_in = int(u_arr.shape[-2]), int(u_arr.shape[-1])
        u_ext = lam_extend_ezone(
            u_arr,
            target_shape=(self.ny, self.nx),
            method=use_method,
            boyd_scale=use_scale,
            fft_friendly=False,
        )
        v_ext = lam_extend_ezone(
            v_arr,
            target_shape=(self.ny, self.nx),
            method=use_method,
            boyd_scale=use_scale,
            fft_friendly=False,
        )
        vor_spec, div_spec, _, _ = self.uv_to_vordiv(
            self.fit(u_ext, num_threads=num_threads),
            self.fit(v_ext, num_threads=num_threads),
            num_threads=num_threads,
        )
        return (
            lam_crop_ci_domain(self.synthesis(vor_spec, num_threads=num_threads), (ny_in, nx_in)),
            lam_crop_ci_domain(self.synthesis(div_spec, num_threads=num_threads), (ny_in, nx_in)),
        )


def _resolve_healpix_grid(grid):
    from .grids import parse_healpix_grid

    return parse_healpix_grid(grid)


def healpix_synthesis(
    coefficients: np.ndarray,
    target_grid,
    *,
    ntrunc: int | None = None,
    axis: int = -1,
    num_threads: int | None = None,
) -> np.ndarray:
    """Synthesize scalar spherical harmonic coefficients onto a HEALPix grid (``H<N>`` / ``HN<N>``)."""
    hp = _resolve_healpix_grid(target_grid)
    arr = np.asarray(coefficients)
    if arr.ndim == 0:
        raise ValueError("coefficients must have at least one dimension")
    ax = int(axis) + arr.ndim if int(axis) < 0 else int(axis)
    if ax < 0 or ax >= arr.ndim:
        raise ValueError("axis is out of bounds")
    moved = np.moveaxis(arr, ax, -1) if ax != arr.ndim - 1 else arr
    moved_c, work_dtype = _ensure_c_spectral(moved)
    lead_shape, nspec2 = moved_c.shape[:-1], moved_c.shape[-1]
    trunc = _default_coefficient_ntrunc(ntrunc, nspec2)
    backend = _import_helmholtz_backend()
    inp = moved_c if not lead_shape else moved_c.reshape((-1, nspec2))
    with scoped_threads(num_threads):
        out = np.asarray(
            backend.healpix_synthesis(inp, hp.nside, int(trunc), order=hp.order),
            dtype=work_dtype,
        )
    reshaped = out if not lead_shape else out.reshape(lead_shape + (hp.npoints,))
    return np.moveaxis(reshaped, -1, ax) if ax != arr.ndim - 1 else reshaped


def healpix_vordiv_synthesis(
    vorticity: np.ndarray,
    divergence: np.ndarray,
    target_grid,
    *,
    ntrunc: int | None = None,
    axis: int = -1,
    num_threads: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize horizontal wind ``(u, v)`` on a HEALPix grid from spectral ``(vorticity, divergence)``."""
    hp = _resolve_healpix_grid(target_grid)
    vor_arr = np.asarray(vorticity)
    div_arr = np.asarray(divergence)
    if vor_arr.shape != div_arr.shape or vor_arr.ndim == 0:
        raise ValueError("vorticity and divergence must have identical >=1D shapes")
    ax = int(axis) + vor_arr.ndim if int(axis) < 0 else int(axis)
    if ax < 0 or ax >= vor_arr.ndim:
        raise ValueError("axis is out of bounds")
    vor_m = np.moveaxis(vor_arr, ax, -1) if ax != vor_arr.ndim - 1 else vor_arr
    div_m = np.moveaxis(div_arr, ax, -1) if ax != div_arr.ndim - 1 else div_arr
    work_dtype = (
        np.dtype(np.float32)
        if vor_m.dtype == np.float32 and div_m.dtype == np.float32
        else np.dtype(np.float64)
    )
    vor_c = vor_m if (vor_m.dtype == work_dtype and vor_m.flags.c_contiguous) else np.ascontiguousarray(vor_m, dtype=work_dtype)
    div_c = div_m if (div_m.dtype == work_dtype and div_m.flags.c_contiguous) else np.ascontiguousarray(div_m, dtype=work_dtype)
    lead_shape, nspec2 = vor_c.shape[:-1], vor_c.shape[-1]
    trunc = _default_coefficient_ntrunc(ntrunc, nspec2)
    nfld = 1 if not lead_shape else int(np.prod(lead_shape))
    backend = _import_helmholtz_backend()
    vor_in = vor_c if not lead_shape else vor_c.reshape((nfld, nspec2))
    div_in = div_c if not lead_shape else div_c.reshape((nfld, nspec2))
    with scoped_threads(num_threads):
        uv = np.asarray(
            backend.healpix_vordiv_synthesis(vor_in, div_in, hp.nside, int(trunc), order=hp.order),
            dtype=work_dtype,
        )
    u = uv[:nfld].reshape(lead_shape + (hp.npoints,))
    v = uv[nfld:].reshape(lead_shape + (hp.npoints,))
    if ax != vor_arr.ndim - 1:
        u = np.moveaxis(u, -1, ax)
        v = np.moveaxis(v, -1, ax)
    return u, v


def healpix_fit(
    values: np.ndarray,
    source_grid,
    *,
    ntrunc: int | None = None,
    niter: int | None = None,
    axis: int = -1,
    num_threads: int | None = None,
) -> np.ndarray:
    """Direct spherical harmonic analysis from a HEALPix grid (``H<N>`` / ``HN<N>`` -> ``SH(T_max)``)."""
    hp = _resolve_healpix_grid(source_grid)
    arr = np.asarray(values)
    if arr.ndim == 0:
        raise ValueError("values must have at least one dimension")
    ax = int(axis) + arr.ndim if int(axis) < 0 else int(axis)
    if ax < 0 or ax >= arr.ndim:
        raise ValueError("axis is out of bounds")
    moved = np.moveaxis(arr, ax, -1) if ax != arr.ndim - 1 else arr
    moved_c, work_dtype = _ensure_c_spectral(moved)
    lead_shape, npix = moved_c.shape[:-1], moved_c.shape[-1]
    if npix != hp.npoints:
        raise ValueError(f"values axis length {npix} does not match {hp.name} npix {hp.npoints}")
    trunc = 2 * hp.nside if ntrunc is None else int(ntrunc)
    backend = _import_helmholtz_backend()
    inp = moved_c if not lead_shape else moved_c.reshape((-1, npix))
    with scoped_threads(num_threads):
        out = np.asarray(
            backend.healpix_fit(
                inp,
                hp.nside,
                trunc,
                order=hp.order,
                niter=None if niter is None else int(niter),
            ),
            dtype=work_dtype,
        )
    reshaped = out if not lead_shape else out.reshape(lead_shape + (out.shape[-1],))
    return np.moveaxis(reshaped, -1, ax) if ax != arr.ndim - 1 else reshaped


_LAZY_FILTER_EXPORTS = {
    "bandpass_spectral_filter": (".filters.spectral", "bandpass_spectral_filter"),
    "cesaro_filter_profile": (".filters.profiles", "cesaro_filter_profile"),
    "cesaro_summation_filter": (".filters.spectral", "cesaro_summation_filter"),
    "lam_crop_ci_domain": (".lam_ezone", "lam_crop_ci_domain"),
    "lam_extend_ezone": (".lam_ezone", "lam_extend_ezone"),
    "lam_next_fft_size": (".lam_ezone", "lam_next_fft_size"),
    "schmidt_coordinates": (".schmidt", "schmidt_coordinates"),
    "schmidt_map_factor": (".schmidt", "schmidt_map_factor"),
    "schmidt_rotate_winds": (".schmidt", "schmidt_rotate_winds"),
    "schmidt_spectral_fit": (".schmidt", "schmidt_spectral_fit"),
    "schmidt_spectral_regrid": (".schmidt", "schmidt_spectral_regrid"),
    "schmidt_spectral_regrid_vector": (".schmidt", "schmidt_spectral_regrid_vector"),
    "schmidt_spectral_synthesis": (".schmidt", "schmidt_spectral_synthesis"),
}

if TYPE_CHECKING:
    from .filters.profiles import (
        cesaro_filter_profile as cesaro_filter_profile,
    )
    from .filters.spectral import (
        bandpass_spectral_filter as bandpass_spectral_filter,
        cesaro_summation_filter as cesaro_summation_filter,
    )
    from .lam_ezone import (
        lam_crop_ci_domain as lam_crop_ci_domain,
        lam_extend_ezone as lam_extend_ezone,
        lam_next_fft_size as lam_next_fft_size,
    )
    from .schmidt import (
        schmidt_coordinates as schmidt_coordinates,
        schmidt_map_factor as schmidt_map_factor,
        schmidt_rotate_winds as schmidt_rotate_winds,
        schmidt_spectral_fit as schmidt_spectral_fit,
        schmidt_spectral_regrid as schmidt_spectral_regrid,
        schmidt_spectral_regrid_vector as schmidt_spectral_regrid_vector,
        schmidt_spectral_synthesis as schmidt_spectral_synthesis,
    )


def __getattr__(name: str) -> Any:
    target = _LAZY_FILTER_EXPORTS.get(name)
    if target is not None:
        from importlib import import_module

        mod_rel, attr_name = target
        value = getattr(import_module(mod_rel, __package__), attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
