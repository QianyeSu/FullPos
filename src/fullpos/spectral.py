"""Global Gaussian, biperiodic LAM (``etrans``), and HEALPix spherical harmonic transforms.

Implements Pure-Rust accelerated ECMWF ``ecTrans`` / OpenIFS CY49R1 spectral
transforms, Helmholtz wind decomposition (``FPUV2KP``), spectral norms
(``SPECNORM``), 2D kinetic energy spectra, biperiodic LAM transforms with E-zone
extension, and HEALPix synthesis/fit.

Conventions & contracts:
- **Spectral layout**: ECTRANS triangular storage of length
  ``nspec2 = (ntrunc + 1) * (ntrunc + 2)``, packed outer ``m = 0..ntrunc`` and
  inner ``n = m..ntrunc`` with interleaved ``(re, im)`` pairs (``im == 0`` for
  zonal wavenumber ``m = 0``), under IFS normalization
  ``0.5 * integral_{-1}^{1} [P_n^m(mu)]^2 dmu = 1`` without Condon-Shortley phase.
- **Truncation rules**: When ``ntrunc=None``, global Gaussian transforms default to
  the linear grid truncation ``grid.n - 1`` (e.g., ``T479`` on ``F480``).
  Explicit ``ntrunc`` may exceed ``grid.n - 1`` up to the Gaussian transform limit
  ``min(nlat - 1, max_nlon // 2 - 1)`` (e.g., ``T639`` on ``F480``).
- **Vorticity/divergence sign conventions**: Relative vorticity ``zeta`` is positive
  cyclonic in the Northern Hemisphere (``zeta = k_hat . (nabla x u)``) and
  horizontal divergence is ``D = nabla . u``.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from ._grid_utils import (
    _chunk_slices,
    _horizontal_shape,
    _move_horizontal_to_end,
    _native_pl,
)
from ._resource_budget import (
    OperatorCostProfile,
    _validate_chunk_size_arg,
    can_monolithic_auto_slab,
    has_explicit_slab_override,
    map_blocks_with_context,
    probe_hardware_snapshot,
    resolve_slab_chunk_size,
    scoped_threads,
)
from ._spectral_common import (
    _default_fit_ntrunc,
    _default_ntrunc,
    _ensure_grid,
    _has_nonfinite as _has_nonfinite,
    _infer_ntrunc_from_nspec2,
    _max_gaussian_ntrunc as _max_gaussian_ntrunc,
    _normalize_missing_policy,
    _nspec2_from_ntrunc,
    _validate_grid_batch,
)
from ._xarray_compat import is_dask_array
from .errors import (
    FullposBackendError,
    FullposNotImplementedError,
    FullposNumericalError,
    FullposTypeError,
    FullposValueError,
)
from .grids import GaussianGrid
from .native import add_native_runtime_dir, native_runtime_info

_NATIVE_STATUS_LOCK = threading.Lock()
_NATIVE_FAILURE: Exception | None = None
_NATIVE_LAST_OK = False
_NATIVE_BACKEND = None
_HELMHOLTZ_BACKEND = None
_PASSTHROUGH_CALLER_ERRORS = (
    ValueError,
    TypeError,
    FullposValueError,
    FullposTypeError,
    FullposNumericalError,
    FullposNotImplementedError,
)


def _slab_ranges(
    nlev: int, chunk_size: int, *, bottom_up: bool = False
) -> list[tuple[int, int]]:
    """Return contiguous ``(k_start, k_stop)`` level slab ranges, optionally bottom-up."""
    if nlev <= 0:
        return []
    if not bottom_up:
        return [
            (start, min(start + chunk_size, nlev))
            for start in range(0, nlev, chunk_size)
        ]
    ranges: list[tuple[int, int]] = []
    stop = nlev
    while stop > 0:
        start = max(0, stop - chunk_size)
        ranges.append((start, stop))
        stop = start
    return ranges


def _normalize_spectral_axis(
    arr: np.ndarray,
    axis: int | tuple[int, ...],
    *,
    label: str = "coefficients",
) -> tuple[np.ndarray, tuple[int, ...], int, int]:
    """Move ``axis`` to the trailing dimension without copying contiguous data."""
    if arr.ndim == 0:
        raise ValueError(f"{label} must have at least one dimension")
    if isinstance(axis, tuple):
        raise ValueError("spectral axis must be an integer")
    coeff_axis = int(axis) + arr.ndim if int(axis) < 0 else int(axis)
    if coeff_axis < 0 or coeff_axis >= arr.ndim:
        raise ValueError("axis is out of bounds")
    moved = arr if coeff_axis == arr.ndim - 1 else np.moveaxis(arr, coeff_axis, -1)
    return moved, moved.shape[:-1], moved.shape[-1], coeff_axis


def _ensure_work_contiguous(arr: np.ndarray, work_dtype: np.dtype[Any]) -> np.ndarray:
    """Return a C-contiguous view/copy in ``work_dtype``."""
    if arr.dtype == work_dtype and arr.flags.c_contiguous:
        return arr
    return np.ascontiguousarray(arr, dtype=work_dtype)


def _resolve_spectral_native_fn(_ectrans: Any, name: str) -> Any | None:
    """Resolve an optional native spectral entry point from ``_ectrans`` or ``_fullpos_rs``."""
    fn = getattr(_ectrans, name, None)
    if fn is not None:
        return fn
    if getattr(_ectrans, "__name__", None) == "fullpos._ectrans":
        try:
            from . import _fullpos_rs
        except Exception:
            return None
        return getattr(_fullpos_rs, name, None)
    return None


def _analytic_spectral_plan_footprint_bytes(pl: np.ndarray, ntrunc: int) -> int:
    """Analytic fallback estimating ``SpectralPlan`` bytes when native probe is unavailable."""
    nloen = [max(0, int(x)) for x in np.asarray(pl, dtype=np.int64).tolist()]
    ndgl = len(nloen)
    ndgnh = ndgl // 2
    nsmax = max(0, int(ntrunc))
    nsmaxlin = max(0, ndgl - 1)
    is_reduced = len(set(nloen)) > 1
    nmen_nh = [0] * ndgnh
    if nsmax >= nsmaxlin or not is_reduced:
        for jgl in range(ndgnh):
            nmen_nh[jgl] = min(nsmax, max(0, nloen[jgl] - 1) // 2)
    elif ndgnh > 0:
        is_quadratic = nsmax >= (ndgl * 2) // 3 - 1
        q_factor = float((3 * (nsmaxlin - nsmax)) // ndgl) if is_quadratic else 1.0
        denom_z = float(4 * ndgl + 2)
        denom_corr = 8.0 * float(ndgl) * float(ndgl)

        def _eval_row(jgl: int) -> int:
            z = float(4 * (jgl + 1) - 1) * math.pi / denom_z
            colat = z + 1.0 / (math.tan(z) * denom_corr)
            sin_c = math.sin(colat)
            r1mu2 = sin_c * sin_c
            if is_quadratic:
                return int(float(max(0, nloen[jgl] - 1)) / (2.0 + q_factor * r1mu2))
            return max(0, int(float(max(0, nloen[jgl] - 1)) / (2.0 + r1mu2)) - 1)

        nmen_nh[0] = min(nsmax, _eval_row(0))
        for jgl in range(1, ndgnh):
            nmen_nh[jgl] = min(nsmax, max(nmen_nh[jgl - 1], _eval_row(jgl)))

    freq = [0] * (nsmax + 1)
    for n in nmen_nh:
        freq[min(n, nsmax)] += 1
    active = 0
    legendre_elems = 0
    for m in range(nsmax, -1, -1):
        active += freq[m]
        legendre_elems += active * (nsmax - m + 2)
    legendre_bytes = legendre_elems * 8 + ndgnh * 8 + (nsmax + 1) * 8
    repsnm_len = ((nsmax + 1) * (nsmax + 6)) // 2
    geometry_bytes = (ndgl * 3 + ndgnh + (nsmax + 1) * 5) * 8 + (
        ndgl + 2 * (nsmax + 3) + repsnm_len
    ) * 8
    quadrature_bytes = 8 * ndgl * 8
    uniq = sorted(set(nloen))
    fft_bytes = len(uniq) * 8 + ndgl * 32 + sum(uniq) * 32
    return int(legendre_bytes + geometry_bytes + quadrature_bytes + fft_bytes)


def _spectral_operator_cost_profile(
    _ectrans: Any,
    target_grid: GaussianGrid,
    pl: np.ndarray,
    ntrunc: int,
    *,
    name: str,
    n_active_fields: int = 1,
    inner_planes: int = 1,
) -> OperatorCostProfile:
    """Build an :class:`OperatorCostProfile` for spectral synthesis / transform planning."""
    probe_fn = _resolve_spectral_native_fn(_ectrans, "spectral_plan_footprint_bytes")
    fixed_table_bytes: int | None = None
    if probe_fn is not None:
        try:
            fixed_table_bytes = int(probe_fn(pl, int(ntrunc)))
        except Exception:
            fixed_table_bytes = None
    if fixed_table_bytes is None:
        fixed_table_bytes = _analytic_spectral_plan_footprint_bytes(pl, int(ntrunc))

    try:
        from ._runtime_config import get_runtime_config

        cfg_fourier = int(
            getattr(get_runtime_config(), "fourier_scratch_bytes", 256 * 1024 * 1024)
        )
    except Exception:
        cfg_fourier = 256 * 1024 * 1024

    per_level_fourier = (
        max(1, int(target_grid.nlat))
        * 16
        * max(1, int(n_active_fields))
        * max(1, int(inner_planes))
    )
    fourier_scratch_per_level = min(per_level_fourier, max(1, cfg_fourier // 64))
    est_fourier_cap = min(
        cfg_fourier,
        max(1, int(target_grid.nlat))
        * max(1, int(ntrunc) + 1)
        * 16
        * max(1, int(n_active_fields)),
    )
    return OperatorCostProfile(
        name=name,
        fixed_table_bytes=max(0, int(fixed_table_bytes)),
        scratch_bytes_per_unit=int(fourier_scratch_per_level),
        output_state_bytes=int(est_fourier_cap),
        optimal_min_batch=16,
        optimal_max_batch=64,
        batch_axis_kind="level",
    )


def _spectral_coeffs_cost_profile(
    ntrunc: int,
    itemsize: int,
    *,
    name: str,
    n_active_fields: int = 1,
) -> OperatorCostProfile:
    """Build an :class:`OperatorCostProfile` for pure spectral-coefficient kernels."""
    nspec2 = _nspec2_from_ntrunc(ntrunc)
    return OperatorCostProfile(
        name=name,
        fixed_table_bytes=max(1, (int(ntrunc) + 1) * 8),
        scratch_bytes_per_unit=max(
            1, nspec2 * max(1, int(itemsize)) * max(1, int(n_active_fields))
        ),
        output_state_bytes=0,
        optimal_min_batch=16,
        optimal_max_batch=64,
        batch_axis_kind="level",
    )


def _lam_operator_cost_profile(
    nx: int,
    ny: int,
    nmsmax: int,
    nsmax: int,
    itemsize: int,
    *,
    name: str,
    n_active_fields: int = 1,
    cols_per_unit: int | None = None,
) -> OperatorCostProfile:
    """Build an :class:`OperatorCostProfile` for 2D biperiodic LAM spectral operators."""
    n_modes_est = max(1, (int(nmsmax) + 1) * (int(nsmax) + 1))
    fixed_table_bytes = n_modes_est * 32 + (int(nx) + int(ny)) * 32
    unit_cols = (
        (int(ny) * int(nx)) if cols_per_unit is None else max(1, int(cols_per_unit))
    )
    scratch = max(
        1,
        (unit_cols + n_modes_est * 2)
        * max(1, int(itemsize))
        * max(1, int(n_active_fields)),
    )
    return OperatorCostProfile(
        name=name,
        fixed_table_bytes=fixed_table_bytes,
        scratch_bytes_per_unit=scratch,
        output_state_bytes=0,
        optimal_min_batch=16,
        optimal_max_batch=64,
        batch_axis_kind="level",
    )


def _healpix_operator_cost_profile(
    nside: int,
    ntrunc: int,
    itemsize: int,
    *,
    name: str,
    n_active_fields: int = 1,
) -> OperatorCostProfile:
    """Build an :class:`OperatorCostProfile` for HEALPix spherical harmonic transforms."""
    n_s = max(1, int(nside))
    nspec2 = _nspec2_from_ntrunc(ntrunc)
    fixed_table_bytes = max(1, n_s * nspec2 * 4 + (4 * n_s) * 64)
    scratch = max(1, 4 * n_s * (int(ntrunc) + 1) * 16 * max(1, int(n_active_fields)))
    return OperatorCostProfile(
        name=name,
        fixed_table_bytes=fixed_table_bytes,
        scratch_bytes_per_unit=scratch,
        output_state_bytes=0,
        optimal_min_batch=16,
        optimal_max_batch=64,
        batch_axis_kind="level",
    )


def _slice_batch_contiguous(
    moved: np.ndarray,
    leading_shape: tuple[int, ...],
    start: int,
    stop: int,
    work_dtype: np.dtype[Any],
    *,
    flatten_tail: bool = True,
) -> np.ndarray:
    """Extract a C-contiguous ``work_dtype`` slab ``[start:stop]`` without full-array copies."""
    tail_shape = moved.shape[len(leading_shape) :]
    if not leading_shape:
        slab = _ensure_work_contiguous(moved, work_dtype)
        return slab.reshape((1, -1)) if flatten_tail else slab
    if moved.flags.c_contiguous and moved.dtype == work_dtype:
        view_shape = (-1, math.prod(tail_shape)) if flatten_tail else (-1, *tail_shape)
        return moved.reshape(view_shape)[start:stop]
    if start == stop:
        empty_shape = (0, math.prod(tail_shape)) if flatten_tail else (0, *tail_shape)
        return np.empty(empty_shape, dtype=work_dtype)
    if len(leading_shape) == 1:
        sub = moved[start:stop]
    else:
        sub = moved[np.unravel_index(np.arange(start, stop), leading_shape)]
    slab = _ensure_work_contiguous(sub, work_dtype)
    return slab.reshape((stop - start, math.prod(tail_shape))) if flatten_tail else slab


_has_explicit_slab_override = has_explicit_slab_override


def _can_monolithic_auto_slab(
    *arrays: np.ndarray,
    nfield: int,
    work_dtype: np.dtype[Any] | None = None,
    chunk_size: int | Literal["auto"] | None,
    work_mult: int = 3,
    extra_bytes: int = 0,
    inputs_contiguous: bool | None = None,
    est_input_bytes: int | None = None,
) -> bool:
    return can_monolithic_auto_slab(
        *arrays,
        nfield=nfield,
        work_dtype=work_dtype,
        chunk_size=chunk_size,
        work_mult=work_mult,
        extra_bytes=extra_bytes,
        inputs_contiguous=inputs_contiguous,
        est_input_bytes=est_input_bytes,
        probe_hw=probe_hardware_snapshot,
    )


def _is_work_contiguous(*arrays: np.ndarray, work_dtype: np.dtype[Any]) -> bool:
    return all(arr.flags.c_contiguous and arr.dtype == work_dtype for arr in arrays)


def _run_slabbed_batch(
    nfield: int,
    cols_per_unit: int,
    itemsize: int,
    *,
    n_active_fields: int,
    chunk_size: int | Literal["auto"] | None,
    operator: OperatorCostProfile | Callable[[], OperatorCostProfile] | None,
    num_threads: int | None,
    run_chunk: Callable[[int, int], Any],
    dict_shared_keys: frozenset[str] = frozenset(),
    rust_self_chunked: bool = False,
    inputs_contiguous: bool = False,
    input_arrays: tuple[np.ndarray, ...] = (),
    work_dtype: np.dtype[Any] | None = None,
    work_mult: int = 3,
) -> Any:
    """Execute a batched kernel monolithically for ``nfield <= 1`` or slabbed along leading axis."""
    if nfield <= 1:
        _validate_chunk_size_arg(chunk_size, max(1, nfield))
        with scoped_threads(num_threads):
            return run_chunk(0, nfield)

    is_explicit_mono = chunk_size is None or (
        isinstance(chunk_size, int)
        and not isinstance(chunk_size, bool)
        and chunk_size >= nfield
    )
    if is_explicit_mono:
        _validate_chunk_size_arg(chunk_size, max(1, nfield))
        with scoped_threads(num_threads):
            return run_chunk(0, nfield)

    is_auto = isinstance(chunk_size, str) and chunk_size.strip().lower() == "auto"
    op_profile = (
        operator()
        if (callable(operator) and is_auto)
        else (None if callable(operator) else operator)
    )
    extra_bytes = (
        max(0, int(op_profile.fixed_table_bytes))
        + max(0, int(op_profile.output_state_bytes))
        if op_profile is not None
        else 0
    )
    is_auto_mono = (
        is_auto
        and rust_self_chunked
        and _can_monolithic_auto_slab(
            *input_arrays,
            nfield=nfield,
            work_dtype=work_dtype,
            chunk_size=chunk_size,
            work_mult=work_mult,
            extra_bytes=extra_bytes,
            inputs_contiguous=inputs_contiguous,
            est_input_bytes=nfield
            * max(1, int(cols_per_unit))
            * max(1, int(itemsize))
            * max(1, int(n_active_fields)),
        )
    )
    if is_auto_mono and (callable(operator) or operator is None):
        with scoped_threads(num_threads):
            return run_chunk(0, nfield)

    eff_chunk_size = resolve_slab_chunk_size(
        nfield,
        max(1, int(cols_per_unit)),
        max(1, int(itemsize)),
        n_active_fields=max(1, int(n_active_fields)),
        chunk_size=chunk_size,
        operator=op_profile,
    )

    slices = list(_chunk_slices(nfield, eff_chunk_size))
    with scoped_threads(num_threads):
        if len(slices) == 1:
            return run_chunk(slices[0][0], slices[0][1])

        merged: Any = None
        for start, stop in slices:
            res = run_chunk(start, stop)
            if isinstance(res, dict):
                if merged is None:
                    merged = {}
                for key, val in res.items():
                    if key in dict_shared_keys:
                        if key not in merged:
                            merged[key] = np.asarray(val)
                        continue
                    arr_v = np.asarray(val)
                    buf = merged.get(key)
                    if buf is None:
                        buf = np.empty((nfield,) + arr_v.shape[1:], dtype=arr_v.dtype)
                        merged[key] = buf
                    buf[start:stop] = arr_v
            elif isinstance(res, tuple):
                if merged is None:
                    merged = [
                        np.empty(
                            (nfield,) + np.asarray(item).shape[1:],
                            dtype=np.asarray(item).dtype,
                        )
                        for item in res
                    ]
                for idx, item in enumerate(res):
                    merged[idx][start:stop] = np.asarray(item)
            else:
                arr_v = np.asarray(res)
                if merged is None:
                    merged = np.empty((nfield,) + arr_v.shape[1:], dtype=arr_v.dtype)
                merged[start:stop] = arr_v
            del res
        return tuple(merged) if isinstance(merged, list) else merged


def _prepare_spectral_slab_buffer(
    out: np.ndarray | None,
    *,
    max_k: int,
    inner_leading: tuple[int, ...],
    target_shape: tuple[int, ...],
    npoints: int,
    work_dtype: np.dtype[Any],
    is_scalar_1d: bool,
    name: str = "out",
) -> np.ndarray:
    """Validate or allocate a single reusable C-contiguous slab output buffer."""
    expected_shape = (
        target_shape if is_scalar_1d else (max_k, *inner_leading, *target_shape)
    )
    if out is None:
        return np.empty(expected_shape, dtype=work_dtype)
    if not isinstance(out, np.ndarray):
        raise ValueError(f"{name} must be a numpy.ndarray, got {type(out).__name__}")
    if out.dtype != work_dtype:
        raise ValueError(f"{name} must have dtype {work_dtype}, got {out.dtype}")
    if not out.flags.c_contiguous:
        raise ValueError(f"{name} must be C-contiguous")
    if not out.flags.writeable:
        raise ValueError(f"{name} must be writable")
    if is_scalar_1d:
        if out.shape != target_shape and out.shape != (npoints,):
            raise ValueError(
                f"{name} must have shape {target_shape} or ({npoints},), got {out.shape}"
            )
        return out
    inner_planes = math.prod(inner_leading) if inner_leading else 1
    expected_flat_cols = inner_planes * npoints
    valid_shaped = (
        out.ndim == len(expected_shape)
        and out.shape[0] >= max_k
        and out.shape[1:] == expected_shape[1:]
    )
    valid_flat = (
        out.ndim == 2 and out.shape[0] >= max_k and out.shape[1] == expected_flat_cols
    )
    if not (valid_shaped or valid_flat):
        raise ValueError(
            f"{name} must have shape (>= {max_k}, *{expected_shape[1:]}) or (>= {max_k}, {expected_flat_cols}), got {out.shape}"
        )
    return out


def _call_ectrans_tracked(fn: Callable[..., Any], *args: Any, err_msg: str) -> Any:
    """Invoke a native ECTRANS kernel while updating ``_NATIVE_FAILURE`` / ``_NATIVE_LAST_OK``."""
    global _NATIVE_FAILURE, _NATIVE_LAST_OK
    try:
        res = fn(*args)
    except _PASSTHROUGH_CALLER_ERRORS:
        raise
    except Exception as exc:
        with _NATIVE_STATUS_LOCK:
            _NATIVE_FAILURE = exc
            _NATIVE_LAST_OK = False
        if isinstance(exc, FullposBackendError):
            raise
        raise FullposBackendError(f"{err_msg}: {exc}") from exc
    with _NATIVE_STATUS_LOCK:
        _NATIVE_FAILURE = None
        _NATIVE_LAST_OK = True
    return res


def _into_buf_view(buf: np.ndarray, chunk: np.ndarray, npoints: int) -> np.ndarray:
    """Return a zero-copy 1D/2D view of a C-contiguous ``(nfld, nlat, nlon)`` slab buffer."""
    expected = (chunk.shape[0], npoints) if chunk.ndim == 2 else (npoints,)
    if (
        buf.flags.c_contiguous
        and buf.shape != expected
        and buf.size == int(np.prod(expected))
    ):
        return buf.reshape(expected)
    return buf


def _invoke_ectrans_synthesis_into(
    _ectrans: Any,
    chunk: np.ndarray,
    pl: np.ndarray,
    ntrunc: int,
    work_dtype: np.dtype[Any],
    out_buf: np.ndarray,
) -> np.ndarray:
    """Run native scalar synthesis directly into ``out_buf`` with safe fallback."""
    into_fn = _resolve_spectral_native_fn(_ectrans, "synthesis_into")
    if into_fn is None:
        out_chunk = _invoke_ectrans_synthesis(_ectrans, chunk, pl, ntrunc, work_dtype)
        out_buf[...] = out_chunk.reshape(out_buf.shape)
        return out_buf
    chunk_c = _ensure_work_contiguous(chunk, work_dtype)
    out_view = _into_buf_view(out_buf, chunk_c, int(np.sum(pl)))
    _call_ectrans_tracked(
        into_fn,
        chunk_c,
        pl,
        int(ntrunc),
        out_view,
        err_msg="native FULLPOS/ECTRANS backend failed during spectral synthesis",
    )
    return out_buf


def _invoke_ectrans_vordiv_into(
    _ectrans: Any,
    vor_chunk: np.ndarray,
    div_chunk: np.ndarray,
    pl: np.ndarray,
    ntrunc: int,
    work_dtype: np.dtype[Any],
    u_buf: np.ndarray,
    v_buf: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Run native vorticity/divergence wind synthesis directly into ``(u_buf, v_buf)``."""
    into_fn = _resolve_spectral_native_fn(_ectrans, "vordiv_synthesis_into")
    if into_fn is None:
        u_chunk, v_chunk = _invoke_ectrans_vordiv(
            _ectrans, vor_chunk, div_chunk, pl, ntrunc, work_dtype
        )
        u_buf[...] = u_chunk.reshape(u_buf.shape)
        v_buf[...] = v_chunk.reshape(v_buf.shape)
        return u_buf, v_buf
    vor_c = _ensure_work_contiguous(vor_chunk, work_dtype)
    div_c = _ensure_work_contiguous(div_chunk, work_dtype)
    npoints = int(np.sum(pl))
    u_view = _into_buf_view(u_buf, vor_c, npoints)
    v_view = _into_buf_view(v_buf, vor_c, npoints)
    _call_ectrans_tracked(
        into_fn,
        vor_c,
        div_c,
        pl,
        int(ntrunc),
        u_view,
        v_view,
        err_msg="native FULLPOS/ECTRANS backend failed during wind synthesis",
    )
    return u_buf, v_buf


def _invoke_ectrans_synthesis(
    _ectrans: Any,
    chunk: np.ndarray,
    pl: np.ndarray,
    ntrunc: int,
    work_dtype: np.dtype[Any],
) -> np.ndarray:
    """Run one native scalar synthesis chunk with unified error/state tracking."""
    chunk_c = _ensure_work_contiguous(chunk, work_dtype)
    native = _call_ectrans_tracked(
        _ectrans.synthesis,
        chunk_c,
        pl,
        int(ntrunc),
        err_msg="native FULLPOS/ECTRANS backend failed during spectral synthesis",
    )
    out_arr = np.asarray(native, dtype=work_dtype)
    if out_arr.ndim > 2:
        out_arr = out_arr.reshape((out_arr.shape[0], -1))
    return out_arr


def _invoke_ectrans_vordiv(
    _ectrans: Any,
    vor_chunk: np.ndarray,
    div_chunk: np.ndarray,
    pl: np.ndarray,
    ntrunc: int,
    work_dtype: np.dtype[Any],
) -> tuple[np.ndarray, np.ndarray]:
    """Run one native vorticity/divergence wind synthesis chunk."""
    vor_c = _ensure_work_contiguous(vor_chunk, work_dtype)
    div_c = _ensure_work_contiguous(div_chunk, work_dtype)
    native = _call_ectrans_tracked(
        _ectrans.vordiv_synthesis,
        vor_c,
        div_c,
        pl,
        int(ntrunc),
        err_msg="native FULLPOS/ECTRANS backend failed during wind synthesis",
    )
    out = np.asarray(native, dtype=work_dtype)
    n_chunk = vor_c.shape[0]
    return out[:n_chunk], out[n_chunk:]


def _invoke_ectrans_regrid(
    _ectrans: Any,
    chunk: np.ndarray,
    src_pl: np.ndarray,
    tgt_pl: np.ndarray,
    ntrunc: int,
    work_dtype: np.dtype[Any],
) -> np.ndarray:
    """Run one native spectral regrid chunk returning a 2D ``work_dtype`` array."""
    chunk_c = _ensure_work_contiguous(chunk, work_dtype)
    native = _call_ectrans_tracked(
        _ectrans.regrid,
        chunk_c,
        src_pl,
        tgt_pl,
        int(ntrunc),
        err_msg="native FULLPOS/ECTRANS backend failed during spectral regridding",
    )
    out_arr = np.asarray(native, dtype=work_dtype)
    if out_arr.ndim > 2:
        out_arr = out_arr.reshape((out_arr.shape[0], -1))
    return out_arr


def _invoke_ectrans_fit(
    _ectrans: Any,
    chunk: np.ndarray,
    pl: np.ndarray,
    ntrunc: int,
    work_dtype: np.dtype[Any],
) -> np.ndarray:
    """Run one native spectral forward fit chunk."""
    chunk_c = _ensure_work_contiguous(chunk, work_dtype)
    out_chunk = _call_ectrans_tracked(
        _ectrans.fit,
        chunk_c,
        pl,
        int(ntrunc),
        err_msg="native FULLPOS/ECTRANS backend failed during spectral fitting",
    )
    return np.asarray(out_chunk, dtype=work_dtype)


def _spectral_regrid_core(
    arr: np.ndarray,
    *,
    source_grid: GaussianGrid,
    target_grid: GaussianGrid,
    ntrunc: int | None,
    chunk_size: int | Literal["auto"] | None,
    missing_policy: str,
    num_threads: int | None,
) -> np.ndarray:
    resolved_ntrunc = _default_ntrunc(source_grid, target_grid, ntrunc)
    _validate_batch(arr, source_grid, missing_policy=missing_policy)
    _ectrans = _import_native_backend()
    src_pl = _native_pl(source_grid)
    tgt_pl = _native_pl(target_grid)
    work_dtype = (
        np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)
    )
    return _run_slabbed_batch(
        arr.shape[0],
        max(source_grid.size, target_grid.size),
        work_dtype.itemsize,
        n_active_fields=1,
        chunk_size=chunk_size,
        operator=lambda: _spectral_operator_cost_profile(
            _ectrans,
            target_grid,
            tgt_pl,
            resolved_ntrunc,
            name="spectral_regrid",
            n_active_fields=1,
        ),
        num_threads=num_threads,
        rust_self_chunked=True,
        input_arrays=(arr,),
        work_dtype=work_dtype,
        run_chunk=lambda start, stop: _invoke_ectrans_regrid(
            _ectrans,
            arr[start:stop],
            src_pl,
            tgt_pl,
            resolved_ntrunc,
            work_dtype,
        ),
    )


def spectral_regrid_batch(
    values: np.ndarray,
    *,
    source_grid: GaussianGrid,
    target_grid: GaussianGrid,
    ntrunc: int | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    num_threads: int | None = None,
) -> np.ndarray:
    """Regrid a ``(nfield, npoints)`` batch via global spectral fit and synthesis.

    Parameters
    ----------
    values:
        C-contiguous or strided 2D batch of shape ``(nfield, source_grid.size)``.
        ``float32`` inputs execute in native ``float32``; all other dtypes promote
        to ``float64``. Preserves ``work_dtype`` (``float32`` for ``float32``
        inputs, ``float64`` otherwise).
    source_grid, target_grid:
        Source and target Gaussian grids (regular ``F*`` or reduced ``O*``/``N*``).
    ntrunc:
        Triangular spectral truncation. Defaults to ``min(source_grid.n - 1,
        target_grid.n - 1)``; explicit values may range up to
        ``min(max_gauss(source_grid), max_gauss(target_grid))`` where
        ``max_gauss(g) = min(g.nlat - 1, max_nlon // 2 - 1)`` (e.g., ``T639`` on
        ``F480``).
    chunk_size:
        Max fields per slab (``"auto"``, positive int, or ``None`` for monolithic).
    missing_policy:
        ``"error"`` rejects NaN/Inf inputs (spectral transforms require global
        finite fields); ``"ignore"`` bypasses the pre-check.
    num_threads:
        Optional Rayon thread-pool override for this call.

    Returns
    -------
    numpy.ndarray
        Regridded fields of shape ``(nfield, target_grid.size)`` for reduced
        target grids or ``(nfield, target_grid.nlat, target_grid.work_nlon)`` for
        regular Gaussian target grids.
    """
    source_grid = _ensure_grid(source_grid)
    target_grid = _ensure_grid(target_grid)
    arr = np.asarray(values)
    out = _spectral_regrid_core(
        arr,
        source_grid=source_grid,
        target_grid=target_grid,
        ntrunc=ntrunc,
        chunk_size=chunk_size,
        missing_policy=missing_policy,
        num_threads=num_threads,
    )
    if target_grid.is_reduced:
        return out
    return out.reshape((arr.shape[0], target_grid.nlat, target_grid.work_nlon))


def spectral_regrid_chunks(
    values: np.ndarray,
    *,
    source_grid: GaussianGrid,
    target_grid: GaussianGrid,
    ntrunc: int | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    num_threads: int | None = None,
) -> np.ndarray:
    """Chunk a ``(nfield, npoints)`` batch along axis 0 for bounded-memory spectral regridding.

    Flattens each chunk of at most ``chunk_size`` fields through the same native
    fit/synthesis path as :func:`spectral_regrid_batch`, returning a 2D array of
    shape ``(nfield, target_grid.size)`` preserving ``float32``/``float64``.
    """
    arr = np.asarray(values)
    if arr.ndim != 2:
        raise ValueError("chunked values must have shape (nfield, npoints)")
    if arr.shape[0] == 0:
        raise ValueError("cannot regrid an empty field batch")

    source_grid = _ensure_grid(source_grid)
    target_grid = _ensure_grid(target_grid)
    return _spectral_regrid_core(
        arr,
        source_grid=source_grid,
        target_grid=target_grid,
        ntrunc=ntrunc,
        chunk_size=chunk_size,
        missing_policy=missing_policy,
        num_threads=num_threads,
    )


def _validate_finite_field_array(
    arr: np.ndarray,
    *,
    missing_policy: str,
    context: str,
    hint: str = "",
) -> None:
    policy = _normalize_missing_policy(missing_policy)
    if policy == "error" and _has_nonfinite(arr):
        missing_count = int(arr.size - np.isfinite(arr).sum())
        suffix = f" {hint}" if hint else ""
        raise ValueError(
            f"{context} requires finite input; "
            f"found {missing_count} non-finite value(s) out of {arr.size}.{suffix} "
            "Pass missing_policy='ignore' only to preserve NaN-propagating behavior."
        )


def _spectral_fit_core(
    moved: np.ndarray,
    leading_shape: tuple[int, ...],
    *,
    source_grid: GaussianGrid,
    ntrunc: int | None,
    chunk_size: int | Literal["auto"] | None,
    missing_policy: str,
    num_threads: int | None,
) -> np.ndarray:
    resolved_ntrunc = _default_fit_ntrunc(source_grid, ntrunc)
    nfield = math.prod(leading_shape) if leading_shape else 1
    if nfield == 0:
        raise ValueError("cannot fit an empty field batch")
    _validate_finite_field_array(
        moved,
        missing_policy=missing_policy,
        context="spectral regridding",
        hint=(
            " Fields with GRIB bitmap or missing values, for example SST over land, "
            "need masked surface interpolation instead of global spectral interpolation."
        ),
    )
    _ectrans = _import_native_backend()
    pl = _native_pl(source_grid)
    work_dtype = (
        np.dtype(np.float32) if moved.dtype == np.float32 else np.dtype(np.float64)
    )
    return _run_slabbed_batch(
        nfield,
        source_grid.size,
        work_dtype.itemsize,
        n_active_fields=1,
        chunk_size=chunk_size,
        operator=lambda: _spectral_operator_cost_profile(
            _ectrans,
            source_grid,
            pl,
            resolved_ntrunc,
            name="spectral_fit",
            n_active_fields=1,
        ),
        num_threads=num_threads,
        rust_self_chunked=True,
        input_arrays=(moved,),
        work_dtype=work_dtype,
        run_chunk=lambda start, stop: _invoke_ectrans_fit(
            _ectrans,
            _slice_batch_contiguous(moved, leading_shape, start, stop, work_dtype),
            pl,
            resolved_ntrunc,
            work_dtype,
        ),
    )


def spectral_fit(
    values: np.ndarray,
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    num_threads: int | None = None,
) -> np.ndarray:
    """Fit grid-point field(s) to native ECTRANS spectral coefficients.

    Moves the horizontal dimension(s) identified by ``axis`` to the end, chunks
    flattened fields by ``chunk_size`` to bound intermediate Fourier scratch, and
    returns spectral coefficients of shape ``leading_shape + (nspec2,)`` where
    ``nspec2 = (ntrunc + 1) * (ntrunc + 2)``.

    ``ntrunc=None`` defaults to ``grid.n - 1``; explicit ``ntrunc`` may be set up
    to the Gaussian transform limit ``min(grid.nlat - 1, max_nlon // 2 - 1)``
    (e.g., ``T639`` on ``F480``). Native ``float32``/``float64`` precision is
    preserved and Rayon concurrency may be scoped via ``num_threads``.
    """
    source_grid = _ensure_grid(grid)
    arr = np.asarray(values)
    expected_shape = _horizontal_shape(source_grid)
    moved, leading_shape, _ = _move_horizontal_to_end(arr, expected_shape, axis)
    coeffs = _spectral_fit_core(
        moved,
        leading_shape,
        source_grid=source_grid,
        ntrunc=ntrunc,
        chunk_size=chunk_size,
        missing_policy=missing_policy,
        num_threads=num_threads,
    )
    return coeffs.reshape(leading_shape + (coeffs.shape[-1],))


def _spectral_synthesis_core(
    moved: np.ndarray,
    leading_shape: tuple[int, ...],
    coeff_count: int,
    *,
    target_grid: GaussianGrid,
    ntrunc: int | None,
    chunk_size: int | Literal["auto"] | None,
    num_threads: int | None = None,
) -> np.ndarray:
    nfield = math.prod(leading_shape) if leading_shape else 1
    if nfield == 0:
        raise ValueError("cannot synthesize an empty coefficient batch")
    resolved_ntrunc = _default_synthesis_ntrunc(target_grid, ntrunc, coeff_count)
    _ectrans = _import_native_backend()
    pl = _native_pl(target_grid)
    work_dtype = (
        np.dtype(np.float32) if moved.dtype == np.float32 else np.dtype(np.float64)
    )
    return _run_slabbed_batch(
        nfield,
        target_grid.size,
        work_dtype.itemsize,
        n_active_fields=1,
        chunk_size=chunk_size,
        operator=lambda: _spectral_operator_cost_profile(
            _ectrans,
            target_grid,
            pl,
            resolved_ntrunc,
            name="spectral_synthesis",
            n_active_fields=1,
        ),
        num_threads=num_threads,
        rust_self_chunked=True,
        input_arrays=(moved,),
        work_dtype=work_dtype,
        run_chunk=lambda start, stop: _invoke_ectrans_synthesis(
            _ectrans,
            _slice_batch_contiguous(moved, leading_shape, start, stop, work_dtype),
            pl,
            resolved_ntrunc,
            work_dtype,
        ),
    )


def spectral_synthesis(
    coefficients: np.ndarray,
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None = None,
    axis: int = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> np.ndarray:
    """Synthesize grid-point field(s) from native ECTRANS spectral coefficients.

    Inverse of :func:`spectral_fit`. Expects ``coefficients`` along ``axis`` to
    use the ECTRANS global real/imag triangle layout of length ``nspec2``. When
    ``ntrunc=None``, ``ntrunc`` is inferred from ``nspec2`` and validated against
    ``grid``'s Gaussian transform limit. Output replaces the spectral axis with
    ``(nlat, nlon)`` for regular Gaussian grids or ``(npoints,)`` for reduced
    grids, preserving native ``float32``/``float64`` precision.
    """
    with scoped_threads(num_threads):
        target_grid = _ensure_grid(grid)
        arr = np.asarray(coefficients)
        moved, leading_shape, coeff_count, _ = _normalize_spectral_axis(arr, axis)
        values = _spectral_synthesis_core(
            moved,
            leading_shape,
            coeff_count,
            target_grid=target_grid,
            ntrunc=ntrunc,
            chunk_size=chunk_size,
            num_threads=num_threads,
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
    """Fit a single native-layout field to a 1D ``(nspec2,)`` ECTRANS coefficient vector.

    Convenience single-field wrapper around :func:`spectral_fit_batch` (always
    promotes input to ``float64``). See :func:`spectral_fit` for coefficient layout
    and ``ntrunc`` rules.
    """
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
    """Synthesize a 1D ``(nspec2,)`` coefficient vector to a single native-layout field.

    Returns a 1D ``(npoints,)`` array for reduced grids or 2D ``(nlat, nlon)`` for
    regular Gaussian grids; see :func:`spectral_synthesis` for layout and
    truncation contracts.
    """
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
    """Fit a flattened ``(nfield, npoints)`` batch to ``(nfield, nspec2)`` ECTRANS coefficients.

    Preserves native ``float32``/``float64`` precision in-memory without chunking;
    see :func:`spectral_fit` for coefficient packing and ``ntrunc`` limits.
    """
    source_grid = _ensure_grid(grid)
    ntrunc = _default_fit_ntrunc(source_grid, ntrunc)
    _validate_batch(values, source_grid, missing_policy=missing_policy)
    _ectrans = _import_native_backend()
    arr = np.asarray(values)
    work_dtype = (
        np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)
    )
    return _invoke_ectrans_fit(
        _ectrans, arr, _native_pl(source_grid), int(ntrunc), work_dtype
    )


def spectral_synthesis_batch(
    coefficients: np.ndarray,
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None = None,
) -> np.ndarray:
    """Synthesize a flattened ``(nfield, nspec2)`` coefficient batch to grid space.

    Returns ``(nfield, npoints)`` for reduced grids or ``(nfield, nlat, nlon)``
    for regular Gaussian grids, preserving native ``float32``/``float64`` dtype;
    see :func:`spectral_synthesis` for truncation inference.
    """
    target_grid = _ensure_grid(grid)
    arr = np.asarray(coefficients)
    if arr.ndim != 2:
        raise ValueError("batch coefficients must have shape (nfield, nspec2)")
    if arr.shape[0] == 0:
        raise ValueError("cannot synthesize an empty field batch")
    ntrunc = _default_synthesis_ntrunc(target_grid, ntrunc, arr.shape[1])
    _ectrans = _import_native_backend()
    work_dtype = (
        np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)
    )
    out_arr = _invoke_ectrans_synthesis(
        _ectrans, arr, _native_pl(target_grid), int(ntrunc), work_dtype
    )
    if target_grid.is_reduced:
        return out_arr
    return out_arr.reshape((arr.shape[0], target_grid.nlat, target_grid.work_nlon))


def spectral_wind_synthesis(
    vorticity: np.ndarray,
    divergence: np.ndarray,
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize horizontal winds ``(u, v)`` from spectral vorticity and divergence.

    Executes the native ECTRANS ``VDTUV -> LEINV -> FTINV`` inverse wind
    transform, coupling meridional degrees ``n`` and ``n +/- 1`` internally.
    Both ``vorticity`` and ``divergence`` must be 2D arrays of identical shape
    ``(nfield, nspec2)`` in ECTRANS global real/imag layout; ``ntrunc=None``
    infers truncation from ``nspec2`` up to the Gaussian transform limit.
    Chunks along axis 0 via ``chunk_size`` (default ``"auto"``) to bound
    intermediate Fourier scratch RAM, returning ``(u, v)`` shaped
    ``(nfield, npoints)`` on reduced grids or ``(nfield, nlat, nlon)`` on
    regular Gaussian grids.
    """
    with scoped_threads(num_threads):
        target_grid = _ensure_grid(grid)
        vor = np.asarray(vorticity)
        div = np.asarray(divergence)
        if vor.ndim != 2 or div.ndim != 2:
            raise ValueError(
                "vorticity and divergence must have shape (nfield, nspec2)"
            )
        if vor.shape != div.shape:
            raise ValueError("vorticity and divergence must have the same shape")
        if vor.shape[0] == 0:
            raise ValueError("cannot synthesize an empty vorticity/divergence batch")

        resolved_ntrunc = _default_synthesis_ntrunc(target_grid, ntrunc, vor.shape[1])
        _ectrans = _import_native_backend()
        pl = _native_pl(target_grid)
        work_dtype = np.dtype(
            np.float32
            if (vor.dtype == np.float32 and div.dtype == np.float32)
            else np.float64
        )
        nfield = vor.shape[0]
        u_out, v_out = _run_slabbed_batch(
            nfield,
            target_grid.size,
            work_dtype.itemsize,
            n_active_fields=2,
            chunk_size=chunk_size,
            operator=lambda: _spectral_operator_cost_profile(
                _ectrans,
                target_grid,
                pl,
                resolved_ntrunc,
                name="spectral_wind_synthesis",
                n_active_fields=2,
            ),
            num_threads=None,
            rust_self_chunked=True,
            input_arrays=(vor, div),
            work_dtype=work_dtype,
            run_chunk=lambda start, stop: _invoke_ectrans_vordiv(
                _ectrans,
                vor[start:stop],
                div[start:stop],
                pl,
                resolved_ntrunc,
                work_dtype,
            ),
        )
        if target_grid.is_reduced:
            return u_out, v_out
        shape = (nfield, target_grid.nlat, target_grid.work_nlon)
        return u_out.reshape(shape), v_out.reshape(shape)


def spectral_fit_chunks(
    values: np.ndarray,
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    num_threads: int | None = None,
) -> np.ndarray:
    """Fit a flattened ``(nfield, npoints)`` batch in bounded ``chunk_size`` slices.

    Returns ``(nfield, nspec2)`` matching input ``float32``/``float64`` precision
    while bounding intermediate Fourier scratch to ``chunk_size`` fields per
    sweep; see :func:`spectral_fit` for ``ntrunc`` and ``missing_policy``.
    """
    source_grid = _ensure_grid(grid)
    arr = np.asarray(values)
    if arr.ndim != 2:
        raise ValueError("chunked values must have shape (nfield, npoints)")
    if arr.shape[1] != source_grid.size:
        raise ValueError(
            f"batch fields have {arr.shape[1]} points, expected {source_grid.size}"
        )
    return _spectral_fit_core(
        arr,
        (arr.shape[0],),
        source_grid=source_grid,
        ntrunc=ntrunc,
        chunk_size=chunk_size,
        missing_policy=missing_policy,
        num_threads=num_threads,
    )


def spectral_synthesis_chunks(
    coefficients: np.ndarray,
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> np.ndarray:
    """Synthesize a flattened ``(nfield, nspec2)`` batch in bounded ``chunk_size`` slices.

    Always returns a 2D flattened array of shape ``(nfield, grid.size)``
    matching ``coefficients`` ``float32``/``float64`` precision; see
    :func:`spectral_synthesis` for coefficient layout and truncation rules.
    """
    target_grid = _ensure_grid(grid)
    arr = np.asarray(coefficients)
    if arr.ndim != 2:
        raise ValueError("chunked coefficients must have shape (nfield, nspec2)")
    return _spectral_synthesis_core(
        arr,
        (arr.shape[0],),
        arr.shape[1],
        target_grid=target_grid,
        ntrunc=ntrunc,
        chunk_size=chunk_size,
        num_threads=num_threads,
    )


def _resolve_iter_slab_plan(
    target_grid: GaussianGrid,
    *,
    leading_shape: tuple[int, ...],
    coeff_count: int,
    ntrunc: int | None,
    work_dtype: np.dtype[Any],
    chunk_size: int | Literal["auto"] | None,
    bottom_up: bool,
    op_name: str,
    n_active_fields: int,
) -> tuple[
    Any, np.ndarray, int, tuple[int, ...], tuple[int, ...], list[tuple[int, int]], int
]:
    resolved_ntrunc = _default_synthesis_ntrunc(target_grid, ntrunc, coeff_count)
    _ectrans = _import_native_backend()
    pl = _native_pl(target_grid)
    target_shape = _horizontal_shape(target_grid)
    nlev = leading_shape[0] if leading_shape else 1
    inner_leading = leading_shape[1:]
    inner_planes = math.prod(inner_leading) if inner_leading else 1
    op_profile = _spectral_operator_cost_profile(
        _ectrans,
        target_grid,
        pl,
        resolved_ntrunc,
        name=op_name,
        n_active_fields=n_active_fields,
        inner_planes=inner_planes,
    )
    eff_chunk_size = resolve_slab_chunk_size(
        nlev,
        inner_planes * target_grid.size,
        work_dtype.itemsize,
        n_active_fields=n_active_fields,
        chunk_size=chunk_size,
        operator=op_profile,
    )
    ranges = _slab_ranges(nlev, eff_chunk_size, bottom_up=bottom_up)
    max_k = max((k_stop - k_start for k_start, k_stop in ranges), default=1)
    return _ectrans, pl, resolved_ntrunc, target_shape, inner_leading, ranges, max_k


def iter_spectral_synthesis_slabs(
    coefficients: np.ndarray,
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None = None,
    axis: int = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    bottom_up: bool = False,
    reuse_buffer: bool = False,
    out: np.ndarray | None = None,
    num_threads: int | None = None,
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Yield ``(k_start, k_stop, slab)`` grid-point slices without materializing full 3D grids.

    Slabs are yielded along the leading outer dimension (after moving ``axis`` to
    the end). When ``bottom_up=True``, ``k_stop`` descends from ``nlev`` down to
    ``0`` for direct streaming into :class:`~fullpos.StreamingVerticalInterpAccumulator`.
    When ``reuse_buffer=True`` (or ``out`` is provided), a single slab workspace is
    allocated once before iteration and overwritten in place via ``synthesis_into``.
    """
    target_grid = _ensure_grid(grid)
    arr = np.asarray(coefficients)
    moved, leading_shape, coeff_count, _ = _normalize_spectral_axis(arr, axis)
    if 0 in moved.shape:
        raise ValueError("cannot synthesize an empty coefficient batch")

    work_dtype = (
        np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)
    )
    _ectrans, pl, resolved_ntrunc, target_shape, inner_leading, ranges, max_k = (
        _resolve_iter_slab_plan(
            target_grid,
            leading_shape=leading_shape,
            coeff_count=coeff_count,
            ntrunc=ntrunc,
            work_dtype=work_dtype,
            chunk_size=chunk_size,
            bottom_up=bottom_up,
            op_name="iter_spectral_synthesis_slabs",
            n_active_fields=1,
        )
    )
    use_buf = bool(reuse_buffer or out is not None)
    shared_buf = (
        _prepare_spectral_slab_buffer(
            out,
            max_k=max_k,
            inner_leading=inner_leading,
            target_shape=target_shape,
            npoints=target_grid.size,
            work_dtype=work_dtype,
            is_scalar_1d=not leading_shape,
            name="out",
        )
        if use_buf
        else None
    )

    def _iter() -> Iterator[tuple[int, int, np.ndarray]]:
        for k_start, k_stop in ranges:
            chunk = moved[k_start:k_stop] if leading_shape else moved[None, :]
            flat_chunk = chunk.reshape((-1, coeff_count))
            slab_shape = (
                (k_stop - k_start, *inner_leading, *target_shape)
                if leading_shape
                else target_shape
            )
            if shared_buf is not None:
                slab_raw = (
                    shared_buf if not leading_shape else shared_buf[: k_stop - k_start]
                )
                slab_view = (
                    slab_raw
                    if slab_raw.shape == slab_shape
                    else slab_raw.reshape(slab_shape)
                )
                with scoped_threads(num_threads):
                    _invoke_ectrans_synthesis_into(
                        _ectrans,
                        flat_chunk,
                        pl,
                        resolved_ntrunc,
                        work_dtype,
                        slab_view,
                    )
                yield k_start, k_stop, slab_view
            else:
                with scoped_threads(num_threads):
                    out_chunk = _invoke_ectrans_synthesis(
                        _ectrans,
                        flat_chunk,
                        pl,
                        resolved_ntrunc,
                        work_dtype,
                    )
                yield k_start, k_stop, out_chunk.reshape(slab_shape)

    return _iter()


def iter_spectral_wind_synthesis_slabs(
    vorticity: np.ndarray,
    divergence: np.ndarray,
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None = None,
    axis: int = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    bottom_up: bool = False,
    reuse_buffer: bool = False,
    out: tuple[np.ndarray, np.ndarray] | np.ndarray | None = None,
    num_threads: int | None = None,
) -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
    """Yield ``(k_start, k_stop, u_slab, v_slab)`` wind slices without full 3D allocation.

    Accepts ``vorticity`` and ``divergence`` of identical shape with spectral
    coefficients along ``axis``. When ``bottom_up=True``, ``k_stop`` descends from
    ``nlev`` down to ``0``. When ``reuse_buffer=True`` (or ``out`` is provided),
    a pair of slab buffers is allocated once before iteration and overwritten in
    place via ``vordiv_synthesis_into``.
    """
    target_grid = _ensure_grid(grid)
    vor = np.asarray(vorticity)
    div = np.asarray(divergence)
    if vor.shape != div.shape:
        raise ValueError("vorticity and divergence must have the same shape")
    vor_moved, leading_shape, coeff_count, _ = _normalize_spectral_axis(vor, axis)
    div_moved, _, _, _ = _normalize_spectral_axis(div, axis)
    if 0 in vor_moved.shape:
        raise ValueError("cannot synthesize an empty vorticity/divergence batch")

    work_dtype = np.dtype(
        np.float32
        if (vor.dtype == np.float32 and div.dtype == np.float32)
        else np.float64
    )
    _ectrans, pl, resolved_ntrunc, target_shape, inner_leading, ranges, max_k = (
        _resolve_iter_slab_plan(
            target_grid,
            leading_shape=leading_shape,
            coeff_count=coeff_count,
            ntrunc=ntrunc,
            work_dtype=work_dtype,
            chunk_size=chunk_size,
            bottom_up=bottom_up,
            op_name="iter_spectral_wind_synthesis_slabs",
            n_active_fields=2,
        )
    )
    use_buf = bool(reuse_buffer or out is not None)
    u_out_arg: np.ndarray | None = None
    v_out_arg: np.ndarray | None = None
    if out is not None:
        if isinstance(out, tuple) and len(out) == 2:
            u_out_arg, v_out_arg = out
        elif isinstance(out, np.ndarray) and out.ndim >= 2 and out.shape[0] == 2:
            u_out_arg, v_out_arg = out[0], out[1]
        else:
            raise ValueError(
                "out for iter_spectral_wind_synthesis_slabs must be a (u_out, v_out) 2-tuple or array with leading axis 2"
            )
    u_buf = (
        _prepare_spectral_slab_buffer(
            u_out_arg,
            max_k=max_k,
            inner_leading=inner_leading,
            target_shape=target_shape,
            npoints=target_grid.size,
            work_dtype=work_dtype,
            is_scalar_1d=not leading_shape,
            name="u_out",
        )
        if use_buf
        else None
    )
    v_buf = (
        _prepare_spectral_slab_buffer(
            v_out_arg,
            max_k=max_k,
            inner_leading=inner_leading,
            target_shape=target_shape,
            npoints=target_grid.size,
            work_dtype=work_dtype,
            is_scalar_1d=not leading_shape,
            name="v_out",
        )
        if use_buf
        else None
    )

    def _iter() -> Iterator[tuple[int, int, np.ndarray, np.ndarray]]:
        for k_start, k_stop in ranges:
            vor_chunk = (
                vor_moved[k_start:k_stop] if leading_shape else vor_moved[None, :]
            )
            div_chunk = (
                div_moved[k_start:k_stop] if leading_shape else div_moved[None, :]
            )
            slab_shape = (
                (k_stop - k_start, *inner_leading, *target_shape)
                if leading_shape
                else target_shape
            )
            if u_buf is not None and v_buf is not None:
                u_raw = u_buf if not leading_shape else u_buf[: k_stop - k_start]
                v_raw = v_buf if not leading_shape else v_buf[: k_stop - k_start]
                u_view = (
                    u_raw if u_raw.shape == slab_shape else u_raw.reshape(slab_shape)
                )
                v_view = (
                    v_raw if v_raw.shape == slab_shape else v_raw.reshape(slab_shape)
                )
                with scoped_threads(num_threads):
                    _invoke_ectrans_vordiv_into(
                        _ectrans,
                        vor_chunk.reshape((-1, coeff_count)),
                        div_chunk.reshape((-1, coeff_count)),
                        pl,
                        resolved_ntrunc,
                        work_dtype,
                        u_view,
                        v_view,
                    )
                yield k_start, k_stop, u_view, v_view
            else:
                with scoped_threads(num_threads):
                    u_chunk, v_chunk = _invoke_ectrans_vordiv(
                        _ectrans,
                        vor_chunk.reshape((-1, coeff_count)),
                        div_chunk.reshape((-1, coeff_count)),
                        pl,
                        resolved_ntrunc,
                        work_dtype,
                    )
                yield (
                    k_start,
                    k_stop,
                    u_chunk.reshape(slab_shape),
                    v_chunk.reshape(slab_shape),
                )

    return _iter()


def native_backend_status() -> dict:
    """Return diagnostic metadata for the native Pure-Rust ECTRANS/FULLPOS backend.

    Reports module availability, supported precisions (``float32``,
    ``float64``), OpenIFS cycle tag, runtime library discovery, and the last
    native call status/exception for troubleshooting.
    """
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
    with _NATIVE_STATUS_LOCK:
        last_native_ok = _NATIVE_LAST_OK
        last_native_failure = _NATIVE_FAILURE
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
        "last_native_ok": last_native_ok,
        "last_native_failure": None
        if last_native_failure is None
        else f"{type(last_native_failure).__name__}: {last_native_failure}",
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
        with _NATIVE_STATUS_LOCK:
            _NATIVE_FAILURE = exc
            _NATIVE_LAST_OK = False
        raise FullposBackendError(
            "native FULLPOS/ECTRANS backend is required but could not be imported"
        ) from exc
    _NATIVE_BACKEND = _ectrans
    return _ectrans


def _validate_batch(
    values: np.ndarray,
    source_grid: GaussianGrid,
    *,
    missing_policy: str,
) -> None:
    _validate_grid_batch(
        values,
        source_grid,
        missing_policy=missing_policy,
        allow_empty=True,
        context="spectral regridding",
        hint=(
            " Fields with GRIB bitmap or missing values, for example SST over land, "
            "need masked surface interpolation instead of global spectral interpolation."
        ),
    )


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
        raise ValueError(
            f"regular {grid.name} input must have shape {expected_shape}, got {arr.shape}"
        )
    return np.ascontiguousarray(arr.reshape(-1), dtype=np.float64)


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


def _import_helmholtz_backend():
    """Return the native Pure-Rust module exposing Helmholtz/`FPUV2KP`/`SPECNORM` kernels."""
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
        raise ValueError(
            f"axis must identify {horizontal_ndim} horizontal dimension(s)"
        )
    if any(a < 0 or a >= arr.ndim for a in axes):
        raise ValueError("axis is out of bounds")
    actual_shape = tuple(arr.shape[a] for a in axes)
    if actual_shape != expected_shape:
        raise ValueError(
            f"horizontal shape must be {expected_shape}, got {actual_shape}"
        )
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
    if (
        arr.ndim == 2
        and not grid.is_reduced
        and arr.shape == (grid.nlat, grid.work_nlon)
    ):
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
) -> tuple[
    np.ndarray, np.ndarray, tuple[int, ...], tuple[int, ...] | None, np.dtype[Any]
]:
    u_arr = np.asarray(u)
    v_arr = np.asarray(v)
    if u_arr.shape != v_arr.shape:
        raise ValueError(f"v shape {v_arr.shape} must match u shape {u_arr.shape}")
    expected_shape = _horizontal_shape(grid)
    u_moved, leading_shape, inv_perm = _move_horizontal_with_inverse(
        u_arr, expected_shape, axis
    )
    v_moved, _, _ = _move_horizontal_with_inverse(v_arr, expected_shape, axis)
    work_dtype = (
        np.dtype(np.float32)
        if (u_arr.dtype == np.float32 and v_arr.dtype == np.float32)
        else np.dtype(np.float64)
    )
    if u_moved.size == 0:
        raise ValueError("cannot process an empty wind batch")
    _validate_finite_field_array(
        u_moved,
        missing_policy=missing_policy,
        context="spectral regridding",
    )
    _validate_finite_field_array(
        v_moved,
        missing_policy=missing_policy,
        context="spectral regridding",
    )
    return u_moved, v_moved, leading_shape, inv_perm, work_dtype


def _run_wind_pair_kernel(
    u: np.ndarray,
    v: np.ndarray,
    *,
    grid: str | GaussianGrid,
    ntrunc: int | None,
    axis: int | tuple[int, ...],
    chunk_size: int | Literal["auto"] | None,
    missing_policy: str,
    gm: np.ndarray | None,
    rstret: float | None,
    num_threads: int | None,
    op_name: str,
    n_active_fields: int,
    kernel_fn: Callable[
        [
            Any,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            int,
            np.ndarray | None,
            float | None,
            np.dtype[Any],
        ],
        Any,
    ],
    dict_shared_keys: frozenset[str] = frozenset(),
) -> tuple[
    Any, tuple[int, ...], tuple[int, ...] | None, GaussianGrid, int, np.dtype[Any]
]:
    source_grid = _ensure_grid(grid)
    resolved_ntrunc = _default_fit_ntrunc(source_grid, ntrunc)
    u_moved, v_moved, leading_shape, inv_perm, work_dtype = _prepare_wind_pair(
        u, v, grid=source_grid, axis=axis, missing_policy=missing_policy
    )
    gm_arg = _prepare_gm_arg(gm, source_grid)
    pl = _native_pl(source_grid)
    _ectrans = _import_native_backend()
    backend = _import_helmholtz_backend()
    nfield = math.prod(leading_shape) if leading_shape else 1
    op_profile = _spectral_operator_cost_profile(
        _ectrans,
        source_grid,
        pl,
        resolved_ntrunc,
        name=op_name,
        n_active_fields=n_active_fields,
    )
    rstret_arg = None if rstret is None else float(rstret)
    result = _run_slabbed_batch(
        nfield,
        source_grid.size,
        work_dtype.itemsize,
        n_active_fields=n_active_fields,
        chunk_size=chunk_size,
        operator=op_profile,
        num_threads=num_threads,
        dict_shared_keys=dict_shared_keys,
        rust_self_chunked=True,
        inputs_contiguous=_is_work_contiguous(u_moved, v_moved, work_dtype=work_dtype),
        run_chunk=lambda start, stop: kernel_fn(
            backend,
            _slice_batch_contiguous(u_moved, leading_shape, start, stop, work_dtype),
            _slice_batch_contiguous(v_moved, leading_shape, start, stop, work_dtype),
            pl,
            int(resolved_ntrunc),
            gm_arg,
            rstret_arg,
            work_dtype,
        ),
    )
    return result, leading_shape, inv_perm, source_grid, resolved_ntrunc, work_dtype


def _prepare_spectral_pair(
    u_or_vor: np.ndarray,
    v_or_div: np.ndarray,
    *,
    ntrunc: int | None,
    axis: int | tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, int, tuple[int, ...], int, int, np.dtype[Any]]:
    vor_arr = np.asarray(u_or_vor)
    div_arr = np.asarray(v_or_div)
    if vor_arr.ndim == 0 or vor_arr.shape != div_arr.shape:
        raise ValueError(
            "spectral vorticity and divergence must have identical non-scalar shapes"
        )
    vor_moved, leading_shape, nspec2, coeff_axis = _normalize_spectral_axis(
        vor_arr, axis
    )
    div_moved, _, _, _ = _normalize_spectral_axis(div_arr, axis)
    resolved_ntrunc = _default_coefficient_ntrunc(ntrunc, nspec2)
    work_dtype = (
        np.dtype(np.float32)
        if (vor_arr.dtype == np.float32 and div_arr.dtype == np.float32)
        else np.dtype(np.float64)
    )
    return (
        vor_moved,
        div_moved,
        coeff_axis,
        leading_shape,
        nspec2,
        resolved_ntrunc,
        work_dtype,
    )


def _restore_wind_dict_shapes(
    merged_bufs: dict[str, np.ndarray],
    target_shape: tuple[int, ...],
    inv_perm: tuple[int, ...] | None,
) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for key, merged in merged_bufs.items():
        reshaped = merged.reshape(target_shape)
        if inv_perm is not None:
            reshaped = np.transpose(reshaped, inv_perm)
        out[key] = reshaped
    return out


def stretched_map_factor(grid: str | GaussianGrid, rstret: float) -> np.ndarray:
    """Return computational-sphere Schmidt conformal map factor ``M(mu')`` on ``grid``.

    Returns shape ``(nlat, nlon)`` for regular Gaussian grids and ``(npoints,)``
    for reduced/octahedral grids. Equals ``1.0`` identically when ``rstret == 1.0``.
    """
    source_grid = _ensure_grid(grid)
    backend = _import_helmholtz_backend()
    gm = np.asarray(
        backend.stretched_map_factor(_native_pl(source_grid), float(rstret)),
        dtype=np.float64,
    )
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
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    gm: np.ndarray | None = None,
    rstret: float | None = None,
    num_threads: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Transform grid-point horizontal wind ``(u, v)`` to spectral ``(vorticity, divergence)``.

    Executes the OpenIFS ``FTDIR -> LEDIR -> UVTVD`` forward wind transform in
    bounded chunks of ``chunk_size`` fields. Relative vorticity ``zeta`` follows
    the meteorological positive-cyclonic NH convention
    (``zeta = k_hat . (nabla x u)``) and ``div = nabla . u``.

    On Schmidt-stretched grids, pass ``gm`` (shape ``(nlat,)``, ``(npoints,)``,
    or regular ``(nlat, nlon)``) or ``rstret >= 1.0`` so physical winds are
    divided by conformal map factor ``M`` before spectral analysis (matching
    OpenIFS ``HPOS_DYN``). Supports arbitrary leading dimensions, regular
    (``F*``) and reduced (``O*``/``N*``) Gaussian grids, and native
    ``float32``/``float64`` precision.
    """
    (vor_all, div_all), leading_shape, _inv_perm, _grid, _trunc, _dtype = (
        _run_wind_pair_kernel(
            u,
            v,
            grid=grid,
            ntrunc=ntrunc,
            axis=axis,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
            gm=gm,
            rstret=rstret,
            num_threads=num_threads,
            op_name="spectral_vordiv",
            n_active_fields=2,
            kernel_fn=lambda backend, u_c, v_c, pl, trunc, gm_arg, r_arg, w_dt: tuple(
                np.asarray(arr, dtype=w_dt)
                for arr in backend.uv_to_vordiv(
                    u_c, v_c, pl, trunc, gm=gm_arg, rstret=r_arg
                )
            ),
        )
    )
    out_shape = leading_shape + (vor_all.shape[-1],)
    return vor_all.reshape(out_shape), div_all.reshape(out_shape)


def spectral_streamfunction_velocity_potential(
    u_or_vor: np.ndarray,
    v_or_div: np.ndarray,
    *,
    grid: str | GaussianGrid | None = None,
    ntrunc: int | None = None,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    gm: np.ndarray | None = None,
    rstret: float | None = None,
    spectral_input: bool = False,
    num_threads: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute streamfunction ``psi`` and velocity potential ``chi`` via OpenIFS ``FPUV2KP``.

    Satisfies ``nabla^2 psi = zeta`` and ``nabla^2 chi = D`` using the exact
    OpenIFS inverse Laplacian eigenvalue ``RLAPIN[n] = -RA^2 / (n * (n + 1))``
    for ``n >= 1`` (with global mean ``n = 0`` set to ``0.0``) and
    ``RA = 6,371,229.0 m``.

    - When ``grid`` is provided and ``spectral_input=False``: transforms grid-point
      ``(u, v)`` directly to grid-point ``(psi, chi)`` in a single bounded-chunk
      Rust pass (with optional ``gm``/``rstret`` map-factor scaling), avoiding
      intermediate full-3D spectral allocations.
    - When ``grid is None`` or ``spectral_input=True``: transforms spectral
      ``(vorticity, divergence)`` to spectral ``(psi, chi)`` along ``axis``.
    """
    backend = _import_helmholtz_backend()
    if spectral_input or grid is None:
        (
            vor_moved,
            div_moved,
            coeff_axis,
            leading_shape,
            nspec2,
            resolved_ntrunc,
            work_dtype,
        ) = _prepare_spectral_pair(u_or_vor, v_or_div, ntrunc=ntrunc, axis=axis)
        nfield = math.prod(leading_shape) if leading_shape else 1
        op_profile = _spectral_coeffs_cost_profile(
            resolved_ntrunc,
            work_dtype.itemsize,
            name="fpuv2kp_spectral",
            n_active_fields=4,
        )
        psi_flat, chi_flat = _run_slabbed_batch(
            nfield,
            nspec2,
            work_dtype.itemsize,
            n_active_fields=4,
            chunk_size=chunk_size,
            operator=op_profile,
            num_threads=num_threads,
            rust_self_chunked=True,
            inputs_contiguous=_is_work_contiguous(
                vor_moved, div_moved, work_dtype=work_dtype
            ),
            run_chunk=lambda start, stop: tuple(
                np.asarray(arr, dtype=work_dtype)
                for arr in backend.fpuv2kp_spectral(
                    _slice_batch_contiguous(
                        vor_moved,
                        leading_shape,
                        start,
                        stop,
                        work_dtype,
                        flatten_tail=bool(leading_shape),
                    ),
                    _slice_batch_contiguous(
                        div_moved,
                        leading_shape,
                        start,
                        stop,
                        work_dtype,
                        flatten_tail=bool(leading_shape),
                    ),
                    int(resolved_ntrunc),
                )
            ),
        )
        out_shape = leading_shape + (nspec2,)
        psi_out = psi_flat.reshape(out_shape)
        chi_out = chi_flat.reshape(out_shape)
        if coeff_axis == vor_moved.ndim - 1:
            return psi_out, chi_out
        return np.moveaxis(psi_out, -1, coeff_axis), np.moveaxis(
            chi_out, -1, coeff_axis
        )

    (psi_all, chi_all), leading_shape, inv_perm, source_grid, _trunc, _dtype = (
        _run_wind_pair_kernel(
            u_or_vor,
            v_or_div,
            grid=grid,
            ntrunc=ntrunc,
            axis=axis,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
            gm=gm,
            rstret=rstret,
            num_threads=num_threads,
            op_name="spectral_streamfunction_velocity_potential",
            n_active_fields=4,
            kernel_fn=lambda b_mod, u_c, v_c, pl, trunc, gm_arg, r_arg, w_dt: tuple(
                np.asarray(arr, dtype=w_dt)
                for arr in b_mod.streamfunction_velocity_potential(
                    u_c, v_c, pl, trunc, gm=gm_arg, rstret=r_arg
                )
            ),
        )
    )
    expected_shape = _horizontal_shape(source_grid)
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
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    gm: np.ndarray | None = None,
    rstret: float | None = None,
    num_threads: int | None = None,
) -> dict[str, np.ndarray]:
    """Decompose horizontal wind ``(u, v)`` into rotational and divergent components.

    Executes ``UVTVD -> RLAPIN / VDTUV -> LEINV -> FTINV`` in a single
    bounded-chunk Pure-Rust pass returning a dict with ``"u_rot"``, ``"v_rot"``,
    ``"u_div"``, ``"v_div"``, and optionally ``"psi"``, ``"chi"`` (via
    ``include_potentials``), ``"vo"``, ``"div"`` (via ``include_vordiv``), and
    kinetic energy ``"ke" = 0.5 * (u^2 + v^2)`` (via ``include_ke``).

    Conventions match :func:`spectral_streamfunction_velocity_potential`:
    ``u_rot = -d(psi)/dy``, ``v_rot = d(psi)/dx`` and
    ``u_div = d(chi)/dx``, ``v_div = d(chi)/dy``, satisfying
    ``u_rot + u_div == u`` and ``v_rot + v_div == v`` to ``< 1e-13`` on
    band-limited fields. Optional ``gm`` / ``rstret`` applies Schmidt map-factor
    scaling on stretched spheres.
    """
    n_out = (
        4
        + (2 if include_potentials else 0)
        + (2 if include_vordiv else 0)
        + (1 if include_ke else 0)
    )
    merged_bufs, leading_shape, inv_perm, source_grid, _trunc, _dtype = (
        _run_wind_pair_kernel(
            u,
            v,
            grid=grid,
            ntrunc=ntrunc,
            axis=axis,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
            gm=gm,
            rstret=rstret,
            num_threads=num_threads,
            op_name="helmholtz_decomposition",
            n_active_fields=2 + n_out,
            kernel_fn=lambda backend, u_c, v_c, pl, trunc, gm_arg, r_arg, w_dt: {
                k: np.asarray(arr_c, dtype=w_dt)
                for k, arr_c in backend.helmholtz_decomposition(
                    u_c,
                    v_c,
                    pl,
                    trunc,
                    include_potentials=bool(include_potentials),
                    include_vordiv=bool(include_vordiv),
                    include_ke=bool(include_ke),
                    gm=gm_arg,
                    rstret=r_arg,
                ).items()
            },
        )
    )
    return _restore_wind_dict_shapes(
        merged_bufs,
        leading_shape + _horizontal_shape(source_grid),
        inv_perm,
    )


def fpuv2kp(
    u_or_vor: np.ndarray,
    v_or_div: np.ndarray,
    *,
    grid: str | GaussianGrid | None = None,
    ntrunc: int | None = None,
    include_vordiv: bool = True,
    include_ke: bool = True,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
    missing_policy: str = "error",
    gm: np.ndarray | None = None,
    rstret: float | None = None,
    num_threads: int | None = None,
) -> dict[str, np.ndarray]:
    """OpenIFS ``FPUV2KP`` conversion from ``(u, v)`` or ``(vo, div)`` to ``(psi, chi, vo, div, ke)``.

    - When ``grid is None``: transforms spectral ``(vorticity, divergence)`` into
      ``{"psi": psi_spec, "chi": chi_spec}`` via :func:`spectral_streamfunction_velocity_potential`.
    - When ``grid`` is provided: transforms grid-point ``(u, v)`` into grid-point
      ``{"psi", "chi"}`` plus optional ``"vo"``, ``"div"``, and ``"ke"`` in a
      single fused bounded-chunk Rust pass (with optional ``gm``/``rstret``
      map-factor scaling).
    """
    if grid is None:
        psi_s, chi_s = spectral_streamfunction_velocity_potential(
            u_or_vor,
            v_or_div,
            grid=None,
            ntrunc=ntrunc,
            axis=axis,
            chunk_size=chunk_size,
            spectral_input=True,
            num_threads=num_threads,
        )
        return {"psi": psi_s, "chi": chi_s}

    n_out = 2 + (2 if include_vordiv else 0) + (1 if include_ke else 0)
    merged_bufs, leading_shape, inv_perm, source_grid, _trunc, _dtype = (
        _run_wind_pair_kernel(
            u_or_vor,
            v_or_div,
            grid=grid,
            ntrunc=ntrunc,
            axis=axis,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
            gm=gm,
            rstret=rstret,
            num_threads=num_threads,
            op_name="fpuv2kp",
            n_active_fields=2 + n_out,
            kernel_fn=lambda backend, u_c, v_c, pl, trunc, gm_arg, r_arg, w_dt: {
                k: np.asarray(arr_c, dtype=w_dt)
                for k, arr_c in backend.fpuv2kp_grid(
                    u_c,
                    v_c,
                    pl,
                    trunc,
                    include_vordiv=bool(include_vordiv),
                    include_ke=bool(include_ke),
                    gm=gm_arg,
                    rstret=r_arg,
                ).items()
            },
        )
    )
    return _restore_wind_dict_shapes(
        merged_bufs,
        leading_shape + _horizontal_shape(source_grid),
        inv_perm,
    )


def spectral_norms(
    coefficients: np.ndarray,
    *,
    ntrunc: int | None = None,
    axis: int = -1,
    metric: np.ndarray | None = None,
    zero_below_eps: bool = False,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> dict[str, np.ndarray | float]:
    """Compute exact OpenIFS ``SPECNORM`` / ``FPSPNORMS`` total and per-wavenumber norms.

    Returns ``"rms"``, ``"total_energy"``, ``"energy_by_n"`` (shape
    ``leading_shape + (ntrunc + 1,)``), ``"rms_by_n"``, and ``"energy_by_m"``
    in ``float64`` (scalar floats for 1D input). Under IFS normalization with
    default unit metric, ``rms`` equals the exact global area-weighted RMS of the
    synthesized grid-point field (Parseval's theorem). Optional ``metric`` of
    length ``ntrunc + 1`` weights total-wavenumber energy terms (e.g., ``-RLAPIN``
    for wind KE), and ``zero_below_eps=True`` clamps sub-``1e-14`` noise.
    """
    arr = np.asarray(coefficients)
    moved, leading_shape, nspec2, _ = _normalize_spectral_axis(arr, axis)
    resolved_ntrunc = _default_coefficient_ntrunc(ntrunc, nspec2)
    metric_arg = (
        None if metric is None else np.ascontiguousarray(metric, dtype=np.float64)
    )
    backend = _import_helmholtz_backend()
    work_dtype = (
        np.dtype(np.float32) if moved.dtype == np.float32 else np.dtype(np.float64)
    )

    if arr.ndim == 1:
        _validate_chunk_size_arg(chunk_size, 1)
        moved_c = _ensure_work_contiguous(moved, work_dtype)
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

    nfield = math.prod(leading_shape) if leading_shape else 1
    op_profile = _spectral_coeffs_cost_profile(
        resolved_ntrunc,
        work_dtype.itemsize,
        name="spectral_norms",
        n_active_fields=1,
    )
    raw_merged = _run_slabbed_batch(
        nfield,
        nspec2,
        work_dtype.itemsize,
        n_active_fields=1,
        chunk_size=chunk_size,
        operator=op_profile,
        num_threads=num_threads,
        rust_self_chunked=True,
        inputs_contiguous=_is_work_contiguous(moved, work_dtype=work_dtype),
        run_chunk=lambda start, stop: {
            k: np.asarray(v, dtype=np.float64)
            for k, v in backend.spectral_norms(
                _slice_batch_contiguous(moved, leading_shape, start, stop, work_dtype),
                int(resolved_ntrunc),
                metric=metric_arg,
                zero_below_eps=bool(zero_below_eps),
            ).items()
        },
    )
    stride = resolved_ntrunc + 1
    return {
        "rms": raw_merged["rms"].reshape(leading_shape),
        "total_energy": raw_merged["total_energy"].reshape(leading_shape),
        "energy_by_n": raw_merged["energy_by_n"].reshape(leading_shape + (stride,)),
        "rms_by_n": raw_merged["rms_by_n"].reshape(leading_shape + (stride,)),
        "energy_by_m": raw_merged["energy_by_m"].reshape(leading_shape + (stride,)),
    }


def _format_ke_spectrum(
    raw_merged: dict[str, np.ndarray],
    leading_shape: tuple[int, ...],
    resolved_ntrunc: int,
) -> dict[str, np.ndarray]:
    out_shape = leading_shape + (resolved_ntrunc + 1,)
    return {
        "wavenumber": raw_merged["wavenumber"],
        "total": raw_merged["total"].reshape(out_shape),
        "rotational": raw_merged["rotational"].reshape(out_shape),
        "divergent": raw_merged["divergent"].reshape(out_shape),
    }


def kinetic_energy_spectrum(
    u_or_vor: np.ndarray,
    v_or_div: np.ndarray,
    *,
    grid: str | GaussianGrid | None = None,
    ntrunc: int | None = None,
    spectral_input: bool = False,
    axis: int | tuple[int, ...] = -1,
    chunk_size: int | Literal["auto"] | None = "auto",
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
        (
            vor_moved,
            div_moved,
            _coeff_axis,
            leading_shape,
            nspec2,
            resolved_ntrunc,
            work_dtype,
        ) = _prepare_spectral_pair(u_or_vor, v_or_div, ntrunc=ntrunc, axis=axis)
        nfield = math.prod(leading_shape) if leading_shape else 1
        op_profile = _spectral_coeffs_cost_profile(
            resolved_ntrunc,
            work_dtype.itemsize,
            name="kinetic_energy_spectrum_spectral",
            n_active_fields=2,
        )
        raw_merged = _run_slabbed_batch(
            nfield,
            nspec2,
            work_dtype.itemsize,
            n_active_fields=2,
            chunk_size=chunk_size,
            operator=op_profile,
            num_threads=num_threads,
            dict_shared_keys=frozenset({"wavenumber"}),
            rust_self_chunked=True,
            inputs_contiguous=_is_work_contiguous(
                vor_moved, div_moved, work_dtype=work_dtype
            ),
            run_chunk=lambda start, stop: {
                k: np.asarray(v, dtype=np.int64 if k == "wavenumber" else np.float64)
                for k, v in backend.kinetic_energy_spectrum_spectral(
                    _slice_batch_contiguous(
                        vor_moved,
                        leading_shape,
                        start,
                        stop,
                        work_dtype,
                        flatten_tail=bool(leading_shape),
                    ),
                    _slice_batch_contiguous(
                        div_moved,
                        leading_shape,
                        start,
                        stop,
                        work_dtype,
                        flatten_tail=bool(leading_shape),
                    ),
                    int(resolved_ntrunc),
                ).items()
            },
        )
        return _format_ke_spectrum(raw_merged, leading_shape, resolved_ntrunc)

    raw_merged, leading_shape, _inv_perm, _grid, resolved_ntrunc, _dtype = (
        _run_wind_pair_kernel(
            u_or_vor,
            v_or_div,
            grid=grid,
            ntrunc=ntrunc,
            axis=axis,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
            gm=gm,
            rstret=rstret,
            num_threads=num_threads,
            op_name="kinetic_energy_spectrum",
            n_active_fields=2,
            dict_shared_keys=frozenset({"wavenumber"}),
            kernel_fn=lambda b_mod, u_c, v_c, pl, trunc, gm_arg, r_arg, _w_dt: {
                k: np.asarray(v, dtype=np.int64 if k == "wavenumber" else np.float64)
                for k, v in b_mod.kinetic_energy_spectrum_grid(
                    u_c, v_c, pl, trunc, gm=gm_arg, rstret=r_arg
                ).items()
            },
        )
    )
    return _format_ke_spectrum(raw_merged, leading_shape, resolved_ntrunc)


# ---------------------------------------------------------------------------
# Biperiodic 2D LAM (etrans) & HEALPix Spherical Harmonic API
# ---------------------------------------------------------------------------


def lam_geometry_info(
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    nmsmax: int,
    nsmax: int,
) -> dict[str, Any]:
    """Return LAM elliptic spectral geometry metadata for a ``(ny, nx)`` biperiodic domain.

    Returns a dictionary containing fundamental angular wavenumbers ``exwn = 2*pi/(nx*dx)``
    and ``eywn = 2*pi/(ny*dy)``, active mode counts ``n_modes`` and ``nspec2 = 2*n_modes``,
    per-wavenumber ``m_offsets``/``m_counts``, and mode coordinate vectors for the
    elliptic truncation ``(m / nmsmax)^2 + (n / nsmax)^2 <= 1``.
    """
    backend = _import_helmholtz_backend()
    return dict(
        backend.lam_geometry_info(
            int(nx), int(ny), float(dx), float(dy), int(nmsmax), int(nsmax)
        )
    )


def _run_lam_batch(
    arr: np.ndarray,
    *,
    min_ndim: int,
    tail_ndim: int,
    nx: int,
    ny: int,
    nmsmax: int,
    nsmax: int,
    cols_per_unit: int,
    n_active_fields: int,
    out_tail_shape: tuple[int, ...],
    chunk_size: int | Literal["auto"] | None,
    num_threads: int | None,
    op_name: str,
    err_msg: str,
    kernel_fn: Callable[[Any, np.ndarray, np.dtype[Any]], Any],
) -> Any:
    if arr.ndim < min_ndim:
        raise ValueError(err_msg)
    work_dtype = (
        np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)
    )
    lead_shape = arr.shape[:-tail_ndim]
    nfield = math.prod(lead_shape) if lead_shape else 1
    backend = _import_helmholtz_backend()
    op_profile = _lam_operator_cost_profile(
        nx,
        ny,
        nmsmax,
        nsmax,
        work_dtype.itemsize,
        name=op_name,
        n_active_fields=n_active_fields,
        cols_per_unit=cols_per_unit,
    )
    res = _run_slabbed_batch(
        nfield,
        cols_per_unit,
        work_dtype.itemsize,
        n_active_fields=n_active_fields,
        chunk_size=chunk_size,
        operator=op_profile,
        num_threads=num_threads,
        rust_self_chunked=True,
        inputs_contiguous=_is_work_contiguous(arr, work_dtype=work_dtype),
        run_chunk=lambda start, stop: kernel_fn(
            backend,
            _slice_batch_contiguous(
                arr, lead_shape, start, stop, work_dtype, flatten_tail=False
            ),
            work_dtype,
        ),
    )
    if not lead_shape:
        return res
    if isinstance(res, dict):
        return {
            k: np.asarray(v, dtype=np.float64).reshape(lead_shape)
            for k, v in res.items()
        }
    if isinstance(res, tuple):
        return tuple(
            np.asarray(item, dtype=work_dtype).reshape(lead_shape + out_tail_shape)
            for item in res
        )
    arr_out = np.asarray(res, dtype=work_dtype)
    resolved_tail = out_tail_shape if out_tail_shape else (arr_out.shape[-1],)
    return arr_out.reshape(lead_shape + resolved_tail)


def lam_fit(
    values: np.ndarray,
    *,
    dx: float,
    dy: float,
    nmsmax: int,
    nsmax: int,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> np.ndarray:
    """Forward 2D biperiodic LAM spectral transform (``EDIR_TRANS``): ``(..., ny, nx) -> (..., nspec2)``.

    Transforms real grid-point fields (2D ``(ny, nx)`` or arbitrary leading batch
    dims ``(..., ny, nx)``) onto the compact non-redundant elliptic half-plane
    spectrum of length ``nspec2 = 2 * n_modes`` satisfying
    ``(m / nmsmax)^2 + (n / nsmax)^2 <= 1`` with ``nmsmax <= nx // 2`` and
    ``nsmax <= ny // 2``. Preserves native ``float32``/``float64`` precision.
    """
    arr = np.asarray(values)
    ny = arr.shape[-2] if arr.ndim >= 2 else 1
    nx = arr.shape[-1] if arr.ndim >= 2 else 1
    return _run_lam_batch(
        arr,
        min_ndim=2,
        tail_ndim=2,
        nx=nx,
        ny=ny,
        nmsmax=nmsmax,
        nsmax=nsmax,
        cols_per_unit=ny * nx,
        n_active_fields=2,
        out_tail_shape=(),
        chunk_size=chunk_size,
        num_threads=num_threads,
        op_name="lam_fit",
        err_msg="lam_fit expects at least 2D array (..., ny, nx)",
        kernel_fn=lambda backend, inp, w_dt: np.asarray(
            backend.lam_fit(inp, float(dx), float(dy), int(nmsmax), int(nsmax)),
            dtype=w_dt,
        ),
    )


def lam_synthesis(
    coefficients: np.ndarray,
    *,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    nmsmax: int,
    nsmax: int,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> np.ndarray:
    """Inverse 2D biperiodic LAM spectral transform (``EINV_TRANS``): ``(..., nspec2) -> (..., ny, nx)``.

    Reconstructs real grid-point fields of shape ``(..., ny, nx)`` from compact
    elliptic spectra ``(..., nspec2)`` produced by :func:`lam_fit`, preserving
    native ``float32``/``float64`` precision and exact Parseval round-trip on
    elliptic-band-limited fields.
    """
    arr = np.asarray(coefficients)
    nspec2 = arr.shape[-1] if arr.ndim >= 1 else 1
    return _run_lam_batch(
        arr,
        min_ndim=1,
        tail_ndim=1,
        nx=nx,
        ny=ny,
        nmsmax=nmsmax,
        nsmax=nsmax,
        cols_per_unit=max(int(ny) * int(nx), int(nspec2)),
        n_active_fields=2,
        out_tail_shape=(int(ny), int(nx)),
        chunk_size=chunk_size,
        num_threads=num_threads,
        op_name="lam_synthesis",
        err_msg="lam_synthesis expects at least 1D array (..., nspec2)",
        kernel_fn=lambda backend, inp, w_dt: np.asarray(
            backend.lam_synthesis(
                inp, int(nx), int(ny), float(dx), float(dy), int(nmsmax), int(nsmax)
            ),
            dtype=w_dt,
        ),
    )


def lam_derivatives(
    values: np.ndarray,
    *,
    dx: float,
    dy: float,
    nmsmax: int,
    nsmax: int,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute grid-space 2D LAM spectral derivatives ``(df/dx, df/dy)`` (``ESPNSDE`` + E-W).

    Fuses forward 2D FFT, spectral multiplication by ``i * k_x`` and
    ``i * k_y`` (zeroing even-grid Nyquist derivatives for real-valued
    self-adjointness), and inverse 2D FFT without allocating full-3D intermediate
    spectral arrays. Accepts ``(..., ny, nx)`` and returns ``(df/dx, df/dy)``
    with identical shape and ``float32``/``float64`` precision.
    """
    arr = np.asarray(values)
    ny = arr.shape[-2] if arr.ndim >= 2 else 1
    nx = arr.shape[-1] if arr.ndim >= 2 else 1
    return _run_lam_batch(
        arr,
        min_ndim=2,
        tail_ndim=2,
        nx=nx,
        ny=ny,
        nmsmax=nmsmax,
        nsmax=nsmax,
        cols_per_unit=ny * nx,
        n_active_fields=3,
        out_tail_shape=(ny, nx),
        chunk_size=chunk_size,
        num_threads=num_threads,
        op_name="lam_derivatives",
        err_msg="lam_derivatives expects at least 2D array (..., ny, nx)",
        kernel_fn=lambda backend, inp, w_dt: tuple(
            np.asarray(item, dtype=w_dt)
            for item in backend.lam_derivatives(
                inp, float(dx), float(dy), int(nmsmax), int(nsmax)
            )
        ),
    )


def lam_derivatives_spectral(
    coefficients: np.ndarray,
    *,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    nmsmax: int,
    nsmax: int,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute spectral-space 2D LAM derivatives ``(d/dx, d/dy)`` on ``(..., nspec2)`` spectra.

    Multiplies active elliptic modes by ``i * k_x`` and ``i * k_y`` directly in
    spectral space (setting even-dimension Nyquist derivatives to zero); see
    :func:`lam_fit` for ``nspec2`` layout.
    """
    arr = np.asarray(coefficients)
    nspec2 = arr.shape[-1] if arr.ndim >= 1 else 1
    return _run_lam_batch(
        arr,
        min_ndim=1,
        tail_ndim=1,
        nx=nx,
        ny=ny,
        nmsmax=nmsmax,
        nsmax=nsmax,
        cols_per_unit=nspec2,
        n_active_fields=3,
        out_tail_shape=(nspec2,),
        chunk_size=chunk_size,
        num_threads=num_threads,
        op_name="lam_derivatives_spectral",
        err_msg="lam_derivatives_spectral expects at least 1D array (..., nspec2)",
        kernel_fn=lambda backend, inp, w_dt: tuple(
            np.asarray(item, dtype=w_dt)
            for item in backend.lam_derivatives_spectral(
                inp, int(nx), int(ny), float(dx), float(dy), int(nmsmax), int(nsmax)
            )
        ),
    )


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
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> tuple[np.ndarray, np.ndarray, float | np.ndarray, float | np.ndarray]:
    """Convert spectral LAM winds ``(u_spec, v_spec)`` to ``(vor, div, mean_u, mean_v)`` (``EUVTVD``).

    Evaluates ``zeta_hat = i*k_x*v_hat - i*k_y*u_hat`` (positive cyclonic
    vorticity) and ``D_hat = i*k_x*u_hat + i*k_y*v_hat`` on ``(..., nspec2)``
    inputs, extracting the domain-mean ``(0, 0)`` mode into ``(mean_u, mean_v)``
    (scalar floats for 1D inputs, ``float64`` arrays of shape ``lead_shape`` for
    batched inputs).
    """
    u_arr = np.asarray(u_spec)
    v_arr = np.asarray(v_spec)
    if u_arr.shape != v_arr.shape or u_arr.ndim < 1:
        raise ValueError(
            "u_spec and v_spec must have identical >=1D shapes (..., nspec2)"
        )
    work_dtype = (
        np.dtype(np.float32)
        if (u_arr.dtype == np.float32 and v_arr.dtype == np.float32)
        else np.dtype(np.float64)
    )
    lead_shape, nspec2 = u_arr.shape[:-1], u_arr.shape[-1]
    nfield = math.prod(lead_shape) if lead_shape else 1
    backend = _import_helmholtz_backend()
    op_profile = _lam_operator_cost_profile(
        nx,
        ny,
        nmsmax,
        nsmax,
        work_dtype.itemsize,
        name="lam_uv_to_vordiv",
        n_active_fields=4,
        cols_per_unit=nspec2,
    )

    def _run_chunk(start: int, stop: int) -> tuple[Any, Any, Any, Any]:
        u_in = _slice_batch_contiguous(
            u_arr, lead_shape, start, stop, work_dtype, flatten_tail=False
        )
        v_in = _slice_batch_contiguous(
            v_arr, lead_shape, start, stop, work_dtype, flatten_tail=False
        )
        vor, div, mean_u, mean_v = backend.lam_uv_to_vordiv(
            u_in, v_in, int(nx), int(ny), float(dx), float(dy), int(nmsmax), int(nsmax)
        )
        vor_out = np.asarray(vor, dtype=work_dtype)
        div_out = np.asarray(div, dtype=work_dtype)
        if not lead_shape:
            return vor_out, div_out, float(mean_u), float(mean_v)
        return (
            vor_out,
            div_out,
            np.asarray(mean_u, dtype=np.float64),
            np.asarray(mean_v, dtype=np.float64),
        )

    res = _run_slabbed_batch(
        nfield,
        nspec2,
        work_dtype.itemsize,
        n_active_fields=4,
        chunk_size=chunk_size,
        operator=op_profile,
        num_threads=num_threads,
        rust_self_chunked=True,
        inputs_contiguous=_is_work_contiguous(u_arr, v_arr, work_dtype=work_dtype),
        run_chunk=_run_chunk,
    )
    if not lead_shape:
        return res
    vor_all, div_all, mu_all, mv_all = res
    return (
        vor_all.reshape(lead_shape + (nspec2,)),
        div_all.reshape(lead_shape + (nspec2,)),
        mu_all.reshape(lead_shape),
        mv_all.reshape(lead_shape),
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
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Invert spectral LAM ``(vor_spec, div_spec)`` to ``(u_spec, v_spec)`` (``EVDTUV``).

    Recovers ``u_hat = (-i*k_x*D_hat + i*k_y*zeta_hat) / k^2`` and
    ``v_hat = (-i*k_y*D_hat - i*k_x*zeta_hat) / k^2`` for ``k^2 = k_x^2 + k_y^2 > 0``
    and injects optional ``(mean_u, mean_v)`` into mode ``(0, 0)`` (defaulting to
    ``0.0``). Accepts 1D ``(nspec2,)`` or batched ``(..., nspec2)`` spectra.
    """
    vor_arr = np.asarray(vor_spec)
    div_arr = np.asarray(div_spec)
    if vor_arr.shape != div_arr.shape or vor_arr.ndim < 1:
        raise ValueError(
            "vor_spec and div_spec must have identical >=1D shapes (..., nspec2)"
        )
    work_dtype = (
        np.dtype(np.float32)
        if (vor_arr.dtype == np.float32 and div_arr.dtype == np.float32)
        else np.dtype(np.float64)
    )
    lead_shape, nspec2 = vor_arr.shape[:-1], vor_arr.shape[-1]
    nfield = math.prod(lead_shape) if lead_shape else 1
    backend = _import_helmholtz_backend()
    op_profile = _lam_operator_cost_profile(
        nx,
        ny,
        nmsmax,
        nsmax,
        work_dtype.itemsize,
        name="lam_vordiv_to_uv",
        n_active_fields=4,
        cols_per_unit=nspec2,
    )

    def _prep_mean_vec(m_val: Any, name: str) -> float | np.ndarray | None:
        if m_val is None:
            return None
        if isinstance(m_val, (bool, np.bool_)):
            raise ValueError(
                f"{name} must be a numeric scalar or array of shape {lead_shape}, got bool"
            )
        m_arr = np.asarray(m_val)
        if m_arr.dtype == np.bool_:
            raise ValueError(
                f"{name} must be a numeric scalar or array of shape {lead_shape}, got bool"
            )
        if m_arr.ndim == 0:
            return float(m_arr.item())
        if not lead_shape:
            raise ValueError(
                f"{name} must be a scalar for 1D vor_spec/div_spec, got shape {m_arr.shape}"
            )
        if m_arr.shape != lead_shape:
            raise ValueError(
                f"{name} shape {m_arr.shape} must match leading batch shape {lead_shape}"
            )
        return np.ascontiguousarray(m_arr, dtype=np.float64).reshape(-1)

    mu_prepped = _prep_mean_vec(mean_u, "mean_u")
    mv_prepped = _prep_mean_vec(mean_v, "mean_v")

    def _slice_mean(
        m_prep: float | np.ndarray | None, start: int, stop: int
    ) -> float | np.ndarray | None:
        if m_prep is None or isinstance(m_prep, float):
            return m_prep
        return m_prep[start:stop]

    u_res, v_res = _run_slabbed_batch(
        nfield,
        nspec2,
        work_dtype.itemsize,
        n_active_fields=4,
        chunk_size=chunk_size,
        operator=op_profile,
        num_threads=num_threads,
        rust_self_chunked=True,
        inputs_contiguous=_is_work_contiguous(vor_arr, div_arr, work_dtype=work_dtype),
        run_chunk=lambda start, stop: tuple(
            np.asarray(item, dtype=work_dtype)
            for item in backend.lam_vordiv_to_uv(
                _slice_batch_contiguous(
                    vor_arr, lead_shape, start, stop, work_dtype, flatten_tail=False
                ),
                _slice_batch_contiguous(
                    div_arr, lead_shape, start, stop, work_dtype, flatten_tail=False
                ),
                int(nx),
                int(ny),
                float(dx),
                float(dy),
                int(nmsmax),
                int(nsmax),
                mean_u=_slice_mean(mu_prepped, start, stop),
                mean_v=_slice_mean(mv_prepped, start, stop),
            )
        ),
    )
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
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> np.ndarray:
    """Apply a fused grid-space 2D LAM spectral filter to ``(..., ny, nx)`` fields.

    Filters over normalized elliptic wavenumber radius
    ``r = sqrt((m / nmsmax)^2 + (n / nsmax)^2)`` without materializing
    intermediate spectral buffers. Supported ``kind`` values: ``"elliptic"``
    (sharp truncation at ``r <= 1``), ``"gaussian"`` (``exp(-(r / cutoff)^(2 * exponent))``),
    ``"exponential"`` (``1`` for ``r <= cutoff``, else ``exp(-strength * ((r - cutoff) / (1 - cutoff))^order)``),
    and ``"custom"`` (explicit real weights of length ``n_modes``).
    """
    arr = np.asarray(values)
    ny = arr.shape[-2] if arr.ndim >= 2 else 1
    nx = arr.shape[-1] if arr.ndim >= 2 else 1
    return _run_lam_batch(
        arr,
        min_ndim=2,
        tail_ndim=2,
        nx=nx,
        ny=ny,
        nmsmax=nmsmax,
        nsmax=nsmax,
        cols_per_unit=ny * nx,
        n_active_fields=2,
        out_tail_shape=(ny, nx),
        chunk_size=chunk_size,
        num_threads=num_threads,
        op_name="lam_spectral_filter",
        err_msg="lam_spectral_filter expects at least 2D array (..., ny, nx)",
        kernel_fn=lambda backend, inp, w_dt: np.asarray(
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
            dtype=w_dt,
        ),
    )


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
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> np.ndarray:
    """Apply a 2D LAM filter directly to ``(..., nspec2)`` elliptic spectral coefficients.

    Uses the same ``kind`` profiles and ``weights`` contract as
    :func:`lam_spectral_filter` without an FFT round-trip.
    """
    arr = np.asarray(coefficients)
    nspec2 = arr.shape[-1] if arr.ndim >= 1 else 1
    return _run_lam_batch(
        arr,
        min_ndim=1,
        tail_ndim=1,
        nx=nx,
        ny=ny,
        nmsmax=nmsmax,
        nsmax=nsmax,
        cols_per_unit=nspec2,
        n_active_fields=2,
        out_tail_shape=(nspec2,),
        chunk_size=chunk_size,
        num_threads=num_threads,
        op_name="lam_spectral_filter_coeffs",
        err_msg="lam_spectral_filter_coeffs expects at least 1D array (..., nspec2)",
        kernel_fn=lambda backend, inp, w_dt: np.asarray(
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
            dtype=w_dt,
        ),
    )


def lam_spectral_norms(
    coefficients: np.ndarray,
    *,
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    nmsmax: int,
    nsmax: int,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> dict[str, float | np.ndarray]:
    """Compute exact Parseval L2 norms for ``(..., nspec2)`` biperiodic LAM spectra.

    Returns ``{"rms", "total_energy", "mean", "max_amp"}`` as scalar floats for
    1D ``(nspec2,)`` input or ``float64`` arrays of shape ``leading_shape`` for
    batched inputs. Under Parseval's theorem, ``rms`` equals the exact grid-space
    L2 RMS of the synthesized biperiodic field.
    """
    arr = np.asarray(coefficients)
    nspec2 = arr.shape[-1] if arr.ndim >= 1 else 1
    lead_shape = arr.shape[:-1] if arr.ndim >= 1 else ()
    res = _run_lam_batch(
        arr,
        min_ndim=1,
        tail_ndim=1,
        nx=nx,
        ny=ny,
        nmsmax=nmsmax,
        nsmax=nsmax,
        cols_per_unit=nspec2,
        n_active_fields=1,
        out_tail_shape=(),
        chunk_size=chunk_size,
        num_threads=num_threads,
        op_name="lam_spectral_norms",
        err_msg="lam_spectral_norms expects at least 1D array (..., nspec2)",
        kernel_fn=lambda backend, inp, _w_dt: backend.lam_spectral_norms(
            inp, int(nx), int(ny), float(dx), float(dy), int(nmsmax), int(nsmax)
        ),
    )
    if not lead_shape:
        return {k: float(v) for k, v in res.items()}
    return res


class LamSpectralTransform:
    """Reusable biperiodic 2D LAM spectral transform handle (ECMWF ``ecTrans`` / ALADIN).

    Encapsulates elliptic truncation ``(nmsmax, nsmax)`` (defaulting to Nyquist
    ``(nx // 2, ny // 2)``) on a ``(ny, nx)`` grid with spacing ``(dx, dy)`` in
    meters, and optionally tracks a physical ``C+I`` sub-domain paired with a
    bi-periodic ``E-zone`` via :meth:`with_ezone` for non-periodic regional
    fields.
    """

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
        self.geometry = lam_geometry_info(
            self.nx, self.ny, self.dx, self.dy, self.nmsmax, self.nsmax
        )
        self.nx_ci = self.nx
        self.ny_ci = self.ny
        self.ex = 0
        self.ey = 0
        self.ezone_method = "boyd"
        self.boyd_scale: float | None = None
        self.seam_width: int | None = None
        self.seam_mix_scale: float | None = None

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
        seam_width: int | None = None,
        seam_mix_scale: float | None = None,
        fft_friendly: bool | None = None,
        nmsmax: int | None = None,
        nsmax: int | None = None,
    ) -> LamSpectralTransform:
        """Construct a :class:`LamSpectralTransform` on a bi-periodic ``C+I+E`` domain.

        Resolves extended shape ``(ny, nx)`` from ``e_width``, ``target_shape``, or
        automatic FFT-smooth sizing (``2^a * 3^b * 5^c >= 11`` / ``10%`` of
        ``C+I``), and stores ``ci_shape`` and ``ezone_method`` (``"boyd"``,
        ``"boyd_tanh"``, ``"spline"``/``"fpgelz0"``, ``"cosine"``/``"davies"``,
        or ``"seam"``/``"eseam"``) for seamless :meth:`filter_ci`,
        :meth:`derivatives_ci`, and :meth:`vordiv_ci` workflows.
        """
        from .lam_ezone import _canonical_method, _parse_int_nonneg, _resolve_ezone_dims

        canon = _canonical_method(method)
        scale_arg = None if boyd_scale is None else float(boyd_scale)
        if scale_arg is not None and (not np.isfinite(scale_arg) or scale_arg <= 0.0):
            raise ValueError(f"boyd_scale must be finite and > 0, got {boyd_scale!r}")
        seam_w_arg = (
            None if seam_width is None else _parse_int_nonneg(seam_width, "seam_width")
        )
        seam_mix_arg = None if seam_mix_scale is None else float(seam_mix_scale)
        if seam_mix_arg is not None and (
            not np.isfinite(seam_mix_arg) or seam_mix_arg <= 0.0
        ):
            raise ValueError(
                f"seam_mix_scale must be finite and > 0, got {seam_mix_scale!r}"
            )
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
        obj.seam_width = seam_w_arg
        obj.seam_mix_scale = seam_mix_arg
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

    def fit(
        self,
        values: np.ndarray,
        *,
        chunk_size: int | Literal["auto"] | None = "auto",
        num_threads: int | None = None,
    ) -> np.ndarray:
        """Forward 2D biperiodic LAM transform (``EDIR_TRANS``): ``(..., ny, nx) -> (..., nspec2)``.

        Supports 2D ``(ny, nx)`` or batched ``(nfield, ny, nx)`` arrays while preserving
        native ``float32``/``float64`` precision; delegates to :func:`lam_fit`.
        """
        return lam_fit(
            values,
            dx=self.dx,
            dy=self.dy,
            nmsmax=self.nmsmax,
            nsmax=self.nsmax,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )

    def synthesis(
        self,
        coefficients: np.ndarray,
        *,
        chunk_size: int | Literal["auto"] | None = "auto",
        num_threads: int | None = None,
    ) -> np.ndarray:
        """Inverse 2D biperiodic LAM transform (``EINV_TRANS``): ``(..., nspec2) -> (..., ny, nx)``.

        Accepts 1D ``(nspec2,)`` or batched 2D ``(nfield, nspec2)`` spectra; see :func:`lam_synthesis`.
        """
        return lam_synthesis(
            coefficients,
            nx=self.nx,
            ny=self.ny,
            dx=self.dx,
            dy=self.dy,
            nmsmax=self.nmsmax,
            nsmax=self.nsmax,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )

    def derivatives(
        self,
        values: np.ndarray,
        *,
        chunk_size: int | Literal["auto"] | None = "auto",
        num_threads: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute grid-space horizontal derivatives ``(df/dx, df/dy)`` of shape ``(..., ny, nx)``.

        Fuses forward FFT, spectral ``i*k_x`` / ``i*k_y`` differentiation, and inverse FFT
        for ``(ny, nx)`` or batched ``(nfield, ny, nx)`` inputs; see :func:`lam_derivatives`.
        """
        return lam_derivatives(
            values,
            dx=self.dx,
            dy=self.dy,
            nmsmax=self.nmsmax,
            nsmax=self.nsmax,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )

    def derivatives_spectral(
        self,
        coefficients: np.ndarray,
        *,
        chunk_size: int | Literal["auto"] | None = "auto",
        num_threads: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Differentiate ``(..., nspec2)`` spectra in-place via ``i*k_x`` and ``i*k_y``.

        Returns ``(df_dx_spec, df_dy_spec)`` matching input shape ``(nspec2,)`` or
        ``(nfield, nspec2)``; see :func:`lam_derivatives_spectral`.
        """
        return lam_derivatives_spectral(
            coefficients,
            nx=self.nx,
            ny=self.ny,
            dx=self.dx,
            dy=self.dy,
            nmsmax=self.nmsmax,
            nsmax=self.nsmax,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )

    def uv_to_vordiv(
        self,
        u_spec: np.ndarray,
        v_spec: np.ndarray,
        *,
        chunk_size: int | Literal["auto"] | None = "auto",
        num_threads: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray, float | np.ndarray, float | np.ndarray]:
        """Convert spectral winds ``(u_spec, v_spec)`` to ``(vor_spec, div_spec, mean_u, mean_v)`` (``EUVTVD``).

        Uses standard Cartesian sign conventions
        ``zeta_hat = i*k_x*v_hat - i*k_y*u_hat`` (positive cyclonic vorticity) and
        ``D_hat = i*k_x*u_hat + i*k_y*v_hat`` (divergence), extracting mode ``(0, 0)``
        into ``(mean_u, mean_v)``. Inputs of shape ``(nfield, nspec2)`` yield
        ``(nfield, nspec2)`` spectra and ``(nfield,)`` mean-wind vectors.
        """
        return lam_uv_to_vordiv(
            u_spec,
            v_spec,
            nx=self.nx,
            ny=self.ny,
            dx=self.dx,
            dy=self.dy,
            nmsmax=self.nmsmax,
            nsmax=self.nsmax,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )

    def vordiv_to_uv(
        self,
        vor_spec: np.ndarray,
        div_spec: np.ndarray,
        *,
        mean_u=None,
        mean_v=None,
        chunk_size: int | Literal["auto"] | None = "auto",
        num_threads: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Invert spectral ``(vor_spec, div_spec)`` plus optional ``(mean_u, mean_v)`` to ``(u_spec, v_spec)`` (``EVDTUV``).

        Evaluates ``u_hat = (-i*k_x*D_hat + i*k_y*zeta_hat) / k^2`` and
        ``v_hat = (-i*k_y*D_hat - i*k_x*zeta_hat) / k^2`` for ``k^2 = k_x^2 + k_y^2 > 0``,
        and sets mode ``(0, 0)`` from ``mean_u``/``mean_v`` (``0`` when omitted).
        Accepts 1D ``(nspec2,)`` or batched 2D ``(nfield, nspec2)`` inputs.
        """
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
            chunk_size=chunk_size,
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
        chunk_size: int | Literal["auto"] | None = "auto",
        num_threads: int | None = None,
    ) -> np.ndarray:
        """Apply fused grid-space elliptic spectral filtering on ``(..., ny, nx)`` fields.

        Supports ``kind`` in ``{"elliptic", "gaussian", "exponential", "custom"}``
        over normalized elliptic wavenumber radius ``cutoff``; see :func:`lam_spectral_filter`.
        """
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
            chunk_size=chunk_size,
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
        chunk_size: int | Literal["auto"] | None = "auto",
        num_threads: int | None = None,
    ) -> np.ndarray:
        """Filter ``(..., nspec2)`` spectral coefficients directly without FFT round-trip.

        Accepts 1D ``(nspec2,)`` or batched 2D ``(nfield, nspec2)`` spectra; see
        :func:`lam_spectral_filter_coeffs`.
        """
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
            chunk_size=chunk_size,
            num_threads=num_threads,
        )

    def norms(
        self,
        coefficients: np.ndarray,
        *,
        chunk_size: int | Literal["auto"] | None = "auto",
        num_threads: int | None = None,
    ) -> dict[str, float | np.ndarray]:
        """Compute Parseval L2 RMS, total energy, domain mean, and max amplitude on ``(..., nspec2)`` spectra.

        Returns scalar floats for 1D ``(nspec2,)`` input or ``(nfield,)`` arrays for
        batched 2D ``(nfield, nspec2)`` spectra; see :func:`lam_spectral_norms`.
        """
        return lam_spectral_norms(
            coefficients,
            nx=self.nx,
            ny=self.ny,
            dx=self.dx,
            dy=self.dy,
            nmsmax=self.nmsmax,
            nsmax=self.nsmax,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )

    def _resolve_ezone_overrides(
        self,
        method: str | None,
        boyd_scale: float | None,
        seam_width: int | None,
        seam_mix_scale: float | None,
    ) -> tuple[str, float | None, int | None, float | None]:
        return (
            self.ezone_method if method is None else method,
            self.boyd_scale if boyd_scale is None else boyd_scale,
            self.seam_width if seam_width is None else seam_width,
            self.seam_mix_scale if seam_mix_scale is None else seam_mix_scale,
        )

    def extend_ezone(
        self,
        values,
        *,
        method: str | None = None,
        boyd_scale: float | None = None,
        seam_width: int | None = None,
        seam_mix_scale: float | None = None,
        dims: tuple[str, str] | None = None,
        chunk_size: int | Literal["auto"] | None = "auto",
        num_threads: int | None = None,
    ):
        """Extend a ``C+I`` NumPy/Dask/xarray field to ``self.ext_shape`` ``(ny, nx)``.

        Preserves interior ``C+I`` values and constant fields bit-for-bit; delegates
        to :func:`fullpos.lam_ezone.lam_extend_ezone` with this handle's configured
        ``ezone_method``, ``boyd_scale``, ``seam_width``, and ``seam_mix_scale``
        unless overridden per call.
        """
        from .lam_ezone import lam_extend_ezone

        use_method, use_scale, use_seam_w, use_seam_mix = self._resolve_ezone_overrides(
            method, boyd_scale, seam_width, seam_mix_scale
        )
        return lam_extend_ezone(
            values,
            target_shape=(self.ny, self.nx),
            method=use_method,
            boyd_scale=use_scale,
            seam_width=use_seam_w,
            seam_mix_scale=use_seam_mix,
            fft_friendly=False,
            dims=dims,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )

    def crop_ci(
        self,
        values,
        ci_shape: tuple[int, int] | None = None,
        *,
        offset: tuple[int, int] = (0, 0),
        dims: tuple[str, str] | None = None,
        chunk_size: int | Literal["auto"] | None = "auto",
        num_threads: int | None = None,
    ):
        """Crop a ``C+I+E`` field back to ``ci_shape`` (defaulting to ``self.ci_shape``).

        Delegates to :func:`fullpos.lam_ezone.lam_crop_ci_domain`.
        """
        from .lam_ezone import lam_crop_ci_domain

        return lam_crop_ci_domain(
            values,
            ci_shape=self.ci_shape if ci_shape is None else ci_shape,
            offset=offset,
            dims=dims,
            chunk_size=chunk_size,
            num_threads=num_threads,
        )

    def _rechunk_ci(
        self,
        darr: Any,
        *,
        chunk_size: int | Literal["auto"] | None,
        op_name: str,
        n_active_fields: int,
    ) -> tuple[Any, np.dtype[Any]]:
        work_dtype = (
            np.dtype(np.float32) if darr.dtype == np.float32 else np.dtype(np.float64)
        )
        rechunk_spec: dict[int, int] = {}
        if len(darr.chunks[-2]) > 1:
            rechunk_spec[darr.ndim - 2] = -1
        if len(darr.chunks[-1]) > 1:
            rechunk_spec[darr.ndim - 1] = -1
        lead_0 = int(darr.shape[0]) if darr.ndim >= 3 else 1
        if darr.ndim >= 3 and lead_0 > 1:
            op_profile = _lam_operator_cost_profile(
                self.nx,
                self.ny,
                self.nmsmax,
                self.nsmax,
                work_dtype.itemsize,
                name=op_name,
                n_active_fields=n_active_fields,
                cols_per_unit=self.ny * self.nx,
            )
            eff_k = resolve_slab_chunk_size(
                lead_0,
                max(1, self.ny * self.nx),
                work_dtype.itemsize,
                n_active_fields=n_active_fields,
                chunk_size=chunk_size,
                operator=op_profile,
            )
            if chunk_size is not None and eff_k < max(darr.chunks[0]):
                rechunk_spec[0] = eff_k
        else:
            _validate_chunk_size_arg(chunk_size, max(1, lead_0))
        d_in = darr.rechunk(rechunk_spec) if rechunk_spec else darr
        return d_in, work_dtype

    def _run_ci_slabbed(
        self,
        arrays: tuple[np.ndarray, ...],
        *,
        chunk_size: int | Literal["auto"] | None,
        num_threads: int | None,
        op_name: str,
        n_active_fields: int,
        slab_fn: Callable[[tuple[np.ndarray, ...]], Any],
    ) -> Any:
        lead_shape = arrays[0].shape[:-2]
        ny_in, nx_in = int(arrays[0].shape[-2]), int(arrays[0].shape[-1])
        nfield = math.prod(lead_shape) if lead_shape else 1
        work_dtype = (
            np.dtype(np.float32)
            if all(a.dtype == np.float32 for a in arrays)
            else np.dtype(np.float64)
        )
        op_profile = _lam_operator_cost_profile(
            self.nx,
            self.ny,
            self.nmsmax,
            self.nsmax,
            work_dtype.itemsize,
            name=op_name,
            n_active_fields=n_active_fields,
            cols_per_unit=self.ny * self.nx,
        )
        res = _run_slabbed_batch(
            nfield,
            self.ny * self.nx,
            work_dtype.itemsize,
            n_active_fields=n_active_fields,
            chunk_size=chunk_size,
            operator=op_profile,
            num_threads=num_threads,
            run_chunk=lambda start, stop: slab_fn(
                tuple(
                    _slice_batch_contiguous(
                        a, lead_shape, start, stop, work_dtype, flatten_tail=False
                    )
                    for a in arrays
                )
            ),
        )
        if not lead_shape:
            return res
        out_shape = lead_shape + (ny_in, nx_in)
        if isinstance(res, tuple):
            return tuple(
                np.asarray(item, dtype=work_dtype).reshape(out_shape) for item in res
            )
        return np.asarray(res, dtype=work_dtype).reshape(out_shape)

    @staticmethod
    def _prepare_ci_da(
        da: Any,
        dims: tuple[str, str] | None,
    ) -> tuple[Any, tuple[str, ...], tuple[str, ...]]:
        from .lam_ezone import _detect_spatial_dims

        y_dim, x_dim = _detect_spatial_dims(da, dims=dims, attrs_hint=False)
        orig_dims = tuple(da.dims)
        lead_dims = tuple(d for d in orig_dims if d not in (y_dim, x_dim))
        ordered_dims = lead_dims + (y_dim, x_dim)
        da_ord = da if ordered_dims == orig_dims else da.transpose(*ordered_dims)
        return da_ord, orig_dims, ordered_dims

    @staticmethod
    def _wrap_ci_da(
        data: Any,
        *,
        da_ord: Any,
        ordered_dims: tuple[str, ...],
        orig_dims: tuple[str, ...],
        name: Any,
        attrs: dict[str, Any],
    ) -> Any:
        from ._xarray_compat import import_xarray

        xr = import_xarray()
        out_da = xr.DataArray(
            data, dims=ordered_dims, coords=da_ord.coords, name=name, attrs=attrs
        )
        return out_da if ordered_dims == orig_dims else out_da.transpose(*orig_dims)

    def _map_ci_lazy(
        self,
        arrays: tuple[Any, ...],
        *,
        chunk_size: int | Literal["auto"] | None,
        op_name: str,
        n_active_fields: int,
        err_msg: str,
        blk_fn: Callable[..., np.ndarray],
        n_outputs: int,
    ) -> Any:
        import dask.array as dask_da

        if len(arrays) == 1:
            d0 = arrays[0]
            if d0.ndim < 2:
                raise ValueError(err_msg)
            d_in, out_dtype = self._rechunk_ci(
                d0,
                chunk_size=chunk_size,
                op_name=op_name,
                n_active_fields=n_active_fields,
            )
            map_args: tuple[Any, ...] = (d_in,)
        else:
            u_d_in = (
                arrays[0]
                if is_dask_array(arrays[0])
                else dask_da.from_array(np.asarray(arrays[0]))
            )
            v_d_in = (
                arrays[1]
                if is_dask_array(arrays[1])
                else dask_da.from_array(np.asarray(arrays[1]))
            )
            if u_d_in.ndim < 2 or u_d_in.shape != v_d_in.shape:
                raise ValueError(err_msg)
            d_in, u_dt = self._rechunk_ci(
                u_d_in,
                chunk_size=chunk_size,
                op_name=op_name,
                n_active_fields=n_active_fields,
            )
            v_d = v_d_in.rechunk(d_in.chunks)
            out_dtype = (
                np.dtype(np.float32)
                if (u_dt == np.float32 and v_d.dtype == np.float32)
                else np.dtype(np.float64)
            )
            map_args = (d_in, v_d)

        if n_outputs == 1:
            return map_blocks_with_context(
                blk_fn,
                d_in,
                chunks=d_in.chunks,
                dtype=out_dtype,
                meta=np.empty((), dtype=out_dtype),
            )
        stacked = map_blocks_with_context(
            blk_fn,
            *map_args,
            new_axis=0,
            chunks=((n_outputs,), *d_in.chunks),
            dtype=out_dtype,
            meta=np.empty((), dtype=out_dtype),
        )
        return tuple(stacked[idx] for idx in range(n_outputs))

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
        seam_width: int | None = None,
        seam_mix_scale: float | None = None,
        dims: tuple[str, str] | None = None,
        chunk_size: int | Literal["auto"] | None = "auto",
        num_threads: int | None = None,
    ):
        """Filter a non-periodic regional ``C+I`` field via ``extend_ezone -> filter -> crop_ci``.

        Supports NumPy arrays ``(..., ny_ci, nx_ci)``, lazy Dask arrays (honoring
        planner leading-chunk sizing), and ``xarray.DataArray`` (preserving
        dimension order, coordinates, and appending CF ``history``).
        """
        from ._xarray_compat import is_dataarray
        from .lam_ezone import lam_crop_ci_domain, lam_extend_ezone
        from .metadata import append_history

        use_method, use_scale, use_seam_w, use_seam_mix = self._resolve_ezone_overrides(
            method, boyd_scale, seam_width, seam_mix_scale
        )

        if is_dataarray(values):
            da_ord, orig_dims, ordered_dims = self._prepare_ci_da(values, dims)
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
                seam_width=use_seam_w,
                seam_mix_scale=use_seam_mix,
                chunk_size=chunk_size,
                num_threads=num_threads,
            )
            attrs = append_history(
                values.attrs,
                f"fullpos LamSpectralTransform.filter_ci kind={kind} ezone={use_method}",
            )
            return self._wrap_ci_da(
                ci_out,
                da_ord=da_ord,
                ordered_dims=ordered_dims,
                orig_dims=orig_dims,
                name=values.name,
                attrs=attrs,
            )

        if is_dask_array(values):
            return self._map_ci_lazy(
                (values,),
                chunk_size=chunk_size,
                op_name="lam_filter_ci",
                n_active_fields=3,
                err_msg="filter_ci expects at least a 2D array (..., ny, nx)",
                n_outputs=1,
                blk_fn=lambda blk: self.filter_ci(
                    np.asarray(blk),
                    kind=kind,
                    cutoff=cutoff,
                    exponent=exponent,
                    order=order,
                    strength=strength,
                    weights=weights,
                    method=use_method,
                    boyd_scale=use_scale,
                    seam_width=use_seam_w,
                    seam_mix_scale=use_seam_mix,
                    chunk_size=chunk_size,
                    num_threads=num_threads,
                ),
            )

        arr = np.asarray(values)
        if arr.ndim < 2:
            raise ValueError("filter_ci expects at least a 2D array (..., ny, nx)")
        ny_in, nx_in = int(arr.shape[-2]), int(arr.shape[-1])

        def _slab_filter_ci(slabs: tuple[np.ndarray, ...]) -> np.ndarray:
            ext = lam_extend_ezone(
                slabs[0],
                target_shape=(self.ny, self.nx),
                method=use_method,
                boyd_scale=use_scale,
                seam_width=use_seam_w,
                seam_mix_scale=use_seam_mix,
                fft_friendly=False,
                chunk_size=None,
            )
            filt_ext = self.filter(
                ext,
                kind=kind,
                cutoff=cutoff,
                exponent=exponent,
                order=order,
                strength=strength,
                weights=weights,
                chunk_size=None,
            )
            del ext
            return lam_crop_ci_domain(filt_ext, (ny_in, nx_in), chunk_size=None)

        return self._run_ci_slabbed(
            (arr,),
            chunk_size=chunk_size,
            num_threads=num_threads,
            op_name="lam_filter_ci",
            n_active_fields=3,
            slab_fn=_slab_filter_ci,
        )

    def derivatives_ci(
        self,
        values,
        *,
        method: str | None = None,
        boyd_scale: float | None = None,
        seam_width: int | None = None,
        seam_mix_scale: float | None = None,
        dims: tuple[str, str] | None = None,
        chunk_size: int | Literal["auto"] | None = "auto",
        num_threads: int | None = None,
    ):
        """Compute regional ``C+I`` spectral derivatives via ``extend_ezone -> derivatives -> crop_ci``.

        Supports NumPy, lazy Dask (honoring planner leading-chunk sizing), and
        ``xarray.DataArray`` inputs using the same E-zone and coordinate-preservation
        contract as :meth:`filter_ci`.
        """
        from ._xarray_compat import is_dataarray
        from .lam_ezone import lam_crop_ci_domain, lam_extend_ezone
        from .metadata import append_history

        use_method, use_scale, use_seam_w, use_seam_mix = self._resolve_ezone_overrides(
            method, boyd_scale, seam_width, seam_mix_scale
        )

        if is_dataarray(values):
            da_ord, orig_dims, ordered_dims = self._prepare_ci_da(values, dims)
            dx_ci, dy_ci = self.derivatives_ci(
                da_ord.data,
                method=use_method,
                boyd_scale=use_scale,
                seam_width=use_seam_w,
                seam_mix_scale=use_seam_mix,
                chunk_size=chunk_size,
                num_threads=num_threads,
            )
            attrs = append_history(
                values.attrs,
                f"fullpos LamSpectralTransform.derivatives_ci ezone={use_method}",
            )
            return (
                self._wrap_ci_da(
                    dx_ci,
                    da_ord=da_ord,
                    ordered_dims=ordered_dims,
                    orig_dims=orig_dims,
                    name=None if values.name is None else f"d{values.name}_dx",
                    attrs=attrs,
                ),
                self._wrap_ci_da(
                    dy_ci,
                    da_ord=da_ord,
                    ordered_dims=ordered_dims,
                    orig_dims=orig_dims,
                    name=None if values.name is None else f"d{values.name}_dy",
                    attrs=attrs,
                ),
            )

        if is_dask_array(values):
            return self._map_ci_lazy(
                (values,),
                chunk_size=chunk_size,
                op_name="lam_derivatives_ci",
                n_active_fields=4,
                err_msg="derivatives_ci expects at least a 2D array (..., ny, nx)",
                n_outputs=2,
                blk_fn=lambda blk: np.stack(
                    self.derivatives_ci(
                        np.asarray(blk),
                        method=use_method,
                        boyd_scale=use_scale,
                        seam_width=use_seam_w,
                        seam_mix_scale=use_seam_mix,
                        chunk_size=chunk_size,
                        num_threads=num_threads,
                    ),
                    axis=0,
                ),
            )

        arr = np.asarray(values)
        if arr.ndim < 2:
            raise ValueError("derivatives_ci expects at least a 2D array (..., ny, nx)")
        ny_in, nx_in = int(arr.shape[-2]), int(arr.shape[-1])

        def _slab_deriv_ci(
            slabs: tuple[np.ndarray, ...],
        ) -> tuple[np.ndarray, np.ndarray]:
            ext = lam_extend_ezone(
                slabs[0],
                target_shape=(self.ny, self.nx),
                method=use_method,
                boyd_scale=use_scale,
                seam_width=use_seam_w,
                seam_mix_scale=use_seam_mix,
                fft_friendly=False,
                chunk_size=None,
            )
            df_dx_ext, df_dy_ext = self.derivatives(ext, chunk_size=None)
            del ext
            return (
                lam_crop_ci_domain(df_dx_ext, (ny_in, nx_in), chunk_size=None),
                lam_crop_ci_domain(df_dy_ext, (ny_in, nx_in), chunk_size=None),
            )

        return self._run_ci_slabbed(
            (arr,),
            chunk_size=chunk_size,
            num_threads=num_threads,
            op_name="lam_derivatives_ci",
            n_active_fields=4,
            slab_fn=_slab_deriv_ci,
        )

    def vordiv_ci(
        self,
        u,
        v,
        *,
        method: str | None = None,
        boyd_scale: float | None = None,
        seam_width: int | None = None,
        seam_mix_scale: float | None = None,
        dims: tuple[str, str] | None = None,
        chunk_size: int | Literal["auto"] | None = "auto",
        num_threads: int | None = None,
    ):
        """Compute regional ``C+I`` vorticity and divergence via ``extend_ezone -> EUVTVD -> synthesis -> crop_ci``.

        Streams along vertical slabs (sized via :func:`resolve_slab_chunk_size` and
        :class:`OperatorCostProfile`) to bound simultaneous intermediate E-zone and
        spectral buffers. Returns ``(vorticity, divergence)`` on the physical ``C+I``
        domain using positive-cyclonic Cartesian vorticity; for ``xarray.DataArray``
        inputs, sets CF ``units="s-1"`` and ``standard_name`` attributes alongside ``history``.
        """
        from ._xarray_compat import is_dataarray
        from .lam_ezone import lam_crop_ci_domain, lam_extend_ezone
        from .metadata import append_history

        use_method, use_scale, use_seam_w, use_seam_mix = self._resolve_ezone_overrides(
            method, boyd_scale, seam_width, seam_mix_scale
        )

        if is_dataarray(u) or is_dataarray(v):
            if not (is_dataarray(u) and is_dataarray(v)):
                raise ValueError(
                    "u and v must both be xarray.DataArray or both be NumPy arrays"
                )
            u_ord, orig_dims, ordered_dims = self._prepare_ci_da(u, dims)
            if tuple(v.dims) != orig_dims or u.shape != v.shape:
                raise ValueError(
                    "u and v DataArrays must have identical dims and shape"
                )
            v_ord = v if ordered_dims == orig_dims else v.transpose(*ordered_dims)
            vor_ci, div_ci = self.vordiv_ci(
                u_ord.data,
                v_ord.data,
                method=use_method,
                boyd_scale=use_scale,
                seam_width=use_seam_w,
                seam_mix_scale=use_seam_mix,
                chunk_size=chunk_size,
                num_threads=num_threads,
            )
            base_attrs = append_history(
                u.attrs,
                f"fullpos LamSpectralTransform.vordiv_ci ezone={use_method}",
            )
            return (
                self._wrap_ci_da(
                    vor_ci,
                    da_ord=u_ord,
                    ordered_dims=ordered_dims,
                    orig_dims=orig_dims,
                    name="vorticity",
                    attrs={
                        **base_attrs,
                        "units": "s-1",
                        "standard_name": "atmosphere_relative_vorticity",
                    },
                ),
                self._wrap_ci_da(
                    div_ci,
                    da_ord=u_ord,
                    ordered_dims=ordered_dims,
                    orig_dims=orig_dims,
                    name="divergence",
                    attrs={
                        **base_attrs,
                        "units": "s-1",
                        "standard_name": "divergence_of_wind",
                    },
                ),
            )

        if is_dask_array(u) or is_dask_array(v):
            return self._map_ci_lazy(
                (u, v),
                chunk_size=chunk_size,
                op_name="lam_vordiv_ci",
                n_active_fields=8,
                err_msg="vordiv_ci expects u and v with identical >=2D shapes (..., ny, nx)",
                n_outputs=2,
                blk_fn=lambda ub, vb: np.stack(
                    self.vordiv_ci(
                        np.asarray(ub),
                        np.asarray(vb),
                        method=use_method,
                        boyd_scale=use_scale,
                        seam_width=use_seam_w,
                        seam_mix_scale=use_seam_mix,
                        chunk_size=chunk_size,
                        num_threads=num_threads,
                    ),
                    axis=0,
                ),
            )

        u_arr = np.asarray(u)
        v_arr = np.asarray(v)
        if u_arr.ndim < 2 or u_arr.shape != v_arr.shape:
            raise ValueError(
                "vordiv_ci expects u and v with identical >=2D shapes (..., ny, nx)"
            )
        ny_in, nx_in = int(u_arr.shape[-2]), int(u_arr.shape[-1])

        def _slab_vordiv_ci(
            slabs: tuple[np.ndarray, ...],
        ) -> tuple[np.ndarray, np.ndarray]:
            u_ext = lam_extend_ezone(
                slabs[0],
                target_shape=(self.ny, self.nx),
                method=use_method,
                boyd_scale=use_scale,
                seam_width=use_seam_w,
                seam_mix_scale=use_seam_mix,
                fft_friendly=False,
                chunk_size=None,
            )
            v_ext = lam_extend_ezone(
                slabs[1],
                target_shape=(self.ny, self.nx),
                method=use_method,
                boyd_scale=use_scale,
                seam_width=use_seam_w,
                seam_mix_scale=use_seam_mix,
                fft_friendly=False,
                chunk_size=None,
            )
            u_spec = self.fit(u_ext, chunk_size=None)
            v_spec = self.fit(v_ext, chunk_size=None)
            del u_ext, v_ext
            vor_spec, div_spec, _, _ = self.uv_to_vordiv(
                u_spec, v_spec, chunk_size=None
            )
            del u_spec, v_spec
            vor_ext = self.synthesis(vor_spec, chunk_size=None)
            del vor_spec
            vor_ci = lam_crop_ci_domain(vor_ext, (ny_in, nx_in), chunk_size=None)
            del vor_ext
            div_ext = self.synthesis(div_spec, chunk_size=None)
            del div_spec
            div_ci = lam_crop_ci_domain(div_ext, (ny_in, nx_in), chunk_size=None)
            del div_ext
            return vor_ci, div_ci

        return self._run_ci_slabbed(
            (u_arr, v_arr),
            chunk_size=chunk_size,
            num_threads=num_threads,
            op_name="lam_vordiv_ci",
            n_active_fields=8,
            slab_fn=_slab_vordiv_ci,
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
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> np.ndarray:
    """Synthesize scalar spherical harmonic coefficients onto a HEALPix grid (``H<N>`` / ``HN<N>``).

    Expects ECTRANS global real/imag coefficients of length
    ``nspec2 = (ntrunc + 1) * (ntrunc + 2)`` along ``axis`` (default ``-1``) and
    replaces that axis with ``npix = 12 * nside^2`` in ``RING`` (``H<N>``) or
    ``NESTED`` (``HN<N>``) pixel order, preserving leading/trailing axes and native
    ``float32``/``float64`` precision.
    """
    hp = _resolve_healpix_grid(target_grid)
    arr = np.asarray(coefficients)
    moved, lead_shape, nspec2, ax = _normalize_spectral_axis(arr, axis)
    work_dtype = (
        np.dtype(np.float32) if moved.dtype == np.float32 else np.dtype(np.float64)
    )
    trunc = _default_coefficient_ntrunc(ntrunc, nspec2)
    nfield = math.prod(lead_shape) if lead_shape else 1
    backend = _import_helmholtz_backend()
    op_profile = _healpix_operator_cost_profile(
        hp.nside,
        trunc,
        work_dtype.itemsize,
        name="healpix_synthesis",
        n_active_fields=1,
    )
    out = _run_slabbed_batch(
        nfield,
        hp.npoints,
        work_dtype.itemsize,
        n_active_fields=1,
        chunk_size=chunk_size,
        operator=op_profile,
        num_threads=num_threads,
        rust_self_chunked=True,
        inputs_contiguous=_is_work_contiguous(moved, work_dtype=work_dtype),
        run_chunk=lambda start, stop: np.asarray(
            backend.healpix_synthesis(
                _slice_batch_contiguous(
                    moved,
                    lead_shape,
                    start,
                    stop,
                    work_dtype,
                    flatten_tail=bool(lead_shape),
                ),
                hp.nside,
                int(trunc),
                order=hp.order,
            ),
            dtype=work_dtype,
        ),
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
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize horizontal winds ``(u, v)`` on a HEALPix grid from spectral ``(vorticity, divergence)``.

    Executes ``VDTUV`` and iso-latitude HEALPix Legendre/FFT synthesis in a single
    pass; both inputs must share identical shapes with ECTRANS length ``nspec2``
    along ``axis``. Returns ``(u, v)`` with ``npix = 12 * nside^2`` along ``axis``.
    """
    hp = _resolve_healpix_grid(target_grid)
    vor_arr = np.asarray(vorticity)
    div_arr = np.asarray(divergence)
    if vor_arr.shape != div_arr.shape or vor_arr.ndim == 0:
        raise ValueError("vorticity and divergence must have identical >=1D shapes")
    vor_m, lead_shape, nspec2, ax = _normalize_spectral_axis(vor_arr, axis)
    div_m, _, _, _ = _normalize_spectral_axis(div_arr, axis)
    work_dtype = (
        np.dtype(np.float32)
        if vor_m.dtype == np.float32 and div_m.dtype == np.float32
        else np.dtype(np.float64)
    )
    trunc = _default_coefficient_ntrunc(ntrunc, nspec2)
    nfield = 1 if not lead_shape else math.prod(lead_shape)
    backend = _import_helmholtz_backend()
    op_profile = _healpix_operator_cost_profile(
        hp.nside,
        trunc,
        work_dtype.itemsize,
        name="healpix_vordiv_synthesis",
        n_active_fields=2,
    )

    def _run_hp_uv(start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
        k = stop - start
        uv = np.asarray(
            backend.healpix_vordiv_synthesis(
                _slice_batch_contiguous(
                    vor_m,
                    lead_shape,
                    start,
                    stop,
                    work_dtype,
                    flatten_tail=bool(lead_shape),
                ),
                _slice_batch_contiguous(
                    div_m,
                    lead_shape,
                    start,
                    stop,
                    work_dtype,
                    flatten_tail=bool(lead_shape),
                ),
                hp.nside,
                int(trunc),
                order=hp.order,
            ),
            dtype=work_dtype,
        )
        return uv[:k], uv[k:]

    u_flat, v_flat = _run_slabbed_batch(
        nfield,
        hp.npoints,
        work_dtype.itemsize,
        n_active_fields=2,
        chunk_size=chunk_size,
        operator=op_profile,
        num_threads=num_threads,
        rust_self_chunked=True,
        inputs_contiguous=_is_work_contiguous(vor_m, div_m, work_dtype=work_dtype),
        run_chunk=_run_hp_uv,
    )
    u = u_flat.reshape(lead_shape + (hp.npoints,))
    v = v_flat.reshape(lead_shape + (hp.npoints,))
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
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> np.ndarray:
    """Analyze a HEALPix scalar field (``H<N>`` / ``HN<N>``) to ECTRANS spectral coefficients.

    Uses equal-area ring weights ``4*pi / npix`` plus optional Richardson iterative
    refinement (``niter``, default ``3``, max ``10``) in Fourier space to drive
    band-limited round-trip residuals below ``1e-12``. ``ntrunc`` defaults to
    ``2 * nside`` when omitted; output replaces the ``npix`` axis with ``nspec2``.
    """
    hp = _resolve_healpix_grid(source_grid)
    arr = np.asarray(values)
    moved, lead_shape, npix, ax = _normalize_spectral_axis(arr, axis, label="values")
    work_dtype = (
        np.dtype(np.float32) if moved.dtype == np.float32 else np.dtype(np.float64)
    )
    if npix != hp.npoints:
        raise ValueError(
            f"values axis length {npix} does not match {hp.name} npix {hp.npoints}"
        )
    trunc = 2 * hp.nside if ntrunc is None else int(ntrunc)
    nfield = math.prod(lead_shape) if lead_shape else 1
    backend = _import_helmholtz_backend()
    op_profile = _healpix_operator_cost_profile(
        hp.nside, trunc, work_dtype.itemsize, name="healpix_fit", n_active_fields=1
    )
    niter_arg = None if niter is None else int(niter)
    out = _run_slabbed_batch(
        nfield,
        hp.npoints,
        work_dtype.itemsize,
        n_active_fields=1,
        chunk_size=chunk_size,
        operator=op_profile,
        num_threads=num_threads,
        rust_self_chunked=True,
        inputs_contiguous=_is_work_contiguous(moved, work_dtype=work_dtype),
        run_chunk=lambda start, stop: np.asarray(
            backend.healpix_fit(
                _slice_batch_contiguous(
                    moved,
                    lead_shape,
                    start,
                    stop,
                    work_dtype,
                    flatten_tail=bool(lead_shape),
                ),
                hp.nside,
                trunc,
                order=hp.order,
                niter=niter_arg,
            ),
            dtype=work_dtype,
        ),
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


__all__ = [
    "LamSpectralTransform",
    "bandpass_spectral_filter",
    "cesaro_filter_profile",
    "cesaro_summation_filter",
    "fpuv2kp",
    "healpix_fit",
    "healpix_synthesis",
    "healpix_vordiv_synthesis",
    "helmholtz_decomposition",
    "iter_spectral_synthesis_slabs",
    "iter_spectral_wind_synthesis_slabs",
    "kinetic_energy_spectrum",
    "lam_crop_ci_domain",
    "lam_derivatives",
    "lam_derivatives_spectral",
    "lam_extend_ezone",
    "lam_fit",
    "lam_geometry_info",
    "lam_next_fft_size",
    "lam_spectral_filter",
    "lam_spectral_filter_coeffs",
    "lam_spectral_norms",
    "lam_synthesis",
    "lam_uv_to_vordiv",
    "lam_vordiv_to_uv",
    "native_backend_status",
    "schmidt_coordinates",
    "schmidt_map_factor",
    "schmidt_rotate_winds",
    "schmidt_spectral_fit",
    "schmidt_spectral_regrid",
    "schmidt_spectral_regrid_vector",
    "schmidt_spectral_synthesis",
    "spectral_fit",
    "spectral_fit_batch",
    "spectral_fit_chunks",
    "spectral_fit_values",
    "spectral_norms",
    "spectral_regrid_batch",
    "spectral_regrid_chunks",
    "spectral_streamfunction_velocity_potential",
    "spectral_synthesis",
    "spectral_synthesis_batch",
    "spectral_synthesis_chunks",
    "spectral_synthesis_values",
    "spectral_vordiv",
    "spectral_wind_synthesis",
    "stretched_map_factor",
]
