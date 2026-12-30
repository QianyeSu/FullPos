"""OpenIFS / ALADIN / HARMONIE bi-periodic LAM extension zone (``E-zone``, ``FPGELZ0``).

Provides Pure-Rust bi-periodic extension (``C+I -> C+I+E``) and inverse cropping
(``C+I+E -> C+I``) for non-periodic regional fields prior to 2D Bi-Fourier spectral
transforms (:class:`fullpos.spectral.LamSpectralTransform`):

- :func:`lam_extend_ezone` — Boyd (2005) ``erf`` / ``tanh`` windowing, OpenIFS
  ``FPGELZ0`` cubic Hermite spline, and Davies (1976) cosine-bell periodic blending
  with exact ``C+I`` interior preservation (``max_abs == 0.0``) and optional automatic
  FFT-friendly ``2^a 3^b 5^c`` total dimensions.
- :func:`lam_crop_ci_domain` — Rayon-parallel inverse crop restoring the physical
  ``C+I`` subdomain (automatically reading ``fullpos_ezone_*`` metadata on
  ``xarray.DataArray`` inputs).
- :func:`lam_next_fft_size` — smallest even ``2^a 3^b 5^c`` FFT-friendly size ``>= n``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Literal, overload

import numpy as np

from ._grid_utils import _chunk_slices
from ._resource_budget import (
    OperatorCostProfile,
    _validate_chunk_size_arg,
    can_monolithic_auto_slab,
    map_blocks_with_context,
    resolve_slab_chunk_size,
    scoped_threads,
)
from ._xarray_compat import import_xarray, is_dask_array, is_dataarray
from .metadata import append_history
from .native import load_native_fn

if TYPE_CHECKING:
    import xarray as xr

DEFAULT_BOYD_SCALE: float = 2.0
DEFAULT_MIN_EZONE_WIDTH: int = 11

_CANONICAL_METHODS: dict[str, str] = {
    "boyd": "boyd",
    "boyd_erf": "boyd",
    "erf": "boyd",
    "boyd_tanh": "boyd_tanh",
    "tanh": "boyd_tanh",
    "spline": "spline",
    "hermite": "spline",
    "cubic_hermite": "spline",
    "cubic": "spline",
    "fpgelz0": "spline",
    "cosine": "cosine",
    "davies": "cosine",
    "cos": "cosine",
    "davies_cosine": "cosine",
    "seam": "seam",
    "eseam": "seam",
}

_EZONE_ATTR_KEYS: frozenset[str] = frozenset(
    {
        "fullpos_ezone_method",
        "fullpos_ezone_ci_ny",
        "fullpos_ezone_ci_nx",
        "fullpos_ezone_ey",
        "fullpos_ezone_ex",
        "fullpos_ezone_offset_y",
        "fullpos_ezone_offset_x",
        "fullpos_ezone_y_dim",
        "fullpos_ezone_x_dim",
        "fullpos_ezone_boyd_scale",
        "fullpos_ezone_seam_width",
        "fullpos_ezone_seam_mix_scale",
    }
)

_PREFERRED_SPATIAL_DIM_PAIRS: tuple[tuple[str, str], ...] = (
    ("y", "x"),
    ("latitude", "longitude"),
    ("lat", "lon"),
    ("rlat", "rlon"),
    ("j", "i"),
)


def _load_native_fn(name: str) -> Any:
    return load_native_fn(name)


def _parse_int_nonneg(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    iv = int(value)
    if iv < 0:
        raise ValueError(f"{name} must be non-negative, got {iv}")
    return iv


def _parse_int_pair(
    value: int | Sequence[int], name: str, *, allow_scalar: bool
) -> tuple[int, int]:
    if (
        allow_scalar
        and not isinstance(value, bool)
        and isinstance(value, (int, np.integer))
    ):
        iv = _parse_int_nonneg(value, name)
        return (iv, iv)
    if (
        isinstance(value, (str, bytes))
        or not isinstance(value, Sequence)
        or len(value) != 2
    ):
        expected = "an int or a 2-tuple (y, x)" if allow_scalar else "a 2-tuple (y, x)"
        raise ValueError(f"{name} must be {expected}, got {value!r}")
    return (
        _parse_int_nonneg(value[0], f"{name}[0]"),
        _parse_int_nonneg(value[1], f"{name}[1]"),
    )


def _canonical_method(method: str) -> str:
    if not isinstance(method, str):
        raise ValueError(f"method must be a string, got {type(method).__name__}")
    norm = method.strip().lower().replace("-", "_")
    canon = _CANONICAL_METHODS.get(norm)
    if canon is None:
        raise ValueError(
            f"unknown LAM E-zone method {method!r}; expected 'boyd', 'boyd_tanh', 'spline', 'cosine', 'davies', or 'seam'"
        )
    return canon


def lam_next_fft_size(n: int) -> int:
    """Return the smallest even 5-smooth (``2^a * 3^b * 5^c``) FFT-friendly size ``>= n``."""
    nv = _parse_int_nonneg(n, "n")
    fn = _load_native_fn("lam_next_fft_size")
    return int(fn(nv))


def _resolve_ezone_dims(
    ny_ci: int,
    nx_ci: int,
    *,
    e_width: int | tuple[int, int] | None = None,
    target_shape: tuple[int, int] | None = None,
    fft_friendly: bool | None = None,
) -> tuple[int, int, int, int]:
    """Resolve ``(ey, ex, ny_ext, nx_ext)`` for a ``(ny_ci, nx_ci)`` C+I domain."""
    if ny_ci <= 0 or nx_ci <= 0:
        raise ValueError(f"LAM C+I dimensions must be positive, got ({ny_ci}, {nx_ci})")
    if e_width is not None and target_shape is not None:
        raise ValueError("specify at most one of e_width or target_shape")

    if target_shape is not None:
        ny_base, nx_base = _parse_int_pair(
            target_shape, "target_shape", allow_scalar=False
        )
        if ny_base < ny_ci or nx_base < nx_ci:
            raise ValueError(
                f"target_shape ({ny_base}, {nx_base}) must be >= C+I shape ({ny_ci}, {nx_ci})"
            )
        default_fft = False
    elif e_width is not None:
        ey_req, ex_req = _parse_int_pair(e_width, "e_width", allow_scalar=True)
        ny_base, nx_base = ny_ci + ey_req, nx_ci + ex_req
        default_fft = False
    else:
        # Auto-chosen E-zone width (authentic ALADIN/HARMONIE >= max(11, ceil(0.1 * n)))
        ny_base = ny_ci + max(DEFAULT_MIN_EZONE_WIDTH, (ny_ci + 9) // 10)
        nx_base = nx_ci + max(DEFAULT_MIN_EZONE_WIDTH, (nx_ci + 9) // 10)
        default_fft = True

    use_fft = default_fft if fft_friendly is None else bool(fft_friendly)
    ny_ext = lam_next_fft_size(ny_base) if use_fft else ny_base
    nx_ext = lam_next_fft_size(nx_base) if use_fft else nx_base
    return (ny_ext - ny_ci, nx_ext - nx_ci, ny_ext, nx_ext)


def _detect_spatial_dims(
    da: Any,
    dims: tuple[str, str] | None = None,
    *,
    attrs_hint: bool = False,
) -> tuple[str, str]:
    da_dims = tuple(str(d) for d in da.dims)
    if len(da_dims) < 2:
        raise ValueError(
            f"expected DataArray with at least 2 dimensions, got dims={da_dims!r}"
        )
    if dims is not None:
        if len(dims) != 2:
            raise ValueError(f"dims must be a 2-tuple (y_dim, x_dim), got {dims!r}")
        y_dim, x_dim = str(dims[0]), str(dims[1])
        if y_dim == x_dim:
            raise ValueError(f"y_dim and x_dim must be distinct, got {dims!r}")
        if y_dim not in da_dims or x_dim not in da_dims:
            raise ValueError(f"dims {dims!r} not found in DataArray dims {da_dims!r}")
        return (y_dim, x_dim)
    if attrs_hint:
        ay = da.attrs.get("fullpos_ezone_y_dim")
        ax = da.attrs.get("fullpos_ezone_x_dim")
        if (
            isinstance(ay, str)
            and isinstance(ax, str)
            and ay in da_dims
            and ax in da_dims
            and ay != ax
        ):
            return (ay, ax)
    dim_set = set(da_dims)
    for y_cand, x_cand in _PREFERRED_SPATIAL_DIM_PAIRS:
        if y_cand in dim_set and x_cand in dim_set:
            return (y_cand, x_cand)
    return (da_dims[-2], da_dims[-1])


def _extend_1d_coord_values(coord_vals: np.ndarray, n_ext: int) -> np.ndarray | None:
    n_ci = int(coord_vals.shape[0])
    if n_ext == n_ci:
        return coord_vals.copy()
    e_len = n_ext - n_ci
    if not np.issubdtype(coord_vals.dtype, np.number) or np.issubdtype(
        coord_vals.dtype, np.bool_
    ):
        return None
    if n_ci >= 2:
        step = float(coord_vals[-1] - coord_vals[-2])
        if not np.isfinite(step) or step == 0.0:
            step = 1.0
    else:
        step = 1.0

    if np.issubdtype(coord_vals.dtype, np.integer) and step.is_integer():
        tail = coord_vals[-1] + int(step) * np.arange(
            1, e_len + 1, dtype=coord_vals.dtype
        )
        return np.concatenate([coord_vals, tail])

    out_dtype = (
        coord_vals.dtype if np.issubdtype(coord_vals.dtype, np.floating) else np.float64
    )
    tail = (
        float(coord_vals[-1]) + step * np.arange(1, e_len + 1, dtype=np.float64)
    ).astype(out_dtype)
    return np.concatenate([coord_vals.astype(out_dtype, copy=False), tail])


def _ezone_operator_cost_profile(
    ny_ext: int,
    nx_ext: int,
    itemsize: int,
    *,
    name: str,
) -> OperatorCostProfile:
    """Build an :class:`OperatorCostProfile` for LAM E-zone extension/cropping."""
    cols = max(1, int(ny_ext) * int(nx_ext))
    return OperatorCostProfile(
        name=name,
        fixed_table_bytes=max(1, (int(ny_ext) + int(nx_ext)) * 64),
        scratch_bytes_per_unit=cols * max(1, int(itemsize)),
        output_state_bytes=0,
        optimal_min_batch=16,
        optimal_max_batch=64,
        batch_axis_kind="level",
    )


def _run_ezone_slabbed(
    arr: np.ndarray,
    *,
    out_shape_2d: tuple[int, int],
    op_shape_2d: tuple[int, int],
    chunk_size: int | Literal["auto"] | None,
    num_threads: int | None,
    op_name: str,
    kernel_fn: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Execute a 2D/ND LAM E-zone kernel monolithically for 2D/single-field or slabbed along leading dims."""
    ny_in, nx_in = int(arr.shape[-2]), int(arr.shape[-1])
    lead_shape = arr.shape[:-2]
    nfield = math.prod(lead_shape) if lead_shape else 1
    work_dtype = (
        np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)
    )

    if nfield <= 1:
        _validate_chunk_size_arg(chunk_size, max(1, nfield))
        with scoped_threads(num_threads):
            return np.asarray(kernel_fn(arr), dtype=work_dtype)

    op_ny, op_nx = op_shape_2d
    if can_monolithic_auto_slab(
        arr,
        nfield=nfield,
        work_dtype=work_dtype,
        chunk_size=chunk_size,
        work_mult=3,
    ):
        with scoped_threads(num_threads):
            return np.asarray(kernel_fn(arr), dtype=work_dtype)

    op_profile = _ezone_operator_cost_profile(
        op_ny, op_nx, work_dtype.itemsize, name=op_name
    )
    eff_chunk_size = resolve_slab_chunk_size(
        nfield,
        max(1, op_ny * op_nx),
        work_dtype.itemsize,
        n_active_fields=2,
        chunk_size=chunk_size,
        operator=op_profile,
    )
    slices = list(_chunk_slices(nfield, eff_chunk_size))
    if len(slices) == 1:
        with scoped_threads(num_threads):
            return np.asarray(kernel_fn(arr), dtype=work_dtype)

    out_ny, out_nx = out_shape_2d
    out_flat = np.empty((nfield, out_ny, out_nx), dtype=work_dtype)
    arr_view = (
        arr.reshape((nfield, ny_in, nx_in))
        if (arr.flags.c_contiguous and arr.dtype == work_dtype)
        else None
    )
    with scoped_threads(num_threads):
        for start, stop in slices:
            if arr_view is not None:
                slab = arr_view[start:stop]
            elif len(lead_shape) == 1:
                slab = np.ascontiguousarray(arr[start:stop], dtype=work_dtype)
            else:
                slab = np.ascontiguousarray(
                    arr[np.unravel_index(np.arange(start, stop), lead_shape)],
                    dtype=work_dtype,
                )
            out_flat[start:stop] = np.asarray(kernel_fn(slab), dtype=work_dtype)
    return out_flat.reshape(lead_shape + (out_ny, out_nx))


def _run_ezone_lazy_slabbed(
    darr: Any,
    *,
    out_shape_2d: tuple[int, int],
    op_shape_2d: tuple[int, int],
    chunk_size: int | Literal["auto"] | None,
    op_name: str,
    blk_fn: Callable[[np.ndarray], np.ndarray],
) -> Any:
    """Run a LAM E-zone kernel lazily over a Dask array, honoring planner leading-chunk sizing."""

    work_dtype = (
        np.dtype(np.float32) if darr.dtype == np.float32 else np.dtype(np.float64)
    )
    out_ny, out_nx = out_shape_2d
    op_ny, op_nx = op_shape_2d

    rechunk_spec: dict[int, int] = {}
    if len(darr.chunks[-2]) > 1:
        rechunk_spec[darr.ndim - 2] = -1
    if len(darr.chunks[-1]) > 1:
        rechunk_spec[darr.ndim - 1] = -1

    lead_0 = int(darr.shape[0]) if darr.ndim >= 3 else 1
    if darr.ndim >= 3 and lead_0 > 1:
        op_profile = _ezone_operator_cost_profile(
            op_ny, op_nx, work_dtype.itemsize, name=op_name
        )
        eff_k = resolve_slab_chunk_size(
            lead_0,
            max(1, op_ny * op_nx),
            work_dtype.itemsize,
            n_active_fields=2,
            chunk_size=chunk_size,
            operator=op_profile,
        )
        if chunk_size is not None and eff_k < max(darr.chunks[0]):
            rechunk_spec[0] = eff_k
    else:
        _validate_chunk_size_arg(chunk_size, max(1, lead_0))

    d_in = darr.rechunk(rechunk_spec) if rechunk_spec else darr
    out_chunks = d_in.chunks[:-2] + ((int(out_ny),), (int(out_nx),))
    return map_blocks_with_context(
        blk_fn,
        d_in,
        chunks=out_chunks,
        dtype=work_dtype,
        meta=np.empty((), dtype=work_dtype),
    )


def _dispatch_ezone_array(
    values: Any,
    *,
    out_shape_2d: tuple[int, int],
    op_shape_2d: tuple[int, int],
    chunk_size: int | Literal["auto"] | None,
    num_threads: int | None,
    op_name: str,
    kernel_fn: Callable[[np.ndarray], np.ndarray],
) -> Any:
    def _run_block(arr_in: np.ndarray) -> np.ndarray:
        return _run_ezone_slabbed(
            arr_in,
            out_shape_2d=out_shape_2d,
            op_shape_2d=op_shape_2d,
            chunk_size=chunk_size,
            num_threads=num_threads,
            op_name=op_name,
            kernel_fn=kernel_fn,
        )

    if is_dask_array(values):
        return _run_ezone_lazy_slabbed(
            values,
            out_shape_2d=out_shape_2d,
            op_shape_2d=op_shape_2d,
            chunk_size=chunk_size,
            op_name=op_name,
            blk_fn=lambda blk: _run_block(np.asarray(blk)),
        )
    return _run_block(np.asarray(values))


def _prepare_ezone_da(
    da: Any,
    *,
    dims: tuple[str, str] | None,
    attrs_hint: bool,
) -> tuple[Any, str, str, tuple[str, ...], tuple[str, ...]]:
    y_dim, x_dim = _detect_spatial_dims(da, dims=dims, attrs_hint=attrs_hint)
    orig_dims = tuple(str(d) for d in da.dims)
    lead_dims = tuple(d for d in orig_dims if d not in (y_dim, x_dim))
    ordered_dims = lead_dims + (y_dim, x_dim)
    da_ord = da if ordered_dims == orig_dims else da.transpose(*ordered_dims)
    return da_ord, y_dim, x_dim, orig_dims, ordered_dims


def _finish_ezone_da(
    raw_out: Any,
    *,
    da: Any,
    ordered_dims: tuple[str, ...],
    orig_dims: tuple[str, ...],
    coords: dict[str, Any],
    attrs: dict[str, Any],
) -> Any:
    xr = import_xarray()
    out_da = xr.DataArray(
        raw_out,
        dims=ordered_dims,
        coords=coords,
        name=da.name,
        attrs=attrs,
    )
    return out_da if ordered_dims == orig_dims else out_da.transpose(*orig_dims)


def _resolve_crop_window(
    ny_ext: int,
    nx_ext: int,
    *,
    ci_shape: tuple[int, int] | None,
    e_width: int | tuple[int, int] | None,
    oy: int,
    ox: int,
    da_attrs: dict[str, Any] | None = None,
) -> tuple[int, int]:
    if ci_shape is not None:
        ny_ci, nx_ci = _parse_int_pair(ci_shape, "ci_shape", allow_scalar=False)
    elif e_width is not None:
        ey, ex = _parse_int_pair(e_width, "e_width", allow_scalar=True)
        ny_ci = ny_ext - oy - ey
        nx_ci = nx_ext - ox - ex
        if ny_ci <= 0 or nx_ci <= 0:
            raise ValueError(
                f"e_width=({ey}, {ex}) with offset=({oy}, {ox}) leaves non-positive C+I shape ({ny_ci}, {nx_ci})"
            )
    elif (
        da_attrs is not None
        and "fullpos_ezone_ci_ny" in da_attrs
        and "fullpos_ezone_ci_nx" in da_attrs
    ):
        ny_ci = _parse_int_nonneg(
            da_attrs["fullpos_ezone_ci_ny"], "fullpos_ezone_ci_ny"
        )
        nx_ci = _parse_int_nonneg(
            da_attrs["fullpos_ezone_ci_nx"], "fullpos_ezone_ci_nx"
        )
    else:
        msg = (
            "ci_shape or e_width is required when fullpos_ezone_* attributes are not present"
            if da_attrs is not None
            else "ci_shape or e_width is required for NumPy array inputs"
        )
        raise ValueError(msg)

    if oy + ny_ci > ny_ext or ox + nx_ci > nx_ext:
        raise ValueError(
            f"C+I region ({ny_ci}, {nx_ci}) at offset ({oy}, {ox}) exceeds extended shape ({ny_ext}, {nx_ext})"
        )
    return int(ny_ci), int(nx_ci)


@overload
def lam_extend_ezone(
    values: xr.DataArray,
    *,
    e_width: int | tuple[int, int] | None = None,
    target_shape: tuple[int, int] | None = None,
    method: str = "boyd",
    boyd_scale: float | None = None,
    seam_width: int | None = None,
    seam_mix_scale: float | None = None,
    fft_friendly: bool | None = None,
    dims: tuple[str, str] | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> xr.DataArray: ...


@overload
def lam_extend_ezone(
    values: np.ndarray[Any, Any],
    *,
    e_width: int | tuple[int, int] | None = None,
    target_shape: tuple[int, int] | None = None,
    method: str = "boyd",
    boyd_scale: float | None = None,
    seam_width: int | None = None,
    seam_mix_scale: float | None = None,
    fft_friendly: bool | None = None,
    dims: tuple[str, str] | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> np.ndarray[Any, Any]: ...


def lam_extend_ezone(
    values: Any,
    *,
    e_width: int | tuple[int, int] | None = None,
    target_shape: tuple[int, int] | None = None,
    method: str = "boyd",
    boyd_scale: float | None = None,
    seam_width: int | None = None,
    seam_mix_scale: float | None = None,
    fft_friendly: bool | None = None,
    dims: tuple[str, str] | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> Any:
    """Extend non-periodic regional LAM ``C+I`` field(s) into a bi-periodic ``C+I+E`` domain.

    Implements Pure-Rust OpenIFS/ALADIN/HARMONIE ``FPGELZ0`` / ``EBI_GRID`` / ``EBOYD`` /
    ``ESEAM`` bi-periodicization with exact bit-for-bit ``C+I`` preservation
    (``max_abs == 0.0``), native ``float32``/``float64`` precision, Rayon parallelism,
    and automatic ``xarray`` coordinate and metadata handling.

    Parameters
    ----------
    values : numpy.ndarray or xarray.DataArray
        Regional ``C+I`` field(s) with trailing spatial shape ``(..., ny, nx)`` (or
        arbitrary dimension order when passing an ``xarray.DataArray``).
    e_width : int or tuple[int, int], optional
        Meridional and zonal E-zone width(s) ``ey`` or ``(ey, ex)``. When both
        ``e_width`` and ``target_shape`` are ``None``, an FFT-friendly ``2^a 3^b 5^c``
        total size with ``e >= max(11, ceil(0.1 * n))`` is chosen automatically.
    target_shape : tuple[int, int], optional
        Explicit target ``C+I+E`` spatial shape ``(ny_ext, nx_ext)``. Mutually exclusive
        with ``e_width``.
    method : {"boyd", "boyd_tanh", "spline", "cosine", "davies", "seam"}, default "boyd"
        Extension-zone blending formulation:

        - ``"boyd"`` (aliases ``"boyd_erf"``, ``"erf"``): Boyd (2005) infinitely-smooth
          ``erfc`` windowing blending tangent boundary continuations.
        - ``"boyd_tanh"`` (alias ``"tanh"``): Boyd (2005) ``C^inf`` ``tanh`` windowing.
        - ``"spline"`` (aliases ``"hermite"``, ``"fpgelz0"``): OpenIFS ``FPGELZ0``
          ``C^1`` cubic Hermite spline matching boundary values and normal derivatives.
        - ``"cosine"`` / ``"davies"``: Davies (1976) cosine-bell ``C^1`` blending.
        - ``"seam"`` (alias ``"eseam"``): ``ecTrans`` ``ESEAM`` symmetric/antisymmetric
          reflection mixing via dual ``erf`` windows.
    boyd_scale : float, optional
        Dimensionless Boyd width parameter ``L > 0`` (default ``2.0``) for ``"boyd"``,
        ``"boyd_tanh"``, and ``"seam"``.
    seam_width : int, optional
        Size of the inner SEAM mixing zone (``KDSEAM``, ``>= 0``) for ``method="seam"``.
        Defaults to the axis E-zone width.
    seam_mix_scale : float, optional
        Dimensionless inner SEAM mixing scale ``L_mix > 0`` (``PLSEAM(1)``) for
        ``method="seam"``. Defaults to ``boyd_scale`` (or ``2.0``).
    fft_friendly : bool, optional
        If ``True``, round total ``C+I+E`` dimensions up to the next even ``2^a 3^b 5^c``
        FFT-friendly size. Defaults to ``True`` when both ``e_width`` and ``target_shape``
        are ``None``, and ``False`` when explicit widths or ``target_shape`` are supplied.
    dims : tuple[str, str], optional
        Explicit ``(y_dim, x_dim)`` names for ``xarray.DataArray`` inputs.

    Returns
    -------
    numpy.ndarray or xarray.DataArray
        Bi-periodic ``C+I+E`` field(s) preserving dtype, leading dimensions, and (for
        ``xarray.DataArray``) CF metadata plus ``fullpos_ezone_*`` attributes enabling
        zero-argument :func:`lam_crop_ci_domain`.
    """
    canon_method = _canonical_method(method)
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
    _validate_chunk_size_arg(chunk_size, 1)

    fn = _load_native_fn("lam_extend_ezone")

    def _run_extend(arr_in: Any, ny_ext: int, nx_ext: int, ey: int, ex: int) -> Any:
        return _dispatch_ezone_array(
            arr_in,
            out_shape_2d=(int(ny_ext), int(nx_ext)),
            op_shape_2d=(int(ny_ext), int(nx_ext)),
            chunk_size=chunk_size,
            num_threads=num_threads,
            op_name="lam_extend_ezone",
            kernel_fn=lambda slab: fn(
                slab,
                ey=int(ey),
                ex=int(ex),
                method=canon_method,
                boyd_scale=scale_arg,
                seam_width=seam_w_arg,
                seam_mix_scale=seam_mix_arg,
                fft_friendly=False,
            ),
        )

    if is_dataarray(values):
        da = values
        da_ord, y_dim, x_dim, orig_dims, ordered_dims = _prepare_ezone_da(
            da, dims=dims, attrs_hint=False
        )
        ny_ci = int(da_ord.sizes[y_dim])
        nx_ci = int(da_ord.sizes[x_dim])
        ey, ex, ny_ext, nx_ext = _resolve_ezone_dims(
            ny_ci,
            nx_ci,
            e_width=e_width,
            target_shape=target_shape,
            fft_friendly=fft_friendly,
        )
        raw_out = _run_extend(da_ord.data, ny_ext, nx_ext, ey, ex)

        new_coords: dict[str, Any] = {}
        for cname, coord in da_ord.coords.items():
            c_dims = tuple(coord.dims)
            if cname == y_dim and c_dims == (y_dim,):
                ext_vals = _extend_1d_coord_values(np.asarray(coord.values), ny_ext)
                if ext_vals is not None:
                    new_coords[y_dim] = (y_dim, ext_vals, dict(coord.attrs))
            elif cname == x_dim and c_dims == (x_dim,):
                ext_vals = _extend_1d_coord_values(np.asarray(coord.values), nx_ext)
                if ext_vals is not None:
                    new_coords[x_dim] = (x_dim, ext_vals, dict(coord.attrs))
            elif y_dim not in c_dims and x_dim not in c_dims:
                new_coords[str(cname)] = coord

        attrs = dict(da.attrs)
        attrs["fullpos_ezone_method"] = canon_method
        attrs["fullpos_ezone_ci_ny"] = ny_ci
        attrs["fullpos_ezone_ci_nx"] = nx_ci
        attrs["fullpos_ezone_ey"] = ey
        attrs["fullpos_ezone_ex"] = ex
        attrs["fullpos_ezone_offset_y"] = 0
        attrs["fullpos_ezone_offset_x"] = 0
        attrs["fullpos_ezone_y_dim"] = y_dim
        attrs["fullpos_ezone_x_dim"] = x_dim
        if canon_method in ("boyd", "boyd_tanh", "seam"):
            eff_boyd = DEFAULT_BOYD_SCALE if scale_arg is None else scale_arg
            attrs["fullpos_ezone_boyd_scale"] = eff_boyd
            if canon_method == "seam":
                attrs["fullpos_ezone_seam_mix_scale"] = (
                    eff_boyd if seam_mix_arg is None else seam_mix_arg
                )
                if seam_w_arg is not None:
                    attrs["fullpos_ezone_seam_width"] = seam_w_arg
                else:
                    attrs.pop("fullpos_ezone_seam_width", None)
            else:
                attrs.pop("fullpos_ezone_seam_mix_scale", None)
                attrs.pop("fullpos_ezone_seam_width", None)
        else:
            attrs.pop("fullpos_ezone_boyd_scale", None)
            attrs.pop("fullpos_ezone_seam_mix_scale", None)
            attrs.pop("fullpos_ezone_seam_width", None)
        attrs = append_history(
            attrs,
            f"fullpos lam_extend_ezone method={canon_method} ci=({ny_ci},{nx_ci}) ext=({ny_ext},{nx_ext})",
        )
        return _finish_ezone_da(
            raw_out,
            da=da,
            ordered_dims=ordered_dims,
            orig_dims=orig_dims,
            coords=new_coords,
            attrs=attrs,
        )

    arr_or_dask: Any = values if is_dask_array(values) else np.asarray(values)
    if arr_or_dask.ndim < 2:
        raise ValueError(
            f"lam_extend_ezone expects at least a 2D array (..., ny, nx), got {arr_or_dask.ndim}D"
        )
    ny_ci, nx_ci = int(arr_or_dask.shape[-2]), int(arr_or_dask.shape[-1])
    ey, ex, ny_ext, nx_ext = _resolve_ezone_dims(
        ny_ci,
        nx_ci,
        e_width=e_width,
        target_shape=target_shape,
        fft_friendly=fft_friendly,
    )
    return _run_extend(arr_or_dask, ny_ext, nx_ext, ey, ex)


@overload
def lam_crop_ci_domain(
    values: xr.DataArray,
    ci_shape: tuple[int, int] | None = None,
    *,
    e_width: int | tuple[int, int] | None = None,
    offset: tuple[int, int] | None = None,
    dims: tuple[str, str] | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> xr.DataArray: ...


@overload
def lam_crop_ci_domain(
    values: np.ndarray[Any, Any],
    ci_shape: tuple[int, int] | None = None,
    *,
    e_width: int | tuple[int, int] | None = None,
    offset: tuple[int, int] | None = None,
    dims: tuple[str, str] | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> np.ndarray[Any, Any]: ...


def lam_crop_ci_domain(
    values: Any,
    ci_shape: tuple[int, int] | None = None,
    *,
    e_width: int | tuple[int, int] | None = None,
    offset: tuple[int, int] | None = None,
    dims: tuple[str, str] | None = None,
    chunk_size: int | Literal["auto"] | None = "auto",
    num_threads: int | None = None,
) -> Any:
    """Crop bi-periodic LAM ``C+I+E`` field(s) back to the physical ``C+I`` subdomain.

    When given an ``xarray.DataArray`` produced by :func:`lam_extend_ezone`, the original
    ``C+I`` dimensions, offset, and spatial dimension names are read automatically from
    ``fullpos_ezone_*`` attributes, allowing zero-argument ``lam_crop_ci_domain(ext_da)``.

    Parameters
    ----------
    values : numpy.ndarray or xarray.DataArray
        Extended ``C+I+E`` field(s) of shape ``(..., ny_ext, nx_ext)``.
    ci_shape : tuple[int, int], optional
        Target ``(ny_ci, nx_ci)`` subdomain shape. Mutually exclusive with ``e_width``.
    e_width : int or tuple[int, int], optional
        E-zone width(s) ``(ey, ex)`` to trim from the trailing edges. Mutually exclusive
        with ``ci_shape``.
    offset : tuple[int, int], optional
        Starting ``(offset_y, offset_x)`` of the ``C+I`` subdomain inside ``C+I+E``
        (defaults to ``(0, 0)``, or ``fullpos_ezone_offset_{y,x}`` for ``DataArray``).
    dims : tuple[str, str], optional
        Explicit ``(y_dim, x_dim)`` names for ``xarray.DataArray`` inputs.

    Returns
    -------
    numpy.ndarray or xarray.DataArray
        C-contiguous physical ``C+I`` field(s) with ``fullpos_ezone_*`` attrs stripped
        (for ``xarray.DataArray`` inputs).
    """
    if ci_shape is not None and e_width is not None:
        raise ValueError("specify at most one of ci_shape or e_width")
    _validate_chunk_size_arg(chunk_size, 1)

    fn = _load_native_fn("lam_crop_ci_domain")

    def _run_crop(
        arr_in: Any, ny_ext: int, nx_ext: int, ny_ci: int, nx_ci: int, oy: int, ox: int
    ) -> Any:
        return _dispatch_ezone_array(
            arr_in,
            out_shape_2d=(int(ny_ci), int(nx_ci)),
            op_shape_2d=(int(ny_ext), int(nx_ext)),
            chunk_size=chunk_size,
            num_threads=num_threads,
            op_name="lam_crop_ci_domain",
            kernel_fn=lambda slab: fn(
                slab, int(ny_ci), int(nx_ci), offset_y=int(oy), offset_x=int(ox)
            ),
        )

    if is_dataarray(values):
        da = values
        da_ord, y_dim, x_dim, orig_dims, ordered_dims = _prepare_ezone_da(
            da, dims=dims, attrs_hint=True
        )
        ny_ext = int(da_ord.sizes[y_dim])
        nx_ext = int(da_ord.sizes[x_dim])
        if offset is not None:
            oy, ox = _parse_int_pair(offset, "offset", allow_scalar=False)
        else:
            oy = _parse_int_nonneg(
                da.attrs.get("fullpos_ezone_offset_y", 0), "offset_y"
            )
            ox = _parse_int_nonneg(
                da.attrs.get("fullpos_ezone_offset_x", 0), "offset_x"
            )

        ny_ci, nx_ci = _resolve_crop_window(
            ny_ext,
            nx_ext,
            ci_shape=ci_shape,
            e_width=e_width,
            oy=oy,
            ox=ox,
            da_attrs=da.attrs,
        )
        raw_out = _run_crop(da_ord.data, ny_ext, nx_ext, ny_ci, nx_ci, oy, ox)

        sel_slices = {y_dim: slice(oy, oy + ny_ci), x_dim: slice(ox, ox + nx_ci)}
        new_coords: dict[str, Any] = {}
        for cname, coord in da_ord.coords.items():
            c_dims = tuple(coord.dims)
            if y_dim in c_dims or x_dim in c_dims:
                idx = {d: sel_slices[d] for d in c_dims if d in sel_slices}
                new_coords[str(cname)] = coord.isel(idx)
            else:
                new_coords[str(cname)] = coord

        attrs = {k: v for k, v in da.attrs.items() if k not in _EZONE_ATTR_KEYS}
        attrs = append_history(
            attrs,
            f"fullpos lam_crop_ci_domain ext=({ny_ext},{nx_ext}) ci=({ny_ci},{nx_ci}) offset=({oy},{ox})",
        )
        return _finish_ezone_da(
            raw_out,
            da=da,
            ordered_dims=ordered_dims,
            orig_dims=orig_dims,
            coords=new_coords,
            attrs=attrs,
        )

    arr_or_dask: Any = values if is_dask_array(values) else np.asarray(values)
    if arr_or_dask.ndim < 2:
        raise ValueError(
            f"lam_crop_ci_domain expects at least a 2D array (..., ny_ext, nx_ext), got {arr_or_dask.ndim}D"
        )
    ny_ext, nx_ext = int(arr_or_dask.shape[-2]), int(arr_or_dask.shape[-1])
    oy, ox = (
        (0, 0)
        if offset is None
        else _parse_int_pair(offset, "offset", allow_scalar=False)
    )
    ny_ci, nx_ci = _resolve_crop_window(
        ny_ext,
        nx_ext,
        ci_shape=ci_shape,
        e_width=e_width,
        oy=oy,
        ox=ox,
    )
    return _run_crop(arr_or_dask, ny_ext, nx_ext, ny_ci, nx_ci, oy, ox)


__all__ = [
    "DEFAULT_BOYD_SCALE",
    "DEFAULT_MIN_EZONE_WIDTH",
    "lam_crop_ci_domain",
    "lam_extend_ezone",
    "lam_next_fft_size",
]
