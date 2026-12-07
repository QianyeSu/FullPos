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

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, overload

import numpy as np

from ._xarray_compat import import_xarray, is_dataarray
from .metadata import append_history
from .native import add_native_runtime_dir

if TYPE_CHECKING:
    import xarray as xr

DEFAULT_BOYD_SCALE: float = 2.0
DEFAULT_MIN_EZONE_WIDTH: int = 11

_NATIVE_FN_CACHE: dict[str, Any] = {}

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
    }
)

_PREFERRED_SPATIAL_DIM_PAIRS: tuple[tuple[str, str], ...] = (
    ("y", "x"),
    ("latitude", "longitude"),
    ("lat", "lon"),
    ("rlat", "rlon"),
    ("j", "i"),
)


def _load_native_fn(name: str):
    cached = _NATIVE_FN_CACHE.get(name)
    if cached is not None:
        return cached
    add_native_runtime_dir()
    from . import _fullpos_rs

    fn = getattr(_fullpos_rs, name)
    _NATIVE_FN_CACHE[name] = fn
    return fn


def _parse_int_nonneg(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    iv = int(value)
    if iv < 0:
        raise ValueError(f"{name} must be non-negative, got {iv}")
    return iv


def _parse_int_pair(value: int | Sequence[int], name: str, *, allow_scalar: bool) -> tuple[int, int]:
    if allow_scalar and not isinstance(value, bool) and isinstance(value, (int, np.integer)):
        iv = _parse_int_nonneg(value, name)
        return (iv, iv)
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence) or len(value) != 2:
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
            f"unknown LAM E-zone method {method!r}; expected 'boyd', 'boyd_tanh', 'spline', 'cosine', or 'davies'"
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
        ny_req, nx_req = _parse_int_pair(target_shape, "target_shape", allow_scalar=False)
        if ny_req < ny_ci or nx_req < nx_ci:
            raise ValueError(
                f"target_shape ({ny_req}, {nx_req}) must be >= C+I shape ({ny_ci}, {nx_ci})"
            )
        use_fft = False if fft_friendly is None else bool(fft_friendly)
        ny_ext = lam_next_fft_size(ny_req) if use_fft else ny_req
        nx_ext = lam_next_fft_size(nx_req) if use_fft else nx_req
        return (ny_ext - ny_ci, nx_ext - nx_ci, ny_ext, nx_ext)

    if e_width is not None:
        ey_req, ex_req = _parse_int_pair(e_width, "e_width", allow_scalar=True)
        use_fft = False if fft_friendly is None else bool(fft_friendly)
        ny_ext = lam_next_fft_size(ny_ci + ey_req) if use_fft else ny_ci + ey_req
        nx_ext = lam_next_fft_size(nx_ci + ex_req) if use_fft else nx_ci + ex_req
        return (ny_ext - ny_ci, nx_ext - nx_ci, ny_ext, nx_ext)

    # Auto-chosen E-zone width (authentic ALADIN/HARMONIE >= max(11, ceil(0.1 * n)))
    use_fft = True if fft_friendly is None else bool(fft_friendly)
    ey_auto = max(DEFAULT_MIN_EZONE_WIDTH, (ny_ci + 9) // 10)
    ex_auto = max(DEFAULT_MIN_EZONE_WIDTH, (nx_ci + 9) // 10)
    ny_ext = lam_next_fft_size(ny_ci + ey_auto) if use_fft else ny_ci + ey_auto
    nx_ext = lam_next_fft_size(nx_ci + ex_auto) if use_fft else nx_ci + ex_auto
    return (ny_ext - ny_ci, nx_ext - nx_ci, ny_ext, nx_ext)


def _detect_spatial_dims(
    da: Any,
    dims: tuple[str, str] | None = None,
    *,
    attrs_hint: bool = False,
) -> tuple[str, str]:
    da_dims = tuple(str(d) for d in da.dims)
    if len(da_dims) < 2:
        raise ValueError(f"expected DataArray with at least 2 dimensions, got dims={da_dims!r}")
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
        if isinstance(ay, str) and isinstance(ax, str) and ay in da_dims and ax in da_dims and ay != ax:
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
    if not np.issubdtype(coord_vals.dtype, np.number) or np.issubdtype(coord_vals.dtype, np.bool_):
        return None
    if n_ci >= 2:
        step = float(coord_vals[-1] - coord_vals[-2])
        if not np.isfinite(step) or step == 0.0:
            step = 1.0
    else:
        step = 1.0

    if np.issubdtype(coord_vals.dtype, np.integer) and step.is_integer():
        tail = coord_vals[-1] + int(step) * np.arange(1, e_len + 1, dtype=coord_vals.dtype)
        return np.concatenate([coord_vals, tail])

    out_dtype = coord_vals.dtype if np.issubdtype(coord_vals.dtype, np.floating) else np.float64
    tail = (float(coord_vals[-1]) + step * np.arange(1, e_len + 1, dtype=np.float64)).astype(out_dtype)
    return np.concatenate([coord_vals.astype(out_dtype, copy=False), tail])


@overload
def lam_extend_ezone(
    values: xr.DataArray,
    *,
    e_width: int | tuple[int, int] | None = None,
    target_shape: tuple[int, int] | None = None,
    method: str = "boyd",
    boyd_scale: float | None = None,
    fft_friendly: bool | None = None,
    dims: tuple[str, str] | None = None,
) -> xr.DataArray: ...


@overload
def lam_extend_ezone(
    values: np.ndarray[Any, Any],
    *,
    e_width: int | tuple[int, int] | None = None,
    target_shape: tuple[int, int] | None = None,
    method: str = "boyd",
    boyd_scale: float | None = None,
    fft_friendly: bool | None = None,
    dims: tuple[str, str] | None = None,
) -> np.ndarray[Any, Any]: ...


def lam_extend_ezone(
    values: np.ndarray | xr.DataArray,
    *,
    e_width: int | tuple[int, int] | None = None,
    target_shape: tuple[int, int] | None = None,
    method: str = "boyd",
    boyd_scale: float | None = None,
    fft_friendly: bool | None = None,
    dims: tuple[str, str] | None = None,
) -> np.ndarray | xr.DataArray:
    """Extend non-periodic regional LAM ``C+I`` field(s) into a bi-periodic ``C+I+E`` domain.

    Implements Pure-Rust OpenIFS/ALADIN/HARMONIE ``FPGELZ0`` / ``EBI_GRID`` / ``EBOYD``
    bi-periodicization with exact bit-for-bit ``C+I`` preservation (``max_abs == 0.0``),
    native ``float32``/``float64`` precision, Rayon parallelism, and automatic ``xarray``
    coordinate and metadata handling.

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
    method : {"boyd", "boyd_tanh", "spline", "cosine", "davies"}, default "boyd"
        Extension-zone blending formulation:

        - ``"boyd"`` (aliases ``"boyd_erf"``, ``"erf"``): Boyd (2005) infinitely-smooth
          ``erfc`` windowing blending tangent boundary continuations.
        - ``"boyd_tanh"`` (alias ``"tanh"``): Boyd (2005) ``C^inf`` ``tanh`` windowing.
        - ``"spline"`` (aliases ``"hermite"``, ``"fpgelz0"``): OpenIFS ``FPGELZ0``
          ``C^1`` cubic Hermite spline matching boundary values and normal derivatives.
        - ``"cosine"`` / ``"davies"``: Davies (1976) cosine-bell ``C^1`` blending.
    boyd_scale : float, optional
        Dimensionless Boyd width parameter ``L > 0`` (default ``2.0``) for ``"boyd"`` and
        ``"boyd_tanh"``.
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

    fn = _load_native_fn("lam_extend_ezone")

    if is_dataarray(values):
        xr = import_xarray()
        da = values
        y_dim, x_dim = _detect_spatial_dims(da, dims=dims, attrs_hint=False)
        orig_dims = tuple(da.dims)
        lead_dims = tuple(d for d in orig_dims if d not in (y_dim, x_dim))
        ordered_dims = lead_dims + (y_dim, x_dim)
        da_ord = da if ordered_dims == orig_dims else da.transpose(*ordered_dims)

        ny_ci = int(da_ord.sizes[y_dim])
        nx_ci = int(da_ord.sizes[x_dim])
        ey, ex, ny_ext, nx_ext = _resolve_ezone_dims(
            ny_ci,
            nx_ci,
            e_width=e_width,
            target_shape=target_shape,
            fft_friendly=fft_friendly,
        )
        raw_out = fn(
            np.asarray(da_ord.data),
            ey=int(ey),
            ex=int(ex),
            method=canon_method,
            boyd_scale=scale_arg,
            fft_friendly=False,
        )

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
        if canon_method in ("boyd", "boyd_tanh"):
            attrs["fullpos_ezone_boyd_scale"] = (
                DEFAULT_BOYD_SCALE if scale_arg is None else scale_arg
            )
        else:
            attrs.pop("fullpos_ezone_boyd_scale", None)
        attrs = append_history(
            attrs,
            f"fullpos lam_extend_ezone method={canon_method} ci=({ny_ci},{nx_ci}) ext=({ny_ext},{nx_ext})",
        )

        out_da = xr.DataArray(
            raw_out,
            dims=ordered_dims,
            coords=new_coords,
            name=da.name,
            attrs=attrs,
        )
        return out_da if ordered_dims == orig_dims else out_da.transpose(*orig_dims)

    arr = np.asarray(values)
    if arr.ndim < 2:
        raise ValueError(
            f"lam_extend_ezone expects at least a 2D array (..., ny, nx), got {arr.ndim}D"
        )
    ny_ci, nx_ci = int(arr.shape[-2]), int(arr.shape[-1])
    ey, ex, _ny_ext, _nx_ext = _resolve_ezone_dims(
        ny_ci,
        nx_ci,
        e_width=e_width,
        target_shape=target_shape,
        fft_friendly=fft_friendly,
    )
    return fn(
        arr,
        ey=int(ey),
        ex=int(ex),
        method=canon_method,
        boyd_scale=scale_arg,
        fft_friendly=False,
    )


@overload
def lam_crop_ci_domain(
    values: xr.DataArray,
    ci_shape: tuple[int, int] | None = None,
    *,
    e_width: int | tuple[int, int] | None = None,
    offset: tuple[int, int] | None = None,
    dims: tuple[str, str] | None = None,
) -> xr.DataArray: ...


@overload
def lam_crop_ci_domain(
    values: np.ndarray[Any, Any],
    ci_shape: tuple[int, int] | None = None,
    *,
    e_width: int | tuple[int, int] | None = None,
    offset: tuple[int, int] | None = None,
    dims: tuple[str, str] | None = None,
) -> np.ndarray[Any, Any]: ...


def lam_crop_ci_domain(
    values: np.ndarray | xr.DataArray,
    ci_shape: tuple[int, int] | None = None,
    *,
    e_width: int | tuple[int, int] | None = None,
    offset: tuple[int, int] | None = None,
    dims: tuple[str, str] | None = None,
) -> np.ndarray | xr.DataArray:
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

    fn = _load_native_fn("lam_crop_ci_domain")

    if is_dataarray(values):
        xr = import_xarray()
        da = values
        y_dim, x_dim = _detect_spatial_dims(da, dims=dims, attrs_hint=True)
        orig_dims = tuple(da.dims)
        lead_dims = tuple(d for d in orig_dims if d not in (y_dim, x_dim))
        ordered_dims = lead_dims + (y_dim, x_dim)
        da_ord = da if ordered_dims == orig_dims else da.transpose(*ordered_dims)

        ny_ext = int(da_ord.sizes[y_dim])
        nx_ext = int(da_ord.sizes[x_dim])
        if offset is not None:
            oy, ox = _parse_int_pair(offset, "offset", allow_scalar=False)
        else:
            oy = _parse_int_nonneg(da.attrs.get("fullpos_ezone_offset_y", 0), "offset_y")
            ox = _parse_int_nonneg(da.attrs.get("fullpos_ezone_offset_x", 0), "offset_x")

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
        elif "fullpos_ezone_ci_ny" in da.attrs and "fullpos_ezone_ci_nx" in da.attrs:
            ny_ci = _parse_int_nonneg(da.attrs["fullpos_ezone_ci_ny"], "fullpos_ezone_ci_ny")
            nx_ci = _parse_int_nonneg(da.attrs["fullpos_ezone_ci_nx"], "fullpos_ezone_ci_nx")
        else:
            raise ValueError(
                "ci_shape or e_width is required when fullpos_ezone_* attributes are not present"
            )

        raw_out = fn(
            np.asarray(da_ord.data),
            int(ny_ci),
            int(nx_ci),
            offset_y=int(oy),
            offset_x=int(ox),
        )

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
        out_da = xr.DataArray(
            raw_out,
            dims=ordered_dims,
            coords=new_coords,
            name=da.name,
            attrs=attrs,
        )
        return out_da if ordered_dims == orig_dims else out_da.transpose(*orig_dims)

    arr = np.asarray(values)
    if arr.ndim < 2:
        raise ValueError(
            f"lam_crop_ci_domain expects at least a 2D array (..., ny_ext, nx_ext), got {arr.ndim}D"
        )
    ny_ext, nx_ext = int(arr.shape[-2]), int(arr.shape[-1])
    oy, ox = (0, 0) if offset is None else _parse_int_pair(offset, "offset", allow_scalar=False)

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
    else:
        raise ValueError("ci_shape or e_width is required for NumPy array inputs")

    return fn(arr, int(ny_ci), int(nx_ci), offset_y=int(oy), offset_x=int(ox))


__all__ = [
    "DEFAULT_BOYD_SCALE",
    "DEFAULT_MIN_EZONE_WIDTH",
    "lam_crop_ci_domain",
    "lam_extend_ezone",
    "lam_next_fft_size",
]
