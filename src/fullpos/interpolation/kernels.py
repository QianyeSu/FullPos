"""Low-level OpenIFS CY49R1 horizontal interpolation and surface-postprocessing kernels.

Handles coordinate normalization (north-to-south latitudes, ascending uniform
longitudes with cyclic seam stripping and ``lon0`` target shifting), native
``float32``/``float64`` dtype preservation, and Fortran/C memory-layout marshaling
for ``SUHOW1``/``SUHOW2``/``SUHOX1``, ``FPINT4``/``FPINT12``/``FPINT4X``,
``FPNEAR``/``FPAVG``, ``FPHOR12``, ``FPACHMT``, and ``FPGEO``/``FPTENSOR``.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .._mask_validation import coerce_bool_mask
from ..errors import FullposArgumentError, FullposTypeError
from ..grids import (
    GaussianGrid,
    RegularLatLonGrid,
    _gaussian_latitudes_ecmwf_ro,
    _native_pl_i32,
    _regular_latlon_axes_ro,
    _regular_longitudes_ro,
    grid_latitudes,
    grid_longitudes,
    parse_grid,
)
from ..native import load_native_fn


def _load_native_fn(name: str):
    """Delegate native symbol lookup to :func:`fullpos.native.load_native_fn`."""
    return load_native_fn(name)


_I32_MIN = -(1 << 31)
_I32_MAX = (1 << 31) - 1
_FLOAT64_DTYPE: np.dtype[Any] = np.dtype(np.float64)


def _contains_bool(obj: Any) -> bool:
    if isinstance(obj, (bool, np.bool_)):
        return True
    if isinstance(obj, (int, float, np.integer, np.floating)):
        return False
    if isinstance(obj, np.ndarray):
        return obj.dtype.kind == "b"
    dt = getattr(obj, "dtype", None)
    if dt is not None and getattr(dt, "kind", None) == "b":
        return True
    if isinstance(obj, (list, tuple)):
        return any(_contains_bool(item) for item in obj)
    return False


def _validate_strict_i32_array(values: Any, *, name: str) -> np.ndarray:
    """Validate an integer array before narrowing to ``int32`` (matching Rust FFI rules)."""
    if isinstance(values, np.ndarray) and values.dtype == np.int32:
        return values
    if _contains_bool(values):
        raise FullposTypeError(
            f"expected integer values for {name}: int32, got bool; "
            f"pass an integer array with values in {_I32_MIN}..={_I32_MAX}"
        )
    arr = values if isinstance(values, np.ndarray) else np.asarray(values)
    if arr.dtype == np.int32:
        return arr
    kind = arr.dtype.kind
    if kind == "O":
        if arr.size > 0 and all(
            isinstance(item, (int, np.integer))
            and not isinstance(item, (bool, np.bool_))
            for item in arr.flat
        ):
            vals = [int(item) for item in arr.flat]
            min_val, max_val = min(vals), max(vals)
            if min_val < _I32_MIN or max_val > _I32_MAX:
                raise FullposArgumentError(
                    f"{name}: int32 values must be in {_I32_MIN}..={_I32_MAX}, "
                    f"got range {min_val}..={max_val}; clip or cast values into the target integer range"
                )
            return np.asarray(vals, dtype=np.int32).reshape(arr.shape)
        raise FullposTypeError(
            f"expected integer values for {name}: int32, got dtype {arr.dtype}; "
            "convert to an integer array (for example, np.asarray(x, dtype=np.int32))"
        )
    if kind not in ("i", "u"):
        raise FullposTypeError(
            f"expected integer values for {name}: int32, got dtype {arr.dtype}; "
            "convert to an integer array (for example, np.asarray(x, dtype=np.int32))"
        )
    if arr.size > 0:
        min_val = int(np.min(arr))
        max_val = int(np.max(arr))
        if min_val < _I32_MIN or max_val > _I32_MAX:
            raise FullposArgumentError(
                f"{name}: int32 values must be in {_I32_MIN}..={_I32_MAX}, "
                f"got range {min_val}..={max_val}; clip or cast values into the target integer range"
            )
    return arr


def _as_fortran_i32(values: Any, *, name: str) -> np.ndarray:
    arr = _validate_strict_i32_array(values, name=name)
    if arr.dtype == np.int32 and arr.flags.f_contiguous:
        return arr
    return np.asfortranarray(arr, dtype=np.int32)


def _as_c_i32_1d(values: Any, *, name: str) -> np.ndarray:
    arr = _validate_strict_i32_array(values, name=name).reshape(-1)
    if arr.dtype == np.int32 and arr.flags.c_contiguous:
        return arr
    return np.ascontiguousarray(arr, dtype=np.int32)


def _as_fortran_float(values: Any, dtype: np.dtype, *, name: str) -> np.ndarray:
    if isinstance(values, np.ndarray) and values.dtype == dtype:
        if values.flags.f_contiguous:
            return values
        return np.asfortranarray(values, dtype=dtype)
    if _contains_bool(values):
        raise FullposTypeError(
            f"{name} must be a real numeric array, got bool; "
            f"pass a float or integer array (for example, np.asarray(x, dtype={dtype}))"
        )
    arr = values if isinstance(values, np.ndarray) else np.asarray(values)
    if arr.dtype.kind not in ("f", "i", "u"):
        raise FullposTypeError(
            f"expected real numeric values for {name}, got dtype {arr.dtype}; "
            "pass a real float or integer array"
        )
    return np.asfortranarray(arr, dtype=dtype)


def _strict_binary_flag(value: Any, *, name: str) -> int:
    """Validate a strict boolean or binary (0/1) integer flag matching Rust FFI rules."""
    if isinstance(value, (bool, np.bool_)):
        return int(value)
    if isinstance(value, (int, np.integer)):
        iv = int(value)
        if iv in (0, 1):
            return iv
        raise FullposArgumentError(
            f"{name} must be a boolean or binary (0/1) integer flag, got integer {iv}"
        )
    if isinstance(value, np.ndarray) and value.ndim == 0:
        if value.dtype.kind == "b":
            return int(value.item())
        if value.dtype.kind in ("i", "u"):
            iv = int(value.item())
            if iv in (0, 1):
                return iv
            raise FullposArgumentError(
                f"{name} must be a boolean or binary (0/1) integer flag, got integer {iv}"
            )
    raise FullposTypeError(
        f"{name} must be a boolean or binary (0/1) integer flag, got {type(value).__name__}"
    )


def _resolve_value_dtype(values) -> np.dtype:
    arr = np.asarray(values)
    return np.dtype(np.float32) if arr.dtype == np.float32 else np.dtype(np.float64)


def _as_value_array(values) -> tuple[np.ndarray, np.dtype]:
    raw = np.asarray(values)
    val_dtype = (
        np.dtype(np.float32) if raw.dtype == np.float32 else np.dtype(np.float64)
    )
    arr = raw if raw.dtype == val_dtype else raw.astype(val_dtype)
    return arr, val_dtype


def fpint4_kernel(
    pbuf,
    *,
    kl0,
    pwxx,
    pwxy=None,
    kbox=None,
    kder=None,
    kdmp=None,
    ldnrst=None,
    ldmask=None,
    ldml: bool = False,
    pundef: float = 1.0e20,
) -> np.ndarray:
    """Call the native OpenIFS/FULLPOS ``FPINT4`` kernel.

    This is a low-level kernel API. Inputs must already be FULLPOS-style
    interpolation buffers, addresses, and weights.
    """
    fn = _load_native_fn("fpint4_kernel")

    val_dtype = _resolve_value_dtype(pbuf)
    pbuf_arr = _as_fortran_float(pbuf, val_dtype, name="pbuf")
    kl0_arr = _as_fortran_i32(kl0, name="kl0")
    kfproma = kl0_arr.shape[0] if kl0_arr.ndim >= 1 else 0
    kfields = _infer_kfields(kder, ldnrst, ldmask)
    return fn(
        pbuf_arr,
        kl0_arr,
        _as_fortran_float(pwxx, val_dtype, name="pwxx"),
        _default_pwxy(kfproma, pwxy, val_dtype),
        _default_int_array(kbox, kfproma, 1, name="kbox"),
        _default_int_array(kder, kfields, 1, name="kder"),
        _default_int_array(kdmp, max(1, kfields), 0, name="kdmp"),
        _default_int_array(ldnrst, kfields, 0, name="ldnrst"),
        _default_int_array(ldmask, kfields, 0, name="ldmask"),
        _strict_binary_flag(ldml, name="ldml"),
        float(pundef),
    )


def fpint12_kernel(
    pbuf,
    *,
    kl0,
    pwxx,
    pwxy=None,
    kbox=None,
    kder=None,
    kdmp=None,
    ldnrst=None,
    ldmono=None,
    ldmask=None,
    ldml: bool = False,
    pundef: float = 1.0e20,
) -> np.ndarray:
    """Call the native OpenIFS/FULLPOS ``FPINT12`` 12-point quadratic kernel.

    Expects pre-built Fortran-ordered buffers matching :func:`fpint4_kernel` plus
    ``ldmono`` per-field monotonicity flags (clamping interpolated values to the
    4-point surrounding min/max envelope).
    """
    fn = _load_native_fn("fpint12_kernel")

    val_dtype = _resolve_value_dtype(pbuf)
    pbuf_arr = _as_fortran_float(pbuf, val_dtype, name="pbuf")
    kl0_arr = _as_fortran_i32(kl0, name="kl0")
    kfproma = kl0_arr.shape[0] if kl0_arr.ndim >= 1 else 0
    kfields = _infer_kfields(kder, ldnrst, ldmono, ldmask)
    return fn(
        pbuf_arr,
        kl0_arr,
        _as_fortran_float(pwxx, val_dtype, name="pwxx"),
        _default_pwxy(kfproma, pwxy, val_dtype),
        _default_int_array(kbox, kfproma, 1, name="kbox"),
        _default_int_array(kder, kfields, 1, name="kder"),
        _default_int_array(kdmp, max(1, kfields), 0, name="kdmp"),
        _default_int_array(ldnrst, kfields, 0, name="ldnrst"),
        _default_int_array(ldmono, kfields, 0, name="ldmono"),
        _default_int_array(ldmask, kfields, 0, name="ldmask"),
        _strict_binary_flag(ldml, name="ldml"),
        float(pundef),
    )


def _run_halo_index_kernel(
    fn_name: str,
    pbuf,
    *,
    ks0,
    pmask,
    kmask=None,
    ldmask=None,
    pundef: float = 1.0e20,
) -> np.ndarray:
    fn = _load_native_fn(fn_name)
    val_dtype = _resolve_value_dtype(pbuf)
    kfields = _infer_kfields(kmask, ldmask)
    return fn(
        _as_fortran_float(pbuf, val_dtype, name="pbuf"),
        _as_fortran_i32(ks0, name="ks0"),
        _as_fortran_float(pmask, val_dtype, name="pmask"),
        _default_int_array(kmask, kfields, 1, name="kmask"),
        _default_int_array(ldmask, kfields, 0, name="ldmask"),
        float(pundef),
    )


def fpavg_kernel(
    pbuf,
    *,
    ks0,
    pmask,
    kmask=None,
    ldmask=None,
    pundef: float = 1.0e20,
) -> np.ndarray:
    """Call the native OpenIFS/FULLPOS ``FPAVG`` halo-averaging kernel over ``SUHOX1`` indices.

    Masked or missing (``pundef``) neighbors are excluded via ``pmask``/``kmask``; see
    :func:`fpint4_kernel` for buffer layout conventions.
    """
    return _run_halo_index_kernel(
        "fpavg_kernel",
        pbuf,
        ks0=ks0,
        pmask=pmask,
        kmask=kmask,
        ldmask=ldmask,
        pundef=pundef,
    )


def fpnear_kernel(
    pbuf,
    *,
    ks0,
    pmask,
    kmask=None,
    ldmask=None,
    pundef: float = 1.0e20,
) -> np.ndarray:
    """Call the native OpenIFS/FULLPOS ``FPNEAR`` nearest-neighbor halo kernel.

    Selects the closest valid neighbor in ``ks0`` subject to ``pmask``/``kmask``; see
    :func:`fpint4_kernel` for buffer layout conventions.
    """
    return _run_halo_index_kernel(
        "fpnear_kernel",
        pbuf,
        ks0=ks0,
        pmask=pmask,
        kmask=kmask,
        ldmask=ldmask,
        pundef=pundef,
    )


def fpint4x_kernel(
    pbuf,
    *,
    kl0,
    pwxx,
    kpsl,
    ldmask=None,
    pundef: float = 1.0e20,
) -> np.ndarray:
    """Call the native OpenIFS/FULLPOS ``FPINT4X`` missing-value-aware 4-point kernel.

    Uses precomputed 16-pattern land/sea/missing bitmasks ``kpsl`` (from ``SUHOWLSM``)
    to renormalize valid bilinear corners or fall back to ``pundef``.
    """
    fn = _load_native_fn("fpint4x_kernel")

    val_dtype = _resolve_value_dtype(pbuf)
    pbuf_arr = _as_fortran_float(pbuf, val_dtype, name="pbuf")
    kl0_arr = _as_fortran_i32(kl0, name="kl0")
    pwxx_arr = _as_fortran_float(pwxx, val_dtype, name="pwxx")
    kpsl_arr = _as_fortran_i32(kpsl, name="kpsl")
    kfields = _infer_kfields(ldmask)
    return fn(
        pbuf_arr,
        kl0_arr,
        pwxx_arr,
        kpsl_arr,
        _default_int_array(ldmask, kfields, 0, name="ldmask"),
        float(pundef),
    )


def _prepare_target_coords_and_mask(
    target_lats,
    target_lons,
    *,
    lon0: float,
    nextafter_lon: bool = False,
    target_mask=None,
) -> tuple[tuple[int, ...], np.ndarray, np.ndarray, np.ndarray | None]:
    tgt_lats = np.asarray(target_lats, dtype=np.float64)
    tgt_lons = np.asarray(target_lons, dtype=np.float64)
    if tgt_lats.shape != tgt_lons.shape:
        raise ValueError("target_lats and target_lons must have matching shapes")
    eff_tgt_lons = np.mod(tgt_lons - lon0, 360.0) if lon0 != 0.0 else tgt_lons
    if nextafter_lon:
        eff_tgt_lons = np.nextafter(eff_tgt_lons, np.inf)
    flat_tgt_mask = None
    if target_mask is not None:
        tmask_arr = coerce_bool_mask(target_mask, name="target_mask")
        if tmask_arr.shape != tgt_lats.shape:
            raise ValueError(
                f"target_mask must have target shape {tgt_lats.shape}, got {tmask_arr.shape}"
            )
        flat_tgt_mask = tmask_arr.reshape(-1)
    return (
        tgt_lats.shape,
        np.ascontiguousarray(np.deg2rad(tgt_lats.reshape(-1)), dtype=np.float64),
        np.ascontiguousarray(np.deg2rad(eff_tgt_lons.reshape(-1)), dtype=np.float64),
        flat_tgt_mask,
    )


def _run_masked_regular_kernel(
    values,
    *,
    batch: bool,
    source_lats=None,
    source_lons=None,
    source_pl=None,
    source_grid: str | GaussianGrid | RegularLatLonGrid | None = None,
    target_lats,
    target_lons,
    method: str = "bilinear",
    monotonic: bool = False,
    kslwide: int = 1,
    source_mask=None,
    target_mask=None,
    missing_value=None,
    fallback_radius: int = 0,
    fill_value: float = float("nan"),
    missing_mode: str = "renormalize",
    polar_mode: str = "slextpol",
) -> np.ndarray:
    data, nloen, src_lats, lon0, flat_src_mask = _prepare_horizontal_ext(
        values,
        source_lats=source_lats,
        source_lons=source_lons,
        source_pl=source_pl,
        source_grid=source_grid,
        source_mask=source_mask,
        batch=batch,
    )
    normalized_method = _normalize_any_method(method)
    normalized_polar = _normalize_polar_mode(polar_mode)
    monotonic_flag = bool(_strict_binary_flag(monotonic, name="monotonic"))
    if monotonic_flag and normalized_method != "quadratic12":
        raise FullposArgumentError(
            "monotonic=True is only supported with method='quadratic12'"
        )
    tgt_shape, flat_tgt_lats_rad, flat_tgt_lons_rad, flat_tgt_mask = (
        _prepare_target_coords_and_mask(
            target_lats,
            target_lons,
            lon0=lon0,
            nextafter_lon=normalized_method in {"nearest", "average"},
            target_mask=target_mask,
        )
    )
    runner = (
        _horizontal_masked_regular_kernel_batch_prepared
        if batch
        else _horizontal_masked_regular_kernel_single_prepared
    )
    return runner(
        data,
        _as_c_i32_1d(nloen, name="source_pl"),
        np.ascontiguousarray(np.deg2rad(src_lats), dtype=np.float64),
        flat_tgt_lats_rad,
        flat_tgt_lons_rad,
        tgt_shape,
        normalized_method=normalized_method,
        monotonic=monotonic_flag,
        kslwide=kslwide,
        flat_src_mask=flat_src_mask,
        flat_tgt_mask=flat_tgt_mask,
        missing_value=missing_value,
        fallback_radius=fallback_radius,
        fill_value=fill_value,
        missing_mode=missing_mode,
        polar_mode=normalized_polar,
    )


def horizontal_masked_regular_kernel(
    values,
    *,
    source_lats=None,
    source_lons=None,
    source_pl=None,
    source_grid: str | GaussianGrid | RegularLatLonGrid | None = None,
    target_lats,
    target_lons,
    method: str = "bilinear",
    monotonic: bool = False,
    kslwide: int = 1,
    source_mask=None,
    target_mask=None,
    missing_value=None,
    fallback_radius: int = 0,
    fill_value: float = float("nan"),
    missing_mode: str = "renormalize",
    polar_mode: str = "slextpol",
) -> np.ndarray:
    """Call native OpenIFS CY49R1 mask-aware horizontal interpolation for a single field.

    Supports ``bilinear`` (``SUHOWLSM``/``FPINT4X``), ``quadratic12`` (``SUHOWLSM`` + optional
    ``monotonic=True``), ``nearest`` (``FPNEAR``), and ``average`` (``FPAVG``) with configurable
    ``polar_mode`` (``"slextpol"`` across-pole mirror rows or ``"legacy"`` polar guard),
    optional boolean ``source_mask``/``target_mask``, NaN/``missing_value`` awareness, and
    optional nearest-valid ``fallback_radius``.
    """
    return _run_masked_regular_kernel(
        values,
        batch=False,
        source_lats=source_lats,
        source_lons=source_lons,
        source_pl=source_pl,
        source_grid=source_grid,
        target_lats=target_lats,
        target_lons=target_lons,
        method=method,
        monotonic=monotonic,
        kslwide=kslwide,
        source_mask=source_mask,
        target_mask=target_mask,
        missing_value=missing_value,
        fallback_radius=fallback_radius,
        fill_value=fill_value,
        missing_mode=missing_mode,
        polar_mode=polar_mode,
    )


def horizontal_masked_regular_kernel_batch(
    values,
    *,
    source_lats=None,
    source_lons=None,
    source_pl=None,
    source_grid: str | GaussianGrid | RegularLatLonGrid | None = None,
    target_lats,
    target_lons,
    method: str = "bilinear",
    monotonic: bool = False,
    kslwide: int = 1,
    source_mask=None,
    target_mask=None,
    missing_value=None,
    fallback_radius: int = 0,
    fill_value: float = float("nan"),
    missing_mode: str = "renormalize",
    polar_mode: str = "slextpol",
) -> np.ndarray:
    """Batched variant of :func:`horizontal_masked_regular_kernel` over ``(nfields, ...)`` fields.

    Expects field-major ``values`` (accepting 2D/3D regular or 1D/2D packed inputs)
    and reuses one ``SUHOW``/``SUHOX`` plan across all fields in a single native call.
    """
    return _run_masked_regular_kernel(
        values,
        batch=True,
        source_lats=source_lats,
        source_lons=source_lons,
        source_pl=source_pl,
        source_grid=source_grid,
        target_lats=target_lats,
        target_lons=target_lons,
        method=method,
        monotonic=monotonic,
        kslwide=kslwide,
        source_mask=source_mask,
        target_mask=target_mask,
        missing_value=missing_value,
        fallback_radius=fallback_radius,
        fill_value=fill_value,
        missing_mode=missing_mode,
        polar_mode=polar_mode,
    )


def _run_regular_kernel(
    values,
    *,
    batch: bool,
    source_lats=None,
    source_lons=None,
    source_pl=None,
    source_grid: str | GaussianGrid | RegularLatLonGrid | None = None,
    target_lats,
    target_lons,
    method: str = "bilinear",
    monotonic: bool = False,
    polar_mode: str = "legacy",
) -> np.ndarray:
    data, nloen, src_lats, lon0, _ = _prepare_horizontal_ext(
        values,
        source_lats=source_lats,
        source_lons=source_lons,
        source_pl=source_pl,
        source_grid=source_grid,
        batch=batch,
    )
    normalized_method = _normalize_regular_method(method)
    monotonic_flag = bool(_strict_binary_flag(monotonic, name="monotonic"))
    if monotonic_flag and normalized_method == "bilinear":
        raise FullposArgumentError(
            "monotonic=True is only supported with method='quadratic12', 'cubic_qm', or 'weno'"
        )
    normalized_polar = _normalize_polar_mode(polar_mode)
    tgt_shape, flat_tgt_lats_rad, flat_tgt_lons_rad, _ = (
        _prepare_target_coords_and_mask(target_lats, target_lons, lon0=lon0)
    )
    runner = (
        _horizontal_regular_kernel_batch_prepared
        if batch
        else _horizontal_regular_kernel_single_prepared
    )
    return runner(
        data,
        _as_c_i32_1d(nloen, name="source_pl"),
        np.ascontiguousarray(np.deg2rad(src_lats), dtype=np.float64),
        flat_tgt_lats_rad,
        flat_tgt_lons_rad,
        tgt_shape,
        normalized_method=normalized_method,
        monotonic=monotonic_flag,
        normalized_polar=normalized_polar,
    )


def horizontal_regular_kernel(
    values,
    *,
    source_lats=None,
    source_lons=None,
    source_pl=None,
    source_grid: str | GaussianGrid | RegularLatLonGrid | None = None,
    target_lats,
    target_lons,
    method: str = "bilinear",
    monotonic: bool = False,
    polar_mode: str = "legacy",
) -> np.ndarray:
    """Call native FULLPOS ``SUHOW1/SUHOW2`` plus ``FPINT4``/``FPINT12``/``LAQMLIMITER``/``LAITRI_WENO``.

    The source can be a rectangular regular-row field (regular Gaussian ``F*``
    or regular lat/lon ``LL*`` with ``source_lats``/``source_lons`` or
    ``source_grid``), or a packed reduced Gaussian field with
    ``source_pl``/``source_grid``. Coordinates are in degrees.

    ``method`` supports ``"bilinear"``, ``"quadratic12"``, ``"cubic_qm"`` (16-point
    bicubic Lagrange with OpenIFS ``LAQMLIMITER``), and ``"weno"`` (2D tensor-product
    OpenIFS ``LAITRI_WENO``). ``polar_mode="slextpol"`` opts into smooth across-pole
    ``SLEXTPOL`` virtual rows for ``bilinear``/``quadratic12`` while keeping
    ``polar_mode="legacy"`` 100% backward-compatible.
    """
    return _run_regular_kernel(
        values,
        batch=False,
        source_lats=source_lats,
        source_lons=source_lons,
        source_pl=source_pl,
        source_grid=source_grid,
        target_lats=target_lats,
        target_lons=target_lons,
        method=method,
        monotonic=monotonic,
        polar_mode=polar_mode,
    )


def horizontal_regular_kernel_batch(
    values,
    *,
    source_lats=None,
    source_lons=None,
    source_pl=None,
    source_grid: str | GaussianGrid | RegularLatLonGrid | None = None,
    target_lats,
    target_lons,
    method: str = "bilinear",
    monotonic: bool = False,
    polar_mode: str = "legacy",
) -> np.ndarray:
    """Batched variant of :func:`horizontal_regular_kernel` in a single C-contiguous pass.

    Reuses a single ``SUHOW1``/``SUHOW2`` plan (with ``polar_mode`` and ``monotonic``
    support) across all fields; outputs have shape ``(nfields, *target_lats.shape)``.
    """
    return _run_regular_kernel(
        values,
        batch=True,
        source_lats=source_lats,
        source_lons=source_lons,
        source_pl=source_pl,
        source_grid=source_grid,
        target_lats=target_lats,
        target_lons=target_lons,
        method=method,
        monotonic=monotonic,
        polar_mode=polar_mode,
    )


def _nearest_horizontal_values(
    field: np.ndarray,
    *,
    nloen: np.ndarray,
    source_lats: np.ndarray,
    target_lats: np.ndarray,
    target_lons: np.ndarray,
) -> np.ndarray:
    """Deterministic nearest-row fallback for polar stencil guard points."""
    val_dtype = _resolve_value_dtype(field)
    values = np.asarray(field, dtype=val_dtype).reshape(-1)
    row_offsets = np.concatenate(([0], np.cumsum(nloen[:-1], dtype=np.int64)))
    row_idx = np.abs(source_lats.reshape(1, -1) - target_lats.reshape(-1, 1)).argmin(
        axis=1
    )
    row_nlon = nloen[row_idx].astype(np.int64)
    lon_step = 360.0 / row_nlon
    col_idx = (
        np.floor(np.mod(target_lons, 360.0) / lon_step).astype(np.int64) % row_nlon
    )
    return values[row_offsets[row_idx] + col_idx]


def _contiguous_true_slice(mask: np.ndarray) -> slice | None:
    """Return a slice when all true entries form one contiguous span."""
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return None
    start = int(idx[0])
    stop = int(idx[-1]) + 1
    if idx.size == stop - start:
        return slice(start, stop)
    return None


def _run_halo_kernel(
    values,
    *,
    batch: bool,
    source_lats=None,
    source_lons=None,
    source_pl=None,
    source_grid: str | GaussianGrid | RegularLatLonGrid | None = None,
    target_lats,
    target_lons,
    method: str = "nearest",
    kslwide: int = 1,
) -> np.ndarray:
    data, nloen, src_lats, lon0, _ = _prepare_horizontal_ext(
        values,
        source_lats=source_lats,
        source_lons=source_lons,
        source_pl=source_pl,
        source_grid=source_grid,
        batch=batch,
    )
    tgt_shape, flat_tgt_lats_rad, flat_tgt_lons_rad, _ = (
        _prepare_target_coords_and_mask(
            target_lats, target_lons, lon0=lon0, nextafter_lon=True
        )
    )
    runner = (
        _horizontal_halo_kernel_batch_prepared
        if batch
        else _horizontal_halo_kernel_single_prepared
    )
    return runner(
        data,
        _as_c_i32_1d(nloen, name="source_pl"),
        np.ascontiguousarray(np.deg2rad(src_lats), dtype=np.float64),
        flat_tgt_lats_rad,
        flat_tgt_lons_rad,
        tgt_shape,
        normalized_method=_normalize_halo_method(method),
        kslwide=kslwide,
    )


def horizontal_halo_kernel(
    values,
    *,
    source_lats=None,
    source_lons=None,
    source_pl=None,
    source_grid: str | GaussianGrid | RegularLatLonGrid | None = None,
    target_lats,
    target_lons,
    method: str = "nearest",
    kslwide: int = 1,
) -> np.ndarray:
    """Call native FULLPOS ``SUHOX1`` plus ``FPNEAR``/``FPAVG`` on unmasked fields.

    ``kslwide`` sets the halo half-width (default ``1`` yields a 2x2 cell halo).
    Applies ``np.nextafter(..., np.inf)`` to target longitudes so boundary ties match
    ECMWF Fortran ``SUHOX1`` floor-index rounding deterministically.
    """
    return _run_halo_kernel(
        values,
        batch=False,
        source_lats=source_lats,
        source_lons=source_lons,
        source_pl=source_pl,
        source_grid=source_grid,
        target_lats=target_lats,
        target_lons=target_lons,
        method=method,
        kslwide=kslwide,
    )


def horizontal_halo_kernel_batch(
    values,
    *,
    source_lats=None,
    source_lons=None,
    source_pl=None,
    source_grid: str | GaussianGrid | RegularLatLonGrid | None = None,
    target_lats,
    target_lons,
    method: str = "nearest",
    kslwide: int = 1,
) -> np.ndarray:
    """Batched variant of :func:`horizontal_halo_kernel` reusing one ``SUHOX1`` halo plan.

    Zero-copy transposes C-contiguous ``(nfields, nsrc)`` into Fortran layout for the
    native ``horizontal_halo_kernel_batch`` entry point.
    """
    return _run_halo_kernel(
        values,
        batch=True,
        source_lats=source_lats,
        source_lons=source_lons,
        source_pl=source_pl,
        source_grid=source_grid,
        target_lats=target_lats,
        target_lons=target_lons,
        method=method,
        kslwide=kslwide,
    )


def _normalize_regular_axes_meta(
    src_lats: np.ndarray,
    src_lons: np.ndarray,
) -> tuple[bool, bool, bool, np.ndarray, float, int]:
    lats = np.asarray(src_lats, dtype=np.float64)
    lons = np.asarray(src_lons, dtype=np.float64)
    if lats.ndim != 1 or lons.ndim != 1:
        raise ValueError("source_lats and source_lons must be 1D arrays")
    if lats.size < 1 or lons.size < 1:
        raise ValueError("source_lats and source_lons must be non-empty")
    if not (np.all(np.isfinite(lats)) and np.all(np.isfinite(lons))):
        raise ValueError("source_lats and source_lons must be finite")

    flip_lat = False
    if lats.size >= 2:
        diffs = np.diff(lats)
        if np.all(diffs > 0.0):
            flip_lat = True
            lats = lats[::-1].copy()
        elif not np.all(diffs < 0.0):
            raise ValueError(
                "source_lats must be strictly monotonic (ascending or descending)"
            )

    flip_lon = False
    if lons.size >= 2 and lons[1] < lons[0]:
        flip_lon = True
        lons = lons[::-1].copy()

    drop_seam = False
    if lons.size >= 3 and np.isclose(
        abs(lons[-1] - lons[0]), 360.0, rtol=0.0, atol=1.0e-5
    ):
        drop_seam = True
        lons = lons[:-1]

    if lons.size >= 2:
        expected_step = 360.0 / float(lons.size)
        lon_diffs = np.diff(lons)
        if not np.allclose(lon_diffs, expected_step, rtol=1.0e-4, atol=1.0e-4):
            raise ValueError(
                "regular horizontal source_lons must be uniformly spaced over 360 degrees"
            )

    lon0 = float(lons[0])
    if abs(lon0) <= 1.0e-12:
        lon0 = 0.0
    return flip_lat, flip_lon, drop_seam, lats, lon0, int(lons.size)


def _normalize_regular_coords_and_values(
    arr: np.ndarray,
    src_lats: np.ndarray,
    src_lons: np.ndarray,
    *,
    source_mask=None,
) -> tuple[np.ndarray, np.ndarray, float, np.ndarray | None]:
    """Normalize regular (lat, lon) or (nfields, lat, lon) arrays to north-to-south,
    ascending periodic longitudes, returning ``lon0`` for zero-copy target-lon shifting.
    """
    flip_lat, flip_lon, drop_seam, lats, lon0, _ = _normalize_regular_axes_meta(
        src_lats, src_lons
    )

    mask_arr = (
        None
        if source_mask is None
        else coerce_bool_mask(source_mask, name="source_mask")
    )
    if mask_arr is not None and mask_arr.shape not in {arr.shape, arr.shape[-2:]}:
        raise ValueError(
            f"source_mask shape {mask_arr.shape} does not match source shape {arr.shape}"
        )

    if flip_lat:
        arr = arr[..., ::-1, :]
        if mask_arr is not None:
            mask_arr = mask_arr[..., ::-1, :]
    if flip_lon:
        arr = arr[..., :, ::-1]
        if mask_arr is not None:
            mask_arr = mask_arr[..., :, ::-1]
    if drop_seam:
        arr = arr[..., :, :-1]
        if mask_arr is not None:
            mask_arr = mask_arr[..., :, :-1]
    return arr, lats, lon0, mask_arr


def _prepare_regular_source_meta(
    src_lats: np.ndarray,
    src_lons: np.ndarray,
) -> tuple[bool, bool, bool, np.ndarray, float, np.ndarray, int, int]:
    """Validate and normalize regular 1D source axes once for reuse across chunks."""
    flip_lat, flip_lon, drop_seam, lats, lon0, nlon = _normalize_regular_axes_meta(
        src_lats, src_lons
    )
    src_lats_rad = np.ascontiguousarray(np.deg2rad(lats), dtype=np.float64)
    nloen_i32 = np.full(lats.size, nlon, dtype=np.int32)
    return (
        flip_lat,
        flip_lon,
        drop_seam,
        src_lats_rad,
        lon0,
        nloen_i32,
        int(lats.size),
        nlon,
    )


def _call_prepared_kernel(
    fn_name: str,
    *args,
    dtype: np.dtype,
    out_shape: tuple[int, ...],
    transpose_out: bool = False,
) -> np.ndarray:
    out = _load_native_fn(fn_name)(*args)
    out_arr = (
        out
        if (isinstance(out, np.ndarray) and out.dtype == dtype)
        else np.asarray(out, dtype=dtype)
    )
    if transpose_out:
        out_arr = out_arr.T
    return out_arr.reshape(out_shape)


def _horizontal_masked_regular_kernel_single_prepared(
    field: np.ndarray,
    nloen_i32: np.ndarray,
    src_lats_rad: np.ndarray,
    flat_tgt_lats_rad: np.ndarray,
    flat_tgt_lons_rad: np.ndarray,
    target_shape: tuple[int, ...],
    *,
    normalized_method: str,
    monotonic: bool,
    kslwide: int,
    flat_src_mask: np.ndarray | None,
    flat_tgt_mask: np.ndarray | None,
    missing_value: float | None,
    fallback_radius: int,
    fill_value: float,
    missing_mode: str = "renormalize",
    polar_mode: str = "slextpol",
) -> np.ndarray:
    return _call_prepared_kernel(
        "horizontal_masked_regular_kernel",
        field,
        nloen_i32,
        src_lats_rad,
        flat_tgt_lats_rad,
        flat_tgt_lons_rad,
        normalized_method,
        _strict_binary_flag(monotonic, name="monotonic"),
        int(kslwide),
        flat_src_mask,
        flat_tgt_mask,
        None if missing_value is None else float(missing_value),
        int(fallback_radius),
        float(fill_value),
        str(missing_mode),
        str(polar_mode),
        dtype=field.dtype,
        out_shape=target_shape,
    )


def _horizontal_regular_kernel_single_prepared(
    field: np.ndarray,
    nloen_i32: np.ndarray,
    src_lats_rad: np.ndarray,
    flat_tgt_lats_rad: np.ndarray,
    flat_tgt_lons_rad: np.ndarray,
    target_shape: tuple[int, ...],
    *,
    normalized_method: str,
    monotonic: bool,
    normalized_polar: str,
) -> np.ndarray:
    return _call_prepared_kernel(
        "horizontal_regular_kernel",
        field,
        nloen_i32,
        src_lats_rad,
        flat_tgt_lats_rad,
        flat_tgt_lons_rad,
        normalized_method,
        _strict_binary_flag(monotonic, name="monotonic"),
        normalized_polar,
        dtype=field.dtype,
        out_shape=target_shape,
    )


def _horizontal_halo_kernel_single_prepared(
    field: np.ndarray,
    nloen_i32: np.ndarray,
    src_lats_rad: np.ndarray,
    flat_tgt_lats_rad: np.ndarray,
    flat_tgt_lons_rad: np.ndarray,
    target_shape: tuple[int, ...],
    *,
    normalized_method: str,
    kslwide: int,
) -> np.ndarray:
    return _call_prepared_kernel(
        "horizontal_halo_kernel",
        field,
        nloen_i32,
        src_lats_rad,
        flat_tgt_lats_rad,
        flat_tgt_lons_rad,
        normalized_method,
        int(kslwide),
        dtype=field.dtype,
        out_shape=target_shape,
    )


def _horizontal_masked_regular_kernel_batch_prepared(
    fields: np.ndarray,
    nloen_i32: np.ndarray,
    src_lats_rad: np.ndarray,
    flat_tgt_lats_rad: np.ndarray,
    flat_tgt_lons_rad: np.ndarray,
    target_shape: tuple[int, ...],
    *,
    normalized_method: str,
    monotonic: bool,
    kslwide: int,
    flat_src_mask: np.ndarray | None,
    flat_tgt_mask: np.ndarray | None,
    missing_value: float | None,
    fallback_radius: int,
    fill_value: float,
    missing_mode: str = "renormalize",
    polar_mode: str = "slextpol",
) -> np.ndarray:
    return _call_prepared_kernel(
        "horizontal_masked_regular_kernel_batch",
        fields,
        nloen_i32,
        src_lats_rad,
        flat_tgt_lats_rad,
        flat_tgt_lons_rad,
        normalized_method,
        _strict_binary_flag(monotonic, name="monotonic"),
        int(kslwide),
        flat_src_mask,
        flat_tgt_mask,
        None if missing_value is None else float(missing_value),
        int(fallback_radius),
        float(fill_value),
        str(missing_mode),
        str(polar_mode),
        dtype=fields.dtype,
        out_shape=(fields.shape[0],) + target_shape,
    )


def _horizontal_regular_kernel_batch_prepared(
    fields: np.ndarray,
    nloen_i32: np.ndarray,
    src_lats_rad: np.ndarray,
    flat_tgt_lats_rad: np.ndarray,
    flat_tgt_lons_rad: np.ndarray,
    target_shape: tuple[int, ...],
    *,
    normalized_method: str,
    monotonic: bool,
    normalized_polar: str,
) -> np.ndarray:
    return _call_prepared_kernel(
        "horizontal_regular_kernel_batch_field_major",
        fields,
        nloen_i32,
        src_lats_rad,
        flat_tgt_lats_rad,
        flat_tgt_lons_rad,
        normalized_method,
        _strict_binary_flag(monotonic, name="monotonic"),
        normalized_polar,
        dtype=fields.dtype,
        out_shape=(fields.shape[0],) + target_shape,
    )


def _horizontal_halo_kernel_batch_prepared(
    fields: np.ndarray,
    nloen_i32: np.ndarray,
    src_lats_rad: np.ndarray,
    flat_tgt_lats_rad: np.ndarray,
    flat_tgt_lons_rad: np.ndarray,
    target_shape: tuple[int, ...],
    *,
    normalized_method: str,
    kslwide: int,
) -> np.ndarray:
    return _call_prepared_kernel(
        "horizontal_halo_kernel_batch",
        np.asfortranarray(fields.T, dtype=fields.dtype),
        nloen_i32,
        src_lats_rad,
        flat_tgt_lats_rad,
        flat_tgt_lons_rad,
        normalized_method,
        int(kslwide),
        dtype=fields.dtype,
        out_shape=(fields.shape[0],) + target_shape,
        transpose_out=True,
    )


def _resolve_missing_regular_axes(
    source_lats,
    source_lons,
    source_grid: str | GaussianGrid | RegularLatLonGrid | None,
):
    if (source_lats is None or source_lons is None) and source_grid is not None:
        parsed = (
            source_grid
            if isinstance(source_grid, (GaussianGrid, RegularLatLonGrid))
            else parse_grid(source_grid)
        )
        if isinstance(parsed, RegularLatLonGrid):
            g_lats, g_lons = _regular_latlon_axes_ro(parsed)
        elif isinstance(parsed, GaussianGrid):
            g_lats = _gaussian_latitudes_ecmwf_ro(parsed.nlat)
            g_lons = _regular_longitudes_ro(parsed.work_nlon)
        else:
            g_lats = grid_latitudes(parsed)
            g_lons = grid_longitudes(parsed)
        if source_lats is None:
            source_lats = g_lats
        if source_lons is None:
            source_lons = g_lons
    return source_lats, source_lons


def _prepare_horizontal_ext(
    values,
    *,
    source_lats,
    source_lons,
    source_pl,
    source_grid: str | GaussianGrid | RegularLatLonGrid | None,
    source_mask=None,
    batch: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray | None]:
    arr, val_dtype = _as_value_array(values)
    nloen = _resolve_nloen(source_pl=source_pl, source_grid=source_grid)
    if nloen is None:
        source_lats, source_lons = _resolve_missing_regular_axes(
            source_lats, source_lons, source_grid
        )
        src_lats = np.asarray(source_lats, dtype=np.float64)
        src_lons = np.asarray(source_lons, dtype=np.float64)
        if src_lats.ndim != 1 or src_lons.ndim != 1:
            raise ValueError("source_lats and source_lons must be 1D arrays")
        if batch:
            if arr.ndim == 2:
                arr = arr.reshape((1,) + arr.shape)
            if arr.ndim != 3 or arr.shape[-2:] != (src_lats.size, src_lons.size):
                raise ValueError(
                    "regular batch values must have shape "
                    f"(nfields, {src_lats.size}, {src_lons.size}), got {arr.shape}"
                )
        elif arr.shape != (src_lats.size, src_lons.size):
            raise ValueError(
                "regular values must have shape "
                f"{(src_lats.size, src_lons.size)}, got {arr.shape}"
            )
        arr_norm, norm_lats, lon0, norm_mask = _normalize_regular_coords_and_values(
            arr, src_lats, src_lons, source_mask=source_mask
        )
        nlat_n, nlon_n = arr_norm.shape[-2], arr_norm.shape[-1]
        if batch:
            nfields = arr_norm.shape[0]
            data = np.ascontiguousarray(arr_norm, dtype=val_dtype).reshape(
                (nfields, nlat_n * nlon_n)
            )
            flat_mask = None
            if norm_mask is not None:
                flat_mask = (
                    np.ascontiguousarray(norm_mask, dtype=bool).reshape(-1)
                    if norm_mask.ndim == 2
                    else np.ascontiguousarray(norm_mask, dtype=bool).reshape(
                        (nfields, nlat_n * nlon_n)
                    )
                )
        else:
            data = np.ascontiguousarray(arr_norm, dtype=val_dtype).reshape(-1)
            flat_mask = (
                None
                if norm_mask is None
                else np.ascontiguousarray(norm_mask, dtype=bool).reshape(-1)
            )
        return data, np.full(nlat_n, nlon_n, dtype=np.int32), norm_lats, lon0, flat_mask

    if batch:
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if arr.ndim != 2:
            raise ValueError(
                "packed reduced batch values must have shape (nfields, nsrc_points)"
            )
    elif arr.ndim != 1:
        raise ValueError("packed reduced values must be a 1D array")
    expected_pts = (
        source_grid.size
        if (source_pl is None and isinstance(source_grid, GaussianGrid))
        else int(nloen.sum())
    )
    if arr.shape[-1] != expected_pts:
        if batch:
            raise ValueError(
                f"packed batch has {arr.shape[1]} points per field, expected {expected_pts}"
            )
        raise ValueError(f"packed field has {arr.size} points, expected {expected_pts}")
    src_lats = (
        _gaussian_latitudes_ecmwf_ro(nloen.size)
        if source_lats is None
        else np.asarray(source_lats, dtype=np.float64)
    )
    if src_lats.ndim != 1 or src_lats.size != nloen.size:
        raise ValueError("source_lats must have one latitude per source row")
    flat_mask = None
    if source_mask is not None:
        if batch:
            mask_arr = coerce_bool_mask(source_mask, name="source_mask")
            if (
                mask_arr.ndim == 1 and mask_arr.size == arr.shape[1]
            ) or mask_arr.shape == arr.shape:
                flat_mask = mask_arr
            else:
                raise ValueError(
                    f"source_mask shape {mask_arr.shape} incompatible with batch shape {arr.shape}"
                )
        else:
            mask_arr = coerce_bool_mask(source_mask, name="source_mask").reshape(-1)
            if mask_arr.size != arr.size:
                raise ValueError(
                    f"source_mask has {mask_arr.size} points, expected {arr.size}"
                )
            flat_mask = mask_arr
    return np.ascontiguousarray(arr, dtype=val_dtype), nloen, src_lats, 0.0, flat_mask


def _prepare_horizontal_rows_ext(
    values,
    *,
    source_lats,
    source_lons,
    source_pl,
    source_grid: str | GaussianGrid | RegularLatLonGrid | None,
    source_mask=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray | None]:
    return _prepare_horizontal_ext(
        values,
        source_lats=source_lats,
        source_lons=source_lons,
        source_pl=source_pl,
        source_grid=source_grid,
        source_mask=source_mask,
        batch=False,
    )


def _prepare_horizontal_row_batch_ext(
    values,
    *,
    source_lats,
    source_lons,
    source_pl,
    source_grid: str | GaussianGrid | RegularLatLonGrid | None,
    source_mask=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray | None]:
    return _prepare_horizontal_ext(
        values,
        source_lats=source_lats,
        source_lons=source_lons,
        source_pl=source_pl,
        source_grid=source_grid,
        source_mask=source_mask,
        batch=True,
    )


def _prepare_horizontal_rows(
    values,
    *,
    source_lats,
    source_lons,
    source_pl,
    source_grid: str | GaussianGrid | RegularLatLonGrid | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    field, nloen, src_lats, _, _ = _prepare_horizontal_rows_ext(
        values,
        source_lats=source_lats,
        source_lons=source_lons,
        source_pl=source_pl,
        source_grid=source_grid,
    )
    return field, nloen, src_lats


def _prepare_horizontal_row_batch(
    values,
    *,
    source_lats,
    source_lons,
    source_pl,
    source_grid: str | GaussianGrid | RegularLatLonGrid | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    fields, nloen, src_lats, _, _ = _prepare_horizontal_row_batch_ext(
        values,
        source_lats=source_lats,
        source_lons=source_lons,
        source_pl=source_pl,
        source_grid=source_grid,
    )
    return fields, nloen, src_lats


def _regular_stencil_safe_mask(
    target_lats: np.ndarray, source_lats: np.ndarray
) -> np.ndarray:
    if source_lats.size < 5:
        return np.zeros(target_lats.shape, dtype=bool)
    north = float(source_lats[2])
    south = float(source_lats[-3])
    return (target_lats <= north) & (target_lats >= south)


def _resolve_nloen(
    *, source_pl, source_grid: str | GaussianGrid | RegularLatLonGrid | None
) -> np.ndarray | None:
    if source_pl is not None:
        nloen = _as_c_i32_1d(source_pl, name="source_pl")
        if nloen.size == 0 or np.any(nloen <= 0):
            raise FullposArgumentError("source_pl must contain positive row lengths")
        return nloen
    if source_grid is None:
        return None
    grid = (
        source_grid
        if isinstance(source_grid, (GaussianGrid, RegularLatLonGrid))
        else parse_grid(source_grid)
    )
    if not isinstance(grid, GaussianGrid) or grid.pl is None:
        return None
    return _native_pl_i32(grid)


def _default_pwxy(kfproma: int, pwxy, dtype: np.dtype = _FLOAT64_DTYPE) -> np.ndarray:
    if pwxy is None:
        return np.zeros((kfproma, 12), dtype=dtype, order="F")
    return _as_fortran_float(pwxy, dtype, name="pwxy")


def _default_int_array(
    values, size: int, fill: int, *, name: str = "array"
) -> np.ndarray:
    if values is None:
        return np.full(size, fill, dtype=np.int32)
    return _as_fortran_i32(values, name=name)


def _infer_kfields(*candidates) -> int:
    for candidate in candidates:
        if candidate is not None:
            arr = np.asarray(candidate)
            if arr.ndim >= 1:
                return int(arr.shape[0])
    return 1


def _normalize_regular_method(method: str) -> str:
    normalized = str(method).lower().replace("-", "_")
    aliases = {
        "linear": "bilinear",
        "4": "bilinear",
        "fpint4": "bilinear",
        "fpint4x": "bilinear",
        "12": "quadratic12",
        "quadratic": "quadratic12",
        "fpint12": "quadratic12",
        "bicubic_qm": "cubic_qm",
        "laqmlimiter": "cubic_qm",
        "cubic": "cubic_qm",
        "bicubic": "cubic_qm",
        "laitri_weno": "weno",
        "cubic_weno": "weno",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in {"bilinear", "quadratic12", "cubic_qm", "weno"}:
        raise ValueError(
            "method must be 'bilinear'/'fpint4', 'quadratic12'/'fpint12', 'cubic_qm', or 'weno'"
        )
    return normalized


def _normalize_polar_mode(polar_mode: str) -> str:
    normalized = str(polar_mode).strip().lower().replace("-", "_")
    aliases = {
        "guard": "legacy",
        "default": "legacy",
        "across_pole": "slextpol",
        "polar": "slextpol",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in {"legacy", "slextpol"}:
        raise ValueError(
            f"polar_mode must be 'legacy' or 'slextpol', got {polar_mode!r}"
        )
    return normalized


def correct_surface_orography_kernel(
    source_orography,
    target_orography,
    *,
    sp=None,
    t2m=None,
    ts=None,
    q2m=None,
    rh2m=None,
    lapse_rate: float = -0.0065,
    orography_is_geopotential: bool = True,
    water_only: bool = False,
    clip_humidity: bool = True,
    rh_percent: bool = False,
    constants=None,
    surface_constants=None,
    moist_constants=None,
) -> dict[str, np.ndarray]:
    """Call native OpenIFS CY49R1 surface orography-difference corrections (lapse-rate/hydrostatic).

    Adjusts ``sp``, ``t2m``, ``ts``, ``q2m``, and/or ``rh2m`` for elevation mismatch
    between ``source_orography`` and ``target_orography`` (in ``m^2/s^2`` when
    ``orography_is_geopotential=True``, else meters), optionally restricting to
    ``water_only`` points and clipping supersaturated humidity.
    """
    fn = _load_native_fn("correct_surface_orography")
    return fn(
        source_orography,
        target_orography,
        sp=sp,
        t2m=t2m,
        ts=ts,
        q2m=q2m,
        rh2m=rh2m,
        lapse_rate=float(lapse_rate),
        orography_is_geopotential=bool(orography_is_geopotential),
        water_only=bool(water_only),
        clip_humidity=bool(clip_humidity),
        rh_percent=bool(rh_percent),
        constants=constants,
        surface_constants=surface_constants,
        moist_constants=moist_constants,
    )


def clip_physical_field_kernel(
    values,
    field_kind: str,
    *,
    lsm=None,
    surface_temperature=None,
    min_val: float | None = None,
    max_val: float | None = None,
    sea_val: float | None = None,
    threshold: float | None = None,
) -> np.ndarray:
    """Call native OpenIFS CY49R1 physical bounds and land/sea clipping on postprocessed fields.

    Enforces domain-specific bounds for ``field_kind`` (e.g. non-negative humidity/precip,
    ``[0, 1]`` cloud fraction, sea-surface freezing clamping via ``surface_temperature``
    and ``lsm``) without Python loops.
    """
    fn = _load_native_fn("clip_physical_field")
    return fn(
        values,
        str(field_kind),
        lsm=lsm,
        surface_temperature=surface_temperature,
        min_val=min_val,
        max_val=max_val,
        sea_val=sea_val,
        threshold=threshold,
    )


def fphor12_clip_kernel(
    values,
    korr: int,
    *,
    lsm=None,
    psea=None,
    pmin=None,
    pmax=None,
    pscal=None,
    ptt=None,
    default_lsm: float = 1.0,
    default_sea: float = 0.0,
    default_min: float = 0.0,
    default_max: float = float("inf"),
    default_scale: float = 1.0,
    default_threshold: float = 0.0,
) -> np.ndarray:
    """Call native OpenIFS CY49R1 ``FPHOR12`` post-interpolation corrector (``KORR=1..7``).

    Applies exact Fortran ``FPHOR12`` clipping/masking modes selected by integer ``korr``
    using optional ``lsm`` mask, ``psea`` fill, ``pmin``/``pmax`` envelopes, ``pscal``,
    and ``ptt`` threshold fields.
    """
    fn = _load_native_fn("fphor12_clip")
    return fn(
        values,
        int(korr),
        lsm=lsm,
        psea=psea,
        pmin=pmin,
        pmax=pmax,
        pscal=pscal,
        ptt=ptt,
        default_lsm=float(default_lsm),
        default_sea=float(default_sea),
        default_min=float(default_min),
        default_max=float(default_max),
        default_scale=float(default_scale),
        default_threshold=float(default_threshold),
    )


def diagnose_surface_achmt_kernel(
    t_low,
    q_low,
    u_low,
    v_low,
    ts,
    qs,
    z0m,
    z0h,
    *,
    z_low=None,
    p_surf=None,
    screen_height_t: float = 2.0,
    screen_height_u: float = 10.0,
    default_z_low: float = 10.0,
    default_p_surf: float = 101325.0,
    water_only: bool = False,
    constants=None,
    surface_constants=None,
    moist_constants=None,
) -> dict[str, np.ndarray]:
    """Call native OpenIFS ``FPACHMT`` Monin–Obukhov screen-level 2 m / 10 m diagnostics.

    Computes ``t2m``, ``q2m``, ``rh2m``, ``u10m``, and ``v10m`` from lowest model-level
    state ``(t_low, q_low, u_low, v_low)`` and surface boundary ``(ts, qs, z0m, z0h)``.
    """
    fn = _load_native_fn("diagnose_surface_achmt")
    return fn(
        t_low,
        q_low,
        u_low,
        v_low,
        ts,
        qs,
        z0m,
        z0h,
        z_low=z_low,
        p_surf=p_surf,
        screen_height_t=float(screen_height_t),
        screen_height_u=float(screen_height_u),
        default_z_low=float(default_z_low),
        default_p_surf=float(default_p_surf),
        water_only=bool(water_only),
        constants=constants,
        surface_constants=surface_constants,
        moist_constants=moist_constants,
    )


def diagnose_sim_ref_max_kernel(
    reflectivity,
    geopotential,
    *,
    orography=None,
    max_height_m: float = 3000.0,
    gravity: float = 9.80665,
    geopotential_is_geopotential: bool = True,
    orography_is_geopotential: bool = True,
    clip_non_negative: bool = True,
    min_val: float = 0.0,
    axis: int = -1,
) -> np.ndarray:
    """Call native OpenIFS CY50R1 ``GPPSIMRX`` + ``FPCORDYN`` ``SREX`` max reflectivity kernel."""
    fn = _load_native_fn("diagnose_sim_ref_max")
    return fn(
        reflectivity,
        geopotential,
        orography=orography,
        max_height_m=float(max_height_m),
        gravity=float(gravity),
        geopotential_is_geopotential=bool(geopotential_is_geopotential),
        orography_is_geopotential=bool(orography_is_geopotential),
        clip_non_negative=bool(clip_non_negative),
        min_val=float(min_val),
        axis=int(axis),
    )


def diagnose_simulated_reflectivity_kernel(
    temperature,
    pressure,
    *,
    specific_humidity=None,
    cloud_liquid=None,
    rain=None,
    cloud_ice=None,
    snow=None,
    graupel=None,
    r_moist=None,
    compute_mmh: bool = True,
    compute_dbz: bool = True,
    config=None,
) -> dict[str, np.ndarray]:
    """Call native OpenIFS CY50R1 ``GPPRS0D`` density-corrected simulated reflectivity kernel."""
    fn = _load_native_fn("diagnose_simulated_reflectivity")
    return fn(
        temperature,
        pressure,
        specific_humidity=specific_humidity,
        cloud_liquid=cloud_liquid,
        rain=rain,
        cloud_ice=cloud_ice,
        snow=snow,
        graupel=graupel,
        r_moist=r_moist,
        compute_mmh=bool(compute_mmh),
        compute_dbz=bool(compute_dbz),
        config=config,
    )


def rotate_vector_field_kernel(
    u,
    v,
    cos_alpha,
    sin_alpha,
    *,
    inverse: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Call native OpenIFS ``FPGEO``/``FPTENSOR`` 2D vector rotation by local meridian angles.

    Forward (``inverse=False``) transforms geographic ``(u, v)`` into target
    grid-relative ``(u_rot, v_rot)`` (``u_rot = u * cos_alpha + v * sin_alpha``,
    ``v_rot = -u * sin_alpha + v * cos_alpha``); ``inverse=True`` transforms
    grid-relative components back to geographic ``(u_geo, v_geo)``.
    """
    fn = _load_native_fn("rotate_vector_field")
    return fn(u, v, cos_alpha, sin_alpha, inverse=bool(inverse))


def rotate_tensor_field_kernel(
    t11,
    t12,
    t22,
    cos_alpha,
    sin_alpha,
    *,
    inverse: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Call native OpenIFS ``FPTENSOR`` 2nd-order symmetric tensor ``(t11, t12, t22)`` rotation.

    Rotates symmetric stress/flux tensors (e.g. momentum flux or strain rate) by
    ``2 * alpha`` using ``(cos_alpha, sin_alpha)``; see :func:`rotate_vector_field_kernel`.
    """
    fn = _load_native_fn("rotate_tensor_field")
    return fn(t11, t12, t22, cos_alpha, sin_alpha, inverse=bool(inverse))


def projected_grid_latlon_and_rotation_kernel(*args, **kwargs):
    """Call native Pure-Rust regional projection geometry & meridian rotation evaluator."""
    fn = _load_native_fn("projected_grid_latlon_and_rotation")
    return fn(*args, **kwargs)


def projected_grid_forward_kernel(*args, **kwargs):
    """Call native Pure-Rust regional projection forward coordinate mapper."""
    fn = _load_native_fn("projected_grid_forward")
    return fn(*args, **kwargs)


def _normalize_halo_method(method: str) -> str:
    normalized = str(method).lower().replace("-", "_")
    aliases = {
        "nearest_neighbour": "nearest",
        "nearest_neighbor": "nearest",
        "fpnear": "nearest",
        "nn": "nearest",
        "avg": "average",
        "fpavg": "average",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in {"nearest", "average"}:
        raise ValueError("method must be 'nearest'/'fpnear' or 'average'/'fpavg'")
    return normalized


def _normalize_any_method(method: str) -> str:
    normalized = str(method).lower().replace("-", "_")
    aliases = {
        "linear": "bilinear",
        "4": "bilinear",
        "fpint4": "bilinear",
        "fpint4x": "bilinear",
        "12": "quadratic12",
        "quadratic": "quadratic12",
        "fpint12": "quadratic12",
        "fpint12_monotonic": "quadratic12",
        "monotonic": "quadratic12",
        "monotonic12": "quadratic12",
        "quadratic12_monotonic": "quadratic12",
        "nearest_neighbour": "nearest",
        "nearest_neighbor": "nearest",
        "fpnear": "nearest",
        "nn": "nearest",
        "avg": "average",
        "fpavg": "average",
        "masked_average": "average",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in {"bilinear", "quadratic12", "nearest", "average"}:
        raise ValueError(
            "method must be 'bilinear', 'quadratic12', 'nearest', or 'average'"
        )
    return normalized
