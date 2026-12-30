"""Strict boolean mask validation and coercion shared across Python wrappers.

Enforces the same contract as Rust PyO3 FFI (`rust/fullpos-py/src/ffi.rs`):
- Boolean arrays are accepted directly (zero-copy when already C-contiguous).
- Integer arrays (`i`, `u`) are accepted only when every element is binary (`0` or `1`);
  out-of-range integer values raise `ValueError`.
- Float (including `NaN`), complex, string, object, and other non-boolean/non-integer
  dtypes raise `TypeError` with guidance on explicit conversion.
"""

from __future__ import annotations

from functools import partial
from typing import Any

import numpy as np

from ._resource_budget import map_blocks_with_context
from .errors import FullposArgumentError, FullposTypeError


def coerce_bool_mask(mask: Any, *, name: str = "mask") -> np.ndarray[Any, Any]:
    """Validate and return a C-contiguous boolean ``ndarray`` matching Rust FFI rules.

    Preserves the zero-copy fast path when ``mask`` is already a C-contiguous
    ``np.ndarray`` with ``dtype == np.bool_``.
    """
    if isinstance(mask, np.ndarray):
        if mask.dtype == np.bool_:
            if mask.flags.c_contiguous:
                return mask
            return np.ascontiguousarray(mask, dtype=bool)
        arr = mask
    else:
        arr = np.asarray(mask)
        if arr.dtype == np.bool_:
            if arr.flags.c_contiguous:
                return arr
            return np.ascontiguousarray(arr, dtype=bool)

    kind = arr.dtype.kind
    if kind in ("i", "u"):
        if arr.size > 0:
            arr_min = int(np.min(arr))
            arr_max = int(np.max(arr))
            if arr_min < 0 or arr_max > 1:
                raise FullposArgumentError(
                    f"{name} integer mask values must be binary (0 or 1), "
                    f"got range {arr_min}..={arr_max}; "
                    "pass a boolean mask or convert explicitly (for example, mask != 0)"
                )
        return np.ascontiguousarray(arr, dtype=bool)

    raise FullposTypeError(
        f"{name} must be a boolean or binary (0/1) integer array, got dtype {arr.dtype}; "
        "convert float or NaN masks explicitly "
        "(for example, np.isfinite(mask) & (mask >= 0.5))"
    )


def validate_lazy_bool_mask_dtype(mask: Any, *, name: str = "mask") -> None:
    """Validate the dtype of a lazy (Dask) mask array at graph construction time.

    Rejects float (including potential ``NaN``), complex, string, and object dtypes
    immediately at graph construction time.
    """
    dt = np.dtype(mask.dtype)
    if dt.kind not in ("b", "i", "u"):
        raise FullposTypeError(
            f"{name} must be a boolean or binary (0/1) integer array, got dtype {dt}; "
            "convert float or NaN masks explicitly "
            "(for example, np.isfinite(mask) & (mask >= 0.5))"
        )


def coerce_lazy_bool_mask(mask: Any, *, name: str = "mask") -> Any:
    """Validate and lazily coerce a Dask mask array to ``bool`` matching eager rules.

    - If ``mask`` already has ``dtype == np.bool_``, returns ``mask`` unchanged
      (zero-copy / no-op fast path).
    - If ``mask`` has an integer dtype (``i`` or ``u``), maps chunks through
      :func:`coerce_bool_mask` via ``map_blocks`` so non-binary integer values
      raise ``ValueError`` upon evaluation instead of silently coercing to ``True``.
    - All other dtypes raise ``TypeError`` immediately at graph construction time.
    """
    validate_lazy_bool_mask_dtype(mask, name=name)
    if np.dtype(mask.dtype) == np.bool_:
        return mask
    return map_blocks_with_context(
        partial(coerce_bool_mask, name=name), mask, dtype=bool
    )
