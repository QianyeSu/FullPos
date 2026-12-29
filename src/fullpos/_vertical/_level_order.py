"""Shared detection of reversed (bottom-to-top) vertical level ordering."""

from __future__ import annotations

from typing import Any

import numpy as np


def hybrid_levels_reversed(ak: Any, bk: Any, ps: Any = None) -> bool:
    """Return ``True`` when hybrid level index 0 is the bottom (pressure decreases with index).

    The top-minus-bottom half-level pressure ``Δak + Δbk * ps`` is linear in ``ps``, so its
    sign over all finite positive columns follows from the valid ``ps`` extrema. Columns
    that disagree raise ``ValueError``. Non-finite or non-positive masked ``ps`` entries
    (``NaN``, ``±inf``, ``<= 0``) are ignored so streaming direction matches native tolerant
    accumulators. Without finite positive ``ps`` the coefficients alone decide (``bk`` first,
    ``ak`` as the tie-breaker).
    """
    ak_arr = np.asarray(ak, dtype=np.float64)
    bk_arr = np.asarray(bk, dtype=np.float64)
    d_ak = float(ak_arr[0] - ak_arr[-1])
    d_bk = float(bk_arr[0] - bk_arr[-1])
    ps_vals = None if ps is None else np.asarray(ps, dtype=np.float64).ravel()
    valid = None if ps_vals is None else ps_vals[np.isfinite(ps_vals) & (ps_vals > 0.0)]
    if valid is None or valid.size == 0:
        return bool(d_bk > 0.0 or (d_bk == 0.0 and d_ak > 0.0))
    spans = (d_ak + d_bk * float(valid.min()), d_ak + d_bk * float(valid.max()))
    if spans[0] > 0.0 and spans[1] > 0.0:
        return True
    if spans[0] < 0.0 and spans[1] < 0.0:
        return False
    if spans[0] == 0.0 and spans[1] == 0.0:
        return False
    if (spans[0] > 0.0) != (spans[1] > 0.0) and min(spans) < 0.0 < max(spans):
        raise ValueError(
            "hybrid level ordering differs across columns of surface_pressure; "
            "cannot determine a single vertical direction"
        )
    return bool(max(spans) > 0.0)


def hybrid_stream_direction(ak: Any, bk: Any, ps: Any = None) -> str:
    """Return ``'top_down'`` for reversed (bottom-to-top) hybrid levels, else ``'bottom_up'``."""
    return "top_down" if hybrid_levels_reversed(ak, bk, ps) else "bottom_up"


def pressure_levels_reversed(p: Any) -> bool:
    """Return ``True`` when 1D pressure decreases with level index."""
    p_arr = np.asarray(p, dtype=np.float64)
    if p_arr.ndim != 1 or p_arr.size < 2:
        return False
    finite = p_arr[np.isfinite(p_arr)]
    if finite.size < 2:
        return False
    return bool(finite[0] > finite[-1])
