from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from .._xarray_compat import import_xarray

if TYPE_CHECKING:
    import xarray as xr


def metric_block(reference: Any, candidate: Any) -> dict[str, float | int]:
    """Return finite-point error metrics between two arrays.

    NaNs and infinities are ignored pairwise. This is useful for pressure-level
    interpolation because low pressure levels can be invalid at some terrain
    points when extrapolation is disabled.
    """
    ref = np.asarray(reference, dtype=np.float64)
    cand = np.asarray(candidate, dtype=np.float64)
    if ref.shape != cand.shape:
        raise ValueError(
            f"metric inputs must have matching shapes: {ref.shape} vs {cand.shape}"
        )
    mask = np.isfinite(ref) & np.isfinite(cand)
    count = int(mask.sum())
    if count == 0:
        return {
            "count": 0,
            "rmse": float("nan"),
            "mae": float("nan"),
            "max_abs": float("nan"),
            "bias": float("nan"),
        }
    diff = cand[mask] - ref[mask]
    return {
        "count": count,
        "rmse": float(np.sqrt(np.mean(diff**2))),
        "mae": float(np.mean(np.abs(diff))),
        "max_abs": float(np.max(np.abs(diff))),
        "bias": float(np.mean(diff)),
    }


def pressure_metric_summary(
    reference: xr.DataArray,
    candidate: xr.DataArray,
    *,
    level_dim: str | None = None,
) -> dict[str, Any]:
    """Compare two pressure-level fields and return overall/per-level metrics."""
    xr = import_xarray()
    ref, cand = xr.align(reference, candidate, join="exact")
    dim = level_dim or _find_pressure_level_dim(ref)
    summary: dict[str, Any] = {
        "overall": metric_block(ref.values, cand.values),
        "per_level": {},
    }
    if dim is None:
        return summary

    for index, level in enumerate(np.asarray(ref[dim].values)):
        key = _format_level_key(level)
        summary["per_level"][key] = metric_block(
            ref.isel({dim: index}).values,
            cand.isel({dim: index}).values,
        )
    return summary


def _find_pressure_level_dim(obj: xr.DataArray) -> str | None:
    for dim in ("isobaricInhPa", "plev", "pressure", "level"):
        if dim in obj.dims:
            return dim
    return None


def _format_level_key(value: Any) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number.is_integer():
        return str(int(number))
    return f"{number:g}"
