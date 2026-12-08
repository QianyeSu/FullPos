"""Shared hybrid sigma-pressure coordinate and ``GRIB_pv``/``lnsp`` helpers.

Keeps ``xarray`` unloaded on pure-NumPy code paths via ``_xarray_compat``.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .._xarray_compat import import_xarray, is_dataset

if TYPE_CHECKING:
    import xarray as xr


def _coefficients_from_grib_pv(pv) -> tuple[np.ndarray, np.ndarray]:
    """Split ``GRIB_pv`` metadata into native C-contiguous A and B half-level arrays."""
    arr = np.asarray(pv, dtype=np.float64).reshape(-1)
    if arr.size == 0 or arr.size % 2 != 0:
        raise ValueError("GRIB_pv must contain an even number of A/B half-level coefficients")
    half = arr.size // 2
    return (
        np.ascontiguousarray(arr[:half], dtype=np.float64).copy(),
        np.ascontiguousarray(arr[half:], dtype=np.float64).copy(),
    )


def _parse_hybrid_coeffs(
    source,
    *,
    min_len: int = 2,
    allow_path: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Load hybrid A/B coefficient arrays from a tuple, Dataset, or NetCDF/GRIB path."""
    if isinstance(source, tuple) and len(source) == 2:
        ak = np.asarray(source[0], dtype=np.float64).reshape(-1)
        bk = np.asarray(source[1], dtype=np.float64).reshape(-1)
    else:
        if is_dataset(source):
            ds = source
            should_close = False
        elif allow_path and isinstance(source, (str, Path)):
            xr = import_xarray()
            ds = xr.open_dataset(Path(source))
            should_close = True
        else:
            raise TypeError(
                "hybrid_coefficients must be a (ak, bk) tuple, xarray.Dataset, or NetCDF/GRIB path"
            )
        try:
            if "hyai" in ds and "hybi" in ds:
                ak = np.asarray(ds["hyai"].values, dtype=np.float64).reshape(-1)
                bk = np.asarray(ds["hybi"].values, dtype=np.float64).reshape(-1)
            elif "a" in ds and "b" in ds:
                ak = np.asarray(ds["a"].values, dtype=np.float64).reshape(-1)
                bk = np.asarray(ds["b"].values, dtype=np.float64).reshape(-1)
            else:
                raise ValueError("hybrid_coefficients must provide hyai/hybi or a/b variables")
        finally:
            if should_close:
                ds.close()

    if min_len > 0 and (ak.shape != bk.shape or ak.size < min_len):
        raise ValueError(
            f"hybrid coefficients must have matching lengths >= {min_len}, got {ak.size} and {bk.size}"
        )
    return np.ascontiguousarray(ak, dtype=np.float64), np.ascontiguousarray(bk, dtype=np.float64)


def _coefficients_from_source(source) -> tuple[np.ndarray, np.ndarray]:
    return _parse_hybrid_coeffs(source, min_len=0, allow_path=True)


def _select_hybrid_coefficients_for_levels(
    obj: xr.DataArray,
    *,
    hybrid_dim: str,
    ak: np.ndarray,
    bk: np.ndarray,
    expected_half_levels: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Select matching half-level coefficients for a contiguous level subset."""
    if ak.size == expected_half_levels and bk.size == expected_half_levels:
        return ak, bk
    if ak.size != bk.size or hybrid_dim not in obj.coords:
        return ak, bk
    coord = np.asarray(obj.coords[hybrid_dim].values)
    if coord.size + 1 != expected_half_levels:
        return ak, bk
    try:
        levels = coord.astype(np.int64)
    except (TypeError, ValueError):
        return ak, bk
    if not np.allclose(coord, levels):
        return ak, bk
    if levels.size == 0 or not np.array_equal(
        np.diff(levels), np.ones(levels.size - 1, dtype=np.int64)
    ):
        return ak, bk

    candidates = []
    lvl_min = int(np.min(levels))
    lvl_max = int(np.max(levels))
    if lvl_min >= 1:
        candidates.append((lvl_min - 1, lvl_max + 1))
    if lvl_min >= 0:
        candidates.append((lvl_min, lvl_max + 2))
    for start, stop in candidates:
        if start >= 0 and stop <= ak.size and stop - start == expected_half_levels:
            return ak[start:stop].copy(), bk[start:stop].copy()
    return ak, bk


def _select_hybrid_subset(
    obj: xr.DataArray,
    *,
    vertical_dim: str,
    ak: np.ndarray,
    bk: np.ndarray,
    expected_half: int,
) -> tuple[np.ndarray, np.ndarray]:
    return _select_hybrid_coefficients_for_levels(
        obj,
        hybrid_dim=vertical_dim,
        ak=ak,
        bk=bk,
        expected_half_levels=expected_half,
    )


def _is_lnsp_dataarray(da: xr.DataArray) -> bool:
    name = str(getattr(da, "name", None) or "").lower()
    short_name = str(getattr(da, "attrs", {}).get("GRIB_shortName", "")).lower()
    return name == "lnsp" or short_name == "lnsp"


def _normalize_surface_pressure(
    ps: xr.DataArray,
    *,
    update_attrs: bool = True,
) -> xr.DataArray:
    """Convert ``lnsp`` to ``sp`` before handing the field to native FULLPOS."""
    if _is_lnsp_dataarray(ps):
        xr = import_xarray()
        out = xr.apply_ufunc(np.exp, ps)
        out.name = "sp"
        if update_attrs:
            out.attrs = dict(ps.attrs)
            out.attrs["GRIB_shortName"] = "sp"
            out.attrs["long_name"] = "surface pressure"
            out.attrs["units"] = "Pa"
        return out
    return ps


__all__ = [
    "_coefficients_from_grib_pv",
    "_coefficients_from_source",
    "_is_lnsp_dataarray",
    "_normalize_surface_pressure",
    "_parse_hybrid_coeffs",
    "_select_hybrid_coefficients_for_levels",
    "_select_hybrid_subset",
]
