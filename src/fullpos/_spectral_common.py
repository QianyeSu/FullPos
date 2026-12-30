"""Shared Gaussian spectral validation, truncation, and grid-resolution helpers."""

from __future__ import annotations

import math

import numpy as np

from .grids import GaussianGrid, parse_grid


def _ensure_grid(
    grid: str | GaussianGrid,
    *,
    context: str = "spectral transforms",
) -> GaussianGrid:
    if isinstance(grid, GaussianGrid):
        return grid
    parsed = parse_grid(grid)
    if not isinstance(parsed, GaussianGrid):
        raise ValueError(f"{context} require a Gaussian grid, got {parsed!r}")
    return parsed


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
    allow_empty: bool = False,
    context: str = "spectral filtering",
    hint: str = "",
) -> None:
    arr = np.asarray(values)
    if arr.ndim != 2:
        raise ValueError("batch values must have shape (nfield, npoints)")
    if not allow_empty and arr.shape[0] == 0:
        raise ValueError("cannot filter an empty field batch")
    expected = grid.size
    if arr.shape[1] != expected:
        raise ValueError(
            f"batch fields have {arr.shape[1]} points, expected {expected}"
        )
    policy = _normalize_missing_policy(missing_policy)
    if policy == "error" and _has_nonfinite(arr):
        missing_count = int(arr.size - np.isfinite(arr).sum())
        suffix = f" {hint}" if hint else ""
        raise ValueError(
            f"{context} requires finite input; "
            f"found {missing_count} non-finite value(s) out of {arr.size}.{suffix} "
            "Pass missing_policy='ignore' only to preserve NaN-propagating behavior."
        )


def _nspec2_from_ntrunc(ntrunc: int) -> int:
    return (int(ntrunc) + 1) * (int(ntrunc) + 2)


def _infer_ntrunc_from_nspec2(
    coeff_count: int,
    *,
    error_message: str = "ntrunc is required when coefficient count is not triangular",
) -> int:
    count = int(coeff_count)
    if count <= 0:
        raise ValueError("coefficient count must be positive")
    root = (math.isqrt(1 + 4 * count) - 3) // 2
    if _nspec2_from_ntrunc(root) != count:
        raise ValueError(error_message)
    return root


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


def _default_ntrunc(
    source_grid: GaussianGrid,
    target_grid: GaussianGrid,
    ntrunc: int | None,
) -> int:
    if ntrunc is None:
        return min(source_grid.n - 1, target_grid.n - 1)
    value = int(ntrunc)
    max_ntrunc = min(
        _max_gaussian_ntrunc(source_grid), _max_gaussian_ntrunc(target_grid)
    )
    if value < 0 or value > max_ntrunc:
        raise ValueError(f"ntrunc must be between 0 and {max_ntrunc}, got {ntrunc}")
    return value


__all__ = [
    "_default_fit_ntrunc",
    "_default_ntrunc",
    "_ensure_grid",
    "_has_nonfinite",
    "_infer_ntrunc_from_nspec2",
    "_max_gaussian_ntrunc",
    "_normalize_missing_policy",
    "_nspec2_from_ntrunc",
    "_validate_grid_batch",
]
