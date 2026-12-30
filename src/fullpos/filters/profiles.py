from __future__ import annotations

import numpy as np

from .._spectral_common import _infer_ntrunc_from_nspec2
from ..errors import FullposBackendError
from ..native import add_native_runtime_dir

_NATIVE_CESARO_PROFILE_FN = None


def _get_cesaro_profile_fn():
    global _NATIVE_CESARO_PROFILE_FN
    if _NATIVE_CESARO_PROFILE_FN is not None:
        return _NATIVE_CESARO_PROFILE_FN
    add_native_runtime_dir()
    try:
        from .. import _ectrans

        fn = getattr(_ectrans, "cesaro_filter_profile", None)
        if fn is not None:
            _NATIVE_CESARO_PROFILE_FN = fn
            return fn
    except Exception:
        pass
    try:
        from .. import _fullpos_rs

        fn = _fullpos_rs.cesaro_filter_profile
        _NATIVE_CESARO_PROFILE_FN = fn
        return fn
    except Exception as exc:
        raise FullposBackendError(
            "native FULLPOS/ECTRANS backend is required for cesaro_filter_profile"
        ) from exc


def cesaro_filter_profile(
    ntrunc: int,
    *,
    k: float = 2.0,
    tmin: int = 1,
) -> np.ndarray:
    """Return the ECMWF MIR ``CesaroSummationFilter`` 1D profile by total wavenumber.

    Matches ``ecmwf/mir`` ``src/mir/action/filter/CesaroSummationFilter.cc`` verbatim:

    - ``f[n] = 1.0`` for ``0 <= n < tmin``
    - ``f[n] = f[n - 1] * (ntrunc - n + 1) / (ntrunc - n + 1 + k)`` for ``tmin <= n <= ntrunc``

    Requires finite ``k >= 0.0`` and ``1 <= tmin <= ntrunc``.
    """
    fn = _get_cesaro_profile_fn()
    return np.asarray(fn(int(ntrunc), float(k), int(tmin)), dtype=np.float64)


def gaussian_filter_profile(
    ntrunc: int,
    *,
    cutoff: int | None = None,
    exponent: float = 1.0,
) -> np.ndarray:
    """Return the FULLPOS ``FPFILTER`` Gaussian profile by total wave number."""
    ntrunc = _validate_ntrunc(ntrunc)
    cutoff = ntrunc if cutoff is None else _validate_cutoff(cutoff, ntrunc)
    exp = float(exponent)
    if not np.isfinite(exp) or exp < 0.0:
        raise ValueError(
            f"gaussian filter exponent must be finite and >= 0.0, got {exponent!r}"
        )
    scale = min(ntrunc, cutoff)
    if scale <= 0:
        return np.ones(ntrunc + 1, dtype=np.float64)
    n = np.arange(ntrunc + 1, dtype=np.float64)
    return np.exp(-0.5 * exp * n**2 / float(scale * scale))


def low_pass_filter_profile(
    ntrunc: int,
    *,
    cutoff: int,
    selectivity: float = 1.0,
    exponent: float = 1.0,
) -> np.ndarray:
    """Return the FULLPOS ``FPFILTER`` low-pass/THX profile by total wave number."""
    ntrunc = _validate_ntrunc(ntrunc)
    cutoff = _validate_cutoff(cutoff, ntrunc)
    sel = float(selectivity)
    exp = float(exponent)
    if not np.isfinite(sel):
        raise ValueError(f"low-pass selectivity must be finite, got {selectivity!r}")
    if not np.isfinite(exp):
        raise ValueError(f"low-pass exponent must be finite, got {exponent!r}")
    n = np.arange(ntrunc + 1, dtype=np.float64)
    with np.errstate(over="ignore", invalid="ignore"):
        z = np.exp(-exp * sel)
        profile = 0.5 * (1.0 - np.tanh(z * (n - float(cutoff))))
    profile[cutoff] = 0.5
    return profile


def fpfilter_profile(
    ntrunc: int,
    *,
    kind: str = "gaussian",
    cutoff: int | None = None,
    selectivity: float = 1.0,
    low_pass_exponent: float = 1.0,
    gaussian_exponent: float = 1.0,
) -> np.ndarray:
    """Build a 1D FULLPOS-style profile indexed by total wave number."""
    normalized = _normalize_kind(kind)
    if normalized == "gaussian":
        return gaussian_filter_profile(
            ntrunc, cutoff=cutoff, exponent=gaussian_exponent
        )
    if cutoff is None:
        raise ValueError("cutoff is required for low-pass spectral filters")
    return low_pass_filter_profile(
        ntrunc,
        cutoff=cutoff,
        selectivity=selectivity,
        exponent=low_pass_exponent,
    )


def expand_profile_to_coefficients(profile: np.ndarray) -> np.ndarray:
    """Expand total-wave-number weights to ECTRANS real/imag coefficient weights."""
    weights = np.asarray(profile, dtype=np.float64)
    if weights.ndim != 1 or weights.size == 0:
        raise ValueError("profile must be a non-empty 1D array")
    ntrunc = weights.size - 1
    doubled = np.repeat(weights, 2)
    coeff_weights = np.empty((ntrunc + 1) * (ntrunc + 2), dtype=np.float64)
    pos = 0
    end = 2 * (ntrunc + 1)
    for m in range(ntrunc + 1):
        n_elems = end - 2 * m
        coeff_weights[pos : pos + n_elems] = doubled[2 * m :]
        pos += n_elems
    return coeff_weights


def infer_ntrunc_from_nspec2(nspec2: int) -> int:
    """Infer triangular truncation from an ECTRANS real-valued coefficient count."""
    return _infer_ntrunc_from_nspec2(
        nspec2,
        error_message="coefficient count is not a triangular spectral layout",
    )


def _normalize_kind(kind: str) -> str:
    normalized = str(kind).lower().replace("-", "_")
    aliases = {
        "classic": "gaussian",
        "gauss": "gaussian",
        "lowpass": "low_pass",
        "thx": "low_pass",
    }
    normalized = aliases.get(normalized, normalized)
    if normalized not in {"gaussian", "low_pass"}:
        raise ValueError("filter kind must be 'gaussian' or 'low_pass'")
    return normalized


def _validate_ntrunc(ntrunc: int) -> int:
    value = int(ntrunc)
    if value < 0:
        raise ValueError("ntrunc must be non-negative")
    return value


def _validate_cutoff(cutoff: int, ntrunc: int) -> int:
    value = int(cutoff)
    if value < 0 or value > ntrunc:
        raise ValueError(f"cutoff must be between 0 and {ntrunc}, got {cutoff}")
    return value
