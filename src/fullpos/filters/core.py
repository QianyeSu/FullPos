"""Reusable diagonal spectral filter object for global ECTRANS coefficient space."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..interpolation import DEFAULT_CHUNK_SIZE
from ..spectral import spectral_fit, spectral_synthesis
from .profiles import expand_profile_to_coefficients, fpfilter_profile, infer_ntrunc_from_nspec2


@dataclass(frozen=True)
class SpectralFilter:
    """Immutable diagonal spectral filter in global ECTRANS coefficient space.

    Stores a 1D per-total-wavenumber weight profile ``w[0..=ntrunc]`` and
    lazily caches its read-only expansion onto the ECTRANS triangular real/imag
    layout of length ``nspec2 = (ntrunc + 1) * (ntrunc + 2)``. Intended for
    unstretched global spheres (``rstret == 1.0``); for Schmidt-stretched
    filtering (``CPFPFILTER``/``SPOS``), use :func:`fullpos.spectral_filter`.
    """

    profile: np.ndarray
    kind: str = "custom"
    cutoff: int | None = None
    selectivity: float | None = None
    low_pass_exponent: float | None = None
    gaussian_exponent: float | None = None

    def __post_init__(self) -> None:
        """Validate and freeze the filter profile as float64."""
        profile = np.asarray(self.profile, dtype=np.float64)
        if profile.ndim != 1 or profile.size == 0:
            raise ValueError("profile must be a non-empty 1D array")
        object.__setattr__(self, "profile", profile.copy())

    @classmethod
    def gaussian(
        cls,
        ntrunc: int,
        *,
        cutoff: int | None = None,
        exponent: float = 1.0,
    ) -> SpectralFilter:
        """Build an OpenIFS ``FPFILTER`` Gaussian profile (``LDBED = .FALSE.``).

        Weights follow ``w[n] = exp(-0.5 * exponent * n^2 / scale^2)`` with
        ``scale = min(ntrunc, cutoff)`` (defaulting ``cutoff`` to ``ntrunc``).
        """
        return cls(
            fpfilter_profile(
                ntrunc,
                kind="gaussian",
                cutoff=cutoff,
                gaussian_exponent=exponent,
            ),
            kind="gaussian",
            cutoff=cutoff,
            gaussian_exponent=float(exponent),
        )

    @classmethod
    def low_pass(
        cls,
        ntrunc: int,
        *,
        cutoff: int,
        selectivity: float = 1.0,
        exponent: float = 1.0,
    ) -> SpectralFilter:
        """Build an OpenIFS ``FPFILTER`` low-pass / THX profile (``LDBED = .TRUE.``).

        Weights follow ``w[n] = 0.5 * (1.0 - tanh(exp(-exponent * selectivity) * (n - cutoff)))``
        with ``0 <= cutoff <= ntrunc``.
        """
        return cls(
            fpfilter_profile(
                ntrunc,
                kind="low_pass",
                cutoff=cutoff,
                selectivity=selectivity,
                low_pass_exponent=exponent,
            ),
            kind="low_pass",
            cutoff=int(cutoff),
            selectivity=float(selectivity),
            low_pass_exponent=float(exponent),
        )

    @classmethod
    def from_profile(cls, profile, *, kind: str = "custom") -> SpectralFilter:
        """Construct a custom filter from explicit total-wavenumber weights ``w[0..=ntrunc]``."""
        return cls(np.asarray(profile, dtype=np.float64), kind=str(kind))

    @property
    def ntrunc(self) -> int:
        """Triangular truncation implied by the profile length."""
        return int(self.profile.size - 1)

    @property
    def nspec2(self) -> int:
        """Number of real-valued ECTRANS coefficients for this truncation."""
        return (self.ntrunc + 1) * (self.ntrunc + 2)

    def _coefficient_weights_ro(self) -> np.ndarray:
        cached = self.__dict__.get("_cached_coeff_weights")
        if cached is None:
            cached = expand_profile_to_coefficients(self.profile)
            cached.setflags(write=False)
            object.__setattr__(self, "_cached_coeff_weights", cached)
        return cached

    @property
    def coefficient_weights(self) -> np.ndarray:
        """Return a writable copy of weights expanded to length ``nspec2`` in ECTRANS order."""
        return self._coefficient_weights_ro().copy()

    def apply_coefficients(self, coefficients, *, axis: int = -1) -> np.ndarray:
        """Multiply spectral coefficients along ``axis`` by this diagonal filter.

        Validates that ``coefficients.shape[axis] == self.nspec2`` and broadcasts
        the cached read-only weight vector without mutating the input array.
        """
        arr = np.asarray(coefficients)
        if arr.ndim == 0:
            raise ValueError("coefficients must have at least one dimension")
        coeff_axis = int(axis)
        if coeff_axis < 0:
            coeff_axis += arr.ndim
        if coeff_axis < 0 or coeff_axis >= arr.ndim:
            raise ValueError("axis is out of bounds")
        if arr.shape[coeff_axis] != self.nspec2:
            actual = infer_ntrunc_from_nspec2(arr.shape[coeff_axis])
            raise ValueError(f"filter is T{self.ntrunc}, but coefficients are T{actual}")
        shape = [1] * arr.ndim
        shape[coeff_axis] = self.nspec2
        return arr * self._coefficient_weights_ro().reshape(shape)

    def apply(
        self,
        values,
        *,
        grid,
        axis=-1,
        chunk_size=DEFAULT_CHUNK_SIZE,
        missing_policy="error",
    ) -> np.ndarray:
        """Filter a grid-point field via ``spectral_fit -> apply_coefficients -> spectral_synthesis``.

        Truncates at ``self.ntrunc`` and preserves leading non-horizontal
        dimensions; see :func:`fullpos.spectral.spectral_fit` for ``axis``,
        ``chunk_size``, and ``missing_policy`` semantics.
        """
        coeffs = spectral_fit(
            values,
            grid=grid,
            ntrunc=self.ntrunc,
            axis=axis,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
        )
        return spectral_synthesis(
            self.apply_coefficients(coeffs),
            grid=grid,
            ntrunc=self.ntrunc,
            axis=-1,
            chunk_size=chunk_size,
        )

    def to_metadata(self) -> dict:
        """Return a JSON-serializable metadata dictionary recording filter parameters and layout."""
        return {
            "version": 1,
            "kind": self.kind,
            "ntrunc": self.ntrunc,
            "cutoff": self.cutoff,
            "selectivity": self.selectivity,
            "low_pass_exponent": self.low_pass_exponent,
            "gaussian_exponent": self.gaussian_exponent,
            "layout": "ectrans_global_real_imag_by_total_wave_number",
        }
