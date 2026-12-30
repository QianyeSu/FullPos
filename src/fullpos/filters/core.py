"""Reusable diagonal spectral filter object for global ECTRANS coefficient space."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from .._grid_utils import _chunk_slices
from .._resource_budget import (
    OperatorCostProfile,
    resolve_slab_chunk_size,
    scoped_threads,
)
from .._xarray_compat import is_dask_array
from .profiles import (
    expand_profile_to_coefficients,
    fpfilter_profile,
    infer_ntrunc_from_nspec2,
)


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

    def apply_coefficients(
        self,
        coefficients,
        *,
        axis: int = -1,
        chunk_size: int | Literal["auto"] | None = "auto",
        num_threads: int | None = None,
    ) -> Any:
        """Multiply spectral coefficients along ``axis`` by this diagonal filter.

        Validates that ``coefficients.shape[axis] == self.nspec2`` and broadcasts
        the cached read-only weight vector without mutating the input array.
        Supports NumPy and Dask arrays with budget-aware slabbing.
        """
        is_dask = is_dask_array(coefficients)
        arr = coefficients if is_dask else np.asarray(coefficients)
        if arr.ndim == 0:
            raise ValueError("coefficients must have at least one dimension")
        coeff_axis = int(axis)
        if coeff_axis < 0:
            coeff_axis += arr.ndim
        if coeff_axis < 0 or coeff_axis >= arr.ndim:
            raise ValueError("axis is out of bounds")
        if arr.shape[coeff_axis] != self.nspec2:
            actual = infer_ntrunc_from_nspec2(arr.shape[coeff_axis])
            raise ValueError(
                f"filter is T{self.ntrunc}, but coefficients are T{actual}"
            )

        lead_dims = tuple(s for i, s in enumerate(arr.shape) if i != coeff_axis)
        nfields = 1 if not lead_dims else int(np.prod(lead_dims))
        op_profile = OperatorCostProfile(
            name="SpectralFilter.apply_coefficients",
            fixed_table_bytes=self.nspec2 * 8,
            scratch_bytes_per_unit=self.nspec2 * 8,
            optimal_min_batch=16,
            optimal_max_batch=64,
            batch_axis_kind="field",
        )
        eff_chunk_size = resolve_slab_chunk_size(
            max(1, nfields),
            self.nspec2,
            np.dtype(arr.dtype).itemsize,
            n_active_fields=2,
            chunk_size=chunk_size,
            operator=op_profile,
        )

        shape = [1] * arr.ndim
        shape[coeff_axis] = self.nspec2
        weights_ro = self._coefficient_weights_ro()
        weights_bc = weights_ro.reshape(shape)

        if is_dask:
            return arr * weights_bc

        with scoped_threads(num_threads):
            if nfields <= 1 or eff_chunk_size >= nfields or arr.ndim == 1:
                return arr * weights_bc
            out_dtype = np.result_type(arr.dtype, weights_ro.dtype)
            if coeff_axis == arr.ndim - 1 and arr.ndim == 2:
                out = np.empty(arr.shape, dtype=out_dtype)
                for start, stop in _chunk_slices(arr.shape[0], eff_chunk_size):
                    np.multiply(arr[start:stop], weights_bc, out=out[start:stop])
                return out
            moved = (
                arr if coeff_axis == arr.ndim - 1 else np.moveaxis(arr, coeff_axis, -1)
            )
            moved_lead = moved.shape[:-1]
            out_moved = np.empty(moved.shape, dtype=out_dtype)
            out_flat = out_moved.reshape((nfields, self.nspec2))
            w_row = weights_ro.reshape((1, self.nspec2))
            if len(moved_lead) == 1:
                for start, stop in _chunk_slices(nfields, eff_chunk_size):
                    np.multiply(moved[start:stop], w_row, out=out_flat[start:stop])
            else:
                for start, stop in _chunk_slices(nfields, eff_chunk_size):
                    for idx_i, flat_idx in enumerate(range(start, stop)):
                        np.multiply(
                            moved[np.unravel_index(flat_idx, moved_lead)],
                            weights_ro,
                            out=out_flat[start + idx_i],
                        )
            return (
                out_moved
                if coeff_axis == arr.ndim - 1
                else np.moveaxis(out_moved, -1, coeff_axis)
            )

    def apply(
        self,
        values,
        *,
        grid,
        axis=-1,
        chunk_size: int | Literal["auto"] | None = "auto",
        missing_policy="error",
        num_threads: int | None = None,
    ) -> np.ndarray:
        """Filter a grid-point field via single-pass fused ``spectral_filter_fused``.

        Truncates at ``self.ntrunc`` and preserves leading non-horizontal
        dimensions without materializing an intermediate full-3D spectral array.
        """
        from .spectral import spectral_filter_fused

        return spectral_filter_fused(
            values,
            grid=grid,
            ntrunc=self.ntrunc,
            filter_kind=self,
            axis=axis,
            chunk_size=chunk_size,
            missing_policy=missing_policy,
            num_threads=num_threads,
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
