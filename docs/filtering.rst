Spectral Filtering
==================

Backend Architecture
--------------------

Spectral filtering transforms fields through the standalone Pure-Rust ECMWF
OpenIFS CY49R1 ``ecTrans`` engine in ``fullpos-spectral`` (``fullpos._fullpos_rs``):

.. code-block:: text

   grid values -> spectral coefficients (DIR_TRANS) -> filter weights -> grid values (INV_TRANS)

Triangular Truncation Filter
----------------------------

``spectral_filter`` applies a lower triangular truncation and returns values on
the same Gaussian grid:

.. code-block:: python

   from fullpos import spectral_filter

   smooth = spectral_filter(
       ds["t"].isel(time=0),
       grid="O320",
       ntrunc=159,
       chunk_size=64,
   )

Generic Filter Profiles
-----------------------

``generic_spectral_filter`` applies FULLPOS-style diagonal wavenumber profiles
(``"gaussian"`` and ``"low_pass"``):

.. code-block:: python

   from fullpos import generic_spectral_filter

   filtered = generic_spectral_filter(
       values,
       grid="O320",
       filter_kind="gaussian",
       ntrunc=319,
       cutoff=160,
       axis=-1,
   )

Direct Coefficient Filtering & Filter I/O
-----------------------------------------

.. code-block:: python

   from fullpos import (
       filter_spectral_coefficients,
       load_spectral_filter,
       save_spectral_filter,
       spectral_fit,
   )

   coeffs = spectral_fit(values, grid="O320", ntrunc=319)
   filtered_coeffs = filter_spectral_coefficients(
       coeffs,
       filter_kind="low_pass",
       ntrunc=319,
       cutoff=160,
   )

   save_spectral_filter("filter.npz", spectral_filter_object)
   restored = load_spectral_filter("filter.npz")

Phase 3C — Native Fused ``FPFILTER`` & Schmidt Stretched-Geometry Filtering
---------------------------------------------------------------------------

``fullpos-spectral`` implements complete native OpenIFS CY49R1 ``FPFILTER`` /
``CPFPFILTER`` / ``SPOS`` filtering:

* **Single-pass fused filtering (``spectral_filter_fused``)**: executes
  ``LEDIR -> weight -> LEINV`` in-place in Rust without materializing full 3D
  intermediate spectral coefficient arrays in Python (automatically used by
  ``spectral_filter`` and ``generic_spectral_filter``).
* **Level-specific post-processing filters (``level_specific_spectral_filter``)**:
  applies per-level 2D spectral weight profiles over batched multi-level fields
  in a single fused pass.
* **Schmidt conformal stretched-geometry filtering**:
  ``StretchedSpectralFilter``, ``build_stretched_filter_matrix``, and
  ``apply_stretched_filter`` (backed by PyO3 ``build_stretched_filter_matrix``,
  ``apply_stretched_filter_spectral``, ``apply_stretched_filter_grid``, and
  ``stretched_filter_fused``) implement OpenIFS ``CPFPFILTER``/``SPOS``
  ``DILAT_CALC`` folded ``faer`` DGEMM dilation matrices with bounded LRU
  caching.

.. code-block:: python

   from fullpos import (
       apply_stretched_filter,
       build_stretched_filter_matrix,
       level_specific_spectral_filter,
       spectral_filter_fused,
   )

   # Single-pass fused Gaussian filter (zero intermediate Python coeff array)
   smooth = spectral_filter_fused(values, grid="O320", filter_kind="gaussian", ntrunc=319, cutoff=160)

   # Schmidt stretched-geometry filter (RSTRET = 2.0)
   stretched = build_stretched_filter_matrix(ntrunc=63, stretching_factor=2.0, filter_kind="gaussian", cutoff=32)
   out = apply_stretched_filter(values, stretched, grid="O64")

ECMWF MIR ``CesaroSummationFilter`` & ``Bandpass`` Filters
----------------------------------------------------------

``fullpos.filters`` also provides bit-exact Pure-Rust implementations of two
ECMWF MIR spherical-harmonic filters:

* **``cesaro_filter_profile`` & ``cesaro_summation_filter``** (ECMWF MIR
  ``filter.sh-cesaro-summation-filter``): computes
  ``f[n] = 1`` for ``n < tmin`` and
  ``f[n] = f[n - 1] * (T - n + 1) / (T - n + 1 + k)`` for ``tmin <= n <= T``,
  supporting both direct spectral coefficient scaling and single-pass fused
  grid-point filtering (plus ``xarray.DataArray``).
* **``bandpass_spectral_filter``** (ECMWF MIR ``filter.sh-bandpass``): exact
  ``(m, n)`` scale separation retaining ``min_m <= m <= max_m`` and
  ``min_n <= n <= max_n`` in spectral space or in a single fused
  band-restricted grid-point pass (skipping inactive zonal wavenumbers and
  Legendre degrees).

.. code-block:: python

   from fullpos import (
       bandpass_spectral_filter,
       cesaro_filter_profile,
       cesaro_summation_filter,
   )

   profile = cesaro_filter_profile(319, k=2.0, tmin=1)
   damped = cesaro_summation_filter(values, grid="O320", ntrunc=319, k=2.0, tmin=1)
   band = bandpass_spectral_filter(
       values, grid="O320", ntrunc=319, min_m=4, max_m=15, min_n=4, max_n=20
   )
