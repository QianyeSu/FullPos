Spectral Regridding & Wind Synthesis
====================================

Backend Architecture
--------------------

Spectral transforms run on the standalone Pure-Rust ECMWF OpenIFS CY49R1
``ecTrans`` engine in ``fullpos-spectral`` (exposed through
``fullpos._fullpos_rs`` and the ``fullpos._ectrans`` compatibility shim). It
has zero external FIAT, Fortran ``ecTrans``, OpenBLAS, or ``skyborn-*``
dependencies.

Authentic ``ecTrans`` components implemented in Pure Rust:

* ``SUGAW`` / ``GAWL`` / ``CPLEDN``: double-precision Gauss-Legendre quadrature
  nodes, weights, and ``gaussian_latitudes_ecmwf``.
* ``SETUP_GEOM`` / ``PRE_SULEG``: wavenumber bounds (``NMEN``/``NDGLU``) for
  full, linear, quadratic, and cubic reduced Gaussian grids, plus ``RLAPDI``,
  ``RLAPIN``, and ``REPSNM`` using authentic OpenIFS ``YOMCST::RA = 6,371,229.0 m``.
* ``SUPOL`` / ``SULEG`` & ``LEINV`` / ``LEDIR``: Belousov 4-point recurrence in
  ``f64``, half-sphere symmetric/antisymmetric Legendre blocks, and ``faer``
  DGEMM execution with parallel tiled setup.
* ``FTINV`` / ``FTDIR``: cached per-ring ``realfft`` zonal FFT plans supporting
  arbitrary reduced Gaussian row lengths.
* ``VDTUV`` / ``UVTVD`` / ``SPNSDE`` / ``FSC``: spherical harmonic wind
  synthesis (``vordiv_synthesis``) and vorticity/divergence/horizontal scalar
  gradient diagnostics (``vector_scalar_diagnostics``).

Performance, Memory & Accuracy (Real 1979-01 ERA5 137L, 40-Core Linux HPC Node)
-------------------------------------------------------------------------------

Bounded field chunking (keeping intermediate Fourier scratch compact), half-sphere
Legendre storage, bounded LRU ``Arc<SpectralPlan>`` caching (evictable via
``clear_caches()``), GIL release (``py.detach``), and native ``f32``/``f64``
streaming deliver large speedups and memory savings over Fortran ``ecTrans``:

* ``spec_t_f64`` (``T639 -> F480``, 137L): ``14.77 s -> 1.095 s`` cold
  (**13.5x**), ``8.17 s -> 0.540 s`` warm (**15.1x**); peak RSS
  ``7,471.5 -> 3,304.5 MiB`` (**-55.8%**); ``max_abs = 2.81e-12 K``
  (``norm_rel = 9.00e-15``).
* ``spec_t_f32`` (native ``f32``): ``10.03 s -> 1.012 s`` cold (**9.9x**),
  ``8.61 s -> 0.478 s`` warm (**18.0x**); peak RSS ``7,687.4 -> 2,123.6 MiB``
  (**-72.4%**); ``max_abs = 1.53e-5 K`` (``norm_rel = 4.88e-8``).
* ``spec_vordiv_f64`` (``T639 -> F480``, 137L ``u, v``): ``24.42 s -> 1.660 s``
  cold (**14.7x**), ``17.82 s -> 1.197 s`` warm (**14.9x**); peak RSS
  ``14,128.8 -> 5,645.1 MiB`` (**-60.0%**); ``RA``-rescaled ``norm_rel <= 5.47e-12``.
* ``spec_vordiv_f32`` (native ``f32``): ``26.24 s -> 1.557 s`` cold (**16.8x**),
  ``19.35 s -> 1.239 s`` warm (**15.6x**); peak RSS ``14,562.6 -> 3,302.0 MiB``
  (**-77.3%**); ``RA``-rescaled ``norm_rel <= 4.38e-8``.

.. note::

   Legacy ``_ectrans.c`` did not call ``trans_set_radius(6371229.0)`` and
   therefore inherited the historical ``transi_module.F90`` default of
   ``6,371,220.0 m``. Pure-Rust uses the authentic OpenIFS CY49R1 radius
   ``YOMCST::RA = 6,371,229.0 m``.

Supported Grids & Usage
-----------------------

Supported Gaussian grids:

* ``O<N>`` octahedral reduced Gaussian grids (packed 1D fields).
* ``F<N>`` full regular Gaussian grids (``(latitude, longitude)`` fields).
* ``N<N>`` classic reduced or regular Gaussian grids (via ``GRIB_pl`` or regular alias).

Basic xarray Regridding
~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import xarray as xr
   from fullpos import Regridder, spectral_regrid

   ds = xr.open_dataset(
       "<path-to-o320-model-level-grib>",
       engine="gribx",
       backend_kwargs={
           "filter_by_keys": {"shortName": "t", "typeOfLevel": "hybrid"},
       },
   )

   out = spectral_regrid(ds["t"].isel(time=0), target_grid="O480", chunk_size="auto")

   regridder = Regridder("O320", "O480", chunk_size="auto")
   out2 = regridder.regrid_data_array(ds["t"].isel(time=0))

Explicit integer ``chunk_size`` (e.g. ``chunk_size=64``) and ``slab_dims``
remain supported alongside the planner-driven ``chunk_size="auto"`` default;
unconstrained contiguous transforms stay on the zero-overhead monolithic fast
path, while generator slabbing helpers
(:func:`~fullpos.iter_spectral_synthesis_slabs` and
:func:`~fullpos.iter_spectral_wind_synthesis_slabs`) stream large multi-level
spectral coefficients under tight :class:`~fullpos.ResourceBudget` limits
across Helmholtz (``helmholtz_decomposition``, ``fpuv2kp``), Schmidt, LAM
E-zone, Nabla operators, and spectral/frame filters.

Spectral Fit, Synthesis & Wind Synthesis
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from fullpos import spectral_fit, spectral_synthesis, spectral_wind_synthesis

   coeffs = spectral_fit(values, grid="O320", ntrunc=319, axis=-1)
   restored = spectral_synthesis(coeffs, grid="O320", ntrunc=319, axis=-1)
   u, v = spectral_wind_synthesis(vor_coeffs, div_coeffs, grid="F480", ntrunc=639)

The coefficient axis length is ``(ntrunc + 1) * (ntrunc + 2)`` matching ECMWF
``ecTrans`` real/imaginary packing.

Explicit ``ntrunc`` up to the Gaussian Transform Limit
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Backward-compatible default (``ntrunc=None``)**: defaults to
  ``grid.n - 1`` for single-grid transforms (``spectral_fit``,
  ``spectral_vordiv``, ``spectral_filter``, ``helmholtz_decomposition``,
  ``kinetic_energy_spectrum``, ``vertical_velocity``,
  ``diagnose_potential_vorticity``) and ``min(source_grid.n - 1,
  target_grid.n - 1)`` for ``spectral_regrid``.
* **Explicit ``ntrunc``**: any non-negative integer up to the Gaussian
  transform limit ``min(nlat - 1, max_nlon // 2 - 1)`` (where ``max_nlon =
  max(pl)`` or ``work_nlon``) is supported. For example, on ``F480``
  (``nlat=960, work_nlon=1920``), ``ntrunc=None`` uses ``T479`` while explicit
  ``ntrunc=639`` (``T639`` on ``F480``) runs natively up to ``T959``:

.. code-block:: python

   coeffs = spectral_fit(values, grid="F480", ntrunc=639)
   helm = helmholtz_decomposition(u_f480, v_f480, grid="F480", ntrunc=639)

Missing Values
~~~~~~~~~~~~~~

Global spectral transforms require finite input by default
(``missing_policy="error"``). Bitmap fields such as SST over land should use
masked horizontal surface interpolation instead.

Phase 4B — Helmholtz Decomposition, Wind Potentials (``FPUV2KP``) & Spectral Norms
----------------------------------------------------------------------------------

``fullpos-spectral`` provides single-pass, bounded-memory (``<= 96 MiB``
intermediate Fourier scratch), native ``f32``/``f64`` OpenIFS CY49R1 spectral
wind-potential and diagnostic transforms:

* **``spectral_vordiv``** (PyO3 ``uv_to_vordiv``): convert grid-point ``(u, v)``
  directly to spectral vorticity and divergence (supporting optional stretched
  map-factor ``GM`` / ``RSTRET`` scaling).
* **``spectral_streamfunction_velocity_potential``** & **``fpuv2kp``** (PyO3
  ``fpuv2kp_spectral``, ``streamfunction_velocity_potential``,
  ``fpuv2kp_grid``): invert the spherical Laplacian via
  ``RLAPIN[n] = -RA^2 / (n*(n+1))`` (``RA = 6,371,229.0 m``) to obtain
  streamfunction ``psi`` and velocity potential ``chi``.
* **``helmholtz_decomposition``** (PyO3 ``helmholtz_decomposition``): single-pass
  decomposition of ``(u, v)`` into requested subsets of rotational wind
  ``(u_rot, v_rot)``, divergent wind ``(u_div, v_div)``, ``psi``, ``chi``,
  ``vo``, ``div``, and kinetic energy ``ke``.
* **``spectral_norms``** (PyO3 ``spectral_norms``): ECMWF ``SPECNORM`` /
  ``FPSPNORMS`` total RMS, total energy, per-total-wavenumber ``n`` and
  per-zonal-wavenumber ``m`` spectra (with optional KE / Laplacian metric).
* **``kinetic_energy_spectrum``** (PyO3 ``kinetic_energy_spectrum_spectral``,
  ``kinetic_energy_spectrum_grid``): 2D total-wavenumber kinetic energy spectrum
  decomposing total ``E(n)`` into rotational ``E_psi(n)`` and divergent
  ``E_chi(n)`` components with exact Parseval conservation against global
  area-weighted ``0.5 * (u^2 + v^2)`` (single-pass fused gridpoint path avoids
  returning full-3D spectral arrays to Python).
* **``stretched_map_factor``** (PyO3 ``stretched_map_factor``): cancellation-free
  conformal Schmidt map factor ``M(mu') = 0.5 * (c*(1+mu') + (1-mu')/c)`` for
  ``RSTRET >= 1.0`` (``HPOS_DYN``).

ECMWF MIR Spectral Filters & Kinetic Energy Spectrum
----------------------------------------------------

.. code-block:: python

   from fullpos import (
       bandpass_spectral_filter,
       cesaro_filter_profile,
       cesaro_summation_filter,
       kinetic_energy_spectrum,
   )

   # 1. ECMWF MIR CesaroSummationFilter (Gibbs ringing suppression)
   weights = cesaro_filter_profile(319, k=2.0, tmin=1)
   smooth = cesaro_summation_filter(values, grid="O320", ntrunc=319, k=2.0, tmin=1)

   # 2. ECMWF MIR Bandpass filter (exact (m, n) wavenumber scale separation)
   synoptic = bandpass_spectral_filter(
       values, grid="O320", ntrunc=319, min_m=4, max_m=15, min_n=4, max_n=20
   )

   # 3. Rotational/divergent 2D wavenumber kinetic energy spectrum
   ke = kinetic_energy_spectrum(u, v, grid="O320", ntrunc=319)
   # ke["wavenumber"], ke["total"], ke["rotational"], ke["divergent"]

Limited-Area Model (LAM) Bi-Periodic Extension Zone (``E-zone``, ``FPGELZ0``)
-----------------------------------------------------------------------------

Non-periodic regional fields defined on a physical ``C+I`` (Central +
Intermediate) grid can be smoothly bi-periodicized onto a ``C+I+E`` domain via
Pure-Rust OpenIFS/ALADIN/HARMONIE ``FPGELZ0`` / ``EBI_GRID`` / ``EBOYD``
extension builders prior to 2D Bi-Fourier spectral transforms
(:class:`fullpos.spectral.LamSpectralTransform`):

* **``lam_extend_ezone``**: extends ``(..., ny, nx)`` NumPy arrays or
  ``xarray.DataArray`` objects using Boyd (2005) ``C^inf`` error-function
  (``method="boyd"``) or hyperbolic-tangent (``method="boyd_tanh"``) windowing,
  ``ecTrans`` ``ESEAM`` symmetric/antisymmetric SEAM mixing (``method="seam"`` /
  ``"eseam"``, with optional ``seam_width`` and ``seam_mix_scale``),
  authentic OpenIFS ``FPGELZ0`` ``C^1`` cubic Hermite spline
  (``method="spline"``), or Davies (1976) cosine-bell blending
  (``method="cosine"`` / ``"davies"``). Preserves the physical ``C+I`` interior
  bit-for-bit (``max_abs == 0.0``) and optionally selects even ``2^a 3^b 5^c``
  FFT-friendly ``C+I+E`` dimensions automatically (:func:`lam_next_fft_size`).
* **``lam_crop_ci_domain``**: Rayon-parallel inverse crop restoring the
  physical ``C+I`` subdomain (reading ``fullpos_ezone_*`` attributes
  automatically on ``xarray.DataArray`` inputs).
* **``LamSpectralTransform.with_ezone``**: constructs a ``C+I+E`` Bi-Fourier
  transform directly from a ``C+I`` grid with end-to-end non-periodic
  ``filter_ci``, ``derivatives_ci``, and ``vordiv_ci`` helpers.

.. code-block:: python

   from fullpos import LamSpectralTransform, lam_crop_ci_domain, lam_extend_ezone

   # Direct extend -> filter -> crop workflow (auto FFT-friendly C+I+E size)
   ext = lam_extend_ezone(field_ci, method="boyd")
   ci_again = lam_crop_ci_domain(ext, field_ci.shape[-2:])  # zero-arg for xarray

   # End-to-end non-periodic regional filtering, derivatives & vorticity/divergence
   lam = LamSpectralTransform.with_ezone(
       nx_ci=256, ny_ci=256, dx=2500.0, dy=2500.0, method="boyd"
   )
   smooth_ci = lam.filter_ci(field_ci, kind="gaussian", cutoff=0.75)
   df_dx, df_dy = lam.derivatives_ci(field_ci)
   vor_ci, div_ci = lam.vordiv_ci(u_ci, v_ci)

Tilted & Stretched Schmidt Spherical Harmonic Transforms (``RSTRET`` / ARPEGE)
------------------------------------------------------------------------------

``fullpos.schmidt`` implements full variable-resolution ARPEGE / OpenIFS Schmidt
conformal geometry with arbitrary stretching factor ``rstret >= 1.0`` and
tilted stretching pole ``(lon_p, lat_p)`` (matching ``RLOCEN`` / ``RMUCEN``,
where the standard unstretched/untilted global sphere is ``rstret=1.0, lon_p=0.0,
lat_p=90.0``):

* **``schmidt_coordinates``**: exact forward/inverse mapping between
  computational Gaussian coordinates ``(lon', lat')`` and geographic
  ``(lon, lat)``, together with the conformal Jacobian map factor ``M`` and
  local wind compass rotation ``(cos_alpha, sin_alpha)``.
* **``schmidt_map_factor``**: conformal map factor ``M`` on computational
  Gaussian grids (reducing identically to ``stretched_map_factor`` when
  ``lat_p=90.0``) or at arbitrary geographic/computational coordinates.
* **``schmidt_rotate_winds``**: unitary compass rotation between geographic
  ``(u, v)`` and computational ``(u', v')`` winds (with optional ``M``
  reduced-wind scaling).
* **``schmidt_spectral_fit`` & ``schmidt_spectral_synthesis``**: spherical
  harmonic transforms on tilted/stretched Gaussian grids (zero-overhead fast
  path when ``rstret=1.0, lat_p=90.0``) with optional ``M^p`` weighting and
  2D/1D geographic ``latitude``/``longitude`` coordinates on ``xarray`` outputs.
* **``schmidt_spectral_regrid`` & ``schmidt_spectral_regrid_vector``**: scalar
  and vector wind spectral regridding across arbitrary ``(grid, rstret, lon_p,
  lat_p)`` pairs using exact ``SO(3)`` Risbo Wigner-``D`` spectral rotation,
  1D ring Legendre + ``FTINV``, and blocked 3-term Legendre evaluation with
  exact ``m = 1`` polar limits.

.. code-block:: python

   from fullpos import (
       schmidt_coordinates,
       schmidt_spectral_regrid,
       schmidt_spectral_regrid_vector,
   )

   # Regrid from global F160 to a European focus ARPEGE grid (c = 2.4, pole = 2E, 46N)
   da_eu = schmidt_spectral_regrid(
       da_global,
       source_grid="F160",
       target_grid="F160",
       tgt_rstret=2.4,
       tgt_lon_p=2.0,
       tgt_lat_p=46.0,
   )

   # Vector wind regridding preserving vorticity and divergence near the focus pole
   u_eu, v_eu = schmidt_spectral_regrid_vector(
       u_global,
       v_global,
       source_grid="F160",
       target_grid="F160",
       tgt_rstret=2.4,
       tgt_lon_p=2.0,
       tgt_lat_p=46.0,
   )

CY49R1 ``GPMASSCOR`` Global Mass Conservation & Spherical Poisson Operators
---------------------------------------------------------------------------

``fullpos-spectral`` (and ``fullpos.mass_correction``, re-exported at top level
and on ``.fp`` accessors) implements Pure-Rust global spherical Poisson
inversion, horizontal spectral flux divergence, and the OpenIFS CY49R1
``GPMASSCOR`` surface-pressure mass fixer across ``GaussianGrid`` (``O*``,
``F*``, ``N*``) and global ``RegularLatLonGrid`` inputs in native
``float32`` / ``float64`` (including lazy Dask-chunked ``xarray`` workflows):

* **``MassCorrectionConstants``**: runtime-configurable constants defaulting
  to OpenIFS CY49R1 values: ``earth_radius_m = 6371229.0`` (``RA``),
  ``g = 9.80665`` (``RG``), ``r_dry = 287.0597...`` (``RD``),
  ``rcmslp0 = 1.0`` (``sudyn.F90``), and ``rtsur_k = 288.15`` (``susta.F90``),
  supporting ``.from_mapping()``, ``.replace()``, ``.to_dict()``,
  ``.overrides()``, and ``.is_default``. Custom ``earth_radius_m`` rescales
  gradient, divergence, and Laplacian operators consistently via
  ``s = earth_radius_m / RA``.
* **``diagnose_gpmasscor`` (OpenIFS CY49R1 ``GPMASSCOR``)**: restores global
  mean surface pressure to ``mass_target`` while updating ``lnsp_corrected``,
  ``ps_corrected``, ``delta_ps``, and scalar imbalance diagnostics
  (``mass_current``, ``mass_target``, ``dm``, ``dm_ratio_pct``,
  ``max_diff_pct``, ``rms_diff_pct``):

  * **``mode="proportional"`` (``0``, ``KGPMASCOR = 0``)**: uniform
    multiplicative pressure rescaling
    ``lnsp_corrected = lnsp - ln(mass_current / mass_target)``.
  * **``mode="weighted"`` (``1``, ``KGPMASCOR = 1``, default)**: Laplacian-weighted
    mass fixer preserving smooth synoptic structures via
    ``weights = sqrt(|nabla^2 (zcmslp * orog + lnsp)|)`` (with
    ``zcmslp = rcmslp0 / (r_dry * rtsur_k)`` and optional surface geopotential
    ``orog = g * z_s`` in ``m2 s-2``), updating
    ``ps_corrected = ps - (dm / mean(weights)) * weights``.
  * **Verified ``spcmascor.F90`` / ``gpmasscor.F90`` sign convention**:
    in OpenIFS CY49R1 ``spcmascor.F90``, ``GMASSI`` denotes the **initial**
    (target reference) global mean mass (``mass_target``), whereas ``GMASS0``
    denotes the **current** (drifted) global mean mass (``mass_current``;
    computed automatically via Gauss-Legendre global area mean of
    ``exp(lnsp)`` when ``mass_current=None``). Accordingly,
    ``dm = mass_current - mass_target`` and
    ``gmassinc = ln(mass_current / mass_target)``, so positive ``dm``
    subtracts excess mass to restore the post-correction global mean to
    ``mass_target`` (``GMASSI``).

* **Generic Spherical Operators & ``grid_area_mean``**:

  * :func:`~fullpos.solve_spherical_poisson`: solves
    ``nabla^2 chi = rhs - mean(rhs)`` globally on the sphere and synthesizes
    ``(grad_chi_u, grad_chi_v)`` (plus ``chi`` when ``include_chi=True``)
    alongside ``global_mean_rhs`` extracted from the normalized ``P_0^0 = 1``
    spectral coefficient.
  * :func:`~fullpos.spectral_flux_divergence`: computes horizontal spherical
    flux divergence ``nabla . (fx, fy)`` via ``UVTVD -> synthesis``.
  * ``SpectralPlan::grid_area_mean`` (Rust-level primitive in
    ``fullpos-spectral``): computes the exact Gauss-Legendre global area mean
    ``sum_j (w_j / nloen_j) sum_i g_{j, i}`` (with ``sum_j w_j = 1.0``),
    used internally by ``diagnose_gpmasscor(..., mass_current=None)``.

.. code-block:: python

   from fullpos import (
       MassCorrectionConstants,
       diagnose_gpmasscor,
       solve_spherical_poisson,
       spectral_flux_divergence,
   )

   mc = MassCorrectionConstants(rcmslp0=1.0, rtsur_k=288.15)
   corr = diagnose_gpmasscor(
       lnsp,
       grid="O320",
       orog=orog_geopotential,
       mass_target=98550.0,   # GMASSI (target initial global mean mass [Pa])
       mode="weighted",
       constants=mc,
   )

   # Spherical Poisson inversion and horizontal flux divergence roundtrip
   pois = solve_spherical_poisson(rhs, grid="F160", include_chi=True)
   div_back = spectral_flux_divergence(pois["grad_chi_u"], pois["grad_chi_v"], grid="F160")
