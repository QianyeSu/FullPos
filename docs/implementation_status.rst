Implementation Status
=====================

This page tracks the implementation and verification boundary of the standalone
Pure-Rust ECMWF OpenIFS CY49R1 / CY50R1 ``fullpos`` backend (through
``v0.8.1``, including type-erased parallel dispatch, concrete ``&Custom*``
physics/vertical kernels, bounded 3-stage Zarr streaming, First-Law column
energy moments, ECMWF ``MIR 2.0`` parity, full CY49R1/CY50R1
``fullpos-physics``, ``arpifs/adiab`` hybrid dynamics, CY50R1 VFE, and
``GPMASSCOR`` global mass conservation).

Current Architecture
--------------------

All numerical kernels live in a single PyO3 compiled extension module
``fullpos._fullpos_rs`` (``fullpos-py``) backed by five pure-Rust domain
workspace crates:

* ``fullpos-core``: Bit-exact OpenIFS CY49R1 ``YOMCST`` / ``YOMSTA`` /
  ``YOMVERT`` constants, ``FullposFloat`` (native ``f32`` & ``f64``),
  ``GaussianGridSpec``, ``HealpixGridSpec`` (``H<N>``/``HN<N>`` Ring & Nested
  geometry + Morton reorder), and ``FullposError``.
* ``fullpos-horizontal``: ``SUHOW1`` / ``SUHOW2`` / ``SUHOX1``, ``SUHOWLSM``,
  ``FPINT4`` / ``FPINT4X`` / ``FPINT12`` (``LDMONO``) / ``FPAVG`` / ``FPNEAR``,
  ``LAQMLIMITER`` bicubic QM & WENO, ``FPMODPREC``, ``MIR 1.30.2`` / ``2.0``
  ``gridbox`` conservative regridding (separable rings, ``HEALPixMethod``
  quadtree, exact analytical Górski polar-cap box integration), HEALPix
  horizontal bilinear / nearest, ``MIR 2.0`` unstructured, curvilinear &
  projected regridding (3D unit-sphere KD-tree ``SphereKdTree``,
  ``KNearest`` with deterministic tolerance-based tie-breaking + coastal LSM,
  ``MIR#102`` ``Restructure``, ``VoronoiMethod`` + 13 ``VoronoiStatistics``,
  ``FiniteElement`` ``Triag3D``/``Quad3D``/3D ellipsoid/tripolar ``ORCA``
  meshes, CSR weight cleanup / ``weight_prune_epsilon``, ``TransverseMercator``,
  ``Albers``, ``lambert_lam``, ``irregular_latlon_grid``, LFRic cubed-sphere
  ``CS-LFR-<n>[-C|-V|-E]``, named grids ``LAEA-EFAS-5km`` /
  ``SMUFF-OPERA-2km``, and ``gridSpec`` round-trips), projections, bounded LRU
  caching, and zero-copy GIL-released multi-threaded execution.
* ``fullpos-physics``: Standalone Pure-Rust ECMWF OpenIFS CY49R1/CY50R1 atmospheric
  physics crate (``execution`` tiled dispatch + all 17 domain submodules:
  ``moist_thermo``, ``surface_layer``, ``pbl``, ``clouds_fog``, ``aerosol``,
  ``convection``, ``gravity_wave``, ``eddy_diffusivity``,
  ``radiation_microphysics``, ``surface_blending``, ``supersat``,
  ``land_surface``, ``aerosol_deposition``, ``cloud_optics``, ``mcica``,
  ``meteofrance_diag``, and ``turbulence_edr``), supporting dual
  ``float32``/``float64`` inputs with internal ``f64`` promotion, ``O(ncol)``
  cross-chunk streaming accumulators, and runtime-configurable domain
  ``*Constants``/``*Config`` bundles.
* ``fullpos-spectral``: Standalone ECMWF ``ecTrans`` port (``SUGAW``,
  ``SETUP_GEOM``, ``SUPOL``/``SULEG`` with half-sphere ``faer`` DGEMM,
  ``realfft`` per-ring ``FTINV``/``FTDIR``, ``VDTUV``/``UVTVD``/``SPNSDE``/``FSC``,
  ``FPFILTER``/Schmidt stretched, ``FPUV2KP``/Helmholtz/``SPECNORM``),
  Limited-Area Model bi-Fourier ``etrans`` (``ELFTINV``/``ELFTDIR``/``EVDTUV``/
  ``EUVTVD``/``ESPNSDE``/``ESPFILTER``/``ESPNORM``), ``HEALPix`` iso-latitude
  spherical harmonic synthesis, wind synthesis, and Fourier-space Richardson fit,
  plus CY49R1 ``GPMASSCOR`` surface-pressure mass conservation
  (``gpmasscor_surface_pressure``), ``solve_spherical_poisson``,
  ``spectral_flux_divergence``, ``SpectralPlan::grid_area_mean``, and
  ``MassCorrectionConstants``.
* ``fullpos-vertical``: Cache-resident column-tiled OpenIFS CY49R1
  ``GPHPRE``, ``GPGEO``, ``GPRCP``, ``GPTET``, ``GPPVO``, PP-chain
  (``PPINIT``/``PPFLEV``/``PPQ``/``PPUV``/``PPT``/``PPSTA``/``PPGEOP``/``PPPMER``/
  ``PP2DINT``), target-pressure solvers (``PPLETA``/``PPLTETA``/``PPLTP``/
  ``PPLTW``/``FPPS``), thermodynamic/severe-weather diagnostics (``GPRH``,
  ``TROPLEV``, ``PPVVEL``, ``PPTHPW``, accelerated ``FPCINCAPE``/``FPCICA``,
  ``FPSTRMM``/``FPSRH``, ``SEAPRE``, ``FPSATURCAP``, ``GPEPT``, ``GPIET``,
  ``CTVTOT``), ``CDCONF='M'`` model-level identity, coupled
  ``APACHE``/``LESCALE``, and CY49R1 ``arpifs/adiab`` hybrid-level column
  dynamics (``GPHPRE_EXTENDED``, ``GPGRXYB``, ``GPGRGEO``, ``GPGRP``,
  ``GPCTY``, ``GPPWC``, ``GPTCO3``, ``HybridDynamicsConstants``, and
  ``StreamingColumnTracerAccumulator``).

Compatibility shims ``src/fullpos/_ectrans.py`` and
``src/fullpos/_vertical_native.py`` forward seamlessly to ``fullpos._fullpos_rs``.
The legacy v0.1 Meson/C/Fortran/FIAT/ecTrans glue is archived in ``tools/archive/``
strictly as a differential verification oracle and excluded from wheels.

Phase 2 Verified (100% Green on 40-Core x86_64 Linux HPC Node)
--------------------------------------------------------------

* **Workspace tests**: ``45/45`` Pure-Rust release tests pass with zero warnings
  (``5 core + 14 horizontal + 10 spectral + 16 vertical``).
* **Python test suite**: ``173 passed, 0 failed, 12 skipped`` via
  ``pytest --noconftest tests/``.
* **270-array Fortran/ecTrans golden audit**: ``UNEXPECTED_F64_OUTLIERS=0``,
  ``GOLDEN_AUDIT_PASS=1`` across spectral scalar (``<= 4.66e-12``), spectral
  vector/derivative (``<= 1.39e-11`` with exact ``RA = 6371229/6371220``
  rescaling), horizontal regular/low-level (``<= 7.11e-15``), horizontal halo
  interior + South Pole (``0.0`` bit-exact), vertical standard (``<= 1.14e-13``),
  and native ``f32`` (``norm_rel <= 2.43e-7``).
* **Real 1979-01 ERA5 137-level 3-way compute-node benchmark** (see
  ``VALIDATION.md`` for full 9-case table):

  * Horizontal ``q`` monotonic ``N320 -> F480`` (137L): **48.9x–69.9x** faster
    in ``f64`` (**-62.2%** peak RSS) and **37.0x–52.0x** faster in native
    ``f32`` (**-80.9%** peak RSS).
  * Spectral ``t`` & ``vo/d -> u,v`` ``T639 -> F480`` (137L): **9.9x–18.0x**
    faster with **-55.8% to -77.3%** peak RSS reduction.
  * Vertical ``APACHE`` ``542,080 x 137L -> 37P``: **60.7x–62.3x** faster with
    **-89.9% to -94.8%** peak RSS reduction (``30.8 GiB -> 3.1 GiB`` in ``f64``,
    ``32.1 GiB -> 1.7 GiB`` in ``f32``), ``u/v/q`` bit-exact ``0.0`` and ``t``
    within ``1.71e-13 K``.
  * Vertical derived targets (``P``/``theta``/``H``/``PV``): **53.2x** combined
    speedup (up to **293x** on iso-PV) and **-73.5%** peak RSS reduction.

* **Five legacy C/Fortran/wrapper bugs fixed**:

  1. Authentic OpenIFS ``YOMCST::RA = 6,371,229.0 m`` (fixing legacy ``transi``
     default ``6,371,220.0 m``).
  2. Authentic OpenIFS ``YOMCST::RKAPPA = 2/7`` (fixing legacy dry ``RCPD``
     typo ``1004.7095955714683`` so ``theta_pressures(q=None) == q=0``).
  3. Authentic CY49R1 ``APACHE`` System ESCALE moist ``ZRE = RD + (RV - RD)*q``
     (fixing legacy stub ``yq%lthermact = .false.``).
  4. Memory-safe North Pole ``SUHOX1`` row clamping (fixing legacy ``kdgsa = 1``
     OOB stack read UB).
  5. Deterministic zero-initialization of ``ldmask == 1`` output columns (fixing
     legacy ``PyArray_EMPTY`` heap garbage).

* **Additional CY49R1 improvements**: ``PPLTW`` single-precision-safe
  ``ZSECUR = EPSILON * 1000`` and authentic ``CDCONF='M'`` exact ``0.0``
  identity for matching source/target hybrid grids.

Phase 3 Completed (3A–3E Pure-Rust CY49R1 Full Feature Set)
-----------------------------------------------------------

* **Compute-node offline release tests**: ``62/62`` Pure-Rust release tests
  pass with zero warnings (``5 core + 19 horizontal + 18 spectral + 20
  vertical``).
* **Full Python test suite** (``pytest --noconftest -v tests/`` on 40-core
  Linux HPC node): ``230 passed, 0 failed, 12 skipped`` (``35.31 s``; all 47
  PyO3 + 17 top-level Phase 3A–3D exports verified in an isolated release venv).
* **Unmodified OpenIFS CY49R1 Fortran oracle parity**:
  ``PHASE3_FORTRAN_PARITY_PASS=1`` (``0.0`` bit-exact for ``fpint4x``,
  ``fpfilter``, and ``pppmer``; ``2.22e-16`` for ``gprh``; ``norm_rel =
  1.94e-16`` for ``ppgeop``) plus ``GOLDEN_AUDIT_PASS=1`` (zero Phase 2
  regressions).
* **Real End-to-End 137-Level ERA5 Post-Processing Pipeline Benchmark
  (40-core Linux HPC node, 2 consecutive 1979-01 hours, ``single`` precision,
  ``F480``/``T639``, ``Hadley_MSF=1``)**:

  * Single-process ``rust_w0`` (``RAYON=28``): **``54.63 s/hr`` warm
    (``1,582 h/day``)**, ``128.25 s`` 2-hr total, ``21,081.1 MiB`` peak RSS,
    ``1`` process (zero ``libgomp`` fork deadlocks).
  * **2.26x faster** than ``fortran_w0`` (``113.32 s/hr``, ``24,489.9 MiB``;
    FullPos stages **6.34x** faster warm, ``q`` regrid **42.2x**), **-13.9%**
    peak RAM.
  * **1.21x faster** than 23-process ``fortran_w10`` (``63.84 s/hr``,
    ``33,241.4 MiB`` ``tree_PSS``), **-36.6%** ``tree_PSS`` (``-84.6%`` summed
    RSS).

* **Phase 3A — Masked Surface / SST Interpolation (``SUHOWLSM`` + ``FPINT4X``)**:
  Native masked ``bilinear``, ``quadratic12``, ``quadratic12_monotonic``,
  ``nearest``, and ``average`` with ``source_mask``/``target_mask``/NaN
  bitmaps/``missing_value``/``fallback_radius`` and zero land bleed. Exported
  symbols: ``fpint4x_kernel``, ``horizontal_masked_regular_kernel``,
  ``horizontal_masked_regular_kernel_batch`` (PyO3 + Python), plus Pure-Rust
  ``masked_regrid_*`` and ``masked_surface_interpolate``.
* **Phase 3B — Regular Lat/Lon (``LL``) ``source_grid`` & Unified ``reduced_gg``**:
  Direct ``LL1.0``/``LL0.25``/custom lat-lon sources & targets (ascending or
  descending lats, ``0..360`` or ``-180..180`` lons, ``SLEXTPOL`` polar rows)
  and unified native ``O<N>``/``N<N>`` packed horizontal interpolation.
  Exported symbols: ``RegularLatLonGrid``, ``regular_latlon_grid``,
  ``parse_regular_latlon_grid``, ``is_regular_latlon_grid``,
  ``grid_latitudes``, ``grid_longitudes``.
* **Phase 3C — Native Fused ``FPFILTER`` & Schmidt Stretched Filtering**:
  Single-pass in-place ``LEDIR -> weight -> LEINV`` filtering, level-specific
  2D filter profiles, and ``CPFPFILTER``/``SPOS`` Schmidt conformal stretching
  (``DILAT_CALC``). Exported symbols: ``spectral_filter_fused``,
  ``level_specific_spectral_filter``, ``StretchedSpectralFilter``,
  ``build_stretched_filter_matrix``, ``apply_stretched_filter`` (plus PyO3
  ``apply_stretched_filter_spectral``, ``apply_stretched_filter_grid``,
  ``stretched_filter_fused``).
* **Phase 3D — Authentic CY49R1 ``POS`` Classic Vertical Diagnostics**:
  256-column tiled ``PPGEOP`` (with ``CTSTAR`` & ICAO continuity fix),
  ``PPPMER`` (with optional ``QNH``), and ``GPRH`` (``YOETHF``
  ``FOEEWM``/``FOEEWMO`` mixed-phase saturation), plus seamless derived
  ``"z"``/``"gh"`` and ``"r"``/``"rh"`` inside ``vertical_interpolate(...)``.
  Exported symbols: ``diagnose_geopotential``, ``diagnose_msl``,
  ``diagnose_relative_humidity`` (plus PyO3 ``pressure_ppgeop``,
  ``column_pressure_ppgeop``, ``diagnose_msl_pressure``,
  ``diagnose_relative_humidity``).
* **Phase 3E — Cross-Platform Pure-Rust ``maturin`` CI & Docs**: Standalone
  ``manylinux2014`` (x86_64/aarch64), macOS (arm64/x86_64), Windows (x64), and
  ``sdist`` workflow with zero Fortran/BLAS runtime bundling.

Phase 4 Completed (4A–4C OpenIFS CY49R1 Scientific Suite — Verified on 40-Core Linux HPC Node)
----------------------------------------------------------------------------------------------

* **Compute-node offline release tests** (40-core parallel): ``80/80``
  Pure-Rust release tests pass with zero warnings (``5 core + 26 horizontal +
  22 spectral + 27 vertical``).
* **Standalone wheel & ``ldd`` audit**: ``2.333 MiB`` compressed /
  ``8.077 MiB`` uncompressed (``LDD_ZERO_FORTRAN_BLAS_DEPS_OK=1``), exposing
  ``70`` PyO3 entry points (``_ectrans`` = 40, ``_vertical_native`` = 30) and
  all ``24`` Phase 4 Python APIs (``FRESH_SUBMODULE_IMPORTS_OK=1``,
  isolated release venv).
* **Full Python test suite** (``pytest --noconftest tests/`` on 40-core Linux
  HPC node): ``262 passed, 0 failed, 12 skipped`` (``46.63 s``).
* **Unmodified CY49R1 Fortran oracle parity**: ``83/83 PASS``
  (``PHASE4_FORTRAN_PARITY_PASS=1``, ``0.000e+00 .. 2.73e-13`` across
  ``SEAPRE``, ``TROPLEV``, ``PPVVEL``, ``PPTHPW``, ``FPCINCAPE``, ``FPCICA``,
  ``FPSTRMM``+``FPSRH``, ``FPUV2KP``/Helmholtz/``FPTENSOR``/``SPECNORM``,
  ``LAQMLIMITER``/``WENO``/projections/orography), plus zero Phase 2/3
  regressions (``GOLDEN_AUDIT_PASS=1``, ``PHASE3_FORTRAN_PARITY_PASS=1``).
* **Phase 4A — Vertical Thermodynamic & Severe-Weather Diagnostics**:
  256-column tiled ``TROPLEV`` (``diagnose_tropopause``), ``PPVVEL`` +
  hydrostatic omega/w conversion (``diagnose_vertical_velocity``), CY49R1
  ``PPTHPW`` (``diagnose_wet_bulb_potential_temperature``), CY49R1
  ``FPCINCAPE``/``FPCICA`` (``diagnose_cape_cin``), ``FPSRH`` + CY49R1
  ``FPSTRMM`` (``diagnose_srh``), and ``SEAPRE`` (``diagnose_seapre``).
* **Phase 4B — Spectral Helmholtz, Wind-Potential & Spectral Norms**:
  Single-pass bounded-chunk ``helmholtz_decomposition``,
  ``spectral_streamfunction_velocity_potential``, ``spectral_vordiv``,
  ``fpuv2kp`` (``FPUV2KP``), ``spectral_norms`` (``SPECNORM``/``FPSPNORMS``),
  and ``stretched_map_factor`` (``HPOS_DYN`` conformal ``GM``/``RSTRET``).
* **Phase 4C — Physical Surface Corrections, Rotation, Bicubic QM / WENO & Projected Grids**:
  ``correct_surface_orography`` (``FPCORPHY``), ``clip_physical_fields``
  (``FPCLIPHY``/``FPCORDYN``/``FPHOR12``), ``diagnose_surface_achmt``
  (``FPACHMT`` 2m/10m), ``rotate_vector_field`` / ``rotate_tensor_field`` /
  ``rotate_winds_to_grid`` (``FPGEO``/``FPTENSOR``), 16-point
  ``method="cubic_qm"`` & ``method="weno"`` + opt-in ``polar_mode="slextpol"``,
  and ``ProjectedGrid`` (``lambert_conformal_grid``, ``mercator_grid``,
  ``polar_stereographic_grid``, ``rotated_latlon_grid``).

Phase 6 Completed (CY49R1 Edge Kernels, ``MIR 1.30.2`` Conservative, LAM ``etrans`` & HEALPix — Verified on 40-Core Linux HPC Node)
-----------------------------------------------------------------------------------------------------------------------------------

* **Compute-node offline release tests** (``RUSTFLAGS="-D warnings"``,
  ``RAYON_NUM_THREADS=28``): ``120/120`` Pure-Rust release tests pass with zero
  warnings (``12 core + 37 horizontal + 32 spectral + 39 vertical``).
* **Standalone wheel & ``ldd`` audit**: ``2.964 MiB`` compressed /
  ``10.113 MiB`` uncompressed (``LDD_ZERO_FORTRAN_BLAS_DEPS_OK=1``), exposing
  ``101`` PyO3 entry points (``_ectrans`` = 62, ``_vertical_native`` = 39) and
  ``108`` top-level Python exports (``__dir__()`` + fresh submodule imports
  verified in an isolated release venv).
* **Full Python test suite** (``pytest --noconftest -p no:cacheprovider -q tests/``
  on 40-core Linux HPC node): ``303 passed, 0 failed, 12 skipped`` (``35.32 s``).
* **558/558 Unmodified Upstream ECMWF Compiled Oracles PASS (0 failures)**:

  * Phase 2–4 regressions: ``375/375 PASS`` (``GOLDEN_AUDIT_PASS=1``,
    ``PHASE3_FORTRAN_PARITY_PASS=1``, ``PHASE4_FORTRAN_PARITY_PASS=1``).
  * Phase 6 unmodified CY49R1 Fortran (``gfortran``) + math parity:
    ``107/107 PASS`` (``0.000e+00 .. 3.421e-15`` across ``FPSATURCAP``,
    ``PP2DINT``, ``GPEPT``, ``GPIET``, ``CTVTOT``, ``FPMODPREC``, and
    ``6.465e-14 .. 1.585e-13`` on real ERA5 137L ``FPCICA``/``FPCINCAPE``).
  * Official compiled ECMWF ``MIR 1.30.2`` / ``eckit`` C++17 (``g++ 9.1.1``)
    + ``ecTrans`` LAM Fortran (``gfortran 9.1.1``): ``76/76 PASS``
    (``eckit`` HEALPix ``H1..H128``/``HN1..HN128`` ``40/40``, ``MIR``
    ``HEALPixMethod`` ``0.000e+00`` ``6/6``, ``MIR`` ``GridBoxAverage``
    ``3.88e-16 .. 1.04e-14`` ``22/22``, exact analytical Górski polar-cap
    impulses ``2.71e-16 .. 1.06e-15`` ``3/3``, ``ecTrans`` LAM
    ``ESPNSDE``/``EUVTVD``/``EVDTUV`` ``1.76e-15 .. 4.18e-15`` ``5/5``).

* **Track 6A — CY49R1 Edge Kernels & Accelerated ``MUCAPE``**:
  ``cap_saturation_humidity`` (``FPSATURCAP``), ``pressure_pp2dint``
  (``PP2DINT`` linear-in-P & linear-in-lnP), ``gpept`` (``GPEPT``),
  ``gpiet`` (``GPIET``), ``ctvtot`` (``CTVTOT``), ``modify_precipitation_field``
  (``FPMODPREC``), and 7.14x-accelerated ``diagnose_cape_cin`` ``MUCAPE``
  (``101.28 s -> 14.190 s`` on ERA5 ``542k×137L``; ``SBCAPE`` ``3.81 s -> 1.510 s``).
* **Track 6B — ECMWF ``MIR 1.30.2`` First-Order Conservative Regridding**:
  ``conservative_interpolate``, ``grid_cell_areas``, and
  ``method="conservative"`` routing across ``F``/``O``/``N`` Gaussian (with
  exact ``SUGAW`` quadrature-weight latitude edges), ``LL`` regular lat-lon,
  and ``H``/``HN`` HEALPix grids via ``SeparableRings``, ``O(1)``-RAM
  ``HEALPixMethod`` quadtree, and exact analytical Górski polar-cap/equatorial
  ``SparseCsr`` (global integral error ``0.0 .. 3.16e-16`` on 137L ERA5), with
  1D/2D per-field ``src_mask`` and NaN renormalization.
* **Track 6C — ECMWF / ERA6 / Anemoi ``HEALPix`` Grids (``H<N>`` / ``HN<N>``)**:
  ``HealpixGrid``, ``healpix_grid``, ``parse_healpix_grid``,
  ``is_healpix_grid``, GRIB2 ``gridType="healpix"`` auto-detection,
  ``healpix_reorder``, ``healpix_interpolate`` (separable ring bilinear &
  nearest for both Ring and Nested), plus ``healpix_synthesis``,
  ``healpix_vordiv_synthesis``, and Fourier-space Richardson ``healpix_fit``
  with shared ``Arc`` plan cores and ``clear_caches()`` RSS reclaim
  (``-126.22 MiB`` verified).
* **Track 6D — Limited-Area Model Bi-Fourier ``etrans``**:
  ``LamSpectralTransform``, ``lam_geometry_info``, ``lam_fit``,
  ``lam_synthesis``, ``lam_derivatives``, ``lam_derivatives_spectral``,
  ``lam_uv_to_vordiv``, ``lam_vordiv_to_uv``, ``lam_spectral_filter``,
  ``lam_spectral_filter_coeffs``, and ``lam_spectral_norms`` (elliptic
  truncation ``(m/M)^2 + (n/N)^2 <= 1``, ``512×512×137L`` fit in ``20.9 ms``
  ``f64`` / ``19.3 ms`` ``f32``).

Phase 7 Completed (``MIR 1.30.2`` Unstructured / Curvilinear Regridding & PEP 562 Lazy Imports — ``v0.2.1``)
------------------------------------------------------------------------------------------------------------

* **Compute-node offline release tests** (40-core x86_64 Linux HPC node,
  CentOS 7 / glibc 2.17, ``RUSTFLAGS="-D warnings"``, ``RAYON_NUM_THREADS=28``):
  ``146/146`` Pure-Rust release tests pass with zero warnings (``12 core +
  63 horizontal + 32 spectral + 39 vertical``).
* **Standalone wheel & ``ldd`` audit**: ``3.232 MiB`` compressed /
  ``10.922 MiB`` uncompressed (``LDD_ZERO_FORTRAN_BLAS_DEPS_OK=1``), exposing
  ``107`` PyO3 entry points (``_ectrans`` = 68, ``_vertical_native`` = 39) and
  ``119`` top-level Python exports (``118`` lazy object exports +
  ``__version__`` + ``12`` lazy submodules).
* **Full Python test suite**: ``316 passed, 0 failed, 12 skipped`` (``14.61 s``).
* **Differential accuracy parity**: ``375/375`` Phase 2–4 regressions PASS plus
  ``72/72`` official compiled ``ecmwf/mir 1.30.2`` + ``ecmwf/atlas 0.40.0`` +
  ``ecmwf/eckit 1.28.5`` C++17 oracles PASS (25 unmodified upstream C++17 files,
  ``0.000e+00 .. 1.100e-15`` in ``f64``, ``<= 7.57e-08`` in ``f32``).
* **``UnstructuredGrid`` & ``CurvilinearGrid``**: first-class point-cloud,
  triangle/quad/mixed-CSR mesh, and 2D curvilinear ocean (``ORCA``/NEMO with
  ``periodic_x`` and ``tripolar_north``) grid types with ``unstructured_grid``,
  ``curvilinear_grid``, ``is_unstructured_grid``, and ``is_curvilinear_grid``.
* **``KNearest`` & ``MIR#102`` ``Restructure``**: ``knn_interpolate`` (all 6
  ``KnnPick`` modes, all 11 ``DistanceWeighting`` schemes including
  ``pseudo_laplace`` with componentwise coplanar cancellation guard and
  ``nearest_lsm``/``nearest_lsm_lowest_index``, coastal LSM weighting, 4
  ``MissingValueMode`` policies) and ``restructure_interpolate`` (inverse
  nearest-target sparse observation/swath scatter with ``max_distance_m`` and
  ``fill_value``).
* **``VoronoiMethod`` & ``VoronoiStatistics``**: ``voronoi_interpolate``
  supporting unweighted & area-weighted cell aggregation, coastal LSM
  separation/downweighting, and all 13 ``VoronoiStat`` reductions (``mean``,
  ``weighted_mean``, ``sum``, ``min``, ``max``, ``count``, ``variance``,
  ``stddev``, ``median``, ``median_integral``, ``mode``, ``mode_integral``,
  ``mode_boolean``).
* **``FiniteElement`` (``Triag3D`` / ``Quad3D`` / Curvilinear ``ORCA``)**:
  ``fe_interpolate`` & ``fe_longest_diagonal`` (exact 3D unit-sphere
  Möller–Trumbore ``Triag3D``, gnomonic Newton–Raphson ``isoparametric`` &
  ``atlas_subtriangles`` ``Quad3D``, tripolar north-fold closure, coastal LSM,
  all 4 ``FeMissingMode`` & ``FeProjectionFail`` policies, zero-copy-keyed
  bounded 4-entry LRU ``FePlan`` cache achieving ``0.880 s`` cold / ``15 ms``
  warm / ``23 ms`` 20L ``f32`` on ORCA025 ``1.47M -> ERA5 0.25° 1.04M``).
* **Unified routing & cache reclaim**: ``method="knn" | "nearest_lsm" |
  "voronoi" | "fe" | "finite_element" | "restructure"`` wired into
  ``horizontal_interpolate``, ``regrid``, and ``regrid_values``;
  ``clear_caches()`` clears all 4 Phase 7 caches (``-157.8 MiB`` RSS reclaimed).
* **PEP 562 lazy imports & zero-``xarray`` NumPy fast path**: lazy submodule &
  subpackage facades plus deferred ``xarray`` checks (``_xarray_compat.py``)
  keep ``numpy``/``xarray``/``pandas``/``_fullpos_rs`` unloaded on bare
  ``import fullpos`` (``57.21 ms``, ``16.91 MiB`` — ``14.2×`` faster &
  ``-61.79 MiB`` vs ``xarray``) and keep ``xarray``/``pandas`` unloaded across
  pure-NumPy paths (``76.28 ms``, ``32.02 MiB`` — ``10.7×`` faster &
  ``-46.68 MiB``).

v0.4.0 Vertical, Circulation, Planner & Runtime Upgrades (``#65–#89``)
-----------------------------------------------------------------------

* **Multi-process concurrency protection & ``WorkerPoolPlan`` (``#65``, ``#70``)**:
  added :func:`~fullpos.plan_worker_pool`, :class:`~fullpos.WorkerPoolPlan`,
  :func:`~fullpos.configure_worker_env`, ``FULLPOS_NUM_WORKERS`` support,
  low-RAM (``<= 32 GiB``) single-worker clamping to avoid RSS duplication and
  swap, cross-platform topology/NUMA/storage-aware sizing,
  :class:`~fullpos.CooperativeHostLease`,
  :class:`~fullpos.AdaptiveVerticalChunker`, ``env_guard()`` /
  ``executor_kwargs()`` (``spawn`` + thread caps), and
  ``.fp.plan_worker_pool()`` alongside ``plan_stream_regrid`` / ``stream_regrid``
  co-sizing.
* **Scoped Rayon thread control & outer ``resource_budget`` (``#71``, ``#80``)**:
  added :func:`~fullpos.scoped_threads` and :class:`~fullpos.ResourceBudget`
  with explicit ``num_threads`` forwarding and unified
  ``crate::detach_scoped(...)`` across all Rayon-backed bindings.
* **Stateful cross-chunk vertical streaming accumulators (``#66``, ``#74``)**:
  added column/budget accumulators (:class:`~fullpos.StreamingColumnIntegralAccumulator`,
  :class:`~fullpos.StreamingBudgetAccumulator`, :func:`~fullpos.finalize_budget`
  with zero-copy ``consume=True`` and ultra-low-RAM ``chunk_levels=1``),
  vertical remapping/interpolation/ocean accumulators (:class:`~fullpos.StreamingConservativeRemapAccumulator`,
  :class:`~fullpos.StreamingVerticalInterpAccumulator`,
  :class:`~fullpos.StreamingOceanVerticalAccumulator`), and bottom-up early-exit
  weather/PBL accumulators (:class:`~fullpos.StreamingFreezingLevelAccumulator`,
  :class:`~fullpos.StreamingCloudBaseAccumulator`,
  :class:`~fullpos.StreamingSrhAccumulator`,
  :class:`~fullpos.StreamingWindGustAccumulator`,
  :class:`~fullpos.StreamingPrecipitationTypeAccumulator`,
  :class:`~fullpos.StreamingCapeCinAccumulator`,
  :class:`~fullpos.StreamingTropopauseAccumulator`), low-level
  :class:`~fullpos.HydrostaticStreamState` / :class:`~fullpos.ChunkSeamState` /
  :class:`~fullpos.StreamingMemoryEstimate`, and
  :func:`~fullpos.plan_vertical_chunk_levels`.
* **Open ``ThermodynamicConstants`` (``#67``, ``#80``)**:
  added validated, immutable :class:`~fullpos.ThermodynamicConstants`
  defaulting bit-for-bit to OpenIFS CY49R1 ``YOMCST`` with field-level
  overrides, ``from_mapping``, ``.replace()``, and CF ``history`` provenance
  across vertical kernels, legacy ``pp_chain``, ``seapre``, and streaming accumulators.
* **Explicit Gaussian ``ntrunc`` up to transform limit (``#68``)**:
  extended spectral transforms and spectral diagnostics to accept explicit
  ``ntrunc`` up to ``min(nlat - 1, max_nlon // 2 - 1)`` (e.g., ``T639`` on
  ``F480``) while preserving ``ntrunc=None`` backward-compatible defaults.
* **Prefix-free vertical calculus & circulation (``#69``)**:
  added :func:`~fullpos.column_cumsum`, native 7-grid
  :func:`~fullpos.mass_streamfunction`, continuity
  :func:`~fullpos.vertical_velocity` (distinguished from legacy ``PPVVEL``
  :func:`~fullpos.diagnose_vertical_velocity`), and zero-3D streaming
  accumulators (:class:`~fullpos.StreamingColumnCumsumAccumulator`,
  :class:`~fullpos.StreamingMassStreamfunctionAccumulator`,
  :class:`~fullpos.StreamingVerticalVelocityAccumulator`), plus ``.fp``
  accessor bindings.
* **FFI unification, workspace deduplication & CI guardrails (``#81``, ``#82``, ``#89``, ``#90``)**:
  consolidated PyO3 marshaling into ``crate::ffi``, deduplicated Rust & Python
  helpers, enforced ``clippy::disallowed_methods`` on bare ``Python::detach``,
  and enabled ``ruff``, AST lazy-import checks, PR-diff guards, and multiprocess
  rolling-hash token CPD (``<= 2%``).

v0.4.1 Configurable Runtime Policy & Thresholds (``#94``)
---------------------------------------------------------

* **``PlannerPolicy``**: exposed configurable memory headroom fraction,
  low-RAM threshold, worker min budget, RSS governor spike/backoff/growth ratios,
  hysteresis, step bounds, and GPU/shared-storage sizing knobs across
  :func:`~fullpos.plan_worker_pool`, :func:`~fullpos.plan_stream_regrid`,
  :func:`~fullpos.plan_vertical_chunk_levels`, :func:`~fullpos.stream_regrid`,
  :func:`~fullpos.regrid_zarr`, and ``.fp`` accessors (default ``None`` /
  ``"auto"``).
* **``RuntimeConfig`` & cache limits**: added :class:`~fullpos.RuntimeConfig`,
  :func:`~fullpos.get_runtime_config`, :func:`~fullpos.set_runtime_config`,
  :func:`~fullpos.reset_runtime_config`, :func:`~fullpos.runtime_config`,
  ``FULLPOS_*`` env initialization for internal plan/thread-pool LRU limits,
  CPU tile sizes, and tolerances, and ``clear_caches(include_thread_pools=...)``.
* **Diagnostic, FE & ``top_pressure`` controls**: exposed
  ``ThermodynamicConstants.top_pressure``, :class:`~fullpos.TropopauseConfig`,
  :class:`~fullpos.CapeBounds`, :class:`~fullpos.PtypeThresholds`,
  ``storm_deviation``, ``von_karman``, streaming threshold kwargs, and FE Newton
  tolerances (``epsilon``, ``max_epsilon_attempts``, ``quad_newton_max_iters``).

v0.5.0 Dynamic Planner, End-to-End Streaming & Wheel Governance (``#96–#106``)
-----------------------------------------------------------------------------------

* **Dynamic planner & byte-bounded caches (``#98``, ``#106``)**: added
  :class:`~fullpos.OperatorCostProfile`, :class:`~fullpos.HardwareSnapshot`,
  :class:`~fullpos.DataFootprint`, :func:`~fullpos.probe_hardware_snapshot`,
  and :func:`~fullpos.plan_dynamic_batch_size`, wired :class:`~fullpos.ResourceBudget`
  and :class:`~fullpos.PlannerPolicy` across all domains with byte-bounded LRU
  caches and zero-allocation buffer reuse (``1.21x`` speedup and ``-58.1%``
  ``VmHWM`` on ``W2 IVT f64``).
* **Wheel size & ``f64`` kernel unification (``#97``, ``#103``)**: applied
  ``opt-level = "s"`` on ``fullpos-py`` and consolidated inner kernels into
  ``f64`` while preserving ``f32``/``f64`` external inputs (keeping release
  wheels compact at ``6.51 MiB`` Windows / ``6.42–6.63 MiB`` Linux ``< 8 MiB``).
* **Vertical, thermo, weather & ocean streaming (``#99``)**: wired all 10+
  ``Streaming*Accumulator`` kernels and slabbing across vertical, column,
  thermodynamic, weather, 927/SL3D, ocean, and Arakawa C-grid APIs (``-58.3%``
  ``VmHWM`` on ``F160 diagnose_ivt`` under ``max_mem="256MiB"``).
* **Spectral, Helmholtz, Schmidt, LAM, Nabla & filters (``#96``, ``#100``)**:
  added generator slabbing (:func:`~fullpos.iter_spectral_synthesis_slabs`,
  :func:`~fullpos.iter_spectral_wind_synthesis_slabs`) and dynamic
  ``chunk_size="auto"`` planning while preserving unconstrained monolithic speed
  (``137L F320`` Helmholtz ``1.03x`` vs monolithic at ``max_abs=0.0``).
* **Horizontal/CSR, weights I/O, area/surface/masks & ``.fp``/``api.py`` parity (``#101``)**:
  added row-tiled/two-pass CSR assembly and ``apply_csr_slabs`` in
  ``fullpos-horizontal``, streaming ``.fpw``/ESMF/SCRIP weights I/O, unified
  ``.fp`` accessors (including ``ocean_*``, ``cgrid_*``, ``regrid_zarr``,
  3D trajectories), and synced PEP 562 lazy ``fullpos.api`` exports.

v0.6.0 Atmospheric Physics (17 Modules), CY49R1/CY50R1 Dynamics & ``GPMASSCOR``
-------------------------------------------------------------------------------

* **Workspace release tests** (``RUSTFLAGS="-D warnings" cargo test --workspace --release --offline``):
  **``579/579``** Pure-Rust release tests pass with zero warnings
  (``51 fullpos-core + 143 fullpos-horizontal + 151 fullpos-physics + 1 fullpos-py + 85 fullpos-spectral + 148 fullpos-vertical [99 unit + 49 integration]``).
* **Compiled CY49R1 / CY50R1 Golden Reference parity**: **``188``** collected
  parity tests pass across **``16``** dedicated Golden suites (backed by
  **``21``** version-pinned JSON fixtures under ``tests/fixtures/golden/``)
  covering all 17 ``fullpos-physics`` modules, ``arpifs/adiab`` hybrid
  dynamics, ``GPMASSCOR``, CY50R1 VFE/POS/SL3D, OpenIFS PP-chain/vertical,
  ocean, horizontal regridding, and spectral transforms.
* **Full Python test suite** (``pytest -p no:cacheprovider -q``):
  **``1,994 passed, 14 skipped, 0 failed``**.
* **Measured Linux ``x86_64`` ``cp312`` ``--release`` wheel**:
  Linux ``x86_64`` ``cp312`` ``--release`` wheel (**``8,894,900`` bytes / ``8.48 MiB``**),
  staying below the ``<= 8.5 MiB`` (``8,912,896`` B) CI ceiling with zero
  Fortran, C, FIAT, OpenBLAS, or MPI runtime dependencies.
* **``fullpos-physics`` (all 17 CY49R1/CY50R1 modules + composite diagnostics)**:

  * ``moist_thermo``: :func:`~fullpos.physics.diagnose_satur`,
    :func:`~fullpos.physics.diagnose_cuadjtq`,
    :func:`~fullpos.physics.diagnose_wet_bulb_temperature`,
    :func:`~fullpos.physics.diagnose_lcl`,
    :func:`~fullpos.physics.clip_supersaturation`, and
    :class:`~fullpos.physics.MoistThermoConstants`.
  * ``surface_layer``: :func:`~fullpos.physics.diagnose_monin_obukhov_from_fluxes`,
    :func:`~fullpos.physics.diagnose_monin_obukhov_from_profile`,
    :func:`~fullpos.physics.diagnose_sea_roughness`,
    :func:`~fullpos.physics.diagnose_screen_level`,
    :func:`~fullpos.physics.diagnose_ocean_skin_temperature`, and
    :class:`~fullpos.physics.SurfaceLayerConstants`.
  * ``pbl``: :func:`~fullpos.physics.diagnose_pbl_height`,
    :func:`~fullpos.physics.diagnose_eis`,
    :func:`~fullpos.physics.diagnose_inversion_strength`,
    :func:`~fullpos.physics.diagnose_convective_velocity_scale`,
    :func:`~fullpos.physics.diagnose_layer_richardson`,
    :func:`~fullpos.physics.diagnose_turbulence_edr`,
    :func:`~fullpos.physics.diagnose_cat_ellrod`,
    :func:`~fullpos.physics.diagnose_refractivity_ducting`,
    :func:`~fullpos.physics.diagnose_tofd`, and
    :class:`~fullpos.physics.PblConstants`.
  * ``clouds_fog``: :func:`~fullpos.physics.diagnose_cloud_cover`,
    :func:`~fullpos.physics.diagnose_cloud_base_and_levels`,
    :func:`~fullpos.physics.diagnose_precip_type`, ``RADVIS``
    :func:`~fullpos.physics.diagnose_visibility`,
    :func:`~fullpos.physics.diagnose_visibility_with_aerosol_model`, 4-layer
    :func:`~fullpos.physics.diagnose_sea_fog`,
    :class:`~fullpos.physics.CloudFogConstants`, and
    :class:`~fullpos.physics.VisibilityThresholds`.
  * ``aerosol``: :func:`~fullpos.physics.diagnose_sea_salt_emission`,
    :func:`~fullpos.physics.diagnose_dust_emission_potential`,
    :func:`~fullpos.physics.diagnose_aerosol_optics_550nm`,
    :func:`~fullpos.physics.diagnose_aerosol_lidar_532nm`,
    :class:`~fullpos.physics.CamsHygroscopicExtinction`, and
    :class:`~fullpos.physics.AerosolConstants`.
  * ``convection``: :func:`~fullpos.physics.diagnose_cape_cin`,
    :func:`~fullpos.physics.diagnose_convective_env_init`,
    :func:`~fullpos.physics.diagnose_convective_base`,
    :func:`~fullpos.physics.diagnose_edmf_pbl`,
    :func:`~fullpos.physics.diagnose_convective_ascent`,
    :func:`~fullpos.physics.diagnose_convective_cloud_diag`,
    :func:`~fullpos.physics.diagnose_lightning`,
    :func:`~fullpos.physics.diagnose_lightning_nox`,
    :func:`~fullpos.physics.diagnose_lightning_and_nox`,
    :class:`~fullpos.physics.ConvectionConstants`,
    :class:`~fullpos.physics.ConvectionDiagConfig`, and
    :class:`~fullpos.physics.NjktLevels`.
  * ``gravity_wave``: :func:`~fullpos.physics.diagnose_sso_setup`,
    :func:`~fullpos.physics.diagnose_sso_profile`,
    :func:`~fullpos.physics.diagnose_sso_drag`,
    :func:`~fullpos.physics.diagnose_spectral_gwd`,
    :func:`~fullpos.physics.diagnose_spectral_gwd_simplified`,
    :class:`~fullpos.physics.GravityWaveConstants`,
    :class:`~fullpos.physics.GravityWaveConfig`, and
    :class:`~fullpos.physics.GwdLevels`.

* **CY49R1 ``arpifs/adiab`` hybrid-level column dynamics (``fullpos-vertical``)**:
  added :func:`~fullpos.diagnose_gphpre_extended` (``GPHPRE_EXTENDED``),
  :func:`~fullpos.diagnose_gpgrxyb` (``GPGRXYB``),
  :func:`~fullpos.diagnose_gpgrgeo` (``GPGRGEO``),
  :func:`~fullpos.diagnose_gpgrp` (``GPGRP``), fused
  :func:`~fullpos.diagnose_geopotential_gradient` and
  :func:`~fullpos.diagnose_pressure_gradient_force`,
  :func:`~fullpos.diagnose_gpcty` (``GPCTY``),
  :func:`~fullpos.diagnose_gppwc` (``GPPWC``),
  :func:`~fullpos.diagnose_gptco3` (``GPTCO3``),
  :class:`~fullpos.HybridDynamicsConstants`, and
  :class:`~fullpos.StreamingColumnTracerAccumulator` (plus ``.fp`` xarray/Dask
  accessors).
* **CY49R1 ``GPMASSCOR`` & global spherical operators (``fullpos-spectral``)**:
  added :func:`~fullpos.diagnose_gpmasscor` (``GPMASSCOR`` proportional and
  weighted surface-pressure mass conservation),
  :func:`~fullpos.solve_spherical_poisson`,
  :func:`~fullpos.spectral_flux_divergence`, Rust
  ``SpectralPlan::grid_area_mean``, and
  :class:`~fullpos.MassCorrectionConstants` across ``GaussianGrid`` and global
  ``RegularLatLonGrid``.
  * ``eddy_diffusivity``: :func:`~fullpos.physics.diagnose_low_level_edr`,
    :func:`~fullpos.physics.diagnose_eddy_diffusivity`,
    :class:`~fullpos.physics.LowLevelEdrConfig`, and
    :class:`~fullpos.physics.EddyDiffusivityConstants`.
  * ``radiation_microphysics``: :func:`~fullpos.physics.diagnose_cos_sza`,
    :func:`~fullpos.physics.diagnose_liquid_effective_radius`,
    :func:`~fullpos.physics.diagnose_ice_effective_radius`,
    :func:`~fullpos.physics.diagnose_cdnc_activation`,
    :func:`~fullpos.physics.diagnose_cdnc_activation_climatology`,
    :class:`~fullpos.physics.SolarZenithConstants`,
    :class:`~fullpos.physics.LiquidEffectiveRadiusConstants`,
    :class:`~fullpos.physics.IceEffectiveRadiusConstants`, and
    :class:`~fullpos.physics.CdncActivationConstants`.
  * ``surface_blending`` & ``supersat``:
    :func:`~fullpos.physics.diagnose_height_wind`,
    :func:`~fullpos.physics.diagnose_blending_wind`,
    :func:`~fullpos.physics.diagnose_cloud_supersatcheck`,
    :func:`~fullpos.physics.diagnose_supsat`,
    :func:`~fullpos.physics.diagnose_cloud_satadj`,
    :class:`~fullpos.physics.SurfaceBlendingConstants`, and
    :class:`~fullpos.physics.CloudSatAdjConstants`.
  * ``land_surface``: :func:`~fullpos.physics.diagnose_surface_kinematic_fluxes`,
    :func:`~fullpos.physics.diagnose_skin_conductivity`,
    :func:`~fullpos.physics.diagnose_surface_energy_balance`,
    :func:`~fullpos.physics.diagnose_surface_canopy_resistance`,
    :func:`~fullpos.physics.diagnose_surface_evap_partition`,
    :func:`~fullpos.physics.diagnose_urban_canyon_albedo`,
    :func:`~fullpos.physics.diagnose_surface_gust`, and
    :class:`~fullpos.physics.LandSurfaceConstants`.
  * ``aerosol_deposition``: :func:`~fullpos.physics.diagnose_eqsam4clim`,
    :func:`~fullpos.physics.diagnose_eqsam4clim_ifs`,
    :func:`~fullpos.physics.diagnose_aerosol_gravitational_settling`,
    :func:`~fullpos.physics.diagnose_aerosol_dry_deposition_velocity`,
    :func:`~fullpos.physics.diagnose_drydep_season_landuse`,
    :func:`~fullpos.physics.diagnose_drydep_laminar_resistance`,
    :func:`~fullpos.physics.diagnose_drydep_surface_resistance`,
    :func:`~fullpos.physics.diagnose_gas_dry_deposition_velocity`,
    :class:`~fullpos.physics.Eqsam4ClimConstants`, and
    :class:`~fullpos.physics.DryDepositionConstants`.
  * ``cloud_optics``, ``mcica`` & ``meteofrance_diag``:
    :func:`~fullpos.physics.diagnose_ac_cloud_model`,
    :func:`~fullpos.physics.diagnose_ac_cloud_model2`,
    :func:`~fullpos.physics.diagnose_mcica_clouds`,
    :func:`~fullpos.physics.diagnose_mcica_generator`,
    :func:`~fullpos.physics.tabulate_mcica_xcw`,
    :func:`~fullpos.physics.diagnose_hydrometeor_visibility`,
    :func:`~fullpos.physics.diagnose_dprecips_xfu`,
    :class:`~fullpos.physics.AcranebCloudOpticsConstants`,
    :class:`~fullpos.physics.Acraneb2CloudOpticsConstants`,
    :class:`~fullpos.physics.McicaConstants`,
    :class:`~fullpos.physics.MeteoFranceVisibilityConstants`, and
    :class:`~fullpos.physics.MeteoFrancePrecipConstants`.
  * ``turbulence_edr``: :func:`~fullpos.physics.diagnose_upper_level_edr`,
    :func:`~fullpos.physics.diagnose_multilayer_edr`,
    :class:`~fullpos.physics.UpperLevelEdrConstants`, and
    :class:`~fullpos.physics.MultiLayerEdrConstants`.

* **CY50R1 VFE, POS/SL3D, & ``ecTrans`` Upgrades**: added
  :func:`~fullpos.verderfe` (``VERDERFE``) and :func:`~fullpos.verints`
  (``VERINTS``), ``LAITLIF``, ``CUDLFSN``/``CUDDRAFN``/``CUPDRA``, ``TACTIC``
  sea-salt and dust schemes, full ``*Constants``/``*Config`` exposure
  (including ``ConvectionDiagConfig.edmf_dry_mflx_exp`` default ``0.5``),
  post-Rayon fork safety, and strict ``NaN``/non-finite propagation across all
  physics and remapping kernels.

v0.7.0 Performance, Streaming Parity & OpenIFS Benchmark Harness
----------------------------------------------------------------

* **Full workspace & wheel verification**: **``586+``** Pure-Rust workspace
  tests pass with zero warnings and **``3,007 passed, 25 skipped, 0 failed``**
  Python tests pass on Linux ``x86_64`` ``cp312``, with standalone binary
  wheels staying within the ``<= 9.0 MiB`` CI ceiling (``8.64 MiB`` Linux
  ``x86_64`` ``cp312``).
* **Streaming & monolithic edge parity (``#352``–``#360``, ``#381``)**: closed
  cross-path divergences across ``vertical_velocity``, ``column_cumsum``,
  ``pp_chain`` exact-hit NaN handling, ``vertical_conservative_remap``
  validation, ``ocean_vertical_interpolate(target="isopycnal")``,
  ``clouds_fog`` horizontal slabbing, control-flag dispatch plumbing, and
  cross-platform Windows/ARM64 CI guards.
* **L2-tiled parallelism, native ``f32`` & FFI/layout acceleration (``#361``, ``#364``–``#366``, ``#369``, ``#372``, ``#373``)**:
  eliminated single-timestep ``n_outer == 1`` bottlenecks across
  ``vertical_velocity`` (``GPCTY`` ``1.45x`` vs Fortran), ``column_cumsum``,
  ``mass_streamfunction`` (``17.1x``), ``cloud_optics_mcica`` (``5.63x``,
  ``-13.27 GiB``), ``turbulence_edr`` (``11.3x``, ``-7.28 GiB``),
  ``diagnose_sim_ref_max`` (``445x``), ``diagnose_simulated_reflectivity``
  (``14.7x``, ``1.86x`` vs OpenIFS ``GPPRS0D``+``GPPSIMRX``), parallelized
  column layout pack/unpack and slab stitching (``fullpos-core::layout``), and
  added GIL-free ``64x8`` cache-tiled non-C-contiguous copies in ``ffi.rs``
  (up to ``28.87x`` on transposed F320 fields).
* **Monolithic auto-slab short-circuiting & 44-kernel OpenIFS benchmark gate (``#370``, ``#374``, ``#376``)**:
  eliminated ``1.7x–6.5x`` unnecessary ``chunk_size="auto"`` Python slabbing
  overhead across spectral transforms, linear Gaussian ``Regridder``, spectral
  filters, flux divergence, ``pp_chain``, and ocean helpers while preserving
  bounded-memory ``ResourceBudget`` and Dask streaming; added the 44-kernel
  ``tools/bench_openifs_parity.py`` suite with verified ``ecTrans 1.6.2``
  (CY50R1) speedups (``1.17x–11.16x`` across 1T–40T).

v0.7.1 Scientific-Kernel Clippy Safety Gates, ``proptest`` & ``None``-Panic Fixes
---------------------------------------------------------------------------------

* **Full workspace & wheel verification**: **``609``** Pure-Rust workspace
  release tests pass (incl. 23 ``proptest`` invariants @ 256 cases, zero
  warnings) and **``3,009 passed, 25 skipped, 0 failed``** Python tests pass on
  Linux ``x86_64`` ``cp312``, with all 5 platform wheels staying within the
  ``<= 9.0 MiB`` CI ceiling (``8.68 MiB`` Linux ``x86_64``, ``8.71 MiB`` Linux
  ``aarch64``, ``8.60 MiB`` Windows ``x86_64``, ``8.01 MiB`` macOS ``x86_64``,
  ``7.94 MiB`` macOS ``arm64``).
* **Two-tier Clippy safety gates & ``proptest`` (``#383``, PR ``#385``)**:
  enforced Tier 1 (``--all-targets``) and Tier 2 (``--lib --bins`` safety
  lints) across all 6 crates, added ``ALLOW_SAFETY_CLIPPY_RE`` in
  ``tools/check_ci_guardrails.py``, enabled arithmetic/cast ``deny`` in
  ``fullpos-core`` and ``streaming_budget.rs``, wired ``proptest 1.10.0`` as a
  pure-Rust dev dependency with ``failure_persistence: None``, and hoisted
  loop-invariant validation out of inner loops (zero regression:
  ``0.98x–1.00x`` at 1T, ``0.75x–1.06x`` at 24T).
* **Required PyO3 ``None`` validation (``#384``, PR ``#385``)**: converted 6
  ``PanicException: some`` crash sites and sibling ``unwrap()`` paths in
  ``physics_pbl.rs``, ``physics_cloud_optics_mcica.rs``,
  ``physics_clouds_fog.rs``, and ``circulation.rs`` to explicit ``ValueError``
  errors with regression coverage in ``tests/test_python_api_contracts.py``.

v0.7.2 Zero-``unsafe`` Crates, Soundness Hardening & Physics Parity Fixes
-------------------------------------------------------------------------

* **Full workspace & wheel verification**: **``620+``** Pure-Rust workspace
  release tests pass (``0 failed``) and **``3,188 passed, 25 skipped, 0 failed``**
  Python tests pass on Linux ``x86_64`` / ``aarch64`` (``cp310``/``cp312``/``cp314``)
  and **``3,187 passed, 26 skipped, 0 failed``** on macOS ``arm64``. The
  ``--profile dist`` (``codegen-units = 1``) release wheels stay within
  ``<= 9.0 MiB``, while the CI ``--release`` (``codegen-units = 4``) wheel
  gate is ``<= 9.25 MiB`` (``9,699,328`` B) to cover Windows MSVC SEH metadata
  under ``forbid(unsafe_code)``.
* **Zero-``unsafe`` computational crates & build tuning (``#388``, ``#389``/``#390``, ``#416``, ``#417``)**:
  eliminated ``unsafe`` across all 5 pure-Rust computational crates with
  ``#![forbid(unsafe_code)]``, enforced 3-OS Clippy/rustdoc/feature-matrix
  gates, kept ``--release`` at ``codegen-units = 4`` and ``--profile dist`` at
  ``codegen-units = 1``, and tightened CPD duplication to ``<= 0.30%``.
* **Core, FFI, vertical, horizontal & physics fixes (``#412``–``#415``, ``#418``–``#425``, PRs ``#426``–``#430``)**:
  safe 1-pass ``bool`` FFI normalization with contiguous ``memcpy`` fast path
  (``gather_2d_bbox`` ``1.62x``), ``OceanConstants::validate``, PBL/surface/thermo/CAPE
  NaN propagation and atomic L1-tiled top-down ordering checks, sea-fog
  ``FOG-2``/``FOG-6``/lowest-layer LWP and ``ssalt_tactic_rh_max = 1.0``
  clamping (``aerosol_lidar_532_stream`` ``1.52x``), unified Python
  column/surface dispatch (``1.45x–2.24x``), and ``gravity_wave.py`` half-level
  dim resolution with lazy 1D ``p_h`` broadcasting and unknown-chunk Dask
  safety.

v0.8.0 ECMWF MIR 2.0 Parity, Projection Acceleration & Full-Stack Hardening
--------------------------------------------------------------------------

* **Cross-platform verification (``main`` ``62ddeb8``)**: **``698``**
  Pure-Rust workspace release tests pass (``0 failed`` across Linux
  ``x86_64``/``aarch64``, macOS ``arm64``, Windows ``x86_64``); **``3,494
  passed, 27 skipped, 0 failed``** Python tests on Linux ``x86_64`` &
  ``aarch64`` (``cp310``/``cp312``/``cp314``) and Windows ``x86_64``
  (``cp312``), and **``3,493 passed, 28 skipped, 0 failed``** on macOS
  ``arm64`` (``cp312``).
* **ECMWF MIR 1.30.3 / 2.0.0 horizontal parity (``#456``, PR ``#484``)**: added
  CSR weight cleanup (``weight_prune_epsilon``, ``CsrWeights::cleanup``,
  single-weight ``1.0`` snapping), deterministic tolerance-based KNN tie-breaking
  (``nearest_with_tol``, ``k_nearest_stable``, ``within_radius_stable``,
  ``Sample``/``SortedSample``, ``Cressman::fallback_nearest``), 3D ellipsoid
  ``FiniteElement`` interpolation, ``TransverseMercator``
  (``transverse_mercator_grid``, GDT 3.12), ``Albers`` equal-area conic
  (``albers_grid``, GDT 3.31), Lambert conformal LAM (``lambert_lam_grid``,
  GDT 3.33), ``irregular_latlon_grid`` / ``is_irregular_latlon_grid``, LFRic
  cubed-sphere (``lfric_cubed_sphere_grid``, ``CS-LFR-<n>[-C|-V|-E]``), named
  grids (``named_grid``: ``LAEA-EFAS-5km``, ``SMUFF-OPERA-2km``), and
  ``GridSpec`` helpers (``from_grid_spec``, ``to_grid_spec``, ``parse_grid``).
* **Projection, KNN & physics speedups (``#467``, ``#475``, ``#493``)**:
  6th-order Karney Clenshaw + ``tau'`` transverse Mercator (``TM_WGS84``
  ``2.33x / 3.00x``), 3-term authalic latitude + 1 Newton polish, analytical
  LAEA inverse, ``inverse_latlon_only`` fast path, parallel zero-init, and 1D
  trig hoisting (``LAEA-EFAS-5km`` ``1.48x / 2.11x``, ``SMUFF-OPERA-2km``
  ``1.62x / 1.95x``, ``Albers_WGS84`` ``1.29x / 1.52x``, ``Mercator``
  ``1.48x / 1.25x``, ``RotatedLatLon`` ``1.50x / 1.32x``), zero-``sqrt``
  ``maybe_within_chord_tol`` in ``SphereKdTree``, in-place
  ``CsrWeights::cleanup``, Dask pointwise ``1x`` packing & lazy 3D PBL, and
  binary wheel trimming.
* **Full-stack parity, CF-1.8 & FFI hardening (``#433``, ``#447``–``#457``,
  ``#466``, ``#468``–``#494``)**: 13-template ``gribx`` ``grid_spec``
  ingestion, CF-1.8 ``to_cf_grid_mapping`` parity across all 9 projections,
  off-domain ``Albers``/``LAEA`` masking, ``mass_streamfunction`` for
  ``space_view``/``rotated_latlon``/``irregular_ll``/custom radius,
  diagonal/CSR ``row_ptr`` validation, tunable constant & derived-constant single-source
  alignment, reversed-hybrid / ``hPa`` / NaN / streaming vertical parity, ocean/Zarr
  alignment, and physics edge-case hardening.

v0.8.1 Type-Erased Parallelism, Custom-Kernel Collapse & Streaming Hardening
-----------------------------------------------------------------------------

* **Cross-platform verification (``v0.8.1``)**: **``787``** Pure-Rust
  workspace tests pass (``0 failed``); **``194``** compiled Golden Reference
  parity tests across **``16``** suites (**``23``** JSON fixtures) and
  **``4,703 passed, 41 skipped``** Python tests on Linux ``x86_64``
  (``cp312`` ``7.20 MiB`` wheel / ``cp310``) and **``4,702 passed, 42
  skipped``** on Windows ``x86_64`` (``cp312`` ``7.14 MiB`` wheel).
* **Binary diet & hot-path speedups (``#509``–``#511``, ``#516``, ``#612``–``#616``, ``#618``, ``#622``, ``#624``, ``#633``)**:
  routed parallel loops through ``fullpos_core::streaming`` type-erased range
  dispatchers (``23,736 -> 322`` Rayon symbols, ``-23.01%`` ``.text``,
  ``-1.60 MiB``), collapsed 10 ``*ConstSource`` families onto concrete
  ``&Custom*`` structs (``-243 KiB``), added Fenwick ACRANEB sweep, packed-view
  stretched spectral filters, single-pass Schmidt Wigner balancing, parallel
  Sinkhorn/CSR & ``nabla`` assembly (``4x``), parallel 4D layout transpose
  (``10x–40x``), budget-driven vertical chunking, Dask worker auto-scoping,
  and a bounded 3-stage Zarr I/O pipeline with thread restoration (``1.38x``).
* **Ecosystem features & reliability (``#497``, ``#503``–``#526``, ``#544``, ``#546``, ``#583``, ``#626``–``#655``)**:
  added First-Law energy storage moments on ``StreamingBudgetAccumulator``, lazy
  ``.fp`` accessor auto-registration & 90/90 physics registry, CF-1.8 grid
  parsing, lazy Dask ``map_blocks``, reversed-hybrid support, zero-dependency
  CF unit engine, ``FullposError`` hierarchy, CLI ``fullpos doctor``, compiled
  OpenIFS CY49R1 stretched-filter & tilted-Schmidt Golden fixtures, LFRic
  AVX512F ``arctan2`` fix, empty Dask validation, ``Ppuv`` finalize guard,
  masked ``NaN`` propagation in ``fpps_terrain_ps``, explicit zero/one budget
  override precedence with ``bool`` rejection, and ``mypy.stubtest`` / Ruff
  ``0.17.6`` CI gates.
