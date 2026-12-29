Horizontal Interpolation
========================

Canonical Entrypoints & Decision Table
--------------------------------------

Top-level horizontal regridding in ``fullpos`` centers on four canonical
entrypoints:

1. :func:`fullpos.regrid` — one-shot scalar regridding across all supported grids and methods.
2. :func:`fullpos.regrid_vector` — coupled 2D ``(u, v)`` 3D spherical Cartesian vector regridding.
3. :func:`fullpos.stream_regrid` — bounded-memory out-of-core Zarr v3 / Icechunk streaming regridding.
4. :class:`fullpos.Regridder` — reusable grid-pair regridder with canonical execution methods
   ``__call__``, ``apply``, ``apply_vector``, and ``iter_regrid_slabs``.

.. list-table:: Horizontal Regridding Entrypoint Decision Table
   :header-rows: 1
   :widths: 28 26 46

   * - Workflow
     - Canonical Entrypoint
     - Notes
   * - One-shot scalar regridding (DataArray, Dataset, or NumPy)
     - ``fullpos.regrid`` (or ``da.fp.regrid`` / ``ds.fp.regrid``)
     - Unified dispatcher across spectral, OpenIFS horizontal, conservative, masked, and unstructured methods. Defaults: ``method="linear"``, ``missing_policy="error"``.
   * - Coupled 2D vector ``(u, v)`` regridding
     - ``fullpos.regrid_vector`` (or ``Regridder.apply_vector``)
     - Interpolates in 3D unit-sphere Cartesian ``(vx, vy, vz)`` space to avoid polar azimuth singularities.
   * - Out-of-core Zarr v3 / Icechunk streaming
     - ``fullpos.stream_regrid`` (or ``ds.fp.stream_regrid``)
     - Streams chunked inputs into memory or an ``output_store`` with automatic memory-adaptive planning.
   * - Repeated regridding or saved/mmapped weights
     - ``fullpos.Regridder``
     - Reuse plans or ``.fpw`` / ESMF / SCRIP weights via ``rg(obj)``, ``rg.apply(obj)``, ``rg.apply_vector(u, v)``, or ``rg.iter_regrid_slabs(...)``.
   * - Specialized low-level method helpers
     - ``fullpos.interpolation.<helper>``
     - Import ``horizontal_interpolate``, ``bilinear_interpolate``, ``conservative_interpolate``, ``knn_interpolate``, etc. directly from ``fullpos.interpolation`` with zero warnings.

.. note::

   **Default differences between ``regrid`` and ``horizontal_interpolate``:**
   ``fullpos.regrid`` defaults to ``method="linear"`` (ECTRANS spectral on
   Gaussian pairs, bilinear otherwise) and ``missing_policy="error"``, whereas
   ``fullpos.interpolation.horizontal_interpolate`` defaults to
   ``method="bilinear"`` and ``missing_policy=None``. Both defaults remain
   unchanged to preserve numerical compatibility; pass ``method=`` and
   ``missing_policy=`` explicitly when switching from ``horizontal_interpolate``
   to ``regrid``.

Deprecated Aliases & Migration Table
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 38 62

   * - Deprecated Alias / Method
     - Canonical Replacement
   * - ``fullpos.vector_interpolate``
     - ``fullpos.regrid_vector``
   * - ``fullpos.regrid_zarr``
     - ``fullpos.stream_regrid(..., output_store=...)``
   * - ``da.fp.regrid_zarr`` / ``ds.fp.regrid_zarr``
     - ``da.fp.stream_regrid(..., output_store=...)`` / ``ds.fp.stream_regrid(..., output_store=...)``
   * - ``Regridder.apply_values``
     - ``Regridder.apply`` (or ``rg(values)``)
   * - ``fullpos.horizontal_interpolate``
     - ``fullpos.regrid`` (or ``fullpos.interpolation.horizontal_interpolate``)
   * - ``fullpos.bilinear_interpolate``, ``nearest_interpolate``, ``quadratic12_interpolate``, ``average_interpolate``
     - ``fullpos.regrid(..., method=...)`` or ``fullpos.interpolation.<name>``
   * - ``fullpos.conservative_interpolate``, ``mass_weighted_conservative_interpolate``, ``healpix_interpolate``
     - ``fullpos.regrid(..., method="conservative")`` or ``fullpos.interpolation.<name>``
   * - ``fullpos.masked_surface_interpolate``
     - ``fullpos.regrid(..., method="masked")`` or ``fullpos.interpolation.masked_surface_interpolate``
   * - ``fullpos.knn_interpolate``, ``voronoi_interpolate``, ``fe_interpolate``, ``restructure_interpolate``
     - ``fullpos.regrid(..., method=...)`` or ``fullpos.interpolation.<name>``

Backend Architecture
--------------------

Horizontal interpolation runs on the standalone Pure-Rust OpenIFS CY49R1 engine
in ``fullpos-horizontal`` (exposed via ``fullpos._fullpos_rs`` and the
``fullpos._ectrans`` compatibility shim). There is no Python fallback and zero
external Fortran/C runtime dependencies.

Native OpenIFS CY49R1 kernel coverage:

* ``bilinear``: ``SUHOW1``/``SUHOW2`` stencil address & weight setup + ``FPINT4``.
* ``quadratic12``: ``SUHOW1``/``SUHOW2`` stencil address & weight setup + ``FPINT12``.
* ``quadratic12_monotonic`` (or ``method="quadratic12", shape_preserving=True``):
  OpenIFS ``FPINT12`` ``LDMONO`` 4-point enclosing stencil monotonicity clamp
  (recommended for bounded positive scalars such as specific humidity ``q`` and
  ``tcwv``).
* ``nearest``: ``SUHOX1`` halo address setup + ``FPNEAR``.
* ``average``: ``SUHOX1`` halo address setup + ``FPAVG``.

Performance, Precision & Memory Design
--------------------------------------

* **Native ``float32`` and ``float64`` streaming**: zero-copy NumPy input borrows
  stream directly into a single output buffer in the requested precision without
  allocating duplicate ``f64`` 3D copies.
* **Compact bounded LRU plan cache**: ``SUHOW1``/``SUHOW2``/``SUHOX1`` weights
  and ``u32`` stencil indices are computed once per grid pair and reused across
  all 137 model levels and timesteps (capacities tunable via
  :class:`~fullpos.RuntimeConfig`, evictable via
  ``clear_caches(include_thread_pools=...)``).
* **Native polar guard-row handling**: polar rows outside ``[src_lats[2], src_lats[-3]]``
  are resolved directly in Rust in the same pass, eliminating legacy Python polar
  fallback loops and duplicate full-grid buffers.
* **Memory-safe halo poles & clean masked columns**: fixes legacy Fortran
  ``SUHOX1`` ``kdgsa=1`` North Pole out-of-bounds stack reads and legacy C
  uninitialized ``PyArray_EMPTY`` heap memory on ``ldmask == 1`` columns.
* **Verified ERA5 1979-01 137L ``N320 -> F480`` ``q`` monotonic benchmark
  (40-core x86_64 Linux HPC node, 28 threads)**:

  * ``f64``: ``24.89 s -> 0.509 s`` cold (**48.9x**), ``27.09 s -> 0.388 s`` warm
    (**69.9x**); peak RSS ``6,953.5 -> 2,631.0 MiB`` (**-62.2%**);
    ``max_abs = 7.04e-16`` vs production Fortran.
  * ``f32``: ``19.79 s -> 0.534 s`` cold (**37.0x**), ``19.82 s -> 0.381 s`` warm
    (**52.0x**); peak RSS ``7,234.8 -> 1,385.3 MiB`` (**-80.9%**);
    ``max_abs = 9.31e-10`` (``norm_rel = 4.32e-8``).

Usage Examples
--------------

xarray DataArray / Dataset Interpolation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from fullpos import horizontal_interpolate

   q_f480 = horizontal_interpolate(
       model_ds,
       source_grid="N320",
       target_grid="F480",
       method="quadratic12_monotonic",
       variables=["q"],
       chunks={"time": 1, "hybrid": 137},
   )

Packed Reduced Gaussian Input
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Packed octahedral (``O<N>``) and classic reduced Gaussian (``N<N>`` with
``GRIB_pl`` / ``source_pl``) fields are interpolated directly on the native
Rust path without spectral pre-regridding:

.. code-block:: python

   out = horizontal_interpolate(
       packed_values,
       source_grid="O96",
       target_grid="F480",
       method="quadratic12_monotonic",
   )

Nearest, Average, and Land/Sea Masks
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from fullpos import horizontal_interpolate, land_sea_mask_to_grid, masked_surface_interpolate

   source_sea = land_sea_mask_to_grid(lsm, target_grid="O96", kind="sea")
   target_sea = land_sea_mask_to_grid(lsm, target_grid="F160", kind="sea")

   sst_f160 = horizontal_interpolate(
       sst,
       source_grid="O96",
       target_grid="F160",
       method="average",
       source_mask=source_sea,
       target_mask=target_sea,
       chunks={"time": 1},
   )

   sst_f480 = masked_surface_interpolate(
       sst,
       land_sea_mask=lsm,
       source_grid="O96",
       target_grid="F480",
       kind="sea",
       method="average",
       chunks={"time": 1},
   )

Phase 3A & 3B — Masked Surface/SST (``SUHOWLSM``/``FPINT4X``) & Regular Lat/Lon (``LL``) Sources
------------------------------------------------------------------------------------------------

* **Native Masked Interpolation Across All Methods**: ``horizontal_interpolate``,
  ``masked_surface_interpolate``, and ``masked_regrid_*`` support
  ``source_mask``, ``target_mask``, NaN bitmaps, ``missing_value``, and coastal
  ``fallback_radius`` across ``bilinear`` (16-pattern ``FPINT4X`` /
  ``SUHOWLSM``), ``quadratic12`` (adaptive-degree Lagrange ``SUHOWLSM``),
  ``quadratic12_monotonic``, ``average``, and ``nearest`` with zero land bleed.
  Low-level PyO3/Python entry points: ``fpint4x_kernel``,
  ``horizontal_masked_regular_kernel``,
  ``horizontal_masked_regular_kernel_batch``.
* **Regular Lat/Lon (``LL``) Sources & Unified Native ``reduced_gg``**:
  ``LL1.0``, ``LL0.25``, ``LL2.0x5.0``, and custom ``RegularLatLonGrid`` grids
  are supported as both ``source_grid`` and ``target_grid`` in ``regrid``,
  ``regrid_values``, and ``horizontal_interpolate`` (handling ascending or
  descending latitudes, ``0..360`` or ``-180..180`` longitudes, cyclic 360°
  seam trimming, and ``SLEXTPOL`` across-pole virtual rows natively in Rust).
  Grid helpers exported at top level: ``RegularLatLonGrid``,
  ``regular_latlon_grid``, ``parse_regular_latlon_grid``,
  ``is_regular_latlon_grid``, ``grid_latitudes``, ``grid_longitudes``.

Phase 4C — Physical Corrections, Rotation, Bicubic QM / WENO & Projected Grids
------------------------------------------------------------------------------

* **16-Point Bicubic QM, 2D WENO & ``SLEXTPOL``**: ``horizontal_interpolate``
  adds ``method="cubic_qm"`` (OpenIFS ``lascaw_clo`` + ``LAQMLIMITER``),
  ``method="weno"`` (``LAITRI_WENO``), and opt-in ``polar_mode="slextpol"``
  (smooth across-pole virtual rows up to +/-90 deg; default ``"legacy"``
  preserves exact Phase-2 parity).
* **Regional Projected Grids (``ProjectedGrid``)**:
  ``lambert_conformal_grid``, ``mercator_grid``, ``polar_stereographic_grid``,
  and ``rotated_latlon_grid`` (with ``is_projected_grid``) are accepted as
  ``target_grid`` in ``horizontal_interpolate`` and ``regrid``, returning
  ``("y", "x")`` arrays with 2D ``latitude``/``longitude`` coordinates and
  CF/GRIB projection metadata.
* **Vector & Tensor Rotation**: ``rotate_vector_field`` (``FPGEO``),
  ``rotate_tensor_field`` (``FPTENSOR``), and ``rotate_winds_to_grid`` align
  geographic winds and 2x2 tensors to projected grid axes.
* **Physical Surface Orography Correction, Clipping & ``FPACHMT``**:
  ``correct_surface_orography`` (``FPCORPHY``/``FPPS``/``FPSATURCAP``),
  ``clip_physical_fields`` (``FPCLIPHY``/``FPCORDYN``/``FPHOR12`` including
  CY50R1 ``srex``, ``xclph``, ``xclphmf``, ``xvein``, ``xvmaxth`` presets),
  ``diagnose_simulated_reflectivity`` (CY50R1 ``GPPRS0D``),
  ``diagnose_sim_ref_max`` (CY50R1 ``GPPSIMRX``), and
  ``diagnose_surface_achmt`` (Louis 1979 / Geleyn 1988 ``FPACHMT`` 2m/10m
  surface diagnostics).

ECMWF MIR ``NonLinear`` Missing-Value Policies
----------------------------------------------

Weighted horizontal methods (``conservative``, ``bilinear`` / ``quadratic12`` /
``average``, ``voronoi``, ``knn``, and ``fe``) accept unified ``nonlinear=`` /
``missing_policy=`` options matching ECMWF ``MIR 1.30.2``
``src/mir/method/nonlinear/*.cc``:

* ``"missing_if_all_missing"`` (``"missing_if_all"`` / ``"renormalize"``):
  zero-weights missing entries and renormalizes over valid contributing
  weights; emits ``NaN`` only when all contributing weights are missing.
* ``"missing_if_any_missing"`` (``"missing_if_any"``): emits ``NaN`` if any
  nonzero-weight stencil source entry is missing or masked.
* ``"missing_if_heaviest_missing"`` (``"missing_if_heaviest"``): emits ``NaN``
  if the heaviest-weighted stencil entry (strict ``<`` tie-break) is missing;
  otherwise renormalizes over valid weights.
* ``"heaviest"``: snaps unconditionally to the single stencil source entry with
  the largest weight (weight ``1.0`` for heaviest, ``0.0`` for others), even
  when all inputs are finite; emits ``NaN`` if that entry is missing.

Spectral regridding (``method="linear"`` / ``"spectral"`` on Gaussian pairs)
preserves ``missing_policy="error" | "ignore"`` for backward compatibility.

3D Spherical Cartesian Vector Regridding (``MIR vector``)
---------------------------------------------------------

Horizontal vector fields ``(u, v)`` suffer from azimuth coordinate singularities
near the North and South Poles (``±90°``) when interpolated independently as
scalars. ``regrid_vector`` / ``vector_interpolate`` and ``Regridder.apply_vector``
execute horizontal weights in 3D unit-sphere Cartesian space ``(vx, vy, vz)`` via a
fused target-row-tiled CSR kernel (``apply_weights_csr_vector``) with zero
full-grid Cartesian intermediate allocations:

* **All grid families & weight engines**: supports ``F``/``O``/``N``, ``LL``,
  ``H``/``HN``, ``ProjectedGrid``, ``CurvilinearGrid``, and ``UnstructuredGrid``
  across ``bilinear``, ``quadratic12``, ``conservative``, ``conservative2``,
  ``voronoi``, ``knn``, ``fe``, ``nearest``, ``average``, and ``restructure``.
* **Coupled ``(u, v)`` missing-value handling**: any non-finite ``u`` or ``v``
  (or ``src_mask == False``) marks the entire vector as missing across all
  ECMWF ``MIR`` ``NonLinear`` policies.
* **Grid-azimuth wind rotation**: ``rotate_from_grid=True`` and
  ``rotate_to_grid=True`` compute local tangent bases for all 9 ``ProjectedGrid``
  projections and 2D ``CurvilinearGrid`` meshes (spherical tangent differences).
* **Zero-copy ``.fpw`` mmap & lazy Dask**: ``Regridder.apply_vector`` reuses
  memory-mapped CSR weights and executes lazily over ``dask.array`` inputs via
  ``map_blocks``.

.. code-block:: python

   from fullpos import Regridder, regrid_vector

   u_ll, v_ll = regrid_vector(
       u_o320,
       v_o320,
       source_grid="O320",
       target_grid="LL0.25",
       method="bilinear",
       nonlinear="missing_if_heaviest_missing",
   )

   rg = Regridder("O320", proj_grid, method="bilinear")
   u_grid, v_grid = rg.apply_vector(u_o320, v_o320, rotate_to_grid=True)

ECMWF MIR ``FrameFilter`` Boundary Ring Extraction (``frame=N``)
----------------------------------------------------------------

Limited-area NWP lateral boundary conditions (LBCs) only require an outer
perimeter ring of ``frame`` grid rows/columns rather than the full interior
domain. ``frame_filter``, ``frame_indices``, and ``frame_expand`` implement
ECMWF ``MIR`` ``FrameFilter`` semantics in Pure Rust across 2D structured
grids (``LL*``, ``F*``, all 9 ``ProjectedGrid`` projections including ``laea``,
``transverse_mercator``, ``albers``, ``lambert_lam``, and ``space_view``, and
``CurvilinearGrid``) and packed reduced Gaussian grids (``O*`` and classic
reduced ``N*``):

* **``mode="mask"`` (default)**: preserves the full domain shape and fills
  interior points with ``fill_value`` (``NaN`` by default) in a single
  Rayon-parallel pass without allocating a boolean mask.
* **``mode="compact"``**: extracts only the boundary-ring points in
  deterministic row-major order ``(..., n_frame)``, alongside boundary
  indices and ``(latitude, longitude)`` coordinates via ``frame_indices``.
* **``frame_expand``**: scatters compact boundary-ring values back onto the
  full 2D or reduced Gaussian grid domain.
* **Edge-case preservation**: when ``2 * frame >= ny`` or ``2 * frame >= nx``
  (or ``2 * frame >= pl[j]`` on a reduced Gaussian ring), all points along that
  axis or ring are preserved verbatim.

.. code-block:: python

   from fullpos import frame_expand, frame_filter, frame_indices

   # Mask interior of a regional ProjectedGrid field keeping a 4-row LBC frame
   masked = frame_filter(da_proj, frame=4)

   # Extract compact 1D LBC values + coordinates and scatter back bit-exact
   lbc = frame_filter(da_proj, frame=4, mode="compact")
   idx = frame_indices(proj_grid, frame=4)
   restored = frame_expand(lbc, grid=proj_grid)

Geographic Area Cropping & Longitude Shifting (``MIR area`` / ``shift``)
------------------------------------------------------------------------

``crop_area(obj, area=(north, west, south, east), ...)`` and
``shift_longitude(obj, ...)`` implement Pure-Rust ECMWF ``MIR`` geographic
bounding-box subsetting and longitude convention shifting across all grid
families (``F``/``O``/``N``, ``LL``, ``H``/``HN``, ``ProjectedGrid``,
``CurvilinearGrid``, ``UnstructuredGrid``, and ``CubedSphereGrid``):

* **Zero-meshgrid regular 2D & zero-allocation reduced Gaussian kernels**:
  regular ``LL``/``F*`` grids resolve ``O(nlat + nlon)`` row/column slices and
  fuse cyclic seam wraps into a single Rayon pass; reduced Gaussian ``O*``/``N*``
  grids compute per-ring longitude runs in ``O(nlat)`` without materializing
  global 1D coordinates and emit updated ``GRIB_pl`` row counts.
* **Prime-meridian & antimeridian wrapping, polar caps & full-longitude bands**:
  handles ``0°``/``360°`` and ``±180°`` crossings cleanly, returning monotonic
  west-to-east longitude coordinates and updated ``GRIB_*`` Section 3 metadata
  compatible with ``gribx>=0.6.0``.
* **2D curvilinear/projected cutouts**: supports both tight 2D bounding-index
  cutouts (``mode="bbox"``, with optional ``mask_outside=True`` and periodic
  ``periodic_x`` seam wrapping while preserving CF ``grid_mapping``) and 1D
  packed exact cutouts (``mode="packed"``).
* **Fused longitude shifting**: ``shift_longitude`` converts ``[0, 360) <-> [-180, 180)``
  or arbitrary western boundary ``west`` / ``shift`` offsets in a single Rayon
  pass without intermediate ``np.roll`` copies.

.. code-block:: python

   from fullpos import crop_area, shift_longitude

   # Antimeridian-crossing Pacific cutout on an octahedral reduced Gaussian Dataset
   pacific = crop_area(ds_o320, area=(60.0, 140.0, -60.0, -120.0))

   # Shift global fields from [0, 360) to [-180, 180) in a single Rayon pass
   ds_pm180 = shift_longitude(ds_f480, convention="[-180, 180)")

ECMWF MIR ``GridBoxStatistics`` Area-Overlap Statistical Reductions
-------------------------------------------------------------------

``gridbox_statistics``, ``conservative_interpolate(..., stat=...)``, and
``regrid(..., method="conservative", stat=...)`` compute cell-level statistical
reductions over exact spherical cell-overlap footprints reused from
``ConservativePlan`` across ``F``/``O``/``N`` Gaussian, Regular Lat-Lon
(``LL``), and HEALPix (``H``/``HN``) grids:

* **All 13 ECMWF MIR 1.30.2 reductions**: ``"mean"``, ``"weighted_mean"``
  (delegated to ``ConservativePlan`` tiled SpMM), ``"sum"``, ``"min"``,
  ``"max"``, ``"count"``, ``"variance"``, ``"stddev"``, ``"median"``,
  ``"median_integral"``, ``"mode"``, ``"mode_integral"``, and
  ``"mode_boolean"``.
* **Continuous & area-weighted quantiles**: ``stat="quantile", quantile=q``
  (``0.0 <= q <= 1.0``) with both unweighted sample quantiles
  (``weighted_quantile=False``) and spherical overlap-area-weighted quantiles
  (``weighted_quantile=True``).
* **Full ``MissingValueMode`` support**: ``"missing_if_all_missing"`` /
  ``"renormalize"``, ``"missing_if_any_missing"`` / ``"strict"``,
  ``"missing_if_heaviest_missing"``, and ``"heaviest"``.

.. code-block:: python

   from fullpos import conservative_interpolate, gridbox_statistics, regrid

   tmax_ll1 = gridbox_statistics(t2m_o320, target_grid="LL1.0", stat="max")
   p95_ll1 = conservative_interpolate(
       precip_o320,
       target_grid="LL1.0",
       stat="quantile",
       quantile=0.95,
       weighted_quantile=True,
   )
   std_ll1 = regrid(t2m_o320, target_grid="LL1.0", method="conservative", stat="stddev")

Positive-Definite Property-Preserving Conservative Remapping (``FCT`` / ``CAAS``)
---------------------------------------------------------------------------------

``conservative_interpolate``, ``mass_weighted_conservative_interpolate``,
``regrid(..., method="conservative" | "conservative2", ...)``, and standalone
:func:`~fullpos.interpolation.conservative.caas_filter` provide Pure-Rust
mass-conserving bounds- and positivity-preservation filters over area weights
``A_j`` or mass weights ``A_j * dp_j``:

* **``property_preservation="caas"`` (Clip-And-Assured-Sum, Bradley et al. 2019)**:
  clips target cells to ``[lo_j, hi_j]`` and redistributes mass discrepancy
  proportionally to available headroom using Neumaier compensated ``f64``
  summation with residual polishing (``< 1e-14`` global integral error).
* **``property_preservation="fct"`` (Flux-Corrected Transport, Zalesak 1979)**:
  blends monotone 1st-order ``f_lo`` with 2nd-order ``f_hi`` via balanced
  positive/negative antidiffusive flux limiting so ``sum(w_j * delta_j^lim) == 0``
  identically while preserving strict local/global bounds and ``O(h^2)`` smooth
  convergence.
* **Bounds & positivity controls**: ``bounds="local"`` (exact overlap-stencil
  extrema) or ``bounds="global"``, intersected with optional ``min_val`` (e.g.
  ``min_val=0.0``) and ``max_val``. Masked/``NaN`` cells remain ``NaN``.

.. code-block:: python

   from fullpos import conservative_interpolate, mass_weighted_conservative_interpolate

   precip_ll = conservative_interpolate(
       precip_o320,
       target_grid="LL0.25",
       order=2,
       limiter="none",
       property_preservation="fct",
       bounds="local",
       min_val=0.0,
   )
   q_ll = mass_weighted_conservative_interpolate(
       q_o320,
       target_grid="LL0.25",
       sp=sp_o320,
       a=ak,
       b=bk,
       order=2,
       property_preservation="caas",
       min_val=0.0,
   )

Arakawa-C Staggered Ocean Grid Operators & Flux-Conservative Vector Regridding
------------------------------------------------------------------------------

:class:`~fullpos.ocean_cgrid.ArakawaCGrid` represents staggered ``T`` / ``U`` / ``V`` / ``F``
ocean meshes (``NEMO`` / ``ORCA``, ``MITgcm``, ``MOM6``) with automatic spherical
great-circle metric inference (``e1t/e2t/e1u/e2u/e1v/e2v/e1f/e2f``), coastline land-sea
masks (``tmask/umask/vmask/fmask``), zonal periodicity (``periodic_x``), and tripolar
Arctic north-fold continuity (``north_fold="none" | "T" | "F"``):

* :func:`~fullpos.ocean_cgrid.cgrid_divergence`: exact finite-volume ``T``-cell divergence
  with optional vertical ``e3u/e3v/e3t`` volume-transport weighting and zero-flux coastlines.
* :func:`~fullpos.ocean_cgrid.cgrid_vorticity`: exact ``F``-point Kelvin–Stokes relative
  vorticity with ``fmask`` and ``free_slip`` / ``no_slip`` / ``masked`` coastline options.
* :func:`~fullpos.ocean_cgrid.cgrid_to_agrid` & :func:`~fullpos.ocean_cgrid.agrid_to_cgrid`:
  flux/metric-weighted face-to-center and 3D spherical center-to-face reconstruction with
  zero cross-coastline bleeding and tripolar north-fold vector sign handling.
* :func:`~fullpos.ocean_cgrid.regrid_staggered_vector`: coastline-masked wet-only flux
  conversion, 3D spherical Cartesian vector rotation, and conservative / horizontal remapping
  onto any ``FullPos`` A-grid or target :class:`~fullpos.ocean_cgrid.ArakawaCGrid` (``C -> A``
  and ``C -> C``).

.. code-block:: python

   from fullpos import (
       ArakawaCGrid,
       cgrid_divergence,
       cgrid_vorticity,
       regrid_staggered_vector,
   )

   cgrid = ArakawaCGrid(t_lat, t_lon, tmask=tmask, periodic_x=True, north_fold="F")
   div_t = cgrid_divergence(u_c, v_c, cgrid)
   vort_f = cgrid_vorticity(u_c, v_c, cgrid, coastline="free_slip")
   u_ll, v_ll = regrid_staggered_vector(u_c, v_c, source_grid=cgrid, target_grid="LL0.25")

ESMF / SCRIP / CDO Sparse Weight Interoperability
-------------------------------------------------

``Regridder.from_esmf_weights``, ``Regridder.from_scrip_weights``,
``Regridder.to_esmf_weights``, and ``Regridder.to_scrip_weights`` (plus
``load_esmf_weights``, ``load_scrip_weights``, ``save_esmf_weights``, and
``save_scrip_weights``) provide pure-Rust interoperability with external
ESMF, SCRIP, and CDO sparse NetCDF weight files and in-memory ``xarray.Dataset``
matrices:

* **Zero-``scipy`` Rust 2-pass COO<->CSR conversion**: validates 1-based indices,
  sorts columns per row, coalesces duplicate ``(row, col)`` entries, and
  handles empty ``nnz == 0`` matrices natively in Rust.
* **Automatic format, unit & grid inference**: auto-detects ESMF
  (``row``/``col``/``S``) and SCRIP/CDO (``dst_address``/``src_address``/
  ``remap_matrix``), converts ``radians``/``degrees`` coordinates, infers
  ``RegularLatLonGrid``, ``CurvilinearGrid``, or ``UnstructuredGrid`` from
  ``*_grid_dims`` and center coordinates, and preserves optional
  ``area_a``/``area_b``, ``frac_a``/``frac_b``, and ``mask_a``/``mask_b``
  attributes.
* **Full ``Regridder`` feature parity**: imported regridders support scalar
  ``apply``, 3D Cartesian ``apply_vector``, ``.fpw`` read-only ``mmap``
  persistence (``save_weights``), ``to_scipy_csr``, ``MIR NonLinear``
  missing-value policies, native ``float32``/``float64`` batches, and lazy
  ``dask.array.map_blocks``.

.. code-block:: python

   from fullpos import Regridder

   # Load an external SCRIP / CDO or ESMF NetCDF weight file
   rg = Regridder.from_scrip_weights("weights_scrip.nc")
   out = rg(ds["tos"])

   # Export FullPos weights to ESMF or SCRIP/CDO NetCDF (or in-memory Dataset)
   rg_cons = Regridder("O320", "LL0.25", method="conservative")
   rg_cons.to_esmf_weights("weights_esmf.nc")
   ds_scrip = rg_cons.to_scrip_weights()

LAEA, Geostationary ``space_view``, and Cubed-Sphere Grids
-----------------------------------------------------------

* **Lambert Azimuthal Equal Area (``ProjectedGrid.laea`` / ``laea_grid``, GDT 3.140)**:
  supports both spherical and ellipsoidal (Snyder 1987 authalic latitude) forward/inverse
  mappings, analytical local wind rotation ``(cos_alpha, sin_alpha)``, equal-area
  scale factors ``(h, k)`` with ``h * k == 1``, CF-1.8 ``to_cf_grid_mapping()``,
  and ``to_grib_attrs()``.
* **Geostationary Satellite View (``ProjectedGrid.space_view`` / ``space_view_grid``, WMO GDT 3.90)**:
  supports ``sweep_axis="x" | "y"`` (GOES-R vs Meteosat/Himawari), spherical and
  ellipsoidal Earth models, strict horizon visibility masking (``earth_disk_mask()``,
  off-disk points cleanly ``NaN``), and analytical local wind rotation.
* **Cubed-Sphere Grids (``CubedSphereGrid`` / ``cubed_sphere_grid`` / ``"C<N>"``)**:
  6-panel gnomonic ``"equiangular"`` (FV3/GEOS) and ``"equidistant"`` grids with
  ``(6, N, N)`` centers, ``(6, N+1, N+1)`` corners, exact spherical cell areas
  summing to ``4*pi*R^2``, watertight dual mesh connectivity, and direct support
  across ``conservative``, ``fe``, ``knn``, ``voronoi``, ``nabla_*``,
  ``regrid_vector``, and ``Regridder`` (accepting both ``(..., 6, N, N)`` and
  flattened ``(..., 6*N*N)`` arrays).

ECMWF MIR 2.0 Projections, Grids, Weight Cleanup & Stable KNN
--------------------------------------------------------------

* **New regional projections (expanding ``ProjectedGrid`` to 9 projections)**:
  added :func:`~fullpos.transverse_mercator_grid` (``TransverseMercator``,
  GDT 3.12 with 6th-order Karney Clenshaw + ``tau'``),
  :func:`~fullpos.albers_grid` (``Albers`` equal-area conic, GDT 3.31 with
  3-term authalic latitude + Newton polish and off-domain masking), and
  :func:`~fullpos.lambert_lam_grid` (Lambert conformal LAM, GDT 3.33), with
  analytical inverses, 1D trig hoisting, and CF-1.8 ``to_cf_grid_mapping()``
  parity across all 9 ``ProjectedGrid`` projections.
* **Irregular lat/lon, LFRic cubed-sphere & named ``eckit::geo`` grids**:
  added :func:`~fullpos.irregular_latlon_grid` and
  :func:`~fullpos.is_irregular_latlon_grid` for monotonic variable-spacing
  tensor-product meshes, :func:`~fullpos.lfric_cubed_sphere_grid`
  (``CS-LFR-<n>[-C|-V|-E]``), and :func:`~fullpos.named_grid` presets
  (``LAEA-EFAS-5km``, ``SMUFF-OPERA-2km``, and standard shorthands), alongside
  ``GridSpec`` round-trip helpers :func:`~fullpos.from_grid_spec`,
  :func:`~fullpos.to_grid_spec`, and :func:`~fullpos.parse_grid` (supporting
  ``dict``/JSON specs and ``gribx.grid_spec(...)`` mappings).
* **CSR weight cleanup & deterministic KNN tie-breaking**: added
  ``weight_prune_epsilon`` (via :class:`~fullpos.RuntimeConfig` and per-call
  KNN/FE/``Regridder`` options) backed by in-place ``CsrWeights::cleanup`` and
  single-weight ``1.0`` snapping; added deterministic tolerance-based KNN
  tie-breaking (``nearest_with_tol``, ``k_nearest_stable``,
  ``within_radius_stable``, ``Sample``/``SortedSample``, and
  ``cressman_fallback_nearest`` / ``Cressman::fallback_nearest``) plus 3D
  ellipsoid ``FiniteElement`` interpolation.

Cloud-Native Zarr v3 & Icechunk Out-of-Core Streaming
-----------------------------------------------------

``stream_regrid``, ``regrid_zarr``, and ``Regridder.apply_chunked`` provide a
bounded-memory streaming bridge for large Zarr v3, Icechunk, and Dask datasets:

* **Horizontal plane integrity & chunk alignment**: keeps horizontal axes intact
  (``-1`` chunk) so native Rust spectral, spatial, conservative, and ``.fpw``
  ``mmap`` CSR kernels run without splitting stencils, while streaming along
  outer dimensions in ``batch_size`` or ``chunks`` windows.
* **Out-of-core Zarr v3 & Icechunk writes**: initializes target coordinates,
  CF-1.8 ``grid_mapping`` hygiene, target grid attributes, and chunk encoding
  once (``compute=False``) and streams region slices via
  ``to_zarr(..., region=...)`` so peak RSS remains ``O(batch_size * n_tgt)``.
* **Vector pairs & vertical hooks**: supports coupled 3D Cartesian
  ``vector_pairs`` (``apply_vector``) and optional per-chunk ``vertical_fn``
  post-processing, plus Icechunk ``Session`` / ``Repository`` stores and
  optional ``commit_message``.

* **Rust-core dynamic memory-adaptive planner**: ``batch_size="auto"`` and
  ``max_mem="auto"`` (default) probe live OS, cgroup v1/v2, and Slurm/PBS
  memory availability plus process RSS via :func:`~fullpos.probe_system_memory`
  without spawning subprocesses, automatically choosing between:

  1. ``"direct_single_pass"`` aligned streaming (zero temporary disk),
  2. ``"zarr_v3_sharded"`` zero-temp Zarr v3 native ``ShardingCodec`` emission
     (large aligned outer shards enclosing small timeseries inner chunks), and
  3. ``"two_stage_temp_store"`` minimal-I/O two-stage out-of-core rechunking when
     extreme orthogonal spatial-to-timeseries transposes exceed ``max_mem``.

  During execution, a closed-loop RSS governor monitors real process RSS growth
  and dynamically shrinks or coalesces aligned batch windows. Use
  :func:`~fullpos.plan_stream_regrid` to inspect the :class:`~fullpos.StreamRegridPlan`
  (including Jupyter HTML repr and ``.execute()``) before running.

.. code-block:: python

   from fullpos import Regridder, plan_stream_regrid, regrid_zarr, stream_regrid

   # Inspect the Rust-planned memory budget, sharding, and I/O strategy first
   rg = Regridder.from_weights("o320_to_ll025.fpw", mmap=True)
   plan = plan_stream_regrid(
       "era5_o320.zarr",
       regridder=rg,
       chunks={"time": 24, "latitude": 32, "longitude": 32},
       max_mem="auto",
       output_store="era5_ll025_v3.zarr",
   )
   ds_out = plan.execute()

   # Or stream directly with default auto batching & closed-loop RSS control
   ds_out = regrid_zarr(
       "era5_o320.zarr",
       "era5_ll025_v3.zarr",
       regridder=rg,
       vector_pairs=[("u", "v")],
       zarr_format=3,
       overwrite=True,
   )

   # Stream directly into a writable Icechunk Session and commit
   ds_ic = stream_regrid(
       ds_source,
       regridder=rg,
       batch_size="auto",
       output_store=writable_session,
       commit_message="Regrid O320 -> LL0.25",
   )

Multi-Process Concurrency Protection & ``WorkerPoolPlan``
---------------------------------------------------------

Spawning multiple Python worker processes around Rayon-parallel FullPos kernels
can duplicate RSS and oversubscribe logical CPUs unless worker counts and thread
caps are coordinated against live host/container memory:

* **``probe_system_memory()``**: reads OS memory, nested cgroup v1/v2 limits,
  Slurm/PBS scheduler ceilings, and live process RSS with zero subprocesses.
* **``plan_worker_pool(...)``**: returns an inspectable
  :class:`~fullpos.WorkerPoolPlan` setting ``num_workers``,
  ``rayon_threads_per_worker``, ``per_worker_budget_bytes``,
  ``estimated_total_rss_bytes``, optional ``vertical_chunk_levels``, and
  ``env_recommendations`` (``FULLPOS_NUM_WORKERS``, ``RAYON_NUM_THREADS``,
  ``OMP_NUM_THREADS="1"``, ``OPENBLAS_NUM_THREADS="1"``).
* **Low-RAM personal-PC guard (``<= 32 GiB``)**: when effective total memory
  is ``<= 32 GiB``, ``plan_worker_pool`` sets ``low_ram_clamped=True`` and
  clamps ``num_workers = 1`` so FullPos uses intra-process Rayon parallelism
  without multi-process RSS duplication or swap (and caps
  ``vertical_chunk_levels <= min(nlev, 4)`` when co-sizing vertical levels).
* **Worker environment & ``ProcessPoolExecutor`` helpers**: use
  ``with plan.env_guard():`` around pool creation and unpack
  ``ProcessPoolExecutor(**plan.executor_kwargs())`` (which enforces
  ``mp_context=mp.get_context("spawn")`` and ``initializer=configure_worker_env``).
  Setting ``FULLPOS_NUM_WORKERS`` in the environment also acts as an upper cap
  on worker count; ``extra_private_bytes`` reserves per-worker private state.
* **Co-sizing with streaming & xarray**: ``plan_stream_regrid`` and
  ``stream_regrid`` accept ``num_workers``, ``extra_private_bytes``,
  ``total_levels``, ``per_level_bytes``, ``memory_estimate``, ``accumulator``,
  and ``policy=`` (:class:`~fullpos.PlannerPolicy`, defaulting to ``None`` /
  ``"auto"``; also accepted by ``plan_worker_pool``, ``regrid_zarr``, and
  ``plan_vertical_chunk_levels``). For vertical accumulators,
  :func:`~fullpos.plan_vertical_chunk_levels` derives ``extra_private_bytes``
  and level budgets directly from ``accumulator.estimate_memory_bytes(1)``, and
  ``da.fp.plan_worker_pool(level_dim=...)`` / ``ds.fp.plan_worker_pool(level_dim=...)``
  derive level sizes directly from ``xarray`` dimensions.

.. code-block:: python

   from concurrent.futures import ProcessPoolExecutor
   from fullpos import plan_worker_pool

   pool_plan = plan_worker_pool(
       task_count=16,
       per_worker_base_bytes=256 * 1024**2,
       extra_private_bytes=128 * 1024**2,
       max_mem="auto",
   )
   with pool_plan.env_guard():
       with ProcessPoolExecutor(**pool_plan.executor_kwargs()) as pool:
           results = list(pool.map(worker_fn, tasks))

Dynamic Hardware × Operator × Data Batching & Row-Tiled CSR Streaming (``#96``, ``#98``, ``#101``, ``#106``)
-------------------------------------------------------------------------------------------------------------

Horizontal pipelines (``regrid``, ``horizontal_interpolate``, ``conservative_regrid`` /
``conservative_interpolate``, ``gridbox_statistics``, ``regrid_vector``, unstructured
interpolation, ``area`` / ``surface`` / ``masks``, and ``Regridder``) default to
``chunk_size="auto"`` governed by :func:`~fullpos.plan_dynamic_batch_size` and
:class:`~fullpos.OperatorCostProfile` under active :class:`~fullpos.ResourceBudget`
and :func:`~fullpos.scoped_threads` contexts:

* **Zero-overhead fast path**: unconstrained contiguous single-pass NumPy inputs run on
  the native Rust path with zero extra Python slab copies; tight budgets, explicit
  integer ``chunk_size``/``chunks``, or lazy Dask inputs automatically stream across
  slabs and Dask blocks.
* **Row-tiled CSR & streaming weights I/O**: conservative and cubed-sphere CSR builders
  use two-pass / row-tiled assembly (``build_row_tiled_csr``, ``chunks_to_csr``,
  ``apply_csr_slabs``) bounded by :class:`~fullpos.RuntimeConfig` cache limits, while
  ``.fpw`` / ESMF / SCRIP weight loaders stream chunks without full-payload copies.
