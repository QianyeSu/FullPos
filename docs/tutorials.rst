Tutorial Gallery
================

FullPos ships **14** applied Jupyter tutorial notebooks under
``docs/notebooks/`` (and pre-rendered interactive HTML exports in
``docs/tutorials/``) covering grids, horizontal interpolation, spectral
harmonics, vertical post-processing, severe weather, ocean coordinates, and
out-of-core Zarr streaming.

.. note::

   Unlike the core :doc:`quickstart` examples (which require only ``numpy``,
   ``xarray``, and ``fullpos``), the notebooks below use optional plotting
   packages (such as ``matplotlib`` or ``cartopy``) and/or optional I/O
   packages (``gribx>=0.5.0``, ``zarr``, ``netCDF4``) alongside ERA5 137-level
   or ORAS5 ocean datasets.

Grids & Horizontal Interpolation
--------------------------------

* ``docs/notebooks/01_grid_gallery.ipynb`` — **01 · Atmospheric & Ocean Grid Gallery**:
  Unified Pure-Rust geometry across Gaussian (``F``/``N``/``O``), regular
  lat/lon, HEALPix, Cubed-Sphere, Curvilinear (ORCA), Projected, and
  Unstructured grids.
* ``docs/notebooks/02_horizontal_and_coastal_lsm.ipynb`` — **02 · Horizontal Interpolation, Unstructured Meshes & Coastal Land-Sea Masking**:
  OpenIFS CY49R1 ``SUHOW``/``FPINT``, ``cubic_qm``, 2D ``weno``, across-pole
  ``slextpol``, HEALPix, ``knn_interpolate``, ``voronoi_interpolate``,
  ``fe_interpolate``, and coastal land-sea masking.
* ``docs/notebooks/03_conservative_vectors_and_weights.ipynb`` — **03 · Conservative Remapping, Vector/Tensor Winds & Reusable Weight I/O**:
  First/second-order & ``FCT``/``CAAS`` conservative remapping, coupled 3D
  unit-sphere vector regridding, and ``.fpw`` / ESMF / SCRIP weight I/O.

Spectral Harmonics & Filters
----------------------------

* ``docs/notebooks/04_spectral_harmonics_and_helmholtz.ipynb`` — **04 · Global Spherical Harmonics, Helmholtz Decomposition & HEALPix SH**:
  Pure-Rust ``ecTrans`` spherical harmonic transforms, vorticity/divergence,
  Helmholtz decomposition, and HEALPix spherical harmonics.
* ``docs/notebooks/05_spectral_filters_lam_and_schmidt.ipynb`` — **05 · Spectral Filters, Bi-Fourier LAM + Boyd E-Zone & Schmidt Stretched Sphere**:
  ``FPFILTER``, Cesàro/bandpass spectral filters, limited-area Bi-Fourier
  transforms with Boyd E-zone extension, and stretched/tilted Schmidt sphere
  transforms.

Vertical Coordinates & 3D Trajectories
--------------------------------------

* ``docs/notebooks/06_vertical_coordinates_credit_style.ipynb`` — **06 · Vertical Coordinates & APACHE Post-Processing (CREDIT Style)**:
  Isobaric vs. terrain-following hybrid ``eta`` coordinates across the Tibetan
  Plateau using ``APACHE``, ``PP2DINT``, and ``POS`` target dispatchers
  (pressure, isentropic, height, and PV surfaces).
* ``docs/notebooks/07_orography_927_and_ppm_surface.ipynb`` — **07 · OpenIFS 927 Changed-Orography, Conservative PPM & Surface Diagnostics**:
  OpenIFS 927 changed-orography remapping, conservative PPM vertical remapping,
  and surface diagnostics.
* ``docs/notebooks/08_aircraft_and_radiosonde_3d.ipynb`` — **08 · 3D Commercial Aircraft Flight-Track & Virtual Radiosonde Interpolation**:
  3D point sampling with ``interpolate_3d_points`` (``LAITLI``, ``LAITRI``,
  ``LAITRIQM3D``, ``LAITVSPCQM``, and ``LAITRI_WENO``) on native ``O320``
  reduced-Gaussian fields.
* ``docs/notebooks/09_semi_lagrangian_3d_trajectories.ipynb`` — **09 · 3D Semi-Lagrangian Air-Parcel Trajectories & Scheme Comparison**:
  Multi-timestep 3D air-parcel trajectory sampling with ``sample_trajectories``.

Circulation, Severe Weather, Ocean & Nabla
------------------------------------------

* ``docs/notebooks/10_overturning_msf_and_ivt.ipynb`` — **10 · Meridional Overturning, Atmospheric Rivers & Column Budgets**:
  Native multi-grid overturning mass streamfunction (Hadley/Walker), IVT, TCWV,
  and column energy budgets.
* ``docs/notebooks/11_severe_weather_diagnostics.ipynb`` — **11 · Synoptic & Severe Weather Diagnostics (ERA5 137L)**:
  CAPE/CIN, SRH, tropopause, freezing level, precipitation type, wind gust, and
  configurable thermodynamic thresholds.
* ``docs/notebooks/12_ocean_coordinates_and_cgrid.ipynb`` — **12 · Ocean Vertical Coordinates (z, sigma, sigma_0) & Arakawa C-Grid Operators**:
  EOS-80/TEOS-10 ocean potential density, vertical depth/sigma/isopycnal
  interpolation, and Arakawa C-grid divergence/vorticity/remapping.
* ``docs/notebooks/13_spherical_fvm_nabla_operators.ipynb`` — **13 · Spherical Finite-Volume Nabla Operators (MIR / Atlas fvm::Nabla)**:
  Dual-cell finite-volume gradient, divergence, curl, and Laplacian across all
  7 grid families.

Out-of-Core Streaming & Runtime Governance
------------------------------------------

* ``docs/notebooks/14_zarr_streaming_and_v041_governance.ipynb`` — **14 · O(1) Zarr Streaming, Vertical Accumulators & Open Governance**:
  ``O(1)``-RAM Zarr v3/Icechunk streaming, cooperative multi-worker planning,
  all 15 cross-chunk vertical streaming accumulators, ``.fp`` xarray accessors,
  and pure-Rust ``gribx`` GRIB2 interoperability.
