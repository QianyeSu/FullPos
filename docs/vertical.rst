Vertical Interpolation
======================

Backend Architecture
--------------------

Vertical interpolation and column diagnostics execute on the standalone
Pure-Rust ECMWF OpenIFS CY49R1 engine in ``fullpos-vertical`` (exposed via
``fullpos._fullpos_rs`` and the ``fullpos._vertical_native`` compatibility
shim). Zero external Fortran libraries are required.

Internal package structure:

* ``fullpos.vertical``: stable public API re-exported at top level.
* ``fullpos._vertical.api`` / ``pos.py``: validation, chunking, metadata
  preservation, and POS-style target dispatch.
* ``rust/fullpos-vertical``: cache-resident column-tiled (``TILE = 256..512``)
  implementations of:

  * **Hydrostatic & thermodynamic core**: ``GPHPRE``, ``GPGEO``, ``GPRCP``,
    ``GPTET``, ``GPPVO``.
  * **PP-chain interpolation**: ``PPINIT``, ``PPFLEV``, ``PPINTP``, ``PPITPQ``,
    ``PPSTA``, ``PPQ``, ``PPUV``, ``PPT``, ``PPT_OLD``, ``PP2DINT``, ``PPGEOP``,
    ``PPPMER``, ``ISRCHFLT``.
  * **Target-surface pressure solvers**: ``PPLETA``, ``PPLTETA``, ``PPLTP``,
    CY49R1 ``PPLTW`` (with single-precision-safe ``ZSECUR = EPSILON * 1000``),
    ``FPPS``, ``FPVIEW``, and ``CDCONF='M'`` model-level identity.
  * **Coupled boundary-layer & 927 terrain-following interpolation**: ``APACHE`` +
    ``LESCALE`` (``PORO1 != PORO2``, ``CTSTAR``, ``FPVIEW``, ``FPPS``) and
    end-to-end 3D horizontal-vertical remapping via :func:`remap_model_levels_3d`.
  * **Conservative pressure-thickness remapping**: 1st-order piecewise-constant
    and 2nd/3rd-order Colella–Woodward / Lin (2004) Piecewise Parabolic Method
    (PPM) with non-uniform-grid 4th-order edge reconstruction, monotone
    limiting, and optional strict positivity (``positive_definite=True``).

Verified Performance, Memory & Parity (Real 1979-01 ERA5 137L, 40-Core Linux HPC Node)
--------------------------------------------------------------------------------------

Cache-resident column tiling eliminates multi-gigabyte ``(ncol, nlev)``
temporary buffers while keeping full numerical fidelity against Fortran FULLPOS:

* ``vert_apache_f64`` (``542,080 x 137L -> 37P``, ``t, u, v, q``):
  ``49.53 s -> 0.795 s`` (**62.3x** faster); peak RSS
  ``30,827.0 -> 3,116.7 MiB`` (**-89.9%**); ``u, v, q`` **bit-exact ``0.0``**
  and ``t`` within ``1.71e-13 K`` (``norm_rel = 5.41e-16``).
* ``vert_apache_f32`` (native ``f32``): ``50.70 s -> 0.835 s`` (**60.7x**
  faster); peak RSS ``32,113.2 -> 1,677.6 MiB`` (**-94.8%**);
  ``norm_rel <= 5.68e-8``.
* ``vert_targets_f64`` (``542,080 x 137L``, ``P``/``theta``/``H``/``PV``):
  ``85.53 s -> 1.609 s`` (**53.2x** combined: ``P`` 38x, ``theta`` 42x, ``H``
  96x, ``PV`` **293x**); peak RSS ``13,879.3 -> 3,682.0 MiB`` (**-73.5%**);
  ``p_q``, ``p_u``, ``p_v``, ``hao_p``, ``has_p``, and ``pv_p`` **bit-exact
  ``0.0``**.

Key OpenIFS CY49R1 Numerical Improvements over Legacy v0.1 Wrappers
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Exact ``YOMCST::RKAPPA = 2/7``**: fixes the legacy Fortran wrapper typo
  (``RCPD = 1004.7095955714683``) so dry ``theta_pressures(q=None)`` is
  bit-identical (``0.0``) to ``theta_pressures(q=0.0)`` via ``GPRCP``.
* **Authentic CY49R1 ``APACHE`` System ESCALE moist ``ZRE``**: matches CY49R1
  ``gprcp.F90`` (``LTHERMACT = .TRUE.`` default), resolving the legacy
  ``_vertical_support.F90`` dry-stub bias when ``target_ps > ps``.
* **Authentic ``CDCONF='M'`` model-level identity**: when source and target
  hybrid ``(ak, bk)`` coefficients and surface pressures match identically,
  ``target="model_level"`` preserves ``t``, ``u``, ``v``, and ``q`` with exact
  ``0.0`` error.
* **CY49R1 ``PPLTW`` ``f32`` safety**: uses ``ZSECUR = T::EPSILON * 1000``
  matching CY49R1 ``ppltw.F90``.

Usage
-----

Pressure-Level Target (``APACHE`` & PP-Chain)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from fullpos import vertical_interpolate

   out = vertical_interpolate(
       ds,
       target="pressure",
       levels=[100000, 85000, 50000],
       variables=["t", "u", "v", "q"],
       chunks={"time": 1, "values": 10000},
       surface_pressure=surface_ds["sp"],
   )

When the Dataset contains ``t``, ``u``, ``v``, and ``q``, they are interpolated
together via ``APACHE``. Enable ``LESCALE`` planetary boundary-layer pressure
scaling with ``lescale=True`` and ``target_surface_pressure=...``:

.. code-block:: python

   out = vertical_interpolate(
       ds,
       target="pressure",
       levels=[30000, 50000, 85000],
       variables=["t", "u", "v", "q"],
       chunks={"time": 1, "values": 10000},
       surface_pressure=surface_ds["sp"],
       target_surface_pressure=target_surface_ds["sp"],
       lescale=True,
   )

Model-Level & 3D 927 Terrain-Following Remapping (``CDCONF='M'`` & ``PORO1 != PORO2``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   out = vertical_interpolate(
       ds,
       target="model_level",
       variables=["t", "u", "v", "q"],
       target_hybrid_coefficients=target_coeffs,
       chunks={"time": 1, "values": 10000},
       surface_pressure=surface_ds["sp"],
   )

For end-to-end OpenIFS ``927`` horizontal-vertical remapping with differing
source/target surface orographies (``PORO1 != PORO2``, geopotential in
``m2 s-2`` by default or ``orography_is_geopotential=False`` for ``m``),
hydrostatic surface-pressure terrain correction (``FPPS`` or ``corphy``), 3D
Cartesian wind transport (``apply_vector``), and coupled ``APACHE``
``LESCALE`` remapping onto target hybrid model levels or constant pressure
levels:

.. code-block:: python

   from fullpos import apache_pressure_interpolate, remap_model_levels_3d

   out_927 = remap_model_levels_3d(
       ds,
       target_grid="LL1.0",
       target_hybrid_coefficients=(ak_tgt, bk_tgt),
       source_orography=z_src,
       target_orography=z_tgt,
       lescale=True,
       sp_correction_method="fpps",
   )

Potential-Temperature, Isothermal, Height, Flight-Level, Iso-PV & Eta Targets
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   # Potential temperature (K): GPTET + PPLTETA
   out_theta = vertical_interpolate(
       ds, target="potential_temperature", levels=[300.0, 320.0, 340.0],
       variables=["t", "u", "v", "q"], surface_pressure=surface_ds["sp"],
   )

   # Isothermal temperature surfaces (K): CY49R1 PPLTW + FPPS
   out_temp = vertical_interpolate(
       ds, target="temperature", levels=[250.0, 270.0],
       variables=["t", "u", "v", "q"], surface_pressure=surface_ds["sp"],
   )

   # Height above orography / sea level (m) and flight levels (FL = 100 ft): GPHPRE + GPGEO + FPPS
   out_hao = vertical_interpolate(
       ds, target="height_above_orography", levels=[0.0, 100.0, 500.0, 1000.0],
       variables=["t", "u", "v", "q"], surface_pressure=surface_ds["sp"],
       orography_geopotential=orography_ds["z"].isel(time=0, drop=True),
   )
   out_fl = vertical_interpolate(
       ds, target="flight_level", levels=[100.0, 200.0, 300.0, 350.0],
       variables=["t", "u", "v", "q"], surface_pressure=surface_ds["sp"],
       orography_geopotential=orography_ds["z"].isel(time=0, drop=True),
   )

   # Iso-PV surfaces (K m2 kg-1 s-1): auto-diagnosed GPPVO + PPLTP
   out_pv = vertical_interpolate(
       ds, target="potential_vorticity", levels=[2.0e-6, 4.0e-6],
       variables=["t", "u", "v", "q"], surface_pressure=surface_ds["sp"],
       source_grid="O320", chunks={"time": 1},
   )

   # Eta / 1-based model-level indexes: PPLETA + GPHPRE
   out_eta = vertical_interpolate(
       ds, target="eta", levels=[1, 10, 50, 100, 137],
       variables=["t", "u", "v", "q"], surface_pressure=surface_ds["sp"],
   )

Potential-Vorticity Diagnostic (``GPPVO``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from fullpos import diagnose_potential_vorticity

   diag = diagnose_potential_vorticity(
       u=ds["u"],
       v=ds["v"],
       temperature=ds["t"],
       surface_pressure=surface_ds["sp"],
       specific_humidity=ds["q"],
       source_grid="O320",
   )

Missing vorticity, horizontal temperature/surface-pressure gradients, ``kappa``
(via ``GPRCP``), and Coriolis are prepared automatically via the Pure-Rust
spectral and vertical engines.

Phase 3D — Authentic CY49R1 ``POS`` Classic Vertical Diagnostics (``PPGEOP``, ``PPPMER``, ``GPRH``)
---------------------------------------------------------------------------------------------------

``fullpos-vertical`` provides 256-column cache-tiled native implementations of
the classic OpenIFS CY49R1 ``POS`` diagnostics (native ``f32`` and ``f64``,
GIL-released, Rayon parallel):

* **``diagnose_geopotential``** (PyO3 ``pressure_ppgeop``,
  ``column_pressure_ppgeop``): hydrostatic ``GPGEO`` + moist ``GPRCP`` ``R`` +
  ``PPGEOP`` quadratic ``ln(p)`` interpolation & ECMWF below-surface lapse-rate
  extrapolation with ``CTSTAR`` and ICAO ``susta.F90`` reference-pressure
  continuity (optional ``return_height=True`` returns geopotential height
  ``z / RG``).
* **``diagnose_msl``** (PyO3 ``diagnose_msl_pressure``): OpenIFS ``PPPMER``
  mean sea-level pressure reduction with optional ``CTSTAR`` surface
  temperature and ``QNH`` altimeter mode.
* **``diagnose_relative_humidity``** (PyO3 ``diagnose_relative_humidity``):
  OpenIFS ``GPRH`` with CY49R1 ``YOETHF`` ``FOEEWM``/``FOEEWMO`` water/ice
  mixed-phase saturation and zero-3D-pressure-copy hybrid evaluation.
* **Seamless derived variables in ``vertical_interpolate(...)``**: requesting
  ``"z"``/``"gh"`` (geopotential / geopotential height via ``PPGEOP``) or
  ``"r"``/``"rh"`` (relative humidity via ``GPRH`` + ``PPQ``, or ``CDCONF='M'``
  copy on ``model_level``) computes and interpolates them automatically without
  shadowing existing 3D hybrid variables.

.. code-block:: python

   from fullpos import diagnose_geopotential, diagnose_msl, diagnose_relative_humidity

   z_p = diagnose_geopotential(ds, levels=[50000.0, 85000.0], surface_pressure=surface_ds["sp"], orography_geopotential=orog)
   msl = diagnose_msl(ds, surface_pressure=surface_ds["sp"], orography_geopotential=orog)
   rh = diagnose_relative_humidity(ds, surface_pressure=surface_ds["sp"])

Phase 4A — Thermodynamic & Severe-Weather Diagnostics (``TROPLEV``, ``PPVVEL``, ``PPTHPW``, ``FPCINCAPE``, ``FPSRH``, ``SEAPRE``)
----------------------------------------------------------------------------------------------------------------------------------

All Phase 4A vertical diagnostics run in 256-column cache-resident tiles with
native ``f32``/``f64`` support, GIL release, and Rayon parallelism:

* **``diagnose_tropopause``** (PyO3 ``diagnose_tropopause_pressure``): OpenIFS
  CY50R1 ``TROPLEV`` (``KTROPTYPE=1`` stability ``"troplev"``,
  ``KTROPTYPE=2`` humidity ``"humidity"``, ``KTROPTYPE=3`` tropopause layer
  lower boundary ``"tropopause_layer"`` with ``troplev_layer_depth_m = 600 m``,
  ``KTROPTYPE=4`` discrete WMO ``"troplev_wmo"``) and continuous WMO (1957)
  ``"wmo"`` returning pressure, temperature, and optional geopotential/height,
  plus optional dynamical PV tropopause.
* **``diagnose_vertical_velocity``** (PyO3 ``pressure_ppvvel``,
  ``column_pressure_ppvvel``, ``convert_vertical_velocity``): OpenIFS ``PPVVEL``
  pressure vertical velocity interpolation and hydrostatic
  ``omega <-> w = -omega / (rho * g)`` conversion.
* **``diagnose_wet_bulb_potential_temperature``** (PyO3
  ``diagnose_wet_bulb_potential_temperature``): CY49R1 ``PPTHPW`` moist-adiabatic
  wet-bulb potential temperature ``theta_w``.
* **``diagnose_cape_cin``** (PyO3 ``diagnose_cape_cin``): CY49R1
  ``FPCINCAPE`` / ``FPCICA`` convective available potential energy (CAPE),
  convective inhibition (CIN), and LCL/LFC/LNB levels (surface, mixed-layer,
  and most-unstable parcel modes).
* **``diagnose_srh``** (PyO3 ``diagnose_srh``): OpenIFS ``FPSRH`` + CY49R1
  ``FPSTRMM`` storm-relative helicity over arbitrary AGL layers with automatic
  Bunkers/mean-wind or explicit storm motion.
* **``diagnose_seapre``** (PyO3 ``seapre_level_search``): OpenIFS ``SEAPRE``
  standard-atmosphere level lookup and sea-level pressure reduction.

Conservative Pressure-Thickness Vertical Remapping (1st-Order & PPM)
--------------------------------------------------------------------

``vertical_conservative_remap(...)`` (also accessible via
``vertical_interpolate(..., method="conservative" | "conservative_ppm")`` for
``target="pressure"`` and ``target="model_level"``) conserves column mass
integrals :math:`\sum_m q^{\mathrm{tgt}}_m \Delta p^{\mathrm{tgt}}_m = \sum_k q^{\mathrm{src}}_k \Delta p^{\mathrm{src}}_k`
to machine precision (``< 1e-13`` in ``float64``, ``< 1e-6`` in ``float32``)
in 256-column cache-resident Rayon tiles with zero 3D intermediate pressure
buffers:

* **1st-order piecewise-constant** (``order=1`` / ``method="conservative"``):
  exact overlap integral over half-level pressure intervals
  :math:`[p_{k-1/2}, p_{k+1/2}]`.
* **2nd/3rd-order Piecewise Parabolic Method (PPM)** (``order=2`` /
  ``method="conservative_ppm"``, default): non-uniform-grid 4th-order cubic
  interface reconstruction (Colella & Woodward 1984; Lin 2004) + monotone
  parabolic limiter (zero new extrema) + optional strict positivity
  (``positive_definite=True``).
* **Flexible coordinates & boundaries**: supports explicit 1D/N-D half-level
  pressures (top-to-bottom or bottom-to-top), direct hybrid-to-hybrid
  (``ak, bk, sp``), and hybrid-to-pressure-layer remapping, with configurable
  ``out_of_bounds="renormalize" | "nan" | "clamp"`` and segment-isolated
  ``NaN`` handling for both NumPy arrays and ``xarray.DataArray``/``Dataset``.

.. code-block:: python

   from fullpos import vertical_conservative_remap

   # Direct 137L -> 60L hybrid-to-hybrid conservative PPM remapping (zero 3D pressure copy)
   q_60 = vertical_conservative_remap(
       ds["q"],
       hybrid_coefficients=(ak137, bk137),
       surface_pressure=surface_ds["sp"],
       target_hybrid_coefficients=(ak60, bk60),
       method="conservative_ppm",
       positive_definite=True,
   )

   # Hybrid -> 37 pressure-layer interfaces with renormalization near topography
   q_37p = vertical_conservative_remap(
       ds["q"],
       hybrid_coefficients=(ak137, bk137),
       surface_pressure=surface_ds["sp"],
       target_half_pressures=p_half_37,
       out_of_bounds="renormalize",
       positive_definite=True,
   )

Weather Diagnostics (``FPZ0``, ``FPGUST``, ``PTYPE``, ``cloud_base``)
---------------------------------------------------------------------

``fullpos-vertical`` also includes 256-column cache-tiled native OpenIFS
weather diagnostics supporting both NumPy arrays (arbitrary strided axis) and
``xarray.DataArray`` / ``xarray.Dataset`` inputs in native ``f32`` / ``f64``:

* **``diagnose_freezing_level``** (OpenIFS ``FPZ0``): 0 °C (or custom
  ``target_temp``) isotherm height above sea level/orography (``m``) and
  pressure (``Pa``) on hybrid or pressure levels, supporting ``"highest"``,
  ``"lowest"``, and ``"surface_zero"`` multi-inversion modes and
  ``subfreezing_mode="nan" | "surface"``.
* **``diagnose_wind_gust``** (OpenIFS ``FPGUST`` / ``FG10``): operational 10 m
  wind gust combining sustained wind, surface friction velocity (or roughness
  log-law), Monin–Obukhov / thermal boundary-layer stability, and Bechtold &
  Bidlot deep-convective downdraft shear boost (enforcing ``gust >= |u10|``).
* **``diagnose_precipitation_type``** (OpenIFS ``PTYPE``): thermodynamic and
  wet-bulb column classification into WMO Code-Table 4.201 categories
  (``0=dry``, ``1=rain``, ``3=freezing_rain``, ``5=snow``, ``6=wet_snow``,
  ``7=sleet``, ``8=ice_pellets``).
* **``diagnose_cloud_base``**: cloud base (``cc >= 0.01``) and BKN ceiling
  (``cc > 0.5``) height/pressure diagnostics with optional surface LCL
  fallback when ``temperature`` and ``specific_humidity`` are supplied.

Mass-Weighted Vertical Column Integrals (``TCWV``, ``IVT``, ``DSE``/``MSE``/``KE``)
-------------------------------------------------------------------------------------

``column_integral(...)`` computes general mass-weighted vertical column integrals
:math:`\frac{1}{g}\int_{p_{\mathrm{top}}}^{p_{\mathrm{bottom}}} X\,\mathrm{d}p`
using OpenIFS ``YOMCST::RG`` in cache-resident Rayon tiles with zero 3D intermediate
pressure allocations on hybrid ``(ak, bk, sp)`` grids and native strided
``axis=-1`` / ``axis=0`` dispatch. Fused single-pass convenience diagnostics avoid
3D temporary flux or energy buffers:

* **``diagnose_tcwv``**: Total Column Water Vapor (``kg m-2``).
* **``diagnose_ivt``**: Integrated Vapor Transport ``(ivt_u, ivt_v, ivt)``
  (``kg m-1 s-1``) in one pass over ``(q, u, v)``.
* **``diagnose_column_energy``**: Dry Static Energy (``DSE = c_p T + \Phi``),
  Moist Static Energy (``MSE = DSE + L_v q``), and optional Kinetic Energy
  (``\frac{1}{2}(u^2 + v^2)``) column integrals (``J m-2``) using OpenIFS ``YOMCST``
  constants (``RCPD``, ``RLVTT``, ``RG``); on-the-fly hydrostatic ``GPHPRE`` +
  ``GPGEO`` is computed inside each tile when ``geopotential`` is omitted.

.. code-block:: python

   from fullpos import column_integral, diagnose_column_energy, diagnose_ivt, diagnose_tcwv

   tcwv = diagnose_tcwv(ds["q"], hybrid_coefficients=(ak137, bk137), surface_pressure=surface_ds["sp"])
   ivt = diagnose_ivt(ds["q"], ds["u"], ds["v"], hybrid_coefficients=(ak137, bk137), surface_pressure=surface_ds["sp"])
   energy = diagnose_column_energy(
       ds["t"], ds["q"], u=ds["u"], v=ds["v"],
       hybrid_coefficients=(ak137, bk137), surface_pressure=surface_ds["sp"],
   )
   col_o3 = column_integral(ds["o3"], pressure=plev, p_top=10000.0, p_bottom=50000.0, skipna=True)

Prefix-Free Vertical Calculus & Circulation (``column_cumsum``, ``mass_streamfunction``, ``vertical_velocity``)
----------------------------------------------------------------------------------------------------------------

FullPos provides prefix-free vertical calculus and circulation diagnostics across
NumPy arrays, ``xarray.DataArray`` / ``xarray.Dataset``, and ``.fp`` accessors
with native ``float32`` / ``float64`` precision and zero 3D pressure allocations
on hybrid ``(ak, bk, sp)`` grids:

* **``column_cumsum``**: cumulative pressure-weighted vertical integral along
  the column supporting ``direction="top_down" | "bottom_up"``,
  ``level_location="full" | "half"`` (``nlev`` inclusive levels or ``nlev + 1``
  half-level interfaces starting at ``0.0``), ``divide_by_g``, partial-column
  ``p_top`` / ``p_bottom`` bounds, and ``skipna``.
* **``mass_streamfunction``**: native overturning mass streamfunction ``psi``
  (``kg s-1``) for Hadley Cell (``axis="meridional"``, ``v``) and Walker Cell
  (``axis="zonal"``, ``u`` over ``[lat_min, lat_max]``), with
  ``below_surface="mask" | "clamp" | "zero"`` and optional
  ``barotropic_wind`` adjustment natively across all 7 grid families without
  3D horizontal regridding:

  .. list-table:: Native ``mass_streamfunction`` Grid Coverage
     :header-rows: 1
     :widths: 24 38 38

     * - Grid Family
       - Examples / Specs
       - Meridional / Zonal Binning Path
     * - ``RegularLatLonGrid``
       - ``"LL1.0"``, ``"LL0.25"``, custom 1D axes
       - Separable regular 2D latitude/longitude integration
     * - ``GaussianGrid`` (Regular)
       - ``"F160"``, ``"F480"``, ``"N320"`` (regular)
       - Exact Gauss-Legendre latitude bounds + regular 2D integration
     * - ``GaussianGrid`` (Reduced)
       - ``"O320"``, ``"N320"`` with ``pl`` / ``GRIB_pl``
       - Native packed ``reduced_gaussian`` ring integration (zero 2D unpack)
     * - ``HealpixGrid``
       - ``"H64"``, ``"HN64"`` (Ring / Nested)
       - Exact cell-area ``area_binned`` integration (ring-aligned latitude edges)
     * - ``CubedSphereGrid``
       - ``"C96"``, ``(6, N, N)`` or flattened ``6*N*N``
       - Exact spherical cell areas via ``area_binned`` integration
     * - ``CurvilinearGrid``
       - 2D ocean meshes (e.g., ORCA/NEMO)
       - Native spherical cell areas (``mesh_cell_areas_sr``) + ``area_binned``
     * - ``ProjectedGrid`` & ``UnstructuredGrid``
       - ``laea_grid``, ``space_view_grid``, ``lambert_conformal_grid``, ``mercator_grid``, ``polar_stereographic_grid``, ``rotated_latlon_grid``, or explicit ``lat``/``lon``/``cell_area``
       - Scale-factor / geodesic cell areas + ``area_binned`` integration

* **Continuity ``vertical_velocity`` vs. Legacy ``diagnose_vertical_velocity``**:

  * **``vertical_velocity``** computes vertical motion
    (``output="omega" | "w" | "sigma_dot"``, ``level_location="full" | "half"``)
    from the **continuity equation**:
    ``omega(p) = -integral_0^p div dp`` on pressure coordinates, and OpenIFS
    ``GPCTY`` continuity integrating ``div + u . grad(ln ps)`` (plus optional
    ``dlnps_dt``) on hybrid/sigma coordinates. When raw ``(u, v)`` + ``grid``
    are supplied, divergence is computed spectrally (``spectral_vordiv`` +
    ``spectral_synthesis``, honoring ``ntrunc``) on ``GaussianGrid`` and via
    finite-volume ``nabla_divergence`` across all 7 grid families (with
    ``nabla_gradient`` for ``u . grad(ln ps)``).
  * **``diagnose_vertical_velocity``** is the **legacy OpenIFS ``PPVVEL`` /
    conversion** helper: it interpolates an already-diagnosed model-level
    ``omega`` field onto pressure ``levels`` via ``PPVVEL`` or converts
    ``omega <-> w = -omega / (rho * g)`` in place when ``levels=None``.

.. code-block:: python

   from fullpos import column_cumsum, mass_streamfunction, vertical_velocity

   cs = column_cumsum(ds["q"], hybrid_coefficients=(ak137, bk137), surface_pressure=surface_ds["sp"])
   psi_m, lat_deg = mass_streamfunction(
       ds["v"].values, grid="O320", axis="meridional",
       hybrid_coefficients=(ak137, bk137), surface_pressure=surface_ds["sp"].values,
       target_pressures=[100000.0, 85000.0, 50000.0, 20000.0],
   )
   omega = vertical_velocity(
       u=ds["u"], v=ds["v"], grid="F480", ntrunc=639,
       hybrid_coefficients=(ak137, bk137), surface_pressure=surface_ds["sp"],
       output="omega",
   )

Stateful Cross-Chunk Vertical Streaming (``Streaming*Accumulator``)
--------------------------------------------------------------------

For memory-bounded level-slab workflows without loading full 3D arrays or
allocating 3D temporary buffers, FullPos provides stateful Rust-backed
accumulators with a unified lifecycle:
``estimate_memory_bytes(chunk_levels)`` -> ``update(...)`` -> ``finalize(...)``
-> ``reset()`` (plus ``merge(other)`` on ``StreamingColumnIntegralAccumulator``
and ``StreamingBudgetAccumulator``):

* **Column Integrals, Budgets & Circulation**:
  :class:`~fullpos.StreamingColumnIntegralAccumulator` (``"generic"``,
  ``"tcwv"``, ``"ivt"``, ``"column_energy"``),
  :class:`~fullpos.StreamingBudgetAccumulator` (18 column moisture/energy moments
  with closed-form ``(du, dv)`` reconstruction via ``finalize_budget``),
  :class:`~fullpos.StreamingColumnCumsumAccumulator`,
  :class:`~fullpos.StreamingMassStreamfunctionAccumulator`, and
  :class:`~fullpos.StreamingVerticalVelocityAccumulator`.
* **Vertical Remapping, Interpolation & Ocean Profiles**:
  :class:`~fullpos.StreamingConservativeRemapAccumulator` (``"pwc"`` / ``"ppm"``),
  :class:`~fullpos.StreamingVerticalInterpAccumulator` (``"ppq"``, ``"ppt"``,
  ``"ppuv"``, ``"ppgeop"``), and
  :class:`~fullpos.StreamingOceanVerticalAccumulator`.
* **Bottom-Up Early-Exit Weather & PBL Diagnostics**:
  :class:`~fullpos.StreamingFreezingLevelAccumulator`,
  :class:`~fullpos.StreamingCloudBaseAccumulator`,
  :class:`~fullpos.StreamingSrhAccumulator`,
  :class:`~fullpos.StreamingWindGustAccumulator`,
  :class:`~fullpos.StreamingPrecipitationTypeAccumulator`,
  :class:`~fullpos.StreamingCapeCinAccumulator`, and
  :class:`~fullpos.StreamingTropopauseAccumulator` (each ``update(...)`` returns
  a ``bool`` indicating whether all columns have completed so upper-level reads
  can stop early).
* **Low-level primitives & memory co-sizing**:
  :class:`~fullpos.HydrostaticStreamState`, :class:`~fullpos.ChunkSeamState`,
  :class:`~fullpos.StreamingMemoryEstimate`, and
  :func:`~fullpos.plan_vertical_chunk_levels` (which co-sizes ``num_workers``,
  ``rayon_threads_per_worker``, and ``vertical_chunk_levels`` directly from
  ``accumulator.estimate_memory_bytes(1)``).

.. code-block:: python

   from fullpos import StreamingBudgetAccumulator, plan_vertical_chunk_levels

   acc = StreamingBudgetAccumulator.hybrid(ak137, bk137, surface_ds["sp"])
   pool_plan = plan_vertical_chunk_levels(acc, task_count=8, max_mem="auto")
   step = pool_plan.vertical_chunk_levels or 16
   for k_stop in range(nlev, 0, -step):
       k_start = max(0, k_stop - step)
       acc.update(k_start, k_stop, u_slab, v_slab, q_slab, t_slab)
   budget = acc.finalize_budget(du, dv, as_xarray=True)

:class:`~fullpos.StreamingBudgetAccumulator` (and ``ds.fp.streaming_budget(...)``)
supports ``formulation="coupled" | "atmospheric" | "classic"`` together with
``enthalpy_reference_temp`` (``T_0``, default ``0.0`` K):

* **``"coupled"``** (default, OpenIFS / Mayer et al. 2017 Eq. 20):
  ``h = ((1 - q) * cp_dry + q * c_liquid) * (T - T_0) + Phi`` and
  ``L_v(T) = L_v0 + (cp_vapor - c_liquid) * (T - T_ref)`` for coupled
  atmosphere-ocean budgets paired with surface water enthalpy fluxes ``F_p, F_e``.
* **``"atmospheric"``** (Mayer et al. 2017 Eq. 24; Mayer et al. 2021 Eq. 3):
  ``h = (1 - q) * cp_dry * (T - T_0) + Phi`` and
  ``L_v(T) = L_v0 + (cp_vapor - c_liquid) * (T - T_ref)`` for self-consistent,
  reference-temperature-independent pure-atmosphere horizontal energy flux
  divergence when ``F_p, F_e`` are not subtracted.
* **``"classic"``** (Peixoto & Oort 1992; Trenberth 1997):
  ``h = cp_dry * (T - T_0) + Phi`` and constant ``L_v = lv`` at ``T_ref``.

.. code-block:: python

   acc_atm = StreamingBudgetAccumulator.hybrid(
       ak137, bk137, surface_ds["sp"],
       formulation="atmospheric",
       enthalpy_reference_temp=273.15,
   )

Runtime ``ThermodynamicConstants`` & Configurable Thresholds
------------------------------------------------------------

All vertical kernels and streaming accumulators accept an optional
``constants=`` parameter (:class:`~fullpos.ThermodynamicConstants` or a
mapping of field overrides). It defaults bit-for-bit to OpenIFS CY49R1
``YOMCST`` (``rd``, ``rv``, ``retv = rv/rd - 1``, ``g = 9.80665``, ``cp_dry``,
``cp_vapor``, ``c_liquid``, ``lv``, ``t_ref = 273.16``, ``top_pressure = 0.1``,
``standard_surface_pressure = 101325.0``, derived ``rkappa = rd / cp_dry``) with zero overhead on the default fast path,
and supports ``.replace(...)``, ``.to_dict()``, ``.overrides()``,
``.is_default``, and automatic CF ``history`` provenance when overrides are
active. Diagnostic criteria are also configurable via
:class:`~fullpos.TropopauseConfig` (``config=`` on :func:`diagnose_tropopause`),
:class:`~fullpos.CapeBounds` (``bounds=`` on :func:`diagnose_cape_cin`),
:class:`~fullpos.PtypeThresholds` (``thresholds=`` on
:func:`diagnose_precipitation_type`), ``diagnose_srh(..., storm_deviation=...)``,
``diagnose_wind_gust(..., von_karman=...)``, and streaming threshold arguments
(defaulting to ``None`` / ``"auto"``).

.. code-block:: python

   from fullpos import ThermodynamicConstants, diagnose_column_energy

   tc = ThermodynamicConstants(g=9.81, lv=2.5e6)
   energy = diagnose_column_energy(
       ds["t"], ds["q"], hybrid_coefficients=(ak137, bk137),
       surface_pressure=surface_ds["sp"], constants=tc,
   )

3D Semi-Lagrangian Point & Trajectory Interpolation (``LAITLI`` / ``LAITRI`` / ``LAITRIQM3D`` / ``LAITVSPCQM`` / ``LAITRI_WENO``)
---------------------------------------------------------------------------------------------------------------------------------------

``interpolate_3d_points(...)`` and ``sample_trajectories(...)`` evaluate 3D
and 4D atmospheric fields at arbitrary ``(lat, lon, level)`` departure points,
aircraft flight tracks, radiosonde profiles, cyclone tracks, or Lagrangian
parcel trajectories in native ``f32`` / ``f64`` with Rayon parallelism, zero
per-point heap allocations, periodic longitude wrapping, and across-pole
``SLEXTPOL`` virtual rows:

* **``method="linear" | "laitlif"``** (OpenIFS ``LAITLI`` / CY50R1 ``LAITLIF``):
  8-point trilinear interpolation supporting ``comad=True`` (``comad_horiz``,
  ``comad_vert``, ``stddis_u``, ``stddis_v``, ``stddis_w``), additive
  accumulation (``add=True``, ``out=...``), and lowest-level/2D surface mode
  (``two_dimensional=True``).
* **``method="cubic"``** (OpenIFS ``LAITRI``): 32-point compact SL tricubic.
* **``method="cubic_qm"``** (OpenIFS ``LAITRIQM3D``, default): 32-point
  tricubic with 8-point Bermejo–Staniforth 3D quasi-monotone limiter.
* **``method="vspcqm"``** (OpenIFS ``LAITVSPCQM``): vertical cubic B-spline
  (``SUVSPLIP`` / ``VSPLTRANS``) with monotone vertical clamping, horizontal
  12-point cubic Lagrange, and 8-point 3D limiter.
* **``method="weno"``** (OpenIFS ``LAITRI_WENO``): 56-point 3D WENO
  (``NEDER=1``, ``alpha=2.0``) with ``KQM=2`` monotonicity safeguard.
* **``apply_qm_limiter`` & ``conserve_vertical`` (CY50R1 ``LAQMLIMITER``)**:
  standalone Bermejo–Staniforth quasi-monotone limiter :func:`~fullpos.apply_qm_limiter`
  and ``conserve_vertical=True`` / ``vetah=`` options on ``interpolate_3d_points``
  and ``sample_trajectories`` perform top-down vertical ILMC excess/deficit
  redistribution (``LDQM3DCONS``) over ``YDVETA%VETAH`` half-level coordinates.
* **Coordinates & Dataset Sharing**: supports regular lat-lon (``LL*``) and
  regular/reduced Gaussian (``F*`` / ``N*`` / ``O*``) grids, ascending or
  descending pressure levels (linear-``p`` or ``log_p=True`` via
  ``LASCAW_VINTW``), hybrid sigma-pressure levels ``(ak, bk, sp)``,
  ``bounds="clamp" | "extrapolate" | "nan"``, and multi-variable
  ``xarray.Dataset`` weight sharing via ``Sl3dPlan``.

.. code-block:: python

   from fullpos import interpolate_3d_points, sample_trajectories

   pts = interpolate_3d_points(
       ds,
       latitudes=traj_lats,
       longitudes=traj_lons,
       level=traj_pressures,
       hybrid_coefficients=(ak137, bk137),
       surface_pressure=surface_ds["sp"],
       method="cubic_qm",
       log_p=True,
   )

   sampled = sample_trajectories(
       ds_4d,
       latitudes=parcels["lat"],
       longitudes=parcels["lon"],
       levels=parcels["pressure"],
       method="vspcqm",
       log_p=True,
   )

CY49R1 Hybrid-Level Adiabatic Dynamics (``arpifs/adiab``)
---------------------------------------------------------

``fullpos-vertical`` also implements Pure-Rust, column-tiled equivalents of
the ECMWF OpenIFS CY49R1 ``arpifs/adiab`` hybrid-coordinate diagnostic
operators, supporting NumPy arrays (any ``axis``), lazy Dask-backed
``xarray.DataArray`` / ``xarray.Dataset`` inputs, native ``float32`` /
``float64`` execution, and ``.fp`` accessors:

* **``HybridDynamicsConstants``**: runtime-configurable hybrid discretization
  settings (:class:`~fullpos.HybridDynamicsConstants`, also exposed via
  ``fullpos.physics``): ``top_pressure_pa`` (optional ``TOPPRES`` override;
  defaults to ``ThermodynamicConstants.top_pressure`` = ``0.1 Pa``) and
  ``ndlnpr`` (``YDCVER%NDLNPR``: ``0`` hydrostatic ``ln(p_{k+1/2}/p_{k-1/2})``
  with ``RHYDR0 = ln(2)``, ``1`` non-hydrostatic, or ``2`` NHQE top-level
  formulation), supporting ``.from_mapping()``, ``.replace()``,
  ``.to_dict()``, ``.overrides()``, ``.is_default``, and
  ``.effective_top_pressure()``.
* **Extended hydrostatic pressures & horizontal coordinate derivatives**:
  :func:`~fullpos.diagnose_gphpre_extended` (``GPHPRE`` returning ``presh``,
  ``presf``, ``delp``, ``rdelp``, ``lnpr``, ``alph``, ``rtgr``, ``rpre``,
  ``rpp``) and :func:`~fullpos.diagnose_gpgrxyb` (``GPGRXYB`` given
  ``surface_pressure`` and horizontal surface-pressure gradients ``(prel, prem)``,
  returning ``coefd``, ``lnprl_der``, ``lnprm_der``, ``coefa``, ``coefapl``,
  ``alphl_der``, ``alphm_der``, ``alphpll_der``, ``alphplm_der``).
* **Geopotential gradient & cancellation-free pressure gradient force**:
  low-level :func:`~fullpos.diagnose_gpgrgeo` (``GPGRGEO`` returning
  ``phihl``, ``phihm``, ``phifl``, ``phifm``) and
  :func:`~fullpos.diagnose_gpgrp` (``GPGRP`` returning ``psgrtl``, ``psgrtm``),
  plus single-pass fused :func:`~fullpos.diagnose_geopotential_gradient`
  (``GPHPRE + GPGRXYB + GPRCP + GPGRGEO``) and
  :func:`~fullpos.diagnose_pressure_gradient_force`
  (``GPHPRE + GPGRXYB + GPRCP + GPGRGEO + GPGRP``) accepting ``(t, tl, tm,
  prel, prem, orogl, orogm)`` with optional moist ``(q, ql, qm)``,
  ``constants=``, and ``hd_constants=``.
* **Hybrid continuity vertical motion (``GPCTY``)**:
  :func:`~fullpos.diagnose_gpcty` evaluates all 7 CY49R1 ``GPCTY`` fields
  (``evel`` half-level ``[Pa s-1]``, ``vvel`` full-level ``omega / p [s-1]``,
  ``omega`` ``[Pa s-1]``, ``psdiv``, ``psdvbc``, ``divdp``, and surface
  ``dps_dt``) from ``(u, v, div, prel, prem)`` with optional upper-boundary
  ``pevt`` (``ldrubc=True``) and physics mass tendency ``dphycty``.
* **Cumulative & total column tracer mass (``GPPWC`` / ``GPTCO3``) & ``O(ncol)`` streaming**:
  :func:`~fullpos.diagnose_gppwc` returns half-level top-down cumulative
  tracer mass ``pwch`` (``[kg m-2]``, starting at ``0.0`` at model top) from
  either hybrid ``(ak, bk, sp)`` or explicit ``presh`` / ``half_pressures``;
  :func:`~fullpos.diagnose_gptco3` returns surface total column mass ``tco3``
  (``[kg m-2]``) from either hybrid inputs or ``delp``. For memory-bounded
  level-slab workflows, :class:`~fullpos.StreamingColumnTracerAccumulator`
  streams top-down vertical chunks in ``O(ncol)`` state via ``.hybrid(...)`` or
  ``.delp(...)`` -> ``.estimate_memory_bytes(chunk_levels)`` ->
  ``.update(k_start, k_stop, tracer, delp=..., emit_pwch=...)`` ->
  ``.finalize(consume=..., as_xarray=...)`` -> ``.reset()``.

.. code-block:: python

   from fullpos import (
       HybridDynamicsConstants,
       StreamingColumnTracerAccumulator,
       diagnose_gpcty,
       diagnose_gphpre_extended,
       diagnose_pressure_gradient_force,
   )

   hd = HybridDynamicsConstants(top_pressure_pa=0.1, ndlnpr=0)
   xyb = diagnose_gphpre_extended(sp, hybrid_coefficients=(ak, bk), hd_constants=hd)

   # Fused CY49R1 pressure gradient force (NumPy or xarray / .fp)
   pgf = diagnose_pressure_gradient_force(
       t, tl, tm, prel, prem, orogl, orogm,
       hybrid_coefficients=(ak, bk), surface_pressure=sp,
       specific_humidity=q, ql=ql, qm=qm, hd_constants=hd,
   )
   pgf_ds = ds.fp.diagnose_pressure_gradient_force(hybrid_coefficients=(ak, bk), hd_constants=hd)

   # Full 7-field GPCTY continuity diagnostics via .fp accessor
   cty = ds.fp.diagnose_gpcty(hybrid_coefficients=(ak, bk), hd_constants=hd)

   # Bounded-memory O(ncol) top-down streaming for GPPWC / GPTCO3
   acc = StreamingColumnTracerAccumulator.hybrid(ak, bk, sp)
   mid = acc.nlev // 2
   pwch_top = acc.update(0, mid, q_top_slab, emit_pwch=True)
   pwch_bot = acc.update(mid, acc.nlev, q_bot_slab, emit_pwch=True)
   total_tcwv = acc.finalize(consume=True, as_xarray=True)

Vertical Finite Element (VFE) Operators (CY50R1)
------------------------------------------------

FullPos provides OpenIFS CY50R1 finite-element vertical derivative and integral
operators supporting ``float32`` / ``float64`` NumPy arrays, lazy Dask-backed
``xarray.DataArray`` inputs, ``budget`` / ``policy`` column slabbing, and
``.fp`` accessors:

* **``VfeConfig``**: runtime configuration (:class:`~fullpos.VfeConfig`, also
  exposed via ``fullpos.vertical``) controlling ``default_pcorr``,
  ``apply_pcorr``, ``pinte_row``, and ``validate_inputs``.
* **``verderfe``**: CY50R1 ``VERDERFE`` tridiagonal P1 finite-element vertical
  derivative on half levels (``nlev + 1``) from ``(pin, delph, rdelpf,
  deta_ratio)`` with optional bottom correction ``pcorr``.
* **``verints``**: CY50R1 ``VERINTS`` VFE quadrature vertical integral
  accumulating across ``(pin, pinte)``.

Validation Helpers
------------------

High-Level Streaming Dispatch & Budget Slabbing (``#99``, ``#106``)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

High-level vertical interpolation (``pressure``, ``eta``, ``height``, ``model_level``,
``potential_temperature``, ``potential_vorticity``, ``temperature``,
``vertical_conservative_remap``), column/circulation diagnostics (``column_integral``,
``column_cumsum``, ``diagnose_tcwv``, ``diagnose_ivt``, ``diagnose_column_energy``,
``mass_streamfunction``, ``vertical_velocity``), severe-weather/thermodynamic
diagnostics, 927 terrain-following ``remap_model_levels_3d``, and 3D semi-Lagrangian
``interpolate_3d_points`` / ``sample_trajectories`` automatically route lazy Dask or
:class:`~fullpos.ResourceBudget`-constrained workloads through the native
``Streaming*Accumulator`` engines and planner-sized slabbing via
:class:`~fullpos.OperatorCostProfile` while preserving exact OpenIFS CY49R1 parity.

.. code-block:: bash

   python tools/check_vertical_inputs.py model.grib2 surface.grib --levels 100000 85000 50000
   python tools/compare_native_pressure_reference.py model.grib2 surface.grib truth.grib2 --variables t u v q --levels-hpa 200 300 400 500
