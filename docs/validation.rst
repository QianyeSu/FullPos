Validation
==========

Current validation scope
------------------------

FullPos validation spans:

* **16 dedicated offline Golden Reference parity suites (194 collected parity
  tests)** backed by **23** version-pinned JSON fixtures (plus golden-fixture
  checks in ``tests/test_physics_land_surface.py``,
  ``tests/test_physics_aerosol_deposition.py``, and
  ``tests/test_parity_matrix.py``, as well as ``MIR 2.0`` CF-1.8 projection
  parity across all 9 ``ProjectedGrid`` projections in
  ``tests/test_cf_grid_mapping_parity.py``), comparing Pure-Rust kernels (in
  both ``float64`` and ``float32``, plus Dask-chunked ``xarray`` and streaming
  paths) against unmodified compiled OpenIFS ``CY49R1`` & ``CY50R1`` Fortran,
  ``ecTrans``, ``xesmf`` / ``esmpy``, ``gsw`` / ``xgcm``, and ``pyproj``.
* **Domain unit, streaming, and accessor suites** (including
  ``tests/test_physics_*.py``, ``tests/test_hybrid_dynamics.py``, and
  ``tests/test_mass_correction.py``; **787** Pure-Rust workspace tests and
  **4,703 passed, 41 skipped** Python tests on Linux ``x86_64`` ``cp310``/``cp312``,
  and **4,702 passed, 42 skipped** on Windows ``x86_64`` ``cp312``, ``0 failed``)
  covering composite diagnostics, edge cases, and ``.fp`` ``DataArray``/``Dataset``
  parity.
* **44-kernel OpenIFS parity, scaling & auto-slab gate**:
  ``tools/bench_openifs_parity.py`` (paired with opt-in
  ``pytest -m openifs_bench``) validates numerical parity, ``chunk_size="auto"``
  vs monolithic ``None`` overhead (``<= 1.35x``), thread scaling, and direct
  compiled ``ecTrans 1.6.2`` (CY50R1) and OpenIFS Fortran (``GPCTY``,
  ``GPPRS0D``, ``GPPSIMRX``) speedups across all 5 domain module groups.
* **ERA5 real-data verification** on F96, O96, and 137-level F320 fields.

Compiled Golden Reference Parity (16 Suites, 188 Collected Tests)
-----------------------------------------------------------------

Version-pinned generator scripts under ``tools/golden_drivers/`` compile
unmodified upstream OpenIFS ``CY49R1`` (``cd4484bf471c6fb55c4c58e22846e837df9e9190``),
OpenIFS ``CY50R1`` (``19586bc5de41a2713a6f112bae071336b8792e0d``),
``ecTrans`` ``1.0.0``, ``xesmf`` / ``esmpy``, ``gsw`` / ``xgcm``, and
``pyproj`` to emit desensitized JSON fixtures (``<= 256 KiB``) under
``tests/fixtures/golden/``. In ``float64``, CY49R1/CY50R1 physics,
``arpifs/adiab`` hybrid dynamics, and ``GPMASSCOR`` parity gates verify
agreement at ``rtol=1e-11, atol=1e-12`` (with ``atol=1e-11`` on
``GPMASSCOR`` ``lnsp_corrected``, module-appropriate floors on derived
thermodynamic quantities, and ``rtol=1e-6`` on ``VDFTOFDC`` ``float64``
defaults due to CY49R1 ``vdftofdc.F90`` single-precision literals widened to
``JPRB``, tightening to ``rtol=1e-11, atol=1e-12`` when supplied via
``PblConstants``), alongside native ``float32`` and Dask-chunked ``xarray``
parity gates.

.. list-table:: Offline Golden Reference Parity Suites (194 Collected Tests Total)
   :header-rows: 1
   :widths: 30 7 25 38

   * - Test Suite
     - Tests
     - Golden Fixture
     - Verified Upstream Routines / Scope
   * - ``tests/test_golden_openifs_parity.py``
     - 7
     - ``openifs_cy49r1_vertical_v1.json``, ``openifs_cy49r1_horizontal_v1.json``
     - OpenIFS ``CY49R1`` ``PPQ``, ``PPT``, ``PPUV``, ``PPGEOP``, ``PPPMER``, ``TROPLEV``, ``FPCINCAPE``, ``PPTHPW``, ``PPLTW``, ``PPLETA``, ``PPLTETA``, ``PPLTP``, ``FPPS``, ``APACHE``, ``GPPVO``, ``SPPGUST``, ``SUHOW1``/``SUHOW2``/``FPINT4``/``FPINT12``
   * - ``tests/test_golden_openifs_cy50r1_parity.py``
     - 12
     - ``openifs_cy50r1_upgrades_v1.json``
     - OpenIFS ``CY50R1`` ``TROPLEV`` (``KTROPTYPE=1..4``), ``FPEDRD_LL``, ``LAQMLIMITER`` (``LDQM3DCONS``), ``FPICING``, ``VDFEXCU`` (``NDIFF_STRATO=0..2``)
   * - ``tests/test_golden_openifs_cy50r1_core_parity.py``
     - 11
     - ``openifs_cy50r1_core_v1.json``
     - OpenIFS ``CY50R1`` VFE ``VERDERFE``/``VERINTS``, ``POS``/``SL3D`` updates, ``ecTrans`` upgrades
   * - ``tests/test_golden_openifs_cy50r1_physics_parity.py``
     - 11
     - ``openifs_cy50r1_physics_v1.json``
     - OpenIFS ``CY50R1`` ``COS_SZA``, ``LIQUID_EFFECTIVE_RADIUS``, ``ICE_EFFECTIVE_RADIUS``, ``AER_CLD``, ``AER_CLCLD``, ``CUDLFSN``, ``CUDDRAFN``, ``CUPDRA``, ``AER_SSALT_TACTIC``, ``AER_DUST_TACTIC``
   * - ``tests/test_golden_physics_parity.py``
     - 15
     - ``openifs_cy49r1_physics_thermo_surface_v1.json``
     - ``fullpos-physics`` ``moist_thermo`` & ``surface_layer``: ``SATUR``, ``CUADJTQ``, ``VEXCS``, ``VUPDZ0``, ``SPPCFL``, ``VOSKIN``
   * - ``tests/test_golden_physics_pbl_parity.py``
     - 14
     - ``openifs_cy49r1_physics_pbl_v1.json``
     - ``fullpos-physics`` ``pbl``: ``VDFDPBL``, ``VDFEIS``, ``VDFTOFDC``, ``DUCTDIA``, ``DIAG_TURB``, ``VDFHGHTN_RI``
   * - ``tests/test_golden_physics_clouds_aerosol_parity.py``
     - 14
     - ``openifs_cy49r1_physics_clouds_aerosol_v1.json``
     - ``fullpos-physics`` ``clouds_fog`` & ``aerosol``: ``RADVIS``, ``SUSRTCOP``, ``CLDPP``, ``CLOUD_OVERLAP_DECORR_LEN``, ``DIAG_CLOUDS``, ``AER_SSALT`` (Gong / Grythe / Albert), ``SU_AERP``, ``AER_RAD``, ``SU_AEROP``
   * - ``tests/test_golden_physics_convection_parity.py``
     - 13
     - ``openifs_cy49r1_physics_convection_v1.json``
     - ``fullpos-physics`` ``convection``: ``SUCUMF``, ``SATUR``, ``CUADJTQ``/``CUADJTQS``, ``CUANCAPE2``, ``CUININ``, ``CUBASEN``, ``CUBASMCN``, ``CUENTR``, ``CUASCN``, ``CUCCDIA``, ``VDFEIS``, ``VDFHGHTN``, ``CULIGHT`` (all 8 modes), ``CULINOX``
   * - ``tests/test_golden_physics_gravity_wave_parity.py``
     - 13
     - ``openifs_cy49r1_physics_gravity_wave_v1.json``
     - ``fullpos-physics`` ``gravity_wave``: ``SUGWD``, ``GWSETUP``, ``GWPROFIL``, ``GWDRAG``, ``SUGWWMS``, ``GWDRAG_WMS``, ``GWDRAG_WMSS``
   * - ``tests/test_golden_physics_supersat_blending_parity.py``
     - 11
     - ``openifs_cy50r1_supersat_blending_v1.json``
     - ``fullpos-physics`` ``surface_blending`` & ``supersat``: ``VDFVINT``, ``VDFFBLEND``, ``CLOUD_SUPERSATCHECK``, ``SUPSAT``, ``CLOUD_SATADJ``
   * - ``tests/test_golden_physics_cloud_optics_mcica_parity.py``
     - 8
     - ``openifs_cy50r1_cloud_precip_v1.json``, ``openifs_cy50r1_mcica_v1.json``
     - ``fullpos-physics`` ``cloud_optics``, ``mcica`` & ``meteofrance_diag``: ``ACRANEB``/``ACRANEB2``, McICA generator, hydrometeor visibility, ``DPRECIPS_XFU``
   * - ``tests/test_golden_physics_turbulence_edr_parity.py``
     - 10
     - ``openifs_cy50r1_turbulence_edr_v1.json``
     - ``fullpos-physics`` ``turbulence_edr``: ``CY50R1`` ``DIAG_TURB`` (Ko & Bechtold 2024 / Sharman 2017 CAT/MWT), 3-layer ``SUEDRD`` / ``TYPES_FPCAT``, ``FPEDRD_LL``
   * - ``tests/test_golden_hybrid_dynamics_parity.py``
     - 12
     - ``openifs_cy49r1_hybrid_dynamics_v1.json``
     - OpenIFS ``CY49R1`` ``arpifs/adiab``: ``GPHPRE``, ``GPGRXYB``, ``GPGRGEO``, ``GPGRP``, ``GPCTY``, ``GPPWC``, ``GPTCO3``, ``GPMASSCOR`` (proportional & weighted), fused ``diagnose_pressure_gradient_force``, and ``StreamingColumnTracerAccumulator``
   * - ``tests/test_golden_spectral_parity.py``
     - 23
     - ``ectrans_spectral_v1.json``, ``openifs_cy49r1_stretched_filters_v1.json``, ``openifs_cy49r1_schmidt_tilted_v1.json``
     - Compiled ``ecTrans`` ``1.0.0``, OpenIFS ``CY49R1`` stretched filters & tilted Schmidt ``RSTRET``, ``windspharm``, Cesaro/Bandpass filters, LAM ``E-zone``/``etrans``, HEALPix SH
   * - ``tests/test_golden_regrid_parity.py``
     - 11
     - ``esmf_regrid_v1.json``
     - ``xesmf`` / ``esmpy`` sparse ESMF/SCRIP weights, horizontal stencils, vector regridding/rotation, ``regrid_zarr``/``stream_regrid``
   * - ``tests/test_golden_ocean_parity.py``
     - 9
     - ``ocean_gsw_xgcm_v1.json``
     - ``gsw`` TEOS-10 EOS, ``ocean_vertical_interpolate``, ``StreamingOceanVerticalAccumulator``, ``xgcm`` Arakawa-C operators

Additional golden fixtures in ``tests/fixtures/golden/`` are verified by ``tests/test_physics_land_surface.py`` (``openifs_cy50r1_land_surface_v1.json``), ``tests/test_physics_aerosol_deposition.py`` (``openifs_cy50r1_aerosol_deposition_v1.json``), and ``tests/test_parity_matrix.py`` (``pyproj_grids_v1.json``).

Direct CY49R1 / CY50R1 Fortran Golden Parity vs. Composite Diagnostics
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* **Direct compiled CY49R1 / CY50R1 Fortran Golden parity**: all ``fullpos-physics``
  kernels that port upstream OpenIFS subroutines directly (``diagnose_satur``,
  ``diagnose_cuadjtq``, ``diagnose_monin_obukhov_from_profile``,
  ``diagnose_monin_obukhov_from_fluxes``, ``diagnose_sea_roughness``,
  ``diagnose_screen_level``, ``diagnose_ocean_skin_temperature``,
  ``diagnose_pbl_height``, ``diagnose_eis``, ``diagnose_inversion_strength``,
  ``diagnose_layer_richardson``, ``diagnose_turbulence_edr``,
  ``diagnose_upper_level_edr``, ``diagnose_multilayer_edr``,
  ``diagnose_low_level_edr``, ``diagnose_eddy_diffusivity``,
  ``diagnose_refractivity_ducting``, ``diagnose_tofd``,
  ``diagnose_cloud_cover``, ``diagnose_cloud_base_and_levels``,
  ``diagnose_precip_type``, ``diagnose_icing``, ``diagnose_visibility``,
  ``diagnose_hydrometeor_visibility``, ``diagnose_dprecips_xfu``,
  ``diagnose_ac_cloud_model``, ``diagnose_ac_cloud_model2``,
  ``diagnose_mcica_clouds``, ``diagnose_mcica_generator``,
  ``diagnose_sea_salt_emission``, ``diagnose_aerosol_optics_550nm``,
  ``diagnose_eqsam4clim``, ``diagnose_eqsam4clim_ifs``,
  ``diagnose_cos_sza``, ``diagnose_liquid_effective_radius``,
  ``diagnose_ice_effective_radius``, ``diagnose_cdnc_activation``,
  ``diagnose_cdnc_activation_climatology``, ``diagnose_height_wind``,
  ``diagnose_blending_wind``, ``diagnose_cloud_supersatcheck``,
  ``diagnose_supsat``, ``diagnose_cloud_satadj``,
  ``diagnose_cape_cin``, ``diagnose_convective_env_init``,
  ``diagnose_convective_base``, ``diagnose_edmf_pbl``,
  ``diagnose_convective_ascent``, ``diagnose_convective_cloud_diag``,
  ``diagnose_convective_lfs``, ``diagnose_convective_downdraft``,
  ``diagnose_simplified_updraft``, ``diagnose_lightning``,
  ``diagnose_lightning_nox``, ``diagnose_sso_setup``,
  ``diagnose_sso_profile``, ``diagnose_sso_drag``,
  ``diagnose_spectral_gwd``, ``diagnose_spectral_gwd_simplified``), plus all
  ``arpifs/adiab`` hybrid dynamics, ``GPMASSCOR``, and CY50R1 VFE/``LAQMLIMITER``
  routines, are verified directly against compiled OpenIFS Fortran Golden
  fixtures.
* **Composite diagnostics reusing Fortran-verified kernels**: higher-level
  composite diagnostics without a separate standalone upstream Fortran subroutine
  — specifically ``diagnose_sea_fog`` (coupled 4-layer marine sea-fog reusing
  ``RADVIS`` and ``SATUR``/moist thermo),
  ``diagnose_visibility_with_aerosol_model`` (composing ``RADVIS`` with
  ``CamsHygroscopicExtinction``), ``diagnose_aerosol_lidar_532nm`` (reusing
  CAMS hygroscopic optics), ``diagnose_dust_emission_potential``,
  ``diagnose_wet_bulb_temperature``, ``diagnose_lcl``,
  ``clip_supersaturation``, ``diagnose_convective_velocity_scale``,
  ``diagnose_cat_ellrod``, and ``cell_area_km2`` — are covered by dedicated
  unit, streaming, and ``.fp`` xarray parity tests in
  ``tests/test_physics_*.py`` (while ``diagnose_lightning_and_nox`` couples the
  golden-verified ``CULIGHT`` and ``CULINOX`` kernels and is cross-checked in
  ``tests/test_golden_physics_convection_parity.py``).

Unit Tests
----------

Run the Golden Reference parity suites or the full test suite from the project
root without writing bytecode or pytest cache files:

.. code-block:: bash

   PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest --noconftest -p no:cacheprovider -q tests/test_golden_*.py
   PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest --noconftest -p no:cacheprovider -q tests/

Native Kernel Checks
--------------------

Low-level native horizontal kernels were checked against the OpenIFS/FULLPOS
formulas:

.. code-block:: text

   FPINT4  max_abs_error 0.0
   FPINT12 max_abs_error 0.0
   FPAVG   max_abs_error 0.0
   FPNEAR  max_abs_error 0.0

Real Data Checks
----------------

The native regular-grid horizontal path was checked on real ERA5 F96 data.
Use a locally available decoded F96 ``regular_gg`` model-level temperature
field when reproducing the check.

.. code-block:: text

   input:  <f96-model-level-grib>
   field:  t(time=0, hybrid=0)
   method: nearest
   RMSE:   0.0
   max:    0.0

.. code-block:: text

   input:  <f96-model-level-grib>
   field:  t(time=0, hybrid=0)
   method: bilinear
   RMSE:   4.584093342540204e-15
   max:    1.1368683772161603e-13

.. code-block:: text

   input:  <f96-model-level-grib>
   field:  t(time=0, hybrid=0)
   method: quadratic12
   RMSE:   6.8512788032415326e-15
   max:    1.1368683772161603e-13

.. code-block:: text

   input:  <f96-model-level-grib>
   field:  t(time=0, hybrid=0)
   method: average
   RMSE:   0.0
   max:    0.0

Native FULLPOS pressure-level interpolation was checked on real ERA5 O96
reduced-grid inputs. A model-level ``(time, hybrid, values)`` field plus
matching surface ``sp(time, values)`` were accepted, the GRIB ``pv`` vector was
split into 138 half-level ``A/B`` coefficients, and the hourly surface pressure
was aligned to the 6-hourly model times.

The native output was compared against the official ERA5 pressure-level product
on the same O96 grid for ``t/u/v/q`` at 200, 300, 400, and 500 hPa:

.. code-block:: text

   backend: FULLPOS PP-chain
   output:  t/u/v/q(time=4, pressure=4, values=40320)
   t overall RMSE: 0.188270 K,     max_abs: 7.17754 K
   u overall RMSE: 0.134141 m s-1, max_abs: 7.68178 m s-1
   v overall RMSE: 0.099900 m s-1, max_abs: 3.90626 m s-1
   q overall RMSE: 4.00771e-06,    max_abs: 5.84819e-04
   200 hPa t/u/v RMSE: 0.04056 / 0.03458 / 0.03500

The full JSON metric record and NetCDF comparison output from this run were
recorded as project-local validation artifacts.

For reduced Gaussian inputs, validate the native spectral regrid first, then
apply user-level horizontal interpolation only after the field has been
converted to a regular-row grid. Packed reduced-Gaussian direct horizontal
cases remain the narrower native special cases documented in
``horizontal.rst``.

The real-data pytest smoke for native pressure interpolation uses the same native pressure path
but does not require a fixed local file location. It reads the model-level and
surface inputs from ``FULLPOS_ERA5_MODEL_FILE`` and
``FULLPOS_ERA5_SURFACE_FILE`` when those environment variables are set; if
either file is missing the test is skipped. The check targets 200, 300, and
500 hPa for ``t/u/v/q``, verifies the native ``FULLPOS``/``APACHE`` attrs, and
uses an internal self-consistency comparison between the per-variable pressure
outputs.

The native hybrid-target wrapper was also smoke-tested on the same O96
model-level data for ``target="model_level"``. Target full-level pressures are
computed from target hybrid half-level coefficients in Fortran:

.. code-block:: text

   output: fullpos_native_model_level_o96_tuvq_time0_ml1-10.nc
   shape:  t/u/v/q(model_level=10, values=40320)
   max_abs(out - input): q=0, t=0.5664, u=4.01745, v=2.70177

The non-zero ``t/u/v`` differences are expected for this PP-chain path because
``PPT`` and ``PPUV`` apply FULLPOS variable-specific interpolation logic. This
check is not a validation of the complete ``POS`` ``CDCONF='M'`` copy branch.

Native potential-temperature target-pressure calculation is covered by a
low-level synthetic check. The test constructs a temperature profile from a
known theta profile, calls native ``GPTET``/``PPLTETA`` through
``theta_pressures``, and verifies the resulting pressure of internal theta
surfaces. Dataset-level tests also verify that ``target="potential_temperature"``
uses the dataset ``t`` variable to locate theta surfaces and then interpolates
``u``/``v`` through the native wind pair path.

The current native FULLPOS/OpenIFS-backed vertical validation path is the
pressure-level route: confirm that the Dataset input includes ``t``, ``u``,
``v``, and ``q``, provide surface pressure, and check the native ``APACHE``
attrs plus the pressure-level output against a known reference or the
built-in smoke tests. The same dataset path is used for the implemented
first-level targets, which remain wrappers around native pressure lookup and
interpolation rather than a full ``POS`` workflow.

Native temperature-surface calculation is covered by a low-level check that
calls ``temperature_pressures`` and verifies finite positive target pressures
from vendored ``PPLTW``/``FPPS``. Dataset-level tests verify
``target="temperature"`` uses dataset ``t`` to locate target surfaces and then
interpolates ``u``/``v``/``q`` through native PP-chain kernels.

Native height-above-orography target-pressure calculation is covered by a
low-level check that calls ``height_above_orography_pressures`` and verifies
finite pressures, exact agreement between the 0 m target and surface pressure,
and pressure decrease with increasing height. Dataset-level tests verify
``target="height_above_orography"`` uses dataset ``t`` and optional ``q``,
accepts ECMWF surface geopotential ``z``, broadcasts static orography over
time, and interpolates ``u``/``v``/``q`` through native PP-chain kernels.

The same path was checked on real ERA5 O96 reduced-grid data. A model-level
``(time=1, hybrid=137, values=40320)`` sample, matching surface pressure, and
O96 surface geopotential were processed at 0, 100, 500, 1000, and 3000 m above
orography:

.. code-block:: text

   backend: FULLPOS GPHPRE/GPGEO/FPPS + PP-chain
   output:  t/u/v/q(time=1, height_above_orography=5, values=40320)
   target pressure finite fraction: 1.0
   height 0 m surface-pressure max_abs_error: 0.0 Pa
   pressure strictly decreases with height fraction: 1.0
   target pressure range: 33238.64 .. 104378.45 Pa

The sample NetCDF output and matching metrics JSON file were recorded as
project-local validation artifacts.

Native height-above-sea target-pressure calculation is covered by the same
low-level and Dataset-level checks. The low-level check verifies finite
pressures, exact agreement between the 0 m sea-level target and surface
pressure for a zero-orography column, greater-than-surface pressure for a
positive-orography column at 0 m, and pressure decrease with increasing
absolute height.

The same ERA5 O96 sample was processed at 0, 100, 500, 1000, and 3000 m above
sea level:

.. code-block:: text

   backend: FULLPOS GPHPRE/GPGEO/FPPS + PP-chain
   output:  t/u/v/q(time=1, height_above_sea=5, values=40320)
   target pressure finite fraction: 1.0
   pressure strictly decreases with height fraction: 1.0
   target pressure range: 64941.76 .. 105808.47 Pa
   surface height range: -100.54 .. 5535.45 m

The sample NetCDF output and matching metrics JSON file were recorded as
project-local validation artifacts.

Native flight-level interpolation is covered by a Dataset-level check that
compares ``target="flight_level"`` against the equivalent
``target="height_above_sea"`` request after converting flight-level numbers to
metres. For example, ``FL10`` and ``FL20`` are checked against 304.8 m and
609.6 m above mean sea level. The numerical pressure lookup and field
interpolation remain on the native FULLPOS ``GPHPRE``/``GPGEO``/``FPPS`` plus
PP-chain path.

The same ERA5 O96 sample was processed at ``FL100``, ``FL200``, ``FL300``, and
``FL350`` for ``t/u/v/q``. The output was compared with
``target="height_above_sea"`` at 3048, 6096, 9144, and 10668 m:

.. code-block:: text

   backend: FULLPOS GPHPRE/GPGEO/FPPS + PP-chain
   output:  t/u/v/q(time=1, flight_level=4, values=40320)
   finite fraction: 1.0 for all variables
   equivalence RMSE: 0.0 for t/u/v/q
   equivalence max_abs: 0.0 for t/u/v/q

The sample NetCDF output and matching metrics JSON file were recorded as
project-local validation artifacts.

Validation Tools
----------------

Roundtrip validation:

.. code-block:: bash

   python tools/roundtrip_error.py --path model.grib2 --max-levels 4 --chunk-size 4

Chunk-size benchmark:

.. code-block:: bash

   python tools/benchmark_chunks.py --path model.grib2 --chunk-size 16 64 none

Regression threshold check:

.. code-block:: bash

   python tools/check_regression.py

Compare native FULLPOS pressure output against an official pressure-level
product:

.. code-block:: bash

   python tools/compare_native_pressure_reference.py model.grib2 surface.grib truth.grib2 --variables t u v q --levels-hpa 200 300 400 500 --output-json native_metrics.json
