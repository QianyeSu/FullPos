API Reference
=============

Top-Level API
-------------

The top-level ``fullpos`` package re-exports the main user-facing functions and
classes from the modules below. For horizontal regridding, start with the four
canonical top-level entrypoints:

1. :func:`fullpos.regrid` — one-shot scalar regridding across all supported grids and methods.
2. :func:`fullpos.regrid_vector` — coupled 2D ``(u, v)`` 3D spherical Cartesian vector regridding.
3. :func:`fullpos.stream_regrid` — bounded-memory out-of-core Zarr v3 / Icechunk streaming regridding.
4. :class:`fullpos.Regridder` — reusable grid-pair regridder with canonical execution methods
   ``__call__``, ``apply``, ``apply_vector``, and ``iter_regrid_slabs``.

Horizontal Regridding Entrypoint Decision Table
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 28 24 48

   * - Workflow
     - Canonical Entrypoint
     - Notes
   * - One-shot scalar regridding (DataArray, Dataset, or NumPy)
     - ``fullpos.regrid`` (or ``da.fp.regrid`` / ``ds.fp.regrid``)
     - Unified dispatcher supporting spectral, horizontal (``bilinear``, ``quadratic12``, ``nearest``, ``average``, ``cubic_qm``, ``weno``), conservative, masked, and unstructured methods. Defaults: ``method="linear"``, ``missing_policy="error"``.
   * - Coupled 2D vector ``(u, v)`` regridding
     - ``fullpos.regrid_vector`` (or ``Regridder.apply_vector``)
     - Pole-safe 3D unit-sphere Cartesian ``(vx, vy, vz)`` interpolation with optional grid-azimuth rotation.
   * - Out-of-core Zarr v3 / Icechunk streaming
     - ``fullpos.stream_regrid`` (or ``ds.fp.stream_regrid``)
     - Streams chunked datasets directly to memory or an ``output_store`` with automatic memory planning.
   * - Repeated regridding or saved/mmapped weights
     - ``fullpos.Regridder``
     - Reuse compiled plans or ``.fpw`` / ESMF / SCRIP weights via ``rg(obj)``, ``rg.apply(obj)``, ``rg.apply_vector(u, v)``, or ``rg.iter_regrid_slabs(...)``.
   * - Direct low-level method-specific helpers
     - ``fullpos.interpolation.<helper>``
     - Import specialized helpers (e.g. ``bilinear_interpolate``, ``conservative_interpolate``, ``knn_interpolate``) directly from ``fullpos.interpolation`` with zero deprecation warnings.

.. note::

   **Default differences between ``regrid`` and ``horizontal_interpolate``:**
   ``fullpos.regrid`` defaults to ``method="linear"`` (native ECTRANS spectral
   on Gaussian pairs, bilinear otherwise) and ``missing_policy="error"``.
   ``fullpos.interpolation.horizontal_interpolate`` defaults to
   ``method="bilinear"`` and ``missing_policy=None``. Both defaults are
   preserved unchanged to avoid silent numerical shifts; pass ``method=`` and
   ``missing_policy=`` explicitly when migrating from ``horizontal_interpolate``
   to ``regrid``.

Deprecated Aliases & Migration Table
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The redundant top-level aliases and method-specific wrappers below are excluded
from ``fullpos.__all__`` and ``dir(fullpos)``. They remain lazily importable
from ``fullpos`` during the deprecation window and emit a ``DeprecationWarning``.

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Deprecated Symbol / Method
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

Common imports:

.. code-block:: python

   from fullpos import (
       regrid,
       regrid_vector,
       stream_regrid,
       Regridder,
       SpectralFilter,
       FullposError,
       FullposValueError,
       FullposArgumentError,
       FullposDimensionError,
       FullposGridError,
       FullposTypeError,
       FullposNumericalError,
       FullposNotImplementedError,
       FullposBackendError,
       FullposDataArrayAccessor,
       FullposDatasetAccessor,
       register_xarray_accessor,
       regrid_values,
       spectral_regrid,
       spectral_regrid_values,
       spectral_fit,
       spectral_synthesis,
       iter_spectral_synthesis_slabs,
       iter_spectral_wind_synthesis_slabs,
       spectral_filter,
       generic_spectral_filter,
       cesaro_filter_profile,
       cesaro_summation_filter,
       bandpass_spectral_filter,
       frame_filter,
       frame_indices,
       frame_expand,
       kinetic_energy_spectrum,
       LamSpectralTransform,
       lam_extend_ezone,
       lam_crop_ci_domain,
       lam_next_fft_size,
       schmidt_coordinates,
       schmidt_map_factor,
       schmidt_rotate_winds,
       schmidt_spectral_fit,
       schmidt_spectral_synthesis,
       schmidt_spectral_regrid,
       schmidt_spectral_regrid_vector,
       RegularLatLonGrid,
       HealpixGrid,
       CurvilinearGrid,
       UnstructuredGrid,
       CubedSphereGrid,
       ProjectedGrid,
       laea_grid,
       lambert_lam_grid,
       transverse_mercator_grid,
       albers_grid,
       irregular_latlon_grid,
       is_irregular_latlon_grid,
       lfric_cubed_sphere_grid,
       named_grid,
       from_grid_spec,
       to_grid_spec,
       space_view_grid,
       cubed_sphere_grid,
       is_cubed_sphere_grid,
       crop_area,
       shift_longitude,
       caas_filter,
       gridbox_statistics,
       load_esmf_weights,
       load_scrip_weights,
       save_esmf_weights,
       save_scrip_weights,
       load_weights,
       save_weights,
       plan_stream_regrid,
       StreamRegridPlan,
       plan_worker_pool,
       WorkerPoolPlan,
       PlannerPolicy,
       ResourceBudget,
       resource_budget,
       scoped_threads,
       active_rayon_threads,
       OperatorCostProfile,
       HardwareSnapshot,
       DataFootprint,
       probe_hardware_snapshot,
       plan_dynamic_batch_size,
       RuntimeConfig,
       get_runtime_config,
       set_runtime_config,
       reset_runtime_config,
       runtime_config,
       clear_caches,
       probe_system_memory,
       uv_to_cartesian_3d,
       cartesian_3d_to_uv,
       land_sea_mask_to_grid,
       nabla_gradient,
       nabla_divergence,
       nabla_curl,
       nabla_laplacian,
       backend_info,
       capabilities,
       doctor,
       example_dataset,
       wave_smooth,
       ThermodynamicConstants,
       TropopauseConfig,
       VfeConfig,
       ApacheConfig,
       ApacheConfigLike,
       CapeBounds,
       CapeConfig,
       CapeConfigLike,
       PtypeThresholds,
       WindGustConfig,
       WindGustConfigLike,
       PpThpwConfig,
       PpThpwConfigLike,
       BunkersConfig,
       BunkersConfigLike,
       PpExtrapConfig,
       PpExtrapConfigLike,
       LowLevelEdrConfig,
       LowLevelEdrConfigLike,
       UpperLevelEdrConstants,
       UpperLevelEdrConstantsLike,
       MultiLayerEdrConstants,
       MultiLayerEdrConstantsLike,
       coerce_upper_level_edr_constants,
       coerce_multilayer_edr_constants,
       diagnose_upper_level_edr,
       diagnose_multilayer_edr,
       EddyDiffusivityConstants,
       EddyDiffusivityConstantsLike,
       MoninObukhovFluxConfig,
       MoninObukhovFluxConfigLike,
       MoninObukhovProfileConfig,
       MoninObukhovProfileConfigLike,
       OceanSkinConfig,
       OceanSkinConfigLike,
       PblHeightConfig,
       PblHeightConfigLike,
       column_integral,
       column_cumsum,
       mass_streamfunction,
       vertical_velocity,
       finalize_budget,
       plan_vertical_chunk_levels,
       StreamingMemoryEstimate,
       HydrostaticStreamState,
       ChunkSeamState,
       StreamingColumnIntegralAccumulator,
       StreamingBudgetAccumulator,
       StreamingColumnCumsumAccumulator,
       StreamingMassStreamfunctionAccumulator,
       StreamingVerticalVelocityAccumulator,
       StreamingConservativeRemapAccumulator,
       StreamingVerticalInterpAccumulator,
       StreamingOceanVerticalAccumulator,
       StreamingFreezingLevelAccumulator,
       StreamingCloudBaseAccumulator,
       StreamingSrhAccumulator,
       StreamingWindGustAccumulator,
       StreamingPrecipitationTypeAccumulator,
       StreamingCapeCinAccumulator,
       StreamingTropopauseAccumulator,
       diagnose_cape_cin,
       diagnose_cloud_base,
       diagnose_column_energy,
       diagnose_freezing_level,
       diagnose_geopotential,
       diagnose_ivt,
       diagnose_msl,
       diagnose_potential_vorticity,
       diagnose_precipitation_type,
       diagnose_relative_humidity,
       diagnose_seapre,
       diagnose_srh,
       diagnose_tcwv,
       diagnose_tropopause,
       diagnose_vertical_velocity,
       diagnose_wet_bulb_potential_temperature,
       diagnose_wind_gust,
       ocean_potential_density,
       ocean_sigma_to_depth,
       ocean_vertical_interpolate,
       ArakawaCGrid,
       cgrid_divergence,
       cgrid_vorticity,
       cgrid_to_agrid,
       agrid_to_cgrid,
       regrid_staggered_vector,
       apache_pressure_interpolate,
       remap_model_levels_3d,
       vertical_conservative_remap,
       vertical_interpolate,
       interpolate_3d_points,
       sample_trajectories,
       apply_qm_limiter,
       # Additional top-level exports across grids, interpolation, filters, spectral, surface, vertical, and budgets
       resolve_slab_chunk_size,
       StretchedSpectralFilter,
       apply_stretched_filter,
       build_stretched_filter_matrix,
       filter_spectral_coefficients,
       fpfilter_profile,
       gaussian_filter_profile,
       level_specific_spectral_filter,
       load_filter_matrix,
       load_spectral_filter,
       low_pass_filter_profile,
       save_filter_matrix,
       save_spectral_filter,
       spectral_filter_fused,
       curvilinear_grid,
       grid_latitudes,
       grid_longitudes,
       healpix_grid,
       is_curvilinear_grid,
       is_healpix_grid,
       is_projected_grid,
       is_regular_latlon_grid,
       is_unstructured_grid,
       lambert_conformal_grid,
       mercator_grid,
       parse_healpix_grid,
       parse_regular_latlon_grid,
       polar_stereographic_grid,
       regular_latlon_grid,
       rotated_latlon_grid,
       unstructured_grid,
       fe_longest_diagonal,
       grid_cell_areas,
       healpix_reorder,
       rotate_tensor_field,
       rotate_vector_field,
       rotate_winds_to_grid,
       fpint4x_kernel,
       horizontal_masked_regular_kernel,
       horizontal_masked_regular_kernel_batch,
       CooperativeHostLease,
       CooperativeLedgerSnapshot,
       read_cooperative_ledger,
       fpuv2kp,
       healpix_fit,
       healpix_synthesis,
       healpix_vordiv_synthesis,
       helmholtz_decomposition,
       lam_derivatives,
       lam_derivatives_spectral,
       lam_fit,
       lam_geometry_info,
       lam_spectral_filter,
       lam_spectral_filter_coeffs,
       lam_spectral_norms,
       lam_synthesis,
       lam_uv_to_vordiv,
       lam_vordiv_to_uv,
       spectral_fit_values,
       spectral_norms,
       spectral_streamfunction_velocity_potential,
       spectral_synthesis_values,
       spectral_vordiv,
       spectral_wind_synthesis,
       stretched_map_factor,
       SimRefMaxConfig,
       SimReflectivityConfig,
       clip_physical_fields,
       correct_surface_orography,
       diagnose_sim_ref_max,
       diagnose_simulated_reflectivity,
       diagnose_surface_achmt,
       modify_precipitation_field,
       AdaptiveVerticalChunker,
       adjust_vertical_chunk_levels,
       cap_saturation_humidity,
       ctvtot,
       gpept,
       gpiet,
       pressure_pp2dint,
       verderfe,
       verints,
       vertical_capabilities,
       HybridDynamicsConstants,
       StreamingColumnTracerAccumulator,
       diagnose_gphpre_extended,
       diagnose_gpgrxyb,
       diagnose_gpgrgeo,
       diagnose_gpgrp,
       diagnose_geopotential_gradient,
       diagnose_pressure_gradient_force,
       diagnose_gpcty,
       diagnose_gppwc,
       diagnose_gptco3,
       VfeConfig,
       VfeConfigLike,
       coerce_vfe_config,
       verderfe,
       verints,
       MassCorrectionConstants,
       solve_spherical_poisson,
       spectral_flux_divergence,
       diagnose_gpmasscor,
   )

Use ``capabilities()`` to inspect the current native feature boundary from
Python. It reports the native spectral, filtering, horizontal, and vertical
paths that are wired today, including the reduced-Gaussian note that user-level
horizontal interpolation should follow native spectral regridding.

For the explicit native ECTRANS/FIAT spectral path, use
``spectral_regrid(...)`` and ``spectral_regrid_values(...)`` (preserving
``missing_policy="error" | "ignore"``). ``regrid(...)`` and ``Regridder(...)``
also support weighted horizontal methods (``"conservative"``, ``"bilinear"``,
``"voronoi"``, ``"knn"``, ``"fe"``) with unified ``nonlinear=`` /
``missing_policy=`` ECMWF ``MIR 1.30.2`` policies (``"missing_if_all_missing"``,
``"missing_if_any_missing"``, ``"missing_if_heaviest_missing"``,
``"heaviest"``).

``regrid(...)`` accepts Gaussian (``O``/``F``/``N``), regular lat/lon (``LL*``),
HEALPix (``H*``/``HN*``), ``CubedSphereGrid`` (``C*``), ``ProjectedGrid``,
``CurvilinearGrid``, and ``UnstructuredGrid`` grids across spectral and weighted
horizontal engines. Regular latitude/longitude grids (``LL1.0``, ``LL0.25``,
custom ``RegularLatLonGrid``) are supported as both ``source_grid`` and
``target_grid`` natively in Rust (``LL`` target outputs use cell-center
latitude coordinates).

For Gaussian-grid naming, ``F<N>`` is the canonical full regular Gaussian
name, while ``N<N>`` remains accepted as a compatibility alias for the same
regular Gaussian layout. For spectral transforms and diagnostics, ``ntrunc=None``
preserves the default ``grid.n - 1`` (or ``min(source_grid.n - 1, target_grid.n - 1)``),
while explicit ``ntrunc`` is supported up to the Gaussian transform limit ``min(nlat - 1, max_nlon // 2 - 1)`` (e.g., ``T639``
on ``F480``).

For multi-process worker sizing, low-RAM (``<= 32 GiB``) swap protection,
hardware × operator × data dynamic batching (``chunk_size="auto"``), and
bounded-memory cross-chunk vertical streaming, see :func:`fullpos.plan_worker_pool`,
:func:`fullpos.plan_dynamic_batch_size`, :class:`fullpos.OperatorCostProfile`,
:class:`fullpos.ResourceBudget`, :func:`fullpos.plan_vertical_chunk_levels`,
:class:`fullpos.WorkerPoolPlan`, :class:`fullpos.PlannerPolicy`,
:class:`fullpos.RuntimeConfig`, :class:`fullpos.ThermodynamicConstants`, and the
``Streaming*Accumulator`` classes in :doc:`vertical`, :doc:`physics`,
:doc:`horizontal`, and :doc:`spectral`.

Spectral Module
---------------

.. automodule:: fullpos.spectral
   :members:

.. automodule:: fullpos.lam_ezone
   :members:

.. automodule:: fullpos.schmidt
   :members:

Mass Correction & Spherical Spectral Operators
----------------------------------------------

.. automodule:: fullpos.mass_correction
   :members:

Filters
-------

.. automodule:: fullpos.filters
   :members:

.. automodule:: fullpos.filters.frame
   :members:

Horizontal Interpolation
------------------------

.. automodule:: fullpos.interpolation.horizontal
   :members:

.. automodule:: fullpos.interpolation.conservative
   :members:

.. automodule:: fullpos.interpolation.gridbox_stats
   :members:

.. automodule:: fullpos.interpolation.weights_io
   :members:

.. automodule:: fullpos.interpolation.zarr_io
   :members:

.. automodule:: fullpos.interpolation.vector
   :members:

.. automodule:: fullpos.area
   :members:

Differential Operators
----------------------

.. automodule:: fullpos.operators
   :members:

Surface Masks
-------------

.. automodule:: fullpos.masks
   :members:

Vertical Interpolation
----------------------

.. automodule:: fullpos.vertical
   :members:

Ocean Vertical Interpolation & Density
--------------------------------------

.. automodule:: fullpos.ocean
   :members:

Arakawa-C Staggered Ocean Grid
------------------------------

.. automodule:: fullpos.ocean_cgrid
   :members:

Atmospheric Physics
-------------------

See :doc:`physics` for the user guide across all thirteen OpenIFS CY49R1/CY50R1
physics submodules (``moist_thermo``, ``surface_layer``, ``pbl``,
``clouds_fog``, ``aerosol``, ``convection``, ``gravity_wave``,
``eddy_diffusivity``, ``radiation_microphysics``, ``surface_blending``,
``supersat``, ``land_surface``, and ``aerosol_deposition``), runtime-configurable domain constants, and the marine sea-fog,
aviation icing, turbulent eddy diffusivity, and cloud saturation adjustment
workflows.

Common imports:

.. code-block:: python

   from fullpos.physics import (
       physics_capabilities,
       ThermodynamicConstants,
       MoistThermoConstants,
       SurfaceLayerConstants,
       MoninObukhovFluxConfig,
       MoninObukhovFluxConfigLike,
       MoninObukhovProfileConfig,
       MoninObukhovProfileConfigLike,
       OceanSkinConfig,
       OceanSkinConfigLike,
       PblConstants,
       PblHeightConfig,
       PblHeightConfigLike,
       CloudFogConstants,
       IcingConstants,
       IcingConstantsLike,
       VisibilityThresholds,
       AerosolConstants,
       CamsHygroscopicExtinction,
       ConvectionConstants,
       ConvectionDiagConfig,
       NjktLevels,
       GravityWaveConstants,
       GravityWaveConfig,
       GwdLevels,
       LowLevelEdrConfig,
       LowLevelEdrConfigLike,
       UpperLevelEdrConstants,
       UpperLevelEdrConstantsLike,
       MultiLayerEdrConstants,
       MultiLayerEdrConstantsLike,
       coerce_upper_level_edr_constants,
       coerce_multilayer_edr_constants,
       EddyDiffusivityConstants,
       EddyDiffusivityConstantsLike,
       SolarZenithConstants,
       SolarZenithConstantsLike,
       LiquidEffectiveRadiusConstants,
       LiquidEffectiveRadiusConstantsLike,
       IceEffectiveRadiusConstants,
       IceEffectiveRadiusConstantsLike,
       CdncActivationConstants,
       CdncActivationConstantsLike,
       SurfaceBlendingConstants,
       SurfaceBlendingConstantsLike,
       CloudSatAdjConstants,
       CloudSatAdjConstantsLike,
       LandSurfaceConstants,
       LandSurfaceConstantsLike,
       Eqsam4ClimConstants,
       Eqsam4ClimConstantsLike,
       DryDepositionConstants,
       DryDepositionConstantsLike,
       MeteoFranceVisibilityConstants,
       MeteoFranceVisibilityConstantsLike,
       MeteoFrancePrecipConstants,
       MeteoFrancePrecipConstantsLike,
       AcranebCloudOpticsConstants,
       AcranebCloudOpticsConstantsLike,
       Acraneb2CloudOpticsConstants,
       Acraneb2CloudOpticsConstantsLike,
       McicaConstants,
       McicaConstantsLike,
       HybridDynamicsConstants,
       StreamingColumnTracerAccumulator,
       AERO_SPECIES_NAMES,
       CLOUD_OVERLAP_SCHEMES,
       CONVECTION_TYPE_CODES,
       DECORR_LAT_MODES,
       DUST_EMISSION_SCHEMES,
       LIGHTNING_MODES,
       LINOX_PROFILE_MODES,
       PBL_TYPE_CODES,
       PRECIP_TYPE_CODES,
       PRECIP_XFU_STATS,
       SEA_FOG_REGIME_CODES,
       SEA_SALT_SCHEMES,
       TEGEN_AEROSOL_TYPES,
       LIQUID_EFFECTIVE_RADIUS_SCHEMES,
       ICE_EFFECTIVE_RADIUS_SCHEMES,
       VISIBILITY_ALGORITHMS,
       VISIBILITY_REGIME_CODES,
       SUPERSAT_PHASE_PARTITIONS,
       AEROSOL_DRYDEP_SCHEMES,
       DRYDEP_LAMINAR_SCHEMES,
       DRYDEP_SEASON_SCHEMES,
       DRYDEP_SURF_SCHEMES,
       GAS_DRYDEP_SCHEMES,
       diagnose_satur,
       diagnose_cuadjtq,
       diagnose_wet_bulb_temperature,
       diagnose_lcl,
       clip_supersaturation,
       diagnose_monin_obukhov_from_fluxes,
       diagnose_monin_obukhov_from_profile,
       diagnose_sea_roughness,
       diagnose_screen_level,
       diagnose_ocean_skin_temperature,
       diagnose_height_wind,
       diagnose_blending_wind,
       diagnose_cloud_supersatcheck,
       diagnose_supsat,
       diagnose_cloud_satadj,
       diagnose_surface_kinematic_fluxes,
       diagnose_skin_conductivity,
       diagnose_surface_energy_balance,
       diagnose_surface_canopy_resistance,
       diagnose_surface_evap_partition,
       diagnose_urban_canyon_albedo,
       diagnose_surface_gust,
       diagnose_eqsam4clim,
       diagnose_eqsam4clim_ifs,
       diagnose_aerosol_gravitational_settling,
       diagnose_aerosol_dry_deposition_velocity,
       diagnose_drydep_season_landuse,
       diagnose_drydep_laminar_resistance,
       diagnose_drydep_surface_resistance,
       diagnose_gas_dry_deposition_velocity,
       diagnose_pbl_height,
       diagnose_eis,
       diagnose_inversion_strength,
       diagnose_convective_velocity_scale,
       diagnose_layer_richardson,
       diagnose_turbulence_edr,
       diagnose_cat_ellrod,
       diagnose_refractivity_ducting,
       diagnose_tofd,
       diagnose_cloud_cover,
       diagnose_cloud_base_and_levels,
       diagnose_precip_type,
       diagnose_visibility,
       diagnose_visibility_with_aerosol_model,
       diagnose_hydrometeor_visibility,
       diagnose_dprecips_xfu,
       diagnose_ac_cloud_model,
       diagnose_ac_cloud_model2,
       diagnose_mcica_clouds,
       diagnose_mcica_generator,
       tabulate_mcica_xcw,
       diagnose_sea_fog,
       diagnose_icing,
       diagnose_low_level_edr,
       diagnose_upper_level_edr,
       diagnose_multilayer_edr,
       diagnose_eddy_diffusivity,
       diagnose_sea_salt_emission,
       diagnose_dust_emission_potential,
       diagnose_aerosol_optics_550nm,
       diagnose_aerosol_lidar_532nm,
       diagnose_cos_sza,
       diagnose_liquid_effective_radius,
       diagnose_ice_effective_radius,
       diagnose_cdnc_activation,
       diagnose_cdnc_activation_climatology,
       compute_njkt_from_pressure,
       cell_area_km2,
       diagnose_cape_cin,
       diagnose_convective_env_init,
       diagnose_convective_base,
       diagnose_edmf_pbl,
       diagnose_convective_ascent,
       diagnose_convective_cloud_diag,
       diagnose_convective_lfs,
       diagnose_convective_downdraft,
       diagnose_simplified_updraft,
       diagnose_lightning,
       diagnose_lightning_nox,
       diagnose_lightning_and_nox,
       compute_gwd_levels_from_pressure,
       diagnose_sso_setup,
       diagnose_sso_profile,
       diagnose_sso_drag,
       diagnose_spectral_gwd,
       diagnose_spectral_gwd_simplified,
       run_column_streamed,
       run_pointwise_slabbed,
   )

.. automodule:: fullpos.physics
   :members:

GRIB Interoperability
---------------------

GRIB1/GRIB2 reading and writing are handled by the companion pure-Rust
``gribx>=0.5.0`` package rather than ``fullpos`` itself (including CF-1.8
``cf_grid_mapping=True`` CRS hygiene on regridding, streaming ``GribWriter`` /
multi-message template cloning, transparent compressed/archive reads, and
``GribCatalog`` discovery). See :doc:`grib` for the ``gribx`` + ``fullpos``
workflow.

Low-Level Native Kernels
------------------------

.. automodule:: fullpos.interpolation.kernels
   :members:

xarray Accessor
---------------

See :doc:`xarray` for usage examples and :class:`~fullpos.xarray_accessor.FullposDataArrayAccessor` /
:class:`~fullpos.xarray_accessor.FullposDatasetAccessor` reference.

.. automodule:: fullpos.xarray_accessor
   :members:

Errors
------

.. automodule:: fullpos.errors
   :members:
