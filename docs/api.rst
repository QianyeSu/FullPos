API Reference
=============

Top-Level API
-------------

The top-level ``fullpos`` package exposes a curated core API (high-level
regridding, spectral, vertical, ocean, operator, grid, xarray accessor,
diagnostics, and runtime-configuration entrypoints) together with lazy domain
submodules. Domain-specific constants, configuration dataclasses, streaming
accumulators, low-level kernels, and atmospheric physics diagnostics live in
their canonical submodules below. Legacy 0.8.x root aliases and ``fullpos.api``
remain available as lazy compatibility shims that emit ``DeprecationWarning``
until ``1.0``.

Core imports:

.. code-block:: python

   from fullpos import (
       # Regridding & horizontal interpolation
       Regridder,
       regrid,
       regrid_values,
       spectral_regrid,
       spectral_regrid_values,
       horizontal_interpolate,
       conservative_interpolate,
       regrid_vector,
       load_weights,
       save_weights,
       stream_regrid,
       regrid_zarr,
       plan_stream_regrid,
       plan_worker_pool,
       # Spectral & filtering
       SpectralFilter,
       LamSpectralTransform,
       spectral_fit,
       spectral_synthesis,
       spectral_filter,
       # Vertical & ocean
       vertical_interpolate,
       vertical_conservative_remap,
       column_integral,
       mass_streamfunction,
       vertical_velocity,
       ocean_vertical_interpolate,
       # Area, masks & differential operators
       crop_area,
       shift_longitude,
       masked_surface_interpolate,
       nabla_gradient,
       nabla_divergence,
       nabla_curl,
       nabla_laplacian,
       # Core grid classes & lookup
       RegularLatLonGrid,
       HealpixGrid,
       CurvilinearGrid,
       UnstructuredGrid,
       CubedSphereGrid,
       ProjectedGrid,
       ArakawaCGrid,
       named_grid,
       # Exceptions
       FullposError,
       FullposValueError,
       FullposArgumentError,
       FullposDimensionError,
       FullposGridError,
       FullposTypeError,
       FullposNumericalError,
       FullposNotImplementedError,
       FullposBackendError,
       # xarray accessor, diagnostics & sample data
       FullposDataArrayAccessor,
       FullposDatasetAccessor,
       register_xarray_accessor,
       backend_info,
       capabilities,
       doctor,
       example_dataset,
       wave_smooth,
       # Runtime configuration & resource budgeting
       RuntimeConfig,
       get_runtime_config,
       set_runtime_config,
       reset_runtime_config,
       runtime_config,
       clear_caches,
       ResourceBudget,
       resource_budget,
       scoped_threads,
       PlannerPolicy,
       OperatorCostProfile,
       HardwareSnapshot,
       DataFootprint,
       active_rayon_threads,
       probe_hardware_snapshot,
       plan_dynamic_batch_size,
       resolve_slab_chunk_size,
   )

Domain submodules:

.. code-block:: python

   from fullpos import (
       area,
       cli,
       data,
       diagnostics,
       errors,
       filters,
       grids,
       interpolation,
       lam_ezone,
       masks,
       mass_correction,
       metadata,
       ocean,
       ocean_cgrid,
       operators,
       physics,
       regridder,
       schmidt,
       spectral,
       surface,
       vertical,
       xarray_accessor,
   )
   from fullpos.filters import (
       bandpass_spectral_filter,
       cesaro_summation_filter,
       frame_filter,
   )
   from fullpos.grids import from_grid_spec, to_grid_spec
   from fullpos.interpolation import (
       caas_filter,
       gridbox_statistics,
       load_esmf_weights,
       load_scrip_weights,
       WorkerPoolPlan,
   )
   from fullpos.mass_correction import (
       MassCorrectionConstants,
       diagnose_gpmasscor,
       solve_spherical_poisson,
   )
   from fullpos.ocean_cgrid import cgrid_divergence, cgrid_vorticity
   from fullpos.spectral import helmholtz_decomposition, kinetic_energy_spectrum
   from fullpos.vertical import (
       StreamingBudgetAccumulator,
       ThermodynamicConstants,
       VfeConfig,
       diagnose_cape_cin,
       plan_vertical_chunk_levels,
       verderfe,
       verints,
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
:class:`fullpos.ResourceBudget`, :func:`fullpos.vertical.plan_vertical_chunk_levels`,
:class:`fullpos.interpolation.WorkerPoolPlan`, :class:`fullpos.PlannerPolicy`,
:class:`fullpos.RuntimeConfig`, :class:`fullpos.vertical.ThermodynamicConstants`, and the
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
