Atmospheric Physics & Marine Sea-Fog Diagnostics
================================================

Backend Architecture
--------------------

``fullpos.physics`` provides a standalone Pure-Rust ECMWF OpenIFS CY49R1 /
CY50R1 atmospheric physics and boundary-layer diagnostic suite implemented in
the ``fullpos-physics`` workspace crate (exposed via ``fullpos._fullpos_rs``
with zero Fortran, C, FIAT, or external runtime dependencies).

All exports in ``fullpos.physics`` use PEP 562 lazy loading, so
``import fullpos.physics`` does not eagerly import ``numpy``, ``xarray``,
``dask``, or the compiled extension until a diagnostic or constant bundle is
accessed. Call :func:`~fullpos.physics.physics_capabilities` (or
``ds.fp.physics_capabilities()``) to inspect the active crate metadata,
supported precisions (``["float32", "float64"]``), and the seventeen
CY49R1/CY50R1 physics submodules:

* ``moist_thermo``: saturation humidity (``SATUR``), iterative saturation
  adjustment (``CUADJTQ``), isobaric wet-bulb temperature, Lifting Condensation
  Level (LCL), and supersaturation clipping.
* ``surface_layer``: Monin–Obukhov similarity from turbulent fluxes
  (``VUPDZ0``) and profiles (``VEXCS``), Charnock sea-surface roughness
  (``VUPDZ0``), 10 m / 2 m screen-level diagnostics (``SPPCFL``), and ocean
  cool-skin / warm-layer skin temperature (``VOSKIN``).
* ``pbl``: bulk-Richardson PBL height (``VDFDPBL``), Estimated Inversion
  Strength (``VDFEIS``) and marine BL inversion structure, convective velocity
  scale :math:`w_*` and layer Richardson number (``VDFHGHTN``), clear-air and
  mountain-wave turbulence EDR / Ellrod-1 (``DIAG_TURB``), radio refractivity
  and radar ducting (``DUCTDIA``), and turbulent orographic form drag
  (``VDFTOFDC``).
* ``clouds_fog``: ``CLDPP`` cloud overlap (maximum-random, maximum, random,
  generalized exponential with latitude-dependent decorrelation),
  ``DIAG_CLOUDS`` cloud base / 5-octa ceiling / 0 °C & −10 °C dry-bulb and
  0 °C & 1 °C wet-bulb levels, WMO code table 4.201 precipitation type,
  ``RADVIS`` visibility (``"obs_fit"`` and ``"ifs_rad"``), and the coupled
  4-layer marine sea-fog regime classifier.
* ``aerosol``: 3-bin sea-salt emissions (``"gong"``, ``"grythe2014"``,
  ``"albert2016"``), 3-bin dust emission potential, 11-species CAMS 550 nm
  hygroscopic optical properties (``AER_RAD``), and 532 nm molecular/aerosol
  lidar backscatter and two-way attenuated signals (``AER_LIDSIM``).
* ``convection``: CAPE/CIN (``CUANCAPE2``), convective environment
  initialization (``CUININ``), cloud base & plume triggering (``CUBASEN``),
  EDMF boundary-layer coupling (``VDFHGHTN``), entraining updraft ascent
  (``CUASCN``), convective rain/radiation cloud diagnostics (``CUCCDIA``),
  8-mode lightning flash density (``CULIGHT``), and 3D/2D lightning NO
  emissions (``CULINOX``).
* ``gravity_wave``: subgrid-scale orographic (SSO) setup (``GWSETUP``),
  vertical stress profile (``GWPROFIL``), and drag/blocking tendencies
  (``GWDRAG``), plus operational 32-bin (``GWDRAG_WMS``) and simplified 20-bin
  (``GWDRAG_WMSS``) spectral non-orographic gravity-wave drag.
* ``eddy_diffusivity``: CY50R1 low-level turbulence EDR (``FPEDRD_LL``) and
  vertical eddy diffusivity with stability tropopause (``VDFEXCU`` /
  ``TROPLEV``).
* ``radiation_microphysics``: CY50R1 solar zenith angle cosine (``COS_SZA``),
  liquid/ice effective radii, and aerosol-cloud CDNC activation (``AER_CLD`` /
  ``AER_CLCLD``).
* ``surface_blending``: CY50R1 linear-in-geopotential height wind
  interpolation (``VDFVINT``) and blending-height wind speed with optional
  ocean currents (``VDFFBLEND``).
* ``supersat``: CY50R1 Koop/mixed-phase supersaturation check
  (``CLOUD_SUPERSATCHECK``), column supersaturation tendency update
  (``SUPSAT``), and prognostic cloud saturation adjustment (``CLOUD_SATADJ``).
* ``land_surface``: CY50R1 stateless land-surface diagnostics covering skin
  conductivity, canopy resistance, surface energy balance, evaporation
  partition, kinematic fluxes, urban canyon albedo, and surface wind gusts.
* ``aerosol_deposition``: CY50R1 ``EQSAM4clim`` aerosol thermodynamics
  (``diagnose_eqsam4clim``, ``diagnose_eqsam4clim_ifs``) plus dry deposition
  resistance, gas/aerosol deposition velocities, and gravitational settling.
* ``cloud_optics``: CY50R1 ``ACRANEB`` and ``ACRANEB2`` shortwave/longwave
  cloud optical properties (``diagnose_ac_cloud_model``,
  ``diagnose_ac_cloud_model2``).
* ``mcica``: CY50R1 McICA stochastic cloud generator and ``XCW`` lookup table
  (``diagnose_mcica_clouds``, ``diagnose_mcica_generator``,
  ``tabulate_mcica_xcw``).
* ``meteofrance_diag``: Météo-France hydrometeor visibility
  (``diagnose_hydrometeor_visibility``) and precipitation-type accumulation
  diagnostics (``DPRECIPS_XFU`` / ``diagnose_dprecips_xfu``).
* ``turbulence_edr``: CY50R1 upper-level clear-air and mountain-wave turbulence
  EDR (``DIAG_TURB`` 2024 climatology, ``diagnose_upper_level_edr``) and
  3-layer ``SUEDRD`` / ``TYPES_FPCAT`` CAT-to-EDR calibration
  (``diagnose_multilayer_edr``).

In addition, ``fullpos.physics`` re-exports :class:`ThermodynamicConstants` and
the CY49R1 ``arpifs/adiab`` hybrid-level adiabatic dynamics diagnostics
(:func:`diagnose_gphpre_extended`, :func:`diagnose_gpgrxyb`,
:func:`diagnose_gpgrgeo`, :func:`diagnose_gpgrp`,
:func:`diagnose_geopotential_gradient`,
:func:`diagnose_pressure_gradient_force`, :func:`diagnose_gpcty`,
:func:`diagnose_gppwc`, :func:`diagnose_gptco3`,
:class:`HybridDynamicsConstants`, and
:class:`StreamingColumnTracerAccumulator`); see :doc:`vertical` for full usage.

Precision, Runtime Constants, ResourceBudget & Streaming
--------------------------------------------------------

Dual ``f32`` / ``f64`` Inputs with ``f64`` Internal Math
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Every diagnostic in ``fullpos.physics`` accepts native ``float32`` and
``float64`` NumPy arrays, ``xarray.DataArray`` objects, or Dask-backed arrays.
Inputs determine the output floating-point precision (promoting mixed inputs to
``float64``), while inner thermodynamic, iterative, and optical calculations run
in ``f64`` for numerical stability. Discrete code, mask, and level-index
outputs preserve compact integer/boolean dtypes (``uint8``, ``uint32``,
``bool``).

Runtime-Configurable Domain Constants
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

All physical parameterizations accept immutable, picklable, validated constant
bundles (or plain ``dict`` override mappings) via keyword arguments such as
``constants=``, ``moist_constants=``, ``surface_constants=``,
``pbl_constants=``, ``cloud_fog_constants=``, ``aerosol_constants=``,
``conv_constants=``, and ``gwd_constants=``:

* :class:`~fullpos.physics.ThermodynamicConstants`: core dry/moist gas
  constants, gravity, latent heat, and reference pressures (``rd``, ``rv``,
  ``retv``, ``g``, ``cp_dry``, ``cp_vapor``, ``c_liquid``, ``lv``, ``t_ref``,
  ``top_pressure``, ``standard_surface_pressure``).
* :class:`~fullpos.physics.MoistThermoConstants`: Goff–Gratch / Tetens
  saturation parameters and mixed liquid–ice bounds (``r3les``, ``r3ies``,
  ``r4les``, ``r4ies``, ``rtice_offset``, ``rticecu_offset``, ``zqmax``,
  ``rlpal1``, ``rlpal2``).
* :class:`~fullpos.physics.SurfaceLayerConstants`: von Kármán, Charnock,
  viscous roughness coefficients, ``VEXCS``/``SPPCFL`` stability parameters, and
  ``VOSKIN`` ocean skin coefficients (``kappa``, ``charnock``, ``pbl_height_m``,
  ``ocean_rho_w``, ``ocean_cp_w``, etc.).
* :class:`~fullpos.physics.PblConstants`: critical Richardson number, EIS
  parameters, TOFD parameters, radar ducting refractivity constants, and
  ``DIAG_TURB`` EDR constants (``ri_crit``, ``eis_sc_threshold_k``,
  ``eis_p_mid_pa``, ``tofd_alpha``, ``duct_c1``, ``edr_c1``, etc.).
* :class:`~fullpos.physics.CloudFogConstants` and
  :class:`~fullpos.physics.VisibilityThresholds`: cloud overlap decorrelation,
  ``DIAG_CLOUDS`` thresholds, ``RADVIS`` ``"obs_fit"`` / ``"ifs_rad"`` optical
  parameters, and 4-layer marine sea-fog thresholds (``dense_fog_vis_m``,
  ``fog_vis_m``, ``mist_vis_m``, ``fog_ql_min_kg_kg``, ``fog_cc_min``,
  ``fog_top_max_z_m``, ``fog_rh_min``, ``fog_t_td_max_k``,
  ``fog_sst_inversion_k``, ``lifted_stratus_max_base_m``).
  :class:`VisibilityThresholds` can be passed directly to
  ``cloud_fog_constants=`` or converted via ``.to_cloud_fog_constants()``.
* :class:`~fullpos.physics.AerosolConstants` and
  :class:`~fullpos.physics.CamsHygroscopicExtinction`: sea-salt and dust
  emission scalings, 5-group CAMS optical scaling factors, and the 11-species
  hygroscopic mass extinction model (with
  ``CamsHygroscopicExtinction.cams_tropospheric_mix(...)`` and
  ``.extinction_coeff(rh, mass_conc)``).
* :class:`~fullpos.physics.ConvectionConstants`,
  :class:`~fullpos.physics.ConvectionDiagConfig`, and
  :class:`~fullpos.physics.NjktLevels`: full CY49R1 ``SUCUMF``/``EDMF``/
  ``CULIGHT``/``CULINOX`` tunables, simplified ``ConvectionDiagConfig``
  (``.to_convection_constants()``), and 0-based pressure level bounds
  computed from a reference profile via
  :func:`~fullpos.physics.compute_njkt_from_pressure`.
* :class:`~fullpos.physics.GravityWaveConstants`,
  :class:`~fullpos.physics.GravityWaveConfig`, and
  :class:`~fullpos.physics.GwdLevels`: full CY49R1 ``SUGWD``/``SUGWWMS``
  parameters, simplified ``GravityWaveConfig`` (``.to_gwd_constants()``), and
  0-based GWD level bounds computed via
  :func:`~fullpos.physics.compute_gwd_levels_from_pressure`.
* Additional CY49R1/CY50R1 configuration and domain-constant bundles:
  :class:`~fullpos.physics.MoninObukhovFluxConfig`,
  :class:`~fullpos.physics.MoninObukhovProfileConfig`,
  :class:`~fullpos.physics.OceanSkinConfig`,
  :class:`~fullpos.physics.PblHeightConfig`,
  :class:`~fullpos.physics.IcingConstants`,
  :class:`~fullpos.physics.LowLevelEdrConfig`,
  :class:`~fullpos.physics.EddyDiffusivityConstants`,
  :class:`~fullpos.physics.SolarZenithConstants`,
  :class:`~fullpos.physics.LiquidEffectiveRadiusConstants`,
  :class:`~fullpos.physics.IceEffectiveRadiusConstants`,
  :class:`~fullpos.physics.CdncActivationConstants`,
  :class:`~fullpos.physics.SurfaceBlendingConstants`,
  :class:`~fullpos.physics.CloudSatAdjConstants`,
  :class:`~fullpos.physics.LandSurfaceConstants`,
  :class:`~fullpos.physics.Eqsam4ClimConstants`,
  :class:`~fullpos.physics.DryDepositionConstants`,
  :class:`~fullpos.physics.AcranebCloudOpticsConstants`,
  :class:`~fullpos.physics.Acraneb2CloudOpticsConstants`,
  :class:`~fullpos.physics.McicaConstants`,
  :class:`~fullpos.physics.MeteoFranceVisibilityConstants`,
  :class:`~fullpos.physics.MeteoFrancePrecipConstants`,
  :class:`~fullpos.physics.UpperLevelEdrConstants`, and
  :class:`~fullpos.physics.MultiLayerEdrConstants`.

Every constant class exposes ``.from_mapping(...)``, ``.replace(**kwargs)``,
``.to_dict()``, ``.overrides()``, and ``.is_default``. Non-default overrides
passed into ``xarray`` diagnostics are automatically recorded in the output
``attrs["history"]`` provenance string.

.. code-block:: python

   from fullpos.physics import CloudFogConstants, VisibilityThresholds, diagnose_visibility

   # Convenience threshold bundle or full CloudFogConstants overrides
   vis_thresh = VisibilityThresholds(dense_fog_m=150.0, fog_m=900.0, mist_m=5000.0)
   cf_const = CloudFogConstants(fog_vis_m=900.0, fog_rh_min=0.96, lifted_stratus_max_base_m=600.0)
   cf_alt = cf_const.replace(rdecorr_cf_km=2.5)

   out = diagnose_visibility(p, t, ql, qi, qr, qs, cloud_fog_constants=vis_thresh)

``ResourceBudget``, Dask Lazy Execution & ``O(ncol)`` Streaming Accumulators
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``fullpos.physics`` integrates directly with the active
:class:`~fullpos.ResourceBudget` planner, ``scoped_threads``, Dask lazy arrays,
and ``O(ncol)`` vertical streaming accumulators:

* **Pointwise diagnostics** (``diagnose_satur``, ``diagnose_cuadjtq``,
  ``diagnose_wet_bulb_temperature``, ``diagnose_lcl``,
  ``clip_supersaturation``, ``diagnose_monin_obukhov_from_fluxes``,
  ``diagnose_monin_obukhov_from_profile``, ``diagnose_sea_roughness``,
  ``diagnose_screen_level``, ``diagnose_ocean_skin_temperature``,
  ``diagnose_eis``, ``diagnose_convective_velocity_scale``,
  ``diagnose_precip_type``, ``diagnose_visibility``,
  ``diagnose_visibility_with_aerosol_model``, ``diagnose_sea_salt_emission``,
  ``diagnose_dust_emission_potential``, ``cell_area_km2``) run via
  :func:`~fullpos.physics.run_pointwise_slabbed`, slicing leading dimensions
  under ``ResourceBudget`` or mapping lazily over Dask blocks via
  ``dask.array.map_blocks`` with zero upfront ``.compute()``.
* **``O(ncol)`` single-pass vertical streaming diagnostics** run via
  :func:`~fullpos.physics.run_column_streamed`, maintaining only ``O(ncol)``
  per-column state in Rust without loading full 3D columns into a single slab
  when ``chunks=`` or ``ResourceBudget(max_mem=...)`` triggers streaming. The
  native streaming accumulators in ``fullpos._fullpos_rs`` are:

  * ``StreamingCloudCoverAccumulator`` (top-down, drives ``diagnose_cloud_cover``)
  * ``StreamingCloudBaseLevelsAccumulator`` (bottom-up, drives ``diagnose_cloud_base_and_levels``)
  * ``StreamingSeaFogAccumulator`` (bottom-up, drives ``diagnose_sea_fog``)
  * ``StreamingPblHeightAccumulator`` (bottom-up, drives ``diagnose_pbl_height``)
  * ``StreamingInversionAccumulator`` (bottom-up, drives ``diagnose_inversion_strength``)
  * ``StreamingDuctingAccumulator`` (bottom-up, drives ``diagnose_refractivity_ducting(..., return_refractivity=False)``)
  * ``StreamingLightningAccumulator`` (bottom-up, drives ``diagnose_lightning`` on eager inputs)
  * :class:`~fullpos.physics.StreamingColumnTracerAccumulator` (top-down, drives ``diagnose_gpcty``, ``diagnose_gppwc``, ``diagnose_gptco3``)

* **Spatial-slabbed & Dask column batch diagnostics** (``diagnose_aerosol_optics_550nm``,
  ``diagnose_aerosol_lidar_532nm``, ``diagnose_cape_cin``, ``diagnose_edmf_pbl``,
  ``diagnose_convective_*``, ``diagnose_lightning_nox``, ``diagnose_lightning_and_nox``,
  ``diagnose_sso_*``, ``diagnose_spectral_gwd*``, and 3D-output PBL diagnostics)
  keep the vertical axis contiguous per horizontal slab under ``ResourceBudget``
  and preserve lazy Dask graphs across spatial chunks.

.. code-block:: python

   from fullpos import resource_budget
   from fullpos.physics import diagnose_sea_fog

   # Bound working-set memory and Rayon threads with ResourceBudget
   with resource_budget(max_mem="2 GiB", clamp_low_ram=True):
       fog = diagnose_sea_fog(
           t, q, p, geom, ql, qi, qr, qs, cc,
           p_half=p_half, sst=sst, eis=eis,
           chunks=16, auto_stream=True, num_threads=8,
       )

   # Or via the .fp xarray accessor (supports Dask lazy DataArrays & Datasets)
   fog_da = ds.fp.diagnose_sea_fog(p_half="p_half", max_mem="2 GiB", chunks=16)

Submodule Overview
------------------

``moist_thermo`` (Moist Thermodynamics)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* :func:`~fullpos.physics.diagnose_satur`: OpenIFS CY49R1 ``SATUR`` saturation
  specific humidity ``qsat`` [kg kg-1] with ``flag="cloud" | "convection"``
  (or ``2`` / ``1``) and ``linear_mixed=False | True``.
* :func:`~fullpos.physics.diagnose_cuadjtq`: OpenIFS CY49R1 ``CUADJTQ``
  iterative saturation adjustment returning ``(t_adj, q_adj)`` across modes
  ``0..6`` (``"env_init"``, ``"updraft"``, ``"downdraft"``, ``"convective"``,
  ``"moist_masked"``, ``"moist"``, ``"updraft_water"``).
* :func:`~fullpos.physics.diagnose_wet_bulb_temperature`: isobaric wet-bulb
  temperature ``tw`` [K] consistent with ``CUADJTQ``.
* :func:`~fullpos.physics.diagnose_lcl`: Lifting Condensation Level pressure
  and temperature ``(p_lcl, t_lcl)``.
* :func:`~fullpos.physics.clip_supersaturation`: clips specific humidity to
  ``[0, qsat(p, T)]`` using ``SATUR``.

``surface_layer`` (Monin–Obukhov, Screen Level & Ocean Skin)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* :func:`~fullpos.physics.diagnose_monin_obukhov_from_fluxes`: ``VUPDZ0``
  Monin–Obukhov scales and sea roughness from surface turbulent fluxes
  (``flux_sign="ecmwf_downward" | "upward_positive"``), returning
  ``u_star``, ``w_star``, ``buoyancy_flux``, ``obukhov_length``, ``zeta``,
  ``rho``, ``z0m``, ``z0h``, ``z0q``.
* :func:`~fullpos.physics.diagnose_monin_obukhov_from_profile`: ``VEXCS``
  profile iteration returning ``u_star``, ``w_star``, ``obukhov_length``,
  ``zeta``, ``cd``, ``ch``, ``cq``, ``cfm``, ``cfh``, ``cfq``, ``kh``,
  ``kc``, ``psi_m``, ``psi_h``.
* :func:`~fullpos.physics.diagnose_sea_roughness`: Charnock ocean roughness
  ``(z0m, z0h, z0q)`` [m] from ``u_star``.
* :func:`~fullpos.physics.diagnose_screen_level`: ``SPPCFL`` 10 m winds
  (``u10``, ``v10``, ``u10n``, ``v10n``, ``u_star``) and 2 m thermodynamics
  (``t2m``, ``d2m``, ``q2m``).
* :func:`~fullpos.physics.diagnose_ocean_skin_temperature`: ``VOSKIN`` ocean
  cool-skin and warm-layer skin temperature (``t_skin``, ``delta_cool``,
  ``delta_warm``, ``u_star_air``) with optional Stokes-drift Langmuir mixing.

``pbl`` (Boundary Layer, Inversion, Turbulence & Ducting)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* :func:`~fullpos.physics.diagnose_pbl_height`: ``VDFDPBL`` bulk-Richardson
  PBL height ``blh`` [m] (and ``w_star`` / ``khvfl`` when ``khfl`` and
  ``kqfl`` are supplied).
* :func:`~fullpos.physics.diagnose_eis`: 2D ``VDFEIS`` Wood & Bretherton (2006)
  Estimated Inversion Strength returning ``eis``, ``lts``, ``lcl_m``,
  ``gamma_m_850``, and boolean ``is_stratocumulus``.
* :func:`~fullpos.physics.diagnose_inversion_strength`: 3D ``VDFEIS`` plus
  marine BL inversion geometry (``inversion_base_m``, ``inversion_top_m``,
  ``inversion_strength_k``).
* :func:`~fullpos.physics.diagnose_convective_velocity_scale` and
  :func:`~fullpos.physics.diagnose_layer_richardson`: ``VDFHGHTN`` surface
  kinematic virtual heat flux ``khvfl``, ``w_star``, and layer Richardson
  number ``pri``.
* :func:`~fullpos.physics.diagnose_turbulence_edr` and
  :func:`~fullpos.physics.diagnose_cat_ellrod`: ``DIAG_TURB`` clear-air &
  mountain-wave eddy dissipation rate (``edr_cat``, ``edr_mwt``) and Ellrod-1
  / 3D frontogenesis indices (``shear``, ``deformation``, ``ellrod1``,
  ``edr_ellrod``, and optional ``f3d``).
* :func:`~fullpos.physics.diagnose_refractivity_ducting`: ``DUCTDIA`` radar
  ducting metrics (``dndz_min``, ``dndz_avg``, ``duct_base_height``,
  ``trapping_base_height``, ``trapping_top_height``, plus optional 3D
  ``refractivity`` when ``return_refractivity=True``).
* :func:`~fullpos.physics.diagnose_tofd`: ``VDFTOFDC`` turbulent orographic
  form drag coefficient ``ptofdc`` [s-1].

``clouds_fog`` (Clouds, Precipitation Type, Visibility & Sea Fog)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* :func:`~fullpos.physics.diagnose_cloud_cover`: ``CLDPP`` total, high,
  medium, and low cloud cover (``tcc``, ``hcc``, ``mcc``, ``lcc``) across
  ``CLOUD_OVERLAP_SCHEMES`` (``"maximum_random"``, ``"maximum"``, ``"random"``,
  ``"generalized_exponential"``) and ``DECORR_LAT_MODES`` (``"constant"``,
  ``"linear_lat"``, ``"cosine_sq_lat"``).
* :func:`~fullpos.physics.diagnose_cloud_base_and_levels`: ``DIAG_CLOUDS``
  cloud base ``cbase_m``, 5-octa aviation ceiling ``ceiling_m``,
  ``zero_deg_level_m``, ``minus10_deg_level_m``, ``twetb_0c_level_m``, and
  ``twetb_1c_level_m``.
* :func:`~fullpos.physics.diagnose_precip_type`: ``DIAG_CLOUDS`` WMO table
  4.201 ``precip_type`` (``uint8``; ``PRECIP_TYPE_CODES``: ``0=none``,
  ``1=rain``, ``3=freezing_rain``, ``5=dry_snow``, ``6=wet_snow``,
  ``7=melting_snow_sleet``, ``8=ice_pellets``, ``12=freezing_drizzle``) and
  ``freezing_rain_flux``.
* :func:`~fullpos.physics.diagnose_icing`: OpenIFS CY50R1 ``FPICING``
  aviation icing index (``[0, 100]`` %) across three temperature-humidity
  classes with optional ``rh_in_percent=False | True`` (``LDFPRH100``) and
  configurable :class:`~fullpos.physics.IcingConstants` (``18`` parameters).
* :func:`~fullpos.physics.diagnose_visibility`,
  :func:`~fullpos.physics.diagnose_visibility_with_aerosol_model`, and
  :func:`~fullpos.physics.diagnose_sea_fog`: documented in the dedicated
  marine sea-fog and visibility section below.

``aerosol`` (Emissions, 550 nm Optics & 532 nm Lidar)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* :func:`~fullpos.physics.diagnose_sea_salt_emission`: 3-bin (``ss1``, ``ss2``,
  ``ss3``) marine sea-salt emission flux ``[kg m-2 s-1]`` across
  ``SEA_SALT_SCHEMES`` (``"gong"``, ``"grythe2014"``, ``"albert2016"``,
  ``"tactic"``, ``"tactic_nosst"``).
* :func:`~fullpos.physics.diagnose_dust_emission_potential`: 3-bin (``dd1``,
  ``dd2``, ``dd3``) dust saltation emission potential ``[kg m-2 s-1]`` across
  ``DUST_EMISSION_SCHEMES`` (``"cy49r1"``, ``"tactic"``).
* :func:`~fullpos.physics.diagnose_aerosol_optics_550nm`: ``AER_RAD`` 550 nm
  hygroscopic optical diagnostics across the 11 CAMS species
  (``AERO_SPECIES_NAMES``) and 12 RH lookup bins (``RRHTAB``), returning
  ``extinction_m1``, ``aod_550``, ``ssa_550``, ``asymmetry_550``, and
  column-integrated ``total_aod_550``.
* :func:`~fullpos.physics.diagnose_aerosol_lidar_532nm`: ``AER_LIDSIM`` 532 nm
  Rayleigh molecular backscatter (``backscatter_mol``), unattenuated aerosol
  backscatter (``backscatter_aer``), and two-way attenuated surface and
  satellite lidar signals (``attenuated_surface``, ``attenuated_satellite``).

``radiation_microphysics`` (Solar Geometry, Effective Radii & CDNC Activation)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* :func:`~fullpos.physics.diagnose_cos_sza` (CY50R1 ``COS_SZA``): solar zenith
  angle cosine and sunlit daytime mask configured by
  :class:`~fullpos.physics.SolarZenithConstants`.
* :func:`~fullpos.physics.diagnose_liquid_effective_radius`
  (``LIQUID_EFFECTIVE_RADIUS``) and
  :func:`~fullpos.physics.diagnose_ice_effective_radius`
  (``ICE_EFFECTIVE_RADIUS``): cloud liquid and ice effective radii [um] across
  ``LIQUID_EFFECTIVE_RADIUS_SCHEMES`` / ``ICE_EFFECTIVE_RADIUS_SCHEMES`` with
  :class:`~fullpos.physics.LiquidEffectiveRadiusConstants` and
  :class:`~fullpos.physics.IceEffectiveRadiusConstants`.
* :func:`~fullpos.physics.diagnose_cdnc_activation` (``AER_CLD``) and
  :func:`~fullpos.physics.diagnose_cdnc_activation_climatology` (``AER_CLCLD``):
  cloud droplet number concentration activation with configurable
  :class:`~fullpos.physics.CdncActivationConstants` and Tegen climatological
  aerosol inputs (``TEGEN_AEROSOL_TYPES``).

``surface_blending`` & ``supersat`` (Blending Winds & Cloud Saturation Adjustment)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* :func:`~fullpos.physics.diagnose_height_wind` (CY50R1 ``VDFVINT``) and
  :func:`~fullpos.physics.diagnose_blending_wind` (CY50R1 ``VDFFBLEND``):
  linear-in-geopotential wind interpolation and blending-height wind speed
  with optional ocean currents and
  :class:`~fullpos.physics.SurfaceBlendingConstants`.
* :func:`~fullpos.physics.diagnose_cloud_supersatcheck` (CY50R1 ``CLOUD_SUPERSATCHECK``),
  :func:`~fullpos.physics.diagnose_supsat` (CY50R1 ``SUPSAT``), and
  :func:`~fullpos.physics.diagnose_cloud_satadj` (CY50R1 ``CLOUD_SATADJ``):
  Koop/mixed-phase supersaturation removal across ``SUPERSAT_PHASE_PARTITIONS``
  and prognostic cloud saturation adjustment configured via
  :class:`~fullpos.physics.CloudSatAdjConstants`.

``convection`` (CAPE/CIN, EDMF, Plume Ascent & Lightning)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* :func:`~fullpos.physics.compute_njkt_from_pressure` and
  :func:`~fullpos.physics.cell_area_km2`: compute 0-based ``NjktLevels``
  convective level bounds and Gaussian grid-cell areas [km2].
* :func:`~fullpos.physics.diagnose_cape_cin`: ``CUANCAPE2`` parcel diagnostics
  returning ``cape_thetae``, ``mucape``, ``mlcape_50``, ``mlcape_100``,
  ``mucin``, ``mlcin_50``, ``mlcin_100``, and ``p_depl``.
* :func:`~fullpos.physics.diagnose_convective_env_init` (``CUININ``),
  :func:`~fullpos.physics.diagnose_convective_base` (``CUBASEN``),
  :func:`~fullpos.physics.diagnose_edmf_pbl` (``VDFHGHTN`` EDMF;
  ``PBL_TYPE_CODES``),
  :func:`~fullpos.physics.diagnose_convective_ascent` (``CUASCN``;
  ``CONVECTION_TYPE_CODES``),
  :func:`~fullpos.physics.diagnose_convective_cloud_diag` (``CUCCDIA``),
  :func:`~fullpos.physics.diagnose_convective_lfs` (CY50R1 ``CUDLFSN``),
  :func:`~fullpos.physics.diagnose_convective_downdraft` (CY50R1 ``CUDDRAFN``),
  and :func:`~fullpos.physics.diagnose_simplified_updraft` (CY50R1 ``CUPDRA``).
* :func:`~fullpos.physics.diagnose_lightning` (``CULIGHT`` across all 8
  ``LIGHTNING_MODES``), :func:`~fullpos.physics.diagnose_lightning_nox`
  (``CULINOX`` across ``LINOX_PROFILE_MODES`` ``"ott2010"`` and
  ``"tm5_cshape"``), and :func:`~fullpos.physics.diagnose_lightning_and_nox`.

``gravity_wave`` (Orographic SSO & Spectral Non-Orographic GWD)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* :func:`~fullpos.physics.compute_gwd_levels_from_pressure`: 0-based
  :class:`GwdLevels` from reference pressure (and optional ``pvah``, ``pvbh``).
* :func:`~fullpos.physics.diagnose_sso_setup` (``GWSETUP``),
  :func:`~fullpos.physics.diagnose_sso_profile` (``GWPROFIL``), and
  :func:`~fullpos.physics.diagnose_sso_drag` (``GWDRAG`` returning ``soteu``,
  ``sotev``, ``sobeta``, ``tau``, ``kkenvh``, ``kkcrith``, ``kcrit``, ``ldgwd``).
* :func:`~fullpos.physics.diagnose_spectral_gwd` (``GWDRAG_WMS``,
  ``SPECTRAL_BINS_OPERATIONAL = 32``) and
  :func:`~fullpos.physics.diagnose_spectral_gwd_simplified` (``GWDRAG_WMSS``,
  ``SPECTRAL_BINS_SIMPLIFIED = 20``), returning ``tenu``, ``tenv``,
  ``flux_u``, and ``flux_v``.

``eddy_diffusivity`` (CY50R1 Low-Level EDR & Stratospheric Eddy Diffusivity)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* :func:`~fullpos.physics.diagnose_low_level_edr`: OpenIFS CY50R1 ``FPEDRD_LL``
  low-level clear-air turbulence EDR (``EDRDC``) combining wind speed, TKE, and
  subgrid EDR below ``max_height_m`` (default ``3010.0 m``) when
  ``height_level_mode=True`` (``CDCONF='H'``), configurable via
  :class:`~fullpos.physics.LowLevelEdrConfig` (``SUEDRD`` defaults).
* :func:`~fullpos.physics.diagnose_eddy_diffusivity`: OpenIFS CY50R1
  ``VDFEXCU`` upper-level and PBL vertical eddy diffusivity returning ``km``,
  ``kh``, ``cfm``, ``cfh``, and 1-based ``k_trop`` (``TROPLEV`` stability
  tropopause), supporting ``NDIFF_STRATO = 0 | 1 | 2`` stratospheric short-tail
  blending above ``ptrop`` and optional ``truncate_ptrop_pa``
  (:class:`~fullpos.physics.EddyDiffusivityConstants`).

``land_surface`` (Stateless Land-Surface & Urban Canyon Diagnostics)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* :func:`~fullpos.physics.diagnose_surface_kinematic_fluxes`,
  :func:`~fullpos.physics.diagnose_skin_conductivity`,
  :func:`~fullpos.physics.diagnose_surface_energy_balance`,
  :func:`~fullpos.physics.diagnose_surface_canopy_resistance`,
  :func:`~fullpos.physics.diagnose_surface_evap_partition`,
  :func:`~fullpos.physics.diagnose_urban_canyon_albedo`, and
  :func:`~fullpos.physics.diagnose_surface_gust`, configurable via
  :class:`~fullpos.physics.LandSurfaceConstants`.

``aerosol_deposition`` (CY50R1 ``EQSAM4clim`` & Dry/Gravitational Deposition)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* :func:`~fullpos.physics.diagnose_eqsam4clim` and
  :func:`~fullpos.physics.diagnose_eqsam4clim_ifs`: thermodynamic equilibrium
  aerosol water uptake and partitioning with
  :class:`~fullpos.physics.Eqsam4ClimConstants`.
* :func:`~fullpos.physics.diagnose_aerosol_gravitational_settling`,
  :func:`~fullpos.physics.diagnose_aerosol_dry_deposition_velocity`,
  :func:`~fullpos.physics.diagnose_drydep_season_landuse`,
  :func:`~fullpos.physics.diagnose_drydep_laminar_resistance`,
  :func:`~fullpos.physics.diagnose_drydep_surface_resistance`, and
  :func:`~fullpos.physics.diagnose_gas_dry_deposition_velocity` across
  ``DRYDEP_SEASON_SCHEMES``, ``DRYDEP_LAMINAR_SCHEMES``,
  ``DRYDEP_SURF_SCHEMES``, ``GAS_DRYDEP_SCHEMES``, and
  ``AEROSOL_DRYDEP_SCHEMES``, configurable via
  :class:`~fullpos.physics.DryDepositionConstants`.

``cloud_optics``, ``mcica`` & ``meteofrance_diag`` (ACRANEB, McICA & Météo-France Diagnostics)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* :func:`~fullpos.physics.diagnose_ac_cloud_model` and
  :func:`~fullpos.physics.diagnose_ac_cloud_model2`: ``ACRANEB`` /
  ``ACRANEB2`` optical properties configured by
  :class:`~fullpos.physics.AcranebCloudOpticsConstants` and
  :class:`~fullpos.physics.Acraneb2CloudOpticsConstants`.
* :func:`~fullpos.physics.diagnose_mcica_clouds`,
  :func:`~fullpos.physics.diagnose_mcica_generator`, and
  :func:`~fullpos.physics.tabulate_mcica_xcw`: McICA subcolumn cloud generator
  configured by :class:`~fullpos.physics.McicaConstants`.
* :func:`~fullpos.physics.diagnose_hydrometeor_visibility` and
  :func:`~fullpos.physics.diagnose_dprecips_xfu` (``PRECIP_XFU_STATS``):
  Météo-France visibility and precipitation diagnostics configured by
  :class:`~fullpos.physics.MeteoFranceVisibilityConstants` and
  :class:`~fullpos.physics.MeteoFrancePrecipConstants`.

``turbulence_edr`` (CY50R1 Upper-Level ``DIAG_TURB`` & 3-Layer ``SUEDRD`` EDR)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* :func:`~fullpos.physics.diagnose_upper_level_edr`: CY50R1 ``DIAG_TURB``
  upper-level CAT and MWT eddy dissipation rate supporting Ko & Bechtold (2024)
  and Sharman (2017) climatology presets, TCo1279/TCo639 resolutions, Ellrod-1,
  3D frontogenesis MWT forcing, convective GWD shear enhancement, and severe-
  turbulence quantile scaling (:class:`~fullpos.physics.UpperLevelEdrConstants`).
* :func:`~fullpos.physics.diagnose_multilayer_edr`: 3-layer ``SUEDRD`` /
  ``TYPES_FPCAT`` CAT-to-EDR calibration across ``HIGH``/``MEDIUM``/``LOW``
  pressure bands with piecewise-linear boundary blending and ``FPEDRD_LL``
  low-layer parity (:class:`~fullpos.physics.MultiLayerEdrConstants`).

Marine Sea-Fog & Visibility Diagnostics Workflow
------------------------------------------------

``fullpos.physics`` combines CY49R1 ``RADVIS`` visibility, CAMS 11-species
hygroscopic extinction, ``VOSKIN`` ocean skin temperature, ``VEXCS``
Monin–Obukhov surface exchange, ``VDFEIS`` inversion strength, ``CLDPP`` cloud
cover, and ``AER_LIDSIM`` 532 nm lidar backscatter into a unified marine
boundary-layer sea-fog workflow.

Coupled 4-Layer Sea-Fog Model & Regime Codes
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:func:`~fullpos.physics.diagnose_sea_fog` streams bottom-up in ``O(ncol)``
memory via ``StreamingSeaFogAccumulator`` and evaluates four coupled layers:

1. **Surface visibility & condensate** (CY49R1 ``RADVIS``): ``vis_all_sfc``,
   ``vis_cld_sfc``, ``ql_sfc``, and ``cc_sfc``.
2. **Boundary-layer fog/stratus geometry & LWP** (from ``0`` up to
   ``fog_top_max_z_m = 2000.0 m``): ``fog_base_z_m``, ``fog_top_z_m``,
   ``fog_depth_m``, and ``fog_lwp_kg_m2``.
3. **Surface moisture coupling** (WMO liquid-water saturation ``FOEEWMO`` / ``LDWMORH``):
   ``rh_sfc`` and dewpoint depression ``t_td_sfc_k``.
4. **Air-sea thermal contrast & regime classification**:
   ``t_sfc_minus_sst_k`` (``T_sfc - SST``, ``NaN`` if ``sst`` is omitted or
   ``NaN``) and ``sea_fog_regime`` (``uint8``, ``SEA_FOG_REGIME_CODES``):

   * ``0`` (``"none"``): no fog or mist/haze.
   * ``1`` (``"mist_haze"``): ``vis_all_sfc < mist_vis_m`` (default ``10,000 m``)
     without surface fog or qualifying lifted stratus.
   * ``2`` (``"advection_cooling_sea_fog"``): surface fog (``vis_all_sfc <
     fog_vis_m``, default ``1000 m``, with cloud condensate or moist surface
     coupling) and ``T_sfc - SST >= fog_sst_inversion_k`` (default ``0.0 K``),
     or when ``sst`` is omitted or ``NaN``.
   * ``3`` (``"steam_evaporation_sea_fog"``): surface fog with cold air over
     warmer water (``T_sfc - SST < fog_sst_inversion_k``).
   * ``4`` (``"lifted_marine_stratus"``): no surface fog, but an elevated low
     cloud layer with ``fog_base_z_m <= lifted_stratus_max_base_m`` (default
     ``500 m``) and positive inversion stability (when ``eis`` is provided).

:func:`~fullpos.physics.diagnose_visibility` and
:func:`~fullpos.physics.diagnose_visibility_with_aerosol_model` return
``vis_all``, ``vis_aer``, ``vis_cld``, ``ext_hydrometeor``, ``ext_rayleigh``,
and ``vis_regime`` (``uint8``, ``VISIBILITY_REGIME_CODES``:
``0="clear"``, ``1="mist_haze"``, ``2="fog"``, ``3="dense_fog"``) under
``algorithm="obs_fit"`` or ``"ifs_rad"``.

Python & ``.fp`` Accessor Workflow Examples
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   import fullpos  # registers .fp xarray accessor
   from fullpos.physics import (
       CamsHygroscopicExtinction,
       VisibilityThresholds,
       diagnose_aerosol_lidar_532nm,
       diagnose_cloud_cover,
       diagnose_eis,
       diagnose_monin_obukhov_from_profile,
       diagnose_ocean_skin_temperature,
       diagnose_sea_fog,
       diagnose_visibility,
       diagnose_visibility_with_aerosol_model,
   )

   # 1) Ocean cool-skin / warm-layer temperature (VOSKIN) & BL EIS (VDFEIS)
   skin = diagnose_ocean_skin_temperature(
       ssr, slr, sshf, slhf, ewss, nsss, u_10, v_10, t_skin_prev, sst,
       dt_seconds=3600.0, cool_skin=True, warm_layer=True,
   )
   eis_out = diagnose_eis(t_sfc, q_sfc, p_sfc, t_700, p_700, geom_700)

   # 2) Monin-Obukhov surface exchange from lowest model level + skin SST (VEXCS)
   mo = diagnose_monin_obukhov_from_profile(
       u_low, v_low, t_low, q_low, p_low, geom_low,
       dse_low, dse_sfc, q_sat_sfc, z0m, z0h, z0q, buoyancy_flux,
       kitt=3,
   )

   # 3) Surface visibility with CAMS 11-species hygroscopic aerosol model (RADVIS)
   aerosol_mix = CamsHygroscopicExtinction.cams_tropospheric_mix(ss_rh80_flag=True)
   vis_thresh = VisibilityThresholds(dense_fog_m=200.0, fog_m=1000.0, mist_m=10000.0)
   vis_aer = diagnose_visibility_with_aerosol_model(
       p_sfc, t_sfc, ql_sfc, qi_sfc, qr_sfc, qs_sfc,
       rh_sfc, aer_mass_conc,
       algorithm="obs_fit",
       aerosol_model=aerosol_mix,
       cloud_fog_constants=vis_thresh,
   )

   # Direct visibility when aerosol extinction [m-1] is already known
   vis_direct = diagnose_visibility(
       p_sfc, t_sfc, ql_sfc, qi_sfc, qr_sfc, qs_sfc,
       aer_ext=aer_ext_sfc, algorithm="ifs_rad",
   )

   # 4) Coupled 4-layer marine sea-fog diagnosis (O(ncol) bottom-up streaming)
   sea_fog = diagnose_sea_fog(
       t, q, p, geom, ql, qi, qr, qs, cc,
       p_half=p_half,
       sst=skin["t_skin"],
       aer_ext_sfc=1.0 / vis_aer["vis_aer"],
       eis=eis_out["eis"],
       algorithm="obs_fit",
       chunks=16,
   )

   # 5) Companion cloud overlap (CLDPP) & 532 nm lidar backscatter (AER_LIDSIM)
   cld = diagnose_cloud_cover(
       p_half, cc, scheme="generalized_exponential",
       decorr_lat_mode="cosine_sq_lat", p_mid=p, t=t, lat_rad=lat_rad,
       chunks=16,
   )
   lidar = diagnose_aerosol_lidar_532nm(
       p, dp, dz, t, rh, species=cams_species_dict,
   )

The same workflow executes directly on an ``xarray.Dataset`` via the ``.fp``
accessor (preserving coordinates, CF attrs, and lazy Dask chunks):

.. code-block:: python

   skin_ds = ds.fp.diagnose_ocean_skin_temperature()
   eis_ds = ds.fp.diagnose_eis()
   fog_ds = ds.fp.diagnose_sea_fog(
       p_half="p_half",
       sst=skin_ds["t_skin"],
       eis=eis_ds["eis"],
       chunks=16,
   )
   cld_ds = ds.fp.diagnose_cloud_cover(scheme="maximum_random", chunks=16)
   lidar_ds = ds.fp.diagnose_aerosol_lidar_532nm()

Validation & OpenIFS CY49R1 / CY50R1 Parity Scope
-------------------------------------------------

It is important to distinguish directly compiled CY49R1/CY50R1 Fortran Golden
parity kernels from composite or extended diagnostics that reuse those verified
building blocks:

* **Compiled OpenIFS CY49R1 / CY50R1 Fortran Golden parity** (tested in
  ``f64`` at ``rtol=1e-11, atol=1e-12`` and in dual ``f32`` / chunked
  ``xarray`` modes; see :doc:`validation`):

  * ``moist_thermo``: ``SATUR`` (:func:`diagnose_satur`) and ``CUADJTQ``
    (:func:`diagnose_cuadjtq`).
  * ``surface_layer``: ``VEXCS`` (:func:`diagnose_monin_obukhov_from_profile`),
    ``VUPDZ0`` (:func:`diagnose_sea_roughness`,
    :func:`diagnose_monin_obukhov_from_fluxes`), ``SPPCFL``
    (:func:`diagnose_screen_level`), and ``VOSKIN``
    (:func:`diagnose_ocean_skin_temperature`).
  * ``pbl``: ``VDFDPBL`` (:func:`diagnose_pbl_height`), ``VDFEIS``
    (:func:`diagnose_eis`), ``VDFHGHTN`` (:func:`diagnose_layer_richardson`),
    ``DIAG_TURB`` (:func:`diagnose_turbulence_edr`), ``DUCTDIA``
    (:func:`diagnose_refractivity_ducting`), and ``VDFTOFDC``
    (:func:`diagnose_tofd`).
  * ``clouds_fog``: ``RADVIS`` (:func:`diagnose_visibility`), ``CLDPP`` +
    ``CLOUD_OVERLAP_DECORR_LEN`` (:func:`diagnose_cloud_cover`),
    ``DIAG_CLOUDS`` (:func:`diagnose_cloud_base_and_levels`,
    :func:`diagnose_precip_type`), and CY50R1 ``FPICING``
    (:func:`diagnose_icing`).
  * ``aerosol``: ``AER_SSALT`` / ``AER_SSALT_GRYTHE`` / ``AER_SSALT_ALBERT`` /
    CY50R1 ``AER_SSALT_TACTIC`` (:func:`diagnose_sea_salt_emission`),
    CY50R1 ``AER_DUST_TACTIC`` (:func:`diagnose_dust_emission_potential`), and
    ``AER_RAD`` (:func:`diagnose_aerosol_optics_550nm`).
  * ``radiation_microphysics``: CY50R1 ``COS_SZA`` (:func:`diagnose_cos_sza`),
    ``LIQUID_EFFECTIVE_RADIUS`` (:func:`diagnose_liquid_effective_radius`),
    ``ICE_EFFECTIVE_RADIUS`` (:func:`diagnose_ice_effective_radius`),
    ``AER_CLD`` (:func:`diagnose_cdnc_activation`), and ``AER_CLCLD``
    (:func:`diagnose_cdnc_activation_climatology`).
  * ``convection``: ``CUANCAPE2``, ``CUININ``, ``CUBASEN``, ``VDFHGHTN`` EDMF,
    ``CUASCN``, ``CUCCDIA``, CY50R1 ``CUDLFSN``, ``CUDDRAFN``, ``CUPDRA``,
    ``CULIGHT`` (all 8 modes), and ``CULINOX``.
  * ``gravity_wave``: ``SUGWD`` / ``GWSETUP``, ``GWPROFIL``, ``GWDRAG``,
    ``GWDRAG_WMS``, and ``GWDRAG_WMSS``.
  * ``eddy_diffusivity``: CY50R1 ``FPEDRD_LL``
    (:func:`diagnose_low_level_edr`) and ``VDFEXCU``
    (:func:`diagnose_eddy_diffusivity`).
  * ``surface_blending`` & ``supersat``: CY50R1 ``VDFVINT``
    (:func:`diagnose_height_wind`), ``VDFFBLEND``
    (:func:`diagnose_blending_wind`), ``CLOUD_SUPERSATCHECK``
    (:func:`diagnose_cloud_supersatcheck`), ``SUPSAT``
    (:func:`diagnose_supsat`), and ``CLOUD_SATADJ``
    (:func:`diagnose_cloud_satadj`).
  * ``land_surface`` & ``aerosol_deposition``: CY50R1 stateless land-surface
    diagnostics, ``EQSAM4clim``, and gas/aerosol dry deposition & settling
    (``openifs_cy50r1_land_surface_v1.json``,
    ``openifs_cy50r1_aerosol_deposition_v1.json``).
  * ``cloud_optics``, ``mcica`` & ``meteofrance_diag``: CY50R1 ``ACRANEB`` /
    ``ACRANEB2``, McICA generator, hydrometeor visibility, and ``DPRECIPS_XFU``
    (:func:`diagnose_ac_cloud_model`, :func:`diagnose_ac_cloud_model2`,
    :func:`diagnose_mcica_clouds`, :func:`diagnose_mcica_generator`,
    :func:`diagnose_hydrometeor_visibility`, :func:`diagnose_dprecips_xfu`).
  * ``turbulence_edr``: CY50R1 ``DIAG_TURB`` (2024 CAT/MWT EDR), ``SUEDRD``,
    and ``FPEDRD_LL`` (:func:`diagnose_upper_level_edr`,
    :func:`diagnose_multilayer_edr`).

* **Composite & extended diagnostics** (validated by Rust unit/streaming tests
  and Python API / Dask / ``xarray`` parity tests):
  :func:`diagnose_sea_fog` (4-layer marine sea-fog classifier built on
  CY49R1 ``RADVIS`` and ``SATUR``),
  :func:`diagnose_visibility_with_aerosol_model` (combines
  :class:`CamsHygroscopicExtinction` with CY49R1 ``RADVIS``),
  :func:`diagnose_aerosol_lidar_532nm`,
  :func:`diagnose_dust_emission_potential`,
  :func:`diagnose_wet_bulb_temperature`, :func:`diagnose_lcl`,
  :func:`clip_supersaturation`, :func:`diagnose_inversion_strength`,
  :func:`diagnose_convective_velocity_scale`, and
  :func:`diagnose_cat_ellrod`.
