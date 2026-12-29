Native xarray Accessor (``.fp``)
================================

Overview
--------

``fullpos.xarray_accessor`` registers native ``.fp`` accessors
(:class:`~fullpos.xarray_accessor.FullposDataArrayAccessor` and
:class:`~fullpos.xarray_accessor.FullposDatasetAccessor`) on
``xarray.DataArray`` and ``xarray.Dataset`` so workflows can be chained
fluently without breaking PEP 562 lazy startup.

Registration
------------

Importing :mod:`fullpos` alone does **not** import ``xarray`` or register
``.fp``. Enable ``.fp`` explicitly via
:func:`~fullpos.register_xarray_accessor` or by importing
``fullpos.xarray_accessor``:

.. code-block:: python

   import fullpos

   fullpos.register_xarray_accessor()  # idempotent, zero warnings
   # or: import fullpos.xarray_accessor

To register under a custom attribute name (or override an existing attribute):

.. code-block:: python

   fullpos.register_xarray_accessor("fpos")
   fullpos.register_xarray_accessor("custom_fp", force=True)

Fluent Chaining Examples
------------------------

Horizontal regridding and spectral truncation on a global ``DataArray``:

.. code-block:: python

   filtered = da.fp.regrid("F32").fp.spectral_filter(15)

Longitude convention shifting and regional bounding-box cropping:

.. code-block:: python

   regional = da.fp.shift_longitude("-180..180").fp.crop_area((60.0, -20.0, 20.0, 40.0))

Regridding and vertical interpolation on a ``Dataset``:

.. code-block:: python

   p_cons = (
       ds.fp.regrid("O480", method="conservative")
       .fp.remap_vertical(target_levels=[50000.0, 85000.0])
   )

   regridded = ds.fp.regrid("O480", method="conservative")
   p_ds = regridded.fp.vertical_interpolate(
       "pressure", levels=[50000.0, 85000.0], surface_pressure=regridded["sp"]
   )

Coupled vector regridding, differential operators, and column / circulation diagnostics:

.. code-block:: python

   uv_regrid = wind_ds.fp.regrid_vector("F160", method="bilinear")
   df_dx, df_dy = t2m.fp.nabla_gradient()
   div = wind_ds.fp.nabla_divergence()
   tcwv = q.fp.diagnose_tcwv(pressure=p)
   ivt = moist_ds.fp.diagnose_ivt()
   cumsum_q = q.fp.column_cumsum(pressure=p, direction="top_down")
   psi = v.fp.mass_streamfunction(grid="O320", target_pressures=[100000.0, 50000.0])
   omega = wind_ds.fp.vertical_velocity(grid="F480", ntrunc=639, pressure=p)

Bounded-memory streaming, worker-pool planning, and out-of-core Zarr regridding:

.. code-block:: python

   pool_plan = ds.fp.plan_worker_pool(task_count=16, level_dim="hybrid")
   col_stream = q.fp.streaming_column_integral(ak=ak, bk=bk, surface_pressure=sp, chunk_levels=16)
   bud_stream = ds.fp.streaming_budget(ak=ak, bk=bk, surface_pressure=sp, chunk_levels=16)
   plan = ds.fp.plan_stream_regrid("O480", max_mem="auto")
   streamed = ds.fp.stream_regrid("O480")

Core Vertical Diagnostics on ``.fp``
------------------------------------

Both ``DataArray.fp`` and ``Dataset.fp`` expose all 17 core vertical diagnostics
directly on ``.fp`` with signatures matching top-level ``fullpos.*`` functions
(including ``diagnose_cape_cin``, which delegates to top-level
:func:`fullpos.diagnose_cape_cin`):

.. code-block:: python

   # Severe-weather & thermodynamic post-processing chain on a Dataset
   mslp = ds.fp.regrid("F160").fp.diagnose_msl()
   rh = ds.fp.diagnose_relative_humidity()
   trop = ds.fp.diagnose_tropopause()
   srh = ds.fp.diagnose_srh()
   cape = ds.fp.diagnose_cape_cin(parcel="most_unstable")

   # Equivalent DataArray.fp calls matching top-level fullpos.* signatures
   mslp_da = sp.fp.diagnose_msl(orography_geopotential=z_sfc, temperature=t_ml)
   rh_da = t_ml.fp.diagnose_relative_humidity(q_ml, pressure=p_ml)
   trop_da = t_ml.fp.diagnose_tropopause(pressure=p_ml)
   srh_da = u_ml.fp.diagnose_srh(v_ml, orography_geopotential=z_sfc, pressure=p_ml, temperature=t_ml)
   cape_da = t_ml.fp.diagnose_cape_cin(q_ml, pressure=p_ml, parcel="most_unstable")

``DataArray.fp`` Receiver Conventions & ``Dataset.fp`` Auto-Resolution
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

On ``DataArray.fp``, the receiver ``self`` always binds to the first positional
input of the corresponding top-level ``fullpos`` function (or ``u`` for
:func:`~fullpos.diagnose_potential_vorticity`). On ``Dataset.fp``, standard
variable names (and hybrid coefficients from ``GRIB_pv`` / ``ak`` / ``bk``) are
auto-resolved when keyword overrides are omitted:

.. list-table:: Core Vertical Diagnostics on ``.fp``
   :header-rows: 1
   :widths: 30 22 48

   * - Method
     - ``DataArray.fp`` Receiver (``self``)
     - ``Dataset.fp`` Auto-Resolved Inputs
   * - ``diagnose_msl``
     - ``surface_pressure``
     - ``sp``/``ps``, ``z``/``orog``/``phis``, ``t`` (+ hybrid coeffs)
   * - ``diagnose_relative_humidity``
     - ``temperature`` (arg: ``specific_humidity``)
     - ``t``, ``q``, ``p`` or ``sp`` (+ hybrid coeffs)
   * - ``diagnose_tropopause``
     - ``temperature``
     - ``t``, ``p`` or ``sp`` (+ optional ``q``, ``z``, ``geopotential``, ``pv``, ``f``)
   * - ``diagnose_srh``
     - ``u`` (arg: ``v``)
     - ``u``, ``v``, ``z``/``orog``, ``p`` or ``sp``, ``t``, ``q``, ``geopotential``
   * - ``diagnose_geopotential``
     - ``temperature``
     - ``t``, ``sp``, ``z``/``orog`` (+ optional ``q``, hybrid coeffs; kw ``levels``)
   * - ``diagnose_potential_vorticity``
     - ``u`` (arg: ``v``)
     - ``u``, ``v``, ``t``, ``sp`` (+ optional ``f``, ``q``, hybrid coeffs)
   * - ``diagnose_freezing_level``
     - ``temperature``
     - ``t``, ``p`` or ``sp`` (+ optional ``height``, ``q``, ``z``/``orog``)
   * - ``diagnose_cloud_base``
     - ``cloud_cover``
     - ``cc``/``cl``, ``p`` or ``sp`` (+ optional ``height``, ``t``, ``q``, ``z``/``orog``)
   * - ``diagnose_precipitation_type``
     - ``temperature``
     - ``t``, ``p`` or ``sp`` (+ optional ``q``, ``t2m``/``t_sfc``, ``precip``/``tp``)
   * - ``diagnose_wind_gust``
     - ``u10`` (optional arg: ``v10``)
     - ``u10``/``u10m``, optional ``v10``/``v10m`` (+ optional PBL/upper-level fields)
   * - ``diagnose_seapre``
     - ``target_pressures``
     - ``target_pressures``/``p``/``plev`` (+ hybrid coeffs)
   * - ``diagnose_wet_bulb_potential_temperature``
     - ``temperature`` (arg: ``specific_humidity``)
     - ``t``, ``q``, ``p`` or ``sp`` (+ optional ``ql``, ``qi``)
   * - ``diagnose_vertical_velocity``
     - ``vertical_velocity`` (``omega`` / ``w``)
     - ``w``/``omega``/``vervel``, ``p`` or ``sp`` (+ optional ``t``, ``q``)
   * - ``diagnose_cape_cin``
     - ``temperature`` (arg: ``specific_humidity``)
     - ``t``, ``q``, ``p`` or ``sp`` (+ hybrid coeffs)
   * - ``diagnose_tcwv``
     - ``specific_humidity``
     - ``q``, ``p`` or ``sp`` (+ hybrid coeffs)
   * - ``diagnose_ivt``
     - ``specific_humidity`` (args: ``u``, ``v``)
     - ``q``, ``u``, ``v``, ``p`` or ``sp`` (+ hybrid coeffs)
   * - ``diagnose_column_energy``
     - ``temperature`` (optional arg: ``specific_humidity``)
     - ``t``, ``q``, ``u``, ``v``, ``p`` or ``sp`` (+ hybrid coeffs)

Domain Sub-Accessors (``.fp.physics`` and ``.fp.dynamics``)
-----------------------------------------------------------

Specialized OpenIFS CY49R1/CY50R1 physics parameterizations and hybrid
adiabatic dynamics / mass-correction routines live on lazy domain sub-accessors
so ``dir(da.fp)`` and ``dir(ds.fp)`` stay focused on core post-processing:

* **``.fp.physics``** (:class:`~fullpos._physics._accessor.FullposPhysicsDataArrayAccessor` /
  :class:`~fullpos._physics._accessor.FullposPhysicsDatasetAccessor`): All
  ``fullpos.physics`` routines (moist thermodynamics, surface layer, PBL,
  turbulence/EDR, clouds/fog/visibility, cloud optics/McICA, CAMS aerosols,
  ``CUANCAPE2`` convection/lightning, gravity-wave drag, radiation microphysics,
  ``diagnose_surface_gust``, and ``physics_capabilities``).
* **``.fp.dynamics``** (:class:`~fullpos._vertical._hybrid_dynamics_accessor.FullposDynamicsDataArrayAccessor` /
  :class:`~fullpos._vertical._hybrid_dynamics_accessor.FullposDynamicsDatasetAccessor`):
  CY49R1 ``adiab`` hybrid-level column dynamics (``diagnose_gphpre_extended``,
  ``diagnose_gpgrxyb``, ``diagnose_gpgrgeo``, ``diagnose_gpgrp``,
  ``diagnose_geopotential_gradient``, ``diagnose_pressure_gradient_force``,
  ``diagnose_gpcty``, ``diagnose_gppwc``, ``diagnose_gptco3``) and global
  spherical mass conservation (``solve_spherical_poisson``,
  ``spectral_flux_divergence``, ``diagnose_gpmasscor``).

Parallel diagnostic pairs are cleanly separated across namespaces:

* Core vertical diagnostics on ``.fp``: ``diagnose_cape_cin``,
  ``diagnose_precipitation_type``, ``diagnose_cloud_base``,
  ``diagnose_wind_gust``, ``diagnose_vertical_velocity`` (``PPVVEL``), and
  ``vertical_velocity`` (continuity).
* Physics variants on ``.fp.physics``: ``diagnose_cape_cin`` (``CUANCAPE2``),
  ``diagnose_precip_type``, ``diagnose_cloud_base_and_levels``, and
  ``diagnose_surface_gust`` (``SPPGUST``).

.. code-block:: python

   # fullpos.physics via .fp.physics (DataArray & Dataset)
   fog_da = ds["t"].fp.physics.diagnose_sea_fog(
       ds["q"], ds["p"], ds["geom"], ds["ql"], ds["qi"], ds["qr"], ds["qs"], ds["cc"],
       p_half=ds["p_half"], sst=ds["sst"], algorithm="obs_fit",
   )
   fog_ds = ds.fp.physics.diagnose_sea_fog(p_half="p_half", sst="sst", algorithm="obs_fit")
   vis = ds["p"].fp.physics.diagnose_visibility(
       ds["t"], ds["ql"], ds["qi"], ds["qr"], ds["qs"], algorithm="ifs_rad"
   )
   cape_cu = ds["p"].fp.physics.diagnose_cape_cin(ds["p_half"], ds["t"], ds["q"])
   cape_cu_ds = ds.fp.physics.diagnose_cape_cin()
   sso = ds["p_half"].fp.physics.diagnose_sso_drag(
       ds["p"], ds["geom"], ds["t"], ds["u"], ds["v"],
       ds["phstd"], ds["pgamma"], ds["ptheta"], ds["psig"],
   )
   sso_ds = ds.fp.physics.diagnose_sso_drag()

   # Hybrid-level adiabatic dynamics via .fp.dynamics (GPCTY & GPGRP)
   cty_da = ds["u"].fp.dynamics.diagnose_gpcty(
       ds["v"], ds["div"], ds["prel"], ds["prem"], ak=ak, bk=bk, surface_pressure=ds["sp"]
   )
   cty_ds = ds.fp.dynamics.diagnose_gpcty(ak=ak, bk=bk)
   pgf_da = ds["t"].fp.dynamics.diagnose_pressure_gradient_force(
       ds["tl"], ds["tm"], ds["prel"], ds["prem"], ds["orogl"], ds["orogm"],
       ak=ak, bk=bk, surface_pressure=ds["sp"], q=ds["q"], ql=ds["ql"], qm=ds["qm"],
   )
   pgf_ds = ds.fp.dynamics.diagnose_pressure_gradient_force(ak=ak, bk=bk)

   # GPMASSCOR global surface-pressure mass conservation via .fp.dynamics
   mc_da = lnsp.fp.dynamics.diagnose_gpmasscor(grid="O320", orog=orog, mass_target=98550.0, mode="weighted")
   mc_ds = sfc_ds.fp.dynamics.diagnose_gpmasscor(grid="O320", orog="orog", mass_target=98550.0)

.. note::

   **Deprecation transition**: Non-colliding physics and dynamics methods
   relocated to ``.fp.physics`` and ``.fp.dynamics`` remain temporarily
   callable on ``.fp`` via ``__getattr__`` forwarding shims that emit a
   ``DeprecationWarning`` naming the replacement sub-accessor (without
   cluttering ``dir(obj.fp)``). Legacy positional calls to
   ``p.fp.diagnose_cape_cin(p_h, t, q)`` raise a ``TypeError`` directing
   callers to ``.fp.physics.diagnose_cape_cin``.

Accessor Methods Added for Streaming, Ocean/C-Grid & Parity
----------------------------------------------------------------

Both :class:`~fullpos.xarray_accessor.FullposDataArrayAccessor` and
:class:`~fullpos.xarray_accessor.FullposDatasetAccessor` default to dynamic
``chunk_size="auto"`` planning and forward ``chunks``, ``chunk_size``,
``auto_stream``, ``max_mem``, ``clamp_low_ram``, and ``num_threads``
consistently without dropping ``ResourceBudget`` or ``OperatorCostProfile``
constraints:

* **Core vertical diagnostics (``.fp``)**: ``diagnose_msl``,
  ``diagnose_relative_humidity``, ``diagnose_tropopause``, ``diagnose_srh``,
  ``diagnose_geopotential``, ``diagnose_potential_vorticity``,
  ``diagnose_freezing_level``, ``diagnose_cloud_base``,
  ``diagnose_precipitation_type``, ``diagnose_wind_gust``, ``diagnose_seapre``,
  ``diagnose_wet_bulb_potential_temperature``, ``diagnose_vertical_velocity``,
  ``diagnose_cape_cin``, ``diagnose_tcwv``, ``diagnose_ivt``, and
  ``diagnose_column_energy``.
* **Prefix-free vertical calculus & circulation (``.fp``)**: ``column_cumsum``,
  ``mass_streamfunction``, and ``vertical_velocity`` (accepting
  ``constants=``).
* **Bounded-memory streaming, Zarr & planning (``.fp``)**: ``streaming_column_integral``
  (``DataArray``), ``streaming_budget`` (``Dataset``), ``regrid_zarr``,
  ``plan_stream_regrid``, ``stream_regrid``, and ``plan_worker_pool``
  (auto-deriving ``total_levels`` and ``per_level_bytes`` from ``level_dim=``).
* **Ocean, Arakawa C-grid & 3D trajectories (``.fp``)**: ``ocean_vertical_interpolate``,
  ``ocean_potential_density``, ``ocean_sigma_to_depth``, ``cgrid_divergence``,
  ``cgrid_vorticity``, ``cgrid_to_agrid``, ``agrid_to_cgrid``,
  ``regrid_staggered_vector``, ``interpolate_3d_points``, and
  ``sample_trajectories``.
* **OpenIFS CY49R1/CY50R1 physics (``.fp.physics``)**: ``physics_capabilities``,
  ``diagnose_satur``, ``diagnose_cuadjtq``, ``diagnose_wet_bulb_temperature``,
  ``diagnose_lcl``, ``clip_supersaturation``,
  ``diagnose_monin_obukhov_from_fluxes``,
  ``diagnose_monin_obukhov_from_profile``, ``diagnose_sea_roughness``,
  ``diagnose_screen_level``, ``diagnose_ocean_skin_temperature``,
  ``diagnose_pbl_height``, ``diagnose_eis``, ``diagnose_inversion_strength``,
  ``diagnose_convective_velocity_scale``, ``diagnose_layer_richardson``,
  ``diagnose_turbulence_edr``, ``diagnose_upper_level_edr``,
  ``diagnose_multilayer_edr``, ``diagnose_cat_ellrod``,
  ``diagnose_refractivity_ducting``, ``diagnose_tofd``,
  ``diagnose_cloud_cover``, ``diagnose_cloud_base_and_levels``,
  ``diagnose_precip_type``, ``diagnose_icing``, ``diagnose_visibility``,
  ``diagnose_visibility_with_aerosol_model``, ``diagnose_sea_fog``,
  ``diagnose_hydrometeor_visibility``, ``diagnose_dprecips_xfu``,
  ``diagnose_surface_gust``, ``diagnose_sea_salt_emission``,
  ``diagnose_dust_emission_potential``, ``diagnose_aerosol_optics_550nm``,
  ``diagnose_aerosol_lidar_532nm``, ``diagnose_cape_cin``,
  ``diagnose_convective_env_init``, ``diagnose_convective_base``,
  ``diagnose_edmf_pbl``, ``diagnose_convective_ascent``,
  ``diagnose_convective_cloud_diag``, ``diagnose_convective_lfs``,
  ``diagnose_convective_downdraft``, ``diagnose_simplified_updraft``,
  ``diagnose_lightning``, ``diagnose_lightning_nox``,
  ``diagnose_lightning_and_nox``, ``cell_area_km2``, ``diagnose_sso_setup``,
  ``diagnose_sso_profile``, ``diagnose_sso_drag``, ``diagnose_spectral_gwd``,
  ``diagnose_spectral_gwd_simplified``, ``diagnose_cos_sza``,
  ``diagnose_liquid_effective_radius``, ``diagnose_ice_effective_radius``,
  ``diagnose_cdnc_activation``, ``diagnose_cdnc_activation_climatology``,
  ``diagnose_ac_cloud_model``, ``diagnose_ac_cloud_model2``,
  ``diagnose_mcica_clouds``, ``diagnose_mcica_generator``, and
  ``tabulate_mcica_xcw``.
* **CY49R1 hybrid dynamics & global mass correction (``.fp.dynamics``)**:
  ``diagnose_gphpre_extended``, ``diagnose_gpgrxyb``, ``diagnose_gpgrgeo``,
  ``diagnose_gpgrp``, ``diagnose_geopotential_gradient``,
  ``diagnose_pressure_gradient_force``, ``diagnose_gpcty``, ``diagnose_gppwc``,
  ``diagnose_gptco3``, ``solve_spherical_poisson``, ``spectral_flux_divergence``,
  and ``diagnose_gpmasscor``.

Accessor Reference
------------------

.. autoclass:: fullpos.xarray_accessor.FullposDataArrayAccessor
   :members:
   :undoc-members:

.. autoclass:: fullpos.xarray_accessor.FullposDatasetAccessor
   :members:
   :undoc-members:

.. autofunction:: fullpos.register_xarray_accessor
