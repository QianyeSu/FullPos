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

Importing :mod:`fullpos` automatically registers ``.fp`` whenever ``xarray`` is
imported (whether ``import xarray`` runs before or after ``import fullpos``),
while keeping pure-NumPy workflows free of eager ``xarray`` imports:

.. code-block:: python

   import fullpos
   import xarray as xr

   # ``.fp`` is already registered on xr.DataArray and xr.Dataset

If a third-party library has already registered ``.fp``, automatic registration
skips cleanly without error. To register under a custom attribute name or
explicitly override an existing attribute, call
:func:`~fullpos.register_xarray_accessor`:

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
   col_stream = q.fp.streaming_column_integral(hybrid_coefficients=(ak, bk), surface_pressure=sp, chunk_levels=16)
   bud_stream = ds.fp.streaming_budget(hybrid_coefficients=(ak, bk), surface_pressure=sp, chunk_levels=16)
   plan = ds.fp.plan_stream_regrid("O480", max_mem="auto")
   streamed = ds.fp.stream_regrid("O480")

OpenIFS CY49R1 physics, hybrid adiabatic dynamics, and global mass conservation
via ``DataArray.fp`` and ``Dataset.fp`` (Dataset methods auto-resolve standard
variable names when keyword overrides are omitted):

.. code-block:: python

   # fullpos.physics on DataArray & Dataset (.fp)
   fog_da = ds["t"].fp.diagnose_sea_fog(
       ds["q"], ds["p"], ds["geom"], ds["ql"], ds["qi"], ds["qr"], ds["qs"], ds["cc"],
       p_half=ds["p_half"], sst=ds["sst"], algorithm="obs_fit",
   )
   fog_ds = ds.fp.diagnose_sea_fog(p_half="p_half", sst="sst", algorithm="obs_fit")
   vis = ds["p"].fp.diagnose_visibility(
       ds["t"], ds["ql"], ds["qi"], ds["qr"], ds["qs"], algorithm="ifs_rad"
   )
   cape = ds["p"].fp.diagnose_cape_cin(ds["p_half"], ds["t"], ds["q"])
   cape_ds = ds.fp.diagnose_cape_cin()
   sso = ds["p_half"].fp.diagnose_sso_drag(
       ds["p"], ds["geom"], ds["t"], ds["u"], ds["v"],
       ds["phstd"], ds["pgamma"], ds["ptheta"], ds["psig"],
   )
   sso_ds = ds.fp.diagnose_sso_drag()

   # Hybrid-level adiabatic dynamics (GPCTY & GPGRP)
   cty_da = ds["u"].fp.diagnose_gpcty(
       ds["v"], ds["div"], ds["prel"], ds["prem"],
       hybrid_coefficients=(ak, bk), surface_pressure=ds["sp"],
   )
   cty_ds = ds.fp.diagnose_gpcty(hybrid_coefficients=(ak, bk))
   pgf_da = ds["t"].fp.diagnose_pressure_gradient_force(
       ds["tl"], ds["tm"], ds["prel"], ds["prem"], ds["orogl"], ds["orogm"],
       hybrid_coefficients=(ak, bk), surface_pressure=ds["sp"],
       specific_humidity=ds["q"], ql=ds["ql"], qm=ds["qm"],
   )
   pgf_ds = ds.fp.diagnose_pressure_gradient_force(hybrid_coefficients=(ak, bk))

   # GPMASSCOR global surface-pressure mass conservation
   mc_da = lnsp.fp.diagnose_gpmasscor(grid="O320", orog=orog, mass_target=98550.0, mode="weighted")
   mc_ds = sfc_ds.fp.diagnose_gpmasscor(grid="O320", orog="orog", mass_target=98550.0)

Accessor Methods Added for Streaming, Ocean/C-Grid & Parity
----------------------------------------------------------------

Both :class:`~fullpos.xarray_accessor.FullposDataArrayAccessor` and
:class:`~fullpos.xarray_accessor.FullposDatasetAccessor` default to dynamic
``chunk_size="auto"`` planning and forward ``chunks``, ``chunk_size``,
``auto_stream``, ``max_mem``, and ``num_threads`` consistently without dropping
``ResourceBudget`` or ``OperatorCostProfile`` constraints:

* **Prefix-free vertical calculus & circulation**: ``column_cumsum``,
  ``mass_streamfunction``, and ``vertical_velocity`` (accepting
  ``constants=``).
* **Bounded-memory streaming, Zarr & planning**: ``streaming_column_integral``
  (``DataArray``), ``streaming_budget`` (``Dataset``), ``regrid_zarr``,
  ``plan_stream_regrid``, ``stream_regrid``, and ``plan_worker_pool``
  (auto-deriving ``total_levels`` and ``per_level_bytes`` from ``level_dim=``).
* **Ocean, Arakawa C-grid & 3D trajectories**: ``ocean_vertical_interpolate``,
  ``ocean_potential_density``, ``ocean_sigma_to_depth``, ``cgrid_divergence``,
  ``cgrid_vorticity``, ``cgrid_to_agrid``, ``agrid_to_cgrid``,
  ``regrid_staggered_vector``, ``interpolate_3d_points``, and
  ``sample_trajectories``.
* **OpenIFS CY49R1 physics (``fullpos.physics``)**: ``diagnose_satur``,
  ``diagnose_cuadjtq``, ``diagnose_wet_bulb_temperature``, ``diagnose_lcl``,
  ``clip_supersaturation``, ``diagnose_monin_obukhov_from_fluxes``,
  ``diagnose_monin_obukhov_from_profile``, ``diagnose_sea_roughness``,
  ``diagnose_screen_level``, ``diagnose_ocean_skin_temperature``,
  ``diagnose_pbl_height``, ``diagnose_eis``, ``diagnose_inversion_strength``,
  ``diagnose_convective_velocity_scale``, ``diagnose_layer_richardson``,
  ``diagnose_turbulence_edr``, ``diagnose_cat_ellrod``,
  ``diagnose_refractivity_ducting``, ``diagnose_tofd``,
  ``diagnose_cloud_cover``, ``diagnose_cloud_base_and_levels``,
  ``diagnose_precip_type``, ``diagnose_visibility``,
  ``diagnose_visibility_with_aerosol_model``, ``diagnose_sea_fog``,
  ``diagnose_sea_salt_emission``, ``diagnose_dust_emission_potential``,
  ``diagnose_aerosol_optics_550nm``, ``diagnose_aerosol_lidar_532nm``,
  ``diagnose_cape_cin``, ``diagnose_convective_env_init``,
  ``diagnose_convective_base``, ``diagnose_edmf_pbl``,
  ``diagnose_convective_ascent``, ``diagnose_convective_cloud_diag``,
  ``diagnose_lightning``, ``diagnose_lightning_nox``,
  ``diagnose_lightning_and_nox``, ``cell_area_km2``, ``diagnose_sso_setup``,
  ``diagnose_sso_profile``, ``diagnose_sso_drag``, ``diagnose_spectral_gwd``,
  and ``diagnose_spectral_gwd_simplified``.
* **CY49R1 hybrid dynamics & global mass correction**:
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
