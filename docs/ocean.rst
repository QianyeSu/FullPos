Ocean Vertical Interpolation & Density Diagnostics
==================================================

Overview
--------

``fullpos.ocean`` provides Pure-Rust, column-tiled (``TILE = 256``,
Rayon-parallel, native ``float32`` / ``float64``, zero full-grid scratch
allocations) ocean vertical coordinate interpolation and seawater equation-of-state
diagnostics designed for ERA6 coupled ocean-atmosphere reanalysis readiness
(``NEMO``/``ORCA``, ``ORAS5``, ``GLORYS``, ``ROMS``, ``MOM6``, and ``CMIP6``).

Key capabilities:

* **Seawater potential density diagnostics** (:func:`~fullpos.ocean.ocean_potential_density`):

  * **TEOS-10** (``eos="teos10"``): Roquet et al. (2015) 75-term specific-volume
    polynomial ``rho(SA, CT, p)`` matching official GSW check values for
    ``rho``, ``sigma_0``, ``sigma_2``, and ``sigma_4`` to ``< 1e-11 kg m-3``.
  * **EOS-80** (``eos="eos80"``): UNESCO 1983 (Fofonoff & Millard 1983 /
    Millero & Poisson 1981) seawater density ``rho(S, T, p)``.
  * **Jackett & McDougall (1995)** (``eos="jm95"``): potential-temperature
    EOS-80 ``rho(S, theta_0, p_ref)``.

* **Depth (``z`` / ``z*``) and terrain-following (``sigma`` / ``s``) remapping**
  (:func:`~fullpos.ocean.ocean_vertical_interpolate`,
  :func:`~fullpos.ocean.ocean_sigma_to_depth`):

  * Piecewise ``linear`` and Fritsch–Carlson monotone cubic Hermite (``pchip``)
    interpolation along positive-downward or positive-upward depth columns with
    strict bathymetry / ``NaN`` masking and configurable
    ``extrapolate="nan" | "clamp"``.
  * **Conservative layer-thickness remapping** (``method="conservative"``) over
    cell interfaces ``[z_{k-1/2}, z_{k+1/2}]`` or NEMO partial bottom cells
    (``source_thickness=e3t``), conserving wet column heat/salt integrals
    ``sum(T_k * dz_k)`` to ``< 1e-13``.
  * On-the-fly ROMS/NEMO ``s``-coordinate support (``vtransform=1 | 2``)
    without allocating intermediate full-grid target depth arrays.

* **Isopycnal (``sigma_theta`` / ``sigma_0``, ``sigma_2``, ``sigma_4``) remapping**:

  * Remaps ocean tracers (``T``, ``S``, ``u``, ``v``, ``O2``, ...) and depth
    ``z`` directly onto target potential-density surfaces (with automatic
    density calculation when ``density`` is omitted).
  * Handles mixed-layer density inversions via
    ``inversion_mode="first_crossing" | "deepest_crossing" | "monotone_envelope"``,
    sea-surface outcropping, seafloor incropping, and strict bathymetry masks.

* **Zero-copy strided layout & xarray interoperability**:

  * Operates directly on arbitrary ``(..., level, ...)`` axis layouts without
    full-grid transposes, preserving 2D curvilinear ORCA ``latitude`` /
    ``longitude`` coordinates, CF-1.8 ``grid_mapping`` / CRS metadata, and
    CDO-style ``history``.

Usage Examples
--------------

Potential Density (TEOS-10 & EOS-80)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from fullpos import ocean_potential_density

   # TEOS-10 sigma_0 and sigma_2 [kg m-3] from Conservative Temperature & Absolute Salinity
   sigma0 = ocean_potential_density(ds["thetao"], ds["so"], p_ref=0.0, eos="teos10")
   sigma2 = ocean_potential_density(ds["thetao"], ds["so"], p_ref=2000.0, eos="teos10")

   # Full in-situ UNESCO 1983 EOS-80 density [kg m-3]
   rho_eos80 = ocean_potential_density(temp, sal, pressure=pres_dbar, eos="eos80", anomaly=False)

Depth, Conservative Thickness & Terrain-Following ``sigma``/``s`` Interpolation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from fullpos import ocean_vertical_interpolate

   # Monotone PCHIP depth remapping on an ORCA xarray.Dataset
   ds_z = ocean_vertical_interpolate(
       ds,
       target="depth",
       levels=[5.0, 20.0, 50.0, 100.0, 250.0, 500.0, 1000.0],
       method="pchip",
   )

   # Conservative layer-thickness remapping with NEMO partial bottom cells (e3t)
   ds_cons = ocean_vertical_interpolate(
       ds,
       target="depth",
       method="conservative",
       source_thickness=ds["e3t"],
       target_edges=[0.0, 50.0, 150.0, 400.0, 1000.0, 3000.0],
   )

   # On-the-fly depth -> ROMS Vtransform=2 stretched s-coordinates
   ds_s = ocean_vertical_interpolate(
       ds,
       target="sigma",
       levels=s_rho,
       bathymetry=bathy,
       ssh=zeta,
       cs=cs_r,
       hc=50.0,
       vtransform=2,
       method="pchip",
   )

Isopycnal Remapping with Mixed-Layer Inversion Control
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from fullpos import ocean_vertical_interpolate

   # Auto-compute TEOS-10 sigma_0 from (thetao, so) and remap tracers + depth onto isopycnals
   ds_iso = ocean_vertical_interpolate(
       ds,
       target="isopycnal",
       levels=[24.0, 24.5, 25.0, 25.5, 26.0, 26.5, 27.0, 27.5, 27.8],
       method="pchip",
       inversion_mode="monotone_envelope",
       include_depth=True,
   )

Verified ORCA-Scale Performance & Memory (``500,000 x 75L -> 50L``, 24-Core Linux HPC Node)
-------------------------------------------------------------------------------------------

All kernels operate directly in column tiles (``TILE = 256``) without
materializing full-grid transposes or intermediate depth arrays:

* ``ocean_potential_density`` (``500k x 75L``, 37.5M points):

  * TEOS-10 ``f64``: ``64.7 ms``, ``dHWM = 286.0 MiB`` (output ``286.1 MiB``, ``~0 MiB`` scratch).
  * TEOS-10 ``f32``: ``51.7 ms``, ``dHWM = 141.5 MiB`` (output ``143.1 MiB``).
  * EOS-80 ``f32``: ``27.0 ms`` (``~1.39 Gpts/s``), ``dHWM = 141.5 MiB``.

* ``ocean_vertical_interpolate`` (``500k x 75L -> 50L``, 20% land + variable seafloor):

  * Depth ``linear`` / ``pchip`` / ``conservative`` (``f64``, ``axis=-1``):
    ``38.8 ms`` / ``51.5 ms`` / ``52.3 ms``, ``dHWM <= 189.7 MiB`` (output ``190.7 MiB``).
  * Native ORCA level-first ``(75, 500k) -> (50, 500k)`` (``axis=0``, ``f64`` / ``f32``):
    ``46.5–57.3 ms`` / ``38.6–55.8 ms``, scratch overhead ``<= 5.4 MiB`` above output.
  * On-the-fly stretched ROMS ``target="sigma"`` ``pchip`` (``f64`` / ``f32``):
    ``54.9 ms`` / ``53.7 ms``, scratch overhead ``+5.0 MiB``.
  * Isopycnal ``pchip`` ``monotone_envelope`` (15% mixed-layer inversions, ``f64`` / ``f32``):
    ``56.7 ms`` / ``55.3 ms``; 1D ``deptht -> isopycnal`` ``f64``: ``58.7 ms`` (``+4.1 MiB`` scratch).

Streaming, ``ResourceBudget`` & ``.fp`` Accessor Support (``#99``, ``#101``)
-----------------------------------------------------------------------------

:func:`~fullpos.ocean_vertical_interpolate`, :func:`~fullpos.ocean_sigma_to_depth`,
:func:`~fullpos.ocean_potential_density`, and the Arakawa C-grid staggered operators
(:func:`~fullpos.agrid_to_cgrid`, :func:`~fullpos.cgrid_to_agrid`,
:func:`~fullpos.cgrid_vorticity`, :func:`~fullpos.cgrid_divergence`,
:func:`~fullpos.regrid_staggered_vector`) integrate with
:class:`~fullpos.StreamingOceanVerticalAccumulator`, active
:class:`~fullpos.ResourceBudget` / :class:`~fullpos.OperatorCostProfile` slabbing,
lazy Dask chunking, and the ``.fp`` xarray accessor.

