Getting Started (Quickstart)
============================

This guide walks through a complete first run immediately after
``pip install fullpos`` using only ``numpy``, ``xarray``, and ``fullpos``—no
external ERA5 files, GRIB2 datasets, or optional dependencies required.

Verify the Installation
-----------------------

Run the packaged CLI health check from any directory (no repository checkout
needed):

.. code-block:: bash

   python -m fullpos doctor
   fullpos doctor --json

Both commands exit with status ``0`` when the standalone Pure-Rust backend
(``fullpos._fullpos_rs``) passes its import and smoke-regrid checks.

Synthetic Gaussian Regrid
-------------------------

Build a synthetic global temperature field on a regular ``F8`` Gaussian grid
(16 × 32) and spectrally regrid it to ``F16`` (32 × 64):

.. code-block:: python

   import numpy as np
   import xarray as xr
   from fullpos import Regridder, grid_latitudes, grid_longitudes, regrid

   lats = grid_latitudes("F8")
   lons = grid_longitudes("F8")
   lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")
   t = 288.0 - 25.0 * np.sin(np.deg2rad(lat2d)) ** 2 + 2.0 * np.cos(np.deg2rad(lon2d))

   da = xr.DataArray(
       t.astype(np.float64),
       dims=("latitude", "longitude"),
       coords={"latitude": lats, "longitude": lons},
       name="t",
       attrs={"units": "K"},
   )

   out = regrid(da, source_grid="F8", target_grid="F16")
   regridder = Regridder("F8", "F16")
   out2 = regridder.regrid_data_array(da)

   assert out.shape == (32, 64)
   assert np.isfinite(out.values).all()
   assert np.allclose(out.values, out2.values)

Registering and Chaining the ``.fp`` xarray Accessor
----------------------------------------------------

Because ``import fullpos`` uses PEP 562 lazy imports and never eagerly imports
``xarray``, call :func:`fullpos.register_xarray_accessor` once before using the
``.fp`` accessor:

.. code-block:: python

   import numpy as np
   import xarray as xr
   import fullpos
   from fullpos import grid_latitudes, grid_longitudes

   fullpos.register_xarray_accessor()

   lats = grid_latitudes("F8")
   lons = grid_longitudes("F8")
   lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")
   t = 288.0 - 25.0 * np.sin(np.deg2rad(lat2d)) ** 2 + 2.0 * np.cos(np.deg2rad(lon2d))

   da = xr.DataArray(
       t.astype(np.float64),
       dims=("latitude", "longitude"),
       coords={"latitude": lats, "longitude": lons},
       name="t",
       attrs={"units": "K"},
   )

   filtered = (
       da.fp.regrid("F16", source_grid="F8")
       .fp.spectral_filter(7, grid="F16")
       .fp.shift_longitude("-180..180")
   )
   assert filtered.shape == (32, 64)
   assert np.isfinite(filtered.values).all()

Next Steps & Optional Workflows
-------------------------------

Once the core wheel quickstart passes, explore:

* :doc:`tutorials` — 14 end-to-end Jupyter notebooks under ``docs/notebooks/``
  covering grids, horizontal/conservative remapping, spectral harmonics,
  vertical coordinates, severe weather, ocean C-grid operators, and Zarr
  streaming (note: notebooks require optional plotting libraries and sample
  datasets).
* :doc:`xarray` — full ``.fp`` DataArray and Dataset accessor reference.
* :doc:`grib` — optional pure-Rust GRIB1/GRIB2 reading and writing with
  ``gribx>=0.5.0``.
* :doc:`horizontal`, :doc:`spectral`, :doc:`vertical`, :doc:`physics`, and
  :doc:`ocean` — domain reference guides.
