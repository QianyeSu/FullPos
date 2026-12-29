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

   fullpos doctor
   python -m fullpos doctor
   fullpos doctor --json

Both commands exit with status ``0`` when the standalone Pure-Rust backend
(``fullpos._fullpos_rs``) passes its import and smoke-regrid checks.

Synthetic Gaussian Regrid
-------------------------

Build a synthetic global dataset on a regular ``F8`` Gaussian grid (16 × 32)
with :func:`fullpos.example_dataset` and spectrally regrid its temperature
field ``t`` to ``F16`` (32 × 64):

.. code-block:: python

   import numpy as np
   from fullpos import Regridder, example_dataset, regrid

   ds = example_dataset("F8")
   da = ds["t"]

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
   import fullpos
   from fullpos import example_dataset

   fullpos.register_xarray_accessor()

   da = example_dataset("F8")["t"]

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
