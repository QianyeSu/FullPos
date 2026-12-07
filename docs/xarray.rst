Native xarray Accessor (``.fp``)
===============================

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

Coupled vector regridding, differential operators, and column diagnostics:

.. code-block:: python

   uv_regrid = wind_ds.fp.regrid_vector("F160", method="bilinear")
   df_dx, df_dy = t2m.fp.nabla_gradient()
   div = wind_ds.fp.nabla_divergence()
   tcwv = q.fp.diagnose_tcwv(pressure=p)
   ivt = moist_ds.fp.diagnose_ivt()
   plan = ds.fp.plan_stream_regrid("O480", max_mem="auto")
   streamed = ds.fp.stream_regrid("O480")

Accessor Reference
------------------

.. autoclass:: fullpos.xarray_accessor.FullposDataArrayAccessor
   :members:
   :undoc-members:

.. autoclass:: fullpos.xarray_accessor.FullposDatasetAccessor
   :members:
   :undoc-members:

.. autofunction:: fullpos.register_xarray_accessor
