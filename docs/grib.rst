GRIB Interoperability (``gribx``)
=================================

``fullpos`` is strictly a pure-Rust numerical post-processing library operating
on ``xarray`` and NumPy objects, with zero GRIB codec or C-library
dependencies. For end-to-end pure-Rust GRIB1/GRIB2 reading and writing, pair
``fullpos`` with ``gribx>=0.4.0``.

Installation
------------

.. code-block:: bash

   pip install fullpos "gribx>=0.4.0"

End-to-End ``gribx`` + ``FullPos`` Workflow
-------------------------------------------

``gribx`` provides a lock-free, zero-``.idx`` xarray engine
(``engine="gribx"``) that automatically attaches standard grid attributes
(``GRIB_gridType``, ``GRIB_N``, ``GRIB_pl``, ``GRIB_numberOfPoints``). Optional
non-default GRIB keys (such as ``pv`` for hybrid-level vertical interpolation
or ``bitmapPresent`` / ``numberOfMissing`` for masked surface fields) can be
requested via ``backend_kwargs={"read_keys": [...]}``.

When ``fullpos`` regrids a field with ``keep_attrs=True``, it automatically
clears stale source-grid Section 3 bounds and geometry attributes and updates
them with the target grid's ``to_grib_attrs()`` metadata so ``gribx.to_grib``
encodes accurate target Section 3 headers out of the box:

.. code-block:: python

   import gribx
   import xarray as xr
   from fullpos import regrid

   # 1. Read GRIB1/GRIB2 without .idx sidecars
   #    Add "read_keys": ["pv"] when feeding hybrid model levels to vertical_interpolate()
   ds = xr.open_dataset(
       "input_o320.grib2",
       engine="gribx",
       backend_kwargs={
           "filter_by_keys": {"shortName": "t", "typeOfLevel": "hybrid"},
       },
   )

   # 2. Regrid with FullPos (source_grid inferred automatically from GRIB attrs)
   out = regrid(ds["t"].isel(time=0), target_grid="O480")

   # 3. Write template-free GRIB2 with pure-Rust packing (simple, complex, ccsds, jpeg, ieee)
   gribx.to_grib(out, "t_o480.grib2", packing="ccsds", bits_per_value=16)

Supported Grid Metadata Round-Trips
-----------------------------------

All ``fullpos`` target grid families emit clean ``gribx``-compatible metadata
via ``to_grib_attrs()`` and clear stale source-grid geometry attributes during
regridding:

* **Octahedral & classic reduced Gaussian** (``O*`` / ``N*``, ``reduced_gg``
  with ``GRIB_N`` and ``GRIB_pl``; stale source corners and row counts are
  stripped so ``gribx`` computes exact target bounds)
* **Full regular Gaussian** (``F*``, ``regular_gg``)
* **Regular latitude/longitude** (``LL*``, ``regular_ll``)
* **HEALPix** (``H*`` / ``HN*``, WMO GDT ``3.150`` ``healpix`` with
  ``GRIB_Nside`` and ``GRIB_orderingConvention``)
* **Regional map projections** (``ProjectedGrid`` for ``lambert``,
  ``mercator``, ``polar_stereographic``, and ``rotated_ll``; ``gribx>=0.4.0``
  derives Section 3 corner coordinates automatically from the 2D
  ``latitude``/``longitude`` coordinates)
* **Masked surface fields**: ``NaN`` entries produced by masked surface
  interpolation are natively encoded as GRIB bitmaps by ``gribx.to_grib``

Template Cloning & Metadata Overrides
-------------------------------------

If you need to preserve local sections or clone an existing GRIB1/GRIB2
template message, pass ``template=`` and ``key_overrides=`` directly to
``gribx.to_grib`` (or ``gribx.encode_grib2``):

.. code-block:: python

   gribx.to_grib(
       out,
       "t_o480_cloned.grib2",
       template="template_o480_t.grib2",
       key_overrides={"dataDate": 20250102, "dataTime": 600},
   )

Migrating from ``fullpos.to_grib``
----------------------------------

The legacy ``fullpos.to_grib`` helper and the ``fullpos[grib]`` optional extra
have been removed so ``fullpos`` stays purely numerical. Replace
``fullpos.to_grib(...)`` with ``gribx.to_grib(...)`` and switch xarray GRIB
reads to ``engine="gribx"``.
