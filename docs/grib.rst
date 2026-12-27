GRIB Interoperability (``gribx``)
=================================

``fullpos`` is strictly a pure-Rust numerical post-processing library operating
on ``xarray`` and NumPy objects, with zero GRIB codec or C-library
dependencies. For end-to-end pure-Rust GRIB1/GRIB2 reading and writing, pair
``fullpos`` with ``gribx>=0.5.0``.

Installation
------------

.. code-block:: bash

   pip install fullpos "gribx>=0.5.0"

End-to-End ``gribx`` + ``FullPos`` Workflow
-------------------------------------------

``gribx`` provides a lock-free, zero-``.idx`` xarray engine
(``engine="gribx"``) that automatically attaches standard grid attributes
(``GRIB_gridType``, ``GRIB_N``, ``GRIB_pl``, ``GRIB_numberOfPoints``,
``GRIB_missingValue``). Optional non-default GRIB keys (such as ``pv`` for
hybrid-level vertical interpolation or ``bitmapPresent`` / ``numberOfMissing``
for masked surface fields) can be requested via
``backend_kwargs={"read_keys": [...]}``.

When ``fullpos`` horizontally regrids a field with ``keep_attrs=True``, it
automatically clears stale source-grid Section 3 bounds, geometry attributes,
and CF-1.8 ``grid_mapping``/CRS references (``grid_mapping``, ``crs_wkt``,
``spatial_ref``, and 0-D CRS coordinates) while updating the output with the
target grid's ``to_grib_attrs()`` metadata so ``gribx.to_grib`` and
``gribx.GribWriter`` encode accurate target Section 3 headers out of the box:

.. code-block:: python

   import gribx
   import xarray as xr
   from fullpos import regrid

   # 1. Read GRIB1/GRIB2 without .idx sidecars (plain or compressed .grib2.gz/.zst/.zip/.tar)
   #    Add "read_keys": ["pv"] when feeding hybrid model levels to vertical_interpolate()
   ds = xr.open_dataset(
       "input_o320.grib2",
       engine="gribx",
       backend_kwargs={
           "filter_by_keys": {"shortName": "t", "typeOfLevel": "hybrid"},
           "cf_grid_mapping": True,
       },
   )

   # 2. Regrid with FullPos (source_grid inferred automatically; stale source CRS cleared)
   out = regrid(ds["t"].isel(time=0), target_grid="O480")

   # 3. Write template-free GRIB2 with pure-Rust packing (simple, complex, ccsds, jpeg, ieee)
   gribx.to_grib(out, "t_o480.grib2", packing="ccsds", bits_per_value=16)

CF-1.8 ``grid_mapping`` & CRS Hygiene
-------------------------------------

``gribx>=0.5.0`` supports opt-in CF-1.8 ``grid_mapping`` / WKT2 CRS coordinate
injection via ``cf_grid_mapping=True``. ``fullpos`` keeps CRS metadata
consistent across every operation:

* **Horizontal regridding** (``regrid``, ``horizontal_interpolate``,
  ``conservative_interpolate``, ``healpix_interpolate``, ``knn_interpolate``,
  ``voronoi_interpolate``, ``fe_interpolate``, ``restructure_interpolate``, and
  ``masked_surface_interpolate``) automatically strips stale source
  ``grid_mapping``, ``crs_wkt``, and ``spatial_ref`` attributes and drops stale
  0-D source CRS coordinates while preserving non-horizontal scalar coordinates
  (``time``, ``step``, ``valid_time``, ``level``, ``number``, ``surface``) and
  non-grid GRIB metadata (``GRIB_shortName``, ``GRIB_missingValue``,
  ``GRIB_pv``). Re-reading the written GRIB2 output with
  ``cf_grid_mapping=True`` synthesizes the exact target CRS.
* **Same-grid operations** (``spectral_filter``, ``cesaro_summation_filter``,
  ``bandpass_spectral_filter``, and ``vertical_interpolate``) keep the
  horizontal grid unchanged and preserve valid horizontal CRS coordinates and
  ``grid_mapping`` attributes intact.

Supported Grid Metadata Round-Trips
-----------------------------------

All ``fullpos`` target grid families emit clean ``gribx``-compatible metadata
via ``to_grib_attrs()`` and clear stale source-grid geometry attributes during
regridding:

* **Octahedral & classic reduced Gaussian** (``O*`` / ``N*``, ``reduced_gg``
  with ``GRIB_N`` and ``GRIB_pl``; stale source corners and row counts are
  stripped so ``gribx`` computes exact target bounds)
* **Full regular Gaussian** (``F*``, ``regular_gg``)
* **Regular and irregular latitude/longitude** (``LL*`` ``regular_ll``, plus
  ``irregular_latlon_grid`` ``irregular_ll`` tensor-product meshes)
* **HEALPix** (``H*`` / ``HN*``, WMO GDT ``3.150`` ``healpix`` with
  ``GRIB_Nside`` and ``GRIB_orderingConvention``)
* **Regional map projections** (``ProjectedGrid`` across all 9 supported
  projections: ``lambert``, ``lambert_lam``, ``mercator``,
  ``polar_stereographic``, ``rotated_ll``, ``laea`` /
  ``lambert_azimuthal_equal_area``, ``transverse_mercator``, ``albers``, and
  ``space_view``; ``gribx>=0.5.0`` derives Section 3 corner coordinates
  automatically from the 2D ``latitude``/``longitude`` coordinates and
  synthesizes CF-1.8 WKT2 CRS on re-read)
* **13-template ``gribx`` ``grid_spec`` ingestion**: ``from_grid_spec`` and
  ``parse_grid`` ingest ``gribx.grid_spec(...)`` mappings directly across all
  supported GRIB2 grid definition templates without manual coordinate parsing
* **Masked surface fields**: ``NaN`` entries produced by masked surface
  interpolation are natively encoded as GRIB bitmaps by ``gribx.to_grib`` while
  preserving ``GRIB_missingValue`` parity

Streaming ``GribWriter`` & Multi-Message Template Cloning
---------------------------------------------------------

``gribx>=0.5.0`` adds a pure-Rust streaming ``gribx.GribWriter`` (supporting
atomic context-manager replacement, append mode, ``write_array``, and
Rayon-parallel ``write_batch``) alongside multi-message file-path ``template=``
cloning in both ``gribx.to_grib`` and ``gribx.GribWriter``:

.. code-block:: python

   # Multi-message file-path template cloning with key overrides
   gribx.to_grib(
       out,
       "t_o480_cloned.grib2",
       template="template_o480_t.grib2",
       key_overrides={"dataDate": 20250102, "dataTime": 600},
   )

   # Streaming atomic GRIB2 output across time steps or forecast chunks
   with gribx.GribWriter("t_o480_stream.grib2", packing="ccsds", bits_per_value=16) as writer:
       for step_idx in range(ds.sizes["time"]):
           slab = regrid(ds["t"].isel(time=step_idx), target_grid="O480")
           writer.write_array(slab)

Compressed Archives & ``GribCatalog`` Discovery
-----------------------------------------------

``gribx>=0.5.0`` reads compressed and archived GRIB containers (``.grib.gz`` /
``.grib2.gz``, ``.grib.zst``, ``.zip``, ``.tar``, ``.tar.gz``, ``.tar.zst``)
transparently and provides an opt-in persistent SQLite ``gribx.GribCatalog``
for fast multi-file discovery before feeding datasets into ``fullpos``:

.. code-block:: python

   # Transparent compressed GRIB read into FullPos
   ds_gz = xr.open_dataset(
       "forecast_o320.grib2.gz",
       engine="gribx",
       backend_kwargs={"cf_grid_mapping": True},
   )
   out_ll = regrid(ds_gz["t"], target_grid="LL0.25")

   # Persistent directory catalog for multi-file MARS-style selection
   cat = gribx.GribCatalog.build("forecast_archive/", "catalog.sqlite")
   ds_500 = cat.open_dataset(shortName="t", typeOfLevel="isobaricInhPa", level=500)
   out_500 = regrid(ds_500["t"], target_grid="O480")

Migrating from ``fullpos.to_grib``
----------------------------------

The legacy ``fullpos.to_grib`` helper and the ``fullpos[grib]`` optional extra
have been removed so ``fullpos`` stays purely numerical. Replace
``fullpos.to_grib(...)`` with ``gribx.to_grib(...)`` or ``gribx.GribWriter``
and switch xarray GRIB reads to ``engine="gribx"``.
