Differential Operators (Nabla)
==============================

Overview
--------

``fullpos.operators`` implements Pure-Rust spherical finite-volume horizontal
differential operators following the ECMWF ``MIR`` ``NablaFilter`` /
``NablaFilterFVMT`` and ``Atlas`` ``fvm::Nabla`` dual-cell control-volume design:

* :func:`fullpos.nabla_gradient`: horizontal gradient
  ``(df/dx, df/dy) = (1/(R cos phi) df/dlambda, 1/R df/dphi)``.
* :func:`fullpos.nabla_divergence`: conservative horizontal divergence
  ``div(u, v) = 1/(R cos phi) (du/dlambda + d(v cos phi)/dphi)``.
* :func:`fullpos.nabla_curl`: conservative vertical curl / relative vorticity
  ``zeta(u, v) = 1/(R cos phi) (dv/dlambda - d(u cos phi)/dphi)``.
* :func:`fullpos.nabla_laplacian`: conservative scalar Laplacian ``nabla^2 f``.

Unlike spectral differentiation (which requires global gap-free grids), the
finite-volume ``nabla_*`` operators run directly in gridpoint space across
masked coastlines, regional projections, and unstructured or curvilinear meshes.

Supported Grid Families
-----------------------

* **Regular Gaussian (``F*``) and Regular Lat-Lon (``LL*``)**: compact
  ``O(nlat + nlon)`` separable spherical finite-volume stencil plans with exact
  band areas, across-pole ``O(h^2)`` gradient, polar-cap closure, and compact
  5-point conservative Laplacian.
* **Reduced Gaussian (``O*``, ``N*``)**: exact overlapping zonal-band spherical
  finite-volume interfaces with 5-point trigonometric ring interpolation,
  trigonometrically exact zonal stencils, Gauss-Legendre sub-face quadrature,
  and lazily cached CSR stencils.
* **HEALPix (``H*`` Ring, ``HN*`` Nested)**: quadratic geodesic WLS gradient
  over corner-sharing Moore neighborhoods paired with exact geodesic-diamond
  finite-volume divergence/curl and conservative ``div(grad)`` Laplacian.
* **Curvilinear (``CurvilinearGrid``, e.g. ``ORCA``) & Regional Map Projections
  (``ProjectedGrid``)**: 3D embedded-sphere median-dual CVFEM over quads
  (supporting periodic east-west seams and Arctic tripolar folds).
* **Unstructured Meshes & Point Clouds (``UnstructuredGrid``)**: 3D median-dual
  FVM for triangle/quad/mixed CSR meshes, plus geodesic normal-coordinate
  weighted least-squares (WLS) with Levi-Civita parallel transport for
  connectivity-free point clouds.

Vector Wind Convention
----------------------

Vector inputs ``(u, v)`` passed to :func:`fullpos.nabla_divergence` and
:func:`fullpos.nabla_curl` are **geographic eastward and northward components**.
When working with grid-relative winds on a :class:`~fullpos.grids.ProjectedGrid`
(Lambert Conformal, Mercator, Polar Stereographic, or Rotated Lat-Lon), rotate
them to geographic coordinates first with
``rotate_winds_to_grid(..., inverse=True)``.

Masking, NaN Boundaries & Pole Handling
---------------------------------------

* Pass ``mask=`` / ``source_mask=`` (``True`` = valid, ``False`` = masked) or embed
  ``NaN`` values directly: masked cells emit ``NaN`` and valid coastal cells
  never bleed masked values across coastlines. Unmasked finite inputs execute on
  a zero-branch fast path in native ``float32`` or ``float64``.
* Set ``poles_missing_values=True`` (matching ECMWF ``MIR``
  ``nabla-poles-missing-values``) to emit ``NaN`` on polar boundary rows/points,
  or leave ``poles_missing_values=False`` (default) for regular spherical polar
  finite-volume treatment.

Usage Example
-------------

.. code-block:: python

   from fullpos import (
       nabla_curl,
       nabla_divergence,
       nabla_gradient,
       nabla_laplacian,
   )

   df_dx, df_dy = nabla_gradient(t2m, grid="O320")
   div = nabla_divergence(u10, v10, grid="O320", poles_missing_values=False)
   vort = nabla_curl(u10, v10, grid="H64")
   lap = nabla_laplacian(sst, grid=orca_grid, mask=ocean_mask)
