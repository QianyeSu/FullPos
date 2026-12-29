FullPos Documentation
=====================

FullPos is a standalone Pure-Rust ECMWF OpenIFS CY49R1/CY50R1 ``FULLPOS``,
``ecTrans``, and ``MIR`` atmospheric and oceanic post-processing engine for
Python (``>= 3.10``), organized across five Pure-Rust domain crates
(``fullpos-core``, ``fullpos-horizontal``, ``fullpos-spectral``,
``fullpos-vertical``, and ``fullpos-physics``, covering 17 CY49R1/CY50R1 physics
submodules alongside ``arpifs/adiab`` hybrid dynamics and CY50R1 VFE) and backed
by a single PyO3 extension module (``fullpos._fullpos_rs``) with zero Fortran,
C, FIAT, OpenBLAS, or MPI runtime dependencies.

The public API uses PEP 562 lazy exports so bare ``import fullpos`` does not
eagerly import heavy dependencies or compiled extensions, and intentionally
avoids silent Python fallbacks for native kernels. For AI coding agents and
capability routing matrices, see ``AGENTS.md`` and ``llms.txt`` at the
repository root.

.. toctree::
   :maxdepth: 2
   :caption: User Guide

   installation
   quickstart
   tutorials
   xarray
   spectral
   filtering
   horizontal
   operators
   vertical
   ocean
   physics
   grib
   metadata_history
   validation
   implementation_status
   api

Build These Docs
----------------

Install the documentation dependencies and build HTML output from the project
root:

.. code-block:: powershell

   python -m pip install -e .[docs] --no-build-isolation
   python -m sphinx -b html docs docs/_build/html

The generated entry point is ``docs/_build/html/index.html``.
