Installation
============

Standalone Pure-Rust Backend
----------------------------

``fullpos`` compiles to a single standalone Python extension module
(``fullpos._fullpos_rs``) built with Rust, PyO3, and ``maturin``. It requires
**zero** external Fortran, C, FIAT, ``ecTrans``, OpenBLAS, MSYS2, or
``skyborn-*`` runtime libraries on Linux, macOS, or Windows.

Prebuilt Binary Wheels
----------------------

Install directly from PyPI with ``pip`` (no Rust toolchain required):

.. code-block:: bash

   python -m pip install fullpos

Prebuilt standalone binary wheels cover **Python 3.10–3.15** across:

* **Linux**: ``manylinux2014_x86_64`` and ``manylinux2014_aarch64`` (ARM64; ``glibc >= 2.17``)
* **macOS 11+**: ``arm64`` (Apple Silicon) and ``x86_64``
* **Windows**: ``x86_64`` (``win_amd64``)

Standard Install from Source
----------------------------

Requires **Python >= 3.10** (prebuilt wheels cover Python 3.10–3.15). Ensure a
recent Rust toolchain (``rustc >= 1.80``, tested with ``rustc 1.100.1``) and
``maturin`` are available, then build and install:

.. code-block:: bash

   python -m pip install maturin
   maturin develop --release

Or build a standalone wheel:

.. code-block:: bash

   maturin build --release --out dist
   python -m pip install --no-deps --force-reinstall dist/fullpos-*.whl

Optional Extras
---------------

Install optional ecosystem stacks directly from PyPI:

.. code-block:: bash

   python -m pip install "fullpos[all]"    # io + grib + zarr + dask + scipy + units
   python -m pip install "fullpos[io]"     # netCDF4 + h5netcdf
   python -m pip install "fullpos[grib]"   # pure-Rust GRIB1/GRIB2 (gribx>=0.5.0)
   python -m pip install "fullpos[zarr]"   # Zarr out-of-core streaming (zarr>=3 on Python 3.12+; zarr>=2.18,<3 with automatic v2 fallback on Python 3.10–3.11)
   python -m pip install "fullpos[dask]"   # Dask lazy array support (dask[array])
   python -m pip install "fullpos[scipy]"  # SciPy sparse weights interop
   python -m pip install "fullpos[units]"  # Pint + pint-xarray physical unit awareness

For local development or Sphinx documentation builds from a source checkout:

.. code-block:: bash

   python -m pip install -e ".[dev]"  --no-build-isolation   # pytest + maturin
   python -m pip install -e ".[docs]" --no-build-isolation   # Sphinx docs

HPC / CentOS 7 (glibc 2.17) Compute-Node Build
----------------------------------------------

Prebuilt Linux CI wheels target ``manylinux2014`` (``manylinux2014_x86_64`` and
``manylinux2014_aarch64``, glibc 2.17 / CentOS 7 compatible). For air-gapped or
institutional HPC clusters:

1. Vendor Rust crate dependencies locally (``cargo vendor``) and transfer the
   source tree plus vendor bundle to your compute workspace.

2. Build and verify strictly on a **compute node** (never on login nodes) into
   an isolated release venv:

   .. code-block:: bash

      cargo test --release --offline --workspace --exclude fullpos-py
      maturin build --release --offline --out dist
      python -m pip install --no-deps --force-reinstall dist/fullpos-*.whl
      PYTHONDONTWRITEBYTECODE=1 python -B -m pytest --noconftest -p no:cacheprovider -q tests/

Runtime Diagnostics
-------------------

Verify the installed extension and runtime status:

.. code-block:: bash

   fullpos doctor
   python -m fullpos doctor
   fullpos doctor --json

Or from Python:

.. code-block:: python

   from fullpos import backend_info, doctor

   print(backend_info())
   report = doctor()
   assert report["ok"], report

Expected fields in ``backend_info()`` include ``fullpos`` (package version,
``0.8.1``), ``packages`` (installed versions of optional ecosystem libraries),
``backend == "rust"``, ``standalone == True``, ``openifs_cycle == "CY49R1"``,
and ``phase == "pure-rust-cy49r1"``.
