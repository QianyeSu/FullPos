Installation
============

Standalone Pure-Rust Backend (v0.2.0a0)
---------------------------------------

``fullpos`` compiles to a single standalone Python extension module
(``fullpos._fullpos_rs``) built with Rust, PyO3, and ``maturin``. It requires
**zero** external Fortran, C, FIAT, ``ecTrans``, OpenBLAS, MSYS2, or
``skyborn-*`` runtime libraries on Linux, macOS, or Windows.

Standard Install from Source
----------------------------

Ensure a recent Rust toolchain (``rustc >= 1.80``, tested with ``rustc 1.100.1``)
and ``maturin`` are available, then build and install:

.. code-block:: bash

   python -m pip install maturin
   maturin develop --release

Or build a standalone wheel:

.. code-block:: bash

   maturin build --release --out dist
   python -m pip install --no-deps --force-reinstall dist/fullpos-*.whl

Optional Extras
---------------

.. code-block:: bash

   python -m pip install -e ".[io]"   --no-build-isolation   # netCDF4 + h5netcdf
   python -m pip install -e ".[docs]" --no-build-isolation   # Sphinx docs
   python -m pip install -e ".[dev]"  --no-build-isolation   # pytest + maturin

For pure-Rust GRIB1/GRIB2 reading and writing, install ``gribx>=0.4.0`` alongside
``fullpos`` (see :doc:`grib`):

.. code-block:: bash

   python -m pip install "gribx>=0.4.0"

Local macOS Zero-SSD-TBW RAM-Disk Build
---------------------------------------

On macOS machines with unified memory, route ``CARGO_TARGET_DIR`` and ``TMPDIR``
through ``tools/with_ramdisk.sh`` (mounted APFS RAM-disk build directory) so
local Cargo builds never write a ``target/`` directory to SSD:

.. code-block:: bash

   CARGO_INCREMENTAL=0 RUSTFLAGS="-D warnings" \
     ./tools/with_ramdisk.sh cargo test --profile fast-test --workspace --exclude fullpos-py

   PYO3_PYTHON="$(which python3)" CARGO_INCREMENTAL=0 RUSTFLAGS="-D warnings" \
     ./tools/with_ramdisk.sh cargo check --profile fast-test --workspace

HPC / CentOS 7 (glibc 2.17) Compute-Node Build
----------------------------------------------

Prebuilt Linux CI wheels target ``manylinux2014`` (glibc 2.17 / CentOS 7
compatible). For air-gapped or institutional HPC clusters:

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

   python tools/doctor.py

Or from Python:

.. code-block:: python

   from fullpos import backend_info, doctor

   print(backend_info())
   report = doctor()
   assert report["ok"], report

Expected fields in ``backend_info()`` include ``backend == "rust"``,
``standalone == True``, ``openifs_cycle == "CY49R1"``, and
``phase == "pure-rust-cy49r1"``.
