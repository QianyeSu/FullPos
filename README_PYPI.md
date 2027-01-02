# fullpos

Standalone Pure-Rust ECMWF OpenIFS CY49R1/CY50R1 `FULLPOS`, `ecTrans`, `MIR` & atmospheric physics engine for Python.

- **Documentation**: https://fullpos.readthedocs.io/en/latest/
- **Source & Benchmarks**: https://github.com/QianyeSu/FullPos

## Installation

```bash
pip install fullpos
```

Prebuilt standalone binary wheels are available for Python 3.10–3.15 on Linux (`manylinux2014_x86_64` and `manylinux2014_aarch64`, `glibc >= 2.17`), macOS 11+ (`arm64` and `x86_64`), and Windows (`x86_64`).

Optional extras:

```bash
pip install "fullpos[all]"    # io + grib + zarr + dask + scipy + units
pip install "fullpos[io]"     # netCDF4 + h5netcdf
pip install "fullpos[grib]"   # pure-Rust GRIB1/GRIB2 (gribx>=0.5.0)
pip install "fullpos[zarr]"   # Zarr streaming (zarr>=3 on Python 3.12+; zarr>=2.18,<3 with automatic v2 fallback on Python 3.10–3.11)
pip install "fullpos[dask]"   # Dask lazy arrays (dask[array])
pip install "fullpos[scipy]"  # SciPy sparse weights interop
pip install "fullpos[units]"  # Pint + pint-xarray unit awareness
```

## Quick Start

Verify the installed native Rust backend from any directory:

```bash
fullpos doctor
python -m fullpos doctor
fullpos doctor --json
```

Run a self-contained Gaussian regrid and `.fp` xarray accessor chain with zero external data files (only `numpy`, `xarray`, and `fullpos`):

```python
import numpy as np
import fullpos
from fullpos import example_dataset, regrid

# Build a deterministic global synthetic dataset on a regular F8 Gaussian grid (16 x 32)
ds = example_dataset("F8")
da = ds["t"]

# 1. Spectral regrid F8 -> F16 using the pure-Rust backend
out = regrid(da, source_grid="F8", target_grid="F16")
assert out.shape == (32, 64) and np.isfinite(out.values).all()

# 2. Register and chain the native .fp xarray accessor
fullpos.register_xarray_accessor()
filtered = da.fp.regrid("F16", source_grid="F8").fp.spectral_filter(7, grid="F16")
assert filtered.shape == (32, 64) and np.isfinite(filtered.values).all()
```

## Requirements

- Python >= 3.10
- NumPy >= 1.24, xarray

## License

Apache-2.0
