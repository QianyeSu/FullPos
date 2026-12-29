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
pip install "fullpos[io]"
```

For pure-Rust GRIB1/GRIB2 reading and writing alongside `fullpos` (including CF-1.8 `cf_grid_mapping=True` hygiene, streaming `GribWriter`, transparent compressed/archive reads, and `GribCatalog`), install `gribx>=0.5.0`:

```bash
pip install "gribx>=0.5.0"
```

## Quick Start

Verify the installed native Rust backend from any directory:

```bash
python -m fullpos doctor
fullpos doctor --json
```

Run a self-contained Gaussian regrid and `.fp` xarray accessor chain with zero external data files (only `numpy`, `xarray`, and `fullpos`):

```python
import numpy as np
import xarray as xr
import fullpos
from fullpos import grid_latitudes, grid_longitudes, regrid

# Build a synthetic global temperature field on a regular F8 Gaussian grid (16 x 32)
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
