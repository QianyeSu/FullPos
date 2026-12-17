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

## Requirements

- Python >= 3.10
- NumPy >= 1.24, xarray

## License

Apache-2.0
