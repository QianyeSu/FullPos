# fullpos

Standalone, prebuilt Pure-Rust + Python package implementing authentic **ECMWF OpenIFS CY49R1** `FULLPOS` and `ecTrans` horizontal interpolation, spherical harmonic transforms, spectral filtering, and vertical post-processing.

- **Prebuilt standalone binary wheels**: Linux `manylinux2014` (`x86_64`, glibc 2.17+ / CentOS 7 compatible), macOS 11+ (`arm64` Apple Silicon and `x86_64` Intel), and Windows (`win_amd64`) for **Python 3.9–3.14**.
- **Zero external compiled runtime dependencies**: single self-contained native extension (`fullpos._fullpos_rs`) — no Fortran, C, OpenBLAS, LAPACK, FFTW, `ecTrans`, FIAT, MPI, or MSYS2 libraries required.
- **Authentic ECMWF OpenIFS CY49R1 numerics**: horizontal, spectral, vertical, and diagnostic operators verified against unmodified OpenIFS CY49R1 Fortran `FULLPOS` / `ecTrans` reference routines to `<= 2.7e-13` (and bit-exact `0.0` across core vertical and horizontal operators) in `float64`.
- **Native `float32` & `float64` execution**: zero-copy NumPy array borrowing, GIL release during native computation, bounded LRU plan caches, cache-resident column tiling, and Rayon multi-threading controlled via `RAYON_NUM_THREADS`.

---

## Installation

```bash
pip install fullpos
pip install "fullpos[grib]"   # optional cfgrib + eccodes for GRIB I/O
pip install "fullpos[io]"     # optional netCDF4 + h5netcdf
```

Multi-threading uses Rayon automatically and can be tuned with the standard environment variable:

```bash
export RAYON_NUM_THREADS=16
```

---

## Capabilities

- **Horizontal Interpolation & Surface Processing**:
  - OpenIFS `SUHOW1`/`SUHOW2`/`SUHOX1`/`SUHOWLSM` weights and `FPINT4` (`bilinear`), `FPINT12` (`quadratic12` / `quadratic12_monotonic`), `FPINT4X` (masked surface / SST with zero land bleed), `FPNEAR` (`nearest`), `FPAVG` (`average`), 16-point bicubic quasi-monotonic (`cubic_qm` / `LAITRI_QM`), and 2D WENO (`weno` / `LAITRI_WENO`).
  - Native support for regular Gaussian (`F<N>`), octahedral (`O<N>`) and classic (`N<N>`) reduced Gaussian, regular lat/lon (`LL`), and regional projected grids (`Lambert Conformal`, `Mercator`, `Polar Stereographic`, `Rotated Lat/Lon`), plus `SLEXTPOL` across-pole extension.
  - Vector and symmetric tensor rotation (`FPGEO` / `FPTENSOR`) and physical surface corrections (`FPCORPHY`, `FPCLIPHY`/`FPCORDYN`/`FPHOR12`, Louis/Geleyn `FPACHMT` 2m/10m diagnostics).
- **Spherical Harmonic Transforms, Filtering & Spectral Diagnostics**:
  - Authentic `ecTrans` Gaussian quadrature (`SUGAW`), normalized associated Legendre transforms (`SULEG`/`SUPOL`, `LEINV`/`LEDIR`), per-ring zonal real FFTs (`FTINV`/`FTDIR`), vorticity/divergence wind transforms (`VDTUV`/`UVTVD`/`SPNSDE`/`FSC`), and direct spectral regridding.
  - Single-pass fused spectral filtering (`FPFILTER`, level-specific profiles) and Schmidt conformal stretched-geometry filtering (`DILAT_CALC`, `HPOS_DYN` map factor).
  - Helmholtz wind decomposition, streamfunction/velocity potential, `FPUV2KP` kinetic/potential wind diagnostics, and `SPECNORM` spectral norms.
- **Vertical Interpolation & Thermodynamic / Severe-Weather Diagnostics**:
  - Full hydrostatic & vertical PP-chain (`GPHPRE`, `GPGEO`, `GPRCP`, `GPTET`, `GPPVO`, `APACHE`/`LESCALE`) across targets: `"pressure"`, `"model_level"` (including CY49R1 `CDCONF='M'` exact identity), `"potential_temperature"`, `"temperature"` (CY49R1 `PPLTW`/`FPPS`), `"height_above_orography"`, `"height_above_sea"`, `"flight_level"`, `"potential_vorticity"`, and `"eta"`.
  - Classic `POS` and severe-weather diagnostics: geopotential (`PPGEOP`), mean sea-level pressure (`PPPMER`), relative humidity (`GPRH`), standard-level search (`SEAPRE`), WMO thermal & dynamical PV tropopause (`TROPLEV`), vertical velocity & hydrostatic ω ↔ w conversion (`PPVVEL`), wet-bulb potential temperature (`PPTHPW`), surface/mixed-layer/most-unstable CAPE/CIN/LCL/LFC/LNB (`FPCINCAPE`/`FPCICA`), and storm-relative helicity (`FPSRH`/`FPSTRMM`).

---

## Performance Summary

Measured on a 40-core `x86_64` Linux HPC node (`RAYON_NUM_THREADS=28`, 137-level global Gaussian grid `T639` / `N320` -> `F480`, fresh-subprocess kernel `VmHWM`):

| Domain & Workload (137-Level Global Grid) | Wall Time (`f64` / `f32`) | Peak RSS `VmHWM` (`f64` / `f32`) |
|---|---:|---:|
| Spectral `synthesis` (`T639 -> F480`, 137L) | `0.582 s` / `0.414 s` | `3,434` / `2,315 MiB` |
| Spectral `fit` (`F480 -> T639`, 137L) | `0.536 s` / `0.582 s` | `3,644` / `2,472 MiB` |
| Spectral `vordiv_synthesis` (`T639 -> F480`, 137L `u, v`) | `1.009 s` / `0.937 s` | `5,942` / `3,570 MiB` |
| Spectral `spectral_filter_fused` (`F480 T639`, 137L) | `0.927 s` / `0.893 s` | `5,074` / `3,135 MiB` |
| Spectral `helmholtz_decomposition` (`137L`, 6 outputs) | `14.77 s` / `9.21 s` | `20,917` / `12,830 MiB` |
| Horizontal `bilinear` (`N320 -> F480`, 137L) | `0.263 s` / `0.132 s` | `2,635` / `1,388 MiB` |
| Horizontal `quadratic12_monotonic` (`N320 -> F480`, 137L) | `0.283 s` / `0.240 s` | `2,640` / `1,392 MiB` |
| Horizontal `cubic_qm` (`N320 -> F480`, 137L) | `0.247 s` / `0.172 s` | `2,637` / `1,390 MiB` |
| Horizontal `weno` (`N320 -> F480`, 137L) | `1.085 s` / `1.084 s` | `2,637` / `1,390 MiB` |
| Vertical `apache` (`542,080 × 137L -> 37P`, `t, u, v, q`) | `0.728 s` / `0.685 s` | `3,118` / `1,681 MiB` |
| Vertical `ppgeop` (`542,080 × 137L -> 37P`, moist) | `0.568 s` / `0.523 s` | `1,508` / `733 MiB` |
| Vertical `ppvvel` (`542,080 × 137L -> 37P`, ω) | `0.148 s` / `0.116 s` | `937` / `445 MiB` |
| Vertical `ppthpw` (`542,080 × 137L`) | `4.893 s` / `4.838 s` | `1,789` / `938 MiB` |
| Vertical `sbcape` (`542,080 × 137L`) | `3.805 s` / `3.765 s` | `1,504` / `677 MiB` |

---

## Quick Usage

### Spectral Regridding & Wind Synthesis

```python
import xarray as xr
from fullpos import Regridder, regrid, spectral_wind_synthesis

ds = xr.open_dataset(
    "model-level-o320.grib2",
    engine="cfgrib",
    backend_kwargs={
        "indexpath": "",
        "filter_by_keys": {"shortName": "t", "typeOfLevel": "hybrid"},
        "read_keys": ["gridType", "N", "pl", "numberOfPoints", "packingType"],
    },
)

# source_grid is inferred automatically from GRIB_gridType, GRIB_N, and GRIB_pl.
out = regrid(ds["t"].isel(time=0), target_grid="O480", chunk_size=64)

regridder = Regridder.from_dataarray(ds["t"], target_grid="O480", chunk_size=64)
out2 = regridder.regrid_data_array(ds["t"].isel(time=0))
```

### Horizontal Interpolation (`FPINT4`, `FPINT12`, `LAITRI_QM`, `LAITRI_WENO`, `FPNEAR`, `FPAVG`)

```python
from fullpos import horizontal_interpolate

q_f480 = horizontal_interpolate(
    model_ds,
    source_grid="N320",
    target_grid="F480",
    method="quadratic12_monotonic",
    variables=["q"],
    chunks={"time": 1, "hybrid": 137},
)
```

Supported methods: `"bilinear"`, `"quadratic12"`, `"quadratic12_monotonic"`, `"cubic_qm"`, `"weno"`, `"nearest"`, and `"average"`, with optional `source_mask`, `target_mask`, and `fallback_radius` for masked surface/SST interpolation.

### Vertical Interpolation (`APACHE`, PP-Chain & Derived Targets)

```python
from fullpos import vertical_interpolate

out_p = vertical_interpolate(
    ds,
    target="pressure",
    levels=[20000.0, 30000.0, 50000.0, 85000.0],
    variables=["t", "u", "v", "q"],
    chunks={"time": 1, "values": 10000},
    surface_pressure=surface_ds["sp"],
)
```

Supported targets: `"pressure"`, `"model_level"`, `"potential_temperature"`, `"temperature"`, `"height_above_orography"`, `"height_above_sea"`, `"flight_level"`, `"potential_vorticity"`, and `"eta"`.

### Spectral Filtering, Diagnostics & GRIB Output

```python
from fullpos import backend_info, doctor, spectral_filter, to_grib

print(backend_info())
report = doctor()
assert report["ok"], report

smooth = spectral_filter(ds["t"].isel(time=0), grid="O320", ntrunc=159, chunk_size=64)
to_grib(smooth, "t_o320_smooth.grib2", template="template_o320_t.grib2")
```

---

## Licensing & Attribution

Licensed under the **Apache License, Version 2.0** (https://www.apache.org/licenses/LICENSE-2.0).

This package implements algorithms derived from **ECMWF OpenIFS CY49R1** (`FULLPOS` and `ecTrans`), incorporating software originally owned in part by **ECMWF** (https://www.ecmwf.int/) and **Météo-France** (https://www.meteo.fr/). The `FULLPOS` software is owned by Météo-France and used under the terms of the Apache License, Version 2.0. In applying this licence, ECMWF does not waive the privileges and immunities granted to it by virtue of its status as an intergovernmental organisation nor does it submit to any jurisdiction.
