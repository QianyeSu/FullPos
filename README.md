<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/fullpos-wordmark-dark.svg" />
    <img src="docs/assets/fullpos-wordmark.svg" alt="FULLPOS" height="30" />
  </picture>
</p>

<p align="center">
  <img src="docs/assets/fullpos-logo.svg" alt="FullPos atmospheric harmonic emblem" width="112" height="112" />
</p>

<h1 align="center">FullPos</h1>

<p align="center">
  <strong>Standalone Pure-Rust ECMWF OpenIFS CY49R1 <code>FULLPOS</code> &amp; <code>ecTrans</code> engine for Python.</strong><br />
  <sub>Single ~2.35 MiB compiled extension (<code>fullpos._fullpos_rs</code>) — zero Fortran, C, FIAT, <code>ecTrans</code>, OpenBLAS, or MPI runtime dependencies.</sub>
</p>

<p align="center">
  <a href="https://github.com/QianyeSu/FullPos/actions/workflows/ci.yml"><img src="https://github.com/QianyeSu/FullPos/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://pypi.org/project/fullpos/"><img src="https://img.shields.io/pypi/v/fullpos?style=flat-square&color=1D4ED8" alt="PyPI version" /></a>
  <a href="https://pypi.org/project/fullpos/"><img src="https://img.shields.io/pypi/pyversions/fullpos?style=flat-square&color=0EA5E9" alt="Python versions" /></a>
  <a href="https://pypi.org/project/fullpos/#files"><img src="https://img.shields.io/badge/wheels-28_binary_wheels-0284C7?style=flat-square" alt="28 binary wheels" /></a>
  <img src="https://img.shields.io/badge/Linux_%C2%B7_macOS_%C2%B7_Windows-111827?style=flat-square" alt="Linux · macOS · Windows" />
  <img src="https://img.shields.io/badge/Pure_Rust-OpenIFS_CY49R1-EA580C?style=flat-square" alt="Pure Rust OpenIFS CY49R1" />
  <a href="extern/fullpos/NOTICE"><img src="https://img.shields.io/badge/license-Apache--2.0-4B5563?style=flat-square" alt="License: Apache-2.0" /></a>
</p>

<p align="center">
  <a href="#why-fullpos">Why FullPos</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#verified-performance-memory--parity">Benchmarks</a> ·
  <a href="#capabilities">Capabilities</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#development--validation">Development</a> ·
  <a href="#license--attribution">License</a>
</p>

---

<a id="why-fullpos"></a>
## Why FullPos

- **Standalone ~2.35 MiB Binary Wheel**: Prebuilt for Python **3.9–3.15** across Linux `manylinux2014` (`glibc >= 2.17`), macOS 11+ (`arm64` &amp; `x86_64`), and Windows (`x64`). Zero `gfortran`, `libopenblas`, `libfftw`, `ecTrans`, `FIAT`, or MPI dependencies.
- **Authentic OpenIFS CY49R1 Numerics**: Direct Pure-Rust port verified across **375** golden and unmodified `gfortran` oracle checks (`0` outliers, `0.0` bit-exact to `<= 2.7e-13` rel in `float64`), resolving 5 legacy C/Fortran wrapper bugs (`RA = 6,371,229 m`, `RKAPPA = 2/7`, `APACHE` moist `GPRCP`, `SLEXTPOL` North Pole clamping, zero-initialized masked columns).
- **Up to 95.7× Faster &amp; −94.8% Peak Memory**: Zero-copy NumPy borrowing, GIL release (`py.detach`), adaptive `rayon` multithreading, `faer` DGEMM Legendre transforms, `realfft` per-ring FFTs, rolling L2 zonal caches, and cache-resident column tiling.
- **Native `float32` &amp; `float64` End-to-End**: Full `f64` internal Legendre quadrature and thermodynamic recurrences with native `f32` I/O buffers (`~1e-8` relative accuracy at ~50% peak RSS).

---

<a id="architecture"></a>
## Architecture

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/architecture-pipeline-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/architecture-pipeline.svg" />
    <img src="docs/assets/architecture-pipeline.svg" alt="Pure-Rust OpenIFS CY49R1 post-processing pipeline" width="100%" />
  </picture>
</p>

```text
rust/
  fullpos-core/        OpenIFS CY49R1 YOMCST/YOMSTA constants, FullposFloat (f32/f64), GaussianGridSpec
  fullpos-horizontal/  SUHOW1/SUHOW2/SUHOX1/SUHOWLSM, FPINT4/12/4X/AVG/NEAR, QM/WENO, SLEXTPOL, projections
  fullpos-spectral/    SUGAW/SULEG/SUPOL, faer DGEMM LEINV/LEDIR, realfft FTINV/FTDIR, FPFILTER, Helmholtz
  fullpos-vertical/    GPHPRE/GPGEO/GPRCP/GPTET/GPPVO, APACHE/LESCALE, PP* chain, CAPE/CIN, SRH, PPTHPW
  fullpos-py/          Single PyO3 extension module fullpos._fullpos_rs (70 domain-grouped exports)
src/fullpos/
  api.py               High-level xarray / NumPy regrid, horizontal, spectral, vertical & surface APIs
  _ectrans.py          Thin shim forwarding spectral & horizontal kernels to fullpos._fullpos_rs
  _vertical_native.py  Thin shim forwarding vertical kernels to fullpos._fullpos_rs
legacy/                Archived Meson/C/Fortran glue (differential oracle only; excluded from wheels)
```

---

<a id="verified-performance-memory--parity"></a>
## Verified Performance, Memory &amp; Parity

Measured on real **1979-01 ERA5 137-level** model data (`sh T639`, `reduced_gg N320` 542,080 columns → `F480` / 37 pressure levels) on a 40-core `x86_64` Linux HPC compute node (`glibc 2.17`, `RAYON_NUM_THREADS=28`, `OMP_NUM_THREADS=28`, fresh subprocesses, kernel `VmHWM`).

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/benchmarks-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/benchmarks.svg" />
    <img src="docs/assets/benchmarks.svg" alt="FullPos benchmarks: pure-Rust CY49R1 vs legacy Fortran wall-clock time and peak memory" width="100%" />
  </picture>
</p>

### Pure-Rust vs Legacy Fortran / `ecTrans` (137-Level ERA5)

| Benchmark Workload | Accuracy vs Fortran (`max_abs` / `norm_rel`) | Wall Time: Fortran → Rust (Speedup) | Peak RSS `VmHWM`: Fortran → Rust |
|---|---|---:|---:|
| `horiz_q_mono_f64` (`N320→F480`, 137L `q`) | `7.04e-16` / `3.27e-14` | `27.09s → 0.283s` (**95.7×**) | `6,954 → 2,640 MiB` (**−62.0%**) |
| `horiz_q_mono_f32` (`N320→F480`, native `f32`) | `9.31e-10` / `4.32e-8` | `19.82s → 0.240s` (**82.6×**) | `7,235 → 1,392 MiB` (**−80.8%**) |
| `spec_t_f64` (`T639→F480`, 137L `t`) | `2.81e-12 K` / `9.00e-15` | `8.17s → 0.582s` (**14.0×**) | `7,472 → 3,434 MiB` (**−54.0%**) |
| `spec_t_f32` (`T639→F480`, native `f32`) | `1.53e-5 K` / `4.88e-8` | `8.61s → 0.414s` (**20.8×**) | `7,687 → 2,315 MiB` (**−69.9%**) |
| `spec_vordiv_f64` (`T639→F480`, 137L `u,v`) | `<= 9.52e-10` / `<= 5.47e-12` | `17.82s → 1.009s` (**17.7×**) | `14,129 → 5,942 MiB` (**−57.9%**) |
| `spec_vordiv_f32` (`T639→F480`, native `f32`) | `<= 7.63e-6` / `<= 4.38e-8` | `19.35s → 0.937s` (**20.7×**) | `14,563 → 3,570 MiB` (**−75.5%**) |
| `vert_apache_f64` (`542k×137L→37P`, `t,u,v,q`) | `u,v,q` **`0.0`** bit-exact; `t` `1.71e-13 K` | `49.53s → 0.728s` (**68.0×**) | `30,827 → 3,118 MiB` (**−89.9%**) |
| `vert_apache_f32` (`542k×137L→37P`, native `f32`) | `t` `1.53e-5 K` / `<= 5.68e-8` | `50.70s → 0.685s` (**74.0×**) | `32,113 → 1,681 MiB` (**−94.8%**) |
| `vert_targets_f64` (`542k×137L`, `P/θ/H/PV`) | `p_q,p_u,p_v,H,PV` **`0.0`** bit-exact | `85.53s → 1.609s` (**53.2×**, `PV` **293×**) | `13,879 → 3,682 MiB` (**−73.5%**) |

### End-to-End 137-Level ERA5 Post-Processing Pipeline

| Configuration | Warm Rate (Throughput) | Peak Memory | Processes |
|---|---:|---:|---:|
| **Pure-Rust (`workers=0`, `RAYON=28`)** | **`54.63 s/hr` (`1,582 h/day`)** | **`20.6 GiB` RSS** | **`1` (0 fork deadlocks)** |
| Legacy Fortran (`workers=0`, `OMP=28`) | `113.32 s/hr` (`762 h/day`) → **2.26×** slower total (**6.34×** FullPos stages) | `23.9 GiB` RSS (**−13.9%**) | `1` |
| Legacy Fortran (`workers=10`, `OMP=1`) | `63.84 s/hr` (`1,353 h/day`) → **1.17×** slower warm (**1.21×** total) | `32.5 GiB` `tree_PSS` (**−36.6%**) | `23` |

<details>
<summary><strong>Phase 5 Zero-Loss Kernel Timings &amp; Verification Gates</strong></summary>

#### Additional Real 1979-01 ERA5 137-Level Kernels (`f64` / `f32`, 28 Threads)

| Kernel (`N320 / F480 / T639 137L`) | Wall Time (`f64` / `f32`) | Phase 5 Zero-Loss Speedup | Peak `VmHWM` (`f64` / `f32`) |
|---|---:|---:|---:|
| `weno` (`LAITRI_WENO`, 137L `q`) | `1.085 s` / `1.084 s` | **3.66×** / **3.65×** | `2,637` / `1,390 MiB` |
| `cubic_qm` (`LAITRI_QM`, 137L `q`) | `0.247 s` / `0.172 s` | **2.02×** / **2.85×** | `2,637` / `1,390 MiB` |
| `ppvvel` (`542k×137L→37P` ω) | `0.148 s` / `0.116 s` | **2.30×** / **2.50×** | `937` / `445 MiB` |
| `ppgeop` (`542k×137L→37P` moist Φ) | `0.568 s` / `0.523 s` | **1.25×** / **1.22×** | `1,508` / `733 MiB` |
| `ppthpw` (`542k×137L` θ<sub>w</sub>) | `4.893 s` / `4.838 s` | **1.40×** / **1.41×** | `1,789` / `938 MiB` |
| `spectral_filter_fused` (`F480/T639`) | `0.927 s` / `0.893 s` | **1.31×** / **1.29×** | `5,074` / `3,135 MiB` |
| `helmholtz_decomposition` (6 outputs) | `14.771 s` / `9.207 s` | `1.08×` / **1.31×** | `20,917` / `12,830 MiB` (`recon <= 9.6e-13`) |
| `sbcape` (`FPCINCAPE` / `FPCICA`) | `3.805 s` / `3.765 s` | **1.07×** / **1.04×** | `1,504` / `677 MiB` |
| `srh` (`FPSTRMM` + `FPSRH`) | `0.20 s` / `0.25 s` | — | `2,641` / `1,235 MiB` |
| `spectral_norms` (`SPECNORM` `vo,d,t`) | `0.08 s` / `0.03 s` | — | `1,584` / `736 MiB` |

#### Automated Verification Gates

- **Rust workspace `--release` unit tests (`-D warnings`)**: **87 / 87 PASS**, `0` warnings (`5 core + 28 horizontal + 24 spectral + 30 vertical`).
- **Python test suite (`pytest --noconftest tests/`)**: **262 passed, 0 failed** (`12` local-fixture tests skipped).
- **CY49R1 Fortran / `ecTrans` differential parity**: **375 / 375 PASS** (`270` golden arrays + `22` Phase 3 + `83` Phase 4 unmodified `gfortran` checks, `0` outliers).
- **Binary wheel audit**: `2.350 MiB` compressed (`8.004 MiB` uncompressed), `70` PyO3 exports, zero `libgfortran` / `libopenblas` / `libfftw` / `libtrans` / `libfiat` / `libmpi` dynamic linkage.

</details>

---

<a id="capabilities"></a>
## Capabilities

| Domain | CY49R1 Algorithms &amp; Kernels | Key Python APIs |
|---|---|---|
| **Horizontal &amp; Surface** | `FPINT4`, `FPINT12`, `LDMONO`, `LAITRI_QM`, `LAITRI_WENO`, `FPAVG`, `FPNEAR`, `SUHOWLSM`/`FPINT4X` masked coastal interpolation, `SLEXTPOL` across-pole extension, `FPCORPHY`, `FPCLIPHY`, `FPACHMT`, `FPGEO`/`FPTENSOR` rotation | `horizontal_interpolate`, `masked_surface_interpolate`, `fpint4x_kernel`, `correct_surface_orography`, `clip_physical_fields`, `diagnose_surface_achmt`, `rotate_vector_field`, `rotate_tensor_field`, `rotate_winds_to_grid` |
| **Spectral &amp; Filtering** | `ecTrans` Legendre (`SUGAW`/`SULEG`/`SUPOL`) + FFT transforms, wind synthesis, `FPFILTER` fused filtering, Schmidt conformal `DILAT_CALC` stretching, `FPUV2KP`, Helmholtz `(ψ, χ)`, `SPECNORM` | `regrid`, `Regridder`, `spectral_fit`, `spectral_synthesis`, `spectral_wind_synthesis`, `spectral_vordiv`, `helmholtz_decomposition`, `fpuv2kp`, `spectral_norms`, `spectral_filter`, `spectral_filter_fused`, `StretchedSpectralFilter`, `stretched_map_factor` |
| **Vertical &amp; Severe Weather** | `APACHE` + `LESCALE`, `CDCONF='M'` identity, `PPGEOP`, `PPPMER`/`CTSTAR`, `GPRH`, `SEAPRE`, `TROPLEV`, `PPVVEL`, `PPTHPW`, `FPCINCAPE`/`FPCICA`, `FPSRH`/`FPSTRMM` | `vertical_interpolate`, `diagnose_geopotential`, `diagnose_msl`, `diagnose_relative_humidity`, `diagnose_seapre`, `diagnose_tropopause`, `diagnose_vertical_velocity`, `diagnose_wet_bulb_potential_temperature`, `diagnose_cape_cin`, `diagnose_srh` |
| **Grids &amp; I/O** | Regular Gaussian (`F<N>`), Octahedral/Classic Reduced Gaussian (`O<N>`, `N<N>`), Regular Lat/Lon (`LL`), Lambert Conformal, Mercator, Polar Stereographic, Rotated Lat/Lon, GRIB2 export | `regular_latlon_grid`, `lambert_conformal_grid`, `mercator_grid`, `polar_stereographic_grid`, `rotated_latlon_grid`, `land_sea_mask_to_grid`, `to_grib`, `backend_info`, `doctor`, `capabilities` |

---

<a id="quick-start"></a>
## Quick Start

### Installation

```bash
pip install fullpos
```

Optional extras:

```bash
pip install "fullpos[grib]"   # cfgrib + eccodes for GRIB I/O
pip install "fullpos[io]"     # netCDF4 + h5netcdf
```

Control worker threads at runtime with `RAYON_NUM_THREADS=<N>` (defaults to physical/available cores).

### 1. Spectral Regridding &amp; Wind Synthesis

```python
import xarray as xr
from fullpos import Regridder, regrid, spectral_wind_synthesis

ds = xr.open_dataset(
    "path/to/model-level-o320.grib2",
    engine="cfgrib",
    backend_kwargs={
        "indexpath": "",
        "filter_by_keys": {"shortName": "t", "typeOfLevel": "hybrid"},
        "read_keys": ["gridType", "N", "pl", "numberOfPoints", "packingType"],
    },
)

# source_grid is inferred automatically from GRIB_gridType, GRIB_N, and GRIB_pl
out = regrid(ds["t"].isel(time=0), target_grid="O480", chunk_size=64)

regridder = Regridder.from_dataarray(ds["t"], target_grid="O480", chunk_size=64)
out2 = regridder.regrid_data_array(ds["t"].isel(time=0))
```

### 2. Horizontal &amp; Masked Surface Interpolation

```python
from fullpos import horizontal_interpolate, masked_surface_interpolate

q_f480 = horizontal_interpolate(
    model_ds,
    source_grid="N320",
    target_grid="F480",
    method="quadratic12_monotonic",  # or "bilinear", "quadratic12", "cubic_qm", "weno", "nearest", "average"
    polar_mode="slextpol",
    variables=["q"],
    chunks={"time": 1, "hybrid": 137},
)

sst_f480 = masked_surface_interpolate(
    sst_ds["sst"],
    land_sea_mask=lsm_src,
    source_grid="O320",
    target_grid="F480",
    kind="sea",
)
```

### 3. Vertical Interpolation &amp; Severe-Weather Diagnostics

```python
from fullpos import (
    diagnose_cape_cin,
    diagnose_msl,
    diagnose_relative_humidity,
    diagnose_srh,
    diagnose_tropopause,
    vertical_interpolate,
)

out_p = vertical_interpolate(
    ds,
    target="pressure",
    levels=[20000.0, 30000.0, 50000.0, 85000.0],
    variables=["t", "u", "v", "q"],
    chunks={"time": 1, "values": 10000},
    surface_pressure=surface_ds["sp"],
)

mslp = diagnose_msl(sp, orography_geopotential=z_sfc, temperature=t_ml)
rh = diagnose_relative_humidity(t_ml, q_ml, pressure=p_ml)
trop = diagnose_tropopause(t_ml, pressure=p_ml)
cape = diagnose_cape_cin(t_ml, q_ml, pressure=p_ml, parcel="most_unstable")
```

### 4. Spectral Filtering &amp; Helmholtz Decomposition

```python
from fullpos import helmholtz_decomposition, spectral_filter, spectral_filter_fused

smooth = spectral_filter(
    ds["t"].isel(time=0),
    grid="O320",
    ntrunc=159,
    chunk_size=64,
)

# Zero-intermediate fused NumPy kernel: FTDIR -> LEDIR -> weight -> LEINV -> FTINV
smooth_np = spectral_filter_fused(t_np, grid="O320", ntrunc=159, chunk_size=64)

helm = helmholtz_decomposition(u_gg, v_gg, grid="F480", ntrunc=319)
```

### 5. Diagnostics &amp; GRIB Export

```python
from fullpos import backend_info, doctor, to_grib

print(backend_info())
report = doctor()
assert report["ok"], report

to_grib(out, "t_o480.grib2", template="template_o480_t.grib2")
```

---

<a id="development--validation"></a>
## Development &amp; Validation

### Building from Source

```bash
pip install maturin
maturin develop --release

# Optional extras
pip install -e ".[grib]" --no-build-isolation
pip install -e ".[io]"   --no-build-isolation
pip install -e ".[dev]"  --no-build-isolation
pip install -e ".[docs]" --no-build-isolation
```

On macOS, local Rust checks can route Cargo targets through the APFS RAM-disk helper to avoid SSD wear:

```bash
CARGO_INCREMENTAL=0 RUSTFLAGS="-D warnings" \
  ./tools/with_ramdisk.sh cargo test --profile fast-test --workspace --exclude fullpos-py
```

> [!NOTE]
> PyPI packaging uses [`README_PYPI.md`](README_PYPI.md) via `readme = "README_PYPI.md"` in [`pyproject.toml`](pyproject.toml), while [`README.md`](README.md) and [`docs/`](docs/index.rst) are excluded from distributed wheels so published artifacts stay strictly minimal and binary-only.

### Documentation &amp; Validation Reports

- **Validation &amp; Parity Audit**: [`VALIDATION.md`](VALIDATION.md)
- **Domain Guides**: [`docs/horizontal.rst`](docs/horizontal.rst) · [`docs/spectral.rst`](docs/spectral.rst) · [`docs/filtering.rst`](docs/filtering.rst) · [`docs/vertical.rst`](docs/vertical.rst) · [`docs/grib.rst`](docs/grib.rst) · [`docs/implementation_status.rst`](docs/implementation_status.rst)

---

<a id="license--attribution"></a>
## License &amp; Attribution

Licensed under the **Apache License 2.0**. Original ECMWF / Météo-France OpenIFS
algorithms and attribution notices are preserved in [`extern/fullpos/NOTICE`](extern/fullpos/NOTICE)
and [`extern/fullpos/UPSTREAM_REVISION.txt`](extern/fullpos/UPSTREAM_REVISION.txt).
