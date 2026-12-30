<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/QianyeSu/FullPos/main/docs/assets/fullpos-banner-dark.svg" />
    <img src="https://raw.githubusercontent.com/QianyeSu/FullPos/main/docs/assets/fullpos-banner.svg" alt="FullPOS — Pure-Rust ECMWF OpenIFS CY49R1 spectral, terrain-following eta-to-pressure, and HEALPix post-processing engine" width="580" />
  </picture>
</p>

<p align="center">
  <strong>Standalone Pure-Rust ECMWF OpenIFS CY49R1 / CY50R1 <code>FULLPOS</code>, <code>ecTrans</code> &amp; <code>MIR</code> engine for Python.</strong><br />
  <sub>Spectral spherical harmonics (<code>T<sub>L</sub></code>), terrain-following <code>η</code> vertical post-processing, CY49R1/CY50R1 atmospheric physics, regular Gaussian &amp; nested HEALPix grids in a single &le; 9.0 MiB extension (<code>8.68 MiB</code> Linux <code>x86_64</code> <code>cp312</code>, <code>fullpos._fullpos_rs</code>) — zero Fortran, C, FIAT, <code>ecTrans</code>, OpenBLAS, or MPI runtime dependencies.</sub>
</p>

<p align="center">
  <a href="https://pypi.org/project/fullpos/"><img src="https://img.shields.io/pypi/v/fullpos?style=flat-square&color=1D4ED8" alt="PyPI version" /></a>
  <a href="https://github.com/QianyeSu/FullPos/actions/workflows/ci.yml"><img src="https://github.com/QianyeSu/FullPos/actions/workflows/ci.yml/badge.svg" alt="CI" /></a>
  <a href="https://github.com/QianyeSu/FullPos/actions/workflows/security.yml"><img src="https://github.com/QianyeSu/FullPos/actions/workflows/security.yml/badge.svg" alt="Security Audit" /></a>
  <a href="https://github.com/QianyeSu/FullPos/actions/workflows/build-wheels.yml"><img src="https://github.com/QianyeSu/FullPos/actions/workflows/build-wheels.yml/badge.svg" alt="Build Wheels" /></a>
  <a href="https://fullpos.readthedocs.io/en/latest/"><img src="https://img.shields.io/badge/docs-Read_the_Docs-0D4F8B?style=flat-square" alt="Documentation on Read the Docs" /></a>
  <a href="https://pypi.org/project/fullpos/"><img src="https://img.shields.io/pypi/pyversions/fullpos?style=flat-square&color=0EA5E9" alt="Python versions" /></a>
  <a href="https://pypi.org/project/fullpos/#files"><img src="https://img.shields.io/badge/wheels-30_binary_wheels-0284C7?style=flat-square" alt="30 binary wheels" /></a>
  <img src="https://img.shields.io/badge/Linux_%C2%B7_macOS_%C2%B7_Windows-111827?style=flat-square" alt="Linux · macOS · Windows" />
  <img src="https://img.shields.io/badge/Pure_Rust-OpenIFS_CY49R1_%2F_CY50R1-EA580C?style=flat-square" alt="Pure Rust OpenIFS CY49R1 / CY50R1" />
  <a href="extern/fullpos/NOTICE"><img src="https://img.shields.io/badge/license-Apache--2.0-4B5563?style=flat-square" alt="License: Apache-2.0" /></a>
</p>

<p align="center">
  <a href="https://fullpos.readthedocs.io/en/latest/">Documentation</a> ·
  <a href="https://fullpos.readthedocs.io/en/latest/tutorials.html">Tutorials Gallery</a> ·
  <a href="https://fullpos.readthedocs.io/en/latest/atlas.html">Architecture Atlas</a> ·
  <a href="#why-fullpos">Why FullPos</a> ·
  <a href="#verified-performance-memory--parity">Benchmarks</a> ·
  <a href="#capabilities">Capabilities</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#development--validation">Development</a> ·
  <a href="CHANGELOG.md">Changelog</a> ·
  <a href="#license--attribution">License</a>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/QianyeSu/FullPos/main/docs/assets/fullpos-demo.gif" alt="FullPos overview — pure-Rust ECMWF OpenIFS CY49R1 post-processor" width="100%" />
</p>
<p align="center">
  <sub><i>30.00 s showcase film — <a href="https://github.com/QianyeSu/FullPos/blob/main/docs/assets/fullpos-promo.mp4">watch 1080p60 MP4 with soundtrack</a></i></sub>
</p>

---

<a id="why-fullpos"></a>
## Why FullPos

- **Standalone Binary Wheel (&le; 9.0 MiB CI Ceiling)**: Prebuilt **30** binary wheels for Python **3.10–3.15** across Linux `manylinux2014` (`x86_64` `8.68 MiB` &amp; `aarch64` `8.71 MiB`, `glibc >= 2.17`), macOS 11+ (`arm64` `7.94 MiB` &amp; `x86_64` `8.01 MiB`), and Windows (`x86_64` `8.60 MiB`). Zero `gfortran`, `libopenblas`, `libfftw`, `ecTrans`, `FIAT`, or MPI runtime dependencies.
- **Authentic OpenIFS CY49R1 / CY50R1 Numerics**: Direct Pure-Rust port verified across **698** Rust workspace release tests (incl. 23 `proptest` invariants @ 256 cases), **188** compiled CY49R1/CY50R1 Golden Reference parity tests across **16** suites (**21** version-pinned JSON fixtures, **3,494** Python tests passed on Linux/Windows and **3,493** on macOS `arm64`, `0` failed), plus a **44-kernel** OpenIFS parity/scaling/auto-slab gate (`ecTrans 1.6.2` CY50R1 sped up **`1.17×–11.16×`**, `GPCTY` **`1.45×`**, `GPPRS0D`+`GPPSIMRX` **`1.86×`** vs compiled Fortran at 40–52 threads), resolving 5 legacy C/Fortran wrapper bugs (`RA = 6,371,229 m`, `RKAPPA = 2/7`, `APACHE` moist `GPRCP`, `SLEXTPOL` North Pole clamping, zero-initialized masked columns).
- **Up to 95.7× Faster &amp; −94.8% Peak Memory**: Zero-copy NumPy borrowing, GIL release (`detach_scoped` + `scoped_threads`), adaptive `rayon` multithreading, `faer` DGEMM Legendre transforms, `realfft` per-ring FFTs, rolling L2 zonal caches, and cache-resident column tiling.
- **Unified Grid, Physics &amp; Dynamics Ecosystem**: Spectral spherical harmonics (up to explicit transform limit `T_L` + Schmidt stretched / LAM E-zone), `GPMASSCOR` &amp; global spherical Poisson/flux-divergence, CY49R1 `arpifs/adiab` hybrid dynamics (`GPGRXYB`/`GPGRGEO`/`GPGRP`/`GPCTY`/`GPPWC`/`GPTCO3`), CY50R1 VFE (`VERDERFE`/`VERINTS`) &amp; `LAQMLIMITER`/`TROPLEV`, all **17** `fullpos.physics` CY49R1/CY50R1 modules (incl. `RADVIS` visibility, 4-layer marine sea-fog, `ACRANEB`/`McICA`, `EQSAM4clim`, and Ko &amp; Bechtold 2024 `DIAG_TURB`/`SUEDRD` EDR), Gaussian (`F`/`N`/`O`), `irregular_latlon_grid`, nested **HEALPix** (`quadtree` + SH), ORCA / Cubed-Sphere / LFRic cubed-sphere (`CS-LFR-*`), **MIR 2.0** projections (`TransverseMercator`, `Albers`, `lambert_lam`, `LAEA`, `space_view`, `named_grid`, and `gridSpec` round-trips), xarray `.fp` accessor (via `fullpos.register_xarray_accessor()`), Zarr v3 / Icechunk `O(1)` streaming, and companion [`gribx>=0.5.0`](https://github.com/skyborn-org/gribx) I/O.
- **Runtime Governance &amp; Open Domain Constants**: Zero-recompile `PlannerPolicy` &amp; `RuntimeConfig` resource/cache governance alongside immutable, validated domain constant bundles across all vertical, dynamics, spectral mass-correction, and physics modules (`ThermodynamicConstants`, `HybridDynamicsConstants`, `MassCorrectionConstants`, `MoistThermoConstants`, `SurfaceLayerConstants`, `PblConstants`, `CloudFogConstants`, `IcingConstants`, `VisibilityThresholds`, `AerosolConstants`, `ConvectionConstants`, `ConvectionDiagConfig`, `GravityWaveConstants`, `EddyDiffusivityConstants`, `LandSurfaceConstants`, `Eqsam4ClimConstants`, `DryDepositionConstants`, `McicaConstants`, `UpperLevelEdrConstants`, `MultiLayerEdrConstants`, and companion `*Config`/`*Constants` bundles).
- **Native `float32` &amp; `float64` End-to-End**: Full `f64` internal Legendre quadrature, physics, and thermodynamic recurrences with native `f32` I/O buffers (`~1e-8` relative accuracy at ~50% peak RSS).

---

<a id="verified-performance-memory--parity"></a>
## Verified Performance, Memory &amp; Parity

Measured on real **1979-01 ERA5 137-level** model data (`sh T639`, `reduced_gg N320` 542,080 columns → `F480` / 37 pressure levels) on a 40-core `x86_64` Linux HPC compute node (`glibc 2.17`, `RAYON_NUM_THREADS=28`, `OMP_NUM_THREADS=28`, fresh subprocesses, kernel `VmHWM`). Full raw numerical tables are archived in [`VALIDATION.md`](VALIDATION.md).

| Benchmark Workload (Real 1979-01 ERA5 137L) | Fortran / Baseline | Pure-Rust `fullpos` | Speedup / Memory | Parity vs Fortran |
| :--- | ---: | ---: | ---: | :--- |
| `horiz_q_mono_f64` (`N320 → F480`, 137L) | `27.1 s` / `6.8 GiB` | **`0.28 s`** / **`2.6 GiB`** | **`95.7×`** (`−62%` RSS) | `max_abs = 7.0e-16` |
| `vert_apache_f64` (`542k × 137L → 37P`) | `49.5 s` / `30.1 GiB` | **`0.73 s`** / **`3.0 GiB`** | **`68.0×`** (`−90%` RSS) | `u,v,q`: **`0.0` bit-exact** |
| `vert_apache_f32` (`542k × 137L → 37P`, `f32`) | `50.7 s` / `32.1 GiB` | **`0.69 s`** / **`1.68 GiB`** | **`74.0×`** (**`−94.8%`** RSS) | `rel <= 4.8e-8` |
| `vert_targets_f64` (`P / θ / H / PV`, 137L) | `85.5 s` / `13.6 GiB` | **`1.61 s`** / **`3.6 GiB`** | **`53.2×`** (`PV` **`293×`**) | `H,PV`: **`0.0` bit-exact** |
| `spec_vordiv_f64` (`T639 → F480 u,v`, 137L) | `17.8 s` / `13.8 GiB` | **`1.01 s`** / **`5.8 GiB`** | **`17.7×`** (`−58%` RSS) | `rel <= 5.5e-12` |
| Zarr v3 Out-of-Core Streaming (`O320 → F480`) | `—` | **`2.05 s`** / **`395 MiB`** | `O(1)` 32→128 frames | `−75.8%` vs unthrottled |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/QianyeSu/FullPos/main/docs/assets/benchmarks-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/QianyeSu/FullPos/main/docs/assets/benchmarks.svg" />
    <img src="https://raw.githubusercontent.com/QianyeSu/FullPos/main/docs/assets/benchmarks.svg" alt="FullPos benchmarks: pure-Rust CY49R1 vs legacy Fortran wall-clock time and peak memory" width="100%" />
  </picture>
</p>

---

<a id="capabilities"></a>
## Capabilities

- **Atmospheric Physics (`fullpos.physics`, 17 CY49R1 / CY50R1 Modules)**: `moist_thermo` (`SATUR`/`CUADJTQ`/wet-bulb/LCL), `surface_layer` (`VEXCS`/`VUPDZ0`/`SPPCFL`/`VOSKIN`), `pbl` (PBL height, `VDFEIS`, Richardson, EDR, Ellrod CAT, microwave refractivity ducting, TOFD), `clouds_fog` (`CLDPP`, `FPICING`, `RADVIS` visibility, 4-layer marine sea-fog), `aerosol` (CAMS 550 nm optics, 532 nm lidar, sea-salt &amp; dust), `convection` (`FPCINCAPE`, EDMF PBL, updraft/downdraft, `CULIGHT`/`CULINOX`), `gravity_wave` (SSO drag &amp; spectral GWD), `eddy_diffusivity` (`FPEDRD_LL`/`VDFEXCU`), `radiation_microphysics` (`COS_SZA`/effective radii/`AER_CLD`), `surface_blending` (`VDFVINT`/`VDFFBLEND`), `supersat` (`SUPSAT`/`CLOUD_SATADJ`), `land_surface`, `aerosol_deposition` (`EQSAM4clim`/dry deposition), `cloud_optics` (`ACRANEB`/`ACRANEB2`), `mcica` (`McICA`), `meteofrance_diag` (`DPRECIPS_XFU`), and `turbulence_edr` (2024 `DIAG_TURB` CAT/MWT &amp; 3-layer `SUEDRD`) — all with `O(ncol)` streaming and runtime `*Constants`.
- **CY49R1 `arpifs/adiab` Hybrid Dynamics, CY50R1 VFE &amp; `GPMASSCOR`**: `diagnose_gphpre_extended`, `diagnose_gpgrxyb`, `diagnose_gpgrgeo`, `diagnose_gpgrp`, fused `diagnose_geopotential_gradient` / `diagnose_pressure_gradient_force`, `diagnose_gpcty`, `diagnose_gppwc`, `diagnose_gptco3`, `StreamingColumnTracerAccumulator`, `verderfe` / `verints` (CY50R1 VFE), `apply_qm_limiter` (`LAQMLIMITER`), `diagnose_gpmasscor`, `solve_spherical_poisson`, and `spectral_flux_divergence`.
- **Spectral, Horizontal, Vertical, Ocean &amp; Streaming**: `ecTrans` global/LAM/Schmidt/HEALPix transforms, `MIR 2.0` conservative (`FCT`/`CAAS`) &amp; unstructured (`KNN` with deterministic tie-breaking, `Voronoi`, 3D ellipsoid `FE`, `Restructure`, CSR `weight_prune_epsilon`) regridding across 9 `ProjectedGrid` projections (`TransverseMercator`, `Albers`, `lambert_lam`, `LAEA`, `space_view`), `irregular_latlon_grid`, LFRic cubed-sphere, and `gridSpec` (`from_grid_spec`/`to_grid_spec`), spherical FVM `nabla_*`, `APACHE`/`LESCALE`/`927`/PPM/SL3D vertical remapping, ocean `z`/`sigma`/`isopycnal` &amp; Arakawa-C staggered operators, and `PlannerPolicy` / `RuntimeConfig` zero-swap Zarr v3 streaming.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/QianyeSu/FullPos/main/docs/assets/capabilities-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/QianyeSu/FullPos/main/docs/assets/capabilities.svg" />
    <img src="https://raw.githubusercontent.com/QianyeSu/FullPos/main/docs/assets/capabilities.svg" alt="FullPos CY49R1 capabilities across horizontal, spectral, vertical, and grid domains" width="100%" />
  </picture>
</p>

---

<a id="architecture"></a>
## Architecture

```mermaid
flowchart LR
    PY["Python API (xarray / NumPy / Zarr / gribx)"] --> RS["fullpos._fullpos_rs (PyO3, GIL-free)"]
    RS --> H["fullpos-horizontal (SUHOW, FPINT, WENO, Masks, MIR, HEALPix, Projections)"]
    RS --> P["fullpos-physics (17 CY49R1/CY50R1 Modules: Thermo, PBL, Clouds/McICA, Aerosol/EQSAM, Conv, GWD, EDR)"]
    RS --> S["fullpos-spectral (SUGAW/SULEG, faer DGEMM, realfft, FPFILTER, HEALPix SH, GPMASSCOR, Poisson)"]
    RS --> V["fullpos-vertical (APACHE/LESCALE, adiab GPHPRE/GPCTY/GPGRP, CY50R1 VFE, PP-chain, CAPE/SRH, MSF)"]
    H --> C["fullpos-core (CY49R1/CY50R1 YOMCST/YOMSTA, PlannerPolicy, RuntimeConfig, Grids)"]
    P --> C
    S --> C
    V --> C
```

```text
rust/
  fullpos-core/        OpenIFS CY49R1/CY50R1 YOMCST/YOMSTA constants, FullposFloat (f32/f64), grids, PlannerPolicy & worker-pool planner
  fullpos-horizontal/  SUHOW/FPINT/WENO/LSM, 1st/2nd/FCT conservative, GridBoxStats, KNN/Voronoi/FE, Nabla, Arakawa-C, Cubed-Sphere, .fpw mmap, ESMF/SCRIP
  fullpos-physics/     17 CY49R1/CY50R1 modules: moist_thermo, surface_layer, pbl, clouds_fog, aerosol, convection, gravity_wave, eddy_diffusivity, radiation_microphysics, surface_blending, supersat, land_surface, aerosol_deposition, cloud_optics, mcica, meteofrance_diag, turbulence_edr
  fullpos-spectral/    SUGAW/SULEG/SUPOL, faer DGEMM, realfft, FPFILTER, Helmholtz, Cesaro/KE, HEALPix SH, LAM + Boyd E-zone, Schmidt stretched, GPMASSCOR, spherical Poisson/flux-div
  fullpos-vertical/    GPHPRE/GPGEO/GPRCP, adiab (GPGRXYB/GPGRGEO/GPGRP/GPCTY/GPPWC/GPTCO3), CY50R1 VFE & LAQMLIMITER, APACHE/LESCALE (927), PPM conservative, SL3D, ocean, CAPE/SRH, MSF/vvel, open constants
  fullpos-py/          Single PyO3 extension module fullpos._fullpos_rs (GIL-free native exports)
src/fullpos/
  api.py               High-level xarray / NumPy regrid, horizontal, spectral, vertical & surface APIs (+ .fp accessor via fullpos.register_xarray_accessor(), Zarr streaming & planners)
  physics.py           PEP 562 lazy public facade for all 17 CY49R1/CY50R1 atmospheric physics modules, sea-fog/visibility, and domain constants
  mass_correction.py   CY49R1 GPMASSCOR surface-pressure mass conservation, solve_spherical_poisson, spectral_flux_divergence & MassCorrectionConstants
  _fullpos_rs.pyi      PEP 561 static type stubs (py.typed)
  _ectrans.py          Thin shim forwarding spectral & horizontal kernels to fullpos._fullpos_rs
  _vertical_native.py  Thin shim forwarding vertical kernels to fullpos._fullpos_rs
tools/archive/         Archived Meson/C/Fortran glue (differential oracle only; excluded from wheels)
```

---

<a id="quick-start"></a>
## Quick Start

### Installation

```bash
pip install fullpos
```

Optional extras for I/O, GRIB, Zarr streaming, Dask, SciPy sparse weights, and Pint units:

```bash
pip install "fullpos[all]"    # io + grib + zarr + dask + scipy + units
pip install "fullpos[io]"     # netCDF4 + h5netcdf
pip install "fullpos[grib]"   # pure-Rust GRIB1/GRIB2 reader & writer (gribx>=0.5.0)
pip install "fullpos[zarr]"   # Zarr v3 out-of-core streaming (zarr>=3)
pip install "fullpos[dask]"   # Dask lazy array support (dask[array])
pip install "fullpos[scipy]"  # SciPy sparse weights interop
pip install "fullpos[units]"  # Pint + pint-xarray physical unit awareness
```

Control worker threads at runtime with `RAYON_NUM_THREADS=<N>` (defaults to physical/available cores). For multi-process pools and low-RAM (`<= 32 GiB`) personal machines, use `plan_worker_pool(...)` / `plan_vertical_chunk_levels(...)` with optional `PlannerPolicy` to prevent RSS duplication, swap, and thread oversubscription.

### Verifying GitHub Release Assets

Each tagged release publishes GitHub Artifact Attestations (SLSA build provenance) alongside `SHA256SUMS.txt` for all binary wheels. To verify a wheel downloaded from [GitHub Releases](https://github.com/QianyeSu/FullPos/releases):

```bash
# Verify cryptographic SLSA build provenance with GitHub CLI
gh attestation verify fullpos-*.whl --repo QianyeSu/FullPos
gh attestation verify SHA256SUMS.txt --repo QianyeSu/FullPos

# Verify SHA-256 checksums against SHA256SUMS.txt
sha256sum -c SHA256SUMS.txt
```

If you downloaded only a single wheel alongside `SHA256SUMS.txt`, pass `--ignore-missing` (`sha256sum -c --ignore-missing SHA256SUMS.txt`).

### Verify Installation

Run the packaged runtime health check from any directory (no repository checkout required):

```bash
fullpos doctor
python -m fullpos doctor
fullpos doctor --json
```

### Synthetic Quick Start (No External Data Required)

Copy-paste and run immediately after `pip install fullpos` using the built-in offline synthetic dataset (only `numpy`, `xarray`, and `fullpos`):

```python
import numpy as np
import fullpos
from fullpos import Regridder, example_dataset, regrid

# Build a deterministic global synthetic dataset on a regular F8 Gaussian grid (16 x 32)
ds = example_dataset("F8")
da = ds["t"]

# 1. One-shot spectral regrid and reusable Regridder (F8 -> F16)
out = regrid(da, source_grid="F8", target_grid="F16")
regridder = Regridder("F8", "F16")
out2 = regridder.regrid_data_array(da)
assert out.shape == (32, 64) and np.allclose(out.values, out2.values)

# 2. Explicitly register .fp (import fullpos stays lazy) and chain operations
fullpos.register_xarray_accessor()
filtered = da.fp.regrid("F16", source_grid="F8").fp.spectral_filter(7, grid="F16")
assert filtered.shape == (32, 64) and np.isfinite(filtered.values).all()
```

---

<a id="optional-recipes"></a>
## Optional Recipes (GRIB2, Zarr &amp; ERA5 Datasets)

The recipes below illustrate production workflows on real ERA5 model-level datasets and require optional dependencies (`gribx>=0.5.0` for GRIB2 I/O or `zarr` for out-of-core Zarr streaming) plus local data files.

### 1. Spectral Regridding from GRIB2 (Optional: requires `gribx>=0.5.0` &amp; GRIB2 file)

```python
import xarray as xr
from fullpos import Regridder, regrid

ds = xr.open_dataset(
    "path/to/model-level-o320.grib2",
    engine="gribx",
    backend_kwargs={
        "filter_by_keys": {"shortName": "t", "typeOfLevel": "hybrid"},
    },
)

# source_grid is inferred automatically from GRIB_gridType, GRIB_N, and GRIB_pl
out = regrid(ds["t"].isel(time=0), target_grid="O480", chunk_size=64)

regridder = Regridder.from_dataarray(ds["t"], target_grid="O480", chunk_size=64)
out2 = regridder.regrid_data_array(ds["t"].isel(time=0))
```

### 2. Horizontal &amp; Masked Surface Interpolation (Optional: requires model-level &amp; SST datasets)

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

### 3. Vertical Interpolation &amp; Severe-Weather Diagnostics (Optional: requires hybrid-level dataset)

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

### 4. Vertical Calculus, Multi-Grid Mass Streamfunction &amp; Continuity Vertical Velocity (Optional: requires hybrid-level dataset)

```python
from fullpos import (
    ThermodynamicConstants,
    column_cumsum,
    mass_streamfunction,
    vertical_velocity,
)

# Prefix-free cumulative pressure-weighted integral (top-down or bottom-up)
cumsum_q = column_cumsum(
    ds["q"],
    hybrid_coefficients=(ak, bk),
    surface_pressure=surface_ds["sp"],
    direction="top_down",
    level_location="full",
)

# Native 7-grid overturning mass streamfunction (Hadley / Walker) without 3D horizontal regridding
psi_hadley = mass_streamfunction(
    ds["v"],
    grid="O320",
    axis="meridional",
    hybrid_coefficients=(ak, bk),
    surface_pressure=surface_ds["sp"],
    target_pressures=[100000.0, 85000.0, 50000.0, 20000.0],
)

# Continuity-equation vertical velocity (omega / w / sigma_dot) from (u, v) or divergence
omega = vertical_velocity(
    u=ds["u"],
    v=ds["v"],
    grid="F480",
    ntrunc=639,  # explicit Gaussian ntrunc up to transform limit (None defaults to grid.n - 1)
    hybrid_coefficients=(ak, bk),
    surface_pressure=surface_ds["sp"],
    output="omega",
    constants=ThermodynamicConstants(g=9.81),  # optional YOMCST field override
)
```

### 5. Out-of-Core Zarr Streaming, Bounded-Memory Accumulators &amp; Worker-Pool Planning (Optional: requires `zarr` &amp; Zarr store)

```python
from concurrent.futures import ProcessPoolExecutor
from fullpos import (
    StreamingBudgetAccumulator,
    plan_stream_regrid,
    plan_vertical_chunk_levels,
)

# Cross-chunk vertical streaming (zero 3D temp buffers) + co-sized zero-swap worker pool
acc = StreamingBudgetAccumulator.hybrid(ak, bk, surface_ds["sp"])
pool_plan = plan_vertical_chunk_levels(acc, task_count=16, max_mem="auto")

with pool_plan.env_guard():
    with ProcessPoolExecutor(**pool_plan.executor_kwargs()) as pool:
        ...

# Inspect and execute adaptive Zarr v3 / Icechunk streaming regridding
plan = plan_stream_regrid("era5_o320.zarr", target_grid="LL0.25", max_mem="auto", output_store="out.zarr")
ds_out = plan.execute()
```

### 6. Spectral Filtering, HEALPix SH &amp; Helmholtz Decomposition (Optional: requires Gaussian grid fields)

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

helm = helmholtz_decomposition(u_gg, v_gg, grid="F480", ntrunc=639)
```

### 7. Diagnostics &amp; GRIB2 Export (Optional: requires `gribx>=0.5.0`)

```python
import gribx
from fullpos import backend_info, doctor

print(backend_info())
report = doctor()
assert report["ok"], report

# Template-free pure-Rust GRIB2 write, multi-message template cloning, or streaming GribWriter
# (stale CF-1.8 grid_mapping/CRS coords from cf_grid_mapping=True are cleared on horizontal regrid;
# compressed .grib2.gz/.zst/.zip/.tar inputs and GribCatalog queries feed directly into fullpos)
gribx.to_grib(out, "t_o480.grib2", packing="ccsds")
with gribx.GribWriter("t_o480_stream.grib2", packing="ccsds") as writer:
    writer.write_array(out)
```

---

<a id="development--validation"></a>
## Development &amp; Validation

### Building from Source

```bash
pip install maturin
maturin develop --release

# Optional extras (dev includes pytest, ruff, mypy, and pre-commit)
pip install -e ".[io]"   --no-build-isolation
pip install -e ".[dev]"  --no-build-isolation
pip install -e ".[docs]" --no-build-isolation

# Install local git hooks (pre-commit + pre-push) and verify on all files
pre-commit install
pre-commit run --all-files
```

Run the Rust workspace tests, Python tests, and local lint/format/typing/guardrail checks:

```bash
RUSTFLAGS="-D warnings" cargo test --release --workspace --exclude fullpos-py
PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest --noconftest -p no:cacheprovider -q tests/
cargo fmt --all -- --check
ruff check --no-cache src/fullpos tests tools docs/conf.py
ruff format --check --no-cache src/fullpos tests tools docs/conf.py
PYTHONDONTWRITEBYTECODE=1 python3 -B -m mypy --config-file pyproject.toml --python-version 3.10 --no-incremental --cache-dir=/dev/null src/fullpos tools
PYTHONDONTWRITEBYTECODE=1 python3 -B -m mypy --config-file pyproject.toml --python-version 3.12 --no-incremental --cache-dir=/dev/null src/fullpos tools
PYTHONDONTWRITEBYTECODE=1 python3 -B tools/check_ci_guardrails.py
```

> [!NOTE]
> PyPI packaging uses [`README_PYPI.md`](README_PYPI.md) via `readme = "README_PYPI.md"` in [`pyproject.toml`](pyproject.toml), while [`README.md`](README.md) and [`docs/`](docs/index.rst) are excluded from distributed wheels so published artifacts stay strictly minimal and binary-only.

### Documentation &amp; Validation Reports

- **Web Portal &amp; Architecture Atlas**: [Read the Docs](https://fullpos.readthedocs.io/en/latest/) · [Tutorials Gallery](https://fullpos.readthedocs.io/en/latest/tutorials.html) · [Interactive Atlas](https://fullpos.readthedocs.io/en/latest/atlas.html) · [`CHANGELOG.md`](CHANGELOG.md) · [`AGENTS.md`](AGENTS.md) · [`llms.txt`](llms.txt)
- **Validation &amp; Parity Audit**: [`VALIDATION.md`](VALIDATION.md)
- **Domain Guides**: [`docs/horizontal.rst`](docs/horizontal.rst) · [`docs/spectral.rst`](docs/spectral.rst) · [`docs/filtering.rst`](docs/filtering.rst) · [`docs/vertical.rst`](docs/vertical.rst) · [`docs/physics.rst`](docs/physics.rst) · [`docs/xarray.rst`](docs/xarray.rst) · [`docs/grib.rst`](docs/grib.rst) · [`docs/implementation_status.rst`](docs/implementation_status.rst)

---

<a id="license--attribution"></a>
## License &amp; Attribution

Licensed under the **Apache License 2.0**. Original ECMWF / Météo-France OpenIFS
algorithms and attribution notices are preserved in [`extern/fullpos/NOTICE`](extern/fullpos/NOTICE)
and [`extern/fullpos/UPSTREAM_REVISION.txt`](extern/fullpos/UPSTREAM_REVISION.txt).
