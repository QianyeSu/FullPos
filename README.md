<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/QianyeSu/FullPos/main/docs/assets/fullpos-banner-dark.svg" />
    <img src="https://raw.githubusercontent.com/QianyeSu/FullPos/main/docs/assets/fullpos-banner.svg" alt="FullPOS — Pure-Rust ECMWF OpenIFS CY49R1 spectral, terrain-following eta-to-pressure, and HEALPix post-processing engine" width="580" />
  </picture>
</p>

<p align="center">
  <strong>Standalone Pure-Rust ECMWF OpenIFS CY49R1 <code>FULLPOS</code>, <code>ecTrans</code> &amp; <code>MIR</code> engine for Python.</strong><br />
  <sub>Spectral spherical harmonics (<code>T<sub>L</sub></code>), terrain-following <code>η</code> vertical post-processing, regular Gaussian &amp; nested HEALPix grids in a single ~4.6–6.5 MiB extension (<code>fullpos._fullpos_rs</code>, CI ceiling &le; 8 MiB) — zero Fortran, C, FIAT, <code>ecTrans</code>, OpenBLAS, or MPI runtime dependencies.</sub>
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
  <img src="https://img.shields.io/badge/Pure_Rust-OpenIFS_CY49R1-EA580C?style=flat-square" alt="Pure Rust OpenIFS CY49R1" />
  <a href="extern/fullpos/NOTICE"><img src="https://img.shields.io/badge/license-Apache--2.0-4B5563?style=flat-square" alt="License: Apache-2.0" /></a>
</p>

<p align="center">
  <a href="https://fullpos.readthedocs.io/en/latest/">Documentation</a> ·
  <a href="https://fullpos.readthedocs.io/en/latest/atlas.html">Architecture Atlas</a> ·
  <a href="#why-fullpos">Why FullPos</a> ·
  <a href="#whats-new-in-v041">v0.4.1 Highlights</a> ·
  <a href="#verified-performance-memory--parity">Benchmarks</a> ·
  <a href="#capabilities">Capabilities</a> ·
  <a href="#quick-start">Quick Start</a> ·
  <a href="#development--validation">Development</a> ·
  <a href="#license--attribution">License</a>
</p>

---

<a id="why-fullpos"></a>
## Why FullPos

- **Standalone ~4.6–6.5 MiB Binary Wheel**: Prebuilt **30** binary wheels for Python **3.10–3.15** across Linux `manylinux2014` (`x86_64` &amp; `aarch64`, `glibc >= 2.17`), macOS 11+ (`arm64` &amp; `x86_64`), and Windows (`x86_64`). Zero `gfortran`, `libopenblas`, `libfftw`, `ecTrans`, `FIAT`, or MPI runtime dependencies.
- **Authentic OpenIFS CY49R1 Numerics**: Direct Pure-Rust port verified across **375** golden and unmodified `gfortran` oracle checks (`0` outliers, `0.0` bit-exact to `<= 2.7e-13` rel in `float64`), resolving 5 legacy C/Fortran wrapper bugs (`RA = 6,371,229 m`, `RKAPPA = 2/7`, `APACHE` moist `GPRCP`, `SLEXTPOL` North Pole clamping, zero-initialized masked columns).
- **Up to 95.7× Faster &amp; −94.8% Peak Memory**: Zero-copy NumPy borrowing, GIL release (`detach_scoped` + `scoped_threads`), adaptive `rayon` multithreading, `faer` DGEMM Legendre transforms, `realfft` per-ring FFTs, rolling L2 zonal caches, and cache-resident column tiling.
- **Unified Grid &amp; Coordinate Ecosystem**: Spectral spherical harmonics (up to explicit transform limit `T_L` + Schmidt stretched / LAM E-zone), Gaussian grids (`F`/`N`/`O`), nested **HEALPix** (`quadtree` + SH), ORCA / Cubed-Sphere / LAEA / geostationary projections, xarray `.fp` accessor, Zarr v3 / Icechunk `O(1)` streaming, and companion [`gribx>=0.5.0`](https://github.com/skyborn-org/gribx) I/O.
- **Native `float32` &amp; `float64` End-to-End**: Full `f64` internal Legendre quadrature and thermodynamic recurrences with native `f32` I/O buffers (`~1e-8` relative accuracy at ~50% peak RSS).

---

<a id="whats-new-in-v041"></a>
## What's New in `v0.4.1`

- **Zero-Recompile Runtime Governance**:
  - `PlannerPolicy`: immutable policy controlling dynamic OS/cgroup/Slurm/PBS headroom (`0.70`), low-RAM host clamping (`32 GiB`), worker min budget (`64 MiB`), live RSS governor backoff/growth hysteresis, and shared-storage sizing — with zero-config `None` / `"auto"` defaults.
  - `RuntimeConfig`: process-wide &amp; context-managed `runtime_config()` control (plus `FULLPOS_*` env vars) over internal plan/thread-pool LRU capacities, FCT/tile/scratch limits, and numerical geometry tolerances.
- **Open Physical &amp; Diagnostic Parameters**:
  - `ThermodynamicConstants(..., top_pressure=0.1)`, `TropopauseConfig(lapse_rate=...)`, `CapeBounds`, `PtypeThresholds`, `storm_deviation`, `von_karman`, and finite-element Newton tolerances (`epsilon`, `max_epsilon_attempts`, `quad_newton_max_iters`) — keeping zero-config default hot paths bit-identical (`[-1.93%, +0.67%]` vs prior release).

```python
from fullpos import PlannerPolicy, ThermodynamicConstants, plan_stream_regrid, runtime_config

policy = PlannerPolicy(headroom_fraction=0.75, low_ram_ceiling_bytes=16 * 1024**3)
plan = plan_stream_regrid("era5_o320.zarr", target_grid="F480", max_mem="auto", policy=policy)

with runtime_config(plan_cache_capacity=64):
    thermo = ThermodynamicConstants(g=9.81, top_pressure=0.1)
```

---

<a id="verified-performance-memory--parity"></a>
## Verified Performance, Memory &amp; Parity

Measured on real **1979-01 ERA5 137-level** model data (`sh T639`, `reduced_gg N320` 542,080 columns → `F480` / 37 pressure levels) on a 40-core `x86_64` Linux HPC compute node (`glibc 2.17`, `RAYON_NUM_THREADS=28`, `OMP_NUM_THREADS=28`, fresh subprocesses, kernel `VmHWM`). Full raw numerical tables are archived in [`VALIDATION.md`](VALIDATION.md).

| Benchmark Workload (Real 1979-01 ERA5 137L) | Fortran / Baseline | Pure-Rust `fullpos` | Speedup / Memory | Parity vs Fortran |
| :--- | ---: | ---: | ---: | :--- |
| `horiz_q_mono_f64` (`N320 → F480`, 137L) | `27.09 s` warm / `6,953.5 MiB` | **`0.388 s`** / **`2,631.0 MiB`** | **`69.9×`** (`−62.2%` RSS) | `max_abs = 7.04e-16` |
| `vert_apache_f64` (`542,080 × 137L → 37P`) | `49.53 s` / `30,827.0 MiB` | **`0.795 s`** / **`3,116.7 MiB`** | **`62.3×`** (`−89.9%` RSS) | `u,v,q`: **`0.0` bit-exact** |
| `vert_apache_f32` (`542,080 × 137L → 37P`) | `50.70 s` / `32,113.2 MiB` | **`0.835 s`** / **`1,677.6 MiB`** | **`60.7×`** (**`−94.8%`** RSS) | `norm_rel <= 4.84e-8` |
| `vert_targets_f64` (`P / θ / H / PV`, 137L) | `85.53 s` / `13,879.3 MiB` | **`1.609 s`** / **`3,682.0 MiB`** | **`53.2×`** (`H` **`96×`**, `PV` **`293×`**) | `p_q,u,v,hao,has,pv`: **`0.0`** |
| Zarr v3 Out-of-Core Streaming (`O320 → F480`) | `—` | **`2.05 s`** / **`395.2–395.6 MiB`** | `O(1)` across 32→128 frames | `−75.8%` vs unthrottled |
| Golden &amp; `gfortran` Differential Suite | `—` | **375 / 375 PASS** | **`0`** unexpected `f64` outliers | `0.0` to `<= 2.7e-13` rel |

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/QianyeSu/FullPos/main/docs/assets/benchmarks-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/QianyeSu/FullPos/main/docs/assets/benchmarks.svg" />
    <img src="https://raw.githubusercontent.com/QianyeSu/FullPos/main/docs/assets/benchmarks.svg" alt="FullPos benchmarks: pure-Rust CY49R1 vs legacy Fortran wall-clock time, peak memory, and parity" width="100%" />
  </picture>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/QianyeSu/FullPos/main/docs/assets/pipeline-and-kernels-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/QianyeSu/FullPos/main/docs/assets/pipeline-and-kernels.svg" />
    <img src="https://raw.githubusercontent.com/QianyeSu/FullPos/main/docs/assets/pipeline-and-kernels.svg" alt="FullPos end-to-end ERA5 137L pipeline throughput, Phase 5 zero-loss kernels, and verification gates" width="100%" />
  </picture>
</p>

---

<a id="capabilities"></a>
## Capabilities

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
    RS --> S["fullpos-spectral (SUGAW/SULEG, faer DGEMM, realfft, FPFILTER, HEALPix SH)"]
    RS --> V["fullpos-vertical (APACHE/LESCALE, PP-chain, CAPE/CIN, SRH, MSF, PPTHPW)"]
    H --> C["fullpos-core (CY49R1 YOMCST/YOMSTA, PlannerPolicy, RuntimeConfig, Grids)"]
    S --> C
    V --> C
```

```text
rust/
  fullpos-core/        OpenIFS CY49R1 YOMCST/YOMSTA constants, FullposFloat (f32/f64), grids, PlannerPolicy & worker-pool planner
  fullpos-horizontal/  SUHOW/FPINT/WENO/LSM, 1st/2nd/FCT conservative, GridBoxStats, KNN/Voronoi/FE, Nabla, Arakawa-C, Cubed-Sphere, .fpw mmap, ESMF/SCRIP
  fullpos-spectral/    SUGAW/SULEG/SUPOL, faer DGEMM, realfft, FPFILTER, Helmholtz, Cesaro/KE, HEALPix SH, LAM + Boyd E-zone, Schmidt stretched, explicit ntrunc
  fullpos-vertical/    GPHPRE/GPGEO/GPRCP, APACHE/LESCALE (incl. 927 PORO1!=PORO2), PPM conservative, SL3D, ocean z/sigma/isopycnal, CAPE/SRH, MSF/vvel, open constants
  fullpos-py/          Single PyO3 extension module fullpos._fullpos_rs (GIL-free native exports)
src/fullpos/
  api.py               High-level xarray / NumPy regrid, horizontal, spectral, vertical & surface APIs (+ .fp accessor, Zarr streaming & planners)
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

Optional extras and companion pure-Rust GRIB I/O:

```bash
pip install "fullpos[io]"     # netCDF4 + h5netcdf
pip install "gribx>=0.5.0"    # pure-Rust GRIB1/GRIB2 reader & writer (optional companion)
```

Control worker threads at runtime with `RAYON_NUM_THREADS=<N>` (defaults to physical/available cores). For multi-process pools and low-RAM (`<= 32 GiB`) personal machines, use `plan_worker_pool(...)` / `plan_vertical_chunk_levels(...)` with optional `PlannerPolicy` to prevent RSS duplication, swap, and thread oversubscription.

### 1. Spectral Regridding &amp; Wind Synthesis

```python
import xarray as xr
from fullpos import Regridder, regrid, spectral_wind_synthesis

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

### 4. Vertical Calculus, Multi-Grid Mass Streamfunction &amp; Continuity Vertical Velocity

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

### 5. Out-of-Core Streaming, Bounded-Memory Accumulators &amp; Worker-Pool Planning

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

### 6. Spectral Filtering, HEALPix SH &amp; Helmholtz Decomposition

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

### 7. Diagnostics &amp; GRIB Export (`gribx>=0.5.0`)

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

# Optional extras
pip install -e ".[io]"   --no-build-isolation
pip install -e ".[dev]"  --no-build-isolation
pip install -e ".[docs]" --no-build-isolation
```

Run the Rust workspace test suite and Python tests:

```bash
RUSTFLAGS="-D warnings" cargo test --release --workspace --exclude fullpos-py
PYTHONDONTWRITEBYTECODE=1 python -B -m pytest --noconftest -p no:cacheprovider -q tests/
```

> [!NOTE]
> PyPI packaging uses [`README_PYPI.md`](README_PYPI.md) via `readme = "README_PYPI.md"` in [`pyproject.toml`](pyproject.toml), while [`README.md`](README.md) and [`docs/`](docs/index.rst) are excluded from distributed wheels so published artifacts stay strictly minimal and binary-only.

### Documentation &amp; Validation Reports

- **Web Portal &amp; Architecture Atlas**: [Read the Docs](https://fullpos.readthedocs.io/en/latest/) · [Interactive Atlas](https://fullpos.readthedocs.io/en/latest/atlas.html) · [`CHANGELOG.md`](CHANGELOG.md) · [`AGENTS.md`](AGENTS.md) · [`llms.txt`](llms.txt)
- **Validation &amp; Parity Audit**: [`VALIDATION.md`](VALIDATION.md)
- **Domain Guides**: [`docs/horizontal.rst`](docs/horizontal.rst) · [`docs/spectral.rst`](docs/spectral.rst) · [`docs/filtering.rst`](docs/filtering.rst) · [`docs/vertical.rst`](docs/vertical.rst) · [`docs/xarray.rst`](docs/xarray.rst) · [`docs/grib.rst`](docs/grib.rst) · [`docs/implementation_status.rst`](docs/implementation_status.rst)

---

<a id="license--attribution"></a>
## License &amp; Attribution

Licensed under the **Apache License 2.0**. Original ECMWF / Météo-France OpenIFS
algorithms and attribution notices are preserved in [`extern/fullpos/NOTICE`](extern/fullpos/NOTICE)
and [`extern/fullpos/UPSTREAM_REVISION.txt`](extern/fullpos/UPSTREAM_REVISION.txt).
