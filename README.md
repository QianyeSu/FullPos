# fullpos

Standalone Pure-Rust + Python package implementing authentic **ECMWF OpenIFS CY49R1**
`FULLPOS` and `ecTrans` horizontal interpolation, spherical harmonic transforms,
spectral filtering, and vertical post-processing.

- **100% standalone single compiled extension (`fullpos._fullpos_rs`)**: built with
  Rust + PyO3 + `maturin` — **zero** external Fortran, C, FIAT, `ecTrans`, OpenBLAS,
  MSYS2, or `skyborn-*` runtime dependencies.
- **Authentic ECMWF OpenIFS CY49R1 numerics**: ported directly from OpenIFS CY49R1
  (`extern/fullpos/upstream/`, synced from `ecmwf-ifs/openifs` `main`
  `@60b955f06c73975bb7e60e8b82ead5be81c08d31`), verified to `< 1e-12` (often bit-exact
  `0.0`) against production Fortran `FULLPOS` / `ecTrans`.
- **Native `float32` & `float64` execution**: zero-copy NumPy borrowing, GIL release
  (`py.detach`), `rayon` multi-threading, `faer` DGEMM Legendre transforms, `realfft`
  per-ring zonal FFTs, bounded LRU plan caches, and cache-resident column tiling.

---

## Verified Performance, Memory & Accuracy (Real 1979-01 ERA5 137-Level Compute-Node Benchmark)

Measured on `gdou_sugon` `compute13` (40 cores, `OMP_NUM_THREADS=28`,
`RAYON_NUM_THREADS=28`, `OPENBLAS_NUM_THREADS=1`, fresh subprocesses, kernel
`VmHWM`) comparing standalone Pure-Rust `fullpos` against production Fortran /
`ecTrans` `fullpos` on real 1979-01-01 02:00 UTC ERA5 137-level GRIB data
(`sh T639` `t`/`vo`/`d`/`lnsp`, `reduced_gg N320` 542,080-pt `q`):

| Benchmark Case (Real 1979-01 ERA5 137L) | Accuracy vs Fortran (`max_abs` / `rmse` / `norm_rel`, `finite_eq`) | Wall Time: Fortran -> Rust (Speedup) | Peak RSS `VmHWM`: Fortran -> Rust (Reduction) |
|---|---|---|---|
| `horiz_q_mono_f64` (`N320->F480`, 137L) | `7.04e-16` / `6.02e-18` / `3.27e-14`, `True` | cold `24.89s -> 0.509s` (**48.9x**); warm `27.09s -> 0.388s` (**69.9x**) | `6,953.5 -> 2,631.0 MiB` (**-62.2%**) |
| `horiz_q_mono_f32` (`N320->F480`, native `f32`) | `9.31e-10` / `8.98e-11` / `4.32e-8`, `True` | cold `19.79s -> 0.534s` (**37.0x**); warm `19.82s -> 0.381s` (**52.0x**) | `7,234.8 -> 1,385.3 MiB` (**-80.9%**) |
| `spec_t_f64` (`T639->F480`, 137L) | `2.81e-12 K` / `2.14e-13 K` / `9.00e-15`, `True` | cold `14.77s -> 1.095s` (**13.5x**); warm `8.17s -> 0.540s` (**15.1x**) | `7,471.5 -> 3,304.5 MiB` (**-55.8%**) |
| `spec_t_f32` (`T639->F480`, native `f32`) | `1.53e-5 K` / `6.20e-6 K` / `4.88e-8`, `True` | cold `10.03s -> 1.012s` (**9.9x**); warm `8.61s -> 0.478s` (**18.0x**) | `7,687.4 -> 2,123.6 MiB` (**-72.4%**) |
| `spec_vordiv_f64` (`T639->F480`, 137L `u,v`) | `RA`-rescaled `u`: `9.52e-10`/`1.45e-11`/`5.47e-12`; `v`: `6.32e-10`/`5.74e-12`/`5.09e-12`, `True` | cold `24.42s -> 1.660s` (**14.7x**); warm `17.82s -> 1.197s` (**14.9x**) | `14,128.8 -> 5,645.1 MiB` (**-60.0%**) |
| `spec_vordiv_f32` (`T639->F480`, native `f32`) | `RA`-rescaled `u`: `7.63e-6`/`5.92e-7`/`4.38e-8`; `v`: `3.82e-6`/`2.66e-7`/`3.08e-8`, `True` | cold `26.24s -> 1.557s` (**16.8x**); warm `19.35s -> 1.239s` (**15.6x**) | `14,562.6 -> 3,302.0 MiB` (**-77.3%**) |
| `vert_apache_f64` (`542,080x137L->37P`, `t,u,v,q`) | `t`: `1.71e-13 K` (`5.41e-16`); `u,v,q`: **`0.0` bit-exact**, `True` | `49.53s -> 0.795s` (**62.3x**) | `30,827.0 -> 3,116.7 MiB` (**-89.9%**) |
| `vert_apache_f32` (`542,080x137L->37P`, native `f32`) | `t`: `1.53e-5 K` (`4.84e-8`), `u`: `7.55e-6`, `v`: `3.81e-6`, `q`: `9.31e-10`, `True` | `50.70s -> 0.835s` (**60.7x**) | `32,113.2 -> 1,677.6 MiB` (**-94.8%**) |
| `vert_targets_f64` (`542,080x137L`, `P/theta/H/PV`) | `p_t`: `1.71e-13 K`; `p_q,p_u,p_v,hao_p,has_p,pv_p`: **`0.0` bit-exact**; `th_p`: `RKAPPA=2/7` fix, `True` | `85.53s -> 1.609s` (**53.2x**) [`P` 38x, `theta` 42x, `H` 96x, `PV` **293x**] | `13,879.3 -> 3,682.0 MiB` (**-73.5%**) |

**Verification Gates (Phases 1–4 Verified on `compute13`)**:
- Standalone Pure-Rust wheel: **`2.333 MiB` compressed / `8.077 MiB` uncompressed** (`LDD_ZERO_FORTRAN_BLAS_DEPS_OK=1` — zero Fortran/BLAS/LAPACK/FFTW/ecTrans/FIAT/MPI dependencies; `70` PyO3 exports: `_ectrans=40`, `_vertical_native=30`).
- Pure-Rust workspace offline release unit tests (40-core parallel): **80/80 PASS**, 0 warnings (`5 core + 26 horizontal + 22 spectral + 27 vertical`).
- Full Python suite (`pytest --noconftest tests/`): **262 passed, 0 failed, 12 skipped** (`46.63 s`; 10 fresh-subprocess submodule imports, 0 circular imports).
- Differential parity audits:
  - 270-array Phase 2 Fortran/`ecTrans` golden audit: **`UNEXPECTED_F64_OUTLIERS=0`**, **`GOLDEN_AUDIT_PASS=1`**.
  - Phase 3A/3C/3D unmodified CY49R1 Fortran oracle (`fpint4x`, `fpfilter`, `pppmer`, `gprh`, `ppgeop`): **`PHASE3_FORTRAN_PARITY_PASS=1`** (`<= 2.22e-16` relative).
  - Phase 4A/4B/4C unmodified CY49R1 Fortran oracle (`seapre`, `troplev`, `ppvvel`, `ppthpw`, `fpcincape`, `fpcica`, `fpstrmm`+`fpsrh`, `fpuv2kp`/`fptensor`/`specnorm`, `laqmlimiter`): **83/83 PASS (`PHASE4_FORTRAN_PARITY_PASS=1`, `0.000e+00 .. 2.73e-13`)**.
- **Real End-to-End `ERA5_Mass_Adjustment_N320_FullPos.py` Benchmark (`compute13`, 2 consecutive 1979-01 hours `03:00` & `04:00`, `single` precision, `F480`/`T639`, `Hadley_MSF=1`)**:
  - **`rust_w0`** (1 proc, `RAYON=28`): **`54.63 s/hr` warm (`1,582 h/day`)**, `59.80 s` cold, `128.25 s` total, **`21,081.1 MiB` (`20.6 GiB`)**, zero `libgomp` fork deadlocks.
  - vs `fortran_w0` (1 proc, `OMP=28`): `113.32 s/hr` warm (`762 h/day`), `24,489.9 MiB` -> **2.26x faster overall** (FullPos stages **6.34x** warm, `q` regrid **42.2x**), **-13.9% peak RAM**.
  - vs `fortran_w10` (23 procs, `workers=10`, `OMP=1`): `63.84 s/hr` warm (`1,353 h/day`), `33,241.4 MiB` `tree_PSS` -> **1.21x faster overall** (**1.17x** warm), **-36.6% `tree_PSS`** (`-84.6%` summed RSS), `1` vs `23` processes.
- Resolved **5 legacy C/Fortran/wrapper bugs** (see [`VALIDATION.md`](VALIDATION.md) for root causes).

---

## Architecture

```text
rust/
  fullpos-core/        OpenIFS CY49R1 YOMCST/YOMSTA constants, FullposFloat (f32/f64), GaussianGridSpec
  fullpos-horizontal/  SUHOW1/SUHOW2/SUHOX1, FPINT4/FPINT12/FPAVG/FPNEAR, monotonic & masked plans
  fullpos-spectral/    SUGAW/SULEG/SUPOL, faer DGEMM LEINV/LEDIR, realfft FTINV/FTDIR, VDTUV/UVTVD/SPNSDE/FSC
  fullpos-vertical/    GPHPRE/GPGEO/GPRCP/GPTET/GPPVO, PP-chain, PPLETA/PPLTETA/PPLTP/PPLTW/FPPS, APACHE/LESCALE
  fullpos-py/          Single PyO3 extension module fullpos._fullpos_rs (split by domain)
src/fullpos/
  _ectrans.py          Thin compatibility shim forwarding to fullpos._fullpos_rs
  _vertical_native.py  Thin compatibility shim forwarding to fullpos._fullpos_rs
  ...                  xarray/NumPy public APIs, GRIB I/O, diagnostics
legacy/                Archived v0.1 Meson/C/Fortran glue (differential oracle only; excluded from wheels)
```

---

## Installation & Development

### Standard Installation (Standalone Wheel or Source)

```bash
pip install maturin
maturin develop --release
```

Optional extras:

```bash
pip install -e ".[grib]" --no-build-isolation   # cfgrib + eccodes for GRIB I/O
pip install -e ".[io]"   --no-build-isolation   # netCDF4 + h5netcdf
pip install -e ".[docs]" --no-build-isolation   # Sphinx documentation
```

### Local macOS Zero-SSD-TBW RAM-Disk Workflow

All local macOS Cargo builds should route `CARGO_TARGET_DIR` and `TMPDIR` through
the APFS RAM disk helper `tools/with_ramdisk.sh` (`/Volumes/CargoRAM/fullpos-target`,
never creating `target/` on SSD):

```bash
CARGO_INCREMENTAL=0 RUSTFLAGS="-D warnings" \
  ./tools/with_ramdisk.sh cargo test --profile fast-test --workspace --exclude fullpos-py

PYO3_PYTHON=$(which python3) CARGO_INCREMENTAL=0 RUSTFLAGS="-D warnings" \
  ./tools/with_ramdisk.sh cargo check --profile fast-test --workspace
```

### HPC / CentOS 7 (`glibc 2.17`, e.g. `gdou_sugon`) Compute-Node Workflow

Sync to the compute staging area (ordinary non-root SSH alias, zero proxy, optional
`--vendor` bundle for air-gapped compute nodes) and build/verify strictly on a
compute node into an isolated staging venv:

```bash
./tools/sync_to_sugon.sh --vendor
# Run tools/pbs_build_test.pbs (or direct compute-node shell) with FULLPOS_RUN_PYTEST=1
```

---

## Quick Usage

### Spectral Regridding & Wind Synthesis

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

# source_grid is inferred automatically from GRIB_gridType, GRIB_N, and GRIB_pl.
out = regrid(ds["t"].isel(time=0), target_grid="O480", chunk_size=64)

regridder = Regridder.from_dataarray(ds["t"], target_grid="O480", chunk_size=64)
out2 = regridder.regrid_data_array(ds["t"].isel(time=0))
```

### Horizontal Interpolation (`FPINT4`, `FPINT12`, `FPNEAR`, `FPAVG`)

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

Supported methods: `"bilinear"` (`FPINT4`), `"quadratic12"` (`FPINT12`),
`"quadratic12_monotonic"` (`FPINT12` with `LDMONO`), `"nearest"` (`FPNEAR`), and
`"average"` (`FPAVG`).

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

Supported targets: `"pressure"` (`APACHE` + optional `lescale=True` and
`target_surface_pressure=...`), `"model_level"` (including CY49R1 `CDCONF='M'`
exact identity when source/target hybrid coefficients match),
`"potential_temperature"` (`GPTET`/`PPLTETA`), `"temperature"` (CY49R1 `PPLTW`/`FPPS`),
`"height_above_orography"`, `"height_above_sea"`, `"flight_level"`,
`"potential_vorticity"` (`PPLTP` + auto-diagnosed `GPPVO`), and `"eta"` (`PPLETA`).

### Spectral Filtering

```python
from fullpos import spectral_filter, generic_spectral_filter

smooth = spectral_filter(ds["t"].isel(time=0), grid="O320", ntrunc=159, chunk_size=64)
```

### GRIB Output & Diagnostics

```python
from fullpos import backend_info, doctor, to_grib

print(backend_info())
report = doctor()
assert report["ok"], report

to_grib(out, "t_o480.grib2", template="template_o480_t.grib2")
```

---

## Phase 3 Completed Pure-Rust CY49R1 Capabilities (3A–3E)

All Phase 3 domains are implemented natively in Rust and re-exported at top level (`fullpos`) and via `fullpos.api`:

- **Phase 3A — Masked Surface / SST Interpolation (`SUHOWLSM` + `FPINT4X`)**:
  - PyO3 (`fullpos._ectrans`): `fpint4x_kernel`, `horizontal_masked_regular_kernel`, `horizontal_masked_regular_kernel_batch`.
  - Python (`fullpos`): `fpint4x_kernel`, `horizontal_masked_regular_kernel`, `horizontal_masked_regular_kernel_batch`, plus mask-aware `horizontal_interpolate(..., source_mask=..., target_mask=..., fallback_radius=...)` across all 4 methods (`bilinear`, `quadratic12`, `quadratic12_monotonic`, `nearest`, `average`), native Pure-Rust `masked_regrid_*`, and `masked_surface_interpolate` with zero land bleed.
- **Phase 3B — Regular Lat/Lon (`LL`) `source_grid` & Unified Native `reduced_gg`**:
  - Python (`fullpos` / `fullpos.grids`): `RegularLatLonGrid`, `regular_latlon_grid`, `parse_regular_latlon_grid`, `is_regular_latlon_grid`, `grid_latitudes`, `grid_longitudes`.
  - Direct `LL1.0` / `LL0.25` / custom `LL` as `source_grid` and/or `target_grid` (ascending/descending lats, `0..360` or `-180..180` lons, `SLEXTPOL` across-pole virtual rows) and unified native `O<N>`/`N<N>` packed `reduced_gg` interpolation without spectral pre-regridding.
- **Phase 3C — Complete Native `FPFILTER` & Schmidt Stretched-Geometry Filtering**:
  - PyO3 (`fullpos._ectrans`): `spectral_filter_fused`, `build_stretched_filter_matrix`, `apply_stretched_filter_spectral`, `apply_stretched_filter_grid`, `stretched_filter_fused`.
  - Python (`fullpos` / `fullpos.filters`): `spectral_filter_fused`, `level_specific_spectral_filter`, `StretchedSpectralFilter`, `build_stretched_filter_matrix`, `apply_stretched_filter`. Single-pass in-place `LEDIR -> weight -> LEINV` plus `CPFPFILTER`/`SPOS` `DILAT_CALC` conformal stretching.
- **Phase 3D — Authentic CY49R1 `POS` Classic Vertical Diagnostics (`PPGEOP`, `PPPMER`, `GPRH`)**:
  - PyO3 (`fullpos._vertical_native`): `pressure_ppgeop`, `column_pressure_ppgeop`, `diagnose_msl_pressure`, `diagnose_relative_humidity`.
  - Python (`fullpos` / `fullpos.vertical`): `diagnose_geopotential`, `diagnose_msl`, `diagnose_relative_humidity`, plus seamless derived `"z"`/`"gh"` (`PPGEOP` + `CTSTAR`) and `"r"`/`"rh"` (`GPRH` `YOETHF` `FOEEWM`/`FOEEWMO` saturation) inside `vertical_interpolate(...)`.
- **Phase 3E — Standalone Cross-Platform `maturin` CI**: `.github/workflows/build_wheels.yml` builds zero-Fortran/zero-OpenBLAS wheels for Linux `manylinux2014` (`x86_64`, `aarch64`), macOS (`arm64`, `x86_64`), Windows (`x64`), and `sdist`.

## Phase 4 Completed OpenIFS CY49R1 Scientific Suite (4A–4C)

All Phase 4 domains are implemented natively in Pure Rust (`80/80` workspace unit tests, `70` PyO3 bindings across `_ectrans` = 40 & `_vertical_native` = 30) and re-exported at top level (`fullpos` & `fullpos.api`):

- **Phase 4A — Vertical Thermodynamic & Severe-Weather Diagnostics** (`fullpos-vertical`):
  - PyO3 (`fullpos._vertical_native`): `seapre_level_search`, `diagnose_tropopause_pressure`, `pressure_ppvvel`, `column_pressure_ppvvel`, `convert_vertical_velocity`, `diagnose_wet_bulb_potential_temperature`, `diagnose_cape_cin`, `diagnose_srh`.
  - Python (`fullpos` / `fullpos.vertical`): `diagnose_seapre` (`SEAPRE`), `diagnose_tropopause` (`TROPLEV` WMO thermal + dynamical PV tropopause), `diagnose_vertical_velocity` (`PPVVEL` + hydrostatic $\omega \leftrightarrow w$), `diagnose_wet_bulb_potential_temperature` (CY49R1 `PPTHPW`), `diagnose_cape_cin` (CY49R1 `FPCINCAPE`/`FPCICA` surface/ML/MU CAPE/CIN/LCL/LFC/LNB), `diagnose_srh` (`FPSRH` + CY49R1 `FPSTRMM` storm-relative helicity).
- **Phase 4B — Spectral Helmholtz, Wind-Potential & Spectral-Norm Diagnostics** (`fullpos-spectral`):
  - PyO3 (`fullpos._ectrans`): `uv_to_vordiv`, `fpuv2kp_spectral`, `streamfunction_velocity_potential`, `helmholtz_decomposition`, `fpuv2kp_grid`, `spectral_norms`, `stretched_map_factor`.
  - Python (`fullpos` / `fullpos.spectral`): `spectral_vordiv`, `spectral_streamfunction_velocity_potential`, `helmholtz_decomposition`, `fpuv2kp` (`FPUV2KP`), `spectral_norms` (`SPECNORM`/`FPSPNORMS`), `stretched_map_factor` (`HPOS_DYN` conformal `GM`/`RSTRET` scaling).
- **Phase 4C — Physical Surface Corrections, Vector/Tensor Rotation, 16-Point Bicubic QM / 2D WENO & Projected Grids** (`fullpos-horizontal`):
  - PyO3 (`fullpos._ectrans`): `correct_surface_orography`, `clip_physical_field`, `fphor12_clip`, `diagnose_surface_achmt`, `rotate_vector_field`, `rotate_tensor_field`, `projected_grid_latlon_and_rotation`, `projected_grid_forward` (plus `polar_mode="legacy"|"slextpol"` on `horizontal_regular_kernel*`).
  - Python (`fullpos` / `fullpos.grids` / `fullpos.surface` / `fullpos.interpolation`): `ProjectedGrid`, `is_projected_grid`, `lambert_conformal_grid`, `mercator_grid`, `polar_stereographic_grid`, `rotated_latlon_grid`; `correct_surface_orography` (`FPCORPHY`/`FPPS`), `clip_physical_fields` (`FPCLIPHY`/`FPCORDYN`/`FPHOR12`), `diagnose_surface_achmt` (Louis/Geleyn `FPACHMT` 2m/10m); `rotate_vector_field` (`FPGEO`), `rotate_tensor_field` (`FPTENSOR`), `rotate_winds_to_grid`; plus `method="cubic_qm"` (`LAITRI_QM`), `method="weno"` (`LAITRI_WENO`), and `polar_mode="slextpol"`.

---

## Licensing & Attribution

Licensed under the **Apache License 2.0**. Original ECMWF / Météo-France OpenIFS
algorithms and attribution notices are preserved in [`extern/fullpos/NOTICE`](extern/fullpos/NOTICE)
and [`extern/fullpos/UPSTREAM_REVISION.txt`](extern/fullpos/UPSTREAM_REVISION.txt).
