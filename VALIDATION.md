# FullPos Validation & Differential Parity Report

This document records the verified numerical parity, wall-clock performance, and
peak-memory (`VmHWM`) validation results for the standalone Pure-Rust ECMWF OpenIFS
CY49R1 `fullpos` backend (`v0.2.0a0`, single compiled extension `fullpos._fullpos_rs`),
followed by archived historical v0.1.0a0 Meson/Fortran baseline notes.

---

## Phase 2 Verified Pure-Rust OpenIFS CY49R1 Results (40-Core Linux HPC Node, `2026-12-02`)

### Environment & Isolation Gates

- **Compute host**: 40-core x86_64 Linux HPC compute node (CentOS 7 / glibc 2.17;
  all builds, tests, golden parity audits, and ERA5 benchmarks executed strictly on
  dedicated compute nodes in an isolated offline environment).
- **Thread settings**: `OMP_NUM_THREADS=28`, `RAYON_NUM_THREADS=28`,
  `OPENBLAS_NUM_THREADS=1`.
- **Toolchain**: `rustc 1.100.1 (20ddd0171 2026-11-25)`, `cargo 1.100.1`,
  `maturin 1.16.0`, offline vendored release wheel installed strictly into an
  isolated release venv (reference Fortran baseline environment untouched).
- **Build & Test Gates**:
  - Local macOS RAM-disk fast-test (`./tools/with_ramdisk.sh cargo test --profile fast-test --workspace --exclude fullpos-py`): **45/45 PASS**, 0 warnings, `LOCAL_ZERO_SSD_TARGET_OK`.
  - Compute-node offline release tests (`RUSTFLAGS="-D warnings" cargo test --release --workspace --exclude fullpos-py --offline`): **45/45 PASS** (`5 core + 14 horizontal + 10 spectral + 16 vertical`), 0 warnings.
  - Full Python suite (`pytest --noconftest tests/`): **173 passed, 0 failed, 12 skipped** (`22.18s`; only local Windows-path realdata fixtures skipped).
  - Runtime status: `backend='rust'`, `phase='pure-rust-cy49r1'`, `standalone=True`,
    24 `_ectrans` + 18 `_vertical_native` exports.

---

### Full 270-Array Golden Differential Parity Audit (Pure-Rust vs Production Fortran/`ecTrans`)

Golden fixtures generated on the 40-core Linux HPC node using the reference
Fortran baseline (`ecTrans` + Fortran `FULLPOS`; `golden_spectral.npz`,
`golden_horizontal.npz`, `golden_vertical.npz` — 270 arrays total, 0 non-finite):

- **Result**: **`UNEXPECTED_F64_OUTLIERS=0`**, **`GOLDEN_AUDIT_PASS=1`**.

| Domain Category | Cases | `max_abs` | `max_rmse` | `max_norm_rel` | `finite_eq` | Notes |
|---|---:|---:|---:|---:|---|---|
| `spectral_scalar` (`fit`/`synthesis`/`regrid`, `F16`/`O16`/`F32`/`O32`) | 46 | `4.661e-12` | `1.128e-12` | `1.606e-14` | `True` | All `< 1e-12` |
| `spectral_vec_rescaled` (`vordiv_synthesis`, `vector_scalar_diagnostics`) | 25 | `1.387e-11` | `1.159e-12` | `4.664e-12` | `True` | Exact `RA = 6371229 / 6371220` rescale (raw `1.4126023e-6 = 9 / 6371220` to 8 digits) |
| `horizontal_reg+low` (`FPINT4`/`12`/`AVG`/`NEAR` `ldmask==0`, `regular*`) | 26 | `7.105e-15` | `2.512e-15` | `1.964e-16` | `True` | All 8 `ldmask==1` masked columns cleanly `0.0` (fixes legacy C `PyArray_EMPTY` garbage) |
| `horizontal_halo_int+SP` (`F16`/`O16`, `nearest`/`average`, `w=1,2`) | 16 | `0.000e+00` | `0.000e+00` | `0.000e+00` | `True` | Bit-exact on 100% interior + South Pole; fixes legacy `kdgsa=1` North Pole OOB UB |
| `vertical_standard` (all 18 `_vertical_native` kernels, incl. `GPPVO`, `PPLTP`, `APACHE`) | 39 | `1.137e-13` | `1.470e-14` | `3.682e-16` | `True` | Includes `diagnose_pv`, `diagnose_theta`, `pv_pressures_diag`, `apache_tps_lescale_t` (`target_ps <= ps`) |
| `native_f32` (all domains: horizontal, spectral, vertical) | 15 | `2.597e-5` | — | `<= 2.43e-7` | `True` | `f32_hreg_O16_quad12_mono_fm`: `2.597e-5` (`norm_rel = 7.894e-8`) |

---

### Real 1979-01 ERA5 137-Level 3-Way Compute-Node Benchmark

Read-only source: `ERA5_Reanalysis_model_level_1979010102_ml1-137.grib`
(`1979-01-01 02:00 UTC`, 137L `sh T639` `t`/`vo`/`d`/`lnsp`, 137L `reduced_gg N320`
542,080-pt `q`, 138 hybrid `pv` half-levels). Each case ran in fresh subprocesses
measuring wall-clock time and Linux kernel peak RSS (`VmHWM`):

| Benchmark Case (Real 1979-01 ERA5 137L) | Accuracy vs Fortran (`max_abs` / `rmse` / `norm_rel`, `finite_eq`) | Wall Time: Fortran -> Rust (Speedup) | Peak RSS `VmHWM`: Fortran -> Rust (Reduction) |
|---|---|---|---|
| `horiz_q_mono_f64` (`N320->F480`, 137L) | `7.04e-16` / `6.02e-18` / `3.27e-14`, `True` | cold `24.89s -> 0.509s` (**48.9x**); warm `27.09s -> 0.388s` (**69.9x**) | `6,953.5 -> 2,631.0 MiB` (**-4,322.5 MiB / -62.2%**) |
| `horiz_q_mono_f32` (`N320->F480`, native `f32`) | `9.31e-10` / `8.98e-11` / `4.32e-8`, `True` | cold `19.79s -> 0.534s` (**37.0x**); warm `19.82s -> 0.381s` (**52.0x**) | `7,234.8 -> 1,385.3 MiB` (**-5,849.6 MiB / -80.9%**) |
| `spec_t_f64` (`T639->F480`, 137L) | `2.81e-12 K` / `2.14e-13 K` / `9.00e-15`, `True` | cold `14.77s -> 1.095s` (**13.5x**); warm `8.17s -> 0.540s` (**15.1x**) | `7,471.5 -> 3,304.5 MiB` (**-4,167.0 MiB / -55.8%**) |
| `spec_t_f32` (`T639->F480`, native `f32`) | `1.53e-5 K` / `6.20e-6 K` / `4.88e-8`, `True` | cold `10.03s -> 1.012s` (**9.9x**); warm `8.61s -> 0.478s` (**18.0x**) | `7,687.4 -> 2,123.6 MiB` (**-5,563.8 MiB / -72.4%**) |
| `spec_vordiv_f64` (`T639->F480`, 137L `u,v`) | `RA`-rescaled `u`: `9.52e-10`/`1.45e-11`/`5.47e-12`; `v`: `6.32e-10`/`5.74e-12`/`5.09e-12` (raw `1.413e-6`), `True` | cold `24.42s -> 1.660s` (**14.7x**); warm `17.82s -> 1.197s` (**14.9x**) | `14,128.8 -> 5,645.1 MiB` (**-8,483.6 MiB / -60.0%**) |
| `spec_vordiv_f32` (`T639->F480`, native `f32`) | `RA`-rescaled `u`: `7.63e-6`/`5.92e-7`/`4.38e-8`; `v`: `3.82e-6`/`2.66e-7`/`3.08e-8`, `True` | cold `26.24s -> 1.557s` (**16.8x**); warm `19.35s -> 1.239s` (**15.6x**) | `14,562.6 -> 3,302.0 MiB` (**-11,260.6 MiB / -77.3%**) |
| `vert_apache_f64` (`542,080x137L->37P`, `t,u,v,q`) | `t`: `1.71e-13 K` (`5.41e-16`); `u,v,q`: **`0.0` bit-exact**, `True` | `49.53s -> 0.795s` (**62.3x**) | `30,827.0 -> 3,116.7 MiB` (**-27,710.3 MiB / -89.9%**) |
| `vert_apache_f32` (`542,080x137L->37P`, native `f32`) | `t`: `1.53e-5 K` (`4.84e-8`), `u`: `7.55e-6` (`5.68e-8`), `v`: `3.81e-6` (`4.37e-8`), `q`: `9.31e-10` (`4.32e-8`), `True` | `50.70s -> 0.835s` (**60.7x**) | `32,113.2 -> 1,677.6 MiB` (**-30,435.6 MiB / -94.8%**) |
| `vert_targets_f64` (`542,080x137L`, `P/theta/H/PV`) | `p_t`: `1.71e-13 K`; `p_q,p_u,p_v,hao_p,has_p,pv_p`: **`0.0` bit-exact**; `th_p`: `p99=0.184 Pa` (`RKAPPA=2/7` fix), `True` | `85.53s -> 1.609s` (**53.2x**) [`P` 38x, `theta` 42x, `H` 96x, `PV` **293x**] | `13,879.3 -> 3,682.0 MiB` (**-10,197.4 MiB / -73.5%**) |

---

### Five Legacy C / Fortran / Wrapper Bugs Fixed by Pure-Rust CY49R1

1. **`transi` Earth radius mismatch (`RA = 6,371,220 m` -> `6,371,229 m`)**:
   `tools/archive/src/_ectrans.c` did not call `trans_set_radius(6371229.0)`, inheriting the
   historical `6,371,220.0 m` default in `transi_module.F90:114` (`9 m` / `1.4126e-6`
   off from authentic OpenIFS `YOMCST::RA = 6,371,229.0 m` and `setup_trans0.F90:124`).
   Pure-Rust uses `6,371,229.0 m` consistently.
2. **Legacy dry `RCPD` constant typo (`1004.7095955714683` -> `3.5 * RD`)**:
   `tools/archive/src/_vertical_native_wrappers.F90` hardcoded an off-by-`7.4e-4` value for
   `RCPD`, causing `theta_pressures(q=None)` to diverge by `~3.5e-6` relative (`~4.8e-6`
   on synthetic tests) from `GPRCP(q=0)`. Pure-Rust uses exact `YOMCST::RKAPPA = 2/7`,
   making `theta_pressures(q=None)` bit-identical (`0.0`) to `theta_pressures(q=0.0)`.
3. **Legacy `APACHE` System ESCALE moist-gas stub bug (`ygfl%yq%lthermact = .false.`)**:
   In `tools/archive/src/_vertical_support.F90:62`, `yq%lthermact` defaulted to `.false.`,
   causing pre-CY49R1 `GPRCP` inside `APACHE` System ESCALE (`apache.F90:466`) to use
   dry `ZRE = RD` whenever `target_ps > ps` (up to `3.32e-2 K` bias vs moist System 1).
   Pure-Rust follows authentic OpenIFS CY49R1 `gprcp.F90:276` (`LTHERMACT = .TRUE.`
   default -> moist `ZRE = RD + (RV - RD) * q`).
4. **Legacy `SUHOX1` North Pole out-of-bounds stack read (`kdgsa = 1`)**:
   `tools/archive/src/_fpint_wrappers.F90:203-215` omitted OpenIFS `SLEXTPOL` polar halo
   rows (`KDGSA <= 0`), causing `suhox1.F90:79` to read out-of-bounds stack slots
   `ZLSDEPI(0/-1)` (`0.0` under gfortran) and collapse all North Pole halo longitudes
   to Greenwich `col = 0`. Pure-Rust enforces memory-safe clamping `row.clamp(1, nlat)`
   matching OpenIFS `SLEXTPOL` (`KLOEN(0) = KLOEN(1)`), matching interior + South Pole
   bit-for-bit (`0.0`).
5. **Legacy `_ectrans.c` uninitialized `PyArray_EMPTY` heap memory on `ldmask == 1`**:
   In low-level `FPINT4`/`FPINT12`/`FPAVG`/`FPNEAR` wrappers, Fortran skipped writing
   masked columns (`ldmask == 1`), exposing uninitialized C heap memory. Pure-Rust
   deterministically zero-initializes masked output columns (`0.0`).

Additionally, Pure-Rust adopts OpenIFS CY49R1 `PPLTW` single-precision-safe
`ZSECUR = EPSILON * 1000` (fixing `f32` underflow) and the authentic `CDCONF='M'`
model-level identity branch (`0.0` exact identity when source and target hybrid
coefficients match).

---

## Phase 3 Verification — Real End-to-End 137-Level ERA5 Post-Processing Pipeline Benchmark (40-Core Linux HPC Node, `2026-12-02`)

Measured on an idle 40-core x86_64 Linux HPC node (read-only real 1979-01 ERA5
137-level dataset, 2 consecutive hours: `1979-01-01 03:00` & `04:00`,
`ERA5_COMPUTE_PRECISION=single`, `F480`/`T639`, `Hadley_MSF=1`, `async_write=0`,
`prefetch=0`):

### 1. End-to-End Wall Time, Projected Daily Throughput & Peak Physical Memory

| Configuration | 2-Hr Total | Hr #1 (Cold) | Hr #2 (Warm) | Projected Throughput (Warm / Avg) | Peak Physical Memory (`VmHWM` / `tree_PSS`) | Peak Procs |
|---|---:|---:|---:|---:|---:|---:|
| `fortran_w0` (reference Fortran, `workers=0`, `OMP=28`) | `290.11 s` | `145.13 s` | `113.32 s` | `762` / `669 h/day` | `24,489.9 MiB` (`23.9 GiB`) | `1` |
| `fortran_w10` (reference Fortran, `workers=10`, `OMP=1`) | `155.75 s` | `78.19 s` | `63.84 s` | `1,353` / `1,217 h/day` | **`33,241.4 MiB`** `tree_PSS` (`parent HWM 15,150.8`, `summed RSS 136,647.8 MiB`) | `23` |
| **`rust_w0`** (isolated release venv, `workers=0`, `RAYON=28`) | **`128.25 s`** | **`59.80 s`** | **`54.63 s`** | **`1,582` / `1,510 h/day`** | **`21,081.1 MiB` (`20.6 GiB`)** | **`1`** |
| **Pure-Rust `w0` vs `fortran_w0`** | **2.26x faster** | **2.43x** | **2.07x** | **+107.6% warm h/day** | **-3,408.8 MiB (-13.9%)** | `1` vs `1` |
| **Pure-Rust `w0` vs `fortran_w10`** | **1.21x faster** | **1.31x** | **1.17x** | **+16.9% warm h/day** | **-12,160.3 MiB (-36.6% `tree_PSS`; -84.6% `tree_RSS`)** | **`1` vs `23`** |

### 2. Stage-by-Stage Breakdown (Warm Steady-State Hour #2: `1979-01-01 04:00:00`)

| Stage | `fortran_w0` | `fortran_w10` | `rust_w0` | Speedup (`rust_w0` vs `w0` / `w10`) |
|---|---:|---:|---:|---|
| GRIB `load inputs` | `16.28 s` | `10.81 s` | `9.18 s` | I/O |
| **FullPos: `spectral t + wind synthesis`** | `35.67 s` (`10.43+25.24`) | `7.91 s` (10 proc) | **`8.47 s`** (`2.46+6.01`*) | **4.21x** / `0.93x` (*~4.7s is NumPy 4D transpose in script) |
| **FullPos: `q + lnsp/tcwv regrid`** | `22.56 s` (`q=21.08`) | `10.84 s` (10 proc) | **`0.72 s`** (`q=0.50`) | **31.3x** (**42.2x** on `q`) / **15.1x** |
| **Combined FullPos Stages (Hr #2 / Hr #1)** | **`58.23 s` / `72.10 s`** | **`18.75 s` / `28.30 s`** | **`9.19 s` / `9.62 s`** | **6.34x** (Hr #1: **7.49x**) / **2.04x** (Hr #1: **2.94x**) |
| Non-FullPos (`mass tendency`, `geopotential`, `5-iter`, `Hadley_MSF`, `flux`, `NetCDF write`) | `30.96 s` | `24.28 s` | `28.62 s` | Identical `skyborn`/NetCDF4 (`w0` single-proc) |

### 3. End-to-End Accuracy, Mass Conservation & Operational Stability (`rust_w0` vs `fortran_w0`)

- **Mass-conservation residual (after 5 iterations, `spectral mean|res|` / `max`)**:
  - `03:00`: Fortran `8.431e-10` / `2.371e-06` vs Rust `8.480e-10` / `2.369e-06`.
  - `04:00`: Fortran `8.274e-10` / `1.277e-06` vs Rust `8.320e-10` / `1.280e-06`.
- **`vitoe`**: `norm_rel = 2.38e-7` (`max_abs = 192 J m-2`, `rmse = 16.9 J m-2`, single-precision rounding).
- **`Hadley_MSF` (37P)**: `norm_rel = 1.83e-6 .. 2.20e-6` (`rmse = 9.6e4 .. 1.02e5 kg s-1`) — reflects authentic `1.413e-6` CY49R1 `RA = 6,371,229 m` consistency with the end-to-end 137-level ERA5 post-processing pipeline.
- **All 9 flux/divergence outputs** (`lhdiv`, `tediv`, `wvdiv`, `vilhe`, `vilhn`, `vitee`, `viten`, `viwve`, `viwvn`): `norm_rel = 2.07e-5 .. 3.75e-5` vs `fortran_w0` (`<= 3.99e-5` vs `fortran_w10`), `100% finite_mask_eq=True`.
- **Operational reliability**: Legacy `fortran_w10` deadlocks on Hour #2 in `libgomp` if `OMP_NUM_THREADS > 1` (due to `os.fork()` after Hour #1 OpenMP calls); `rust_w0` uses in-process Rayon (`workers=0`, 1 process, 0 fork/forkserver), eliminating fork deadlocks and saving `12.2 GiB` of pool `tree_PSS` while running `17–21%` faster end-to-end than 10-worker Fortran.

### 4. Final Phase 3 Acceptance Gate (40-Core Linux HPC Node, `2026-12-02` — 100% GREEN)

- **Offline Pure-Rust Release Workspace Tests** (`RUSTFLAGS="-D warnings" cargo test --release --workspace --exclude fullpos-py --offline`, 40-core parallel): **`62/62 PASS`** (`5 core + 19 horizontal + 18 spectral + 20 vertical`, 0 failed, 0 warnings).
- **Offline Release Wheel & Isolation** (`maturin build --release --offline` -> isolated release venv): **`ALL_47_PYO3_AND_17_PHASE3_EXPORTS_OK=1`** (`_ectrans=25`, `_vertical_native=22`, all 17 top-level Phase 3A–3D APIs; reference Fortran baseline untouched).
- **Full `pytest --noconftest -v tests/`**: **`230 passed, 0 failed, 12 skipped`** (`35.31 s`; 173 Phase 2 + 31 Phase 3A/3B incl. 8 fresh-subprocess circular-import tests + 18 Phase 3C + 8 Phase 3D).
- **Phase 2 270-Array Golden Regression Audit**: **`UNEXPECTED_F64_OUTLIERS=0`**, **`GOLDEN_AUDIT_PASS=1`** (zero regressions).
- **Phase 3A/3C/3D Unmodified OpenIFS CY49R1 Fortran Oracle Parity** (compiled unmodified upstream `extern/fullpos/upstream/arpifs/{interpol/fpint4x,pp_obs/{ctstar,pppmer,ppgeop,ppinit,ppflev,ppintp,ppitpq,ppsta},adiab/{gprh,gpgeo,gphpre}}.F90` via `gfortran` on the 40-core Linux HPC node): **`PHASE3_F64_OUTLIERS=0`**, **`PHASE3_FORTRAN_PARITY_PASS=1`**:
  - `3A fpint4x_kernel` (all 16 validity patterns + `ldmask` + `PUNDEF` vs `fpint4x.F90`): **`0.000e+00` bit-exact** (`f32` `norm_rel = 2.00e-8`).
  - `3C fpfilter` (`spectral_filter_fused`, `level_specific_spectral_filter`, `stretched_filter_fused` `RSTRET=1.0, 2.0` on `F16/T15` & `O32/T31`): **`0.000e+00` bit-exact** vs unfused `fit -> weight/stretched -> synthesis`; constant preservation `<= 5.11e-14` rel; `f32` `norm_rel <= 7.07e-8`.
  - `3D pppmer` (`diagnose_msl_pressure` direct, `CTSTAR`, `QNH` vs `pppmer.F90` + `ctstar.F90`): **`0.000e+00` bit-exact** (`f32` `norm_rel <= 7.54e-8`).
  - `3D gprh` (`diagnose_relative_humidity` mixed water/ice, WMO water-only, clipped/unclipped vs `gprh.F90` + CY49R1 `YOETHF`/`FOEEWM`): **`2.22e-16`** (`norm_rel <= 2.22e-16`; `f32` `<= 1.33e-6`).
  - `3D ppgeop` (`pressure_ppgeop` dry & moist, `z` & `gh`, interior + above-top + below-surface extrapolation vs `ppgeop.F90` + `susta` continuous ICAO): **`norm_rel = 1.94e-16`** (`max_abs = 1.16e-10 m2/s2` / `1.46e-11 m`; `f32` `norm_rel <= 7.46e-8`).

### 5. Phase 3A/3C/3D ERA5-Scale Speed & Peak RSS (`VmHWM`) Benchmark (40-Core Linux HPC Node, Fresh Subprocesses)

| Phase 3 Workload (Real 1979-01 ERA5 137L / `F480` / `542k` cols) | Accuracy (`max_abs` / `norm_rel`, `finite_eq`) | Wall Time (Baseline -> Pure-Rust, Speedup) | Peak RSS `VmHWM` (Baseline -> Pure-Rust, Reduction) |
|---|---|---|---|
| **3A** `O320->F480` masked SST `f32` (12 frames, vs reference Fortran loop) | `p99=0.0` interior (`0.14 K` coastal CY49R1 `SUHOWLSM`/`SLEXTPOL`) | cold `1.95s -> 0.312s` (**6.2x**); warm `1.94s -> 0.119s` (**16.3x**) | `337.1 -> 251.5 MiB` (**-85.6 MiB / -25.4%**) |
| **3A** `O320->F480` masked SST `f64` (12 frames, vs reference Fortran loop*) | `p99=1.5e-5` interior (*legacy silently downcast to `f32`; Rust keeps `f64`) | cold `1.98s -> 0.570s` (**3.5x**); warm `1.91s -> 0.132s` (**14.5x**) | `319.6 (f32 out) -> 352.4 MiB (true f64 out)` |
| **3A** `LL0.25->F480` masked SST (`720x1440`, 12 frames, `fb=2`) | `f32` vs `f64`: `1.53e-5 K` / `5.02e-8`, `True` | `f64`: `0.686s` cold / `0.489s` warm; `f32`: `0.738s` / `0.545s` | `f64`: `404.6 MiB` -> `f32`: `273.4 MiB` (**-32.4%**) |
| **3C** `spectral_filter_fused` `137L F480 T639` `f64` (vs unfused) | **`0.0` bit-exact**, `True` | cold `2.13s -> 1.88s` (**1.13x**); warm `1.70s -> 1.21s` (**1.41x**) | `5,368.1 -> 4,871.8 MiB` (**-496.3 MiB / -9.2%**) |
| **3C** `spectral_filter_fused` `137L F480 T639` `f32` (vs unfused) | `3.05e-5 K` / `9.77e-8`, `True` | cold `1.96s -> 1.77s` (**1.11x**); warm `1.33s -> 1.15s` (**1.15x**) | `3,168.8 -> 2,923.8 MiB` (**-245.0 MiB / -7.7%**) |
| **3C** `level_specific` 2D `(137,640)` `F480 T639` `f64` (vs unfused) | **`0.0` bit-exact**, `True` | cold `2.16s -> 1.93s` (**1.12x**); warm `1.13s` vs `1.61s` | `5,368.5 -> 4,875.4 MiB` (**-493.1 MiB / -9.2%**) |
| **3D** `pressure_ppgeop` (`542kx137L->37P` moist, `f64` / `f32`) | `f32` vs `f64`: `1.56e-2 m2/s2` / `3.13e-8`, `True` | `f64`: **`0.712 s`**; `f32`: **`0.640 s`** | `1,504.6 -> 729.7 MiB` (**-774.9 MiB / -51.5%**) |
| **3D** `diagnose_msl_pressure` (`542k` `CTSTAR`, `f64` / `f32`) | `f32` vs `f64`: `1.00e-2 Pa` / `7.56e-8`, `True` | `f64`: **`4.17 ms`**; `f32`: **`4.96 ms`** | `375.9 -> 371.2 MiB` |
| **3D** `diagnose_relative_humidity` (`542kx137L` hybrid, `f64`/`f32`) | `f32` vs `f64`: `2.98e-8` / `2.98e-8`, `True` | `f64`: **`0.326 s`**; `f32`: **`0.257 s`** | `1,783.8 -> 932.4 MiB` (**-851.5 MiB / -47.7%**) |

---

## Phase 4 Verification — Final OpenIFS CY49R1 Scientific Suite (40-Core Linux HPC Node, `2026-12-02` — 100% GREEN)

### 1. Build, Standalone Wheel Footprint, `ldd` & Export Gates

- **Offline Pure-Rust Release Workspace Tests** (`RUSTFLAGS="-D warnings" cargo test --release --workspace --exclude fullpos-py --offline`, 40-core parallel): **`80/80 PASS, 0 warnings`** (`5 core + 26 horizontal + 22 spectral + 27 vertical`).
- **Standalone Pure-Rust Wheel**: **`2,446,789 B` (`2.333 MiB`) compressed** / **`8,469,775 B` (`8.077 MiB`) uncompressed** (`_fullpos_rs.cpython-312-x86_64-linux-gnu.so`: `2.165 MiB` compressed / `7.246 MiB` uncompressed).
- **`ldd` Audit**: **`LDD_ZERO_FORTRAN_BLAS_DEPS_OK=1`** (links only `linux-vdso`, `libgcc_s`, `libpthread`, `libm`, `libdl`, `libc`, `ld-linux` — zero Fortran/BLAS/LAPACK/FFTW/ecTrans/FIAT/MPI dependencies).
- **Exports & Isolation**: **`ALL_70_PYO3_AND_24_PHASE4_EXPORTS_OK=1`** (`_ectrans=40`, `_vertical_native=30`, all 24 Phase 4 Python APIs), **`FRESH_SUBMODULE_IMPORTS_OK=1`** (10 submodules, 0 circular imports), isolated release venv.
- **Full `pytest --noconftest tests/`**: **`262 passed, 0 failed, 12 skipped`** (`46.63 s`; all Phase 2 + 3 + 4 tests green).

### 2. Differential Accuracy Parity (Regressions + 83/83 Unmodified OpenIFS CY49R1 Fortran Oracle)

- **Phase 2 Regression (270-array golden)**: `UNEXPECTED_F64_OUTLIERS=0`, `GOLDEN_AUDIT_PASS=1`.
- **Phase 3 Regression (Fortran parity)**: `PHASE3_FORTRAN_PARITY_PASS=1`.
- **Phase 4 Unmodified Upstream CY49R1 Fortran (`gfortran 4.8.5` in node `/tmp`, deleted on exit) + Analytic Checks**: **`83/83 PASS, 0 FAILURES` (`PHASE4_FORTRAN_PARITY_PASS=1`)**:
  - `4A SEAPRE` (`seapre.F90`): **`0.000e+00` bit-exact**.
  - `4A TROPLEV` thermal & humidity (`troplev.F90`): **`0.000e+00`** (`klev`/`pres`/`temp` bit-exact; `f32` `3.83e-08` rel).
  - `4A PPVVEL` (`ppvvel.F90`): `omega` `1.11e-16` (`1.55e-16` rel), `omega_over_p` **`0.000e+00`**, `f32` `6.24e-08` rel.
  - `4A PPTHPW` (`ppthpw.F90`, `lneige=T/F` + cloud `ql`/`qi`): `5.68e-14 .. 1.71e-13` (`1.72e-16 .. 5.16e-16` rel; `f32` `7.59e-08` rel).
  - `4A FPCINCAPE` (`fpcincape.F90`, SB/ML/UnifEnt/`LADAE` x `cape`/`cin`/`lcl`/`fcl`/`el`, 20 checks): **`0.000e+00` bit-exact**.
  - `4A FPCICA` (`fpcica.F90`, `KCAPETYPE` 1/2/3/5/6 x `cape`/`cin`/`tcvs`/`mlcape`, 16 checks): **`0.000e+00` bit-exact** (`f32` MUCAPE `5.36e-07` rel).
  - `4A FPSTRMM + FPSRH` (`fpstrmm.F90` + `fpsrh.F90`): `storm_u`/`storm_v`/`srh` **`0.000e+00` bit-exact** (`f32` `8.14e-08` rel).
  - `4B FPUV2KP / Helmholtz / FPTENSOR / SPECNORM`: `fpuv2kp_spectral` **`0.000e+00`**; `O32` Helmholtz reconstruction `u = 1.52e-13` / `v = 2.73e-13` / `psi = 9.22e-15` / `chi = 1.10e-14` rel (`f32` `7.51e-08` rel); stretched `fptensor.F90` (`rstret=1.8`) `vo = 6.50e-14` / `u_recon = 5.80e-15` rel; `SPECNORM` Parseval `4.92e-16` rel.
  - `4C LAQMLIMITER / WENO / Projections / Orography`: `cubic_qm` vs `laqmlimiter.F90` `3.04e-15` (`2.64e-15` rel; `f32` `7.94e-08` rel); `weno` step overshoot **`0.000e+00`**; Lambert/Mercator/PolarStereo/RotatedLL round-trip `2.49e-15 .. 1.40e-14` rel & wind rotation `0.000e+00 .. 4.44e-15`; `correct_surface_orography` round-trip `sp = 1.44e-16` rel / `t2m = 0.000e+00`.

### 3. Real 1979-01 ERA5-Scale Phase 4 Benchmarks (40-Core Linux HPC Node, 28 Threads, Fresh-Subprocess `VmHWM`)

| Phase 4 Workload (Real 1979-01 ERA5 137L / `F480` / `542k` cols) | `f64` Wall (`VmHWM`) | `f32` Wall (`VmHWM`) | `f32/f64` Rel & Key Invariants |
|---|---:|---:|---|
| 4A `diagnose_tropopause` WMO (`542kx137L`) | `0.34 s` (`1,508 MiB`) | `0.29 s` (`665 MiB`) | `0.00e+00` |
| 4A `diagnose_tropopause` TROPLEV (`542kx137L`) | `0.25 s` (`1,504 MiB`) | `0.16 s` (`659 MiB`) | `0.00e+00` |
| 4A `pressure_ppvvel` (`542kx137L->37P`) | `0.34 s` (`937 MiB`) | `0.29 s` (`445 MiB`) | `3.47e-08` |
| 4A `diagnose_wet_bulb_potential_temperature` (`542kx137L`) | `6.87 s` (`1,788 MiB`) | `6.80 s` (`938 MiB`) | `4.39e-08` |
| 4A `diagnose_cape_cin` SBCAPE (`542kx137L`) | `4.06 s` (`1,504 MiB`) | `3.92 s` (`679 MiB`) | `3.82e-08` |
| 4A `diagnose_cape_cin` MUCAPE (`542kx137L`) | `113.98 s` (`1,504 MiB`) | `113.82 s` (`683 MiB`) | `3.82e-08` |
| 4A `diagnose_srh` FPSTRMM (`542kx137L`) | `0.20 s` (`2,641 MiB`) | `0.25 s` (`1,235 MiB`) | `3.00e-08` |
| 4B `helmholtz_decomposition` (`T639/F480 137L`) | `16.00 s` (`20.48 GiB`) | `12.10 s` (`12.60 GiB`) | `3.95e-08`; **`u_rot+u_div==u` `7.07e-13`, `v` `9.56e-13`** |
| 4B `streamfunction_velocity_potential` (`T639/F480 137L`) | `6.03 s` (`9.34 GiB`) | `5.39 s` (`5.17 GiB`) | `3.95e-08` |
| 4B `spectral_norms` (`T639 137L vo,d,t`) | `0.08 s` (`1,584 MiB`) | `0.03 s` (`736 MiB`) | `0.00e+00` |
| 4C `cubic_qm` (`N320->F480 137L q`) | `0.57 s` cold / `0.50 s` warm (`2,634 MiB`) | `0.61 s` / `0.49 s` (`1,386 MiB`) | `4.43e-08`; `0` overshoot |
| 4C `weno` (`N320->F480 137L q`) | `4.01 s` cold / `3.97 s` warm (`2,635 MiB`) | `4.00 s` / `3.96 s` (`1,385 MiB`) | `4.44e-08`; `0` overshoot |
| 4C `F480->Lambert 500x500 137L` + `rotate` | `0.27 s` total (`rot 0.066 s`, `6,083 MiB`) | `0.21 s` (`rot 0.031 s`, `3,635 MiB`) | `1.14e-07`; speed invariance `2.13e-16` |
| 4C `correct_surface_orography` (`F480`) | `0.03 s` (`208 MiB`) | `0.04 s` (`153 MiB`) | `7.49e-08` |

---

## Phase 6 Verification — CY49R1 Edge Kernels, `MIR 1.30.2` Conservative, LAM `etrans` & HEALPix (40-Core Linux HPC Node, `2026-12-03` — 100% GREEN)

### 1. Build, Standalone Wheel Footprint, `ldd`, Exports & Full Pytest Gate

- **Offline Pure-Rust Release Workspace Tests** (`RUSTFLAGS="-D warnings" cargo test --release --workspace --exclude fullpos-py --offline`, `RAYON_NUM_THREADS=28`): **`120/120 PASS, 0 warnings`** (`12` core + `37` horizontal + `32` spectral + `39` vertical [`12` unit + `27` integration]).
- **Standalone Pure-Rust Wheel (`cp312-manylinux2014_x86_64`)**: **`3,108,359 B` (`2.964 MiB`) compressed** / **`10,604,016 B` (`10.113 MiB`) uncompressed** (`_fullpos_rs.so`: `2.786 MiB` compressed / `9.200 MiB` uncompressed; well under the `6 MiB` CI ceiling).
- **ABI & Exports**: **`LDD_ZERO_FORTRAN_BLAS_DEPS_OK=1`** (links only `libgcc_s`, `libpthread`, `libm`, `libdl`, `libc`), **`101` PyO3 exports** (`62` `_ectrans` + `39` `_vertical_native`), **`108` top-level Python exports** (restored `__dir__()` + fresh submodule imports verified in an isolated release venv).
- **Full `pytest --noconftest -p no:cacheprovider -q tests/`**: **`303 passed, 0 failed, 12 skipped` (`35.32 s`)** (covering all Phase 2–4 suites + `test_phase6_cy49r1_edge_kernels.py`, `test_phase6_conservative_healpix.py`, and `test_phase6_lam_etrans.py`).

### 2. Unmodified Upstream ECMWF Compiled Oracles — **558/558 PASS (0 Failures)**

- **Phase 2–4 Regression Parity (`375/375 PASS`)**: Phase 2 Golden `270/270` (`GOLDEN_AUDIT_PASS=1`), Phase 3 CY49R1 Fortran `22/22` (`PHASE3_FORTRAN_PARITY_PASS=1`), Phase 4 CY49R1 Fortran `83/83` (`PHASE4_FORTRAN_PARITY_PASS=1`).
- **Phase 6 Unmodified CY49R1 Fortran (`gfortran`) + Math Parity (`107/107 PASS`, 256 real 1979-01 ERA5 137L columns)**:

| Kernel / Oracle (Unmodified Upstream) | `f64` Max Rel Err | `f32` Max Rel Err | Notes |
|---|---:|---:|---|
| `FPSATURCAP` (`fpsaturcap.F90`) | `3.719e-16` | `8.293e-07` | Hybrid ERA5 137L |
| `PP2DINT` (`pp2dint.F90` + `ppinit`/`ppflev`) | `0.000e+00` (`3.665e-16` per-col lnP) | `8.948e-08` .. `9.150e-08` | Both `log_pressure=False/True` |
| `GPEPT` (`gpept.F90`, `lneige=T/F`) | `1.673e-15` .. `3.421e-15` | `5.760e-07` | Explicit `theta` & auto hybrid |
| `GPIET` (`gpiet.F90`, `lneige=T/F`) | `1.558e-16` .. `3.117e-16` | `7.467e-08` | Explicit `cp` & auto hybrid |
| `CTVTOT` (`ctvtot.F90`) | `0.000e+00` (`3.665e-16` RT) | `9.739e-08` | Forward & inverse exact |
| `FPMODPREC` (`fpmodprec.F90 -fno-sign-zero`) | `0.000e+00` (reg & `O16`) | `4.768e-08` .. `4.864e-08` | Wet/0/`-0.0`/neg bit-exact |
| `FPCICA`/`FPCINCAPE` (`fpcica.F90`, ERA5 137L) | `6.465e-14` .. `1.585e-13` | finite exact | `SB`/`MU`/`CLS`/`MUCLS`/`MUMIXED`, `tcvs=0`, `lcl_idx=0` |

- **Official Compiled Upstream ECMWF `MIR 1.30.2` / `eckit` C++17 (`g++ 9.1.1`) + `ecTrans` LAM Fortran (`gfortran 9.1.1`) (`76/76 PASS`)**:
  - `ecmwf/eckit` (`order/HEALPix.cc`, `grid/reduced/HEALPix.cc`, `H1..H128` / `HN1..HN128`, `40/40`): `ring_nlon=0`, `ring_to_nest=0`, `nest_to_ring=0`, `ring_lats <= 2.13e-14`, `ring_lon0 <= 1.78e-15`.
  - `ecmwf/mir 1.30.2` `HEALPixMethod` (`6/6`): `H128<->H64`, `HN128<->HN64`, `H32<->HN16` **`0.000e+00`** bit-exact.
  - `ecmwf/mir 1.30.2` `GridBox.cc` + `GridBoxAverage` (`22/22`, including default high-level API with exact `SUGAW` Gaussian quadrature-weight latitude edges): `LL<->LL` `3.88e-16 .. 7.84e-16` (poles + mask/NaN), default high-level `F32->LL18x36` **`1.040e-14`**, `O32->F32` **`4.184e-15`**, `O32->LL(poles+mask+NaN)` **`6.589e-15`**.
  - Exact Analytical Górski Polar-Cap Impulses (`H64->F128`, `3/3`): `npole_ring0` **`1.060e-15`**, `spole_ring_last` **`4.241e-16`**, `equator` **`2.714e-16`**.
  - `ecmwf-ifs/ectrans` LAM Fortran (`espnsde_mod.F90`, `euvtvd_mod.F90`, `evdtuv_mod.F90`, `5/5`): `ESPNSDE` **`4.057e-15`**, `EUVTVD` **`4.183e-15` / `4.075e-15`**, `EVDTUV` **`1.756e-15` / `1.765e-15`**.

### 3. Real 1979-01 ERA5 137L Phase 6 Benchmarks (40-Core Linux HPC Node, `RAYON_NUM_THREADS=28`, Fresh-Subprocess `VmHWM`)

| Workload (Real 1979-01 ERA5 137L) | `f64` Wall (Cold / Warm) | `f32` Wall (Cold / Warm) | Peak RSS `f64`/`f32` (MiB) | Conservation / Notes |
|---|---:|---:|---:|---|
| **`MUCAPE` (`542k×137L`)** | **`14.190 s`** (**7.14x** vs `101.28 s` baseline) | **`14.054 s`** (**7.19x**) | `1,506 / 682` | `max=6365.59 J/kg`, `1.42e-13` rel vs CY49R1 |
| **`SBCAPE` (`542k×137L`)** | **`1.510 s`** (**2.52x** vs `3.81 s` baseline) | **`1.454 s`** (**2.59x**) | `1,506 / 682` | `1.42e-13` rel vs CY49R1 |
| `PP2DINT` (`542k×137->37P`, linP / lnP) | `0.149 s` / `0.225 s` | `0.143 s` / `0.211 s` | `940 / 448` | `0.00e+00` vs `pp2dint.F90` |
| `FPSATURCAP` (`542k×137L`) | `0.146 s` | `0.142 s` | `1,786 / 937` | `3.72e-16` vs `fpsaturcap.F90` |
| `GPEPT` / `GPIET` / `CTVTOT` (`542k×137L`) | `0.321 s` / `0.195 s` / `0.108 s` | `0.314 s` / `0.141 s` / `0.036 s` | `1,220..1,788 / 654..937` | `0.0..3.4e-15` vs F90 |
| `FPMODPREC` (`N320` / `O320` 137L) | `0.143 s` / `0.104 s` | `0.045 s` / `0.109 s` | `1,856 / 1,007` (`O320`: `1,461 / 801`) | `0.00e+00` vs `fpmodprec.F90` |
| Conservative `N320->F480` (137L) | `0.269 s / 0.163 s` | `0.170 s / 0.116 s` | `4,558 / 2,345` | `int_rel = 3.16e-16` (`f32` `3.99e-11`) |
| Conservative `N320->LL0.25` (137L) | `0.165 s / 0.119 s` | `0.083 s / 0.065 s` | `2,853 / 1,485` | `int_rel = 0.00e+00` (`f32` `6.19e-11`) |
| Conservative `F480->LL0.25` (137L) | `0.250 s / 0.112 s` | `0.112 s / 0.096 s` | `4,234 / 2,184` | `int_rel = 0.00e+00` (`f32` `2.31e-11`) |
| Conservative `N320->H128` (137L) | `0.542 s / 0.050 s` | `0.534 s / 0.043 s` | `1,125 / 632` | **`int_rel = 1.58e-16`** (`f32` `6.49e-11`) |
| Conservative `H128->F480` (137L) | `1.852 s / 0.194 s` | `1.759 s / 0.120 s` | `4,261 / 2,226` | **`int_rel = 0.00e+00`** (`f32` `2.18e-11`) |
| Conservative `H128->H64` / `HN128->HN64` (137L) | `0.016 s` / **`0.007 s`** warm | `0.022 s` / **`0.005 s`** warm | `397 / 241` | `int_rel = 0.00e+00`, `O(1)` RAM |
| HEALPix Bilinear `HN128->F480` / `N320->H128` | `0.264/0.191 s` \| `0.031/0.030 s` | `0.166/0.138 s` \| `0.028/0.019 s` | `4,175/2,145` \| `1,077/588` | Separable Nested plan |
| HEALPix SH `T639->H128` (137L) | `0.577 s / 0.213 s` | `0.535 s / 0.216 s` | `1,478 / 1,052` | Real ERA5 `T639` |
| HEALPix SH `T255` `H128` / `HN128` (137L) | syn `0.110/0.146 s`, vd `0.217/0.214 s`, fit(n3) `0.379/0.381 s` | syn `0.112/0.125 s`, vd `0.213/0.209 s`, fit(n3) `0.353/0.382 s` | `1,388 / 829` | Shared `Arc<Core>` |
| LAM `etrans` (`512×512×137L`) | fit `20.9 ms`, syn `38.2 ms`, d/dx,y `75.5 ms`, uv2vd `79.0 ms`, vd2uv `19.5 ms` | fit `19.3 ms`, syn `25.4 ms`, d/dx,y `60.0 ms`, uv2vd `45.1 ms`, vd2uv `12.4 ms` | `1,810 / 977` | Native `f32`/`f64` |
| `clear_caches()` RSS Reclaim | `270.66 -> 144.44 MiB` | — | **`-126.22 MiB` reclaimed** | All Rust + Python caches cleared |

---

## Phase 7 Verification — `MIR 1.30.2` Unstructured / Curvilinear Regridding (`voronoi`, `knn`, `fe`, `restructure`) & PEP 562 Lazy Imports (40-Core x86_64 Linux HPC Node, CentOS 7 / glibc 2.17, `2026-12-03` — 100% GREEN)

### 1. Build, Standalone Wheel Footprint, `ldd` & Export Gates

- **Offline Pure-Rust Release Workspace Tests** (`RUSTFLAGS="-D warnings" cargo test --release --workspace --exclude fullpos-py --offline`, `RAYON_NUM_THREADS=28`): **`146/146 PASS, 0 warnings`** (`12 core + 63 horizontal + 32 spectral + 39 vertical`).
- **Standalone Pure-Rust Wheel**: **`3,389,332 B` (`3.232 MiB`) compressed** (`<= 6 MiB`) / **`10.922 MiB` uncompressed** (`_fullpos_rs*.so`: `3.038 MiB` compressed / `9.923 MiB` uncompressed).
- **`ldd` Audit**: **`LDD_ZERO_FORTRAN_BLAS_DEPS_OK=1`** (zero Fortran/BLAS/LAPACK/FFTW/ecTrans/FIAT/MIR/Atlas/MPI runtime dependencies).
- **Exports & Isolation**: **`PYO3=107`** (`_ectrans=68`, `_vertical_native=39`), **`toplevel=119`** (`118` lazy object exports + `__version__` + `12` lazy submodules), isolated release venv.
- **Full `pytest` Suite (Phases 1–7 + PEP 562 subprocess tests)**: **`316 passed, 0 failed, 12 skipped`** (`14.61 s`).

### 2. Differential Accuracy Parity (`375/375` Regressions + `72/72` Compiled Official `ecmwf/mir 1.30.2` / `ecmwf/atlas 0.40.0` / `ecmwf/eckit 1.28.5` C++17 Oracles)

- **Phase 2–4 Regressions**: **`375/375 PASS`** (`GOLDEN_AUDIT_PASS=1`, `PHASE3_FORTRAN_PARITY_PASS=1`, `PHASE4_FORTRAN_PARITY_PASS=1`).
- **Compiled Official C++17 Oracles** (`g++ 9.1.1 -O2 -std=c++17`, 25 unmodified upstream `.cc`/`.h` sources: `FloatCompare.cc`, `ModeT.cc`, `CentralMomentsT.h`, `Intersect.cc`, `Ray.cc`, `Triag3D.cc`, `Quad3D.cc`, all 6 `knn/pick/*.cc`, all 10 `knn/distance/*.cc`, all 3 `nonlinear/MissingIf*.cc`, plus verbatim `MethodWeighted::applyMasks`, `VoronoiMethod::assemble`, `CalculateCellLongestDiagonal`, and `MIR#102 Restructure`): **`72/72 PASS`**:
  - **Suite A — `KNearest` (6 pickers × 11 distance weightings + coastal LSM + 4 `MissingIf*` + pole rings + `f32`, `30/30`)**: `f64` max `norm_rel = 1.100e-15` (`0.000e+00` on `NearestNeighbour`, `NearestLowestIndex`, `NearestLSM`, `NearestLSMWithLowestIndex`, `NClosestOrNearest` polar ring, and `PseudoLaplace` degenerate/coplanar fallback; `3.68e-16` on IDW/Gaussian/Cressman/ClimateFilter/Coastal LSM `adj=0.2 & 0.0`/all 4 `MissingIf*`); `f32` `7.113e-08`.
  - **Suite B — `MIR#102 Restructure` (collisions, `max_distance_m`, custom `fill_value`, `f32`, `3/3`)**: **`0.000e+00` bit-exact** (`f64` and `f32`).
  - **Suite C — `VoronoiMethod` + all 13 `VoronoiStatistics` reductions (`25/25`)**: `mir_default=True` + coastal LSM (`3.785e-16`), strict area-weighted (`3.785e-16`), `mean`/`weighted_mean`/`sum`/`min`/`max`/`count`/`median`/`median_integral`/`mode`/`mode_integral`/`mode_boolean` (`0.000e+00 .. 3.785e-16`, exact `>= 0.5` boundary & `disambiguate_max=True/False` ties `0.000e+00`), `variance`/`stddev` vs `CentralMomentsT.h` (`4.854e-15` on normal fields; on `1e8 + N(0, 1.5)` Rust Chan two-pass achieves **`1.316e-16`** vs exact shifted reference compared to `2.365e-09` for single-pass Pébay), `f32` `7.574e-08`.
  - **Suite D — `FiniteElement` (`Triag3D`, `Quad3D`, `CalculateCellLongestDiagonal`, coastal LSM, `MissingIf*`, tripolar `ORCA`, `14/14`)**: `fe_longest_diagonal` **`0.000e+00`**, `Triag3D` vs unmodified `Atlas Triag3D.cc` **`3.502e-16`**, `Quad3D atlas_subtriangles` vs unmodified `Atlas Quad3D.cc` **`3.502e-16`**, `Quad3D isoparametric` vs C++ gnomonic Newton–Raphson **`5.254e-16`**, coastal LSM `adj=0.2/0.0` & all 4 `MissingIf*` **`3.502e-16`**, tripolar `ORCA` **`3.757e-16`** (both quad modes; `f32` `7.385e-08`).

### 3. Full-Scale Benchmarks (40-Core x86_64 Linux HPC Node, `RAYON_NUM_THREADS=28`, Fresh-Subprocess `VmHWM`)

**A. ORCA025-Scale Tripolar Curvilinear Ocean Grid (`1021×1442 = 1,472,282` pts) -> ERA5 0.25° (`721×1440 = 1,038,240` pts)**

| Workload | Cold | Warm | Peak RSS (`VmHWM`) | Notes |
|---|---:|---:|---:|---|
| `knn nearest_neighbour` (`1L f64` / `20L f32`) | `0.380 s` / `0.427 s` | **`0.016 s`** / **`0.025 s`** | `219.3` / `413.8 MiB` | Zero-weight `NearestMap` |
| `knn idw k=4` (`1L f64` / `20L f64` / `20L f32`) | `0.326 s` / `0.358 s` / `0.366 s` | **`0.015 s`** / **`0.038 s`** / **`0.036 s`** | `262.9` / `770.2` / `499.0 MiB` | `f32` saves 35% RSS |
| `knn nearest_lsm k=8` (`1L f64`) / `idw4+lsm` (`20L f32`) | `0.266 s` / `0.357 s` | **`0.021 s`** / **`0.040 s`** | `221.3` / `501.8 MiB` | Coastal LSM |
| `voronoi mean` (`1L f64` / `20L f64` / `20L f32`, `mir_default`) | `0.840 s` / `0.983 s` / `0.911 s` | **`0.038 s`** / **`0.060 s`** / **`0.070 s`** | `381.7` / `825.5` / `554.0 MiB` | Incl. 1440-way pole ties (`0.391 s` / `17 ms` / `232 MiB` on `720×1440`) |
| `voronoi variance / median_int / mode_bool` (`1L f64`) | `0.874` / `1.007` / `0.878 s` | **`0.049`** / **`0.099`** / **`0.036 s`** | `383.5` / `393.6` / `394.4 MiB` | `f64` reductions |
| `fe` ORCA025 isoparametric (`1L f64` -> `missing_mode` switch -> `20L f32`) | **`0.880 s`** | **`0.015 s`** (`1L`) / **`0.016 s`** (switch) / **`0.023 s`** (`20L f32`) | **`419.8 MiB`** | Cached `Arc<FePlan>` (`55×` speedup, 0 mesh rebuild) |
| `restructure` (`200k` sparse obs -> `721×1440`) | `0.128 s` | **`0.010 s`** (`1L f64`) / **`0.009 s`** (`20L f32`) | `183.4 MiB` | `180,882` hit cells |

**B. Real 1979-01 ERA5 `N320` (`542,080` pts `q`, 20 model levels) -> `F480` (`1,843,200`) & `H128` (`196,608`)**

- `N320 -> F480` `knn nearest_lsm`: cold `1L f64` **`0.231 s`**, warm `1L f64` **`0.027 s`**, warm `20L f32` **`0.029 s`** (36.9M pts).
- `N320 -> F480` `knn idw4 + coastal LSM (0.2)`: cold `1L f64` **`0.196 s`**, warm `20L f32` **`0.055 s`**.
- `N320 -> H128` `voronoi mean / variance`: cold `1L f64` **`0.037 s`**, warm `20L f32` **`0.011 s`**, `variance` warm **`0.008 s`** (combined subprocess Peak RSS `839.5 MiB`; all outputs finite & strictly bounded).

**C. PEP 562 Lazy-Import Startup & Memory Savings (5 Fresh Subprocess Trials Median)**

- Bare `import fullpos` (0 `numpy`/`xarray`/`pandas`/`_fullpos_rs`): **`57.21 ms`**, **`16.91 MiB`** Peak RSS — **`14.2×` faster (`-756.6 ms`)** & **`-61.79 MiB`** saved vs `import fullpos, xarray` (`813.81 ms`, `78.70 MiB`).
- Pure-NumPy `knn_interpolate` + `conservative_interpolate` (0 `xarray`/`pandas`): **`76.28 ms`**, **`32.02 MiB`** Peak RSS — **`10.7×` faster (`-737.5 ms`)** & **`-46.68 MiB`** saved vs importing `xarray`.

**D. `clear_caches()` RSS Reclaim (All 4 Phase 7 ORCA025 -> ERA5 0.25° Caches)**

- `VmRSS`: `352.4 MiB -> 194.6 MiB` (**`-157.8 MiB` reclaimed**, Peak RSS `606.6 MiB`).

---

## Historical v0.1.0a0 Baseline Notes (Legacy Meson / Fortran Archive)

The sections below are preserved verbatim as historical context from the pre-Rust
v0.1.0a0 Meson + C/Fortran/FIAT/ecTrans prototype on Windows (`skyborn_dev`):

- **v0.1.0a0 O320 -> O480 Spectral Benchmark (137L `t`, 421,120 -> 938,880 pts)**:
  - `chunk_size=16`: `13.83 s` | `chunk_size=64`: `12.54 s` (native-only rerun `17.91 s`) | `chunk_size=None`: `11.14 s`.
- **v0.1.0a0 O320 -> O480 -> O320 137-Level Temperature Roundtrip**:
  - Global `rmse = 0.14457 K`, `max_abs = 8.52429 K`, `relative_rmse = 0.00461448` (`< 0.01` threshold), worst level `L137` `relative_rmse = 0.0236437` (`< 0.03` threshold).
- **v0.1.0a0 O96 Native FULLPOS Pressure Levels vs Official ERA5 Pressure Levels (200/300/400/500 hPa, 4 times)**:
  - `t`: `rmse = 0.188270 K` | `u`: `rmse = 0.134141 m/s` | `v`: `rmse = 0.099900 m/s` | `q`: `rmse = 4.00771e-6 kg/kg`.
- **v0.1.0a0 O96 Model-Level PP-Chain Smoke (prior to CY49R1 `CDCONF='M'` identity fix)**:
  - Legacy PP-chain changed `t` by `0.566 K`, `u` by `4.017 m/s`, `v` by `2.702 m/s` on identical hybrid grids; resolved in v0.2.0a0 Pure-Rust via authentic `CDCONF='M'` exact `0.0` identity.
