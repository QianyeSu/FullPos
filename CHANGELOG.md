# Changelog

All notable changes to `fullpos` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.6.0] - 2026-12-14

### Added
- **Pure-Rust CY49R1 atmospheric physics (`fullpos-physics` &amp; `fullpos.physics`) (`#152`–`#157`)**: added the standalone `fullpos-physics` workspace crate, PEP 562 lazy `fullpos.physics` facade, and `.fp` xarray/Dask accessors covering all 7 OpenIFS CY49R1 physics modules:
  - `moist_thermo`: `diagnose_satur`, `diagnose_cuadjtq`, `diagnose_wet_bulb_temperature`, `diagnose_lcl`, `clip_supersaturation`, and `MoistThermoConstants`.
  - `surface_layer`: `diagnose_monin_obukhov_from_fluxes`, `diagnose_monin_obukhov_from_profile`, `diagnose_sea_roughness`, `diagnose_screen_level`, `diagnose_ocean_skin_temperature`, and `SurfaceLayerConstants`.
  - `pbl`: `diagnose_pbl_height`, `diagnose_eis`, `diagnose_inversion_strength`, `diagnose_convective_velocity_scale`, `diagnose_layer_richardson`, `diagnose_turbulence_edr`, `diagnose_cat_ellrod`, `diagnose_refractivity_ducting`, `diagnose_tofd`, `PblConstants`, and `O(ncol)` streaming accumulators (`StreamingPblHeightAccumulator`, `StreamingInversionAccumulator`, `StreamingDuctingAccumulator`).
  - `clouds_fog`: `diagnose_cloud_cover`, `diagnose_cloud_base_and_levels`, `diagnose_precip_type`, `RADVIS` `diagnose_visibility`, `diagnose_visibility_with_aerosol_model`, 4-layer marine `diagnose_sea_fog`, `CloudFogConstants`, `VisibilityThresholds`, and `StreamingCloudCoverAccumulator` / `StreamingCloudBaseLevelsAccumulator` / `StreamingSeaFogAccumulator`.
  - `aerosol`: `diagnose_sea_salt_emission`, `diagnose_dust_emission_potential`, `diagnose_aerosol_optics_550nm`, `diagnose_aerosol_lidar_532nm`, `CamsHygroscopicExtinction`, and `AerosolConstants`.
  - `convection`: `diagnose_cape_cin`, `diagnose_convective_env_init`, `diagnose_convective_base`, `diagnose_edmf_pbl`, `diagnose_convective_ascent`, `diagnose_convective_cloud_diag`, `diagnose_lightning`, `diagnose_lightning_nox`, `diagnose_lightning_and_nox`, `ConvectionConstants`, `ConvectionDiagConfig`, `NjktLevels`, and `StreamingLightningAccumulator`.
  - `gravity_wave`: `diagnose_sso_setup`, `diagnose_sso_profile`, `diagnose_sso_drag`, `diagnose_spectral_gwd`, `diagnose_spectral_gwd_simplified`, `GravityWaveConstants`, `GravityWaveConfig`, and `GwdLevels`.
- **CY49R1 `arpifs/adiab` hybrid dynamics, `GPMASSCOR`, &amp; spherical spectral operators (`#158`)**: added `diagnose_gphpre_extended` (`GPHPRE_EXTENDED`), `diagnose_gpgrxyb` (`GPGRXYB`), `diagnose_gpgrgeo` (`GPGRGEO`), `diagnose_gpgrp` (`GPGRP`), fused `diagnose_geopotential_gradient` and `diagnose_pressure_gradient_force`, `diagnose_gpcty` (`GPCTY`), `diagnose_gppwc` (`GPPWC`), `diagnose_gptco3` (`GPTCO3`), `HybridDynamicsConstants`, and `O(ncol)` `StreamingColumnTracerAccumulator` in `fullpos-vertical`; added `diagnose_gpmasscor` (`GPMASSCOR` proportional and weighted surface-pressure mass conservation), `solve_spherical_poisson`, `spectral_flux_divergence`, Rust `SpectralPlan::grid_area_mean`, and `MassCorrectionConstants` in `fullpos-spectral` and `fullpos.mass_correction`, with `.fp` DataArray/Dataset accessors.
- **CF hybrid-sigma coordinates &amp; `standard_surface_pressure` (`#136`, `#143`)**: added CF-convention hybrid-sigma coordinate resolution (`hyai * P0 + hybi * PS`, `lev`/`ilev`, `formula_terms`) and exposed `ThermodynamicConstants.standard_surface_pressure`.

### Changed &amp; Performance
- **Cross-layer Rust, PyO3 &amp; Python deduplication (`#118`, `#119`, `#146`–`#151`)**: consolidated PyO3 FFI marshaling across `fullpos-py`, unified monolithic and streaming kernels across `fullpos-vertical`, `fullpos-spectral`, and `fullpos-horizontal`, unified Python dispatch/streaming wrappers, and normalized internal helper names (`da`/`labeled`/`lazy`), keeping the Linux `x86_64` `cp312` `--release` wheel at **`7.91 MiB`** (**`8,291,029` bytes**, below the `<= 8 MiB` CI ceiling).

### Fixed
- **CY49R1 parity &amp; streaming fixes (`#127`, `#131`–`#135`, `#141`)**: aligned `StreamingWindGustAccumulator` and 3D wind gust with CY49R1 `SPPGUST` (`#131`), aligned `StreamingPrecipitationTypeAccumulator` and 3D `ptype` with OpenIFS `PA`/`NA` and wet-bulb parity while specializing wet-bulb tiles and wiring planner auto-streaming (`#132`, `#133`, `#134`), rewrote `StreamingTropopauseAccumulator` for full WMO/`TROPLEV` parity and planner integration (`#135`), aligned `PPLTW`, `PPSTA`/`PPT` `VP00`, and streaming `PPGEOP` exact-level brackets with official OpenIFS CY49R1 (`#141`), and resolved a `runtime_config` test race plus cross-chunk `f64` Helmholtz parity (`#127`).

### Testing &amp; CI
- **Compiled Golden Reference parity gates &amp; workspace verification (`#137`, `#139`, `#145`, `#153`–`#158`)**: added compiled official OpenIFS CY49R1 Fortran, `ecTrans`, `gsw`/`xgcm`, `ESMF`/`xESMF`, and `pyproj` Golden Reference parity suites — passing **`124` Golden parity tests across `10` suites**, **`389` Rust workspace `--release` tests**, and **`1,367` Python suite tests** (`14 skipped`, `0 failed`).
- **Diff-aware verification &amp; CI guardrails (`#128`, `#129`, `#130`, `#138`)**: added diff-aware `fast_verify` with 5-crate test selection, `nextest`, and rolling cache (`#128`), alongside `api.rst` export sync checks, streaming memory regression tests, internal naming/oversized-file/new-export doc guardrails, and issue-suffix-free test filename enforcement (`#129`, `#130`, `#138`).

## [0.5.0] - 2026-12-10

### Added
- **Hardware × operator × data dynamic planner & byte-bounded caches (`#98`, `#106`)**: exposed `OperatorCostProfile`, `HardwareSnapshot`, `DataFootprint`, `probe_hardware_snapshot()`, and `plan_dynamic_batch_size()`, wired end-to-end `PlannerPolicy` / `ResourceBudget` planning with byte-bounded internal Rust LRU caches and `repack_contiguous_tiles` / zero-allocation scratch reuse across vertical, spectral, and horizontal pipelines.
- **High-level vertical, thermodynamic, weather & ocean streaming (`#99`)**: automatically wired `StreamingVerticalInterpAccumulator`, `StreamingHeightInterpAccumulator`, `StreamingConservativeRemapAccumulator`, `StreamingColumnIntegralAccumulator`, `StreamingColumnCumsumAccumulator`, `StreamingMassStreamfunctionAccumulator`, `StreamingVerticalVelocityAccumulator`, `StreamingOceanVerticalAccumulator`, and bottom-up early-exit weather/thermo accumulators into high-level APIs (`pressure`, `eta`, `height`, `model_level`, `potential_temperature`, `potential_vorticity`, `temperature`, `conservative`, `column_integral`, `thermodynamics`, `weather`, `remap_927`, `sl3d`, `ocean`, and `ocean_cgrid`) with `ResourceBudget` / `OperatorCostProfile` slabbing and OpenIFS parity guards.
- **Spectral, Helmholtz, Schmidt, LAM/E-zone, Nabla & filter streaming (`#96`, `#100`)**: added `iter_spectral_synthesis_slabs()` and `iter_spectral_wind_synthesis_slabs()` and wired dynamic `chunk_size="auto"` + `ResourceBudget` / `OperatorCostProfile` slabbing across `spectral`, `schmidt`, `lam_ezone`, `operators`, and `filters` (`core`, `spectral`, `frame`), keeping unconstrained contiguous single-pass Rust calls on the zero-overhead monolithic fast path.
- **Horizontal/CSR streaming, weights I/O, area/surface/masks & unified `.fp` / `api.py` parity (`#101`)**: added row-tiled and two-pass counting CSR assembly (`build_row_tiled_csr`, `chunks_to_csr`, `apply_csr_slabs`) in `fullpos-horizontal`, bounded-chunk streaming FPW/ESMF/SCRIP weights I/O, active `ResourceBudget` / `OperatorCostProfile` + Dask chunked execution across `horizontal`, `conservative`, `gridbox_stats`, `unstructured`, `vector`, `regridder`, `area`, `surface`, and `masks`, plus unified `_FullposAccessorBase` `.fp` accessors (including `ocean_*`, `ocean_sigma_to_depth`, `cgrid_*`, `regrid_zarr`, `plan_stream_regrid`, `stream_regrid`, `interpolate_3d_points`, and `sample_trajectories`) and synced PEP 562 lazy `fullpos.api` exports.

### Performance
- **Wheel binary footprint reduction & `f64`-kernel de-genericization (`#97`, `#103`)**: enabled `opt-level = "s"` for the PyO3 glue crate `fullpos-py` and consolidated `f32` / `f64` computational inner loops into `f64` core kernels with boundary conversion (shrinking release wheels to **`6.51 MiB`** Windows / **`6.42 MiB`** Linux after `#103`, and **`6.63 MiB`** Linux after `#101`, well below `< 8 MiB`).
- **Zero-slowdown dynamic streaming & peak `VmHWM` savings (`#99`, `#100`, `#101`, `#106`)**: `W2 IVT f64` reached **1.21× speedup** with **−58.1%** `VmHWM` (`#106`); `F160` `diagnose_ivt` under `resource_budget(max_mem="256MiB")` cut peak `VmHWM` **−58.3%** (`566.7 → 236.3 MiB`, `max_abs=0.0`) (`#99`); `137L F320` `helmholtz_decomposition(chunk_size="auto")` matched/beat monolithic (`5.406 s` vs `5.584 s`, **1.03×**, `max_abs=0.0`) (`#100`); `O128→F128` bilinear CSR and `H32→F64` row-tiled conservative CSR stayed bounded within `256 MiB` at exact `0.0` parity (`#101`).

### Fixed
- **Exact OpenIFS CY49R1 parity in `PPGEOP` & `FPCINCAPE` streaming (`#113`)**: upgraded `StreamingVerticalInterpAccumulator("ppgeop")` to match `pressure_ppgeop_with_constants` across moist virtual-temperature departures (`R(q) * T - Rd * T_ICAO`), below-surface `CTSTAR` extrapolation (`pt > ps`), and top-level `GPHPRE` handling (`max_rel = 4.21e-15` vs monolithic on `F160`, `−24.3%` `VmHWM` under `resource_budget(max_mem="256MiB")`), and replaced the dry-adiabatic `StreamingCapeCinAccumulator` proxy with shared moist-adiabatic Newton `fpcincape_step_point_undiluted` / `fpcincape_ascent_point_undiluted` ascent returning `lcl_level`, `lfc_level`, and `el_level` at exact `0.000e+00` bit-level parity across all 8 CAPE/CIN outputs.

## [0.4.1] - 2026-12-09

### Added
- **Configurable `PlannerPolicy` for dynamic resource planning (#94)**: exposed `PlannerPolicy` (immutable dataclass with `.replace()`, `.to_dict()`, `.from_mapping()`, and zero-config `None` / `"auto"` defaults across `plan_stream_regrid`, `plan_worker_pool`, `plan_vertical_chunk_levels`, `stream_regrid`, `regrid_zarr`, and `.fp` accessors), exposing the headroom fraction (`0.70`), low-RAM host clamping threshold (`32 GiB`), worker min budget (`64 MiB`), RSS governor spike/backoff/growth ratios, hysteresis, step bounds, and GPU/shared-storage sizing knobs without wheel recompilation.
- **Process-wide `RuntimeConfig` & cache capacity governance (#94)**: added `RuntimeConfig`, `get_runtime_config()`, `set_runtime_config()`, `reset_runtime_config()`, and `runtime_config()` context manager alongside `FULLPOS_*` environment variable initialization for all internal plan/thread-pool LRU capacities, FCT/tile/scratch limits, and numerical geometry tolerances (evicting excess cache entries immediately on capacity reduction), plus `clear_caches(include_thread_pools=...)`.
- **Exposed diagnostic, FE, & `top_pressure` parameters (#94)**: added `ThermodynamicConstants.top_pressure` (`TOPPRES` default `0.1 Pa`), `TropopauseConfig` (`lapse_rate`), `CapeBounds` (`t_min`, `t_max`, `q_min`, `q_max`, `min_deriv`), `PtypeThresholds` (`t_melt`, warm-nose / refreezing energy thresholds), `diagnose_srh(..., storm_deviation=7.5)`, `diagnose_wind_gust(..., von_karman=0.4)`, streaming `lapse_rate`/`t_melt`/`warm_nose_offset` kwargs, and FE Newton/tolerance parameters (`epsilon`, `max_epsilon_attempts`, `quad_newton_max_iters`) on `fe_interpolate` / `Regridder(..., method="fe")`.

### Performance
- **Zero-overhead fast-path preservation (#94)**: kept default zero-config hot paths bit-identical via zero-sized `DefaultCapeBounds` / `DefaultPtypeThresholds` trait dispatch, restored inline 4-ring `FtinvTileScratch` buffers, and preserved compile-time `TOPPRES` constant folding on `DefaultThermo` (paired `--release` benchmarks within `[-1.93%, +0.67%]` across all 14 kernels; `manylinux_x86_64` wheel delta `+77.80 KiB`).

## [0.4.0] - 2026-12-09

### Added
- **Multi-process concurrency safety & worker-pool planner (#65, #70, #77)**: added `plan_worker_pool()`, `WorkerPoolPlan`, `configure_worker_env()`, `FULLPOS_NUM_WORKERS`, low-RAM (`<= 32 GiB`) single-worker clamping, cross-platform topology/NUMA/storage-aware memory sizing, `CooperativeHostLease`, `CooperativeLedgerSnapshot`, `AdaptiveVerticalChunker`, shared mmap accounting, and `.fp.plan_worker_pool()`.
- **Scoped Rayon thread control & outer `resource_budget` (#71, #79, #80)**: added `scoped_threads()`, `ResourceBudget`, `num_threads` forwarding across Python/xarray/Zarr entrypoints, and unified `crate::detach_scoped(...)` across all Rayon-backed `fullpos-py` modules.
- **Stateful cross-chunk vertical streaming & fused 17-moment budget accumulator (#66, #74, #78, #91, #92)**: added `StreamingColumnIntegralAccumulator`, `StreamingBudgetAccumulator` (`finalize_budget(..., consume=True)` and `formulation="coupled" | "atmospheric" | "classic"` selector across Rust, PyO3, Python, and `.fp.streaming_budget`), `StreamingConservativeRemapAccumulator`, `StreamingVerticalInterpAccumulator`, `StreamingOceanVerticalAccumulator`, bottom-up early-exit weather accumulators (`FreezingLevel`, `CloudBase`, `Srh`, `WindGust`, `PrecipitationType`, `CapeCin`, `Tropopause`), `HydrostaticStreamState`, `ChunkSeamState`, `StreamingMemoryEstimate`, `plan_vertical_chunk_levels()`, and ultra-low-RAM `chunk_levels=1` adaptation.
- **Open `ThermodynamicConstants` parameter interface (#67, #80)**: added validated immutable `ThermodynamicConstants` (defaulting bit-exact to OpenIFS CY49R1 `YOMCST` with field-level overrides, `from_mapping`, `.replace()`, and CF `history` provenance) across vertical diagnostics, legacy `pp_chain` (`ppt_old`, `ppgeop`, `pppmer`), `seapre`, and streaming accumulators.
- **Prefix-free vertical calculus & multi-grid overturning circulation (#69)**: added `column_cumsum()`, native 7-grid `mass_streamfunction()` (`StreamingMassStreamfunctionAccumulator`), and continuity `vertical_velocity()` (`StreamingVerticalVelocityAccumulator`) with `.fp` accessor bindings.
- **Explicit Gaussian `ntrunc` up to transform limit (#68)**: enabled explicit `ntrunc` up to `min(nlat - 1, max_nlon // 2 - 1)` (e.g., `T639` on `F480`) in public `spectral_fit`, `spectral_vordiv`, `spectral_synthesis`, and `regrid` APIs while preserving backward-compatible defaults.
- **CI quality & architectural guardrails (#76, #89, #90)**: added doc-only CI change filtering, workspace `clippy.toml` (`-D clippy::disallowed_methods` on bare `Python::detach`), `ruff` static lint, `tools/check_ci_guardrails.py` (privacy, AST lazy-import boundary, PR-diff `dead_code`/milestone checks), and a multiprocess rolling-hash token CPD (`<= 2%`) guard.

### Performance
- **Unified PyO3 FFI & workspace deduplication (#81, #82, #83, #85, #86, #87)**: consolidated NumPy marshaling into `crate::ffi`, deduplicated horizontal/vertical/spectral/Python helpers (`stats_kernels.rs`, `grid_bounds.rs`, tiled `pp_chain.rs`, `_grid_utils.py`, `_vertical/_hybrid.py`, `_spectral_common.py`), hoisted `ppsta_icao_zp_with_tc` and `Poly2D<N>` stack clipping, accelerating `streaming_remap_ppm` `-16.98%`, `gridbox_median_f80` `-17.65%`, `pp_hybrid_ppt` `-9.25%`, cold import `62.36 → 53.09 ms`, and shrinking combined Windows `.whl` size to **`8,123,091 B` (`7.75 MiB`)**.
- **Cross-chunk zero-copy streaming & MSF polish (#66, #69, #74)**: reduced vertical streaming overhead via borrowed homogeneous `Cow` slices, tiled MSF scratch reuse, `consume=True` zero-copy `finalize`, and zero eager Dask `.compute()` triggers (`#80`/`#84`).

### Fixed & Changed
- **API exports, lazy `xarray` imports, and CI/platform stability (#72, #73, #75, #80, #84, #88)**: fixed top-level `_OBJECT_EXPORTS`, `spectral_regrid(nonlinear=...)`, `Diagnose`/legacy constant validation parity, lazy `_xarray_compat` boundaries on pure-NumPy vertical paths, ARM64/Windows CI compatibility (including `90`-minute wheel build timeouts across all platforms), domain-based streaming module naming, and comprehensive documentation (public Python docstrings & Rustdoc enrichment, `AGENTS.md` §7 cross-layer code topology map, `tools/code_topology.py`, `llms.txt`, and `docs/implementation_status.rst`).

## [0.3.0] - 2026-12-07

### Added
- **Native xarray `.fp` DataArray & Dataset accessors (#63)**: added idempotent, warning-free `register_xarray_accessor()`, `FullposDataArrayAccessor`, and `FullposDatasetAccessor` covering 27 fluent methods (including `regrid`, `spectral_regrid`, `vertical_interpolate`, `nabla_gradient`, and `plan_stream_regrid`) while preserving PEP 562 lazy startup.
- **Complete PEP 561 static typing (`py.typed` & `_fullpos_rs.pyi`) (#64)**: shipped `src/fullpos/py.typed`, `_types.py`, 222-symbol runtime-matched `_fullpos_rs.pyi` stubs, `if TYPE_CHECKING:` re-exports across all PEP 562 lazy hubs, `@overload` return-type narrowing, and `mypy` verification across Python 3.10 & 3.12 in CI.
- **Cloud-native Zarr v3 / Icechunk streaming & Rust memory-adaptive planner (#59, #62)**: added chunk-aligned out-of-core `stream_regrid` / `regrid_zarr` over Zarr v3 (`ShardingCodec`) and Icechunk stores paired with `fullpos-core`'s cross-platform OS/cgroup/Slurm/PBS memory probe (`probe_system_memory`, `plan_stream_regrid`, `StreamRegridPlan`) and a closed-loop live RSS governor.
- **Persistent `.fpw` mmap weight caches, lazy Dask & ESMF/SCRIP/CDO interop (#45, #55)**: added `Regridder.save_weights()` / `Regridder.from_weights(mmap=True)` / `to_scipy_csr()` / native lazy `dask.array.map_blocks`, plus lossless COO→CSR NetCDF interoperability (`from_esmf_weights`, `from_scrip_weights`, `to_esmf_weights`, `to_scrip_weights`).
- **Native Linux `aarch64` (`manylinux2014_aarch64`) wheels (#19)**: expanded release wheel matrix onto native ARM64 runners alongside Linux `x86_64`, macOS `arm64`/`x86_64`, and Windows `x86_64` (30 binary-only wheels across `cp310`–`cp315`).
- **LAEA, geostationary `space_view`, Cubed-Sphere, area cropping & FrameFilter (#50, #51, #57)**: added `laea_grid`, WMO GDT 3.90 `space_view_grid` (with off-disk NaN masking), 6-panel `CubedSphereGrid`, MIR geographic `crop_area` / `shift_longitude` (including antimeridian & RGG/HEALPix/ORCA support), and MIR `FrameFilter` (`frame_filter`, `frame_expand`, `frame_indices`).
- **2nd-order, mass-weighted & positive-definite FCT/CAAS conservative remapping, GridBoxStatistics, NonLinear & 3D vector winds (#20, #42, #48, #52, #56)**: added Barth–Jespersen 2nd-order and `mass_weighted_conservative_interpolate`, Clip-And-Assured-Sum (`caas_filter`) positivity preservation, 13-metric `gridbox_statistics`, unified MIR `NonLinear` missing-value policies, and 3D unit-sphere Cartesian `regrid_vector` eliminating polar singularities.
- **Spherical FVM `NablaFilter` operators (#34)**: added pure-Rust conservative finite-volume `nabla_gradient`, `nabla_divergence`, `nabla_curl`, and `nabla_laplacian` over masked ocean ORCA, HEALPix, projected, Gaussian, LL, and unstructured meshes.
- **MIR spectral filters, LAM E-zone & full tilted/stretched Schmidt SH transforms (#15, #44, #49)**: added `cesaro_summation_filter`, `bandpass_spectral_filter`, `kinetic_energy_spectrum()`, OpenIFS LAM Boyd/Davies bi-periodic extension zone (`lam_extend_ezone`, `lam_crop_ci_domain`), and full ARPEGE/Schmidt stretched spherical harmonic forward/inverse transforms & vector rotation.
- **OpenIFS 927 3D terrain-following remapping, conservative vertical PPM & 3D Semi-Lagrangian trajectories (#46, #58, #60)**: unlocked `APACHE PORO1 != PORO2` (`remap_model_levels_3d`), added 1st-order & Colella–Woodward/Lin PPM `vertical_conservative_remap`, and implemented `LAITLI`/`LAITRI`/`LAITRIQM3D`/`LAITVSPCQM`/`LAITRI_WENO` `interpolate_3d_points` & `sample_trajectories`.
- **Synoptic weather & vertical column integral diagnostics (#47, #54)**: added `diagnose_freezing_level` (`FPZ0`), `diagnose_wind_gust` (`FPGUST`), `diagnose_precipitation_type` (`PTYPE`), `diagnose_cloud_base`, and generic mass-weighted `column_integral`, `diagnose_tcwv`, `diagnose_ivt`, and `diagnose_column_energy`.
- **Coupled ocean vertical & Arakawa-C staggered grid support (#43, #53)**: added `ocean_vertical_interpolate` (`z`/`sigma`/`isopycnal`), `ocean_potential_density`, and `ArakawaCGrid` coastline-aware flux-, curl-, and divergence-preserving `regrid_staggered_vector`, `cgrid_divergence`, and `cgrid_vorticity`.
- **Interactive Architecture Atlas (`docs/atlas.html`) (#33)**: added a self-contained visual architecture map tracking FullPos, OpenIFS CY49R1, ECMWF MIR, and Ocean modules.

### Performance
- **Bit-exact Python/FFI hot-path optimization (#14)**: accelerated `expand_profile_to_coefficients` **154.3×**, multi-variable unstructured/HEALPix/conservative Dataset pipelines **2.2×–8.36×**, `vertical_interpolate` (`theta`/`height`) **3.05×–3.31×** (`-43%` pyPeak, `-289 MiB` `ΔVmHWM`), `spectral_regrid` **2.55×** (`-50%` pyPeak, `-206 MiB` `ΔVmHWM`), and reduced `fpuv2kp` / `helmholtz` `ΔVmHWM` by **313–520 MiB** at exact `0.0` `max_abs` parity.
- **Fused spectral diagnostics (#15)**: reduced Python peak memory by **99.4%** in `fpuv2kp_spectral` (`857.9 → 5.4 MiB`) and **97.3%** in fused `kinetic_energy_spectrum()`, while speeding up `bandpass_spectral_filter` **1.21×** (`-48%` `ΔRSS`).
- **2nd-order conservative, FCT, mmap & cubed-sphere speedups (#42, #45, #56, #57)**: achieved **>370×** faster cold plan build than `ESMF 7.1.0r` with lower RMSE; **14.7×** faster SpMM than SciPy on `O320→LL0.25` with **`0.0 MiB` `Private_Dirty`** shared across 4 `spawn` workers; **2.8×** FCT/CAAS speedup with `~0 MiB` scratch overhead; and **19.6×–73×** cubed-sphere regridding speedup (`C96→F160`).
- **Streaming `O(1)` memory & zero-buffer vertical/trajectory kernels (#58, #59, #60, #62)**: kept `O320→F480` Zarr v3 streaming flat at **`395.2 → 395.6 MiB` `VmHWM`** across 32→128 frames (`1.76 GiB` stream, `sharded_32` in `2.05 s`, closed-loop governor `-75.8%` vs unthrottled coalescing); sped up 927 `LESCALE` **2.1×–2.75×** with zero 3D target pressure allocation; and saved **305 MiB** `VmHWM` via L1-tiled multi-field SL3D fusion.

### Changed
- **Clean GRIB & Python toolchain boundaries (#13, #16, #18)**: removed `to_grib` and legacy `eccodes`/`cfgrib` dependencies in favor of clean `gribx>=0.5.0` interoperability with CF-1.8 `grid_mapping` hygiene, raised minimum Python version to **`>=3.10`**, deduplicated internal grid helpers, and standardized feature-based test naming.

## [0.2.1] - 2026-12-03

### Added
- **ECMWF MIR 1.30.2 unstructured, curvilinear & HEALPix horizontal engines**: added pure-Rust 3D unit-sphere `SphereKdTree` `VoronoiMethod` (all 13 `VoronoiStatistics`), `KNearest` (6 pickers, 11 weightings incl. Pseudo-Laplace & coastal LSM), `FiniteElement` (`Triag3D` / isoparametric Newton `Quad3D` / ORCA), and `Restructure` inverse scatter.
- **PEP 562 lazy top-level imports**: deferred heavy NumPy/xarray/native imports until first call for fast bare `import fullpos` startup.

## [0.2.0] - 2026-12-03

### Added
- **CY49R1 edge kernels, 1st-order MIR conservative remapping, LAM `etrans`, & HEALPix**: added full `gridbox` conservative interpolation (`SeparableRings`, `HealpixQuadtree`, analytical Górski polar caps), OpenIFS limited-area bi-Fourier spectral transforms, and iso-latitude HEALPix spherical harmonics.
- **PyPI packaging & visual documentation**: split minimal [`README_PYPI.md`](README_PYPI.md) from [`README.md`](README.md) with Light/Dark SVG benchmark and architecture plates.

## [0.1.0] - 2026-12-03

### Added
- **Initial standalone pure-Rust OpenIFS CY49R1 `FULLPOS` & `ecTrans` release**: shipped zero-dependency binary wheels (`fullpos-core`, `fullpos-horizontal`, `fullpos-spectral`, `fullpos-vertical`, `fullpos-py`) eliminating `gfortran`, `libopenblas`, `libfftw`, `FIAT`, `ecTrans`, and MPI runtime linkage while delivering 10×–62× speedups and up to 94.8% peak `VmHWM` reduction against legacy Fortran baselines.

[Unreleased]: https://github.com/QianyeSu/FullPos/compare/v0.6.0...HEAD
[0.6.0]: https://github.com/QianyeSu/FullPos/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/QianyeSu/FullPos/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/QianyeSu/FullPos/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/QianyeSu/FullPos/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/QianyeSu/FullPos/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/QianyeSu/FullPos/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/QianyeSu/FullPos/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/QianyeSu/FullPos/releases/tag/v0.1.0
