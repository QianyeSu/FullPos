# Changelog

All notable changes to `fullpos` are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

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

[Unreleased]: https://github.com/QianyeSu/FullPos/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/QianyeSu/FullPos/compare/v0.2.1...v0.3.0
[0.2.1]: https://github.com/QianyeSu/FullPos/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/QianyeSu/FullPos/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/QianyeSu/FullPos/releases/tag/v0.1.0
