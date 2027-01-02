# FullPos Agent & Developer Guide (`AGENTS.md`)

**FullPos** (`fullpos`) is a standalone Pure-Rust ECMWF OpenIFS CY49R1/CY50R1 `FULLPOS`, `ecTrans`, and `MIR` atmospheric & oceanic post-processing engine for Python (`>= 3.10`), backed by a single PyO3 extension (`fullpos._fullpos_rs`) with zero Fortran, C, FIAT, OpenBLAS, or MPI runtime dependencies.

> **Startup hygiene**: `import fullpos` uses PEP 562 lazy imports and does **not** import `numpy`, `xarray`, `pandas`, `zarr`, `dask`, or `fullpos._fullpos_rs` until a symbol is accessed. Preserve this lazy boundary in scripts and integrations.

---

## 1. Capability Routing Matrix

Always route tasks to the native FullPos API below instead of writing pure-Python / SciPy / NumPy loops or falling back to external Fortran/C wrappers.

| Task | Native FullPos API | Common Anti-Pattern / Fallback to Avoid |
| :--- | :--- | :--- |
| Global Gaussian spectral regridding (`O`/`F`/`N`) | `spectral_regrid`, `regrid(..., method="linear" \| "spectral")`, `Regridder`, `da.fp.spectral_regrid(...)` | Do not manually loop over levels with `scipy` or re-implement spherical harmonics in Python. |
| Spectral transforms, wind synthesis, vorticity/divergence | `spectral_fit`, `spectral_synthesis`, `spectral_vordiv`, `spectral_wind_synthesis`, `fpuv2kp`, `helmholtz_decomposition`, `spectral_streamfunction_velocity_potential` | Do not compute `u, v` -> `vo, div` or `psi, chi` via finite differences on Gaussian grids when spectral accuracy is needed. |
| Spectral filtering & KE spectrum | `spectral_filter`, `spectral_filter_fused`, `level_specific_spectral_filter`, `cesaro_summation_filter`, `bandpass_spectral_filter`, `kinetic_energy_spectrum`, `StretchedSpectralFilter` | Do not unpack full 3D spectral arrays just to apply weights; use fused `spectral_filter_fused` / `kinetic_energy_spectrum`. |
| Limited-area Bi-Fourier transforms & E-zone | `LamSpectralTransform`, `lam_extend_ezone`, `lam_crop_ci_domain`, `lam_next_fft_size`, `lam_fit`, `lam_synthesis`, `lam_uv_to_vordiv`, `lam_vordiv_to_uv` | Do not apply periodic 2D FFTs to non-periodic regional domains without `lam_extend_ezone` (`"boyd"`, `"spline"`, `"cosine"`). |
| Stretched / tilted ARPEGE Schmidt transforms | `schmidt_coordinates`, `schmidt_map_factor`, `schmidt_rotate_winds`, `schmidt_spectral_fit`, `schmidt_spectral_synthesis`, `schmidt_spectral_regrid`, `schmidt_spectral_regrid_vector` | Do not use standard unstretched spherical harmonics on stretched (`rstret != 1`) or tilted (`lat_p != 90`) grids. |
| Horizontal scalar regridding (`LL`, `F`/`O`/`N`, `H`, `C`, `Projected`, `Curvilinear`, `Unstructured`) | `regrid`, `horizontal_interpolate`, `Regridder`, `da.fp.regrid(...)` | Do not interpolate `q` or precipitation with unconstrained higher-order splines; use `method="quadratic12_monotonic"` or `conservative_interpolate` with `property_preservation="fct" \| "caas"`. |
| Masked surface / coastal / SST interpolation | `masked_surface_interpolate`, `horizontal_interpolate(..., source_mask=..., target_mask=...)`, `land_sea_mask_to_grid` | Do not pass masked land/ocean fields to global spectral transforms; avoid naive bilinear interpolation that bleeds land values across coastlines. |
| Conservative area / mass-weighted remapping & cell stats | `conservative_interpolate`, `mass_weighted_conservative_interpolate`, `caas_filter`, `gridbox_statistics`, `grid_cell_areas` | Do not use unweighted spatial averages when mass or area conservation is required. |
| Unstructured / curvilinear / swath regridding | `knn_interpolate`, `voronoi_interpolate`, `fe_interpolate`, `restructure_interpolate` | Do not build `scipy.spatial.cKDTree` or `scipy.interpolate.griddata` in Python; use Rust KD-tree / Möller–Trumbore FE / `.fpw` mmap weights. |
| Coupled 2D vector wind / current regridding | `regrid_vector`, `vector_interpolate`, `Regridder.apply_vector`, `da.fp.regrid_vector(...)` | Do not interpolate `(u, v)` as independent scalars near the poles (`+/-90 deg`); `regrid_vector` interpolates in 3D unit-sphere Cartesian `(vx, vy, vz)`. |
| Staggered Arakawa-C ocean operators & remapping | `ArakawaCGrid`, `cgrid_divergence`, `cgrid_vorticity`, `cgrid_to_agrid`, `agrid_to_cgrid`, `regrid_staggered_vector` | Do not interpolate C-grid staggered faces `(u, v)` as colocated A-grid points without metric/mask awareness. |
| Spherical finite-volume horizontal operators | `nabla_gradient`, `nabla_divergence`, `nabla_curl`, `nabla_laplacian`, `da.fp.nabla_*` | Do not write naive `np.gradient` divided by `cos(lat)` across poles, reduced Gaussian rings, or masked coastlines. |
| Area cropping, longitude wrap & LBC frames | `crop_area`, `shift_longitude`, `frame_filter`, `frame_expand`, `frame_indices` | Do not use `np.roll` or `xarray.sel` on packed `O*`/`N*`, `H*`, or antimeridian-crossing meshes. |
| Weight persistence & ESMF/SCRIP/CDO interop | `Regridder.save_weights`, `Regridder.from_weights(..., mmap=True)`, `load_esmf_weights`, `load_scrip_weights`, `save_esmf_weights`, `save_scrip_weights` | Do not recompute sparse weights per job or hand-parse SCRIP/ESMF NetCDF COO tables in Python. |
| Out-of-core Zarr v3 / Icechunk streaming | `plan_stream_regrid`, `stream_regrid`, `regrid_zarr`, `ds.fp.stream_regrid(...)` | Do not call `.compute()` or load full 4D datasets into RAM before regridding. |
| Multi-process & low-RAM concurrency sizing | `plan_worker_pool`, `probe_system_memory`, `configure_worker_env`, `plan_vertical_chunk_levels`, `ds.fp.plan_worker_pool(...)` | Do not spawn blind `ProcessPoolExecutor(max_workers=os.cpu_count())` on <= 32 GiB laptops or inside Rayon threads (causes RSS duplication, swap, and oversubscription). |
| Vertical interpolation (`P`, `theta`, `T`, `H`, `FL`, `PV`, `eta`, `model_level`, 927) | `vertical_interpolate`, `vertical_conservative_remap`, `remap_model_levels_3d`, `apache_pressure_interpolate` | Do not allocate full 3D hybrid pressure arrays `(ncol, nlev)` in Python; FullPos evaluates `(ak, bk, sp)` on the fly inside cache-resident tiles. |
| 3D Semi-Lagrangian point & trajectory sampling | `interpolate_3d_points`, `sample_trajectories` | Do not loop over departure points in Python with `scipy.interpolate.RegularGridInterpolator`. |
| Vertical column integrals & cumulative integrals | `column_integral`, `column_cumsum`, `diagnose_tcwv`, `diagnose_ivt`, `diagnose_column_energy` | Do not materialize intermediate 3D `dp` or 3D flux arrays `(q*u, q*v, DSE, MSE)` in Python. |
| Overturning mass streamfunction (Hadley / Walker) | `mass_streamfunction`, `da.fp.mass_streamfunction(...)` | Do not horizontally regrid reduced Gaussian, HEALPix, Cubed-Sphere, or ORCA data to lat-lon just to compute zonal/meridional MSF. |
| Continuity vertical velocity (`omega`, `w`, `sigma_dot`) | `vertical_velocity`, `ds.fp.vertical_velocity(...)` | Do not confuse continuity integration from `div` / `(u, v)` (`vertical_velocity`) with legacy `PPVVEL` interpolation of an existing `omega` field (`diagnose_vertical_velocity`). |
| Bounded-memory cross-chunk vertical processing | `Streaming*Accumulator` + `plan_vertical_chunk_levels` + `finalize_budget` | Do not load all 137 model levels at once when memory is tight; stream contiguous `[k_start, k_stop)` level slabs. |
| Thermodynamic & severe-weather diagnostics | `diagnose_geopotential`, `diagnose_msl`, `diagnose_relative_humidity`, `diagnose_tropopause`, `diagnose_wet_bulb_potential_temperature`, `diagnose_cape_cin`, `diagnose_srh`, `diagnose_seapre`, `diagnose_freezing_level`, `diagnose_wind_gust`, `diagnose_precipitation_type`, `diagnose_cloud_base`, `diagnose_potential_vorticity` | Do not re-implement OpenIFS `GPRH`/`PPGEOP`/`TROPLEV`/`FPCINCAPE` in Python loops. |
| CY49R1 `adiab` hybrid-level column dynamics | `diagnose_gphpre_extended`, `diagnose_gpgrxyb`, `diagnose_gpgrgeo`, `diagnose_gpgrp`, `diagnose_geopotential_gradient`, `diagnose_pressure_gradient_force`, `diagnose_gpcty`, `diagnose_gppwc`, `diagnose_gptco3`, `HybridDynamicsConstants`, `StreamingColumnTracerAccumulator` | Do not hand-roll terrain-following PGF cancellation or `GPCTY` / `GPPWC` / `GPTCO3` sums in Python. |
| CY50R1 VFE vertical operators & ILMC | `verderfe`, `verints`, `apply_qm_limiter`, `conserve_vertical` | Do not hand-roll tridiagonal P1 VFE derivatives/integrals or monotonic vertical ILMC conservation in Python. |
| `GPMASSCOR` & global spherical Poisson / flux divergence | `diagnose_gpmasscor`, `solve_spherical_poisson`, `spectral_flux_divergence`, `MassCorrectionConstants` | Do not invert `nabla^2 chi = rhs'` via finite differences or apply ad-hoc global pressure shifts outside `GPMASSCOR`. |
| Physics: moist thermo (`fullpos.physics`) | `diagnose_satur`, `diagnose_cuadjtq`, `diagnose_wet_bulb_temperature`, `diagnose_lcl`, `clip_supersaturation`, `MoistThermoConstants` | Do not implement Tetens/mixed-phase saturation or Newton wet-bulb solvers in Python. |
| Physics: Monin–Obukhov & surface layer (`fullpos.physics`) | `diagnose_monin_obukhov_from_fluxes`, `diagnose_monin_obukhov_from_profile`, `diagnose_sea_roughness`, `diagnose_screen_level`, `diagnose_ocean_skin_temperature`, `SurfaceLayerConstants`, `MoninObukhovFluxConfig`, `MoninObukhovProfileConfig`, `OceanSkinConfig` | Do not re-implement `VEXCS` / `VUPDZ0` / `SPPCFL` / `VOSKIN` similarity profiles in Python. |
| Physics: PBL, EIS, turbulence, CAT/MWT EDR & ducting (`fullpos.physics`) | `diagnose_pbl_height`, `diagnose_eis`, `diagnose_inversion_strength`, `diagnose_convective_velocity_scale`, `diagnose_layer_richardson`, `diagnose_turbulence_edr`, `diagnose_upper_level_edr`, `diagnose_multilayer_edr`, `diagnose_low_level_edr`, `diagnose_eddy_diffusivity`, `diagnose_cat_ellrod`, `diagnose_refractivity_ducting`, `diagnose_tofd`, `PblConstants`, `PblHeightConfig`, `UpperLevelEdrConstants`, `MultiLayerEdrConstants`, `LowLevelEdrConfig`, `EddyDiffusivityConstants` | Do not scan vertical Richardson/theta-e profiles, CAT/MWT EDR climatology, 3-layer `SUEDRD`, or microwave refractivity gradients in Python loops. |
| Physics: clouds, icing, `RADVIS` / Météo-France visibility & sea-fog (`fullpos.physics`) | `diagnose_cloud_cover`, `diagnose_cloud_base_and_levels`, `diagnose_precip_type`, `diagnose_icing`, `diagnose_visibility`, `diagnose_visibility_with_aerosol_model`, `diagnose_sea_fog`, `diagnose_hydrometeor_visibility`, `diagnose_dprecips_xfu`, `CloudFogConstants`, `IcingConstants`, `VisibilityThresholds`, `MeteoFranceVisibilityConstants`, `MeteoFrancePrecipConstants` | Do not approximate visibility, icing, `DPRECIPS_XFU`, or 4-layer marine sea-fog regimes outside `RADVIS` / `CLDPP` / `FPICING` kernels. |
| Physics: CAMS aerosol, `EQSAM4clim`, dry deposition & lidar (`fullpos.physics`) | `diagnose_sea_salt_emission`, `diagnose_dust_emission_potential`, `diagnose_aerosol_optics_550nm`, `diagnose_aerosol_lidar_532nm`, `diagnose_eqsam4clim`, `diagnose_eqsam4clim_ifs`, `diagnose_aerosol_gravitational_settling`, `diagnose_aerosol_dry_deposition_velocity`, `diagnose_drydep_season_landuse`, `diagnose_drydep_laminar_resistance`, `diagnose_drydep_surface_resistance`, `diagnose_gas_dry_deposition_velocity`, `CamsHygroscopicExtinction`, `AerosolConstants`, `Eqsam4ClimConstants`, `DryDepositionConstants` | Do not hardcode hygroscopic growth tables, EQSAM4clim equilibrium, dry deposition resistances, or 550/532 nm lidar ratios in Python. |
| Physics: convection, CAPE, EDMF & lightning (`fullpos.physics`) | `diagnose_cape_cin`, `diagnose_convective_env_init`, `diagnose_convective_base`, `diagnose_edmf_pbl`, `diagnose_convective_ascent`, `diagnose_convective_cloud_diag`, `diagnose_convective_lfs`, `diagnose_convective_downdraft`, `diagnose_simplified_updraft`, `diagnose_lightning`, `diagnose_lightning_nox`, `diagnose_lightning_and_nox`, `ConvectionConstants`, `ConvectionDiagConfig`, `NjktLevels` | Do not write iterative parcel-ascent / `CUASCN` / `CUDLFSN` / `CUDDRAFN` / `CULIGHT` / `CULINOX` column loops in Python. |
| Physics: radiation microphysics, cloud optics, McICA, surface blending, supersat & land surface (`fullpos.physics`) | `diagnose_cos_sza`, `diagnose_liquid_effective_radius`, `diagnose_ice_effective_radius`, `diagnose_cdnc_activation`, `diagnose_cdnc_activation_climatology`, `diagnose_ac_cloud_model`, `diagnose_ac_cloud_model2`, `diagnose_mcica_clouds`, `diagnose_mcica_generator`, `tabulate_mcica_xcw`, `diagnose_height_wind`, `diagnose_blending_wind`, `diagnose_cloud_supersatcheck`, `diagnose_supsat`, `diagnose_cloud_satadj`, `diagnose_surface_kinematic_fluxes`, `diagnose_skin_conductivity`, `diagnose_surface_energy_balance`, `diagnose_surface_canopy_resistance`, `diagnose_surface_evap_partition`, `diagnose_urban_canyon_albedo`, `diagnose_surface_gust`, companion `*Constants` | Do not re-implement ACRANEB/McICA subcolumns, CDNC activation, `CLOUD_SATADJ`, or land-surface conductance/energy balance in Python. |
| Physics: SSO & non-orographic GWD (`fullpos.physics`) | `diagnose_sso_setup`, `diagnose_sso_profile`, `diagnose_sso_drag`, `diagnose_spectral_gwd`, `diagnose_spectral_gwd_simplified`, `GravityWaveConstants`, `GravityWaveConfig`, `GwdLevels` | Do not implement blocked-flow Froude or Scinocca spectral wave stress deposition in Python. |
| Ocean vertical interpolation & density | `ocean_vertical_interpolate`, `ocean_potential_density` | Do not ignore bathymetry masking or density inversions; use native EOS-80 / TEOS-10 kernels. |

---

## 2. Multi-Process & Low-RAM Personal-PC Zero-Swap Planner Recipes

FullPos uses adaptive intra-process `rayon` parallelism inside Rust (`RAYON_NUM_THREADS`). Spawning multiple Python worker processes (`ProcessPoolExecutor`) without memory-aware coordination duplicates Python/Rust RSS per worker and risks oversubscription (`num_workers * RAYON_NUM_THREADS > logical_cpus`) or OS swap.

### Core Planner Behavior (`plan_worker_pool` & `WorkerPoolPlan`)

1. **Cross-platform memory probe (`probe_system_memory()`)**: Probes OS memory, cgroup v1/v2 limits, Slurm/PBS scheduler limits, and live process RSS with zero subprocesses.
2. **Low-RAM personal-PC guard (`<= 32 GiB`)**: When effective total RAM is `<= 32 GiB`, `plan_worker_pool` sets `low_ram_clamped=True`, clamps `num_workers = 1` to prevent multi-process RSS duplication and swap, and uses intra-process Rayon threads (`rayon_threads_per_worker`) instead. When `total_levels` is also supplied, `vertical_chunk_levels` is additionally capped (`<= min(nlev, 4)`) under low RAM.
3. **Thread & worker caps (`env_recommendations`)**: Always outputs explicit caps:
   - `FULLPOS_NUM_WORKERS`
   - `RAYON_NUM_THREADS`
   - `OMP_NUM_THREADS="1"`
   - `OPENBLAS_NUM_THREADS="1"`
   Setting `FULLPOS_NUM_WORKERS` in the environment is also honored automatically as a worker-count cap by `plan_worker_pool` and `plan_stream_regrid`.
4. **Private worker overhead (`extra_private_bytes`)**: Account for per-worker private state (for example, `Streaming*Accumulator` buffers or `.fpw` metadata) via `extra_private_bytes=...`, or let `plan_vertical_chunk_levels(acc, ...)` extract `acc.estimate_memory_bytes(1)` automatically.

### Recipe A: Safe `ProcessPoolExecutor` with `executor_kwargs()` and `env_guard()`

```python
from concurrent.futures import ProcessPoolExecutor
from fullpos import plan_worker_pool

plan = plan_worker_pool(
    task_count=24,
    per_worker_base_bytes=256 * 1024**2,
    extra_private_bytes=128 * 1024**2,
    max_mem="auto",  # or e.g. "12 GiB" or 0.5
)

# env_guard() sets FULLPOS_NUM_WORKERS, RAYON_NUM_THREADS, OMP_NUM_THREADS, OPENBLAS_NUM_THREADS
# during pool startup and restores os.environ cleanly on exit.
# executor_kwargs() enforces mp.get_context("spawn") and initializer=configure_worker_env.
with plan.env_guard():
    with ProcessPoolExecutor(**plan.executor_kwargs()) as pool:
        results = list(pool.map(worker_fn, tasks))
```

### Recipe B: Co-Sizing Vertical Streaming Chunks & Workers (`plan_vertical_chunk_levels`)

```python
from fullpos import StreamingBudgetAccumulator, plan_vertical_chunk_levels

acc = StreamingBudgetAccumulator.hybrid(ak, bk, sp, phis=orog)
pool_plan = plan_vertical_chunk_levels(
    acc,
    task_count=12,
    extra_private_bytes=64 * 1024**2,
    max_mem="auto",
)
chunk_levels = pool_plan.vertical_chunk_levels  # co-sized to fit per_worker_budget_bytes
```

### Recipe C: Planning Directly from an `xarray` DataArray or Dataset (`.fp.plan_worker_pool`)

```python
import fullpos  # noqa: F401
fullpos.register_xarray_accessor()

# Automatically computes total_levels and per_level_bytes from level_dim
pool_plan = ds.fp.plan_worker_pool(
    task_count=16,
    level_dim="hybrid",
    extra_private_bytes=128 * 1024**2,
)
```

### Recipe D: Out-of-Core Zarr v3 / Icechunk Streaming (`plan_stream_regrid` / `stream_regrid`)

```python
from fullpos import Regridder, plan_stream_regrid, stream_regrid

rg = Regridder.from_weights("o320_to_ll025.fpw", mmap=True)
plan = plan_stream_regrid(
    "era5_o320.zarr",
    regridder=rg,
    chunks={"time": 24, "latitude": 32, "longitude": 32},
    max_mem="auto",
    output_store="era5_ll025_v3.zarr",
    # Optional worker/vertical co-sizing:
    # num_workers=..., extra_private_bytes=..., accumulator=acc,
)
# plan.strategy is one of: "direct_single_pass", "zarr_v3_sharded", "two_stage_temp_store"
ds_out = plan.execute()
```

---

## 3. `Streaming*Accumulator` Unified Lifecycle & Catalog

Every cross-chunk vertical accumulator runs in cache-resident Rust tiles, preserves `float32`/`float64` input chunks zero-copy (promoting scalars in-register), and exposes a unified lifecycle:

### Unified Lifecycle Protocol

1. **`estimate_memory_bytes(chunk_levels)`**: Pre-flight sizing before allocating chunk buffers. Returns a `StreamingMemoryEstimate` (or `dict[str, int]` on `StreamingColumnCumsumAccumulator`, `StreamingMassStreamfunctionAccumulator`, and `StreamingVerticalVelocityAccumulator`) with `state_bytes`, `per_level_input_bytes`, `per_chunk_input_bytes`, `tile_scratch_bytes`, `peak_bytes`, `ncol`, `nlev`, and `chunk_levels`.
2. **`update(...)`** *(or `update_scalar` / `update_ivt` / `update_energy` on `StreamingColumnIntegralAccumulator`)*: Ingests a contiguous vertical chunk `[k_start, k_stop)` without loading the remaining levels.
   - *Bottom-up early-exit accumulators* return a `bool` (`all_done`): when `True`, every column has converged and callers can `break` out of the vertical chunk loop immediately without reading upper-level chunks.
3. **`finalize(...)`**: Produces the final result array(s) or dictionary.
   - `StreamingBudgetAccumulator` also provides `finalize_budget(du, dv)` (matching standalone `finalize_budget(moments, du, dv)`) for closed-form barotropic flux reconstruction.
   - `StreamingMassStreamfunctionAccumulator.finalize(barotropic_wind=...)` accepts optional 2D `(du/dv)` barotropic adjustment.
4. **`reset()`**: Zeros internal accumulator state in place without freeing buffers so the accumulator can be reused across timesteps/batches.
5. **Optional `merge(other)`**: Supported by `StreamingColumnIntegralAccumulator` and `StreamingBudgetAccumulator` to combine partial accumulators (e.g. split horizontal domains or level subsets).

### Complete Accumulator & State Catalog

| Class | Factory / Constructor | Vertical Order & Output | `merge` | Early Exit |
| :--- | :--- | :--- | :---: | :---: |
| `StreamingColumnIntegralAccumulator` | `.hybrid(mode, ...)`, `.half_pressure_1d(...)`, `.half_pressure_chunked(...)`, `.full_pressure_1d(...)`, `.full_pressure_chunked(...)` | Arbitrary contiguous `[k_start, k_stop)` chunks; modes `"generic"`, `"tcwv"`, `"ivt"`, `"column_energy"`/`"energy"` | Yes | No |
| `StreamingBudgetAccumulator` | `.hybrid(ak, bk, ps, ...)`, `.pressure(ncol, nlev, ...)` | Single-pass 17 moisture/energy moments + `finalize_budget(du, dv)` | Yes | No |
| `StreamingColumnCumsumAccumulator` | `StreamingColumnCumsumAccumulator(shape, ...)` | `"top_down"` or `"bottom_up"`; emits cumulative slice per `update()`, total on `finalize()` | No | No |
| `StreamingMassStreamfunctionAccumulator` | `StreamingMassStreamfunctionAccumulator(shape, grid=..., target_pressures=..., ...)` | `"top_down"` or `"bottom_up"` across all 7 grid families; `finalize(barotropic_wind=...)` | No | No |
| `StreamingVerticalVelocityAccumulator` | `StreamingVerticalVelocityAccumulator(shape, grid=..., ...)` | `"top_down"`; accepts `div_chunk` or `(u_chunk, v_chunk)`; emits `omega` / `w` / `sigma_dot` per chunk, `dp_s/dt` on `finalize()` | No | No |
| `StreamingConservativeRemapAccumulator` | `.hybrid_to_pressures(...)`, `.pressures(...)` | Conservative `"pwc"` / `"ppm"` remapping across chunks | No | No |
| `StreamingVerticalInterpAccumulator` | `.hybrid(mode, ...)` (`"ppq"`, `"ppt"`, `"ppuv"`, `"ppgeop"`) | OpenIFS pointwise vertical interpolation across chunks | No | No |
| `StreamingOceanVerticalAccumulator` | `.create(mode, ncol, nlev, dst_coords, ...)` | Ocean depth/sigma/isopycnal interpolation & conservative depth remapping | No | No |
| `StreamingFreezingLevelAccumulator` | `.hybrid(ak, bk, ps, ...)` | Bottom-up 0 deg C (or `target_temp`) crossing | No | Yes (`bool`) |
| `StreamingCloudBaseAccumulator` | `.hybrid(ak, bk, ps, ...)` | Bottom-up cloud base & ceiling | No | Yes (`bool`) |
| `StreamingSrhAccumulator` | `.hybrid(ak, bk, ps, storm_u, storm_v, ...)` | Bottom-up storm-relative helicity up to `top_height_m` | No | Yes (`bool`) |
| `StreamingWindGustAccumulator` | `.hybrid(ak, bk, ps, u10, v10, ...)` | Bottom-up wind gust (early exit above 850 hPa) | No | Yes (`bool`) |
| `StreamingPrecipitationTypeAccumulator` | `.hybrid(ak, bk, ps, ...)` | Bottom-up WMO precipitation type up to `top_pressure_pa` | No | Yes (`bool`) |
| `StreamingCapeCinAccumulator` | `.hybrid(ak, bk, ps, ...)` | Bottom-up CAPE/CIN up to `top_pressure_pa` | No | Yes (`bool`) |
| `StreamingTropopauseAccumulator` | `.hybrid(ak, bk, ps, ...)` | Bottom-up WMO tropopause (early exit above `p_min_pa`) | No | Yes (`bool`) |

**Low-level state & estimate primitives** (also exported at top level & `fullpos.vertical`):
- `HydrostaticStreamState` (`new_hybrid`, `new_pressure`) — bottom-up cross-chunk hydrostatic pressure & geopotential state.
- `ChunkSeamState` — boundary overlap & per-column completion tracking across vertical chunks.
- `StreamingMemoryEstimate` — pre-flight byte breakdown (`state_bytes`, `per_level_input_bytes`, `per_chunk_input_bytes`, `tile_scratch_bytes`, `peak_bytes`).
- `finalize_budget(moments, du, dv)` — standalone closed-form barotropic budget reconstruction from accumulated 17 moments.

---

## 4. Prefix-Free Vertical Calculus & Circulation Guide

All v0.4.0+ vertical calculus APIs are prefix-free and exported at `fullpos`, `fullpos.api`, `fullpos.vertical`, and on `.fp` accessors:

- **`column_integral(values, ...)`**: Total pressure-weighted column integral `(1/g) * integral X dp` (or unscaled if `divide_by_g=False`), supporting partial-column `[p_top, p_bottom]` clipping and `skipna`.
- **`column_cumsum(values, ..., direction="top_down" | "bottom_up", level_location="full" | "half")`**: Cumulative pressure-weighted vertical integral along the column (`level_location="full"` returns `nlev` inclusive levels; `level_location="half"` returns `nlev + 1` interface levels starting at `0.0`). Zero 3D pressure allocation on `(ak, bk, sp)`.
- **`mass_streamfunction(wind, *, grid=..., axis="meridional" | "zonal", ...)`**: Native multi-grid overturning mass streamfunction `psi` (`kg s-1`) for Hadley Cell (`axis="meridional"`, input `v`) and Walker Cell (`axis="zonal"`, input `u`, averaged over `[lat_min, lat_max]`). Supports `below_surface="mask" | "clamp" | "zero"` and optional `barotropic_wind` (`du`/`dv`) adjustment **natively across all 7 grid families without 3D horizontal regridding**:
  1. `RegularLatLonGrid` (`LL*`)
  2. `GaussianGrid` — Regular (`F*`/`N*`) and Reduced (`O*`/`N*` with `pl` / `GRIB_pl`)
  3. `HealpixGrid` (`H*`/`HN*`, Ring & Nested)
  4. `CubedSphereGrid` (`C*`, 6-panel `(6, N, N)` or flattened `6*N*N`)
  5. `CurvilinearGrid` (2D `(ny, nx)` e.g. ORCA/NEMO with `periodic_x` / `tripolar_north`)
  6. `ProjectedGrid` (Lambert Conformal, Mercator, Polar Stereographic, Rotated Lat-Lon, LAEA, Geostationary `space_view`)
  7. `UnstructuredGrid` (or explicit `lat`/`lon` + optional `cell_area`)
- **Continuity `vertical_velocity` vs legacy `diagnose_vertical_velocity` boundary**:
  - **`vertical_velocity(div=None, *, u=None, v=None, grid=None, ...)`** solves the **continuity equation** to diagnose `output="omega" | "w" | "sigma_dot"` (`level_location="full" | "half"`):
    - Pressure coordinates: `omega(p) = -integral_0^p div dp`.
    - Hybrid/sigma coordinates: OpenIFS `GPCTY` continuity integrating `div + u . grad(ln ps)` (plus optional `dlnps_dt`).
    - When raw `(u, v)` + `grid` are passed instead of precomputed `div`, FullPos uses **spectral divergence** (`spectral_vordiv` + `spectral_synthesis`, honoring `ntrunc`) on `GaussianGrid` and **finite-volume `nabla_divergence`** across all 7 grid families (plus `nabla_gradient` for `u . grad(ln ps)` in hybrid mode).
  - **`diagnose_vertical_velocity(vertical_velocity, *, levels=None, ...)`** is the **legacy OpenIFS `PPVVEL` / unit-conversion** entry point: it interpolates an *already-diagnosed* hybrid `omega` field onto constant pressure `levels` via `PPVVEL` (`omega(0) = 0`, linear in `P`, constant below lowest full model level) and/or converts `omega <-> w = -omega / (rho * g)` in place (`levels=None`).

---

## 5. Open `ThermodynamicConstants` & Explicit Gaussian `ntrunc`

### `ThermodynamicConstants` & Domain `*Constants` / `*Config` Structs

Every vertical kernel and streaming accumulator accepts `constants=` (accepting a `ThermodynamicConstants` instance, any `Mapping[str, float]` of overrides, or `None`). Domain physics and diagnostic modules follow the same pattern via validated `*Constants` / `*Config` structs (`SurfaceLayerConstants`, `PblConstants`, `EddyDiffusivityConstants`, `LowLevelEdrConfig`, `CloudFogConstants`, `AerosolConstants`, `ConvectionConstants`, `GravityWaveConstants`, `HybridDynamicsConstants`, `MassCorrectionConstants`).

- **Default**: Bit-for-bit OpenIFS CY49R1 `YOMCST` constants (`rd`, `rv`, `retv = rv/rd - 1`, `g = 9.80665`, `cp_dry`, `cp_vapor`, `c_liquid`, `lv`, `t_ref = 273.16`, `top_pressure = 0.1`, derived `rkappa = rd / cp_dry`). Passing `None` or a default bundle stays on the zero-overhead fast path.
- **Runtime policies & thresholds (v0.4.1)**: `PlannerPolicy` (`policy=None | "auto" | ...` on `plan_worker_pool`, `plan_stream_regrid`, `plan_vertical_chunk_levels`, `stream_regrid`, `regrid_zarr`, `.fp`), `RuntimeConfig` (`get_runtime_config()`, `set_runtime_config()`, `reset_runtime_config()`, `runtime_config()`, `FULLPOS_*` env overrides, and `clear_caches(include_thread_pools=...)`), `TropopauseConfig`, `CapeBounds`, `PtypeThresholds`, `storm_deviation`, `von_karman`, and FE solver tolerances (`epsilon`, `max_epsilon_attempts`, `quad_newton_max_iters`).
- **Custom overrides**:
  ```python
  from fullpos import ThermodynamicConstants, column_integral

  tc = ThermodynamicConstants(g=9.81, lv=2.5e6)
  tc2 = tc.replace(cp_dry=1004.0)
  tc3 = ThermodynamicConstants.from_mapping({"rd": 287.05, "rv": 461.50})  # derives retv = rv/rd - 1
  out = column_integral(q, hybrid_coefficients=(ak, bk), surface_pressure=sp, constants=tc)
  ```
- No study- or paper-specific preset names exist; always pass explicit field values or `None`.
- When non-default overrides are active, xarray outputs automatically record `constants(...)` in CF `history` metadata.

### Explicit Gaussian `ntrunc`

- **`ntrunc=None` (backward-compatible default)**: Uses `grid.n - 1` for single-grid transforms (`spectral_fit`, `spectral_vordiv`, `spectral_filter`, `helmholtz_decomposition`, `kinetic_energy_spectrum`, `vertical_velocity`, `diagnose_potential_vorticity`) and `min(source_grid.n - 1, target_grid.n - 1)` for `spectral_regrid`.
- **Explicit `ntrunc` up to Gaussian transform limit**: Callers may pass any integer `0 <= ntrunc <= min(nlat - 1, max_nlon // 2 - 1)` where `max_nlon = max(pl)` (or `work_nlon`). For example, on `F480` (`nlat = 960`, `work_nlon = 1920`), the default is `T479` (`480 - 1`), while explicit `ntrunc=639` (`T639` on `F480`) is natively supported up to `T959`.

---

## 6. Build & Test Hygiene

- **Primary local verification entry point**: Run `PYTHONDONTWRITEBYTECODE=1 python3 -B tools/fast_verify.py` (add `--plan-only` to inspect the diff-aware plan without executing, `--skip-rust --no-pytest` for static-only lint/type/guardrail checks without compiling Rust or running `pytest`, `--run-mypy 3.10` / `--run-mypy 3.12` for portable single-target `mypy` runs via `python -B tools/fast_verify.py --run-mypy <version>`, `--ramdisk` on macOS to route `cargo` commands through `./tools/with_ramdisk.sh` in RAM, or `--base-ref origin/main` to compare against a specific ref). Offload heavy Rust `--release` builds, `maturin` wheel builds, and `pytest`/numerical suites to a remote compute node or CI when avoiding local SSD/swap pressure.
- **Dev environment & local hooks**: Install dev tools with `pip install -e ".[dev]" --no-build-isolation`, wire git hooks with `pre-commit install` (installs both `pre-commit` and `pre-push` stages), and run `pre-commit run --all-files` to verify formatting, lint, and guardrails locally.
- **Pure-Python / Docs checks**: Always invoke Python with `PYTHONDONTWRITEBYTECODE=1 python3 -B ...` to avoid writing `__pycache__` / `.pyc` files.
- **Python lint & format (pinned `ruff==0.17.6`, matching CI `hygiene-check`)**:
  - `ruff check --no-cache src/fullpos tests tools docs/conf.py`
  - `ruff format --check --no-cache src/fullpos tests tools docs/conf.py`
- **Static typing (`mypy`, Python 3.10 & 3.12, consumer narrowing, and `mypy.stubtest`)** (CI `type-check` installs `-r .github/requirements/type-check.txt` and runs both targets and consumer `assert_type` checks in parallel with per-version incremental caches; local runs use `tools/fast_verify.py --run-mypy`, which passes `--no-incremental --cache-dir <os.devnull>` portably across POSIX and Windows and matches `.pre-commit-config.yaml` pre-push hooks; CI `mypy.stubtest` installs `mypy` with `-c .github/requirements/test-constraints.txt`):
  - `PYTHONDONTWRITEBYTECODE=1 python -B tools/fast_verify.py --run-mypy 3.10`
  - `PYTHONDONTWRITEBYTECODE=1 python -B tools/fast_verify.py --run-mypy 3.12`
  - `PYTHONDONTWRITEBYTECODE=1 FULLPOS_REQUIRE_MYPY=1 python3 -B -m pytest --noconftest -p no:cacheprovider -q tests/test_typing_stubs.py -k test_mypy_passes_when_installed`
  - `PYTHONDONTWRITEBYTECODE=1 python3 -B -m mypy.stubtest --mypy-config-file pyproject.toml --ignore-disjoint-bases --allowlist tools/stubtest_allowlist.txt fullpos._fullpos_rs`
- **CI & supply-chain guardrails & copy-paste duplication (CPD <= 0.3%)** (enforces workflow action SHA pins, digest-pinned Dockerfiles, zero `:latest` / `curl | sh` regressions, lazy-import boundaries, and privacy scans; use `--cpd-only` after the primary guardrail pass so static scans run once):
  - `PYTHONDONTWRITEBYTECODE=1 python3 -B tools/check_ci_guardrails.py --base-ref origin/main`
  - `PYTHONDONTWRITEBYTECODE=1 python3 -B tools/check_ci_guardrails.py --cpd-only --cpd-threshold 0.3`
- **Rust formatting & documentation**:
  - `cargo fmt --all -- --check`
  - `RUSTDOCFLAGS="-D warnings" cargo doc --workspace --exclude fullpos-py --all-features --no-deps`
- **Rust Clippy (Tier 1 & Tier 2)**:
  - Tier 1 (`--all-targets --all-features`): `cargo clippy --workspace --all-targets --all-features --profile fast-test -- -A clippy::all -D clippy::correctness -D clippy::suspicious -D clippy::disallowed_methods -D clippy::undocumented_unsafe_blocks -D clippy::todo -D clippy::unimplemented`
  - Tier 2 (`--all-features`): `cargo clippy --workspace --lib --bins --all-features --profile fast-test -- -A clippy::all -D warnings -D clippy::correctness -D clippy::suspicious -D clippy::perf -D clippy::disallowed_methods -D clippy::panic -D clippy::panic_in_result_fn -D clippy::unwrap_used -D clippy::expect_used -D clippy::checked_conversions -D clippy::undocumented_unsafe_blocks -D clippy::todo -D clippy::unimplemented`
  - Tier 2 (`--no-default-features`): `cargo clippy --workspace --lib --bins --no-default-features --profile fast-test -- -A clippy::all -D warnings -D clippy::correctness -D clippy::suspicious -D clippy::perf -D clippy::disallowed_methods -D clippy::panic -D clippy::panic_in_result_fn -D clippy::unwrap_used -D clippy::expect_used -D clippy::checked_conversions -D clippy::undocumented_unsafe_blocks -D clippy::todo -D clippy::unimplemented`
- **Workflow & dependency security audits**:
  - GitHub Actions workflow lint: `actionlint`
  - RustSec advisory & policy checks (`.github/workflows/security.yml`): `cargo audit` and `cargo deny check advisories licenses bans sources`
- **Test command**: `PYTHONDONTWRITEBYTECODE=1 python3 -B -m pytest --noconftest -p no:cacheprovider -n auto --dist loadscope -q tests/`
- **Rust workspace tests**: `RUSTFLAGS="-D warnings" PROPTEST_CASES=128 cargo test --release --workspace --exclude fullpos-py`
- **Default PR CI matrix & hybrid wheel profile gate**: Public non-docs pull requests run `python-test` on `ubuntu-24.04` (Python `3.10` with `numpy>=1.26,<2` and Python `3.12` with `numpy>=2`), `ubuntu-24.04-arm` (Python `3.12` with `numpy>=2`), and `windows-latest` (Python `3.12` with `numpy>=2`), and `rust-test` on `ubuntu-24.04` and `ubuntu-24.04-arm` with `PROPTEST_CASES=128` (`256` on `main`, `schedule`, and `full-ci`-labeled PRs, which also promote to the full 4-OS / 6-cell matrix where Python `3.10` pins `numpy>=1.26,<2` and Python `3.12`/`3.14` use `numpy>=2`). Private repositories stay on `ubuntu-24.04`-only cells (`rust-test` on `ubuntu-24.04`; `python-test` on `ubuntu-24.04` Python `3.10` with `numpy>=1.26,<2` and Python `3.12` with `numpy>=2`) unless `workflow_dispatch` sets `full_matrix=true`. On standard pull requests (`full_ci=false`), `ubuntu-24.04` Python `3.12` builds stripped `--profile dist` wheels and runs `tools/verify_wheels.py` (enforcing `<= 9.50 MiB` / `9961472` bytes and `py.typed` / `_fullpos_rs.pyi` packaging), while `ubuntu-24.04` Python `3.10` (`numpy>=1.26,<2`), `ubuntu-24.04-arm` Python `3.12`, and `windows-latest` Python `3.12` build with `--profile fast-test --strip` using Rust caches isolated by OS, Python version, and Cargo profile and verify packaging via `tools/verify_wheels.py --max-bytes 1073741824`. On `main`, `schedule`, `workflow_dispatch` (`full_matrix=true`), and `full-ci`-labeled PRs (`full_ci=true`), every `python-test` cell builds with `--profile dist --strip` and enforces the `<= 9.50 MiB` ceiling via `tools/verify_wheels.py`. Every `python-test` cell installs test dependencies with `-c .github/requirements/test-constraints.txt` (including `pytest-xdist` for `-n auto --dist loadscope`), verifies the resolved NumPy major version, `py.typed` / `_fullpos_rs.pyi` packaging, `backend_info()`, zero Fortran/BLAS dynamic linkage, and the full `pytest` suite; the `ubuntu-24.04` Python `3.12` cell additionally installs `mypy` with `-c .github/requirements/test-constraints.txt` and validates `fullpos._fullpos_rs` against `src/fullpos/_fullpos_rs.pyi` via `mypy.stubtest --allowlist tools/stubtest_allowlist.txt`. In `.github/workflows/build-wheels.yml`, Windows wheel smoke tests install `-r .github/requirements/smoke-test-numpy2.txt` for NumPy 2.x and `-r .github/requirements/smoke-test-numpy1.txt` for NumPy 1.x, and `verify-wheels` runs `python3 -B tools/verify_wheels.py --release dist-wheels` when `FULL_MATRIX=true` (enforcing all 30 unique wheels across 5 platforms × `cp310`–`cp315`, binary-only contents, and zero source/metadata leaks) or `python3 -B tools/verify_wheels.py --release --abis cp312 dist-wheels` on non-tag builds when `FULL_MATRIX` is not `true` before generating `SHA256SUMS.txt`.
- **Local Python 3.10 / 3.12 & wheel verification**:
  - Static typing for both supported targets (using `.github/requirements/type-check.txt` for CI-pinned typing dependencies): `PYTHONDONTWRITEBYTECODE=1 python -B tools/fast_verify.py --run-mypy 3.10` and `PYTHONDONTWRITEBYTECODE=1 python -B tools/fast_verify.py --run-mypy 3.12`.
  - Python 3.10 (NumPy 1.x) / 3.12 (NumPy 2.x) test parity (when both interpreters are installed): install `numpy>=1.26,<2` in a Python 3.10 environment (`python3.10 -m pip install -c .github/requirements/test-constraints.txt "numpy>=1.26,<2" xarray pytest pytest-xdist "dask[array]" zarr scipy pyproj`) and run `PYTHONDONTWRITEBYTECODE=1 python3.10 -B -m pytest --noconftest -p no:cacheprovider -n auto --dist loadscope -q tests/`, then run `PYTHONDONTWRITEBYTECODE=1 python3.12 -B -m pytest --noconftest -p no:cacheprovider -n auto --dist loadscope -q tests/` with `numpy>=2`.
  - Dist wheel verification (`<= 9961472` bytes & typing stubs): on macOS, use `./tools/with_ramdisk.sh sh -c 'maturin build --profile dist --strip --out "$TMPDIR/wheels" -i "$(python3 -B -c "import sys; print(sys.executable)")"'` (followed by `./tools/with_ramdisk.sh --eject`); on Linux/remote compute nodes, use a private temporary non-`/tmp` build directory (`--out "$BUILD_WORK_DIR/wheels"`). Install wheel smoke-test dependencies with `-r .github/requirements/smoke-test-numpy1.txt` (NumPy 1.x) or `-r .github/requirements/smoke-test-numpy2.txt` (NumPy 2.x). Verify single wheels with `PYTHONDONTWRITEBYTECODE=1 python3 -B tools/verify_wheels.py <wheel-or-dir>`, non-tag `cp312` matrix directories (when `FULL_MATRIX` is not `true`) with `PYTHONDONTWRITEBYTECODE=1 python3 -B tools/verify_wheels.py --release --abis cp312 dist-wheels`, and full multi-platform release directories with `PYTHONDONTWRITEBYTECODE=1 python3 -B tools/verify_wheels.py --release dist-wheels`.
  - Linux manylinux Docker builder validation (matching `.github/workflows/build-wheels.yml` `validate_docker`, which runs automatically on unlabeled pull requests touching `docker/**` for each affected architecture on `ubuntu-24.04` / `ubuntu-24.04-arm`):
    - `x86_64`: `docker build -f docker/Dockerfile.manylinux2014_x86_64 -t fullpos-manylinux2014-x86_64:local docker && docker run --rm fullpos-manylinux2014-x86_64:local bash -euxo pipefail -c 'rustc --version && cargo --version && /opt/python/cp312-cp312/bin/python --version && /opt/python/cp312-cp312/bin/maturin --version'`
    - `aarch64`: `docker build -f docker/Dockerfile.manylinux2014_aarch64 -t fullpos-manylinux2014-aarch64:local docker && docker run --rm fullpos-manylinux2014-aarch64:local bash -euxo pipefail -c 'rustc --version && cargo --version && /opt/python/cp312-cp312/bin/python --version && /opt/python/cp312-cp312/bin/maturin --version'`
- **Public repo hygiene**: Never commit personal paths, local machine hostnames, internal study identifiers, or `.pyc` bytecode artifacts.
- **OpenIFS Parity & Performance Gate (`perf-auditor`)**: Run `PYTHONDONTWRITEBYTECODE=1 python3 -B tools/bench_openifs_parity.py --synthetic --check` (or `--smoke --no-fortran --check` for fast dispatch verification, and `--openifs-src <path>` when an OpenIFS Fortran checkout is available) as part of the standard `perf-auditor` audit gate to verify numerical parity (`rtol=1e-11, atol=1e-12` in `f64`), Rust vs Fortran speed ratio (`<= 1.25x`), single-timestep (`n_outer=1`) `1T -> NT` thread scaling, and `chunk_size="auto"` vs `chunk_size=None` overhead (`<= 1.35x`) with `ru_maxrss` tracking. Opt-in pytest integration is gated by `FULLPOS_RUN_OPENIFS_BENCH=1` (`pytest -m openifs_bench`).

---

## 7. Code Topology & Cross-Layer Modification Map

For live drill-down across crates, PyO3 bindings, Python modules, stubs, and tests, run:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -B tools/code_topology.py
PYTHONDONTWRITEBYTECODE=1 python3 -B tools/code_topology.py --module vertical
PYTHONDONTWRITEBYTECODE=1 python3 -B tools/code_topology.py --symbol StreamingBudgetAccumulator
PYTHONDONTWRITEBYTECODE=1 python3 -B tools/code_topology.py --symbol spectral_wind_synthesis --json
```

### Workspace Crate Dependency DAG

Derived from `Cargo.toml` and `rust/*/Cargo.toml`:

```text
fullpos-core (leaf crate: constants, error, grid, healpix, planner, precision, runtime_config, streaming, thermo, thermo_constants, thread_pool)
  ├── fullpos-horizontal (depends on fullpos-core)
  ├── fullpos-physics    (depends on fullpos-core)
  ├── fullpos-spectral   (depends on fullpos-core)
  └── fullpos-vertical   (depends on fullpos-core)
        └── fullpos-py   (cdylib `fullpos._fullpos_rs`; depends on all 5 domain crates)
              └── src/fullpos/ (PEP 562 lazy Python wrapper package)
```

### Cross-Layer Subsystem Map

| Subsystem | Python Public Entry | PyO3 Binding (`rust/fullpos-py/src/`) | Rust Core (`rust/fullpos-*/src/`) | Stub / Docs | Key Rust & Python Tests |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Grids** | `grids.py`, `_grid_utils.py`, `area.py` | `area.rs`, `cubed_sphere.rs`, `horizontal.rs` | `core/{grid,healpix}.rs`, `horizontal/{area,cubed_sphere,grid_bounds,healpix,projection}.rs` | `_fullpos_rs.pyi`, `docs/horizontal.rst` | `tests/test_{grids,area_shift,laea_spaceview_cubedsphere,grib_interop}.py` |
| **Spectral / LAM / Schmidt** | `spectral.py`, `schmidt.py`, `lam_ezone.py`, `_ectrans.py`, `filters/*.py` | `spectral.rs`, `schmidt.rs`, `lam_ezone.rs`, `frame.rs` | `spectral/{engine,fft,filter,gauss,geometry,healpix,helmholtz,lam,lam_ezone,legendre,schmidt}.rs` | `_fullpos_rs.pyi`, `docs/{spectral,filtering}.rst` | `tests/test_{mir_spectral,spectral_helmholtz,spectral_explicit_ntrunc,lam_etrans,lam_ezone,schmidt_spectral,fpfilter,filtering,filter_profiles,frame_filter}.py` |
| **GPMASSCOR & Spherical Poisson / Flux-Div** | `mass_correction.py`, `_vertical/_hybrid_dynamics_accessor.py` | `mass_correction.rs` | `spectral/mass_correction.rs` | `_fullpos_rs.pyi`, `docs/spectral.rst` | `rust/fullpos-spectral/src/mass_correction_tests.rs`, `tests/test_{hybrid_dynamics,golden_hybrid_dynamics_parity}.py` |
| **Horizontal / MIR / Conservative / Nabla** | `interpolation/{horizontal,conservative,vector,gridbox_stats,unstructured,kernels,weights_io}.py`, `regridder.py`, `operators.py`, `masks.py`, `surface.py` | `horizontal.rs`, `conservative_fct.rs`, `vector.rs`, `gridbox_stats.rs`, `nabla.rs`, `weights_interop.rs` | `horizontal/{conservative,conservative_2nd,conservative_fct,fe,gridbox_stats,kernels,knn,masked,nabla,nonlinear,physical,plan,spatial,stats_kernels,suhow,vector,voronoi,weights,weights_interop}.rs` | `_fullpos_rs.pyi`, `docs/{horizontal,operators}.rst` | `tests/test_{horizontal,horizontal_advanced,horizontal_mask_ll,conservative_2nd,conservative_fct_caas,conservative_healpix,vector_regridding,mir_nabla,mir_nonlinear,mir_unstructured,gridbox_statistics,weights_interop}.py` |
| **Vertical Batch & Diagnostics** | `vertical.py`, `_vertical/{pressure,eta,height,temperature,potential_temperature,potential_vorticity,model_level,remap_927,sl3d,diagnostics,pos,weather,thermodynamics,constants,column_integral,column_cumsum,mass_streamfunction,vertical_velocity}.py` | `vertical.rs`, `vertical_remap.rs`, `sl3d.rs`, `remap_927.rs`, `weather.rs`, `constants.rs`, `column_integral.rs`, `circulation.rs` | `vertical/{apache,column_cumsum,column_integral,conservative_remap,constants,diagnostics,hydrostatic,mass_streamfunction,pp_chain,sl3d,vertical_velocity,weather}.rs` | `_fullpos_rs.pyi`, `docs/vertical.rst` | `rust/fullpos-vertical/tests/{vertical_suite,test_thermodynamic_constants}.rs`, `tests/test_{vertical,vertical_diagnostics,vertical_conservative_ppm,remap_927_apache,sl3d_interpolation,column_integrals,column_cumsum,mass_streamfunction,vertical_velocity,weather_diagnostics,thermodynamic_constants,pos_diagnostics}.py` |
| **CY49R1 `adiab` Hybrid Dynamics** | `_vertical/{hybrid_dynamics,_hybrid_dynamics_accessor}.py`, `physics.py` | `hybrid_dynamics.rs` | `vertical/hybrid_dynamics.rs` | `_fullpos_rs.pyi`, `docs/vertical.rst` | `rust/fullpos-vertical/src/hybrid_dynamics_tests.rs`, `tests/test_{hybrid_dynamics,golden_hybrid_dynamics_parity}.py` |
| **Atmospheric Physics (`fullpos.physics`, 17 Modules)** | `physics.py`, `_physics/{__init__,_cloud_optics_mcica_accessor,_column_batch,_convection_accessor,_dispatch,_thermo_surface_accessor,_turbulence_edr_accessor,aerosol,aerosol_deposition,cloud_optics_mcica,clouds_fog,convection,eddy_diffusivity,gravity_wave,land_surface,moist_thermo,pbl,radiation_microphysics,supersat,surface_layer,turbulence_edr}.py` | `physics.rs`, `physics_{aerosol,aerosol_deposition,cloud_optics_mcica,clouds_fog,convection,convection_lightning,eddy_diffusivity,gravity_wave,land_surface,pbl,radiation_microphysics,supersat,turbulence_edr}.rs` | `physics/{aerosol,aerosol_deposition,clouds_fog,clouds_fog_tests,eddy_diffusivity,execution,mcica,meteofrance_diag,moist_thermo,pbl,radiation_microphysics,supersat,surface_blending,surface_layer,turbulence_edr}.rs`, `physics/{convection,gravity_wave,land_surface}/*.rs` | `_fullpos_rs.pyi`, `docs/{physics,api}.rst` | `rust/fullpos-physics/src/*_tests.rs`, `tests/test_physics_*.py`, `tests/test_golden_{openifs_cy50r1_physics,physics_*}_parity.py` |
| **Vertical Streaming Accumulators** | `_vertical/{streaming,column_cumsum,mass_streamfunction,vertical_velocity}.py` | `streaming.rs`, `circulation.rs`, `column_integral.rs` | `vertical/{stream_state,streaming_budget,streaming_column,streaming_remap,streaming_weather,column_cumsum,mass_streamfunction,vertical_velocity}.rs` | `_fullpos_rs.pyi`, `docs/vertical.rst`, `AGENTS.md` §3 | `rust/fullpos-vertical/tests/streaming_parity.rs`, `tests/test_{vertical_streaming,streaming_low_ram}.py` |
| **Ocean & Arakawa C-Grid** | `ocean.py`, `ocean_cgrid.py` | `ocean.rs`, `ocean_cgrid.rs` | `vertical/ocean.rs`, `horizontal/ocean_cgrid.rs` | `_fullpos_rs.pyi`, `docs/ocean.rst` | `tests/test_{ocean_vertical,ocean_cgrid}.py` |
| **Resource Planner & Zarr/GRIB I/O** | `interpolation/zarr_io.py`, `_resource_budget.py`, `native.py`, `diagnostics.py` | `planner.rs`, `vertical_io.rs`, `lib.rs` | `core/{planner,thread_pool,constants,error,precision}.rs` | `_fullpos_rs.pyi`, `docs/{grib,installation}.rst`, `AGENTS.md` §2 | `tests/test_{dynamic_planner,zarr_streaming,scoped_threads,regridder_weights_dask,grib_interop,native}.py` |
| **Xarray Accessor & Metadata** | `xarray_accessor.py`, `interpolation/xarray.py`, `metadata.py`, `_xarray_compat.py` | Delegates through Python wrappers to `_fullpos_rs` | Delegates through Python wrappers to domain crates | `docs/{xarray,metadata_history,api}.rst` | `tests/test_{xarray_accessor,api,python_api_contracts,typing_stubs}.py` |

### High-Coupling Modification Invariants ("Edit A -> Also Check B")

1. **Public API additions or renames**: Sync `src/fullpos/__init__.py` (`_OBJECT_EXPORTS`, PEP 562 `__all__`), the owning module's `__all__`, `src/fullpos/_fullpos_rs.pyi`, and `src/fullpos/xarray_accessor.py` (when exposed on `.fp`).
2. **PyO3 signature edits**: Append new optional keyword arguments at the **end** of `#[pyo3(signature = (...))]` to preserve positional compatibility, and forward them by keyword from Python wrappers; never add raw `.detach(` outside `lib.rs`, `frame.rs`, and `planner.rs` (use `crate::detach_scoped`, enforced by `tools/check_ci_guardrails.py`).
3. **Thermodynamic constants & enthalpy**: `constants.rs` (`c_liquid`, `rd`, `rv`, `cp_dry`, `cp_vapor`, `lv`, `t_ref`, `g`) is shared across `folh()`, `streaming_budget.rs`, and `diagnostics.rs`; keep `ThermodynamicConstants` strictly positive-validated and zero-overhead via `ThermoConstSource` monomorphization (`DefaultThermo` vs `CustomThermo`).
4. **No new unexposed tunable constants (mandatory `*Constants` / `*Config` exposure)**: Never hardcode tunable physical, empirical, threshold, conversion, or parameterization constants as private unmodifiable `const` items inside Rust kernels. Every new or refactored tunable parameter MUST live in a validated Rust `*Constants` or `*Config` struct whose `Default` matches OpenIFS / upstream reference values bit-for-bit, be exposed through PyO3 + Python `*_constants=` / `config=` (`coerce_*`, `from_mapping`, `replace`, `to_dict`, CF `history` recording on custom overrides, and zero-overhead `Default*` dispatch), with bare `const` restricted strictly to mathematical identities (`pi`, unit conversions) or internal tiling/scratch/cache limits.
5. **Vertical Python lazy imports**: Modules under `src/fullpos/_vertical/*.py` must contain **zero** top-level `xarray`, `pandas`, or `dask` imports (enforced by `tools/check_ci_guardrails.py`); route optional checks/imports lazily through `src/fullpos/_xarray_compat.py`.
