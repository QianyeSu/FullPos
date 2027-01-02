//! Pure-Rust ECMWF OpenIFS CY49R1 FULLPOS horizontal interpolation crate.
//!
//! Mirrors the authentic OpenIFS horizontal interpolation pipeline:
//! - [`suhow`]: Stencil address & weight computation (`SUHOW1`, `SUHOW2`, `SUHOWLSM`, `SUHOX1`, `SLEXTPOL`, `LASCAW_CLO`, `SUHSLMER`, `LAITRI_WENO`).
//! - [`kernels`]: Low-level point/halo kernels (`FPINT4`, `FPINT12`, `FPINT4X`, `FPAVG`, `FPNEAR`).
//! - [`plan`]: Reusable plans ([`RegularHorizontalPlan`], [`HaloHorizontalPlan`]) and bounded LRU cache API (`FPINT4`, `FPINT12`, `LAQMLIMITER` `cubic_qm`, `LAITRI_WENO` `weno`).
//! - [`masked`]: Mask-aware surface/SST interpolation ([`MaskedHorizontalPlan`], `SUHOWLSM`/`FPINT4X` + nearest-valid fallback).
//! - [`physical`]: Orography-difference surface corrections (`FPCORPHY`/`FPPS`/`FPSATURCAP`), physical bounds clipping (`FPCLIPHY`/`FPCORDYN`/`FPHOR12`), precipitation pre-modification (`FPMODPREC`), and screen-level Monin–Obukhov diagnostics (`FPACHMT`).
//! - [`projection`]: Vector & 2nd-order tensor rotation (`FPTENSOR`/`FPGEO`) and regional map projection grids (Lambert Conformal, Mercator, Polar Stereographic, Rotated Lat-Lon).
//! - [`conservative`]: Authentic ECMWF `MIR` first-order area-weighted conservative regridding (`gridbox` + `HEALPixMethod` power-of-2 quadtree).
//! - [`conservative_2nd`]: Second-order monotone area-weighted conservative spherical remapping with Barth–Jespersen slope limiting.
//! - [`conservative_fct`]: Positive-definite flux-corrected (FCT, Zalesak 1979) and Clip-And-Assured-Sum (CAAS, Bradley et al. 2019) property-preserving conservative remapping.
//! - [`gridbox_stats`]: Authentic ECMWF `MIR 1.30.2` `GridBoxStatistics` area-overlap statistical reductions (all 13 `MIR` stats + unweighted/area-weighted `quantile`).
//! - [`healpix`]: High-speed, low-memory HEALPix (`H<N>`/`HN<N>`) bilinear & nearest horizontal interpolation.
//! - [`spatial`]: Flat leaf-bucketed 3D unit-sphere KD-tree ([`SphereKdTree`]) and `eckit`/`MIR` spherical distance conversions.
//! - [`knn`]: Authentic ECMWF `MIR 1.30.2` `KNearest`, coastal LSM weighting, and `Restructure`.
//! - [`voronoi`]: Authentic ECMWF `MIR 1.30.2` `VoronoiMethod` & `VoronoiStatistics`.
//! - [`fe`]: Authentic ECMWF `MIR 1.30.2` `FiniteElement` unstructured triangle/quad & curvilinear `ORCA` regridding.
//! - [`frame`]: ECMWF `MIR` `FrameFilter` boundary ring extraction, masking, and expansion (`frame=N`).

#![forbid(unsafe_code)]

pub mod area;
pub mod conservative;
pub mod conservative_2nd;
pub mod conservative_fct;
pub mod cubed_sphere;
mod digest;
pub mod fe;
pub mod frame;
mod grid_bounds;
pub mod gridbox_stats;
pub mod healpix;
pub mod kernels;
pub mod knn;
pub mod masked;
pub mod nabla;
pub mod nonlinear;
pub mod ocean_cgrid;
pub mod physical;
pub mod plan;
pub mod projection;
pub mod spatial;
mod stats_kernels;
pub mod suhow;
pub mod vector;
pub mod voronoi;
pub mod weights;
pub mod weights_interop;

#[cfg(test)]
mod tests;

pub use area::{
    crop_2d_bbox_batch, crop_indexed_1d_batch, crop_reduced_gaussian_batch, crop_regular_2d_batch,
    materialize_reduced_gaussian_crop_coords, plan_2d_bbox_crop, plan_healpix_crop,
    plan_indexed_1d_crop, plan_reduced_gaussian_crop, plan_reduced_subgrid_crop,
    plan_regular_2d_crop, roll_regular_longitude_batch, shift_reduced_gaussian_longitude_batch,
    wrap_lon_0_360, wrap_lon_from_west, wrap_longitudes_into, AreaBox, Bbox2DCropPlan,
    ReducedGaussianCropPlan, ReducedGaussianCropRow, Regular2DCropPlan,
};
pub use conservative::{
    apply_conservative_batch, apply_conservative_batch_with_mode, apply_conservative_single,
    apply_conservative_single_with_mode, clear_conservative_caches, global_conservative_cache,
    grid_cell_areas, ConservativeGrid, ConservativePlan, ConservativePlanCache, MIR_351_TOL_RAD,
};
pub use conservative_2nd::{
    apply_conservative_2nd_batch_with_mode, apply_conservative_2nd_single_with_mode,
    apply_mass_weighted_conservative_batch, clear_conservative_2nd_caches,
    global_conservative_2nd_cache, Conservative2ndPlan, Conservative2ndPlanCache,
    MassWeightDpInput, SlopeLimiter,
};
pub use conservative_fct::{
    apply_caas_filter_batch, apply_conservative_fct_batch,
    apply_mass_weighted_conservative_fct_batch, clear_conservative_fct_caches,
    global_conservative_fct_cache, ConservativeFctPlan, ConservativeFctPlanCache, ExtremaBounds,
    PropertyPreservation, PropertyPreservationOptions,
};
pub use cubed_sphere::{
    build_cubed_sphere_conservative_csr, clear_cubed_sphere_caches,
    global_cubed_sphere_conservative_cache, CubedSphereConservativeCache, CubedSphereGeometry,
    CubedSphereLayout, CubedSphereOrConservative, CubedSphereSpec,
};
pub use fe::{
    apply_fe_batch, apply_fe_batch_with_tolerances, apply_fe_single,
    apply_fe_single_with_tolerances, calculate_cell_longest_diagonal,
    calculate_cell_longest_diagonal_with_figure, clear_fe_caches, global_fe_cache, FeConnectivity,
    FeMesh, FeMissingMode, FeOptions, FePlan, FePlanCache, FeProjectionFail, FeQuadMode,
    DEFAULT_FE_EPSILON, DEFAULT_MAX_CACHED_FE_PLANS, MAX_FE_EPSILON_ATTEMPTS,
};
pub use frame::{
    frame_count_2d, frame_count_reduced, frame_expand_2d_batch, frame_expand_reduced_batch,
    frame_extract_2d_batch, frame_extract_reduced_batch, frame_indices_2d, frame_indices_reduced,
    frame_mask_2d_batch, frame_mask_reduced_batch,
};
pub use gridbox_stats::{
    apply_gridbox_stats_batch, apply_gridbox_stats_batch_with_mode, apply_gridbox_stats_single,
    apply_gridbox_stats_single_with_mode, clear_gridbox_stats_caches, global_gridbox_stats_cache,
    GridBoxStat, GridBoxStatsOptions, GridBoxStatsPlan, GridBoxStatsPlanCache,
};
pub use healpix::{
    clear_healpix_caches, global_healpix_cache, grid_to_healpix_batch, healpix_interpolate_batch,
    healpix_interpolate_single, healpix_pixel_latlon_rad, healpix_to_healpix_batch,
    HealpixInterpMethod, HealpixPlan, HealpixPlanCache,
};

pub use kernels::{
    fpavg_kernel, fpint12_kernel, fpint4_kernel, fpint4x_kernel, fpnear_kernel, Fpint12Inputs,
    Fpint4Inputs, Fpint4xInputs, HaloKernelInputs,
};
pub use knn::{
    apply_knn_batch, apply_knn_batch_with_options, apply_knn_single, apply_knn_single_with_options,
    apply_restructure_batch, apply_restructure_batch_with_radius, apply_restructure_single,
    apply_restructure_single_with_radius, clear_knn_caches, clear_restructure_caches,
    global_knn_cache, global_restructure_cache, DistanceWeighting, KnnOptions, KnnPick, KnnPlan,
    KnnPlanCache, LsmWeightConfig, MissingValueMode, RestructurePlan, RestructurePlanCache,
    DEFAULT_CLIMATE_FILTER_DELTA_M, DEFAULT_LSM_WEIGHT_ADJUSTMENT,
};
pub use masked::{
    clear_masked_caches, global_masked_cache, horizontal_masked_kernel_batch_field_major_for_grid,
    horizontal_masked_kernel_batch_field_major_for_grid_with_polar_mode,
    horizontal_masked_kernel_for_grid, horizontal_masked_kernel_for_grid_with_polar_mode,
    MaskedApplyOptions, MaskedHorizontalPlan, MaskedPlanCache,
};
pub use nabla::{
    clear_nabla_caches, global_nabla_cache, nabla_curl, nabla_divergence, nabla_gradient,
    nabla_laplacian, NablaGrid, NablaOptions, NablaPlan, NablaPlanCache,
    DEFAULT_MAX_CACHED_NABLA_PLANS,
};
pub use ocean_cgrid::{
    agrid_to_cgrid, cgrid_divergence, cgrid_to_agrid, cgrid_vorticity, clear_cgrid_caches,
    infer_cgrid_geometry, regrid_cgrid_vector, CGridGeometry, CGridRegridMethod, CGridTarget,
    CGridView, CoastlineMode, CoastlineSlip, E3Slice, NorthFold, StaggerWeighting,
};
pub use physical::{
    clip_physical_field, correct_surface_orography, correct_surface_orography_with_constants,
    diagnose_sim_ref_max, diagnose_simulated_reflectivity, diagnose_surface_achmt,
    diagnose_surface_achmt_with_constants, foealfa, fphor12_clip, modify_precipitation_field,
    modify_precipitation_field_batch, relative_humidity_from_q,
    relative_humidity_from_q_with_constants, saturation_specific_humidity,
    saturation_specific_humidity_with_constants, saturation_vapor_pressure,
    specific_humidity_from_rh, specific_humidity_from_rh_with_constants, AchmtDiagnostics,
    AchmtOptions, ClipFieldOptions, Fphor12Mode, HorizontalSurfaceConstants,
    OrographyCorrectionOptions, OrographyCorrectionOutput, PhysicalFieldKind, SimRefMaxOptions,
    SimReflectivityConfig, DEFAULT_SMASK,
};
pub use plan::{
    clear_caches, global_horizontal_cache, horizontal_halo_kernel, horizontal_halo_kernel_batch,
    horizontal_halo_kernel_batch_for_grid, horizontal_halo_kernel_for_grid,
    horizontal_regular_kernel, horizontal_regular_kernel_batch,
    horizontal_regular_kernel_batch_field_major,
    horizontal_regular_kernel_batch_field_major_for_grid,
    horizontal_regular_kernel_batch_field_major_for_grid_with_polar_mode,
    horizontal_regular_kernel_batch_for_grid,
    horizontal_regular_kernel_batch_for_grid_with_polar_mode, horizontal_regular_kernel_for_grid,
    horizontal_regular_kernel_for_grid_with_polar_mode, is_regular_stencil_safe_lat,
    sync_cache_limits, HaloHorizontalPlan, HaloPlanKey, HorizontalPlanCache, RegularHorizontalPlan,
    RegularPlanKey, DEFAULT_PUNDEF, MAX_CACHED_PLANS,
};
pub use projection::{
    rotate_tensor_field, rotate_vector_field, scale_tensor_by_map_factor,
    validate_unrotated_lambert_south_pole, ProjectedGridGeometry, ProjectionSpec, SpaceViewSweep,
};
pub use spatial::{
    approx_eq_d2, arc_m_to_unit_chord2, arc_m_to_unit_chord2_with_radius, arc_rad_to_chord2,
    chord2_to_arc_rad, chord_m_to_unit_chord2, chord_m_to_unit_chord2_with_radius, dist2_xyz,
    latlon_to_figure_xyz, latlon_to_unit_xyz, order_as_near_chord2,
    order_as_near_chord2_with_radius, unit_chord2_to_arc_m, unit_chord2_to_arc_m_with_radius,
    unit_chord2_to_chord_m, unit_chord2_to_chord_m_with_radius, KdScratch, SphereKdTree,
    EARTH_RADIUS_M,
};
pub use suhow::{
    suhow1, suhow1_for_grid, suhow1_raw, suhow2, suhow2_raw, suhowlsm_bilinear_16_patterns,
    suhowlsm_bilinear_weights, suhowlsm_quadratic12_weights, suhox1, suhox1_for_grid,
    InterpolationMethod, MonotonicMode, PolarMode, SourceRowGrid, Suhow1Raw, Suhow1Weights,
    Suhow2Raw, Suhow2Weights, Suhox1Halo,
};
pub use vector::{
    apply_weights_csr_vector, cartesian_3d_to_uv, curvilinear_rotation_angles, uv_to_cartesian_3d,
    ZeroAllocFloat,
};
pub use voronoi::{
    apply_voronoi_batch, apply_voronoi_batch_with_mode, apply_voronoi_single,
    apply_voronoi_single_with_mode, apply_voronoi_stats_batch, apply_voronoi_stats_batch_with_mode,
    apply_voronoi_stats_single, apply_voronoi_stats_single_with_mode, clear_voronoi_caches,
    global_voronoi_cache, VoronoiConfig, VoronoiPlan, VoronoiPlanCache, VoronoiStat,
};
pub use weights::{
    apply_csr_batch, apply_csr_into_slice, apply_csr_slabs,
    apply_quadratic12_monotonic_stencil_batch, extract_healpix_same_nside_csr, CsrWeights,
};
pub use weights_interop::{
    canonicalize_csr_rows, coo_1based_to_csr, csr_to_coo_1based, OneBasedIndex,
};

/// Return the total estimated memory footprint (in bytes) of all currently cached horizontal plans.
pub fn cached_bytes() -> usize {
    plan::cached_horizontal_plan_bytes()
        .saturating_add(masked::cached_masked_bytes())
        .saturating_add(conservative::cached_conservative_bytes())
        .saturating_add(conservative_fct::cached_conservative_fct_bytes())
        .saturating_add(gridbox_stats::cached_gridbox_stats_bytes())
        .saturating_add(healpix::cached_healpix_bytes())
        .saturating_add(knn::cached_knn_bytes())
        .saturating_add(voronoi::cached_voronoi_bytes())
        .saturating_add(nabla::cached_nabla_bytes())
}
