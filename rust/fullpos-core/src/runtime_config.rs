//! Lock-free runtime configuration store for cache capacities, scratch limits,
//! parallel tile sizes, and numerical/physical guard tolerances.
//!
//! All values initialize to calibrated defaults (with optional `FULLPOS_*`
//! environment overrides on first access) and expose zero-allocation
//! `Ordering::Relaxed` atomic readers for hot-path code.

use core::f64::consts::PI;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::OnceLock;

use crate::constants::TOPPRES;
use crate::planner::parse_memory_size_string;
use crate::{FullposError, Result};

const DEFAULT_FOURIER_SCRATCH_BYTES: usize = 384 * 1024 * 1024;
const DEFAULT_SPECTRAL_CACHE_MAX_BYTES: usize = 2 * 1024 * 1024 * 1024;
const DEFAULT_HORIZONTAL_CACHE_MAX_BYTES: usize = 1024 * 1024 * 1024;
const DEFAULT_MIR_351_TOL_RAD: f64 = 2.0e-6 * (PI / 180.0);
const DEFAULT_CAPE_Q_MIN: f64 = 1.0e-7;
const DEFAULT_CAPE_Q_MAX: f64 = 1.0 - DEFAULT_CAPE_Q_MIN;
const DEFAULT_UNIT_STRETCH_TOL: f64 = 100.0 * f64::EPSILON;
const DEFAULT_WEIGHT_PRUNE_EPSILON: f64 = 1.0e-10;

/// Global runtime-tunable configuration across FullPos Rust crates.
///
/// Defaults preserve calibrated behavior bit-for-bit. Passing explicit values
/// via [`set_runtime_config`] avoids source edits or wheel recompilation when
/// tuning caches, CPU tile sizes, or numerical tolerances.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RuntimeConfig {
    // --- Plan & thread-pool LRU cache limits ---
    pub spectral_plan_cache_size: usize,
    pub lam_plan_cache_size: usize,
    pub healpix_spectral_cache_size: usize,
    pub stretched_filter_cache_size: usize,
    pub horizontal_plan_cache_size: usize,
    pub fe_plan_cache_size: usize,
    pub nabla_plan_cache_size: usize,
    pub healpix_coord_cache_size: usize,
    pub thread_pool_cache_size: usize,
    pub spectral_cache_max_bytes: usize,
    pub horizontal_cache_max_bytes: usize,

    // --- Spectral scratch & algorithm limits ---
    pub fourier_scratch_bytes: usize,
    pub max_fields_per_chunk: usize,
    pub schmidt_tier3_max_trunc: usize,

    // --- Parallel & cache tile sizes ---
    pub vertical_tile_cols: usize,
    pub stream_tile_cols: usize,
    pub rh_tile_cols: usize,
    pub strided_tile_cols: usize,
    pub apache_strided_tile_cols: usize,
    pub weather_sub_tile_cols: usize,
    pub gust_chunk_size: usize,
    pub ftinv_lat_tile: usize,
    pub legendre_setup_lat_tile: usize,
    pub schmidt_point_tile: usize,
    pub lam_row_tile: usize,
    pub horizontal_target_tile_size: usize,
    pub fe_target_tile_size: usize,
    pub fe_build_tile_size: usize,
    pub voronoi_target_tile_size: usize,
    pub nabla_tile_size: usize,
    pub gridbox_target_tile_size: usize,
    pub fct_l1_subtile: usize,
    pub vector_tile_size: usize,
    pub cgrid_tile_pts: usize,

    // --- Numerical tolerances, iteration caps & physical guards ---
    pub cape_t_min: f64,
    pub cape_t_max: f64,
    pub cape_q_min: f64,
    pub cape_q_max: f64,
    pub cape_min_deriv: f64,
    pub saturation_q_max: f64,
    pub top_pressure_pa: f64,
    pub fe_epsilon: f64,
    pub fe_max_epsilon_attempts: usize,
    pub fe_quad_newton_max_iters: usize,
    pub mir_351_tol_rad: f64,
    pub conservative_max_iters: usize,
    pub schmidt_pole_tol_deg: f64,
    pub schmidt_pole_cos_tol: f64,
    pub nabla_pole_tol_rad: f64,
    pub area_lat_tol: f64,
    pub area_lon_tol: f64,
    pub area_seam_tol: f64,
    pub knn_distance_tolerance_m: f64,
    pub weno_eps: f64,
    pub healpix_polar_zero_trim_eps: f64,
    pub unit_stretch_tol: f64,
    pub weight_prune_epsilon: f64,
}

/// Summary returned by [`set_runtime_config`] and [`reset_runtime_config`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RuntimeConfigUpdate {
    pub previous: RuntimeConfig,
    pub current: RuntimeConfig,
    pub cache_limits_changed: bool,
    pub plan_tolerances_changed: bool,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            spectral_plan_cache_size: 4,
            lam_plan_cache_size: 4,
            healpix_spectral_cache_size: 4,
            stretched_filter_cache_size: 8,
            horizontal_plan_cache_size: 8,
            fe_plan_cache_size: 4,
            nabla_plan_cache_size: 4,
            healpix_coord_cache_size: 4,
            thread_pool_cache_size: 8,
            spectral_cache_max_bytes: DEFAULT_SPECTRAL_CACHE_MAX_BYTES,
            horizontal_cache_max_bytes: DEFAULT_HORIZONTAL_CACHE_MAX_BYTES,

            fourier_scratch_bytes: DEFAULT_FOURIER_SCRATCH_BYTES,
            max_fields_per_chunk: 32,
            schmidt_tier3_max_trunc: 800,

            vertical_tile_cols: 256,
            stream_tile_cols: 256,
            rh_tile_cols: 256,
            strided_tile_cols: 128,
            apache_strided_tile_cols: 64,
            weather_sub_tile_cols: 64,
            gust_chunk_size: 4096,
            ftinv_lat_tile: 4,
            legendre_setup_lat_tile: 32,
            schmidt_point_tile: 16,
            lam_row_tile: 4,
            horizontal_target_tile_size: 4096,
            fe_target_tile_size: 4096,
            fe_build_tile_size: 1024,
            voronoi_target_tile_size: 4096,
            nabla_tile_size: 4096,
            gridbox_target_tile_size: 4096,
            fct_l1_subtile: 64,
            vector_tile_size: 2048,
            cgrid_tile_pts: 2048,

            cape_t_min: 150.0,
            cape_t_max: 400.0,
            cape_q_min: DEFAULT_CAPE_Q_MIN,
            cape_q_max: DEFAULT_CAPE_Q_MAX,
            cape_min_deriv: 1000.0,
            saturation_q_max: 0.5,
            top_pressure_pa: TOPPRES,
            fe_epsilon: 1.0e-15,
            fe_max_epsilon_attempts: 10,
            fe_quad_newton_max_iters: 12,
            mir_351_tol_rad: DEFAULT_MIR_351_TOL_RAD,
            conservative_max_iters: 4096,
            schmidt_pole_tol_deg: 1.0e-11,
            schmidt_pole_cos_tol: 1.0e-12,
            nabla_pole_tol_rad: 1.0e-7,
            area_lat_tol: 1.0e-11,
            area_lon_tol: 1.0e-11,
            area_seam_tol: 1.0e-9,
            knn_distance_tolerance_m: 1.0,
            weno_eps: 1.0e-6,
            healpix_polar_zero_trim_eps: 1.0e-300,
            unit_stretch_tol: DEFAULT_UNIT_STRETCH_TOL,
            weight_prune_epsilon: DEFAULT_WEIGHT_PRUNE_EPSILON,
        }
    }
}

fn check_pos_usize(name: &str, val: usize) -> Result<()> {
    if val == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "RuntimeConfig.{name} must be >= 1, got {val}"
        )));
    }
    Ok(())
}

fn check_pos_f64(name: &str, val: f64) -> Result<()> {
    if !val.is_finite() || val <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "RuntimeConfig.{name} must be finite and > 0.0, got {val}"
        )));
    }
    Ok(())
}

fn check_nonneg_f64(name: &str, val: f64) -> Result<()> {
    if !val.is_finite() || val < 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "RuntimeConfig.{name} must be finite and >= 0.0, got {val}"
        )));
    }
    Ok(())
}

impl RuntimeConfig {
    /// Validate every field invariant before committing to the global store.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("spectral_plan_cache_size", self.spectral_plan_cache_size),
            ("lam_plan_cache_size", self.lam_plan_cache_size),
            (
                "healpix_spectral_cache_size",
                self.healpix_spectral_cache_size,
            ),
            (
                "stretched_filter_cache_size",
                self.stretched_filter_cache_size,
            ),
            (
                "horizontal_plan_cache_size",
                self.horizontal_plan_cache_size,
            ),
            ("fe_plan_cache_size", self.fe_plan_cache_size),
            ("nabla_plan_cache_size", self.nabla_plan_cache_size),
            ("healpix_coord_cache_size", self.healpix_coord_cache_size),
            ("thread_pool_cache_size", self.thread_pool_cache_size),
            ("spectral_cache_max_bytes", self.spectral_cache_max_bytes),
            (
                "horizontal_cache_max_bytes",
                self.horizontal_cache_max_bytes,
            ),
            ("fourier_scratch_bytes", self.fourier_scratch_bytes),
            ("max_fields_per_chunk", self.max_fields_per_chunk),
            ("vertical_tile_cols", self.vertical_tile_cols),
            ("stream_tile_cols", self.stream_tile_cols),
            ("rh_tile_cols", self.rh_tile_cols),
            ("strided_tile_cols", self.strided_tile_cols),
            ("apache_strided_tile_cols", self.apache_strided_tile_cols),
            ("weather_sub_tile_cols", self.weather_sub_tile_cols),
            ("gust_chunk_size", self.gust_chunk_size),
            ("ftinv_lat_tile", self.ftinv_lat_tile),
            ("legendre_setup_lat_tile", self.legendre_setup_lat_tile),
            ("schmidt_point_tile", self.schmidt_point_tile),
            ("lam_row_tile", self.lam_row_tile),
            (
                "horizontal_target_tile_size",
                self.horizontal_target_tile_size,
            ),
            ("fe_target_tile_size", self.fe_target_tile_size),
            ("fe_build_tile_size", self.fe_build_tile_size),
            ("voronoi_target_tile_size", self.voronoi_target_tile_size),
            ("nabla_tile_size", self.nabla_tile_size),
            ("gridbox_target_tile_size", self.gridbox_target_tile_size),
            ("fct_l1_subtile", self.fct_l1_subtile),
            ("vector_tile_size", self.vector_tile_size),
            ("cgrid_tile_pts", self.cgrid_tile_pts),
            ("fe_max_epsilon_attempts", self.fe_max_epsilon_attempts),
            ("fe_quad_newton_max_iters", self.fe_quad_newton_max_iters),
            ("conservative_max_iters", self.conservative_max_iters),
        ] {
            check_pos_usize(name, val)?;
        }

        check_pos_f64("cape_t_min", self.cape_t_min)?;
        check_pos_f64("cape_t_max", self.cape_t_max)?;
        if self.cape_t_min >= self.cape_t_max {
            return Err(FullposError::InvalidArgument(format!(
                "RuntimeConfig.cape_t_min ({}) must be < cape_t_max ({})",
                self.cape_t_min, self.cape_t_max
            )));
        }
        check_pos_f64("cape_q_min", self.cape_q_min)?;
        if self.cape_q_min >= 0.5 {
            return Err(FullposError::InvalidArgument(format!(
                "RuntimeConfig.cape_q_min must be < 0.5, got {}",
                self.cape_q_min
            )));
        }
        if !self.cape_q_max.is_finite()
            || self.cape_q_max <= self.cape_q_min
            || self.cape_q_max > 1.0
        {
            return Err(FullposError::InvalidArgument(format!(
                "RuntimeConfig.cape_q_max must lie in (cape_q_min={}, 1.0], got {}",
                self.cape_q_min, self.cape_q_max
            )));
        }
        check_pos_f64("cape_min_deriv", self.cape_min_deriv)?;
        if !self.saturation_q_max.is_finite()
            || self.saturation_q_max <= 0.0
            || self.saturation_q_max > 1.0
        {
            return Err(FullposError::InvalidArgument(format!(
                "RuntimeConfig.saturation_q_max must lie in (0.0, 1.0], got {}",
                self.saturation_q_max
            )));
        }
        check_pos_f64("top_pressure_pa", self.top_pressure_pa)?;
        check_pos_f64("fe_epsilon", self.fe_epsilon)?;
        check_pos_f64("weno_eps", self.weno_eps)?;

        for (name, val) in [
            ("mir_351_tol_rad", self.mir_351_tol_rad),
            ("schmidt_pole_tol_deg", self.schmidt_pole_tol_deg),
            ("schmidt_pole_cos_tol", self.schmidt_pole_cos_tol),
            ("nabla_pole_tol_rad", self.nabla_pole_tol_rad),
            ("area_lat_tol", self.area_lat_tol),
            ("area_lon_tol", self.area_lon_tol),
            ("area_seam_tol", self.area_seam_tol),
            ("knn_distance_tolerance_m", self.knn_distance_tolerance_m),
            (
                "healpix_polar_zero_trim_eps",
                self.healpix_polar_zero_trim_eps,
            ),
            ("unit_stretch_tol", self.unit_stretch_tol),
            ("weight_prune_epsilon", self.weight_prune_epsilon),
        ] {
            check_nonneg_f64(name, val)?;
        }

        Ok(())
    }

    fn cache_limits_differ(&self, other: &Self) -> bool {
        self.spectral_plan_cache_size != other.spectral_plan_cache_size
            || self.lam_plan_cache_size != other.lam_plan_cache_size
            || self.healpix_spectral_cache_size != other.healpix_spectral_cache_size
            || self.stretched_filter_cache_size != other.stretched_filter_cache_size
            || self.horizontal_plan_cache_size != other.horizontal_plan_cache_size
            || self.fe_plan_cache_size != other.fe_plan_cache_size
            || self.nabla_plan_cache_size != other.nabla_plan_cache_size
            || self.healpix_coord_cache_size != other.healpix_coord_cache_size
            || self.thread_pool_cache_size != other.thread_pool_cache_size
            || self.spectral_cache_max_bytes != other.spectral_cache_max_bytes
            || self.horizontal_cache_max_bytes != other.horizontal_cache_max_bytes
    }

    fn plan_tolerances_differ(&self, other: &Self) -> bool {
        self.fe_epsilon.to_bits() != other.fe_epsilon.to_bits()
            || self.fe_max_epsilon_attempts != other.fe_max_epsilon_attempts
            || self.fe_quad_newton_max_iters != other.fe_quad_newton_max_iters
            || self.mir_351_tol_rad.to_bits() != other.mir_351_tol_rad.to_bits()
            || self.conservative_max_iters != other.conservative_max_iters
            || self.schmidt_pole_tol_deg.to_bits() != other.schmidt_pole_tol_deg.to_bits()
            || self.schmidt_pole_cos_tol.to_bits() != other.schmidt_pole_cos_tol.to_bits()
            || self.nabla_pole_tol_rad.to_bits() != other.nabla_pole_tol_rad.to_bits()
            || self.knn_distance_tolerance_m.to_bits() != other.knn_distance_tolerance_m.to_bits()
            || self.healpix_polar_zero_trim_eps.to_bits()
                != other.healpix_polar_zero_trim_eps.to_bits()
            || self.unit_stretch_tol.to_bits() != other.unit_stretch_tol.to_bits()
            || self.weight_prune_epsilon.to_bits() != other.weight_prune_epsilon.to_bits()
            || self.legendre_setup_lat_tile != other.legendre_setup_lat_tile
    }
}

struct AtomicRuntimeStore {
    spectral_plan_cache_size: AtomicUsize,
    lam_plan_cache_size: AtomicUsize,
    healpix_spectral_cache_size: AtomicUsize,
    stretched_filter_cache_size: AtomicUsize,
    horizontal_plan_cache_size: AtomicUsize,
    fe_plan_cache_size: AtomicUsize,
    nabla_plan_cache_size: AtomicUsize,
    healpix_coord_cache_size: AtomicUsize,
    thread_pool_cache_size: AtomicUsize,
    spectral_cache_max_bytes: AtomicUsize,
    horizontal_cache_max_bytes: AtomicUsize,

    fourier_scratch_bytes: AtomicUsize,
    max_fields_per_chunk: AtomicUsize,
    schmidt_tier3_max_trunc: AtomicUsize,

    vertical_tile_cols: AtomicUsize,
    stream_tile_cols: AtomicUsize,
    rh_tile_cols: AtomicUsize,
    strided_tile_cols: AtomicUsize,
    apache_strided_tile_cols: AtomicUsize,
    weather_sub_tile_cols: AtomicUsize,
    gust_chunk_size: AtomicUsize,
    ftinv_lat_tile: AtomicUsize,
    legendre_setup_lat_tile: AtomicUsize,
    schmidt_point_tile: AtomicUsize,
    lam_row_tile: AtomicUsize,
    horizontal_target_tile_size: AtomicUsize,
    fe_target_tile_size: AtomicUsize,
    fe_build_tile_size: AtomicUsize,
    voronoi_target_tile_size: AtomicUsize,
    nabla_tile_size: AtomicUsize,
    gridbox_target_tile_size: AtomicUsize,
    fct_l1_subtile: AtomicUsize,
    vector_tile_size: AtomicUsize,
    cgrid_tile_pts: AtomicUsize,

    cape_t_min_bits: AtomicU64,
    cape_t_max_bits: AtomicU64,
    cape_q_min_bits: AtomicU64,
    cape_q_max_bits: AtomicU64,
    cape_min_deriv_bits: AtomicU64,
    saturation_q_max_bits: AtomicU64,
    top_pressure_pa_bits: AtomicU64,
    fe_epsilon_bits: AtomicU64,
    fe_max_epsilon_attempts: AtomicUsize,
    fe_quad_newton_max_iters: AtomicUsize,
    mir_351_tol_rad_bits: AtomicU64,
    conservative_max_iters: AtomicUsize,
    schmidt_pole_tol_deg_bits: AtomicU64,
    schmidt_pole_cos_tol_bits: AtomicU64,
    nabla_pole_tol_rad_bits: AtomicU64,
    area_lat_tol_bits: AtomicU64,
    area_lon_tol_bits: AtomicU64,
    area_seam_tol_bits: AtomicU64,
    knn_distance_tolerance_m_bits: AtomicU64,
    weno_eps_bits: AtomicU64,
    healpix_polar_zero_trim_eps_bits: AtomicU64,
    unit_stretch_tol_bits: AtomicU64,
    weight_prune_epsilon_bits: AtomicU64,
}

impl AtomicRuntimeStore {
    fn from_config(cfg: RuntimeConfig) -> Self {
        Self {
            spectral_plan_cache_size: AtomicUsize::new(cfg.spectral_plan_cache_size),
            lam_plan_cache_size: AtomicUsize::new(cfg.lam_plan_cache_size),
            healpix_spectral_cache_size: AtomicUsize::new(cfg.healpix_spectral_cache_size),
            stretched_filter_cache_size: AtomicUsize::new(cfg.stretched_filter_cache_size),
            horizontal_plan_cache_size: AtomicUsize::new(cfg.horizontal_plan_cache_size),
            fe_plan_cache_size: AtomicUsize::new(cfg.fe_plan_cache_size),
            nabla_plan_cache_size: AtomicUsize::new(cfg.nabla_plan_cache_size),
            healpix_coord_cache_size: AtomicUsize::new(cfg.healpix_coord_cache_size),
            thread_pool_cache_size: AtomicUsize::new(cfg.thread_pool_cache_size),
            spectral_cache_max_bytes: AtomicUsize::new(cfg.spectral_cache_max_bytes),
            horizontal_cache_max_bytes: AtomicUsize::new(cfg.horizontal_cache_max_bytes),

            fourier_scratch_bytes: AtomicUsize::new(cfg.fourier_scratch_bytes),
            max_fields_per_chunk: AtomicUsize::new(cfg.max_fields_per_chunk),
            schmidt_tier3_max_trunc: AtomicUsize::new(cfg.schmidt_tier3_max_trunc),

            vertical_tile_cols: AtomicUsize::new(cfg.vertical_tile_cols),
            stream_tile_cols: AtomicUsize::new(cfg.stream_tile_cols),
            rh_tile_cols: AtomicUsize::new(cfg.rh_tile_cols),
            strided_tile_cols: AtomicUsize::new(cfg.strided_tile_cols),
            apache_strided_tile_cols: AtomicUsize::new(cfg.apache_strided_tile_cols),
            weather_sub_tile_cols: AtomicUsize::new(cfg.weather_sub_tile_cols),
            gust_chunk_size: AtomicUsize::new(cfg.gust_chunk_size),
            ftinv_lat_tile: AtomicUsize::new(cfg.ftinv_lat_tile),
            legendre_setup_lat_tile: AtomicUsize::new(cfg.legendre_setup_lat_tile),
            schmidt_point_tile: AtomicUsize::new(cfg.schmidt_point_tile),
            lam_row_tile: AtomicUsize::new(cfg.lam_row_tile),
            horizontal_target_tile_size: AtomicUsize::new(cfg.horizontal_target_tile_size),
            fe_target_tile_size: AtomicUsize::new(cfg.fe_target_tile_size),
            fe_build_tile_size: AtomicUsize::new(cfg.fe_build_tile_size),
            voronoi_target_tile_size: AtomicUsize::new(cfg.voronoi_target_tile_size),
            nabla_tile_size: AtomicUsize::new(cfg.nabla_tile_size),
            gridbox_target_tile_size: AtomicUsize::new(cfg.gridbox_target_tile_size),
            fct_l1_subtile: AtomicUsize::new(cfg.fct_l1_subtile),
            vector_tile_size: AtomicUsize::new(cfg.vector_tile_size),
            cgrid_tile_pts: AtomicUsize::new(cfg.cgrid_tile_pts),

            cape_t_min_bits: AtomicU64::new(cfg.cape_t_min.to_bits()),
            cape_t_max_bits: AtomicU64::new(cfg.cape_t_max.to_bits()),
            cape_q_min_bits: AtomicU64::new(cfg.cape_q_min.to_bits()),
            cape_q_max_bits: AtomicU64::new(cfg.cape_q_max.to_bits()),
            cape_min_deriv_bits: AtomicU64::new(cfg.cape_min_deriv.to_bits()),
            saturation_q_max_bits: AtomicU64::new(cfg.saturation_q_max.to_bits()),
            top_pressure_pa_bits: AtomicU64::new(cfg.top_pressure_pa.to_bits()),
            fe_epsilon_bits: AtomicU64::new(cfg.fe_epsilon.to_bits()),
            fe_max_epsilon_attempts: AtomicUsize::new(cfg.fe_max_epsilon_attempts),
            fe_quad_newton_max_iters: AtomicUsize::new(cfg.fe_quad_newton_max_iters),
            mir_351_tol_rad_bits: AtomicU64::new(cfg.mir_351_tol_rad.to_bits()),
            conservative_max_iters: AtomicUsize::new(cfg.conservative_max_iters),
            schmidt_pole_tol_deg_bits: AtomicU64::new(cfg.schmidt_pole_tol_deg.to_bits()),
            schmidt_pole_cos_tol_bits: AtomicU64::new(cfg.schmidt_pole_cos_tol.to_bits()),
            nabla_pole_tol_rad_bits: AtomicU64::new(cfg.nabla_pole_tol_rad.to_bits()),
            area_lat_tol_bits: AtomicU64::new(cfg.area_lat_tol.to_bits()),
            area_lon_tol_bits: AtomicU64::new(cfg.area_lon_tol.to_bits()),
            area_seam_tol_bits: AtomicU64::new(cfg.area_seam_tol.to_bits()),
            knn_distance_tolerance_m_bits: AtomicU64::new(cfg.knn_distance_tolerance_m.to_bits()),
            weno_eps_bits: AtomicU64::new(cfg.weno_eps.to_bits()),
            healpix_polar_zero_trim_eps_bits: AtomicU64::new(
                cfg.healpix_polar_zero_trim_eps.to_bits(),
            ),
            unit_stretch_tol_bits: AtomicU64::new(cfg.unit_stretch_tol.to_bits()),
            weight_prune_epsilon_bits: AtomicU64::new(cfg.weight_prune_epsilon.to_bits()),
        }
    }

    fn snapshot(&self) -> RuntimeConfig {
        let r = Ordering::Relaxed;
        RuntimeConfig {
            spectral_plan_cache_size: self.spectral_plan_cache_size.load(r),
            lam_plan_cache_size: self.lam_plan_cache_size.load(r),
            healpix_spectral_cache_size: self.healpix_spectral_cache_size.load(r),
            stretched_filter_cache_size: self.stretched_filter_cache_size.load(r),
            horizontal_plan_cache_size: self.horizontal_plan_cache_size.load(r),
            fe_plan_cache_size: self.fe_plan_cache_size.load(r),
            nabla_plan_cache_size: self.nabla_plan_cache_size.load(r),
            healpix_coord_cache_size: self.healpix_coord_cache_size.load(r),
            thread_pool_cache_size: self.thread_pool_cache_size.load(r),
            spectral_cache_max_bytes: self.spectral_cache_max_bytes.load(r),
            horizontal_cache_max_bytes: self.horizontal_cache_max_bytes.load(r),
            fourier_scratch_bytes: self.fourier_scratch_bytes.load(r),
            max_fields_per_chunk: self.max_fields_per_chunk.load(r),
            schmidt_tier3_max_trunc: self.schmidt_tier3_max_trunc.load(r),
            vertical_tile_cols: self.vertical_tile_cols.load(r),
            stream_tile_cols: self.stream_tile_cols.load(r),
            rh_tile_cols: self.rh_tile_cols.load(r),
            strided_tile_cols: self.strided_tile_cols.load(r),
            apache_strided_tile_cols: self.apache_strided_tile_cols.load(r),
            weather_sub_tile_cols: self.weather_sub_tile_cols.load(r),
            gust_chunk_size: self.gust_chunk_size.load(r),
            ftinv_lat_tile: self.ftinv_lat_tile.load(r),
            legendre_setup_lat_tile: self.legendre_setup_lat_tile.load(r),
            schmidt_point_tile: self.schmidt_point_tile.load(r),
            lam_row_tile: self.lam_row_tile.load(r),
            horizontal_target_tile_size: self.horizontal_target_tile_size.load(r),
            fe_target_tile_size: self.fe_target_tile_size.load(r),
            fe_build_tile_size: self.fe_build_tile_size.load(r),
            voronoi_target_tile_size: self.voronoi_target_tile_size.load(r),
            nabla_tile_size: self.nabla_tile_size.load(r),
            gridbox_target_tile_size: self.gridbox_target_tile_size.load(r),
            fct_l1_subtile: self.fct_l1_subtile.load(r),
            vector_tile_size: self.vector_tile_size.load(r),
            cgrid_tile_pts: self.cgrid_tile_pts.load(r),
            cape_t_min: f64::from_bits(self.cape_t_min_bits.load(r)),
            cape_t_max: f64::from_bits(self.cape_t_max_bits.load(r)),
            cape_q_min: f64::from_bits(self.cape_q_min_bits.load(r)),
            cape_q_max: f64::from_bits(self.cape_q_max_bits.load(r)),
            cape_min_deriv: f64::from_bits(self.cape_min_deriv_bits.load(r)),
            saturation_q_max: f64::from_bits(self.saturation_q_max_bits.load(r)),
            top_pressure_pa: f64::from_bits(self.top_pressure_pa_bits.load(r)),
            fe_epsilon: f64::from_bits(self.fe_epsilon_bits.load(r)),
            fe_max_epsilon_attempts: self.fe_max_epsilon_attempts.load(r),
            fe_quad_newton_max_iters: self.fe_quad_newton_max_iters.load(r),
            mir_351_tol_rad: f64::from_bits(self.mir_351_tol_rad_bits.load(r)),
            conservative_max_iters: self.conservative_max_iters.load(r),
            schmidt_pole_tol_deg: f64::from_bits(self.schmidt_pole_tol_deg_bits.load(r)),
            schmidt_pole_cos_tol: f64::from_bits(self.schmidt_pole_cos_tol_bits.load(r)),
            nabla_pole_tol_rad: f64::from_bits(self.nabla_pole_tol_rad_bits.load(r)),
            area_lat_tol: f64::from_bits(self.area_lat_tol_bits.load(r)),
            area_lon_tol: f64::from_bits(self.area_lon_tol_bits.load(r)),
            area_seam_tol: f64::from_bits(self.area_seam_tol_bits.load(r)),
            knn_distance_tolerance_m: f64::from_bits(self.knn_distance_tolerance_m_bits.load(r)),
            weno_eps: f64::from_bits(self.weno_eps_bits.load(r)),
            healpix_polar_zero_trim_eps: f64::from_bits(
                self.healpix_polar_zero_trim_eps_bits.load(r),
            ),
            unit_stretch_tol: f64::from_bits(self.unit_stretch_tol_bits.load(r)),
            weight_prune_epsilon: f64::from_bits(self.weight_prune_epsilon_bits.load(r)),
        }
    }

    fn store(&self, cfg: RuntimeConfig) {
        let w = Ordering::Relaxed;
        self.spectral_plan_cache_size
            .store(cfg.spectral_plan_cache_size, w);
        self.lam_plan_cache_size.store(cfg.lam_plan_cache_size, w);
        self.healpix_spectral_cache_size
            .store(cfg.healpix_spectral_cache_size, w);
        self.stretched_filter_cache_size
            .store(cfg.stretched_filter_cache_size, w);
        self.horizontal_plan_cache_size
            .store(cfg.horizontal_plan_cache_size, w);
        self.fe_plan_cache_size.store(cfg.fe_plan_cache_size, w);
        self.nabla_plan_cache_size
            .store(cfg.nabla_plan_cache_size, w);
        self.healpix_coord_cache_size
            .store(cfg.healpix_coord_cache_size, w);
        self.thread_pool_cache_size
            .store(cfg.thread_pool_cache_size, w);
        self.spectral_cache_max_bytes
            .store(cfg.spectral_cache_max_bytes, w);
        self.horizontal_cache_max_bytes
            .store(cfg.horizontal_cache_max_bytes, w);
        self.fourier_scratch_bytes
            .store(cfg.fourier_scratch_bytes, w);
        self.max_fields_per_chunk.store(cfg.max_fields_per_chunk, w);
        self.schmidt_tier3_max_trunc
            .store(cfg.schmidt_tier3_max_trunc, w);
        self.vertical_tile_cols.store(cfg.vertical_tile_cols, w);
        self.stream_tile_cols.store(cfg.stream_tile_cols, w);
        self.rh_tile_cols.store(cfg.rh_tile_cols, w);
        self.strided_tile_cols.store(cfg.strided_tile_cols, w);
        self.apache_strided_tile_cols
            .store(cfg.apache_strided_tile_cols, w);
        self.weather_sub_tile_cols
            .store(cfg.weather_sub_tile_cols, w);
        self.gust_chunk_size.store(cfg.gust_chunk_size, w);
        self.ftinv_lat_tile.store(cfg.ftinv_lat_tile, w);
        self.legendre_setup_lat_tile
            .store(cfg.legendre_setup_lat_tile, w);
        self.schmidt_point_tile.store(cfg.schmidt_point_tile, w);
        self.lam_row_tile.store(cfg.lam_row_tile, w);
        self.horizontal_target_tile_size
            .store(cfg.horizontal_target_tile_size, w);
        self.fe_target_tile_size.store(cfg.fe_target_tile_size, w);
        self.fe_build_tile_size.store(cfg.fe_build_tile_size, w);
        self.voronoi_target_tile_size
            .store(cfg.voronoi_target_tile_size, w);
        self.nabla_tile_size.store(cfg.nabla_tile_size, w);
        self.gridbox_target_tile_size
            .store(cfg.gridbox_target_tile_size, w);
        self.fct_l1_subtile.store(cfg.fct_l1_subtile, w);
        self.vector_tile_size.store(cfg.vector_tile_size, w);
        self.cgrid_tile_pts.store(cfg.cgrid_tile_pts, w);
        self.cape_t_min_bits.store(cfg.cape_t_min.to_bits(), w);
        self.cape_t_max_bits.store(cfg.cape_t_max.to_bits(), w);
        self.cape_q_min_bits.store(cfg.cape_q_min.to_bits(), w);
        self.cape_q_max_bits.store(cfg.cape_q_max.to_bits(), w);
        self.cape_min_deriv_bits
            .store(cfg.cape_min_deriv.to_bits(), w);
        self.saturation_q_max_bits
            .store(cfg.saturation_q_max.to_bits(), w);
        self.top_pressure_pa_bits
            .store(cfg.top_pressure_pa.to_bits(), w);
        self.fe_epsilon_bits.store(cfg.fe_epsilon.to_bits(), w);
        self.fe_max_epsilon_attempts
            .store(cfg.fe_max_epsilon_attempts, w);
        self.fe_quad_newton_max_iters
            .store(cfg.fe_quad_newton_max_iters, w);
        self.mir_351_tol_rad_bits
            .store(cfg.mir_351_tol_rad.to_bits(), w);
        self.conservative_max_iters
            .store(cfg.conservative_max_iters, w);
        self.schmidt_pole_tol_deg_bits
            .store(cfg.schmidt_pole_tol_deg.to_bits(), w);
        self.schmidt_pole_cos_tol_bits
            .store(cfg.schmidt_pole_cos_tol.to_bits(), w);
        self.nabla_pole_tol_rad_bits
            .store(cfg.nabla_pole_tol_rad.to_bits(), w);
        self.area_lat_tol_bits.store(cfg.area_lat_tol.to_bits(), w);
        self.area_lon_tol_bits.store(cfg.area_lon_tol.to_bits(), w);
        self.area_seam_tol_bits
            .store(cfg.area_seam_tol.to_bits(), w);
        self.knn_distance_tolerance_m_bits
            .store(cfg.knn_distance_tolerance_m.to_bits(), w);
        self.weno_eps_bits.store(cfg.weno_eps.to_bits(), w);
        self.healpix_polar_zero_trim_eps_bits
            .store(cfg.healpix_polar_zero_trim_eps.to_bits(), w);
        self.unit_stretch_tol_bits
            .store(cfg.unit_stretch_tol.to_bits(), w);
        self.weight_prune_epsilon_bits
            .store(cfg.weight_prune_epsilon.to_bits(), w);
    }
}

fn parse_env_config_with<F: Fn(&str) -> Option<String>>(lookup: F) -> RuntimeConfig {
    let mut cfg = RuntimeConfig::default();

    let get_usize = |key: &str| -> Option<usize> {
        let raw = lookup(key)?;
        let t = raw.trim();
        (!t.is_empty()).then(|| t.parse::<usize>().ok()).flatten()
    };
    let get_f64 = |key: &str| -> Option<f64> {
        let raw = lookup(key)?;
        let t = raw.trim();
        (!t.is_empty()).then(|| t.parse::<f64>().ok()).flatten()
    };
    let get_mem_bytes = |key: &str| -> Option<usize> {
        let raw = lookup(key)?;
        let t = raw.trim();
        if t.is_empty() {
            return None;
        }
        parse_memory_size_string(t, false)
            .and_then(|n| usize::try_from(n).ok())
            .or_else(|| t.parse::<usize>().ok())
    };

    if let Some(v) = get_usize("FULLPOS_SPECTRAL_PLAN_CACHE_SIZE") {
        cfg.spectral_plan_cache_size = v;
    }
    if let Some(v) = get_usize("FULLPOS_LAM_PLAN_CACHE_SIZE") {
        cfg.lam_plan_cache_size = v;
    }
    if let Some(v) = get_usize("FULLPOS_HEALPIX_SPECTRAL_CACHE_SIZE") {
        cfg.healpix_spectral_cache_size = v;
    }
    if let Some(v) = get_usize("FULLPOS_STRETCHED_FILTER_CACHE_SIZE") {
        cfg.stretched_filter_cache_size = v;
    }
    if let Some(v) = get_usize("FULLPOS_HORIZONTAL_PLAN_CACHE_SIZE") {
        cfg.horizontal_plan_cache_size = v;
    }
    if let Some(v) = get_usize("FULLPOS_FE_PLAN_CACHE_SIZE") {
        cfg.fe_plan_cache_size = v;
    }
    if let Some(v) = get_usize("FULLPOS_NABLA_PLAN_CACHE_SIZE") {
        cfg.nabla_plan_cache_size = v;
    }
    if let Some(v) = get_usize("FULLPOS_HEALPIX_COORD_CACHE_SIZE") {
        cfg.healpix_coord_cache_size = v;
    }
    if let Some(v) = get_usize("FULLPOS_THREAD_POOL_CACHE_SIZE") {
        cfg.thread_pool_cache_size = v;
    }
    let spec_cache_env = get_mem_bytes("FULLPOS_SPECTRAL_CACHE_MAX_BYTES");
    let horiz_cache_env = get_mem_bytes("FULLPOS_HORIZONTAL_CACHE_MAX_BYTES");
    if spec_cache_env.is_none() || horiz_cache_env.is_none() {
        if let Some(total) = get_mem_bytes("FULLPOS_MAX_CACHE_BYTES") {
            let half = (total / 2).max(1);
            if spec_cache_env.is_none() {
                cfg.spectral_cache_max_bytes = half;
            }
            if horiz_cache_env.is_none() {
                cfg.horizontal_cache_max_bytes = half;
            }
        }
    }
    if let Some(v) = spec_cache_env {
        cfg.spectral_cache_max_bytes = v;
    }
    if let Some(v) = horiz_cache_env {
        cfg.horizontal_cache_max_bytes = v;
    }
    if let Some(v) = get_mem_bytes("FULLPOS_FOURIER_SCRATCH_BYTES") {
        cfg.fourier_scratch_bytes = v;
    }
    if let Some(v) = get_usize("FULLPOS_MAX_FIELDS_PER_CHUNK") {
        cfg.max_fields_per_chunk = v;
    }
    if let Some(v) = get_usize("FULLPOS_SCHMIDT_TIER3_MAX_TRUNC") {
        cfg.schmidt_tier3_max_trunc = v;
    }
    if let Some(v) = get_usize("FULLPOS_VERTICAL_TILE_COLS") {
        cfg.vertical_tile_cols = v;
    }
    if let Some(v) = get_usize("FULLPOS_STREAM_TILE_COLS") {
        cfg.stream_tile_cols = v;
    }
    if let Some(v) = get_usize("FULLPOS_RH_TILE_COLS") {
        cfg.rh_tile_cols = v;
    }
    if let Some(v) = get_usize("FULLPOS_STRIDED_TILE_COLS") {
        cfg.strided_tile_cols = v;
    }
    if let Some(v) = get_usize("FULLPOS_APACHE_STRIDED_TILE_COLS") {
        cfg.apache_strided_tile_cols = v;
    }
    if let Some(v) = get_usize("FULLPOS_WEATHER_SUB_TILE_COLS") {
        cfg.weather_sub_tile_cols = v;
    }
    if let Some(v) = get_usize("FULLPOS_GUST_CHUNK_SIZE") {
        cfg.gust_chunk_size = v;
    }
    if let Some(v) = get_usize("FULLPOS_FTINV_LAT_TILE") {
        cfg.ftinv_lat_tile = v;
    }
    if let Some(v) = get_usize("FULLPOS_LEGENDRE_SETUP_LAT_TILE") {
        cfg.legendre_setup_lat_tile = v;
    }
    if let Some(v) = get_usize("FULLPOS_SCHMIDT_POINT_TILE") {
        cfg.schmidt_point_tile = v;
    }
    if let Some(v) = get_usize("FULLPOS_LAM_ROW_TILE") {
        cfg.lam_row_tile = v;
    }
    if let Some(v) = get_usize("FULLPOS_HORIZONTAL_TARGET_TILE_SIZE") {
        cfg.horizontal_target_tile_size = v;
    }
    if let Some(v) = get_usize("FULLPOS_FE_TARGET_TILE_SIZE") {
        cfg.fe_target_tile_size = v;
    }
    if let Some(v) = get_usize("FULLPOS_FE_BUILD_TILE_SIZE") {
        cfg.fe_build_tile_size = v;
    }
    if let Some(v) = get_usize("FULLPOS_VORONOI_TARGET_TILE_SIZE") {
        cfg.voronoi_target_tile_size = v;
    }
    if let Some(v) = get_usize("FULLPOS_NABLA_TILE_SIZE") {
        cfg.nabla_tile_size = v;
    }
    if let Some(v) = get_usize("FULLPOS_GRIDBOX_TARGET_TILE_SIZE") {
        cfg.gridbox_target_tile_size = v;
    }
    if let Some(v) = get_usize("FULLPOS_FCT_L1_SUBTILE") {
        cfg.fct_l1_subtile = v;
    }
    if let Some(v) = get_usize("FULLPOS_VECTOR_TILE_SIZE") {
        cfg.vector_tile_size = v;
    }
    if let Some(v) = get_usize("FULLPOS_CGRID_TILE_PTS") {
        cfg.cgrid_tile_pts = v;
    }
    if let Some(v) = get_f64("FULLPOS_CAPE_T_MIN") {
        cfg.cape_t_min = v;
    }
    if let Some(v) = get_f64("FULLPOS_CAPE_T_MAX") {
        cfg.cape_t_max = v;
    }
    if let Some(v) = get_f64("FULLPOS_CAPE_Q_MIN") {
        cfg.cape_q_min = v;
    }
    if let Some(v) = get_f64("FULLPOS_CAPE_Q_MAX") {
        cfg.cape_q_max = v;
    }
    if let Some(v) = get_f64("FULLPOS_CAPE_MIN_DERIV") {
        cfg.cape_min_deriv = v;
    }
    if let Some(v) = get_f64("FULLPOS_SATURATION_Q_MAX") {
        cfg.saturation_q_max = v;
    }
    if let Some(v) = get_f64("FULLPOS_TOP_PRESSURE_PA") {
        cfg.top_pressure_pa = v;
    }
    if let Some(v) = get_f64("FULLPOS_FE_EPSILON") {
        cfg.fe_epsilon = v;
    }
    if let Some(v) = get_usize("FULLPOS_FE_MAX_EPSILON_ATTEMPTS") {
        cfg.fe_max_epsilon_attempts = v;
    }
    if let Some(v) = get_usize("FULLPOS_FE_QUAD_NEWTON_MAX_ITERS") {
        cfg.fe_quad_newton_max_iters = v;
    }
    if let Some(v) = get_f64("FULLPOS_MIR_351_TOL_RAD") {
        cfg.mir_351_tol_rad = v;
    }
    if let Some(v) = get_usize("FULLPOS_CONSERVATIVE_MAX_ITERS") {
        cfg.conservative_max_iters = v;
    }
    if let Some(v) = get_f64("FULLPOS_SCHMIDT_POLE_TOL_DEG") {
        cfg.schmidt_pole_tol_deg = v;
    }
    if let Some(v) = get_f64("FULLPOS_SCHMIDT_POLE_COS_TOL") {
        cfg.schmidt_pole_cos_tol = v;
    }
    if let Some(v) = get_f64("FULLPOS_NABLA_POLE_TOL_RAD") {
        cfg.nabla_pole_tol_rad = v;
    }
    if let Some(v) = get_f64("FULLPOS_AREA_LAT_TOL") {
        cfg.area_lat_tol = v;
    }
    if let Some(v) = get_f64("FULLPOS_AREA_LON_TOL") {
        cfg.area_lon_tol = v;
    }
    if let Some(v) = get_f64("FULLPOS_AREA_SEAM_TOL") {
        cfg.area_seam_tol = v;
    }
    if let Some(v) = get_f64("FULLPOS_KNN_DISTANCE_TOLERANCE_M") {
        cfg.knn_distance_tolerance_m = v;
    }
    if let Some(v) = get_f64("FULLPOS_WENO_EPS") {
        cfg.weno_eps = v;
    }
    if let Some(v) = get_f64("FULLPOS_HEALPIX_POLAR_ZERO_TRIM_EPS") {
        cfg.healpix_polar_zero_trim_eps = v;
    }
    if let Some(v) = get_f64("FULLPOS_UNIT_STRETCH_TOL") {
        cfg.unit_stretch_tol = v;
    }
    if let Some(v) = get_f64("FULLPOS_WEIGHT_PRUNE_EPSILON") {
        cfg.weight_prune_epsilon = v;
    }

    if cfg.validate().is_ok() {
        cfg
    } else {
        RuntimeConfig::default()
    }
}

fn init_from_env() -> RuntimeConfig {
    parse_env_config_with(|k| std::env::var(k).ok())
}

static STORE: OnceLock<AtomicRuntimeStore> = OnceLock::new();

#[inline]
fn store() -> &'static AtomicRuntimeStore {
    STORE.get_or_init(|| AtomicRuntimeStore::from_config(init_from_env()))
}

/// Snapshot the currently active global [`RuntimeConfig`].
pub fn snapshot() -> RuntimeConfig {
    store().snapshot()
}

/// Validate and apply a complete [`RuntimeConfig`], returning change flags.
pub fn set_runtime_config(cfg: RuntimeConfig) -> Result<RuntimeConfigUpdate> {
    cfg.validate()?;
    let s = store();
    let previous = s.snapshot();
    s.store(cfg);
    Ok(RuntimeConfigUpdate {
        previous,
        current: cfg,
        cache_limits_changed: previous.cache_limits_differ(&cfg),
        plan_tolerances_changed: previous.plan_tolerances_differ(&cfg),
    })
}

/// Restore all runtime configuration knobs to their calibrated defaults.
pub fn reset_runtime_config() -> RuntimeConfigUpdate {
    let s = store();
    let previous = s.snapshot();
    let current = RuntimeConfig::default();
    s.store(current);
    RuntimeConfigUpdate {
        previous,
        current,
        cache_limits_changed: previous.cache_limits_differ(&current),
        plan_tolerances_changed: previous.plan_tolerances_differ(&current),
    }
}

macro_rules! usize_getter {
    ($fn_name:ident, $field:ident) => {
        #[inline]
        pub fn $fn_name() -> usize {
            store().$field.load(Ordering::Relaxed).max(1)
        }
    };
}

macro_rules! raw_usize_getter {
    ($fn_name:ident, $field:ident) => {
        #[inline]
        pub fn $fn_name() -> usize {
            store().$field.load(Ordering::Relaxed)
        }
    };
}

macro_rules! f64_getter {
    ($fn_name:ident, $bits_field:ident) => {
        #[inline]
        pub fn $fn_name() -> f64 {
            f64::from_bits(store().$bits_field.load(Ordering::Relaxed))
        }
    };
}

usize_getter!(spectral_plan_cache_size, spectral_plan_cache_size);
usize_getter!(lam_plan_cache_size, lam_plan_cache_size);
usize_getter!(healpix_spectral_cache_size, healpix_spectral_cache_size);
usize_getter!(stretched_filter_cache_size, stretched_filter_cache_size);
usize_getter!(horizontal_plan_cache_size, horizontal_plan_cache_size);
usize_getter!(fe_plan_cache_size, fe_plan_cache_size);
usize_getter!(nabla_plan_cache_size, nabla_plan_cache_size);
usize_getter!(healpix_coord_cache_size, healpix_coord_cache_size);
usize_getter!(thread_pool_cache_size, thread_pool_cache_size);
usize_getter!(spectral_cache_max_bytes, spectral_cache_max_bytes);
usize_getter!(horizontal_cache_max_bytes, horizontal_cache_max_bytes);

usize_getter!(fourier_scratch_bytes, fourier_scratch_bytes);
usize_getter!(max_fields_per_chunk, max_fields_per_chunk);
raw_usize_getter!(schmidt_tier3_max_trunc, schmidt_tier3_max_trunc);

usize_getter!(vertical_tile_cols, vertical_tile_cols);
usize_getter!(stream_tile_cols, stream_tile_cols);
usize_getter!(rh_tile_cols, rh_tile_cols);
usize_getter!(strided_tile_cols, strided_tile_cols);
usize_getter!(apache_strided_tile_cols, apache_strided_tile_cols);
usize_getter!(weather_sub_tile_cols, weather_sub_tile_cols);
usize_getter!(gust_chunk_size, gust_chunk_size);
usize_getter!(ftinv_lat_tile, ftinv_lat_tile);
usize_getter!(legendre_setup_lat_tile, legendre_setup_lat_tile);
usize_getter!(schmidt_point_tile, schmidt_point_tile);
usize_getter!(lam_row_tile, lam_row_tile);
usize_getter!(horizontal_target_tile_size, horizontal_target_tile_size);
usize_getter!(fe_target_tile_size, fe_target_tile_size);
usize_getter!(fe_build_tile_size, fe_build_tile_size);
usize_getter!(voronoi_target_tile_size, voronoi_target_tile_size);
usize_getter!(nabla_tile_size, nabla_tile_size);
usize_getter!(gridbox_target_tile_size, gridbox_target_tile_size);
usize_getter!(fct_l1_subtile, fct_l1_subtile);
usize_getter!(vector_tile_size, vector_tile_size);
usize_getter!(cgrid_tile_pts, cgrid_tile_pts);

f64_getter!(cape_t_min, cape_t_min_bits);
f64_getter!(cape_t_max, cape_t_max_bits);
f64_getter!(cape_q_min, cape_q_min_bits);
f64_getter!(cape_q_max, cape_q_max_bits);
f64_getter!(cape_min_deriv, cape_min_deriv_bits);
f64_getter!(saturation_q_max, saturation_q_max_bits);
f64_getter!(top_pressure_pa, top_pressure_pa_bits);
f64_getter!(fe_epsilon, fe_epsilon_bits);
usize_getter!(fe_max_epsilon_attempts, fe_max_epsilon_attempts);
usize_getter!(fe_quad_newton_max_iters, fe_quad_newton_max_iters);
f64_getter!(mir_351_tol_rad, mir_351_tol_rad_bits);
usize_getter!(conservative_max_iters, conservative_max_iters);
f64_getter!(schmidt_pole_tol_deg, schmidt_pole_tol_deg_bits);
f64_getter!(schmidt_pole_cos_tol, schmidt_pole_cos_tol_bits);
f64_getter!(nabla_pole_tol_rad, nabla_pole_tol_rad_bits);
f64_getter!(area_lat_tol, area_lat_tol_bits);
f64_getter!(area_lon_tol, area_lon_tol_bits);
f64_getter!(area_seam_tol, area_seam_tol_bits);
f64_getter!(knn_distance_tolerance_m, knn_distance_tolerance_m_bits);
f64_getter!(weno_eps, weno_eps_bits);
f64_getter!(
    healpix_polar_zero_trim_eps,
    healpix_polar_zero_trim_eps_bits
);
f64_getter!(unit_stretch_tol, unit_stretch_tol_bits);
f64_getter!(weight_prune_epsilon, weight_prune_epsilon_bits);

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn runtime_config_validation_and_env_parsing() {
        let mut cfg = RuntimeConfig::default();
        assert!(cfg.validate().is_ok());

        cfg.spectral_plan_cache_size = 0;
        assert!(cfg.validate().is_err());

        let mut cfg2 = RuntimeConfig::default();
        cfg2.schmidt_tier3_max_trunc = 0; // explicit 0 allowed to disable Tier-3 destretch
        assert!(cfg2.validate().is_ok());

        cfg2.cape_t_min = 450.0;
        assert!(cfg2.validate().is_err());

        cfg2 = RuntimeConfig::default();
        cfg2.saturation_q_max = 1.5;
        assert!(cfg2.validate().is_err());

        cfg2 = RuntimeConfig::default();
        cfg2.top_pressure_pa = 0.0;
        assert!(cfg2.validate().is_err());

        // Env parser test (isolated map, no global store mutation).
        let env: HashMap<&str, &str> = HashMap::from([
            ("FULLPOS_SPECTRAL_PLAN_CACHE_SIZE", "6"),
            ("FULLPOS_FOURIER_SCRATCH_BYTES", "256 MiB"),
            ("FULLPOS_SCHMIDT_TIER3_MAX_TRUNC", "0"),
            ("FULLPOS_WENO_EPS", "1e-8"),
        ]);
        let parsed = parse_env_config_with(|k| env.get(k).map(|v| (*v).to_string()));
        assert_eq!(parsed.spectral_plan_cache_size, 6);
        assert_eq!(parsed.fourier_scratch_bytes, 256 * 1024 * 1024);
        assert_eq!(parsed.schmidt_tier3_max_trunc, 0);
        assert_eq!(parsed.weno_eps, 1.0e-8);

        let split_env: HashMap<&str, &str> = HashMap::from([("FULLPOS_MAX_CACHE_BYTES", "1GiB")]);
        let parsed_split = parse_env_config_with(|k| split_env.get(k).map(|v| (*v).to_string()));
        assert_eq!(parsed_split.spectral_cache_max_bytes, 512 * 1024 * 1024);
        assert_eq!(parsed_split.horizontal_cache_max_bytes, 512 * 1024 * 1024);

        let explicit_env: HashMap<&str, &str> = HashMap::from([
            ("FULLPOS_MAX_CACHE_BYTES", "1GiB"),
            ("FULLPOS_SPECTRAL_CACHE_MAX_BYTES", "256MiB"),
        ]);
        let parsed_explicit =
            parse_env_config_with(|k| explicit_env.get(k).map(|v| (*v).to_string()));
        assert_eq!(parsed_explicit.spectral_cache_max_bytes, 256 * 1024 * 1024);
        assert_eq!(
            parsed_explicit.horizontal_cache_max_bytes,
            512 * 1024 * 1024
        );
    }

    #[test]
    fn runtime_config_update_and_reset_roundtrip() {
        struct ResetGuard;
        impl Drop for ResetGuard {
            fn drop(&mut self) {
                let _ = reset_runtime_config();
            }
        }
        let _guard = ResetGuard;
        let orig = snapshot();

        let mut custom = orig;
        custom.horizontal_plan_cache_size = 12;
        custom.fe_epsilon = 1.0e-12;
        custom.vertical_tile_cols = 128;

        let upd = set_runtime_config(custom).unwrap();
        assert!(upd.cache_limits_changed);
        assert!(upd.plan_tolerances_changed);
        assert_eq!(horizontal_plan_cache_size(), 12);
        assert_eq!(fe_epsilon(), 1.0e-12);
        assert_eq!(vertical_tile_cols(), 128);

        let rst = reset_runtime_config();
        assert!(rst.cache_limits_changed);
        assert!(rst.plan_tolerances_changed);
        assert_eq!(horizontal_plan_cache_size(), 8);
        assert_eq!(fe_epsilon(), 1.0e-15);
        assert_eq!(vertical_tile_cols(), 256);
    }
}
