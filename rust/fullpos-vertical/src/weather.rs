//! Pure-Rust ECMWF OpenIFS CY49R1 weather diagnostic kernels:
//! - [`diagnose_freezing_level_hybrid`], [`diagnose_freezing_level_pressure`]:
//!   `FPZ0` 0°C isotherm / freezing level height (`m`) and pressure (`Pa`) with
//!   `"highest"`, `"lowest"`, and `"surface_zero"` multi-inversion modes.
//! - [`diagnose_wind_gust`]: `FPGUST` / `FG10` operational 10 m turbulent + stability +
//!   Bechtold–Bidlot deep-convective downdraft wind gust (`max_gust >= |u10|`).
//! - [`diagnose_precipitation_type_hybrid`], [`diagnose_precipitation_type_pressure`]:
//!   `PTYPE` thermodynamic / wet-bulb column classification into WMO code-table 4.201
//!   (`0=dry`, `1=rain`, `3=freezing_rain`, `5=snow`, `6=wet_snow`, `7=sleet`, `8=ice_pellets`).
//! - [`diagnose_cloud_base_hybrid`], [`diagnose_cloud_base_pressure`]:
//!   3D cloud-fraction base (`>= 0.01`) and BKN ceiling (`> 0.5` / 4 octas) heights
//!   with optional LCL thermodynamic fallback.
//!
//! All column kernels execute in 256-column cache-resident tiles
//! (`VERTICAL_TILE_COLS = 256`), reuse per-worker thread-local scratch via Rayon
//! `try_for_each_init` (zero per-tile or full-grid scratch allocations), support
//! native `f32`/`f64`, and handle arbitrary `(n_outer, nlev, n_inner)` strided layouts.

use fullpos_core::{FullposError, FullposFloat, Result};
use rayon::prelude::*;

use crate::constants::{
    resolve_custom_thermo, use_default_thermo, DefaultThermo, ThermoConstSource,
    ThermodynamicConstants,
};
use crate::fast_math::{fast_exp_f64, fast_foew_and_fodlew_f64_with_tc, fast_ln_f64, foqs_with_tc};
use crate::hydrostatic::{gprcp_point_with, validate_hybrid_ab, HybridTopPrefix};
use crate::ocean::{StridedLayout, SurfaceLayout};
use crate::pp_chain::{ppsta_t_fast_with_tc, should_parallelize};
use crate::stream_state::eval_gphpre_layer_fast;

/// Multi-inversion crossing mode for OpenIFS `FPZ0` freezing-level diagnosis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FreezingCrossingMode {
    /// Highest (top-most) freezing crossing in the column (OpenIFS default).
    Highest,
    /// Lowest (bottom-most) freezing crossing above the surface.
    Lowest,
    /// Return surface elevation/pressure immediately whenever lowest level <= `target_temp`,
    /// otherwise return the lowest crossing upward from the surface.
    SurfaceZero,
}

/// Handling of columns that are sub-freezing everywhere (`max(T) < target_temp`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubfreezingMode {
    /// Return `NaN` when the column has no crossing and is sub-freezing everywhere.
    Nan,
    /// Clamp to surface elevation and surface pressure (`0 m AGL`).
    Surface,
}

/// Output buffers for OpenIFS `FPZ0` freezing-level diagnosis.
#[derive(Debug, Clone)]
pub struct FreezingLevelResult<T> {
    /// Freezing-level height above sea level [m] (`z_sfc + height_above_orography`).
    pub height: Vec<T>,
    /// Freezing-level height above surface/orography [m].
    pub height_above_orography: Vec<T>,
    /// Freezing-level pressure [Pa].
    pub pressure: Vec<T>,
}

/// Output buffers for cloud base and BKN ceiling diagnosis.
#[derive(Debug, Clone)]
pub struct CloudBaseResult<T> {
    /// Cloud base height above sea level [m] (`NaN` where clear sky unless LCL fallback).
    pub cloud_base: Vec<T>,
    /// Broken-sky (BKN, > 4 octas) ceiling height above sea level [m] (`NaN` where absent).
    pub ceiling: Vec<T>,
    /// Cloud base height above surface/orography [m].
    pub cloud_base_above_orography: Vec<T>,
    /// Broken-sky ceiling height above surface/orography [m].
    pub ceiling_above_orography: Vec<T>,
    /// Cloud base pressure [Pa] when pressure levels or hybrid coordinates are supplied.
    pub cloud_base_pressure: Option<Vec<T>>,
    /// Broken-sky ceiling pressure [Pa] when pressure levels or hybrid coordinates are supplied.
    pub ceiling_pressure: Option<Vec<T>>,
}

// ===========================================================================
// Strided / Surface Layout & Fast Math Helpers
// ===========================================================================

/// Detect whether a pressure column is bottom-to-top (`p_first > p_last`), ignoring leading/trailing `NaN`s.
#[inline]
fn detect_reversed_descending_pressure(p_col: &[f64]) -> bool {
    let mut first = None;
    let mut last = None;
    for &v in p_col {
        if v.is_finite() && v > 0.0 {
            if first.is_none() {
                first = Some(v);
            }
            last = Some(v);
        }
    }
    matches!((first, last), (Some(a), Some(b)) if a > b)
}

/// Detect whether a height column is bottom-to-top (`h_first < h_last`), ignoring leading/trailing `NaN`s.
#[inline]
fn detect_reversed_ascending_height(h_col: &[f64]) -> bool {
    let mut first = None;
    let mut last = None;
    for &v in h_col {
        if v.is_finite() {
            if first.is_none() {
                first = Some(v);
            }
            last = Some(v);
        }
    }
    matches!((first, last), (Some(a), Some(b)) if a < b)
}

#[inline]
fn alloc_subtile_vec<T: Copy>(cap: usize, fill: T) -> Vec<T> {
    if cap > 0 {
        vec![fill; cap]
    } else {
        Vec::new()
    }
}

/// Reusable per-worker scratch buffers allocated once per Rayon thread via `try_for_each_init`.
struct WeatherTileScratch {
    t_tile: Vec<f64>,
    p_tile: Vec<f64>,
    q_tile: Vec<f64>,
    h_tile: Vec<f64>,
    cc_tile: Vec<f64>,
    z_buf: Vec<f64>,
    wet_mask: Vec<bool>,
    kb_arr: Vec<i32>,
    k_base_arr: Vec<i32>,
    k_ceil_arr: Vec<i32>,
    cc_base_val: Vec<f64>,
    cc_ceil_val: Vec<f64>,
}

impl WeatherTileScratch {
    fn new_pressure_fz(nlev: usize, has_gh: bool, has_q: bool, sub_tile: usize) -> Self {
        Self {
            t_tile: vec![0.0; sub_tile * nlev],
            p_tile: vec![0.0; sub_tile * nlev],
            q_tile: if has_q {
                vec![0.0; sub_tile * nlev]
            } else {
                Vec::new()
            },
            h_tile: if has_gh {
                vec![0.0; sub_tile * nlev]
            } else {
                Vec::new()
            },
            cc_tile: Vec::new(),
            z_buf: vec![0.0; nlev],
            wet_mask: Vec::new(),
            kb_arr: Vec::new(),
            k_base_arr: Vec::new(),
            k_ceil_arr: Vec::new(),
            cc_base_val: Vec::new(),
            cc_ceil_val: Vec::new(),
        }
    }

    fn new_hybrid_ptype(nlev: usize, sub_tile: usize) -> Self {
        Self {
            t_tile: vec![0.0; sub_tile * nlev],
            p_tile: Vec::new(),
            q_tile: Vec::new(),
            h_tile: Vec::new(),
            cc_tile: Vec::new(),
            z_buf: Vec::new(),
            wet_mask: alloc_subtile_vec(sub_tile, true),
            kb_arr: Vec::new(),
            k_base_arr: Vec::new(),
            k_ceil_arr: Vec::new(),
            cc_base_val: Vec::new(),
            cc_ceil_val: Vec::new(),
        }
    }

    fn new_pressure_ptype(nlev: usize, sub_tile: usize) -> Self {
        Self {
            t_tile: vec![0.0; sub_tile * nlev],
            p_tile: vec![0.0; sub_tile * nlev],
            q_tile: Vec::new(),
            h_tile: Vec::new(),
            cc_tile: Vec::new(),
            z_buf: Vec::new(),
            wet_mask: alloc_subtile_vec(sub_tile, true),
            kb_arr: Vec::new(),
            k_base_arr: Vec::new(),
            k_ceil_arr: Vec::new(),
            cc_base_val: Vec::new(),
            cc_ceil_val: Vec::new(),
        }
    }

    fn new_hybrid_cloud(sub_tile: usize) -> Self {
        Self {
            t_tile: Vec::new(),
            p_tile: Vec::new(),
            q_tile: Vec::new(),
            h_tile: Vec::new(),
            cc_tile: Vec::new(),
            z_buf: Vec::new(),
            wet_mask: Vec::new(),
            kb_arr: alloc_subtile_vec(sub_tile, -1),
            k_base_arr: alloc_subtile_vec(sub_tile, -1),
            k_ceil_arr: alloc_subtile_vec(sub_tile, -1),
            cc_base_val: alloc_subtile_vec(sub_tile, f64::NAN),
            cc_ceil_val: alloc_subtile_vec(sub_tile, f64::NAN),
        }
    }

    fn new_pressure_cloud(
        nlev: usize,
        has_p: bool,
        has_h: bool,
        has_t: bool,
        has_q: bool,
        sub_tile: usize,
    ) -> Self {
        Self {
            t_tile: if has_t {
                vec![0.0; sub_tile * nlev]
            } else {
                Vec::new()
            },
            p_tile: if has_p {
                vec![0.0; sub_tile * nlev]
            } else {
                Vec::new()
            },
            q_tile: if has_q {
                vec![0.0; sub_tile * nlev]
            } else {
                Vec::new()
            },
            h_tile: if has_h {
                vec![0.0; sub_tile * nlev]
            } else {
                Vec::new()
            },
            cc_tile: vec![0.0; sub_tile * nlev],
            z_buf: vec![0.0; nlev],
            wet_mask: Vec::new(),
            kb_arr: Vec::new(),
            k_base_arr: Vec::new(),
            k_ceil_arr: Vec::new(),
            cc_base_val: Vec::new(),
            cc_ceil_val: Vec::new(),
        }
    }
}

/// Process column-tiled sub-chunks across `(n_outer, n_inner)` with `tile_len <= sub_tile`.
#[inline]
fn tile_bounds(
    global_start: usize,
    chunk_len: usize,
    n_inner: usize,
    sub_tile: usize,
) -> (usize, usize, usize) {
    let outer = global_start / n_inner;
    let col_start = global_start % n_inner;
    let same_outer_rem = n_inner - col_start;
    let tile_len = chunk_len.min(same_outer_rem).min(sub_tile);
    (outer, col_start, tile_len)
}

#[inline]
fn write_nan_freezing<T: FullposFloat>(h: &mut [T], h_agl: &mut [T], p: &mut [T], idx: usize) {
    let nan = T::from_f64(f64::NAN);
    h[idx] = nan;
    h_agl[idx] = nan;
    p[idx] = nan;
}

/// Compute single hybrid layer `(presf_k, lnpr_k, alph_k)` reusing `HybridTopPrefix` when `k < prefix.n_pure_p`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn hybrid_layer_hydrostatic(
    k: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: f64,
    p_bot: f64,
    has_zero_top: bool,
    top_pressure: f64,
    prefix: &HybridTopPrefix,
) -> Result<(f64, f64, f64, f64)> {
    if k < prefix.n_pure_p {
        return Ok((
            prefix.presh[k],
            prefix.presf[k],
            prefix.lnpr[k],
            prefix.alph[k],
        ));
    }
    let p_top = ak[k] + bk[k] * ps;
    if p_bot <= 0.0 {
        return Err(FullposError::NumericalError(format!(
            "gphpre: non-positive half-level pressure at level {}: {p_bot}",
            k + 1
        )));
    }
    let dp = p_bot - p_top;
    if dp == 0.0 {
        return Err(FullposError::NumericalError(format!(
            "gphpre: zero pressure thickness at layer {k}"
        )));
    }
    if !(k == 0 && has_zero_top) && p_top <= 0.0 {
        return Err(FullposError::NumericalError(format!(
            "gphpre: non-positive half-level pressure at level {k}: {p_top}"
        )));
    }
    let (lnpr_k, alph_k) = eval_gphpre_layer_fast(p_top, p_bot, k == 0, has_zero_top, top_pressure);
    let pf_k = if k + 1 == nlev {
        0.5 * (p_top + ps)
    } else {
        0.5 * (p_top + p_bot)
    };
    Ok((p_top, pf_k, lnpr_k, alph_k))
}

// ===========================================================================
// 1. OpenIFS `FPZ0` — 0°C Isotherm / Freezing Level Height & Pressure
// ===========================================================================

/// Single-pass scan finding crossing bracket `[k, k+1]` and valid span `(k_top, k_bot)` from temperature alone.
#[inline]
fn find_freezing_bracket_t(
    t: &[f64],
    target_temp: f64,
    crossing_mode: FreezingCrossingMode,
) -> Option<(usize, usize, Option<usize>)> {
    let mut first_valid: Option<usize> = None;
    let mut last_valid: Option<usize> = None;
    let mut first_up: Option<usize> = None;
    let mut first_any: Option<usize> = None;
    let mut last_any: Option<usize> = None;
    let mut prev_t = f64::NAN;
    let mut prev_valid = false;

    for (k, &tv) in t.iter().enumerate() {
        if !tv.is_finite() {
            continue;
        }
        if first_valid.is_none() {
            first_valid = Some(k);
        } else if last_valid != Some(k - 1) {
            return None;
        }
        if prev_valid {
            if first_up.is_none() && prev_t <= target_temp && tv >= target_temp {
                first_up = Some(k - 1);
            }
            if (prev_t - target_temp) * (tv - target_temp) <= 0.0 {
                if first_any.is_none() {
                    first_any = Some(k - 1);
                }
                last_any = Some(k - 1);
            }
        }
        last_valid = Some(k);
        prev_t = tv;
        prev_valid = true;
    }

    let (k_top, k_bot) = match (first_valid, last_valid) {
        (Some(a), Some(b)) if b > a => (a, b),
        _ => return None,
    };

    if crossing_mode == FreezingCrossingMode::SurfaceZero && t[k_bot] <= target_temp {
        return Some((k_top, k_bot, None));
    }

    let bracket = match crossing_mode {
        FreezingCrossingMode::Highest => first_up.or(first_any),
        FreezingCrossingMode::Lowest | FreezingCrossingMode::SurfaceZero => last_any,
    };
    Some((k_top, k_bot, bracket))
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn interpolate_freezing_bracket(
    t0: f64,
    t1: f64,
    p0: f64,
    p1: f64,
    z0: f64,
    z1: f64,
    z_sfc: f64,
    target_temp: f64,
) -> (f64, f64, f64) {
    let dt = t1 - t0;
    let w = if dt.abs() <= 1.0e-12 {
        0.5
    } else {
        ((target_temp - t0) / dt).clamp(0.0, 1.0)
    };
    let ln_p0 = fast_ln_f64(p0);
    let ln_p1 = fast_ln_f64(p1);
    let p_iso = fast_exp_f64(ln_p0 + w * (ln_p1 - ln_p0));
    let z_iso = z0 + w * (z1 - z0);
    (z_iso, z_iso - z_sfc, p_iso)
}

/// Diagnose OpenIFS `FPZ0` 0°C (or `target_temp`) isotherm height (`m`) and pressure (`Pa`) on hybrid model levels.
///
/// Reconstructs half/full pressures and bottom-up `GPGEO` geopotential per 256-column tile
/// (sub-tiled to 64 columns for L2 residency) with zero 3D intermediate arrays, handling
/// multi-inversion profiles via `crossing_mode` and sub-freezing columns via `subfreezing_mode`.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_freezing_level_hybrid<T: FullposFloat>(
    temperature: StridedLayout<'_, T>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    ak: &[f64],
    bk: &[f64],
    surface_pressure: SurfaceLayout<'_, T>,
    z_sfc: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    target_temp: f64,
    crossing_mode: FreezingCrossingMode,
    subfreezing_mode: SubfreezingMode,
) -> Result<FreezingLevelResult<T>> {
    diagnose_freezing_level_hybrid_with_constants(
        temperature,
        specific_humidity,
        ak,
        bk,
        surface_pressure,
        z_sfc,
        n_outer,
        nlev,
        n_inner,
        target_temp,
        crossing_mode,
        subfreezing_mode,
        &ThermodynamicConstants::default(),
    )
}

/// Diagnose OpenIFS `FPZ0` isotherm height and pressure on hybrid levels with custom
/// [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_freezing_level_hybrid_with_constants<T: FullposFloat>(
    temperature: StridedLayout<'_, T>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    ak: &[f64],
    bk: &[f64],
    surface_pressure: SurfaceLayout<'_, T>,
    z_sfc: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    target_temp: f64,
    crossing_mode: FreezingCrossingMode,
    subfreezing_mode: SubfreezingMode,
    constants: &ThermodynamicConstants,
) -> Result<FreezingLevelResult<T>> {
    if use_default_thermo(Some(constants)) {
        diagnose_freezing_level_hybrid_impl(
            temperature,
            specific_humidity,
            ak,
            bk,
            surface_pressure,
            z_sfc,
            n_outer,
            nlev,
            n_inner,
            target_temp,
            crossing_mode,
            subfreezing_mode,
            DefaultThermo,
        )
    } else {
        diagnose_freezing_level_hybrid_impl(
            temperature,
            specific_humidity,
            ak,
            bk,
            surface_pressure,
            z_sfc,
            n_outer,
            nlev,
            n_inner,
            target_temp,
            crossing_mode,
            subfreezing_mode,
            constants.into_effective_custom()?,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn diagnose_freezing_level_hybrid_impl<T: FullposFloat, C: ThermoConstSource>(
    temperature: StridedLayout<'_, T>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    ak: &[f64],
    bk: &[f64],
    surface_pressure: SurfaceLayout<'_, T>,
    z_sfc: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    target_temp: f64,
    crossing_mode: FreezingCrossingMode,
    subfreezing_mode: SubfreezingMode,
    thermo: C,
) -> Result<FreezingLevelResult<T>> {
    if n_outer == 0 || nlev < 2 || n_inner == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "diagnose_freezing_level_hybrid requires n_outer >= 1, nlev >= 2, n_inner >= 1; got ({n_outer}, {nlev}, {n_inner})"
        )));
    }
    if !target_temp.is_finite() || target_temp <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "target_temp must be positive and finite [K], got {target_temp}"
        )));
    }
    let ab_nlev = validate_hybrid_ab(ak, bk, 2)?;
    if ab_nlev != nlev {
        return Err(FullposError::dim_mismatch(
            format!("ak/bk length {}", nlev + 1),
            ak.len().to_string(),
        ));
    }
    temperature.validate(n_outer, nlev, n_inner, "temperature")?;
    if let Some(ref q) = specific_humidity {
        q.validate(n_outer, nlev, n_inner, "specific_humidity")?;
    }
    surface_pressure.validate(n_outer, n_inner, "surface_pressure")?;
    if let Some(ref zs) = z_sfc {
        zs.validate(n_outer, n_inner, "z_sfc")?;
    }

    let mut vdelb = vec![0.0_f64; nlev];
    let mut vc = vec![0.0_f64; nlev];
    for k in 0..nlev {
        vdelb[k] = bk[k + 1] - bk[k];
        vc[k] = ak[k + 1] * bk[k] - ak[k] * bk[k + 1];
    }
    let top_pressure = thermo.top_pressure();
    let has_zero_top = match surface_pressure {
        SurfaceLayout::Spatial1D(s) | SurfaceLayout::Full2D(s) => s
            .iter()
            .any(|&v| ak[0] + bk[0] * v.to_f64() <= top_pressure),
    };
    let prefix =
        HybridTopPrefix::build_gphpre(ak, bk, &vdelb, &vc, has_zero_top, top_pressure, true)?;

    let total_cols = n_outer * n_inner;
    let mut out_h = vec![T::ZERO; total_cols];
    let mut out_h_agl = vec![T::ZERO; total_cols];
    let mut out_p = vec![T::ZERO; total_cols];
    let rg = thermo.g();
    let inv_rg = 1.0 / rg;
    let sub_tile = fullpos_core::runtime_config::weather_sub_tile_cols();

    struct FreezingHybridScratch {
        first_valid: Vec<i32>,
        last_valid: Vec<i32>,
        gap: Vec<bool>,
        first_up: Vec<i32>,
        first_any: Vec<i32>,
        last_any: Vec<i32>,
        prev_t: Vec<f64>,
    }

    impl FreezingHybridScratch {
        fn new(sub_tile: usize) -> Self {
            Self {
                first_valid: vec![-1; sub_tile],
                last_valid: vec![-1; sub_tile],
                gap: vec![false; sub_tile],
                first_up: vec![-1; sub_tile],
                first_any: vec![-1; sub_tile],
                last_any: vec![-1; sub_tile],
                prev_t: vec![f64::NAN; sub_tile],
            }
        }
    }

    let run_chunk = |global_start: usize,
                     h_chunk: &mut [T],
                     agl_chunk: &mut [T],
                     p_chunk: &mut [T],
                     sc: &mut FreezingHybridScratch|
     -> Result<()> {
        let mut offset = 0;
        while offset < h_chunk.len() {
            let (outer, col_start, tile_len) = tile_bounds(
                global_start + offset,
                h_chunk.len() - offset,
                n_inner,
                sub_tile,
            );

            let first_valid = &mut sc.first_valid[..tile_len];
            let last_valid = &mut sc.last_valid[..tile_len];
            let gap = &mut sc.gap[..tile_len];
            let first_up = &mut sc.first_up[..tile_len];
            let first_any = &mut sc.first_any[..tile_len];
            let last_any = &mut sc.last_any[..tile_len];
            let prev_t = &mut sc.prev_t[..tile_len];
            first_valid.fill(-1);
            last_valid.fill(-1);
            gap.fill(false);
            first_up.fill(-1);
            first_any.fill(-1);
            last_any.fill(-1);
            prev_t.fill(f64::NAN);

            for k in 0..nlev {
                let k_i = k as i32;
                match temperature {
                    StridedLayout::Uniform1D(s) => {
                        let tv = s[k].to_f64();
                        if tv.is_finite() {
                            if first_valid[0] < 0 {
                                first_valid[0] = k_i;
                            } else if last_valid[0] != k_i - 1 {
                                gap[0] = true;
                            }
                            if last_valid[0] >= 0 {
                                let p = prev_t[0];
                                if first_up[0] < 0 && p <= target_temp && tv >= target_temp {
                                    first_up[0] = k_i - 1;
                                }
                                if (p - target_temp) * (tv - target_temp) <= 0.0 {
                                    if first_any[0] < 0 {
                                        first_any[0] = k_i - 1;
                                    }
                                    last_any[0] = k_i - 1;
                                }
                            }
                            last_valid[0] = k_i;
                            prev_t[0] = tv;
                        }
                    }
                    StridedLayout::Spatial2D(s) => {
                        if n_inner == 1 {
                            let tv = s[k].to_f64();
                            if tv.is_finite() {
                                if first_valid[0] < 0 {
                                    first_valid[0] = k_i;
                                } else if last_valid[0] != k_i - 1 {
                                    gap[0] = true;
                                }
                                if last_valid[0] >= 0 {
                                    let p = prev_t[0];
                                    if first_up[0] < 0 && p <= target_temp && tv >= target_temp {
                                        first_up[0] = k_i - 1;
                                    }
                                    if (p - target_temp) * (tv - target_temp) <= 0.0 {
                                        if first_any[0] < 0 {
                                            first_any[0] = k_i - 1;
                                        }
                                        last_any[0] = k_i - 1;
                                    }
                                }
                                last_valid[0] = k_i;
                                prev_t[0] = tv;
                            }
                        } else {
                            let src =
                                &s[k * n_inner + col_start..k * n_inner + col_start + tile_len];
                            for (local_j, raw) in src.iter().enumerate() {
                                let tv = raw.to_f64();
                                if !tv.is_finite() {
                                    continue;
                                }
                                if first_valid[local_j] < 0 {
                                    first_valid[local_j] = k_i;
                                } else if last_valid[local_j] != k_i - 1 {
                                    gap[local_j] = true;
                                }
                                if last_valid[local_j] >= 0 {
                                    let p = prev_t[local_j];
                                    if first_up[local_j] < 0
                                        && p <= target_temp
                                        && tv >= target_temp
                                    {
                                        first_up[local_j] = k_i - 1;
                                    }
                                    if (p - target_temp) * (tv - target_temp) <= 0.0 {
                                        if first_any[local_j] < 0 {
                                            first_any[local_j] = k_i - 1;
                                        }
                                        last_any[local_j] = k_i - 1;
                                    }
                                }
                                last_valid[local_j] = k_i;
                                prev_t[local_j] = tv;
                            }
                        }
                    }
                    StridedLayout::Full3D(s) => {
                        let outer_base = outer * nlev * n_inner;
                        if n_inner == 1 {
                            let tv = s[outer_base + k].to_f64();
                            if tv.is_finite() {
                                if first_valid[0] < 0 {
                                    first_valid[0] = k_i;
                                } else if last_valid[0] != k_i - 1 {
                                    gap[0] = true;
                                }
                                if last_valid[0] >= 0 {
                                    let p = prev_t[0];
                                    if first_up[0] < 0 && p <= target_temp && tv >= target_temp {
                                        first_up[0] = k_i - 1;
                                    }
                                    if (p - target_temp) * (tv - target_temp) <= 0.0 {
                                        if first_any[0] < 0 {
                                            first_any[0] = k_i - 1;
                                        }
                                        last_any[0] = k_i - 1;
                                    }
                                }
                                last_valid[0] = k_i;
                                prev_t[0] = tv;
                            }
                        } else {
                            let src = &s[outer_base + k * n_inner + col_start
                                ..outer_base + k * n_inner + col_start + tile_len];
                            for (local_j, raw) in src.iter().enumerate() {
                                let tv = raw.to_f64();
                                if !tv.is_finite() {
                                    continue;
                                }
                                if first_valid[local_j] < 0 {
                                    first_valid[local_j] = k_i;
                                } else if last_valid[local_j] != k_i - 1 {
                                    gap[local_j] = true;
                                }
                                if last_valid[local_j] >= 0 {
                                    let p = prev_t[local_j];
                                    if first_up[local_j] < 0
                                        && p <= target_temp
                                        && tv >= target_temp
                                    {
                                        first_up[local_j] = k_i - 1;
                                    }
                                    if (p - target_temp) * (tv - target_temp) <= 0.0 {
                                        if first_any[local_j] < 0 {
                                            first_any[local_j] = k_i - 1;
                                        }
                                        last_any[local_j] = k_i - 1;
                                    }
                                }
                                last_valid[local_j] = k_i;
                                prev_t[local_j] = tv;
                            }
                        }
                    }
                }
            }

            for local_j in 0..tile_len {
                let col = col_start + local_j;
                let idx = offset + local_j;
                let ps_val = surface_pressure.get_f64(outer, col, n_inner);
                let zs_val = z_sfc
                    .as_ref()
                    .map_or(0.0, |zs| zs.get_f64(outer, col, n_inner));

                if !ps_val.is_finite()
                    || ps_val <= 0.0
                    || !zs_val.is_finite()
                    || gap[local_j]
                    || first_valid[local_j] < 0
                    || last_valid[local_j] <= first_valid[local_j]
                {
                    write_nan_freezing(h_chunk, agl_chunk, p_chunk, idx);
                    continue;
                }

                let t_bot = prev_t[local_j];
                if crossing_mode == FreezingCrossingMode::SurfaceZero && t_bot <= target_temp {
                    h_chunk[idx] = T::from_f64(zs_val);
                    agl_chunk[idx] = T::ZERO;
                    p_chunk[idx] = T::from_f64(ps_val);
                    continue;
                }

                let bracket = match crossing_mode {
                    FreezingCrossingMode::Highest => {
                        if first_up[local_j] >= 0 {
                            Some(first_up[local_j] as usize)
                        } else if first_any[local_j] >= 0 {
                            Some(first_any[local_j] as usize)
                        } else {
                            None
                        }
                    }
                    FreezingCrossingMode::Lowest | FreezingCrossingMode::SurfaceZero => {
                        if last_any[local_j] >= 0 {
                            Some(last_any[local_j] as usize)
                        } else {
                            None
                        }
                    }
                };

                let Some(k_iso) = bracket else {
                    if t_bot < target_temp && subfreezing_mode == SubfreezingMode::Surface {
                        h_chunk[idx] = T::from_f64(zs_val);
                        agl_chunk[idx] = T::ZERO;
                        p_chunk[idx] = T::from_f64(ps_val);
                    } else {
                        write_nan_freezing(h_chunk, agl_chunk, p_chunk, idx);
                    }
                    continue;
                };

                // Integrate GPHPRE + GPGEO bottom-up ONLY from nlev-1 down to k_iso
                let mut phi_h_bot = zs_val * rg;
                let mut p_bot = ps_val;
                let mut z_lo = 0.0_f64;
                let mut z_hi = 0.0_f64;
                let mut p_lo = 0.0_f64;
                let mut p_hi = 0.0_f64;
                let mut t_lo = 0.0_f64;
                let mut t_hi = 0.0_f64;

                for k in (k_iso..nlev).rev() {
                    let (p_top, pf_k, lnpr_k, alph_k) = hybrid_layer_hydrostatic(
                        k,
                        nlev,
                        ak,
                        bk,
                        ps_val,
                        p_bot,
                        has_zero_top,
                        top_pressure,
                        &prefix,
                    )?;
                    let t_k = temperature.get_at(outer, k, col, nlev, n_inner);
                    let r_k = if let Some(ref q_layout) = specific_humidity {
                        let qv = q_layout.get_at(outer, k, col, nlev, n_inner);
                        let q_safe = if qv.is_finite() { qv.max(0.0) } else { 0.0 };
                        gprcp_point_with(q_safe, thermo).0
                    } else {
                        thermo.rd()
                    };
                    let rt = r_k * t_k;
                    let phi_f = phi_h_bot + alph_k * rt;
                    phi_h_bot += rt * lnpr_k;
                    p_bot = p_top;

                    if k == k_iso + 1 {
                        z_lo = phi_f * inv_rg;
                        p_lo = pf_k;
                        t_lo = t_k;
                    } else if k == k_iso {
                        z_hi = phi_f * inv_rg;
                        p_hi = pf_k;
                        t_hi = t_k;
                    }
                }

                let (z_iso, z_agl, p_iso) = interpolate_freezing_bracket(
                    t_hi,
                    t_lo,
                    p_hi,
                    p_lo,
                    z_hi,
                    z_lo,
                    zs_val,
                    target_temp,
                );
                h_chunk[idx] = T::from_f64(z_iso);
                agl_chunk[idx] = T::from_f64(z_agl);
                p_chunk[idx] = T::from_f64(p_iso);
            }
            offset += tile_len;
        }
        Ok(())
    };

    if should_parallelize(total_cols * nlev) {
        let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
        out_h
            .par_chunks_mut(tile_cols)
            .zip(out_h_agl.par_chunks_mut(tile_cols))
            .zip(out_p.par_chunks_mut(tile_cols))
            .enumerate()
            .try_for_each_init(
                || FreezingHybridScratch::new(sub_tile),
                |sc, (tile_idx, ((hc, ac), pc))| run_chunk(tile_idx * tile_cols, hc, ac, pc, sc),
            )?;
    } else {
        let mut sc = FreezingHybridScratch::new(sub_tile);
        run_chunk(0, &mut out_h, &mut out_h_agl, &mut out_p, &mut sc)?;
    }

    Ok(FreezingLevelResult {
        height: out_h,
        height_above_orography: out_h_agl,
        pressure: out_p,
    })
}

/// Diagnose OpenIFS `FPZ0` 0°C isotherm height (`m`) and pressure (`Pa`) on pressure levels.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_freezing_level_pressure<T: FullposFloat>(
    temperature: StridedLayout<'_, T>,
    pressure: StridedLayout<'_, T>,
    geopotential_height: Option<StridedLayout<'_, T>>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    z_sfc: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    target_temp: f64,
    crossing_mode: FreezingCrossingMode,
    subfreezing_mode: SubfreezingMode,
) -> Result<FreezingLevelResult<T>> {
    diagnose_freezing_level_pressure_impl(
        temperature,
        pressure,
        geopotential_height,
        specific_humidity,
        z_sfc,
        n_outer,
        nlev,
        n_inner,
        target_temp,
        crossing_mode,
        subfreezing_mode,
        DefaultThermo,
    )
}

/// Diagnose OpenIFS `FPZ0` isotherm height and pressure on pressure levels with custom
/// [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_freezing_level_pressure_with_constants<T: FullposFloat>(
    temperature: StridedLayout<'_, T>,
    pressure: StridedLayout<'_, T>,
    geopotential_height: Option<StridedLayout<'_, T>>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    z_sfc: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    target_temp: f64,
    crossing_mode: FreezingCrossingMode,
    subfreezing_mode: SubfreezingMode,
    constants: &ThermodynamicConstants,
) -> Result<FreezingLevelResult<T>> {
    if constants.is_default() {
        diagnose_freezing_level_pressure_impl(
            temperature,
            pressure,
            geopotential_height,
            specific_humidity,
            z_sfc,
            n_outer,
            nlev,
            n_inner,
            target_temp,
            crossing_mode,
            subfreezing_mode,
            DefaultThermo,
        )
    } else {
        diagnose_freezing_level_pressure_impl(
            temperature,
            pressure,
            geopotential_height,
            specific_humidity,
            z_sfc,
            n_outer,
            nlev,
            n_inner,
            target_temp,
            crossing_mode,
            subfreezing_mode,
            constants.into_custom()?,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn diagnose_freezing_level_pressure_impl<T: FullposFloat, C: ThermoConstSource>(
    temperature: StridedLayout<'_, T>,
    pressure: StridedLayout<'_, T>,
    geopotential_height: Option<StridedLayout<'_, T>>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    z_sfc: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    target_temp: f64,
    crossing_mode: FreezingCrossingMode,
    subfreezing_mode: SubfreezingMode,
    thermo: C,
) -> Result<FreezingLevelResult<T>> {
    if n_outer == 0 || nlev < 2 || n_inner == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "diagnose_freezing_level_pressure requires n_outer >= 1, nlev >= 2, n_inner >= 1; got ({n_outer}, {nlev}, {n_inner})"
        )));
    }
    if !target_temp.is_finite() || target_temp <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "target_temp must be positive and finite [K], got {target_temp}"
        )));
    }
    temperature.validate(n_outer, nlev, n_inner, "temperature")?;
    pressure.validate(n_outer, nlev, n_inner, "pressure")?;
    if let Some(ref gh) = geopotential_height {
        gh.validate(n_outer, nlev, n_inner, "geopotential_height")?;
    }
    if let Some(ref q) = specific_humidity {
        q.validate(n_outer, nlev, n_inner, "specific_humidity")?;
    }
    if let Some(ref zs) = z_sfc {
        zs.validate(n_outer, n_inner, "z_sfc")?;
    }

    let total_cols = n_outer * n_inner;
    let mut out_h = vec![T::ZERO; total_cols];
    let mut out_h_agl = vec![T::ZERO; total_cols];
    let mut out_p = vec![T::ZERO; total_cols];
    let has_gh = geopotential_height.is_some();
    let has_q = specific_humidity.is_some();

    let sub_tile = fullpos_core::runtime_config::weather_sub_tile_cols();
    let run_chunk = |global_start: usize,
                     h_chunk: &mut [T],
                     agl_chunk: &mut [T],
                     p_chunk: &mut [T],
                     sc: &mut WeatherTileScratch|
     -> Result<()> {
        let mut offset = 0;
        while offset < h_chunk.len() {
            let (outer, col_start, tile_len) = tile_bounds(
                global_start + offset,
                h_chunk.len() - offset,
                n_inner,
                sub_tile,
            );
            temperature.gather_tile_broadcast(
                outer,
                col_start,
                tile_len,
                nlev,
                n_inner,
                &mut sc.t_tile,
            );
            pressure.gather_tile_broadcast(
                outer,
                col_start,
                tile_len,
                nlev,
                n_inner,
                &mut sc.p_tile,
            );
            if let Some(ref gh_l) = geopotential_height {
                gh_l.gather_tile_broadcast(
                    outer,
                    col_start,
                    tile_len,
                    nlev,
                    n_inner,
                    &mut sc.h_tile,
                );
            }
            if let Some(ref q_l) = specific_humidity {
                q_l.gather_tile_broadcast(
                    outer,
                    col_start,
                    tile_len,
                    nlev,
                    n_inner,
                    &mut sc.q_tile,
                );
            }

            for local_j in 0..tile_len {
                let col = col_start + local_j;
                let idx = offset + local_j;
                let zs_val = z_sfc
                    .as_ref()
                    .map_or(0.0, |zs| zs.get_f64(outer, col, n_inner));
                if !zs_val.is_finite() {
                    write_nan_freezing(h_chunk, agl_chunk, p_chunk, idx);
                    continue;
                }

                let range = local_j * nlev..(local_j + 1) * nlev;
                let t_col = &mut sc.t_tile[range.clone()];
                let p_col = &mut sc.p_tile[range.clone()];

                if detect_reversed_descending_pressure(p_col) {
                    t_col.reverse();
                    p_col.reverse();
                    if has_gh {
                        sc.h_tile[range.clone()].reverse();
                    }
                    if has_q {
                        sc.q_tile[range.clone()].reverse();
                    }
                }

                // Locate contiguous valid levels (handles NaN-masked terrain pressure levels)
                let mut k_top = None;
                let mut k_bot = None;
                for k in 0..nlev {
                    let valid = t_col[k].is_finite()
                        && p_col[k].is_finite()
                        && p_col[k] > 0.0
                        && (!has_gh || sc.h_tile[local_j * nlev + k].is_finite());
                    if valid {
                        if k_top.is_none() {
                            k_top = Some(k);
                        }
                        k_bot = Some(k);
                    }
                }
                let (ka, kb) = match (k_top, k_bot) {
                    (Some(a), Some(b)) if b > a => (a, b),
                    _ => {
                        write_nan_freezing(h_chunk, agl_chunk, p_chunk, idx);
                        continue;
                    }
                };
                let mut interior_ok = true;
                for k in ka..=kb {
                    let valid = t_col[k].is_finite()
                        && p_col[k].is_finite()
                        && p_col[k] > 0.0
                        && (!has_gh || sc.h_tile[local_j * nlev + k].is_finite());
                    if !valid {
                        interior_ok = false;
                        break;
                    }
                }
                if !interior_ok {
                    write_nan_freezing(h_chunk, agl_chunk, p_chunk, idx);
                    continue;
                }

                let z_bot = if has_gh && z_sfc.is_none() {
                    sc.h_tile[local_j * nlev + kb]
                } else {
                    zs_val
                };

                if crossing_mode == FreezingCrossingMode::SurfaceZero && t_col[kb] <= target_temp {
                    h_chunk[idx] = T::from_f64(z_bot);
                    agl_chunk[idx] = T::from_f64(z_bot - zs_val);
                    p_chunk[idx] = T::from_f64(p_col[kb]);
                    continue;
                }

                let Some((_, _, bracket)) =
                    find_freezing_bracket_t(&t_col[ka..=kb], target_temp, crossing_mode)
                else {
                    write_nan_freezing(h_chunk, agl_chunk, p_chunk, idx);
                    continue;
                };
                let Some(rel_iso) = bracket else {
                    if t_col[kb] < target_temp && subfreezing_mode == SubfreezingMode::Surface {
                        h_chunk[idx] = T::from_f64(z_bot);
                        agl_chunk[idx] = T::from_f64(z_bot - zs_val);
                        p_chunk[idx] = T::from_f64(p_col[kb]);
                    } else {
                        write_nan_freezing(h_chunk, agl_chunk, p_chunk, idx);
                    }
                    continue;
                };
                let k_iso = ka + rel_iso;

                let (z_hi, z_lo) = if has_gh {
                    (
                        sc.h_tile[local_j * nlev + k_iso],
                        sc.h_tile[local_j * nlev + k_iso + 1],
                    )
                } else {
                    // Hydrostatic reconstruction bottom-up ONLY from kb down to k_iso
                    let rd_over_g = thermo.rd() / thermo.g();
                    let mut z_curr = zs_val;
                    let mut z_lo_val = z_curr;
                    for k in (k_iso..kb).rev() {
                        if k == k_iso {
                            z_lo_val = z_curr;
                        }
                        let tv_lo = if has_q {
                            let qv = sc.q_tile[local_j * nlev + k + 1];
                            let q_safe = if qv.is_finite() { qv.max(0.0) } else { 0.0 };
                            t_col[k + 1] * (1.0 + thermo.retv() * q_safe)
                        } else {
                            t_col[k + 1]
                        };
                        let tv_hi = if has_q {
                            let qv = sc.q_tile[local_j * nlev + k];
                            let q_safe = if qv.is_finite() { qv.max(0.0) } else { 0.0 };
                            t_col[k] * (1.0 + thermo.retv() * q_safe)
                        } else {
                            t_col[k]
                        };
                        let tv_mean = 0.5 * (tv_lo + tv_hi);
                        let dlnp = fast_ln_f64(p_col[k + 1] / p_col[k]);
                        z_curr += rd_over_g * tv_mean * dlnp;
                    }
                    (z_curr, z_lo_val)
                };

                let (z_iso, z_agl, p_iso) = interpolate_freezing_bracket(
                    t_col[k_iso],
                    t_col[k_iso + 1],
                    p_col[k_iso],
                    p_col[k_iso + 1],
                    z_hi,
                    z_lo,
                    if z_sfc.is_none() { z_bot } else { zs_val },
                    target_temp,
                );
                h_chunk[idx] = T::from_f64(z_iso);
                agl_chunk[idx] = T::from_f64(z_agl);
                p_chunk[idx] = T::from_f64(p_iso);
            }
            offset += tile_len;
        }
        Ok(())
    };

    if should_parallelize(total_cols * nlev) {
        let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
        out_h
            .par_chunks_mut(tile_cols)
            .zip(out_h_agl.par_chunks_mut(tile_cols))
            .zip(out_p.par_chunks_mut(tile_cols))
            .enumerate()
            .try_for_each_init(
                || WeatherTileScratch::new_pressure_fz(nlev, has_gh, has_q, sub_tile),
                |sc, (tile_idx, ((hc, ac), pc))| run_chunk(tile_idx * tile_cols, hc, ac, pc, sc),
            )?;
    } else {
        let mut sc = WeatherTileScratch::new_pressure_fz(nlev, has_gh, has_q, sub_tile);
        run_chunk(0, &mut out_h, &mut out_h_agl, &mut out_p, &mut sc)?;
    }

    Ok(FreezingLevelResult {
        height: out_h,
        height_above_orography: out_h_agl,
        pressure: out_p,
    })
}

// ===========================================================================
// 2. OpenIFS `FPGUST` / `FG10` — 10 m Wind Gust Parameterization
// ===========================================================================

/// Diagnose 10 m wind gust [m s-1] using the ECMWF IFS Cy49r1 / OpenIFS `FPGUST`
/// formulation (Panofsky et al. 1977 turbulence + stability + Bechtold & Bidlot 2009
/// deep-convective downdraft shear boost), strictly enforcing `gust >= |u10|`.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_wind_gust<T: FullposFloat>(
    u10: &[T],
    v10: Option<&[T]>,
    u_star: Option<&[T]>,
    roughness_length: Option<&[T]>,
    obukhov_length: Option<&[T]>,
    t2m: Option<&[T]>,
    t_skin: Option<&[T]>,
    u850: Option<&[T]>,
    v850: Option<&[T]>,
    u950: Option<&[T]>,
    v950: Option<&[T]>,
    convective_precip: Option<&[T]>,
    c_ugn: f64,
    c_conv: f64,
    pbl_height: f64,
    default_roughness: f64,
    conv_precip_threshold: f64,
    conv_precip_scale: f64,
) -> Result<Vec<T>> {
    diagnose_wind_gust_with_options(
        u10,
        v10,
        u_star,
        roughness_length,
        obukhov_length,
        t2m,
        t_skin,
        u850,
        v850,
        u950,
        v950,
        convective_precip,
        c_ugn,
        c_conv,
        pbl_height,
        default_roughness,
        conv_precip_threshold,
        conv_precip_scale,
        None,
        0.4,
    )
}

/// Diagnose 10 m wind gust [m s-1] with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_wind_gust_with_constants<T: FullposFloat>(
    u10: &[T],
    v10: Option<&[T]>,
    u_star: Option<&[T]>,
    roughness_length: Option<&[T]>,
    obukhov_length: Option<&[T]>,
    t2m: Option<&[T]>,
    t_skin: Option<&[T]>,
    u850: Option<&[T]>,
    v850: Option<&[T]>,
    u950: Option<&[T]>,
    v950: Option<&[T]>,
    convective_precip: Option<&[T]>,
    c_ugn: f64,
    c_conv: f64,
    pbl_height: f64,
    default_roughness: f64,
    conv_precip_threshold: f64,
    conv_precip_scale: f64,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    diagnose_wind_gust_with_options(
        u10,
        v10,
        u_star,
        roughness_length,
        obukhov_length,
        t2m,
        t_skin,
        u850,
        v850,
        u950,
        v950,
        convective_precip,
        c_ugn,
        c_conv,
        pbl_height,
        default_roughness,
        conv_precip_threshold,
        conv_precip_scale,
        Some(constants),
        0.4,
    )
}

/// Diagnose 10 m wind gust [m s-1] with optional custom [`ThermodynamicConstants`]
/// and von Karman constant (`von_karman`, default `0.4`).
#[allow(clippy::too_many_arguments)]
pub fn diagnose_wind_gust_with_options<T: FullposFloat>(
    u10: &[T],
    v10: Option<&[T]>,
    u_star: Option<&[T]>,
    roughness_length: Option<&[T]>,
    obukhov_length: Option<&[T]>,
    t2m: Option<&[T]>,
    t_skin: Option<&[T]>,
    u850: Option<&[T]>,
    v850: Option<&[T]>,
    u950: Option<&[T]>,
    v950: Option<&[T]>,
    convective_precip: Option<&[T]>,
    c_ugn: f64,
    c_conv: f64,
    pbl_height: f64,
    default_roughness: f64,
    conv_precip_threshold: f64,
    conv_precip_scale: f64,
    constants: Option<&ThermodynamicConstants>,
    von_karman: f64,
) -> Result<Vec<T>> {
    match constants {
        Some(c) if !c.is_default() => diagnose_wind_gust_impl(
            u10,
            v10,
            u_star,
            roughness_length,
            obukhov_length,
            t2m,
            t_skin,
            u850,
            v850,
            u950,
            v950,
            convective_precip,
            c_ugn,
            c_conv,
            pbl_height,
            default_roughness,
            conv_precip_threshold,
            conv_precip_scale,
            von_karman,
            c.into_custom()?,
        ),
        _ => diagnose_wind_gust_impl(
            u10,
            v10,
            u_star,
            roughness_length,
            obukhov_length,
            t2m,
            t_skin,
            u850,
            v850,
            u950,
            v950,
            convective_precip,
            c_ugn,
            c_conv,
            pbl_height,
            default_roughness,
            conv_precip_threshold,
            conv_precip_scale,
            von_karman,
            DefaultThermo,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn diagnose_wind_gust_impl<T: FullposFloat, C: ThermoConstSource>(
    u10: &[T],
    v10: Option<&[T]>,
    u_star: Option<&[T]>,
    roughness_length: Option<&[T]>,
    obukhov_length: Option<&[T]>,
    t2m: Option<&[T]>,
    t_skin: Option<&[T]>,
    u850: Option<&[T]>,
    v850: Option<&[T]>,
    u950: Option<&[T]>,
    v950: Option<&[T]>,
    convective_precip: Option<&[T]>,
    c_ugn: f64,
    c_conv: f64,
    pbl_height: f64,
    default_roughness: f64,
    conv_precip_threshold: f64,
    conv_precip_scale: f64,
    von_karman: f64,
    thermo: C,
) -> Result<Vec<T>> {
    if !von_karman.is_finite() || von_karman <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "von_karman must be positive and finite, got {von_karman}"
        )));
    }
    let n = u10.len();
    if n == 0 {
        return Err(FullposError::InvalidArgument(
            "diagnose_wind_gust requires non-empty input".to_string(),
        ));
    }
    let check_opt = |opt: Option<&[T]>, name: &str| -> Result<()> {
        if let Some(s) = opt {
            if s.len() != n {
                return Err(FullposError::dim_mismatch(
                    format!("{name} length {n}"),
                    s.len().to_string(),
                ));
            }
        }
        Ok(())
    };
    check_opt(v10, "v10")?;
    check_opt(u_star, "u_star")?;
    check_opt(roughness_length, "roughness_length")?;
    check_opt(obukhov_length, "obukhov_length")?;
    check_opt(t2m, "t2m")?;
    check_opt(t_skin, "t_skin")?;
    check_opt(u850, "u850")?;
    check_opt(v850, "v850")?;
    check_opt(u950, "u950")?;
    check_opt(v950, "v950")?;
    check_opt(convective_precip, "convective_precip")?;

    if (t2m.is_some() && t_skin.is_none()) || (t2m.is_none() && t_skin.is_some()) {
        return Err(FullposError::InvalidArgument(
            "t2m and t_skin must be provided together for thermal stability proxy".to_string(),
        ));
    }
    if (u850.is_some() && u950.is_none()) || (u850.is_none() && u950.is_some()) {
        return Err(FullposError::InvalidArgument(
            "u850 and u950 must both be provided for convective downdraft gust shear".to_string(),
        ));
    }
    if !c_ugn.is_finite() || c_ugn < 0.0 || !c_conv.is_finite() || c_conv < 0.0 {
        return Err(FullposError::InvalidArgument(
            "gust coefficients c_ugn and c_conv must be finite and non-negative".to_string(),
        ));
    }
    if !pbl_height.is_finite() || pbl_height <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "pbl_height must be positive and finite, got {pbl_height}"
        )));
    }
    if !default_roughness.is_finite() || default_roughness <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "default_roughness must be positive and finite, got {default_roughness}"
        )));
    }

    let default_ust_factor = von_karman / (10.0 / default_roughness.clamp(1.0e-5, 5.0) + 1.0).ln();
    let mut out = vec![T::ZERO; n];

    let process_chunk = |start: usize, dst: &mut [T]| {
        for (local_i, slot) in dst.iter_mut().enumerate() {
            let i = start + local_i;
            let u = u10[i].to_f64();
            let spd10 = match v10 {
                Some(v) => u.hypot(v[i].to_f64()),
                None => u.abs(),
            };
            if !spd10.is_finite() {
                *slot = T::from_f64(f64::NAN);
                continue;
            }

            let zeta = if let Some(l_arr) = obukhov_length {
                let l = l_arr[i].to_f64();
                if !l.is_finite() {
                    *slot = T::from_f64(f64::NAN);
                    continue;
                }
                if l == 0.0 {
                    0.0
                } else {
                    (pbl_height / l).clamp(-1000.0, 1000.0)
                }
            } else if let (Some(t2), Some(ts)) = (t2m, t_skin) {
                let t2_v = t2[i].to_f64();
                let ts_v = ts[i].to_f64();
                if !t2_v.is_finite() || !ts_v.is_finite() {
                    *slot = T::from_f64(f64::NAN);
                    continue;
                }
                let dt = ts_v - t2_v;
                let t_bar = (0.5 * (ts_v + t2_v)).max(150.0);
                let u_eff = spd10.max(2.0);
                (-thermo.g() * pbl_height * dt / (t_bar * u_eff * u_eff)).clamp(-500.0, 500.0)
            } else {
                0.0
            };

            let ust = if let Some(us) = u_star {
                let v = us[i].to_f64();
                if !v.is_finite() {
                    *slot = T::from_f64(f64::NAN);
                    continue;
                }
                v.max(0.0)
            } else {
                let ust_neutral = match roughness_length {
                    Some(zr) => {
                        let v = zr[i].to_f64();
                        if !v.is_finite() {
                            *slot = T::from_f64(f64::NAN);
                            continue;
                        }
                        let z0 = v.clamp(1.0e-5, 5.0);
                        von_karman * spd10 / (10.0 / z0 + 1.0).ln()
                    }
                    None => default_ust_factor * spd10,
                };
                let zeta_10 = zeta * (10.0 / pbl_height);
                if zeta_10 < 0.0 {
                    ust_neutral * (1.0 - 0.1 * zeta_10).powf(0.25)
                } else if zeta_10 > 0.0 {
                    ust_neutral / (1.0 + 2.0 * zeta_10).min(5.0)
                } else {
                    ust_neutral
                }
            };

            let f_stab = if zeta < 0.0 {
                (1.0 - (0.5 / 12.0) * zeta).cbrt()
            } else {
                1.0
            };
            let mut gust = spd10 + c_ugn * ust * f_stab;

            if let (Some(u8), Some(u9)) = (u850, u950) {
                let u8_v = u8[i].to_f64();
                let u9_v = u9[i].to_f64();
                let spd850 = match v850 {
                    Some(v) => u8_v.hypot(v[i].to_f64()),
                    None => u8_v.abs(),
                };
                let spd950 = match v950 {
                    Some(v) => u9_v.hypot(v[i].to_f64()),
                    None => u9_v.abs(),
                };
                if spd850.is_finite() && spd950.is_finite() {
                    let shear = (spd850 - spd950).max(0.0);
                    let weight = match convective_precip {
                        Some(cp) => {
                            let p_v = cp[i].to_f64();
                            if !p_v.is_finite() || p_v <= conv_precip_threshold {
                                0.0
                            } else if conv_precip_scale > 0.0 {
                                ((p_v - conv_precip_threshold) / conv_precip_scale).clamp(0.0, 1.0)
                            } else {
                                1.0
                            }
                        }
                        None => 1.0,
                    };
                    gust += c_conv * shear * weight;
                }
            }

            *slot = T::from_f64(gust.max(spd10));
        }
    };

    let gust_chunk = fullpos_core::runtime_config::gust_chunk_size();
    if should_parallelize(n) {
        out.par_chunks_mut(gust_chunk)
            .enumerate()
            .for_each(|(idx, chunk)| process_chunk(idx * gust_chunk, chunk));
    } else {
        process_chunk(0, &mut out);
    }

    Ok(out)
}

// ===========================================================================
// 3. OpenIFS `PTYPE` (WMO Code-Table 4.201) Precipitation Type
// ===========================================================================

/// Compute isobaric wet-bulb temperature `T_w` [K] at `(t [K], q [kg kg-1], p [Pa])`
/// using OpenIFS `YOETHF` saturation vapor pressure and fast `ln`/`exp` (`<= 2 ULP`).
#[inline]
pub(crate) fn wet_bulb_temperature_with_tc<C: ThermoConstSource>(
    t: f64,
    q: f64,
    p: f64,
    thermo: C,
) -> f64 {
    if !t.is_finite() || !p.is_finite() || p <= 0.0 {
        return f64::NAN;
    }
    let t_ref = thermo.t_ref();
    let retv = thermo.retv();
    let q_clamped = if q.is_finite() { q.max(0.0) } else { 0.0 };
    let inv_p = 1.0 / p;
    let delta_t = if t >= t_ref { 0.0 } else { 1.0 };
    let (ew_t, dlew_t) = fast_foew_and_fodlew_f64_with_tc(t, delta_t, thermo);
    let pesp_t = (ew_t * inv_p).min(0.99);
    let qs_t = foqs_with_tc(pesp_t, thermo);
    if q_clamped >= qs_t {
        return t;
    }

    let cpm = thermo.cp_dry() * (1.0 - q_clamped) + thermo.cp_vapor() * q_clamped;
    // First Newton step from (ew_t, dlew_t) already evaluated above
    let lh_t = thermo.folh(t, delta_t);
    let dqs_t = if pesp_t < 1.0 {
        qs_t * (1.0 + retv * qs_t) * dlew_t
    } else {
        qs_t * dlew_t
    };
    let f0 = -lh_t * (qs_t - q_clamped);
    let df0 = -cpm - lh_t * dqs_t;
    let mut tw = if df0.abs() > 1.0e-12 {
        (t - (f0 / df0).clamp(-15.0, 15.0)).clamp(150.0, t)
    } else {
        t
    };

    for _ in 0..4 {
        let delta = if tw >= t_ref { 0.0 } else { 1.0 };
        let (ew, dlew) = fast_foew_and_fodlew_f64_with_tc(tw, delta, thermo);
        let pesp = (ew * inv_p).min(0.99);
        let qs = foqs_with_tc(pesp, thermo);
        let lh = thermo.folh(tw, delta);
        let f = cpm * (t - tw) - lh * (qs - q_clamped);
        if f.abs() < 5.0e-3 {
            break;
        }
        let dqs = if pesp < 1.0 {
            qs * (1.0 + retv * qs) * dlew
        } else {
            qs * dlew
        };
        let df = -cpm - lh * dqs;
        if df.abs() < 1.0e-12 {
            break;
        }
        let step = (f / df).clamp(-15.0, 15.0);
        tw = (tw - step).clamp(150.0, t);
        if step.abs() < 1.0e-4 {
            break;
        }
    }
    tw
}

/// Integrate positive (`T > T_melt`) and negative (`T < T_melt`) area over segment `[a, b]`
/// with exact zero-crossing split, returning `(pos_area, neg_area)` in [J kg-1].
#[inline]
fn split_melting_refreezing_energy(
    t_a: f64,
    t_b: f64,
    dlnp: f64,
    t_melt: f64,
    rd: f64,
) -> (f64, f64) {
    if dlnp <= 0.0 {
        return (0.0, 0.0);
    }
    let da = t_a - t_melt;
    let db = t_b - t_melt;
    if da >= 0.0 && db >= 0.0 {
        (rd * 0.5 * (da + db) * dlnp, 0.0)
    } else if da <= 0.0 && db <= 0.0 {
        (0.0, rd * 0.5 * (-da - db) * dlnp)
    } else {
        let frac = da.abs() / (da.abs() + db.abs());
        if da > 0.0 {
            let pa = rd * 0.5 * da * frac * dlnp;
            let na = rd * 0.5 * (-db) * (1.0 - frac) * dlnp;
            (pa, na)
        } else {
            let na = rd * 0.5 * (-da) * frac * dlnp;
            let pa = rd * 0.5 * db * (1.0 - frac) * dlnp;
            (pa, na)
        }
    }
}

/// Classify a single top-to-bottom column into WMO Code-Table 4.201 precipitation type,
/// skipping `q`/`p`/`Tw` completely on `all_subfreezing` columns and evaluating pressures (`p_fn(k)`)
/// Physical melting and refreezing thresholds for WMO 4.201 precipitation-type (`PTYPE`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PtypeThresholds {
    pub t_melt: f64,
    pub pa_complete_melt: f64,
    pub t_warm_complete_offset: f64,
    pub na_refreeze_base: f64,
    pub na_refreeze_slope: f64,
    pub pa_weak_nose_min: f64,
    pub pa_weak_nose_frzr: f64,
    pub na_weak_nose_pellets: f64,
    pub t_sfc_rain_offset: f64,
    pub t_sfc_sleet_offset: f64,
}

impl Default for PtypeThresholds {
    fn default() -> Self {
        Self {
            t_melt: 273.15,
            pa_complete_melt: 13.2,
            t_warm_complete_offset: 1.0,
            na_refreeze_base: 46.0,
            na_refreeze_slope: 0.66,
            pa_weak_nose_min: 2.0,
            pa_weak_nose_frzr: 5.6,
            na_weak_nose_pellets: 25.0,
            t_sfc_rain_offset: 3.5,
            t_sfc_sleet_offset: 1.5,
        }
    }
}

impl PtypeThresholds {
    /// Validate WMO 4.201 precipitation-type classification thresholds.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("t_melt", self.t_melt),
            ("pa_complete_melt", self.pa_complete_melt),
        ] {
            if !val.is_finite() || val <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "PtypeThresholds::{name} must be positive and finite, got {val}"
                )));
            }
        }
        for (name, val) in [
            ("t_warm_complete_offset", self.t_warm_complete_offset),
            ("na_refreeze_base", self.na_refreeze_base),
            ("na_refreeze_slope", self.na_refreeze_slope),
            ("pa_weak_nose_min", self.pa_weak_nose_min),
            ("pa_weak_nose_frzr", self.pa_weak_nose_frzr),
            ("na_weak_nose_pellets", self.na_weak_nose_pellets),
            ("t_sfc_rain_offset", self.t_sfc_rain_offset),
            ("t_sfc_sleet_offset", self.t_sfc_sleet_offset),
        ] {
            if !val.is_finite() || val < 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "PtypeThresholds::{name} must be non-negative and finite, got {val}"
                )));
            }
        }
        Ok(())
    }
}

trait PtypeThresholdsSource: Copy + Sync {
    fn t_melt(self) -> f64;
    fn pa_complete_melt(self) -> f64;
    fn t_warm_complete_offset(self) -> f64;
    fn na_refreeze_base(self) -> f64;
    fn na_refreeze_slope(self) -> f64;
    fn pa_weak_nose_min(self) -> f64;
    fn pa_weak_nose_frzr(self) -> f64;
    fn na_weak_nose_pellets(self) -> f64;
    fn t_sfc_rain_offset(self) -> f64;
    fn t_sfc_sleet_offset(self) -> f64;
}

#[derive(Clone, Copy)]
struct DefaultPtypeThresholds;

impl PtypeThresholdsSource for DefaultPtypeThresholds {
    #[inline(always)]
    fn t_melt(self) -> f64 {
        273.15
    }
    #[inline(always)]
    fn pa_complete_melt(self) -> f64 {
        13.2
    }
    #[inline(always)]
    fn t_warm_complete_offset(self) -> f64 {
        1.0
    }
    #[inline(always)]
    fn na_refreeze_base(self) -> f64 {
        46.0
    }
    #[inline(always)]
    fn na_refreeze_slope(self) -> f64 {
        0.66
    }
    #[inline(always)]
    fn pa_weak_nose_min(self) -> f64 {
        2.0
    }
    #[inline(always)]
    fn pa_weak_nose_frzr(self) -> f64 {
        5.6
    }
    #[inline(always)]
    fn na_weak_nose_pellets(self) -> f64 {
        25.0
    }
    #[inline(always)]
    fn t_sfc_rain_offset(self) -> f64 {
        3.5
    }
    #[inline(always)]
    fn t_sfc_sleet_offset(self) -> f64 {
        1.5
    }
}

impl PtypeThresholdsSource for PtypeThresholds {
    #[inline(always)]
    fn t_melt(self) -> f64 {
        self.t_melt
    }
    #[inline(always)]
    fn pa_complete_melt(self) -> f64 {
        self.pa_complete_melt
    }
    #[inline(always)]
    fn t_warm_complete_offset(self) -> f64 {
        self.t_warm_complete_offset
    }
    #[inline(always)]
    fn na_refreeze_base(self) -> f64 {
        self.na_refreeze_base
    }
    #[inline(always)]
    fn na_refreeze_slope(self) -> f64 {
        self.na_refreeze_slope
    }
    #[inline(always)]
    fn pa_weak_nose_min(self) -> f64 {
        self.pa_weak_nose_min
    }
    #[inline(always)]
    fn pa_weak_nose_frzr(self) -> f64 {
        self.pa_weak_nose_frzr
    }
    #[inline(always)]
    fn na_weak_nose_pellets(self) -> f64 {
        self.na_weak_nose_pellets
    }
    #[inline(always)]
    fn t_sfc_rain_offset(self) -> f64 {
        self.t_sfc_rain_offset
    }
    #[inline(always)]
    fn t_sfc_sleet_offset(self) -> f64 {
        self.t_sfc_sleet_offset
    }
}

/// and specific humidities (`q_fn(k)`) lazily from `kb` upward, stopping once the warm layer passes.
#[inline]
#[allow(clippy::too_many_arguments)]
fn classify_ptype_col_lazy<P, Q, TSrc: PtypeThresholdsSource, C: ThermoConstSource>(
    t_raw: &[f64],
    q_fn: Q,
    p_fn: P,
    ka: usize,
    kb: usize,
    t_sfc: Option<f64>,
    use_wet_bulb: bool,
    thresholds: TSrc,
    thermo: C,
) -> i32
where
    P: Fn(usize) -> f64,
    Q: Fn(usize) -> Option<f64>,
{
    let t_melt = thresholds.t_melt();
    let mut all_subfreezing = true;
    for &tv in &t_raw[ka..=kb] {
        if !tv.is_finite() {
            return 0;
        }
        if tv >= t_melt {
            all_subfreezing = false;
        }
    }

    if all_subfreezing && t_sfc.is_none_or(|ts| !ts.is_finite() || ts < t_melt) {
        return 5;
    }

    let eval_pk_teff = |k: usize| -> (f64, f64) {
        let pk = p_fn(k);
        let te = if use_wet_bulb {
            if let Some(qk) = q_fn(k) {
                wet_bulb_temperature_with_tc(t_raw[k], qk, pk, thermo)
            } else {
                t_raw[k]
            }
        } else {
            t_raw[k]
        };
        (pk, te)
    };

    let (mut p_k, mut te_k) = eval_pk_teff(kb);
    let t_ground = match t_sfc {
        Some(ts) if ts.is_finite() => ts,
        _ => te_k,
    };

    let mut na_sfc_cold = 0.0_f64;
    let mut pa_warm_aloft = 0.0_f64;
    let mut t_warm_max = f64::NEG_INFINITY;
    let mut pa_sfc_warm = 0.0_f64;

    if te_k < t_melt || t_ground < t_melt {
        let mut k = kb;
        let mut in_cold = te_k < t_melt;
        let mut entered_warm_nose = false;
        while k > ka {
            let k_up = k - 1;
            let (p_up, te_up) = eval_pk_teff(k_up);
            let dlnp = fast_ln_f64(p_k / p_up).max(0.0);
            let (pa, na) = split_melting_refreezing_energy(te_up, te_k, dlnp, t_melt, thermo.rd());
            if !entered_warm_nose {
                if in_cold {
                    na_sfc_cold += na;
                    if te_up >= t_melt {
                        entered_warm_nose = true;
                        pa_warm_aloft += pa;
                        t_warm_max = t_warm_max.max(te_up);
                    }
                } else {
                    pa_warm_aloft += pa;
                    t_warm_max = t_warm_max.max(te_k).max(te_up);
                    if te_up < t_melt {
                        in_cold = true;
                        entered_warm_nose = true;
                    }
                }
            } else if te_up >= t_melt || te_k >= t_melt {
                pa_warm_aloft += pa;
                t_warm_max = t_warm_max.max(te_k).max(te_up);
                if te_up < t_melt {
                    break;
                }
            } else {
                break;
            }
            k = k_up;
            p_k = p_up;
            te_k = te_up;
        }

        if pa_warm_aloft > 0.0 {
            let complete_melt = pa_warm_aloft >= thresholds.pa_complete_melt()
                || t_warm_max >= t_melt + thresholds.t_warm_complete_offset();
            if complete_melt {
                let na_crit =
                    thresholds.na_refreeze_base() + thresholds.na_refreeze_slope() * pa_warm_aloft;
                if na_sfc_cold >= na_crit {
                    return 8;
                }
                if t_ground < t_melt {
                    return 3;
                }
                return 1;
            }
            if pa_warm_aloft >= thresholds.pa_weak_nose_min() {
                if na_sfc_cold >= thresholds.na_weak_nose_pellets() {
                    return 8;
                }
                if t_ground < t_melt {
                    return if pa_warm_aloft >= thresholds.pa_weak_nose_frzr() {
                        3
                    } else {
                        5
                    };
                }
                return 7;
            }
        }
        return 5;
    }

    let t_sfc_c = t_ground - t_melt;
    if t_sfc_c > thresholds.t_sfc_rain_offset() {
        return 1;
    }

    let mut k = kb;
    let mut has_subfreezing_aloft = false;
    while k > ka {
        let k_up = k - 1;
        let (p_up, te_up) = eval_pk_teff(k_up);
        let dlnp = fast_ln_f64(p_k / p_up).max(0.0);
        let (pa, _na) = split_melting_refreezing_energy(te_up, te_k, dlnp, t_melt, thermo.rd());
        pa_sfc_warm += pa;
        if pa_sfc_warm >= thresholds.pa_complete_melt() {
            return 1;
        }
        if te_up < t_melt {
            has_subfreezing_aloft = true;
            break;
        }
        k = k_up;
        p_k = p_up;
        te_k = te_up;
    }

    if !has_subfreezing_aloft {
        return 1;
    }

    if pa_sfc_warm >= thresholds.pa_complete_melt() || t_sfc_c > thresholds.t_sfc_rain_offset() {
        1
    } else if pa_sfc_warm >= thresholds.pa_weak_nose_frzr()
        || t_sfc_c > thresholds.t_sfc_sleet_offset()
    {
        7
    } else if t_sfc_c > 0.0 {
        6
    } else {
        5
    }
}

/// Diagnose OpenIFS `PTYPE` (WMO code-table 4.201) on hybrid model levels.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_precipitation_type_hybrid<T: FullposFloat>(
    temperature: StridedLayout<'_, T>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    ak: &[f64],
    bk: &[f64],
    surface_pressure: SurfaceLayout<'_, T>,
    t_sfc: Option<SurfaceLayout<'_, T>>,
    precip: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    use_wet_bulb: bool,
    precip_threshold: f64,
) -> Result<Vec<i32>> {
    diagnose_precipitation_type_hybrid_with_thresholds(
        temperature,
        specific_humidity,
        ak,
        bk,
        surface_pressure,
        t_sfc,
        precip,
        n_outer,
        nlev,
        n_inner,
        use_wet_bulb,
        precip_threshold,
        None,
        &PtypeThresholds::default(),
    )
}

/// Diagnose OpenIFS `PTYPE` on hybrid levels with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_precipitation_type_hybrid_with_constants<T: FullposFloat>(
    temperature: StridedLayout<'_, T>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    ak: &[f64],
    bk: &[f64],
    surface_pressure: SurfaceLayout<'_, T>,
    t_sfc: Option<SurfaceLayout<'_, T>>,
    precip: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    use_wet_bulb: bool,
    precip_threshold: f64,
    constants: &ThermodynamicConstants,
) -> Result<Vec<i32>> {
    diagnose_precipitation_type_hybrid_with_thresholds(
        temperature,
        specific_humidity,
        ak,
        bk,
        surface_pressure,
        t_sfc,
        precip,
        n_outer,
        nlev,
        n_inner,
        use_wet_bulb,
        precip_threshold,
        Some(constants),
        &PtypeThresholds::default(),
    )
}

/// Diagnose OpenIFS `PTYPE` on hybrid levels with optional custom [`ThermodynamicConstants`]
/// and explicit [`PtypeThresholds`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_precipitation_type_hybrid_with_thresholds<T: FullposFloat>(
    temperature: StridedLayout<'_, T>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    ak: &[f64],
    bk: &[f64],
    surface_pressure: SurfaceLayout<'_, T>,
    t_sfc: Option<SurfaceLayout<'_, T>>,
    precip: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    use_wet_bulb: bool,
    precip_threshold: f64,
    constants: Option<&ThermodynamicConstants>,
    thresholds: &PtypeThresholds,
) -> Result<Vec<i32>> {
    thresholds.validate()?;
    if constants.is_none_or(|c| c.is_default()) && *thresholds == PtypeThresholds::default() {
        diagnose_precipitation_type_hybrid_impl(
            temperature,
            specific_humidity,
            ak,
            bk,
            surface_pressure,
            t_sfc,
            precip,
            n_outer,
            nlev,
            n_inner,
            use_wet_bulb,
            precip_threshold,
            DefaultPtypeThresholds,
            DefaultThermo,
        )
    } else {
        let custom = resolve_custom_thermo(constants)?;
        diagnose_precipitation_type_hybrid_impl(
            temperature,
            specific_humidity,
            ak,
            bk,
            surface_pressure,
            t_sfc,
            precip,
            n_outer,
            nlev,
            n_inner,
            use_wet_bulb,
            precip_threshold,
            *thresholds,
            custom,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn diagnose_precipitation_type_hybrid_impl<
    T: FullposFloat,
    TSrc: PtypeThresholdsSource,
    C: ThermoConstSource,
>(
    temperature: StridedLayout<'_, T>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    ak: &[f64],
    bk: &[f64],
    surface_pressure: SurfaceLayout<'_, T>,
    t_sfc: Option<SurfaceLayout<'_, T>>,
    precip: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    use_wet_bulb: bool,
    precip_threshold: f64,
    thresholds: TSrc,
    thermo: C,
) -> Result<Vec<i32>> {
    if n_outer == 0 || nlev < 2 || n_inner == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "diagnose_precipitation_type_hybrid requires n_outer >= 1, nlev >= 2, n_inner >= 1; got ({n_outer}, {nlev}, {n_inner})"
        )));
    }
    let ab_nlev = validate_hybrid_ab(ak, bk, 2)?;
    if ab_nlev != nlev {
        return Err(FullposError::dim_mismatch(
            format!("ak/bk length {}", nlev + 1),
            ak.len().to_string(),
        ));
    }
    temperature.validate(n_outer, nlev, n_inner, "temperature")?;
    if let Some(ref q) = specific_humidity {
        q.validate(n_outer, nlev, n_inner, "specific_humidity")?;
    }
    surface_pressure.validate(n_outer, n_inner, "surface_pressure")?;
    if let Some(ref ts) = t_sfc {
        ts.validate(n_outer, n_inner, "t_sfc")?;
    }
    if let Some(ref pr) = precip {
        pr.validate(n_outer, n_inner, "precip")?;
    }

    let total_cols = n_outer * n_inner;
    let mut out = vec![0_i32; total_cols];
    let sub_tile = fullpos_core::runtime_config::weather_sub_tile_cols();

    let run_chunk =
        |global_start: usize, chunk: &mut [i32], sc: &mut WeatherTileScratch| -> Result<()> {
            let mut offset = 0;
            while offset < chunk.len() {
                let (outer, col_start, tile_len) = tile_bounds(
                    global_start + offset,
                    chunk.len() - offset,
                    n_inner,
                    sub_tile,
                );

                // Gate dry columns before gathering any 3D t/q data
                sc.wet_mask[..tile_len].fill(true);
                if let Some(ref pr_l) = precip {
                    let mut any_wet = false;
                    for (local_j, wm) in sc.wet_mask[..tile_len].iter_mut().enumerate() {
                        let col = col_start + local_j;
                        let pv = pr_l.get_f64(outer, col, n_inner);
                        if pv.is_finite() && pv > precip_threshold {
                            *wm = true;
                            any_wet = true;
                        } else {
                            *wm = false;
                            chunk[offset + local_j] = 0;
                        }
                    }
                    if !any_wet {
                        offset += tile_len;
                        continue;
                    }
                }

                temperature.gather_tile_broadcast(
                    outer,
                    col_start,
                    tile_len,
                    nlev,
                    n_inner,
                    &mut sc.t_tile,
                );

                for (local_j, &is_wet) in sc.wet_mask[..tile_len].iter().enumerate() {
                    if !is_wet {
                        continue;
                    }
                    let col = col_start + local_j;
                    let idx = offset + local_j;
                    let ps_val = surface_pressure.get_f64(outer, col, n_inner);
                    if !ps_val.is_finite() || ps_val <= 0.0 {
                        chunk[idx] = 0;
                        continue;
                    }
                    let range = local_j * nlev..(local_j + 1) * nlev;
                    let t_col = &sc.t_tile[range];
                    let ts_opt = t_sfc.as_ref().map(|ts| ts.get_f64(outer, col, n_inner));
                    let p_fn = |k: usize| {
                        let pb = if k + 1 == nlev {
                            ps_val
                        } else {
                            ak[k + 1] + bk[k + 1] * ps_val
                        };
                        0.5 * ((ak[k] + bk[k] * ps_val) + pb)
                    };
                    let q_fn = |k: usize| {
                        specific_humidity
                            .as_ref()
                            .map(|ql| ql.get_at(outer, k, col, nlev, n_inner))
                    };
                    chunk[idx] = classify_ptype_col_lazy(
                        t_col,
                        q_fn,
                        p_fn,
                        0,
                        nlev - 1,
                        ts_opt,
                        use_wet_bulb,
                        thresholds,
                        thermo,
                    );
                }
                offset += tile_len;
            }
            Ok(())
        };

    if should_parallelize(total_cols * nlev) {
        let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
        out.par_chunks_mut(tile_cols)
            .enumerate()
            .try_for_each_init(
                || WeatherTileScratch::new_hybrid_ptype(nlev, sub_tile),
                |sc, (tile_idx, chunk)| run_chunk(tile_idx * tile_cols, chunk, sc),
            )?;
    } else {
        let mut sc = WeatherTileScratch::new_hybrid_ptype(nlev, sub_tile);
        run_chunk(0, &mut out, &mut sc)?;
    }

    Ok(out)
}

/// Diagnose OpenIFS `PTYPE` (WMO code-table 4.201) on pressure levels.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_precipitation_type_pressure<T: FullposFloat>(
    temperature: StridedLayout<'_, T>,
    pressure: StridedLayout<'_, T>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    t_sfc: Option<SurfaceLayout<'_, T>>,
    precip: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    use_wet_bulb: bool,
    precip_threshold: f64,
) -> Result<Vec<i32>> {
    diagnose_precipitation_type_pressure_with_thresholds(
        temperature,
        pressure,
        specific_humidity,
        t_sfc,
        precip,
        n_outer,
        nlev,
        n_inner,
        use_wet_bulb,
        precip_threshold,
        None,
        &PtypeThresholds::default(),
    )
}

/// Diagnose OpenIFS `PTYPE` on pressure levels with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_precipitation_type_pressure_with_constants<T: FullposFloat>(
    temperature: StridedLayout<'_, T>,
    pressure: StridedLayout<'_, T>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    t_sfc: Option<SurfaceLayout<'_, T>>,
    precip: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    use_wet_bulb: bool,
    precip_threshold: f64,
    constants: &ThermodynamicConstants,
) -> Result<Vec<i32>> {
    diagnose_precipitation_type_pressure_with_thresholds(
        temperature,
        pressure,
        specific_humidity,
        t_sfc,
        precip,
        n_outer,
        nlev,
        n_inner,
        use_wet_bulb,
        precip_threshold,
        Some(constants),
        &PtypeThresholds::default(),
    )
}

/// Diagnose OpenIFS `PTYPE` on pressure levels with optional custom [`ThermodynamicConstants`]
/// and explicit [`PtypeThresholds`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_precipitation_type_pressure_with_thresholds<T: FullposFloat>(
    temperature: StridedLayout<'_, T>,
    pressure: StridedLayout<'_, T>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    t_sfc: Option<SurfaceLayout<'_, T>>,
    precip: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    use_wet_bulb: bool,
    precip_threshold: f64,
    constants: Option<&ThermodynamicConstants>,
    thresholds: &PtypeThresholds,
) -> Result<Vec<i32>> {
    thresholds.validate()?;
    if constants.is_none_or(|c| c.is_default()) && *thresholds == PtypeThresholds::default() {
        diagnose_precipitation_type_pressure_impl(
            temperature,
            pressure,
            specific_humidity,
            t_sfc,
            precip,
            n_outer,
            nlev,
            n_inner,
            use_wet_bulb,
            precip_threshold,
            DefaultPtypeThresholds,
            DefaultThermo,
        )
    } else {
        let custom = resolve_custom_thermo(constants)?;
        diagnose_precipitation_type_pressure_impl(
            temperature,
            pressure,
            specific_humidity,
            t_sfc,
            precip,
            n_outer,
            nlev,
            n_inner,
            use_wet_bulb,
            precip_threshold,
            *thresholds,
            custom,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn diagnose_precipitation_type_pressure_impl<
    T: FullposFloat,
    TSrc: PtypeThresholdsSource,
    C: ThermoConstSource,
>(
    temperature: StridedLayout<'_, T>,
    pressure: StridedLayout<'_, T>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    t_sfc: Option<SurfaceLayout<'_, T>>,
    precip: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    use_wet_bulb: bool,
    precip_threshold: f64,
    thresholds: TSrc,
    thermo: C,
) -> Result<Vec<i32>> {
    if n_outer == 0 || nlev < 2 || n_inner == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "diagnose_precipitation_type_pressure requires n_outer >= 1, nlev >= 2, n_inner >= 1; got ({n_outer}, {nlev}, {n_inner})"
        )));
    }
    temperature.validate(n_outer, nlev, n_inner, "temperature")?;
    pressure.validate(n_outer, nlev, n_inner, "pressure")?;
    if let Some(ref q) = specific_humidity {
        q.validate(n_outer, nlev, n_inner, "specific_humidity")?;
    }
    if let Some(ref ts) = t_sfc {
        ts.validate(n_outer, n_inner, "t_sfc")?;
    }
    if let Some(ref pr) = precip {
        pr.validate(n_outer, n_inner, "precip")?;
    }

    let total_cols = n_outer * n_inner;
    let mut out = vec![0_i32; total_cols];
    let sub_tile = fullpos_core::runtime_config::weather_sub_tile_cols();

    let run_chunk =
        |global_start: usize, chunk: &mut [i32], sc: &mut WeatherTileScratch| -> Result<()> {
            let mut offset = 0;
            while offset < chunk.len() {
                let (outer, col_start, tile_len) = tile_bounds(
                    global_start + offset,
                    chunk.len() - offset,
                    n_inner,
                    sub_tile,
                );

                sc.wet_mask[..tile_len].fill(true);
                if let Some(ref pr_l) = precip {
                    let mut any_wet = false;
                    for (local_j, wm) in sc.wet_mask[..tile_len].iter_mut().enumerate() {
                        let col = col_start + local_j;
                        let pv = pr_l.get_f64(outer, col, n_inner);
                        if pv.is_finite() && pv > precip_threshold {
                            *wm = true;
                            any_wet = true;
                        } else {
                            *wm = false;
                            chunk[offset + local_j] = 0;
                        }
                    }
                    if !any_wet {
                        offset += tile_len;
                        continue;
                    }
                }

                temperature.gather_tile_broadcast(
                    outer,
                    col_start,
                    tile_len,
                    nlev,
                    n_inner,
                    &mut sc.t_tile,
                );
                pressure.gather_tile_broadcast(
                    outer,
                    col_start,
                    tile_len,
                    nlev,
                    n_inner,
                    &mut sc.p_tile,
                );

                for (local_j, &is_wet) in sc.wet_mask[..tile_len].iter().enumerate() {
                    if !is_wet {
                        continue;
                    }
                    let col = col_start + local_j;
                    let idx = offset + local_j;
                    let range = local_j * nlev..(local_j + 1) * nlev;
                    let t_col = &mut sc.t_tile[range.clone()];
                    let p_col = &mut sc.p_tile[range];
                    let reversed = detect_reversed_descending_pressure(p_col);
                    if reversed {
                        t_col.reverse();
                        p_col.reverse();
                    }
                    let mut k_top = None;
                    let mut k_bot = None;
                    for k in 0..nlev {
                        if t_col[k].is_finite() && p_col[k].is_finite() && p_col[k] > 0.0 {
                            if k_top.is_none() {
                                k_top = Some(k);
                            }
                            k_bot = Some(k);
                        }
                    }
                    let (ka, kb) = match (k_top, k_bot) {
                        (Some(a), Some(b)) if b > a => (a, b),
                        _ => {
                            chunk[idx] = 0;
                            continue;
                        }
                    };
                    let mut p_ok = true;
                    for &pv in &p_col[ka..=kb] {
                        if !pv.is_finite() || pv <= 0.0 {
                            p_ok = false;
                            break;
                        }
                    }
                    if !p_ok {
                        chunk[idx] = 0;
                        continue;
                    }
                    let ts_opt = t_sfc.as_ref().map(|ts| ts.get_f64(outer, col, n_inner));
                    let q_fn = |k: usize| {
                        let k_src = if reversed { nlev - 1 - k } else { k };
                        specific_humidity
                            .as_ref()
                            .map(|ql| ql.get_at(outer, k_src, col, nlev, n_inner))
                    };
                    chunk[idx] = classify_ptype_col_lazy(
                        t_col,
                        q_fn,
                        |k| p_col[k],
                        ka,
                        kb,
                        ts_opt,
                        use_wet_bulb,
                        thresholds,
                        thermo,
                    );
                }
                offset += tile_len;
            }
            Ok(())
        };

    if should_parallelize(total_cols * nlev) {
        let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
        out.par_chunks_mut(tile_cols)
            .enumerate()
            .try_for_each_init(
                || WeatherTileScratch::new_pressure_ptype(nlev, sub_tile),
                |sc, (tile_idx, chunk)| run_chunk(tile_idx * tile_cols, chunk, sc),
            )?;
    } else {
        let mut sc = WeatherTileScratch::new_pressure_ptype(nlev, sub_tile);
        run_chunk(0, &mut out, &mut sc)?;
    }

    Ok(out)
}

// ===========================================================================
// 4. Cloud Base & Ceiling Height (`diagnose_cloud_base`)
// ===========================================================================

/// Compute Lifted Condensation Level `(z_lcl, p_lcl)` from lowest-level `(p0, T0, q0, z0)`.
#[inline]
fn lcl_from_state_with_tc<C: ThermoConstSource>(
    p0: f64,
    t0: f64,
    q0: f64,
    z0: f64,
    thermo: C,
) -> (f64, f64) {
    if !(p0.is_finite()
        && p0 > 0.0
        && t0.is_finite()
        && t0 > 0.0
        && q0.is_finite()
        && q0 > 0.0
        && z0.is_finite())
    {
        return (f64::NAN, f64::NAN);
    }
    let eps = thermo.rd() / thermo.rv();
    let (es0, _) = fast_foew_and_fodlew_f64_with_tc(t0, 0.0, thermo);
    let e = (p0 * q0 / (eps + (1.0 - eps) * q0)).clamp(1.0e-3, es0);
    let td = if e >= es0 {
        t0
    } else {
        let ln_e = fast_ln_f64(e);
        let mut td_est = t0 - 15.0 * (1.0 - (e / es0)).clamp(0.0, 1.0);
        for _ in 0..5 {
            let (ew, df) = fast_foew_and_fodlew_f64_with_tc(td_est, 0.0, thermo);
            let f = fast_ln_f64(ew) - ln_e;
            if df.abs() < 1.0e-12 {
                break;
            }
            td_est = (td_est - f / df).clamp(130.0, t0);
        }
        td_est
    };
    let t_lcl = (1.0 / (1.0 / (td - 56.0).max(1.0) + fast_ln_f64(t0 / td) / 800.0) + 56.0).min(t0);
    let p_lcl = p0 * (t_lcl / t0).powf(1.0 / thermo.rkappa());
    let z_lcl = z0 + (thermo.rd() * 0.5 * (t0 + t_lcl) / thermo.g()) * fast_ln_f64(p0 / p_lcl);
    (z_lcl, p_lcl)
}

/// Scan `cc` bottom-up across `[ka..=kb]` to locate `(k_base, k_ceil)` indices without heights.
#[inline]
fn find_cloud_indices(
    cc: &[f64],
    ka: usize,
    kb: usize,
    base_threshold: f64,
    ceiling_threshold: f64,
) -> (Option<usize>, Option<usize>) {
    let mut k_base = None;
    let mut k_ceil = None;
    for k in (ka..=kb).rev() {
        let cv = cc[k];
        if !cv.is_finite() {
            continue;
        }
        if k_base.is_none() && cv >= base_threshold {
            k_base = Some(k);
        }
        if cv > ceiling_threshold {
            k_ceil = Some(k);
            break;
        }
    }
    (k_base, k_ceil)
}

/// Diagnose cloud base and BKN ceiling height on hybrid model levels.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cloud_base_hybrid<T: FullposFloat>(
    cloud_cover: StridedLayout<'_, T>,
    ak: &[f64],
    bk: &[f64],
    surface_pressure: SurfaceLayout<'_, T>,
    temperature: Option<StridedLayout<'_, T>>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    z_sfc: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    base_threshold: f64,
    ceiling_threshold: f64,
    lcl_fallback: bool,
    interpolate: bool,
) -> Result<CloudBaseResult<T>> {
    diagnose_cloud_base_hybrid_with_constants(
        cloud_cover,
        ak,
        bk,
        surface_pressure,
        temperature,
        specific_humidity,
        z_sfc,
        n_outer,
        nlev,
        n_inner,
        base_threshold,
        ceiling_threshold,
        lcl_fallback,
        interpolate,
        &ThermodynamicConstants::default(),
    )
}

/// Diagnose cloud base and ceiling height on hybrid levels with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cloud_base_hybrid_with_constants<T: FullposFloat>(
    cloud_cover: StridedLayout<'_, T>,
    ak: &[f64],
    bk: &[f64],
    surface_pressure: SurfaceLayout<'_, T>,
    temperature: Option<StridedLayout<'_, T>>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    z_sfc: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    base_threshold: f64,
    ceiling_threshold: f64,
    lcl_fallback: bool,
    interpolate: bool,
    constants: &ThermodynamicConstants,
) -> Result<CloudBaseResult<T>> {
    if use_default_thermo(Some(constants)) {
        diagnose_cloud_base_hybrid_impl(
            cloud_cover,
            ak,
            bk,
            surface_pressure,
            temperature,
            specific_humidity,
            z_sfc,
            n_outer,
            nlev,
            n_inner,
            base_threshold,
            ceiling_threshold,
            lcl_fallback,
            interpolate,
            DefaultThermo,
        )
    } else {
        diagnose_cloud_base_hybrid_impl(
            cloud_cover,
            ak,
            bk,
            surface_pressure,
            temperature,
            specific_humidity,
            z_sfc,
            n_outer,
            nlev,
            n_inner,
            base_threshold,
            ceiling_threshold,
            lcl_fallback,
            interpolate,
            constants.into_effective_custom()?,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn diagnose_cloud_base_hybrid_impl<T: FullposFloat, C: ThermoConstSource>(
    cloud_cover: StridedLayout<'_, T>,
    ak: &[f64],
    bk: &[f64],
    surface_pressure: SurfaceLayout<'_, T>,
    temperature: Option<StridedLayout<'_, T>>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    z_sfc: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    base_threshold: f64,
    ceiling_threshold: f64,
    lcl_fallback: bool,
    interpolate: bool,
    thermo: C,
) -> Result<CloudBaseResult<T>> {
    if n_outer == 0 || nlev < 2 || n_inner == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "diagnose_cloud_base_hybrid requires n_outer >= 1, nlev >= 2, n_inner >= 1; got ({n_outer}, {nlev}, {n_inner})"
        )));
    }
    if !base_threshold.is_finite() || !(0.0..=1.0).contains(&base_threshold) {
        return Err(FullposError::InvalidArgument(format!(
            "base_threshold must be in [0, 1], got {base_threshold}"
        )));
    }
    if !ceiling_threshold.is_finite() || !(0.0..=1.0).contains(&ceiling_threshold) {
        return Err(FullposError::InvalidArgument(format!(
            "ceiling_threshold must be in [0, 1], got {ceiling_threshold}"
        )));
    }
    if lcl_fallback && (temperature.is_none() || specific_humidity.is_none()) {
        return Err(FullposError::InvalidArgument(
            "lcl_fallback=True requires both temperature and specific_humidity".to_string(),
        ));
    }
    let ab_nlev = validate_hybrid_ab(ak, bk, 2)?;
    if ab_nlev != nlev {
        return Err(FullposError::dim_mismatch(
            format!("ak/bk length {}", nlev + 1),
            ak.len().to_string(),
        ));
    }
    cloud_cover.validate(n_outer, nlev, n_inner, "cloud_cover")?;
    surface_pressure.validate(n_outer, n_inner, "surface_pressure")?;
    if let Some(ref t) = temperature {
        t.validate(n_outer, nlev, n_inner, "temperature")?;
    }
    if let Some(ref q) = specific_humidity {
        q.validate(n_outer, nlev, n_inner, "specific_humidity")?;
    }
    if let Some(ref zs) = z_sfc {
        zs.validate(n_outer, n_inner, "z_sfc")?;
    }

    let mut vdelb = vec![0.0_f64; nlev];
    let mut vc = vec![0.0_f64; nlev];
    for k in 0..nlev {
        vdelb[k] = bk[k + 1] - bk[k];
        vc[k] = ak[k + 1] * bk[k] - ak[k] * bk[k + 1];
    }
    let top_pressure = thermo.top_pressure();
    let has_zero_top = match surface_pressure {
        SurfaceLayout::Spatial1D(s) | SurfaceLayout::Full2D(s) => s
            .iter()
            .any(|&v| ak[0] + bk[0] * v.to_f64() <= top_pressure),
    };
    let prefix =
        HybridTopPrefix::build_gphpre(ak, bk, &vdelb, &vc, has_zero_top, top_pressure, true)?;

    let total_cols = n_outer * n_inner;
    let mut out_base = vec![T::ZERO; total_cols];
    let mut out_ceil = vec![T::ZERO; total_cols];
    let mut out_base_agl = vec![T::ZERO; total_cols];
    let mut out_ceil_agl = vec![T::ZERO; total_cols];
    let mut out_p_base = vec![T::ZERO; total_cols];
    let mut out_p_ceil = vec![T::ZERO; total_cols];
    let rg = thermo.g();
    let inv_rg = 1.0 / rg;
    let sub_tile = fullpos_core::runtime_config::weather_sub_tile_cols();

    let run_chunk = |global_start: usize,
                     base_c: &mut [T],
                     ceil_c: &mut [T],
                     bagl_c: &mut [T],
                     cagl_c: &mut [T],
                     pb_c: &mut [T],
                     pc_c: &mut [T],
                     sc: &mut WeatherTileScratch|
     -> Result<()> {
        let mut offset = 0;
        while offset < base_c.len() {
            let (outer, col_start, tile_len) = tile_bounds(
                global_start + offset,
                base_c.len() - offset,
                n_inner,
                sub_tile,
            );

            let kb_arr = &mut sc.kb_arr[..tile_len];
            let k_base_arr = &mut sc.k_base_arr[..tile_len];
            let k_ceil_arr = &mut sc.k_ceil_arr[..tile_len];
            let cc_base_val = &mut sc.cc_base_val[..tile_len];
            let cc_ceil_val = &mut sc.cc_ceil_val[..tile_len];
            kb_arr.fill(-1);
            k_base_arr.fill(-1);
            k_ceil_arr.fill(-1);
            cc_base_val.fill(f64::NAN);
            cc_ceil_val.fill(f64::NAN);
            let mut remaining = tile_len;

            for k in (0..nlev).rev() {
                match cloud_cover {
                    StridedLayout::Uniform1D(s) => {
                        let cv = s[k].to_f64();
                        if cv.is_finite() {
                            if kb_arr[0] < 0 {
                                kb_arr[0] = k as i32;
                            }
                            if k_base_arr[0] < 0 && cv >= base_threshold {
                                k_base_arr[0] = k as i32;
                                cc_base_val[0] = cv;
                            }
                            if k_ceil_arr[0] < 0 && cv > ceiling_threshold {
                                k_ceil_arr[0] = k as i32;
                                cc_ceil_val[0] = cv;
                            }
                        }
                        if k_base_arr[0] >= 0 && k_ceil_arr[0] >= 0 {
                            remaining = 0;
                        }
                    }
                    StridedLayout::Spatial2D(s) => {
                        if n_inner == 1 {
                            let cv = s[k].to_f64();
                            if cv.is_finite() {
                                if kb_arr[0] < 0 {
                                    kb_arr[0] = k as i32;
                                }
                                if k_base_arr[0] < 0 && cv >= base_threshold {
                                    k_base_arr[0] = k as i32;
                                    cc_base_val[0] = cv;
                                }
                                if k_ceil_arr[0] < 0 && cv > ceiling_threshold {
                                    k_ceil_arr[0] = k as i32;
                                    cc_ceil_val[0] = cv;
                                }
                            }
                            if k_base_arr[0] >= 0 && k_ceil_arr[0] >= 0 {
                                remaining = 0;
                            }
                        } else {
                            let src =
                                &s[k * n_inner + col_start..k * n_inner + col_start + tile_len];
                            for (local_j, raw) in src.iter().enumerate() {
                                let cv = raw.to_f64();
                                if !cv.is_finite() {
                                    continue;
                                }
                                if kb_arr[local_j] < 0 {
                                    kb_arr[local_j] = k as i32;
                                }
                                let prev_done =
                                    k_base_arr[local_j] >= 0 && k_ceil_arr[local_j] >= 0;
                                if k_base_arr[local_j] < 0 && cv >= base_threshold {
                                    k_base_arr[local_j] = k as i32;
                                    cc_base_val[local_j] = cv;
                                }
                                if k_ceil_arr[local_j] < 0 && cv > ceiling_threshold {
                                    k_ceil_arr[local_j] = k as i32;
                                    cc_ceil_val[local_j] = cv;
                                }
                                if !prev_done
                                    && k_base_arr[local_j] >= 0
                                    && k_ceil_arr[local_j] >= 0
                                {
                                    remaining -= 1;
                                }
                            }
                        }
                    }
                    StridedLayout::Full3D(s) => {
                        let outer_base = outer * nlev * n_inner;
                        if n_inner == 1 {
                            let cv = s[outer_base + k].to_f64();
                            if cv.is_finite() {
                                if kb_arr[0] < 0 {
                                    kb_arr[0] = k as i32;
                                }
                                if k_base_arr[0] < 0 && cv >= base_threshold {
                                    k_base_arr[0] = k as i32;
                                    cc_base_val[0] = cv;
                                }
                                if k_ceil_arr[0] < 0 && cv > ceiling_threshold {
                                    k_ceil_arr[0] = k as i32;
                                    cc_ceil_val[0] = cv;
                                }
                            }
                            if k_base_arr[0] >= 0 && k_ceil_arr[0] >= 0 {
                                remaining = 0;
                            }
                        } else {
                            let src = &s[outer_base + k * n_inner + col_start
                                ..outer_base + k * n_inner + col_start + tile_len];
                            for (local_j, raw) in src.iter().enumerate() {
                                let cv = raw.to_f64();
                                if !cv.is_finite() {
                                    continue;
                                }
                                if kb_arr[local_j] < 0 {
                                    kb_arr[local_j] = k as i32;
                                }
                                let prev_done =
                                    k_base_arr[local_j] >= 0 && k_ceil_arr[local_j] >= 0;
                                if k_base_arr[local_j] < 0 && cv >= base_threshold {
                                    k_base_arr[local_j] = k as i32;
                                    cc_base_val[local_j] = cv;
                                }
                                if k_ceil_arr[local_j] < 0 && cv > ceiling_threshold {
                                    k_ceil_arr[local_j] = k as i32;
                                    cc_ceil_val[local_j] = cv;
                                }
                                if !prev_done
                                    && k_base_arr[local_j] >= 0
                                    && k_ceil_arr[local_j] >= 0
                                {
                                    remaining -= 1;
                                }
                            }
                        }
                    }
                }
                if remaining == 0 {
                    break;
                }
            }

            for local_j in 0..tile_len {
                let col = col_start + local_j;
                let idx = offset + local_j;
                let ps_val = surface_pressure.get_f64(outer, col, n_inner);
                let zs_val = z_sfc
                    .as_ref()
                    .map_or(0.0, |zs| zs.get_f64(outer, col, n_inner));
                if !ps_val.is_finite()
                    || ps_val <= 0.0
                    || !zs_val.is_finite()
                    || kb_arr[local_j] < 0
                {
                    let nan = T::from_f64(f64::NAN);
                    base_c[idx] = nan;
                    ceil_c[idx] = nan;
                    bagl_c[idx] = nan;
                    cagl_c[idx] = nan;
                    pb_c[idx] = nan;
                    pc_c[idx] = nan;
                    continue;
                }

                let kb = kb_arr[local_j] as usize;
                let k_base = if k_base_arr[local_j] >= 0 {
                    Some(k_base_arr[local_j] as usize)
                } else {
                    None
                };
                let k_ceil = if k_ceil_arr[local_j] >= 0 {
                    Some(k_ceil_arr[local_j] as usize)
                } else {
                    None
                };
                let k_need = match (k_base, k_ceil) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (None, None) => {
                        if lcl_fallback {
                            Some(nlev - 1)
                        } else {
                            None
                        }
                    }
                };

                let Some(kn) = k_need else {
                    // Clear sky with no LCL fallback: 0 hydrostatic work
                    let nan = T::from_f64(f64::NAN);
                    base_c[idx] = nan;
                    ceil_c[idx] = nan;
                    bagl_c[idx] = nan;
                    cagl_c[idx] = nan;
                    pb_c[idx] = nan;
                    pc_c[idx] = nan;
                    continue;
                };

                // Integrate GPHPRE + GPGEO bottom-up ONLY from nlev-1 down to kn
                let mut phi_h_bot = zs_val * rg;
                let mut p_bot = ps_val;
                let mut zb = f64::NAN;
                let mut pb = f64::NAN;
                let mut zc = f64::NAN;
                let mut pc = f64::NAN;
                let mut z_below_base = f64::NAN;
                let mut p_below_base = f64::NAN;
                let mut z_below_ceil = f64::NAN;
                let mut p_below_ceil = f64::NAN;
                let mut t_bot = f64::NAN;
                let mut p_bot_full = f64::NAN;
                let mut z_bot_full = f64::NAN;

                for k in (kn..nlev).rev() {
                    let (p_top, pf_k, lnpr_k, alph_k) = hybrid_layer_hydrostatic(
                        k,
                        nlev,
                        ak,
                        bk,
                        ps_val,
                        p_bot,
                        has_zero_top,
                        top_pressure,
                        &prefix,
                    )?;
                    let t_k = match temperature {
                        Some(ref tl) => {
                            let tv = tl.get_at(outer, k, col, nlev, n_inner);
                            if tv.is_finite() {
                                tv
                            } else {
                                ppsta_t_fast_with_tc(pf_k, fast_ln_f64(pf_k), thermo)
                            }
                        }
                        None => ppsta_t_fast_with_tc(pf_k, fast_ln_f64(pf_k), thermo),
                    };
                    let r_k = if let Some(ref ql) = specific_humidity {
                        let qv = ql.get_at(outer, k, col, nlev, n_inner);
                        let q_safe = if qv.is_finite() { qv.max(0.0) } else { 0.0 };
                        gprcp_point_with(q_safe, thermo).0
                    } else {
                        thermo.rd()
                    };
                    let rt = r_k * t_k;
                    let phi_f = phi_h_bot + alph_k * rt;
                    phi_h_bot += rt * lnpr_k;
                    p_bot = p_top;
                    let z_k = phi_f * inv_rg;

                    if k == nlev - 1 {
                        t_bot = t_k;
                        p_bot_full = pf_k;
                        z_bot_full = z_k;
                    }
                    if let Some(kb_idx) = k_base {
                        if k == kb_idx + 1 {
                            z_below_base = z_k;
                            p_below_base = pf_k;
                        } else if k == kb_idx {
                            let cc_below = if interpolate && kb_idx < kb && z_below_base.is_finite()
                            {
                                cloud_cover.get_at(outer, kb_idx + 1, col, nlev, n_inner)
                            } else {
                                f64::NAN
                            };
                            if cc_below.is_finite() {
                                let denom = cc_base_val[local_j] - cc_below;
                                let w = if denom.abs() > 1.0e-12 {
                                    ((base_threshold - cc_below) / denom).clamp(0.0, 1.0)
                                } else {
                                    0.0
                                };
                                zb = z_below_base + w * (z_k - z_below_base);
                                pb = fast_exp_f64(
                                    fast_ln_f64(p_below_base)
                                        + w * (fast_ln_f64(pf_k) - fast_ln_f64(p_below_base)),
                                );
                            } else {
                                zb = z_k;
                                pb = pf_k;
                            }
                        }
                    }
                    if let Some(kc_idx) = k_ceil {
                        if k == kc_idx + 1 {
                            z_below_ceil = z_k;
                            p_below_ceil = pf_k;
                        } else if k == kc_idx {
                            let cc_below = if interpolate && kc_idx < kb && z_below_ceil.is_finite()
                            {
                                cloud_cover.get_at(outer, kc_idx + 1, col, nlev, n_inner)
                            } else {
                                f64::NAN
                            };
                            if cc_below.is_finite() {
                                let denom = cc_ceil_val[local_j] - cc_below;
                                let w = if denom.abs() > 1.0e-12 {
                                    ((ceiling_threshold - cc_below) / denom).clamp(0.0, 1.0)
                                } else {
                                    0.0
                                };
                                zc = z_below_ceil + w * (z_k - z_below_ceil);
                                pc = fast_exp_f64(
                                    fast_ln_f64(p_below_ceil)
                                        + w * (fast_ln_f64(pf_k) - fast_ln_f64(p_below_ceil)),
                                );
                            } else {
                                zc = z_k;
                                pc = pf_k;
                            }
                        }
                    }
                }

                if k_base.is_none() && lcl_fallback {
                    if let Some(ref ql) = specific_humidity {
                        let q0 = ql.get_at(outer, nlev - 1, col, nlev, n_inner);
                        let (zl, pl) =
                            lcl_from_state_with_tc(p_bot_full, t_bot, q0, z_bot_full, thermo);
                        zb = zl;
                        pb = pl;
                    }
                }

                base_c[idx] = T::from_f64(zb);
                ceil_c[idx] = T::from_f64(zc);
                bagl_c[idx] = T::from_f64(if zb.is_finite() {
                    zb - zs_val
                } else {
                    f64::NAN
                });
                cagl_c[idx] = T::from_f64(if zc.is_finite() {
                    zc - zs_val
                } else {
                    f64::NAN
                });
                pb_c[idx] = T::from_f64(pb);
                pc_c[idx] = T::from_f64(pc);
            }
            offset += tile_len;
        }
        Ok(())
    };

    if should_parallelize(total_cols * nlev) {
        let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
        out_base
            .par_chunks_mut(tile_cols)
            .zip(out_ceil.par_chunks_mut(tile_cols))
            .zip(out_base_agl.par_chunks_mut(tile_cols))
            .zip(out_ceil_agl.par_chunks_mut(tile_cols))
            .zip(out_p_base.par_chunks_mut(tile_cols))
            .zip(out_p_ceil.par_chunks_mut(tile_cols))
            .enumerate()
            .try_for_each_init(
                || WeatherTileScratch::new_hybrid_cloud(sub_tile),
                |sc, (tile_idx, (((((bc, cc), bac), cac), pbc), pcc))| {
                    run_chunk(tile_idx * tile_cols, bc, cc, bac, cac, pbc, pcc, sc)
                },
            )?;
    } else {
        let mut sc = WeatherTileScratch::new_hybrid_cloud(sub_tile);
        run_chunk(
            0,
            &mut out_base,
            &mut out_ceil,
            &mut out_base_agl,
            &mut out_ceil_agl,
            &mut out_p_base,
            &mut out_p_ceil,
            &mut sc,
        )?;
    }

    Ok(CloudBaseResult {
        cloud_base: out_base,
        ceiling: out_ceil,
        cloud_base_above_orography: out_base_agl,
        ceiling_above_orography: out_ceil_agl,
        cloud_base_pressure: Some(out_p_base),
        ceiling_pressure: Some(out_p_ceil),
    })
}

/// Diagnose cloud base and BKN ceiling height on pressure or height levels.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cloud_base_pressure<T: FullposFloat>(
    cloud_cover: StridedLayout<'_, T>,
    pressure: Option<StridedLayout<'_, T>>,
    height: Option<StridedLayout<'_, T>>,
    temperature: Option<StridedLayout<'_, T>>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    z_sfc: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    base_threshold: f64,
    ceiling_threshold: f64,
    lcl_fallback: bool,
    interpolate: bool,
) -> Result<CloudBaseResult<T>> {
    diagnose_cloud_base_pressure_impl(
        cloud_cover,
        pressure,
        height,
        temperature,
        specific_humidity,
        z_sfc,
        n_outer,
        nlev,
        n_inner,
        base_threshold,
        ceiling_threshold,
        lcl_fallback,
        interpolate,
        DefaultThermo,
    )
}

/// Diagnose cloud base and ceiling height on pressure or height levels with custom
/// [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cloud_base_pressure_with_constants<T: FullposFloat>(
    cloud_cover: StridedLayout<'_, T>,
    pressure: Option<StridedLayout<'_, T>>,
    height: Option<StridedLayout<'_, T>>,
    temperature: Option<StridedLayout<'_, T>>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    z_sfc: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    base_threshold: f64,
    ceiling_threshold: f64,
    lcl_fallback: bool,
    interpolate: bool,
    constants: &ThermodynamicConstants,
) -> Result<CloudBaseResult<T>> {
    if constants.is_default() {
        diagnose_cloud_base_pressure_impl(
            cloud_cover,
            pressure,
            height,
            temperature,
            specific_humidity,
            z_sfc,
            n_outer,
            nlev,
            n_inner,
            base_threshold,
            ceiling_threshold,
            lcl_fallback,
            interpolate,
            DefaultThermo,
        )
    } else {
        diagnose_cloud_base_pressure_impl(
            cloud_cover,
            pressure,
            height,
            temperature,
            specific_humidity,
            z_sfc,
            n_outer,
            nlev,
            n_inner,
            base_threshold,
            ceiling_threshold,
            lcl_fallback,
            interpolate,
            constants.into_custom()?,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn diagnose_cloud_base_pressure_impl<T: FullposFloat, C: ThermoConstSource>(
    cloud_cover: StridedLayout<'_, T>,
    pressure: Option<StridedLayout<'_, T>>,
    height: Option<StridedLayout<'_, T>>,
    temperature: Option<StridedLayout<'_, T>>,
    specific_humidity: Option<StridedLayout<'_, T>>,
    z_sfc: Option<SurfaceLayout<'_, T>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    base_threshold: f64,
    ceiling_threshold: f64,
    lcl_fallback: bool,
    interpolate: bool,
    thermo: C,
) -> Result<CloudBaseResult<T>> {
    if n_outer == 0 || nlev < 2 || n_inner == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "diagnose_cloud_base_pressure requires n_outer >= 1, nlev >= 2, n_inner >= 1; got ({n_outer}, {nlev}, {n_inner})"
        )));
    }
    if pressure.is_none() && height.is_none() {
        return Err(FullposError::InvalidArgument(
            "diagnose_cloud_base_pressure requires either pressure or height levels".to_string(),
        ));
    }
    if !base_threshold.is_finite() || !(0.0..=1.0).contains(&base_threshold) {
        return Err(FullposError::InvalidArgument(format!(
            "base_threshold must be in [0, 1], got {base_threshold}"
        )));
    }
    if !ceiling_threshold.is_finite() || !(0.0..=1.0).contains(&ceiling_threshold) {
        return Err(FullposError::InvalidArgument(format!(
            "ceiling_threshold must be in [0, 1], got {ceiling_threshold}"
        )));
    }
    if lcl_fallback && (pressure.is_none() || temperature.is_none() || specific_humidity.is_none())
    {
        return Err(FullposError::InvalidArgument(
            "lcl_fallback=True requires pressure, temperature, and specific_humidity".to_string(),
        ));
    }

    cloud_cover.validate(n_outer, nlev, n_inner, "cloud_cover")?;
    if let Some(ref p) = pressure {
        p.validate(n_outer, nlev, n_inner, "pressure")?;
    }
    if let Some(ref h) = height {
        h.validate(n_outer, nlev, n_inner, "height")?;
    }
    if let Some(ref t) = temperature {
        t.validate(n_outer, nlev, n_inner, "temperature")?;
    }
    if let Some(ref q) = specific_humidity {
        q.validate(n_outer, nlev, n_inner, "specific_humidity")?;
    }
    if let Some(ref zs) = z_sfc {
        zs.validate(n_outer, n_inner, "z_sfc")?;
    }

    let has_pressure = pressure.is_some();
    let has_h = height.is_some();
    let has_t = temperature.is_some();
    let has_q = specific_humidity.is_some();
    let total_cols = n_outer * n_inner;
    let mut out_base = vec![T::ZERO; total_cols];
    let mut out_ceil = vec![T::ZERO; total_cols];
    let mut out_base_agl = vec![T::ZERO; total_cols];
    let mut out_ceil_agl = vec![T::ZERO; total_cols];
    let mut out_p_base = if has_pressure {
        vec![T::ZERO; total_cols]
    } else {
        Vec::new()
    };
    let mut out_p_ceil = if has_pressure {
        vec![T::ZERO; total_cols]
    } else {
        Vec::new()
    };

    let sub_tile = fullpos_core::runtime_config::weather_sub_tile_cols();
    let run_chunk = |global_start: usize,
                     base_c: &mut [T],
                     ceil_c: &mut [T],
                     bagl_c: &mut [T],
                     cagl_c: &mut [T],
                     mut pb_c: Option<&mut [T]>,
                     mut pc_c: Option<&mut [T]>,
                     sc: &mut WeatherTileScratch|
     -> Result<()> {
        let mut offset = 0;
        while offset < base_c.len() {
            let (outer, col_start, tile_len) = tile_bounds(
                global_start + offset,
                base_c.len() - offset,
                n_inner,
                sub_tile,
            );
            cloud_cover.gather_tile_broadcast(
                outer,
                col_start,
                tile_len,
                nlev,
                n_inner,
                &mut sc.cc_tile,
            );
            if let Some(ref pl) = pressure {
                pl.gather_tile_broadcast(outer, col_start, tile_len, nlev, n_inner, &mut sc.p_tile);
            }
            if let Some(ref hl) = height {
                hl.gather_tile_broadcast(outer, col_start, tile_len, nlev, n_inner, &mut sc.h_tile);
            }
            if let Some(ref tl) = temperature {
                tl.gather_tile_broadcast(outer, col_start, tile_len, nlev, n_inner, &mut sc.t_tile);
            }
            if let Some(ref ql) = specific_humidity {
                ql.gather_tile_broadcast(outer, col_start, tile_len, nlev, n_inner, &mut sc.q_tile);
            }

            for local_j in 0..tile_len {
                let col = col_start + local_j;
                let idx = offset + local_j;
                let zs_val = z_sfc
                    .as_ref()
                    .map_or(0.0, |zs| zs.get_f64(outer, col, n_inner));
                let range = local_j * nlev..(local_j + 1) * nlev;

                let is_reversed = if has_pressure {
                    detect_reversed_descending_pressure(&sc.p_tile[range.clone()])
                } else {
                    detect_reversed_ascending_height(&sc.h_tile[range.clone()])
                };

                if is_reversed {
                    sc.cc_tile[range.clone()].reverse();
                    if has_pressure {
                        sc.p_tile[range.clone()].reverse();
                    }
                    if has_h {
                        sc.h_tile[range.clone()].reverse();
                    }
                    if has_t {
                        sc.t_tile[range.clone()].reverse();
                    }
                    if has_q {
                        sc.q_tile[range.clone()].reverse();
                    }
                }

                let cc_col = &sc.cc_tile[range.clone()];
                let mut k_top = None;
                let mut k_bot = None;
                for k in 0..nlev {
                    let valid = cc_col[k].is_finite()
                        && (!has_pressure
                            || (sc.p_tile[local_j * nlev + k].is_finite()
                                && sc.p_tile[local_j * nlev + k] > 0.0))
                        && (!has_h || sc.h_tile[local_j * nlev + k].is_finite());
                    if valid {
                        if k_top.is_none() {
                            k_top = Some(k);
                        }
                        k_bot = Some(k);
                    }
                }
                let (ka, kb) = match (k_top, k_bot) {
                    (Some(a), Some(b)) => (a, b),
                    _ => {
                        let nan = T::from_f64(f64::NAN);
                        base_c[idx] = nan;
                        ceil_c[idx] = nan;
                        bagl_c[idx] = nan;
                        cagl_c[idx] = nan;
                        if let Some(ref mut pbs) = pb_c {
                            pbs[idx] = nan;
                        }
                        if let Some(ref mut pcs) = pc_c {
                            pcs[idx] = nan;
                        }
                        continue;
                    }
                };

                let (k_base, k_ceil) =
                    find_cloud_indices(cc_col, ka, kb, base_threshold, ceiling_threshold);
                let k_need = match (k_base, k_ceil) {
                    (Some(a), Some(b)) => Some(a.min(b)),
                    (Some(a), None) => Some(a),
                    (None, Some(b)) => Some(b),
                    (None, None) => {
                        if lcl_fallback {
                            Some(kb)
                        } else {
                            None
                        }
                    }
                };

                let Some(kn) = k_need else {
                    let nan = T::from_f64(f64::NAN);
                    base_c[idx] = nan;
                    ceil_c[idx] = nan;
                    bagl_c[idx] = nan;
                    cagl_c[idx] = nan;
                    if let Some(ref mut pbs) = pb_c {
                        pbs[idx] = nan;
                    }
                    if let Some(ref mut pcs) = pc_c {
                        pcs[idx] = nan;
                    }
                    continue;
                };

                // Reconstruct z_buf only on [kn..=kb] when height is not supplied
                if has_h {
                    sc.z_buf[kn..=kb]
                        .copy_from_slice(&sc.h_tile[local_j * nlev + kn..=local_j * nlev + kb]);
                } else {
                    let p_col = &sc.p_tile[range.clone()];
                    sc.z_buf[kb] = zs_val;
                    let rd_over_g = thermo.rd() / thermo.g();
                    for k in (kn..kb).rev() {
                        if !(p_col[k].is_finite() && p_col[k] > 0.0) {
                            sc.z_buf[k] = f64::NAN;
                            break;
                        }
                        let t_lo = if has_t && sc.t_tile[local_j * nlev + k + 1].is_finite() {
                            sc.t_tile[local_j * nlev + k + 1]
                        } else {
                            ppsta_t_fast_with_tc(p_col[k + 1], fast_ln_f64(p_col[k + 1]), thermo)
                        };
                        let t_hi = if has_t && sc.t_tile[local_j * nlev + k].is_finite() {
                            sc.t_tile[local_j * nlev + k]
                        } else {
                            ppsta_t_fast_with_tc(p_col[k], fast_ln_f64(p_col[k]), thermo)
                        };
                        let tv_mean = if has_q {
                            let q_lo = sc.q_tile[local_j * nlev + k + 1];
                            let q_hi = sc.q_tile[local_j * nlev + k];
                            let ql = if q_lo.is_finite() { q_lo.max(0.0) } else { 0.0 };
                            let qh = if q_hi.is_finite() { q_hi.max(0.0) } else { 0.0 };
                            0.5 * (t_lo * (1.0 + thermo.retv() * ql)
                                + t_hi * (1.0 + thermo.retv() * qh))
                        } else {
                            0.5 * (t_lo + t_hi)
                        };
                        sc.z_buf[k] = sc.z_buf[k + 1]
                            + rd_over_g * tv_mean * fast_ln_f64(p_col[k + 1] / p_col[k]);
                    }
                }

                let mut zb = f64::NAN;
                let mut pb = f64::NAN;
                let mut zc = f64::NAN;
                let mut pc = f64::NAN;

                if let Some(kb_idx) = k_base {
                    if interpolate
                        && kb_idx < kb
                        && cc_col[kb_idx + 1].is_finite()
                        && sc.z_buf[kb_idx + 1].is_finite()
                    {
                        let denom = cc_col[kb_idx] - cc_col[kb_idx + 1];
                        let w = if denom.abs() > 1.0e-12 {
                            ((base_threshold - cc_col[kb_idx + 1]) / denom).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        zb = sc.z_buf[kb_idx + 1] + w * (sc.z_buf[kb_idx] - sc.z_buf[kb_idx + 1]);
                        if has_pressure {
                            let p0 = sc.p_tile[local_j * nlev + kb_idx + 1];
                            let p1 = sc.p_tile[local_j * nlev + kb_idx];
                            pb = fast_exp_f64(
                                fast_ln_f64(p0) + w * (fast_ln_f64(p1) - fast_ln_f64(p0)),
                            );
                        }
                    } else {
                        zb = sc.z_buf[kb_idx];
                        if has_pressure {
                            pb = sc.p_tile[local_j * nlev + kb_idx];
                        }
                    }
                } else if lcl_fallback {
                    let p0 = sc.p_tile[local_j * nlev + kb];
                    let t0 = sc.t_tile[local_j * nlev + kb];
                    let q0 = sc.q_tile[local_j * nlev + kb];
                    let (zl, pl) = lcl_from_state_with_tc(p0, t0, q0, sc.z_buf[kb], thermo);
                    zb = zl;
                    pb = pl;
                }

                if let Some(kc_idx) = k_ceil {
                    if interpolate
                        && kc_idx < kb
                        && cc_col[kc_idx + 1].is_finite()
                        && sc.z_buf[kc_idx + 1].is_finite()
                    {
                        let denom = cc_col[kc_idx] - cc_col[kc_idx + 1];
                        let w = if denom.abs() > 1.0e-12 {
                            ((ceiling_threshold - cc_col[kc_idx + 1]) / denom).clamp(0.0, 1.0)
                        } else {
                            0.0
                        };
                        zc = sc.z_buf[kc_idx + 1] + w * (sc.z_buf[kc_idx] - sc.z_buf[kc_idx + 1]);
                        if has_pressure {
                            let p0 = sc.p_tile[local_j * nlev + kc_idx + 1];
                            let p1 = sc.p_tile[local_j * nlev + kc_idx];
                            pc = fast_exp_f64(
                                fast_ln_f64(p0) + w * (fast_ln_f64(p1) - fast_ln_f64(p0)),
                            );
                        }
                    } else {
                        zc = sc.z_buf[kc_idx];
                        if has_pressure {
                            pc = sc.p_tile[local_j * nlev + kc_idx];
                        }
                    }
                }

                base_c[idx] = T::from_f64(zb);
                ceil_c[idx] = T::from_f64(zc);
                bagl_c[idx] = T::from_f64(if zb.is_finite() {
                    zb - zs_val
                } else {
                    f64::NAN
                });
                cagl_c[idx] = T::from_f64(if zc.is_finite() {
                    zc - zs_val
                } else {
                    f64::NAN
                });
                if let Some(ref mut pbs) = pb_c {
                    pbs[idx] = T::from_f64(pb);
                }
                if let Some(ref mut pcs) = pc_c {
                    pcs[idx] = T::from_f64(pc);
                }
            }
            offset += tile_len;
        }
        Ok(())
    };

    if should_parallelize(total_cols * nlev) {
        let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
        if has_pressure {
            out_base
                .par_chunks_mut(tile_cols)
                .zip(out_ceil.par_chunks_mut(tile_cols))
                .zip(out_base_agl.par_chunks_mut(tile_cols))
                .zip(out_ceil_agl.par_chunks_mut(tile_cols))
                .zip(out_p_base.par_chunks_mut(tile_cols))
                .zip(out_p_ceil.par_chunks_mut(tile_cols))
                .enumerate()
                .try_for_each_init(
                    || {
                        WeatherTileScratch::new_pressure_cloud(
                            nlev, true, has_h, has_t, has_q, sub_tile,
                        )
                    },
                    |sc, (tile_idx, (((((bc, cc), bac), cac), pbc), pcc))| {
                        run_chunk(
                            tile_idx * tile_cols,
                            bc,
                            cc,
                            bac,
                            cac,
                            Some(pbc),
                            Some(pcc),
                            sc,
                        )
                    },
                )?;
        } else {
            out_base
                .par_chunks_mut(tile_cols)
                .zip(out_ceil.par_chunks_mut(tile_cols))
                .zip(out_base_agl.par_chunks_mut(tile_cols))
                .zip(out_ceil_agl.par_chunks_mut(tile_cols))
                .enumerate()
                .try_for_each_init(
                    || {
                        WeatherTileScratch::new_pressure_cloud(
                            nlev, false, has_h, has_t, has_q, sub_tile,
                        )
                    },
                    |sc, (tile_idx, (((bc, cc), bac), cac))| {
                        run_chunk(tile_idx * tile_cols, bc, cc, bac, cac, None, None, sc)
                    },
                )?;
        }
    } else if has_pressure {
        let mut sc =
            WeatherTileScratch::new_pressure_cloud(nlev, true, has_h, has_t, has_q, sub_tile);
        run_chunk(
            0,
            &mut out_base,
            &mut out_ceil,
            &mut out_base_agl,
            &mut out_ceil_agl,
            Some(&mut out_p_base),
            Some(&mut out_p_ceil),
            &mut sc,
        )?;
    } else {
        let mut sc =
            WeatherTileScratch::new_pressure_cloud(nlev, false, has_h, has_t, has_q, sub_tile);
        run_chunk(
            0,
            &mut out_base,
            &mut out_ceil,
            &mut out_base_agl,
            &mut out_ceil_agl,
            None,
            None,
            &mut sc,
        )?;
    }

    Ok(CloudBaseResult {
        cloud_base: out_base,
        ceiling: out_ceil,
        cloud_base_above_orography: out_base_agl,
        ceiling_above_orography: out_ceil_agl,
        cloud_base_pressure: if has_pressure { Some(out_p_base) } else { None },
        ceiling_pressure: if has_pressure { Some(out_p_ceil) } else { None },
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hydrostatic::{gpgeo, gphpre};
    use fullpos_core::constants::RG;

    #[test]
    fn test_fpz0_inversions_and_subfreezing() {
        let p = [60000.0_f64, 70000.0, 80000.0, 90000.0, 100000.0];
        let z = [4000.0_f64, 3000.0, 2000.0, 1000.0, 0.0];
        let mut t = vec![0.0_f64; 5 * 2];
        let c0 = [263.15, 269.15, 276.15, 271.15, 278.15];
        let c1 = [253.15, 258.15, 263.15, 268.15, 271.15];
        for k in 0..5 {
            t[k * 2] = c0[k];
            t[k * 2 + 1] = c1[k];
        }
        let hi = diagnose_freezing_level_pressure(
            StridedLayout::Full3D(&t),
            StridedLayout::Uniform1D(&p),
            Some(StridedLayout::Uniform1D(&z)),
            None,
            None,
            1,
            5,
            2,
            273.15,
            FreezingCrossingMode::Highest,
            SubfreezingMode::Nan,
        )
        .unwrap();
        assert!((hi.height[0] - (2000.0 + 3000.0 / 7.0)).abs() < 1.0e-9);
        assert!(hi.height[1].is_nan());

        let lo = diagnose_freezing_level_pressure(
            StridedLayout::Full3D(&t),
            StridedLayout::Uniform1D(&p),
            Some(StridedLayout::Uniform1D(&z)),
            None,
            None,
            1,
            5,
            2,
            273.15,
            FreezingCrossingMode::Lowest,
            SubfreezingMode::Surface,
        )
        .unwrap();
        assert!((lo.height[0] - 5000.0 / 7.0).abs() < 1.0e-9);
        assert!((lo.height[1] - 0.0).abs() < 1.0e-12);
        assert!((lo.pressure[1] - 100000.0).abs() < 1.0e-12);
    }

    #[test]
    fn test_fpz0_hybrid_matches_full_gpgeo_to_1e12() {
        let ak = [100.0_f64, 5000.0, 20000.0, 30000.0, 15000.0, 0.0];
        let bk = [0.0_f64, 0.0, 0.1, 0.4, 0.75, 1.0];
        let sp = [101325.0_f64];
        let t = [220.0_f64, 245.0, 265.0, 278.0, 290.0];
        let q = [1e-5_f64, 5e-4, 2e-3, 6e-3, 1.2e-2];
        let zs = [250.0_f64];
        let hp = gphpre(&ak, &bk, &sp).unwrap();
        let rgas: Vec<f64> = q
            .iter()
            .map(|&qv| gprcp_point_with(qv, DefaultThermo).0)
            .collect();
        let gp = gpgeo(&t, &rgas, &hp, &[zs[0] * RG]).unwrap();
        let z_full: Vec<f64> = gp.phi_full.iter().map(|&phi| phi / RG).collect();
        let w = (273.15 - t[2]) / (t[3] - t[2]);
        let z_ref = z_full[2] + w * (z_full[3] - z_full[2]);
        let p_ref = (hp.presf[2].ln() + w * (hp.presf[3].ln() - hp.presf[2].ln())).exp();

        let res = diagnose_freezing_level_hybrid(
            StridedLayout::Full3D(&t),
            Some(StridedLayout::Full3D(&q)),
            &ak,
            &bk,
            SurfaceLayout::Full2D(&sp),
            Some(SurfaceLayout::Full2D(&zs)),
            1,
            5,
            1,
            273.15,
            FreezingCrossingMode::Highest,
            SubfreezingMode::Nan,
        )
        .unwrap();
        assert!((res.height[0] - z_ref).abs() < 1.0e-10);
        assert!((res.pressure[0] - p_ref).abs() < 1.0e-7);
    }

    #[test]
    fn test_fpgust_bounds_and_convective_boost() {
        let u10 = [0.0_f64, 10.0, 20.0];
        let v10 = [0.0_f64, 0.0, 0.0];
        let ustar = [0.0_f64, 0.5, 0.8];
        let u850 = [10.0_f64, 25.0, 30.0];
        let u950 = [10.0_f64, 10.0, 15.0];
        let cp = [0.0_f64, 1.0e-3, 0.0];
        let g = diagnose_wind_gust(
            &u10,
            Some(&v10),
            Some(&ustar),
            None,
            None,
            None,
            None,
            Some(&u850),
            None,
            Some(&u950),
            None,
            Some(&cp),
            7.71,
            0.6,
            1000.0,
            0.03,
            0.0,
            0.0,
        )
        .unwrap();
        assert_eq!(g[0], 0.0);
        assert!((g[1] - (10.0 + 7.71 * 0.5 + 0.6 * 15.0)).abs() < 1.0e-12);
        assert!((g[2] - (20.0 + 7.71 * 0.8)).abs() < 1.0e-12);
        for i in 0..3 {
            assert!(g[i] >= u10[i]);
        }
    }

    #[test]
    fn test_ptype_wmo_codes_and_wet_bulb() {
        let p = [50000.0_f64, 70000.0, 75000.0, 85000.0, 92500.0, 100000.0];
        let t_rain = [258.15, 274.15, 277.15, 281.15, 284.15, 287.15];
        let t_fzra = [258.15, 272.15, 275.65, 277.15, 270.65, 271.15];
        let t_snow = [248.15, 261.15, 264.15, 267.15, 269.15, 271.15];
        let t_ipel = [257.15, 271.15, 275.65, 267.15, 264.15, 264.65];
        let mut t = Vec::with_capacity(24);
        t.extend_from_slice(&t_rain);
        t.extend_from_slice(&t_fzra);
        t.extend_from_slice(&t_snow);
        t.extend_from_slice(&t_ipel);
        let out = diagnose_precipitation_type_pressure(
            StridedLayout::Full3D(&t),
            StridedLayout::Uniform1D(&p),
            None,
            None,
            None,
            4,
            6,
            1,
            true,
            0.0,
        )
        .unwrap();
        assert_eq!(out, vec![1, 3, 5, 8]);
    }

    #[test]
    fn test_cloud_base_and_lcl_fallback() {
        let z = [4000.0_f64, 2500.0, 1200.0, 500.0];
        let p = [61600.0_f64, 74700.0, 87700.0, 95500.0];
        let cc = [0.0, 0.75, 0.20, 0.0, 0.0, 0.0, 0.0, 0.0];
        let t = [260.0, 270.0, 280.0, 288.0, 260.0, 270.0, 280.0, 288.0];
        let q = [1e-3, 3e-3, 6e-3, 8e-3, 1e-3, 3e-3, 6e-3, 8e-3];
        let res = diagnose_cloud_base_pressure(
            StridedLayout::Full3D(&cc),
            Some(StridedLayout::Uniform1D(&p)),
            Some(StridedLayout::Uniform1D(&z)),
            Some(StridedLayout::Full3D(&t)),
            Some(StridedLayout::Full3D(&q)),
            None,
            2,
            4,
            1,
            0.01,
            0.5,
            true,
            false,
        )
        .unwrap();
        assert!((res.cloud_base[0] - 1200.0).abs() < 1.0e-12);
        assert!((res.ceiling[0] - 2500.0).abs() < 1.0e-12);
        assert!(res.cloud_base[1].is_finite() && res.cloud_base[1] > 500.0);
        assert!(res.ceiling[1].is_nan());
    }

    #[test]
    fn test_bottom_to_top_terrain_masked_nan_endpoints() {
        // Reversed bottom-to-top pressure grid with terrain-masked NaN at lowest level (index 0)
        let p = [f64::NAN, 92500.0, 85000.0, 70000.0, 50000.0];
        let z = [f64::NAN, 750.0, 1500.0, 3000.0, 5500.0];
        let t_rain = [f64::NAN, 285.15, 279.15, 269.15, 255.15];
        let cc = [f64::NAN, 0.0, 0.2, 0.8, 0.0];

        let pt = diagnose_precipitation_type_pressure(
            StridedLayout::Full3D(&t_rain),
            StridedLayout::Full3D(&p),
            None,
            None,
            None,
            1,
            5,
            1,
            true,
            0.0,
        )
        .unwrap();
        assert_eq!(pt[0], 1);

        let cb = diagnose_cloud_base_pressure(
            StridedLayout::Full3D(&cc),
            Some(StridedLayout::Full3D(&p)),
            Some(StridedLayout::Full3D(&z)),
            None,
            None,
            None,
            1,
            5,
            1,
            0.01,
            0.5,
            false,
            false,
        )
        .unwrap();
        assert!((cb.cloud_base[0] - 1500.0).abs() < 1.0e-12);
        assert!((cb.ceiling[0] - 3000.0).abs() < 1.0e-12);

        // Multi-inversion reversed profile with masked index 0:
        // Valid heights [750, 1500, 3000, 5500] with T = [+5C, -2C, +3C, -7C]
        let t_inv = [f64::NAN, 278.15, 271.15, 276.15, 266.15];
        let fz_hi = diagnose_freezing_level_pressure(
            StridedLayout::Full3D(&t_inv),
            StridedLayout::Full3D(&p),
            Some(StridedLayout::Full3D(&z)),
            None,
            None,
            1,
            5,
            1,
            273.15,
            FreezingCrossingMode::Highest,
            SubfreezingMode::Nan,
        )
        .unwrap();
        let fz_lo = diagnose_freezing_level_pressure(
            StridedLayout::Full3D(&t_inv),
            StridedLayout::Full3D(&p),
            Some(StridedLayout::Full3D(&z)),
            None,
            None,
            1,
            5,
            1,
            273.15,
            FreezingCrossingMode::Lowest,
            SubfreezingMode::Nan,
        )
        .unwrap();
        // Highest in [3000 (+3), 5500 (-7)] -> 3000 + 0.3 * 2500 = 3750 m
        assert!((fz_hi.height[0] - 3750.0).abs() < 1.0e-9);
        // Lowest in [750 (+5), 1500 (-2)] -> 750 + (5/7) * 750 = 1285.714... m
        assert!((fz_lo.height[0] - (750.0 + 3750.0 / 7.0)).abs() < 1.0e-9);
    }

    #[test]
    fn test_multi_tile_sequential_strided_600_cols() {
        let ncol = 600;
        let nlev = 6;
        let p = [50000.0_f64, 65000.0, 75000.0, 85000.0, 92500.0, 100000.0];
        let mut t = vec![0.0_f64; nlev * ncol];
        let profile = [258.15, 268.15, 273.15, 279.15, 284.15, 289.15];
        for k in 0..nlev {
            for j in 0..ncol {
                t[k * ncol + j] = profile[k];
            }
        }
        let fz = diagnose_freezing_level_pressure(
            StridedLayout::Full3D(&t),
            StridedLayout::Uniform1D(&p),
            None,
            None,
            None,
            1,
            nlev,
            ncol,
            273.15,
            FreezingCrossingMode::Highest,
            SubfreezingMode::Nan,
        )
        .unwrap();
        assert_eq!(fz.pressure.len(), ncol);
        for &pv in &fz.pressure {
            assert!((pv - 75000.0).abs() < 1.0e-9);
        }
    }
}
