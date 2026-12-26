//! Pure-Rust ECMWF OpenIFS CY50R1 surface-layer blending and height wind interpolation.
//!
//! Implements:
//! - `vdfvint.F90`: linear-in-geopotential height wind interpolation (`diagnose_height_wind_*`)
//! - `vdffblend.F90`: blending-height wind speed with optional ocean surface currents
//!   (`diagnose_blending_wind_*`)

use fullpos_core::thermo_constants::{
    resolve_custom_thermo, use_default_thermo, DefaultThermo, ThermoConstSource,
    ThermodynamicConstants,
};
use fullpos_core::{FullposError, FullposFloat, Result};
use rayon::prelude::*;

use crate::convection::{adaptive_tile_plan, verify_all_lens, verify_len, verify_nlev_min};
use crate::execution::{validate_top_down_field, VerticalOrder};

/// Default small-planet gravity scaling factor (`YOMDYNCORE::RPLRG`).
pub const DEFAULT_RPLRG: f64 = 1.0;

/// Validated runtime constants for OpenIFS CY50R1 surface-layer blending and height
/// wind interpolation (`VDFVINT`, `VDFFBLEND`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceBlendingConstants {
    /// Small-planet gravity scaling factor (`YOMDYNCORE::RPLRG`, default `1.0`).
    pub rplrg: f64,
}

const DEFAULT_SURFACE_BLENDING_CONSTANTS: SurfaceBlendingConstants = SurfaceBlendingConstants {
    rplrg: DEFAULT_RPLRG,
};

impl Default for SurfaceBlendingConstants {
    #[inline]
    fn default() -> Self {
        DEFAULT_SURFACE_BLENDING_CONSTANTS
    }
}

impl SurfaceBlendingConstants {
    /// Validate that all surface-blending constants are finite and strictly positive.
    pub fn validate(&self) -> Result<()> {
        if !self.rplrg.is_finite() || self.rplrg <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "SurfaceBlendingConstants.rplrg must be finite and positive, got {}",
                self.rplrg
            )));
        }
        Ok(())
    }

    /// Return `true` when every field equals the OpenIFS CY50R1 default bit-for-bit.
    #[inline]
    pub fn is_default(&self) -> bool {
        *self == DEFAULT_SURFACE_BLENDING_CONSTANTS
    }
}

trait BlendingConstSource: Copy + Sync {
    fn rplrg(self) -> f64;
}

#[derive(Debug, Clone, Copy)]
struct DefaultBlending;

impl BlendingConstSource for DefaultBlending {
    #[inline(always)]
    fn rplrg(self) -> f64 {
        DEFAULT_RPLRG
    }
}

#[derive(Debug, Clone, Copy)]
struct CustomBlending {
    rplrg: f64,
}

impl BlendingConstSource for CustomBlending {
    #[inline(always)]
    fn rplrg(self) -> f64 {
        self.rplrg
    }
}

#[inline]
fn use_default_blending(blending_constants: Option<&SurfaceBlendingConstants>) -> bool {
    match blending_constants {
        Some(c) => c.is_default(),
        None => true,
    }
}

#[inline]
fn resolve_custom_blending(
    blending_constants: Option<&SurfaceBlendingConstants>,
) -> Result<CustomBlending> {
    let c = blending_constants.copied().unwrap_or_default();
    c.validate()?;
    Ok(CustomBlending { rplrg: c.rplrg })
}

macro_rules! dispatch_blending {
    ($constants:expr, $blending_constants:expr, |$tc:ident, $bc:ident| $body:expr) => {{
        if use_default_thermo($constants) && use_default_blending($blending_constants) {
            let $tc = DefaultThermo;
            let $bc = DefaultBlending;
            $body
        } else {
            let $tc = resolve_custom_thermo($constants)?;
            let $bc = resolve_custom_blending($blending_constants)?;
            $body
        }
    }};
}

/// Target height specification for `VDFVINT` batch interpolation.
#[derive(Debug, Clone, Copy)]
pub enum HeightTarget<'a, T: FullposFloat> {
    /// Uniform target height `[m]` applied to all columns with zero allocation.
    Scalar(f64),
    /// Per-column target height `[m]` slice of length `ncol`.
    Column(&'a [T]),
}

/// Output of `diagnose_height_wind_batch*` (`VDFVINT`).
#[derive(Debug, Clone, PartialEq)]
pub struct HeightWindBatch<T: FullposFloat> {
    /// Interpolated zonal wind `u_z` `[m s-1]` at target height, shape `(ncol,)`.
    pub u_z: Vec<T>,
    /// Interpolated meridional wind `v_z` `[m s-1]` at target height, shape `(ncol,)`.
    pub v_z: Vec<T>,
}

/// Check that every `(u, v, geopotential)` element in a column is finite.
#[inline]
fn column_is_finite<T: FullposFloat>(
    u: &[T],
    v: &[T],
    geop: &[T],
    nlev: usize,
    ncol: usize,
    j: usize,
) -> bool {
    for k in 0..nlev {
        let idx = k * ncol + j;
        if !u[idx].to_f64().is_finite()
            || !v[idx].to_f64().is_finite()
            || !geop[idx].to_f64().is_finite()
        {
            return false;
        }
    }
    true
}

/// Bottom-up search (`JK = KLEV, 2, -1`) matching `vdfvint.F90` and `vdffblend.F90`:
/// finds the first bracket with `geop[k] <= target_geop < geop[k - 1]` and returns
/// linearly interpolated `(u, v)`, or `None` when `target_geop` lies outside column bounds.
#[inline]
fn interp_wind_at_geopotential<T: FullposFloat>(
    u: &[T],
    v: &[T],
    geop: &[T],
    nlev: usize,
    ncol: usize,
    j: usize,
    target_geop: f64,
) -> Option<(f64, f64)> {
    for k in (1..nlev).rev() {
        let idx_lo = k * ncol + j;
        let idx_hi = (k - 1) * ncol + j;
        let g_lo = geop[idx_lo].to_f64();
        let g_hi = geop[idx_hi].to_f64();
        if target_geop < g_hi && target_geop >= g_lo {
            let denom = g_hi - g_lo;
            let w_hi = target_geop - g_lo;
            let w_lo = g_hi - target_geop;
            let uz = (u[idx_hi].to_f64() * w_hi + u[idx_lo].to_f64() * w_lo) / denom;
            let vz = (v[idx_hi].to_f64() * w_hi + v[idx_lo].to_f64() * w_lo) / denom;
            return Some((uz, vz));
        }
    }
    None
}

#[inline]
fn vdfvint_col<T: FullposFloat, C: ThermoConstSource, B: BlendingConstSource>(
    u: &[T],
    v: &[T],
    geop: &[T],
    height_m: f64,
    nlev: usize,
    ncol: usize,
    j: usize,
    tc: C,
    bc: B,
) -> (f64, f64) {
    if !height_m.is_finite() || !column_is_finite(u, v, geop, nlev, ncol, j) {
        return (f64::NAN, f64::NAN);
    }
    let zzr = height_m * (tc.g() / bc.rplrg());
    interp_wind_at_geopotential(u, v, geop, nlev, ncol, j, zzr).unwrap_or((f64::NAN, f64::NAN))
}

#[inline]
fn vdffblend_col<T: FullposFloat, C: ThermoConstSource>(
    u: &[T],
    v: &[T],
    geop: &[T],
    pblend: f64,
    u_curr: f64,
    v_curr: f64,
    nlev: usize,
    ncol: usize,
    j: usize,
    tc: C,
) -> f64 {
    if !pblend.is_finite()
        || !u_curr.is_finite()
        || !v_curr.is_finite()
        || !column_is_finite(u, v, geop, nlev, ncol, j)
    {
        return f64::NAN;
    }
    let bot_idx = (nlev - 1) * ncol + j;
    let g_bot = geop[bot_idx].to_f64();
    let target_geop = pblend * tc.g();
    let mut fblend = f64::NAN;
    let zblendr = if target_geop < g_bot {
        let zuu = u[bot_idx].to_f64() - u_curr;
        let zvv = v[bot_idx].to_f64() - v_curr;
        fblend = (zuu * zuu + zvv * zvv).sqrt();
        g_bot
    } else {
        target_geop
    };
    if let Some((zuu, zvv)) = interp_wind_at_geopotential(u, v, geop, nlev, ncol, j, zblendr) {
        let du = zuu - u_curr;
        let dv = zvv - v_curr;
        fblend = (du * du + dv * dv).sqrt();
    }
    fblend
}

/// Interpolate `(u, v)` wind components at `height_m` \[m\] for a single 1D column (`VDFVINT`).
///
/// Levels are ordered top-to-bottom (`0..nlev`). Returns `(NaN, NaN)` when `height_m`
/// lies outside `[geopotential[nlev - 1], geopotential[0]) * rplrg / g` or when inputs
/// are non-finite.
pub fn diagnose_height_wind_point(
    u: &[f64],
    v: &[f64],
    geopotential: &[f64],
    height_m: f64,
    constants: Option<&ThermodynamicConstants>,
) -> Result<(f64, f64)> {
    diagnose_height_wind_point_with_constants(u, v, geopotential, height_m, constants, None)
}

/// Interpolate `(u, v)` wind components at `height_m` \[m\] for a single 1D column (`VDFVINT`)
/// with custom [`ThermodynamicConstants`] and [`SurfaceBlendingConstants`].
pub fn diagnose_height_wind_point_with_constants(
    u: &[f64],
    v: &[f64],
    geopotential: &[f64],
    height_m: f64,
    constants: Option<&ThermodynamicConstants>,
    blending_constants: Option<&SurfaceBlendingConstants>,
) -> Result<(f64, f64)> {
    let nlev = u.len();
    verify_nlev_min("diagnose_height_wind", nlev, 1)?;
    verify_all_lens(&[("v", v), ("geopotential", geopotential)], nlev)?;
    validate_top_down_field(
        "diagnose_height_wind",
        "geopotential",
        geopotential,
        nlev,
        1,
        VerticalOrder::Geopotential,
    )?;
    dispatch_blending!(constants, blending_constants, |tc, bc| {
        Ok(vdfvint_col(
            u,
            v,
            geopotential,
            height_m,
            nlev,
            1,
            0,
            tc,
            bc,
        ))
    })
}

/// Batch linear-in-geopotential height wind interpolation (`VDFVINT`) over `(nlev, ncol)` columns.
///
/// Returns `NaN` for columns where the target height falls outside `[geopotential[nlev-1], geopotential[0])`
/// or where any column input is non-finite.
pub fn diagnose_height_wind_batch<T: FullposFloat>(
    u: &[T],
    v: &[T],
    geopotential: &[T],
    height: HeightTarget<'_, T>,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
) -> Result<HeightWindBatch<T>> {
    diagnose_height_wind_batch_with_constants(
        u,
        v,
        geopotential,
        height,
        nlev,
        ncol,
        constants,
        None,
    )
}

/// Batch linear-in-geopotential height wind interpolation (`VDFVINT`) with custom
/// [`ThermodynamicConstants`] and [`SurfaceBlendingConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_height_wind_batch_with_constants<T: FullposFloat>(
    u: &[T],
    v: &[T],
    geopotential: &[T],
    height: HeightTarget<'_, T>,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    blending_constants: Option<&SurfaceBlendingConstants>,
) -> Result<HeightWindBatch<T>> {
    verify_nlev_min("diagnose_height_wind", nlev, 1)?;
    let n_full = nlev
        .checked_mul(ncol)
        .ok_or_else(|| FullposError::InvalidArgument("nlev * ncol overflows usize".into()))?;
    verify_all_lens(
        &[("u", u), ("v", v), ("geopotential", geopotential)],
        n_full,
    )?;
    if let HeightTarget::Column(h_col) = height {
        verify_len("height_m", h_col, ncol)?;
    }
    validate_top_down_field(
        "diagnose_height_wind",
        "geopotential",
        geopotential,
        nlev,
        ncol,
        VerticalOrder::Geopotential,
    )?;

    let mut out = HeightWindBatch {
        u_z: vec![T::ZERO; ncol],
        v_z: vec![T::ZERO; ncol],
    };

    dispatch_blending!(constants, blending_constants, |tc, bc| {
        if ncol == 0 {
            return Ok(out);
        }
        let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
        let run_tile = |(tile_idx, (uz_tile, vz_tile)): (usize, (&mut [T], &mut [T]))| {
            let start = tile_idx * tile_cols;
            for lj in 0..uz_tile.len() {
                let j = start + lj;
                let h_val = match height {
                    HeightTarget::Scalar(s) => s,
                    HeightTarget::Column(h_col) => h_col[j].to_f64(),
                };
                let (uz, vz) = vdfvint_col(u, v, geopotential, h_val, nlev, ncol, j, tc, bc);
                uz_tile[lj] = T::from_f64(uz);
                vz_tile[lj] = T::from_f64(vz);
            }
        };
        if par {
            out.u_z
                .par_chunks_mut(tile_cols)
                .zip(out.v_z.par_chunks_mut(tile_cols))
                .enumerate()
                .for_each(run_tile);
        } else {
            out.u_z
                .chunks_mut(tile_cols)
                .zip(out.v_z.chunks_mut(tile_cols))
                .enumerate()
                .for_each(run_tile);
        }
        Ok(out)
    })
}

/// Compute blending-height wind speed (`VDFFBLEND`) for a single 1D column.
///
/// Levels are ordered top-to-bottom (`0..nlev`). Clamps to the lowest model level when
/// `blending_height * g < geopotential[nlev - 1]`; returns `NaN` if `blending_height * g >= geopotential[0]`
/// (when `nlev >= 2` or `blending_height * g >= geopotential[0]`) or if inputs are non-finite.
pub fn diagnose_blending_wind_point(
    u: &[f64],
    v: &[f64],
    geopotential: &[f64],
    blending_height: f64,
    u_curr: f64,
    v_curr: f64,
    constants: Option<&ThermodynamicConstants>,
) -> Result<f64> {
    diagnose_blending_wind_point_with_constants(
        u,
        v,
        geopotential,
        blending_height,
        u_curr,
        v_curr,
        constants,
        None,
    )
}

/// Compute blending-height wind speed (`VDFFBLEND`) for a single 1D column with custom constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_blending_wind_point_with_constants(
    u: &[f64],
    v: &[f64],
    geopotential: &[f64],
    blending_height: f64,
    u_curr: f64,
    v_curr: f64,
    constants: Option<&ThermodynamicConstants>,
    blending_constants: Option<&SurfaceBlendingConstants>,
) -> Result<f64> {
    let nlev = u.len();
    verify_nlev_min("diagnose_blending_wind", nlev, 1)?;
    verify_all_lens(&[("v", v), ("geopotential", geopotential)], nlev)?;
    validate_top_down_field(
        "diagnose_blending_wind",
        "geopotential",
        geopotential,
        nlev,
        1,
        VerticalOrder::Geopotential,
    )?;
    dispatch_blending!(constants, blending_constants, |tc, _bc| {
        Ok(vdffblend_col(
            u,
            v,
            geopotential,
            blending_height,
            u_curr,
            v_curr,
            nlev,
            1,
            0,
            tc,
        ))
    })
}

/// Batch blending-height wind speed (`VDFFBLEND`) over `(nlev, ncol)` columns.
///
/// Optional ocean surface currents `u_curr`, `v_curr` default to `0.0` when `None`.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_blending_wind_batch<T: FullposFloat>(
    u: &[T],
    v: &[T],
    geopotential: &[T],
    blending_height: HeightTarget<'_, T>,
    u_curr: Option<&[T]>,
    v_curr: Option<&[T]>,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
) -> Result<Vec<T>> {
    diagnose_blending_wind_batch_with_constants(
        u,
        v,
        geopotential,
        blending_height,
        u_curr,
        v_curr,
        nlev,
        ncol,
        constants,
        None,
    )
}

/// Batch blending-height wind speed (`VDFFBLEND`) with custom [`ThermodynamicConstants`] and
/// [`SurfaceBlendingConstants`].
#[allow(clippy::too_many_arguments)]
pub fn diagnose_blending_wind_batch_with_constants<T: FullposFloat>(
    u: &[T],
    v: &[T],
    geopotential: &[T],
    blending_height: HeightTarget<'_, T>,
    u_curr: Option<&[T]>,
    v_curr: Option<&[T]>,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    blending_constants: Option<&SurfaceBlendingConstants>,
) -> Result<Vec<T>> {
    verify_nlev_min("diagnose_blending_wind", nlev, 1)?;
    let n_full = nlev
        .checked_mul(ncol)
        .ok_or_else(|| FullposError::InvalidArgument("nlev * ncol overflows usize".into()))?;
    verify_all_lens(
        &[("u", u), ("v", v), ("geopotential", geopotential)],
        n_full,
    )?;
    if let HeightTarget::Column(b_col) = blending_height {
        verify_len("blending_height", b_col, ncol)?;
    }
    if let Some(uc) = u_curr {
        verify_len("u_curr", uc, ncol)?;
    }
    if let Some(vc) = v_curr {
        verify_len("v_curr", vc, ncol)?;
    }
    validate_top_down_field(
        "diagnose_blending_wind",
        "geopotential",
        geopotential,
        nlev,
        ncol,
        VerticalOrder::Geopotential,
    )?;

    let mut out = vec![T::ZERO; ncol];
    dispatch_blending!(constants, blending_constants, |tc, _bc| {
        if ncol == 0 {
            return Ok(out);
        }
        let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
        let run_tile = |(tile_idx, out_tile): (usize, &mut [T])| {
            let start = tile_idx * tile_cols;
            for (lj, dst) in out_tile.iter_mut().enumerate() {
                let j = start + lj;
                let b_val = match blending_height {
                    HeightTarget::Scalar(s) => s,
                    HeightTarget::Column(b_col) => b_col[j].to_f64(),
                };
                let uc = u_curr.map_or(0.0, |s| s[j].to_f64());
                let vc = v_curr.map_or(0.0, |s| s[j].to_f64());
                let fblend = vdffblend_col(u, v, geopotential, b_val, uc, vc, nlev, ncol, j, tc);
                *dst = T::from_f64(fblend);
            }
        };
        if par {
            out.par_chunks_mut(tile_cols).enumerate().for_each(run_tile);
        } else {
            out.chunks_mut(tile_cols).enumerate().for_each(run_tile);
        }
        Ok(out)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use fullpos_core::constants::RG;

    #[test]
    fn surface_blending_constants_validation_and_defaults() {
        let def = SurfaceBlendingConstants::default();
        assert!(def.is_default());
        assert_eq!(def.rplrg, 1.0);
        assert!(def.validate().is_ok());

        for bad in [
            SurfaceBlendingConstants { rplrg: 0.0 },
            SurfaceBlendingConstants { rplrg: -1.0 },
            SurfaceBlendingConstants { rplrg: f64::NAN },
            SurfaceBlendingConstants {
                rplrg: f64::INFINITY,
            },
        ] {
            assert!(bad.validate().is_err());
        }
    }

    #[test]
    fn vdfvint_exact_linear_interpolation_and_bounds() {
        // 3 levels (top to bottom): 300 m, 150 m, 10 m
        let z = [300.0_f64, 150.0, 10.0];
        let geop = [z[0] * RG, z[1] * RG, z[2] * RG];
        let u = [15.0_f64, 9.0, 3.0];
        let v = [-6.0_f64, 0.0, 4.0];

        // Target 80 m -> linearly between level 1 (150 m) and level 2 (10 m)
        let (uz, vz) = diagnose_height_wind_point(&u, &v, &geop, 80.0, None).unwrap();
        let w = (80.0 - 10.0) / (150.0 - 10.0);
        assert!((uz - (9.0 * w + 3.0 * (1.0 - w))).abs() < 1e-13);
        assert!((vz - (0.0 * w + 4.0 * (1.0 - w))).abs() < 1e-13);

        // Exact lower level boundary (10 m) hits >= geop[2]
        let (uz_lo, vz_lo) = diagnose_height_wind_point(&u, &v, &geop, 10.0, None).unwrap();
        assert!((uz_lo - 3.0).abs() < 1e-14);
        assert!((vz_lo - 4.0).abs() < 1e-14);

        // Below lowest level and at/above top level return NaN
        let (uz_below, vz_below) = diagnose_height_wind_point(&u, &v, &geop, 5.0, None).unwrap();
        assert!(uz_below.is_nan() && vz_below.is_nan());
        let (uz_top, vz_top) = diagnose_height_wind_point(&u, &v, &geop, 300.0, None).unwrap();
        assert!(uz_top.is_nan() && vz_top.is_nan());

        // Custom rplrg = 2.0 halves target geopotential -> 160 m at rplrg=2 matches 80 m at rplrg=1
        let bc = SurfaceBlendingConstants {
            rplrg: 2.0,
            ..SurfaceBlendingConstants::default()
        };
        let (uz_c, vz_c) =
            diagnose_height_wind_point_with_constants(&u, &v, &geop, 160.0, None, Some(&bc))
                .unwrap();
        assert!((uz_c - uz).abs() < 1e-13);
        assert!((vz_c - vz).abs() < 1e-13);
    }

    #[test]
    fn vdffblend_interpolation_clamp_currents_and_nan() {
        let z = [200.0_f64, 60.0, 15.0];
        let geop = [z[0] * RG, z[1] * RG, z[2] * RG];
        let u = [12.0_f64, 6.0, 2.0];
        let v = [8.0_f64, 4.0, 1.0];

        // Below lowest model level (5 m < 15 m): clamps to level 2 minus ocean currents
        let fb_low = diagnose_blending_wind_point(&u, &v, &geop, 5.0, 0.5, -0.25, None).unwrap();
        let exp_low = ((2.0_f64 - 0.5).powi(2) + (1.0_f64 + 0.25).powi(2)).sqrt();
        assert!((fb_low - exp_low).abs() < 1e-13);

        // Inside bracket (40 m between 15 m and 60 m)
        let fb_mid = diagnose_blending_wind_point(&u, &v, &geop, 40.0, 0.5, -0.25, None).unwrap();
        let w = (40.0 - 15.0) / (60.0 - 15.0);
        let zuu = 6.0 * w + 2.0 * (1.0 - w);
        let zvv = 4.0 * w + 1.0 * (1.0 - w);
        let exp_mid = f64::hypot(zuu - 0.5, zvv + 0.25);
        assert!((fb_mid - exp_mid).abs() < 1e-13);

        // Non-finite input propagates to NaN
        let mut u_nan = u;
        u_nan[0] = f64::NAN;
        let fb_nan = diagnose_blending_wind_point(&u_nan, &v, &geop, 40.0, 0.0, 0.0, None).unwrap();
        assert!(fb_nan.is_nan());
    }

    #[test]
    fn empty_batch_validates_constants() {
        let bad_bc = SurfaceBlendingConstants { rplrg: 0.0 };
        let bad_tc = ThermodynamicConstants {
            cp_dry: -1.0,
            ..ThermodynamicConstants::default()
        };
        let empty: [f64; 0] = [];
        assert!(diagnose_height_wind_batch_with_constants(
            &empty,
            &empty,
            &empty,
            HeightTarget::Scalar(10.0),
            2,
            0,
            None,
            Some(&bad_bc),
        )
        .is_err());
        assert!(diagnose_height_wind_batch_with_constants(
            &empty,
            &empty,
            &empty,
            HeightTarget::Scalar(10.0),
            2,
            0,
            Some(&bad_tc),
            None,
        )
        .is_err());
        assert!(diagnose_blending_wind_batch_with_constants(
            &empty,
            &empty,
            &empty,
            HeightTarget::Scalar(10.0),
            None,
            None,
            2,
            0,
            None,
            Some(&bad_bc),
        )
        .is_err());
        assert!(diagnose_blending_wind_batch_with_constants(
            &empty,
            &empty,
            &empty,
            HeightTarget::Scalar(10.0),
            None,
            None,
            2,
            0,
            Some(&bad_tc),
            None,
        )
        .is_err());

        // Bottom-up geopotential rejected across point & batch entry points
        let g_bu = [100.0, 200.0, 300.0];
        let u3 = [1.0, 2.0, 3.0];
        let v3 = [0.0, 0.0, 0.0];
        assert!(matches!(
            diagnose_height_wind_point(&u3, &v3, &g_bu, 15.0, None),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            diagnose_height_wind_batch(&u3, &v3, &g_bu, HeightTarget::Scalar(15.0), 3, 1, None),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            diagnose_blending_wind_point(&u3, &v3, &g_bu, 15.0, 0.0, 0.0, None),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            diagnose_blending_wind_batch(
                &u3,
                &v3,
                &g_bu,
                HeightTarget::Scalar(15.0),
                None,
                None,
                3,
                1,
                None
            ),
            Err(FullposError::InvalidArgument(_))
        ));
    }
}
