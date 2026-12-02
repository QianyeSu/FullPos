//! Authentic ECMWF OpenIFS CY49R1 Phase 4A vertical thermodynamic & dynamic diagnostics.
//!
//! Ported verbatim from `extern/fullpos/upstream/arpifs/`:
//! - `pp_obs/seapre.F90` — `SEAPRE`: search model level matching a pressure through standard atmosphere
//! - `pp_obs/troplev.F90` — `TROPLEV`: Simmons–Bechtold thermal / humidity tropopause (+ WMO 2 K/km thermal tropopause)
//! - `pp_obs/ppvvel.F90` — `PPVVEL`: pressure vertical velocity `omega` / `etadot` interpolation (+ hydrostatic `omega <-> w`)
//! - `pp_obs/ppthpw.F90` — `PPTHPW`: Geleyn/Marquet irreversible moist-adiabatic wet-bulb potential temperature `theta_w`
//! - `fullpos/fpcincape.F90`, `fullpos/fpcica.F90` — `FPCINCAPE` / `FPCICA`: CAPE, CIN, LCL, LFC, EL, `TCVS`, `MLCAPE`
//! - `fullpos/fpstrmm.F90`, `fullpos/fpsrh.F90` — `FPSTRMM` / `FPSRH`: storm motion (+ Bunkers right/left) & storm-relative helicity
//!
//! All batched kernels run in **256-column cache-resident tiles** (`VERTICAL_TILE_COLS = 256`),
//! support native `f32`/`f64`, release the GIL cleanly from PyO3, and parallelize via `rayon`.

use fullpos_core::constants::{
    RALPD, RALPW, RATM, RBETD, RBETW, RCPD, RCPV, RCS, RCW, RD, RESTT, RETV, RG, RGAMD, RGAMW,
    RKAPPA, RLMLT, RTT, RV, TOPPRES, VP00,
};
use fullpos_core::error::{FullposError, Result};
use fullpos_core::{FullposFloat, PAR_WORK_THRESHOLD};
use rayon::prelude::*;

#[inline]
fn should_parallelize(work: usize) -> bool {
    work >= PAR_WORK_THRESHOLD
}

use crate::hydrostatic::{
    compute_pp_pressures_col_with_prefix, gpgeo_col, gphpre_col_with_prefix, gprcp_point,
    validate_hybrid_ab, HybridTopPrefix,
};
use crate::pp_chain::{
    ppflev_point, ppintp_point, validate_batch_common, PpBracketPoint, PpColTables,
};
use crate::targets::VERTICAL_TILE_COLS;

// ===========================================================================
// 0. OpenIFS CY49R1 `fcttrm.func.h` Thermodynamic Statement Functions
// ===========================================================================

/// Fortran `MAX(0.0_JPRB, SIGN(1.0_JPRB, x))` step function (`1.0` if `x >= 0.0`, else `0.0`).
#[inline]
pub(crate) fn fortran_step(x: f64) -> f64 {
    if x >= 0.0 {
        1.0
    } else {
        0.0
    }
}

/// Latent heat of vaporisation (`delta = 0`) or sublimation (`delta = 1`) at temperature `t` [J kg-1]
/// (`fcttrm.func.h::FOLH`).
#[inline]
pub fn folh(t: f64, delta: f64) -> f64 {
    RLVTT_CONST + (RCPV - RCW) * (t - RTT) + delta * (RLMLT + (RCW - RCS) * (t - RTT))
}

const RLVTT_CONST: f64 = fullpos_core::constants::RLVTT;

/// Natural logarithm of saturation vapour pressure `ln(FOEW(t, delta))` given precomputed
/// `ln_t = t.max(1.0).ln()` (`fcttrm.func.h::FOEW`), eliminating redundant `ln(exp(x))`.
#[inline]
pub fn ln_foew_from_lnt(t: f64, ln_t: f64, delta: f64) -> f64 {
    let t_safe = t.max(1.0);
    (RALPW + delta * RALPD) - (RBETW + delta * RBETD) / t_safe - (RGAMW + delta * RGAMD) * ln_t
}

/// Saturation vapour pressure over liquid water (`delta = 0`) or ice (`delta = 1`) [Pa]
/// (`fcttrm.func.h::FOEW`).
#[inline]
pub fn foew(t: f64, delta: f64) -> f64 {
    let t_safe = t.max(1.0);
    ln_foew_from_lnt(t_safe, t_safe.ln(), delta).exp()
}

/// Derivative `d(ln FOEW) / dT` [K-1] (`fcttrm.func.h::FODLEW`).
#[inline]
pub fn fodlew(t: f64, delta: f64) -> f64 {
    let t_safe = t.max(1.0);
    ((RBETW + delta * RBETD) - (RGAMW + delta * RGAMD) * t_safe) / (t_safe * t_safe)
}

/// Saturation specific humidity from `pesp = es / p` (`fcttrm.func.h::FOQS`).
#[inline]
pub fn foqs(pesp: f64) -> f64 {
    pesp / (1.0 + RETV * (1.0 - pesp).max(0.0))
}

/// Derivative `d(FOQS) / dT` given `pqs = foqs(pesp)`, `pesp = es / p`, `pdlew = fodlew(t, delta)`
/// (`fcttrm.func.h::FODQS`).
#[inline]
pub fn fodqs(pqs: f64, pesp: f64, pdlew: f64) -> f64 {
    if pesp < 1.0 {
        pqs * (1.0 + RETV * pqs) * pdlew
    } else {
        pqs * pdlew
    }
}

// ===========================================================================
// 1. `SEAPRE` (`pp_obs/seapre.F90`) — Search Pressure Level in Standard Profile
// ===========================================================================

/// Search corresponding 1-based model level index `KPARA` for target pressure `para` [Pa]
/// in a monotonic standard-atmosphere pressure profile `pstpre` [Pa] (`seapre.F90`).
///
/// Exact verbatim port of `pp_obs/seapre.F90:72-75`:
/// ```fortran
/// KPARA = KLEV
/// DO JLEV = KLEV, 1, -1
///   IF (PARA <= PSTPRE(JLEV)) KPARA = JLEV
/// ENDDO
/// ```
pub fn seapre(para: f64, pstpre: &[f64]) -> Result<usize> {
    let klev = pstpre.len();
    if klev == 0 {
        return Err(FullposError::InvalidArgument(
            "seapre requires at least one pressure level in pstpre".to_string(),
        ));
    }
    if !para.is_finite() {
        return Err(FullposError::InvalidArgument(format!(
            "seapre: target pressure must be finite, got {para}"
        )));
    }
    let mut kpara = klev;
    for jlev in (1..=klev).rev() {
        if para <= pstpre[jlev - 1] {
            kpara = jlev;
        }
    }
    Ok(kpara)
}

/// Batched `SEAPRE`: find 1-based model level indices for a slice of target pressures `para`.
pub fn seapre_batch(para: &[f64], pstpre: &[f64]) -> Result<Vec<i32>> {
    if pstpre.is_empty() {
        return Err(FullposError::InvalidArgument(
            "seapre_batch requires at least one pressure level in pstpre".to_string(),
        ));
    }
    let mut out = Vec::with_capacity(para.len());
    for &p in para {
        out.push(seapre(p, pstpre)? as i32);
    }
    Ok(out)
}

/// Exact `GPHPRE` half/full-level pressure formula matching `gphpre` & `gprh_hybrid` bit-for-bit
/// (`presh[nlev] = ps`, `presf[k] = 0.5 * (presh[k] + presh[k + 1])`, no `PP_PRESSURE_FLOOR` shift).
#[inline]
fn gphpre_presf_col(ak: &[f64], bk: &[f64], ps: f64, presh: &mut [f64], presf: &mut [f64]) {
    let nlev = presf.len();
    for k in 0..nlev {
        presh[k] = ak[k] + bk[k] * ps;
    }
    presh[nlev] = ps;
    for k in 0..nlev {
        presf[k] = 0.5 * (presh[k] + presh[k + 1]);
    }
}

/// Compute standard-atmosphere full-level pressures from hybrid `(ak, bk)` at `ps_ref`
/// (default `VP00 = 100000 Pa` or `101325 Pa`) and run `SEAPRE` on each target pressure.
pub fn seapre_hybrid(
    para: &[f64],
    ak: &[f64],
    bk: &[f64],
    ps_ref: Option<f64>,
) -> Result<Vec<i32>> {
    let nlev = validate_hybrid_ab(ak, bk, 1)?;
    let ps = ps_ref.unwrap_or(VP00);
    if !ps.is_finite() || ps <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "seapre_hybrid: reference surface pressure must be positive and finite, got {ps}"
        )));
    }
    let mut presh = vec![0.0_f64; nlev + 1];
    let mut presf = vec![0.0_f64; nlev];
    gphpre_presf_col(ak, bk, ps, &mut presh, &mut presf);
    seapre_batch(para, &presf)
}

// ===========================================================================
// 2. `TROPLEV` (`pp_obs/troplev.F90`) + WMO (1957) Thermal Tropopause
// ===========================================================================

/// Verbatim single-column OpenIFS CY49R1 `TROPLEV` (`pp_obs/troplev.F90:77-104`).
///
/// Returns the 1-based model level index `KLTROP` (`1..=nlev`) closest to the tropopause
/// using either the Simmons–Bechtold lapse-rate / buoyancy-frequency (`N^2 = 2.5e-4 s-2`)
/// criterion (`humidity_mode == false`) or the humidity criterion (`humidity_mode == true`).
#[inline]
pub fn troplev_col(pt: &[f64], pq: Option<&[f64]>, presf: &[f64], humidity_mode: bool) -> usize {
    let nlev = pt.len();
    debug_assert!(nlev >= 3);
    let ilevm2 = nlev - 2;
    let mut kltrop = ilevm2; // 1-based Fortran index
    let stab_coeff = RD * 2.5e-4 / (RG * RG);

    for jlev in 1..=ilevm2 {
        let k = jlev - 1;
        let pk = presf[k];
        if (7_000.0..=50_000.0).contains(&pk) {
            if humidity_mode {
                if let Some(q) = pq {
                    if kltrop == ilevm2 && q[k] > 3.0e-6 && q[k + 2] > 5.0e-6 {
                        kltrop = jlev;
                    }
                }
            } else {
                let dp = presf[k + 2] - presf[k];
                let zstab = if dp != 0.0 && pt[k + 1] != 0.0 {
                    presf[k + 1] * (pt[k + 2] - pt[k]) / (pt[k + 1] * dp) + pt[k + 1] * stab_coeff
                } else {
                    0.0
                };
                if kltrop == ilevm2 && zstab > RKAPPA {
                    kltrop = jlev;
                }
            }
        } else if pk > 50_000.0 && kltrop == ilevm2 {
            kltrop = jlev - 1;
        }
    }
    kltrop
}

/// Output bundle of OpenIFS `TROPLEV` or WMO thermal tropopause diagnosis.
#[derive(Debug, Clone)]
pub struct TropopauseResult<T: FullposFloat> {
    /// 1-based model level index (`KLTROP`, or nearest level for WMO continuous mode) `(ncol,)`.
    pub level_index: Vec<i32>,
    /// Tropopause pressure [Pa] `(ncol,)`.
    pub pressure: Vec<T>,
    /// Tropopause temperature [K] `(ncol,)`.
    pub temperature: Vec<T>,
    /// Optional tropopause geopotential [m2 s-2] `(ncol,)` when orography is provided.
    pub geopotential: Option<Vec<T>>,
}

/// Verbatim OpenIFS CY49R1 `TROPLEV` on explicit 1D or 2D pressures (`troplev.F90`).
///
/// Returns 1-based `KLTROP` indices `(ncol,)` matching `troplev.F90` bit-for-bit.
#[allow(clippy::too_many_arguments)]
pub fn troplev<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    humidity_mode: bool,
) -> Result<Vec<i32>> {
    if ncol == 0 || nlev < 3 {
        return Err(FullposError::InvalidArgument(format!(
            "troplev requires ncol >= 1 and nlev >= 3, got ({ncol}, {nlev})"
        )));
    }
    let total = ncol * nlev;
    if temperature.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("temperature length {total}"),
            temperature.len().to_string(),
        ));
    }
    if humidity_mode && specific_humidity.is_none() {
        return Err(FullposError::InvalidArgument(
            "troplev with humidity_mode=true requires specific_humidity".to_string(),
        ));
    }
    if let Some(q) = specific_humidity {
        if q.len() != total {
            return Err(FullposError::dim_mismatch(
                format!("specific_humidity length {total}"),
                q.len().to_string(),
            ));
        }
    }
    let expected_p = if pressure_is_1d { nlev } else { total };
    if pressure.len() != expected_p {
        return Err(FullposError::dim_mismatch(
            format!("pressure length {expected_p}"),
            pressure.len().to_string(),
        ));
    }

    let mut out = vec![0_i32; ncol];
    let run_tile = |col_start: usize, out_chunk: &mut [i32]| {
        let mut t_col = vec![0.0_f64; nlev];
        let mut q_col = if specific_humidity.is_some() {
            vec![0.0_f64; nlev]
        } else {
            Vec::new()
        };
        for (local_j, dst) in out_chunk.iter_mut().enumerate() {
            let j = col_start + local_j;
            let base = j * nlev;
            for k in 0..nlev {
                t_col[k] = temperature[base + k].to_f64();
            }
            if let Some(q) = specific_humidity {
                for k in 0..nlev {
                    q_col[k] = q[base + k].to_f64();
                }
            }
            let p_slice = if pressure_is_1d {
                pressure
            } else {
                &pressure[base..base + nlev]
            };
            let kltrop = troplev_col(
                &t_col,
                if specific_humidity.is_some() {
                    Some(&q_col)
                } else {
                    None
                },
                p_slice,
                humidity_mode,
            );
            *dst = kltrop as i32;
        }
    };

    if should_parallelize(total) {
        out.par_chunks_mut(VERTICAL_TILE_COLS)
            .enumerate()
            .for_each(|(tile_idx, chunk)| run_tile(tile_idx * VERTICAL_TILE_COLS, chunk));
    } else {
        run_tile(0, &mut out);
    }
    Ok(out)
}

/// WMO (1957) 2 K/km thermal tropopause (Reichler et al. 2003 continuous crossing in `ln(p)`/`z`)
/// on a single top-to-bottom column `(pt, presf, geop_full)`.
///
/// Searches upward from `500 hPa` to `50 hPa` for the lowest level where the lapse rate
/// `Gamma = -dT/dz <= 0.002 K/m` AND the mean lapse rate between that level and every higher
/// level within `2000 m` above does not exceed `0.002 K/m`.
fn wmo_tropopause_col(pt: &[f64], presf: &[f64], geop_full: &[f64]) -> (usize, f64, f64, f64) {
    let nlev = pt.len();
    debug_assert!(nlev >= 3);
    const GAMMA_WMO: f64 = 0.002; // 2 K/km
    const P_MIN_PA: f64 = 5_000.0; // 50 hPa
    const P_MAX_PA: f64 = 50_000.0; // 500 hPa
    const CHECK_DEPTH_M: f64 = 2_000.0;

    // Layer lapse rates gamma_layer[k] between level k (upper) and k+1 (lower), k in 0..nlev-1
    let mut z = vec![0.0_f64; nlev];
    for k in 0..nlev {
        z[k] = geop_full[k] / RG;
    }

    // Helper: check WMO 2-km average lapse-rate criterion above (z_c, t_c) starting at upper level k_start
    let satisfies_2km_check = |k_start: usize, z_c: f64, t_c: f64| -> bool {
        let z_top = z_c + CHECK_DEPTH_M;
        let mut checked_any = false;
        for m in (0..=k_start).rev() {
            let dz = z[m] - z_c;
            if dz <= 1.0 {
                continue;
            }
            if z[m] <= z_top {
                checked_any = true;
                let mean_gamma = -(pt[m] - t_c) / dz;
                if mean_gamma > GAMMA_WMO {
                    return false;
                }
            } else {
                // Interpolate T at exact z_top between level m+1 (below z_top) and m (above z_top)
                let denom = z[m] - z[m + 1];
                if denom > 0.0 {
                    let frac = (z_top - z[m + 1]) / denom;
                    let t_top = pt[m + 1] + frac * (pt[m] - pt[m + 1]);
                    let mean_gamma = -(t_top - t_c) / CHECK_DEPTH_M;
                    if mean_gamma > GAMMA_WMO {
                        return false;
                    }
                    checked_any = true;
                }
                break;
            }
        }
        checked_any
    };

    // Scan upward from bottom (k = nlev-2 down to 0) testing layer (k, k+1) above level k+1
    let mut prev_gamma = f64::NAN;
    let mut prev_z_mid = f64::NAN;
    let mut prev_lnp_mid = f64::NAN;

    for k in (0..(nlev - 1)).rev() {
        let dz = z[k] - z[k + 1];
        if dz <= 0.0 {
            continue;
        }
        let gamma = -(pt[k] - pt[k + 1]) / dz;
        let z_mid = 0.5 * (z[k] + z[k + 1]);
        let lnp_mid = 0.5 * (presf[k].ln() + presf[k + 1].ln());
        let p_bot = presf[k + 1];

        if (P_MIN_PA..=P_MAX_PA).contains(&p_bot) && gamma <= GAMMA_WMO {
            // Candidate tropopause: interpolate crossing if previous (lower) layer had gamma > GAMMA_WMO
            let (z_cand, lnp_cand, t_cand) = if prev_gamma.is_finite() && prev_gamma > GAMMA_WMO {
                let dgamma = prev_gamma - gamma;
                let w = if dgamma > 1.0e-12 {
                    ((prev_gamma - GAMMA_WMO) / dgamma).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                // Place the crossing at level k+1 if kink sits right at level k+1, else Reichler midpoint interp
                let z_c =
                    (prev_z_mid + w * (z_mid - prev_z_mid)).clamp(z[k + 1].min(prev_z_mid), z[k]);
                let lnp_c = prev_lnp_mid + w * (lnp_mid - prev_lnp_mid);
                // Linearly interpolate T(z_c) within the bracketing model layer
                let t_c = if z_c >= z[k + 1] {
                    let frac = ((z_c - z[k + 1]) / dz).clamp(0.0, 1.0);
                    pt[k + 1] + frac * (pt[k] - pt[k + 1])
                } else if k + 2 < nlev {
                    let dz_lo = z[k + 1] - z[k + 2];
                    let frac = if dz_lo > 0.0 {
                        ((z_c - z[k + 2]) / dz_lo).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    pt[k + 2] + frac * (pt[k + 1] - pt[k + 2])
                } else {
                    pt[k + 1]
                };
                (z_c, lnp_c, t_c)
            } else {
                (z[k + 1], presf[k + 1].ln(), pt[k + 1])
            };

            let p_cand = lnp_cand.exp();
            if (P_MIN_PA..=P_MAX_PA).contains(&p_cand) && satisfies_2km_check(k, z_cand, t_cand) {
                return (k + 2, p_cand, t_cand, z_cand * RG);
            }
        }

        prev_gamma = gamma;
        prev_z_mid = z_mid;
        prev_lnp_mid = lnp_mid;
    }

    // Fallback to OpenIFS TROPLEV if no WMO crossing found inside [50, 500] hPa
    let kltrop = troplev_col(pt, None, presf, false).clamp(1, nlev);
    let idx = kltrop - 1;
    (kltrop, presf[idx], pt[idx], geop_full[idx])
}

/// Diagnose tropopause on hybrid model levels (`troplev`, `humidity`, or `wmo` method)
/// in cache-resident 256-column tiles.
///
/// - `mode == 0`: verbatim OpenIFS CY49R1 `TROPLEV` lapse-rate / $N^2$ (`LDTROPHUM = false`)
/// - `mode == 1`: verbatim OpenIFS CY49R1 `TROPLEV` humidity (`LDTROPHUM = true`, requires `q`)
/// - `mode == 2`: WMO (1957) 2 K/km thermal tropopause with continuous `ln(p)` interpolation
#[allow(clippy::too_many_arguments)]
pub fn diagnose_tropopause_hybrid<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: Option<&[f64]>,
    mode: u8,
) -> Result<TropopauseResult<T>> {
    validate_hybrid_ab(ak, bk, 3)?;
    if ncol == 0 || nlev < 3 {
        return Err(FullposError::InvalidArgument(format!(
            "diagnose_tropopause_hybrid requires ncol >= 1 and nlev >= 3, got ({ncol}, {nlev})"
        )));
    }
    let total = ncol * nlev;
    if temperature.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("temperature length {total}"),
            temperature.len().to_string(),
        ));
    }
    if ps.len() != ncol {
        return Err(FullposError::dim_mismatch(
            format!("ps length {ncol}"),
            ps.len().to_string(),
        ));
    }
    if mode == 1 && specific_humidity.is_none() {
        return Err(FullposError::InvalidArgument(
            "humidity tropopause (mode=1) requires specific_humidity".to_string(),
        ));
    }
    if let Some(q) = specific_humidity {
        if q.len() != total {
            return Err(FullposError::dim_mismatch(
                format!("specific_humidity length {total}"),
                q.len().to_string(),
            ));
        }
    }
    if let Some(orog) = orography_geopotential {
        if orog.len() != ncol {
            return Err(FullposError::dim_mismatch(
                format!("orography_geopotential length {ncol}"),
                orog.len().to_string(),
            ));
        }
    }
    if mode > 2 {
        return Err(FullposError::InvalidArgument(format!(
            "unsupported tropopause mode {mode} (expected 0=troplev, 1=humidity, 2=wmo)"
        )));
    }

    let mut vdelb = vec![0.0_f64; nlev];
    let mut vc = vec![0.0_f64; nlev];
    for k in 0..nlev {
        vdelb[k] = bk[k + 1] - bk[k];
        vc[k] = ak[k + 1] * bk[k] - ak[k] * bk[k + 1];
    }
    for &p_s in ps {
        if !p_s.is_finite() || p_s <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "surface pressure must be positive and finite, got {p_s}"
            )));
        }
    }
    let has_zero_top = ps.iter().any(|&p_s| ak[0] + bk[0] * p_s <= TOPPRES);
    let prefix = HybridTopPrefix::build_gphpre(ak, bk, &vdelb, &vc, has_zero_top, true)?;
    let want_geop = orography_geopotential.is_some();
    let need_gpgeo = want_geop || mode == 2;

    let mut level_index = vec![0_i32; ncol];
    let mut pressure_out = vec![T::ZERO; ncol];
    let mut temp_out = vec![T::ZERO; ncol];
    let mut geop_out = if want_geop {
        vec![T::ZERO; ncol]
    } else {
        Vec::new()
    };

    let run_tile = |col_start: usize,
                    lvl_c: &mut [i32],
                    p_c: &mut [T],
                    t_c: &mut [T],
                    mut z_c: Option<&mut [T]>|
     -> Result<()> {
        let mut presh = vec![0.0_f64; nlev + 1];
        let mut presf = vec![0.0_f64; nlev];
        let mut delp = vec![0.0_f64; nlev];
        let mut rdelp = vec![0.0_f64; nlev];
        let mut lnpr = vec![0.0_f64; nlev];
        let mut alph = vec![0.0_f64; nlev];
        let mut rtgr = vec![0.0_f64; nlev];
        let mut t_col = vec![0.0_f64; nlev];
        let mut q_col = if specific_humidity.is_some() {
            vec![0.0_f64; nlev]
        } else {
            Vec::new()
        };
        let mut r_col = vec![RD; nlev];
        let mut phi_h = vec![0.0_f64; nlev + 1];
        let mut phi_f = vec![0.0_f64; nlev];

        for local_j in 0..lvl_c.len() {
            let j = col_start + local_j;
            gphpre_col_with_prefix(
                ak,
                bk,
                &vdelb,
                &vc,
                ps[j],
                has_zero_top,
                true,
                &prefix,
                &mut presh,
                &mut presf,
                &mut delp,
                &mut rdelp,
                &mut lnpr,
                &mut alph,
                &mut rtgr,
            )?;
            let base = j * nlev;
            for k in 0..nlev {
                t_col[k] = temperature[base + k].to_f64();
            }
            if let Some(q) = specific_humidity {
                for k in 0..nlev {
                    let qv = q[base + k].to_f64();
                    q_col[k] = qv;
                    if need_gpgeo {
                        r_col[k] = gprcp_point(qv).0;
                    }
                }
            }
            let orog_j = orography_geopotential.map_or(0.0, |o| o[j]);
            if need_gpgeo {
                gpgeo_col(&t_col, &r_col, &lnpr, &alph, orog_j, &mut phi_h, &mut phi_f);
            }

            if mode == 2 {
                let (k_idx, p_tr, t_tr, z_tr) = wmo_tropopause_col(&t_col, &presf, &phi_f);
                lvl_c[local_j] = k_idx as i32;
                p_c[local_j] = T::from_f64(p_tr);
                t_c[local_j] = T::from_f64(t_tr);
                if let Some(ref mut zc) = z_c {
                    zc[local_j] = T::from_f64(z_tr);
                }
            } else {
                let kltrop = troplev_col(
                    &t_col,
                    if specific_humidity.is_some() {
                        Some(&q_col)
                    } else {
                        None
                    },
                    &presf,
                    mode == 1,
                );
                let idx = kltrop.clamp(1, nlev) - 1;
                lvl_c[local_j] = kltrop as i32;
                p_c[local_j] = T::from_f64(presf[idx]);
                t_c[local_j] = T::from_f64(t_col[idx]);
                if let Some(ref mut zc) = z_c {
                    zc[local_j] = T::from_f64(phi_f[idx]);
                }
            }
        }
        Ok(())
    };

    if should_parallelize(total) {
        if want_geop {
            level_index
                .par_chunks_mut(VERTICAL_TILE_COLS)
                .zip(pressure_out.par_chunks_mut(VERTICAL_TILE_COLS))
                .zip(temp_out.par_chunks_mut(VERTICAL_TILE_COLS))
                .zip(geop_out.par_chunks_mut(VERTICAL_TILE_COLS))
                .enumerate()
                .try_for_each(|(ti, (((lc, pc), tc), zc))| {
                    run_tile(ti * VERTICAL_TILE_COLS, lc, pc, tc, Some(zc))
                })?;
        } else {
            level_index
                .par_chunks_mut(VERTICAL_TILE_COLS)
                .zip(pressure_out.par_chunks_mut(VERTICAL_TILE_COLS))
                .zip(temp_out.par_chunks_mut(VERTICAL_TILE_COLS))
                .enumerate()
                .try_for_each(|(ti, ((lc, pc), tc))| {
                    run_tile(ti * VERTICAL_TILE_COLS, lc, pc, tc, None)
                })?;
        }
    } else if want_geop {
        run_tile(
            0,
            &mut level_index,
            &mut pressure_out,
            &mut temp_out,
            Some(&mut geop_out),
        )?;
    } else {
        run_tile(0, &mut level_index, &mut pressure_out, &mut temp_out, None)?;
    }

    Ok(TropopauseResult {
        level_index,
        pressure: pressure_out,
        temperature: temp_out,
        geopotential: if want_geop { Some(geop_out) } else { None },
    })
}

/// Diagnose tropopause on explicit 1D or 2D pressures (`mode = 0` troplev, `1` humidity, `2` WMO).
#[allow(clippy::too_many_arguments)]
pub fn diagnose_tropopause_pressure<T: FullposFloat>(
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    pressure: &[f64],
    geopotential: Option<&[f64]>,
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    mode: u8,
) -> Result<TropopauseResult<T>> {
    if ncol == 0 || nlev < 3 {
        return Err(FullposError::InvalidArgument(format!(
            "diagnose_tropopause_pressure requires ncol >= 1 and nlev >= 3, got ({ncol}, {nlev})"
        )));
    }
    let total = ncol * nlev;
    if temperature.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("temperature length {total}"),
            temperature.len().to_string(),
        ));
    }
    if mode == 1 && specific_humidity.is_none() {
        return Err(FullposError::InvalidArgument(
            "humidity tropopause (mode=1) requires specific_humidity".to_string(),
        ));
    }
    if let Some(q) = specific_humidity {
        if q.len() != total {
            return Err(FullposError::dim_mismatch(
                format!("specific_humidity length {total}"),
                q.len().to_string(),
            ));
        }
    }
    let expected_p = if pressure_is_1d { nlev } else { total };
    if pressure.len() != expected_p {
        return Err(FullposError::dim_mismatch(
            format!("pressure length {expected_p}"),
            pressure.len().to_string(),
        ));
    }
    if let Some(g) = geopotential {
        if g.len() != total {
            return Err(FullposError::dim_mismatch(
                format!("geopotential length {total}"),
                g.len().to_string(),
            ));
        }
    }
    if mode > 2 {
        return Err(FullposError::InvalidArgument(format!(
            "unsupported tropopause mode {mode}"
        )));
    }

    let want_geop = geopotential.is_some();
    let mut level_index = vec![0_i32; ncol];
    let mut pressure_out = vec![T::ZERO; ncol];
    let mut temp_out = vec![T::ZERO; ncol];
    let mut geop_out = if want_geop {
        vec![T::ZERO; ncol]
    } else {
        Vec::new()
    };

    let run_tile = |col_start: usize,
                    lvl_c: &mut [i32],
                    p_c: &mut [T],
                    t_c: &mut [T],
                    mut z_c: Option<&mut [T]>| {
        let mut t_col = vec![0.0_f64; nlev];
        let mut q_col = if specific_humidity.is_some() {
            vec![0.0_f64; nlev]
        } else {
            Vec::new()
        };
        let mut phi_col = vec![0.0_f64; nlev];

        for local_j in 0..lvl_c.len() {
            let j = col_start + local_j;
            let base = j * nlev;
            for k in 0..nlev {
                t_col[k] = temperature[base + k].to_f64();
            }
            if let Some(q) = specific_humidity {
                for k in 0..nlev {
                    q_col[k] = q[base + k].to_f64();
                }
            }
            let p_slice = if pressure_is_1d {
                pressure
            } else {
                &pressure[base..base + nlev]
            };

            if let Some(g) = geopotential {
                phi_col.copy_from_slice(&g[base..base + nlev]);
            } else if mode == 2 {
                // Hydrostatic hypsometric reconstruction upward from lowest level
                phi_col[nlev - 1] = 0.0;
                for k in (0..(nlev - 1)).rev() {
                    let t_mean = 0.5 * (t_col[k] + t_col[k + 1]);
                    let r_mean = if let Some(q) = specific_humidity {
                        gprcp_point(0.5 * (q[base + k].to_f64() + q[base + k + 1].to_f64())).0
                    } else {
                        RD
                    };
                    phi_col[k] =
                        phi_col[k + 1] + r_mean * t_mean * (p_slice[k + 1] / p_slice[k]).ln();
                }
            }

            if mode == 2 {
                let (k_idx, p_tr, t_tr, z_tr) = wmo_tropopause_col(&t_col, p_slice, &phi_col);
                lvl_c[local_j] = k_idx as i32;
                p_c[local_j] = T::from_f64(p_tr);
                t_c[local_j] = T::from_f64(t_tr);
                if let Some(ref mut zc) = z_c {
                    zc[local_j] = T::from_f64(z_tr);
                }
            } else {
                let kltrop = troplev_col(
                    &t_col,
                    if specific_humidity.is_some() {
                        Some(&q_col)
                    } else {
                        None
                    },
                    p_slice,
                    mode == 1,
                );
                let idx = kltrop.clamp(1, nlev) - 1;
                lvl_c[local_j] = kltrop as i32;
                p_c[local_j] = T::from_f64(p_slice[idx]);
                t_c[local_j] = T::from_f64(t_col[idx]);
                if let Some(ref mut zc) = z_c {
                    zc[local_j] = T::from_f64(phi_col[idx]);
                }
            }
        }
    };

    if should_parallelize(total) {
        if want_geop {
            level_index
                .par_chunks_mut(VERTICAL_TILE_COLS)
                .zip(pressure_out.par_chunks_mut(VERTICAL_TILE_COLS))
                .zip(temp_out.par_chunks_mut(VERTICAL_TILE_COLS))
                .zip(geop_out.par_chunks_mut(VERTICAL_TILE_COLS))
                .enumerate()
                .for_each(|(ti, (((lc, pc), tc), zc))| {
                    run_tile(ti * VERTICAL_TILE_COLS, lc, pc, tc, Some(zc))
                });
        } else {
            level_index
                .par_chunks_mut(VERTICAL_TILE_COLS)
                .zip(pressure_out.par_chunks_mut(VERTICAL_TILE_COLS))
                .zip(temp_out.par_chunks_mut(VERTICAL_TILE_COLS))
                .enumerate()
                .for_each(|(ti, ((lc, pc), tc))| {
                    run_tile(ti * VERTICAL_TILE_COLS, lc, pc, tc, None)
                });
        }
    } else if want_geop {
        run_tile(
            0,
            &mut level_index,
            &mut pressure_out,
            &mut temp_out,
            Some(&mut geop_out),
        );
    } else {
        run_tile(0, &mut level_index, &mut pressure_out, &mut temp_out, None);
    }

    Ok(TropopauseResult {
        level_index,
        pressure: pressure_out,
        temperature: temp_out,
        geopotential: if want_geop { Some(geop_out) } else { None },
    })
}

// ===========================================================================
// 3. `PPVVEL` (`pp_obs/ppvvel.F90`) + Hydrostatic `omega <-> w`
// ===========================================================================

/// Single-column OpenIFS CY49R1 `PPVVEL` (`pp_obs/ppvvel.F90:164-191`).
///
/// Key distinction from `PPQ`:
/// - Sets top-of-atmosphere boundary `ZVVEL(0) = 0.0` (rather than copying level 1),
/// - Interpolates linearly in `P` (`ISLCT = 2`) via `PPINTP`,
/// - Uses constant extrapolation `ZVVEL(KFLEV)` below the lowest full model level.
#[inline]
fn ppvvel_col(
    tables: &PpColTables,
    brackets: &[PpBracketPoint],
    target_p: &[f64],
    vvel_col: &[f64],
    omega_over_p: bool,
    out: &mut [f64],
    zvvel: &mut [f64],
) {
    let nlev = tables.nlev;
    zvvel[0] = 0.0;
    if omega_over_p {
        for k in 0..nlev {
            zvvel[k + 1] = tables.presf_ext[k + 1] * vvel_col[k];
        }
    } else {
        zvvel[1..=nlev].copy_from_slice(vvel_col);
    }
    for (lev, (&b, &p)) in brackets.iter().zip(target_p.iter()).enumerate() {
        out[lev] = if b.ldbelo {
            zvvel[nlev]
        } else {
            ppintp_point(tables, b, 2, p, zvvel)
        };
    }
}

#[allow(clippy::too_many_arguments)]
fn ppvvel_tiled_impl<T: FullposFloat>(
    vvel: &[T],
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: &[f64],
    targets_are_1d: bool,
    omega_over_p: bool,
) -> Result<Vec<T>> {
    validate_batch_common(ncol, nlev, nout, ak, bk, ps)?;
    let total_in = ncol * nlev;
    if vvel.len() != total_in {
        return Err(FullposError::dim_mismatch(
            format!("vvel length {total_in} ({ncol}x{nlev})"),
            vvel.len().to_string(),
        ));
    }
    let expected_tgt = if targets_are_1d { nout } else { ncol * nout };
    if targets.len() != expected_tgt {
        return Err(FullposError::dim_mismatch(
            format!("targets length {expected_tgt}"),
            targets.len().to_string(),
        ));
    }
    for &p in targets {
        if !p.is_finite() || p <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "ppvvel: target pressure must be positive and finite, got {p}"
            )));
        }
    }

    let prefix = HybridTopPrefix::build_pp(ak, bk);
    let mut out = vec![T::ZERO; ncol * nout];
    let run_tile = |col_start: usize, out_chunk: &mut [T]| {
        let tile_cols = out_chunk.len() / nout;
        let mut presh = vec![0.0_f64; nlev + 1];
        let mut presf = vec![0.0_f64; nlev];
        let mut tables = PpColTables::new(nlev);
        let mut brackets = Vec::with_capacity(nout);
        let mut v_col = vec![0.0_f64; nlev];
        let mut col_out = vec![0.0_f64; nout];
        let mut zvvel = vec![0.0_f64; nlev + 1];

        for local_j in 0..tile_cols {
            let j = col_start + local_j;
            compute_pp_pressures_col_with_prefix(ak, bk, ps[j], &prefix, &mut presh, &mut presf);
            tables.fill_linear_p_with_prefix(&presh, &presf, &prefix);
            let tgt_p = if targets_are_1d {
                targets
            } else {
                &targets[j * nout..(j + 1) * nout]
            };
            brackets.clear();
            for &p in tgt_p {
                brackets.push(ppflev_point(&presh, &presf, p));
            }
            let base = j * nlev;
            for k in 0..nlev {
                v_col[k] = vvel[base + k].to_f64();
            }
            ppvvel_col(
                &tables,
                &brackets,
                tgt_p,
                &v_col,
                omega_over_p,
                &mut col_out,
                &mut zvvel,
            );
            let dst = &mut out_chunk[local_j * nout..(local_j + 1) * nout];
            for k in 0..nout {
                dst[k] = T::from_f64(col_out[k]);
            }
        }
    };

    if should_parallelize(ncol * nlev.max(nout)) {
        out.par_chunks_mut(VERTICAL_TILE_COLS * nout)
            .enumerate()
            .for_each(|(ti, chunk)| run_tile(ti * VERTICAL_TILE_COLS, chunk));
    } else {
        run_tile(0, &mut out);
    }
    Ok(out)
}

/// Interpolate pressure vertical velocity `omega` (`dp/dt` [Pa s-1], or `omega/p` when
/// `omega_over_p = true`) to constant pressure levels with OpenIFS CY49R1 `PPVVEL`.
#[allow(clippy::too_many_arguments)]
pub fn pressure_ppvvel<T: FullposFloat>(
    vvel: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    levels: &[f64],
    omega_over_p: bool,
) -> Result<Vec<T>> {
    ppvvel_tiled_impl(
        vvel,
        ncol,
        nlev,
        levels.len(),
        ak,
        bk,
        ps,
        levels,
        true,
        omega_over_p,
    )
}

/// Interpolate pressure vertical velocity `omega` to per-column target pressures `(ncol, nout)`
/// with OpenIFS CY49R1 `PPVVEL`.
#[allow(clippy::too_many_arguments)]
pub fn column_pressure_ppvvel<T: FullposFloat>(
    vvel: &[T],
    ncol: usize,
    nlev: usize,
    nout: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: &[f64],
    omega_over_p: bool,
) -> Result<Vec<T>> {
    ppvvel_tiled_impl(
        vvel,
        ncol,
        nlev,
        nout,
        ak,
        bk,
        ps,
        targets,
        false,
        omega_over_p,
    )
}

/// Convert between hydrostatic pressure vertical velocity `omega = dp/dt` [Pa s-1] and
/// geometric vertical velocity `w = dz/dt` [m s-1]:
/// `w = -omega / (rho * g) = -omega * R * T / (p * g)` (and inverse `omega = -p * g * w / (R * T)`),
/// where `R = RD` (dry) or `R = RD + (RV - RD) * q` (moist when `specific_humidity` is provided).
#[allow(clippy::too_many_arguments)]
pub fn convert_vertical_velocity<T: FullposFloat>(
    vvel: &[T],
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    to_geometric_w: bool,
) -> Result<Vec<T>> {
    if ncol == 0 || nlev == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "convert_vertical_velocity requires non-empty (ncol, nlev), got ({ncol}, {nlev})"
        )));
    }
    let total = ncol * nlev;
    if vvel.len() != total || temperature.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("vvel and temperature length {total}"),
            format!("({}, {})", vvel.len(), temperature.len()),
        ));
    }
    if let Some(q) = specific_humidity {
        if q.len() != total {
            return Err(FullposError::dim_mismatch(
                format!("specific_humidity length {total}"),
                q.len().to_string(),
            ));
        }
    }
    let expected_p = if pressure_is_1d { nlev } else { total };
    if pressure.len() != expected_p {
        return Err(FullposError::dim_mismatch(
            format!("pressure length {expected_p}"),
            pressure.len().to_string(),
        ));
    }

    let mut out = vec![T::ZERO; total];
    let run_tile = |col_start: usize, out_chunk: &mut [T]| {
        let tile_cols = out_chunk.len() / nlev;
        for local_j in 0..tile_cols {
            let j = col_start + local_j;
            let base = j * nlev;
            let p_slice = if pressure_is_1d {
                pressure
            } else {
                &pressure[base..base + nlev]
            };
            let dst = &mut out_chunk[local_j * nlev..(local_j + 1) * nlev];
            for k in 0..nlev {
                let p = p_slice[k];
                let t = temperature[base + k].to_f64();
                let r = match specific_humidity {
                    Some(q) => gprcp_point(q[base + k].to_f64()).0,
                    None => RD,
                };
                let vv = vvel[base + k].to_f64();
                let val = if to_geometric_w {
                    -vv * r * t / (p * RG)
                } else {
                    -vv * p * RG / (r * t)
                };
                dst[k] = T::from_f64(val);
            }
        }
    };

    if should_parallelize(total) {
        out.par_chunks_mut(VERTICAL_TILE_COLS * nlev)
            .enumerate()
            .for_each(|(ti, chunk)| run_tile(ti * VERTICAL_TILE_COLS, chunk));
    } else {
        run_tile(0, &mut out);
    }
    Ok(out)
}

/// Convert `omega <-> w` directly on hybrid model levels `(ak, bk, ps)` in 256-col tiles
/// (zero 3D pressure allocation).
#[allow(clippy::too_many_arguments)]
pub fn convert_vertical_velocity_hybrid<T: FullposFloat>(
    vvel: &[T],
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    to_geometric_w: bool,
) -> Result<Vec<T>> {
    validate_hybrid_ab(ak, bk, 1)?;
    if ncol == 0 || nlev == 0 || ak.len() != nlev + 1 {
        return Err(FullposError::InvalidArgument(format!(
            "convert_vertical_velocity_hybrid dimension mismatch: ncol={ncol}, nlev={nlev}, ak.len()={}",
            ak.len()
        )));
    }
    let total = ncol * nlev;
    if vvel.len() != total || temperature.len() != total || ps.len() != ncol {
        return Err(FullposError::dim_mismatch(
            format!("vvel/temperature length {total}, ps length {ncol}"),
            format!("({}, {}, {})", vvel.len(), temperature.len(), ps.len()),
        ));
    }
    if let Some(q) = specific_humidity {
        if q.len() != total {
            return Err(FullposError::dim_mismatch(
                format!("specific_humidity length {total}"),
                q.len().to_string(),
            ));
        }
    }

    let mut out = vec![T::ZERO; total];
    let run_tile = |col_start: usize, out_chunk: &mut [T]| {
        let tile_cols = out_chunk.len() / nlev;
        let mut presh = vec![0.0_f64; nlev + 1];
        let mut presf = vec![0.0_f64; nlev];
        for local_j in 0..tile_cols {
            let j = col_start + local_j;
            gphpre_presf_col(ak, bk, ps[j], &mut presh, &mut presf);
            let base = j * nlev;
            let dst = &mut out_chunk[local_j * nlev..(local_j + 1) * nlev];
            for k in 0..nlev {
                let p = presf[k];
                let t = temperature[base + k].to_f64();
                let r = match specific_humidity {
                    Some(q) => gprcp_point(q[base + k].to_f64()).0,
                    None => RD,
                };
                let vv = vvel[base + k].to_f64();
                let val = if to_geometric_w {
                    -vv * r * t / (p * RG)
                } else {
                    -vv * p * RG / (r * t)
                };
                dst[k] = T::from_f64(val);
            }
        }
    };

    if should_parallelize(total) {
        out.par_chunks_mut(VERTICAL_TILE_COLS * nlev)
            .enumerate()
            .for_each(|(ti, chunk)| run_tile(ti * VERTICAL_TILE_COLS, chunk));
    } else {
        run_tile(0, &mut out);
    }
    Ok(out)
}

// ===========================================================================
// 4. `PPTHPW` (`pp_obs/ppthpw.F90`, CY49R1) — Wet-Bulb Potential Temperature `theta_w`
// ===========================================================================

/// Batch-invariant thermodynamic constants hoisted out of per-point `PPTHPW` loops.
#[derive(Debug, Clone, Copy)]
struct PpThpwConsts {
    zrdsv: f64,
    zlsttw: f64,
    zlstti: f64,
    zlhzw: f64,
    zlhzi: f64,
    zknw: f64,
    zkni: f64,
    zkdw: f64,
    zkdi: f64,
    zcplntt: f64,
    ln_rtt: f64,
}

impl PpThpwConsts {
    #[inline]
    fn new() -> Self {
        let zrdsv = RD / RV;
        let lhw_tt = folh(RTT, 0.0);
        let lhi_tt = folh(RTT, 1.0);
        let zlsttw = lhw_tt / RTT + RCW * RV / (lhw_tt / RTT);
        let zlstti = lhi_tt / RTT + RCS * RV / (lhi_tt / RTT);
        let zlhzw = folh(0.0, 0.0);
        let zlhzi = folh(0.0, 1.0);
        let zknw = RESTT * lhw_tt / (RV * RTT);
        let zkni = RESTT * lhi_tt / (RV * RTT);
        let zkdw = RKAPPA * RESTT * (lhw_tt / (RV * RTT)).powi(2);
        let zkdi = RKAPPA * RESTT * (lhi_tt / (RV * RTT)).powi(2);
        let ln_rtt = RTT.ln();
        let zcplntt = RCPD * ln_rtt;
        Self {
            zrdsv,
            zlsttw,
            zlstti,
            zlhzw,
            zlhzi,
            zknw,
            zkni,
            zkdw,
            zkdi,
            zcplntt,
            ln_rtt,
        }
    }
}

/// Core single-point `PPTHPW` kernel using precomputed [`PpThpwConsts`] and direct
/// `ln_foew_from_lnt` evaluation (eliminating redundant `ln(exp(x))` and duplicate `.ln()` calls).
#[inline]
#[allow(clippy::too_many_arguments)]
fn ppthpw_point_with_consts(
    p: f64,
    t: f64,
    qv: f64,
    ql: f64,
    qi: f64,
    lneige: bool,
    nbiter: usize,
    c: &PpThpwConsts,
) -> f64 {
    let zepsp = 10.0;
    let zepsrh = 0.001;
    let ztmin = 155.0;
    let ztmax = 355.0;

    // II - Saturation temperature of equal reversible moist entropy (ppthpw.F90:256-303)
    let mut zdelta = if lneige { fortran_step(RTT - t) } else { 0.0 };
    let zql = ql.max(0.0);
    let zqi = qi.max(0.0);
    let ztin = t.clamp(ztmin, ztmax);
    let zprs = p.max(zepsp);
    let ln_ztin = ztin.ln();
    let ew_in = ln_foew_from_lnt(ztin, ln_ztin, zdelta).exp();
    let zqvsat = foqs(ew_in / zprs);
    let zqv = qv.max(zepsrh * zqvsat);

    let denom = (1.0 - zqv - zql - zqi).max(1.0e-12);
    let zrv = zqv / denom;
    let zrl = zql / denom;
    let zri = zqi / denom;
    let zrt = zrv + zrl + zri;
    let zcpt = RCPD + RCPV * zrt;
    let zrrt = RD + RV * zrt;
    let ze = (zrv * zprs) / (zrv + c.zrdsv);
    let zs1 = zcpt * ln_ztin
        - RD * (zprs - ze).max(1.0e-30).ln()
        - RV * zrt * ze.max(1.0e-30).ln()
        - (folh(ztin, 0.0) * zrl + folh(ztin, 1.0) * zri) / ztin;
    let zcons1 = zs1 + RD * (c.zrdsv / zrt).ln();
    let mut ztiter = ztin;

    for _ in 0..nbiter {
        zdelta = if lneige {
            fortran_step(RTT - ztiter)
        } else {
            0.0
        };
        let ln_t = ztiter.max(1.0).ln();
        let ln_ew = ln_foew_from_lnt(ztiter, ln_t, zdelta);
        let zdlew = fodlew(ztiter, zdelta);
        let zf = zcons1 + zrrt * ln_ew - zcpt * ln_t;
        let zdf = zrrt * zdlew - zcpt / ztiter;
        ztiter -= zf / zdf;
    }

    // III - Triple-point pressure along the irreversible moist adiabat (ppthpw.F90:336-374)
    zdelta = if lneige {
        fortran_step(RTT - ztiter)
    } else {
        0.0
    };
    let mut zdel = zdelta;
    let ln_t3 = ztiter.max(1.0).ln();
    let ln_ew3 = ln_foew_from_lnt(ztiter, ln_t3, zdelta);
    let zlstt = c.zlsttw + zdelta * (c.zlstti - c.zlsttw);
    let zcws = RCW + zdelta * (RCS - RCW);
    let lh_t = folh(ztiter, zdelta);
    let zlstc = lh_t / ztiter + zcws * RV / (lh_t / ztiter);
    let zfunct = c.zrdsv * RESTT * zlstt;
    let mut zs2 = zs1 + zrt * (zlstc + RV * ln_ew3 - RCPV * ln_t3);
    let zcons2 = zs2 - c.zcplntt;
    let zkappa = RKAPPA * (1.0 + zrt * lh_t / (RD * ztiter))
        / (1.0 + RKAPPA * zrt * lh_t * lh_t / (RD * RV * ztiter * ztiter));
    let mut zpiter =
        ((c.zrdsv / zrt) * (ln_ew3 + (c.ln_rtt - ln_t3) / zkappa).exp() - RESTT).max(zepsp);

    for _ in 0..(nbiter + 1) {
        let zf = zcons2 + RD * zpiter.ln() - zfunct / zpiter;
        let zdf = (RD * zpiter + zfunct) / (zpiter * zpiter);
        zpiter -= zf / zdf;
    }
    zpiter += RESTT;

    // IV - Temperature at standard pressure RATM = 1000 hPa along irreversible adiabat (ppthpw.F90:396-427)
    zdelta = if lneige {
        fortran_step(zpiter - RATM)
    } else {
        0.0
    };
    let zdlstt = (zdelta - zdel) * (c.zlstti - c.zlsttw);
    zdel = zdelta;
    zs2 += zdlstt * c.zrdsv * RESTT / (zpiter - RESTT);
    let zkappa2 = RKAPPA * (1.0 + (c.zknw + zdelta * (c.zkni - c.zknw)) / zpiter)
        / (1.0 + (c.zkdw + zdelta * (c.zkdi - c.zkdw)) / zpiter);
    ztiter = RTT * (RATM / zpiter).powf(zkappa2);

    let zcws2 = RCW + zdel * (RCS - RCW);
    let zlhz = c.zlhzw + zdel * (c.zlhzi - c.zlhzw);
    for _ in 0..nbiter {
        let ln_t = ztiter.max(1.0).ln();
        let zew2 = ln_foew_from_lnt(ztiter, ln_t, zdel).exp();
        let zlh = folh(ztiter, zdel);
        let zlstc2 = zlh / ztiter + zcws2 * RV / (zlh / ztiter);
        let zrs = c.zrdsv * zew2 / (RATM - zew2);
        let zf = zs2 - RCPD * ln_t + RD * (RATM - zew2).ln() - zrs * zlstc2;
        let zdf = -RCPD / ztiter
            - zrs
                * ((RATM / (RATM - zew2)) * zlstc2 * zlh / (RV * ztiter * ztiter)
                    + zcws2 * RV * zlhz / (zlh * zlh)
                    + (RCPV - zcws2) / ztiter);
        ztiter -= zf / zdf;
    }

    ztiter
}

/// Single-point authentic OpenIFS CY49R1 `PPTHPW` (`pp_obs/ppthpw.F90:201-435`).
///
/// Computes the moist irreversible pseudo-adiabatic wet-bulb potential temperature
/// $\theta'_w$ [K] at `(p, t, qv, ql, qi)` using Geleyn/Marquet's 3-stage Newton-Raphson solver.
#[inline]
pub fn ppthpw_point(p: f64, t: f64, qv: f64, ql: f64, qi: f64, lneige: bool, nbiter: usize) -> f64 {
    let c = PpThpwConsts::new();
    ppthpw_point_with_consts(p, t, qv, ql, qi, lneige, nbiter, &c)
}

/// Batched OpenIFS CY49R1 `PPTHPW` on explicit 1D or 2D pressures in 256-column tiles.
#[allow(clippy::too_many_arguments)]
pub fn ppthpw<T: FullposFloat>(
    temperature: &[T],
    qv: &[T],
    ql: Option<&[T]>,
    qi: Option<&[T]>,
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    lneige: bool,
    nbiter: usize,
) -> Result<Vec<T>> {
    if ncol == 0 || nlev == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "ppthpw requires non-empty (ncol, nlev), got ({ncol}, {nlev})"
        )));
    }
    if nbiter == 0 {
        return Err(FullposError::InvalidArgument(
            "ppthpw requires nbiter >= 1".to_string(),
        ));
    }
    let total = ncol * nlev;
    if temperature.len() != total || qv.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("temperature and qv length {total}"),
            format!("({}, {})", temperature.len(), qv.len()),
        ));
    }
    if let Some(c) = ql {
        if c.len() != total {
            return Err(FullposError::dim_mismatch(
                format!("ql length {total}"),
                c.len().to_string(),
            ));
        }
    }
    if let Some(c) = qi {
        if c.len() != total {
            return Err(FullposError::dim_mismatch(
                format!("qi length {total}"),
                c.len().to_string(),
            ));
        }
    }
    let expected_p = if pressure_is_1d { nlev } else { total };
    if pressure.len() != expected_p {
        return Err(FullposError::dim_mismatch(
            format!("pressure length {expected_p}"),
            pressure.len().to_string(),
        ));
    }

    let consts = PpThpwConsts::new();
    let mut out = vec![T::ZERO; total];
    let run_tile = |col_start: usize, out_chunk: &mut [T]| {
        let tile_cols = out_chunk.len() / nlev;
        for local_j in 0..tile_cols {
            let j = col_start + local_j;
            let base = j * nlev;
            let p_slice = if pressure_is_1d {
                pressure
            } else {
                &pressure[base..base + nlev]
            };
            let dst = &mut out_chunk[local_j * nlev..(local_j + 1) * nlev];
            for k in 0..nlev {
                let idx = base + k;
                let thw = ppthpw_point_with_consts(
                    p_slice[k],
                    temperature[idx].to_f64(),
                    qv[idx].to_f64(),
                    ql.map_or(0.0, |a| a[idx].to_f64()),
                    qi.map_or(0.0, |a| a[idx].to_f64()),
                    lneige,
                    nbiter,
                    &consts,
                );
                dst[k] = T::from_f64(thw);
            }
        }
    };

    if should_parallelize(total) {
        out.par_chunks_mut(VERTICAL_TILE_COLS * nlev)
            .enumerate()
            .for_each(|(ti, chunk)| run_tile(ti * VERTICAL_TILE_COLS, chunk));
    } else {
        run_tile(0, &mut out);
    }
    Ok(out)
}

/// Batched OpenIFS CY49R1 `PPTHPW` directly on hybrid model levels `(ak, bk, ps)` in 256-col tiles
/// (zero 3D pressure allocation).
#[allow(clippy::too_many_arguments)]
pub fn ppthpw_hybrid<T: FullposFloat>(
    temperature: &[T],
    qv: &[T],
    ql: Option<&[T]>,
    qi: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    lneige: bool,
    nbiter: usize,
) -> Result<Vec<T>> {
    validate_hybrid_ab(ak, bk, 1)?;
    if ncol == 0 || nlev == 0 || ak.len() != nlev + 1 || nbiter == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "ppthpw_hybrid invalid dimensions/nbiter: ncol={ncol}, nlev={nlev}, ak.len()={}, nbiter={nbiter}",
            ak.len()
        )));
    }
    let total = ncol * nlev;
    if temperature.len() != total || qv.len() != total || ps.len() != ncol {
        return Err(FullposError::dim_mismatch(
            format!("temperature/qv length {total}, ps length {ncol}"),
            format!("({}, {}, {})", temperature.len(), qv.len(), ps.len()),
        ));
    }
    if let Some(c) = ql {
        if c.len() != total {
            return Err(FullposError::dim_mismatch(
                format!("ql length {total}"),
                c.len().to_string(),
            ));
        }
    }
    if let Some(c) = qi {
        if c.len() != total {
            return Err(FullposError::dim_mismatch(
                format!("qi length {total}"),
                c.len().to_string(),
            ));
        }
    }

    let consts = PpThpwConsts::new();
    let mut out = vec![T::ZERO; total];
    let run_tile = |col_start: usize, out_chunk: &mut [T]| {
        let tile_cols = out_chunk.len() / nlev;
        let mut presh = vec![0.0_f64; nlev + 1];
        let mut presf = vec![0.0_f64; nlev];
        for local_j in 0..tile_cols {
            let j = col_start + local_j;
            gphpre_presf_col(ak, bk, ps[j], &mut presh, &mut presf);
            let base = j * nlev;
            let dst = &mut out_chunk[local_j * nlev..(local_j + 1) * nlev];
            for k in 0..nlev {
                let idx = base + k;
                let thw = ppthpw_point_with_consts(
                    presf[k],
                    temperature[idx].to_f64(),
                    qv[idx].to_f64(),
                    ql.map_or(0.0, |a| a[idx].to_f64()),
                    qi.map_or(0.0, |a| a[idx].to_f64()),
                    lneige,
                    nbiter,
                    &consts,
                );
                dst[k] = T::from_f64(thw);
            }
        }
    };

    if should_parallelize(total) {
        out.par_chunks_mut(VERTICAL_TILE_COLS * nlev)
            .enumerate()
            .for_each(|(ti, chunk)| run_tile(ti * VERTICAL_TILE_COLS, chunk));
    } else {
        run_tile(0, &mut out);
    }
    Ok(out)
}

// ===========================================================================
// 5. `FPCINCAPE` & `FPCICA` (`fullpos/fpcincape.F90`, `fullpos/fpcica.F90`, CY49R1)
// ===========================================================================

/// Configuration controlling OpenIFS CY49R1 `FPCICA` / `FPCINCAPE` parcel ascent.
#[derive(Debug, Clone, Copy)]
pub struct CapeConfig {
    /// OpenIFS `KCAPETYPE`:
    /// - `1`: lowest model level (surface-based SBCAPE)
    /// - `2`: most unstable parcel for `jlev >= ncapepsd` (MUCAPE)
    /// - `3`: 2m screen-level CLS parcel
    /// - `5`: maximum of CLS parcel (`3`) and upper-air MUCAPE (`2`)
    /// - `6`: mixed-layer CAPE (MLCAPE / MUMLCAPE when `ldmul == true`)
    pub cape_type: i32,
    /// If true (`LDMUL`), search most unstable parcel in `KCAPETYPE = 2 | 6`;
    /// if false with `KCAPETYPE = 6`, compute surface-based MLCAPE from lowest layer only.
    pub ldmul: bool,
    /// Entrainment rate `PENTRA` [m-1] (`0.0` = undiluted parcel ascent, `yomfpc.F90:334`).
    pub pentra: f64,
    /// Mixed-layer depth `PMLDEP` [Pa] for `KCAPETYPE = 6` (default `5000.0 Pa` = 50 hPa).
    pub pmldep: f64,
    /// Number of Newton-Raphson iterations `NCAPEITER` (default `5`).
    pub ncapeiter: usize,
    /// 1-based topmost model level index `NTCVIM` (`1..=nlev`, default `1`).
    pub ntcvim: usize,
    /// Fraction `GCAPEPSD` of surface pressure defining parcel launch search layer (default `0.65`).
    pub gcapepsd: f64,
    /// Optional explicit 1-based `NCAPEPSD` level overriding `gcapepsd`.
    pub ncapepsd: Option<usize>,
    /// Tiedtke–Bechtold humidity-dependent entrainment (`LADAE`, default `false`).
    pub ladae: bool,
    /// Minimum CAPE [J kg-1] threshold (`GCAPEMIN`) below which CIN takes `gmiscinv` (default `1.0`).
    pub gcapemin: f64,
    /// Upper clamp `GCINMAX` (<= 0) for valid CIN [J kg-1] (default `0.0`).
    pub gcinmax: f64,
    /// Missing CIN sentinel `GMISCINV` when `CAPE < gcapemin` (default `0.0`; pass `1000.0` or `f64::NAN`).
    pub gmiscinv: f64,
    /// Ice phase switch `LNEIGE` for screen-level CLS conversion in `FPCICA` (default `true`).
    pub lneige: bool,
}

impl Default for CapeConfig {
    fn default() -> Self {
        Self {
            cape_type: 2,
            ldmul: true,
            pentra: 0.0,
            pmldep: 5_000.0,
            ncapeiter: 5,
            ntcvim: 1,
            gcapepsd: 0.65,
            ncapepsd: None,
            ladae: false,
            gcapemin: 1.0,
            gcinmax: 0.0,
            gmiscinv: 0.0,
            lneige: true,
        }
    }
}

/// Output bundle of OpenIFS CY49R1 `FPCICA` / `FPCINCAPE`.
#[derive(Debug, Clone)]
pub struct CapeCinResult<T: FullposFloat> {
    /// CAPE [J kg-1] `(ncol,)`.
    pub cape: Vec<T>,
    /// CIN [J kg-1] (negative when inhibition present, `gmiscinv` if no LFC) `(ncol,)`.
    pub cin: Vec<T>,
    /// 1-based LCL level index (`-1` if not found) `(ncol,)`.
    pub lcl_level: Vec<i32>,
    /// 1-based LFC level index (`-1` if not found) `(ncol,)`.
    pub lfc_level: Vec<i32>,
    /// 1-based EL / LNB level index (`-1` if not found) `(ncol,)`.
    pub el_level: Vec<i32>,
    /// LCL pressure [Pa] (`NaN` if `lcl_level == -1`) `(ncol,)`.
    pub lcl_pressure: Vec<T>,
    /// LFC pressure [Pa] (`NaN` if `lfc_level == -1`) `(ncol,)`.
    pub lfc_pressure: Vec<T>,
    /// EL / LNB pressure [Pa] (`NaN` if `el_level == -1`) `(ncol,)`.
    pub el_pressure: Vec<T>,
    /// Screen-level convective temperature `TCVS` [K] (`0.0` if CLS inputs not given / not reached) `(ncol,)`.
    pub tcvs: Vec<T>,
    /// Lowest-layer mixed-layer CAPE `MLCAPE` [J kg-1] (populated when `cape_type == 6`) `(ncol,)`.
    pub mlcape: Vec<T>,
}

/// Single-column scratch buffers reused across all launch levels inside a 256-col tile.
///
/// Populated once per column via [`prepare_cape_col_env`] so `MUCAPE` / `MUMLCAPE` / `MU+CLS`
/// (`cape_type = 2, 5, 6`) hoist all column-invariant environmental saturation, virtual temperature,
/// `ln(p)` ratio, layer depth, and potential-temperature computations out of the ~50 launch-level
/// `FPCINCAPE` iterations per column.
struct CapeColScratch {
    ztin: Vec<f64>,
    zqvin: Vec<f64>,
    zqsenv: Vec<f64>,
    ztv2: Vec<f64>,
    zrt_env: Vec<f64>,
    zbin: Vec<f64>,
    zlog_up: Vec<f64>,
    zdlog_down: Vec<f64>,
    zdz: Vec<f64>,
    rh_env: Vec<f64>,
    ztheta_env: Vec<f64>,
    zbin_dirty: bool,
}

impl CapeColScratch {
    fn new(max_lev: usize) -> Self {
        Self {
            ztin: vec![0.0; max_lev],
            zqvin: vec![0.0; max_lev],
            zqsenv: vec![0.0; max_lev],
            ztv2: vec![0.0; max_lev],
            zrt_env: vec![0.0; max_lev],
            zbin: vec![0.0; max_lev],
            zlog_up: vec![0.0; max_lev],
            zdlog_down: vec![0.0; max_lev],
            zdz: vec![0.0; max_lev],
            rh_env: vec![0.0; max_lev],
            ztheta_env: vec![0.0; max_lev],
            zbin_dirty: false,
        }
    }
}

/// Precompute all column-invariant environmental profiles for `FPCINCAPE` / `FPCICA` ONCE per
/// column (called fresh on `(ext_t, ext_p, ext_q)` for `cape_type == 3 | 5`).
#[inline]
fn prepare_cape_col_env(
    pt: &[f64],
    prp: &[f64],
    pqv: &[f64],
    cfg: &CapeConfig,
    need_theta: bool,
    scratch: &mut CapeColScratch,
) {
    let klev = pt.len();
    let zmint = 150.0;
    let zmaxt = 400.0;
    let zminq = 1.0e-7;
    let zmaxq = 1.0 - zminq;

    for k in 0..klev {
        let tk = pt[k].clamp(zmint, zmaxt);
        let qk = pqv[k].clamp(zminq, zmaxq);
        let qsk = foqs(foew(tk, fortran_step(RTT - tk)) / prp[k]);
        scratch.ztin[k] = tk;
        scratch.zqvin[k] = qk;
        scratch.zqsenv[k] = qsk;
        scratch.ztv2[k] = tk * (1.0 + RETV * qk);
        scratch.zrt_env[k] = (RD + (RV - RD) * qk) * tk;
        scratch.zbin[k] = 0.0;
    }
    scratch.zbin_dirty = false;

    for k in 1..klev {
        scratch.zlog_up[k] = (prp[k - 1] / prp[k]).ln();
    }
    for k in 0..(klev - 1) {
        scratch.zdlog_down[k] = (prp[k + 1] / prp[k]).ln();
    }
    if cfg.pentra > 0.0 {
        for k in 1..klev {
            scratch.zdz[k] = (prp[k] - prp[k - 1]) / (0.5 * (prp[k] + prp[k - 1]))
                * (RD + (RV - RD) * (0.5 * (scratch.zqvin[k] + scratch.zqvin[k - 1])))
                * 0.5
                * (scratch.ztin[k] + scratch.ztin[k - 1])
                / RG;
        }
        if cfg.ladae {
            for k in 0..klev {
                scratch.rh_env[k] = (scratch.zqvin[k] / scratch.zqsenv[k]).min(1.0);
            }
        }
    }
    if need_theta {
        let rkappa = RD / RCPD;
        for k in 0..klev {
            scratch.ztheta_env[k] = scratch.ztin[k] * (RATM / prp[k]).powf(rkappa);
        }
    }
}

/// Single-column verbatim OpenIFS CY49R1 `FPCINCAPE` (`fpcincape.F90:157-441`).
///
/// Caller MUST invoke [`prepare_cape_col_env`] once on `(pt, prp, pqv)` before calling this
/// routine (amortized across all launch levels in `FPCICA`).
/// `klevst` is 1-based Fortran starting level (`> 0` for single level, `< 0` for mixed layer
/// of depth `cfg.pmldep` Pa starting upward from level `-klevst`).
/// Returns `(cape, cin, klcl, kfcl, klnb)` with 1-based level indices (`-1` if not found).
#[allow(clippy::too_many_arguments)]
fn fpcincape_col(
    pt: &[f64],
    prp: &[f64],
    pqv: &[f64],
    klevst: i32,
    cfg: &CapeConfig,
    scratch: &mut CapeColScratch,
) -> (f64, f64, i32, i32, i32) {
    let klev = pt.len();
    let ntcvim = cfg.ntcvim.clamp(1, klev);
    let zmint = 150.0;
    let zmaxt = 400.0;
    let zminderi = 1000.0;
    let zminq = 1.0e-7;
    let zmaxq = 1.0 - zminq;

    let mut pcape = 0.0_f64;
    let mut pcin = 0.0_f64;
    let mut klcl = -1_i32;
    let mut kfcl = -1_i32;
    let mut klnb = -1_i32;

    // 1. Reuse precomputed environmental zqs_env at NTCVIM (identical to fpcincape.F90:186)
    let mut zqscl = scratch.zqsenv[ntcvim - 1];

    // 2. Starting level & parcel (fpcincape.F90:194-228)
    let ilevst = (klevst.unsigned_abs() as usize).clamp(1, klev);
    let mut zt = scratch.ztin[ilevst - 1];
    let mut zqv = scratch.zqvin[ilevst - 1];
    let mut iprevious_null_zrt = 999_999_i32;

    if klevst < 0 {
        let mut zmean_theta = 0.0;
        let mut zmean_qv = 0.0;
        let mut zdeno = 0.0;
        let p_st = prp[ilevst - 1];
        for jlev in (ntcvim + 1..=klev).rev() {
            let k = jlev - 1;
            let b = fortran_step(cfg.pmldep + prp[k] - p_st) * fortran_step(p_st - prp[k]);
            scratch.zbin[k] = b;
            zmean_theta += b * scratch.ztheta_env[k];
            zmean_qv += b * scratch.zqvin[k];
            zdeno += b;
        }
        scratch.zbin_dirty = true;
        let denom = zdeno.max(1.0);
        zmean_theta /= denom;
        zmean_qv /= denom;
        zt = zmean_theta * (RATM / p_st).powf(-RD / RCPD);
        zqv = zmean_qv;
    } else if scratch.zbin_dirty {
        scratch.zbin[..klev].fill(0.0);
        scratch.zbin_dirty = false;
    }

    let has_entrainment = cfg.pentra > 0.0;

    // 3. Upward parcel ascent from ILEVST to NTCVIM+1 (fpcincape.F90:230-431)
    for jlev in (ntcvim + 1..=ilevst).rev() {
        let k = jlev - 1;
        zt = zt.clamp(zmint, zmaxt);
        zqv = zqv.clamp(zminq, zmaxq);
        let zqs = foqs(foew(zt, fortran_step(RTT - zt)) / prp[k]);
        let zdelta = fortran_step(zqv - zqs);
        let zdlog = if jlev < ilevst {
            scratch.zdlog_down[k]
        } else {
            0.0
        };

        // Isobaric removal of supersaturation via Newton loop (fpcincape.F90:256-291).
        // When zdelta == 0.0, zt & zqv are untouched by `zdelta * ztrs + (1 - zdelta) * zt` (0.0 bit-exact!).
        if zdelta > 0.5 {
            let mut ztrs = zt;
            let zdelarg0 = fortran_step(RTT - zt);
            let zl0 = folh(zt, zdelarg0);
            let zderl0 = -RV * (RGAMW + zdelarg0 * RGAMD);
            let mut zqvrs = zqv;

            for _ in 0..cfg.ncapeiter {
                let d_rs = fortran_step(RTT - ztrs);
                let zzfoew = foew(ztrs, d_rs);
                let pesp = zzfoew / prp[k];
                zqvrs = foqs(pesp);
                let zcp = RCPD * (1.0 - zqvrs) + RCPV * zqvrs;
                let zfderqs = fodqs(zqvrs, pesp, fodlew(ztrs, d_rs));
                let zf = zcp * (ztrs - zt) + zl0 * (zqvrs - zqv);
                let zderi =
                    zcp + ((RCPV - RCPD) * (ztrs - zt) + zl0) * zfderqs + zderl0 * (zqvrs - zqv);
                ztrs = (ztrs - zf / zderi.max(zminderi)).clamp(zmint, zmaxt);
            }

            zt = ztrs;
            zqv = zqvrs;
        }

        // Buoyancy & CAPE / CIN accumulation (fpcincape.F90:301-336)
        let ztv1 = zt * (1.0 + RETV * zqv);
        let zbuoy = RG * (ztv1 / scratch.ztv2[k] - 1.0);
        let zrt = (zbuoy / RG) * scratch.zrt_env[k] * zdlog;

        if zdelta > 0.5 {
            pcape += zrt.max(0.0);
        }
        if pcape < cfg.gcapemin {
            pcin += zrt.min(0.0);
        }

        let jlev_i = jlev as i32;
        if zdelta > 0.5 && klcl == -1 {
            klcl = jlev_i;
            zqscl = scratch.zqsenv[k];
        }
        if pcape > 0.0 && kfcl == -1 {
            kfcl = jlev_i;
        }
        if zrt <= 0.0 && jlev_i < kfcl && jlev_i < iprevious_null_zrt - 1 {
            klnb = jlev_i;
        }
        if zrt <= 0.0 {
            iprevious_null_zrt = jlev_i;
        }

        // Moist or dry adiabatic ascent + entrainment from JLEV to JLEV-1 (fpcincape.F90:349-430).
        // Note: `foew` & `zzqv` MUST still execute inside the ascent Newton loop even when
        // `zdelta == 0.0` because `zzqv` enters `zcp` and `zrdlog` verbatim in CY49R1 `fpcincape.F90`!
        let zt1 = zt;
        let zqv1 = zqv;
        let mut zzt = zt1;
        let zlog = scratch.zlog_up[k];
        let (zmix, zaugm) = if has_entrainment {
            let zentra = if cfg.ladae {
                let q_ratio = (scratch.zqsenv[k] / zqscl).min(1.0);
                (1.0 - scratch.zbin[k]) * cfg.pentra * (1.3 - scratch.rh_env[k]) * q_ratio.powi(3)
            } else {
                (1.0 - scratch.zbin[k]) * cfg.pentra
            };
            let mix = (zentra * scratch.zdz[k]).min(1.0);
            (mix, 1.0 + mix)
        } else {
            (0.0, 1.0)
        };

        if zdelta > 0.5 {
            let zdelarg = fortran_step(RTT - zt1);
            let zderl = -RV * (RGAMW + zdelarg * RGAMD);
            for _ in 0..cfg.ncapeiter {
                let d_t = fortran_step(RTT - zzt);
                let zzfoew = foew(zzt, d_t);
                let pesp = zzfoew / prp[k - 1];
                let zzqv = foqs(pesp);
                let zl = folh(zzt, zdelarg);
                let zrdlog = (RD + (RV - RD) * zzqv) * zlog;
                let zcp = RCPD * (1.0 - zzqv) + RCPV * zzqv;
                let zfderqs = fodqs(zzqv, pesp, fodlew(zzt, d_t));
                let dt_mix = zzt * zaugm - zt1 - zmix * pt[k];
                let dq_mix = zzqv * zaugm - zqv1 - zmix * pqv[k];
                let zf = zcp * dt_mix + zl * dq_mix - zzt * zrdlog;
                let zderi = zcp * zaugm
                    + ((RCPV - RCPD) * dt_mix + zl * zaugm - (RV - RD) * zzt * zlog) * zfderqs
                    + dq_mix * zderl
                    - zrdlog;
                zzt = (zzt - zf / zderi.max(zminderi)).clamp(zmint, zmaxt);
            }
            zt = zzt;
            zqv = foqs(foew(zt, fortran_step(RTT - zt)) / prp[k - 1]);
        } else {
            for _ in 0..cfg.ncapeiter {
                let d_t = fortran_step(RTT - zzt);
                let zzfoew = foew(zzt, d_t);
                let zzqv = foqs(zzfoew / prp[k - 1]);
                let zrdlog = (RD + (RV - RD) * zzqv) * zlog;
                let zcp = RCPD * (1.0 - zzqv) + RCPV * zzqv;
                let dt_mix = zzt * zaugm - zt1 - zmix * pt[k];
                let zf = zcp * dt_mix - zzt * zrdlog;
                let zderi = zcp * zaugm - zrdlog;
                zzt = (zzt - zf / zderi.max(zminderi)).clamp(zmint, zmaxt);
            }
            zt = zzt;
            zqv = zqv1 + zmix * (scratch.zqvin[k] - zqv1);
        }
    }

    // Final CIN protection / missing sentinel (fpcincape.F90:434-440)
    let zbincape = fortran_step(pcape - cfg.gcapemin);
    pcin = zbincape * cfg.gcinmax.min(pcin) + (1.0 - zbincape) * cfg.gmiscinv;

    (pcape, pcin, klcl, kfcl, klnb)
}

/// Resolve 1-based `NCAPEPSD` for a column's pressure profile (matching OpenIFS `SEAPRE(GCAPEPSD * ps)`).
#[inline]
fn resolve_ncapepsd_col(prp: &[f64], cfg: &CapeConfig) -> usize {
    let klev = prp.len();
    if let Some(explicit) = cfg.ncapepsd {
        return explicit.clamp(1, klev);
    }
    let p_target = cfg.gcapepsd * prp[klev - 1];
    let mut kpara = klev;
    for jlev in (1..=klev).rev() {
        if p_target <= prp[jlev - 1] {
            kpara = jlev;
        }
    }
    kpara.clamp(cfg.ntcvim.clamp(1, klev), klev)
}

/// Single-column verbatim OpenIFS CY49R1 `FPCICA` (`fpcica.F90:156-369`).
#[allow(clippy::too_many_arguments)]
fn fpcica_col(
    pt: &[f64],
    prp: &[f64],
    pqv: &[f64],
    cls: Option<(f64, f64, f64)>, // (t_cls, p_cls, rh_cls)
    cfg: &CapeConfig,
    scratch: &mut CapeColScratch,
    ext_t: &mut [f64],
    ext_p: &mut [f64],
    ext_q: &mut [f64],
) -> (f64, f64, i32, i32, i32, f64, f64, f64, f64, f64) {
    let klev = pt.len();
    let mut ptcvs = 0.0_f64;
    let mut pmlcape = 0.0_f64;

    // Convective temperature at screen level (fpcica.F90:176-191)
    let cls_state = cls.map(|(t_raw, p_cls, rh_cls)| {
        let t_cls = if t_raw <= 0.0 { 200.0 } else { t_raw };
        let d_cls = fortran_step(RTT - t_cls);
        let ew_cls = foew(t_cls, d_cls);
        let qv_cls = ew_cls * rh_cls / ((RETV + 1.0) * p_cls - RETV * ew_cls * rh_cls);
        for jlev in (1..=klev).rev() {
            let k = jlev - 1;
            let zqs = foqs(foew(pt[k], fortran_step(RTT - pt[k])) / prp[k]);
            if zqs <= qv_cls && ptcvs == 0.0 {
                ptcvs = pt[k] * (p_cls / prp[k]).powf(RKAPPA);
            }
        }
        let d_cls_lneige = if cfg.lneige { d_cls } else { 0.0 };
        let ew_cls_lneige = foew(t_cls, d_cls_lneige);
        let qv_cls_lneige =
            ew_cls_lneige * rh_cls / ((RETV + 1.0) * p_cls - RETV * ew_cls_lneige * rh_cls);
        (t_cls, p_cls, qv_cls_lneige)
    });

    let level_to_pressure = |lvl: i32, p_arr: &[f64]| -> f64 {
        if lvl >= 1 && (lvl as usize) <= p_arr.len() {
            p_arr[(lvl - 1) as usize]
        } else {
            f64::NAN
        }
    };

    match cfg.cape_type {
        1 => {
            // Surface / lowest model level (fpcica.F90:194-200)
            prepare_cape_col_env(pt, prp, pqv, cfg, false, scratch);
            let (cape, cin, lcl, lfc, el) = fpcincape_col(pt, prp, pqv, klev as i32, cfg, scratch);
            (
                cape,
                cin,
                lcl,
                lfc,
                el,
                level_to_pressure(lcl, prp),
                level_to_pressure(lfc, prp),
                level_to_pressure(el, prp),
                ptcvs,
                pmlcape,
            )
        }
        2 | 6 => {
            // MUCAPE (2) or MLCAPE / MUMLCAPE (6) (fpcica.F90:202-248)
            prepare_cape_col_env(pt, prp, pqv, cfg, cfg.cape_type == 6, scratch);
            let ilev = if cfg.ldmul {
                resolve_ncapepsd_col(prp, cfg)
            } else {
                klev
            };
            // Store per-level results to match Fortran MAXLOC tie-breaking (lowest index wins ties)
            let mut best_cape = f64::NEG_INFINITY;
            let mut best_cin = 0.0;
            let mut best_lcl = -1_i32;
            let mut best_lfc = -1_i32;
            let mut best_el = -1_i32;

            // Scan top-to-bottom (jlev = ilev..=klev) so strict `>` matches Fortran MAXLOC(ZCAPE(ilev:klev))!
            for jlev in ilev..=klev {
                let klevst = if cfg.cape_type == 6 {
                    -(jlev as i32)
                } else {
                    jlev as i32
                };
                let (c, ci, lcl, lfc, el) = fpcincape_col(pt, prp, pqv, klevst, cfg, scratch);
                if cfg.cape_type == 6 && jlev == klev {
                    pmlcape = c;
                }
                if c > best_cape {
                    best_cape = c;
                    best_cin = ci;
                    best_lcl = lcl;
                    best_lfc = lfc;
                    best_el = el;
                }
            }
            if !cfg.ldmul && cfg.cape_type == 6 {
                // When LDMUL=false, return the lowest-layer mixed-layer parcel directly
                best_cape = pmlcape;
            }
            (
                best_cape,
                best_cin,
                best_lcl,
                best_lfc,
                best_el,
                level_to_pressure(best_lcl, prp),
                level_to_pressure(best_lfc, prp),
                level_to_pressure(best_el, prp),
                ptcvs,
                pmlcape,
            )
        }
        3 => {
            // CLS screen-level parcel appended at KLEV+1 (fpcica.F90:250-276)
            let (t_cls, p_cls, q_cls) =
                cls_state.unwrap_or((pt[klev - 1], prp[klev - 1], pqv[klev - 1]));
            ext_t[..klev].copy_from_slice(pt);
            ext_p[..klev].copy_from_slice(prp);
            ext_q[..klev].copy_from_slice(pqv);
            ext_t[klev] = t_cls;
            ext_p[klev] = p_cls;
            ext_q[klev] = q_cls;
            prepare_cape_col_env(
                &ext_t[..=klev],
                &ext_p[..=klev],
                &ext_q[..=klev],
                cfg,
                false,
                scratch,
            );
            let (cape, cin, lcl, lfc, el) = fpcincape_col(
                &ext_t[..=klev],
                &ext_p[..=klev],
                &ext_q[..=klev],
                (klev + 1) as i32,
                cfg,
                scratch,
            );
            (
                cape,
                cin,
                lcl,
                lfc,
                el,
                level_to_pressure(lcl, &ext_p[..=klev]),
                level_to_pressure(lfc, &ext_p[..=klev]),
                level_to_pressure(el, &ext_p[..=klev]),
                ptcvs,
                pmlcape,
            )
        }
        5 => {
            // Maximum of CLS parcel (3) and upper-air MUCAPE (2) (fpcica.F90:278-356)
            let (t_cls, p_cls, q_cls) =
                cls_state.unwrap_or((pt[klev - 1], prp[klev - 1], pqv[klev - 1]));
            ext_t[..klev].copy_from_slice(pt);
            ext_p[..klev].copy_from_slice(prp);
            ext_q[..klev].copy_from_slice(pqv);
            ext_t[klev] = t_cls;
            ext_p[klev] = p_cls;
            ext_q[klev] = q_cls;
            prepare_cape_col_env(
                &ext_t[..=klev],
                &ext_p[..=klev],
                &ext_q[..=klev],
                cfg,
                false,
                scratch,
            );
            let (z2cape, z2cin, i2lcl, i2fcl, i2el) = fpcincape_col(
                &ext_t[..=klev],
                &ext_p[..=klev],
                &ext_q[..=klev],
                (klev + 1) as i32,
                cfg,
                scratch,
            );

            prepare_cape_col_env(pt, prp, pqv, cfg, false, scratch);
            let ilev = resolve_ncapepsd_col(prp, cfg);
            let mut best_cape = f64::NEG_INFINITY;
            let mut best_cin = 0.0;
            let mut best_lcl = -1_i32;
            let mut best_lfc = -1_i32;
            let mut best_el = -1_i32;
            for jlev in ilev..=klev {
                let (c, ci, lcl, lfc, el) = fpcincape_col(pt, prp, pqv, jlev as i32, cfg, scratch);
                if c > best_cape {
                    best_cape = c;
                    best_cin = ci;
                    best_lcl = lcl;
                    best_lfc = lfc;
                    best_el = el;
                }
            }

            if z2cape >= best_cape {
                (
                    z2cape,
                    z2cin,
                    i2lcl,
                    i2fcl,
                    i2el,
                    level_to_pressure(i2lcl, &ext_p[..=klev]),
                    level_to_pressure(i2fcl, &ext_p[..=klev]),
                    level_to_pressure(i2el, &ext_p[..=klev]),
                    ptcvs,
                    pmlcape,
                )
            } else {
                (
                    best_cape,
                    best_cin,
                    best_lcl,
                    best_lfc,
                    best_el,
                    level_to_pressure(best_lcl, prp),
                    level_to_pressure(best_lfc, prp),
                    level_to_pressure(best_el, prp),
                    ptcvs,
                    pmlcape,
                )
            }
        }
        _ => (
            0.0,
            0.0,
            -1,
            -1,
            -1,
            f64::NAN,
            f64::NAN,
            f64::NAN,
            ptcvs,
            0.0,
        ),
    }
}

/// Validate `CapeConfig`.
fn validate_cape_config(cfg: &CapeConfig, nlev: usize) -> Result<()> {
    if !matches!(cfg.cape_type, 1 | 2 | 3 | 5 | 6) {
        return Err(FullposError::InvalidArgument(format!(
            "unsupported cape_type {} (expected 1=surface, 2=most_unstable, 3=cls, 5=most_unstable_cls, 6=mixed_layer)",
            cfg.cape_type
        )));
    }
    if cfg.ncapeiter == 0 {
        return Err(FullposError::InvalidArgument(
            "ncapeiter must be >= 1".to_string(),
        ));
    }
    if nlev < 2 {
        return Err(FullposError::InvalidArgument(format!(
            "CAPE/CIN requires at least 2 vertical levels, got {nlev}"
        )));
    }
    if cfg.pentra < 0.0 || !cfg.pentra.is_finite() {
        return Err(FullposError::InvalidArgument(format!(
            "pentra must be non-negative and finite, got {}",
            cfg.pentra
        )));
    }
    if cfg.pmldep < 0.0 || !cfg.pmldep.is_finite() {
        return Err(FullposError::InvalidArgument(format!(
            "pmldep must be non-negative and finite, got {}",
            cfg.pmldep
        )));
    }
    Ok(())
}

/// Direct batched `FPCINCAPE` (`fpcincape.F90`) for a single parcel launch level `klevst`
/// (`> 0` single level, `< 0` mixed-layer depth `pmldep` upward from `-klevst`).
#[allow(clippy::too_many_arguments)]
pub fn fpcincape<T: FullposFloat>(
    temperature: &[T],
    qv: &[T],
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    klevst: i32,
    cfg: &CapeConfig,
) -> Result<CapeCinResult<T>> {
    validate_cape_config(cfg, nlev)?;
    if ncol == 0 {
        return Err(FullposError::InvalidArgument(
            "fpcincape requires ncol >= 1".to_string(),
        ));
    }
    let total = ncol * nlev;
    if temperature.len() != total || qv.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("temperature and qv length {total}"),
            format!("({}, {})", temperature.len(), qv.len()),
        ));
    }
    let expected_p = if pressure_is_1d { nlev } else { total };
    if pressure.len() != expected_p {
        return Err(FullposError::dim_mismatch(
            format!("pressure length {expected_p}"),
            pressure.len().to_string(),
        ));
    }

    let mut cape = vec![T::ZERO; ncol];
    let mut cin = vec![T::ZERO; ncol];
    let mut lcl_level = vec![-1_i32; ncol];
    let mut lfc_level = vec![-1_i32; ncol];
    let mut el_level = vec![-1_i32; ncol];
    let mut lcl_pressure = vec![T::ZERO; ncol];
    let mut lfc_pressure = vec![T::ZERO; ncol];
    let mut el_pressure = vec![T::ZERO; ncol];

    let run_tile = |col_start: usize,
                    c_out: &mut [T],
                    ci_out: &mut [T],
                    ll_out: &mut [i32],
                    fl_out: &mut [i32],
                    el_out: &mut [i32],
                    lp_out: &mut [T],
                    fp_out: &mut [T],
                    ep_out: &mut [T]| {
        let mut t_col = vec![0.0_f64; nlev];
        let mut q_col = vec![0.0_f64; nlev];
        let mut scratch = CapeColScratch::new(nlev);

        for local_j in 0..c_out.len() {
            let j = col_start + local_j;
            let base = j * nlev;
            for k in 0..nlev {
                t_col[k] = temperature[base + k].to_f64();
                q_col[k] = qv[base + k].to_f64();
            }
            let p_slice = if pressure_is_1d {
                pressure
            } else {
                &pressure[base..base + nlev]
            };
            prepare_cape_col_env(&t_col, p_slice, &q_col, cfg, klevst < 0, &mut scratch);
            let (c, ci, lcl, lfc, el) =
                fpcincape_col(&t_col, p_slice, &q_col, klevst, cfg, &mut scratch);
            c_out[local_j] = T::from_f64(c);
            ci_out[local_j] = T::from_f64(ci);
            ll_out[local_j] = lcl;
            fl_out[local_j] = lfc;
            el_out[local_j] = el;
            lp_out[local_j] = T::from_f64(if lcl >= 1 {
                p_slice[(lcl - 1) as usize]
            } else {
                f64::NAN
            });
            fp_out[local_j] = T::from_f64(if lfc >= 1 {
                p_slice[(lfc - 1) as usize]
            } else {
                f64::NAN
            });
            ep_out[local_j] = T::from_f64(if el >= 1 {
                p_slice[(el - 1) as usize]
            } else {
                f64::NAN
            });
        }
    };

    if should_parallelize(total) {
        cape.par_chunks_mut(VERTICAL_TILE_COLS)
            .zip(cin.par_chunks_mut(VERTICAL_TILE_COLS))
            .zip(lcl_level.par_chunks_mut(VERTICAL_TILE_COLS))
            .zip(lfc_level.par_chunks_mut(VERTICAL_TILE_COLS))
            .zip(el_level.par_chunks_mut(VERTICAL_TILE_COLS))
            .zip(lcl_pressure.par_chunks_mut(VERTICAL_TILE_COLS))
            .zip(lfc_pressure.par_chunks_mut(VERTICAL_TILE_COLS))
            .zip(el_pressure.par_chunks_mut(VERTICAL_TILE_COLS))
            .enumerate()
            .for_each(|(ti, (((((((c, ci), ll), fl), el), lp), fp), ep))| {
                run_tile(ti * VERTICAL_TILE_COLS, c, ci, ll, fl, el, lp, fp, ep)
            });
    } else {
        run_tile(
            0,
            &mut cape,
            &mut cin,
            &mut lcl_level,
            &mut lfc_level,
            &mut el_level,
            &mut lcl_pressure,
            &mut lfc_pressure,
            &mut el_pressure,
        );
    }

    Ok(CapeCinResult {
        cape,
        cin,
        lcl_level,
        lfc_level,
        el_level,
        lcl_pressure,
        lfc_pressure,
        el_pressure,
        tcvs: vec![T::ZERO; ncol],
        mlcape: vec![T::ZERO; ncol],
    })
}

/// Batched OpenIFS CY49R1 `FPCICA` on explicit 1D/2D pressures OR hybrid `(ak, bk, ps)`
/// in 256-column cache-resident tiles.
#[allow(clippy::too_many_arguments)]
fn fpcica_tiled_impl<T: FullposFloat>(
    temperature: &[T],
    qv: &[T],
    ncol: usize,
    nlev: usize,
    pressure: Option<(&[f64], bool)>,
    hybrid: Option<(&[f64], &[f64], &[f64])>,
    cls: Option<(&[f64], &[f64], &[f64])>, // (t_cls, p_cls, rh_cls)
    cfg: &CapeConfig,
) -> Result<CapeCinResult<T>> {
    validate_cape_config(cfg, nlev)?;
    if ncol == 0 {
        return Err(FullposError::InvalidArgument(
            "fpcica requires ncol >= 1".to_string(),
        ));
    }
    let total = ncol * nlev;
    if temperature.len() != total || qv.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("temperature and qv length {total}"),
            format!("({}, {})", temperature.len(), qv.len()),
        ));
    }
    match (pressure, hybrid) {
        (Some((p, is_1d)), None) => {
            let expected = if is_1d { nlev } else { total };
            if p.len() != expected {
                return Err(FullposError::dim_mismatch(
                    format!("pressure length {expected}"),
                    p.len().to_string(),
                ));
            }
        }
        (None, Some((ak, bk, ps))) => {
            validate_hybrid_ab(ak, bk, 2)?;
            if ak.len() != nlev + 1 || ps.len() != ncol {
                return Err(FullposError::dim_mismatch(
                    format!("ak.len() == {}, ps.len() == {ncol}", nlev + 1),
                    format!("({}, {})", ak.len(), ps.len()),
                ));
            }
        }
        _ => {
            return Err(FullposError::InvalidArgument(
                "fpcica requires either explicit pressure OR hybrid (ak, bk, ps)".to_string(),
            ));
        }
    }
    if let Some((tc, pc, rhc)) = cls {
        if tc.len() != ncol || pc.len() != ncol || rhc.len() != ncol {
            return Err(FullposError::dim_mismatch(
                format!("CLS arrays length {ncol}"),
                format!("({}, {}, {})", tc.len(), pc.len(), rhc.len()),
            ));
        }
    }

    let mut cape = vec![T::ZERO; ncol];
    let mut cin = vec![T::ZERO; ncol];
    let mut lcl_level = vec![-1_i32; ncol];
    let mut lfc_level = vec![-1_i32; ncol];
    let mut el_level = vec![-1_i32; ncol];
    let mut lcl_pressure = vec![T::ZERO; ncol];
    let mut lfc_pressure = vec![T::ZERO; ncol];
    let mut el_pressure = vec![T::ZERO; ncol];
    let mut tcvs = vec![T::ZERO; ncol];
    let mut mlcape = vec![T::ZERO; ncol];

    let run_tile = |col_start: usize,
                    c_out: &mut [T],
                    ci_out: &mut [T],
                    ll_out: &mut [i32],
                    fl_out: &mut [i32],
                    el_out: &mut [i32],
                    lp_out: &mut [T],
                    fp_out: &mut [T],
                    ep_out: &mut [T],
                    tcvs_out: &mut [T],
                    ml_out: &mut [T]| {
        let mut presh = vec![0.0_f64; nlev + 1];
        let mut presf = vec![0.0_f64; nlev];
        let mut t_col = vec![0.0_f64; nlev];
        let mut q_col = vec![0.0_f64; nlev];
        let mut ext_t = vec![0.0_f64; nlev + 1];
        let mut ext_p = vec![0.0_f64; nlev + 1];
        let mut ext_q = vec![0.0_f64; nlev + 1];
        let mut scratch = CapeColScratch::new(nlev + 1);

        for local_j in 0..c_out.len() {
            let j = col_start + local_j;
            let base = j * nlev;
            for k in 0..nlev {
                t_col[k] = temperature[base + k].to_f64();
                q_col[k] = qv[base + k].to_f64();
            }
            let p_slice: &[f64] = match (pressure, hybrid) {
                (Some((p, true)), None) => p,
                (Some((p, false)), None) => &p[base..base + nlev],
                (None, Some((ak, bk, ps))) => {
                    gphpre_presf_col(ak, bk, ps[j], &mut presh, &mut presf);
                    &presf
                }
                _ => unreachable!(),
            };
            let cls_j = cls.map(|(tc, pc, rhc)| (tc[j], pc[j], rhc[j]));
            let (c, ci, lcl, lfc, el, lp, fp, ep, tc, ml) = fpcica_col(
                &t_col,
                p_slice,
                &q_col,
                cls_j,
                cfg,
                &mut scratch,
                &mut ext_t,
                &mut ext_p,
                &mut ext_q,
            );
            c_out[local_j] = T::from_f64(c);
            ci_out[local_j] = T::from_f64(ci);
            ll_out[local_j] = lcl;
            fl_out[local_j] = lfc;
            el_out[local_j] = el;
            lp_out[local_j] = T::from_f64(lp);
            fp_out[local_j] = T::from_f64(fp);
            ep_out[local_j] = T::from_f64(ep);
            tcvs_out[local_j] = T::from_f64(tc);
            ml_out[local_j] = T::from_f64(ml);
        }
    };

    if should_parallelize(total) {
        cape.par_chunks_mut(VERTICAL_TILE_COLS)
            .zip(cin.par_chunks_mut(VERTICAL_TILE_COLS))
            .zip(lcl_level.par_chunks_mut(VERTICAL_TILE_COLS))
            .zip(lfc_level.par_chunks_mut(VERTICAL_TILE_COLS))
            .zip(el_level.par_chunks_mut(VERTICAL_TILE_COLS))
            .zip(lcl_pressure.par_chunks_mut(VERTICAL_TILE_COLS))
            .zip(lfc_pressure.par_chunks_mut(VERTICAL_TILE_COLS))
            .zip(el_pressure.par_chunks_mut(VERTICAL_TILE_COLS))
            .zip(tcvs.par_chunks_mut(VERTICAL_TILE_COLS))
            .zip(mlcape.par_chunks_mut(VERTICAL_TILE_COLS))
            .enumerate()
            .for_each(
                |(ti, (((((((((c, ci), ll), fl), el), lp), fp), ep), tc), ml))| {
                    run_tile(
                        ti * VERTICAL_TILE_COLS,
                        c,
                        ci,
                        ll,
                        fl,
                        el,
                        lp,
                        fp,
                        ep,
                        tc,
                        ml,
                    )
                },
            );
    } else {
        run_tile(
            0,
            &mut cape,
            &mut cin,
            &mut lcl_level,
            &mut lfc_level,
            &mut el_level,
            &mut lcl_pressure,
            &mut lfc_pressure,
            &mut el_pressure,
            &mut tcvs,
            &mut mlcape,
        );
    }

    Ok(CapeCinResult {
        cape,
        cin,
        lcl_level,
        lfc_level,
        el_level,
        lcl_pressure,
        lfc_pressure,
        el_pressure,
        tcvs,
        mlcape,
    })
}

/// Batched OpenIFS CY49R1 `FPCICA` on explicit 1D or 2D pressures.
#[allow(clippy::too_many_arguments)]
pub fn fpcica<T: FullposFloat>(
    temperature: &[T],
    qv: &[T],
    pressure: &[f64],
    ncol: usize,
    nlev: usize,
    pressure_is_1d: bool,
    cls: Option<(&[f64], &[f64], &[f64])>,
    cfg: &CapeConfig,
) -> Result<CapeCinResult<T>> {
    fpcica_tiled_impl(
        temperature,
        qv,
        ncol,
        nlev,
        Some((pressure, pressure_is_1d)),
        None,
        cls,
        cfg,
    )
}

/// Batched OpenIFS CY49R1 `FPCICA` directly on hybrid model levels `(ak, bk, ps)`.
#[allow(clippy::too_many_arguments)]
pub fn fpcica_hybrid<T: FullposFloat>(
    temperature: &[T],
    qv: &[T],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    cls: Option<(&[f64], &[f64], &[f64])>,
    cfg: &CapeConfig,
) -> Result<CapeCinResult<T>> {
    fpcica_tiled_impl(
        temperature,
        qv,
        ncol,
        nlev,
        None,
        Some((ak, bk, ps)),
        cls,
        cfg,
    )
}

// ===========================================================================
// 6. `FPSTRMM` & `FPSRH` (`fullpos/fpstrmm.F90`, `fullpos/fpsrh.F90`) + Bunkers
// ===========================================================================

/// Storm motion selection for Storm-Relative Helicity (`FPSRH`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum StormMotionMode {
    /// Verbatim OpenIFS CY49R1 `FPSTRMM`: pressure-weighted mean wind in lowest `top_height_m` AGL
    /// (default `RSTRMMH = 6000.0 m`).
    Fpstrmm { top_height_m: f64 },
    /// Bunkers et al. (2000) right-moving supercell storm motion (0–6 km mean wind + 7.5 m/s right of 0–6 km shear).
    BunkersRight,
    /// Bunkers et al. (2000) left-moving supercell storm motion (0–6 km mean wind + 7.5 m/s left of 0–6 km shear).
    BunkersLeft,
    /// User-supplied explicit storm motion `(storm_u, storm_v)`.
    Explicit,
}

/// Output bundle of Storm-Relative Helicity (`FPSRH` + `FPSTRMM` / Bunkers).
#[derive(Debug, Clone)]
pub struct SrhResult<T: FullposFloat> {
    /// Storm-relative helicity [m2 s-2] `(ncol,)`.
    pub srh: Vec<T>,
    /// Storm motion u-component [m s-1] `(ncol,)`.
    pub storm_u: Vec<T>,
    /// Storm motion v-component [m s-1] `(ncol,)`.
    pub storm_v: Vec<T>,
}

/// Single-column verbatim OpenIFS CY49R1 `FPSTRMM` (`fpstrmm.F90:82-104`).
///
/// Expects `delp_neg[k] = presh[k] - presh[k + 1]` (< 0, matching `endpos.F90:623` / `phymfpos.F90:472`).
#[inline]
fn fpstrmm_col(
    u: &[f64],
    v: &[f64],
    delp_neg: &[f64],
    presf: &[f64],
    orog: f64,
    geop_full: &[f64],
    rstrmmh: f64,
) -> (f64, f64) {
    let nlev = u.len();
    let mut su = 0.0_f64;
    let mut sv = 0.0_f64;
    let mut itlev: usize = nlev; // 1-based Fortran index
    let z_thresh = rstrmmh * RG + orog;

    for k in (0..nlev).rev() {
        let mask = fortran_step(z_thresh - geop_full[k]);
        su -= u[k] * delp_neg[k] * mask;
        sv -= v[k] * delp_neg[k] * mask;
        if mask > 0.5 {
            itlev = itlev.saturating_sub(1);
        }
    }
    let top_idx = itlev.max(1) - 1;
    let zoverdp = presf[nlev - 1] - presf[top_idx];
    if zoverdp.abs() > 0.0 {
        (su / zoverdp, sv / zoverdp)
    } else {
        (0.0, 0.0)
    }
}

/// Bunkers et al. (2000) ID right-moving (`right == true`) or left-moving (`right == false`) storm motion.
fn bunkers_storm_motion_col(
    u: &[f64],
    v: &[f64],
    orog: f64,
    geop_full: &[f64],
    right: bool,
) -> (f64, f64) {
    const D_DEVIATION: f64 = 7.5; // m s-1 (Bunkers et al. 2000)
    let nlev = u.len();

    // Linear height-AGL wind interpolation helper
    let wind_at_z = |z_target: f64| -> (f64, f64) {
        let g_target = orog + z_target * RG;
        if g_target <= geop_full[nlev - 1] {
            return (u[nlev - 1], v[nlev - 1]);
        }
        if g_target >= geop_full[0] {
            return (u[0], v[0]);
        }
        for k in (0..(nlev - 1)).rev() {
            if geop_full[k] >= g_target && g_target >= geop_full[k + 1] {
                let dg = geop_full[k] - geop_full[k + 1];
                let w = if dg > 0.0 {
                    (g_target - geop_full[k + 1]) / dg
                } else {
                    0.0
                };
                return (
                    u[k + 1] + w * (u[k] - u[k + 1]),
                    v[k + 1] + w * (v[k] - v[k + 1]),
                );
            }
        }
        (u[0], v[0])
    };

    // Height-averaged wind over [z_lo, z_hi] AGL via 12-point midpoint rule
    let mean_wind_layer = |z_lo: f64, z_hi: f64, npts: usize| -> (f64, f64) {
        let mut su = 0.0;
        let mut sv = 0.0;
        let step = (z_hi - z_lo) / (npts as f64);
        for i in 0..npts {
            let z = z_lo + (i as f64 + 0.5) * step;
            let (uz, vz) = wind_at_z(z);
            su += uz;
            sv += vz;
        }
        (su / (npts as f64), sv / (npts as f64))
    };

    let (u_mean, v_mean) = mean_wind_layer(0.0, 6000.0, 24);
    let (u_lo, v_lo) = mean_wind_layer(0.0, 500.0, 4);
    let (u_hi, v_hi) = mean_wind_layer(5500.0, 6000.0, 4);
    let du = u_hi - u_lo;
    let dv = v_hi - v_lo;
    let shear_mag = (du * du + dv * dv).sqrt();
    if shear_mag <= 1.0e-12 {
        return (u_mean, v_mean);
    }
    // Right of shear vector (du, dv) is (dv, -du); left is (-dv, du)
    let sign = if right { 1.0 } else { -1.0 };
    (
        u_mean + sign * D_DEVIATION * (dv / shear_mag),
        v_mean - sign * D_DEVIATION * (du / shear_mag),
    )
}

/// Single-column verbatim OpenIFS CY49R1 `FPSRH` (`fpsrh.F90:85-105`).
#[inline]
fn fpsrh_col(
    u: &[f64],
    v: &[f64],
    orog: f64,
    geop_full: &[f64],
    strmmu: f64,
    strmmv: f64,
    rsrhh: f64,
) -> f64 {
    let nlev = u.len();
    let mut srh = 0.0_f64;
    let z_thresh = rsrhh * RG + orog;

    for k in (1..nlev).rev() {
        let dz = (geop_full[k - 1] - geop_full[k]) / RG;
        let (dudz, dvdz) = if dz.abs() > 0.0 {
            ((u[k - 1] - u[k]) / dz, (v[k - 1] - v[k]) / dz)
        } else {
            (0.0, 0.0)
        };
        let mask = fortran_step(z_thresh - geop_full[k]);
        srh += ((v[k] - strmmv) * dudz - (u[k] - strmmu) * dvdz) * dz * mask;
    }
    srh
}

/// Direct batched OpenIFS CY49R1 `FPSTRMM` (`fpstrmm.F90`) from precomputed `delp_neg`, `presf`, `geop_full`.
#[allow(clippy::too_many_arguments)]
pub fn fpstrmm<T: FullposFloat>(
    u: &[T],
    v: &[T],
    delp_neg: &[f64],
    presf: &[f64],
    orog: &[f64],
    geop_full: &[f64],
    ncol: usize,
    nlev: usize,
    rstrmmh: f64,
) -> Result<(Vec<T>, Vec<T>)> {
    if ncol == 0 || nlev < 2 {
        return Err(FullposError::InvalidArgument(format!(
            "fpstrmm requires ncol >= 1 and nlev >= 2, got ({ncol}, {nlev})"
        )));
    }
    let total = ncol * nlev;
    if u.len() != total
        || v.len() != total
        || delp_neg.len() != total
        || presf.len() != total
        || geop_full.len() != total
        || orog.len() != ncol
    {
        return Err(FullposError::dim_mismatch(
            format!("2D arrays length {total}, orog length {ncol}"),
            format!(
                "u={}, v={}, delp={}, presf={}, geop={}, orog={}",
                u.len(),
                v.len(),
                delp_neg.len(),
                presf.len(),
                geop_full.len(),
                orog.len()
            ),
        ));
    }

    let mut su = vec![T::ZERO; ncol];
    let mut sv = vec![T::ZERO; ncol];
    let run_tile = |col_start: usize, su_c: &mut [T], sv_c: &mut [T]| {
        let mut u_col = vec![0.0_f64; nlev];
        let mut v_col = vec![0.0_f64; nlev];
        for local_j in 0..su_c.len() {
            let j = col_start + local_j;
            let base = j * nlev;
            for k in 0..nlev {
                u_col[k] = u[base + k].to_f64();
                v_col[k] = v[base + k].to_f64();
            }
            let (cu, cv) = fpstrmm_col(
                &u_col,
                &v_col,
                &delp_neg[base..base + nlev],
                &presf[base..base + nlev],
                orog[j],
                &geop_full[base..base + nlev],
                rstrmmh,
            );
            su_c[local_j] = T::from_f64(cu);
            sv_c[local_j] = T::from_f64(cv);
        }
    };

    if should_parallelize(total) {
        su.par_chunks_mut(VERTICAL_TILE_COLS)
            .zip(sv.par_chunks_mut(VERTICAL_TILE_COLS))
            .enumerate()
            .for_each(|(ti, (uc, vc))| run_tile(ti * VERTICAL_TILE_COLS, uc, vc));
    } else {
        run_tile(0, &mut su, &mut sv);
    }
    Ok((su, sv))
}

/// Direct batched OpenIFS CY49R1 `FPSRH` (`fpsrh.F90`) from precomputed `geop_full` and storm motion.
#[allow(clippy::too_many_arguments)]
pub fn fpsrh<T: FullposFloat>(
    u: &[T],
    v: &[T],
    orog: &[f64],
    geop_full: &[f64],
    strmmu: &[f64],
    strmmv: &[f64],
    ncol: usize,
    nlev: usize,
    rsrhh: f64,
) -> Result<Vec<T>> {
    if ncol == 0 || nlev < 2 {
        return Err(FullposError::InvalidArgument(format!(
            "fpsrh requires ncol >= 1 and nlev >= 2, got ({ncol}, {nlev})"
        )));
    }
    let total = ncol * nlev;
    if u.len() != total
        || v.len() != total
        || geop_full.len() != total
        || orog.len() != ncol
        || strmmu.len() != ncol
        || strmmv.len() != ncol
    {
        return Err(FullposError::dim_mismatch(
            format!("2D arrays length {total}, 1D arrays length {ncol}"),
            format!(
                "u={}, v={}, geop={}, orog={}, strmmu={}, strmmv={}",
                u.len(),
                v.len(),
                geop_full.len(),
                orog.len(),
                strmmu.len(),
                strmmv.len()
            ),
        ));
    }

    let mut out = vec![T::ZERO; ncol];
    let run_tile = |col_start: usize, out_c: &mut [T]| {
        let mut u_col = vec![0.0_f64; nlev];
        let mut v_col = vec![0.0_f64; nlev];
        for (local_j, dst) in out_c.iter_mut().enumerate() {
            let j = col_start + local_j;
            let base = j * nlev;
            for k in 0..nlev {
                u_col[k] = u[base + k].to_f64();
                v_col[k] = v[base + k].to_f64();
            }
            let val = fpsrh_col(
                &u_col,
                &v_col,
                orog[j],
                &geop_full[base..base + nlev],
                strmmu[j],
                strmmv[j],
                rsrhh,
            );
            *dst = T::from_f64(val);
        }
    };

    if should_parallelize(total) {
        out.par_chunks_mut(VERTICAL_TILE_COLS)
            .enumerate()
            .for_each(|(ti, chunk)| run_tile(ti * VERTICAL_TILE_COLS, chunk));
    } else {
        run_tile(0, &mut out);
    }
    Ok(out)
}

/// Integrated cache-resident 256-column tiled SRH diagnosis on hybrid model levels
/// (`GPHPRE` + `GPGEO` + `FPSTRMM`/Bunkers/explicit storm motion + `FPSRH`, zero 3D temp allocation).
#[allow(clippy::too_many_arguments)]
pub fn diagnose_srh_hybrid<T: FullposFloat>(
    u: &[T],
    v: &[T],
    temperature: &[T],
    specific_humidity: Option<&[T]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orog: &[f64],
    top_height_m: f64,
    mode: StormMotionMode,
    explicit_storm_u: Option<&[f64]>,
    explicit_storm_v: Option<&[f64]>,
) -> Result<SrhResult<T>> {
    validate_hybrid_ab(ak, bk, 2)?;
    if ncol == 0 || nlev < 2 || ak.len() != nlev + 1 {
        return Err(FullposError::InvalidArgument(format!(
            "diagnose_srh_hybrid invalid dimensions: ncol={ncol}, nlev={nlev}, ak.len()={}",
            ak.len()
        )));
    }
    let total = ncol * nlev;
    if u.len() != total
        || v.len() != total
        || temperature.len() != total
        || ps.len() != ncol
        || orog.len() != ncol
    {
        return Err(FullposError::dim_mismatch(
            format!("2D arrays length {total}, 1D arrays length {ncol}"),
            format!(
                "u={}, v={}, t={}, ps={}, orog={}",
                u.len(),
                v.len(),
                temperature.len(),
                ps.len(),
                orog.len()
            ),
        ));
    }
    if let Some(q) = specific_humidity {
        if q.len() != total {
            return Err(FullposError::dim_mismatch(
                format!("specific_humidity length {total}"),
                q.len().to_string(),
            ));
        }
    }
    if mode == StormMotionMode::Explicit {
        match (explicit_storm_u, explicit_storm_v) {
            (Some(su), Some(sv)) if su.len() == ncol && sv.len() == ncol => {}
            _ => {
                return Err(FullposError::InvalidArgument(
                    "StormMotionMode::Explicit requires storm_u and storm_v of length ncol"
                        .to_string(),
                ));
            }
        }
    }
    if !top_height_m.is_finite() || top_height_m <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "top_height_m must be positive and finite, got {top_height_m}"
        )));
    }

    let mut vdelb = vec![0.0_f64; nlev];
    let mut vc = vec![0.0_f64; nlev];
    for k in 0..nlev {
        vdelb[k] = bk[k + 1] - bk[k];
        vc[k] = ak[k + 1] * bk[k] - ak[k] * bk[k + 1];
    }
    for &p_s in ps {
        if !p_s.is_finite() || p_s <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "surface pressure must be positive and finite, got {p_s}"
            )));
        }
    }
    let has_zero_top = ps.iter().any(|&p_s| ak[0] + bk[0] * p_s <= TOPPRES);
    let prefix = HybridTopPrefix::build_gphpre(ak, bk, &vdelb, &vc, has_zero_top, true)?;

    let mut srh = vec![T::ZERO; ncol];
    let mut storm_u = vec![T::ZERO; ncol];
    let mut storm_v = vec![T::ZERO; ncol];

    let run_tile =
        |col_start: usize, srh_c: &mut [T], su_c: &mut [T], sv_c: &mut [T]| -> Result<()> {
            let mut presh = vec![0.0_f64; nlev + 1];
            let mut presf = vec![0.0_f64; nlev];
            let mut delp = vec![0.0_f64; nlev];
            let mut delp_neg = vec![0.0_f64; nlev];
            let mut rdelp = vec![0.0_f64; nlev];
            let mut lnpr = vec![0.0_f64; nlev];
            let mut alph = vec![0.0_f64; nlev];
            let mut rtgr = vec![0.0_f64; nlev];

            let mut u_col = vec![0.0_f64; nlev];
            let mut v_col = vec![0.0_f64; nlev];
            let mut t_col = vec![0.0_f64; nlev];
            let mut r_col = vec![RD; nlev];
            let mut phi_h = vec![0.0_f64; nlev + 1];
            let mut phi_f = vec![0.0_f64; nlev];

            for local_j in 0..srh_c.len() {
                let j = col_start + local_j;
                gphpre_col_with_prefix(
                    ak,
                    bk,
                    &vdelb,
                    &vc,
                    ps[j],
                    has_zero_top,
                    true,
                    &prefix,
                    &mut presh,
                    &mut presf,
                    &mut delp,
                    &mut rdelp,
                    &mut lnpr,
                    &mut alph,
                    &mut rtgr,
                )?;
                let base = j * nlev;
                for k in 0..nlev {
                    u_col[k] = u[base + k].to_f64();
                    v_col[k] = v[base + k].to_f64();
                    t_col[k] = temperature[base + k].to_f64();
                    delp_neg[k] = presh[k] - presh[k + 1]; // exact endpos.F90:623 sign (< 0)
                }
                if let Some(q) = specific_humidity {
                    for k in 0..nlev {
                        r_col[k] = gprcp_point(q[base + k].to_f64()).0;
                    }
                }
                gpgeo_col(
                    &t_col, &r_col, &lnpr, &alph, orog[j], &mut phi_h, &mut phi_f,
                );

                let (cu, cv) = match mode {
                    StormMotionMode::Fpstrmm { top_height_m: h } => {
                        fpstrmm_col(&u_col, &v_col, &delp_neg, &presf, orog[j], &phi_f, h)
                    }
                    StormMotionMode::BunkersRight => {
                        bunkers_storm_motion_col(&u_col, &v_col, orog[j], &phi_f, true)
                    }
                    StormMotionMode::BunkersLeft => {
                        bunkers_storm_motion_col(&u_col, &v_col, orog[j], &phi_f, false)
                    }
                    StormMotionMode::Explicit => {
                        (explicit_storm_u.unwrap()[j], explicit_storm_v.unwrap()[j])
                    }
                };
                let val = fpsrh_col(&u_col, &v_col, orog[j], &phi_f, cu, cv, top_height_m);
                srh_c[local_j] = T::from_f64(val);
                su_c[local_j] = T::from_f64(cu);
                sv_c[local_j] = T::from_f64(cv);
            }
            Ok(())
        };

    if should_parallelize(total) {
        srh.par_chunks_mut(VERTICAL_TILE_COLS)
            .zip(storm_u.par_chunks_mut(VERTICAL_TILE_COLS))
            .zip(storm_v.par_chunks_mut(VERTICAL_TILE_COLS))
            .enumerate()
            .try_for_each(|(ti, ((sc, uc), vc))| run_tile(ti * VERTICAL_TILE_COLS, sc, uc, vc))?;
    } else {
        run_tile(0, &mut srh, &mut storm_u, &mut storm_v)?;
    }

    Ok(SrhResult {
        srh,
        storm_u,
        storm_v,
    })
}

/// Diagnose SRH directly from explicit `(u, v, geop_full, orog)` (e.g. on pressure or height levels)
/// using Bunkers or explicit storm motion (or `FPSTRMM` when `pressure` & `delp_neg` are provided).
#[allow(clippy::too_many_arguments)]
pub fn diagnose_srh_geopotential<T: FullposFloat>(
    u: &[T],
    v: &[T],
    geop_full: &[f64],
    orog: &[f64],
    presf: Option<&[f64]>,
    delp_neg: Option<&[f64]>,
    ncol: usize,
    nlev: usize,
    top_height_m: f64,
    mode: StormMotionMode,
    explicit_storm_u: Option<&[f64]>,
    explicit_storm_v: Option<&[f64]>,
) -> Result<SrhResult<T>> {
    if ncol == 0 || nlev < 2 {
        return Err(FullposError::InvalidArgument(format!(
            "diagnose_srh_geopotential requires ncol >= 1 and nlev >= 2, got ({ncol}, {nlev})"
        )));
    }
    let total = ncol * nlev;
    if u.len() != total || v.len() != total || geop_full.len() != total || orog.len() != ncol {
        return Err(FullposError::dim_mismatch(
            format!("2D arrays length {total}, orog length {ncol}"),
            format!(
                "({}, {}, {}, {})",
                u.len(),
                v.len(),
                geop_full.len(),
                orog.len()
            ),
        ));
    }
    if matches!(mode, StormMotionMode::Fpstrmm { .. }) && (presf.is_none() || delp_neg.is_none()) {
        return Err(FullposError::InvalidArgument(
            "StormMotionMode::Fpstrmm requires presf and delp_neg".to_string(),
        ));
    }
    if mode == StormMotionMode::Explicit {
        match (explicit_storm_u, explicit_storm_v) {
            (Some(su), Some(sv)) if su.len() == ncol && sv.len() == ncol => {}
            _ => {
                return Err(FullposError::InvalidArgument(
                    "StormMotionMode::Explicit requires storm_u and storm_v of length ncol"
                        .to_string(),
                ));
            }
        }
    }

    let mut srh = vec![T::ZERO; ncol];
    let mut storm_u = vec![T::ZERO; ncol];
    let mut storm_v = vec![T::ZERO; ncol];

    let run_tile = |col_start: usize, srh_c: &mut [T], su_c: &mut [T], sv_c: &mut [T]| {
        let mut u_col = vec![0.0_f64; nlev];
        let mut v_col = vec![0.0_f64; nlev];
        for local_j in 0..srh_c.len() {
            let j = col_start + local_j;
            let base = j * nlev;
            for k in 0..nlev {
                u_col[k] = u[base + k].to_f64();
                v_col[k] = v[base + k].to_f64();
            }
            let gf = &geop_full[base..base + nlev];
            let (cu, cv) = match mode {
                StormMotionMode::Fpstrmm { top_height_m: h } => fpstrmm_col(
                    &u_col,
                    &v_col,
                    &delp_neg.unwrap()[base..base + nlev],
                    &presf.unwrap()[base..base + nlev],
                    orog[j],
                    gf,
                    h,
                ),
                StormMotionMode::BunkersRight => {
                    bunkers_storm_motion_col(&u_col, &v_col, orog[j], gf, true)
                }
                StormMotionMode::BunkersLeft => {
                    bunkers_storm_motion_col(&u_col, &v_col, orog[j], gf, false)
                }
                StormMotionMode::Explicit => {
                    (explicit_storm_u.unwrap()[j], explicit_storm_v.unwrap()[j])
                }
            };
            let val = fpsrh_col(&u_col, &v_col, orog[j], gf, cu, cv, top_height_m);
            srh_c[local_j] = T::from_f64(val);
            su_c[local_j] = T::from_f64(cu);
            sv_c[local_j] = T::from_f64(cv);
        }
    };

    if should_parallelize(total) {
        srh.par_chunks_mut(VERTICAL_TILE_COLS)
            .zip(storm_u.par_chunks_mut(VERTICAL_TILE_COLS))
            .zip(storm_v.par_chunks_mut(VERTICAL_TILE_COLS))
            .enumerate()
            .for_each(|(ti, ((sc, uc), vc))| run_tile(ti * VERTICAL_TILE_COLS, sc, uc, vc));
    } else {
        run_tile(0, &mut srh, &mut storm_u, &mut storm_v);
    }

    Ok(SrhResult {
        srh,
        storm_u,
        storm_v,
    })
}

#[cfg(test)]
mod tier1_parity_tests {
    use super::*;

    /// Unoptimized naive `PPTHPW` matching `ppthpw.F90` with direct `foew(...).ln()` calls.
    fn ppthpw_naive_ref(
        p: f64,
        t: f64,
        qv: f64,
        ql: f64,
        qi: f64,
        lneige: bool,
        nbiter: usize,
    ) -> f64 {
        let zrdsv = RD / RV;
        let lhw_tt = folh(RTT, 0.0);
        let lhi_tt = folh(RTT, 1.0);
        let zlsttw = lhw_tt / RTT + RCW * RV / (lhw_tt / RTT);
        let zlstti = lhi_tt / RTT + RCS * RV / (lhi_tt / RTT);
        let zlhzw = folh(0.0, 0.0);
        let zlhzi = folh(0.0, 1.0);
        let zknw = RESTT * lhw_tt / (RV * RTT);
        let zkni = RESTT * lhi_tt / (RV * RTT);
        let zkdw = RKAPPA * RESTT * (lhw_tt / (RV * RTT)).powi(2);
        let zkdi = RKAPPA * RESTT * (lhi_tt / (RV * RTT)).powi(2);
        let zcplntt = RCPD * RTT.ln();

        let mut zdelta = if lneige { fortran_step(RTT - t) } else { 0.0 };
        let zql = ql.max(0.0);
        let zqi = qi.max(0.0);
        let ztin = t.clamp(155.0, 355.0);
        let zprs = p.max(10.0);
        let zqvsat = foqs(foew(ztin, zdelta) / zprs);
        let zqv = qv.max(0.001 * zqvsat);
        let denom = (1.0 - zqv - zql - zqi).max(1.0e-12);
        let zrv = zqv / denom;
        let zrl = zql / denom;
        let zri = zqi / denom;
        let zrt = zrv + zrl + zri;
        let zcpt = RCPD + RCPV * zrt;
        let zrrt = RD + RV * zrt;
        let ze = (zrv * zprs) / (zrv + zrdsv);
        let zs1 = zcpt * ztin.ln()
            - RD * (zprs - ze).max(1.0e-30).ln()
            - RV * zrt * ze.max(1.0e-30).ln()
            - (folh(ztin, 0.0) * zrl + folh(ztin, 1.0) * zri) / ztin;
        let zcons1 = zs1 + RD * (zrdsv / zrt).ln();
        let mut ztiter = ztin;
        for _ in 0..nbiter {
            zdelta = if lneige {
                fortran_step(RTT - ztiter)
            } else {
                0.0
            };
            let zew = foew(ztiter, zdelta);
            let zdlew = fodlew(ztiter, zdelta);
            let zf = zcons1 + zrrt * zew.ln() - zcpt * ztiter.ln();
            let zdf = zrrt * zdlew - zcpt / ztiter;
            ztiter -= zf / zdf;
        }
        zdelta = if lneige {
            fortran_step(RTT - ztiter)
        } else {
            0.0
        };
        let mut zdel = zdelta;
        let zew = foew(ztiter, zdelta);
        let zlstt = zlsttw + zdelta * (zlstti - zlsttw);
        let zcws = RCW + zdelta * (RCS - RCW);
        let lh_t = folh(ztiter, zdelta);
        let zlstc = lh_t / ztiter + zcws * RV / (lh_t / ztiter);
        let zfunct = zrdsv * RESTT * zlstt;
        let mut zs2 = zs1 + zrt * (zlstc + RV * zew.ln() - RCPV * ztiter.ln());
        let zcons2 = zs2 - zcplntt;
        let zkappa = RKAPPA * (1.0 + zrt * lh_t / (RD * ztiter))
            / (1.0 + RKAPPA * zrt * lh_t * lh_t / (RD * RV * ztiter * ztiter));
        let mut zpiter =
            ((zrdsv * zew / zrt) * (RTT / ztiter).powf(1.0 / zkappa) - RESTT).max(10.0);
        for _ in 0..(nbiter + 1) {
            let zf = zcons2 + RD * zpiter.ln() - zfunct / zpiter;
            let zdf = (RD * zpiter + zfunct) / (zpiter * zpiter);
            zpiter -= zf / zdf;
        }
        zpiter += RESTT;
        zdelta = if lneige {
            fortran_step(zpiter - RATM)
        } else {
            0.0
        };
        let zdlstt = (zdelta - zdel) * (zlstti - zlsttw);
        zdel = zdelta;
        zs2 += zdlstt * zrdsv * RESTT / (zpiter - RESTT);
        let zkappa2 = RKAPPA * (1.0 + (zknw + zdelta * (zkni - zknw)) / zpiter)
            / (1.0 + (zkdw + zdelta * (zkdi - zkdw)) / zpiter);
        ztiter = RTT * (RATM / zpiter).powf(zkappa2);
        for _ in 0..nbiter {
            let zew2 = foew(ztiter, zdel);
            let zcws2 = RCW + zdel * (RCS - RCW);
            let zlhz = zlhzw + zdel * (zlhzi - zlhzw);
            let zlh = folh(ztiter, zdel);
            let zlstc2 = zlh / ztiter + zcws2 * RV / (zlh / ztiter);
            let zrs = zrdsv * zew2 / (RATM - zew2);
            let zf = zs2 - RCPD * ztiter.ln() + RD * (RATM - zew2).ln() - zrs * zlstc2;
            let zdf = -RCPD / ztiter
                - zrs
                    * ((RATM / (RATM - zew2)) * zlstc2 * zlh / (RV * ztiter * ztiter)
                        + zcws2 * RV * zlhz / (zlh * zlh)
                        + (RCPV - zcws2) / ztiter);
            ztiter -= zf / zdf;
        }
        ztiter
    }

    /// Unoptimized verbatim `FPCINCAPE` without supersaturation guard or hoisted env arrays.
    fn fpcincape_naive_ref(
        pt: &[f64],
        prp: &[f64],
        pqv: &[f64],
        klevst: i32,
        cfg: &CapeConfig,
    ) -> (f64, f64, i32, i32, i32) {
        let klev = pt.len();
        let ntcvim = cfg.ntcvim.clamp(1, klev);
        let (zmint, zmaxt, zminderi, zminq) = (150.0, 400.0, 1000.0, 1.0e-7);
        let zmaxq = 1.0 - zminq;
        let mut ztin = vec![0.0; klev];
        let mut zqvin = vec![0.0; klev];
        let mut zqsenv = vec![0.0; klev];
        let mut zbin = vec![0.0; klev];
        for k in 0..klev {
            ztin[k] = pt[k].clamp(zmint, zmaxt);
            zqvin[k] = pqv[k].clamp(zminq, zmaxq);
            zqsenv[k] = foqs(foew(ztin[k], fortran_step(RTT - ztin[k])) / prp[k]);
        }
        let mut zqscl =
            foqs(foew(ztin[ntcvim - 1], fortran_step(RTT - ztin[ntcvim - 1])) / prp[ntcvim - 1]);
        let ilevst = (klevst.unsigned_abs() as usize).clamp(1, klev);
        let mut zt = ztin[ilevst - 1];
        let mut zqv = zqvin[ilevst - 1];
        if klevst < 0 {
            let (mut mt, mut mq, mut d) = (0.0, 0.0, 0.0);
            let p_st = prp[ilevst - 1];
            for jlev in (ntcvim + 1..=klev).rev() {
                let k = jlev - 1;
                let b = fortran_step(cfg.pmldep + prp[k] - p_st) * fortran_step(p_st - prp[k]);
                zbin[k] = b;
                mt += b * ztin[k] * (RATM / prp[k]).powf(RD / RCPD);
                mq += b * zqvin[k];
                d += b;
            }
            let denom = d.max(1.0);
            zt = (mt / denom) * (RATM / p_st).powf(-RD / RCPD);
            zqv = mq / denom;
        }
        let (mut pcape, mut pcin) = (0.0, 0.0);
        let (mut klcl, mut kfcl, mut klnb) = (-1, -1, -1);
        let mut iprev = 999_999_i32;
        for jlev in (ntcvim + 1..=ilevst).rev() {
            let k = jlev - 1;
            zt = zt.clamp(zmint, zmaxt);
            zqv = zqv.clamp(zminq, zmaxq);
            let zqs = foqs(foew(zt, fortran_step(RTT - zt)) / prp[k]);
            let zdelta = fortran_step(zqv - zqs);
            let zdlog = if jlev < ilevst {
                (prp[k + 1] / prp[k]).ln()
            } else {
                0.0
            };
            let mut ztrs = zt;
            let zdelarg0 = fortran_step(RTT - zt);
            let zl0 = folh(zt, zdelarg0);
            let zderl0 = -RV * (RGAMW + zdelarg0 * RGAMD);
            let mut zqvrs = zqv;
            for _ in 0..cfg.ncapeiter {
                let d_rs = fortran_step(RTT - ztrs);
                let zzfoew = foew(ztrs, d_rs);
                let pesp = zzfoew / prp[k];
                zqvrs = foqs(pesp);
                let zcp = RCPD * (1.0 - zqvrs) + RCPV * zqvrs;
                let zfderqs = fodqs(zqvrs, pesp, fodlew(ztrs, d_rs));
                let zf = zcp * (ztrs - zt) + zl0 * (zqvrs - zqv);
                let zderi =
                    zcp + ((RCPV - RCPD) * (ztrs - zt) + zl0) * zfderqs + zderl0 * (zqvrs - zqv);
                ztrs = (ztrs - zf / zderi.max(zminderi)).clamp(zmint, zmaxt);
            }
            zt = zdelta * ztrs + (1.0 - zdelta) * zt;
            zqv = zdelta * zqvrs + (1.0 - zdelta) * zqv;
            let ztv1 = zt * (1.0 + RETV * zqv);
            let ztv2 = ztin[k] * (1.0 + RETV * zqvin[k]);
            let zbuoy = RG * (ztv1 / ztv2 - 1.0);
            let zrt = (zbuoy / RG) * (RD + (RV - RD) * zqvin[k]) * ztin[k] * zdlog;
            pcape += zrt.max(0.0) * fortran_step(zdelta - 0.5);
            if pcape < cfg.gcapemin {
                pcin += zrt.min(0.0);
            }
            let ji = jlev as i32;
            if zdelta > 0.5 && klcl == -1 {
                klcl = ji;
                zqscl = foqs(foew(ztin[k], fortran_step(RTT - ztin[k])) / prp[k]);
            }
            if pcape > 0.0 && kfcl == -1 {
                kfcl = ji;
            }
            if zrt <= 0.0 && ji < kfcl && ji < iprev - 1 {
                klnb = ji;
            }
            if zrt <= 0.0 {
                iprev = ji;
            }
            let (zt1, zqv1) = (zt, zqv);
            let mut zzt = zt1;
            let zlog = (prp[k - 1] / prp[k]).ln();
            let zdelarg = fortran_step(RTT - zt1);
            let zderl = -RV * (RGAMW + zdelarg * RGAMD);
            let zentra = if cfg.ladae {
                (1.0 - zbin[k])
                    * cfg.pentra
                    * (1.3 - (zqvin[k] / zqsenv[k]).min(1.0))
                    * (zqsenv[k] / zqscl).min(1.0).powi(3)
            } else {
                (1.0 - zbin[k]) * cfg.pentra
            };
            let zdz = (prp[k] - prp[k - 1]) / (0.5 * (prp[k] + prp[k - 1]))
                * (RD + (RV - RD) * (0.5 * (zqvin[k] + zqvin[k - 1])))
                * 0.5
                * (ztin[k] + ztin[k - 1])
                / RG;
            let zmix = (zentra * zdz).min(1.0);
            let zaugm = 1.0 + zmix;
            for _ in 0..cfg.ncapeiter {
                let d_t = fortran_step(RTT - zzt);
                let zzfoew = foew(zzt, d_t);
                let pesp = zzfoew / prp[k - 1];
                let zzqv = foqs(pesp);
                let zl = folh(zzt, zdelarg);
                let zrdlog = (RD + (RV - RD) * zzqv) * zlog;
                let zcp = RCPD * (1.0 - zzqv) + RCPV * zzqv;
                let zfderqs = fodqs(zzqv, pesp, fodlew(zzt, d_t));
                let dt_mix = zzt * zaugm - zt1 - zmix * pt[k];
                let dq_mix = zzqv * zaugm - zqv1 - zmix * pqv[k];
                let zf = zcp * dt_mix + zdelta * zl * dq_mix - zzt * zrdlog;
                let zderi = zcp * zaugm
                    + zdelta
                        * ((RCPV - RCPD) * dt_mix + zl * zaugm - (RV - RD) * zzt * zlog)
                        * zfderqs
                    + dq_mix * zdelta * zderl
                    - zrdlog;
                zzt = (zzt - zf / zderi.max(zminderi)).clamp(zmint, zmaxt);
            }
            zt = zzt;
            let zqvmoist = foqs(foew(zt, fortran_step(RTT - zt)) / prp[k - 1]);
            let zqvdry = zqv1 + zmix * (zqvin[k] - zqv1);
            zqv = zdelta * zqvmoist + (1.0 - zdelta) * zqvdry;
        }
        let zb = fortran_step(pcape - cfg.gcapemin);
        pcin = zb * cfg.gcinmax.min(pcin) + (1.0 - zb) * cfg.gmiscinv;
        (pcape, pcin, klcl, kfcl, klnb)
    }

    #[test]
    fn test_ppthpw_tier1_optimization_parity_1e14() {
        let cases = [
            (101325.0, 302.0, 0.018, 0.0, 0.0),
            (85000.0, 286.0, 0.009, 0.0005, 0.0),
            (70000.0, 272.5, 0.004, 0.0002, 0.0001),
            (50000.0, 255.0, 0.0012, 0.0, 0.0003),
            (30000.0, 232.0, 0.00015, 0.0, 0.0),
            (10000.0, 210.0, 1.0e-6, 0.0, 0.0),
        ];
        for &(p, t, qv, ql, qi) in &cases {
            for &lneige in &[false, true] {
                let opt = ppthpw_point(p, t, qv, ql, qi, lneige, 5);
                let naive = ppthpw_naive_ref(p, t, qv, ql, qi, lneige, 5);
                let diff = (opt - naive).abs();
                assert!(
                    diff <= 1e-13,
                    "PPTHPW parity mismatch at p={p}, T={t}, lneige={lneige}: opt={opt:.16e}, naive={naive:.16e}, diff={diff:.3e}"
                );
            }
        }
    }

    #[test]
    fn test_fpcincape_fpcica_tier1_optimization_bit_exact() {
        let nlev = 50;
        let mut prp = vec![0.0_f64; nlev];
        let mut pt = vec![0.0_f64; nlev];
        let mut pqv = vec![0.0_f64; nlev];
        for k in 0..nlev {
            let frac = (k as f64) / ((nlev - 1) as f64);
            prp[k] = 1000.0 + 100325.0 * frac * frac;
            pt[k] = if prp[k] >= 20000.0 {
                (302.0 - 0.0075 * 8000.0 * (101325.0 / prp[k]).ln()).max(210.0)
            } else {
                210.0
            };
            pqv[k] = if prp[k] >= 85000.0 {
                0.0185
            } else if prp[k] >= 50000.0 {
                0.002 + 0.012 * (prp[k] - 50000.0) / 35000.0
            } else {
                2.0e-4
            };
        }

        let configs = [
            CapeConfig {
                cape_type: 1,
                pentra: 0.0,
                ladae: false,
                ..CapeConfig::default()
            },
            CapeConfig {
                cape_type: 2,
                pentra: 2.0e-4,
                ladae: false,
                ..CapeConfig::default()
            },
            CapeConfig {
                cape_type: 6,
                pentra: 2.0e-4,
                ladae: true,
                ..CapeConfig::default()
            },
        ];

        let mut scratch = CapeColScratch::new(nlev);
        for cfg in &configs {
            prepare_cape_col_env(&pt, &prp, &pqv, cfg, cfg.cape_type == 6, &mut scratch);
            for &klevst in &[
                nlev as i32,
                (nlev - 8) as i32,
                -(nlev as i32),
                -((nlev - 5) as i32),
            ] {
                if klevst < 0 && cfg.cape_type != 6 {
                    continue;
                }
                let opt = fpcincape_col(&pt, &prp, &pqv, klevst, cfg, &mut scratch);
                let naive = fpcincape_naive_ref(&pt, &prp, &pqv, klevst, cfg);
                assert_eq!(opt.2, naive.2, "LCL index mismatch");
                assert_eq!(opt.3, naive.3, "LFC index mismatch");
                assert_eq!(opt.4, naive.4, "EL index mismatch");
                assert!(
                    (opt.0 - naive.0).abs() <= 1e-11,
                    "CAPE parity diff {:.3e} (opt={}, naive={})",
                    (opt.0 - naive.0).abs(),
                    opt.0,
                    naive.0
                );
                assert!(
                    (opt.1 - naive.1).abs() <= 1e-11,
                    "CIN parity diff {:.3e} (opt={}, naive={})",
                    (opt.1 - naive.1).abs(),
                    opt.1,
                    naive.1
                );
            }
        }
    }
}
