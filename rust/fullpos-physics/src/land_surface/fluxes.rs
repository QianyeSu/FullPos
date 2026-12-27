//! OpenIFS CY50R1 surface flux, skin conductivity, surface energy balance, and gust kernels:
//! - `vsflx_mod.F90` (`VSFLX`)
//! - `vlamsk_mod.F90` (`VLAMSK`)
//! - `surfseb_ctl_mod.F90` (`SURFSEB_CTL`)
//! - `sppgust_mod.F90` (`SPPGUST`)

use fullpos_core::streaming::{should_parallelize, STREAM_TILE_COLS};
use fullpos_core::thermo_constants::ThermodynamicConstants;
use fullpos_core::{
    split_col_tiles, wind_gust_turbulent_term_with_ratio, ColTileMut, FullposError, FullposFloat,
    Result,
};
use rayon::prelude::*;

use crate::convection::{adaptive_tile_plan, verify_all_lens, verify_len};

use super::{
    clamp_soil_type, clamp_veg_type, resolve_land_surface_env, validate_pos_finite_scalar,
    LandSurfaceConstants, ResolvedLandSurfaceEnv, NTILES, RVLAMSKS_TABLE, RVLAMSK_TABLE,
    SOIL_RLAMBDADRY_TABLE, SOIL_RLAMSAT1_TABLE, SOIL_RWSAT_TABLE,
};

// ===========================================================================
// 1. VSFLX — Surface Kinematic Fluxes
// ===========================================================================

/// Scalar output of [`diagnose_surface_kinematic_fluxes_point`] (`VSFLX`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SurfaceKinematicFluxes {
    /// Kinematic momentum flux `[m2 s-2]` (downward positive).
    pub kmfl: f64,
    /// Kinematic sensible heat flux `[K m s-1]` (downward positive).
    pub khfl: f64,
    /// Kinematic moisture flux `[kg kg-1 m s-1]` (downward positive).
    pub kqfl: f64,
}

/// Batch output of [`diagnose_surface_kinematic_fluxes_batch`] (`VSFLX`).
#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceKinematicFluxesBatch<T: FullposFloat> {
    /// Kinematic momentum flux `[m2 s-2]` (downward positive).
    pub kmfl: Vec<T>,
    /// Kinematic sensible heat flux `[K m s-1]` (downward positive).
    pub khfl: Vec<T>,
    /// Kinematic moisture flux `[kg kg-1 m s-1]` (downward positive).
    pub kqfl: Vec<T>,
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn vsflx_point_core(
    env: &ResolvedLandSurfaceEnv,
    zcons1: f64,
    zcons16: f64,
    u: f64,
    v: f64,
    t: f64,
    q: f64,
    ps: f64,
    cptgz_lev: f64,
    cpts: f64,
    qs: f64,
    cfm: f64,
    cfh: f64,
    cfq: f64,
    cair: f64,
    csat: f64,
    u_curr: f64,
    v_curr: f64,
) -> SurfaceKinematicFluxes {
    if !u.is_finite()
        || !v.is_finite()
        || !t.is_finite()
        || !q.is_finite()
        || !ps.is_finite()
        || !cptgz_lev.is_finite()
        || !cpts.is_finite()
        || !qs.is_finite()
        || !cfm.is_finite()
        || !cfh.is_finite()
        || !cfq.is_finite()
        || !cair.is_finite()
        || !csat.is_finite()
        || !u_curr.is_finite()
        || !v_curr.is_finite()
        || ps <= 0.0
    {
        return SurfaceKinematicFluxes {
            kmfl: f64::NAN,
            khfl: f64::NAN,
            kqfl: f64::NAN,
        };
    }
    let denom = env.cp_dry * (1.0 + env.ls.rvtmp2 * q);
    if denom == 0.0 || !denom.is_finite() {
        return SurfaceKinematicFluxes {
            kmfl: f64::NAN,
            khfl: f64::NAN,
            kqfl: f64::NAN,
        };
    }
    let zcdro = zcons1 * t * (1.0 + env.retv * q) / ps;
    let du = u - u_curr;
    let dv = v - v_curr;
    let kmfl = zcdro * cfm * (du * du + dv * dv).sqrt();
    let zkhfl = zcdro * cfh * (cptgz_lev - cpts);
    let kqfl = zcdro * cfq * (cair * q - csat * qs);
    let khfl = (zkhfl - zcons16 * t * kqfl) / denom;
    SurfaceKinematicFluxes { kmfl, khfl, kqfl }
}

/// Diagnose surface kinematic fluxes (`VSFLX`) at a single point with default constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_surface_kinematic_fluxes_point(
    u: f64,
    v: f64,
    t: f64,
    q: f64,
    ps: f64,
    cptgz_lev: f64,
    cpts: f64,
    qs: f64,
    cfm: f64,
    cfh: f64,
    cfq: f64,
    cair: f64,
    csat: f64,
    u_curr: f64,
    v_curr: f64,
    dt: f64,
    rvdifts: f64,
) -> Result<SurfaceKinematicFluxes> {
    diagnose_surface_kinematic_fluxes_point_with_constants(
        u, v, t, q, ps, cptgz_lev, cpts, qs, cfm, cfh, cfq, cair, csat, u_curr, v_curr, dt,
        rvdifts, None, None,
    )
}

/// Diagnose surface kinematic fluxes (`VSFLX`) at a single point with custom constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_surface_kinematic_fluxes_point_with_constants(
    u: f64,
    v: f64,
    t: f64,
    q: f64,
    ps: f64,
    cptgz_lev: f64,
    cpts: f64,
    qs: f64,
    cfm: f64,
    cfh: f64,
    cfq: f64,
    cair: f64,
    csat: f64,
    u_curr: f64,
    v_curr: f64,
    dt: f64,
    rvdifts: f64,
    constants: Option<&ThermodynamicConstants>,
    land_constants: Option<&LandSurfaceConstants>,
) -> Result<SurfaceKinematicFluxes> {
    validate_pos_finite_scalar(dt, "dt", "diagnose_surface_kinematic_fluxes")?;
    validate_pos_finite_scalar(rvdifts, "rvdifts", "diagnose_surface_kinematic_fluxes")?;
    let env = resolve_land_surface_env(constants, None, land_constants)?;
    let zcons1 = env.rd / (env.g * dt * rvdifts);
    let zcons16 = env.cp_dry * env.ls.rvtmp2;
    Ok(vsflx_point_core(
        &env, zcons1, zcons16, u, v, t, q, ps, cptgz_lev, cpts, qs, cfm, cfh, cfq, cair, csat,
        u_curr, v_curr,
    ))
}

/// Diagnose surface kinematic fluxes (`VSFLX`) over contiguous slices with default constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_surface_kinematic_fluxes_batch<T: FullposFloat>(
    u: &[T],
    v: &[T],
    t: &[T],
    q: &[T],
    ps: &[T],
    cptgz_lev: &[T],
    cpts: &[T],
    qs: &[T],
    cfm: &[T],
    cfh: &[T],
    cfq: &[T],
    cair: &[T],
    csat: &[T],
    u_curr: Option<&[T]>,
    v_curr: Option<&[T]>,
    dt: f64,
    rvdifts: f64,
) -> Result<SurfaceKinematicFluxesBatch<T>> {
    diagnose_surface_kinematic_fluxes_batch_with_constants(
        u, v, t, q, ps, cptgz_lev, cpts, qs, cfm, cfh, cfq, cair, csat, u_curr, v_curr, dt,
        rvdifts, None, None,
    )
}

/// Diagnose surface kinematic fluxes (`VSFLX`) over contiguous slices with custom constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_surface_kinematic_fluxes_batch_with_constants<T: FullposFloat>(
    u: &[T],
    v: &[T],
    t: &[T],
    q: &[T],
    ps: &[T],
    cptgz_lev: &[T],
    cpts: &[T],
    qs: &[T],
    cfm: &[T],
    cfh: &[T],
    cfq: &[T],
    cair: &[T],
    csat: &[T],
    u_curr: Option<&[T]>,
    v_curr: Option<&[T]>,
    dt: f64,
    rvdifts: f64,
    constants: Option<&ThermodynamicConstants>,
    land_constants: Option<&LandSurfaceConstants>,
) -> Result<SurfaceKinematicFluxesBatch<T>> {
    validate_pos_finite_scalar(dt, "dt", "diagnose_surface_kinematic_fluxes")?;
    validate_pos_finite_scalar(rvdifts, "rvdifts", "diagnose_surface_kinematic_fluxes")?;
    let n = u.len();
    verify_all_lens(
        &[
            ("u", u),
            ("v", v),
            ("t", t),
            ("q", q),
            ("ps", ps),
            ("cptgz_lev", cptgz_lev),
            ("cpts", cpts),
            ("qs", qs),
            ("cfm", cfm),
            ("cfh", cfh),
            ("cfq", cfq),
            ("cair", cair),
            ("csat", csat),
        ],
        n,
    )?;
    if let Some(uc) = u_curr {
        verify_len("u_curr", uc, n)?;
    }
    if let Some(vc) = v_curr {
        verify_len("v_curr", vc, n)?;
    }
    let env = resolve_land_surface_env(constants, None, land_constants)?;
    let zcons1 = env.rd / (env.g * dt * rvdifts);
    let zcons16 = env.cp_dry * env.ls.rvtmp2;

    let mut kmfl = vec![T::ZERO; n];
    let mut khfl = vec![T::ZERO; n];
    let mut kqfl = vec![T::ZERO; n];
    if n == 0 {
        return Ok(SurfaceKinematicFluxesBatch { kmfl, khfl, kqfl });
    }

    let (par, tile_cols) = adaptive_tile_plan(n, n);
    let run_tile = |(tile_idx, ((km_t, kh_t), kq_t)): (usize, ((&mut [T], &mut [T]), &mut [T]))| {
        let start = tile_idx * tile_cols;
        for lj in 0..km_t.len() {
            let i = start + lj;
            let uc = u_curr.map_or(0.0, |s| s[i].to_f64());
            let vc = v_curr.map_or(0.0, |s| s[i].to_f64());
            let out = vsflx_point_core(
                &env,
                zcons1,
                zcons16,
                u[i].to_f64(),
                v[i].to_f64(),
                t[i].to_f64(),
                q[i].to_f64(),
                ps[i].to_f64(),
                cptgz_lev[i].to_f64(),
                cpts[i].to_f64(),
                qs[i].to_f64(),
                cfm[i].to_f64(),
                cfh[i].to_f64(),
                cfq[i].to_f64(),
                cair[i].to_f64(),
                csat[i].to_f64(),
                uc,
                vc,
            );
            km_t[lj] = T::from_f64(out.kmfl);
            kh_t[lj] = T::from_f64(out.khfl);
            kq_t[lj] = T::from_f64(out.kqfl);
        }
    };
    if par {
        kmfl.par_chunks_mut(tile_cols)
            .zip(khfl.par_chunks_mut(tile_cols))
            .zip(kqfl.par_chunks_mut(tile_cols))
            .enumerate()
            .for_each(run_tile);
    } else {
        kmfl.chunks_mut(tile_cols)
            .zip(khfl.chunks_mut(tile_cols))
            .zip(kqfl.chunks_mut(tile_cols))
            .enumerate()
            .for_each(run_tile);
    }

    Ok(SurfaceKinematicFluxesBatch { kmfl, khfl, kqfl })
}

// ===========================================================================
// 2. VLAMSK — Tiled Skin Layer Conductivity
// ===========================================================================

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn vlamsk_col_core(
    env: &ResolvedLandSurfaceEnv,
    ntiles: usize,
    dt: f64,
    lsicoup: bool,
    leskti5: bool,
    leskti8: bool,
    tskm1m_col: &[f64; NTILES],
    tsrf_col: &[f64; NTILES],
    ldsice: bool,
    snm_top: f64,
    snm_total: f64,
    rsn_top: f64,
    wsa_top: f64,
    lam_l: f64,
    lam_sl: f64,
    lam_h: f64,
    lam_sh: f64,
    lam_dry_m: f64,
    w_sat_m: f64,
    lam_sat1_m: f64,
    out_col: &mut [f64; NTILES],
) {
    let ls = &env.ls;
    for jt in 0..ntiles {
        let tsk = tskm1m_col[jt];
        let ts = tsrf_col[jt];
        if !tsk.is_finite() || !ts.is_finite() {
            out_col[jt] = f64::NAN;
            continue;
        }
        out_col[jt] = match jt + 1 {
            1 | 9 => ls.rsnlarge,
            2 => {
                if lsicoup {
                    ls.rsnlarge
                } else if tsk > ts {
                    ls.rvlamsks_snow
                } else {
                    ls.rvlamsk_snow
                }
            }
            3 => ls.rsnlargewt,
            4 => {
                if tsk > ts {
                    lam_sl
                } else {
                    lam_l
                }
            }
            5 => {
                if tsk >= ts && tsk > ls.rsnrttemp {
                    ls.rsnlargesn
                } else if ldsice {
                    ls.zsnow_sice
                } else if !snm_total.is_finite() {
                    f64::NAN
                } else if snm_total > ls.rsn_glacier_thresh {
                    ls.zsnow_glacier
                } else {
                    ls.rsnsnow
                }
            }
            6 => {
                if tsk > ts {
                    lam_sh
                } else {
                    lam_h
                }
            }
            7 => {
                if tsk > ts {
                    lam_sh
                } else {
                    ls.rsnsnowhveg
                }
            }
            8 => {
                if tsk > ts {
                    ls.rvlamsks_desert
                } else {
                    ls.rvlamsk_desert
                }
            }
            10 => ls.rurbtc,
            _ => f64::NAN,
        };
    }

    // Tile 7 stability factor for explicit snow scheme / forest-snow mix
    if ntiles >= 7 {
        let jt = 6;
        if out_col[jt].is_finite() {
            if !snm_top.is_finite() || !rsn_top.is_finite() || rsn_top <= 0.0 {
                out_col[jt] = f64::NAN;
            } else {
                let zstabexsn =
                    dt / ((snm_top / rsn_top).max(ls.rqsncr) * ls.rhoci * rsn_top / ls.rhoice);
                out_col[jt] /= 1.0 + zstabexsn * out_col[jt];
            }
        }
    }

    // Optional new formulation for tile 5
    if leskti5 && ntiles >= 5 {
        let jt = 4;
        if !out_col[jt].is_finite()
            || !snm_top.is_finite()
            || !rsn_top.is_finite()
            || rsn_top <= 0.0
        {
            out_col[jt] = f64::NAN;
        } else {
            let ztmp1 = 1.0 / (snm_top / rsn_top).max(ls.rsminz);
            let zsnowsk = ls.fsntcondc * rsn_top * rsn_top + ls.fsntcondb * rsn_top + ls.fsntconda;
            out_col[jt] = 2.0 * zsnowsk * ztmp1;
        }
    }

    // Optional new formulation for tile 8
    if leskti8 && ntiles >= 8 {
        let jt = 7;
        let ts = tsrf_col[jt];
        if !out_col[jt].is_finite()
            || !ts.is_finite()
            || !wsa_top.is_finite()
            || !lam_dry_m.is_finite()
            || !w_sat_m.is_finite()
            || !lam_sat1_m.is_finite()
            || w_sat_m <= 0.0
        {
            out_col[jt] = f64::NAN;
        } else {
            let ztmp1 = 1.0 / ls.rdaw1;
            let zff = if ts < ls.rtf1 && ts > ls.rtf2 {
                0.5 * (1.0 - (env.rtf4 * (ts - env.rtf3)).sin())
            } else if ts <= ls.rtf2 {
                1.0
            } else {
                0.0
            };
            let kersten = ls.rkerst2 * (wsa_top / w_sat_m).max(ls.rkerst1).log10() + ls.rkerst3;
            let lam_sat = lam_sat1_m
                * ls.rlambdaice.powf(w_sat_m * zff)
                * ls.rlambdawat.powf(w_sat_m * (1.0 - zff));
            let fsoiltcond = lam_dry_m + kersten * (lam_sat - lam_dry_m);
            let zsnowsk = fsoiltcond.clamp(ls.rlambdamin, ls.rlambdamax);
            out_col[jt] = 2.0 * zsnowsk * ztmp1;
        }
    }
}

/// Diagnose tiled skin-layer thermal conductivity `[W m-2 K-1]` (`VLAMSK`) with default constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_skin_conductivity_batch<T: FullposFloat>(
    tskm1m: &[T],
    tsrf: &[T],
    snm_top: &[T],
    snm_total: Option<&[T]>,
    rsn_top: &[T],
    ldsice: &[bool],
    ktvl: &[u8],
    ktvh: &[u8],
    wsa_top: Option<&[T]>,
    ksoty: Option<&[u8]>,
    rvlamskl: Option<&[T]>,
    rvlamsksl: Option<&[T]>,
    rvlamskh: Option<&[T]>,
    rvlamsksh: Option<&[T]>,
    rlambdadrym: Option<&[T]>,
    rwsatm: Option<&[T]>,
    rlamsat1m: Option<&[T]>,
    ntiles: usize,
    ncol: usize,
    dt: f64,
    lsicoup: bool,
    leskti5: bool,
    leskti8: bool,
) -> Result<Vec<T>> {
    diagnose_skin_conductivity_batch_with_constants(
        tskm1m,
        tsrf,
        snm_top,
        snm_total,
        rsn_top,
        ldsice,
        ktvl,
        ktvh,
        wsa_top,
        ksoty,
        rvlamskl,
        rvlamsksl,
        rvlamskh,
        rvlamsksh,
        rlambdadrym,
        rwsatm,
        rlamsat1m,
        ntiles,
        ncol,
        dt,
        lsicoup,
        leskti5,
        leskti8,
        None,
        None,
    )
}

/// Diagnose tiled skin-layer thermal conductivity `[W m-2 K-1]` (`VLAMSK`) with custom constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_skin_conductivity_batch_with_constants<T: FullposFloat>(
    tskm1m: &[T],
    tsrf: &[T],
    snm_top: &[T],
    snm_total: Option<&[T]>,
    rsn_top: &[T],
    ldsice: &[bool],
    ktvl: &[u8],
    ktvh: &[u8],
    wsa_top: Option<&[T]>,
    ksoty: Option<&[u8]>,
    rvlamskl: Option<&[T]>,
    rvlamsksl: Option<&[T]>,
    rvlamskh: Option<&[T]>,
    rvlamsksh: Option<&[T]>,
    rlambdadrym: Option<&[T]>,
    rwsatm: Option<&[T]>,
    rlamsat1m: Option<&[T]>,
    ntiles: usize,
    ncol: usize,
    dt: f64,
    lsicoup: bool,
    leskti5: bool,
    leskti8: bool,
    constants: Option<&ThermodynamicConstants>,
    land_constants: Option<&LandSurfaceConstants>,
) -> Result<Vec<T>> {
    if !(1..=NTILES).contains(&ntiles) {
        return Err(FullposError::InvalidArgument(format!(
            "diagnose_skin_conductivity: ntiles must be in 1..={NTILES}, got {ntiles}"
        )));
    }
    validate_pos_finite_scalar(dt, "dt", "diagnose_skin_conductivity")?;
    let n_tiled = ntiles
        .checked_mul(ncol)
        .ok_or_else(|| FullposError::InvalidArgument("ntiles * ncol overflows usize".into()))?;
    verify_all_lens(&[("tskm1m", tskm1m), ("tsrf", tsrf)], n_tiled)?;
    verify_all_lens(&[("snm_top", snm_top), ("rsn_top", rsn_top)], ncol)?;
    if let Some(st) = snm_total {
        verify_len("snm_total", st, ncol)?;
    }
    if ldsice.len() != ncol || ktvl.len() != ncol || ktvh.len() != ncol {
        return Err(FullposError::InvalidArgument(format!(
            "diagnose_skin_conductivity: ldsice/ktvl/ktvh lengths ({}/{}/{}) must equal ncol ({ncol})",
            ldsice.len(),
            ktvl.len(),
            ktvh.len()
        )));
    }
    if let Some(ks) = ksoty {
        if ks.len() != ncol {
            return Err(FullposError::InvalidArgument(format!(
                "diagnose_skin_conductivity: ksoty length ({}) must equal ncol ({ncol})",
                ks.len()
            )));
        }
    }
    if leskti8 && wsa_top.is_none() {
        return Err(FullposError::InvalidArgument(
            "diagnose_skin_conductivity: wsa_top is required when leskti8=true".into(),
        ));
    }
    for (name, opt) in [
        ("wsa_top", wsa_top),
        ("rvlamskl", rvlamskl),
        ("rvlamsksl", rvlamsksl),
        ("rvlamskh", rvlamskh),
        ("rvlamsksh", rvlamsksh),
        ("rlambdadrym", rlambdadrym),
        ("rwsatm", rwsatm),
        ("rlamsat1m", rlamsat1m),
    ] {
        if let Some(s) = opt {
            verify_len(name, s, ncol)?;
        }
    }

    let env = resolve_land_surface_env(constants, None, land_constants)?;
    let mut out = vec![T::ZERO; n_tiled];
    if ncol == 0 {
        return Ok(out);
    }

    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(ntiles));
    let tiles = split_col_tiles(&mut out, ntiles, ncol, tile_cols)?;
    let run_tile = |mut tile: ColTileMut<'_, T>| {
        let j0 = tile.col_start();
        let width = tile.width();
        let mut tsk_col = [0.0_f64; NTILES];
        let mut tsrf_col = [0.0_f64; NTILES];
        let mut out_col = [0.0_f64; NTILES];
        for lj in 0..width {
            let j = j0 + lj;
            for jt in 0..ntiles {
                let idx = jt * ncol + j;
                tsk_col[jt] = tskm1m[idx].to_f64();
                tsrf_col[jt] = tsrf[idx].to_f64();
            }
            let vl = clamp_veg_type(ktvl[j] as usize);
            let vh = clamp_veg_type(ktvh[j] as usize);
            let st_idx = ksoty.map(|ks| clamp_soil_type(ks[j] as usize));
            let lam_l = rvlamskl.map_or(RVLAMSK_TABLE[vl], |s| s[j].to_f64());
            let lam_sl = rvlamsksl.map_or(RVLAMSKS_TABLE[vl], |s| s[j].to_f64());
            let lam_h = rvlamskh.map_or(RVLAMSK_TABLE[vh], |s| s[j].to_f64());
            let lam_sh = rvlamsksh.map_or(RVLAMSKS_TABLE[vh], |s| s[j].to_f64());
            let lam_dry_m = rlambdadrym.map_or_else(
                || st_idx.map_or(env.ls.rlambdadry, |si| SOIL_RLAMBDADRY_TABLE[si]),
                |s| s[j].to_f64(),
            );
            let w_sat_m = rwsatm.map_or_else(
                || st_idx.map_or(env.ls.rwsat, |si| SOIL_RWSAT_TABLE[si]),
                |s| s[j].to_f64(),
            );
            let lam_sat1_m = rlamsat1m.map_or_else(
                || st_idx.map_or(env.ls.rlamsat1, |si| SOIL_RLAMSAT1_TABLE[si]),
                |s| s[j].to_f64(),
            );
            let snm_t = snm_top[j].to_f64();
            let snm_tot = snm_total.map_or(snm_t, |s| s[j].to_f64());
            let wsa_t = wsa_top.map_or(0.0, |s| s[j].to_f64());

            vlamsk_col_core(
                &env,
                ntiles,
                dt,
                lsicoup,
                leskti5,
                leskti8,
                &tsk_col,
                &tsrf_col,
                ldsice[j],
                snm_t,
                snm_tot,
                rsn_top[j].to_f64(),
                wsa_t,
                lam_l,
                lam_sl,
                lam_h,
                lam_sh,
                lam_dry_m,
                w_sat_m,
                lam_sat1_m,
                &mut out_col,
            );
            tile.write_col_f64(lj, &out_col[..ntiles]);
        }
    };
    if par {
        tiles.into_par_iter().for_each(run_tile);
    } else {
        tiles.into_iter().for_each(run_tile);
    }

    Ok(out)
}

// ===========================================================================
// 3. SURFSEB_CTL — Surface Energy Balance & Skin Temperature
// ===========================================================================

/// Batch output of [`diagnose_surface_energy_balance_batch`] (`SURFSEB_CTL`).
#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceEnergyBalanceBatch<T: FullposFloat> {
    /// Tiled flux of dry static energy `[W m-2]`, shape `(ntiles, ncol)`.
    pub js: Vec<T>,
    /// Tiled moisture flux `[kg m-2 s-1]`, shape `(ntiles, ncol)`.
    pub jq: Vec<T>,
    /// New tiled dry static energy of skin `[J kg-1]`, shape `(ntiles, ncol)`.
    pub ssk: Vec<T>,
    /// New tiled skin temperature `[K]`, shape `(ntiles, ncol)`.
    pub tsk: Vec<T>,
    /// Tiled sensible heat flux `[W m-2]`, shape `(ntiles, ncol)`.
    pub ssh: Vec<T>,
    /// Tiled latent heat flux `[W m-2]`, shape `(ntiles, ncol)`.
    pub slh: Vec<T>,
    /// Tiled net thermal (longwave) radiation `[W m-2]`, shape `(ntiles, ncol)`.
    pub str: Vec<T>,
    /// Tiled ground heat flux `[W m-2]`, shape `(ntiles, ncol)`.
    pub g0: Vec<T>,
    /// New lowest-model-level dry static energy `[J kg-1]`, shape `(ncol,)`.
    pub sl: Vec<T>,
    /// New lowest-model-level specific humidity `[kg kg-1]`, shape `(ncol,)`.
    pub ql: Vec<T>,
}

#[derive(Clone, Copy)]
struct SebTileIn {
    sskm1m: f64,
    tskm1m: f64,
    qskm1m: f64,
    dqsdt: f64,
    rhochu: f64,
    rhocqu: f64,
    alphal: f64,
    alphas: f64,
    ssrfl: f64,
    frti: f64,
    tsrf: f64,
    lamsk: f64,
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn surfseb_col_core(
    env: &ResolvedLandSurfaceEnv,
    ntiles: usize,
    lelwdd: bool,
    lelwtl: bool,
    tiles: &[SebTileIn; NTILES],
    slrfl: f64,
    tskrad: f64,
    emis: f64,
    asl: f64,
    bsl: f64,
    aql: f64,
    bql: f64,
    hlice: f64,
    out_js: &mut [f64; NTILES],
    out_jq: &mut [f64; NTILES],
    out_ssk: &mut [f64; NTILES],
    out_tsk: &mut [f64; NTILES],
    out_ssh: &mut [f64; NTILES],
    out_slh: &mut [f64; NTILES],
    out_str: &mut [f64; NTILES],
    out_g0: &mut [f64; NTILES],
) -> (f64, f64) {
    let mut bad = !slrfl.is_finite()
        || !tskrad.is_finite()
        || !emis.is_finite()
        || !asl.is_finite()
        || !bsl.is_finite()
        || !aql.is_finite()
        || !bql.is_finite()
        || !hlice.is_finite()
        || (!lelwdd && tskrad == 0.0);
    if !bad {
        for tile in tiles.iter().take(ntiles) {
            if !tile.sskm1m.is_finite()
                || !tile.tskm1m.is_finite()
                || !tile.qskm1m.is_finite()
                || !tile.dqsdt.is_finite()
                || !tile.rhochu.is_finite()
                || !tile.rhocqu.is_finite()
                || !tile.alphal.is_finite()
                || !tile.alphas.is_finite()
                || !tile.ssrfl.is_finite()
                || !tile.frti.is_finite()
                || !tile.tsrf.is_finite()
                || !tile.lamsk.is_finite()
                || tile.sskm1m == 0.0
            {
                bad = true;
                break;
            }
        }
    }
    if bad {
        for jt in 0..ntiles {
            out_js[jt] = f64::NAN;
            out_jq[jt] = f64::NAN;
            out_ssk[jt] = f64::NAN;
            out_tsk[jt] = f64::NAN;
            out_ssh[jt] = f64::NAN;
            out_slh[jt] = f64::NAN;
            out_str[jt] = f64::NAN;
            out_g0[jt] = f64::NAN;
        }
        return (f64::NAN, f64::NAN);
    }

    let ls = &env.ls;
    let (zlice, zlwat) = if hlice > ls.rh_ice_min_flk {
        (1.0, 0.0)
    } else {
        (0.0, 1.0)
    };
    let zdlwdt = if lelwdd {
        -4.0 * emis * ls.rsigma * tskrad * tskrad * tskrad
    } else {
        4.0 * (slrfl / tskrad)
    };

    let mut zicptm1 = [0.0_f64; NTILES];
    let mut zdss1 = [0.0_f64; NTILES];
    let mut zdss2 = [0.0_f64; NTILES];
    let mut zdss4 = [0.0_f64; NTILES];
    let mut zdjs1 = [0.0_f64; NTILES];
    let mut zdjs2 = [0.0_f64; NTILES];
    let mut zdjs4 = [0.0_f64; NTILES];
    let mut zdjq1 = [0.0_f64; NTILES];
    let mut zdjq2 = [0.0_f64; NTILES];
    let mut zdjq4 = [0.0_f64; NTILES];

    let mut zejs1 = 0.0_f64;
    let mut zejs2 = 0.0_f64;
    let mut zejs4 = 0.0_f64;
    let mut zejq1 = 0.0_f64;
    let mut zejq2 = 0.0_f64;
    let mut zejq4 = 0.0_f64;

    for jt in 0..ntiles {
        let t = tiles[jt];
        let tile_id = jt + 1;
        let icp = t.tskm1m / t.sskm1m;
        zicptm1[jt] = icp;
        let zcjs1 = t.rhochu;
        let zcjs3 = -t.rhochu;
        let zcjq2 = t.rhocqu * t.alphal;
        let zcjq3 = -t.rhocqu * t.alphas * t.dqsdt * icp;
        let zcjq4 = -t.rhocqu * t.alphas * (t.qskm1m - t.dqsdt * t.tskm1m);

        let zlam = match tile_id {
            2 | 5 => ls.rlstt,
            9 => env.rlvtt * zlwat + ls.rlstt * zlice,
            _ => env.rlvtt,
        };
        let zfrsr = match tile_id {
            3 | 4 => 1.0 - ls.rvtrsr_low,
            6 | 7 => 1.0 - ls.rvtrsr_high,
            _ => 1.0,
        };

        let zcoef1 = zlam - env.cp_dry * t.tskm1m * ls.rvtmp2;
        let zz = (zdlwdt - t.lamsk) * icp + zcjs3 + zcoef1 * zcjq3;
        let zizz = 1.0 / zz;

        zdss1[jt] = -zcjs1 * zizz;
        zdss2[jt] = -zcoef1 * zcjq2 * zizz;
        zdss4[jt] =
            (-t.ssrfl * zfrsr - slrfl + zdlwdt * tskrad - zcoef1 * zcjq4 - t.lamsk * t.tsrf) * zizz;
        zdjs1[jt] = zcjs1 + zcjs3 * zdss1[jt];
        zdjs2[jt] = zcjs3 * zdss2[jt];
        zdjs4[jt] = zcjs3 * zdss4[jt];
        zdjq1[jt] = zcjq3 * zdss1[jt];
        zdjq2[jt] = zcjq2 + zcjq3 * zdss2[jt];
        zdjq4[jt] = zcjq3 * zdss4[jt] + zcjq4;

        zejs1 += t.frti * zdjs1[jt];
        zejs2 += t.frti * zdjs2[jt];
        zejs4 += t.frti * zdjs4[jt];
        zejq1 += t.frti * zdjq1[jt];
        zejq2 += t.frti * zdjq2[jt];
        zejq4 += t.frti * zdjq4[jt];
    }

    let zz1 = 1.0 - asl * zejs1;
    let zz2 = aql * zejs2;
    let zz3 = bsl * zejs1 + bql * zejs2 + zejs4;
    let zy1 = 1.0 - aql * zejq2;
    let zy2 = asl * zejq1;
    let zy3 = bsl * zejq1 + bql * zejq2 + zejq4;

    let zizz = 1.0 / (zz1 * zy1 - zz2 * zy2);
    let zjq = (zz3 * zy2 + zz1 * zy3) * zizz;
    let zjs = (zz2 * zy3 + zz3 * zy1) * zizz;

    let psl = asl * zjs + bsl;
    let pql = aql * zjq + bql;

    let mut ztskmean = 0.0_f64;
    for jt in 0..ntiles {
        let t = tiles[jt];
        let tile_id = jt + 1;
        let zlam = match tile_id {
            2 | 5 => ls.rlstt,
            9 => env.rlvtt * zlwat + ls.rlstt * zlice,
            _ => env.rlvtt,
        };
        let pssk = zdss1[jt] * psl + zdss2[jt] * pql + zdss4[jt];
        let pjs = zdjs1[jt] * psl + zdjs2[jt] * pql + zdjs4[jt];
        let pjq = zdjq1[jt] * psl + zdjq2[jt] * pql + zdjq4[jt];
        let ptsk = pssk * zicptm1[jt];

        out_ssk[jt] = pssk;
        out_js[jt] = pjs;
        out_jq[jt] = pjq;
        out_tsk[jt] = ptsk;
        out_ssh[jt] = pjs - env.cp_dry * t.tskm1m * ls.rvtmp2 * pjq;
        out_slh[jt] = zlam * pjq;
        out_str[jt] = slrfl + zdlwdt * (ptsk - tskrad);
        out_g0[jt] = t.lamsk * (ptsk - t.tsrf);
        ztskmean += t.frti * ptsk;
    }

    if lelwtl {
        let zdlwdtstar = -4.0 * emis * ls.rsigma * ztskmean * ztskmean * ztskmean;
        for jt in 0..ntiles {
            out_str[jt] = slrfl + zdlwdtstar * (out_tsk[jt] - ztskmean);
        }
    }

    (psl, pql)
}

/// Diagnose tiled surface energy balance & skin temperature (`SURFSEB_CTL`) with default constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_surface_energy_balance_batch<T: FullposFloat>(
    sskm1m: &[T],
    tskm1m: &[T],
    qskm1m: &[T],
    dqsdt: &[T],
    rhochu: &[T],
    rhocqu: &[T],
    alphal: &[T],
    alphas: &[T],
    ssrfl: &[T],
    frti: &[T],
    tsrf: &[T],
    lamsk: &[T],
    slrfl: &[T],
    tskrad: &[T],
    emis: &[T],
    asl: &[T],
    bsl: &[T],
    aql: &[T],
    bql: &[T],
    hlice: Option<&[T]>,
    ntiles: usize,
    ncol: usize,
    lelwdd: bool,
    lelwtl: bool,
) -> Result<SurfaceEnergyBalanceBatch<T>> {
    diagnose_surface_energy_balance_batch_with_constants(
        sskm1m, tskm1m, qskm1m, dqsdt, rhochu, rhocqu, alphal, alphas, ssrfl, frti, tsrf, lamsk,
        slrfl, tskrad, emis, asl, bsl, aql, bql, hlice, ntiles, ncol, lelwdd, lelwtl, None, None,
    )
}

/// Diagnose tiled surface energy balance & skin temperature (`SURFSEB_CTL`) with custom constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_surface_energy_balance_batch_with_constants<T: FullposFloat>(
    sskm1m: &[T],
    tskm1m: &[T],
    qskm1m: &[T],
    dqsdt: &[T],
    rhochu: &[T],
    rhocqu: &[T],
    alphal: &[T],
    alphas: &[T],
    ssrfl: &[T],
    frti: &[T],
    tsrf: &[T],
    lamsk: &[T],
    slrfl: &[T],
    tskrad: &[T],
    emis: &[T],
    asl: &[T],
    bsl: &[T],
    aql: &[T],
    bql: &[T],
    hlice: Option<&[T]>,
    ntiles: usize,
    ncol: usize,
    lelwdd: bool,
    lelwtl: bool,
    constants: Option<&ThermodynamicConstants>,
    land_constants: Option<&LandSurfaceConstants>,
) -> Result<SurfaceEnergyBalanceBatch<T>> {
    if !(1..=NTILES).contains(&ntiles) {
        return Err(FullposError::InvalidArgument(format!(
            "diagnose_surface_energy_balance: ntiles must be in 1..={NTILES}, got {ntiles}"
        )));
    }
    let n_tiled = ntiles
        .checked_mul(ncol)
        .ok_or_else(|| FullposError::InvalidArgument("ntiles * ncol overflows usize".into()))?;
    verify_all_lens(
        &[
            ("sskm1m", sskm1m),
            ("tskm1m", tskm1m),
            ("qskm1m", qskm1m),
            ("dqsdt", dqsdt),
            ("rhochu", rhochu),
            ("rhocqu", rhocqu),
            ("alphal", alphal),
            ("alphas", alphas),
            ("ssrfl", ssrfl),
            ("frti", frti),
            ("tsrf", tsrf),
            ("lamsk", lamsk),
        ],
        n_tiled,
    )?;
    verify_all_lens(
        &[
            ("slrfl", slrfl),
            ("tskrad", tskrad),
            ("emis", emis),
            ("asl", asl),
            ("bsl", bsl),
            ("aql", aql),
            ("bql", bql),
        ],
        ncol,
    )?;
    if let Some(hl) = hlice {
        verify_len("hlice", hl, ncol)?;
    }
    let env = resolve_land_surface_env(constants, None, land_constants)?;

    let mut out = SurfaceEnergyBalanceBatch {
        js: vec![T::ZERO; n_tiled],
        jq: vec![T::ZERO; n_tiled],
        ssk: vec![T::ZERO; n_tiled],
        tsk: vec![T::ZERO; n_tiled],
        ssh: vec![T::ZERO; n_tiled],
        slh: vec![T::ZERO; n_tiled],
        str: vec![T::ZERO; n_tiled],
        g0: vec![T::ZERO; n_tiled],
        sl: vec![T::ZERO; ncol],
        ql: vec![T::ZERO; ncol],
    };
    if ncol == 0 {
        return Ok(out);
    }

    struct SebTile<'a, T> {
        js: ColTileMut<'a, T>,
        jq: ColTileMut<'a, T>,
        ssk: ColTileMut<'a, T>,
        tsk: ColTileMut<'a, T>,
        ssh: ColTileMut<'a, T>,
        slh: ColTileMut<'a, T>,
        str: ColTileMut<'a, T>,
        g0: ColTileMut<'a, T>,
        sl: &'a mut [T],
        ql: &'a mut [T],
    }

    let zero_tile = SebTileIn {
        sskm1m: 0.0,
        tskm1m: 0.0,
        qskm1m: 0.0,
        dqsdt: 0.0,
        rhochu: 0.0,
        rhocqu: 0.0,
        alphal: 0.0,
        alphas: 0.0,
        ssrfl: 0.0,
        frti: 0.0,
        tsrf: 0.0,
        lamsk: 0.0,
    };

    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(ntiles));
    let mut it_js = split_col_tiles(&mut out.js, ntiles, ncol, tile_cols)?.into_iter();
    let mut it_jq = split_col_tiles(&mut out.jq, ntiles, ncol, tile_cols)?.into_iter();
    let mut it_ssk = split_col_tiles(&mut out.ssk, ntiles, ncol, tile_cols)?.into_iter();
    let mut it_tsk = split_col_tiles(&mut out.tsk, ntiles, ncol, tile_cols)?.into_iter();
    let mut it_ssh = split_col_tiles(&mut out.ssh, ntiles, ncol, tile_cols)?.into_iter();
    let mut it_slh = split_col_tiles(&mut out.slh, ntiles, ncol, tile_cols)?.into_iter();
    let mut it_str = split_col_tiles(&mut out.str, ntiles, ncol, tile_cols)?.into_iter();
    let mut it_g0 = split_col_tiles(&mut out.g0, ntiles, ncol, tile_cols)?.into_iter();
    let mut it_sl = out.sl.chunks_mut(tile_cols);
    let mut it_ql = out.ql.chunks_mut(tile_cols);

    let mut out_tiles = Vec::with_capacity(ncol.div_ceil(tile_cols));
    while let (
        Some(js),
        Some(jq),
        Some(ssk),
        Some(tsk),
        Some(ssh),
        Some(slh),
        Some(str),
        Some(g0),
        Some(sl),
        Some(ql),
    ) = (
        it_js.next(),
        it_jq.next(),
        it_ssk.next(),
        it_tsk.next(),
        it_ssh.next(),
        it_slh.next(),
        it_str.next(),
        it_g0.next(),
        it_sl.next(),
        it_ql.next(),
    ) {
        out_tiles.push(SebTile {
            js,
            jq,
            ssk,
            tsk,
            ssh,
            slh,
            str,
            g0,
            sl,
            ql,
        });
    }

    let run_tile = |mut out_tile: SebTile<'_, T>| {
        let j0 = out_tile.js.col_start();
        let width = out_tile.js.width();
        let mut tiles = [zero_tile; NTILES];
        let mut o_js = [0.0_f64; NTILES];
        let mut o_jq = [0.0_f64; NTILES];
        let mut o_ssk = [0.0_f64; NTILES];
        let mut o_tsk = [0.0_f64; NTILES];
        let mut o_ssh = [0.0_f64; NTILES];
        let mut o_slh = [0.0_f64; NTILES];
        let mut o_str = [0.0_f64; NTILES];
        let mut o_g0 = [0.0_f64; NTILES];
        for lj in 0..width {
            let j = j0 + lj;
            for (jt, slot) in tiles.iter_mut().enumerate().take(ntiles) {
                let idx = jt * ncol + j;
                *slot = SebTileIn {
                    sskm1m: sskm1m[idx].to_f64(),
                    tskm1m: tskm1m[idx].to_f64(),
                    qskm1m: qskm1m[idx].to_f64(),
                    dqsdt: dqsdt[idx].to_f64(),
                    rhochu: rhochu[idx].to_f64(),
                    rhocqu: rhocqu[idx].to_f64(),
                    alphal: alphal[idx].to_f64(),
                    alphas: alphas[idx].to_f64(),
                    ssrfl: ssrfl[idx].to_f64(),
                    frti: frti[idx].to_f64(),
                    tsrf: tsrf[idx].to_f64(),
                    lamsk: lamsk[idx].to_f64(),
                };
            }
            let (psl, pql) = surfseb_col_core(
                &env,
                ntiles,
                lelwdd,
                lelwtl,
                &tiles,
                slrfl[j].to_f64(),
                tskrad[j].to_f64(),
                emis[j].to_f64(),
                asl[j].to_f64(),
                bsl[j].to_f64(),
                aql[j].to_f64(),
                bql[j].to_f64(),
                hlice.map_or(0.0, |s| s[j].to_f64()),
                &mut o_js,
                &mut o_jq,
                &mut o_ssk,
                &mut o_tsk,
                &mut o_ssh,
                &mut o_slh,
                &mut o_str,
                &mut o_g0,
            );
            out_tile.sl[lj] = T::from_f64(psl);
            out_tile.ql[lj] = T::from_f64(pql);
            out_tile.js.write_col_f64(lj, &o_js[..ntiles]);
            out_tile.jq.write_col_f64(lj, &o_jq[..ntiles]);
            out_tile.ssk.write_col_f64(lj, &o_ssk[..ntiles]);
            out_tile.tsk.write_col_f64(lj, &o_tsk[..ntiles]);
            out_tile.ssh.write_col_f64(lj, &o_ssh[..ntiles]);
            out_tile.slh.write_col_f64(lj, &o_slh[..ntiles]);
            out_tile.str.write_col_f64(lj, &o_str[..ntiles]);
            out_tile.g0.write_col_f64(lj, &o_g0[..ntiles]);
        }
    };
    if par {
        out_tiles.into_par_iter().for_each(run_tile);
    } else {
        out_tiles.into_iter().for_each(run_tile);
    }

    Ok(out)
}

// ===========================================================================
// 7. SPPGUST — 10 m Wind Gust
// ===========================================================================

#[inline(never)]
fn sppgust_point_core(
    env: &ResolvedLandSurfaceEnv,
    z0m: f64,
    buom: f64,
    ustar: f64,
    u10m: f64,
    v10m: f64,
) -> f64 {
    if !z0m.is_finite()
        || !buom.is_finite()
        || !ustar.is_finite()
        || !u10m.is_finite()
        || !v10m.is_finite()
        || ustar <= 0.0
    {
        return f64::NAN;
    }
    let ls = &env.ls;
    let zff10 = u10m.hypot(v10m);
    let stab_ratio = ls.rugna / ls.rugnb;
    let ustar3 = ustar * ustar * ustar;
    let drive = ls.pbl_height_m * ls.kappa * buom;
    let zidl = -drive / ustar3;
    if ustar3 < f64::MIN_POSITIVE || !zidl.is_finite() {
        // `ustar^3` underflowed or `zeta = -h * kappa * buom / ustar^3` overflowed, so `zeta` is
        // not representable. For `buom > 0` use
        // `ustar * cbrt(1 - r * zeta) = cbrt(ustar^3 + r * h * kappa * buom)` (factorised when the
        // sum itself overflows), otherwise (`zeta >= 0`) the stability factor is exactly one.
        return if drive > 0.0 {
            let sum = ustar3 + stab_ratio * drive;
            let cube = if sum.is_finite() {
                sum.cbrt()
            } else {
                (stab_ratio * ls.pbl_height_m * ls.kappa).cbrt() * buom.cbrt()
            };
            zff10 + ls.rugn * cube
        } else {
            zff10 + ustar * ls.rugn
        };
    }
    wind_gust_turbulent_term_with_ratio(zff10, ustar, zidl, ls.rugn, stab_ratio)
}

/// Diagnose 10 m wind gust `[m s-1]` (`SPPGUST`) at a single point with default constants.
#[inline]
pub fn diagnose_surface_gust_point(
    z0m: f64,
    buom: f64,
    ustar: f64,
    u10m: f64,
    v10m: f64,
) -> Result<f64> {
    diagnose_surface_gust_point_with_constants(z0m, buom, ustar, u10m, v10m, None)
}

/// Diagnose 10 m wind gust `[m s-1]` (`SPPGUST`) at a single point with custom constants.
#[inline]
pub fn diagnose_surface_gust_point_with_constants(
    z0m: f64,
    buom: f64,
    ustar: f64,
    u10m: f64,
    v10m: f64,
    land_constants: Option<&LandSurfaceConstants>,
) -> Result<f64> {
    let env = resolve_land_surface_env(None, None, land_constants)?;
    Ok(sppgust_point_core(&env, z0m, buom, ustar, u10m, v10m))
}

/// Diagnose 10 m wind gust `[m s-1]` (`SPPGUST`) over slices with default constants.
pub fn diagnose_surface_gust_batch<T: FullposFloat>(
    z0m: &[T],
    buom: &[T],
    ustar: &[T],
    u10m: &[T],
    v10m: &[T],
) -> Result<Vec<T>> {
    diagnose_surface_gust_batch_with_constants(z0m, buom, ustar, u10m, v10m, None)
}

/// Diagnose 10 m wind gust `[m s-1]` (`SPPGUST`) over slices with custom constants.
pub fn diagnose_surface_gust_batch_with_constants<T: FullposFloat>(
    z0m: &[T],
    buom: &[T],
    ustar: &[T],
    u10m: &[T],
    v10m: &[T],
    land_constants: Option<&LandSurfaceConstants>,
) -> Result<Vec<T>> {
    let n = z0m.len();
    verify_all_lens(
        &[
            ("z0m", z0m),
            ("buom", buom),
            ("ustar", ustar),
            ("u10m", u10m),
            ("v10m", v10m),
        ],
        n,
    )?;
    let env = resolve_land_surface_env(None, None, land_constants)?;
    let mut out = vec![T::ZERO; n];
    if n == 0 {
        return Ok(out);
    }

    let eval_chunk = |base: usize, chunk: &mut [T]| {
        for (off, dst) in chunk.iter_mut().enumerate() {
            let i = base + off;
            *dst = T::from_f64(sppgust_point_core(
                &env,
                z0m[i].to_f64(),
                buom[i].to_f64(),
                ustar[i].to_f64(),
                u10m[i].to_f64(),
                v10m[i].to_f64(),
            ));
        }
    };

    if should_parallelize(n) {
        out.par_chunks_mut(STREAM_TILE_COLS)
            .enumerate()
            .for_each(|(ti, chunk)| eval_chunk(ti * STREAM_TILE_COLS, chunk));
    } else {
        for (ti, chunk) in out.chunks_mut(STREAM_TILE_COLS).enumerate() {
            eval_chunk(ti * STREAM_TILE_COLS, chunk);
        }
    }
    Ok(out)
}
