//! OpenIFS CY50R1 canopy/soil resistance, evaporation partitioning, and urban canyon albedo:
//! - `vsurf_mod.F90` (`VSURF`, `LEAGS = .FALSE.` Jarvis-Stewart single-timestep mode)
//! - `vevap_mod.F90` (`VEVAP`)
//! - `canalb_mod.F90` (`CANALB`)

use core::f64::consts::PI;

use fullpos_core::streaming::{should_parallelize, STREAM_TILE_COLS};
use fullpos_core::thermo_constants::ThermodynamicConstants;
use fullpos_core::{clamp_max_nan, clamp_min_nan, FullposError, FullposFloat, Result};
use rayon::prelude::*;

use crate::convection::{adaptive_tile_plan, verify_all_lens, verify_len};
use crate::moist_thermo::{tetens_liquid_ice_es_and_desu, MoistThermoConstants};

use super::{
    clamp_soil_type, clamp_veg_type, compute_root_fractions, resolve_land_surface_env,
    validate_pos_finite_scalar, validate_tile_id, LandSurfaceConstants, ResolvedLandSurfaceEnv,
    DEFAULT_SOIL_DEPTHS_4, NVTYPES_WITH_ZERO, RVCOV_TABLE, RVHSTR_RAW_TABLE, RVRSMIN_TABLE,
    SOIL_RWCAP_TABLE, SOIL_RWPWP_TABLE, SOIL_RWREST_TABLE,
};

// ===========================================================================
// 4. VSURF — Canopy & Bare Soil Resistance + Apparent Surface Humidity
// ===========================================================================

/// Batch output of [`diagnose_surface_canopy_resistance_batch`] (`VSURF`, `LEAGS = .FALSE.`).
#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceCanopyResistanceBatch<T: FullposFloat> {
    /// Saturation specific humidity at surface `[kg kg-1]` (`PQS`).
    pub qs: Vec<T>,
    /// Derivative `dqsat / dT` at surface `[kg kg-1 K-1]` (`PDQS`).
    pub dqs_dt: Vec<T>,
    /// Apparent surface specific humidity `[kg kg-1]` (`PQSAM`).
    pub qsam: Vec<T>,
    /// Surface dry static energy `[J kg-1]` (`PCPTS`).
    pub cpts: Vec<T>,
    /// Bare soil surface resistance `[s m-1]` (`PWETB`).
    pub wetb: Vec<T>,
    /// Low-vegetation canopy resistance `[s m-1]` (`PWETL`).
    pub wetl: Vec<T>,
    /// Unstressed low-vegetation canopy resistance `[s m-1]` (`PWETLU`).
    pub wetlu: Vec<T>,
    /// High-vegetation (snow-free) canopy resistance `[s m-1]` (`PWETH`).
    pub weth: Vec<T>,
    /// High-vegetation (with underlying snow) canopy resistance `[s m-1]` (`PWETHS`).
    pub weths: Vec<T>,
}

#[inline(always)]
fn surf_foeew(env: &ResolvedLandSurfaceEnv, t: f64) -> (f64, f64) {
    tetens_liquid_ice_es_and_desu(
        t, env.rtt, env.r2es, env.r3les, env.r4les, env.r5les, env.r3ies, env.r4ies, env.r5ies,
    )
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn vsurf_col_core(
    env: &ResolvedLandSurfaceEnv,
    tile: usize,
    klevs: usize,
    leocsa: bool,
    levgen: bool,
    leurban: bool,
    t_lev: f64,
    q_lev: f64,
    p_surf: f64,
    tsk_m1m: f64,
    srfd: f64,
    raq: f64,
    plail: f64,
    plaih: f64,
    frti_7: f64,
    frti_8: f64,
    frti_9: f64,
    ktvl: usize,
    ktvh: usize,
    ksoty: usize,
    wsa_col: &[f64],
    tsa_col: &[f64],
    root_table: &[[f64; NVTYPES_WITH_ZERO]],
    rvcovl_ov: Option<f64>,
    rvcovh_ov: Option<f64>,
    rvhstrl_ov: Option<f64>,
    rvhstrh_ov: Option<f64>,
    rvrsminl_ov: Option<f64>,
    rvrsminh_ov: Option<f64>,
    rvrsminb_ov: Option<f64>,
    wetb_in: Option<f64>,
    wetl_in: Option<f64>,
    wetlu_in: Option<f64>,
    weth_in: Option<f64>,
    weths_in: Option<f64>,
) -> [f64; 9] {
    let mut bad = !t_lev.is_finite()
        || !q_lev.is_finite()
        || !p_surf.is_finite()
        || !tsk_m1m.is_finite()
        || !srfd.is_finite()
        || !raq.is_finite()
        || !plail.is_finite()
        || !plaih.is_finite()
        || !frti_7.is_finite()
        || !frti_8.is_finite()
        || !frti_9.is_finite()
        || p_surf <= 0.0;
    if !bad {
        for opt in [
            rvcovl_ov,
            rvcovh_ov,
            rvhstrl_ov,
            rvhstrh_ov,
            rvrsminl_ov,
            rvrsminh_ov,
            rvrsminb_ov,
            wetb_in,
            wetl_in,
            wetlu_in,
            weth_in,
            weths_in,
        ]
        .into_iter()
        .flatten()
        {
            if !opt.is_finite() {
                bad = true;
                break;
            }
        }
    }
    if !bad {
        for k in 0..klevs {
            if !wsa_col[k].is_finite() || !tsa_col[k].is_finite() {
                bad = true;
                break;
            }
        }
    }
    if bad {
        return [f64::NAN; 9];
    }

    let ls = &env.ls;
    let zsalin = if leocsa && tile == 1 { ls.rsalin } else { 1.0 };

    // Single-precision overshoot guard on tile 7
    let ztsk = if tile == 7 && frti_7 <= f64::EPSILON && tsk_m1m > env.rtt + 100.0 * f64::EPSILON {
        env.rtt
    } else {
        tsk_m1m
    };

    let (es_tsk, desu_tsk) = surf_foeew(env, ztsk);
    let qs_raw = es_tsk / p_surf;
    let zcor = zsalin / (1.0 - env.retv * qs_raw);
    let qs = qs_raw * zcor;
    let dqs_dt = qs * zcor * desu_tsk;

    let need_jarvis = tile == 4
        || (tile == 6 && weth_in.is_none())
        || (tile == 7 && weths_in.is_none())
        || (tile == 8 && wetb_in.is_none());

    let (mut wetb, mut wetl, mut wetlu, mut weth, mut weths) = (
        wetb_in.unwrap_or(0.0),
        wetl_in.unwrap_or(0.0),
        wetlu_in.unwrap_or(0.0),
        weth_in.unwrap_or(0.0),
        weths_in.unwrap_or(0.0),
    );

    if need_jarvis {
        let vl = clamp_veg_type(ktvl);
        let vh = clamp_veg_type(ktvh);
        let st = clamp_soil_type(ksoty);

        let rvcovl = rvcovl_ov.unwrap_or(RVCOV_TABLE[vl]);
        let rvcovh = rvcovh_ov.unwrap_or(RVCOV_TABLE[vh]);
        let zrsminl = rvrsminl_ov.unwrap_or(RVRSMIN_TABLE[vl]);
        let zrsminh = rvrsminh_ov.unwrap_or(RVRSMIN_TABLE[vh]);
        let zhstrl = rvhstrl_ov.unwrap_or(RVHSTR_RAW_TABLE[vl] * env.hstr_conv);
        let zhstrh = rvhstrh_ov.unwrap_or(RVHSTR_RAW_TABLE[vh] * env.hstr_conv);
        let rvrsminb = rvrsminb_ov.unwrap_or(ls.rvrsminb_default);

        let mut zwrootl = 0.0_f64;
        let mut zwrooth = 0.0_f64;
        let mut zliq0 = 0.0_f64;
        let mut zliqr0 = 0.0_f64;

        let zwcapm = if levgen {
            SOIL_RWCAP_TABLE[st]
        } else {
            ls.rwcap
        };
        let zwpwpm = if levgen {
            SOIL_RWPWP_TABLE[st]
        } else {
            ls.rwpwp
        };
        let zwrestm = if levgen {
            SOIL_RWREST_TABLE[st]
        } else {
            ls.bare_soil_wilt_floor
        };

        for k in 0..klevs {
            let tsa = tsa_col[k];
            let wsa = wsa_col[k];
            let zf = if tsa < ls.rtf1 && tsa > ls.rtf2 {
                0.5 * (1.0 - (env.rtf4 * (tsa - env.rtf3)).sin())
            } else if tsa <= ls.rtf2 {
                1.0
            } else {
                0.0
            };
            let unfroz = wsa * (1.0 - zf);
            let zliq_k = unfroz.min(zwcapm).max(zwpwpm);
            if k == 0 {
                zliq0 = zliq_k;
                zliqr0 = unfroz.min(zwcapm).max(zwrestm);
            }
            zwrootl += zliq_k * root_table[k][vl];
            zwrooth += zliq_k * root_table[k][vh];
        }

        let zlailsc = if rvcovl != 0.0 { plail / rvcovl } else { plail };
        let zlaihsc = if rvcovh != 0.0 { plaih / rvcovh } else { plaih };
        let zbare = if leurban { frti_8 + frti_9 } else { frti_8 };

        let (zwpwp, zqwevap, zf2b) = if levgen {
            let qev = if st >= 1 {
                1.0 / (zwcapm - zwpwpm)
            } else {
                0.0
            };
            let zwpbare = zwpwpm * (1.0 - zbare) + zwrestm * zbare;
            let qev_bare = if st >= 1 {
                1.0 / (zwcapm - zwpbare)
            } else {
                0.0
            };
            let zf21b = ((zliqr0 - zwpbare) * qev_bare).min(1.0).max(ls.rcepsw);
            (zwpwpm, qev, 2.0 * zf21b - zf21b * zf21b)
        } else {
            let zf21b = ((zliq0 - ls.rwpwp) * env.rqwevap).min(1.0).max(ls.rcepsw);
            (ls.rwpwp, env.rqwevap, 2.0 * zf21b - zf21b * zf21b)
        };

        let (zf2l, zf2h) = if tsa_col[0] <= env.rtt {
            (ls.rcepsw, ls.rcepsw)
        } else {
            let zf21l = ((zwrootl - zwpwp) * zqwevap).min(1.0).max(ls.rcepsw);
            let zf21h = ((zwrooth - zwpwp) * zqwevap).min(1.0).max(ls.rcepsw);
            (2.0 * zf21l - zf21l * zf21l, 2.0 * zf21h - zf21h * zf21h)
        };

        let zsrfl = srfd / ls.rrsf1b;
        let zf1l = 1.0 / (ls.rrsf1a * (1.0 + zsrfl) / (zsrfl + ls.rrsf1c)).max(1.0);
        let zf1h = zf1l;

        let (es_air, _) = surf_foeew(env, t_lev);
        let zqsair_raw = es_air / p_surf;
        let zqsair = zqsair_raw / (1.0 - env.retv * zqsair_raw);
        let zf3l = clamp_min_nan(
            clamp_max_nan((-zhstrl * (zqsair - q_lev)).exp(), 1.0),
            ls.zepsf3,
        );
        let zf3h = clamp_min_nan(
            clamp_max_nan((-zhstrh * (zqsair - q_lev)).exp(), 1.0),
            ls.zepsf3,
        );

        let c_wetl = if zlailsc != 0.0 {
            zrsminl / (zlailsc * zf1l * zf2l * zf3l)
        } else {
            ls.vsurf_rva
        };
        let c_wetlu = ls.rclu / (zf1l * zf3l);
        let c_weth = if zlaihsc != 0.0 {
            zrsminh / (zlaihsc * zf1h * zf2h * zf3h)
        } else {
            ls.vsurf_rva
        };
        let c_weths = c_weth;
        let c_wetb = rvrsminb / zf2b;

        if wetl_in.is_none() {
            wetl = c_wetl;
        }
        if wetlu_in.is_none() {
            wetlu = c_wetlu;
        }
        if weth_in.is_none() {
            weth = c_weth;
        }
        if weths_in.is_none() {
            weths = c_weths;
        }
        if wetb_in.is_none() {
            wetb = c_wetb;
        }
    }

    let dq_evap = (q_lev - qs).min(0.0);
    let evap_conductance = match tile {
        8 => wetb,
        4 => wetl,
        6 => weth,
        10 => ls.rurbres,
        7 => weths,
        _ => 1.0,
    };
    if evap_conductance + raq == 0.0 {
        // `0 / 0` evaporation weight: the whole point is undefined, not just `qsam`/`cpts`.
        return [f64::NAN; 9];
    }
    let evap_weight = evap_conductance / (evap_conductance + raq);
    let qsam = match tile {
        1 | 2 | 3 | 5 | 9 => qs,
        4 | 6 | 7 | 8 | 10 => qs + dq_evap * evap_weight,
        _ => f64::NAN,
    };
    let cpts = tsk_m1m * env.cp_dry * (1.0 + ls.rvtmp2 * qsam);

    [qs, dqs_dt, qsam, cpts, wetb, wetl, wetlu, weth, weths]
}

/// Diagnose canopy/soil resistances, surface saturation, and apparent humidity (`VSURF`, `LEAGS=.FALSE.`).
#[allow(clippy::too_many_arguments)]
pub fn diagnose_surface_canopy_resistance_batch<T: FullposFloat>(
    wsa_m1m: &[T],
    tsa_m1m: &[T],
    t_lev: &[T],
    q_lev: &[T],
    p_surf: &[T],
    tsk_m1m: &[T],
    srfd: &[T],
    raq: &[T],
    plail: &[T],
    plaih: &[T],
    frti_7: &[T],
    frti_8: &[T],
    frti_9: &[T],
    ktvl: &[u8],
    ktvh: &[u8],
    ksoty: &[u8],
    klevs: usize,
    ncol: usize,
    tile: usize,
    leocsa: bool,
    levgen: bool,
    leurban: bool,
) -> Result<SurfaceCanopyResistanceBatch<T>> {
    diagnose_surface_canopy_resistance_batch_with_constants(
        wsa_m1m, tsa_m1m, t_lev, q_lev, p_surf, tsk_m1m, srfd, raq, plail, plaih, frti_7, frti_8,
        frti_9, ktvl, ktvh, ksoty, None, None, None, None, None, None, None, None, None, None,
        None, None, None, klevs, ncol, tile, leocsa, levgen, leurban, None, None, None,
    )
}

/// Diagnose canopy/soil resistances, surface saturation, and apparent humidity (`VSURF`) with custom constants & optional SDP overrides.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_surface_canopy_resistance_batch_with_constants<T: FullposFloat>(
    wsa_m1m: &[T],
    tsa_m1m: &[T],
    t_lev: &[T],
    q_lev: &[T],
    p_surf: &[T],
    tsk_m1m: &[T],
    srfd: &[T],
    raq: &[T],
    plail: &[T],
    plaih: &[T],
    frti_7: &[T],
    frti_8: &[T],
    frti_9: &[T],
    ktvl: &[u8],
    ktvh: &[u8],
    ksoty: &[u8],
    soil_depths: Option<&[f64]>,
    rvcovl: Option<&[T]>,
    rvcovh: Option<&[T]>,
    rvhstrl: Option<&[T]>,
    rvhstrh: Option<&[T]>,
    rvrsminl: Option<&[T]>,
    rvrsminh: Option<&[T]>,
    rvrsminb: Option<&[T]>,
    wetb_in: Option<&[T]>,
    wetl_in: Option<&[T]>,
    wetlu_in: Option<&[T]>,
    weth_in: Option<&[T]>,
    weths_in: Option<&[T]>,
    klevs: usize,
    ncol: usize,
    tile: usize,
    leocsa: bool,
    levgen: bool,
    leurban: bool,
    constants: Option<&ThermodynamicConstants>,
    moist_constants: Option<&MoistThermoConstants>,
    land_constants: Option<&LandSurfaceConstants>,
) -> Result<SurfaceCanopyResistanceBatch<T>> {
    validate_tile_id(tile, "diagnose_surface_canopy_resistance")?;
    if klevs == 0 {
        return Err(FullposError::InvalidArgument(
            "diagnose_surface_canopy_resistance: klevs must be >= 1".into(),
        ));
    }
    let n_soil = klevs
        .checked_mul(ncol)
        .ok_or_else(|| FullposError::InvalidArgument("klevs * ncol overflows usize".into()))?;
    verify_all_lens(&[("wsa_m1m", wsa_m1m), ("tsa_m1m", tsa_m1m)], n_soil)?;
    verify_all_lens(
        &[
            ("t_lev", t_lev),
            ("q_lev", q_lev),
            ("p_surf", p_surf),
            ("tsk_m1m", tsk_m1m),
            ("srfd", srfd),
            ("raq", raq),
            ("plail", plail),
            ("plaih", plaih),
            ("frti_7", frti_7),
            ("frti_8", frti_8),
            ("frti_9", frti_9),
        ],
        ncol,
    )?;
    if ktvl.len() != ncol || ktvh.len() != ncol || ksoty.len() != ncol {
        return Err(FullposError::InvalidArgument(format!(
            "diagnose_surface_canopy_resistance: ktvl/ktvh/ksoty lengths ({}/{}/{}) must equal ncol ({ncol})",
            ktvl.len(),
            ktvh.len(),
            ksoty.len()
        )));
    }
    for (name, opt) in [
        ("rvcovl", rvcovl),
        ("rvcovh", rvcovh),
        ("rvhstrl", rvhstrl),
        ("rvhstrh", rvhstrh),
        ("rvrsminl", rvrsminl),
        ("rvrsminh", rvrsminh),
        ("rvrsminb", rvrsminb),
        ("wetb_in", wetb_in),
        ("wetl_in", wetl_in),
        ("wetlu_in", wetlu_in),
        ("weth_in", weth_in),
        ("weths_in", weths_in),
    ] {
        if let Some(s) = opt {
            verify_len(name, s, ncol)?;
        }
    }

    let root_table = match soil_depths {
        Some(depths) => {
            if depths.len() != klevs {
                return Err(FullposError::InvalidArgument(format!(
                    "diagnose_surface_canopy_resistance: soil_depths length ({}) must equal klevs ({klevs})",
                    depths.len()
                )));
            }
            compute_root_fractions(depths)?
        }
        None => {
            if klevs == 4 {
                compute_root_fractions(&DEFAULT_SOIL_DEPTHS_4)?
            } else {
                let uniform = vec![1.0 / (klevs as f64); klevs];
                compute_root_fractions(&uniform)?
            }
        }
    };

    let env = resolve_land_surface_env(constants, moist_constants, land_constants)?;
    let mut out = SurfaceCanopyResistanceBatch {
        qs: vec![T::ZERO; ncol],
        dqs_dt: vec![T::ZERO; ncol],
        qsam: vec![T::ZERO; ncol],
        cpts: vec![T::ZERO; ncol],
        wetb: vec![T::ZERO; ncol],
        wetl: vec![T::ZERO; ncol],
        wetlu: vec![T::ZERO; ncol],
        weth: vec![T::ZERO; ncol],
        weths: vec![T::ZERO; ncol],
    };
    if ncol == 0 {
        return Ok(out);
    }

    struct CanopyResTile<'a, T> {
        start: usize,
        qs: &'a mut [T],
        dqs_dt: &'a mut [T],
        qsam: &'a mut [T],
        cpts: &'a mut [T],
        wetb: &'a mut [T],
        wetl: &'a mut [T],
        wetlu: &'a mut [T],
        weth: &'a mut [T],
        weths: &'a mut [T],
    }

    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(klevs));
    let mut it_qs = out.qs.chunks_mut(tile_cols);
    let mut it_dqs = out.dqs_dt.chunks_mut(tile_cols);
    let mut it_qsam = out.qsam.chunks_mut(tile_cols);
    let mut it_cpts = out.cpts.chunks_mut(tile_cols);
    let mut it_wetb = out.wetb.chunks_mut(tile_cols);
    let mut it_wetl = out.wetl.chunks_mut(tile_cols);
    let mut it_wetlu = out.wetlu.chunks_mut(tile_cols);
    let mut it_weth = out.weth.chunks_mut(tile_cols);
    let mut it_weths = out.weths.chunks_mut(tile_cols);

    let mut tiles = Vec::with_capacity(ncol.div_ceil(tile_cols));
    let mut start = 0usize;
    while let (
        Some(qs),
        Some(dqs_dt),
        Some(qsam),
        Some(cpts),
        Some(wetb),
        Some(wetl),
        Some(wetlu),
        Some(weth),
        Some(weths),
    ) = (
        it_qs.next(),
        it_dqs.next(),
        it_qsam.next(),
        it_cpts.next(),
        it_wetb.next(),
        it_wetl.next(),
        it_wetlu.next(),
        it_weth.next(),
        it_weths.next(),
    ) {
        let w = qs.len();
        tiles.push(CanopyResTile {
            start,
            qs,
            dqs_dt,
            qsam,
            cpts,
            wetb,
            wetl,
            wetlu,
            weth,
            weths,
        });
        start += w;
    }

    let run_tile = |out_tile: CanopyResTile<'_, T>| {
        let mut wsa_col = vec![0.0_f64; klevs];
        let mut tsa_col = vec![0.0_f64; klevs];
        for lj in 0..out_tile.qs.len() {
            let j = out_tile.start + lj;
            for k in 0..klevs {
                let idx = k * ncol + j;
                wsa_col[k] = wsa_m1m[idx].to_f64();
                tsa_col[k] = tsa_m1m[idx].to_f64();
            }
            let res = vsurf_col_core(
                &env,
                tile,
                klevs,
                leocsa,
                levgen,
                leurban,
                t_lev[j].to_f64(),
                q_lev[j].to_f64(),
                p_surf[j].to_f64(),
                tsk_m1m[j].to_f64(),
                srfd[j].to_f64(),
                raq[j].to_f64(),
                plail[j].to_f64(),
                plaih[j].to_f64(),
                frti_7[j].to_f64(),
                frti_8[j].to_f64(),
                frti_9[j].to_f64(),
                ktvl[j] as usize,
                ktvh[j] as usize,
                ksoty[j] as usize,
                &wsa_col,
                &tsa_col,
                &root_table,
                rvcovl.map(|s| s[j].to_f64()),
                rvcovh.map(|s| s[j].to_f64()),
                rvhstrl.map(|s| s[j].to_f64()),
                rvhstrh.map(|s| s[j].to_f64()),
                rvrsminl.map(|s| s[j].to_f64()),
                rvrsminh.map(|s| s[j].to_f64()),
                rvrsminb.map(|s| s[j].to_f64()),
                wetb_in.map(|s| s[j].to_f64()),
                wetl_in.map(|s| s[j].to_f64()),
                wetlu_in.map(|s| s[j].to_f64()),
                weth_in.map(|s| s[j].to_f64()),
                weths_in.map(|s| s[j].to_f64()),
            );
            out_tile.qs[lj] = T::from_f64(res[0]);
            out_tile.dqs_dt[lj] = T::from_f64(res[1]);
            out_tile.qsam[lj] = T::from_f64(res[2]);
            out_tile.cpts[lj] = T::from_f64(res[3]);
            out_tile.wetb[lj] = T::from_f64(res[4]);
            out_tile.wetl[lj] = T::from_f64(res[5]);
            out_tile.wetlu[lj] = T::from_f64(res[6]);
            out_tile.weth[lj] = T::from_f64(res[7]);
            out_tile.weths[lj] = T::from_f64(res[8]);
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
// 5. VEVAP — Equivalent Evapotranspiration Efficiency Partitioning
// ===========================================================================

/// Batch output of [`diagnose_surface_evap_partition_batch`] (`VEVAP`).
#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceEvapPartitionBatch<T: FullposFloat> {
    /// Dry static energy at surface `[J kg-1]` (`PCPTS`).
    pub cpts: Vec<T>,
    /// Multiplier for `q_sat` at surface `[1]` (`PCSAT`).
    pub csat: Vec<T>,
    /// Multiplier for `q_lev` at lowest model level `[1]` (`PCAIR`).
    pub cair: Vec<T>,
    /// Unstressed dry static energy at surface `[J kg-1]` (`PCPTSU`).
    pub cptsu: Vec<T>,
    /// Unstressed multiplier for `q_sat` `[1]` (`PCSATU`).
    pub csatu: Vec<T>,
    /// Unstressed multiplier for `q_lev` `[1]` (`PCAIRU`).
    pub cairu: Vec<T>,
    /// Sub-canopy snow evaporation multiplier `[1]` (`PCSNW`, nonzero only for tile 7).
    pub csnw: Vec<T>,
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn vevap_point_core(
    env: &ResolvedLandSurfaceEnv,
    tile: usize,
    dt: f64,
    wlmx: f64,
    t_lev: f64,
    q_lev: f64,
    p_surf: f64,
    tsk_m1m: f64,
    tsa_m1m: f64,
    qs: f64,
    cfq: f64,
    wetb: f64,
    wetl: f64,
    wetlu: f64,
    weth: f64,
    weths: f64,
) -> [f64; 7] {
    if !wlmx.is_finite()
        || !t_lev.is_finite()
        || !q_lev.is_finite()
        || !p_surf.is_finite()
        || !tsk_m1m.is_finite()
        || !tsa_m1m.is_finite()
        || !qs.is_finite()
        || !cfq.is_finite()
        || !wetb.is_finite()
        || !wetl.is_finite()
        || !wetlu.is_finite()
        || !weth.is_finite()
        || !weths.is_finite()
        || t_lev <= 0.0
        || p_surf <= 0.0
    {
        return [f64::NAN; 7];
    }

    let ls = &env.ls;
    let mut csat = 1.0_f64;
    let mut csatu = 1.0_f64;
    let mut cair = 1.0_f64;
    let mut cairu = 1.0_f64;
    let mut csnw = 0.0_f64;

    match tile {
        3 => {
            let zep = cfq * (q_lev - qs);
            let zemax = -wlmx / dt;
            if zep < 0.0 && zemax < 0.0 && zep < zemax {
                cair = (zemax / zep).min(1.0);
                csat = cair;
                cairu = cair;
                csatu = csat;
            }
        }
        4 => {
            if q_lev <= qs {
                let zrho = p_surf / (env.rd * t_lev * (1.0 + env.retv * q_lev));
                let zzwet = wetl / zrho;
                let zzwetu = wetlu / zrho;
                csat = 1.0 / (1.0 + cfq * zzwet);
                cair = csat;
                csatu = 1.0 / (1.0 + cfq * zzwetu);
                cairu = csatu;
            }
        }
        6 => {
            if q_lev <= qs {
                let zrho = p_surf / (env.rd * t_lev * (1.0 + env.retv * q_lev));
                let zzwet = weth / zrho;
                csat = 1.0 / (1.0 + cfq * zzwet);
                cair = csat;
                cairu = cair;
                csatu = csat;
            }
        }
        7 => {
            if q_lev <= qs {
                let zras = if tsk_m1m > tsa_m1m {
                    ls.rho_cp_snow_canopy / ls.rlhaeros
                } else {
                    ls.rho_cp_snow_canopy / ls.rlhaero
                };
                let zrho = p_surf / (env.rd * t_lev * (1.0 + env.retv * q_lev));
                let zzwet = weths / zrho;
                let zzwets = zras / zrho;
                csat = 1.0 / (1.0 + zzwet * cfq + zzwet / zzwets);
                cair = csat;
                if weths > 1.0 {
                    csnw = 1.0 / (1.0 + zzwets * cfq + zzwets / zzwet);
                }
                cairu = cair;
                csatu = csat;
            }
        }
        8 | 10 => {
            if q_lev <= qs {
                let zrho = p_surf / (env.rd * t_lev * (1.0 + env.retv * q_lev));
                let zzwet = wetb / zrho;
                csat = 1.0 / (1.0 + cfq * zzwet);
                cair = csat;
                cairu = cair;
                csatu = csat;
            }
        }
        _ => {}
    }

    let cpts = tsk_m1m * env.cp_dry * (1.0 + ls.rvtmp2 * (csat * qs + (1.0 - cair) * q_lev));
    let cptsu = tsk_m1m * env.cp_dry * (1.0 + ls.rvtmp2 * (csatu * qs + (1.0 - cairu) * q_lev));

    [cpts, csat, cair, cptsu, csatu, cairu, csnw]
}

/// Diagnose evapotranspiration efficiency partitioning (`VEVAP`) with default constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_surface_evap_partition_batch<T: FullposFloat>(
    wlmx: &[T],
    t_lev: &[T],
    q_lev: &[T],
    p_surf: &[T],
    tsk_m1m: &[T],
    tsa_m1m: &[T],
    qs: &[T],
    cfq: &[T],
    wetb: &[T],
    wetl: &[T],
    wetlu: &[T],
    weth: &[T],
    weths: &[T],
    tile: usize,
    dt: f64,
) -> Result<SurfaceEvapPartitionBatch<T>> {
    diagnose_surface_evap_partition_batch_with_constants(
        wlmx, t_lev, q_lev, p_surf, tsk_m1m, tsa_m1m, qs, cfq, wetb, wetl, wetlu, weth, weths,
        tile, dt, None, None,
    )
}

/// Diagnose evapotranspiration efficiency partitioning (`VEVAP`) with custom constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_surface_evap_partition_batch_with_constants<T: FullposFloat>(
    wlmx: &[T],
    t_lev: &[T],
    q_lev: &[T],
    p_surf: &[T],
    tsk_m1m: &[T],
    tsa_m1m: &[T],
    qs: &[T],
    cfq: &[T],
    wetb: &[T],
    wetl: &[T],
    wetlu: &[T],
    weth: &[T],
    weths: &[T],
    tile: usize,
    dt: f64,
    constants: Option<&ThermodynamicConstants>,
    land_constants: Option<&LandSurfaceConstants>,
) -> Result<SurfaceEvapPartitionBatch<T>> {
    validate_tile_id(tile, "diagnose_surface_evap_partition")?;
    validate_pos_finite_scalar(dt, "dt", "diagnose_surface_evap_partition")?;
    let n = wlmx.len();
    verify_all_lens(
        &[
            ("wlmx", wlmx),
            ("t_lev", t_lev),
            ("q_lev", q_lev),
            ("p_surf", p_surf),
            ("tsk_m1m", tsk_m1m),
            ("tsa_m1m", tsa_m1m),
            ("qs", qs),
            ("cfq", cfq),
            ("wetb", wetb),
            ("wetl", wetl),
            ("wetlu", wetlu),
            ("weth", weth),
            ("weths", weths),
        ],
        n,
    )?;
    let env = resolve_land_surface_env(constants, None, land_constants)?;
    let mut out = SurfaceEvapPartitionBatch {
        cpts: vec![T::ZERO; n],
        csat: vec![T::ZERO; n],
        cair: vec![T::ZERO; n],
        cptsu: vec![T::ZERO; n],
        csatu: vec![T::ZERO; n],
        cairu: vec![T::ZERO; n],
        csnw: vec![T::ZERO; n],
    };
    if n == 0 {
        return Ok(out);
    }

    struct EvapTile<'a, T> {
        start: usize,
        cpts: &'a mut [T],
        csat: &'a mut [T],
        cair: &'a mut [T],
        cptsu: &'a mut [T],
        csatu: &'a mut [T],
        cairu: &'a mut [T],
        csnw: &'a mut [T],
    }

    let (par, tile_cols) = adaptive_tile_plan(n, n);
    let mut it_cpts = out.cpts.chunks_mut(tile_cols);
    let mut it_csat = out.csat.chunks_mut(tile_cols);
    let mut it_cair = out.cair.chunks_mut(tile_cols);
    let mut it_cptsu = out.cptsu.chunks_mut(tile_cols);
    let mut it_csatu = out.csatu.chunks_mut(tile_cols);
    let mut it_cairu = out.cairu.chunks_mut(tile_cols);
    let mut it_csnw = out.csnw.chunks_mut(tile_cols);

    let mut tiles = Vec::with_capacity(n.div_ceil(tile_cols));
    let mut start = 0usize;
    while let (
        Some(cpts),
        Some(csat),
        Some(cair),
        Some(cptsu),
        Some(csatu),
        Some(cairu),
        Some(csnw),
    ) = (
        it_cpts.next(),
        it_csat.next(),
        it_cair.next(),
        it_cptsu.next(),
        it_csatu.next(),
        it_cairu.next(),
        it_csnw.next(),
    ) {
        let w = cpts.len();
        tiles.push(EvapTile {
            start,
            cpts,
            csat,
            cair,
            cptsu,
            csatu,
            cairu,
            csnw,
        });
        start += w;
    }

    let run_tile = |out_tile: EvapTile<'_, T>| {
        for lj in 0..out_tile.cpts.len() {
            let i = out_tile.start + lj;
            let res = vevap_point_core(
                &env,
                tile,
                dt,
                wlmx[i].to_f64(),
                t_lev[i].to_f64(),
                q_lev[i].to_f64(),
                p_surf[i].to_f64(),
                tsk_m1m[i].to_f64(),
                tsa_m1m[i].to_f64(),
                qs[i].to_f64(),
                cfq[i].to_f64(),
                wetb[i].to_f64(),
                wetl[i].to_f64(),
                wetlu[i].to_f64(),
                weth[i].to_f64(),
                weths[i].to_f64(),
            );
            out_tile.cpts[lj] = T::from_f64(res[0]);
            out_tile.csat[lj] = T::from_f64(res[1]);
            out_tile.cair[lj] = T::from_f64(res[2]);
            out_tile.cptsu[lj] = T::from_f64(res[3]);
            out_tile.csatu[lj] = T::from_f64(res[4]);
            out_tile.cairu[lj] = T::from_f64(res[5]);
            out_tile.csnw[lj] = T::from_f64(res[6]);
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
// 6. CANALB — Urban Canyon Albedo
// ===========================================================================

#[inline(never)]
fn canalb_point_core(
    env: &ResolvedLandSurfaceEnv,
    mu0: f64,
    wall_alb: f64,
    road_alb: f64,
    hwr: f64,
) -> f64 {
    if !mu0.is_finite()
        || !wall_alb.is_finite()
        || !road_alb.is_finite()
        || !hwr.is_finite()
        || mu0 < 0.0
        || mu0 > 1.0
        || hwr <= 0.0
        || !(0.0..=1.0).contains(&wall_alb)
        || !(0.0..=1.0).contains(&road_alb)
    {
        return f64::NAN;
    }

    let x_f = env.ls.urban_sky_scatter_frac;
    let mut var1 = mu0.acos().tan();
    if var1 == 0.0 {
        var1 = env.ls.urban_tan_theta_floor;
    }
    let omega0_raw = 1.0 / (var1 * hwr);
    let var1_c = clamp_max_nan(omega0_raw, 1.0);
    let omega0 = var1_c.asin();
    let x_r = (2.0 / PI) * (omega0 - hwr * var1_c * (1.0 - omega0.cos()));
    let x_w = (1.0 - x_r) / (2.0 * hwr);

    let inv_hwr = 1.0 / hwr;
    let aa = (1.0 + hwr * hwr).sqrt() - hwr;
    let bb = (1.0 + inv_hwr * inv_hwr).sqrt() - inv_hwr;
    let cc = 1.0 - aa;
    let dd = 0.5 * (1.0 - bb);

    let shf = [[0.0, cc, aa], [dd, bb, dd], [aa, cc, 0.0]];
    let rfl = [
        [1.0, -road_alb * cc, -road_alb * aa],
        [-wall_alb * dd, 1.0 - wall_alb * bb, -wall_alb * dd],
        [0.0, 0.0, 1.0],
    ];

    let det = rfl[0][0] * rfl[1][1] * rfl[2][2]
        - rfl[0][0] * rfl[1][2] * rfl[2][1]
        - rfl[0][1] * rfl[1][0] * rfl[2][2]
        + rfl[0][1] * rfl[1][2] * rfl[2][0]
        + rfl[0][2] * rfl[1][0] * rfl[2][1]
        - rfl[0][2] * rfl[1][1] * rfl[2][0];
    let detinv = 1.0 / det;

    let rinv = [
        [
            detinv * (rfl[1][1] * rfl[2][2] - rfl[1][2] * rfl[2][1]),
            -detinv * (rfl[0][1] * rfl[2][2] - rfl[0][2] * rfl[2][1]),
            detinv * (rfl[0][1] * rfl[1][2] - rfl[0][2] * rfl[1][1]),
        ],
        [
            -detinv * (rfl[1][0] * rfl[2][2] - rfl[1][2] * rfl[2][0]),
            detinv * (rfl[0][0] * rfl[2][2] - rfl[0][2] * rfl[2][0]),
            -detinv * (rfl[0][0] * rfl[1][2] - rfl[0][2] * rfl[1][0]),
        ],
        [
            detinv * (rfl[1][0] * rfl[2][1] - rfl[1][1] * rfl[2][0]),
            -detinv * (rfl[0][0] * rfl[2][1] - rfl[0][1] * rfl[2][0]),
            detinv * (rfl[0][0] * rfl[1][1] - rfl[0][1] * rfl[1][0]),
        ],
    ];

    let ref_flux = [
        road_alb * (1.0 - x_f) * x_r,
        wall_alb * (1.0 - x_f) * x_w,
        x_f,
    ];
    let mut out_rad = [0.0_f64; 3];
    for i in 0..3 {
        out_rad[i] = rinv[i][0] * ref_flux[0] + rinv[i][1] * ref_flux[1] + rinv[i][2] * ref_flux[2];
    }
    let inc0 = shf[0][0] * out_rad[0]
        + shf[0][1] * out_rad[1]
        + shf[0][2] * out_rad[2]
        + (1.0 - x_f) * x_r
        - out_rad[0];
    let inc1 = shf[1][0] * out_rad[0]
        + shf[1][1] * out_rad[1]
        + shf[1][2] * out_rad[2]
        + (1.0 - x_f) * x_w
        - out_rad[1];

    let canalb = 1.0 - (inc0 + 2.0 * hwr * inc1);
    canalb.clamp(0.0, 1.0)
}

/// Diagnose urban canyon albedo (`CANALB`) at a single point with default constants.
#[inline]
pub fn diagnose_urban_canyon_albedo_point(mu0: f64) -> Result<f64> {
    diagnose_urban_canyon_albedo_point_with_constants(mu0, None, None, None, None)
}

/// Diagnose urban canyon albedo (`CANALB`) at a single point with optional geometry & constants.
#[inline]
pub fn diagnose_urban_canyon_albedo_point_with_constants(
    mu0: f64,
    wall_albedo: Option<f64>,
    road_albedo: Option<f64>,
    canyon_hwr: Option<f64>,
    land_constants: Option<&LandSurfaceConstants>,
) -> Result<f64> {
    let env = resolve_land_surface_env(None, None, land_constants)?;
    let wa = wall_albedo.unwrap_or(env.ls.urban_wall_albedo);
    let ra = road_albedo.unwrap_or(env.ls.urban_road_albedo);
    let hwr = canyon_hwr.unwrap_or(env.ls.urban_canyon_hwr);
    Ok(canalb_point_core(&env, mu0, wa, ra, hwr))
}

/// Diagnose urban canyon albedo (`CANALB`) over slices with default urban geometry.
pub fn diagnose_urban_canyon_albedo_batch<T: FullposFloat>(mu0: &[T]) -> Result<Vec<T>> {
    diagnose_urban_canyon_albedo_batch_with_constants(mu0, None, None, None, None)
}

/// Diagnose urban canyon albedo (`CANALB`) over slices with optional per-point urban geometry & constants.
pub fn diagnose_urban_canyon_albedo_batch_with_constants<T: FullposFloat>(
    mu0: &[T],
    wall_albedo: Option<&[T]>,
    road_albedo: Option<&[T]>,
    canyon_hwr: Option<&[T]>,
    land_constants: Option<&LandSurfaceConstants>,
) -> Result<Vec<T>> {
    let n = mu0.len();
    for (name, opt) in [
        ("wall_albedo", wall_albedo),
        ("road_albedo", road_albedo),
        ("canyon_hwr", canyon_hwr),
    ] {
        if let Some(s) = opt {
            verify_len(name, s, n)?;
        }
    }
    let env = resolve_land_surface_env(None, None, land_constants)?;
    let mut out = vec![T::ZERO; n];
    if n == 0 {
        return Ok(out);
    }

    let eval_chunk = |base: usize, chunk: &mut [T]| {
        for (off, dst) in chunk.iter_mut().enumerate() {
            let i = base + off;
            let wa = wall_albedo.map_or(env.ls.urban_wall_albedo, |s| s[i].to_f64());
            let ra = road_albedo.map_or(env.ls.urban_road_albedo, |s| s[i].to_f64());
            let hwr = canyon_hwr.map_or(env.ls.urban_canyon_hwr, |s| s[i].to_f64());
            *dst = T::from_f64(canalb_point_core(&env, mu0[i].to_f64(), wa, ra, hwr));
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
