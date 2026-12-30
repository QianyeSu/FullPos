//! ECMWF OpenIFS CY49R1 CAPE/CIN (`CUANCAPE2`), entraining plume cloud base (`CUBASEN`),
//! and Eddy-Diffusivity Mass-Flux PBL (`VDFHGHTN`) diagnostics.

use fullpos_core::constants::RATM;
use fullpos_core::fast_math::{fast_exp_f64, fast_ln_f64};
use fullpos_core::thermo::foealfa_with_span;
use fullpos_core::thermo_constants::{ThermoConstSource, ThermodynamicConstants};
use fullpos_core::{
    clamp_max_nan, clamp_min_nan, clamp_nan, gather_level_major_tile_f64, max_nan, min_nan,
    split_col_tiles, split_float_col_tiles, ColTileMut, FloatColTileMut, FloatSliceMut,
    FloatSliceRef, FullposError, FullposFloat, Result,
};
use rayon::prelude::*;

use super::{
    adaptive_tile_plan, compute_njkt_from_pressure, cuinin_col_ref, dispatch_conv,
    njkt_from_half_pressure_ref, njkt_from_strided_ref, verify_all_lens, verify_all_ref_lens,
    verify_len, verify_nlev_min, verify_ref_len, ColLevels, ConvectionConstSource,
    ConvectionConstants, NjktLevels, NO_LEVEL_U32,
};
use crate::execution::{validate_top_down_field_ref, validate_top_down_fields, VerticalOrder};
use crate::moist_thermo::{
    cuadjtq_conv_point, foealfcu_with_span, foeewm_with_tc, foeldcp_with_tc, foelh_with_tc,
    satur_conv_with_tc, CuadjtqMode, MoistThermoSource, SaturFlag,
};
use crate::pbl::{eval_eis_point, DefaultPbl};
use crate::surface_layer::RKAP;

// ---------------------------------------------------------------------------
// 1. OpenIFS CY49R1 `CUANCAPE2` (MUCAPE, MLCAPE_50, MLCAPE_100, CIN, P_DEPL)
// ---------------------------------------------------------------------------

/// Batch output for OpenIFS CY49R1 `CUANCAPE2` CAPE/CIN diagnostics.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct CapeCinBatch<T> {
    /// Approximate `theta_e` CAPE `PCAPE(:,0)` [J kg-1].
    pub cape_thetae: Vec<T>,
    /// Most-unstable `theta_v` CAPE `PCAPE(:,1)` [J kg-1].
    pub mucape: Vec<T>,
    /// 50 hPa mixed-layer `theta_v` CAPE `PCAPE(:,2)` [J kg-1].
    pub mlcape_50: Vec<T>,
    /// 100 hPa mixed-layer `theta_v` CAPE `PCAPE(:,3)` [J kg-1].
    pub mlcape_100: Vec<T>,
    /// Most-unstable convective inhibition `PCIN(:,1)` [J kg-1] (`>= 0`).
    pub mucin: Vec<T>,
    /// 50 hPa mixed-layer convective inhibition `PCIN(:,2)` [J kg-1] (`>= 0`).
    pub mlcin_50: Vec<T>,
    /// 100 hPa mixed-layer convective inhibition `PCIN(:,3)` [J kg-1] (`>= 0`).
    pub mlcin_100: Vec<T>,
    /// Departure pressure level of most-unstable parcel `PPDEPL` \[Pa\].
    pub p_depl: Vec<T>,
}

struct CapeColScratch {
    zexn: Vec<f64>,
    zthetad: Vec<f64>,
    zthv: Vec<f64>,
    zzdz: Vec<f64>,
    zthmix: Vec<f64>,
    zqmix: Vec<f64>,
    zpmix: Vec<f64>,
    zplcl: Vec<f64>,
    zcape: Vec<f64>,
    llpap: Vec<bool>,
}

impl CapeColScratch {
    fn new(nlev: usize) -> Self {
        Self {
            zexn: vec![0.0; nlev],
            zthetad: vec![0.0; nlev],
            zthv: vec![0.0; nlev],
            zzdz: vec![0.0; nlev],
            zthmix: vec![0.0; nlev],
            zqmix: vec![0.0; nlev],
            zpmix: vec![0.0; nlev],
            zplcl: vec![0.0; nlev],
            zcape: vec![0.0; nlev],
            llpap: vec![false; nlev],
        }
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn cuancape_lcl_pressure<C: MoistThermoSource, K: ConvectionConstSource>(
    q_mix: f64,
    p_mix: f64,
    th_mix: f64,
    t_mix: f64,
    zcst: f64,
    t_ref: f64,
    zorkappa: f64,
    tc: C,
    cc: K,
) -> f64 {
    let r3les = tc.r3les();
    let r4les = tc.r4les();
    let ztemp = fast_ln_f64(clamp_min_nan(q_mix, cc.cape_q_mix_min()) * p_mix * zcst);
    let ztd = (r4les * ztemp - r3les * t_ref) / (ztemp - r3les);
    let ztlcl = ztd
        - (cc.bolton_lcl_c0() + cc.bolton_lcl_c1() * (ztd - t_ref)
            - cc.bolton_lcl_c2() * (t_mix - t_ref))
            * (t_mix - ztd);
    let ztlcl_clamped = clamp_nan(ztlcl, cc.lcl_t_min_k(), t_mix);
    RATM * fast_exp_f64(zorkappa * fast_ln_f64(ztlcl_clamped / th_mix))
}

const CAPE_MICRO_TILE_COLS: usize = 32;

struct CapeMicroTileScratch {
    p: Vec<f64>,
    p_h: Vec<f64>,
    t: Vec<f64>,
    q: Vec<f64>,
}

impl CapeMicroTileScratch {
    fn new(micro_cols: usize, nlev: usize) -> Self {
        let nh = nlev + 1;
        Self {
            p: vec![0.0; micro_cols * nlev],
            p_h: vec![0.0; micro_cols * nh],
            t: vec![0.0; micro_cols * nlev],
            q: vec![0.0; micro_cols * nlev],
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn cuancape_col<C: MoistThermoSource, K: ConvectionConstSource>(
    p: &[f64],
    p_h: &[f64],
    t: &[f64],
    q: &[f64],
    nlev: usize,
    njkt: NjktLevels,
    ldphylin: bool,
    tc: C,
    cc: K,
    sc: &mut CapeColScratch,
) -> [f64; 8] {
    let rd = tc.rd();
    let retv = tc.retv();
    let rkappa = tc.rkappa();
    let zorkappa = 1.0 / rkappa;
    let t_ref = tc.t_ref();
    let zcst = 1.0 / tc.r2es();
    let p_low = cc.cuancape_p_low_pa();
    let ml_depths = [cc.cuancape_ml50_pa(), cc.cuancape_ml100_pa()];
    let max_dp = cc.cuancape_max_dp_pa();
    let cape_q_sat_min = cc.cape_q_sat_min();
    let ml_scan_dp = cc.cape_ml_scan_dp_pa();
    let ml_depth = cc.cape_ml_depth_pa();
    let cape_cin_cutoff = cc.cape_cin_cutoff_j_kg();
    let rmincin = cc.rmincin();
    let rticecu_off = cc.rticecu_offset();
    let inv_rticecu = cc.inv_rticecu_span();

    let njkt1 = njkt.njkt1.clamp(1, nlev - 1);
    let njkt2 = njkt.njkt2.clamp(1, nlev - 1);
    let njkt4 = njkt.njkt4.clamp(1, nlev - 1);

    for k in 0..nlev {
        let pk = p[k];
        let tk = t[k];
        let qk = q[k];
        let ph_top = p_h[k];
        let ph_bot = p_h[k + 1];
        if !pk.is_finite()
            || !tk.is_finite()
            || !qk.is_finite()
            || !ph_top.is_finite()
            || !ph_bot.is_finite()
            || pk <= 0.0
            || tk <= 0.0
        {
            return [f64::NAN; 8];
        }
        sc.zexn[k] = fast_exp_f64(rkappa * fast_ln_f64(RATM / pk));
        sc.llpap[k] = false;
        sc.zcape[k] = 0.0;
    }
    let ph_sfc = p_h[nlev];
    if !ph_sfc.is_finite() {
        return [f64::NAN; 8];
    }

    for k in (njkt2..=(nlev - 2)).rev() {
        let pk = p[k];
        let tk = t[k];
        let qk = q[k];
        let active = pk > p_low;
        sc.llpap[k] = active;
        if active {
            let zrpap = 1.0 / pk;
            let mut zqs = clamp_min_nan(foeewm_with_tc(tk, tc) * zrpap, cape_q_sat_min);
            zqs /= 1.0 - retv * zqs;
            let zth = tk * sc.zexn[k];
            let zthetes = zth * fast_exp_f64(foeldcp_with_tc(tk, tc) * zqs / tk);
            sc.zthetad[k] = 1.0 / zthetes;
            sc.zthv[k] = 1.0 / (zth * (1.0 + retv * qk));
            let dp = p_h[k + 1] - p_h[k];
            sc.zzdz[k] = dp * zrpap * rd * tk * (1.0 + retv * qk);
        }
    }

    for jkk in (njkt1..=(nlev - 2)).rev() {
        sc.zcape[jkk] = 0.0;
        let ztmix;
        if ph_sfc - p_h[jkk - 1] < ml_scan_dp {
            let mut th_sum = 0.0;
            let mut q_sum = 0.0;
            let mut p_sum = 0.0;
            for jk in (jkk - 1..=jkk + 1).rev() {
                if p_sum <= ml_depth {
                    let zdp = p_h[jk + 1] - p_h[jk];
                    p_sum += zdp;
                    th_sum += t[jk] * zdp * sc.zexn[jk];
                    q_sum += q[jk] * zdp;
                }
            }
            let zp = 1.0 / p_sum;
            sc.zqmix[jkk] = q_sum * zp;
            sc.zpmix[jkk] = p_h[jkk + 2] - 0.5 * p_sum;
            sc.zthmix[jkk] = th_sum * zp;
            ztmix = sc.zthmix[jkk] * fast_exp_f64(rkappa * fast_ln_f64(sc.zpmix[jkk] / RATM));
        } else {
            let qk = q[jkk];
            let pk = p[jkk];
            let tk = t[jkk];
            sc.zqmix[jkk] = qk;
            sc.zpmix[jkk] = pk;
            ztmix = tk;
            sc.zthmix[jkk] = tk * fast_exp_f64(rkappa * fast_ln_f64(RATM / pk));
        }
        let ztheteu =
            sc.zthmix[jkk] * fast_exp_f64(foeldcp_with_tc(ztmix, tc) * sc.zqmix[jkk] / ztmix);
        let llz = (ph_sfc - p_h[jkk]) < max_dp;
        let zplcl = cuancape_lcl_pressure(
            sc.zqmix[jkk],
            sc.zpmix[jkk],
            sc.zthmix[jkk],
            ztmix,
            zcst,
            t_ref,
            zorkappa,
            tc,
            cc,
        );
        sc.zplcl[jkk] = zplcl;
        if llz {
            for jk in (njkt2..=jkk).rev() {
                if sc.llpap[jk] {
                    let ztemp = ztheteu * sc.zthetad[jk] - 1.0;
                    if p[jk] <= zplcl && ztemp > 0.0 {
                        sc.zcape[jkk] += ztemp * sc.zzdz[jk];
                    }
                }
            }
        }
    }

    let mut cape_thetae = 0.0;
    let mut jdep0 = nlev - 2;
    for jk in (njkt1..=(nlev - 2)).rev() {
        if sc.zcape[jk] > cape_thetae {
            cape_thetae = sc.zcape[jk];
            jdep0 = jk;
        }
    }
    let p_depl = p[jdep0];

    // Mixed-layer 50 hPa and 100 hPa parcels
    let zdp_bot = ph_sfc - p_h[nlev - 1];
    let mut ml_pmix = [zdp_bot; 2];
    let mut ml_thmix = [t[nlev - 1] * zdp_bot * sc.zexn[nlev - 1]; 2];
    let mut ml_qmix = [q[nlev - 1] * zdp_bot; 2];
    let mut zpmixa = zdp_bot;
    for jk in (njkt4..=(nlev - 2)).rev() {
        let zdp = p_h[jk + 1] - p_h[jk];
        zpmixa += zdp;
        for m in 0..2 {
            if zpmixa <= ml_depths[m] {
                ml_pmix[m] += zdp;
                ml_thmix[m] += t[jk] * zdp * sc.zexn[jk];
                ml_qmix[m] += q[jk] * zdp;
            }
        }
    }
    let mut ml_plcl = [0.0_f64; 2];
    for m in 0..2 {
        let zp = 1.0 / ml_pmix[m];
        ml_thmix[m] *= zp;
        ml_qmix[m] *= zp;
        ml_pmix[m] = ph_sfc - 0.5 * ml_pmix[m];
        let ztmix = ml_thmix[m] * fast_exp_f64(rkappa * fast_ln_f64(ml_pmix[m] / RATM));
        ml_plcl[m] = cuancape_lcl_pressure(
            ml_qmix[m],
            ml_pmix[m],
            ml_thmix[m],
            ztmix,
            zcst,
            t_ref,
            zorkappa,
            tc,
            cc,
        );
    }

    let has_mu_parcel = njkt1 <= nlev - 2;
    let parcels = [
        if has_mu_parcel {
            (
                sc.zthmix[jdep0],
                sc.zqmix[jdep0],
                sc.zpmix[jdep0],
                sc.zplcl[jdep0],
            )
        } else {
            (0.0, 0.0, 0.0, 0.0)
        },
        (ml_thmix[0], ml_qmix[0], ml_pmix[0], ml_plcl[0]),
        (ml_thmix[1], ml_qmix[1], ml_pmix[1], ml_plcl[1]),
    ];
    let mut cape_out = [0.0_f64; 3];
    let mut cin_out = [0.0_f64; 3];

    for (jn, &(thmix, qmix, pmix, plcl)) in parcels.iter().enumerate() {
        if jn == 0 && !has_mu_parcel {
            continue;
        }
        let mut zcin2 = 0.0;
        let mut zcape_v = 0.0;
        let mut ztu_prev = thmix / sc.zexn[nlev - 2];
        let mut zqs_prev = qmix;
        if nlev >= 3 && njkt2 <= nlev - 3 {
            for jk in (njkt2..=(nlev - 3)).rev() {
                if sc.llpap[jk] {
                    let pk = p[jk];
                    let mut ztu = ztu_prev * sc.zexn[jk + 1] / sc.zexn[jk];
                    let mut zqs = zqs_prev;
                    if pk <= plcl {
                        let (t_adj, q_adj) = cuadjtq_conv_point(
                            pk,
                            ztu,
                            zqs,
                            CuadjtqMode::UpdraftCondensation,
                            ldphylin,
                            false,
                            rticecu_off,
                            inv_rticecu,
                            tc,
                        );
                        ztu = t_adj;
                        zqs = q_adj;
                    }
                    if pk <= pmix {
                        let ztvemp = ztu * sc.zexn[jk] * (1.0 + retv * zqs) * sc.zthv[jk] - 1.0;
                        if pk <= plcl {
                            zcape_v += clamp_min_nan(ztvemp, 0.0) * sc.zzdz[jk];
                        }
                        if ztvemp < 0.0 && zcape_v < cape_cin_cutoff {
                            zcin2 += ztvemp * sc.zzdz[jk];
                        }
                    }
                    ztu_prev = ztu;
                    zqs_prev = zqs;
                }
            }
        }
        cin_out[jn] = -clamp_min_nan(zcin2, rmincin);
        cape_out[jn] = zcape_v;
    }

    [
        cape_thetae,
        cape_out[0],
        cape_out[1],
        cape_out[2],
        cin_out[0],
        cin_out[1],
        cin_out[2],
        p_depl,
    ]
}

/// Diagnose OpenIFS CY49R1 `CUANCAPE2` CAPE/CIN diagnostics across `(nlev, ncol)` columns.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cape_cin_batch_with_constants<T: FullposFloat>(
    p: &[T],
    p_h: &[T],
    t: &[T],
    q: &[T],
    nlev: usize,
    ncol: usize,
    njkt: Option<NjktLevels>,
    ldphylin: bool,
    constants: Option<&ThermodynamicConstants>,
    conv_constants: Option<&ConvectionConstants>,
) -> Result<CapeCinBatch<T>> {
    verify_nlev_min("diagnose_cape_cin_batch_with_constants", nlev, 3)?;
    let n_full = nlev * ncol;
    let n_half = (nlev + 1) * ncol;
    verify_all_lens(&[("p", p), ("t", t), ("q", q)], n_full)?;
    verify_len("p_h", p_h, n_half)?;
    validate_top_down_fields(
        "diagnose_cape_cin_batch_with_constants",
        ncol,
        &[
            ("p", p, nlev, VerticalOrder::Pressure),
            ("p_h", p_h, nlev + 1, VerticalOrder::HalfLevelPressure),
        ],
    )?;

    let mut out = CapeCinBatch {
        cape_thetae: vec![T::ZERO; ncol],
        mucape: vec![T::ZERO; ncol],
        mlcape_50: vec![T::ZERO; ncol],
        mlcape_100: vec![T::ZERO; ncol],
        mucin: vec![T::ZERO; ncol],
        mlcin_50: vec![T::ZERO; ncol],
        mlcin_100: vec![T::ZERO; ncol],
        p_depl: vec![T::ZERO; ncol],
    };
    if ncol == 0 {
        return Ok(out);
    }

    struct CapeCinTile<'a, T> {
        start: usize,
        cape_thetae: &'a mut [T],
        mucape: &'a mut [T],
        mlcape_50: &'a mut [T],
        mlcape_100: &'a mut [T],
        mucin: &'a mut [T],
        mlcin_50: &'a mut [T],
        mlcin_100: &'a mut [T],
        p_depl: &'a mut [T],
    }

    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
    let mut it_ct = out.cape_thetae.chunks_mut(tile_cols);
    let mut it_mu = out.mucape.chunks_mut(tile_cols);
    let mut it_ml50 = out.mlcape_50.chunks_mut(tile_cols);
    let mut it_ml100 = out.mlcape_100.chunks_mut(tile_cols);
    let mut it_mucin = out.mucin.chunks_mut(tile_cols);
    let mut it_cin50 = out.mlcin_50.chunks_mut(tile_cols);
    let mut it_cin100 = out.mlcin_100.chunks_mut(tile_cols);
    let mut it_depl = out.p_depl.chunks_mut(tile_cols);

    let mut tiles = Vec::with_capacity(ncol.div_ceil(tile_cols));
    let mut start = 0usize;
    while let (
        Some(cape_thetae),
        Some(mucape),
        Some(mlcape_50),
        Some(mlcape_100),
        Some(mucin),
        Some(mlcin_50),
        Some(mlcin_100),
        Some(p_depl),
    ) = (
        it_ct.next(),
        it_mu.next(),
        it_ml50.next(),
        it_ml100.next(),
        it_mucin.next(),
        it_cin50.next(),
        it_cin100.next(),
        it_depl.next(),
    ) {
        let w = cape_thetae.len();
        tiles.push(CapeCinTile {
            start,
            cape_thetae,
            mucape,
            mlcape_50,
            mlcape_100,
            mucin,
            mlcin_50,
            mlcin_100,
            p_depl,
        });
        start += w;
    }

    let max_micro_cap = ncol.min(tile_cols).min(CAPE_MICRO_TILE_COLS);
    let nh = nlev + 1;
    dispatch_conv!(constants, conv_constants, |tc, cc| {
        let run_tile = |(sc, mt): &mut (CapeColScratch, CapeMicroTileScratch),
                        tile: CapeCinTile<'_, T>| {
            let width = tile.cape_thetae.len();
            let micro_cap = width.min(max_micro_cap);
            let mut sub_off = 0usize;
            while sub_off < width {
                let sub_w = (width - sub_off).min(micro_cap);
                let col_off = tile.start + sub_off;
                gather_level_major_tile_f64(p, nlev, ncol, col_off, sub_w, &mut mt.p);
                gather_level_major_tile_f64(p_h, nh, ncol, col_off, sub_w, &mut mt.p_h);
                gather_level_major_tile_f64(t, nlev, ncol, col_off, sub_w, &mut mt.t);
                gather_level_major_tile_f64(q, nlev, ncol, col_off, sub_w, &mut mt.q);
                for mj in 0..sub_w {
                    let lj = sub_off + mj;
                    let p_col = &mt.p[mj * nlev..(mj + 1) * nlev];
                    let ph_col = &mt.p_h[mj * nh..(mj + 1) * nh];
                    let t_col = &mt.t[mj * nlev..(mj + 1) * nlev];
                    let q_col = &mt.q[mj * nlev..(mj + 1) * nlev];
                    let njkt_col = njkt
                        .unwrap_or_else(|| compute_njkt_from_pressure(p_col))
                        .clamp_for_nlev(nlev);
                    let res = cuancape_col(
                        p_col, ph_col, t_col, q_col, nlev, njkt_col, ldphylin, tc, cc, sc,
                    );
                    tile.cape_thetae[lj] = T::from_f64(res[0]);
                    tile.mucape[lj] = T::from_f64(res[1]);
                    tile.mlcape_50[lj] = T::from_f64(res[2]);
                    tile.mlcape_100[lj] = T::from_f64(res[3]);
                    tile.mucin[lj] = T::from_f64(res[4]);
                    tile.mlcin_50[lj] = T::from_f64(res[5]);
                    tile.mlcin_100[lj] = T::from_f64(res[6]);
                    tile.p_depl[lj] = T::from_f64(res[7]);
                }
                sub_off += sub_w;
            }
        };
        if par {
            let scratch_pool = fullpos_core::streaming::ScratchPool::for_active_threads();
            tiles.into_par_iter().for_each_init(
                || {
                    scratch_pool.checkout(|| {
                        (
                            CapeColScratch::new(nlev),
                            CapeMicroTileScratch::new(max_micro_cap, nlev),
                        )
                    })
                },
                |state, tile| run_tile(state, tile),
            );
        } else {
            let mut state = (
                CapeColScratch::new(nlev),
                CapeMicroTileScratch::new(max_micro_cap, nlev),
            );
            for tile in tiles {
                run_tile(&mut state, tile);
            }
        }
        Ok(out)
    })
}

/// Diagnose OpenIFS CY49R1 `CUANCAPE2` CAPE/CIN diagnostics using default constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_cape_cin_batch<T: FullposFloat>(
    p: &[T],
    p_h: &[T],
    t: &[T],
    q: &[T],
    nlev: usize,
    ncol: usize,
    njkt: Option<NjktLevels>,
    ldphylin: bool,
    constants: Option<&ThermodynamicConstants>,
) -> Result<CapeCinBatch<T>> {
    diagnose_cape_cin_batch_with_constants(
        p, p_h, t, q, nlev, ncol, njkt, ldphylin, constants, None,
    )
}

// ---------------------------------------------------------------------------
// 2. OpenIFS CY49R1 `CUBASEN` convective cloud-base / plume trigger
// ---------------------------------------------------------------------------

/// Batch output for OpenIFS CY49R1 `CUBASEN` convective base and plume diagnostics.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ConvectiveBaseBatch<T> {
    /// Updraft temperature `PTU` \[K\], shape `(nlev, ncol)`.
    pub t_u: Vec<T>,
    /// Updraft specific humidity `PQU` [kg kg-1], shape `(nlev, ncol)`.
    pub q_u: Vec<T>,
    /// Updraft liquid/ice condensate `PLU` [kg kg-1], shape `(nlev, ncol)`.
    pub l_u: Vec<T>,
    /// Surface-parcel updraft kinetic energy on half levels `PWU2H` [m2 s-2], shape `(nlev, ncol)`.
    pub wu2_h: Vec<T>,
    /// Updraft vertical velocity at cloud base `PWUBASE` [m s-1], shape `(ncol,)`.
    pub w_ubase: Vec<T>,
    /// Convective layer flag `KLAB` (`0` stable, `1` subcloud, `2` cloud), shape `(nlev, ncol)`.
    pub klab: Vec<u8>,
    /// Active convection flag `LDCUM`, shape `(ncol,)`.
    pub ldcum: Vec<bool>,
    /// Boundary-layer cloud flag `LDSC`, shape `(ncol,)`.
    pub ldsc: Vec<bool>,
    /// 0-based convective cloud base level `KCBOT` (`NO_LEVEL_U32` if none), shape `(ncol,)`.
    pub kcbot: Vec<u32>,
    /// 0-based boundary-layer cloud base level `KBOTSC` (`NO_LEVEL_U32` if none), shape `(ncol,)`.
    pub kbotsc: Vec<u32>,
    /// 0-based convective cloud top level `KCTOP` (`NO_LEVEL_U32` if none), shape `(ncol,)`.
    pub kctop: Vec<u32>,
    /// 0-based parcel departure level `KDPL`, shape `(ncol,)`.
    pub kdpl: Vec<u32>,
    /// Maximum pseudoadiabatic plume CAPE `PCAPE` [J kg-1], shape `(ncol,)`.
    pub cape: Vec<T>,
}

struct CubasenScratch {
    t_enh: Vec<f64>,
    q_enh: Vec<f64>,
    q_senh: Vec<f64>,
    q_sen: Vec<f64>,
    s_enh: Vec<f64>,
    z_tu: Vec<f64>,
    z_qu: Vec<f64>,
    z_lu: Vec<f64>,
    z_suh: Vec<f64>,
    z_buoh: Vec<f64>,
    z_wu2h: Vec<f64>,
    t_u: Vec<f64>,
    q_u: Vec<f64>,
    l_u: Vec<f64>,
    wu2_h: Vec<f64>,
    ilab: Vec<u8>,
    klab: Vec<u8>,
    zcape: Vec<f64>,
}

impl CubasenScratch {
    fn new(nlev: usize) -> Self {
        Self {
            t_enh: vec![0.0; nlev],
            q_enh: vec![0.0; nlev],
            q_senh: vec![0.0; nlev],
            q_sen: vec![0.0; nlev],
            s_enh: vec![0.0; nlev],
            z_tu: vec![0.0; nlev],
            z_qu: vec![0.0; nlev],
            z_lu: vec![0.0; nlev],
            z_suh: vec![0.0; nlev],
            z_buoh: vec![0.0; nlev],
            z_wu2h: vec![0.0; nlev],
            t_u: vec![0.0; nlev],
            q_u: vec![0.0; nlev],
            l_u: vec![0.0; nlev],
            wu2_h: vec![0.0; nlev],
            ilab: vec![0; nlev],
            klab: vec![0; nlev],
            zcape: vec![0.0; nlev],
        }
    }
}

struct CubasenColSummary {
    w_ubase: f64,
    ldcum: bool,
    ldsc: bool,
    kcbot: u32,
    kbotsc: u32,
    kctop: u32,
    kdpl: u32,
    cape: f64,
}

#[allow(clippy::too_many_arguments)]
fn cubasen_col<C: MoistThermoSource, K: ConvectionConstSource>(
    geom_h: FloatSliceRef<'_>,
    p_h: FloatSliceRef<'_>,
    q_hfl_sfc: f64,
    ahfs_sfc: f64,
    t_enqa: Option<FloatSliceRef<'_>>,
    kmfl_sfc: f64,
    t_en: FloatSliceRef<'_>,
    q_en: FloatSliceRef<'_>,
    q_sen: Option<&[f64]>,
    geom: FloatSliceRef<'_>,
    ldland: bool,
    ldmixs: bool,
    ldtdkmf: bool,
    kindex: usize,
    njkt: NjktLevels,
    ldphylin: bool,
    nlev: usize,
    ncol: usize,
    j: usize,
    tc: C,
    cc: K,
    sc: &mut CubasenScratch,
) -> CubasenColSummary {
    let cpd = tc.cp_dry();
    let inv_cpd = 1.0 / cpd;
    let rd = tc.rd();
    let retv = tc.retv();
    let g = tc.g();
    let inv_g = 1.0 / g;
    let t_ref = tc.t_ref();
    let ralfdcp = tc.ralfdcp();
    let r5les = tc.r3les() * (t_ref - tc.r4les());
    let r5ies = tc.r3ies() * (t_ref - tc.r4ies());
    let rplrg = cc.rplrg();
    let rpldare = cc.rpldare();
    let entrorg = cc.entrorg();
    let entstpc1 = cc.entstpc1();
    let entstpc2 = cc.entstpc2();
    let entstpc3 = cc.entstpc3();
    let rdepths = cc.rdepths();
    let rlmin = cc.rlmin();
    let entr_org_factor = cc.cupdra_entr_org_factor();
    let buoy_scale = cc.cubasen_buoy_scale();
    let wstar_scale = cc.cubasen_wstar_scale();
    let sfc_dt_max = cc.cubasen_sfc_dt_max_k();
    let sfc_dq_max = cc.cubasen_sfc_dq_max();
    let ml_scan_dp = cc.cubasen_ml_scan_dp_pa();
    let rticecu_off = cc.rticecu_offset();
    let inv_rticecu = cc.inv_rticecu_span();

    let jkt1 = kindex.min(nlev - 1);
    let jkt2 = njkt.njkt2.clamp(1, nlev - 1);
    let njkt6 = njkt.njkt6.min(nlev - 1);

    for k in 0..nlev {
        let idx = k * ncol + j;
        let th = sc.t_enh[k];
        let qh = sc.q_enh[k];
        let gh = geom_h.get_f64(idx);
        sc.t_u[k] = th;
        sc.q_u[k] = qh;
        sc.l_u[k] = 0.0;
        sc.klab[k] = 0;
        sc.z_tu[k] = th;
        sc.z_qu[k] = qh;
        sc.z_lu[k] = 0.0;
        sc.ilab[k] = 0;
        sc.zcape[k] = 0.0;
        sc.wu2_h[k] = 0.0;
        sc.z_wu2h[k] = 0.0;
        sc.s_enh[k] = cpd * th + gh;
    }

    let mut w_ubase = 0.0;
    let mut llgo_on = true;
    let mut llfirst = true;
    let mut lldeep = false;
    let mut kdpl = (nlev - 1) as u32;
    let mut ldcum = false;
    let mut ldsc = false;
    let mut kcbot = NO_LEVEL_U32;
    let mut kbotsc = NO_LEVEL_U32;
    let mut kctop = NO_LEVEL_U32;
    let mut ztex = 0.0_f64;
    let mut zqex = 0.0_f64;

    let bot_idx = (nlev - 1) * ncol + j;
    let ph_sfc = p_h.get_f64(nlev * ncol + j);
    let gh_sfc = geom_h.get_f64(nlev * ncol + j);

    for jkk in (jkt1..nlev).rev() {
        if !llgo_on {
            continue;
        }
        let idpl = jkk;
        let mut icbot = jkk;
        let mut ibotsc = nlev.saturating_sub(2);
        let mut ictop = nlev.saturating_sub(2);
        let mut lldcum = false;
        let mut lldsc = false;

        let jkk_idx = jkk * ncol + j;
        let jkk_bot_ph = p_h.get_f64((jkk + 1) * ncol + j);
        let jkk_gh = geom_h.get_f64(jkk_idx);

        if jkk == nlev - 1 {
            let t_bot = t_en.get_f64(bot_idx);
            let q_bot = q_en.get_f64(bot_idx);
            let zrho = jkk_bot_ph / (rd * t_bot * (1.0 + retv * q_bot));
            let zkhvfl = (ahfs_sfc * inv_cpd + retv * t_bot * q_hfl_sfc) / (zrho * rplrg * rpldare);
            let zust = clamp_min_nan(kmfl_sfc.sqrt(), cc.cubasen_ustar_min_m_s());
            let mut zws = zust.powi(3)
                - buoy_scale * RKAP * zkhvfl * (geom_h.get_f64(bot_idx) - gh_sfc) / t_bot;
            ztex = 0.0;
            zqex = 0.0;
            if zkhvfl < 0.0 {
                zws = wstar_scale * zws.powf(0.3333_f64);
                sc.ilab[jkk] = 1;
                ztex = clamp_nan(
                    -buoy_scale * ahfs_sfc / (zrho * zws * cpd * rplrg * rpldare),
                    cc.vdf_parcel_excess_k(),
                    sfc_dt_max,
                );
                zqex = clamp_nan(
                    -buoy_scale * q_hfl_sfc / (zrho * zws * rplrg * rpldare),
                    cc.vdf_parcel_q_excess(),
                    sfc_dq_max,
                );
                sc.z_qu[jkk] = sc.q_enh[jkk] + zqex;
                sc.z_suh[jkk] = sc.s_enh[jkk] + cpd * ztex;
                sc.z_tu[jkk] = (sc.s_enh[jkk] - jkk_gh) * inv_cpd + ztex;
                sc.z_lu[jkk] = 0.0;
                sc.z_wu2h[jkk] = zws * zws + cc.cubasen_wu2h_offset();
                sc.wu2_h[jkk] = sc.z_wu2h[jkk];
                let ztvenh = (1.0 + retv * sc.q_enh[jkk]) * (sc.s_enh[jkk] - jkk_gh) * inv_cpd;
                let ztvuh = (1.0 + retv * sc.z_qu[jkk]) * sc.z_tu[jkk];
                sc.z_buoh[jkk] = (ztvuh - ztvenh) * g / ztvenh;
            } else {
                llgo_on = false;
            }
        } else {
            sc.ilab[jkk] = 1;
            let mut ztexc = cc.vdf_parcel_excess_k();
            let mut zqexc = cc.vdf_parcel_q_excess();
            if jkk == nlev - 2 {
                ztexc = max_nan(ztexc, ztex);
                zqexc = max_nan(zqexc, zqex);
                if ldtdkmf {
                    ztexc = clamp_max_nan(ztexc, cc.cubasen_plume_dt_max_k());
                    zqexc = clamp_max_nan(zqexc, cc.cubasen_plume_dq_max());
                } else {
                    ztexc = clamp_max_nan(ztexc, sfc_dt_max);
                    zqexc = clamp_max_nan(zqexc, sfc_dq_max);
                }
            }
            if ldland
                && jkk < nlev - 2
                && jkk > njkt6
                && sc.q_enh[jkk] / q_sen.unwrap_or(&sc.q_sen)[jkk] < cc.cubasen_land_rh_trigger()
            {
                let qa = t_enqa.map_or(0.0, |s| s.get_f64(jkk_idx));
                zqexc += clamp_nan(
                    qa * cc.cubasen_land_qa_boost(),
                    0.0,
                    cc.cubasen_land_dq_floor(),
                );
            }
            sc.z_qu[jkk] = sc.q_enh[jkk] + zqexc;
            sc.z_suh[jkk] = sc.s_enh[jkk] + cpd * ztexc;
            sc.z_tu[jkk] = (sc.s_enh[jkk] - jkk_gh) * inv_cpd + ztexc;
            sc.z_lu[jkk] = 0.0;
            if jkk >= 1 && ph_sfc - p_h.get_f64((jkk - 1) * ncol + j) < ml_scan_dp {
                let mut q_acc = 0.0;
                let mut s_acc = 0.0;
                let mut w1 = 0.0;
                for jk in (jkk - 1..=jkk + 1).rev() {
                    if w1 < cc.cubasen_ml_depth_pa() && jk >= 1 {
                        let w2 = p_h.get_f64(jk * ncol + j) - p_h.get_f64((jk - 1) * ncol + j);
                        w1 += w2;
                        q_acc += sc.q_enh[jk] * w2;
                        s_acc += sc.s_enh[jk] * w2;
                    }
                }
                if w1 > 0.0 {
                    sc.z_qu[jkk] = q_acc / w1 + zqexc;
                    sc.z_suh[jkk] = s_acc / w1 + cpd * ztexc;
                    sc.z_tu[jkk] = (sc.z_suh[jkk] - jkk_gh) * inv_cpd + ztexc;
                }
            }
            sc.z_wu2h[jkk] = 1.0;
            let ztvenh = (1.0 + retv * sc.q_enh[jkk]) * (sc.s_enh[jkk] - jkk_gh) * inv_cpd;
            let ztvuh = (1.0 + retv * sc.z_qu[jkk]) * sc.z_tu[jkk];
            sc.z_buoh[jkk] = (ztvuh - ztvenh) * g / ztvenh;
        }

        // Ascent loop from jkk - 1 up to jkt2
        if jkk >= 1 && jkt2 <= jkk - 1 {
            for jk in (jkt2..=(jkk - 1)).rev() {
                if !llgo_on {
                    break;
                }
                let idx = jk * ncol + j;
                let gh_k = geom_h.get_f64(idx);
                let gh_kp1 = geom_h.get_f64((jk + 1) * ncol + j);
                let zdz = (gh_k - gh_kp1) * inv_g;
                let zmix = if jkk == nlev - 1 || jkt1 == nlev - 2 {
                    let h_ref = if ldtdkmf { gh_k } else { geom.get_f64(idx) };
                    let zeps = entstpc1 / ((h_ref - gh_sfc) * inv_g * rplrg) + entstpc2;
                    let zeps = if !ldtdkmf && ldmixs && jkt1 == nlev - 1 && sc.z_lu[jk + 1] > 0.0 {
                        zeps * entstpc3
                    } else {
                        zeps
                    };
                    let zm = 0.5 * zdz * rplrg * zeps;
                    if ldtdkmf {
                        zm
                    } else {
                        clamp_max_nan(zm, 1.0)
                    }
                } else {
                    let qs_ref = q_sen.unwrap_or(&sc.q_sen);
                    let qs_ratio = qs_ref[jk] / qs_ref[nlev - 1];
                    clamp_max_nan(
                        entr_org_factor * entrorg * zdz * clamp_max_nan(qs_ratio.powi(3), 1.0),
                        1.0,
                    )
                };
                let zqf = 0.5 * (sc.q_enh[jk + 1] + sc.q_enh[jk]);
                let zsf = 0.5 * (sc.s_enh[jk + 1] + sc.s_enh[jk]);
                if jkk == nlev - 1 || jkt1 == nlev - 2 {
                    let ztmp = 1.0 / (1.0 + zmix);
                    sc.z_qu[jk] = (sc.z_qu[jk + 1] * (1.0 - zmix) + 2.0 * zmix * zqf) * ztmp;
                    sc.z_suh[jk] = (sc.z_suh[jk + 1] * (1.0 - zmix) + 2.0 * zmix * zsf) * ztmp;
                } else {
                    sc.z_qu[jk] = sc.z_qu[jk + 1] * (1.0 - zmix) + zqf * zmix;
                    sc.z_suh[jk] = sc.z_suh[jk + 1] * (1.0 - zmix) + zsf * zmix;
                }
                let zqold = sc.z_qu[jk];
                let ztu_pre = (sc.z_suh[jk] - gh_k) * inv_cpd;
                let ph_k = p_h.get_f64(idx);
                let (t_adj, q_adj) = cuadjtq_conv_point(
                    ph_k,
                    ztu_pre,
                    sc.z_qu[jk],
                    CuadjtqMode::UpdraftCondensation,
                    ldphylin,
                    false,
                    rticecu_off,
                    inv_rticecu,
                    tc,
                );
                sc.z_tu[jk] = t_adj;
                sc.z_qu[jk] = q_adj;

                let zdq = clamp_min_nan(zqold - q_adj, 0.0);
                let zlglac = zdq
                    * ((1.0 - foealfcu_with_span(t_adj, t_ref, rticecu_off, inv_rticecu))
                        - (1.0
                            - foealfcu_with_span(
                                sc.z_tu[jk + 1],
                                t_ref,
                                rticecu_off,
                                inv_rticecu,
                            )));
                sc.z_lu[jk] = 0.5 * (sc.z_lu[jk + 1] + zdq);
                sc.z_tu[jk] = t_adj + ralfdcp * zlglac;
                sc.z_suh[jk] = cpd * sc.z_tu[jk] + gh_k;

                let ztvuh =
                    (1.0 + retv * sc.z_qu[jk] - sc.z_lu[jk]) * sc.z_tu[jk] + ralfdcp * zlglac;
                let ztvenh = (1.0 + retv * sc.q_enh[jk]) * (sc.s_enh[jk] - gh_k) * inv_cpd;
                sc.z_buoh[jk] = (ztvuh - ztvenh) * g / ztvenh;
                let zbuof = 0.5 * (sc.z_buoh[jk] + sc.z_buoh[jk + 1]);

                let ztmp = 1.0 / (1.0 + 2.0 * zmix);
                sc.z_wu2h[jk] = (sc.z_wu2h[jk + 1] * (1.0 - 2.0 * zmix) + 2.0 * zbuof * zdz) * ztmp;
                if jkk == nlev - 1 {
                    sc.wu2_h[jk] = sc.z_wu2h[jk];
                }
                sc.zcape[jkk] += clamp_min_nan(zbuof * zdz, 0.0);

                if sc.z_lu[jk] > 0.0 && sc.ilab[jk + 1] == 1 {
                    let ph_ik = p_h.get_f64((jk + 1) * ncol + j);
                    let t_ik = sc.z_tu[jk + 1];
                    let zesdp = foeewm_with_tc(t_ik, tc) / ph_ik;
                    let mut zqsu = clamp_max_nan(zesdp, cc.cubasen_qmax());
                    zqsu /= 1.0 - retv * zqsu;
                    let zdq_cb = clamp_max_nan(sc.z_qu[jk + 1] - zqsu, 0.0);
                    let zalfaw =
                        foealfa_with_span(t_ik, t_ref, tc.rtice_offset(), tc.inv_rtice_span());
                    let zfacw = r5les / (t_ik - tc.r4les()).powi(2);
                    let zfaci = r5ies / (t_ik - tc.r4ies()).powi(2);
                    let zfac = zalfaw * zfacw + (1.0 - zalfaw) * zfaci;
                    let zdqsdt = zfac / (1.0 - retv * zesdp) * zqsu;
                    let zdtdp = rd * t_ik / (cpd * ph_ik);
                    let zcbase = ph_ik + zdq_cb / (zdqsdt * zdtdp);
                    let zpdiff_top = zcbase - ph_k;
                    let zpdiff_bot = ph_ik - zcbase;
                    if zpdiff_top > zpdiff_bot && sc.z_wu2h[jk + 1] > 0.0 {
                        let jkb = (nlev - 2).min(jk + 1);
                        sc.ilab[jkb] = 2;
                        sc.ilab[jk] = 2;
                        lldsc = true;
                        ibotsc = jkb;
                        icbot = jkb;
                        sc.z_lu[jk + 1] = rlmin;
                    } else if zpdiff_top <= zpdiff_bot && sc.z_wu2h[jk] > 0.0 {
                        sc.ilab[jk] = 2;
                        lldsc = true;
                        ibotsc = jk;
                        icbot = jk;
                    }
                }

                if sc.z_wu2h[jk] < 0.0 {
                    llgo_on = false;
                    if sc.z_lu[jk + 1] > 0.0 {
                        ictop = jk;
                        lldcum = true;
                    } else {
                        lldcum = false;
                    }
                } else if sc.z_lu[jk] > 0.0 {
                    sc.ilab[jk] = 2;
                } else {
                    sc.ilab[jk] = 1;
                }
            }
        }

        if jkk == nlev - 1 || (jkk == nlev - 2 && jkt1 == nlev - 2) {
            ldsc = lldsc;
            kbotsc = if ldsc { ibotsc as u32 } else { NO_LEVEL_U32 };
            let dp_cloud = p_h.get_f64(icbot * ncol + j) - p_h.get_f64(ictop * ncol + j);
            if dp_cloud > rdepths && jkt1 < nlev - 2 {
                lldcum = false;
            }
            lldeep = false;
            llgo_on = if jkt1 == nlev - 2 { !lldcum } else { true };
            if lldcum {
                kcbot = icbot as u32;
                kctop = ictop as u32;
                kdpl = idpl as u32;
                ldcum = true;
                w_ubase = clamp_min_nan(sc.z_wu2h[icbot], 0.0).sqrt();
            } else {
                kctop = NO_LEVEL_U32;
                kcbot = NO_LEVEL_U32;
                kdpl = (nlev - 2) as u32;
                ldcum = false;
                w_ubase = 0.0;
            }
            for k in (0..nlev).rev() {
                if k >= ictop || (jkt1 >= nlev - 2 && jkk == nlev - 1) {
                    sc.klab[k] = sc.ilab[k];
                    sc.t_u[k] = sc.z_tu[k];
                    sc.q_u[k] = sc.z_qu[k];
                    sc.l_u[k] = sc.z_lu[k];
                }
            }
        } else {
            if !lldeep {
                lldeep = (p_h.get_f64(icbot * ncol + j) - p_h.get_f64(ictop * ncol + j)) >= rdepths;
            }
            let llreset = lldeep && llfirst;
            if llreset {
                for k in (0..nlev).rev() {
                    if k <= idpl && k >= ictop {
                        sc.klab[k] = sc.ilab[k];
                        sc.t_u[k] = sc.z_tu[k];
                        sc.q_u[k] = sc.z_qu[k];
                        sc.l_u[k] = sc.z_lu[k];
                    } else {
                        sc.klab[k] = 1;
                        sc.t_u[k] = sc.t_enh[k];
                        sc.q_u[k] = sc.q_enh[k];
                        sc.l_u[k] = 0.0;
                    }
                    if k < ictop {
                        sc.klab[k] = 0;
                    }
                }
                kdpl = idpl as u32;
                kctop = ictop as u32;
                kcbot = icbot as u32;
                ldcum = lldcum;
                ldsc = false;
                kbotsc = NO_LEVEL_U32;
                w_ubase = clamp_min_nan(sc.z_wu2h[icbot], 0.0).sqrt();
                llfirst = false;
            }
            llgo_on = !lldeep;
        }
    }

    let cape = sc.zcape.iter().copied().fold(0.0_f64, max_nan);
    CubasenColSummary {
        w_ubase,
        ldcum,
        ldsc,
        kcbot,
        kbotsc,
        kctop,
        kdpl,
        cape,
    }
}

/// Diagnose convective cloud base, top, departure level, and plume CAPE following OpenIFS
/// CY49R1 `CUBASEN` (`CUININ` half-level fields supplied as input).
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn diagnose_convective_base_batch_with_constants<T: FullposFloat>(
    t_enh: &[T],
    q_enh: &[T],
    geom_h: &[T],
    p_h: &[T],
    q_hfl_sfc: &[T],
    ahfs_sfc: &[T],
    t_enqa: Option<&[T]>,
    kmfl_sfc: &[T],
    t_en: &[T],
    q_en: &[T],
    q_sen: &[T],
    geom: &[T],
    ldland: &[bool],
    ldmixs: bool,
    ldtdkmf: bool,
    kindex: Option<usize>,
    njkt: Option<NjktLevels>,
    ldphylin: bool,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    conv_constants: Option<&ConvectionConstants>,
) -> Result<ConvectiveBaseBatch<T>> {
    verify_nlev_min("diagnose_convective_base_batch_with_constants", nlev, 3)?;
    let n_full = nlev * ncol;
    let mut out = ConvectiveBaseBatch {
        t_u: vec![T::ZERO; n_full],
        q_u: vec![T::ZERO; n_full],
        l_u: vec![T::ZERO; n_full],
        wu2_h: vec![T::ZERO; n_full],
        w_ubase: vec![T::ZERO; ncol],
        klab: vec![0_u8; n_full],
        ldcum: vec![false; ncol],
        ldsc: vec![false; ncol],
        kcbot: vec![NO_LEVEL_U32; ncol],
        kbotsc: vec![NO_LEVEL_U32; ncol],
        kctop: vec![NO_LEVEL_U32; ncol],
        kdpl: vec![(nlev - 1) as u32; ncol],
        cape: vec![T::ZERO; ncol],
    };
    diagnose_convective_base_batch_into_ref(
        T::as_float_slice(t_enh),
        T::as_float_slice(q_enh),
        T::as_float_slice(geom_h),
        T::as_float_slice(p_h),
        T::as_float_slice(q_hfl_sfc),
        T::as_float_slice(ahfs_sfc),
        t_enqa.map(T::as_float_slice),
        T::as_float_slice(kmfl_sfc),
        T::as_float_slice(t_en),
        T::as_float_slice(q_en),
        T::as_float_slice(q_sen),
        T::as_float_slice(geom),
        ldland,
        ldmixs,
        ldtdkmf,
        kindex,
        njkt,
        ldphylin,
        nlev,
        ncol,
        constants,
        conv_constants,
        T::as_float_slice_mut(&mut out.t_u),
        T::as_float_slice_mut(&mut out.q_u),
        T::as_float_slice_mut(&mut out.l_u),
        T::as_float_slice_mut(&mut out.wu2_h),
        T::as_float_slice_mut(&mut out.w_ubase),
        &mut out.klab,
        &mut out.ldcum,
        &mut out.ldsc,
        &mut out.kcbot,
        &mut out.kbotsc,
        &mut out.kctop,
        &mut out.kdpl,
        T::as_float_slice_mut(&mut out.cape),
    )?;
    Ok(out)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn diagnose_convective_base_batch_into_ref(
    t_enh: FloatSliceRef<'_>,
    q_enh: FloatSliceRef<'_>,
    geom_h: FloatSliceRef<'_>,
    p_h: FloatSliceRef<'_>,
    q_hfl_sfc: FloatSliceRef<'_>,
    ahfs_sfc: FloatSliceRef<'_>,
    t_enqa: Option<FloatSliceRef<'_>>,
    kmfl_sfc: FloatSliceRef<'_>,
    t_en: FloatSliceRef<'_>,
    q_en: FloatSliceRef<'_>,
    q_sen: FloatSliceRef<'_>,
    geom: FloatSliceRef<'_>,
    ldland: &[bool],
    ldmixs: bool,
    ldtdkmf: bool,
    kindex: Option<usize>,
    njkt: Option<NjktLevels>,
    ldphylin: bool,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    conv_constants: Option<&ConvectionConstants>,
    out_t_u: FloatSliceMut<'_>,
    out_q_u: FloatSliceMut<'_>,
    out_l_u: FloatSliceMut<'_>,
    out_wu2_h: FloatSliceMut<'_>,
    out_w_ubase: FloatSliceMut<'_>,
    out_klab: &mut [u8],
    out_ldcum: &mut [bool],
    out_ldsc: &mut [bool],
    out_kcbot: &mut [u32],
    out_kbotsc: &mut [u32],
    out_kctop: &mut [u32],
    out_kdpl: &mut [u32],
    out_cape: FloatSliceMut<'_>,
) -> Result<()> {
    let n_full = nlev * ncol;
    let n_half = (nlev + 1) * ncol;
    verify_all_ref_lens(
        &[
            ("t_enh", t_enh),
            ("q_enh", q_enh),
            ("t_en", t_en),
            ("q_en", q_en),
            ("q_sen", q_sen),
            ("geom", geom),
        ],
        n_full,
    )?;
    verify_all_ref_lens(&[("geom_h", geom_h), ("p_h", p_h)], n_half)?;
    verify_all_ref_lens(
        &[
            ("q_hfl_sfc", q_hfl_sfc),
            ("ahfs_sfc", ahfs_sfc),
            ("kmfl_sfc", kmfl_sfc),
        ],
        ncol,
    )?;
    verify_len("ldland", ldland, ncol)?;
    if let Some(qa) = t_enqa {
        verify_ref_len("t_enqa", qa, n_full)?;
    }
    validate_top_down_field_ref(
        "diagnose_convective_base_batch_with_constants",
        "p_h",
        p_h,
        nlev + 1,
        ncol,
        VerticalOrder::HalfLevelPressure,
    )?;
    validate_top_down_field_ref(
        "diagnose_convective_base_batch_with_constants",
        "geom",
        geom,
        nlev,
        ncol,
        VerticalOrder::Geopotential,
    )?;
    validate_top_down_field_ref(
        "diagnose_convective_base_batch_with_constants",
        "geom_h",
        geom_h,
        nlev + 1,
        ncol,
        VerticalOrder::Geopotential,
    )?;

    if ncol == 0 {
        return Ok(());
    }

    struct CubasenTile<'a> {
        t_u: FloatColTileMut<'a>,
        q_u: FloatColTileMut<'a>,
        l_u: FloatColTileMut<'a>,
        wu2_h: FloatColTileMut<'a>,
        klab: ColTileMut<'a, u8>,
        w_ubase: FloatSliceMut<'a>,
        ldcum: &'a mut [bool],
        ldsc: &'a mut [bool],
        kcbot: &'a mut [u32],
        kbotsc: &'a mut [u32],
        kctop: &'a mut [u32],
        kdpl: &'a mut [u32],
        cape: FloatSliceMut<'a>,
    }

    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
    let mut it_tu = split_float_col_tiles(out_t_u, nlev, ncol, tile_cols)?.into_iter();
    let mut it_qu = split_float_col_tiles(out_q_u, nlev, ncol, tile_cols)?.into_iter();
    let mut it_lu = split_float_col_tiles(out_l_u, nlev, ncol, tile_cols)?.into_iter();
    let mut it_wu2h = split_float_col_tiles(out_wu2_h, nlev, ncol, tile_cols)?.into_iter();
    let mut it_klab = split_col_tiles(out_klab, nlev, ncol, tile_cols)?.into_iter();
    let mut it_wub = out_w_ubase.split_chunks_mut(tile_cols).into_iter();
    let mut it_ldcum = out_ldcum.chunks_mut(tile_cols);
    let mut it_ldsc = out_ldsc.chunks_mut(tile_cols);
    let mut it_kcbot = out_kcbot.chunks_mut(tile_cols);
    let mut it_kbotsc = out_kbotsc.chunks_mut(tile_cols);
    let mut it_kctop = out_kctop.chunks_mut(tile_cols);
    let mut it_kdpl = out_kdpl.chunks_mut(tile_cols);
    let mut it_cape = out_cape.split_chunks_mut(tile_cols).into_iter();

    let mut tiles = Vec::with_capacity(ncol.div_ceil(tile_cols));
    while let (
        Some(t_u),
        Some(q_u),
        Some(l_u),
        Some(wu2_h),
        Some(klab),
        Some(w_ubase),
        Some(ldcum),
        Some(ldsc),
        Some(kcbot),
        Some(kbotsc),
        Some(kctop),
        Some(kdpl),
        Some(cape),
    ) = (
        it_tu.next(),
        it_qu.next(),
        it_lu.next(),
        it_wu2h.next(),
        it_klab.next(),
        it_wub.next(),
        it_ldcum.next(),
        it_ldsc.next(),
        it_kcbot.next(),
        it_kbotsc.next(),
        it_kctop.next(),
        it_kdpl.next(),
        it_cape.next(),
    ) {
        tiles.push(CubasenTile {
            t_u,
            q_u,
            l_u,
            wu2_h,
            klab,
            w_ubase,
            ldcum,
            ldsc,
            kcbot,
            kbotsc,
            kctop,
            kdpl,
            cape,
        });
    }

    dispatch_conv!(constants, conv_constants, |tc, cc| {
        let run_tile = |sc: &mut CubasenScratch, mut tile: CubasenTile<'_>| {
            let j0 = tile.t_u.col_start();
            let width = tile.t_u.width();
            for lj in 0..width {
                let j = j0 + lj;
                let njkt_col = njkt
                    .unwrap_or_else(|| njkt_from_half_pressure_ref(p_h, nlev, ncol, j))
                    .clamp_for_nlev(nlev);
                let kidx = kindex.unwrap_or(njkt_col.njkt1).min(nlev - 1);
                for k in 0..nlev {
                    let idx = k * ncol + j;
                    sc.t_enh[k] = t_enh.get_f64(idx);
                    sc.q_enh[k] = q_enh.get_f64(idx);
                    sc.q_sen[k] = q_sen.get_f64(idx);
                }
                let s = cubasen_col(
                    geom_h,
                    p_h,
                    q_hfl_sfc.get_f64(j),
                    ahfs_sfc.get_f64(j),
                    t_enqa,
                    kmfl_sfc.get_f64(j),
                    t_en,
                    q_en,
                    None,
                    geom,
                    ldland[j],
                    ldmixs,
                    ldtdkmf,
                    kidx,
                    njkt_col,
                    ldphylin,
                    nlev,
                    ncol,
                    j,
                    tc,
                    cc,
                    sc,
                );
                tile.t_u.write_col_f64(lj, &sc.t_u);
                tile.q_u.write_col_f64(lj, &sc.q_u);
                tile.l_u.write_col_f64(lj, &sc.l_u);
                tile.wu2_h.write_col_f64(lj, &sc.wu2_h);
                tile.klab.write_col(lj, &sc.klab);
                tile.w_ubase.set_f64(lj, s.w_ubase);
                tile.ldcum[lj] = s.ldcum;
                tile.ldsc[lj] = s.ldsc;
                tile.kcbot[lj] = s.kcbot;
                tile.kbotsc[lj] = s.kbotsc;
                tile.kctop[lj] = s.kctop;
                tile.kdpl[lj] = s.kdpl;
                tile.cape.set_f64(lj, s.cape);
            }
        };
        if par {
            let scratch_pool = fullpos_core::streaming::ScratchPool::for_active_threads();
            tiles.into_par_iter().for_each_init(
                || scratch_pool.checkout(|| CubasenScratch::new(nlev)),
                |sc, tile| run_tile(sc, tile),
            );
        } else {
            let mut sc = CubasenScratch::new(nlev);
            tiles.into_iter().for_each(|tile| run_tile(&mut sc, tile));
        }
        Ok(())
    })
}

/// Diagnose convective cloud base and plume trigger (`CUBASEN`) using default constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_convective_base_batch<T: FullposFloat>(
    t_enh: &[T],
    q_enh: &[T],
    geom_h: &[T],
    p_h: &[T],
    q_hfl_sfc: &[T],
    ahfs_sfc: &[T],
    t_enqa: Option<&[T]>,
    kmfl_sfc: &[T],
    t_en: &[T],
    q_en: &[T],
    q_sen: &[T],
    geom: &[T],
    ldland: &[bool],
    ldmixs: bool,
    ldtdkmf: bool,
    kindex: Option<usize>,
    njkt: Option<NjktLevels>,
    ldphylin: bool,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
) -> Result<ConvectiveBaseBatch<T>> {
    diagnose_convective_base_batch_with_constants(
        t_enh, q_enh, geom_h, p_h, q_hfl_sfc, ahfs_sfc, t_enqa, kmfl_sfc, t_en, q_en, q_sen, geom,
        ldland, ldmixs, ldtdkmf, kindex, njkt, ldphylin, nlev, ncol, constants, None,
    )
}

// ---------------------------------------------------------------------------
// 3. OpenIFS CY49R1 `VDFHGHTN` EDMF PBL height, regime type, and dry mass flux
// ---------------------------------------------------------------------------

/// Batch output for OpenIFS CY49R1 `VDFHGHTN` EDMF boundary-layer diagnostics.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct EdmfPblBatch<T> {
    /// PBL regime `KPBLTYPE` (`0` stable, `1` dry convective, `2` Sc cloudy, `3` Cu below conv), `(ncol,)`.
    pub kpbltype: Vec<u8>,
    /// Boundary-layer inversion height `PZINV` \[m\], `(ncol,)`.
    pub zinv: Vec<T>,
    /// PBL cloud base height `PZCLDBASE` \[m\] (`-100.0` when absent), `(ncol,)`.
    pub zcldbase: Vec<T>,
    /// 0-based PBL cloud base level `KCLDBASE` (`NO_LEVEL_U32` when absent), `(ncol,)`.
    pub kcldbase: Vec<u32>,
    /// 0-based PBL cloud top level `KCLDTOP` (`NO_LEVEL_U32` when absent), `(ncol,)`.
    pub kcldtop: Vec<u32>,
    /// 0-based inversion height level `KINV`, `(ncol,)`.
    pub kinv: Vec<u32>,
    /// Dry EDMF mass flux `PMFLX` [kg m-2 s-1], shape `(nlev + 1, ncol)`.
    pub mflx: Vec<T>,
    /// Surface virtual buoyancy flux `PKHVFL` [K m s-1], `(ncol,)`.
    pub khvfl: Vec<T>,
    /// Inversion strength parameter `PEIS` \[K\], `(ncol,)`.
    pub eis: Vec<T>,
    /// Updraft generalized liquid static energy on half levels `PSLGUH` [J kg-1], shape `(nlev + 1, ncol)`.
    pub slg_uh: Vec<T>,
    /// Updraft specific total water on half levels `PQTUH` [kg kg-1], shape `(nlev + 1, ncol)`.
    pub qt_uh: Vec<T>,
}

struct VdfColScratch {
    q_sat: Vec<f64>,
    pri: Vec<f64>,
    cubasen: CubasenScratch,
}

impl VdfColScratch {
    fn new(nlev: usize) -> Self {
        Self {
            q_sat: vec![0.0; nlev],
            pri: vec![0.0; nlev],
            cubasen: CubasenScratch::new(nlev),
        }
    }
}

/// Diagnose OpenIFS CY49R1 `VDFHGHTN` EDMF PBL type, inversion height, cloud levels,
/// and dry convective mass flux across `(nlev, ncol)` columns.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
pub fn diagnose_edmf_pbl_batch_with_constants<T: FullposFloat>(
    t: &[T],
    q: &[T],
    u: &[T],
    v: &[T],
    p: &[T],
    p_h: &[T],
    geom: &[T],
    geom_h: &[T],
    pblh: &[T],
    kmfl: &[T],
    khfl: &[T],
    kqfl: &[T],
    slgsm1: Option<&[T]>,
    qe: Option<&[T]>,
    ldland: &[bool],
    ptmst: f64,
    use_eis: bool,
    ldphylin: bool,
    njkt: Option<NjktLevels>,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    conv_constants: Option<&ConvectionConstants>,
) -> Result<EdmfPblBatch<T>> {
    verify_nlev_min("diagnose_edmf_pbl_batch_with_constants", nlev, 3)?;
    let n_half = (nlev + 1) * ncol;
    let mut out = EdmfPblBatch {
        kpbltype: vec![0_u8; ncol],
        zinv: vec![T::ZERO; ncol],
        zcldbase: vec![T::from_f64(-100.0); ncol],
        kcldbase: vec![NO_LEVEL_U32; ncol],
        kcldtop: vec![NO_LEVEL_U32; ncol],
        kinv: vec![(nlev - 1) as u32; ncol],
        mflx: vec![T::ZERO; n_half],
        khvfl: vec![T::ZERO; ncol],
        eis: vec![T::from_f64(-999.0); ncol],
        slg_uh: vec![T::ZERO; n_half],
        qt_uh: vec![T::ZERO; n_half],
    };
    diagnose_edmf_pbl_batch_into_ref(
        T::as_float_slice(t),
        T::as_float_slice(q),
        T::as_float_slice(u),
        T::as_float_slice(v),
        T::as_float_slice(p),
        T::as_float_slice(p_h),
        T::as_float_slice(geom),
        T::as_float_slice(geom_h),
        T::as_float_slice(pblh),
        T::as_float_slice(kmfl),
        T::as_float_slice(khfl),
        T::as_float_slice(kqfl),
        slgsm1.map(T::as_float_slice),
        qe.map(T::as_float_slice),
        ldland,
        ptmst,
        use_eis,
        ldphylin,
        njkt,
        nlev,
        ncol,
        constants,
        conv_constants,
        &mut out.kpbltype,
        T::as_float_slice_mut(&mut out.zinv),
        T::as_float_slice_mut(&mut out.zcldbase),
        &mut out.kcldbase,
        &mut out.kcldtop,
        &mut out.kinv,
        T::as_float_slice_mut(&mut out.mflx),
        T::as_float_slice_mut(&mut out.khvfl),
        T::as_float_slice_mut(&mut out.eis),
        T::as_float_slice_mut(&mut out.slg_uh),
        T::as_float_slice_mut(&mut out.qt_uh),
    )?;
    Ok(out)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn diagnose_edmf_pbl_batch_into_ref(
    t: FloatSliceRef<'_>,
    q: FloatSliceRef<'_>,
    u: FloatSliceRef<'_>,
    v: FloatSliceRef<'_>,
    p: FloatSliceRef<'_>,
    p_h: FloatSliceRef<'_>,
    geom: FloatSliceRef<'_>,
    geom_h: FloatSliceRef<'_>,
    pblh: FloatSliceRef<'_>,
    kmfl: FloatSliceRef<'_>,
    khfl: FloatSliceRef<'_>,
    kqfl: FloatSliceRef<'_>,
    slgsm1: Option<FloatSliceRef<'_>>,
    qe: Option<FloatSliceRef<'_>>,
    ldland: &[bool],
    ptmst: f64,
    use_eis: bool,
    ldphylin: bool,
    njkt: Option<NjktLevels>,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    conv_constants: Option<&ConvectionConstants>,
    out_kpbltype: &mut [u8],
    out_zinv: FloatSliceMut<'_>,
    out_zcldbase: FloatSliceMut<'_>,
    out_kcldbase: &mut [u32],
    out_kcldtop: &mut [u32],
    out_kinv: &mut [u32],
    out_mflx: FloatSliceMut<'_>,
    out_khvfl: FloatSliceMut<'_>,
    out_eis: FloatSliceMut<'_>,
    out_slg_uh: FloatSliceMut<'_>,
    out_qt_uh: FloatSliceMut<'_>,
) -> Result<()> {
    if !ptmst.is_finite() || ptmst <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "diagnose_edmf_pbl_batch_with_constants requires ptmst > 0, got {ptmst}"
        )));
    }
    if !use_eis && slgsm1.is_none() {
        return Err(FullposError::InvalidArgument(
            "diagnose_edmf_pbl_batch_with_constants requires slgsm1 when use_eis is false"
                .to_string(),
        ));
    }
    let n_full = nlev * ncol;
    let n_half = (nlev + 1) * ncol;
    verify_all_ref_lens(
        &[
            ("t", t),
            ("q", q),
            ("u", u),
            ("v", v),
            ("p", p),
            ("geom", geom),
        ],
        n_full,
    )?;
    verify_all_ref_lens(&[("p_h", p_h), ("geom_h", geom_h)], n_half)?;
    verify_all_ref_lens(
        &[
            ("pblh", pblh),
            ("kmfl", kmfl),
            ("khfl", khfl),
            ("kqfl", kqfl),
        ],
        ncol,
    )?;
    verify_len("ldland", ldland, ncol)?;
    if let Some(s) = slgsm1 {
        verify_ref_len("slgsm1", s, n_full)?;
    }
    if let Some(q_adv) = qe {
        verify_ref_len("qe", q_adv, n_full)?;
    }
    validate_top_down_field_ref(
        "diagnose_edmf_pbl_batch_with_constants",
        "p",
        p,
        nlev,
        ncol,
        VerticalOrder::Pressure,
    )?;
    validate_top_down_field_ref(
        "diagnose_edmf_pbl_batch_with_constants",
        "p_h",
        p_h,
        nlev + 1,
        ncol,
        VerticalOrder::HalfLevelPressure,
    )?;
    validate_top_down_field_ref(
        "diagnose_edmf_pbl_batch_with_constants",
        "geom",
        geom,
        nlev,
        ncol,
        VerticalOrder::Geopotential,
    )?;
    validate_top_down_field_ref(
        "diagnose_edmf_pbl_batch_with_constants",
        "geom_h",
        geom_h,
        nlev + 1,
        ncol,
        VerticalOrder::Geopotential,
    )?;

    if ncol == 0 {
        return Ok(());
    }

    struct EdmfPblTile<'a> {
        kpbltype: &'a mut [u8],
        zinv: FloatSliceMut<'a>,
        zcldbase: FloatSliceMut<'a>,
        kcldbase: &'a mut [u32],
        kcldtop: &'a mut [u32],
        kinv: &'a mut [u32],
        mflx: FloatColTileMut<'a>,
        khvfl: FloatSliceMut<'a>,
        eis: FloatSliceMut<'a>,
        slg_uh: FloatColTileMut<'a>,
        qt_uh: FloatColTileMut<'a>,
    }

    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
    let mut it_type = out_kpbltype.chunks_mut(tile_cols);
    let mut it_zinv = out_zinv.split_chunks_mut(tile_cols).into_iter();
    let mut it_zcb = out_zcldbase.split_chunks_mut(tile_cols).into_iter();
    let mut it_kcb = out_kcldbase.chunks_mut(tile_cols);
    let mut it_kct = out_kcldtop.chunks_mut(tile_cols);
    let mut it_kinv = out_kinv.chunks_mut(tile_cols);
    let mut it_mflx = split_float_col_tiles(out_mflx, nlev + 1, ncol, tile_cols)?.into_iter();
    let mut it_khvfl = out_khvfl.split_chunks_mut(tile_cols).into_iter();
    let mut it_eis = out_eis.split_chunks_mut(tile_cols).into_iter();
    let mut it_slg = split_float_col_tiles(out_slg_uh, nlev + 1, ncol, tile_cols)?.into_iter();
    let mut it_qt = split_float_col_tiles(out_qt_uh, nlev + 1, ncol, tile_cols)?.into_iter();

    let mut tiles = Vec::with_capacity(ncol.div_ceil(tile_cols));
    while let (
        Some(kpbltype),
        Some(zinv),
        Some(zcldbase),
        Some(kcldbase),
        Some(kcldtop),
        Some(kinv),
        Some(mflx),
        Some(khvfl),
        Some(eis),
        Some(slg_uh),
        Some(qt_uh),
    ) = (
        it_type.next(),
        it_zinv.next(),
        it_zcb.next(),
        it_kcb.next(),
        it_kct.next(),
        it_kinv.next(),
        it_mflx.next(),
        it_khvfl.next(),
        it_eis.next(),
        it_slg.next(),
        it_qt.next(),
    ) {
        tiles.push(EdmfPblTile {
            kpbltype,
            zinv,
            zcldbase,
            kcldbase,
            kcldtop,
            kinv,
            mflx,
            khvfl,
            eis,
            slg_uh,
            qt_uh,
        });
    }

    dispatch_conv!(constants, conv_constants, |tc, cc| {
        let g = tc.g();
        let inv_g = 1.0 / g;
        let cpd = tc.cp_dry();
        let inv_cpd = 1.0 / cpd;
        let rd = tc.rd();
        let retv = tc.retv();
        let rticecu_off = cc.rticecu_offset();
        let inv_rticecu = cc.inv_rticecu_span();
        let repdu2 = cc.vdf_repdu2();
        let ri_cap = cc.vdf_ri_cap();
        let eis_thresh = cc.vdf_eis_sc_threshold_k();
        let rdepths = cc.rdepths();
        let zcm = cc.vdf_cm();
        let edmf_exp = cc.edmf_dry_mflx_exp();
        let zcons10 = cc.rmfcfl() / (g * ptmst);

        let run_tile = |sc: &mut VdfColScratch, mut tile: EdmfPblTile<'_>| {
            let j0 = tile.mflx.col_start();
            let width = tile.mflx.width();
            for lj in 0..width {
                let j = j0 + lj;
                let njkt_col = njkt
                    .unwrap_or_else(|| njkt_from_strided_ref(p, nlev, ncol, j))
                    .clamp_for_nlev(nlev);
                let njkt2 = njkt_col.njkt2;
                let njkt3 = njkt_col.njkt3;
                let njkt4 = njkt_col.njkt4;
                let njkt5 = njkt_col.njkt5;
                let njkt6 = njkt_col.njkt6;

                // 1. Saturation qsat (KFLAG=1) and layer-to-layer Richardson PRI
                for k in 0..nlev {
                    let idx = k * ncol + j;
                    sc.q_sat[k] = if k >= njkt2 {
                        satur_conv_with_tc(
                            p.get_f64(idx),
                            t.get_f64(idx),
                            SaturFlag::Convection,
                            ldphylin,
                            rticecu_off,
                            inv_rticecu,
                            tc,
                        )
                    } else {
                        q.get_f64(idx)
                    };
                    sc.pri[k] = 0.0;
                }
                for k in 0..(nlev - 1) {
                    let i0 = k * ncol + j;
                    let i1 = (k + 1) * ncol + j;
                    let g0 = geom.get_f64(i0);
                    let g1 = geom.get_f64(i1);
                    let q0 = q.get_f64(i0);
                    let q1 = q.get_f64(i1);
                    let t0 = t.get_f64(i0);
                    let t1 = t.get_f64(i1);
                    let cptgz0 = g0 + t0 * tc.cp_moist(q0);
                    let cptgz1 = g1 + t1 * tc.cp_moist(q1);
                    let du = u.get_f64(i0) - u.get_f64(i1);
                    let dv = v.get_f64(i0) - v.get_f64(i1);
                    let zdu2 = clamp_min_nan(du * du + dv * dv, repdu2);
                    let zdroro =
                        2.0 * (cptgz0 - cptgz1) / (cptgz0 + cptgz1 - g0 - g1) + retv * (q0 - q1);
                    sc.pri[k] = (g0 - g1) * zdroro / zdu2;
                }

                // 2. Half-level initialization via CUININ
                cuinin_col_ref(
                    t,
                    q,
                    ColLevels(&sc.q_sat),
                    geom,
                    geom_h,
                    p_h,
                    nlev,
                    ncol,
                    j,
                    njkt2,
                    ldphylin,
                    tc,
                    cc,
                    &mut sc.cubasen.t_enh,
                    &mut sc.cubasen.q_enh,
                    &mut sc.cubasen.q_senh,
                );

                // 3. Surface flux scaling and CUBASEN (LDMIXS=.TRUE., KINDEX=nlev-1, LDTDKMF=.FALSE.)
                let bot = (nlev - 1) * ncol + j;
                let t_bot = t.get_f64(bot);
                let q_bot = q.get_f64(bot);
                let ph_sfc = p_h.get_f64(nlev * ncol + j);
                let zrho_sfc = ph_sfc / (rd * t_bot * (1.0 + retv * q_bot));
                let kh_j = khfl.get_f64(j);
                let kq_j = kqfl.get_f64(j);
                let ahfs_j = kh_j * cpd * zrho_sfc;
                let qhfl_j = kq_j * zrho_sfc;

                let base = cubasen_col(
                    geom_h,
                    p_h,
                    qhfl_j,
                    ahfs_j,
                    qe,
                    kmfl.get_f64(j),
                    t,
                    q,
                    Some(&sc.q_sat),
                    geom,
                    ldland[j],
                    true,
                    false,
                    nlev - 1,
                    njkt_col,
                    ldphylin,
                    nlev,
                    ncol,
                    j,
                    tc,
                    cc,
                    &mut sc.cubasen,
                );

                // 4. Conserved updraft quantities PSLGUH / PQTUH
                for k in 0..nlev {
                    let idx = k * ncol + j;
                    let tu_k = sc.cubasen.t_u[k];
                    let qu_k = sc.cubasen.q_u[k];
                    let lu_k = sc.cubasen.l_u[k];
                    let zcpm = tc.cp_moist(qu_k);
                    let slg = zcpm * tu_k + geom_h.get_f64(idx) - foelh_with_tc(tu_k, tc) * lu_k;
                    let qt = qu_k + lu_k;
                    tile.slg_uh.set_local_f64(k, lj, slg);
                    tile.qt_uh.set_local_f64(k, lj, qt);
                    tile.mflx.set_local_f64(k, lj, 0.0);
                    if k == nlev - 1 {
                        tile.slg_uh.set_local_f64(nlev, lj, slg);
                        tile.qt_uh.set_local_f64(nlev, lj, qt);
                        tile.mflx.set_local_f64(nlev, lj, 0.0);
                    }
                }

                // 5. Buoyancy flux, EIS, inversion height, and KPBLTYPE
                let pkhvfl = kh_j + retv * t_bot * kq_j;
                let pkhvfl_nan = !pkhvfl.is_finite();
                let llconv = !pkhvfl_nan && pkhvfl < 0.0;
                let eis_val = if use_eis {
                    let u_idx = njkt6 * ncol + j;
                    let m_idx = njkt4 * ncol + j;
                    let (e, _, _, _, _) = eval_eis_point(
                        t_bot,
                        q_bot,
                        p.get_f64(bot),
                        t.get_f64(u_idx),
                        p.get_f64(u_idx),
                        geom.get_f64(u_idx),
                        p.get_f64(m_idx),
                        Some(pblh.get_f64(j)),
                        tc,
                        DefaultPbl,
                        None,
                    );
                    e
                } else if let Some(slg) = slgsm1 {
                    let s6 = slg.get_f64(njkt6 * ncol + j);
                    let s3 = slg.get_f64(njkt3 * ncol + j);
                    let sb = slg.get_f64(bot);
                    max_nan(s6 - s3, s3 - sb) * inv_cpd
                } else {
                    -999.0
                };

                let mut iinv = nlev - 1;
                let mut nan_iinv = false;
                for k in (1..nlev).rev() {
                    if llconv {
                        if sc.cubasen.wu2_h[k].is_nan()
                            || (sc.cubasen.wu2_h[k] > 0.0 && sc.pri[k].is_nan())
                        {
                            nan_iinv = true;
                        }
                        if sc.cubasen.wu2_h[k] > 0.0 && sc.pri[k] < ri_cap {
                            iinv = k;
                        }
                    }
                }

                let mut pzinv = if pkhvfl_nan { f64::NAN } else { 0.0 };
                let mut zinv_lim = if pkhvfl_nan { f64::NAN } else { 0.0 };
                let mut pzcldbase = if pkhvfl_nan { f64::NAN } else { -100.0 };
                let mut kpbltype = 0_u8;
                let mut nan_mflx = pkhvfl_nan;
                if llconv {
                    pzinv = if nan_iinv {
                        f64::NAN
                    } else {
                        geom_h.get_f64(iinv * ncol + j) * inv_g
                    };
                    zinv_lim = pzinv;
                    kpbltype = if nan_iinv { 0 } else { 1 };
                    if base.kcbot != NO_LEVEL_U32 {
                        let ikb = base.kcbot as usize;
                        let ikt = if base.kcbot == base.kctop || base.kctop == NO_LEVEL_U32 {
                            ikb
                        } else {
                            (base.kctop as usize + 1).min(nlev - 1)
                        };
                        let dp_cld = p_h.get_f64(ikb * ncol + j) - p_h.get_f64(ikt * ncol + j);
                        if !eis_val.is_finite() || !dp_cld.is_finite() {
                            kpbltype = 0;
                            pzinv = f64::NAN;
                            zinv_lim = f64::NAN;
                            pzcldbase = f64::NAN;
                            nan_mflx = true;
                        } else {
                            kpbltype = 3;
                            pzcldbase = geom_h.get_f64(ikb * ncol + j) * inv_g;
                            zinv_lim = pzcldbase;
                            if eis_val > eis_thresh && dp_cld <= rdepths {
                                kpbltype = 2;
                                iinv = ikt;
                                pzinv = geom_h.get_f64(iinv * ncol + j) * inv_g;
                            }
                        }
                    }
                    let zmax_inv = geom_h.get_f64(njkt5 * ncol + j) * inv_g;
                    pzinv = min_nan(pzinv, zmax_inv);
                    zinv_lim = min_nan(zinv_lim, zmax_inv);
                }
                let kinv_val = if pkhvfl_nan || !pzinv.is_finite() {
                    NO_LEVEL_U32
                } else {
                    njkt5.max(iinv) as u32
                };

                // 6. Dry EDMF mass flux profile (KPBLTYPE <= 1)
                let zz = geom_h.get_f64(bot) * inv_g;
                if nan_mflx || !zinv_lim.is_finite() || (kpbltype <= 1 && zz.is_nan()) {
                    for k in 0..=nlev {
                        tile.mflx.set_local_f64(k, lj, f64::NAN);
                    }
                } else if zinv_lim > zz && kpbltype <= 1 {
                    let p_bot = p.get_f64(bot);
                    let p_above = p.get_f64((nlev - 2) * ncol + j);
                    let zrho = p_bot / (rd * t_bot * (1.0 + retv * q_bot));
                    let w3 =
                        (cc.cubasen_buoy_scale() * RKAP * clamp_min_nan(-pkhvfl, 0.0) * g * zz
                            / t_bot)
                            .powf(0.33333_f64);
                    let mflx_bot = min_nan(
                        zcm * cc.cubasen_wstar_scale() * w3 * (1.0 - zz / zinv_lim).sqrt() * zrho,
                        (p_bot - p_above) * zcons10,
                    );
                    tile.mflx.set_local_f64(nlev - 1, lj, mflx_bot);
                    for k in (1..=(nlev - 2)).rev() {
                        let idx = k * ncol + j;
                        let gh_k = geom_h.get_f64(idx);
                        let z_k = gh_k * inv_g;
                        if z_k.is_nan() {
                            tile.mflx.set_local_f64(k, lj, f64::NAN);
                        } else if z_k < zinv_lim {
                            let zmfmax = (p.get_f64(idx) - p.get_f64((k - 1) * ncol + j)) * zcons10;
                            let ratio = gh_k / geom_h.get_f64(bot);
                            let frac = 1.0 - z_k / zinv_lim;
                            // Default `0.5` follows IFS Eq. 3.38 and the upstream OpenIFS CY50R1
                            // bugfix; `2.0` preserves legacy OpenIFS CY49R1/CY50R1 (`19586bc`)
                            // Fortran bug compatibility.
                            let shape = if edmf_exp == 0.5 {
                                frac.sqrt()
                            } else if edmf_exp == 2.0 {
                                frac * frac
                            } else {
                                frac.powf(edmf_exp)
                            };
                            let m_k = min_nan(mflx_bot * ratio * shape, zmfmax);
                            tile.mflx.set_local_f64(k, lj, m_k);
                        }
                    }
                }

                tile.kpbltype[lj] = kpbltype;
                tile.zinv.set_f64(lj, pzinv);
                tile.zcldbase.set_f64(lj, pzcldbase);
                tile.kcldbase[lj] = base.kcbot;
                tile.kcldtop[lj] = base.kctop;
                tile.kinv[lj] = kinv_val;
                tile.khvfl.set_f64(lj, pkhvfl);
                tile.eis.set_f64(lj, eis_val);
            }
        };
        if par {
            let scratch_pool = fullpos_core::streaming::ScratchPool::for_active_threads();
            tiles.into_par_iter().for_each_init(
                || scratch_pool.checkout(|| VdfColScratch::new(nlev)),
                |sc, tile| run_tile(sc, tile),
            );
        } else {
            let mut sc = VdfColScratch::new(nlev);
            tiles.into_iter().for_each(|tile| run_tile(&mut sc, tile));
        }
        Ok(())
    })
}

/// Diagnose OpenIFS CY49R1 `VDFHGHTN` EDMF PBL diagnostics using default constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_edmf_pbl_batch<T: FullposFloat>(
    t: &[T],
    q: &[T],
    u: &[T],
    v: &[T],
    p: &[T],
    p_h: &[T],
    geom: &[T],
    geom_h: &[T],
    pblh: &[T],
    kmfl: &[T],
    khfl: &[T],
    kqfl: &[T],
    slgsm1: Option<&[T]>,
    qe: Option<&[T]>,
    ldland: &[bool],
    ptmst: f64,
    use_eis: bool,
    ldphylin: bool,
    njkt: Option<NjktLevels>,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
) -> Result<EdmfPblBatch<T>> {
    diagnose_edmf_pbl_batch_with_constants(
        t, q, u, v, p, p_h, geom, geom_h, pblh, kmfl, khfl, kqfl, slgsm1, qe, ldland, ptmst,
        use_eis, ldphylin, njkt, nlev, ncol, constants, None,
    )
}
