//! ECMWF OpenIFS CY49R1 convective updraft plume ascent (`CUASCN`),
//! entrainment/detrainment (`CUENTR`), midlevel initiation (`CUBASMCN`),
//! and convective cloud radiation diagnostics (`CUCCDIA`).

use fullpos_core::fast_math::fast_exp_f64;
use fullpos_core::thermo_constants::ThermodynamicConstants;
use fullpos_core::{
    clamp_max_nan, clamp_min_nan, clamp_nan, gather_level_major_tile,
    gather_level_major_tile_ref_f64, max_nan, min_nan, split_col_tiles, split_float_col_tiles,
    ColTileMut, FloatColTileMut, FloatSliceMut, FloatSliceRef, FullposError, FullposFloat, Result,
};
use rayon::prelude::*;

use super::{
    adaptive_tile_plan, compute_njkt_from_pressure, dispatch_conv, resolved_rlptrc_with,
    verify_all_lens, verify_all_ref_lens, verify_len, verify_nlev_min, ConvectionConstSource,
    ConvectionConstants, NO_LEVEL_U32,
};
use crate::execution::{validate_top_down_field_ref, VerticalOrder};
use crate::moist_thermo::{cuadjtq_conv_point, foealfcu_with_span, CuadjtqMode, MoistThermoSource};

// ---------------------------------------------------------------------------
// 1. OpenIFS CY49R1 `CUASCN` + `CUENTR` + `CUBASMCN`
// ---------------------------------------------------------------------------

/// Batch output for OpenIFS CY49R1 `CUASCN` convective updraft ascent diagnostics.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ConvectiveAscentBatch<T> {
    /// Updraft temperature `PTU` \[K\], shape `(nlev, ncol)`.
    pub t_u: Vec<T>,
    /// Updraft specific humidity `PQU` [kg kg-1], shape `(nlev, ncol)`.
    pub q_u: Vec<T>,
    /// Updraft cloud condensate `PLU` [kg kg-1], shape `(nlev, ncol)`.
    pub l_u: Vec<T>,
    /// Updraft rain/snow water content `PLRAIN` [kg kg-1], shape `(nlev, ncol)`.
    pub l_rain: Vec<T>,
    /// Updraft mass flux `PMFU` [kg m-2 s-1], shape `(nlev, ncol)`.
    pub mfu: Vec<T>,
    /// Updraft dry static energy flux `PMFUS` [J m-2 s-1], shape `(nlev, ncol)`.
    pub mfu_s: Vec<T>,
    /// Updraft moisture flux `PMFUQ` [kg m-2 s-1], shape `(nlev, ncol)`.
    pub mfu_q: Vec<T>,
    /// Updraft liquid/ice flux `PMFUL` [kg m-2 s-1], shape `(nlev, ncol)`.
    pub mfu_l: Vec<T>,
    /// Detrained total condensate `PLUDE` [kg m-2 s-1], shape `(nlev, ncol)`.
    pub lude: Vec<T>,
    /// Updraft detrainment mass-flux rate `PMFUDE_RATE` [kg m-2 s-1], shape `(nlev, ncol)`.
    pub mfude_rate: Vec<T>,
    /// Precipitation flux increment in updrafts `PDMFUP` [kg m-2 s-1], shape `(nlev, ncol)`.
    pub dmfup: Vec<T>,
    /// Net updraft entrainment minus detrainment `PDMFEN` [kg m-2 s-1], shape `(nlev, ncol)`.
    pub dmfen: Vec<T>,
    /// Updraft kinetic energy `PKINEU` [m2 s-2], shape `(nlev, ncol)`.
    pub kine_u: Vec<T>,
    /// Mean updraft vertical velocity `PWMEAN` [m s-1], shape `(ncol,)`.
    pub w_mean: Vec<T>,
    /// 0-based convective cloud top level `KCTOP` (`NO_LEVEL_U32` if none), shape `(ncol,)`.
    pub kctop: Vec<u32>,
    /// 0-based convective cloud base level `KCBOT` (`NO_LEVEL_U32` if none), shape `(ncol,)`.
    pub kcbot: Vec<u32>,
    /// Convection type `KTYPE` (`0` none, `1` deep, `2` shallow, `3` midlevel), shape `(ncol,)`.
    pub ktype: Vec<u8>,
    /// Active convection flag `LDCUM`, shape `(ncol,)`.
    pub ldcum: Vec<bool>,
    /// Convective layer flag `KLAB` (`0` stable, `1` subcloud, `2` cloud), shape `(nlev, ncol)`.
    pub klab: Vec<u8>,
    /// Liquid-only shallow/midlevel condensation mask `LSCVFLAG`, shape `(ncol,)`.
    pub lscvflag: Vec<bool>,
}

const ASCENT_MICRO_TILE_COLS: usize = 16;

struct AscentMicroTileScratch {
    t_enh: Vec<f64>,
    q_enh: Vec<f64>,
    t_en: Vec<f64>,
    q_en: Vec<f64>,
    q_sen: Vec<f64>,
    litot: Vec<f64>,
    geom: Vec<f64>,
    geom_h: Vec<f64>,
    p: Vec<f64>,
    p_h: Vec<f64>,
    vervel: Vec<f64>,
    t_u: Vec<f64>,
    q_u: Vec<f64>,
    l_u: Vec<f64>,
    l_rain: Vec<f64>,
    mfu: Vec<f64>,
    mfu_s: Vec<f64>,
    mfu_q: Vec<f64>,
    mfu_l: Vec<f64>,
    lude: Vec<f64>,
    mfude_rate: Vec<f64>,
    dmfup: Vec<f64>,
    dmfen: Vec<f64>,
    kine_u: Vec<f64>,
    klab: Vec<u8>,
    zbuo: Vec<f64>,
}

impl AscentMicroTileScratch {
    fn new(micro_cols: usize, nlev: usize) -> Self {
        let nf = micro_cols * nlev;
        let nh = micro_cols * (nlev + 1);
        Self {
            t_enh: vec![0.0; nf],
            q_enh: vec![0.0; nf],
            t_en: vec![0.0; nf],
            q_en: vec![0.0; nf],
            q_sen: vec![0.0; nf],
            litot: vec![0.0; nf],
            geom: vec![0.0; nf],
            geom_h: vec![0.0; nh],
            p: vec![0.0; nf],
            p_h: vec![0.0; nh],
            vervel: vec![0.0; nf],
            t_u: vec![0.0; nf],
            q_u: vec![0.0; nf],
            l_u: vec![0.0; nf],
            l_rain: vec![0.0; nf],
            mfu: vec![0.0; nf],
            mfu_s: vec![0.0; nf],
            mfu_q: vec![0.0; nf],
            mfu_l: vec![0.0; nf],
            lude: vec![0.0; nf],
            mfude_rate: vec![0.0; nf],
            dmfup: vec![0.0; nf],
            dmfen: vec![0.0; nf],
            kine_u: vec![0.0; nf],
            klab: vec![0; nf],
            zbuo: vec![0.0; nlev],
        }
    }
}

struct AscentColSummary {
    w_mean: f64,
    kctop: u32,
    kcbot: u32,
    ktype: u8,
    ldcum: bool,
    lscvflag: bool,
}

struct AscentColOut<'a> {
    t_enh: &'a mut [f64],
    q_enh: &'a mut [f64],
    t_u: &'a mut [f64],
    q_u: &'a mut [f64],
    l_u: &'a mut [f64],
    l_rain: &'a mut [f64],
    mfu: &'a mut [f64],
    mfu_s: &'a mut [f64],
    mfu_q: &'a mut [f64],
    mfu_l: &'a mut [f64],
    lude: &'a mut [f64],
    mfude_rate: &'a mut [f64],
    dmfup: &'a mut [f64],
    dmfen: &'a mut [f64],
    kine_u: &'a mut [f64],
    zbuo: &'a mut [f64],
    klab: &'a mut [u8],
}

#[allow(clippy::too_many_arguments)]
fn cuascn_col<C: MoistThermoSource, K: ConvectionConstSource>(
    t_en: &[f64],
    q_en: &[f64],
    q_sen: &[f64],
    litot: &[f64],
    geom: &[f64],
    geom_h: &[f64],
    p: &[f64],
    p_h: &[f64],
    vervel: &[f64],
    w_ubase: f64,
    mfub_in: f64,
    ldcum_in: bool,
    ktype_in: u8,
    kcbot_in: u32,
    kdpl_in: u32,
    ptsphy: f64,
    ldtdkmf: bool,
    ldphylin: bool,
    njkt7: usize,
    nlev: usize,
    tc: C,
    cc: K,
    sc: &mut AscentColOut<'_>,
) -> AscentColSummary {
    let cpd = tc.cp_dry();
    let inv_cpd = 1.0 / cpd;
    let retv = tc.retv();
    let g = tc.g();
    let inv_g = 1.0 / g;
    let t_ref = tc.t_ref();
    let ralfdcp = tc.ralfdcp();
    let rticecu_off = cc.rticecu_offset();
    let inv_rticecu = cc.inv_rticecu_span();
    let rtbercu = t_ref - cc.rtbercu_offset();
    let rticecu = t_ref - rticecu_off;

    let entrorg = cc.entrorg();
    let entr_rh = cc.entr_rh();
    let entshalp = cc.entshalp();
    let detrpen = cc.detrpen();
    let rmfcfl = cc.rmfcfl();
    let rmfcmin = cc.rmfcmin();
    let rmflia = cc.rmflia();
    let rprcon = cc.rprcon();
    let rlmin = cc.rlmin();
    let lmfmid = cc.lmfmid();
    let lscvliq = cc.lscvliq();
    let zglac = if cc.lmfglac() { 1.0 } else { 0.0 };
    let rlptrc = resolved_rlptrc_with(t_ref, cc);

    let zcons2 = rmfcfl / (g * ptsphy);
    let zfacbuo = 0.5 / 1.5;
    let zprcdgw = rprcon * inv_g;
    let zdnoprc = cc.cuascn_dnoprc();
    let z_cldmax = cc.cuascn_cldmax();
    let z_cwifrac = cc.cuascn_cwifrac();
    let z_cprc2 = cc.cuascn_cprc2();
    let z_cwdrag = cc.cuascn_cwdrag();

    let mut ldcum = ldcum_in;
    let mut ktype = if ldcum { ktype_in } else { 0 };
    let mut kcbot = if ldcum { kcbot_in } else { NO_LEVEL_U32 };
    let mut mfub = if ldcum { mfub_in } else { 0.0 };
    let kdpl = kdpl_in as usize;

    let mut lscvflag = ktype > 1 && lscvliq;
    let llklab = !ldcum || ktype == 3;

    for k in 0..nlev {
        if k as u32 != kcbot {
            sc.l_u[k] = 0.0;
        }
        if llklab {
            sc.klab[k] = 0;
        }
        sc.l_rain[k] = 0.0;
        sc.mfu[k] = 0.0;
        sc.mfu_s[k] = 0.0;
        sc.mfu_q[k] = 0.0;
        sc.mfu_l[k] = 0.0;
        sc.lude[k] = 0.0;
        sc.mfude_rate[k] = 0.0;
        sc.dmfup[k] = 0.0;
        sc.dmfen[k] = 0.0;
        sc.kine_u[k] = 0.0;
        sc.zbuo[k] = 0.0;
    }
    if !ldcum {
        sc.q_u[nlev - 1] = 0.0;
    }
    if ktype == 3 {
        ldcum = false;
    }

    let mut kctop = kcbot;
    if ldcum && (kcbot as usize) < nlev {
        let ikb = kcbot as usize;
        sc.kine_u[ikb] = 0.5 * w_ubase * w_ubase;
        sc.mfu[ikb] = mfub;
        sc.mfu_s[ikb] = mfub * (cpd * sc.t_u[ikb] + geom_h[ikb]);
        sc.mfu_q[ikb] = mfub * sc.q_u[ikb];
        sc.mfu_l[ikb] = mfub * sc.l_u[ikb];
    }

    let mut w_mean = 0.0;
    let mut zdpmean = 0.0;
    let mut zoentr = 0.0;
    let mut zluold = 0.0;
    let mut llo3 = false;

    if nlev >= 4 {
        for k in (2..=(nlev - 2)).rev() {
            // CUBASMCN: midlevel convection check
            if !ldcum && sc.klab[k + 1] == 0 && lmfmid && k > njkt7 && q_en[k] > 0.80 * q_sen[k] {
                let gh_p1 = geom_h[k + 1];
                sc.t_u[k + 1] = (cpd * t_en[k] + geom[k] - gh_p1) * inv_cpd;
                sc.q_u[k + 1] = q_en[k];
                sc.l_u[k + 1] = 0.0;
                mfub = clamp_nan(-vervel[k] * inv_g, 1.0e-6_f64, rmflia);
                sc.mfu[k + 1] = mfub;
                sc.mfu_s[k + 1] = mfub * (cpd * sc.t_u[k + 1] + gh_p1);
                sc.mfu_q[k + 1] = mfub * sc.q_u[k + 1];
                sc.mfu_l[k + 1] = 0.0;
                sc.dmfup[k + 1] = 0.0;
                sc.l_rain[k + 1] = 0.0;
                kcbot = k as u32;
                sc.klab[k + 1] = 1;
                ktype = 3;
            }

            if ktype == 3
                && lscvliq
                && (kcbot as usize) < nlev
                && t_en[kcbot as usize] > t_ref - 20.0
            {
                lscvflag = true;
            }
            if sc.klab[k + 1] == 0 {
                sc.klab[k] = 0;
            }
            let llflag = (ldcum && sc.klab[k + 1] == 2) || (ktype == 3 && sc.klab[k + 1] == 1);
            let ph_k = p_h[k];
            let ph_m1 = p_h[k - 1];
            if ktype == 3 && k as u32 == kcbot {
                let zmfmax = (ph_k - ph_m1) * zcons2;
                if mfub > zmfmax {
                    let zfac = zmfmax / mfub;
                    sc.mfu[k + 1] *= zfac;
                    sc.mfu_s[k + 1] *= zfac;
                    sc.mfu_q[k + 1] *= zfac;
                    mfub = zmfmax;
                }
            }
            if sc.klab[k + 1] > 0 {
                llo3 = true;
            }

            // CUENTR
            let gh_k = geom_h[k];
            let gh_p1 = geom_h[k + 1];
            let gh_m1 = geom_h[k - 1];
            let mut zdmfen = 0.0;
            let mut zdmfde = 0.0;
            if llo3 && ldcum && (k as u32) < kcbot {
                let zdz = (gh_k - gh_p1) * inv_g;
                zdmfde = detrpen * sc.mfu[k + 1] * zdz;
            }

            if !llo3 {
                continue;
            }

            let mut zqold = 0.0;
            let mut zprecip = 0.0;
            let mut llo1 = false;

            if llflag {
                zdmfde = min_nan(zdmfde, 0.75 * sc.mfu[k + 1]);
                let q_k = q_en[k];
                let qs_k = q_sen[k];
                let rh_k = clamp_max_nan(q_k / qs_k, 1.0);
                if k as u32 == kcbot {
                    zoentr = -entrorg * (rh_k - entr_rh) * (gh_k - gh_p1) * inv_g;
                    zoentr = clamp_max_nan(zoentr, 0.4) * sc.mfu[k + 1];
                }
                if (k as u32) < kcbot {
                    let zmfmax = (ph_k - ph_m1) * zcons2;
                    let zxs = clamp_min_nan(sc.mfu[k + 1] - zmfmax, 0.0);
                    let pk = p[k];
                    let pk_p1 = p[k + 1];
                    w_mean += sc.kine_u[k + 1] * (pk_p1 - pk);
                    zdpmean += pk_p1 - pk;
                    zdmfen = zoentr;
                    if ktype >= 2 {
                        zdmfen *= entshalp;
                        zdmfde = zdmfen;
                    }
                    zdmfde *= 1.6 - rh_k;
                    let zmftest = sc.mfu[k + 1] + zdmfen - zdmfde;
                    let mut zchange = clamp_min_nan(zmftest - zmfmax, 0.0);
                    let zxe = clamp_min_nan(zchange - zxs, 0.0);
                    zdmfen -= zxe;
                    zchange -= zxe;
                    zdmfde += zchange;
                }

                sc.dmfen[k] = zdmfen - zdmfde;
                sc.mfu[k] = sc.mfu[k + 1] + zdmfen - zdmfde;

                let zqeen = sc.q_enh[k + 1] * zdmfen;
                let zseen = (cpd * sc.t_enh[k + 1] + gh_p1) * zdmfen;
                let lit_k = litot[k];
                let zleen = if lit_k > rlmin { lit_k * zdmfen } else { 0.0 };
                let zscde = (cpd * sc.t_u[k + 1] + gh_p1) * zdmfde;
                let zqude = sc.q_u[k + 1] * zdmfde;
                sc.lude[k] = sc.l_u[k + 1] * zdmfde;

                let zmfusk = sc.mfu_s[k + 1] + zseen - zscde;
                let zmfuqk = sc.mfu_q[k + 1] + zqeen - zqude;
                let zmfulk = sc.mfu_l[k + 1] + zleen - sc.lude[k];
                let zfac = 1.0 / clamp_min_nan(sc.mfu[k], rmfcmin);
                sc.l_u[k] = zmfulk * zfac;
                sc.q_u[k] = zmfuqk * zfac;
                sc.t_u[k] = clamp_nan((zmfusk * zfac - gh_k) * inv_cpd, 100.0, 400.0);
                zqold = sc.q_u[k];
                sc.l_rain[k] = sc.l_rain[k + 1] * clamp_min_nan(sc.mfu[k + 1] - zdmfde, 0.0) * zfac;
                zluold = sc.l_u[k];
            }

            if k > kdpl {
                sc.t_u[k] = sc.t_enh[k];
                sc.q_u[k] = sc.q_enh[k];
                sc.l_u[k] = 0.0;
                zluold = 0.0;
            }

            if llflag {
                let mode = if lscvliq {
                    CuadjtqMode::UpdraftCondensationMaskedWater
                } else {
                    CuadjtqMode::UpdraftCondensation
                };
                let (t_adj, q_adj) = cuadjtq_conv_point(
                    ph_k,
                    sc.t_u[k],
                    sc.q_u[k],
                    mode,
                    ldphylin,
                    lscvflag,
                    rticecu_off,
                    inv_rticecu,
                    tc,
                );
                sc.t_u[k] = t_adj;
                sc.q_u[k] = q_adj;

                if q_adj != zqold {
                    let t_en_k = t_en[k];
                    let plglac = if ldphylin {
                        let a_k =
                            clamp_max_nan(0.545 * ((0.17 * (t_adj - rlptrc)).tanh() + 1.0), 1.0);
                        let a_kp1 = clamp_max_nan(
                            0.545 * ((0.17 * (sc.t_u[k + 1] - rlptrc)).tanh() + 1.0),
                            1.0,
                        );
                        let zfac = 0.545 * ((0.17 * (t_en_k - rlptrc)).tanh() + 1.0);
                        let freeze_mask = if t_ref >= t_en_k { 1.0 } else { 0.0 };
                        sc.l_u[k] * ((1.0 - a_k) - (1.0 - a_kp1))
                            + zfac * sc.dmfup[k + 1] / clamp_min_nan(sc.mfu[k + 1], rmfcmin)
                                * freeze_mask
                                * zglac
                    } else {
                        let a_k = foealfcu_with_span(t_adj, t_ref, rticecu_off, inv_rticecu);
                        let a_kp1 =
                            foealfcu_with_span(sc.t_u[k + 1], t_ref, rticecu_off, inv_rticecu);
                        let mut g_term = if lscvflag {
                            0.0
                        } else {
                            sc.l_u[k] * ((1.0 - a_k) - (1.0 - a_kp1))
                        };
                        let zfac = foealfcu_with_span(t_en_k, t_ref, rticecu_off, inv_rticecu);
                        let freeze_mask = if t_ref >= t_en_k { 1.0 } else { 0.0 };
                        g_term += zfac * sc.dmfup[k + 1] / clamp_min_nan(sc.mfu[k + 1], rmfcmin)
                            * freeze_mask
                            * zglac;
                        g_term
                    };
                    sc.t_u[k] += ralfdcp * plglac;

                    sc.klab[k] = 2;
                    sc.l_u[k] += zqold - q_adj;
                    let zbc = sc.t_u[k] * (1.0 + retv * q_adj - sc.l_u[k + 1] - sc.l_rain[k + 1]);
                    let zbe = sc.t_enh[k] * (1.0 + retv * sc.q_enh[k]);
                    sc.zbuo[k] = zbc - zbe;

                    if ktype == 3 && sc.klab[k + 1] == 1 {
                        if sc.zbuo[k] > -0.5 {
                            ldcum = true;
                            kctop = k as u32;
                            sc.kine_u[k] = 0.5;
                        } else {
                            sc.klab[k] = 0;
                            sc.mfu[k] = 0.0;
                            sc.mfu[k + 1] = 0.0;
                            sc.lude[k] = 0.0;
                            sc.l_u[k] = 0.0;
                        }
                    }

                    if sc.klab[k + 1] == 2 {
                        if sc.zbuo[k] < -0.1 {
                            sc.t_enh[k] = 0.5 * (t_en[k] + t_en[k - 1]);
                            sc.q_enh[k] = 0.5 * (q_en[k] + q_en[k - 1]);
                            sc.zbuo[k] = zbc - sc.t_enh[k] * (1.0 + retv * sc.q_enh[k]);
                        }
                        let mut zbuoc = 0.5 * (sc.zbuo[k] + sc.zbuo[k + 1])
                            / (sc.t_enh[k] * (1.0 + retv * sc.q_enh[k]));
                        let zdkbuo = (gh_k - gh_p1) * zfacbuo * zbuoc;
                        let dm_term = if zdmfen > 0.0 { zdmfen } else { zdmfde };
                        let zdken = clamp_max_nan(
                            (1.0 + z_cwdrag) * dm_term / clamp_min_nan(sc.mfu[k + 1], rmfcmin),
                            1.0,
                        );
                        if ldtdkmf {
                            sc.kine_u[k] =
                                (sc.kine_u[k + 1] * (1.0 - zdken) + zdkbuo) / (1.0 + zdken);
                            zbuoc = sc.zbuo[k];
                        } else {
                            sc.kine_u[k] = clamp_min_nan(
                                (sc.kine_u[k + 1] * (1.0 - zdken) + zdkbuo) / (1.0 + zdken),
                                -1.0e3_f64,
                            );
                        }
                        if zbuoc < 0.0 {
                            let zkedke = clamp_nan(
                                sc.kine_u[k] / clamp_min_nan(sc.kine_u[k + 1], 1.0e-3_f64),
                                0.0,
                                1.0,
                            );
                            let zocudet = 1.6 - clamp_max_nan(q_en[k] / q_sen[k], 1.0);
                            let zmfun = zocudet * zkedke.sqrt();
                            zdmfde = max_nan(zdmfde, sc.mfu[k + 1] * (1.0 - zmfun));
                            sc.lude[k] = sc.l_u[k + 1] * zdmfde;
                            sc.mfu[k] = sc.mfu[k + 1] + zdmfen - zdmfde;
                        }
                        if sc.zbuo[k] > -0.2 && (kcbot as usize) < nlev {
                            let ikb = kcbot as usize;
                            let rh_m1 = clamp_max_nan(q_en[k - 1] / q_sen[k - 1], 1.0);
                            let qs_rat = clamp_max_nan(q_sen[k] / q_sen[ikb], 1.0);
                            zoentr = entrorg
                                * (0.3 - (rh_m1 - entr_rh))
                                * (gh_m1 - gh_k)
                                * inv_g
                                * qs_rat.powi(3);
                            zoentr = clamp_max_nan(zoentr, 0.4) * sc.mfu[k];
                        } else {
                            zoentr = 0.0;
                        }
                        if k > kdpl {
                            sc.mfu[k] = sc.mfu[k + 1];
                            sc.kine_u[k] = 0.5;
                        }
                        let lapse = (t_en[k - 1] - t_en[k]) / (inv_g * (geom[k - 1] - geom[k]));
                        if sc.kine_u[k] > 0.0
                            && sc.mfu[k] > 0.0
                            && (sc.zbuo[k] > -2.0 || lapse < -3.0e-3)
                        {
                            kctop = k as u32;
                            llo1 = true;
                        } else {
                            sc.klab[k] = 0;
                            sc.mfu[k] = 0.0;
                            sc.kine_u[k] = 0.0;
                            zdmfde = sc.mfu[k + 1];
                            sc.lude[k] = sc.l_u[k + 1] * zdmfde;
                        }
                        if sc.mfu[k + 1] > 0.0 {
                            sc.mfude_rate[k] = zdmfde;
                        }
                    }
                } else if ktype <= 2 && q_adj == zqold {
                    sc.klab[k] = 0;
                    sc.mfu[k] = 0.0;
                    sc.kine_u[k] = 0.0;
                    zdmfde = sc.mfu[k + 1];
                    sc.lude[k] = sc.l_u[k + 1] * zdmfde;
                    sc.mfude_rate[k] = zdmfde;
                } else if ktype == 3 {
                    if sc.klab[k + 1] == 1 {
                        sc.mfu[k + 1] = 0.0;
                    }
                    sc.mfu[k] = 0.0;
                }
            }

            // Precipitation conversion & fallout
            if llo1 {
                if sc.l_u[k] > zdnoprc {
                    let zwu = clamp_max_nan(
                        (2.0 * clamp_min_nan(sc.kine_u[k + 1], 0.5_f64)).sqrt(),
                        15.0_f64,
                    );
                    let a_tu = foealfcu_with_span(sc.t_u[k], t_ref, rticecu_off, inv_rticecu);
                    let zzco = if ldtdkmf {
                        1.3 * a_tu + (1.0 - a_tu)
                    } else {
                        1.0 + 0.3 * a_tu
                    };
                    let zprcon = zprcdgw / (0.75 * zwu) * zzco;
                    let zdt =
                        clamp_max_nan(clamp_min_nan(rtbercu - sc.t_u[k], 0.0), rtbercu - rticecu);
                    let zcbf = 1.0 + z_cprc2 * zdt.sqrt();
                    let zzco = zprcon * zcbf;
                    let zlcrit = zdnoprc / zcbf;
                    let zdfi = gh_k - gh_p1;
                    let zc = sc.l_u[k] - zluold;
                    let r_lu = sc.l_u[k] / zlcrit;
                    let zd = zzco * (1.0 - fast_exp_f64(-(r_lu * r_lu))) * zdfi;
                    let zint = fast_exp_f64(-zd);
                    let lu_raw = if zd == 0.0 {
                        zluold + zc
                    } else {
                        zluold * zint + zc / zd * (1.0 - zint)
                    };
                    let zlnew = clamp_max_nan(clamp_nan(lu_raw, 0.0, sc.l_u[k]), z_cldmax);
                    zprecip = clamp_min_nan(zluold + zc - zlnew, 0.0);
                    sc.dmfup[k] = zprecip * sc.mfu[k];
                    sc.l_rain[k] += zprecip;
                    sc.l_u[k] = zlnew;
                }

                if sc.l_rain[k] > 0.0 {
                    let zvw = 21.18 * sc.l_rain[k].powf(0.2);
                    let zvi = z_cwifrac * zvw;
                    let zalfaw = if ldphylin {
                        clamp_max_nan(0.545 * ((0.17 * (sc.t_u[k] - rlptrc)).tanh() + 1.0), 1.0)
                    } else if lscvflag {
                        1.0
                    } else {
                        foealfcu_with_span(sc.t_u[k], t_ref, rticecu_off, inv_rticecu)
                    };
                    let zvv = zalfaw * zvw + (1.0 - zalfaw) * zvi;
                    let zrold = sc.l_rain[k] - zprecip;
                    let zc = zprecip;
                    let zwu = clamp_max_nan(
                        (2.0 * clamp_min_nan(sc.kine_u[k], 0.1_f64)).sqrt(),
                        15.0_f64,
                    );
                    let zd = zvv / zwu;
                    let zint = fast_exp_f64(-zd);
                    let lrain_raw = if zd == 0.0 {
                        zrold + zc
                    } else {
                        zrold * zint + zc / zd * (1.0 - zint)
                    };
                    sc.l_rain[k] = clamp_nan(lrain_raw, 0.0, sc.l_rain[k]);
                }
            }

            if llflag {
                sc.mfu_l[k] = sc.l_u[k] * sc.mfu[k];
                sc.mfu_s[k] = (cpd * sc.t_u[k] + gh_k) * sc.mfu[k];
                sc.mfu_q[k] = sc.q_u[k] * sc.mfu[k];
            }
        }
    }

    if kctop == NO_LEVEL_U32 {
        ldcum = false;
    }
    if kctop != NO_LEVEL_U32 {
        kcbot = if kcbot == NO_LEVEL_U32 {
            kctop
        } else {
            kcbot.max(kctop)
        };
    }
    if ldcum {
        w_mean = (2.0 * clamp_min_nan(w_mean / clamp_min_nan(zdpmean, 1.0_f64), 1.0e-2_f64)).sqrt();
    }

    AscentColSummary {
        w_mean,
        kctop,
        kcbot,
        ktype,
        ldcum,
        lscvflag,
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn diagnose_convective_ascent_batch_into_ref(
    t_enh: FloatSliceRef<'_>,
    q_enh: FloatSliceRef<'_>,
    t_en: FloatSliceRef<'_>,
    q_en: FloatSliceRef<'_>,
    q_sen: FloatSliceRef<'_>,
    litot: FloatSliceRef<'_>,
    geom: FloatSliceRef<'_>,
    geom_h: FloatSliceRef<'_>,
    p: FloatSliceRef<'_>,
    p_h: FloatSliceRef<'_>,
    vervel: FloatSliceRef<'_>,
    t_u_in: FloatSliceRef<'_>,
    q_u_in: FloatSliceRef<'_>,
    l_u_in: FloatSliceRef<'_>,
    klab_in: &[u8],
    w_ubase: FloatSliceRef<'_>,
    mfub: FloatSliceRef<'_>,
    ldcum_in: &[bool],
    ktype_in: &[u8],
    kcbot_in: &[u32],
    kdpl: &[u32],
    ptsphy: f64,
    ldtdkmf: bool,
    ldphylin: bool,
    njkt7: Option<usize>,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    conv_constants: Option<&ConvectionConstants>,
    t_u_out: FloatSliceMut<'_>,
    q_u_out: FloatSliceMut<'_>,
    l_u_out: FloatSliceMut<'_>,
    l_rain_out: FloatSliceMut<'_>,
    mfu_out: FloatSliceMut<'_>,
    mfu_s_out: FloatSliceMut<'_>,
    mfu_q_out: FloatSliceMut<'_>,
    mfu_l_out: FloatSliceMut<'_>,
    lude_out: FloatSliceMut<'_>,
    mfude_rate_out: FloatSliceMut<'_>,
    dmfup_out: FloatSliceMut<'_>,
    dmfen_out: FloatSliceMut<'_>,
    kine_u_out: FloatSliceMut<'_>,
    w_mean_out: FloatSliceMut<'_>,
    kctop_out: &mut [u32],
    kcbot_out: &mut [u32],
    ktype_out: &mut [u8],
    ldcum_out: &mut [bool],
    klab_out: &mut [u8],
    lscvflag_out: &mut [bool],
) -> Result<()> {
    verify_nlev_min("diagnose_convective_ascent_batch_with_constants", nlev, 4)?;
    if !ptsphy.is_finite() || ptsphy <= 0.0 {
        return Err(FullposError::InvalidArgument(format!(
            "diagnose_convective_ascent_batch_with_constants requires ptsphy > 0, got {ptsphy}"
        )));
    }
    let n_full = nlev * ncol;
    let n_half = (nlev + 1) * ncol;
    verify_all_ref_lens(
        &[
            ("t_enh", t_enh),
            ("q_enh", q_enh),
            ("t_en", t_en),
            ("q_en", q_en),
            ("q_sen", q_sen),
            ("litot", litot),
            ("geom", geom),
            ("p", p),
            ("vervel", vervel),
            ("t_u", t_u_in),
            ("q_u", q_u_in),
            ("l_u", l_u_in),
        ],
        n_full,
    )?;
    verify_all_ref_lens(&[("geom_h", geom_h), ("p_h", p_h)], n_half)?;
    verify_len("klab", klab_in, n_full)?;
    verify_all_ref_lens(&[("w_ubase", w_ubase), ("mfub", mfub)], ncol)?;
    verify_len("ldcum", ldcum_in, ncol)?;
    verify_len("ktype", ktype_in, ncol)?;
    verify_len("kcbot", kcbot_in, ncol)?;
    verify_len("kdpl", kdpl, ncol)?;
    for j in 0..ncol {
        if kcbot_in[j] != NO_LEVEL_U32 && (kcbot_in[j] as usize) >= nlev {
            return Err(FullposError::InvalidArgument(format!(
                "diagnose_convective_ascent_batch_with_constants: kcbot[{j}]={} exceeds nlev={nlev}",
                kcbot_in[j]
            )));
        }
        if ldcum_in[j] && kcbot_in[j] == NO_LEVEL_U32 {
            return Err(FullposError::InvalidArgument(format!(
                "diagnose_convective_ascent_batch_with_constants: kcbot[{j}] cannot be NO_LEVEL_U32 when ldcum is true"
            )));
        }
    }
    validate_top_down_field_ref(
        "diagnose_convective_ascent_batch_with_constants",
        "p",
        p,
        nlev,
        ncol,
        VerticalOrder::Pressure,
    )?;
    validate_top_down_field_ref(
        "diagnose_convective_ascent_batch_with_constants",
        "p_h",
        p_h,
        nlev + 1,
        ncol,
        VerticalOrder::HalfLevelPressure,
    )?;
    validate_top_down_field_ref(
        "diagnose_convective_ascent_batch_with_constants",
        "geom",
        geom,
        nlev,
        ncol,
        VerticalOrder::Geopotential,
    )?;
    validate_top_down_field_ref(
        "diagnose_convective_ascent_batch_with_constants",
        "geom_h",
        geom_h,
        nlev + 1,
        ncol,
        VerticalOrder::Geopotential,
    )?;

    if ncol == 0 {
        return Ok(());
    }

    struct AscentTile<'a> {
        t_u: FloatColTileMut<'a>,
        q_u: FloatColTileMut<'a>,
        l_u: FloatColTileMut<'a>,
        l_rain: FloatColTileMut<'a>,
        mfu: FloatColTileMut<'a>,
        mfu_s: FloatColTileMut<'a>,
        mfu_q: FloatColTileMut<'a>,
        mfu_l: FloatColTileMut<'a>,
        lude: FloatColTileMut<'a>,
        mfude_rate: FloatColTileMut<'a>,
        dmfup: FloatColTileMut<'a>,
        dmfen: FloatColTileMut<'a>,
        kine_u: FloatColTileMut<'a>,
        klab: ColTileMut<'a, u8>,
        w_mean: FloatSliceMut<'a>,
        kctop: &'a mut [u32],
        kcbot: &'a mut [u32],
        ktype: &'a mut [u8],
        ldcum: &'a mut [bool],
        lscvflag: &'a mut [bool],
    }

    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
    let mut it_tu = split_float_col_tiles(t_u_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_qu = split_float_col_tiles(q_u_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_lu = split_float_col_tiles(l_u_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_lr = split_float_col_tiles(l_rain_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_mfu = split_float_col_tiles(mfu_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_mfus = split_float_col_tiles(mfu_s_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_mfuq = split_float_col_tiles(mfu_q_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_mful = split_float_col_tiles(mfu_l_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_lude = split_float_col_tiles(lude_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_mfude = split_float_col_tiles(mfude_rate_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_dmfup = split_float_col_tiles(dmfup_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_dmfen = split_float_col_tiles(dmfen_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_kine = split_float_col_tiles(kine_u_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_klab = split_col_tiles(klab_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_wm = w_mean_out.split_chunks_mut(tile_cols).into_iter();
    let mut it_kct = kctop_out.chunks_mut(tile_cols);
    let mut it_kcb = kcbot_out.chunks_mut(tile_cols);
    let mut it_kt = ktype_out.chunks_mut(tile_cols);
    let mut it_ldc = ldcum_out.chunks_mut(tile_cols);
    let mut it_lscv = lscvflag_out.chunks_mut(tile_cols);

    let mut tiles = Vec::with_capacity(ncol.div_ceil(tile_cols));
    while let (
        Some(t_u),
        Some(q_u),
        Some(l_u),
        Some(l_rain),
        Some(mfu),
        Some(mfu_s),
        Some(mfu_q),
        Some(mfu_l),
        Some(lude),
        Some(mfude_rate),
        Some(dmfup),
        Some(dmfen),
        Some(kine_u),
        Some(klab),
        Some(w_mean),
        Some(kctop),
        Some(kcbot),
        Some(ktype),
        Some(ldcum),
        Some(lscvflag),
    ) = (
        it_tu.next(),
        it_qu.next(),
        it_lu.next(),
        it_lr.next(),
        it_mfu.next(),
        it_mfus.next(),
        it_mfuq.next(),
        it_mful.next(),
        it_lude.next(),
        it_mfude.next(),
        it_dmfup.next(),
        it_dmfen.next(),
        it_kine.next(),
        it_klab.next(),
        it_wm.next(),
        it_kct.next(),
        it_kcb.next(),
        it_kt.next(),
        it_ldc.next(),
        it_lscv.next(),
    ) {
        tiles.push(AscentTile {
            t_u,
            q_u,
            l_u,
            l_rain,
            mfu,
            mfu_s,
            mfu_q,
            mfu_l,
            lude,
            mfude_rate,
            dmfup,
            dmfen,
            kine_u,
            klab,
            w_mean,
            kctop,
            kcbot,
            ktype,
            ldcum,
            lscvflag,
        });
    }

    let max_micro_cap = ncol.min(tile_cols).min(ASCENT_MICRO_TILE_COLS);
    let nh = nlev + 1;
    dispatch_conv!(constants, conv_constants, |tc, cc| {
        let run_tile = |mt: &mut AscentMicroTileScratch, mut tile: AscentTile<'_>| {
            let j0 = tile.t_u.col_start();
            let width = tile.t_u.width();
            let micro_cap = width.min(max_micro_cap);
            let mut sub_off = 0usize;
            while sub_off < width {
                let sub_w = (width - sub_off).min(micro_cap);
                let col_off = j0 + sub_off;
                gather_level_major_tile_ref_f64(t_enh, nlev, ncol, col_off, sub_w, &mut mt.t_enh);
                gather_level_major_tile_ref_f64(q_enh, nlev, ncol, col_off, sub_w, &mut mt.q_enh);
                gather_level_major_tile_ref_f64(t_en, nlev, ncol, col_off, sub_w, &mut mt.t_en);
                gather_level_major_tile_ref_f64(q_en, nlev, ncol, col_off, sub_w, &mut mt.q_en);
                gather_level_major_tile_ref_f64(q_sen, nlev, ncol, col_off, sub_w, &mut mt.q_sen);
                gather_level_major_tile_ref_f64(litot, nlev, ncol, col_off, sub_w, &mut mt.litot);
                gather_level_major_tile_ref_f64(geom, nlev, ncol, col_off, sub_w, &mut mt.geom);
                gather_level_major_tile_ref_f64(geom_h, nh, ncol, col_off, sub_w, &mut mt.geom_h);
                gather_level_major_tile_ref_f64(p, nlev, ncol, col_off, sub_w, &mut mt.p);
                gather_level_major_tile_ref_f64(p_h, nh, ncol, col_off, sub_w, &mut mt.p_h);
                gather_level_major_tile_ref_f64(vervel, nlev, ncol, col_off, sub_w, &mut mt.vervel);
                gather_level_major_tile_ref_f64(t_u_in, nlev, ncol, col_off, sub_w, &mut mt.t_u);
                gather_level_major_tile_ref_f64(q_u_in, nlev, ncol, col_off, sub_w, &mut mt.q_u);
                gather_level_major_tile_ref_f64(l_u_in, nlev, ncol, col_off, sub_w, &mut mt.l_u);
                gather_level_major_tile(klab_in, nlev, ncol, col_off, sub_w, &mut mt.klab);

                for mj in 0..sub_w {
                    let lj = sub_off + mj;
                    let j = col_off + mj;
                    let f0 = mj * nlev;
                    let f1 = f0 + nlev;
                    let h0 = mj * nh;
                    let h1 = h0 + nh;

                    let p_col = &mt.p[f0..f1];
                    let njkt7_col = njkt7
                        .unwrap_or_else(|| compute_njkt_from_pressure(p_col).njkt7)
                        .min(nlev - 1);
                    let mut col_out = AscentColOut {
                        t_enh: &mut mt.t_enh[f0..f1],
                        q_enh: &mut mt.q_enh[f0..f1],
                        t_u: &mut mt.t_u[f0..f1],
                        q_u: &mut mt.q_u[f0..f1],
                        l_u: &mut mt.l_u[f0..f1],
                        l_rain: &mut mt.l_rain[f0..f1],
                        mfu: &mut mt.mfu[f0..f1],
                        mfu_s: &mut mt.mfu_s[f0..f1],
                        mfu_q: &mut mt.mfu_q[f0..f1],
                        mfu_l: &mut mt.mfu_l[f0..f1],
                        lude: &mut mt.lude[f0..f1],
                        mfude_rate: &mut mt.mfude_rate[f0..f1],
                        dmfup: &mut mt.dmfup[f0..f1],
                        dmfen: &mut mt.dmfen[f0..f1],
                        kine_u: &mut mt.kine_u[f0..f1],
                        zbuo: &mut mt.zbuo,
                        klab: &mut mt.klab[f0..f1],
                    };
                    let s = cuascn_col(
                        &mt.t_en[f0..f1],
                        &mt.q_en[f0..f1],
                        &mt.q_sen[f0..f1],
                        &mt.litot[f0..f1],
                        &mt.geom[f0..f1],
                        &mt.geom_h[h0..h1],
                        p_col,
                        &mt.p_h[h0..h1],
                        &mt.vervel[f0..f1],
                        w_ubase.get_f64(j),
                        mfub.get_f64(j),
                        ldcum_in[j],
                        ktype_in[j],
                        kcbot_in[j],
                        kdpl[j],
                        ptsphy,
                        ldtdkmf,
                        ldphylin,
                        njkt7_col,
                        nlev,
                        tc,
                        cc,
                        &mut col_out,
                    );
                    tile.w_mean.set_f64(lj, s.w_mean);
                    tile.kctop[lj] = s.kctop;
                    tile.kcbot[lj] = s.kcbot;
                    tile.ktype[lj] = s.ktype;
                    tile.ldcum[lj] = s.ldcum;
                    tile.lscvflag[lj] = s.lscvflag;
                }

                tile.t_u.scatter_tile_f64(sub_off, sub_w, &mt.t_u);
                tile.q_u.scatter_tile_f64(sub_off, sub_w, &mt.q_u);
                tile.l_u.scatter_tile_f64(sub_off, sub_w, &mt.l_u);
                tile.l_rain.scatter_tile_f64(sub_off, sub_w, &mt.l_rain);
                tile.mfu.scatter_tile_f64(sub_off, sub_w, &mt.mfu);
                tile.mfu_s.scatter_tile_f64(sub_off, sub_w, &mt.mfu_s);
                tile.mfu_q.scatter_tile_f64(sub_off, sub_w, &mt.mfu_q);
                tile.mfu_l.scatter_tile_f64(sub_off, sub_w, &mt.mfu_l);
                tile.lude.scatter_tile_f64(sub_off, sub_w, &mt.lude);
                tile.mfude_rate
                    .scatter_tile_f64(sub_off, sub_w, &mt.mfude_rate);
                tile.dmfup.scatter_tile_f64(sub_off, sub_w, &mt.dmfup);
                tile.dmfen.scatter_tile_f64(sub_off, sub_w, &mt.dmfen);
                tile.kine_u.scatter_tile_f64(sub_off, sub_w, &mt.kine_u);
                tile.klab.scatter_tile(sub_off, sub_w, &mt.klab);
                sub_off += sub_w;
            }
        };
        if par {
            let scratch_pool = fullpos_core::streaming::ScratchPool::for_active_threads();
            tiles.into_par_iter().for_each_init(
                || scratch_pool.checkout(|| AscentMicroTileScratch::new(max_micro_cap, nlev)),
                |mt, tile| run_tile(mt, tile),
            );
        } else {
            let mut mt = AscentMicroTileScratch::new(max_micro_cap, nlev);
            for tile in tiles {
                run_tile(&mut mt, tile);
            }
        }
        Ok(())
    })
}

/// Diagnose OpenIFS CY49R1 `CUASCN` convective updraft ascent, entrainment/detrainment
/// (`CUENTR`), and midlevel initiation (`CUBASMCN`) across `(nlev, ncol)` columns.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_convective_ascent_batch_with_constants<T: FullposFloat>(
    t_enh: &[T],
    q_enh: &[T],
    t_en: &[T],
    q_en: &[T],
    q_sen: &[T],
    litot: &[T],
    geom: &[T],
    geom_h: &[T],
    p: &[T],
    p_h: &[T],
    vervel: &[T],
    t_u: &[T],
    q_u: &[T],
    l_u: &[T],
    klab: &[u8],
    w_ubase: &[T],
    mfub: &[T],
    ldcum: &[bool],
    ktype: &[u8],
    kcbot: &[u32],
    kdpl: &[u32],
    ptsphy: f64,
    ldtdkmf: bool,
    ldphylin: bool,
    njkt7: Option<usize>,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    conv_constants: Option<&ConvectionConstants>,
) -> Result<ConvectiveAscentBatch<T>> {
    verify_nlev_min("diagnose_convective_ascent_batch_with_constants", nlev, 4)?;
    let n_full = nlev * ncol;
    let mut out = ConvectiveAscentBatch {
        t_u: vec![T::ZERO; n_full],
        q_u: vec![T::ZERO; n_full],
        l_u: vec![T::ZERO; n_full],
        l_rain: vec![T::ZERO; n_full],
        mfu: vec![T::ZERO; n_full],
        mfu_s: vec![T::ZERO; n_full],
        mfu_q: vec![T::ZERO; n_full],
        mfu_l: vec![T::ZERO; n_full],
        lude: vec![T::ZERO; n_full],
        mfude_rate: vec![T::ZERO; n_full],
        dmfup: vec![T::ZERO; n_full],
        dmfen: vec![T::ZERO; n_full],
        kine_u: vec![T::ZERO; n_full],
        w_mean: vec![T::ZERO; ncol],
        kctop: vec![NO_LEVEL_U32; ncol],
        kcbot: vec![NO_LEVEL_U32; ncol],
        ktype: vec![0_u8; ncol],
        ldcum: vec![false; ncol],
        klab: vec![0_u8; n_full],
        lscvflag: vec![false; ncol],
    };
    diagnose_convective_ascent_batch_into_ref(
        T::as_float_slice(t_enh),
        T::as_float_slice(q_enh),
        T::as_float_slice(t_en),
        T::as_float_slice(q_en),
        T::as_float_slice(q_sen),
        T::as_float_slice(litot),
        T::as_float_slice(geom),
        T::as_float_slice(geom_h),
        T::as_float_slice(p),
        T::as_float_slice(p_h),
        T::as_float_slice(vervel),
        T::as_float_slice(t_u),
        T::as_float_slice(q_u),
        T::as_float_slice(l_u),
        klab,
        T::as_float_slice(w_ubase),
        T::as_float_slice(mfub),
        ldcum,
        ktype,
        kcbot,
        kdpl,
        ptsphy,
        ldtdkmf,
        ldphylin,
        njkt7,
        nlev,
        ncol,
        constants,
        conv_constants,
        T::as_float_slice_mut(&mut out.t_u),
        T::as_float_slice_mut(&mut out.q_u),
        T::as_float_slice_mut(&mut out.l_u),
        T::as_float_slice_mut(&mut out.l_rain),
        T::as_float_slice_mut(&mut out.mfu),
        T::as_float_slice_mut(&mut out.mfu_s),
        T::as_float_slice_mut(&mut out.mfu_q),
        T::as_float_slice_mut(&mut out.mfu_l),
        T::as_float_slice_mut(&mut out.lude),
        T::as_float_slice_mut(&mut out.mfude_rate),
        T::as_float_slice_mut(&mut out.dmfup),
        T::as_float_slice_mut(&mut out.dmfen),
        T::as_float_slice_mut(&mut out.kine_u),
        T::as_float_slice_mut(&mut out.w_mean),
        &mut out.kctop,
        &mut out.kcbot,
        &mut out.ktype,
        &mut out.ldcum,
        &mut out.klab,
        &mut out.lscvflag,
    )?;
    Ok(out)
}

/// Diagnose OpenIFS CY49R1 `CUASCN` convective updraft ascent using default constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_convective_ascent_batch<T: FullposFloat>(
    t_enh: &[T],
    q_enh: &[T],
    t_en: &[T],
    q_en: &[T],
    q_sen: &[T],
    litot: &[T],
    geom: &[T],
    geom_h: &[T],
    p: &[T],
    p_h: &[T],
    vervel: &[T],
    t_u: &[T],
    q_u: &[T],
    l_u: &[T],
    klab: &[u8],
    w_ubase: &[T],
    mfub: &[T],
    ldcum: &[bool],
    ktype: &[u8],
    kcbot: &[u32],
    kdpl: &[u32],
    ptsphy: f64,
    ldtdkmf: bool,
    ldphylin: bool,
    njkt7: Option<usize>,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
) -> Result<ConvectiveAscentBatch<T>> {
    diagnose_convective_ascent_batch_with_constants(
        t_enh, q_enh, t_en, q_en, q_sen, litot, geom, geom_h, p, p_h, vervel, t_u, q_u, l_u, klab,
        w_ubase, mfub, ldcum, ktype, kcbot, kdpl, ptsphy, ldtdkmf, ldphylin, njkt7, nlev, ncol,
        constants, None,
    )
}

// ---------------------------------------------------------------------------
// 2. OpenIFS CY49R1 `CUCCDIA` convective cloud diagnostics for radiation
// ---------------------------------------------------------------------------

/// Batch output for OpenIFS CY49R1 `CUCCDIA` convective cloud radiation diagnostics.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ConvectiveCloudDiagBatch<T> {
    /// Accumulated convective precipitation flux for radiation `PARPRC` [kg m-2 s-1], `(ncol,)`.
    pub arprc: Vec<T>,
    /// 0-based convective cloud top level for radiation `KTOPC`, `(ncol,)`.
    pub ktopc: Vec<u32>,
    /// 0-based convective cloud base level for radiation `KBASEC`, `(ncol,)`.
    pub kbasec: Vec<u32>,
}

/// Diagnose OpenIFS CY49R1 `CUCCDIA` convective cloud top/base and precipitation flux
/// for radiation across `(nlev, ncol)` columns.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_convective_cloud_diag_batch_with_constants<T: FullposFloat>(
    q_u: &[T],
    l_u: &[T],
    mfu: &[T],
    rain: &[T],
    kcbot: &[u32],
    kctop: &[u32],
    ldcum: &[bool],
    arprc_in: Option<&[T]>,
    ktopc_in: Option<&[u32]>,
    kbasec_in: Option<&[u32]>,
    kstep: usize,
    nradfr: usize,
    lecumf: bool,
    leradi: bool,
    ldphylin: bool,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    conv_constants: Option<&ConvectionConstants>,
) -> Result<ConvectiveCloudDiagBatch<T>> {
    verify_nlev_min(
        "diagnose_convective_cloud_diag_batch_with_constants",
        nlev,
        1,
    )?;
    if nradfr == 0 {
        return Err(FullposError::InvalidArgument(
            "diagnose_convective_cloud_diag_batch_with_constants requires nradfr >= 1, got 0"
                .to_string(),
        ));
    }
    let n_full = nlev * ncol;
    verify_all_lens(&[("q_u", q_u), ("l_u", l_u), ("mfu", mfu)], n_full)?;
    verify_len("rain", rain, ncol)?;
    verify_len("kcbot", kcbot, ncol)?;
    verify_len("kctop", kctop, ncol)?;
    verify_len("ldcum", ldcum, ncol)?;
    if let Some(a) = arprc_in {
        verify_len("arprc_in", a, ncol)?;
    }
    if let Some(kt) = ktopc_in {
        verify_len("ktopc_in", kt, ncol)?;
    }
    if let Some(kb) = kbasec_in {
        verify_len("kbasec_in", kb, ncol)?;
    }

    let level_ok = |k: u32| k == NO_LEVEL_U32 || (k as usize) < nlev;
    for (name, levels) in [("kcbot", Some(kcbot)), ("kctop", Some(kctop))] {
        if let Some(bad) = levels.and_then(|s| {
            s.iter()
                .zip(ldcum)
                .find_map(|(&k, &active)| (active && !level_ok(k)).then_some(k))
        }) {
            return Err(FullposError::InvalidArgument(format!(
                "{name} must be a 0-based level < nlev={nlev} (or the no-level sentinel), got {bad}"
            )));
        }
    }
    for (name, levels) in [("ktopc_in", ktopc_in), ("kbasec_in", kbasec_in)] {
        if let Some(bad) = levels.and_then(|s| s.iter().copied().find(|&k| !level_ok(k))) {
            return Err(FullposError::InvalidArgument(format!(
                "{name} must be a 0-based level < nlev={nlev} (or the no-level sentinel), got {bad}"
            )));
        }
    }

    let mut arprc = arprc_in.map_or_else(|| vec![T::ZERO; ncol], |s| s.to_vec());
    let mut ktopc = ktopc_in.map_or_else(|| vec![NO_LEVEL_U32; ncol], |s| s.to_vec());
    let mut kbasec = kbasec_in.map_or_else(|| vec![NO_LEVEL_U32; ncol], |s| s.to_vec());
    if ncol == 0 {
        return Ok(ConvectiveCloudDiagBatch {
            arprc,
            ktopc,
            kbasec,
        });
    }

    dispatch_conv!(constants, conv_constants, |_tc, _cc| {
        let accumulate = !ldphylin && nradfr != 1;
        let run_accum = accumulate && lecumf && leradi && (kstep + 1) % nradfr != 0;
        let run_direct = !accumulate && lecumf;
        let znormr = if accumulate {
            1.0 / (nradfr.saturating_sub(1).max(1) as f64)
        } else {
            1.0
        };

        if run_accum || run_direct {
            let (par, tile_cols) = adaptive_tile_plan(ncol, ncol);
            let run_tile = |(tile_idx, ((ar_tile, kt_tile), kb_tile)): (
                usize,
                ((&mut [T], &mut [u32]), &mut [u32]),
            )| {
                let start = tile_idx * tile_cols;
                for lj in 0..ar_tile.len() {
                    let j = start + lj;
                    if !ldcum[j] {
                        continue;
                    }
                    let ikb_u = kcbot[j];
                    let ikt_u = kctop[j];
                    if ikb_u == NO_LEVEL_U32 || ikt_u == NO_LEVEL_U32 {
                        continue;
                    }
                    let ikb = (ikb_u as usize).min(nlev - 1);
                    let ikt = (ikt_u as usize).min(nlev - 1);
                    let ib_idx = ikb * ncol + j;
                    let it_idx = ikt * ncol + j;
                    let qu_b = q_u[ib_idx].to_f64();
                    let lu_b = l_u[ib_idx].to_f64();
                    let qu_t = q_u[it_idx].to_f64();
                    let zdmfq = mfu[ib_idx].to_f64() * max_nan(qu_b + lu_b - qu_t, qu_b * 0.05);
                    let flux = max_nan(zdmfq, rain[j].to_f64());

                    if run_accum {
                        // `NO_LEVEL_U32` (or an absent array) marks "no accumulated level yet";
                        // level `0` is a valid 0-based cloud top and must not be overwritten.
                        let kb_new = match kbasec_in.map_or(NO_LEVEL_U32, |s| s[j]) {
                            NO_LEVEL_U32 => ikb_u,
                            prev => prev.max(ikb_u),
                        };
                        let kt_new = match ktopc_in.map_or(NO_LEVEL_U32, |s| s[j]) {
                            NO_LEVEL_U32 => ikt_u,
                            prev => prev.min(ikt_u),
                        };
                        let prev = arprc_in.map_or(0.0, |s| s[j].to_f64());
                        kb_tile[lj] = kb_new;
                        kt_tile[lj] = kt_new;
                        ar_tile[lj] = T::from_f64(prev + flux * znormr);
                    } else {
                        kb_tile[lj] = ikb_u;
                        kt_tile[lj] = ikt_u;
                        ar_tile[lj] = T::from_f64(flux);
                    }
                }
            };
            if par {
                arprc
                    .par_chunks_mut(tile_cols)
                    .zip(ktopc.par_chunks_mut(tile_cols))
                    .zip(kbasec.par_chunks_mut(tile_cols))
                    .enumerate()
                    .for_each(run_tile);
            } else {
                arprc
                    .chunks_mut(tile_cols)
                    .zip(ktopc.chunks_mut(tile_cols))
                    .zip(kbasec.chunks_mut(tile_cols))
                    .enumerate()
                    .for_each(run_tile);
            }
        }
        Ok(ConvectiveCloudDiagBatch {
            arprc,
            ktopc,
            kbasec,
        })
    })
}

/// Diagnose OpenIFS CY49R1 `CUCCDIA` convective cloud diagnostics using default constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_convective_cloud_diag_batch<T: FullposFloat>(
    q_u: &[T],
    l_u: &[T],
    mfu: &[T],
    rain: &[T],
    kcbot: &[u32],
    kctop: &[u32],
    ldcum: &[bool],
    arprc_in: Option<&[T]>,
    ktopc_in: Option<&[u32]>,
    kbasec_in: Option<&[u32]>,
    kstep: usize,
    nradfr: usize,
    lecumf: bool,
    leradi: bool,
    ldphylin: bool,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
) -> Result<ConvectiveCloudDiagBatch<T>> {
    diagnose_convective_cloud_diag_batch_with_constants(
        q_u, l_u, mfu, rain, kcbot, kctop, ldcum, arprc_in, ktopc_in, kbasec_in, kstep, nradfr,
        lecumf, leradi, ldphylin, nlev, ncol, constants, None,
    )
}
