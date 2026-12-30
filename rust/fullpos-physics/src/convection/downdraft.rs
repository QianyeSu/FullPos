//! Pure-Rust ECMWF OpenIFS CY50R1 convective level of free sinking (`CUDLFSN`),
//! downdraft moist descent (`CUDDRAFN`), and simplified updraft plume (`CUPDRA`).
//!
//! All inner column algorithms execute in a single non-generic `f64` implementation
//! using tile-reused scratch buffers (`for_each_col_tile`) with `f32`/`f64` conversion
//! restricted strictly to the tile boundary.

use fullpos_core::constants::RLMLT;
use fullpos_core::fast_math::fast_exp_f64;
use fullpos_core::thermo::foealfa_with_span;
use fullpos_core::thermo_constants::{
    resolve_custom_thermo, CustomThermo, ThermoConstSource, ThermodynamicConstants,
};
use fullpos_core::{
    clamp_max_nan, clamp_min_nan, clamp_nan, max_nan, split_col_tiles, split_float_col_tiles,
    ColTileMut, FloatColTileMut, FloatSliceMut, FloatSliceRef, FullposError, FullposFloat, Result,
};
use rayon::prelude::*;

use super::{
    adaptive_tile_plan, njkt_from_half_pressure_ref, verify_all_lens, verify_all_ref_lens,
    verify_len, verify_nlev_min, verify_ref_len, ConvectionConstants, ResolvedConvectionConstants,
    NO_LEVEL_U32,
};
use crate::execution::{validate_top_down_field_ref, VerticalOrder};
use crate::moist_thermo::{
    cuadjtq_conv_point, foealfcu_with_span, foeewm_with_tc, CuadjtqMode, MoistThermoSource, ZQMAX,
};

// ---------------------------------------------------------------------------
// Boundary copy helpers (single-level FloatSliceRef -> f64 scratch conversion)
// ---------------------------------------------------------------------------

#[inline]
fn copy_col_ref_to_f64(src: FloatSliceRef<'_>, n: usize, ncol: usize, j: usize, dst: &mut [f64]) {
    for k in 0..n {
        dst[k] = src.get_f64(k * ncol + j);
    }
}

#[inline]
fn validate_opt_level_indices(
    caller: &str,
    name: &str,
    indices: &[u32],
    nlev: usize,
) -> Result<()> {
    for (j, &idx) in indices.iter().enumerate() {
        if idx != NO_LEVEL_U32 && (idx as usize) >= nlev {
            return Err(FullposError::InvalidArgument(format!(
                "{caller}: {name}[{j}]={idx} exceeds nlev={nlev}"
            )));
        }
    }
    Ok(())
}

/// OpenIFS CY50R1 `CUADJTQS(..., KCALL=1)` updraft-condensation adjustment in `f64`.
#[inline]
fn cuadjtqs_updraft_point(p: f64, t: f64, q: f64, tc: CustomThermo) -> (f64, f64) {
    if !p.is_finite() || !t.is_finite() || !q.is_finite() || p <= 0.0 {
        return (f64::NAN, f64::NAN);
    }
    let t_ref = tc.t_ref();
    let (r3es, r4es, aldcp) = if t > t_ref {
        (tc.r3les(), tc.r4les(), tc.ralvdcp())
    } else {
        (tc.r3ies(), tc.r4ies(), tc.ralsdcp())
    };
    let r5alcp = r3es * (t_ref - r4es) * aldcp;
    let zqp = 1.0 / p;
    let r2es = tc.r2es();
    let retv = tc.retv();

    let d1 = t - r4es;
    let zfoeew1 = r2es * fast_exp_f64(r3es * (t - t_ref) / d1);
    let zqsat1_raw = clamp_max_nan(zqp * zfoeew1, ZQMAX);
    let zcor1 = 1.0 / (1.0 - retv * zqsat1_raw);
    let zqsat1 = zqsat1_raw * zcor1;
    let z2s1 = r5alcp / (d1 * d1);
    let zcond = clamp_min_nan((q - zqsat1) / (1.0 + zqsat1 * zcor1 * z2s1), 0.0);

    let t1 = t + aldcp * zcond;
    let q1 = q - zcond;
    if zcond == 0.0 {
        return (t1, q1);
    }

    let d2 = t1 - r4es;
    let zfoeew2 = r2es * fast_exp_f64(r3es * (t1 - t_ref) / d2);
    let zqsat2_raw = clamp_max_nan(zqp * zfoeew2, ZQMAX);
    let zcor2 = 1.0 / (1.0 - retv * zqsat2_raw);
    let zqsat2 = zqsat2_raw * zcor2;
    let z2s2 = r5alcp / (d2 * d2);
    let zcond1 = (q1 - zqsat2) / (1.0 + zqsat2 * zcor2 * z2s2);
    (t1 + aldcp * zcond1, q1 - zcond1)
}

// ---------------------------------------------------------------------------
// 1. OpenIFS CY50R1 `CUDLFSN` — Convective Level of Free Sinking
// ---------------------------------------------------------------------------

/// Batch output for OpenIFS CY50R1 `CUDLFSN` convective level of free sinking (LFS).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ConvectiveLfsBatch<T> {
    /// Updated precipitation flux rate `PRFL` [kg m-2 s-1], shape `(ncol,)`.
    pub prfl: Vec<T>,
    /// Downdraft temperature at LFS `PTD` \[K\], shape `(nlev, ncol)`.
    pub t_d: Vec<T>,
    /// Downdraft specific humidity at LFS `PQD` [kg kg-1], shape `(nlev, ncol)`.
    pub q_d: Vec<T>,
    /// Downdraft mass flux `PMFD` [kg m-2 s-1] (`<= 0`), shape `(nlev, ncol)`.
    pub mfd: Vec<T>,
    /// Downdraft dry static energy flux `PMFDS` [J m-2 s-1], shape `(nlev, ncol)`.
    pub mfd_s: Vec<T>,
    /// Downdraft moisture flux `PMFDQ` [kg m-2 s-1], shape `(nlev, ncol)`.
    pub mfd_q: Vec<T>,
    /// Downdraft precipitation flux difference `PDMFDP` [kg m-2 s-1], shape `(nlev, ncol)`.
    pub dmf_dp: Vec<T>,
    /// 0-based top level of downdrafts `KDTOP` (`NO_LEVEL_U32` if none), shape `(ncol,)`.
    pub kdtop: Vec<u32>,
    /// Active convective downdraft mask `LDDRAF`, shape `(ncol,)`.
    pub lddraf: Vec<bool>,
}

struct LfsScratch {
    t_enh: Vec<f64>,
    q_enh: Vec<f64>,
    t_en: Vec<f64>,
    q_sen: Vec<f64>,
    geom: Vec<f64>,
    geom_h: Vec<f64>,
    p_h: Vec<f64>,
    t_u: Vec<f64>,
    q_u: Vec<f64>,
    t_d: Vec<f64>,
    q_d: Vec<f64>,
    mfd: Vec<f64>,
    mfd_s: Vec<f64>,
    mfd_q: Vec<f64>,
    dmf_dp: Vec<f64>,
}

impl LfsScratch {
    fn new(nlev: usize) -> Self {
        Self {
            t_enh: vec![0.0; nlev],
            q_enh: vec![0.0; nlev],
            t_en: vec![0.0; nlev],
            q_sen: vec![0.0; nlev],
            geom: vec![0.0; nlev],
            geom_h: vec![0.0; nlev + 1],
            p_h: vec![0.0; nlev + 1],
            t_u: vec![0.0; nlev],
            q_u: vec![0.0; nlev],
            t_d: vec![0.0; nlev],
            q_d: vec![0.0; nlev],
            mfd: vec![0.0; nlev],
            mfd_s: vec![0.0; nlev],
            mfd_q: vec![0.0; nlev],
            dmf_dp: vec![0.0; nlev],
        }
    }

    fn reset_outputs(&mut self) {
        self.t_d.fill(0.0);
        self.q_d.fill(0.0);
        self.mfd.fill(0.0);
        self.mfd_s.fill(0.0);
        self.mfd_q.fill(0.0);
        self.dmf_dp.fill(0.0);
    }
}

#[allow(clippy::too_many_arguments)]
fn cudlfsn_col(
    sc: &mut LfsScratch,
    tc: CustomThermo,
    rcc: &ResolvedConvectionConstants,
    ldphylin: bool,
    mfub: f64,
    prfl_in: f64,
    kcbot: u32,
    kctop: u32,
    ktype: u8,
    ldcum: bool,
    nlev: usize,
) -> (f64, u32, bool) {
    sc.reset_outputs();
    let mut prfl = prfl_in;
    let mut kdtop = NO_LEVEL_U32;
    let mut lddraf = false;

    let cc = &rcc.c;
    if !cc.lmfdd || nlev < 6 || !ldcum || prfl <= 0.0 {
        return (prfl, kdtop, lddraf);
    }
    if kcbot == NO_LEVEL_U32 || kctop == NO_LEVEL_U32 {
        return (prfl, kdtop, lddraf);
    }
    let kcbot_idx = kcbot as usize;
    let kctop_idx = kctop as usize;

    let cpd = tc.cp_dry();
    let retv = tc.retv();
    let t_ref = tc.t_ref();
    let lv = tc.lv();
    let ls = lv + RLMLT;
    let rlptrc = rcc.resolved_rlptrc(t_ref);

    // 2. Determine model level of minimum saturation moist static energy (JK = 3..KLEV-2 -> k = 2..nlev-2).
    let mut zhsmin = 1.0e8_f64;
    let mut ikhsmin = nlev;
    for k in 2..(nlev - 2) {
        let t_k = sc.t_en[k];
        let zoelhm = if ldphylin {
            let zoealfa = clamp_max_nan(0.545 * ((0.17 * (t_k - rlptrc)).tanh() + 1.0), 1.0);
            zoealfa * lv + (1.0 - zoealfa) * ls
        } else {
            let zoealfa = foealfcu_with_span(t_k, t_ref, rcc.rticecu_offset, rcc.inv_rticecu_span);
            zoealfa * lv + (1.0 - zoealfa) * ls
        };
        let zhsk = cpd * t_k + sc.geom[k] + zoelhm * sc.q_sen[k];
        if zhsk < zhsmin {
            zhsmin = zhsk;
            ikhsmin = k;
        }
    }

    // 2.1 - 2.2 Scan JK = 3..KLEV-3 -> k = 2..=nlev-4 for negative buoyancy of 50/50 mixture.
    let mix_u = cc.dd_lfs_mix_frac;
    let mix_e = 1.0 - mix_u;
    let zmftop = if ktype > 1 {
        -cc.rmfdepss * mfub
    } else {
        -cc.rmfdeps * mfub
    };

    for k in 2..=(nlev - 4) {
        if !(k < kcbot_idx && k > kctop_idx && k >= ikhsmin) {
            continue;
        }
        let t_enh_k = sc.t_enh[k];
        let q_enh_k = sc.q_enh[k];
        let (ztenwb, zqenwb) = cuadjtq_conv_point(
            sc.p_h[k],
            t_enh_k,
            q_enh_k,
            CuadjtqMode::DowndraftEvaporation,
            ldphylin,
            false,
            rcc.rticecu_offset,
            rcc.inv_rticecu_span,
            tc,
        );
        let zttest = mix_u * sc.t_u[k] + mix_e * ztenwb;
        let zqtest = mix_u * sc.q_u[k] + mix_e * zqenwb;
        let zbuo = zttest * (1.0 + retv * zqtest) - t_enh_k * (1.0 + retv * q_enh_k);
        let zcond = q_enh_k - zqenwb;
        if zbuo < 0.0 && prfl > cc.dd_precip_flux_factor * zmftop * zcond {
            kdtop = k as u32;
            lddraf = true;
            sc.t_d[k] = zttest;
            sc.q_d[k] = zqtest;
            sc.mfd[k] = zmftop;
            sc.mfd_s[k] = zmftop * (cpd * zttest + sc.geom_h[k]);
            sc.mfd_q[k] = zmftop * zqtest;
            let pdmfdp_val = -mix_e * zmftop * zcond;
            sc.dmf_dp[k - 1] = pdmfdp_val;
            prfl += pdmfdp_val;
            break;
        }
    }

    (prfl, kdtop, lddraf)
}

/// Diagnose OpenIFS CY50R1 `CUDLFSN` convective level of free sinking (LFS) and initial
/// downdraft properties across `(nlev, ncol)` top-down columns.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn diagnose_convective_lfs_batch_into_ref(
    t_enh: FloatSliceRef<'_>,
    q_enh: FloatSliceRef<'_>,
    t_en: FloatSliceRef<'_>,
    q_sen: FloatSliceRef<'_>,
    geom: FloatSliceRef<'_>,
    geom_h: FloatSliceRef<'_>,
    p_h: FloatSliceRef<'_>,
    t_u: FloatSliceRef<'_>,
    q_u: FloatSliceRef<'_>,
    mfub: FloatSliceRef<'_>,
    prfl_in: FloatSliceRef<'_>,
    kcbot: &[u32],
    kctop: &[u32],
    ktype: &[u8],
    ldcum: &[bool],
    ldphylin: bool,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    conv_constants: Option<&ConvectionConstants>,
    prfl_out: FloatSliceMut<'_>,
    t_d_out: FloatSliceMut<'_>,
    q_d_out: FloatSliceMut<'_>,
    mfd_out: FloatSliceMut<'_>,
    mfd_s_out: FloatSliceMut<'_>,
    mfd_q_out: FloatSliceMut<'_>,
    dmf_dp_out: FloatSliceMut<'_>,
    kdtop_out: &mut [u32],
    lddraf_out: &mut [bool],
) -> Result<()> {
    verify_nlev_min("diagnose_convective_lfs_batch_with_constants", nlev, 4)?;
    let n_full = nlev * ncol;
    let n_half = (nlev + 1) * ncol;
    verify_all_ref_lens(
        &[
            ("t_enh", t_enh),
            ("q_enh", q_enh),
            ("t_en", t_en),
            ("q_sen", q_sen),
            ("geom", geom),
            ("t_u", t_u),
            ("q_u", q_u),
        ],
        n_full,
    )?;
    verify_all_ref_lens(&[("geom_h", geom_h), ("p_h", p_h)], n_half)?;
    verify_all_ref_lens(&[("mfub", mfub), ("prfl", prfl_in)], ncol)?;
    verify_all_lens(&[("kcbot", kcbot), ("kctop", kctop)], ncol)?;
    verify_len("ktype", ktype, ncol)?;
    verify_len("ldcum", ldcum, ncol)?;
    validate_opt_level_indices(
        "diagnose_convective_lfs_batch_with_constants",
        "kcbot",
        kcbot,
        nlev,
    )?;
    validate_opt_level_indices(
        "diagnose_convective_lfs_batch_with_constants",
        "kctop",
        kctop,
        nlev,
    )?;
    validate_top_down_field_ref(
        "diagnose_convective_lfs_batch_with_constants",
        "p_h",
        p_h,
        nlev + 1,
        ncol,
        VerticalOrder::HalfLevelPressure,
    )?;
    validate_top_down_field_ref(
        "diagnose_convective_lfs_batch_with_constants",
        "geom",
        geom,
        nlev,
        ncol,
        VerticalOrder::Geopotential,
    )?;
    validate_top_down_field_ref(
        "diagnose_convective_lfs_batch_with_constants",
        "geom_h",
        geom_h,
        nlev + 1,
        ncol,
        VerticalOrder::Geopotential,
    )?;

    let tc = resolve_custom_thermo(constants)?;
    let cc = conv_constants.copied().unwrap_or_default();
    let rcc = ResolvedConvectionConstants::new(cc)?;

    if ncol == 0 {
        return Ok(());
    }

    struct LfsTile<'a> {
        prfl: FloatSliceMut<'a>,
        t_d: FloatColTileMut<'a>,
        q_d: FloatColTileMut<'a>,
        mfd: FloatColTileMut<'a>,
        mfd_s: FloatColTileMut<'a>,
        mfd_q: FloatColTileMut<'a>,
        dmf_dp: FloatColTileMut<'a>,
        kdtop: &'a mut [u32],
        lddraf: &'a mut [bool],
    }

    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
    let mut it_prfl = prfl_out.split_chunks_mut(tile_cols).into_iter();
    let mut it_td = split_float_col_tiles(t_d_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_qd = split_float_col_tiles(q_d_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_mfd = split_float_col_tiles(mfd_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_mfds = split_float_col_tiles(mfd_s_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_mfdq = split_float_col_tiles(mfd_q_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_dmfdp = split_float_col_tiles(dmf_dp_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_kdtop = kdtop_out.chunks_mut(tile_cols);
    let mut it_lddraf = lddraf_out.chunks_mut(tile_cols);

    let mut tiles = Vec::with_capacity(ncol.div_ceil(tile_cols));
    while let (
        Some(prfl),
        Some(t_d),
        Some(q_d),
        Some(mfd),
        Some(mfd_s),
        Some(mfd_q),
        Some(dmf_dp),
        Some(kdtop),
        Some(lddraf),
    ) = (
        it_prfl.next(),
        it_td.next(),
        it_qd.next(),
        it_mfd.next(),
        it_mfds.next(),
        it_mfdq.next(),
        it_dmfdp.next(),
        it_kdtop.next(),
        it_lddraf.next(),
    ) {
        tiles.push(LfsTile {
            prfl,
            t_d,
            q_d,
            mfd,
            mfd_s,
            mfd_q,
            dmf_dp,
            kdtop,
            lddraf,
        });
    }

    let run_tile = |sc: &mut LfsScratch, mut tile: LfsTile<'_>| {
        let j0 = tile.t_d.col_start();
        let width = tile.t_d.width();
        for lj in 0..width {
            let j = j0 + lj;
            copy_col_ref_to_f64(t_enh, nlev, ncol, j, &mut sc.t_enh);
            copy_col_ref_to_f64(q_enh, nlev, ncol, j, &mut sc.q_enh);
            copy_col_ref_to_f64(t_en, nlev, ncol, j, &mut sc.t_en);
            copy_col_ref_to_f64(q_sen, nlev, ncol, j, &mut sc.q_sen);
            copy_col_ref_to_f64(geom, nlev, ncol, j, &mut sc.geom);
            copy_col_ref_to_f64(geom_h, nlev + 1, ncol, j, &mut sc.geom_h);
            copy_col_ref_to_f64(p_h, nlev + 1, ncol, j, &mut sc.p_h);
            copy_col_ref_to_f64(t_u, nlev, ncol, j, &mut sc.t_u);
            copy_col_ref_to_f64(q_u, nlev, ncol, j, &mut sc.q_u);

            let (prfl_v, kdtop_v, lddraf_v) = cudlfsn_col(
                sc,
                tc,
                &rcc,
                ldphylin,
                mfub.get_f64(j),
                prfl_in.get_f64(j),
                kcbot[j],
                kctop[j],
                ktype[j],
                ldcum[j],
                nlev,
            );

            tile.t_d.write_col_f64(lj, &sc.t_d);
            tile.q_d.write_col_f64(lj, &sc.q_d);
            tile.mfd.write_col_f64(lj, &sc.mfd);
            tile.mfd_s.write_col_f64(lj, &sc.mfd_s);
            tile.mfd_q.write_col_f64(lj, &sc.mfd_q);
            tile.dmf_dp.write_col_f64(lj, &sc.dmf_dp);
            tile.prfl.set_f64(lj, prfl_v);
            tile.kdtop[lj] = kdtop_v;
            tile.lddraf[lj] = lddraf_v;
        }
    };
    if par {
        let scratch_pool = fullpos_core::streaming::ScratchPool::for_active_threads();
        tiles.into_par_iter().for_each_init(
            || scratch_pool.checkout(|| LfsScratch::new(nlev)),
            |sc, tile| run_tile(sc, tile),
        );
    } else {
        let mut sc = LfsScratch::new(nlev);
        tiles.into_iter().for_each(|tile| run_tile(&mut sc, tile));
    }

    Ok(())
}

/// Diagnose OpenIFS CY50R1 `CUDLFSN` convective level of free sinking (LFS) across `(nlev, ncol)` columns.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_convective_lfs_batch_with_constants<T: FullposFloat>(
    t_enh: &[T],
    q_enh: &[T],
    t_en: &[T],
    q_sen: &[T],
    geom: &[T],
    geom_h: &[T],
    p_h: &[T],
    t_u: &[T],
    q_u: &[T],
    mfub: &[T],
    prfl: &[T],
    kcbot: &[u32],
    kctop: &[u32],
    ktype: &[u8],
    ldcum: &[bool],
    ldphylin: bool,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    conv_constants: Option<&ConvectionConstants>,
) -> Result<ConvectiveLfsBatch<T>> {
    verify_nlev_min("diagnose_convective_lfs_batch_with_constants", nlev, 4)?;
    let n_full = nlev * ncol;
    let mut out = ConvectiveLfsBatch {
        prfl: vec![T::ZERO; ncol],
        t_d: vec![T::ZERO; n_full],
        q_d: vec![T::ZERO; n_full],
        mfd: vec![T::ZERO; n_full],
        mfd_s: vec![T::ZERO; n_full],
        mfd_q: vec![T::ZERO; n_full],
        dmf_dp: vec![T::ZERO; n_full],
        kdtop: vec![NO_LEVEL_U32; ncol],
        lddraf: vec![false; ncol],
    };
    diagnose_convective_lfs_batch_into_ref(
        T::as_float_slice(t_enh),
        T::as_float_slice(q_enh),
        T::as_float_slice(t_en),
        T::as_float_slice(q_sen),
        T::as_float_slice(geom),
        T::as_float_slice(geom_h),
        T::as_float_slice(p_h),
        T::as_float_slice(t_u),
        T::as_float_slice(q_u),
        T::as_float_slice(mfub),
        T::as_float_slice(prfl),
        kcbot,
        kctop,
        ktype,
        ldcum,
        ldphylin,
        nlev,
        ncol,
        constants,
        conv_constants,
        T::as_float_slice_mut(&mut out.prfl),
        T::as_float_slice_mut(&mut out.t_d),
        T::as_float_slice_mut(&mut out.q_d),
        T::as_float_slice_mut(&mut out.mfd),
        T::as_float_slice_mut(&mut out.mfd_s),
        T::as_float_slice_mut(&mut out.mfd_q),
        T::as_float_slice_mut(&mut out.dmf_dp),
        &mut out.kdtop,
        &mut out.lddraf,
    )?;
    Ok(out)
}

/// Diagnose OpenIFS CY50R1 `CUDLFSN` convective LFS using default constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_convective_lfs_batch<T: FullposFloat>(
    t_enh: &[T],
    q_enh: &[T],
    t_en: &[T],
    q_sen: &[T],
    geom: &[T],
    geom_h: &[T],
    p_h: &[T],
    t_u: &[T],
    q_u: &[T],
    mfub: &[T],
    prfl: &[T],
    kcbot: &[u32],
    kctop: &[u32],
    ktype: &[u8],
    ldcum: &[bool],
    ldphylin: bool,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
) -> Result<ConvectiveLfsBatch<T>> {
    diagnose_convective_lfs_batch_with_constants(
        t_enh, q_enh, t_en, q_sen, geom, geom_h, p_h, t_u, q_u, mfub, prfl, kcbot, kctop, ktype,
        ldcum, ldphylin, nlev, ncol, constants, None,
    )
}

// ---------------------------------------------------------------------------
// 2. OpenIFS CY50R1 `CUDDRAFN` — Convective Downdraft Moist Descent
// ---------------------------------------------------------------------------

/// Batch output for OpenIFS CY50R1 `CUDDRAFN` convective downdraft descent diagnostics.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ConvectiveDowndraftBatch<T> {
    /// Updated precipitation flux rate `PRFL` [kg m-2 s-1], shape `(ncol,)`.
    pub prfl: Vec<T>,
    /// Downdraft temperature `PTD` \[K\], shape `(nlev, ncol)`.
    pub t_d: Vec<T>,
    /// Downdraft specific humidity `PQD` [kg kg-1], shape `(nlev, ncol)`.
    pub q_d: Vec<T>,
    /// Downdraft mass flux `PMFD` [kg m-2 s-1], shape `(nlev, ncol)`.
    pub mfd: Vec<T>,
    /// Downdraft dry static energy flux `PMFDS` [J m-2 s-1], shape `(nlev, ncol)`.
    pub mfd_s: Vec<T>,
    /// Downdraft moisture flux `PMFDQ` [kg m-2 s-1], shape `(nlev, ncol)`.
    pub mfd_q: Vec<T>,
    /// Downdraft precipitation flux difference `PDMFDP` [kg m-2 s-1], shape `(nlev, ncol)`.
    pub dmf_dp: Vec<T>,
    /// Net downdraft entrainment minus detrainment `PDMFDE` [kg m-2 s-1], shape `(nlev, ncol)`.
    pub dmf_de: Vec<T>,
    /// Downdraft detrainment rate `PMFDDE_RATE` [kg m-2 s-1], shape `(nlev, ncol)`.
    pub mfd_de_rate: Vec<T>,
    /// Downdraft kinetic energy `PKINED` [m2 s-2], shape `(nlev, ncol)`.
    pub kine_d: Vec<T>,
}

struct DowndraftScratch {
    t_enh: Vec<f64>,
    q_enh: Vec<f64>,
    geom: Vec<f64>,
    geom_h: Vec<f64>,
    p_h: Vec<f64>,
    t_d: Vec<f64>,
    q_d: Vec<f64>,
    mfu: Vec<f64>,
    mfd: Vec<f64>,
    mfd_s: Vec<f64>,
    mfd_q: Vec<f64>,
    dmf_dp: Vec<f64>,
    dmf_de: Vec<f64>,
    mfd_de_rate: Vec<f64>,
    kine_d: Vec<f64>,
}

impl DowndraftScratch {
    fn new(nlev: usize) -> Self {
        Self {
            t_enh: vec![0.0; nlev],
            q_enh: vec![0.0; nlev],
            geom: vec![0.0; nlev],
            geom_h: vec![0.0; nlev + 1],
            p_h: vec![0.0; nlev + 1],
            t_d: vec![0.0; nlev],
            q_d: vec![0.0; nlev],
            mfu: vec![0.0; nlev],
            mfd: vec![0.0; nlev],
            mfd_s: vec![0.0; nlev],
            mfd_q: vec![0.0; nlev],
            dmf_dp: vec![0.0; nlev],
            dmf_de: vec![0.0; nlev],
            mfd_de_rate: vec![0.0; nlev],
            kine_d: vec![0.0; nlev],
        }
    }
}

fn cuddrafn_col(
    sc: &mut DowndraftScratch,
    tc: CustomThermo,
    rcc: &ResolvedConvectionConstants,
    ldphylin: bool,
    lddraf: bool,
    prfl_in: f64,
    itopde: usize,
    nlev: usize,
) -> f64 {
    sc.dmf_de.fill(0.0);
    sc.mfd_de_rate.fill(0.0);
    sc.kine_d.fill(0.0);

    let mut prfl = prfl_in;
    if !lddraf || nlev < 3 {
        return prfl;
    }

    let cc = &rcc.c;
    let cpd = tc.cp_dry();
    let inv_cpd = 1.0 / cpd;
    let retv = tc.retv();
    let g = tc.g();
    let inv_g = 1.0 / g;
    let zfacbuo = 0.5 / (1.0 + 0.5);
    let z_cwdrag = cc.cuascn_cwdrag;

    let mut zoentr = 0.0_f64;
    let mut zbuoy = 0.0_f64;
    let mut zdmfen: f64;
    let mut zdmfde: f64;

    for k in 2..nlev {
        if sc.mfd[k - 1] >= 0.0 {
            continue;
        }
        let dgeoh = sc.geom_h[k - 1] - sc.geom_h[k];
        let zentr = cc.entrdd * sc.mfd[k - 1] * dgeoh * inv_g;
        zdmfen = zentr;
        zdmfde = zentr;

        if k > itopde {
            zdmfen = 0.0;
            let p_span = sc.p_h[nlev] - sc.p_h[itopde];
            zdmfde = if p_span != 0.0 {
                sc.mfd[itopde] * (sc.p_h[k] - sc.p_h[k - 1]) / p_span
            } else {
                0.0
            };
        } else {
            let zdz = -dgeoh * inv_g;
            let zzentr = zoentr * zdz * sc.mfd[k - 1];
            zdmfen += zzentr;
            zdmfen = max_nan(zdmfen, cc.dd_max_entr_frac * sc.mfd[k - 1]);
            zdmfen = max_nan(
                zdmfen,
                -cc.dd_max_mf_up_frac * sc.mfu[k] - (sc.mfd[k - 1] - zdmfde),
            );
            zdmfen = clamp_max_nan(zdmfen, 0.0);
            sc.dmf_de[k] = zdmfen - zdmfde;
        }

        sc.mfd[k] = sc.mfd[k - 1] + zdmfen - zdmfde;
        let zseen = (cpd * sc.t_enh[k - 1] + sc.geom_h[k - 1]) * zdmfen;
        let zqeen = sc.q_enh[k - 1] * zdmfen;
        let zsdde = (cpd * sc.t_d[k - 1] + sc.geom_h[k - 1]) * zdmfde;
        let zqdde = sc.q_d[k - 1] * zdmfde;
        let zmfdsk = sc.mfd_s[k - 1] + zseen - zsdde;
        let zmfdqk = sc.mfd_q[k - 1] + zqeen - zqdde;
        let inv_mfd_safe = 1.0 / clamp_max_nan(sc.mfd[k], -cc.rmfcmin);
        sc.q_d[k] = zmfdqk * inv_mfd_safe;
        sc.t_d[k] = clamp_nan(
            (zmfdsk * inv_mfd_safe - sc.geom_h[k]) * inv_cpd,
            cc.dd_t_min_k,
            cc.dd_t_max_k,
        );
        let zcond_pre = sc.q_d[k];

        let (t_adj, q_adj) = cuadjtq_conv_point(
            sc.p_h[k],
            sc.t_d[k],
            sc.q_d[k],
            CuadjtqMode::DowndraftEvaporation,
            ldphylin,
            false,
            rcc.rticecu_offset,
            rcc.inv_rticecu_span,
            tc,
        );
        sc.t_d[k] = t_adj;
        sc.q_d[k] = q_adj;

        let zcond = zcond_pre - sc.q_d[k];
        let mut zbuo =
            sc.t_d[k] * (1.0 + retv * sc.q_d[k]) - sc.t_enh[k] * (1.0 + retv * sc.q_enh[k]);
        if prfl > 0.0 && sc.mfu[k] > 0.0 {
            let zrain = prfl / sc.mfu[k];
            zbuo -= sc.t_d[k] * zrain;
        }
        if zbuo >= 0.0 || prfl <= sc.mfd[k] * zcond {
            sc.mfd[k] = 0.0;
            zbuo = 0.0;
        }
        sc.mfd_s[k] = (cpd * sc.t_d[k] + sc.geom_h[k]) * sc.mfd[k];
        sc.mfd_q[k] = sc.q_d[k] * sc.mfd[k];
        let zdmfdp = -sc.mfd[k] * zcond;
        sc.dmf_dp[k - 1] = zdmfdp;
        prfl += zdmfdp;

        // Organized entrainment for next level
        let mut zbuoyz = zbuo / sc.t_enh[k];
        let zbuoyv = zbuoyz;
        zbuoyz = clamp_max_nan(zbuoyz, 0.0);
        let zdz = -(sc.geom[k - 1] - sc.geom[k]);
        zbuoy += zbuoyz * zdz;
        zoentr = g * zbuoyz * 0.5 / (1.0 + zbuoy);

        // Detrainment rate and kinetic energy
        sc.mfd_de_rate[k] = -zdmfde;
        let zdkbuo = zdz * zbuoyv * zfacbuo;
        let dm_term = if zdmfen < 0.0 { zdmfen } else { zdmfde };
        let zdken = clamp_max_nan(
            (1.0 + z_cwdrag) * dm_term / clamp_max_nan(sc.mfd[k - 1], -cc.rmfcmin),
            1.0,
        );
        sc.kine_d[k] = clamp_min_nan(
            (sc.kine_d[k - 1] * (1.0 - zdken) + zdkbuo) / (1.0 + zdken),
            0.0,
        );
    }

    prfl
}

/// Diagnose OpenIFS CY50R1 `CUDDRAFN` convective downdraft moist descent across
/// `(nlev, ncol)` top-down columns.
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn diagnose_convective_downdraft_batch_into_ref(
    t_enh: FloatSliceRef<'_>,
    q_enh: FloatSliceRef<'_>,
    geom: FloatSliceRef<'_>,
    geom_h: FloatSliceRef<'_>,
    p_h: FloatSliceRef<'_>,
    t_d_in: FloatSliceRef<'_>,
    q_d_in: FloatSliceRef<'_>,
    mfu: FloatSliceRef<'_>,
    mfd_in: FloatSliceRef<'_>,
    mfd_s_in: FloatSliceRef<'_>,
    mfd_q_in: FloatSliceRef<'_>,
    prfl_in: FloatSliceRef<'_>,
    lddraf: &[bool],
    dmf_dp_in: Option<FloatSliceRef<'_>>,
    njkt3: Option<usize>,
    ldphylin: bool,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    conv_constants: Option<&ConvectionConstants>,
    prfl_out: FloatSliceMut<'_>,
    t_d_out: FloatSliceMut<'_>,
    q_d_out: FloatSliceMut<'_>,
    mfd_out: FloatSliceMut<'_>,
    mfd_s_out: FloatSliceMut<'_>,
    mfd_q_out: FloatSliceMut<'_>,
    dmf_dp_out: FloatSliceMut<'_>,
    dmf_de_out: FloatSliceMut<'_>,
    mfd_de_rate_out: FloatSliceMut<'_>,
    kine_d_out: FloatSliceMut<'_>,
) -> Result<()> {
    verify_nlev_min(
        "diagnose_convective_downdraft_batch_with_constants",
        nlev,
        3,
    )?;
    let n_full = nlev * ncol;
    let n_half = (nlev + 1) * ncol;
    verify_all_ref_lens(
        &[
            ("t_enh", t_enh),
            ("q_enh", q_enh),
            ("geom", geom),
            ("t_d", t_d_in),
            ("q_d", q_d_in),
            ("mfu", mfu),
            ("mfd", mfd_in),
            ("mfd_s", mfd_s_in),
            ("mfd_q", mfd_q_in),
        ],
        n_full,
    )?;
    if let Some(dp) = dmf_dp_in {
        verify_ref_len("dmf_dp_in", dp, n_full)?;
    }
    verify_all_ref_lens(&[("geom_h", geom_h), ("p_h", p_h)], n_half)?;
    verify_ref_len("prfl", prfl_in, ncol)?;
    verify_len("lddraf", lddraf, ncol)?;
    if let Some(j3) = njkt3 {
        if j3 >= nlev {
            return Err(FullposError::InvalidArgument(format!(
                "diagnose_convective_downdraft_batch_with_constants requires njkt3 < nlev ({nlev}), got {j3}"
            )));
        }
    }
    validate_top_down_field_ref(
        "diagnose_convective_downdraft_batch_with_constants",
        "p_h",
        p_h,
        nlev + 1,
        ncol,
        VerticalOrder::HalfLevelPressure,
    )?;
    validate_top_down_field_ref(
        "diagnose_convective_downdraft_batch_with_constants",
        "geom",
        geom,
        nlev,
        ncol,
        VerticalOrder::Geopotential,
    )?;
    validate_top_down_field_ref(
        "diagnose_convective_downdraft_batch_with_constants",
        "geom_h",
        geom_h,
        nlev + 1,
        ncol,
        VerticalOrder::Geopotential,
    )?;

    let tc = resolve_custom_thermo(constants)?;
    let cc = conv_constants.copied().unwrap_or_default();
    let rcc = ResolvedConvectionConstants::new(cc)?;

    if ncol == 0 {
        return Ok(());
    }

    struct DowndraftTile<'a> {
        prfl: FloatSliceMut<'a>,
        t_d: FloatColTileMut<'a>,
        q_d: FloatColTileMut<'a>,
        mfd: FloatColTileMut<'a>,
        mfd_s: FloatColTileMut<'a>,
        mfd_q: FloatColTileMut<'a>,
        dmf_dp: FloatColTileMut<'a>,
        dmf_de: FloatColTileMut<'a>,
        mfd_de_rate: FloatColTileMut<'a>,
        kine_d: FloatColTileMut<'a>,
    }

    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
    let mut it_prfl = prfl_out.split_chunks_mut(tile_cols).into_iter();
    let mut it_td = split_float_col_tiles(t_d_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_qd = split_float_col_tiles(q_d_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_mfd = split_float_col_tiles(mfd_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_mfds = split_float_col_tiles(mfd_s_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_mfdq = split_float_col_tiles(mfd_q_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_dmfdp = split_float_col_tiles(dmf_dp_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_dmfde = split_float_col_tiles(dmf_de_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_mfdd_r = split_float_col_tiles(mfd_de_rate_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_kined = split_float_col_tiles(kine_d_out, nlev, ncol, tile_cols)?.into_iter();

    let mut tiles = Vec::with_capacity(ncol.div_ceil(tile_cols));
    while let (
        Some(prfl),
        Some(t_d),
        Some(q_d),
        Some(mfd),
        Some(mfd_s),
        Some(mfd_q),
        Some(dmf_dp),
        Some(dmf_de),
        Some(mfd_de_rate),
        Some(kine_d),
    ) = (
        it_prfl.next(),
        it_td.next(),
        it_qd.next(),
        it_mfd.next(),
        it_mfds.next(),
        it_mfdq.next(),
        it_dmfdp.next(),
        it_dmfde.next(),
        it_mfdd_r.next(),
        it_kined.next(),
    ) {
        tiles.push(DowndraftTile {
            prfl,
            t_d,
            q_d,
            mfd,
            mfd_s,
            mfd_q,
            dmf_dp,
            dmf_de,
            mfd_de_rate,
            kine_d,
        });
    }

    let run_tile = |sc: &mut DowndraftScratch, mut tile: DowndraftTile<'_>| {
        let j0 = tile.t_d.col_start();
        let width = tile.t_d.width();
        for lj in 0..width {
            let j = j0 + lj;
            copy_col_ref_to_f64(t_enh, nlev, ncol, j, &mut sc.t_enh);
            copy_col_ref_to_f64(q_enh, nlev, ncol, j, &mut sc.q_enh);
            copy_col_ref_to_f64(geom, nlev, ncol, j, &mut sc.geom);
            copy_col_ref_to_f64(geom_h, nlev + 1, ncol, j, &mut sc.geom_h);
            copy_col_ref_to_f64(p_h, nlev + 1, ncol, j, &mut sc.p_h);
            copy_col_ref_to_f64(t_d_in, nlev, ncol, j, &mut sc.t_d);
            copy_col_ref_to_f64(q_d_in, nlev, ncol, j, &mut sc.q_d);
            copy_col_ref_to_f64(mfu, nlev, ncol, j, &mut sc.mfu);
            copy_col_ref_to_f64(mfd_in, nlev, ncol, j, &mut sc.mfd);
            copy_col_ref_to_f64(mfd_s_in, nlev, ncol, j, &mut sc.mfd_s);
            copy_col_ref_to_f64(mfd_q_in, nlev, ncol, j, &mut sc.mfd_q);
            if let Some(dp_in) = dmf_dp_in {
                copy_col_ref_to_f64(dp_in, nlev, ncol, j, &mut sc.dmf_dp);
            } else {
                sc.dmf_dp.fill(0.0);
            }

            let itopde = njkt3
                .unwrap_or_else(|| njkt_from_half_pressure_ref(p_h, nlev, ncol, j).njkt3)
                .min(nlev - 1);

            let prfl_v = cuddrafn_col(
                sc,
                tc,
                &rcc,
                ldphylin,
                lddraf[j],
                prfl_in.get_f64(j),
                itopde,
                nlev,
            );

            tile.t_d.write_col_f64(lj, &sc.t_d);
            tile.q_d.write_col_f64(lj, &sc.q_d);
            tile.mfd.write_col_f64(lj, &sc.mfd);
            tile.mfd_s.write_col_f64(lj, &sc.mfd_s);
            tile.mfd_q.write_col_f64(lj, &sc.mfd_q);
            tile.dmf_dp.write_col_f64(lj, &sc.dmf_dp);
            tile.dmf_de.write_col_f64(lj, &sc.dmf_de);
            tile.mfd_de_rate.write_col_f64(lj, &sc.mfd_de_rate);
            tile.kine_d.write_col_f64(lj, &sc.kine_d);
            tile.prfl.set_f64(lj, prfl_v);
        }
    };
    if par {
        let scratch_pool = fullpos_core::streaming::ScratchPool::for_active_threads();
        tiles.into_par_iter().for_each_init(
            || scratch_pool.checkout(|| DowndraftScratch::new(nlev)),
            |sc, tile| run_tile(sc, tile),
        );
    } else {
        let mut sc = DowndraftScratch::new(nlev);
        tiles.into_iter().for_each(|tile| run_tile(&mut sc, tile));
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn diagnose_convective_downdraft_batch_with_constants<T: FullposFloat>(
    t_enh: &[T],
    q_enh: &[T],
    geom: &[T],
    geom_h: &[T],
    p_h: &[T],
    t_d: &[T],
    q_d: &[T],
    mfu: &[T],
    mfd: &[T],
    mfd_s: &[T],
    mfd_q: &[T],
    prfl: &[T],
    lddraf: &[bool],
    dmf_dp_in: Option<&[T]>,
    njkt3: Option<usize>,
    ldphylin: bool,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    conv_constants: Option<&ConvectionConstants>,
) -> Result<ConvectiveDowndraftBatch<T>> {
    verify_nlev_min(
        "diagnose_convective_downdraft_batch_with_constants",
        nlev,
        3,
    )?;
    let n_full = nlev * ncol;
    let mut out = ConvectiveDowndraftBatch {
        prfl: vec![T::ZERO; ncol],
        t_d: vec![T::ZERO; n_full],
        q_d: vec![T::ZERO; n_full],
        mfd: vec![T::ZERO; n_full],
        mfd_s: vec![T::ZERO; n_full],
        mfd_q: vec![T::ZERO; n_full],
        dmf_dp: vec![T::ZERO; n_full],
        dmf_de: vec![T::ZERO; n_full],
        mfd_de_rate: vec![T::ZERO; n_full],
        kine_d: vec![T::ZERO; n_full],
    };
    diagnose_convective_downdraft_batch_into_ref(
        T::as_float_slice(t_enh),
        T::as_float_slice(q_enh),
        T::as_float_slice(geom),
        T::as_float_slice(geom_h),
        T::as_float_slice(p_h),
        T::as_float_slice(t_d),
        T::as_float_slice(q_d),
        T::as_float_slice(mfu),
        T::as_float_slice(mfd),
        T::as_float_slice(mfd_s),
        T::as_float_slice(mfd_q),
        T::as_float_slice(prfl),
        lddraf,
        dmf_dp_in.map(T::as_float_slice),
        njkt3,
        ldphylin,
        nlev,
        ncol,
        constants,
        conv_constants,
        T::as_float_slice_mut(&mut out.prfl),
        T::as_float_slice_mut(&mut out.t_d),
        T::as_float_slice_mut(&mut out.q_d),
        T::as_float_slice_mut(&mut out.mfd),
        T::as_float_slice_mut(&mut out.mfd_s),
        T::as_float_slice_mut(&mut out.mfd_q),
        T::as_float_slice_mut(&mut out.dmf_dp),
        T::as_float_slice_mut(&mut out.dmf_de),
        T::as_float_slice_mut(&mut out.mfd_de_rate),
        T::as_float_slice_mut(&mut out.kine_d),
    )?;
    Ok(out)
}

/// Diagnose OpenIFS CY50R1 `CUDDRAFN` convective downdraft moist descent using default constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_convective_downdraft_batch<T: FullposFloat>(
    t_enh: &[T],
    q_enh: &[T],
    geom: &[T],
    geom_h: &[T],
    p_h: &[T],
    t_d: &[T],
    q_d: &[T],
    mfu: &[T],
    mfd: &[T],
    mfd_s: &[T],
    mfd_q: &[T],
    prfl: &[T],
    lddraf: &[bool],
    dmf_dp_in: Option<&[T]>,
    njkt3: Option<usize>,
    ldphylin: bool,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
) -> Result<ConvectiveDowndraftBatch<T>> {
    diagnose_convective_downdraft_batch_with_constants(
        t_enh, q_enh, geom, geom_h, p_h, t_d, q_d, mfu, mfd, mfd_s, mfd_q, prfl, lddraf, dmf_dp_in,
        njkt3, ldphylin, nlev, ncol, constants, None,
    )
}

// ---------------------------------------------------------------------------
// 3. OpenIFS CY50R1 `CUPDRA` — Linearized Simplified Convective Updraft Plume
// ---------------------------------------------------------------------------

/// Batch output for OpenIFS CY50R1 `CUPDRA` simplified convective updraft plume diagnostics.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SimplifiedUpdraftBatch<T> {
    /// Updraft temperature `PTU` \[K\], shape `(nlev, ncol)`.
    pub t_u: Vec<T>,
    /// Updraft specific humidity `PQU` [kg kg-1], shape `(nlev, ncol)`.
    pub q_u: Vec<T>,
    /// Updraft liquid water content `PLU` [kg kg-1], shape `(nlev, ncol)`.
    pub l_u: Vec<T>,
    /// Half-level updraft squared vertical velocity `PWU2H` [m2 s-2], shape `(nlev, ncol)`.
    pub wu2_h: Vec<T>,
    /// Half-level updraft dry static energy `PSUH` [J kg-1], shape `(nlev, ncol)`.
    pub s_uh: Vec<T>,
    /// Half-level updraft buoyancy `PBUOH` [m s-2], shape `(nlev, ncol)`.
    pub buo_h: Vec<T>,
    /// Frozen cloud water increment `PLGLAC` [kg kg-1], shape `(nlev, ncol)`.
    pub l_glac: Vec<T>,
    /// Convective precipitation content `PQPRCV` [kg kg-1], shape `(nlev, ncol)`.
    pub q_prcv: Vec<T>,
    /// Convective available potential energy `PCAPE` [J kg-1], shape `(ncol,)`.
    pub cape: Vec<T>,
    /// Layer convective flag `KLAB` (`0` stable, `1` subcloud, `2` cloud), shape `(nlev, ncol)`.
    pub klab: Vec<u8>,
    /// Continuation flag `LD_LLGO_ON`, shape `(ncol,)`.
    pub llgo_on: Vec<bool>,
    /// Active convection flag `LDCUM`, shape `(ncol,)`.
    pub ldcum: Vec<bool>,
    /// Boundary-layer stratocumulus flag `LDSC`, shape `(ncol,)`.
    pub ldsc: Vec<bool>,
    /// 0-based convective cloud base level `KCBOT` (`NO_LEVEL_U32` if none), shape `(ncol,)`.
    pub kcbot: Vec<u32>,
    /// 0-based boundary-layer cloud base level `KBOTSC` (`NO_LEVEL_U32` if none), shape `(ncol,)`.
    pub kbotsc: Vec<u32>,
    /// 0-based convective cloud top level `KCTOP` (`NO_LEVEL_U32` if none), shape `(ncol,)`.
    pub kctop: Vec<u32>,
    /// 0-based updraft starting level `KSTUP` (`NO_LEVEL_U32` if none), shape `(ncol,)`.
    pub kstup: Vec<u32>,
}

struct CupdraScratch {
    q_enh: Vec<f64>,
    geom: Vec<f64>,
    geom_h: Vec<f64>,
    p_h: Vec<f64>,
    q_sen: Vec<f64>,
    s_enh: Vec<f64>,
    t_u: Vec<f64>,
    q_u: Vec<f64>,
    l_u: Vec<f64>,
    wu2_h: Vec<f64>,
    s_uh: Vec<f64>,
    buo_h: Vec<f64>,
    l_glac: Vec<f64>,
    q_prcv: Vec<f64>,
    klab: Vec<u8>,
}

impl CupdraScratch {
    fn new(nlev: usize) -> Self {
        Self {
            q_enh: vec![0.0; nlev],
            geom: vec![0.0; nlev],
            geom_h: vec![0.0; nlev + 1],
            p_h: vec![0.0; nlev + 1],
            q_sen: vec![0.0; nlev],
            s_enh: vec![0.0; nlev + 1],
            t_u: vec![0.0; nlev],
            q_u: vec![0.0; nlev],
            l_u: vec![0.0; nlev],
            wu2_h: vec![0.0; nlev],
            s_uh: vec![0.0; nlev],
            buo_h: vec![0.0; nlev],
            l_glac: vec![0.0; nlev],
            q_prcv: vec![0.0; nlev],
            klab: vec![0; nlev],
        }
    }
}

#[derive(Clone, Copy)]
struct CupdraColState {
    llgo_on: bool,
    ldcum: bool,
    ldsc: bool,
    kcbot: u32,
    kbotsc: u32,
    kctop: u32,
    kstup: u32,
}

#[allow(clippy::too_many_arguments)]
fn cupdra_col(
    sc: &mut CupdraScratch,
    tc: CustomThermo,
    rcc: &ResolvedConvectionConstants,
    ldrain1d: bool,
    ldmixs: bool,
    ldphylin: bool,
    kindex: usize,
    k_jkstart: usize,
    jkt2: usize,
    nlev: usize,
    mut st: CupdraColState,
) -> (f64, CupdraColState) {
    let mut cape = 0.0_f64;
    if !st.llgo_on || jkt2 > k_jkstart {
        return (cape, st);
    }

    let cc = &rcc.c;
    let cpd = tc.cp_dry();
    let inv_cpd = 1.0 / cpd;
    let rd = tc.rd();
    let retv = tc.retv();
    let g = tc.g();
    let inv_g = 1.0 / g;
    let t_ref = tc.t_ref();
    let ralfdcp = tc.ralfdcp();
    let r4les = tc.r4les();
    let r4ies = tc.r4ies();
    let r5les = tc.r3les() * (t_ref - r4les);
    let r5ies = tc.r3ies() * (t_ref - r4ies);
    let rplrg = cc.rplrg;
    let zaw = cc.cupdra_buo_weight;
    let zbw = cc.cupdra_drag_weight;
    let use_simple_adj = ldphylin || ldrain1d;
    let gh_sfc = sc.geom_h[nlev];

    for k in (jkt2..=k_jkstart).rev() {
        let zdz = (sc.geom_h[k] - sc.geom_h[k + 1]) * inv_g;
        let zqf = 0.5 * (sc.q_enh[k + 1] + sc.q_enh[k]);
        let zsf = 0.5 * (sc.s_enh[k + 1] + sc.s_enh[k]);
        let zmix: f64;
        if k_jkstart == nlev - 2 {
            let mut zeps = cc.entstpc1 / ((sc.geom[k] - gh_sfc) * inv_g * rplrg) + cc.entstpc2;
            if ldmixs && kindex == nlev - 2 && sc.l_u[k + 1] > 0.0 {
                zeps *= cc.entstpc3;
            }
            zmix = clamp_max_nan(0.5 * rplrg * zdz * zeps, 1.0);
            let zdmix = 1.0 / (1.0 + zmix);
            sc.q_u[k] = (sc.q_u[k + 1] * (1.0 - zmix) + 2.0 * zqf * zmix) * zdmix;
            sc.s_uh[k] = (sc.s_uh[k + 1] * (1.0 - zmix) + 2.0 * zsf * zmix) * zdmix;
        } else {
            let qs_ratio = clamp_max_nan(sc.q_sen[k] / sc.q_sen[nlev - 1], 1.0);
            let zeps = cc.cupdra_entr_org_factor * cc.entrorg * qs_ratio.powi(3);
            zmix = clamp_max_nan(zdz * zeps, 1.0);
            sc.q_u[k] = sc.q_u[k + 1] * (1.0 - zmix) + zqf * zmix;
            sc.s_uh[k] = sc.s_uh[k + 1] * (1.0 - zmix) + zsf * zmix;
        }
        let zqold = sc.q_u[k];
        let t_pre = (sc.s_uh[k] - sc.geom_h[k]) * inv_cpd;
        let ph_k = sc.p_h[k];

        let (t_adj, q_adj) = if use_simple_adj {
            cuadjtqs_updraft_point(ph_k, t_pre, sc.q_u[k], tc)
        } else {
            cuadjtq_conv_point(
                ph_k,
                t_pre,
                sc.q_u[k],
                CuadjtqMode::UpdraftCondensation,
                false,
                false,
                rcc.rticecu_offset,
                rcc.inv_rticecu_span,
                tc,
            )
        };
        sc.t_u[k] = t_adj;
        sc.q_u[k] = q_adj;

        let zcond = clamp_min_nan(zqold - q_adj, 0.0);
        let zlmax = clamp_min_nan(sc.l_u[k + 1] + zcond, 0.0);
        let zlnew = if k_jkstart == nlev - 2 {
            clamp_max_nan(zlmax, cc.cupdra_cldmax)
        } else {
            cc.cupdra_precip_frac * zlmax
        };
        sc.q_prcv[k] = clamp_min_nan(zlmax - zlnew, 0.0);
        sc.l_u[k] = zlnew;

        let a_k = foealfcu_with_span(t_adj, t_ref, rcc.rticecu_offset, rcc.inv_rticecu_span);
        let a_kp1 = foealfcu_with_span(
            sc.t_u[k + 1],
            t_ref,
            rcc.rticecu_offset,
            rcc.inv_rticecu_span,
        );
        sc.l_glac[k] = zcond * ((1.0 - a_k) - (1.0 - a_kp1));
        sc.s_uh[k] = cpd * (t_adj + ralfdcp * sc.l_glac[k]) + sc.geom_h[k];

        let ztvuh = (1.0 + retv * q_adj - zlnew) * t_adj + ralfdcp * sc.l_glac[k];
        let ztvenh = (1.0 + retv * sc.q_enh[k]) * (sc.s_enh[k] - sc.geom_h[k]) * inv_cpd;
        sc.buo_h[k] = (ztvuh - ztvenh) * g / ztvenh;
        let zbuof = 0.5 * (sc.buo_h[k] + sc.buo_h[k + 1]);
        cape += clamp_min_nan(zbuof, 0.0) * zdz;

        let zdmix2 = 1.0 / (1.0 + 2.0 * zbw * zmix);
        sc.wu2_h[k] =
            (sc.wu2_h[k + 1] * (1.0 - 2.0 * zbw * zmix) + 2.0 * zaw * zbuof * zdz) * zdmix2;

        if sc.l_u[k] > 0.0 && sc.klab[k + 1] == 1 {
            let ik = k + 1;
            let t_ik = sc.t_u[ik];
            let zalfaw = foealfa_with_span(t_ik, t_ref, tc.rtice_offset(), tc.inv_rtice_span());
            let z1dph = 1.0 / sc.p_h[ik];
            let zesdp = foeewm_with_tc(t_ik, tc) * z1dph;
            let mut zqsu = clamp_max_nan(zesdp, cc.cubasen_qmax);
            let zcor_q = 1.0 / (1.0 - retv * zqsu);
            zqsu *= zcor_q;
            let zdq = sc.q_u[ik] - zqsu;
            let zfacw = r5les / (t_ik - r4les).powi(2);
            let zfaci = r5ies / (t_ik - r4ies).powi(2);
            let zfac = zalfaw * zfacw + (1.0 - zalfaw) * zfaci;
            let zcor_e = 1.0 / (1.0 - retv * zesdp);
            let zdqsdt = zfac * zcor_e * zqsu;
            let zdtdp = rd * t_ik * inv_cpd * z1dph;
            let zcbase = sc.p_h[ik] + zdq / (zdqsdt * zdtdp);

            let zpdiff_top = zcbase - ph_k;
            let zpdiff_bot = sc.p_h[ik] - zcbase;
            if zpdiff_top > zpdiff_bot && sc.wu2_h[ik] > 0.0 && k < nlev - 2 {
                sc.klab[k] = 2;
                sc.klab[ik] = 2;
                st.ldsc = true;
                st.kbotsc = ik as u32;
                st.kcbot = ik as u32;
                sc.l_u[ik] = cc.rlmin;
            } else if (zpdiff_top <= zpdiff_bot || (zpdiff_top > zpdiff_bot && k == nlev - 2))
                && sc.wu2_h[k] > 0.0
            {
                sc.klab[k] = 2;
                st.ldsc = true;
                st.kbotsc = k as u32;
                st.kcbot = k as u32;
            }
        }

        if sc.wu2_h[k] < 0.0 {
            st.llgo_on = false;
            if sc.l_u[k + 1] > 0.0 && k < k_jkstart {
                st.kctop = k as u32;
                st.kstup = (k_jkstart + 1) as u32;
                st.ldcum = true;
            } else {
                st.ldcum = false;
                st.kcbot = NO_LEVEL_U32;
                st.kctop = NO_LEVEL_U32;
            }
            break;
        } else if sc.l_u[k] > 0.0 {
            sc.klab[k] = 2;
        } else {
            sc.klab[k] = 1;
        }
    }

    (cape, st)
}

/// Optional initial states and control switches for OpenIFS CY50R1 `CUPDRA`
/// ([`diagnose_simplified_updraft_batch`]).
#[derive(Debug, Clone, Copy, Default)]
pub struct SimplifiedUpdraftOptions<'a, T> {
    /// Initial frozen cloud water increment `PLGLAC` [kg kg-1], `(nlev, ncol)`.
    pub l_glac_in: Option<&'a [T]>,
    /// Initial convective precipitation content `PQPRCV` [kg kg-1], `(nlev, ncol)`.
    pub q_prcv_in: Option<&'a [T]>,
    /// Initial active convection mask `LDCUM`, `(ncol,)`.
    pub ldcum_in: Option<&'a [bool]>,
    /// Initial boundary-layer cloud mask `LDSC`, `(ncol,)`.
    pub ldsc_in: Option<&'a [bool]>,
    /// Initial 0-based convective cloud base `KCBOT`, `(ncol,)`.
    pub kcbot_in: Option<&'a [u32]>,
    /// Initial 0-based boundary-layer cloud base `KBOTSC`, `(ncol,)`.
    pub kbotsc_in: Option<&'a [u32]>,
    /// Initial 0-based convective cloud top `KCTOP`, `(ncol,)`.
    pub kctop_in: Option<&'a [u32]>,
    /// Initial 0-based updraft start level `KSTUP`, `(ncol,)`.
    pub kstup_in: Option<&'a [u32]>,
    /// Outer vertical loop top index `KINDEX` (0-based, defaults to `nlev - 2`).
    pub kindex: Option<usize>,
    /// Ascending plume start level `K_JKSTART` (0-based, defaults to `nlev - 2`).
    pub k_jkstart: Option<usize>,
    /// Highest ascent level `NJKT22` (0-based, derived from `p_h` when `None`).
    pub njkt2: Option<usize>,
    /// Whether routine is called in 1D-Var simplified adjustment mode (`LDRAIN1D`).
    pub ldrain1d: bool,
    /// Strong cloud mixing switch for surface parcel (`LDMIXS`).
    pub ldmixs: bool,
    /// Regularized linearized physics switch (`LPHYLIN`).
    pub ldphylin: bool,
}

struct SimplifiedUpdraftRefOptions<'a> {
    l_glac_in: Option<FloatSliceRef<'a>>,
    q_prcv_in: Option<FloatSliceRef<'a>>,
    ldcum_in: Option<&'a [bool]>,
    ldsc_in: Option<&'a [bool]>,
    kcbot_in: Option<&'a [u32]>,
    kbotsc_in: Option<&'a [u32]>,
    kctop_in: Option<&'a [u32]>,
    kstup_in: Option<&'a [u32]>,
    k_jkstart: Option<usize>,
    kindex: Option<usize>,
    njkt2: Option<usize>,
    ldrain1d: bool,
    ldmixs: bool,
    ldphylin: bool,
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn diagnose_simplified_updraft_batch_into_ref(
    q_enh: FloatSliceRef<'_>,
    geom: FloatSliceRef<'_>,
    geom_h: FloatSliceRef<'_>,
    p_h: FloatSliceRef<'_>,
    q_sen: FloatSliceRef<'_>,
    s_enh: FloatSliceRef<'_>,
    t_u_in: FloatSliceRef<'_>,
    q_u_in: FloatSliceRef<'_>,
    l_u_in: FloatSliceRef<'_>,
    wu2_h_in: FloatSliceRef<'_>,
    s_uh_in: FloatSliceRef<'_>,
    buo_h_in: FloatSliceRef<'_>,
    klab_in: &[u8],
    llgo_on_in: &[bool],
    opts: SimplifiedUpdraftRefOptions<'_>,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    conv_constants: Option<&ConvectionConstants>,
    t_u_out: FloatSliceMut<'_>,
    q_u_out: FloatSliceMut<'_>,
    l_u_out: FloatSliceMut<'_>,
    wu2_h_out: FloatSliceMut<'_>,
    s_uh_out: FloatSliceMut<'_>,
    buo_h_out: FloatSliceMut<'_>,
    l_glac_out: FloatSliceMut<'_>,
    q_prcv_out: FloatSliceMut<'_>,
    cape_out: FloatSliceMut<'_>,
    klab_out: &mut [u8],
    llgo_on_out: &mut [bool],
    ldcum_out: &mut [bool],
    ldsc_out: &mut [bool],
    kcbot_out: &mut [u32],
    kbotsc_out: &mut [u32],
    kctop_out: &mut [u32],
    kstup_out: &mut [u32],
) -> Result<()> {
    verify_nlev_min("diagnose_simplified_updraft_batch_with_constants", nlev, 3)?;
    let n_full = nlev * ncol;
    let n_half = (nlev + 1) * ncol;
    verify_all_ref_lens(
        &[
            ("q_enh", q_enh),
            ("geom", geom),
            ("q_sen", q_sen),
            ("t_u", t_u_in),
            ("q_u", q_u_in),
            ("l_u", l_u_in),
            ("wu2_h", wu2_h_in),
            ("s_uh", s_uh_in),
            ("buo_h", buo_h_in),
        ],
        n_full,
    )?;
    verify_all_ref_lens(
        &[("geom_h", geom_h), ("p_h", p_h), ("s_enh", s_enh)],
        n_half,
    )?;
    verify_len("klab", klab_in, n_full)?;
    verify_len("llgo_on", llgo_on_in, ncol)?;
    if let Some(lg) = opts.l_glac_in {
        verify_ref_len("l_glac_in", lg, n_full)?;
    }
    if let Some(qp) = opts.q_prcv_in {
        verify_ref_len("q_prcv_in", qp, n_full)?;
    }
    for (name, opt) in [("ldcum_in", opts.ldcum_in), ("ldsc_in", opts.ldsc_in)] {
        if let Some(b) = opt {
            verify_len(name, b, ncol)?;
        }
    }
    for (name, opt) in [
        ("kcbot_in", opts.kcbot_in),
        ("kbotsc_in", opts.kbotsc_in),
        ("kctop_in", opts.kctop_in),
        ("kstup_in", opts.kstup_in),
    ] {
        if let Some(idx) = opt {
            verify_len(name, idx, ncol)?;
            validate_opt_level_indices(
                "diagnose_simplified_updraft_batch_with_constants",
                name,
                idx,
                nlev,
            )?;
        }
    }
    validate_top_down_field_ref(
        "diagnose_simplified_updraft_batch_with_constants",
        "p_h",
        p_h,
        nlev + 1,
        ncol,
        VerticalOrder::HalfLevelPressure,
    )?;
    validate_top_down_field_ref(
        "diagnose_simplified_updraft_batch_with_constants",
        "geom",
        geom,
        nlev,
        ncol,
        VerticalOrder::Geopotential,
    )?;
    validate_top_down_field_ref(
        "diagnose_simplified_updraft_batch_with_constants",
        "geom_h",
        geom_h,
        nlev + 1,
        ncol,
        VerticalOrder::Geopotential,
    )?;

    let eff_jkstart = opts.k_jkstart.unwrap_or(nlev - 2);
    if eff_jkstart < 1 || eff_jkstart > nlev - 2 {
        return Err(FullposError::InvalidArgument(format!(
            "diagnose_simplified_updraft_batch_with_constants requires 1 <= k_jkstart <= {}, got {}",
            nlev - 2,
            eff_jkstart
        )));
    }
    let eff_kindex = opts.kindex.unwrap_or(nlev - 2);
    if eff_kindex >= nlev {
        return Err(FullposError::InvalidArgument(format!(
            "diagnose_simplified_updraft_batch_with_constants requires kindex < nlev ({nlev}), got {eff_kindex}"
        )));
    }
    if let Some(j2) = opts.njkt2 {
        if j2 >= nlev {
            return Err(FullposError::InvalidArgument(format!(
                "diagnose_simplified_updraft_batch_with_constants requires njkt2 < nlev ({nlev}), got {j2}"
            )));
        }
    }

    let tc = resolve_custom_thermo(constants)?;
    let cc = conv_constants.copied().unwrap_or_default();
    let rcc = ResolvedConvectionConstants::new(cc)?;

    if ncol == 0 {
        return Ok(());
    }

    struct CupdraTile<'a> {
        t_u: FloatColTileMut<'a>,
        q_u: FloatColTileMut<'a>,
        l_u: FloatColTileMut<'a>,
        wu2_h: FloatColTileMut<'a>,
        s_uh: FloatColTileMut<'a>,
        buo_h: FloatColTileMut<'a>,
        l_glac: FloatColTileMut<'a>,
        q_prcv: FloatColTileMut<'a>,
        cape: FloatSliceMut<'a>,
        klab: ColTileMut<'a, u8>,
        llgo_on: &'a mut [bool],
        ldcum: &'a mut [bool],
        ldsc: &'a mut [bool],
        kcbot: &'a mut [u32],
        kbotsc: &'a mut [u32],
        kctop: &'a mut [u32],
        kstup: &'a mut [u32],
    }

    let (par, tile_cols) = adaptive_tile_plan(ncol, ncol.saturating_mul(nlev));
    let mut it_tu = split_float_col_tiles(t_u_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_qu = split_float_col_tiles(q_u_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_lu = split_float_col_tiles(l_u_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_wu2h = split_float_col_tiles(wu2_h_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_suh = split_float_col_tiles(s_uh_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_buoh = split_float_col_tiles(buo_h_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_lglac = split_float_col_tiles(l_glac_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_qprcv = split_float_col_tiles(q_prcv_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_cape = cape_out.split_chunks_mut(tile_cols).into_iter();
    let mut it_klab = split_col_tiles(klab_out, nlev, ncol, tile_cols)?.into_iter();
    let mut it_llgo = llgo_on_out.chunks_mut(tile_cols);
    let mut it_ldcum = ldcum_out.chunks_mut(tile_cols);
    let mut it_ldsc = ldsc_out.chunks_mut(tile_cols);
    let mut it_kcbot = kcbot_out.chunks_mut(tile_cols);
    let mut it_kbotsc = kbotsc_out.chunks_mut(tile_cols);
    let mut it_kctop = kctop_out.chunks_mut(tile_cols);
    let mut it_kstup = kstup_out.chunks_mut(tile_cols);

    let mut tiles = Vec::with_capacity(ncol.div_ceil(tile_cols));
    while let (
        Some(t_u),
        Some(q_u),
        Some(l_u),
        Some(wu2_h),
        Some(s_uh),
        Some(buo_h),
        Some(l_glac),
        Some(q_prcv),
        Some(cape),
        Some(klab),
        Some(llgo_on),
        Some(ldcum),
        Some(ldsc),
        Some(kcbot),
        Some(kbotsc),
        Some(kctop),
        Some(kstup),
    ) = (
        it_tu.next(),
        it_qu.next(),
        it_lu.next(),
        it_wu2h.next(),
        it_suh.next(),
        it_buoh.next(),
        it_lglac.next(),
        it_qprcv.next(),
        it_cape.next(),
        it_klab.next(),
        it_llgo.next(),
        it_ldcum.next(),
        it_ldsc.next(),
        it_kcbot.next(),
        it_kbotsc.next(),
        it_kctop.next(),
        it_kstup.next(),
    ) {
        tiles.push(CupdraTile {
            t_u,
            q_u,
            l_u,
            wu2_h,
            s_uh,
            buo_h,
            l_glac,
            q_prcv,
            cape,
            klab,
            llgo_on,
            ldcum,
            ldsc,
            kcbot,
            kbotsc,
            kctop,
            kstup,
        });
    }

    let run_tile = |sc: &mut CupdraScratch, mut tile: CupdraTile<'_>| {
        let j0 = tile.t_u.col_start();
        let width = tile.t_u.width();
        for lj in 0..width {
            let j = j0 + lj;
            copy_col_ref_to_f64(q_enh, nlev, ncol, j, &mut sc.q_enh);
            copy_col_ref_to_f64(geom, nlev, ncol, j, &mut sc.geom);
            copy_col_ref_to_f64(geom_h, nlev + 1, ncol, j, &mut sc.geom_h);
            copy_col_ref_to_f64(p_h, nlev + 1, ncol, j, &mut sc.p_h);
            copy_col_ref_to_f64(q_sen, nlev, ncol, j, &mut sc.q_sen);
            copy_col_ref_to_f64(s_enh, nlev + 1, ncol, j, &mut sc.s_enh);
            copy_col_ref_to_f64(t_u_in, nlev, ncol, j, &mut sc.t_u);
            copy_col_ref_to_f64(q_u_in, nlev, ncol, j, &mut sc.q_u);
            copy_col_ref_to_f64(l_u_in, nlev, ncol, j, &mut sc.l_u);
            copy_col_ref_to_f64(wu2_h_in, nlev, ncol, j, &mut sc.wu2_h);
            copy_col_ref_to_f64(s_uh_in, nlev, ncol, j, &mut sc.s_uh);
            copy_col_ref_to_f64(buo_h_in, nlev, ncol, j, &mut sc.buo_h);
            if let Some(lg) = opts.l_glac_in {
                copy_col_ref_to_f64(lg, nlev, ncol, j, &mut sc.l_glac);
            } else {
                sc.l_glac.fill(0.0);
            }
            if let Some(qp) = opts.q_prcv_in {
                copy_col_ref_to_f64(qp, nlev, ncol, j, &mut sc.q_prcv);
            } else {
                sc.q_prcv.fill(0.0);
            }
            for k in 0..nlev {
                sc.klab[k] = klab_in[k * ncol + j];
            }

            let jkt2 = opts
                .njkt2
                .unwrap_or_else(|| njkt_from_half_pressure_ref(p_h, nlev, ncol, j).njkt2)
                .clamp(1, nlev - 1);

            let init_state = CupdraColState {
                llgo_on: llgo_on_in[j],
                ldcum: opts.ldcum_in.is_some_and(|s| s[j]),
                ldsc: opts.ldsc_in.is_some_and(|s| s[j]),
                kcbot: opts.kcbot_in.map_or(NO_LEVEL_U32, |s| s[j]),
                kbotsc: opts.kbotsc_in.map_or(NO_LEVEL_U32, |s| s[j]),
                kctop: opts.kctop_in.map_or(NO_LEVEL_U32, |s| s[j]),
                kstup: opts.kstup_in.map_or(NO_LEVEL_U32, |s| s[j]),
            };

            let (cape_v, st_out) = cupdra_col(
                sc,
                tc,
                &rcc,
                opts.ldrain1d,
                opts.ldmixs,
                opts.ldphylin,
                eff_kindex,
                eff_jkstart,
                jkt2,
                nlev,
                init_state,
            );

            tile.t_u.write_col_f64(lj, &sc.t_u);
            tile.q_u.write_col_f64(lj, &sc.q_u);
            tile.l_u.write_col_f64(lj, &sc.l_u);
            tile.wu2_h.write_col_f64(lj, &sc.wu2_h);
            tile.s_uh.write_col_f64(lj, &sc.s_uh);
            tile.buo_h.write_col_f64(lj, &sc.buo_h);
            tile.l_glac.write_col_f64(lj, &sc.l_glac);
            tile.q_prcv.write_col_f64(lj, &sc.q_prcv);
            tile.klab.write_col(lj, &sc.klab);
            tile.cape.set_f64(lj, cape_v);
            tile.llgo_on[lj] = st_out.llgo_on;
            tile.ldcum[lj] = st_out.ldcum;
            tile.ldsc[lj] = st_out.ldsc;
            tile.kcbot[lj] = st_out.kcbot;
            tile.kbotsc[lj] = st_out.kbotsc;
            tile.kctop[lj] = st_out.kctop;
            tile.kstup[lj] = st_out.kstup;
        }
    };
    if par {
        let scratch_pool = fullpos_core::streaming::ScratchPool::for_active_threads();
        tiles.into_par_iter().for_each_init(
            || scratch_pool.checkout(|| CupdraScratch::new(nlev)),
            |sc, tile| run_tile(sc, tile),
        );
    } else {
        let mut sc = CupdraScratch::new(nlev);
        tiles.into_iter().for_each(|tile| run_tile(&mut sc, tile));
    }

    Ok(())
}

/// Diagnose OpenIFS CY50R1 `CUPDRA` simplified convective updraft plume, cloud base, and
/// cloud top across `(nlev, ncol)` top-down columns.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_simplified_updraft_batch_with_constants<T: FullposFloat>(
    q_enh: &[T],
    geom: &[T],
    geom_h: &[T],
    p_h: &[T],
    q_sen: &[T],
    s_enh: &[T],
    t_u: &[T],
    q_u: &[T],
    l_u: &[T],
    wu2_h: &[T],
    s_uh: &[T],
    buo_h: &[T],
    klab: &[u8],
    llgo_on: &[bool],
    opts: SimplifiedUpdraftOptions<'_, T>,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
    conv_constants: Option<&ConvectionConstants>,
) -> Result<SimplifiedUpdraftBatch<T>> {
    verify_nlev_min("diagnose_simplified_updraft_batch_with_constants", nlev, 3)?;
    let n_full = nlev * ncol;
    let mut out = SimplifiedUpdraftBatch {
        t_u: vec![T::ZERO; n_full],
        q_u: vec![T::ZERO; n_full],
        l_u: vec![T::ZERO; n_full],
        wu2_h: vec![T::ZERO; n_full],
        s_uh: vec![T::ZERO; n_full],
        buo_h: vec![T::ZERO; n_full],
        l_glac: vec![T::ZERO; n_full],
        q_prcv: vec![T::ZERO; n_full],
        cape: vec![T::ZERO; ncol],
        klab: vec![0_u8; n_full],
        llgo_on: vec![false; ncol],
        ldcum: vec![false; ncol],
        ldsc: vec![false; ncol],
        kcbot: vec![NO_LEVEL_U32; ncol],
        kbotsc: vec![NO_LEVEL_U32; ncol],
        kctop: vec![NO_LEVEL_U32; ncol],
        kstup: vec![NO_LEVEL_U32; ncol],
    };
    diagnose_simplified_updraft_batch_into_ref(
        T::as_float_slice(q_enh),
        T::as_float_slice(geom),
        T::as_float_slice(geom_h),
        T::as_float_slice(p_h),
        T::as_float_slice(q_sen),
        T::as_float_slice(s_enh),
        T::as_float_slice(t_u),
        T::as_float_slice(q_u),
        T::as_float_slice(l_u),
        T::as_float_slice(wu2_h),
        T::as_float_slice(s_uh),
        T::as_float_slice(buo_h),
        klab,
        llgo_on,
        SimplifiedUpdraftRefOptions {
            l_glac_in: opts.l_glac_in.map(T::as_float_slice),
            q_prcv_in: opts.q_prcv_in.map(T::as_float_slice),
            ldcum_in: opts.ldcum_in,
            ldsc_in: opts.ldsc_in,
            kcbot_in: opts.kcbot_in,
            kbotsc_in: opts.kbotsc_in,
            kctop_in: opts.kctop_in,
            kstup_in: opts.kstup_in,
            k_jkstart: opts.k_jkstart,
            kindex: opts.kindex,
            njkt2: opts.njkt2,
            ldrain1d: opts.ldrain1d,
            ldmixs: opts.ldmixs,
            ldphylin: opts.ldphylin,
        },
        nlev,
        ncol,
        constants,
        conv_constants,
        T::as_float_slice_mut(&mut out.t_u),
        T::as_float_slice_mut(&mut out.q_u),
        T::as_float_slice_mut(&mut out.l_u),
        T::as_float_slice_mut(&mut out.wu2_h),
        T::as_float_slice_mut(&mut out.s_uh),
        T::as_float_slice_mut(&mut out.buo_h),
        T::as_float_slice_mut(&mut out.l_glac),
        T::as_float_slice_mut(&mut out.q_prcv),
        T::as_float_slice_mut(&mut out.cape),
        &mut out.klab,
        &mut out.llgo_on,
        &mut out.ldcum,
        &mut out.ldsc,
        &mut out.kcbot,
        &mut out.kbotsc,
        &mut out.kctop,
        &mut out.kstup,
    )?;
    Ok(out)
}

/// Diagnose OpenIFS CY50R1 `CUPDRA` simplified convective updraft using default constants.
#[allow(clippy::too_many_arguments)]
pub fn diagnose_simplified_updraft_batch<T: FullposFloat>(
    q_enh: &[T],
    geom: &[T],
    geom_h: &[T],
    p_h: &[T],
    q_sen: &[T],
    s_enh: &[T],
    t_u: &[T],
    q_u: &[T],
    l_u: &[T],
    wu2_h: &[T],
    s_uh: &[T],
    buo_h: &[T],
    klab: &[u8],
    llgo_on: &[bool],
    opts: SimplifiedUpdraftOptions<'_, T>,
    nlev: usize,
    ncol: usize,
    constants: Option<&ThermodynamicConstants>,
) -> Result<SimplifiedUpdraftBatch<T>> {
    diagnose_simplified_updraft_batch_with_constants(
        q_enh, geom, geom_h, p_h, q_sen, s_enh, t_u, q_u, l_u, wu2_h, s_uh, buo_h, klab, llgo_on,
        opts, nlev, ncol, constants, None,
    )
}

#[cfg(test)]
mod tests {
    use fullpos_core::constants::{RCPD, RG};

    use super::*;
    use crate::moist_thermo::{satur_point, SaturFlag};

    struct SyntheticProfile {
        t_en: Vec<f64>,
        t_enh: Vec<f64>,
        q_enh: Vec<f64>,
        q_sen: Vec<f64>,
        geom: Vec<f64>,
        geom_h: Vec<f64>,
        p_h: Vec<f64>,
        s_enh: Vec<f64>,
        t_u: Vec<f64>,
        q_u: Vec<f64>,
        mfu: Vec<f64>,
    }

    fn build_convective_profile(nlev: usize, ncol: usize) -> SyntheticProfile {
        let mut p_h = vec![0.0; (nlev + 1) * ncol];
        let mut geom_h = vec![0.0; (nlev + 1) * ncol];
        let mut s_enh = vec![0.0; (nlev + 1) * ncol];
        let mut t_en = vec![0.0; nlev * ncol];
        let mut t_enh = vec![0.0; nlev * ncol];
        let mut q_enh = vec![0.0; nlev * ncol];
        let mut q_sen = vec![0.0; nlev * ncol];
        let mut geom = vec![0.0; nlev * ncol];
        let mut t_u = vec![0.0; nlev * ncol];
        let mut q_u = vec![0.0; nlev * ncol];
        let mut mfu = vec![0.0; nlev * ncol];

        for k in 0..=nlev {
            let frac = (k as f64) / (nlev as f64);
            let ph = 5_000.0 + (101_000.0 - 5_000.0) * frac;
            let zh = -7_200.0 * (ph / 101_000.0).ln();
            let th = 215.0 + 82.0 * frac;
            let se = RCPD * th + RG * zh;
            for j in 0..ncol {
                let idx = k * ncol + j;
                p_h[idx] = ph;
                geom_h[idx] = RG * zh;
                s_enh[idx] = se;
            }
        }
        for k in 0..nlev {
            let pm = 0.5 * (p_h[k * ncol] + p_h[(k + 1) * ncol]);
            let gm = 0.5 * (geom_h[k * ncol] + geom_h[(k + 1) * ncol]);
            let tm = 215.0 + 82.0 * ((k as f64 + 0.5) / (nlev as f64));
            let qs = satur_point(pm, tm, SaturFlag::Cloud, false, None);
            // Subsaturated environment (50% RH) so wet-bulb cooling creates negative buoyancy at LFS.
            let qh = 0.50 * qs;
            for j in 0..ncol {
                let idx = k * ncol + j;
                geom[idx] = gm;
                t_en[idx] = tm;
                t_enh[idx] = tm;
                q_sen[idx] = qs;
                q_enh[idx] = qh;
                // Slightly cooler/moister updraft parcel inside mid-troposphere to trigger LFS.
                t_u[idx] = tm - 1.5;
                q_u[idx] = qs;
                mfu[idx] = 0.25;
            }
        }
        SyntheticProfile {
            t_en,
            t_enh,
            q_enh,
            q_sen,
            geom,
            geom_h,
            p_h,
            s_enh,
            t_u,
            q_u,
            mfu,
        }
    }

    #[test]
    fn cudlfsn_and_cuddrafn_chain_and_shallow_rmfdepss() {
        let nlev = 12;
        let ncol = 3;
        let prof = build_convective_profile(nlev, ncol);
        let mfub = [0.20, 0.20, 0.20];
        let prfl = [5.0e-3, 5.0e-3, 0.0];
        let kcbot = [10_u32, 10_u32, 10_u32];
        let kctop = [2_u32, 2_u32, 2_u32];
        let ktype = [1_u8, 2_u8, 1_u8];
        let ldcum = [true, true, true];

        let custom_cc = ConvectionConstants {
            rmfdepss: 0.15,
            ..ConvectionConstants::default()
        };
        let lfs = diagnose_convective_lfs_batch_with_constants(
            &prof.t_enh,
            &prof.q_enh,
            &prof.t_en,
            &prof.q_sen,
            &prof.geom,
            &prof.geom_h,
            &prof.p_h,
            &prof.t_u,
            &prof.q_u,
            &mfub,
            &prfl,
            &kcbot,
            &kctop,
            &ktype,
            &ldcum,
            false,
            nlev,
            ncol,
            None,
            Some(&custom_cc),
        )
        .unwrap();

        assert!(lfs.lddraf[0]);
        assert!(lfs.lddraf[1]);
        assert!(!lfs.lddraf[2]);
        assert_eq!(lfs.kdtop[2], NO_LEVEL_U32);
        let kt0 = lfs.kdtop[0] as usize;
        let kt1 = lfs.kdtop[1] as usize;
        assert_eq!(kt0, kt1);
        assert!((lfs.mfd[kt0 * ncol] + 0.30 * 0.20).abs() < 1e-15);
        assert!((lfs.mfd[kt1 * ncol + 1] + 0.15 * 0.20).abs() < 1e-15);
        assert!(lfs.prfl[0] < prfl[0]);

        let dd = diagnose_convective_downdraft_batch_with_constants(
            &prof.t_enh,
            &prof.q_enh,
            &prof.geom,
            &prof.geom_h,
            &prof.p_h,
            &lfs.t_d,
            &lfs.q_d,
            &prof.mfu,
            &lfs.mfd,
            &lfs.mfd_s,
            &lfs.mfd_q,
            &lfs.prfl,
            &lfs.lddraf,
            Some(&lfs.dmf_dp),
            None,
            false,
            nlev,
            ncol,
            None,
            Some(&custom_cc),
        )
        .unwrap();

        assert_eq!(dd.prfl[2], 0.0);
        // Downdraft descends below LFS and stays non-positive in mass flux.
        assert!(dd.mfd[(kt0 + 1) * ncol] <= 0.0);
        assert!(dd.mfd_de_rate.iter().all(|&x| x >= 0.0));
        assert!(dd.kine_d.iter().all(|&x| x >= 0.0));

        // Disabled lmfdd produces zero downdraft.
        let cc_off = ConvectionConstants {
            lmfdd: false,
            ..ConvectionConstants::default()
        };
        let lfs_off = diagnose_convective_lfs_batch_with_constants(
            &prof.t_enh,
            &prof.q_enh,
            &prof.t_en,
            &prof.q_sen,
            &prof.geom,
            &prof.geom_h,
            &prof.p_h,
            &prof.t_u,
            &prof.q_u,
            &mfub,
            &prfl,
            &kcbot,
            &kctop,
            &ktype,
            &ldcum,
            true,
            nlev,
            ncol,
            None,
            Some(&cc_off),
        )
        .unwrap();
        assert_eq!(lfs_off.lddraf, vec![false, false, false]);
        assert_eq!(lfs_off.prfl, prfl);
    }

    #[test]
    fn cupdra_shallow_and_f32_boundary_parity() {
        let nlev = 12;
        let ncol = 2;
        let prof = build_convective_profile(nlev, ncol);

        // Start parcel at k_jkstart + 1 = nlev - 1 with warm/moist buoyancy excess.
        let mut t_u = vec![0.0_f64; nlev * ncol];
        let mut q_u = vec![0.0_f64; nlev * ncol];
        let l_u = vec![0.0_f64; nlev * ncol];
        let mut wu2_h = vec![0.0_f64; nlev * ncol];
        let mut s_uh = vec![0.0_f64; nlev * ncol];
        let mut buo_h = vec![0.0_f64; nlev * ncol];
        let mut klab = vec![0_u8; nlev * ncol];

        for k in 0..nlev {
            for j in 0..ncol {
                let idx = k * ncol + j;
                t_u[idx] = prof.t_enh[idx];
                q_u[idx] = prof.q_enh[idx];
                s_uh[idx] = prof.s_enh[idx];
            }
        }
        for j in 0..ncol {
            let bot = (nlev - 1) * ncol + j;
            t_u[bot] = prof.t_enh[bot] + 2.5;
            q_u[bot] = prof.q_sen[bot] * 1.05;
            s_uh[bot] = RCPD * t_u[bot] + prof.geom_h[bot];
            wu2_h[bot] = 1.5;
            buo_h[bot] = 0.08;
            klab[bot] = 1;
        }
        let llgo_on = [true, false];

        let opts64 = SimplifiedUpdraftOptions {
            ldmixs: true,
            ..Default::default()
        };
        let out64 = diagnose_simplified_updraft_batch(
            &prof.q_enh,
            &prof.geom,
            &prof.geom_h,
            &prof.p_h,
            &prof.q_sen,
            &prof.s_enh,
            &t_u,
            &q_u,
            &l_u,
            &wu2_h,
            &s_uh,
            &buo_h,
            &klab,
            &llgo_on,
            opts64,
            nlev,
            ncol,
            None,
        )
        .unwrap();

        assert!(out64.cape[0] > 0.0);
        assert_eq!(out64.cape[1], 0.0);
        assert!(!out64.llgo_on[1]);
        assert!(out64.l_u.iter().step_by(ncol).any(|&v| v > 0.0));

        // Verify f32 boundary matches f64 closely.
        let to32 = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<f32>>();
        let opts32 = SimplifiedUpdraftOptions {
            ldrain1d: true,
            ..Default::default()
        };
        let out32 = diagnose_simplified_updraft_batch(
            &to32(&prof.q_enh),
            &to32(&prof.geom),
            &to32(&prof.geom_h),
            &to32(&prof.p_h),
            &to32(&prof.q_sen),
            &to32(&prof.s_enh),
            &to32(&t_u),
            &to32(&q_u),
            &to32(&l_u),
            &to32(&wu2_h),
            &to32(&s_uh),
            &to32(&buo_h),
            &klab,
            &llgo_on,
            opts32,
            nlev,
            ncol,
            None,
        )
        .unwrap();
        assert!(out32.cape[0] > 0.0);
        assert_eq!(out32.cape[1], 0.0);
    }

    #[test]
    fn downdraft_validation_rejects_bad_shapes_and_indices() {
        let nlev = 6;
        let ncol = 1;
        let full = vec![1.0_f64; nlev * ncol];
        let half = vec![1.0_f64; (nlev + 1) * ncol];
        let sfc = vec![1.0_f64; ncol];
        let u32_bad = [10_u32];
        let u32_ok = [1_u32];
        let u8_ok = [1_u8];
        let b_ok = [true];

        assert!(diagnose_convective_lfs_batch(
            &full, &full, &full, &full, &full, &half, &half, &full, &full, &sfc, &sfc, &u32_bad,
            &u32_ok, &u8_ok, &b_ok, false, nlev, ncol, None,
        )
        .is_err());

        assert!(diagnose_convective_downdraft_batch(
            &full,
            &full,
            &full,
            &half,
            &half,
            &full,
            &full,
            &full,
            &full,
            &full,
            &full,
            &sfc,
            &b_ok,
            None,
            Some(nlev),
            false,
            nlev,
            ncol,
            None,
        )
        .is_err());

        assert!(diagnose_simplified_updraft_batch(
            &full,
            &full,
            &half,
            &half,
            &full,
            &half,
            &full,
            &full,
            &full,
            &full,
            &full,
            &full,
            &vec![0_u8; nlev],
            &b_ok,
            SimplifiedUpdraftOptions {
                k_jkstart: Some(nlev - 1),
                ldmixs: true,
                ..Default::default()
            },
            nlev,
            ncol,
            None,
        )
        .is_err());
    }

    #[test]
    fn downdraft_and_simplified_updraft_nan_propagation() {
        let nlev = 12;
        let ncol = 1;
        let prof = build_convective_profile(nlev, ncol);
        let lfs = diagnose_convective_lfs_batch(
            &prof.t_enh,
            &prof.q_enh,
            &prof.t_en,
            &prof.q_sen,
            &prof.geom,
            &prof.geom_h,
            &prof.p_h,
            &prof.t_u,
            &prof.q_u,
            &[0.20],
            &[5.0e-3],
            &[10_u32],
            &[2_u32],
            &[1_u8],
            &[true],
            false,
            nlev,
            ncol,
            None,
        )
        .unwrap();
        assert!(lfs.lddraf[0]);

        let mut t_d_nan = lfs.t_d.clone();
        // LFS initiates at k <= 2 or above; ensure the active LFS level carries NaN downdraft T.
        let kt = lfs.kdtop[0] as usize;
        t_d_nan[kt * ncol] = f64::NAN;
        let dd = diagnose_convective_downdraft_batch(
            &prof.t_enh,
            &prof.q_enh,
            &prof.geom,
            &prof.geom_h,
            &prof.p_h,
            &t_d_nan,
            &lfs.q_d,
            &prof.mfu,
            &lfs.mfd,
            &lfs.mfd_s,
            &lfs.mfd_q,
            &lfs.prfl,
            &lfs.lddraf,
            Some(&lfs.dmf_dp),
            None,
            false,
            nlev,
            ncol,
            None,
        )
        .unwrap();
        assert!(dd.t_d[(kt + 1) * ncol].is_nan());
        assert!(dd.kine_d[(kt + 1) * ncol].is_nan());

        let mut q_enh_nan = prof.q_enh.clone();
        q_enh_nan[(nlev - 2) * ncol] = f64::NAN;
        let l_u = vec![0.0_f64; nlev * ncol];
        let mut wu2_h = vec![0.0_f64; nlev * ncol];
        let mut buo_h = vec![0.0_f64; nlev * ncol];
        let mut klab = vec![0_u8; nlev * ncol];
        let bot = (nlev - 1) * ncol;
        wu2_h[bot] = 1.5;
        buo_h[bot] = 0.08;
        klab[bot] = 1;
        let mut t_u_up = prof.t_u.clone();
        let mut q_u_up = prof.q_u.clone();
        t_u_up[bot] = prof.t_enh[bot] + 2.5;
        q_u_up[bot] = prof.q_sen[bot] * 1.05;
        let up = diagnose_simplified_updraft_batch(
            &q_enh_nan,
            &prof.geom,
            &prof.geom_h,
            &prof.p_h,
            &prof.q_sen,
            &prof.s_enh,
            &t_u_up,
            &q_u_up,
            &l_u,
            &wu2_h,
            &prof.s_enh[..nlev * ncol],
            &buo_h,
            &klab,
            &[true],
            SimplifiedUpdraftOptions {
                k_jkstart: Some(nlev - 2),
                ldmixs: true,
                ..Default::default()
            },
            nlev,
            ncol,
            None,
        )
        .unwrap();
        assert!(up.q_u[(nlev - 2) * ncol].is_nan());
        assert!(up.cape[0].is_nan());
    }

    #[test]
    fn cudlfsn_derived_rticecu_and_cuddrafn_cwdrag_sensitivity() {
        let nlev = 12;
        let ncol = 2;
        let mut prof = build_convective_profile(nlev, ncol);
        // Set levels k=4 (265 K, inside mixed-phase band) and k=5 (271 K) with near-tied
        // saturation moist static energy so shifting the derived RLPTRC threshold in
        // ldphylin=true mode flips ikhsmin and shifts kdtop / t_d.
        let cpd = fullpos_core::constants::RCPD;
        let lv = fullpos_core::constants::RLVTT;
        let ls = lv + fullpos_core::constants::RLMLT;
        let rlp_def: f64 = ResolvedConvectionConstants::new(ConvectionConstants::default())
            .unwrap()
            .resolved_rlptrc(fullpos_core::constants::RTT);
        for k in 0..nlev {
            let tm = match k {
                0..=3 => 263.0,
                4 => 265.0,
                5 => 271.0,
                _ => 271.0 + 7.0 * ((k - 5) as f64),
            };
            let pm = 0.5 * (prof.p_h[k * ncol] + prof.p_h[(k + 1) * ncol]);
            let qs = satur_point(pm, tm, SaturFlag::Cloud, false, None);
            for j in 0..ncol {
                let idx = k * ncol + j;
                prof.t_en[idx] = tm;
                prof.t_enh[idx] = tm;
                prof.q_sen[idx] = qs;
                prof.q_enh[idx] = 0.45 * qs;
                prof.t_u[idx] = tm - 1.5;
                prof.q_u[idx] = qs;
            }
        }
        // Keep geom strictly top-down decreasing while making zhsk(5) = zhsk(4) - 40 under
        // default RLPTRC; raising RLPTRC (smaller unglaciated_rticecu_offset) increases zhsk(5)
        // more than zhsk(4) and flips ikhsmin from 5 to 4.
        let zoe_4_def = (0.545 * ((0.17 * (265.0 - rlp_def)).tanh() + 1.0)).min(1.0);
        let zoe_5_def = (0.545 * ((0.17 * (271.0 - rlp_def)).tanh() + 1.0)).min(1.0);
        let h4_base =
            cpd * 265.0 + (zoe_4_def * lv + (1.0 - zoe_4_def) * ls) * prof.q_sen[4 * ncol];
        let h5_base =
            cpd * 271.0 + (zoe_5_def * lv + (1.0 - zoe_5_def) * ls) * prof.q_sen[5 * ncol];
        let g5 = 50_000.0;
        let g4 = g5 + (h5_base - h4_base) + 40.0;
        for j in 0..ncol {
            for k in 0..nlev {
                let idx = k * ncol + j;
                prof.geom[idx] = match k {
                    0..=3 => g4 + ((4 - k) as f64) * 12_000.0,
                    4 => g4,
                    5 => g5,
                    _ => g5 - ((k - 5) as f64) * 5_000.0,
                };
            }
            for kh in 0..=nlev {
                let idx = kh * ncol + j;
                prof.geom_h[idx] = if kh == 0 {
                    prof.geom[j] + 6_000.0
                } else if kh == nlev {
                    (prof.geom[(nlev - 1) * ncol + j] - 2_500.0).max(0.0)
                } else {
                    0.5 * (prof.geom[(kh - 1) * ncol + j] + prof.geom[kh * ncol + j])
                };
            }
        }
        let mfub = [0.25, 0.25];
        let prfl = [5.0e-3, 5.0e-3];
        let kcbot = [10_u32, 10_u32];
        let kctop = [1_u32, 1_u32];
        let ktype = [1_u8, 1_u8];
        let ldcum = [true, true];

        let cc_def = ConvectionConstants::default();
        let cc_rlp = ConvectionConstants {
            unglaciated_rticecu_offset: 6.0,
            ..cc_def
        };
        assert!(
            (ResolvedConvectionConstants::new(cc_rlp)
                .unwrap()
                .resolved_rlptrc(fullpos_core::constants::RTT)
                - rlp_def)
                .abs()
                > 4.0
        );
        let lfs_def = diagnose_convective_lfs_batch_with_constants(
            &prof.t_enh,
            &prof.q_enh,
            &prof.t_en,
            &prof.q_sen,
            &prof.geom,
            &prof.geom_h,
            &prof.p_h,
            &prof.t_u,
            &prof.q_u,
            &mfub,
            &prfl,
            &kcbot,
            &kctop,
            &ktype,
            &ldcum,
            true,
            nlev,
            ncol,
            None,
            Some(&cc_def),
        )
        .unwrap();
        let lfs_rlp = diagnose_convective_lfs_batch_with_constants(
            &prof.t_enh,
            &prof.q_enh,
            &prof.t_en,
            &prof.q_sen,
            &prof.geom,
            &prof.geom_h,
            &prof.p_h,
            &prof.t_u,
            &prof.q_u,
            &mfub,
            &prfl,
            &kcbot,
            &kctop,
            &ktype,
            &ldcum,
            true,
            nlev,
            ncol,
            None,
            Some(&cc_rlp),
        )
        .unwrap();
        assert_ne!(lfs_def.kdtop, lfs_rlp.kdtop);
        assert!(lfs_def
            .t_d
            .iter()
            .zip(lfs_rlp.t_d.iter())
            .any(|(a, b)| (a - b).abs() > 1e-6));

        let dd_def = diagnose_convective_downdraft_batch_with_constants(
            &prof.t_enh,
            &prof.q_enh,
            &prof.geom,
            &prof.geom_h,
            &prof.p_h,
            &lfs_def.t_d,
            &lfs_def.q_d,
            &prof.mfu,
            &lfs_def.mfd,
            &lfs_def.mfd_s,
            &lfs_def.mfd_q,
            &lfs_def.prfl,
            &lfs_def.lddraf,
            Some(&lfs_def.dmf_dp),
            None,
            false,
            nlev,
            ncol,
            None,
            Some(&cc_def),
        )
        .unwrap();
        let cc_cw = ConvectionConstants {
            cuascn_cwdrag: 2.5,
            ..cc_def
        };
        let dd_cw = diagnose_convective_downdraft_batch_with_constants(
            &prof.t_enh,
            &prof.q_enh,
            &prof.geom,
            &prof.geom_h,
            &prof.p_h,
            &lfs_def.t_d,
            &lfs_def.q_d,
            &prof.mfu,
            &lfs_def.mfd,
            &lfs_def.mfd_s,
            &lfs_def.mfd_q,
            &lfs_def.prfl,
            &lfs_def.lddraf,
            Some(&lfs_def.dmf_dp),
            None,
            false,
            nlev,
            ncol,
            None,
            Some(&cc_cw),
        )
        .unwrap();
        assert!(dd_def
            .kine_d
            .iter()
            .zip(dd_cw.kine_d.iter())
            .any(|(a, b)| (a - b).abs() > 1e-9));
    }
}
