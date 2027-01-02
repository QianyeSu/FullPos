//! OpenIFS CY49R1 vertical target-surface pressure solvers:
//! `PPLETA`, `PPLTETA`, `PPLTP`, `PPLTW`, `FPPS`, `FPVIEW`, and model-level identity (`CDCONF='M'`).
//!
//! Reference upstream routines (CY49R1 synced):
//! - `extern/fullpos/upstream/arpifs/pp_obs/ppleta.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/pplteta.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/ppltp.F90`
//! - `extern/fullpos/upstream/arpifs/pp_obs/ppltw.F90` (CY49R1 `ZSECUR = EPSILON * 1000` single-precision safe)
//! - `extern/fullpos/upstream/arpifs/fullpos/fpps.F90`
//! - `extern/fullpos/upstream/arpifs/fullpos/fpview.F90`

use fullpos_core::constants::{RATM, RDTDZ1, RZTROP};
use fullpos_core::streaming::{
    par_chunks_mut, par_chunks_mut_with_scratch, try_par_chunks_mut,
    try_par_chunks_mut_with_scratch, try_par_for_each_vec_with_scratch,
};
use fullpos_core::{FloatSliceRef, FullposError, FullposFloat, Result};

use crate::col_buf::{ColBuf, FloatSliceIn};
use crate::constants::{
    default_custom_thermo, resolve_custom_thermo, CustomThermo, ThermoConstSource,
    ThermodynamicConstants,
};
use crate::hydrostatic::{
    build_vdelb_vc, compute_pp_pressures_col_with_prefix, gpgeo_col_monotonic,
    gphpre_col_with_prefix, gprcp_point_with, should_parallelize, validate_hybrid_ab,
    HybridTopPrefix, PP_PRESSURE_FLOOR,
};
use crate::pp_chain::{
    ctstar_point_with_tc, fortran_sign, isrchfge, isrchflt, isrchfltpv, pppmer_point_with_config,
    ppsta_icao_point_with_tc, ppsta_icao_zp_with_tc, PpExtrapConfig,
};
use crate::stream_state::{
    copy_ordered_f64, orient_hybrid_ab, tolerant_surface_pressure_bounds, validate_hybrid_coeffs,
    validate_hybrid_monotonicity_range,
};

/// Validate `(ak, bk)` finiteness, non-negativity, and strict monotonicity tolerating masked
/// surface pressures (`!ps_j.is_finite() || ps_j <= 0.0`) with zero heap allocations.
#[inline]
fn validate_target_hybrid_geom(
    ak: &[f64],
    bk: &[f64],
    nlev: usize,
    ps: &[f64],
    ncol: usize,
) -> Result<(bool, f64, f64, bool)> {
    validate_hybrid_coeffs(ak, bk, nlev)?;
    let ((ps_min, ps_max), has_invalid_ps) = tolerant_surface_pressure_bounds(ps, ncol)?;
    let reversed = validate_hybrid_monotonicity_range(ak, bk, nlev, ps_min, ps_max)?;
    Ok((reversed, ps_min, ps_max, has_invalid_ps))
}

/// Check whether source and target hybrid `(ak, bk)` coefficient vectors coincide identically
/// (OpenIFS `CDCONF='M'` identity pass-through condition).
#[inline]
pub fn is_identity_hybrid_grid(
    src_ak: &[f64],
    src_bk: &[f64],
    dst_ak: &[f64],
    dst_bk: &[f64],
) -> bool {
    src_ak.len() == dst_ak.len()
        && src_bk.len() == dst_bk.len()
        && src_ak.len() == src_bk.len()
        && src_ak
            .iter()
            .zip(dst_ak.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits() || (*a == *b))
        && src_bk
            .iter()
            .zip(dst_bk.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits() || (*a == *b))
}

/// Compute target pressures on eta / integer model-level indices (`PPLETA` + `GPHPRE`).
///
/// Mirrors `extern/fullpos/upstream/arpifs/pp_obs/ppleta.F90` and
/// `legacy/src/_vertical_native_wrappers.F90` (`fullpos_eta_pressures_c`).
pub fn ppleta(ak: &[f64], bk: &[f64], ps: &[f64], eta_levels: &[f64]) -> Result<Vec<f64>> {
    let nlev = validate_hybrid_ab(ak, bk, 2)?;
    let ncol = ps.len();
    let nout = eta_levels.len();
    if ncol == 0 || nout == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "ppleta requires ncol >= 1 and nout >= 1, got ({ncol}, {nout})"
        )));
    }

    // Validate 1-based integer model-level indices (matching fullpos_eta_pressures_c lines 982-993).
    let mut indices = Vec::with_capacity(nout);
    for &lv in eta_levels {
        if !lv.is_finite() {
            return Err(FullposError::InvalidArgument(format!(
                "eta level must be finite, got {lv}"
            )));
        }
        let ilev = lv.trunc() as isize;
        if ilev < 1 || (ilev as usize) > nlev {
            return Err(FullposError::InvalidArgument(format!(
                "eta level index must be in 1..={nlev}, got {lv}"
            )));
        }
        if (lv - (ilev as f64)).abs() > 1.0e-9 {
            return Err(FullposError::InvalidArgument(format!(
                "eta levels must be integer FULLPOS model-level indexes, got {lv}"
            )));
        }
        indices.push((ilev as usize) - 1);
    }

    let (_reversed, _ps_min, _ps_max, has_invalid_ps) =
        validate_target_hybrid_geom(ak, bk, nlev, ps, ncol)?;

    // In PPLETA with NDLNPR=0, LAPRXPK=true:
    // presh[k] = ak[k] + bk[k] * ps, presf[k] = 0.5*(presh[k] + presh[k+1]).
    let mut out = vec![0.0_f64; ncol * nout];
    let run_tile = |col_start: usize, out_chunk: &mut [f64]| -> Result<()> {
        let tile_cols = out_chunk.len() / nout;
        for local_j in 0..tile_cols {
            let j = col_start + local_j;
            let p_s = ps[j];
            let dst = &mut out_chunk[local_j * nout..(local_j + 1) * nout];
            if has_invalid_ps && (!p_s.is_finite() || p_s <= 0.0) {
                dst.fill(f64::NAN);
                continue;
            }
            for (lev, &idx) in indices.iter().enumerate() {
                let p_top = ak[idx] + bk[idx] * p_s;
                let p_bot = ak[idx + 1] + bk[idx + 1] * p_s;
                let pf = 0.5 * (p_top + p_bot);
                if pf <= 0.0 || !pf.is_finite() {
                    return Err(FullposError::NumericalError(format!(
                        "ppleta: non-positive full-level pressure {pf} at col {j}, eta {}",
                        idx + 1
                    )));
                }
                dst[lev] = pf;
            }
        }
        Ok(())
    };

    if should_parallelize(ncol * nlev.max(nout)) {
        let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
        try_par_chunks_mut(&mut out, tile_cols * nout, true, |start, chunk| {
            run_tile(start / nout, chunk)
        })?;
    } else {
        run_tile(0, &mut out)?;
    }

    Ok(out)
}

/// Compute target pressures for isentropic potential-temperature surfaces (`GPTET` + `PPLTETA`).
///
/// Supports both dry-air (`YOMCST::RKAPPA = RD / RCPD = 2/7`) when `specific_humidity` is `None`,
/// and CY49R1 moist-air `theta` (`GPRCP` `kappa = R / Cp`) when `specific_humidity` is supplied.
/// When `specific_humidity` is all zeros, dry and moist paths are bit-for-bit identical.
#[allow(clippy::too_many_arguments)]
pub fn pplteta(
    temperature: &[f64],
    specific_humidity: Option<&[f64]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    theta_levels: &[f64],
) -> Result<Vec<f64>> {
    pplteta_impl(
        FloatSliceIn::F64(temperature),
        specific_humidity.map(FloatSliceIn::F64),
        ncol,
        nlev,
        ak,
        bk,
        ps,
        theta_levels,
        &default_custom_thermo(),
    )
}

/// Compute potential-temperature target pressures (`PPLTETA`, CY49R1) with custom
/// [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn pplteta_with_constants(
    temperature: &[f64],
    specific_humidity: Option<&[f64]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    theta_levels: &[f64],
    constants: &ThermodynamicConstants,
) -> Result<Vec<f64>> {
    pplteta_slices(
        FloatSliceRef::F64(temperature),
        specific_humidity.map(FloatSliceRef::F64),
        ncol,
        nlev,
        ak,
        bk,
        ps,
        theta_levels,
        Some(constants),
    )
}

/// Compute potential-temperature target pressures (`PPLTETA`, CY49R1) accepting independent
/// `f32`/`f64` 3D slices via [`FloatSliceRef`] and widening columns in thread-local scratch.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn pplteta_slices(
    temperature: FloatSliceRef<'_>,
    specific_humidity: Option<FloatSliceRef<'_>>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    theta_levels: &[f64],
    constants: Option<&ThermodynamicConstants>,
) -> Result<Vec<f64>> {
    let t_in = FloatSliceIn::from_ref(temperature);
    let q_in = specific_humidity.map(FloatSliceIn::from_ref);
    let tc = resolve_custom_thermo(constants)?;
    pplteta_impl(t_in, q_in, ncol, nlev, ak, bk, ps, theta_levels, &tc)
}

#[allow(clippy::too_many_arguments)]
fn pplteta_impl(
    temperature: FloatSliceIn<'_>,
    specific_humidity: Option<FloatSliceIn<'_>>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    theta_levels: &[f64],
    tc: &CustomThermo,
) -> Result<Vec<f64>> {
    let nout = theta_levels.len();
    if ncol == 0 || nlev <= 1 || nout == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "pplteta requires ncol >= 1, nlev >= 2, nout >= 1; got ({ncol}, {nlev}, {nout})"
        )));
    }
    let ab_nlev = validate_hybrid_ab(ak, bk, 2)?;
    if ab_nlev != nlev {
        return Err(FullposError::dim_mismatch(
            format!("ak/bk length {}", nlev + 1),
            ak.len().to_string(),
        ));
    }
    if ps.len() != ncol {
        return Err(FullposError::dim_mismatch(
            format!("ps length {ncol}"),
            ps.len().to_string(),
        ));
    }
    if temperature.len() != ncol * nlev {
        return Err(FullposError::dim_mismatch(
            format!("temperature length {} ({ncol}x{nlev})", ncol * nlev),
            temperature.len().to_string(),
        ));
    }
    if let Some(q) = specific_humidity {
        if q.len() != ncol * nlev {
            return Err(FullposError::dim_mismatch(
                format!("specific_humidity length {} ({ncol}x{nlev})", ncol * nlev),
                q.len().to_string(),
            ));
        }
    }
    for &th in theta_levels {
        if !th.is_finite() || th <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "pplteta: theta level must be positive and finite, got {th}"
            )));
        }
    }

    let (reversed, _ps_min, _ps_max, has_invalid_ps) =
        validate_target_hybrid_geom(ak, bk, nlev, ps, ncol)?;
    let (ak_c, bk_c) = orient_hybrid_ab(ak, bk, reversed);
    let ak_eff = ak_c.as_ref();
    let bk_eff = bk_c.as_ref();

    const ZSECUR: f64 = 1.0e-10;
    let zusratm = 1.0 / RATM;
    let rkappa_dry = tc.rkappa();
    let prefix = HybridTopPrefix::build_pp(ak_eff, bk_eff);
    let mut out = vec![0.0_f64; ncol * nout];

    struct PpltetaScratch {
        presh: Vec<f64>,
        presf: Vec<f64>,
        theta: Vec<f64>,
        t_buf: ColBuf,
        q_buf: ColBuf,
        prefix_min_theta: Vec<f64>,
        t_rev: Vec<f64>,
        q_rev: Vec<f64>,
    }

    impl PpltetaScratch {
        fn new(
            nlev: usize,
            reversed: bool,
            temperature: FloatSliceIn<'_>,
            specific_humidity: Option<FloatSliceIn<'_>>,
        ) -> Self {
            Self {
                presh: vec![0.0_f64; nlev + 1],
                presf: vec![0.0_f64; nlev],
                theta: vec![0.0_f64; nlev],
                t_buf: ColBuf::for_slice(temperature, nlev),
                q_buf: ColBuf::for_opt_slice(specific_humidity, nlev),
                prefix_min_theta: vec![0.0_f64; nlev],
                t_rev: if reversed {
                    Vec::with_capacity(nlev)
                } else {
                    Vec::new()
                },
                q_rev: if reversed && specific_humidity.is_some() {
                    Vec::with_capacity(nlev)
                } else {
                    Vec::new()
                },
            }
        }
    }

    let run_tile =
        |col_start: usize, out_chunk: &mut [f64], sc: &mut PpltetaScratch| -> Result<()> {
            let tile_cols = out_chunk.len() / nout;

            for local_j in 0..tile_cols {
                let j = col_start + local_j;
                let ps_j = ps[j];
                if has_invalid_ps && (!ps_j.is_finite() || ps_j <= 0.0) {
                    out_chunk[local_j * nout..(local_j + 1) * nout].fill(f64::NAN);
                    continue;
                }
                compute_pp_pressures_col_with_prefix(
                    ak_eff,
                    bk_eff,
                    ps_j,
                    &prefix,
                    &mut sc.presh,
                    &mut sc.presf,
                );
                let t_raw = temperature.read_col_into(j * nlev, nlev, &mut sc.t_buf);
                let t_col = copy_ordered_f64(t_raw, reversed, &mut sc.t_rev);
                let q_col = specific_humidity.map(|q| {
                    let q_raw = q.read_col_into(j * nlev, nlev, &mut sc.q_buf);
                    copy_ordered_f64(q_raw, reversed, &mut sc.q_rev)
                });

                let mut any_nonfinite = false;
                let mut running_min_theta = f64::INFINITY;
                for k in 0..nlev {
                    let pf = sc.presf[k];
                    if pf <= 0.0 || !pf.is_finite() {
                        return Err(FullposError::NumericalError(format!(
                            "pplteta: non-positive full-level pressure {pf} at col {j}, level {k}"
                        )));
                    }
                    let kap = match q_col {
                        Some(qc) => gprcp_point_with(qc[k], *tc).2,
                        None => rkappa_dry,
                    };
                    let th = t_col[k] * (pf * zusratm).powf(-kap);
                    if !th.is_finite() {
                        any_nonfinite = true;
                    }
                    sc.theta[k] = th;
                    if th < running_min_theta {
                        running_min_theta = th;
                    }
                    sc.prefix_min_theta[k] = running_min_theta;
                }

                let dst = &mut out_chunk[local_j * nout..(local_j + 1) * nout];
                if any_nonfinite {
                    dst.fill(f64::NAN);
                    continue;
                }
                for (lev, &pxteta) in theta_levels.iter().enumerate() {
                    // pplteta.F90 lines 88-111: find topmost level where theta < pxteta
                    // via binary search on the fused non-increasing prefix_min_theta envelope.
                    let ilev = sc
                        .prefix_min_theta
                        .partition_point(|&m| m >= pxteta)
                        .min(nlev - 1);
                    let p_target = if ilev == nlev - 1 {
                        sc.presf[nlev - 1]
                    } else if ilev == 0 {
                        sc.presf[0]
                    } else {
                        let zqnn = sc.theta[ilev - 1] - sc.theta[ilev];
                        if zqnn.abs() > ZSECUR {
                            (sc.presf[ilev - 1] - sc.presf[ilev]) * (pxteta - sc.theta[ilev]) / zqnn
                                + sc.presf[ilev]
                        } else {
                            sc.presf[ilev]
                        }
                    };
                    if p_target <= 0.0 || !p_target.is_finite() {
                        return Err(FullposError::NumericalError(format!(
                            "pplteta: invalid target pressure {p_target} at col {j}, level {lev}"
                        )));
                    }
                    dst[lev] = p_target;
                }
            }
            Ok(())
        };

    if should_parallelize(ncol * nlev.max(nout)) {
        let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
        try_par_chunks_mut_with_scratch(
            &mut out,
            tile_cols * nout,
            true,
            || PpltetaScratch::new(nlev, reversed, temperature, specific_humidity),
            |start, chunk, sc| run_tile(start / nout, chunk, sc),
        )?;
    } else {
        let mut sc = PpltetaScratch::new(nlev, reversed, temperature, specific_humidity);
        run_tile(0, &mut out, &mut sc)?;
    }

    Ok(out)
}

/// Full OpenIFS `PPLTP` solver supporting equatorial pressure cap (`pvcap`), multi-step PV
/// search (`ldisopv`, `kiterpv`), and tropopause-folding detection (`ldcp`).
#[allow(clippy::too_many_arguments)]
pub fn ppltp_full(
    pv: &[f64],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    coriolis: &[f64],
    pv_levels: &[f64],
    pvcap: f64,
    kiterpv: usize,
    ldisopv: bool,
    ldcp: bool,
) -> Result<(Vec<f64>, Vec<f64>)> {
    ppltp_full_impl(
        FloatSliceIn::F64(pv),
        ncol,
        nlev,
        ak,
        bk,
        ps,
        coriolis,
        pv_levels,
        pvcap,
        kiterpv,
        ldisopv,
        ldcp,
    )
}

#[allow(clippy::too_many_arguments)]
fn ppltp_full_impl(
    pv: FloatSliceIn<'_>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    coriolis: &[f64],
    pv_levels: &[f64],
    pvcap: f64,
    kiterpv: usize,
    ldisopv: bool,
    ldcp: bool,
) -> Result<(Vec<f64>, Vec<f64>)> {
    let nout = pv_levels.len();
    if ncol == 0 || nlev <= 1 || nout == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "ppltp requires ncol >= 1, nlev >= 2, nout >= 1; got ({ncol}, {nlev}, {nout})"
        )));
    }
    let ab_nlev = validate_hybrid_ab(ak, bk, 2)?;
    if ab_nlev != nlev {
        return Err(FullposError::dim_mismatch(
            format!("ak/bk length {}", nlev + 1),
            ak.len().to_string(),
        ));
    }
    if ps.len() != ncol || coriolis.len() != ncol {
        return Err(FullposError::dim_mismatch(
            format!("ps and coriolis length {ncol}"),
            format!("({}, {})", ps.len(), coriolis.len()),
        ));
    }
    if pv.len() != ncol * nlev {
        return Err(FullposError::dim_mismatch(
            format!("pv length {} ({ncol}x{nlev})", ncol * nlev),
            pv.len().to_string(),
        ));
    }
    for &lv in pv_levels {
        if !lv.is_finite() || lv <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "ppltp: PV level must be positive and finite, got {lv}"
            )));
        }
    }

    let (reversed, _ps_min, _ps_max, has_invalid_ps) =
        validate_target_hybrid_geom(ak, bk, nlev, ps, ncol)?;
    let (ak_c, bk_c) = orient_hybrid_ab(ak, bk, reversed);
    let ak_eff = ak_c.as_ref();
    let bk_eff = bk_c.as_ref();

    const ZSECUR: f64 = 1.0e-10;
    let prefix = HybridTopPrefix::build_pp(ak_eff, bk_eff);
    let mut out_pres = vec![0.0_f64; ncol * nout];
    let mut out_cp2d = vec![0.0_f64; ncol * nout];

    struct PpltpScratch {
        presh: Vec<f64>,
        presf: Vec<f64>,
        zpvplus: Vec<f64>,
        pv_buf: ColBuf,
        pv_rev: Vec<f64>,
    }

    impl PpltpScratch {
        fn new(nlev: usize, reversed: bool, pv: FloatSliceIn<'_>) -> Self {
            Self {
                presh: vec![0.0_f64; nlev + 1],
                presf: vec![0.0_f64; nlev],
                zpvplus: vec![0.0_f64; nlev],
                pv_buf: ColBuf::for_slice(pv, nlev),
                pv_rev: if reversed {
                    Vec::with_capacity(nlev)
                } else {
                    Vec::new()
                },
            }
        }
    }

    let run_tile = |col_start: usize,
                    p_chunk: &mut [f64],
                    cp_chunk: &mut [f64],
                    sc: &mut PpltpScratch|
     -> Result<()> {
        let tile_cols = p_chunk.len() / nout;

        for local_j in 0..tile_cols {
            let j = col_start + local_j;
            let ps_j = ps[j];
            if has_invalid_ps && (!ps_j.is_finite() || ps_j <= 0.0) {
                p_chunk[local_j * nout..(local_j + 1) * nout].fill(f64::NAN);
                cp_chunk[local_j * nout..(local_j + 1) * nout].fill(f64::NAN);
                continue;
            }
            compute_pp_pressures_col_with_prefix(
                ak_eff,
                bk_eff,
                ps_j,
                &prefix,
                &mut sc.presh,
                &mut sc.presf,
            );
            let sign_cor = if coriolis[j].is_nan() {
                f64::NAN
            } else {
                fortran_sign(1.0, coriolis[j])
            };
            let pv_raw = pv.read_col_into(j * nlev, nlev, &mut sc.pv_buf);
            let pv_col = copy_ordered_f64(pv_raw, reversed, &mut sc.pv_rev);
            for k in 0..nlev {
                sc.zpvplus[k] = sign_cor * pv_col[k];
            }

            // 1-based first level with presf >= pvcap (ppltp.F90 ISRCHFGE)
            let ilevsec = isrchfge(&sc.presf, pvcap);

            let p_dst = &mut p_chunk[local_j * nout..(local_j + 1) * nout];
            let cp_dst = &mut cp_chunk[local_j * nout..(local_j + 1) * nout];

            for (lev, &pxtoup) in pv_levels.iter().enumerate() {
                if ldcp {
                    // LDCP == .TRUE. branch (ppltp.F90 lines 116-188)
                    let sub = &sc.zpvplus[1..nlev]; // Fortran ZPVPLUS(JL, 2:KFLEV)
                    let mut ilev = if ldisopv {
                        isrchfltpv(sub, pxtoup, kiterpv)?
                    } else {
                        isrchflt(sub, pxtoup)?
                    };
                    ilev += 1; // 1-based in 1..=nlev+1
                    let ilevi = ilev.max(ilevsec);
                    let prpres = if ilevi <= 1 || ilevi > nlev {
                        let idx = ilevi.clamp(1, nlev) - 1;
                        if sc.zpvplus[..ilevi.min(nlev)].iter().any(|v| v.is_nan()) {
                            f64::NAN
                        } else {
                            sc.presf[idx]
                        }
                    } else {
                        let diff = sc.zpvplus[ilevi - 2] - sc.zpvplus[ilevi - 1];
                        if diff.is_nan() || sc.zpvplus[ilevi - 1].is_nan() {
                            f64::NAN
                        } else {
                            let zqnn = if ldisopv {
                                if diff >= 0.0 {
                                    diff.max(ZSECUR)
                                } else {
                                    diff.min(-ZSECUR)
                                }
                            } else {
                                diff.max(ZSECUR)
                            };
                            let ilev_idx = ilev.clamp(2, nlev);
                            let p_interp = (sc.presf[ilev_idx - 2] - sc.presf[ilev_idx - 1])
                                * (pxtoup - sc.zpvplus[ilevi - 1])
                                / zqnn
                                + sc.presf[ilevi - 1];
                            let cap_idx = ilevsec.clamp(1, nlev) - 1;
                            if p_interp.is_nan() {
                                f64::NAN
                            } else {
                                p_interp.max(sc.presf[cap_idx])
                            }
                        }
                    };
                    p_dst[lev] = prpres;

                    let ileflev = nlev.saturating_sub(ilev).max(1);
                    let start0 = ilev.clamp(1, nlev) - 1;
                    let end0 = (start0 + ileflev).min(nlev);
                    let ilev2 = isrchfge(&sc.zpvplus[start0..end0], pxtoup);
                    cp_dst[lev] = if ilev2 > ileflev { 0.0 } else { 1.0 };
                } else {
                    // LDCP == .FALSE. branch (ppltp.F90 lines 189-245)
                    let ilevsec_clamped = ilevsec.clamp(1, nlev);
                    let sub = &sc.zpvplus[ilevsec_clamped - 1..nlev];
                    let ilev_rel = if ldisopv {
                        isrchfltpv(sub, pxtoup, kiterpv)?
                    } else {
                        isrchflt(sub, pxtoup)?
                    };
                    let ilev = (ilev_rel + ilevsec_clamped - 1).max(ilevsec_clamped);
                    let prpres = if ilev == ilevsec_clamped || ilev > nlev {
                        let idx = ilev.min(nlev) - 1;
                        if sc.zpvplus[ilevsec_clamped - 1..ilev.min(nlev)]
                            .iter()
                            .any(|v| v.is_nan())
                        {
                            f64::NAN
                        } else {
                            sc.presf[idx]
                        }
                    } else {
                        let i = ilev; // 1-based in 2..=nlev
                        let diff = sc.zpvplus[i - 2] - sc.zpvplus[i - 1];
                        if diff.is_nan() || sc.zpvplus[i - 1].is_nan() {
                            f64::NAN
                        } else {
                            let zqnn = diff.max(ZSECUR);
                            let p_interp = (sc.presf[i - 2] - sc.presf[i - 1])
                                * (pxtoup - sc.zpvplus[i - 1])
                                / zqnn
                                + sc.presf[i - 1];
                            if p_interp.is_nan() {
                                f64::NAN
                            } else {
                                p_interp.max(sc.presf[ilevsec_clamped - 1])
                            }
                        }
                    };
                    p_dst[lev] = prpres;
                    cp_dst[lev] = 0.0;
                }
            }
        }
        Ok(())
    };

    if should_parallelize(ncol * nlev.max(nout)) {
        let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
        let jobs: Vec<_> = out_pres
            .chunks_mut(tile_cols * nout)
            .zip(out_cp2d.chunks_mut(tile_cols * nout))
            .enumerate()
            .map(|(tile_idx, (pc, cc))| (tile_idx * tile_cols, pc, cc))
            .collect();
        try_par_for_each_vec_with_scratch(
            jobs,
            true,
            || PpltpScratch::new(nlev, reversed, pv),
            |(col_start, pc, cc), sc| run_tile(col_start, pc, cc, sc),
        )?;
    } else {
        let mut sc = PpltpScratch::new(nlev, reversed, pv);
        run_tile(0, &mut out_pres, &mut out_cp2d, &mut sc)?;
    }

    Ok((out_pres, out_cp2d))
}

/// Compute target pressures for potential-vorticity surfaces (`PPLTP`, default `PVCAP = 1e-10`)
/// accepting `f32`/`f64` PV slices via [`FloatSliceRef`] and widening columns in thread-local scratch.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn ppltp_slices(
    pv: FloatSliceRef<'_>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    coriolis: &[f64],
    pv_levels: &[f64],
) -> Result<Vec<f64>> {
    let (pres, _) = ppltp_full_impl(
        FloatSliceIn::from_ref(pv),
        ncol,
        nlev,
        ak,
        bk,
        ps,
        coriolis,
        pv_levels,
        1.0e-10,
        1,
        false,
        false,
    )?;
    Ok(pres)
}

/// Compute target pressures for potential-vorticity surfaces (`PPLTP`, default `PVCAP = 1e-10`).
#[allow(clippy::too_many_arguments)]
pub fn ppltp(
    pv: &[f64],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    coriolis: &[f64],
    pv_levels: &[f64],
) -> Result<Vec<f64>> {
    let (pres, _) = ppltp_full(
        pv, ncol, nlev, ak, bk, ps, coriolis, pv_levels, 1.0e-10, 1, false, false,
    )?;
    Ok(pres)
}

/// Single-column OpenIFS CY49R1 `PPLTW` kernel (`ppltw.F90`, single-precision safe).
///
/// Faithfully implements CY49R1:
/// - `ZSECUR = T::EPSILON * 1000` (replacing legacy hardcoded `1e-12` that broke under `f32`)
/// - Tropospheric search below `ilevtop` (derived from `stz < RZTROP`)
/// - Up to 2 crossing detection (selecting the higher tropospheric crossing when 2 exist)
/// - `PXGEO = MAX(PXGEO, 0.0)` non-negative geopotential clamp.
#[inline]
pub(crate) fn ppltw_col_with_tc<T: FullposFloat>(
    pgeo_col: &[T],
    pt_col: &[T],
    ilevtop: usize,
    nlextrap: usize,
    target_temp: T,
    tc: &CustomThermo,
) -> T {
    if target_temp.to_f64().is_nan() {
        return target_temp;
    }
    let nlev = pgeo_col.len();
    let zsecur = T::from_f64(T::EPSILON.to_f64() * 1000.0);
    let neg_zsecur = T::from_f64(-zsecur.to_f64());

    let mut ilevt = [nlev - 1; 2];
    let mut ilevb = [nlev.saturating_sub(2); 2];
    let mut inlev = 0usize;
    let mut lldone = false;

    let iendlev = ilevtop + 1;
    if iendlev < nlev {
        for jlev in (iendlev..nlev).rev() {
            if !lldone {
                // Evaluate in working precision T so f32/f64 precision matches CY49R1 JPRB.
                let pt_b = pt_col[jlev];
                let pt_t = pt_col[jlev - 1];
                let zdiff = T::from_f64(pt_b.to_f64() - target_temp.to_f64());
                let zprod = T::from_f64(zdiff.to_f64() * (target_temp.to_f64() - pt_t.to_f64()));
                if zdiff > neg_zsecur && zprod > neg_zsecur {
                    ilevt[inlev] = jlev - 1;
                    ilevb[inlev] = jlev;
                    inlev += 1;
                }
                if inlev >= 2 {
                    lldone = true;
                }
            }
        }
    }

    let pxgeo = if inlev == 0 {
        let slice = &pt_col[ilevtop..nlev];
        let mut t_max = slice[0];
        let mut t_min = slice[0];
        let mut has_nan = t_max.to_f64().is_nan();
        for &v in &slice[1..] {
            if v.to_f64().is_nan() {
                has_nan = true;
                break;
            }
            t_max = t_max.max_val(v);
            t_min = t_min.min_val(v);
        }
        if has_nan {
            T::from_f64(f64::NAN)
        } else if t_max < target_temp {
            let idx = nlextrap.min(nlev - 1);
            T::from_f64(
                pgeo_col[idx].to_f64()
                    + (target_temp.to_f64() - pt_col[idx].to_f64()) * tc.g() / RDTDZ1,
            )
        } else if t_min > target_temp {
            pgeo_col[ilevtop]
        } else {
            T::from_f64(f64::NAN)
        }
    } else {
        let it = ilevt[inlev - 1];
        let ib = ilevb[inlev - 1];
        let mut zdt = T::from_f64(pt_col[it].to_f64() - pt_col[ib].to_f64());
        let zdp = T::from_f64(pgeo_col[it].to_f64() - pgeo_col[ib].to_f64());
        let mut zinct = T::from_f64(target_temp.to_f64() - pt_col[ib].to_f64());
        if zdt.abs() < zsecur {
            zinct = T::ZERO;
            zdt = T::ONE;
        }
        T::from_f64(pgeo_col[ib].to_f64() + zinct.to_f64() * zdp.to_f64() / zdt.to_f64())
    };

    if pxgeo.to_f64().is_nan() {
        pxgeo
    } else {
        pxgeo.max_val(T::ZERO)
    }
}

/// Find `ILEVTOP` from standard altitude profile `stz` (`ppltw.F90` lines 102-107).
#[inline]
pub(crate) fn ppltw_ilevtop(stz: &[f64]) -> usize {
    for (jlev, &z) in stz.iter().enumerate().skip(1) {
        if z < RZTROP {
            return jlev - 1;
        }
    }
    0
}

/// Find `NLEXTRAP` from standard altitude profile `stz` (`susta.F90`, `hextrap_m = 150.0 m`).
#[inline]
pub(crate) fn ppltw_nlextrap_with_hextrap(stz: &[f64], hextrap_m: f64) -> usize {
    let nlev = stz.len();
    let mut nlextrap = nlev - 1;
    let mut zmin = 1.0e12_f64;
    for k in (0..nlev).rev() {
        let dz = (stz[k] - hextrap_m).abs();
        if dz < zmin {
            nlextrap = k;
        }
        zmin = zmin.min(dz);
    }
    nlextrap
}

/// Find per-column `(ilevtop, nlextrap)` from geopotential `pgeo_col` when ICAO `STZ` is absent.
#[inline]
fn ppltw_col_bounds<T: FullposFloat>(pgeo_col: &[T], rg: f64, hextrap_m: f64) -> (usize, usize) {
    let nlev = pgeo_col.len();
    let mut ilevtop = 0usize;
    for (jlev, &g) in pgeo_col.iter().enumerate().skip(1) {
        if g.to_f64() / rg < RZTROP {
            ilevtop = jlev - 1;
            break;
        }
    }
    let mut nlextrap = nlev - 1;
    let mut zmin = 1.0e12_f64;
    for k in (0..nlev).rev() {
        let dz = (pgeo_col[k].to_f64() / rg - hextrap_m).abs();
        if dz < zmin {
            nlextrap = k;
        }
        zmin = zmin.min(dz);
    }
    (ilevtop, nlextrap)
}

/// Compute geopotential of a target temperature/wet-bulb temperature (`PPLTW`, CY49R1).
///
/// Implements the CY49R1 single-precision-safe guard `ZSECUR = T::EPSILON * 1000`
/// (replacing the legacy hardcoded `1e-12` threshold that broke under `f32`) and
/// `MAX(PXGEO, 0.0)`.
pub fn ppltw<T: FullposFloat>(
    pgeo: &[T],
    pt: &[T],
    ncol: usize,
    nlev: usize,
    target_temp: T,
) -> Result<Vec<T>> {
    ppltw_impl(
        pgeo,
        pt,
        ncol,
        nlev,
        target_temp,
        &default_custom_thermo(),
        &PpExtrapConfig::default(),
    )
}

/// Compute geopotential of a target temperature/wet-bulb temperature (`PPLTW`, CY49R1) with
/// custom [`ThermodynamicConstants`].
pub fn ppltw_with_constants<T: FullposFloat>(
    pgeo: &[T],
    pt: &[T],
    ncol: usize,
    nlev: usize,
    target_temp: T,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    ppltw_with_config(
        pgeo,
        pt,
        ncol,
        nlev,
        target_temp,
        Some(constants),
        &PpExtrapConfig::default(),
    )
}

/// Compute geopotential of a target temperature/wet-bulb temperature (`PPLTW`, CY49R1) with
/// optional [`ThermodynamicConstants`] and explicit [`PpExtrapConfig`].
pub fn ppltw_with_config<T: FullposFloat>(
    pgeo: &[T],
    pt: &[T],
    ncol: usize,
    nlev: usize,
    target_temp: T,
    constants: Option<&ThermodynamicConstants>,
    extrap: &PpExtrapConfig,
) -> Result<Vec<T>> {
    extrap.validate()?;
    let tc = resolve_custom_thermo(constants)?;
    ppltw_impl(pgeo, pt, ncol, nlev, target_temp, &tc, extrap)
}

fn ppltw_impl<T: FullposFloat>(
    pgeo: &[T],
    pt: &[T],
    ncol: usize,
    nlev: usize,
    target_temp: T,
    tc: &CustomThermo,
    extrap: &PpExtrapConfig,
) -> Result<Vec<T>> {
    if ncol == 0 || nlev <= 1 {
        return Err(FullposError::InvalidArgument(format!(
            "ppltw requires ncol >= 1 and nlev >= 2, got ({ncol}, {nlev})"
        )));
    }
    let total = ncol * nlev;
    if pgeo.len() != total || pt.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("pgeo and pt length {total} ({ncol}x{nlev})"),
            format!("({}, {})", pgeo.len(), pt.len()),
        ));
    }

    let rg = tc.g();
    let hextrap_m = extrap.hextrap_m;
    let mut out = vec![T::ZERO; ncol];
    let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
    par_chunks_mut(
        &mut out,
        tile_cols,
        should_parallelize(total),
        |start, chunk| {
            for (off, dst) in chunk.iter_mut().enumerate() {
                let j = start + off;
                let r = j * nlev..(j + 1) * nlev;
                let (ilevtop, nlextrap) = ppltw_col_bounds(&pgeo[r.clone()], rg, hextrap_m);
                *dst =
                    ppltw_col_with_tc(&pgeo[r.clone()], &pt[r], ilevtop, nlextrap, target_temp, tc);
            }
        },
    );
    Ok(out)
}

/// Build a `NaN`-safe non-increasing prefix-minimum envelope over `geoph_levels` (`pin_geoph[1..=nlev]`).
///
/// Uses `+inf` as the identity element because `target_phi - (+inf) >= 0.0` is `false` for
/// every IEEE-754 `f64` value of `target_phi` (including `+inf`, `-inf`, and `NaN`).
#[inline]
fn build_prefix_min_geoph(geoph_levels: &[f64], out: &mut [f64]) {
    let mut running_min = f64::INFINITY;
    for (dst, &phi) in out.iter_mut().zip(geoph_levels.iter()) {
        if phi < running_min {
            running_min = phi;
        }
        *dst = running_min;
    }
}

/// Select the 1-based half-level bracket index `il` in `1..=nlev` on a non-increasing,
/// `NaN`-free slice (`pin_geoph[1..=nlev]` or its `prefix_min_geoph` envelope) using
/// `partition_point` with exact IEEE-754 predicate `!(target_phi - phi >= 0.0)`.
#[inline]
fn fpps_select_bracket_sorted(non_increasing_levels: &[f64], target_phi: f64) -> usize {
    let nlev = non_increasing_levels.len();
    let pos = non_increasing_levels.partition_point(|&phi| !(target_phi - phi >= 0.0));
    pos.min(nlev - 1) + 1
}

/// Select the 1-based half-level bracket index `il` in `1..=nlev` via a forward early-exit
/// scan, preserving exact parity with the reverse scan for arbitrary (non-monotonic or `NaN`)
/// profiles when `nout == 1`.
#[inline]
fn fpps_select_bracket_linear(geoph_levels: &[f64], target_phi: f64) -> usize {
    let nlev = geoph_levels.len();
    for (idx, &phi) in geoph_levels.iter().enumerate() {
        if target_phi - phi >= 0.0 {
            return idx + 1;
        }
    }
    nlev
}

/// Single-column OpenIFS `FPPS` pressure inversion (`fpps.F90` lines 113-164).
#[allow(clippy::too_many_arguments)]
pub(crate) fn fpps_col_with_tc(
    pin_geoph: &[f64],
    pout_geop: &[f64],
    pt: &[f64],
    pr: &[f64],
    presh: &[f64],
    pst: f64,
    out_pres: &mut [f64],
    tc: &CustomThermo,
    extrap: &PpExtrapConfig,
    geoph_monotonic_finite: bool,
    mut prefix_min_geoph: Option<&mut [f64]>,
) {
    let nlev = pt.len();
    let zdtdphi = RDTDZ1 / tc.g();
    let zsurf_pres = presh[nlev];
    let zin_orog = pin_geoph[nlev];
    let geoph_levels = &pin_geoph[1..=nlev];
    let use_envelope = !geoph_monotonic_finite && pout_geop.len() > 1 && prefix_min_geoph.is_some();
    let mut envelope_ready = false;

    for (jlp, &target_phi) in pout_geop.iter().enumerate() {
        let zmdphis = zin_orog - target_phi;
        let za = if zmdphis >= 0.0 { 1.0 } else { 0.0 };

        let zpblo = if za > 0.0 {
            let ztsc = pst - zdtdphi * zmdphis;
            pppmer_point_with_config(zsurf_pres, zmdphis, pst, ztsc, false, *tc, extrap)
        } else {
            0.0
        };

        let zpabv = if za < 1.0 {
            // Find smallest half-level index il in 1..=nlev with target_phi - pin_geoph[il] >= 0.0.
            let il = if geoph_monotonic_finite {
                fpps_select_bracket_sorted(geoph_levels, target_phi)
            } else if use_envelope {
                if let Some(env) = prefix_min_geoph.as_deref_mut() {
                    if !envelope_ready {
                        build_prefix_min_geoph(geoph_levels, &mut env[..nlev]);
                        envelope_ready = true;
                    }
                    fpps_select_bracket_sorted(&env[..nlev], target_phi)
                } else {
                    fpps_select_bracket_linear(geoph_levels, target_phi)
                }
            } else {
                fpps_select_bracket_linear(geoph_levels, target_phi)
            };
            presh[il] * ((pin_geoph[il] - target_phi) / (pr[il - 1] * pt[il - 1])).exp()
        } else {
            0.0
        };

        out_pres[jlp] = za * zpblo + (1.0 - za) * zpabv;
    }
}

/// Invert arbitrary target geopotentials `(ncol, nout)` to pressures via OpenIFS `FPPS` (`fpps.F90`).
#[allow(clippy::too_many_arguments)]
pub fn fpps_raw(
    pin_geoph: &[f64],
    pout_geop: &[f64],
    pt: &[f64],
    pr: &[f64],
    presh: &[f64],
    pst: &[f64],
    ncol: usize,
    nlev: usize,
    nout: usize,
) -> Result<Vec<f64>> {
    fpps_raw_impl(
        pin_geoph,
        pout_geop,
        pt,
        pr,
        presh,
        pst,
        ncol,
        nlev,
        nout,
        &default_custom_thermo(),
    )
}

/// Invert arbitrary target geopotentials `(ncol, nout)` to pressures via OpenIFS `FPPS` with
/// custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn fpps_raw_with_constants(
    pin_geoph: &[f64],
    pout_geop: &[f64],
    pt: &[f64],
    pr: &[f64],
    presh: &[f64],
    pst: &[f64],
    ncol: usize,
    nlev: usize,
    nout: usize,
    constants: &ThermodynamicConstants,
) -> Result<Vec<f64>> {
    let tc = resolve_custom_thermo(Some(constants))?;
    fpps_raw_impl(
        pin_geoph, pout_geop, pt, pr, presh, pst, ncol, nlev, nout, &tc,
    )
}

#[allow(clippy::too_many_arguments)]
fn fpps_raw_impl(
    pin_geoph: &[f64],
    pout_geop: &[f64],
    pt: &[f64],
    pr: &[f64],
    presh: &[f64],
    pst: &[f64],
    ncol: usize,
    nlev: usize,
    nout: usize,
    tc: &CustomThermo,
) -> Result<Vec<f64>> {
    if ncol == 0 || nlev == 0 || nout == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "fpps_raw requires positive dimensions, got ({ncol}, {nlev}, {nout})"
        )));
    }
    let nlev_h = nlev + 1;
    if pin_geoph.len() != ncol * nlev_h
        || presh.len() != ncol * nlev_h
        || pt.len() != ncol * nlev
        || pr.len() != ncol * nlev
        || pout_geop.len() != ncol * nout
        || pst.len() != ncol
    {
        return Err(FullposError::dim_mismatch(
            format!("fpps_raw shapes for ({ncol}, {nlev}, {nout})"),
            format!(
                "geoph={}, presh={}, pt={}, pr={}, out_geop={}, pst={}",
                pin_geoph.len(),
                presh.len(),
                pt.len(),
                pr.len(),
                pout_geop.len(),
                pst.len()
            ),
        ));
    }

    let mut out = vec![0.0_f64; ncol * nout];
    let run_tile = |col_start: usize, out_chunk: &mut [f64], prefix_min_geoph: &mut [f64]| {
        let tile_cols = out_chunk.len() / nout;
        for local_j in 0..tile_cols {
            let j = col_start + local_j;
            let env = if nout > 1 {
                Some(&mut prefix_min_geoph[..])
            } else {
                None
            };
            fpps_col_with_tc(
                &pin_geoph[j * nlev_h..(j + 1) * nlev_h],
                &pout_geop[j * nout..(j + 1) * nout],
                &pt[j * nlev..(j + 1) * nlev],
                &pr[j * nlev..(j + 1) * nlev],
                &presh[j * nlev_h..(j + 1) * nlev_h],
                pst[j],
                &mut out_chunk[local_j * nout..(local_j + 1) * nout],
                tc,
                &PpExtrapConfig::default(),
                false,
                env,
            );
        }
    };

    let make_scratch = || {
        if nout > 1 {
            vec![0.0_f64; nlev]
        } else {
            Vec::new()
        }
    };

    if should_parallelize(ncol * nlev.max(nout)) {
        let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
        par_chunks_mut_with_scratch(
            &mut out,
            tile_cols * nout,
            true,
            make_scratch,
            |start, chunk, sc| {
                run_tile(start / nout, chunk, sc);
            },
        );
    } else {
        let mut sc = make_scratch();
        run_tile(0, &mut out, &mut sc);
    }
    Ok(out)
}

/// Invert height surfaces (`height_levels_m` in metres above orography or above MSL) to target
/// pressures via OpenIFS CY49R1 `GPHPRE` + `GPRCP` + `GPGEO` + `FPPS`.
///
/// Uses cache-resident column tiling (zero full-grid intermediate allocations).
#[allow(clippy::too_many_arguments)]
pub fn fpps(
    temperature: &[f64],
    specific_humidity: Option<&[f64]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: &[f64],
    height_levels_m: &[f64],
    above_sea: bool,
) -> Result<Vec<f64>> {
    fpps_with_constants(
        temperature,
        specific_humidity,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        orography_geopotential,
        height_levels_m,
        above_sea,
        &ThermodynamicConstants::default(),
    )
}

/// Invert height surfaces (`height_levels_m`) to target pressures via OpenIFS CY49R1 `FPPS`
/// with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn fpps_with_constants(
    temperature: &[f64],
    specific_humidity: Option<&[f64]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: &[f64],
    height_levels_m: &[f64],
    above_sea: bool,
    constants: &ThermodynamicConstants,
) -> Result<Vec<f64>> {
    fpps_with_config(
        temperature,
        specific_humidity,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        orography_geopotential,
        height_levels_m,
        above_sea,
        Some(constants),
        &PpExtrapConfig::default(),
    )
}

/// Invert height surfaces (`height_levels_m`) to target pressures via OpenIFS CY49R1 `FPPS`
/// with optional [`ThermodynamicConstants`] and explicit [`PpExtrapConfig`].
#[allow(clippy::too_many_arguments)]
pub fn fpps_with_config(
    temperature: &[f64],
    specific_humidity: Option<&[f64]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: &[f64],
    height_levels_m: &[f64],
    above_sea: bool,
    constants: Option<&ThermodynamicConstants>,
    extrap: &PpExtrapConfig,
) -> Result<Vec<f64>> {
    fpps_slices(
        FloatSliceRef::F64(temperature),
        specific_humidity.map(FloatSliceRef::F64),
        ncol,
        nlev,
        ak,
        bk,
        ps,
        orography_geopotential,
        height_levels_m,
        above_sea,
        constants,
        extrap,
    )
}

/// Invert height surfaces (`height_levels_m`) to target pressures via OpenIFS CY49R1 `FPPS`,
/// accepting independent `f32`/`f64` 3D slices via [`FloatSliceRef`] and widening columns in
/// thread-local scratch.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn fpps_slices(
    temperature: FloatSliceRef<'_>,
    specific_humidity: Option<FloatSliceRef<'_>>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: &[f64],
    height_levels_m: &[f64],
    above_sea: bool,
    constants: Option<&ThermodynamicConstants>,
    extrap: &PpExtrapConfig,
) -> Result<Vec<f64>> {
    extrap.validate()?;
    let t_in = FloatSliceIn::from_ref(temperature);
    let q_in = specific_humidity.map(FloatSliceIn::from_ref);
    let tc = resolve_custom_thermo(constants)?;
    fpps_impl(
        t_in,
        q_in,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        orography_geopotential,
        height_levels_m,
        above_sea,
        &tc,
        extrap,
    )
}

#[allow(clippy::too_many_arguments)]
fn fpps_impl(
    temperature: FloatSliceIn<'_>,
    specific_humidity: Option<FloatSliceIn<'_>>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: &[f64],
    height_levels_m: &[f64],
    above_sea: bool,
    tc: &CustomThermo,
    extrap: &PpExtrapConfig,
) -> Result<Vec<f64>> {
    let nout = height_levels_m.len();
    if ncol == 0 || nlev <= 1 || nout == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "fpps requires ncol >= 1, nlev >= 2, nout >= 1; got ({ncol}, {nlev}, {nout})"
        )));
    }
    let ab_nlev = validate_hybrid_ab(ak, bk, 2)?;
    if ab_nlev != nlev {
        return Err(FullposError::dim_mismatch(
            format!("ak/bk length {}", nlev + 1),
            ak.len().to_string(),
        ));
    }
    if ps.len() != ncol || orography_geopotential.len() != ncol {
        return Err(FullposError::dim_mismatch(
            format!("ps and orography_geopotential length {ncol}"),
            format!("({}, {})", ps.len(), orography_geopotential.len()),
        ));
    }
    if temperature.len() != ncol * nlev {
        return Err(FullposError::dim_mismatch(
            format!("temperature length {} ({ncol}x{nlev})", ncol * nlev),
            temperature.len().to_string(),
        ));
    }
    if let Some(q) = specific_humidity {
        if q.len() != ncol * nlev {
            return Err(FullposError::dim_mismatch(
                format!("specific_humidity length {} ({ncol}x{nlev})", ncol * nlev),
                q.len().to_string(),
            ));
        }
    }

    let min_height = if above_sea { -10_000.0 } else { 0.0 };
    for &h in height_levels_m {
        if !h.is_finite() || h < min_height {
            return Err(FullposError::InvalidArgument(format!(
                "height level must be finite and >= {min_height} m, got {h}"
            )));
        }
    }

    let (reversed, ps_min, ps_max, has_invalid_ps) =
        validate_target_hybrid_geom(ak, bk, nlev, ps, ncol)?;
    let (ak_c, bk_c) = orient_hybrid_ab(ak, bk, reversed);
    let ak_eff = ak_c.as_ref();
    let bk_eff = bk_c.as_ref();

    let (vdelb, vc) = build_vdelb_vc(ak_eff, bk_eff);
    let top_pressure = tc.top_pressure();
    let has_zero_top = ak_eff[0] + bk_eff[0] * ps_min <= top_pressure
        || ak_eff[0] + bk_eff[0] * ps_max <= top_pressure;
    let prefix = HybridTopPrefix::build_gphpre(
        ak_eff,
        bk_eff,
        &vdelb,
        &vc,
        has_zero_top,
        top_pressure,
        true,
    )?;
    let rd = tc.rd();
    let rg = tc.g();

    struct FppsScratch {
        presh: Vec<f64>,
        presf: Vec<f64>,
        delp: Vec<f64>,
        rdelp: Vec<f64>,
        lnpr: Vec<f64>,
        alph: Vec<f64>,
        rtgr: Vec<f64>,
        rgas: Vec<f64>,
        geoph: Vec<f64>,
        geopf: Vec<f64>,
        prefix_min_geoph: Vec<f64>,
        target_geop: Vec<f64>,
        t_buf: ColBuf,
        q_buf: ColBuf,
        t_rev: Vec<f64>,
        q_rev: Vec<f64>,
    }

    impl FppsScratch {
        fn new(
            nlev: usize,
            nout: usize,
            rd: f64,
            reversed: bool,
            temperature: FloatSliceIn<'_>,
            specific_humidity: Option<FloatSliceIn<'_>>,
        ) -> Self {
            Self {
                presh: vec![0.0_f64; nlev + 1],
                presf: vec![0.0_f64; nlev],
                delp: vec![0.0_f64; nlev],
                rdelp: vec![0.0_f64; nlev],
                lnpr: vec![0.0_f64; nlev],
                alph: vec![0.0_f64; nlev],
                rtgr: vec![0.0_f64; nlev],
                rgas: vec![rd; nlev],
                geoph: vec![0.0_f64; nlev + 1],
                geopf: vec![0.0_f64; nlev],
                prefix_min_geoph: if nout > 1 {
                    vec![0.0_f64; nlev]
                } else {
                    Vec::new()
                },
                target_geop: vec![0.0_f64; nout],
                t_buf: ColBuf::for_slice(temperature, nlev),
                q_buf: ColBuf::for_opt_slice(specific_humidity, nlev),
                t_rev: if reversed {
                    Vec::with_capacity(nlev)
                } else {
                    Vec::new()
                },
                q_rev: if reversed && specific_humidity.is_some() {
                    Vec::with_capacity(nlev)
                } else {
                    Vec::new()
                },
            }
        }
    }

    let mut out = vec![0.0_f64; ncol * nout];
    let run_tile = |col_start: usize, out_chunk: &mut [f64], sc: &mut FppsScratch| -> Result<()> {
        let tile_cols = out_chunk.len() / nout;

        for local_j in 0..tile_cols {
            let j = col_start + local_j;
            let ps_j = ps[j];
            if has_invalid_ps && (!ps_j.is_finite() || ps_j <= 0.0) {
                out_chunk[local_j * nout..(local_j + 1) * nout].fill(f64::NAN);
                continue;
            }
            gphpre_col_with_prefix(
                ak_eff,
                bk_eff,
                &vdelb,
                &vc,
                ps_j,
                has_zero_top,
                top_pressure,
                true,
                &prefix,
                &mut sc.presh,
                &mut sc.presf,
                &mut sc.delp,
                &mut sc.rdelp,
                &mut sc.lnpr,
                &mut sc.alph,
                &mut sc.rtgr,
            )?;

            let t_raw = temperature.read_col_into(j * nlev, nlev, &mut sc.t_buf);
            let t_col = copy_ordered_f64(t_raw, reversed, &mut sc.t_rev);
            if let Some(q) = specific_humidity {
                let q_raw = q.read_col_into(j * nlev, nlev, &mut sc.q_buf);
                let q_col = copy_ordered_f64(q_raw, reversed, &mut sc.q_rev);
                for k in 0..nlev {
                    sc.rgas[k] = gprcp_point_with(q_col[k], *tc).0;
                }
            }

            let orog = orography_geopotential[j];
            let geoph_monotonic = gpgeo_col_monotonic(
                t_col,
                &sc.rgas,
                &sc.lnpr,
                &sc.alph,
                orog,
                &mut sc.geoph,
                &mut sc.geopf,
            );

            for (lev, &h) in height_levels_m.iter().enumerate() {
                sc.target_geop[lev] = if above_sea { rg * h } else { orog + rg * h };
            }

            let dst = &mut out_chunk[local_j * nout..(local_j + 1) * nout];
            let (tstar, _) =
                ctstar_point_with_tc(t_col[nlev - 1], ps_j, sc.presf[nlev - 1], orog, *tc);
            let env = if nout > 1 {
                Some(&mut sc.prefix_min_geoph[..])
            } else {
                None
            };
            fpps_col_with_tc(
                &sc.geoph,
                &sc.target_geop,
                t_col,
                &sc.rgas,
                &sc.presh,
                tstar,
                dst,
                tc,
                extrap,
                geoph_monotonic,
                env,
            );
            for (lev, &p) in dst.iter().enumerate() {
                if !p.is_nan() && (!p.is_finite() || p <= 0.0) {
                    return Err(FullposError::NumericalError(format!(
                        "fpps: non-positive output pressure {p} at col {j}, level {lev}"
                    )));
                }
            }
        }
        Ok(())
    };

    if should_parallelize(ncol * nlev.max(nout)) {
        let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
        try_par_chunks_mut_with_scratch(
            &mut out,
            tile_cols * nout,
            true,
            || FppsScratch::new(nlev, nout, rd, reversed, temperature, specific_humidity),
            |start, chunk, sc| run_tile(start / nout, chunk, sc),
        )?;
    } else {
        let mut sc = FppsScratch::new(nlev, nout, rd, reversed, temperature, specific_humidity);
        run_tile(0, &mut out, &mut sc)?;
    }

    Ok(out)
}

/// Compute single-column OpenIFS `FPVIEW` smooth cubic Hermite blending weights (`fpview.F90`).
///
/// Writes `PALFA(0..nout)` into `out_w`: `1.0` above PBL (`pres2 < zptop`), `0.0` below PBL
/// (`pres2 >= zpbot`), smooth `3x^2 - 2x^3` transition across `[zptop, zpbot]`.
#[inline]
pub(crate) fn fpview_col(psp1: f64, psp2: f64, pres2: &[f64], pdpblc: f64, out_w: &mut [f64]) {
    if psp1.is_nan() || psp2.is_nan() || pdpblc.is_nan() {
        out_w.fill(f64::NAN);
        return;
    }
    let zalt = if (psp1 - psp2).abs() - pdpblc >= 0.0 {
        1.0
    } else {
        0.0
    };
    let p_min = psp1.min(psp2);
    let p_max = psp1.max(psp2);
    let zpbot = zalt * p_min + (1.0 - zalt) * (p_max - pdpblc);
    let zptop = zalt * (zpbot - pdpblc) + (1.0 - zalt) * (p_min - pdpblc);
    let denom = (zpbot - zptop).max(0.001);

    for (lev, &p2) in pres2.iter().enumerate() {
        if p2.is_nan() {
            out_w[lev] = f64::NAN;
            continue;
        }
        let zxx = (zpbot - p2) / denom;
        let zfxx = 3.0 * zxx * zxx - 2.0 * zxx * zxx * zxx;
        let s_bot = if zpbot - p2 >= 0.0 { 1.0 } else { 0.0 };
        let s_top = if p2 - zptop >= 0.0 { 1.0 } else { 0.0 };
        out_w[lev] = s_bot * (1.0 + s_top * (zfxx - 1.0));
    }
}

/// Compute OpenIFS `FPVIEW` blending weights `PALFA` `(ncol, nout)` (`fpview.F90`).
pub fn fpview_weights(
    psp1: &[f64],
    psp2: &[f64],
    pres2: &[f64],
    pdpblc: f64,
    ncol: usize,
    nout: usize,
) -> Result<Vec<f64>> {
    if ncol == 0 || nout == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "fpview_weights requires ncol >= 1 and nout >= 1, got ({ncol}, {nout})"
        )));
    }
    if psp1.len() != ncol || psp2.len() != ncol || pres2.len() != ncol * nout {
        return Err(FullposError::dim_mismatch(
            format!("psp1/psp2 len {ncol}, pres2 len {}", ncol * nout),
            format!("({}, {}, {})", psp1.len(), psp2.len(), pres2.len()),
        ));
    }

    let mut out = vec![0.0_f64; ncol * nout];
    if should_parallelize(ncol * nout) {
        let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
        par_chunks_mut(&mut out, tile_cols * nout, true, |start, chunk| {
            let col_start = start / nout;
            let tile_cols = chunk.len() / nout;
            for local_j in 0..tile_cols {
                let j = col_start + local_j;
                fpview_col(
                    psp1[j],
                    psp2[j],
                    &pres2[j * nout..(j + 1) * nout],
                    pdpblc,
                    &mut chunk[local_j * nout..(local_j + 1) * nout],
                );
            }
        });
    } else {
        for j in 0..ncol {
            fpview_col(
                psp1[j],
                psp2[j],
                &pres2[j * nout..(j + 1) * nout],
                pdpblc,
                &mut out[j * nout..(j + 1) * nout],
            );
        }
    }
    Ok(out)
}

/// Determine surface-level visibility / underground clamping masks (`FPVIEW`).
///
/// Returns `true` when `target_pressures[j, k] <= ps[j]` (at or above surface) and
/// `false` when underground (`target_pressures[j, k] > ps[j]`).
pub fn fpview(target_pressures: &[f64], ps: &[f64], ncol: usize, nout: usize) -> Result<Vec<bool>> {
    if ncol == 0 || nout == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "fpview requires ncol >= 1 and nout >= 1, got ({ncol}, {nout})"
        )));
    }
    if ps.len() != ncol || target_pressures.len() != ncol * nout {
        return Err(FullposError::dim_mismatch(
            format!("ps len {ncol}, target_pressures len {}", ncol * nout),
            format!("({}, {})", ps.len(), target_pressures.len()),
        ));
    }
    let mut mask = vec![false; ncol * nout];
    for (j, &ps_j) in ps.iter().enumerate() {
        let base = j * nout;
        for lev in 0..nout {
            mask[base + lev] = target_pressures[base + lev] <= ps_j;
        }
    }
    Ok(mask)
}

/// OpenIFS `CDCONF='M'` model-level vertical pass-through / identity shortcut.
///
/// When source and target hybrid `(ak, bk)` coefficients match identically, `CDCONF='M'`
/// preserves model-level values verbatim without vertical re-interpolation drift.
/// If source and target hybrid coordinates differ, returns `InvalidArgument` instructing the
/// caller to supply surface pressure via `hybrid_pressure_pp*`.
pub fn model_level<T: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    src_ak: &[f64],
    src_bk: &[f64],
    dst_ak: &[f64],
    dst_bk: &[f64],
) -> Result<Vec<T>> {
    if ncol == 0 || nlev == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "model_level requires ncol >= 1 and nlev >= 1, got ({ncol}, {nlev})"
        )));
    }
    let src_nlev = validate_hybrid_ab(src_ak, src_bk, 1)?;
    let _dst_nlev = validate_hybrid_ab(dst_ak, dst_bk, 1)?;
    if src_nlev != nlev {
        return Err(FullposError::dim_mismatch(
            format!("src_ak/src_bk half levels = {}", nlev + 1),
            src_ak.len().to_string(),
        ));
    }
    if values.len() != ncol * nlev {
        return Err(FullposError::dim_mismatch(
            format!("values length {} ({ncol}x{nlev})", ncol * nlev),
            values.len().to_string(),
        ));
    }
    let _ = validate_target_hybrid_geom(src_ak, src_bk, nlev, &[], 0)?;
    if is_identity_hybrid_grid(src_ak, src_bk, dst_ak, dst_bk) {
        return Ok(values.to_vec());
    }
    Err(FullposError::InvalidArgument(
        "model_level identity shortcut (CDCONF='M') requires matching source and target hybrid (ak, bk); \
         use hybrid_pressure_ppq/ppt/ppuv with surface pressure for distinct hybrid target levels"
            .to_string(),
    ))
}

// ---------------------------------------------------------------------------
// High-level target-pressure entry points matching `_vertical_native`
// ---------------------------------------------------------------------------

/// Alias for [`ppleta`] matching `_vertical_native.eta_pressures`.
pub fn eta_pressures(ak: &[f64], bk: &[f64], ps: &[f64], levels: &[f64]) -> Result<Vec<f64>> {
    ppleta(ak, bk, ps, levels)
}

/// Compute dry potential-temperature target pressures (`GPTET` + `PPLTETA` with `YOMCST::RKAPPA`).
pub fn theta_pressures(
    temperature: &[f64],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    levels: &[f64],
) -> Result<Vec<f64>> {
    pplteta(temperature, None, ncol, nlev, ak, bk, ps, levels)
}

/// Alias for [`pplteta_with_constants`].
#[allow(clippy::too_many_arguments)]
pub fn theta_pressures_with_constants(
    temperature: &[f64],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    levels: &[f64],
    constants: &ThermodynamicConstants,
) -> Result<Vec<f64>> {
    pplteta_with_constants(temperature, None, ncol, nlev, ak, bk, ps, levels, constants)
}

/// Compute isothermal target pressures with OpenIFS CY49R1 `PPLTW` + `FPPS`.
///
/// Mirrors `legacy/src/_vertical_native_wrappers.F90` (`fullpos_temperature_pressures_c`)
/// upgraded with CY49R1 `ppltw.F90` (`ZSECUR = EPSILON * 1000`, `MAX(PXGEO, 0.0)`),
/// executed in cache-resident column tiles without full-grid temporary allocations.
pub fn temperature_pressures(
    temperature: &[f64],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    levels: &[f64],
) -> Result<Vec<f64>> {
    temperature_pressures_impl(
        FloatSliceIn::F64(temperature),
        ncol,
        nlev,
        ak,
        bk,
        ps,
        levels,
        &default_custom_thermo(),
        &PpExtrapConfig::default(),
    )
}

/// Compute isothermal target pressures with OpenIFS CY49R1 `PPLTW` + `FPPS` and custom
/// [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn temperature_pressures_with_constants(
    temperature: &[f64],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    levels: &[f64],
    constants: &ThermodynamicConstants,
) -> Result<Vec<f64>> {
    temperature_pressures_with_config(
        temperature,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        levels,
        Some(constants),
        &PpExtrapConfig::default(),
    )
}

/// Compute isothermal target pressures with OpenIFS CY49R1 `PPLTW` + `FPPS`, optional
/// [`ThermodynamicConstants`], and explicit [`PpExtrapConfig`].
#[allow(clippy::too_many_arguments)]
pub fn temperature_pressures_with_config(
    temperature: &[f64],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    levels: &[f64],
    constants: Option<&ThermodynamicConstants>,
    extrap: &PpExtrapConfig,
) -> Result<Vec<f64>> {
    temperature_pressures_slices(
        FloatSliceRef::F64(temperature),
        ncol,
        nlev,
        ak,
        bk,
        ps,
        levels,
        constants,
        extrap,
    )
}

/// Compute isothermal target pressures with OpenIFS CY49R1 `PPLTW` + `FPPS`, accepting
/// `f32`/`f64` temperature slices via [`FloatSliceRef`] and widening columns in thread-local
/// scratch.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn temperature_pressures_slices(
    temperature: FloatSliceRef<'_>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    levels: &[f64],
    constants: Option<&ThermodynamicConstants>,
    extrap: &PpExtrapConfig,
) -> Result<Vec<f64>> {
    extrap.validate()?;
    let t_in = FloatSliceIn::from_ref(temperature);
    let tc = resolve_custom_thermo(constants)?;
    temperature_pressures_impl(t_in, ncol, nlev, ak, bk, ps, levels, &tc, extrap)
}

#[allow(clippy::too_many_arguments)]
fn temperature_pressures_impl(
    temperature: FloatSliceIn<'_>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    levels: &[f64],
    tc: &CustomThermo,
    extrap: &PpExtrapConfig,
) -> Result<Vec<f64>> {
    let nout = levels.len();
    if ncol == 0 || nlev <= 1 || nout == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "temperature_pressures requires ncol >= 1, nlev >= 2, nout >= 1; got ({ncol}, {nlev}, {nout})"
        )));
    }
    let ab_nlev = validate_hybrid_ab(ak, bk, 2)?;
    if ab_nlev != nlev {
        return Err(FullposError::dim_mismatch(
            format!("ak/bk length {}", nlev + 1),
            ak.len().to_string(),
        ));
    }
    if ps.len() != ncol {
        return Err(FullposError::dim_mismatch(
            format!("ps length {ncol}"),
            ps.len().to_string(),
        ));
    }
    if temperature.len() != ncol * nlev {
        return Err(FullposError::dim_mismatch(
            format!("temperature length {} ({ncol}x{nlev})", ncol * nlev),
            temperature.len().to_string(),
        ));
    }
    for &t_lv in levels {
        if !t_lv.is_finite() || t_lv <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "temperature_pressures: target temperature must be positive and finite, got {t_lv}"
            )));
        }
    }

    let (reversed, ps_min, ps_max, has_invalid_ps) =
        validate_target_hybrid_geom(ak, bk, nlev, ps, ncol)?;
    let (ak_c, bk_c) = orient_hybrid_ab(ak, bk, reversed);
    let ak_eff = ak_c.as_ref();
    let bk_eff = bk_c.as_ref();

    let rd = tc.rd();
    let rg = tc.g();
    let top_p = tc.top_pressure();
    let (vdelb, vc) = build_vdelb_vc(ak_eff, bk_eff);
    let has_zero_top =
        ak_eff[0] + bk_eff[0] * ps_min <= top_p || ak_eff[0] + bk_eff[0] * ps_max <= top_p;
    let prefix =
        HybridTopPrefix::build_gphpre(ak_eff, bk_eff, &vdelb, &vc, has_zero_top, top_p, false)?;

    // Official CY49R1 SUSTA standard-atmosphere heights (PPSTA('ICAO') / RG, default P0 = 101325 Pa).
    let icao_zp = ppsta_icao_zp_with_tc(*tc);
    let stz: Vec<f64> = {
        let mut p_prev = ak_eff[0] + bk_eff[0] * icao_zp[0];
        let mut out_stz = Vec::with_capacity(nlev);
        for k in 0..nlev {
            let p_next = ak_eff[k + 1] + bk_eff[k + 1] * icao_zp[0];
            let pf = (0.5 * (p_prev + p_next)).max(PP_PRESSURE_FLOOR);
            out_stz.push(ppsta_icao_point_with_tc(pf, pf.ln(), &icao_zp, *tc).1 / rg);
            p_prev = p_next;
        }
        out_stz
    };
    let ilevtop = ppltw_ilevtop(&stz);
    let nlextrap = ppltw_nlextrap_with_hextrap(&stz, extrap.hextrap_m);

    struct TempPressuresScratch {
        presh: Vec<f64>,
        presf: Vec<f64>,
        delp: Vec<f64>,
        rdelp: Vec<f64>,
        lnpr: Vec<f64>,
        alph: Vec<f64>,
        rtgr: Vec<f64>,
        geoph: Vec<f64>,
        geopf: Vec<f64>,
        prefix_min_geoph: Vec<f64>,
        out_geop: Vec<f64>,
        t_buf: ColBuf,
        t_rev: Vec<f64>,
    }

    impl TempPressuresScratch {
        fn new(nlev: usize, nout: usize, reversed: bool, temperature: FloatSliceIn<'_>) -> Self {
            Self {
                presh: vec![0.0_f64; nlev + 1],
                presf: vec![0.0_f64; nlev],
                delp: vec![0.0_f64; nlev],
                rdelp: vec![0.0_f64; nlev],
                lnpr: vec![0.0_f64; nlev],
                alph: vec![0.0_f64; nlev],
                rtgr: vec![0.0_f64; nlev],
                geoph: vec![0.0_f64; nlev + 1],
                geopf: vec![0.0_f64; nlev],
                prefix_min_geoph: if nout > 1 {
                    vec![0.0_f64; nlev]
                } else {
                    Vec::new()
                },
                out_geop: vec![0.0_f64; nout],
                t_buf: ColBuf::for_slice(temperature, nlev),
                t_rev: if reversed {
                    Vec::with_capacity(nlev)
                } else {
                    Vec::new()
                },
            }
        }
    }

    let rgas = vec![rd; nlev];
    let mut out = vec![0.0_f64; ncol * nout];
    let run_tile =
        |col_start: usize, out_chunk: &mut [f64], sc: &mut TempPressuresScratch| -> Result<()> {
            let tile_cols = out_chunk.len() / nout;

            for local_j in 0..tile_cols {
                let j = col_start + local_j;
                let ps_j = ps[j];
                if has_invalid_ps && (!ps_j.is_finite() || ps_j <= 0.0) {
                    out_chunk[local_j * nout..(local_j + 1) * nout].fill(f64::NAN);
                    continue;
                }
                gphpre_col_with_prefix(
                    ak_eff,
                    bk_eff,
                    &vdelb,
                    &vc,
                    ps_j,
                    has_zero_top,
                    top_p,
                    false,
                    &prefix,
                    &mut sc.presh,
                    &mut sc.presf,
                    &mut sc.delp,
                    &mut sc.rdelp,
                    &mut sc.lnpr,
                    &mut sc.alph,
                    &mut sc.rtgr,
                )?;
                let t_raw = temperature.read_col_into(j * nlev, nlev, &mut sc.t_buf);
                let t_col = copy_ordered_f64(t_raw, reversed, &mut sc.t_rev);
                let geoph_monotonic = gpgeo_col_monotonic(
                    t_col,
                    &rgas,
                    &sc.lnpr,
                    &sc.alph,
                    0.0,
                    &mut sc.geoph,
                    &mut sc.geopf,
                );
                for (lev, &target_t) in levels.iter().enumerate() {
                    sc.out_geop[lev] =
                        ppltw_col_with_tc(&sc.geopf, t_col, ilevtop, nlextrap, target_t, tc);
                }
                let (tstar, _) =
                    ctstar_point_with_tc(t_col[nlev - 1], ps_j, sc.presf[nlev - 1], 0.0, *tc);
                let dst = &mut out_chunk[local_j * nout..(local_j + 1) * nout];
                let env = if nout > 1 {
                    Some(&mut sc.prefix_min_geoph[..])
                } else {
                    None
                };
                fpps_col_with_tc(
                    &sc.geoph,
                    &sc.out_geop,
                    t_col,
                    &rgas,
                    &sc.presh,
                    tstar,
                    dst,
                    tc,
                    extrap,
                    geoph_monotonic,
                    env,
                );
                for (lev, &p) in dst.iter().enumerate() {
                    if !p.is_nan() && (!p.is_finite() || p <= 0.0) {
                        return Err(FullposError::NumericalError(format!(
                        "temperature_pressures: non-positive pressure {p} at col {j}, level {lev}"
                    )));
                    }
                }
            }
            Ok(())
        };

    if should_parallelize(ncol * nlev.max(nout)) {
        let tile_cols = fullpos_core::runtime_config::vertical_tile_cols();
        try_par_chunks_mut_with_scratch(
            &mut out,
            tile_cols * nout,
            true,
            || TempPressuresScratch::new(nlev, nout, reversed, temperature),
            |start, chunk, sc| run_tile(start / nout, chunk, sc),
        )?;
    } else {
        let mut sc = TempPressuresScratch::new(nlev, nout, reversed, temperature);
        run_tile(0, &mut out, &mut sc)?;
    }

    Ok(out)
}

/// Compute height-above-orography target pressures (`GPHPRE` + `GPGEO` + `FPPS`).
#[allow(clippy::too_many_arguments)]
pub fn height_above_orography_pressures(
    temperature: &[f64],
    specific_humidity: Option<&[f64]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: &[f64],
    levels: &[f64],
) -> Result<Vec<f64>> {
    fpps(
        temperature,
        specific_humidity,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        orography_geopotential,
        levels,
        false,
    )
}

/// Compute height-above-orography target pressures with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn height_above_orography_pressures_with_constants(
    temperature: &[f64],
    specific_humidity: Option<&[f64]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: &[f64],
    levels: &[f64],
    constants: &ThermodynamicConstants,
) -> Result<Vec<f64>> {
    fpps_with_constants(
        temperature,
        specific_humidity,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        orography_geopotential,
        levels,
        false,
        constants,
    )
}

/// Compute height-above-orography target pressures with optional [`ThermodynamicConstants`]
/// and explicit [`PpExtrapConfig`].
#[allow(clippy::too_many_arguments)]
pub fn height_above_orography_pressures_with_config(
    temperature: &[f64],
    specific_humidity: Option<&[f64]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: &[f64],
    levels: &[f64],
    constants: Option<&ThermodynamicConstants>,
    extrap: &PpExtrapConfig,
) -> Result<Vec<f64>> {
    fpps_with_config(
        temperature,
        specific_humidity,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        orography_geopotential,
        levels,
        false,
        constants,
        extrap,
    )
}

/// Compute height-above-mean-sea-level target pressures (`GPHPRE` + `GPGEO` + `FPPS`).
#[allow(clippy::too_many_arguments)]
pub fn height_above_sea_pressures(
    temperature: &[f64],
    specific_humidity: Option<&[f64]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: &[f64],
    levels: &[f64],
) -> Result<Vec<f64>> {
    fpps(
        temperature,
        specific_humidity,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        orography_geopotential,
        levels,
        true,
    )
}

/// Compute height-above-mean-sea-level target pressures with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments)]
pub fn height_above_sea_pressures_with_constants(
    temperature: &[f64],
    specific_humidity: Option<&[f64]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: &[f64],
    levels: &[f64],
    constants: &ThermodynamicConstants,
) -> Result<Vec<f64>> {
    fpps_with_constants(
        temperature,
        specific_humidity,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        orography_geopotential,
        levels,
        true,
        constants,
    )
}

/// Compute height-above-mean-sea-level target pressures with optional [`ThermodynamicConstants`]
/// and explicit [`PpExtrapConfig`].
#[allow(clippy::too_many_arguments)]
pub fn height_above_sea_pressures_with_config(
    temperature: &[f64],
    specific_humidity: Option<&[f64]>,
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orography_geopotential: &[f64],
    levels: &[f64],
    constants: Option<&ThermodynamicConstants>,
    extrap: &PpExtrapConfig,
) -> Result<Vec<f64>> {
    fpps_with_config(
        temperature,
        specific_humidity,
        ncol,
        nlev,
        ak,
        bk,
        ps,
        orography_geopotential,
        levels,
        true,
        constants,
        extrap,
    )
}

/// Alias for [`ppltp`] matching `_vertical_native.potential_vorticity_pressures`.
#[allow(clippy::too_many_arguments)]
pub fn potential_vorticity_pressures(
    pv: &[f64],
    ncol: usize,
    nlev: usize,
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    coriolis: &[f64],
    levels: &[f64],
) -> Result<Vec<f64>> {
    ppltp(pv, ncol, nlev, ak, bk, ps, coriolis, levels)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::DefaultThermo;
    use crate::hydrostatic::gpgeo_col;
    use fullpos_core::constants::{RD, RG};

    #[test]
    fn fpps_uses_ctstar_surface_temp_below_orography() {
        let ak = [0.0, 5000.0, 10000.0, 0.0];
        let bk = [0.0, 0.2, 0.6, 1.0];
        let t = [220.0, 250.0, 280.0];
        let ps = [95000.0];
        let orog = [1500.0 * RG];
        let levels = [0.0];

        let p_sea =
            height_above_sea_pressures(&t, None, 1, 3, &ak, &bk, &ps, &orog, &levels).unwrap();

        let (vdelb, vc) = build_vdelb_vc(&ak, &bk);
        let prefix = HybridTopPrefix::build_gphpre(
            &ak,
            &bk,
            &vdelb,
            &vc,
            true,
            DefaultThermo.top_pressure(),
            true,
        )
        .unwrap();
        let (mut presh, mut presf) = ([0.0; 4], [0.0; 3]);
        let (mut delp, mut rdelp, mut lnpr, mut alph, mut rtgr) =
            ([0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3]);
        gphpre_col_with_prefix(
            &ak,
            &bk,
            &vdelb,
            &vc,
            ps[0],
            true,
            DefaultThermo.top_pressure(),
            true,
            &prefix,
            &mut presh,
            &mut presf,
            &mut delp,
            &mut rdelp,
            &mut lnpr,
            &mut alph,
            &mut rtgr,
        )
        .unwrap();
        let rgas = [RD; 3];
        let (mut geoph, mut geopf) = ([0.0; 4], [0.0; 3]);
        gpgeo_col(&t, &rgas, &lnpr, &alph, orog[0], &mut geoph, &mut geopf);
        let (tstar, _) =
            ctstar_point_with_tc(t[2], ps[0], presf[2], orog[0], default_custom_thermo());
        assert!((tstar - t[2]).abs() > 1.0);

        let p_ref = fpps_raw(&geoph, &[0.0], &t, &rgas, &presh, &[tstar], 1, 3, 1).unwrap();
        assert!((p_sea[0] - p_ref[0]).abs() < 1.0e-12);

        let p_agl =
            height_above_orography_pressures(&t, None, 1, 3, &ak, &bk, &ps, &orog, &[0.0, 500.0])
                .unwrap();
        assert!((p_agl[0] - ps[0]).abs() < 1.0e-12);
        assert!(p_agl[1] < ps[0]);
    }

    #[test]
    fn ppltw_ppltp_fpview_propagate_nan_f64_and_f32() {
        // 1. PPLTW f64 and f32 NaN propagation
        let pgeo_f64 = [150000.0, 80000.0, 40000.0, 10000.0];
        let pt_all_nan_f64 = [f64::NAN; 4];
        let pt_one_nan_f64 = [290.0, 285.0, f64::NAN, 280.0];
        assert!(ppltw(&pgeo_f64, &pt_all_nan_f64, 1, 4, 273.15).unwrap()[0].is_nan());
        assert!(ppltw(&pgeo_f64, &pt_one_nan_f64, 1, 4, 273.15).unwrap()[0].is_nan());
        assert!(
            ppltw(&[f64::NAN; 4], &[220.0, 240.0, 260.0, 270.0], 1, 4, 275.0).unwrap()[0].is_nan()
        );

        let pgeo_f32 = [150000.0_f32, 80000.0, 40000.0, 10000.0];
        let pt_all_nan_f32 = [f32::NAN; 4];
        assert!(ppltw(&pgeo_f32, &pt_all_nan_f32, 1, 4, 273.15_f32).unwrap()[0].is_nan());

        let ak = [0.0, 10000.0, 0.0];
        let bk = [0.0, 0.5, 1.0];
        let ps = [100000.0];
        let tp_nan =
            temperature_pressures(&[f64::NAN, f64::NAN], 1, 2, &ak, &bk, &ps, &[273.15]).unwrap();
        assert!(tp_nan[0].is_nan());

        // 2. PPLTP NaN propagation (both ldcp=true and ldcp=false)
        let ak4 = [0.0, 10000.0, 30000.0, 20000.0, 0.0];
        let bk4 = [0.0, 0.0, 0.2, 0.6, 1.0];
        let cor = [1.0e-4];
        let pv_bracket_nan = [3.0, f64::NAN, 1.0, 0.5];
        let pv_all_nan = [f64::NAN; 4];
        for ldcp in [true, false] {
            let (p_b, _) = ppltp_full(
                &pv_bracket_nan,
                1,
                4,
                &ak4,
                &bk4,
                &ps,
                &cor,
                &[2.0],
                10000.0,
                1,
                false,
                ldcp,
            )
            .unwrap();
            assert!(p_b[0].is_nan(), "ldcp={ldcp} bracketing NaN must propagate");
            let (p_a, _) = ppltp_full(
                &pv_all_nan,
                1,
                4,
                &ak4,
                &bk4,
                &ps,
                &cor,
                &[2.0],
                10000.0,
                1,
                false,
                ldcp,
            )
            .unwrap();
            assert!(p_a[0].is_nan(), "ldcp={ldcp} all-NaN PV must propagate");
        }

        // 3. FPVIEW NaN propagation
        let mut w = [0.0; 3];
        let pres2 = [50000.0, 85000.0, 99000.0];
        fpview_col(f64::NAN, 100000.0, &pres2, 5000.0, &mut w);
        assert!(w.iter().all(|v| v.is_nan()));
        fpview_col(100000.0, f64::NAN, &pres2, 5000.0, &mut w);
        assert!(w.iter().all(|v| v.is_nan()));
        fpview_col(
            100000.0,
            98000.0,
            &[50000.0, f64::NAN, 99000.0],
            5000.0,
            &mut w,
        );
        assert!(w[0].is_finite() && w[1].is_nan() && w[2].is_finite());
    }

    #[test]
    fn test_targets_pp_extrap_config_hextrap_and_qnh_sensitivity() {
        let def = PpExtrapConfig::default();
        let ak = [0.0, 20_000.0, 40_000.0, 0.0];
        let bk = [0.0, 0.0, 0.5, 1.0];
        let ps = [95_000.0_f64];
        let orog = [500.0 * RG];
        let t = [220.0_f64, 250.0, 285.0];

        let p_def = height_above_sea_pressures_with_config(
            &t,
            None,
            1,
            3,
            &ak,
            &bk,
            &ps,
            &orog,
            &[200.0],
            None,
            &def,
        )
        .unwrap();
        let p_cus = height_above_sea_pressures_with_config(
            &t,
            None,
            1,
            3,
            &ak,
            &bk,
            &ps,
            &orog,
            &[200.0],
            None,
            &PpExtrapConfig {
                ppgeop_t_max_k: 270.0,
                ..def
            },
        )
        .unwrap();
        assert!((p_def[0] - p_cus[0]).abs() > 0.1);

        let ak_t = [0.0, 20_000.0, 30_000.0, 10_000.0, 0.0];
        let bk_t = [0.0, 0.2, 0.5, 0.85, 1.0];
        let t_t = [220.0_f64, 255.0, 285.0, 284.0];
        let tp_def =
            temperature_pressures_with_config(&t_t, 1, 4, &ak_t, &bk_t, &ps, &[287.0], None, &def)
                .unwrap();
        let tp_cus = temperature_pressures_with_config(
            &t_t,
            1,
            4,
            &ak_t,
            &bk_t,
            &ps,
            &[287.0],
            None,
            &PpExtrapConfig {
                hextrap_m: 1600.0,
                ..def
            },
        )
        .unwrap();
        assert!((tp_def[0] - tp_cus[0]).abs() > 1.0);
    }

    #[test]
    fn test_targets_solvers_mask_invalid_ps_and_preserve_clean_columns() {
        let ak_asc = [0.0, 15_000.0, 25_000.0, 10_000.0, 0.0];
        let bk_asc = [0.0, 0.05, 0.25, 0.65, 1.0];
        let nlev = 4usize;
        let ps_mixed = [
            101_325.0,
            -500.0,
            0.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ];
        let ps_all = [f64::NAN, 0.0, -250.0, f64::INFINITY, f64::NEG_INFINITY];
        let ncol = ps_mixed.len();

        let t_asc_col = [215.0_f64, 240.0, 268.0, 290.0];
        let q_asc_col = [1.0e-5_f64, 1.5e-3, 6.0e-3, 1.4e-2];
        let pv_asc_col = [4.0e-6_f64, 2.5e-6, 1.2e-6, 4.0e-7];
        let orog = vec![500.0 * RG; ncol];
        let cor = vec![1.0e-4_f64; ncol];
        let eta_lvls = [1.0_f64, 2.0, 4.0];
        let th_lvls = [300.0_f64, 330.0];
        let pv_lvls = [1.5e-6_f64, 2.0e-6];
        let h_lvls = [500.0_f64, 2000.0];
        let t_lvls = [273.15_f64, 250.0];

        for reversed in [false, true] {
            let (ak, bk): (Vec<f64>, Vec<f64>) = if reversed {
                (
                    ak_asc.iter().copied().rev().collect(),
                    bk_asc.iter().copied().rev().collect(),
                )
            } else {
                (ak_asc.to_vec(), bk_asc.to_vec())
            };
            let t_col: Vec<f64> = if reversed {
                t_asc_col.iter().copied().rev().collect()
            } else {
                t_asc_col.to_vec()
            };
            let q_col: Vec<f64> = if reversed {
                q_asc_col.iter().copied().rev().collect()
            } else {
                q_asc_col.to_vec()
            };
            let pv_col: Vec<f64> = if reversed {
                pv_asc_col.iter().copied().rev().collect()
            } else {
                pv_asc_col.to_vec()
            };
            let t: Vec<f64> = (0..ncol).flat_map(|_| t_col.iter().copied()).collect();
            let q: Vec<f64> = (0..ncol).flat_map(|_| q_col.iter().copied()).collect();
            let pv: Vec<f64> = (0..ncol).flat_map(|_| pv_col.iter().copied()).collect();

            // 1. ppleta
            let eta_ref = ppleta(&ak, &bk, &[ps_mixed[0]], &eta_lvls).unwrap();
            let eta_out = ppleta(&ak, &bk, &ps_mixed, &eta_lvls).unwrap();
            for m in 0..eta_lvls.len() {
                assert!((eta_out[m] - eta_ref[m]).abs() <= 1e-12);
            }
            assert!(eta_out[eta_lvls.len()..].iter().all(|v| v.is_nan()));

            // 2. pplteta (dry & moist)
            for q_opt in [None, Some(q.as_slice())] {
                let q0_opt = q_opt.map(|s| &s[..nlev]);
                let ref0 = pplteta(
                    &t[..nlev],
                    q0_opt,
                    1,
                    nlev,
                    &ak,
                    &bk,
                    &[ps_mixed[0]],
                    &th_lvls,
                )
                .unwrap();
                let out = pplteta(&t, q_opt, ncol, nlev, &ak, &bk, &ps_mixed, &th_lvls).unwrap();
                for m in 0..th_lvls.len() {
                    assert!((out[m] - ref0[m]).abs() <= 1e-12);
                }
                assert!(out[th_lvls.len()..].iter().all(|v| v.is_nan()));
            }

            // 3. ppltp_full (ldcp = false & true)
            for ldcp in [false, true] {
                let (p_ref, cp_ref) = ppltp_full(
                    &pv[..nlev],
                    1,
                    nlev,
                    &ak,
                    &bk,
                    &[ps_mixed[0]],
                    &cor[..1],
                    &pv_lvls,
                    1.0e-10,
                    1,
                    false,
                    ldcp,
                )
                .unwrap();
                let (p_out, cp_out) = ppltp_full(
                    &pv, ncol, nlev, &ak, &bk, &ps_mixed, &cor, &pv_lvls, 1.0e-10, 1, false, ldcp,
                )
                .unwrap();
                for m in 0..pv_lvls.len() {
                    assert!((p_out[m] - p_ref[m]).abs() <= 1e-12);
                    assert_eq!(cp_out[m], cp_ref[m]);
                }
                assert!(p_out[pv_lvls.len()..].iter().all(|v| v.is_nan()));
                assert!(cp_out[pv_lvls.len()..].iter().all(|v| v.is_nan()));
            }

            // 4. fpps (AGL & AMSL, dry & moist)
            for above_sea in [false, true] {
                for q_opt in [None, Some(q.as_slice())] {
                    let q0_opt = q_opt.map(|s| &s[..nlev]);
                    let ref0 = fpps(
                        &t[..nlev],
                        q0_opt,
                        1,
                        nlev,
                        &ak,
                        &bk,
                        &[ps_mixed[0]],
                        &orog[..1],
                        &h_lvls,
                        above_sea,
                    )
                    .unwrap();
                    let out = fpps(
                        &t, q_opt, ncol, nlev, &ak, &bk, &ps_mixed, &orog, &h_lvls, above_sea,
                    )
                    .unwrap();
                    for m in 0..h_lvls.len() {
                        assert!((out[m] - ref0[m]).abs() <= 1e-12);
                    }
                    assert!(out[h_lvls.len()..].iter().all(|v| v.is_nan()));
                }
            }

            // 5. temperature_pressures
            let tp_ref =
                temperature_pressures(&t[..nlev], 1, nlev, &ak, &bk, &[ps_mixed[0]], &t_lvls)
                    .unwrap();
            let tp_out =
                temperature_pressures(&t, ncol, nlev, &ak, &bk, &ps_mixed, &t_lvls).unwrap();
            for m in 0..t_lvls.len() {
                assert!((tp_out[m] - tp_ref[m]).abs() <= 1e-12);
            }
            assert!(tp_out[t_lvls.len()..].iter().all(|v| v.is_nan()));

            // All-masked surface pressures must succeed and emit all-NaN across all 5 solvers.
            let n_all = ps_all.len();
            assert!(ppleta(&ak, &bk, &ps_all, &eta_lvls)
                .unwrap()
                .iter()
                .all(|v| v.is_nan()));
            assert!(pplteta(
                &t[..n_all * nlev],
                None,
                n_all,
                nlev,
                &ak,
                &bk,
                &ps_all,
                &th_lvls
            )
            .unwrap()
            .iter()
            .all(|v| v.is_nan()));
            let (pa, cpa) = ppltp_full(
                &pv[..n_all * nlev],
                n_all,
                nlev,
                &ak,
                &bk,
                &ps_all,
                &cor[..n_all],
                &pv_lvls,
                1.0e-10,
                1,
                false,
                true,
            )
            .unwrap();
            assert!(pa.iter().all(|v| v.is_nan()) && cpa.iter().all(|v| v.is_nan()));
            assert!(fpps(
                &t[..n_all * nlev],
                None,
                n_all,
                nlev,
                &ak,
                &bk,
                &ps_all,
                &orog[..n_all],
                &h_lvls,
                true,
            )
            .unwrap()
            .iter()
            .all(|v| v.is_nan()));
            assert!(temperature_pressures(
                &t[..n_all * nlev],
                n_all,
                nlev,
                &ak,
                &bk,
                &ps_all,
                &t_lvls,
            )
            .unwrap()
            .iter()
            .all(|v| v.is_nan()));
        }

        // Regression: negative masked ps in col 1 must NOT flip has_zero_top for valid col 0
        // when ak[0] > 0 and bk[0] > 0 (ak[0] + bk[0] * (-50_000) < 0 while valid top > 0).
        let ak_pos = [100.0_f64, 15_000.0, 25_000.0, 10_000.0, 0.0];
        let bk_pos = [0.01_f64, 0.05, 0.25, 0.65, 1.0];
        let t2: Vec<f64> = (0..2).flat_map(|_| t_asc_col.iter().copied()).collect();
        let ps2 = [101_325.0_f64, -50_000.0];
        let fpps_ref = fpps(
            &t2[..nlev],
            None,
            1,
            nlev,
            &ak_pos,
            &bk_pos,
            &[ps2[0]],
            &orog[..1],
            &h_lvls,
            true,
        )
        .unwrap();
        let fpps_mix = fpps(
            &t2,
            None,
            2,
            nlev,
            &ak_pos,
            &bk_pos,
            &ps2,
            &orog[..2],
            &h_lvls,
            true,
        )
        .unwrap();
        for m in 0..h_lvls.len() {
            assert_eq!(fpps_mix[m], fpps_ref[m]);
            assert!(fpps_mix[h_lvls.len() + m].is_nan());
        }
        let tp_ref =
            temperature_pressures(&t2[..nlev], 1, nlev, &ak_pos, &bk_pos, &[ps2[0]], &t_lvls)
                .unwrap();
        let tp_mix = temperature_pressures(&t2, 2, nlev, &ak_pos, &bk_pos, &ps2, &t_lvls).unwrap();
        for m in 0..t_lvls.len() {
            assert_eq!(tp_mix[m], tp_ref[m]);
            assert!(tp_mix[t_lvls.len() + m].is_nan());
        }
    }

    #[test]
    fn test_targets_solvers_reject_invalid_hybrid_coeffs_even_when_all_ps_masked() {
        let nlev = 3usize;
        let ncol = 3usize;
        let ps_all_bad = [f64::NAN, 0.0, -500.0];
        let t = vec![250.0_f64; ncol * nlev];
        let pv = vec![1.5e-6_f64; ncol * nlev];
        let cor = [1.0e-4_f64; 3];
        let orog = [0.0_f64; 3];

        let bad_grids: &[([f64; 4], [f64; 4])] = &[
            ([-100.0, 20_000.0, 10_000.0, 0.0], [0.0, 0.1, 0.5, 1.0]),
            ([0.0, 60_000.0, 10_000.0, 0.0], [0.0, 0.0, 0.2, 1.0]),
            ([0.0, 20_000.0, 20_000.0, 0.0], [0.0, 0.0, 0.0, 1.0]),
            ([f64::NAN, 20_000.0, 10_000.0, 0.0], [0.0, 0.1, 0.5, 1.0]),
            ([0.0, f64::INFINITY, 10_000.0, 0.0], [0.0, 0.1, 0.5, 1.0]),
        ];

        for (ak, bk) in bad_grids {
            assert!(ppleta(ak, bk, &ps_all_bad, &[1.0, 2.0]).is_err());
            assert!(pplteta(&t, None, ncol, nlev, ak, bk, &ps_all_bad, &[310.0]).is_err());
            assert!(ppltp_full(
                &pv,
                ncol,
                nlev,
                ak,
                bk,
                &ps_all_bad,
                &cor,
                &[2.0e-6],
                1.0e-10,
                1,
                false,
                false,
            )
            .is_err());
            assert!(fpps(
                &t,
                None,
                ncol,
                nlev,
                ak,
                bk,
                &ps_all_bad,
                &orog,
                &[500.0],
                true
            )
            .is_err());
            assert!(temperature_pressures(&t, ncol, nlev, ak, bk, &ps_all_bad, &[273.15]).is_err());
            assert!(model_level(&t, ncol, nlev, ak, bk, ak, bk).is_err());
        }
    }

    #[test]
    fn test_target_slices_f32_mixed_reversed_and_nan_parity() {
        let ak_asc = [0.0, 5_000.0, 15_000.0, 30_000.0, 10_000.0, 0.0];
        let bk_asc = [0.0, 0.0, 0.1, 0.35, 0.75, 1.0];
        let mut ak_rev = ak_asc;
        let mut bk_rev = bk_asc;
        ak_rev.reverse();
        bk_rev.reverse();

        let ncol = 3;
        let nlev = 5;
        let ps = [101_325.0_f64, 98_500.0, 95_000.0];
        let orog = [0.0_f64, 500.0 * RG, 1_200.0 * RG];
        let coriolis = [1.0e-4_f64, -1.0e-4, 8.0e-5];

        // Column 0 & 1 finite, column 2 contains NaN.
        let t_f32: Vec<f32> = vec![
            215.0,
            230.0,
            255.0,
            275.0,
            290.0,
            210.0,
            228.0,
            250.0,
            272.0,
            286.0,
            212.0,
            f32::NAN,
            252.0,
            270.0,
            285.0,
        ];
        let q_f32: Vec<f32> = vec![
            1e-5, 2e-4, 1.5e-3, 5e-3, 1.0e-2, 1e-5, 1.5e-4, 1.2e-3, 4e-3, 8.0e-3, 1e-5, 1e-4,
            1.0e-3, 3e-3, 7.0e-3,
        ];
        let pv_f32: Vec<f32> = vec![
            6.0e-6,
            3.5e-6,
            1.8e-6,
            0.7e-6,
            0.2e-6,
            -5.5e-6,
            -3.2e-6,
            -1.6e-6,
            -0.6e-6,
            -0.1e-6,
            5.0e-6,
            f32::NAN,
            1.5e-6,
            0.5e-6,
            0.1e-6,
        ];

        let t_f64: Vec<f64> = t_f32.iter().map(|&v| f64::from(v)).collect();
        let q_f64: Vec<f64> = q_f32.iter().map(|&v| f64::from(v)).collect();
        let pv_f64: Vec<f64> = pv_f32.iter().map(|&v| f64::from(v)).collect();

        let reverse_cols = |src: &[f32]| -> Vec<f32> {
            let mut out = Vec::with_capacity(src.len());
            for j in 0..ncol {
                let col = &src[j * nlev..(j + 1) * nlev];
                out.extend(col.iter().rev().copied());
            }
            out
        };
        let t_f32_rev = reverse_cols(&t_f32);
        let q_f32_rev = reverse_cols(&q_f32);
        let pv_f32_rev = reverse_cols(&pv_f32);
        let t_f64_rev: Vec<f64> = t_f32_rev.iter().map(|&v| f64::from(v)).collect();
        let q_f64_rev: Vec<f64> = q_f32_rev.iter().map(|&v| f64::from(v)).collect();
        let pv_f64_rev: Vec<f64> = pv_f32_rev.iter().map(|&v| f64::from(v)).collect();

        let assert_close = |a: &[f64], b: &[f64], label: &str| {
            assert_eq!(a.len(), b.len(), "{label}: len mismatch");
            for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
                if x.is_nan() && y.is_nan() {
                    continue;
                }
                let tol = 1e-12 + 1e-11 * y.abs();
                assert!(
                    (x - y).abs() <= tol,
                    "{label}[{i}]: {x} vs {y} (diff={})",
                    (x - y).abs()
                );
            }
        };

        let def_extrap = PpExtrapConfig::default();

        for (is_rev, ak, bk, t32, q32, pv32, t64, q64, pv64) in [
            (
                false,
                &ak_asc[..],
                &bk_asc[..],
                &t_f32[..],
                &q_f32[..],
                &pv_f32[..],
                &t_f64[..],
                &q_f64[..],
                &pv_f64[..],
            ),
            (
                true,
                &ak_rev[..],
                &bk_rev[..],
                &t_f32_rev[..],
                &q_f32_rev[..],
                &pv_f32_rev[..],
                &t_f64_rev[..],
                &q_f64_rev[..],
                &pv_f64_rev[..],
            ),
        ] {
            // 1. pplteta_slices: all-f32 and mixed f32/f64
            let theta_lv = [300.0, 330.0];
            let ref_th = pplteta(t64, Some(q64), ncol, nlev, ak, bk, &ps, &theta_lv).unwrap();
            let f32_th = pplteta_slices(
                FloatSliceRef::F32(t32),
                Some(FloatSliceRef::F32(q32)),
                ncol,
                nlev,
                ak,
                bk,
                &ps,
                &theta_lv,
                None,
            )
            .unwrap();
            let mix_th = pplteta_slices(
                FloatSliceRef::F32(t32),
                Some(FloatSliceRef::F64(q64)),
                ncol,
                nlev,
                ak,
                bk,
                &ps,
                &theta_lv,
                None,
            )
            .unwrap();
            assert_close(&f32_th, &ref_th, &format!("pplteta f32 rev={is_rev}"));
            assert_close(&mix_th, &ref_th, &format!("pplteta mix rev={is_rev}"));

            // 2. temperature_pressures_slices
            let t_lv = [260.0, 273.15];
            let ref_tp = temperature_pressures(t64, ncol, nlev, ak, bk, &ps, &t_lv).unwrap();
            let f32_tp = temperature_pressures_slices(
                FloatSliceRef::F32(t32),
                ncol,
                nlev,
                ak,
                bk,
                &ps,
                &t_lv,
                None,
                &def_extrap,
            )
            .unwrap();
            assert_close(&f32_tp, &ref_tp, &format!("temperature f32 rev={is_rev}"));

            // 3. fpps_slices (above_sea = true & false, all-f32 and mixed)
            let h_lv = [500.0, 3_000.0];
            for above_sea in [true, false] {
                let ref_h = fpps(
                    t64,
                    Some(q64),
                    ncol,
                    nlev,
                    ak,
                    bk,
                    &ps,
                    &orog,
                    &h_lv,
                    above_sea,
                )
                .unwrap();
                let f32_h = fpps_slices(
                    FloatSliceRef::F32(t32),
                    Some(FloatSliceRef::F32(q32)),
                    ncol,
                    nlev,
                    ak,
                    bk,
                    &ps,
                    &orog,
                    &h_lv,
                    above_sea,
                    None,
                    &def_extrap,
                )
                .unwrap();
                let mix_h = fpps_slices(
                    FloatSliceRef::F64(t64),
                    Some(FloatSliceRef::F32(q32)),
                    ncol,
                    nlev,
                    ak,
                    bk,
                    &ps,
                    &orog,
                    &h_lv,
                    above_sea,
                    None,
                    &def_extrap,
                )
                .unwrap();
                assert_close(
                    &f32_h,
                    &ref_h,
                    &format!("fpps f32 sea={above_sea} rev={is_rev}"),
                );
                assert_close(
                    &mix_h,
                    &ref_h,
                    &format!("fpps mix sea={above_sea} rev={is_rev}"),
                );
            }

            // 4. ppltp_slices
            let pv_lv = [1.5e-6, 2.0e-6];
            let ref_pv = ppltp(pv64, ncol, nlev, ak, bk, &ps, &coriolis, &pv_lv).unwrap();
            let f32_pv = ppltp_slices(
                FloatSliceRef::F32(pv32),
                ncol,
                nlev,
                ak,
                bk,
                &ps,
                &coriolis,
                &pv_lv,
            )
            .unwrap();
            assert_close(&f32_pv, &ref_pv, &format!("ppltp f32 rev={is_rev}"));
        }
    }

    /// Reference reverse linear scan from `fpps.F90` for 0.0 ULP index parity verification.
    fn ref_fpps_reverse_scan(geoph_levels: &[f64], target_phi: f64) -> usize {
        let nlev = geoph_levels.len();
        let mut il = nlev;
        for jlev in (1..=nlev).rev() {
            if target_phi - geoph_levels[jlev - 1] >= 0.0 {
                il = jlev;
            }
        }
        il
    }

    /// Reference reverse linear scan from `pplteta.F90` for 0.0 ULP index parity verification.
    fn ref_pplteta_reverse_scan(theta: &[f64], pxteta: f64) -> usize {
        let nlev = theta.len();
        let mut ilev = nlev - 1;
        for jss in (0..nlev).rev() {
            if theta[jss] < pxteta {
                ilev = jss;
            }
        }
        ilev
    }

    #[test]
    fn test_binary_search_helpers_exact_index_parity_edge_cases() {
        // 1. FPPS bracket selection: monotonic, plateau, inverted, NaN, +/-inf, nlev=1..L137
        let fpps_profiles: &[&[f64]] = &[
            // Monotonic decreasing
            &[100_000.0, 80_000.0, 50_000.0, 20_000.0, 0.0],
            // Equal-value plateaus
            &[100_000.0, 50_000.0, 50_000.0, 50_000.0, 10_000.0, 0.0],
            // Single level
            &[12_345.0],
            // Two levels
            &[50_000.0, 10_000.0],
            // Non-monotonic / inverted profiles
            &[100_000.0, 40_000.0, 70_000.0, 30_000.0, 60_000.0, 0.0],
            &[10_000.0, 20_000.0, 30_000.0, 40_000.0],
            // Profiles with NaN at start, middle, end, and all-NaN
            &[f64::NAN, 80_000.0, 40_000.0, 10_000.0],
            &[80_000.0, f64::NAN, 40_000.0, 10_000.0],
            &[80_000.0, 40_000.0, f64::NAN],
            &[f64::NAN, f64::NAN, f64::NAN],
            // Profiles with +/-inf and mixed NaN
            &[f64::INFINITY, 80_000.0, 40_000.0, f64::NEG_INFINITY],
            &[f64::INFINITY, f64::NAN, 50_000.0, f64::INFINITY, 10_000.0],
            &[f64::NEG_INFINITY, 50_000.0, f64::INFINITY],
            // Zeroes and negative values
            &[10.0, 0.0, -0.0, -10.0],
        ];

        let fpps_targets: &[f64] = &[
            f64::NEG_INFINITY,
            -100.0,
            -0.0,
            0.0,
            10_000.0,
            35_000.0,
            40_000.0,
            50_000.0,
            65_000.0,
            80_000.0,
            100_000.0,
            200_000.0,
            f64::INFINITY,
            f64::NAN,
        ];

        let mut total_cases = 0usize;
        for &prof in fpps_profiles {
            let is_mono_finite =
                prof.iter().all(|v| v.is_finite()) && prof.windows(2).all(|w| w[0] >= w[1]);
            let mut env = vec![0.0_f64; prof.len()];
            build_prefix_min_geoph(prof, &mut env);

            for &target in fpps_targets {
                let expected = ref_fpps_reverse_scan(prof, target);
                assert_eq!(
                    fpps_select_bracket_linear(prof, target),
                    expected,
                    "linear mismatch for prof={prof:?}, target={target}"
                );
                assert_eq!(
                    fpps_select_bracket_sorted(&env, target),
                    expected,
                    "envelope binary search mismatch for prof={prof:?}, target={target}"
                );
                if is_mono_finite {
                    assert_eq!(
                        fpps_select_bracket_sorted(prof, target),
                        expected,
                        "direct binary search mismatch for prof={prof:?}, target={target}"
                    );
                }
                total_cases += 1;
            }
        }
        assert!(total_cases >= 109);

        // 2. PPLTETA prefix-min binary search parity (monotonic, inverted, plateau, out-of-range)
        let theta_profiles: &[&[f64]] = &[
            &[420.0, 380.0, 340.0, 310.0, 290.0],
            &[400.0, 350.0, 350.0, 350.0, 300.0],
            &[400.0, 310.0, 345.0, 305.0, 330.0, 285.0],
            &[290.0, 310.0, 330.0, 350.0],
            &[300.0, 300.0],
        ];
        let theta_targets: &[f64] = &[
            250.0, 285.0, 290.0, 300.0, 305.0, 310.0, 340.0, 350.0, 420.0, 500.0,
        ];
        for &th in theta_profiles {
            let mut prefix_min = vec![0.0_f64; th.len()];
            let mut rmin = f64::INFINITY;
            for (dst, &v) in prefix_min.iter_mut().zip(th.iter()) {
                if v < rmin {
                    rmin = v;
                }
                *dst = rmin;
            }
            for &pxteta in theta_targets {
                let expected = ref_pplteta_reverse_scan(th, pxteta);
                let got = prefix_min
                    .partition_point(|&m| m >= pxteta)
                    .min(th.len() - 1);
                assert_eq!(
                    got, expected,
                    "pplteta mismatch for th={th:?}, pxteta={pxteta}"
                );
            }
        }
    }

    #[test]
    fn test_fpps_raw_nonmonotonic_and_nan_parity_single_and_multi_target() {
        let nlev = 5usize;
        let pin_geoph = [
            120_000.0, // half-level 0 (unused in 1..=nlev search)
            90_000.0,
            f64::NAN,
            30_000.0,
            60_000.0, // inversion above level 3
            10_000.0, // surface orography
        ];
        let pt = [220.0, 240.0, 260.0, 275.0, 290.0];
        let pr = [RD; 5];
        let presh = [100.0, 10_000.0, 30_000.0, 60_000.0, 85_000.0, 100_000.0];
        let pst = [292.0];
        let targets = [5_000.0, 10_000.0, 35_000.0, 50_000.0, 95_000.0, f64::NAN];

        // Multi-target (envelope path)
        let multi = fpps_raw(
            &pin_geoph,
            &targets,
            &pt,
            &pr,
            &presh,
            &pst,
            1,
            nlev,
            targets.len(),
        )
        .unwrap();

        // Single-target (forward early-exit scan path) must match multi-target bit-for-bit
        for (i, &target) in targets.iter().enumerate() {
            let single =
                fpps_raw(&pin_geoph, &[target], &pt, &pr, &presh, &pst, 1, nlev, 1).unwrap();
            if multi[i].is_nan() {
                assert!(single[0].is_nan());
            } else {
                assert_eq!(single[0].to_bits(), multi[i].to_bits());
            }
        }
    }

    #[test]
    fn test_ppltp_full_sorted_pvcap_nan_and_nonmonotonic_zpvplus_regression() {
        let ak = [0.0, 5_000.0, 15_000.0, 20_000.0, 10_000.0, 0.0];
        let bk = [0.0, 0.0, 0.05, 0.25, 0.65, 1.0];
        let nlev = 5usize;
        let ps = [101_325.0];
        let cor = [1.0e-4];
        // Non-monotonic PV profile with a tropopause fold (drops below 2e-6 then rises back above 2e-6)
        let pv = [5.0e-6, 3.0e-6, 1.0e-6, 2.8e-6, 0.5e-6];
        let pv_levels = [2.0e-6];

        // 1. Non-monotonic zpvplus fold detection (isrchfge at targets.rs:L578) must detect the fold.
        let (p_fold, cp_fold) = ppltp_full(
            &pv, 1, nlev, &ak, &bk, &ps, &cor, &pv_levels, 5_000.0, 1, false, true,
        )
        .unwrap();
        assert!(p_fold[0].is_finite() && p_fold[0] > 0.0);
        assert_eq!(
            cp_fold[0], 1.0,
            "expected tropopause fold flag cp2d=1.0 on non-monotonic zpvplus"
        );

        // Monotonic PV profile has no fold -> cp2d = 0.0.
        let pv_mono = [5.0e-6, 3.0e-6, 1.5e-6, 1.0e-6, 0.5e-6];
        let (_p_mono, cp_mono) = ppltp_full(
            &pv_mono, 1, nlev, &ak, &bk, &ps, &cor, &pv_levels, 5_000.0, 1, false, true,
        )
        .unwrap();
        assert_eq!(cp_mono[0], 0.0);

        // 2. pvcap = NaN must match isrchfge(&sc.presf, f64::NAN) == nlev + 1 (same as pvcap > max presf).
        for ldcp in [false, true] {
            let (p_nan, cp_nan) = ppltp_full(
                &pv,
                1,
                nlev,
                &ak,
                &bk,
                &ps,
                &cor,
                &pv_levels,
                f64::NAN,
                1,
                false,
                ldcp,
            )
            .unwrap();
            let (p_hi, cp_hi) = ppltp_full(
                &pv, 1, nlev, &ak, &bk, &ps, &cor, &pv_levels, 1.0e9, 1, false, ldcp,
            )
            .unwrap();
            assert_eq!(p_nan[0].to_bits(), p_hi[0].to_bits());
            assert_eq!(cp_nan[0].to_bits(), cp_hi[0].to_bits());
        }
    }
}
