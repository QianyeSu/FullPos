//! OpenIFS CY49R1 `APACHE` coupled vertical interpolation and `LESCALE` planetary boundary-layer
//! pressure-scaling adjustments.
//!
//! Reference upstream routine (CY49R1 synced):
//! - `extern/fullpos/upstream/arpifs/pp_obs/apache.F90`
//! - `legacy/src/_vertical_native_wrappers.F90` (`fullpos_apache_column_pressure_tuvq_c`)
//!
//! Executes in cache-resident column tiles (`VERTICAL_TILE_COLS = 256` columns per Rayon task)
//! with zero full-grid intermediate allocations, slashing peak RSS compared to Fortran `APACHE`.

use fullpos_core::constants::{RATM, TOPPRES};
use fullpos_core::{FullposError, FullposFloat, Result};
use rayon::prelude::*;

use crate::hydrostatic::{
    gphpre_pressures_col_with_prefix, gprcp_point, should_parallelize, validate_hybrid_ab,
    HybridTopPrefix,
};
use crate::pp_chain::{ppflev_point, ppq_col, ppt_col, ppuv_col, PpBracketPoint, PpColTables};
use crate::targets::{fpview_col, fpview_weights, VERTICAL_TILE_COLS};

/// Coupled `(T, U, V, Q)` output returned by OpenIFS CY49R1 `APACHE`.
#[derive(Debug, Clone)]
pub struct ApacheTuvqResult<T: FullposFloat> {
    /// Interpolated temperature `(ncol, nout)` [K].
    pub temperature: Vec<T>,
    /// Interpolated zonal wind `(ncol, nout)` [m s-1].
    pub u: Vec<T>,
    /// Interpolated meridional wind `(ncol, nout)` [m s-1].
    pub v: Vec<T>,
    /// Interpolated specific humidity `(ncol, nout)` [kg kg-1].
    pub q: Vec<T>,
}

/// Compute `LESCALE` boundary-layer blending weights (`FPVIEW`, `PDPBLC = 0.0`) when target
/// surface pressure differs from source surface pressure (`YOMPPVI%LESCALE`).
pub fn lescale(
    source_ps: &[f64],
    target_ps: &[f64],
    target_pressures: &[f64],
    ncol: usize,
    nout: usize,
) -> Result<Vec<f64>> {
    fpview_weights(source_ps, target_ps, target_pressures, 0.0, ncol, nout)
}

/// Execute coupled OpenIFS CY49R1 `APACHE` vertical interpolation of `(T, U, V, Q)` onto
/// per-column target pressures with optional `target_ps` and `enable_lescale`.
///
/// Matches `extern/fullpos/upstream/arpifs/pp_obs/apache.F90` (`LDNEIGE=F, LDPDEP=F,
/// LDWHALF=F, LDWFULL=F, LDOBS=F, LDSPCH=T, PDPBLC=0, PORO1=PORO2=0`,
/// `LESCALE_T = LESCALE_Q = LESCALE_U = enable_lescale`) and
/// `legacy/src/_vertical_native_wrappers.F90::fullpos_apache_column_pressure_tuvq_c`.
#[allow(clippy::too_many_arguments)]
pub fn apache<T: FullposFloat>(
    ncol: usize,
    nlev: usize,
    nout: usize,
    t: &[T],
    u: &[T],
    v: &[T],
    q: &[T],
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: &[f64],
    target_ps: Option<&[f64]>,
    enable_lescale: bool,
) -> Result<ApacheTuvqResult<T>> {
    if ncol == 0 || nlev <= 1 || nout == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "apache requires ncol >= 1, nlev >= 2, nout >= 1; got ({ncol}, {nlev}, {nout})"
        )));
    }
    let ab_nlev = validate_hybrid_ab(ak, bk, 2)?;
    if ab_nlev != nlev {
        return Err(FullposError::dim_mismatch(
            format!("ak/bk length {}", nlev + 1),
            ak.len().to_string(),
        ));
    }
    let total_in = ncol * nlev;
    for (name, len) in [
        ("t", t.len()),
        ("u", u.len()),
        ("v", v.len()),
        ("q", q.len()),
    ] {
        if len != total_in {
            return Err(FullposError::dim_mismatch(
                format!("{name} length {total_in} ({ncol}x{nlev})"),
                len.to_string(),
            ));
        }
    }
    if ps.len() != ncol {
        return Err(FullposError::dim_mismatch(
            format!("ps length {ncol}"),
            ps.len().to_string(),
        ));
    }
    let eff_target_ps = match target_ps {
        Some(tps) => {
            if tps.len() != ncol {
                return Err(FullposError::dim_mismatch(
                    format!("target_ps length {ncol}"),
                    tps.len().to_string(),
                ));
            }
            tps
        }
        None => ps,
    };
    let total_out = ncol * nout;
    if targets.len() != total_out {
        return Err(FullposError::dim_mismatch(
            format!("targets length {total_out} ({ncol}x{nout})"),
            targets.len().to_string(),
        ));
    }
    for (j, (&p1, &p2)) in ps.iter().zip(eff_target_ps.iter()).enumerate() {
        if !p1.is_finite() || p1 <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "apache: source surface pressure must be positive and finite at col {j}, got {p1}"
            )));
        }
        if !p2.is_finite() || p2 <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "apache: target surface pressure must be positive and finite at col {j}, got {p2}"
            )));
        }
    }
    for &p in targets {
        if !p.is_finite() || p <= 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "apache: target pressure must be positive and finite, got {p}"
            )));
        }
    }

    let mut vdelb = vec![0.0_f64; nlev];
    let mut vc = vec![0.0_f64; nlev];
    for k in 0..nlev {
        vdelb[k] = bk[k + 1] - bk[k];
        vc[k] = ak[k + 1] * bk[k] - ak[k] * bk[k + 1];
    }
    let has_zero_top_1 = ps.iter().any(|&p_s| ak[0] + bk[0] * p_s <= TOPPRES);
    let prefix_1 = HybridTopPrefix::build_gphpre(ak, bk, &vdelb, &vc, has_zero_top_1, true)?;
    let has_zero_top_e = if enable_lescale {
        eff_target_ps
            .iter()
            .any(|&p_s| ak[0] + bk[0] * p_s <= TOPPRES)
    } else {
        false
    };
    let prefix_e = if enable_lescale && has_zero_top_e != has_zero_top_1 {
        Some(HybridTopPrefix::build_gphpre(
            ak,
            bk,
            &vdelb,
            &vc,
            has_zero_top_e,
            true,
        )?)
    } else {
        None
    };

    let mut t_out = vec![T::ZERO; total_out];
    let mut u_out = vec![T::ZERO; total_out];
    let mut v_out = vec![T::ZERO; total_out];
    let mut q_out = vec![T::ZERO; total_out];

    let run_tile = |col_start: usize,
                    tc: &mut [T],
                    uc: &mut [T],
                    vc_out: &mut [T],
                    qc: &mut [T]|
     -> Result<()> {
        let tile_cols = tc.len() / nout;

        // System 1 single-column scratch buffers (reused across every column in tile -> L1/L2 hot).
        let mut pres1h = vec![0.0_f64; nlev + 1];
        let mut pres1f = vec![0.0_f64; nlev];
        let mut tables1 = PpColTables::new(nlev);

        let mut t1_col = vec![0.0_f64; nlev];
        let mut u1_col = vec![0.0_f64; nlev];
        let mut v1_col = vec![0.0_f64; nlev];
        let mut q1_col = vec![0.0_f64; nlev];
        let mut pr1_col = vec![0.0_f64; nlev];
        let mut pkap1_col = vec![0.0_f64; nlev];

        let mut brackets1: Vec<PpBracketPoint> = Vec::with_capacity(nout);
        let mut lnp2f = vec![0.0_f64; nout];
        let mut t2_col = vec![0.0_f64; nout];
        let mut u2_col = vec![0.0_f64; nout];
        let mut v2_col = vec![0.0_f64; nout];
        let mut q2_col = vec![0.0_f64; nout];

        let mut buf_a = vec![0.0_f64; nlev + 1];
        let mut buf_b = vec![0.0_f64; nlev + 1];

        // Optional System ESCALE scratch buffers (allocated only when enable_lescale == true).
        let mut zpesch = if enable_lescale {
            vec![0.0_f64; nlev + 1]
        } else {
            Vec::new()
        };
        let mut zpescf = if enable_lescale {
            vec![0.0_f64; nlev]
        } else {
            Vec::new()
        };
        let mut tables_e = if enable_lescale {
            PpColTables::new(nlev)
        } else {
            PpColTables::new(0)
        };
        let mut zte_col = if enable_lescale {
            vec![0.0_f64; nlev]
        } else {
            Vec::new()
        };
        let mut zwalfaf = if enable_lescale {
            vec![0.0_f64; nout]
        } else {
            Vec::new()
        };
        let mut brackets_e: Vec<PpBracketPoint> = if enable_lescale {
            Vec::with_capacity(nout)
        } else {
            Vec::new()
        };
        let mut zwork_a = if enable_lescale {
            vec![0.0_f64; nout]
        } else {
            Vec::new()
        };
        let mut zwork_b = if enable_lescale {
            vec![0.0_f64; nout]
        } else {
            Vec::new()
        };
        let eff_prefix_e = prefix_e.as_ref().unwrap_or(&prefix_1);

        for local_j in 0..tile_cols {
            let j = col_start + local_j;
            let ps1 = ps[j];
            let ps2 = eff_target_ps[j];

            // 1. System 1 pressures via GPHPRE (presh[nlev] = ps1) & PPINIT full-level tables
            //    with pure-pressure HybridTopPrefix reuse (skips unused delp/rdelp/lnpr/alph/rtgr
            //    and unused half-level inv_dp_h/inv_dlnp_h reciprocals; 0.0 bit-exact).
            gphpre_pressures_col_with_prefix(
                ak,
                bk,
                ps1,
                has_zero_top_1,
                &prefix_1,
                &mut pres1h,
                &mut pres1f,
            )?;
            tables1.fill_full_with_prefix(&pres1h, &pres1f, &prefix_1, false);

            let in_r = j * nlev..(j + 1) * nlev;
            for k in 0..nlev {
                t1_col[k] = t[in_r.start + k].to_f64();
                u1_col[k] = u[in_r.start + k].to_f64();
                v1_col[k] = v[in_r.start + k].to_f64();
                let qv = q[in_r.start + k].to_f64();
                q1_col[k] = qv;
                let (r_moist, _, kap) = gprcp_point(qv);
                pr1_col[k] = r_moist;
                pkap1_col[k] = kap;
            }

            let pts1 = t1_col[nlev - 1];
            let pts2 = pts1;
            let ztstar1 = pts1;
            let ztsea1 = pts1; // PORO1 = 0.0 -> PTS1 + ZDTDZSG * 0.0

            // 2. Target brackets & ln(p2) for System 1.
            let pepr2f = &targets[j * nout..(j + 1) * nout];
            brackets1.clear();
            for (lev, &p2) in pepr2f.iter().enumerate() {
                lnp2f[lev] = p2.ln();
                brackets1.push(ppflev_point(&pres1h, &pres1f, p2));
            }

            // 3. System 1 interpolations: PPUV, PPT, PPQ (apache.F90 section 4.2.2-4.2.4).
            ppuv_col(
                &tables1,
                &brackets1,
                &lnp2f,
                &u1_col,
                &v1_col,
                &mut u2_col,
                &mut v2_col,
                &mut buf_a,
                &mut buf_b,
            );
            ppt_col(
                &tables1,
                &brackets1,
                pepr2f,
                &lnp2f,
                true,
                0.0,
                ztstar1,
                ztsea1,
                &pr1_col,
                &t1_col,
                &mut t2_col,
                &mut buf_a,
                &mut buf_b,
            );
            ppq_col(
                &tables1,
                &brackets1,
                pepr2f,
                &q1_col,
                &mut q2_col,
                &mut buf_a,
            );

            // 4. Optional System ESCALE (apache.F90 sections 2.1, 3, 4.1, 4.3).
            if enable_lescale {
                fpview_col(ps1, ps2, pepr2f, 0.0, &mut zwalfaf);

                gphpre_pressures_col_with_prefix(
                    ak,
                    bk,
                    ps2,
                    has_zero_top_e,
                    eff_prefix_e,
                    &mut zpesch,
                    &mut zpescf,
                )?;
                tables_e.fill_full_with_prefix(&zpesch, &zpescf, eff_prefix_e, false);

                // Potential-temperature shift into ESCALE pressure system (apache.F90 lines 358-379).
                let kap_bot = pkap1_col[nlev - 1];
                let zthets1 = pts1 * (RATM / pres1h[nlev]).powf(kap_bot);
                let zthets2 = pts2 * (RATM / zpesch[nlev]).powf(kap_bot);
                for k in 0..nlev {
                    let kap = pkap1_col[k];
                    let zthet1 = t1_col[k] * (RATM / pres1f[k]).powf(kap);
                    zte_col[k] = (zthet1 - zthets1 + zthets2) * (zpescf[k] / RATM).powf(kap);
                }

                brackets_e.clear();
                for &p2 in pepr2f {
                    brackets_e.push(ppflev_point(&zpesch, &zpescf, p2));
                }

                // ESCALE winds (LESCALE_U = true)
                ppuv_col(
                    &tables_e,
                    &brackets_e,
                    &lnp2f,
                    &u1_col,
                    &v1_col,
                    &mut zwork_a,
                    &mut zwork_b,
                    &mut buf_a,
                    &mut buf_b,
                );
                for lev in 0..nout {
                    let w = zwalfaf[lev];
                    u2_col[lev] = w * u2_col[lev] + (1.0 - w) * zwork_a[lev];
                    v2_col[lev] = w * v2_col[lev] + (1.0 - w) * zwork_b[lev];
                }

                // ESCALE temperature (LESCALE_T = true; CY49R1 gprcp.F90:276 defaults
                // LDTHERMACT=.TRUE., so ZRE == PR1 = RD + (RV - RD)*q when LDSPCH=T and other GFL=0)
                ppt_col(
                    &tables_e,
                    &brackets_e,
                    pepr2f,
                    &lnp2f,
                    true,
                    0.0,
                    pts2,
                    ztsea1,
                    &pr1_col,
                    &zte_col,
                    &mut zwork_a,
                    &mut buf_a,
                    &mut buf_b,
                );
                for lev in 0..nout {
                    let w = zwalfaf[lev];
                    t2_col[lev] = w * t2_col[lev] + (1.0 - w) * zwork_a[lev];
                }

                // ESCALE specific humidity (LESCALE_Q = true, LDSPCH = true)
                ppq_col(
                    &tables_e,
                    &brackets_e,
                    pepr2f,
                    &q1_col,
                    &mut zwork_a,
                    &mut buf_a,
                );
                for lev in 0..nout {
                    let w = zwalfaf[lev];
                    q2_col[lev] = w * q2_col[lev] + (1.0 - w) * zwork_a[lev];
                }
            }

            let out_r = local_j * nout..(local_j + 1) * nout;
            for lev in 0..nout {
                tc[out_r.start + lev] = T::from_f64(t2_col[lev]);
                uc[out_r.start + lev] = T::from_f64(u2_col[lev]);
                vc_out[out_r.start + lev] = T::from_f64(v2_col[lev]);
                qc[out_r.start + lev] = T::from_f64(q2_col[lev]);
            }
        }
        Ok(())
    };

    if should_parallelize(ncol * nlev.max(nout)) {
        t_out
            .par_chunks_mut(VERTICAL_TILE_COLS * nout)
            .zip(u_out.par_chunks_mut(VERTICAL_TILE_COLS * nout))
            .zip(v_out.par_chunks_mut(VERTICAL_TILE_COLS * nout))
            .zip(q_out.par_chunks_mut(VERTICAL_TILE_COLS * nout))
            .enumerate()
            .try_for_each(|(tile_idx, (((tc, uc), vc_o), qc))| {
                run_tile(tile_idx * VERTICAL_TILE_COLS, tc, uc, vc_o, qc)
            })?;
    } else {
        run_tile(0, &mut t_out, &mut u_out, &mut v_out, &mut q_out)?;
    }

    Ok(ApacheTuvqResult {
        temperature: t_out,
        u: u_out,
        v: v_out,
        q: q_out,
    })
}

/// Convenience alias matching `_vertical_native.apache_column_pressure_tuvq`.
#[allow(clippy::too_many_arguments)]
pub fn apache_column_pressure_tuvq<T: FullposFloat>(
    ncol: usize,
    nlev: usize,
    nout: usize,
    t: &[T],
    u: &[T],
    v: &[T],
    q: &[T],
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    targets: &[f64],
    target_ps: Option<&[f64]>,
    enable_lescale: bool,
) -> Result<ApacheTuvqResult<T>> {
    apache(
        ncol,
        nlev,
        nout,
        t,
        u,
        v,
        q,
        ak,
        bk,
        ps,
        targets,
        target_ps,
        enable_lescale,
    )
}
