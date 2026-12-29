//! Regression tests for level-by-level micro-tile gather/scatter refactoring.
//!
//! Verifies bit-for-bit parity against `ncol = 1` single-column execution across
//! non-multiple micro-tile widths (`ncol = 1, 17, 257`), both `f32` and `f64`,
//! and mixed valid + NaN/non-finite columns (plus day/night alternation for
//! ACRANEB2) across all five refactored 3D batch kernels.

use fullpos_core::FullposFloat;
use fullpos_physics::cloud_optics::{
    diagnose_ac_cloud_model2_batch_with_constants, diagnose_ac_cloud_model_batch_with_constants,
};
use fullpos_physics::convection::cape_plume::diagnose_cape_cin_batch_with_constants;
use fullpos_physics::convection::updraft::diagnose_convective_ascent_batch_with_constants;
use fullpos_physics::eddy_diffusivity::diagnose_eddy_diffusivity_batch_with_constants;
use fullpos_physics::gravity_wave::orographic::{
    diagnose_sso_drag_batch_with_constants, diagnose_sso_setup_batch_with_constants,
};

const TEST_NCOLS: &[usize] = &[1, 17, 257];

fn assert_float_bits_eq<T: FullposFloat>(actual: T, expected: T, label: &str) {
    let a = actual.to_f64();
    let e = expected.to_f64();
    if e.is_nan() {
        assert!(a.is_nan(), "{label}: expected NaN, got {a}");
    } else {
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{label}: bit mismatch actual={a} expected={e}"
        );
    }
}

fn assert_2d_col_parity<T: FullposFloat>(
    batch: &[T],
    single: &[T],
    nlev: usize,
    ncol: usize,
    col: usize,
    label: &str,
) {
    for k in 0..nlev {
        assert_float_bits_eq(
            batch[k * ncol + col],
            single[k],
            &format!("{label}[k={k}, col={col}, ncol={ncol}]"),
        );
    }
}

fn extract_col<T: Copy>(arr: &[T], nlev: usize, ncol: usize, col: usize) -> Vec<T> {
    (0..nlev).map(|k| arr[k * ncol + col]).collect()
}

/// Deterministic column-dependent atmospheric profile (top-down, `nlev` full levels).
fn build_hydrostatic_column(
    nlev: usize,
    col: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let phase = (col % 13) as f64;
    let p_top = 1_500.0 + 50.0 * (col % 5) as f64;
    let p_sfc = 100_500.0 + 180.0 * (col % 7) as f64;

    let mut p_h = vec![0.0; nlev + 1];
    for k in 0..=nlev {
        let frac = k as f64 / nlev as f64;
        p_h[k] = p_top + (p_sfc - p_top) * frac;
    }

    let mut p = vec![0.0; nlev];
    let mut t = vec![0.0; nlev];
    let mut q = vec![0.0; nlev];
    let mut geom = vec![0.0; nlev];
    let mut geom_h = vec![0.0; nlev + 1];

    for k in 0..nlev {
        p[k] = 0.5 * (p_h[k] + p_h[k + 1]);
        let frac = (k as f64 + 0.5) / nlev as f64;
        t[k] = 215.0 + 82.0 * frac + 0.9 * (phase - 6.0);
        q[k] = (0.014 * frac.powi(3) + 1.0e-5) * (1.0 + 0.04 * (col % 4) as f64);
    }

    let rd = 287.0597;
    geom_h[nlev] = 0.0;
    for k in (0..nlev).rev() {
        let tv = t[k] * (1.0 + 0.608 * q[k]);
        let dp_ln = (p_h[k + 1] / p_h[k]).ln();
        geom_h[k] = geom_h[k + 1] + rd * tv * dp_ln;
        geom[k] = 0.5 * (geom_h[k] + geom_h[k + 1]);
    }

    (p, p_h, t, q, geom, geom_h)
}

fn inject_nonfinite_pattern<T: FullposFloat>(
    col: usize,
    nlev: usize,
    target: &mut [T],
    ncol: usize,
) {
    if col == 0 && ncol == 1 {
        return;
    }
    match col % 19 {
        5 => target[(nlev / 2) * ncol + col] = T::from_f64(f64::NAN),
        11 => target[(nlev - 1) * ncol + col] = T::from_f64(f64::INFINITY),
        17 => target[col] = T::from_f64(f64::NEG_INFINITY),
        _ => {}
    }
}

// =========================================================================
// 1. CAPE / CIN (diagnose_cape_cin_batch_with_constants)
// =========================================================================

fn check_cape_cin_parity<T: FullposFloat>() {
    let nlev = 24;
    for &ncol in TEST_NCOLS {
        let mut p = vec![T::from_f64(0.0); nlev * ncol];
        let mut p_h = vec![T::from_f64(0.0); (nlev + 1) * ncol];
        let mut t = vec![T::from_f64(0.0); nlev * ncol];
        let mut q = vec![T::from_f64(0.0); nlev * ncol];

        for col in 0..ncol {
            let (pc, phc, tc, qc, _, _) = build_hydrostatic_column(nlev, col);
            for k in 0..nlev {
                p[k * ncol + col] = T::from_f64(pc[k]);
                t[k * ncol + col] = T::from_f64(tc[k]);
                q[k * ncol + col] = T::from_f64(qc[k]);
            }
            for k in 0..=nlev {
                p_h[k * ncol + col] = T::from_f64(phc[k]);
            }
            inject_nonfinite_pattern(col, nlev, &mut t, ncol);
        }

        let batch = diagnose_cape_cin_batch_with_constants(
            &p, &p_h, &t, &q, nlev, ncol, None, false, None, None,
        )
        .expect("cape_cin batch should succeed");

        for col in 0..ncol {
            let pc = extract_col(&p, nlev, ncol, col);
            let phc = extract_col(&p_h, nlev + 1, ncol, col);
            let tc = extract_col(&t, nlev, ncol, col);
            let qc = extract_col(&q, nlev, ncol, col);
            let single = diagnose_cape_cin_batch_with_constants(
                &pc, &phc, &tc, &qc, nlev, 1, None, false, None, None,
            )
            .expect("cape_cin single col should succeed");

            assert_float_bits_eq(batch.cape_thetae[col], single.cape_thetae[0], "cape_thetae");
            assert_float_bits_eq(batch.mucape[col], single.mucape[0], "mucape");
            assert_float_bits_eq(batch.mlcape_50[col], single.mlcape_50[0], "mlcape_50");
            assert_float_bits_eq(batch.mlcape_100[col], single.mlcape_100[0], "mlcape_100");
            assert_float_bits_eq(batch.mucin[col], single.mucin[0], "mucin");
            assert_float_bits_eq(batch.mlcin_50[col], single.mlcin_50[0], "mlcin_50");
            assert_float_bits_eq(batch.mlcin_100[col], single.mlcin_100[0], "mlcin_100");
            assert_float_bits_eq(batch.p_depl[col], single.p_depl[0], "p_depl");
        }
    }
}

#[test]
fn regression_cape_cin_micro_tile_parity_f64_and_f32() {
    check_cape_cin_parity::<f64>();
    check_cape_cin_parity::<f32>();
}

// =========================================================================
// 2. Convective Ascent (diagnose_convective_ascent_batch_with_constants)
// =========================================================================

fn check_convective_ascent_parity<T: FullposFloat>() {
    let nlev = 20;
    for &ncol in TEST_NCOLS {
        let mut t_enh = vec![T::from_f64(0.0); nlev * ncol];
        let mut q_enh = vec![T::from_f64(0.0); nlev * ncol];
        let mut t_en = vec![T::from_f64(0.0); nlev * ncol];
        let mut q_en = vec![T::from_f64(0.0); nlev * ncol];
        let mut q_sen = vec![T::from_f64(0.0); nlev * ncol];
        let mut litot = vec![T::from_f64(0.0); nlev * ncol];
        let mut geom = vec![T::from_f64(0.0); nlev * ncol];
        let mut geom_h = vec![T::from_f64(0.0); (nlev + 1) * ncol];
        let mut p = vec![T::from_f64(0.0); nlev * ncol];
        let mut p_h = vec![T::from_f64(0.0); (nlev + 1) * ncol];
        let mut vervel = vec![T::from_f64(0.0); nlev * ncol];
        let mut t_u = vec![T::from_f64(0.0); nlev * ncol];
        let mut q_u = vec![T::from_f64(0.0); nlev * ncol];
        let mut l_u = vec![T::from_f64(0.0); nlev * ncol];
        let mut klab = vec![0_u8; nlev * ncol];
        let mut w_ubase = vec![T::from_f64(0.0); ncol];
        let mut mfub = vec![T::from_f64(0.0); ncol];
        let mut ldcum = vec![false; ncol];
        let mut ktype = vec![0_u8; ncol];
        let mut kcbot = vec![0_u32; ncol];
        let mut kdpl = vec![0_u32; ncol];

        for col in 0..ncol {
            let (pc, phc, tc, qc, gc, ghc) = build_hydrostatic_column(nlev, col);
            let active = col % 4 != 0;
            let cbot = (nlev - 4) as u32;
            let dpl = (nlev - 2) as u32;
            ldcum[col] = active;
            ktype[col] = if active { ((col % 2) + 1) as u8 } else { 0 };
            kcbot[col] = cbot;
            kdpl[col] = dpl;
            w_ubase[col] = T::from_f64(1.0 + 0.1 * (col % 5) as f64);
            mfub[col] = T::from_f64(if active {
                0.04 + 0.005 * (col % 3) as f64
            } else {
                0.0
            });

            for k in 0..nlev {
                p[k * ncol + col] = T::from_f64(pc[k]);
                t_en[k * ncol + col] = T::from_f64(tc[k]);
                q_en[k * ncol + col] = T::from_f64(qc[k]);
                q_sen[k * ncol + col] = T::from_f64(qc[k] * 1.15);
                litot[k * ncol + col] = T::from_f64(1.0e-5 * (k as f64 + 1.0));
                geom[k * ncol + col] = T::from_f64(gc[k]);
                vervel[k * ncol + col] = T::from_f64(-0.12 - 0.01 * (col % 4) as f64);
                t_u[k * ncol + col] = T::from_f64(tc[k] + 1.5);
                q_u[k * ncol + col] = T::from_f64(qc[k] * 1.05);
                l_u[k * ncol + col] = T::from_f64(1.0e-4);
                klab[k * ncol + col] = if k >= cbot as usize { 1 } else { 0 };
                t_enh[k * ncol + col] = T::from_f64(tc[k]);
                q_enh[k * ncol + col] = T::from_f64(qc[k]);
            }
            for k in 0..=nlev {
                p_h[k * ncol + col] = T::from_f64(phc[k]);
                geom_h[k * ncol + col] = T::from_f64(ghc[k]);
            }
            inject_nonfinite_pattern(col, nlev, &mut t_en, ncol);
        }

        let batch = diagnose_convective_ascent_batch_with_constants(
            &t_enh, &q_enh, &t_en, &q_en, &q_sen, &litot, &geom, &geom_h, &p, &p_h, &vervel, &t_u,
            &q_u, &l_u, &klab, &w_ubase, &mfub, &ldcum, &ktype, &kcbot, &kdpl, 900.0, true, false,
            None, nlev, ncol, None, None,
        )
        .expect("convective_ascent batch should succeed");

        for col in 0..ncol {
            let single = diagnose_convective_ascent_batch_with_constants(
                &extract_col(&t_enh, nlev, ncol, col),
                &extract_col(&q_enh, nlev, ncol, col),
                &extract_col(&t_en, nlev, ncol, col),
                &extract_col(&q_en, nlev, ncol, col),
                &extract_col(&q_sen, nlev, ncol, col),
                &extract_col(&litot, nlev, ncol, col),
                &extract_col(&geom, nlev, ncol, col),
                &extract_col(&geom_h, nlev + 1, ncol, col),
                &extract_col(&p, nlev, ncol, col),
                &extract_col(&p_h, nlev + 1, ncol, col),
                &extract_col(&vervel, nlev, ncol, col),
                &extract_col(&t_u, nlev, ncol, col),
                &extract_col(&q_u, nlev, ncol, col),
                &extract_col(&l_u, nlev, ncol, col),
                &extract_col(&klab, nlev, ncol, col),
                &[w_ubase[col]],
                &[mfub[col]],
                &[ldcum[col]],
                &[ktype[col]],
                &[kcbot[col]],
                &[kdpl[col]],
                900.0,
                true,
                false,
                None,
                nlev,
                1,
                None,
                None,
            )
            .expect("convective_ascent single col should succeed");

            assert_2d_col_parity(&batch.t_u, &single.t_u, nlev, ncol, col, "t_u");
            assert_2d_col_parity(&batch.q_u, &single.q_u, nlev, ncol, col, "q_u");
            assert_2d_col_parity(&batch.l_u, &single.l_u, nlev, ncol, col, "l_u");
            assert_2d_col_parity(&batch.l_rain, &single.l_rain, nlev, ncol, col, "l_rain");
            assert_2d_col_parity(&batch.mfu, &single.mfu, nlev, ncol, col, "mfu");
            assert_2d_col_parity(&batch.mfu_s, &single.mfu_s, nlev, ncol, col, "mfu_s");
            assert_2d_col_parity(&batch.mfu_q, &single.mfu_q, nlev, ncol, col, "mfu_q");
            assert_2d_col_parity(&batch.mfu_l, &single.mfu_l, nlev, ncol, col, "mfu_l");
            assert_2d_col_parity(&batch.lude, &single.lude, nlev, ncol, col, "lude");
            assert_2d_col_parity(
                &batch.mfude_rate,
                &single.mfude_rate,
                nlev,
                ncol,
                col,
                "mfude_rate",
            );
            assert_2d_col_parity(&batch.dmfup, &single.dmfup, nlev, ncol, col, "dmfup");
            assert_2d_col_parity(&batch.dmfen, &single.dmfen, nlev, ncol, col, "dmfen");
            assert_2d_col_parity(&batch.kine_u, &single.kine_u, nlev, ncol, col, "kine_u");
            for k in 0..nlev {
                assert_eq!(
                    batch.klab[k * ncol + col],
                    single.klab[k],
                    "klab[k={k}, col={col}, ncol={ncol}]"
                );
            }
            assert_float_bits_eq(batch.w_mean[col], single.w_mean[0], "w_mean");
            assert_eq!(batch.kctop[col], single.kctop[0], "kctop col={col}");
            assert_eq!(batch.kcbot[col], single.kcbot[0], "kcbot col={col}");
            assert_eq!(batch.ktype[col], single.ktype[0], "ktype col={col}");
            assert_eq!(batch.ldcum[col], single.ldcum[0], "ldcum col={col}");
            assert_eq!(
                batch.lscvflag[col], single.lscvflag[0],
                "lscvflag col={col}"
            );
        }
    }
}

#[test]
fn regression_convective_ascent_micro_tile_parity_f64_and_f32() {
    check_convective_ascent_parity::<f64>();
    check_convective_ascent_parity::<f32>();
}

// =========================================================================
// 3. Eddy Diffusivity (diagnose_eddy_diffusivity_batch_with_constants)
// =========================================================================

fn check_eddy_diffusivity_parity<T: FullposFloat>() {
    let nlev = 22;
    for &ncol in TEST_NCOLS {
        let mut u = vec![T::from_f64(0.0); nlev * ncol];
        let mut v = vec![T::from_f64(0.0); nlev * ncol];
        let mut t = vec![T::from_f64(0.0); nlev * ncol];
        let mut q = vec![T::from_f64(0.0); nlev * ncol];
        let mut p_full = vec![T::from_f64(0.0); nlev * ncol];
        let mut geom_full = vec![T::from_f64(0.0); nlev * ncol];
        let mut cptgz = vec![T::from_f64(0.0); nlev * ncol];
        let mut p_half = vec![T::from_f64(0.0); (nlev + 1) * ncol];
        let mut geom_half = vec![T::from_f64(0.0); (nlev + 1) * ncol];
        let mut z0m = vec![T::from_f64(0.0); ncol];
        let mut kmfl = vec![T::from_f64(0.0); ncol];
        let mut khfl = vec![T::from_f64(0.0); ncol];
        let mut kqfl = vec![T::from_f64(0.0); ncol];
        let mut khvfl = vec![T::from_f64(0.0); ncol];
        let mut k_inv = vec![0_u32; ncol];
        let mut k_cbase = vec![0_u32; ncol];
        let mut k_ctop = vec![0_u32; ncol];
        let mut pbl_type = vec![0_u8; ncol];

        for col in 0..ncol {
            let (pc, phc, tc, qc, gc, ghc) = build_hydrostatic_column(nlev, col);
            z0m[col] = T::from_f64(0.05 + 0.01 * (col % 5) as f64);
            kmfl[col] = T::from_f64(-0.15 - 0.02 * (col % 4) as f64);
            khfl[col] = T::from_f64(-0.08 + 0.03 * (col % 3) as f64);
            kqfl[col] = T::from_f64(-1.0e-5);
            khvfl[col] = T::from_f64(-0.09 + 0.02 * (col % 3) as f64);
            k_inv[col] = (nlev - 5) as u32;
            k_cbase[col] = (nlev - 3) as u32;
            k_ctop[col] = (nlev - 7) as u32;
            pbl_type[col] = (col % 4) as u8;

            for k in 0..nlev {
                let frac = k as f64 / nlev as f64;
                u[k * ncol + col] = T::from_f64(18.0 * (1.0 - 0.5 * frac) + 0.3 * (col % 7) as f64);
                v[k * ncol + col] = T::from_f64(-6.0 * (1.0 - 0.4 * frac) + 0.2 * (col % 5) as f64);
                t[k * ncol + col] = T::from_f64(tc[k]);
                q[k * ncol + col] = T::from_f64(qc[k]);
                p_full[k * ncol + col] = T::from_f64(pc[k]);
                geom_full[k * ncol + col] = T::from_f64(gc[k]);
                cptgz[k * ncol + col] = T::from_f64(1004.7 * tc[k] + gc[k]);
            }
            for k in 0..=nlev {
                p_half[k * ncol + col] = T::from_f64(phc[k]);
                geom_half[k * ncol + col] = T::from_f64(ghc[k]);
            }
            inject_nonfinite_pattern(col, nlev, &mut u, ncol);
        }

        let batch = diagnose_eddy_diffusivity_batch_with_constants(
            &u, &v, &t, &q, &p_full, &geom_full, &cptgz, None, None, None, &p_half, &geom_half,
            &z0m, &kmfl, &khfl, &kqfl, &khvfl, None, &k_inv, &k_cbase, &k_ctop, &pbl_type, nlev,
            ncol, None, None, None,
        )
        .expect("eddy_diffusivity batch should succeed");

        for col in 0..ncol {
            let single = diagnose_eddy_diffusivity_batch_with_constants(
                &extract_col(&u, nlev, ncol, col),
                &extract_col(&v, nlev, ncol, col),
                &extract_col(&t, nlev, ncol, col),
                &extract_col(&q, nlev, ncol, col),
                &extract_col(&p_full, nlev, ncol, col),
                &extract_col(&geom_full, nlev, ncol, col),
                &extract_col(&cptgz, nlev, ncol, col),
                None,
                None,
                None,
                &extract_col(&p_half, nlev + 1, ncol, col),
                &extract_col(&geom_half, nlev + 1, ncol, col),
                &[z0m[col]],
                &[kmfl[col]],
                &[khfl[col]],
                &[kqfl[col]],
                &[khvfl[col]],
                None,
                &[k_inv[col]],
                &[k_cbase[col]],
                &[k_ctop[col]],
                &[pbl_type[col]],
                nlev,
                1,
                None,
                None,
                None,
            )
            .expect("eddy_diffusivity single col should succeed");

            assert_2d_col_parity(&batch.km, &single.km, nlev, ncol, col, "km");
            assert_2d_col_parity(&batch.kh, &single.kh, nlev, ncol, col, "kh");
            assert_2d_col_parity(&batch.cfm, &single.cfm, nlev, ncol, col, "cfm");
            assert_2d_col_parity(&batch.cfh, &single.cfh, nlev, ncol, col, "cfh");
            assert_eq!(batch.k_trop[col], single.k_trop[0], "k_trop col={col}");
        }

        // Sub-case exercising optional 3D inputs (`phr_lw`, `phr_sw`, `pri`) with
        // `pbl_type == 2` stratocumulus columns so radiative cooling enters `zdradflx`.
        let mut phr_lw = vec![T::from_f64(0.0); nlev * ncol];
        let mut phr_sw = vec![T::from_f64(0.0); nlev * ncol];
        let mut pri = vec![T::from_f64(0.0); nlev * ncol];
        let mut pbl_type_opt = pbl_type.clone();
        for col in 0..ncol {
            if ncol == 1 || col % 2 == 0 {
                pbl_type_opt[col] = 2;
            }
            for k in 0..nlev {
                let frac = k as f64 / nlev as f64;
                phr_lw[k * ncol + col] =
                    T::from_f64(-1.8e-4 * (0.5 + frac) - 1.5e-5 * (col % 5) as f64);
                phr_sw[k * ncol + col] =
                    T::from_f64(4.0e-5 * (1.0 - 0.5 * frac) + 5.0e-6 * (col % 3) as f64);
                pri[k * ncol + col] = T::from_f64(-0.15 + 0.6 * frac + 0.05 * (col % 7) as f64);
            }
        }

        let batch_opt = diagnose_eddy_diffusivity_batch_with_constants(
            &u,
            &v,
            &t,
            &q,
            &p_full,
            &geom_full,
            &cptgz,
            Some(&phr_lw),
            Some(&phr_sw),
            Some(&pri),
            &p_half,
            &geom_half,
            &z0m,
            &kmfl,
            &khfl,
            &kqfl,
            &khvfl,
            None,
            &k_inv,
            &k_cbase,
            &k_ctop,
            &pbl_type_opt,
            nlev,
            ncol,
            None,
            None,
            None,
        )
        .expect("eddy_diffusivity optional-3d batch should succeed");

        for col in 0..ncol {
            let lw_col = extract_col(&phr_lw, nlev, ncol, col);
            let sw_col = extract_col(&phr_sw, nlev, ncol, col);
            let pri_col = extract_col(&pri, nlev, ncol, col);
            let single_opt = diagnose_eddy_diffusivity_batch_with_constants(
                &extract_col(&u, nlev, ncol, col),
                &extract_col(&v, nlev, ncol, col),
                &extract_col(&t, nlev, ncol, col),
                &extract_col(&q, nlev, ncol, col),
                &extract_col(&p_full, nlev, ncol, col),
                &extract_col(&geom_full, nlev, ncol, col),
                &extract_col(&cptgz, nlev, ncol, col),
                Some(&lw_col),
                Some(&sw_col),
                Some(&pri_col),
                &extract_col(&p_half, nlev + 1, ncol, col),
                &extract_col(&geom_half, nlev + 1, ncol, col),
                &[z0m[col]],
                &[kmfl[col]],
                &[khfl[col]],
                &[kqfl[col]],
                &[khvfl[col]],
                None,
                &[k_inv[col]],
                &[k_cbase[col]],
                &[k_ctop[col]],
                &[pbl_type_opt[col]],
                nlev,
                1,
                None,
                None,
                None,
            )
            .expect("eddy_diffusivity optional-3d single col should succeed");

            assert_2d_col_parity(&batch_opt.km, &single_opt.km, nlev, ncol, col, "opt.km");
            assert_2d_col_parity(&batch_opt.kh, &single_opt.kh, nlev, ncol, col, "opt.kh");
            assert_2d_col_parity(&batch_opt.cfm, &single_opt.cfm, nlev, ncol, col, "opt.cfm");
            assert_2d_col_parity(&batch_opt.cfh, &single_opt.cfh, nlev, ncol, col, "opt.cfh");
            assert_eq!(
                batch_opt.k_trop[col], single_opt.k_trop[0],
                "opt.k_trop col={col}"
            );
        }
    }
}

#[test]
fn regression_eddy_diffusivity_micro_tile_parity_f64_and_f32() {
    check_eddy_diffusivity_parity::<f64>();
    check_eddy_diffusivity_parity::<f32>();
}

// =========================================================================
// 4. SSO Setup (diagnose_sso_setup_batch_with_constants)
// =========================================================================

fn check_sso_setup_parity<T: FullposFloat>() {
    let nlev = 24;
    for &ncol in TEST_NCOLS {
        let mut p_h = vec![T::from_f64(0.0); (nlev + 1) * ncol];
        let mut p = vec![T::from_f64(0.0); nlev * ncol];
        let mut u = vec![T::from_f64(0.0); nlev * ncol];
        let mut v = vec![T::from_f64(0.0); nlev * ncol];
        let mut t = vec![T::from_f64(0.0); nlev * ncol];
        let mut geom = vec![T::from_f64(0.0); nlev * ncol];
        let mut hstd = vec![T::from_f64(0.0); ncol];
        let mut theta = vec![T::from_f64(0.0); ncol];
        let mut gamma = vec![T::from_f64(0.0); ncol];

        for col in 0..ncol {
            let (pc, phc, tc, _, gc, _) = build_hydrostatic_column(nlev, col);
            hstd[col] = T::from_f64(if col % 5 == 0 {
                2.0
            } else {
                150.0 + 25.0 * (col % 6) as f64
            });
            theta[col] = T::from_f64(0.2 * (col % 8) as f64);
            gamma[col] = T::from_f64(0.3 + 0.1 * (col % 5) as f64);

            for k in 0..nlev {
                let frac = k as f64 / nlev as f64;
                p[k * ncol + col] = T::from_f64(pc[k]);
                t[k * ncol + col] = T::from_f64(tc[k]);
                geom[k * ncol + col] = T::from_f64(gc[k]);
                u[k * ncol + col] = T::from_f64(15.0 * (1.0 - 0.3 * frac) + 0.5 * (col % 5) as f64);
                v[k * ncol + col] = T::from_f64(4.0 * (0.5 - frac) + 0.3 * (col % 4) as f64);
            }
            for k in 0..=nlev {
                p_h[k * ncol + col] = T::from_f64(phc[k]);
            }
            inject_nonfinite_pattern(col, nlev, &mut v, ncol);
        }

        let batch = diagnose_sso_setup_batch_with_constants(
            &p_h, &p, &u, &v, &t, &geom, &hstd, &theta, &gamma, None, None, nlev, ncol, None, None,
        )
        .expect("sso_setup batch should succeed");

        for col in 0..ncol {
            let single = diagnose_sso_setup_batch_with_constants(
                &extract_col(&p_h, nlev + 1, ncol, col),
                &extract_col(&p, nlev, ncol, col),
                &extract_col(&u, nlev, ncol, col),
                &extract_col(&v, nlev, ncol, col),
                &extract_col(&t, nlev, ncol, col),
                &extract_col(&geom, nlev, ncol, col),
                &[hstd[col]],
                &[theta[col]],
                &[gamma[col]],
                None,
                None,
                nlev,
                1,
                None,
                None,
            )
            .expect("sso_setup single col should succeed");

            assert_2d_col_parity(&batch.ri, &single.ri, nlev + 1, ncol, col, "ri");
            assert_2d_col_parity(&batch.stab, &single.stab, nlev + 1, ncol, col, "stab");
            assert_2d_col_parity(&batch.rho, &single.rho, nlev + 1, ncol, col, "rho");
            assert_2d_col_parity(&batch.tau, &single.tau, nlev + 1, ncol, col, "tau");
            assert_2d_col_parity(&batch.vph, &single.vph, nlev + 1, ncol, col, "vph");
            assert_2d_col_parity(&batch.psi, &single.psi, nlev + 1, ncol, col, "psi");
            assert_2d_col_parity(&batch.zdep, &single.zdep, nlev, ncol, col, "zdep");
            assert_float_bits_eq(batch.ulow[col], single.ulow[0], "ulow");
            assert_float_bits_eq(batch.vlow[col], single.vlow[0], "vlow");
            assert_float_bits_eq(batch.nu[col], single.nu[0], "nu");
            assert_float_bits_eq(batch.d1[col], single.d1[0], "d1");
            assert_float_bits_eq(batch.d2[col], single.d2[0], "d2");
            assert_float_bits_eq(batch.dmod[col], single.dmod[0], "dmod");
            assert_float_bits_eq(batch.gamma_eff[col], single.gamma_eff[0], "gamma_eff");
            assert_eq!(batch.kcrit[col], single.kcrit[0], "kcrit col={col}");
            assert_eq!(batch.kkcrith[col], single.kkcrith[0], "kkcrith col={col}");
            assert_eq!(batch.kkenvh[col], single.kkenvh[0], "kkenvh col={col}");
            assert_eq!(batch.kknu[col], single.kknu[0], "kknu col={col}");
            assert_eq!(batch.kknu2[col], single.kknu2[0], "kknu2 col={col}");
        }
    }
}

#[test]
fn regression_sso_setup_micro_tile_parity_f64_and_f32() {
    check_sso_setup_parity::<f64>();
    check_sso_setup_parity::<f32>();
}

fn check_sso_drag_parity<T: FullposFloat>() {
    let nlev = 24;
    for &ncol in TEST_NCOLS {
        let mut p_h = vec![T::from_f64(0.0); (nlev + 1) * ncol];
        let mut p = vec![T::from_f64(0.0); nlev * ncol];
        let mut geom = vec![T::from_f64(0.0); nlev * ncol];
        let mut t = vec![T::from_f64(0.0); nlev * ncol];
        let mut u = vec![T::from_f64(0.0); nlev * ncol];
        let mut v = vec![T::from_f64(0.0); nlev * ncol];
        let mut hstd = vec![T::from_f64(0.0); ncol];
        let mut gamma = vec![T::from_f64(0.0); ncol];
        let mut theta = vec![T::from_f64(0.0); ncol];
        let mut sig = vec![T::from_f64(0.0); ncol];

        for col in 0..ncol {
            let (pc, phc, tc, _, gc, _) = build_hydrostatic_column(nlev, col);
            // Mix inactive (`hstd <= 50 m`) and active (`hstd > 50 m`) columns across subtiles.
            hstd[col] = T::from_f64(if col % 5 == 0 {
                25.0
            } else {
                160.0 + 30.0 * (col % 6) as f64
            });
            gamma[col] = T::from_f64(0.3 + 0.1 * (col % 5) as f64);
            theta[col] = T::from_f64(0.2 * (col % 8) as f64);
            sig[col] = T::from_f64(0.015 + 0.004 * (col % 5) as f64);

            for k in 0..nlev {
                let frac = k as f64 / nlev as f64;
                p[k * ncol + col] = T::from_f64(pc[k]);
                geom[k * ncol + col] = T::from_f64(gc[k]);
                t[k * ncol + col] = T::from_f64(tc[k]);
                u[k * ncol + col] = T::from_f64(15.0 * (1.0 - 0.3 * frac) + 0.5 * (col % 5) as f64);
                v[k * ncol + col] = T::from_f64(4.0 * (0.5 - frac) + 0.3 * (col % 4) as f64);
            }
            for k in 0..=nlev {
                p_h[k * ncol + col] = T::from_f64(phc[k]);
            }
            inject_nonfinite_pattern(col, nlev, &mut v, ncol);
        }

        let batch = diagnose_sso_drag_batch_with_constants(
            &p_h, &p, &geom, &t, &u, &v, &hstd, &gamma, &theta, &sig, None, nlev, ncol, None, None,
        )
        .expect("sso_drag batch should succeed");

        for col in 0..ncol {
            let single = diagnose_sso_drag_batch_with_constants(
                &extract_col(&p_h, nlev + 1, ncol, col),
                &extract_col(&p, nlev, ncol, col),
                &extract_col(&geom, nlev, ncol, col),
                &extract_col(&t, nlev, ncol, col),
                &extract_col(&u, nlev, ncol, col),
                &extract_col(&v, nlev, ncol, col),
                &[hstd[col]],
                &[gamma[col]],
                &[theta[col]],
                &[sig[col]],
                None,
                nlev,
                1,
                None,
                None,
            )
            .expect("sso_drag single col should succeed");

            assert_2d_col_parity(&batch.soteu, &single.soteu, nlev, ncol, col, "drag.soteu");
            assert_2d_col_parity(&batch.sotev, &single.sotev, nlev, ncol, col, "drag.sotev");
            assert_2d_col_parity(
                &batch.sobeta,
                &single.sobeta,
                nlev,
                ncol,
                col,
                "drag.sobeta",
            );
            assert_2d_col_parity(&batch.tau, &single.tau, nlev + 1, ncol, col, "drag.tau");
            assert_eq!(batch.kkenvh[col], single.kkenvh[0], "drag.kkenvh col={col}");
            assert_eq!(
                batch.kkcrith[col], single.kkcrith[0],
                "drag.kkcrith col={col}"
            );
            assert_eq!(batch.kcrit[col], single.kcrit[0], "drag.kcrit col={col}");
            assert_eq!(batch.ldgwd[col], single.ldgwd[0], "drag.ldgwd col={col}");
        }
    }
}

#[test]
fn regression_sso_drag_micro_tile_parity_f64_and_f32() {
    check_sso_drag_parity::<f64>();
    check_sso_drag_parity::<f32>();
}

// =========================================================================
// 5. Cloud Optics (ACRANEB & ACRANEB2)
// =========================================================================

fn check_cloud_optics_parity<T: FullposFloat>() {
    let nlev = 20;
    for &ncol in TEST_NCOLS {
        let mut pdelp = vec![T::from_f64(0.0); nlev * ncol];
        let mut pneb = vec![T::from_f64(0.0); nlev * ncol];
        let mut pqi = vec![T::from_f64(0.0); nlev * ncol];
        let mut pql = vec![T::from_f64(0.0); nlev * ncol];
        let mut pr = vec![T::from_f64(0.0); nlev * ncol];
        let mut paprsf = vec![T::from_f64(0.0); nlev * ncol];
        let mut pt = vec![T::from_f64(0.0); nlev * ncol];
        let mut pdeosa = vec![T::from_f64(0.0); (nlev + 1) * ncol];
        let mut daylight = vec![false; ncol];

        for col in 0..ncol {
            let (pc, phc, tc, _, _, _) = build_hydrostatic_column(nlev, col);
            daylight[col] = col % 3 != 0;
            for k in 0..nlev {
                pdelp[k * ncol + col] = T::from_f64(phc[k + 1] - phc[k]);
                pneb[k * ncol + col] = T::from_f64(if (k + col) % 3 == 0 { 0.45 } else { 0.0 });
                pqi[k * ncol + col] = T::from_f64(if k < nlev / 2 { 1.5e-5 } else { 0.0 });
                pql[k * ncol + col] = T::from_f64(if k >= nlev / 2 { 8.0e-5 } else { 0.0 });
                pr[k * ncol + col] = T::from_f64(287.0597);
                paprsf[k * ncol + col] = T::from_f64(pc[k]);
                pt[k * ncol + col] = T::from_f64(tc[k]);
            }
            for k in 0..=nlev {
                pdeosa[k * ncol + col] = T::from_f64(0.05 * k as f64 + 0.01 * (col % 4) as f64);
            }
            inject_nonfinite_pattern(col, nlev, &mut pql, ncol);
        }

        let batch1 = diagnose_ac_cloud_model_batch_with_constants(
            &pdelp, &pneb, &pqi, &pql, &pr, &paprsf, &pt, 1.0e-12, nlev, ncol, None, None,
        )
        .expect("ac_cloud_model batch should succeed");

        let batch2 = diagnose_ac_cloud_model2_batch_with_constants(
            &pdelp,
            &pneb,
            &pqi,
            &pql,
            &pr,
            &paprsf,
            &pt,
            &pdeosa,
            Some(&daylight),
            nlev,
            ncol,
            None,
            None,
        )
        .expect("ac_cloud_model2 batch should succeed");

        for col in 0..ncol {
            let single1 = diagnose_ac_cloud_model_batch_with_constants(
                &extract_col(&pdelp, nlev, ncol, col),
                &extract_col(&pneb, nlev, ncol, col),
                &extract_col(&pqi, nlev, ncol, col),
                &extract_col(&pql, nlev, ncol, col),
                &extract_col(&pr, nlev, ncol, col),
                &extract_col(&paprsf, nlev, ncol, col),
                &extract_col(&pt, nlev, ncol, col),
                1.0e-12,
                nlev,
                1,
                None,
                None,
            )
            .expect("ac_cloud_model single col should succeed");

            assert_2d_col_parity(&batch1.bsfsi, &single1.bsfsi, nlev, ncol, col, "m1.bsfsi");
            assert_2d_col_parity(&batch1.bsfsl, &single1.bsfsl, nlev, ncol, col, "m1.bsfsl");
            assert_2d_col_parity(&batch1.bsfti, &single1.bsfti, nlev, ncol, col, "m1.bsfti");
            assert_2d_col_parity(&batch1.bsftl, &single1.bsftl, nlev, ncol, col, "m1.bsftl");
            assert_2d_col_parity(&batch1.eoasi, &single1.eoasi, nlev, ncol, col, "m1.eoasi");
            assert_2d_col_parity(&batch1.eoasl, &single1.eoasl, nlev, ncol, col, "m1.eoasl");
            assert_2d_col_parity(&batch1.eoati, &single1.eoati, nlev, ncol, col, "m1.eoati");
            assert_2d_col_parity(&batch1.eoatl, &single1.eoatl, nlev, ncol, col, "m1.eoatl");
            assert_2d_col_parity(&batch1.eodsi, &single1.eodsi, nlev, ncol, col, "m1.eodsi");
            assert_2d_col_parity(&batch1.eodsl, &single1.eodsl, nlev, ncol, col, "m1.eodsl");
            assert_2d_col_parity(&batch1.eodti, &single1.eodti, nlev, ncol, col, "m1.eodti");
            assert_2d_col_parity(&batch1.eodtl, &single1.eodtl, nlev, ncol, col, "m1.eodtl");
            assert_2d_col_parity(&batch1.usai, &single1.usai, nlev, ncol, col, "m1.usai");
            assert_2d_col_parity(&batch1.usal, &single1.usal, nlev, ncol, col, "m1.usal");
            assert_2d_col_parity(&batch1.usbi, &single1.usbi, nlev, ncol, col, "m1.usbi");
            assert_2d_col_parity(&batch1.usbl, &single1.usbl, nlev, ncol, col, "m1.usbl");

            let single2 = diagnose_ac_cloud_model2_batch_with_constants(
                &extract_col(&pdelp, nlev, ncol, col),
                &extract_col(&pneb, nlev, ncol, col),
                &extract_col(&pqi, nlev, ncol, col),
                &extract_col(&pql, nlev, ncol, col),
                &extract_col(&pr, nlev, ncol, col),
                &extract_col(&paprsf, nlev, ncol, col),
                &extract_col(&pt, nlev, ncol, col),
                &extract_col(&pdeosa, nlev + 1, ncol, col),
                Some(&[daylight[col]]),
                nlev,
                1,
                None,
                None,
            )
            .expect("ac_cloud_model2 single col should succeed");

            assert_2d_col_parity(&batch2.bsfsi, &single2.bsfsi, nlev, ncol, col, "m2.bsfsi");
            assert_2d_col_parity(&batch2.bsfsl, &single2.bsfsl, nlev, ncol, col, "m2.bsfsl");
            assert_2d_col_parity(&batch2.bsfti, &single2.bsfti, nlev, ncol, col, "m2.bsfti");
            assert_2d_col_parity(&batch2.bsftl, &single2.bsftl, nlev, ncol, col, "m2.bsftl");
            assert_2d_col_parity(&batch2.eoasi, &single2.eoasi, nlev, ncol, col, "m2.eoasi");
            assert_2d_col_parity(&batch2.eoasl, &single2.eoasl, nlev, ncol, col, "m2.eoasl");
            assert_2d_col_parity(&batch2.eoati, &single2.eoati, nlev, ncol, col, "m2.eoati");
            assert_2d_col_parity(&batch2.eoatl, &single2.eoatl, nlev, ncol, col, "m2.eoatl");
            assert_2d_col_parity(&batch2.eodsi, &single2.eodsi, nlev, ncol, col, "m2.eodsi");
            assert_2d_col_parity(&batch2.eodsl, &single2.eodsl, nlev, ncol, col, "m2.eodsl");
            assert_2d_col_parity(&batch2.eodti, &single2.eodti, nlev, ncol, col, "m2.eodti");
            assert_2d_col_parity(&batch2.eodtl, &single2.eodtl, nlev, ncol, col, "m2.eodtl");
            assert_2d_col_parity(
                &batch2.eos_i_dir,
                &single2.eos_i_dir,
                nlev,
                ncol,
                col,
                "m2.eos_i_dir",
            );
            assert_2d_col_parity(
                &batch2.eos_l_dir,
                &single2.eos_l_dir,
                nlev,
                ncol,
                col,
                "m2.eos_l_dir",
            );
            assert_2d_col_parity(&batch2.usai, &single2.usai, nlev, ncol, col, "m2.usai");
            assert_2d_col_parity(&batch2.usal, &single2.usal, nlev, ncol, col, "m2.usal");
            assert_2d_col_parity(&batch2.usbi, &single2.usbi, nlev, ncol, col, "m2.usbi");
            assert_2d_col_parity(&batch2.usbl, &single2.usbl, nlev, ncol, col, "m2.usbl");
        }
    }
}

#[test]
fn regression_cloud_optics_micro_tile_parity_f64_and_f32() {
    check_cloud_optics_parity::<f64>();
    check_cloud_optics_parity::<f32>();
}
