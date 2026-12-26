//! Unit tests for ECMWF OpenIFS CY49R1 gravity-wave constants, level setup,
//! and subgrid-scale orographic (SSO) GWD kernels.

use fullpos_core::precision::PAR_WORK_THRESHOLD;
use fullpos_core::{FullposError, ThermodynamicConstants};

use super::orographic::{
    diagnose_sso_drag_batch, diagnose_sso_drag_batch_with_constants, diagnose_sso_profile_batch,
    diagnose_sso_profile_batch_with_constants, diagnose_sso_setup_batch,
};
use super::{
    compute_gwd_levels_from_pressure, resolve_custom_gravity_wave, use_default_gravity_wave,
    GravityWaveConfig, GravityWaveConstSource, GravityWaveConstants, GwdLevels,
};

fn build_synthetic_profile(
    nlev: usize,
    u_base: f64,
    u_shear: f64,
    v_base: f64,
    reverse_aloft: bool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    // Top-down hybrid-like profile from 1 Pa (~80 km) to 101_325 Pa (surface),
    // concentrating resolution in the lower troposphere (~200 m near surface).
    let mut p_h = vec![0.0; nlev + 1];
    let p_sfc = 101_325.0_f64;
    for k in 1..=nlev {
        let eta = k as f64 / nlev as f64;
        let sigma = 0.00001 * eta + 0.05 * eta.powi(2) + 0.94999 * eta.powi(4);
        p_h[k] = p_sfc * sigma;
    }
    let mut p = vec![0.0; nlev];
    let mut t = vec![0.0; nlev];
    let mut u = vec![0.0; nlev];
    let mut v = vec![0.0; nlev];
    let mut geom = vec![0.0; nlev];

    let rd = fullpos_core::constants::RD;
    for k in 0..nlev {
        p[k] = 0.5 * (p_h[k] + p_h[k + 1]);
        let sigma = p[k] / p_sfc;
        t[k] = 216.65 + 71.5 * sigma.powf(0.35);
        let alt_frac = 1.0 - sigma;
        let mut uk = u_base + u_shear * alt_frac;
        if reverse_aloft && k < nlev / 2 {
            uk = -12.0;
        }
        u[k] = uk;
        v[k] = v_base + 2.0 * alt_frac;
    }

    // Hydrostatic geopotential integrated bottom-up from surface (geom_sfc = 0).
    let mut phi_bot = 0.0_f64;
    for k in (0..nlev).rev() {
        let p_bot = p_h[k + 1];
        let p_up = p_h[k].max(0.5 * p[0]);
        let dphi_half = rd * t[k] * (p_bot / p[k]).ln();
        geom[k] = phi_bot + dphi_half;
        phi_bot += rd * t[k] * (p_bot / p_up).ln();
    }
    (p_h, p, geom, t, u, v)
}

fn stack_columns(
    cols: &[(&[f64], &[f64], &[f64], &[f64], &[f64], &[f64])],
    nlev: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let ncol = cols.len();
    let mut p_h = vec![0.0; (nlev + 1) * ncol];
    let mut p = vec![0.0; nlev * ncol];
    let mut geom = vec![0.0; nlev * ncol];
    let mut t = vec![0.0; nlev * ncol];
    let mut u = vec![0.0; nlev * ncol];
    let mut v = vec![0.0; nlev * ncol];
    for (j, col) in cols.iter().enumerate() {
        for k in 0..=nlev {
            p_h[k * ncol + j] = col.0[k];
        }
        for k in 0..nlev {
            let idx = k * ncol + j;
            p[idx] = col.1[k];
            geom[idx] = col.2[k];
            t[idx] = col.3[k];
            u[idx] = col.4[k];
            v[idx] = col.5[k];
        }
    }
    (p_h, p, geom, t, u, v)
}

#[test]
fn config_and_constants_defaults_and_validation() {
    let cfg = GravityWaveConfig::default();
    assert!(cfg.include_non_orographic);
    assert_eq!(cfg.critical_froude, 0.40);
    let from_cfg = cfg.to_gwd_constants();
    assert_eq!(from_cfg.gfrcrit, 0.40);
    assert!(from_cfg.is_default());

    let def = GravityWaveConstants::default();
    assert!(def.is_default());
    assert!(def.validate().is_ok());
    assert!(use_default_gravity_wave(None));
    assert!(use_default_gravity_wave(Some(&def)));
    assert_eq!(def.gkdrag, 0.15);
    assert_eq!(def.gkwake, 3.0);
    assert_eq!(def.grcrit, 0.25);
    assert_eq!(def.gfrcrit, 0.40);
    assert_eq!(def.gvsec, 0.10);
    assert_eq!(def.gssec, 1.0e-12);
    assert_eq!(def.gtsec, 1.0e-7);
    assert_eq!(def.grfplm, 9.9);
    assert!((def.gtenlim - 80.0 / 3600.0).abs() < 1.0e-15);
    assert_eq!(def.gfluxlaun, 3.75e-3);
    assert_eq!(def.gmstar_l1, 2000.0);
    assert_eq!(def.nslope, 1);
    assert_eq!(def.gptwo, 2.0);
    assert!(def.lozpr);
    assert_eq!(def.ngauss, 2);
    assert_eq!(def.ggaussa, 20.0);
    assert_eq!(def.ggaussb1, -0.25);
    assert_eq!(def.gcoeff, 2000.0);
    assert_eq!(def.zlaunchp1, 45_000.0);
    assert_eq!(def.zlaunchp2, 70_000.0);
    assert_eq!(def.zlaunchp3, 20_000.0);
    assert_eq!(def.nlaunchlev, 1);
    assert_eq!(def.rplrg, 1.0);

    // Multi-level launch scaling (SUGWWMS nlaunchlev > 1, nslope = 1 & 2)
    let mut multi = GravityWaveConstants {
        nlaunchlev: 3,
        gfluxlaun2: 2.0e-3,
        gfluxlaun3: 1.5e-3,
        lphylin: true,
        rlpdrag: 0.0,
        ..GravityWaveConstants::default()
    };
    let res1 = resolve_custom_gravity_wave(Some(&multi)).unwrap();
    assert_eq!(res1.zkdrag(), 0.0);
    assert!((res1.gmstar_l_at(1) - 2000.0 * (45_000.0 / 70_000.0_f64).powf(0.25)).abs() < 1.0e-12);
    assert!((res1.gfluxlaun_at(2) - 1.5e-3 * (20_000.0 / 45_000.0_f64).powf(0.5)).abs() < 1.0e-12);

    multi.nslope = 2;
    let res2 = resolve_custom_gravity_wave(Some(&multi)).unwrap();
    assert!(res2.gmstar_l_at(1) > 0.0 && res2.gfluxlaun_at(1) > 0.0);

    // Invalid constant rejections
    assert!(GravityWaveConstants {
        gkdrag: -0.1,
        ..def
    }
    .validate()
    .is_err());
    assert!(GravityWaveConstants { grcrit: 0.0, ..def }
        .validate()
        .is_err());
    assert!(GravityWaveConstants {
        gfrcrit: f64::NAN,
        ..def
    }
    .validate()
    .is_err());
    assert!(GravityWaveConstants {
        ggaussb1: f64::INFINITY,
        ..def
    }
    .validate()
    .is_err());
    assert!(GravityWaveConstants { gptwo: 4.0, ..def }
        .validate()
        .is_err());
    assert!(GravityWaveConstants { nslope: 3, ..def }
        .validate()
        .is_err());
    assert!(GravityWaveConstants { ngauss: 5, ..def }
        .validate()
        .is_err());
    assert!(GravityWaveConstants {
        nlaunchlev: 0,
        ..def
    }
    .validate()
    .is_err());
}

#[test]
fn compute_gwd_levels_matches_sugwd_and_sugwwms() {
    let nlev = 30;
    let (p_h, p, _, _, _, _) = build_synthetic_profile(nlev, 10.0, 5.0, 0.0, false);

    // Hybrid coefficients matching p_h at 101_325 Pa: pure-sigma pvah=0, pvbh=p_h/101_325
    let pvah = vec![0.0; nlev + 1];
    let pvbh: Vec<f64> = p_h.iter().map(|&ph| ph / 101_325.0).collect();

    let lvl_hybrid = compute_gwd_levels_from_pressure(&p, Some(&pvah), Some(&pvbh), None).unwrap();
    assert!(lvl_hybrid.nktopg < nlev && lvl_hybrid.nktopg > nlev - 5);
    assert!(lvl_hybrid.ngwdtop < nlev / 3);
    assert!(lvl_hybrid.ngwdlim > lvl_hybrid.ngwdtop && lvl_hybrid.ngwdlim < nlev);
    assert_eq!(lvl_hybrid.nlaunch, lvl_hybrid.nlaunchl[0]);
    assert!(lvl_hybrid.nlaunchl[1] > lvl_hybrid.nlaunchl[0]); // 700 hPa lower than 450 hPa
    assert!(lvl_hybrid.nlaunchl[2] < lvl_hybrid.nlaunchl[0]); // 200 hPa higher than 450 hPa

    // Fallback without pvah/pvbh
    let lvl_plain = compute_gwd_levels_from_pressure(&p, None, None, None).unwrap();
    assert_eq!(lvl_plain.ngwdlim, lvl_hybrid.ngwdlim);
    assert_eq!(lvl_plain.nlaunchl, lvl_hybrid.nlaunchl);

    // Low-res threshold (nlev <= 19 -> 1000 Pa vs > 19 -> 5000 Pa)
    let (ph12, p12, _, _, _, _) = build_synthetic_profile(12, 10.0, 0.0, 0.0, false);
    let _ = ph12;
    let lvl12 = compute_gwd_levels_from_pressure(&p12, None, None, None).unwrap();
    assert!(p12[lvl12.ngwdlim] >= 1000.0);
    assert!(lvl12.ngwdlim == 0 || p12[lvl12.ngwdlim - 1] < 1000.0);

    // Error cases
    assert!(compute_gwd_levels_from_pressure(&[], None, None, None).is_err());
    assert!(compute_gwd_levels_from_pressure(&[-1.0, 500.0], None, None, None).is_err());
    assert!(compute_gwd_levels_from_pressure(&p, Some(&pvah), None, None).is_err());
    assert!(compute_gwd_levels_from_pressure(&p, Some(&pvah[..5]), Some(&pvbh), None).is_err());
}

#[test]
fn sso_setup_and_profile_cover_blocking_critical_and_flat_regimes() {
    let nlev = 30;
    // Col 0: tall steep mountain with weak wind -> strong low-level blocking (Fr < 0.40)
    let col_block = build_synthetic_profile(nlev, 4.0, 12.0, 1.5, false);
    // Col 1: wind reversal aloft -> triggers critical level
    let col_crit = build_synthetic_profile(nlev, 8.0, -25.0, 0.5, true);
    // Col 2: flat/ocean (hstd = 20 m <= 50 m) -> inactive
    let col_flat = build_synthetic_profile(nlev, 12.0, 10.0, 2.0, false);

    let (p_h, p, geom, t, u, v) = stack_columns(
        &[
            (
                &col_block.0,
                &col_block.1,
                &col_block.2,
                &col_block.3,
                &col_block.4,
                &col_block.5,
            ),
            (
                &col_crit.0,
                &col_crit.1,
                &col_crit.2,
                &col_crit.3,
                &col_crit.4,
                &col_crit.5,
            ),
            (
                &col_flat.0,
                &col_flat.1,
                &col_flat.2,
                &col_flat.3,
                &col_flat.4,
                &col_flat.5,
            ),
        ],
        nlev,
    );
    let ncol = 3;
    let hstd = [600.0, 250.0, 20.0];
    let theta = [0.4, -0.3, 0.0];
    let gamma = [0.35, 0.0, 0.5]; // Col 1 tests gtsec clamp on gamma == 0.0
    let sig = [0.04, 0.02, 0.001];

    let setup = diagnose_sso_setup_batch(
        &p_h, &p, &u, &v, &t, &geom, &hstd, &theta, &gamma, None, None, nlev, ncol, None,
    )
    .unwrap();

    // Col 0 blocking
    assert!((setup.kkenvh[0] as usize) < nlev - 1);
    assert!(setup.nu[0] > 0.40);
    assert!(setup.stab[nlev * ncol] > 0.0);
    assert!(setup.rho[nlev * ncol] > 0.5);
    assert!(setup.zdep[(nlev - 1) * ncol] > 0.0);

    // Col 1 gamma clamp and critical level
    assert_eq!(setup.gamma_eff[1], 1.0e-7);
    assert!(setup.kcrit[1] > 0);

    // Col 2 inactive (kknu still clamped to nktopg per gwsetup.F90:702)
    let expected_nktopg2 = compute_gwd_levels_from_pressure(&col_flat.1, None, None, None)
        .unwrap()
        .nktopg;
    assert_eq!(setup.kkenvh[2] as usize, nlev - 1);
    assert_eq!(setup.kknu[2] as usize, expected_nktopg2);
    assert_eq!(setup.kknu2[2] as usize, nlev - 1);
    assert_eq!(setup.kcrit[2], 0);
    assert_eq!(setup.ulow[2], 0.0);
    assert_eq!(setup.nu[2], 0.0);
    assert_eq!(setup.ri[nlev * ncol + 2], 9999.0);

    // Run GWPROFIL standalone from setup outputs + surface stress
    let mut tau_init = vec![0.0; (nlev + 1) * ncol];
    tau_init[nlev * ncol] = 0.8;
    tau_init[nlev * ncol + 1] = 0.3;
    tau_init[nlev * ncol + 2] = 0.9; // Inactive col 2 should remain untouched!

    let prof = diagnose_sso_profile_batch(
        &p_h,
        &setup.rho,
        &setup.stab,
        &setup.vph,
        &setup.ri,
        &tau_init,
        &setup.dmod,
        &sig,
        &hstd,
        &setup.kkcrith,
        &setup.kcrit,
        &setup.kkenvh,
        &setup.kknu,
        &setup.kknu2,
        None,
        nlev,
        ncol,
    )
    .unwrap();

    // Stress is monotonically non-increasing upward above kkenvh, and untouched on col 2
    for k in 1..nlev {
        assert!(prof.tau[k * ncol] <= prof.tau[(k + 1) * ncol] + 1.0e-12);
    }
    assert_eq!(prof.tau[0], 0.0);
    assert_eq!(prof.tau[nlev * ncol + 2], 0.9);
    // Below critical level k <= kcrit on col 1, tau must be zero
    let kc1 = setup.kcrit[1] as usize;
    assert_eq!(prof.tau[kc1 * ncol + 1], 0.0);

    // Out-of-bounds index rejection
    let mut bad_idx = setup.kkcrith.clone();
    bad_idx[0] = nlev as u32;
    assert!(diagnose_sso_profile_batch(
        &p_h,
        &setup.rho,
        &setup.stab,
        &setup.vph,
        &setup.ri,
        &tau_init,
        &setup.dmod,
        &sig,
        &hstd,
        &bad_idx,
        &setup.kcrit,
        &setup.kkenvh,
        &setup.kknu,
        &setup.kknu2,
        None,
        nlev,
        ncol,
    )
    .is_err());
}

#[test]
fn sso_drag_end_to_end_lphylin_and_f32_parity() {
    let nlev = 36;
    let c0 = build_synthetic_profile(nlev, 5.0, 22.0, 2.0, false);
    let c1 = build_synthetic_profile(nlev, 10.0, 5.0, 0.0, false);
    let (p_h, p, geom, t, u, v) = stack_columns(
        &[
            (&c0.0, &c0.1, &c0.2, &c0.3, &c0.4, &c0.5),
            (&c1.0, &c1.1, &c1.2, &c1.3, &c1.4, &c1.5),
        ],
        nlev,
    );
    let ncol = 2;
    let hstd = [550.0, 15.0];
    let gamma = [0.4, 0.5];
    let theta = [0.25, 0.0];
    let sig = [0.035, 0.002];

    let pvah = vec![0.0; nlev + 1];
    let pvbh: Vec<f64> = c0.0.iter().map(|&ph| ph / 101_325.0).collect();
    let levels = compute_gwd_levels_from_pressure(&c0.1, Some(&pvah), Some(&pvbh), None).unwrap();

    let drag = diagnose_sso_drag_batch(
        &p_h,
        &p,
        &geom,
        &t,
        &u,
        &v,
        &hstd,
        &gamma,
        &theta,
        &sig,
        Some(levels),
        nlev,
        ncol,
        None,
    )
    .unwrap();

    assert!(drag.ldgwd[0]);
    assert!(!drag.ldgwd[1]);
    let kenv0 = drag.kkenvh[0] as usize;
    assert!(kenv0 < nlev - 1);

    // Blocked layer: sobeta > 0, explicit tendencies zero
    for k in kenv0..nlev {
        let idx = k * ncol;
        assert!(drag.sobeta[idx] > 0.0, "expected blocking at k={k}");
        assert_eq!(drag.soteu[idx], 0.0);
        assert_eq!(drag.sotev[idx], 0.0);
    }
    // Propagating layer: sobeta == 0, non-zero drag where tau diverges, clamped by gtenlim
    let gtenlim = GravityWaveConstants::default().gtenlim;
    let mut any_explicit = false;
    for k in 0..kenv0 {
        let idx = k * ncol;
        assert_eq!(drag.sobeta[idx], 0.0);
        if drag.soteu[idx].abs() > 0.0 || drag.sotev[idx].abs() > 0.0 {
            any_explicit = true;
        }
        if k < levels.ngwdlim {
            assert!(drag.soteu[idx].abs() <= gtenlim + 1.0e-15);
            assert!(drag.sotev[idx].abs() <= gtenlim + 1.0e-15);
        }
    }
    assert!(any_explicit);

    // Flat column identically zero
    for k in 0..nlev {
        let idx = k * ncol + 1;
        assert_eq!(drag.soteu[idx], 0.0);
        assert_eq!(drag.sotev[idx], 0.0);
        assert_eq!(drag.sobeta[idx], 0.0);
    }

    // LPHYLIN = true with RLPDRAG = 0.0 disables wave stress but retains low-level blocking!
    let lin_gwd = GravityWaveConstants {
        lphylin: true,
        rlpdrag: 0.0,
        ..GravityWaveConstants::default()
    };
    let drag_lin = diagnose_sso_drag_batch_with_constants(
        &p_h,
        &p,
        &geom,
        &t,
        &u,
        &v,
        &hstd,
        &gamma,
        &theta,
        &sig,
        Some(levels),
        nlev,
        ncol,
        None,
        Some(&lin_gwd),
    )
    .unwrap();
    for k in 0..nlev {
        assert_eq!(drag_lin.soteu[k * ncol], 0.0);
        assert_eq!(drag_lin.sotev[k * ncol], 0.0);
    }
    assert!((drag_lin.sobeta[(nlev - 1) * ncol] - drag.sobeta[(nlev - 1) * ncol]).abs() < 1.0e-15);

    // f32 parity check
    let to_f32 = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<f32>>();
    let drag_f32 = diagnose_sso_drag_batch(
        &to_f32(&p_h),
        &to_f32(&p),
        &to_f32(&geom),
        &to_f32(&t),
        &to_f32(&u),
        &to_f32(&v),
        &to_f32(&hstd),
        &to_f32(&gamma),
        &to_f32(&theta),
        &to_f32(&sig),
        Some(levels),
        nlev,
        ncol,
        None,
    )
    .unwrap();
    for k in 0..nlev {
        let idx = k * ncol;
        assert!(
            ((drag_f32.soteu[idx] as f64) - drag.soteu[idx]).abs() < 1.0e-4,
            "soteu f32 mismatch at k={k}"
        );
        assert!(
            ((drag_f32.sobeta[idx] as f64) - drag.sobeta[idx]).abs() < 1.0e-4,
            "sobeta f32 mismatch at k={k}"
        );
    }

    // Custom ThermodynamicConstants sensitivity
    let custom_tc = ThermodynamicConstants::from_overrides(
        None,
        None,
        None,
        Some(12.0),
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    let drag_cust = diagnose_sso_drag_batch_with_constants(
        &p_h,
        &p,
        &geom,
        &t,
        &u,
        &v,
        &hstd,
        &gamma,
        &theta,
        &sig,
        Some(levels),
        nlev,
        ncol,
        Some(&custom_tc),
        None,
    )
    .unwrap();
    assert_ne!(drag_cust.tau[nlev * ncol], drag.tau[nlev * ncol]);
}

#[test]
fn sso_handles_empty_parallel_nan_isolation_and_dim_errors() {
    let nlev = 12;
    let c0 = build_synthetic_profile(nlev, 5.0, 10.0, 1.0, false);

    // Empty ncol = 0
    let empty = diagnose_sso_drag_batch::<f64>(
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        None,
        nlev,
        0,
        None,
    )
    .unwrap();
    assert!(empty.soteu.is_empty() && empty.ldgwd.is_empty());

    // NaN isolation between column 0 (poisoned) and column 1 (valid)
    let (mut p_h, p, geom, t, u, v) = stack_columns(
        &[
            (&c0.0, &c0.1, &c0.2, &c0.3, &c0.4, &c0.5),
            (&c0.0, &c0.1, &c0.2, &c0.3, &c0.4, &c0.5),
        ],
        nlev,
    );
    p_h[2 * 2] = f64::NAN;
    let hstd = [500.0, 500.0];
    let gamma = [0.3, 0.3];
    let theta = [0.2, 0.2];
    let sig = [0.03, 0.03];
    let nan_out = diagnose_sso_drag_batch(
        &p_h, &p, &geom, &t, &u, &v, &hstd, &gamma, &theta, &sig, None, nlev, 2, None,
    )
    .unwrap();
    assert!(!nan_out.ldgwd[0] && nan_out.ldgwd[1]);
    assert!(nan_out.soteu[0].is_nan() && nan_out.sobeta[0].is_nan());
    assert!(nan_out.sobeta[(nlev - 1) * 2 + 1].is_finite());

    // Parallel Rayon execution path (>= PAR_WORK_THRESHOLD)
    let big_ncol = PAR_WORK_THRESHOLD + 64;
    let mut big_ph = vec![0.0; (nlev + 1) * big_ncol];
    let mut big_p = vec![0.0; nlev * big_ncol];
    let mut big_geom = vec![0.0; nlev * big_ncol];
    let mut big_t = vec![0.0; nlev * big_ncol];
    let mut big_u = vec![0.0; nlev * big_ncol];
    let mut big_v = vec![0.0; nlev * big_ncol];
    for j in 0..big_ncol {
        for k in 0..=nlev {
            big_ph[k * big_ncol + j] = c0.0[k];
        }
        for k in 0..nlev {
            let idx = k * big_ncol + j;
            big_p[idx] = c0.1[k];
            big_geom[idx] = c0.2[k];
            big_t[idx] = c0.3[k];
            big_u[idx] = c0.4[k];
            big_v[idx] = c0.5[k];
        }
    }
    let big_hstd = vec![450.0; big_ncol];
    let big_gamma = vec![0.35; big_ncol];
    let big_theta = vec![0.15; big_ncol];
    let big_sig = vec![0.025; big_ncol];
    let big_out = diagnose_sso_drag_batch(
        &big_ph, &big_p, &big_geom, &big_t, &big_u, &big_v, &big_hstd, &big_gamma, &big_theta,
        &big_sig, None, nlev, big_ncol, None,
    )
    .unwrap();
    assert!(big_out.ldgwd.iter().all(|&x| x));
    assert_eq!(big_out.sobeta[big_ncol - 1], big_out.sobeta[0]);

    // Dimension / nlev errors
    assert!(diagnose_sso_drag_batch(
        &c0.0[..2],
        &c0.1,
        &c0.2,
        &c0.3,
        &c0.4,
        &c0.5,
        &[100.0],
        &[0.5],
        &[0.0],
        &[0.01],
        None,
        2,
        1,
        None,
    )
    .is_err());
    assert!(diagnose_sso_setup_batch(
        &c0.0[..3],
        &c0.1,
        &c0.2,
        &c0.3,
        &c0.4,
        &c0.5,
        &[100.0],
        &[0.0],
        &[0.5],
        None,
        None,
        nlev,
        1,
        None,
    )
    .is_err());
    assert!(diagnose_sso_profile_batch_with_constants(
        &c0.0,
        &c0.0,
        &c0.0,
        &c0.0,
        &c0.0,
        &c0.0,
        &[1.0],
        &[0.02],
        &[200.0],
        &[0],
        &[0],
        &[0],
        &[0],
        &[0],
        None,
        nlev,
        1,
        Some(&GravityWaveConstants {
            grcrit: -1.0,
            ..GravityWaveConstants::default()
        }),
    )
    .is_err());
    assert!(diagnose_sso_profile_batch_with_constants::<f64>(
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        &[],
        None,
        nlev,
        0,
        Some(&GravityWaveConstants {
            sso_active_hstd_min_m: -1.0,
            ..GravityWaveConstants::default()
        }),
    )
    .is_err());
}

#[test]
#[rustfmt::skip]
fn sso_matches_cy49r1_levels22_golden_snapshot() {
    let pvah = [
        0.0, 4.0, 9.0, 20.0, 45.0, 100.0, 250.0, 600.0, 1400.0, 3000.0, 6000.0,
        9105.926100772065, 11824.35823311099, 14002.256447633976, 14806.764196445172,
        13995.068296572732, 11763.506766882012, 8925.229738684764, 6024.1442041688715,
        3434.984659565409, 1624.8866130720708, 571.6995590695151, 0.0,
    ];
    let pvbh = [
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.018693056000275703, 0.060948845466459504, 0.13814698793354083, 0.24863790578391146,
        0.38494874614781416, 0.5352725707684973, 0.6718457464723931, 0.7893003286043043,
        0.883937975232515, 0.9462138010059504, 0.9812810307518429, 1.0,
    ];
    let p_ref = [
        2.0, 6.5, 14.5, 32.5, 72.5, 175.0, 425.0, 1000.0, 2200.0, 4500.0, 8500.0, 14500.0,
        23000.0, 34000.0, 46500.0, 59500.0, 71500.0, 81500.0, 89500.0, 95250.0, 98750.0,
        100662.5,
    ];
    let levels = compute_gwd_levels_from_pressure(&p_ref, Some(&pvah), Some(&pvbh), None).unwrap();
    assert_eq!((levels.nktopg, levels.ngwdtop, levels.ngwdlim, levels.nlaunch), (19, 1, 10, 14));
    assert_eq!(levels.nlaunchl, [14, 16, 12]);

    // Column 1 ("aloft_wave_breaking") from CY49R1 gfortran golden reference
    let nlev = 22;
    let p_h = [
        0.0, 4.0, 9.0, 20.0, 45.0, 100.0, 250.0, 600.0, 1400.0, 3000.0, 6000.0,
        10965.885172799497, 17888.76835702371, 27747.88174702129, 39546.23582194436,
        52297.46853828024, 65023.12755834749, 75773.88151268788, 84559.52690029715,
        91386.81319520065, 95773.15981316414, 98209.16211887788, 99500.0,
    ];
    let p = [
        2.0, 6.5, 14.5, 32.5, 72.5, 175.0, 425.0, 1000.0, 2200.0, 4500.0,
        8482.94258639975, 14427.326764911602, 22818.325052022497, 33647.058784482826,
        45921.8521801123, 58660.29804831387, 70398.50453551768, 80166.70420649252,
        87973.17004774889, 93579.9865041824, 96991.16096602101, 98854.58105943893,
    ];
    let geom = [
        818101.0142373326, 676359.5038392881, 623477.7288193988, 567100.844093159,
        506836.88259812683, 441163.58301748225, 375428.8266423046, 316831.8746742631,
        264800.1401337277, 218568.11055042304, 177269.9400755696, 142016.47310391656,
        111185.43098155405, 83931.05376410074, 61309.70322869728, 42678.84392613584,
        28286.883806645634, 17821.495442616826, 10222.48417287908, 5110.047409699711,
        2130.7852032780165, 543.861789585118,
    ];
    let t = [
        218.61200035790782, 223.33249562277956, 234.60066475272382, 253.36109929272345,
        268.5164456090733, 265.3590855064052, 245.40068711765124, 228.27345909110807,
        221.87456983101347, 220.74381457744354, 222.26759964031896, 225.17489313289624,
        235.18506589061005, 241.04308006617867, 254.54905740997086, 265.18397378725615,
        273.10972500483564, 278.75703675316373, 282.7965183636807, 285.4827209319937,
        287.03950631620387, 287.8670249791354,
    ];
    let u = [
        45.0, 43.27272727272727, 41.54545454545455, 39.81818181818182, 38.09090909090909,
        36.36363636363636, 34.63636363636364, 32.90909090909091, 31.18181818181818,
        29.454545454545453, 27.727272727272727, 26.0, 26.0, 26.22222222222222,
        26.444444444444443, 26.666666666666668, 26.88888888888889, 27.11111111111111,
        27.333333333333332, 27.555555555555557, 27.77777777777778, 28.0,
    ];
    let v = [
        8.0, 7.809523809523809, 7.619047619047619, 7.428571428571429, 7.238095238095238,
        7.0476190476190474, 6.857142857142858, 6.666666666666667, 6.476190476190476,
        6.285714285714286, 6.095238095238095, 5.904761904761905, 5.714285714285714,
        5.523809523809524, 5.333333333333334, 5.142857142857143, 4.9523809523809526,
        4.761904761904762, 4.571428571428571, 4.380952380952381, 4.190476190476191, 4.0,
    ];
    let setup = super::orographic::diagnose_sso_setup_batch_with_constants(
        &p_h, &p, &u, &v, &t, &geom, &[140.0_f64], &[-0.4_f64], &[0.6_f64], None, Some(levels),
        nlev, 1, None, None,
    )
    .unwrap();
    assert_eq!((setup.kkcrith[0], setup.kcrit[0], setup.kkenvh[0], setup.kknu[0], setup.kknu2[0]), (16, 0, 21, 19, 19));
    assert!((setup.ulow[0] - 27.692991016797215).abs() < 1.0e-12);
    assert!((setup.vlow[0] - 4.2631505570309605).abs() < 1.0e-12);
    assert!((setup.nu[0] - 0.17956440411491223).abs() < 1.0e-12);
    assert!((setup.dmod[0] - 0.7753108158208937).abs() < 1.0e-12);

    let drag = diagnose_sso_drag_batch(
        &p_h, &p, &geom, &t, &u, &v, &[140.0_f64], &[0.6_f64], &[-0.4_f64], &[0.08_f64],
        Some(levels), nlev, 1, None,
    )
    .unwrap();
    assert!((drag.tau[nlev] - 1.61031053257707).abs() < 1.0e-12);
    assert!((drag.tau[1] - 0.002790704417192328).abs() < 1.0e-12);
    assert!((drag.soteu[0] - (-0.002863903390019691)).abs() < 1.0e-12);
    assert!((drag.sotev[0] - 0.00037009176299075474).abs() < 1.0e-12);
    assert!((drag.sobeta[21] - 0.0070178987112542255).abs() < 1.0e-12);

    // Override breaking_nu_crit (affects kkcrith) & sso_active_hstd_min_m (gates active mask)
    let gw_break = GravityWaveConstants {
        breaking_nu_crit: 0.5,
        ..GravityWaveConstants::default()
    };
    let setup_break = super::orographic::diagnose_sso_setup_batch_with_constants(
        &p_h, &p, &u, &v, &t, &geom, &[140.0_f64], &[-0.4_f64], &[0.6_f64], None, Some(levels),
        nlev, 1, None, Some(&gw_break),
    )
    .unwrap();
    assert_ne!(setup_break.kkcrith[0], setup.kkcrith[0]);

    let gw_inactive = GravityWaveConstants {
        sso_active_hstd_min_m: 200.0,
        ..GravityWaveConstants::default()
    };
    let setup_inactive = super::orographic::diagnose_sso_setup_batch_with_constants(
        &p_h, &p, &u, &v, &t, &geom, &[140.0_f64], &[-0.4_f64], &[0.6_f64], None, Some(levels),
        nlev, 1, None, Some(&gw_inactive),
    )
    .unwrap();
    assert_eq!(setup_inactive.ulow[0], 0.0);
    assert_ne!(setup.ulow[0], 0.0);
}

#[test]
fn gwd_new_constants_validation_and_sensitivity() {
    let def = GravityWaveConstants::default();
    assert_eq!(def.sugwd_zpr_pa, 80_000.0);
    assert_eq!(def.zcimax, 100.0);

    for bad in [
        GravityWaveConstants {
            sso_active_hstd_min_m: -1.0,
            ..def
        },
        GravityWaveConstants {
            breaking_nu_crit: 0.0,
            ..def
        },
        GravityWaveConstants {
            sugwd_zpr_pa: 0.0,
            ..def
        },
        GravityWaveConstants {
            sugwd_zsigt: -0.1,
            ..def
        },
        GravityWaveConstants {
            sugwd_zplim_high_res_pa: -10.0,
            ..def
        },
        GravityWaveConstants { zcimax: 0.0, ..def },
        GravityWaveConstants { zdxa: 0.0, ..def },
        GravityWaveConstants { zdxb: 0.0, ..def },
        GravityWaveConstants { zgam: 0.0, ..def },
        GravityWaveConstants {
            zgam: f64::NAN,
            ..def
        },
    ] {
        assert!(bad.validate().is_err());
    }

    let nlev = 22;
    let (p_h, p, u, v, t, geom) = build_synthetic_profile(nlev, 28.0, -2.0, 4.0, true);
    let levels_def = compute_gwd_levels_from_pressure(&p, None, None, None).unwrap();
    let gw_lvl = GravityWaveConstants {
        sugwd_zpr_pa: 40_000.0,
        sugwd_zsigt: 0.6,
        sugwd_zplim_high_res_pa: 50_000.0,
        ..def
    };
    let levels_cus = compute_gwd_levels_from_pressure(&p, None, None, Some(&gw_lvl)).unwrap();
    assert_ne!(levels_cus.nktopg, levels_def.nktopg);
    assert_ne!(levels_cus.ngwdlim, levels_def.ngwdlim);

    // Override spectral zcimax/zdxa/zdxb
    let gw_spec = GravityWaveConstants {
        zcimax: 50.0,
        zdxa: 1.0e-7,
        zdxb: 0.5,
        ..def
    };
    let sp_def = super::spectral::diagnose_spectral_gwd_batch_with_constants(
        &t,
        &u,
        &v,
        &p,
        &p_h,
        &geom,
        &[0.0],
        &[1.0],
        None,
        None,
        nlev,
        1,
        Some(levels_def),
        None,
        Some(900.0),
        None,
        None,
    )
    .unwrap();
    let sp_cus = super::spectral::diagnose_spectral_gwd_batch_with_constants(
        &t,
        &u,
        &v,
        &p,
        &p_h,
        &geom,
        &[0.0],
        &[1.0],
        None,
        None,
        nlev,
        1,
        Some(levels_def),
        None,
        Some(900.0),
        None,
        Some(&gw_spec),
    )
    .unwrap();
    assert_ne!(sp_cus.tenu, sp_def.tenu);

    // Override zgam (affects simplified GWDRAG_WMSS and operational GWDRAG_WMS when lgacalc=false)
    let gw_op_def = GravityWaveConstants {
        lgacalc: false,
        ..def
    };
    let gw_op_zgam = GravityWaveConstants {
        lgacalc: false,
        zgam: 0.5,
        ..def
    };
    let sp_op_def = super::spectral::diagnose_spectral_gwd_batch_with_constants(
        &t,
        &u,
        &v,
        &p,
        &p_h,
        &geom,
        &[0.0],
        &[1.0],
        None,
        None,
        nlev,
        1,
        Some(levels_def),
        None,
        Some(900.0),
        None,
        Some(&gw_op_def),
    )
    .unwrap();
    let sp_op_zgam = super::spectral::diagnose_spectral_gwd_batch_with_constants(
        &t,
        &u,
        &v,
        &p,
        &p_h,
        &geom,
        &[0.0],
        &[1.0],
        None,
        None,
        nlev,
        1,
        Some(levels_def),
        None,
        Some(900.0),
        None,
        Some(&gw_op_zgam),
    )
    .unwrap();
    assert_ne!(sp_op_zgam.tenu, sp_op_def.tenu);

    let gw_simp_zgam = GravityWaveConstants { zgam: 0.5, ..def };
    let sp_simp_def = super::spectral::diagnose_spectral_gwd_simplified_batch_with_constants(
        &t,
        &u,
        &v,
        &p,
        &p_h,
        &geom,
        &[0.0],
        &[1.0],
        nlev,
        1,
        Some(levels_def),
        Some(900.0),
        None,
        None,
    )
    .unwrap();
    let sp_simp_zgam = super::spectral::diagnose_spectral_gwd_simplified_batch_with_constants(
        &t,
        &u,
        &v,
        &p,
        &p_h,
        &geom,
        &[0.0],
        &[1.0],
        nlev,
        1,
        Some(levels_def),
        Some(900.0),
        None,
        Some(&gw_simp_zgam),
    )
    .unwrap();
    assert_ne!(sp_simp_zgam.tenu, sp_simp_def.tenu);
}

#[test]
fn sso_zero_dp_does_not_inject_gtenlim_and_rejects_bottom_up_ordering() {
    let p_h = [
        1_000.0, 2_000.0, 2_000.0, 5_000.0, 10_000.0, 20_000.0, 35_000.0, 50_000.0, 65_000.0,
        80_000.0, 90_000.0, 96_000.0, 100_000.0,
    ];
    let nlev = p_h.len() - 1;
    let p: Vec<f64> = p_h.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect();
    let geom: Vec<f64> = (0..nlev)
        .map(|k| 300_000.0 - (k as f64) * (299_500.0 / ((nlev - 1) as f64)))
        .collect();
    let t: Vec<f64> = (0..nlev)
        .map(|k| 220.0 + (k as f64) * (75.0 / ((nlev - 1) as f64)))
        .collect();
    let mut u = vec![-15.0; 5];
    u.extend(vec![15.0; 7]);
    let v = vec![0.0; nlev];
    let lvl = GwdLevels {
        nktopg: 9,
        ngwdlim: 3,
        ngwdtop: 0,
        nlaunch: 8,
        nlaunchl: [8, 8, 8],
    };

    let drag = super::orographic::diagnose_sso_drag_batch(
        &p_h,
        &p,
        &geom,
        &t,
        &u,
        &v,
        &[250.0],
        &[0.5],
        &[0.3],
        &[0.02],
        Some(lvl),
        nlev,
        1,
        None,
    )
    .unwrap();
    assert_eq!(drag.soteu[1], 0.0);
    assert_eq!(drag.sotev[1], 0.0);

    // Inverted bottom-up ordering rejected across SSO & GWD level helper
    let mut p_h_inv = p_h.to_vec();
    p_h_inv.reverse();
    let mut p_inv = p.clone();
    p_inv.reverse();
    let mut geom_inv = geom.clone();
    geom_inv.reverse();

    assert!(matches!(
        compute_gwd_levels_from_pressure(&p_inv, None, None, None),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        super::orographic::diagnose_sso_setup_batch(
            &p_h_inv,
            &p_inv,
            &u,
            &v,
            &t,
            &geom_inv,
            &[250.0],
            &[0.3],
            &[0.5],
            None,
            Some(lvl),
            nlev,
            1,
            None,
        ),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        super::orographic::diagnose_sso_profile_batch(
            &p_h_inv,
            &[1.0; 13],
            &[1e-4; 13],
            &[10.0; 13],
            &[1.0; 13],
            &[0.1; 13],
            &[1.0],
            &[0.02],
            &[250.0],
            &[9],
            &[0],
            &[9],
            &[9],
            &[9],
            None,
            nlev,
            1,
        ),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        super::orographic::diagnose_sso_drag_batch(
            &p_h_inv,
            &p_inv,
            &geom_inv,
            &t,
            &u,
            &v,
            &[250.0],
            &[0.5],
            &[0.3],
            &[0.02],
            Some(lvl),
            nlev,
            1,
            None,
        ),
        Err(FullposError::InvalidArgument(_))
    ));
}
