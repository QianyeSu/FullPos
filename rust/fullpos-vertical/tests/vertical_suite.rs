//! Comprehensive unit & integration test suite for `fullpos-vertical` (ECMWF OpenIFS CY49R1).
//!
//! Covers:
//! - Hydrostatic & thermodynamic diagnostics (`gphpre`, `gpgeo`, `gprcp`, `gprcp_kappa`, `gptet`, `gppvo`)
//! - PP-chain routines (`isrchflt`, `ppsta`, `ppinit`, `ppflev`, `ppq`, `ppuv`, `ppt`, `ppt_old`, `pp2dint`, `ppgeop`, `pppmer`)
//! - All 9 vertical target types (`pressure`, `model_level` + `CDCONF='M'`, `potential_temperature` dry & moist,
//!   `temperature` + CY49R1 `ppltw` f32/f64 safety, `height_above_orography`, `height_above_sea`,
//!   `flight_level`, `potential_vorticity`, `eta`)
//! - Coupled `apache` + `lescale` / `fpview`
//! - Parallel Rayon column-tiling bit-for-bit determinism vs single-column execution.

use fullpos_core::constants::{RATM, RCPD, RCPV, RD, RDTDZ1, RG, RHYDR0, RKAPPA, RV};
use fullpos_vertical::{
    apache_column_pressure_tuvq, column_pressure_ppq, column_pressure_ppt, column_pressure_ppuv,
    diagnose_potential_vorticity, eta_pressures, fpps_raw, fpview, fpview_weights, gpgeo, gphpre,
    gphpre_with_laprxpk, gppvo_with_gradients, gprcp, gprcp_kappa, gptet,
    height_above_orography_pressures, height_above_sea_pressures, hybrid_pressure_ppq,
    hybrid_pressure_ppt, hybrid_pressure_ppuv, is_identity_hybrid_grid, isrchflt, lescale,
    model_level, potential_vorticity_pressures, pp2dint, ppflev, ppgeop, ppinit, ppleta, pplteta,
    ppltp_full, ppltw, pppmer, ppsta_full, ppt_old, pressure_ppq, pressure_ppt, pressure_ppuv,
    temperature_pressures, theta_pressures,
};

fn assert_close(actual: f64, expected: f64, tol: f64, ctx: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{ctx}: actual={actual:.15e}, expected={expected:.15e}, diff={diff:.3e} > tol={tol:.3e}"
    );
}

fn ifs_like_ab(nlev: usize) -> (Vec<f64>, Vec<f64>) {
    // Smooth IFS-like hybrid half-levels: pure pressure near top (ak[0]=0, bk[0]=0),
    // smoothly transitioning to pure sigma at surface (ak[nlev]=0, bk[nlev]=1).
    let mut ak = vec![0.0_f64; nlev + 1];
    let mut bk = vec![0.0_f64; nlev + 1];
    for k in 0..=nlev {
        let eta = (k as f64) / (nlev as f64);
        let b = eta.powi(3);
        let a = 100_000.0 * (eta - b);
        ak[k] = a;
        bk[k] = b;
    }
    ak[0] = 0.0;
    bk[0] = 0.0;
    ak[nlev] = 0.0;
    bk[nlev] = 1.0;
    (ak, bk)
}

// ===========================================================================
// 1. Hydrostatic & Thermodynamics (`gphpre`, `gpgeo`, `gprcp`, `gptet`, `gppvo`)
// ===========================================================================

#[test]
fn test_gphpre_zero_top_and_nonzero_top_and_laprxpk() {
    // Zero-top hybrid levels (IFIRST == 2): alph[0] == RHYDR0 = ln(2)
    let ak = [0.0, 20000.0, 60000.0, 100000.0];
    let bk = [0.0, 0.0, 0.0, 0.0];
    let ps = [90000.0, 95000.0];

    let h_mid = gphpre(&ak, &bk, &ps).unwrap();
    // Surface half-level must equal ps verbatim (matching gphpre.F90 & test_vertical.py:862)
    assert_close(h_mid.presh[3], 90000.0, 1e-12, "col0 presh[nlev]");
    assert_close(h_mid.presh[7], 95000.0, 1e-12, "col1 presh[nlev]");
    assert_close(h_mid.presf[0], 10000.0, 1e-12, "col0 presf[0]");
    assert_close(h_mid.presf[1], 40000.0, 1e-12, "col0 presf[1]");
    assert_close(h_mid.presf[2], 75000.0, 1e-12, "col0 presf[2]");
    assert_close(h_mid.presf[5], 77500.0, 1e-12, "col1 presf[2]");
    assert_close(h_mid.alph[0], RHYDR0, 1e-15, "zero-top alph[0] == ln(2)");
    assert_close(
        h_mid.lnpr[1],
        (60000.0_f64 / 20000.0).ln(),
        1e-14,
        "interior lnpr[1]",
    );
    assert_close(
        h_mid.alph[1],
        1.0 - 20000.0 / 40000.0 * (3.0_f64).ln(),
        1e-14,
        "interior alph[1]",
    );

    // Exponential full-level pressure mode (LAPRXPK = false)
    let h_exp = gphpre_with_laprxpk(&ak, &bk, &ps, false).unwrap();
    for i in 0..6 {
        let j = i / 3;
        let k = i % 3;
        let expected = (-h_exp.alph[i]).exp() * h_exp.presh[j * 4 + k + 1];
        assert_close(h_exp.presf[i], expected, 1e-10, "laprxpk=false presf");
    }

    // Non-zero top (IFIRST == 1): ak[0] = 1000 Pa > TOPPRES
    let ak_nz = [1000.0, 20000.0, 60000.0, 0.0];
    let bk_nz = [0.0, 0.0, 0.0, 1.0];
    let h_nz = gphpre(&ak_nz, &bk_nz, &[100000.0]).unwrap();
    let ln0 = (20000.0_f64 / 1000.0).ln();
    assert_close(h_nz.lnpr[0], ln0, 1e-14, "non-zero top lnpr[0]");
    assert_close(
        h_nz.alph[0],
        1.0 - 1000.0 / 19000.0 * ln0,
        1e-14,
        "non-zero top alph[0]",
    );
}

#[test]
fn test_gpgeo_analytic_isothermal_atmosphere() {
    let ak = [5000.0, 20000.0, 50000.0, 0.0];
    let bk = [0.0, 0.0, 0.0, 1.0];
    let ps = [100000.0];
    let t_iso = 260.0;
    let orog = 1500.0 * RG;

    let h = gphpre(&ak, &bk, &ps).unwrap();
    let geo = gpgeo(&[t_iso; 3], &[RD; 3], &h, &[orog]).unwrap();

    assert_close(geo.phi_half[3], orog, 1e-12, "surface geopotential");
    for k in 0..3 {
        let exact_half = orog + RD * t_iso * (ps[0] / h.presh[k]).ln();
        assert_close(geo.phi_half[k], exact_half, 1e-9, "isothermal phi_half");
        let exact_full = geo.phi_half[k + 1] + h.alph[k] * RD * t_iso;
        assert_close(geo.phi_full[k], exact_full, 1e-9, "isothermal phi_full");
    }
}

#[test]
fn test_gprcp_and_gptet_dry_and_moist() {
    let q = [0.0, 0.005, 0.015, 0.025];
    let thermo = gprcp(&q, 2, 2).unwrap();
    // Dry air exact match to YOMCST constants
    assert_close(thermo.r[0], RD, 1e-15, "dry R");
    assert_close(thermo.cp[0], RCPD, 1e-15, "dry Cp");
    assert_close(thermo.kappa[0], RKAPPA, 1e-15, "dry kappa == RKAPPA");

    // Moist air check
    for (i, &qv) in q.iter().enumerate() {
        let r_exp = RD + (RV - RD) * qv;
        let cp_exp = RCPD + (RCPV - RCPD) * qv;
        assert_close(thermo.r[i], r_exp, 1e-14, "moist R");
        assert_close(thermo.cp[i], cp_exp, 1e-14, "moist Cp");
        assert_close(thermo.kappa[i], r_exp / cp_exp, 1e-15, "moist kappa");
    }
    // Moist kappa decreases with q because RCPV/RCPD > RV/RD
    assert!(thermo.kappa[3] < thermo.kappa[0]);

    // f64 & f32 gprcp_kappa
    let kap64 = gprcp_kappa(&q, 2, 2).unwrap();
    let q32: Vec<f32> = q.iter().map(|&v| v as f32).collect();
    let kap32 = gprcp_kappa(&q32, 2, 2).unwrap();
    for i in 0..4 {
        assert_close(kap64[i], thermo.kappa[i], 1e-15, "gprcp_kappa f64");
        assert_close(kap32[i] as f64, thermo.kappa[i], 1e-6, "gprcp_kappa f32");
    }

    // gptet dry vs moist zeros must be bit-identical
    let temps = [220.0, 250.0, 270.0, 290.0];
    let presf = [20000.0, 50000.0, 70000.0, 95000.0];
    let th_dry = gptet(&temps, &presf, None, 2, 2).unwrap();
    let kap_zero = gprcp_kappa(&[0.0; 4], 2, 2).unwrap();
    let th_zero = gptet(&temps, &presf, Some(&kap_zero), 2, 2).unwrap();
    assert_eq!(th_dry, th_zero, "dry gptet must be bit-identical to q=0 moist gptet");

    let th_moist = gptet(&temps, &presf, Some(&kap64), 2, 2).unwrap();
    for i in 0..4 {
        let exp = temps[i] * (presf[i] / RATM).powf(-kap64[i]);
        assert_close(th_moist[i], exp, 1e-12, "moist gptet");
    }
}

#[test]
fn test_gppvo_analytic_and_cy49r1_theta_gradients() {
    let ak = [0.0, 25000.0, 50000.0, 75000.0, 100000.0];
    let bk = [0.0, 0.0, 0.0, 0.0, 0.0]; // pure pressure levels -> ZVBF = 0 -> presm = presl = 0
    let ps = [100000.0, 100000.0];
    let cor = [1.0e-4, -1.0e-4];
    let nlev = 4;
    let ncol = 2;

    // Presf = [12500, 37500, 62500, 87500], delp = 25000 everywhere.
    let presf = [12500.0, 37500.0, 62500.0, 87500.0];
    let theta_target = [400.0, 350.0, 310.0, 290.0];
    let mut temp = vec![0.0; ncol * nlev];
    for j in 0..ncol {
        for k in 0..nlev {
            temp[j * nlev + k] = theta_target[k] * (presf[k] / RATM).powf(RKAPPA);
        }
    }
    let u = vec![20.0, 15.0, 10.0, 5.0, 20.0, 15.0, 10.0, 5.0];
    let v = vec![0.0, 2.0, 4.0, 6.0, 0.0, 2.0, 4.0, 6.0];
    let vort = vec![2.0e-5; ncol * nlev];
    let tm = vec![-1.0e-5; ncol * nlev];
    let tl = vec![5.0e-6; ncol * nlev];
    let spm = vec![0.0; ncol];
    let spl = vec![0.0; ncol];
    let kap = vec![RKAPPA; ncol * nlev];

    let diag = gppvo_with_gradients(
        ncol, nlev, &u, &v, &temp, &vort, &tm, &tl, &spm, &spl, &kap, &ak, &bk, &ps, &cor, true,
    )
    .unwrap();
    let th_l = diag.theta_l.as_ref().unwrap();
    let th_m = diag.theta_m.as_ref().unwrap();

    // Verify theta recovery & exact interior (k=1) Ertel PV formula for col 0 (NH) and col 1 (SH)
    for j in 0..ncol {
        for k in 0..nlev {
            assert_close(diag.theta[j * nlev + k], theta_target[k], 1e-12, "gppvo theta");
            assert_close(
                th_l[j * nlev + k],
                theta_target[k] * tl[j * nlev + k] / temp[j * nlev + k],
                1e-15,
                "gppvo ptetal",
            );
            assert_close(
                th_m[j * nlev + k],
                theta_target[k] * tm[j * nlev + k] / temp[j * nlev + k],
                1e-15,
                "gppvo ptetam",
            );
        }
        let zgs2dp = 0.5 * RG / 25000.0;
        let zuz = (u[j * nlev + 2] - u[j * nlev]) * zgs2dp;
        let zvz = (v[j * nlev + 2] - v[j * nlev]) * zgs2dp;
        let ztetaz = (theta_target[2] - theta_target[0]) * zgs2dp;
        let expected_pv = -(vort[j * nlev + 1] + cor[j]) * ztetaz
            + zvz * th_l[j * nlev + 1]
            - zuz * th_m[j * nlev + 1];
        assert_close(diag.pv[j * nlev + 1], expected_pv, 1e-15, "gppvo interior PV");
    }
    // NH has positive PV (f > 0, dtheta/dp < 0), SH has negative PV (f < 0, dtheta/dp < 0)
    assert!(diag.pv[1] > 0.0);
    assert!(diag.pv[nlev + 1] < 0.0);

    // f32 path check
    let u32: Vec<f32> = u.iter().map(|&x| x as f32).collect();
    let v32: Vec<f32> = v.iter().map(|&x| x as f32).collect();
    let t32: Vec<f32> = temp.iter().map(|&x| x as f32).collect();
    let vo32: Vec<f32> = vort.iter().map(|&x| x as f32).collect();
    let tm32: Vec<f32> = tm.iter().map(|&x| x as f32).collect();
    let tl32: Vec<f32> = tl.iter().map(|&x| x as f32).collect();
    let spm32: Vec<f32> = spm.iter().map(|&x| x as f32).collect();
    let spl32: Vec<f32> = spl.iter().map(|&x| x as f32).collect();
    let kap32: Vec<f32> = kap.iter().map(|&x| x as f32).collect();
    let diag32 = diagnose_potential_vorticity(
        ncol, nlev, &u32, &v32, &t32, &vo32, &tm32, &tl32, &spm32, &spl32, &kap32, &ak, &bk, &ps,
        &cor,
    )
    .unwrap();
    for i in 0..ncol * nlev {
        assert_close(diag32.pv[i] as f64, diag.pv[i], 1e-10, "gppvo f32 pv");
        assert_close(diag32.theta[i] as f64, diag.theta[i], 1e-4, "gppvo f32 theta");
    }
}

// ===========================================================================
// 2. PP-Chain (`isrchflt`, `ppsta`, `ppinit`, `ppflev`, `ppq`, `ppuv`, `ppt`,
//    `ppt_old`, `pp2dint`, `ppgeop`, `pppmer`)
// ===========================================================================

#[test]
fn test_isrchflt_and_ppsta_all_icao_layers() {
    assert_eq!(isrchflt(&[], 1.0).unwrap(), 0);
    assert_eq!(isrchflt(&[5.0, 3.0, 1.0], 2.0).unwrap(), 3);
    assert_eq!(isrchflt(&[5.0, 3.0, 1.0], 6.0).unwrap(), 1);
    assert_eq!(isrchflt(&[5.0, 3.0, 1.0], 0.5).unwrap(), 4);

    // Sample pressures spanning VP00 surface (layer 1) through mesosphere/above (layer 9)
    let pressures = [
        100000.0, 50000.0, 22632.06, 10000.0, 3000.0, 500.0, 80.0, 20.0, 5.0, 1.0, 0.2,
    ];
    let (temps, geops) = ppsta_full(&pressures).unwrap();
    assert_close(temps[0], 288.15, 1e-12, "ICAO VP00 surface T");
    assert_close(geops[0], 0.0, 1e-8, "ICAO VP00 surface phi");
    assert_close(temps[3], 216.65, 1e-12, "ICAO isothermal lower stratosphere T");
    // Geopotential increases strictly monotonically as pressure decreases
    for i in 1..pressures.len() {
        assert!(temps[i].is_finite() && temps[i] > 150.0 && temps[i] < 320.0);
        assert!(geops[i] > geops[i - 1], "ICAO geopotential monotonic at idx {i}");
    }
}

#[test]
fn test_target_pressure_ppq_ppt_ppuv_above_top_interior_and_below_surface() {
    // Matches tests/test_vertical.py:499
    let ak = [0.0, 20000.0, 60000.0, 100000.0];
    let bk = [0.0, 0.0, 0.0, 0.0];
    let ps = [90000.0, 90000.0];
    // presh = [0.1, 20000, 60000, 100000], presf = [10000.05, 40000.0, 80000.0]
    let levels = [5000.0, 10000.05, 30000.0, 80000.0, 90000.0, 105000.0];
    let vals = [1.0, 2.0, 3.0, 10.0, 20.0, 30.0];

    let q_out = pressure_ppq(&vals, 2, 3, &ak, &bk, &ps, &levels).unwrap();
    // Above top (5000 < 10000.05): clamped to level 0 (zqf[0] = zqf[1] -> constant)
    assert_close(q_out[0], 1.0, 1e-12, "ppq above-top clamp");
    // Exact full-level hit (10000.05)
    assert_close(q_out[1], 1.0, 1e-12, "ppq exact hit top");
    // Interior linear in P: 2 + (2-1)*(30000-40000)/(40000-10000.05)
    let exp_30k = 2.0 + (2.0 - 1.0) * (30000.0 - 40000.0) / (40000.0 - 10000.05);
    assert_close(q_out[2], exp_30k, 1e-12, "ppq interior 300 hPa");
    // Exact full-level hit (80000)
    assert_close(q_out[3], 3.0, 1e-12, "ppq exact hit bottom");
    // Below lowest full level & below surface: clamped to bottom full level (3.0)
    assert_close(q_out[4], 3.0, 1e-12, "ppq below-lowest clamp");
    assert_close(q_out[5], 3.0, 1e-12, "ppq underground clamp");
    assert_close(q_out[6 + 2], 10.0 * exp_30k, 1e-11, "ppq col1 scaling");

    // Native f32 fast-path matches f64
    let vals32: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
    let q_out32 = pressure_ppq(&vals32, 2, 3, &ak, &bk, &ps, &levels).unwrap();
    for i in 0..q_out.len() {
        assert_close(q_out32[i] as f64, q_out[i], 1e-5, "ppq f32 parity");
    }

    // PPT: below-surface standard-atmosphere lapse extrapolation warms with increasing P
    let temps = [220.0, 255.0, 285.0, 225.0, 260.0, 290.0];
    let t_out = pressure_ppt(&temps, 2, 3, &ak, &bk, &ps, &levels).unwrap();
    assert_close(t_out[1], 220.0, 1e-11, "ppt exact hit top");
    assert_close(t_out[3], 285.0, 1e-11, "ppt exact hit bottom");
    assert!(
        t_out[5] > t_out[4],
        "ppt below-surface extrapolation must warm with pressure: {} > {}",
        t_out[5],
        t_out[4]
    );
    // Exact analytical check of below-surface Taylor formula at 105000 Pa (presh[3] = 100000 Pa):
    let zalpha = -RDTDZ1 * RD / RG;
    let zalp = zalpha * (105000.0_f64.ln() - 100000.0_f64.ln());
    let exp_t_under = 285.0 * (1.0 + (1.0 + (0.5 + zalp / 6.0) * zalp) * zalp);
    assert_close(t_out[5], exp_t_under, 1e-11, "ppt below-surface formula");

    // PPUV: below-lowest full level clamps to bottom wind, interior finite & smooth
    let u = [30.0, 15.0, 5.0, -20.0, -10.0, -2.0];
    let v = [10.0, 5.0, 1.0, 8.0, 4.0, 0.5];
    let (uo, vo) = pressure_ppuv(&u, &v, 2, 3, &ak, &bk, &ps, &levels).unwrap();
    assert_close(uo[4], 5.0, 1e-12, "ppuv below-lowest clamp u");
    assert_close(uo[5], 5.0, 1e-12, "ppuv underground clamp u");
    assert_close(vo[4], 1.0, 1e-12, "ppuv below-lowest clamp v");
    assert_close(uo[6 + 5], -2.0, 1e-12, "ppuv col1 underground clamp u");
    assert!(uo.iter().all(|x| x.is_finite()) && vo.iter().all(|x| x.is_finite()));

    // Column-pressure variants reproduce constant-pressure results identically
    let targets: Vec<f64> = (0..2).flat_map(|_| levels.iter().copied()).collect();
    let q_col = column_pressure_ppq(&vals, 2, 3, levels.len(), &ak, &bk, &ps, &targets).unwrap();
    let t_col = column_pressure_ppt(&temps, 2, 3, levels.len(), &ak, &bk, &ps, &targets).unwrap();
    let (uc, vc) =
        column_pressure_ppuv(&u, &v, 2, 3, levels.len(), &ak, &bk, &ps, &targets).unwrap();
    assert_eq!(q_col, q_out);
    assert_eq!(t_col, t_out);
    assert_eq!(uc, uo);
    assert_eq!(vc, vo);
}

#[test]
fn test_ppt_old_pp2dint_ppgeop_and_pppmer() {
    let ak = [5000.0, 25000.0, 60000.0, 0.0];
    let bk = [0.0, 0.0, 0.0, 1.0];
    let ps = [100000.0];
    let h = gphpre(&ak, &bk, &ps).unwrap();
    let state = ppinit(&h.presh, &h.presf, 1, 3).unwrap();
    let targets = [10000.0, 40000.0, 80000.0, 105000.0];
    let brackets = ppflev(&state, &targets, 4).unwrap();

    // ppt_old: linear in P in interior, Taylor below surface
    let ptf = [220.0, 250.0, 280.0];
    let t_old = ppt_old(&state, &brackets, &ptf, &targets).unwrap();
    assert!(t_old[3] > 280.0);
    assert_close(t_old[2], 280.0, 1e-11, "ppt_old exact full level");

    // pp2dint (full-level linear in P with bottom clamp)
    let fld = [10.0, 20.0, 30.0];
    let out_2d = pp2dint(&state, &brackets, &fld, &targets).unwrap();
    assert_close(out_2d[2], 30.0, 1e-12, "pp2dint exact full level");
    assert_close(out_2d[3], 30.0, 1e-12, "pp2dint below clamp");

    // ppgeop: exact isothermal geopotential at interior & below-surface pressures
    let t_iso = [260.0; 3];
    let orog = [500.0 * RG];
    let geo = gpgeo(&t_iso, &[RD; 3], &h, &orog).unwrap();
    let phi = ppgeop(&state, &brackets, &geo.phi_full, &t_iso, &targets).unwrap();
    assert!(phi[0] > phi[1] && phi[1] > phi[2] && phi[2] > phi[3]);
    assert!(phi[3] < orog[0], "underground target pressure has geopotential below orography");

    // pppmer: QFF regimes (cold < 255, normal, hot > 290.5)
    let mslp_cold = pppmer(&[80000.0], &[2000.0 * RG], &[240.0], &[253.0]).unwrap();
    let mslp_std = pppmer(&[90000.0], &[1000.0 * RG], &[280.0], &[286.5]).unwrap();
    let mslp_hot = pppmer(&[90000.0], &[1000.0 * RG], &[300.0], &[306.5]).unwrap();
    assert!(mslp_cold[0] > 80000.0);
    assert!(mslp_std[0] > 90000.0 && mslp_std[0] < 105000.0);
    assert!(mslp_hot[0] > 90000.0 && mslp_hot[0] < mslp_std[0]);
}

// ===========================================================================
// 3. All Remaining Vertical Targets (`model_level`, `potential_temperature`,
//    `temperature` + CY49R1 `ppltw`, `height_above_orography`,
//    `height_above_sea`, `flight_level`, `potential_vorticity`, `eta`)
// ===========================================================================

#[test]
fn test_target_model_level_cdconf_m_identity_and_distinct_hybrid() {
    let ak = [0.0, 20000.0, 60000.0, 100000.0];
    let bk = [0.0, 0.0, 0.0, 0.0];
    let ps = [90000.0, 95000.0];
    let vals = [215.123456789, 255.987654321, 295.5, 220.25, 260.75, 300.125];
    let u = [35.0, 18.0, 4.0, -12.0, -6.0, -1.0];
    let v = [12.0, 7.0, 2.0, 4.0, 2.0, 0.5];

    assert!(is_identity_hybrid_grid(&ak, &bk, &ak, &bk));

    // CDCONF='M' exact bit-for-bit identity copy on model_level + hybrid_pressure_pp{q,t,uv}
    let ml_id = model_level(&vals, 2, 3, &ak, &bk, &ak, &bk).unwrap();
    let hq_id = hybrid_pressure_ppq(&vals, 2, 3, &ak, &bk, &ps, &ak, &bk).unwrap();
    let ht_id = hybrid_pressure_ppt(&vals, 2, 3, &ak, &bk, &ps, &ak, &bk).unwrap();
    let (hu_id, hv_id) = hybrid_pressure_ppuv(&u, &v, 2, 3, &ak, &bk, &ps, &ak, &bk).unwrap();
    assert_eq!(ml_id, vals, "model_level identity copy must be bit-for-bit exact");
    assert_eq!(hq_id, vals, "hybrid_pressure_ppq CDCONF='M' must be bit-for-bit exact");
    assert_eq!(ht_id, vals, "hybrid_pressure_ppt CDCONF='M' must be bit-for-bit exact");
    assert_eq!(hu_id, u, "hybrid_pressure_ppuv CDCONF='M' u must be bit-for-bit exact");
    assert_eq!(hv_id, v, "hybrid_pressure_ppuv CDCONF='M' v must be bit-for-bit exact");

    // Distinct target hybrid grid (matches tests/test_vertical.py:517)
    let target_ak = [20000.0, 40000.0, 90000.0];
    let target_bk = [0.0, 0.0, 0.0];
    assert!(!is_identity_hybrid_grid(&ak, &bk, &target_ak, &target_bk));
    assert!(model_level(&vals, 2, 3, &ak, &bk, &target_ak, &target_bk).is_err());

    let simple_vals = [1.0, 2.0, 3.0, 10.0, 20.0, 30.0];
    let hq = hybrid_pressure_ppq(&simple_vals, 2, 3, &ak, &bk, &ps, &target_ak, &target_bk).unwrap();
    // Target pressures = [30000, 65000]
    let col_ref = column_pressure_ppq(
        &simple_vals,
        2,
        3,
        2,
        &ak,
        &bk,
        &ps,
        &[30000.0, 65000.0, 30000.0, 65000.0],
    )
    .unwrap();
    assert_eq!(hq, col_ref);
}

#[test]
fn test_target_potential_temperature_dry_rkappa_and_moist_gprcp() {
    // Matches tests/test_vertical.py:673 with authentic CY49R1 RKAPPA = RD / RCPD = 2/7
    let ak = [0.0, 20000.0, 60000.0, 100000.0];
    let bk = [0.0, 0.0, 0.0, 0.0];
    let ps = [90000.0, 95000.0];
    let presf = [10000.05_f64, 40000.0, 80000.0];
    let theta_col0 = [340.0, 300.0, 260.0];
    let theta_col1 = [350.0, 310.0, 270.0];
    let mut temp = vec![0.0; 6];
    for k in 0..3 {
        temp[k] = theta_col0[k] * (presf[k] / RATM).powf(RKAPPA);
        temp[3 + k] = theta_col1[k] * (presf[k] / RATM).powf(RKAPPA);
    }
    let levels = [320.0, 330.0];

    let p_dry = theta_pressures(&temp, 2, 3, &ak, &bk, &ps, &levels).unwrap();
    let p_moist_zero = pplteta(&temp, Some(&[0.0; 6]), 2, 3, &ak, &bk, &ps, &levels).unwrap();
    assert_eq!(
        p_dry, p_moist_zero,
        "dry theta_pressures (RKAPPA) must be bit-identical to moist pplteta(q=0)"
    );
    assert_close(p_dry[0], 25000.025, 1e-9, "col0 theta=320K");
    assert_close(p_dry[1], 17500.0375, 1e-9, "col0 theta=330K");
    assert_close(p_dry[2], 32500.0125, 1e-9, "col1 theta=320K");
    assert_close(p_dry[3], 25000.025, 1e-9, "col1 theta=330K");

    // Moist specific humidity q > 0 reduces kappa -> lowers theta(p < RATM) -> shifts
    // a given theta surface upward (lower target pressure)!
    let q_moist = [0.0005, 0.006, 0.015, 0.0005, 0.006, 0.015];
    let p_moist = pplteta(&temp, Some(&q_moist), 2, 3, &ak, &bk, &ps, &levels).unwrap();
    for i in 0..4 {
        assert!(
            p_moist[i] < p_dry[i],
            "moist theta surface should lie at lower pressure (higher altitude) than dry: {} < {}",
            p_moist[i],
            p_dry[i]
        );
    }

    // Exact analytic moist inversion verification
    let kap_m = gprcp_kappa(&q_moist, 2, 3).unwrap();
    let mut temp_m = vec![0.0; 6];
    for k in 0..3 {
        temp_m[k] = theta_col0[k] * (presf[k] / RATM).powf(kap_m[k]);
        temp_m[3 + k] = theta_col1[k] * (presf[k] / RATM).powf(kap_m[3 + k]);
    }
    let p_moist_exact = pplteta(&temp_m, Some(&q_moist), 2, 3, &ak, &bk, &ps, &levels).unwrap();
    assert_close(p_moist_exact[0], 25000.025, 1e-9, "moist exact col0 320K");
    assert_close(p_moist_exact[3], 25000.025, 1e-9, "moist exact col1 330K");
}

#[test]
fn test_target_temperature_and_cy49r1_ppltw_f32_safety() {
    // 1. Standard temperature_pressures test (matches tests/test_vertical.py:766)
    let ak = [0.0, 5000.0, 20000.0, 50000.0, 100000.0];
    let bk = [0.0; 5];
    let ps = [90000.0, 95000.0];
    let temp = [215.0, 235.0, 255.0, 275.0, 220.0, 240.0, 260.0, 280.0];
    let p_iso = temperature_pressures(&temp, 2, 4, &ak, &bk, &ps, &[230.0, 265.0]).unwrap();
    assert!(p_iso.iter().all(|&p| p.is_finite() && p > 0.0));
    assert!(p_iso[0] < p_iso[1], "colder isotherm lies at lower pressure than warmer isotherm");
    assert!(p_iso[2] < p_iso[3]);

    // 2. CY49R1 single-precision ZSECUR = EPSILON * 1000 safety test:
    // stz = 0.5 * pgeo / RG = [17845, 11727, 2039, 510] m -> ilevtop = 1 (below 11 km tropopause).
    // Layer (1, 2) is nearly isothermal in f32: |zdt| ≈ 3.05e-5 < f32::EPSILON * 1000 ≈ 1.19e-4.
    // Legacy hardcoded 1e-12 would divide by 3e-5 noise and jump into the upper layer (~135000);
    // CY49R1 ZSECUR guard cleanly sets zinct = 0 and returns pgeo[ib] = 40000.0!
    let pgeo32: Vec<f32> = vec![350000.0, 230000.0, 40000.0, 10000.0];
    let pt32: Vec<f32> = vec![220.0, 273.14999, 273.15002, 285.0];
    let geo_f32 = ppltw(&pgeo32, &pt32, 1, 4, 273.15_f32).unwrap();
    assert_close(
        geo_f32[0] as f64,
        40000.0,
        1e-2,
        "CY49R1 ppltw f32 ZSECUR guard prevents small-delta blowup",
    );

    // 3. Double-crossing boundary-layer inversion: ppltw selects the HIGHER (2nd) crossing
    let pgeo64 = [150000.0, 90000.0, 50000.0, 20000.0, 5000.0];
    // Bottom-up temperature profile crosses 273.15 K twice:
    // level 4->3: 270 -> 276 (rising inversion: zdiff = 270 - 273.15 < 0 -> skipped by zdiff > -zsecur)
    // Better double crossing with falling T in both segments:
    // Use 275 -> 270 (crossing 1 between lev 4 and 3), 270 -> 276 (inversion), 276 -> 270 (crossing 2 between lev 2 and 1)
    let pt_inv = [220.0, 270.0, 276.0, 270.0, 275.0];
    let geo_inv = ppltw(&pgeo64, &pt_inv, 1, 5, 273.0).unwrap();
    // 2nd crossing is between lev 1 (90000, 270) and lev 2 (50000, 276):
    // 50000 + (273 - 276) * (90000 - 50000) / (270 - 276) = 50000 + 20000 = 70000
    assert_close(geo_inv[0], 70000.0, 1e-9, "ppltw selects upper crossing in inversion");

    // 4. MAX(PXGEO, 0.0) clamp when target_temp exceeds all column temperatures (extrapolated below 0)
    let pgeo_low = [30000.0, 20000.0, 10000.0, 1000.0];
    let pt_cold = [220.0, 230.0, 240.0, 250.0];
    let geo_clamp = ppltw(&pgeo_low, &pt_cold, 1, 4, 350.0).unwrap();
    assert_close(geo_clamp[0], 0.0, 1e-15, "ppltw MAX(PXGEO, 0.0) non-negative clamp");
}

#[test]
fn test_targets_height_above_orography_height_above_sea_and_flight_level() {
    let (ak, bk) = ifs_like_ab(10);
    let ps = [101325.0, 85000.0];
    let orog = [0.0, 1500.0 * RG];
    let mut temp = vec![0.0; 20];
    let mut q_moist = vec![0.0; 20];
    for j in 0..2 {
        for k in 0..10 {
            temp[j * 10 + k] = 215.0 + 7.5 * (k as f64);
            q_moist[j * 10 + k] = 0.0002 * ((k + 1) as f64).powi(2);
        }
    }

    // Height above orography: h = 0 m must reproduce ps exactly; pressure decreases with height
    let h_levels = [0.0, 1000.0, 5000.0, 10000.0];
    let p_hao_dry =
        height_above_orography_pressures(&temp, None, 2, 10, &ak, &bk, &ps, &orog, &h_levels)
            .unwrap();
    let p_hao_moist = height_above_orography_pressures(
        &temp,
        Some(&q_moist),
        2,
        10,
        &ak,
        &bk,
        &ps,
        &orog,
        &h_levels,
    )
    .unwrap();
    assert_close(p_hao_dry[0], ps[0], 1e-9, "hao h=0 col0 == ps");
    assert_close(p_hao_dry[4], ps[1], 1e-9, "hao h=0 col1 == ps");
    for j in 0..2 {
        for lev in 1..4 {
            assert!(p_hao_dry[j * 4 + lev] < p_hao_dry[j * 4 + lev - 1]);
            // Moist virtual temperature > dry temperature -> larger scale height -> higher pressure at fixed z > 0
            assert!(
                p_hao_moist[j * 4 + lev] > p_hao_dry[j * 4 + lev],
                "moist column must have higher pressure at z={} m",
                h_levels[lev]
            );
        }
    }

    // Height above sea:
    // col 0 (orog == 0) must match height_above_orography bit-for-bit;
    // col 1 (orog == 1500 m) at h = 0 m is underground -> PPPMER gives p > ps[1]!
    let p_has =
        height_above_sea_pressures(&temp, None, 2, 10, &ak, &bk, &ps, &orog, &h_levels).unwrap();
    for lev in 0..4 {
        assert_close(p_has[lev], p_hao_dry[lev], 1e-12, "orog=0 has == hao");
    }
    assert!(
        p_has[4] > ps[1],
        "mountain column at z_msl=0 m must extrapolate underground pressure > ps: {} > {}",
        p_has[4],
        ps[1]
    );

    // Flight level: FL100 = 3048 m, FL200 = 6096 m, FL300 = 9144 m
    let fl_m = [100.0 * 30.48, 200.0 * 30.48, 300.0 * 30.48];
    let p_fl =
        height_above_sea_pressures(&temp, Some(&q_moist), 2, 10, &ak, &bk, &ps, &orog, &fl_m)
            .unwrap();
    assert!(p_fl[0] > p_fl[1] && p_fl[1] > p_fl[2]);
    assert!(p_fl[3] > p_fl[4] && p_fl[4] > p_fl[5]);

    // Direct fpps_raw check
    let h = gphpre(&ak, &bk, &ps).unwrap();
    let geo = gpgeo(&temp, &[RD; 20], &h, &orog).unwrap();
    let out_geop: Vec<f64> = [0.0, 1000.0 * RG, 0.0, 1000.0 * RG].to_vec();
    let pst = [temp[9], temp[19]];
    let raw = fpps_raw(&geo.phi_half, &out_geop, &temp, &[RD; 20], &h.presh, &pst, 2, 10, 2).unwrap();
    assert_close(raw[0], p_has[0], 1e-12, "fpps_raw col0 z=0");
    assert_close(raw[1], p_has[1], 1e-12, "fpps_raw col0 z=1000");
    assert_close(raw[2], p_has[4], 1e-12, "fpps_raw col1 z=0");
}

#[test]
fn test_target_potential_vorticity_nh_sh_ldcp_and_ldisopv() {
    // Matches tests/test_vertical.py:1005
    let ak = [0.0, 20000.0, 60000.0, 100000.0];
    let bk = [0.0; 4];
    let ps = [90000.0, 95000.0];
    // presf = [10000.05, 40000.0, 80000.0]
    let pv = [4.0e-6, 2.0e-6, 0.5e-6, -4.0e-6, -2.0e-6, -0.5e-6];
    let cor = [1.0e-4, -1.0e-4];
    let levels = [1.5e-6, 2.0e-6];

    let p_pv = potential_vorticity_pressures(&pv, 2, 3, &ak, &bk, &ps, &cor, &levels).unwrap();
    // Both NH (+PV, +f) and SH (-PV, -f) map to identical pressures via SIGN(1, coriolis) * PV
    // At 2.0e-6 -> exact level 1 (40000 Pa); at 1.5e-6 -> between 40000 (2e-6) and 80000 (0.5e-6):
    // 80000 + (40000 - 80000) * (1.5e-6 - 0.5e-6) / (2.0e-6 - 0.5e-6) = 80000 - 40000 * 2/3 = 53333.3333...
    let exp_15 = 80000.0 + (40000.0 - 80000.0) * (1.5e-6 - 0.5e-6) / (2.0e-6 - 0.5e-6);
    assert_close(p_pv[0], exp_15, 1e-8, "NH PV=1.5 PVU");
    assert_close(p_pv[1], 40000.0, 1e-8, "NH PV=2.0 PVU");
    assert_close(p_pv[2], exp_15, 1e-8, "SH PV=1.5 PVU");
    assert_close(p_pv[3], 40000.0, 1e-8, "SH PV=2.0 PVU");

    // Tropopause folding detection (ldcp = true) and multi-step search (ldisopv = true, kiterpv = 2)
    let ak5 = [0.0, 10000.0, 25000.0, 45000.0, 70000.0, 100000.0];
    let bk5 = [0.0; 6];
    // Folded PV profile: drops below 2 PVU at level 2 (1.5e-6), rises back to 2.5e-6 at level 3, then drops to 0.5e-6
    let pv_fold = [6.0e-6, 3.0e-6, 1.5e-6, 2.5e-6, 0.5e-6];
    let (p_fold, cp2d) = ppltp_full(
        &pv_fold,
        1,
        5,
        &ak5,
        &bk5,
        &[100000.0],
        &[1.0e-4],
        &[2.0e-6],
        1.0e-10,
        1,
        false,
        true,
    )
    .unwrap();
    assert!(p_fold[0].is_finite() && p_fold[0] > 0.0);
    assert_close(cp2d[0], 1.0, 1e-12, "ldcp detects tropopause fold");

    let (p_iso, _) = ppltp_full(
        &pv_fold,
        1,
        5,
        &ak5,
        &bk5,
        &[100000.0],
        &[1.0e-4],
        &[2.0e-6],
        1.0e-10,
        2,
        true,
        false,
    )
    .unwrap();
    assert!(p_iso[0] > p_fold[0], "ldisopv multi-step search skips isolated PV pocket");
}

#[test]
fn test_target_eta_pressures_and_validation() {
    // Matches tests/test_vertical.py:601
    let ak = [0.0, 20000.0, 60000.0, 100000.0];
    let bk = [0.0; 4];
    let ps = [90000.0, 95000.0];
    let out = eta_pressures(&ak, &bk, &ps, &[1.0, 2.0, 3.0]).unwrap();
    assert_close(out[0], 10000.0, 1e-12, "col0 eta=1");
    assert_close(out[1], 40000.0, 1e-12, "col0 eta=2");
    assert_close(out[2], 75000.0, 1e-12, "col0 eta=3");
    assert_close(out[3], 10000.0, 1e-12, "col1 eta=1");
    assert_close(out[4], 40000.0, 1e-12, "col1 eta=2");
    assert_close(out[5], 77500.0, 1e-12, "col1 eta=3");

    // Validation errors: non-integer or out-of-range eta index
    assert!(ppleta(&ak, &bk, &ps, &[1.5]).is_err());
    assert!(ppleta(&ak, &bk, &ps, &[0.0]).is_err());
    assert!(ppleta(&ak, &bk, &ps, &[4.0]).is_err());
}

// ===========================================================================
// 4. Coupled `APACHE` + `LESCALE` + `FPVIEW`
// ===========================================================================

#[test]
fn test_apache_dry_parity_and_lescale_blending() {
    // Non-zero top half-level (ak[0] = 1000 Pa) and bk[nlev] = 1 so GPHPRE and PP-chain pressures match identically.
    let ak = [1000.0, 15000.0, 35000.0, 20000.0, 0.0];
    let bk = [0.0, 0.05, 0.25, 0.60, 1.0];
    let ps = [100000.0, 92000.0];
    let target_ps = [94000.0, 86000.0];
    let t = [215.0, 235.0, 260.0, 285.0, 218.0, 238.0, 263.0, 288.0];
    let u = [30.0, 22.0, 12.0, 4.0, -25.0, -18.0, -9.0, -2.0];
    let v = [8.0, 6.0, 3.0, 1.0, -6.0, -4.0, -2.0, -0.5];
    let q_zero = [0.0; 8];
    let q_moist = [0.0001, 0.001, 0.005, 0.012, 0.0002, 0.0015, 0.006, 0.014];
    let targets = [25000.0, 50000.0, 85000.0, 96000.0, 25000.0, 50000.0, 80000.0, 90000.0];

    // Dry q=0, lescale=false must match column_pressure_pp{t,uv,q} bit-closely!
    let res_dry = apache_column_pressure_tuvq(
        2, 4, 4, &t, &u, &v, &q_zero, &ak, &bk, &ps, &targets, None, false,
    )
    .unwrap();
    let t_ref = column_pressure_ppt(&t, 2, 4, 4, &ak, &bk, &ps, &targets).unwrap();
    let (u_ref, v_ref) = column_pressure_ppuv(&u, &v, 2, 4, 4, &ak, &bk, &ps, &targets).unwrap();
    let q_ref = column_pressure_ppq(&q_zero, 2, 4, 4, &ak, &bk, &ps, &targets).unwrap();
    for i in 0..8 {
        assert_close(res_dry.temperature[i], t_ref[i], 1e-11, "apache dry T == ppt");
        assert_close(res_dry.u[i], u_ref[i], 1e-11, "apache dry U == ppuv");
        assert_close(res_dry.v[i], v_ref[i], 1e-11, "apache dry V == ppuv");
        assert_close(res_dry.q[i], q_ref[i], 1e-12, "apache dry Q == ppq");
    }

    // Moist LESCALE with distinct target_ps:
    // Upper targets (< min(ps, target_ps)) get w = 1.0 (System 1),
    // Near-surface target (96000 > target_ps[0]=94000) gets w = 0.0 (System ESCALE)!
    let res_no_ls = apache_column_pressure_tuvq(
        2,
        4,
        4,
        &t,
        &u,
        &v,
        &q_moist,
        &ak,
        &bk,
        &ps,
        &targets,
        Some(&target_ps),
        false,
    )
    .unwrap();
    let res_ls = apache_column_pressure_tuvq(
        2,
        4,
        4,
        &t,
        &u,
        &v,
        &q_moist,
        &ak,
        &bk,
        &ps,
        &targets,
        Some(&target_ps),
        true,
    )
    .unwrap();
    // Upper levels (250 hPa, 500 hPa) have w == 1.0 -> identical to non-lescale
    assert_close(res_ls.temperature[0], res_no_ls.temperature[0], 1e-12, "lescale upper T unchanged");
    assert_close(res_ls.u[0], res_no_ls.u[0], 1e-12, "lescale upper U unchanged");
    // Level 3 (960 hPa > target_ps 940 hPa) has w == 0.0 -> differs from non-lescale!
    assert!(
        (res_ls.temperature[3] - res_no_ls.temperature[3]).abs() > 1e-2,
        "lescale must alter below-target-ps temperature"
    );

    // fpview_weights smooth Hermite check (pdpblc = 20000 Pa) & lescale & fpview mask
    let w_smooth = fpview_weights(&[100000.0], &[95000.0], &[60000.0, 77500.0, 95000.0], 20000.0, 1, 3).unwrap();
    assert_close(w_smooth[0], 1.0, 1e-15, "fpview above PBL == 1.0");
    assert!(w_smooth[1] > 0.0 && w_smooth[1] < 1.0, "fpview inside PBL smooth in (0,1)");
    assert_close(w_smooth[2], 0.0, 1e-15, "fpview below PBL == 0.0");

    let w_ls = lescale(&ps, &target_ps, &targets, 2, 4).unwrap();
    assert_close(w_ls[0], 1.0, 1e-15, "lescale col0 upper w=1");
    assert_close(w_ls[3], 0.0, 1e-15, "lescale col0 below target_ps w=0");

    let vis = fpview(&targets, &ps, 2, 4).unwrap();
    assert_eq!(vis, vec![true, true, true, true, true, true, true, true]);
    let vis_under = fpview(&[95000.0, 105000.0], &[100000.0], 1, 2).unwrap();
    assert_eq!(vis_under, vec![true, false]);

    // f32 APACHE path
    let t32: Vec<f32> = t.iter().map(|&x| x as f32).collect();
    let u32: Vec<f32> = u.iter().map(|&x| x as f32).collect();
    let v32: Vec<f32> = v.iter().map(|&x| x as f32).collect();
    let q32: Vec<f32> = q_moist.iter().map(|&x| x as f32).collect();
    let res32 = apache_column_pressure_tuvq(
        2,
        4,
        4,
        &t32,
        &u32,
        &v32,
        &q32,
        &ak,
        &bk,
        &ps,
        &targets,
        Some(&target_ps),
        true,
    )
    .unwrap();
    for i in 0..8 {
        assert_close(res32.temperature[i] as f64, res_ls.temperature[i], 1e-4, "apache f32 T");
        assert_close(res32.u[i] as f64, res_ls.u[i], 1e-4, "apache f32 U");
        assert_close(res32.v[i] as f64, res_ls.v[i], 1e-4, "apache f32 V");
        assert_close(res32.q[i] as f64, res_ls.q[i], 1e-6, "apache f32 Q");
    }
}

// ===========================================================================
// 5. Parallel Rayon Column-Tiling Bit-for-Bit Determinism
// ===========================================================================

#[test]
fn test_parallel_tiled_execution_matches_single_column_bit_for_bit() {
    // ncol * nlev = 600 * 16 = 9600 >= PAR_WORK_THRESHOLD (4096) -> triggers Rayon tile paths!
    let ncol = 600;
    let nlev = 16;
    let (ak, bk) = ifs_like_ab(nlev);

    let mut ps = vec![0.0; ncol];
    let mut target_ps = vec![0.0; ncol];
    let mut orog = vec![0.0; ncol];
    let mut cor = vec![0.0_f64; ncol];
    let mut t = vec![0.0; ncol * nlev];
    let mut u = vec![0.0; ncol * nlev];
    let mut v = vec![0.0; ncol * nlev];
    let mut q = vec![0.0; ncol * nlev];
    let mut pv = vec![0.0; ncol * nlev];

    for j in 0..ncol {
        let phase = (j as f64) * 0.037;
        ps[j] = 85000.0 + 18000.0 * (0.5 + 0.5 * phase.sin());
        target_ps[j] = ps[j] * (0.95 + 0.08 * (phase * 1.3).cos());
        orog[j] = (101325.0 - ps[j]).max(0.0) * 0.8;
        cor[j] = if j % 2 == 0 { 1.0e-4 } else { -1.0e-4 };
        for k in 0..nlev {
            let frac = (k as f64) / ((nlev - 1) as f64);
            let idx = j * nlev + k;
            t[idx] = 205.0 + 85.0 * frac + 3.0 * (phase + frac).sin();
            u[idx] = 40.0 * (1.0 - frac) + 5.0 * phase.cos();
            v[idx] = -10.0 * frac + 2.0 * phase.sin();
            q[idx] = 0.015 * frac.powi(3);
            pv[idx] = cor[j].signum() * (8.0e-6 * (1.0 - 0.92 * frac));
        }
    }

    let p_levels = [15000.0, 50000.0, 85000.0, 102000.0];
    let nout = p_levels.len();
    let targets: Vec<f64> = (0..ncol).flat_map(|_| p_levels.iter().copied()).collect();

    // Run tiled parallel batch
    let ppq_par = pressure_ppq(&q, ncol, nlev, &ak, &bk, &ps, &p_levels).unwrap();
    let ppt_par = pressure_ppt(&t, ncol, nlev, &ak, &bk, &ps, &p_levels).unwrap();
    let (ppu_par, ppv_par) = pressure_ppuv(&u, &v, ncol, nlev, &ak, &bk, &ps, &p_levels).unwrap();
    let ap_par = apache_column_pressure_tuvq(
        ncol,
        nlev,
        nout,
        &t,
        &u,
        &v,
        &q,
        &ak,
        &bk,
        &ps,
        &targets,
        Some(&target_ps),
        true,
    )
    .unwrap();
    let eta_par = eta_pressures(&ak, &bk, &ps, &[1.0, 8.0, 16.0]).unwrap();
    let th_par = pplteta(&t, Some(&q), ncol, nlev, &ak, &bk, &ps, &[310.0, 350.0]).unwrap();
    let hao_par = height_above_orography_pressures(
        &t,
        Some(&q),
        ncol,
        nlev,
        &ak,
        &bk,
        &ps,
        &orog,
        &[0.0, 2000.0, 8000.0],
    )
    .unwrap();
    let pv_par =
        potential_vorticity_pressures(&pv, ncol, nlev, &ak, &bk, &ps, &cor, &[2.0e-6, 4.0e-6])
            .unwrap();

    // Verify sample columns across multiple tiles (0, 255, 256, 511, 599) against ncol=1 serial runs
    for &j in &[0usize, 255, 256, 511, 599] {
        let r = j * nlev..(j + 1) * nlev;
        let ro4 = j * nout..(j + 1) * nout;
        let q1 = pressure_ppq(&q[r.clone()], 1, nlev, &ak, &bk, &ps[j..=j], &p_levels).unwrap();
        let t1 = pressure_ppt(&t[r.clone()], 1, nlev, &ak, &bk, &ps[j..=j], &p_levels).unwrap();
        let (u1, v1) =
            pressure_ppuv(&u[r.clone()], &v[r.clone()], 1, nlev, &ak, &bk, &ps[j..=j], &p_levels)
                .unwrap();
        let ap1 = apache_column_pressure_tuvq(
            1,
            nlev,
            nout,
            &t[r.clone()],
            &u[r.clone()],
            &v[r.clone()],
            &q[r.clone()],
            &ak,
            &bk,
            &ps[j..=j],
            &p_levels,
            Some(&target_ps[j..=j]),
            true,
        )
        .unwrap();
        let eta1 = eta_pressures(&ak, &bk, &ps[j..=j], &[1.0, 8.0, 16.0]).unwrap();
        let th1 = pplteta(
            &t[r.clone()],
            Some(&q[r.clone()]),
            1,
            nlev,
            &ak,
            &bk,
            &ps[j..=j],
            &[310.0, 350.0],
        )
        .unwrap();
        let hao1 = height_above_orography_pressures(
            &t[r.clone()],
            Some(&q[r.clone()]),
            1,
            nlev,
            &ak,
            &bk,
            &ps[j..=j],
            &orog[j..=j],
            &[0.0, 2000.0, 8000.0],
        )
        .unwrap();
        let pv1 = potential_vorticity_pressures(
            &pv[r],
            1,
            nlev,
            &ak,
            &bk,
            &ps[j..=j],
            &cor[j..=j],
            &[2.0e-6, 4.0e-6],
        )
        .unwrap();

        assert_eq!(&ppq_par[ro4.clone()], &q1[..], "ppq tile determinism col {j}");
        assert_eq!(&ppt_par[ro4.clone()], &t1[..], "ppt tile determinism col {j}");
        assert_eq!(&ppu_par[ro4.clone()], &u1[..], "ppu tile determinism col {j}");
        assert_eq!(&ppv_par[ro4.clone()], &v1[..], "ppv tile determinism col {j}");
        assert_eq!(&ap_par.temperature[ro4.clone()], &ap1.temperature[..], "apache T col {j}");
        assert_eq!(&ap_par.u[ro4.clone()], &ap1.u[..], "apache U col {j}");
        assert_eq!(&ap_par.v[ro4.clone()], &ap1.v[..], "apache V col {j}");
        assert_eq!(&ap_par.q[ro4], &ap1.q[..], "apache Q col {j}");
        assert_eq!(&eta_par[j * 3..(j + 1) * 3], &eta1[..], "eta col {j}");
        assert_eq!(&th_par[j * 2..(j + 1) * 2], &th1[..], "theta col {j}");
        assert_eq!(&hao_par[j * 3..(j + 1) * 3], &hao1[..], "hao col {j}");
        assert_eq!(&pv_par[j * 2..(j + 1) * 2], &pv1[..], "pv col {j}");
    }
}

#[test]
fn test_apache_lescale_target_ps_greater_than_ps_uses_cy49r1_moist_zre() {
    // When target_ps > ps and target_p lies in (ps, target_ps), FPVIEW sets w = 0 (System ESCALE)
    // and target_p is strictly ABOVE System ESCALE's surface (interior PPT branch).
    // OpenIFS CY49R1 gprcp.F90:276 sets LTHERMACT = SETDEFAULTL(.TRUE., LDTHERMACT),
    // so apache.F90:466 computes moist ZRE = RD + (RV - RD) * q (matching System 1 PR1).
    let (ak, bk) = ifs_like_ab(10);
    let ps = [90000.0];
    let target_ps = [96000.0];
    let mut t = vec![0.0; 10];
    let mut u = vec![0.0; 10];
    let mut v = vec![0.0; 10];
    let mut q_moist = vec![0.0; 10];
    for k in 0..10 {
        let f = (k as f64) / 9.0;
        t[k] = 215.0 + 75.0 * f;
        u[k] = 25.0 * (1.0 - f);
        v[k] = -5.0 * f;
        q_moist[k] = 0.015 * f.powi(2);
    }
    let q_dry = vec![0.0; 10];
    // Target at 92000 Pa lies strictly between ps (90000) and target_ps (96000): w = 0, interior in ESCALE
    let targets = [50000.0, 92000.0, 99000.0];

    let res_moist = apache_column_pressure_tuvq(
        1, 10, 3, &t, &u, &v, &q_moist, &ak, &bk, &ps, &targets, Some(&target_ps), true,
    )
    .unwrap();
    let res_dry = apache_column_pressure_tuvq(
        1, 10, 3, &t, &u, &v, &q_dry, &ak, &bk, &ps, &targets, Some(&target_ps), true,
    )
    .unwrap();

    // At 92000 Pa (interior in ESCALE), moist ZRE & moist PKAPA1 produce a physical ~0.01-0.2 K
    // shift relative to dry air, while winds (U, V) are independent of moisture.
    assert_close(res_moist.u[1], res_dry.u[1], 1e-12, "lescale U independent of q");
    assert_close(res_moist.v[1], res_dry.v[1], 1e-12, "lescale V independent of q");
    assert!(
        (res_moist.temperature[1] - res_dry.temperature[1]).abs() > 1e-3,
        "CY49R1 moist ESCALE temperature must reflect moist ZRE/kappa"
    );
    assert!(res_moist.temperature.iter().all(|x| x.is_finite() && *x > 180.0 && *x < 340.0));
}
