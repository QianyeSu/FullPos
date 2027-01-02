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

use fullpos_core::constants::{RATM, RCPD, RCPV, RD, RDTDZ1, RETV, RG, RHYDR0, RKAPPA, RTT, RV};
use fullpos_vertical::{
    apache_pressure_interpolate, apache_pressure_interpolate_slices, apache_remap_927,
    apache_remap_927_strided, column_pressure_ppgeop, column_pressure_ppgeop_with_config_slices,
    column_pressure_ppq, column_pressure_ppq_slices, column_pressure_ppt,
    column_pressure_ppt_with_config_slices, column_pressure_ppuv, column_pressure_ppuv_slices,
    column_pressure_ppvvel, convert_vertical_velocity, convert_vertical_velocity_hybrid,
    ctstar_point, diagnose_msl, diagnose_potential_vorticity, diagnose_srh_geopotential,
    diagnose_srh_hybrid, diagnose_tropopause_hybrid, diagnose_tropopause_pressure, eta_pressures,
    foealfa, foew, folh, foqs, fpcica, fpcica_hybrid, fpcincape_with_config_and_bounds, fpps_raw,
    fpps_terrain_ps_strided, fpsrh, fpstrmm, fpview, fpview_weights, gpgeo, gphpre,
    gphpre_with_laprxpk, gppvo_with_gradients, gprcp, gprcp_kappa, gprh, gprh_hybrid, gptet,
    height_above_orography_pressures, height_above_sea_pressures, hybrid_pressure_ppq,
    hybrid_pressure_ppt, hybrid_pressure_ppuv, is_identity_hybrid_grid, isrchflt, lescale,
    model_level, potential_vorticity_pressures, pp2dint, ppflev, ppgeop, ppinit, ppleta, pplteta,
    ppltp_full, ppltw, pppmer, pppmer_batch, ppsta_full, ppt_old, ppthpw, ppthpw_hybrid,
    ppthpw_point, pressure_ppgeop, pressure_ppq, pressure_ppt, pressure_ppuv, pressure_ppvvel,
    saturation_vapor_pressure, seapre, seapre_batch, seapre_hybrid, temperature_pressures,
    theta_pressures, troplev, ApacheConfig, ApacheTarget, CapeBounds, CapeConfig, StormMotionMode,
    StreamingCapeCinAccumulator, ThermodynamicConstants,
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
    // Zero-top hybrid levels (IFIRST == 2): alph[0] == RHYDR0 = ln(2), surface bk[nlev] == 1.0
    let ak = [0.0, 20000.0, 60000.0, 0.0];
    let bk = [0.0, 0.0, 0.0, 1.0];
    let ps = [90000.0, 95000.0];

    let h_mid = gphpre(&ak, &bk, &ps).unwrap();
    // Surface half-level equals ak[nlev] + bk[nlev] * ps (== ps when ak[nlev]=0, bk[nlev]=1)
    assert_close(h_mid.presh[3], 90000.0, 1e-12, "col0 presh[nlev]");
    assert_close(h_mid.presh[7], 95000.0, 1e-12, "col1 presh[nlev]");

    // Pure-pressure subset (bk[nlev] == 0.0): presh[nlev] preserves ak[nlev] (100000.0), not ps
    let ak_sub = [0.0, 20000.0, 60000.0, 100000.0];
    let bk_sub = [0.0, 0.0, 0.0, 0.0];
    let h_sub = gphpre(&ak_sub, &bk_sub, &ps).unwrap();
    assert_close(h_sub.presh[3], 100000.0, 1e-12, "subset col0 presh[nlev]");
    assert_close(h_sub.presh[7], 100000.0, 1e-12, "subset col1 presh[nlev]");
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
    assert_eq!(
        th_dry, th_zero,
        "dry gptet must be bit-identical to q=0 moist gptet"
    );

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
            assert_close(
                diag.theta[j * nlev + k],
                theta_target[k],
                1e-12,
                "gppvo theta",
            );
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
        let expected_pv = -(vort[j * nlev + 1] + cor[j]) * ztetaz + zvz * th_l[j * nlev + 1]
            - zuz * th_m[j * nlev + 1];
        assert_close(
            diag.pv[j * nlev + 1],
            expected_pv,
            1e-15,
            "gppvo interior PV",
        );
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
        assert_close(
            diag32.theta[i] as f64,
            diag.theta[i],
            1e-4,
            "gppvo f32 theta",
        );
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

    // Sample pressures spanning VP00=101325 Pa surface (layer 1) through mesosphere/above (layer 9)
    let pressures = [
        101325.0,
        50000.0,
        22632.844165641865,
        10000.0,
        3000.0,
        500.0,
        80.0,
        20.0,
        5.0,
        1.0,
        0.2,
    ];
    let (temps, geops) = ppsta_full(&pressures).unwrap();
    assert_close(temps[0], 288.15, 1e-12, "ICAO VP00 surface T");
    assert_close(geops[0], 0.0, 1e-8, "ICAO VP00 surface phi");
    assert_close(
        temps[3],
        216.65,
        1e-12,
        "ICAO isothermal lower stratosphere T",
    );
    // Geopotential increases strictly monotonically as pressure decreases
    for i in 1..pressures.len() {
        assert!(temps[i].is_finite() && temps[i] > 150.0 && temps[i] < 320.0);
        assert!(
            geops[i] > geops[i - 1],
            "ICAO geopotential monotonic at idx {i}"
        );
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
    assert!(
        phi[3] < orog[0],
        "underground target pressure has geopotential below orography"
    );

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
    assert_eq!(
        ml_id, vals,
        "model_level identity copy must be bit-for-bit exact"
    );
    assert_eq!(
        hq_id, vals,
        "hybrid_pressure_ppq CDCONF='M' must be bit-for-bit exact"
    );
    assert_eq!(
        ht_id, vals,
        "hybrid_pressure_ppt CDCONF='M' must be bit-for-bit exact"
    );
    assert_eq!(
        hu_id, u,
        "hybrid_pressure_ppuv CDCONF='M' u must be bit-for-bit exact"
    );
    assert_eq!(
        hv_id, v,
        "hybrid_pressure_ppuv CDCONF='M' v must be bit-for-bit exact"
    );

    // Distinct target hybrid grid (matches tests/test_vertical.py:517)
    let target_ak = [20000.0, 40000.0, 90000.0];
    let target_bk = [0.0, 0.0, 0.0];
    assert!(!is_identity_hybrid_grid(&ak, &bk, &target_ak, &target_bk));
    assert!(model_level(&vals, 2, 3, &ak, &bk, &target_ak, &target_bk).is_err());

    let simple_vals = [1.0, 2.0, 3.0, 10.0, 20.0, 30.0];
    let hq =
        hybrid_pressure_ppq(&simple_vals, 2, 3, &ak, &bk, &ps, &target_ak, &target_bk).unwrap();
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
    assert!(
        p_iso[0] < p_iso[1],
        "colder isotherm lies at lower pressure than warmer isotherm"
    );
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
    assert_close(
        geo_inv[0],
        70000.0,
        1e-9,
        "ppltw selects upper crossing in inversion",
    );

    // 4. MAX(PXGEO, 0.0) clamp when target_temp exceeds all column temperatures (extrapolated below 0)
    let pgeo_low = [30000.0, 20000.0, 10000.0, 1000.0];
    let pt_cold = [220.0, 230.0, 240.0, 250.0];
    let geo_clamp = ppltw(&pgeo_low, &pt_cold, 1, 4, 350.0).unwrap();
    assert_close(
        geo_clamp[0],
        0.0,
        1e-15,
        "ppltw MAX(PXGEO, 0.0) non-negative clamp",
    );

    // 5. Subfreezing column (T < 273.15 K everywhere) extrapolates from near-surface NLEXTRAP
    // rather than TOA, so PXGEO is clamped to 0.0 and temperature_pressures returns surface pressure ps.
    let ak_subf = [0.0, 5000.0, 20000.0, 50000.0, 0.0];
    let bk_subf = [0.0, 0.0, 0.0, 0.0, 1.0];
    let ps_subf = [82500.0];
    let temp_subf = [208.0, 215.0, 232.0, 250.0];
    let p_subf =
        temperature_pressures(&temp_subf, 1, 4, &ak_subf, &bk_subf, &ps_subf, &[273.15]).unwrap();
    assert_close(
        p_subf[0],
        82500.0,
        1e-9,
        "subfreezing column clamps freezing level pressure to ps",
    );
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
    let pst = [
        ctstar_point(temp[9], ps[0], h.presf[9], orog[0]).0,
        ctstar_point(temp[19], ps[1], h.presf[19], orog[1]).0,
    ];
    let raw = fpps_raw(
        &geo.phi_half,
        &out_geop,
        &temp,
        &[RD; 20],
        &h.presh,
        &pst,
        2,
        10,
        2,
    )
    .unwrap();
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
    assert!(
        p_iso[0] > p_fold[0],
        "ldisopv multi-step search skips isolated PV pocket"
    );
}

#[test]
fn test_target_eta_pressures_and_validation() {
    // Matches tests/test_vertical.py:601
    let ak = [0.0, 20000.0, 60000.0, 0.0];
    let bk = [0.0, 0.0, 0.0, 1.0];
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
    let targets = [
        25000.0, 50000.0, 85000.0, 96000.0, 25000.0, 50000.0, 80000.0, 90000.0,
    ];

    // Dry q=0, lescale=false must match column_pressure_pp{t,uv,q} bit-closely!
    let res_dry = apache_pressure_interpolate(
        2, 4, 4, &t, &u, &v, &q_zero, &ak, &bk, &ps, &targets, None, false,
    )
    .unwrap();
    let t_ref = column_pressure_ppt(&t, 2, 4, 4, &ak, &bk, &ps, &targets).unwrap();
    let (u_ref, v_ref) = column_pressure_ppuv(&u, &v, 2, 4, 4, &ak, &bk, &ps, &targets).unwrap();
    let q_ref = column_pressure_ppq(&q_zero, 2, 4, 4, &ak, &bk, &ps, &targets).unwrap();
    for i in 0..8 {
        assert_close(
            res_dry.temperature[i],
            t_ref[i],
            1e-11,
            "apache dry T == ppt",
        );
        assert_close(res_dry.u[i], u_ref[i], 1e-11, "apache dry U == ppuv");
        assert_close(res_dry.v[i], v_ref[i], 1e-11, "apache dry V == ppuv");
        assert_close(res_dry.q[i], q_ref[i], 1e-12, "apache dry Q == ppq");
    }

    // Moist LESCALE with distinct target_ps:
    // Upper targets (< min(ps, target_ps)) get w = 1.0 (System 1),
    // Near-surface target (96000 > target_ps[0]=94000) gets w = 0.0 (System ESCALE)!
    let res_no_ls = apache_pressure_interpolate(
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
    let res_ls = apache_pressure_interpolate(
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
    assert_close(
        res_ls.temperature[0],
        res_no_ls.temperature[0],
        1e-12,
        "lescale upper T unchanged",
    );
    assert_close(
        res_ls.u[0],
        res_no_ls.u[0],
        1e-12,
        "lescale upper U unchanged",
    );
    // Level 3 (960 hPa > target_ps 940 hPa) has w == 0.0 -> differs from non-lescale!
    assert!(
        (res_ls.temperature[3] - res_no_ls.temperature[3]).abs() > 1e-2,
        "lescale must alter below-target-ps temperature"
    );

    // fpview_weights smooth Hermite check (pdpblc = 20000 Pa) & lescale & fpview mask
    let w_smooth = fpview_weights(
        &[100000.0],
        &[95000.0],
        &[60000.0, 77500.0, 95000.0],
        20000.0,
        1,
        3,
    )
    .unwrap();
    assert_close(w_smooth[0], 1.0, 1e-15, "fpview above PBL == 1.0");
    assert!(
        w_smooth[1] > 0.0 && w_smooth[1] < 1.0,
        "fpview inside PBL smooth in (0,1)"
    );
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
    let res32 = apache_pressure_interpolate(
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
        assert_close(
            res32.temperature[i] as f64,
            res_ls.temperature[i],
            1e-4,
            "apache f32 T",
        );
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
    let ap_par = apache_pressure_interpolate(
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
        let (u1, v1) = pressure_ppuv(
            &u[r.clone()],
            &v[r.clone()],
            1,
            nlev,
            &ak,
            &bk,
            &ps[j..=j],
            &p_levels,
        )
        .unwrap();
        let ap1 = apache_pressure_interpolate(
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

        assert_eq!(
            &ppq_par[ro4.clone()],
            &q1[..],
            "ppq tile determinism col {j}"
        );
        assert_eq!(
            &ppt_par[ro4.clone()],
            &t1[..],
            "ppt tile determinism col {j}"
        );
        assert_eq!(
            &ppu_par[ro4.clone()],
            &u1[..],
            "ppu tile determinism col {j}"
        );
        assert_eq!(
            &ppv_par[ro4.clone()],
            &v1[..],
            "ppv tile determinism col {j}"
        );
        assert_eq!(
            &ap_par.temperature[ro4.clone()],
            &ap1.temperature[..],
            "apache T col {j}"
        );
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

    let res_moist = apache_pressure_interpolate(
        1,
        10,
        3,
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
    let res_dry = apache_pressure_interpolate(
        1,
        10,
        3,
        &t,
        &u,
        &v,
        &q_dry,
        &ak,
        &bk,
        &ps,
        &targets,
        Some(&target_ps),
        true,
    )
    .unwrap();

    // At 92000 Pa (interior in ESCALE), moist ZRE & moist PKAPA1 produce a physical ~0.01-0.2 K
    // shift relative to dry air, while winds (U, V) are independent of moisture.
    assert_close(
        res_moist.u[1],
        res_dry.u[1],
        1e-12,
        "lescale U independent of q",
    );
    assert_close(
        res_moist.v[1],
        res_dry.v[1],
        1e-12,
        "lescale V independent of q",
    );
    assert!(
        (res_moist.temperature[1] - res_dry.temperature[1]).abs() > 1e-3,
        "CY49R1 moist ESCALE temperature must reflect moist ZRE/kappa"
    );
    assert!(res_moist
        .temperature
        .iter()
        .all(|x| x.is_finite() && *x > 180.0 && *x < 340.0));
}

// ===========================================================================
// 6. OpenIFS CY49R1 POS Classic Diagnostics (`PPGEOP`, `PPPMER`, `GPRH`)
// ===========================================================================

#[test]
fn test_ppgeop_hydrostatic_consistency_moist_extrap_and_f32() {
    let nlev = 64;
    let (ak, bk) = ifs_like_ab(nlev);
    let ps = [101325.0_f64, 82000.0_f64];
    let orog = [0.0_f64, 1700.0 * RG];
    let p_levels = [
        15000.0, 30000.0, 50000.0, 70000.0, 82000.0, 101325.0, 105000.0,
    ];

    // 1. Exact continuous ICAO tropospheric/stratospheric continuity:
    //    No jump across the 226.32 hPa tropopause! Check hydrostatic round-trip with FPPS (height_above_sea):
    let h = gphpre(&ak, &bk, &ps).unwrap();
    let t_iso = 260.0_f64;
    let temp_iso = vec![t_iso; 2 * nlev];
    let p_has = height_above_sea_pressures(
        &temp_iso,
        None,
        2,
        nlev,
        &ak,
        &bk,
        &ps,
        &orog,
        &[2000.0, 6000.0, 12000.0],
    )
    .unwrap();
    let gh_roundtrip = column_pressure_ppgeop(
        &temp_iso, None, 2, nlev, 3, &ak, &bk, &ps, &orog, &p_has, true,
    )
    .unwrap();
    for j in 0..2 {
        assert_close(
            gh_roundtrip[j * 3],
            2000.0,
            1.5,
            "PPGEOP/FPPS round-trip 2 km",
        );
        assert_close(
            gh_roundtrip[j * 3 + 1],
            6000.0,
            2.5,
            "PPGEOP/FPPS round-trip 6 km",
        );
        assert_close(
            gh_roundtrip[j * 3 + 2],
            12000.0,
            4.0,
            "PPGEOP/FPPS round-trip 12 km (above tropopause)",
        );
    }

    // 2. Isothermal dry atmosphere (T = 260 K) on L64:
    //    Hydrostatic law gives dz/d(ln p) == -R_d * T across BOTH troposphere AND tropopause (150-820 hPa)!
    let z_dry = pressure_ppgeop(
        &temp_iso, None, 2, nlev, &ak, &bk, &ps, &orog, &p_levels, false,
    )
    .unwrap();
    let gh_dry = pressure_ppgeop(
        &temp_iso, None, 2, nlev, &ak, &bk, &ps, &orog, &p_levels, true,
    )
    .unwrap();

    // Check exact z / RG == gh
    for i in 0..z_dry.len() {
        assert_close(gh_dry[i], z_dry[i] / RG, 1e-11, "ppgeop gh == z / RG");
    }

    // Check hydrostatic consistency d(z)/d(ln p) ≈ -R_d * T for interior levels (within 0.15% on L64)
    for k in 0..4 {
        let dz = z_dry[k + 1] - z_dry[k];
        let dlnp = (p_levels[k + 1] / p_levels[k]).ln();
        let expected_slope = -RD * t_iso;
        let rel_err = (dz / dlnp - expected_slope).abs() / expected_slope.abs();
        assert!(
            rel_err < 1.5e-3,
            "isothermal dry dz/d(ln p) rel_err={rel_err:.3e} at layer {k}"
        );
    }
    // At exact surface pressure: z(ps) == orog
    assert_close(z_dry[5], orog[0], 1e-9, "col 0 z(ps) == orog");
    assert_close(
        z_dry[p_levels.len() + 4],
        orog[1],
        1e-9,
        "col 1 z(ps) == orog",
    );

    // Below surface (p > ps): geopotential drops below orography via ECMWF lapse-rate extrapolation
    assert!(
        z_dry[6] < orog[0],
        "col 0 underground pressure 1050 hPa must give z < orog: {}",
        z_dry[6]
    );
    assert!(
        z_dry[p_levels.len() + 6] < orog[1],
        "col 1 underground pressure 1050 hPa must give z < orog: {}",
        z_dry[p_levels.len() + 6]
    );

    // 3. Moist atmosphere (constant q = 0.012 kg/kg):
    //    Effective R = RD + (RV - RD) * q -> dz/d(ln p) ≈ -R_moist * T,
    //    and moist-minus-dry difference cancels ICAO discretization error cleanly!
    let q_val = 0.012_f64;
    let q_const = vec![q_val; 2 * nlev];
    let z_moist = pressure_ppgeop(
        &temp_iso,
        Some(&q_const),
        2,
        nlev,
        &ak,
        &bk,
        &ps,
        &orog,
        &p_levels,
        false,
    )
    .unwrap();
    let r_moist = RD + (RV - RD) * q_val;
    for k in 0..4 {
        let dz = z_moist[k + 1] - z_moist[k];
        let dlnp = (p_levels[k + 1] / p_levels[k]).ln();
        let expected_slope = -r_moist * t_iso;
        let rel_err = (dz / dlnp - expected_slope).abs() / expected_slope.abs();
        assert!(
            rel_err < 1.5e-3,
            "isothermal moist dz/d(ln p) rel_err={rel_err:.3e} at layer {k}"
        );
        // Virtual-temperature moisture increment cancels T_icao identically in the departure!
        let d_moist_diff = (z_moist[k + 1] - z_dry[k + 1]) - (z_moist[k] - z_dry[k]);
        let expected_diff = -(RV - RD) * q_val * t_iso * dlnp;
        assert_close(
            d_moist_diff,
            expected_diff,
            0.5,
            "moist-dry virtual temperature geopotential increment",
        );
        assert!(
            z_moist[k] > z_dry[k],
            "moist virtual warmth increases geopotential aloft"
        );
    }

    // 4. Exact match between pressure_ppgeop and column_pressure_ppgeop on tiled targets
    let targets: Vec<f64> = (0..2).flat_map(|_| p_levels.iter().copied()).collect();
    let z_col = column_pressure_ppgeop(
        &temp_iso,
        Some(&q_const),
        2,
        nlev,
        p_levels.len(),
        &ak,
        &bk,
        &ps,
        &orog,
        &targets,
        false,
    )
    .unwrap();
    assert_eq!(
        z_moist, z_col,
        "column_pressure_ppgeop must match pressure_ppgeop bit-for-bit on constant targets"
    );

    // 5. Consistency with GPGEO phi_full on L64 (within O(1/nlev^2) ICAO discretization tolerance)
    let r_vec = vec![r_moist; 2 * nlev];
    let geo = gpgeo(&temp_iso, &r_vec, &h, &orog).unwrap();
    let z_at_full = column_pressure_ppgeop(
        &temp_iso,
        Some(&q_const),
        2,
        nlev,
        nlev,
        &ak,
        &bk,
        &ps,
        &orog,
        &h.presf,
        false,
    )
    .unwrap();
    for k in 4..(nlev - 1) {
        let rel = (z_at_full[k] - geo.phi_full[k]).abs() / geo.phi_full[k].abs().max(1.0);
        assert!(
            rel < 1e-3,
            "ppgeop at model full-level pressures agrees with gpgeo phi_full: rel={rel:.3e} at k={k}"
        );
    }

    // 6. f32 vs f64 parity
    let temp32: Vec<f32> = temp_iso.iter().map(|&x| x as f32).collect();
    let q32: Vec<f32> = q_const.iter().map(|&x| x as f32).collect();
    let z_f32 = pressure_ppgeop(
        &temp32,
        Some(&q32),
        2,
        nlev,
        &ak,
        &bk,
        &ps,
        &orog,
        &p_levels,
        false,
    )
    .unwrap();
    for i in 0..z_moist.len() {
        let rel = (z_f32[i] as f64 - z_moist[i]).abs() / z_moist[i].abs().max(1.0);
        assert!(
            rel < 1e-5,
            "ppgeop f32/f64 relative parity {rel:.3e} at idx {i}"
        );
    }
}

#[test]
fn test_pppmer_msl_qnh_ctstar_and_f32() {
    // Regimes:
    // 0: sea level (z_s = 0 -> exact ps)
    // 1: tiny orography (|z_s| < 0.001 -> exact ps)
    // 2: normal plateau (z_s = 1500 m, T* = 275 K)
    // 3: cold Antarctic plateau (z_s = 3000 m, T* = 235 K < 255 K)
    // 4: hot desert highland (z_s = 1200 m, T* = 305 K > 290.5 K)
    // 5: depression below sea level (z_s = -400 m, T* = 295 K -> msl < ps)
    let ps = [101325.0, 100500.0, 84500.0, 68000.0, 88000.0, 106000.0];
    let orog = [
        0.0,
        5.0e-4,
        1500.0 * RG,
        3000.0 * RG,
        1200.0 * RG,
        -400.0 * RG,
    ];
    let t_star = [288.15, 285.0, 275.0, 235.0, 305.0, 295.0];

    let msl = diagnose_msl(&ps, &orog, &t_star, None, None, false).unwrap();
    let msl_batch = pppmer_batch(&ps, &orog, &t_star, None, None, false).unwrap();
    assert_eq!(msl, msl_batch);

    // Exact ps at z_s = 0 and |z_s| < 0.001
    assert_eq!(msl[0], ps[0], "PPPMER at z_s == 0 must equal ps exactly");
    assert_eq!(
        msl[1], ps[1],
        "PPPMER at |z_s| < 0.001 must equal ps exactly"
    );
    // Positive elevation increases reduced sea-level pressure; depression reduces it
    assert!(msl[2] > ps[2] && msl[2] > 98000.0 && msl[2] < 105000.0);
    assert!(msl[3] > ps[3] && msl[3] > 90000.0 && msl[3] < 120000.0);
    assert!(msl[4] > ps[4] && msl[4] > 98000.0 && msl[4] < 106000.0);
    assert!(msl[5] < ps[5], "below-sea-level basin has msl < ps");

    // Cross-check scalar pppmer equivalence with explicit t0 = t_star + DTDZ * orog / g
    for i in 0..ps.len() {
        let t0 = t_star[i] + (0.0065 / RG) * orog[i];
        let ref_val = pppmer(&[ps[i]], &[orog[i]], &[t_star[i]], &[t0]).unwrap()[0];
        assert_close(msl[i], ref_val, 1e-12, "diagnose_msl matches scalar pppmer");
    }

    // QNH mode (LDQNH = true)
    let qnh = diagnose_msl(&ps, &orog, &t_star, None, None, true).unwrap();
    assert_eq!(qnh[0], ps[0], "QNH at z_s == 0 equals ps");
    assert!(
        qnh[2] > ps[2] && (qnh[2] - msl[2]).abs() > 1.0,
        "QNH uses ICAO lapse regime"
    );

    // CTSTAR path via bottom_level_pressure
    let p_bot: Vec<f64> = ps.iter().map(|&p| p * 0.996).collect();
    let msl_ct = diagnose_msl(&ps, &orog, &t_star, None, Some(&p_bot), false).unwrap();
    for i in 0..ps.len() {
        let (ptstar, pt0) = ctstar_point(t_star[i], ps[i], p_bot[i], orog[i]);
        let ref_val = pppmer(&[ps[i]], &[orog[i]], &[ptstar], &[pt0]).unwrap()[0];
        assert_close(msl_ct[i], ref_val, 1e-12, "CTSTAR + PPPMER exact match");
    }

    // f32 parity
    let ps32: Vec<f32> = ps.iter().map(|&x| x as f32).collect();
    let orog32: Vec<f32> = orog.iter().map(|&x| x as f32).collect();
    let ts32: Vec<f32> = t_star.iter().map(|&x| x as f32).collect();
    let msl32 = diagnose_msl(&ps32, &orog32, &ts32, None, None, false).unwrap();
    for i in 0..ps.len() {
        assert_close(msl32[i] as f64, msl[i], 5e-2, "PPPMER f32/f64 parity");
    }
}

#[test]
fn test_gprh_saturation_water_ice_clip_hybrid_and_f32() {
    // 1. FOEALFA mixed-phase weighting boundaries
    assert_close(
        foealfa(RTT + 5.0),
        1.0,
        1e-15,
        "warm liquid phase alpha == 1",
    );
    assert_close(foealfa(RTT), 1.0, 1e-15, "triple point alpha == 1");
    assert_close(
        foealfa(RTT - 23.0),
        0.0,
        1e-15,
        "ice threshold (RTT-23) alpha == 0",
    );
    assert_close(foealfa(RTT - 40.0), 0.0, 1e-15, "cold ice phase alpha == 0");
    // Midpoint RTT - 11.5 K -> ((11.5)/23)^2 = 0.25
    assert_close(
        foealfa(RTT - 11.5),
        0.25,
        1e-15,
        "mixed-phase midpoint alpha == 0.25",
    );

    // 2. Exact saturation inversion across liquid, mixed-phase, and ice temperatures:
    //    Given es = saturation_vapor_pressure(T, water_only), solving
    //    RH = (p * q * (RETV + 1)) / ((1 + RETV * q) * es) == 1.0 gives
    //    q_sat = es / (p * (RETV + 1) - RETV * es).
    let temps = [295.0_f64, 273.16, 261.66, 235.0];
    let p_1d = [100000.0_f64, 85000.0, 60000.0, 30000.0];
    let mut q_sat_mixed = [0.0_f64; 4];
    let mut q_sat_water = [0.0_f64; 4];
    for k in 0..4 {
        let es_m = saturation_vapor_pressure(temps[k], false);
        let es_w = saturation_vapor_pressure(temps[k], true);
        q_sat_mixed[k] = es_m / (p_1d[k] * (RETV + 1.0) - RETV * es_m);
        q_sat_water[k] = es_w / (p_1d[k] * (RETV + 1.0) - RETV * es_w);
    }
    // Over ice (235 K), es_ice < es_water
    assert!(saturation_vapor_pressure(235.0, false) < saturation_vapor_pressure(235.0, true));

    let rh_m = gprh(
        &temps,
        &q_sat_mixed,
        &p_1d,
        1,
        4,
        true,
        false,
        false,
        0.0,
        1.0,
    )
    .unwrap();
    let rh_w = gprh(
        &temps,
        &q_sat_water,
        &p_1d,
        1,
        4,
        true,
        true,
        false,
        0.0,
        1.0,
    )
    .unwrap();
    for k in 0..4 {
        assert_close(rh_m[k], 1.0, 1e-14, "exact mixed saturation RH == 1");
        assert_close(rh_w[k], 1.0, 1e-14, "exact water-only saturation RH == 1");
    }
    // Same q at 235 K gives HIGHER RH wrt ice/mixed than wrt supercooled liquid water
    let rh_cold_m = gprh(
        &temps,
        &q_sat_mixed,
        &p_1d,
        1,
        4,
        true,
        false,
        false,
        0.0,
        1.0,
    )
    .unwrap();
    let rh_cold_w = gprh(
        &temps,
        &q_sat_mixed,
        &p_1d,
        1,
        4,
        true,
        true,
        false,
        0.0,
        1.0,
    )
    .unwrap();
    assert!(
        rh_cold_m[3] > rh_cold_w[3] + 0.1,
        "RH over ice exceeds RH over water at 235 K"
    );

    // 3. Clipping vs unclipped supersaturation and negative humidity
    let q_ext = [
        -0.001,
        0.5 * q_sat_mixed[1],
        1.25 * q_sat_mixed[2],
        1.5 * q_sat_mixed[3],
    ];
    let rh_unclipped = gprh(&temps, &q_ext, &p_1d, 1, 4, true, false, false, 0.0, 1.0).unwrap();
    let rh_clipped = gprh(&temps, &q_ext, &p_1d, 1, 4, true, false, true, 0.0, 1.0).unwrap();
    assert!(rh_unclipped[0] < 0.0);
    assert!(rh_unclipped[2] > 1.2);
    assert_eq!(rh_clipped[0], 0.0, "clip clamps negative RH to 0");
    assert_close(
        rh_clipped[1],
        rh_unclipped[1],
        1e-15,
        "interior RH unaffected by clip",
    );
    assert_eq!(rh_clipped[2], 1.0, "clip clamps supersaturated RH to 1");
    assert_eq!(rh_clipped[3], 1.0);

    // 4. gprh_hybrid matches gprh with GPHPRE full-level pressures bit-for-bit
    let (ak, bk) = ifs_like_ab(6);
    let ps = [101325.0, 88000.0];
    let t_hyb = [
        215.0, 230.0, 250.0, 268.0, 280.0, 290.0, 210.0, 228.0, 248.0, 265.0, 276.0, 284.0,
    ];
    let q_hyb = [
        1e-5, 5e-5, 5e-4, 2e-3, 6e-3, 1.1e-2, 1e-5, 4e-5, 4e-4, 1.8e-3, 5e-3, 9e-3,
    ];
    let h = gphpre(&ak, &bk, &ps).unwrap();
    let rh_from_p2d = gprh(&t_hyb, &q_hyb, &h.presf, 2, 6, false, false, true, 0.0, 1.0).unwrap();
    let rh_from_hyb =
        gprh_hybrid(&t_hyb, &q_hyb, 2, 6, &ak, &bk, &ps, false, true, 0.0, 1.0).unwrap();
    assert_eq!(
        rh_from_p2d, rh_from_hyb,
        "gprh_hybrid must match gprh(gphpre.presf) bit-for-bit"
    );

    // 5. 1D pressure broadcast matches 2D tiled pressure bit-for-bit
    let p_2d_rep: Vec<f64> = (0..2).flat_map(|_| p_1d.iter().copied()).collect();
    let t_2col = [295.0, 273.16, 261.66, 235.0, 290.0, 270.0, 255.0, 230.0];
    let q_2col = [0.01, 0.003, 0.001, 0.0001, 0.008, 0.002, 0.0008, 0.00005];
    let rh_1d = gprh(&t_2col, &q_2col, &p_1d, 2, 4, true, false, true, 0.0, 1.0).unwrap();
    let rh_2d = gprh(
        &t_2col, &q_2col, &p_2d_rep, 2, 4, false, false, true, 0.0, 1.0,
    )
    .unwrap();
    assert_eq!(
        rh_1d, rh_2d,
        "1D pressure broadcast must match 2D pressure bit-for-bit"
    );

    // 6. f32 vs f64 parity
    let t32: Vec<f32> = t_hyb.iter().map(|&x| x as f32).collect();
    let q32: Vec<f32> = q_hyb.iter().map(|&x| x as f32).collect();
    let rh32 = gprh_hybrid(&t32, &q32, 2, 6, &ak, &bk, &ps, false, true, 0.0, 1.0).unwrap();
    for i in 0..rh_from_hyb.len() {
        assert_close(
            rh32[i] as f64,
            rh_from_hyb[i],
            1e-6,
            "gprh_hybrid f32/f64 parity",
        );
    }
}

#[test]
fn test_pos_classic_parallel_tiled_determinism() {
    // 600 cols * 16 levels = 9600 >= PAR_WORK_THRESHOLD (4096) for PPGEOP & GPRH;
    // 5000 cols >= PAR_WORK_THRESHOLD for 1D PPPMER!
    let ncol = 600;
    let nlev = 16;
    let (ak, bk) = ifs_like_ab(nlev);

    let mut ps = vec![0.0; ncol];
    let mut orog = vec![0.0; ncol];
    let mut t = vec![0.0; ncol * nlev];
    let mut q = vec![0.0; ncol * nlev];
    for j in 0..ncol {
        let phase = (j as f64) * 0.041;
        ps[j] = 84000.0 + 19000.0 * (0.5 + 0.5 * phase.sin());
        orog[j] = (101325.0 - ps[j]).max(0.0) * 0.85;
        for k in 0..nlev {
            let frac = (k as f64) / ((nlev - 1) as f64);
            let idx = j * nlev + k;
            t[idx] = 210.0 + 80.0 * frac + 2.5 * (phase + frac).cos();
            q[idx] = 0.012 * frac.powi(3);
        }
    }

    let p_levels = [20000.0, 50000.0, 85000.0, 102000.0];
    let nout = p_levels.len();
    let targets: Vec<f64> = (0..ncol).flat_map(|_| p_levels.iter().copied()).collect();

    let z_par = pressure_ppgeop(
        &t,
        Some(&q),
        ncol,
        nlev,
        &ak,
        &bk,
        &ps,
        &orog,
        &p_levels,
        false,
    )
    .unwrap();
    let zc_par = column_pressure_ppgeop(
        &t,
        Some(&q),
        ncol,
        nlev,
        nout,
        &ak,
        &bk,
        &ps,
        &orog,
        &targets,
        true,
    )
    .unwrap();
    let rh_par = gprh_hybrid(&t, &q, ncol, nlev, &ak, &bk, &ps, false, true, 0.0, 1.0).unwrap();

    for &j in &[0usize, 255, 256, 511, 599] {
        let r = j * nlev..(j + 1) * nlev;
        let ro = j * nout..(j + 1) * nout;
        let z1 = pressure_ppgeop(
            &t[r.clone()],
            Some(&q[r.clone()]),
            1,
            nlev,
            &ak,
            &bk,
            &ps[j..=j],
            &orog[j..=j],
            &p_levels,
            false,
        )
        .unwrap();
        let zc1 = column_pressure_ppgeop(
            &t[r.clone()],
            Some(&q[r.clone()]),
            1,
            nlev,
            nout,
            &ak,
            &bk,
            &ps[j..=j],
            &orog[j..=j],
            &p_levels,
            true,
        )
        .unwrap();
        let rh1 = gprh_hybrid(
            &t[r.clone()],
            &q[r.clone()],
            1,
            nlev,
            &ak,
            &bk,
            &ps[j..=j],
            false,
            true,
            0.0,
            1.0,
        )
        .unwrap();
        assert_eq!(
            &z_par[ro.clone()],
            &z1[..],
            "pressure_ppgeop tile determinism col {j}"
        );
        assert_eq!(
            &zc_par[ro],
            &zc1[..],
            "column_pressure_ppgeop tile determinism col {j}"
        );
        assert_eq!(&rh_par[r], &rh1[..], "gprh_hybrid tile determinism col {j}");
    }

    // 5000-column PPPMER parallel batch vs serial 1-column calls
    let n_msl = 5000;
    let ps_m: Vec<f64> = (0..n_msl)
        .map(|j| 75000.0 + 28000.0 * ((j as f64 * 0.013).sin() * 0.5 + 0.5))
        .collect();
    let orog_m: Vec<f64> = ps_m
        .iter()
        .map(|&p| (101325.0 - p).max(0.0) * 0.8)
        .collect();
    let ts_m: Vec<f64> = (0..n_msl)
        .map(|j| 245.0 + 60.0 * ((j as f64 * 0.019).cos() * 0.5 + 0.5))
        .collect();
    let msl_par = diagnose_msl(&ps_m, &orog_m, &ts_m, None, None, false).unwrap();
    for &j in &[0usize, 255, 256, 2047, 4096, 4999] {
        let m1 = diagnose_msl(
            &ps_m[j..=j],
            &orog_m[j..=j],
            &ts_m[j..=j],
            None,
            None,
            false,
        )
        .unwrap();
        assert_eq!(msl_par[j], m1[0], "PPPMER tile determinism col {j}");
    }
}

// ===========================================================================
// 7. OpenIFS CY49R1 Vertical Thermodynamic & Dynamic Diagnostics
//    (`SEAPRE`, `TROPLEV`/WMO, `PPVVEL`, `PPTHPW`, `FPCINCAPE`/`FPCICA`,
//     `FPSTRMM`/`FPSRH`/Bunkers)
// ===========================================================================

#[test]
fn test_seapre_standard_level_search() {
    // Verbatim OpenIFS CY49R1 pp_obs/seapre.F90:
    //   KPARA = KLEV; DO JLEV = KLEV, 1, -1; IF (PARA <= PSTPRE(JLEV)) KPARA = JLEV
    let pstpre = [1000.0, 10000.0, 25000.0, 50000.0, 75000.0, 100000.0];
    assert_eq!(seapre(500.0, &pstpre).unwrap(), 1, "below top -> 1");
    assert_eq!(
        seapre(1000.0, &pstpre).unwrap(),
        1,
        "exact level 1 -> 1 (PARA <= PSTPRE(1))"
    );
    assert_eq!(
        seapre(15000.0, &pstpre).unwrap(),
        3,
        "between 100 and 250 hPa -> 3"
    );
    assert_eq!(
        seapre(65000.0, &pstpre).unwrap(),
        5,
        "between 500 and 750 hPa -> 5"
    );
    assert_eq!(
        seapre(100000.0, &pstpre).unwrap(),
        6,
        "exact bottom -> nlev"
    );
    assert_eq!(
        seapre(105000.0, &pstpre).unwrap(),
        6,
        "above bottom -> nlev"
    );

    let batch = seapre_batch(&[500.0, 1000.0, 15000.0, 65000.0, 105000.0], &pstpre).unwrap();
    assert_eq!(batch, vec![1, 1, 3, 5, 6]);

    // Hybrid standard-atmosphere level search matches seapre_batch(gphpre(ps_ref).presf)
    let (ak, bk) = ifs_like_ab(30);
    let ps_ref = RATM;
    let h = gphpre(&ak, &bk, &[ps_ref]).unwrap();
    let targets = [0.65 * ps_ref, 0.50 * ps_ref, 0.20 * ps_ref];
    let hyb_idx = seapre_hybrid(&targets, &ak, &bk, Some(ps_ref)).unwrap();
    let ref_idx = seapre_batch(&targets, &h.presf).unwrap();
    assert_eq!(
        hyb_idx, ref_idx,
        "seapre_hybrid matches seapre_batch on standard GPHPRE presf"
    );
}

#[test]
fn test_troplev_and_wmo_tropopause() {
    // Construct an exact ICAO standard atmosphere on an L64 hybrid grid:
    //   Troposphere z <= 11 km: T(z) = 288.15 - 0.0065 * z  (6.5 K/km lapse rate)
    //   Stratosphere z > 11 km: T(z) = 216.65 K (isothermal, 0 K/km lapse rate)
    //   Exact WMO tropopause: z = 11,000 m, p = 226.32 hPa, T = 216.65 K.
    let nlev = 64;
    let (ak, bk) = ifs_like_ab(nlev);
    let ps = [101325.0_f64, 100000.0_f64];
    let orog = [0.0_f64, 150.0 * RG];
    let h = gphpre(&ak, &bk, &ps).unwrap();

    let mut temp = vec![0.0_f64; 2 * nlev];
    let mut q = vec![0.0_f64; 2 * nlev];
    for j in 0..2 {
        for k in 0..nlev {
            let p = h.presf[j * nlev + k];
            let (t_icao, z_icao) = if p >= 22632.06 {
                let t = 288.15 * (p / 101325.0).powf(RD * 0.0065 / RG);
                let z = (288.15 - t) / 0.0065;
                (t, z)
            } else {
                let z = 11000.0 + (RD * 216.65 / RG) * (22632.06 / p).ln();
                (216.65, z)
            };
            temp[j * nlev + k] = t_icao;
            // Stratospheric dry air (q ~ 1e-6) transitioning to humid troposphere below 250 hPa
            q[j * nlev + k] = if z_icao > 11000.0 {
                1.5e-6
            } else {
                1.0e-5 + 0.012 * ((11000.0 - z_icao) / 11000.0).powi(3)
            };
        }
    }

    // 1. WMO (1957) 2 K/km thermal tropopause (mode = 2)
    let wmo =
        diagnose_tropopause_hybrid(&temp, None, 2, nlev, &ak, &bk, &ps, Some(&orog), 2).unwrap();
    for j in 0..2 {
        assert_close(
            wmo.pressure[j],
            22632.06,
            1200.0,
            "ICAO WMO tropopause pressure",
        );
        assert_close(
            wmo.temperature[j],
            216.65,
            2.5,
            "ICAO WMO tropopause temperature",
        );
        let z_trop = wmo.geopotential.as_ref().unwrap()[j] / RG;
        assert!(
            (z_trop - 11000.0).abs() < 600.0,
            "ICAO WMO tropopause height near 11 km: got {z_trop:.1} m"
        );
    }

    // 2. OpenIFS CY49R1 TROPLEV thermal mode (mode = 0)
    let tl_th =
        diagnose_tropopause_hybrid(&temp, None, 2, nlev, &ak, &bk, &ps, Some(&orog), 0).unwrap();
    let kltrop_direct = troplev(&temp, None, &h.presf, 2, nlev, false, false).unwrap();
    assert_eq!(
        tl_th.level_index, kltrop_direct,
        "diagnose_tropopause_hybrid(mode=0) level_index matches direct troplev()"
    );
    for j in 0..2 {
        assert!(
            tl_th.pressure[j] > 18000.0 && tl_th.pressure[j] < 29000.0,
            "OpenIFS TROPLEV thermal pressure near 226 hPa: got {:.1} Pa",
            tl_th.pressure[j]
        );
    }

    // 3. OpenIFS CY49R1 TROPLEV humidity mode (mode = 1)
    let tl_q =
        diagnose_tropopause_hybrid(&temp, Some(&q), 2, nlev, &ak, &bk, &ps, None, 1).unwrap();
    assert!(tl_q.geopotential.is_none());
    let kltrop_q = troplev(&temp, Some(&q), &h.presf, 2, nlev, false, true).unwrap();
    assert_eq!(tl_q.level_index, kltrop_q);
    for j in 0..2 {
        assert!(
            tl_q.pressure[j] > 18000.0 && tl_q.pressure[j] < 30000.0,
            "OpenIFS TROPLEV humidity pressure near 226 hPa: got {:.1} Pa",
            tl_q.pressure[j]
        );
    }

    // 4. Explicit pressure-level diagnosis (1D & 2D) + f32/f64 parity
    let p_1d: Vec<f64> = (0..nlev).map(|k| h.presf[k]).collect();
    let t_col0 = &temp[0..nlev];
    let wmo_p1d =
        diagnose_tropopause_pressure(t_col0, None, &p_1d, None, 1, nlev, true, 2).unwrap();
    let wmo_p2d =
        diagnose_tropopause_pressure(t_col0, None, &p_1d, None, 1, nlev, false, 2).unwrap();
    assert_eq!(
        wmo_p1d.pressure, wmo_p2d.pressure,
        "1D vs 2D pressure WMO identical"
    );
    assert_close(
        wmo_p1d.pressure[0],
        wmo.pressure[0],
        50.0,
        "pressure-level WMO matches hybrid",
    );

    let temp32: Vec<f32> = temp.iter().map(|&x| x as f32).collect();
    let wmo32 =
        diagnose_tropopause_hybrid(&temp32, None, 2, nlev, &ak, &bk, &ps, Some(&orog), 2).unwrap();
    for j in 0..2 {
        assert_close(
            wmo32.pressure[j] as f64,
            wmo.pressure[j],
            1.0,
            "WMO f32/f64 parity p",
        );
        assert_close(
            wmo32.temperature[j] as f64,
            wmo.temperature[j],
            1e-3,
            "WMO f32/f64 parity T",
        );
    }
}

#[test]
fn test_ppvvel_and_omega_w_conversion() {
    let nlev = 12;
    let (ak, bk) = ifs_like_ab(nlev);
    let ps = [101325.0_f64, 92000.0_f64];
    let h = gphpre(&ak, &bk, &ps).unwrap();

    // Exact linear-in-P profile: omega(p) = a * p (which satisfies omega(0) = 0 at TOA!).
    // PPVVEL sets ZVVEL(0) = 0 and interpolates linearly in P -> EXACT recovery above lowest full level!
    let slope = -2.5e-5_f64;
    let mut omega = vec![0.0_f64; 2 * nlev];
    let mut temp = vec![0.0_f64; 2 * nlev];
    let mut q = vec![0.0_f64; 2 * nlev];
    for j in 0..2 {
        for k in 0..nlev {
            let p = h.presf[j * nlev + k];
            omega[j * nlev + k] = slope * p;
            temp[j * nlev + k] = 215.0 + 75.0 * (p / ps[j]);
            q[j * nlev + k] = 0.012 * (p / ps[j]).powi(3);
        }
    }

    // Target pressures: very near TOA (above level 1), interior, and below lowest full level
    let p_top_half = 0.4 * h.presf[0];
    let p_targets = [p_top_half, 25000.0, 50000.0, 80000.0, 105000.0];
    let out_vv = pressure_ppvvel(&omega, 2, nlev, &ak, &bk, &ps, &p_targets, false).unwrap();

    // Col 0: PPVVEL sets ZVVEL(0)=0 at PPINIT top pressure 0.1 Pa (PP_PRESSURE_FLOOR = 0.1 Pa),
    // recovering exact linear-in-P at TOA and interior, and constant below lowest full level!
    let p_f0_pp = 0.5 * (0.1 + h.presh[1]);
    let expected_toa = omega[0] * (p_top_half - 0.1) / (p_f0_pp - 0.1);
    assert_close(
        out_vv[0],
        expected_toa,
        1e-12,
        "PPVVEL TOA linear toward omega(0)=0 at 0.1 Pa",
    );
    assert_close(
        out_vv[1],
        slope * 25000.0,
        1e-12,
        "PPVVEL interior 250 hPa exact",
    );
    assert_close(
        out_vv[2],
        slope * 50000.0,
        1e-12,
        "PPVVEL interior 500 hPa exact",
    );
    assert_close(
        out_vv[3],
        slope * 80000.0,
        1e-12,
        "PPVVEL interior 800 hPa exact",
    );
    assert_close(
        out_vv[4],
        omega[nlev - 1],
        1e-12,
        "PPVVEL below lowest full level constant",
    );

    // Verify PPVVEL differs from PPQ above level 1 (PPQ clamps to level 1; PPVVEL goes to 0 at p=0)
    let out_ppq = pressure_ppq(&omega, 2, nlev, &ak, &bk, &ps, &[p_top_half]).unwrap();
    assert_close(out_ppq[0], omega[0], 1e-12, "PPQ clamps above level 1");
    assert!(
        (out_vv[0] - out_ppq[0]).abs() > 1e-3,
        "PPVVEL must go toward 0 at TOA unlike PPQ clamping"
    );

    // omega_over_p = true: input is omega/p = slope (constant), so PPVVEL multiplies by presf_pp[k] ->
    // exact match to < 1e-12 in interior & bottom, and exact p_f0_pp scaling at TOA!
    let omega_over_p_in = vec![slope; 2 * nlev];
    let out_oop =
        pressure_ppvvel(&omega_over_p_in, 2, nlev, &ak, &bk, &ps, &p_targets, true).unwrap();
    assert_close(
        out_oop[0],
        slope * p_f0_pp * (p_top_half - 0.1) / (p_f0_pp - 0.1),
        1e-12,
        "PPVVEL omega_over_p TOA exact",
    );
    for i in 1..5 {
        assert_close(
            out_oop[i],
            out_vv[i],
            1e-12,
            "PPVVEL omega_over_p interior/bottom exact",
        );
    }

    // column_pressure_ppvvel == pressure_ppvvel bit-for-bit
    let tiled_p: Vec<f64> = (0..2).flat_map(|_| p_targets.iter().copied()).collect();
    let out_col = column_pressure_ppvvel(
        &omega,
        2,
        nlev,
        p_targets.len(),
        &ak,
        &bk,
        &ps,
        &tiled_p,
        false,
    )
    .unwrap();
    assert_eq!(
        out_vv, out_col,
        "column_pressure_ppvvel == pressure_ppvvel bit-for-bit"
    );

    // Hydrostatic omega <-> w round-trip (dry & moist, 2D pressure & hybrid)
    let w_hyb_moist =
        convert_vertical_velocity_hybrid(&omega, &temp, Some(&q), 2, nlev, &ak, &bk, &ps, true)
            .unwrap();
    let w_p2d_moist =
        convert_vertical_velocity(&omega, &temp, Some(&q), &h.presf, 2, nlev, false, true).unwrap();
    assert_eq!(
        w_hyb_moist, w_p2d_moist,
        "hybrid vs 2D presf omega->w bit-for-bit"
    );

    // Rising motion (omega < 0) gives positive geometric w > 0, and moist w > dry w slightly
    let w_hyb_dry =
        convert_vertical_velocity_hybrid(&omega, &temp, None, 2, nlev, &ak, &bk, &ps, true)
            .unwrap();
    for i in 0..omega.len() {
        assert!(w_hyb_moist[i] > 0.0, "omega < 0 implies upward w > 0");
        assert!(
            w_hyb_moist[i] > w_hyb_dry[i],
            "moist virtual temperature slightly boosts |w|"
        );
    }

    // Exact inverse w -> omega round-trip
    let omega_rt = convert_vertical_velocity_hybrid(
        &w_hyb_moist,
        &temp,
        Some(&q),
        2,
        nlev,
        &ak,
        &bk,
        &ps,
        false,
    )
    .unwrap();
    for i in 0..omega.len() {
        assert_close(
            omega_rt[i],
            omega[i],
            1e-13,
            "omega -> w -> omega exact round-trip",
        );
    }

    // f32 parity
    let omega32: Vec<f32> = omega.iter().map(|&x| x as f32).collect();
    let temp32: Vec<f32> = temp.iter().map(|&x| x as f32).collect();
    let q32: Vec<f32> = q.iter().map(|&x| x as f32).collect();
    let out32 = pressure_ppvvel(&omega32, 2, nlev, &ak, &bk, &ps, &p_targets, false).unwrap();
    let w32 = convert_vertical_velocity_hybrid(
        &omega32,
        &temp32,
        Some(&q32),
        2,
        nlev,
        &ak,
        &bk,
        &ps,
        true,
    )
    .unwrap();
    for i in 0..out_vv.len() {
        assert_close(out32[i] as f64, out_vv[i], 1e-5, "PPVVEL f32/f64 parity");
    }
    for i in 0..w_hyb_moist.len() {
        assert_close(
            w32[i] as f64,
            w_hyb_moist[i],
            1e-5,
            "omega->w f32/f64 parity",
        );
    }
}

#[test]
fn test_ppthpw_wet_bulb_potential_temperature() {
    // 1. Exact fixed-point identity: for saturated air at P = RATM (1000 hPa),
    //    the wet-bulb potential temperature equals T identically!
    for &t in &[250.0_f64, 265.0, 273.16, 285.0, 300.0] {
        for &lneige in &[false, true] {
            let delta = if lneige && t < RTT { 1.0 } else { 0.0 };
            let qs = foqs(foew(t, delta) / RATM);
            let thw = ppthpw_point(RATM, t, qs, 0.0, 0.0, lneige, 5);
            assert_close(
                thw,
                t,
                1e-7,
                &format!("saturated air at 1000 hPa: theta_w == T (T={t}, lneige={lneige})"),
            );
        }
    }

    // 2. Physical bounds: for moist air at p <= 1000 hPa, theta_w <= theta_e (equivalent potential temp),
    //    and theta_w increases strictly with T and with q_v!
    let test_states = [
        (100000.0_f64, 300.0_f64, 0.016_f64), // warm humid tropics
        (85000.0, 285.0, 0.008),              // midlatitude lower trop
        (50000.0, 255.0, 0.0012),             // mid-troposphere
    ];
    for &(p, t, qv) in &test_states {
        let thw = ppthpw_point(p, t, qv, 0.0, 0.0, true, 5);
        let theta = t * (RATM / p).powf(RKAPPA);
        let lv = folh(t, 0.0);
        let theta_e_approx = theta * (lv * qv / (RCPD * t)).exp();
        assert!(
            thw < theta_e_approx,
            "theta_w ({thw:.2} K) must be < theta_e ({theta_e_approx:.2} K) at p={p}, T={t}, q={qv}"
        );
        assert!(
            thw > 220.0 && thw < 340.0,
            "theta_w in physical range: {thw:.2} K"
        );

        // Monotonicity in T and qv
        let thw_warmer = ppthpw_point(p, t + 1.0, qv, 0.0, 0.0, true, 5);
        let thw_moister = ppthpw_point(p, t, qv + 0.001, 0.0, 0.0, true, 5);
        assert!(
            thw_warmer > thw + 0.1,
            "theta_w must strictly increase with T"
        );
        assert!(
            thw_moister > thw + 0.2,
            "theta_w must strictly increase with qv"
        );
    }

    // 3. Ice phase switch below freezing (T = 260 K) & cloud condensate effect
    let thw_ice = ppthpw_point(70000.0, 260.0, 0.0015, 0.0, 0.0, true, 5);
    let thw_liq = ppthpw_point(70000.0, 260.0, 0.0015, 0.0, 0.0, false, 5);
    assert!(
        (thw_ice - thw_liq).abs() > 1e-3,
        "lneige=true vs false must differ below freezing"
    );
    let thw_cloud = ppthpw_point(70000.0, 260.0, 0.0015, 0.001, 0.0005, true, 5);
    assert!(thw_cloud.is_finite() && (thw_cloud - thw_ice).abs() > 1e-3);

    // 4. Batched ppthpw_hybrid == ppthpw(gphpre.presf) bit-for-bit, + 1D pressure broadcast + f32
    let (ak, bk) = ifs_like_ab(6);
    let ps = [101325.0_f64, 90000.0];
    let h = gphpre(&ak, &bk, &ps).unwrap();
    let t = [
        220.0, 238.0, 255.0, 272.0, 286.0, 298.0, 218.0, 235.0, 252.0, 268.0, 280.0, 291.0,
    ];
    let qv = [
        1e-5, 1e-4, 8e-4, 3e-3, 9e-3, 1.5e-2, 1e-5, 8e-5, 6e-4, 2.5e-3, 7e-3, 1.2e-2,
    ];
    let thw_hyb = ppthpw_hybrid(&t, &qv, None, None, 2, 6, &ak, &bk, &ps, true, 5).unwrap();
    let thw_p2d = ppthpw(&t, &qv, None, None, &h.presf, 2, 6, false, true, 5).unwrap();
    assert_eq!(
        thw_hyb, thw_p2d,
        "ppthpw_hybrid matches ppthpw(gphpre.presf) bit-for-bit"
    );

    let t32: Vec<f32> = t.iter().map(|&x| x as f32).collect();
    let q32: Vec<f32> = qv.iter().map(|&x| x as f32).collect();
    let thw32 = ppthpw_hybrid(&t32, &q32, None, None, 2, 6, &ak, &bk, &ps, true, 5).unwrap();
    for i in 0..thw_hyb.len() {
        assert_close(thw32[i] as f64, thw_hyb[i], 1e-4, "ppthpw f32/f64 parity");
    }
}

#[test]
fn test_fpcincape_and_fpcica_cape_cin() {
    let nlev = 50;
    let (ak, bk) = ifs_like_ab(nlev);
    let ps = [101325.0_f64];
    let h = gphpre(&ak, &bk, &ps).unwrap();

    // 1. Stable isothermal dry profile -> CAPE == 0, LFC == -1, EL == -1, CIN == gmiscinv
    let t_stable = vec![260.0_f64; nlev];
    let q_stable = vec![1e-4_f64; nlev];
    let mut cfg_sb = CapeConfig {
        cape_type: 1,
        gmiscinv: -999.0,
        ..CapeConfig::default()
    };
    let res_stable =
        fpcica_hybrid(&t_stable, &q_stable, 1, nlev, &ak, &bk, &ps, None, &cfg_sb).unwrap();
    assert_eq!(
        res_stable.cape[0], 0.0,
        "isothermal dry atmosphere has zero CAPE"
    );
    assert_eq!(res_stable.cin[0], -999.0, "no LFC -> CIN takes gmiscinv");
    assert_eq!(res_stable.lfc_level[0], -1);
    assert_eq!(res_stable.el_level[0], -1);
    assert!(res_stable.lfc_pressure[0].is_nan());
    assert!(res_stable.el_pressure[0].is_nan());

    // 2. Classic conditionally unstable convective sounding:
    //    Warm moist surface (T = 302 K, q = 0.0185 kg/kg), steep lapse ~7.5 K/km to 200 hPa,
    //    isothermal 210 K stratosphere above 200 hPa.
    let mut t_unst = vec![0.0_f64; nlev];
    let mut q_unst = vec![0.0_f64; nlev];
    for k in 0..nlev {
        let p = h.presf[k];
        if p >= 20000.0 {
            let z_approx = 8000.0 * (101325.0 / p).ln();
            t_unst[k] = (302.0 - 0.0075 * z_approx).max(210.0);
        } else {
            t_unst[k] = 210.0;
        }
        // Moist boundary layer below ~850 hPa, drier aloft
        if p >= 85000.0 {
            q_unst[k] = 0.0185;
        } else if p >= 50000.0 {
            let frac = (p - 50000.0) / 35000.0;
            q_unst[k] = 0.002 + 0.012 * frac;
        } else {
            q_unst[k] = 2e-4;
        }
    }

    // SBCAPE (KCAPETYPE = 1)
    cfg_sb.gmiscinv = 0.0;
    let res_sb = fpcica_hybrid(&t_unst, &q_unst, 1, nlev, &ak, &bk, &ps, None, &cfg_sb).unwrap();
    assert!(
        res_sb.cape[0] > 1500.0 && res_sb.cape[0] < 7000.0,
        "unstable convective SBCAPE expected > 1500 J/kg, got {:.1}",
        res_sb.cape[0]
    );
    assert!(
        res_sb.cin[0] <= 0.0,
        "CIN must be <= 0, got {}",
        res_sb.cin[0]
    );
    assert!(res_sb.lcl_level[0] >= 1 && res_sb.lfc_level[0] >= 1 && res_sb.el_level[0] >= 1);
    assert!(
        res_sb.lcl_pressure[0] >= res_sb.lfc_pressure[0]
            && res_sb.lfc_pressure[0] > res_sb.el_pressure[0],
        "LCL >= LFC > EL in pressure: LCL={:.0}, LFC={:.0}, EL={:.0}",
        res_sb.lcl_pressure[0],
        res_sb.lfc_pressure[0],
        res_sb.el_pressure[0]
    );

    // MUCAPE (KCAPETYPE = 2) >= SBCAPE; also test elevated warm/moist nose -> MUCAPE > SBCAPE!
    let cfg_mu = CapeConfig {
        cape_type: 2,
        ..CapeConfig::default()
    };
    let res_mu = fpcica_hybrid(&t_unst, &q_unst, 1, nlev, &ak, &bk, &ps, None, &cfg_mu).unwrap();
    assert!(
        res_mu.cape[0] + 1e-6 >= res_sb.cape[0],
        "MUCAPE ({:.1}) >= SBCAPE ({:.1})",
        res_mu.cape[0],
        res_sb.cape[0]
    );
    let mut t_elev = t_unst.clone();
    let mut q_elev = q_unst.clone();
    // Cool & dry the surface slightly to create elevated instability
    t_elev[nlev - 1] = 290.0;
    q_elev[nlev - 1] = 0.008;
    let res_elev_sb =
        fpcica_hybrid(&t_elev, &q_elev, 1, nlev, &ak, &bk, &ps, None, &cfg_sb).unwrap();
    let res_elev_mu =
        fpcica_hybrid(&t_elev, &q_elev, 1, nlev, &ak, &bk, &ps, None, &cfg_mu).unwrap();
    assert!(
        res_elev_mu.cape[0] > res_elev_sb.cape[0] + 500.0,
        "elevated instability: MUCAPE ({:.1}) >> SBCAPE ({:.1})",
        res_elev_mu.cape[0],
        res_elev_sb.cape[0]
    );

    // MLCAPE (KCAPETYPE = 6, ldmul = false) & MUMLCAPE (KCAPETYPE = 6, ldmul = true)
    let cfg_ml = CapeConfig {
        cape_type: 6,
        ldmul: false,
        pmldep: 5000.0,
        ..CapeConfig::default()
    };
    let cfg_muml = CapeConfig {
        cape_type: 6,
        ldmul: true,
        pmldep: 5000.0,
        ..CapeConfig::default()
    };
    let res_ml = fpcica_hybrid(&t_unst, &q_unst, 1, nlev, &ak, &bk, &ps, None, &cfg_ml).unwrap();
    let res_muml =
        fpcica_hybrid(&t_unst, &q_unst, 1, nlev, &ak, &bk, &ps, None, &cfg_muml).unwrap();
    assert!(
        res_ml.cape[0] > 1000.0,
        "MLCAPE positive: {:.1}",
        res_ml.cape[0]
    );
    assert_close(
        res_ml.mlcape[0],
        res_ml.cape[0],
        1e-9,
        "ldmul=false: mlcape == cape",
    );
    assert!(
        res_muml.cape[0] + 1e-6 >= res_ml.cape[0],
        "MUMLCAPE ({:.1}) >= MLCAPE ({:.1})",
        res_muml.cape[0],
        res_ml.cape[0]
    );

    // CLS (KCAPETYPE = 3) & MU+CLS (KCAPETYPE = 5) with 2m screen inputs
    let t2m = [303.0_f64];
    let rh2m = [0.75_f64];
    let cfg_cls = CapeConfig {
        cape_type: 3,
        ..CapeConfig::default()
    };
    let cfg_mucls = CapeConfig {
        cape_type: 5,
        ..CapeConfig::default()
    };
    let res_cls = fpcica_hybrid(
        &t_unst,
        &q_unst,
        1,
        nlev,
        &ak,
        &bk,
        &ps,
        Some((&t2m, &ps, &rh2m)),
        &cfg_cls,
    )
    .unwrap();
    let res_mucls = fpcica_hybrid(
        &t_unst,
        &q_unst,
        1,
        nlev,
        &ak,
        &bk,
        &ps,
        Some((&t2m, &ps, &rh2m)),
        &cfg_mucls,
    )
    .unwrap();
    assert!(
        res_cls.cape[0] > 1500.0,
        "CLS CAPE positive: {:.1}",
        res_cls.cape[0]
    );
    assert!(
        res_cls.tcvs[0] > 280.0,
        "CLS convective temperature TCVS populated: {:.1}",
        res_cls.tcvs[0]
    );
    assert!(res_mucls.cape[0] + 1e-6 >= res_cls.cape[0].max(res_mu.cape[0]) - 1e-3);

    // Positive entrainment reduces CAPE; Tiedtke-Bechtold LADAE adaptive entrainment
    // tapers entrainment aloft by (q_sat_env / q_sat_lcl)^3 so CAPE_uniform < CAPE_ladae < CAPE_undiluted
    // (on a dry-adiabatic BL / dry mid-troposphere profile where below-LCL mixing doesn't warm the parcel).
    let mut t_drybl = t_unst.clone();
    let mut q_drybl = q_unst.clone();
    for k in 0..nlev {
        let p = h.presf[k];
        if p > 90000.0 {
            t_drybl[k] = 302.0 * (p / h.presf[nlev - 1]).powf(RKAPPA);
            q_drybl[k] = 0.0185;
        } else if p > 50000.0 {
            q_drybl[k] = 0.0025; // dry lower/mid-troposphere triggers strong RH-dependent entrainment
        }
    }
    let res_drybl_0 =
        fpcica_hybrid(&t_drybl, &q_drybl, 1, nlev, &ak, &bk, &ps, None, &cfg_sb).unwrap();
    let cfg_ent = CapeConfig {
        cape_type: 1,
        pentra: 2.0e-4,
        ladae: false,
        ..CapeConfig::default()
    };
    let cfg_adae = CapeConfig {
        cape_type: 1,
        pentra: 2.0e-4,
        ladae: true,
        ..CapeConfig::default()
    };
    let res_ent =
        fpcica_hybrid(&t_drybl, &q_drybl, 1, nlev, &ak, &bk, &ps, None, &cfg_ent).unwrap();
    let res_adae =
        fpcica_hybrid(&t_drybl, &q_drybl, 1, nlev, &ak, &bk, &ps, None, &cfg_adae).unwrap();
    assert!(
        res_ent.cape[0] < res_adae.cape[0] && res_adae.cape[0] < res_drybl_0.cape[0],
        "entrainment ordering expected CAPE_uniform ({:.1}) < CAPE_ladae ({:.1}) < CAPE_undiluted ({:.1})",
        res_ent.cape[0],
        res_adae.cape[0],
        res_drybl_0.cape[0]
    );

    // fpcica_hybrid matches fpcica(gphpre.presf) bit-for-bit, + f32 parity
    let res_p2d = fpcica(&t_unst, &q_unst, &h.presf, 1, nlev, false, None, &cfg_mu).unwrap();
    assert_eq!(
        res_mu.cape, res_p2d.cape,
        "fpcica_hybrid == fpcica(presf) bit-for-bit"
    );
    assert_eq!(res_mu.cin, res_p2d.cin);
    let t32: Vec<f32> = t_unst.iter().map(|&x| x as f32).collect();
    let q32: Vec<f32> = q_unst.iter().map(|&x| x as f32).collect();
    let res32 = fpcica_hybrid(&t32, &q32, 1, nlev, &ak, &bk, &ps, None, &cfg_mu).unwrap();
    assert_close(
        res32.cape[0] as f64,
        res_mu.cape[0],
        2.0,
        "FPCICA f32/f64 parity",
    );
}

#[test]
fn test_fpstrmm_fpsrh_and_bunkers() {
    // 1. Exact analytic quarter-circle clockwise-veering wind hodograph:
    //      u(z) = V * sin(pi/2 * z / H),  v(z) = V * cos(pi/2 * z / H),  z in [0, H]
    //    For storm_motion = (0, 0):
    //      SRH = int_0^H (v * du/dz - u * dv/dz) dz
    //          = int_0^H V^2 * (pi / (2H)) dz = (pi / 2) * V^2!
    let nlev = 200;
    let h_top = 3000.0_f64;
    let v_mag = 20.0_f64;
    let orog = [500.0 * RG];
    let mut geop = vec![0.0_f64; nlev];
    let mut u_cw = vec![0.0_f64; nlev];
    let mut v_cw = vec![0.0_f64; nlev];
    let mut u_ccw = vec![0.0_f64; nlev];
    let mut v_ccw = vec![0.0_f64; nlev];
    let mut presf = vec![0.0_f64; nlev];
    let mut delp_neg = vec![0.0_f64; nlev];

    // Top-to-bottom ordering: k=0 at z=8000 m, k=nlev-1 at z=0 m
    for k in 0..nlev {
        let z = 8000.0 * ((nlev - 1 - k) as f64) / ((nlev - 1) as f64);
        geop[k] = orog[0] + z * RG;
        presf[k] = 101325.0 * (-z / 8000.0).exp();
        let dz = 8000.0 / ((nlev - 1) as f64);
        delp_neg[k] = -presf[k] * (dz / 8000.0); // negative matching endpos.F90:623
        let theta = std::f64::consts::FRAC_PI_2 * (z / h_top);
        // Clockwise veering with height (southerly -> westerly): positive helicity!
        u_cw[k] = v_mag * theta.sin();
        v_cw[k] = v_mag * theta.cos();
        // Counterclockwise backing with height: negative helicity!
        u_ccw[k] = -v_mag * theta.sin();
        v_ccw[k] = v_mag * theta.cos();
    }

    let analytic_srh = std::f64::consts::FRAC_PI_2 * v_mag * v_mag; // ~628.3185 m2 s-2
    let srh_cw = fpsrh(&u_cw, &v_cw, &orog, &geop, &[0.0], &[0.0], 1, nlev, h_top).unwrap();
    let srh_ccw = fpsrh(&u_ccw, &v_ccw, &orog, &geop, &[0.0], &[0.0], 1, nlev, h_top).unwrap();
    assert_close(
        srh_cw[0],
        analytic_srh,
        8.0,
        "analytic quarter-circle CW spiral SRH == (pi/2)*V^2",
    );
    assert_close(
        srh_ccw[0],
        -analytic_srh,
        8.0,
        "reversed CCW spiral flips SRH sign identically",
    );
    assert_close(
        srh_cw[0] + srh_ccw[0],
        0.0,
        1e-11,
        "exact CW/CCW antisymmetry",
    );

    // 2. Uniform wind (u0, v0): FPSTRMM recovers (u0, v0) with exact fpstrmm.F90 delp normalization,
    //    and SRH == 0 identically!
    let u_const = vec![12.5_f64; nlev];
    let v_const = vec![-7.25_f64; nlev];
    let (cu, cv) = fpstrmm(
        &u_const, &v_const, &delp_neg, &presf, &orog, &geop, 1, nlev, 6000.0,
    )
    .unwrap();
    assert_close(
        cu[0],
        12.5,
        0.05,
        "FPSTRMM recovers uniform u within half-layer end discretization",
    );
    assert_close(
        cv[0],
        -7.25,
        0.05,
        "FPSTRMM recovers uniform v within half-layer end discretization",
    );
    // Exact telescopic delp_neg[k] = -(presf[k] - presf[k-1]) matches ZOVERDP = presf[KLEV] - presf[ITLEV] to 1e-12!
    let mut delp_exact = vec![0.0_f64; nlev];
    for k in 1..nlev {
        delp_exact[k] = -(presf[k] - presf[k - 1]);
    }
    let (cu_ex, cv_ex) = fpstrmm(
        &u_const,
        &v_const,
        &delp_exact,
        &presf,
        &orog,
        &geop,
        1,
        nlev,
        6000.0,
    )
    .unwrap();
    assert_close(cu_ex[0], 12.5, 1e-12, "FPSTRMM exact telescopic uniform u");
    assert_close(cv_ex[0], -7.25, 1e-12, "FPSTRMM exact telescopic uniform v");
    let srh_zero = fpsrh(&u_const, &v_const, &orog, &geop, &cu, &cv, 1, nlev, 3000.0).unwrap();
    assert_close(srh_zero[0], 0.0, 1e-12, "uniform wind has zero SRH");

    // 3. Integrated diagnose_srh_geopotential: Bunkers Right vs Bunkers Left on CW-veering wind
    let res_br = diagnose_srh_geopotential(
        &u_cw,
        &v_cw,
        &geop,
        &orog,
        None,
        None,
        1,
        nlev,
        3000.0,
        StormMotionMode::BunkersRight,
        None,
        None,
    )
    .unwrap();
    let res_bl = diagnose_srh_geopotential(
        &u_cw,
        &v_cw,
        &geop,
        &orog,
        None,
        None,
        1,
        nlev,
        3000.0,
        StormMotionMode::BunkersLeft,
        None,
        None,
    )
    .unwrap();
    // Distance between Bunkers right and left storm vectors is 2 * 7.5 = 15.0 m/s!
    let du = res_br.storm_u[0] - res_bl.storm_u[0];
    let dv = res_br.storm_v[0] - res_bl.storm_v[0];
    assert_close(
        (du * du + dv * dv).sqrt(),
        15.0,
        1e-10,
        "|c_right - c_left| == 15.0 m/s",
    );
    assert!(
        res_br.srh[0] > res_bl.srh[0],
        "CW-veering shear favors right-mover: right={:.1} vs left={:.1}",
        res_br.srh[0],
        res_bl.srh[0]
    );

    // 4. Integrated diagnose_srh_hybrid (0-1 km vs 0-3 km) + FPSTRMM default + f32 parity
    let nh = 40;
    let (ak, bk) = ifs_like_ab(nh);
    let ps_h = [101325.0_f64];
    let orog_h = [200.0 * RG];
    let h_hyb = gphpre(&ak, &bk, &ps_h).unwrap();
    let t_h = vec![280.0_f64; nh];
    let q_h = vec![0.008_f64; nh];
    let mut u_h = vec![0.0_f64; nh];
    let mut v_h = vec![0.0_f64; nh];
    for k in 0..nh {
        let p = h_hyb.presf[k];
        let z = 8000.0 * (101325.0 / p).ln();
        let theta = std::f64::consts::FRAC_PI_2 * (z / 3000.0).min(1.5);
        u_h[k] = 18.0 * theta.sin();
        v_h[k] = 18.0 * theta.cos();
    }
    let srh_1km = diagnose_srh_hybrid(
        &u_h,
        &v_h,
        &t_h,
        Some(&q_h),
        1,
        nh,
        &ak,
        &bk,
        &ps_h,
        &orog_h,
        1000.0,
        StormMotionMode::Explicit,
        Some(&[0.0]),
        Some(&[0.0]),
    )
    .unwrap();
    let srh_3km = diagnose_srh_hybrid(
        &u_h,
        &v_h,
        &t_h,
        Some(&q_h),
        1,
        nh,
        &ak,
        &bk,
        &ps_h,
        &orog_h,
        3000.0,
        StormMotionMode::Explicit,
        Some(&[0.0]),
        Some(&[0.0]),
    )
    .unwrap();
    assert!(
        srh_3km.srh[0] > srh_1km.srh[0] && srh_1km.srh[0] > 0.0,
        "0-3 km SRH ({:.1}) > 0-1 km SRH ({:.1}) > 0",
        srh_3km.srh[0],
        srh_1km.srh[0]
    );

    let srh_fpstrmm = diagnose_srh_hybrid(
        &u_h,
        &v_h,
        &t_h,
        Some(&q_h),
        1,
        nh,
        &ak,
        &bk,
        &ps_h,
        &orog_h,
        3000.0,
        StormMotionMode::Fpstrmm {
            top_height_m: 6000.0,
        },
        None,
        None,
    )
    .unwrap();
    assert!(srh_fpstrmm.srh[0].is_finite() && srh_fpstrmm.storm_u[0].is_finite());

    let u32: Vec<f32> = u_h.iter().map(|&x| x as f32).collect();
    let v32: Vec<f32> = v_h.iter().map(|&x| x as f32).collect();
    let t32: Vec<f32> = t_h.iter().map(|&x| x as f32).collect();
    let q32: Vec<f32> = q_h.iter().map(|&x| x as f32).collect();
    let srh32 = diagnose_srh_hybrid(
        &u32,
        &v32,
        &t32,
        Some(&q32),
        1,
        nh,
        &ak,
        &bk,
        &ps_h,
        &orog_h,
        3000.0,
        StormMotionMode::Fpstrmm {
            top_height_m: 6000.0,
        },
        None,
        None,
    )
    .unwrap();
    assert_close(
        srh32.srh[0] as f64,
        srh_fpstrmm.srh[0],
        1e-3,
        "SRH f32/f64 parity",
    );
    assert_close(
        srh32.storm_u[0] as f64,
        srh_fpstrmm.storm_u[0],
        1e-4,
        "FPSTRMM u f32/f64",
    );
    assert_close(
        srh32.storm_v[0] as f64,
        srh_fpstrmm.storm_v[0],
        1e-4,
        "FPSTRMM v f32/f64",
    );
}

#[test]
fn test_vertical_diagnostics_parallel_tiled_determinism() {
    // 600 cols * 16 levels = 9600 >= PAR_WORK_THRESHOLD (4096) -> exercises Rayon 256-col tiles!
    let ncol = 600;
    let nlev = 16;
    let (ak, bk) = ifs_like_ab(nlev);

    let mut ps = vec![0.0_f64; ncol];
    let mut orog = vec![0.0_f64; ncol];
    let mut t = vec![0.0_f64; ncol * nlev];
    let mut q = vec![0.0_f64; ncol * nlev];
    let mut u = vec![0.0_f64; ncol * nlev];
    let mut v = vec![0.0_f64; ncol * nlev];
    let mut omega = vec![0.0_f64; ncol * nlev];

    for j in 0..ncol {
        let phase = (j as f64) * 0.039;
        ps[j] = 86000.0 + 16000.0 * (0.5 + 0.5 * phase.sin());
        orog[j] = (101325.0 - ps[j]).max(0.0) * 0.8;
        for k in 0..nlev {
            let frac = (k as f64) / ((nlev - 1) as f64);
            let idx = j * nlev + k;
            t[idx] = 212.0 + 90.0 * frac + 2.0 * (phase + frac).sin();
            q[idx] = 1e-6 + 0.017 * frac.powi(3);
            u[idx] = 25.0 * (1.0 - frac) + 4.0 * phase.cos();
            v[idx] = 15.0 * frac + 3.0 * phase.sin();
            omega[idx] = -0.4 * (frac * (1.0 - frac)) + 0.05 * phase.cos();
        }
    }

    let p_levels = [20000.0, 50000.0, 85000.0];
    let nout = p_levels.len();
    let cfg_cape = CapeConfig {
        cape_type: 2,
        ..CapeConfig::default()
    };

    let trop_wmo_par =
        diagnose_tropopause_hybrid(&t, None, ncol, nlev, &ak, &bk, &ps, Some(&orog), 2).unwrap();
    let trop_tl_par =
        diagnose_tropopause_hybrid(&t, None, ncol, nlev, &ak, &bk, &ps, Some(&orog), 0).unwrap();
    let vv_par = pressure_ppvvel(&omega, ncol, nlev, &ak, &bk, &ps, &p_levels, false).unwrap();
    let w_par =
        convert_vertical_velocity_hybrid(&omega, &t, Some(&q), ncol, nlev, &ak, &bk, &ps, true)
            .unwrap();
    let thw_par = ppthpw_hybrid(&t, &q, None, None, ncol, nlev, &ak, &bk, &ps, true, 5).unwrap();
    let cape_par = fpcica_hybrid(&t, &q, ncol, nlev, &ak, &bk, &ps, None, &cfg_cape).unwrap();
    let srh_par = diagnose_srh_hybrid(
        &u,
        &v,
        &t,
        Some(&q),
        ncol,
        nlev,
        &ak,
        &bk,
        &ps,
        &orog,
        3000.0,
        StormMotionMode::Fpstrmm {
            top_height_m: 6000.0,
        },
        None,
        None,
    )
    .unwrap();

    for &j in &[0usize, 255, 256, 511, 599] {
        let r = j * nlev..(j + 1) * nlev;
        let ro = j * nout..(j + 1) * nout;
        let tw1 = diagnose_tropopause_hybrid(
            &t[r.clone()],
            None,
            1,
            nlev,
            &ak,
            &bk,
            &ps[j..=j],
            Some(&orog[j..=j]),
            2,
        )
        .unwrap();
        let tl1 = diagnose_tropopause_hybrid(
            &t[r.clone()],
            None,
            1,
            nlev,
            &ak,
            &bk,
            &ps[j..=j],
            Some(&orog[j..=j]),
            0,
        )
        .unwrap();
        let vv1 = pressure_ppvvel(
            &omega[r.clone()],
            1,
            nlev,
            &ak,
            &bk,
            &ps[j..=j],
            &p_levels,
            false,
        )
        .unwrap();
        let w1 = convert_vertical_velocity_hybrid(
            &omega[r.clone()],
            &t[r.clone()],
            Some(&q[r.clone()]),
            1,
            nlev,
            &ak,
            &bk,
            &ps[j..=j],
            true,
        )
        .unwrap();
        let thw1 = ppthpw_hybrid(
            &t[r.clone()],
            &q[r.clone()],
            None,
            None,
            1,
            nlev,
            &ak,
            &bk,
            &ps[j..=j],
            true,
            5,
        )
        .unwrap();
        let c1 = fpcica_hybrid(
            &t[r.clone()],
            &q[r.clone()],
            1,
            nlev,
            &ak,
            &bk,
            &ps[j..=j],
            None,
            &cfg_cape,
        )
        .unwrap();
        let s1 = diagnose_srh_hybrid(
            &u[r.clone()],
            &v[r.clone()],
            &t[r.clone()],
            Some(&q[r.clone()]),
            1,
            nlev,
            &ak,
            &bk,
            &ps[j..=j],
            &orog[j..=j],
            3000.0,
            StormMotionMode::Fpstrmm {
                top_height_m: 6000.0,
            },
            None,
            None,
        )
        .unwrap();

        assert_eq!(
            trop_wmo_par.pressure[j], tw1.pressure[0],
            "WMO tile col {j}"
        );
        assert_eq!(
            trop_tl_par.level_index[j], tl1.level_index[0],
            "TROPLEV tile col {j}"
        );
        assert_eq!(&vv_par[ro], &vv1[..], "PPVVEL tile col {j}");
        assert_eq!(&w_par[r.clone()], &w1[..], "omega->w tile col {j}");
        assert_eq!(&thw_par[r], &thw1[..], "PPTHPW tile col {j}");
        assert_eq!(cape_par.cape[j], c1.cape[0], "FPCICA cape tile col {j}");
        assert_eq!(cape_par.cin[j], c1.cin[0], "FPCICA cin tile col {j}");
        assert_eq!(srh_par.srh[j], s1.srh[0], "SRH tile col {j}");
        assert_eq!(srh_par.storm_u[j], s1.storm_u[0], "FPSTRMM u tile col {j}");
        assert_eq!(srh_par.storm_v[j], s1.storm_v[0], "FPSTRMM v tile col {j}");
    }
}

#[test]
fn apache_927_poro_diff_hybrid_and_empty_batch() {
    let nlev = 15;
    let (ak_src, bk_src) = ifs_like_ab(nlev);
    let (ak_tgt, bk_tgt) = ifs_like_ab(10);
    let nout = 10;

    let ncol = 300; // crosses Rayon tile threshold / multiple tiles
    let mut t = vec![0.0_f64; ncol * nlev];
    let mut u = vec![0.0_f64; ncol * nlev];
    let mut v = vec![0.0_f64; ncol * nlev];
    let mut q = vec![0.0_f64; ncol * nlev];
    let mut tr = vec![0.0_f64; ncol * nlev];
    let mut ps1 = vec![0.0_f64; ncol];
    let mut poro1 = vec![0.0_f64; ncol];
    let mut poro2 = vec![0.0_f64; ncol];

    for j in 0..ncol {
        let phase = (j as f64) * 0.13;
        // Alternate uphill (0 -> 2500 m) and downhill (2500 m -> 0) and flat (1500 -> 1500 m)
        let (z1, z2) = match j % 3 {
            0 => (0.0, 2500.0 * RG),
            1 => (2500.0 * RG, 0.0),
            _ => (1500.0 * RG, 1500.0 * RG),
        };
        poro1[j] = z1;
        poro2[j] = z2;
        ps1[j] = 101325.0 * (-z1 / (RD * 265.0)).exp() + 250.0 * phase.sin();
        for k in 0..nlev {
            let eta = (k as f64 + 0.5) / (nlev as f64);
            let idx = j * nlev + k;
            t[idx] = 215.0 + 75.0 * eta + 2.0 * phase.cos();
            u[idx] = 4.0 + 20.0 * (1.0 - eta) + phase.sin();
            v[idx] = -3.0 + 10.0 * eta + phase.cos();
            q[idx] = 1.0e-5 + 0.012 * eta.powi(3);
            tr[idx] = 1.0 + 0.5 * eta + 0.1 * phase.sin();
        }
    }

    let ps2_unit = fpps_terrain_ps_strided(
        &t,
        Some(&q),
        ncol,
        nlev,
        1,
        &ak_src,
        &bk_src,
        &ps1,
        &poro1,
        &poro2,
    )
    .unwrap();
    assert_eq!(ps2_unit.len(), ncol);
    for j in 0..ncol {
        assert!(ps2_unit[j].is_finite() && ps2_unit[j] > 10000.0);
        if j % 3 == 0 {
            assert!(
                ps2_unit[j] < ps1[j],
                "uphill ps2 should decrease at col {j}"
            );
        } else if j % 3 == 1 {
            assert!(
                ps2_unit[j] > ps1[j],
                "downhill ps2 should increase at col {j}"
            );
        } else {
            assert_eq!(
                ps2_unit[j], ps1[j],
                "equal orography must keep ps invariant"
            );
        }
    }

    // Build explicit per-column target pressures for (ak_tgt, bk_tgt, ps2_unit) to verify Hybrid target parity.
    let mut tp = vec![0.0_f64; ncol * nout];
    for j in 0..ncol {
        for lev in 0..nout {
            let p_top = ak_tgt[lev] + bk_tgt[lev] * ps2_unit[j];
            let p_bot = ak_tgt[lev + 1] + bk_tgt[lev + 1] * ps2_unit[j];
            tp[j * nout + lev] = 0.5 * (p_top + p_bot);
        }
    }

    let cfg = ApacheConfig {
        enable_lescale: true,
        pdpblc: 17500.0,
        use_ctstar: true,
    };

    let out_hyb = apache_remap_927(
        ncol,
        nlev,
        nout,
        &t,
        Some(&u),
        Some(&v),
        Some(&q),
        &[&tr],
        &ak_src,
        &bk_src,
        &ps1,
        ApacheTarget::Hybrid {
            ak: &ak_tgt,
            bk: &bk_tgt,
        },
        Some(&ps2_unit),
        Some(&poro1),
        Some(&poro2),
        None,
        None,
        cfg,
    )
    .unwrap();

    let out_exp = apache_remap_927(
        ncol,
        nlev,
        nout,
        &t,
        Some(&u),
        Some(&v),
        Some(&q),
        &[&tr],
        &ak_src,
        &bk_src,
        &ps1,
        ApacheTarget::PerColumn(fullpos_vertical::FloatSliceIn::F64(&tp)),
        Some(&ps2_unit),
        Some(&poro1),
        Some(&poro2),
        None,
        None,
        cfg,
    )
    .unwrap();

    assert_eq!(
        out_hyb.temperature, out_exp.temperature,
        "Hybrid target must be bit-identical to PerColumn"
    );
    assert_eq!(out_hyb.u, out_exp.u);
    assert_eq!(out_hyb.v, out_exp.v);
    assert_eq!(out_hyb.q, out_exp.q);
    assert_eq!(out_hyb.tracers, out_exp.tracers);

    // Check strided `(1, nlev, ncol)` path produces identical values to unit-stride `(ncol, nlev)`.
    let mut t_strided = vec![0.0_f64; nlev * ncol];
    let mut q_strided = vec![0.0_f64; nlev * ncol];
    let mut tr_strided = vec![0.0_f64; nlev * ncol];
    for j in 0..ncol {
        for k in 0..nlev {
            t_strided[k * ncol + j] = t[j * nlev + k];
            q_strided[k * ncol + j] = q[j * nlev + k];
            tr_strided[k * ncol + j] = tr[j * nlev + k];
        }
    }
    let out_strided = apache_remap_927_strided(
        1,
        nlev,
        ncol,
        nout,
        &t_strided,
        None,
        None,
        Some(&q_strided),
        &[&tr_strided],
        &ak_src,
        &bk_src,
        &ps1,
        ApacheTarget::Hybrid {
            ak: &ak_tgt,
            bk: &bk_tgt,
        },
        Some(&ps2_unit),
        Some(&poro1),
        Some(&poro2),
        None,
        None,
        cfg,
    )
    .unwrap();
    for j in 0..ncol {
        for lev in 0..nout {
            assert_eq!(
                out_strided.temperature[lev * ncol + j],
                out_hyb.temperature[j * nout + lev]
            );
            assert_eq!(
                out_strided.tracers[0][lev * ncol + j],
                out_hyb.tracers[0][j * nout + lev]
            );
        }
    }

    // Check equal-orography lescale=true vs lescale=false parity.
    let col2 = 2;
    let same_oro = [500.0 * RG, 500.0 * RG];
    let ps_same = [100000.0, 95000.0];
    let r_t: Vec<f64> = t[..2 * nlev].to_vec();
    let r_true = apache_remap_927(
        col2,
        nlev,
        nout,
        &r_t,
        None,
        None,
        None,
        &[],
        &ak_src,
        &bk_src,
        &ps_same,
        ApacheTarget::Hybrid {
            ak: &ak_tgt,
            bk: &bk_tgt,
        },
        Some(&ps_same),
        Some(&same_oro),
        Some(&same_oro),
        None,
        None,
        ApacheConfig {
            enable_lescale: true,
            pdpblc: 17500.0,
            use_ctstar: true,
        },
    )
    .unwrap();
    let r_false = apache_remap_927(
        col2,
        nlev,
        nout,
        &r_t,
        None,
        None,
        None,
        &[],
        &ak_src,
        &bk_src,
        &ps_same,
        ApacheTarget::Hybrid {
            ak: &ak_tgt,
            bk: &bk_tgt,
        },
        Some(&ps_same),
        Some(&same_oro),
        Some(&same_oro),
        None,
        None,
        ApacheConfig {
            enable_lescale: false,
            pdpblc: 17500.0,
            use_ctstar: true,
        },
    )
    .unwrap();
    assert_eq!(r_true.temperature, r_false.temperature);

    // Check empty batch (`ncol == 0`) cleanly returns empty vectors without panics.
    let empty_t: Vec<f64> = Vec::new();
    let empty_ps: Vec<f64> = Vec::new();
    let empty_out = apache_remap_927_strided(
        0,
        nlev,
        1,
        nout,
        &empty_t,
        None,
        None,
        None,
        &[],
        &ak_src,
        &bk_src,
        &empty_ps,
        ApacheTarget::Hybrid {
            ak: &ak_tgt,
            bk: &bk_tgt,
        },
        None,
        None,
        None,
        None,
        None,
        cfg,
    )
    .unwrap();
    assert!(empty_out.temperature.is_empty());

    // Check f32 native path runs cleanly with PORO1 != PORO2.
    let t_f32: Vec<f32> = t.iter().map(|&x| x as f32).collect();
    let u_f32: Vec<f32> = u.iter().map(|&x| x as f32).collect();
    let v_f32: Vec<f32> = v.iter().map(|&x| x as f32).collect();
    let q_f32: Vec<f32> = q.iter().map(|&x| x as f32).collect();
    let f32_out = apache_remap_927(
        ncol,
        nlev,
        nout,
        &t_f32,
        Some(&u_f32),
        Some(&v_f32),
        Some(&q_f32),
        &[],
        &ak_src,
        &bk_src,
        &ps1,
        ApacheTarget::Hybrid {
            ak: &ak_tgt,
            bk: &bk_tgt,
        },
        Some(&ps2_unit),
        Some(&poro1),
        Some(&poro2),
        None,
        None,
        cfg,
    )
    .unwrap();
    assert_eq!(f32_out.temperature.len(), ncol * nout);
    for (a, b) in f32_out.temperature.iter().zip(out_hyb.temperature.iter()) {
        assert!(((*a as f64) - b).abs() < 5.0e-3);
    }
}

#[test]
fn test_ppltw_multicolumn_orography_independence_210() {
    // Issue #210: col 0 has elevated orography (orog > 150 * g) while col 1 is at sea level.
    // Col 0 must not contaminate col 1's ilevtop or nlextrap.
    let col0_z = [16_000.0, 11_500.0, 8_000.0, 2_500.0, 2_000.0];
    let col1_z = [14_000.0, 10_500.0, 6_000.0, 150.0, 20.0];
    let mut pgeo = Vec::with_capacity(10);
    pgeo.extend(col0_z.iter().map(|&z| z * RG));
    pgeo.extend(col1_z.iter().map(|&z| z * RG));

    // 1. Subfreezing extrapolation uses col 1's own NLEXTRAP (k=3 at 150 m, NOT col 0's k=4)
    let pt_subf = [
        215.0, 230.0, 245.0, 260.0, 265.0, // col 0
        210.0, 225.0, 240.0, 268.0, 255.0, // col 1: T[k=3]=268, T[k=4]=255
    ];
    let out_multi = ppltw(&pgeo, &pt_subf, 2, 5, 273.15).unwrap();
    let out_col1_solo = ppltw(&pgeo[5..10], &pt_subf[5..10], 1, 5, 273.15).unwrap();
    assert_close(
        out_multi[1],
        out_col1_solo[0],
        1e-12,
        "ppltw col1 nlextrap matches standalone col1",
    );

    // 2. Tropopause bound (RZTROP=11000 m): col 0 has ilevtop=1 (z=11500), col 1 has ilevtop=0 (z=14000)
    // Crossing between k=0 and k=1 in col 1 must be found rather than clipped by col 0's ilevtop=1.
    let pt_trop = [
        220.0, 230.0, 250.0, 265.0, 270.0, // col 0
        270.0, 276.0, 280.0, 285.0, 290.0, // col 1: crosses 273 K between k=0 and k=1
    ];
    let out_trop_multi = ppltw(&pgeo, &pt_trop, 2, 5, 273.0).unwrap();
    let out_trop_col1 = ppltw(&pgeo[5..10], &pt_trop[5..10], 1, 5, 273.0).unwrap();
    assert_close(
        out_trop_multi[1],
        out_trop_col1[0],
        1e-12,
        "ppltw col1 ilevtop matches standalone col1",
    );
    assert_close(
        out_trop_multi[1],
        12_250.0 * RG,
        1e-9,
        "col1 crossing at 12.25 km",
    );
}

#[test]
fn test_streaming_capecin_config_validation_and_foew_tmin_255_283() {
    let (ak, bk) = ifs_like_ab(6);
    let ps = [101_325.0];
    let tc = ThermodynamicConstants::default();

    // Issue #255 item 3: reject unsupported CapeConfig overrides in StreamingCapeCinAccumulator
    let unsupported = [
        CapeConfig::default(), // cape_type = 2
        CapeConfig {
            cape_type: 1,
            pentra: 1.0e-4,
            ..CapeConfig::default()
        },
        CapeConfig {
            cape_type: 1,
            ladae: true,
            ..CapeConfig::default()
        },
        CapeConfig {
            cape_type: 1,
            ldmul: false,
            ..CapeConfig::default()
        },
        CapeConfig {
            cape_type: 1,
            lneige: false,
            ..CapeConfig::default()
        },
        CapeConfig {
            cape_type: 1,
            pmldep: 10_000.0,
            ..CapeConfig::default()
        },
        CapeConfig {
            cape_type: 1,
            gcapepsd: 0.7,
            ..CapeConfig::default()
        },
        CapeConfig {
            cape_type: 1,
            ncapepsd: Some(2),
            ..CapeConfig::default()
        },
    ];
    for cfg in unsupported {
        assert!(
            StreamingCapeCinAccumulator::new_hybrid(&ak, &bk, &ps, None, cfg, 0.0, tc, 8).is_err(),
            "expected InvalidArgument for unsupported CapeConfig: {cfg:?}"
        );
    }

    // Supported surface-parcel config succeeds
    let ok_cfg = CapeConfig {
        cape_type: 1,
        ..CapeConfig::default()
    };
    assert!(
        StreamingCapeCinAccumulator::new_hybrid(&ak, &bk, &ps, None, ok_cfg, 0.0, tc, 8).is_ok()
    );

    // Issue #283 item 4: CapeBounds::t_min > thermo.t_ref() uses liquid branch (delta = 0.0)
    // and t_min == thermo.t_ref() uses fortran_step(0.0) = 1.0 matching OpenIFS FCTTRE.
    let p = [85_000.0_f64, 90_000.0, 95_000.0, 100_000.0];
    let q_sat_1000 = foqs(foew(280.0, 0.0) / 100_000.0) * 1.001;
    let t = [280.0_f64, 280.0, 280.0, 280.0];
    let q = [0.001_f64, 0.001, 0.001, q_sat_1000];
    let warm_bounds = CapeBounds {
        t_min: 280.0,
        ..CapeBounds::default()
    };
    let res =
        fpcincape_with_config_and_bounds(&t, &q, &p, 1, 4, false, 4, &ok_cfg, None, &warm_bounds)
            .unwrap();
    let expected_cape: f64 = [1_usize, 2]
        .iter()
        .map(|&k| {
            let qsat_liq = foqs(foew(280.0, 0.0) / p[k]);
            let ztv1 = 280.0 * (1.0 + RETV * qsat_liq);
            let ztv2 = 280.0 * (1.0 + RETV * q[k]);
            let zrt_env_zdlog = RD * (1.0 + RETV * q[k]) * 280.0 * (p[k + 1] / p[k]).ln();
            (ztv1 / ztv2 - 1.0) * zrt_env_zdlog
        })
        .sum();
    let wrong_ice_cape: f64 = [1_usize, 2]
        .iter()
        .map(|&k| {
            let qsat_ice = foqs(foew(280.0, 1.0) / p[k]);
            let ztv1 = 280.0 * (1.0 + RETV * qsat_ice);
            let ztv2 = 280.0 * (1.0 + RETV * q[k]);
            let zrt_env_zdlog = RD * (1.0 + RETV * q[k]) * 280.0 * (p[k + 1] / p[k]).ln();
            (ztv1 / ztv2 - 1.0) * zrt_env_zdlog
        })
        .sum();
    assert_close(
        res.cape[0],
        expected_cape,
        1e-11,
        "warm t_min=280 uses delta=0.0 liquid foew_tmin",
    );
    assert!((res.cape[0] - wrong_ice_cape).abs() > 1.0);

    // Exact t_min == thermo.t_ref() uses fortran_step(0.0) == 1.0
    let q_sat_tref = foqs(foew(RTT, 1.0) / 100_000.0) * 1.001;
    let t_ref_arr = [RTT; 4];
    let q_ref_arr = [0.001_f64, 0.001, 0.001, q_sat_tref];
    let tref_bounds = CapeBounds {
        t_min: RTT,
        ..CapeBounds::default()
    };
    let res_tref = fpcincape_with_config_and_bounds(
        &t_ref_arr,
        &q_ref_arr,
        &p,
        1,
        4,
        false,
        4,
        &ok_cfg,
        None,
        &tref_bounds,
    )
    .unwrap();
    let expected_tref_cape: f64 = [1_usize, 2]
        .iter()
        .map(|&k| {
            let qsat_ice = foqs(foew(RTT, 1.0) / p[k]);
            let ztv1 = RTT * (1.0 + RETV * qsat_ice);
            let ztv2 = RTT * (1.0 + RETV * q_ref_arr[k]);
            let zrt_env_zdlog = RD * (1.0 + RETV * q_ref_arr[k]) * RTT * (p[k + 1] / p[k]).ln();
            (ztv1 / ztv2 - 1.0) * zrt_env_zdlog
        })
        .sum();
    assert_close(
        res_tref.cape[0],
        expected_tref_cape,
        1e-11,
        "exact t_min == t_ref uses fortran_step(0)=1.0",
    );
}

#[test]
fn issue_440_reversed_hybrid_nan_and_descending_diagnostics() {
    let nlev = 8;
    let (ak, bk) = ifs_like_ab(nlev);
    let ak_rev: Vec<f64> = ak.iter().copied().rev().collect();
    let bk_rev: Vec<f64> = bk.iter().copied().rev().collect();
    let mut ak_nan_end = ak.clone();
    ak_nan_end[nlev] = f64::NAN;
    let mut bk_nan_end = bk.clone();
    bk_nan_end[nlev] = f64::NAN;
    let ps = [100_000.0_f64];

    // 1. Monolithic hybrid kernels reject reversed & tail-NaN (ak, bk)
    assert!(gphpre(&ak_rev, &bk_rev, &ps).is_err());
    assert!(gphpre(&ak_nan_end, &bk, &ps).is_err());
    assert!(gphpre(&ak, &bk_nan_end, &ps).is_err());
    assert!(seapre_hybrid(&[50_000.0], &ak_rev, &bk_rev, None).is_err());
    assert!(seapre_hybrid(&[50_000.0], &ak_nan_end, &bk, None).is_err());

    let t_col = vec![220.0_f64, 215.0, 220.0, 235.0, 252.0, 268.0, 282.0, 295.0];
    let t_col_rev: Vec<f64> = t_col.iter().copied().rev().collect();
    let tr_asc = diagnose_tropopause_hybrid(&t_col, None, 1, nlev, &ak, &bk, &ps, None, 2).unwrap();
    let tr_rev =
        diagnose_tropopause_hybrid(&t_col_rev, None, 1, nlev, &ak_rev, &bk_rev, &ps, None, 2)
            .unwrap();
    assert_close(tr_rev.pressure[0], tr_asc.pressure[0], 1e-11, "tropo_p");
    assert_close(
        tr_rev.temperature[0],
        tr_asc.temperature[0],
        1e-11,
        "tropo_t",
    );
    assert_eq!(
        tr_rev.level_index[0],
        nlev as i32 + 1 - tr_asc.level_index[0]
    );
    let mut ak_nonmono = ak.clone();
    let mut bk_nonmono = bk.clone();
    ak_nonmono.swap(2, 3);
    bk_nonmono.swap(2, 3);
    assert!(diagnose_tropopause_hybrid(
        &t_col,
        None,
        1,
        nlev,
        &ak_nonmono,
        &bk_nonmono,
        &ps,
        None,
        2
    )
    .is_err());
    assert!(
        diagnose_tropopause_hybrid(&t_col, None, 1, nlev, &ak_nan_end, &bk, &ps, None, 2).is_err()
    );

    // 2. SEAPRE descending & NaN / non-monotonic validation
    let pstpre_asc = [20_000.0_f64, 50_000.0, 85_000.0, 100_000.0];
    let pstpre_desc: Vec<f64> = pstpre_asc.iter().copied().rev().collect();
    for &p_tgt in &[500.0_f64, 20_000.0, 65_000.0, 100_000.0, 105_000.0] {
        let i_asc = seapre(p_tgt, &pstpre_asc).unwrap();
        let i_desc = seapre(p_tgt, &pstpre_desc).unwrap();
        assert_close(
            pstpre_desc[i_desc - 1],
            pstpre_asc[i_asc - 1],
            1e-12,
            "seapre",
        );
    }
    let idx_batch_asc = seapre_batch(&[500.0, 65_000.0, 105_000.0], &pstpre_asc).unwrap();
    let idx_batch_desc = seapre_batch(&[500.0, 65_000.0, 105_000.0], &pstpre_desc).unwrap();
    for (ia, id) in idx_batch_asc.iter().zip(idx_batch_desc.iter()) {
        assert_close(
            pstpre_desc[(*id - 1) as usize],
            pstpre_asc[(*ia - 1) as usize],
            1e-12,
            "seapre_batch",
        );
    }
    assert!(seapre(50_000.0, &[20_000.0, f64::NAN, 85_000.0, 100_000.0]).is_err());
    assert!(seapre(50_000.0, &[20_000.0, 85_000.0, 50_000.0, 100_000.0]).is_err());

    // 3. TROPLEV & diagnose_tropopause_pressure on descending 1D/2D pressure
    let p_asc = [
        5_000.0_f64,
        10_000.0,
        20_000.0,
        30_000.0,
        50_000.0,
        70_000.0,
        85_000.0,
        100_000.0,
    ];
    let p_desc: Vec<f64> = p_asc.iter().copied().rev().collect();
    let t_trop_a = [222.0_f64, 215.0, 213.0, 225.0, 250.0, 270.0, 282.0, 292.0];
    let q_trop_a = [2e-6_f64, 2.5e-6, 4e-6, 5e-5, 5e-4, 2e-3, 6e-3, 1.2e-2];
    let t_trop_d: Vec<f64> = t_trop_a.iter().copied().rev().collect();
    let q_trop_d: Vec<f64> = q_trop_a.iter().copied().rev().collect();
    let kt_a = troplev(&t_trop_a, Some(&q_trop_a), &p_asc, 1, nlev, true, false).unwrap();
    let kt_d = troplev(&t_trop_d, Some(&q_trop_d), &p_desc, 1, nlev, true, false).unwrap();
    assert_eq!(kt_d[0], nlev as i32 + 1 - kt_a[0]);
    for &is_1d in &[true, false] {
        for mode in 0..=4 {
            let ref_t = diagnose_tropopause_pressure(
                &t_trop_a,
                Some(&q_trop_a),
                &p_asc,
                None,
                1,
                nlev,
                is_1d,
                mode,
            )
            .unwrap();
            let got_t = diagnose_tropopause_pressure(
                &t_trop_d,
                Some(&q_trop_d),
                &p_desc,
                None,
                1,
                nlev,
                is_1d,
                mode,
            )
            .unwrap();
            assert_close(got_t.pressure[0], ref_t.pressure[0], 1e-11, "trop p");
            assert_close(got_t.temperature[0], ref_t.temperature[0], 1e-11, "trop t");
            assert_eq!(got_t.level_index[0], nlev as i32 + 1 - ref_t.level_index[0]);
        }
    }
    assert!(diagnose_tropopause_pressure(
        &t_trop_a,
        None,
        &[100_000.0, 50_000.0, 70_000.0, 30_000.0, 20_000.0, 10_000.0, 8_000.0, 5_000.0],
        None,
        1,
        nlev,
        true,
        2
    )
    .is_err());

    // 4. FPCICA & FPCINCAPE on descending pressure + reversed hybrid
    let p_cape_a = [
        10_000.0_f64,
        20_000.0,
        35_000.0,
        50_000.0,
        70_000.0,
        85_000.0,
        95_000.0,
        100_000.0,
    ];
    let p_cape_d: Vec<f64> = p_cape_a.iter().copied().rev().collect();
    let t_cape_a = [205.0_f64, 218.0, 238.0, 256.0, 274.0, 285.0, 294.0, 300.0];
    let q_cape_a = [1e-5_f64, 5e-5, 3e-4, 1.5e-3, 5e-3, 1.0e-2, 1.5e-2, 1.8e-2];
    let t_cape_d: Vec<f64> = t_cape_a.iter().copied().rev().collect();
    let q_cape_d: Vec<f64> = q_cape_a.iter().copied().rev().collect();
    let cfg_sb = CapeConfig::default();
    let res_ca = fpcica(
        &t_cape_a, &q_cape_a, &p_cape_a, 1, nlev, true, None, &cfg_sb,
    )
    .unwrap();
    let res_cd = fpcica(
        &t_cape_d, &q_cape_d, &p_cape_d, 1, nlev, true, None, &cfg_sb,
    )
    .unwrap();
    assert!(res_ca.cape[0] > 0.0);
    assert_close(res_cd.cape[0], res_ca.cape[0], 1e-11, "fpcica desc cape");
    assert_close(res_cd.cin[0], res_ca.cin[0], 1e-11, "fpcica desc cin");
    let res_in_a = fpcincape_with_config_and_bounds(
        &t_cape_a,
        &q_cape_a,
        &p_cape_a,
        1,
        nlev,
        true,
        nlev as i32,
        &cfg_sb,
        None,
        &CapeBounds::default(),
    )
    .unwrap();
    let res_in_d = fpcincape_with_config_and_bounds(
        &t_cape_d,
        &q_cape_d,
        &p_cape_d,
        1,
        nlev,
        true,
        nlev as i32,
        &cfg_sb,
        None,
        &CapeBounds::default(),
    )
    .unwrap();
    assert_close(
        res_in_d.cape[0],
        res_in_a.cape[0],
        1e-11,
        "fpcincape desc cape",
    );

    let res_hyb_a =
        fpcica_hybrid(&t_cape_a, &q_cape_a, 1, nlev, &ak, &bk, &ps, None, &cfg_sb).unwrap();
    let res_hyb_r = fpcica_hybrid(
        &t_cape_d, &q_cape_d, 1, nlev, &ak_rev, &bk_rev, &ps, None, &cfg_sb,
    )
    .unwrap();
    assert_close(
        res_hyb_r.cape[0],
        res_hyb_a.cape[0],
        1e-11,
        "fpcica_hybrid rev",
    );

    // 5. FPSRH / FPSTRMM / diagnose_srh_geopotential / diagnose_srh_hybrid bottom-up & reversed
    let geop_td = [80_000.0_f64, 60_000.0, 40_000.0, 20_000.0, 500.0];
    let geop_bu: Vec<f64> = geop_td.iter().copied().rev().collect();
    let u_td = [15.0_f64, 12.0, 8.0, 4.0, 0.0];
    let v_td = [0.0_f64, 4.0, 8.0, 4.0, 0.0];
    let u_bu: Vec<f64> = u_td.iter().copied().rev().collect();
    let v_bu: Vec<f64> = v_td.iter().copied().rev().collect();
    let p_td = [20_000.0_f64, 40_000.0, 60_000.0, 80_000.0, 100_000.0];
    let p_bu: Vec<f64> = p_td.iter().copied().rev().collect();
    let dp_neg = [-20_000.0_f64; 5];
    let srh_td = fpsrh(&u_td, &v_td, &[0.0], &geop_td, &[5.0], &[2.0], 1, 5, 3000.0).unwrap();
    let srh_bu = fpsrh(&u_bu, &v_bu, &[0.0], &geop_bu, &[5.0], &[2.0], 1, 5, 3000.0).unwrap();
    assert!(srh_td[0].abs() > 1.0);
    assert_close(srh_bu[0], srh_td[0], 1e-11, "fpsrh bottom-up");
    let strm_td = fpstrmm(&u_td, &v_td, &dp_neg, &p_td, &[0.0], &geop_td, 1, 5, 6000.0).unwrap();
    let strm_bu = fpstrmm(&u_bu, &v_bu, &dp_neg, &p_bu, &[0.0], &geop_bu, 1, 5, 6000.0).unwrap();
    assert_close(strm_bu.0[0], strm_td.0[0], 1e-11, "fpstrmm u bottom-up");
    assert_close(strm_bu.1[0], strm_td.1[0], 1e-11, "fpstrmm v bottom-up");
    let g_td = diagnose_srh_geopotential(
        &u_td,
        &v_td,
        &geop_td,
        &[0.0],
        Some(&p_td),
        Some(&dp_neg),
        1,
        5,
        3000.0,
        StormMotionMode::BunkersRight,
        None,
        None,
    )
    .unwrap();
    let g_bu = diagnose_srh_geopotential(
        &u_bu,
        &v_bu,
        &geop_bu,
        &[0.0],
        Some(&p_bu),
        Some(&dp_neg),
        1,
        5,
        3000.0,
        StormMotionMode::BunkersRight,
        None,
        None,
    )
    .unwrap();
    assert_close(g_bu.srh[0], g_td.srh[0], 1e-11, "bunkers srh bottom-up");

    let u_h_a = [15.0_f64, 13.0, 11.0, 9.0, 7.0, 5.0, 3.0, 1.0];
    let v_h_a = [0.0_f64, 1.0, 3.0, 5.0, 6.0, 5.0, 3.0, 1.0];
    let u_h_r: Vec<f64> = u_h_a.iter().copied().rev().collect();
    let v_h_r: Vec<f64> = v_h_a.iter().copied().rev().collect();
    let q_h_a = [1e-5_f64; 8];
    let srh_hyb_a = diagnose_srh_hybrid(
        &u_h_a,
        &v_h_a,
        &t_cape_a,
        Some(&q_h_a),
        1,
        nlev,
        &ak,
        &bk,
        &ps,
        &[0.0],
        3000.0,
        StormMotionMode::Explicit,
        Some(&[4.0]),
        Some(&[2.0]),
    )
    .unwrap();
    let srh_hyb_r = diagnose_srh_hybrid(
        &u_h_r,
        &v_h_r,
        &t_cape_d,
        Some(&q_h_a),
        1,
        nlev,
        &ak_rev,
        &bk_rev,
        &ps,
        &[0.0],
        3000.0,
        StormMotionMode::Explicit,
        Some(&[4.0]),
        Some(&[2.0]),
    )
    .unwrap();
    assert_close(srh_hyb_r.srh[0], srh_hyb_a.srh[0], 1e-11, "srh_hybrid rev");
}

#[test]
fn apache_per_column_nan_targets_propagate_and_reject_bad() {
    let nlev = 3usize;
    let ncol = 2usize;
    let nout = 2usize;
    let ak = [0.0, 20_000.0, 50_000.0, 0.0];
    let bk = [0.0, 0.0, 0.0, 1.0];
    let ps1 = [100_000.0, 99_000.0];
    let ps2 = [95_000.0, 96_000.0];
    let poro1 = [0.0, 1000.0];
    let poro2 = [2500.0, 3000.0];
    let t = [220.0_f64, 250.0, 280.0, 222.0, 252.0, 282.0];
    let u = [10.0_f64, 8.0, 6.0, 12.0, 9.0, 7.0];
    let v = [1.0_f64, 2.0, 3.0, -1.0, 0.0, 1.0];
    let q = [1e-4_f64, 2e-3, 8e-3, 1e-4, 3e-3, 9e-3];
    let targets = [f64::NAN, 85_000.0, 50_000.0, f64::NAN];
    let ref_targets = [50_000.0, 85_000.0, 50_000.0, 85_000.0];

    for enable_lescale in [false, true] {
        let cfg = ApacheConfig {
            enable_lescale,
            ..ApacheConfig::default()
        };
        let out = apache_remap_927(
            ncol,
            nlev,
            nout,
            &t,
            Some(&u),
            Some(&v),
            Some(&q),
            &[],
            &ak,
            &bk,
            &ps1,
            ApacheTarget::PerColumn(fullpos_vertical::FloatSliceIn::F64(&targets)),
            Some(&ps2),
            Some(&poro1),
            Some(&poro2),
            None,
            None,
            cfg,
        )
        .unwrap();
        let ref_out = apache_remap_927(
            ncol,
            nlev,
            nout,
            &t,
            Some(&u),
            Some(&v),
            Some(&q),
            &[],
            &ak,
            &bk,
            &ps1,
            ApacheTarget::PerColumn(fullpos_vertical::FloatSliceIn::F64(&ref_targets)),
            Some(&ps2),
            Some(&poro1),
            Some(&poro2),
            None,
            None,
            cfg,
        )
        .unwrap();
        assert!(out.temperature[0].is_nan());
        assert!(out.temperature[3].is_nan());
        assert!(out.u.as_ref().unwrap()[0].is_nan());
        assert!(out.v.as_ref().unwrap()[3].is_nan());
        assert!(out.q.as_ref().unwrap()[0].is_nan());
        assert_close(
            out.temperature[1],
            ref_out.temperature[1],
            1e-12,
            "apache col0 lev1",
        );
        assert_close(
            out.temperature[2],
            ref_out.temperature[2],
            1e-12,
            "apache col1 lev0",
        );
        assert_close(
            out.u.as_ref().unwrap()[1],
            ref_out.u.as_ref().unwrap()[1],
            1e-12,
            "apache u col0 lev1",
        );
        assert_close(
            out.q.as_ref().unwrap()[2],
            ref_out.q.as_ref().unwrap()[2],
            1e-12,
            "apache q col1 lev0",
        );
    }

    for bad in [0.0, -5.0, f64::INFINITY, f64::NEG_INFINITY] {
        let bad_t = [bad, 50_000.0, 50_000.0, 50_000.0];
        let err = apache_remap_927(
            ncol,
            nlev,
            nout,
            &t,
            None,
            None,
            None,
            &[],
            &ak,
            &bk,
            &ps1,
            ApacheTarget::PerColumn(fullpos_vertical::FloatSliceIn::F64(&bad_t)),
            None,
            None,
            None,
            None,
            None,
            ApacheConfig::default(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("target pressure"));
    }
}

#[test]
fn test_f32_per_column_targets_parity_and_validation() {
    use fullpos_core::FloatSliceRef;
    use fullpos_vertical::{FloatSliceIn, PpExtrapConfig};

    let n_outer = 3;
    let n_inner = 4;
    let ncol = n_outer * n_inner;
    let nlev = 6;
    let nout = 4;

    let mut ak = Vec::with_capacity(nlev + 1);
    let mut bk = Vec::with_capacity(nlev + 1);
    for k in 0..=nlev {
        let s = (k as f64) / (nlev as f64);
        ak.push(20_000.0 * s * (1.0 - s));
        bk.push(s * s);
    }

    let ps: Vec<f64> = (0..ncol).map(|j| 96_000.0 + (j as f64) * 500.0).collect();
    let orog: Vec<f64> = (0..ncol).map(|j| (j as f64) * 250.0).collect();

    let mut t32 = Vec::with_capacity(ncol * nlev);
    let mut u32 = Vec::with_capacity(ncol * nlev);
    let mut v32 = Vec::with_capacity(ncol * nlev);
    let mut q32 = Vec::with_capacity(ncol * nlev);
    for j in 0..ncol {
        for k in 0..nlev {
            let frac = (k as f32) / ((nlev - 1) as f32);
            t32.push(215.0 + 75.0 * frac + (j as f32) * 0.25);
            u32.push(20.0 - 15.0 * frac + (j as f32) * 0.1);
            v32.push(-5.0 + 10.0 * frac - (j as f32) * 0.05);
            q32.push(1.0e-5 + 1.0e-2 * frac * frac);
        }
    }

    let mut tgt32_2d = Vec::with_capacity(ncol * nout);
    for j in 0..ncol {
        for l in 0..nout {
            tgt32_2d.push(20_000.0 + (l as f32) * 22_000.0 + (j as f32) * 150.0);
        }
    }
    tgt32_2d[1] = f32::NAN;
    let tgt64_2d: Vec<f64> = tgt32_2d.iter().map(|&v| f64::from(v)).collect();

    // 1. APACHE 2D via apache_remap_927 & apache_pressure_interpolate_slices
    let ap_f32 = apache_remap_927(
        ncol,
        nlev,
        nout,
        &t32,
        Some(&u32),
        Some(&v32),
        Some(&q32),
        &[],
        &ak,
        &bk,
        &ps,
        ApacheTarget::PerColumn(FloatSliceIn::F32(&tgt32_2d)),
        None,
        None,
        None,
        None,
        None,
        ApacheConfig::default(),
    )
    .unwrap();
    let ap_f64 = apache_remap_927(
        ncol,
        nlev,
        nout,
        &t32,
        Some(&u32),
        Some(&v32),
        Some(&q32),
        &[],
        &ak,
        &bk,
        &ps,
        ApacheTarget::PerColumn(FloatSliceIn::F64(&tgt64_2d)),
        None,
        None,
        None,
        None,
        None,
        ApacheConfig::default(),
    )
    .unwrap();
    assert_eq!(ap_f32.temperature.len(), ncol * nout);
    assert!(ap_f32.temperature[1].is_nan());
    for i in 0..ncol * nout {
        if ap_f64.temperature[i].is_nan() {
            assert!(ap_f32.temperature[i].is_nan());
        } else {
            assert_eq!(ap_f32.temperature[i], ap_f64.temperature[i]);
            assert_eq!(ap_f32.u.as_ref().unwrap()[i], ap_f64.u.as_ref().unwrap()[i]);
            assert_eq!(ap_f32.v.as_ref().unwrap()[i], ap_f64.v.as_ref().unwrap()[i]);
            assert_eq!(ap_f32.q.as_ref().unwrap()[i], ap_f64.q.as_ref().unwrap()[i]);
        }
    }

    let ap_sl_f32 = apache_pressure_interpolate_slices(
        ncol,
        nlev,
        nout,
        &t32,
        &u32,
        &v32,
        &q32,
        &ak,
        &bk,
        &ps,
        FloatSliceRef::F32(&tgt32_2d),
        None,
        false,
        None,
    )
    .unwrap();
    let ap_sl_f64 = apache_pressure_interpolate(
        ncol, nlev, nout, &t32, &u32, &v32, &q32, &ak, &bk, &ps, &tgt64_2d, None, false,
    )
    .unwrap();
    for i in 0..ncol * nout {
        if ap_sl_f64.temperature[i].is_nan() {
            assert!(ap_sl_f32.temperature[i].is_nan());
        } else {
            assert_eq!(ap_sl_f32.temperature[i], ap_sl_f64.temperature[i]);
            assert_eq!(ap_sl_f32.u[i], ap_sl_f64.u[i]);
            assert_eq!(ap_sl_f32.v[i], ap_sl_f64.v[i]);
            assert_eq!(ap_sl_f32.q[i], ap_sl_f64.q[i]);
        }
    }

    // 2. APACHE 3D strided via apache_remap_927_strided
    let mut t32_strided = vec![0.0_f32; n_outer * nlev * n_inner];
    let mut tgt32_strided = vec![0.0_f32; n_outer * nout * n_inner];
    for o in 0..n_outer {
        for i in 0..n_inner {
            let j = o * n_inner + i;
            for k in 0..nlev {
                t32_strided[o * nlev * n_inner + k * n_inner + i] = t32[j * nlev + k];
            }
            for l in 0..nout {
                tgt32_strided[o * nout * n_inner + l * n_inner + i] = tgt32_2d[j * nout + l];
            }
        }
    }
    let tgt64_strided: Vec<f64> = tgt32_strided.iter().map(|&v| f64::from(v)).collect();
    let s_f32 = apache_remap_927_strided(
        n_outer,
        nlev,
        n_inner,
        nout,
        &t32_strided,
        None,
        None,
        None,
        &[],
        &ak,
        &bk,
        &ps,
        ApacheTarget::PerColumn(FloatSliceIn::F32(&tgt32_strided)),
        None,
        None,
        None,
        None,
        None,
        ApacheConfig::default(),
    )
    .unwrap();
    let s_f64 = apache_remap_927_strided(
        n_outer,
        nlev,
        n_inner,
        nout,
        &t32_strided,
        None,
        None,
        None,
        &[],
        &ak,
        &bk,
        &ps,
        ApacheTarget::PerColumn(FloatSliceIn::F64(&tgt64_strided)),
        None,
        None,
        None,
        None,
        None,
        ApacheConfig::default(),
    )
    .unwrap();
    for i in 0..s_f64.temperature.len() {
        if s_f64.temperature[i].is_nan() {
            assert!(s_f32.temperature[i].is_nan());
        } else {
            assert_eq!(s_f32.temperature[i], s_f64.temperature[i]);
        }
    }

    // 3. column_pressure_ppq / ppt / ppuv / ppgeop *_slices parity
    let q_f32 = column_pressure_ppq_slices(
        &q32,
        ncol,
        nlev,
        nout,
        &ak,
        &bk,
        &ps,
        FloatSliceRef::F32(&tgt32_2d),
    )
    .unwrap();
    let q_f64 = column_pressure_ppq(&q32, ncol, nlev, nout, &ak, &bk, &ps, &tgt64_2d).unwrap();
    let t_f32 = column_pressure_ppt_with_config_slices(
        &t32,
        ncol,
        nlev,
        nout,
        &ak,
        &bk,
        &ps,
        FloatSliceRef::F32(&tgt32_2d),
        None,
        &PpExtrapConfig::default(),
    )
    .unwrap();
    let t_f64 = column_pressure_ppt(&t32, ncol, nlev, nout, &ak, &bk, &ps, &tgt64_2d).unwrap();
    let (uo_f32, vo_f32) = column_pressure_ppuv_slices(
        &u32,
        &v32,
        ncol,
        nlev,
        nout,
        &ak,
        &bk,
        &ps,
        FloatSliceRef::F32(&tgt32_2d),
    )
    .unwrap();
    let (uo_f64, vo_f64) =
        column_pressure_ppuv(&u32, &v32, ncol, nlev, nout, &ak, &bk, &ps, &tgt64_2d).unwrap();
    let z_f32 = column_pressure_ppgeop_with_config_slices(
        &t32,
        Some(&q32),
        ncol,
        nlev,
        nout,
        &ak,
        &bk,
        &ps,
        &orog,
        FloatSliceRef::F32(&tgt32_2d),
        false,
        None,
        &PpExtrapConfig::default(),
    )
    .unwrap();
    let z_f64 = column_pressure_ppgeop(
        &t32,
        Some(&q32),
        ncol,
        nlev,
        nout,
        &ak,
        &bk,
        &ps,
        &orog,
        &tgt64_2d,
        false,
    )
    .unwrap();

    for i in 0..ncol * nout {
        if q_f64[i].is_nan() {
            assert!(q_f32[i].is_nan());
            assert!(t_f32[i].is_nan());
            assert!(uo_f32[i].is_nan());
            assert!(vo_f32[i].is_nan());
            assert!(z_f32[i].is_nan());
        } else {
            assert_eq!(q_f32[i], q_f64[i]);
            assert_eq!(t_f32[i], t_f64[i]);
            assert_eq!(uo_f32[i], uo_f64[i]);
            assert_eq!(vo_f32[i], vo_f64[i]);
            assert_eq!(z_f32[i], z_f64[i]);
        }
    }

    // 4. Invalid f32 target pressures (0.0, negative, +inf, -inf) must fail fast
    for bad in [0.0_f32, -10.0_f32, f32::INFINITY, f32::NEG_INFINITY] {
        let mut bad_2d = tgt32_2d.clone();
        bad_2d[3] = bad;
        assert!(apache_remap_927(
            ncol,
            nlev,
            nout,
            &t32,
            None,
            None,
            None,
            &[],
            &ak,
            &bk,
            &ps,
            ApacheTarget::PerColumn(FloatSliceIn::F32(&bad_2d)),
            None,
            None,
            None,
            None,
            None,
            ApacheConfig::default(),
        )
        .is_err());

        let mut bad_strided = tgt32_strided.clone();
        bad_strided[2] = bad;
        assert!(apache_remap_927_strided(
            n_outer,
            nlev,
            n_inner,
            nout,
            &t32_strided,
            None,
            None,
            None,
            &[],
            &ak,
            &bk,
            &ps,
            ApacheTarget::PerColumn(FloatSliceIn::F32(&bad_strided)),
            None,
            None,
            None,
            None,
            None,
            ApacheConfig::default(),
        )
        .is_err());

        assert!(column_pressure_ppq_slices(
            &q32,
            ncol,
            nlev,
            nout,
            &ak,
            &bk,
            &ps,
            FloatSliceRef::F32(&bad_2d),
        )
        .is_err());
        assert!(column_pressure_ppt_with_config_slices(
            &t32,
            ncol,
            nlev,
            nout,
            &ak,
            &bk,
            &ps,
            FloatSliceRef::F32(&bad_2d),
            None,
            &PpExtrapConfig::default(),
        )
        .is_err());
        assert!(column_pressure_ppuv_slices(
            &u32,
            &v32,
            ncol,
            nlev,
            nout,
            &ak,
            &bk,
            &ps,
            FloatSliceRef::F32(&bad_2d),
        )
        .is_err());
        assert!(column_pressure_ppgeop_with_config_slices(
            &t32,
            Some(&q32),
            ncol,
            nlev,
            nout,
            &ak,
            &bk,
            &ps,
            &orog,
            FloatSliceRef::F32(&bad_2d),
            false,
            None,
            &PpExtrapConfig::default(),
        )
        .is_err());
        assert!(fullpos_vertical::column_pressure_ppvvel_slices(
            &v32,
            ncol,
            nlev,
            nout,
            &ak,
            &bk,
            &ps,
            FloatSliceRef::F32(&bad_2d),
            false,
        )
        .is_err());
        assert!(fullpos_vertical::column_pressure_pp2dint_slices(
            &t32,
            ncol,
            nlev,
            nout,
            &ak,
            &bk,
            &ps,
            FloatSliceRef::F32(&bad_2d),
            false,
        )
        .is_err());
    }

    // 5. ppvvel & pp2dint f32 vs f64 target parity (including 1D f32 log_pressure=false)
    let vv_f32 = fullpos_vertical::column_pressure_ppvvel_slices(
        &v32,
        ncol,
        nlev,
        nout,
        &ak,
        &bk,
        &ps,
        FloatSliceRef::F32(&tgt32_2d),
        false,
    )
    .unwrap();
    let vv_f64 = fullpos_vertical::column_pressure_ppvvel_slices(
        &v32,
        ncol,
        nlev,
        nout,
        &ak,
        &bk,
        &ps,
        FloatSliceRef::F64(&tgt64_2d),
        false,
    )
    .unwrap();
    for log_p in [false, true] {
        let p2d_f32 = fullpos_vertical::column_pressure_pp2dint_slices(
            &t32,
            ncol,
            nlev,
            nout,
            &ak,
            &bk,
            &ps,
            FloatSliceRef::F32(&tgt32_2d),
            log_p,
        )
        .unwrap();
        let p2d_f64 = fullpos_vertical::column_pressure_pp2dint_slices(
            &t32,
            ncol,
            nlev,
            nout,
            &ak,
            &bk,
            &ps,
            FloatSliceRef::F64(&tgt64_2d),
            log_p,
        )
        .unwrap();
        for i in 0..ncol * nout {
            if p2d_f64[i].is_nan() {
                assert!(p2d_f32[i].is_nan());
            } else {
                assert_eq!(p2d_f32[i].to_bits(), p2d_f64[i].to_bits());
            }
        }
    }
    for i in 0..ncol * nout {
        if vv_f64[i].is_nan() {
            assert!(vv_f32[i].is_nan());
        } else {
            assert_eq!(vv_f32[i].to_bits(), vv_f64[i].to_bits());
        }
    }
}
