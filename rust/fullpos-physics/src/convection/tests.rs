//! Unit tests for `convection::mod`, `convection::cape_plume`, and `convection::updraft`.

use fullpos_core::constants::{RCPD, RD, RG, RTT};
use fullpos_core::thermo_constants::ThermodynamicConstants;
use fullpos_core::FullposError;

use super::cape_plume::{
    diagnose_cape_cin_batch, diagnose_cape_cin_batch_with_constants,
    diagnose_convective_base_batch, diagnose_convective_base_batch_with_constants,
    diagnose_edmf_pbl_batch, diagnose_edmf_pbl_batch_with_constants,
};
use super::updraft::{
    diagnose_convective_ascent_batch, diagnose_convective_ascent_batch_with_constants,
    diagnose_convective_cloud_diag_batch, diagnose_convective_cloud_diag_batch_with_constants,
};
use super::{
    compute_njkt_from_pressure, diagnose_convective_env_init_batch,
    diagnose_convective_env_init_batch_with_constants, resolve_custom_convection,
    use_default_convection, ConvectionConstants, ConvectionDiagConfig, ResolvedConvectionConstants,
    NO_LEVEL_U32,
};
use crate::moist_thermo::{
    cuadjtq_conv_point, foealfcu_with_span, satur_conv_with_tc, CuadjtqMode, SaturFlag,
};
use fullpos_core::thermo_constants::default_custom_thermo;

fn build_sounding_grid(
    nlev: usize,
    t_sfc: f64,
    q_sfc: f64,
    lapse: f64,
    rh: f64,
    pressure_exp: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let p_top = 1_500.0;
    let p_sfc = 101_325.0;
    let mut p_h = vec![0.0; nlev + 1];
    for k in 0..=nlev {
        let frac = (k as f64) / (nlev as f64);
        p_h[k] = p_top + (p_sfc - p_top) * frac.powf(pressure_exp);
    }
    p_h[0] = 500.0;
    p_h[nlev] = p_sfc;

    let mut p = vec![0.0; nlev];
    let mut t = vec![0.0; nlev];
    let mut q = vec![0.0; nlev];
    let mut z = vec![0.0; nlev];
    let mut z_h = vec![0.0; nlev + 1];

    for k in (0..nlev).rev() {
        p[k] = 0.5 * (p_h[k] + p_h[k + 1]);
        let dz_approx = 7_500.0 * (p_h[k + 1] / p_h[k]).ln();
        z_h[k] = z_h[k + 1] + dz_approx;
        z[k] = 0.5 * (z_h[k] + z_h[k + 1]);
        t[k] = (t_sfc - lapse * z[k]).max(195.0);
        let qs = satur_conv_with_tc(
            p[k],
            t[k],
            SaturFlag::Convection,
            false,
            38.0,
            1.0 / 38.0,
            default_custom_thermo(),
        );
        q[k] = if k == nlev - 1 {
            q_sfc
        } else {
            (rh * qs).min(q_sfc)
        };
    }
    let geom: Vec<f64> = z.iter().map(|&zv| zv * RG).collect();
    let geom_h: Vec<f64> = z_h.iter().map(|&zv| zv * RG).collect();
    (p, p_h, t, q, geom, geom_h)
}

fn build_sounding(
    nlev: usize,
    t_sfc: f64,
    q_sfc: f64,
    lapse: f64,
    rh: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    build_sounding_grid(nlev, t_sfc, q_sfc, lapse, rh, 2.0)
}

fn to_f32(v: &[f64]) -> Vec<f32> {
    v.iter().map(|&x| x as f32).collect()
}

#[test]
fn convection_constants_validation_and_glaciation_behave_as_cy49r1() {
    let cfg = ConvectionDiagConfig::default();
    assert_eq!(cfg.entrainment_rate, 1.75e-3);
    assert_eq!(cfg.cape_threshold_j_kg, 175.0);
    let converted = cfg.to_convection_constants();
    assert_eq!(converted.entrorg, 1.75e-3);
    assert_eq!(converted.ligh_cape_min, 175.0);
    assert!(converted.is_default());

    let def = ConvectionConstants::default();
    assert!(def.is_default());
    assert!(def.validate().is_ok());
    assert!(use_default_convection(None));
    assert!(use_default_convection(Some(&def)));

    let res_glac = ResolvedConvectionConstants::new(def).unwrap();
    assert_eq!(res_glac.rticecu_offset, 38.0);
    assert!((res_glac.inv_rticecu_span - 1.0 / 38.0).abs() < 1.0e-15);

    let mut no_glac = def;
    no_glac.lmfglac = false;
    assert!(!use_default_convection(Some(&no_glac)));
    let res_noglac = resolve_custom_convection(Some(&no_glac)).unwrap();
    assert_eq!(res_noglac.0.rticecu_offset, 23.0);

    // Check CY49R1 glaciated FOEALFCU at T = RTT - 23 K: > 0 when lmfglac=true, 0 when false
    let a_glac = foealfcu_with_span(
        RTT - 23.0,
        RTT,
        res_glac.rticecu_offset,
        res_glac.inv_rticecu_span,
    );
    let a_noglac = foealfcu_with_span(
        RTT - 23.0,
        RTT,
        res_noglac.0.rticecu_offset,
        res_noglac.0.inv_rticecu_span,
    );
    assert!(a_glac > 0.15);
    assert_eq!(a_noglac, 0.0);

    // Invalid constant checks
    let mut bad = def;
    bad.entrorg = -1.0;
    assert!(bad.validate().is_err());

    let mut bad_nan = def;
    bad_nan.rprcon = f64::NAN;
    assert!(bad_nan.validate().is_err());

    let mut bad_rhebc = def;
    bad_rhebc.rhebc = 1.2;
    assert!(bad_rhebc.validate().is_err());

    let mut bad_ml = def;
    bad_ml.cuancape_ml50_pa = 12_000.0;
    assert!(bad_ml.validate().is_err());

    let mut bad_cb = def;
    bad_cb.ligh_cbase_min_km = 5.0;
    assert!(bad_cb.validate().is_err());

    let mut bad_cin = def;
    bad_cin.rmincin = 10.0;
    assert!(bad_cin.validate().is_err());
}

#[test]
fn compute_njkt_from_pressure_matches_sucumf_thresholds() {
    let p_ref = [
        100.0, 2_000.0, 5_000.0, 8_000.0, 12_000.0, 30_000.0, 40_000.0, 55_000.0, 75_000.0,
        88_000.0, 96_000.0, 100_000.0,
    ];
    let njkt = compute_njkt_from_pressure(&p_ref);
    assert_eq!(njkt.njkt8, 1);
    assert_eq!(njkt.njkt2, 3);
    assert_eq!(njkt.njkt7, 4);
    assert_eq!(njkt.njkt1, 6);
    assert_eq!(njkt.njkt5, 7);
    assert_eq!(njkt.njkt6, 8);
    assert_eq!(njkt.njkt4, 9);
    assert_eq!(njkt.njkt3, 9);
}

#[test]
fn cuinin_env_init_supports_nonlinear_ldphylin_f32_and_errors() {
    let nlev = 12;
    let (p, p_h, t, q, geom, geom_h) = build_sounding(nlev, 300.0, 0.018, 0.0068, 0.75);
    let q_sen: Vec<f64> = (0..nlev)
        .map(|k| {
            satur_conv_with_tc(
                p[k],
                t[k],
                SaturFlag::Convection,
                false,
                38.0,
                1.0 / 38.0,
                default_custom_thermo(),
            )
        })
        .collect();
    let u = vec![5.0; nlev];
    let v = vec![-2.0; nlev];

    let out = diagnose_convective_env_init_batch(
        &t,
        &q,
        &q_sen,
        Some(&u),
        Some(&v),
        &geom,
        &geom_h,
        &p_h,
        nlev,
        1,
        None,
        false,
        None,
    )
    .unwrap();
    assert_eq!(out.t_enh.len(), nlev);
    assert_eq!(out.t_enh[0], t[0]);
    assert_eq!(out.q_enh[0], q[0]);
    assert_eq!(out.q_enh[nlev - 1], q[nlev - 1]);
    assert!(out.klab.iter().all(|&x| x == 0));

    let out_lin = diagnose_convective_env_init_batch_with_constants(
        &t,
        &q,
        &q_sen,
        None,
        None,
        &geom,
        &geom_h,
        &p_h,
        nlev,
        1,
        Some(2),
        true,
        None,
        None,
    )
    .unwrap();
    assert!(out_lin.t_enh.iter().all(|x| x.is_finite()));

    let out_f32 = diagnose_convective_env_init_batch(
        &to_f32(&t),
        &to_f32(&q),
        &to_f32(&q_sen),
        None,
        None,
        &to_f32(&geom),
        &to_f32(&geom_h),
        &to_f32(&p_h),
        nlev,
        1,
        None,
        false,
        None,
    )
    .unwrap();
    assert!((out_f32.t_enh[5] as f64 - out.t_enh[5]).abs() < 1.0e-3);

    assert!(diagnose_convective_env_init_batch(
        &t[..1],
        &q[..1],
        &q_sen[..1],
        None,
        None,
        &geom[..1],
        &geom_h[..2],
        &p_h[..2],
        1,
        1,
        None,
        false,
        None,
    )
    .is_err());
    assert!(diagnose_convective_env_init_batch(
        &t[..nlev - 1],
        &q,
        &q_sen,
        None,
        None,
        &geom,
        &geom_h,
        &p_h,
        nlev,
        1,
        None,
        false,
        None,
    )
    .is_err());
}

#[test]
fn cuancape2_distinguishes_unstable_vs_stable_and_glaciation() {
    let nlev = 18;
    let (p_u, ph_u, t_u, q_u, _, _) = build_sounding(nlev, 302.0, 0.020, 0.0072, 0.78);
    let (p_s, ph_s, mut t_s, q_s, _, _) = build_sounding(nlev, 275.0, 0.0015, 0.0035, 0.25);
    // Add strong inversion near surface for stable column
    t_s[nlev - 2] = 285.0;
    t_s[nlev - 3] = 287.0;

    let ncol = 2;
    let mut p = vec![0.0; nlev * ncol];
    let mut t = vec![0.0; nlev * ncol];
    let mut q = vec![0.0; nlev * ncol];
    let mut p_h = vec![0.0; (nlev + 1) * ncol];
    for k in 0..nlev {
        p[k * ncol] = p_u[k];
        p[k * ncol + 1] = p_s[k];
        t[k * ncol] = t_u[k];
        t[k * ncol + 1] = t_s[k];
        q[k * ncol] = q_u[k];
        q[k * ncol + 1] = q_s[k];
    }
    for k in 0..=nlev {
        p_h[k * ncol] = ph_u[k];
        p_h[k * ncol + 1] = ph_s[k];
    }

    let res = diagnose_cape_cin_batch(&p, &p_h, &t, &q, nlev, ncol, None, false, None).unwrap();
    assert!(
        res.mucape[0] > 500.0,
        "expected unstable MUCAPE, got {}",
        res.mucape[0]
    );
    assert!(
        res.cape_thetae[0] > 500.0,
        "expected unstable CAPE_thetae, got {}",
        res.cape_thetae[0]
    );
    assert!(res.mlcape_50[0] > 0.0 && res.mlcape_100[0] > 0.0);
    assert!(res.p_depl[0] > 60_000.0);
    assert_eq!(res.mucape[1], 0.0);
    assert!(res.mucin[1] >= 0.0);

    // Custom constants: disabling glaciation changes cold-upper-troposphere MUCAPE
    let mut noglac = ConvectionConstants::default();
    noglac.lmfglac = false;
    let res_ng = diagnose_cape_cin_batch_with_constants(
        &p,
        &p_h,
        &t,
        &q,
        nlev,
        ncol,
        None,
        false,
        None,
        Some(&noglac),
    )
    .unwrap();
    assert!((res_ng.mucape[0] - res.mucape[0]).abs() > 1.0e-3);

    // NaN propagation
    let mut t_nan = t.clone();
    t_nan[ncol + 1] = f64::NAN;
    let res_nan =
        diagnose_cape_cin_batch(&p, &p_h, &t_nan, &q, nlev, ncol, None, false, None).unwrap();
    assert!(res_nan.mucape[0].is_finite());
    assert!(res_nan.mucape[1].is_nan());

    // f32 parity
    let res32 = diagnose_cape_cin_batch(
        &to_f32(&p),
        &to_f32(&p_h),
        &to_f32(&t),
        &to_f32(&q),
        nlev,
        ncol,
        None,
        false,
        None,
    )
    .unwrap();
    assert!((res32.mucape[0] as f64 - res.mucape[0]).abs() / res.mucape[0] < 1.0e-4);
}

#[test]
fn cubasen_and_vdfhghtn_cover_pbl_regimes_and_cloud_triggers() {
    let nlev = 18;
    // Uniform pressure grid ensures njkt6 (~700 hPa) sits cleanly above njkt3 (~950 hPa).
    let (p, p_h, t, q, geom, geom_h) = build_sounding_grid(nlev, 300.0, 0.017, 0.0072, 0.80, 1.0);
    // Warm moist unstable surface vs dry unstable vs stable vs Sc capped
    let ncol = 4;
    let mut p_b = vec![0.0; nlev * ncol];
    let mut t_b = vec![0.0; nlev * ncol];
    let mut q_b = vec![0.0; nlev * ncol];
    let mut u_b = vec![4.0; nlev * ncol];
    let v_b = vec![1.0; nlev * ncol];
    let mut g_b = vec![0.0; nlev * ncol];
    let mut ph_b = vec![0.0; (nlev + 1) * ncol];
    let mut gh_b = vec![0.0; (nlev + 1) * ncol];
    let mut slgsm1 = vec![0.0; nlev * ncol];

    for k in 0..nlev {
        for j in 0..ncol {
            let idx = k * ncol + j;
            p_b[idx] = p[k];
            g_b[idx] = geom[k];
            let (tk, qk) = match j {
                0 => (t[k] - 2.0, q[k] * 0.2), // stable (positive khfl)
                1 => {
                    // Dry convective PBL (kpbltype=1) with superadiabatic surface layer
                    let warm = if k >= nlev - 3 {
                        (3.0 - 1.35 * ((nlev - 1 - k) as f64)).max(0.0)
                    } else {
                        0.0
                    };
                    (t[k] + warm, q[k] * 0.25)
                }
                2 => {
                    // Sc cloudy PBL (kpbltype=2, high EIS)
                    let boost = if k < nlev - 5 { 12.0 } else { 0.0 };
                    (
                        t[k] + boost,
                        if k >= nlev - 5 {
                            (q[k] * 1.18).min(0.018)
                        } else {
                            q[k] * 0.2
                        },
                    )
                }
                _ => (t[k], q[k]), // Cu below convection (kpbltype=3)
            };
            t_b[idx] = tk;
            q_b[idx] = qk;
            u_b[idx] = 4.0 + 0.3 * ((nlev - k) as f64);
            slgsm1[idx] = g_b[idx] + RCPD * tk * (1.0 + 0.8599 * qk);
        }
    }
    for k in 0..=nlev {
        for j in 0..ncol {
            ph_b[k * ncol + j] = p_h[k];
            gh_b[k * ncol + j] = geom_h[k];
        }
    }
    let q_sen_b: Vec<f64> = (0..nlev * ncol)
        .map(|i| {
            satur_conv_with_tc(
                p_b[i],
                t_b[i],
                SaturFlag::Convection,
                false,
                38.0,
                1.0 / 38.0,
                default_custom_thermo(),
            )
        })
        .collect();
    let env = diagnose_convective_env_init_batch(
        &t_b,
        &q_b,
        &q_sen_b,
        Some(&u_b),
        Some(&v_b),
        &g_b,
        &gh_b,
        &ph_b,
        nlev,
        ncol,
        None,
        false,
        None,
    )
    .unwrap();

    let kmfl = [0.05, 0.15, 0.15, 0.20];
    let khfl_kin = [0.02, -0.18, -0.10, -0.22];
    let kqfl_kin = [0.0, -1.0e-5, -8.0e-5, -1.5e-4];
    let mut ahfs = [0.0; 4];
    let mut qhfl = [0.0; 4];
    for j in 0..ncol {
        let bot = (nlev - 1) * ncol + j;
        let rho = ph_b[nlev * ncol + j] / (RD * t_b[bot] * (1.0 + 0.608 * q_b[bot]));
        ahfs[j] = khfl_kin[j] * RCPD * rho;
        qhfl[j] = kqfl_kin[j] * rho;
    }
    let ldland = [true, true, false, true];

    let base = diagnose_convective_base_batch(
        &env.t_enh, &env.q_enh, &gh_b, &ph_b, &qhfl, &ahfs, None, &kmfl, &t_b, &q_b, &q_sen_b,
        &g_b, &ldland, true, false, None, None, false, nlev, ncol, None,
    )
    .unwrap();
    assert!(base.ldcum[3]);
    assert!(base.kcbot[3] != NO_LEVEL_U32 && base.kctop[3] != NO_LEVEL_U32);
    assert!(base.cape[3] > 0.0);

    let custom_cc = ConvectionConstants {
        lmfglac: false,
        ..ConvectionConstants::default()
    };
    let base_custom = diagnose_convective_base_batch_with_constants(
        &env.t_enh,
        &env.q_enh,
        &gh_b,
        &ph_b,
        &qhfl,
        &ahfs,
        None,
        &kmfl,
        &t_b,
        &q_b,
        &q_sen_b,
        &g_b,
        &ldland,
        false,
        true,
        None,
        None,
        false,
        nlev,
        ncol,
        None,
        Some(&custom_cc),
    )
    .unwrap();
    assert!(base_custom.cape.iter().all(|v| v.is_finite()));

    let pblh = [150.0, 900.0, 600.0, 800.0];
    let edmf_slgs = diagnose_edmf_pbl_batch(
        &t_b,
        &q_b,
        &u_b,
        &v_b,
        &p_b,
        &ph_b,
        &g_b,
        &gh_b,
        &pblh,
        &kmfl,
        &khfl_kin,
        &kqfl_kin,
        Some(&slgsm1),
        None,
        &ldland,
        1800.0,
        false,
        false,
        None,
        nlev,
        ncol,
        None,
    )
    .unwrap();
    assert_eq!(edmf_slgs.kpbltype[0], 0);
    assert_eq!(edmf_slgs.kpbltype[1], 1);
    assert_eq!(edmf_slgs.kpbltype[2], 2);
    assert_eq!(edmf_slgs.kpbltype[3], 3);
    assert!(edmf_slgs.mflx.iter().any(|&m| m > 0.0));
    assert!(edmf_slgs.zinv[1] > 0.0 && edmf_slgs.zcldbase[2] > 0.0);

    let edmf_eis = diagnose_edmf_pbl_batch_with_constants(
        &t_b, &q_b, &u_b, &v_b, &p_b, &ph_b, &g_b, &gh_b, &pblh, &kmfl, &khfl_kin, &kqfl_kin, None,
        None, &ldland, 1800.0, true, false, None, nlev, ncol, None, None,
    )
    .unwrap();
    assert_eq!(edmf_eis.kpbltype[0], 0);
    assert!(edmf_eis.eis[2] > edmf_eis.eis[3]);

    // Invalid inputs
    assert!(diagnose_edmf_pbl_batch(
        &t_b, &q_b, &u_b, &v_b, &p_b, &ph_b, &g_b, &gh_b, &pblh, &kmfl, &khfl_kin, &kqfl_kin, None,
        None, &ldland, 1800.0, false, false, None, nlev, ncol, None,
    )
    .is_err());
    assert!(diagnose_edmf_pbl_batch(
        &t_b,
        &q_b,
        &u_b,
        &v_b,
        &p_b,
        &ph_b,
        &g_b,
        &gh_b,
        &pblh,
        &kmfl,
        &khfl_kin,
        &kqfl_kin,
        Some(&slgsm1),
        None,
        &ldland,
        -10.0,
        false,
        false,
        None,
        nlev,
        ncol,
        None,
    )
    .is_err());
}

#[test]
fn cuascn_and_cuccdia_exercise_deep_shallow_midlevel_and_radiation() {
    let nlev = 18;
    let (p, p_h, t, q, geom, geom_h) = build_sounding(nlev, 302.0, 0.020, 0.0073, 0.85);
    let ncol = 3;
    let mut p_c = vec![0.0; nlev * ncol];
    let mut t_c = vec![0.0; nlev * ncol];
    let mut q_c = vec![0.0; nlev * ncol];
    let mut litot = vec![0.0; nlev * ncol];
    let mut vervel = vec![0.0; nlev * ncol];
    let mut g_c = vec![0.0; nlev * ncol];
    let mut ph_c = vec![0.0; (nlev + 1) * ncol];
    let mut gh_c = vec![0.0; (nlev + 1) * ncol];

    for k in 0..nlev {
        for j in 0..ncol {
            let idx = k * ncol + j;
            p_c[idx] = p[k];
            g_c[idx] = geom[k];
            t_c[idx] = if j == 2 { t[k] - 1.5 } else { t[k] };
            q_c[idx] = if j == 2 {
                // Moist mid-tropospheric layer for midlevel trigger
                let qs = satur_conv_with_tc(
                    p[k],
                    t_c[idx],
                    SaturFlag::Convection,
                    false,
                    38.0,
                    1.0 / 38.0,
                    default_custom_thermo(),
                );
                if k >= nlev - 8 && k <= nlev - 5 {
                    0.92 * qs
                } else {
                    q[k] * 0.4
                }
            } else {
                q[k]
            };
            litot[idx] = if k == nlev - 6 { 1.0e-5 } else { 0.0 };
            vervel[idx] = if j == 2 { -1.5 } else { -0.5 };
        }
    }
    for k in 0..=nlev {
        for j in 0..ncol {
            ph_c[k * ncol + j] = p_h[k];
            gh_c[k * ncol + j] = geom_h[k];
        }
    }
    let q_sen_c: Vec<f64> = (0..nlev * ncol)
        .map(|i| {
            satur_conv_with_tc(
                p_c[i],
                t_c[i],
                SaturFlag::Convection,
                false,
                38.0,
                1.0 / 38.0,
                default_custom_thermo(),
            )
        })
        .collect();
    let env = diagnose_convective_env_init_batch(
        &t_c, &q_c, &q_sen_c, None, None, &g_c, &gh_c, &ph_c, nlev, ncol, None, false, None,
    )
    .unwrap();

    let kmfl = [0.20; 3];
    let khfl = [-0.25, -0.15, 0.05];
    let kqfl = [-1.8e-4, -1.0e-4, 0.0];
    let mut ahfs = [0.0; 3];
    let mut qhfl = [0.0; 3];
    for j in 0..ncol {
        let bot = (nlev - 1) * ncol + j;
        let rho = ph_c[nlev * ncol + j] / (RD * t_c[bot] * (1.0 + 0.608 * q_c[bot]));
        ahfs[j] = khfl[j] * RCPD * rho;
        qhfl[j] = kqfl[j] * rho;
    }
    let ldland = [true, false, true];
    let base = diagnose_convective_base_batch(
        &env.t_enh, &env.q_enh, &gh_c, &ph_c, &qhfl, &ahfs, None, &kmfl, &t_c, &q_c, &q_sen_c,
        &g_c, &ldland, false, false, None, None, false, nlev, ncol, None,
    )
    .unwrap();

    // Force column 0=deep (1), column 1=shallow (2), column 2=midlevel search (3)
    let mut ldcum_in = base.ldcum.clone();
    ldcum_in[2] = false;
    let ktype_in = [1_u8, 2_u8, 3_u8];
    let mfub = [0.12, 0.08, 0.0];

    let asc = diagnose_convective_ascent_batch(
        &env.t_enh,
        &env.q_enh,
        &t_c,
        &q_c,
        &q_sen_c,
        &litot,
        &g_c,
        &gh_c,
        &p_c,
        &ph_c,
        &vervel,
        &base.t_u,
        &base.q_u,
        &base.l_u,
        &base.klab,
        &base.w_ubase,
        &mfub,
        &ldcum_in,
        &ktype_in,
        &base.kcbot,
        &base.kdpl,
        900.0,
        false,
        false,
        None,
        nlev,
        ncol,
        None,
    )
    .unwrap();
    assert!(asc.ldcum[0]);
    assert!(asc.w_mean[0] > 0.0);
    assert!(asc.ktype[1] == 2 && asc.lscvflag[1]);
    assert_eq!(asc.ktype[2], 3);
    assert!(asc.mfu.iter().any(|&v| v > 0.0));

    // Also test custom constants (lmfglac=false) and ldphylin=true + f32
    let mut noglac = ConvectionConstants::default();
    noglac.lmfglac = false;
    let custom_tc = ThermodynamicConstants::default();
    let asc_custom = diagnose_convective_ascent_batch_with_constants(
        &env.t_enh,
        &env.q_enh,
        &t_c,
        &q_c,
        &q_sen_c,
        &litot,
        &g_c,
        &gh_c,
        &p_c,
        &ph_c,
        &vervel,
        &base.t_u,
        &base.q_u,
        &base.l_u,
        &base.klab,
        &base.w_ubase,
        &mfub,
        &ldcum_in,
        &ktype_in,
        &base.kcbot,
        &base.kdpl,
        900.0,
        true,
        true,
        None,
        nlev,
        ncol,
        Some(&custom_tc),
        Some(&noglac),
    )
    .unwrap();
    assert!(asc_custom.w_mean.iter().all(|x| x.is_finite()));

    let mut custom_rtbercu = ConvectionConstants::default();
    custom_rtbercu.rtbercu_offset = 30.0;
    let asc_rtbercu = diagnose_convective_ascent_batch_with_constants(
        &env.t_enh,
        &env.q_enh,
        &t_c,
        &q_c,
        &q_sen_c,
        &litot,
        &g_c,
        &gh_c,
        &p_c,
        &ph_c,
        &vervel,
        &base.t_u,
        &base.q_u,
        &base.l_u,
        &base.klab,
        &base.w_ubase,
        &mfub,
        &ldcum_in,
        &ktype_in,
        &base.kcbot,
        &base.kdpl,
        900.0,
        false,
        false,
        None,
        nlev,
        ncol,
        None,
        Some(&custom_rtbercu),
    )
    .unwrap();
    assert!(asc_rtbercu.w_mean.iter().all(|x| x.is_finite()));
    assert_ne!(asc_rtbercu.dmfup, asc.dmfup);

    let asc_lin = diagnose_convective_ascent_batch_with_constants(
        &env.t_enh,
        &env.q_enh,
        &t_c,
        &q_c,
        &q_sen_c,
        &litot,
        &g_c,
        &gh_c,
        &p_c,
        &ph_c,
        &vervel,
        &base.t_u,
        &base.q_u,
        &base.l_u,
        &base.klab,
        &base.w_ubase,
        &mfub,
        &ldcum_in,
        &ktype_in,
        &base.kcbot,
        &base.kdpl,
        900.0,
        false,
        true,
        None,
        nlev,
        ncol,
        None,
        None,
    )
    .unwrap();

    for (ldphylin, cc_ov) in [
        (
            false,
            ConvectionConstants {
                cuascn_dnoprc: 6.0e-4,
                ..ConvectionConstants::default()
            },
        ),
        (
            false,
            ConvectionConstants {
                cuascn_cldmax: 1.0e-4,
                ..ConvectionConstants::default()
            },
        ),
        (
            false,
            ConvectionConstants {
                cuascn_cwifrac: 0.25,
                ..ConvectionConstants::default()
            },
        ),
        (
            false,
            ConvectionConstants {
                cuascn_cprc2: 0.85,
                ..ConvectionConstants::default()
            },
        ),
        (
            false,
            ConvectionConstants {
                cuascn_cwdrag: 2.0,
                ..ConvectionConstants::default()
            },
        ),
        (
            true,
            ConvectionConstants {
                rlptrc: 260.0,
                ..ConvectionConstants::default()
            },
        ),
    ] {
        assert!(cc_ov.validate().is_ok());
        let asc_ov = diagnose_convective_ascent_batch_with_constants(
            &env.t_enh,
            &env.q_enh,
            &t_c,
            &q_c,
            &q_sen_c,
            &litot,
            &g_c,
            &gh_c,
            &p_c,
            &ph_c,
            &vervel,
            &base.t_u,
            &base.q_u,
            &base.l_u,
            &base.klab,
            &base.w_ubase,
            &mfub,
            &ldcum_in,
            &ktype_in,
            &base.kcbot,
            &base.kdpl,
            900.0,
            false,
            ldphylin,
            None,
            nlev,
            ncol,
            None,
            Some(&cc_ov),
        )
        .unwrap();
        let ref_asc = if ldphylin { &asc_lin } else { &asc };
        let changed = asc_ov
            .t_u
            .iter()
            .zip(ref_asc.t_u.iter())
            .any(|(a, b)| (a - b).abs() > 1e-9)
            || asc_ov
                .l_u
                .iter()
                .zip(ref_asc.l_u.iter())
                .any(|(a, b)| (a - b).abs() > 1e-12)
            || asc_ov
                .w_mean
                .iter()
                .zip(ref_asc.w_mean.iter())
                .any(|(a, b)| (a - b).abs() > 1e-9)
            || asc_ov
                .l_rain
                .iter()
                .zip(ref_asc.l_rain.iter())
                .any(|(a, b)| (a - b).abs() > 1e-12);
        assert!(changed, "override {cc_ov:?} produced no change in cuascn");
    }

    let rain = [2.0e-4, 0.0, 5.0e-5];
    let ccd_direct = diagnose_convective_cloud_diag_batch(
        &asc.q_u, &asc.l_u, &asc.mfu, &rain, &asc.kcbot, &asc.kctop, &asc.ldcum, None, None, None,
        0, 1, true, true, false, nlev, ncol, None,
    )
    .unwrap();
    assert!(ccd_direct.arprc[0] >= rain[0]);

    let ccd_accum = diagnose_convective_cloud_diag_batch_with_constants(
        &asc.q_u,
        &asc.l_u,
        &asc.mfu,
        &rain,
        &asc.kcbot,
        &asc.kctop,
        &asc.ldcum,
        Some(&[1.0e-4, 0.0, 0.0]),
        Some(&[0, 0, 0]),
        Some(&[10, 0, 0]),
        0,
        4,
        true,
        true,
        false,
        nlev,
        ncol,
        None,
        None,
    )
    .unwrap();
    assert!(ccd_accum.arprc[0] > 1.0e-4);

    // f32 and error path checks
    let ccd32 = diagnose_convective_cloud_diag_batch(
        &to_f32(&asc.q_u),
        &to_f32(&asc.l_u),
        &to_f32(&asc.mfu),
        &to_f32(&rain),
        &asc.kcbot,
        &asc.kctop,
        &asc.ldcum,
        None,
        None,
        None,
        0,
        1,
        true,
        true,
        false,
        nlev,
        ncol,
        None,
    )
    .unwrap();
    assert!((ccd32.arprc[0] as f64 - ccd_direct.arprc[0]).abs() < 1.0e-6);

    assert!(diagnose_convective_ascent_batch(
        &env.t_enh,
        &env.q_enh,
        &t_c,
        &q_c,
        &q_sen_c,
        &litot,
        &g_c,
        &gh_c,
        &p_c,
        &ph_c,
        &vervel,
        &base.t_u,
        &base.q_u,
        &base.l_u,
        &base.klab,
        &base.w_ubase,
        &mfub,
        &ldcum_in,
        &ktype_in,
        &base.kcbot,
        &base.kdpl,
        0.0,
        false,
        false,
        None,
        nlev,
        ncol,
        None,
    )
    .is_err());

    let _ = cuadjtq_conv_point(
        80_000.0,
        285.0,
        0.015,
        CuadjtqMode::UpdraftCondensation,
        false,
        false,
        38.0,
        1.0 / 38.0,
        default_custom_thermo(),
    );
}

#[test]
fn convection_rticecu_offsets_validation_and_selection() {
    let def = ConvectionConstants::default();
    assert_eq!(def.glaciated_rticecu_offset, 38.0);
    assert_eq!(def.unglaciated_rticecu_offset, 23.0);
    assert_eq!(def.rtbercu_offset, 5.0);

    for bad in [
        ConvectionConstants {
            glaciated_rticecu_offset: 0.0,
            ..def
        },
        ConvectionConstants {
            unglaciated_rticecu_offset: -5.0,
            ..def
        },
        ConvectionConstants {
            rtbercu_offset: 0.0,
            ..def
        },
        ConvectionConstants {
            rtbercu_offset: -1.0,
            ..def
        },
        ConvectionConstants {
            rtbercu_offset: 39.0,
            lmfglac: true,
            ..def
        },
        ConvectionConstants {
            rtbercu_offset: 24.0,
            lmfglac: false,
            ..def
        },
    ] {
        assert!(bad.validate().is_err());
    }

    let cc_glac = ConvectionConstants {
        glaciated_rticecu_offset: 45.0,
        unglaciated_rticecu_offset: 18.0,
        rtbercu_offset: 7.5,
        lmfglac: true,
        ..def
    };
    let rc_glac = ResolvedConvectionConstants::new(cc_glac).unwrap();
    assert_eq!(rc_glac.rticecu_offset, 45.0);
    assert_eq!(rc_glac.inv_rticecu_span, 1.0 / 45.0);
    assert_eq!(rc_glac.rtbercu_offset, 7.5);

    let cc_unglac = ConvectionConstants {
        lmfglac: false,
        ..cc_glac
    };
    let rc_unglac = ResolvedConvectionConstants::new(cc_unglac).unwrap();
    assert_eq!(rc_unglac.rticecu_offset, 18.0);
    assert_eq!(rc_unglac.inv_rticecu_span, 1.0 / 18.0);
    assert_eq!(rc_unglac.rtbercu_offset, 7.5);
}

#[test]
fn convection_cape_and_cloud_diag_nan_propagation() {
    let nlev = 18;
    let ncol = 2;
    let (p_u, ph_u, t_u, q_u, _, _) = build_sounding(nlev, 302.0, 0.020, 0.0072, 0.78);
    let mut p = vec![0.0; nlev * ncol];
    let mut t = vec![0.0; nlev * ncol];
    let mut q = vec![0.0; nlev * ncol];
    let mut p_h = vec![0.0; (nlev + 1) * ncol];
    for k in 0..nlev {
        p[k * ncol] = p_u[k];
        p[k * ncol + 1] = p_u[k];
        t[k * ncol] = t_u[k];
        t[k * ncol + 1] = t_u[k];
        q[k * ncol] = q_u[k];
        q[k * ncol + 1] = q_u[k];
    }
    t[5 * ncol + 1] = f64::NAN;
    for k in 0..=nlev {
        p_h[k * ncol] = ph_u[k];
        p_h[k * ncol + 1] = ph_u[k];
    }

    let cape_res =
        diagnose_cape_cin_batch(&p, &p_h, &t, &q, nlev, ncol, None, false, None).unwrap();
    assert!(cape_res.mucape[0].is_finite());
    assert!(cape_res.mucape[1].is_nan());
    assert!(cape_res.mucin[1].is_nan());

    let zeros_full = vec![0.0; nlev * ncol];
    let cdiag = diagnose_convective_cloud_diag_batch(
        &zeros_full,
        &zeros_full,
        &zeros_full,
        &[f64::NAN, 0.01],
        &[10_u32, 10_u32],
        &[2_u32, 2_u32],
        &[true, true],
        None,
        None,
        None,
        1,
        1,
        true,
        false,
        false,
        nlev,
        ncol,
        None,
    )
    .unwrap();
    assert!(cdiag.arprc[0].is_nan());
    assert!(cdiag.arprc[1].is_finite());
}

#[test]
fn edmf_dry_mflx_exponent_profiles_validation_and_nan_propagation() {
    let def = ConvectionConstants::default();
    assert_eq!(def.edmf_dry_mflx_exp, 0.5);
    assert!(def.validate().is_ok());

    for bad_exp in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let bad = ConvectionConstants {
            edmf_dry_mflx_exp: bad_exp,
            ..def
        };
        assert!(bad.validate().is_err());
    }

    let nlev = 18;
    let (p, p_h, t_base, q_base, geom, geom_h) =
        build_sounding_grid(nlev, 300.0, 0.017, 0.0072, 0.80, 1.0);
    let mut t = vec![0.0; nlev];
    let mut q = vec![0.0; nlev];
    let mut slgsm1 = vec![0.0; nlev];
    for k in 0..nlev {
        let warm = if k >= nlev - 3 {
            (3.0 - 1.35 * ((nlev - 1 - k) as f64)).max(0.0)
        } else {
            0.0
        };
        t[k] = t_base[k] + warm;
        q[k] = q_base[k] * 0.25;
        slgsm1[k] = geom[k] + RCPD * t[k] * (1.0 + 0.8599 * q[k]);
    }
    let u: Vec<f64> = (0..nlev).map(|k| 4.0 + 0.3 * ((nlev - k) as f64)).collect();
    let v = vec![1.0; nlev];
    let pblh = [900.0];
    let kmfl = [0.15];
    let khfl = [-0.18];
    let kqfl = [-1.0e-5];
    let ldland = [true];
    let ptmst = 1800.0;

    let bad_cc = ConvectionConstants {
        edmf_dry_mflx_exp: -0.5,
        ..def
    };
    assert!(diagnose_edmf_pbl_batch_with_constants(
        &t,
        &q,
        &u,
        &v,
        &p,
        &p_h,
        &geom,
        &geom_h,
        &pblh,
        &kmfl,
        &khfl,
        &kqfl,
        Some(&slgsm1),
        None,
        &ldland,
        ptmst,
        false,
        false,
        None,
        nlev,
        1,
        None,
        Some(&bad_cc),
    )
    .is_err());

    let res_def = diagnose_edmf_pbl_batch(
        &t,
        &q,
        &u,
        &v,
        &p,
        &p_h,
        &geom,
        &geom_h,
        &pblh,
        &kmfl,
        &khfl,
        &kqfl,
        Some(&slgsm1),
        None,
        &ldland,
        ptmst,
        false,
        false,
        None,
        nlev,
        1,
        None,
    )
    .unwrap();
    let cc_legacy = ConvectionConstants {
        edmf_dry_mflx_exp: 2.0,
        ..def
    };
    let res_leg = diagnose_edmf_pbl_batch_with_constants(
        &t,
        &q,
        &u,
        &v,
        &p,
        &p_h,
        &geom,
        &geom_h,
        &pblh,
        &kmfl,
        &khfl,
        &kqfl,
        Some(&slgsm1),
        None,
        &ldland,
        ptmst,
        false,
        false,
        None,
        nlev,
        1,
        None,
        Some(&cc_legacy),
    )
    .unwrap();
    let cc_lin = ConvectionConstants {
        edmf_dry_mflx_exp: 1.0,
        ..def
    };
    let res_lin = diagnose_edmf_pbl_batch_with_constants(
        &t,
        &q,
        &u,
        &v,
        &p,
        &p_h,
        &geom,
        &geom_h,
        &pblh,
        &kmfl,
        &khfl,
        &kqfl,
        Some(&slgsm1),
        None,
        &ldland,
        ptmst,
        false,
        false,
        None,
        nlev,
        1,
        None,
        Some(&cc_lin),
    )
    .unwrap();

    assert_eq!(res_def.kpbltype[0], 1);
    assert_eq!(res_leg.kpbltype[0], 1);
    assert_eq!(res_lin.kpbltype[0], 1);
    let zinv = res_def.zinv[0];
    assert_eq!(res_leg.zinv[0], zinv);
    assert_eq!(res_lin.zinv[0], zinv);

    let bot = nlev - 1;
    let mflx_bot = res_def.mflx[bot];
    assert!(mflx_bot > 0.0);
    assert_eq!(res_leg.mflx[bot], mflx_bot);
    assert_eq!(res_lin.mflx[bot], mflx_bot);

    let zcons10 = 3.0 / (RG * ptmst);
    let mut active_aloft = 0;
    let mut uncapped_aloft = 0;
    for k in 1..=(nlev - 2) {
        let z_k = geom_h[k] / RG;
        if z_k < zinv {
            active_aloft += 1;
            let zmfmax = (p[k] - p[k - 1]) * zcons10;
            let ratio = geom_h[k] / geom_h[bot];
            let frac = 1.0 - z_k / zinv;
            let exp_05 = (mflx_bot * ratio * frac.sqrt()).min(zmfmax);
            let exp_20 = (mflx_bot * ratio * (frac * frac)).min(zmfmax);
            let exp_10 = (mflx_bot * ratio * frac).min(zmfmax);
            assert!((res_def.mflx[k] - exp_05).abs() < 1.0e-14);
            assert!((res_leg.mflx[k] - exp_20).abs() < 1.0e-14);
            assert!((res_lin.mflx[k] - exp_10).abs() < 1.0e-14);
            if res_def.mflx[k] < zmfmax - 1.0e-12 {
                uncapped_aloft += 1;
                assert!(res_def.mflx[k] > res_lin.mflx[k]);
                assert!(res_lin.mflx[k] > res_leg.mflx[k]);
                let ratio_05_20 = res_def.mflx[k] / res_leg.mflx[k];
                let expected_ratio = frac.powf(-1.5);
                assert!((ratio_05_20 - expected_ratio).abs() / expected_ratio < 1.0e-12);
            }
        }
    }
    assert!(active_aloft >= 1 && uncapped_aloft >= 1);

    // NaN propagation in p at an active aloft level and at the lowest model level
    let njkt = compute_njkt_from_pressure(&p);
    let mut p_nan_aloft = p.clone();
    p_nan_aloft[nlev - 2] = f64::NAN;
    let res_nan_aloft = diagnose_edmf_pbl_batch(
        &t,
        &q,
        &u,
        &v,
        &p_nan_aloft,
        &p_h,
        &geom,
        &geom_h,
        &pblh,
        &kmfl,
        &khfl,
        &kqfl,
        Some(&slgsm1),
        None,
        &ldland,
        ptmst,
        false,
        false,
        Some(njkt),
        nlev,
        1,
        None,
    )
    .unwrap();
    assert!(res_nan_aloft.mflx[bot].is_nan());
    assert!(res_nan_aloft.mflx[nlev - 2].is_nan());

    let mut p_nan_bot = p.clone();
    p_nan_bot[bot] = f64::NAN;
    let res_nan_bot = diagnose_edmf_pbl_batch(
        &t,
        &q,
        &u,
        &v,
        &p_nan_bot,
        &p_h,
        &geom,
        &geom_h,
        &pblh,
        &kmfl,
        &khfl,
        &kqfl,
        Some(&slgsm1),
        None,
        &ldland,
        ptmst,
        false,
        false,
        Some(njkt),
        nlev,
        1,
        None,
    )
    .unwrap();
    assert!(res_nan_bot.mflx[bot].is_nan());
    for k in 1..=(nlev - 2) {
        if geom_h[k] / RG < zinv {
            assert!(res_nan_bot.mflx[k].is_nan());
        }
    }

    // #419: NaN in khfl must yield kpbltype=0 and NaN continuous outputs (zinv, zcldbase, khvfl, mflx)
    let mut khfl_nan = khfl.clone();
    khfl_nan[0] = f64::NAN;
    let res_nan_kh = diagnose_edmf_pbl_batch(
        &t,
        &q,
        &u,
        &v,
        &p,
        &p_h,
        &geom,
        &geom_h,
        &pblh,
        &kmfl,
        &khfl_nan,
        &kqfl,
        Some(&slgsm1),
        None,
        &ldland,
        ptmst,
        false,
        false,
        Some(njkt),
        nlev,
        1,
        None,
    )
    .unwrap();
    assert_eq!(res_nan_kh.kpbltype[0], 0);
    assert!(res_nan_kh.zinv[0].is_nan());
    assert!(res_nan_kh.zcldbase[0].is_nan());
    assert!(res_nan_kh.khvfl[0].is_nan());
    assert!(res_nan_kh.mflx.iter().all(|v| v.is_nan()));
}

#[test]
fn cuancape_bolton_and_ml_constants_validation_and_sensitivity() {
    let def = ConvectionConstants::default();
    assert_eq!(def.bolton_lcl_c0, 0.212);
    assert_eq!(def.bolton_lcl_c1, 1.571e-3);
    assert_eq!(def.bolton_lcl_c2, 4.36e-4);
    assert_eq!(def.lcl_t_min_k, 160.0);
    assert_eq!(def.cape_q_mix_min, 1.0e-4);
    assert_eq!(def.cape_q_sat_min, 1.0e-8);
    assert_eq!(def.cape_ml_scan_dp_pa, 6_000.0);
    assert_eq!(def.cape_ml_depth_pa, 3_000.0);

    for bad in [
        ConvectionConstants {
            bolton_lcl_c0: f64::NAN,
            ..def
        },
        ConvectionConstants {
            bolton_lcl_c1: f64::INFINITY,
            ..def
        },
        ConvectionConstants {
            bolton_lcl_c2: f64::NEG_INFINITY,
            ..def
        },
        ConvectionConstants {
            lcl_t_min_k: 0.0,
            ..def
        },
        ConvectionConstants {
            cape_q_mix_min: -1.0e-5,
            ..def
        },
        ConvectionConstants {
            cape_q_sat_min: 0.0,
            ..def
        },
        ConvectionConstants {
            cape_ml_scan_dp_pa: 0.0,
            ..def
        },
        ConvectionConstants {
            cape_ml_depth_pa: 0.0,
            ..def
        },
        ConvectionConstants {
            cape_ml_depth_pa: 7_000.0,
            ..def
        },
    ] {
        assert!(bad.validate().is_err());
    }

    // Fine lower-tropospheric grid so thin lowest layers sit inside the 60 hPa ML scan window
    // and LCL shifts cross discrete model levels.
    let nlev = 24;
    let mut p_h = vec![0.0; nlev + 1];
    p_h[0] = 5_000.0;
    for (k, slot) in p_h.iter_mut().enumerate().take(12).skip(1) {
        *slot = 5_000.0 + (k as f64) * 6_375.0;
    }
    // Thin lowest 12 layers: 81500..=100700 Pa in 1600 Pa steps
    for (k, slot) in p_h.iter_mut().enumerate().take(25).skip(12) {
        *slot = 81_500.0 + ((k - 12) as f64) * 1_600.0;
    }
    let mut p = vec![0.0; nlev];
    let mut t = vec![0.0; nlev];
    let mut q = vec![0.0; nlev];
    for k in 0..nlev {
        p[k] = 0.5 * (p_h[k] + p_h[k + 1]);
        let frac = (p[k] / 100_700.0).powf(0.30);
        t[k] = (302.0 * frac).max(195.0);
        q[k] = match k {
            23 => 0.010,
            22 => 0.015,
            20 | 21 => 0.012,
            _ => (0.010 * (p[k] / 100_700.0).powi(2)).max(2.0e-5),
        };
    }

    let base = diagnose_cape_cin_batch(&p, &p_h, &t, &q, nlev, 1, None, false, None).unwrap();
    let with_def = diagnose_cape_cin_batch_with_constants(
        &p,
        &p_h,
        &t,
        &q,
        nlev,
        1,
        None,
        false,
        None,
        Some(&def),
    )
    .unwrap();
    assert_eq!(base, with_def);

    for cc in [
        ConvectionConstants {
            bolton_lcl_c0: 0.8,
            ..def
        },
        ConvectionConstants {
            bolton_lcl_c1: 5.0e-3,
            ..def
        },
        ConvectionConstants {
            bolton_lcl_c2: 8.0e-3,
            ..def
        },
        ConvectionConstants {
            cape_ml_scan_dp_pa: 12_000.0,
            ..def
        },
        ConvectionConstants {
            cape_ml_depth_pa: 1_400.0,
            ..def
        },
        ConvectionConstants {
            cape_q_sat_min: 5.0e-2,
            ..def
        },
    ] {
        let alt = diagnose_cape_cin_batch_with_constants(
            &p,
            &p_h,
            &t,
            &q,
            nlev,
            1,
            None,
            false,
            None,
            Some(&cc),
        )
        .unwrap();
        assert!(
            alt.cape_thetae != base.cape_thetae
                || alt.mucape != base.mucape
                || alt.mlcape_50 != base.mlcape_50,
            "expected CAPE change for custom ConvectionConstants"
        );
    }

    // Dry parcel exercising cape_q_mix_min and high lcl_t_min_k clamp.
    let q_dry: Vec<f64> = vec![1.0e-6; nlev];
    let dry_base = diagnose_cape_cin_batch_with_constants(
        &p,
        &p_h,
        &t,
        &q_dry,
        nlev,
        1,
        None,
        false,
        None,
        Some(&def),
    )
    .unwrap();
    let dry_qmin = diagnose_cape_cin_batch_with_constants(
        &p,
        &p_h,
        &t,
        &q_dry,
        nlev,
        1,
        None,
        false,
        None,
        Some(&ConvectionConstants {
            cape_q_mix_min: 1.0e-2,
            ..def
        }),
    )
    .unwrap();
    assert_ne!(dry_qmin.mlcape_50, dry_base.mlcape_50);

    let dry_tmin = diagnose_cape_cin_batch_with_constants(
        &p,
        &p_h,
        &t,
        &q_dry,
        nlev,
        1,
        None,
        false,
        None,
        Some(&ConvectionConstants {
            lcl_t_min_k: 280.0,
            ..def
        }),
    )
    .unwrap();
    assert_ne!(dry_tmin.mlcape_50, dry_base.mlcape_50);
}

#[test]
fn cubasen_and_cape_cin_cutoff_constants_validation_and_sensitivity() {
    let def = ConvectionConstants::default();
    assert_eq!(def.cape_cin_cutoff_j_kg, 20.0);
    assert_eq!(def.cubasen_ustar_min_m_s, 0.1);
    assert_eq!(def.cubasen_buoy_scale, 1.5);
    assert_eq!(def.cubasen_wstar_scale, 1.2);
    assert_eq!(def.cubasen_wu2h_offset, 0.1);
    assert_eq!(def.cubasen_sfc_dt_max_k, 1.0);
    assert_eq!(def.cubasen_sfc_dq_max, 5.0e-4);
    assert_eq!(def.cubasen_plume_dt_max_k, 3.0);
    assert_eq!(def.cubasen_plume_dq_max, 2.0e-3);
    assert_eq!(def.cubasen_land_rh_trigger, 0.9);
    assert_eq!(def.cubasen_land_qa_boost, 600.0);
    assert_eq!(def.cubasen_land_dq_floor, 3.0e-4);
    assert_eq!(def.cubasen_ml_scan_dp_pa, 6_000.0);
    assert_eq!(def.cubasen_ml_depth_pa, 5_000.0);
    assert_eq!(def.cubasen_qmax, 0.5);

    for bad in [
        ConvectionConstants {
            cape_cin_cutoff_j_kg: 0.0,
            ..def
        },
        ConvectionConstants {
            cubasen_ustar_min_m_s: 0.0,
            ..def
        },
        ConvectionConstants {
            cubasen_buoy_scale: -1.0,
            ..def
        },
        ConvectionConstants {
            cubasen_wstar_scale: 0.0,
            ..def
        },
        ConvectionConstants {
            cubasen_wu2h_offset: -0.1,
            ..def
        },
        ConvectionConstants {
            cubasen_wu2h_offset: f64::INFINITY,
            ..def
        },
        ConvectionConstants {
            cubasen_sfc_dt_max_k: 0.0,
            ..def
        },
        ConvectionConstants {
            cubasen_sfc_dq_max: 0.0,
            ..def
        },
        ConvectionConstants {
            cubasen_plume_dt_max_k: 0.0,
            ..def
        },
        ConvectionConstants {
            cubasen_plume_dq_max: -1.0e-4,
            ..def
        },
        ConvectionConstants {
            cubasen_land_rh_trigger: 0.0,
            ..def
        },
        ConvectionConstants {
            cubasen_land_rh_trigger: 1.01,
            ..def
        },
        ConvectionConstants {
            cubasen_land_rh_trigger: f64::NAN,
            ..def
        },
        ConvectionConstants {
            cubasen_land_qa_boost: -1.0,
            ..def
        },
        ConvectionConstants {
            cubasen_land_dq_floor: -1.0e-5,
            ..def
        },
        ConvectionConstants {
            cubasen_ml_scan_dp_pa: 0.0,
            ..def
        },
        ConvectionConstants {
            cubasen_ml_depth_pa: 0.0,
            ..def
        },
        ConvectionConstants {
            cubasen_qmax: 0.0,
            ..def
        },
        ConvectionConstants {
            cubasen_qmax: 1.0,
            ..def
        },
        ConvectionConstants {
            cubasen_qmax: f64::NAN,
            ..def
        },
    ] {
        assert!(bad.validate().is_err());
    }

    assert!(ConvectionConstants {
        cubasen_wu2h_offset: 0.0,
        cubasen_land_rh_trigger: 1.0,
        cubasen_land_qa_boost: 0.0,
        cubasen_land_dq_floor: 0.0,
        ..def
    }
    .validate()
    .is_ok());

    // 1. cape_cin_cutoff_j_kg sensitivity (warm nose mid-troposphere after CAPE > 20 J kg-1)
    let nlev_c = 18;
    let (p_c, ph_c, mut t_c, q_c, _, _) = build_sounding(nlev_c, 302.0, 0.020, 0.0072, 0.78);
    t_c[8] += 18.0;
    let cape_def = diagnose_cape_cin_batch_with_constants(
        &p_c,
        &ph_c,
        &t_c,
        &q_c,
        nlev_c,
        1,
        None,
        false,
        None,
        Some(&def),
    )
    .unwrap();
    let cape_cut = diagnose_cape_cin_batch_with_constants(
        &p_c,
        &ph_c,
        &t_c,
        &q_c,
        nlev_c,
        1,
        None,
        false,
        None,
        Some(&ConvectionConstants {
            cape_cin_cutoff_j_kg: 50_000.0,
            ..def
        }),
    )
    .unwrap();
    assert_ne!(cape_cut.mucin, cape_def.mucin);

    // 2. CUBASEN and VDFHGHTN rmfcfl / buoyancy / excess / ML / qmax / entrorg sensitivity
    let nlev = 16;
    let mut p_h = vec![0.0; nlev + 1];
    p_h[0] = 5_000.0;
    for k in 1..=10 {
        p_h[k] = 5_000.0 + (k as f64) * 8_600.0;
    }
    for k in 11..=nlev {
        p_h[k] = 91_000.0 + ((k - 10) as f64) * 1_800.0;
    }
    let mut p = vec![0.0; nlev];
    let mut t = vec![0.0; nlev];
    let mut q = vec![0.0; nlev];
    let mut z_h = vec![0.0; nlev + 1];
    let mut z = vec![0.0; nlev];
    for k in (0..nlev).rev() {
        p[k] = 0.5 * (p_h[k] + p_h[k + 1]);
        z_h[k] = z_h[k + 1] + 7_500.0 * (p_h[k + 1] / p_h[k]).ln();
        z[k] = 0.5 * (z_h[k] + z_h[k + 1]);
        t[k] = (302.0 * (p[k] / 101_800.0).powf(0.285)).max(195.0);
        let qs = satur_conv_with_tc(
            p[k],
            t[k],
            SaturFlag::Convection,
            false,
            38.0,
            1.0 / 38.0,
            default_custom_thermo(),
        );
        q[k] = if k >= nlev - 2 {
            0.017
        } else {
            (0.84 * qs).min(0.017)
        };
    }
    let geom: Vec<f64> = z.iter().map(|&zv| zv * RG).collect();
    let geom_h: Vec<f64> = z_h.iter().map(|&zv| zv * RG).collect();
    let q_sen: Vec<f64> = (0..nlev)
        .map(|k| {
            satur_conv_with_tc(
                p[k],
                t[k],
                SaturFlag::Convection,
                false,
                38.0,
                1.0 / 38.0,
                default_custom_thermo(),
            )
        })
        .collect();
    let env = diagnose_convective_env_init_batch(
        &t, &q, &q_sen, None, None, &geom, &geom_h, &p_h, nlev, 1, None, false, None,
    )
    .unwrap();
    let t_enqa = vec![1.0e-6; nlev];

    let base = diagnose_convective_base_batch_with_constants(
        &env.t_enh,
        &env.q_enh,
        &geom_h,
        &p_h,
        &[-1.2e-4],
        &[-180.0],
        Some(&t_enqa),
        &[1.0e-4],
        &t,
        &q,
        &q_sen,
        &geom,
        &[true],
        true,
        false,
        None,
        None,
        false,
        nlev,
        1,
        None,
        Some(&def),
    )
    .unwrap();

    for cc in [
        ConvectionConstants {
            cubasen_ustar_min_m_s: 0.5,
            ..def
        },
        ConvectionConstants {
            cubasen_buoy_scale: 2.5,
            ..def
        },
        ConvectionConstants {
            cubasen_wstar_scale: 2.0,
            ..def
        },
        ConvectionConstants {
            cubasen_wu2h_offset: 0.8,
            ..def
        },
        ConvectionConstants {
            cubasen_ml_scan_dp_pa: 3_000.0,
            ..def
        },
        ConvectionConstants {
            cubasen_ml_depth_pa: 2_500.0,
            ..def
        },
        ConvectionConstants {
            cupdra_entr_org_factor: 1.5,
            ..def
        },
    ] {
        let alt = diagnose_convective_base_batch_with_constants(
            &env.t_enh,
            &env.q_enh,
            &geom_h,
            &p_h,
            &[-1.2e-4],
            &[-180.0],
            Some(&t_enqa),
            &[1.0e-4],
            &t,
            &q,
            &q_sen,
            &geom,
            &[true],
            true,
            false,
            None,
            None,
            false,
            nlev,
            1,
            None,
            Some(&cc),
        )
        .unwrap();
        assert!(
            alt.wu2_h != base.wu2_h
                || alt.cape != base.cape
                || alt.t_u != base.t_u
                || alt.q_u != base.q_u
        );
    }

    // Surface dt/dq max clamps under strong surface fluxes
    let sfc_base = diagnose_convective_base_batch_with_constants(
        &env.t_enh,
        &env.q_enh,
        &geom_h,
        &p_h,
        &[-8.0e-4],
        &[-600.0],
        None,
        &[1.0e-4],
        &t,
        &q,
        &q_sen,
        &geom,
        &[true],
        true,
        false,
        Some(nlev - 2),
        None,
        false,
        nlev,
        1,
        None,
        Some(&ConvectionConstants {
            vdf_parcel_excess_k: 0.1,
            vdf_parcel_q_excess: 5.0e-5,
            ..def
        }),
    )
    .unwrap();
    for cc in [
        ConvectionConstants {
            vdf_parcel_excess_k: 0.1,
            vdf_parcel_q_excess: 5.0e-5,
            cubasen_sfc_dt_max_k: 0.25,
            ..def
        },
        ConvectionConstants {
            vdf_parcel_excess_k: 0.1,
            vdf_parcel_q_excess: 5.0e-5,
            cubasen_sfc_dq_max: 1.5e-4,
            ..def
        },
    ] {
        let alt = diagnose_convective_base_batch_with_constants(
            &env.t_enh,
            &env.q_enh,
            &geom_h,
            &p_h,
            &[-8.0e-4],
            &[-600.0],
            None,
            &[1.0e-4],
            &t,
            &q,
            &q_sen,
            &geom,
            &[true],
            true,
            false,
            Some(nlev - 2),
            None,
            false,
            nlev,
            1,
            None,
            Some(&cc),
        )
        .unwrap();
        assert!(alt.t_u != sfc_base.t_u || alt.q_u != sfc_base.q_u);
    }

    // TDKMF plume dt/dq max clamps at jkk = nlev - 2 (dry lowest level so jkk = nlev - 1 stays unsaturated)
    let mut q_plume = q.clone();
    q_plume[nlev - 1] = 0.002;
    let env_plume = diagnose_convective_env_init_batch(
        &t, &q_plume, &q_sen, None, None, &geom, &geom_h, &p_h, nlev, 1, None, false, None,
    )
    .unwrap();
    let plume_base = diagnose_convective_base_batch_with_constants(
        &env_plume.t_enh,
        &env_plume.q_enh,
        &geom_h,
        &p_h,
        &[-1.2e-4],
        &[-180.0],
        None,
        &[1.0e-4],
        &t,
        &q_plume,
        &q_sen,
        &geom,
        &[true],
        true,
        true,
        Some(nlev - 2),
        None,
        false,
        nlev,
        1,
        None,
        Some(&ConvectionConstants {
            vdf_parcel_excess_k: 4.0,
            vdf_parcel_q_excess: 3.0e-3,
            ..def
        }),
    )
    .unwrap();
    for cc in [
        ConvectionConstants {
            vdf_parcel_excess_k: 4.0,
            vdf_parcel_q_excess: 3.0e-3,
            cubasen_plume_dt_max_k: 2.0,
            ..def
        },
        ConvectionConstants {
            vdf_parcel_excess_k: 4.0,
            vdf_parcel_q_excess: 3.0e-3,
            cubasen_plume_dq_max: 1.0e-3,
            ..def
        },
    ] {
        let alt = diagnose_convective_base_batch_with_constants(
            &env_plume.t_enh,
            &env_plume.q_enh,
            &geom_h,
            &p_h,
            &[-1.2e-4],
            &[-180.0],
            None,
            &[1.0e-4],
            &t,
            &q_plume,
            &q_sen,
            &geom,
            &[true],
            true,
            true,
            Some(nlev - 2),
            None,
            false,
            nlev,
            1,
            None,
            Some(&cc),
        )
        .unwrap();
        assert!(alt.t_u != plume_base.t_u || alt.q_u != plume_base.q_u);
    }

    // Land RH trigger & advection boost at jkk < nlev - 2 (dry lowest 2 levels so jkk=nlev-3 runs)
    let mut q_land = q.clone();
    q_land[nlev - 1] = 0.002;
    q_land[nlev - 2] = 0.002;
    let env_land = diagnose_convective_env_init_batch(
        &t, &q_land, &q_sen, None, None, &geom, &geom_h, &p_h, nlev, 1, None, false, None,
    )
    .unwrap();
    let t_enqa_small = vec![1.0e-7; nlev];
    let land_base = diagnose_convective_base_batch_with_constants(
        &env_land.t_enh,
        &env_land.q_enh,
        &geom_h,
        &p_h,
        &[-1.2e-4],
        &[-180.0],
        Some(&t_enqa_small),
        &[1.0e-4],
        &t,
        &q_land,
        &q_sen,
        &geom,
        &[true],
        true,
        false,
        None,
        None,
        false,
        nlev,
        1,
        None,
        Some(&def),
    )
    .unwrap();
    for cc in [
        ConvectionConstants {
            cubasen_land_rh_trigger: 0.5,
            ..def
        },
        ConvectionConstants {
            cubasen_land_qa_boost: 2_000.0,
            ..def
        },
        ConvectionConstants {
            cubasen_land_dq_floor: 1.0e-5,
            ..def
        },
    ] {
        let alt = diagnose_convective_base_batch_with_constants(
            &env_land.t_enh,
            &env_land.q_enh,
            &geom_h,
            &p_h,
            &[-1.2e-4],
            &[-180.0],
            Some(&t_enqa_small),
            &[1.0e-4],
            &t,
            &q_land,
            &q_sen,
            &geom,
            &[true],
            true,
            false,
            None,
            None,
            false,
            nlev,
            1,
            None,
            Some(&cc),
        )
        .unwrap();
        assert_ne!(alt.cape, land_base.cape);
    }

    // cubasen_qmax sensitivity on cloud-base interpolation
    let mut ph_qmax = vec![0.0; nlev + 1];
    for k in 0..=nlev {
        ph_qmax[k] = 20_000.0 + (k as f64) * 5_000.0;
    }
    let mut p_qmax = vec![0.0; nlev];
    let mut t_qmax = vec![0.0; nlev];
    let mut z_hq = vec![0.0; nlev + 1];
    let mut z_q = vec![0.0; nlev];
    for k in (0..nlev).rev() {
        p_qmax[k] = 0.5 * (ph_qmax[k] + ph_qmax[k + 1]);
        z_hq[k] = z_hq[k + 1] + 7_500.0 * (ph_qmax[k + 1] / ph_qmax[k]).ln();
        z_q[k] = 0.5 * (z_hq[k] + z_hq[k + 1]);
        t_qmax[k] = (300.0 - 0.008 * z_q[k]).max(200.0);
    }
    let q_qmax = vec![0.011; nlev];
    let geom_q: Vec<f64> = z_q.iter().map(|&zv| zv * RG).collect();
    let geom_hq: Vec<f64> = z_hq.iter().map(|&zv| zv * RG).collect();
    let q_sen_q: Vec<f64> = (0..nlev)
        .map(|k| {
            satur_conv_with_tc(
                p_qmax[k],
                t_qmax[k],
                SaturFlag::Convection,
                false,
                38.0,
                1.0 / 38.0,
                default_custom_thermo(),
            )
        })
        .collect();
    let env_q = diagnose_convective_env_init_batch(
        &t_qmax, &q_qmax, &q_sen_q, None, None, &geom_q, &geom_hq, &ph_qmax, nlev, 1, None, false,
        None,
    )
    .unwrap();
    let qmax_base = diagnose_convective_base_batch_with_constants(
        &env_q.t_enh,
        &env_q.q_enh,
        &geom_hq,
        &ph_qmax,
        &[-5.0e-5],
        &[-80.0],
        None,
        &[0.1],
        &t_qmax,
        &q_qmax,
        &q_sen_q,
        &geom_q,
        &[false],
        true,
        false,
        Some(nlev - 2),
        None,
        false,
        nlev,
        1,
        None,
        Some(&def),
    )
    .unwrap();
    let qmax_alt = diagnose_convective_base_batch_with_constants(
        &env_q.t_enh,
        &env_q.q_enh,
        &geom_hq,
        &ph_qmax,
        &[-5.0e-5],
        &[-80.0],
        None,
        &[0.1],
        &t_qmax,
        &q_qmax,
        &q_sen_q,
        &geom_q,
        &[false],
        true,
        false,
        Some(nlev - 2),
        None,
        false,
        nlev,
        1,
        None,
        Some(&ConvectionConstants {
            cubasen_qmax: 0.001,
            ..def
        }),
    )
    .unwrap();
    assert!(
        qmax_alt.kbotsc != qmax_base.kbotsc
            || qmax_alt.kcbot != qmax_base.kcbot
            || qmax_alt.w_ubase != qmax_base.w_ubase
    );

    // ThermodynamicConstants Tetens/triple-point propagation through cubasen_col
    let cus_tc = ThermodynamicConstants {
        es_triple_point: 630.0,
        r3les: 17.8,
        r4les: 29.0,
        rtice_offset: 15.0,
        ..ThermodynamicConstants::default()
    };
    let tc_alt = diagnose_convective_base_batch_with_constants(
        &env.t_enh,
        &env.q_enh,
        &geom_h,
        &p_h,
        &[-1.2e-4],
        &[-180.0],
        Some(&t_enqa),
        &[1.0e-4],
        &t,
        &q,
        &q_sen,
        &geom,
        &[true],
        true,
        false,
        None,
        None,
        false,
        nlev,
        1,
        Some(&cus_tc),
        Some(&def),
    )
    .unwrap();
    assert!(tc_alt.cape != base.cape || tc_alt.t_u != base.t_u);

    // VDFHGHTN rmfcfl CFL mass-flux cap sensitivity (dry BL so kpbltype <= 1)
    let u = vec![8.0; nlev];
    let v = vec![1.0; nlev];
    let mut t_pbl = t.clone();
    for tk in &mut t_pbl[..12] {
        *tk += 12.0;
    }
    t_pbl[nlev - 1] += 3.0;
    t_pbl[nlev - 2] += 1.5;
    let q_pbl = vec![1.0e-5; nlev];
    let edmf_base = diagnose_edmf_pbl_batch_with_constants(
        &t_pbl,
        &q_pbl,
        &u,
        &v,
        &p,
        &p_h,
        &geom,
        &geom_h,
        &[900.0],
        &[0.15],
        &[-0.18],
        &[-1.0e-5],
        None,
        None,
        &[true],
        10_000.0,
        true,
        false,
        None,
        nlev,
        1,
        None,
        Some(&def),
    )
    .unwrap();
    let edmf_cfl = diagnose_edmf_pbl_batch_with_constants(
        &t_pbl,
        &q_pbl,
        &u,
        &v,
        &p,
        &p_h,
        &geom,
        &geom_h,
        &[900.0],
        &[0.15],
        &[-0.18],
        &[-1.0e-5],
        None,
        None,
        &[true],
        10_000.0,
        true,
        false,
        None,
        nlev,
        1,
        None,
        Some(&ConvectionConstants {
            rmfcfl: 0.01,
            ..def
        }),
    )
    .unwrap();
    assert_ne!(edmf_cfl.mflx, edmf_base.mflx);
}

#[test]
fn convection_updraft_bounds_nradfr_zero_thickness_and_top_down_guards() {
    let nlev = 5;
    let ncol = 1;
    let ph = [10_000.0, 30_000.0, 55_000.0, 80_000.0, 95_000.0, 100_000.0];
    let p = [20_000.0, 42_500.0, 67_500.0, 87_500.0, 97_500.0];
    let gh = [
        15_000.0 * RG,
        9_000.0 * RG,
        5_000.0 * RG,
        2_000.0 * RG,
        500.0 * RG,
        0.0,
    ];
    let g = [
        12_000.0 * RG,
        7_000.0 * RG,
        3_500.0 * RG,
        1_250.0 * RG,
        250.0 * RG,
    ];
    let t_en = [225.0, 250.0, 270.0, 285.0, 295.0];
    let q_en = [2.0e-4, 1.5e-3, 6.0e-3, 1.2e-2, 1.8e-2];
    let q_sen = [4.0e-4, 3.0e-3, 9.0e-3, 1.5e-2, 2.0e-2];
    let t_u = [230.0, 255.0, 274.0, 288.0, 296.0];
    let q_u = [5.0e-4, 3.0e-3, 9.0e-3, 1.5e-2, 1.9e-2];
    let l_u = [0.0, 0.0, 1.0e-3, 1.5e-3, 0.0];
    let klab = [0_u8, 2, 2, 2, 1];
    let z = [0.0; 5];

    // 1. Out-of-range kcbot and ldcum && kcbot == NO_LEVEL_U32 rejected cleanly without panic
    for bad_kcbot in [nlev as u32, NO_LEVEL_U32] {
        assert!(matches!(
            diagnose_convective_ascent_batch(
                &t_en,
                &q_en,
                &t_en,
                &q_en,
                &q_sen,
                &z,
                &g,
                &gh,
                &p,
                &ph,
                &[-0.1; 5],
                &t_u,
                &q_u,
                &l_u,
                &klab,
                &[2.0],
                &[0.1],
                &[true],
                &[1],
                &[bad_kcbot],
                &[4],
                900.0,
                false,
                false,
                None,
                nlev,
                ncol,
                None,
            ),
            Err(FullposError::InvalidArgument(_))
        ));
    }

    // 2. Zero-thickness layer (geom_h[k] == geom_h[k+1]) avoids 0/0 = NaN in l_u/l_rain
    let mut gh_eq = gh;
    gh_eq[2] = gh_eq[3];
    let asc_eq = diagnose_convective_ascent_batch(
        &t_en,
        &q_en,
        &t_en,
        &q_en,
        &q_sen,
        &z,
        &g,
        &gh_eq,
        &p,
        &ph,
        &[-0.1; 5],
        &t_u,
        &q_u,
        &l_u,
        &klab,
        &[2.0],
        &[0.1],
        &[true],
        &[1],
        &[3],
        &[4],
        900.0,
        false,
        false,
        None,
        nlev,
        ncol,
        None,
    )
    .unwrap();
    assert!(asc_eq.l_u.iter().all(|v| v.is_finite()));
    assert!(asc_eq.l_rain.iter().all(|v| v.is_finite()));

    // 3. nradfr == 0 rejected cleanly in CUCCDIA
    assert!(matches!(
        diagnose_convective_cloud_diag_batch(
            &q_u,
            &l_u,
            &[0.1; 5],
            &[0.0],
            &[3],
            &[1],
            &[true],
            None,
            None,
            None,
            0,
            0,
            true,
            true,
            false,
            nlev,
            ncol,
            None,
        ),
        Err(FullposError::InvalidArgument(_))
    ));

    // 4. Bottom-up ordering rejected across convection kernels
    let mut p_inv = p;
    p_inv.reverse();
    let mut ph_inv = ph;
    ph_inv.reverse();
    let mut g_inv = g;
    g_inv.reverse();
    let mut gh_inv = gh;
    gh_inv.reverse();

    assert!(matches!(
        diagnose_convective_ascent_batch(
            &t_en,
            &q_en,
            &t_en,
            &q_en,
            &q_sen,
            &z,
            &g_inv,
            &gh_inv,
            &p_inv,
            &ph_inv,
            &z,
            &t_u,
            &q_u,
            &l_u,
            &klab,
            &[2.0],
            &[0.1],
            &[true],
            &[1],
            &[3],
            &[4],
            900.0,
            false,
            false,
            None,
            nlev,
            ncol,
            None,
        ),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        diagnose_convective_env_init_batch(
            &t_en, &q_en, &q_sen, None, None, &g_inv, &gh_inv, &ph_inv, nlev, ncol, None, false,
            None,
        ),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        diagnose_cape_cin_batch(&p_inv, &ph_inv, &t_en, &q_en, nlev, ncol, None, false, None),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        diagnose_convective_base_batch(
            &t_en,
            &q_en,
            &gh_inv,
            &ph_inv,
            &[0.0],
            &[0.0],
            None,
            &[0.1],
            &t_en,
            &q_en,
            &q_sen,
            &g_inv,
            &[true],
            false,
            false,
            None,
            None,
            false,
            nlev,
            ncol,
            None,
        ),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        diagnose_edmf_pbl_batch(
            &t_en,
            &q_en,
            &z,
            &z,
            &p_inv,
            &ph_inv,
            &g_inv,
            &gh_inv,
            &[500.0],
            &[0.1],
            &[0.0],
            &[0.0],
            None,
            None,
            &[true],
            900.0,
            true,
            false,
            None,
            nlev,
            ncol,
            None,
        ),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        super::downdraft::diagnose_convective_lfs_batch(
            &t_en,
            &q_en,
            &t_en,
            &q_sen,
            &g_inv,
            &gh_inv,
            &ph_inv,
            &t_u,
            &q_u,
            &[0.1],
            &[0.0],
            &[3],
            &[1],
            &[1],
            &[true],
            false,
            nlev,
            ncol,
            None,
        ),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        super::downdraft::diagnose_convective_downdraft_batch(
            &t_en,
            &q_en,
            &g_inv,
            &gh_inv,
            &ph_inv,
            &t_u,
            &q_u,
            &z,
            &z,
            &z,
            &z,
            &[0.0],
            &[false],
            None,
            None,
            false,
            nlev,
            ncol,
            None,
        ),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        super::downdraft::diagnose_simplified_updraft_batch(
            &q_en,
            &g_inv,
            &gh_inv,
            &ph_inv,
            &q_sen,
            &[300_000.0; 6],
            &t_u,
            &q_u,
            &l_u,
            &z,
            &z,
            &z,
            &klab,
            &[false],
            super::downdraft::SimplifiedUpdraftOptions::default(),
            nlev,
            ncol,
            None,
        ),
        Err(FullposError::InvalidArgument(_))
    ));
}
