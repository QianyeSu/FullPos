use fullpos_core::streaming::{StreamDirection, StreamingAccumulator};
use fullpos_core::thermo_constants::DefaultThermo;

use super::*;

#[test]
fn pbl_height_config_and_to_pbl_constants() {
    let cfg = PblHeightConfig::default();
    assert_eq!(cfg.ri_crit, 0.25);
    assert_eq!(cfg.parcel_excess_k, 0.5);

    let custom = PblHeightConfig {
        ri_crit: 0.35,
        parcel_excess_k: 0.8,
    };
    let pc = custom.to_pbl_constants();
    assert_eq!(pc.ri_crit, 0.35);
    assert!(!pc.is_default());
    assert!(pc.validate().is_ok());
}

#[test]
fn default_pbl_precomputed_constants_match_exact_bits() {
    let p = PblConstants::default();
    assert!(p.is_default());
    assert!(p.validate().is_ok());
    assert!(use_default_pbl(None));
    assert!(use_default_pbl(Some(&p)));

    let expected_zfact1 =
        p.tofd_k1.powf(p.tofd_n1 - p.tofd_n2) / (p.tofd_ih * p.tofd_kflt.powf(p.tofd_n1));
    let expected_zfact2 =
        p.tofd_alpha * p.tofd_beta * p.tofd_cmd * p.tofd_corr * p.tofd_ic * expected_zfact1;
    assert_eq!(DEFAULT_TOFD_ZFACT2.to_bits(), expected_zfact2.to_bits());

    let ev = [
        p.edr_ev_ellrod,
        p.edr_ev_f3d,
        p.edr_ev_mwt,
        p.edr_ev_gwd,
        p.edr_ev_turb,
    ];
    let sd = [
        p.edr_sd_ellrod,
        p.edr_sd_f3d,
        p.edr_sd_mwt,
        p.edr_sd_gwd,
        p.edr_sd_turb,
    ];
    for i in 0..5 {
        let expected_zb = p.edr_c2 / sd[i].sqrt();
        let expected_zea = (p.edr_c1 - expected_zb * ev[i]).exp();
        assert_eq!(DEFAULT_EDR_ZB[i].to_bits(), expected_zb.to_bits());
        assert_eq!(DEFAULT_EDR_ZEA[i].to_bits(), expected_zea.to_bits());
    }

    let resolved = resolve_custom_pbl(None).unwrap();
    assert_eq!(resolved.tofd_zfact2(), DefaultPbl.tofd_zfact2());
    assert_eq!(resolved.edr_zea(), DefaultPbl.edr_zea());
    assert_eq!(resolved.edr_zb(), DefaultPbl.edr_zb());
}

#[test]
fn pbl_constants_validate_rejects_invalid_fields() {
    let bad_pos = PblConstants {
        ri_crit: 0.0,
        ..PblConstants::default()
    };
    assert!(bad_pos.validate().is_err());

    let bad_nonneg = PblConstants {
        tofd_alpha: -0.1,
        ..PblConstants::default()
    };
    assert!(bad_nonneg.validate().is_err());

    let bad_nan = PblConstants {
        edr_c1: f64::NAN,
        ..PblConstants::default()
    };
    assert!(bad_nan.validate().is_err());
}

#[test]
fn pbl_height_batch_and_streaming_parity_and_wstar() {
    // 6 levels (top=0 .. bottom=5), 2 columns:
    // col 0: stable inversion crossing Ri_c=0.25
    // col 1: well-mixed neutral/unstable hitting fallback 1000 m
    let nlev = 6;
    let ncol = 2;
    let g = DefaultThermo.g();
    let z = [3000.0, 2000.0, 1200.0, 600.0, 200.0, 20.0];
    let u = [
        10.0, 12.0, 9.0, 12.0, 7.0, 12.0, 5.0, 12.0, 4.0, 12.0, 3.0, 12.0,
    ];
    let v = [0.0; 12];
    let t = [
        290.0, 270.0, 291.0, 279.8, 292.0, 287.6, 293.0, 293.5, 294.0, 297.4, 292.0, 299.2,
    ];
    let q = [0.005; 12];
    let mut geom = vec![0.0; 12];
    for k in 0..nlev {
        for j in 0..ncol {
            geom[k * ncol + j] = z[k] * g;
        }
    }
    let khfl = [-0.12, -0.08];
    let kqfl = [-1.0e-5, -5.0e-6];

    let batch = diagnose_pbl_height_batch(
        &u,
        &v,
        &t,
        &q,
        &geom,
        nlev,
        ncol,
        Some(khfl.as_slice()),
        Some(kqfl.as_slice()),
        None,
    )
    .unwrap();
    assert!(batch.blh[0] > 20.0 && batch.blh[0] < 600.0);
    assert_eq!(batch.blh[1], 1000.0);
    let ws = batch.w_star.as_ref().unwrap();
    assert!(ws[0] > 0.0 && ws[1] > 0.0);

    // Multi-chunk bottom-up streaming must match monolithic bit-for-bit
    let mut acc = StreamingPblHeightAccumulator::<f64>::new(nlev, ncol, None, None)
        .unwrap()
        .with_surface_fluxes(&khfl, &kqfl)
        .unwrap();
    assert_eq!(acc.direction(), StreamDirection::BottomUp);
    assert!(acc.estimate_memory_bytes(2).unwrap().peak_bytes > 0);
    let done1 = acc
        .feed_chunk(
            &u[8..12],
            &v[8..12],
            &t[8..12],
            &q[8..12],
            &geom[8..12],
            4,
            6,
        )
        .unwrap();
    assert!(!done1);
    let done2 = acc
        .feed_chunk(&u[4..8], &v[4..8], &t[4..8], &q[4..8], &geom[4..8], 2, 4)
        .unwrap();
    assert!(!done2);
    acc.feed_chunk(&u[0..4], &v[0..4], &t[0..4], &q[0..4], &geom[0..4], 0, 2)
        .unwrap();
    let streamed = acc.finalize_with_consume(true).unwrap();
    assert_eq!(streamed, batch);
    assert!(acc.finalize().is_err());

    acc.reset();
    let f32_u: Vec<f32> = u.iter().map(|&x| x as f32).collect();
    let f32_v: Vec<f32> = v.iter().map(|&x| x as f32).collect();
    let f32_t: Vec<f32> = t.iter().map(|&x| x as f32).collect();
    let f32_q: Vec<f32> = q.iter().map(|&x| x as f32).collect();
    let f32_g: Vec<f32> = geom.iter().map(|&x| x as f32).collect();
    let b32 = diagnose_pbl_height_batch(
        &f32_u, &f32_v, &f32_t, &f32_q, &f32_g, nlev, ncol, None, None, None,
    )
    .unwrap();
    assert!((f64::from(b32.blh[0]) - batch.blh[0]).abs() < 1.0e-3);
}

#[test]
fn eis_and_inversion_strength_match_wood_bretherton_and_streaming() {
    let g = DefaultThermo.g();
    let t_sfc = [288.0, 298.0];
    let q_sfc = [0.008, 0.014];
    let p_sfc = [101_325.0, 101_000.0];
    let t_700 = [281.0, 273.0];
    let p_700 = [70_000.0, 70_000.0];
    let geom_700 = [3050.0 * g, 3100.0 * g];
    let p_850 = [85_000.0, 85_000.0];

    let eis_espy = diagnose_eis_batch(
        &t_sfc, &q_sfc, &p_sfc, &t_700, &p_700, &geom_700, &p_850, None, None,
    )
    .unwrap();
    assert!(eis_espy.eis[0] > 5.0 && eis_espy.is_stratocumulus[0]);
    assert!(!eis_espy.is_stratocumulus[1]);

    let lcl_given = [500.0, 900.0];
    let eis_given = diagnose_eis_batch(
        &t_sfc,
        &q_sfc,
        &p_sfc,
        &t_700,
        &p_700,
        &geom_700,
        &p_850,
        Some(lcl_given.as_slice()),
        None,
    )
    .unwrap();
    assert_eq!(eis_given.lcl_m, lcl_given);
    assert_eq!(eis_given.lts, eis_espy.lts);

    // 3D column with marine BL inversion between 600 m and 1100 m (col 0) and monotonic (col 1)
    let nlev = 5;
    let ncol = 2;
    let p = [
        70_000.0, 70_000.0, 85_000.0, 85_000.0, 89_000.0, 89_000.0, 94_000.0, 94_000.0, 101_325.0,
        101_000.0,
    ];
    let z = [
        3050.0, 3100.0, 1500.0, 1500.0, 1100.0, 1100.0, 600.0, 600.0, 10.0, 10.0,
    ];
    let t = [
        281.0, 273.0, 286.0, 284.0, 289.0, 287.0, 283.0, 291.0, 288.0, 298.0,
    ];
    let q = [
        0.002, 0.002, 0.003, 0.004, 0.004, 0.006, 0.007, 0.010, 0.008, 0.014,
    ];
    let mut geom = vec![0.0; nlev * ncol];
    for k in 0..nlev {
        for j in 0..ncol {
            geom[k * ncol + j] = z[k * ncol + j] * g;
        }
    }

    let inv_auto =
        diagnose_inversion_strength_batch(&t, &q, &p, &geom, nlev, ncol, None, None, None, None)
            .unwrap();
    assert_eq!(inv_auto.eis, eis_espy.eis);
    assert_eq!(inv_auto.inversion_base_m[0], 600.0);
    assert_eq!(inv_auto.inversion_top_m[0], 1100.0);
    assert_eq!(inv_auto.inversion_strength_k[0], 6.0);
    assert!(inv_auto.inversion_base_m[1].is_nan());
    assert_eq!(inv_auto.inversion_strength_k[1], 0.0);

    let mut acc =
        StreamingInversionAccumulator::<f64>::new(nlev, ncol, Some(0), Some(1), None, None, None)
            .unwrap();
    acc.feed_chunk(&t[6..10], &q[6..10], &p[6..10], &geom[6..10], 3, 5)
        .unwrap();
    acc.feed_chunk(&t[0..6], &q[0..6], &p[0..6], &geom[0..6], 0, 3)
        .unwrap();
    let streamed = acc.finalize_with_consume(true).unwrap();
    assert_eq!(streamed.eis, inv_auto.eis);
    assert_eq!(streamed.inversion_strength_k, inv_auto.inversion_strength_k);
}

#[test]
fn layer_richardson_and_convective_velocity_scale_match_vdfhghtn() {
    let nlev = 3;
    let ncol = 2;
    let g = DefaultThermo.g();
    let u = [12.0, 0.0, 8.0, 0.0, 4.0, 0.0];
    let v = [0.0; 6];
    let t = [285.0, 290.0, 289.0, 290.0, 293.0, 290.0];
    let q = [0.004, 0.01, 0.006, 0.01, 0.008, 0.01];
    let geom = [
        1500.0 * g,
        1500.0 * g,
        800.0 * g,
        800.0 * g,
        20.0 * g,
        20.0 * g,
    ];

    let pri = diagnose_layer_richardson_batch(&u, &v, &t, &q, &geom, nlev, ncol, None).unwrap();
    assert_eq!(pri.len(), 6);
    assert_eq!(pri[4], 0.0);
    assert_eq!(pri[5], 0.0);
    assert!(pri[0].is_finite() && pri[1].is_finite());

    let (khv_up, ws_up) = convective_velocity_scale_point(-0.1, -1.0e-5, 295.0, 0.01, 800.0, None);
    assert!(khv_up < 0.0 && ws_up > 0.0);
    let (khv_stab, ws_stab) =
        convective_velocity_scale_point(0.05, 1.0e-5, 295.0, 0.01, 800.0, None);
    assert!(khv_stab > 0.0 && ws_stab == 0.0);

    let batch = diagnose_convective_velocity_scale_batch(
        &[-0.1, 0.05],
        &[-1.0e-5, 1.0e-5],
        &[295.0, 295.0],
        &[0.01, 0.01],
        &[800.0, 800.0],
        None,
    )
    .unwrap();
    assert_eq!(batch.khvfl, vec![khv_up, khv_stab]);
    assert_eq!(batch.w_star, vec![ws_up, ws_stab]);
}

#[test]
fn turbulence_edr_and_cat_ellrod_match_diag_turb() {
    let nlev = 4;
    let ncol = 2;
    let g = DefaultThermo.g();
    let u = [25.0, 15.0, 20.0, 14.0, 12.0, 12.0, 5.0, 10.0];
    let v = [5.0, 2.0, 4.0, 2.0, 2.0, 1.0, 1.0, 1.0];
    let tend_udif = [1.0e-4; 8];
    let tend_vdif = [0.5e-4; 8];
    let tenogw_u = [2.0e-5; 8];
    let tenogw_v = [1.0e-5; 8];
    let disscu = [1.0e-4, 0.0, 2.0e-4, 0.0, 0.0, 0.0, 0.0, 0.0];

    let edr_no_gwd = diagnose_turbulence_edr_batch(
        &u, &v, &tend_udif, &tend_vdif, &tenogw_u, &tenogw_v, &disscu, nlev, ncol, 1, None, None,
    )
    .unwrap();
    assert_eq!(edr_no_gwd.edr_cat[0], 0.0);
    assert!(edr_no_gwd.edr_cat[2] > 0.0);
    assert_eq!(edr_no_gwd.edr_mwt, vec![0.0; 8]);

    let paph = [
        20_000.0, 20_000.0, 45_000.0, 45_000.0, 70_000.0, 70_000.0, 90_000.0, 90_000.0, 101_000.0,
        101_000.0,
    ];
    let tend_t = [1.0e-4, 1.0e-4, 2.0e-4, 2.0e-4, 1.0e-4, 1.0e-4, 0.0, 0.0];
    let k_type = [1, 0];
    let gwd_in = ConvectiveGwdInput {
        k_type: &k_type,
        k_launch: 2,
        k_heat_top: 0,
        k_heat_bot: 2,
        tend_t: &tend_t,
        paph: &paph,
    };
    let edr_gwd = diagnose_turbulence_edr_batch(
        &u,
        &v,
        &tend_udif,
        &tend_vdif,
        &tenogw_u,
        &tenogw_v,
        &disscu,
        nlev,
        ncol,
        1,
        Some(&gwd_in),
        None,
    )
    .unwrap();
    assert!(edr_gwd.edr_mwt[2] > edr_no_gwd.edr_mwt[2]);
    assert_eq!(edr_gwd.edr_mwt[3], 0.0);
    assert_eq!(edr_gwd.edr_mwt[6], 0.0);

    let t = [230.0, 232.0, 255.0, 256.0, 275.0, 276.0, 290.0, 291.0];
    let p = [
        30_000.0, 30_000.0, 50_000.0, 50_000.0, 75_000.0, 75_000.0, 98_000.0, 98_000.0,
    ];
    let geom = [
        9000.0 * g,
        9000.0 * g,
        5500.0 * g,
        5500.0 * g,
        2500.0 * g,
        2500.0 * g,
        200.0 * g,
        200.0 * g,
    ];
    let dudx = [1.0e-5; 8];
    let dvdx = [2.0e-5; 8];
    let vor = [3.0e-5; 8];
    let div = [-1.0e-5; 8];
    let ri = [0.4; 8];
    let dtdx = [2.0e-5; 8];
    let dtdy = [-1.5e-5; 8];
    let orog = [1200.0, 1200.0];
    let orog_std = [50.0, 5.0];
    let uv_low = [15.0, 15.0];
    let cat = diagnose_cat_ellrod_batch(
        &u,
        &v,
        &t,
        &p,
        &geom,
        &dudx,
        &dvdx,
        &vor,
        &div,
        nlev,
        ncol,
        1,
        Some(ri.as_slice()),
        Some(dtdx.as_slice()),
        Some(dtdy.as_slice()),
        Some(orog.as_slice()),
        Some(orog_std.as_slice()),
        Some(uv_low.as_slice()),
        None,
    )
    .unwrap();
    assert!(cat.ellrod1[2] > 0.0 && cat.edr_ellrod[2] > 0.0);
    let f3d = cat.f3d.as_ref().unwrap();
    let mwt = cat.edr_mwt.as_ref().unwrap();
    assert!(f3d[2] > 0.0 && mwt[2] > 0.0);
    assert_eq!(mwt[3], 0.0);
}

#[test]
fn refractivity_ducting_handles_elevated_surface_and_no_duct() {
    let g = DefaultThermo.g();
    // 5 levels, 3 columns:
    // col 0: elevated duct (sharp moisture drop between 600 m and 1000 m, ZM_SURF < ZM_MIN)
    // col 1: surface duct (sharp drop right above lowest level)
    // col 2: standard well-mixed profile (no duct -> -1.0 sentinels)
    let nlev = 5;
    let ncol = 3;
    let z = [2000.0, 1400.0, 1000.0, 600.0, 50.0];
    let p = [
        80_000.0, 80_000.0, 80_000.0, 86_000.0, 86_000.0, 86_000.0, 90_000.0, 90_000.0, 90_000.0,
        94_500.0, 94_500.0, 94_500.0, 100_500.0, 100_500.0, 100_500.0,
    ];
    let t = [
        276.0, 276.0, 276.0, 281.0, 281.0, 281.0, 287.0, 285.0, 284.0, 285.0, 288.0, 287.5, 289.0,
        289.0, 292.0,
    ];
    let q = [
        0.002, 0.002, 0.006, 0.0025, 0.0025, 0.007, 0.002, 0.003, 0.008, 0.015, 0.0035, 0.009,
        0.010, 0.016, 0.010,
    ];
    let mut geom = vec![0.0; nlev * ncol];
    for k in 0..nlev {
        for j in 0..ncol {
            geom[k * ncol + j] = z[k] * g;
        }
    }

    let batch =
        diagnose_refractivity_ducting_batch(&t, &q, &p, &geom, nlev, ncol, true, None).unwrap();
    assert_eq!(batch.refractivity.as_ref().unwrap().len(), nlev * ncol);

    assert_eq!(batch.trapping_base_height[0], 600.0);
    assert_eq!(batch.trapping_top_height[0], 1000.0);
    assert!(batch.duct_base_height[0] > 50.0 && batch.duct_base_height[0] <= 600.0);
    assert!(batch.dndz_min[0] >= 0.157 && batch.dndz_avg[0] >= 0.157);

    assert_eq!(batch.trapping_base_height[1], 0.0);
    assert_eq!(batch.duct_base_height[1], 0.0);

    assert_eq!(batch.trapping_base_height[2], -1.0);
    assert_eq!(batch.trapping_top_height[2], -1.0);
    assert_eq!(batch.duct_base_height[2], -1.0);
    assert_eq!(batch.dndz_min[2], -1.0);

    let mut acc = StreamingDuctingAccumulator::<f64>::new(nlev, ncol, None, None).unwrap();
    acc.feed_chunk(&t[9..15], &q[9..15], &p[9..15], &geom[9..15], 3, 5)
        .unwrap();
    acc.feed_chunk(&t[0..9], &q[0..9], &p[0..9], &geom[0..9], 0, 3)
        .unwrap();
    let streamed = acc.finalize_with_consume(true).unwrap();
    assert_eq!(streamed.dndz_min, batch.dndz_min);
    assert_eq!(streamed.dndz_avg, batch.dndz_avg);
    assert_eq!(streamed.duct_base_height, batch.duct_base_height);
    assert_eq!(streamed.trapping_base_height, batch.trapping_base_height);
    assert_eq!(streamed.trapping_top_height, batch.trapping_top_height);
}

#[test]
fn tofd_zeroes_above_zmax_and_preserves_repdu2_floor() {
    let g = DefaultThermo.g();
    let nlev = 3;
    let ncol = 2;
    let u = [10.0, 10.0, 0.0, 8.0, 5.0, 5.0];
    let v = [0.0; 6];
    let geom = [
        5500.0 * g,
        5500.0 * g,
        1500.0 * g,
        1500.0 * g,
        100.0 * g,
        100.0 * g,
    ];
    let sigflt = [200.0, 0.0];

    let tofd = diagnose_tofd_batch(&u, &v, &geom, &sigflt, nlev, ncol, None).unwrap();
    assert_eq!(tofd[0], 0.0);
    assert_eq!(tofd[1], 0.0);
    assert!(tofd[2] > 0.0);
    assert!(tofd[4] > tofd[2]);
    assert_eq!(tofd[3], 0.0);
    assert_eq!(tofd[5], 0.0);
}

#[test]
fn edge_cases_and_custom_constants_paths_succeed() {
    // Empty ncol = 0 across batch routines
    let empty: [f64; 0] = [];
    let pbl0 = diagnose_pbl_height_batch(
        &empty, &empty, &empty, &empty, &empty, 3, 0, None, None, None,
    )
    .unwrap();
    assert!(pbl0.blh.is_empty());
    let tofd0 = diagnose_tofd_batch(&empty, &empty, &empty, &empty, 3, 0, None).unwrap();
    assert!(tofd0.is_empty());

    // Single level nlev = 1 hits fallback BLH and zero PRI
    let g = DefaultThermo.g();
    let pbl1 = diagnose_pbl_height_batch(
        &[5.0],
        &[0.0],
        &[290.0],
        &[0.008],
        &[10.0 * g],
        1,
        1,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(pbl1.blh[0], 1000.0);
    let pri1 = diagnose_layer_richardson_batch(
        &[5.0],
        &[0.0],
        &[290.0],
        &[0.008],
        &[10.0 * g],
        1,
        1,
        None,
    )
    .unwrap();
    assert_eq!(pri1, vec![0.0]);

    // Custom ThermodynamicConstants + MoistThermoConstants + PblConstants on EIS
    let tc = fullpos_core::ThermodynamicConstants::from_overrides(
        Some(287.5),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    let mc = MoistThermoConstants {
        zqmax: 0.45,
        ..MoistThermoConstants::default()
    };
    let pc = PblConstants {
        eis_sc_threshold_k: 4.0,
        ..PblConstants::default()
    };
    let eis_c = diagnose_eis_batch_with_constants(
        &[288.0],
        &[0.008],
        &[101_325.0],
        &[281.0],
        &[70_000.0],
        &[3050.0 * g],
        &[85_000.0],
        None,
        Some(&tc),
        Some(&mc),
        Some(&pc),
    )
    .unwrap();
    assert!(eis_c.eis[0].is_finite() && eis_c.is_stratocumulus[0]);

    // Ducting: trapping gradient above 2500 m is ignored; open-at-top is guarded
    let t_hi = [280.0, 285.0, 290.0];
    let q_hi = [0.001, 0.015, 0.016];
    let p_hi = [70_000.0, 73_000.0, 99_000.0];
    let geom_hi = [3000.0 * g, 2600.0 * g, 100.0 * g];
    let d_hi =
        diagnose_refractivity_ducting_batch(&t_hi, &q_hi, &p_hi, &geom_hi, 3, 1, false, None)
            .unwrap();
    assert_eq!(d_hi.trapping_base_height[0], -1.0);

    let t_open_sfc = [286.0, 287.0, 289.0];
    let q_open_sfc = [0.0005, 0.008, 0.018];
    let p_open_sfc = [92_000.0, 96_000.0, 100_000.0];
    let geom_open_sfc = [600.0 * g, 350.0 * g, 50.0 * g];
    let d_open_sfc = diagnose_refractivity_ducting_batch(
        &t_open_sfc,
        &q_open_sfc,
        &p_open_sfc,
        &geom_open_sfc,
        3,
        1,
        false,
        None,
    )
    .unwrap();
    assert_eq!(d_open_sfc.trapping_base_height[0], 0.0);
    assert_eq!(d_open_sfc.trapping_top_height[0], 600.0);

    let t_open_elev = [286.0, 285.0, 289.0];
    let q_open_elev = [0.001, 0.016, 0.016];
    let p_open_elev = [88_000.0, 92_000.0, 100_000.0];
    let geom_open_elev = [1200.0 * g, 800.0 * g, 50.0 * g];
    let d_open_elev = diagnose_refractivity_ducting_batch(
        &t_open_elev,
        &q_open_elev,
        &p_open_elev,
        &geom_open_elev,
        3,
        1,
        false,
        None,
    )
    .unwrap();
    assert_eq!(d_open_elev.trapping_base_height[0], 800.0);
    assert_eq!(d_open_elev.trapping_top_height[0], 1200.0);

    // Custom inversion_search_max_z_m excludes higher inversions, and pbl_ri_cap getter matches
    let pc_inv = PblConstants {
        inversion_search_max_z_m: 900.0,
        pbl_ri_cap: 42.0,
        ..PblConstants::default()
    };
    assert_eq!(
        resolve_custom_pbl(Some(&pc_inv)).unwrap().pbl_ri_cap(),
        42.0
    );
    assert_eq!(DefaultPbl.pbl_ri_cap(), 50.0);
    let t_inv = [285.0, 290.0, 282.0, 288.0];
    let q_inv = [0.002, 0.004, 0.007, 0.009];
    let p_inv = [70_000.0, 85_000.0, 90_000.0, 100_000.0];
    let geom_inv = [3000.0 * g, 1200.0 * g, 700.0 * g, 10.0 * g];
    let inv_capped = diagnose_inversion_strength_batch_with_constants(
        &t_inv,
        &q_inv,
        &p_inv,
        &geom_inv,
        4,
        1,
        None,
        None,
        None,
        None,
        None,
        Some(&pc_inv),
    )
    .unwrap();
    assert_eq!(inv_capped.inversion_strength_k[0], 0.0);
    assert!(inv_capped.inversion_base_m[0].is_nan());
}

#[test]
fn pbl_new_constants_validation_and_sensitivity() {
    let def = PblConstants::default();
    assert_eq!(def.tofd_zfact2, DEFAULT_TOFD_ZFACT2);
    assert_eq!(def.edr_zea, DEFAULT_EDR_ZEA);
    assert_eq!(def.edr_zb, DEFAULT_EDR_ZB);

    for bad in [
        PblConstants {
            tofd_zfact2: -1.0,
            ..def
        },
        PblConstants {
            diag_turb_diss_exp: -0.1,
            ..def
        },
        PblConstants {
            diag_turb_cgwd_exp: -0.1,
            ..def
        },
        PblConstants {
            edr_zea: [-1.0, 1.0, 1.0, 1.0, 1.0],
            ..def
        },
        PblConstants {
            edr_zb: [f64::NAN, 0.5, 0.5, 0.5, 0.5],
            ..def
        },
    ] {
        assert!(bad.validate().is_err());
    }

    // TOFD zfact2 override changes output
    let u = [10.0, 12.0];
    let v = [4.0, 3.0];
    let geom = [500.0 * 9.80665, 100.0 * 9.80665];
    let sigflt = [25.0];
    let tofd_def =
        diagnose_tofd_batch_with_constants(&u, &v, &geom, &sigflt, 2, 1, None, None).unwrap();
    let pc_tofd = PblConstants {
        tofd_zfact2: def.tofd_zfact2 * 2.0,
        ..def
    };
    let tofd_cus =
        diagnose_tofd_batch_with_constants(&u, &v, &geom, &sigflt, 2, 1, None, Some(&pc_tofd))
            .unwrap();
    assert_ne!(tofd_cus, tofd_def);

    // Zero TOFD drag coefficient (tofd_alpha = 0.0 or tofd_zfact2 = 0.0) must pass
    // validate(), ResolvedPblConstants::new(), and diagnose_tofd_batch_with_constants().
    for zero_pc in [
        PblConstants {
            tofd_alpha: 0.0,
            ..def
        },
        PblConstants {
            tofd_zfact2: 0.0,
            ..def
        },
    ] {
        assert!(zero_pc.validate().is_ok());
        let resolved_zero = ResolvedPblConstants::new(zero_pc).unwrap();
        assert_eq!(resolved_zero.tofd_zfact2, 0.0);
        let tofd_zero =
            diagnose_tofd_batch_with_constants(&u, &v, &geom, &sigflt, 2, 1, None, Some(&zero_pc))
                .unwrap();
        assert_eq!(tofd_zero, vec![0.0, 0.0]);
    }

    // EDR zea/zb/diag_turb_* overrides change turbulence EDR output
    let u_edr = [20.0, 18.0, 10.0];
    let v_edr = [5.0, 4.0, 2.0];
    let tend_udif = [-1.0e-3, -2.0e-3, -1.5e-3];
    let tend_vdif = [0.5e-3, 1.0e-3, 0.8e-3];
    let tenogw_u = [-2.0e-4, -3.0e-4, -1.0e-4];
    let tenogw_v = [1.0e-4, 2.0e-4, 0.5e-4];
    let disscu = [1.0e-4, 2.0e-4, 1.5e-4];
    let edr_def = diagnose_turbulence_edr_batch_with_constants(
        &u_edr, &v_edr, &tend_udif, &tend_vdif, &tenogw_u, &tenogw_v, &disscu, 3, 1, 0, None, None,
        None,
    )
    .unwrap();
    let pc_edr = PblConstants {
        edr_zea: [0.25, 0.25, 0.25, 0.25, 0.25],
        edr_zb: [0.4, 0.4, 0.4, 0.4, 0.4],
        diag_turb_diss_exp: 0.4,
        ..def
    };
    let edr_cus = diagnose_turbulence_edr_batch_with_constants(
        &u_edr,
        &v_edr,
        &tend_udif,
        &tend_vdif,
        &tenogw_u,
        &tenogw_v,
        &disscu,
        3,
        1,
        0,
        None,
        None,
        Some(&pc_edr),
    )
    .unwrap();
    assert_ne!(edr_cus.edr_cat, edr_def.edr_cat);
}

#[test]
fn pbl_rplrg_validation_and_sensitivity() {
    let def = PblConstants::default();
    assert_eq!(def.rplrg, 1.0);
    assert!(PblConstants { rplrg: 0.0, ..def }.validate().is_err());
    assert!(PblConstants { rplrg: -1.0, ..def }.validate().is_err());

    let pc_rplrg = PblConstants { rplrg: 2.0, ..def };
    // StreamingPblHeightAccumulator::new + fallback_blh sensitivity
    let mut acc_def = StreamingPblHeightAccumulator::<f64>::new(2, 1, None, Some(&def)).unwrap();
    let mut acc_cus =
        StreamingPblHeightAccumulator::<f64>::new(2, 1, None, Some(&pc_rplrg)).unwrap();
    let u_fb = [10.0, 10.0];
    let v_fb = [0.0, 0.0];
    let t_fb = [285.0, 290.0];
    let q_fb = [0.005, 0.005];
    let geom_fb = [500.0 * 9.80665, 100.0 * 9.80665];
    acc_def
        .feed_chunk(&u_fb, &v_fb, &t_fb, &q_fb, &geom_fb, 0, 2)
        .unwrap();
    acc_cus
        .feed_chunk(&u_fb, &v_fb, &t_fb, &q_fb, &geom_fb, 0, 2)
        .unwrap();
    assert_eq!(acc_def.finalize().unwrap().blh[0], 1000.0);
    assert_eq!(acc_cus.finalize().unwrap().blh[0], 500.0);

    // TOFD sensitivity to rplrg
    let u = [10.0, 12.0];
    let v = [4.0, 3.0];
    let geom = [500.0 * 9.80665, 100.0 * 9.80665];
    let sigflt = [25.0];
    let tofd_def =
        diagnose_tofd_batch_with_constants(&u, &v, &geom, &sigflt, 2, 1, None, Some(&def)).unwrap();
    let tofd_cus =
        diagnose_tofd_batch_with_constants(&u, &v, &geom, &sigflt, 2, 1, None, Some(&pc_rplrg))
            .unwrap();
    assert_ne!(tofd_cus, tofd_def);
}

#[test]
fn pbl_nan_propagation() {
    let nan = f64::NAN;

    let ws_nan = diagnose_convective_velocity_scale_batch(
        &[nan, -0.1],
        &[-1.0e-5, -1.0e-5],
        &[295.0, 295.0],
        &[0.01, 0.01],
        &[800.0, 800.0],
        None,
    )
    .unwrap();
    assert!(ws_nan.w_star[0].is_nan());
    assert!(ws_nan.w_star[1] > 0.0);

    let tofd_nan = diagnose_tofd_batch(
        &[10.0, 12.0],
        &[4.0, 3.0],
        &[nan, 100.0 * 9.80665],
        &[25.0],
        2,
        1,
        None,
    )
    .unwrap();
    assert!(tofd_nan[0].is_nan());
    assert!(tofd_nan[1].is_finite());

    let u3 = [10.0, nan, 5.0];
    let v3 = [0.0, 1.0, 2.0];
    let geom3 = [2000.0 * 9.80665, 1000.0 * 9.80665, 100.0 * 9.80665];
    let zeros = [0.0; 3];
    let edr_nan = diagnose_turbulence_edr_batch_with_constants(
        &u3,
        &v3,
        &[nan, 1.0e-4, 1.0e-4],
        &zeros,
        &zeros,
        &zeros,
        &zeros,
        3,
        1,
        0,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(edr_nan.edr_cat[0].is_nan());
    assert!(edr_nan.edr_cat[1].is_nan());

    let p3 = [70000.0, 85000.0, 99000.0];
    let t3 = [270.0, 280.0, 290.0];
    let ri3 = [1.0, nan, 1.0];
    let cat_nan = diagnose_cat_ellrod_batch(
        &[15.0, 10.0, 5.0],
        &v3,
        &t3,
        &p3,
        &geom3,
        &zeros,
        &zeros,
        &zeros,
        &zeros,
        3,
        1,
        1,
        Some(&ri3),
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(cat_nan.edr_ellrod[1].is_nan());

    // Refractivity ducting: NaN inside a trapping layer must propagate to dndz_min.
    let mut duct_acc = StreamingDuctingAccumulator::<f64>::new(4, 1, None, None).unwrap();
    let d_t = [265.0, 282.0, 286.0, 280.0];
    let d_q = [0.001, nan, 0.002, 0.014];
    let d_p = [75000.0, 90000.0, 95000.0, 100000.0];
    let d_g = [
        2500.0 * 9.80665,
        1000.0 * 9.80665,
        500.0 * 9.80665,
        50.0 * 9.80665,
    ];
    duct_acc.feed_chunk(&d_t, &d_q, &d_p, &d_g, 0, 4).unwrap();
    let duct_out = duct_acc.finalize().unwrap();
    assert!(duct_out.dndz_min[0].is_nan());

    let blh_nan = diagnose_pbl_height_batch(
        &[10.0, 5.0],
        &[0.0, 0.0],
        &[280.0, 285.0],
        &[0.006, 0.008],
        &[1000.0 * 9.80665, 50.0 * 9.80665],
        2,
        1,
        Some(&[nan]),
        Some(&[0.0]),
        None,
    )
    .unwrap();
    assert!(blh_nan.w_star.unwrap()[0].is_nan());
}

#[test]
fn ducting_chunk_levels_one_elevated_duct_parity_418() {
    let g = DefaultThermo.g();
    // 5 levels, 2 cols: col 0 elevated duct (600 m - 1000 m), col 1 standard no duct
    let nlev = 5;
    let ncol = 2;
    let z = [2000.0, 1400.0, 1000.0, 600.0, 50.0];
    let p = [
        80_000.0, 80_000.0, 86_000.0, 86_000.0, 90_000.0, 90_000.0, 94_500.0, 94_500.0, 100_500.0,
        100_500.0,
    ];
    let t = [
        276.0, 276.0, 281.0, 281.0, 287.0, 284.0, 285.0, 287.5, 289.0, 292.0,
    ];
    let q = [
        0.002, 0.006, 0.0025, 0.007, 0.002, 0.008, 0.015, 0.009, 0.010, 0.010,
    ];
    let mut geom = vec![0.0; nlev * ncol];
    for k in 0..nlev {
        for j in 0..ncol {
            geom[k * ncol + j] = z[k] * g;
        }
    }

    let mono =
        diagnose_refractivity_ducting_batch(&t, &q, &p, &geom, nlev, ncol, false, None).unwrap();
    assert!(mono.duct_base_height[0] > 0.0);

    // chunks=1 (bottom-up 1-level chunks) MUST match monolithic bit-for-bit
    for chunk_sz in [1usize, 2, 3] {
        let mut acc = StreamingDuctingAccumulator::<f64>::new(nlev, ncol, None, None).unwrap();
        let mut k_stop = nlev;
        while k_stop > 0 {
            let k_start = k_stop.saturating_sub(chunk_sz);
            let s = k_start * ncol;
            let e = k_stop * ncol;
            let done = acc
                .feed_chunk(&t[s..e], &q[s..e], &p[s..e], &geom[s..e], k_start, k_stop)
                .unwrap();
            k_stop = k_start;
            if done {
                break;
            }
        }
        let streamed = acc.finalize_with_consume(true).unwrap();
        assert_eq!(streamed.duct_base_height, mono.duct_base_height);
        assert_eq!(streamed.dndz_min, mono.dndz_min);
        assert_eq!(streamed.dndz_avg, mono.dndz_avg);
        assert_eq!(streamed.trapping_base_height, mono.trapping_base_height);
        assert_eq!(streamed.trapping_top_height, mono.trapping_top_height);
    }
}

#[test]
fn pbl_inversion_ducting_edr_nan_and_ordering_guards_419_422_424() {
    let nan = f64::NAN;
    let g = DefaultThermo.g();

    // 1. PBL height: surface NaN, all-NaN, and interior NaN before crossing ri_crit -> NaN
    let z4 = [2000.0, 1200.0, 500.0, 20.0];
    let geom4: Vec<f64> = z4.iter().map(|&z| z * g).collect();
    let u4 = [10.0, 8.0, 6.0, 4.0];
    let v4 = [0.0; 4];
    let q4 = [0.006; 4];
    let mut t4_sfc_nan = [290.0, 291.0, 292.0, nan];
    let pbl_sfc_nan = diagnose_pbl_height_batch(
        &u4,
        &v4,
        &t4_sfc_nan,
        &q4,
        &geom4,
        4,
        1,
        Some(&[-0.1]),
        Some(&[-1e-5]),
        None,
    )
    .unwrap();
    assert!(pbl_sfc_nan.blh[0].is_nan());
    assert!(pbl_sfc_nan.w_star.unwrap()[0].is_nan());

    t4_sfc_nan = [290.0, 291.0, nan, 295.0]; // interior NaN below well-mixed crossing
    let pbl_int_nan = diagnose_pbl_height_batch(
        &u4,
        &v4,
        &t4_sfc_nan,
        &q4,
        &geom4,
        4,
        1,
        Some(&[-0.1]),
        Some(&[-1e-5]),
        None,
    )
    .unwrap();
    assert!(pbl_int_nan.blh[0].is_nan());
    assert!(pbl_int_nan.w_star.unwrap()[0].is_nan());

    let all_nan4 = [nan; 4];
    let pbl_all_nan = diagnose_pbl_height_batch(
        &all_nan4, &all_nan4, &all_nan4, &all_nan4, &all_nan4, 4, 1, None, None, None,
    )
    .unwrap();
    assert!(pbl_all_nan.blh[0].is_nan());

    // 2. EIS & StreamingInversionAccumulator: t <= 0, NaN in p/t/geom, all-NaN -> all NaN
    let (eis_bad_t, _, _, _, sc_bad_t) = eval_eis_point(
        0.0,
        0.01,
        101_325.0,
        280.0,
        70_000.0,
        3000.0 * g,
        85_000.0,
        None,
        &fullpos_core::thermo_constants::default_custom_thermo(),
        &default_custom_pbl(),
        None,
    );
    assert!(eis_bad_t.is_nan() && !sc_bad_t);

    let inv_all_nan = diagnose_inversion_strength_batch(
        &all_nan4, &all_nan4, &all_nan4, &all_nan4, 4, 1, None, None, None, None,
    )
    .unwrap();
    assert!(inv_all_nan.eis[0].is_nan());
    assert!(inv_all_nan.lts[0].is_nan());
    assert!(inv_all_nan.lcl_m[0].is_nan());
    assert!(inv_all_nan.inversion_base_m[0].is_nan());
    assert!(inv_all_nan.inversion_top_m[0].is_nan());
    assert!(inv_all_nan.inversion_strength_k[0].is_nan());

    // Corrupted p inside auto-search must produce NaN EIS/LTS
    let p4_nan = [70_000.0, nan, 90_000.0, 100_000.0];
    let t4_ok = [281.0, 286.0, 283.0, 288.0];
    let inv_p_nan = diagnose_inversion_strength_batch(
        &t4_ok, &q4, &p4_nan, &geom4, 4, 1, None, None, None, None,
    )
    .unwrap();
    assert!(inv_p_nan.eis[0].is_nan());
    assert!(inv_p_nan.lts[0].is_nan());

    // 3. Ducting: trapping-layer NaN and all-NaN -> NaN across all 5 outputs
    let d_t = [265.0, 282.0, 286.0, 280.0];
    let d_q = [0.001, nan, 0.002, 0.014];
    let d_p = [75_000.0, 90_000.0, 95_000.0, 100_000.0];
    let d_g = [2500.0 * g, 1000.0 * g, 500.0 * g, 50.0 * g];
    let duct_trap_nan =
        diagnose_refractivity_ducting_batch(&d_t, &d_q, &d_p, &d_g, 4, 1, false, None).unwrap();
    assert!(duct_trap_nan.dndz_min[0].is_nan());
    assert!(duct_trap_nan.dndz_avg[0].is_nan());
    assert!(duct_trap_nan.duct_base_height[0].is_nan());
    assert!(duct_trap_nan.trapping_base_height[0].is_nan());
    assert!(duct_trap_nan.trapping_top_height[0].is_nan());

    let duct_all_nan = diagnose_refractivity_ducting_batch(
        &all_nan4, &all_nan4, &all_nan4, &all_nan4, 4, 1, false, None,
    )
    .unwrap();
    assert!(duct_all_nan.dndz_min[0].is_nan());
    assert!(duct_all_nan.dndz_avg[0].is_nan());
    assert!(duct_all_nan.duct_base_height[0].is_nan());
    assert!(duct_all_nan.trapping_base_height[0].is_nan());
    assert!(duct_all_nan.trapping_top_height[0].is_nan());

    // 4. TurbEdrKernel: NaN wind/GWD input must propagate NaN to edr_mwt as well as edr_cat
    let zeros3 = [0.0; 3];
    let edr_wind_nan = diagnose_turbulence_edr_batch_with_constants(
        &[10.0, nan, 5.0],
        &[0.0, 1.0, 2.0],
        &[1.0e-4; 3],
        &zeros3,
        &zeros3,
        &zeros3,
        &zeros3,
        3,
        1,
        0,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(edr_wind_nan.edr_cat[1].is_nan());
    assert!(edr_wind_nan.edr_mwt[1].is_nan());

    // 5. #422 item 4: partial (orog, orog_std, uv_low) tuple rejected
    let p3 = [70_000.0, 85_000.0, 99_000.0];
    let t3 = [270.0, 280.0, 290.0];
    let g3 = [2000.0 * g, 1000.0 * g, 100.0 * g];
    let u3 = [15.0, 10.0, 5.0];
    let v3 = [0.0, 1.0, 2.0];
    let err_partial = diagnose_cat_ellrod_batch(
        &u3,
        &v3,
        &t3,
        &p3,
        &g3,
        &zeros3,
        &zeros3,
        &zeros3,
        &zeros3,
        3,
        1,
        1,
        None,
        Some(&zeros3),
        Some(&zeros3),
        Some(&[500.0]),
        None,
        None,
        None,
    )
    .unwrap_err();
    assert!(matches!(err_partial, FullposError::InvalidArgument(_)));

    // 6. #424 item 1: PblConstants resolved edr_zb -> edr_zea, overflow checks, PblHeightConfig
    let def = PblConstants::default();
    let custom_zb = PblConstants {
        edr_zb: [0.45, 0.45, 0.45, 0.45, 0.45],
        ..def
    };
    let resolved_zb = ResolvedPblConstants::new(custom_zb).unwrap();
    let expected_zea0 = (def.edr_c1 - 0.45 * def.edr_ev_ellrod).exp();
    assert!((resolved_zb.edr_zea[0] - expected_zea0).abs() < 1e-13);

    // Overflow/underflow checks
    assert!(ResolvedPblConstants::new(PblConstants {
        edr_c1: 1000.0,
        ..def
    })
    .is_err());
    assert!(ResolvedPblConstants::new(PblConstants {
        edr_c1: -1000.0,
        ..def
    })
    .is_err());
    assert!(ResolvedPblConstants::new(PblConstants {
        tofd_k1: 1.0e-100,
        tofd_n1: 100.0,
        ..def
    })
    .is_err());

    assert!(PblHeightConfig {
        ri_crit: 0.35,
        parcel_excess_k: 0.5,
    }
    .try_to_pbl_constants()
    .is_ok());
    assert!(PblHeightConfig {
        ri_crit: 0.35,
        parcel_excess_k: 1.2,
    }
    .try_to_pbl_constants()
    .is_err());

    // 7. #424 item 5: bottom-up vertical ordering guard on monolithic & streaming (no state mutation)
    let geom_bu = [20.0 * g, 500.0 * g, 1200.0 * g, 2000.0 * g];
    let p_bu = [100_000.0, 90_000.0, 80_000.0, 70_000.0];
    assert!(matches!(
        diagnose_pbl_height_batch(&u4, &v4, &t4_ok, &q4, &geom_bu, 4, 1, None, None, None),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        diagnose_inversion_strength_batch(
            &t4_ok, &q4, &p_bu, &geom_bu, 4, 1, None, None, None, None
        ),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        diagnose_refractivity_ducting_batch(&t4_ok, &q4, &p_bu, &geom_bu, 4, 1, false, None),
        Err(FullposError::InvalidArgument(_))
    ));

    // Streaming chunk_levels == 1 catches inversion across chunk boundary without mutating state
    let mut pbl_acc = StreamingPblHeightAccumulator::<f64>::new(4, 1, None, None).unwrap();
    assert!(pbl_acc
        .feed_chunk(
            &u4[3..4],
            &v4[3..4],
            &t4_ok[3..4],
            &q4[3..4],
            &geom_bu[3..4],
            3,
            4
        )
        .is_ok());
    assert!(matches!(
        pbl_acc.feed_chunk(
            &u4[2..3],
            &v4[2..3],
            &t4_ok[2..3],
            &q4[2..3],
            &geom_bu[2..3],
            2,
            3
        ),
        Err(FullposError::InvalidArgument(_))
    ));
    // Re-feeding valid level 2 after Err still succeeds because state wasn't mutated on Err
    let valid_g2 = [2500.0 * g];
    assert!(pbl_acc
        .feed_chunk(
            &u4[2..3],
            &v4[2..3],
            &t4_ok[2..3],
            &q4[2..3],
            &valid_g2,
            2,
            3
        )
        .is_ok());

    // Zero false positives on constant/isothermal and NaN columns
    let const_g = [500.0 * g; 4];
    let const_p = [85_000.0; 4];
    assert!(
        diagnose_pbl_height_batch(&u4, &v4, &t4_ok, &q4, &const_g, 4, 1, None, None, None).is_ok()
    );
    assert!(diagnose_inversion_strength_batch(
        &t4_ok, &q4, &const_p, &const_g, 4, 1, None, None, None, None
    )
    .is_ok());
    assert!(diagnose_refractivity_ducting_batch(
        &t4_ok, &q4, &const_p, &const_g, 4, 1, false, None
    )
    .is_ok());
}

#[test]
fn inversion_nonpositive_surface_p_poisons_only_affected_column() {
    let g = DefaultThermo.g();
    let nlev = 5;
    let ncol = 2;
    let z = [
        3050.0, 3100.0, 1500.0, 1500.0, 1100.0, 1100.0, 600.0, 600.0, 10.0, 10.0,
    ];
    let t = [
        281.0, 273.0, 286.0, 284.0, 289.0, 287.0, 283.0, 291.0, 288.0, 298.0,
    ];
    let q = [
        0.002, 0.002, 0.003, 0.004, 0.004, 0.006, 0.007, 0.010, 0.008, 0.014,
    ];
    let mut geom = vec![0.0; nlev * ncol];
    for k in 0..nlev {
        for j in 0..ncol {
            geom[k * ncol + j] = z[k * ncol + j] * g;
        }
    }
    let p_healthy = [
        70_000.0, 70_000.0, 85_000.0, 85_000.0, 89_000.0, 89_000.0, 94_000.0, 94_000.0, 101_325.0,
        101_000.0,
    ];
    let ref_out = diagnose_inversion_strength_batch(
        &t, &q, &p_healthy, &geom, nlev, ncol, None, None, None, None,
    )
    .unwrap();

    // Column 0 has bottom-level p = 0.0 (and also test negative p = -100.0) while column 1 is healthy
    for bad_p in [0.0_f64, -100.0_f64] {
        let mut p = p_healthy;
        p[(nlev - 1) * ncol] = bad_p;

        let mut acc =
            StreamingInversionAccumulator::<f64>::new(nlev, ncol, None, None, None, None, None)
                .unwrap();
        for _run in 0..2 {
            acc.feed_chunk(&t[6..10], &q[6..10], &p[6..10], &geom[6..10], 3, 5)
                .unwrap();
            acc.feed_chunk(&t[0..6], &q[0..6], &p[0..6], &geom[0..6], 0, 3)
                .unwrap();
            let out = acc.finalize().unwrap();

            assert!(out.eis[0].is_nan());
            assert!(out.lts[0].is_nan());
            assert!(out.lcl_m[0].is_nan());
            assert!(out.gamma_m_850[0].is_nan());
            assert!(!out.is_stratocumulus[0]);
            assert!(out.inversion_base_m[0].is_nan());
            assert!(out.inversion_top_m[0].is_nan());
            assert!(out.inversion_strength_k[0].is_nan());

            assert!(out.eis[1].is_finite());
            assert_eq!(out.eis[1].to_bits(), ref_out.eis[1].to_bits());
            assert_eq!(out.lts[1].to_bits(), ref_out.lts[1].to_bits());
            assert_eq!(
                out.inversion_strength_k[1].to_bits(),
                ref_out.inversion_strength_k[1].to_bits()
            );

            acc.reset();
        }
    }
}

#[test]
fn ducting_nonpositive_pressure_poisons_only_affected_column() {
    let g = DefaultThermo.g();
    let nlev = 5;
    let ncol = 2;
    let z = [2000.0, 1400.0, 1000.0, 600.0, 50.0];
    let p_healthy = [
        80_000.0, 80_000.0, 86_000.0, 86_000.0, 90_000.0, 90_000.0, 94_500.0, 94_500.0, 100_500.0,
        100_500.0,
    ];
    let t = [
        276.0, 276.0, 281.0, 281.0, 287.0, 287.0, 285.0, 285.0, 289.0, 289.0,
    ];
    let q = [
        0.002, 0.002, 0.0025, 0.0025, 0.002, 0.002, 0.015, 0.015, 0.010, 0.010,
    ];
    let mut geom = vec![0.0; nlev * ncol];
    for k in 0..nlev {
        for j in 0..ncol {
            geom[k * ncol + j] = z[k] * g;
        }
    }

    let ref_out =
        diagnose_refractivity_ducting_batch(&t, &q, &p_healthy, &geom, nlev, ncol, false, None)
            .unwrap();
    assert!(ref_out.duct_base_height[1] > 0.0);

    for bad_p in [0.0_f64, -500.0_f64] {
        let mut p = p_healthy;
        p[(nlev - 1) * ncol] = bad_p;

        let mut acc = StreamingDuctingAccumulator::<f64>::new(nlev, ncol, None, None).unwrap();
        for _run in 0..2 {
            acc.feed_chunk(&t[6..10], &q[6..10], &p[6..10], &geom[6..10], 3, 5)
                .unwrap();
            acc.feed_chunk(&t[0..6], &q[0..6], &p[0..6], &geom[0..6], 0, 3)
                .unwrap();
            let out = acc.finalize().unwrap();

            assert!(out.dndz_min[0].is_nan());
            assert!(out.dndz_avg[0].is_nan());
            assert!(out.duct_base_height[0].is_nan());
            assert!(out.trapping_base_height[0].is_nan());
            assert!(out.trapping_top_height[0].is_nan());

            assert_eq!(out.dndz_min[1].to_bits(), ref_out.dndz_min[1].to_bits());
            assert_eq!(out.dndz_avg[1].to_bits(), ref_out.dndz_avg[1].to_bits());
            assert_eq!(
                out.duct_base_height[1].to_bits(),
                ref_out.duct_base_height[1].to_bits()
            );
            assert_eq!(
                out.trapping_base_height[1].to_bits(),
                ref_out.trapping_base_height[1].to_bits()
            );
            assert_eq!(
                out.trapping_top_height[1].to_bits(),
                ref_out.trapping_top_height[1].to_bits()
            );

            acc.reset();
        }
    }
}

#[test]
fn ducting_nonpositive_pressure_above_zmax_matches_nan_and_chunked_streaming() {
    let g = DefaultThermo.g();
    let zmax = DefaultPbl.duct_zmax_m();
    let nlev = 6;
    let ncol = 2;
    // Level 0 is strictly above zmax; levels 1..nlev are below zmax.
    // Column 0 is clear-sky (no trapping layer, so col_done remains false above zmax).
    // Column 1 has a trapping layer that closes below zmax (col_done becomes true before k = 0).
    let z = [zmax + 1000.0, 2000.0, 1400.0, 1000.0, 600.0, 50.0];
    let p_healthy = [
        65_000.0, 65_000.0, 80_000.0, 80_000.0, 86_000.0, 86_000.0, 90_000.0, 90_000.0, 94_500.0,
        94_500.0, 100_500.0, 100_500.0,
    ];
    let t_healthy = [
        268.0, 268.0, 276.0, 276.0, 281.0, 281.0, 284.0, 287.0, 287.0, 285.0, 290.0, 289.0,
    ];
    let q = [
        0.001, 0.001, 0.002, 0.002, 0.003, 0.0025, 0.004, 0.002, 0.005, 0.015, 0.006, 0.010,
    ];
    let mut geom = vec![0.0; nlev * ncol];
    for k in 0..nlev {
        for j in 0..ncol {
            geom[k * ncol + j] = z[k] * g;
        }
    }

    let ref_healthy = diagnose_refractivity_ducting_batch(
        &t_healthy, &q, &p_healthy, &geom, nlev, ncol, false, None,
    )
    .unwrap();
    // Verify column 0 is clear-sky and column 1 has a valid trapping layer.
    assert_eq!(
        ref_healthy.duct_base_height[0],
        DefaultPbl.duct_missing_value()
    );
    assert!(ref_healthy.duct_base_height[1] > 0.0);

    // Reference with t = NaN above zmax on both columns.
    let mut t_nan_top = t_healthy;
    t_nan_top[0] = f64::NAN;
    t_nan_top[1] = f64::NAN;
    let ref_nan_top = diagnose_refractivity_ducting_batch(
        &t_nan_top, &q, &p_healthy, &geom, nlev, ncol, false, None,
    )
    .unwrap();

    for bad_p in [0.0_f64, -100.0_f64] {
        let mut p_bad_top = p_healthy;
        p_bad_top[0] = bad_p;
        p_bad_top[1] = bad_p;

        // Monolithic execution (with refractivity output to verify NaN at invalid top level).
        let mono = diagnose_refractivity_ducting_batch(
            &t_healthy, &q, &p_bad_top, &geom, nlev, ncol, true, None,
        )
        .unwrap();
        let refr = mono.refractivity.as_ref().unwrap();
        assert!(refr[0].is_nan());
        assert!(refr[1].is_nan());
        assert!(refr[ncol..].iter().all(|v| v.is_finite()));

        // Chunked streaming execution across multiple chunk boundaries.
        for chunks in [
            &[(3usize, 6usize), (1, 3), (0, 1)][..],
            &[(4, 6), (2, 4), (0, 2)],
        ] {
            let mut acc = StreamingDuctingAccumulator::<f64>::new(nlev, ncol, None, None).unwrap();
            for &(ks, ke) in chunks {
                let (s, e) = (ks * ncol, ke * ncol);
                acc.feed_chunk(
                    &t_healthy[s..e],
                    &q[s..e],
                    &p_bad_top[s..e],
                    &geom[s..e],
                    ks,
                    ke,
                )
                .unwrap();
            }
            let streamed = acc.finalize().unwrap();

            for j in 0..ncol {
                // Neither clear-sky nor early-exited trapping column should be poisoned.
                assert!(!mono.dndz_min[j].is_nan());
                assert!(!mono.duct_base_height[j].is_nan());

                // Bit-identical across monolithic, chunked streaming, t = NaN above zmax, and healthy.
                for other in [&streamed, &ref_nan_top, &ref_healthy] {
                    assert_eq!(mono.dndz_min[j].to_bits(), other.dndz_min[j].to_bits());
                    assert_eq!(mono.dndz_avg[j].to_bits(), other.dndz_avg[j].to_bits());
                    assert_eq!(
                        mono.duct_base_height[j].to_bits(),
                        other.duct_base_height[j].to_bits()
                    );
                    assert_eq!(
                        mono.trapping_base_height[j].to_bits(),
                        other.trapping_base_height[j].to_bits()
                    );
                    assert_eq!(
                        mono.trapping_top_height[j].to_bits(),
                        other.trapping_top_height[j].to_bits()
                    );
                }
            }
        }
    }
}

#[test]
fn ducting_nonfinite_inputs_and_singularity_poison_only_affected_column() {
    let g = DefaultThermo.g();
    let retv = DefaultThermo.retv();
    let nlev = 5;
    let ncol = 2;
    let z = [2000.0, 1400.0, 1000.0, 600.0, 50.0];
    let p_healthy = [
        80_000.0, 80_000.0, 86_000.0, 86_000.0, 90_000.0, 90_000.0, 94_500.0, 94_500.0, 100_500.0,
        100_500.0,
    ];
    let t_healthy = [
        276.0, 276.0, 281.0, 281.0, 287.0, 287.0, 285.0, 285.0, 289.0, 289.0,
    ];
    let q_healthy = [
        0.002, 0.002, 0.0025, 0.0025, 0.002, 0.002, 0.015, 0.015, 0.010, 0.010,
    ];
    let mut geom_healthy = vec![0.0; nlev * ncol];
    for k in 0..nlev {
        for j in 0..ncol {
            geom_healthy[k * ncol + j] = z[k] * g;
        }
    }

    let ref_out = diagnose_refractivity_ducting_batch(
        &t_healthy,
        &q_healthy,
        &p_healthy,
        &geom_healthy,
        nlev,
        ncol,
        true,
        None,
    )
    .unwrap();
    assert!(ref_out.duct_base_height[1] > 0.0);

    let assert_poisoned_col0 = |out: &DuctingBatch<f64>, ref_b: &DuctingBatch<f64>| {
        assert!(out.dndz_min[0].is_nan());
        assert!(out.dndz_avg[0].is_nan());
        assert!(out.duct_base_height[0].is_nan());
        assert!(out.trapping_base_height[0].is_nan());
        assert!(out.trapping_top_height[0].is_nan());

        assert_eq!(out.dndz_min[1].to_bits(), ref_b.dndz_min[1].to_bits());
        assert_eq!(out.dndz_avg[1].to_bits(), ref_b.dndz_avg[1].to_bits());
        assert_eq!(
            out.duct_base_height[1].to_bits(),
            ref_b.duct_base_height[1].to_bits()
        );
        assert_eq!(
            out.trapping_base_height[1].to_bits(),
            ref_b.trapping_base_height[1].to_bits()
        );
        assert_eq!(
            out.trapping_top_height[1].to_bits(),
            ref_b.trapping_top_height[1].to_bits()
        );
    };

    // Case 1: q = -1.0 / retv singularity, q = +/-Inf, t = +Inf, geom = +Inf, and duplicate height
    // (zk == c.z_old) producing infinite zdndz inside the ducting search layer.
    let target_k = 3usize;
    let target_idx = target_k * ncol;

    let cases: [([f64; 10], [f64; 10], Vec<f64>, bool); 6] = [
        // q = -1.0 / retv hits 1.0 + retv * qk == 0.0 singularity
        {
            let mut q = q_healthy;
            q[target_idx] = -1.0 / retv;
            (t_healthy, q, geom_healthy.clone(), true)
        },
        // q = +Inf with all valid p (CHECK_INVALID_P == false branch)
        {
            let mut q = q_healthy;
            q[target_idx] = f64::INFINITY;
            (t_healthy, q, geom_healthy.clone(), true)
        },
        // q = -Inf with all valid p (CHECK_INVALID_P == false branch)
        {
            let mut q = q_healthy;
            q[target_idx] = f64::NEG_INFINITY;
            (t_healthy, q, geom_healthy.clone(), true)
        },
        // t = +Inf below zmax
        {
            let mut t = t_healthy;
            t[target_idx] = f64::INFINITY;
            (t, q_healthy, geom_healthy.clone(), true)
        },
        // geom = +Inf below zmax
        {
            let mut geom = geom_healthy.clone();
            geom[target_idx] = f64::INFINITY;
            (t_healthy, q_healthy, geom, false)
        },
        // duplicate height layer (zk == c.z_old) with distinct refractivity -> infinite zdndz
        {
            let mut geom = geom_healthy.clone();
            geom[target_idx] = geom[(target_k + 1) * ncol];
            (t_healthy, q_healthy, geom, false)
        },
    ];

    for (t_case, q_case, geom_case, expect_refr_nan) in cases {
        let mono = diagnose_refractivity_ducting_batch(
            &t_case, &q_case, &p_healthy, &geom_case, nlev, ncol, true, None,
        )
        .unwrap();
        assert_poisoned_col0(&mono, &ref_out);
        let refr = mono.refractivity.as_ref().unwrap();
        if expect_refr_nan {
            assert!(refr[target_idx].is_nan());
        } else {
            assert!(refr[target_idx].is_finite());
        }
        assert!(refr[target_idx + 1].is_finite());

        let mut acc = StreamingDuctingAccumulator::<f64>::new(nlev, ncol, None, None).unwrap();
        acc.feed_chunk(
            &t_case[6..10],
            &q_case[6..10],
            &p_healthy[6..10],
            &geom_case[6..10],
            3,
            5,
        )
        .unwrap();
        acc.feed_chunk(
            &t_case[0..6],
            &q_case[0..6],
            &p_healthy[0..6],
            &geom_case[0..6],
            0,
            3,
        )
        .unwrap();
        let streamed = acc.finalize().unwrap();
        assert_poisoned_col0(&streamed, &ref_out);
    }

    // Verify diagnose_refractivity_ducting_batch_with_constants with custom constants at singularity
    let custom_tc = ThermodynamicConstants {
        g: 9.81,
        ..ThermodynamicConstants::default()
    };
    let custom_pc = PblConstants {
        duct_zmax_m: 3000.0,
        ..PblConstants::default()
    };
    let ref_custom = diagnose_refractivity_ducting_batch_with_constants(
        &t_healthy,
        &q_healthy,
        &p_healthy,
        &geom_healthy,
        nlev,
        ncol,
        true,
        Some(&custom_tc),
        Some(&custom_pc),
    )
    .unwrap();
    let mut q_sing = q_healthy;
    q_sing[target_idx] = -1.0 / custom_tc.retv;
    let mono_custom = diagnose_refractivity_ducting_batch_with_constants(
        &t_healthy,
        &q_sing,
        &p_healthy,
        &geom_healthy,
        nlev,
        ncol,
        true,
        Some(&custom_tc),
        Some(&custom_pc),
    )
    .unwrap();
    assert_poisoned_col0(&mono_custom, &ref_custom);
    assert!(mono_custom.refractivity.as_ref().unwrap()[target_idx].is_nan());
}

#[test]
fn ducting_nonfinite_values_above_zmax_preserve_valid_columns() {
    let g = DefaultThermo.g();
    let retv = DefaultThermo.retv();
    let zmax = DefaultPbl.duct_zmax_m();
    let nlev = 6;
    let ncol = 2;
    let z = [zmax + 1000.0, 2000.0, 1400.0, 1000.0, 600.0, 50.0];
    let p = [
        65_000.0, 65_000.0, 80_000.0, 80_000.0, 86_000.0, 86_000.0, 90_000.0, 90_000.0, 94_500.0,
        94_500.0, 100_500.0, 100_500.0,
    ];
    let t_healthy = [
        268.0, 268.0, 276.0, 276.0, 281.0, 281.0, 284.0, 287.0, 287.0, 285.0, 290.0, 289.0,
    ];
    let q_healthy = [
        0.001, 0.001, 0.002, 0.002, 0.003, 0.0025, 0.004, 0.002, 0.005, 0.015, 0.006, 0.010,
    ];
    let mut geom = vec![0.0; nlev * ncol];
    for k in 0..nlev {
        for j in 0..ncol {
            geom[k * ncol + j] = z[k] * g;
        }
    }

    let ref_healthy = diagnose_refractivity_ducting_batch(
        &t_healthy, &q_healthy, &p, &geom, nlev, ncol, false, None,
    )
    .unwrap();

    for (t_case, q_case) in [
        {
            let mut q = q_healthy;
            q[0] = -1.0 / retv;
            q[1] = -1.0 / retv;
            (t_healthy, q)
        },
        {
            let mut q = q_healthy;
            q[0] = f64::INFINITY;
            q[1] = f64::INFINITY;
            (t_healthy, q)
        },
        {
            let mut t = t_healthy;
            t[0] = f64::INFINITY;
            t[1] = f64::INFINITY;
            (t, q_healthy)
        },
    ] {
        let mono = diagnose_refractivity_ducting_batch(
            &t_case, &q_case, &p, &geom, nlev, ncol, true, None,
        )
        .unwrap();
        let refr = mono.refractivity.as_ref().unwrap();
        assert!(refr[0].is_nan());
        assert!(refr[1].is_nan());
        assert!(refr[ncol..].iter().all(|v| v.is_finite()));

        let mut acc = StreamingDuctingAccumulator::<f64>::new(nlev, ncol, None, None).unwrap();
        acc.feed_chunk(
            &t_case[6..12],
            &q_case[6..12],
            &p[6..12],
            &geom[6..12],
            3,
            6,
        )
        .unwrap();
        acc.feed_chunk(&t_case[0..6], &q_case[0..6], &p[0..6], &geom[0..6], 0, 3)
            .unwrap();
        let streamed = acc.finalize().unwrap();

        for j in 0..ncol {
            for out in [&mono, &streamed] {
                assert_eq!(out.dndz_min[j].to_bits(), ref_healthy.dndz_min[j].to_bits());
                assert_eq!(out.dndz_avg[j].to_bits(), ref_healthy.dndz_avg[j].to_bits());
                assert_eq!(
                    out.duct_base_height[j].to_bits(),
                    ref_healthy.duct_base_height[j].to_bits()
                );
                assert_eq!(
                    out.trapping_base_height[j].to_bits(),
                    ref_healthy.trapping_base_height[j].to_bits()
                );
                assert_eq!(
                    out.trapping_top_height[j].to_bits(),
                    ref_healthy.trapping_top_height[j].to_bits()
                );
            }
        }
    }
}

#[test]
fn inversion_nonfinite_temperature_and_geopotential_poison_only_affected_column() {
    let g = DefaultThermo.g();
    let nlev = 5;
    let ncol = 2;
    let z = [
        3050.0, 3100.0, 1500.0, 1500.0, 1100.0, 1100.0, 600.0, 600.0, 10.0, 10.0,
    ];
    let t_healthy = [
        281.0, 273.0, 286.0, 284.0, 289.0, 287.0, 283.0, 291.0, 288.0, 298.0,
    ];
    let q = [
        0.002, 0.002, 0.003, 0.004, 0.004, 0.006, 0.007, 0.010, 0.008, 0.014,
    ];
    let p = [
        70_000.0, 70_000.0, 85_000.0, 85_000.0, 89_000.0, 89_000.0, 94_000.0, 94_000.0, 101_325.0,
        101_000.0,
    ];
    let mut geom_healthy = vec![0.0; nlev * ncol];
    for k in 0..nlev {
        for j in 0..ncol {
            geom_healthy[k * ncol + j] = z[k * ncol + j] * g;
        }
    }

    let ref_out = diagnose_inversion_strength_batch(
        &t_healthy,
        &q,
        &p,
        &geom_healthy,
        nlev,
        ncol,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(ref_out.inversion_strength_k[0] > 0.0);

    let assert_poisoned_col0 =
        |out: &InversionStrengthBatch<f64>, ref_b: &InversionStrengthBatch<f64>| {
            assert!(out.inversion_base_m[0].is_nan());
            assert!(out.inversion_top_m[0].is_nan());
            assert!(out.inversion_strength_k[0].is_nan());

            assert_eq!(out.eis[1].to_bits(), ref_b.eis[1].to_bits());
            assert_eq!(out.lts[1].to_bits(), ref_b.lts[1].to_bits());
            assert_eq!(
                out.inversion_base_m[1].to_bits(),
                ref_b.inversion_base_m[1].to_bits()
            );
            assert_eq!(
                out.inversion_top_m[1].to_bits(),
                ref_b.inversion_top_m[1].to_bits()
            );
            assert_eq!(
                out.inversion_strength_k[1].to_bits(),
                ref_b.inversion_strength_k[1].to_bits()
            );
        };

    // Level 2 (z = 1100 m) is strictly below inv_max_z = 3000 m.
    let target_idx = 2 * ncol;
    let cases: [([f64; 10], Vec<f64>); 4] = [
        {
            let mut t = t_healthy;
            t[target_idx] = f64::INFINITY;
            (t, geom_healthy.clone())
        },
        {
            let mut t = t_healthy;
            t[target_idx] = f64::NEG_INFINITY;
            (t, geom_healthy.clone())
        },
        {
            let mut geom = geom_healthy.clone();
            geom[target_idx] = f64::INFINITY;
            (t_healthy, geom)
        },
        {
            let mut geom = geom_healthy.clone();
            geom[target_idx] = f64::NEG_INFINITY;
            (t_healthy, geom)
        },
    ];

    for (t_case, geom_case) in cases {
        let mono = diagnose_inversion_strength_batch(
            &t_case, &q, &p, &geom_case, nlev, ncol, None, None, None, None,
        )
        .unwrap();
        assert_poisoned_col0(&mono, &ref_out);

        let mut acc =
            StreamingInversionAccumulator::<f64>::new(nlev, ncol, None, None, None, None, None)
                .unwrap();
        acc.feed_chunk(
            &t_case[6..10],
            &q[6..10],
            &p[6..10],
            &geom_case[6..10],
            3,
            5,
        )
        .unwrap();
        acc.feed_chunk(&t_case[0..6], &q[0..6], &p[0..6], &geom_case[0..6], 0, 3)
            .unwrap();
        let streamed = acc.finalize().unwrap();
        assert_poisoned_col0(&streamed, &ref_out);
    }

    // Verify diagnose_inversion_strength_batch_with_constants with custom constants
    let custom_pc = PblConstants {
        inversion_search_max_z_m: 2500.0,
        ..PblConstants::default()
    };
    let ref_custom = diagnose_inversion_strength_batch_with_constants(
        &t_healthy,
        &q,
        &p,
        &geom_healthy,
        nlev,
        ncol,
        None,
        None,
        None,
        None,
        None,
        Some(&custom_pc),
    )
    .unwrap();
    let mut t_inf = t_healthy;
    t_inf[target_idx] = f64::INFINITY;
    let mono_custom = diagnose_inversion_strength_batch_with_constants(
        &t_inf,
        &q,
        &p,
        &geom_healthy,
        nlev,
        ncol,
        None,
        None,
        None,
        None,
        None,
        Some(&custom_pc),
    )
    .unwrap();
    assert_poisoned_col0(&mono_custom, &ref_custom);
}

#[test]
fn inversion_nonfinite_values_above_max_z_preserve_lower_inversion() {
    let g = DefaultThermo.g();
    let inv_max_z = DefaultPbl.inversion_search_max_z_m();
    let nlev = 6;
    let ncol = 1;
    // Levels 0 and 1 are strictly above inv_max_z; levels 2..5 contain a valid inversion.
    let z = [
        inv_max_z + 1500.0,
        inv_max_z + 500.0,
        1500.0,
        1100.0,
        600.0,
        10.0,
    ];
    let t_healthy = [270.0, 275.0, 286.0, 289.0, 283.0, 288.0];
    let q = [0.001, 0.002, 0.003, 0.004, 0.007, 0.008];
    let p = [55_000.0, 70_000.0, 85_000.0, 89_000.0, 94_000.0, 101_325.0];
    let geom_healthy: Vec<f64> = z.iter().map(|&zi| zi * g).collect();

    let ref_out = diagnose_inversion_strength_batch(
        &t_healthy,
        &q,
        &p,
        &geom_healthy,
        nlev,
        ncol,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(ref_out.inversion_strength_k[0] > 0.0);

    for (t_case, geom_case) in [
        {
            let mut t = t_healthy;
            t[0] = f64::INFINITY;
            (t, geom_healthy.clone())
        },
        {
            let mut geom = geom_healthy.clone();
            geom[0] = f64::INFINITY;
            (t_healthy, geom)
        },
    ] {
        let mono = diagnose_inversion_strength_batch(
            &t_case, &q, &p, &geom_case, nlev, ncol, None, None, None, None,
        )
        .unwrap();

        let mut acc =
            StreamingInversionAccumulator::<f64>::new(nlev, ncol, None, None, None, None, None)
                .unwrap();
        acc.feed_chunk(&t_case[3..6], &q[3..6], &p[3..6], &geom_case[3..6], 3, 6)
            .unwrap();
        acc.feed_chunk(&t_case[0..3], &q[0..3], &p[0..3], &geom_case[0..3], 0, 3)
            .unwrap();
        let streamed = acc.finalize().unwrap();

        for out in [&mono, &streamed] {
            assert_eq!(
                out.inversion_base_m[0].to_bits(),
                ref_out.inversion_base_m[0].to_bits()
            );
            assert_eq!(
                out.inversion_top_m[0].to_bits(),
                ref_out.inversion_top_m[0].to_bits()
            );
            assert_eq!(
                out.inversion_strength_k[0].to_bits(),
                ref_out.inversion_strength_k[0].to_bits()
            );
        }
    }
}

#[test]
fn streaming_inversion_set_lcl_lifecycle_guards() {
    let g = DefaultThermo.g();
    let nlev = 4;
    let ncol = 1;
    let t = [275.0_f64, 281.0, 286.0, 290.0];
    let q = [0.002_f64, 0.004, 0.007, 0.010];
    let p = [70_000.0_f64, 85_000.0, 95_000.0, 100_000.0];
    let geom = [3000.0 * g, 1500.0 * g, 500.0 * g, 50.0 * g];
    let lcl_init = [800.0_f64];
    let lcl_other = [400.0_f64];

    let mut inv =
        StreamingInversionAccumulator::<f64>::new(nlev, ncol, None, None, None, None, None)
            .unwrap();
    assert!(inv.set_lcl(&lcl_init).is_ok());

    inv.feed_chunk(&t[2..4], &q[2..4], &p[2..4], &geom[2..4], 2, 4)
        .unwrap();
    assert!(matches!(
        inv.set_lcl(&lcl_other),
        Err(FullposError::InvalidArgument(_))
    ));

    inv.feed_chunk(&t[0..2], &q[0..2], &p[0..2], &geom[0..2], 0, 2)
        .unwrap();
    let res = inv.finalize_with_consume(true).unwrap();
    assert!((res.lcl_m[0] - lcl_init[0]).abs() < 1e-12);

    assert!(matches!(
        inv.set_lcl(&lcl_other),
        Err(FullposError::NumericalError(_))
    ));

    inv.reset();
    assert!(inv.set_lcl(&lcl_other).is_ok());
    inv.feed_chunk(&t, &q, &p, &geom, 0, nlev).unwrap();
    let res_after_reset = inv.finalize_with_consume(true).unwrap();
    assert!((res_after_reset.lcl_m[0] - lcl_other[0]).abs() < 1e-12);
}

#[test]
fn streaming_pbl_and_ducting_lifecycle_guards() {
    let g = DefaultThermo.g();
    let nlev = 4;
    let ncol = 1;

    // StreamingPblHeightAccumulator::set_surface_fluxes rejects midstream & post-consume calls
    let u = [10.0, 8.0, 6.0, 4.0];
    let v = [0.0; 4];
    let t = [278.0, 282.0, 286.0, 290.0];
    let q = [0.004, 0.006, 0.008, 0.010];
    let geom = [3000.0 * g, 1500.0 * g, 500.0 * g, 50.0 * g];
    let khfl = [-0.15_f64];
    let kqfl = [-5.0e-5_f64];

    let mut pbl = StreamingPblHeightAccumulator::<f64>::new(nlev, ncol, None, None).unwrap();
    assert!(pbl.set_surface_fluxes(&khfl, &kqfl).is_ok());
    pbl.feed_chunk(&u[3..4], &v[3..4], &t[3..4], &q[3..4], &geom[3..4], 3, 4)
        .unwrap();
    assert!(matches!(
        pbl.set_surface_fluxes(&khfl, &kqfl),
        Err(FullposError::InvalidArgument(_))
    ));
    pbl.feed_chunk(&u[0..3], &v[0..3], &t[0..3], &q[0..3], &geom[0..3], 0, 3)
        .unwrap();
    let res = pbl.finalize_with_consume(true).unwrap();
    let w_star = res.w_star.unwrap();
    assert!(w_star[0] > 0.0);
    assert!(matches!(
        pbl.set_surface_fluxes(&khfl, &kqfl),
        Err(FullposError::NumericalError(_))
    ));
    pbl.reset();
    assert!(pbl.set_surface_fluxes(&khfl, &kqfl).is_ok());

    // StreamingDuctingAccumulator::finalize rejects empty/partial ingestion unless all_done()
    let d_t = [265.0, 282.0, 286.0, 280.0];
    let d_q = [0.001, 0.001, 0.002, 0.018];
    let d_p = [75_000.0, 90_000.0, 95_000.0, 100_000.0];
    let d_g = [2500.0 * g, 1000.0 * g, 500.0 * g, 50.0 * g];

    let mut duct = StreamingDuctingAccumulator::<f64>::new(nlev, ncol, None, None).unwrap();
    assert!(matches!(
        duct.finalize(),
        Err(FullposError::InvalidArgument(_))
    ));
    let done_partial = duct
        .feed_chunk(&d_t[2..4], &d_q[2..4], &d_p[2..4], &d_g[2..4], 2, 4)
        .unwrap();
    assert!(!done_partial);
    assert!(matches!(
        duct.finalize(),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        duct.finalize_with_consume(true),
        Err(FullposError::InvalidArgument(_))
    ));
    // Feeding remaining levels completes column and produces valid non-inverted trapping heights
    duct.feed_chunk(&d_t[0..2], &d_q[0..2], &d_p[0..2], &d_g[0..2], 0, 2)
        .unwrap();
    let duct_full = duct.finalize_with_consume(true).unwrap();
    assert!(duct_full.trapping_base_height[0] <= duct_full.trapping_top_height[0]);
    assert!(matches!(
        duct.finalize(),
        Err(FullposError::NumericalError(_))
    ));

    // Early-exit ducting (all_done() == true before k == 0) is still allowed to finalize
    let mut duct_early = StreamingDuctingAccumulator::<f64>::new(nlev, ncol, None, None).unwrap();
    let done_early = duct_early
        .feed_chunk(&d_t[1..4], &d_q[1..4], &d_p[1..4], &d_g[1..4], 1, 4)
        .unwrap();
    assert!(done_early);
    let early_out = duct_early.finalize().unwrap();
    assert!(early_out.trapping_base_height[0] <= early_out.trapping_top_height[0]);
}

#[test]
fn pbl_height_nonfinite_inputs_poison_only_affected_column() {
    let g = DefaultThermo.g();
    let retv = DefaultThermo.retv();
    let nlev = 5;
    let ncol = 2;
    let u_base = [5.0; 10];
    let v_base = [2.0; 10];
    let t_base = [
        260.0, 260.0, 270.0, 270.0, 285.0, 285.0, 290.0, 290.0, 292.0, 292.0,
    ];
    let q_base = [
        1e-3, 1e-3, 2e-3, 2e-3, 5e-3, 5e-3, 1.2e-2, 1.2e-2, 1.5e-2, 1.5e-2,
    ];
    let z = [6500.0, 4000.0, 1500.0, 500.0, 50.0];
    let mut geom_base = vec![0.0; nlev * ncol];
    for k in 0..nlev {
        for j in 0..ncol {
            geom_base[k * ncol + j] = z[k] * g;
        }
    }
    let khfl = [-0.15_f64, -0.15];
    let kqfl = [-5.0e-5_f64, -5.0e-5];

    let ref_out = diagnose_pbl_height_batch(
        &u_base,
        &v_base,
        &t_base,
        &q_base,
        &geom_base,
        nlev,
        ncol,
        Some(&khfl),
        Some(&kqfl),
        None,
    )
    .unwrap();
    assert!(ref_out.blh[0].is_finite() && ref_out.blh[0] > 0.0);
    assert!(ref_out.w_star.as_ref().unwrap()[0].is_finite());

    let assert_poisoned_col0 = |out: &PblHeightBatch<f64>| {
        assert!(out.blh[0].is_nan(), "expected NaN blh, got {}", out.blh[0]);
        assert_eq!(out.blh[1].to_bits(), ref_out.blh[1].to_bits());
        let ws = out.w_star.as_ref().unwrap();
        let ref_ws = ref_out.w_star.as_ref().unwrap();
        assert!(ws[0].is_nan(), "expected NaN w_star, got {}", ws[0]);
        assert_eq!(ws[1].to_bits(), ref_ws[1].to_bits());
    };

    let sfc_idx = (nlev - 1) * ncol;
    let upper_idx = (nlev - 2) * ncol;
    let cases: [([f64; 10], [f64; 10], [f64; 10], [f64; 10], Vec<f64>); 11] = [
        // Surface +Inf / -Inf temperature, humidity, geopotential, and NaN
        {
            let mut t = t_base;
            t[sfc_idx] = f64::INFINITY;
            (u_base, v_base, t, q_base, geom_base.clone())
        },
        {
            let mut t = t_base;
            t[sfc_idx] = f64::NEG_INFINITY;
            (u_base, v_base, t, q_base, geom_base.clone())
        },
        {
            let mut q = q_base;
            q[sfc_idx] = f64::INFINITY;
            (u_base, v_base, t_base, q, geom_base.clone())
        },
        {
            let mut geom = geom_base.clone();
            geom[sfc_idx] = f64::INFINITY;
            (u_base, v_base, t_base, q_base, geom)
        },
        // Upper-level +/-Inf wind, temperature, humidity, virtual-temp singularity, geopotential
        {
            let mut u = u_base;
            u[upper_idx] = f64::INFINITY;
            (u, v_base, t_base, q_base, geom_base.clone())
        },
        {
            let mut u = u_base;
            u[upper_idx] = f64::NEG_INFINITY;
            (u, v_base, t_base, q_base, geom_base.clone())
        },
        {
            let mut v = v_base;
            v[upper_idx] = f64::INFINITY;
            (u_base, v, t_base, q_base, geom_base.clone())
        },
        {
            let mut t = t_base;
            t[upper_idx] = f64::INFINITY;
            (u_base, v_base, t, q_base, geom_base.clone())
        },
        {
            let mut q = q_base;
            q[upper_idx] = f64::INFINITY;
            (u_base, v_base, t_base, q, geom_base.clone())
        },
        {
            let mut q = q_base;
            q[upper_idx] = -1.0 / retv;
            (u_base, v_base, t_base, q, geom_base.clone())
        },
        {
            let mut geom = geom_base.clone();
            geom[upper_idx] = f64::INFINITY;
            (u_base, v_base, t_base, q_base, geom)
        },
    ];

    for (u_c, v_c, t_c, q_c, g_c) in cases {
        let mono = diagnose_pbl_height_batch(
            &u_c,
            &v_c,
            &t_c,
            &q_c,
            &g_c,
            nlev,
            ncol,
            Some(&khfl),
            Some(&kqfl),
            None,
        )
        .unwrap();
        assert_poisoned_col0(&mono);

        // Single-level chunks (chunk_levels == 1) and uneven splits match monolithic
        for splits in [
            vec![(4, 5), (3, 4), (2, 3), (1, 2), (0, 1)],
            vec![(3, 5), (0, 3)],
        ] {
            let mut acc = StreamingPblHeightAccumulator::<f64>::new(nlev, ncol, None, None)
                .unwrap()
                .with_surface_fluxes(&khfl, &kqfl)
                .unwrap();
            for (ks, ke) in splits {
                acc.feed_chunk(
                    &u_c[ks * ncol..ke * ncol],
                    &v_c[ks * ncol..ke * ncol],
                    &t_c[ks * ncol..ke * ncol],
                    &q_c[ks * ncol..ke * ncol],
                    &g_c[ks * ncol..ke * ncol],
                    ks,
                    ke,
                )
                .unwrap();
            }
            let streamed = acc.finalize().unwrap();
            assert_poisoned_col0(&streamed);
        }
    }

    // Non-finite wind strictly above the Ri > Ri_crit crossing does not poison resolved BLH
    let mut u_above = u_base;
    u_above[0] = f64::INFINITY;
    let out_above = diagnose_pbl_height_batch(
        &u_above,
        &v_base,
        &t_base,
        &q_base,
        &geom_base,
        nlev,
        ncol,
        Some(&khfl),
        Some(&kqfl),
        None,
    )
    .unwrap();
    assert_eq!(out_above.blh[0].to_bits(), ref_out.blh[0].to_bits());
    assert_eq!(
        out_above.w_star.as_ref().unwrap()[0].to_bits(),
        ref_out.w_star.as_ref().unwrap()[0].to_bits()
    );
}

#[test]
fn inversion_consecutive_nonfinite_heights_above_max_z_preserve_lower_inversion() {
    let g = DefaultThermo.g();
    let nlev = 5;
    let ncol = 1;
    let p = [25_000.0, 35_000.0, 47_000.0, 90_000.0, 100_000.0];
    let t = [230.0, 245.0, 260.0, 295.0, 290.0];
    let q = [1e-5, 1e-4, 5e-4, 8e-3, 1e-2];
    let z_ref = [10_000.0, 8_000.0, 6_000.0, 1_000.0, 100.0];
    let g_ref: Vec<f64> = z_ref.iter().map(|&zi| zi * g).collect();

    let ref_out =
        diagnose_inversion_strength_batch(&t, &q, &p, &g_ref, nlev, ncol, None, None, None, None)
            .unwrap();
    assert!((ref_out.inversion_strength_k[0] - 5.0).abs() < 1e-12);

    // Consecutive NaN / +Inf heights strictly above inv_max_z preserve the 5 K lower inversion
    for z_top in [
        [f64::NAN, 8_000.0, 6_000.0, 1_000.0, 100.0],
        [f64::NAN, f64::NAN, 6_000.0, 1_000.0, 100.0],
        [f64::INFINITY, f64::INFINITY, 6_000.0, 1_000.0, 100.0],
        [f64::NAN, f64::INFINITY, 6_000.0, 1_000.0, 100.0],
    ] {
        let g_case: Vec<f64> = z_top.iter().map(|&zi| zi * g).collect();
        let mono = diagnose_inversion_strength_batch(
            &t, &q, &p, &g_case, nlev, ncol, None, None, None, None,
        )
        .unwrap();
        assert_eq!(
            mono.inversion_strength_k[0].to_bits(),
            ref_out.inversion_strength_k[0].to_bits()
        );
        assert_eq!(
            mono.inversion_base_m[0].to_bits(),
            ref_out.inversion_base_m[0].to_bits()
        );
        assert_eq!(
            mono.inversion_top_m[0].to_bits(),
            ref_out.inversion_top_m[0].to_bits()
        );

        for splits in [
            vec![(4, 5), (3, 4), (2, 3), (1, 2), (0, 1)],
            vec![(3, 5), (0, 3)],
        ] {
            let mut acc =
                StreamingInversionAccumulator::<f64>::new(nlev, ncol, None, None, None, None, None)
                    .unwrap();
            for (ks, ke) in splits {
                acc.feed_chunk(&t[ks..ke], &q[ks..ke], &p[ks..ke], &g_case[ks..ke], ks, ke)
                    .unwrap();
            }
            let streamed = acc.finalize().unwrap();
            assert_eq!(
                streamed.inversion_strength_k[0].to_bits(),
                ref_out.inversion_strength_k[0].to_bits()
            );
            assert_eq!(
                streamed.inversion_base_m[0].to_bits(),
                ref_out.inversion_base_m[0].to_bits()
            );
            assert_eq!(
                streamed.inversion_top_m[0].to_bits(),
                ref_out.inversion_top_m[0].to_bits()
            );
        }
    }

    // -Inf height even above a finite level > inv_max_z still poisons the inversion
    for z_neg_inf in [
        [f64::NEG_INFINITY, 8_000.0, 6_000.0, 1_000.0, 100.0],
        [f64::NEG_INFINITY, f64::NAN, 6_000.0, 1_000.0, 100.0],
    ] {
        let g_case: Vec<f64> = z_neg_inf.iter().map(|&zi| zi * g).collect();
        let mono = diagnose_inversion_strength_batch(
            &t, &q, &p, &g_case, nlev, ncol, None, None, None, None,
        )
        .unwrap();
        assert!(mono.inversion_strength_k[0].is_nan());
        assert!(mono.inversion_base_m[0].is_nan());
        assert!(mono.inversion_top_m[0].is_nan());
    }

    // reset() clears above_max_z so a subsequent corrupted column is properly poisoned
    let mut acc =
        StreamingInversionAccumulator::<f64>::new(nlev, ncol, None, None, None, None, None)
            .unwrap();
    let g_two_nan: Vec<f64> = [f64::NAN, f64::NAN, 6_000.0, 1_000.0, 100.0]
        .iter()
        .map(|&zi| zi * g)
        .collect();
    acc.feed_chunk(&t, &q, &p, &g_two_nan, 0, nlev).unwrap();
    assert!((acc.finalize().unwrap().inversion_strength_k[0] - 5.0).abs() < 1e-12);
    acc.reset();
    let g_below_nan: Vec<f64> = [10_000.0, 8_000.0, f64::NAN, 1_000.0, 100.0]
        .iter()
        .map(|&zi| zi * g)
        .collect();
    acc.feed_chunk(&t, &q, &p, &g_below_nan, 0, nlev).unwrap();
    assert!(acc.finalize().unwrap().inversion_strength_k[0].is_nan());
}

#[test]
fn cat_ellrod_f3d_vanishing_theta_gradient_with_infinite_wind_derivative_returns_nan() {
    let g = DefaultThermo.g();
    let rkappa = DefaultThermo.rkappa();
    let p_ref = DefaultPbl.eis_p_ref_pa();
    let nlev = 3;
    let ncol = 2;
    let p = [
        50_000.0_f64,
        50_000.0,
        70_000.0,
        70_000.0,
        90_000.0,
        90_000.0,
    ];
    // Constant potential temperature (theta = 300 K) so d(theta)/dz == 0 and dT/dx == dT/dy == 0
    let t: Vec<f64> = p
        .iter()
        .map(|&pk| 300.0_f64 * (pk / p_ref).powf(rkappa))
        .collect();
    let geom = [
        5500.0 * g,
        5500.0 * g,
        3000.0 * g,
        3000.0 * g,
        1000.0 * g,
        1000.0 * g,
    ];
    let u = [20.0, 20.0, 15.0, 15.0, 10.0, 10.0];
    let v = [5.0; 6];
    let mut dudx = [1e-5; 6];
    dudx[2] = f64::INFINITY; // col 0 at middle level
    let dvdx = [0.0; 6];
    let vor = [1e-5; 6];
    let div = [0.0; 6];
    let dtdx = [0.0; 6];
    let dtdy = [0.0; 6];

    let out = diagnose_cat_ellrod_batch_with_constants(
        &u,
        &v,
        &t,
        &p,
        &geom,
        &dudx,
        &dvdx,
        &vor,
        &div,
        nlev,
        ncol,
        0,
        None,
        Some(&dtdx),
        Some(&dtdy),
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    let f3d = out.f3d.as_ref().unwrap();
    let mwt = out.edr_mwt.as_ref().unwrap();
    assert!(
        f3d[2].is_nan(),
        "expected NaN f3d on +Inf dudx, got {}",
        f3d[2]
    );
    assert!(
        mwt[2].is_nan(),
        "expected NaN mwt on +Inf dudx, got {}",
        mwt[2]
    );
    assert_eq!(f3d[3], 0.0);
    assert_eq!(mwt[3], 0.0);
}

#[test]
fn streaming_pbl_inversion_ducting_finalize_completeness_contract() {
    let g = DefaultThermo.g();
    let nlev = 4;
    let ncol = 1;

    // 1. StreamingPblHeightAccumulator: 0-chunk (incl. ncol==0), partial, full, early-exit, post-consume
    let u = [5.0, 5.0, 5.0, 5.0];
    let v = [0.0, 0.0, 0.0, 0.0];
    // Strongly stable jump between k=2 and k=1 -> early exit once k=1 is ingested.
    let t = [310.0, 305.0, 290.0, 290.0];
    let q = [0.005, 0.005, 0.005, 0.005];
    let geom = [3000.0 * g, 1500.0 * g, 500.0 * g, 50.0 * g];

    let ref_pbl = diagnose_pbl_height_batch_with_constants(
        &u, &v, &t, &q, &geom, nlev, ncol, None, None, None, None,
    )
    .unwrap();

    let mut pbl_empty = StreamingPblHeightAccumulator::<f64>::new(nlev, 0, None, None).unwrap();
    assert!(matches!(
        pbl_empty.finalize(),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        pbl_empty.finalize_with_consume(true),
        Err(FullposError::InvalidArgument(_))
    ));

    let mut pbl = StreamingPblHeightAccumulator::<f64>::new(nlev, ncol, None, None).unwrap();
    let err0 = pbl.finalize().unwrap_err();
    assert!(matches!(err0, FullposError::InvalidArgument(_)));
    assert!(err0.to_string().contains("StreamingPblHeightAccumulator"));
    assert!(matches!(
        pbl.finalize_with_consume(true),
        Err(FullposError::InvalidArgument(_))
    ));

    // Partial chunk [3, 4) does not complete column -> rejected and remains usable
    let done_partial = pbl
        .feed_chunk(&u[3..4], &v[3..4], &t[3..4], &q[3..4], &geom[3..4], 3, 4)
        .unwrap();
    assert!(!done_partial);
    assert!(matches!(
        pbl.finalize(),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        pbl.finalize_with_consume(true),
        Err(FullposError::InvalidArgument(_))
    ));

    // Feed remaining chunks to full ingestion
    pbl.feed_chunk(&u[0..3], &v[0..3], &t[0..3], &q[0..3], &geom[0..3], 0, 3)
        .unwrap();
    let out_full = pbl.finalize_with_consume(true).unwrap();
    assert!((out_full.blh[0] - ref_pbl.blh[0]).abs() <= 1e-12);
    assert!(matches!(
        pbl.finalize(),
        Err(FullposError::NumericalError(_))
    ));
    assert!(matches!(
        pbl.finalize_with_consume(true),
        Err(FullposError::NumericalError(_))
    ));

    // Valid early-exit before k=0
    let mut pbl_early = StreamingPblHeightAccumulator::<f64>::new(nlev, ncol, None, None).unwrap();
    let done_early = pbl_early
        .feed_chunk(&u[1..4], &v[1..4], &t[1..4], &q[1..4], &geom[1..4], 1, 4)
        .unwrap();
    assert!(done_early);
    let out_early = pbl_early.finalize().unwrap();
    assert!((out_early.blh[0] - ref_pbl.blh[0]).abs() <= 1e-12);
    let out_early_c = pbl_early.finalize_with_consume(true).unwrap();
    assert!((out_early_c.blh[0] - ref_pbl.blh[0]).abs() <= 1e-12);
    assert!(matches!(
        pbl_early.finalize(),
        Err(FullposError::NumericalError(_))
    ));

    // 2. StreamingInversionAccumulator: requires full ingestion (no early exit)
    let p_inv = [50_000.0, 70_000.0, 85_000.0, 100_000.0];
    let t_inv = [260.0, 278.0, 286.0, 290.0];
    let q_inv = [0.001, 0.003, 0.007, 0.012];
    let g_inv = [5500.0 * g, 3000.0 * g, 1500.0 * g, 100.0 * g];
    let ref_inv = diagnose_inversion_strength_batch_with_constants(
        &t_inv, &q_inv, &p_inv, &g_inv, nlev, ncol, None, None, None, None, None, None,
    )
    .unwrap();

    let inv_empty =
        StreamingInversionAccumulator::<f64>::new(nlev, 0, None, None, None, None, None).unwrap();
    assert!(matches!(
        inv_empty.finalize(),
        Err(FullposError::InvalidArgument(_))
    ));

    let mut inv =
        StreamingInversionAccumulator::<f64>::new(nlev, ncol, None, None, None, None, None)
            .unwrap();
    assert!(matches!(
        inv.finalize(),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        inv.finalize_with_consume(true),
        Err(FullposError::InvalidArgument(_))
    ));
    inv.feed_chunk(&t_inv[2..4], &q_inv[2..4], &p_inv[2..4], &g_inv[2..4], 2, 4)
        .unwrap();
    assert!(matches!(
        inv.finalize(),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        inv.finalize_with_consume(true),
        Err(FullposError::InvalidArgument(_))
    ));
    inv.feed_chunk(&t_inv[0..2], &q_inv[0..2], &p_inv[0..2], &g_inv[0..2], 0, 2)
        .unwrap();
    let inv_out = inv.finalize_with_consume(true).unwrap();
    assert!((inv_out.eis[0] - ref_inv.eis[0]).abs() <= 1e-12);
    assert!(matches!(
        inv.finalize(),
        Err(FullposError::NumericalError(_))
    ));

    // 3. StreamingDuctingAccumulator: zero-chunk with ncol==0 must also be rejected
    let mut duct_empty = StreamingDuctingAccumulator::<f64>::new(nlev, 0, None, None).unwrap();
    assert!(matches!(
        duct_empty.finalize(),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        duct_empty.finalize_with_consume(true),
        Err(FullposError::InvalidArgument(_))
    ));
}
