//! Integration tests for validated `ThermodynamicConstants` across `fullpos-vertical`.

use fullpos_core::constants::{RCPD, RCPV, RCW, RD, RETV, RG, RKAPPA, RLVTT, RPSUR, RTT, RV};
use fullpos_vertical::{
    apache_pressure_interpolate, apache_pressure_interpolate_with_constants, column_integral,
    column_integral_with_constants, column_pressure_ppt, column_pressure_ppt_with_constants,
    ctvtot_point, ctvtot_point_with_constants, diagnose_column_energy,
    diagnose_column_energy_with_constants, diagnose_freezing_level_pressure,
    diagnose_freezing_level_pressure_with_constants, diagnose_ivt, diagnose_ivt_with_constants,
    diagnose_msl, diagnose_msl_with_constants, diagnose_potential_vorticity,
    diagnose_potential_vorticity_with_constants, diagnose_tcwv, diagnose_tcwv_with_constants,
    diagnose_wind_gust, diagnose_wind_gust_with_constants, folh, folh_with_constants, gpept_point,
    gpept_point_with_constants, gpiet_point, gpiet_point_with_constants, gprcp_kappa,
    gprcp_kappa_with_constants, gprh, gprh_with_constants, ocean::StridedLayout, ppsta_full,
    ppsta_full_with_constants, ppthpw_point, ppthpw_point_with_constants, pressure_ppgeop,
    pressure_ppgeop_with_constants, temperature_pressures, temperature_pressures_with_constants,
    theta_pressures, theta_pressures_with_constants, BoundSpec, ColumnIntegralConfig,
    FreezingCrossingMode, SubfreezingMode, ThermodynamicConstants, VerticalCoord,
};

fn ifs_like_ab(nlev: usize) -> (Vec<f64>, Vec<f64>) {
    let mut ak = vec![0.0_f64; nlev + 1];
    let mut bk = vec![0.0_f64; nlev + 1];
    for k in 0..=nlev {
        let eta = (k as f64) / (nlev as f64);
        let b = eta.powi(3);
        ak[k] = 100_000.0 * (eta - b);
        bk[k] = b;
    }
    ak[0] = 0.0;
    bk[0] = 0.0;
    ak[nlev] = 0.0;
    bk[nlev] = 1.0;
    (ak, bk)
}

#[test]
fn test_constants_defaults_validation_and_retv_derivation() {
    let def = ThermodynamicConstants::default();
    assert!(def.is_default());
    assert_eq!(def.rd.to_bits(), RD.to_bits());
    assert_eq!(def.rv.to_bits(), RV.to_bits());
    assert_eq!(def.retv.to_bits(), RETV.to_bits());
    assert_eq!(def.g.to_bits(), RG.to_bits());
    assert_eq!(def.cp_dry.to_bits(), RCPD.to_bits());
    assert_eq!(def.cp_vapor.to_bits(), RCPV.to_bits());
    assert_eq!(def.c_liquid.to_bits(), RCW.to_bits());
    assert_eq!(def.lv.to_bits(), RLVTT.to_bits());
    assert_eq!(def.t_ref.to_bits(), RTT.to_bits());
    assert_eq!(def.standard_surface_pressure.to_bits(), RPSUR.to_bits());
    assert!((def.rkappa() - RKAPPA).abs() < 1e-15);

    let derived = ThermodynamicConstants::from_overrides(
        Some(287.05),
        Some(461.50),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .expect("valid rd/rv with omitted retv");
    assert!(!derived.is_default());
    assert_eq!(derived.retv, 461.50 / 287.05 - 1.0);

    let explicit = ThermodynamicConstants::from_overrides(
        Some(287.05),
        Some(461.50),
        Some(0.61),
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .expect("explicit retv");
    assert_eq!(explicit.retv, 0.61);

    // Every field must reject non-finite or non-positive values.
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(ThermodynamicConstants::from_overrides(
            Some(bad),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None
        )
        .is_err());
        assert!(ThermodynamicConstants::from_overrides(
            None,
            Some(bad),
            Some(0.6),
            None,
            None,
            None,
            None,
            None,
            None
        )
        .is_err());
        assert!(ThermodynamicConstants::from_overrides(
            None,
            None,
            Some(bad),
            None,
            None,
            None,
            None,
            None,
            None
        )
        .is_err());
        assert!(ThermodynamicConstants::from_overrides(
            None,
            None,
            None,
            Some(bad),
            None,
            None,
            None,
            None,
            None
        )
        .is_err());
        assert!(ThermodynamicConstants::from_overrides(
            None,
            None,
            None,
            None,
            Some(bad),
            None,
            None,
            None,
            None
        )
        .is_err());
        assert!(ThermodynamicConstants::from_overrides(
            None,
            None,
            None,
            None,
            None,
            Some(bad),
            None,
            None,
            None
        )
        .is_err());
        assert!(ThermodynamicConstants::from_overrides(
            None,
            None,
            None,
            None,
            None,
            None,
            Some(bad),
            None,
            None
        )
        .is_err());
        assert!(ThermodynamicConstants::from_overrides(
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(bad),
            None
        )
        .is_err());
        assert!(ThermodynamicConstants::from_overrides(
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(bad)
        )
        .is_err());
    }
    // Derived retv <= 0 (when rv <= rd) is also rejected.
    assert!(ThermodynamicConstants::from_overrides(
        Some(400.0),
        Some(300.0),
        None,
        None,
        None,
        None,
        None,
        None,
        None
    )
    .is_err());
}

#[test]
fn test_default_bit_exact_and_custom_response_hydrostatic_and_pp_chain() {
    let def = ThermodynamicConstants::default();
    let custom = ThermodynamicConstants::from_overrides(
        Some(287.0),
        Some(461.5),
        None,
        Some(9.81),
        Some(1005.0),
        Some(1850.0),
        Some(4186.0),
        Some(2.501e6),
        Some(273.15),
    )
    .unwrap();

    let ncol = 2;
    let nlev = 5;
    let (ak, bk) = ifs_like_ab(nlev);
    let ps: Vec<f64> = vec![101325.0, 96000.0];
    let orog: Vec<f64> = vec![0.0, 2500.0];
    let t_f64: Vec<f64> = vec![
        220.0, 240.0, 260.0, 275.0, 290.0, 215.0, 235.0, 255.0, 270.0, 285.0,
    ];
    let q_f64: Vec<f64> = vec![
        1e-5, 5e-4, 2e-3, 6e-3, 1.2e-2, 1e-5, 4e-4, 1.5e-3, 5e-3, 1.0e-2,
    ];
    let t_f32: Vec<f32> = t_f64.iter().map(|&v| v as f32).collect();
    let q_f32: Vec<f32> = q_f64.iter().map(|&v| v as f32).collect();

    // gprcp_kappa (f64 + f32)
    let k0_64 = gprcp_kappa(&q_f64, ncol, nlev).unwrap();
    let kd_64 = gprcp_kappa_with_constants(&q_f64, ncol, nlev, &def).unwrap();
    let kc_64 = gprcp_kappa_with_constants(&q_f64, ncol, nlev, &custom).unwrap();
    for (a, b) in k0_64.iter().zip(kd_64.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert!(k0_64
        .iter()
        .zip(kc_64.iter())
        .all(|(a, b)| (a - b).abs() > 1e-6));

    let k0_32 = gprcp_kappa(&q_f32, ncol, nlev).unwrap();
    let kd_32 = gprcp_kappa_with_constants(&q_f32, ncol, nlev, &def).unwrap();
    let kc_32 = gprcp_kappa_with_constants(&q_f32, ncol, nlev, &custom).unwrap();
    for (a, b) in k0_32.iter().zip(kd_32.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert!(k0_32
        .iter()
        .zip(kc_32.iter())
        .all(|(a, b)| (a - b).abs() > 1e-6));

    // pressure_ppgeop (geopotential and geometric height depend on rd, retv, and g)
    let levels = vec![85000.0, 50000.0];
    let geop0 = pressure_ppgeop(
        &t_f64,
        Some(&q_f64),
        ncol,
        nlev,
        &ak,
        &bk,
        &ps,
        &orog,
        &levels,
        true,
    )
    .unwrap();
    let geopd = pressure_ppgeop_with_constants(
        &t_f64,
        Some(&q_f64),
        ncol,
        nlev,
        &ak,
        &bk,
        &ps,
        &orog,
        &levels,
        true,
        &def,
    )
    .unwrap();
    let geopc = pressure_ppgeop_with_constants(
        &t_f64,
        Some(&q_f64),
        ncol,
        nlev,
        &ak,
        &bk,
        &ps,
        &orog,
        &levels,
        true,
        &custom,
    )
    .unwrap();
    for (a, b) in geop0.iter().zip(geopd.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert!((geop0[0] - geopc[0]).abs() > 0.1);

    // gprh (f64 + f32)
    let p_1d = vec![20000.0, 40000.0, 60000.0, 80000.0, 95000.0];
    let rh0 = gprh(
        &t_f32, &q_f32, &p_1d, ncol, nlev, true, false, true, 0.0, 1.0,
    )
    .unwrap();
    let rhd = gprh_with_constants(
        &t_f32, &q_f32, &p_1d, ncol, nlev, true, false, true, 0.0, 1.0, &def,
    )
    .unwrap();
    let rhc = gprh_with_constants(
        &t_f32, &q_f32, &p_1d, ncol, nlev, true, false, true, 0.0, 1.0, &custom,
    )
    .unwrap();
    for (a, b) in rh0.iter().zip(rhd.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert!(rh0
        .iter()
        .zip(rhc.iter())
        .any(|(a, b)| (a - b).abs() > 1e-5));

    // diagnose_msl
    let ps_t: Vec<f64> = vec![98000.0, 94000.0];
    let orog_t: Vec<f64> = vec![2500.0, 6000.0];
    let t_star: Vec<f64> = vec![282.0, 275.0];
    let msl0 = diagnose_msl(&ps_t, &orog_t, &t_star, None, None, false).unwrap();
    let msld =
        diagnose_msl_with_constants(&ps_t, &orog_t, &t_star, None, None, false, &def).unwrap();
    let mslc =
        diagnose_msl_with_constants(&ps_t, &orog_t, &t_star, None, None, false, &custom).unwrap();
    for (a, b) in msl0.iter().zip(msld.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert!((msl0[1] - mslc[1]).abs() > 0.1);

    // theta_pressures & temperature_pressures
    let th0 = theta_pressures(&t_f64, ncol, nlev, &ak, &bk, &ps, &[300.0, 320.0]).unwrap();
    let thd =
        theta_pressures_with_constants(&t_f64, ncol, nlev, &ak, &bk, &ps, &[300.0, 320.0], &def)
            .unwrap();
    let thc =
        theta_pressures_with_constants(&t_f64, ncol, nlev, &ak, &bk, &ps, &[300.0, 320.0], &custom)
            .unwrap();
    for (a, b) in th0.iter().zip(thd.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert!(th0
        .iter()
        .zip(thc.iter())
        .any(|(a, b)| a.is_finite() && b.is_finite() && (a - b).abs() > 1e-3));

    let tp0 = temperature_pressures(&t_f64, ncol, nlev, &ak, &bk, &ps, &[273.15, 295.0]).unwrap();
    let tpd = temperature_pressures_with_constants(
        &t_f64,
        ncol,
        nlev,
        &ak,
        &bk,
        &ps,
        &[273.15, 295.0],
        &def,
    )
    .unwrap();
    let tpc = temperature_pressures_with_constants(
        &t_f64,
        ncol,
        nlev,
        &ak,
        &bk,
        &ps,
        &[273.15, 295.0],
        &custom,
    )
    .unwrap();
    for (a, b) in tp0.iter().zip(tpd.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert!(tp0
        .iter()
        .zip(tpc.iter())
        .any(|(a, b)| a.is_finite() && b.is_finite() && (a - b).abs() > 1e-4));

    // column_pressure_ppt (depends on rd via standard lapse rate extrapolation)
    let ppt0 = column_pressure_ppt(&t_f64, ncol, nlev, 1, &ak, &bk, &ps, &[105000.0; 2]).unwrap();
    let pptd = column_pressure_ppt_with_constants(
        &t_f64,
        ncol,
        nlev,
        1,
        &ak,
        &bk,
        &ps,
        &[105000.0; 2],
        &def,
    )
    .unwrap();
    let pptc = column_pressure_ppt_with_constants(
        &t_f64,
        ncol,
        nlev,
        1,
        &ak,
        &bk,
        &ps,
        &[105000.0; 2],
        &custom,
    )
    .unwrap();
    for (a, b) in ppt0.iter().zip(pptd.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert!(ppt0
        .iter()
        .zip(pptc.iter())
        .any(|(a, b)| (a - b).abs() > 1e-6));

    // diagnose_potential_vorticity
    let zeros = vec![0.0_f64; ncol * nlev];
    let u = vec![10.0, 12.0, 14.0, 16.0, 18.0, 9.0, 11.0, 13.0, 15.0, 17.0];
    let v = vec![2.0; ncol * nlev];
    let vort = vec![1e-5; ncol * nlev];
    let coriolis = vec![1e-4, 8e-5];
    let pv0 = diagnose_potential_vorticity(
        ncol, nlev, &u, &v, &t_f64, &vort, &zeros, &zeros, &ps, &ps, &k0_64, &ak, &bk, &ps,
        &coriolis,
    )
    .unwrap();
    let pvd = diagnose_potential_vorticity_with_constants(
        ncol, nlev, &u, &v, &t_f64, &vort, &zeros, &zeros, &ps, &ps, &kd_64, &ak, &bk, &ps,
        &coriolis, &def,
    )
    .unwrap();
    let pvc = diagnose_potential_vorticity_with_constants(
        ncol, nlev, &u, &v, &t_f64, &vort, &zeros, &zeros, &ps, &ps, &kc_64, &ak, &bk, &ps,
        &coriolis, &custom,
    )
    .unwrap();
    for (a, b) in pv0.pv.iter().zip(pvd.pv.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert!((pv0.pv[2] - pvc.pv[2]).abs() > 1e-12);
}

#[test]
fn test_column_integrals_diagnostics_weather_and_apache_constants() {
    let def = ThermodynamicConstants::default();
    let custom_g = 9.81;
    let custom = ThermodynamicConstants::from_overrides(
        Some(287.0),
        Some(461.5),
        None,
        Some(custom_g),
        Some(1005.0),
        Some(1850.0),
        Some(4186.0),
        Some(2.501e6),
        Some(273.15),
    )
    .unwrap();

    let ncol = 2;
    let nlev = 4;
    let (ak, bk) = ifs_like_ab(nlev);
    let ps: Vec<f64> = vec![101000.0, 98000.0];
    let coord: VerticalCoord<'_, f64> = VerticalCoord::Hybrid {
        ak: &ak,
        bk: &bk,
        ps: &ps,
    };
    let t_f64: Vec<f64> = vec![230.0, 255.0, 275.0, 290.0, 228.0, 252.0, 272.0, 286.0];
    let q_f64: Vec<f64> = vec![1e-4, 1e-3, 5e-3, 1.2e-2, 1e-4, 8e-4, 4e-3, 1.0e-2];
    let u_f64: Vec<f64> = vec![15.0, 12.0, 8.0, 4.0, 14.0, 10.0, 6.0, 3.0];
    let v_f64: Vec<f64> = vec![2.0; ncol * nlev];
    let q_f32: Vec<f32> = q_f64.iter().map(|&v| v as f32).collect();

    // column_integral & diagnose_tcwv (exact scaling RG / g)
    let cfg = ColumnIntegralConfig::default();
    let ci0 = column_integral(
        &q_f64,
        ncol,
        nlev,
        coord,
        BoundSpec::None,
        BoundSpec::None,
        cfg,
    )
    .unwrap();
    let cid = column_integral_with_constants(
        &q_f64,
        ncol,
        nlev,
        coord,
        BoundSpec::None,
        BoundSpec::None,
        cfg,
        &def,
    )
    .unwrap();
    let cic = column_integral_with_constants(
        &q_f64,
        ncol,
        nlev,
        coord,
        BoundSpec::None,
        BoundSpec::None,
        cfg,
        &custom,
    )
    .unwrap();
    for (a, b) in ci0.iter().zip(cid.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert!((cic[0] - ci0[0] * (RG / custom_g)).abs() < 1e-12);

    let tcwv0 = diagnose_tcwv(
        &q_f32,
        ncol,
        nlev,
        coord,
        BoundSpec::None,
        BoundSpec::None,
        false,
    )
    .unwrap();
    let tcwvd = diagnose_tcwv_with_constants(
        &q_f32,
        ncol,
        nlev,
        coord,
        BoundSpec::None,
        BoundSpec::None,
        false,
        &def,
    )
    .unwrap();
    let tcwvc = diagnose_tcwv_with_constants(
        &q_f32,
        ncol,
        nlev,
        coord,
        BoundSpec::None,
        BoundSpec::None,
        false,
        &custom,
    )
    .unwrap();
    for (a, b) in tcwv0.iter().zip(tcwvd.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert!((tcwvc[0] - tcwv0[0] * (RG / custom_g) as f32).abs() < 1e-5);

    // diagnose_ivt
    let (uiv0, viv0, ivt0) = diagnose_ivt(
        &q_f64,
        &u_f64,
        &v_f64,
        ncol,
        nlev,
        coord,
        BoundSpec::None,
        BoundSpec::None,
        false,
    )
    .unwrap();
    let (uivd, vivd, ivtd) = diagnose_ivt_with_constants(
        &q_f64,
        &u_f64,
        &v_f64,
        ncol,
        nlev,
        coord,
        BoundSpec::None,
        BoundSpec::None,
        false,
        &def,
    )
    .unwrap();
    let (uivc, _, ivtc) = diagnose_ivt_with_constants(
        &q_f64,
        &u_f64,
        &v_f64,
        ncol,
        nlev,
        coord,
        BoundSpec::None,
        BoundSpec::None,
        false,
        &custom,
    )
    .unwrap();
    for (a, b) in ivt0.iter().zip(ivtd.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert!((uiv0[0] - uivd[0]).abs() == 0.0 && (viv0[0] - vivd[0]).abs() == 0.0);
    assert!((ivtc[0] - ivt0[0] * (RG / custom_g)).abs() < 1e-11);
    assert!((uivc[0] - uiv0[0] * (RG / custom_g)).abs() < 1e-11);

    // diagnose_column_energy (depends on cp_dry, cp_vapor, lv, g, rd, retv)
    let e0 = diagnose_column_energy(
        &t_f64,
        Some(&q_f64),
        None,
        Some(&u_f64),
        Some(&v_f64),
        BoundSpec::None,
        ncol,
        nlev,
        coord,
        BoundSpec::None,
        BoundSpec::None,
        false,
    )
    .unwrap();
    let ed = diagnose_column_energy_with_constants(
        &t_f64,
        Some(&q_f64),
        None,
        Some(&u_f64),
        Some(&v_f64),
        BoundSpec::None,
        ncol,
        nlev,
        coord,
        BoundSpec::None,
        BoundSpec::None,
        false,
        &def,
    )
    .unwrap();
    let ec = diagnose_column_energy_with_constants(
        &t_f64,
        Some(&q_f64),
        None,
        Some(&u_f64),
        Some(&v_f64),
        BoundSpec::None,
        ncol,
        nlev,
        coord,
        BoundSpec::None,
        BoundSpec::None,
        false,
        &custom,
    )
    .unwrap();
    for (a, b) in e0.dse.iter().zip(ed.dse.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert!((e0.dse[0] - ec.dse[0]).abs() > 1e5);
    assert!((e0.mse.as_ref().unwrap()[0] - ec.mse.as_ref().unwrap()[0]).abs() > 1e5);

    // diagnostics point functions
    assert_eq!(
        folh(280.0, 0.0).to_bits(),
        folh_with_constants(280.0, 0.0, &def).unwrap().to_bits()
    );
    assert!((folh(280.0, 0.0) - folh_with_constants(280.0, 0.0, &custom).unwrap()).abs() > 10.0);
    assert_eq!(
        ctvtot_point(290.0, 0.01, true).to_bits(),
        ctvtot_point_with_constants(290.0, 0.01, true, &def)
            .unwrap()
            .to_bits()
    );
    assert!(
        (ctvtot_point(290.0, 0.01, true)
            - ctvtot_point_with_constants(290.0, 0.01, true, &custom).unwrap())
        .abs()
            > 1e-5
    );
    assert_eq!(
        gpept_point(290.0, 90000.0, None, true).to_bits(),
        gpept_point_with_constants(290.0, 90000.0, None, true, &def)
            .unwrap()
            .to_bits()
    );
    assert!(
        (gpept_point(290.0, 90000.0, None, true)
            - gpept_point_with_constants(290.0, 90000.0, None, true, &custom).unwrap())
        .abs()
            > 1e-4
    );
    assert_eq!(
        gpiet_point(290.0, 0.01, 90000.0, None, true).to_bits(),
        gpiet_point_with_constants(290.0, 0.01, 90000.0, None, true, &def)
            .unwrap()
            .to_bits()
    );
    assert!(
        (gpiet_point(290.0, 0.01, 90000.0, None, true)
            - gpiet_point_with_constants(290.0, 0.01, 90000.0, None, true, &custom).unwrap())
        .abs()
            > 1e-4
    );
    assert_eq!(
        ppthpw_point(85000.0, 285.0, 0.008, 0.0, 0.0, true, 5).to_bits(),
        ppthpw_point_with_constants(85000.0, 285.0, 0.008, 0.0, 0.0, true, 5, &def)
            .unwrap()
            .to_bits()
    );
    assert!(
        (ppthpw_point(85000.0, 285.0, 0.008, 0.0, 0.0, true, 5)
            - ppthpw_point_with_constants(85000.0, 285.0, 0.008, 0.0, 0.0, true, 5, &custom)
                .unwrap())
        .abs()
            > 1e-4
    );

    // weather diagnostics
    let p_fl: Vec<f64> = vec![20000.0, 40000.0, 60000.0, 80000.0];
    let t_fl: Vec<f64> = vec![225.0, 255.0, 278.0, 290.0, 224.0, 254.0, 277.0, 289.0];
    let t_lay = StridedLayout::Full3D(&t_fl);
    let p_lay = StridedLayout::Uniform1D(&p_fl);
    let fl0 = diagnose_freezing_level_pressure(
        t_lay,
        p_lay,
        None,
        None,
        None,
        ncol,
        nlev,
        1,
        273.15,
        FreezingCrossingMode::Highest,
        SubfreezingMode::Nan,
    )
    .unwrap();
    let fld = diagnose_freezing_level_pressure_with_constants(
        t_lay,
        p_lay,
        None,
        None,
        None,
        ncol,
        nlev,
        1,
        273.15,
        FreezingCrossingMode::Highest,
        SubfreezingMode::Nan,
        &def,
    )
    .unwrap();
    let flc = diagnose_freezing_level_pressure_with_constants(
        t_lay,
        p_lay,
        None,
        None,
        None,
        ncol,
        nlev,
        1,
        273.15,
        FreezingCrossingMode::Highest,
        SubfreezingMode::Nan,
        &custom,
    )
    .unwrap();
    for (a, b) in fl0.height.iter().zip(fld.height.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert!((fl0.height[0] - flc.height[0]).abs() > 0.1);

    let u10: Vec<f64> = vec![5.0, 8.0];
    let v10: Vec<f64> = vec![2.0, -3.0];
    let t2m: Vec<f64> = vec![288.0, 295.0];
    let t_skin: Vec<f64> = vec![291.0, 294.0];
    let wg0 = diagnose_wind_gust(
        &u10,
        Some(&v10),
        None,
        None,
        None,
        Some(&t2m),
        Some(&t_skin),
        None,
        None,
        None,
        None,
        None,
        7.71,
        0.6,
        1000.0,
        0.03,
        0.0,
        0.0,
    )
    .unwrap();
    let wgd = diagnose_wind_gust_with_constants(
        &u10,
        Some(&v10),
        None,
        None,
        None,
        Some(&t2m),
        Some(&t_skin),
        None,
        None,
        None,
        None,
        None,
        7.71,
        0.6,
        1000.0,
        0.03,
        0.0,
        0.0,
        &def,
    )
    .unwrap();
    let wgc = diagnose_wind_gust_with_constants(
        &u10,
        Some(&v10),
        None,
        None,
        None,
        Some(&t2m),
        Some(&t_skin),
        None,
        None,
        None,
        None,
        None,
        7.71,
        0.6,
        1000.0,
        0.03,
        0.0,
        0.0,
        &custom,
    )
    .unwrap();
    for (a, b) in wg0.iter().zip(wgd.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert!((wg0[0] - wgc[0]).abs() > 1e-5);

    // apache_pressure_interpolate
    let targets: Vec<f64> = vec![30000.0, 50000.0, 70000.0, 30000.0, 50000.0, 70000.0];
    let ap0 = apache_pressure_interpolate(
        ncol, nlev, 3, &t_f64, &u_f64, &v_f64, &q_f64, &ak, &bk, &ps, &targets, None, false,
    )
    .unwrap();
    let apd = apache_pressure_interpolate_with_constants(
        ncol, nlev, 3, &t_f64, &u_f64, &v_f64, &q_f64, &ak, &bk, &ps, &targets, None, false, &def,
    )
    .unwrap();
    let apc = apache_pressure_interpolate_with_constants(
        ncol, nlev, 3, &t_f64, &u_f64, &v_f64, &q_f64, &ak, &bk, &ps, &targets, None, false,
        &custom,
    )
    .unwrap();
    for (a, b) in ap0.temperature.iter().zip(apd.temperature.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert!(ap0
        .temperature
        .iter()
        .zip(apc.temperature.iter())
        .any(|(a, b)| (a - b).abs() > 1e-6));
}

#[test]
fn test_standard_surface_pressure_override_across_ppsta_kernels() {
    let def = ThermodynamicConstants::default();
    assert!(def
        .with_standard_surface_pressure(RPSUR)
        .unwrap()
        .is_default());
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(def.with_standard_surface_pressure(bad).is_err());
    }

    let p0_100k = def.with_standard_surface_pressure(100_000.0).unwrap();
    assert!(!p0_100k.is_default());
    assert_eq!(p0_100k.standard_surface_pressure, 100_000.0);

    let (t_def, phi_def) = ppsta_full(&[100_000.0, 50_000.0]).unwrap();
    let (t_same, phi_same) = ppsta_full_with_constants(&[100_000.0, 50_000.0], &def).unwrap();
    let (t_100k, phi_100k) = ppsta_full_with_constants(&[100_000.0, 50_000.0], &p0_100k).unwrap();
    for (a, b) in t_def.iter().zip(t_same.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    for (a, b) in phi_def.iter().zip(phi_same.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
    assert!((t_100k[0] - 288.15).abs() < 1e-12);
    assert!(phi_100k[0].abs() < 1e-12);
    assert!((t_100k[0] - t_def[0]).abs() > 0.5);
    assert!((phi_100k[1] - phi_def[1]).abs() > 500.0);

    let ncol = 2;
    let nlev = 4;
    let (ak, bk) = ifs_like_ab(nlev);
    let ps = [101_000.0, 96_000.0];
    let orog = [0.0, 400.0 * RG];
    let t_f64: [f64; 8] = [225.0, 250.0, 275.0, 290.0, 224.0, 248.0, 273.0, 286.0];
    let q_f64: [f64; 8] = [1e-4, 1e-3, 5e-3, 1.1e-2, 1e-4, 9e-4, 4e-3, 9.5e-3];
    let u_f64: [f64; 8] = [15.0, 12.0, 8.0, 4.0, 14.0, 10.0, 6.0, 3.0];
    let v_f64: [f64; 8] = [2.0; 8];
    let levels = [30_000.0, 70_000.0];
    let targets = [30_000.0, 70_000.0, 30_000.0, 70_000.0];

    let ppt0 = column_pressure_ppt(&t_f64, ncol, nlev, 2, &ak, &bk, &ps, &targets).unwrap();
    let ppt_same =
        column_pressure_ppt_with_constants(&t_f64, ncol, nlev, 2, &ak, &bk, &ps, &targets, &def)
            .unwrap();
    let ppt_100k = column_pressure_ppt_with_constants(
        &t_f64, ncol, nlev, 2, &ak, &bk, &ps, &targets, &p0_100k,
    )
    .unwrap();
    assert_eq!(ppt0, ppt_same);
    assert!(ppt0
        .iter()
        .zip(ppt_100k.iter())
        .any(|(a, b)| (a - b).abs() > 1e-3));

    let ap0 = apache_pressure_interpolate(
        ncol, nlev, 2, &t_f64, &u_f64, &v_f64, &q_f64, &ak, &bk, &ps, &targets, None, false,
    )
    .unwrap();
    let ap_same = apache_pressure_interpolate_with_constants(
        ncol, nlev, 2, &t_f64, &u_f64, &v_f64, &q_f64, &ak, &bk, &ps, &targets, None, false, &def,
    )
    .unwrap();
    let ap_100k = apache_pressure_interpolate_with_constants(
        ncol, nlev, 2, &t_f64, &u_f64, &v_f64, &q_f64, &ak, &bk, &ps, &targets, None, false,
        &p0_100k,
    )
    .unwrap();
    assert_eq!(ap0.temperature, ap_same.temperature);
    assert!(ap0
        .temperature
        .iter()
        .zip(ap_100k.temperature.iter())
        .any(|(a, b)| (a - b).abs() > 1e-3));

    let pg0 = pressure_ppgeop(
        &t_f64,
        Some(&q_f64),
        ncol,
        nlev,
        &ak,
        &bk,
        &ps,
        &orog,
        &levels,
        false,
    )
    .unwrap();
    let pg_same = pressure_ppgeop_with_constants(
        &t_f64,
        Some(&q_f64),
        ncol,
        nlev,
        &ak,
        &bk,
        &ps,
        &orog,
        &levels,
        false,
        &def,
    )
    .unwrap();
    let pg_100k = pressure_ppgeop_with_constants(
        &t_f64,
        Some(&q_f64),
        ncol,
        nlev,
        &ak,
        &bk,
        &ps,
        &orog,
        &levels,
        false,
        &p0_100k,
    )
    .unwrap();
    assert_eq!(pg0, pg_same);
    assert!(pg0
        .iter()
        .zip(pg_100k.iter())
        .any(|(a, b)| (a - b).abs() > 0.1));

    let ak_tp = [0.0, 25_000.0, 60_000.0, 97_400.0, 99_000.0, 0.0];
    let bk_tp = [0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let ps_tp = [101_000.0, 100_500.0];
    let t_tp: [f64; 10] = [
        225.0, 260.0, 282.0, 287.5, 288.0, 224.0, 258.0, 281.0, 287.6, 288.1,
    ];
    let tp0 = temperature_pressures(&t_tp, ncol, 5, &ak_tp, &bk_tp, &ps_tp, &[288.3]).unwrap();
    let tp_same = temperature_pressures_with_constants(
        &t_tp,
        ncol,
        5,
        &ak_tp,
        &bk_tp,
        &ps_tp,
        &[288.3],
        &def,
    )
    .unwrap();
    let tp_100k = temperature_pressures_with_constants(
        &t_tp,
        ncol,
        5,
        &ak_tp,
        &bk_tp,
        &ps_tp,
        &[288.3],
        &p0_100k,
    )
    .unwrap();
    assert_eq!(tp0, tp_same);
    assert!(tp0
        .iter()
        .zip(tp_100k.iter())
        .any(|(a, b)| (a - b).abs() > 10.0));
}
