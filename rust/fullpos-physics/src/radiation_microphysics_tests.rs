use super::*;
use fullpos_core::constants::{RD, RTT};

#[test]
fn constants_validation_and_defaults() {
    assert!(SolarZenithConstants::default().is_default());
    assert!(SolarZenithConstants::default().validate().is_ok());
    assert!(SolarZenithConstants {
        rday: 0.0,
        ..SolarZenithConstants::default()
    }
    .validate()
    .is_err());

    assert!(LiquidEffectiveRadiusConstants::default().is_default());
    assert!(LiquidEffectiveRadiusConstants::default().validate().is_ok());
    assert!(LiquidEffectiveRadiusConstants {
        min_re_um: 35.0,
        max_re_um: 30.0,
        ..LiquidEffectiveRadiusConstants::default()
    }
    .validate()
    .is_err());

    assert!(IceEffectiveRadiusConstants::default().is_default());
    assert!(IceEffectiveRadiusConstants::default().validate().is_ok());
    assert!(IceEffectiveRadiusConstants {
        rminice: 200.0,
        ..IceEffectiveRadiusConstants::default()
    }
    .validate()
    .is_err());

    assert!(CdncActivationConstants::default().is_default());
    assert!(CdncActivationConstants::default().validate().is_ok());
    assert!(CdncActivationConstants {
        optical_wavelength_nm: 645.0,
        ..CdncActivationConstants::default()
    }
    .validate()
    .is_err());
}

#[test]
fn cos_sza_instantaneous_and_averaged_branches() {
    let sin_lat = [0.0_f64, 0.5, -0.5, 1.0, -1.0, f64::NAN];
    let lon_rad = [0.0_f64, 1.0, 3.5, 0.5, 2.0, 0.0];

    // Instantaneous equinox at noon on prime meridian (RWSOVR = pi => cos(pi) = -1, sin(pi) = 0).
    let mu0_inst = diagnose_cos_sza_batch(
        &sin_lat, &lon_rad, 0.0, 1.0, RPI, 900.0, 1, false, false, true,
    )
    .unwrap();
    assert!((mu0_inst[0] - 1.0).abs() < 1e-14);
    assert!(mu0_inst[5].is_nan());

    // Model-timestep averaging vs radiation-timestep averaging with summer solstice declination.
    let decl = 23.44_f64.to_radians();
    let mu0_model = diagnose_cos_sza_batch(
        &sin_lat[..5],
        &lon_rad[..5],
        decl.sin(),
        decl.cos(),
        2.9,
        900.0,
        4,
        false,
        true,
        true,
    )
    .unwrap();
    let mu0_rad = diagnose_cos_sza_batch(
        &sin_lat[..5],
        &lon_rad[..5],
        decl.sin(),
        decl.cos(),
        2.9,
        900.0,
        4,
        true,
        true,
        true,
    )
    .unwrap();
    // South pole in northern summer should be perpetual darkness (0.0); north pole perpetual daylight.
    assert_eq!(mu0_model[4], 0.0);
    assert_eq!(mu0_rad[4], 0.0);
    assert!((mu0_model[3] - decl.sin()).abs() < 1e-12);
    assert!((mu0_rad[3] - decl.sin()).abs() < 1e-12);

    // f32 parity
    let sin_f32: Vec<f32> = sin_lat[..5].iter().map(|&x| x as f32).collect();
    let lon_f32: Vec<f32> = lon_rad[..5].iter().map(|&x| x as f32).collect();
    let mu0_f32 = diagnose_cos_sza_batch(
        &sin_f32,
        &lon_f32,
        decl.sin(),
        decl.cos(),
        2.9,
        900.0,
        4,
        true,
        true,
        true,
    )
    .unwrap();
    for (a, b) in mu0_f32.iter().zip(mu0_rad.iter()) {
        assert!((*a as f64 - *b).abs() < 1e-5);
    }

    // ABOR1 condition: average_sza=true && centred_time_sza=false
    assert!(diagnose_cos_sza_batch(
        &sin_lat[..2],
        &lon_rad[..2],
        0.0,
        1.0,
        RPI,
        900.0,
        1,
        false,
        true,
        false,
    )
    .is_err());
}

#[test]
fn liquid_effective_radius_all_schemes_and_tiling() {
    let nlev = 2;
    let ncol = 3;
    let p = vec![85000.0, 50000.0, 80000.0, 95000.0, 70000.0, 90000.0];
    let t = vec![280.0, 265.0, 285.0, 282.0, 270.0, 275.0];
    let cc = vec![0.5, 0.0005, 0.8, 0.6, 0.9, 0.4];
    let ql = vec![2e-4, 1e-4, 3e-4, 1e-4, 5e-4, 2e-4];
    let qr = vec![5e-5, 0.0, 1e-4, 0.0, 2e-4, 5e-5];
    let land = vec![0.0, 1.0, 0.2];
    let ccn_land = vec![800.0, 1200.0, 600.0];
    let ccn_sea = vec![80.0, 100.0, 120.0];

    let re_p = diagnose_liquid_effective_radius_batch(
        &p,
        &t,
        &cc,
        &ql,
        &qr,
        &land,
        Some(&ccn_land),
        Some(&ccn_sea),
        None,
        nlev,
        ncol,
        LiquidEffectiveRadiusScheme::Pressure,
    )
    .unwrap();
    assert!((re_p[0] - (10.0 + (100000.0 - 85000.0) * 3.5)).abs() < 1e-12);

    let re_ls = diagnose_liquid_effective_radius_batch(
        &p,
        &t,
        &cc,
        &ql,
        &qr,
        &land,
        None,
        None,
        None,
        nlev,
        ncol,
        LiquidEffectiveRadiusScheme::LandSea,
    )
    .unwrap();
    assert_eq!(re_ls[0], 13.0);
    assert_eq!(re_ls[1], 10.0);

    let re_m = diagnose_liquid_effective_radius_batch(
        &p,
        &t,
        &cc,
        &ql,
        &qr,
        &land,
        Some(&ccn_land),
        Some(&ccn_sea),
        None,
        nlev,
        ncol,
        LiquidEffectiveRadiusScheme::Martin,
    )
    .unwrap();
    // Column 1 at level 0 has cc=0.0005 < 0.001 => pp_min_re_um=4.0
    assert_eq!(re_m[1], 4.0);
    for &val in &re_m {
        assert!((4.0..=30.0).contains(&val));
    }

    // SPP perturbation scales ntot => reduces re_um
    let pert = vec![0.5, 0.5, 0.5];
    let c_spp = LiquidEffectiveRadiusConstants {
        spp_mu: 0.2,
        spp_xmag: 0.4,
        ..LiquidEffectiveRadiusConstants::default()
    };
    let re_spp = diagnose_liquid_effective_radius_batch_with_constants(
        &p,
        &t,
        &cc,
        &ql,
        &qr,
        &land,
        Some(&ccn_land),
        Some(&ccn_sea),
        Some(&pert),
        nlev,
        ncol,
        LiquidEffectiveRadiusScheme::Martin,
        true,
        true,
        Some(&c_spp),
        None,
    )
    .unwrap();
    assert!(re_spp[0] < re_m[0]);

    // Multi-tile consistency (ncol > STREAM_TILE_COLS)
    let big_ncol = STREAM_TILE_COLS + 17;
    let big_p = vec![85000.0_f32; nlev * big_ncol];
    let big_t = vec![280.0_f32; nlev * big_ncol];
    let big_cc = vec![0.5_f32; nlev * big_ncol];
    let big_ql = vec![2e-4_f32; nlev * big_ncol];
    let big_qr = vec![5e-5_f32; nlev * big_ncol];
    let big_land = vec![0.1_f32; big_ncol];
    let re_big = diagnose_liquid_effective_radius_batch(
        &big_p,
        &big_t,
        &big_cc,
        &big_ql,
        &big_qr,
        &big_land,
        None,
        None,
        None,
        nlev,
        big_ncol,
        LiquidEffectiveRadiusScheme::Martin,
    )
    .unwrap();
    assert_eq!(re_big.len(), nlev * big_ncol);
    assert!((re_big[0] - re_big[STREAM_TILE_COLS + 5]).abs() < 1e-6);
}

#[test]
fn ice_effective_radius_all_schemes() {
    let nlev = 2;
    let ncol = 2;
    let p = vec![30000.0, 20000.0, 40000.0, 25000.0];
    let t = vec![240.0, 215.0, 265.0, 230.0];
    let cc = vec![0.5, 0.0005, 0.7, 0.3];
    let qi = vec![5e-5, 1e-5, 2e-5, 1e-4];
    let qs = vec![2e-5, 0.0, 1e-5, 5e-5];
    let sin_lat = vec![0.0, 0.9];

    let re_fixed = diagnose_ice_effective_radius_batch(
        &p,
        &t,
        &cc,
        &qi,
        &qs,
        &sin_lat,
        None,
        nlev,
        ncol,
        IceEffectiveRadiusScheme::Fixed,
    )
    .unwrap();
    assert!(re_fixed.iter().all(|&v| v == 40.0));

    let re_lo1 = diagnose_ice_effective_radius_batch(
        &p,
        &t,
        &cc,
        &qi,
        &qs,
        &sin_lat,
        None,
        nlev,
        ncol,
        IceEffectiveRadiusScheme::LiouOu,
    )
    .unwrap();
    for &v in &re_lo1 {
        assert!((40.0..=130.0).contains(&v));
    }

    let re_lo2 = diagnose_ice_effective_radius_batch_with_constants(
        &p,
        &t,
        &cc,
        &qi,
        &qs,
        &sin_lat,
        None,
        nlev,
        ncol,
        IceEffectiveRadiusScheme::LiouOuJakobKlein,
        true,
        true,
        Some(&IceEffectiveRadiusConstants {
            rfacdice: 1.1,
            ..IceEffectiveRadiusConstants::default()
        }),
        None,
    )
    .unwrap();
    for &v in &re_lo2 {
        assert!((30.0..=60.0).contains(&v));
    }

    let re_sr = diagnose_ice_effective_radius_batch(
        &p,
        &t,
        &cc,
        &qi,
        &qs,
        &sin_lat,
        None,
        nlev,
        ncol,
        IceEffectiveRadiusScheme::SunRikus,
    )
    .unwrap();
    let expected_default = 80.0 * 0.64952;
    assert!((re_sr[1] - expected_default).abs() < 1e-12);
    assert!(re_sr[0] >= 30.0 * 0.64952 && re_sr[0] <= 155.0 * 0.64952);
    assert!(re_sr[3] >= 20.0 * 0.64952 && re_sr[3] <= 155.0 * 0.64952);
}

#[test]
fn cdnc_activation_prognostic_and_climatology_consistency() {
    let nlev = 2;
    let ncol = 2;
    // Level 0: cold cirrus (T=220 K < 238 K); Level 1: warm mixed cloud (T=275 K)
    let pt = vec![220.0, 220.0, 275.0, 275.0];
    let pap = vec![25000.0, 25000.0, 85000.0, 85000.0];
    let paph = vec![20000.0, 20000.0, 30000.0, 30000.0, 90000.0, 90000.0];
    let pl = vec![0.0, 0.0, 3e-4, 0.0];
    let pi = vec![5e-5, 2e-5, 0.0, 0.0];
    let pa = vec![0.5, 0.4, 0.6, 0.0];
    let aero_ss = vec![5e-10, 1e-10, 1e-9, 0.0];
    let aero_om = vec![1e-9, 2e-10, 2e-9, 0.0];
    let aero_bc = vec![3e-10, 1e-10, 5e-10, 0.0];
    let aero_su = vec![1.5e-9, 5e-10, 3e-9, 0.0];
    let aero_du = vec![2e-9, 4e-10, 1e-9, 0.0];

    let res = diagnose_cdnc_activation_batch(
        &aero_ss, &aero_om, &aero_bc, &aero_su, &aero_du, &pt, &pap, &pl, &pi, &pa, nlev, ncol,
    )
    .unwrap();
    assert!(res.pccn[2] > 50.0);
    assert!(res.pre_liq[2] > 0.0 && res.pre_liq[2] < 1.0e-3);
    assert!(res.plcrit_aer[2] >= 0.1 * 4e-4 && res.plcrit_aer[2] <= 10.0 * 4e-4);
    // Warm level uses default RNICE & RLCRITSNOW
    assert_eq!(res.pnice[2], 0.027);
    assert_eq!(res.picrit_aer[2], 2.0e-5);
    // Cold level computes homogeneous + heterogeneous nucleation
    assert!(res.pnice[0] > 0.0);
    assert!(res.pre_ice[0] > 0.0);
    assert!(res.picrit_aer[0] >= 0.1 * 2.0e-5 && res.picrit_aer[0] <= 10.0 * 2.0e-5);

    // Climatological AOD activation (`aer_clcld`)
    let pq = vec![2e-5, 2e-5, 4e-3, 1e-3];
    let qaer_su = vec![0.002, 0.001, 0.01, 0.0];
    let qaer_ss = vec![0.001, 0.0005, 0.005, 0.0];
    let qaer_dd = vec![0.001, 0.0005, 0.002, 0.0];
    let qaer_bc = vec![0.0005, 0.0002, 0.001, 0.0];

    let clim = diagnose_cdnc_activation_climatology_batch(
        &qaer_su, &qaer_ss, &qaer_dd, &qaer_bc, &paph, &pap, &pt, &pq, None, &pl, &pi, &pa, nlev,
        ncol,
    )
    .unwrap();
    assert!(clim.pccn[2] >= 50.0);
    assert_eq!(clim.pccn[3], 50.0);
    assert!(clim.pnice[0] > 0.0);
    assert!(clim.pre_ice[0] > 0.0);

    // Verify zero-AOD / zero-thickness edge case produces finite floor outputs
    let zero = vec![0.0_f64; nlev * ncol];
    let zero_paph = vec![50000.0_f64; (nlev + 1) * ncol];
    let clim_zero = diagnose_cdnc_activation_climatology_batch(
        &zero, &zero, &zero, &zero, &zero_paph, &pap, &pt, &pq, None, &pl, &pi, &pa, nlev, ncol,
    )
    .unwrap();
    assert_eq!(clim_zero.pccn[0], 50.0);
    assert!(clim_zero.pre_ice.iter().all(|v| v.is_finite()));

    // Reference check on air density formula used in both kernels
    let rho2 = pap[2] / (RD * pt[2]);
    assert!((rho2 - 85000.0 / (RD * 275.0)).abs() < 1e-14);
    assert!(RTT > 273.0);
}

#[test]
fn radiation_microphysics_nan_propagation_and_finite_aer_cld_parity() {
    let nan = f64::NAN;

    // 1. COS_SZA: NaN sin_decl or sin_lat/lon_rad must propagate NaN cleanly.
    let sza_nan = diagnose_cos_sza_batch(
        &[0.0, nan],
        &[0.5, 0.5],
        0.0,
        1.0,
        RPI,
        900.0,
        1,
        false,
        false,
        true,
    )
    .unwrap();
    assert!(sza_nan[0].is_finite() && sza_nan[1].is_nan());

    // 2. Martin liquid effective radius: t = NaN must yield NaN rather than min_re_um.
    let p = vec![85000.0, 85000.0];
    let t = vec![280.0, nan];
    let cc = vec![0.6, 0.6];
    let ql = vec![2e-4, 2e-4];
    let qr = vec![5e-5, 5e-5];
    let land = vec![0.0, 0.0];
    let re_martin = diagnose_liquid_effective_radius_batch(
        &p,
        &t,
        &cc,
        &ql,
        &qr,
        &land,
        None,
        None,
        None,
        1,
        2,
        LiquidEffectiveRadiusScheme::Martin,
    )
    .unwrap();
    assert!(re_martin[0].is_finite());
    assert!(re_martin[1].is_nan());

    let re_land = diagnose_liquid_effective_radius_batch(
        &p,
        &[280.0, 280.0],
        &cc,
        &ql,
        &qr,
        &[0.0, nan],
        None,
        None,
        None,
        1,
        2,
        LiquidEffectiveRadiusScheme::LandSea,
    )
    .unwrap();
    assert!(re_land[0].is_finite() && re_land[1].is_nan());

    // 3. Ice effective radius: LiouOu t = NaN and SunRikus sin_lat = [0.0, NaN] must yield NaN.
    let qi = vec![5e-5, 5e-5];
    let qs = vec![1e-5, 1e-5];
    let re_lo = diagnose_ice_effective_radius_batch(
        &p,
        &[230.0, nan],
        &cc,
        &qi,
        &qs,
        &[0.0, 0.0],
        None,
        1,
        2,
        IceEffectiveRadiusScheme::LiouOu,
    )
    .unwrap();
    assert!(re_lo[0].is_finite() && re_lo[1].is_nan());

    let re_sr = diagnose_ice_effective_radius_batch(
        &[30000.0, 30000.0],
        &[230.0, 230.0],
        &[0.5, 0.5],
        &qi,
        &qs,
        &[0.0, nan],
        None,
        1,
        2,
        IceEffectiveRadiusScheme::SunRikus,
    )
    .unwrap();
    assert!(re_sr[0].is_finite() && re_sr[1].is_nan());

    // 4. AER_CLD: aero_ss = NaN must yield NaN while finite aero_* = 0.0 preserves zepstau floor.
    let aero_zero = [0.0, 0.0];
    let aero_zepstau = [1.0e-20, 1.0e-20];
    let cdnc_zero = diagnose_cdnc_activation_batch(
        &aero_zero,
        &aero_zero,
        &aero_zero,
        &aero_zero,
        &aero_zero,
        &[220.0, 275.0],
        &[25000.0, 85000.0],
        &[0.0, 2e-4],
        &[3e-5, 0.0],
        &[0.5, 0.5],
        2,
        1,
    )
    .unwrap();
    let cdnc_zepstau = diagnose_cdnc_activation_batch(
        &aero_zepstau,
        &aero_zepstau,
        &aero_zepstau,
        &aero_zepstau,
        &aero_zepstau,
        &[220.0, 275.0],
        &[25000.0, 85000.0],
        &[0.0, 2e-4],
        &[3e-5, 0.0],
        &[0.5, 0.5],
        2,
        1,
    )
    .unwrap();
    assert!(cdnc_zero.pccn[1].is_finite() && cdnc_zero.pccn[1] > 0.0);
    assert!((cdnc_zero.pccn[1] - cdnc_zepstau.pccn[1]).abs() <= 1e-12);
    assert!((cdnc_zero.pre_liq[1] - cdnc_zepstau.pre_liq[1]).abs() <= 1e-12);
    assert!((cdnc_zero.plcrit_aer[1] - cdnc_zepstau.plcrit_aer[1]).abs() <= 1e-12);
    assert!(cdnc_zero.pnice[0].is_finite() && cdnc_zero.pre_ice[0].is_finite());

    let cdnc_nan = diagnose_cdnc_activation_batch(
        &[0.0, nan],
        &aero_zero,
        &aero_zero,
        &aero_zero,
        &[nan, 0.0],
        &[220.0, 275.0],
        &[25000.0, 85000.0],
        &[0.0, 2e-4],
        &[3e-5, 0.0],
        &[0.5, 0.5],
        2,
        1,
    )
    .unwrap();
    assert!(cdnc_nan.pccn[1].is_nan());
    assert!(cdnc_nan.pre_liq[1].is_nan());
    assert!(cdnc_nan.plcrit_aer[1].is_nan());
    assert!(cdnc_nan.pnice[0].is_nan());
    assert!(cdnc_nan.pre_ice[0].is_nan());
    assert!(cdnc_nan.picrit_aer[0].is_nan());

    // 5. AER_CLCLD climatology NaN propagation.
    let paph_clim = [75000.0, 85000.0];
    let clim_nan = diagnose_cdnc_activation_climatology_batch(
        &[nan],
        &[0.005],
        &[0.002],
        &[0.001],
        &paph_clim,
        &[80000.0],
        &[275.0],
        &[4e-3],
        None,
        &[2e-4],
        &[0.0],
        &[0.5],
        1,
        1,
    )
    .unwrap();
    assert!(clim_nan.pccn[0].is_nan());
    assert!(clim_nan.pre_liq[0].is_nan());
    assert!(clim_nan.plcrit_aer[0].is_nan());

    // 6. Martin non-finite land_frac matches LandSea (all NaN)
    let p_lf = [85000.0; 3];
    let t_lf = [280.0; 3];
    let cc_lf = [0.8; 3];
    let ql_lf = [5e-4; 3];
    let qr_lf = [0.0; 3];
    let bad_lf = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
    let re_martin_lf = diagnose_liquid_effective_radius_batch(
        &p_lf,
        &t_lf,
        &cc_lf,
        &ql_lf,
        &qr_lf,
        &bad_lf,
        None,
        None,
        None,
        1,
        3,
        LiquidEffectiveRadiusScheme::Martin,
    )
    .unwrap();
    let re_landsea_lf = diagnose_liquid_effective_radius_batch(
        &p_lf,
        &t_lf,
        &cc_lf,
        &ql_lf,
        &qr_lf,
        &bad_lf,
        None,
        None,
        None,
        1,
        3,
        LiquidEffectiveRadiusScheme::LandSea,
    )
    .unwrap();
    assert!(re_martin_lf.iter().all(|v| v.is_nan()));
    assert!(re_landsea_lf.iter().all(|v| v.is_nan()));

    // 7. AER_CLCLD pq = ±Inf yields NaN instead of floor-clamped 50.0 / 81.78
    let clim_inf = diagnose_cdnc_activation_climatology_batch(
        &[0.01, 0.01],
        &[0.005, 0.005],
        &[0.002, 0.002],
        &[0.001, 0.001],
        &[75000.0, 75000.0, 85000.0, 85000.0],
        &[80000.0, 80000.0],
        &[275.0, 275.0],
        &[f64::INFINITY, f64::NEG_INFINITY],
        None,
        &[2e-4, 2e-4],
        &[0.0, 0.0],
        &[0.5, 0.5],
        1,
        2,
    )
    .unwrap();
    assert!(clim_inf.pccn.iter().all(|v| v.is_nan()));
    assert!(clim_inf.pre_liq.iter().all(|v| v.is_nan()));
    assert!(clim_inf.plcrit_aer.iter().all(|v| v.is_nan()));
    assert!(clim_inf.pnice.iter().all(|v| v.is_nan()));

    // 8. Bottom-up pressure rejection across all 4 vertical radiation-microphysics kernels
    let p_inv = [90000.0, 50000.0];
    let ph_inv = [95000.0, 70000.0, 40000.0];
    let t2 = [275.0, 250.0];
    let f2 = [0.5, 0.5];
    let z2 = [1e-4, 1e-4];
    assert!(matches!(
        diagnose_liquid_effective_radius_batch(
            &p_inv,
            &t2,
            &f2,
            &z2,
            &z2,
            &[0.0],
            None,
            None,
            None,
            2,
            1,
            LiquidEffectiveRadiusScheme::Martin,
        ),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        diagnose_ice_effective_radius_batch(
            &p_inv,
            &t2,
            &f2,
            &z2,
            &z2,
            &[0.0],
            None,
            2,
            1,
            IceEffectiveRadiusScheme::SunRikus,
        ),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        diagnose_cdnc_activation_batch(&z2, &z2, &z2, &z2, &z2, &t2, &p_inv, &z2, &z2, &f2, 2, 1),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        diagnose_cdnc_activation_climatology_batch(
            &z2, &z2, &z2, &z2, &ph_inv, &p_inv, &t2, &z2, None, &z2, &z2, &f2, 2, 1
        ),
        Err(FullposError::InvalidArgument(_))
    ));
}

#[test]
fn radiation_microphysics_exposed_regression_constants_sensitivity_and_validation() {
    let liq_def = LiquidEffectiveRadiusConstants::default();
    assert!(LiquidEffectiveRadiusConstants {
        cube_root_exp: 0.0,
        ..liq_def
    }
    .validate()
    .is_err());

    let p = [85_000.0, 85_000.0];
    let t = [278.0, 278.0];
    let cc = [0.6, 0.6];
    let ql = [3.0e-4, 3.0e-4];
    let qr = [1.0e-4, 1.0e-4];
    let land = [0.0, 1.0];
    let re_liq_def = diagnose_liquid_effective_radius_batch_with_constants(
        &p,
        &t,
        &cc,
        &ql,
        &qr,
        &land,
        None,
        None,
        None,
        1,
        2,
        LiquidEffectiveRadiusScheme::Martin,
        false,
        false,
        Some(&liq_def),
        None,
    )
    .unwrap();
    let re_liq_cus = diagnose_liquid_effective_radius_batch_with_constants(
        &p,
        &t,
        &cc,
        &ql,
        &qr,
        &land,
        None,
        None,
        None,
        1,
        2,
        LiquidEffectiveRadiusScheme::Martin,
        false,
        false,
        Some(&LiquidEffectiveRadiusConstants {
            martin_sea_c0: 15.0,
            martin_land_c0: -10.0,
            wood_drizzle_coeff: 0.4,
            ..liq_def
        }),
        None,
    )
    .unwrap();
    assert!(re_liq_def
        .iter()
        .zip(re_liq_cus.iter())
        .all(|(a, b)| (a - b).abs() > 1e-6));

    let ice_def = IceEffectiveRadiusConstants::default();
    assert!(IceEffectiveRadiusConstants {
        sun_rikus_a_coeff: 0.0,
        ..ice_def
    }
    .validate()
    .is_err());
    let t_ice = [245.0];
    let f_ice = [0.5];
    let qi_ice = [2.0e-4];
    let qs_ice = [0.0];
    let sinlat = [0.3];
    let re_ice_def = diagnose_ice_effective_radius_batch_with_constants(
        &[40_000.0],
        &t_ice,
        &f_ice,
        &qi_ice,
        &qs_ice,
        &sinlat,
        None,
        1,
        1,
        IceEffectiveRadiusScheme::SunRikus,
        true,
        false,
        Some(&ice_def),
        None,
    )
    .unwrap();
    let re_ice_cus = diagnose_ice_effective_radius_batch_with_constants(
        &[40_000.0],
        &t_ice,
        &f_ice,
        &qi_ice,
        &qs_ice,
        &sinlat,
        None,
        1,
        1,
        IceEffectiveRadiusScheme::SunRikus,
        true,
        false,
        Some(&IceEffectiveRadiusConstants {
            sun_rikus_a_coeff: 52.0,
            ..ice_def
        }),
        None,
    )
    .unwrap();
    assert!((re_ice_def[0] - re_ice_cus[0]).abs() > 1e-5);

    let cdnc_def = CdncActivationConstants::default();
    assert!(CdncActivationConstants {
        eps_mol_ratio: 0.0,
        ..cdnc_def
    }
    .validate()
    .is_err());
    let t_homo = [220.0];
    let z_a = [1.0e-9];
    let cdnc0 = diagnose_cdnc_activation_batch_with_constants(
        &z_a,
        &z_a,
        &z_a,
        &z_a,
        &z_a,
        &t_homo,
        &[40_000.0],
        &qi_ice,
        &qi_ice,
        &f_ice,
        1,
        1,
        true,
        true,
        Some(&cdnc_def),
        None,
    )
    .unwrap();
    let cdnc1 = diagnose_cdnc_activation_batch_with_constants(
        &z_a,
        &z_a,
        &z_a,
        &z_a,
        &z_a,
        &t_homo,
        &[40_000.0],
        &qi_ice,
        &qi_ice,
        &f_ice,
        1,
        1,
        true,
        true,
        Some(&CdncActivationConstants {
            menon_ccn_intercept: 2.8,
            ou_liou_d_offset: 6.0e6,
            ren_ncrit_coeff: 7.0e10,
            autoconv_sphere_prefactor: 1.5e6,
            ..cdnc_def
        }),
        None,
    )
    .unwrap();
    assert!((cdnc0.pccn[0] - cdnc1.pccn[0]).abs() > 1e-4);
    assert!((cdnc0.pnice[0] - cdnc1.pnice[0]).abs() > 1e-6);
    assert!((cdnc0.plcrit_aer[0] - cdnc1.plcrit_aer[0]).abs() > 1e-7);
}
