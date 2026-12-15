use super::*;

#[test]
fn land_surface_constants_default_and_validation() {
    let def = LandSurfaceConstants::default();
    assert!(def.is_default());
    assert!(def.validate().is_ok());

    let mut bad_nan = def;
    bad_nan.kappa = f64::NAN;
    assert!(bad_nan.validate().is_err());

    let mut bad_zero = def;
    bad_zero.rsigma = 0.0;
    assert!(bad_zero.validate().is_err());

    let mut bad_alb = def;
    bad_alb.urban_wall_albedo = 1.2;
    assert!(bad_alb.validate().is_err());

    let mut bad_soil = def;
    bad_soil.rwcap = bad_soil.rwpwp;
    assert!(bad_soil.validate().is_err());

    let mut bad_freeze = def;
    bad_freeze.rtf1 = bad_freeze.rtf2;
    assert!(bad_freeze.validate().is_err());

    let mut bad_neg_rvtmp2 = def;
    bad_neg_rvtmp2.rvtmp2 = -0.1;
    assert!(bad_neg_rvtmp2.validate().is_err());

    let mut bad_neg_cond = def;
    bad_neg_cond.fsntcondb = f64::NEG_INFINITY;
    assert!(bad_neg_cond.validate().is_err());
}

#[test]
fn root_fractions_sum_to_one_and_validate() {
    let table = compute_root_fractions(&DEFAULT_SOIL_DEPTHS_4).expect("default 4-layer depths");
    assert_eq!(table.len(), 4);
    for vt in 0..NVTYPES_WITH_ZERO {
        let s: f64 = table.iter().map(|row| row[vt]).sum();
        assert!((s - 1.0).abs() < 1e-13, "vt={vt} sum={s}");
    }
    for vt in [0usize, 8, 12, 14, 15, 20] {
        assert!((table[0][vt] - 1.0).abs() < 1e-15);
        for row in table.iter().skip(1) {
            assert_eq!(row[vt], 0.0);
        }
    }
    assert!(compute_root_fractions(&[]).is_err());
    assert!(compute_root_fractions(&[0.07, -0.1]).is_err());
    assert!(compute_root_fractions(&[0.07, f64::NAN]).is_err());
}

#[test]
fn vsflx_point_batch_precision_nan_and_constants() {
    let empty = diagnose_surface_kinematic_fluxes_batch::<f64>(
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
        None,
        900.0,
        1.5,
    )
    .expect("empty batch");
    assert!(empty.kmfl.is_empty());

    let pt = diagnose_surface_kinematic_fluxes_point(
        6.0, -3.0, 290.0, 0.010, 101325.0, 291500.0, 294000.0, 0.012, 0.015, 0.012, 0.011, 0.9,
        0.85, 5.5, -2.8, 900.0, 1.5,
    )
    .expect("point");
    assert!(pt.kmfl.is_finite() && pt.khfl.is_finite() && pt.kqfl.is_finite());

    let batch64 = diagnose_surface_kinematic_fluxes_batch(
        &[6.0, f64::NAN],
        &[-3.0, 1.0],
        &[290.0, 285.0],
        &[0.010, 0.008],
        &[101325.0, 100000.0],
        &[291500.0, 286000.0],
        &[294000.0, 287000.0],
        &[0.012, 0.009],
        &[0.015, 0.010],
        &[0.012, 0.009],
        &[0.011, 0.008],
        &[0.9, 1.0],
        &[0.85, 1.0],
        Some(&[5.5, 0.0]),
        Some(&[-2.8, 0.0]),
        900.0,
        1.5,
    )
    .expect("batch64");
    assert!((batch64.kmfl[0] - pt.kmfl).abs() < 1e-14);
    assert!((batch64.khfl[0] - pt.khfl).abs() < 1e-14);
    assert!((batch64.kqfl[0] - pt.kqfl).abs() < 1e-14);
    assert!(batch64.kmfl[1].is_nan() && batch64.khfl[1].is_nan() && batch64.kqfl[1].is_nan());

    let batch32 = diagnose_surface_kinematic_fluxes_batch(
        &[6.0f32],
        &[-3.0f32],
        &[290.0f32],
        &[0.010f32],
        &[101325.0f32],
        &[291500.0f32],
        &[294000.0f32],
        &[0.012f32],
        &[0.015f32],
        &[0.012f32],
        &[0.011f32],
        &[0.9f32],
        &[0.85f32],
        None,
        None,
        900.0,
        1.5,
    )
    .expect("batch32");
    assert!(batch32.kmfl[0].is_finite());

    let mut custom = LandSurfaceConstants::default();
    custom.rvtmp2 = 0.85;
    let pt_custom = diagnose_surface_kinematic_fluxes_point_with_constants(
        6.0,
        -3.0,
        290.0,
        0.010,
        101325.0,
        291500.0,
        294000.0,
        0.012,
        0.015,
        0.012,
        0.011,
        0.9,
        0.85,
        5.5,
        -2.8,
        900.0,
        1.5,
        None,
        Some(&custom),
    )
    .expect("custom rvtmp2");
    assert!(
        (pt_custom.khfl - pt.khfl).abs() / pt.khfl.abs() > 0.1,
        "pt={pt:?}, pt_custom={pt_custom:?}"
    );

    assert!(diagnose_surface_kinematic_fluxes_point(
        6.0, -3.0, 290.0, 0.010, 101325.0, 291500.0, 294000.0, 0.012, 0.015, 0.012, 0.011, 0.9,
        0.85, 5.5, -2.8, 0.0, 1.5,
    )
    .is_err());
}

#[test]
fn vlamsk_tiles_snow_flags_nan_and_constants() {
    let ntiles = NTILES;
    let ncol = 2usize;
    let mut tskm1m = vec![0.0_f64; ntiles * ncol];
    let mut tsrf = vec![0.0_f64; ntiles * ncol];
    for jt in 0..ntiles {
        tskm1m[jt * ncol] = 285.0;
        tsrf[jt * ncol] = 284.0;
        tskm1m[jt * ncol + 1] = 268.0;
        tsrf[jt * ncol + 1] = 270.0;
    }
    tskm1m[4 * ncol + 1] = 273.5; // melting snow on tile 5
    tskm1m[7 * ncol + 1] = f64::NAN;

    let res = diagnose_skin_conductivity_batch(
        &tskm1m,
        &tsrf,
        &[20.0, 50.0],
        Some(&[20.0, 50.0]),
        &[150.0, 250.0],
        &[false, true],
        &[1u8, 2u8],
        &[3u8, 6u8],
        Some(&[0.25, 0.30]),
        Some(&[2u8, 4u8]),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        ntiles,
        ncol,
        900.0,
        true,
        true,
        true,
    )
    .expect("vlamsk");
    assert_eq!(res.len(), ntiles * ncol);
    // Tile 1 (water) uses rsnlarge
    assert!((res[0] - DEFAULT_RSNLARGE).abs() < 1e-3);
    // Tile 10 (urban) uses rurbtc
    assert!((res[9 * ncol] - DEFAULT_RURBTC).abs() < 1e-12);
    // NaN on tile 8 col 1
    assert!(res[7 * ncol + 1].is_nan());
    // Col 0 should remain finite
    assert!(res.iter().step_by(2).all(|v| v.is_finite()));

    let mut custom = LandSurfaceConstants::default();
    custom.rurbtc = 42.0;
    let res_custom = diagnose_skin_conductivity_batch_with_constants(
        &tskm1m,
        &tsrf,
        &[20.0, 50.0],
        None,
        &[150.0, 250.0],
        &[false, true],
        &[1u8, 2u8],
        &[3u8, 6u8],
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        ntiles,
        ncol,
        900.0,
        false,
        false,
        false,
        None,
        Some(&custom),
    )
    .expect("vlamsk custom");
    assert!((res_custom[9 * ncol] - 42.0).abs() < 1e-12);

    assert!(diagnose_skin_conductivity_batch(
        &tskm1m,
        &tsrf,
        &[20.0, 50.0],
        None,
        &[150.0, 250.0],
        &[false, true],
        &[1u8, 2u8],
        &[3u8, 6u8],
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        11,
        ncol,
        900.0,
        false,
        false,
        false,
    )
    .is_err());
}

#[test]
fn surfseb_energy_balance_nan_and_constants() {
    let ntiles = NTILES;
    let ncol = 2usize;
    let n_tiled = ntiles * ncol;
    let tskm1m = vec![290.0_f64; n_tiled];
    let sskm1m: Vec<f64> = tskm1m.iter().map(|t| RCPD * t).collect();
    let qskm1m = vec![0.011_f64; n_tiled];
    let dqsdt = vec![7.0e-4_f64; n_tiled];
    let rhochu = vec![0.025_f64; n_tiled];
    let rhocqu = vec![0.022_f64; n_tiled];
    let alphal = vec![1.0_f64; n_tiled];
    let alphas = vec![0.95_f64; n_tiled];
    let ssrfl = vec![420.0_f64; n_tiled];
    let mut frti = vec![0.0_f64; n_tiled];
    frti[3 * ncol] = 0.6;
    frti[7 * ncol] = 0.4;
    frti[8 * ncol + 1] = 1.0;
    let tsrf = vec![288.5_f64; n_tiled];
    let lamsk = vec![15.0_f64; n_tiled];

    let out = diagnose_surface_energy_balance_batch(
        &sskm1m,
        &tskm1m,
        &qskm1m,
        &dqsdt,
        &rhochu,
        &rhocqu,
        &alphal,
        &alphas,
        &ssrfl,
        &frti,
        &tsrf,
        &lamsk,
        &[-80.0, -70.0],
        &[290.0, 274.0],
        &[0.98, 0.99],
        &[290_000.0, 275_000.0],
        &[0.02, 0.02],
        &[0.010, 0.005],
        &[0.015, 0.015],
        Some(&[0.0, 0.05]),
        ntiles,
        ncol,
        true,
        true,
    )
    .expect("surfseb");
    assert_eq!(out.sl.len(), 2);
    assert!(out.sl.iter().all(|v| v.is_finite()));
    // Every tile solves its local energy balance regardless of frti
    assert!(out.tsk.iter().all(|v| v.is_finite()));
    assert!((out.tsk[3 * ncol] - 290.0).abs() > 1e-4);

    // NaN propagation
    let mut nan_ssrfl = ssrfl.clone();
    nan_ssrfl[3 * ncol + 1] = f64::NAN;
    let out_nan = diagnose_surface_energy_balance_batch(
        &sskm1m,
        &tskm1m,
        &qskm1m,
        &dqsdt,
        &rhochu,
        &rhocqu,
        &alphal,
        &alphas,
        &nan_ssrfl,
        &frti,
        &tsrf,
        &lamsk,
        &[-80.0, -70.0],
        &[290.0, 274.0],
        &[0.98, 0.99],
        &[290_000.0, 275_000.0],
        &[0.02, 0.02],
        &[0.010, 0.005],
        &[0.015, 0.015],
        None,
        ntiles,
        ncol,
        false,
        false,
    )
    .expect("surfseb nan");
    assert!(out_nan.sl[0].is_finite() && out_nan.sl[1].is_nan());

    let mut custom = LandSurfaceConstants::default();
    custom.rsigma = DEFAULT_RSIGMA * 1.1;
    let out_custom = diagnose_surface_energy_balance_batch_with_constants(
        &sskm1m,
        &tskm1m,
        &qskm1m,
        &dqsdt,
        &rhochu,
        &rhocqu,
        &alphal,
        &alphas,
        &ssrfl,
        &frti,
        &tsrf,
        &lamsk,
        &[-80.0, -70.0],
        &[290.0, 274.0],
        &[0.98, 0.99],
        &[290_000.0, 275_000.0],
        &[0.02, 0.02],
        &[0.010, 0.005],
        &[0.015, 0.015],
        None,
        ntiles,
        ncol,
        true,
        false,
        None,
        Some(&custom),
    )
    .expect("surfseb custom");
    assert!((out_custom.tsk[3 * ncol] - out.tsk[3 * ncol]).abs() > 1e-6);
}

#[test]
fn vsurf_jarvis_stewart_vevap_and_constants() {
    let klevs = 4;
    let ncol = 2;
    let wsa = [0.25_f64, 0.22, 0.28, 0.25, 0.30, 0.28, 0.31, 0.30];
    let tsa = [289.0_f64, 285.0, 288.0, 284.0, 287.0, 283.0, 286.0, 282.0];
    let t_lev = [289.5, 286.0];
    let q_lev = [0.009, 0.007];
    let p_surf = [101_000.0, 99_500.0];
    let tsk_m1m = [291.0, 287.0];
    let srfd = [450.0, 300.0];
    let raq = [35.0, 45.0];
    let plail = [2.2, 1.5];
    let plaih = [3.5, 2.0];
    let frti_7 = [0.1, 0.0];
    let frti_8 = [0.2, 0.1];
    let frti_9 = [0.0, 0.0];
    let ktvl = [2u8, 7u8];
    let ktvh = [3u8, 6u8];
    let ksoty = [2u8, 3u8];

    // Tile 6 triggers Jarvis-Stewart canopy/soil resistance calculations
    let res = diagnose_surface_canopy_resistance_batch(
        &wsa, &tsa, &t_lev, &q_lev, &p_surf, &tsk_m1m, &srfd, &raq, &plail, &plaih, &frti_7,
        &frti_8, &frti_9, &ktvl, &ktvh, &ksoty, klevs, ncol, 6, false, true, true,
    )
    .expect("vsurf tile 6");
    assert!(res.weth.iter().all(|v| v.is_finite() && *v > 0.0));
    assert!(res.qs.iter().all(|v| v.is_finite() && *v > 0.0));

    let mut custom = LandSurfaceConstants::default();
    custom.rclu = 90.0;
    let res_custom = diagnose_surface_canopy_resistance_batch_with_constants(
        &wsa,
        &tsa,
        &t_lev,
        &q_lev,
        &p_surf,
        &tsk_m1m,
        &srfd,
        &raq,
        &plail,
        &plaih,
        &frti_7,
        &frti_8,
        &frti_9,
        &ktvl,
        &ktvh,
        &ksoty,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        klevs,
        ncol,
        4,
        false,
        false,
        false,
        None,
        None,
        Some(&custom),
    )
    .expect("vsurf custom");
    let res_t4 = diagnose_surface_canopy_resistance_batch(
        &wsa, &tsa, &t_lev, &q_lev, &p_surf, &tsk_m1m, &srfd, &raq, &plail, &plaih, &frti_7,
        &frti_8, &frti_9, &ktvl, &ktvh, &ksoty, klevs, ncol, 4, false, false, false,
    )
    .expect("vsurf tile 4");
    assert!((res_custom.wetlu[0] - res_t4.wetlu[0]).abs() > 1.0);

    // Optional SDP / resistance overrides with NaN must propagate NaN (never swallowed by min/max)
    let nan_ov = [f64::NAN, 0.03];
    let res_nan_hstrl = diagnose_surface_canopy_resistance_batch_with_constants(
        &wsa,
        &tsa,
        &t_lev,
        &q_lev,
        &p_surf,
        &tsk_m1m,
        &srfd,
        &raq,
        &plail,
        &plaih,
        &frti_7,
        &frti_8,
        &frti_9,
        &ktvl,
        &ktvh,
        &ksoty,
        None,
        None,
        None,
        Some(&nan_ov),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        klevs,
        ncol,
        4,
        false,
        true,
        false,
        None,
        None,
        None,
    )
    .expect("vsurf nan rvhstrl");
    assert!(res_nan_hstrl.qs[0].is_nan() && res_nan_hstrl.wetl[0].is_nan());
    assert!(res_nan_hstrl.wetl[1].is_finite());

    let res_nan_hstrh = diagnose_surface_canopy_resistance_batch_with_constants(
        &wsa,
        &tsa,
        &t_lev,
        &q_lev,
        &p_surf,
        &tsk_m1m,
        &srfd,
        &raq,
        &plail,
        &plaih,
        &frti_7,
        &frti_8,
        &frti_9,
        &ktvl,
        &ktvh,
        &ksoty,
        None,
        None,
        None,
        None,
        Some(&[0.03, f64::NAN]),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        klevs,
        ncol,
        6,
        false,
        true,
        false,
        None,
        None,
        None,
    )
    .expect("vsurf nan rvhstrh");
    assert!(res_nan_hstrh.weth[0].is_finite() && res_nan_hstrh.weth[1].is_nan());

    // Feed into VEVAP for tile 6 and tile 10
    let evap = diagnose_surface_evap_partition_batch(
        &[1.0e-3, 1.0e-3],
        &t_lev,
        &q_lev,
        &p_surf,
        &tsk_m1m,
        &[tsa[0], tsa[1]],
        &res.qs,
        &[0.02, 0.015],
        &res.wetb,
        &res.wetl,
        &res.wetlu,
        &res.weth,
        &res.weths,
        6,
        900.0,
    )
    .expect("vevap tile 6");
    assert!(evap.cpts.iter().all(|v| v.is_finite()));
    assert!(evap.csat.iter().all(|v| v.is_finite()));

    let mut custom_urb = LandSurfaceConstants::default();
    custom_urb.rurbres = 220.0;
    let res_t10_def = diagnose_surface_canopy_resistance_batch(
        &wsa, &tsa, &t_lev, &q_lev, &p_surf, &tsk_m1m, &srfd, &raq, &plail, &plaih, &frti_7,
        &frti_8, &frti_9, &ktvl, &ktvh, &ksoty, klevs, ncol, 10, false, true, true,
    )
    .expect("vsurf tile 10 def");
    let res_t10_cust = diagnose_surface_canopy_resistance_batch_with_constants(
        &wsa,
        &tsa,
        &t_lev,
        &q_lev,
        &p_surf,
        &tsk_m1m,
        &srfd,
        &raq,
        &plail,
        &plaih,
        &frti_7,
        &frti_8,
        &frti_9,
        &ktvl,
        &ktvh,
        &ksoty,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        klevs,
        ncol,
        10,
        false,
        true,
        true,
        None,
        None,
        Some(&custom_urb),
    )
    .expect("vsurf tile 10 cust");
    assert!(
        (res_t10_cust.qsam[0] - res_t10_def.qsam[0]).abs() > 1e-5,
        "def={} cust={}",
        res_t10_def.qsam[0],
        res_t10_cust.qsam[0]
    );
    let mut custom_rva = LandSurfaceConstants::default();
    custom_rva.rho_cp_snow_canopy = 2400.0;
    let evap_7_def = diagnose_surface_evap_partition_batch(
        &[1.0e-3, 1.0e-3],
        &t_lev,
        &q_lev,
        &p_surf,
        &tsk_m1m,
        &[tsa[0], tsa[1]],
        &res.qs,
        &[0.02, 0.015],
        &res.wetb,
        &res.wetl,
        &res.wetlu,
        &res.weth,
        &res.weths,
        7,
        900.0,
    )
    .expect("vevap tile 7");
    let evap_7_cust = diagnose_surface_evap_partition_batch_with_constants(
        &[1.0e-3, 1.0e-3],
        &t_lev,
        &q_lev,
        &p_surf,
        &tsk_m1m,
        &[tsa[0], tsa[1]],
        &res.qs,
        &[0.02, 0.015],
        &res.wetb,
        &res.wetl,
        &res.wetlu,
        &res.weth,
        &res.weths,
        7,
        900.0,
        None,
        Some(&custom_rva),
    )
    .expect("vevap tile 7 custom");
    assert!((evap_7_cust.csat[0] - evap_7_def.csat[0]).abs() > 1e-4);
}

#[test]
fn canalb_bounds_precision_nan_and_constants() {
    let mu0 = [0.0_f64, 0.05, 0.5, 1.0, f64::NAN, -0.01, -0.5, -0.95];
    let out64 = diagnose_urban_canyon_albedo_batch(&mu0).expect("canalb64");
    for v in &out64[..4] {
        assert!(v.is_finite() && (0.0..=1.0).contains(v));
    }
    assert!(out64[4].is_nan());
    assert!(out64[5].is_nan() && out64[6].is_nan() && out64[7].is_nan());
    let pt = diagnose_urban_canyon_albedo_point(0.5).expect("point");
    assert!((pt - out64[2]).abs() < 1e-15);

    let out32 = diagnose_urban_canyon_albedo_batch(&[0.5_f32]).expect("canalb32");
    assert!((f64::from(out32[0]) - pt).abs() < 1e-6);

    let mut custom = LandSurfaceConstants::default();
    custom.urban_wall_albedo = 0.25;
    let pt_cust =
        diagnose_urban_canyon_albedo_point_with_constants(0.5, None, None, None, Some(&custom))
            .expect("cust");
    assert!((pt_cust - pt).abs() > 1e-3);

    let pt_geom = diagnose_urban_canyon_albedo_point_with_constants(
        0.5,
        Some(0.45),
        Some(0.12),
        Some(1.5),
        None,
    )
    .expect("geom");
    assert!((pt_geom - pt).abs() > 1e-3);
}

#[test]
fn sppgust_regimes_precision_nan_and_constants() {
    // Neutral/stable (buom <= 0)
    let g_neut = diagnose_surface_gust_point(0.05, -0.002, 0.4, 8.0, 6.0).expect("neutral");
    assert!((g_neut - (10.0 + DEFAULT_RUGN * 0.4)).abs() < 1e-13);

    // Unstable (buom > 0)
    let g_unst = diagnose_surface_gust_point(0.05, 0.005, 0.35, 3.0, -4.0).expect("unstable");
    let zidl = -DEFAULT_PBL_HEIGHT_M * DEFAULT_KAPPA * 0.005 / (0.35_f64.powi(3));
    let expected =
        5.0 + 0.35 * DEFAULT_RUGN * (1.0 - (DEFAULT_RUGNA / DEFAULT_RUGNB) * zidl).cbrt();
    assert!((g_unst - expected).abs() < 1e-13);

    // ustar <= 0 or NaN -> NaN
    let batch = diagnose_surface_gust_batch(
        &[0.05, 0.05, f64::NAN],
        &[0.005, 0.005, 0.0],
        &[0.35, 0.0, 0.3],
        &[3.0, 1.0, 2.0],
        &[-4.0, 1.0, 2.0],
    )
    .expect("sppgust batch");
    assert!((batch[0] - g_unst).abs() < 1e-14);
    assert!(batch[1].is_nan() && batch[2].is_nan());

    let mut custom = LandSurfaceConstants::default();
    custom.rugn = 8.5;
    let g_cust =
        diagnose_surface_gust_point_with_constants(0.05, -0.002, 0.4, 8.0, 6.0, Some(&custom))
            .expect("cust");
    assert!((g_cust - (10.0 + 8.5 * 0.4)).abs() < 1e-13);

    // Alignment with shared fullpos_core::wind_gust_turbulent_term
    let zidl_u = -DEFAULT_PBL_HEIGHT_M * DEFAULT_KAPPA * 0.005 / (0.35_f64.powi(3));
    assert_eq!(
        g_unst,
        fullpos_core::wind_gust_turbulent_term(5.0, 0.35, zidl_u, DEFAULT_RUGN)
    );
    let zidl_n = -DEFAULT_PBL_HEIGHT_M * DEFAULT_KAPPA * (-0.002) / (0.4_f64.powi(3));
    assert_eq!(
        g_neut,
        fullpos_core::wind_gust_turbulent_term(10.0, 0.4, zidl_n, DEFAULT_RUGN)
    );
}
