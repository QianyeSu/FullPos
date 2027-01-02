use fullpos_core::thermo_constants::DefaultThermo;
use fullpos_core::PAR_WORK_THRESHOLD;

use super::*;

#[test]
fn default_surface_precomputed_constants_match_exact_bits() {
    let expected_zfi = 1.0
        - 0.28 * (-71.5_f64 * DEFAULT_OCEAN_DZC).exp()
        - 0.27 * (-2.8_f64 * DEFAULT_OCEAN_DZC).exp()
        - 0.45 * (-0.07_f64 * DEFAULT_OCEAN_DZC).exp();
    assert_eq!(DEFAULT_OCEAN_ZFI.to_bits(), expected_zfi.to_bits());

    let expected_sqrt_zroadrw = (DEFAULT_OCEAN_RHO_A / DEFAULT_OCEAN_RHO_W).sqrt();
    assert_eq!(
        SQRT_DEFAULT_ZROADRW.to_bits(),
        expected_sqrt_zroadrw.to_bits()
    );
}

#[test]
fn stability_functions_and_derivatives_match_cy49r1() {
    assert_eq!(psi_m(0.0), 0.0);
    assert_eq!(psi_h(0.0), 0.0);
    assert_eq!(phi_m(0.0), 1.0);
    assert_eq!(phi_h(0.0), 1.0);
    assert_eq!(psi_m_unstable(1.5), 0.0);
    assert_eq!(psi_h_unstable(1.5), 0.0);
    assert_eq!(psi_m_stable(-0.5), 0.0);
    assert_eq!(psi_h_stable(-0.5), 0.0);

    // Unstable Dyer-Hicks: d(psi)/d(zeta) == (1 - phi) / zeta
    for &zeta in &[-2.0, -0.5, -0.05] {
        assert!(psi_m(zeta) > 0.0);
        assert!(psi_h(zeta) > 0.0);
        assert!(phi_m(zeta) < 1.0 && phi_m(zeta) > 0.0);
        assert!(phi_h(zeta) < 1.0 && phi_h(zeta) > 0.0);
        let eps = 1.0e-6;
        let dpsi_m = (psi_m_unstable(zeta + eps) - psi_m_unstable(zeta - eps)) / (2.0 * eps);
        let dpsi_h = (psi_h_unstable(zeta + eps) - psi_h_unstable(zeta - eps)) / (2.0 * eps);
        assert!((dpsi_m - (1.0 - phi_m(zeta)) / zeta).abs() < 1.0e-7);
        assert!((dpsi_h - (1.0 - phi_h(zeta)) / zeta).abs() < 1.0e-7);
    }

    // Stable Holtslag-De Bruin & Hogstrom/Ellison-Turner
    for &zeta in &[0.05, 0.5, 2.0, 5.0] {
        assert!(psi_m(zeta) < 0.0);
        assert!(psi_h(zeta) < 0.0);
        assert!(phi_m(zeta) > 1.0);
        assert!(phi_h(zeta) > 1.0);
    }
}

#[test]
fn ritbl_solves_stable_ri_equation_and_interpolates() {
    assert_eq!(ritbl_zeta_from_ri(-1.0), 0.0);
    assert_eq!(ritbl_zeta_from_ri(0.0), 0.0);
    let z_max = ritbl_zeta_from_ri(10.0);
    assert_eq!(ritbl_zeta_from_ri(25.0), z_max);
    assert!(z_max > 10.0);

    for k in 1..RITBL_LEN {
        let rib = (k as f64) * DRITBL;
        let zeta = ritbl_zeta_from_ri(rib);
        let pm = phi_m(zeta);
        let rib_check = zeta * phi_h(zeta) / (pm * pm);
        assert!(
            (rib_check - rib).abs() < 1.0e-5,
            "rib={rib}: zeta={zeta}, rib_check={rib_check}"
        );
    }

    let z01 = ritbl_zeta_from_ri(0.1);
    let z02 = ritbl_zeta_from_ri(0.2);
    let z015 = ritbl_zeta_from_ri(0.15);
    assert!((z015 - 0.5 * (z01 + z02)).abs() < 1.0e-12);

    // Overridden stable gradient constants use local Newton solver cleanly
    let z_custom = ritbl_zeta_from_ri_with_sc(0.5, 6.0, 4.5);
    let pm_c = phi_m_stable_raw(z_custom, 6.0);
    let ph_c = phi_h_stable_raw(z_custom, 4.5);
    assert!((z_custom * ph_c / (pm_c * pm_c) - 0.5).abs() < 1.0e-5);
}

#[test]
fn sea_and_sea_ice_roughness_match_cy49r1() {
    let (z0m, z0h, z0q) = sea_roughness_point(0.35, Some(RCHAR), false, Some(RCHAR), None);
    assert!((z0m - (RNUM / 0.35 + (RCHAR / DefaultThermo.g()) * 0.35 * 0.35)).abs() < 1.0e-16);
    assert!((z0h - RNUH / 0.35).abs() < 1.0e-16);
    assert!((z0q - RNUQ / 0.35).abs() < 1.0e-16);

    // Sea-state heat/moisture roughness scales with u_* and clamps at Z0HQMIN = 1e-7
    let (z0m_ss, z0h_ss, z0q_ss) = sea_roughness_point(1.2, None, true, Some(0.018), None);
    assert!(z0m_ss > 0.0);
    assert!(z0h_ss >= 1.0e-7);
    assert!(z0q_ss >= 1.0e-7);

    let (z0m_hi, z0h_hi, z0q_hi) = sea_roughness_point(100.0, None, true, Some(0.018), None);
    assert!(z0m_hi > 10.0);
    assert!(z0h_hi > 1.0e-7 && z0q_hi > 1.0e-7);

    let (_, z0h_clamp, z0q_clamp) = sea_roughness_point(100.0, None, true, Some(0.0), None);
    assert_eq!(z0h_clamp, 1.0e-7);
    assert_eq!(z0q_clamp, 1.0e-7);

    let batch = sea_roughness_batch(&[0.35_f32, 0.6_f32], None, false, None, None).unwrap();
    assert_eq!(batch.0.len(), 2);
    assert!((f64::from(batch.0[0]) - z0m).abs() < 1.0e-8);
    assert!(sea_roughness_batch(&[0.3_f64], Some(-0.1), false, Some(0.018), None).is_err());

    assert!(sea_ice_roughness_point(0.5, RZ0ICE) > sea_ice_roughness_point(0.0, RZ0ICE));
    assert_eq!(sea_ice_roughness_point(1.0, 0.01), 0.01);
}

#[test]
fn monin_obukhov_from_fluxes_sign_conventions_and_batch() {
    let cfg_down = MoninObukhovFluxConfig::default();
    let cfg_up = MoninObukhovFluxConfig {
        flux_sign: FluxSignConvention::UpwardPositive,
        ..cfg_down
    };
    let r_down = monin_obukhov_from_fluxes_point(
        -120.0, -80.0, -0.12, 0.05, 295.0, 0.014, 101325.0, 10.0, &cfg_down, None,
    );
    let r_up = monin_obukhov_from_fluxes_point(
        120.0, 80.0, -0.12, 0.05, 295.0, 0.014, 101325.0, 10.0, &cfg_up, None,
    );
    assert_eq!(r_down, r_up);
    assert!(r_down.buoyancy_flux > 0.0);
    assert!(r_down.w_star > 0.0);
    assert!((r_down.w_star - (r_down.buoyancy_flux * RPARZI).cbrt()).abs() < 1.0e-14);
    let r_custom_h = monin_obukhov_from_fluxes_point(
        -120.0,
        -80.0,
        -0.12,
        0.05,
        295.0,
        0.014,
        101325.0,
        10.0,
        &MoninObukhovFluxConfig {
            pbl_height_m: Some(1500.0),
            ..cfg_down
        },
        None,
    );
    assert!((r_custom_h.w_star - (r_custom_h.buoyancy_flux * 1500.0).cbrt()).abs() < 1.0e-14);
    assert!(r_down.obukhov_length < 0.0);
    assert!(r_down.zeta < 0.0);
    assert!((10.0 / r_down.obukhov_length - r_down.zeta).abs() < 1.0e-12);

    let r_stable = monin_obukhov_from_fluxes_point(
        45.0, 0.0, 0.08, 0.0, 275.0, 0.003, 101000.0, 10.0, &cfg_down, None,
    );
    assert!(r_stable.buoyancy_flux < 0.0);
    assert_eq!(r_stable.w_star, 0.0);
    assert!(r_stable.obukhov_length > 0.0);
    assert!(r_stable.zeta > 0.0);

    let r_neut = monin_obukhov_from_fluxes_point(
        0.0, 0.0, 0.1, 0.0, 288.0, 0.008, 101325.0, 10.0, &cfg_down, None,
    );
    assert_eq!(r_neut.zeta, 0.0);
    assert!(r_neut.obukhov_length.is_infinite());

    let batch = monin_obukhov_from_fluxes_batch(
        &[-120.0_f32, 45.0_f32],
        &[-80.0_f32, 0.0_f32],
        &[-0.12_f32, 0.08_f32],
        &[0.05_f32, 0.0_f32],
        &[295.0_f32, 275.0_f32],
        &[0.014_f32, 0.003_f32],
        &[101325.0_f32, 101000.0_f32],
        &[10.0_f32, 10.0_f32],
        &cfg_down,
        None,
    )
    .unwrap();
    assert_eq!(batch.u_star.len(), 2);
    assert!((f64::from(batch.u_star[0]) - r_down.u_star).abs() < 1.0e-5);
    assert!((f64::from(batch.buoyancy_flux[1]) - r_stable.buoyancy_flux).abs() < 1.0e-5);
}

#[test]
fn vexcs_solves_unstable_stable_and_very_stable_profiles() {
    let cfg = MoninObukhovProfileConfig::default();
    let ps = 101325.0;
    let geomlev = 10.0 * DefaultThermo.g();
    let cp_moist =
        DefaultThermo.cp_dry() + (DefaultThermo.cp_vapor() - DefaultThermo.cp_dry()) * 0.012;

    // Unstable convective case
    let t_air = 296.0;
    let t_sfc = 300.0;
    let cptgz = cp_moist * t_air + geomlev;
    let cpts = cp_moist * t_sfc;
    let res_u = vexcs_point(
        6.0, 2.0, t_air, 0.012, ps, geomlev, cptgz, cpts, 0.018, 0.001, 0.0005, 0.0005, 0.002, 0.2,
        -0.1, None, &cfg, None,
    );
    assert!(res_u.zeta < 0.0);
    assert!(res_u.obukhov_length < 0.0);
    assert!(res_u.w_star > 0.0);
    assert!(res_u.cd > 0.0 && res_u.ch > 0.0 && res_u.cq > 0.0);
    assert!((res_u.kh - res_u.cfh / (ps / (t_air * DefaultThermo.r_moist(0.012)))).abs() < 1.0e-12);
    assert!(res_u.kc > 0.0);

    // Very stable case exceeding RCHBHDL = 5.0
    let cptgz_s = DefaultThermo.cp_dry() * 276.0 + geomlev;
    let cpts_s = DefaultThermo.cp_dry() * 266.0;
    let res_vs = vexcs_point(
        1.2, 0.0, 276.0, 0.002, ps, geomlev, cptgz_s, cpts_s, 0.0015, 0.01, 0.005, 0.005, -0.001,
        0.0, 0.0, None, &cfg, None,
    );
    assert!(res_vs.zeta > RCHBHDL);
    let znlev = geomlev / DefaultThermo.g() + 0.01;
    assert!((res_vs.obukhov_length - znlev / res_vs.zeta).abs() < 1.0e-12);

    let batch = monin_obukhov_from_profile_batch(
        &[6.0, 1.2],
        &[2.0, 0.0],
        &[t_air, 276.0],
        &[0.012, 0.002],
        &[ps, ps],
        &[geomlev, geomlev],
        &[cptgz, cptgz_s],
        &[cpts, cpts_s],
        &[0.018, 0.0015],
        &[0.001, 0.01],
        &[0.0005, 0.005],
        &[0.0005, 0.005],
        &[0.002, -0.001],
        Some(&[0.2, 0.0]),
        Some(&[-0.1, 0.0]),
        None,
        &cfg,
        None,
    )
    .unwrap();
    assert_eq!(batch.cd.len(), 2);
    assert!((batch.cd[0] - res_u.cd).abs() < 1.0e-14);
    assert!((batch.u_star[1] - res_vs.u_star).abs() < 1.0e-14);
}

#[test]
fn sppcfl_computes_2m_10m_knmi_limiting_and_optional_blend_defaults() {
    let g = DefaultThermo.g();
    let cp_dry = DefaultThermo.cp_dry();
    let geomlev = 10.0 * g;
    let t_air = 285.0;
    let t_sfc = 280.0;
    let q = 0.006;
    let cpts = cp_dry * t_sfc;
    let cptgz = cp_dry * t_air + geomlev;

    let st = sppcfl_point(
        5.0,
        2.0,
        q,
        geomlev,
        cpts,
        cptgz,
        101325.0,
        0.02,
        2.5,
        0.02,
        0.002,
        0.002,
        2.5,
        0.0045,
        10.0,
        5.385_164_8,
        0.3,
        -0.1,
        true,
        None,
    );
    assert!(st.t2m > t_sfc && st.t2m < t_air);
    assert!(st.d2m <= st.t2m);
    assert!(st.q2m > 0.0045 && st.q2m < q);
    assert!(st.u_star > 0.0);
    assert!((st.u10 - 0.3).abs() > 0.1);
    assert!((st.u10n - 0.3).abs() != st.u10.abs());

    let no_wind = sppcfl_point(
        5.0,
        2.0,
        q,
        geomlev,
        cpts,
        cptgz,
        101325.0,
        0.02,
        2.5,
        0.02,
        0.002,
        0.002,
        2.5,
        0.0045,
        10.0,
        5.385_164_8,
        0.3,
        -0.1,
        false,
        None,
    );
    assert_eq!(no_wind.u10, 0.001);
    assert_eq!(no_wind.u_star, 0.001);
    assert_eq!(no_wind.t2m, st.t2m);

    let batch = diagnose_screen_level_batch(
        &[5.0],
        &[2.0],
        &[q],
        &[geomlev],
        &[cpts],
        &[cptgz],
        &[101325.0],
        &[0.02],
        &[2.5],
        &[0.02],
        &[0.002],
        &[0.002],
        &[2.5],
        &[0.0045],
        &[10.0],
        &[5.385_164_8],
        Some(&[0.3]),
        Some(&[-0.1]),
        true,
        None,
    )
    .unwrap();
    assert!((batch.t2m[0] - st.t2m).abs() < 1.0e-14);
    assert!((batch.d2m[0] - st.d2m).abs() < 1.0e-14);

    // `pblend=None, fblend=None` must equal explicit `geom/g` and `hypot(u-uc, v-vc).max(0.1)`
    let pb_exp = [geomlev / g, geomlev / g];
    let fb_exp = [
        (5.0_f64 - 0.3).hypot(2.0 - (-0.1)).max(0.1),
        (0.02_f64).hypot(0.01).max(0.1),
    ];
    let explicit_b = diagnose_screen_level_batch_with_surface_constants(
        &[5.0, 0.02],
        &[2.0, 0.01],
        &[q, q],
        &[geomlev, geomlev],
        &[cpts, cpts],
        &[cptgz, cptgz],
        &[101325.0, 101325.0],
        &[0.02, 0.02],
        &[2.5, 2.5],
        &[0.02, 0.02],
        &[0.002, 0.002],
        &[0.002, 0.002],
        &[2.5, 2.5],
        &[0.0045, 0.0045],
        Some(&pb_exp),
        Some(&fb_exp),
        Some(&[0.3, 0.0]),
        Some(&[-0.1, 0.0]),
        true,
        None,
        None,
        None,
    )
    .unwrap();
    let default_b = diagnose_screen_level_batch_with_surface_constants(
        &[5.0, 0.02],
        &[2.0, 0.01],
        &[q, q],
        &[geomlev, geomlev],
        &[cpts, cpts],
        &[cptgz, cptgz],
        &[101325.0, 101325.0],
        &[0.02, 0.02],
        &[2.5, 2.5],
        &[0.02, 0.02],
        &[0.002, 0.002],
        &[0.002, 0.002],
        &[2.5, 2.5],
        &[0.0045, 0.0045],
        None,
        None,
        Some(&[0.3, 0.0]),
        Some(&[-0.1, 0.0]),
        true,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(default_b, explicit_b);

    // `f32` `pblend=None, fblend=None` path
    let default_f32 = diagnose_screen_level_batch_with_surface_constants(
        &[5.0_f32],
        &[2.0_f32],
        &[0.006_f32],
        &[geomlev as f32],
        &[cpts as f32],
        &[cptgz as f32],
        &[101325.0_f32],
        &[0.02_f32],
        &[2.5_f32],
        &[0.02_f32],
        &[0.002_f32],
        &[0.002_f32],
        &[2.5_f32],
        &[0.0045_f32],
        None,
        None,
        Some(&[0.3_f32]),
        Some(&[-0.1_f32]),
        true,
        None,
        None,
        None,
    )
    .unwrap();
    assert!((f64::from(default_f32.u10[0]) - default_b.u10[0]).abs() < 1.0e-4);
}

#[test]
fn voskin_formulation_c_and_parallel_batches_work() {
    let cfg = OceanSkinConfig::default();
    let st_day = voskin_point(
        650.0, -60.0, -15.0, -90.0, -0.04, 0.02, 4.0, 1.5, 298.2, 298.0, 0.08, 0.02, &cfg, None,
    );
    assert!(st_day.delta_cool < 0.0);
    assert!(st_day.delta_warm > 0.0);
    assert!((st_day.t_skin - (298.0 + st_day.delta_warm + st_day.delta_cool)).abs() < 1.0e-14);
    assert!(st_day.u_star_air > REPUST);

    let cfg_nolang = OceanSkinConfig {
        langmuir: false,
        ..cfg
    };
    let st_nolang = voskin_point(
        650.0,
        -60.0,
        -15.0,
        -90.0,
        -0.04,
        0.02,
        4.0,
        1.5,
        298.2,
        298.0,
        0.08,
        0.02,
        &cfg_nolang,
        None,
    );
    assert!(st_nolang.delta_warm >= st_day.delta_warm);

    let cfg_off = OceanSkinConfig {
        dt_seconds: 900.0,
        cool_skin: false,
        warm_layer: false,
        langmuir: false,
    };
    let st_off = voskin_point(
        650.0, -60.0, -15.0, -90.0, -0.04, 0.02, 4.0, 1.5, 298.2, 298.0, 0.0, 0.0, &cfg_off, None,
    );
    assert_eq!(st_off.delta_cool, 0.0);
    assert_eq!(st_off.delta_warm, 0.0);
    assert_eq!(st_off.t_skin, 298.0);

    // Exercise Rayon parallel `for_each_col_tile` path (`>= PAR_WORK_THRESHOLD`)
    let n = PAR_WORK_THRESHOLD + 64;
    let ssr = vec![650.0_f64; n];
    let slr = vec![-60.0_f64; n];
    let sshf = vec![-15.0_f64; n];
    let slhf = vec![-90.0_f64; n];
    let ewss = vec![-0.04_f64; n];
    let nsss = vec![0.02_f64; n];
    let u = vec![4.0_f64; n];
    let v = vec![1.5_f64; n];
    let t_prev = vec![298.2_f64; n];
    let sst = vec![298.0_f64; n];
    let us = vec![0.08_f64; n];
    let vs = vec![0.02_f64; n];
    let batch = diagnose_ocean_skin_batch(
        &ssr,
        &slr,
        &sshf,
        &slhf,
        &ewss,
        &nsss,
        &u,
        &v,
        &t_prev,
        &sst,
        Some(&us),
        Some(&vs),
        &cfg,
        None,
    )
    .unwrap();
    assert_eq!(batch.t_skin.len(), n);
    assert!((batch.t_skin[0] - st_day.t_skin).abs() < 1.0e-14);
    assert!((batch.t_skin[n - 1] - st_day.t_skin).abs() < 1.0e-14);

    // Custom ThermodynamicConstants parity
    let custom = ThermodynamicConstants::from_overrides(
        None,
        None,
        None,
        Some(9.81),
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    let st_c = voskin_point(
        650.0,
        -60.0,
        -15.0,
        -90.0,
        -0.04,
        0.02,
        4.0,
        1.5,
        298.2,
        298.0,
        0.08,
        0.02,
        &cfg,
        Some(&custom),
    );
    assert_ne!(st_c.t_skin, st_day.t_skin);
}

#[test]
fn surface_layer_constants_validation_and_overrides_work() {
    let def = SurfaceLayerConstants::default();
    assert!(def.is_default());
    assert!(def.validate().is_ok());

    let invalid_kappa = SurfaceLayerConstants { kappa: 0.0, ..def };
    assert!(!invalid_kappa.is_default());
    assert!(invalid_kappa.validate().is_err());

    let invalid_z0hq = SurfaceLayerConstants {
        z0hq_min: 0.0,
        ..def
    };
    assert!(invalid_z0hq.validate().is_err());
    assert!(sea_roughness_batch_with_surface_constants(
        &[100.0],
        None,
        true,
        Some(0.0),
        None,
        Some(&invalid_z0hq),
    )
    .is_err());

    let invalid_lim = SurfaceLayerConstants {
        knmi_zlimval: 1.5,
        ..def
    };
    assert!(invalid_lim.validate().is_err());

    let invalid_charnock = SurfaceLayerConstants {
        charnock: -0.01,
        ..def
    };
    assert!(invalid_charnock.validate().is_err());
    assert!(sea_roughness_batch_with_surface_constants(
        &[0.35],
        None,
        false,
        None,
        None,
        Some(&invalid_charnock),
    )
    .is_err());

    // `z0hq_min` override clamps sea-state roughness floor cleanly
    let floor_override = SurfaceLayerConstants {
        z0hq_min: 5.0e-6,
        ..def
    };
    let (_, z0h_ov, z0q_ov) = sea_roughness_point_with_surface_constants(
        100.0,
        None,
        true,
        Some(0.0),
        None,
        Some(&floor_override),
    );
    assert_eq!(z0h_ov, 5.0e-6);
    assert_eq!(z0q_ov, 5.0e-6);

    let custom = SurfaceLayerConstants {
        kappa: 0.41,
        charnock: 0.025,
        rcheta: 6.0,
        rchetb: 4.5,
        knmi_zscale: 0.45,
        knmi_zlimval: 0.85,
        ocean_dzc: 4.0,
        ..def
    };
    assert!(!custom.is_default());
    assert!(custom.validate().is_ok());

    // Sea roughness override (`None` inherits custom `SurfaceLayerConstants`, `Some(RCHAR)` overrides)
    let (z0m_def, _, _) = sea_roughness_point(0.35, None, false, None, None);
    let (z0m_cus, _, _) =
        sea_roughness_point_with_surface_constants(0.35, None, false, None, None, Some(&custom));
    assert!(z0m_cus > z0m_def);
    let (z0m_explicit_rchar, _, _) = sea_roughness_point_with_surface_constants(
        0.35,
        Some(RCHAR),
        false,
        Some(RCHAR),
        None,
        Some(&custom),
    );
    let expected_z0m_rchar =
        custom.rnum_coeff * custom.rnu / 0.35 + (RCHAR / DefaultThermo.g()) * 0.35 * 0.35;
    assert!((z0m_explicit_rchar - expected_z0m_rchar).abs() < 1.0e-15);

    // Flux MO override
    let flux_cfg = MoninObukhovFluxConfig::default();
    let f_def = monin_obukhov_from_fluxes_point(
        -100.0, -60.0, -0.1, 0.04, 295.0, 0.014, 101325.0, 10.0, &flux_cfg, None,
    );
    let f_cus = monin_obukhov_from_fluxes_point_with_surface_constants(
        -100.0,
        -60.0,
        -0.1,
        0.04,
        295.0,
        0.014,
        101325.0,
        10.0,
        &flux_cfg,
        None,
        Some(&custom),
    );
    assert_ne!(f_cus.zeta, f_def.zeta);
    assert_ne!(f_cus.z0m, f_def.z0m);

    let f_batch = monin_obukhov_from_fluxes_batch_with_surface_constants(
        &[-100.0],
        &[-60.0],
        &[-0.1],
        &[0.04],
        &[295.0],
        &[0.014],
        &[101325.0],
        &[10.0],
        &flux_cfg,
        None,
        Some(&custom),
    )
    .unwrap();
    assert!((f_batch.zeta[0] - f_cus.zeta).abs() < 1.0e-14);

    // Profile VEXCS override (exercises custom RITBL Newton fallback + kappa)
    let prof_cfg = MoninObukhovProfileConfig::default();
    let g = DefaultThermo.g();
    let cp = DefaultThermo.cp_dry();
    let geomlev = 10.0 * g;
    let p_def = vexcs_point(
        3.0,
        0.0,
        280.0,
        0.005,
        101325.0,
        geomlev,
        cp * 280.0 + geomlev,
        cp * 276.0,
        0.004,
        0.01,
        0.002,
        0.002,
        -0.001,
        0.0,
        0.0,
        None,
        &prof_cfg,
        None,
    );
    let p_cus = vexcs_point_with_surface_constants(
        3.0,
        0.0,
        280.0,
        0.005,
        101325.0,
        geomlev,
        cp * 280.0 + geomlev,
        cp * 276.0,
        0.004,
        0.01,
        0.002,
        0.002,
        -0.001,
        0.0,
        0.0,
        None,
        &prof_cfg,
        None,
        Some(&custom),
    );
    assert_ne!(p_cus.cd, p_def.cd);

    let p_batch = monin_obukhov_from_profile_batch_with_surface_constants(
        &[3.0],
        &[0.0],
        &[280.0],
        &[0.005],
        &[101325.0],
        &[geomlev],
        &[cp * 280.0 + geomlev],
        &[cp * 276.0],
        &[0.004],
        &[0.01],
        &[0.002],
        &[0.002],
        &[-0.001],
        None,
        None,
        None,
        &prof_cfg,
        None,
        Some(&custom),
    )
    .unwrap();
    assert!((p_batch.cd[0] - p_cus.cd).abs() < 1.0e-14);

    // SPPCFL override + MoistThermoConstants (r3les / r4les) override
    let moist_cus = MoistThermoConstants {
        r3les: 17.67,
        r4les: 29.65,
        ..MoistThermoConstants::default()
    };
    let s_def = sppcfl_point(
        5.0,
        2.0,
        0.006,
        geomlev,
        cp * 278.0,
        cp * 284.0 + geomlev,
        101325.0,
        0.02,
        3.0,
        0.02,
        0.002,
        0.002,
        3.0,
        0.0045,
        10.0,
        5.385,
        0.0,
        0.0,
        true,
        None,
    );
    let s_cus = sppcfl_point_with_surface_constants(
        5.0,
        2.0,
        0.006,
        geomlev,
        cp * 278.0,
        cp * 284.0 + geomlev,
        101325.0,
        0.02,
        3.0,
        0.02,
        0.002,
        0.002,
        3.0,
        0.0045,
        10.0,
        5.385,
        0.0,
        0.0,
        true,
        None,
        Some(&custom),
        Some(&moist_cus),
    );
    assert_ne!(s_cus.t2m, s_def.t2m);
    assert_ne!(s_cus.d2m, s_def.d2m);

    // Moist-only override changes `d2m` without changing `t2m` or `u10`
    let s_moist_only = sppcfl_point_with_surface_constants(
        5.0,
        2.0,
        0.006,
        geomlev,
        cp * 278.0,
        cp * 284.0 + geomlev,
        101325.0,
        0.02,
        3.0,
        0.02,
        0.002,
        0.002,
        3.0,
        0.0045,
        10.0,
        5.385,
        0.0,
        0.0,
        true,
        None,
        None,
        Some(&moist_cus),
    );
    assert_eq!(s_moist_only.t2m, s_def.t2m);
    assert_eq!(s_moist_only.u10, s_def.u10);
    assert_ne!(s_moist_only.d2m, s_def.d2m);

    let s_batch = diagnose_screen_level_batch_with_surface_constants(
        &[5.0],
        &[2.0],
        &[0.006],
        &[geomlev],
        &[cp * 278.0],
        &[cp * 284.0 + geomlev],
        &[101325.0],
        &[0.02],
        &[3.0],
        &[0.02],
        &[0.002],
        &[0.002],
        &[3.0],
        &[0.0045],
        Some(&[10.0]),
        Some(&[5.385]),
        None,
        None,
        true,
        None,
        Some(&custom),
        Some(&moist_cus),
    )
    .unwrap();
    assert!((s_batch.t2m[0] - s_cus.t2m).abs() < 1.0e-14);
    assert!((s_batch.d2m[0] - s_cus.d2m).abs() < 1.0e-14);

    // ThermodynamicConstants (`r3les` / `r4les`) override propagates when `moist_constants` is `None`
    let tc_tetens = ThermodynamicConstants {
        r3les: 18.8,
        r4les: 40.0,
        ..ThermodynamicConstants::default()
    };
    let s_tc = sppcfl_point_with_surface_constants(
        5.0,
        2.0,
        0.006,
        geomlev,
        cp * 278.0,
        cp * 284.0 + geomlev,
        101325.0,
        0.02,
        3.0,
        0.02,
        0.002,
        0.002,
        3.0,
        0.0045,
        10.0,
        5.385,
        0.0,
        0.0,
        true,
        Some(&tc_tetens),
        None,
        None,
    );
    let s_tc_batch = diagnose_screen_level_batch_with_surface_constants(
        &[5.0],
        &[2.0],
        &[0.006],
        &[geomlev],
        &[cp * 278.0],
        &[cp * 284.0 + geomlev],
        &[101325.0],
        &[0.02],
        &[3.0],
        &[0.02],
        &[0.002],
        &[0.002],
        &[3.0],
        &[0.0045],
        Some(&[10.0]),
        Some(&[5.385]),
        None,
        None,
        true,
        Some(&tc_tetens),
        None,
        None,
    )
    .unwrap();
    assert_ne!(s_tc.d2m, s_def.d2m);
    assert!((s_tc_batch.d2m[0] - s_tc.d2m).abs() < 1.0e-14);

    // VOSKIN override
    let o_cfg = OceanSkinConfig::default();
    let o_def = voskin_point(
        650.0, -60.0, -15.0, -90.0, -0.04, 0.02, 4.0, 1.5, 298.2, 298.0, 0.08, 0.02, &o_cfg, None,
    );
    let o_cus = voskin_point_with_surface_constants(
        650.0,
        -60.0,
        -15.0,
        -90.0,
        -0.04,
        0.02,
        4.0,
        1.5,
        298.2,
        298.0,
        0.08,
        0.02,
        &o_cfg,
        None,
        Some(&custom),
    );
    assert_ne!(o_cus.delta_warm, o_def.delta_warm);
    let o_batch = diagnose_ocean_skin_batch_with_surface_constants(
        &[650.0],
        &[-60.0],
        &[-15.0],
        &[-90.0],
        &[-0.04],
        &[0.02],
        &[4.0],
        &[1.5],
        &[298.2],
        &[298.0],
        Some(&[0.08]),
        Some(&[0.02]),
        &o_cfg,
        None,
        Some(&custom),
    )
    .unwrap();
    assert!((o_batch.t_skin[0] - o_cus.t_skin).abs() < 1.0e-14);
}

#[test]
fn surface_layer_louis_constants_validation_and_sensitivity() {
    let def = SurfaceLayerConstants::default();
    assert_eq!((def.louis_b, def.louis_c, def.louis_d), (5.0, 5.0, 5.0));
    for bad in [
        SurfaceLayerConstants {
            louis_b: -0.1,
            ..def
        },
        SurfaceLayerConstants {
            louis_c: -0.1,
            ..def
        },
        SurfaceLayerConstants {
            louis_d: -0.1,
            ..def
        },
    ] {
        assert!(bad.validate().is_err());
    }
    let cus = SurfaceLayerConstants {
        louis_b: 8.0,
        louis_c: 8.0,
        louis_d: 8.0,
        ..def
    };
    assert!(!cus.is_default());
    assert!(cus.validate().is_ok());
    assert_eq!((cus.louis_b, cus.louis_c, cus.louis_d), (8.0, 8.0, 8.0));
}

#[test]
fn surface_layer_sea_ice_and_ocean_skin_legacy_constants_work() {
    let def = SurfaceLayerConstants::default();
    assert_eq!(def.az0ice, 6.05e-3);
    assert_eq!(def.bz0ice, 17.0);
    assert_eq!(def.cz0ice, 0.93e-3);
    assert_eq!(def.ocean_t0_k, 273.16_f32 as f64);
    assert_eq!(def.ocean_nuw_c0, 1.7588e-6_f32 as f64);
    assert_eq!(def.ocean_nuw_c1, 5.1029e-8_f32 as f64);
    assert_eq!(def.ocean_nuw_c2, 6.4864e-10_f32 as f64);
    assert_eq!(def.ocean_zeps, 1.0e-8);
    assert_eq!(def.ocean_alpha_min, 1.0e-5);
    assert_eq!(def.ocean_alpha_coeff, 2.1e-5);
    assert_eq!(def.ocean_alpha_exp, 0.79);
    assert_eq!(def.ocean_alpha_offset_k, 3.2);

    // Validation checks
    for bad in [
        SurfaceLayerConstants {
            az0ice: -1.0,
            ..def
        },
        SurfaceLayerConstants {
            bz0ice: -1.0,
            ..def
        },
        SurfaceLayerConstants {
            cz0ice: -1.0,
            ..def
        },
        SurfaceLayerConstants {
            ocean_t0_k: 0.0,
            ..def
        },
        SurfaceLayerConstants {
            ocean_nuw_c0: 0.0,
            ..def
        },
        SurfaceLayerConstants {
            ocean_nuw_c1: -1.0,
            ..def
        },
        SurfaceLayerConstants {
            ocean_nuw_c2: -1.0,
            ..def
        },
        SurfaceLayerConstants {
            ocean_zeps: 0.0,
            ..def
        },
        SurfaceLayerConstants {
            ocean_alpha_min: 0.0,
            ..def
        },
        SurfaceLayerConstants {
            ocean_alpha_coeff: -1.0,
            ..def
        },
        SurfaceLayerConstants {
            ocean_alpha_exp: -1.0,
            ..def
        },
        SurfaceLayerConstants {
            ocean_alpha_offset_k: f64::NAN,
            ..def
        },
    ] {
        assert!(bad.validate().is_err());
        assert!(sea_ice_roughness_point_with_constants(0.5, 1.0e-4, Some(&bad)).is_err());
    }

    // Sea-ice roughness default bit-identity and sensitivity
    let z0_def = sea_ice_roughness_point(0.4, 1.0e-4);
    let z0_def_wrap = sea_ice_roughness_point_with_constants(0.4, 1.0e-4, Some(&def)).unwrap();
    assert_eq!(z0_def.to_bits(), z0_def_wrap.to_bits());
    let z0_az = sea_ice_roughness_point_with_constants(
        0.4,
        1.0e-4,
        Some(&SurfaceLayerConstants {
            az0ice: 1.2e-2,
            ..def
        }),
    )
    .unwrap();
    let z0_bz = sea_ice_roughness_point_with_constants(
        0.4,
        1.0e-4,
        Some(&SurfaceLayerConstants { bz0ice: 5.0, ..def }),
    )
    .unwrap();
    let z0_cz = sea_ice_roughness_point_with_constants(
        0.4,
        1.0e-4,
        Some(&SurfaceLayerConstants {
            cz0ice: 2.5e-3,
            ..def
        }),
    )
    .unwrap();
    assert_ne!(z0_az, z0_def);
    assert_ne!(z0_bz, z0_def);
    assert_ne!(z0_cz, z0_def);

    // Ocean cool-skin / warm-layer default bit-identity and sensitivity to every ocean constant
    let cfg = OceanSkinConfig::default();
    let base = voskin_point(
        650.0, -60.0, -15.0, -90.0, -0.04, 0.02, 4.0, 1.5, 298.5, 298.0, 0.0, 0.0, &cfg, None,
    );
    let base_def = voskin_point_with_surface_constants(
        650.0,
        -60.0,
        -15.0,
        -90.0,
        -0.04,
        0.02,
        4.0,
        1.5,
        298.5,
        298.0,
        0.0,
        0.0,
        &cfg,
        None,
        Some(&def),
    );
    assert_eq!(base.t_skin.to_bits(), base_def.t_skin.to_bits());
    assert_eq!(base.delta_cool.to_bits(), base_def.delta_cool.to_bits());
    assert_eq!(base.delta_warm.to_bits(), base_def.delta_warm.to_bits());

    for ov in [
        SurfaceLayerConstants {
            ocean_t0_k: 270.0,
            ..def
        },
        SurfaceLayerConstants {
            ocean_nuw_c0: 2.5e-6,
            ..def
        },
        SurfaceLayerConstants {
            ocean_nuw_c1: 1.0e-8,
            ..def
        },
        SurfaceLayerConstants {
            ocean_nuw_c2: 1.5e-9,
            ..def
        },
        SurfaceLayerConstants {
            ocean_zeps: 1.0e-4,
            ..def
        },
        SurfaceLayerConstants {
            ocean_alpha_coeff: 4.0e-5,
            ..def
        },
        SurfaceLayerConstants {
            ocean_alpha_exp: 0.9,
            ..def
        },
        SurfaceLayerConstants {
            ocean_alpha_offset_k: 5.0,
            ..def
        },
    ] {
        let alt = voskin_point_with_surface_constants(
            650.0,
            -60.0,
            -15.0,
            -90.0,
            -0.04,
            0.02,
            4.0,
            1.5,
            298.5,
            298.0,
            0.0,
            0.0,
            &cfg,
            None,
            Some(&ov),
        );
        assert_ne!(alt.t_skin, base.t_skin);
    }
    let alpha_floor = voskin_point_with_surface_constants(
        650.0,
        -60.0,
        -15.0,
        -90.0,
        -0.04,
        0.02,
        4.0,
        1.5,
        273.5,
        273.2,
        0.0,
        0.0,
        &cfg,
        None,
        Some(&SurfaceLayerConstants {
            ocean_alpha_min: 1.0e-3,
            ..def
        }),
    );
    let alpha_floor_def = voskin_point(
        650.0, -60.0, -15.0, -90.0, -0.04, 0.02, 4.0, 1.5, 273.5, 273.2, 0.0, 0.0, &cfg, None,
    );
    assert_ne!(alpha_floor.t_skin, alpha_floor_def.t_skin);

    // NaN propagation in voskin_with_thermo across cool-skin fluxes and Langmuir Stokes drift
    let cool_cfg = OceanSkinConfig {
        cool_skin: true,
        warm_layer: false,
        ..OceanSkinConfig::default()
    };
    let slr_nan = voskin_point(
        0.0,
        f64::NAN,
        0.0,
        0.0,
        0.05,
        0.0,
        4.0,
        0.0,
        300.0,
        300.0,
        0.0,
        0.0,
        &cool_cfg,
        None,
    );
    assert!(slr_nan.delta_cool.is_nan() && slr_nan.t_skin.is_nan());

    let lang_cfg = OceanSkinConfig {
        cool_skin: true,
        warm_layer: true,
        langmuir: true,
        ..OceanSkinConfig::default()
    };
    // Warm-layer positive zdl with u_stokes = NaN must propagate NaN instead of clamping to 0.0
    let stokes_fin = voskin_point(
        650.0, -60.0, -15.0, -90.0, -0.04, 0.02, 4.0, 1.5, 298.2, 298.0, 0.08, 0.02, &lang_cfg,
        None,
    );
    assert!(stokes_fin.delta_warm > 0.0);
    let stokes_nan = voskin_point(
        650.0,
        -60.0,
        -15.0,
        -90.0,
        -0.04,
        0.02,
        4.0,
        1.5,
        298.2,
        298.0,
        f64::NAN,
        0.02,
        &lang_cfg,
        None,
    );
    assert!(stokes_nan.delta_warm.is_nan() && stokes_nan.t_skin.is_nan());
}

#[test]
fn surface_layer_nan_propagation() {
    let nan = f64::NAN;

    assert!(sea_ice_roughness_point(nan, 1.0e-4).is_nan());
    assert!(sea_ice_roughness_point(0.5, nan).is_nan());

    let mo_flux = monin_obukhov_from_fluxes_point(
        nan,
        -100.0,
        -0.05,
        0.01,
        295.0,
        101325.0,
        10.0,
        0.018,
        &MoninObukhovFluxConfig::default(),
        None,
    );
    assert!(mo_flux.w_star.is_nan());
    assert!(mo_flux.u_star.is_nan());

    let prof_cfg = MoninObukhovProfileConfig::default();
    let t_air = 292.0;
    let ps = 101325.0;
    let geomlev = 30.0 * DefaultThermo.g();
    let cptgz = DefaultThermo.cp_dry() * t_air + geomlev;
    let cpts = DefaultThermo.cp_dry() * 295.0;
    let prof_nan = vexcs_point(
        6.0, 2.0, t_air, 0.012, ps, geomlev, cptgz, cpts, 0.018, 0.001, 0.0005, 0.0005, nan, 0.0,
        0.0, None, &prof_cfg, None,
    );
    assert!(prof_nan.w_star.is_nan());

    let spp_nan = sppcfl_point(
        5.0,
        2.0,
        0.008,
        geomlev,
        cpts,
        cptgz,
        ps,
        0.02,
        nan,
        0.02,
        0.002,
        0.002,
        nan,
        0.0045,
        10.0,
        5.385_164_8,
        0.0,
        0.0,
        true,
        None,
    );
    assert!(spp_nan.t2m.is_nan());
    assert!(spp_nan.d2m.is_nan());
    assert!(spp_nan.u10.is_nan());

    // #419: zero buoyancy_flux with NaN wind stress must yield obukhov_length = NaN, not +inf.
    let mo_nan_tau = monin_obukhov_from_fluxes_point(
        0.0,
        0.0,
        nan,
        0.0,
        288.0,
        0.008,
        101325.0,
        10.0,
        &MoninObukhovFluxConfig::default(),
        None,
    );
    assert!(mo_nan_tau.u_star.is_nan());
    assert!(mo_nan_tau.obukhov_length.is_nan());

    // #424: sppcfl non-positive q2m guard prevents NaN d2m when q2m <= 0 on finite inputs.
    let spp_zero_q = sppcfl_point(
        5.0,
        2.0,
        0.0,
        geomlev,
        cpts,
        cptgz,
        ps,
        0.02,
        -0.1,
        0.02,
        0.002,
        0.002,
        -0.1,
        -1.0e-4,
        10.0,
        5.385_164_8,
        0.0,
        0.0,
        true,
        None,
    );
    assert!(spp_zero_q.q2m <= 0.0);
    assert!(spp_zero_q.d2m.is_finite());

    // #424: explicit RPARZI / RCHAR overrides must NOT be clobbered by custom SurfaceLayerConstants.
    let custom_sc = SurfaceLayerConstants {
        pbl_height_m: 2000.0,
        charnock: 0.030,
        ..SurfaceLayerConstants::default()
    };
    let mo_sc_default = monin_obukhov_from_fluxes_point_with_surface_constants(
        -100.0,
        -60.0,
        -0.1,
        0.04,
        295.0,
        0.014,
        101325.0,
        10.0,
        &MoninObukhovFluxConfig::default(),
        None,
        Some(&custom_sc),
    );
    let mo_sc_explicit = monin_obukhov_from_fluxes_point_with_surface_constants(
        -100.0,
        -60.0,
        -0.1,
        0.04,
        295.0,
        0.014,
        101325.0,
        10.0,
        &MoninObukhovFluxConfig {
            pbl_height_m: Some(RPARZI),
            charnock: Some(RCHAR),
            ..MoninObukhovFluxConfig::default()
        },
        None,
        Some(&custom_sc),
    );
    assert!((mo_sc_default.w_star - (mo_sc_default.buoyancy_flux * 2000.0).cbrt()).abs() < 1e-13);
    assert!((mo_sc_explicit.w_star - (mo_sc_explicit.buoyancy_flux * RPARZI).cbrt()).abs() < 1e-13);
    assert_ne!(mo_sc_default.z0m, mo_sc_explicit.z0m);
}
