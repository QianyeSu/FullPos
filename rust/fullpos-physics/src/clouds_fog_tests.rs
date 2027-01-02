use fullpos_core::constants::RG;
use fullpos_core::streaming::{StreamDirection, StreamingAccumulator};
use fullpos_core::thermo_constants::{default_custom_thermo, DefaultThermo};
use fullpos_core::PAR_WORK_THRESHOLD;

use super::*;
use crate::aerosol::ZeroAerosolExtinction;

struct ConstAerosolExt(f64);

impl AerosolExtinctionModel for ConstAerosolExt {
    fn extinction_coeff(&self, rh: f64, mass_conc: f64) -> f64 {
        self.0 * (1.0 + rh.clamp(0.0, 1.0)) * mass_conc.max(0.0)
    }
}

#[test]
fn configs_and_cloud_fog_constants_validation() {
    assert_eq!(
        CloudOverlapScheme::default(),
        CloudOverlapScheme::MaximumRandom
    );
    let vt = VisibilityThresholds {
        dense_fog_m: 150.0,
        fog_m: 900.0,
        mist_m: 8000.0,
        contrast_threshold: 0.05,
    };
    let cfc = vt.to_cloud_fog_constants();
    assert_eq!(cfc.dense_fog_vis_m, 150.0);
    assert_eq!(cfc.fog_vis_m, 900.0);
    assert_eq!(cfc.mist_vis_m, 8000.0);
    assert_eq!(cfc.contrast_threshold, 0.05);
    assert!(!cfc.is_default());
    assert!(cfc.validate().is_ok());

    let def = CloudFogConstants::default();
    assert!(def.is_default());
    assert!(def.validate().is_ok());
    assert!(use_default_cloud_fog(None));
    assert!(use_default_cloud_fog(Some(&def)));
    assert_eq!(def.rbase0_m, 25_000.0);
    assert_eq!(def.ifsrad_rsaswa, 2.672e-2);
    assert_eq!(def.ifsrad_rsaswb, 1.320);
    assert_eq!(def.ifsrad_rsfua0, -9.45458e-5);
    assert_eq!(def.ifsrad_rsfua1, 2.52061);

    let resolved = resolve_custom_cloud_fog(None).unwrap();
    assert_eq!(resolved.zlogneta(), 3.912023_f64);
    assert_eq!(resolved.zrayext(), DefaultCloudFog.zrayext());
    assert_eq!(resolved.ifsrad_k_liq(), DefaultCloudFog.ifsrad_k_liq());
    assert_eq!(resolved.ifsrad_k_ice(), DefaultCloudFog.ifsrad_k_ice());

    assert!(CloudFogConstants {
        retahb: 0.85,
        retamb: 0.80,
        ..def
    }
    .validate()
    .is_err());
    assert!(CloudFogConstants {
        contrast_threshold: 1.0,
        ..def
    }
    .validate()
    .is_err());
    assert!(CloudFogConstants {
        dense_fog_vis_m: 1200.0,
        fog_vis_m: 1000.0,
        ..def
    }
    .validate()
    .is_err());
    assert!(CloudFogConstants {
        ifsrad_rsfua0: f64::NAN,
        ..def
    }
    .validate()
    .is_err());
}

#[test]
fn cloud_cover_schemes_and_streaming_parity() {
    let nlev = 6usize;
    let ncol = 3usize;
    // Half-level pressures (7, 3) with surface pressure 100000 Pa
    let p_half: Vec<f64> = vec![
        0.0, 0.0, 0.0, // k=0
        15_000.0, 15_000.0, 15_000.0, // k=1 (eta=0.15 < 0.45, high)
        35_000.0, 35_000.0, 35_000.0, // k=2 (eta=0.35 < 0.45, high)
        55_000.0, 55_000.0, 55_000.0, // k=3 (eta=0.55 in [0.45, 0.80], mid)
        75_000.0, 75_000.0, 75_000.0, // k=4 (eta=0.75 in [0.45, 0.80], mid)
        88_000.0, 88_000.0, 88_000.0, // k=5 (eta=0.88 > 0.80, low)
        100_000.0, 100_000.0, 100_000.0, // surface
    ];
    let p_mid: Vec<f64> = vec![
        7_500.0, 7_500.0, 7_500.0, 25_000.0, 25_000.0, 25_000.0, 45_000.0, 45_000.0, 45_000.0,
        65_000.0, 65_000.0, 65_000.0, 81_500.0, 81_500.0, 81_500.0, 94_000.0, 94_000.0, 94_000.0,
    ];
    let t: Vec<f64> = vec![
        215.0, 215.0, 215.0, 230.0, 230.0, 230.0, 250.0, 250.0, 250.0, 265.0, 265.0, 265.0, 278.0,
        278.0, 278.0, 288.0, 288.0, 288.0,
    ];
    let cc: Vec<f64> = vec![
        0.0, 0.2, 0.4, // k=0
        0.3, 0.5, 0.4, // k=1
        0.0, 0.2, 0.0, // k=2
        0.4, 0.6, 0.3, // k=3
        0.4, 0.0, 0.7, // k=4
        0.5, 0.8, 0.2, // k=5
    ];
    let lat_rad = vec![0.0_f64, 0.5, -1.0];

    for &(scheme, mode) in &[
        (CloudOverlapScheme::MaximumRandom, DecorrLatMode::Constant),
        (CloudOverlapScheme::Maximum, DecorrLatMode::Constant),
        (CloudOverlapScheme::Random, DecorrLatMode::Constant),
        (
            CloudOverlapScheme::GeneralizedExponential,
            DecorrLatMode::Constant,
        ),
        (
            CloudOverlapScheme::GeneralizedExponential,
            DecorrLatMode::LinearLat,
        ),
        (
            CloudOverlapScheme::GeneralizedExponential,
            DecorrLatMode::CosineSqLat,
        ),
    ] {
        let batch = diagnose_cloud_cover_batch_with_constants(
            &p_half,
            &cc,
            nlev,
            ncol,
            scheme,
            mode,
            Some(&p_mid),
            Some(&t),
            Some(&lat_rad),
            None,
            None,
        )
        .unwrap();

        let p_sfc = &p_half[nlev * ncol..];
        let mut acc = StreamingCloudCoverAccumulator::new(
            nlev,
            ncol,
            p_sfc,
            scheme,
            mode,
            Some(&lat_rad),
            None,
            None,
        )
        .unwrap();
        assert_eq!(acc.direction(), StreamDirection::TopDown);
        assert!(acc.estimate_memory_bytes(2).unwrap().peak_bytes > 0);
        for (ks, ke) in [(0, 2), (2, 4), (4, 6)] {
            acc.feed_chunk(
                &p_half[ks * ncol..ke * ncol],
                &cc[ks * ncol..ke * ncol],
                Some(&p_mid[ks * ncol..ke * ncol]),
                Some(&t[ks * ncol..ke * ncol]),
                ks,
                ke,
            )
            .unwrap();
        }
        let streamed = acc.finalize_with_consume(true).unwrap();
        assert_eq!(batch, streamed);
        assert!(acc.finalize().is_err());
        acc.reset();

        for j in 0..ncol {
            assert!((0.0..=1.0).contains(&batch.tcc[j]));
            assert!(batch.tcc[j] + 1.0e-12 >= batch.hcc[j]);
            assert!(batch.tcc[j] + 1.0e-12 >= batch.mcc[j]);
            assert!(batch.tcc[j] + 1.0e-12 >= batch.lcc[j]);
        }
    }

    // Verify Maximum overlap analytical expectations on col 0
    let max_b = diagnose_cloud_cover_batch_with_constants(
        &p_half,
        &cc,
        nlev,
        ncol,
        CloudOverlapScheme::Maximum,
        DecorrLatMode::Constant,
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert!((max_b.tcc[0] - 0.5).abs() < 1e-14);
    assert!((max_b.hcc[0] - 0.3).abs() < 1e-14);
    assert!((max_b.mcc[0] - 0.4).abs() < 1e-14);
    assert!((max_b.lcc[0] - 0.5).abs() < 1e-14);
}

#[test]
fn cloud_base_levels_and_wet_bulb_streaming_parity() {
    let nlev = 6usize;
    let ncol = 2usize;
    let p = vec![
        10_000.0, 10_000.0, 30_000.0, 30_000.0, 50_000.0, 50_000.0, 70_000.0, 70_000.0, 85_000.0,
        85_000.0, 99_000.0, 99_000.0,
    ];
    let z = [16_000.0, 9_000.0, 5_500.0, 3_000.0, 1_500.0, 100.0];
    let mut geom = vec![0.0; nlev * ncol];
    for k in 0..nlev {
        geom[k * ncol] = z[k] * RG;
        geom[k * ncol + 1] = z[k] * RG;
    }
    // Col 0: warm surface (285 K) cooling monotonically through 273.16 and 263.16
    // Col 1: clear sky and cold everywhere (<= 260 K)
    let t = vec![
        220.0, 215.0, 245.0, 235.0, 260.0, 245.0, 270.0, 250.0, 278.0, 255.0, 285.0, 260.0,
    ];
    let q = vec![
        1.0e-5, 1.0e-5, 2.0e-4, 1.0e-4, 1.0e-3, 2.0e-4, 3.0e-3, 4.0e-4, 5.5e-3, 6.0e-4, 8.5e-3,
        8.0e-4,
    ];
    let ql = vec![
        0.0, 0.0, 0.0, 0.0, 1.0e-4, 0.0, 2.0e-4, 0.0, 5.0e-5, 0.0, 0.0, 0.0,
    ];
    let qi = vec![0.0; nlev * ncol];
    let cc = vec![0.0, 0.0, 0.0, 0.0, 0.7, 0.0, 0.3, 0.0, 0.2, 0.0, 0.0, 0.0];
    let conv_base = vec![1200.0, 25_000.0];

    let batch = diagnose_cloud_base_and_levels_batch_with_constants(
        &p,
        &t,
        &q,
        &ql,
        &qi,
        &cc,
        &geom,
        nlev,
        ncol,
        Some(&conv_base),
        None,
        None,
    )
    .unwrap();

    // Col 0: stratiform base at k=4 (1500m), convective 1200m -> min = 1200m; ceiling (>0.5) at k=2 (5500m)
    assert!((batch.cbase_m[0] - 1200.0).abs() < 1e-12);
    assert!((batch.ceiling_m[0] - 5500.0).abs() < 1e-12);
    assert!(batch.zero_deg_level_m[0] > 1500.0 && batch.zero_deg_level_m[0] < 3000.0);
    assert!(batch.minus10_deg_level_m[0] > 3000.0 && batch.minus10_deg_level_m[0] < 5500.0);
    assert!(
        batch.twetb_0c_level_m[0] > 0.0 && batch.twetb_0c_level_m[0] < batch.zero_deg_level_m[0]
    );
    assert!(
        batch.twetb_1c_level_m[0] > 0.0 && batch.twetb_1c_level_m[0] < batch.twetb_0c_level_m[0]
    );

    // Col 1: clear sky -> 25000 m, all level crossings 0.0 m
    assert_eq!(batch.cbase_m[1], 25_000.0);
    assert_eq!(batch.ceiling_m[1], 25_000.0);
    assert_eq!(batch.zero_deg_level_m[1], 0.0);
    assert_eq!(batch.minus10_deg_level_m[1], 0.0);

    // Bottom-up streaming chunked parity
    let mut acc = StreamingCloudBaseAccumulator::new(nlev, ncol, None, None)
        .unwrap()
        .with_convective_base(&conv_base)
        .unwrap();
    assert_eq!(acc.direction(), StreamDirection::BottomUp);
    for (ks, ke) in [(3, 6), (0, 3)] {
        acc.feed_chunk(
            &p[ks * ncol..ke * ncol],
            &t[ks * ncol..ke * ncol],
            &q[ks * ncol..ke * ncol],
            &ql[ks * ncol..ke * ncol],
            &qi[ks * ncol..ke * ncol],
            &cc[ks * ncol..ke * ncol],
            &geom[ks * ncol..ke * ncol],
            ks,
            ke,
        )
        .unwrap();
    }
    let streamed = acc.finalize_with_consume(true).unwrap();
    assert_eq!(batch, streamed);
}

#[test]
fn precip_type_wmo_codes_match_diag_clouds() {
    let fplcl = [0.0, 1.0e-4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let fplcn = [0.0; 8];
    let fplsl = [0.0, 1.0e-4, 5.0e-5, 1.0e-5, 0.0, 8.0e-5, 3.0e-5, 8.0e-5];
    let fplsn = [0.0, 0.0, 5.0e-5, 9.0e-5, 1.0e-4, 2.0e-5, 7.0e-5, 2.0e-5];
    let rf_top = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.9];
    let t2m = [280.0, 280.0, 275.0, 275.0, 270.0, 270.0, 270.0, 270.0];
    let res = diagnose_precip_type_batch_with_constants(
        &fplcl, &fplcn, &fplsl, &fplsn, &rf_top, &t2m, None, None,
    )
    .unwrap();
    assert_eq!(res.precip_type, vec![0, 1, 7, 6, 5, 12, 8, 3]);
    assert_eq!(res.freezing_rain_flux[0], 0.0);
    assert_eq!(res.freezing_rain_flux[1], 0.0);
    assert!((res.freezing_rain_flux[5] - 8.0e-5).abs() < 1e-15);
    assert!((res.freezing_rain_flux[7] - 8.0e-5).abs() < 1e-15);
}

#[test]
fn radvis_obsfit_ifsrad_and_aerosol_model_consistency() {
    let p = vec![101_325.0_f64; 5];
    let t = vec![283.15_f64; 5];
    // clear, mist-ish aerosol, fog liquid, dense liquid fog, snow/rain
    let ql = vec![0.0, 0.0, 8.0e-5, 5.0e-4, 0.0];
    let qi = vec![0.0, 0.0, 0.0, 0.0, 0.0];
    let qr = vec![0.0, 0.0, 0.0, 0.0, 2.0e-4];
    let qs = vec![0.0, 0.0, 0.0, 0.0, 1.5e-4];
    let aer = vec![0.0, 6.0e-4, 0.0, 0.0, 0.0];

    let obs = diagnose_visibility_batch_with_constants(
        &p,
        &t,
        &ql,
        &qi,
        &qr,
        &qs,
        Some(&aer),
        VisibilityAlgorithm::ObsFit,
        None,
        None,
    )
    .unwrap();
    assert!((obs.vis_all[0] - 1.0e5).abs() < 1e-9);
    assert_eq!(obs.vis_regime[0], 0);
    assert_eq!(obs.vis_regime[1], 1); // Rayleigh + 6e-4 -> ~6121 m -> mist_haze
    assert!(obs.vis_all[2] < 1000.0 && obs.vis_all[2] > 200.0);
    assert_eq!(obs.vis_regime[2], 2);
    assert!(obs.vis_all[3] < 200.0);
    assert_eq!(obs.vis_regime[3], 3);
    assert!(obs.ext_hydrometeor[4] > 0.0);

    let ifs = diagnose_visibility_batch_with_constants(
        &p,
        &t,
        &ql,
        &qi,
        &qr,
        &qs,
        Some(&aer),
        VisibilityAlgorithm::IfsRad,
        None,
        None,
    )
    .unwrap();
    assert!((ifs.vis_all[0] - 1.0e5).abs() < 1e-9);
    assert!(ifs.vis_all[3] < 500.0);
    assert!((ifs.vis_aer[1] - obs.vis_aer[1]).abs() < 1e-12);

    // ZeroAerosolExtinction matches aer_ext = None
    let rh = vec![0.8; 5];
    let mass = vec![1.0e-6; 5];
    let zero_mod = diagnose_visibility_with_aerosol_model_batch_with_constants(
        &p,
        &t,
        &ql,
        &qi,
        &qr,
        &qs,
        &rh,
        &mass,
        VisibilityAlgorithm::ObsFit,
        &ZeroAerosolExtinction,
        None,
        None,
    )
    .unwrap();
    let none_aer = diagnose_visibility_batch_with_constants(
        &p,
        &t,
        &ql,
        &qi,
        &qr,
        &qs,
        None,
        VisibilityAlgorithm::ObsFit,
        None,
        None,
    )
    .unwrap();
    assert_eq!(zero_mod.vis_all, none_aer.vis_all);

    let custom_aer = ConstAerosolExt(400.0);
    let mod_res = diagnose_visibility_with_aerosol_model_batch_with_constants(
        &p,
        &t,
        &ql,
        &qi,
        &qr,
        &qs,
        &rh,
        &mass,
        VisibilityAlgorithm::ObsFit,
        &custom_aer,
        None,
        None,
    )
    .unwrap();
    assert!(mod_res.vis_aer[0] < 1.0e5);
    let concrete_res = diagnose_visibility_with_concrete_aerosol_model_batch_with_constants(
        &p,
        &t,
        &ql,
        &qi,
        &qr,
        &qs,
        &rh,
        &mass,
        VisibilityAlgorithm::ObsFit,
        &custom_aer,
        None,
        None,
    )
    .unwrap();
    assert_eq!(concrete_res, mod_res);
}

#[test]
fn sea_fog_four_layer_regimes_and_streaming_parity() {
    let nlev = 5usize;
    let ncol = 5usize;
    // Regimes:
    // col 0: none (clear, dry, vis = 100 km)
    // col 1: mist_haze (vis ~ 5 km via aerosol, dry, no BL stratus)
    // col 2: advection_cooling_sea_fog (dense sfc fog, T_sfc > SST)
    // col 3: steam_evaporation_sea_fog (dense sfc fog, T_sfc < SST)
    // col 4: lifted_marine_stratus (clear sfc, cloud base at 250 m <= 500 m, EIS > 0)
    let z = [2_500.0, 1_200.0, 500.0, 250.0, 20.0];
    let p_col = [75_000.0, 88_000.0, 95_500.0, 98_400.0, 101_000.0];
    let ph_col = [70_000.0, 81_500.0, 91_750.0, 96_950.0, 99_700.0, 101_200.0];

    let mut t = vec![0.0_f64; nlev * ncol];
    let mut q = vec![0.0_f64; nlev * ncol];
    let mut p = vec![0.0_f64; nlev * ncol];
    let mut geom = vec![0.0_f64; nlev * ncol];
    let mut ql = vec![0.0_f64; nlev * ncol];
    let qi = vec![0.0_f64; nlev * ncol];
    let qr = vec![0.0_f64; nlev * ncol];
    let qs = vec![0.0_f64; nlev * ncol];
    let mut cc = vec![0.0_f64; nlev * ncol];
    let mut p_half = vec![0.0_f64; (nlev + 1) * ncol];

    for k in 0..nlev {
        for j in 0..ncol {
            let idx = k * ncol + j;
            p[idx] = p_col[k];
            geom[idx] = z[k] * RG;
            t[idx] = 286.0 - 0.005 * z[k];
            q[idx] = 5.0e-3;
        }
    }
    for k in 0..=nlev {
        for j in 0..ncol {
            p_half[k * ncol + j] = ph_col[k];
        }
    }

    // Col 2 & 3: surface fog
    for j in [2usize, 3usize] {
        for k in [3usize, 4usize] {
            ql[k * ncol + j] = 3.5e-4;
            cc[k * ncol + j] = 0.95;
            q[k * ncol + j] = 9.5e-3;
        }
    }
    // Col 4: lifted marine stratus at k=2..=3 (250..500 m), clear at k=4 (20 m)
    for k in [2usize, 3usize] {
        ql[k * ncol + 4] = 2.0e-4;
        cc[k * ncol + 4] = 0.8;
    }

    let sst = vec![286.0, 286.0, 282.0, 291.0, 285.0];
    let aer_ext_sfc = vec![0.0, 7.0e-4, 0.0, 0.0, 0.0];
    let eis = vec![2.0, 2.0, 6.0, -1.0, 7.5];

    let batch = diagnose_sea_fog_batch_with_constants(
        &t,
        &q,
        &p,
        &geom,
        &ql,
        &qi,
        &qr,
        &qs,
        &cc,
        nlev,
        ncol,
        Some(&p_half),
        Some(&sst),
        Some(&aer_ext_sfc),
        Some(&eis),
        VisibilityAlgorithm::ObsFit,
        None,
        None,
        None,
    )
    .unwrap();

    assert_eq!(batch.sea_fog_regime, vec![0, 1, 2, 3, 4]);
    assert!(batch.fog_lwp_kg_m2[2] > 0.0);
    assert!((batch.fog_base_z_m[2] - 20.0).abs() < 1e-12);
    assert!((batch.fog_top_z_m[2] - 250.0).abs() < 1e-12);
    assert!((batch.fog_depth_m[2] - 230.0).abs() < 1e-12);
    assert!((batch.fog_base_z_m[4] - 250.0).abs() < 1e-12);
    assert!((batch.fog_top_z_m[4] - 500.0).abs() < 1e-12);
    assert!(batch.t_sfc_minus_sst_k[2] > 0.0);
    assert!(batch.t_sfc_minus_sst_k[3] < 0.0);
    assert!(batch.fog_base_z_m[0].is_nan());
    assert_eq!(batch.fog_depth_m[0], 0.0);

    // Build explicit dp slice for streaming parity
    let mut dp = vec![0.0_f64; nlev * ncol];
    for k in 0..nlev {
        for j in 0..ncol {
            dp[k * ncol + j] = p_half[(k + 1) * ncol + j] - p_half[k * ncol + j];
        }
    }
    let mut acc =
        StreamingSeaFogAccumulator::new(nlev, ncol, VisibilityAlgorithm::ObsFit, None, None, None)
            .unwrap()
            .with_surface_context(Some(&sst), Some(&aer_ext_sfc), Some(&eis))
            .unwrap();
    assert_eq!(acc.direction(), StreamDirection::BottomUp);
    acc.feed_chunk(
        &t[3 * ncol..5 * ncol],
        &q[3 * ncol..5 * ncol],
        &p[3 * ncol..5 * ncol],
        &geom[3 * ncol..5 * ncol],
        &ql[3 * ncol..5 * ncol],
        &qi[3 * ncol..5 * ncol],
        &qr[3 * ncol..5 * ncol],
        &qs[3 * ncol..5 * ncol],
        &cc[3 * ncol..5 * ncol],
        Some(&dp[3 * ncol..5 * ncol]),
        3,
        5,
    )
    .unwrap();
    let early_done = acc
        .feed_chunk(
            &t[0..3 * ncol],
            &q[0..3 * ncol],
            &p[0..3 * ncol],
            &geom[0..3 * ncol],
            &ql[0..3 * ncol],
            &qi[0..3 * ncol],
            &qr[0..3 * ncol],
            &qs[0..3 * ncol],
            &cc[0..3 * ncol],
            Some(&dp[0..3 * ncol]),
            0,
            3,
        )
        .unwrap();
    assert!(early_done);
    let streamed = acc.finalize_with_consume(true).unwrap();
    let assert_nan_eq = |a: &[f64], b: &[f64]| {
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b.iter()) {
            assert!((x.is_nan() && y.is_nan()) || x == y, "{x} != {y}");
        }
    };
    assert_nan_eq(&batch.vis_all_sfc, &streamed.vis_all_sfc);
    assert_nan_eq(&batch.vis_cld_sfc, &streamed.vis_cld_sfc);
    assert_nan_eq(&batch.ql_sfc, &streamed.ql_sfc);
    assert_nan_eq(&batch.cc_sfc, &streamed.cc_sfc);
    assert_nan_eq(&batch.fog_base_z_m, &streamed.fog_base_z_m);
    assert_nan_eq(&batch.fog_top_z_m, &streamed.fog_top_z_m);
    assert_nan_eq(&batch.fog_depth_m, &streamed.fog_depth_m);
    assert_nan_eq(&batch.fog_lwp_kg_m2, &streamed.fog_lwp_kg_m2);
    assert_nan_eq(&batch.rh_sfc, &streamed.rh_sfc);
    assert_nan_eq(&batch.t_td_sfc_k, &streamed.t_td_sfc_k);
    assert_nan_eq(&batch.t_sfc_minus_sst_k, &streamed.t_sfc_minus_sst_k);
    assert_eq!(batch.sea_fog_regime, streamed.sea_fog_regime);
}

#[test]
fn f32_and_parallel_threshold_tiled_consistency() {
    let ncol = PAR_WORK_THRESHOLD + 64;
    let p_f32 = vec![101_325.0_f32; ncol];
    let t_f32 = vec![280.0_f32; ncol];
    let ql_f32 = vec![2.5e-4_f32; ncol];
    let zero_f32 = vec![0.0_f32; ncol];
    let res = diagnose_visibility_batch_with_constants(
        &p_f32,
        &t_f32,
        &ql_f32,
        &zero_f32,
        &zero_f32,
        &zero_f32,
        None,
        VisibilityAlgorithm::ObsFit,
        None,
        None,
    )
    .unwrap();
    assert_eq!(res.vis_all.len(), ncol);
    assert_eq!(res.vis_all[0], res.vis_all[ncol - 1]);
    assert!(res.vis_all[0] < 200.0);
    assert_eq!(res.vis_regime[0], 3);

    // Dimension mismatch rejects cleanly
    assert!(diagnose_precip_type_batch_with_constants(
        &zero_f32,
        &zero_f32[..10],
        &zero_f32,
        &zero_f32,
        &zero_f32,
        &t_f32,
        None,
        None,
    )
    .is_err());
}

#[test]
fn custom_cloud_fog_constants_contrast_and_inversion_crossing() {
    let custom_cf = CloudFogConstants {
        contrast_threshold: 0.05,
        rbase0_m: 18_000.0,
        ..CloudFogConstants::default()
    };
    let p = [101_325.0_f64];
    let t = [285.0_f64];
    let z = [0.0_f64];
    let vis_custom = diagnose_visibility_batch_with_constants(
        &p,
        &t,
        &z,
        &z,
        &z,
        &z,
        None,
        VisibilityAlgorithm::ObsFit,
        None,
        Some(&custom_cf),
    )
    .unwrap();
    // Clean air with custom contrast threshold still hits rayleigh_vis_max_m = 100_000 m
    assert!((vis_custom.vis_all[0] - 1.0e5).abs() < 1e-8);

    // Double 0C crossing (inversion: warm near sfc, cold layer, warm aloft, cold aloft)
    let p_col = [20_000.0, 50_000.0, 70_000.0, 85_000.0, 95_000.0, 100_000.0];
    let t_col = [240.0, 265.0, 276.0, 270.0, 275.0, 280.0];
    let q_col = [1.0e-4, 5.0e-4, 2.0e-3, 2.0e-3, 3.0e-3, 4.0e-3];
    let zero_col = [0.0; 6];
    let geom_col = [
        12_000.0 * RG,
        5_500.0 * RG,
        3_000.0 * RG,
        1_500.0 * RG,
        500.0 * RG,
        10.0 * RG,
    ];
    let cb = diagnose_cloud_base_and_levels_batch_with_constants(
        &p_col,
        &t_col,
        &q_col,
        &zero_col,
        &zero_col,
        &zero_col,
        &geom_col,
        6,
        1,
        None,
        None,
        Some(&custom_cf),
    )
    .unwrap();
    assert_eq!(cb.cbase_m[0], 18_000.0);
    // Second 0C crossing is between k=2 (3000 m, 276 K) and k=1 (5500 m, 265 K)
    assert!(cb.zero_deg_level_m[0] > 3000.0 && cb.zero_deg_level_m[0] < 5500.0);
}

#[test]
fn fpicing_constants_validation_and_defaults() {
    let def = IcingConstants::default();
    assert!(def.is_default());
    assert!(def.validate().is_ok());
    assert_eq!(def.t_zero_c_k, 273.15);
    assert_eq!(def.t1_c, 0.0);
    assert_eq!(def.t2_c, -5.0);
    assert_eq!(def.t3_c, -15.0);
    assert_eq!(def.t4_c, -21.0);
    assert_eq!(def.rh_min_pct, 80.0);
    assert_eq!(def.eps_c, 1.0e-6);
    assert_eq!(def.max_raw_index, 10.0);
    assert_eq!(def.output_scale, 10.0);

    let modified = IcingConstants {
        rh_min_pct: 75.0,
        ..def
    };
    assert!(!modified.is_default());
    assert!(modified.validate().is_ok());

    for invalid in [
        IcingConstants {
            t_zero_c_k: 0.0,
            ..def
        },
        IcingConstants {
            t_zero_c_k: f64::NAN,
            ..def
        },
        IcingConstants {
            t1_c: -5.0,
            t2_c: -5.0,
            ..def
        },
        IcingConstants {
            t2_c: -16.0,
            t3_c: -15.0,
            ..def
        },
        IcingConstants {
            t3_c: -22.0,
            t4_c: -21.0,
            ..def
        },
        IcingConstants {
            eps_c: -1.0e-9,
            ..def
        },
        IcingConstants {
            max_raw_index: 0.0,
            ..def
        },
        IcingConstants {
            output_scale: -1.0,
            ..def
        },
        IcingConstants {
            gamma1: f64::INFINITY,
            ..def
        },
    ] {
        assert!(invalid.validate().is_err());
    }
}

#[test]
fn fpicing_three_bands_boundaries_rh_percent_nan_and_custom() {
    let c = IcingConstants::default();

    // All 3 temperature bands (interior points, rh in fraction [0, 1])
    assert!((icing_index_point_with(270.65, 0.90, false, &c) - 50.0).abs() < 1e-12); // -2.5 C, RH 90%
    assert!((icing_index_point_with(263.15, 0.90, false, &c) - 50.0).abs() < 1e-12); // -10 C, RH 90%
    assert!((icing_index_point_with(255.15, 1.00, false, &c) - 40.0).abs() < 1e-12); // -18 C, RH 100%

    // Exact boundaries: 0 C, -5 C, -5 - 1e-6 C, -15 C, -21 C, RH=80%
    assert!((icing_index_point_with(273.15, 1.00, false, &c) - 80.0).abs() < 1e-12); // 0 C
    assert_eq!(
        icing_index_point_with(273.15 + 1.0e-6, 1.00, false, &c),
        0.0
    ); // > 0 C
    assert!((icing_index_point_with(268.15, 0.90, false, &c) - 60.0).abs() < 1e-12); // -5 C (band 1)
    assert_eq!(
        icing_index_point_with(268.15 - 0.5e-6, 0.90, false, &c),
        0.0
    ); // inside eps_c guard gap
       // At -5 - 1e-6 C (accounting for 273.15 f64 representation via next_down and small t_zero_c_k)
    let t_b2_edge = (273.15_f64 - 5.0 - 1.0e-6).next_down();
    assert!((icing_index_point_with(t_b2_edge, 0.90, false, &c) - 60.0).abs() < 1e-4);
    let exact_edge_c = IcingConstants {
        t_zero_c_k: 1.0e-12,
        ..c
    };
    let t_exact_b2 = 1.0e-12 - 5.0 - 1.0e-6;
    assert!((icing_index_point_with(t_exact_b2, 0.90, false, &exact_edge_c) - 60.0).abs() < 1e-4);

    assert!((icing_index_point_with(258.15, 1.00, false, &c) - 80.0).abs() < 1e-12); // -15 C (band 2)
    let t_b3_edge = (273.15_f64 - 15.0 - 1.0e-6).next_down();
    assert!((icing_index_point_with(t_b3_edge, 1.00, false, &c) - 80.0).abs() < 1e-3);
    assert!((icing_index_point_with(273.15 - 21.0, 1.05, false, &c) - 40.0).abs() < 1e-12); // -21 C (band 3)
    assert_eq!(icing_index_point_with(273.15 - 21.1, 1.05, false, &c), 0.0); // < -21 C

    // Exact RH=80% boundary and sub-threshold cutoff
    assert!((icing_index_point_with(268.15, 0.80, false, &c) - 20.0).abs() < 1e-12);
    assert!((icing_index_point_with(268.15, 80.0, true, &c) - 20.0).abs() < 1e-12);
    assert_eq!(icing_index_point_with(268.15, 79.9999, true, &c), 0.0);

    // Clamping to [0, 100]
    assert_eq!(icing_index_point_with(268.15, 1.10, false, &c), 100.0);
    assert_eq!(icing_index_point_with(253.15, 0.80, false, &c), 0.0);

    // Non-finite inputs propagate as NaN
    assert!(icing_index_point_with(f64::NAN, 0.90, false, &c).is_nan());
    assert!(icing_index_point_with(268.15, f64::NAN, false, &c).is_nan());
    assert!(icing_index_point_with(f64::INFINITY, 0.90, false, &c).is_nan());
    assert!(icing_index_point_with(268.15, f64::NEG_INFINITY, true, &c).is_nan());

    // Batch API: rh_in_percent parity, NaN propagation, and tiled parallel consistency
    let n = PAR_WORK_THRESHOLD + 64;
    let mut temps = vec![268.15_f64; n];
    let mut rhs_frac = vec![0.90_f64; n];
    temps[1] = 263.15;
    temps[2] = 255.15;
    rhs_frac[2] = 1.00;
    temps[3] = f64::NAN;
    let rhs_pct: Vec<f64> = rhs_frac.iter().map(|&r| r * 100.0).collect();

    let out_frac = diagnose_icing_batch_with_constants(&temps, &rhs_frac, false, None).unwrap();
    let out_pct = diagnose_icing_batch_with_constants(&temps, &rhs_pct, true, None).unwrap();
    assert_eq!(out_frac.len(), n);
    assert!((out_frac[0] - 60.0).abs() < 1e-12);
    assert!((out_frac[1] - 50.0).abs() < 1e-12);
    assert!((out_frac[2] - 40.0).abs() < 1e-12);
    assert!(out_frac[3].is_nan());
    assert!((out_frac[n - 1] - 60.0).abs() < 1e-12);
    for (a, b) in out_frac.iter().zip(out_pct.iter()) {
        assert!((a.is_nan() && b.is_nan()) || (a - b).abs() < 1e-12);
    }

    // f32 batch & length mismatch
    let temps_f32 = vec![268.15_f32, 263.15_f32];
    let rhs_f32 = vec![0.90_f32, 0.90_f32];
    let out_f32 = diagnose_icing_batch_with_constants(&temps_f32, &rhs_f32, false, None).unwrap();
    assert!((out_f32[0] - 60.0_f32).abs() < 1e-3);
    assert!((out_f32[1] - 50.0_f32).abs() < 1e-3);
    assert!(diagnose_icing_batch_with_constants(&temps_f32, &rhs_f32[..1], false, None).is_err());

    // Custom IcingConstants
    let custom = IcingConstants {
        rh_min_pct: 70.0,
        eps_c: 0.0,
        max_raw_index: 5.0,
        output_scale: 20.0,
        ..c
    };
    let custom_out =
        diagnose_icing_batch_with_constants(&[268.15, 270.65], &[0.90, 0.75], false, Some(&custom))
            .unwrap();
    // At -5 C, 90%: raw=6.0 -> clamped to max_raw_index=5.0 -> * 20.0 = 100.0
    assert!((custom_out[0] - 100.0).abs() < 1e-12);
    // At -2.5 C, 75%: raw = -0.4*(-2.5) + 0.4*75 - 32 = 1 + 30 - 32 = -1.0 -> clamped to 0.0
    assert_eq!(custom_out[1], 0.0);

    // Invalid custom IcingConstants rejected
    let invalid = IcingConstants {
        max_raw_index: -1.0,
        ..c
    };
    assert!(
        diagnose_icing_batch_with_constants(&[268.15], &[0.90], false, Some(&invalid)).is_err()
    );
}

#[test]
fn cloud_fog_new_constants_validation_and_sensitivity() {
    let def = CloudFogConstants::default();
    assert!(def.is_default());
    assert!(def.validate().is_ok());
    assert_eq!(def.decolat1_intercept_km, 2.899);
    assert_eq!(def.zlogneta, 3.912023_f64);

    // Invalid bounds rejected
    for bad in [
        CloudFogConstants {
            decolat1_intercept_km: 0.0,
            ..def
        },
        CloudFogConstants {
            decolat1_slope_km_deg: -0.01,
            ..def
        },
        CloudFogConstants {
            rcadecor_km: -1.0,
            ..def
        },
        CloudFogConstants {
            rcbdecor_km: -0.1,
            ..def
        },
        CloudFogConstants { ztw1: 0.0, ..def },
        CloudFogConstants { ztw3: 0.0, ..def },
        CloudFogConstants {
            zlogneta: 0.0,
            ..def
        },
        CloudFogConstants {
            ifsrad_k_liq: 0.0,
            ..def
        },
    ] {
        assert!(bad.validate().is_err());
    }

    // Decorr length modes respond to new constants
    let custom_cf = CloudFogConstants {
        decolat1_intercept_km: 3.5,
        decolat1_slope_km_deg: 0.04,
        rcadecor_km: 1.2,
        rcbdecor_km: 2.8,
        ztw1: 2.0,
        ztw2: 0.03,
        ztw3: 0.65,
        ztw4: 0.04,
        ztw5: 0.65,
        zlogneta: 3.0,
        ifsrad_k_liq: 2.0,
        ifsrad_k_ice: 1.5,
        ifsrad_k_rain: 0.4,
        ifsrad_k_snow: 0.6,
        ..def
    };
    let rc_custom = ResolvedCloudFogConstants::new(custom_cf).unwrap();
    let src_custom = CustomCloudFog(rc_custom);
    let def_cf = default_custom_cloud_fog();
    let def_tc = default_custom_thermo();
    assert_ne!(
        eval_decorr_len_km(0.5, DecorrLatMode::LinearLat, &def_cf),
        eval_decorr_len_km(0.5, DecorrLatMode::LinearLat, &src_custom),
    );
    assert_ne!(
        eval_decorr_len_km(0.5, DecorrLatMode::CosineSqLat, &def_cf),
        eval_decorr_len_km(0.5, DecorrLatMode::CosineSqLat, &src_custom),
    );
    assert_ne!(
        eval_diag_clouds_twetb_c(95_000.0, 275.0, 0.004, &def_tc, &def_cf),
        eval_diag_clouds_twetb_c(95_000.0, 275.0, 0.004, &def_tc, &src_custom),
    );
    // Rayleigh + IFS radiation extinction reflect zlogneta & ifsrad_k_*
    assert_ne!(rc_custom.zrayext, DefaultCloudFog.zrayext());
    assert_ne!(
        rc_custom.obsfit_liq_prefactor,
        DefaultCloudFog.obsfit_liq_prefactor()
    );
    assert_eq!(rc_custom.ifsrad_k_liq, 2.0);
    assert_eq!(rc_custom.ifsrad_k_snow, 0.6);
}

#[test]
fn clouds_fog_nan_propagation() {
    let nan = f64::NAN;

    // 1. All 4 cloud overlap schemes must propagate NaN cloud fraction.
    let p_half = [10000.0, 30000.0, 70000.0, 100000.0];
    let p_mid = [20000.0, 50000.0, 85000.0];
    let t_cc = [230.0, 260.0, 285.0];
    let cc_nan = [0.2, nan, 0.3];
    for scheme in [
        CloudOverlapScheme::MaximumRandom,
        CloudOverlapScheme::Maximum,
        CloudOverlapScheme::Random,
        CloudOverlapScheme::GeneralizedExponential,
    ] {
        let out = diagnose_cloud_cover_batch_with_constants(
            &p_half,
            &cc_nan,
            3,
            1,
            scheme,
            DecorrLatMode::Constant,
            Some(&p_mid),
            Some(&t_cc),
            None,
            None,
            None,
        )
        .unwrap();
        assert!(out.tcc[0].is_nan(), "{scheme:?} swallowed NaN in tcc");
    }

    // Overcast layer immediately followed by NaN must still propagate NaN.
    for scheme in [
        CloudOverlapScheme::MaximumRandom,
        CloudOverlapScheme::GeneralizedExponential,
    ] {
        let out_ov = diagnose_cloud_cover_batch_with_constants(
            &[10000.0, 50000.0, 100000.0],
            &[1.0, nan],
            2,
            1,
            scheme,
            DecorrLatMode::Constant,
            Some(&[25000.0, 75000.0]),
            Some(&[230.0, 275.0]),
            None,
            None,
            None,
        )
        .unwrap();
        assert!(
            out_ov.tcc[0].is_nan(),
            "{scheme:?} overcast->NaN swallowed NaN"
        );
    }

    // 2. Cloud base accumulator with convective_base = NaN must yield NaN cbase_m.
    let mut cb = StreamingCloudBaseAccumulator::<f64>::new(3, 1, None, None)
        .unwrap()
        .with_convective_base(&[nan])
        .unwrap();
    cb.feed_chunk(
        &[70000.0, 85000.0, 99000.0],
        &[270.0, 282.0, 290.0],
        &[0.002, 0.006, 0.010],
        &[0.0, 1e-4, 0.0],
        &[0.0, 0.0, 0.0],
        &[0.0, 0.5, 0.0],
        &[3000.0 * RG, 1500.0 * RG, 100.0 * RG],
        0,
        3,
    )
    .unwrap();
    assert!(cb.finalize().unwrap().cbase_m[0].is_nan());

    // 3. Sea-fog LWP with ql = NaN propagates NaN to lwp_kg_m2.
    let fog = diagnose_sea_fog_batch_with_constants(
        &[280.0, 281.0, 282.0],
        &[0.006, 0.0065, 0.007],
        &[97000.0, 99000.0, 101000.0],
        &[300.0 * RG, 120.0 * RG, 10.0 * RG],
        &[0.0, nan, 1e-4],
        &[0.0, 0.0, 0.0],
        &[0.0, 0.0, 0.0],
        &[0.0, 0.0, 0.0],
        &[0.0, 0.8, 0.8],
        3,
        1,
        None,
        None,
        None,
        None,
        VisibilityAlgorithm::ObsFit,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(fog.fog_lwp_kg_m2[0].is_nan());

    // 4. Icing index NaN propagation for T and RH.
    let icing =
        diagnose_icing_batch_with_constants(&[nan, 268.15, 268.15], &[0.9, nan, 0.9], false, None)
            .unwrap();
    assert!(icing[0].is_nan());
    assert!(icing[1].is_nan());
    assert!(icing[2] > 0.0);
}

#[test]
fn sea_fog_td_dep_respects_moist_es_triple_point_override() {
    let mc_alt = MoistThermoConstants {
        es_triple_point: 700.0,
        ..MoistThermoConstants::default()
    };
    let fog_def = diagnose_sea_fog_batch_with_constants(
        &[277.0, 279.0, 281.0, 282.0],
        &[0.005; 4],
        &[82500.0, 87500.0, 92500.0, 97500.0],
        &[1500.0 * RG, 1000.0 * RG, 550.0 * RG, 150.0 * RG],
        &[1.0e-4; 4],
        &[0.0; 4],
        &[0.0; 4],
        &[0.0; 4],
        &[0.5; 4],
        4,
        1,
        None,
        None,
        None,
        None,
        VisibilityAlgorithm::ObsFit,
        None,
        None,
        None,
    )
    .unwrap();
    let fog_alt = diagnose_sea_fog_batch_with_constants(
        &[277.0, 279.0, 281.0, 282.0],
        &[0.005; 4],
        &[82500.0, 87500.0, 92500.0, 97500.0],
        &[1500.0 * RG, 1000.0 * RG, 550.0 * RG, 150.0 * RG],
        &[1.0e-4; 4],
        &[0.0; 4],
        &[0.0; 4],
        &[0.0; 4],
        &[0.5; 4],
        4,
        1,
        None,
        None,
        None,
        None,
        VisibilityAlgorithm::ObsFit,
        None,
        Some(&mc_alt),
        None,
    )
    .unwrap();
    assert_ne!(fog_alt.t_td_sfc_k, fog_def.t_td_sfc_k);
}

#[test]
fn sea_fog_nan_poisoning_no_dp_lwp_and_wmo_rh_continuity() {
    let nan = f64::NAN;

    // 1. Disconnected fog layers across a NaN level must NOT bridge, and non-foggy elevated stratus
    // poisoned by NaN in ql/cc/z/rho must poison geometry & LWP and never stay regime=4.
    // Col 0: zk=NaN between two foggy layers (k=2 and k=4); Col 1: lifted stratus k=3, cck=NaN k=2;
    // Col 2: lifted stratus k=3, pk=0 at k=2 (rho_k=NaN); Col 3: lifted stratus k=3, qlk=NaN at k=2.
    let nlev = 5usize;
    let ncol = 4usize;
    let z = [2_500.0, 1_200.0, 500.0, 250.0, 20.0];
    let p_col = [75_000.0, 88_000.0, 95_500.0, 98_400.0, 101_000.0];
    let mut t = vec![285.0_f64; nlev * ncol];
    let mut q = vec![5.0e-3_f64; nlev * ncol];
    let mut p = vec![0.0_f64; nlev * ncol];
    let mut geom = vec![0.0_f64; nlev * ncol];
    let mut ql = vec![0.0_f64; nlev * ncol];
    let zero = vec![0.0_f64; nlev * ncol];
    let mut cc = vec![0.0_f64; nlev * ncol];
    for k in 0..nlev {
        for j in 0..ncol {
            let idx = k * ncol + j;
            p[idx] = p_col[k];
            geom[idx] = z[k] * RG;
            t[idx] = 286.0 - 0.005 * z[k];
        }
    }
    // Col 0: surface fog + upper layer separated by NaN at k=3
    ql[4 * ncol] = 3.0e-4;
    cc[4 * ncol] = 0.9;
    q[4 * ncol] = 9.5e-3;
    geom[3 * ncol] = nan;
    ql[2 * ncol] = 3.0e-4;
    cc[2 * ncol] = 0.9;

    // Cols 1, 2, 3: clear sfc, elevated stratus at k=3, poisoned at k=2
    for j in 1..4 {
        ql[3 * ncol + j] = 2.0e-4;
        cc[3 * ncol + j] = 0.8;
    }
    cc[2 * ncol + 1] = nan;
    p[2 * ncol + 2] = 0.0;
    ql[2 * ncol + 3] = nan;

    let eis = vec![6.0; ncol];
    let mono = diagnose_sea_fog_batch_with_constants(
        &t,
        &q,
        &p,
        &geom,
        &ql,
        &zero,
        &zero,
        &zero,
        &cc,
        nlev,
        ncol,
        None,
        None,
        None,
        Some(&eis),
        VisibilityAlgorithm::ObsFit,
        None,
        None,
        None,
    )
    .unwrap();
    for j in 0..ncol {
        assert!(mono.fog_base_z_m[j].is_nan(), "col {j} base should be NaN");
        assert!(mono.fog_top_z_m[j].is_nan(), "col {j} top should be NaN");
        assert!(mono.fog_depth_m[j].is_nan(), "col {j} depth should be NaN");
        assert!(mono.fog_lwp_kg_m2[j].is_nan(), "col {j} lwp should be NaN");
    }
    // Poisoned non-foggy columns must NOT stay finite regime=4 (elevated_stratus).
    for j in 1..4 {
        assert_ne!(mono.sea_fog_regime[j], 4);
        assert_eq!(mono.sea_fog_regime[j], 0);
    }

    // 2. DpSlice::None lowest-layer [0, z[nlev-1]] LWP: single-level & multi-level streaming parity
    let single = diagnose_sea_fog_batch_with_constants(
        &[285.0],
        &[0.01],
        &[101_000.0],
        &[20.0 * RG],
        &[3.0e-4],
        &[0.0],
        &[0.0],
        &[0.0],
        &[0.9],
        1,
        1,
        None,
        None,
        None,
        None,
        VisibilityAlgorithm::ObsFit,
        None,
        None,
        None,
    )
    .unwrap();
    let expected_rho = 101_000.0 / (DefaultThermo.rd() * 285.0);
    let expected_sfc_lwp = 3.0e-4 * expected_rho * 20.0;
    assert!((single.fog_lwp_kg_m2[0] - expected_sfc_lwp).abs() < 1.0e-12);

    // Multi-level no-dp monolithic vs chunked streaming parity (including NaN column)
    let mut acc =
        StreamingSeaFogAccumulator::new(nlev, ncol, VisibilityAlgorithm::ObsFit, None, None, None)
            .unwrap()
            .with_surface_context(None, None, Some(&eis))
            .unwrap();
    for (ks, ke) in [(4, 5), (2, 4), (0, 2)] {
        acc.feed_chunk(
            &t[ks * ncol..ke * ncol],
            &q[ks * ncol..ke * ncol],
            &p[ks * ncol..ke * ncol],
            &geom[ks * ncol..ke * ncol],
            &ql[ks * ncol..ke * ncol],
            &zero[ks * ncol..ke * ncol],
            &zero[ks * ncol..ke * ncol],
            &zero[ks * ncol..ke * ncol],
            &cc[ks * ncol..ke * ncol],
            None,
            ks,
            ke,
        )
        .unwrap();
    }
    let streamed = acc.finalize_with_consume(true).unwrap();
    assert_eq!(mono.sea_fog_regime, streamed.sea_fog_regime);
    for j in 0..ncol {
        assert!(
            (mono.fog_lwp_kg_m2[j].is_nan() && streamed.fog_lwp_kg_m2[j].is_nan())
                || (mono.fog_lwp_kg_m2[j] - streamed.fog_lwp_kg_m2[j]).abs() < 1e-14
        );
    }

    // 3. sst = NaN must behave identically to omitted sst (missing-SST mode).
    let t_s = [277.0, 279.0, 281.0, 284.0];
    let q_s = [4.0e-3, 4.0e-3, 5.0e-3, 1.05e-2];
    let p_s = [80_000.0, 88_000.0, 95_000.0, 101_000.0];
    let g_s = [2_100.0 * RG, 1_100.0 * RG, 300.0 * RG, 20.0 * RG];
    // Col 0: foggy sfc; Col 1: lifted stratus; Col 2: mist; Col 3: clear
    let t_b: Vec<f64> = (0..4)
        .flat_map(|k| [t_s[k], t_s[k], t_s[k], t_s[k]])
        .collect();
    let q_b: Vec<f64> = (0..4)
        .flat_map(|k| [q_s[k], 5.0e-3, 5.0e-3, 5.0e-3])
        .collect();
    let p_b: Vec<f64> = (0..4).flat_map(|k| [p_s[k]; 4]).collect();
    let g_b: Vec<f64> = (0..4).flat_map(|k| [g_s[k]; 4]).collect();
    let mut ql_b = vec![0.0; 16];
    let mut cc_b = vec![0.0; 16];
    ql_b[3 * 4] = 3.5e-4;
    cc_b[3 * 4] = 0.95;
    ql_b[2 * 4 + 1] = 2.0e-4;
    cc_b[2 * 4 + 1] = 0.8;
    let z_b = vec![0.0; 16];
    let aer_b = [0.0, 0.0, 7.0e-4, 0.0];
    let eis_b = [5.0; 4];
    let sst_none = diagnose_sea_fog_batch_with_constants(
        &t_b,
        &q_b,
        &p_b,
        &g_b,
        &ql_b,
        &z_b,
        &z_b,
        &z_b,
        &cc_b,
        4,
        4,
        None,
        None,
        Some(&aer_b),
        Some(&eis_b),
        VisibilityAlgorithm::ObsFit,
        None,
        None,
        None,
    )
    .unwrap();
    let sst_nan = diagnose_sea_fog_batch_with_constants(
        &t_b,
        &q_b,
        &p_b,
        &g_b,
        &ql_b,
        &z_b,
        &z_b,
        &z_b,
        &cc_b,
        4,
        4,
        None,
        Some(&[nan; 4]),
        Some(&aer_b),
        Some(&eis_b),
        VisibilityAlgorithm::ObsFit,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(sst_none.sea_fog_regime, vec![2, 4, 1, 0]);
    assert_eq!(sst_nan.sea_fog_regime, sst_none.sea_fog_regime);
    assert!(sst_nan.t_sfc_minus_sst_k.iter().all(|v| v.is_nan()));
    assert!(sst_none.t_sfc_minus_sst_k.iter().all(|v| v.is_nan()));

    // 4. WMO liquid-only saturation (FOG-2): continuous across 273.16 K and invalid t <= r4les -> (NaN, NaN)
    let def_tc = default_custom_thermo();
    let (rh_below, td_below) =
        eval_surface_rh_and_td_dep(273.159, 0.0038, 100_000.0, &def_tc, None);
    let (rh_above, td_above) =
        eval_surface_rh_and_td_dep(273.161, 0.0038, 100_000.0, &def_tc, None);
    assert!((rh_below - rh_above).abs() < 5.0e-4);
    assert!((td_below - td_above).abs() < 5.0e-3);
    // Just below freezing and near liquid saturation, td_dep must approach 0 continuously
    let (rh_cold, td_cold) = eval_surface_rh_and_td_dep(268.16, 0.0025, 100_000.0, &def_tc, None);
    assert!(rh_cold > 0.9 && td_cold >= 0.0 && td_cold < 2.0);
    let (rh_bad, td_bad) =
        eval_surface_rh_and_td_dep(def_tc.r4les(), 0.001, 100_000.0, &def_tc, None);
    assert!(rh_bad.is_nan() && td_bad.is_nan());
}

#[test]
fn cloud_cover_cloud_base_precip_radvis_hardening_and_vertical_ordering() {
    let nan = f64::NAN;

    // 1. CloudCover: p_sfc <= 0, p_sfc=NaN, ph_top=NaN poison all 4 bands across all 4 schemes,
    //    and GeneralizedExponential alpha=NaN with prev_cc=1.0 stays NaN.
    for scheme in [
        CloudOverlapScheme::MaximumRandom,
        CloudOverlapScheme::Maximum,
        CloudOverlapScheme::Random,
        CloudOverlapScheme::GeneralizedExponential,
    ] {
        let out_psfc = diagnose_cloud_cover_batch_with_constants(
            &[10_000.0_f64, 50_000.0, 0.0],
            &[0.3, 0.4],
            2,
            1,
            scheme,
            DecorrLatMode::Constant,
            Some(&[25_000.0, 75_000.0]),
            Some(&[230.0, 275.0]),
            None,
            None,
            None,
        )
        .unwrap();
        assert!(
            out_psfc.tcc[0].is_nan()
                && out_psfc.hcc[0].is_nan()
                && out_psfc.mcc[0].is_nan()
                && out_psfc.lcc[0].is_nan(),
            "{scheme:?} failed p_sfc=0 poison"
        );

        let out_phtop = diagnose_cloud_cover_batch_with_constants(
            &[10_000.0, nan, 100_000.0],
            &[0.3, 0.4],
            2,
            1,
            scheme,
            DecorrLatMode::Constant,
            Some(&[25_000.0, 75_000.0]),
            Some(&[230.0, 275.0]),
            None,
            None,
            None,
        )
        .unwrap();
        assert!(
            out_phtop.tcc[0].is_nan()
                && out_phtop.hcc[0].is_nan()
                && out_phtop.mcc[0].is_nan()
                && out_phtop.lcc[0].is_nan(),
            "{scheme:?} failed ph_top=NaN poison"
        );
    }

    let out_alpha_nan = diagnose_cloud_cover_batch_with_constants(
        &[10_000.0, 50_000.0, 100_000.0],
        &[1.0, 0.5],
        2,
        1,
        CloudOverlapScheme::GeneralizedExponential,
        DecorrLatMode::Constant,
        Some(&[25_000.0, nan]),
        Some(&[230.0, 275.0]),
        None,
        None,
        None,
    )
    .unwrap();
    assert!(out_alpha_nan.tcc[0].is_nan() && out_alpha_nan.mcc[0].is_nan());

    // 2. CloudBase: all-NaN column propagates NaN across all 6 outputs; k_glob=0 included when p[0] > twetb_p_min
    let cb_nan = diagnose_cloud_base_and_levels_batch_with_constants(
        &[nan, nan, nan],
        &[nan, nan, nan],
        &[nan, nan, nan],
        &[nan, nan, nan],
        &[nan, nan, nan],
        &[nan, nan, nan],
        &[nan, nan, nan],
        3,
        1,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(
        cb_nan.cbase_m[0].is_nan()
            && cb_nan.ceiling_m[0].is_nan()
            && cb_nan.zero_deg_level_m[0].is_nan()
            && cb_nan.minus10_deg_level_m[0].is_nan()
            && cb_nan.twetb_0c_level_m[0].is_nan()
            && cb_nan.twetb_1c_level_m[0].is_nan()
    );

    // Truncated BL grid: p[0] = 75_000 Pa > 6000 Pa, cloud base only at k_glob = 0
    let cb_k0 = diagnose_cloud_base_and_levels_batch_with_constants(
        &[75_000.0, 90_000.0, 100_000.0],
        &[270.0, 276.0, 282.0],
        &[0.002, 0.004, 0.006],
        &[2.0e-4, 0.0, 0.0],
        &[0.0, 0.0, 0.0],
        &[0.8, 0.0, 0.0],
        &[2_500.0 * RG, 1_000.0 * RG, 100.0 * RG],
        3,
        1,
        None,
        None,
        None,
    )
    .unwrap();
    assert!((cb_k0.cbase_m[0] - 2_500.0).abs() < 1.0e-12);
    assert!((cb_k0.ceiling_m[0] - 2_500.0).abs() < 1.0e-12);
    assert!(cb_k0.zero_deg_level_m[0] > 1_000.0 && cb_k0.zero_deg_level_m[0] < 2_500.0);

    // 3. PrecipType: NaN handling & CloudFogConstants precip threshold exposure
    let pt_nan = diagnose_precip_type_batch_with_constants(
        &[0.0, nan, 0.0, 0.0, 0.0],
        &[0.0, 0.0, 0.0, 0.0, 0.0],
        &[2.0e-4, 0.0, 0.0, 2.0e-4, 2.0e-4],
        &[0.0, 0.0, 0.0, 0.0, 0.0],
        &[nan, 0.5, nan, nan, nan],
        &[nan, 280.0, nan, 270.0, 280.0],
        None,
        None,
    )
    .unwrap();
    assert_eq!(pt_nan.precip_type, vec![0, 0, 0, 0, 1]);
    assert!(pt_nan.freezing_rain_flux[0].is_nan());
    assert!(pt_nan.freezing_rain_flux[1].is_nan());
    assert_eq!(pt_nan.freezing_rain_flux[2], 0.0);
    assert!(pt_nan.freezing_rain_flux[3].is_nan());
    assert_eq!(pt_nan.freezing_rain_flux[4], 0.0);

    // Custom precip thresholds + validation
    let def_cf = CloudFogConstants::default();
    for bad_cf in [
        CloudFogConstants {
            precip_warm_rain_frac_min: 1.0,
            ..def_cf
        },
        CloudFogConstants {
            precip_warm_sleet_frac_min: 0.9,
            precip_warm_rain_frac_min: 0.8,
            ..def_cf
        },
        CloudFogConstants {
            precip_toprfz_drizzle_frac_max: 0.3,
            precip_toprfz_pellet_frac_min: 0.2,
            ..def_cf
        },
        CloudFogConstants {
            precip_cold_rain_frac_thresh: 0.0,
            ..def_cf
        },
        CloudFogConstants {
            ifsrad_rsaswa: -0.2,
            ..def_cf
        },
    ] {
        assert!(ResolvedCloudFogConstants::new(bad_cf).is_err());
    }
    let custom_pt_cf = CloudFogConstants {
        precip_warm_rain_frac_min: 0.95,
        ..def_cf
    };
    let pt_custom = diagnose_precip_type_batch_with_constants(
        &[0.0],
        &[0.0],
        &[9.0e-5],
        &[1.0e-5],
        &[0.5],
        &[280.0],
        None,
        Some(&custom_pt_cf),
    )
    .unwrap();
    // rainfrac = 0.90 <= 0.95 -> sleet (7) instead of rain (1)
    assert_eq!(pt_custom.precip_type, vec![7]);

    // 4. Negative aer_ext clamped to 0.0 in radvis
    let vis_neg = diagnose_visibility_batch_with_constants(
        &[101_325.0],
        &[285.0],
        &[0.0],
        &[0.0],
        &[0.0],
        &[0.0],
        Some(&[-1.0e-4]),
        VisibilityAlgorithm::ObsFit,
        None,
        None,
    )
    .unwrap();
    assert_eq!(vis_neg.vis_regime[0], 0);
    assert!((vis_neg.vis_all[0] - 1.0e5).abs() < 1.0e-8);

    // 5. Vertical ordering guard (monolithic & streaming reject inverted bottom-up, allow constant & NaN)
    // Constant rows must NOT trigger false positives
    let cc_const = diagnose_cloud_cover_batch_with_constants(
        &[50_000.0, 50_000.0, 100_000.0],
        &[0.2, 0.3],
        2,
        1,
        CloudOverlapScheme::Maximum,
        DecorrLatMode::Constant,
        None,
        None,
        None,
        None,
        None,
    );
    assert!(cc_const.is_ok());

    // Inverted CloudCover fails without mutating accumulator state
    let mut acc_cc_inv = StreamingCloudCoverAccumulator::new(
        3,
        1,
        &[10_000.0],
        CloudOverlapScheme::Maximum,
        DecorrLatMode::Constant,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(matches!(
        acc_cc_inv.feed_chunk(&[90_000.0, 50_000.0], &[0.1, 0.2], None, None, 0, 2),
        Err(FullposError::InvalidArgument(_))
    ));
    // next_k must not have advanced on error, so valid chunk from k_start=0 still works after!
    assert!(acc_cc_inv
        .feed_chunk(&[20_000.0, 50_000.0], &[0.1, 0.2], None, None, 0, 2)
        .is_ok());

    // Inverted CloudBase & SeaFog fail on both monolithic and chunked streaming
    let p_inv = [99_000.0, 85_000.0, 70_000.0];
    let g_inv = [100.0 * RG, 1_500.0 * RG, 3_000.0 * RG];
    let z3 = [0.0; 3];
    let t3 = [285.0, 275.0, 265.0];
    let q3 = [0.008, 0.004, 0.001];
    assert!(matches!(
        diagnose_cloud_base_and_levels_batch_with_constants(
            &p_inv, &t3, &q3, &z3, &z3, &z3, &g_inv, 3, 1, None, None, None,
        ),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        diagnose_sea_fog_batch_with_constants(
            &t3,
            &q3,
            &p_inv,
            &g_inv,
            &z3,
            &z3,
            &z3,
            &z3,
            &z3,
            3,
            1,
            None,
            None,
            None,
            None,
            VisibilityAlgorithm::ObsFit,
            None,
            None,
            None,
        ),
        Err(FullposError::InvalidArgument(_))
    ));

    // Cross-chunk inversion in SeaFog streaming
    let mut acc_sf_inv =
        StreamingSeaFogAccumulator::new(3, 1, VisibilityAlgorithm::ObsFit, None, None, None)
            .unwrap();
    assert!(acc_sf_inv
        .feed_chunk(
            &[280.0],
            &[0.005],
            &[95_000.0],
            &[500.0 * RG],
            &[0.0],
            &[0.0],
            &[0.0],
            &[0.0],
            &[0.0],
            None,
            2,
            3,
        )
        .is_ok());
    assert!(matches!(
        acc_sf_inv.feed_chunk(
            &[282.0, 285.0],
            &[0.005, 0.005],
            &[90_000.0, 99_000.0],
            &[1_000.0 * RG, 200.0 * RG],
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[0.0, 0.0],
            None,
            0,
            2,
        ),
        Err(FullposError::InvalidArgument(_))
    ));

    // 6. Negative precip flux inputs clamped per-component without cancelling valid fluxes
    let pt_neg = diagnose_precip_type_batch_with_constants(
        &[2.0e-4, -1.0e-4, 0.0],
        &[0.0, 0.0, 2.0e-4],
        &[-2.0e-4, -1.0e-4, -5.0e-4],
        &[0.0, 0.0, 0.0],
        &[-0.2, 0.5, -0.5],
        &[280.0, 280.0, 270.0],
        None,
        None,
    )
    .unwrap();
    assert_eq!(pt_neg.precip_type, vec![1, 0, 5]);
    assert_eq!(pt_neg.freezing_rain_flux, vec![0.0, 0.0, 0.0]);

    // 7. chunk_levels == 1 boundary parity + p_mid / p_sfc / cross-chunk inversions
    let nlev_c = 5;
    let ncol_c = 2;
    let ph_c = [
        10_000.0, 10_000.0, 30_000.0, 30_000.0, 55_000.0, 55_000.0, 80_000.0, 80_000.0, 95_000.0,
        95_000.0, 101_000.0, 101_000.0,
    ];
    let pm_c = [
        20_000.0, 20_000.0, 42_500.0, 42_500.0, 67_500.0, 67_500.0, 87_500.0, 87_500.0, 98_000.0,
        98_000.0,
    ];
    let t_c = [
        220.0, 225.0, 240.0, 245.0, 260.0, 262.0, 276.0, 277.0, 286.0, 288.0,
    ];
    let q_c = [
        1e-4, 1e-4, 5e-4, 4e-4, 2e-3, 1.5e-3, 6e-3, 5e-3, 1.1e-2, 1.0e-2,
    ];
    let ql_c = [0.0, 0.0, 1e-5, 0.0, 2e-4, 1e-4, 3e-4, 0.0, 0.0, 1e-4];
    let qi_c = [1e-4, 0.0, 5e-5, 1e-4, 0.0, 5e-5, 0.0, 0.0, 0.0, 0.0];
    let cc_c = [0.4, 0.0, 0.3, 0.5, 0.6, 0.2, 0.7, 0.1, 0.0, 0.8];
    let g_c = [
        15_000.0 * RG,
        15_000.0 * RG,
        7_000.0 * RG,
        7_000.0 * RG,
        3_500.0 * RG,
        3_500.0 * RG,
        1_200.0 * RG,
        1_200.0 * RG,
        300.0 * RG,
        300.0 * RG,
    ];

    let cc_mono = diagnose_cloud_cover_batch_with_constants(
        &ph_c,
        &cc_c,
        nlev_c,
        ncol_c,
        CloudOverlapScheme::GeneralizedExponential,
        DecorrLatMode::Constant,
        Some(&pm_c),
        Some(&t_c),
        None,
        None,
        None,
    )
    .unwrap();
    let mut acc_cc_1 = StreamingCloudCoverAccumulator::new(
        nlev_c,
        ncol_c,
        &ph_c[nlev_c * ncol_c..],
        CloudOverlapScheme::GeneralizedExponential,
        DecorrLatMode::Constant,
        None,
        None,
        None,
    )
    .unwrap();
    for k in 0..nlev_c {
        let s = k * ncol_c;
        let e = s + ncol_c;
        let done = acc_cc_1
            .feed_chunk(
                &ph_c[s..e],
                &cc_c[s..e],
                Some(&pm_c[s..e]),
                Some(&t_c[s..e]),
                k,
                k + 1,
            )
            .unwrap();
        assert!(!done);
    }
    let assert_close_nan = |actual: &[f64], expected: &[f64], tol: f64| {
        assert_eq!(actual.len(), expected.len());
        for (&a, &b) in actual.iter().zip(expected.iter()) {
            if a.is_nan() && b.is_nan() {
                continue;
            }
            assert!((a - b).abs() <= tol, "actual {a} != expected {b}");
        }
    };
    let cc_s1 = acc_cc_1.finalize().unwrap();
    assert_close_nan(&cc_s1.tcc, &cc_mono.tcc, 1e-12);
    assert_close_nan(&cc_s1.hcc, &cc_mono.hcc, 1e-12);
    assert_close_nan(&cc_s1.mcc, &cc_mono.mcc, 1e-12);
    assert_close_nan(&cc_s1.lcc, &cc_mono.lcc, 1e-12);

    let cb_mono = diagnose_cloud_base_and_levels_batch_with_constants(
        &pm_c, &t_c, &q_c, &ql_c, &qi_c, &cc_c, &g_c, nlev_c, ncol_c, None, None, None,
    )
    .unwrap();
    let mut acc_cb_1 = StreamingCloudBaseAccumulator::new(nlev_c, ncol_c, None, None).unwrap();
    for k in (0..nlev_c).rev() {
        let s = k * ncol_c;
        let e = s + ncol_c;
        let _ = acc_cb_1
            .feed_chunk(
                &pm_c[s..e],
                &t_c[s..e],
                &q_c[s..e],
                &ql_c[s..e],
                &qi_c[s..e],
                &cc_c[s..e],
                &g_c[s..e],
                k,
                k + 1,
            )
            .unwrap();
    }
    let cb_s1 = acc_cb_1.finalize().unwrap();
    assert_close_nan(&cb_s1.cbase_m, &cb_mono.cbase_m, 1e-12);
    assert_close_nan(&cb_s1.ceiling_m, &cb_mono.ceiling_m, 1e-12);
    assert_close_nan(&cb_s1.zero_deg_level_m, &cb_mono.zero_deg_level_m, 1e-12);
    assert_close_nan(
        &cb_s1.minus10_deg_level_m,
        &cb_mono.minus10_deg_level_m,
        1e-12,
    );
    assert_close_nan(&cb_s1.twetb_0c_level_m, &cb_mono.twetb_0c_level_m, 1e-12);
    assert_close_nan(&cb_s1.twetb_1c_level_m, &cb_mono.twetb_1c_level_m, 1e-12);

    // CloudCover p_mid inversion + p_sfc < p_half_top[nlev-1] + cross-chunk p_half_top/p_mid inversion
    assert!(matches!(
        diagnose_cloud_cover_batch_with_constants(
            &[10_000.0, 50_000.0, 100_000.0],
            &[0.1, 0.2],
            2,
            1,
            CloudOverlapScheme::GeneralizedExponential,
            DecorrLatMode::Constant,
            Some(&[80_000.0, 40_000.0]),
            Some(&[240.0, 260.0]),
            None,
            None,
            None,
        ),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        diagnose_cloud_cover_batch_with_constants(
            &[10_000.0, 95_000.0, 90_000.0],
            &[0.1, 0.2],
            2,
            1,
            CloudOverlapScheme::Maximum,
            DecorrLatMode::Constant,
            None,
            None,
            None,
            None,
            None,
        ),
        Err(FullposError::InvalidArgument(_))
    ));
    let mut acc_cc_cross = StreamingCloudCoverAccumulator::new(
        2,
        1,
        &[100_000.0],
        CloudOverlapScheme::GeneralizedExponential,
        DecorrLatMode::Constant,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(acc_cc_cross
        .feed_chunk(&[40_000.0], &[0.2], Some(&[60_000.0]), Some(&[250.0]), 0, 1)
        .is_ok());
    assert!(matches!(
        acc_cc_cross.feed_chunk(&[35_000.0], &[0.3], Some(&[70_000.0]), Some(&[270.0]), 1, 2),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        acc_cc_cross.feed_chunk(&[50_000.0], &[0.3], Some(&[55_000.0]), Some(&[270.0]), 1, 2),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(acc_cc_cross
        .feed_chunk(&[50_000.0], &[0.3], Some(&[70_000.0]), Some(&[270.0]), 1, 2)
        .is_ok());

    // CloudBase cross-chunk inversion (p and geom) without mutating next_k
    let mut acc_cb_cross = StreamingCloudBaseAccumulator::new(2, 1, None, None).unwrap();
    assert!(acc_cb_cross
        .feed_chunk(
            &[95_000.0],
            &[285.0],
            &[0.008],
            &[0.0],
            &[0.0],
            &[0.0],
            &[500.0 * RG],
            1,
            2,
        )
        .is_ok());
    assert!(matches!(
        acc_cb_cross.feed_chunk(
            &[98_000.0],
            &[275.0],
            &[0.004],
            &[0.0],
            &[0.0],
            &[0.0],
            &[1_500.0 * RG],
            0,
            1,
        ),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        acc_cb_cross.feed_chunk(
            &[85_000.0],
            &[275.0],
            &[0.004],
            &[0.0],
            &[0.0],
            &[0.0],
            &[300.0 * RG],
            0,
            1,
        ),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(acc_cb_cross
        .feed_chunk(
            &[85_000.0],
            &[275.0],
            &[0.004],
            &[0.0],
            &[0.0],
            &[0.0],
            &[1_500.0 * RG],
            0,
            1,
        )
        .is_ok());

    // 8. SeaFog HalfP inverted ordering rejection & ±Inf propagation (no 0.0 swallow)
    let p_sf = [
        50_000.0, 50_000.0, 70_000.0, 70_000.0, 90_000.0, 90_000.0, 100_000.0, 100_000.0,
    ];
    let g_sf = [
        50_000.0, 50_000.0, 30_000.0, 30_000.0, 10_000.0, 10_000.0, 1_000.0, 1_000.0,
    ];
    let t_sf = [260.0, 260.0, 270.0, 270.0, 280.0, 280.0, 285.0, 285.0];
    let q_sf = [0.008; 8];
    let ql_sf = [5e-4; 8];
    let z_sf = [0.0; 8];
    let cc_sf = [0.8; 8];
    let ph_ok = [
        40_000.0, 40_000.0, 60_000.0, 60_000.0, 80_000.0, 80_000.0, 95_000.0, 95_000.0, 101_000.0,
        101_000.0,
    ];
    let mut ph_inv = ph_ok;
    ph_inv.chunks_mut(2).rev().enumerate().for_each(|(i, r)| {
        r.copy_from_slice(&ph_ok[i * 2..(i + 1) * 2]);
    });
    assert!(matches!(
        diagnose_sea_fog_batch_with_constants(
            &t_sf,
            &q_sf,
            &p_sf,
            &g_sf,
            &ql_sf,
            &z_sf,
            &z_sf,
            &z_sf,
            &cc_sf,
            4,
            2,
            Some(&ph_inv),
            None,
            None,
            None,
            VisibilityAlgorithm::ObsFit,
            None,
            None,
            None,
        ),
        Err(FullposError::InvalidArgument(_))
    ));
    let mut ph_inf = ph_ok;
    ph_inf[4 * 2] = f64::NEG_INFINITY;
    ph_inf[3 * 2 + 1] = f64::INFINITY;
    let sf_inf = diagnose_sea_fog_batch_with_constants(
        &t_sf,
        &q_sf,
        &p_sf,
        &g_sf,
        &ql_sf,
        &z_sf,
        &z_sf,
        &z_sf,
        &cc_sf,
        4,
        2,
        Some(&ph_inf),
        None,
        None,
        None,
        VisibilityAlgorithm::ObsFit,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(sf_inf.fog_lwp_kg_m2[0].is_nan());
    assert!(sf_inf.fog_lwp_kg_m2[1].is_nan());
}

#[test]
fn test_sea_fog_rejects_negative_layer_dp_before_mutating_state() {
    let nlev = 3;
    let ncol = 2;
    let t = [282.0_f64, 283.0, 281.0, 282.0, 280.0, 281.0];
    let q = [8e-3_f64, 8e-3, 9e-3, 9e-3, 1.0e-2, 1.0e-2];
    let p = [
        95_000.0_f64,
        95_000.0,
        98_000.0,
        98_000.0,
        100_000.0,
        100_000.0,
    ];
    let geom = [4_900.0_f64, 4_900.0, 1_960.0, 1_960.0, 196.0, 196.0];
    let ql = [1e-4_f64, 1e-4, 2e-4, 2e-4, 4e-4, 4e-4];
    let z = [0.0_f64; 6];
    let cc = [0.5_f64, 0.5, 0.8, 0.8, 1.0, 1.0];
    let dp_ok = [2_000.0_f64, 2_000.0, 2_500.0, 2_500.0, 1_500.0, 1_500.0];
    let mut dp_neg = dp_ok;
    dp_neg[4] = -500.0;

    // Monolithic batch rejects negative LayerDp.
    assert!(matches!(
        diagnose_sea_fog_batch_with_constants(
            &t,
            &q,
            &p,
            &geom,
            &ql,
            &z,
            &z,
            &z,
            &cc,
            nlev,
            ncol,
            Some(&dp_neg),
            None,
            None,
            None,
            VisibilityAlgorithm::ObsFit,
            None,
            None,
            None,
        ),
        Err(FullposError::InvalidArgument(_))
    ));

    // Streaming feed_chunk rejects negative LayerDp before advancing tracker state.
    let mut acc = StreamingSeaFogAccumulator::<f64>::new(
        nlev,
        ncol,
        VisibilityAlgorithm::ObsFit,
        None,
        None,
        None,
    )
    .unwrap();
    let err = acc.feed_chunk(
        &t[2..6],
        &q[2..6],
        &p[2..6],
        &geom[2..6],
        &ql[2..6],
        &z[2..6],
        &z[2..6],
        &z[2..6],
        &cc[2..6],
        Some(&dp_neg[2..6]),
        1,
        3,
    );
    assert!(matches!(err, Err(FullposError::InvalidArgument(_))));

    // Accumulator state was not mutated: re-feeding valid chunks succeeds and matches monolithic.
    acc.feed_chunk(
        &t[2..6],
        &q[2..6],
        &p[2..6],
        &geom[2..6],
        &ql[2..6],
        &z[2..6],
        &z[2..6],
        &z[2..6],
        &cc[2..6],
        Some(&dp_ok[2..6]),
        1,
        3,
    )
    .unwrap();
    acc.feed_chunk(
        &t[0..2],
        &q[0..2],
        &p[0..2],
        &geom[0..2],
        &ql[0..2],
        &z[0..2],
        &z[0..2],
        &z[0..2],
        &cc[0..2],
        Some(&dp_ok[0..2]),
        0,
        1,
    )
    .unwrap();
    let got = acc.finalize().unwrap();
    let mono = diagnose_sea_fog_batch_with_constants(
        &t,
        &q,
        &p,
        &geom,
        &ql,
        &z,
        &z,
        &z,
        &cc,
        nlev,
        ncol,
        Some(&dp_ok),
        None,
        None,
        None,
        VisibilityAlgorithm::ObsFit,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(got.fog_lwp_kg_m2, mono.fog_lwp_kg_m2);

    // Zero dp is allowed; NaN dp propagates as NaN rather than erroring.
    let mut dp_zero_nan = dp_ok;
    dp_zero_nan[4] = 0.0;
    dp_zero_nan[5] = f64::NAN;
    let res_zn = diagnose_sea_fog_batch_with_constants(
        &t,
        &q,
        &p,
        &geom,
        &ql,
        &z,
        &z,
        &z,
        &cc,
        nlev,
        ncol,
        Some(&dp_zero_nan),
        None,
        None,
        None,
        VisibilityAlgorithm::ObsFit,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(res_zn.fog_lwp_kg_m2[0].is_finite());
    assert!(res_zn.fog_lwp_kg_m2[1].is_nan());
}

#[test]
fn streaming_sea_fog_surface_context_lifecycle_guards() {
    let nlev = 4;
    let ncol = 2;
    let t = [260.0, 260.0, 270.0, 270.0, 278.0, 278.0, 285.0, 285.0];
    let q = [1e-3, 1e-3, 3e-3, 3e-3, 6e-3, 6e-3, 9e-3, 9e-3];
    let p = [
        60_000.0, 60_000.0, 75_000.0, 75_000.0, 90_000.0, 90_000.0, 100_000.0, 100_000.0,
    ];
    let g = [
        4000.0 * RG,
        4000.0 * RG,
        2500.0 * RG,
        2500.0 * RG,
        1000.0 * RG,
        1000.0 * RG,
        20.0 * RG,
        20.0 * RG,
    ];
    let ql = [0.0, 0.0, 0.0, 0.0, 1e-4, 1e-4, 3e-4, 3e-4];
    let z = [0.0; 8];
    let cc = [0.0, 0.0, 0.0, 0.0, 0.5, 0.5, 0.9, 0.9];
    let sst = [282.0, 288.0];
    let aer = [0.0, 5e-4];
    let eis = [4.0, 1.0];

    let mut acc =
        StreamingSeaFogAccumulator::new(nlev, ncol, VisibilityAlgorithm::ObsFit, None, None, None)
            .unwrap();
    assert!(acc
        .set_surface_context(Some(&sst), Some(&aer), Some(&eis))
        .is_ok());

    acc.feed_chunk(
        &t[2 * ncol..4 * ncol],
        &q[2 * ncol..4 * ncol],
        &p[2 * ncol..4 * ncol],
        &g[2 * ncol..4 * ncol],
        &ql[2 * ncol..4 * ncol],
        &z[2 * ncol..4 * ncol],
        &z[2 * ncol..4 * ncol],
        &z[2 * ncol..4 * ncol],
        &cc[2 * ncol..4 * ncol],
        None,
        2,
        4,
    )
    .unwrap();

    // Midstream set_surface_context must be rejected with InvalidArgument
    assert!(matches!(
        acc.set_surface_context(Some(&sst), None, None),
        Err(FullposError::InvalidArgument(_))
    ));

    acc.feed_chunk(
        &t[0..2 * ncol],
        &q[0..2 * ncol],
        &p[0..2 * ncol],
        &g[0..2 * ncol],
        &ql[0..2 * ncol],
        &z[0..2 * ncol],
        &z[0..2 * ncol],
        &z[0..2 * ncol],
        &cc[0..2 * ncol],
        None,
        0,
        2,
    )
    .unwrap();
    let _ = acc.finalize_with_consume(true).unwrap();

    // Post-consume set_surface_context must be rejected with NumericalError
    assert!(matches!(
        acc.set_surface_context(Some(&sst), None, None),
        Err(FullposError::NumericalError(_))
    ));

    // After reset(), set_surface_context succeeds again
    acc.reset();
    assert!(acc
        .set_surface_context(Some(&sst), Some(&aer), Some(&eis))
        .is_ok());
}

#[test]
fn streaming_cloud_base_set_convective_base_lifecycle_guards() {
    let nlev = 4usize;
    let ncol = 1usize;
    let p = [70_000.0_f64, 85_000.0, 95_000.0, 100_000.0];
    let t = [270.0_f64, 276.0, 282.0, 288.0];
    let q = [0.002_f64, 0.005, 0.008, 0.010];
    let ql = [0.0_f64, 5.0e-4, 0.0, 0.0];
    let qi = [0.0_f64; 4];
    let cc = [0.0_f64, 0.8, 0.0, 0.0];
    let geom = [3000.0 * RG, 1500.0 * RG, 500.0 * RG, 50.0 * RG];
    let conv_init = [600.0_f64];
    let conv_other = [300.0_f64];

    let mut cb = StreamingCloudBaseAccumulator::<f64>::new(nlev, ncol, None, None).unwrap();
    assert!(cb.set_convective_base(&conv_init).is_ok());

    cb.feed_chunk(
        &p[2..4],
        &t[2..4],
        &q[2..4],
        &ql[2..4],
        &qi[2..4],
        &cc[2..4],
        &geom[2..4],
        2,
        4,
    )
    .unwrap();
    assert!(matches!(
        cb.set_convective_base(&conv_other),
        Err(FullposError::InvalidArgument(_))
    ));

    cb.feed_chunk(
        &p[0..2],
        &t[0..2],
        &q[0..2],
        &ql[0..2],
        &qi[0..2],
        &cc[0..2],
        &geom[0..2],
        0,
        2,
    )
    .unwrap();
    let res = cb.finalize_with_consume(true).unwrap();
    assert!((res.cbase_m[0] - conv_init[0]).abs() < 1e-12);

    assert!(matches!(
        cb.set_convective_base(&conv_other),
        Err(FullposError::NumericalError(_))
    ));

    cb.reset();
    assert!(cb.set_convective_base(&conv_other).is_ok());
    cb.feed_chunk(&p, &t, &q, &ql, &qi, &cc, &geom, 0, nlev)
        .unwrap();
    let res_after_reset = cb.finalize_with_consume(true).unwrap();
    assert!((res_after_reset.cbase_m[0] - conv_other[0]).abs() < 1e-12);
}

#[test]
fn sea_fog_half_p_rejects_interior_zero_and_poisons_negative_half_pressure() {
    let nlev = 3usize;
    let ncol = 1usize;
    let t = [278.0_f64, 281.0, 283.0];
    let q = [0.005_f64, 0.007, 0.008];
    let p = [50_000.0_f64, 85_000.0, 92_500.0];
    let geom = [900.0 * RG, 400.0 * RG, 50.0 * RG];
    let ql = [1.0e-4_f64, 4.0e-4, 5.0e-4];
    let z = [0.0_f64; 3];
    let cc = [0.8_f64, 0.9, 1.0];

    // Interior 0.0 Pa creates negative dp = 0.0 - 90000.0 and breaks top-down ordering.
    let ph_interior_zero = [10_000.0_f64, 90_000.0, 0.0, 95_000.0];
    let err_half_p = diagnose_sea_fog_batch_with_constants(
        &t,
        &q,
        &p,
        &geom,
        &ql,
        &z,
        &z,
        &z,
        &cc,
        nlev,
        ncol,
        Some(&ph_interior_zero),
        None,
        None,
        None,
        VisibilityAlgorithm::ObsFit,
        None,
        None,
        None,
    );
    assert!(matches!(err_half_p, Err(FullposError::InvalidArgument(_))));

    // Matching LayerDp derived from the same half-level pressures also returns InvalidArgument.
    let dp_derived = [
        ph_interior_zero[1] - ph_interior_zero[0],
        ph_interior_zero[2] - ph_interior_zero[1],
        ph_interior_zero[3] - ph_interior_zero[2],
    ];
    let err_layer_dp = diagnose_sea_fog_batch_with_constants(
        &t,
        &q,
        &p,
        &geom,
        &ql,
        &z,
        &z,
        &z,
        &cc,
        nlev,
        ncol,
        Some(&dp_derived),
        None,
        None,
        None,
        VisibilityAlgorithm::ObsFit,
        None,
        None,
        None,
    );
    assert!(matches!(
        err_layer_dp,
        Err(FullposError::InvalidArgument(_))
    ));

    // Negative half-level pressure with positive adjacent difference poisons column to NaN.
    let ph_neg = [-500.0_f64, -100.0, 90_000.0, 95_000.0];
    let out_neg = diagnose_sea_fog_batch_with_constants(
        &t,
        &q,
        &p,
        &geom,
        &ql,
        &z,
        &z,
        &z,
        &cc,
        nlev,
        ncol,
        Some(&ph_neg),
        None,
        None,
        None,
        VisibilityAlgorithm::ObsFit,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(out_neg.fog_lwp_kg_m2[0].is_nan());

    // Negative interior half-level pressure (producing negative adjacent dp) poisons column to NaN.
    let ph_neg_interior = [10_000.0_f64, 90_000.0, -500.0, 95_000.0];
    let out_neg_interior = diagnose_sea_fog_batch_with_constants(
        &t,
        &q,
        &p,
        &geom,
        &ql,
        &z,
        &z,
        &z,
        &cc,
        nlev,
        ncol,
        Some(&ph_neg_interior),
        None,
        None,
        None,
        VisibilityAlgorithm::ObsFit,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(out_neg_interior.fog_lwp_kg_m2[0].is_nan());

    // Valid hybrid half-level pressure with p_half[0] == 0.0 succeeds.
    let ph_valid = [0.0_f64, 70_000.0, 90_000.0, 95_000.0];
    let out_valid = diagnose_sea_fog_batch_with_constants(
        &t,
        &q,
        &p,
        &geom,
        &ql,
        &z,
        &z,
        &z,
        &cc,
        nlev,
        ncol,
        Some(&ph_valid),
        None,
        None,
        None,
        VisibilityAlgorithm::ObsFit,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(out_valid.fog_lwp_kg_m2[0].is_finite() && out_valid.fog_lwp_kg_m2[0] > 0.0);
}

#[test]
fn cloud_cover_poisons_negative_p_half_and_nonpositive_p_mid() {
    let p_half_neg = [-1_000.0_f64, 0.0, 50_000.0, 100_000.0];
    let p_mid_neg = [-500.0_f64, 25_000.0, 75_000.0];
    let cc = [0.4_f64, 0.5, 0.3];
    let t = [220.0_f64, 250.0, 280.0];

    for scheme in [
        CloudOverlapScheme::MaximumRandom,
        CloudOverlapScheme::Maximum,
        CloudOverlapScheme::Random,
        CloudOverlapScheme::GeneralizedExponential,
    ] {
        let out = diagnose_cloud_cover_batch_with_constants(
            &p_half_neg,
            &cc,
            3,
            1,
            scheme,
            DecorrLatMode::Constant,
            Some(&p_mid_neg),
            Some(&t),
            None,
            None,
            None,
        )
        .unwrap();
        assert!(
            out.tcc[0].is_nan()
                && out.hcc[0].is_nan()
                && out.mcc[0].is_nan()
                && out.lcc[0].is_nan(),
            "{scheme:?} failed to poison negative p_half / p_mid"
        );
    }

    // Valid p_half starting at 0.0 Pa with nonpositive p_mid must poison GeneralizedExponential.
    let p_half_valid = [0.0_f64, 30_000.0, 70_000.0, 100_000.0];
    let p_mid_zero = [0.0_f64, 50_000.0, 85_000.0];
    let out_pm_zero = diagnose_cloud_cover_batch_with_constants(
        &p_half_valid,
        &cc,
        3,
        1,
        CloudOverlapScheme::GeneralizedExponential,
        DecorrLatMode::Constant,
        Some(&p_mid_zero),
        Some(&t),
        None,
        None,
        None,
    )
    .unwrap();
    assert!(
        out_pm_zero.tcc[0].is_nan()
            && out_pm_zero.hcc[0].is_nan()
            && out_pm_zero.mcc[0].is_nan()
            && out_pm_zero.lcc[0].is_nan()
    );

    // Valid hybrid profile with p_half[0] == 0.0 and positive p_mid succeeds across all schemes.
    let p_mid_valid = [15_000.0_f64, 50_000.0, 85_000.0];
    for scheme in [
        CloudOverlapScheme::MaximumRandom,
        CloudOverlapScheme::Maximum,
        CloudOverlapScheme::Random,
        CloudOverlapScheme::GeneralizedExponential,
    ] {
        let out_ok = diagnose_cloud_cover_batch_with_constants(
            &p_half_valid,
            &cc,
            3,
            1,
            scheme,
            DecorrLatMode::Constant,
            Some(&p_mid_valid),
            Some(&t),
            None,
            None,
            None,
        )
        .unwrap();
        assert!(out_ok.tcc[0].is_finite() && (0.0..=1.0).contains(&out_ok.tcc[0]));
    }
}

#[test]
fn streaming_cloud_cover_base_sea_fog_finalize_completeness_contract() {
    let nlev = 4;
    let ncol = 1;

    // 1. StreamingCloudCoverAccumulator: TopDown, no early exit; reject 0-chunk incl. invalid p_sfc & ncol==0
    for bad_ps in [-100.0_f64, f64::NAN] {
        let mut cc_bad = StreamingCloudCoverAccumulator::<f64>::new(
            nlev,
            ncol,
            &[bad_ps],
            CloudOverlapScheme::MaximumRandom,
            DecorrLatMode::Constant,
            None,
            None,
            None,
        )
        .unwrap();
        let err = cc_bad.finalize().unwrap_err();
        assert!(matches!(err, FullposError::InvalidArgument(_)));
        assert!(err.to_string().contains("StreamingCloudCoverAccumulator"));
        assert!(matches!(
            cc_bad.finalize_with_consume(true),
            Err(FullposError::InvalidArgument(_))
        ));
    }

    let cc_empty = StreamingCloudCoverAccumulator::<f64>::new(
        nlev,
        0,
        &[],
        CloudOverlapScheme::MaximumRandom,
        DecorrLatMode::Constant,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(matches!(
        cc_empty.finalize(),
        Err(FullposError::InvalidArgument(_))
    ));

    let p_half = [10_000.0_f64, 30_000.0, 60_000.0, 85_000.0, 100_000.0];
    let cc_vals = [0.2_f64, 0.4, 0.6, 0.3];
    let ref_cc = diagnose_cloud_cover_batch_with_constants(
        &p_half,
        &cc_vals,
        nlev,
        ncol,
        CloudOverlapScheme::MaximumRandom,
        DecorrLatMode::Constant,
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();

    let mut acc_cc = StreamingCloudCoverAccumulator::<f64>::new(
        nlev,
        ncol,
        &[p_half[nlev]],
        CloudOverlapScheme::MaximumRandom,
        DecorrLatMode::Constant,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(matches!(
        acc_cc.finalize(),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        acc_cc.finalize_with_consume(true),
        Err(FullposError::InvalidArgument(_))
    ));
    // Partial TopDown [0, 2) -> rejected, remains usable
    acc_cc
        .feed_chunk(&p_half[0..2], &cc_vals[0..2], None, None, 0, 2)
        .unwrap();
    assert!(matches!(
        acc_cc.finalize(),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        acc_cc.finalize_with_consume(true),
        Err(FullposError::InvalidArgument(_))
    ));
    // Complete [2, 4) -> succeeds and matches reference
    acc_cc
        .feed_chunk(&p_half[2..4], &cc_vals[2..4], None, None, 2, 4)
        .unwrap();
    let out_cc = acc_cc.finalize_with_consume(true).unwrap();
    assert!((out_cc.tcc[0] - ref_cc.tcc[0]).abs() <= 1e-12);
    assert!(matches!(
        acc_cc.finalize(),
        Err(FullposError::NumericalError(_))
    ));
    assert!(matches!(
        acc_cc.finalize_with_consume(true),
        Err(FullposError::NumericalError(_))
    ));

    // 2. StreamingCloudBaseAccumulator: BottomUp with early exit
    let p_cb = [2_000.0_f64, 5_000.0, 88_000.0, 99_000.0];
    let t_cb = [255.0_f64, 260.0, 270.0, 290.0];
    let q_cb = [0.001_f64, 0.002, 0.005, 0.012];
    let ql_cb = [0.0_f64, 0.0, 2e-4, 2e-4];
    let qi_cb = [0.0_f64; 4];
    let cld_cb = [0.0_f64, 0.0, 0.8, 0.8];
    let geom_cb = [6000.0 * RG, 3000.0 * RG, 1000.0 * RG, 100.0 * RG];
    let ref_cb = diagnose_cloud_base_and_levels_batch_with_constants(
        &p_cb, &t_cb, &q_cb, &ql_cb, &qi_cb, &cld_cb, &geom_cb, nlev, ncol, None, None, None,
    )
    .unwrap();

    let cb_empty = StreamingCloudBaseAccumulator::<f64>::new(nlev, 0, None, None).unwrap();
    assert!(matches!(
        cb_empty.finalize(),
        Err(FullposError::InvalidArgument(_))
    ));

    let mut acc_cb = StreamingCloudBaseAccumulator::<f64>::new(nlev, ncol, None, None).unwrap();
    assert!(matches!(
        acc_cb.finalize(),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        acc_cb.finalize_with_consume(true),
        Err(FullposError::InvalidArgument(_))
    ));
    let done_partial = acc_cb
        .feed_chunk(
            &p_cb[3..4],
            &t_cb[3..4],
            &q_cb[3..4],
            &ql_cb[3..4],
            &qi_cb[3..4],
            &cld_cb[3..4],
            &geom_cb[3..4],
            3,
            4,
        )
        .unwrap();
    assert!(!done_partial);
    assert!(matches!(
        acc_cb.finalize(),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        acc_cb.finalize_with_consume(true),
        Err(FullposError::InvalidArgument(_))
    ));
    // Feeding [1, 3) reaches -10 C and finds all levels -> early exit before k=0
    let done_early = acc_cb
        .feed_chunk(
            &p_cb[1..3],
            &t_cb[1..3],
            &q_cb[1..3],
            &ql_cb[1..3],
            &qi_cb[1..3],
            &cld_cb[1..3],
            &geom_cb[1..3],
            1,
            3,
        )
        .unwrap();
    assert!(done_early);
    let out_cb_early = acc_cb.finalize().unwrap();
    assert!((out_cb_early.cbase_m[0] - ref_cb.cbase_m[0]).abs() <= 1e-12);
    assert!((out_cb_early.zero_deg_level_m[0] - ref_cb.zero_deg_level_m[0]).abs() <= 1e-12);
    let out_cb_c = acc_cb.finalize_with_consume(true).unwrap();
    assert!((out_cb_c.cbase_m[0] - ref_cb.cbase_m[0]).abs() <= 1e-12);
    assert!(matches!(
        acc_cb.finalize(),
        Err(FullposError::NumericalError(_))
    ));

    // 3. StreamingSeaFogAccumulator: BottomUp with early exit once above z_top
    let t_fog = [275.0_f64, 280.0, 281.0, 282.0];
    let q_fog = [0.004_f64, 0.006, 0.0065, 0.007];
    let p_fog = [70_000.0_f64, 85_000.0, 99_000.0, 101_000.0];
    let geom_fog = [5000.0 * RG, 3000.0 * RG, 120.0 * RG, 10.0 * RG];
    let ql_fog = [0.0_f64, 0.0, 1e-4, 1e-4];
    let qi_fog = [0.0_f64; 4];
    let qr_fog = [0.0_f64; 4];
    let qs_fog = [0.0_f64; 4];
    let cc_fog = [0.0_f64, 0.0, 0.8, 0.8];
    let ref_fog = diagnose_sea_fog_batch_with_constants(
        &t_fog,
        &q_fog,
        &p_fog,
        &geom_fog,
        &ql_fog,
        &qi_fog,
        &qr_fog,
        &qs_fog,
        &cc_fog,
        nlev,
        ncol,
        None,
        None,
        None,
        None,
        VisibilityAlgorithm::default(),
        None,
        None,
        None,
    )
    .unwrap();

    let fog_empty = StreamingSeaFogAccumulator::<f64>::new(
        nlev,
        0,
        VisibilityAlgorithm::default(),
        None,
        None,
        None,
    )
    .unwrap();
    assert!(matches!(
        fog_empty.finalize(),
        Err(FullposError::InvalidArgument(_))
    ));

    let mut acc_fog = StreamingSeaFogAccumulator::<f64>::new(
        nlev,
        ncol,
        VisibilityAlgorithm::default(),
        None,
        None,
        None,
    )
    .unwrap();
    assert!(matches!(
        acc_fog.finalize(),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        acc_fog.finalize_with_consume(true),
        Err(FullposError::InvalidArgument(_))
    ));
    // Partial [3, 4) at z=10m -> not done yet
    let fog_partial = acc_fog
        .feed_chunk(
            &t_fog[3..4],
            &q_fog[3..4],
            &p_fog[3..4],
            &geom_fog[3..4],
            &ql_fog[3..4],
            &qi_fog[3..4],
            &qr_fog[3..4],
            &qs_fog[3..4],
            &cc_fog[3..4],
            None,
            3,
            4,
        )
        .unwrap();
    assert!(!fog_partial);
    assert!(matches!(
        acc_fog.finalize(),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        acc_fog.finalize_with_consume(true),
        Err(FullposError::InvalidArgument(_))
    ));
    // Feeding [1, 3) crosses z_top=1000m at k=1 (1500m) -> early exit before k=0
    let fog_early = acc_fog
        .feed_chunk(
            &t_fog[1..3],
            &q_fog[1..3],
            &p_fog[1..3],
            &geom_fog[1..3],
            &ql_fog[1..3],
            &qi_fog[1..3],
            &qr_fog[1..3],
            &qs_fog[1..3],
            &cc_fog[1..3],
            None,
            1,
            3,
        )
        .unwrap();
    assert!(fog_early);
    let out_fog_early = acc_fog.finalize().unwrap();
    assert!((out_fog_early.vis_all_sfc[0] - ref_fog.vis_all_sfc[0]).abs() <= 1e-12);
    let out_fog_c = acc_fog.finalize_with_consume(true).unwrap();
    assert!((out_fog_c.vis_all_sfc[0] - ref_fog.vis_all_sfc[0]).abs() <= 1e-12);
    assert!(matches!(
        acc_fog.finalize(),
        Err(FullposError::NumericalError(_))
    ));
}
