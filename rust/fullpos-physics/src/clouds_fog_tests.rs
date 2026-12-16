use fullpos_core::constants::RG;
use fullpos_core::streaming::{StreamDirection, StreamingAccumulator};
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
    assert_ne!(
        eval_decorr_len_km(0.5, DecorrLatMode::LinearLat, DefaultCloudFog),
        eval_decorr_len_km(0.5, DecorrLatMode::LinearLat, src_custom),
    );
    assert_ne!(
        eval_decorr_len_km(0.5, DecorrLatMode::CosineSqLat, DefaultCloudFog),
        eval_decorr_len_km(0.5, DecorrLatMode::CosineSqLat, src_custom),
    );
    assert_ne!(
        eval_diag_clouds_twetb_c(95_000.0, 275.0, 0.004, DefaultThermo, DefaultCloudFog),
        eval_diag_clouds_twetb_c(95_000.0, 275.0, 0.004, DefaultThermo, src_custom),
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
