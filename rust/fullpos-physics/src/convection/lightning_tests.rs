//! Unit tests for CY49R1 `CULIGHT`, `CULINOX`, and `StreamingLightningAccumulator`.

use fullpos_core::constants::{RA, RDAYI, RG, RNAVO, RPI};
use fullpos_core::streaming::{StreamDirection, StreamingAccumulator};
use fullpos_core::{FullposError, ThermodynamicConstants};

use super::lightning::{
    cell_area_km2_batch, cell_area_km2_from_pgaw, diagnose_lightning_and_nox_batch_with_constants,
    diagnose_lightning_batch, diagnose_lightning_batch_with_constants,
    diagnose_lightning_nox_batch, diagnose_lightning_nox_batch_with_constants, LightningBatch,
    LightningMode, LinoxProfileMode, StreamingLightningAccumulator,
};
use super::{ConvectionConstants, NO_LEVEL_U32};

struct ColumnFixtures {
    nlev: usize,
    ncol: usize,
    p: Vec<f64>,
    p_half: Vec<f64>,
    geoh: Vec<f64>,
    geof: Vec<f64>,
    t: Vec<f64>,
    plu: Vec<f64>,
    pmfu: Vec<f64>,
    pfplcl: Vec<f64>,
    pfplcn: Vec<f64>,
    pqpfroz: Vec<f64>,
    pgaw: Vec<f64>,
    lat_rad: Vec<f64>,
    cape: Vec<f64>,
    ldcum: Vec<bool>,
    ldland: Vec<bool>,
    kcbot: Vec<u32>,
    kctop: Vec<u32>,
}

impl ColumnFixtures {
    fn run(
        &self,
        mode: LightningMode,
        with_qpf: bool,
        conv: Option<&ConvectionConstants>,
    ) -> Result<LightningBatch<f64>, FullposError> {
        let qpf = if with_qpf {
            Some(self.pqpfroz.as_slice())
        } else {
            None
        };
        diagnose_lightning_batch_with_constants(
            &self.p,
            &self.p_half,
            &self.geoh,
            &self.geof,
            &self.t,
            &self.plu,
            &self.pmfu,
            &self.pfplcl,
            &self.pfplcn,
            qpf,
            &self.pgaw,
            &self.cape,
            &self.ldcum,
            &self.ldland,
            &self.kcbot,
            &self.kctop,
            self.nlev,
            self.ncol,
            mode,
            None,
            conv,
        )
    }
}

fn build_convective_fixture(ncol: usize) -> ColumnFixtures {
    let nlev = 20usize;
    let n_full = nlev * ncol;
    let n_half = (nlev + 1) * ncol;
    let (mut p, mut p_half, mut geoh, mut geof, mut t) = (
        vec![0.0; n_full],
        vec![0.0; n_half],
        vec![0.0; n_half],
        vec![0.0; n_full],
        vec![0.0; n_full],
    );
    let (mut plu, mut pmfu, mut pfplcl, mut pfplcn, mut pqpfroz) = (
        vec![0.0; n_full],
        vec![0.0; n_full],
        vec![0.0; n_half],
        vec![0.0; n_half],
        vec![0.0; n_full],
    );

    for j in 0..ncol {
        for kh in 0..=nlev {
            let z_m = ((nlev - kh) as f64) * 1000.0;
            geoh[kh * ncol + j] = z_m * RG;
            p_half[kh * ncol + j] = 101_325.0 * (-z_m / 7800.0).exp();
            pfplcl[kh * ncol + j] = if (3..=nlev).contains(&kh) {
                2.5e-3
            } else {
                0.0
            };
            pfplcn[kh * ncol + j] = if (3..=nlev).contains(&kh) {
                1.2e-3
            } else {
                0.0
            };
        }
        for k in 0..nlev {
            let z_mid = ((nlev - k) as f64 - 0.25) * 1000.0;
            geof[k * ncol + j] = z_mid * RG;
            p[k * ncol + j] = 0.5 * (p_half[k * ncol + j] + p_half[(k + 1) * ncol + j]);
            t[k * ncol + j] = (300.0 - 0.0065 * z_mid).max(200.0);
            plu[k * ncol + j] = if (2..=18).contains(&k) { 1.8e-3 } else { 0.0 };
            pmfu[k * ncol + j] = if (2..=18).contains(&k) { 0.35 } else { 0.0 };
            pqpfroz[k * ncol + j] = if (2..=15).contains(&k) { 8.0e-4 } else { 0.0 };
        }
    }

    ColumnFixtures {
        nlev,
        ncol,
        p,
        p_half,
        geoh,
        geof,
        t,
        plu,
        pmfu,
        pfplcl,
        pfplcn,
        pqpfroz,
        pgaw: vec![1.5e-5; ncol],
        lat_rad: vec![0.15; ncol],
        cape: vec![1450.0; ncol],
        ldcum: vec![true; ncol],
        ldland: (0..ncol).map(|j| j % 2 == 0).collect(),
        kcbot: vec![18; ncol],
        kctop: vec![2; ncol],
    }
}

#[test]
fn mode_and_area_helpers_behave_as_expected() {
    for m in 1..=8u8 {
        assert_eq!(LightningMode::from_u8(m).unwrap().as_u8(), m);
    }
    assert_eq!(LightningMode::default(), LightningMode::Lopez2016);
    assert!(matches!(
        LightningMode::from_u8(0),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        LightningMode::from_u8(9),
        Err(FullposError::InvalidArgument(_))
    ));

    assert_eq!(
        LinoxProfileMode::from_cshape(false),
        LinoxProfileMode::Ott2010
    );
    assert_eq!(
        LinoxProfileMode::from_cshape(true),
        LinoxProfileMode::Tm5CShape
    );

    let pgaw = 1.0e-4;
    let expected = 1.0e-6 * 4.0 * RPI * RA * RA * pgaw;
    assert!((cell_area_km2_from_pgaw(pgaw) - expected).abs() < 1.0e-12);

    let areas = cell_area_km2_batch(&[pgaw, 0.0, f64::NAN, -1.0]).unwrap();
    assert!((areas[0] - expected).abs() < 1.0e-12);
    assert!(areas[1].is_nan() && areas[2].is_nan() && areas[3].is_nan());
}

#[test]
fn culight_all_eight_modes_and_thresholds() {
    let mut fx = build_convective_fixture(3);
    fx.ldland = vec![true, false, true];
    fx.ldcum = vec![true, true, false];
    fx.kcbot[2] = NO_LEVEL_U32;
    fx.kctop[2] = NO_LEVEL_U32;

    for m in 1..=8u8 {
        let res = fx
            .run(LightningMode::from_u8(m).unwrap(), true, None)
            .unwrap();
        assert!(res.ldlinox[0] && res.ldlinox[1] && !res.ldlinox[2]);
        assert!(res.flash_total[0] > 0.0 && res.flash_ctg[0] > 0.0);
        assert!(res.flash_total[1] > 0.0 && res.flash_total[0] >= res.flash_ctg[0]);
        if m != 7 {
            assert!(
                res.flash_total[0] > res.flash_total[1],
                "mode {m} land > ocean"
            );
        } else {
            assert!((res.flash_total[0] - res.flash_total[1]).abs() < 1.0e-15);
        }
        assert_eq!(res.flash_total[2], 0.0);
        assert_eq!(res.ctop_height_km[2], -99.0);
        assert_eq!(res.mean_updraft_w[2], -99.0);
    }

    // Cloud base >= 4 km fails LDLINOX while keeping PPRECMX
    let mut fx_high = build_convective_fixture(1);
    fx_high.kcbot[0] = 14;
    let high_res = fx_high.run(LightningMode::Lopez2016, false, None).unwrap();
    assert!(!high_res.ldlinox[0]);
    assert!(high_res.precip_max[0] > 1.0e-10);
    assert_eq!(high_res.flash_total[0], 0.0);

    // Precip <= 1e-10 fails LDLINOX
    let mut fx_dry = build_convective_fixture(1);
    fx_dry.pfplcl.fill(1.0e-12);
    fx_dry.pfplcn.fill(1.0e-12);
    let dry_res = fx_dry.run(LightningMode::Lopez2016, false, None).unwrap();
    assert!(!dry_res.ldlinox[0]);
    assert_eq!(dry_res.flash_total[0], 0.0);
}

#[test]
fn lopez2016_explicit_vs_param_and_lmfglac_glaciation() {
    let fx = build_convective_fixture(2);
    let param = fx.run(LightningMode::Lopez2016, false, None).unwrap();

    let explicit_cc = ConvectionConstants {
        lmfpen: false,
        ..ConvectionConstants::default()
    };
    let explicit = fx
        .run(LightningMode::Lopez2016, true, Some(&explicit_cc))
        .unwrap();
    assert!(explicit.charge_rate[0] > 0.0);
    assert!((explicit.charge_rate[0] - param.charge_rate[0]).abs() > 1.0e-6);

    assert!(matches!(
        fx.run(LightningMode::Lopez2016, false, Some(&explicit_cc)),
        Err(FullposError::InvalidArgument(_))
    ));

    // Glaciation lmfglac=true (RTICECU = RTT - 38) vs false (RTICECU = RTT - 23) affects PICE
    let ice_glac = fx.run(LightningMode::Lopez2005V1, false, None).unwrap();
    let unglac_cc = ConvectionConstants {
        lmfglac: false,
        ..ConvectionConstants::default()
    };
    let ice_unglac = fx
        .run(LightningMode::Lopez2005V1, false, Some(&unglac_cc))
        .unwrap();
    assert!(ice_glac.cloud_ice_kg_m2[0] < ice_unglac.cloud_ice_kg_m2[0]);
}

#[test]
fn culinox_ott2010_four_regimes_and_tm5_cshape_clamping() {
    let mut fx = build_convective_fixture(4);
    let deg2rad = RPI / 180.0;
    fx.lat_rad = vec![
        28.0 * deg2rad,
        48.0 * deg2rad,
        10.0 * deg2rad,
        -10.0 * deg2rad,
    ];
    fx.ldland = vec![true, true, true, false];
    let (ftot, fctg, ldlinox) = (vec![12.0; 4], vec![3.0; 4], vec![true; 4]);

    let ott = diagnose_lightning_nox_batch(
        &fx.lat_rad,
        &fx.p_half,
        &fx.geoh,
        &fx.geof,
        &fx.t,
        &fx.ldland,
        &ldlinox,
        &fx.kctop,
        &ftot,
        &fctg,
        fx.nlev,
        4,
        None,
    )
    .unwrap();

    let expected_2d = 2.5 * (0.0300061 * 1.0e17 * 6.7e8 * 12.0 / RNAVO) / (RDAYI * 1.0e6);
    for j in 0..4 {
        assert!((ott.no_emission_2d[j] - expected_2d).abs() < 1.0e-18);
        let col_sum: f64 = (0..fx.nlev).map(|k| ott.no_emission_3d[k * 4 + j]).sum();
        assert!((col_sum - expected_2d).abs() / expected_2d < 1.0e-12);
    }
    assert!(ott.no_emission_3d[7 * 4 + 2] > ott.no_emission_3d[7 * 4 + 1]);

    // TM5 C-shape (ligh_cshape = true) across nlev=20 and clamped nlev=6 <= 11
    let cc_cshape = ConvectionConstants {
        ligh_cshape: true,
        ..ConvectionConstants::default()
    };
    let cshape = diagnose_lightning_nox_batch_with_constants(
        &fx.lat_rad,
        &fx.p_half,
        &fx.geoh,
        &fx.geof,
        &fx.t,
        &fx.ldland,
        &ldlinox,
        &fx.kctop,
        &ftot,
        &fctg,
        fx.nlev,
        4,
        None,
        Some(&cc_cshape),
    )
    .unwrap();
    let sum_cshape: f64 = (0..fx.nlev).map(|k| cshape.no_emission_3d[k * 4]).sum();
    assert!((sum_cshape - expected_2d).abs() / expected_2d < 1.0e-12);

    let n_small = 6usize;
    let p_half_s: Vec<f64> = (0..=n_small)
        .map(|kh| 10_000.0 + (kh as f64) * 15_000.0)
        .collect();
    let geoh_s: Vec<f64> = (0..=n_small)
        .map(|kh| ((n_small - kh) as f64) * 2500.0 * RG)
        .collect();
    let geof_s: Vec<f64> = (0..n_small)
        .map(|k| ((n_small - k) as f64 - 0.5) * 2500.0 * RG)
        .collect();
    let small_res = diagnose_lightning_nox_batch_with_constants(
        &[0.1],
        &p_half_s,
        &geoh_s,
        &geof_s,
        &[240.0, 250.0, 260.0, 275.0, 285.0, 295.0],
        &[true],
        &[true],
        &[1],
        &[10.0],
        &[2.0],
        n_small,
        1,
        None,
        Some(&cc_cshape),
    )
    .unwrap();
    let sum_small: f64 = small_res.no_emission_3d.iter().sum();
    assert!(
        (sum_small - small_res.no_emission_2d[0]).abs() / small_res.no_emission_2d[0] < 1.0e-12
    );
}

#[test]
fn streaming_lightning_accumulator_parity_early_exit_and_memory() {
    let fx = build_convective_fixture(4);
    let n_full = fx.nlev * fx.ncol;
    let chunk_ranges = [(14, 20), (8, 14), (3, 8), (0, 3)];

    for m in 1..=8u8 {
        let mode = LightningMode::from_u8(m).unwrap();
        let batch = fx.run(mode, true, None).unwrap();

        let mut acc = StreamingLightningAccumulator::new(
            fx.nlev,
            fx.ncol,
            mode,
            &fx.p_half[n_full..],
            &fx.geoh[n_full..],
            &fx.pgaw,
            &fx.cape,
            &fx.ldcum,
            &fx.ldland,
            &fx.kcbot,
            &fx.kctop,
            None,
            None,
        )
        .unwrap();
        assert_eq!(acc.direction(), StreamDirection::BottomUp);
        assert_eq!(acc.mode(), mode);

        let est = acc.estimate_memory_bytes(6).unwrap();
        assert!(est.state_bytes > 0 && est.peak_bytes > est.state_bytes);

        let mut finished = false;
        for &(ks, ke) in &chunk_ranges {
            let (s, e) = (ks * fx.ncol, ke * fx.ncol);
            let (sb, eb) = ((ks + 1) * fx.ncol, (ke + 1) * fx.ncol);
            finished = acc
                .feed_chunk(
                    &fx.p[s..e],
                    &fx.t[s..e],
                    &fx.plu[s..e],
                    &fx.pmfu[s..e],
                    &fx.p_half[s..e],
                    &fx.geoh[s..e],
                    &fx.geof[s..e],
                    &fx.pfplcl[sb..eb],
                    &fx.pfplcn[sb..eb],
                    Some(&fx.pqpfroz[s..e]),
                    ks,
                    ke,
                )
                .unwrap();
        }
        if m >= 6 {
            assert!(finished);
        }
        let streamed = acc.finalize().unwrap();
        assert_eq!(streamed.ldlinox, batch.ldlinox);
        for j in 0..fx.ncol {
            assert!((streamed.flash_total[j] - batch.flash_total[j]).abs() <= 1.0e-13);
            assert!((streamed.flash_ctg[j] - batch.flash_ctg[j]).abs() <= 1.0e-13);
            assert!((streamed.cloud_ice_kg_m2[j] - batch.cloud_ice_kg_m2[j]).abs() <= 1.0e-13);
            assert!((streamed.charge_rate[j] - batch.charge_rate[j]).abs() <= 1.0e-13);
        }

        let consumed_out = acc.finalize_with_consume(true).unwrap();
        assert_eq!(consumed_out.ldlinox, batch.ldlinox);
        assert!(matches!(
            acc.finalize(),
            Err(FullposError::NumericalError(_))
        ));

        acc.reset();
        assert!(matches!(
            acc.finalize_with_consume(true),
            Err(FullposError::InvalidArgument(_))
        ));
    }

    // Early exit for mode 6 once kctop is above k_start
    let mut fx_low = build_convective_fixture(2);
    fx_low.kctop = vec![10, 11];
    let mut acc_early = StreamingLightningAccumulator::new(
        fx_low.nlev,
        2,
        LightningMode::Lopez2016,
        &fx_low.p_half[fx_low.nlev * 2..],
        &fx_low.geoh[fx_low.nlev * 2..],
        &fx_low.pgaw,
        &fx_low.cape,
        &fx_low.ldcum,
        &fx_low.ldland,
        &fx_low.kcbot,
        &fx_low.kctop,
        None,
        None,
    )
    .unwrap();
    let done = acc_early
        .feed_chunk(
            &fx_low.p[18..40],
            &fx_low.t[18..40],
            &fx_low.plu[18..40],
            &fx_low.pmfu[18..40],
            &fx_low.p_half[18..40],
            &fx_low.geoh[18..40],
            &fx_low.geof[18..40],
            &fx_low.pfplcl[20..42],
            &fx_low.pfplcn[20..42],
            None,
            9,
            20,
        )
        .unwrap();
    assert!(done, "Lopez2016 must finish early once k < kctop");
}

#[test]
fn dual_precision_nan_and_shape_validation() {
    let fx = build_convective_fixture(2);
    let to_f32 = |v: &[f64]| -> Vec<f32> { v.iter().map(|&x| x as f32).collect() };

    let res_f64 = diagnose_lightning_and_nox_batch_with_constants(
        &fx.p,
        &fx.p_half,
        &fx.geoh,
        &fx.geof,
        &fx.t,
        &fx.plu,
        &fx.pmfu,
        &fx.pfplcl,
        &fx.pfplcn,
        None,
        &fx.pgaw,
        &fx.lat_rad,
        &fx.cape,
        &fx.ldcum,
        &fx.ldland,
        &fx.kcbot,
        &fx.kctop,
        fx.nlev,
        fx.ncol,
        LightningMode::Lopez2016,
        None,
        None,
    )
    .unwrap();

    let res_f32 = diagnose_lightning_and_nox_batch_with_constants(
        &to_f32(&fx.p),
        &to_f32(&fx.p_half),
        &to_f32(&fx.geoh),
        &to_f32(&fx.geof),
        &to_f32(&fx.t),
        &to_f32(&fx.plu),
        &to_f32(&fx.pmfu),
        &to_f32(&fx.pfplcl),
        &to_f32(&fx.pfplcn),
        None,
        &to_f32(&fx.pgaw),
        &to_f32(&fx.lat_rad),
        &to_f32(&fx.cape),
        &fx.ldcum,
        &fx.ldland,
        &fx.kcbot,
        &fx.kctop,
        fx.nlev,
        fx.ncol,
        LightningMode::Lopez2016,
        None,
        None,
    )
    .unwrap();

    assert!(
        (res_f32.lightning.flash_total[0] as f64 - res_f64.lightning.flash_total[0]).abs()
            / res_f64.lightning.flash_total[0]
            < 1.0e-5
    );
    assert!(
        (res_f32.nox.no_emission_2d[0] as f64 - res_f64.nox.no_emission_2d[0]).abs()
            / res_f64.nox.no_emission_2d[0]
            < 1.0e-5
    );

    let custom_tc = ThermodynamicConstants::default()
        .with_standard_surface_pressure(101_000.0)
        .unwrap();
    let custom_cc = ConvectionConstants {
        ligh_linox_scaling: 1.5,
        ..ConvectionConstants::default()
    };
    let res_custom = diagnose_lightning_and_nox_batch_with_constants(
        &fx.p,
        &fx.p_half,
        &fx.geoh,
        &fx.geof,
        &fx.t,
        &fx.plu,
        &fx.pmfu,
        &fx.pfplcl,
        &fx.pfplcn,
        None,
        &fx.pgaw,
        &fx.lat_rad,
        &fx.cape,
        &fx.ldcum,
        &fx.ldland,
        &fx.kcbot,
        &fx.kctop,
        fx.nlev,
        fx.ncol,
        LightningMode::Lopez2016,
        Some(&custom_tc),
        Some(&custom_cc),
    )
    .unwrap();
    assert!(
        (res_custom.nox.no_emission_2d[0] / res_f64.nox.no_emission_2d[0] - 1.5 / 2.5).abs()
            < 1.0e-12
    );

    // Per-column NaN propagation leaves valid column intact
    let mut fx_nan = build_convective_fixture(2);
    fx_nan.cape[0] = f64::NAN;
    let nan_res = fx_nan.run(LightningMode::Lopez2016, false, None).unwrap();
    assert!(nan_res.flash_total[0].is_nan() && !nan_res.ldlinox[0]);
    assert!(nan_res.flash_total[1].is_finite() && nan_res.flash_total[1] > 0.0);

    // Shape, bounds, and chunk-order validation
    assert!(diagnose_lightning_batch(
        &fx.p[..fx.p.len() - 1],
        &fx.p_half,
        &fx.geoh,
        &fx.geof,
        &fx.t,
        &fx.plu,
        &fx.pmfu,
        &fx.pfplcl,
        &fx.pfplcn,
        None,
        &fx.pgaw,
        &fx.cape,
        &fx.ldcum,
        &fx.ldland,
        &fx.kcbot,
        &fx.kctop,
        fx.nlev,
        fx.ncol,
        LightningMode::Lopez2016,
        None,
    )
    .is_err());

    let mut fx_bad_k = build_convective_fixture(2);
    fx_bad_k.kctop[0] = fx.nlev as u32;
    assert!(fx_bad_k.run(LightningMode::Lopez2016, false, None).is_err());

    let mut bad_acc = StreamingLightningAccumulator::new(
        fx.nlev,
        fx.ncol,
        LightningMode::Lopez2016,
        &fx.p_half[fx.nlev * fx.ncol..],
        &fx.geoh[fx.nlev * fx.ncol..],
        &fx.pgaw,
        &fx.cape,
        &fx.ldcum,
        &fx.ldland,
        &fx.kcbot,
        &fx.kctop,
        None,
        None,
    )
    .unwrap();
    assert!(bad_acc
        .feed_chunk(
            &fx.p[..2 * fx.ncol],
            &fx.t[..2 * fx.ncol],
            &fx.plu[..2 * fx.ncol],
            &fx.pmfu[..2 * fx.ncol],
            &fx.p_half[..2 * fx.ncol],
            &fx.geoh[..2 * fx.ncol],
            &fx.geof[..2 * fx.ncol],
            &fx.pfplcl[fx.ncol..3 * fx.ncol],
            &fx.pfplcn[fx.ncol..3 * fx.ncol],
            None,
            0,
            2,
        )
        .is_err());
}

#[test]
fn lightning_grewe_and_allen_pickering_constants_validation_and_sensitivity() {
    let def = ConvectionConstants::default();
    assert_eq!(def.ligh_grewe_coeff, 1.54e-5);
    assert_eq!(def.ligh_grewe_exp, 4.9);
    assert_eq!(
        def.ligh_ap_area_ref_km2,
        (20015.1_f64 / 90.0_f64) * (17333.6_f64 / 72.0_f64)
    );
    assert_eq!(def.ligh_ap_precip_min_mm_day, 7.0);
    assert_eq!(def.ligh_ap_precip_cap_mm_day, 90.0);
    assert_eq!(
        def.ligh_ap_land_poly,
        [3.75e-2, -4.76e-2, 5.41e-3, 3.21e-4, -2.93e-6]
    );
    assert_eq!(
        def.ligh_ap_ocean_poly,
        [5.23e-2, -4.80e-2, 5.45e-3, 3.68e-5, -2.42e-7]
    );
    assert_eq!(def.ligh_ap_cold_depth_min_km, 5.5);
    assert_eq!(def.ligh_ap_cold_depth_cg_thresh_km, 14.0);
    assert_eq!(def.ligh_ap_cg_min_frac, 0.02);

    for bad in [
        ConvectionConstants {
            ligh_grewe_coeff: -1.0,
            ..def
        },
        ConvectionConstants {
            ligh_grewe_exp: 0.0,
            ..def
        },
        ConvectionConstants {
            ligh_ap_area_ref_km2: 0.0,
            ..def
        },
        ConvectionConstants {
            ligh_ap_precip_min_mm_day: -1.0,
            ..def
        },
        ConvectionConstants {
            ligh_ap_precip_min_mm_day: 95.0,
            ..def
        },
        ConvectionConstants {
            ligh_ap_precip_cap_mm_day: 5.0,
            ..def
        },
        ConvectionConstants {
            ligh_ap_cold_depth_min_km: -1.0,
            ..def
        },
        ConvectionConstants {
            ligh_ap_cold_depth_min_km: 15.0,
            ..def
        },
        ConvectionConstants {
            ligh_ap_cold_depth_cg_thresh_km: 4.0,
            ..def
        },
        ConvectionConstants {
            ligh_ap_cg_min_frac: 0.0,
            ..def
        },
        ConvectionConstants {
            ligh_ap_cg_min_frac: 1.5,
            ..def
        },
        ConvectionConstants {
            ligh_ap_land_poly: [0.0, f64::NAN, 0.0, 0.0, 0.0],
            ..def
        },
        ConvectionConstants {
            ligh_ap_ocean_poly: [0.0, 0.0, f64::INFINITY, 0.0, 0.0],
            ..def
        },
    ] {
        assert!(bad.validate().is_err());
    }

    // Grewe2001 sensitivity & default parity
    let fx = build_convective_fixture(2);
    let gr_none = fx.run(LightningMode::Grewe2001, true, None).unwrap();
    let gr_def = fx.run(LightningMode::Grewe2001, true, Some(&def)).unwrap();
    assert_eq!(gr_none.flash_total, gr_def.flash_total);

    for ov in [
        ConvectionConstants {
            ligh_grewe_coeff: 3.0e-5,
            ..def
        },
        ConvectionConstants {
            ligh_grewe_exp: 4.2,
            ..def
        },
    ] {
        let gr_alt = fx.run(LightningMode::Grewe2001, true, Some(&ov)).unwrap();
        assert_ne!(gr_alt.flash_total, gr_def.flash_total);
    }

    // AllenPickering2002 sensitivity (land + ocean + cap + cold depth thresholds)
    let mut fx_ap = build_convective_fixture(2);
    fx_ap.ldland = vec![true, false];
    fx_ap.kctop = vec![0, 0];
    // High precip (0.0012 kg m-2 s-1 * 86400 = 103.68 mm/day > 90 cap)
    for v in &mut fx_ap.pfplcl {
        *v = 0.0012;
    }
    let ap_none = fx_ap
        .run(LightningMode::AllenPickering2002, false, None)
        .unwrap();
    let ap_def = fx_ap
        .run(LightningMode::AllenPickering2002, false, Some(&def))
        .unwrap();
    assert_eq!(ap_none.flash_total, ap_def.flash_total);
    assert_eq!(ap_none.flash_ctg, ap_def.flash_ctg);

    for ov in [
        ConvectionConstants {
            ligh_ap_area_ref_km2: 80_000.0,
            ..def
        },
        ConvectionConstants {
            ligh_ap_precip_cap_mm_day: 60.0,
            ..def
        },
        ConvectionConstants {
            ligh_ap_land_poly: [0.1, -0.04, 0.005, 0.0003, -2.0e-6],
            ..def
        },
        ConvectionConstants {
            ligh_ap_ocean_poly: [0.1, -0.04, 0.005, 3.0e-5, -2.0e-7],
            ..def
        },
        ConvectionConstants {
            ligh_ap_cold_depth_cg_thresh_km: 25.0,
            ..def
        },
        ConvectionConstants {
            ligh_ap_cg_min_frac: 0.10,
            ..def
        },
    ] {
        let ap_alt = fx_ap
            .run(LightningMode::AllenPickering2002, false, Some(&ov))
            .unwrap();
        assert_ne!(
            (ap_alt.flash_total.clone(), ap_alt.flash_ctg.clone()),
            (ap_def.flash_total.clone(), ap_def.flash_ctg.clone())
        );
    }

    // Shallow cold cloud depth (< 10 km) exercises ligh_ap_cold_depth_min_km
    fx_ap.kctop = vec![10, 10];
    let ap_sh_def = fx_ap
        .run(LightningMode::AllenPickering2002, false, Some(&def))
        .unwrap();
    let ap_sh_alt = fx_ap
        .run(
            LightningMode::AllenPickering2002,
            false,
            Some(&ConvectionConstants {
                ligh_ap_cold_depth_min_km: 8.0,
                ..def
            }),
        )
        .unwrap();
    assert_ne!(ap_sh_alt.flash_total, ap_sh_def.flash_total);
    fx_ap.kctop = vec![0, 0];

    // Precip min cutoff
    let ap_high_min = fx_ap
        .run(
            LightningMode::AllenPickering2002,
            false,
            Some(&ConvectionConstants {
                ligh_ap_precip_min_mm_day: 80.0,
                ligh_ap_precip_cap_mm_day: 120.0,
                ..def
            }),
        )
        .unwrap();
    assert_ne!(ap_high_min.flash_total, ap_def.flash_total);
    let ap_cutoff = fx_ap
        .run(
            LightningMode::AllenPickering2002,
            false,
            Some(&ConvectionConstants {
                ligh_ap_precip_min_mm_day: 250.0,
                ligh_ap_precip_cap_mm_day: 300.0,
                ..def
            }),
        )
        .unwrap();
    assert_eq!(ap_cutoff.flash_total, vec![0.0, 0.0]);
}

#[test]
fn culight_modes_1_to_5_and_pr94_constants_sensitivity_and_validation() {
    let def = ConvectionConstants::default();
    assert_eq!(def.ligh_lopez1_warm_depth_min_km, 0.5);
    assert_eq!(def.ligh_lopez1_land_coeff, 3.1e-1);
    assert_eq!(def.ligh_lopez1_sea_coeff, 1.3e-2);
    assert_eq!(def.ligh_lopez2_warm_depth_min_km, 0.7);
    assert_eq!(def.ligh_lopez2_cdepth_min_km, 5.0);
    assert_eq!(def.ligh_lopez2_w_min_ms, 0.05);
    assert_eq!(def.ligh_lopez2_land_coeff, 6.5e-1);
    assert_eq!(def.ligh_lopez2_sea_coeff, 8.0e-2);
    assert_eq!(def.ligh_lopez3_warm_depth_min_km, 0.7);
    assert_eq!(def.ligh_lopez3_cdepth_min_km, 5.0);
    assert_eq!(def.ligh_lopez3_w_min_ms, 0.05);
    assert_eq!(def.ligh_lopez3_land_coeff, 4.5e-3);
    assert_eq!(def.ligh_lopez3_sea_coeff, 6.6e-4);
    assert_eq!(def.ligh_meijer_cdepth_min_km, 5.0);
    assert_eq!(def.ligh_meijer_flash_scale, 2.0e7);
    assert_eq!(def.ligh_meijer_sea_factor, 0.1);
    assert_eq!(def.ligh_pr93_land_coeff, 3.44e-5);
    assert_eq!(def.ligh_pr93_land_exp, 4.9);
    assert_eq!(def.ligh_pr93_sea_coeff, 6.4e-4);
    assert_eq!(def.ligh_pr93_sea_exp, 1.73);
    assert_eq!(def.ligh_pr94_cold_depth_min_km, 5.5);
    assert_eq!(def.ligh_pr94_cold_depth_max_km, 14.0);
    assert_eq!(def.ligh_pr94_cg_poly, [64.09, -36.54, 7.49, -0.648, 0.021]);

    for bad in [
        ConvectionConstants {
            ligh_lopez1_warm_depth_min_km: -0.1,
            ..def
        },
        ConvectionConstants {
            ligh_lopez1_land_coeff: -0.1,
            ..def
        },
        ConvectionConstants {
            ligh_lopez2_cdepth_min_km: 0.0,
            ..def
        },
        ConvectionConstants {
            ligh_lopez3_cdepth_min_km: 0.0,
            ..def
        },
        ConvectionConstants {
            ligh_meijer_cdepth_min_km: 0.0,
            ..def
        },
        ConvectionConstants {
            ligh_meijer_sea_factor: -0.1,
            ..def
        },
        ConvectionConstants {
            ligh_pr93_land_exp: 0.0,
            ..def
        },
        ConvectionConstants {
            ligh_pr93_sea_exp: 0.0,
            ..def
        },
        ConvectionConstants {
            ligh_pr94_cold_depth_min_km: -1.0,
            ..def
        },
        ConvectionConstants {
            ligh_pr94_cold_depth_min_km: 15.0,
            ..def
        },
        ConvectionConstants {
            ligh_pr94_cold_depth_max_km: 5.0,
            ..def
        },
        ConvectionConstants {
            ligh_pr94_cg_poly: [1.0, f64::NAN, 0.0, 0.0, 0.0],
            ..def
        },
    ] {
        assert!(bad.validate().is_err());
    }

    // Use kctop = [6, 6] (pctoph ~ 14 km, pcdepth ~ 9.8 km in (5.5, 14.0)) so both thresholds & poly trigger
    let mut fx = build_convective_fixture(2);
    fx.kctop = vec![6, 6];
    let cases: &[(LightningMode, &[ConvectionConstants])] = &[
        (
            LightningMode::Lopez2005V1,
            &[
                ConvectionConstants {
                    ligh_lopez1_warm_depth_min_km: 10.0,
                    ..def
                },
                ConvectionConstants {
                    ligh_lopez1_land_coeff: 0.62,
                    ..def
                },
                ConvectionConstants {
                    ligh_lopez1_sea_coeff: 0.05,
                    ..def
                },
            ],
        ),
        (
            LightningMode::Lopez2005V2,
            &[
                ConvectionConstants {
                    ligh_lopez2_warm_depth_min_km: 10.0,
                    ..def
                },
                ConvectionConstants {
                    ligh_lopez2_cdepth_min_km: 25.0,
                    ..def
                },
                ConvectionConstants {
                    ligh_lopez2_w_min_ms: 1.0,
                    ..def
                },
                ConvectionConstants {
                    ligh_lopez2_land_coeff: 1.3,
                    ..def
                },
                ConvectionConstants {
                    ligh_lopez2_sea_coeff: 0.2,
                    ..def
                },
            ],
        ),
        (
            LightningMode::Lopez2005V3,
            &[
                ConvectionConstants {
                    ligh_lopez3_warm_depth_min_km: 10.0,
                    ..def
                },
                ConvectionConstants {
                    ligh_lopez3_cdepth_min_km: 25.0,
                    ..def
                },
                ConvectionConstants {
                    ligh_lopez3_w_min_ms: 1.0,
                    ..def
                },
                ConvectionConstants {
                    ligh_lopez3_land_coeff: 9.0e-3,
                    ..def
                },
                ConvectionConstants {
                    ligh_lopez3_sea_coeff: 1.5e-3,
                    ..def
                },
            ],
        ),
        (
            LightningMode::Meijer2001,
            &[
                ConvectionConstants {
                    ligh_meijer_cdepth_min_km: 25.0,
                    ..def
                },
                ConvectionConstants {
                    ligh_meijer_flash_scale: 4.0e7,
                    ..def
                },
                ConvectionConstants {
                    ligh_meijer_sea_factor: 0.3,
                    ..def
                },
            ],
        ),
        (
            LightningMode::PriceRind1993,
            &[
                ConvectionConstants {
                    ligh_pr93_land_coeff: 6.0e-5,
                    ..def
                },
                ConvectionConstants {
                    ligh_pr93_land_exp: 4.5,
                    ..def
                },
                ConvectionConstants {
                    ligh_pr93_sea_coeff: 1.2e-3,
                    ..def
                },
                ConvectionConstants {
                    ligh_pr93_sea_exp: 2.0,
                    ..def
                },
                ConvectionConstants {
                    ligh_pr94_cold_depth_min_km: 11.0,
                    ..def
                },
                ConvectionConstants {
                    ligh_pr94_cold_depth_max_km: 8.0,
                    ..def
                },
                ConvectionConstants {
                    ligh_pr94_cg_poly: [100.0, -36.54, 7.49, -0.648, 0.021],
                    ..def
                },
            ],
        ),
    ];

    for (mode, overrides) in cases {
        let base_none = fx.run(*mode, false, None).unwrap();
        let base_def = fx.run(*mode, false, Some(&def)).unwrap();
        assert_eq!(base_none.flash_total, base_def.flash_total);
        assert_eq!(base_none.flash_ctg, base_def.flash_ctg);
        for ov in *overrides {
            let alt = fx.run(*mode, false, Some(ov)).unwrap();
            assert_ne!(
                (&alt.flash_total, &alt.flash_ctg),
                (&base_def.flash_total, &base_def.flash_ctg),
                "mode {mode:?} expected sensitivity"
            );
        }
    }
}

#[test]
fn lightning_and_nox_reject_bottom_up_vertical_ordering() {
    let mut fx = build_convective_fixture(1);
    let mut p_inv = fx.p.clone();
    p_inv.reverse();
    let mut ph_inv = fx.p_half.clone();
    ph_inv.reverse();
    let mut gh_inv = fx.geoh.clone();
    gh_inv.reverse();
    let mut gf_inv = fx.geof.clone();
    gf_inv.reverse();

    assert!(matches!(
        diagnose_lightning_batch(
            &p_inv,
            &ph_inv,
            &gh_inv,
            &gf_inv,
            &fx.t,
            &fx.plu,
            &fx.pmfu,
            &fx.pfplcl,
            &fx.pfplcn,
            None,
            &fx.pgaw,
            &fx.cape,
            &fx.ldcum,
            &fx.ldland,
            &fx.kcbot,
            &fx.kctop,
            fx.nlev,
            fx.ncol,
            LightningMode::Lopez2016,
            None,
        ),
        Err(FullposError::InvalidArgument(_))
    ));

    assert!(matches!(
        diagnose_lightning_nox_batch(
            &fx.lat_rad,
            &ph_inv,
            &gh_inv,
            &gf_inv,
            &fx.t,
            &fx.ldland,
            &[true],
            &fx.kctop,
            &[1.0],
            &[0.5],
            fx.nlev,
            fx.ncol,
            None,
        ),
        Err(FullposError::InvalidArgument(_))
    ));

    // Streaming cross-chunk bottom-up inversion fails without mutating accumulator state
    let nlev = fx.nlev;
    let mut acc = StreamingLightningAccumulator::new(
        nlev,
        1,
        LightningMode::Lopez2016,
        &fx.p_half[nlev..],
        &fx.geoh[nlev..],
        &fx.pgaw,
        &fx.cape,
        &fx.ldcum,
        &fx.ldland,
        &fx.kcbot,
        &fx.kctop,
        None,
        None,
    )
    .unwrap();
    let mid = nlev - 2;
    acc.feed_chunk(
        &fx.p[mid..],
        &fx.t[mid..],
        &fx.plu[mid..],
        &fx.pmfu[mid..],
        &fx.p_half[mid..nlev],
        &fx.geoh[mid..nlev],
        &fx.geof[mid..],
        &fx.pfplcl[mid + 1..],
        &fx.pfplcn[mid + 1..],
        None,
        mid,
        nlev,
    )
    .unwrap();

    // Introduce inversion across chunk boundary (level mid-1 has p > level mid)
    let mut bad_p = fx.p[..mid].to_vec();
    bad_p[mid - 1] = fx.p[mid] + 5_000.0;
    assert!(matches!(
        acc.feed_chunk(
            &bad_p,
            &fx.t[..mid],
            &fx.plu[..mid],
            &fx.pmfu[..mid],
            &fx.p_half[..mid],
            &fx.geoh[..mid],
            &fx.geof[..mid],
            &fx.pfplcl[1..mid + 1],
            &fx.pfplcn[1..mid + 1],
            None,
            0,
            mid,
        ),
        Err(FullposError::InvalidArgument(_))
    ));

    // Re-feeding valid upper chunk succeeds because expected_k_stop was not mutated
    assert!(acc
        .feed_chunk(
            &fx.p[..mid],
            &fx.t[..mid],
            &fx.plu[..mid],
            &fx.pmfu[..mid],
            &fx.p_half[..mid],
            &fx.geoh[..mid],
            &fx.geof[..mid],
            &fx.pfplcl[1..mid + 1],
            &fx.pfplcn[1..mid + 1],
            None,
            0,
            mid,
        )
        .is_ok());

    // Split-chunk vs monolithic parity when chunk top boundary has non-positive pressure (p[mid] <= 0)
    for bad_top_p in [0.0_f64, -500.0_f64] {
        let mut p_nonpos = fx.p.clone();
        p_nonpos[mid] = bad_top_p;
        let mono_res = diagnose_lightning_batch(
            &p_nonpos,
            &fx.p_half,
            &fx.geoh,
            &fx.geof,
            &fx.t,
            &fx.plu,
            &fx.pmfu,
            &fx.pfplcl,
            &fx.pfplcn,
            None,
            &fx.pgaw,
            &fx.cape,
            &fx.ldcum,
            &fx.ldland,
            &fx.kcbot,
            &fx.kctop,
            nlev,
            1,
            LightningMode::Lopez2016,
            None,
        )
        .unwrap();

        let mut split_acc = StreamingLightningAccumulator::new(
            nlev,
            1,
            LightningMode::Lopez2016,
            &fx.p_half[nlev..],
            &fx.geoh[nlev..],
            &fx.pgaw,
            &fx.cape,
            &fx.ldcum,
            &fx.ldland,
            &fx.kcbot,
            &fx.kctop,
            None,
            None,
        )
        .unwrap();
        split_acc
            .feed_chunk(
                &p_nonpos[mid..],
                &fx.t[mid..],
                &fx.plu[mid..],
                &fx.pmfu[mid..],
                &fx.p_half[mid..nlev],
                &fx.geoh[mid..nlev],
                &fx.geof[mid..],
                &fx.pfplcl[mid + 1..],
                &fx.pfplcn[mid + 1..],
                None,
                mid,
                nlev,
            )
            .unwrap();
        split_acc
            .feed_chunk(
                &p_nonpos[..mid],
                &fx.t[..mid],
                &fx.plu[..mid],
                &fx.pmfu[..mid],
                &fx.p_half[..mid],
                &fx.geoh[..mid],
                &fx.geof[..mid],
                &fx.pfplcl[1..mid + 1],
                &fx.pfplcn[1..mid + 1],
                None,
                0,
                mid,
            )
            .unwrap();
        let split_res = split_acc.finalize().unwrap();
        assert!(mono_res.flash_total[0].is_nan());
        assert_eq!(mono_res.flash_total.len(), split_res.flash_total.len());
        for (a, b) in mono_res
            .flash_total
            .iter()
            .zip(split_res.flash_total.iter())
        {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        for (a, b) in mono_res.flash_ctg.iter().zip(split_res.flash_ctg.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
    }

    // Keep fx mutable reference clean
    fx.p.clear();
}

#[test]
fn lightning_nonpositive_psfc_poisons_only_affected_column() {
    let mut fx = build_convective_fixture(2);
    let nlev = fx.nlev;
    let ncol = fx.ncol;
    let n_full = nlev * ncol;

    // Reference healthy column 1 outputs
    let healthy = fx.run(LightningMode::Lopez2016, false, None).unwrap();

    // Poison column 0 surface pressure with 0.0 (and also check negative p_sfc)
    for bad_psfc in [0.0_f64, -250.0_f64] {
        fx.p_half[n_full] = bad_psfc;
        let mut acc = StreamingLightningAccumulator::new(
            nlev,
            ncol,
            LightningMode::Lopez2016,
            &fx.p_half[n_full..],
            &fx.geoh[n_full..],
            &fx.pgaw,
            &fx.cape,
            &fx.ldcum,
            &fx.ldland,
            &fx.kcbot,
            &fx.kctop,
            None,
            None,
        )
        .unwrap();

        // Run twice across reset() to verify sanitized last_p_half seeding persists
        for _run in 0..2 {
            let chunk_ranges = [(12, 20), (0, 12)];
            for &(ks, ke) in &chunk_ranges {
                let (s, e) = (ks * ncol, ke * ncol);
                let (sb, eb) = ((ks + 1) * ncol, (ke + 1) * ncol);
                acc.feed_chunk(
                    &fx.p[s..e],
                    &fx.t[s..e],
                    &fx.plu[s..e],
                    &fx.pmfu[s..e],
                    &fx.p_half[s..e],
                    &fx.geoh[s..e],
                    &fx.geof[s..e],
                    &fx.pfplcl[sb..eb],
                    &fx.pfplcn[sb..eb],
                    None,
                    ks,
                    ke,
                )
                .unwrap();
            }
            let out = acc.finalize().unwrap();
            assert!(!out.ldlinox[0]);
            assert!(out.flash_total[0].is_nan());
            assert!(out.flash_ctg[0].is_nan());
            assert!(out.cloud_ice_kg_m2[0].is_nan());
            assert!(out.charge_rate[0].is_nan());

            assert!(out.ldlinox[1]);
            assert!(out.flash_total[1].is_finite() && out.flash_total[1] > 0.0);
            assert_eq!(
                out.flash_total[1].to_bits(),
                healthy.flash_total[1].to_bits()
            );
            assert_eq!(out.flash_ctg[1].to_bits(), healthy.flash_ctg[1].to_bits());

            acc.reset();
        }
    }
}

#[test]
fn lightning_negative_p_half_top_poisons_only_affected_column() {
    let mut fx = build_convective_fixture(2);
    let nlev = fx.nlev;
    let ncol = fx.ncol;
    let n_full = nlev * ncol;

    // Healthy reference in Lopez2005V1 (computes cloud_ice_kg_m2 via dp = prev_p_half - ph_top)
    let healthy = fx.run(LightningMode::Lopez2005V1, false, None).unwrap();
    assert!(healthy.cloud_ice_kg_m2[0].is_finite() && healthy.cloud_ice_kg_m2[0] > 0.0);

    // Inject unphysical negative p_half_top = -5000.0 in column 0 inside the convective layer
    let k_bad = 6usize;
    fx.p_half[k_bad * ncol] = -5000.0;

    let mut acc = StreamingLightningAccumulator::new(
        nlev,
        ncol,
        LightningMode::Lopez2005V1,
        &fx.p_half[n_full..],
        &fx.geoh[n_full..],
        &fx.pgaw,
        &fx.cape,
        &fx.ldcum,
        &fx.ldland,
        &fx.kcbot,
        &fx.kctop,
        None,
        None,
    )
    .unwrap();
    acc.feed_chunk(
        &fx.p,
        &fx.t,
        &fx.plu,
        &fx.pmfu,
        &fx.p_half[..n_full],
        &fx.geoh[..n_full],
        &fx.geof,
        &fx.pfplcl[ncol..],
        &fx.pfplcn[ncol..],
        None,
        0,
        nlev,
    )
    .unwrap();
    let out = acc.finalize().unwrap();
    assert!(!out.ldlinox[0]);
    assert!(out.cloud_ice_kg_m2[0].is_nan());
    assert!(out.flash_total[0].is_nan());
    assert!(out.ldlinox[1]);
    assert_eq!(
        out.cloud_ice_kg_m2[1].to_bits(),
        healthy.cloud_ice_kg_m2[1].to_bits()
    );
    assert_eq!(
        out.flash_total[1].to_bits(),
        healthy.flash_total[1].to_bits()
    );

    // Hybrid-pressure grid with p_half_top == 0.0 at model top (k_glob == 0) must remain valid
    let mut fx_zero_top = build_convective_fixture(1);
    fx_zero_top.p_half[0] = 0.0;
    let zero_top = fx_zero_top
        .run(LightningMode::Lopez2005V1, false, None)
        .unwrap();
    assert!(zero_top.ldlinox[0]);
    assert!(zero_top.cloud_ice_kg_m2[0].is_finite() && zero_top.cloud_ice_kg_m2[0] > 0.0);
    assert!(zero_top.flash_total[0].is_finite() && zero_top.flash_total[0] > 0.0);
}

#[test]
fn lightning_interior_zero_p_half_rejected_monolithic_and_streaming() {
    let nlev = 3usize;
    let ncol = 1usize;
    let p = [15_000.0_f64, 35_000.0, 75_000.0];
    let p_half_bad = [10_000.0_f64, 0.0, 50_000.0, 100_000.0];
    let geoh = [12_000.0 * RG, 8_000.0 * RG, 4_000.0 * RG, 0.0];
    let geof = [10_000.0 * RG, 6_000.0 * RG, 2_000.0 * RG];
    let t = [230.0_f64, 255.0, 285.0];
    let plu = [1.0e-3_f64, 2.0e-3, 1.0e-3];
    let pmfu = [0.1_f64, 0.2, 0.1];
    let pfplcl = [0.0_f64, 1.0e-4, 2.0e-4, 3.0e-4];
    let pfplcn = [0.0_f64, 5.0e-5, 1.0e-4, 1.5e-4];
    let pgaw = [1.0e-5_f64];
    let cape = [1500.0_f64];
    let ldcum = [true];
    let ldland = [true];
    let kcbot = [2_u32];
    let kctop = [0_u32];

    // Monolithic feed_chunk rejects interior 0.0 Pa half-level pressure.
    let mut mono_acc = StreamingLightningAccumulator::new(
        nlev,
        ncol,
        LightningMode::Lopez2005V1,
        &p_half_bad[nlev * ncol..],
        &geoh[nlev * ncol..],
        &pgaw,
        &cape,
        &ldcum,
        &ldland,
        &kcbot,
        &kctop,
        None,
        None,
    )
    .unwrap();
    let err_mono = mono_acc.feed_chunk(
        &p,
        &t,
        &plu,
        &pmfu,
        &p_half_bad[..nlev * ncol],
        &geoh[..nlev * ncol],
        &geof,
        &pfplcl[ncol..],
        &pfplcn[ncol..],
        None,
        0,
        nlev,
    );
    assert!(matches!(err_mono, Err(FullposError::InvalidArgument(_))));

    // 1-level bottom-up streaming chunks also reject across the chunk seam.
    let mut stream_acc = StreamingLightningAccumulator::new(
        nlev,
        ncol,
        LightningMode::Lopez2005V1,
        &p_half_bad[nlev * ncol..],
        &geoh[nlev * ncol..],
        &pgaw,
        &cape,
        &ldcum,
        &ldland,
        &kcbot,
        &kctop,
        None,
        None,
    )
    .unwrap();
    let mut stream_err = None;
    for k in (0..nlev).rev() {
        let res = stream_acc.feed_chunk(
            &p[k..k + 1],
            &t[k..k + 1],
            &plu[k..k + 1],
            &pmfu[k..k + 1],
            &p_half_bad[k..k + 1],
            &geoh[k..k + 1],
            &geof[k..k + 1],
            &pfplcl[k + 1..k + 2],
            &pfplcn[k + 1..k + 2],
            None,
            k,
            k + 1,
        );
        if let Err(e) = res {
            stream_err = Some(e);
            break;
        }
    }
    assert!(matches!(stream_err, Some(FullposError::InvalidArgument(_))));

    // Valid profile with p_half[0] == 0.0 matches monolithically and with 1-level chunks.
    let p_half_ok = [0.0_f64, 25_000.0, 50_000.0, 100_000.0];
    let mut ok_mono = StreamingLightningAccumulator::new(
        nlev,
        ncol,
        LightningMode::Lopez2005V1,
        &p_half_ok[nlev * ncol..],
        &geoh[nlev * ncol..],
        &pgaw,
        &cape,
        &ldcum,
        &ldland,
        &kcbot,
        &kctop,
        None,
        None,
    )
    .unwrap();
    ok_mono
        .feed_chunk(
            &p,
            &t,
            &plu,
            &pmfu,
            &p_half_ok[..nlev * ncol],
            &geoh[..nlev * ncol],
            &geof,
            &pfplcl[ncol..],
            &pfplcn[ncol..],
            None,
            0,
            nlev,
        )
        .unwrap();
    let res_mono = ok_mono.finalize().unwrap();

    let mut ok_stream = StreamingLightningAccumulator::new(
        nlev,
        ncol,
        LightningMode::Lopez2005V1,
        &p_half_ok[nlev * ncol..],
        &geoh[nlev * ncol..],
        &pgaw,
        &cape,
        &ldcum,
        &ldland,
        &kcbot,
        &kctop,
        None,
        None,
    )
    .unwrap();
    for k in (0..nlev).rev() {
        ok_stream
            .feed_chunk(
                &p[k..k + 1],
                &t[k..k + 1],
                &plu[k..k + 1],
                &pmfu[k..k + 1],
                &p_half_ok[k..k + 1],
                &geoh[k..k + 1],
                &geof[k..k + 1],
                &pfplcl[k + 1..k + 2],
                &pfplcn[k + 1..k + 2],
                None,
                k,
                k + 1,
            )
            .unwrap();
    }
    let res_stream = ok_stream.finalize().unwrap();
    assert_eq!(
        res_mono.cloud_ice_kg_m2[0].to_bits(),
        res_stream.cloud_ice_kg_m2[0].to_bits()
    );
    assert_eq!(
        res_mono.flash_total[0].to_bits(),
        res_stream.flash_total[0].to_bits()
    );
}

#[test]
fn lightning_nox_poisons_negative_half_pressure_and_rejects_interior_zero() {
    let nlev = 12usize;
    let ncol = 2usize;
    let mut p_half_clean = vec![0.0_f64; (nlev + 1) * ncol];
    let mut geoh = vec![0.0_f64; (nlev + 1) * ncol];
    let mut geof = vec![0.0_f64; nlev * ncol];
    let mut t = vec![0.0_f64; nlev * ncol];
    let mut p = vec![0.0_f64; nlev * ncol];
    let plu = vec![1.5e-3_f64; nlev * ncol];
    let pmfu = vec![0.15_f64; nlev * ncol];
    let mut pfplcl = vec![0.0_f64; (nlev + 1) * ncol];
    let mut pfplcn = vec![0.0_f64; (nlev + 1) * ncol];

    for k in 0..=nlev {
        let frac = (k as f64) / (nlev as f64);
        let ph = frac * 100_000.0;
        let gh = (1.0 - frac) * 20_000.0 * RG;
        for j in 0..ncol {
            p_half_clean[k * ncol + j] = ph;
            geoh[k * ncol + j] = gh;
            pfplcl[k * ncol + j] = frac * 3.0e-4;
            pfplcn[k * ncol + j] = frac * 1.5e-4;
        }
    }
    for k in 0..nlev {
        let frac = (k as f64) / ((nlev - 1) as f64);
        let tk = 210.0 + frac * 85.0;
        for j in 0..ncol {
            geof[k * ncol + j] = 0.5 * (geoh[k * ncol + j] + geoh[(k + 1) * ncol + j]);
            p[k * ncol + j] = 0.5 * (p_half_clean[k * ncol + j] + p_half_clean[(k + 1) * ncol + j]);
            t[k * ncol + j] = tk;
        }
    }

    let lat = [0.5_f64, 0.5];
    let ldland = [true, true];
    let ldlinox = [true, true];
    let ldcum = [true, true];
    let kctop = [1_u32, 1];
    let kcbot = [(nlev - 1) as u32, (nlev - 1) as u32];
    let ftot = [10.0_f64, 10.0];
    let fctg = [3.0_f64, 3.0];
    let pgaw = [1.0e-5_f64, 1.0e-5];
    let cape = [1500.0_f64, 1500.0];

    for ligh_cshape in [true, false] {
        let mut cc = ConvectionConstants::default();
        cc.ligh_cshape = ligh_cshape;

        // Clean profile with valid TOA p_half[0] == 0.0 succeeds with non-negative emissions.
        let clean = diagnose_lightning_nox_batch_with_constants(
            &lat,
            &p_half_clean,
            &geoh,
            &geof,
            &t,
            &ldland,
            &ldlinox,
            &kctop,
            &ftot,
            &fctg,
            nlev,
            ncol,
            None,
            Some(&cc),
        )
        .unwrap();
        assert!(clean.no_emission_2d[0].is_finite() && clean.no_emission_2d[0] > 0.0);
        for k in 0..nlev {
            let v0 = clean.no_emission_3d[k * ncol];
            assert!(v0.is_finite() && v0 >= 0.0);
        }

        // Negative interior half-level pressure in col 1 poisons col 1 to NaN and preserves col 0.
        let mut ph_neg_int = p_half_clean.clone();
        ph_neg_int[3 * ncol + 1] = -500.0;
        let out_neg_int = diagnose_lightning_nox_batch_with_constants(
            &lat,
            &ph_neg_int,
            &geoh,
            &geof,
            &t,
            &ldland,
            &ldlinox,
            &kctop,
            &ftot,
            &fctg,
            nlev,
            ncol,
            None,
            Some(&cc),
        )
        .unwrap();
        assert_eq!(
            out_neg_int.no_emission_2d[0].to_bits(),
            clean.no_emission_2d[0].to_bits()
        );
        assert!(out_neg_int.no_emission_2d[1].is_nan());
        for k in 0..nlev {
            assert_eq!(
                out_neg_int.no_emission_3d[k * ncol].to_bits(),
                clean.no_emission_3d[k * ncol].to_bits()
            );
            assert!(out_neg_int.no_emission_3d[k * ncol + 1].is_nan());
        }

        // Negative surface half-level pressure in col 1 poisons col 1 to NaN and preserves col 0.
        let mut ph_neg_sfc = p_half_clean.clone();
        ph_neg_sfc[nlev * ncol + 1] = -500.0;
        let out_neg_sfc = diagnose_lightning_nox_batch_with_constants(
            &lat,
            &ph_neg_sfc,
            &geoh,
            &geof,
            &t,
            &ldland,
            &ldlinox,
            &kctop,
            &ftot,
            &fctg,
            nlev,
            ncol,
            None,
            Some(&cc),
        )
        .unwrap();
        assert_eq!(
            out_neg_sfc.no_emission_2d[0].to_bits(),
            clean.no_emission_2d[0].to_bits()
        );
        assert!(out_neg_sfc.no_emission_2d[1].is_nan());
        for k in 0..nlev {
            assert!(out_neg_sfc.no_emission_3d[k * ncol + 1].is_nan());
        }

        // Coupled diagnose_lightning_and_nox poisons col 1 consistently on negative interior p_half.
        let coupled_neg = diagnose_lightning_and_nox_batch_with_constants(
            &p,
            &ph_neg_int,
            &geoh,
            &geof,
            &t,
            &plu,
            &pmfu,
            &pfplcl,
            &pfplcn,
            None,
            &pgaw,
            &lat,
            &cape,
            &ldcum,
            &ldland,
            &kcbot,
            &kctop,
            nlev,
            ncol,
            LightningMode::Lopez2005V1,
            None,
            Some(&cc),
        )
        .unwrap();
        assert!(coupled_neg.lightning.flash_total[0].is_finite());
        assert!(coupled_neg.lightning.flash_total[1].is_nan());
        assert!(coupled_neg.nox.no_emission_2d[0].is_finite());
        assert!(coupled_neg.nox.no_emission_2d[1].is_nan());
        for k in 0..nlev {
            assert!(coupled_neg.nox.no_emission_3d[k * ncol + 1].is_nan());
        }

        // Interior 0.0 Pa is rejected consistently by both standalone NOx and coupled lightning+NOx.
        let mut ph_zero_int = p_half_clean.clone();
        ph_zero_int[3 * ncol + 1] = 0.0;
        let err_nox = diagnose_lightning_nox_batch_with_constants(
            &lat,
            &ph_zero_int,
            &geoh,
            &geof,
            &t,
            &ldland,
            &ldlinox,
            &kctop,
            &ftot,
            &fctg,
            nlev,
            ncol,
            None,
            Some(&cc),
        );
        assert!(matches!(err_nox, Err(FullposError::InvalidArgument(_))));

        let err_coupled = diagnose_lightning_and_nox_batch_with_constants(
            &p,
            &ph_zero_int,
            &geoh,
            &geof,
            &t,
            &plu,
            &pmfu,
            &pfplcl,
            &pfplcn,
            None,
            &pgaw,
            &lat,
            &cape,
            &ldcum,
            &ldland,
            &kcbot,
            &kctop,
            nlev,
            ncol,
            LightningMode::Lopez2005V1,
            None,
            Some(&cc),
        );
        assert!(matches!(err_coupled, Err(FullposError::InvalidArgument(_))));
    }
}

#[test]
fn streaming_lightning_finalize_completeness_contract() {
    let mut fx = build_convective_fixture(2);
    fx.kctop = vec![10, 11];
    let nlev = fx.nlev;
    let ncol = 2;

    let ref_out = diagnose_lightning_batch_with_constants(
        &fx.p,
        &fx.p_half,
        &fx.geoh,
        &fx.geof,
        &fx.t,
        &fx.plu,
        &fx.pmfu,
        &fx.pfplcl,
        &fx.pfplcn,
        Some(&fx.pqpfroz),
        &fx.pgaw,
        &fx.cape,
        &fx.ldcum,
        &fx.ldland,
        &fx.kcbot,
        &fx.kctop,
        nlev,
        ncol,
        LightningMode::Lopez2016,
        None,
        None,
    )
    .unwrap();

    // Zero-chunk finalize rejected even when all columns are pre-marked done (ldcum = false)
    let mut acc_pre_done = StreamingLightningAccumulator::<f64>::new(
        nlev,
        ncol,
        LightningMode::Lopez2016,
        &fx.p_half[nlev * ncol..],
        &fx.geoh[nlev * ncol..],
        &fx.pgaw,
        &fx.cape,
        &[false, false],
        &fx.ldland,
        &fx.kcbot,
        &fx.kctop,
        None,
        None,
    )
    .unwrap();
    assert!(acc_pre_done.all_done());
    assert!(matches!(
        acc_pre_done.finalize(),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        acc_pre_done.finalize_with_consume(true),
        Err(FullposError::InvalidArgument(_))
    ));

    // Zero-chunk finalize rejected when ncol == 0
    let acc_empty = StreamingLightningAccumulator::<f64>::new(
        nlev,
        0,
        LightningMode::Lopez2016,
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
    )
    .unwrap();
    assert!(matches!(
        acc_empty.finalize(),
        Err(FullposError::InvalidArgument(_))
    ));

    // Active convective columns: 0-chunk -> partial (usable) -> early-exit -> post-consume
    let mut acc = StreamingLightningAccumulator::<f64>::new(
        nlev,
        ncol,
        LightningMode::Lopez2016,
        &fx.p_half[nlev * ncol..],
        &fx.geoh[nlev * ncol..],
        &fx.pgaw,
        &fx.cape,
        &fx.ldcum,
        &fx.ldland,
        &fx.kcbot,
        &fx.kctop,
        None,
        None,
    )
    .unwrap();
    let err0 = acc.finalize().unwrap_err();
    assert!(matches!(err0, FullposError::InvalidArgument(_)));
    assert!(err0.to_string().contains("StreamingLightningAccumulator"));

    // Partial chunk [16, 20) does not reach kctop=[10, 11] -> rejected and stays usable
    let s1 = 16 * ncol;
    let e1 = 20 * ncol;
    let done_partial = acc
        .feed_chunk(
            &fx.p[s1..e1],
            &fx.t[s1..e1],
            &fx.plu[s1..e1],
            &fx.pmfu[s1..e1],
            &fx.p_half[s1..e1],
            &fx.geoh[s1..e1],
            &fx.geof[s1..e1],
            &fx.pfplcl[s1 + ncol..e1 + ncol],
            &fx.pfplcn[s1 + ncol..e1 + ncol],
            Some(&fx.pqpfroz[s1..e1]),
            16,
            20,
        )
        .unwrap();
    assert!(!done_partial);
    assert!(matches!(
        acc.finalize(),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        acc.finalize_with_consume(true),
        Err(FullposError::InvalidArgument(_))
    ));

    // Next chunk [9, 16) finishes all columns -> valid early exit before k=0
    let s2 = 9 * ncol;
    let e2 = 16 * ncol;
    let done_early = acc
        .feed_chunk(
            &fx.p[s2..e2],
            &fx.t[s2..e2],
            &fx.plu[s2..e2],
            &fx.pmfu[s2..e2],
            &fx.p_half[s2..e2],
            &fx.geoh[s2..e2],
            &fx.geof[s2..e2],
            &fx.pfplcl[s2 + ncol..e2 + ncol],
            &fx.pfplcn[s2 + ncol..e2 + ncol],
            Some(&fx.pqpfroz[s2..e2]),
            9,
            16,
        )
        .unwrap();
    assert!(done_early);
    let out_early = acc.finalize().unwrap();
    assert_eq!(out_early.ldlinox, ref_out.ldlinox);
    for j in 0..ncol {
        assert!((out_early.flash_total[j] - ref_out.flash_total[j]).abs() <= 1e-12);
    }
    let out_consumed = acc.finalize_with_consume(true).unwrap();
    assert_eq!(out_consumed.ldlinox, ref_out.ldlinox);
    assert!(matches!(
        acc.finalize(),
        Err(FullposError::NumericalError(_))
    ));
    assert!(matches!(
        acc.finalize_with_consume(true),
        Err(FullposError::NumericalError(_))
    ));
}
