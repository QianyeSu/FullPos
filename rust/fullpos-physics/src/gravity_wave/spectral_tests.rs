use fullpos_core::constants::{RA, RD, RG, RPI};
use fullpos_core::streaming::STREAM_TILE_COLS;
use fullpos_core::{FullposError, ThermodynamicConstants};

use super::spectral::{
    diagnose_spectral_gwd_batch, diagnose_spectral_gwd_batch_with_constants,
    diagnose_spectral_gwd_simplified_batch, diagnose_spectral_gwd_simplified_batch_with_constants,
    SpectralGwdBatch, SpectralGwdVariant, SPECTRAL_BINS_OPERATIONAL, SPECTRAL_BINS_SIMPLIFIED,
};
use super::{compute_gwd_levels_from_pressure, GravityWaveConstants, GwdLevels};

struct SpectralColumnFixture {
    nlev: usize,
    ncol: usize,
    t: Vec<f64>,
    u: Vec<f64>,
    v: Vec<f64>,
    p: Vec<f64>,
    p_h: Vec<f64>,
    geom: Vec<f64>,
    lat: Vec<f64>,
    gaw: Vec<f64>,
    precip: Vec<f64>,
    levels: GwdLevels,
}

fn make_column_fixture(nlev: usize, ncol: usize, with_shear: bool) -> SpectralColumnFixture {
    let mut t = vec![0.0; nlev * ncol];
    let mut u = vec![0.0; nlev * ncol];
    let mut v = vec![0.0; nlev * ncol];
    let mut p = vec![0.0; nlev * ncol];
    let mut p_h = vec![0.0; (nlev + 1) * ncol];
    let mut geom = vec![0.0; nlev * ncol];
    let mut p_ref = vec![0.0; nlev];

    let p_top = 100.0_f64;
    let p_sfc = 100_000.0_f64;
    let ratio = (p_sfc / p_top).powf(1.0 / (nlev as f64));
    for j in 0..ncol {
        let lat_factor = ((j as f64) * 0.37).sin();
        p_h[j] = p_top * 0.5;
        for k in 0..nlev {
            let ph_bot = p_top * ratio.powi((k + 1) as i32);
            let ph_top = if k == 0 { p_h[j] } else { p_h[k * ncol + j] };
            p_h[(k + 1) * ncol + j] = ph_bot;
            let pk = 0.5 * (ph_top + ph_bot);
            let idx = k * ncol + j;
            p[idx] = pk;
            if j == 0 {
                p_ref[k] = pk;
            }
            let sigma = pk / p_sfc;
            t[idx] = 215.0 + 65.0 * sigma.powf(0.25) + 2.0 * lat_factor;
            geom[idx] = -RD * 245.0 * sigma.ln();
            if with_shear {
                let jet = (-((sigma - 0.15) / 0.12).powi(2)).exp();
                u[idx] = 8.0 + 42.0 * (1.0 - sigma) + 18.0 * jet * (1.0 + 0.2 * lat_factor);
                v[idx] = -3.0 + 12.0 * (1.0 - sigma) * lat_factor;
            }
        }
    }

    let levels = compute_gwd_levels_from_pressure(&p_ref, None, None, None).unwrap();
    let lat: Vec<f64> = (0..ncol)
        .map(|j| -0.9 + 1.8 * ((j as f64) / (ncol.max(2) as f64)))
        .collect();
    let gaw = vec![1.0 / (256.0 * 128.0); ncol];
    let precip: Vec<f64> = (0..ncol).map(|j| 1.0e-4 * ((j % 5) as f64)).collect();

    SpectralColumnFixture {
        nlev,
        ncol,
        t,
        u,
        v,
        p,
        p_h,
        geom,
        lat,
        gaw,
        precip,
        levels,
    }
}

fn run_wms(
    fix: &SpectralColumnFixture,
    gwd: Option<&GravityWaveConstants>,
) -> SpectralGwdBatch<f64> {
    diagnose_spectral_gwd_batch_with_constants(
        &fix.t,
        &fix.u,
        &fix.v,
        &fix.p,
        &fix.p_h,
        &fix.geom,
        &fix.lat,
        &fix.gaw,
        Some(&fix.precip),
        None,
        fix.nlev,
        fix.ncol,
        Some(fix.levels),
        None,
        None,
        None,
        gwd,
    )
    .unwrap()
}

fn run_wmss(
    fix: &SpectralColumnFixture,
    gwd: Option<&GravityWaveConstants>,
) -> SpectralGwdBatch<f64> {
    diagnose_spectral_gwd_simplified_batch_with_constants(
        &fix.t,
        &fix.u,
        &fix.v,
        &fix.p,
        &fix.p_h,
        &fix.geom,
        &fix.lat,
        &fix.gaw,
        fix.nlev,
        fix.ncol,
        Some(fix.levels),
        None,
        None,
        gwd,
    )
    .unwrap()
}

fn assert_momentum_conserved(fix: &SpectralColumnFixture, out: &SpectralGwdBatch<f64>) {
    for j in 0..fix.ncol {
        let mut integral_u = 0.0;
        let mut integral_v = 0.0;
        for k in 0..fix.nlev {
            let dp = fix.p_h[(k + 1) * fix.ncol + j] - fix.p_h[k * fix.ncol + j];
            integral_u += out.tenu[k * fix.ncol + j] * dp / RG;
            integral_v += out.tenv[k * fix.ncol + j] * dp / RG;
        }
        assert!(
            integral_u.abs() < 1.0e-13,
            "zonal momentum leak {integral_u}"
        );
        assert!(
            integral_v.abs() < 1.0e-13,
            "meridional momentum leak {integral_v}"
        );
        assert_eq!(out.flux_u[j], 0.0);
        assert_eq!(out.flux_v[j], 0.0);
        assert_eq!(out.flux_u[fix.nlev * fix.ncol + j], 0.0);
        assert_eq!(out.flux_v[fix.nlev * fix.ncol + j], 0.0);
    }
}

#[test]
fn test_spectral_variant_metadata_and_defaults() {
    assert_eq!(
        SpectralGwdVariant::default(),
        SpectralGwdVariant::Operational32
    );
    assert_eq!(
        SpectralGwdVariant::Operational32.num_bins(),
        SPECTRAL_BINS_OPERATIONAL
    );
    assert_eq!(
        SpectralGwdVariant::Simplified20.num_bins(),
        SPECTRAL_BINS_SIMPLIFIED
    );
    assert_eq!(SpectralGwdVariant::Operational32.min_wave_speed(), 0.50);
    assert_eq!(SpectralGwdVariant::Simplified20.min_wave_speed(), 0.25);
}

#[test]
fn test_spectral_validation_errors_and_empty_batch() {
    let fix = make_column_fixture(12, 2, true);
    assert!(diagnose_spectral_gwd_batch(
        &fix.t[..2],
        &fix.u[..2],
        &fix.v[..2],
        &fix.p[..2],
        &fix.p_h[..4],
        &fix.geom[..2],
        &fix.lat,
        &fix.gaw,
        None,
        None,
        1,
        2,
        None,
        None,
        None,
        None,
    )
    .is_err());
    assert!(diagnose_spectral_gwd_batch(
        &fix.t[..10],
        &fix.u,
        &fix.v,
        &fix.p,
        &fix.p_h,
        &fix.geom,
        &fix.lat,
        &fix.gaw,
        None,
        None,
        12,
        2,
        None,
        None,
        None,
        None,
    )
    .is_err());
    assert!(diagnose_spectral_gwd_batch(
        &fix.t,
        &fix.u,
        &fix.v,
        &fix.p,
        &fix.p_h,
        &fix.geom,
        &fix.lat,
        &fix.gaw,
        Some(&[0.0]),
        None,
        12,
        2,
        None,
        None,
        None,
        None,
    )
    .is_err());
    assert!(diagnose_spectral_gwd_batch(
        &fix.t,
        &fix.u,
        &fix.v,
        &fix.p,
        &fix.p_h,
        &fix.geom,
        &fix.lat,
        &fix.gaw,
        None,
        None,
        12,
        2,
        None,
        Some(3),
        None,
        None,
    )
    .is_err());
    assert!(diagnose_spectral_gwd_batch(
        &fix.t,
        &fix.u,
        &fix.v,
        &fix.p,
        &fix.p_h,
        &fix.geom,
        &fix.lat,
        &fix.gaw,
        None,
        None,
        12,
        2,
        None,
        None,
        Some(0.0),
        None,
    )
    .is_err());

    let empty = diagnose_spectral_gwd_batch::<f64>(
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
        12,
        0,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(empty.tenu.is_empty() && empty.tenv.is_empty());
    assert!(empty.flux_u.is_empty() && empty.flux_v.is_empty());
}

#[test]
fn test_spectral_rest_symmetry_and_shear_conservation() {
    let rest = make_column_fixture(24, 3, false);
    let out_wms_rest = run_wms(&rest, None);
    let out_wmss_rest = run_wmss(&rest, None);
    for out in [&out_wms_rest, &out_wmss_rest] {
        assert!(out.tenu.iter().all(|&x| x.abs() < 1.0e-13));
        assert!(out.tenv.iter().all(|&x| x.abs() < 1.0e-13));
        assert!(out.flux_u.iter().all(|&x| x.abs() < 1.0e-14));
        assert!(out.flux_v.iter().all(|&x| x.abs() < 1.0e-14));
    }

    let shear = make_column_fixture(24, 4, true);
    let out_wms = diagnose_spectral_gwd_batch(
        &shear.t,
        &shear.u,
        &shear.v,
        &shear.p,
        &shear.p_h,
        &shear.geom,
        &shear.lat,
        &shear.gaw,
        Some(&shear.precip),
        None,
        shear.nlev,
        shear.ncol,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    let out_wms_const = run_wms(&shear, Some(&GravityWaveConstants::default()));
    assert_eq!(out_wms, out_wms_const);
    assert_momentum_conserved(&shear, &out_wms);

    let out_wmss = diagnose_spectral_gwd_simplified_batch(
        &shear.t,
        &shear.u,
        &shear.v,
        &shear.p,
        &shear.p_h,
        &shear.geom,
        &shear.lat,
        &shear.gaw,
        shear.nlev,
        shear.ncol,
        None,
        None,
        None,
    )
    .unwrap();
    let out_wmss_const = run_wmss(&shear, Some(&GravityWaveConstants::default()));
    assert_eq!(out_wmss, out_wmss_const);
    assert_momentum_conserved(&shear, &out_wmss);

    assert!(out_wms.tenu.iter().any(|&x| x.abs() > 1.0e-6));
    assert!(out_wmss.tenu.iter().any(|&x| x.abs() > 1.0e-6));
    for k in (shear.levels.nlaunch + 1)..shear.nlev {
        for j in 0..shear.ncol {
            assert_eq!(out_wms.tenu[k * shear.ncol + j], 0.0);
            assert_eq!(out_wmss.tenu[k * shear.ncol + j], 0.0);
        }
    }
}

#[test]
fn test_spectral_wms_options_ngauss_nslope_gptwo_lgacalc_lgindl() {
    let fix = make_column_fixture(24, 3, true);
    let base = run_wms(&fix, None);

    // NGAUSS = 3 is a no-op branch matching LOZPR = false.
    let c_ng3 = GravityWaveConstants {
        ngauss: 3,
        ..GravityWaveConstants::default()
    };
    let c_nolo = GravityWaveConstants {
        lozpr: false,
        ..GravityWaveConstants::default()
    };
    assert_eq!(run_wms(&fix, Some(&c_ng3)), run_wms(&fix, Some(&c_nolo)));

    // NGAUSS = 1 uses precip; NGAUSS = 4 centers Gaussian at 50S.
    let c_ng1 = GravityWaveConstants {
        ngauss: 1,
        ..GravityWaveConstants::default()
    };
    let out_ng1 = run_wms(&fix, Some(&c_ng1));
    assert_ne!(out_ng1, base);
    assert_momentum_conserved(&fix, &out_ng1);

    let c_ng4 = GravityWaveConstants {
        ngauss: 4,
        ..GravityWaveConstants::default()
    };
    let out_ng4 = run_wms(&fix, Some(&c_ng4));
    assert_ne!(out_ng4, base);
    assert_momentum_conserved(&fix, &out_ng4);

    // NSLOPE in {-1, 0, 1, 2} + LGSATL + GPTWO = 3.0 + LGACALC
    for nslope in [-1, 0, 1, 2] {
        for lgsatl in [false, true] {
            let c = GravityWaveConstants {
                nslope,
                lgsatl,
                gptwo: if nslope == 2 { 3.0 } else { 2.0 },
                lgacalc: nslope == 0,
                ..GravityWaveConstants::default()
            };
            let out = run_wms(&fix, Some(&c));
            assert_momentum_conserved(&fix, &out);
        }
    }

    // LGINDL makes launch-level ZFCT independent of column temperature anomaly.
    let mut fix_hot = make_column_fixture(24, 1, true);
    fix_hot.t.iter_mut().for_each(|x| *x += 25.0);
    let c_lgindl = GravityWaveConstants {
        lgindl: true,
        ..GravityWaveConstants::default()
    };
    let out_cool = run_wms(&fix, Some(&c_lgindl));
    let out_hot = run_wms(&fix_hot, Some(&c_lgindl));
    assert_ne!(out_cool, base);
    assert_momentum_conserved(&fix_hot, &out_hot);

    let st_preh: Vec<f64> = (0..=fix.nlev).map(|k| fix.p_h[k * fix.ncol]).collect();
    let st_phi: Vec<f64> = (0..fix.nlev).map(|k| fix.geom[k * fix.ncol]).collect();
    let st_tem: Vec<f64> = (0..fix.nlev).map(|k| fix.t[k * fix.ncol] - 5.0).collect();
    let out_explicit_std = diagnose_spectral_gwd_batch_with_constants(
        &fix.t,
        &fix.u,
        &fix.v,
        &fix.p,
        &fix.p_h,
        &fix.geom,
        &fix.lat,
        &fix.gaw,
        Some(&fix.precip),
        Some((&st_preh, &st_phi, &st_tem)),
        fix.nlev,
        fix.ncol,
        Some(fix.levels),
        None,
        None,
        None,
        Some(&c_lgindl),
    )
    .unwrap();
    assert_ne!(out_explicit_std, out_cool);
    assert_momentum_conserved(&fix, &out_explicit_std);
}

#[test]
fn test_spectral_multi_launch_levels_and_resolution_taper() {
    let fix = make_column_fixture(24, 2, true);
    let c_multi = GravityWaveConstants {
        nlaunchlev: 3,
        gfluxlaun2: 1.5e-3,
        gfluxlaun3: 1.0e-3,
        ..GravityWaveConstants::default()
    };
    let resolved_levels =
        compute_gwd_levels_from_pressure(&fix.p[..fix.nlev], None, None, Some(&c_multi)).unwrap();
    let mut fix_m = fix;
    fix_m.levels = resolved_levels;
    let sum_all = run_wms(&fix_m, Some(&c_multi));
    assert_momentum_conserved(&fix_m, &sum_all);

    let mut acc_tenu = vec![0.0; fix_m.nlev * fix_m.ncol];
    let mut acc_flux_u = vec![0.0; (fix_m.nlev + 1) * fix_m.ncol];
    for kl in 0..3 {
        let part = diagnose_spectral_gwd_batch_with_constants(
            &fix_m.t,
            &fix_m.u,
            &fix_m.v,
            &fix_m.p,
            &fix_m.p_h,
            &fix_m.geom,
            &fix_m.lat,
            &fix_m.gaw,
            Some(&fix_m.precip),
            None,
            fix_m.nlev,
            fix_m.ncol,
            Some(fix_m.levels),
            Some(kl),
            None,
            None,
            Some(&c_multi),
        )
        .unwrap();
        for (a, b) in acc_tenu.iter_mut().zip(part.tenu.iter()) {
            *a += *b;
        }
        for (a, b) in acc_flux_u.iter_mut().zip(part.flux_u.iter()) {
            *a += *b;
        }
    }
    for (a, b) in sum_all.tenu.iter().zip(acc_tenu.iter()) {
        assert!((a - b).abs() < 1.0e-14);
    }
    for (a, b) in sum_all.flux_u.iter().zip(acc_flux_u.iter()) {
        assert!((a - b).abs() < 1.0e-14);
    }

    // High-resolution gaw (dx < 29 km) tapers flux down vs coarse resolution.
    let mut fix_hires = make_column_fixture(24, 1, true);
    let dx_hires = 5_000.0_f64;
    fix_hires.gaw[0] = (dx_hires / (2.0 * RA)).powi(2) / RPI;
    let out_hires = run_wms(&fix_hires, None);
    let out_coarse = run_wms(&make_column_fixture(24, 1, true), None);
    let max_hires = out_hires
        .flux_u
        .iter()
        .fold(0.0_f64, |m, &x| m.max(x.abs()));
    let max_coarse = out_coarse
        .flux_u
        .iter()
        .fold(0.0_f64, |m, &x| m.max(x.abs()));
    assert!(max_hires < max_coarse);

    // Ultrafine gaw (dx <= 2.35 km -> atan(...) >= 1.0 -> zdxs == 0.0) zeroes flux and tendency.
    let mut fix_ultrafine = make_column_fixture(24, 1, true);
    fix_ultrafine.gaw[0] = 1.0e-8;
    let out_ultrafine = run_wms(&fix_ultrafine, None);
    assert!(out_ultrafine.tenu.iter().all(|&x| x == 0.0));
    assert!(out_ultrafine.tenv.iter().all(|&x| x == 0.0));
    assert!(out_ultrafine.flux_u.iter().all(|&x| x == 0.0));
    assert!(out_ultrafine.flux_v.iter().all(|&x| x == 0.0));
}

#[test]
fn test_spectral_simplified_ignores_wms_only_switches() {
    let fix = make_column_fixture(20, 2, true);
    let base = run_wmss(&fix, None);
    let custom = GravityWaveConstants {
        nslope: 2,
        gptwo: 3.0,
        lgacalc: true,
        lgsatl: true,
        lgindl: true,
        ..GravityWaveConstants::default()
    };
    assert_eq!(base, run_wmss(&fix, Some(&custom)));

    let c_ng1 = GravityWaveConstants {
        ngauss: 1,
        lozpr: true,
        ..GravityWaveConstants::default()
    };
    let c_nolo = GravityWaveConstants {
        lozpr: false,
        ..GravityWaveConstants::default()
    };
    assert_eq!(run_wmss(&fix, Some(&c_ng1)), run_wmss(&fix, Some(&c_nolo)));
}

#[test]
fn test_spectral_f32_custom_thermo_parallel_tiles_and_nan_guard() {
    let ncol = STREAM_TILE_COLS + 7;
    let mut fix = make_column_fixture(16, ncol, true);
    fix.t[3 * ncol + 5] = f64::NAN;
    let tc = ThermodynamicConstants::default();
    let out64 = diagnose_spectral_gwd_batch(
        &fix.t,
        &fix.u,
        &fix.v,
        &fix.p,
        &fix.p_h,
        &fix.geom,
        &fix.lat,
        &fix.gaw,
        None,
        None,
        fix.nlev,
        fix.ncol,
        Some(fix.levels),
        None,
        Some(1800.0),
        Some(&tc),
    )
    .unwrap();

    for k in 0..fix.nlev {
        assert!(out64.tenu[k * ncol + 5].is_nan());
        assert!(out64.tenv[k * ncol + 5].is_nan());
    }
    for k in 0..=fix.nlev {
        assert!(out64.flux_u[k * ncol + 5].is_nan());
        assert!(out64.flux_v[k * ncol + 5].is_nan());
    }

    let to_f32 = |v: &[f64]| -> Vec<f32> { v.iter().map(|&x| x as f32).collect() };
    let out32 = diagnose_spectral_gwd_batch(
        &to_f32(&fix.t),
        &to_f32(&fix.u),
        &to_f32(&fix.v),
        &to_f32(&fix.p),
        &to_f32(&fix.p_h),
        &to_f32(&fix.geom),
        &to_f32(&fix.lat),
        &to_f32(&fix.gaw),
        None,
        None,
        fix.nlev,
        fix.ncol,
        Some(fix.levels),
        None,
        Some(1800.0),
        None,
    )
    .unwrap();
    for j in [0, ncol - 1] {
        for k in 0..fix.nlev {
            let idx = k * ncol + j;
            let diff = (out32.tenu[idx] as f64 - out64.tenu[idx]).abs();
            assert!(
                diff <= 5.0e-6 + 1.0e-4 * out64.tenu[idx].abs(),
                "f32 diff {diff}"
            );
        }
    }
}

#[test]
fn test_spectral_gwd_rejects_bottom_up_vertical_ordering() {
    let mut fix = make_column_fixture(12, 1, true);
    fix.p.reverse();
    fix.p_h.reverse();
    fix.geom.reverse();

    assert!(matches!(
        diagnose_spectral_gwd_batch(
            &fix.t,
            &fix.u,
            &fix.v,
            &fix.p,
            &fix.p_h,
            &fix.geom,
            &fix.lat,
            &fix.gaw,
            None,
            None,
            fix.nlev,
            fix.ncol,
            Some(fix.levels),
            None,
            Some(1800.0),
            None,
        ),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        diagnose_spectral_gwd_simplified_batch(
            &fix.t,
            &fix.u,
            &fix.v,
            &fix.p,
            &fix.p_h,
            &fix.geom,
            &fix.lat,
            &fix.gaw,
            fix.nlev,
            fix.ncol,
            Some(fix.levels),
            Some(1800.0),
            None,
        ),
        Err(FullposError::InvalidArgument(_))
    ));
}
