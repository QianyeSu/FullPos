//! Comprehensive unit tests for `fullpos-horizontal`.

use core::f64::consts::PI;
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

use fullpos_core::GaussianGridSpec;

use crate::{
    clear_caches, fpavg_kernel, fpint12_kernel, fpint4_kernel, fpint4x_kernel, fpnear_kernel,
    global_horizontal_cache, global_masked_cache, horizontal_halo_kernel,
    horizontal_halo_kernel_batch, horizontal_masked_kernel_batch_field_major_for_grid,
    horizontal_masked_kernel_for_grid, horizontal_regular_kernel, horizontal_regular_kernel_batch,
    horizontal_regular_kernel_batch_field_major, horizontal_regular_kernel_for_grid,
    is_regular_stencil_safe_lat, suhow1, suhow1_raw, suhow2, suhow2_raw,
    suhowlsm_bilinear_16_patterns, suhowlsm_bilinear_weights, suhowlsm_quadratic12_weights,
    suhox1, Fpint12Inputs, Fpint4Inputs, Fpint4xInputs, HaloHorizontalPlan, HaloKernelInputs,
    HorizontalPlanCache, InterpolationMethod, MaskedApplyOptions, MaskedPlanCache, MonotonicMode,
    RegularHorizontalPlan, SourceRowGrid, DEFAULT_PUNDEF, MAX_CACHED_PLANS,
};

/// Coordinates process-wide plan-cache tests under high-thread-count `cargo test`:
/// tests invoking high-level cached kernels acquire a shared read lock (staying fully parallel),
/// whereas the exclusive `clear_caches()` check acquires a write lock so no concurrent test can
/// re-populate `global_horizontal_cache()` or `global_masked_cache()` before emptiness assertions.
static GLOBAL_CACHE_TEST_LOCK: RwLock<()> = RwLock::new(());

fn lock_global_cache_shared() -> RwLockReadGuard<'static, ()> {
    GLOBAL_CACHE_TEST_LOCK
        .read()
        .unwrap_or_else(|e| e.into_inner())
}

fn lock_global_cache_exclusive() -> RwLockWriteGuard<'static, ()> {
    GLOBAL_CACHE_TEST_LOCK
        .write()
        .unwrap_or_else(|e| e.into_inner())
}

/// Simple descending Gaussian-like latitudes in radians for deterministic Rust unit tests.
fn synthetic_desc_lats_rad(nlat: usize) -> Vec<f64> {
    (0..nlat)
        .map(|j| {
            let frac = (j as f64 + 0.5) / (nlat as f64);
            (0.5 - frac) * PI
        })
        .collect()
}

/// Non-uniform descending latitudes (mimicking true Gaussian latitude spacing).
fn nonuniform_desc_lats_rad(nlat: usize) -> Vec<f64> {
    (0..nlat)
        .map(|j| {
            let t = (j as f64 + 0.5) / (nlat as f64);
            let uniform = (0.5 - t) * PI;
            // Smooth monotonic warp so spacing varies with latitude
            uniform + 0.03 * (2.0 * uniform).sin()
        })
        .collect()
}

fn regular_lons_rad(nlon: usize) -> Vec<f64> {
    (0..nlon)
        .map(|i| (i as f64) * (2.0 * PI / (nlon as f64)))
        .collect()
}

fn meshgrid(lats: &[f64], lons: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let mut tlats = Vec::with_capacity(lats.len() * lons.len());
    let mut tlons = Vec::with_capacity(lats.len() * lons.len());
    for &lat in lats {
        for &lon in lons {
            tlats.push(lat);
            tlons.push(lon);
        }
    }
    (tlats, tlons)
}

#[test]
fn constant_reproduction_all_methods_regular_and_octahedral() {
    let _cache_guard = lock_global_cache_shared();
    let spec_reg = GaussianGridSpec::regular(16, 32).unwrap();
    let src_lats = nonuniform_desc_lats_rad(16);
    let tgt_lats_1d = synthetic_desc_lats_rad(24);
    let tgt_lons_1d = regular_lons_rad(48);
    let (tlats, tlons) = meshgrid(&tgt_lats_1d, &tgt_lons_1d);

    let c = 273.15_f64;
    let field = vec![c; spec_reg.npoints];

    for (method, mono) in [
        (InterpolationMethod::Bilinear, MonotonicMode::Off),
        (InterpolationMethod::Quadratic12, MonotonicMode::Off),
        (InterpolationMethod::Quadratic12, MonotonicMode::Clamp4Point),
    ] {
        let out = horizontal_regular_kernel(
            &field,
            spec_reg.clone(),
            &src_lats,
            &tlats,
            &tlons,
            method,
            mono,
        )
        .unwrap();
        assert_eq!(out.len(), tlats.len());
        for &v in &out {
            assert!((v - c).abs() < 1.0e-12, "method={method:?} mono={mono:?} got {v}");
        }
    }

    let spec_oct = GaussianGridSpec::octahedral(16).unwrap();
    let oct_field = vec![c; spec_oct.npoints];
    for method in [InterpolationMethod::Nearest, InterpolationMethod::Average] {
        for kslwide in [1, 2] {
            let out = horizontal_halo_kernel(
                &oct_field,
                spec_oct.clone(),
                &src_lats,
                &tlats,
                &tlons,
                method,
                kslwide,
            )
            .unwrap();
            for &v in &out {
                assert!((v - c).abs() < 1.0e-13);
            }
        }
    }
}

#[test]
fn exact_polynomial_reproduction_bilinear_and_quadratic12() {
    let _cache_guard = lock_global_cache_shared();
    let nlat = 16;
    let nlon = 32;
    let spec = GaussianGridSpec::regular(nlat, nlon).unwrap();
    let src_lats = nonuniform_desc_lats_rad(nlat);
    let src_lons = regular_lons_rad(nlon);

    // Interior target coordinates strictly away from the 0/2pi seam so linear x is continuous
    let t_lats_1d: Vec<f64> = (0..11)
        .map(|k| src_lats[12] + (k as f64 / 10.0) * (src_lats[3] - src_lats[12]))
        .collect();
    let t_lons_1d: Vec<f64> = (0..15)
        .map(|k| src_lons[4] + (k as f64 / 14.0) * (src_lons[25] - src_lons[4]))
        .collect();
    let (tlats, tlons) = meshgrid(&t_lats_1d, &t_lons_1d);

    // 1. Bilinear exact reproduction of f(lat, lon) = 3.0 - 2.5*lat + 1.25*lon + 0.75*lat*lon
    let f_bilin = |lat: f64, lon: f64| 3.0 - 2.5 * lat + 1.25 * lon + 0.75 * lat * lon;
    let mut src_bilin = Vec::with_capacity(spec.npoints);
    for &lat in &src_lats {
        for &lon in &src_lons {
            src_bilin.push(f_bilin(lat, lon));
        }
    }
    let out_bilin = horizontal_regular_kernel(
        &src_bilin,
        spec.clone(),
        &src_lats,
        &tlats,
        &tlons,
        InterpolationMethod::Bilinear,
        MonotonicMode::Off,
    )
    .unwrap();
    for ((&got, &lat), &lon) in out_bilin.iter().zip(&tlats).zip(&tlons) {
        let exp = f_bilin(lat, lon);
        assert!(
            (got - exp).abs() < 1.0e-13,
            "bilinear mismatch at ({lat}, {lon}): got={got}, exp={exp}"
        );
    }

    // 2. Quadratic12 exact reproduction of cubic-in-lat x linear-in-lon:
    //    f(lat, lon) = (1.2 - 0.8*lat + 0.5*lat^2 - 0.3*lat^3) * (2.0 + 0.4*lon)
    let f_cub_y = |lat: f64, lon: f64| {
        (1.2 - 0.8 * lat + 0.5 * lat * lat - 0.3 * lat * lat * lat) * (2.0 + 0.4 * lon)
    };
    let mut src_cub_y = Vec::with_capacity(spec.npoints);
    for &lat in &src_lats {
        for &lon in &src_lons {
            src_cub_y.push(f_cub_y(lat, lon));
        }
    }
    let out_q12 = horizontal_regular_kernel(
        &src_cub_y,
        spec.clone(),
        &src_lats,
        &tlats,
        &tlons,
        InterpolationMethod::Quadratic12,
        MonotonicMode::Off,
    )
    .unwrap();
    for ((&got, &lat), &lon) in out_q12.iter().zip(&tlats).zip(&tlons) {
        let exp = f_cub_y(lat, lon);
        assert!(
            (got - exp).abs() < 1.0e-12,
            "quadratic12 cubic-y mismatch at ({lat}, {lon}): got={got}, exp={exp}"
        );
    }

    // 3. Quadratic12 exact reproduction of cubic-in-lon along a source latitude ring (zdlat == 0)
    let f_cub_x = |lon: f64| 1.0 + 0.5 * lon - 0.2 * lon * lon + 0.05 * lon * lon * lon;
    let mut src_cub_x = Vec::with_capacity(spec.npoints);
    for _ in 0..nlat {
        for &lon in &src_lons {
            src_cub_x.push(f_cub_x(lon));
        }
    }
    let ring_tlats = vec![src_lats[6]; t_lons_1d.len()];
    let out_cub_x = horizontal_regular_kernel(
        &src_cub_x,
        spec,
        &src_lats,
        &ring_tlats,
        &t_lons_1d,
        InterpolationMethod::Quadratic12,
        MonotonicMode::Off,
    )
    .unwrap();
    for (&got, &lon) in out_cub_x.iter().zip(&t_lons_1d) {
        let exp = f_cub_x(lon);
        assert!(
            (got - exp).abs() < 1.0e-12,
            "quadratic12 cubic-x mismatch at lon={lon}: got={got}, exp={exp}"
        );
    }
}

#[test]
fn longitude_wraparound_zero_360_and_negative_lons() {
    let _cache_guard = lock_global_cache_shared();
    let spec = GaussianGridSpec::octahedral(32).unwrap();
    let src_lats = nonuniform_desc_lats_rad(32);

    // Smooth periodic zonal harmonic: f(lat, lon) = cos(lat) * (cos(lon) + 0.5 * sin(2*lon))
    let f = |lat: f64, lon: f64| lat.cos() * (lon.cos() + 0.5 * (2.0 * lon).sin());
    let mut values = Vec::with_capacity(spec.npoints);
    for (r, &n) in spec.nloen.iter().enumerate() {
        let lat = src_lats[r];
        for c in 0..n {
            let lon = (c as f64) * (2.0 * PI / (n as f64));
            values.push(f(lat, lon));
        }
    }

    let lat_mid = 0.5 * (src_lats[6] + src_lats[7]);
    let base_lons = [0.0_f64, 0.05, 2.0 * PI - 0.05, PI];
    let wrapped_lons = [2.0 * PI, 0.05 + 2.0 * PI, -0.05, PI - 2.0 * PI];
    let tlats = [lat_mid; 4];

    for (method, mono) in [
        (InterpolationMethod::Bilinear, MonotonicMode::Off),
        (InterpolationMethod::Quadratic12, MonotonicMode::Off),
        (InterpolationMethod::Quadratic12, MonotonicMode::Clamp4Point),
    ] {
        let out_a = horizontal_regular_kernel(
            &values,
            spec.clone(),
            &src_lats,
            &tlats,
            &base_lons,
            method,
            mono,
        )
        .unwrap();
        let out_b = horizontal_regular_kernel(
            &values,
            spec.clone(),
            &src_lats,
            &tlats,
            &wrapped_lons,
            method,
            mono,
        )
        .unwrap();
        for (a, b) in out_a.iter().zip(&out_b) {
            assert!(
                (a - b).abs() < 1.0e-13,
                "wraparound mismatch for {method:?}/{mono:?}: a={a}, b={b}"
            );
        }
    }

    // Also verify quadratic12 is substantially more accurate than bilinear on smooth harmonic
    let check_lats = vec![lat_mid; 64];
    let check_lons = regular_lons_rad(64);
    let out_b = horizontal_regular_kernel(
        &values,
        spec.clone(),
        &src_lats,
        &check_lats,
        &check_lons,
        InterpolationMethod::Bilinear,
        MonotonicMode::Off,
    )
    .unwrap();
    let out_q = horizontal_regular_kernel(
        &values,
        spec,
        &src_lats,
        &check_lats,
        &check_lons,
        InterpolationMethod::Quadratic12,
        MonotonicMode::Off,
    )
    .unwrap();
    let max_err_b = out_b
        .iter()
        .zip(&check_lons)
        .map(|(&v, &lon)| (v - f(lat_mid, lon)).abs())
        .fold(0.0_f64, f64::max);
    let max_err_q = out_q
        .iter()
        .zip(&check_lons)
        .map(|(&v, &lon)| (v - f(lat_mid, lon)).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_err_q < max_err_b * 0.1,
        "expected quadratic12 error ({max_err_q}) << bilinear error ({max_err_b})"
    );
}

#[test]
fn quadratic12_monotonic_clamps_overshoot_and_handles_polar_rows_natively() {
    let _cache_guard = lock_global_cache_shared();
    let spec = GaussianGridSpec::octahedral(32).unwrap();
    let src_lats = nonuniform_desc_lats_rad(32);

    // Sharp delta impulse in interior + pole row to exercise both interior clamp & polar guard
    let mut values = vec![0.0_f64; spec.npoints];
    values[spec.row_offsets[7] + 10] = 1.0;
    values[spec.row_offsets[0] + 5] = 1.0;
    values[spec.row_offsets[15] + 5] = 1.0;

    // Dense target grid spanning from near North Pole to near South Pole (includes unsafe polar rows)
    let tgt_lats_1d = synthetic_desc_lats_rad(32);
    let tgt_lons_1d = regular_lons_rad(64);
    let (tlats, tlons) = meshgrid(&tgt_lats_1d, &tgt_lons_1d);

    assert!(tlats.iter().any(|&lat| !is_regular_stencil_safe_lat(lat, &src_lats)));
    assert!(tlats.iter().any(|&lat| is_regular_stencil_safe_lat(lat, &src_lats)));

    let unconstrained = horizontal_regular_kernel(
        &values,
        spec.clone(),
        &src_lats,
        &tlats,
        &tlons,
        InterpolationMethod::Quadratic12,
        MonotonicMode::Off,
    )
    .unwrap();
    let monotonic = horizontal_regular_kernel(
        &values,
        spec,
        &src_lats,
        &tlats,
        &tlons,
        InterpolationMethod::Quadratic12,
        MonotonicMode::Clamp4Point,
    )
    .unwrap();

    let min_u = unconstrained.iter().copied().fold(f64::INFINITY, f64::min);
    let min_m = monotonic.iter().copied().fold(f64::INFINITY, f64::min);
    let max_m = monotonic.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    assert!(min_u < 0.0, "unconstrained quadratic12 should overshoot below 0, got {min_u}");
    assert!(min_m >= 0.0, "monotonic quadratic12 must not undershoot, got {min_m}");
    assert!(max_m <= 1.0, "monotonic quadratic12 must not overshoot, got {max_m}");
}

#[test]
fn odd_nlat_source_row_grid_and_exact_grid_point_recovery() {
    let _cache_guard = lock_global_cache_shared();
    // Odd nlat (e.g. 9 latitudes, like regular lat-lon grids including equator + poles)
    let grid = SourceRowGrid::from_nloen(vec![16; 9]).unwrap();
    let src_lats: Vec<f64> = (0..9)
        .map(|j| ((90.0 - 22.5 * (j as f64)) * PI) / 180.0)
        .collect();
    let src_lons = regular_lons_rad(16);
    let values: Vec<f64> = (0..grid.npoints).map(|i| (i as f64) * 0.5 + 10.0).collect();

    let (tlats, tlons) = meshgrid(&src_lats[2..7], &src_lons);
    for method in [InterpolationMethod::Bilinear, InterpolationMethod::Quadratic12] {
        let out = horizontal_regular_kernel_for_grid(
            &values,
            grid.clone(),
            &src_lats,
            &tlats,
            &tlons,
            method,
            MonotonicMode::Off,
        )
        .unwrap();
        let expected = &values[2 * 16..7 * 16];
        for (a, b) in out.iter().zip(expected) {
            assert!((a - b).abs() < 1.0e-12, "odd-nlat recovery failed: {a} vs {b}");
        }
    }
}

#[test]
fn batch_layouts_and_f32_vs_f64_parity() {
    let _cache_guard = lock_global_cache_shared();
    let spec = GaussianGridSpec::octahedral(32).unwrap();
    let src_lats = nonuniform_desc_lats_rad(32);
    let tgt_lats_1d = synthetic_desc_lats_rad(24);
    let tgt_lons_1d = regular_lons_rad(48);
    let (tlats, tlons) = meshgrid(&tgt_lats_1d, &tgt_lons_1d);
    let nfields = 5;

    let mut fields_f64 = Vec::with_capacity(nfields * spec.npoints);
    for f_idx in 0..nfields {
        for (r, &n) in spec.nloen.iter().enumerate() {
            let lat = src_lats[r];
            for c in 0..n {
                let lon = (c as f64) * (2.0 * PI / (n as f64));
                fields_f64.push(
                    250.0 + (f_idx as f64) * 5.0 + 15.0 * lat.cos() * lon.cos() + 3.0 * lat.sin(),
                );
            }
        }
    }
    let fields_f32: Vec<f32> = fields_f64.iter().map(|&v| v as f32).collect();

    for (method, mono) in [
        (InterpolationMethod::Bilinear, MonotonicMode::Off),
        (InterpolationMethod::Quadratic12, MonotonicMode::Off),
        (InterpolationMethod::Quadratic12, MonotonicMode::Clamp4Point),
    ] {
        let pm_f64 = horizontal_regular_kernel_batch(
            &fields_f64,
            nfields,
            spec.clone(),
            &src_lats,
            &tlats,
            &tlons,
            method,
            mono,
        )
        .unwrap();
        let fm_f64 = horizontal_regular_kernel_batch_field_major(
            &fields_f64,
            nfields,
            spec.clone(),
            &src_lats,
            &tlats,
            &tlons,
            method,
            mono,
        )
        .unwrap();
        // Bit-for-bit identical between point-major and field-major batches
        assert_eq!(pm_f64, fm_f64);

        let fm_f32 = horizontal_regular_kernel_batch_field_major(
            &fields_f32,
            nfields,
            spec.clone(),
            &src_lats,
            &tlats,
            &tlons,
            method,
            mono,
        )
        .unwrap();
        let max_rel = fm_f64
            .iter()
            .zip(&fm_f32)
            .map(|(&a, &b)| (a - f64::from(b)).abs() / a.abs().max(1.0))
            .fold(0.0_f64, f64::max);
        assert!(
            max_rel < 1.0e-6,
            "f32 vs f64 max_rel too large for {method:?}/{mono:?}: {max_rel}"
        );
    }

    // Halo batch parity (f32 vs f64, nearest and average)
    for method in [InterpolationMethod::Nearest, InterpolationMethod::Average] {
        let h_f64 = horizontal_halo_kernel_batch(
            &fields_f64,
            nfields,
            spec.clone(),
            &src_lats,
            &tlats,
            &tlons,
            method,
            1,
        )
        .unwrap();
        let h_f32 = horizontal_halo_kernel_batch(
            &fields_f32,
            nfields,
            spec.clone(),
            &src_lats,
            &tlats,
            &tlons,
            method,
            1,
        )
        .unwrap();
        let max_rel = h_f64
            .iter()
            .zip(&h_f32)
            .map(|(&a, &b)| (a - f64::from(b)).abs() / a.abs().max(1.0))
            .fold(0.0_f64, f64::max);
        assert!(max_rel < 1.0e-6, "halo f32 vs f64 mismatch: {max_rel}");
    }
}

#[test]
fn low_level_kernels_fpint4_fpint12_fpint4x_fpavg_fpnear() {
    // 1. FPINT4 matching test_native_fpint_kernels.py
    let pbuf = [10.0_f64, 20.0, 30.0, 40.0, 50.0, 60.0];
    let kl0 = [0_i32, 1, 3, 0]; // (kfproma=1, kfprow=4) col-major
    let pwxx = [0.25_f64, 0.25, 0.25, 0.25];
    let pwxy = [0.0_f64; 12];
    let out4 = fpint4_kernel(&Fpint4Inputs {
        pbuf: &pbuf,
        kl0: &kl0,
        kfproma: 1,
        kfprow: 4,
        pwxx: &pwxx,
        pwxy: &pwxy,
        kbox: &[1],
        kder: &[1],
        kdmp: &[0],
        ldnrst: &[0],
        ldmask: &[0],
        ldml: false,
        pundef: DEFAULT_PUNDEF,
    })
    .unwrap();
    assert!((out4[0] - 35.0).abs() < 1.0e-14);

    // FPINT4 with all weights <= 0 returns PUNDEF
    let out4_undef = fpint4_kernel(&Fpint4Inputs {
        pbuf: &pbuf,
        kl0: &kl0,
        kfproma: 1,
        kfprow: 4,
        pwxx: &[0.0; 4],
        pwxy: &pwxy,
        kbox: &[1],
        kder: &[1],
        kdmp: &[0],
        ldnrst: &[0],
        ldmask: &[0],
        ldml: false,
        pundef: DEFAULT_PUNDEF,
    })
    .unwrap();
    assert_eq!(out4_undef[0], DEFAULT_PUNDEF);

    // 2. FPINT12 with LDMONO clamping positive overshoot across 2 fields (kaslb1 = 10)
    let mut pbuf12 = vec![0.0_f64; 20];
    for fld_base in [0_usize, 10] {
        pbuf12[fld_base + 1] = 10.0; // kl0(1,2)+1 = 2 -> idx 1
        pbuf12[fld_base + 2] = 12.0; // idx 2
        pbuf12[fld_base + 3] = 11.0; // kl0(1,3)+1 = 4 -> idx 3
        pbuf12[fld_base + 4] = 13.0; // idx 4
        pbuf12[fld_base + 5] = 100.0; // outer point
    }
    let kl0_12 = [1_i32, 1, 3, 5];
    let mut pwxx12 = [0.0_f64; 12];
    pwxx12[0] = 0.25;
    pwxx12[1] = 0.25;
    pwxx12[2] = 0.25;
    pwxx12[3] = 0.25;
    pwxx12[4] = 0.5; // causes overshoot > 13.0
    let out12 = fpint12_kernel(&Fpint12Inputs {
        pbuf: &pbuf12,
        kl0: &kl0_12,
        kfproma: 1,
        kfprow: 4,
        pwxx: &pwxx12,
        pwxy: &[0.0; 12],
        kbox: &[1],
        kder: &[1, 1],
        kdmp: &[0, 0],
        ldnrst: &[0, 0],
        ldmono: &[0, 1],
        ldmask: &[0, 0],
        ldml: false,
        pundef: DEFAULT_PUNDEF,
    })
    .unwrap();
    assert!(out12[0] > 13.0);
    assert!((out12[1] - 13.0).abs() < 1.0e-14);

    // 3. FPINT4X validity pattern selection via KPSL
    let pundef = DEFAULT_PUNDEF;
    let pbuf4x = [0.0_f64, 10.0, pundef, 30.0, 50.0, 0.0];
    let kl0_4x = [0_i32, 1, 3]; // kfproma=1, kfprow=3
    let mut pwxx4x = vec![0.0_f64; 4 * 16];
    // KPSL maps (i1=1, i2=0, i3=1, i4=1) -> index 1 + 0 + 4 + 8 = 13 -> ipsl = 14 (1-based)
    let mut kpsl = [1_i32; 16];
    for (idx, slot) in kpsl.iter_mut().enumerate() {
        *slot = (idx as i32) + 1;
    }
    let ipsl_idx = 13; // 0-based for ipsl=14
    pwxx4x[ipsl_idx * 4] = 0.2; // z1 = 10
    pwxx4x[ipsl_idx * 4 + 2] = 0.3; // z3 = 30
    pwxx4x[ipsl_idx * 4 + 3] = 0.5; // z4 = 50
    let out4x = fpint4x_kernel(&Fpint4xInputs {
        pbuf: &pbuf4x,
        kl0: &kl0_4x,
        kfproma: 1,
        kfprow: 3,
        kfldbuf: 1,
        pwxx: &pwxx4x,
        kpsl: &kpsl,
        ldmask: &[0],
        pundef,
    })
    .unwrap();
    assert!((out4x[0] - (0.2 * 10.0 + 0.3 * 30.0 + 0.5 * 50.0)).abs() < 1.0e-13);

    // 4. FPAVG and FPNEAR with missing value in 2x2 halo
    let halo_buf = [10.0_f64, pundef, 30.0, 40.0, 50.0, 60.0];
    let ks0 = [1_i32, 4]; // (kfproma=1, 2*kslwide=2)
    let pmask = [1.0_f64];
    let avg = fpavg_kernel(&HaloKernelInputs {
        pbuf: &halo_buf,
        ks0: &ks0,
        kfproma: 1,
        kslwide: 1,
        pmask: &pmask,
        kmasks: 1,
        kmask: &[1],
        ldmask: &[0],
        pundef,
    })
    .unwrap();
    let near = fpnear_kernel(&HaloKernelInputs {
        pbuf: &halo_buf,
        ks0: &ks0,
        kfproma: 1,
        kslwide: 1,
        pmask: &pmask,
        kmasks: 1,
        kmask: &[1],
        ldmask: &[0],
        pundef,
    })
    .unwrap();
    assert!((avg[0] - (10.0 + 40.0 + 50.0) / 3.0).abs() < 1.0e-14);
    assert_eq!(near[0], 10.0);
}

#[test]
fn suhow_raw_multilinear_and_suhow2_mask_renormalization() {
    let spec = GaussianGridSpec::regular(8, 16).unwrap();
    let grid = SourceRowGrid::from(&spec);
    let src_lats = nonuniform_desc_lats_rad(8);
    let tlats = [0.5 * (src_lats[3] + src_lats[4])];
    let tlons = [0.35_f64];

    // Verbatim SUHOW1 + SUHOW2 with LDML = true: combined weights (PWXX + PWXY) sum to 1.0
    let raw1 = suhow1_raw(&grid, &src_lats, &tlats, &tlons, 0, true).unwrap();
    let raw2 = suhow2_raw(&grid, &src_lats, &raw1, [1.0, 0.5], &[1.0], &[2.5], 12, true).unwrap();
    let sum_weights: f64 = raw2.pwxx.iter().sum::<f64>() + raw2.pwxy.iter().sum::<f64>();
    assert!(
        (sum_weights - 1.0).abs() < 1.0e-13,
        "LDML combined weights should sum to 1.0, got {sum_weights}"
    );

    // High-level suhow1 + suhow2 mask renormalization
    let base = suhow1(&spec, &src_lats, &tlats, &tlons, InterpolationMethod::Bilinear).unwrap();
    assert_eq!(base.kbinl, 4);
    assert!((base.weights.iter().sum::<f64>() - 1.0).abs() < 1.0e-14);

    let mut mask = vec![1.0_f64; spec.npoints];
    mask[base.kl0[0]] = 0.0; // mask out first stencil corner
    let masked = suhow2(&base, &mask).unwrap();
    assert_eq!(masked.masked_weights[0], 0.0);
    assert!((masked.masked_weights.iter().sum::<f64>() - 1.0).abs() < 1.0e-14);

    // High-level suhox1 halo table
    let halo = suhox1(&spec, &src_lats, &tlats, &tlons, 2).unwrap();
    assert_eq!(halo.ks0.len(), 16);
    assert_eq!(halo.near_order.len(), 16);
}

#[test]
fn plan_cache_reuse_separability_lru_eviction_and_clear() {
    let cache = HorizontalPlanCache::new();
    let spec = GaussianGridSpec::octahedral(8).unwrap();
    let src_lats = nonuniform_desc_lats_rad(8);
    let tgt_lats_1d = synthetic_desc_lats_rad(12);
    let tgt_lons_1d = regular_lons_rad(24);
    let (tlats, tlons) = meshgrid(&tgt_lats_1d, &tgt_lons_1d);

    let p1 = cache
        .get_or_build_regular(
            spec.clone(),
            &src_lats,
            &tlats,
            &tlons,
            InterpolationMethod::Quadratic12,
            MonotonicMode::Clamp4Point,
        )
        .unwrap();
    let p2 = cache
        .get_or_build_regular(
            spec.clone(),
            &src_lats,
            &tlats,
            &tlons,
            InterpolationMethod::Quadratic12,
            MonotonicMode::Clamp4Point,
        )
        .unwrap();
    assert!(Arc::ptr_eq(&p1, &p2), "identical request must hit plan cache");
    assert!(p1.is_separable(), "2D mesh must use compact separable plan");

    // Verify bounded LRU eviction caps at MAX_CACHED_PLANS
    for k in 0..(MAX_CACHED_PLANS + 4) {
        let shift_lons: Vec<f64> = tlons.iter().map(|&l| l + (k as f64) * 0.001).collect();
        let _ = cache
            .get_or_build_regular(
                spec.clone(),
                &src_lats,
                &tlats,
                &shift_lons,
                InterpolationMethod::Bilinear,
                MonotonicMode::Off,
            )
            .unwrap();
    }
    let (reg_count, _) = cache.counts();
    assert_eq!(reg_count, MAX_CACHED_PLANS);
    cache.clear();
    assert_eq!(cache.counts(), (0, 0));

    // Verify private MaskedPlanCache reuse, LRU eviction, and clear without global state
    let masked_cache = MaskedPlanCache::new();
    let grid = SourceRowGrid::from(spec.clone());
    let mp1 = masked_cache
        .get_or_build_for_grid(
            grid.clone(),
            &src_lats,
            &tlats,
            &tlons,
            InterpolationMethod::Bilinear,
            MonotonicMode::Off,
            1,
        )
        .unwrap();
    let mp2 = masked_cache
        .get_or_build_for_grid(
            grid.clone(),
            &src_lats,
            &tlats,
            &tlons,
            InterpolationMethod::Bilinear,
            MonotonicMode::Off,
            1,
        )
        .unwrap();
    assert!(Arc::ptr_eq(&mp1, &mp2), "identical masked request must hit cache");
    for k in 0..(MAX_CACHED_PLANS + 4) {
        let shift_lons: Vec<f64> = tlons.iter().map(|&l| l + (k as f64) * 0.001).collect();
        let _ = masked_cache
            .get_or_build_for_grid(
                grid.clone(),
                &src_lats,
                &tlats,
                &shift_lons,
                InterpolationMethod::Bilinear,
                MonotonicMode::Off,
                1,
            )
            .unwrap();
    }
    assert_eq!(masked_cache.len(), MAX_CACHED_PLANS);
    masked_cache.clear();
    assert!(masked_cache.is_empty());

    // Exclusive global cache clear verification (prevents races with concurrent tests)
    {
        let _exclusive = lock_global_cache_exclusive();
        let _ = global_horizontal_cache()
            .get_or_build_halo(
                spec,
                &src_lats,
                &tlats,
                &tlons,
                InterpolationMethod::Nearest,
                1,
            )
            .unwrap();
        let _ = global_masked_cache()
            .get_or_build_for_grid(
                grid,
                &src_lats,
                &tlats,
                &tlons,
                InterpolationMethod::Bilinear,
                MonotonicMode::Off,
                1,
            )
            .unwrap();
        assert!(global_horizontal_cache().counts().1 >= 1);
        assert!(!global_masked_cache().is_empty());

        clear_caches();
        assert_eq!(global_horizontal_cache().counts(), (0, 0));
        assert!(global_masked_cache().is_empty());
    }
}

#[test]
fn parallel_rayon_threshold_matches_sequential_bit_for_bit() {
    // 137 fields x 200 target points = 27,400 >= PAR_WORK_THRESHOLD (16,384)
    let spec = GaussianGridSpec::octahedral(8).unwrap();
    let src_lats = nonuniform_desc_lats_rad(8);
    let tgt_lats_1d = synthetic_desc_lats_rad(10);
    let tgt_lons_1d = regular_lons_rad(20);
    let (tlats, tlons) = meshgrid(&tgt_lats_1d, &tgt_lons_1d);

    let nfields = 137;
    let mut batch = Vec::with_capacity(nfields * spec.npoints);
    for f in 0..nfields {
        for p in 0..spec.npoints {
            batch.push(((f * 31 + p * 7) % 1000) as f64 * 0.01);
        }
    }

    let plan = RegularHorizontalPlan::build(
        spec.clone(),
        &src_lats,
        &tlats,
        &tlons,
        InterpolationMethod::Quadratic12,
        MonotonicMode::Clamp4Point,
    )
    .unwrap();
    let par_out = plan.apply_batch_field_major(&batch, nfields).unwrap();
    for f in [0, 1, 68, 136] {
        let single_out = plan
            .apply_single(&batch[f * spec.npoints..(f + 1) * spec.npoints])
            .unwrap();
        assert_eq!(
            &par_out[f * tlats.len()..(f + 1) * tlats.len()],
            single_out.as_slice()
        );
    }

    // Also test parallel HaloHorizontalPlan batch
    let hplan = HaloHorizontalPlan::build(
        spec.clone(),
        &src_lats,
        &tlats,
        &tlons,
        InterpolationMethod::Average,
        1,
    )
    .unwrap();
    let h_par = hplan.apply_batch(&batch, nfields).unwrap();
    let h_single = hplan.apply_single(&batch[..spec.npoints]).unwrap();
    assert_eq!(&h_par[..tlats.len()], h_single.as_slice());
}

#[test]
fn polar_guard_rows_match_legacy_exact_bit_for_bit() {
    // N320-like polar ring lengths [18, 25, 36, 40, ...] -> F480-like 1920 longitudes
    let nloen = vec![18, 25, 36, 40, 48, 64, 64, 48, 40, 36, 25, 18];
    let grid = SourceRowGrid::from_nloen(nloen.clone()).unwrap();
    let src_lats = nonuniform_desc_lats_rad(12);
    let field: Vec<f64> = (0..grid.npoints).map(|i| (i as f64) * 1.37 - 50.0).collect();

    // Target grid includes North & South polar guard rows beyond src_lats[2] and src_lats[-3]
    let tgt_lats_1d = vec![
        (89.5 * PI) / 180.0,
        (85.0 * PI) / 180.0,
        0.5 * (src_lats[0] + src_lats[1]),
        src_lats[5],
        0.5 * (src_lats[10] + src_lats[11]),
        (-89.5 * PI) / 180.0,
    ];
    let tgt_lons_1d = regular_lons_rad(1920);
    let (tlats, tlons) = meshgrid(&tgt_lats_1d, &tgt_lons_1d);

    // 1. monotonic=True polar rows match legacy _nearest_horizontal_values bit-for-bit
    let plan_mono = RegularHorizontalPlan::build_for_grid(
        grid.clone(),
        &src_lats,
        &tlats,
        &tlons,
        InterpolationMethod::Quadratic12,
        MonotonicMode::Clamp4Point,
    )
    .unwrap();
    assert!(plan_mono.is_separable());
    let out_mono = plan_mono.apply_single(&field).unwrap();

    // Compare against unstructured (non-separable) evaluation on the exact same points
    let mut tlats_unstruct = tlats.clone();
    let mut tlons_unstruct = tlons.clone();
    tlats_unstruct.push(tlats[0]);
    tlons_unstruct.push(tlons[0]);
    let plan_mono_unstruct = RegularHorizontalPlan::build_for_grid(
        grid.clone(),
        &src_lats,
        &tlats_unstruct,
        &tlons_unstruct,
        InterpolationMethod::Quadratic12,
        MonotonicMode::Clamp4Point,
    )
    .unwrap();
    assert!(!plan_mono_unstruct.is_separable());
    let out_mono_u = plan_mono_unstruct.apply_single(&field).unwrap();
    assert_eq!(out_mono.as_slice(), &out_mono_u[..out_mono.len()]);

    // Verify exact degree-based _nearest_horizontal_values match on every polar point
    for (idx, (&plat, &plon)) in tlats.iter().zip(&tlons).enumerate() {
        if !is_regular_stencil_safe_lat(plat, &src_lats) {
            let mut best_r = 0;
            let mut best_d = (src_lats[0] - plat).abs();
            for (r, &sl) in src_lats.iter().enumerate().skip(1) {
                let d = (sl - plat).abs();
                if d < best_d {
                    best_d = d;
                    best_r = r;
                }
            }
            let n = nloen[best_r];
            let lon_deg = (plon * 180.0 / PI).rem_euclid(360.0);
            let lon_step = 360.0 / (n as f64);
            let col = ((lon_deg + 1.0e-12) / lon_step).floor() as usize % n;
            let expected = field[grid.row_offsets[best_r] + col];
            assert_eq!(
                out_mono[idx], expected,
                "mono polar mismatch at idx={idx} best_r={best_r} n={n} lon_deg={lon_deg}"
            );
        }
    }

    // 2. monotonic=False polar rows match HaloHorizontalPlan(Nearest, kslwide=1, nextafter(lon, inf))
    let plan_bilin = RegularHorizontalPlan::build_for_grid(
        grid.clone(),
        &src_lats,
        &tlats,
        &tlons,
        InterpolationMethod::Bilinear,
        MonotonicMode::Off,
    )
    .unwrap();
    let out_bilin = plan_bilin.apply_single(&field).unwrap();
    let tlons_nudged: Vec<f64> = tlons.iter().map(|&l| l.next_up()).collect();
    let halo_ref = HaloHorizontalPlan::build_for_grid(
        grid,
        &src_lats,
        &tlats,
        &tlons_nudged,
        InterpolationMethod::Nearest,
        1,
    )
    .unwrap()
    .apply_single(&field)
    .unwrap();

    for (idx, &plat) in tlats.iter().enumerate() {
        if !is_regular_stencil_safe_lat(plat, &src_lats) {
            assert_eq!(
                out_bilin[idx], halo_ref[idx],
                "non-mono polar mismatch at idx={idx}"
            );
        }
    }
}

#[test]
fn low_level_kernels_ldml_kder_subdomain_ldnrst_and_ldmask() {
    // 2 subdomains for field 0 (kder=[2, 1], kfldbuf=3, kaslb1=16)
    let kaslb1 = 16;
    let mut pbuf = vec![0.0_f64; kaslb1 * 3];
    for i in 0..kaslb1 {
        pbuf[i] = 10.0 + (i as f64); // subdomain 1 (dmp=10)
        pbuf[kaslb1 + i] = 100.0 + (i as f64); // subdomain 2 (dmp=20)
        pbuf[2 * kaslb1 + i] = 1000.0 + (i as f64); // field 1 (masked)
    }
    // kfproma = 2, kfprow = 4 (col-major: [p0_r0, p1_r0, p0_r1, p1_r1, ...])
    let kl0 = [
        1_i32, 1, // row 0
        5, 5, // row 1
        9, 9, // row 2
        13, 13, // row 3
    ];
    let pwxx = [
        0.5_f64, 0.1, // w1
        0.2, 0.6, // w2 -> max for pt 1 is w2 (kl0(1,2)+2 = 7 -> idx 6)
        0.2, 0.2, // w3
        0.1, 0.1, // w4
    ];
    let mut pwxy = vec![0.0_f64; 2 * 12];
    pwxy[0] = 0.25; // pt 0, PWXY(5) -> kl0(0,1)+1 = 2 -> idx 1
    pwxy[1] = 0.25; // pt 1, PWXY(5) -> kl0(1,1)+1 = 2 -> idx 1

    let out = fpint4_kernel(&Fpint4Inputs {
        pbuf: &pbuf,
        kl0: &kl0,
        kfproma: 2,
        kfprow: 4,
        pwxx: &pwxx,
        pwxy: &pwxy,
        kbox: &[10, 20], // pt 0 -> subdomain 0 (dmp=10), pt 1 -> subdomain 1 (dmp=20)
        kder: &[2, 1],
        kdmp: &[10, 20, 0],
        ldnrst: &[0, 0],
        ldmask: &[0, 1], // field 1 masked -> untouched (0.0)
        ldml: true,
        pundef: DEFAULT_PUNDEF,
    })
    .unwrap();
    // pt 0 (subdomain 0, base=0): w1*pbuf[5]+w2*pbuf[6]+w3*pbuf[9]+w4*pbuf[10] + 0.25*pbuf[1]
    let exp0 = 0.5 * 15.0 + 0.2 * 16.0 + 0.2 * 19.0 + 0.1 * 20.0 + 0.25 * 11.0;
    // pt 1 (subdomain 1, base=16): w1*pbuf[21]+w2*pbuf[22]+w3*pbuf[25]+w4*pbuf[26] + 0.25*pbuf[17]
    let exp1 = 0.1 * 105.0 + 0.6 * 106.0 + 0.2 * 109.0 + 0.1 * 110.0 + 0.25 * 101.0;
    assert!((out[0] - exp0).abs() < 1.0e-13);
    assert!((out[1] - exp1).abs() < 1.0e-13);
    assert_eq!(out[2], 0.0);
    assert_eq!(out[3], 0.0);

    // LDNRST=1 picks highest-weight point: pt 0 -> w1 (idx 5, val 15), pt 1 -> w2 (idx 16+6, val 106)
    let out_nrst = fpint4_kernel(&Fpint4Inputs {
        pbuf: &pbuf,
        kl0: &kl0,
        kfproma: 2,
        kfprow: 4,
        pwxx: &pwxx,
        pwxy: &pwxy,
        kbox: &[10, 20],
        kder: &[2, 1],
        kdmp: &[10, 20, 0],
        ldnrst: &[1, 0],
        ldmask: &[0, 1],
        ldml: false,
        pundef: DEFAULT_PUNDEF,
    })
    .unwrap();
    assert_eq!(out_nrst[0], 15.0);
    assert_eq!(out_nrst[1], 106.0);
}

#[test]
fn f32_quad12_monotonic_near_boundary_matches_f64() {
    let _cache_guard = lock_global_cache_shared();
    // Regression test for Check H2: near 0 deg / 360 deg (e.g. 0.0000001 deg, 359.999999 deg),
    // SUHOW2 f64 core weights can be ~1e-8..1e-7 (< 10 * f32::EPSILON ~ 1.19e-6, >= 10 * f64::EPSILON).
    // clamp_fpint12_mono must threshold the f64 stencil weights against 10 * f64::EPSILON so f32
    // matches f64 to true f32 precision instead of dropping valid core corners (~4.6e-2 jump).
    let spec = GaussianGridSpec::octahedral(32).unwrap();
    let src_lats = nonuniform_desc_lats_rad(32);
    let safe_lats: Vec<f64> = (0..11)
        .map(|i| src_lats[2] + (src_lats[29] - src_lats[2]) * (i as f64) / 10.0)
        .collect();
    let near_boundary_lons_deg = [
        0.0_f64,
        0.0000001,
        15.0,
        90.0,
        179.9999999,
        180.0,
        270.0,
        355.0,
        359.999999,
    ];
    let tgt_lons: Vec<f64> = near_boundary_lons_deg
        .iter()
        .map(|&d| d.to_radians())
        .collect();
    let (tlats, tlons) = meshgrid(&safe_lats, &tgt_lons);

    let mut field_f64 = Vec::with_capacity(spec.npoints);
    for (r, &n) in spec.nloen.iter().enumerate() {
        let lat = src_lats[r];
        for c in 0..n {
            let lon = (c as f64) * (2.0 * PI / (n as f64));
            // Sharp zonal gradient across 0/360 seam to expose dropped core weights
            field_f64.push(
                280.0 + 20.0 * lat.cos() * (2.0 * lon).sin() + 12.0 * (3.0 * lon + 0.4).cos(),
            );
        }
    }
    let field_f32: Vec<f32> = field_f64.iter().map(|&v| v as f32).collect();

    // 1. Separable field-major batch
    let out_f64 = horizontal_regular_kernel_batch_field_major(
        &field_f64,
        1,
        spec.clone(),
        &src_lats,
        &tlats,
        &tlons,
        InterpolationMethod::Quadratic12,
        MonotonicMode::Clamp4Point,
    )
    .unwrap();
    let out_f32 = horizontal_regular_kernel_batch_field_major(
        &field_f32,
        1,
        spec.clone(),
        &src_lats,
        &tlats,
        &tlons,
        InterpolationMethod::Quadratic12,
        MonotonicMode::Clamp4Point,
    )
    .unwrap();
    let max_abs_sep = out_f64
        .iter()
        .zip(&out_f32)
        .map(|(&a, &b)| (a - f64::from(b)).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_abs_sep < 1.0e-4,
        "f32 separable quad12 monotonic near-boundary mismatch vs f64: max_abs={max_abs_sep}"
    );

    // 2. Unstructured (non-separable) single field
    let mut tlats_u = tlats.clone();
    let mut tlons_u = tlons.clone();
    tlats_u.push(safe_lats[0]);
    tlons_u.push(0.0000001_f64.to_radians());
    let plan = RegularHorizontalPlan::build(
        spec,
        &src_lats,
        &tlats_u,
        &tlons_u,
        InterpolationMethod::Quadratic12,
        MonotonicMode::Clamp4Point,
    )
    .unwrap();
    assert!(!plan.is_separable());
    let u_f64 = plan.apply_single(&field_f64).unwrap();
    let u_f32 = plan.apply_single(&field_f32).unwrap();
    let max_abs_unstruct = u_f64
        .iter()
        .zip(&u_f32)
        .map(|(&a, &b)| (a - f64::from(b)).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_abs_unstruct < 1.0e-4,
        "f32 unstructured quad12 monotonic near-boundary mismatch vs f64: max_abs={max_abs_unstruct}"
    );
}

#[test]
fn halo_north_pole_preserves_longitude_and_matches_separable_vs_unstructured() {
    // Regression test for Bug H1: authentic OpenIFS SLEXTPOL polar padding (KLOEN(0) = KLOEN(1))
    // preserves longitudinal variation on the North Pole row (ila == 0) instead of collapsing all
    // longitudes to col=0 as in legacy _fpint_wrappers.F90's kdgsa=1 ZLSDEPI(0) OOB stack read.
    for spec in [
        GaussianGridSpec::regular(32, 64).unwrap(),
        GaussianGridSpec::octahedral(32).unwrap(),
    ] {
        let src_lats = nonuniform_desc_lats_rad(32);
        let grid = SourceRowGrid::from(spec.clone());
        let mut field = Vec::with_capacity(grid.npoints);
        for (r, &n) in grid.nloen.iter().enumerate() {
            for c in 0..n {
                // Distinct value per (row, col)
                field.push((r as f64) * 1000.0 + (c as f64));
            }
        }

        let test_lats = [src_lats[0], src_lats[1], src_lats[8], src_lats[31]];
        let test_lons_deg = [0.0_f64, 45.0, 123.45, 180.0, 270.125, 355.0, 359.999999];
        let test_lons: Vec<f64> = test_lons_deg.iter().map(|&d| d.to_radians()).collect();
        let (tlats, tlons) = meshgrid(&test_lats, &test_lons);

        let mut tlats_u = tlats.clone();
        let mut tlons_u = tlons.clone();
        tlats_u.push(src_lats[0]);
        tlons_u.push(180.0_f64.to_radians());

        for kslwide in [1_usize, 2] {
            for method in [InterpolationMethod::Nearest, InterpolationMethod::Average] {
                let sep = HaloHorizontalPlan::build(
                    spec.clone(),
                    &src_lats,
                    &tlats,
                    &tlons,
                    method,
                    kslwide,
                )
                .unwrap();
                let unstruct = HaloHorizontalPlan::build(
                    spec.clone(),
                    &src_lats,
                    &tlats_u,
                    &tlons_u,
                    method,
                    kslwide,
                )
                .unwrap();
                let out_sep = sep.apply_single(&field).unwrap();
                let out_u = unstruct.apply_single(&field).unwrap();
                assert_eq!(out_sep.as_slice(), &out_u[..out_sep.len()]);

                if method == InterpolationMethod::Nearest {
                    // On North Pole row 0, target lon=180 deg must select col = nloen[0]/2 (NOT col 0!)
                    let n0 = grid.nloen[0];
                    let expected_180 = (n0 / 2) as f64;
                    assert_eq!(
                        out_sep[3], expected_180,
                        "North Pole lon=180 deg collapsed for kslwide={kslwide}, n0={n0}: got {}",
                        out_sep[3]
                    );
                    // Distinct longitudes 0 deg, 45 deg, 180 deg, 270.125 deg must pick distinct columns
                    assert_ne!(out_sep[0], out_sep[1]);
                    assert_ne!(out_sep[1], out_sep[3]);
                    assert_ne!(out_sep[3], out_sep[4]);
                }
            }
        }
    }
}

#[test]
fn suhowlsm_bilinear_all_16_patterns_and_linear_reproduction() {
    let pdlat = 0.37_f64;
    let pdlo1 = 0.62_f64;
    let pdlo2 = 0.29_f64;
    let table = suhowlsm_bilinear_16_patterns(pdlat, pdlo1, pdlo2);

    // Pattern 0 (all invalid): all zero weights
    assert_eq!(table[0], [0.0; 4]);
    assert!(suhowlsm_bilinear_weights(pdlat, pdlo1, pdlo2, [false; 4]).is_none());

    // All 15 non-empty patterns: convex weights summing to 1.0, exact 0.0 on invalid corners
    for pat in 1..16_usize {
        let valid = [
            (pat & 1) != 0,
            (pat & 2) != 0,
            (pat & 4) != 0,
            (pat & 8) != 0,
        ];
        let w = table[pat];
        let mut sum = 0.0_f64;
        for k in 0..4 {
            if !valid[k] {
                assert_eq!(w[k], 0.0, "masked corner {k} got non-zero weight in pat={pat}");
            } else {
                assert!(
                    w[k] >= 0.0 && w[k] <= 1.0 + 1.0e-15,
                    "weight out of [0,1] for pat={pat}: {}",
                    w[k]
                );
            }
            sum += w[k];
        }
        assert!(
            (sum - 1.0).abs() < 1.0e-14,
            "bilinear weights sum != 1 for pat={pat}: {sum}"
        );
    }

    // Pattern 15 (all valid) matches standard SUHOW2 bilinear exactly
    let w15 = table[15];
    let expected = [
        (1.0 - pdlo1) * (1.0 - pdlat),
        pdlo1 * (1.0 - pdlat),
        (1.0 - pdlo2) * pdlat,
        pdlo2 * pdlat,
    ];
    for k in 0..4 {
        assert!((w15[k] - expected[k]).abs() < 1.0e-15);
    }

    // Partial 3-corner stencil (v1, v3, v4 valid; v2 masked) reproduces linear y-gradient exactly
    let w_three = suhowlsm_bilinear_weights(pdlat, 0.5, 0.5, [true, false, true, true]).unwrap();
    let val_y = w_three[0] * 10.0 + w_three[2] * 20.0 + w_three[3] * 20.0;
    assert!((val_y - (10.0 + 10.0 * pdlat)).abs() < 1.0e-14);
}

#[test]
fn suhowlsm_quadratic12_all_4095_patterns_partition_of_unity_and_matches_suhow2() {
    // Non-uniform descending Gaussian-like latitude intervals (zdy10, zdy21, zdy32 < 0)
    let lat0 = 0.55_f64;
    let lat1 = 0.44_f64;
    let lat2 = 0.31_f64;
    let lat3 = 0.19_f64;
    let zdy10 = lat1 - lat0;
    let zdy21 = lat2 - lat1;
    let zdy32 = lat3 - lat2;
    let zdlat = 0.41_f64;
    let zdy = zdlat * zdy21;
    let (d0, d1, d2, d3) = (0.23_f64, 0.67, 0.38, 0.81);

    assert!(suhowlsm_quadratic12_weights(
        zdy, zdy10, zdy21, zdy32, d0, d1, d2, d3, [false; 12]
    )
    .is_none());

    // Exhaustively check ALL 4095 non-empty validity bitmasks
    for pat in 1..4096_usize {
        let mut valid = [false; 12];
        for (k, v) in valid.iter_mut().enumerate() {
            *v = ((pat >> k) & 1) != 0;
        }
        let w = suhowlsm_quadratic12_weights(zdy, zdy10, zdy21, zdy32, d0, d1, d2, d3, valid)
            .expect("non-empty validity mask must yield weights");
        let mut sum = 0.0_f64;
        for k in 0..12 {
            if !valid[k] {
                assert_eq!(w[k], 0.0, "masked stencil pt {k} non-zero in pat={pat}");
            }
            assert!(w[k].is_finite(), "non-finite weight in pat={pat}");
            sum += w[k];
        }
        assert!(
            (sum - 1.0).abs() < 1.0e-12,
            "12-pt SUHOWLSM weights sum != 1 for pat={pat}: {sum}"
        );
    }

    // All-valid (pat = 4095) matches unmasked SUHOW2 12-point weights < 1e-14
    let w_all =
        suhowlsm_quadratic12_weights(zdy, zdy10, zdy21, zdy32, d0, d1, d2, d3, [true; 12]).unwrap();
    let zwxn3 = ((1.0 + d1) * d1 * (d1 - 1.0)) / 6.0;
    let zwxn2 = -((1.0 + d1) * d1 * (d1 - 2.0)) / 2.0;
    let zwxn1 = ((1.0 + d1) * (d1 - 1.0) * (d1 - 2.0)) / 2.0;
    let zwxn0 = 1.0 - zwxn1 - zwxn2 - zwxn3;
    let zwxs3 = ((1.0 + d2) * d2 * (d2 - 1.0)) / 6.0;
    let zwxs2 = -((1.0 + d2) * d2 * (d2 - 2.0)) / 2.0;
    let zwxs1 = ((1.0 + d2) * (d2 - 1.0) * (d2 - 2.0)) / 2.0;
    let zwxs0 = 1.0 - zwxs1 - zwxs2 - zwxs3;
    let zwy3 = ((zdy + zdy10) * zdy * (zdy - zdy21))
        / ((zdy10 + zdy21 + zdy32) * (zdy21 + zdy32) * zdy32);
    let zwy2 = ((zdy + zdy10) * zdy * (zdy - zdy21 - zdy32))
        / ((zdy10 + zdy21) * zdy21 * (-zdy32));
    let zwy1 = ((zdy + zdy10) * (zdy - zdy21) * (zdy - zdy21 - zdy32))
        / (zdy10 * (-zdy21) * (-zdy21 - zdy32));
    let zwy0 = 1.0 - zwy1 - zwy2 - zwy3;
    let expected = [
        zwxn1 * zwy1,
        zwxn2 * zwy1,
        zwxs1 * zwy2,
        zwxs2 * zwy2,
        (1.0 - d0) * zwy0,
        d0 * zwy0,
        zwxn0 * zwy1,
        zwxn3 * zwy1,
        zwxs0 * zwy2,
        zwxs3 * zwy2,
        (1.0 - d3) * zwy3,
        d3 * zwy3,
    ];
    for k in 0..12 {
        assert!(
            (w_all[k] - expected[k]).abs() < 1.0e-14,
            "SUHOWLSM(all valid) vs SUHOW2 mismatch at k={k}: {} vs {}",
            w_all[k],
            expected[k]
        );
    }
}

#[test]
fn masked_sst_zero_land_bleed_and_nearest_valid_fallback() {
    let _cache_guard = lock_global_cache_shared();
    let spec = GaussianGridSpec::octahedral(32).unwrap();
    let grid = SourceRowGrid::from(spec.clone());
    let src_lats = nonuniform_desc_lats_rad(32);

    // Sea is eastern hemisphere (lon in [pi/2, 3*pi/2]); land is western hemisphere with
    // extreme poison temperature 1000.0 K so ANY land bleed is immediately caught!
    let mut sst = Vec::with_capacity(grid.npoints);
    let mut sst_nan = Vec::with_capacity(grid.npoints);
    let mut src_sea_mask = Vec::with_capacity(grid.npoints);
    for (r, &n) in grid.nloen.iter().enumerate() {
        let lat = src_lats[r];
        for c in 0..n {
            let lon = (c as f64) * (2.0 * PI / (n as f64));
            let is_sea = (0.5 * PI..=1.5 * PI).contains(&lon);
            src_sea_mask.push(is_sea);
            if is_sea {
                let val = 290.0 + 2.0 * lat.cos() * lon.cos();
                sst.push(val);
                sst_nan.push(val);
            } else {
                sst.push(1000.0);
                sst_nan.push(f64::NAN);
            }
        }
    }

    let tgt_lats_1d = synthetic_desc_lats_rad(24);
    let tgt_lons_1d = regular_lons_rad(48);
    let (tlats, tlons) = meshgrid(&tgt_lats_1d, &tgt_lons_1d);
    // Slightly wider sea mask on target (coastal inlets where all 4 source corners are land)
    let tgt_sea_mask: Vec<bool> = tlons
        .iter()
        .map(|&lon| (0.42 * PI..=1.58 * PI).contains(&lon))
        .collect();

    for (method, mono) in [
        (InterpolationMethod::Bilinear, MonotonicMode::Off),
        (InterpolationMethod::Quadratic12, MonotonicMode::Clamp4Point),
        (InterpolationMethod::Average, MonotonicMode::Off),
        (InterpolationMethod::Nearest, MonotonicMode::Off),
    ] {
        let out_no_fb = horizontal_masked_kernel_for_grid(
            &sst,
            grid.clone(),
            &src_lats,
            &tlats,
            &tlons,
            method,
            mono,
            1,
            MaskedApplyOptions {
                source_mask: Some(&src_sea_mask),
                target_mask: Some(&tgt_sea_mask),
                missing_value: None,
                fallback_radius: 0,
                fill_value: f64::NAN,
            },
        )
        .unwrap();

        let out_with_fb = horizontal_masked_kernel_for_grid(
            &sst,
            grid.clone(),
            &src_lats,
            &tlats,
            &tlons,
            method,
            mono,
            1,
            MaskedApplyOptions {
                source_mask: Some(&src_sea_mask),
                target_mask: Some(&tgt_sea_mask),
                missing_value: None,
                fallback_radius: 4,
                fill_value: f64::NAN,
            },
        )
        .unwrap();

        // NaN bitmap without explicit source_mask must match explicit source_mask bit-for-bit!
        let out_nan = horizontal_masked_kernel_for_grid(
            &sst_nan,
            grid.clone(),
            &src_lats,
            &tlats,
            &tlons,
            method,
            mono,
            1,
            MaskedApplyOptions {
                source_mask: None,
                target_mask: Some(&tgt_sea_mask),
                missing_value: None,
                fallback_radius: 4,
                fill_value: f64::NAN,
            },
        )
        .unwrap();

        let mut finite_no_fb = 0_usize;
        let mut finite_with_fb = 0_usize;
        for j in 0..tlats.len() {
            if !tgt_sea_mask[j] {
                assert!(out_no_fb[j].is_nan(), "land target must stay NaN");
                assert!(out_with_fb[j].is_nan(), "land target must stay NaN even with fallback");
                assert!(out_nan[j].is_nan());
            } else {
                if out_no_fb[j].is_finite() {
                    finite_no_fb += 1;
                    assert!(
                        (287.99..=292.01).contains(&out_no_fb[j]),
                        "land poison bled into SST ({method:?}): {}",
                        out_no_fb[j]
                    );
                }
                assert!(
                    out_with_fb[j].is_finite(),
                    "fallback_radius=4 must fill coastal sea target ({method:?}) at j={j}"
                );
                finite_with_fb += 1;
                assert!(
                    (287.99..=292.01).contains(&out_with_fb[j]),
                    "land poison bled into fallback SST ({method:?}): {}",
                    out_with_fb[j]
                );
                assert_eq!(out_with_fb[j], out_nan[j]);
            }
        }
        assert!(finite_with_fb >= finite_no_fb);
        assert!(finite_no_fb > 0);
    }
}

#[test]
fn masked_ll_pole_inclusive_and_reduced_gg_targets_f32_f64_parity() {
    let _cache_guard = lock_global_cache_shared();
    // Pole-inclusive odd-nlat regular lat/lon source grid: +90, +85, ..., -90 (37 x 72)
    let nlat = 37_usize;
    let nlon = 72_usize;
    let ll_grid = SourceRowGrid::from_nloen(vec![nlon; nlat]).unwrap();
    let src_lats: Vec<f64> = (0..nlat)
        .map(|j| (90.0 - 5.0 * (j as f64)).to_radians())
        .collect();
    let mut field_f64 = Vec::with_capacity(ll_grid.npoints);
    for &lat in &src_lats {
        for c in 0..nlon {
            let lon = (c as f64) * (2.0 * PI / (nlon as f64));
            field_f64.push(280.0 + 15.0 * lat.cos() * lon.cos() + 5.0 * lat.sin());
        }
    }
    let field_f32: Vec<f32> = field_f64.iter().map(|&v| v as f32).collect();

    // 1. Target = packed reduced O16 grid (unstructured target!)
    let o16 = GaussianGridSpec::octahedral(32).unwrap();
    let o16_lats_row = nonuniform_desc_lats_rad(32);
    let mut o16_tlats = Vec::with_capacity(o16.npoints);
    let mut o16_tlons = Vec::with_capacity(o16.npoints);
    for (r, &n) in o16.nloen.iter().enumerate() {
        for c in 0..n {
            o16_tlats.push(o16_lats_row[r]);
            o16_tlons.push((c as f64) * (2.0 * PI / (n as f64)));
        }
    }

    for (method, mono) in [
        (InterpolationMethod::Bilinear, MonotonicMode::Off),
        (InterpolationMethod::Quadratic12, MonotonicMode::Off),
        (InterpolationMethod::Quadratic12, MonotonicMode::Clamp4Point),
    ] {
        let out_f64 = horizontal_masked_kernel_for_grid(
            &field_f64,
            ll_grid.clone(),
            &src_lats,
            &o16_tlats,
            &o16_tlons,
            method,
            mono,
            1,
            MaskedApplyOptions::default(),
        )
        .unwrap();
        let out_f32 = horizontal_masked_kernel_for_grid(
            &field_f32,
            ll_grid.clone(),
            &src_lats,
            &o16_tlats,
            &o16_tlons,
            method,
            mono,
            1,
            MaskedApplyOptions::default(),
        )
        .unwrap();

        let max_err_vs_analytic = out_f64
            .iter()
            .zip(o16_tlats.iter().zip(&o16_tlons))
            .map(|(&v, (&la, &lo))| {
                let exact = 280.0 + 15.0 * la.cos() * lo.cos() + 5.0 * la.sin();
                (v - exact).abs()
            })
            .fold(0.0_f64, f64::max);
        let tol = if method == InterpolationMethod::Quadratic12 {
            5.0e-3
        } else {
            1.0e-1
        };
        assert!(
            max_err_vs_analytic < tol,
            "LL->O16 error too large for {method:?}/{mono:?}: {max_err_vs_analytic}"
        );

        let max_f32_diff = out_f64
            .iter()
            .zip(&out_f32)
            .map(|(&a, &b)| (a - f64::from(b)).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_f32_diff < 2.0e-4,
            "LL->O16 f32 vs f64 mismatch for {method:?}/{mono:?}: {max_f32_diff}"
        );
    }

    // 2. Exact recovery at North & South Poles (±90°) on separable mesh & batch parity
    let pole_lats = [90.0_f64.to_radians(), 0.0, (-90.0_f64).to_radians()];
    let pole_lons = [0.0_f64, 90.0_f64.to_radians(), 180.0_f64.to_radians()];
    let (pt_lats, pt_lons) = meshgrid(&pole_lats, &pole_lons);

    let batch_f64 = [field_f64.clone(), field_f64.iter().map(|v| v + 10.0).collect::<Vec<_>>()].concat();
    let out_batch = horizontal_masked_kernel_batch_field_major_for_grid(
        &batch_f64,
        2,
        ll_grid.clone(),
        &src_lats,
        &pt_lats,
        &pt_lons,
        InterpolationMethod::Quadratic12,
        MonotonicMode::Clamp4Point,
        1,
        MaskedApplyOptions::default(),
    )
    .unwrap();
    // North pole exact value: 280 + 5*sin(90) = 285; South pole: 280 + 5*sin(-90) = 275
    for c in 0..3 {
        assert!((out_batch[c] - 285.0).abs() < 1.0e-12);
        assert!((out_batch[6 + c] - 275.0).abs() < 1.0e-12);
        assert!((out_batch[9 + c] - 295.0).abs() < 1.0e-12);
        assert!((out_batch[9 + 6 + c] - 285.0).abs() < 1.0e-12);
    }

    // Verify global MaskedPlanCache was populated (exclusive clear_caches() is tested
    // under lock_global_cache_exclusive() in plan_cache_reuse_separability_lru_eviction_and_clear)
    assert!(!global_masked_cache().is_empty());
}

#[test]
fn masked_separable_vs_unstructured_and_per_field_mask_missing_sentinel() {
    let spec = GaussianGridSpec::octahedral(16).unwrap();
    let grid = SourceRowGrid::from(spec);
    let src_lats = nonuniform_desc_lats_rad(16);
    let nsrc = grid.npoints;

    let mut f0 = Vec::with_capacity(nsrc);
    let mut f1 = Vec::with_capacity(nsrc);
    let mut m0 = Vec::with_capacity(nsrc);
    let mut m1 = Vec::with_capacity(nsrc);
    for (r, &n) in grid.nloen.iter().enumerate() {
        for c in 0..n {
            let v = 270.0 + (r as f64) * 0.8 + (c as f64) * 0.25;
            // Field 0 uses explicit boolean mask; field 1 uses missing_value sentinel -9999.0
            let ok0 = (r + c) % 3 != 0;
            let ok1 = (r + c) % 4 != 0;
            f0.push(if ok0 { v } else { 99999.0 });
            f1.push(if ok1 { v + 5.0 } else { -9999.0 });
            m0.push(ok0);
            m1.push(true);
        }
    }

    let tgt_lats_1d = synthetic_desc_lats_rad(12);
    let tgt_lons_1d = regular_lons_rad(24);
    let (tlats, tlons) = meshgrid(&tgt_lats_1d, &tgt_lons_1d);
    let mut tlats_u = tlats.clone();
    let mut tlons_u = tlons.clone();
    tlats_u.push(tlats[0]);
    tlons_u.push(tlons[0]);

    let tmask: Vec<bool> = (0..tlats.len()).map(|j| j % 5 != 0).collect();
    let mut tmask_u = tmask.clone();
    tmask_u.push(tmask[0]);

    let batch = [f0.clone(), f1.clone()].concat();
    let per_field_masks = [m0.clone(), m1.clone()].concat();

    for (method, mono) in [
        (InterpolationMethod::Bilinear, MonotonicMode::Off),
        (InterpolationMethod::Quadratic12, MonotonicMode::Off),
        (InterpolationMethod::Quadratic12, MonotonicMode::Clamp4Point),
        (InterpolationMethod::Average, MonotonicMode::Off),
        (InterpolationMethod::Nearest, MonotonicMode::Off),
    ] {
        let sep_plan = crate::MaskedHorizontalPlan::build_for_grid(
            grid.clone(),
            &src_lats,
            &tlats,
            &tlons,
            method,
            mono,
            1,
        )
        .unwrap();
        let unstruct_plan = crate::MaskedHorizontalPlan::build_for_grid(
            grid.clone(),
            &src_lats,
            &tlats_u,
            &tlons_u,
            method,
            mono,
            1,
        )
        .unwrap();
        assert!(sep_plan.is_separable());
        assert!(!unstruct_plan.is_separable());

        let out_sep = sep_plan
            .apply_batch_field_major(
                &batch,
                2,
                MaskedApplyOptions {
                    source_mask: Some(&per_field_masks),
                    target_mask: Some(&tmask),
                    missing_value: Some(-9999.0),
                    fallback_radius: 2,
                    fill_value: f64::NAN,
                },
            )
            .unwrap();
        let out_u = unstruct_plan
            .apply_batch_field_major(
                &batch,
                2,
                MaskedApplyOptions {
                    source_mask: Some(&per_field_masks),
                    target_mask: Some(&tmask_u),
                    missing_value: Some(-9999.0),
                    fallback_radius: 2,
                    fill_value: f64::NAN,
                },
            )
            .unwrap();

        let n_t = tlats.len();
        let n_tu = tlats_u.len();
        for f in 0..2 {
            for j in 0..n_t {
                let a = out_sep[f * n_t + j];
                let b = out_u[f * n_tu + j];
                if !tmask[j] {
                    assert!(a.is_nan() && b.is_nan());
                } else {
                    assert!(a.is_finite() && b.is_finite());
                    assert!(
                        (a - b).abs() < 1.0e-12,
                        "sep vs unstruct mismatch for {method:?}/{mono:?} f={f} j={j}: {a} vs {b}"
                    );
                    assert!(a < 1000.0 && a > 0.0, "poison/sentinel leaked: {a}");
                }
            }
        }
    }
}
