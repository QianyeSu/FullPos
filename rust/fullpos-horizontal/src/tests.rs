//! Comprehensive unit tests for `fullpos-horizontal`.

use core::f64::consts::PI;
use std::sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard};

use fullpos_core::{GaussianGridSpec, HealpixGridSpec, HealpixOrder};

use crate::{
    apply_conservative_batch, apply_conservative_single, apply_conservative_single_with_mode,
    clear_caches, fpavg_kernel, fpint12_kernel, fpint4_kernel, fpint4x_kernel, fpnear_kernel,
    global_conservative_cache, global_healpix_cache, global_horizontal_cache, global_masked_cache,
    grid_cell_areas, grid_to_healpix_batch, healpix_interpolate_batch, healpix_interpolate_single,
    healpix_pixel_latlon_rad, healpix_to_healpix_batch, horizontal_halo_kernel,
    horizontal_halo_kernel_batch, horizontal_masked_kernel_batch_field_major_for_grid,
    horizontal_masked_kernel_for_grid, horizontal_regular_kernel, horizontal_regular_kernel_batch,
    horizontal_regular_kernel_batch_field_major, horizontal_regular_kernel_for_grid,
    is_regular_stencil_safe_lat, modify_precipitation_field, modify_precipitation_field_batch,
    suhow1, suhow1_raw, suhow2, suhow2_raw, suhowlsm_bilinear_16_patterns,
    suhowlsm_bilinear_weights, suhowlsm_quadratic12_weights, suhox1, sync_cache_limits,
    ConservativeGrid, ConservativePlan, Fpint12Inputs, Fpint4Inputs, Fpint4xInputs,
    HaloHorizontalPlan, HaloKernelInputs, HealpixInterpMethod, HealpixPlan, HorizontalPlanCache,
    InterpolationMethod, MaskedApplyOptions, MaskedPlanCache, MissingValueMode, MonotonicMode,
    PolarMode, RegularHorizontalPlan, SourceRowGrid, DEFAULT_PUNDEF, MAX_CACHED_PLANS,
    MIR_351_TOL_RAD,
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
            assert!(
                (v - c).abs() < 1.0e-12,
                "method={method:?} mono={mono:?} got {v}"
            );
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

    assert!(tlats
        .iter()
        .any(|&lat| !is_regular_stencil_safe_lat(lat, &src_lats)));
    assert!(tlats
        .iter()
        .any(|&lat| is_regular_stencil_safe_lat(lat, &src_lats)));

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

    assert!(
        min_u < 0.0,
        "unconstrained quadratic12 should overshoot below 0, got {min_u}"
    );
    assert!(
        min_m >= 0.0,
        "monotonic quadratic12 must not undershoot, got {min_m}"
    );
    assert!(
        max_m <= 1.0,
        "monotonic quadratic12 must not overshoot, got {max_m}"
    );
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
    for method in [
        InterpolationMethod::Bilinear,
        InterpolationMethod::Quadratic12,
    ] {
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
            assert!(
                (a - b).abs() < 1.0e-12,
                "odd-nlat recovery failed: {a} vs {b}"
            );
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
    let raw2 = suhow2_raw(
        &grid,
        &src_lats,
        &raw1,
        [1.0, 0.5],
        &[1.0],
        &[2.5],
        12,
        true,
    )
    .unwrap();
    let sum_weights: f64 = raw2.pwxx.iter().sum::<f64>() + raw2.pwxy.iter().sum::<f64>();
    assert!(
        (sum_weights - 1.0).abs() < 1.0e-13,
        "LDML combined weights should sum to 1.0, got {sum_weights}"
    );

    // High-level suhow1 + suhow2 mask renormalization
    let base = suhow1(
        &spec,
        &src_lats,
        &tlats,
        &tlons,
        InterpolationMethod::Bilinear,
    )
    .unwrap();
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
fn suhow2_renormalization_stability_guard() {
    let spec = GaussianGridSpec::regular(8, 16).unwrap();
    let src_lats = nonuniform_desc_lats_rad(8);
    let tlats = [0.5 * (src_lats[3] + src_lats[4])];
    let tlons = [0.35_f64];

    let base_q12 = suhow1(
        &spec,
        &src_lats,
        &tlats,
        &tlons,
        InterpolationMethod::Quadratic12,
    )
    .unwrap();
    assert_eq!(base_q12.kbinl, 12);
    assert!((base_q12.weights.iter().sum::<f64>() - 1.0).abs() < 1.0e-13);

    // 1. Masked Quadratic12 stencil with a negative remaining sum must zero the row
    // instead of dividing by a negative denominator and inverting signs.
    let mut neg_mask = vec![1.0_f64; spec.npoints];
    let mut neg_remaining_sum = 0.0_f64;
    for (&src_idx, &w) in base_q12.kl0.iter().zip(base_q12.weights.iter()) {
        if w >= 0.0 {
            neg_mask[src_idx] = 0.0;
        } else {
            neg_remaining_sum += w;
        }
    }
    assert!(
        neg_remaining_sum < 0.0,
        "expected negative remaining Quadratic12 sum, got {neg_remaining_sum}"
    );
    let masked_neg = suhow2(&base_q12, &neg_mask).unwrap();
    assert!(
        masked_neg.masked_weights.iter().all(|&w| w == 0.0),
        "negative remaining weight sum should zero the row, got {:?}",
        masked_neg.masked_weights
    );

    // 2. Severe cancellation (0 < sum <= 1e-11 * abs_sum) must zero the row
    // instead of amplifying weights.
    let mut cancelled = base_q12.clone();
    cancelled.weights.fill(0.0);
    cancelled.weights[0] = 1.0;
    cancelled.weights[1] = -1.0 + 1.0e-13;
    let all_valid_mask = vec![1.0_f64; spec.npoints];
    let masked_cancelled = suhow2(&cancelled, &all_valid_mask).unwrap();
    assert!(
        masked_cancelled.masked_weights.iter().all(|&w| w == 0.0),
        "severely cancelled weight sum should zero the row, got {:?}",
        masked_cancelled.masked_weights
    );

    // 3. Non-finite unmasked weights (NaN, +inf, -inf) must zero the row.
    for bad_weight in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut non_finite = base_q12.clone();
        non_finite.weights[0] = bad_weight;
        let masked_non_finite = suhow2(&non_finite, &all_valid_mask).unwrap();
        assert!(
            masked_non_finite
                .masked_weights
                .iter()
                .all(|&w| w == 0.0 && w.is_finite()),
            "non-finite unmasked weight {bad_weight:?} should zero the row, got {:?}",
            masked_non_finite.masked_weights
        );
    }

    // 4. Valid masked Bilinear and Quadratic12 stencils still renormalize to sum to 1.0.
    let base_bilin = suhow1(
        &spec,
        &src_lats,
        &tlats,
        &tlons,
        InterpolationMethod::Bilinear,
    )
    .unwrap();
    let mut bilin_mask = vec![1.0_f64; spec.npoints];
    bilin_mask[base_bilin.kl0[0]] = 0.0;
    let masked_bilin = suhow2(&base_bilin, &bilin_mask).unwrap();
    assert_eq!(masked_bilin.masked_weights[0], 0.0);
    assert!(
        (masked_bilin.masked_weights.iter().sum::<f64>() - 1.0).abs() < 1.0e-14,
        "valid masked Bilinear weights should sum to 1.0"
    );

    let mut q12_valid_mask = vec![1.0_f64; spec.npoints];
    q12_valid_mask[base_q12.kl0[0]] = 0.0;
    let masked_q12_valid = suhow2(&base_q12, &q12_valid_mask).unwrap();
    assert_eq!(masked_q12_valid.masked_weights[0], 0.0);
    assert!(
        masked_q12_valid
            .masked_weights
            .iter()
            .all(|w| w.is_finite()),
        "valid masked Quadratic12 weights must be finite"
    );
    assert!(
        (masked_q12_valid.masked_weights.iter().sum::<f64>() - 1.0).abs() < 1.0e-13,
        "valid masked Quadratic12 weights should sum to 1.0, got {}",
        masked_q12_valid.masked_weights.iter().sum::<f64>()
    );
}

#[test]
fn plan_cache_reuse_separability_lru_eviction_and_clear() {
    let _cfg_guard = crate::plan::RUNTIME_CONFIG_TEST_LOCK
        .read()
        .unwrap_or_else(|e| e.into_inner());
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
    assert!(
        Arc::ptr_eq(&p1, &p2),
        "identical request must hit plan cache"
    );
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
    assert!(
        Arc::ptr_eq(&mp1, &mp2),
        "identical masked request must hit cache"
    );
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
        let h4 = HealpixGridSpec::new(4, HealpixOrder::Ring).unwrap();
        let _ = global_conservative_cache()
            .get_or_build(
                &ConservativeGrid::Healpix(h4),
                &ConservativeGrid::Healpix(h4),
            )
            .unwrap();
        let _ = global_healpix_cache()
            .get_or_build(h4, &tlats, &tlons, HealpixInterpMethod::Nearest)
            .unwrap();
        assert!(global_horizontal_cache().counts().1 >= 1);
        assert!(!global_masked_cache().is_empty());
        assert!(!global_conservative_cache().is_empty());
        assert!(!global_healpix_cache().is_empty());

        clear_caches();
        assert_eq!(global_horizontal_cache().counts(), (0, 0));
        assert!(global_masked_cache().is_empty());
        assert!(global_conservative_cache().is_empty());
        assert!(global_healpix_cache().is_empty());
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
    let field: Vec<f64> = (0..grid.npoints)
        .map(|i| (i as f64) * 1.37 - 50.0)
        .collect();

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
    for (idx, &plat) in tlats.iter().enumerate() {
        if !is_regular_stencil_safe_lat(plat, &src_lats) {
            assert_eq!(
                out_mono[idx], out_mono_u[idx],
                "polar row separable vs unstructured must be bit-exact at idx={idx}"
            );
        } else {
            let scale = out_mono_u[idx].abs().max(1.0);
            assert!(
                (out_mono[idx] - out_mono_u[idx]).abs() <= 1.0e-13 * scale,
                "interior row separable vs unstructured drift at idx={idx}: {} vs {}",
                out_mono[idx],
                out_mono_u[idx]
            );
        }
    }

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
    for (pat, &w) in table.iter().enumerate().skip(1) {
        let valid = [
            (pat & 1) != 0,
            (pat & 2) != 0,
            (pat & 4) != 0,
            (pat & 8) != 0,
        ];
        let mut sum = 0.0_f64;
        for k in 0..4 {
            if !valid[k] {
                assert_eq!(
                    w[k], 0.0,
                    "masked corner {k} got non-zero weight in pat={pat}"
                );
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

    assert!(
        suhowlsm_quadratic12_weights(zdy, zdy10, zdy21, zdy32, d0, d1, d2, d3, [false; 12])
            .is_none()
    );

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
    let zwy3 =
        ((zdy + zdy10) * zdy * (zdy - zdy21)) / ((zdy10 + zdy21 + zdy32) * (zdy21 + zdy32) * zdy32);
    let zwy2 = ((zdy + zdy10) * zdy * (zdy - zdy21 - zdy32)) / ((zdy10 + zdy21) * zdy21 * (-zdy32));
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
                ..Default::default()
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
                ..Default::default()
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
                ..Default::default()
            },
        )
        .unwrap();

        let mut finite_no_fb = 0_usize;
        let mut finite_with_fb = 0_usize;
        for j in 0..tlats.len() {
            if !tgt_sea_mask[j] {
                assert!(out_no_fb[j].is_nan(), "land target must stay NaN");
                assert!(
                    out_with_fb[j].is_nan(),
                    "land target must stay NaN even with fallback"
                );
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

    let batch_f64 = [
        field_f64.clone(),
        field_f64.iter().map(|v| v + 10.0).collect::<Vec<_>>(),
    ]
    .concat();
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
                    ..Default::default()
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
                    ..Default::default()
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

// ===========================================================================
// Physical Corrections, Vector/Tensor Rotation, CubicQM/WENO,
// SLEXTPOL Opt-In, and Regional Projection Grids Tests
// ===========================================================================

#[test]
fn correct_surface_orography_identity_lapse_hydrostatic_and_rh_preservation() {
    use crate::{
        correct_surface_orography, relative_humidity_from_q, saturation_specific_humidity,
        OrographyCorrectionOptions,
    };
    use fullpos_core::constants::{RDTDZ1, RG};

    // 1. Exact identity when target_orography == source_orography (delta_z == 0)
    let phi_src = vec![0.0_f64, 5_000.0, 15_000.0, 30_000.0];
    let sp = vec![101_325.0_f64, 95_000.0, 84_000.0, 70_000.0];
    let t2m = vec![290.0_f64, 285.0, 278.0, 268.0];
    let ts = vec![292.0_f64, 286.0, 277.0, 266.0];
    let q2m = vec![0.010_f64, 0.007, 0.004, 0.002];
    let rh2m = vec![0.75_f64, 0.65, 0.55, 0.45];

    let id_out = correct_surface_orography(
        &phi_src,
        &phi_src,
        Some(&sp),
        Some(&t2m),
        Some(&ts),
        Some(&q2m),
        Some(&rh2m),
        OrographyCorrectionOptions::default(),
    )
    .unwrap();
    assert_eq!(id_out.sp.unwrap(), sp);
    assert_eq!(id_out.t2m.unwrap(), t2m);
    assert_eq!(id_out.ts.unwrap(), ts);
    assert_eq!(id_out.q2m.unwrap(), q2m);
    assert_eq!(id_out.rh2m.unwrap(), rh2m);

    // 2. Non-zero delta_z: exact RDTDZ1 lapse rate, hydrostatic pressure, RH preservation, invertibility
    let dz = vec![500.0_f64, -400.0, 1_200.0, -800.0];
    let phi_tgt: Vec<f64> = phi_src.iter().zip(&dz).map(|(&p, &d)| p + RG * d).collect();
    let rh0: Vec<f64> = (0..4)
        .map(|i| relative_humidity_from_q(t2m[i], q2m[i], sp[i], false))
        .collect();

    let adj = correct_surface_orography(
        &phi_src,
        &phi_tgt,
        Some(&sp),
        Some(&t2m),
        Some(&ts),
        Some(&q2m),
        None,
        OrographyCorrectionOptions::default(),
    )
    .unwrap();
    let sp_a = adj.sp.unwrap();
    let t2m_a = adj.t2m.unwrap();
    let ts_a = adj.ts.unwrap();
    let q2m_a = adj.q2m.unwrap();

    for i in 0..4 {
        assert!((t2m_a[i] - (t2m[i] + RDTDZ1 * dz[i])).abs() < 1.0e-12);
        assert!((ts_a[i] - (ts[i] + RDTDZ1 * dz[i])).abs() < 1.0e-12);
        if dz[i] > 0.0 {
            assert!(sp_a[i] < sp[i]);
            assert!(t2m_a[i] < t2m[i]);
        } else {
            assert!(sp_a[i] > sp[i]);
            assert!(t2m_a[i] > t2m[i]);
        }
        let rh_new = relative_humidity_from_q(t2m_a[i], q2m_a[i], sp_a[i], false);
        assert!(
            (rh_new - rh0[i]).abs() < 1.0e-13,
            "RH not preserved at i={i}: {rh_new} vs {}",
            rh0[i]
        );
        let qsat = saturation_specific_humidity(t2m_a[i], sp_a[i], false);
        assert!(q2m_a[i] >= 0.0 && q2m_a[i] <= qsat + 1.0e-15);
    }

    // Exact inverse round-trip (phi_tgt -> phi_src)
    let back = correct_surface_orography(
        &phi_tgt,
        &phi_src,
        Some(&sp_a),
        Some(&t2m_a),
        Some(&ts_a),
        Some(&q2m_a),
        None,
        OrographyCorrectionOptions::default(),
    )
    .unwrap();
    for i in 0..4 {
        assert!((back.sp.as_ref().unwrap()[i] - sp[i]).abs() < 1.0e-10);
        assert!((back.t2m.as_ref().unwrap()[i] - t2m[i]).abs() < 1.0e-12);
        assert!((back.ts.as_ref().unwrap()[i] - ts[i]).abs() < 1.0e-12);
        assert!((back.q2m.as_ref().unwrap()[i] - q2m[i]).abs() < 1.0e-14);
    }

    // 3. f32 vs f64 parity & parallel threshold path
    let n_par = 20_000_usize;
    let p_src_f64: Vec<f64> = (0..n_par).map(|i| ((i % 100) as f64) * 100.0).collect();
    let p_tgt_f64: Vec<f64> = (0..n_par)
        .map(|i| (((i + 37) % 100) as f64) * 100.0)
        .collect();
    let sp_f64: Vec<f64> = (0..n_par)
        .map(|i| 95_000.0 + ((i % 50) as f64) * 120.0)
        .collect();
    let t_f64: Vec<f64> = (0..n_par)
        .map(|i| 275.0 + ((i % 30) as f64) * 0.7)
        .collect();
    let p_src_f32: Vec<f32> = p_src_f64.iter().map(|&v| v as f32).collect();
    let p_tgt_f32: Vec<f32> = p_tgt_f64.iter().map(|&v| v as f32).collect();
    let sp_f32: Vec<f32> = sp_f64.iter().map(|&v| v as f32).collect();
    let t_f32: Vec<f32> = t_f64.iter().map(|&v| v as f32).collect();

    let res64 = correct_surface_orography(
        &p_src_f64,
        &p_tgt_f64,
        Some(&sp_f64),
        Some(&t_f64),
        None,
        None,
        None,
        OrographyCorrectionOptions::default(),
    )
    .unwrap();
    let res32 = correct_surface_orography(
        &p_src_f32,
        &p_tgt_f32,
        Some(&sp_f32),
        Some(&t_f32),
        None,
        None,
        None,
        OrographyCorrectionOptions::default(),
    )
    .unwrap();
    for i in (0..n_par).step_by(97) {
        let rel_sp = (res64.sp.as_ref().unwrap()[i] - f64::from(res32.sp.as_ref().unwrap()[i]))
            .abs()
            / res64.sp.as_ref().unwrap()[i];
        assert!(rel_sp < 1.0e-6, "f32 sp parity failed at i={i}: {rel_sp}");
        let abs_t =
            (res64.t2m.as_ref().unwrap()[i] - f64::from(res32.t2m.as_ref().unwrap()[i])).abs();
        assert!(abs_t < 1.0e-4, "f32 t2m parity failed at i={i}: {abs_t}");
    }
}

#[test]
fn clip_physical_fields_and_fphor12_modes() {
    use crate::{
        clip_physical_field, fphor12_clip, ClipFieldOptions, Fphor12Mode, PhysicalFieldKind,
    };

    // q >= 0, rh in [0, 1], cloud fraction in [0, 1], lsm binary {0, 1}
    let q_in = vec![-1.0e-4_f64, 0.0, 0.012, f64::NAN];
    let q_out = clip_physical_field(
        &q_in,
        PhysicalFieldKind::NonNegative,
        ClipFieldOptions::default(),
    )
    .unwrap();
    assert_eq!(q_out[0], 0.0);
    assert_eq!(q_out[2], 0.012);
    assert!(q_out[3].is_nan());

    let rh_in = vec![-0.15_f64, 0.42, 1.18];
    let rh_out = clip_physical_field(
        &rh_in,
        PhysicalFieldKind::RelativeHumidity,
        ClipFieldOptions::default(),
    )
    .unwrap();
    assert_eq!(rh_out, vec![0.0, 0.42, 1.0]);

    let lsm_raw = vec![-0.1_f64, 0.49, 0.50, 0.99, 1.2];
    let lsm_bin = clip_physical_field(
        &lsm_raw,
        PhysicalFieldKind::LandSeaMask,
        ClipFieldOptions::default(),
    )
    .unwrap();
    assert_eq!(lsm_bin, vec![0.0, 0.0, 1.0, 1.0, 1.0]);

    // Snow over land/sea with critical melting temperature RTT = 273.16 K (KORR = 2)
    let snow = vec![-0.02_f64, 0.15, 0.20, 0.30];
    let lsm = vec![1.0_f64, 0.0, 1.0, 1.0];
    let ts = vec![265.0_f64, 265.0, 280.0, 270.0];
    let snow_out = clip_physical_field(
        &snow,
        PhysicalFieldKind::Snow,
        ClipFieldOptions {
            lsm: Some(&lsm),
            surface_temperature: Some(&ts),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(snow_out, vec![0.0, 0.0, 0.0, 0.30]);

    // Soil moisture with land/sea mask: clamped [0, 1] over land, 1.0 over sea (KORR = 3)
    let sw = vec![-0.2_f64, 0.5, 1.4, 0.3];
    let sw_out = clip_physical_field(
        &sw,
        PhysicalFieldKind::SoilMoisture,
        ClipFieldOptions {
            lsm: Some(&lsm),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(sw_out, vec![0.0, 1.0, 1.0, 0.3]);

    // Direct FPHOR12 KORR=1 (land min + sea fixed)
    let korr1 = fphor12_clip(
        &[-0.5_f64, 0.8, 0.3],
        Fphor12Mode::LandMinSeaFixed,
        Some(&[1.0, 0.0, 0.5]),
        None,
        None,
        None,
        None,
        None,
        1.0,
        2.0,
        0.0,
        10.0,
        1.0,
        0.0,
    )
    .unwrap();
    assert!((korr1[0] - 0.0).abs() < 1.0e-15);
    assert!((korr1[1] - 2.0).abs() < 1.0e-15);
    assert!((korr1[2] - 1.15).abs() < 1.0e-15);
}

#[test]
fn clip_physical_fields_reflectivity_and_pbl_presets() {
    use crate::{clip_physical_field, ClipFieldOptions, PhysicalFieldKind};

    for kind_name in [
        "srex",
        "sim_ref_max",
        "xclph",
        "xclphmf",
        "xvein",
        "xvmaxth",
    ] {
        let parsed = PhysicalFieldKind::parse(kind_name).unwrap();
        assert_eq!(parsed, PhysicalFieldKind::NonNegative);
        let out = clip_physical_field(
            &[-0.25_f64, 0.0, 12.5, f64::NAN],
            parsed,
            ClipFieldOptions::default(),
        )
        .unwrap();
        assert_eq!(out[0], 0.0);
        assert_eq!(out[1], 0.0);
        assert_eq!(out[2], 12.5);
        assert!(out[3].is_nan());
    }
}

#[test]
fn diagnose_sim_ref_max_interpolation_strided_and_f32_parity() {
    use crate::{diagnose_sim_ref_max, SimRefMaxOptions};
    use fullpos_core::constants::RG;

    // 2 columns x 4 levels (top-to-bottom):
    // Col 0: orog = 500 m, target height = 500 + 3000 = 3500 m.
    // Levels at [5000, 4000, 2000, 600] m -> ilev = 2 (2000 m), level above = 1 (4000 m).
    // At 3500 m (75% of way from 2000 -> 4000): 0.25 * 4.0 + 0.75 * 20.0 = 16.0 > max(4.0, 1.0) = 16.0.
    // Col 1: orog = 0 m, target height = 3000 m, all levels <= 2500 m (ilev = 0 top level), max = 12.0.
    let nlev = 4;
    let ncol = 2;
    let heights = [
        5000.0_f64, 4000.0, 2000.0, 600.0, // col 0
        2500.0, 1800.0, 900.0, 100.0, // col 1
    ];
    let geopotential: Vec<f64> = heights.iter().map(|&h| h * RG).collect();
    let reflectivity = vec![
        2.0_f64, 20.0, 4.0, 1.0, // col 0
        12.0, 8.0, 5.0, 3.0, // col 1
    ];
    let orography = vec![500.0 * RG, 0.0];

    let out = diagnose_sim_ref_max(
        &reflectivity,
        &geopotential,
        Some(&orography),
        ncol,
        nlev,
        1,
        SimRefMaxOptions::default(),
    )
    .unwrap();
    assert!((out[0] - 16.0).abs() < 1.0e-12);
    assert!((out[1] - 12.0).abs() < 1.0e-12);

    // Ascending (bottom-to-top) height order gives identical output, with geopotential_is_geopotential=false
    let heights_asc = [
        600.0_f64, 2000.0, 4000.0, 5000.0, // col 0
        100.0, 900.0, 1800.0, 2500.0, // col 1
    ];
    let refl_asc = [
        1.0_f64, 4.0, 20.0, 2.0, // col 0
        3.0, 5.0, 8.0, 12.0, // col 1
    ];
    let orog_m = [500.0_f64, 0.0];
    let out_asc = diagnose_sim_ref_max(
        &refl_asc,
        &heights_asc,
        Some(&orog_m),
        ncol,
        nlev,
        1,
        SimRefMaxOptions {
            geopotential_is_geopotential: false,
            orography_is_geopotential: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!((out_asc[0] - out[0]).abs() < 1.0e-12);
    assert!((out_asc[1] - out[1]).abs() < 1.0e-12);

    // Strided layout (n_outer=1, nlev=4, n_inner=2)
    let mut refl_strided = vec![0.0_f64; nlev * ncol];
    let mut geo_strided = vec![0.0_f64; nlev * ncol];
    for c in 0..ncol {
        for k in 0..nlev {
            refl_strided[k * ncol + c] = reflectivity[c * nlev + k];
            geo_strided[k * ncol + c] = geopotential[c * nlev + k];
        }
    }
    let out_strided = diagnose_sim_ref_max(
        &refl_strided,
        &geo_strided,
        Some(&orography),
        1,
        nlev,
        ncol,
        SimRefMaxOptions::default(),
    )
    .unwrap();
    assert_eq!(out_strided, out);

    // f32 parity
    let refl32: Vec<f32> = reflectivity.iter().map(|&v| v as f32).collect();
    let geo32: Vec<f32> = geopotential.iter().map(|&v| v as f32).collect();
    let orog32: Vec<f32> = orography.iter().map(|&v| v as f32).collect();
    let out32 = diagnose_sim_ref_max(
        &refl32,
        &geo32,
        Some(&orog32),
        ncol,
        nlev,
        1,
        SimRefMaxOptions::default(),
    )
    .unwrap();
    assert!((f64::from(out32[0]) - out[0]).abs() < 1.0e-4);
    assert!((f64::from(out32[1]) - out[1]).abs() < 1.0e-4);

    // Negative dBZ preserved when clip_non_negative = false, clamped when true
    let neg_refl = vec![-20.0_f64, -15.0, -10.0, -5.0];
    let out_unclamped = diagnose_sim_ref_max(
        &neg_refl,
        &geopotential[..nlev],
        Some(&[orography[0]]),
        1,
        nlev,
        1,
        SimRefMaxOptions {
            clip_non_negative: false,
            ..Default::default()
        },
    )
    .unwrap();
    assert!((out_unclamped[0] - (-5.0)).abs() < 1.0e-12);
    let out_clamped = diagnose_sim_ref_max(
        &neg_refl,
        &geopotential[..nlev],
        Some(&[orography[0]]),
        1,
        nlev,
        1,
        SimRefMaxOptions::default(),
    )
    .unwrap();
    assert_eq!(out_clamped[0], 0.0);

    // Trailing-suffix 2D orography when axis splits outer and inner dims:
    // shape (T=2, Y=3, LEV=4, X=5) with axis=2 (n_outer=6, nlev=4, n_inner=5, ncol=30)
    // and (Y=3, X=5) trailing orography (len=15, ncol % 15 == 0, n_inner % 15 != 0).
    let (nt, ny, nz, nx) = (2_usize, 3_usize, 4_usize, 5_usize);
    let mut r4 = vec![0.0_f64; nt * ny * nz * nx];
    let mut g4 = vec![0.0_f64; nt * ny * nz * nx];
    let mut o2 = vec![0.0_f64; ny * nx];
    for t in 0..nt {
        for y in 0..ny {
            for x in 0..nx {
                o2[y * nx + x] = ((y * nx + x) as f64) * 50.0 * 9.80665;
                for k in 0..nz {
                    let idx = ((t * ny + y) * nz + k) * nx + x;
                    g4[idx] = ((3 - k) as f64) * 1500.0 * 9.80665;
                    r4[idx] = (t * 10 + y * 2 + x + k) as f64;
                }
            }
        }
    }
    let out_split = diagnose_sim_ref_max(
        &r4,
        &g4,
        Some(&o2),
        nt * ny,
        nz,
        nx,
        SimRefMaxOptions::default(),
    )
    .unwrap();
    let o2_full: Vec<f64> = (0..nt).flat_map(|_| o2.iter().copied()).collect();
    let out_split_full = diagnose_sim_ref_max(
        &r4,
        &g4,
        Some(&o2_full),
        nt * ny,
        nz,
        nx,
        SimRefMaxOptions::default(),
    )
    .unwrap();
    assert_eq!(out_split, out_split_full);

    // Column where all levels sit above orog + max_height_m: must clamp to lowest level
    // without extrapolating downward past g_lo.
    let refl_above = vec![0.0_f64, 1.0, 2.0, 5.0]; // top=5000m (0.0) .. bottom=600m (5.0)
    let out_above = diagnose_sim_ref_max(
        &refl_above,
        &geopotential[..nlev],
        Some(&[0.0]),
        1,
        nlev,
        1,
        SimRefMaxOptions {
            max_height_m: 400.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(out_above[0], 5.0);

    // Empty column batch (ncol == 0) accepts non-empty suffix orography (len == 5)
    let empty: [f64; 0] = [];
    let out_empty = diagnose_sim_ref_max(
        &empty,
        &empty,
        Some(&o2[..nx]),
        0,
        nz,
        nx,
        SimRefMaxOptions::default(),
    )
    .unwrap();
    assert!(out_empty.is_empty());
}

#[test]
fn diagnose_simulated_reflectivity_density_corrected_and_f32_parity() {
    use crate::{diagnose_simulated_reflectivity, SimReflectivityConfig};

    let t = vec![265.0_f64, 282.0, 290.0];
    let p = vec![60_000.0_f64, 85_000.0, 95_000.0];
    let q = vec![0.004_f64, 0.010, 0.012];
    let qr = vec![2.0e-4_f64, 5.0e-4, 0.0];
    let qi = vec![5.0e-5_f64, 0.0, 0.0];
    let qs = vec![1.0e-4_f64, 0.0, 0.0];
    let qg = vec![8.0e-5_f64, 2.0e-4, 0.0]; // col 0 cold (< RTT), col 1 warm (>= RTT)

    let (mmh_opt, dbz_opt) = diagnose_simulated_reflectivity(
        &t,
        &p,
        Some(&q),
        None,
        Some(&qr),
        Some(&qi),
        Some(&qs),
        Some(&qg),
        None,
        true,
        true,
        SimReflectivityConfig::default(),
    )
    .unwrap();
    let mmh = mmh_opt.unwrap();
    let dbz = dbz_opt.unwrap();
    assert!(mmh[0] > 0.0 && dbz[0] > 10.0);
    assert!(mmh[1] > mmh[0] && dbz[1] > dbz[0]);
    assert_eq!(mmh[2], 0.0);
    assert_eq!(dbz[2], 0.0); // 10 * log10(1e18 * 1e-18) = 0 dBZ

    // f32 parity
    let t32: Vec<f32> = t.iter().map(|&v| v as f32).collect();
    let p32: Vec<f32> = p.iter().map(|&v| v as f32).collect();
    let q32: Vec<f32> = q.iter().map(|&v| v as f32).collect();
    let qr32: Vec<f32> = qr.iter().map(|&v| v as f32).collect();
    let qi32: Vec<f32> = qi.iter().map(|&v| v as f32).collect();
    let qs32: Vec<f32> = qs.iter().map(|&v| v as f32).collect();
    let qg32: Vec<f32> = qg.iter().map(|&v| v as f32).collect();
    let (mmh32_opt, dbz32_opt) = diagnose_simulated_reflectivity(
        &t32,
        &p32,
        Some(&q32),
        None,
        Some(&qr32),
        Some(&qi32),
        Some(&qs32),
        Some(&qg32),
        None,
        true,
        true,
        SimReflectivityConfig::default(),
    )
    .unwrap();
    let mmh32 = mmh32_opt.unwrap();
    let dbz32 = dbz32_opt.unwrap();
    for i in 0..3 {
        assert!((f64::from(mmh32[i]) - mmh[i]).abs() < 1.0e-3);
        assert!((f64::from(dbz32[i]) - dbz[i]).abs() < 1.0e-3);
    }

    // rain_exp_x override propagates into both rxlbexr (1 / (rain_exp_x - rain_b)) and zlbda^(rain_exp_x - 6)
    let rain_cfg = SimReflectivityConfig {
        rain_exp_x: 0.0,
        ..Default::default()
    };
    let (mmh_rx, _) = diagnose_simulated_reflectivity(
        &[285.0_f64],
        &[85_000.0_f64],
        Some(&[0.010_f64]),
        None,
        Some(&[4.0e-4_f64]),
        None,
        None,
        None,
        None,
        true,
        false,
        rain_cfg,
    )
    .unwrap();
    let mmh_rx = mmh_rx.unwrap();
    let rho = 85_000.0
        / ((rain_cfg.rd + (rain_cfg.rv - rain_cfg.rd) * 0.010 - rain_cfg.rd * 4.0e-4) * 285.0);
    let rxar = (std::f64::consts::PI / 6.0) * rain_cfg.rho_liq;
    let rxlbexr = 1.0 / (rain_cfg.rain_exp_x - rain_cfg.rain_b);
    let rxlbr = (rxar * rain_cfg.rain_c0 * 6.0).powf(-rxlbexr); // Gamma(1+3)/Gamma(1) = 6
    let zlbda = rxlbr * (4.0e-4 * rho).powf(rxlbexr);
    let zrefl = rain_cfg.rain_c0 * zlbda.powf(rain_cfg.rain_exp_x - 6.0) * 720.0; // Gamma(1+6)/Gamma(1) = 720
    let exp_mmh_rx = (rain_cfg.mmh_scale * rain_cfg.ze_scale_mm6 * zrefl).powf(rain_cfg.mmh_exp);
    assert!((mmh_rx[0] - exp_mmh_rx).abs() < 1.0e-11);

    let bad_rain_cfg = SimReflectivityConfig {
        rain_exp_x: 3.0,
        rain_b: 3.0,
        ..Default::default()
    };
    assert!(diagnose_simulated_reflectivity(
        &[285.0_f64],
        &[85_000.0_f64],
        Some(&[0.010_f64]),
        None,
        Some(&[4.0e-4_f64]),
        None,
        None,
        None,
        None,
        true,
        false,
        bad_rain_cfg,
    )
    .is_err());
}

#[test]
fn diagnose_surface_achmt_neutral_stable_unstable_and_f32_parity() {
    use crate::{diagnose_surface_achmt, AchmtOptions};

    // Three regimes: [0]=neutral, [1]=stable (cold surface), [2]=unstable (warm surface)
    let t_low = vec![288.0_f64, 288.0, 288.0];
    let q_low = vec![0.006_f64, 0.005, 0.006];
    let u_low = vec![6.0_f64, 4.0, 5.0];
    let v_low = vec![-3.0_f64, 2.0, 2.0];
    let ts = vec![288.195_f64, 282.0, 296.0];
    let qs = vec![0.006_f64, 0.004, 0.012];
    let z0m = vec![0.05_f64, 0.05, 0.05];
    let z0h = vec![0.005_f64, 0.005, 0.005];
    let z_low = vec![20.0_f64, 20.0, 20.0];

    let diag = diagnose_surface_achmt(
        &t_low,
        &q_low,
        &u_low,
        &v_low,
        &ts,
        &qs,
        &z0m,
        &z0h,
        Some(&z_low),
        None,
        AchmtOptions::default(),
    )
    .unwrap();

    for i in 0..3 {
        assert!(diag.t2m[i].is_finite());
        assert!(diag.q2m[i] >= 0.0);
        assert!((0.0..=1.0).contains(&diag.rh2m[i]));
        assert!((diag.wind_speed_10m[i] - diag.u10m[i].hypot(diag.v10m[i])).abs() < 1.0e-14);
        assert!(diag.wind_speed_10m[i] <= u_low[i].hypot(v_low[i]) + 1.0e-12);
    }
    // Stable: T2m between Ts (282) and T_low (288); Unstable: T2m between T_low (288) and Ts (296)
    assert!(diag.t2m[1] > ts[1] && diag.t2m[1] < t_low[1]);
    assert!(diag.t2m[2] > t_low[2] && diag.t2m[2] < ts[2]);
    // At z_u == z_low (10 m == 10 m), wind must recover (u_low, v_low) exactly!
    let diag_at_low = diagnose_surface_achmt(
        &t_low,
        &q_low,
        &u_low,
        &v_low,
        &ts,
        &qs,
        &z0m,
        &z0h,
        Some(&[10.0, 10.0, 10.0]),
        None,
        AchmtOptions::default(),
    )
    .unwrap();
    for i in 0..3 {
        assert!((diag_at_low.u10m[i] - u_low[i]).abs() < 1.0e-13);
        assert!((diag_at_low.v10m[i] - v_low[i]).abs() < 1.0e-13);
    }

    // f32 parity
    let to_f32 = |s: &[f64]| s.iter().map(|&v| v as f32).collect::<Vec<f32>>();
    let diag32 = diagnose_surface_achmt(
        &to_f32(&t_low),
        &to_f32(&q_low),
        &to_f32(&u_low),
        &to_f32(&v_low),
        &to_f32(&ts),
        &to_f32(&qs),
        &to_f32(&z0m),
        &to_f32(&z0h),
        Some(&to_f32(&z_low)),
        None,
        AchmtOptions::default(),
    )
    .unwrap();
    for i in 0..3 {
        assert!((diag.t2m[i] - f64::from(diag32.t2m[i])).abs() < 1.0e-4);
        assert!((diag.u10m[i] - f64::from(diag32.u10m[i])).abs() < 1.0e-5);
    }
}

#[test]
fn rotate_vector_and_tensor_orthogonality_inverse_and_fptensor_scaling() {
    use crate::{rotate_tensor_field, rotate_vector_field, scale_tensor_by_map_factor};

    let n = 64_usize;
    let angles: Vec<f64> = (0..n)
        .map(|i| -PI + 2.0 * PI * (i as f64) / (n as f64))
        .collect();
    let cos_a: Vec<f64> = angles.iter().map(|a| a.cos()).collect();
    let sin_a: Vec<f64> = angles.iter().map(|a| a.sin()).collect();

    let u: Vec<f64> = (0..n)
        .map(|i| 12.0 * ((i as f64) * 0.17).sin() - 3.5)
        .collect();
    let v: Vec<f64> = (0..n)
        .map(|i| -8.5 * ((i as f64) * 0.23).cos() + 4.2)
        .collect();

    // 1. Vector orthogonality + exact inverse < 1e-14
    let (ur, vr) = rotate_vector_field(&u, &v, &cos_a, &sin_a, false).unwrap();
    let (ub, vb) = rotate_vector_field(&ur, &vr, &cos_a, &sin_a, true).unwrap();
    for i in 0..n {
        let mag0 = u[i].hypot(v[i]);
        let mag1 = ur[i].hypot(vr[i]);
        assert!((mag0 - mag1).abs() < 1.0e-13);
        assert!((ub[i] - u[i]).abs() < 1.0e-14);
        assert!((vb[i] - v[i]).abs() < 1.0e-14);
    }

    // 2. Tensor invariants (trace, det, Frobenius norm), rank-1 outer product consistency, inverse < 1e-14
    let t11: Vec<f64> = (0..n).map(|i| u[i] * u[i] + 2.0).collect();
    let t12: Vec<f64> = (0..n).map(|i| u[i] * v[i] - 0.5).collect();
    let t22: Vec<f64> = (0..n).map(|i| v[i] * v[i] + 5.0).collect();

    let (r11, r12, r22) = rotate_tensor_field(&t11, &t12, &t22, &cos_a, &sin_a, false).unwrap();
    let (b11, b12, b22) = rotate_tensor_field(&r11, &r12, &r22, &cos_a, &sin_a, true).unwrap();
    for i in 0..n {
        let tr0 = t11[i] + t22[i];
        let tr1 = r11[i] + r22[i];
        let det0 = t11[i] * t22[i] - t12[i] * t12[i];
        let det1 = r11[i] * r22[i] - r12[i] * r12[i];
        assert!((tr0 - tr1).abs() < 1.0e-12);
        assert!((det0 - det1).abs() < 1.0e-10);
        assert!((b11[i] - t11[i]).abs() < 1.0e-13);
        assert!((b12[i] - t12[i]).abs() < 1.0e-13);
        assert!((b22[i] - t22[i]).abs() < 1.0e-13);
    }

    // Rank-1 outer product T = v v^T -> T' == v' (v')^T
    let o11: Vec<f64> = (0..n).map(|i| u[i] * u[i]).collect();
    let o12: Vec<f64> = (0..n).map(|i| u[i] * v[i]).collect();
    let o22: Vec<f64> = (0..n).map(|i| v[i] * v[i]).collect();
    let (ro11, ro12, ro22) = rotate_tensor_field(&o11, &o12, &o22, &cos_a, &sin_a, false).unwrap();
    for i in 0..n {
        assert!((ro11[i] - ur[i] * ur[i]).abs() < 1.0e-12);
        assert!((ro12[i] - ur[i] * vr[i]).abs() < 1.0e-12);
        assert!((ro22[i] - vr[i] * vr[i]).abs() < 1.0e-12);
    }

    // 3. FPTENSOR map-factor scaling & parity
    let gm = vec![1.25_f64; n];
    let (s1, p1) = scale_tensor_by_map_factor(&u, &gm, 1).unwrap();
    let (s2, p2) = scale_tensor_by_map_factor(&u, &gm, 2).unwrap();
    assert_eq!(p1, -1.0);
    assert_eq!(p2, 1.0);
    assert!((s1[0] - u[0] * 1.25).abs() < 1.0e-14);
    assert!((s2[0] - u[0] * 1.5625).abs() < 1.0e-14);
}

#[test]
fn cubic_qm_and_weno_exact_cubic_reproduction_and_zero_step_overshoot() {
    let _cache_guard = lock_global_cache_shared();
    use crate::{horizontal_regular_kernel_for_grid_with_polar_mode, PolarMode};

    let nlat = 20_usize;
    let nlon = 40_usize;
    let grid = SourceRowGrid::from_nloen(vec![nlon; nlat]).unwrap();
    let src_lats = nonuniform_desc_lats_rad(nlat);
    let src_lons = regular_lons_rad(nlon);

    // 1. Strictly monotone degree-3 bicubic polynomial in interior (away from 0/2pi seam)
    let p_cubic = |lat: f64, lon: f64| {
        let x = lon - 1.5;
        let y = lat + 0.5;
        280.0
            + 4.0 * x
            + 0.3 * x * x
            + 0.15 * x * x * x
            + 5.0 * y
            + 0.4 * y * y
            + 0.2 * y * y * y
            + 0.25 * x * y
            + 0.05 * x * x * y
    };
    let mut cubic_field = Vec::with_capacity(grid.npoints);
    for &lat in &src_lats {
        for &lon in &src_lons {
            cubic_field.push(p_cubic(lat, lon));
        }
    }

    // Interior target grid strictly inside the cubic polynomial support (rows 4..nlat-4, lons [1.2, 4.8])
    let t_lats_1d: Vec<f64> = (0..13)
        .map(|k| src_lats[nlat - 5] + (k as f64 / 12.0) * (src_lats[4] - src_lats[nlat - 5]))
        .collect();
    let t_lons_1d: Vec<f64> = (0..15).map(|k| 1.2 + (k as f64 / 14.0) * 3.6).collect();
    let (tlats, tlons) = meshgrid(&t_lats_1d, &t_lons_1d);

    // Unstructured copy (extra point appended) to verify separable vs unstructured bit-exact parity
    let mut tlats_u = tlats.clone();
    let mut tlons_u = tlons.clone();
    tlats_u.push(tlats[0]);
    tlons_u.push(tlons[0]);

    for method in [InterpolationMethod::CubicQm, InterpolationMethod::Weno] {
        let sep_plan = RegularHorizontalPlan::build_for_grid_with_polar_mode(
            grid.clone(),
            &src_lats,
            &tlats,
            &tlons,
            method,
            MonotonicMode::Off,
            PolarMode::Slextpol,
        )
        .unwrap();
        let unstruct_plan = RegularHorizontalPlan::build_for_grid_with_polar_mode(
            grid.clone(),
            &src_lats,
            &tlats_u,
            &tlons_u,
            method,
            MonotonicMode::Off,
            PolarMode::Slextpol,
        )
        .unwrap();
        assert!(sep_plan.is_separable());
        assert!(!unstruct_plan.is_separable());

        let out_sep = sep_plan.apply_single(&cubic_field).unwrap();
        let out_u = unstruct_plan.apply_single(&cubic_field).unwrap();
        let mut max_err = 0.0_f64;
        for (j, (&lat, &lon)) in tlats.iter().zip(&tlons).enumerate() {
            let err = (out_sep[j] - p_cubic(lat, lon)).abs();
            max_err = max_err.max(err);
            assert!(
                (out_sep[j] - out_u[j]).abs() < 1.0e-12,
                "{method:?} sep vs unstruct mismatch at j={j}: {} vs {}",
                out_sep[j],
                out_u[j]
            );
        }
        assert!(
            max_err < 1.0e-11,
            "{method:?} failed exact cubic reproduction: max_err={max_err}"
        );
    }

    // 2. Sharp 2D step front (0.0 -> 1.0): BOTH cubic_qm and weno must have strictly ZERO overshoot!
    let mut step_field = Vec::with_capacity(grid.npoints);
    for &lat in &src_lats {
        for &lon in &src_lons {
            step_field.push(if lat >= 0.0 && lon >= PI {
                1.0_f64
            } else {
                0.0_f64
            });
        }
    }
    let full_lats = synthetic_desc_lats_rad(32);
    let full_lons = regular_lons_rad(64);
    let (fl, flo) = meshgrid(&full_lats, &full_lons);

    for method in [InterpolationMethod::CubicQm, InterpolationMethod::Weno] {
        let out_f64 = horizontal_regular_kernel_for_grid_with_polar_mode(
            &step_field,
            grid.clone(),
            &src_lats,
            &fl,
            &flo,
            method,
            MonotonicMode::Off,
            PolarMode::Slextpol,
        )
        .unwrap();
        let min_v = out_f64.iter().copied().fold(f64::INFINITY, f64::min);
        let max_v = out_f64.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(
            min_v >= -1.0e-15 && max_v <= 1.0 + 1.0e-15,
            "{method:?} overshot step front: [{min_v}, {max_v}]"
        );

        // f32 parity on step front
        let step_f32: Vec<f32> = step_field.iter().map(|&v| v as f32).collect();
        let out_f32 = horizontal_regular_kernel_for_grid_with_polar_mode(
            &step_f32,
            grid.clone(),
            &src_lats,
            &fl,
            &flo,
            method,
            MonotonicMode::Off,
            PolarMode::Slextpol,
        )
        .unwrap();
        let max_diff = out_f64
            .iter()
            .zip(&out_f32)
            .map(|(&a, &b)| (a - f64::from(b)).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff < 1.0e-5,
            "{method:?} f32 parity mismatch: {max_diff}"
        );
    }
}

#[test]
fn slextpol_opt_in_smooth_polar_cap_and_legacy_backward_compat() {
    let _cache_guard = lock_global_cache_shared();
    use crate::{horizontal_regular_kernel_for_grid_with_polar_mode, PolarMode};

    let spec = GaussianGridSpec::octahedral(24).unwrap();
    let grid = SourceRowGrid::from(spec);
    let src_lats = nonuniform_desc_lats_rad(24);

    // Smooth dipole field f(lat, lon) = 280 + 10*sin(lat) + 5*cos(lat)*cos(lon)
    let f = |lat: f64, lon: f64| 280.0 + 10.0 * lat.sin() + 5.0 * lat.cos() * lon.cos();
    let mut vals = Vec::with_capacity(grid.npoints);
    for (r, &n) in grid.nloen.iter().enumerate() {
        let lat = src_lats[r];
        for c in 0..n {
            let lon = (c as f64) * (2.0 * PI / (n as f64));
            vals.push(f(lat, lon));
        }
    }

    // Target ring right at North Pole (+90 deg) and near-pole (+88 deg)
    let pole_lats = [
        90.0_f64.to_radians(),
        88.0_f64.to_radians(),
        (-88.0_f64).to_radians(),
        (-90.0_f64).to_radians(),
    ];
    let pole_lons = regular_lons_rad(16);
    let (tlats, tlons) = meshgrid(&pole_lats, &pole_lons);

    let out_slext = horizontal_regular_kernel_for_grid_with_polar_mode(
        &vals,
        grid.clone(),
        &src_lats,
        &tlats,
        &tlons,
        InterpolationMethod::Quadratic12,
        MonotonicMode::Off,
        PolarMode::Slextpol,
    )
    .unwrap();
    let out_legacy = horizontal_regular_kernel_for_grid_with_polar_mode(
        &vals,
        grid,
        &src_lats,
        &tlats,
        &tlons,
        InterpolationMethod::Quadratic12,
        MonotonicMode::Off,
        PolarMode::Legacy,
    )
    .unwrap();

    // At North Pole (+90 deg, true value 290.0), SLEXTPOL must be much more accurate than legacy nearest row!
    let err_slext_np = out_slext[..16]
        .iter()
        .map(|&v| (v - 290.0).abs())
        .fold(0.0_f64, f64::max);
    let err_legacy_np = out_legacy[..16]
        .iter()
        .map(|&v| (v - 290.0).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        err_slext_np < 0.05 && err_slext_np < err_legacy_np * 0.2,
        "SLEXTPOL North Pole error ({err_slext_np}) should be << legacy ({err_legacy_np})"
    );
}

#[test]
fn regional_projections_roundtrip_and_tangent_rotation_verification() {
    use crate::ProjectionSpec;
    use fullpos_core::constants::{DEG2RAD, RA};

    let specs = [
        (
            "lambert_nh",
            ProjectionSpec::LambertConformal {
                lat1_deg: 30.0,
                lat2_deg: 60.0,
                lat0_deg: 45.0,
                lon0_deg: 10.0,
                nx: 9,
                ny: 7,
                dx: 50_000.0,
                dy: 50_000.0,
                x0: -200_000.0,
                y0: -150_000.0,
                semi_major_axis: RA,
                semi_minor_axis: RA,
            },
        ),
        (
            "lambert_sh",
            ProjectionSpec::LambertConformal {
                lat1_deg: -30.0,
                lat2_deg: -55.0,
                lat0_deg: -42.0,
                lon0_deg: 140.0,
                nx: 7,
                ny: 7,
                dx: 50_000.0,
                dy: 50_000.0,
                x0: -150_000.0,
                y0: -150_000.0,
                semi_major_axis: RA,
                semi_minor_axis: RA,
            },
        ),
        (
            "mercator",
            ProjectionSpec::Mercator {
                lat_ts_deg: 15.0,
                lat0_deg: 10.0,
                lon0_deg: 115.0,
                nx: 9,
                ny: 7,
                dx: 40_000.0,
                dy: 40_000.0,
                x0: -160_000.0,
                y0: -120_000.0,
                semi_major_axis: RA,
                semi_minor_axis: RA,
            },
        ),
        (
            "polar_nh",
            ProjectionSpec::PolarStereographic {
                north_pole: true,
                lat_ts_deg: 60.0,
                lon0_deg: -15.0,
                nx: 9,
                ny: 9,
                dx: 60_000.0,
                dy: 60_000.0,
                x0: -240_000.0,
                y0: -240_000.0,
                semi_major_axis: RA,
                semi_minor_axis: RA,
            },
        ),
        (
            "polar_sh",
            ProjectionSpec::PolarStereographic {
                north_pole: false,
                lat_ts_deg: -70.0,
                lon0_deg: 30.0,
                nx: 7,
                ny: 7,
                dx: 60_000.0,
                dy: 60_000.0,
                x0: -180_000.0,
                y0: -180_000.0,
                semi_major_axis: RA,
                semi_minor_axis: RA,
            },
        ),
        (
            "rotated_ll",
            ProjectionSpec::RotatedLatLon {
                south_pole_lat_deg: -39.25,
                south_pole_lon_deg: 18.0,
                angle_of_rotation_deg: 5.0,
                rlat_start_deg: -6.0,
                rlon_start_deg: -8.0,
                dlat_deg: 2.0,
                dlon_deg: 2.0,
                nx: 9,
                ny: 7,
            },
        ),
    ];

    for (name, spec) in specs {
        let geom = spec.grid_latlon_and_rotation().unwrap();
        let (xs, ys) = spec.forward(&geom.lats_deg, &geom.lons_deg).unwrap();
        let (lats_rt, lons_rt) = spec.inverse(&xs, &ys).unwrap();

        for idx in 0..(geom.ny * geom.nx) {
            assert!(
                (lats_rt[idx] - geom.lats_deg[idx]).abs() < 1.0e-12,
                "{name} lat round-trip failed at {idx}: {} vs {}",
                lats_rt[idx],
                geom.lats_deg[idx]
            );
            let mut dlon = (lons_rt[idx] - geom.lons_deg[idx]).abs();
            if dlon > 180.0 {
                dlon = 360.0 - dlon;
            }
            if geom.lats_deg[idx].abs() < 89.9999 {
                assert!(
                    dlon < 1.0e-12,
                    "{name} lon round-trip failed at {idx}: {} vs {}",
                    lons_rt[idx],
                    geom.lons_deg[idx]
                );
            }
            // Rotation cosine orthogonality < 1e-14
            let norm_err = (geom.cos_alpha[idx].hypot(geom.sin_alpha[idx]) - 1.0).abs();
            assert!(norm_err < 1.0e-14, "{name} non-unit rotation at {idx}");
            assert!(geom.map_factor[idx] > 0.0 && geom.map_factor[idx].is_finite());

            // Finite-difference geometric verification of (cos_alpha, sin_alpha)
            // against local +x grid tangent vector on the sphere!
            if geom.lats_deg[idx].abs() < 89.0 {
                let eps = if name == "rotated_ll" { 1.0e-5 } else { 1.0 };
                let (lp, lop) = spec.inverse(&[xs[idx] + eps], &[ys[idx]]).unwrap();
                let (lm, lom) = spec.inverse(&[xs[idx] - eps], &[ys[idx]]).unwrap();
                let mut dl = (lop[0] - lom[0]) * DEG2RAD;
                if dl > PI {
                    dl -= 2.0 * PI;
                } else if dl < -PI {
                    dl += 2.0 * PI;
                }
                let dp = (lp[0] - lm[0]) * DEG2RAD;
                let east = dl * (geom.lats_deg[idx] * DEG2RAD).cos();
                let north = dp;
                let mag = east.hypot(north);
                let num_cos = east / mag;
                let num_sin = north / mag;
                assert!(
                    (num_cos - geom.cos_alpha[idx]).abs() < 1.0e-6
                        && (num_sin - geom.sin_alpha[idx]).abs() < 1.0e-6,
                    "{name} rotation tangent mismatch at {idx}: analytic=({}, {}), numeric=({num_cos}, {num_sin})",
                    geom.cos_alpha[idx],
                    geom.sin_alpha[idx]
                );
            }
        }
    }
}

#[test]
fn tiny_ring_padded_halo_and_weno_factored_uniform_parity() {
    use crate::suhow::{cubic_lagrange_uniform_weights, eval_weno_1d_uniform};

    // 1. Verify factored `eval_weno_1d_uniform` matches unfactored reference to <= 1e-15
    // across smooth, step, and oscillating 6-point stencils and 51 fractional positions.
    const REF_WENO_ZC: [[f64; 10]; 3] = [
        [
            61.0 / 45.0,
            331.0 / 30.0,
            331.0 / 30.0,
            61.0 / 45.0,
            -141.0 / 20.0,
            179.0 / 30.0,
            -293.0 / 180.0,
            -1259.0 / 60.0,
            179.0 / 30.0,
            -141.0 / 20.0,
        ],
        [
            61.0 / 45.0,
            248.0 / 15.0,
            721.0 / 30.0,
            407.0 / 90.0,
            -553.0 / 60.0,
            103.0 / 10.0,
            -683.0 / 180.0,
            -2309.0 / 60.0,
            439.0 / 30.0,
            -1193.0 / 60.0,
        ],
        [
            407.0 / 90.0,
            721.0 / 30.0,
            248.0 / 15.0,
            61.0 / 45.0,
            -1193.0 / 60.0,
            439.0 / 30.0,
            -683.0 / 180.0,
            -2309.0 / 60.0,
            103.0 / 10.0,
            -553.0 / 60.0,
        ],
    ];
    let ref_beta = |k: usize, y0: f64, y1: f64, y2: f64, y3: f64| -> f64 {
        let c = &REF_WENO_ZC[k];
        (c[0] * y3 * y3
            + c[1] * y2 * y2
            + c[2] * y1 * y1
            + c[3] * y0 * y0
            + c[4] * y3 * y2
            + c[5] * y3 * y1
            + c[6] * y3 * y0
            + c[7] * y2 * y1
            + c[8] * y2 * y0
            + c[9] * y1 * y0)
            .max(0.0)
    };
    let ref_weno_uniform = |u: [f64; 6], d: f64| -> f64 {
        let wc = cubic_lagrange_uniform_weights(d);
        let wl = cubic_lagrange_uniform_weights(d - 1.0);
        let wu = cubic_lagrange_uniform_weights(d + 1.0);
        let p0 = wc[0] * u[1] + wc[1] * u[2] + wc[2] * u[3] + wc[3] * u[4];
        let p1 = wl[0] * u[2] + wl[1] * u[3] + wl[2] * u[4] + wl[3] * u[5];
        let p2 = wu[0] * u[0] + wu[1] * u[1] + wu[2] * u[2] + wu[3] * u[3];
        let pcw = [
            0.10 * (2.0 + d) * (3.0 - d),
            0.05 * (2.0 + d) * (1.0 + d),
            0.05 * (2.0 - d) * (3.0 - d),
        ];
        let b0 = ref_beta(0, u[1], u[2], u[3], u[4]);
        let b1 = ref_beta(1, u[2], u[3], u[4], u[5]);
        let b2 = ref_beta(2, u[0], u[1], u[2], u[3]);
        let eps = 1.0e-6;
        let eps_max = 100.0 * f64::EPSILON;
        let d0 = ((b0 + eps) * (b0 + eps)).max(eps_max);
        let d1 = ((b1 + eps) * (b1 + eps)).max(eps_max);
        let d2 = ((b2 + eps) * (b2 + eps)).max(eps_max);
        let ww0 = pcw[0] / d0;
        let ww1 = pcw[1] / d1;
        let ww2 = pcw[2] / d2;
        let inv_s = 1.0 / (ww0 + ww1 + ww2);
        let val = (ww0 * inv_s) * (p0 - p2) + (ww1 * inv_s) * (p1 - p2) + p2;
        val.clamp(u[2].min(u[3]), u[2].max(u[3]))
    };

    let stencils: [[f64; 6]; 4] = [
        [285.1, 286.4, 287.9, 289.2, 290.1, 290.7],
        [0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
        [
            100_120.0, 100_050.0, 99_910.0, 99_880.0, 100_010.0, 100_250.0,
        ],
        [-3.2, 1.7, -0.4, 2.8, -1.9, 4.1],
    ];
    for u in stencils {
        for step in 0..=50 {
            let d = (step as f64) / 50.0;
            let got = eval_weno_1d_uniform(u, d);
            let want = ref_weno_uniform(u, d);
            let scale = want.abs().max(1.0);
            assert!(
                (got - want).abs() <= 1.0e-15 * scale,
                "eval_weno_1d_uniform drift at d={d}: got={got}, want={want}, err={}",
                (got - want).abs()
            );
        }
    }

    // 2. Tiny source rings (`nloen = 1, 2, 3, 4`) exercise modular halo slots in `fill_padded_ring`
    // and must match unstructured point evaluation across all 4 methods.
    let tiny_grid = SourceRowGrid::from_nloen(vec![1, 2, 3, 4, 4, 3, 2, 1]).unwrap();
    let src_lats = synthetic_desc_lats_rad(8);
    let field: Vec<f64> = (0..tiny_grid.npoints)
        .map(|i| 270.0 + 3.7 * (i as f64).sin() + 0.5 * (i as f64))
        .collect();
    let tgt_lats_1d = synthetic_desc_lats_rad(10);
    let tgt_lons_1d = regular_lons_rad(16);
    let (tlats, tlons) = meshgrid(&tgt_lats_1d, &tgt_lons_1d);
    let mut tlats_u = tlats.clone();
    let mut tlons_u = tlons.clone();
    tlats_u.push(tlats[0]);
    tlons_u.push(tlons[0]);

    for (method, mono, pmode) in [
        (
            InterpolationMethod::Bilinear,
            MonotonicMode::Off,
            PolarMode::Slextpol,
        ),
        (
            InterpolationMethod::Quadratic12,
            MonotonicMode::Off,
            PolarMode::Slextpol,
        ),
        (
            InterpolationMethod::Quadratic12,
            MonotonicMode::Clamp4Point,
            PolarMode::Slextpol,
        ),
        (
            InterpolationMethod::CubicQm,
            MonotonicMode::Off,
            PolarMode::Slextpol,
        ),
        (
            InterpolationMethod::Weno,
            MonotonicMode::Off,
            PolarMode::Slextpol,
        ),
    ] {
        let sep = RegularHorizontalPlan::build_for_grid_with_polar_mode(
            tiny_grid.clone(),
            &src_lats,
            &tlats,
            &tlons,
            method,
            mono,
            pmode,
        )
        .unwrap();
        let uns = RegularHorizontalPlan::build_for_grid_with_polar_mode(
            tiny_grid.clone(),
            &src_lats,
            &tlats_u,
            &tlons_u,
            method,
            mono,
            pmode,
        )
        .unwrap();
        assert!(sep.is_separable());
        assert!(!uns.is_separable());
        let out_s = sep.apply_single(&field).unwrap();
        let out_u = uns.apply_single(&field).unwrap();
        for i in 0..out_s.len() {
            let scale = out_u[i].abs().max(1.0);
            assert!(
                (out_s[i] - out_u[i]).abs() <= 1.0e-13 * scale,
                "tiny-ring mismatch ({method:?}/{mono:?}) at {i}: sep={} vs uns={}",
                out_s[i],
                out_u[i]
            );
        }
    }
}

#[test]
fn rolling_cache_separable_vs_unstructured_parity_f64_f32_parallel_and_polar() {
    // Reduced octahedral O32 source grid (64 rings, varying nloen 20..144) exercises
    // periodic ring padding, deduplicated ring tables, SLEXTPOL across-pole virtual rows,
    // and Legacy PolarNearest rows without disturbing the rolling cache.
    let spec = GaussianGridSpec::octahedral(32).unwrap();
    let grid = SourceRowGrid::from(spec);
    let src_lats = nonuniform_desc_lats_rad(32);

    // Build 8 distinct smooth + sharp-gradient fields (both f64 and f32)
    let nfields = 8_usize;
    let mut fields_f64 = Vec::with_capacity(nfields * grid.npoints);
    let mut fields_f32 = Vec::with_capacity(nfields * grid.npoints);
    for f in 0..nfields {
        let phase = 0.37 * (f as f64);
        let freq = 1.0 + 0.5 * (f as f64);
        for (r, &n) in grid.nloen.iter().enumerate() {
            let lat = src_lats[r];
            for c in 0..n {
                let lon = (c as f64) * (2.0 * PI / (n as f64));
                let mut val = 280.0
                    + 18.0 * lat.cos() * (freq * lon + phase).cos()
                    + 7.5 * (2.0 * lat + phase).sin()
                    + 2.3 * (3.0 * lon - lat).sin();
                // Sharp front in odd fields to trigger CubicQm/Quad12/Weno limiters
                if f % 2 == 1 && lat > 0.25 && lon > 1.0 && lon < 3.5 {
                    val += 12.0;
                }
                fields_f64.push(val);
                fields_f32.push(val as f32);
            }
        }
    }
    let single_f64 = &fields_f64[..grid.npoints];
    let single_f32 = &fields_f32[..grid.npoints];

    // Target grid 1: Large descending polar-to-polar grid (100 x 180 = 18,000 >= PAR_WORK_THRESHOLD,
    // 100 > SEPARABLE_STRIP_ROWS = 16 with uneven remainder 100 % 16 = 4) -> exercises row-strip
    // parallel execution for nfields=1 AND field-parallel sequential rolling cache for nfields=8!
    let desc_polar_lats: Vec<f64> = (0..100)
        .map(|i| ((89.7 - (i as f64) * (179.4 / 99.0)) * PI) / 180.0)
        .collect();
    let desc_lons = regular_lons_rad(180);

    // Target grid 2: Reversed (ascending south-to-north) polar-to-polar grid (40 x 64)
    let asc_polar_lats: Vec<f64> = (0..40)
        .map(|i| ((-89.6 + (i as f64) * (179.2 / 39.0)) * PI) / 180.0)
        .collect();
    let asc_lons = regular_lons_rad(64);

    // Target grid 3: Single-strip wide grid (8 x 2048 = 16,384 == PAR_WORK_THRESHOLD, n_tlat <= 16)
    let single_strip_lats: Vec<f64> = (0..8)
        .map(|i| ((89.5 - (i as f64) * (179.0 / 7.0)) * PI) / 180.0)
        .collect();
    let single_strip_lons = regular_lons_rad(2048);

    let target_cases: [(&str, &[f64], &[f64], bool); 3] = [
        (
            "desc_polar_100x180_par_strips",
            &desc_polar_lats,
            &desc_lons,
            true,
        ),
        ("asc_reversed_polar_40x64", &asc_polar_lats, &asc_lons, true),
        (
            "single_strip_wide_8x2048",
            &single_strip_lats,
            &single_strip_lons,
            false,
        ),
    ];

    let methods = [
        (
            InterpolationMethod::Bilinear,
            MonotonicMode::Off,
            PolarMode::Legacy,
        ),
        (
            InterpolationMethod::Bilinear,
            MonotonicMode::Off,
            PolarMode::Slextpol,
        ),
        (
            InterpolationMethod::Quadratic12,
            MonotonicMode::Off,
            PolarMode::Legacy,
        ),
        (
            InterpolationMethod::Quadratic12,
            MonotonicMode::Clamp4Point,
            PolarMode::Legacy,
        ),
        (
            InterpolationMethod::Quadratic12,
            MonotonicMode::Clamp4Point,
            PolarMode::Slextpol,
        ),
        (
            InterpolationMethod::CubicQm,
            MonotonicMode::Off,
            PolarMode::Slextpol,
        ),
        (
            InterpolationMethod::Weno,
            MonotonicMode::Off,
            PolarMode::Slextpol,
        ),
    ];

    for (case_name, t_lats_1d, t_lons_1d, test_batch) in target_cases {
        let (tlats, tlons) = meshgrid(t_lats_1d, t_lons_1d);
        let n_tgt = tlats.len();
        let mut tlats_u = tlats.clone();
        let mut tlons_u = tlons.clone();
        tlats_u.push(tlats[0]);
        tlons_u.push(tlons[0]);

        for &(method, mono, pmode) in &methods {
            let plan_sep = RegularHorizontalPlan::build_for_grid_with_polar_mode(
                grid.clone(),
                &src_lats,
                &tlats,
                &tlons,
                method,
                mono,
                pmode,
            )
            .unwrap();
            let plan_uns = RegularHorizontalPlan::build_for_grid_with_polar_mode(
                grid.clone(),
                &src_lats,
                &tlats_u,
                &tlons_u,
                method,
                mono,
                pmode,
            )
            .unwrap();
            assert!(plan_sep.is_separable(), "{case_name} must be separable");
            assert!(
                !plan_uns.is_separable(),
                "{case_name} ref must be unstructured"
            );

            // 1. nfields = 1 (f64, exercises row-strip parallel when n_targets >= PAR_WORK_THRESHOLD)
            let sep_1_f64 = plan_sep.apply_single(single_f64).unwrap();
            let uns_1_f64 = plan_uns.apply_single(single_f64).unwrap();
            for i in 0..n_tgt {
                if pmode == PolarMode::Legacy
                    && !matches!(
                        method,
                        InterpolationMethod::CubicQm | InterpolationMethod::Weno
                    )
                    && !is_regular_stencil_safe_lat(tlats[i], &src_lats)
                {
                    assert_eq!(
                        sep_1_f64[i], uns_1_f64[i],
                        "{case_name} {method:?}/{mono:?} PolarNearest f64 not bit-exact at {i}"
                    );
                } else {
                    let scale = uns_1_f64[i].abs().max(1.0);
                    assert!(
                        (sep_1_f64[i] - uns_1_f64[i]).abs() <= 1.0e-13 * scale,
                        "{case_name} {method:?}/{mono:?}/{pmode:?} nfields=1 f64 mismatch at {i}: sep={} vs uns={}",
                        sep_1_f64[i],
                        uns_1_f64[i]
                    );
                }
            }

            // 2. nfields = 1 (f32 -> exact f32 parity)
            let sep_1_f32 = plan_sep.apply_single(single_f32).unwrap();
            let uns_1_f32 = plan_uns.apply_single(single_f32).unwrap();
            assert_eq!(
                sep_1_f32.as_slice(),
                &uns_1_f32[..n_tgt],
                "{case_name} {method:?}/{mono:?}/{pmode:?} nfields=1 f32 parity failed"
            );

            // 3. nfields = 8 batch (f64 <= 1e-13, f32 exact)
            if test_batch {
                let sep_8_f64 = plan_sep
                    .apply_batch_field_major(&fields_f64, nfields)
                    .unwrap();
                let uns_8_f64 = plan_uns
                    .apply_batch_field_major(&fields_f64, nfields)
                    .unwrap();
                let sep_8_f32 = plan_sep
                    .apply_batch_field_major(&fields_f32, nfields)
                    .unwrap();
                let uns_8_f32 = plan_uns
                    .apply_batch_field_major(&fields_f32, nfields)
                    .unwrap();

                for f in 0..nfields {
                    let s_f64 = &sep_8_f64[f * n_tgt..(f + 1) * n_tgt];
                    let u_f64 = &uns_8_f64[f * (n_tgt + 1)..f * (n_tgt + 1) + n_tgt];
                    for i in 0..n_tgt {
                        let scale = u_f64[i].abs().max(1.0);
                        assert!(
                            (s_f64[i] - u_f64[i]).abs() <= 1.0e-13 * scale,
                            "{case_name} {method:?}/{mono:?}/{pmode:?} nfields=8 f={f} f64 mismatch at {i}: sep={} vs uns={}",
                            s_f64[i],
                            u_f64[i]
                        );
                    }
                    let s_f32 = &sep_8_f32[f * n_tgt..(f + 1) * n_tgt];
                    let u_f32 = &uns_8_f32[f * (n_tgt + 1)..f * (n_tgt + 1) + n_tgt];
                    assert_eq!(
                        s_f32, u_f32,
                        "{case_name} {method:?}/{mono:?}/{pmode:?} nfields=8 f={f} f32 parity failed"
                    );
                }
            }
        }
    }
}

#[test]
fn fpmodprec_exact_sign_zero_and_reduced_grid_neighbors() {
    // 1. Regular 6 x 8 grid testing strict `Z0` (> 0 vs == 0.0 vs -0.0 vs < 0),
    // periodic west/east wraparound (c=0, c=7), and polar row clamping (r=0, r=5).
    let reg_grid = SourceRowGrid::from_nloen(vec![8; 6]).unwrap();
    let mut precip = vec![0.0_f64; reg_grid.npoints];
    precip[7] = 5.0; // row 0 east edge wraps into (0, 0)
    precip[2 * 8 + 3] = 12.5; // interior wet cell
    precip[2 * 8 + 4] = -0.0; // negative zero -> treated as dry (Z0 = 0.0)
    precip[3 * 8 + 3] = -0.25; // negative value -> treated as dry (Z0 = 0.0)
    precip[5 * 8] = 3.0; // south pole row west edge wraps into (5, 7)

    let out_reg = modify_precipitation_field(&precip, &reg_grid).unwrap();
    // Positive values preserved bit-for-bit
    assert_eq!(out_reg[7], 5.0);
    assert_eq!(out_reg[2 * 8 + 3], 12.5);
    assert_eq!(out_reg[5 * 8], 3.0);
    // Dry cells adjacent to wet cells get -max(N, S, W, E)
    assert_eq!(out_reg[0], -5.0); // west neighbor (0, 7) = 5.0
    assert_eq!(out_reg[2 * 8 + 4], -12.5); // -0.0 treated as dry, west neighbor = 12.5
    assert_eq!(out_reg[3 * 8 + 3], -12.5); // negative treated as dry, north neighbor = 12.5
    assert_eq!(out_reg[8 + 3], -12.5); // south neighbor = 12.5
    assert_eq!(out_reg[2 * 8 + 2], -12.5); // east neighbor = 12.5
    assert_eq!(out_reg[5 * 8 + 7], -3.0); // east neighbor wraps to (5, 0) = 3.0
                                          // Dry cell surrounded solely by dry cells stays +0.0 (not negative!)
    assert_eq!(out_reg[4 * 8 + 5], 0.0);
    assert!(out_reg[4 * 8 + 5].is_sign_positive());

    // 2. Reduced octahedral O8 grid (16 rings, varying nloen 20..48): compare directly
    // against verbatim CY49R1 `fpmodprec.F90:169-199,276-289` reference loop!
    let oct_grid = SourceRowGrid::from(GaussianGridSpec::octahedral(8).unwrap());
    let mut oct_p = vec![0.0_f64; oct_grid.npoints];
    for r in 0..oct_grid.nlat {
        let off = oct_grid.row_offsets[r];
        let n = oct_grid.nloen[r];
        for c in 0..n {
            if (r + c) % 3 == 0 {
                oct_p[off + c] = 0.5 + 0.1 * ((r * 7 + c) % 19) as f64;
            }
        }
    }

    // Verbatim Fortran reference
    let mut expected = vec![0.0_f64; oct_grid.npoints];
    for r in 0..oct_grid.nlat {
        let r0 = r.saturating_sub(1);
        let r2 = (r + 1).min(oct_grid.nlat - 1);
        let n0 = oct_grid.nloen[r0];
        let n1 = oct_grid.nloen[r];
        let n2 = oct_grid.nloen[r2];
        let o0 = oct_grid.row_offsets[r0];
        let o1 = oct_grid.row_offsets[r];
        let o2 = oct_grid.row_offsets[r2];
        for c in 0..n1 {
            let zval0 = oct_p[o1 + c];
            let zvalw = oct_p[o1 + (c + n1 - 1) % n1];
            let zvale = oct_p[o1 + (c + 1) % n1];
            let zvaln = if n0 == n1 {
                oct_p[o0 + c]
            } else {
                let zlon = (c as f64) * (n0 as f64 / n1 as f64) + 1.0;
                let ilo = zlon as usize;
                let zw = 1.0 - (zlon - ilo as f64);
                let iw = (ilo - 1) % n0;
                let ie = (iw + 1) % n0;
                (1.0 - zw) * oct_p[o0 + ie] + zw * oct_p[o0 + iw]
            };
            let zvals = if n2 == n1 {
                oct_p[o2 + c]
            } else {
                let zlon = (c as f64) * (n2 as f64 / n1 as f64) + 1.0;
                let ilo = zlon as usize;
                let zw = 1.0 - (zlon - ilo as f64);
                let iw = (ilo - 1) % n2;
                let ie = (iw + 1) % n2;
                (1.0 - zw) * oct_p[o2 + ie] + zw * oct_p[o2 + iw]
            };
            let zvalx = zvaln.max(zvals).max(zvalw).max(zvale);
            expected[o1 + c] = if zval0 > 0.0 { zval0 } else { 0.0 - zvalx };
        }
    }

    let got_oct = modify_precipitation_field(&oct_p, &oct_grid).unwrap();
    assert_eq!(got_oct, expected, "O8 FPMODPREC must match CY49R1 verbatim");

    // Batch f32 & f64 parity
    let batch_f64: Vec<f64> = (0..4).flat_map(|_| oct_p.iter().copied()).collect();
    let got_batch_f64 = modify_precipitation_field_batch(&batch_f64, &oct_grid, 4).unwrap();
    for f in 0..4 {
        assert_eq!(
            &got_batch_f64[f * oct_grid.npoints..(f + 1) * oct_grid.npoints],
            expected.as_slice()
        );
    }
    let oct_p_f32: Vec<f32> = oct_p.iter().map(|&v| v as f32).collect();
    let got_f32 = modify_precipitation_field(&oct_p_f32, &oct_grid).unwrap();
    for i in 0..oct_grid.npoints {
        assert!(
            (f64::from(got_f32[i]) - expected[i]).abs() <= 1.0e-6,
            "O8 FPMODPREC f32 drift at {i}: {} vs {}",
            got_f32[i],
            expected[i]
        );
    }
}

#[test]
fn conservative_separable_rings_conservation_constant_and_mask_nan() {
    let _cache_guard = lock_global_cache_shared();
    let four_pi = 4.0 * PI;

    // Source: N32 reduced octahedral-style Gaussian (64 rings)
    let spec_n32 = GaussianGridSpec::octahedral(32).unwrap();
    let src_lats = nonuniform_desc_lats_rad(32);
    let g_n32 = ConservativeGrid::GaussianRings {
        lats_rad: src_lats.clone(),
        nloen: spec_n32.nloen.clone(),
        lon0_rad: 0.0,
        lat_bounds_rad: None,
    };

    // Target 1: Global regular lat-lon 36 x 72 (descending lats, [0, 360) lons)
    let ll_lats_desc: Vec<f64> = (0..36)
        .map(|i| (87.5 - 5.0 * (i as f64)).to_radians())
        .collect();
    let ll_lons_0_360: Vec<f64> = (0..72).map(|i| (5.0 * (i as f64)).to_radians()).collect();
    let g_ll_desc = ConservativeGrid::RegularLatLon {
        lats_rad: ll_lats_desc.clone(),
        lons_rad: ll_lons_0_360.clone(),
        lat_bounds_rad: None,
        lon_bounds_rad: None,
    };

    // Target 2: Ascending lats + [-180, 180) lons + pole-inclusive 37 x 72
    let ll_lats_asc: Vec<f64> = ll_lats_desc.iter().rev().copied().collect();
    let ll_lons_m180: Vec<f64> = (0..72)
        .map(|i| (-180.0 + 5.0 * (i as f64)).to_radians())
        .collect();
    let g_ll_asc = ConservativeGrid::RegularLatLon {
        lats_rad: ll_lats_asc,
        lons_rad: ll_lons_0_360.clone(),
        lat_bounds_rad: None,
        lon_bounds_rad: None,
    };
    let g_ll_m180 = ConservativeGrid::RegularLatLon {
        lats_rad: ll_lats_desc.clone(),
        lons_rad: ll_lons_m180,
        lat_bounds_rad: None,
        lon_bounds_rad: None,
    };
    let ll_pole_lats: Vec<f64> = (0..37)
        .map(|i| (90.0 - 5.0 * (i as f64)).to_radians())
        .collect();
    let g_ll_pole = ConservativeGrid::RegularLatLon {
        lats_rad: ll_pole_lats,
        lons_rad: ll_lons_0_360.clone(),
        lat_bounds_rad: None,
        lon_bounds_rad: None,
    };

    // 1. Area sum = 4*pi exact on all global grids
    for (name, g) in [
        ("N32", &g_n32),
        ("LL_desc", &g_ll_desc),
        ("LL_asc", &g_ll_asc),
        ("LL_m180", &g_ll_m180),
        ("LL_pole", &g_ll_pole),
    ] {
        let areas = grid_cell_areas(g).unwrap();
        let sum_a: f64 = areas.iter().sum();
        assert!(
            (sum_a - four_pi).abs() < 1.0e-13 * four_pi,
            "{name} area sum = {sum_a} != 4pi (err={:.3e})",
            (sum_a - four_pi).abs()
        );
        assert!(areas.iter().all(|&a| a > 0.0));
    }

    // Build smooth + sharp discontinuous field on N32
    let mut field_n32 = Vec::with_capacity(spec_n32.npoints);
    for (r, &n) in spec_n32.nloen.iter().enumerate() {
        let lat = src_lats[r];
        for c in 0..n {
            let lon = (c as f64) * (2.0 * PI / (n as f64));
            let mut v = 285.0 + 15.0 * lat.cos() * lon.cos() + 5.0 * (2.0 * lat).sin();
            if lat > 0.1 && (1.0..2.5).contains(&lon) {
                v += 30.0;
            }
            field_n32.push(v);
        }
    }
    let a_n32 = grid_cell_areas(&g_n32).unwrap();
    let int_n32: f64 = field_n32.iter().zip(&a_n32).map(|(v, a)| v * a).sum();

    // 2. N32 -> LL_desc, LL_asc, LL_m180, LL_pole, and LL_desc -> N32
    for (name, tgt) in [
        ("N32->LL_desc", &g_ll_desc),
        ("N32->LL_asc", &g_ll_asc),
        ("N32->LL_m180", &g_ll_m180),
        ("N32->LL_pole", &g_ll_pole),
    ] {
        let plan = ConservativePlan::build(&g_n32, tgt).unwrap();
        assert_eq!(plan.engine_name(), "separable_rings");

        // Global integral conservation < 1e-13
        let out = plan.apply_single(&field_n32, None).unwrap();
        let a_tgt = grid_cell_areas(tgt).unwrap();
        let int_tgt: f64 = out.iter().zip(&a_tgt).map(|(v, a)| v * a).sum();
        let rel_err = (int_tgt - int_n32).abs() / int_n32.abs();
        assert!(
            rel_err < 1.0e-13,
            "{name} global integral conservation failed: rel_err={rel_err:.3e}"
        );

        // Constant preservation < 1e-14 relative
        let c_in = vec![42.75_f64; spec_n32.npoints];
        let c_out = plan.apply_single(&c_in, None).unwrap();
        for (i, &v) in c_out.iter().enumerate() {
            assert!(
                (v - 42.75).abs() < 1.0e-14 * 42.75,
                "{name} constant mismatch at {i}: {v}"
            );
        }
    }

    // Reverse direction LL_desc -> N32
    let ll_out = apply_conservative_single(&field_n32, &g_n32, &g_ll_desc, None).unwrap();
    let back_n32 = apply_conservative_single(&ll_out, &g_ll_desc, &g_n32, None).unwrap();
    let int_back: f64 = back_n32.iter().zip(&a_n32).map(|(v, a)| v * a).sum();
    assert!((int_back - int_n32).abs() / int_n32.abs() < 1.0e-13);

    // Ascending target matches reversed descending target bit-for-bit
    let out_desc = apply_conservative_single(&field_n32, &g_n32, &g_ll_desc, None).unwrap();
    let out_asc = apply_conservative_single(&field_n32, &g_n32, &g_ll_asc, None).unwrap();
    for r in 0..36 {
        assert_eq!(
            &out_desc[r * 72..(r + 1) * 72],
            &out_asc[(35 - r) * 72..(36 - r) * 72]
        );
    }

    // 3. NaN & src_mask weight renormalization + f32 batch parity
    let mut mask = vec![true; spec_n32.npoints];
    let mut field_nan = vec![77.25_f64; spec_n32.npoints];
    // Mask entire southern hemisphere -> southern target cells become NaN, northern stay 77.25!
    for r in (spec_n32.nlat / 2)..spec_n32.nlat {
        let off = spec_n32.row_offsets[r];
        let n = spec_n32.nloen[r];
        for c in 0..n {
            mask[off + c] = false;
            field_nan[off + c] = f64::NAN;
        }
    }
    let out_mask = apply_conservative_single(
        &vec![77.25_f64; spec_n32.npoints],
        &g_n32,
        &g_ll_desc,
        Some(&mask),
    )
    .unwrap();
    let out_nan = apply_conservative_single(&field_nan, &g_n32, &g_ll_desc, None).unwrap();
    for r in 0..18 {
        for c in 0..72 {
            let idx = r * 72 + c;
            assert!((out_mask[idx] - 77.25).abs() < 1.0e-14 * 77.25);
            assert!((out_nan[idx] - 77.25).abs() < 1.0e-14 * 77.25);
        }
    }
    for r in 18..36 {
        for c in 0..72 {
            let idx = r * 72 + c;
            assert!(
                out_mask[idx].is_nan(),
                "expected NaN in fully masked SH at {idx}"
            );
            assert!(out_nan[idx].is_nan(), "expected NaN in NaN SH at {idx}");
        }
    }

    // Batch native f32 vs f64 parity
    let batch_f32: Vec<f32> = (0..4)
        .flat_map(|_| field_n32.iter().map(|&v| v as f32))
        .collect();
    let out_b_f32 = apply_conservative_batch(&batch_f32, 4, &g_n32, &g_ll_desc, None).unwrap();
    for f in 0..4 {
        let slice = &out_b_f32[f * out_desc.len()..(f + 1) * out_desc.len()];
        for i in 0..out_desc.len() {
            assert!(
                (f64::from(slice[i]) - out_desc[i]).abs() <= 2.0e-4,
                "f32 conservative mismatch at f={f}, i={i}: {} vs {}",
                slice[i],
                out_desc[i]
            );
        }
    }

    // 4. Regional partial-domain LL -> LL with MIR-351 tolerance check
    let reg_src = ConservativeGrid::RegularLatLon {
        lats_rad: (0..10)
            .map(|i| (50.0 - 2.0 * i as f64).to_radians())
            .collect(),
        lons_rad: (0..12)
            .map(|i| (-10.0 + 2.0 * i as f64).to_radians())
            .collect(),
        lat_bounds_rad: None,
        lon_bounds_rad: None,
    };
    let reg_tgt = ConservativeGrid::RegularLatLon {
        lats_rad: (0..8)
            .map(|i| (52.0 - 3.0 * i as f64).to_radians() - 0.5 * MIR_351_TOL_RAD)
            .collect(),
        lons_rad: (0..10)
            .map(|i| (-12.0 + 3.0 * i as f64).to_radians())
            .collect(),
        lat_bounds_rad: None,
        lon_bounds_rad: None,
    };
    let c_reg = apply_conservative_single(&vec![9.5_f64; 120], &reg_src, &reg_tgt, None).unwrap();
    let mut n_finite = 0_usize;
    for &v in &c_reg {
        if v.is_finite() {
            assert!((v - 9.5).abs() < 1.0e-14);
            n_finite += 1;
        }
    }
    assert!(n_finite > 0 && n_finite < c_reg.len());
}

#[test]
fn conservative_healpix_quadtree_exact_average_and_injection() {
    let _cache_guard = lock_global_cache_shared();
    let h16_r = HealpixGridSpec::new(16, HealpixOrder::Ring).unwrap();
    let h16_n = HealpixGridSpec::new(16, HealpixOrder::Nested).unwrap();
    let h8_r = HealpixGridSpec::new(8, HealpixOrder::Ring).unwrap();
    let h8_n = HealpixGridSpec::new(8, HealpixOrder::Nested).unwrap();

    // Synthetic nested-indexed field on HN16 and equivalent ring-indexed field on H16
    let field_hn16: Vec<f64> = (0..h16_n.npoints)
        .map(|i| 100.0 + 0.05 * (i as f64) + 12.0 * ((i as f64) * 0.13).sin())
        .collect();
    let mut field_h16 = vec![0.0_f64; h16_r.npoints];
    for n in 0..h16_n.npoints {
        field_h16[h16_r.nest_to_ring(n)] = field_hn16[n];
    }

    // 1. Coarsening H16 -> H8 & HN16 -> HN8 & H16 -> HN8 & HN16 -> H8 (all quadtree!)
    let plan_nn = ConservativePlan::build(
        &ConservativeGrid::Healpix(h16_n),
        &ConservativeGrid::Healpix(h8_n),
    )
    .unwrap();
    assert_eq!(plan_nn.engine_name(), "healpix_quadtree");
    let coarse_nn = plan_nn.apply_single(&field_hn16, None).unwrap();
    for p in 0..h8_n.npoints {
        let want = 0.25
            * (field_hn16[4 * p]
                + field_hn16[4 * p + 1]
                + field_hn16[4 * p + 2]
                + field_hn16[4 * p + 3]);
        assert!((coarse_nn[p] - want).abs() < 1.0e-13);
    }

    let coarse_rr = apply_conservative_single(
        &field_h16,
        &ConservativeGrid::Healpix(h16_r),
        &ConservativeGrid::Healpix(h8_r),
        None,
    )
    .unwrap();
    for (p_nest, &val_nn) in coarse_nn.iter().enumerate() {
        let p_ring = h8_r.nest_to_ring(p_nest);
        assert!(
            (coarse_rr[p_ring] - val_nn).abs() < 1.0e-14,
            "H16->H8 ring vs nested mismatch at p_nest={p_nest}"
        );
    }

    // Exact global integral conservation on coarsening
    let int_h16: f64 = field_h16.iter().sum::<f64>() * h16_r.pixel_area_sr();
    let int_h8: f64 = coarse_rr.iter().sum::<f64>() * h8_r.pixel_area_sr();
    assert!((int_h8 - int_h16).abs() / int_h16.abs() < 1.0e-14);

    // Mask & NaN exact child mean: mask 2 children of parent 0, all 4 children of parent 1
    let mut mask = vec![true; h16_n.npoints];
    mask[0] = false;
    mask[2] = false;
    mask[4..8].fill(false);
    let coarse_masked = plan_nn.apply_single(&field_hn16, Some(&mask)).unwrap();
    let want_p0 = 0.5 * (field_hn16[1] + field_hn16[3]);
    assert!((coarse_masked[0] - want_p0).abs() < 1.0e-14);
    assert!(coarse_masked[1].is_nan());

    // 2. Refinement H8 -> H16 (bit-exact injection + exact integral conservation!)
    let plan_ref = ConservativePlan::build(
        &ConservativeGrid::Healpix(h8_n),
        &ConservativeGrid::Healpix(h16_n),
    )
    .unwrap();
    assert_eq!(plan_ref.engine_name(), "healpix_quadtree");
    let refined = plan_ref.apply_single(&coarse_nn, None).unwrap();
    for p in 0..h8_n.npoints {
        for c in 0..4 {
            assert_eq!(refined[4 * p + c], coarse_nn[p]);
        }
    }
    let int_ref: f64 = refined.iter().sum::<f64>() * h16_n.pixel_area_sr();
    assert!((int_ref - int_h8).abs() / int_h8.abs() < 1.0e-14);

    // 3. Same-nside H8 <-> HN8
    let reordered = apply_conservative_single(
        &coarse_rr,
        &ConservativeGrid::Healpix(h8_r),
        &ConservativeGrid::Healpix(h8_n),
        None,
    )
    .unwrap();
    assert_eq!(reordered, coarse_nn);

    // 4. Non-power-of-2 H6 <-> H10 falls back cleanly to SparseCsr with exact conservation!
    let h6 = HealpixGridSpec::new(6, HealpixOrder::Ring).unwrap();
    let h10 = HealpixGridSpec::new(10, HealpixOrder::Ring).unwrap();
    let plan_6_10 = ConservativePlan::build(
        &ConservativeGrid::Healpix(h6),
        &ConservativeGrid::Healpix(h10),
    )
    .unwrap();
    assert_eq!(plan_6_10.engine_name(), "sparse_csr");
    let f_h6: Vec<f64> = (0..h6.npoints)
        .map(|i| {
            let (lat, lon) = h6.pix2ang(i).unwrap();
            250.0 + 20.0 * lat.cos() * lon.cos() + 8.0 * (2.0 * lat).sin()
        })
        .collect();
    let f_h10 = plan_6_10.apply_single(&f_h6, None).unwrap();
    let int6 = f_h6.iter().sum::<f64>() * h6.pixel_area_sr();
    let int10 = f_h10.iter().sum::<f64>() * h10.pixel_area_sr();
    assert!(
        (int10 - int6).abs() / int6.abs() < 1.0e-13,
        "H6->H10 conservation failed: {} vs {}",
        int10,
        int6
    );
    let c_h10 = plan_6_10
        .apply_single(&vec![13.25_f64; h6.npoints], None)
        .unwrap();
    for (i, &v) in c_h10.iter().enumerate() {
        assert!(
            (v - 13.25).abs() < 1.0e-14,
            "H6->H10 constant failed at {i}: {v}"
        );
    }
}

#[test]
fn conservative_healpix_latlon_and_gaussian_conservation_and_mask() {
    let _cache_guard = lock_global_cache_shared();
    let spec_n32 = GaussianGridSpec::octahedral(32).unwrap();
    let src_lats = nonuniform_desc_lats_rad(32);
    let g_n32 = ConservativeGrid::GaussianRings {
        lats_rad: src_lats.clone(),
        nloen: spec_n32.nloen.clone(),
        lon0_rad: 0.0,
        lat_bounds_rad: None,
    };
    let g_ll = ConservativeGrid::RegularLatLon {
        lats_rad: (0..32)
            .map(|i| (87.1875 - 5.625 * (i as f64)).to_radians())
            .collect(),
        lons_rad: (0..64).map(|i| (5.625 * (i as f64)).to_radians()).collect(),
        lat_bounds_rad: None,
        lon_bounds_rad: None,
    };
    let h16_r = HealpixGridSpec::new(16, HealpixOrder::Ring).unwrap();
    let h16_n = HealpixGridSpec::new(16, HealpixOrder::Nested).unwrap();
    let g_h16_r = ConservativeGrid::Healpix(h16_r);
    let g_h16_n = ConservativeGrid::Healpix(h16_n);

    // Smooth + localized anomaly field on N32
    let mut f_n32 = Vec::with_capacity(spec_n32.npoints);
    for (r, &n) in spec_n32.nloen.iter().enumerate() {
        let lat = src_lats[r];
        for c in 0..n {
            let lon = (c as f64) * (2.0 * PI / (n as f64));
            f_n32.push(280.0 + 25.0 * lat.cos() * (lon - 0.5).cos() + 10.0 * lat.sin());
        }
    }
    let a_n32 = grid_cell_areas(&g_n32).unwrap();
    let a_ll = grid_cell_areas(&g_ll).unwrap();
    let a_h16 = grid_cell_areas(&g_h16_r).unwrap();
    let int_n32: f64 = f_n32.iter().zip(&a_n32).map(|(v, a)| v * a).sum();

    // 1. N32 -> H16 (Ring & Nested)
    let f_h16_r = apply_conservative_single(&f_n32, &g_n32, &g_h16_r, None).unwrap();
    let f_h16_n = apply_conservative_single(&f_n32, &g_n32, &g_h16_n, None).unwrap();
    let int_h16: f64 = f_h16_r.iter().zip(&a_h16).map(|(v, a)| v * a).sum();
    assert!(
        (int_h16 - int_n32).abs() / int_n32.abs() < 1.0e-13,
        "N32->H16 integral conservation failed: rel={:.3e}",
        (int_h16 - int_n32).abs() / int_n32.abs()
    );
    // Ring vs Nested bit-exact equivalence after reorder
    for (n, &val_n) in f_h16_n.iter().enumerate() {
        let r = h16_r.nest_to_ring(n);
        let scale = f_h16_r[r].abs().max(1.0);
        assert!(
            (val_n - f_h16_r[r]).abs() <= 1.0e-14 * scale,
            "N32->H16 Ring vs Nested mismatch at n={n} (r={r}): nest={val_n} vs ring={} (diff={:.3e})",
            f_h16_r[r],
            (val_n - f_h16_r[r]).abs()
        );
    }

    // 2. H16 -> N32 & H16 -> LL
    let back_n32 = apply_conservative_single(&f_h16_r, &g_h16_r, &g_n32, None).unwrap();
    let int_back_n32: f64 = back_n32.iter().zip(&a_n32).map(|(v, a)| v * a).sum();
    assert!((int_back_n32 - int_h16).abs() / int_h16.abs() < 1.0e-13);

    let f_ll = apply_conservative_single(&f_h16_r, &g_h16_r, &g_ll, None).unwrap();
    let int_ll: f64 = f_ll.iter().zip(&a_ll).map(|(v, a)| v * a).sum();
    assert!((int_ll - int_h16).abs() / int_h16.abs() < 1.0e-13);

    // 3. LL -> H16
    let back_h16 = apply_conservative_single(&f_ll, &g_ll, &g_h16_r, None).unwrap();
    let int_back_h16: f64 = back_h16.iter().zip(&a_h16).map(|(v, a)| v * a).sum();
    assert!((int_back_h16 - int_ll).abs() / int_ll.abs() < 1.0e-13);

    // Constant preservation < 1e-14 on all 4 directions
    for (name, s_g, t_g) in [
        ("N32->H16", &g_n32, &g_h16_r),
        ("H16->N32", &g_h16_r, &g_n32),
        ("H16->LL", &g_h16_r, &g_ll),
        ("LL->H16", &g_ll, &g_h16_r),
    ] {
        let c_out =
            apply_conservative_single(&vec![-17.5_f64; s_g.npoints()], s_g, t_g, None).unwrap();
        for (i, &v) in c_out.iter().enumerate() {
            assert!(
                (v - (-17.5)).abs() < 1.0e-14 * 17.5,
                "{name} constant mismatch at {i}: {v}"
            );
        }
    }

    // 4. Mask & NaN renormalization on H16 -> LL
    let mut hp_nan = vec![31.25_f64; h16_r.npoints];
    let mut hp_mask = vec![true; h16_r.npoints];
    // Mask south hemisphere pixels (z < 0 -> second half of rings)
    for rpix in (h16_r.npoints / 2)..h16_r.npoints {
        hp_nan[rpix] = f64::NAN;
        hp_mask[rpix] = false;
    }
    let out_nan = apply_conservative_single(&hp_nan, &g_h16_r, &g_ll, None).unwrap();
    let out_msk = apply_conservative_single(
        &vec![31.25_f64; h16_r.npoints],
        &g_h16_r,
        &g_ll,
        Some(&hp_mask),
    )
    .unwrap();
    for i in 0..out_nan.len() {
        if out_nan[i].is_nan() {
            assert!(out_msk[i].is_nan());
        } else {
            assert!((out_nan[i] - 31.25).abs() < 1.0e-14 * 31.25);
            assert!((out_msk[i] - 31.25).abs() < 1.0e-14 * 31.25);
        }
    }
    assert!(out_nan[0].is_finite() && out_nan[out_nan.len() - 1].is_nan());
    assert!(!global_conservative_cache().is_empty());
}

#[test]
fn healpix_horizontal_bilinear_nearest_roundtrip_and_ring_nest_parity() {
    let _cache_guard = lock_global_cache_shared();
    let h16_r = HealpixGridSpec::new(16, HealpixOrder::Ring).unwrap();
    let h16_n = HealpixGridSpec::new(16, HealpixOrder::Nested).unwrap();
    let h8_r = HealpixGridSpec::new(8, HealpixOrder::Ring).unwrap();

    // Build smooth spherical field on H16 (Ring) and equivalent HN16 (Nested)
    let eval_fn = |lat: f64, lon: f64| -> f64 {
        290.0
            + 18.0 * lat.cos() * lon.cos()
            + 6.0 * lat.sin()
            + 3.0 * lat.cos().powi(2) * (2.0 * lon).sin()
    };
    let (h16_lats, h16_lons) = healpix_pixel_latlon_rad(h16_r);
    let f_h16_r: Vec<f64> = h16_lats
        .iter()
        .zip(&h16_lons)
        .map(|(&la, &lo)| eval_fn(la, lo))
        .collect();
    let mut f_h16_n = vec![0.0_f64; h16_n.npoints];
    for n in 0..h16_n.npoints {
        f_h16_n[n] = f_h16_r[h16_r.nest_to_ring(n)];
    }

    // 1. Separable 2D target mesh (F16: 32 x 64): Ring source uses compact SeparableRingBilinear
    // and matches `HealpixGridSpec::ring_bilinear_weights` bit-for-bit (`0.0`) AND matches Nested!
    let f16_lats = synthetic_desc_lats_rad(32);
    let f16_lons = regular_lons_rad(64);
    let (tlats, tlons) = meshgrid(&f16_lats, &f16_lons);

    let plan_ring =
        HealpixPlan::build(h16_r, &tlats, &tlons, HealpixInterpMethod::Bilinear).unwrap();
    assert!(plan_ring.is_separable());
    let out_ring = plan_ring.apply_single(&f_h16_r).unwrap();
    let out_nest = healpix_interpolate_single(
        &f_h16_n,
        h16_n,
        &tlats,
        &tlons,
        HealpixInterpMethod::Bilinear,
    )
    .unwrap();
    assert_eq!(
        out_ring, out_nest,
        "Ring vs Nested bilinear must be bit-exact"
    );

    // Bit-exact vs direct `HealpixGridSpec::ring_bilinear_weights`
    for i in 0..tlats.len() {
        let (idx, w) = h16_r.ring_bilinear_weights(tlats[i], tlons[i]);
        let direct = w[0] * f_h16_r[idx[0]]
            + w[1] * f_h16_r[idx[1]]
            + w[2] * f_h16_r[idx[2]]
            + w[3] * f_h16_r[idx[3]];
        assert_eq!(
            out_ring[i], direct,
            "separable ring bilinear drifted at {i}"
        );
    }

    // Nearest Ring vs Nested bit-exact
    let nn_ring = healpix_interpolate_single(
        &f_h16_r,
        h16_r,
        &tlats,
        &tlons,
        HealpixInterpMethod::Nearest,
    )
    .unwrap();
    let nn_nest = healpix_interpolate_single(
        &f_h16_n,
        h16_n,
        &tlats,
        &tlons,
        HealpixInterpMethod::Nearest,
    )
    .unwrap();
    assert_eq!(nn_ring, nn_nest);

    // 2. Exact pixel-center recovery on H16 -> H16 coordinates (Bilinear & Nearest)
    let rec_bilin = healpix_interpolate_single(
        &f_h16_r,
        h16_r,
        &h16_lats,
        &h16_lons,
        HealpixInterpMethod::Bilinear,
    )
    .unwrap();
    let rec_nn = healpix_interpolate_single(
        &f_h16_r,
        h16_r,
        &h16_lats,
        &h16_lons,
        HealpixInterpMethod::Nearest,
    )
    .unwrap();
    for i in 0..h16_r.npoints {
        assert!((rec_bilin[i] - f_h16_r[i]).abs() < 1.0e-12);
        assert_eq!(rec_nn[i], f_h16_r[i]);
    }

    // 3. Constant-field exactness + H16 <-> H8 + H16 -> HN16 fast reorder + f32 batch parity
    let c_out = healpix_interpolate_single(
        &vec![123.45_f64; h16_r.npoints],
        h16_r,
        &tlats,
        &tlons,
        HealpixInterpMethod::Bilinear,
    )
    .unwrap();
    for &v in &c_out {
        assert!((v - 123.45).abs() < 1.0e-13);
    }

    let h16_to_h8 =
        healpix_to_healpix_batch(&f_h16_r, 1, h16_r, h8_r, HealpixInterpMethod::Bilinear).unwrap();
    let (h8_lats, h8_lons) = healpix_pixel_latlon_rad(h8_r);
    for i in 0..h8_r.npoints {
        let truth = eval_fn(h8_lats[i], h8_lons[i]);
        assert!((h16_to_h8[i] - truth).abs() < 0.35);
    }

    let reorder_fast =
        healpix_to_healpix_batch(&f_h16_r, 1, h16_r, h16_n, HealpixInterpMethod::Bilinear).unwrap();
    assert_eq!(reorder_fast, f_h16_n);

    // Batch f32 parity
    let batch_f32: Vec<f32> = (0..4)
        .flat_map(|_| f_h16_r.iter().map(|&v| v as f32))
        .collect();
    let out_b_f32 = healpix_interpolate_batch(
        &batch_f32,
        4,
        h16_r,
        &tlats,
        &tlons,
        HealpixInterpMethod::Bilinear,
    )
    .unwrap();
    for f in 0..4 {
        let s = &out_b_f32[f * tlats.len()..(f + 1) * tlats.len()];
        for i in 0..tlats.len() {
            assert!((f64::from(s[i]) - out_ring[i]).abs() < 1.0e-4);
        }
    }

    // 4. Reverse direction: O16 Gaussian -> H16 via `grid_to_healpix_batch`
    let o16_grid = SourceRowGrid::from(GaussianGridSpec::octahedral(16).unwrap());
    let o16_lats = nonuniform_desc_lats_rad(16);
    let mut f_o16 = Vec::with_capacity(o16_grid.npoints);
    for (r, &n) in o16_grid.nloen.iter().enumerate() {
        let lat = o16_lats[r];
        for c in 0..n {
            let lon = (c as f64) * (2.0 * PI / (n as f64));
            f_o16.push(eval_fn(lat, lon));
        }
    }
    let o16_to_h16 = grid_to_healpix_batch(
        &f_o16,
        1,
        o16_grid.clone(),
        &o16_lats,
        h16_r,
        HealpixInterpMethod::Bilinear,
        PolarMode::Slextpol,
    )
    .unwrap();
    for i in 0..h16_r.npoints {
        assert!((o16_to_h16[i] - f_h16_r[i]).abs() < 0.5);
    }
    let o16_to_h16_c = grid_to_healpix_batch(
        &vec![55.0_f64; o16_grid.npoints],
        1,
        o16_grid,
        &o16_lats,
        h16_n,
        HealpixInterpMethod::Nearest,
        PolarMode::Legacy,
    )
    .unwrap();
    assert!(o16_to_h16_c.iter().all(|&v| v == 55.0));
    assert!(!global_healpix_cache().is_empty());
}

#[test]
fn conservative_polar_narrow_ring_h1_h2_overlaps() {
    let _cache_guard = lock_global_cache_shared();
    let lats_4 = vec![
        65.0_f64.to_radians(),
        22.0_f64.to_radians(),
        (-22.0_f64).to_radians(),
        (-65.0_f64).to_radians(),
    ];

    for (g_name, nloen, lon0) in [
        ("n2_4_4_2_lon0", vec![2, 4, 4, 2], 0.0),
        ("n2_4_4_2_shifted", vec![2, 4, 4, 2], 0.37),
        ("n4_4_4_4_lon0", vec![4, 4, 4, 4], 0.0),
        ("n4_4_4_4_shifted", vec![4, 4, 4, 4], 1.15),
    ] {
        let g_gauss = ConservativeGrid::GaussianRings {
            lats_rad: lats_4.clone(),
            nloen: nloen.clone(),
            lon0_rad: lon0,
            lat_bounds_rad: None,
        };
        let a_gauss = grid_cell_areas(&g_gauss).unwrap();
        let f_gauss: Vec<f64> = (0..g_gauss.npoints())
            .map(|i| 260.0 + 7.5 * (i as f64) + 12.0 * ((i as f64) * 0.7).sin())
            .collect();
        let int_gauss: f64 = f_gauss.iter().zip(&a_gauss).map(|(v, a)| v * a).sum();

        for (nside, order) in [
            (1, HealpixOrder::Ring),
            (1, HealpixOrder::Nested),
            (2, HealpixOrder::Ring),
            (2, HealpixOrder::Nested),
        ] {
            let hp = HealpixGridSpec::new(nside, order).unwrap();
            let g_hp = ConservativeGrid::Healpix(hp);
            let a_hp = grid_cell_areas(&g_hp).unwrap();

            // Gauss -> HEALPix
            let out_hp = apply_conservative_single(&f_gauss, &g_gauss, &g_hp, None).unwrap();
            assert!(out_hp.iter().all(|v| v.is_finite()));
            let int_hp: f64 = out_hp.iter().zip(&a_hp).map(|(v, a)| v * a).sum();
            let rel_err = (int_hp - int_gauss).abs() / int_gauss.abs();
            assert!(
                rel_err < 1.0e-13,
                "{g_name} -> H{nside}({order:?}) conservation failed: rel_err={rel_err:.3e}"
            );
            let c_hp = apply_conservative_single(
                &vec![19.25_f64; g_gauss.npoints()],
                &g_gauss,
                &g_hp,
                None,
            )
            .unwrap();
            for (i, &v) in c_hp.iter().enumerate() {
                assert!(
                    (v - 19.25).abs() < 1.0e-14 * 19.25,
                    "{g_name} -> H{nside}({order:?}) constant failed at {i}: {v}"
                );
            }

            // HEALPix -> Gauss
            let f_hp: Vec<f64> = (0..hp.npoints)
                .map(|i| 300.0 + 3.25 * (i as f64) - 9.0 * ((i as f64) * 0.4).cos())
                .collect();
            let int_hp_in: f64 = f_hp.iter().zip(&a_hp).map(|(v, a)| v * a).sum();
            let out_g = apply_conservative_single(&f_hp, &g_hp, &g_gauss, None).unwrap();
            assert!(out_g.iter().all(|v| v.is_finite()));
            let int_g_out: f64 = out_g.iter().zip(&a_gauss).map(|(v, a)| v * a).sum();
            let rel_back = (int_g_out - int_hp_in).abs() / int_hp_in.abs();
            assert!(
                rel_back < 1.0e-13,
                "H{nside}({order:?}) -> {g_name} conservation failed: rel_err={rel_back:.3e}"
            );
            let c_g = apply_conservative_single(&vec![-8.5_f64; hp.npoints], &g_hp, &g_gauss, None)
                .unwrap();
            for (i, &v) in c_g.iter().enumerate() {
                assert!(
                    (v - (-8.5)).abs() < 1.0e-14 * 8.5,
                    "H{nside}({order:?}) -> {g_name} constant failed at {i}: {v}"
                );
            }
        }
    }
}

#[test]
fn conservative_separable_twotap_identity_and_ring_quadtree_all_orders() {
    let _cache_guard = lock_global_cache_shared();

    // 1. SeparableRings Identity & TwoTap paths (single + multi-field batch + mask/NaN)
    let f16_lats = synthetic_desc_lats_rad(16);
    let g_f16 = ConservativeGrid::GaussianRings {
        lats_rad: f16_lats.clone(),
        nloen: vec![32; 16],
        lon0_rad: 0.0,
        lat_bounds_rad: None,
    };
    let g_ll_fine = ConservativeGrid::RegularLatLon {
        lats_rad: (0..20)
            .map(|i| (85.5 - 9.0 * (i as f64)).to_radians())
            .collect(),
        lons_rad: (0..40).map(|i| (9.0 * (i as f64)).to_radians()).collect(),
        lat_bounds_rad: None,
        lon_bounds_rad: None,
    };

    let f_id: Vec<f64> = (0..g_f16.npoints())
        .map(|i| 250.0 + 0.1 * (i as f64) + 7.0 * ((i as f64) * 0.2).sin())
        .collect();
    let out_id = apply_conservative_single(&f_id, &g_f16, &g_f16, None).unwrap();
    assert_eq!(
        out_id, f_id,
        "SeparableRings Identity path must be bit-exact"
    );

    // Multi-field batch on TwoTap upsampling (`nloen = 32 -> 40`, every target col hits <= 2 src cols)
    let nfields = 6_usize;
    let batch: Vec<f64> = (0..nfields)
        .flat_map(|f| {
            let offset = (f as f64) * 17.5;
            f_id.iter().map(move |&v| v + offset)
        })
        .collect();
    let plan_twotap = ConservativePlan::build(&g_f16, &g_ll_fine).unwrap();
    assert_eq!(plan_twotap.engine_name(), "separable_rings");
    let out_batch = plan_twotap.apply_batch(&batch, nfields, None).unwrap();
    let a_src = grid_cell_areas(&g_f16).unwrap();
    let a_tgt = grid_cell_areas(&g_ll_fine).unwrap();
    for f in 0..nfields {
        let s_f = &batch[f * g_f16.npoints()..(f + 1) * g_f16.npoints()];
        let o_f = &out_batch[f * g_ll_fine.npoints()..(f + 1) * g_ll_fine.npoints()];
        let single_f = plan_twotap.apply_single(s_f, None).unwrap();
        assert_eq!(
            o_f,
            single_f.as_slice(),
            "batch vs single mismatch at f={f}"
        );
        let int_s: f64 = s_f.iter().zip(&a_src).map(|(v, a)| v * a).sum();
        let int_t: f64 = o_f.iter().zip(&a_tgt).map(|(v, a)| v * a).sum();
        assert!((int_t - int_s).abs() / int_s.abs() < 1.0e-13);
    }

    // Masked & NaN TwoTap + Identity parity
    let mut m_f16 = vec![true; g_f16.npoints()];
    let mut f_nan = f_id.clone();
    for i in (0..g_f16.npoints()).step_by(7) {
        m_f16[i] = false;
        f_nan[i] = f64::NAN;
    }
    let id_m = apply_conservative_single(&f_id, &g_f16, &g_f16, Some(&m_f16)).unwrap();
    let id_n = apply_conservative_single(&f_nan, &g_f16, &g_f16, None).unwrap();
    for i in 0..g_f16.npoints() {
        if m_f16[i] {
            assert_eq!(id_m[i], f_id[i]);
            assert_eq!(id_n[i], f_id[i]);
        } else {
            assert!(id_m[i].is_nan() && id_n[i].is_nan());
        }
    }
    let tt_m = plan_twotap.apply_single(&f_id, Some(&m_f16)).unwrap();
    let tt_n = plan_twotap.apply_single(&f_nan, None).unwrap();
    for i in 0..g_ll_fine.npoints() {
        if tt_m[i].is_nan() {
            assert!(tt_n[i].is_nan());
        } else {
            assert!((tt_m[i] - tt_n[i]).abs() < 1.0e-13);
        }
    }

    // 2. All 4 (Ring/Nested x Ring/Nested) order pairs across Coarsen, Refine, SameNside, including nside=1!
    for &(ns_src, ns_tgt) in &[
        (16_usize, 8_usize),
        (16, 4),
        (4, 1),
        (1, 4),
        (4, 16),
        (8, 8),
        (1, 1),
    ] {
        let s_r = HealpixGridSpec::new(ns_src, HealpixOrder::Ring).unwrap();
        let s_n = HealpixGridSpec::new(ns_src, HealpixOrder::Nested).unwrap();
        let t_r = HealpixGridSpec::new(ns_tgt, HealpixOrder::Ring).unwrap();
        let t_n = HealpixGridSpec::new(ns_tgt, HealpixOrder::Nested).unwrap();

        let f_nest: Vec<f64> = (0..s_n.npoints)
            .map(|i| 120.0 + 0.25 * (i as f64) + 15.0 * ((i as f64) * 0.17).cos())
            .collect();
        let mut f_ring = vec![0.0_f64; s_r.npoints];
        let mut m_nest = vec![true; s_n.npoints];
        let mut m_ring = vec![true; s_r.npoints];
        for n in 0..s_n.npoints {
            let r = s_r.nest_to_ring(n);
            f_ring[r] = f_nest[n];
            if n % 5 == 0 {
                m_nest[n] = false;
                m_ring[r] = false;
            }
        }

        // Reference: Nested -> Nested
        let ref_unmasked = apply_conservative_single(
            &f_nest,
            &ConservativeGrid::Healpix(s_n),
            &ConservativeGrid::Healpix(t_n),
            None,
        )
        .unwrap();
        let ref_masked = apply_conservative_single(
            &f_nest,
            &ConservativeGrid::Healpix(s_n),
            &ConservativeGrid::Healpix(t_n),
            Some(&m_nest),
        )
        .unwrap();

        for (s_spec, s_vals, s_msk) in [(s_r, &f_ring, &m_ring), (s_n, &f_nest, &m_nest)] {
            for t_spec in [t_r, t_n] {
                let plan = ConservativePlan::build(
                    &ConservativeGrid::Healpix(s_spec),
                    &ConservativeGrid::Healpix(t_spec),
                )
                .unwrap();
                assert_eq!(plan.engine_name(), "healpix_quadtree");

                let out_u = plan.apply_single(s_vals, None).unwrap();
                let out_m = plan.apply_single(s_vals, Some(s_msk)).unwrap();
                for p_nest in 0..t_n.npoints {
                    let t_idx = match t_spec.order {
                        HealpixOrder::Nested => p_nest,
                        HealpixOrder::Ring => t_r.nest_to_ring(p_nest),
                    };
                    if ns_src <= ns_tgt {
                        assert_eq!(
                            out_u[t_idx], ref_unmasked[p_nest],
                            "quadtree refine/same {ns_src}->{ns_tgt} ({:?}->{:?}) drift at p={p_nest}",
                            s_spec.order, t_spec.order
                        );
                    } else {
                        assert!(
                            (out_u[t_idx] - ref_unmasked[p_nest]).abs() < 1.0e-12,
                            "quadtree coarsen {ns_src}->{ns_tgt} ({:?}->{:?}) drift at p={p_nest}: {} vs {}",
                            s_spec.order,
                            t_spec.order,
                            out_u[t_idx],
                            ref_unmasked[p_nest]
                        );
                    }
                    if ref_masked[p_nest].is_nan() {
                        assert!(out_m[t_idx].is_nan());
                    } else {
                        assert!(
                            (out_m[t_idx] - ref_masked[p_nest]).abs() < 1.0e-12,
                            "quadtree masked {ns_src}->{ns_tgt} ({:?}->{:?}) drift at p={p_nest}",
                            s_spec.order,
                            t_spec.order
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn healpix_nested_separable_plan_bit_exact_and_batch_parity() {
    let _cache_guard = lock_global_cache_shared();
    let h16_r = HealpixGridSpec::new(16, HealpixOrder::Ring).unwrap();
    let h16_n = HealpixGridSpec::new(16, HealpixOrder::Nested).unwrap();

    let (h16_lats, h16_lons) = healpix_pixel_latlon_rad(h16_r);
    let f_h16_r: Vec<f64> = h16_lats
        .iter()
        .zip(&h16_lons)
        .map(|(&la, &lo)| 285.0 + 16.0 * la.cos() * lo.cos() + 5.0 * (2.0 * la).sin())
        .collect();
    let mut f_h16_n = vec![0.0_f64; h16_n.npoints];
    for n in 0..h16_n.npoints {
        f_h16_n[n] = f_h16_r[h16_r.nest_to_ring(n)];
    }

    let f16_lats = synthetic_desc_lats_rad(32);
    let f16_lons = regular_lons_rad(64);
    let (tlats, tlons) = meshgrid(&f16_lats, &f16_lons);

    // Nested -> 2D mesh MUST now use compact SeparableRingBilinear (`is_separable() == true`)!
    let plan_nest =
        HealpixPlan::build(h16_n, &tlats, &tlons, HealpixInterpMethod::Bilinear).unwrap();
    assert!(
        plan_nest.is_separable(),
        "Nested HEALPix -> 2D mesh must use SeparableRingBilinear"
    );

    let plan_ring =
        HealpixPlan::build(h16_r, &tlats, &tlons, HealpixInterpMethod::Bilinear).unwrap();
    assert!(plan_ring.is_separable());

    // Build unstructured reference for Nested by appending 1 extra point
    let mut tlats_u = tlats.clone();
    let mut tlons_u = tlons.clone();
    tlats_u.push(tlats[0]);
    tlons_u.push(tlons[0]);
    let plan_unstruct =
        HealpixPlan::build(h16_n, &tlats_u, &tlons_u, HealpixInterpMethod::Bilinear).unwrap();
    assert!(!plan_unstruct.is_separable());

    // 0.0 ULP bit-exact parity: Nested separable == Ring separable == Nested unstructured!
    let out_nest = plan_nest.apply_single(&f_h16_n).unwrap();
    let out_ring = plan_ring.apply_single(&f_h16_r).unwrap();
    let out_unstruct = plan_unstruct.apply_single(&f_h16_n).unwrap();
    assert_eq!(out_nest, out_ring, "Nested separable != Ring separable");
    assert_eq!(
        out_nest.as_slice(),
        &out_unstruct[..tlats.len()],
        "Nested separable != Nested unstructured"
    );

    // Multi-field batch (distinct per-field offsets verifying scratch reset between fields) in f64 & f32
    let nfields = 6_usize;
    let batch_n_f64: Vec<f64> = (0..nfields)
        .flat_map(|f| {
            let off = (f as f64) * 11.25;
            f_h16_n.iter().map(move |&v| v + off)
        })
        .collect();
    let batch_r_f64: Vec<f64> = (0..nfields)
        .flat_map(|f| {
            let off = (f as f64) * 11.25;
            f_h16_r.iter().map(move |&v| v + off)
        })
        .collect();
    let out_bn_f64 = plan_nest.apply_batch(&batch_n_f64, nfields).unwrap();
    let out_br_f64 = plan_ring.apply_batch(&batch_r_f64, nfields).unwrap();
    assert_eq!(out_bn_f64, out_br_f64);

    let batch_n_f32: Vec<f32> = batch_n_f64.iter().map(|&v| v as f32).collect();
    let batch_r_f32: Vec<f32> = batch_r_f64.iter().map(|&v| v as f32).collect();
    let out_bn_f32 = plan_nest.apply_batch(&batch_n_f32, nfields).unwrap();
    let out_br_f32 = plan_ring.apply_batch(&batch_r_f32, nfields).unwrap();
    assert_eq!(out_bn_f32, out_br_f32);
}

#[test]
fn conservative_healpix_exact_polar_analytic_and_impulse_conservation() {
    let _cache_guard = lock_global_cache_shared();
    use crate::conservative::{debug_check_ring_j_k_to_fij, debug_raw_healpix_ring_overlap_errors};

    // 1. Verify zero-sqrt/zero-asin `(j, k) -> (face, ix, iy)` & nested encoding on arbitrary/power-of-2 nside
    for nside in [1_usize, 2, 3, 4, 5, 16] {
        debug_check_ring_j_k_to_fij(HealpixGridSpec::new(nside, HealpixOrder::Ring).unwrap());
        if nside.is_power_of_two() {
            debug_check_ring_j_k_to_fij(HealpixGridSpec::new(nside, HealpixOrder::Nested).unwrap());
        }
    }

    // Helper ring grids: F32 (64 x 128 regular Gaussian), O16 (reduced octahedral),
    // LL grids with [0,360), [-180,180), [180,540), [-360,0), reversed lon, and narrow polar rings.
    let f32_lats = nonuniform_desc_lats_rad(64);
    let g_f32 = ConservativeGrid::GaussianRings {
        lats_rad: f32_lats.clone(),
        nloen: vec![128; 64],
        lon0_rad: 0.0,
        lat_bounds_rad: None,
    };
    let f16_lats = nonuniform_desc_lats_rad(32);
    let g_f16 = ConservativeGrid::GaussianRings {
        lats_rad: f16_lats.clone(),
        nloen: vec![64; 32],
        lon0_rad: 0.0,
        lat_bounds_rad: None,
    };
    let o16_spec = GaussianGridSpec::octahedral(32).unwrap();
    let g_o16 = ConservativeGrid::GaussianRings {
        lats_rad: f16_lats.clone(),
        nloen: o16_spec.nloen.clone(),
        lon0_rad: 0.0,
        lat_bounds_rad: None,
    };
    let g_ll_360 = ConservativeGrid::RegularLatLon {
        lats_rad: (0..36)
            .map(|i| (87.5 - 5.0 * (i as f64)).to_radians())
            .collect(),
        lons_rad: (0..72).map(|i| (5.0 * (i as f64)).to_radians()).collect(),
        lat_bounds_rad: None,
        lon_bounds_rad: None,
    };
    let g_ll_m180 = ConservativeGrid::RegularLatLon {
        lats_rad: (0..24)
            .map(|i| (-86.25 + 7.5 * (i as f64)).to_radians())
            .collect(),
        lons_rad: (0..48)
            .map(|i| (-176.25 + 7.5 * (i as f64)).to_radians())
            .collect(),
        lat_bounds_rad: None,
        lon_bounds_rad: None,
    };
    let g_ll_shifted_hi = ConservativeGrid::RegularLatLon {
        lats_rad: (0..18)
            .map(|i| (85.0 - 10.0 * (i as f64)).to_radians())
            .collect(),
        lons_rad: (0..36)
            .map(|i| (185.0 + 10.0 * (i as f64)).to_radians())
            .collect(),
        lat_bounds_rad: None,
        lon_bounds_rad: None,
    };
    let g_ll_shifted_lo_rev = ConservativeGrid::RegularLatLon {
        lats_rad: (0..18)
            .map(|i| (85.0 - 10.0 * (i as f64)).to_radians())
            .collect(),
        lons_rad: (0..36)
            .map(|i| (-5.0 - 10.0 * (i as f64)).to_radians())
            .collect(),
        lat_bounds_rad: None,
        lon_bounds_rad: None,
    };
    let g_narrow_polar = ConservativeGrid::GaussianRings {
        lats_rad: vec![
            72.0_f64.to_radians(),
            36.0_f64.to_radians(),
            0.0,
            (-36.0_f64).to_radians(),
            (-72.0_f64).to_radians(),
        ],
        nloen: vec![1, 2, 4, 2, 1],
        lon0_rad: 0.37,
        lat_bounds_rad: None,
    };

    // 2. Raw PRE-SINKHORN analytical overlap exactness:
    //    - Sum over all target boxes == exact `4π / (12 * nside^2)` per HEALPix pixel (~1e-15)
    //    - Sum over all HEALPix pixels == exact `(z_hi - z_lo) * Δλ` per target box (~1e-15)
    for (nside, g_name, ring_grid) in [
        (1_usize, "F16", &g_f16),
        (1, "LL_m180", &g_ll_m180),
        (1, "LL_shifted_hi", &g_ll_shifted_hi),
        (1, "LL_shifted_lo_rev", &g_ll_shifted_lo_rev),
        (1, "narrow_polar", &g_narrow_polar),
        (2, "F16", &g_f16),
        (2, "narrow_polar", &g_narrow_polar),
        (3, "F16", &g_f16),
        (3, "LL_m180", &g_ll_m180),
        (16, "F32", &g_f32),
        (16, "O16", &g_o16),
        (16, "LL_360", &g_ll_360),
        (16, "LL_m180", &g_ll_m180),
        (32, "F32", &g_f32),
        (64, "F32", &g_f32),
    ] {
        let hp = HealpixGridSpec::new(nside, HealpixOrder::Ring).unwrap();
        let (max_hp_err, max_ring_err) = debug_raw_healpix_ring_overlap_errors(hp, ring_grid);
        assert!(
            max_hp_err < 5.0e-15,
            "RAW pre-Sinkhorn HEALPix area error too large for H{nside} vs {g_name}: {max_hp_err:.3e}"
        );
        assert!(
            max_ring_err < 5.0e-14,
            "RAW pre-Sinkhorn ring box area error too large for H{nside} vs {g_name}: {max_ring_err:.3e}"
        );
    }

    // 3. Polar-cap impulse conservation (< 1e-13, down from 7.4e-4!), global integral (< 1e-14),
    //    and constant field (< 1e-14) across Ring & Nested and BOTH directions (H -> F/LL & F/LL -> H)
    // Use Neumaier compensated summation so 49k-element dot products don't accumulate O(sqrt(N)*eps) drift.
    let dot_exact = |vals: &[f64], areas: &[f64]| -> f64 {
        let mut sum = 0.0_f64;
        let mut comp = 0.0_f64;
        for (&v, &a) in vals.iter().zip(areas.iter()) {
            let term = v * a;
            let t = sum + term;
            if sum.abs() >= term.abs() {
                comp += (sum - t) + term;
            } else {
                comp += (term - t) + sum;
            }
            sum = t;
        }
        sum + comp
    };
    let pairs: [(&str, HealpixGridSpec, &ConservativeGrid); 8] = [
        (
            "H16_F32",
            HealpixGridSpec::new(16, HealpixOrder::Ring).unwrap(),
            &g_f32,
        ),
        (
            "HN16_F32",
            HealpixGridSpec::new(16, HealpixOrder::Nested).unwrap(),
            &g_f32,
        ),
        (
            "H32_F32",
            HealpixGridSpec::new(32, HealpixOrder::Ring).unwrap(),
            &g_f32,
        ),
        (
            "HN32_F32",
            HealpixGridSpec::new(32, HealpixOrder::Nested).unwrap(),
            &g_f32,
        ),
        (
            "H64_F32",
            HealpixGridSpec::new(64, HealpixOrder::Ring).unwrap(),
            &g_f32,
        ),
        (
            "H16_LL",
            HealpixGridSpec::new(16, HealpixOrder::Ring).unwrap(),
            &g_ll_360,
        ),
        (
            "HN16_LL",
            HealpixGridSpec::new(16, HealpixOrder::Nested).unwrap(),
            &g_ll_360,
        ),
        (
            "H3_F16",
            HealpixGridSpec::new(3, HealpixOrder::Ring).unwrap(),
            &g_f16,
        ),
    ];

    for (label, hp, ring_grid) in pairs {
        let g_hp = ConservativeGrid::Healpix(hp);
        let a_hp = grid_cell_areas(&g_hp).unwrap();
        let a_ring = grid_cell_areas(ring_grid).unwrap();

        // --- Direction A: HEALPix -> Ring ---
        let plan_h2r = ConservativePlan::build(&g_hp, ring_grid).unwrap();
        assert_eq!(plan_h2r.engine_name(), "sparse_csr");

        // Constant preservation < 1e-14
        let c_out = plan_h2r
            .apply_single(&vec![273.15_f64; hp.npoints], None)
            .unwrap();
        let max_c_err = c_out
            .iter()
            .map(|&v| (v - 273.15).abs() / 273.15)
            .fold(0.0_f64, f64::max);
        assert!(
            max_c_err < 1.0e-14,
            "{label} H->R constant error too large: {max_c_err:.3e}"
        );

        // Smooth + sharp polar/equatorial field global integral conservation < 1e-14
        let f_hp: Vec<f64> = (0..hp.npoints)
            .map(|i| {
                let (lat, lon) = hp.pix2ang(i).unwrap();
                260.0 + 30.0 * lat.sin().powi(3) + 15.0 * lat.cos() * (lon - 0.4).cos()
            })
            .collect();
        let int_hp = dot_exact(&f_hp, &a_hp);
        let out_r = plan_h2r.apply_single(&f_hp, None).unwrap();
        let int_r = dot_exact(&out_r, &a_ring);
        let rel_global = (int_r - int_hp).abs() / int_hp.abs();
        assert!(
            rel_global < 1.0e-14,
            "{label} H->R global integral error too large: {rel_global:.3e}"
        );

        // Impulse localization: npole_ring0, spole_ring_last, transition_n, transition_s, equator
        let to_user_idx = |rpix: usize| -> usize {
            match hp.order {
                HealpixOrder::Ring => rpix,
                HealpixOrder::Nested => hp.ring_to_nest(rpix),
            }
        };
        let npole_rpix = 0_usize;
        let spole_rpix = hp.npoints - 1;
        let trans_n_rpix = hp.ring_offset(hp.nside - 1);
        let trans_s_rpix = hp.ring_offset(3 * hp.nside - 1);
        let eq_rpix = hp.ring_offset(2 * hp.nside - 1) + hp.nside;
        for (imp_name, rpix) in [
            ("npole_ring0", npole_rpix),
            ("spole_ring_last", spole_rpix),
            ("transition_north", trans_n_rpix),
            ("transition_south", trans_s_rpix),
            ("equator", eq_rpix),
        ] {
            let mut imp = vec![0.0_f64; hp.npoints];
            let uidx = to_user_idx(rpix);
            imp[uidx] = 1.0;
            let out_imp = plan_h2r.apply_single(&imp, None).unwrap();
            let int_s = a_hp[uidx];
            let int_t: f64 = out_imp.iter().zip(&a_ring).map(|(v, a)| v * a).sum();
            let rel_imp = (int_t - int_s).abs() / int_s;
            assert!(
                rel_imp < 1.0e-13,
                "{label} H->R {imp_name} impulse conservation failed: {rel_imp:.3e}"
            );
        }

        // --- Direction B: Ring -> HEALPix ---
        let plan_r2h = ConservativePlan::build(ring_grid, &g_hp).unwrap();
        assert_eq!(plan_r2h.engine_name(), "sparse_csr");

        // Constant preservation < 1e-14
        let c_back = plan_r2h
            .apply_single(&vec![-42.5_f64; ring_grid.npoints()], None)
            .unwrap();
        let max_cb_err = c_back
            .iter()
            .map(|&v| (v - (-42.5)).abs() / 42.5)
            .fold(0.0_f64, f64::max);
        assert!(
            max_cb_err < 1.0e-14,
            "{label} R->H constant error too large: {max_cb_err:.3e}"
        );

        // Global integral conservation < 1e-14
        let f_ring: Vec<f64> = (0..ring_grid.npoints())
            .map(|i| 250.0 + 18.0 * ((i as f64) * 0.07).sin() + 7.0 * ((i as f64) * 0.19).cos())
            .collect();
        let int_ring_in = dot_exact(&f_ring, &a_ring);
        let out_h = plan_r2h.apply_single(&f_ring, None).unwrap();
        let int_hp_out = dot_exact(&out_h, &a_hp);
        let rel_back = (int_hp_out - int_ring_in).abs() / int_ring_in.abs();
        assert!(
            rel_back < 1.0e-14,
            "{label} R->H global integral error too large: {rel_back:.3e}"
        );

        // Impulse conservation at North pole ring, South pole ring, and equator of Ring grid
        let n_r = ring_grid.npoints();
        for (imp_name, idx) in [
            ("npole_ring0", 0_usize),
            ("spole_ring_last", n_r - 1),
            ("equator", n_r / 2),
        ] {
            let mut imp = vec![0.0_f64; n_r];
            imp[idx] = 1.0;
            let out_imp = plan_r2h.apply_single(&imp, None).unwrap();
            let int_s = a_ring[idx];
            let int_t: f64 = out_imp.iter().zip(&a_hp).map(|(v, a)| v * a).sum();
            let rel_imp = (int_t - int_s).abs() / int_s;
            assert!(
                rel_imp < 1.0e-13,
                "{label} R->H {imp_name} impulse conservation failed: {rel_imp:.3e}"
            );
        }
    }

    // 4. Regional prime-meridian-crossing RegularLatLon <-> H16 (non-global, Sinkhorn bypassed):
    //    exact constant-field preservation < 1e-14 and NaN outside regional footprint
    let g_reg_pm = ConservativeGrid::RegularLatLon {
        lats_rad: (0..10)
            .map(|i| (82.0 - 16.0 * (i as f64)).to_radians())
            .collect(),
        lons_rad: (0..12)
            .map(|i| (-22.0 + 4.0 * (i as f64)).to_radians())
            .collect(),
        lat_bounds_rad: None,
        lon_bounds_rad: None,
    };
    let h16 = ConservativeGrid::Healpix(HealpixGridSpec::new(16, HealpixOrder::Ring).unwrap());
    let reg_from_hp =
        apply_conservative_single(&vec![14.75_f64; h16.npoints()], &h16, &g_reg_pm, None).unwrap();
    for (i, &v) in reg_from_hp.iter().enumerate() {
        assert!(
            (v - 14.75).abs() < 1.0e-14 * 14.75,
            "H16->Regional PM constant failed at {i}: {v}"
        );
    }
    let hp_from_reg =
        apply_conservative_single(&vec![-6.25_f64; g_reg_pm.npoints()], &g_reg_pm, &h16, None)
            .unwrap();
    let mut n_fin = 0_usize;
    let mut n_nan = 0_usize;
    for &v in &hp_from_reg {
        if v.is_finite() {
            assert!((v - (-6.25)).abs() < 1.0e-14 * 6.25);
            n_fin += 1;
        } else {
            assert!(v.is_nan());
            n_nan += 1;
        }
    }
    assert!(n_fin > 0 && n_nan > 0);
}

#[test]
fn test_conservative_all_three_kernels_missing_value_modes() {
    use crate::conservative::apply_conservative_batch_with_mode;

    // 1. SeparableRings: LL 4x8 -> LL 2x4 (each target cell covers a 2x2 block)
    let src_ll = ConservativeGrid::RegularLatLon {
        lats_rad: [67.5_f64, 22.5, -22.5, -67.5]
            .into_iter()
            .map(f64::to_radians)
            .collect(),
        lons_rad: [22.5_f64, 67.5, 112.5, 157.5, 202.5, 247.5, 292.5, 337.5]
            .into_iter()
            .map(f64::to_radians)
            .collect(),
        lat_bounds_rad: None,
        lon_bounds_rad: None,
    };
    let tgt_ll = ConservativeGrid::RegularLatLon {
        lats_rad: [45.0_f64, -45.0].into_iter().map(f64::to_radians).collect(),
        lons_rad: [45.0_f64, 135.0, 225.0, 315.0]
            .into_iter()
            .map(f64::to_radians)
            .collect(),
        lat_bounds_rad: None,
        lon_bounds_rad: None,
    };
    let mut vals_sep = vec![10.0_f64; 32];
    // In target cell (0, 0), rows 0 & 1, cols 0 & 1 contribute; row 1 is closer to equator so larger cos(phi)*dphi!
    vals_sep[0] = 100.0;
    vals_sep[1] = 200.0;
    vals_sep[8] = f64::NAN; // heaviest (row 1, col 0)
    vals_sep[9] = 400.0;
    // In target cell (0, 1), only lighter row 0 col 2 is NaN
    vals_sep[2] = f64::NAN;
    vals_sep[3] = 20.0;
    vals_sep[10] = 30.0;
    vals_sep[11] = 40.0;

    let out_any = apply_conservative_single_with_mode(
        &vals_sep,
        &src_ll,
        &tgt_ll,
        None,
        MissingValueMode::MissingIfAny,
    )
    .unwrap();
    assert!(out_any[0].is_nan() && out_any[1].is_nan() && (out_any[2] - 10.0).abs() < 1e-13);

    let out_mh = apply_conservative_single_with_mode(
        &vals_sep,
        &src_ll,
        &tgt_ll,
        None,
        MissingValueMode::MissingIfHeaviest,
    )
    .unwrap();
    assert!(out_mh[0].is_nan() && out_mh[1].is_finite() && (out_mh[2] - 10.0).abs() < 1e-13);

    let out_all = apply_conservative_single_with_mode(
        &vals_sep,
        &src_ll,
        &tgt_ll,
        None,
        MissingValueMode::MissingIfAll,
    )
    .unwrap();
    assert!(out_all[0].is_finite() && out_all[1].is_finite());

    let out_heav = apply_conservative_single_with_mode(
        &vals_sep,
        &src_ll,
        &tgt_ll,
        None,
        MissingValueMode::Heaviest,
    )
    .unwrap();
    assert!(out_heav[0].is_nan()); // row 1 col 0 is heaviest -> NaN
    assert!((out_heav[1] - 30.0).abs() < 1e-13); // row 1 col 2 is heaviest -> 30.0

    // 2. HealpixQuadtree (H4 Nested -> H2 Nested, 4 children per target)
    let h4 = ConservativeGrid::Healpix(HealpixGridSpec::new(4, HealpixOrder::Nested).unwrap());
    let h2 = ConservativeGrid::Healpix(HealpixGridSpec::new(2, HealpixOrder::Nested).unwrap());
    let mut hp_vals = vec![5.0_f64; h4.npoints()];
    hp_vals[0] = f64::NAN; // child 0 (heaviest tie-break) of target 0
    hp_vals[1] = 10.0;
    hp_vals[2] = 20.0;
    hp_vals[3] = 30.0;
    hp_vals[4] = 100.0;
    hp_vals[5] = 200.0;
    hp_vals[6] = 300.0;
    hp_vals[7] = f64::NAN; // child 3 of target 1

    let hp_any = apply_conservative_single_with_mode(
        &hp_vals,
        &h4,
        &h2,
        None,
        MissingValueMode::MissingIfAny,
    )
    .unwrap();
    assert!(hp_any[0].is_nan() && hp_any[1].is_nan() && (hp_any[2] - 5.0).abs() < 1e-14);
    let hp_mh = apply_conservative_single_with_mode(
        &hp_vals,
        &h4,
        &h2,
        None,
        MissingValueMode::MissingIfHeaviest,
    )
    .unwrap();
    assert!(hp_mh[0].is_nan() && (hp_mh[1] - 200.0).abs() < 1e-14);
    let hp_heav =
        apply_conservative_single_with_mode(&hp_vals, &h4, &h2, None, MissingValueMode::Heaviest)
            .unwrap();
    assert!(
        hp_heav[0].is_nan()
            && (hp_heav[1] - 100.0).abs() < 1e-14
            && (hp_heav[2] - 5.0).abs() < 1e-14
    );

    // 3. SparseCsr (H4 Ring -> LL 2x4) in f32 batch
    let hp_f32: Vec<f32> = (0..h4.npoints()).map(|i| (i as f32) + 1.0).collect();
    let mut hp_batch = Vec::with_capacity(2 * h4.npoints());
    hp_batch.extend_from_slice(&hp_f32);
    hp_batch.extend_from_slice(&hp_f32);
    hp_batch[0] = f32::NAN;
    let csr_any = apply_conservative_batch_with_mode(
        &hp_batch,
        2,
        &ConservativeGrid::Healpix(HealpixGridSpec::new(4, HealpixOrder::Ring).unwrap()),
        &tgt_ll,
        None,
        MissingValueMode::MissingIfAny,
    )
    .unwrap();
    let csr_heav = apply_conservative_batch_with_mode(
        &hp_batch,
        2,
        &ConservativeGrid::Healpix(HealpixGridSpec::new(4, HealpixOrder::Ring).unwrap()),
        &tgt_ll,
        None,
        MissingValueMode::Heaviest,
    )
    .unwrap();
    assert_eq!(csr_any.len(), 2 * 8);
    assert_eq!(csr_heav.len(), 2 * 8);
    assert!(csr_heav.iter().all(|v| v.is_finite() || v.is_nan()));
}

#[test]
fn test_masked_horizontal_all_missing_value_modes() {
    let grid = SourceRowGrid::from_nloen(vec![8, 8, 8, 8]).unwrap();
    let src_lats: Vec<f64> = [60.0_f64, 20.0, -20.0, -60.0]
        .iter()
        .map(|d| d.to_radians())
        .collect();
    // Target point (30N, 10E) sits inside row 0 (60N) and row 1 (20N), cols 0 (0E) and 1 (45E):
    // closest & heaviest corner is SW = (20N, 0E) -> index 8 (zdlat = 0.75, d1=d2=10/45=2/9).
    let tlats = vec![30.0_f64.to_radians()];
    let tlons = vec![10.0_f64.to_radians()];
    let mut vals = vec![0.0_f64; 32];
    vals[0] = 10.0; // NW (w = (7/9)*0.25)
    vals[1] = 20.0; // NE (w = (2/9)*0.25)
    vals[8] = 30.0; // SW (heaviest! w = (7/9)*0.75)
    vals[9] = 40.0; // SE (w = (2/9)*0.75)

    // Heaviest on all-finite snaps to SW = 30.0
    let out_h = horizontal_masked_kernel_for_grid(
        &vals,
        grid.clone(),
        &src_lats,
        &tlats,
        &tlons,
        InterpolationMethod::Bilinear,
        MonotonicMode::Off,
        1,
        MaskedApplyOptions {
            missing_mode: MissingValueMode::Heaviest,
            ..Default::default()
        },
    )
    .unwrap();
    assert!((out_h[0] - 30.0).abs() < 1e-13);

    // Mask out lightest corner (NE = idx 1)
    let mut vals_light_nan = vals.clone();
    vals_light_nan[1] = f64::NAN;
    let out_any = horizontal_masked_kernel_for_grid(
        &vals_light_nan,
        grid.clone(),
        &src_lats,
        &tlats,
        &tlons,
        InterpolationMethod::Bilinear,
        MonotonicMode::Off,
        1,
        MaskedApplyOptions {
            missing_mode: MissingValueMode::MissingIfAny,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(out_any[0].is_nan());

    let out_mh = horizontal_masked_kernel_for_grid(
        &vals_light_nan,
        grid.clone(),
        &src_lats,
        &tlats,
        &tlons,
        InterpolationMethod::Bilinear,
        MonotonicMode::Off,
        1,
        MaskedApplyOptions {
            missing_mode: MissingValueMode::MissingIfHeaviest,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(out_mh[0].is_finite());

    // Mask out heaviest corner (SW = idx 8)
    let mut vals_heavy_nan = vals.clone();
    vals_heavy_nan[8] = f64::NAN;
    let out_mh_nan = horizontal_masked_kernel_for_grid(
        &vals_heavy_nan,
        grid.clone(),
        &src_lats,
        &tlats,
        &tlons,
        InterpolationMethod::Bilinear,
        MonotonicMode::Off,
        1,
        MaskedApplyOptions {
            missing_mode: MissingValueMode::MissingIfHeaviest,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(out_mh_nan[0].is_nan());

    let out_all_ok = horizontal_masked_kernel_for_grid(
        &vals_heavy_nan,
        grid,
        &src_lats,
        &tlats,
        &tlons,
        InterpolationMethod::Bilinear,
        MonotonicMode::Off,
        1,
        MaskedApplyOptions {
            missing_mode: MissingValueMode::MissingIfAll,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(out_all_ok[0].is_finite());
}

#[test]
fn test_conservative_2nd_all_engines_conservation_accuracy_and_positivity() {
    use crate::{
        apply_conservative_2nd_batch_with_mode, apply_conservative_2nd_single_with_mode,
        global_conservative_2nd_cache, Conservative2ndPlan, SlopeLimiter,
    };

    let _cache_guard = lock_global_cache_shared();

    let make_gauss_ring = |nlat: usize| -> (ConservativeGrid, Vec<(f64, f64)>) {
        let lats = nonuniform_desc_lats_rad(nlat);
        let nloen = vec![2 * nlat; nlat];
        let mut pts = Vec::with_capacity(nlat * 2 * nlat);
        for &lat in &lats {
            for c in 0..2 * nlat {
                let lon = (c as f64) * (2.0 * PI / ((2 * nlat) as f64));
                pts.push((lat, lon));
            }
        }
        (
            ConservativeGrid::GaussianRings {
                lats_rad: lats,
                nloen,
                lon0_rad: 0.0,
                lat_bounds_rad: None,
            },
            pts,
        )
    };

    let make_reduced_ring = |n: usize| -> (ConservativeGrid, Vec<(f64, f64)>) {
        let spec = GaussianGridSpec::octahedral(n).unwrap();
        let lats = nonuniform_desc_lats_rad(spec.nlat);
        let mut pts = Vec::with_capacity(spec.npoints);
        for (r, &nc) in spec.nloen.iter().enumerate() {
            let lat = lats[r];
            for c in 0..nc {
                let lon = (c as f64) * (2.0 * PI / (nc as f64));
                pts.push((lat, lon));
            }
        }
        (
            ConservativeGrid::GaussianRings {
                lats_rad: lats,
                nloen: spec.nloen,
                lon0_rad: 0.0,
                lat_bounds_rad: None,
            },
            pts,
        )
    };

    let make_ll = |nlat: usize, nlon: usize| -> (ConservativeGrid, Vec<(f64, f64)>) {
        let dlat = PI / (nlat as f64);
        let lats: Vec<f64> = (0..nlat)
            .map(|r| 0.5 * PI - (r as f64 + 0.5) * dlat)
            .collect();
        let dlon = 2.0 * PI / (nlon as f64);
        let lons: Vec<f64> = (0..nlon).map(|c| (c as f64 + 0.5) * dlon).collect();
        let mut pts = Vec::with_capacity(nlat * nlon);
        for &lat in &lats {
            for &lon in &lons {
                pts.push((lat, lon));
            }
        }
        (
            ConservativeGrid::RegularLatLon {
                lats_rad: lats,
                lons_rad: lons,
                lat_bounds_rad: None,
                lon_bounds_rad: None,
            },
            pts,
        )
    };

    let make_hp = |nside: usize, order: HealpixOrder| -> (ConservativeGrid, Vec<(f64, f64)>) {
        let hp = HealpixGridSpec::new(nside, order).unwrap();
        let pts: Vec<(f64, f64)> = (0..hp.npoints)
            .map(|p| {
                let rpix = match order {
                    HealpixOrder::Ring => p,
                    HealpixOrder::Nested => hp.nest_to_ring(p),
                };
                let (_, _, lat, lon) = hp.ring_pix_coords(rpix);
                (lat, lon)
            })
            .collect();
        (ConservativeGrid::Healpix(hp), pts)
    };

    let (g_f16, pts_f16) = make_gauss_ring(32);
    let (g_o16, pts_o16) = make_reduced_ring(16);
    let (g_ll, pts_ll) = make_ll(24, 48);
    let (g_ll_asc, _) = {
        let lats: Vec<f64> = (0..24)
            .map(|r| -0.5 * PI + (r as f64 + 0.5) * (PI / 24.0))
            .collect();
        let lons: Vec<f64> = (0..48)
            .rev()
            .map(|c| (c as f64 + 0.5) * (2.0 * PI / 48.0))
            .collect();
        (
            ConservativeGrid::RegularLatLon {
                lats_rad: lats,
                lons_rad: lons,
                lat_bounds_rad: None,
                lon_bounds_rad: None,
            },
            (),
        )
    };
    let (g_h8, pts_h8) = make_hp(8, HealpixOrder::Ring);
    let (g_hn16, _) = make_hp(16, HealpixOrder::Nested);
    let (g_h6, _) = make_hp(6, HealpixOrder::Ring);

    let smooth_field = |pts: &[(f64, f64)]| -> Vec<f64> {
        pts.iter()
            .map(|&(lat, lon)| {
                2.5 + lat.cos() * (lon.cos() + 0.5 * (2.0 * lon).sin())
                    + 0.4 * (2.0 * lat).sin()
                    + 0.3 * lat.cos() * lat.cos() * (3.0 * lon).cos()
            })
            .collect()
    };

    type PairCase<'a> = (
        &'a str,
        &'a ConservativeGrid,
        &'a [(f64, f64)],
        &'a ConservativeGrid,
    );
    let pairs: Vec<PairCase<'_>> = vec![
        ("separable_rings", &g_o16, &pts_o16, &g_ll),
        ("separable_rings", &g_f16, &pts_f16, &g_ll_asc),
        ("separable_rings", &g_ll, &pts_ll, &g_o16),
        ("healpix_quadtree", &g_h8, &pts_h8, &g_hn16),
        ("sparse_csr", &g_h8, &pts_h8, &g_ll),
        ("sparse_csr", &g_o16, &pts_o16, &g_hn16),
        ("sparse_csr", &g_h8, &pts_h8, &g_h6),
    ];

    for (pair_idx, (expected_engine, src_g, src_pts, tgt_g)) in pairs.iter().enumerate() {
        let src_g = *src_g;
        let tgt_g = *tgt_g;
        let plan = Conservative2ndPlan::build(src_g, tgt_g).unwrap();
        assert_eq!(plan.engine_name(), *expected_engine);

        let a_src = grid_cell_areas(src_g).unwrap();
        let a_tgt = grid_cell_areas(tgt_g).unwrap();

        // Constant field reproduction
        let c_val = 4.375_f64;
        let f_const = vec![c_val; src_g.npoints()];
        for limiter in [SlopeLimiter::BarthJespersen, SlopeLimiter::None] {
            let out_c = apply_conservative_2nd_single_with_mode(
                &f_const,
                src_g,
                tgt_g,
                None,
                limiter,
                MissingValueMode::Renormalize,
            )
            .unwrap();
            for &v in &out_c {
                assert!(
                    (v - c_val).abs() < 1.0e-13,
                    "const mismatch on {expected_engine} ({limiter:?}): {v}"
                );
            }
        }

        // Smooth field global integral conservation (< 1e-13) with AND without limiter
        let f_sm = smooth_field(src_pts);
        let src_int: f64 = f_sm.iter().zip(&a_src).map(|(v, a)| v * a).sum();
        for limiter in [SlopeLimiter::BarthJespersen, SlopeLimiter::None] {
            let out = apply_conservative_2nd_single_with_mode(
                &f_sm,
                src_g,
                tgt_g,
                None,
                limiter,
                MissingValueMode::Renormalize,
            )
            .unwrap();
            let tgt_int: f64 = out.iter().zip(&a_tgt).map(|(v, a)| v * a).sum();
            let rel_err = (tgt_int - src_int).abs() / src_int.abs();
            assert!(
                rel_err < 1.0e-13,
                "conservation leak on pair #{pair_idx} {expected_engine} ({limiter:?}): rel_err={rel_err}"
            );
        }

        // Positivity & no-new-extrema under BarthJespersen on steep non-negative field
        let f_pos: Vec<f64> = src_pts
            .iter()
            .map(|&(lat, lon)| {
                let d = (lat - 0.3).hypot(lon - 1.0);
                if d < 0.6 {
                    ((0.6 - d) / 0.6).powi(2) * 10.0
                } else {
                    0.0
                }
            })
            .collect();
        let pos_min = f_pos.iter().copied().fold(f64::INFINITY, f64::min);
        let pos_max = f_pos.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let out_pos = apply_conservative_2nd_single_with_mode(
            &f_pos,
            src_g,
            tgt_g,
            None,
            SlopeLimiter::BarthJespersen,
            MissingValueMode::Renormalize,
        )
        .unwrap();
        let out_pos_1 = apply_conservative_single(&f_pos, src_g, tgt_g, None).unwrap();
        let tgt_pos_1: f64 = out_pos_1.iter().zip(&a_tgt).map(|(v, a)| v * a).sum();
        let tgt_pos_int: f64 = out_pos.iter().zip(&a_tgt).map(|(v, a)| v * a).sum();
        let src_pos_int: f64 = f_pos.iter().zip(&a_src).map(|(v, a)| v * a).sum();
        let pos_rel = (tgt_pos_int - src_pos_int).abs() / src_pos_int.abs();
        let pos_rel_1 = (tgt_pos_1 - src_pos_int).abs() / src_pos_int.abs();
        assert!(
            pos_rel < 1.0e-13,
            "positivity field conservation leak on pair #{pair_idx} {expected_engine}: rel={pos_rel}, rel_1st={pos_rel_1}, src_int={src_pos_int}, tgt_int={tgt_pos_int}"
        );
        for &v in &out_pos {
            assert!(
                v >= pos_min - 1.0e-14 && v <= pos_max + 1.0e-14,
                "BarthJespersen overshoot on {expected_engine}: v={v} not in [{pos_min}, {pos_max}]"
            );
        }
    }

    // Batch f32 + MissingValueMode check
    let batch_f32: Vec<f32> = pts_o16
        .iter()
        .chain(pts_o16.iter())
        .map(|&(lat, lon)| (2.0 + lat.cos() * lon.cos()) as f32)
        .collect();
    let mut batch_nan = batch_f32.clone();
    batch_nan[0] = f32::NAN;
    let out_b = apply_conservative_2nd_batch_with_mode(
        &batch_nan,
        2,
        &g_o16,
        &g_ll,
        None,
        SlopeLimiter::BarthJespersen,
        MissingValueMode::MissingIfAny,
    )
    .unwrap();
    assert_eq!(out_b.len(), 2 * g_ll.npoints());
    assert!(out_b[..g_ll.npoints()].iter().any(|v| v.is_nan()));
    assert!(out_b[g_ll.npoints()..].iter().all(|v| v.is_finite()));
    assert!(!global_conservative_2nd_cache().is_empty());
}

#[test]
fn test_conservative_2nd_second_order_convergence_on_spherical_harmonic() {
    use crate::{apply_conservative_2nd_single_with_mode, SlopeLimiter};

    let _cache_guard = lock_global_cache_shared();

    let (tgt_g, tgt_pts) = {
        let dlat = PI / 72.0;
        let lats: Vec<f64> = (0..72)
            .map(|r| 0.5 * PI - (r as f64 + 0.5) * dlat)
            .collect();
        let dlon = 2.0 * PI / 144.0;
        let lons: Vec<f64> = (0..144).map(|c| (c as f64 + 0.5) * dlon).collect();
        let mut pts = Vec::with_capacity(72 * 144);
        for &lat in &lats {
            for &lon in &lons {
                pts.push((lat, lon));
            }
        }
        (
            ConservativeGrid::RegularLatLon {
                lats_rad: lats,
                lons_rad: lons,
                lat_bounds_rad: None,
                lon_bounds_rad: None,
            },
            pts,
        )
    };
    let field_fn = |lat: f64, lon: f64| -> f64 {
        lat.cos().powi(2) * (2.0 * lon).cos() + 0.7 * lat.sin() * lat.cos() * lon.sin() + 1.5
    };
    let truth: Vec<f64> = tgt_pts.iter().map(|&(la, lo)| field_fn(la, lo)).collect();

    let mut errs_1st = Vec::new();
    let mut errs_2nd = Vec::new();
    for n in [16_usize, 32, 64] {
        let nlat = n;
        let nlon = 2 * n;
        let dlat = PI / (nlat as f64);
        let lats: Vec<f64> = (0..nlat)
            .map(|r| 0.5 * PI - (r as f64 + 0.5) * dlat)
            .collect();
        let dlon = 2.0 * PI / (nlon as f64);
        let lons: Vec<f64> = (0..nlon).map(|c| (c as f64 + 0.5) * dlon).collect();
        let mut src_vals = Vec::with_capacity(nlat * nlon);
        for &lat in &lats {
            for &lon in &lons {
                src_vals.push(field_fn(lat, lon));
            }
        }
        let src_g = ConservativeGrid::RegularLatLon {
            lats_rad: lats,
            lons_rad: lons,
            lat_bounds_rad: None,
            lon_bounds_rad: None,
        };
        let o1 = apply_conservative_single(&src_vals, &src_g, &tgt_g, None).unwrap();
        let o2 = apply_conservative_2nd_single_with_mode(
            &src_vals,
            &src_g,
            &tgt_g,
            None,
            SlopeLimiter::BarthJespersen,
            MissingValueMode::Renormalize,
        )
        .unwrap();
        let rmse = |v: &[f64]| -> f64 {
            let s: f64 = v.iter().zip(&truth).map(|(a, b)| (a - b).powi(2)).sum();
            (s / (v.len() as f64)).sqrt()
        };
        errs_1st.push(rmse(&o1));
        errs_2nd.push(rmse(&o2));
    }

    let order_1st = (errs_1st[0] / errs_1st[1]).log2();
    let order_2nd = (errs_2nd[0] / errs_2nd[1]).log2();
    assert!(
        order_2nd > 1.75 && order_2nd > order_1st + 0.4,
        "expected ~O(h^2) >> ~O(h^1): order_1st={order_1st:.2}, order_2nd={order_2nd:.2}, errs_1st={errs_1st:?}, errs_2nd={errs_2nd:?}"
    );
    assert!(errs_2nd[2] < errs_1st[2] * 0.25);
}

#[test]
fn test_poly2d_overflow_cold_heap_fallback() {
    use crate::conservative::{clip_poly_to_convex_quad_area, Quad2D};

    let unit_sq = Quad2D {
        pts: [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
        len: 4,
    };

    // Case 1: >64 subject vertices triggers cold heap fallback on entry (`sn > 64`).
    let n_verts = 80_usize;
    let r = 0.4_f64;
    let poly_80: Vec<[f64; 2]> = (0..n_verts)
        .map(|k| {
            let theta = 2.0 * std::f64::consts::PI * (k as f64) / (n_verts as f64);
            [0.5 + r * theta.cos(), 0.5 + r * theta.sin()]
        })
        .collect();
    let expected_80 =
        0.5 * (n_verts as f64) * r * r * (2.0 * std::f64::consts::PI / (n_verts as f64)).sin();
    let area_80 = clip_poly_to_convex_quad_area::<64, _>(&poly_80, &unit_sq, 0.0);
    assert!(
        (area_80 - expected_80).abs() < 1e-12 && area_80 > 0.0,
        "expected {expected_80}, got {area_80}"
    );

    // Case 2: 4-vertex rotated square clipped against `[0, 1]^2` yields an 8-gon,
    // overflowing `N = 4` mid-clip and spilling via `clip_halfplane_checked`.
    let diamond = [(0.5, -0.2), (1.2, 0.5), (0.5, 1.2), (-0.2, 0.5)];
    let area_diamond = clip_poly_to_convex_quad_area::<4, _>(&diamond, &unit_sq, 0.0);
    let area_diamond_stack = clip_poly_to_convex_quad_area::<12, _>(&diamond, &unit_sq, 0.0);
    assert!(
        (area_diamond - area_diamond_stack).abs() < 1e-12 && area_diamond > 0.0,
        "mid-clip spill mismatch: heap={area_diamond}, stack={area_diamond_stack}"
    );
}

#[test]
fn runtime_config_tile_invariance_and_sync_cache_limits() {
    use crate::{apply_caas_filter_batch, cartesian_3d_to_uv, uv_to_cartesian_3d};
    use fullpos_core::runtime_config;
    use std::sync::Mutex;

    static RUNTIME_CFG_MUTEX: Mutex<()> = Mutex::new(());
    let _mtx_guard = RUNTIME_CFG_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
    let _rw_guard = crate::plan::RUNTIME_CONFIG_TEST_LOCK
        .write()
        .unwrap_or_else(|e| e.into_inner());
    let _cache_guard = lock_global_cache_exclusive();

    struct RestoreGuard;
    impl Drop for RestoreGuard {
        fn drop(&mut self) {
            let _ = runtime_config::reset_runtime_config();
            sync_cache_limits();
            clear_caches();
        }
    }
    let _restore = RestoreGuard;

    // 1. Verify sync_cache_limits shrinks an already-initialized global cache immediately.
    clear_caches();
    let spec = GaussianGridSpec::octahedral(8).unwrap();
    let src_lats = nonuniform_desc_lats_rad(8);
    let tgt_lats_1d = synthetic_desc_lats_rad(10);
    let tgt_lons_1d = regular_lons_rad(20);
    let (tlats, tlons) = meshgrid(&tgt_lats_1d, &tgt_lons_1d);
    for k in 0..4_usize {
        let shifted: Vec<f64> = tlons.iter().map(|&l| l + (k as f64) * 0.002).collect();
        let _ = global_horizontal_cache()
            .get_or_build_regular(
                spec.clone(),
                &src_lats,
                &tlats,
                &shifted,
                InterpolationMethod::Bilinear,
                MonotonicMode::Off,
            )
            .unwrap();
    }
    assert_eq!(global_horizontal_cache().counts().0, 4);

    let mut cfg = runtime_config::snapshot();
    cfg.horizontal_plan_cache_size = 2;
    runtime_config::set_runtime_config(cfg).unwrap();
    sync_cache_limits();
    assert_eq!(global_horizontal_cache().counts().0, 2);

    // 2. Verify horizontal_target_tile_size invariance on unstructured target (> PAR_WORK_THRESHOLD).
    let n_tgt = 17_000_usize;
    let u_lats: Vec<f64> = (0..n_tgt)
        .map(|i| -1.2 + 2.4 * ((i as f64) / ((n_tgt - 1) as f64)))
        .collect();
    let u_lons: Vec<f64> = (0..n_tgt)
        .map(|i| 2.0 * PI * ((i % 180) as f64) / 180.0)
        .collect();
    let src_vals: Vec<f64> = (0..spec.npoints).map(|i| (i as f64) * 0.01).collect();

    cfg.horizontal_target_tile_size = 64;
    runtime_config::set_runtime_config(cfg).unwrap();
    let out_small_tile = horizontal_regular_kernel(
        &src_vals,
        spec.clone(),
        &src_lats,
        &u_lats,
        &u_lons,
        InterpolationMethod::Bilinear,
        MonotonicMode::Off,
    )
    .unwrap();
    clear_caches();

    cfg.horizontal_target_tile_size = 8_192;
    runtime_config::set_runtime_config(cfg).unwrap();
    let out_large_tile = horizontal_regular_kernel(
        &src_vals,
        spec,
        &src_lats,
        &u_lats,
        &u_lons,
        InterpolationMethod::Bilinear,
        MonotonicMode::Off,
    )
    .unwrap();
    assert_eq!(out_small_tile, out_large_tile);

    // 3. Verify fct_l1_subtile invariance across <= 64 stack fast path and > 64 hoisted Vec path.
    let n_pts = 17_000_usize;
    let caas_in: Vec<f64> = (0..n_pts)
        .map(|i| -0.05 + 1.1 * ((i % 97) as f64) / 96.0)
        .collect();
    cfg.fct_l1_subtile = 16;
    runtime_config::set_runtime_config(cfg).unwrap();
    let caas_16 = apply_caas_filter_batch(
        &caas_in,
        1,
        n_pts,
        None,
        None,
        None,
        false,
        Some(0.0),
        Some(1.0),
    )
    .unwrap();

    cfg.fct_l1_subtile = 128;
    runtime_config::set_runtime_config(cfg).unwrap();
    let caas_128 = apply_caas_filter_batch(
        &caas_in,
        1,
        n_pts,
        None,
        None,
        None,
        false,
        Some(0.0),
        Some(1.0),
    )
    .unwrap();
    for (a, b) in caas_16.iter().zip(&caas_128) {
        assert!((a - b).abs() <= 1e-14, "CAAS subtile mismatch: {a} vs {b}");
    }

    // 4. Verify vector_tile_size invariance across <= 2048 stack path and > 2048 preallocated Vec path.
    let nfields = 2_usize;
    let v_pts = 9_000_usize;
    let v_lats: Vec<f64> = (0..v_pts)
        .map(|i| -1.1 + 2.2 * ((i as f64) / ((v_pts - 1) as f64)))
        .collect();
    let v_lons: Vec<f64> = (0..v_pts)
        .map(|i| 2.0 * PI * ((i % 360) as f64) / 360.0)
        .collect();
    let u_in: Vec<f64> = (0..(nfields * v_pts))
        .map(|i| ((i % 41) as f64) * 0.25 - 5.0)
        .collect();
    let v_in: Vec<f64> = (0..(nfields * v_pts))
        .map(|i| ((i % 29) as f64) * 0.3 - 4.0)
        .collect();

    cfg.vector_tile_size = 128;
    runtime_config::set_runtime_config(cfg).unwrap();
    let (vx_128, vy_128, vz_128) =
        uv_to_cartesian_3d(&u_in, &v_in, &v_lats, &v_lons, nfields).unwrap();
    let (u_back_128, v_back_128) =
        cartesian_3d_to_uv(&vx_128, &vy_128, &vz_128, &v_lats, &v_lons, nfields).unwrap();

    cfg.vector_tile_size = 4_096;
    runtime_config::set_runtime_config(cfg).unwrap();
    let (vx_4096, vy_4096, vz_4096) =
        uv_to_cartesian_3d(&u_in, &v_in, &v_lats, &v_lons, nfields).unwrap();
    let (u_back_4096, v_back_4096) =
        cartesian_3d_to_uv(&vx_4096, &vy_4096, &vz_4096, &v_lats, &v_lons, nfields).unwrap();

    assert_eq!(vx_128, vx_4096);
    assert_eq!(vy_128, vy_4096);
    assert_eq!(vz_128, vz_4096);
    assert_eq!(u_back_128, u_back_4096);
    assert_eq!(v_back_128, v_back_4096);
}

#[test]
fn masked_across_pole_fallback_selects_true_closest_candidate() {
    // Source grid: 2 rings at +89 deg and +87 deg, nlon = 8 (step = 45 deg).
    let spec = GaussianGridSpec::regular(2, 8).unwrap();
    let src_lats = [89.0_f64.to_radians(), 87.0_f64.to_radians()];
    // Target point at (89.5 deg N, 0 deg E):
    // - Across the North Pole (89 deg N, 180 deg E, col=4 on row 0): spherical distance = 1.5 deg!
    // - Same-side equatorward (87 deg N, 0 deg E, col=0 on row 1): spherical distance = 2.5 deg!
    // Previously `shift_pi` used `dlon = pi * cos(lat)` which inflated (89, 180) and picked (87, 0).
    let mut src = vec![999.0_f64; 16];
    src[4] = 111.0; // (89 N, 180 E) across pole -> closest (1.5 deg)
    src[8] = 222.0; // (87 N, 0 E) same meridian -> farther (2.5 deg)
    let mut mask = vec![false; 16];
    mask[4] = true;
    mask[8] = true;

    let out = horizontal_masked_kernel_for_grid(
        &src,
        SourceRowGrid::from(spec),
        &src_lats,
        &[89.5_f64.to_radians()],
        &[0.0_f64],
        InterpolationMethod::Bilinear,
        MonotonicMode::Off,
        1,
        MaskedApplyOptions {
            source_mask: Some(&mask),
            fallback_radius: 1,
            missing_mode: MissingValueMode::MissingIfAny,
            ..MaskedApplyOptions::default()
        },
    )
    .unwrap();
    assert_eq!(out[0], 111.0);
}

#[test]
fn horizontal_surface_constants_parity_validation_and_sensitivity() {
    use crate::{
        correct_surface_orography, correct_surface_orography_with_constants,
        diagnose_surface_achmt, diagnose_surface_achmt_with_constants, relative_humidity_from_q,
        relative_humidity_from_q_with_constants, saturation_specific_humidity,
        saturation_specific_humidity_with_constants, specific_humidity_from_rh,
        specific_humidity_from_rh_with_constants, AchmtOptions, HorizontalSurfaceConstants,
        OrographyCorrectionOptions,
    };
    use fullpos_core::ThermodynamicConstants;

    let def_sc = HorizontalSurfaceConstants::default();
    assert!(def_sc.is_default());
    assert!(def_sc.validate().is_ok());

    let mut invalid = def_sc;
    invalid.louis_b = -1.0;
    assert!(invalid.validate().is_err());
    invalid = def_sc;
    invalid.es_triple_point = 0.0;
    assert!(invalid.validate().is_err());
    invalid = def_sc;
    invalid.rtice_offset = -0.1;
    assert!(invalid.validate().is_err());

    // Exact default parity for scalar humidity helpers
    let qs_def = saturation_specific_humidity(285.0, 100_000.0, false);
    let qs_opt = saturation_specific_humidity_with_constants(
        285.0,
        100_000.0,
        false,
        Some(&ThermodynamicConstants::default()),
        Some(&def_sc),
    )
    .unwrap();
    assert_eq!(qs_def.to_bits(), qs_opt.to_bits());

    let rh_def = relative_humidity_from_q(285.0, 0.008, 100_000.0, false);
    let rh_opt = relative_humidity_from_q_with_constants(
        285.0,
        0.008,
        100_000.0,
        false,
        None,
        Some(&def_sc),
    )
    .unwrap();
    assert_eq!(rh_def.to_bits(), rh_opt.to_bits());

    let q_def = specific_humidity_from_rh(285.0, 0.65, 100_000.0, false);
    let q_opt = specific_humidity_from_rh_with_constants(
        285.0,
        0.65,
        100_000.0,
        false,
        None,
        Some(&def_sc),
    )
    .unwrap();
    assert_eq!(q_def.to_bits(), q_opt.to_bits());

    // Override sensitivity for es_triple_point & r3les
    let custom_sc = HorizontalSurfaceConstants {
        es_triple_point: 650.0,
        r3les: 17.6,
        louis_b: 7.0,
        louis_c: 6.0,
        louis_d: 6.5,
        von_karman: 0.41,
        ..def_sc
    };
    assert!(!custom_sc.is_default());
    let qs_cus = saturation_specific_humidity_with_constants(
        285.0,
        100_000.0,
        false,
        None,
        Some(&custom_sc),
    )
    .unwrap();
    assert_ne!(qs_cus, qs_def);

    // Bit-exact default parity + override sensitivity for correct_surface_orography
    let src_o = [1000.0_f64, 5000.0];
    let tgt_o = [2500.0_f64, 1500.0];
    let sp = [99_000.0_f64, 95_000.0];
    let t2m = [288.0_f64, 282.0];
    let ts = [289.0_f64, 283.0];
    let q2m = [0.011_f64, 0.009];
    let rh2m = [0.75_f64, 0.70];
    let orog_opts = OrographyCorrectionOptions::default();
    let orog_def = correct_surface_orography(
        &src_o,
        &tgt_o,
        Some(&sp),
        Some(&t2m),
        Some(&ts),
        Some(&q2m),
        Some(&rh2m),
        orog_opts,
    )
    .unwrap();
    let orog_opt = correct_surface_orography_with_constants(
        &src_o,
        &tgt_o,
        Some(&sp),
        Some(&t2m),
        Some(&ts),
        Some(&q2m),
        Some(&rh2m),
        orog_opts,
        Some(&ThermodynamicConstants::default()),
        Some(&def_sc),
    )
    .unwrap();
    assert_eq!(orog_def.sp, orog_opt.sp);
    assert_eq!(orog_def.q2m, orog_opt.q2m);

    let custom_tc = ThermodynamicConstants {
        g: 9.81,
        rd: 287.1,
        ..ThermodynamicConstants::default()
    };
    let orog_cus = correct_surface_orography_with_constants(
        &src_o,
        &tgt_o,
        Some(&sp),
        Some(&t2m),
        Some(&ts),
        Some(&q2m),
        Some(&rh2m),
        orog_opts,
        Some(&custom_tc),
        Some(&custom_sc),
    )
    .unwrap();
    assert_ne!(orog_cus.sp, orog_def.sp);
    assert_ne!(orog_cus.q2m, orog_def.q2m);

    // Bit-exact default parity + override sensitivity for diagnose_surface_achmt
    let achmt_opts = AchmtOptions::default();
    let achmt_def = diagnose_surface_achmt(
        &[285.0],
        &[0.007],
        &[4.0],
        &[2.0],
        &[289.0],
        &[0.010],
        &[0.05],
        &[0.01],
        Some(&[30.0]),
        Some(&[100_000.0]),
        achmt_opts,
    )
    .unwrap();
    let achmt_opt = diagnose_surface_achmt_with_constants(
        &[285.0],
        &[0.007],
        &[4.0],
        &[2.0],
        &[289.0],
        &[0.010],
        &[0.05],
        &[0.01],
        Some(&[30.0]),
        Some(&[100_000.0]),
        achmt_opts,
        None,
        Some(&def_sc),
    )
    .unwrap();
    assert_eq!(achmt_def.t2m, achmt_opt.t2m);
    assert_eq!(achmt_def.u10m, achmt_opt.u10m);

    let achmt_cus = diagnose_surface_achmt_with_constants(
        &[285.0],
        &[0.007],
        &[4.0],
        &[2.0],
        &[289.0],
        &[0.010],
        &[0.05],
        &[0.01],
        Some(&[30.0]),
        Some(&[100_000.0]),
        achmt_opts,
        Some(&custom_tc),
        Some(&custom_sc),
    )
    .unwrap();
    assert_ne!(achmt_cus.t2m, achmt_def.t2m);
    assert_ne!(achmt_cus.u10m, achmt_def.u10m);

    for (dzl, dps) in [
        (-1.0, 101_325.0),
        (0.0, 101_325.0),
        (f64::NAN, 101_325.0),
        (10.0, -500.0),
        (10.0, 0.0),
        (10.0, f64::INFINITY),
    ] {
        let mut bad_opts = achmt_opts;
        bad_opts.default_z_low = dzl;
        bad_opts.default_p_surf = dps;
        let err = diagnose_surface_achmt_with_constants(
            &[285.0],
            &[0.007],
            &[4.0],
            &[2.0],
            &[289.0],
            &[0.010],
            &[0.05],
            &[0.01],
            None,
            None,
            bad_opts,
            None,
            None,
        )
        .unwrap_err();
        assert!(matches!(
            err,
            fullpos_core::FullposError::InvalidArgument(_)
        ));
    }
}

#[test]
fn issue_438_halo_and_regular_nan_targets_polar_nearest_and_csr() {
    use crate::weights::{apply_csr_batch, apply_quadratic12_monotonic_stencil_batch};

    let spec = GaussianGridSpec::regular(4, 16).unwrap();
    let grid = SourceRowGrid::from(spec.clone());
    let src_lats: Vec<f64> = (0..grid.nlat)
        .map(|r| (75.0 - 20.0 * r as f64).to_radians())
        .collect();
    let src_vals: Vec<f64> = (1..=grid.npoints).map(|i| i as f64).collect();
    let src_f32: Vec<f32> = src_vals.iter().map(|&v| v as f32).collect();

    // 1. HaloHorizontalPlan (Nearest & Average) on Unstructured + Separable with NaN/Inf targets
    let u_lats = [0.0_f64, f64::NAN, 0.2, f64::INFINITY];
    let u_lons = [0.0_f64, 0.0, f64::NAN, f64::NEG_INFINITY];
    let s_lats = [
        10.0_f64.to_radians(),
        10.0_f64.to_radians(),
        f64::NAN,
        f64::NAN,
    ];
    let s_lons = [0.0_f64, f64::NAN, 0.0, f64::NAN];

    for (case_lats, case_lons, expected_finite) in [
        (&u_lats[..], &u_lons[..], [true, false, false, false]),
        (&s_lats[..], &s_lons[..], [true, false, false, false]),
    ] {
        for (method, kslwide) in [
            (InterpolationMethod::Nearest, 1_usize),
            (InterpolationMethod::Average, 1_usize),
            (InterpolationMethod::Average, 2_usize),
        ] {
            let plan = HaloHorizontalPlan::build_for_grid(
                grid.clone(),
                &src_lats,
                case_lats,
                case_lons,
                method,
                kslwide,
            )
            .unwrap();
            let out64 = plan.apply_single(&src_vals).unwrap();
            let out32 = plan.apply_single(&src_f32).unwrap();
            let csr = plan.to_csr().unwrap();
            assert!(csr.weights.iter().all(|w| w.is_finite()));
            let csr_out = apply_csr_batch(
                &csr.row_ptr,
                &csr.col_idx,
                &csr.weights,
                grid.npoints,
                &src_vals,
                1,
                None,
                MissingValueMode::MissingIfAny,
            )
            .unwrap();
            for i in 0..case_lats.len() {
                if expected_finite[i] {
                    assert!(out64[i].is_finite() && out32[i].is_finite());
                    assert!((out64[i] - csr_out[i]).abs() < 1e-12);
                    assert!(csr.row_ptr[i + 1] > csr.row_ptr[i]);
                } else {
                    assert!(out64[i].is_nan() && out32[i].is_nan() && csr_out[i].is_nan());
                    assert_eq!(csr.row_ptr[i], csr.row_ptr[i + 1]);
                }
            }
        }
    }

    // 2. Separable PolarNearest (±90°, NaN) under PolarMode::Legacy + RegularHorizontalPlan::to_csr()
    let pole_lats = [
        90.0_f64.to_radians(),
        90.0_f64.to_radians(),
        -90.0_f64.to_radians(),
        -90.0_f64.to_radians(),
        10.0_f64.to_radians(),
        10.0_f64.to_radians(),
    ];
    let pole_lons = [0.0_f64, f64::NAN, 0.0, f64::NAN, 0.0, f64::NAN];
    for (method, mono) in [
        (InterpolationMethod::Bilinear, MonotonicMode::Off),
        (InterpolationMethod::Quadratic12, MonotonicMode::Off),
        (InterpolationMethod::Quadratic12, MonotonicMode::Clamp4Point),
    ] {
        let plan = RegularHorizontalPlan::build_for_grid_with_polar_mode(
            grid.clone(),
            &src_lats,
            &pole_lats,
            &pole_lons,
            method,
            mono,
            PolarMode::Legacy,
        )
        .unwrap();
        assert!(plan.is_separable());
        let out = plan.apply_single(&src_vals).unwrap();
        assert!(out[0].is_finite() && out[2].is_finite() && out[4].is_finite());
        assert!(out[1].is_nan() && out[3].is_nan() && out[5].is_nan());

        if mono == MonotonicMode::Off {
            let csr = plan.to_csr().unwrap();
            assert!(csr.weights.iter().all(|w| w.is_finite()));
            let csr_out = apply_csr_batch(
                &csr.row_ptr,
                &csr.col_idx,
                &csr.weights,
                grid.npoints,
                &src_vals,
                1,
                None,
                MissingValueMode::MissingIfAny,
            )
            .unwrap();
            for i in [0, 2, 4] {
                assert!((out[i] - csr_out[i]).abs() < 1e-12);
                assert!(csr.row_ptr[i + 1] > csr.row_ptr[i]);
            }
            for i in [1, 3, 5] {
                assert!(csr_out[i].is_nan());
                assert_eq!(csr.row_ptr[i], csr.row_ptr[i + 1]);
            }
        } else {
            let (n_tgt, n_src, col_idx, weights) = plan.extract_quadratic12_stencil().unwrap();
            assert_eq!(n_tgt, pole_lats.len());
            assert!(weights.iter().all(|w| w.is_finite()));
            let st_out = apply_quadratic12_monotonic_stencil_batch(
                &col_idx,
                &weights,
                n_src,
                &src_vals,
                1,
                None,
                MissingValueMode::MissingIfAny,
            )
            .unwrap();
            for i in [0, 2, 4] {
                assert!((out[i] - st_out[i]).abs() < 1e-12);
            }
            for i in [1, 3, 5] {
                assert!(st_out[i].is_nan());
            }
        }
    }

    // 3. UnstructuredQuadratic12 & UnstructuredBilinear NaN targets -> zero NaN CSR weights
    for (method, mono) in [
        (InterpolationMethod::Bilinear, MonotonicMode::Off),
        (InterpolationMethod::Quadratic12, MonotonicMode::Off),
        (InterpolationMethod::Quadratic12, MonotonicMode::Clamp4Point),
    ] {
        let plan = RegularHorizontalPlan::build_for_grid_with_polar_mode(
            grid.clone(),
            &src_lats,
            &u_lats,
            &u_lons,
            method,
            mono,
            PolarMode::Legacy,
        )
        .unwrap();
        assert!(!plan.is_separable());
        let out = plan.apply_single(&src_vals).unwrap();
        assert!(out[0].is_finite() && out[1].is_nan() && out[2].is_nan() && out[3].is_nan());
        if mono == MonotonicMode::Off {
            let csr = plan.to_csr().unwrap();
            assert!(csr.weights.iter().all(|w| w.is_finite()));
            assert!(csr.row_ptr[1] > csr.row_ptr[0]);
            for i in 1..4 {
                assert_eq!(csr.row_ptr[i], csr.row_ptr[i + 1]);
            }
        } else {
            let (_, n_src, col_idx, weights) = plan.extract_quadratic12_stencil().unwrap();
            assert!(weights.iter().all(|w| w.is_finite()));
            let st_out = apply_quadratic12_monotonic_stencil_batch(
                &col_idx,
                &weights,
                n_src,
                &src_vals,
                1,
                None,
                MissingValueMode::MissingIfAny,
            )
            .unwrap();
            assert!(st_out[0].is_finite());
            assert!(st_out[1].is_nan() && st_out[2].is_nan() && st_out[3].is_nan());
        }
    }
}

#[test]
fn test_digest256_cache_key_sensitivity_all_four_caches() {
    use std::sync::Arc;

    use fullpos_core::{HealpixGridSpec, HealpixOrder};

    use crate::{FeConnectivity, FeMesh, HealpixPlanCache, NablaGrid, NablaPlanCache};

    let src_grid = SourceRowGrid::from_nloen(vec![16; 8]).unwrap();
    let src_lats: Vec<f64> = (0..8)
        .map(|i| std::f64::consts::FRAC_PI_2 - ((i as f64 + 0.5) / 8.0) * std::f64::consts::PI)
        .collect();
    let tgt_lats = vec![0.4_f64, 0.4, -0.3, -0.3];
    let tgt_lons = vec![0.2_f64, 1.5, 0.2, 1.5];

    let mut tgt_lats_flip = tgt_lats.clone();
    tgt_lats_flip[2] = f64::from_bits(tgt_lats_flip[2].to_bits() ^ 1);
    let mut tgt_lons_flip = tgt_lons.clone();
    tgt_lons_flip[1] = f64::from_bits(tgt_lons_flip[1].to_bits() ^ 1);
    let mut src_lats_flip = src_lats.clone();
    src_lats_flip[3] = f64::from_bits(src_lats_flip[3].to_bits() ^ 1);
    let mut tgt_lats_swap = tgt_lats.clone();
    let mut tgt_lons_swap = tgt_lons.clone();
    tgt_lats_swap.swap(0, 3);
    tgt_lons_swap.swap(0, 3);

    // 1. HorizontalPlanCache (regular & halo)
    let hcache = HorizontalPlanCache::new();
    let reg_base = hcache
        .get_or_build_regular_for_grid_with_polar_mode(
            src_grid.clone(),
            &src_lats,
            &tgt_lats,
            &tgt_lons,
            InterpolationMethod::Bilinear,
            MonotonicMode::Off,
            PolarMode::Legacy,
        )
        .unwrap();
    let reg_hit = hcache
        .get_or_build_regular_for_grid_with_polar_mode(
            src_grid.clone(),
            &src_lats,
            &tgt_lats,
            &tgt_lons,
            InterpolationMethod::Bilinear,
            MonotonicMode::Off,
            PolarMode::Legacy,
        )
        .unwrap();
    assert!(Arc::ptr_eq(&reg_base, &reg_hit));

    // Single-bit flips & swapped coordinate pairs must miss
    for (sl, tl, to) in [
        (&src_lats_flip, &tgt_lats, &tgt_lons),
        (&src_lats, &tgt_lats_flip, &tgt_lons),
        (&src_lats, &tgt_lats, &tgt_lons_flip),
        (&src_lats, &tgt_lats_swap, &tgt_lons_swap),
    ] {
        let p = hcache
            .get_or_build_regular_for_grid_with_polar_mode(
                src_grid.clone(),
                sl,
                tl,
                to,
                InterpolationMethod::Bilinear,
                MonotonicMode::Off,
                PolarMode::Legacy,
            )
            .unwrap();
        assert!(!Arc::ptr_eq(&reg_base, &p));
    }
    // Option changes must miss
    let reg_polar = hcache
        .get_or_build_regular_for_grid_with_polar_mode(
            src_grid.clone(),
            &src_lats,
            &tgt_lats,
            &tgt_lons,
            InterpolationMethod::Bilinear,
            MonotonicMode::Off,
            PolarMode::Slextpol,
        )
        .unwrap();
    assert!(!Arc::ptr_eq(&reg_base, &reg_polar));
    let reg_quad = hcache
        .get_or_build_regular_for_grid_with_polar_mode(
            src_grid.clone(),
            &src_lats,
            &tgt_lats,
            &tgt_lons,
            InterpolationMethod::Quadratic12,
            MonotonicMode::Clamp4Point,
            PolarMode::Legacy,
        )
        .unwrap();
    assert!(!Arc::ptr_eq(&reg_base, &reg_quad));

    // Halo cache
    let halo_base = hcache
        .get_or_build_halo_for_grid(
            src_grid.clone(),
            &src_lats,
            &tgt_lats,
            &tgt_lons,
            InterpolationMethod::Nearest,
            1,
        )
        .unwrap();
    let halo_hit = hcache
        .get_or_build_halo_for_grid(
            src_grid.clone(),
            &src_lats,
            &tgt_lats,
            &tgt_lons,
            InterpolationMethod::Nearest,
            1,
        )
        .unwrap();
    assert!(Arc::ptr_eq(&halo_base, &halo_hit));
    let halo_flip = hcache
        .get_or_build_halo_for_grid(
            src_grid.clone(),
            &src_lats,
            &tgt_lats_flip,
            &tgt_lons,
            InterpolationMethod::Nearest,
            1,
        )
        .unwrap();
    assert!(!Arc::ptr_eq(&halo_base, &halo_flip));
    let halo_wide = hcache
        .get_or_build_halo_for_grid(
            src_grid.clone(),
            &src_lats,
            &tgt_lats,
            &tgt_lons,
            InterpolationMethod::Nearest,
            2,
        )
        .unwrap();
    assert!(!Arc::ptr_eq(&halo_base, &halo_wide));

    // 2. MaskedPlanCache
    let mcache = MaskedPlanCache::new();
    let m_base = mcache
        .get_or_build_for_grid(
            src_grid.clone(),
            &src_lats,
            &tgt_lats,
            &tgt_lons,
            InterpolationMethod::Nearest,
            MonotonicMode::Off,
            1,
        )
        .unwrap();
    let m_hit = mcache
        .get_or_build_for_grid(
            src_grid.clone(),
            &src_lats,
            &tgt_lats,
            &tgt_lons,
            InterpolationMethod::Nearest,
            MonotonicMode::Off,
            1,
        )
        .unwrap();
    assert!(Arc::ptr_eq(&m_base, &m_hit));
    let m_flip = mcache
        .get_or_build_for_grid(
            src_grid.clone(),
            &src_lats,
            &tgt_lats,
            &tgt_lons_flip,
            InterpolationMethod::Nearest,
            MonotonicMode::Off,
            1,
        )
        .unwrap();
    assert!(!Arc::ptr_eq(&m_base, &m_flip));
    let m_swap = mcache
        .get_or_build_for_grid(
            src_grid.clone(),
            &src_lats,
            &tgt_lats_swap,
            &tgt_lons_swap,
            InterpolationMethod::Nearest,
            MonotonicMode::Off,
            1,
        )
        .unwrap();
    assert!(!Arc::ptr_eq(&m_base, &m_swap));
    let m_opt = mcache
        .get_or_build_for_grid(
            src_grid.clone(),
            &src_lats,
            &tgt_lats,
            &tgt_lons,
            InterpolationMethod::Nearest,
            MonotonicMode::Off,
            2,
        )
        .unwrap();
    assert!(!Arc::ptr_eq(&m_base, &m_opt));

    // 3. HealpixPlanCache
    let hp_ring = HealpixGridSpec::new(4, HealpixOrder::Ring).unwrap();
    let hp_nested = HealpixGridSpec::new(4, HealpixOrder::Nested).unwrap();
    let hpcache = HealpixPlanCache::new();
    let hp_base = hpcache
        .get_or_build(hp_ring, &tgt_lats, &tgt_lons, HealpixInterpMethod::Bilinear)
        .unwrap();
    let hp_hit = hpcache
        .get_or_build(hp_ring, &tgt_lats, &tgt_lons, HealpixInterpMethod::Bilinear)
        .unwrap();
    assert!(Arc::ptr_eq(&hp_base, &hp_hit));
    let hp_flip = hpcache
        .get_or_build(
            hp_ring,
            &tgt_lats_flip,
            &tgt_lons,
            HealpixInterpMethod::Bilinear,
        )
        .unwrap();
    assert!(!Arc::ptr_eq(&hp_base, &hp_flip));
    let hp_swap = hpcache
        .get_or_build(
            hp_ring,
            &tgt_lats_swap,
            &tgt_lons_swap,
            HealpixInterpMethod::Bilinear,
        )
        .unwrap();
    assert!(!Arc::ptr_eq(&hp_base, &hp_swap));
    let hp_ord = hpcache
        .get_or_build(
            hp_nested,
            &tgt_lats,
            &tgt_lons,
            HealpixInterpMethod::Bilinear,
        )
        .unwrap();
    assert!(!Arc::ptr_eq(&hp_base, &hp_ord));
    let hp_near = hpcache
        .get_or_build(hp_ring, &tgt_lats, &tgt_lons, HealpixInterpMethod::Nearest)
        .unwrap();
    assert!(!Arc::ptr_eq(&hp_base, &hp_near));

    // 4. NablaPlanCache (curvilinear bit-flip/swap/options + unstructured mesh connectivity)
    let ncache = NablaPlanCache::new();
    let ny = 4_usize;
    let nx = 6_usize;
    let mut clats = Vec::with_capacity(ny * nx);
    let mut clons = Vec::with_capacity(ny * nx);
    for r in 0..ny {
        let lat = 0.6 - (r as f64) * 0.4;
        for c in 0..nx {
            let lon = (c as f64) * (std::f64::consts::TAU / nx as f64);
            clats.push(lat);
            clons.push(lon);
        }
    }
    let curv_base = NablaGrid::Curvilinear {
        lats_rad: clats.clone(),
        lons_rad: clons.clone(),
        ny,
        nx,
        periodic_x: true,
        tripolar_north: false,
    };
    let n_base = ncache.get_or_build(&curv_base).unwrap();
    let n_hit = ncache.get_or_build(&curv_base).unwrap();
    assert!(Arc::ptr_eq(&n_base, &n_hit));

    let mut clats_flip = clats.clone();
    clats_flip[5] = f64::from_bits(clats_flip[5].to_bits() ^ 1);
    let curv_flip = NablaGrid::Curvilinear {
        lats_rad: clats_flip,
        lons_rad: clons.clone(),
        ny,
        nx,
        periodic_x: true,
        tripolar_north: false,
    };
    assert!(!Arc::ptr_eq(
        &n_base,
        &ncache.get_or_build(&curv_flip).unwrap()
    ));

    let mut clats_swap = clats.clone();
    let mut clons_swap = clons.clone();
    clats_swap.swap(1, 2);
    clons_swap.swap(1, 2);
    let curv_swap = NablaGrid::Curvilinear {
        lats_rad: clats_swap,
        lons_rad: clons_swap,
        ny,
        nx,
        periodic_x: true,
        tripolar_north: false,
    };
    assert!(!Arc::ptr_eq(
        &n_base,
        &ncache.get_or_build(&curv_swap).unwrap()
    ));

    let curv_opt = NablaGrid::Curvilinear {
        lats_rad: clats,
        lons_rad: clons,
        ny,
        nx,
        periodic_x: false,
        tripolar_north: false,
    };
    assert!(!Arc::ptr_eq(
        &n_base,
        &ncache.get_or_build(&curv_opt).unwrap()
    ));

    // UnstructuredMesh connectivity mutations (Triangles, Quads, Mixed)
    let mesh_lats = vec![0.0, 0.0, 0.5, 0.5, -0.5];
    let mesh_lons = vec![0.0, 0.5, 0.5, 0.0, 0.25];
    let tri_a = NablaGrid::UnstructuredMesh(FeMesh {
        lats_rad: mesh_lats.clone(),
        lons_rad: mesh_lons.clone(),
        connectivity: FeConnectivity::Triangles(vec![[0, 1, 2], [0, 2, 3], [0, 4, 1]]),
    });
    let tri_b = NablaGrid::UnstructuredMesh(FeMesh {
        lats_rad: mesh_lats.clone(),
        lons_rad: mesh_lons.clone(),
        connectivity: FeConnectivity::Triangles(vec![[0, 1, 2], [0, 2, 3], [1, 4, 0]]),
    });
    let p_tri_a = ncache.get_or_build(&tri_a).unwrap();
    let p_tri_a_hit = ncache.get_or_build(&tri_a).unwrap();
    assert!(Arc::ptr_eq(&p_tri_a, &p_tri_a_hit));
    let p_tri_b = ncache.get_or_build(&tri_b).unwrap();
    assert!(!Arc::ptr_eq(&p_tri_a, &p_tri_b));

    let quad_a = NablaGrid::UnstructuredMesh(FeMesh {
        lats_rad: mesh_lats.clone(),
        lons_rad: mesh_lons.clone(),
        connectivity: FeConnectivity::Quads(vec![[0, 1, 2, 3]]),
    });
    let quad_b = NablaGrid::UnstructuredMesh(FeMesh {
        lats_rad: mesh_lats.clone(),
        lons_rad: mesh_lons.clone(),
        connectivity: FeConnectivity::Quads(vec![[0, 1, 3, 2]]),
    });
    assert_ne!(quad_a.digest256(), quad_b.digest256());

    let mixed_a = NablaGrid::UnstructuredMesh(FeMesh {
        lats_rad: mesh_lats.clone(),
        lons_rad: mesh_lons.clone(),
        connectivity: FeConnectivity::Mixed {
            offsets: vec![0, 3, 7],
            vertices: vec![0, 4, 1, 0, 1, 2, 3],
        },
    });
    let mixed_b = NablaGrid::UnstructuredMesh(FeMesh {
        lats_rad: mesh_lats,
        lons_rad: mesh_lons,
        connectivity: FeConnectivity::Mixed {
            offsets: vec![0, 3, 7],
            vertices: vec![0, 1, 4, 0, 1, 2, 3],
        },
    });
    assert_ne!(mixed_a.digest256(), mixed_b.digest256());
}

#[test]
fn healpix_exact_analytic_polar_cap_overlaps_all_builders() {
    let _cache_guard = lock_global_cache_shared();
    use crate::conservative::{
        healpix_pixel_overlap_area, healpix_ring_j_k_to_fij, HealpixAnalyticPixel,
    };
    use crate::conservative_2nd::{Conservative2ndPlan, SlopeLimiter};
    use crate::cubed_sphere::{
        build_cubed_sphere_conservative_csr, CubedSphereLayout, CubedSphereOrConservative,
        CubedSphereSpec,
    };
    use crate::weights::apply_csr_batch;

    // 1. Exact self-overlap area of every pixel (especially pole-touching) == pi / (3 * N^2).
    for ns in [1_usize, 2, 3, 5, 6, 7, 9, 12] {
        let hp = HealpixGridSpec::new(ns, HealpixOrder::Ring).unwrap();
        let expected = core::f64::consts::PI / (3.0 * (ns as f64) * (ns as f64));
        let ns_f = ns as f64;
        for j in 0..hp.nrings {
            let nr = hp.ring_nlon(j);
            for k_lon in 0..nr {
                let (face, ix, iy) = healpix_ring_j_k_to_fij(hp, j, k_lon);
                let pix = HealpixAnalyticPixel::from_fij(ns, face, ix, iy);
                let area = healpix_pixel_overlap_area(ns_f, &pix, ns_f, &pix, 0.0);
                let rel = (area - expected).abs() / expected;
                assert!(
                    rel < 1.0e-14,
                    "H{ns} ring={j} k={k_lon} self-overlap area={area} expected={expected} rel={rel}"
                );
            }
        }
    }

    // 2. Unit North & South polar ring conservation (< 1e-14) on conservative & conservative_2nd
    //    for integer refinements/coarsenings and arbitrary non-integer non-power-of-2 pairs.
    for &(ns_s, ns_t) in &[(3_usize, 6_usize), (6, 3), (3, 9), (6, 12), (3, 5), (5, 7)] {
        let s_hp = HealpixGridSpec::new(ns_s, HealpixOrder::Ring).unwrap();
        let t_hp = HealpixGridSpec::new(ns_t, HealpixOrder::Ring).unwrap();
        let s_grid = ConservativeGrid::Healpix(s_hp);
        let t_grid = ConservativeGrid::Healpix(t_hp);
        let plan1 = ConservativePlan::build(&s_grid, &t_grid).unwrap();
        let plan2 = Conservative2ndPlan::build(&s_grid, &t_grid).unwrap();

        let a_s = s_hp.pixel_area_sr();
        let a_t = t_hp.pixel_area_sr();

        for (label, indices) in [
            ("north_pole_ring", 0..4_usize),
            ("south_pole_ring", (s_hp.npoints - 4)..s_hp.npoints),
        ] {
            let mut src = vec![0.0_f64; s_hp.npoints];
            for idx in indices {
                src[idx] = 1.0;
            }
            let src_mass = src.iter().sum::<f64>() * a_s;

            let out1 = plan1.apply_batch(&src, 1, None).unwrap();
            let tgt_mass1 = out1.iter().sum::<f64>() * a_t;
            let rel1 = (tgt_mass1 - src_mass).abs() / src_mass;
            assert!(
                rel1 < 1.0e-14,
                "conservative H{ns_s}->H{ns_t} {label}: rel_err={rel1}"
            );

            // H3->H6 North polar ring: exactly 16 nonzero target pixels, all == 1.0, zero leakage!
            if ns_s == 3 && ns_t == 6 && label == "north_pole_ring" {
                let nz: Vec<usize> = out1
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &v)| (v > 1.0e-14).then_some(i))
                    .collect();
                assert_eq!(
                    nz.len(),
                    16,
                    "H3->H6 north polar ring should map to exactly 16 pixels, got {}",
                    nz.len()
                );
                for &i in &nz {
                    assert!(
                        (out1[i] - 1.0).abs() < 1.0e-14,
                        "H3->H6 child pixel {i} expected 1.0, got {}",
                        out1[i]
                    );
                }
            }

            for limiter in [SlopeLimiter::None, SlopeLimiter::BarthJespersen] {
                let out2 = plan2
                    .apply_batch_with_mode(&src, 1, None, limiter, MissingValueMode::MissingIfAll)
                    .unwrap();
                let tgt_mass2 = out2.iter().sum::<f64>() * a_t;
                let rel2 = (tgt_mass2 - src_mass).abs() / src_mass;
                assert!(
                    rel2 < 1.0e-14,
                    "conservative_2nd ({limiter:?}) H{ns_s}->H{ns_t} {label}: rel_err={rel2}"
                );
            }
        }
    }

    // 3. Healpix <-> CubedSphere exact polar conservation (< 1e-14) in both directions.
    for &(ns, cs_n) in &[(3_usize, 4_usize), (6, 8), (5, 6)] {
        let hp = HealpixGridSpec::new(ns, HealpixOrder::Ring).unwrap();
        let cs = CubedSphereSpec::new(cs_n, CubedSphereLayout::Equiangular, 1.0).unwrap();
        let cs_areas = cs.geometry().unwrap().cell_areas_m2;
        let hp_area = hp.pixel_area_sr();

        // HP -> CS
        let csr_hp_to_cs = build_cubed_sphere_conservative_csr(
            &CubedSphereOrConservative::Conservative(ConservativeGrid::Healpix(hp)),
            &CubedSphereOrConservative::CubedSphere(cs),
        )
        .unwrap();
        let mut src_hp = vec![0.0_f64; hp.npoints];
        for i in 0..4 {
            src_hp[i] = 1.0;
            src_hp[hp.npoints - 1 - i] = 2.0;
        }
        let out_cs = apply_csr_batch(
            &csr_hp_to_cs.row_ptr,
            &csr_hp_to_cs.col_idx,
            &csr_hp_to_cs.weights,
            hp.npoints,
            &src_hp,
            1,
            None,
            MissingValueMode::MissingIfAll,
        )
        .unwrap();
        let m_src = src_hp.iter().sum::<f64>() * hp_area;
        let m_tgt: f64 = out_cs
            .iter()
            .zip(cs_areas.iter())
            .map(|(&v, &a)| v * a)
            .sum();
        let rel = (m_tgt - m_src).abs() / m_src;
        assert!(rel < 1.0e-13, "H{ns}->C{cs_n} conservation rel_err={rel}");

        // CS -> HP
        let csr_cs_to_hp = build_cubed_sphere_conservative_csr(
            &CubedSphereOrConservative::CubedSphere(cs),
            &CubedSphereOrConservative::Conservative(ConservativeGrid::Healpix(hp)),
        )
        .unwrap();
        let mut src_cs = vec![0.0_f64; cs.npoints()];
        for (idx, val) in src_cs.iter_mut().enumerate() {
            *val = 1.0 + ((idx % 7) as f64) * 0.25;
        }
        let out_hp = apply_csr_batch(
            &csr_cs_to_hp.row_ptr,
            &csr_cs_to_hp.col_idx,
            &csr_cs_to_hp.weights,
            cs.npoints(),
            &src_cs,
            1,
            None,
            MissingValueMode::MissingIfAll,
        )
        .unwrap();
        let m_src2: f64 = src_cs
            .iter()
            .zip(cs_areas.iter())
            .map(|(&v, &a)| v * a)
            .sum();
        let m_tgt2 = out_hp.iter().sum::<f64>() * hp_area;
        let rel2 = (m_tgt2 - m_src2).abs() / m_src2;
        assert!(rel2 < 1.0e-13, "C{cs_n}->H{ns} conservation rel_err={rel2}");
    }
}

#[test]
fn masked_horizontal_honors_polar_mode_legacy_and_fallback() {
    let spec = GaussianGridSpec::regular(8, 16).unwrap();
    let src_grid = SourceRowGrid::from(spec.clone());
    let src_lats: Vec<f64> = (0..8)
        .map(|i| (80.0 - 160.0 * (i as f64) / 7.0).to_radians())
        .collect();
    let nsrc = src_grid.npoints;

    let mut f0 = vec![0.0_f64; nsrc];
    let mut f1 = vec![0.0_f64; nsrc];
    for i in 0..nsrc {
        f0[i] = 270.0 + ((i % 13) as f64) * 2.5;
        f1[i] = 260.0 + ((i % 11) as f64) * 3.0;
    }
    let mut batch = Vec::with_capacity(2 * nsrc);
    let mut f0_nan = f0.clone();
    f0_nan[0] = f64::NAN;
    f0_nan[20] = f64::NAN;
    batch.extend_from_slice(&f0_nan);
    batch.extend_from_slice(&f1);

    // Separable target grid spanning poles
    let tlat_1d: Vec<f64> = [-90.0_f64, -60.0, 0.0, 60.0, 90.0]
        .iter()
        .map(|d| d.to_radians())
        .collect();
    let tlon_1d: Vec<f64> = (0..6).map(|i| (i as f64 * 60.0).to_radians()).collect();
    let mut sep_lats = Vec::new();
    let mut sep_lons = Vec::new();
    for &la in &tlat_1d {
        for &lo in &tlon_1d {
            sep_lats.push(la);
            sep_lons.push(lo);
        }
    }

    // Scattered unstructured target points near poles
    let scat_lats: Vec<f64> = [89.0_f64, 82.0, 15.0, -82.0, -89.0]
        .iter()
        .map(|d| d.to_radians())
        .collect();
    let scat_lons: Vec<f64> = [10.0_f64, 75.0, 140.0, 210.0, 305.0]
        .iter()
        .map(|d| d.to_radians())
        .collect();

    for (tgt_lats, tgt_lons, label) in [
        (&sep_lats, &sep_lons, "separable"),
        (&scat_lats, &scat_lons, "unstructured"),
    ] {
        for (method, mono) in [
            (InterpolationMethod::Bilinear, MonotonicMode::Off),
            (InterpolationMethod::Quadratic12, MonotonicMode::Off),
            (InterpolationMethod::Quadratic12, MonotonicMode::Clamp4Point),
        ] {
            for mode in [crate::PolarMode::Legacy, crate::PolarMode::Slextpol] {
                let ref_f1 = crate::horizontal_regular_kernel_for_grid_with_polar_mode(
                    &f1,
                    src_grid.clone(),
                    &src_lats,
                    tgt_lats,
                    tgt_lons,
                    method,
                    mono,
                    mode,
                )
                .unwrap();
                let got =
                    crate::horizontal_masked_kernel_batch_field_major_for_grid_with_polar_mode(
                        &batch,
                        2,
                        src_grid.clone(),
                        &src_lats,
                        tgt_lats,
                        tgt_lons,
                        method,
                        mono,
                        1,
                        mode,
                        MaskedApplyOptions {
                            fallback_radius: 2,
                            missing_mode: MissingValueMode::Renormalize,
                            ..MaskedApplyOptions::default()
                        },
                    )
                    .unwrap();
                let ntgt = tgt_lats.len();
                for j in 0..ntgt {
                    assert!(
                        (got[ntgt + j] - ref_f1[j]).abs() <= 1.0e-11,
                        "{label} {method:?}/{mono:?}/{mode:?} mismatch at {j}: got={} ref={}",
                        got[ntgt + j],
                        ref_f1[j]
                    );
                }
                // Masked polar cell in f0_nan[0] (North Pole, 80°N) must resolve finitely with fallback_radius=2
                assert!(
                    got[..ntgt].iter().all(|v| v.is_finite()),
                    "{label} {method:?}/{mono:?}/{mode:?} fallback failed on masked field"
                );
                if mode == crate::PolarMode::Legacy {
                    let got_no_fb =
                        crate::horizontal_masked_kernel_batch_field_major_for_grid_with_polar_mode(
                            &batch,
                            2,
                            src_grid.clone(),
                            &src_lats,
                            tgt_lats,
                            tgt_lons,
                            method,
                            mono,
                            1,
                            mode,
                            MaskedApplyOptions {
                                fallback_radius: 0,
                                missing_mode: MissingValueMode::Renormalize,
                                ..MaskedApplyOptions::default()
                            },
                        )
                        .unwrap();
                    let np_idx = if label == "separable" { 24 } else { 0 };
                    assert!(
                        got_no_fb[np_idx].is_nan(),
                        "{label} {method:?}/{mono:?} expected NaN at masked North Pole without fallback, got {}",
                        got_no_fb[np_idx]
                    );
                }
            }
        }
    }
}
