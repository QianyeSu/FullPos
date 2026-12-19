//! Property-based invariant suite for `fullpos-horizontal` using `proptest`.
//!
//! Uses `failure_persistence: None` so test runs never leave `proptest-regressions/`
//! files on disk. Set `PROPTEST_CASES` to scale case count (defaults to `32`).

use core::f64::consts::PI;

use fullpos_core::{GaussianGridSpec, HealpixGridSpec, HealpixOrder};
use fullpos_horizontal::{
    apply_conservative_single, grid_cell_areas, healpix_interpolate_single, horizontal_halo_kernel,
    horizontal_regular_kernel, ConservativeGrid, HealpixInterpMethod, InterpolationMethod,
    MonotonicMode,
};
use proptest::prelude::*;

fn prop_config() -> ProptestConfig {
    let cases = std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(32);
    ProptestConfig {
        cases,
        failure_persistence: None,
        ..ProptestConfig::default()
    }
}

fn desc_lats_rad(nlat: usize) -> Vec<f64> {
    (0..nlat)
        .map(|j| {
            let t = (j as f64 + 0.5) / (nlat as f64);
            (0.5 - t) * PI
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

proptest! {
    #![proptest_config(prop_config())]

    #[test]
    fn bilinear_and_nearest_preserve_constants_and_bounds(
        nlat_half in 4usize..10,
        tgt_nlat in 3usize..10,
        tgt_nlon in 4usize..12,
        lo in -100.0f64..100.0,
        span in 0.0f64..200.0,
        seed in 0u64..10_000,
    ) {
        let nlat = 2 * nlat_half;
        let nlon = 2 * nlat;
        let spec = GaussianGridSpec::regular(nlat, nlon).expect("valid regular grid");
        let src_lats = desc_lats_rad(nlat);
        let (tlats, tlons) = meshgrid(&desc_lats_rad(tgt_nlat), &regular_lons_rad(tgt_nlon));

        // Constant preservation
        let c_val = lo + 0.5 * span;
        let const_field = vec![c_val; spec.npoints];
        let out_c = horizontal_regular_kernel(
            &const_field,
            spec.clone(),
            &src_lats,
            &tlats,
            &tlons,
            InterpolationMethod::Bilinear,
            MonotonicMode::Off,
        )
        .expect("bilinear const");
        for &v in &out_c {
            prop_assert!((v - c_val).abs() <= 1.0e-11 * (1.0 + c_val.abs()));
        }

        // Boundedness for non-constant field
        let mut s = seed.wrapping_add(1);
        let field: Vec<f64> = (0..spec.npoints)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((s >> 33) as f64) / (u32::MAX as f64);
                lo + u * span
            })
            .collect();
        let hi = lo + span;
        let eps = 1.0e-10 * (1.0 + lo.abs() + hi.abs());
        let out_bilin = horizontal_regular_kernel(
            &field,
            spec.clone(),
            &src_lats,
            &tlats,
            &tlons,
            InterpolationMethod::Bilinear,
            MonotonicMode::Off,
        )
        .expect("regular bilinear interp");
        for &v in &out_bilin {
            prop_assert!(
                v.is_finite() && v >= lo - eps && v <= hi + eps,
                "bilinear v={v} not in [{lo}, {hi}]"
            );
        }
        let out_near = horizontal_halo_kernel(
            &field,
            spec,
            &src_lats,
            &tlats,
            &tlons,
            InterpolationMethod::Nearest,
            1,
        )
        .expect("halo nearest interp");
        for &v in &out_near {
            prop_assert!(
                v.is_finite() && v >= lo - eps && v <= hi + eps,
                "nearest v={v} not in [{lo}, {hi}]"
            );
        }
        let oct = GaussianGridSpec::octahedral(nlat).expect("valid oct");
        let oct_const = vec![c_val; oct.npoints];
        let out_oct = horizontal_halo_kernel(
            &oct_const,
            oct,
            &src_lats,
            &tlats,
            &tlons,
            InterpolationMethod::Average,
            1,
        )
        .expect("oct avg const");
        for &v in &out_oct {
            prop_assert!((v - c_val).abs() <= 1.0e-11 * (1.0 + c_val.abs()));
        }
    }

    #[test]
    fn conservative_regridding_preserves_constant_and_global_integral(
        src_half in 3usize..7,
        tgt_half in 3usize..7,
        val in -50.0f64..150.0,
        amp in 0.0f64..20.0,
    ) {
        let src_nlat = 2 * src_half;
        let src_nlon = 2 * src_nlat;
        let tgt_nlat = 2 * tgt_half;
        let tgt_nlon = 2 * tgt_nlat;
        let src_grid = ConservativeGrid::RegularLatLon {
            lats_rad: desc_lats_rad(src_nlat),
            lons_rad: regular_lons_rad(src_nlon),
            lat_bounds_rad: None,
            lon_bounds_rad: None,
        };
        let tgt_grid = ConservativeGrid::RegularLatLon {
            lats_rad: desc_lats_rad(tgt_nlat),
            lons_rad: regular_lons_rad(tgt_nlon),
            lat_bounds_rad: None,
            lon_bounds_rad: None,
        };

        let field: Vec<f64> = (0..src_nlat * src_nlon)
            .map(|i| val + amp * ((i as f64) * 0.41).sin())
            .collect();
        let out = apply_conservative_single(&field, &src_grid, &tgt_grid, None)
            .expect("conservative regrid");
        prop_assert_eq!(out.len(), tgt_nlat * tgt_nlon);
        prop_assert!(out.iter().all(|v| v.is_finite()));

        // Area-weighted integral check
        let src_areas = grid_cell_areas(&src_grid).expect("src areas");
        let tgt_areas = grid_cell_areas(&tgt_grid).expect("tgt areas");
        let src_int: f64 = field.iter().zip(src_areas.iter()).map(|(v, a)| v * a).sum();
        let tgt_int: f64 = out.iter().zip(tgt_areas.iter()).map(|(v, a)| v * a).sum();
        let scale = 1.0 + src_int.abs();
        prop_assert!(
            (src_int - tgt_int).abs() <= 1.0e-9 * scale,
            "src_int={src_int} tgt_int={tgt_int}"
        );
    }

    #[test]
    fn healpix_interp_constant_and_bounds(
        pow in 1u32..3,
        tgt_nlat in 3usize..8,
        tgt_nlon in 4usize..10,
        c in -20.0f64..100.0,
    ) {
        let nside = 1usize << pow;
        let spec = HealpixGridSpec::new(nside, HealpixOrder::Ring).expect("valid H");
        let (tlats, tlons) = meshgrid(&desc_lats_rad(tgt_nlat), &regular_lons_rad(tgt_nlon));
        let field = vec![c; spec.npoints];
        for method in [HealpixInterpMethod::Nearest, HealpixInterpMethod::Bilinear] {
            let out = healpix_interpolate_single(&field, spec, &tlats, &tlons, method)
                .expect("healpix interp");
            for &v in &out {
                prop_assert!((v - c).abs() <= 1.0e-11 * (1.0 + c.abs()));
            }
        }
    }

    #[test]
    fn horizontal_rejects_mismatched_lengths(
        extra in 1usize..8,
    ) {
        let spec = GaussianGridSpec::regular(8, 16).expect("valid grid");
        let src_lats = desc_lats_rad(8);
        let (tlats, tlons) = meshgrid(&desc_lats_rad(4), &regular_lons_rad(4));
        let bad = vec![0.0_f64; spec.npoints + extra];
        prop_assert!(horizontal_regular_kernel(
            &bad,
            spec,
            &src_lats,
            &tlats,
            &tlons,
            InterpolationMethod::Bilinear,
            MonotonicMode::Off,
        )
        .is_err());
    }
}
