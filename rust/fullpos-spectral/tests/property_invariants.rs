//! Property-based invariant suite for `fullpos-spectral` using `proptest`.
//!
//! Uses `failure_persistence: None` so test runs never leave `proptest-regressions/`
//! files on disk. Set `PROPTEST_CASES` to scale case count (defaults to `32`).

use fullpos_core::GaussianGridSpec;
use fullpos_spectral::mass_correction::{GpmasscorMode, MassCorrectionConstants};
use fullpos_spectral::SpectralPlan;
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

proptest! {
    #![proptest_config(prop_config())]

    #[test]
    fn spectral_roundtrip_synthesis_fit_regular_and_octahedral(
        trunc in 2usize..12,
        octahedral in any::<bool>(),
        seed in 0u64..10_000,
    ) {
        let nlat = (trunc + 2).next_multiple_of(2);
        let grid = if octahedral {
            GaussianGridSpec::octahedral(nlat).expect("valid octahedral grid")
        } else {
            GaussianGridSpec::regular(nlat, 2 * nlat).expect("valid regular grid")
        };
        let plan = SpectralPlan::build(grid, trunc).expect("valid spectral plan");
        let nspec2 = plan.geometry.nspec2;
        let mut coeffs = vec![0.0_f64; nspec2];
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut idx = 0usize;
        for m in 0..=trunc {
            for _n in m..=trunc {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let re = ((state >> 33) as f64 / (u32::MAX as f64) - 0.5) * 2.0;
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let im = if m == 0 {
                    0.0
                } else {
                    ((state >> 33) as f64 / (u32::MAX as f64) - 0.5) * 2.0
                };
                coeffs[idx] = re;
                coeffs[idx + 1] = im;
                idx += 2;
            }
        }
        let field = plan.synthesis(&coeffs, 1).expect("synthesis succeeds");
        prop_assert_eq!(field.len(), plan.geometry.grid.npoints);
        prop_assert!(field.iter().all(|v| v.is_finite()));
        let back = plan.fit(&field, 1).expect("fit succeeds");
        prop_assert_eq!(back.len(), nspec2);
        let mut max_err = 0.0_f64;
        for (a, b) in coeffs.iter().zip(back.iter()) {
            max_err = max_err.max((a - b).abs());
        }
        prop_assert!(
            max_err < 1.0e-10,
            "trunc={trunc} octahedral={octahedral} max_err={max_err}"
        );
    }

    #[test]
    fn spectral_gpmasscor_proportional_conserves_global_mass(
        trunc in 2usize..10,
        base_ps in 90_000.0f64..105_000.0,
        target_scale in 0.90f64..1.10,
        amp in 0.0f64..0.05,
    ) {
        let nlat = (trunc + 2).next_multiple_of(2);
        let grid = GaussianGridSpec::regular(nlat, 2 * nlat).expect("valid regular grid");
        let plan = SpectralPlan::build(grid, trunc).expect("valid plan");
        let npts = plan.geometry.grid.npoints;
        let lnsp: Vec<f64> = (0..npts)
            .map(|i| {
                let phase = (i as f64) * 0.37;
                (base_ps * (1.0 + amp * phase.sin())).ln()
            })
            .collect();
        let ps_old: Vec<f64> = lnsp.iter().map(|v| v.exp()).collect();
        let cur_mean = plan.grid_area_mean(&ps_old, 1).expect("mean")[0];
        let target_mass = cur_mean * target_scale;
        let res = plan
            .gpmasscor_surface_pressure(
                &lnsp,
                1,
                None,
                &[target_mass],
                None,
                GpmasscorMode::Proportional,
                &MassCorrectionConstants::default(),
            )
            .expect("gpmasscor proportional succeeds");
        let new_mean = plan.grid_area_mean(&res.ps_corrected, 1).expect("new mean")[0];
        let rel_err = (new_mean - target_mass).abs() / target_mass;
        prop_assert!(rel_err < 1.0e-12, "rel_err={rel_err}");
    }

    #[test]
    fn spectral_rejects_degenerate_shapes_cleanly(
        trunc in 2usize..8,
        bad_extra in 1usize..10,
    ) {
        let nlat = (trunc + 2).next_multiple_of(2);
        let grid = GaussianGridSpec::regular(nlat, 2 * nlat).expect("valid grid");
        let plan = SpectralPlan::build(grid, trunc).expect("valid plan");
        let bad_grid = vec![0.0_f64; plan.geometry.grid.npoints + bad_extra];
        prop_assert!(plan.fit(&bad_grid, 1).is_err());
        let bad_spec = vec![0.0_f64; plan.geometry.nspec2 + bad_extra];
        prop_assert!(plan.synthesis(&bad_spec, 1).is_err());
        prop_assert!(plan.vordiv_synthesis(&bad_spec, &bad_spec, 1).is_err());
    }
}
