//! Property-based invariant suite for `fullpos-physics` using `proptest`.
//!
//! Uses `failure_persistence: None` so test runs never leave `proptest-regressions/`
//! files on disk. Set `PROPTEST_CASES` to scale case count (defaults to `32`).

use fullpos_physics::clouds_fog::diagnose_icing_batch_with_constants;
use fullpos_physics::meteofrance_diag::{
    diagnose_hydrometeor_visibility_batch, MeteoFranceVisibilityConstants,
};
use fullpos_physics::moist_thermo::{
    foealfa, foew, foqs, satur_point, saturation_vapor_pressure, SaturFlag,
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

proptest! {
    #![proptest_config(prop_config())]

    #[test]
    fn hydrometeor_visibility_bounds_and_nan_safety(
        ncol in 0usize..64,
        rho_val in 0.2f64..1.6,
        qr_val in 0.0f64..5.0e-3,
        qi_val in 0.0f64..5.0e-3,
        qs_val in 0.0f64..5.0e-3,
        qg_val in 0.0f64..5.0e-3,
        inject_nan in any::<bool>(),
    ) {
        let rho = vec![rho_val; ncol];
        let mut qr = vec![qr_val; ncol];
        let qi = vec![qi_val; ncol];
        let qs = vec![qs_val; ncol];
        let qg = vec![qg_val; ncol];
        if inject_nan && ncol > 0 {
            qr[ncol / 2] = f64::NAN;
        }
        let vis = diagnose_hydrometeor_visibility_batch(&rho, &qr, &qi, &qs, &qg, None)
            .expect("visibility succeeds");
        prop_assert_eq!(vis.len(), ncol);
        let cfg = MeteoFranceVisibilityConstants::default();
        for (idx, &v) in vis.iter().enumerate() {
            if inject_nan && idx == ncol / 2 {
                prop_assert!(v.is_nan());
            } else {
                prop_assert!(
                    v.is_finite() && v >= cfg.visibility_min_m && v <= cfg.visibility_max_m,
                    "vis={v} outside [{}, {}]",
                    cfg.visibility_min_m,
                    cfg.visibility_max_m
                );
            }
        }
    }

    #[test]
    fn moist_thermo_saturation_bounds_and_monotonicity(
        t1 in 190.0f64..325.0,
        dt in 0.0f64..25.0,
        p in 5_000.0f64..105_000.0,
        water_only in any::<bool>(),
    ) {
        let t2 = (t1 + dt).min(335.0);
        let e1 = saturation_vapor_pressure(t1, water_only);
        let e2 = saturation_vapor_pressure(t2, water_only);
        prop_assert!(e1.is_finite() && e1 > 0.0);
        prop_assert!(e2 >= e1 * (1.0 - 1.0e-12));

        let delta = foealfa(t1);
        prop_assert!((0.0..=1.0).contains(&delta));
        let ew = foew(t1, delta);
        let qs = foqs(ew / p);
        prop_assert!(qs.is_finite() && qs >= 0.0);

        let sp_cloud = satur_point(p, t1, SaturFlag::Cloud, false, None);
        let sp_conv = satur_point(p, t1, SaturFlag::Convection, false, None);
        prop_assert!(sp_cloud.is_finite() && sp_cloud > 0.0);
        prop_assert!(sp_conv.is_finite() && sp_conv > 0.0);

        // NaN inputs never panic
        prop_assert!(satur_point(p, f64::NAN, SaturFlag::Cloud, false, None).is_nan());
        prop_assert!(satur_point(f64::NAN, t1, SaturFlag::Cloud, false, None).is_nan());
    }

    #[test]
    fn icing_index_bounds_and_mismatched_lengths(
        ncol in 0usize..48,
        t_k in 220.0f64..300.0,
        rh in 0.0f64..1.0,
        rh_in_percent in any::<bool>(),
    ) {
        let t = vec![t_k; ncol];
        let r = vec![if rh_in_percent { rh * 100.0 } else { rh }; ncol];
        let idx = diagnose_icing_batch_with_constants(&t, &r, rh_in_percent, None)
            .expect("icing diagnosis succeeds");
        prop_assert_eq!(idx.len(), ncol);
        for &v in &idx {
            prop_assert!(v.is_finite() && v >= 0.0);
        }
        if ncol > 0 {
            let bad = vec![t_k; ncol + 1];
            prop_assert!(diagnose_icing_batch_with_constants(&bad, &r, rh_in_percent, None).is_err());
        }
    }
}
