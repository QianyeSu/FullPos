//! Regression tests for panic-free validation, vertical-ordering guards and domain guards.

use fullpos_core::thermo::wind_gust_turbulent_term;
use fullpos_physics::aerosol::AerosolConstants;
use fullpos_physics::aerosol_deposition::{
    diagnose_drydep_season_landuse_batch_with_constants,
    diagnose_drydep_surface_resistance_batch_with_constants,
    diagnose_gas_dry_deposition_velocity_batch_with_constants, DryDepSeasonScheme,
    DryDepositionConstants, GasDryDepScheme, SurfResScheme,
};
use fullpos_physics::land_surface::diagnose_surface_gust_point;
use fullpos_physics::moist_thermo::wet_bulb_temperature_point;
use fullpos_physics::pbl::diagnose_layer_richardson_batch;
use fullpos_physics::supersat::diagnose_cloud_satadj_batch;

#[test]
fn aerosol_constants_reject_dust_roughness_above_clamp_ceiling() {
    let c = AerosolConstants {
        dust_z0s_m: 0.6,
        ..AerosolConstants::default()
    };
    assert!(c.validate().is_err());
    assert!(AerosolConstants::default().validate().is_ok());
}

#[test]
fn drydep_constants_reject_caps_below_unity() {
    for c in [
        DryDepositionConstants {
            gc_v2_rc_max: 0.5,
            ..DryDepositionConstants::default()
        },
        DryDepositionConstants {
            gc_v2_o3_water_max: 0.5,
            ..DryDepositionConstants::default()
        },
    ] {
        assert!(c.validate().is_err());
    }
    assert!(DryDepositionConstants::default().validate().is_ok());
}

#[test]
fn cloud_satadj_finite_extremes_do_not_panic() {
    let out = diagnose_cloud_satadj_batch::<f64>(
        &[1.0e-200],
        &[1.0e-300, 2.0e-300],
        &[1.0e200],
        &[1.0e-3],
        &[0.5],
        &[1.0e-4],
        &[0.0],
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        1,
        1,
        1.0e50,
        0,
        None,
    );
    assert!(out.is_ok());
}

#[test]
fn wind_gust_nan_stability_propagates() {
    assert!(wind_gust_turbulent_term(5.0, 0.3, f64::NAN, 2.0).is_nan());
    assert!(wind_gust_turbulent_term(5.0, 0.3, 1.0, 2.0).is_finite());
}

#[test]
fn surface_gust_ustar_cube_underflow_stays_finite() {
    let g = diagnose_surface_gust_point(1.0e-3, 1.0e-3, 1.0e-120, 5.0, 0.0).unwrap_or(f64::NAN);
    assert!(g.is_finite(), "gust = {g}");
    assert!(g >= 5.0);
}

#[test]
fn wet_bulb_non_positive_kelvin_is_nan() {
    assert!(wet_bulb_temperature_point(100_000.0, 0.0, 1.0e-3, None).is_nan());
    assert!(wet_bulb_temperature_point(100_000.0, -5.0, 1.0e-3, None).is_nan());
}

#[test]
fn layer_richardson_rejects_bottom_up_geopotential() {
    let nlev = 3;
    let ones = vec![1.0_f64; nlev];
    let bottom_up = [0.0, 1000.0, 2000.0];
    let err =
        diagnose_layer_richardson_batch(&ones, &ones, &ones, &ones, &bottom_up, nlev, 1, None);
    assert!(err.is_err());
    let top_down = [2000.0, 1000.0, 0.0];
    let ok = diagnose_layer_richardson_batch(&ones, &ones, &ones, &ones, &top_down, nlev, 1, None);
    assert!(ok.is_ok());
}

#[test]
fn drydep_invalid_tiles_and_ktiles_are_rejected_not_sentinel() {
    // Surface resistance with an out-of-range tile must error instead of returning -99999.9.
    let r = diagnose_drydep_surface_resistance_batch_with_constants::<f64>(
        &[290.0],
        &[300.0],
        &[100.0],
        &[11],
        &[11],
        &[4],
        "SO2",
        1.0e5,
        0.0,
        1.0,
        0.0,
        Some(&[1]),
        None,
        None,
        64.0,
        None,
        1,
        SurfResScheme::Wesely,
        None,
        None,
    );
    assert!(r.is_err());

    // Season/land-use with an invalid tile must error instead of returning (0, 0).
    let r = diagnose_drydep_season_landuse_batch_with_constants::<f64>(
        &[10.0],
        &[11],
        &[1],
        6,
        15,
        DryDepSeasonScheme::Wesely,
        None,
    );
    assert!(r.is_err());

    // More tiles than the IFS tile set must error.
    let ncol = 1;
    let ktiles = 11;
    let mut fracs = vec![0.0_f64; ktiles * ncol];
    fracs[0] = 1.0;
    let one = [1.0_f64];
    let r = diagnose_gas_dry_deposition_velocity_batch_with_constants::<f64>(
        &fracs,
        &[0.0],
        &[0.0],
        &[0.0],
        &[0.0],
        &[0.0],
        &[0],
        &[0],
        &[0.0],
        &[0.0],
        &[0.0],
        &one,
        &[0.0],
        &one,
        &one,
        None,
        None,
        6,
        "SO2",
        1.0e5,
        0.0,
        1.0,
        0.0,
        64.0,
        1,
        GasDryDepScheme::Wesely,
        ktiles,
        ncol,
        None,
        None,
    );
    assert!(r.is_err());
}

#[test]
fn geoschem_gas_drydep_accepts_ocean_zero_vegetation_types() {
    let ncol = 1;
    let ktiles = 10;
    let mut fracs = vec![0.0_f64; ktiles * ncol];
    fracs[0] = 1.0; // ocean
    let r = diagnose_gas_dry_deposition_velocity_batch_with_constants::<f64>(
        &fracs,
        &[0.0],
        &[0.0],
        &[0.0],
        &[0.0],
        &[0.0],
        &[0],
        &[0],
        &[0.0],
        &[0.0],
        &[0.0],
        &[288.0],
        &[300.0],
        &[0.01],
        &[0.3],
        Some(&[101_325.0]),
        Some(&[0.5]),
        6,
        "SO2",
        1.0e5,
        0.0,
        1.0,
        0.0,
        64.0,
        2,
        GasDryDepScheme::GeosChem,
        ktiles,
        ncol,
        None,
        None,
    );
    assert!(r.is_ok(), "{r:?}");
}

#[test]
fn multi_tile_top_down_validation_rejects_inverted_later_tile_column() {
    use fullpos_core::FullposError;
    use fullpos_physics::cloud_optics::{
        diagnose_ac_cloud_model_batch_with_constants, AcranebCloudOpticsConstants,
    };
    use fullpos_physics::radiation_microphysics::{
        diagnose_ice_effective_radius_batch, diagnose_liquid_effective_radius_batch,
        IceEffectiveRadiusScheme, LiquidEffectiveRadiusScheme,
    };
    use fullpos_physics::surface_blending::{
        diagnose_blending_wind_batch, diagnose_height_wind_batch, HeightTarget,
    };

    fn assert_top_down_err<T: std::fmt::Debug>(res: fullpos_core::Result<T>, field: &str) {
        let err = res.expect_err("expected inverted later-tile column to fail");
        match err {
            FullposError::InvalidArgument(msg) => {
                assert!(
                    msg.contains("expected top-down") && msg.contains(field),
                    "unexpected error message for {field}: {msg}"
                );
            }
            other => panic!("expected InvalidArgument for {field}, got {other:?}"),
        }
    }

    let nlev = 4;
    let ncol = 160; // Spans multiple STREAM_TILE_COLS (64) tiles.
    let bad_col = 137;
    let total = nlev * ncol;

    let mut geom = vec![0.0_f64; total];
    let mut p = vec![0.0_f64; total];
    let mut p_h = vec![0.0_f64; (nlev + 1) * ncol];
    for k in 0..nlev {
        for j in 0..ncol {
            geom[k * ncol + j] = ((nlev - k) as f64) * 1000.0;
            p[k * ncol + j] = 20_000.0 + (k as f64) * 20_000.0;
        }
    }
    for k in 0..=nlev {
        for j in 0..ncol {
            p_h[k * ncol + j] = 10_000.0 + (k as f64) * 20_000.0;
        }
    }
    // Invert vertical ordering only in a column in the 3rd tile.
    geom[2 * ncol + bad_col] = geom[1 * ncol + bad_col] + 500.0;
    p[2 * ncol + bad_col] = p[1 * ncol + bad_col] - 5000.0;

    let ones = vec![1.0_f64; total];
    let temps = vec![280.0_f64; total];
    let q = vec![0.005_f64; total];
    let zeros = vec![0.0_f64; total];
    let ones_col = vec![0.5_f64; ncol];

    assert_top_down_err(
        diagnose_layer_richardson_batch(&ones, &ones, &temps, &q, &geom, nlev, ncol, None),
        "geom",
    );
    assert_top_down_err(
        diagnose_height_wind_batch(
            &ones,
            &ones,
            &geom,
            HeightTarget::Scalar(100.0),
            nlev,
            ncol,
            None,
        ),
        "geopotential",
    );
    assert_top_down_err(
        diagnose_blending_wind_batch(
            &ones,
            &ones,
            &geom,
            HeightTarget::Scalar(100.0),
            None,
            None,
            nlev,
            ncol,
            None,
        ),
        "geopotential",
    );
    assert_top_down_err(
        diagnose_liquid_effective_radius_batch(
            &p,
            &temps,
            &zeros,
            &zeros,
            &zeros,
            &ones_col,
            None,
            None,
            None,
            nlev,
            ncol,
            LiquidEffectiveRadiusScheme::Martin,
        ),
        "pressure",
    );
    assert_top_down_err(
        diagnose_ice_effective_radius_batch(
            &p,
            &temps,
            &zeros,
            &zeros,
            &zeros,
            &ones_col,
            None,
            nlev,
            ncol,
            IceEffectiveRadiusScheme::SunRikus,
        ),
        "pressure",
    );
    let mut optics_cfg = AcranebCloudOpticsConstants::default();
    optics_cfg.lclsatur = false;
    assert_top_down_err(
        diagnose_ac_cloud_model_batch_with_constants(
            &ones,
            &zeros,
            &zeros,
            &zeros,
            &ones,
            &p,
            &temps,
            1.0e-6,
            nlev,
            ncol,
            None,
            Some(&optics_cfg),
        ),
        "paprsf",
    );
    assert_top_down_err(
        diagnose_cloud_satadj_batch(
            &p, &p_h, &temps, &q, &zeros, &zeros, &zeros, None, None, None, None, None, None, None,
            None, None, None, None, None, nlev, ncol, 60.0, 0, None,
        ),
        "p",
    );
}
