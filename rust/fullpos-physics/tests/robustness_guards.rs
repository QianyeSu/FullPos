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
