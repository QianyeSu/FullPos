//! Pure-Rust ECMWF OpenIFS CY49R1 FULLPOS atmospheric physics crate.
//!
//! Built directly on [`fullpos_core`] and `rayon` with zero Python/PyO3 dependencies.

#![forbid(unsafe_code)]

pub mod aerosol;
pub mod aerosol_deposition;
pub mod cloud_optics;
pub mod clouds_fog;
pub mod concrete;
pub mod convection;
pub mod eddy_diffusivity;
pub mod execution;
pub mod gravity_wave;
pub mod land_surface;
pub mod mcica;
pub mod meteofrance_diag;
pub mod moist_thermo;
pub mod pbl;
pub mod radiation_microphysics;
pub mod supersat;
pub mod surface_blending;
pub mod surface_layer;
pub mod turbulence_edr;

pub use cloud_optics::{
    diagnose_ac_cloud_model2_batch, diagnose_ac_cloud_model2_batch_with_constants,
    diagnose_ac_cloud_model_batch, diagnose_ac_cloud_model_batch_with_constants,
    Acraneb2CloudOpticsBatch, Acraneb2CloudOpticsConstants, AcranebCloudOpticsBatch,
    AcranebCloudOpticsConstants,
};
pub use concrete::*;
pub use execution::{capabilities, eval_pointwise_tiled, PhysicsCapabilities};
pub use fullpos_core::ThermodynamicConstants;
pub use mcica::{
    diagnose_mcica_clouds_batch, diagnose_mcica_generator_batch, tabulate_mcica_xcw,
    tabulate_mcica_xcw_with_constants, EcRandomStream, McicaBatch, McicaConstants, McicaXcwTable,
};
pub use meteofrance_diag::{
    diagnose_dprecips_xfu_batch, diagnose_dprecips_xfu_batch_with_constants,
    diagnose_hydrometeor_visibility_batch, diagnose_hydrometeor_visibility_batch_with_constants,
    MeteoFrancePrecipConstants, MeteoFranceVisibilityConstants, PrecipXfuStat,
};
pub use turbulence_edr::{
    convert_cat_index_batch_f64, convert_cat_index_with_weights, diagnose_multilayer_edr_batch_f64,
    diagnose_upper_level_edr_batch_f64, multilayer_pressure_weights, CatIndexCurve,
    DiagTurbClimatology, DiagTurbResolution, LowLevelWindInput, MultiLayerCatIndices,
    MultiLayerEdrBatch, MultiLayerEdrConstants, PressureLevels, UpperConvectiveGwdInput,
    UpperF3dInput, UpperGradKinematicsInput, UpperLevelEdrBatch, UpperLevelEdrConstants,
};

#[cfg(test)]
mod tests {
    use fullpos_core::precision::PAR_WORK_THRESHOLD;
    use fullpos_core::thermo_constants::{
        resolve_custom_thermo, use_default_thermo, DefaultThermo, ThermoConstSource,
    };

    use super::aerosol::{AerosolExtinctionModel, ZeroAerosolExtinction};
    use super::clouds_fog::{CloudOverlapScheme, VisibilityThresholds};
    use super::convection::ConvectionDiagConfig;
    use super::execution::{capabilities, eval_pointwise_tiled};
    use super::gravity_wave::GravityWaveConfig;
    use super::moist_thermo::{
        fodlew, fodlew_with_constants, fodqs, fodqs_with_constants, foealfa,
        foealfa_with_constants, foew, foew_with_constants, folh, folh_with_constants, foqs,
        foqs_with_constants, saturation_state_with_constants, saturation_vapor_pressure,
        saturation_vapor_pressure_with_constants, SaturationState,
    };
    use super::pbl::PblHeightConfig;
    use super::surface_layer::{FluxSignConvention, MoninObukhovState};
    use super::ThermodynamicConstants;

    #[test]
    fn capabilities_reports_physics_modules_and_precisions() {
        let caps = capabilities();
        assert_eq!(caps.crate_name, "fullpos-physics");
        assert_eq!(caps.openifs_cycle, "CY50R1");
        assert!(caps.enabled);
        assert_eq!(caps.precisions, &["float32", "float64"]);
        assert_eq!(
            caps.modules,
            &[
                "moist_thermo",
                "surface_layer",
                "pbl",
                "clouds_fog",
                "aerosol",
                "convection",
                "gravity_wave",
                "eddy_diffusivity",
                "radiation_microphysics",
                "surface_blending",
                "supersat",
                "land_surface",
                "aerosol_deposition",
                "cloud_optics",
                "mcica",
                "meteofrance_diag",
                "turbulence_edr",
            ]
        );
    }

    #[test]
    fn eval_pointwise_tiled_supports_f32_and_f64_across_thresholds() {
        let empty: Vec<f64> = eval_pointwise_tiled(0, |i| i as f64).unwrap();
        assert!(empty.is_empty());

        let small_f32: Vec<f32> = eval_pointwise_tiled(32, |i| (i as f64) * 0.5 + 1.0).unwrap();
        assert_eq!(small_f32.len(), 32);
        assert_eq!(small_f32[0], 1.0_f32);
        assert_eq!(small_f32[31], 16.5_f32);

        let large_n = PAR_WORK_THRESHOLD + 512;
        let large_f64: Vec<f64> =
            eval_pointwise_tiled(large_n, |i| (i as f64) * 2.0 - 3.0).unwrap();
        assert_eq!(large_f64.len(), large_n);
        assert_eq!(large_f64[0], -3.0);
        assert_eq!(large_f64[large_n - 1], ((large_n - 1) as f64) * 2.0 - 3.0);
    }

    #[test]
    fn moist_thermo_primitives_and_custom_constants_work() {
        let t = 268.16;
        let p = 85_000.0;
        let delta = 1.0 - foealfa(t);
        assert!(delta > 0.0 && delta < 1.0);

        let lh = folh(t, delta);
        let es = foew(t, delta);
        let pesp = es / p;
        let qs = foqs(pesp);
        let dlew = fodlew(t, delta);
        let dqs = fodqs(qs, pesp, dlew);
        let vp_mix = saturation_vapor_pressure(t, false);
        assert!(lh > 2.4e6);
        assert!(es > 0.0 && vp_mix > 0.0);
        assert!(qs > 0.0 && dqs > 0.0);

        let state = saturation_state_with_constants(t, p, delta, None).unwrap();
        assert_eq!(
            state,
            SaturationState {
                es,
                qs,
                dqs_dt: dqs,
            }
        );

        assert!(use_default_thermo(None));
        let default_custom = resolve_custom_thermo(None).unwrap();
        assert_eq!(default_custom.rd(), DefaultThermo.rd());

        let custom = ThermodynamicConstants::from_overrides_full(
            Some(288.0),
            Some(462.0),
            None,
            None,
            None,
            None,
            None,
            Some(2.501e6),
            Some(273.15),
            None,
        )
        .unwrap()
        .with_standard_surface_pressure(101_325.0)
        .unwrap();
        assert!(!use_default_thermo(Some(&custom)));
        assert!((custom.rkappa() - 288.0 / custom.cp_dry).abs() < 1.0e-15);

        let alpha_c = foealfa_with_constants(t, &custom);
        let delta_c = 1.0 - alpha_c;
        let lh_c = folh_with_constants(t, delta_c, &custom).unwrap();
        let es_c = foew_with_constants(t, delta_c, &custom).unwrap();
        let qs_c = foqs_with_constants(es_c / p, &custom).unwrap();
        let dlew_c = fodlew_with_constants(t, delta_c, &custom).unwrap();
        let dqs_c = fodqs_with_constants(qs_c, es_c / p, dlew_c, &custom).unwrap();
        let vp_c = saturation_vapor_pressure_with_constants(t, true, &custom);
        assert!(lh_c > 2.4e6 && vp_c > 0.0);

        let state_c = saturation_state_with_constants(t, p, delta_c, Some(&custom)).unwrap();
        assert_eq!(
            state_c,
            SaturationState {
                es: es_c,
                qs: qs_c,
                dqs_dt: dqs_c,
            }
        );
        assert!(saturation_state_with_constants(t, -1.0, 0.0, None).is_err());
    }

    #[test]
    fn domain_module_configs_and_traits_are_consistent() {
        assert_eq!(
            FluxSignConvention::default(),
            FluxSignConvention::EcmwfDownward
        );
        assert_eq!(FluxSignConvention::EcmwfDownward.from_ecmwf_sign(), 1.0);
        assert_eq!(FluxSignConvention::UpwardPositive.from_ecmwf_sign(), -1.0);

        let mo = MoninObukhovState {
            u_star: 0.35,
            w_star: 1.2,
            obukhov_length: -45.0,
            cd: 1.5e-3,
            ch: 1.2e-3,
            cq: 1.1e-3,
            psi_m: 0.4,
            psi_h: 0.6,
            z0m: 0.05,
            z0h: 0.005,
        };
        assert_eq!(mo.u_star, 0.35);
        assert_eq!(mo.w_star, 1.2);
        assert_eq!(mo.obukhov_length, -45.0);
        assert_eq!(mo.cd, 1.5e-3);
        assert_eq!(mo.ch, 1.2e-3);
        assert_eq!(mo.cq, 1.1e-3);
        assert_eq!(mo.psi_m, 0.4);
        assert_eq!(mo.psi_h, 0.6);
        assert_eq!(mo.z0m, 0.05);
        assert_eq!(mo.z0h, 0.005);

        let pbl = PblHeightConfig::default();
        assert_eq!(pbl.ri_crit, 0.25);
        assert_eq!(pbl.parcel_excess_k, 0.5);

        assert_eq!(
            CloudOverlapScheme::default(),
            CloudOverlapScheme::MaximumRandom
        );
        assert_ne!(CloudOverlapScheme::Maximum, CloudOverlapScheme::Random);
        let vis = VisibilityThresholds::default();
        assert_eq!(vis.dense_fog_m, 200.0);
        assert_eq!(vis.fog_m, 1000.0);
        assert_eq!(vis.mist_m, 10000.0);
        assert_eq!(vis.contrast_threshold, 0.02);

        let aero = ZeroAerosolExtinction;
        assert_eq!(aero.extinction_coeff(0.85, 1.0e-6), 0.0);

        let conv = ConvectionDiagConfig::default();
        assert_eq!(conv.entrainment_rate, 1.75e-3);
        assert_eq!(conv.cape_threshold_j_kg, 175.0);

        let gwd = GravityWaveConfig::default();
        assert!(gwd.include_non_orographic);
        assert_eq!(gwd.critical_froude, 0.40);
    }
}
