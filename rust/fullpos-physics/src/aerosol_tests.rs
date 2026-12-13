use super::*;
use crate::moist_thermo::MoistThermoConstants;
use fullpos_core::{FullposError, ThermodynamicConstants, PAR_WORK_THRESHOLD};

fn make_uniform_species(len: usize, val: f64) -> Vec<Vec<f64>> {
    vec![vec![val; len]; NUM_AERO_SPECIES]
}

fn as_species_slices(cols: &[Vec<f64>]) -> AerosolSpeciesSlices<'_, f64> {
    AerosolSpeciesSlices {
        ss1: &cols[0],
        ss2: &cols[1],
        ss3: &cols[2],
        dd1: &cols[3],
        dd2: &cols[4],
        dd3: &cols[5],
        om_phil: &cols[6],
        om_phob: &cols[7],
        bc_phil: &cols[8],
        bc_phob: &cols[9],
        su: &cols[10],
    }
}

fn to_f32_cols(cols: &[Vec<f64>]) -> Vec<Vec<f32>> {
    cols.iter()
        .map(|v| v.iter().map(|&x| x as f32).collect())
        .collect()
}

fn as_species_slices_f32(cols: &[Vec<f32>]) -> AerosolSpeciesSlices<'_, f32> {
    AerosolSpeciesSlices {
        ss1: &cols[0],
        ss2: &cols[1],
        ss3: &cols[2],
        dd1: &cols[3],
        dd2: &cols[4],
        dd3: &cols[5],
        om_phil: &cols[6],
        om_phob: &cols[7],
        bc_phil: &cols[8],
        bc_phob: &cols[9],
        su: &cols[10],
    }
}

#[test]
fn test_aerosol_constants_defaults_and_validation() {
    let def = AerosolConstants::default();
    assert!(def.is_default());
    assert!(def.validate().is_ok());

    let expected_dry_massfac = (2160.0_f64 / 1182.7_f64) / (1.988_f64 * 1.988_f64 * 1.988_f64);
    assert_eq!(def.rss_dry_massfac, expected_dry_massfac);
    assert_eq!(def.rss_rh80_massfac, 1.0);
    assert_eq!(def.om_hydrophobic_rh_idx, 2);
    assert_eq!(RRHTAB.len(), NUM_RH_BINS);
    assert_eq!(RSSGROWTH_RHTAB.len(), NUM_RH_BINS);
    assert_eq!(RSSDENS_RHTAB.len(), NUM_RH_BINS);

    let mut custom = def;
    custom.opt_scale_su = 1.25;
    assert!(!custom.is_default());
    assert!(custom.validate().is_ok());

    let mut invalid = def;
    invalid.rssflx_bin1 = -1.0e-9;
    assert!(matches!(
        invalid.validate(),
        Err(FullposError::InvalidArgument(_))
    ));

    invalid = def;
    invalid.om_hydrophobic_rh_idx = NUM_RH_BINS;
    assert!(matches!(
        invalid.validate(),
        Err(FullposError::InvalidArgument(_))
    ));

    invalid = def;
    invalid.epstau = 0.0;
    assert!(matches!(
        invalid.validate(),
        Err(FullposError::InvalidArgument(_))
    ));

    invalid = def;
    invalid.lake_threshold = 1.5;
    assert!(matches!(
        invalid.validate(),
        Err(FullposError::InvalidArgument(_))
    ));

    invalid = def;
    invalid.rss_dry_massfac = 0.0;
    assert!(matches!(
        invalid.validate(),
        Err(FullposError::InvalidArgument(_))
    ));
}

#[test]
fn test_hygroscopic_extinction_models() {
    let zero = ZeroAerosolExtinction;
    assert_eq!(zero.extinction_coeff(0.8, 1.0e-6), 0.0);

    let def_model = CamsHygroscopicExtinction::default();
    assert_eq!(def_model.extinction_coeff(0.5, 0.0), 0.0);
    assert_eq!(def_model.extinction_coeff(0.5, -1.0e-6), 0.0);
    assert!(def_model.extinction_coeff(0.5, f64::NAN).is_nan());
    assert!(def_model.extinction_coeff(f64::NAN, 1.0e-6).is_nan());

    let k_low = def_model.extinction_coeff(0.1, 1.0e-6);
    let k_mid = def_model.extinction_coeff(0.7, 1.0e-6);
    let k_high = def_model.extinction_coeff(0.95, 1.0e-6);
    assert!(k_low > 0.0);
    assert!(k_mid >= k_low);
    assert!(k_high >= k_mid);

    // Linear scaling with aerosol mass concentration.
    let k_double = def_model.extinction_coeff(0.7, 2.0e-6);
    assert!((k_double - 2.0 * k_mid).abs() <= 1.0e-15);

    let mix = CamsHygroscopicExtinction::cams_tropospheric_mix();
    let frac_sum: f64 = mix.species_fractions.iter().sum();
    assert!((frac_sum - 1.0).abs() < 1.0e-12);
    assert!(mix.extinction_coeff(0.8, 5.0e-7) > 0.0);

    let bad =
        CamsHygroscopicExtinction::new([-0.1; NUM_AERO_SPECIES], true, AerosolConstants::default());
    assert!(matches!(bad, Err(FullposError::InvalidArgument(_))));
}

#[test]
fn test_sea_salt_emissions_schemes_and_masks() {
    let wind10 = [12.0_f64, 12.0, 12.0, 12.0, 0.0];
    // Col 0: open ocean; Col 1: land; Col 2: lake; Col 3: sea ice; Col 4: calm ocean
    let lsm = [0.0, 0.8, 0.0, 0.0, 0.0];
    let lake_cover = [0.0, 0.0, 0.7, 0.0, 0.0];
    let sea_ice = [0.0, 0.0, 0.0, 1.0, 0.0];
    let sst = [295.0, 295.0, 295.0, 271.35, 295.0];
    let rh = [0.8, 0.8, 0.8, 0.8, 0.8];

    for scheme in [
        SeaSaltScheme::Gong,
        SeaSaltScheme::Grythe2014,
        SeaSaltScheme::Albert2016,
    ] {
        let out = diagnose_sea_salt_emission_batch(
            &wind10,
            &lsm,
            &lake_cover,
            &sea_ice,
            &sst,
            &rh,
            scheme,
        )
        .expect("sea salt emission should succeed");
        assert_eq!(out.len(), 3 * wind10.len());

        // Open ocean col 0 must emit across all 3 bins.
        assert!(out[0] > 0.0);
        assert!(out[wind10.len()] > 0.0);
        assert!(out[2 * wind10.len()] > 0.0);

        // Land, lake, and full sea-ice produce zero emission; calm wind is zero for Gong/Grythe
        // and strictly reduced (non-zero `(U10 + B)^2` intercept) for Albert2016.
        for bin in 0..3 {
            let base = bin * wind10.len();
            assert_eq!(out[base + 1], 0.0);
            assert_eq!(out[base + 2], 0.0);
            assert_eq!(out[base + 3], 0.0);
            if scheme == SeaSaltScheme::Albert2016 {
                assert!(out[base + 4] > 0.0 && out[base + 4] < out[base]);
            } else {
                assert_eq!(out[base + 4], 0.0);
            }
        }
    }

    // Empty input returns empty output.
    let empty: [f64; 0] = [];
    let res_empty = diagnose_sea_salt_emission_batch(
        &empty,
        &empty,
        &empty,
        &empty,
        &empty,
        &empty,
        SeaSaltScheme::Gong,
    )
    .expect("empty input ok");
    assert!(res_empty.is_empty());

    // Dimension mismatch fails cleanly.
    assert!(matches!(
        diagnose_sea_salt_emission_batch(
            &wind10[..3],
            &lsm,
            &lake_cover,
            &sea_ice,
            &sst,
            &rh,
            SeaSaltScheme::Gong
        ),
        Err(FullposError::DimensionMismatch { .. })
    ));

    // Custom constants & f32 parity.
    let mut aero = AerosolConstants::default();
    aero.opt_scale_ss = 2.0; // unrelated to emission
    aero.ssalt_wind_exp = 3.0;
    let out_custom = diagnose_sea_salt_emission_batch_with_constants(
        &wind10,
        &lsm,
        &lake_cover,
        &sea_ice,
        &sst,
        &rh,
        SeaSaltScheme::Gong,
        None,
        Some(&aero),
    )
    .expect("custom sea salt ok");
    let out_default = diagnose_sea_salt_emission_batch(
        &wind10,
        &lsm,
        &lake_cover,
        &sea_ice,
        &sst,
        &rh,
        SeaSaltScheme::Gong,
    )
    .unwrap();
    assert!(out_custom[0] < out_default[0]);

    let w32: Vec<f32> = wind10.iter().map(|&x| x as f32).collect();
    let l32: Vec<f32> = lsm.iter().map(|&x| x as f32).collect();
    let lk32: Vec<f32> = lake_cover.iter().map(|&x| x as f32).collect();
    let si32: Vec<f32> = sea_ice.iter().map(|&x| x as f32).collect();
    let sst32: Vec<f32> = sst.iter().map(|&x| x as f32).collect();
    let rh32: Vec<f32> = rh.iter().map(|&x| x as f32).collect();
    let out32 = diagnose_sea_salt_emission_batch(
        &w32,
        &l32,
        &lk32,
        &si32,
        &sst32,
        &rh32,
        SeaSaltScheme::Grythe2014,
    )
    .expect("f32 sea salt ok");
    assert_eq!(out32.len(), 3 * wind10.len());
    assert!(out32[0] > 0.0);
}

#[test]
fn test_dust_emission_potential_physics_and_validation() {
    // Col 0: dry bare soil above ~16.9 m/s threshold; Col 1: calm; Col 2: snow; Col 3: wet (~21.6 m/s threshold)
    let u_star = [0.6_f64, 0.05, 0.6, 0.6];
    let wind_gust = [19.5, 2.0, 19.5, 19.5];
    let bare_soil = [0.9, 0.9, 0.9, 0.9];
    let clay = [0.25, 0.25, 0.25, 0.25];
    let soil_moisture = [0.02, 0.02, 0.02, 0.45];
    let snow_depth = [0.0, 0.0, 0.1, 0.0];
    let z0m = [0.001, 0.001, 0.001, 0.001];
    let rho_air = [1.2, 1.2, 1.2, 1.2];

    let out = diagnose_dust_emission_potential_batch(
        &u_star,
        &wind_gust,
        &bare_soil,
        &clay,
        &soil_moisture,
        &snow_depth,
        &z0m,
        &rho_air,
    )
    .expect("dust emission ok");
    assert_eq!(out.len(), 3 * u_star.len());

    // Col 0 emits in all 3 dust bins.
    assert!(out[0] > 0.0);
    assert!(out[u_star.len()] > 0.0);
    assert!(out[2 * u_star.len()] > 0.0);
    // Coarse/medium vs fine flux monotonic check is positive; col 1..3 zeroed.
    for bin in 0..3 {
        let base = bin * u_star.len();
        assert_eq!(out[base + 1], 0.0);
        assert_eq!(out[base + 2], 0.0);
        assert_eq!(out[base + 3], 0.0);
    }

    // Custom saltation scaling doubles flux linearly.
    let mut aero = AerosolConstants::default();
    aero.dust_c_saltation *= 2.0;
    let out_2x = diagnose_dust_emission_potential_batch_with_constants(
        &u_star,
        &wind_gust,
        &bare_soil,
        &clay,
        &soil_moisture,
        &snow_depth,
        &z0m,
        &rho_air,
        None,
        Some(&aero),
    )
    .expect("custom dust ok");
    assert!((out_2x[0] - 2.0 * out[0]).abs() <= 1.0e-18);

    // Dimension mismatch rejected.
    assert!(matches!(
        diagnose_dust_emission_potential_batch(
            &u_star[..2],
            &wind_gust,
            &bare_soil,
            &clay,
            &soil_moisture,
            &snow_depth,
            &z0m,
            &rho_air,
        ),
        Err(FullposError::DimensionMismatch { .. })
    ));
}

#[test]
fn test_aerosol_optics_550nm_physics_and_normalizations() {
    let nlev = 3;
    let ncol = 2;
    let n = nlev * ncol;
    let p = vec![30_000.0, 30_000.0, 70_000.0, 70_000.0, 98_000.0, 98_000.0];
    let dp = vec![20_000.0; n];
    let t = vec![240.0, 240.0, 275.0, 275.0, 290.0, 290.0];
    let q = vec![1.0e-4, 2.0e-4, 3.0e-3, 6.0e-3, 6.0e-3, 1.2e-2];

    let cols = make_uniform_species(n, 1.0e-8);
    let optics_rh80 = diagnose_aerosol_optics_550nm_batch(
        &p,
        &dp,
        &t,
        &q,
        as_species_slices(&cols),
        nlev,
        ncol,
        true,
    )
    .expect("550nm optics rh80 ok");

    assert_eq!(optics_rh80.extinction_m1.len(), n);
    assert_eq!(optics_rh80.aod_550.len(), n);
    assert_eq!(optics_rh80.ssa_550.len(), n);
    assert_eq!(optics_rh80.asymmetry_550.len(), n);
    assert_eq!(optics_rh80.total_aod_550.len(), ncol);

    for k in 0..nlev {
        for j in 0..ncol {
            let idx = k * ncol + j;
            assert!(optics_rh80.aod_550[idx] > 0.0);
            assert!(optics_rh80.extinction_m1[idx] > 0.0);
            assert!(optics_rh80.ssa_550[idx] > 0.0 && optics_rh80.ssa_550[idx] <= 1.0);
            assert!(optics_rh80.asymmetry_550[idx] > 0.0 && optics_rh80.asymmetry_550[idx] < 1.0);
        }
    }

    // Column total AOD equals sum over levels.
    for j in 0..ncol {
        let col_sum: f64 = (0..nlev).map(|k| optics_rh80.aod_550[k * ncol + j]).sum();
        assert!((optics_rh80.total_aod_550[j] - col_sum).abs() <= 1.0e-14);
    }

    // ss_rh80_flag=false scales sea-salt mass by 1/rss_dry_massfac (~4.3x) -> higher AOD.
    let optics_dry = diagnose_aerosol_optics_550nm_batch(
        &p,
        &dp,
        &t,
        &q,
        as_species_slices(&cols),
        nlev,
        ncol,
        false,
    )
    .expect("550nm optics dry ok");
    assert!(optics_dry.total_aod_550[0] > optics_rh80.total_aod_550[0]);

    // Zero-MMR aerosol hits CY49R1 `epstau` floor (`1e-20 kg kg-1`), yielding negligible AOD (< 1e-10).
    let zeros = make_uniform_species(n, 0.0);
    let optics_zero = diagnose_aerosol_optics_550nm_batch(
        &p,
        &dp,
        &t,
        &q,
        as_species_slices(&zeros),
        nlev,
        ncol,
        true,
    )
    .expect("zero aerosol ok");
    assert!(optics_zero.aod_550.iter().all(|&x| x >= 0.0 && x < 1.0e-10));
    assert!(optics_zero
        .extinction_m1
        .iter()
        .all(|&x| x >= 0.0 && x < 1.0e-13));

    // Zero layer thickness dp=0 yields exact zero AOD and extinction.
    let dp_zero = vec![0.0_f64; n];
    let optics_dp_zero = diagnose_aerosol_optics_550nm_batch(
        &p,
        &dp_zero,
        &t,
        &q,
        as_species_slices(&cols),
        nlev,
        ncol,
        true,
    )
    .expect("dp=0 ok");
    assert!(optics_dp_zero.aod_550.iter().all(|&x| x == 0.0));
    assert!(optics_dp_zero.ssa_550.iter().all(|&x| x == 0.0));
    assert!(optics_dp_zero.asymmetry_550.iter().all(|&x| x == 0.0));
    assert!(optics_dp_zero.extinction_m1.iter().all(|&x| x == 0.0));

    // Check constant overrides (thermo, moist, aerosol) & f32 path.
    let tc = ThermodynamicConstants::default();
    let mc = MoistThermoConstants::default();
    let mut ac = AerosolConstants::default();
    ac.opt_scale_su = 2.0;
    let optics_custom = diagnose_aerosol_optics_550nm_batch_with_constants(
        &p,
        &dp,
        &t,
        &q,
        as_species_slices(&cols),
        nlev,
        ncol,
        true,
        Some(&tc),
        Some(&mc),
        Some(&ac),
    )
    .expect("custom constants ok");
    assert!(optics_custom.total_aod_550[0] > optics_rh80.total_aod_550[0]);

    let cols32 = to_f32_cols(&cols);
    let p32: Vec<f32> = p.iter().map(|&x| x as f32).collect();
    let dp32: Vec<f32> = dp.iter().map(|&x| x as f32).collect();
    let t32: Vec<f32> = t.iter().map(|&x| x as f32).collect();
    let q32: Vec<f32> = q.iter().map(|&x| x as f32).collect();
    let optics32 = diagnose_aerosol_optics_550nm_batch(
        &p32,
        &dp32,
        &t32,
        &q32,
        as_species_slices_f32(&cols32),
        nlev,
        ncol,
        true,
    )
    .expect("f32 550nm optics ok");
    assert!((optics32.total_aod_550[0] as f64 - optics_rh80.total_aod_550[0]).abs() < 1.0e-5);

    // Invalid nlev rejected; ncol==0 accepted as empty.
    assert!(matches!(
        diagnose_aerosol_optics_550nm_batch(
            &[],
            &[],
            &[],
            &[],
            as_species_slices(&zeros),
            0,
            0,
            true
        ),
        Err(FullposError::InvalidArgument(_))
    ));
    let empty_cols = make_uniform_species(0, 0.0);
    let empty_out = diagnose_aerosol_optics_550nm_batch(
        &[],
        &[],
        &[],
        &[],
        as_species_slices(&empty_cols),
        3,
        0,
        true,
    )
    .expect("ncol=0 ok");
    assert!(empty_out.total_aod_550.is_empty());
}

#[test]
fn test_aerosol_lidar_532nm_backscatter_and_attenuation() {
    let nlev = 3;
    let ncol = 2;
    let n = nlev * ncol;
    let p = vec![20_000.0, 20_000.0, 60_000.0, 60_000.0, 98_000.0, 98_000.0];
    let dp = vec![20_000.0, 20_000.0, 30_000.0, 30_000.0, 25_000.0, 25_000.0];
    let dz = vec![4_000.0, 4_000.0, 3_000.0, 3_000.0, 2_000.0, 2_000.0];
    let t = vec![225.0, 225.0, 265.0, 265.0, 290.0, 290.0];
    let rh = vec![0.2, 0.85, 0.4, 0.9, 0.6, 0.95];

    let cols = make_uniform_species(n, 2.0e-8);
    let lid = diagnose_aerosol_lidar_532nm_batch(
        &p,
        &dp,
        &dz,
        &t,
        as_species_slices(&cols),
        &rh,
        nlev,
        ncol,
        true,
    )
    .expect("532nm lidar ok");

    assert_eq!(lid.backscatter_mol.len(), n);
    assert_eq!(lid.backscatter_aer.len(), n);
    assert_eq!(lid.attenuated_surface.len(), n);
    assert_eq!(lid.attenuated_satellite.len(), n);

    for j in 0..ncol {
        // Molecular backscatter scales with number density -> larger near surface (k=2 > k=0).
        assert!(lid.backscatter_mol[2 * ncol + j] > lid.backscatter_mol[j]);
        // Aerosol backscatter positive everywhere.
        for k in 0..nlev {
            let idx = k * ncol + j;
            assert!(lid.backscatter_aer[idx] > 0.0);
            let unatten = lid.backscatter_mol[idx] + lid.backscatter_aer[idx];
            // Two-way attenuation strictly reduces measured backscatter below unattenuated total.
            assert!(lid.attenuated_satellite[idx] > 0.0 && lid.attenuated_satellite[idx] < unatten);
            assert!(lid.attenuated_surface[idx] > 0.0 && lid.attenuated_surface[idx] < unatten);
        }
        // Higher RH in col 1 -> stronger aerosol backscatter at surface than col 0.
        if j == 1 {
            assert!(lid.backscatter_aer[2 * ncol + 1] > lid.backscatter_aer[2 * ncol]);
        }
    }

    // Zero-MMR aerosol hits `zepsaer` floor (`1e-16`), yielding negligible aerosol backscatter
    // while attenuated signals remain positive from Rayleigh scattering.
    let zeros = make_uniform_species(n, 0.0);
    let lid_rayleigh_only = diagnose_aerosol_lidar_532nm_batch(
        &p,
        &dp,
        &dz,
        &t,
        as_species_slices(&zeros),
        &rh,
        nlev,
        ncol,
        true,
    )
    .expect("rayleigh only ok");
    assert!(lid_rayleigh_only
        .backscatter_aer
        .iter()
        .all(|&x| x >= 0.0 && x < 1.0e-11));
    assert!(lid_rayleigh_only
        .attenuated_satellite
        .iter()
        .all(|&x| x > 0.0));
    assert!(lid_rayleigh_only
        .attenuated_surface
        .iter()
        .all(|&x| x > 0.0));

    // Zero nlev rejected cleanly.
    let empty_cols = make_uniform_species(0, 0.0);
    assert!(matches!(
        diagnose_aerosol_lidar_532nm_batch(
            &[],
            &[],
            &[],
            &[],
            as_species_slices(&empty_cols),
            &[],
            0,
            0,
            true
        ),
        Err(FullposError::InvalidArgument(_))
    ));

    // f32 path check.
    let cols32 = to_f32_cols(&cols);
    let p32: Vec<f32> = p.iter().map(|&x| x as f32).collect();
    let dp32: Vec<f32> = dp.iter().map(|&x| x as f32).collect();
    let dz32: Vec<f32> = dz.iter().map(|&x| x as f32).collect();
    let t32: Vec<f32> = t.iter().map(|&x| x as f32).collect();
    let rh32: Vec<f32> = rh.iter().map(|&x| x as f32).collect();
    let lid32 = diagnose_aerosol_lidar_532nm_batch(
        &p32,
        &dp32,
        &dz32,
        &t32,
        as_species_slices_f32(&cols32),
        &rh32,
        nlev,
        ncol,
        true,
    )
    .expect("f32 lidar ok");
    assert!((lid32.backscatter_mol[0] as f64 - lid.backscatter_mol[0]).abs() < 1.0e-10);
}

#[test]
fn test_rayon_parallel_consistency_across_aerosol_kernels() {
    let ncol = PAR_WORK_THRESHOLD + 64;
    let wind10: Vec<f64> = (0..ncol).map(|j| 4.0 + (j % 15) as f64).collect();
    let lsm = vec![0.0_f64; ncol];
    let lake = vec![0.0_f64; ncol];
    let sea_ice = vec![0.0_f64; ncol];
    let sst = vec![290.0_f64; ncol];
    let rh: Vec<f64> = (0..ncol).map(|j| 0.2 + 0.05 * (j % 15) as f64).collect();

    let ss_big = diagnose_sea_salt_emission_batch(
        &wind10,
        &lsm,
        &lake,
        &sea_ice,
        &sst,
        &rh,
        SeaSaltScheme::Gong,
    )
    .expect("large sea salt ok");
    let ss_small = diagnose_sea_salt_emission_batch(
        &wind10[..16],
        &lsm[..16],
        &lake[..16],
        &sea_ice[..16],
        &sst[..16],
        &rh[..16],
        SeaSaltScheme::Gong,
    )
    .expect("small sea salt ok");
    for bin in 0..3 {
        for j in 0..16 {
            assert!((ss_big[bin * ncol + j] - ss_small[bin * 16 + j]).abs() <= 1.0e-15);
        }
    }

    // Also exercise parallel branch of 550nm optics & 532nm lidar with 1 level, PAR_WORK_THRESHOLD+64 cols.
    let p = vec![85_000.0_f64; ncol];
    let dp = vec![10_000.0_f64; ncol];
    let dz = vec![1_000.0_f64; ncol];
    let t = vec![285.0_f64; ncol];
    let q = vec![5.0e-3_f64; ncol];
    let cols_big = make_uniform_species(ncol, 1.0e-8);
    let cols_small = make_uniform_species(16, 1.0e-8);

    let opt_big = diagnose_aerosol_optics_550nm_batch(
        &p,
        &dp,
        &t,
        &q,
        as_species_slices(&cols_big),
        1,
        ncol,
        true,
    )
    .expect("large optics ok");
    let opt_small = diagnose_aerosol_optics_550nm_batch(
        &p[..16],
        &dp[..16],
        &t[..16],
        &q[..16],
        as_species_slices(&cols_small),
        1,
        16,
        true,
    )
    .expect("small optics ok");
    for j in 0..16 {
        assert!((opt_big.aod_550[j] - opt_small.aod_550[j]).abs() <= 1.0e-15);
    }

    let lid_big = diagnose_aerosol_lidar_532nm_batch(
        &p,
        &dp,
        &dz,
        &t,
        as_species_slices(&cols_big),
        &rh,
        1,
        ncol,
        true,
    )
    .expect("large lidar ok");
    let lid_small = diagnose_aerosol_lidar_532nm_batch(
        &p[..16],
        &dp[..16],
        &dz[..16],
        &t[..16],
        as_species_slices(&cols_small),
        &rh[..16],
        1,
        16,
        true,
    )
    .expect("small lidar ok");
    for j in 0..16 {
        assert!(
            (lid_big.attenuated_satellite[j] - lid_small.attenuated_satellite[j]).abs() <= 1.0e-15
        );
    }
}
