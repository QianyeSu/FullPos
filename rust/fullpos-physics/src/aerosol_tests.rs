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

#[test]
fn test_tactic_aerosol_constants_and_erf() {
    let def = AerosolConstants::default();
    assert_eq!(def.ssalt_tactic_rmmd_bin1, 0.15);
    assert_eq!(def.ssalt_tactic_rmmd_bin2, 1.90);
    assert_eq!(def.ssalt_tactic_rmmd_bin3, 19.10);
    assert_eq!(def.ssalt_tactic_c4, -1.424);
    assert_eq!(def.dust_tactic_rcoefdust, 1.0);
    assert_eq!(def.dust_tactic_rho, 2600.0);
    assert_eq!(def.dust_tactic_rcv_kok, 12.62);
    assert_eq!(def.dust_tactic_rwpwp, 0.1715);
    assert_eq!(def.dust_tactic_rwsat, 0.47225);

    let mut bad = def;
    bad.ssalt_tactic_lim2 = 20.0;
    assert!(matches!(
        bad.validate(),
        Err(FullposError::InvalidArgument(_))
    ));

    bad = def;
    bad.dust_tactic_sigmas_kok = 1.0;
    assert!(matches!(
        bad.validate(),
        Err(FullposError::InvalidArgument(_))
    ));

    bad = def;
    bad.dust_tactic_rwpwp = def.dust_tactic_rwsat;
    assert!(matches!(
        bad.validate(),
        Err(FullposError::InvalidArgument(_))
    ));

    bad = def;
    bad.dust_tactic_lsm_min = 1.1;
    assert!(matches!(
        bad.validate(),
        Err(FullposError::InvalidArgument(_))
    ));

    assert!(erf_f64(0.0).abs() <= 1.0e-15);
    assert!((erf_f64(1.0) - 0.842_700_792_949_714_9).abs() <= 1.0e-14);
    assert!((erf_f64(-1.0) + 0.842_700_792_949_714_9).abs() <= 1.0e-14);
    assert!((erf_f64(3.0) - 0.999_977_909_503_001_4).abs() <= 1.0e-14);
    assert!(erf_f64(f64::NAN).is_nan());
}

#[test]
fn test_sea_salt_tactic_schemes_rh_sst_and_masks() {
    let wind10 = [12.0_f64, 12.0, 12.0, 12.0, 12.0];
    // Col 0: open ocean RH=0.80; Col 1: open ocean RH=0.95 (larger ZRAYM); Col 2: land; Col 3: lake; Col 4: sea ice
    let lsm = [0.0, 0.0, 0.8, 0.0, 0.0];
    let lake_cover = [0.0, 0.0, 0.0, 0.7, 0.0];
    let sea_ice = [0.0, 0.0, 0.0, 0.0, 1.0];
    let sst = [298.15, 298.15, 298.15, 298.15, 271.35];
    let rh = [0.80, 0.95, 0.80, 0.80, 0.80];

    let out_sst = diagnose_sea_salt_emission_batch(
        &wind10,
        &lsm,
        &lake_cover,
        &sea_ice,
        &sst,
        &rh,
        SeaSaltScheme::Tactic,
    )
    .expect("tactic sea salt ok");
    let out_nosst = diagnose_sea_salt_emission_batch(
        &wind10,
        &lsm,
        &lake_cover,
        &sea_ice,
        &sst,
        &rh,
        SeaSaltScheme::TacticNoSst,
    )
    .expect("tactic_nosst sea salt ok");

    for bin in 0..3 {
        let base = bin * wind10.len();
        assert!(out_sst[base] > 0.0);
        assert!(out_nosst[base] > 0.0);
        // At 25 C (298.15 K), zcoefsst = 0.3 + 2.5 - 4.75 + 3.28125 = 1.33125 > 1.0
        assert!(out_sst[base] > out_nosst[base]);
        // Non-ocean / sea-ice cells emit 0
        assert_eq!(out_sst[base + 2], 0.0);
        assert_eq!(out_sst[base + 3], 0.0);
        assert_eq!(out_sst[base + 4], 0.0);
    }
    // RH sensitivity: changing RH alters ZRAYM and thus fluxes between col 0 and col 1.
    assert!((out_sst[0] - out_sst[1]).abs() > 0.0);

    // AerosolConstants override scales TACTIC rho linearly.
    let mut custom = AerosolConstants::default();
    custom.ssalt_tactic_rho *= 2.0;
    let out_2x = diagnose_sea_salt_emission_batch_with_constants(
        &wind10,
        &lsm,
        &lake_cover,
        &sea_ice,
        &sst,
        &rh,
        SeaSaltScheme::Tactic,
        None,
        Some(&custom),
    )
    .expect("custom tactic sea salt ok");
    assert!((out_2x[0] - 2.0 * out_sst[0]).abs() <= 1.0e-18);

    // f32 parity.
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
        SeaSaltScheme::Tactic,
    )
    .expect("f32 tactic sea salt ok");
    assert!((out32[0] as f64 - out_sst[0]).abs() <= 1.0e-6 * out_sst[0].abs() + 1.0e-16);
}

#[test]
fn test_dust_tactic_scheme_textures_masks_and_constants() {
    // Verify all 12 texture classifications fire without panics across realistic desert points.
    let clay_samples = [
        0.04, 0.08, 0.10, 0.15, 0.22, 0.24, 0.32, 0.32, 0.42, 0.45, 0.55, 0.05,
    ];
    let sand_samples = [
        0.92, 0.82, 0.65, 0.25, 0.40, 0.55, 0.10, 0.30, 0.50, 0.10, 0.10, 0.05,
    ];
    for (&c, &s) in clay_samples.iter().zip(sand_samples.iter()) {
        let ftex = classify_tactic_soil_textures(c, s);
        assert!(ftex.iter().sum::<f64>() >= 1.0);
    }

    // Col 0: dry bare sand active; Col 1: snow; Col 2: wet (> 2*rwpwp); Col 3: low bare (< 0.70); Col 4: ocean
    let u_star = [0.0_f64; 5];
    let wind_gust = [18.0, 18.0, 18.0, 18.0, 18.0];
    let bare_soil = [0.95, 0.95, 0.95, 0.50, 0.95];
    let clay = [0.12, 0.12, 0.12, 0.12, 0.12];
    let sand = [0.75, 0.75, 0.75, 0.75, 0.75];
    let lsm = [1.0, 1.0, 1.0, 1.0, 0.0];
    let soil_moisture = [0.05, 0.05, 0.40, 0.05, 0.05];
    let snow_depth = [0.0, 0.05, 0.0, 0.0, 0.0];
    let z0m = [0.001, 0.001, 0.001, 0.001, 0.001];
    let rho_air = [1.2, 1.2, 1.2, 1.2, 1.2];

    let out = diagnose_dust_emission_potential_batch_with_scheme(
        &u_star,
        &wind_gust,
        &bare_soil,
        &clay,
        &soil_moisture,
        &snow_depth,
        &z0m,
        &rho_air,
        Some(&sand),
        Some(&lsm),
        DustEmissionScheme::Tactic,
        None,
        None,
    )
    .expect("tactic dust ok");
    assert_eq!(out.len(), 3 * wind_gust.len());

    assert!(out[0] > 0.0);
    assert!(out[wind_gust.len()] > 0.0);
    assert!(out[2 * wind_gust.len()] > 0.0);
    for bin in 0..3 {
        let base = bin * wind_gust.len();
        assert_eq!(out[base + 1], 0.0);
        assert_eq!(out[base + 2], 0.0);
        assert_eq!(out[base + 3], 0.0);
        assert_eq!(out[base + 4], 0.0);
    }

    // Optional sand_frac=None / lsm=None fallback succeeds and produces finite positive flux on active land.
    let out_opt = diagnose_dust_emission_potential_batch_with_scheme(
        &u_star[..1],
        &wind_gust[..1],
        &bare_soil[..1],
        &clay[..1],
        &soil_moisture[..1],
        &snow_depth[..1],
        &z0m[..1],
        &rho_air[..1],
        None,
        None,
        DustEmissionScheme::Tactic,
        None,
        None,
    )
    .expect("tactic dust optional fallback ok");
    assert!(out_opt[0] > 0.0 && out_opt[1] > 0.0 && out_opt[2] > 0.0);

    // Custom `dust_tactic_rcoefdust` scales flux linearly.
    let mut custom = AerosolConstants::default();
    custom.dust_tactic_rcoefdust = 2.5;
    let out_custom = diagnose_dust_emission_potential_batch_with_scheme(
        &u_star,
        &wind_gust,
        &bare_soil,
        &clay,
        &soil_moisture,
        &snow_depth,
        &z0m,
        &rho_air,
        Some(&sand),
        Some(&lsm),
        DustEmissionScheme::Tactic,
        None,
        Some(&custom),
    )
    .expect("custom tactic dust ok");
    assert!((out_custom[0] - 2.5 * out[0]).abs() <= 1.0e-18);

    // Dimension mismatch on optional sand_frac rejected cleanly.
    assert!(matches!(
        diagnose_dust_emission_potential_batch_with_scheme(
            &u_star,
            &wind_gust,
            &bare_soil,
            &clay,
            &soil_moisture,
            &snow_depth,
            &z0m,
            &rho_air,
            Some(&sand[..2]),
            Some(&lsm),
            DustEmissionScheme::Tactic,
            None,
            None,
        ),
        Err(FullposError::DimensionMismatch { .. })
    ));

    // f32 parity.
    let to32 = |v: &[f64]| -> Vec<f32> { v.iter().map(|&x| x as f32).collect() };
    let out32 = diagnose_dust_emission_potential_batch_with_scheme(
        &to32(&u_star),
        &to32(&wind_gust),
        &to32(&bare_soil),
        &to32(&clay),
        &to32(&soil_moisture),
        &to32(&snow_depth),
        &to32(&z0m),
        &to32(&rho_air),
        Some(&to32(&sand)),
        Some(&to32(&lsm)),
        DustEmissionScheme::Tactic,
        None,
        None,
    )
    .expect("f32 tactic dust ok");
    assert!((out32[0] as f64 - out[0]).abs() <= 1.0e-5 * out[0].abs() + 1.0e-16);
}

#[test]
fn test_tactic_cy50r1_fortran_golden_parity() {
    let assert_close = |actual: f64, expected: f64, rtol: f64, atol: f64, label: &str| {
        let tol = atol + rtol * expected.abs();
        let diff = (actual - expected).abs();
        assert!(
            diff <= tol,
            "{label}: actual={actual:.16e}, expected={expected:.16e}, diff={diff:.3e} > tol={tol:.3e}"
        );
    };

    // Unmodified OpenIFS CY50R1 (19586bc) gfortran -O2 JPRB outputs for aer_ssalt_tactic.
    let sea_ice = [0.0, 0.25, 1.0];
    let lsm = [0.0, 0.0, 0.0];
    let lake_cover = [0.0, 0.0, 0.0];
    let wind10 = [12.0, 8.5, 15.0];
    let sst = [298.15, 285.0, 275.0];
    let rh = [0.80, 0.92, 0.70];
    let ncols = wind10.len();

    let ss_sst_ref = [
        [
            0.1829875636803552e-10,
            0.1135244379202244e-08,
            0.3001160038764170e-08,
        ],
        [
            0.1734776270992000e-11,
            0.9049985526296769e-10,
            0.2342120524761560e-10,
        ],
        [0.0, 0.0, 0.0],
    ];
    let ss_no_ref = [
        [
            0.1374554468960415e-10,
            0.8527657308561461e-09,
            0.2254392517381536e-08,
        ],
        [
            0.2261089094979199e-11,
            0.1179565568505725e-09,
            0.3052695189701349e-10,
        ],
        [0.0, 0.0, 0.0],
    ];

    let ss_sst = diagnose_sea_salt_emission_batch(
        &wind10,
        &lsm,
        &lake_cover,
        &sea_ice,
        &sst,
        &rh,
        SeaSaltScheme::Tactic,
    )
    .expect("tactic ssalt f64 ok");
    let ss_no = diagnose_sea_salt_emission_batch(
        &wind10,
        &lsm,
        &lake_cover,
        &sea_ice,
        &sst,
        &rh,
        SeaSaltScheme::TacticNoSst,
    )
    .expect("tactic_nosst ssalt f64 ok");

    for col in 0..ncols {
        for bin in 0..3 {
            assert_close(
                ss_sst[bin * ncols + col],
                ss_sst_ref[col][bin],
                1.0e-11,
                1.0e-16,
                "ss_sst f64",
            );
            assert_close(
                ss_no[bin * ncols + col],
                ss_no_ref[col][bin],
                1.0e-11,
                1.0e-16,
                "ss_nosst f64",
            );
        }
    }

    let to32 = |v: &[f64]| -> Vec<f32> { v.iter().map(|&x| x as f32).collect() };
    let ss_sst32 = diagnose_sea_salt_emission_batch(
        &to32(&wind10),
        &to32(&lsm),
        &to32(&lake_cover),
        &to32(&sea_ice),
        &to32(&sst),
        &to32(&rh),
        SeaSaltScheme::Tactic,
    )
    .expect("tactic ssalt f32 ok");
    let ss_no32 = diagnose_sea_salt_emission_batch(
        &to32(&wind10),
        &to32(&lsm),
        &to32(&lake_cover),
        &to32(&sea_ice),
        &to32(&sst),
        &to32(&rh),
        SeaSaltScheme::TacticNoSst,
    )
    .expect("tactic_nosst ssalt f32 ok");
    for col in 0..ncols {
        for bin in 0..3 {
            assert_close(
                ss_sst32[bin * ncols + col] as f64,
                ss_sst_ref[col][bin],
                1.0e-5,
                1.0e-16,
                "ss_sst f32",
            );
            assert_close(
                ss_no32[bin * ncols + col] as f64,
                ss_no_ref[col][bin],
                1.0e-5,
                1.0e-16,
                "ss_nosst f32",
            );
        }
    }

    // Unmodified OpenIFS CY50R1 (19586bc) gfortran -O2 JPRB outputs for aer_dust_tactic
    // (NDDUST = 2, LDUST_SFXSOIL = .FALSE.).
    let u_star = [0.0_f64; 3];
    let bare_soil = [0.95, 0.80, 0.50];
    let dust_lsm = [1.0, 1.0, 1.0];
    let snow_depth = [0.0, 0.0, 0.0];
    let sand = [0.75, 0.25, 0.75];
    let clay = [0.12, 0.35, 0.12];
    let z0m = [0.001, 0.00004, 0.001];
    let wind_gust = [18.0, 22.0, 18.0];
    let rho_air = [1.2, 1.15, 1.2];
    let soil_moisture = [0.05, 0.25, 0.05];

    let dust_ref = [
        [
            0.4791159341050721e-08,
            0.1975968919894286e-07,
            0.2846065500359141e-06,
        ],
        [
            0.7914355849072902e-09,
            0.3264036961735030e-08,
            0.4701320397887703e-07,
        ],
        [0.0, 0.0, 0.0],
    ];

    let dust = diagnose_dust_emission_potential_batch_with_scheme(
        &u_star,
        &wind_gust,
        &bare_soil,
        &clay,
        &soil_moisture,
        &snow_depth,
        &z0m,
        &rho_air,
        Some(&sand),
        Some(&dust_lsm),
        DustEmissionScheme::Tactic,
        None,
        None,
    )
    .expect("tactic dust f64 ok");
    let dust32 = diagnose_dust_emission_potential_batch_with_scheme(
        &to32(&u_star),
        &to32(&wind_gust),
        &to32(&bare_soil),
        &to32(&clay),
        &to32(&soil_moisture),
        &to32(&snow_depth),
        &to32(&z0m),
        &to32(&rho_air),
        Some(&to32(&sand)),
        Some(&to32(&dust_lsm)),
        DustEmissionScheme::Tactic,
        None,
        None,
    )
    .expect("tactic dust f32 ok");

    for col in 0..ncols {
        for bin in 0..3 {
            assert_close(
                dust[bin * ncols + col],
                dust_ref[col][bin],
                1.0e-11,
                1.0e-16,
                "dust f64",
            );
            assert_close(
                dust32[bin * ncols + col] as f64,
                dust_ref[col][bin],
                1.0e-5,
                1.0e-16,
                "dust f32",
            );
        }
    }
}

#[test]
fn aerosol_new_constants_validation_and_sensitivity() {
    let def = AerosolConstants::default();
    assert_eq!(def.tactic_dust_rvonkar, 0.4);
    assert_eq!(def.dust_z0s_m, 3.0e-5);
    assert_eq!(def.lidar_rlidelt, 0.0279);
    assert_eq!(def.grythe_d_um, GRYTHE_D_UM);

    for bad in [
        AerosolConstants {
            tactic_dust_rvonkar: 0.0,
            ..def
        },
        AerosolConstants {
            dust_z0s_m: 0.0,
            ..def
        },
        AerosolConstants {
            dust_z0s_m: 0.026_920_619_855_971_058,
            ..def
        },
        AerosolConstants {
            dust_bin_weights: [-0.1, 0.5, 0.6],
            ..def
        },
        AerosolConstants {
            grythe_d_um: [0.0, 2.0, 7.0],
            ..def
        },
        AerosolConstants {
            lidar_wl_532_m: 0.0,
            ..def
        },
        AerosolConstants {
            lidar_rlidelt: -0.01,
            ..def
        },
    ] {
        assert!(bad.validate().is_err());
    }

    // Custom grythe_d_um recomputes mode exponents; DefaultAerosol matches precomputed bits
    let rc_def = ResolvedAerosolConstants::from_constants(def).unwrap();
    assert_eq!(rc_def.grythe_mode1_exp, GRYTHE_MODE1_EXP);
    assert_eq!(rc_def.lidar_wl_532_um, LIDAR_WL_532_UM);
    assert_eq!(rc_def.lidar_wl_532_cm, LIDAR_WL_532_CM);
    assert_eq!(rc_def.dust_feff_denom, DUST_FEFF_DENOM);
    assert_eq!(DefaultAerosol.dust_feff_denom(), DUST_FEFF_DENOM);

    let custom = AerosolConstants {
        grythe_d_um: [0.5, 3.0, 10.0],
        dust_bin_weights: [0.1, 0.3, 0.6],
        tactic_dust_rvonkar: 0.41,
        dust_z0s_m: 4.0e-5,
        lidar_wl_532_m: 0.55e-6,
        lidar_rlidelt: 0.03,
        ..def
    };
    let rc_cus = ResolvedAerosolConstants::from_constants(custom).unwrap();
    assert_ne!(rc_cus.grythe_mode1_exp, GRYTHE_MODE1_EXP);
    assert_ne!(rc_cus.lidar_wl_532_um, LIDAR_WL_532_UM);
    assert_ne!(rc_cus.lidar_wl_532_cm, LIDAR_WL_532_CM);
    let expected_denom = (0.35 * (0.1 / 4.0e-5_f64).powf(0.8)).ln();
    assert!((rc_cus.dust_feff_denom - expected_denom).abs() < 1.0e-12);
    assert_ne!(rc_cus.dust_feff_denom, DUST_FEFF_DENOM);

    // Sea-salt Grythe reacts to grythe_d_um
    let ss_def = diagnose_sea_salt_emission_batch_with_constants(
        &[10.0],
        &[0.0],
        &[0.0],
        &[0.0],
        &[290.0],
        &[0.8],
        SeaSaltScheme::Grythe2014,
        None,
        None,
    )
    .unwrap();
    let ss_cus = diagnose_sea_salt_emission_batch_with_constants(
        &[10.0],
        &[0.0],
        &[0.0],
        &[0.0],
        &[290.0],
        &[0.8],
        SeaSaltScheme::Grythe2014,
        None,
        Some(&custom),
    )
    .unwrap();
    assert_ne!(ss_cus[0], ss_def[0]);

    // Dust responds to dust_bin_weights & tactic_dust_rvonkar / dust_z0s_m
    let dd_def = diagnose_dust_emission_potential_batch_with_scheme(
        &[0.6],
        &[8.0],
        &[1.0],
        &[0.3],
        &[0.05],
        &[0.0],
        &[1.0e-3],
        &[1.2],
        Some(&[0.5]),
        Some(&[1.0]),
        DustEmissionScheme::Tactic,
        None,
        None,
    )
    .unwrap();
    let dd_cus = diagnose_dust_emission_potential_batch_with_scheme(
        &[0.6],
        &[8.0],
        &[1.0],
        &[0.3],
        &[0.05],
        &[0.0],
        &[1.0e-3],
        &[1.2],
        Some(&[0.5]),
        Some(&[1.0]),
        DustEmissionScheme::Tactic,
        None,
        Some(&custom),
    )
    .unwrap();
    assert_ne!(dd_cus[0], dd_def[0]);

    // Lidar responds to lidar_wl_532_m & lidar_rlidelt
    let sp_cols = make_uniform_species(1, 1.0e-7);
    let sp_slices = as_species_slices(&sp_cols);
    let lid_def = diagnose_aerosol_lidar_532nm_batch_with_constants(
        &[90_000.0],
        &[5_000.0],
        &[500.0],
        &[285.0],
        sp_slices,
        &[0.5],
        1,
        1,
        true,
        None,
        None,
    )
    .unwrap();
    let lid_cus = diagnose_aerosol_lidar_532nm_batch_with_constants(
        &[90_000.0],
        &[5_000.0],
        &[500.0],
        &[285.0],
        sp_slices,
        &[0.5],
        1,
        1,
        true,
        None,
        Some(&custom),
    )
    .unwrap();
    assert_ne!(lid_cus.backscatter_mol[0], lid_def.backscatter_mol[0]);
}

#[test]
fn aerosol_legacy_tactic_lidar_and_bc_constants_validation_and_sensitivity() {
    let def = AerosolConstants::default();
    assert_eq!(def.tactic_dust_dp0_cm, 0.0001);
    assert_eq!(def.tactic_dust_deldp, 0.046_051_701_859_880_7);
    assert_eq!(def.lidar_rlins, 2.547_43e19);
    assert_eq!(def.lidar_zboltz, 1.38e-23);
    assert_eq!(def.lidar_rlicls, 1.0);
    assert_eq!(def.lidar_max_two_way_tau, 200.0);
    assert_eq!(def.alf_550_bc, ALF_550_BC);
    assert_eq!(def.omg_550_bc, OMG_550_BC);
    assert_eq!(def.asy_550_bc, ASY_550_BC);
    assert_eq!(def.alf_532_bc, ALF_532_BC);
    assert_eq!(def.rali_532_bc, RALI_532_BC);

    for bad in [
        AerosolConstants {
            tactic_dust_dp0_cm: 0.0,
            ..def
        },
        AerosolConstants {
            tactic_dust_deldp: 0.0,
            ..def
        },
        AerosolConstants {
            lidar_rlins: 0.0,
            ..def
        },
        AerosolConstants {
            lidar_zboltz: 0.0,
            ..def
        },
        AerosolConstants {
            lidar_rlicls: -0.1,
            ..def
        },
        AerosolConstants {
            lidar_max_two_way_tau: 0.0,
            ..def
        },
        AerosolConstants {
            alf_550_bc: -0.1,
            ..def
        },
        AerosolConstants {
            omg_550_bc: 1.1,
            ..def
        },
        AerosolConstants {
            asy_550_bc: -1.1,
            ..def
        },
        AerosolConstants {
            alf_532_bc: -0.1,
            ..def
        },
        AerosolConstants {
            rali_532_bc: 0.0,
            ..def
        },
    ] {
        assert!(bad.validate().is_err());
    }

    // TACTIC dust log-bin overrides
    let dd_def = diagnose_dust_emission_potential_batch_with_scheme(
        &[0.6],
        &[8.0],
        &[1.0],
        &[0.3],
        &[0.05],
        &[0.0],
        &[1.0e-3],
        &[1.2],
        Some(&[0.5]),
        Some(&[1.0]),
        DustEmissionScheme::Tactic,
        None,
        Some(&def),
    )
    .unwrap();
    for ov in [
        AerosolConstants {
            tactic_dust_dp0_cm: 0.0002,
            ..def
        },
        AerosolConstants {
            tactic_dust_deldp: 0.05,
            ..def
        },
    ] {
        let dd_alt = diagnose_dust_emission_potential_batch_with_scheme(
            &[0.6],
            &[8.0],
            &[1.0],
            &[0.3],
            &[0.05],
            &[0.0],
            &[1.0e-3],
            &[1.2],
            Some(&[0.5]),
            Some(&[1.0]),
            DustEmissionScheme::Tactic,
            None,
            Some(&ov),
        )
        .unwrap();
        assert_ne!(dd_alt[0], dd_def[0]);
    }

    // 550 nm BC optical constants + CamsHygroscopicExtinction
    let sp_cols = make_uniform_species(1, 1.0e-6);
    let sp_slices = as_species_slices(&sp_cols);
    let opt_def = diagnose_aerosol_optics_550nm_batch_with_constants(
        &[90_000.0],
        &[5_000.0],
        &[285.0],
        &[0.008],
        sp_slices,
        1,
        1,
        true,
        None,
        None,
        Some(&def),
    )
    .unwrap();
    for ov in [
        AerosolConstants {
            alf_550_bc: 20.0,
            ..def
        },
        AerosolConstants {
            omg_550_bc: 0.5,
            ..def
        },
        AerosolConstants {
            asy_550_bc: 0.6,
            ..def
        },
    ] {
        let opt_alt = diagnose_aerosol_optics_550nm_batch_with_constants(
            &[90_000.0],
            &[5_000.0],
            &[285.0],
            &[0.008],
            sp_slices,
            1,
            1,
            true,
            None,
            None,
            Some(&ov),
        )
        .unwrap();
        assert_ne!(
            (
                opt_alt.aod_550[0],
                opt_alt.ssa_550[0],
                opt_alt.asymmetry_550[0]
            ),
            (
                opt_def.aod_550[0],
                opt_def.ssa_550[0],
                opt_def.asymmetry_550[0]
            )
        );
    }
    let cams_def = CamsHygroscopicExtinction::cams_tropospheric_mix();
    let cams_bc = CamsHygroscopicExtinction::new(
        cams_def.species_fractions,
        true,
        AerosolConstants {
            alf_550_bc: 25.0,
            ..def
        },
    )
    .unwrap();
    assert_ne!(
        cams_bc.extinction_coeff(0.5, 1.0e-6),
        cams_def.extinction_coeff(0.5, 1.0e-6)
    );

    // 532 nm lidar & BC constants
    let lid_def = diagnose_aerosol_lidar_532nm_batch_with_constants(
        &[90_000.0],
        &[5_000.0],
        &[500.0],
        &[285.0],
        sp_slices,
        &[0.5],
        1,
        1,
        true,
        None,
        Some(&def),
    )
    .unwrap();
    for ov in [
        AerosolConstants {
            lidar_rlins: 3.0e19,
            ..def
        },
        AerosolConstants {
            lidar_zboltz: 2.0e-23,
            ..def
        },
        AerosolConstants {
            lidar_rlicls: 2.0,
            ..def
        },
        AerosolConstants {
            alf_532_bc: 28.0,
            ..def
        },
        AerosolConstants {
            rali_532_bc: 40.0,
            ..def
        },
        AerosolConstants {
            lidar_max_two_way_tau: 0.01,
            ..def
        },
    ] {
        let lid_alt = diagnose_aerosol_lidar_532nm_batch_with_constants(
            &[90_000.0],
            &[5_000.0],
            &[500.0],
            &[285.0],
            sp_slices,
            &[0.5],
            1,
            1,
            true,
            None,
            Some(&ov),
        )
        .unwrap();
        assert_ne!(
            (
                lid_alt.backscatter_mol[0],
                lid_alt.backscatter_aer[0],
                lid_alt.attenuated_satellite[0]
            ),
            (
                lid_def.backscatter_mol[0],
                lid_def.backscatter_aer[0],
                lid_def.attenuated_satellite[0]
            )
        );
    }
}

#[test]
fn tactic_rh_max_sea_ice_bounds_pure_absorption_and_lidar_f32() {
    let def = AerosolConstants::default();
    assert_eq!(def.ssalt_tactic_rh_max, 1.0);
    for bad_rh in [0.0, -0.1, 1.05, f64::NAN, f64::INFINITY] {
        assert!(AerosolConstants {
            ssalt_tactic_rh_max: bad_rh,
            ..def
        }
        .validate()
        .is_err());
    }

    // 1. TACTIC sea-salt at saturated/supersaturated RH >= 1.000001
    for scheme in [SeaSaltScheme::Tactic, SeaSaltScheme::TacticNoSst] {
        let ss_sat = diagnose_sea_salt_emission_batch(
            &[10.0, 10.0],
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[285.0, 285.0],
            &[1.000001, 1.05],
            scheme,
        )
        .unwrap();
        assert!(ss_sat.iter().all(|&v| v.is_finite() && v > 0.0));

        // Custom ssalt_tactic_rh_max = 0.98 caps rh=1.02 identically to rh=0.98
        let ac_cap = AerosolConstants {
            ssalt_tactic_rh_max: 0.98,
            ..def
        };
        let ss_cap = diagnose_sea_salt_emission_batch_with_constants(
            &[10.0, 10.0],
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[285.0, 285.0],
            &[0.98, 1.02],
            scheme,
            None,
            Some(&ac_cap),
        )
        .unwrap();
        for bin in 0..3 {
            assert_eq!(ss_cap[bin * 2], ss_cap[bin * 2 + 1]);
        }

        // Negative or NaN RH still returns NaN
        let ss_bad = diagnose_sea_salt_emission_batch(
            &[10.0, 10.0],
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[0.0, 0.0],
            &[285.0, 285.0],
            &[-0.01, f64::NAN],
            scheme,
        )
        .unwrap();
        assert!(ss_bad.iter().all(|v| v.is_nan()));
    }

    // 2. sea_ice > 1.0 and < 0.0 clamped safely across all 5 sea-salt schemes
    for scheme in [
        SeaSaltScheme::Gong,
        SeaSaltScheme::Grythe2014,
        SeaSaltScheme::Albert2016,
        SeaSaltScheme::Tactic,
        SeaSaltScheme::TacticNoSst,
    ] {
        let ss_ice = diagnose_sea_salt_emission_batch(
            &[12.0, 12.0, 12.0],
            &[0.0, 0.0, 0.0],
            &[0.0, 0.0, 0.0],
            &[1.05, -0.05, 0.0],
            &[290.0, 290.0, 290.0],
            &[0.8, 0.8, 0.8],
            scheme,
        )
        .unwrap();
        for bin in 0..3 {
            assert_eq!(ss_ice[bin * 3], 0.0, "{scheme:?} sea_ice=1.05 must be 0");
            assert_eq!(
                ss_ice[bin * 3 + 1],
                ss_ice[bin * 3 + 2],
                "{scheme:?} sea_ice=-0.05 must match 0.0"
            );
        }
    }

    // 3. Pure absorption 550 nm optics (sum_tau > 0, sum_omg == 0)
    let ac_abs = AerosolConstants {
        opt_scale_ss: 0.0,
        opt_scale_dd: 0.0,
        opt_scale_om: 0.0,
        opt_scale_su: 0.0,
        omg_550_bc: 0.0,
        ..def
    };
    let cols = make_uniform_species(1, 1.0e-6);
    let opt_abs = diagnose_aerosol_optics_550nm_batch_with_constants(
        &[90_000.0],
        &[5_000.0],
        &[285.0],
        &[0.005],
        as_species_slices(&cols),
        1,
        1,
        true,
        None,
        None,
        Some(&ac_abs),
    )
    .unwrap();
    assert!(opt_abs.aod_550[0] > 0.0);
    assert!(opt_abs.extinction_m1[0] > 0.0);
    assert_eq!(opt_abs.ssa_550[0], 0.0);
    assert_eq!(opt_abs.asymmetry_550[0], 0.0);

    // 4. Denominator guards for dust_tactic_z0sal & lidar_wl_532_m Rayleigh denominators
    let z0sal_singular = 0.001_f64 * 0.35_f64.powf(1.25);
    assert!(AerosolConstants {
        dust_tactic_z0sal: z0sal_singular,
        ..def
    }
    .validate()
    .is_err());
    let wl_sing1 = 1.0e-6 / 130.0_f64.sqrt();
    let wl_sing2 = 1.0e-6 / 38.9_f64.sqrt();
    assert!(AerosolConstants {
        lidar_wl_532_m: wl_sing1,
        ..def
    }
    .validate()
    .is_err());
    assert!(AerosolConstants {
        lidar_wl_532_m: wl_sing2,
        ..def
    }
    .validate()
    .is_err());

    // 5. Lidar532 f32 precision check against f64 (two_way_tau accumulated in f64)
    let nlev = 30usize;
    let p_f64 = vec![85_000.0_f64; nlev];
    let dp_f64 = vec![2_000.0_f64; nlev];
    let dz_f64 = vec![200.0_f64; nlev];
    let t_f64 = vec![285.0_f64; nlev];
    let rh_f64 = vec![0.75_f64; nlev];
    let cols_lid64 = make_uniform_species(nlev, 5.0e-8);
    let lid64 = diagnose_aerosol_lidar_532nm_batch(
        &p_f64,
        &dp_f64,
        &dz_f64,
        &t_f64,
        as_species_slices(&cols_lid64),
        &rh_f64,
        nlev,
        1,
        true,
    )
    .unwrap();
    let cols_lid32 = to_f32_cols(&cols_lid64);
    let to32 = |v: &[f64]| -> Vec<f32> { v.iter().map(|&x| x as f32).collect() };
    let lid32 = diagnose_aerosol_lidar_532nm_batch(
        &to32(&p_f64),
        &to32(&dp_f64),
        &to32(&dz_f64),
        &to32(&t_f64),
        as_species_slices_f32(&cols_lid32),
        &to32(&rh_f64),
        nlev,
        1,
        true,
    )
    .unwrap();
    for k in 0..nlev {
        // Uniform column is symmetric top-down vs bottom-up!
        let sym_diff =
            (lid32.attenuated_surface[k] - lid32.attenuated_satellite[nlev - 1 - k]).abs();
        assert!(
            sym_diff <= 1.0e-12,
            "f32 asymmetry drift at k={k}: {sym_diff}"
        );
        assert!(
            (lid32.attenuated_surface[k] as f64 - lid64.attenuated_surface[k]).abs()
                <= 1.0e-6 * lid64.attenuated_surface[k].abs() + 1.0e-12
        );
    }
}
