use super::*;

#[test]
fn eqsam4clim_constants_validation_and_equilibrium() {
    let def = Eqsam4ClimConstants::default();
    assert!(def.is_default());
    assert!(def.validate().is_ok());
    let mut bad = def;
    bad.rh_min = 0.99;
    assert!(bad.validate().is_err());

    let out = diagnose_eqsam4clim_batch_with_constants(
        &[95_000.0_f64, 80_000.0],
        &[290.0, 275.0],
        &[0.82, 0.40],
        Some(&[2.0e-7, 5.0e-8]),
        Some(&[1.0e-7, 1.0e-8]),
        None,
        Some(&[1.0e-8, 0.0]),
        None,
        Some(&[1.0e-7, 3.0e-8]),
        None,
        Some(&[1.2e-7, 4.0e-8]),
        Some(&[1.0e-7, 0.0]),
        Some(&[1.0e-4, 0.0]),
        None,
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert!(out.aer_water[0] > 0.0);
    assert!(out.pm_total_ug[0] > 0.0);
    assert!(out.aer_ph[0] >= 0.0 && out.aer_ph[0] <= 8.0);
    assert!(out.growth_factor[0] >= 1.0);
}

#[test]
fn eqsam4clim_ifs_column_and_nan_propagation() {
    let nlev = 15usize;
    let ncol = 2usize;
    let n = nlev * ncol;
    let p = vec![85_000.0_f64; n];
    let t = vec![282.0_f64; n];
    let rho = vec![1.05_f64; n];
    let dz = vec![500.0_f64; n];
    let dp = vec![4_500.0_f64; n];
    let mut rh = vec![0.75_f64; n];
    rh[14 * ncol + 1] = f64::NAN;
    let so4 = vec![2.0e-9_f64; n];
    let no3_1 = vec![1.5e-9_f64; n];
    let no3_2 = vec![0.5e-9_f64; n];
    let nh4 = vec![1.5e-9_f64; n];
    let nh3 = vec![0.8e-9_f64; n];
    let hno3 = vec![1.0e-9_f64; n];

    let batch = diagnose_eqsam4clim_ifs_batch_with_constants(
        &p,
        &t,
        &rho,
        &dz,
        &dp,
        &rh,
        &so4,
        &no3_1,
        &no3_2,
        &nh4,
        &nh3,
        &hno3,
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
        Some(&[1u32, 1u32]),
        None,
        None,
        900.0,
        10,
        nlev,
        ncol,
        None,
        None,
    )
    .unwrap();
    assert_eq!(batch.ptno3_1[0], 0.0);
    assert!(batch.paerwat[14 * ncol].is_finite() && batch.paerwat[14 * ncol] > 0.0);
    assert!(batch.paerwat[14 * ncol + 1].is_nan());
    assert!(batch.pfnh4[0].is_finite());
    assert!(batch.pfnh4[1].is_nan());
}

#[test]
fn dry_deposition_all_schemes_smoke_and_validation() {
    let dc = DryDepositionConstants::default();
    assert!(dc.is_default());
    assert!(dc.validate().is_ok());

    let vg = diagnose_aerosol_gravitational_settling_batch_with_constants(
        &[1.0e-6_f64, 5.0e-6],
        &[2.0, 2.0],
        &[1.8e-5, 1.8e-5],
        &[6.6e-8, 6.6e-8],
        &[2600.0, 2600.0],
        3,
        None,
        None,
    )
    .unwrap();
    assert!(vg[1] > vg[0] && vg[0] > 0.0);

    for scheme in [
        AerosolDryDepScheme::Zhang01,
        AerosolDryDepScheme::Emerson20,
        AerosolDryDepScheme::Zhang14,
    ] {
        let res = diagnose_aerosol_dry_deposition_velocity_batch_with_constants(
            &[1],
            &[4],
            &[2600.0_f64],
            &[3.0e-6],
            &[2.0],
            &[0.2],
            &[0.4],
            &[290.0],
            &[1.2],
            Some(&[5]),
            Some(&[2.5]),
            None,
            Some(&[30.0]),
            scheme,
            None,
            None,
        )
        .unwrap();
        assert!(res.surface_resistance[0] > 0.0);
        assert!(res.deposition_velocity[0] > 0.0);
    }

    for scheme in [
        DryDepSeasonScheme::Wesely,
        DryDepSeasonScheme::Zhang,
        DryDepSeasonScheme::ZhangOne,
    ] {
        let sl = diagnose_drydep_season_landuse_batch_with_constants(
            &[0.8_f64, -0.8],
            &[4, 6],
            &[1, 3],
            7,
            15,
            scheme,
            None,
        )
        .unwrap();
        let expected_season = match scheme {
            DryDepSeasonScheme::Zhang | DryDepSeasonScheme::ZhangOne => vec![1, 1],
            DryDepSeasonScheme::Wesely => vec![1, 3],
        };
        assert_eq!(sl.season, expected_season);
        assert!(sl.veg_type[0] > 0 && sl.veg_type[1] > 0);
    }

    let rb_w = diagnose_drydep_laminar_resistance_batch_with_constants(
        &[0.35_f64],
        &[1.6],
        None,
        None,
        None,
        LaminarResScheme::Wesely,
        None,
        None,
    )
    .unwrap();
    let rb_g = diagnose_drydep_laminar_resistance_batch_with_constants(
        &[0.35_f64],
        &[1.6],
        Some(&[290.0]),
        Some(&[101_000.0]),
        Some(&[0.048]),
        LaminarResScheme::GeosChem,
        None,
        None,
    )
    .unwrap();
    assert!(rb_w[0] > 0.0 && rb_g[0] > 0.0);

    for (scheme, kchem) in [
        (SurfResScheme::Wesely, 1),
        (SurfResScheme::GeosChem, 2),
        (SurfResScheme::GeosChemV2, 3),
        (SurfResScheme::GeosChemV2, 4),
    ] {
        let rc = diagnose_drydep_surface_resistance_batch_with_constants(
            &[292.0_f64],
            &[400.0],
            &[150.0],
            &[4],
            &[4],
            &[2],
            "O3",
            0.01,
            2300.0,
            1.6,
            1.0,
            Some(&[1]),
            Some(&[2.5]),
            Some(&[0.7]),
            0.048,
            Some(&[101_000.0]),
            kchem,
            scheme,
            None,
            None,
        )
        .unwrap();
        assert!(rc[0] > 0.0);
    }

    let tile_fracs = [0.0_f64, 0.0, 0.0, 0.7, 0.0, 0.3, 0.0, 0.0];
    let vd_w = diagnose_gas_dry_deposition_velocity_batch_with_constants(
        &tile_fracs,
        &[0.7],
        &[0.7],
        &[0.3],
        &[2.0],
        &[3.0],
        &[1],
        &[3],
        &[150.0],
        &[200.0],
        &[400.0],
        &[292.0],
        &[450.0],
        &[0.02],
        &[0.35],
        None,
        None,
        7,
        "O3",
        0.01,
        2300.0,
        1.6,
        1.0,
        0.048,
        1,
        GasDryDepScheme::Wesely,
        8,
        1,
        None,
        None,
    )
    .unwrap();
    let vd_gc = diagnose_gas_dry_deposition_velocity_batch_with_constants(
        &tile_fracs,
        &[0.7],
        &[0.7],
        &[0.3],
        &[2.0],
        &[3.0],
        &[1],
        &[3],
        &[150.0],
        &[200.0],
        &[400.0],
        &[292.0],
        &[450.0],
        &[0.02],
        &[0.35],
        Some(&[101_000.0]),
        Some(&[0.7]),
        7,
        "O3",
        0.01,
        2300.0,
        1.6,
        1.0,
        0.048,
        3,
        GasDryDepScheme::GeosChem,
        8,
        1,
        None,
        None,
    )
    .unwrap();
    assert!(vd_w[0] > 0.0 && vd_gc[0] > 0.0);
}

#[test]
fn gate3_empty_validation_nan_propagation_and_new_constants() {
    // 1. Zhang14 requires veg_ifs even at n == 0
    let e0: &[f64] = &[];
    let i0: &[i32] = &[];
    let err_z14 = diagnose_aerosol_dry_deposition_velocity_batch_with_constants(
        i0,
        i0,
        e0,
        e0,
        e0,
        e0,
        e0,
        e0,
        e0,
        None,
        None,
        None,
        None,
        AerosolDryDepScheme::Zhang14,
        None,
        None,
    );
    assert!(err_z14.is_err());

    // 2. Empty n == 0 validates month / kchem_drydep eagerly
    assert!(diagnose_drydep_season_landuse_batch_with_constants(
        e0,
        i0,
        i0,
        13,
        15,
        DryDepSeasonScheme::Wesely,
        None,
    )
    .is_err());
    assert!(diagnose_drydep_surface_resistance_batch_with_constants(
        e0,
        e0,
        e0,
        i0,
        i0,
        i0,
        "O3",
        0.01,
        2300.0,
        1.6,
        1.0,
        None,
        None,
        None,
        0.048,
        None,
        2,
        SurfResScheme::GeosChemV2,
        None,
        None,
    )
    .is_err());
    assert!(diagnose_gas_dry_deposition_velocity_batch_with_constants(
        e0,
        e0,
        e0,
        e0,
        e0,
        e0,
        &[],
        &[],
        e0,
        e0,
        e0,
        e0,
        e0,
        e0,
        e0,
        Some(e0),
        None,
        6,
        "O3",
        0.01,
        2300.0,
        1.6,
        1.0,
        0.048,
        5,
        GasDryDepScheme::GeosChem,
        8,
        0,
        None,
        None,
    )
    .is_err());
    assert!(diagnose_gas_dry_deposition_velocity_batch_with_constants(
        e0,
        e0,
        e0,
        e0,
        e0,
        e0,
        &[],
        &[],
        e0,
        e0,
        e0,
        e0,
        e0,
        e0,
        e0,
        None,
        None,
        0,
        "O3",
        0.01,
        2300.0,
        1.6,
        1.0,
        0.048,
        1,
        GasDryDepScheme::Wesely,
        8,
        0,
        None,
        None,
    )
    .is_err());

    // 3. NaN propagation on surf_res (.clamp / .min) & depvel_gc scalar NaN even with 0 tiles
    let rc_nan_v2 = diagnose_drydep_surface_resistance_batch_with_constants(
        &[292.0_f64],
        &[400.0],
        &[150.0],
        &[4],
        &[4],
        &[2],
        "O3",
        f64::NAN,
        2300.0,
        1.6,
        1.0,
        Some(&[1]),
        Some(&[2.5]),
        Some(&[0.7]),
        0.048,
        Some(&[101_000.0]),
        3,
        SurfResScheme::GeosChemV2,
        None,
        None,
    )
    .unwrap();
    assert!(rc_nan_v2[0].is_nan());

    let vd_gc_nan = diagnose_gas_dry_deposition_velocity_batch_with_constants(
        &[0.0_f64; 8],
        &[0.7],
        &[0.7],
        &[0.3],
        &[2.0],
        &[3.0],
        &[1],
        &[3],
        &[150.0],
        &[200.0],
        &[400.0],
        &[292.0],
        &[450.0],
        &[0.02],
        &[0.35],
        Some(&[101_000.0]),
        Some(&[0.7]),
        7,
        "O3",
        f64::NAN,
        2300.0,
        1.6,
        1.0,
        0.048,
        3,
        GasDryDepScheme::GeosChem,
        8,
        1,
        None,
        None,
    )
    .unwrap();
    assert!(vd_gc_nan[0].is_nan());

    // 4. Parallelized batch path matches at > STREAM_TILE_COLS (n = 512)
    let n = 512usize;
    let res_par = diagnose_aerosol_dry_deposition_velocity_batch_with_constants(
        &vec![1; n],
        &vec![3; n],
        &vec![1760.0_f64; n],
        &vec![2.0e-7; n],
        &vec![1.6; n],
        &vec![0.1; n],
        &vec![0.35; n],
        &vec![290.0; n],
        &vec![1.2; n],
        Some(&vec![4; n]),
        Some(&vec![2.5; n]),
        None,
        Some(&vec![40.0; n]),
        AerosolDryDepScheme::Zhang14,
        None,
        None,
    )
    .unwrap();
    assert_eq!(res_par.deposition_velocity.len(), n);
    assert!(res_par
        .deposition_velocity
        .iter()
        .all(|&v| v == res_par.deposition_velocity[0] && v.is_finite()));
}

#[test]
fn wesely_urban_tile_10_and_eqsam4clim_lowest_level_nan_pad_regression() {
    let rc_urban = diagnose_drydep_surface_resistance_batch_with_constants(
        &[290.0_f64],
        &[300.0],
        &[150.0],
        &[10],
        &[10],
        &[8],
        "O3",
        0.01,
        2300.0,
        1.6,
        1.0,
        Some(&[1]),
        None,
        None,
        0.048,
        None,
        3,
        SurfResScheme::Wesely,
        None,
        None,
    )
    .unwrap();
    let rc_bare = diagnose_drydep_surface_resistance_batch_with_constants(
        &[290.0_f64],
        &[300.0],
        &[150.0],
        &[8],
        &[8],
        &[8],
        "O3",
        0.01,
        2300.0,
        1.6,
        1.0,
        Some(&[1]),
        None,
        None,
        0.048,
        None,
        3,
        SurfResScheme::Wesely,
        None,
        None,
    )
    .unwrap();
    assert!(rc_urban[0] > 0.0 && rc_urban[0].is_finite());
    assert!((rc_urban[0] - rc_bare[0]).abs() <= 1.0e-12);

    let mut fracs_urban = vec![0.0_f64; 10];
    fracs_urban[9] = 1.0;
    let vd_urban = diagnose_gas_dry_deposition_velocity_batch_with_constants(
        &fracs_urban,
        &[0.5],
        &[0.1],
        &[0.1],
        &[1.0],
        &[1.0],
        &[1],
        &[1],
        &[100.0],
        &[100.0],
        &[200.0],
        &[290.0],
        &[400.0],
        &[0.02],
        &[0.3],
        None,
        None,
        6,
        "O3",
        0.01,
        2300.0,
        1.6,
        1.0,
        0.048,
        3,
        GasDryDepScheme::Wesely,
        10,
        1,
        None,
        None,
    )
    .unwrap();
    assert!(vd_urban[0] > 0.0 && vd_urban[0].is_finite());

    let z1 = [1.0e-9_f64, 1.0e-9];
    let eq_nan = diagnose_eqsam4clim_ifs_batch_with_constants(
        &[85000.0_f64, f64::NAN],
        &[270.0, 288.0],
        &[1.1, 1.2],
        &[500.0, 500.0],
        &[5000.0, 5000.0],
        &[0.7, 0.8],
        &z1,
        &z1,
        &z1,
        &z1,
        &z1,
        &z1,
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
        None,
        1.0,
        0,
        2,
        1,
        None,
        None,
    )
    .unwrap();
    assert!(eq_nan.pad[0].is_nan());

    let z0 = [0.0_f64, 0.0];
    let eq_low = diagnose_eqsam4clim_ifs_batch_with_constants(
        &[85000.0_f64, 95000.0],
        &[270.0, 288.0],
        &[1.1, 1.2],
        &[500.0, 500.0],
        &[5000.0, 5000.0],
        &[0.7, 0.8],
        &z0,
        &z0,
        &z0,
        &z0,
        &z0,
        &z0,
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
        None,
        1.0,
        0,
        2,
        1,
        None,
        None,
    )
    .unwrap();
    assert_eq!(eq_low.pad[0], 0.0);
}
