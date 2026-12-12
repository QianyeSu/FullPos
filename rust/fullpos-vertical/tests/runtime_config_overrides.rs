use std::sync::{Mutex, MutexGuard};

use fullpos_core::constants::{RCPD, RCPV, RCW, RD, RETV, RG, RLVTT, RTT, TOPPRES};
use fullpos_core::runtime_config::{
    reset_runtime_config, set_runtime_config, snapshot, RuntimeConfig,
};
use fullpos_vertical::column_cumsum::{column_cumsum_strided, ColumnCumsumConfig, CumsumDirection};
use fullpos_vertical::column_integral::{
    column_integral_strided, BoundSpec, ColumnIntegralConfig, VerticalCoord,
};
use fullpos_vertical::conservative_remap::{
    conservative_remap_pressures_strided, ConservativeRemapConfig, ConservativeRemapMethod,
    OutOfBoundsPolicy,
};
use fullpos_vertical::mass_streamfunction::{
    mass_streamfunction_hybrid, BelowSurfacePolicy, MsfHorizontalMap,
};
use fullpos_vertical::sl3d::{
    sl3d_interpolate_pressure, Sl3dBounds, Sl3dHorizontalGrid, Sl3dMethod, Sl3dStencil,
};
use fullpos_vertical::streaming_weather::{
    StreamingPrecipitationTypeAccumulator, StreamingTropopauseAccumulator,
};
use fullpos_vertical::{
    apache_remap_927, cap_saturation_humidity, diagnose_cloud_base_hybrid,
    diagnose_freezing_level_hybrid, diagnose_precipitation_type_hybrid_with_thresholds,
    diagnose_precipitation_type_pressure_with_thresholds, diagnose_srh_geopotential_with_options,
    diagnose_srh_hybrid_with_options, diagnose_tropopause_hybrid_with_config,
    diagnose_tropopause_pressure_with_config, diagnose_wind_gust_with_options, fpcica_hybrid,
    fpcica_hybrid_with_config_and_bounds, fpcica_with_config_and_bounds,
    fpcincape_with_config_and_bounds, gphpre_with_laprxpk, gprh, ApacheConfig, ApacheTarget,
    CapeBounds, CapeConfig, FreezingCrossingMode, PtypeThresholds, StormMotionMode,
    StreamingAccumulator, StridedLayout, SubfreezingMode, SurfaceLayout, ThermodynamicConstants,
    TropopauseConfig,
};

static RUNTIME_CFG_LOCK: Mutex<()> = Mutex::new(());

struct RuntimeConfigGuard {
    previous: RuntimeConfig,
    _lock: MutexGuard<'static, ()>,
}

impl RuntimeConfigGuard {
    fn acquire() -> Self {
        let lock = RUNTIME_CFG_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let previous = snapshot();
        reset_runtime_config();
        Self {
            previous,
            _lock: lock,
        }
    }

    fn apply(&self, mutator: impl FnOnce(&mut RuntimeConfig)) {
        let mut cfg = snapshot();
        mutator(&mut cfg);
        set_runtime_config(cfg).expect("valid test runtime_config");
    }
}

impl Drop for RuntimeConfigGuard {
    fn drop(&mut self) {
        let _ = set_runtime_config(self.previous);
    }
}

fn sample_hybrid_grid(nlev: usize) -> (Vec<f64>, Vec<f64>) {
    let mut ak = vec![0.0_f64; nlev + 1];
    let mut bk = vec![0.0_f64; nlev + 1];
    for k in 0..=nlev {
        let eta = k as f64 / nlev as f64;
        ak[k] = 5000.0 * (1.0 - eta) * eta * 2.0;
        bk[k] = eta * eta;
    }
    ak[0] = 0.0;
    bk[0] = 0.0;
    ak[nlev] = 0.0;
    bk[nlev] = 1.0;
    (ak, bk)
}

#[test]
fn thermodynamic_constants_top_pressure_and_gphpre_runtime_override() {
    let base = ThermodynamicConstants::default();
    assert_eq!(base.top_pressure, TOPPRES);
    assert!(base.is_default());

    let custom = base.with_top_pressure(5.0).unwrap();
    assert_eq!(custom.top_pressure, 5.0);
    assert!(!custom.is_default());

    let full = ThermodynamicConstants::from_overrides_full(
        Some(RD),
        Some(461.5),
        Some(RETV),
        Some(RG),
        Some(RCPD),
        Some(RCPV),
        Some(RCW),
        Some(RLVTT),
        Some(RTT),
        Some(2.5),
    )
    .unwrap();
    assert_eq!(full.top_pressure, 2.5);
    assert!(!full.is_default());

    assert!(base.with_top_pressure(0.0).is_err());
    assert!(base.with_top_pressure(-1.0).is_err());
    assert!(base.with_top_pressure(f64::NAN).is_err());

    let guard = RuntimeConfigGuard::acquire();
    let ak = [10.0, 2000.0, 5000.0, 0.0];
    let bk = [0.0, 0.0, 0.4, 1.0];
    let ps = [100_000.0];
    let res_default = gphpre_with_laprxpk(&ak, &bk, &ps, true).unwrap();

    guard.apply(|c| c.top_pressure_pa = 20.0);
    let res_override = gphpre_with_laprxpk(&ak, &bk, &ps, true).unwrap();
    assert_ne!(res_default.alph[0], res_override.alph[0]);
}

#[test]
fn tropopause_config_overrides_all_modes_and_streaming() {
    let p = [5_000.0, 12_000.0, 22_000.0, 40_000.0, 70_000.0, 100_000.0];
    let t = [212.0, 210.0, 214.0, 240.0, 268.0, 290.0];
    let q = [1.0e-6, 4.0e-6, 6.0e-6, 2.0e-5, 2.0e-3, 1.0e-2];

    let def = TropopauseConfig::default();
    assert!(def.validate().is_ok());

    // mode = 0 (troplev thermal stability)
    let r0_def =
        diagnose_tropopause_pressure_with_config(&t, None, &p, None, 1, 6, true, 0, None, &def)
            .unwrap();
    let mut cfg0 = def;
    cfg0.troplev_n2_threshold = 2.0e-3;
    let r0_hi =
        diagnose_tropopause_pressure_with_config(&t, None, &p, None, 1, 6, true, 0, None, &cfg0)
            .unwrap();
    assert_ne!(r0_def.level_index[0], r0_hi.level_index[0]);

    // mode = 1 (humidity criterion)
    let r1_def =
        diagnose_tropopause_pressure_with_config(&t, Some(&q), &p, None, 1, 6, true, 1, None, &def)
            .unwrap();
    let mut cfg1 = def;
    cfg1.troplev_q_min = 1.0e-4;
    let r1_strict = diagnose_tropopause_pressure_with_config(
        &t,
        Some(&q),
        &p,
        None,
        1,
        6,
        true,
        1,
        None,
        &cfg1,
    )
    .unwrap();
    assert_ne!(r1_def.level_index[0], r1_strict.level_index[0]);

    // mode = 2 (WMO continuous lapse rate) on hybrid levels
    let (ak, bk) = sample_hybrid_grid(8);
    let ps = [100_000.0];
    let t_hyb = [214.0, 210.0, 212.0, 218.0, 232.0, 250.0, 270.0, 290.0];
    let r2_def = diagnose_tropopause_hybrid_with_config(
        &t_hyb, None, 1, 8, &ak, &bk, &ps, None, 2, None, &def,
    )
    .unwrap();
    let mut cfg2 = def;
    cfg2.wmo_lapse_rate = 0.005;
    let r2_looser = diagnose_tropopause_hybrid_with_config(
        &t_hyb, None, 1, 8, &ak, &bk, &ps, None, 2, None, &cfg2,
    )
    .unwrap();
    assert!(r2_looser.pressure[0] >= r2_def.pressure[0]);

    // Invalid TropopauseConfig rejected
    let mut bad = def;
    bad.wmo_p_max_pa = 1000.0;
    assert!(bad.validate().is_err());
    assert!(diagnose_tropopause_pressure_with_config(
        &t, None, &p, None, 1, 6, true, 0, None, &bad
    )
    .is_err());

    // StreamingTropopauseAccumulator custom lapse_rate
    let tc = ThermodynamicConstants::default();
    let mut acc_def =
        StreamingTropopauseAccumulator::new_hybrid(&ak, &bk, &ps, 5_000.0, 50_000.0, tc, 8)
            .unwrap();
    acc_def.update_chunk(0, 8, &t_hyb, 1, 1).unwrap();
    let res_s_def = acc_def.finalize().unwrap();

    let mut acc_custom = StreamingTropopauseAccumulator::new_hybrid_with_lapse_rate(
        &ak, &bk, &ps, 5_000.0, 50_000.0, tc, 8, 0.005,
    )
    .unwrap();
    acc_custom.update_chunk(0, 8, &t_hyb, 1, 1).unwrap();
    let res_s_custom = acc_custom.finalize().unwrap();
    assert!(res_s_custom.pressure[0] >= res_s_def.pressure[0]);
    assert!(StreamingTropopauseAccumulator::new_hybrid_with_lapse_rate(
        &ak,
        &bk,
        &ps,
        5_000.0,
        50_000.0,
        tc,
        8,
        f64::NAN,
    )
    .is_err());
}

#[test]
fn ptype_thresholds_and_streaming_ptype_overrides() {
    let p = [50_000.0, 70_000.0, 85_000.0, 92_500.0, 100_000.0];
    let t = [255.0, 265.0, 275.0, 274.2, 274.0];

    let def = PtypeThresholds::default();
    assert!(def.validate().is_ok());

    let ptype_def = diagnose_precipitation_type_pressure_with_thresholds(
        StridedLayout::Full3D(&t),
        StridedLayout::Uniform1D(&p),
        None,
        None,
        None,
        1,
        5,
        1,
        false,
        0.0,
        None,
        &def,
    )
    .unwrap();

    let mut cold_melt = def;
    cold_melt.t_melt = 280.0;
    let ptype_cold = diagnose_precipitation_type_pressure_with_thresholds(
        StridedLayout::Full3D(&t),
        StridedLayout::Uniform1D(&p),
        None,
        None,
        None,
        1,
        5,
        1,
        false,
        0.0,
        None,
        &cold_melt,
    )
    .unwrap();
    assert_ne!(ptype_def, ptype_cold);
    assert_eq!(ptype_cold[0], 5);

    let (ak, bk) = sample_hybrid_grid(5);
    let ps = [100_000.0];
    let mut low_rain = def;
    low_rain.t_sfc_rain_offset = 0.2;
    let ptype_hyb = diagnose_precipitation_type_hybrid_with_thresholds(
        StridedLayout::Full3D(&t),
        None,
        &ak,
        &bk,
        SurfaceLayout::Spatial1D(&ps),
        None,
        None,
        1,
        5,
        1,
        false,
        0.0,
        None,
        &low_rain,
    )
    .unwrap();
    assert_eq!(ptype_hyb[0], 1);

    let mut bad = def;
    bad.t_melt = -1.0;
    assert!(bad.validate().is_err());

    let tc = ThermodynamicConstants::default();
    let t_stream = [255.0, 265.0, 270.0, 271.0, 273.5];
    let mono_stream_def = diagnose_precipitation_type_hybrid_with_thresholds(
        StridedLayout::Full3D(&t_stream),
        None,
        &ak,
        &bk,
        SurfaceLayout::Spatial1D(&ps),
        None,
        None,
        1,
        5,
        1,
        false,
        0.0,
        None,
        &def,
    )
    .unwrap();
    let mut acc_def =
        StreamingPrecipitationTypeAccumulator::new_hybrid(&ak, &bk, &ps, 0.0, tc, 8).unwrap();
    acc_def.update_chunk(0, 5, &t_stream, None, 1, 1).unwrap();
    let out_def = acc_def.finalize().unwrap();

    let mut acc_custom = StreamingPrecipitationTypeAccumulator::new_hybrid_with_thresholds(
        &ak,
        &bk,
        &ps,
        0.0,
        tc,
        8,
        Some(273.15),
        0.2,
    )
    .unwrap();
    acc_custom
        .update_chunk(0, 5, &t_stream, None, 1, 1)
        .unwrap();
    let out_custom = acc_custom.finalize().unwrap();
    assert_eq!(out_def[0], f64::from(mono_stream_def[0]));
    assert_eq!(out_def[0], 6.0);
    assert_eq!(out_custom[0], 1.0);
    assert!(
        StreamingPrecipitationTypeAccumulator::new_hybrid_with_thresholds(
            &ak,
            &bk,
            &ps,
            10_000.0,
            tc,
            8,
            Some(f64::NAN),
            2.0,
        )
        .is_err()
    );
}

#[test]
fn cape_bounds_srh_deviation_and_wind_gust_options() {
    let p = [10_000.0, 25_000.0, 50_000.0, 70_000.0, 85_000.0, 100_000.0];
    let t = [205.0, 222.0, 252.0, 274.0, 286.0, 298.0];
    let q = [1e-6, 1e-5, 1e-3, 4e-3, 1.1e-2, 1.8e-2];
    let cfg = CapeConfig {
        cape_type: 1,
        ..CapeConfig::default()
    };

    let def_bounds = CapeBounds::default();
    assert!(def_bounds.validate().is_ok());

    let res_a =
        fpcincape_with_config_and_bounds(&t, &q, &p, 1, 6, true, 6, &cfg, None, &def_bounds)
            .unwrap();
    let mut tighter_bounds = def_bounds;
    tighter_bounds.t_max = 290.0;
    let res_b =
        fpcincape_with_config_and_bounds(&t, &q, &p, 1, 6, true, 6, &cfg, None, &tighter_bounds)
            .unwrap();
    assert_ne!(res_a.cape[0], res_b.cape[0]);

    let res_cica =
        fpcica_with_config_and_bounds(&t, &q, &p, 1, 6, true, None, &cfg, None, &tighter_bounds)
            .unwrap();
    assert_eq!(res_cica.cape[0], res_b.cape[0]);

    let (ak, bk) = sample_hybrid_grid(6);
    let ps = [100_000.0];
    let res_hyb = fpcica_hybrid_with_config_and_bounds(
        &t,
        &q,
        1,
        6,
        &ak,
        &bk,
        &ps,
        None,
        &cfg,
        None,
        &tighter_bounds,
    )
    .unwrap();
    let _: f64 = res_hyb.cape[0];
    assert!(res_hyb.cape[0].is_finite());

    let mut bad_bounds = def_bounds;
    bad_bounds.t_min = 500.0;
    assert!(bad_bounds.validate().is_err());

    // Bunkers deviation in diagnose_srh_hybrid_with_options and diagnose_srh_geopotential_with_options
    let u = [20.0_f64, 18.0, 14.0, 10.0, 6.0, 2.0];
    let v = [0.0_f64, 2.0, 4.0, 6.0, 4.0, 0.0];
    let geop: Vec<f64> = [15000.0, 10500.0, 5600.0, 3000.0, 1450.0, 100.0]
        .iter()
        .map(|&z| z * RG)
        .collect();
    let orog = [0.0];

    let srh_g0 = diagnose_srh_geopotential_with_options(
        &u,
        &v,
        &geop,
        &orog,
        None,
        None,
        1,
        6,
        3000.0,
        StormMotionMode::BunkersRight,
        None,
        None,
        None,
        0.0,
    )
    .unwrap();
    let srh_g15 = diagnose_srh_geopotential_with_options(
        &u,
        &v,
        &geop,
        &orog,
        None,
        None,
        1,
        6,
        3000.0,
        StormMotionMode::BunkersRight,
        None,
        None,
        None,
        15.0,
    )
    .unwrap();
    assert_ne!(srh_g0.storm_u[0], srh_g15.storm_u[0]);

    let srh_h12 = diagnose_srh_hybrid_with_options(
        &u,
        &v,
        &t,
        None,
        1,
        6,
        &ak,
        &bk,
        &ps,
        &orog,
        3000.0,
        StormMotionMode::BunkersLeft,
        None,
        None,
        None,
        12.0,
    )
    .unwrap();
    assert!(srh_h12.srh[0].is_finite());
    assert!(diagnose_srh_hybrid_with_options(
        &u,
        &v,
        &t,
        None,
        1,
        6,
        &ak,
        &bk,
        &ps,
        &orog,
        3000.0,
        StormMotionMode::BunkersRight,
        None,
        None,
        None,
        -1.0,
    )
    .is_err());

    // Wind gust von_karman option
    let u10 = [10.0_f64];
    let g_def = diagnose_wind_gust_with_options(
        &u10, None, None, None, None, None, None, None, None, None, None, None, 7.2, 0.6, 1000.0,
        0.1, 1e-4, 1e-3, None, 0.4,
    )
    .unwrap();
    let g_half = diagnose_wind_gust_with_options(
        &u10, None, None, None, None, None, None, None, None, None, None, None, 7.2, 0.6, 1000.0,
        0.1, 1e-4, 1e-3, None, 0.2,
    )
    .unwrap();
    assert!(g_def[0] > g_half[0]);
    assert!(diagnose_wind_gust_with_options(
        &u10, None, None, None, None, None, None, None, None, None, None, None, 7.2, 0.6, 1000.0,
        0.1, 1e-4, 1e-3, None, 0.0,
    )
    .is_err());
}

#[test]
fn runtime_config_guards_and_tile_invariance() {
    let guard = RuntimeConfigGuard::acquire();

    // 1. saturation_q_max override
    let q_sat_hi = cap_saturation_humidity(&[380.0], &[0.9], &[1000.0], 1, 1, true).unwrap();
    guard.apply(|c| c.saturation_q_max = 0.05);
    let q_sat_lo = cap_saturation_humidity(&[380.0], &[0.9], &[1000.0], 1, 1, true).unwrap();
    assert!(q_sat_lo[0] < q_sat_hi[0]);

    // 2. weno_eps override
    reset_runtime_config();
    let nlat = 6_usize;
    let nlon = 8_usize;
    let nloen = vec![nlon; nlat];
    let src_lats_rad: Vec<f64> = (0..nlat)
        .map(|i| (35.0 - (i as f64) * 10.0).to_radians())
        .collect();
    let grid = Sl3dHorizontalGrid::new(&nloen, &src_lats_rad, 0.0, false).unwrap();
    let src_p = [100.0_f64, 300.0, 500.0, 700.0, 900.0, 1000.0];
    let sl_vals = [10.0_f64, 13.0, 20.0, 42.0, 42.5, 42.8];
    let mut sl_data = vec![0.0_f64; src_p.len() * grid.npts_horiz];
    for (k, &val) in sl_vals.iter().enumerate() {
        for h in 0..grid.npts_horiz {
            sl_data[k * grid.npts_horiz + h] = val;
        }
    }
    let tgt_lats = [5.0_f64.to_radians()];
    let tgt_lons = [45.0_f64.to_radians()];
    let tgt_p = [580.0_f64];
    let w_def = sl3d_interpolate_pressure(
        &sl_data,
        1,
        &grid,
        &src_p,
        &tgt_lats,
        &tgt_lons,
        &tgt_p,
        Sl3dMethod::Weno,
        Sl3dStencil::Compact,
        false,
        Sl3dBounds::Clamp,
    )
    .unwrap();
    guard.apply(|c| c.weno_eps = 50.0);
    let w_big_eps = sl3d_interpolate_pressure(
        &sl_data,
        1,
        &grid,
        &src_p,
        &tgt_lats,
        &tgt_lons,
        &tgt_p,
        Sl3dMethod::Weno,
        Sl3dStencil::Compact,
        false,
        Sl3dBounds::Clamp,
    )
    .unwrap();
    assert_ne!(w_def, w_big_eps);

    // 3. cape_* runtime_config override picked up by fpcica_hybrid
    reset_runtime_config();
    let (ak, bk) = sample_hybrid_grid(6);
    let ps_one = [100_000.0];
    let t_one = [195.0, 210.0, 225.0, 245.0, 262.0, 298.0];
    let q_one = [1e-6, 1e-5, 1e-3, 4e-3, 1.1e-2, 1.8e-2];
    let cape_cfg = CapeConfig {
        cape_type: 1,
        ..CapeConfig::default()
    };
    let c_def = fpcica_hybrid(&t_one, &q_one, 1, 6, &ak, &bk, &ps_one, None, &cape_cfg).unwrap();
    guard.apply(|c| c.cape_t_max = 290.0);
    let c_mod = fpcica_hybrid(&t_one, &q_one, 1, 6, &ak, &bk, &ps_one, None, &cape_cfg).unwrap();
    assert_ne!(c_def.cape[0], c_mod.cape[0]);

    // 4. Tile-size invariance across tiny and oversized tiles (> 64 / > 128 / > 256)
    reset_runtime_config();
    let ncol = 1024_usize;
    let nlev = 6_usize;
    let mut t_grid = vec![0.0_f64; ncol * nlev];
    let mut q_grid = vec![0.0_f64; ncol * nlev];
    let mut ps_grid = vec![0.0_f64; ncol];
    let cc_grid = vec![0.6_f64; ncol * nlev];
    let u_grid = vec![5.0_f64; ncol * nlev];
    let v_grid = vec![2.0_f64; ncol * nlev];
    let orog_zero = vec![0.0_f64; ncol];
    let ts_grid = vec![280.0_f64; ncol];
    for j in 0..ncol {
        ps_grid[j] = 100_000.0 - (j as f64) * 2.0;
        for k in 0..nlev {
            t_grid[j * nlev + k] = 210.0 + (k as f64) * 16.0 + ((j % 7) as f64) * 0.2;
            q_grid[j * nlev + k] = 1.0e-4 * (k + 1) as f64;
        }
    }

    // Strided layout (1 outer, nlev, n_inner=ncol) exercises multi-column sub-tiles (`> 64`)
    let mut t_strided = vec![0.0_f64; nlev * ncol];
    let mut p_half_strided = vec![0.0_f64; (nlev + 1) * ncol];
    for j in 0..ncol {
        for k in 0..nlev {
            t_strided[k * ncol + j] = t_grid[j * nlev + k];
        }
        for k in 0..=nlev {
            p_half_strided[k * ncol + j] = ak[k] + bk[k] * ps_grid[j];
        }
    }

    let rh_a = gprh(
        &t_grid, &q_grid, &src_p, ncol, nlev, true, true, true, 0.0, 1.0,
    )
    .unwrap();
    let fz_a = diagnose_freezing_level_hybrid(
        StridedLayout::Full3D(&t_strided),
        None,
        &ak,
        &bk,
        SurfaceLayout::Full2D(&ps_grid),
        None,
        1,
        nlev,
        ncol,
        273.15,
        FreezingCrossingMode::Highest,
        SubfreezingMode::Surface,
    )
    .unwrap();
    let cb_a = diagnose_cloud_base_hybrid(
        StridedLayout::Full3D(&cc_grid),
        &ak,
        &bk,
        SurfaceLayout::Full2D(&ps_grid),
        Some(StridedLayout::Full3D(&t_strided)),
        None,
        None,
        1,
        nlev,
        ncol,
        0.01,
        0.5,
        false,
        true,
    )
    .unwrap();
    let p_half_1d = [0.0_f64, 200.0, 400.0, 600.0, 800.0, 950.0, 1050.0];
    let p_half_tgt = [0.0_f64, 350.0, 750.0, 1050.0];
    let ci_a = column_integral_strided(
        &t_strided,
        1,
        nlev,
        ncol,
        VerticalCoord::HalfPressures {
            p_half: &p_half_strided,
            is_1d: false,
            ps: Some(&ps_grid),
        },
        BoundSpec::None,
        BoundSpec::None,
        ColumnIntegralConfig::default(),
    )
    .unwrap();
    let cs_a = column_cumsum_strided(
        &t_strided,
        1,
        nlev,
        ncol,
        VerticalCoord::HalfPressures {
            p_half: &p_half_strided,
            is_1d: false,
            ps: Some(&ps_grid),
        },
        BoundSpec::None,
        BoundSpec::None,
        ColumnCumsumConfig {
            direction: CumsumDirection::TopDown,
            ..ColumnCumsumConfig::default()
        },
    )
    .unwrap();
    let cr_a = conservative_remap_pressures_strided(
        &t_strided,
        1,
        nlev,
        ncol,
        &p_half_1d,
        true,
        &p_half_tgt,
        3,
        true,
        ConservativeRemapConfig {
            method: ConservativeRemapMethod::PiecewiseConstant,
            out_of_bounds: OutOfBoundsPolicy::Nan,
            ..ConservativeRemapConfig::default()
        },
    )
    .unwrap();
    let dst_p_pa = [25_000.0_f64, 62_000.0, 85_000.0];
    let ap_a = apache_remap_927(
        ncol,
        nlev,
        3,
        &t_grid,
        Some(&u_grid),
        Some(&v_grid),
        Some(&q_grid),
        &[],
        &ak,
        &bk,
        &ps_grid,
        ApacheTarget::Constant(&dst_p_pa),
        None,
        Some(&orog_zero),
        Some(&orog_zero),
        Some(&ts_grid),
        Some(&ts_grid),
        ApacheConfig::default(),
    )
    .unwrap();
    let bin_of_point: Vec<u32> = (0..ncol)
        .map(|j| if j < ncol / 2 { 0 } else { 1 })
        .collect();
    let hmap = MsfHorizontalMap::OneToOne {
        npoints: ncol,
        n_axis: 2,
        axis_coords_deg: vec![-10.0, 10.0],
        bin_of_point,
        weight_of_point: vec![1000.0; ncol],
    };
    let wind_msf: Vec<f64> = (0..nlev * ncol).map(|i| 1.0 + (i % 5) as f64).collect();
    let tc_def = ThermodynamicConstants::default();
    let msf_a = mass_streamfunction_hybrid(
        &wind_msf,
        1,
        nlev,
        &hmap,
        &ak,
        &bk,
        &ps_grid,
        &dst_p_pa,
        BelowSurfacePolicy::Mask,
        false,
        None,
        &tc_def,
    )
    .unwrap();

    for &(vt, st, rh, sd, ap, ws, gc) in
        &[(7, 5, 11, 9, 13, 8, 17), (384, 320, 300, 192, 160, 96, 512)]
    {
        guard.apply(|c| {
            c.vertical_tile_cols = vt;
            c.stream_tile_cols = st;
            c.rh_tile_cols = rh;
            c.strided_tile_cols = sd;
            c.apache_strided_tile_cols = ap;
            c.weather_sub_tile_cols = ws;
            c.gust_chunk_size = gc;
        });

        let rh_b = gprh(
            &t_grid, &q_grid, &src_p, ncol, nlev, true, true, true, 0.0, 1.0,
        )
        .unwrap();
        assert_eq!(rh_a, rh_b);

        let fz_b = diagnose_freezing_level_hybrid(
            StridedLayout::Full3D(&t_strided),
            None,
            &ak,
            &bk,
            SurfaceLayout::Full2D(&ps_grid),
            None,
            1,
            nlev,
            ncol,
            273.15,
            FreezingCrossingMode::Highest,
            SubfreezingMode::Surface,
        )
        .unwrap();
        assert_eq!(fz_a.height, fz_b.height);

        let cb_b = diagnose_cloud_base_hybrid(
            StridedLayout::Full3D(&cc_grid),
            &ak,
            &bk,
            SurfaceLayout::Full2D(&ps_grid),
            Some(StridedLayout::Full3D(&t_strided)),
            None,
            None,
            1,
            nlev,
            ncol,
            0.01,
            0.5,
            false,
            true,
        )
        .unwrap();
        assert_eq!(cb_a.cloud_base, cb_b.cloud_base);

        let ci_b = column_integral_strided(
            &t_strided,
            1,
            nlev,
            ncol,
            VerticalCoord::HalfPressures {
                p_half: &p_half_strided,
                is_1d: false,
                ps: Some(&ps_grid),
            },
            BoundSpec::None,
            BoundSpec::None,
            ColumnIntegralConfig::default(),
        )
        .unwrap();
        assert_eq!(ci_a, ci_b);

        let cs_b = column_cumsum_strided(
            &t_strided,
            1,
            nlev,
            ncol,
            VerticalCoord::HalfPressures {
                p_half: &p_half_strided,
                is_1d: false,
                ps: Some(&ps_grid),
            },
            BoundSpec::None,
            BoundSpec::None,
            ColumnCumsumConfig {
                direction: CumsumDirection::TopDown,
                ..ColumnCumsumConfig::default()
            },
        )
        .unwrap();
        assert_eq!(cs_a, cs_b);

        let cr_b = conservative_remap_pressures_strided(
            &t_strided,
            1,
            nlev,
            ncol,
            &p_half_1d,
            true,
            &p_half_tgt,
            3,
            true,
            ConservativeRemapConfig {
                method: ConservativeRemapMethod::PiecewiseConstant,
                out_of_bounds: OutOfBoundsPolicy::Nan,
                ..ConservativeRemapConfig::default()
            },
        )
        .unwrap();
        assert_eq!(cr_a, cr_b);

        let ap_b = apache_remap_927(
            ncol,
            nlev,
            3,
            &t_grid,
            Some(&u_grid),
            Some(&v_grid),
            Some(&q_grid),
            &[],
            &ak,
            &bk,
            &ps_grid,
            ApacheTarget::Constant(&dst_p_pa),
            None,
            Some(&orog_zero),
            Some(&orog_zero),
            Some(&ts_grid),
            Some(&ts_grid),
            ApacheConfig::default(),
        )
        .unwrap();
        assert_eq!(ap_a.temperature, ap_b.temperature);

        let msf_b = mass_streamfunction_hybrid(
            &wind_msf,
            1,
            nlev,
            &hmap,
            &ak,
            &bk,
            &ps_grid,
            &dst_p_pa,
            BelowSurfacePolicy::Mask,
            false,
            None,
            &tc_def,
        )
        .unwrap();
        assert_eq!(msf_a, msf_b);
    }
}
