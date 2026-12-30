use fullpos_core::FullposError;
use fullpos_vertical::{
    diagnose_cloud_base_hybrid, diagnose_freezing_level_hybrid, diagnose_precipitation_type_hybrid,
    diagnose_srh_hybrid, diagnose_srh_hybrid_with_bunkers, diagnose_tropopause_hybrid_with_config,
    fpcica_hybrid_with_config_and_bounds, fpcincape, BoundSpec, BudgetConfig, BunkersConfig,
    CapeBounds, CapeConfig, FreezingCrossingMode, HydrostaticStreamState, PtypeOptions,
    StormMotionMode, StreamingAccumulator, StreamingBudgetAccumulator, StreamingCapeCinAccumulator,
    StreamingCloudBaseAccumulator, StreamingColumnIntegralAccumulator, StreamingColumnIntegralMode,
    StreamingFreezingLevelAccumulator, StreamingPrecipitationTypeAccumulator,
    StreamingSrhAccumulator, StreamingTropopauseAccumulator, StreamingWindGustAccumulator,
    StridedLayout, SubfreezingMode, SurfaceLayout, ThermodynamicConstants, TropopauseConfig,
    TropopauseOptions,
};

fn build_l20_hybrid() -> (Vec<f64>, Vec<f64>) {
    let nlev = 20usize;
    let mut ak = Vec::with_capacity(nlev + 1);
    let mut bk = Vec::with_capacity(nlev + 1);
    for k in 0..=nlev {
        let eta = (k as f64) / (nlev as f64);
        if k <= 4 {
            ak.push(100.0 + eta * 12_000.0);
            bk.push(0.0);
        } else {
            let sig = ((k - 4) as f64) / ((nlev - 4) as f64);
            ak.push(2_500.0 * (1.0 - sig));
            bk.push(sig * sig * (3.0 - 2.0 * sig));
        }
    }
    ak[0] = 0.0;
    bk[0] = 0.0;
    ak[nlev] = 0.0;
    bk[nlev] = 1.0;
    (ak, bk)
}

fn synthetic_profiles(
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    ak: &[f64],
    bk: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let ncol = n_outer * n_inner;
    let mut ps = vec![0.0_f64; ncol];
    let mut orog = vec![0.0_f64; ncol];
    let mut t = vec![0.0_f64; ncol * nlev];
    let mut q = vec![0.0_f64; ncol * nlev];
    let mut u = vec![0.0_f64; ncol * nlev];
    let mut v = vec![0.0_f64; ncol * nlev];

    for o in 0..n_outer {
        for ci in 0..n_inner {
            let j = o * n_inner + ci;
            ps[j] = 96_000.0 + 4_500.0 * ((j as f64) * 0.7).sin();
            orog[j] = 1_500.0 + 800.0 * ((j as f64) * 0.4).cos();
            for k in 0..nlev {
                let p_mid = 0.5 * (ak[k] + bk[k] * ps[j] + ak[k + 1] + bk[k + 1] * ps[j]);
                let sig = (p_mid / ps[j]).clamp(0.001, 1.0);
                let idx = if n_inner == 1 {
                    j * nlev + k
                } else {
                    (o * nlev + k) * n_inner + ci
                };
                let tk = if sig > 0.22 {
                    218.0 + 70.0 * (sig - 0.22) + 3.0 * ((j as f64) * 0.3 + sig * 4.0).sin()
                } else {
                    218.0 + 18.0 * (0.22 - sig)
                };
                t[idx] = tk;
                q[idx] = 0.015 * sig.powi(3) * (1.0 + 0.1 * ((j as f64) * 0.5).cos());
                u[idx] = 5.0 + 25.0 * (1.0 - sig) + 3.0 * ((k as f64) * 0.2 + j as f64).sin();
                v[idx] = -3.0 + 12.0 * (1.0 - sig) * ((j as f64) * 0.4).cos();
            }
        }
    }
    (ps, orog, t, q, u, v)
}

fn slice_chunk<T: Copy>(
    full: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    k_start: usize,
    k_stop: usize,
) -> Vec<T> {
    let cl = k_stop - k_start;
    let mut out = Vec::with_capacity(n_outer * cl * n_inner);
    if n_inner == 1 {
        for j in 0..n_outer {
            let base = j * nlev + k_start;
            out.extend_from_slice(&full[base..base + cl]);
        }
    } else {
        for o in 0..n_outer {
            let base = (o * nlev + k_start) * n_inner;
            out.extend_from_slice(&full[base..base + cl * n_inner]);
        }
    }
    out
}

fn chunk_ranges_bottom_up(nlev: usize, chunk_levels: usize) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut stop = nlev;
    while stop > 0 {
        let start = stop.saturating_sub(chunk_levels);
        ranges.push((start, stop));
        stop = start;
    }
    ranges
}

#[test]
fn test_weather_streaming_masked_surface_pressure_parity() {
    let (ak, bk) = build_l20_hybrid();
    let nlev = ak.len() - 1;
    let tc = ThermodynamicConstants::default();

    for &(n_outer, n_inner) in &[(4usize, 1usize), (2usize, 2usize)] {
        let ncol = n_outer * n_inner;
        let (mut ps, orog, mut t, q, u, v) = synthetic_profiles(n_outer, nlev, n_inner, &ak, &bk);
        for tk in &mut t {
            *tk += 10.0;
        }
        let z_sfc: Vec<f64> = orog.iter().map(|&phi| phi / tc.g).collect();
        let valid_ps0 = ps[0];
        // Column 0 valid; columns 1..3 masked with NaN, zero, and negative surface pressure.
        ps[1] = f64::NAN;
        ps[2] = 0.0;
        ps[3] = -500.0;

        let mut cc = vec![0.0_f64; ncol * nlev];
        for o in 0..n_outer {
            for k in 0..nlev {
                for ci in 0..n_inner {
                    let idx = if n_inner == 1 {
                        o * nlev + k
                    } else {
                        (o * nlev + k) * n_inner + ci
                    };
                    cc[idx] = if k == nlev - 4 { 0.8 } else { 0.0 };
                }
            }
        }
        let precip = vec![1.0e-3_f64; ncol];
        let u10 = vec![6.0_f64; ncol];
        let v10 = vec![2.0_f64; ncol];
        let storm_u = vec![4.0_f64; ncol];
        let storm_v = vec![1.0_f64; ncol];
        let ranges = chunk_ranges_bottom_up(nlev, 5);

        // 1. Freezing level: exact parity against monolithic diagnose_freezing_level_hybrid
        let mono_fl = diagnose_freezing_level_hybrid(
            StridedLayout::Full3D(&t),
            Some(StridedLayout::Full3D(&q)),
            &ak,
            &bk,
            SurfaceLayout::Full2D(&ps),
            Some(SurfaceLayout::Full2D(&z_sfc)),
            n_outer,
            nlev,
            n_inner,
            273.15,
            FreezingCrossingMode::Highest,
            SubfreezingMode::Nan,
        )
        .unwrap();
        let mut fl_acc = StreamingFreezingLevelAccumulator::new_hybrid(
            &ak,
            &bk,
            &ps,
            Some(&z_sfc),
            273.15,
            FreezingCrossingMode::Highest,
            SubfreezingMode::Nan,
            tc,
            8,
        )
        .unwrap();
        for _pass in 0..2 {
            let mut last_done = false;
            for &(ks, ke) in &ranges {
                let tc_c = slice_chunk(&t, n_outer, nlev, n_inner, ks, ke);
                let qc_c = slice_chunk(&q, n_outer, nlev, n_inner, ks, ke);
                last_done = fl_acc
                    .update_chunk(ks, ke, &tc_c, Some(&qc_c), n_outer, n_inner)
                    .unwrap();
            }
            assert!(
                last_done,
                "freezing level should report completion after all levels"
            );
            let fl = fl_acc.finalize().unwrap();
            assert!(fl.height[0].is_finite());
            assert!((fl.height[0] - mono_fl.height[0]).abs() <= 1e-10);
            assert!((fl.pressure[0] - mono_fl.pressure[0]).abs() <= 1e-8);
            for j in 1..ncol {
                assert!(mono_fl.height[j].is_nan());
                assert!(fl.height[j].is_nan());
                assert!(fl.height_above_orography[j].is_nan());
                assert!(fl.pressure[j].is_nan());
            }
            fl_acc.reset();
        }

        // 2. Cloud base: exact parity against monolithic diagnose_cloud_base_hybrid
        let mono_cb = diagnose_cloud_base_hybrid(
            StridedLayout::Full3D(&cc),
            &ak,
            &bk,
            SurfaceLayout::Full2D(&ps),
            Some(StridedLayout::Full3D(&t)),
            Some(StridedLayout::Full3D(&q)),
            Some(SurfaceLayout::Full2D(&z_sfc)),
            n_outer,
            nlev,
            n_inner,
            0.2,
            0.5,
            false,
            false,
        )
        .unwrap();
        let mut cb_acc =
            StreamingCloudBaseAccumulator::new_hybrid(&ak, &bk, &ps, Some(&z_sfc), 0.2, 0.5, tc, 8)
                .unwrap();
        for _pass in 0..2 {
            for &(ks, ke) in &ranges {
                let ccc = slice_chunk(&cc, n_outer, nlev, n_inner, ks, ke);
                let tc_c = slice_chunk(&t, n_outer, nlev, n_inner, ks, ke);
                let qc_c = slice_chunk(&q, n_outer, nlev, n_inner, ks, ke);
                if cb_acc
                    .update_chunk(ks, ke, &ccc, &tc_c, Some(&qc_c), n_outer, n_inner)
                    .unwrap()
                {
                    break;
                }
            }
            let cb = cb_acc.finalize().unwrap();
            assert!(cb.cloud_base[0].is_finite());
            assert!((cb.cloud_base[0] - mono_cb.cloud_base[0]).abs() <= 1e-10);
            assert!((cb.ceiling[0] - mono_cb.ceiling[0]).abs() <= 1e-10);
            for j in 1..ncol {
                assert!(mono_cb.cloud_base[j].is_nan());
                assert!(cb.cloud_base[j].is_nan());
                assert!(cb.ceiling[j].is_nan());
                assert!(cb.cloud_base_above_orography[j].is_nan());
                assert!(cb.ceiling_above_orography[j].is_nan());
            }
            cb_acc.reset();
        }

        // 3. SRH: valid column matches monolithic, masked columns emit NaN
        let mut u0 = Vec::with_capacity(nlev);
        let mut v0 = Vec::with_capacity(nlev);
        let mut t0 = Vec::with_capacity(nlev);
        let mut q0 = Vec::with_capacity(nlev);
        for k in 0..nlev {
            let idx = if n_inner == 1 { k } else { k * n_inner };
            u0.push(u[idx]);
            v0.push(v[idx]);
            t0.push(t[idx]);
            q0.push(q[idx]);
        }
        let mono_srh0 = diagnose_srh_hybrid(
            &u0,
            &v0,
            &t0,
            Some(&q0),
            1,
            nlev,
            &ak,
            &bk,
            &[valid_ps0],
            &[orog[0]],
            3000.0,
            StormMotionMode::Explicit,
            Some(&[storm_u[0]]),
            Some(&[storm_v[0]]),
        )
        .unwrap();
        let mut srh_acc = StreamingSrhAccumulator::new_hybrid(
            &ak,
            &bk,
            &ps,
            Some(&orog),
            3000.0,
            &storm_u,
            &storm_v,
            tc,
            8,
        )
        .unwrap();
        for _pass in 0..2 {
            for &(ks, ke) in &ranges {
                let uc = slice_chunk(&u, n_outer, nlev, n_inner, ks, ke);
                let vc = slice_chunk(&v, n_outer, nlev, n_inner, ks, ke);
                let tc_c = slice_chunk(&t, n_outer, nlev, n_inner, ks, ke);
                let qc_c = slice_chunk(&q, n_outer, nlev, n_inner, ks, ke);
                if srh_acc
                    .update_chunk(ks, ke, &uc, &vc, &tc_c, Some(&qc_c), n_outer, n_inner)
                    .unwrap()
                {
                    break;
                }
            }
            let srh = srh_acc.finalize().unwrap();
            assert!(srh.srh[0].is_finite());
            assert!((srh.srh[0] - mono_srh0.srh[0]).abs() <= 1e-10);
            for j in 1..ncol {
                assert!(srh.srh[j].is_nan(), "expected NaN srh for masked col {j}");
            }
            srh_acc.reset();
        }

        // 4. Wind gust: valid column finite and matches single-column reference, masked columns NaN
        let mut wg_ref = StreamingWindGustAccumulator::new_hybrid(
            &ak,
            &bk,
            &[valid_ps0],
            &[u10[0]],
            &[v10[0]],
            0.3,
            8,
        )
        .unwrap();
        for &(ks, ke) in &ranges {
            if wg_ref
                .update_chunk(ks, ke, &u0[ks..ke], &v0[ks..ke], 1, 1)
                .unwrap()
            {
                break;
            }
        }
        let gust_ref0 = wg_ref.finalize().unwrap()[0];
        let mut wg_acc =
            StreamingWindGustAccumulator::new_hybrid(&ak, &bk, &ps, &u10, &v10, 0.3, 8).unwrap();
        for _pass in 0..2 {
            for &(ks, ke) in &ranges {
                let uc = slice_chunk(&u, n_outer, nlev, n_inner, ks, ke);
                let vc = slice_chunk(&v, n_outer, nlev, n_inner, ks, ke);
                if wg_acc
                    .update_chunk(ks, ke, &uc, &vc, n_outer, n_inner)
                    .unwrap()
                {
                    break;
                }
            }
            let gust = wg_acc.finalize().unwrap();
            assert!(gust[0].is_finite());
            assert!((gust[0] - gust_ref0).abs() <= 1e-12);
            for j in 1..ncol {
                assert!(gust[j].is_nan(), "expected NaN gust for masked col {j}");
            }
            wg_acc.reset();
        }

        // 5. Precipitation type: exact parity against monolithic (masked columns emit 0.0)
        let mono_pt = diagnose_precipitation_type_hybrid(
            StridedLayout::Full3D(&t),
            None,
            &ak,
            &bk,
            SurfaceLayout::Full2D(&ps),
            None,
            Some(SurfaceLayout::Full2D(&precip)),
            n_outer,
            nlev,
            n_inner,
            false,
            0.0,
        )
        .unwrap();
        let mut pt_acc = StreamingPrecipitationTypeAccumulator::new_hybrid_with_options(
            &ak,
            &bk,
            &ps,
            PtypeOptions {
                top_pressure_pa: 0.0,
                constants: Some(&tc),
                ..PtypeOptions::default()
            },
            8,
        )
        .unwrap();
        for _pass in 0..2 {
            for &(ks, ke) in &ranges {
                let tc_c = slice_chunk(&t, n_outer, nlev, n_inner, ks, ke);
                if pt_acc
                    .update_chunk(ks, ke, &tc_c, Some(&precip), n_outer, n_inner)
                    .unwrap()
                {
                    break;
                }
            }
            let pt = pt_acc.finalize().unwrap();
            assert_eq!(pt[0] as i32, mono_pt[0]);
            for j in 1..ncol {
                assert_eq!(mono_pt[j], 0);
                assert_eq!(pt[j], 0.0);
            }
            pt_acc.reset();
        }

        // 6. CAPE/CIN: valid column matches monolithic, masked columns emit NaN / -1
        let mut p3d0 = Vec::with_capacity(nlev);
        for k in 0..nlev {
            p3d0.push(0.5 * (ak[k] + bk[k] * valid_ps0 + ak[k + 1] + bk[k + 1] * valid_ps0));
        }
        let cape_cfg = CapeConfig {
            cape_type: 1,
            ..CapeConfig::default()
        };
        let mono_cape0 =
            fpcincape(&t0, &q0, &p3d0, 1, nlev, false, nlev as i32, &cape_cfg).unwrap();
        let mut cape_acc = StreamingCapeCinAccumulator::new_hybrid(
            &ak,
            &bk,
            &ps,
            Some(&orog),
            cape_cfg,
            0.0,
            tc,
            8,
        )
        .unwrap();
        for _pass in 0..2 {
            for &(ks, ke) in &ranges {
                let tc_c = slice_chunk(&t, n_outer, nlev, n_inner, ks, ke);
                let qc_c = slice_chunk(&q, n_outer, nlev, n_inner, ks, ke);
                if cape_acc
                    .update_chunk(ks, ke, &tc_c, &qc_c, n_outer, n_inner)
                    .unwrap()
                {
                    break;
                }
            }
            let cc_res = cape_acc.finalize().unwrap();
            assert!((cc_res.cape[0] - mono_cape0.cape[0]).abs() <= 1e-10);
            assert!((cc_res.cin[0] - mono_cape0.cin[0]).abs() <= 1e-10);
            for j in 1..ncol {
                assert!(cc_res.cape[j].is_nan());
                assert!(cc_res.cin[j].is_nan());
                assert_eq!(cc_res.lcl_level[j], -1);
                assert_eq!(cc_res.lfc_level[j], -1);
                assert_eq!(cc_res.el_level[j], -1);
                assert!(cc_res.lcl_pressure[j].is_nan());
            }
            cape_acc.reset();
        }

        // 7. Tropopause: valid column matches monolithic, masked columns emit -1 / NaN
        let tropo_cfg = TropopauseConfig::default();
        let mono_tr0 = diagnose_tropopause_hybrid_with_config(
            &t0,
            None,
            1,
            nlev,
            &ak,
            &bk,
            &[valid_ps0],
            Some(&[orog[0]]),
            2,
            Some(&tc),
            &tropo_cfg,
        )
        .unwrap();
        let mut tr_acc = StreamingTropopauseAccumulator::new_hybrid_with_options(
            &ak,
            &bk,
            &ps,
            TropopauseOptions {
                mode: 2,
                config: Some(tropo_cfg),
                orography_geopotential: Some(&orog),
                constants: Some(&tc),
            },
            8,
        )
        .unwrap();
        for _pass in 0..2 {
            for &(ks, ke) in &ranges {
                let tc_c = slice_chunk(&t, n_outer, nlev, n_inner, ks, ke);
                if tr_acc
                    .update_chunk(ks, ke, &tc_c, n_outer, n_inner)
                    .unwrap()
                {
                    break;
                }
            }
            let tr = tr_acc.finalize().unwrap();
            assert_eq!(tr.level_index[0], mono_tr0.level_index[0]);
            assert!((tr.pressure[0] - mono_tr0.pressure[0]).abs() <= 1e-8);
            assert!((tr.temperature[0] - mono_tr0.temperature[0]).abs() <= 1e-10);
            let tr_z = tr.geopotential.as_ref().unwrap();
            let mono_z = mono_tr0.geopotential.as_ref().unwrap();
            assert!((tr_z[0] - mono_z[0]).abs() <= 1e-8);
            for j in 1..ncol {
                assert_eq!(tr.level_index[j], -1);
                assert!(tr.pressure[j].is_nan());
                assert!(tr.temperature[j].is_nan());
                assert!(tr_z[j].is_nan());
            }
            tr_acc.reset();
        }
    }
}

#[test]
fn test_weather_streaming_all_masked_surface_pressure_batches() {
    let (ak, bk) = build_l20_hybrid();
    let nlev = ak.len() - 1;
    let ncol = 3usize;
    let ps = [f64::NAN, 0.0, -250.0];
    let orog = [100.0; 3];
    let z_sfc = [10.0; 3];
    let t = vec![265.0_f64; ncol * nlev];
    let q = vec![0.005_f64; ncol * nlev];
    let u = vec![10.0_f64; ncol * nlev];
    let v = vec![5.0_f64; ncol * nlev];
    let cc = vec![0.8_f64; ncol * nlev];
    let u10 = [5.0; 3];
    let v10 = [2.0; 3];
    let storm_u = [3.0; 3];
    let storm_v = [1.0; 3];
    let precip = [1.0e-3; 3];
    let tc = ThermodynamicConstants::default();
    let ranges = chunk_ranges_bottom_up(nlev, 5);

    let mut fl = StreamingFreezingLevelAccumulator::new_hybrid(
        &ak,
        &bk,
        &ps,
        Some(&z_sfc),
        273.15,
        FreezingCrossingMode::Lowest,
        SubfreezingMode::Surface,
        tc,
        8,
    )
    .unwrap();
    let (ks0, ke0) = ranges[0];
    let t0 = slice_chunk(&t, ncol, nlev, 1, ks0, ke0);
    let q0 = slice_chunk(&q, ncol, nlev, 1, ks0, ke0);
    let u0 = slice_chunk(&u, ncol, nlev, 1, ks0, ke0);
    let v0 = slice_chunk(&v, ncol, nlev, 1, ks0, ke0);
    let cc0 = slice_chunk(&cc, ncol, nlev, 1, ks0, ke0);
    assert!(fl.update_chunk(ks0, ke0, &t0, Some(&q0), ncol, 1).unwrap());
    let fl_out = fl.finalize().unwrap();
    assert!(fl_out.height.iter().all(|x| x.is_nan()));
    assert!(fl_out.pressure.iter().all(|x| x.is_nan()));

    let mut cb =
        StreamingCloudBaseAccumulator::new_hybrid(&ak, &bk, &ps, Some(&z_sfc), 0.2, 0.5, tc, 8)
            .unwrap();
    assert!(cb
        .update_chunk(ks0, ke0, &cc0, &t0, Some(&q0), ncol, 1)
        .unwrap());
    let cb_out = cb.finalize().unwrap();
    assert!(cb_out.cloud_base.iter().all(|x| x.is_nan()));
    assert!(cb_out.ceiling.iter().all(|x| x.is_nan()));

    let mut srh = StreamingSrhAccumulator::new_hybrid(
        &ak,
        &bk,
        &ps,
        Some(&orog),
        3000.0,
        &storm_u,
        &storm_v,
        tc,
        8,
    )
    .unwrap();
    assert!(srh
        .update_chunk(ks0, ke0, &u0, &v0, &t0, Some(&q0), ncol, 1)
        .unwrap());
    let srh_out = srh.finalize().unwrap();
    assert!(srh_out.srh.iter().all(|x| x.is_nan()));

    let mut wg =
        StreamingWindGustAccumulator::new_hybrid(&ak, &bk, &ps, &u10, &v10, 0.3, 8).unwrap();
    assert!(wg.update_chunk(ks0, ke0, &u0, &v0, ncol, 1).unwrap());
    let wg_out = wg.finalize().unwrap();
    assert!(wg_out.iter().all(|x| x.is_nan()));

    let mut pt = StreamingPrecipitationTypeAccumulator::new_hybrid_with_options(
        &ak,
        &bk,
        &ps,
        PtypeOptions {
            top_pressure_pa: 0.0,
            constants: Some(&tc),
            ..PtypeOptions::default()
        },
        8,
    )
    .unwrap();
    assert!(pt
        .update_chunk(ks0, ke0, &t0, Some(&precip), ncol, 1)
        .unwrap());
    let pt_out = pt.finalize().unwrap();
    assert_eq!(pt_out, vec![0.0; ncol]);

    let mut cape = StreamingCapeCinAccumulator::new_hybrid(
        &ak,
        &bk,
        &ps,
        Some(&orog),
        CapeConfig {
            cape_type: 1,
            ..CapeConfig::default()
        },
        0.0,
        tc,
        8,
    )
    .unwrap();
    assert!(cape.update_chunk(ks0, ke0, &t0, &q0, ncol, 1).unwrap());
    let cape_out = cape.finalize().unwrap();
    assert!(cape_out.cape.iter().all(|x| x.is_nan()));
    assert!(cape_out.cin.iter().all(|x| x.is_nan()));
    assert_eq!(cape_out.lcl_level, vec![-1; ncol]);

    let mut tr = StreamingTropopauseAccumulator::new_hybrid_with_options(
        &ak,
        &bk,
        &ps,
        TropopauseOptions {
            mode: 2,
            orography_geopotential: Some(&orog),
            constants: Some(&tc),
            ..TropopauseOptions::default()
        },
        8,
    )
    .unwrap();
    assert!(tr.update_chunk(ks0, ke0, &t0, ncol, 1).unwrap());
    let tr_out = tr.finalize().unwrap();
    assert_eq!(tr_out.level_index, vec![-1; ncol]);
    assert!(tr_out.pressure.iter().all(|x| x.is_nan()));
    assert!(tr_out.temperature.iter().all(|x| x.is_nan()));
    assert!(tr_out.geopotential.unwrap().iter().all(|x| x.is_nan()));
}

#[test]
fn test_freezing_level_update_chunk_completion_signaling() {
    let (ak, bk) = build_l20_hybrid();
    let nlev = ak.len() - 1;
    let tc = ThermodynamicConstants::default();
    let ranges = chunk_ranges_bottom_up(nlev, 4);

    for &(n_outer, n_inner) in &[(3usize, 1usize), (3usize, 2usize)] {
        let ncol = n_outer * n_inner;
        let ps = vec![101_325.0_f64; ncol];
        // Profile crosses 273.15 K near the bottom (between levels nlev-2 and nlev-3) so early-exit
        // modes resolve in the first bottom-up chunk.
        let mut t = vec![0.0_f64; ncol * nlev];
        for o in 0..n_outer {
            for ci in 0..n_inner {
                for k in 0..nlev {
                    let idx = if n_inner == 1 {
                        o * nlev + k
                    } else {
                        (o * nlev + k) * n_inner + ci
                    };
                    t[idx] = 250.0 + 30.0 * (k as f64 / (nlev - 1) as f64);
                }
            }
        }

        for &mode in &[
            FreezingCrossingMode::Lowest,
            FreezingCrossingMode::SurfaceZero,
            FreezingCrossingMode::Highest,
        ] {
            let mut acc = StreamingFreezingLevelAccumulator::new_hybrid(
                &ak,
                &bk,
                &ps,
                None,
                273.15,
                mode,
                SubfreezingMode::Nan,
                tc,
                8,
            )
            .unwrap();
            let mut chunks_seen = 0usize;
            let mut completed = false;
            for &(ks, ke) in &ranges {
                let tc_c = slice_chunk(&t, n_outer, nlev, n_inner, ks, ke);
                chunks_seen += 1;
                completed = acc
                    .update_chunk(ks, ke, &tc_c, None, n_outer, n_inner)
                    .unwrap();
                if completed {
                    break;
                }
            }
            assert!(
                completed,
                "mode {mode:?} must return Ok(true) on completion"
            );
            // Valid columns must scan all chunks so upper-level NaN gaps are never missed.
            assert_eq!(chunks_seen, ranges.len());

            // Interior NaN gap above a Lowest / SurfaceZero crossing must invalidate the column.
            let mut t_gap = t.clone();
            for o in 0..n_outer {
                for ci in 0..n_inner {
                    let gap_idx = if n_inner == 1 {
                        o * nlev + 2
                    } else {
                        (o * nlev + 2) * n_inner + ci
                    };
                    t_gap[gap_idx] = f64::NAN;
                }
            }
            let mut gap_acc = StreamingFreezingLevelAccumulator::new_hybrid(
                &ak,
                &bk,
                &ps,
                None,
                273.15,
                mode,
                SubfreezingMode::Nan,
                tc,
                8,
            )
            .unwrap();
            let mut gap_done = false;
            for &(ks, ke) in &ranges {
                let tc_c = slice_chunk(&t_gap, n_outer, nlev, n_inner, ks, ke);
                gap_done = gap_acc
                    .update_chunk(ks, ke, &tc_c, None, n_outer, n_inner)
                    .unwrap();
                if gap_done {
                    break;
                }
            }
            assert!(gap_done);
            let gap_res = gap_acc.finalize().unwrap();
            assert!(gap_res.height.iter().all(|v| v.is_nan()));
            assert!(gap_res.pressure.iter().all(|v| v.is_nan()));
        }

        // All-masked surface pressure columns exit early on the very first chunk.
        let ps_masked = vec![f64::NAN; ncol];
        let mut masked_acc = StreamingFreezingLevelAccumulator::new_hybrid(
            &ak,
            &bk,
            &ps_masked,
            None,
            273.15,
            FreezingCrossingMode::Lowest,
            SubfreezingMode::Nan,
            tc,
            8,
        )
        .unwrap();
        let (ks0, ke0) = ranges[0];
        let tc0 = slice_chunk(&t, n_outer, nlev, n_inner, ks0, ke0);
        assert!(masked_acc
            .update_chunk(ks0, ke0, &tc0, None, n_outer, n_inner)
            .unwrap());

        // All-warm profile (never crosses 273.15 K): even Lowest mode must return Ok(true) on final chunk.
        let t_warm = vec![290.0_f64; ncol * nlev];
        let mut warm_acc = StreamingFreezingLevelAccumulator::new_hybrid(
            &ak,
            &bk,
            &ps,
            None,
            273.15,
            FreezingCrossingMode::Lowest,
            SubfreezingMode::Nan,
            tc,
            8,
        )
        .unwrap();
        let mut results = Vec::new();
        for &(ks, ke) in &ranges {
            let tc_c = slice_chunk(&t_warm, n_outer, nlev, n_inner, ks, ke);
            results.push(
                warm_acc
                    .update_chunk(ks, ke, &tc_c, None, n_outer, n_inner)
                    .unwrap(),
            );
        }
        assert!(results[..results.len() - 1].iter().all(|&done| !done));
        assert!(*results.last().unwrap());
    }
}

#[test]
fn test_non_weather_streaming_retains_strict_surface_pressure_validation() {
    let (ak, bk) = build_l20_hybrid();
    let tc = ThermodynamicConstants::default();
    for bad_ps in [[101_325.0, f64::NAN], [101_325.0, 0.0], [101_325.0, -10.0]] {
        assert!(matches!(
            HydrostaticStreamState::new_hybrid(&ak, &bk, &bad_ps, None, tc),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            StreamingColumnIntegralAccumulator::new_hybrid(
                StreamingColumnIntegralMode::Generic {
                    divide_by_g: true,
                    skipna: false,
                },
                &ak,
                &bk,
                &bad_ps,
                None,
                BoundSpec::None,
                BoundSpec::None,
                tc,
                8,
            ),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            StreamingBudgetAccumulator::new_hybrid(
                &ak,
                &bk,
                &bad_ps,
                None,
                tc,
                BudgetConfig::default(),
            ),
            Err(FullposError::InvalidArgument(_))
        ));
    }
}

#[test]
fn test_monolithic_thermo_hybrid_masked_surface_pressure_parity() {
    let (ak_asc, bk_asc) = build_l20_hybrid();
    let nlev = ak_asc.len() - 1;
    let tc = ThermodynamicConstants::default();
    let bounds = CapeBounds::default();
    let tropo_cfg = TropopauseConfig::default();
    let bunkers = BunkersConfig::default();

    let ps_cases: &[(&str, [f64; 6])] = &[
        (
            "mixed",
            [101_325.0, f64::NAN, 0.0, -50.0, f64::INFINITY, 99_200.0],
        ),
        (
            "all_masked",
            [f64::NAN, 0.0, -50.0, -1.0, f64::INFINITY, f64::NEG_INFINITY],
        ),
    ];

    for reversed in [false, true] {
        let (ak, bk): (Vec<f64>, Vec<f64>) = if reversed {
            (
                ak_asc.iter().copied().rev().collect(),
                bk_asc.iter().copied().rev().collect(),
            )
        } else {
            (ak_asc.clone(), bk_asc.clone())
        };
        let ranges = if reversed {
            (0..nlev)
                .step_by(4)
                .map(|ks| (ks, (ks + 4).min(nlev)))
                .collect::<Vec<_>>()
        } else {
            chunk_ranges_bottom_up(nlev, 4)
        };

        for &(_label, ps) in ps_cases {
            let ncol = ps.len();
            let mut t = vec![0.0_f64; ncol * nlev];
            let mut q = vec![0.0_f64; ncol * nlev];
            let mut u = vec![0.0_f64; ncol * nlev];
            let mut v = vec![0.0_f64; ncol * nlev];
            let orog = [0.0, 250.0, 500.0, 100.0, 750.0, 300.0];
            let storm_u = [6.0, 7.0, 8.0, 5.0, 4.0, 6.5];
            let storm_v = [2.0, 3.0, 1.5, 2.5, 1.0, 2.2];
            for j in 0..ncol {
                for k in 0..nlev {
                    let k_canon = if reversed { nlev - 1 - k } else { k };
                    let eta = (k_canon as f64 + 0.5) / (nlev as f64);
                    t[j * nlev + k] = if eta < 0.25 {
                        210.0 + 25.0 * (0.25 - eta)
                    } else {
                        212.0 + 88.0 * (eta - 0.25)
                    };
                    q[j * nlev + k] = (0.015 * eta.powf(2.5)).clamp(1e-6, 0.018);
                    u[j * nlev + k] = 26.0 - 18.0 * eta + (j as f64) * 0.2;
                    v[j * nlev + k] = -4.0 + 14.0 * (std::f64::consts::PI * eta).sin();
                }
            }

            // 1. Tropopause modes 0..=4 (monolithic == streaming, f64 & f32)
            for mode in 0..=4u8 {
                let q_opt = if mode == 1 || mode == 3 {
                    Some(q.as_slice())
                } else {
                    None
                };
                let mono = diagnose_tropopause_hybrid_with_config(
                    &t,
                    q_opt,
                    ncol,
                    nlev,
                    &ak,
                    &bk,
                    &ps,
                    Some(&orog),
                    mode,
                    Some(&tc),
                    &tropo_cfg,
                )
                .unwrap();
                let mut tr_acc = StreamingTropopauseAccumulator::new_hybrid_with_options(
                    &ak,
                    &bk,
                    &ps,
                    TropopauseOptions {
                        mode,
                        config: Some(tropo_cfg),
                        orography_geopotential: Some(&orog),
                        constants: Some(&tc),
                    },
                    8,
                )
                .unwrap();
                for &(ks, ke) in &ranges {
                    let t_c = slice_chunk(&t, ncol, nlev, 1, ks, ke);
                    let done = if let Some(qs) = q_opt {
                        let q_c = slice_chunk(qs, ncol, nlev, 1, ks, ke);
                        tr_acc
                            .update_chunk_with_humidity(ks, ke, &t_c, Some(&q_c), ncol, 1)
                            .unwrap()
                    } else {
                        tr_acc.update_chunk(ks, ke, &t_c, ncol, 1).unwrap()
                    };
                    if done {
                        break;
                    }
                }
                let st = tr_acc.finalize().unwrap();
                assert_eq!(mono.level_index, st.level_index);
                let mono_z = mono.geopotential.as_ref().unwrap();
                let st_z = st.geopotential.as_ref().unwrap();
                for j in 0..ncol {
                    if !ps[j].is_finite() || ps[j] <= 0.0 {
                        assert_eq!(mono.level_index[j], -1);
                        assert!(mono.pressure[j].is_nan());
                        assert!(mono.temperature[j].is_nan());
                        assert!(mono_z[j].is_nan());
                    } else {
                        assert!((mono.pressure[j] - st.pressure[j]).abs() <= 1e-8);
                        assert!((mono.temperature[j] - st.temperature[j]).abs() <= 1e-10);
                        assert!((mono_z[j] - st_z[j]).abs() <= 1e-8);
                    }
                }
            }

            // 2. CAPE/CIN (surface streaming parity + mixed_layer/most_unstable/cls sentinels)
            let cape_sb = CapeConfig {
                cape_type: 1,
                ..CapeConfig::default()
            };
            let mono_cape = fpcica_hybrid_with_config_and_bounds(
                &t,
                &q,
                ncol,
                nlev,
                &ak,
                &bk,
                &ps,
                None,
                &cape_sb,
                Some(&tc),
                &bounds,
            )
            .unwrap();
            let mut cape_acc = StreamingCapeCinAccumulator::new_hybrid(
                &ak,
                &bk,
                &ps,
                Some(&orog),
                cape_sb,
                0.0,
                tc,
                8,
            )
            .unwrap();
            for &(ks, ke) in &ranges {
                let t_c = slice_chunk(&t, ncol, nlev, 1, ks, ke);
                let q_c = slice_chunk(&q, ncol, nlev, 1, ks, ke);
                if cape_acc.update_chunk(ks, ke, &t_c, &q_c, ncol, 1).unwrap() {
                    break;
                }
            }
            let st_cape = cape_acc.finalize().unwrap();
            assert_eq!(mono_cape.lcl_level, st_cape.lcl_level);
            assert_eq!(mono_cape.lfc_level, st_cape.lfc_level);
            assert_eq!(mono_cape.el_level, st_cape.el_level);
            for j in 0..ncol {
                if !ps[j].is_finite() || ps[j] <= 0.0 {
                    assert!(mono_cape.cape[j].is_nan());
                    assert!(mono_cape.cin[j].is_nan());
                    assert_eq!(mono_cape.lcl_level[j], -1);
                    assert!(mono_cape.lcl_pressure[j].is_nan());
                    assert_eq!(mono_cape.tcvs[j], 0.0);
                    assert_eq!(mono_cape.mlcape[j], 0.0);
                } else {
                    assert!((mono_cape.cape[j] - st_cape.cape[j]).abs() <= 1e-10);
                    assert!((mono_cape.cin[j] - st_cape.cin[j]).abs() <= 1e-10);
                }
            }

            let cape_ml = CapeConfig {
                cape_type: 6,
                ..CapeConfig::default()
            };
            let mono_ml = fpcica_hybrid_with_config_and_bounds(
                &t,
                &q,
                ncol,
                nlev,
                &ak,
                &bk,
                &ps,
                None,
                &cape_ml,
                Some(&tc),
                &bounds,
            )
            .unwrap();
            let t_cls = vec![298.0; ncol];
            let p_cls = vec![100_500.0; ncol];
            let rh_cls = vec![0.75; ncol];
            let cape_cls = CapeConfig {
                cape_type: 3,
                ..CapeConfig::default()
            };
            let mono_cls = fpcica_hybrid_with_config_and_bounds(
                &t,
                &q,
                ncol,
                nlev,
                &ak,
                &bk,
                &ps,
                Some((&t_cls, &p_cls, &rh_cls)),
                &cape_cls,
                Some(&tc),
                &bounds,
            )
            .unwrap();
            for (j, &p_j) in ps.iter().enumerate() {
                if !p_j.is_finite() || p_j <= 0.0 {
                    assert!(mono_ml.mlcape[j].is_nan());
                    assert!(mono_cls.tcvs[j].is_nan());
                }
            }

            // 3. SRH (Explicit streaming parity + BunkersRight/BunkersLeft/Fpstrmm sentinels)
            let mono_srh = diagnose_srh_hybrid_with_bunkers(
                &u,
                &v,
                &t,
                Some(&q),
                ncol,
                nlev,
                &ak,
                &bk,
                &ps,
                &orog,
                3000.0,
                StormMotionMode::Explicit,
                Some(&storm_u),
                Some(&storm_v),
                Some(&tc),
                &bunkers,
            )
            .unwrap();
            let mut srh_acc = StreamingSrhAccumulator::new_hybrid(
                &ak,
                &bk,
                &ps,
                Some(&orog),
                3000.0,
                &storm_u,
                &storm_v,
                tc,
                8,
            )
            .unwrap();
            for &(ks, ke) in &ranges {
                let u_c = slice_chunk(&u, ncol, nlev, 1, ks, ke);
                let v_c = slice_chunk(&v, ncol, nlev, 1, ks, ke);
                let t_c = slice_chunk(&t, ncol, nlev, 1, ks, ke);
                let q_c = slice_chunk(&q, ncol, nlev, 1, ks, ke);
                if srh_acc
                    .update_chunk(ks, ke, &u_c, &v_c, &t_c, Some(&q_c), ncol, 1)
                    .unwrap()
                {
                    break;
                }
            }
            let st_srh = srh_acc.finalize().unwrap();
            for j in 0..ncol {
                assert_eq!(mono_srh.storm_u[j], st_srh.storm_u[j]);
                assert_eq!(mono_srh.storm_v[j], st_srh.storm_v[j]);
                if !ps[j].is_finite() || ps[j] <= 0.0 {
                    assert!(mono_srh.srh[j].is_nan());
                    assert!(st_srh.srh[j].is_nan());
                } else {
                    assert!((mono_srh.srh[j] - st_srh.srh[j]).abs() <= 1e-10);
                }
            }

            for mode in [
                StormMotionMode::BunkersRight,
                StormMotionMode::BunkersLeft,
                StormMotionMode::Fpstrmm {
                    top_height_m: 6000.0,
                },
            ] {
                let res = diagnose_srh_hybrid_with_bunkers(
                    &u,
                    &v,
                    &t,
                    Some(&q),
                    ncol,
                    nlev,
                    &ak,
                    &bk,
                    &ps,
                    &orog,
                    3000.0,
                    mode,
                    None,
                    None,
                    Some(&tc),
                    &bunkers,
                )
                .unwrap();
                for (j, &p_j) in ps.iter().enumerate() {
                    if !p_j.is_finite() || p_j <= 0.0 {
                        assert!(res.srh[j].is_nan());
                        assert!(res.storm_u[j].is_nan());
                        assert!(res.storm_v[j].is_nan());
                    } else {
                        assert!(res.srh[j].is_finite());
                        assert!(res.storm_u[j].is_finite());
                        assert!(res.storm_v[j].is_finite());
                    }
                }
            }
        }
    }
}
