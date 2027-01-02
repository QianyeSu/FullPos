use fullpos_core::FullposError;
use fullpos_vertical::streaming_remap::InterpOutBuf;
use fullpos_vertical::{
    column_integral_strided_with_constants, conservative_remap_hybrid_to_pressures,
    conservative_remap_hybrid_to_pressures_strided, diagnose_cloud_base_hybrid,
    diagnose_column_energy_strided_with_constants, diagnose_freezing_level_hybrid,
    diagnose_ivt_strided_with_constants, diagnose_precipitation_type_hybrid, diagnose_srh_hybrid,
    diagnose_tcwv_strided_with_constants, diagnose_tropopause_hybrid_with_config,
    diagnose_wind_gust_with_options, finalize_budget, folh_with_constants, fpcincape,
    ocean_conservative_remap_depth_strided, ocean_potential_density,
    ocean_vertical_interp_depth_strided, ocean_vertical_interp_isopycnal_strided,
    pressure_ppgeop_with_constants, pressure_ppq, pressure_ppt_with_constants, pressure_ppuv,
    vertical_velocity_strided, BoundSpec, BudgetConfig, BudgetFormulation, CapeConfig,
    ColumnIntegralConfig, ConservativeRemapConfig, ConservativeRemapMethod, FreezingCrossingMode,
    IsopycnalInversionMode, LevelLocation, MergeableAccumulator, OceanDepthMethod, OceanEos,
    OceanExtrapolateMode, OceanStreamMode, OutOfBoundsPolicy, PpExtrapConfig, PtypeOptions,
    StormMotionMode, StreamingAccumulator, StreamingBudgetAccumulator, StreamingCapeCinAccumulator,
    StreamingCloudBaseAccumulator, StreamingColumnIntegralAccumulator, StreamingColumnIntegralMode,
    StreamingColumnIntegralOutput, StreamingConservativeRemapAccumulator,
    StreamingFreezingLevelAccumulator, StreamingOceanVerticalAccumulator,
    StreamingPrecipitationTypeAccumulator, StreamingSrhAccumulator, StreamingTropopauseAccumulator,
    StreamingVerticalInterpAccumulator, StreamingVerticalVelocityState,
    StreamingWindGustAccumulator, StridedLayout, SubfreezingMode, SurfaceLayout,
    ThermodynamicConstants, TropopauseConfig, TropopauseOptions, VerticalCoord,
    VerticalStreamInterpMode, VerticalVelocityConfig, VerticalVelocityOutput, WindGustConfig,
    WindGustOptions,
};

fn build_l20_hybrid() -> (Vec<f64>, Vec<f64>) {
    let nlev = 20usize;
    let mut ak = Vec::with_capacity(nlev + 1);
    let mut bk = Vec::with_capacity(nlev + 1);
    for k in 0..=nlev {
        let eta = (k as f64) / (nlev as f64);
        if k <= 4 {
            // Pure-pressure top layers (bk == 0)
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
                // Realistic profile crossing 273.15 K around ~700 hPa and tropopause around ~220 hPa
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

fn assert_close_slice(a: &[f64], b: &[f64], rtol: f64, atol: f64, ctx: &str) {
    assert_eq!(a.len(), b.len(), "{ctx}: len mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        if x.is_nan() && y.is_nan() {
            continue;
        }
        assert!(
            x.is_finite() && y.is_finite(),
            "{ctx}[{i}]: non-finite mismatch x={x}, y={y}"
        );
        let diff = (x - y).abs();
        let tol = atol + rtol * y.abs();
        assert!(
            diff <= tol,
            "{ctx}[{i}]: diff={diff} > tol={tol} (got={x}, ref={y})"
        );
    }
}

fn compute_hybrid_p_full(ak: &[f64], bk: &[f64], ps: &[f64]) -> Vec<f64> {
    let nlev = ak.len() - 1;
    let ncol = ps.len();
    let mut p_full = vec![0.0_f64; ncol * nlev];
    for j in 0..ncol {
        for k in 0..nlev {
            p_full[j * nlev + k] = 0.5 * (ak[k] + bk[k] * ps[j] + ak[k + 1] + bk[k + 1] * ps[j]);
        }
    }
    p_full
}

fn extract_gust_850_950_ref(
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    u_flat: &[f64],
    v_flat: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let nlev = ak.len() - 1;
    let ncol = ps.len();
    let mut u850 = vec![f64::NAN; ncol];
    let mut v850 = vec![f64::NAN; ncol];
    let mut u950 = vec![f64::NAN; ncol];
    let mut v950 = vec![f64::NAN; ncol];
    for j in 0..ncol {
        let mut prev_p = f64::NAN;
        let mut prev_u = f64::NAN;
        let mut prev_v = f64::NAN;
        let mut got_950 = false;
        for k in (0..nlev).rev() {
            let pf = 0.5 * (ak[k] + bk[k] * ps[j] + ak[k + 1] + bk[k + 1] * ps[j]);
            let uk = u_flat[j * nlev + k];
            let vk = v_flat[j * nlev + k];
            if prev_p.is_finite() {
                let dp = pf - prev_p;
                if !got_950 && prev_p >= 95_000.0 && pf <= 95_000.0 {
                    let w = if dp.abs() > 0.0 {
                        (95_000.0 - prev_p) / dp
                    } else {
                        0.0
                    };
                    u950[j] = prev_u + w * (uk - prev_u);
                    v950[j] = prev_v + w * (vk - prev_v);
                    got_950 = true;
                }
                if prev_p >= 85_000.0 && pf <= 85_000.0 {
                    let w = if dp.abs() > 0.0 {
                        (85_000.0 - prev_p) / dp
                    } else {
                        0.0
                    };
                    u850[j] = prev_u + w * (uk - prev_u);
                    v850[j] = prev_v + w * (vk - prev_v);
                    break;
                }
            }
            if pf < 85_000.0 {
                u850[j] = uk;
                v850[j] = vk;
                break;
            }
            prev_p = pf;
            prev_u = uk;
            prev_v = vk;
        }
    }
    (u850, v850, u950, v950)
}

#[test]
fn test_column_integral_and_budget_parity_all_chunks() {
    let (ak, bk) = build_l20_hybrid();
    let nlev = ak.len() - 1;
    let n_outer = 2usize;
    let n_inner = 4usize;
    let ncol = n_outer * n_inner;
    let (ps, orog, t, q, u, v) = synthetic_profiles(n_outer, nlev, n_inner, &ak, &bk);
    let custom_tc = ThermodynamicConstants {
        rd: 287.058,
        rv: 461.5,
        retv: 461.5 / 287.058 - 1.0,
        g: 9.81,
        cp_dry: 1004.7,
        cp_vapor: 1846.0,
        c_liquid: 4218.0,
        lv: 2.501e6,
        t_ref: 273.15,
        ..ThermodynamicConstants::default()
    };

    let coord = VerticalCoord::<'_, f64>::Hybrid {
        ak: &ak,
        bk: &bk,
        ps: &ps,
    };
    let cfg = ColumnIntegralConfig {
        divide_by_g: true,
        skipna: false,
    };

    let ref_q = column_integral_strided_with_constants(
        &q,
        n_outer,
        nlev,
        n_inner,
        coord,
        BoundSpec::None,
        BoundSpec::None,
        cfg,
        &custom_tc,
    )
    .unwrap();
    let ref_tcwv = diagnose_tcwv_strided_with_constants(
        &q,
        n_outer,
        nlev,
        n_inner,
        coord,
        BoundSpec::None,
        BoundSpec::None,
        false,
        &custom_tc,
    )
    .unwrap();
    let (ref_uq, ref_vq, ref_ivt) = diagnose_ivt_strided_with_constants(
        &q,
        &u,
        &v,
        n_outer,
        nlev,
        n_inner,
        coord,
        BoundSpec::None,
        BoundSpec::None,
        false,
        &custom_tc,
    )
    .unwrap();
    let ref_ce = diagnose_column_energy_strided_with_constants(
        &t,
        Some(&q),
        None,
        Some(&u),
        Some(&v),
        BoundSpec::PerColumn(&orog),
        n_outer,
        nlev,
        n_inner,
        coord,
        BoundSpec::None,
        BoundSpec::None,
        false,
        &custom_tc,
    )
    .unwrap();

    for &cl in &[1usize, 4, 16, nlev] {
        let mut acc_ci = StreamingColumnIntegralAccumulator::new_hybrid(
            StreamingColumnIntegralMode::Generic {
                divide_by_g: true,
                skipna: false,
            },
            &ak,
            &bk,
            &ps,
            None,
            BoundSpec::None,
            BoundSpec::None,
            custom_tc,
            8,
        )
        .unwrap();
        let mut acc_tcwv = StreamingColumnIntegralAccumulator::new_hybrid(
            StreamingColumnIntegralMode::Tcwv { skipna: false },
            &ak,
            &bk,
            &ps,
            None,
            BoundSpec::None,
            BoundSpec::None,
            custom_tc,
            8,
        )
        .unwrap();
        let mut acc_ivt = StreamingColumnIntegralAccumulator::new_hybrid(
            StreamingColumnIntegralMode::Ivt { skipna: false },
            &ak,
            &bk,
            &ps,
            None,
            BoundSpec::None,
            BoundSpec::None,
            custom_tc,
            8,
        )
        .unwrap();
        let mut acc_ce = StreamingColumnIntegralAccumulator::new_hybrid(
            StreamingColumnIntegralMode::ColumnEnergy {
                has_q: true,
                has_ke: true,
                skipna: false,
            },
            &ak,
            &bk,
            &ps,
            Some(&orog),
            BoundSpec::None,
            BoundSpec::None,
            custom_tc,
            8,
        )
        .unwrap();

        for (ks, ke) in chunk_ranges_bottom_up(nlev, cl) {
            let qc = slice_chunk(&q, n_outer, nlev, n_inner, ks, ke);
            let tc = slice_chunk(&t, n_outer, nlev, n_inner, ks, ke);
            let uc = slice_chunk(&u, n_outer, nlev, n_inner, ks, ke);
            let vc = slice_chunk(&v, n_outer, nlev, n_inner, ks, ke);
            acc_ci
                .update_scalar_chunk::<f64, f64>(ks, ke, &qc, None, false, n_outer, n_inner)
                .unwrap();
            acc_tcwv
                .update_scalar_chunk::<f64, f64>(ks, ke, &qc, None, false, n_outer, n_inner)
                .unwrap();
            acc_ivt
                .update_ivt_chunk::<f64, f64>(ks, ke, &qc, &uc, &vc, None, false, n_outer, n_inner)
                .unwrap();
            acc_ce
                .update_energy_chunk::<f64, f64, f64>(
                    ks,
                    ke,
                    &tc,
                    Some(&qc),
                    None,
                    Some(&uc),
                    Some(&vc),
                    None,
                    false,
                    n_outer,
                    n_inner,
                )
                .unwrap();
        }

        if let StreamingColumnIntegralOutput::Generic(got) = acc_ci.finalize().unwrap() {
            assert_close_slice(&got, &ref_q, 1e-12, 1e-12, "column_integral");
        } else {
            panic!("expected Generic");
        }
        if let StreamingColumnIntegralOutput::Tcwv(got) = acc_tcwv.finalize().unwrap() {
            assert_close_slice(&got, &ref_tcwv, 1e-12, 1e-12, "tcwv");
        } else {
            panic!("expected Tcwv");
        }
        if let StreamingColumnIntegralOutput::Ivt { u, v, magnitude } = acc_ivt.finalize().unwrap()
        {
            assert_close_slice(&u, &ref_uq, 1e-12, 1e-12, "ivt u");
            assert_close_slice(&v, &ref_vq, 1e-12, 1e-12, "ivt v");
            assert_close_slice(&magnitude, &ref_ivt, 1e-12, 1e-12, "ivt mag");
        } else {
            panic!("expected Ivt");
        }
        if let StreamingColumnIntegralOutput::ColumnEnergy(ce) = acc_ce.finalize().unwrap() {
            assert_close_slice(&ce.dse, &ref_ce.dse, 1e-12, 1e-6, "dse");
            assert_close_slice(
                ce.mse.as_ref().unwrap(),
                ref_ce.mse.as_ref().unwrap(),
                1e-12,
                1e-6,
                "mse",
            );
            assert_close_slice(
                ce.ke.as_ref().unwrap(),
                ref_ce.ke.as_ref().unwrap(),
                1e-12,
                1e-6,
                "ke",
            );
        } else {
            panic!("expected Energy");
        }
        acc_ce.reset();
        assert!(!acc_ce.is_complete());
    }

    // Native f32 StreamingBudgetAccumulator vs closed-form wind adjustment `(du, dv)`
    let du: Vec<f64> = (0..ncol).map(|j| 0.4 - 0.1 * (j as f64)).collect();
    let dv: Vec<f64> = (0..ncol).map(|j| -0.25 + 0.05 * (j as f64)).collect();
    let u_f32: Vec<f32> = u.iter().map(|&x| x as f32).collect();
    let v_f32: Vec<f32> = v.iter().map(|&x| x as f32).collect();
    let q_f32: Vec<f32> = q.iter().map(|&x| x as f32).collect();
    let t_f32: Vec<f32> = t.iter().map(|&x| x as f32).collect();

    let mut u_adj = vec![0.0_f64; u.len()];
    let mut v_adj = vec![0.0_f64; v.len()];
    for o in 0..n_outer {
        for k in 0..nlev {
            for ci in 0..n_inner {
                let j = o * n_inner + ci;
                let idx = (o * nlev + k) * n_inner + ci;
                u_adj[idx] = (u_f32[idx] as f64) + du[j];
                v_adj[idx] = (v_f32[idx] as f64) + dv[j];
            }
        }
    }
    let q_f64: Vec<f64> = q_f32.iter().map(|&x| x as f64).collect();
    let t_f64: Vec<f64> = t_f32.iter().map(|&x| x as f64).collect();
    let mut ref_budget = StreamingBudgetAccumulator::new_hybrid(
        &ak,
        &bk,
        &ps,
        Some(&orog),
        custom_tc,
        BudgetConfig::default(),
    )
    .unwrap();
    ref_budget
        .update_hybrid_chunk::<f64, f64>(
            0, nlev, &u_adj, &v_adj, &q_f64, &t_f64, None, n_outer, n_inner,
        )
        .unwrap();
    let ref_mom = ref_budget.finalize().unwrap();
    let zero = vec![0.0_f64; ncol];
    let ref_fin = finalize_budget(&ref_mom, &zero, &zero).unwrap();

    for &cl in &[1usize, 4, 16, nlev] {
        let mut b = StreamingBudgetAccumulator::new_hybrid(
            &ak,
            &bk,
            &ps,
            Some(&orog),
            custom_tc,
            BudgetConfig::default(),
        )
        .unwrap();
        let mem = b.estimate_memory_bytes(cl).unwrap();
        assert_eq!(mem.chunk_levels, cl);
        assert!(
            mem.per_chunk_input_bytes < mem.per_level_input_bytes * (nlev as u64) || cl == nlev
        );
        for (ks, ke) in chunk_ranges_bottom_up(nlev, cl) {
            let uc = slice_chunk(&u_f32, n_outer, nlev, n_inner, ks, ke);
            let vc = slice_chunk(&v_f32, n_outer, nlev, n_inner, ks, ke);
            let qc = slice_chunk(&q_f32, n_outer, nlev, n_inner, ks, ke);
            let tc = slice_chunk(&t_f32, n_outer, nlev, n_inner, ks, ke);
            b.update_hybrid_chunk::<f32, f32>(ks, ke, &uc, &vc, &qc, &tc, None, n_outer, n_inner)
                .unwrap();
        }
        let mom = b.finalize().unwrap();
        let fin = b.finalize_budget(&du, &dv).unwrap();
        assert_close_slice(&mom.m_dry, &ref_mom.m_dry, 1e-12, 1e-8, "budget m_dry");
        assert_close_slice(&mom.m_q, &ref_mom.m_q, 1e-12, 1e-8, "budget m_q");
        assert_close_slice(&mom.m_lq, &ref_mom.m_lq, 1e-12, 1e-3, "budget m_lq");
        assert_close_slice(&mom.m_h, &ref_mom.m_h, 1e-12, 1e-3, "budget m_h");
        assert_close_slice(
            &mom.m_h_storage,
            &ref_mom.m_h_storage,
            1e-12,
            1e-3,
            "budget m_h_storage",
        );
        assert_close_slice(
            &fin.f_dry_u,
            &ref_fin.f_dry_u,
            1e-12,
            1e-6,
            "budget f_dry_u",
        );
        assert_close_slice(&fin.f_h_u, &ref_fin.f_h_u, 1e-12, 1e-2, "budget f_h_u");
        assert_close_slice(&fin.f_h_v, &ref_fin.f_h_v, 1e-12, 1e-2, "budget f_h_v");
        assert_close_slice(&fin.m_k, &ref_fin.m_k, 1e-12, 1e-4, "budget m_k");
        assert_close_slice(&fin.f_ku, &ref_fin.f_ku, 1e-12, 1e-3, "budget f_ku");
        assert_close_slice(&fin.f_kv, &ref_fin.f_kv, 1e-12, 1e-3, "budget f_kv");
        assert_close_slice(
            &fin.m_total_storage,
            &(0..ncol)
                .map(|j| mom.m_h_storage[j] + mom.m_lq[j] + fin.m_k[j])
                .collect::<Vec<_>>(),
            1e-14,
            1e-10,
            "budget m_total_storage",
        );

        b.reset();
        assert!(!b.is_complete());
    }

    // Also verify MergeableAccumulator::merge across vertical splits with explicit phi
    let phi_exp = vec![10_000.0_f64; u_f32.len()];
    let mut b_split1 = StreamingBudgetAccumulator::new_hybrid(
        &ak,
        &bk,
        &ps,
        Some(&orog),
        custom_tc,
        BudgetConfig::default(),
    )
    .unwrap();
    let mut b_split2 = StreamingBudgetAccumulator::new_hybrid(
        &ak,
        &bk,
        &ps,
        Some(&orog),
        custom_tc,
        BudgetConfig::default(),
    )
    .unwrap();
    let mut b_full = StreamingBudgetAccumulator::new_hybrid(
        &ak,
        &bk,
        &ps,
        Some(&orog),
        custom_tc,
        BudgetConfig::default(),
    )
    .unwrap();
    let mid = nlev / 2;
    let uc1 = slice_chunk(&u_f32, n_outer, nlev, n_inner, 0, mid);
    let vc1 = slice_chunk(&v_f32, n_outer, nlev, n_inner, 0, mid);
    let qc1 = slice_chunk(&q_f32, n_outer, nlev, n_inner, 0, mid);
    let tc1 = slice_chunk(&t_f32, n_outer, nlev, n_inner, 0, mid);
    let pc1 = slice_chunk(&phi_exp, n_outer, nlev, n_inner, 0, mid);
    b_split1
        .update_hybrid_chunk::<f32, f64>(
            0,
            mid,
            &uc1,
            &vc1,
            &qc1,
            &tc1,
            Some(&pc1),
            n_outer,
            n_inner,
        )
        .unwrap();
    let uc2 = slice_chunk(&u_f32, n_outer, nlev, n_inner, mid, nlev);
    let vc2 = slice_chunk(&v_f32, n_outer, nlev, n_inner, mid, nlev);
    let qc2 = slice_chunk(&q_f32, n_outer, nlev, n_inner, mid, nlev);
    let tc2 = slice_chunk(&t_f32, n_outer, nlev, n_inner, mid, nlev);
    let pc2 = slice_chunk(&phi_exp, n_outer, nlev, n_inner, mid, nlev);
    b_split2
        .update_hybrid_chunk::<f32, f64>(
            mid,
            nlev,
            &uc2,
            &vc2,
            &qc2,
            &tc2,
            Some(&pc2),
            n_outer,
            n_inner,
        )
        .unwrap();
    b_full
        .update_hybrid_chunk::<f32, f64>(
            0,
            nlev,
            &u_f32,
            &v_f32,
            &q_f32,
            &t_f32,
            Some(&phi_exp),
            n_outer,
            n_inner,
        )
        .unwrap();
    b_split1.merge(&b_split2).unwrap();
    assert_close_slice(
        &b_split1.finalize().unwrap().m_h,
        &b_full.finalize().unwrap().m_h,
        1e-12,
        1e-6,
        "merge explicit phi",
    );
    assert_close_slice(
        &b_split1.finalize().unwrap().m_h_storage,
        &b_full.finalize().unwrap().m_h_storage,
        1e-12,
        1e-6,
        "merge explicit phi storage",
    );
}

#[test]
fn test_conservative_pp_and_ocean_streaming_parity() {
    let (ak, bk) = build_l20_hybrid();
    let nlev = ak.len() - 1;
    let ncol = 6usize;
    let (ps, orog, t, q, u, v) = synthetic_profiles(ncol, nlev, 1, &ak, &bk);
    let tc = ThermodynamicConstants::default();

    // 1. Conservative remapping PWC & PPM
    let tgt_p_half = vec![0.0, 5_000.0, 20_000.0, 50_000.0, 80_000.0, 105_000.0];
    let nout = tgt_p_half.len() - 1;
    for method in [
        ConservativeRemapMethod::PiecewiseConstant,
        ConservativeRemapMethod::Ppm,
    ] {
        let cfg = ConservativeRemapConfig {
            method,
            out_of_bounds: OutOfBoundsPolicy::Nan,
            positive_definite: false,
        };
        let ref_cr = conservative_remap_hybrid_to_pressures(
            &q,
            ncol,
            nlev,
            &ak,
            &bk,
            &ps,
            &tgt_p_half,
            nout,
            true,
            cfg,
        )
        .unwrap();
        for &cl in &[1usize, 4, 16, nlev] {
            let mut acc = StreamingConservativeRemapAccumulator::new_hybrid_to_pressures(
                &ak,
                &bk,
                &ps,
                &tgt_p_half,
                true,
                nout,
                cfg,
                8,
            )
            .unwrap();
            for ks in (0..nlev).step_by(cl) {
                let ke = (ks + cl).min(nlev);
                let qc = slice_chunk(&q, ncol, nlev, 1, ks, ke);
                acc.update_chunk::<f64, f64>(ks, ke, &qc, None, false, ncol, 1)
                    .unwrap();
            }
            let got = acc.finalize().unwrap();
            assert_close_slice(&got, &ref_cr, 1e-12, 1e-12, "conservative_remap");
        }
    }

    // 2. Vertical interpolation: PPQ, PPT, PPUV, PPGEOP
    let tgt_p = vec![25_000.0, 50_000.0, 85_000.0, 102_000.0];
    let n_p = tgt_p.len();
    let (ref_ppq, ref_ppt, ref_u, ref_v, ref_geop) =
        build_pp_reference(&ak, &bk, &ps, &orog, (&t, &q, &u, &v), &tgt_p, tc);

    for &cl in &[1usize, 4, 16, nlev] {
        let mut a_q = StreamingVerticalInterpAccumulator::new_hybrid(
            VerticalStreamInterpMode::Ppq,
            &ak,
            &bk,
            &ps,
            None,
            &tgt_p,
            true,
            n_p,
            tc,
            8,
        )
        .unwrap();
        let mut a_t = StreamingVerticalInterpAccumulator::new_hybrid(
            VerticalStreamInterpMode::Ppt { extrapolate: true },
            &ak,
            &bk,
            &ps,
            None,
            &tgt_p,
            true,
            n_p,
            tc,
            8,
        )
        .unwrap();
        let mut a_uv = StreamingVerticalInterpAccumulator::new_hybrid(
            VerticalStreamInterpMode::Ppuv,
            &ak,
            &bk,
            &ps,
            None,
            &tgt_p,
            true,
            n_p,
            tc,
            8,
        )
        .unwrap();
        let mut a_z = StreamingVerticalInterpAccumulator::new_hybrid(
            VerticalStreamInterpMode::Ppgeop { extrapolate: true },
            &ak,
            &bk,
            &ps,
            Some(&orog),
            &tgt_p,
            true,
            n_p,
            tc,
            8,
        )
        .unwrap();

        for (ks, ke) in chunk_ranges_bottom_up(nlev, cl) {
            let qc = slice_chunk(&q, ncol, nlev, 1, ks, ke);
            let t_c = slice_chunk(&t, ncol, nlev, 1, ks, ke);
            let uc = slice_chunk(&u, ncol, nlev, 1, ks, ke);
            let vc = slice_chunk(&v, ncol, nlev, 1, ks, ke);
            a_q.update_chunk::<f64>(ks, ke, &qc, None, ncol, 1).unwrap();
            a_t.update_chunk::<f64>(ks, ke, &t_c, None, ncol, 1)
                .unwrap();
            a_uv.update_chunk::<f64>(ks, ke, &uc, Some(&vc), ncol, 1)
                .unwrap();
            a_z.update_chunk::<f64>(ks, ke, &t_c, None, ncol, 1)
                .unwrap();
        }
        assert_close_slice(&a_q.finalize().unwrap().0, &ref_ppq, 1e-12, 1e-12, "ppq");
        assert_close_slice(&a_t.finalize().unwrap().0, &ref_ppt, 1e-12, 1e-10, "ppt");
        let (gu, gv_opt) = a_uv.finalize().unwrap();
        assert_close_slice(&gu, &ref_u, 1e-12, 1e-12, "ppuv u");
        assert_close_slice(&gv_opt.unwrap(), &ref_v, 1e-12, 1e-12, "ppuv v");
        assert_close_slice(&a_z.finalize().unwrap().0, &ref_geop, 1e-12, 1e-6, "ppgeop");
    }

    // 3. Ocean vertical streaming (ConservativeDepth, Depth Linear, Depth PCHIP, Isopycnal)
    let oz_nlev = 12usize;
    let oz_cols = 4usize;
    let oz_half: Vec<f64> = (0..=oz_nlev).map(|k| (k as f64) * 100.0).collect();
    let oz_mid: Vec<f64> = (0..oz_nlev).map(|k| (k as f64) * 100.0 + 50.0).collect();
    let oz_dst_half = vec![0.0, 250.0, 600.0, 1200.0];
    let oz_dst_mid = vec![125.0, 425.0, 900.0];
    let oz_temp: Vec<f64> = (0..oz_cols)
        .flat_map(|j| (0..oz_nlev).map(move |k| 20.0 - 1.2 * (k as f64) + 0.3 * (j as f64)))
        .collect();
    let oz_sal: Vec<f64> = (0..oz_cols)
        .flat_map(|j| (0..oz_nlev).map(move |k| 34.5 + 0.08 * (k as f64) + 0.05 * (j as f64)))
        .collect();
    let oz_vals: Vec<f64> = (0..oz_cols)
        .flat_map(|j| (0..oz_nlev).map(move |k| 10.0 + 0.5 * (k as f64) + (j as f64)))
        .collect();
    let bdepth = vec![1150.0; oz_cols];

    let ref_oc = ocean_conservative_remap_depth_strided(
        &oz_vals,
        oz_cols,
        oz_nlev,
        1,
        StridedLayout::Uniform1D(&oz_half),
        StridedLayout::Uniform1D(&oz_dst_half),
        3,
        Some(SurfaceLayout::Full2D(&bdepth)),
        Some(true),
    )
    .unwrap();
    let ref_od_lin = ocean_vertical_interp_depth_strided(
        &oz_vals,
        oz_cols,
        oz_nlev,
        1,
        StridedLayout::Uniform1D(&oz_mid),
        StridedLayout::Uniform1D(&oz_dst_mid),
        3,
        OceanDepthMethod::Linear,
        OceanExtrapolateMode::Nan,
        Some(SurfaceLayout::Full2D(&bdepth)),
        Some(true),
    )
    .unwrap();
    let ref_od_pchip = ocean_vertical_interp_depth_strided(
        &oz_vals,
        oz_cols,
        oz_nlev,
        1,
        StridedLayout::Uniform1D(&oz_mid),
        StridedLayout::Uniform1D(&oz_dst_mid),
        3,
        OceanDepthMethod::Pchip,
        OceanExtrapolateMode::Nan,
        Some(SurfaceLayout::Full2D(&bdepth)),
        Some(true),
    )
    .unwrap();
    let oz_sigma =
        ocean_potential_density(&oz_temp, &oz_sal, None, 0.0, OceanEos::Teos10, true).unwrap();
    let tgt_sig = vec![26.5, 27.0, 27.5];
    let ref_iso = ocean_vertical_interp_isopycnal_strided(
        StridedLayout::Full3D(&oz_vals),
        StridedLayout::Full3D(&oz_sigma),
        oz_cols,
        oz_nlev,
        1,
        StridedLayout::Uniform1D(&tgt_sig),
        3,
        OceanDepthMethod::Linear,
        IsopycnalInversionMode::MonotoneEnvelope,
        OceanExtrapolateMode::Nan,
    )
    .unwrap();

    for &cl in &[1usize, 4, oz_nlev] {
        let mut a_oc = StreamingOceanVerticalAccumulator::new(
            OceanStreamMode::ConservativeDepth,
            oz_cols,
            oz_nlev,
            &oz_dst_half,
            true,
            3,
            Some(&bdepth),
            true,
            8,
        )
        .unwrap();
        let mut a_lin = StreamingOceanVerticalAccumulator::new(
            OceanStreamMode::Depth {
                method: OceanDepthMethod::Linear,
                extrapolate: OceanExtrapolateMode::Nan,
            },
            oz_cols,
            oz_nlev,
            &oz_dst_mid,
            true,
            3,
            Some(&bdepth),
            true,
            8,
        )
        .unwrap();
        let mut a_pchip = StreamingOceanVerticalAccumulator::new(
            OceanStreamMode::Depth {
                method: OceanDepthMethod::Pchip,
                extrapolate: OceanExtrapolateMode::Nan,
            },
            oz_cols,
            oz_nlev,
            &oz_dst_mid,
            true,
            3,
            Some(&bdepth),
            true,
            8,
        )
        .unwrap();
        let mut a_iso = StreamingOceanVerticalAccumulator::new(
            OceanStreamMode::Isopycnal {
                eos: OceanEos::Teos10,
                p_ref: 0.0,
                inversion_mode: IsopycnalInversionMode::MonotoneEnvelope,
                extrapolate: OceanExtrapolateMode::Nan,
            },
            oz_cols,
            oz_nlev,
            &tgt_sig,
            true,
            3,
            Some(&bdepth),
            true,
            8,
        )
        .unwrap();
        for ks in (0..oz_nlev).step_by(cl) {
            let ke = (ks + cl).min(oz_nlev);
            let vc = slice_chunk(&oz_vals, oz_cols, oz_nlev, 1, ks, ke);
            let tc_o = slice_chunk(&oz_temp, oz_cols, oz_nlev, 1, ks, ke);
            let sc_o = slice_chunk(&oz_sal, oz_cols, oz_nlev, 1, ks, ke);
            a_oc.update_chunk::<f64, f64>(
                ks,
                ke,
                &vc,
                &oz_half[ks..=ke],
                true,
                None,
                None,
                oz_cols,
                1,
            )
            .unwrap();
            a_lin
                .update_chunk::<f64, f64>(
                    ks,
                    ke,
                    &vc,
                    &oz_mid[ks..ke],
                    true,
                    None,
                    None,
                    oz_cols,
                    1,
                )
                .unwrap();
            a_pchip
                .update_chunk::<f64, f64>(
                    ks,
                    ke,
                    &vc,
                    &oz_mid[ks..ke],
                    true,
                    None,
                    None,
                    oz_cols,
                    1,
                )
                .unwrap();
            a_iso
                .update_chunk::<f64, f64>(
                    ks,
                    ke,
                    &vc,
                    &oz_mid[ks..ke],
                    true,
                    Some(&tc_o),
                    Some(&sc_o),
                    oz_cols,
                    1,
                )
                .unwrap();
        }
        assert_close_slice(
            &a_oc.finalize().unwrap(),
            &ref_oc,
            1e-12,
            1e-12,
            "ocean_cons",
        );
        assert_close_slice(
            &a_lin.finalize().unwrap(),
            &ref_od_lin,
            1e-12,
            1e-12,
            "ocean_lin",
        );
        assert_close_slice(
            &a_pchip.finalize().unwrap(),
            &ref_od_pchip,
            1e-11,
            1e-11,
            "ocean_pchip",
        );
        assert_close_slice(
            &a_iso.finalize().unwrap(),
            &ref_iso,
            1e-12,
            1e-12,
            "ocean_iso",
        );
    }
}

#[test]
fn test_weather_early_exit_and_chunk_invariance() {
    let (ak, bk) = build_l20_hybrid();
    let nlev = ak.len() - 1;
    let ncol = 4usize;
    let (ps, orog, t, q, u, v) = synthetic_profiles(ncol, nlev, 1, &ak, &bk);
    let tc = ThermodynamicConstants::default();
    let zs: Vec<f64> = orog.iter().map(|&g| g / tc.g).collect();

    let ref_fz = diagnose_freezing_level_hybrid(
        StridedLayout::Full3D(&t),
        Some(StridedLayout::Full3D(&q)),
        &ak,
        &bk,
        SurfaceLayout::Full2D(&ps),
        Some(SurfaceLayout::Full2D(&zs)),
        ncol,
        nlev,
        1,
        273.15,
        FreezingCrossingMode::Lowest,
        SubfreezingMode::Surface,
    )
    .unwrap();
    let cc: Vec<f64> = (0..ncol * nlev)
        .map(|idx| {
            let k = idx % nlev;
            if k == nlev - 3 {
                0.9
            } else {
                0.05
            }
        })
        .collect();
    let ref_cb = diagnose_cloud_base_hybrid(
        StridedLayout::Full3D(&cc),
        &ak,
        &bk,
        SurfaceLayout::Full2D(&ps),
        Some(StridedLayout::Full3D(&t)),
        Some(StridedLayout::Full3D(&q)),
        Some(SurfaceLayout::Full2D(&zs)),
        ncol,
        nlev,
        1,
        0.5,
        0.5,
        false,
        false,
    )
    .unwrap();
    let storm_u = vec![2.0_f64; ncol];
    let storm_v = vec![1.0_f64; ncol];
    let ref_srh = diagnose_srh_hybrid(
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
    )
    .unwrap();
    let u10 = vec![8.0; ncol];
    let v10 = vec![2.0; ncol];

    // Exact monolithic baselines for wind gust, ptype, CAPE/CIN, and WMO tropopause
    let p_full_ref = compute_hybrid_p_full(&ak, &bk, &ps);
    let (u850_ref, v850_ref, u950_ref, v950_ref) = extract_gust_850_950_ref(&ak, &bk, &ps, &u, &v);
    let ref_gust = diagnose_wind_gust_with_options(
        &u10,
        Some(&v10),
        None,
        None,
        None,
        None,
        None,
        Some(&u850_ref),
        Some(&v850_ref),
        Some(&u950_ref),
        Some(&v950_ref),
        None,
        7.71,
        0.6,
        1000.0,
        0.03,
        0.0,
        0.0,
        None,
        0.4,
    )
    .unwrap();
    let ref_ptype: Vec<f64> = diagnose_precipitation_type_hybrid(
        StridedLayout::Full3D(&t),
        None,
        &ak,
        &bk,
        SurfaceLayout::Full2D(&ps),
        None,
        None,
        ncol,
        nlev,
        1,
        false,
        0.0,
    )
    .unwrap()
    .into_iter()
    .map(|code| code as f64)
    .collect();
    let cape_cfg = CapeConfig {
        cape_type: 1,
        ..CapeConfig::default()
    };
    let ref_cape = fpcincape(
        &t,
        &q,
        &p_full_ref,
        ncol,
        nlev,
        false,
        nlev as i32,
        &cape_cfg,
    )
    .unwrap();
    let mut trop_cfg = TropopauseConfig::default();
    trop_cfg
        .apply_legacy_overrides(Some(5_000.0), Some(50_000.0), Some(0.002))
        .unwrap();
    let ref_trop = diagnose_tropopause_hybrid_with_config(
        &t,
        None,
        ncol,
        nlev,
        &ak,
        &bk,
        &ps,
        Some(&orog),
        2,
        None,
        &trop_cfg,
    )
    .unwrap();

    for &cl in &[1usize, 4, 16, nlev] {
        let mut fz = StreamingFreezingLevelAccumulator::new_hybrid(
            &ak,
            &bk,
            &ps,
            Some(&zs),
            273.15,
            FreezingCrossingMode::Lowest,
            SubfreezingMode::Surface,
            tc,
            8,
        )
        .unwrap();
        let mut cb =
            StreamingCloudBaseAccumulator::new_hybrid(&ak, &bk, &ps, Some(&zs), 0.5, 0.5, tc, 8)
                .unwrap();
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
        let mut gust =
            StreamingWindGustAccumulator::new_hybrid(&ak, &bk, &ps, &u10, &v10, 0.6, 8).unwrap();
        let mut ptype =
            StreamingPrecipitationTypeAccumulator::new_hybrid(&ak, &bk, &ps, 0.0, tc, 8).unwrap();
        let mut cape = StreamingCapeCinAccumulator::new_hybrid(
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
        let mut trop = StreamingTropopauseAccumulator::new_hybrid_with_options(
            &ak,
            &bk,
            &ps,
            TropopauseOptions {
                mode: 2,
                config: Some(trop_cfg),
                orography_geopotential: Some(&orog),
                constants: Some(&tc),
            },
            8,
        )
        .unwrap();

        let mut fz_done = false;
        let mut cb_done = false;
        let mut srh_done = false;
        let mut gust_done = false;
        let mut ptype_done = false;
        let mut cape_done = false;
        let mut trop_done = false;
        let mut cb_chunks_fed = 0usize;

        for (ks, ke) in chunk_ranges_bottom_up(nlev, cl) {
            let tc_b = slice_chunk(&t, ncol, nlev, 1, ks, ke);
            let qc_b = slice_chunk(&q, ncol, nlev, 1, ks, ke);
            let uc_b = slice_chunk(&u, ncol, nlev, 1, ks, ke);
            let vc_b = slice_chunk(&v, ncol, nlev, 1, ks, ke);
            let cc_b = slice_chunk(&cc, ncol, nlev, 1, ks, ke);

            if !fz_done {
                fz_done = fz
                    .update_chunk(ks, ke, &tc_b, Some(&qc_b), ncol, 1)
                    .unwrap();
            }
            if !cb_done {
                cb_chunks_fed += 1;
                cb_done = cb
                    .update_chunk(ks, ke, &cc_b, &tc_b, Some(&qc_b), ncol, 1)
                    .unwrap();
            }
            if !srh_done {
                srh_done = srh
                    .update_chunk(ks, ke, &uc_b, &vc_b, &tc_b, Some(&qc_b), ncol, 1)
                    .unwrap();
            }
            if !gust_done {
                gust_done = gust.update_chunk(ks, ke, &uc_b, &vc_b, ncol, 1).unwrap();
            }
            if !ptype_done {
                ptype_done = ptype.update_chunk(ks, ke, &tc_b, None, ncol, 1).unwrap();
            }
            if !cape_done {
                cape_done = cape.update_chunk(ks, ke, &tc_b, &qc_b, ncol, 1).unwrap();
            }
            if !trop_done {
                trop_done = trop.update_chunk(ks, ke, &tc_b, ncol, 1).unwrap();
            }
        }

        if cl == 1 {
            assert!(cb_done);
            assert!(
                cb_chunks_fed < nlev,
                "cloud base early exit should skip top chunks"
            );
        }

        let got_fz = fz.finalize().unwrap();
        assert_close_slice(&got_fz.height, &ref_fz.height, 1e-12, 1e-6, "fz height");
        assert_close_slice(
            &got_fz.height_above_orography,
            &ref_fz.height_above_orography,
            1e-12,
            1e-6,
            "fz height_agl",
        );
        assert_close_slice(&got_fz.pressure, &ref_fz.pressure, 1e-12, 1e-4, "fz p");

        let got_cb = cb.finalize().unwrap();
        assert_close_slice(&got_cb.cloud_base, &ref_cb.cloud_base, 1e-12, 1e-6, "cb h");
        assert_close_slice(&got_cb.ceiling, &ref_cb.ceiling, 1e-12, 1e-6, "cb ceil");
        assert_close_slice(
            &got_cb.cloud_base_above_orography,
            &ref_cb.cloud_base_above_orography,
            1e-12,
            1e-6,
            "cb h_agl",
        );
        assert_close_slice(
            &got_cb.ceiling_above_orography,
            &ref_cb.ceiling_above_orography,
            1e-12,
            1e-6,
            "cb ceil_agl",
        );
        assert_close_slice(
            got_cb.cloud_base_pressure.as_ref().unwrap(),
            ref_cb.cloud_base_pressure.as_ref().unwrap(),
            1e-12,
            1e-4,
            "cb p",
        );
        assert_close_slice(
            got_cb.ceiling_pressure.as_ref().unwrap(),
            ref_cb.ceiling_pressure.as_ref().unwrap(),
            1e-12,
            1e-4,
            "cb ceil_p",
        );

        let got_srh = srh.finalize().unwrap();
        assert_close_slice(&got_srh.srh, &ref_srh.srh, 1e-12, 1e-6, "srh");
        assert_close_slice(
            &got_srh.storm_u,
            &ref_srh.storm_u,
            1e-12,
            1e-12,
            "srh storm_u",
        );
        assert_close_slice(
            &got_srh.storm_v,
            &ref_srh.storm_v,
            1e-12,
            1e-12,
            "srh storm_v",
        );

        let g_gust = gust.finalize().unwrap();
        let g_ptype = ptype.finalize().unwrap();
        let g_cape = cape.finalize().unwrap();
        let g_trop = trop.finalize().unwrap();
        assert_close_slice(
            &g_gust,
            &ref_gust,
            1e-12,
            1e-12,
            &format!("gust vs mono cl={cl}"),
        );
        assert_close_slice(
            &g_ptype,
            &ref_ptype,
            1e-12,
            1e-12,
            &format!("ptype vs mono cl={cl}"),
        );
        assert_close_slice(
            &g_cape.cape,
            &ref_cape.cape,
            1e-10,
            1e-8,
            &format!("cape vs mono cl={cl}"),
        );
        assert_close_slice(
            &g_cape.cin,
            &ref_cape.cin,
            1e-10,
            1e-8,
            &format!("cin vs mono cl={cl}"),
        );
        assert_eq!(
            g_cape.lcl_level, ref_cape.lcl_level,
            "cape lcl_level cl={cl}"
        );
        assert_eq!(
            g_cape.lfc_level, ref_cape.lfc_level,
            "cape lfc_level cl={cl}"
        );
        assert_eq!(g_cape.el_level, ref_cape.el_level, "cape el_level cl={cl}");
        assert_close_slice(
            &g_cape.lcl_pressure,
            &ref_cape.lcl_pressure,
            1e-10,
            1e-6,
            &format!("cape lcl_p cl={cl}"),
        );
        assert_close_slice(
            &g_cape.lfc_pressure,
            &ref_cape.lfc_pressure,
            1e-10,
            1e-6,
            &format!("cape lfc_p cl={cl}"),
        );
        assert_close_slice(
            &g_cape.el_pressure,
            &ref_cape.el_pressure,
            1e-10,
            1e-6,
            &format!("cape el_p cl={cl}"),
        );
        assert_close_slice(
            &g_cape.tcvs,
            &ref_cape.tcvs,
            1e-10,
            1e-8,
            &format!("cape tcvs cl={cl}"),
        );
        assert_close_slice(
            &g_cape.mlcape,
            &ref_cape.mlcape,
            1e-10,
            1e-8,
            &format!("cape mlcape cl={cl}"),
        );
        assert_eq!(
            g_trop.level_index, ref_trop.level_index,
            "trop level cl={cl}"
        );
        assert_close_slice(
            &g_trop.pressure,
            &ref_trop.pressure,
            1e-12,
            1e-9,
            &format!("trop p vs mono cl={cl}"),
        );
        assert_close_slice(
            &g_trop.temperature,
            &ref_trop.temperature,
            1e-12,
            1e-9,
            &format!("trop t vs mono cl={cl}"),
        );
        assert_close_slice(
            g_trop
                .geopotential
                .as_ref()
                .expect("streaming trop geopotential"),
            ref_trop
                .geopotential
                .as_ref()
                .expect("ref trop geopotential"),
            1e-11,
            1e-7,
            &format!("trop geopot vs mono cl={cl}"),
        );
    }
}

#[test]
fn test_budget_formulation_parse_and_merge_rejection() {
    assert_eq!(BudgetFormulation::default(), BudgetFormulation::Coupled);
    assert_eq!(BudgetFormulation::Coupled.as_str(), "coupled");
    assert_eq!(BudgetFormulation::Atmospheric.as_str(), "atmospheric");
    assert_eq!(BudgetFormulation::Classic.as_str(), "classic");

    for (raw, expected) in [
        ("coupled", BudgetFormulation::Coupled),
        ("COUPLED", BudgetFormulation::Coupled),
        ("  Coupled\t", BudgetFormulation::Coupled),
        ("atmospheric", BudgetFormulation::Atmospheric),
        ("Atmospheric", BudgetFormulation::Atmospheric),
        (" ATMOSPHERIC ", BudgetFormulation::Atmospheric),
        ("classic", BudgetFormulation::Classic),
        ("CLASSIC", BudgetFormulation::Classic),
        ("\nClassic ", BudgetFormulation::Classic),
    ] {
        assert_eq!(
            BudgetFormulation::parse(raw).unwrap(),
            expected,
            "parse({raw:?})"
        );
    }

    for bad in ["", "   ", "dry", "moist", "coupled_ocean"] {
        match BudgetFormulation::parse(bad) {
            Err(FullposError::InvalidArgument(msg)) => {
                assert!(
                    msg.contains("coupled")
                        && msg.contains("atmospheric")
                        && msg.contains("classic"),
                    "unexpected error message for {bad:?}: {msg}"
                );
            }
            other => panic!("expected InvalidArgument for {bad:?}, got {other:?}"),
        }
    }

    // Verify reset preserves formulation and merge rejects mismatched formulations.
    let (ak, bk) = build_l20_hybrid();
    let nlev = ak.len() - 1;
    let ncol = 4usize;
    let (ps, orog, t, q, u, v) = synthetic_profiles(ncol, nlev, 1, &ak, &bk);
    let tc = ThermodynamicConstants::default();
    let phi_exp = vec![5_000.0_f64; ncol * nlev];

    let cfg_coupled = BudgetConfig {
        formulation: BudgetFormulation::Coupled,
        ..BudgetConfig::default()
    };
    let cfg_atmo = BudgetConfig {
        formulation: BudgetFormulation::Atmospheric,
        ..BudgetConfig::default()
    };
    let cfg_classic = BudgetConfig {
        formulation: BudgetFormulation::Classic,
        ..BudgetConfig::default()
    };

    let mut acc_c =
        StreamingBudgetAccumulator::new_hybrid(&ak, &bk, &ps, Some(&orog), tc, cfg_coupled)
            .unwrap();
    let mut acc_a =
        StreamingBudgetAccumulator::new_hybrid(&ak, &bk, &ps, Some(&orog), tc, cfg_atmo).unwrap();
    let acc_k =
        StreamingBudgetAccumulator::new_pressure(ncol, nlev, false, None, tc, cfg_classic).unwrap();

    assert_eq!(acc_c.formulation(), BudgetFormulation::Coupled);
    assert_eq!(acc_a.formulation(), BudgetFormulation::Atmospheric);
    assert_eq!(acc_k.formulation(), BudgetFormulation::Classic);

    let mid = nlev / 2;
    let uc1 = slice_chunk(&u, ncol, nlev, 1, 0, mid);
    let vc1 = slice_chunk(&v, ncol, nlev, 1, 0, mid);
    let qc1 = slice_chunk(&q, ncol, nlev, 1, 0, mid);
    let tc1 = slice_chunk(&t, ncol, nlev, 1, 0, mid);
    let pc1 = slice_chunk(&phi_exp, ncol, nlev, 1, 0, mid);
    acc_c
        .update_hybrid_chunk::<f64, f64>(0, mid, &uc1, &vc1, &qc1, &tc1, Some(&pc1), ncol, 1)
        .unwrap();
    let uc2 = slice_chunk(&u, ncol, nlev, 1, mid, nlev);
    let vc2 = slice_chunk(&v, ncol, nlev, 1, mid, nlev);
    let qc2 = slice_chunk(&q, ncol, nlev, 1, mid, nlev);
    let tc2 = slice_chunk(&t, ncol, nlev, 1, mid, nlev);
    let pc2 = slice_chunk(&phi_exp, ncol, nlev, 1, mid, nlev);
    acc_a
        .update_hybrid_chunk::<f64, f64>(mid, nlev, &uc2, &vc2, &qc2, &tc2, Some(&pc2), ncol, 1)
        .unwrap();

    assert!(matches!(
        acc_c.merge(&acc_a),
        Err(FullposError::InvalidArgument(_))
    ));
    acc_a.reset();
    assert_eq!(acc_a.formulation(), BudgetFormulation::Atmospheric);
}

#[test]
fn test_budget_formulations_hybrid_and_pressure_parity() {
    let (ak, bk) = build_l20_hybrid();
    let nlev = ak.len() - 1;
    let custom_tc = ThermodynamicConstants {
        rd: 287.058,
        rv: 461.5,
        retv: 461.5 / 287.058 - 1.0,
        g: 9.81,
        cp_dry: 1004.7,
        cp_vapor: 1846.0,
        c_liquid: 4218.0,
        lv: 2.501e6,
        t_ref: 273.15,
        ..ThermodynamicConstants::default()
    };
    let t_ref_h = 273.15_f64;

    for &(n_outer, n_inner) in &[(6usize, 1usize), (2usize, 4usize)] {
        let ncol = n_outer * n_inner;
        let (ps, orog, t, q, u, v) = synthetic_profiles(n_outer, nlev, n_inner, &ak, &bk);
        let du: Vec<f64> = (0..ncol).map(|j| 0.35 - 0.08 * (j as f64)).collect();
        let dv: Vec<f64> = (0..ncol).map(|j| -0.2 + 0.04 * (j as f64)).collect();

        // Build matching explicit half-pressure field in `(n_outer, nlev + 1, n_inner)` C-order.
        let mut p_half_full = vec![0.0_f64; ncol * (nlev + 1)];
        for o in 0..n_outer {
            for ci in 0..n_inner {
                let j = o * n_inner + ci;
                for k in 0..=nlev {
                    let p_idx = if n_inner == 1 {
                        j * (nlev + 1) + k
                    } else {
                        (o * (nlev + 1) + k) * n_inner + ci
                    };
                    p_half_full[p_idx] = ak[k] + bk[k] * ps[j];
                }
            }
        }

        // Closed-form analytical column integrals for all 3 formulations.
        let mut ref_m_h_coupled = vec![0.0_f64; ncol];
        let mut ref_m_hs_coupled = vec![0.0_f64; ncol];
        let mut ref_f_hu_coupled = vec![0.0_f64; ncol];
        let mut ref_f_hv_coupled = vec![0.0_f64; ncol];
        let mut ref_m_h_atmo = vec![0.0_f64; ncol];
        let mut ref_m_hs_atmo = vec![0.0_f64; ncol];
        let mut ref_f_hu_atmo = vec![0.0_f64; ncol];
        let mut ref_f_hv_atmo = vec![0.0_f64; ncol];
        let mut ref_m_h_classic = vec![0.0_f64; ncol];
        let mut ref_m_hs_classic = vec![0.0_f64; ncol];
        let mut ref_f_hu_classic = vec![0.0_f64; ncol];
        let mut ref_f_hv_classic = vec![0.0_f64; ncol];
        let mut ref_phi_diff_storage = vec![0.0_f64; ncol];
        let mut ref_m_hs_phis_atmo = vec![0.0_f64; ncol];
        let mut ref_top_boundary_term = vec![0.0_f64; ncol];
        let mut ref_m_lq_folh = vec![0.0_f64; ncol];
        let mut ref_f_lqu_folh = vec![0.0_f64; ncol];
        let mut ref_f_lqv_folh = vec![0.0_f64; ncol];
        let mut ref_m_lq_const = vec![0.0_f64; ncol];
        let mut ref_f_lqu_const = vec![0.0_f64; ncol];
        let mut ref_f_lqv_const = vec![0.0_f64; ncol];
        let mut ref_delta_m_h = vec![0.0_f64; ncol];
        let mut ref_delta_f_hu = vec![0.0_f64; ncol];
        let mut ref_delta_f_hv = vec![0.0_f64; ncol];

        for o in 0..n_outer {
            for ci in 0..n_inner {
                let j = o * n_inner + ci;
                let mut phi_b = orog[j];
                for k in (0..nlev).rev() {
                    let p_top = ak[k] + bk[k] * ps[j];
                    let p_bot = ak[k + 1] + bk[k + 1] * ps[j];
                    let dp = p_bot - p_top;
                    let (lnpr, alph) = if k == 0 && p_top <= 0.1 {
                        ((p_bot / 0.1).ln(), core::f64::consts::LN_2)
                    } else {
                        let lr = (p_bot / p_top).ln();
                        (lr, 1.0 - (p_top / dp) * lr)
                    };
                    let idx = if n_inner == 1 {
                        j * nlev + k
                    } else {
                        (o * nlev + k) * n_inner + ci
                    };
                    let t0 = t[idx];
                    let q0 = q[idx];
                    let u0 = u[idx];
                    let v0 = v[idx];
                    let r_moist = custom_tc.rd + (custom_tc.rv - custom_tc.rd) * q0;
                    let rt = r_moist * t0;
                    let phi_k = phi_b + alph * rt;
                    phi_b += rt * lnpr;

                    let dry = 1.0 - q0;
                    let dt = t0 - t_ref_h;
                    let h_c = (dry * custom_tc.cp_dry + q0 * custom_tc.c_liquid) * dt + phi_k;
                    let h_a = (dry * custom_tc.cp_dry) * dt + phi_k;
                    let h_k = custom_tc.cp_dry * dt + phi_k;
                    let hs_c = h_c - rt;
                    let hs_a = h_a - rt;
                    let hs_k = h_k - rt;
                    let dh = q0 * custom_tc.c_liquid * dt;

                    let lv_t = folh_with_constants(t0, 0.0, &custom_tc).unwrap();
                    let lq_f = lv_t * q0;
                    let lq_c = custom_tc.lv * q0;

                    let inv_g = 1.0 / custom_tc.g;
                    let w = dp * inv_g;
                    ref_m_h_coupled[j] += h_c * w;
                    ref_m_hs_coupled[j] += hs_c * w;
                    ref_f_hu_coupled[j] += h_c * u0 * w;
                    ref_f_hv_coupled[j] += h_c * v0 * w;
                    ref_m_h_atmo[j] += h_a * w;
                    ref_m_hs_atmo[j] += hs_a * w;
                    ref_f_hu_atmo[j] += h_a * u0 * w;
                    ref_f_hv_atmo[j] += h_a * v0 * w;
                    ref_m_h_classic[j] += h_k * w;
                    ref_m_hs_classic[j] += hs_k * w;
                    ref_f_hu_classic[j] += h_k * u0 * w;
                    ref_f_hv_classic[j] += h_k * v0 * w;
                    ref_phi_diff_storage[j] += rt * w;
                    ref_m_hs_phis_atmo[j] += ((dry * custom_tc.cp_dry) * dt + orog[j]) * w;
                    if k == 0 {
                        ref_top_boundary_term[j] = if p_top <= 0.1 {
                            (core::f64::consts::LN_2 - 1.0) * p_bot * rt * inv_g
                        } else {
                            -p_top * (phi_b - orog[j]) * inv_g
                        };
                    }
                    ref_m_lq_folh[j] += lq_f * w;
                    ref_f_lqu_folh[j] += lq_f * u0 * w;
                    ref_f_lqv_folh[j] += lq_f * v0 * w;
                    ref_m_lq_const[j] += lq_c * w;
                    ref_f_lqu_const[j] += lq_c * u0 * w;
                    ref_f_lqv_const[j] += lq_c * v0 * w;
                    ref_delta_m_h[j] += dh * w;
                    ref_delta_f_hu[j] += dh * u0 * w;
                    ref_delta_f_hv[j] += dh * v0 * w;
                }
            }
        }

        let cl = 5usize;
        for is_pressure in [false, true] {
            let run_formulation = |formulation: BudgetFormulation| {
                let cfg = BudgetConfig {
                    divide_by_g: true,
                    skipna: false,
                    enthalpy_reference_temp: Some(t_ref_h),
                    input_itemsize: 8,
                    formulation,
                };
                let mut acc = if is_pressure {
                    StreamingBudgetAccumulator::new_pressure(
                        ncol,
                        nlev,
                        false,
                        Some(&orog),
                        custom_tc,
                        cfg,
                    )
                    .unwrap()
                } else {
                    StreamingBudgetAccumulator::new_hybrid(
                        &ak,
                        &bk,
                        &ps,
                        Some(&orog),
                        custom_tc,
                        cfg,
                    )
                    .unwrap()
                };
                for (ks, ke) in chunk_ranges_bottom_up(nlev, cl) {
                    let uc = slice_chunk(&u, n_outer, nlev, n_inner, ks, ke);
                    let vc = slice_chunk(&v, n_outer, nlev, n_inner, ks, ke);
                    let qc = slice_chunk(&q, n_outer, nlev, n_inner, ks, ke);
                    let tc = slice_chunk(&t, n_outer, nlev, n_inner, ks, ke);
                    if is_pressure {
                        let pc = slice_chunk(&p_half_full, n_outer, nlev + 1, n_inner, ks, ke + 1);
                        acc.update_pressure_chunk::<f64, f64, f64>(
                            ks, ke, &uc, &vc, &qc, &tc, &pc, false, None, n_outer, n_inner,
                        )
                        .unwrap();
                    } else {
                        acc.update_hybrid_chunk::<f64, f64>(
                            ks, ke, &uc, &vc, &qc, &tc, None, n_outer, n_inner,
                        )
                        .unwrap();
                    }
                }
                let mom = acc.finalize().unwrap();
                let fin = acc.finalize_budget(&du, &dv).unwrap();
                (mom, fin)
            };

            let (mom_c, fin_c) = run_formulation(BudgetFormulation::Coupled);
            let (mom_a, fin_a) = run_formulation(BudgetFormulation::Atmospheric);
            let (mom_k, fin_k) = run_formulation(BudgetFormulation::Classic);

            let tag = if is_pressure { "pressure" } else { "hybrid" };

            // Coupled parity
            assert_close_slice(&mom_c.m_h, &ref_m_h_coupled, 1e-12, 1e-6, tag);
            assert_close_slice(&mom_c.m_h_storage, &ref_m_hs_coupled, 1e-12, 1e-6, tag);
            assert_close_slice(&mom_c.f_h_u, &ref_f_hu_coupled, 1e-12, 1e-5, tag);
            assert_close_slice(&mom_c.f_h_v, &ref_f_hv_coupled, 1e-12, 1e-5, tag);
            assert_close_slice(&mom_c.m_lq, &ref_m_lq_folh, 1e-12, 1e-6, tag);
            assert_close_slice(&mom_c.f_lq_u, &ref_f_lqu_folh, 1e-12, 1e-5, tag);
            assert_close_slice(&mom_c.f_lq_v, &ref_f_lqv_folh, 1e-12, 1e-5, tag);

            // Atmospheric parity + unchanged latent heat + exact integral(q*c_liquid*(T-T0)) delta
            assert_close_slice(&mom_a.m_h, &ref_m_h_atmo, 1e-12, 1e-6, tag);
            assert_close_slice(&mom_a.m_h_storage, &ref_m_hs_atmo, 1e-12, 1e-6, tag);
            assert_close_slice(&mom_a.f_h_u, &ref_f_hu_atmo, 1e-12, 1e-5, tag);
            assert_close_slice(&mom_a.f_h_v, &ref_f_hv_atmo, 1e-12, 1e-5, tag);
            assert_close_slice(&mom_a.m_lq, &mom_c.m_lq, 1e-14, 1e-10, tag);
            assert_close_slice(&mom_a.f_lq_u, &mom_c.f_lq_u, 1e-14, 1e-10, tag);
            assert_close_slice(&mom_a.f_lq_v, &mom_c.f_lq_v, 1e-14, 1e-10, tag);

            let diff_mh: Vec<f64> = mom_c
                .m_h
                .iter()
                .zip(&mom_a.m_h)
                .map(|(c, a)| c - a)
                .collect();
            let diff_fhu: Vec<f64> = mom_c
                .f_h_u
                .iter()
                .zip(&mom_a.f_h_u)
                .map(|(c, a)| c - a)
                .collect();
            let diff_fhv: Vec<f64> = mom_c
                .f_h_v
                .iter()
                .zip(&mom_a.f_h_v)
                .map(|(c, a)| c - a)
                .collect();
            assert_close_slice(&diff_mh, &ref_delta_m_h, 1e-12, 1e-6, "coupled-atmo m_h");
            assert_close_slice(&diff_fhu, &ref_delta_f_hu, 1e-12, 1e-5, "coupled-atmo f_hu");
            assert_close_slice(&diff_fhv, &ref_delta_f_hv, 1e-12, 1e-5, "coupled-atmo f_hv");

            // Classic parity (cp_dry*(T-T0)+Phi and constant lv*q)
            assert_close_slice(&mom_k.m_h, &ref_m_h_classic, 1e-12, 1e-6, tag);
            assert_close_slice(&mom_k.m_h_storage, &ref_m_hs_classic, 1e-12, 1e-6, tag);
            assert_close_slice(&mom_k.f_h_u, &ref_f_hu_classic, 1e-12, 1e-5, tag);
            assert_close_slice(&mom_k.f_h_v, &ref_f_hv_classic, 1e-12, 1e-5, tag);
            assert_close_slice(&mom_k.m_lq, &ref_m_lq_const, 1e-12, 1e-6, tag);
            assert_close_slice(&mom_k.f_lq_u, &ref_f_lqu_const, 1e-12, 1e-5, tag);
            assert_close_slice(&mom_k.f_lq_v, &ref_f_lqv_const, 1e-12, 1e-5, tag);

            // Exact Moist First-Law enthalpy-minus-internal-energy identity
            // (R_m * T with absolute T) and hydrostatic h - R_m*T + Phi vs h_sens + Phi_s
            // parity across all 3 formulations.
            let diff_phi_c: Vec<f64> = mom_c
                .m_h
                .iter()
                .zip(&mom_c.m_h_storage)
                .map(|(h, hs)| h - hs)
                .collect();
            let diff_phi_a: Vec<f64> = mom_a
                .m_h
                .iter()
                .zip(&mom_a.m_h_storage)
                .map(|(h, hs)| h - hs)
                .collect();
            let diff_phi_k: Vec<f64> = mom_k
                .m_h
                .iter()
                .zip(&mom_k.m_h_storage)
                .map(|(h, hs)| h - hs)
                .collect();
            assert_close_slice(&diff_phi_c, &ref_phi_diff_storage, 1e-12, 1e-6, tag);
            assert_close_slice(&diff_phi_a, &ref_phi_diff_storage, 1e-12, 1e-6, tag);
            assert_close_slice(&diff_phi_k, &ref_phi_diff_storage, 1e-12, 1e-6, tag);
            let ref_atmo_telescoped: Vec<f64> = ref_m_hs_phis_atmo
                .iter()
                .zip(&ref_top_boundary_term)
                .map(|(a, b)| a + b)
                .collect();
            assert_close_slice(
                &mom_a.m_h_storage,
                &ref_atmo_telescoped,
                1e-12,
                1e-6,
                "hydrostatic h_sens + Phi_s parity",
            );
            for j in 0..ncol {
                assert!(
                    mom_c.m_h_storage[j] < mom_c.m_h[j]
                        && mom_a.m_h_storage[j] < mom_a.m_h[j]
                        && mom_k.m_h_storage[j] < mom_k.m_h[j],
                    "expected m_h_storage < m_h for positive absolute T at col {j}"
                );
            }
            for (mom_f, fin_f) in [(&mom_c, &fin_c), (&mom_a, &fin_a), (&mom_k, &fin_k)] {
                let ref_tot: Vec<f64> = (0..ncol)
                    .map(|j| mom_f.m_h_storage[j] + mom_f.m_lq[j] + fin_f.m_k[j])
                    .collect();
                assert_close_slice(&fin_f.m_total_storage, &ref_tot, 1e-14, 1e-9, tag);
            }

            // Two-T_ref invariance: shifting T_0 shifts m_h_storage and m_h identically.
            if !is_pressure {
                for (form, mom_tref) in [
                    (BudgetFormulation::Coupled, &mom_c),
                    (BudgetFormulation::Atmospheric, &mom_a),
                    (BudgetFormulation::Classic, &mom_k),
                ] {
                    let cfg0 = BudgetConfig {
                        divide_by_g: true,
                        skipna: false,
                        enthalpy_reference_temp: Some(0.0),
                        input_itemsize: 8,
                        formulation: form,
                    };
                    let mut acc0 = StreamingBudgetAccumulator::new_hybrid(
                        &ak,
                        &bk,
                        &ps,
                        Some(&orog),
                        custom_tc,
                        cfg0,
                    )
                    .unwrap();
                    for (ks, ke) in chunk_ranges_bottom_up(nlev, cl) {
                        let uc = slice_chunk(&u, n_outer, nlev, n_inner, ks, ke);
                        let vc = slice_chunk(&v, n_outer, nlev, n_inner, ks, ke);
                        let qc = slice_chunk(&q, n_outer, nlev, n_inner, ks, ke);
                        let tc = slice_chunk(&t, n_outer, nlev, n_inner, ks, ke);
                        acc0.update_hybrid_chunk::<f64, f64>(
                            ks, ke, &uc, &vc, &qc, &tc, None, n_outer, n_inner,
                        )
                        .unwrap();
                    }
                    let mom0 = acc0.finalize().unwrap();
                    let d_mh: Vec<f64> = mom_tref
                        .m_h
                        .iter()
                        .zip(&mom0.m_h)
                        .map(|(a, b)| a - b)
                        .collect();
                    let d_mhs: Vec<f64> = mom_tref
                        .m_h_storage
                        .iter()
                        .zip(&mom0.m_h_storage)
                        .map(|(a, b)| a - b)
                        .collect();
                    assert_close_slice(&d_mhs, &d_mh, 1e-12, 1e-6, "T_ref shift invariance");
                    if form == BudgetFormulation::Atmospheric {
                        let expected_atmo_shift: Vec<f64> = mom0
                            .m_dry
                            .iter()
                            .map(|md| -custom_tc.cp_dry * t_ref_h * md)
                            .collect();
                        assert_close_slice(
                            &d_mhs,
                            &expected_atmo_shift,
                            1e-12,
                            1e-6,
                            "Atmospheric T_ref shift equals -cp_dry * T_0 * m_dry",
                        );
                    }
                }

                // Truncated column (p_top > 0) exact hydrostatic h - R_m*T + Phi vs h_sens + Phi_s
                // parity after accounting for the exact -p_top * (Phi_top - Phi_s) / g boundary term,
                // plus explicit retv override propagation.
                let mut ak_trunc = ak.clone();
                ak_trunc[0] = 500.0;
                let tc_retv = ThermodynamicConstants {
                    retv: 0.62,
                    ..custom_tc
                };
                let cfg_trunc = BudgetConfig {
                    divide_by_g: true,
                    skipna: false,
                    enthalpy_reference_temp: Some(t_ref_h),
                    input_itemsize: 8,
                    formulation: BudgetFormulation::Atmospheric,
                };
                let mut acc_trunc = StreamingBudgetAccumulator::new_hybrid(
                    &ak_trunc,
                    &bk,
                    &ps,
                    Some(&orog),
                    tc_retv,
                    cfg_trunc,
                )
                .unwrap();
                for (ks, ke) in chunk_ranges_bottom_up(nlev, cl) {
                    let uc = slice_chunk(&u, n_outer, nlev, n_inner, ks, ke);
                    let vc = slice_chunk(&v, n_outer, nlev, n_inner, ks, ke);
                    let qc = slice_chunk(&q, n_outer, nlev, n_inner, ks, ke);
                    let tc_c = slice_chunk(&t, n_outer, nlev, n_inner, ks, ke);
                    acc_trunc
                        .update_hybrid_chunk::<f64, f64>(
                            ks, ke, &uc, &vc, &qc, &tc_c, None, n_outer, n_inner,
                        )
                        .unwrap();
                }
                let mom_trunc = acc_trunc.finalize().unwrap();
                let mut ref_trunc_storage = vec![0.0_f64; ncol];
                let mut ref_trunc_rm_t = vec![0.0_f64; ncol];
                for o in 0..n_outer {
                    for ci in 0..n_inner {
                        let j = o * n_inner + ci;
                        let mut phi_b = orog[j];
                        for k in (0..nlev).rev() {
                            let p_top = ak_trunc[k] + bk[k] * ps[j];
                            let p_bot = ak_trunc[k + 1] + bk[k + 1] * ps[j];
                            let dp = p_bot - p_top;
                            let lr = (p_bot / p_top).ln();
                            let idx = if n_inner == 1 {
                                j * nlev + k
                            } else {
                                (o * nlev + k) * n_inner + ci
                            };
                            let q0 = q[idx];
                            let t0 = t[idx];
                            let rm = tc_retv.rd * (1.0 + tc_retv.retv * q0);
                            phi_b += rm * t0 * lr;
                            let w = dp / tc_retv.g;
                            ref_trunc_rm_t[j] += rm * t0 * w;
                            ref_trunc_storage[j] +=
                                ((1.0 - q0) * tc_retv.cp_dry * (t0 - t_ref_h) + orog[j]) * w;
                        }
                        let p_top_col = ak_trunc[0] + bk[0] * ps[j];
                        ref_trunc_storage[j] -= p_top_col * (phi_b - orog[j]) / tc_retv.g;
                    }
                }
                let diff_trunc: Vec<f64> = mom_trunc
                    .m_h
                    .iter()
                    .zip(&mom_trunc.m_h_storage)
                    .map(|(h, hs)| h - hs)
                    .collect();
                assert_close_slice(
                    &diff_trunc,
                    &ref_trunc_rm_t,
                    1e-12,
                    1e-6,
                    "explicit retv R_m*T",
                );
                assert_close_slice(
                    &mom_trunc.m_h_storage,
                    &ref_trunc_storage,
                    1e-12,
                    1e-6,
                    "truncated p_top>0 hydrostatic boundary parity",
                );

                // divide_by_g: false scales m_h_storage and m_total_storage by custom_tc.g.
                let cfg_nog = BudgetConfig {
                    divide_by_g: false,
                    skipna: false,
                    enthalpy_reference_temp: Some(t_ref_h),
                    input_itemsize: 8,
                    formulation: BudgetFormulation::Classic,
                };
                let mut acc_nog = StreamingBudgetAccumulator::new_hybrid(
                    &ak,
                    &bk,
                    &ps,
                    Some(&orog),
                    custom_tc,
                    cfg_nog,
                )
                .unwrap();
                for (ks, ke) in chunk_ranges_bottom_up(nlev, cl) {
                    let uc = slice_chunk(&u, n_outer, nlev, n_inner, ks, ke);
                    let vc = slice_chunk(&v, n_outer, nlev, n_inner, ks, ke);
                    let qc = slice_chunk(&q, n_outer, nlev, n_inner, ks, ke);
                    let tc = slice_chunk(&t, n_outer, nlev, n_inner, ks, ke);
                    acc_nog
                        .update_hybrid_chunk::<f64, f64>(
                            ks, ke, &uc, &vc, &qc, &tc, None, n_outer, n_inner,
                        )
                        .unwrap();
                }
                let mom_nog = acc_nog.finalize().unwrap();
                let fin_nog = acc_nog.finalize_budget(&du, &dv).unwrap();
                let scaled_mhs: Vec<f64> =
                    mom_k.m_h_storage.iter().map(|v| v * custom_tc.g).collect();
                let scaled_tot: Vec<f64> = fin_k
                    .m_total_storage
                    .iter()
                    .map(|v| v * custom_tc.g)
                    .collect();
                assert_close_slice(
                    &mom_nog.m_h_storage,
                    &scaled_mhs,
                    1e-12,
                    1e-6,
                    "divide_by_g=false m_h_storage",
                );
                assert_close_slice(
                    &fin_nog.m_total_storage,
                    &scaled_tot,
                    1e-12,
                    1e-6,
                    "divide_by_g=false m_total_storage",
                );
            }

            // Finalized total energy fluxes f_total_{u,v} = f_h + f_lq + f_k
            for j in 0..ncol {
                assert_close_slice(
                    &[fin_c.f_total_u[j], fin_c.f_total_v[j]],
                    &[
                        fin_c.f_h_u[j] + fin_c.f_lq_u[j] + fin_c.f_ku[j],
                        fin_c.f_h_v[j] + fin_c.f_lq_v[j] + fin_c.f_kv[j],
                    ],
                    1e-14,
                    1e-9,
                    "coupled f_total",
                );
                assert_close_slice(
                    &[fin_a.f_total_u[j], fin_a.f_total_v[j]],
                    &[
                        fin_a.f_h_u[j] + fin_a.f_lq_u[j] + fin_a.f_ku[j],
                        fin_a.f_h_v[j] + fin_a.f_lq_v[j] + fin_a.f_kv[j],
                    ],
                    1e-14,
                    1e-9,
                    "atmo f_total",
                );
                assert_close_slice(
                    &[fin_k.f_total_u[j], fin_k.f_total_v[j]],
                    &[
                        fin_k.f_h_u[j] + fin_k.f_lq_u[j] + fin_k.f_ku[j],
                        fin_k.f_h_v[j] + fin_k.f_lq_v[j] + fin_k.f_kv[j],
                    ],
                    1e-14,
                    1e-9,
                    "classic f_total",
                );
            }
        }
    }
}

fn chunk_ranges_top_down(nlev: usize, chunk_levels: usize) -> Vec<(usize, usize)> {
    (0..nlev)
        .step_by(chunk_levels)
        .map(|ks| (ks, (ks + chunk_levels).min(nlev)))
        .collect()
}

fn strided_to_flat(arr: &[f64], n_outer: usize, nlev: usize, n_inner: usize) -> Vec<f64> {
    if n_inner == 1 {
        return arr.to_vec();
    }
    let ncol = n_outer * n_inner;
    let mut out = vec![0.0_f64; ncol * nlev];
    for o in 0..n_outer {
        for ci in 0..n_inner {
            let j = o * n_inner + ci;
            for k in 0..nlev {
                out[j * nlev + k] = arr[(o * nlev + k) * n_inner + ci];
            }
        }
    }
    out
}

fn build_pp_reference(
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    orog: &[f64],
    fields: (&[f64], &[f64], &[f64], &[f64]),
    tgt_p: &[f64],
    tc: ThermodynamicConstants,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let (t_flat, q_flat, u_flat, v_flat) = fields;
    let ncol = ps.len();
    let nlev = ak.len() - 1;
    let ref_ppq = pressure_ppq(q_flat, ncol, nlev, ak, bk, ps, tgt_p).unwrap();
    let ref_ppt = pressure_ppt_with_constants(t_flat, ncol, nlev, ak, bk, ps, tgt_p, &tc).unwrap();
    let (ref_u, ref_v) = pressure_ppuv(u_flat, v_flat, ncol, nlev, ak, bk, ps, tgt_p).unwrap();

    let ref_geop = pressure_ppgeop_with_constants(
        t_flat, None, ncol, nlev, ak, bk, ps, orog, tgt_p, false, &tc,
    )
    .unwrap();
    (ref_ppq, ref_ppt, ref_u, ref_v, ref_geop)
}

#[test]
fn test_multitile_strided_column_and_vvel_parity() {
    let (ak, bk) = build_l20_hybrid();
    let nlev = ak.len() - 1;
    let tc = ThermodynamicConstants::default();
    let ncol = 4096usize;
    let p_1d: Vec<f64> = (0..nlev).map(|k| 1_000.0 + (k as f64) * 5_000.0).collect();

    for &(n_outer, n_inner) in &[(ncol, 1usize), (1usize, ncol)] {
        let (ps, orog, t, q, u, v) = synthetic_profiles(n_outer, nlev, n_inner, &ak, &bk);
        let div: Vec<f64> = u.iter().map(|&x| (x - 15.0) * 1.0e-6).collect();
        let ug: Vec<f64> = v.iter().map(|&x| x * 5.0e-7).collect();
        let dlnps_dt: Vec<f64> = (0..ncol)
            .map(|j| 1.0e-6 * ((j as f64) * 0.13).sin())
            .collect();

        let coord = VerticalCoord::<'_, f64>::Hybrid {
            ak: &ak,
            bk: &bk,
            ps: &ps,
        };
        let ref_gen = column_integral_strided_with_constants(
            &q,
            n_outer,
            nlev,
            n_inner,
            coord,
            BoundSpec::None,
            BoundSpec::None,
            ColumnIntegralConfig {
                divide_by_g: true,
                skipna: false,
            },
            &tc,
        )
        .unwrap();
        let ref_tcwv = diagnose_tcwv_strided_with_constants(
            &q,
            n_outer,
            nlev,
            n_inner,
            coord,
            BoundSpec::None,
            BoundSpec::None,
            false,
            &tc,
        )
        .unwrap();
        let (ref_uq, ref_vq, ref_ivt) = diagnose_ivt_strided_with_constants(
            &q,
            &u,
            &v,
            n_outer,
            nlev,
            n_inner,
            coord,
            BoundSpec::None,
            BoundSpec::None,
            false,
            &tc,
        )
        .unwrap();
        let ref_ce = diagnose_column_energy_strided_with_constants(
            &t,
            Some(&q),
            None,
            Some(&u),
            Some(&v),
            BoundSpec::PerColumn(&orog),
            n_outer,
            nlev,
            n_inner,
            coord,
            BoundSpec::None,
            BoundSpec::None,
            false,
            &tc,
        )
        .unwrap();

        let mut eff_div = vec![0.0_f64; ncol * nlev];
        for o in 0..n_outer {
            for k in 0..nlev {
                let da_k = ak[k + 1] - ak[k];
                let db_k = bk[k + 1] - bk[k];
                for ci in 0..n_inner {
                    let j = o * n_inner + ci;
                    let idx = if n_inner == 1 {
                        j * nlev + k
                    } else {
                        (o * nlev + k) * n_inner + ci
                    };
                    let dp_k = da_k + db_k * ps[j];
                    eff_div[idx] = div[idx] + (db_k / dp_k) * ps[j] * ug[idx];
                }
            }
        }
        let ref_dpdt: Vec<f64> = column_integral_strided_with_constants(
            &eff_div,
            n_outer,
            nlev,
            n_inner,
            coord,
            BoundSpec::None,
            BoundSpec::None,
            ColumnIntegralConfig {
                divide_by_g: false,
                skipna: false,
            },
            &tc,
        )
        .unwrap()
        .into_iter()
        .map(|s| -s)
        .collect();

        let vvel_cases = [
            (
                true,
                VerticalVelocityConfig {
                    output: VerticalVelocityOutput::Omega,
                    level_location: LevelLocation::Full,
                    skipna: false,
                },
            ),
            (
                true,
                VerticalVelocityConfig {
                    output: VerticalVelocityOutput::W,
                    level_location: LevelLocation::Full,
                    skipna: false,
                },
            ),
            (
                true,
                VerticalVelocityConfig {
                    output: VerticalVelocityOutput::W,
                    level_location: LevelLocation::Half,
                    skipna: false,
                },
            ),
            (
                true,
                VerticalVelocityConfig {
                    output: VerticalVelocityOutput::SigmaDot,
                    level_location: LevelLocation::Full,
                    skipna: false,
                },
            ),
            (
                true,
                VerticalVelocityConfig {
                    output: VerticalVelocityOutput::SigmaDot,
                    level_location: LevelLocation::Half,
                    skipna: false,
                },
            ),
            (
                false,
                VerticalVelocityConfig {
                    output: VerticalVelocityOutput::Omega,
                    level_location: LevelLocation::Full,
                    skipna: false,
                },
            ),
            (
                false,
                VerticalVelocityConfig {
                    output: VerticalVelocityOutput::W,
                    level_location: LevelLocation::Half,
                    skipna: false,
                },
            ),
        ];

        for &cl in &[1usize, 7, nlev] {
            let mut acc_gen = StreamingColumnIntegralAccumulator::new_hybrid(
                StreamingColumnIntegralMode::Generic {
                    divide_by_g: true,
                    skipna: false,
                },
                &ak,
                &bk,
                &ps,
                None,
                BoundSpec::None,
                BoundSpec::None,
                tc,
                8,
            )
            .unwrap();
            let mut acc_tcwv = StreamingColumnIntegralAccumulator::new_hybrid(
                StreamingColumnIntegralMode::Tcwv { skipna: false },
                &ak,
                &bk,
                &ps,
                None,
                BoundSpec::None,
                BoundSpec::None,
                tc,
                8,
            )
            .unwrap();
            let mut acc_ivt = StreamingColumnIntegralAccumulator::new_hybrid(
                StreamingColumnIntegralMode::Ivt { skipna: false },
                &ak,
                &bk,
                &ps,
                None,
                BoundSpec::None,
                BoundSpec::None,
                tc,
                8,
            )
            .unwrap();
            let mut acc_ce = StreamingColumnIntegralAccumulator::new_hybrid(
                StreamingColumnIntegralMode::ColumnEnergy {
                    has_q: true,
                    has_ke: true,
                    skipna: false,
                },
                &ak,
                &bk,
                &ps,
                Some(&orog),
                BoundSpec::None,
                BoundSpec::None,
                tc,
                8,
            )
            .unwrap();

            for (ks, ke) in chunk_ranges_bottom_up(nlev, cl) {
                let qc = slice_chunk(&q, n_outer, nlev, n_inner, ks, ke);
                let tc_b = slice_chunk(&t, n_outer, nlev, n_inner, ks, ke);
                let uc = slice_chunk(&u, n_outer, nlev, n_inner, ks, ke);
                let vc = slice_chunk(&v, n_outer, nlev, n_inner, ks, ke);
                acc_gen
                    .update_scalar_chunk::<f64, f64>(ks, ke, &qc, None, false, n_outer, n_inner)
                    .unwrap();
                acc_tcwv
                    .update_scalar_chunk::<f64, f64>(ks, ke, &qc, None, false, n_outer, n_inner)
                    .unwrap();
                acc_ivt
                    .update_ivt_chunk::<f64, f64>(
                        ks, ke, &qc, &uc, &vc, None, false, n_outer, n_inner,
                    )
                    .unwrap();
                acc_ce
                    .update_energy_chunk::<f64, f64, f64>(
                        ks,
                        ke,
                        &tc_b,
                        Some(&qc),
                        None,
                        Some(&uc),
                        Some(&vc),
                        None,
                        false,
                        n_outer,
                        n_inner,
                    )
                    .unwrap();
            }

            let ctx = format!("layout=({n_outer},{n_inner}) cl={cl}");
            if let StreamingColumnIntegralOutput::Generic(g) = acc_gen.finalize().unwrap() {
                assert_close_slice(&g, &ref_gen, 1e-12, 1e-12, &format!("gen {ctx}"));
            }
            if let StreamingColumnIntegralOutput::Tcwv(g) = acc_tcwv.finalize().unwrap() {
                assert_close_slice(&g, &ref_tcwv, 1e-12, 1e-12, &format!("tcwv {ctx}"));
            }
            if let StreamingColumnIntegralOutput::Ivt { u, v, magnitude } =
                acc_ivt.finalize().unwrap()
            {
                assert_close_slice(&u, &ref_uq, 1e-12, 1e-12, &format!("ivt_u {ctx}"));
                assert_close_slice(&v, &ref_vq, 1e-12, 1e-12, &format!("ivt_v {ctx}"));
                assert_close_slice(
                    &magnitude,
                    &ref_ivt,
                    1e-12,
                    1e-12,
                    &format!("ivt_mag {ctx}"),
                );
            }
            if let StreamingColumnIntegralOutput::ColumnEnergy(ce) = acc_ce.finalize().unwrap() {
                assert_close_slice(&ce.dse, &ref_ce.dse, 1e-12, 1e-6, &format!("dse {ctx}"));
                assert_close_slice(
                    ce.mse.as_ref().unwrap(),
                    ref_ce.mse.as_ref().unwrap(),
                    1e-12,
                    1e-6,
                    &format!("mse {ctx}"),
                );
                assert_close_slice(
                    ce.ke.as_ref().unwrap(),
                    ref_ce.ke.as_ref().unwrap(),
                    1e-12,
                    1e-6,
                    &format!("ke {ctx}"),
                );
            }

            // StreamingVerticalVelocityState parity vs monolithic & K=1/7/nlev
            for &(is_hybrid, cfg) in &vvel_cases {
                let out_nlev = match cfg.level_location {
                    LevelLocation::Full => nlev,
                    LevelLocation::Half => nlev + 1,
                };
                let ref_vv = if cfg.level_location == LevelLocation::Full
                    || (!is_hybrid && cfg.output == VerticalVelocityOutput::Omega)
                {
                    if is_hybrid {
                        vertical_velocity_strided(
                            &div,
                            Some(&ug),
                            Some(&dlnps_dt),
                            Some(&t),
                            Some(&q),
                            n_outer,
                            nlev,
                            n_inner,
                            coord,
                            cfg,
                            &tc,
                        )
                        .unwrap()
                    } else {
                        vertical_velocity_strided(
                            &div,
                            None,
                            None,
                            Some(&t),
                            Some(&q),
                            n_outer,
                            nlev,
                            n_inner,
                            VerticalCoord::FullPressures {
                                p_full: &p_1d,
                                is_1d: true,
                                ps: Some(&ps),
                            },
                            cfg,
                            &tc,
                        )
                        .unwrap()
                    }
                } else {
                    let mut mono_vv = if is_hybrid {
                        StreamingVerticalVelocityState::new_hybrid(
                            n_outer,
                            nlev,
                            n_inner,
                            &ak,
                            &bk,
                            &ps,
                            Some(&dlnps_dt),
                            cfg,
                            tc,
                        )
                        .unwrap()
                    } else {
                        StreamingVerticalVelocityState::new_pressure_1d(
                            n_outer,
                            nlev,
                            n_inner,
                            &p_1d,
                            true,
                            Some(&ps),
                            cfg,
                            tc,
                        )
                        .unwrap()
                    };
                    mono_vv
                        .update_chunk(
                            &div,
                            if is_hybrid { Some(&ug) } else { None },
                            Some(&t),
                            Some(&q),
                            nlev,
                            Some(0),
                            Some(nlev),
                        )
                        .unwrap()
                };

                let mut vv_acc = if is_hybrid {
                    StreamingVerticalVelocityState::new_hybrid(
                        n_outer,
                        nlev,
                        n_inner,
                        &ak,
                        &bk,
                        &ps,
                        Some(&dlnps_dt),
                        cfg,
                        tc,
                    )
                    .unwrap()
                } else {
                    StreamingVerticalVelocityState::new_pressure_1d(
                        n_outer,
                        nlev,
                        n_inner,
                        &p_1d,
                        true,
                        Some(&ps),
                        cfg,
                        tc,
                    )
                    .unwrap()
                };

                let mut assembled = vec![0.0_f64; ncol * out_nlev];
                let mut out_k_cursor = 0usize;
                for (ks, ke) in chunk_ranges_top_down(nlev, cl) {
                    let c_levels = ke - ks;
                    let div_c = slice_chunk(&div, n_outer, nlev, n_inner, ks, ke);
                    let ug_c = if is_hybrid {
                        Some(slice_chunk(&ug, n_outer, nlev, n_inner, ks, ke))
                    } else {
                        None
                    };
                    let t_c = slice_chunk(&t, n_outer, nlev, n_inner, ks, ke);
                    let q_c = slice_chunk(&q, n_outer, nlev, n_inner, ks, ke);
                    let emitted = vv_acc
                        .update_chunk(
                            &div_c,
                            ug_c.as_deref(),
                            Some(&t_c),
                            Some(&q_c),
                            c_levels,
                            Some(ks),
                            Some(ke),
                        )
                        .unwrap();
                    let emit_nlev = emitted.len() / ncol;
                    if n_inner == 1 {
                        for j in 0..ncol {
                            let src = &emitted[j * emit_nlev..(j + 1) * emit_nlev];
                            let dst_off = j * out_nlev + out_k_cursor;
                            assembled[dst_off..dst_off + emit_nlev].copy_from_slice(src);
                        }
                    } else {
                        let dst_off = out_k_cursor * n_inner;
                        assembled[dst_off..dst_off + emitted.len()].copy_from_slice(&emitted);
                    }
                    out_k_cursor += emit_nlev;
                }
                assert_eq!(out_k_cursor, out_nlev);
                assert_close_slice(
                    &assembled,
                    &ref_vv,
                    1e-12,
                    1e-10,
                    &format!("vvel hyb={is_hybrid} {:?} {ctx}", cfg),
                );
                if is_hybrid {
                    let dpdt = vv_acc.finalize_surface_pressure_tendency().unwrap();
                    assert_close_slice(&dpdt, &ref_dpdt, 1e-12, 1e-12, &format!("dpdt {ctx}"));
                }
            }
        }
    }
}

#[test]
fn test_multitile_strided_remap_interp_ocean_parity() {
    let (ak, bk) = build_l20_hybrid();
    let nlev = ak.len() - 1;
    let tc = ThermodynamicConstants::default();
    let ncol = 4096usize;
    let tgt_p_half = vec![0.0, 5_000.0, 20_000.0, 50_000.0, 80_000.0, 105_000.0];
    let nout_cr = tgt_p_half.len() - 1;
    let tgt_p = vec![25_000.0, 50_000.0, 85_000.0, 102_000.0];
    let n_p = tgt_p.len();

    for &(n_outer, n_inner) in &[(ncol, 1usize), (1usize, ncol)] {
        let (ps, orog, t, q, u, v) = synthetic_profiles(n_outer, nlev, n_inner, &ak, &bk);
        let t_flat = strided_to_flat(&t, n_outer, nlev, n_inner);
        let q_flat = strided_to_flat(&q, n_outer, nlev, n_inner);
        let u_flat = strided_to_flat(&u, n_outer, nlev, n_inner);
        let v_flat = strided_to_flat(&v, n_outer, nlev, n_inner);
        let (ref_ppq, ref_ppt, ref_u, ref_v, ref_geop) = build_pp_reference(
            &ak,
            &bk,
            &ps,
            &orog,
            (&t_flat, &q_flat, &u_flat, &v_flat),
            &tgt_p,
            tc,
        );

        for method in [
            ConservativeRemapMethod::PiecewiseConstant,
            ConservativeRemapMethod::Ppm,
        ] {
            let cfg = ConservativeRemapConfig {
                method,
                out_of_bounds: OutOfBoundsPolicy::Nan,
                positive_definite: false,
            };
            let ref_cr_raw = conservative_remap_hybrid_to_pressures_strided(
                &q,
                n_outer,
                nlev,
                n_inner,
                &ak,
                &bk,
                &ps,
                &tgt_p_half,
                nout_cr,
                true,
                cfg,
            )
            .unwrap();
            let ref_cr = strided_to_flat(&ref_cr_raw, n_outer, nout_cr, n_inner);
            let mut cr_cl1: Option<Vec<f64>> = None;
            for &cl in &[1usize, 7, nlev] {
                let mut acc = StreamingConservativeRemapAccumulator::new_hybrid_to_pressures(
                    &ak,
                    &bk,
                    &ps,
                    &tgt_p_half,
                    true,
                    nout_cr,
                    cfg,
                    8,
                )
                .unwrap();
                for (ks, ke) in chunk_ranges_top_down(nlev, cl) {
                    let qc = slice_chunk(&q, n_outer, nlev, n_inner, ks, ke);
                    acc.update_chunk::<f64, f64>(ks, ke, &qc, None, false, n_outer, n_inner)
                        .unwrap();
                }
                let got = acc.finalize().unwrap();
                assert_close_slice(
                    &got,
                    &ref_cr,
                    1e-12,
                    1e-12,
                    &format!("remap {:?} ({n_outer},{n_inner}) cl={cl}", method),
                );
                if let Some(ref base) = cr_cl1 {
                    assert_close_slice(&got, base, 1e-14, 1e-14, "remap chunk invariance");
                } else {
                    cr_cl1 = Some(got);
                }
            }
        }

        let mut ppq_cl1: Option<Vec<f64>> = None;
        let mut ppt_cl1: Option<Vec<f64>> = None;
        let mut ppuv_cl1: Option<(Vec<f64>, Vec<f64>)> = None;
        let mut ppz_cl1: Option<Vec<f64>> = None;

        for &cl in &[1usize, 7, nlev] {
            let mut a_q = StreamingVerticalInterpAccumulator::new_hybrid(
                VerticalStreamInterpMode::Ppq,
                &ak,
                &bk,
                &ps,
                None,
                &tgt_p,
                true,
                n_p,
                tc,
                8,
            )
            .unwrap();
            let mut a_t = StreamingVerticalInterpAccumulator::new_hybrid(
                VerticalStreamInterpMode::Ppt { extrapolate: true },
                &ak,
                &bk,
                &ps,
                None,
                &tgt_p,
                true,
                n_p,
                tc,
                8,
            )
            .unwrap();
            let mut a_uv = StreamingVerticalInterpAccumulator::new_hybrid(
                VerticalStreamInterpMode::Ppuv,
                &ak,
                &bk,
                &ps,
                None,
                &tgt_p,
                true,
                n_p,
                tc,
                8,
            )
            .unwrap();
            let mut a_z = StreamingVerticalInterpAccumulator::new_hybrid(
                VerticalStreamInterpMode::Ppgeop { extrapolate: true },
                &ak,
                &bk,
                &ps,
                Some(&orog),
                &tgt_p,
                true,
                n_p,
                tc,
                8,
            )
            .unwrap();

            for (ks, ke) in chunk_ranges_bottom_up(nlev, cl) {
                let qc = slice_chunk(&q, n_outer, nlev, n_inner, ks, ke);
                let tc_b = slice_chunk(&t, n_outer, nlev, n_inner, ks, ke);
                let uc = slice_chunk(&u, n_outer, nlev, n_inner, ks, ke);
                let vc = slice_chunk(&v, n_outer, nlev, n_inner, ks, ke);
                a_q.update_chunk::<f64>(ks, ke, &qc, None, n_outer, n_inner)
                    .unwrap();
                a_t.update_chunk::<f64>(ks, ke, &tc_b, None, n_outer, n_inner)
                    .unwrap();
                a_uv.update_chunk::<f64>(ks, ke, &uc, Some(&vc), n_outer, n_inner)
                    .unwrap();
                a_z.update_chunk::<f64>(ks, ke, &tc_b, None, n_outer, n_inner)
                    .unwrap();
            }

            let gq = a_q.finalize().unwrap().0;
            let gt = a_t.finalize().unwrap().0;
            let (gu, gv_opt) = a_uv.finalize().unwrap();
            let gv = gv_opt.unwrap();
            let gz = a_z.finalize().unwrap().0;
            assert_close_slice(
                &gq,
                &ref_ppq,
                1e-12,
                1e-12,
                &format!("ppq ({n_outer},{n_inner}) cl={cl}"),
            );
            assert_close_slice(
                &gt,
                &ref_ppt,
                1e-12,
                1e-10,
                &format!("ppt ({n_outer},{n_inner}) cl={cl}"),
            );
            assert_close_slice(
                &gu,
                &ref_u,
                1e-12,
                1e-12,
                &format!("ppuv_u ({n_outer},{n_inner}) cl={cl}"),
            );
            assert_close_slice(
                &gv,
                &ref_v,
                1e-12,
                1e-12,
                &format!("ppuv_v ({n_outer},{n_inner}) cl={cl}"),
            );
            assert_close_slice(
                &gz,
                &ref_geop,
                1e-12,
                1e-6,
                &format!("ppgeop ({n_outer},{n_inner}) cl={cl}"),
            );

            if let Some(ref b) = ppq_cl1 {
                assert_close_slice(&gq, b, 1e-14, 1e-14, "ppq chunk invariance");
            } else {
                ppq_cl1 = Some(gq);
            }
            if let Some(ref b) = ppt_cl1 {
                assert_close_slice(&gt, b, 1e-14, 1e-12, "ppt chunk invariance");
            } else {
                ppt_cl1 = Some(gt);
            }
            if let Some((ref bu, ref bv)) = ppuv_cl1 {
                assert_close_slice(&gu, bu, 1e-14, 1e-14, "ppuv_u chunk invariance");
                assert_close_slice(&gv, bv, 1e-14, 1e-14, "ppuv_v chunk invariance");
            } else {
                ppuv_cl1 = Some((gu, gv));
            }
            if let Some(ref b) = ppz_cl1 {
                assert_close_slice(&gz, b, 1e-14, 1e-8, "ppgeop chunk invariance");
            } else {
                ppz_cl1 = Some(gz);
            }
        }

        // Ocean multi-tile + strided
        let oz_nlev = 12usize;
        let oz_half: Vec<f64> = (0..=oz_nlev).map(|k| (k as f64) * 100.0).collect();
        let oz_mid: Vec<f64> = (0..oz_nlev).map(|k| (k as f64) * 100.0 + 50.0).collect();
        let oz_dst_half = vec![0.0, 250.0, 600.0, 1200.0];
        let oz_dst_mid = vec![125.0, 425.0, 900.0];
        let mut oz_temp = vec![0.0_f64; ncol * oz_nlev];
        let mut oz_sal = vec![0.0_f64; ncol * oz_nlev];
        let mut oz_vals = vec![0.0_f64; ncol * oz_nlev];
        for o in 0..n_outer {
            for ci in 0..n_inner {
                let j = o * n_inner + ci;
                for k in 0..oz_nlev {
                    let idx = if n_inner == 1 {
                        j * oz_nlev + k
                    } else {
                        (o * oz_nlev + k) * n_inner + ci
                    };
                    oz_temp[idx] = 20.0 - 1.2 * (k as f64) + 0.01 * ((j % 37) as f64);
                    oz_sal[idx] = 34.5 + 0.08 * (k as f64) + 0.005 * ((j % 29) as f64);
                    oz_vals[idx] = 10.0 + 0.5 * (k as f64) + 0.02 * ((j % 41) as f64);
                }
            }
        }
        let bdepth = vec![1150.0; ncol];
        let ref_oc = strided_to_flat(
            &ocean_conservative_remap_depth_strided(
                &oz_vals,
                n_outer,
                oz_nlev,
                n_inner,
                StridedLayout::Uniform1D(&oz_half),
                StridedLayout::Uniform1D(&oz_dst_half),
                3,
                Some(SurfaceLayout::Full2D(&bdepth)),
                Some(true),
            )
            .unwrap(),
            n_outer,
            3,
            n_inner,
        );
        let ref_od_lin = strided_to_flat(
            &ocean_vertical_interp_depth_strided(
                &oz_vals,
                n_outer,
                oz_nlev,
                n_inner,
                StridedLayout::Uniform1D(&oz_mid),
                StridedLayout::Uniform1D(&oz_dst_mid),
                3,
                OceanDepthMethod::Linear,
                OceanExtrapolateMode::Nan,
                Some(SurfaceLayout::Full2D(&bdepth)),
                Some(true),
            )
            .unwrap(),
            n_outer,
            3,
            n_inner,
        );
        let ref_od_pchip = strided_to_flat(
            &ocean_vertical_interp_depth_strided(
                &oz_vals,
                n_outer,
                oz_nlev,
                n_inner,
                StridedLayout::Uniform1D(&oz_mid),
                StridedLayout::Uniform1D(&oz_dst_mid),
                3,
                OceanDepthMethod::Pchip,
                OceanExtrapolateMode::Nan,
                Some(SurfaceLayout::Full2D(&bdepth)),
                Some(true),
            )
            .unwrap(),
            n_outer,
            3,
            n_inner,
        );
        let oz_sigma =
            ocean_potential_density(&oz_temp, &oz_sal, None, 0.0, OceanEos::Teos10, true).unwrap();
        let tgt_sig = vec![26.5, 27.0, 27.5];
        let ref_iso = strided_to_flat(
            &ocean_vertical_interp_isopycnal_strided(
                StridedLayout::Full3D(&oz_vals),
                StridedLayout::Full3D(&oz_sigma),
                n_outer,
                oz_nlev,
                n_inner,
                StridedLayout::Uniform1D(&tgt_sig),
                3,
                OceanDepthMethod::Linear,
                IsopycnalInversionMode::MonotoneEnvelope,
                OceanExtrapolateMode::Nan,
            )
            .unwrap(),
            n_outer,
            3,
            n_inner,
        );

        for &cl in &[1usize, 7, oz_nlev] {
            let mut a_oc = StreamingOceanVerticalAccumulator::new(
                OceanStreamMode::ConservativeDepth,
                ncol,
                oz_nlev,
                &oz_dst_half,
                true,
                3,
                Some(&bdepth),
                true,
                8,
            )
            .unwrap();
            let mut a_lin = StreamingOceanVerticalAccumulator::new(
                OceanStreamMode::Depth {
                    method: OceanDepthMethod::Linear,
                    extrapolate: OceanExtrapolateMode::Nan,
                },
                ncol,
                oz_nlev,
                &oz_dst_mid,
                true,
                3,
                Some(&bdepth),
                true,
                8,
            )
            .unwrap();
            let mut a_pchip = StreamingOceanVerticalAccumulator::new(
                OceanStreamMode::Depth {
                    method: OceanDepthMethod::Pchip,
                    extrapolate: OceanExtrapolateMode::Nan,
                },
                ncol,
                oz_nlev,
                &oz_dst_mid,
                true,
                3,
                Some(&bdepth),
                true,
                8,
            )
            .unwrap();
            let mut a_iso = StreamingOceanVerticalAccumulator::new(
                OceanStreamMode::Isopycnal {
                    eos: OceanEos::Teos10,
                    p_ref: 0.0,
                    inversion_mode: IsopycnalInversionMode::MonotoneEnvelope,
                    extrapolate: OceanExtrapolateMode::Nan,
                },
                ncol,
                oz_nlev,
                &tgt_sig,
                true,
                3,
                Some(&bdepth),
                true,
                8,
            )
            .unwrap();
            for (ks, ke) in chunk_ranges_top_down(oz_nlev, cl) {
                let vc = slice_chunk(&oz_vals, n_outer, oz_nlev, n_inner, ks, ke);
                let tc_o = slice_chunk(&oz_temp, n_outer, oz_nlev, n_inner, ks, ke);
                let sc_o = slice_chunk(&oz_sal, n_outer, oz_nlev, n_inner, ks, ke);
                a_oc.update_chunk::<f64, f64>(
                    ks,
                    ke,
                    &vc,
                    &oz_half[ks..=ke],
                    true,
                    None,
                    None,
                    n_outer,
                    n_inner,
                )
                .unwrap();
                a_lin
                    .update_chunk::<f64, f64>(
                        ks,
                        ke,
                        &vc,
                        &oz_mid[ks..ke],
                        true,
                        None,
                        None,
                        n_outer,
                        n_inner,
                    )
                    .unwrap();
                a_pchip
                    .update_chunk::<f64, f64>(
                        ks,
                        ke,
                        &vc,
                        &oz_mid[ks..ke],
                        true,
                        None,
                        None,
                        n_outer,
                        n_inner,
                    )
                    .unwrap();
                a_iso
                    .update_chunk::<f64, f64>(
                        ks,
                        ke,
                        &vc,
                        &oz_mid[ks..ke],
                        true,
                        Some(&tc_o),
                        Some(&sc_o),
                        n_outer,
                        n_inner,
                    )
                    .unwrap();
            }
            assert_close_slice(
                &a_oc.finalize().unwrap(),
                &ref_oc,
                1e-12,
                1e-12,
                "ocean_cons",
            );
            assert_close_slice(
                &a_lin.finalize().unwrap(),
                &ref_od_lin,
                1e-12,
                1e-12,
                "ocean_lin",
            );
            assert_close_slice(
                &a_pchip.finalize().unwrap(),
                &ref_od_pchip,
                1e-11,
                1e-11,
                "ocean_pchip",
            );
            assert_close_slice(
                &a_iso.finalize().unwrap(),
                &ref_iso,
                1e-12,
                1e-12,
                "ocean_iso",
            );
        }
    }
}

#[test]
fn test_vertical_interp_edge_cases_and_f32_typed() {
    let (ak, bk) = build_l20_hybrid();
    let nlev = ak.len() - 1;
    let tc = ThermodynamicConstants::default();
    let ncol = 4096usize;
    let (n_outer, n_inner) = (1usize, ncol);
    let (ps, orog, t, q, u, v) = synthetic_profiles(n_outer, nlev, n_inner, &ak, &bk);
    let t_flat = strided_to_flat(&t, n_outer, nlev, n_inner);
    let q_flat = strided_to_flat(&q, n_outer, nlev, n_inner);
    let u_flat = strided_to_flat(&u, n_outer, nlev, n_inner);
    let v_flat = strided_to_flat(&v, n_outer, nlev, n_inner);

    // Unsorted 1D targets with duplicates, below-surface OOB (> ps), and above-top OOB (< pf[0])
    let tgt_edge = vec![
        85_000.0, 200.0, 50_000.0, 105_000.0, 50_000.0, 10.0, 30_000.0, 105_000.0,
    ];
    let n_p = tgt_edge.len();
    let (ref_ppq, ref_ppt, ref_u, ref_v, ref_geop) = build_pp_reference(
        &ak,
        &bk,
        &ps,
        &orog,
        (&t_flat, &q_flat, &u_flat, &v_flat),
        &tgt_edge,
        tc,
    );

    for &cl in &[1usize, 7, nlev] {
        let mut a_q = StreamingVerticalInterpAccumulator::new_hybrid(
            VerticalStreamInterpMode::Ppq,
            &ak,
            &bk,
            &ps,
            None,
            &tgt_edge,
            true,
            n_p,
            tc,
            8,
        )
        .unwrap();
        let mut a_t = StreamingVerticalInterpAccumulator::new_hybrid(
            VerticalStreamInterpMode::Ppt { extrapolate: true },
            &ak,
            &bk,
            &ps,
            None,
            &tgt_edge,
            true,
            n_p,
            tc,
            8,
        )
        .unwrap();
        let mut a_uv = StreamingVerticalInterpAccumulator::new_hybrid(
            VerticalStreamInterpMode::Ppuv,
            &ak,
            &bk,
            &ps,
            None,
            &tgt_edge,
            true,
            n_p,
            tc,
            8,
        )
        .unwrap();
        let mut a_z = StreamingVerticalInterpAccumulator::new_hybrid(
            VerticalStreamInterpMode::Ppgeop { extrapolate: true },
            &ak,
            &bk,
            &ps,
            Some(&orog),
            &tgt_edge,
            true,
            n_p,
            tc,
            8,
        )
        .unwrap();

        for (ks, ke) in chunk_ranges_bottom_up(nlev, cl) {
            let qc = slice_chunk(&q, n_outer, nlev, n_inner, ks, ke);
            let tc_b = slice_chunk(&t, n_outer, nlev, n_inner, ks, ke);
            let uc = slice_chunk(&u, n_outer, nlev, n_inner, ks, ke);
            let vc = slice_chunk(&v, n_outer, nlev, n_inner, ks, ke);
            a_q.update_chunk::<f64>(ks, ke, &qc, None, n_outer, n_inner)
                .unwrap();
            a_t.update_chunk::<f64>(ks, ke, &tc_b, None, n_outer, n_inner)
                .unwrap();
            a_uv.update_chunk::<f64>(ks, ke, &uc, Some(&vc), n_outer, n_inner)
                .unwrap();
            a_z.update_chunk::<f64>(ks, ke, &tc_b, None, n_outer, n_inner)
                .unwrap();
        }
        assert_close_slice(
            &a_q.finalize().unwrap().0,
            &ref_ppq,
            1e-12,
            1e-12,
            "edge ppq",
        );
        assert_close_slice(
            &a_t.finalize().unwrap().0,
            &ref_ppt,
            1e-12,
            1e-10,
            "edge ppt",
        );
        let (gu, gv) = a_uv.finalize().unwrap();
        assert_close_slice(&gu, &ref_u, 1e-12, 1e-12, "edge ppuv_u");
        assert_close_slice(&gv.unwrap(), &ref_v, 1e-12, 1e-12, "edge ppuv_v");
        assert_close_slice(
            &a_z.finalize().unwrap().0,
            &ref_geop,
            1e-12,
            1e-6,
            "edge ppgeop",
        );
    }

    // Verify 2D per-column target_pressures (duplicates + OOB) and extrapolate=false chunk invariance
    let tgt_2d: Vec<f64> = (0..ncol)
        .flat_map(|j| {
            let off = ((j % 7) as f64) * 500.0;
            [
                25_000.0 + off,
                50_000.0 + off,
                50_000.0 + off,
                105_000.0,
                15.0,
            ]
        })
        .collect();
    let mut noextrap_t_cl1: Option<Vec<f64>> = None;
    let mut noextrap_z_cl1: Option<Vec<f64>> = None;
    for &cl in &[1usize, 7, nlev] {
        let mut a_t = StreamingVerticalInterpAccumulator::new_hybrid(
            VerticalStreamInterpMode::Ppt { extrapolate: false },
            &ak,
            &bk,
            &ps,
            None,
            &tgt_2d,
            false,
            5,
            tc,
            8,
        )
        .unwrap();
        let mut a_z = StreamingVerticalInterpAccumulator::new_hybrid(
            VerticalStreamInterpMode::Ppgeop { extrapolate: false },
            &ak,
            &bk,
            &ps,
            Some(&orog),
            &tgt_2d,
            false,
            5,
            tc,
            8,
        )
        .unwrap();
        for (ks, ke) in chunk_ranges_bottom_up(nlev, cl) {
            let tc_b = slice_chunk(&t, n_outer, nlev, n_inner, ks, ke);
            a_t.update_chunk::<f64>(ks, ke, &tc_b, None, n_outer, n_inner)
                .unwrap();
            a_z.update_chunk::<f64>(ks, ke, &tc_b, None, n_outer, n_inner)
                .unwrap();
        }
        let gt = a_t.finalize().unwrap().0;
        let gz = a_z.finalize().unwrap().0;
        if let Some(ref b) = noextrap_t_cl1 {
            assert_close_slice(&gt, b, 1e-14, 1e-12, "2d noextrap ppt");
        } else {
            noextrap_t_cl1 = Some(gt);
        }
        if let Some(ref b) = noextrap_z_cl1 {
            assert_close_slice(&gz, b, 1e-14, 1e-8, "2d noextrap ppgeop");
        } else {
            noextrap_z_cl1 = Some(gz);
        }
    }

    // Native f32 (input_itemsize=4) + finalize_typed_with_consume vs finalize_with_consume
    let t32: Vec<f32> = t.iter().map(|&x| x as f32).collect();
    let q32: Vec<f32> = q.iter().map(|&x| x as f32).collect();
    let u32: Vec<f32> = u.iter().map(|&x| x as f32).collect();
    let v32: Vec<f32> = v.iter().map(|&x| x as f32).collect();

    let a_q64_mem = StreamingVerticalInterpAccumulator::new_hybrid(
        VerticalStreamInterpMode::Ppq,
        &ak,
        &bk,
        &ps,
        None,
        &tgt_edge,
        true,
        n_p,
        tc,
        8,
    )
    .unwrap()
    .estimate_memory_bytes(7)
    .unwrap();
    let mut a_q32 = StreamingVerticalInterpAccumulator::new_hybrid(
        VerticalStreamInterpMode::Ppq,
        &ak,
        &bk,
        &ps,
        None,
        &tgt_edge,
        true,
        n_p,
        tc,
        4,
    )
    .unwrap();
    let a_q32_mem = a_q32.estimate_memory_bytes(7).unwrap();
    assert_eq!(a_q32_mem.state_bytes, a_q64_mem.state_bytes);
    assert!(a_q32_mem.per_level_input_bytes < a_q64_mem.per_level_input_bytes);

    let mut a_t32 = StreamingVerticalInterpAccumulator::new_hybrid(
        VerticalStreamInterpMode::Ppt { extrapolate: true },
        &ak,
        &bk,
        &ps,
        None,
        &tgt_edge,
        true,
        n_p,
        tc,
        4,
    )
    .unwrap();
    let mut a_uv32 = StreamingVerticalInterpAccumulator::new_hybrid(
        VerticalStreamInterpMode::Ppuv,
        &ak,
        &bk,
        &ps,
        None,
        &tgt_edge,
        true,
        n_p,
        tc,
        4,
    )
    .unwrap();
    let mut a_z32 = StreamingVerticalInterpAccumulator::new_hybrid(
        VerticalStreamInterpMode::Ppgeop { extrapolate: true },
        &ak,
        &bk,
        &ps,
        Some(&orog),
        &tgt_edge,
        true,
        n_p,
        tc,
        4,
    )
    .unwrap();

    for (ks, ke) in chunk_ranges_bottom_up(nlev, 7) {
        let qc = slice_chunk(&q32, n_outer, nlev, n_inner, ks, ke);
        let tc_b = slice_chunk(&t32, n_outer, nlev, n_inner, ks, ke);
        let uc = slice_chunk(&u32, n_outer, nlev, n_inner, ks, ke);
        let vc = slice_chunk(&v32, n_outer, nlev, n_inner, ks, ke);
        a_q32
            .update_chunk::<f32>(ks, ke, &qc, None, n_outer, n_inner)
            .unwrap();
        a_t32
            .update_chunk::<f32>(ks, ke, &tc_b, None, n_outer, n_inner)
            .unwrap();
        a_uv32
            .update_chunk::<f32>(ks, ke, &uc, Some(&vc), n_outer, n_inner)
            .unwrap();
        a_z32
            .update_chunk::<f32>(ks, ke, &tc_b, None, n_outer, n_inner)
            .unwrap();
    }

    let (q_typed, q_none) = a_q32.finalize_typed_with_consume(false).unwrap();
    assert!(q_none.is_none());
    let q_f32_vec = match q_typed {
        InterpOutBuf::F32(v) => v,
        InterpOutBuf::F64(_) => panic!("expected InterpOutBuf::F32 for input_itemsize=4"),
    };
    let (q_f64_non_consume, q_nc_none) = a_q32.finalize_with_consume(false).unwrap();
    assert!(q_nc_none.is_none());
    let (q_f64_consume, q_c_none) = a_q32.finalize_with_consume(true).unwrap();
    assert!(q_c_none.is_none());
    assert_eq!(
        q_f64_non_consume.len(),
        q_f64_consume.len(),
        "ppq f32 finalize_with_consume len"
    );
    for (a, b) in q_f64_non_consume.iter().zip(q_f64_consume.iter()) {
        assert_eq!(
            a.to_bits(),
            b.to_bits(),
            "ppq f32 finalize_with_consume(false) vs (true) must be bit-identical"
        );
    }
    let q_f32_as_f64: Vec<f64> = q_f32_vec.iter().map(|&x| x as f64).collect();
    let q_f64_rounded: Vec<f64> = q_f64_consume.iter().map(|&x| x as f32 as f64).collect();
    assert_close_slice(&q_f64_rounded, &q_f32_as_f64, 0.0, 0.0, "ppq f32 downcast");
    assert_close_slice(&q_f64_consume, &ref_ppq, 1e-5, 1e-6, "ppq f32 vs f64 ref");

    let (t_typed, _) = a_t32.finalize_typed_with_consume(true).unwrap();
    let t_f32_as_f64: Vec<f64> = match t_typed {
        InterpOutBuf::F32(v) => v.into_iter().map(|x| x as f64).collect(),
        InterpOutBuf::F64(_) => panic!("expected F32"),
    };
    assert_close_slice(&t_f32_as_f64, &ref_ppt, 1e-5, 1e-3, "ppt f32 vs f64 ref");

    let (u_typed, v_typed_opt) = a_uv32.finalize_typed_with_consume(true).unwrap();
    let u_f32_as_f64: Vec<f64> = match u_typed {
        InterpOutBuf::F32(v) => v.into_iter().map(|x| x as f64).collect(),
        InterpOutBuf::F64(_) => panic!("expected F32 u"),
    };
    let v_f32_as_f64: Vec<f64> = match v_typed_opt.unwrap() {
        InterpOutBuf::F32(v) => v.into_iter().map(|x| x as f64).collect(),
        InterpOutBuf::F64(_) => panic!("expected F32 v"),
    };
    assert_close_slice(&u_f32_as_f64, &ref_u, 1e-5, 1e-4, "ppuv_u f32 vs f64 ref");
    assert_close_slice(&v_f32_as_f64, &ref_v, 1e-5, 1e-4, "ppuv_v f32 vs f64 ref");

    let (z_typed, _) = a_z32.finalize_typed_with_consume(true).unwrap();
    let z_f32_as_f64: Vec<f64> = match z_typed {
        InterpOutBuf::F32(v) => v.into_iter().map(|x| x as f64).collect(),
        InterpOutBuf::F64(_) => panic!("expected F32 geop"),
    };
    assert_close_slice(
        &z_f32_as_f64,
        &ref_geop,
        1e-5,
        1e-1,
        "ppgeop f32 vs f64 ref",
    );
}

#[test]
fn test_multitile_strided_weather_parity() {
    let (ak, bk) = build_l20_hybrid();
    let nlev = ak.len() - 1;
    let tc = ThermodynamicConstants::default();
    let ncol = 4096usize;
    let storm_u = vec![2.0_f64; ncol];
    let storm_v = vec![1.0_f64; ncol];
    let u10 = vec![8.0_f64; ncol];
    let v10 = vec![2.0_f64; ncol];

    for &(n_outer, n_inner) in &[(ncol, 1usize), (1usize, ncol)] {
        let (ps, orog, t, q, u, v) = synthetic_profiles(n_outer, nlev, n_inner, &ak, &bk);
        let zs: Vec<f64> = orog.iter().map(|&g| g / tc.g).collect();
        let mut cc = vec![0.05_f64; ncol * nlev];
        for o in 0..n_outer {
            for ci in 0..n_inner {
                let j = o * n_inner + ci;
                let k_hit = nlev - 2 - (j % 4);
                let idx = if n_inner == 1 {
                    j * nlev + k_hit
                } else {
                    (o * nlev + k_hit) * n_inner + ci
                };
                cc[idx] = 0.9;
            }
        }

        let ref_fz = diagnose_freezing_level_hybrid(
            StridedLayout::Full3D(&t),
            Some(StridedLayout::Full3D(&q)),
            &ak,
            &bk,
            SurfaceLayout::Full2D(&ps),
            Some(SurfaceLayout::Full2D(&zs)),
            n_outer,
            nlev,
            n_inner,
            273.15,
            FreezingCrossingMode::Lowest,
            SubfreezingMode::Surface,
        )
        .unwrap();
        let ref_cb = diagnose_cloud_base_hybrid(
            StridedLayout::Full3D(&cc),
            &ak,
            &bk,
            SurfaceLayout::Full2D(&ps),
            Some(StridedLayout::Full3D(&t)),
            Some(StridedLayout::Full3D(&q)),
            Some(SurfaceLayout::Full2D(&zs)),
            n_outer,
            nlev,
            n_inner,
            0.5,
            0.5,
            false,
            false,
        )
        .unwrap();
        let u_flat = strided_to_flat(&u, n_outer, nlev, n_inner);
        let v_flat = strided_to_flat(&v, n_outer, nlev, n_inner);
        let t_flat = strided_to_flat(&t, n_outer, nlev, n_inner);
        let q_flat = strided_to_flat(&q, n_outer, nlev, n_inner);
        let ref_srh = diagnose_srh_hybrid(
            &u_flat,
            &v_flat,
            &t_flat,
            Some(&q_flat),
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
        )
        .unwrap();

        let p_full_ref = compute_hybrid_p_full(&ak, &bk, &ps);
        let (u850_ref, v850_ref, u950_ref, v950_ref) =
            extract_gust_850_950_ref(&ak, &bk, &ps, &u_flat, &v_flat);
        let ref_gust = diagnose_wind_gust_with_options(
            &u10,
            Some(&v10),
            None,
            None,
            None,
            None,
            None,
            Some(&u850_ref),
            Some(&v850_ref),
            Some(&u950_ref),
            Some(&v950_ref),
            None,
            7.71,
            0.6,
            1000.0,
            0.03,
            0.0,
            0.0,
            None,
            0.4,
        )
        .unwrap();
        let ref_ptype: Vec<f64> = diagnose_precipitation_type_hybrid(
            StridedLayout::Full3D(&t_flat),
            None,
            &ak,
            &bk,
            SurfaceLayout::Full2D(&ps),
            None,
            None,
            ncol,
            nlev,
            1,
            false,
            0.0,
        )
        .unwrap()
        .into_iter()
        .map(|code| code as f64)
        .collect();
        let cape_cfg = CapeConfig {
            cape_type: 1,
            ..CapeConfig::default()
        };
        let ref_cape = fpcincape(
            &t_flat,
            &q_flat,
            &p_full_ref,
            ncol,
            nlev,
            false,
            nlev as i32,
            &cape_cfg,
        )
        .unwrap();
        let mut trop_cfg = TropopauseConfig::default();
        trop_cfg
            .apply_legacy_overrides(Some(5_000.0), Some(50_000.0), Some(0.002))
            .unwrap();
        let ref_trop = diagnose_tropopause_hybrid_with_config(
            &t_flat,
            None,
            ncol,
            nlev,
            &ak,
            &bk,
            &ps,
            Some(&orog),
            2,
            None,
            &trop_cfg,
        )
        .unwrap();

        // Run nlev (monolithic single-chunk) first, then K=7 and K=1
        for &cl in &[nlev, 7usize, 1usize] {
            let mut fz = StreamingFreezingLevelAccumulator::new_hybrid(
                &ak,
                &bk,
                &ps,
                Some(&zs),
                273.15,
                FreezingCrossingMode::Lowest,
                SubfreezingMode::Surface,
                tc,
                8,
            )
            .unwrap();
            let mut cb = StreamingCloudBaseAccumulator::new_hybrid(
                &ak,
                &bk,
                &ps,
                Some(&zs),
                0.5,
                0.5,
                tc,
                8,
            )
            .unwrap();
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
            let mut gust =
                StreamingWindGustAccumulator::new_hybrid(&ak, &bk, &ps, &u10, &v10, 0.6, 8)
                    .unwrap();
            let mut ptype =
                StreamingPrecipitationTypeAccumulator::new_hybrid(&ak, &bk, &ps, 0.0, tc, 8)
                    .unwrap();
            let mut cape = StreamingCapeCinAccumulator::new_hybrid(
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
            let mut trop = StreamingTropopauseAccumulator::new_hybrid_with_options(
                &ak,
                &bk,
                &ps,
                TropopauseOptions {
                    mode: 2,
                    config: Some(trop_cfg),
                    orography_geopotential: Some(&orog),
                    constants: Some(&tc),
                },
                8,
            )
            .unwrap();

            let mut fz_done = false;
            let mut cb_done = false;
            let mut srh_done = false;
            let mut gust_done = false;
            let mut ptype_done = false;
            let mut cape_done = false;
            let mut trop_done = false;

            for (ks, ke) in chunk_ranges_bottom_up(nlev, cl) {
                let tc_b = slice_chunk(&t, n_outer, nlev, n_inner, ks, ke);
                let qc_b = slice_chunk(&q, n_outer, nlev, n_inner, ks, ke);
                let uc_b = slice_chunk(&u, n_outer, nlev, n_inner, ks, ke);
                let vc_b = slice_chunk(&v, n_outer, nlev, n_inner, ks, ke);
                let cc_b = slice_chunk(&cc, n_outer, nlev, n_inner, ks, ke);

                if !fz_done {
                    fz_done = fz
                        .update_chunk(ks, ke, &tc_b, Some(&qc_b), n_outer, n_inner)
                        .unwrap();
                }
                if !cb_done {
                    cb_done = cb
                        .update_chunk(ks, ke, &cc_b, &tc_b, Some(&qc_b), n_outer, n_inner)
                        .unwrap();
                }
                if !srh_done {
                    srh_done = srh
                        .update_chunk(ks, ke, &uc_b, &vc_b, &tc_b, Some(&qc_b), n_outer, n_inner)
                        .unwrap();
                }
                if !gust_done {
                    gust_done = gust
                        .update_chunk(ks, ke, &uc_b, &vc_b, n_outer, n_inner)
                        .unwrap();
                }
                if !ptype_done {
                    ptype_done = ptype
                        .update_chunk(ks, ke, &tc_b, None, n_outer, n_inner)
                        .unwrap();
                }
                if !cape_done {
                    cape_done = cape
                        .update_chunk(ks, ke, &tc_b, &qc_b, n_outer, n_inner)
                        .unwrap();
                }
                if !trop_done {
                    trop_done = trop.update_chunk(ks, ke, &tc_b, n_outer, n_inner).unwrap();
                }
            }

            let ctx = format!("({n_outer},{n_inner}) cl={cl}");
            let got_fz = fz.finalize().unwrap();
            assert_close_slice(
                &got_fz.height,
                &ref_fz.height,
                1e-12,
                1e-6,
                &format!("fz_h {ctx}"),
            );
            assert_close_slice(
                &got_fz.height_above_orography,
                &ref_fz.height_above_orography,
                1e-12,
                1e-6,
                &format!("fz_h_agl {ctx}"),
            );
            assert_close_slice(
                &got_fz.pressure,
                &ref_fz.pressure,
                1e-12,
                1e-4,
                &format!("fz_p {ctx}"),
            );

            let got_cb = cb.finalize().unwrap();
            assert_close_slice(
                &got_cb.cloud_base,
                &ref_cb.cloud_base,
                1e-12,
                1e-6,
                &format!("cb {ctx}"),
            );
            assert_close_slice(
                &got_cb.ceiling,
                &ref_cb.ceiling,
                1e-12,
                1e-6,
                &format!("cb_ceil {ctx}"),
            );
            assert_close_slice(
                &got_cb.cloud_base_above_orography,
                &ref_cb.cloud_base_above_orography,
                1e-12,
                1e-6,
                &format!("cb_agl {ctx}"),
            );
            assert_close_slice(
                &got_cb.ceiling_above_orography,
                &ref_cb.ceiling_above_orography,
                1e-12,
                1e-6,
                &format!("cb_ceil_agl {ctx}"),
            );
            assert_close_slice(
                got_cb.cloud_base_pressure.as_ref().unwrap(),
                ref_cb.cloud_base_pressure.as_ref().unwrap(),
                1e-12,
                1e-4,
                &format!("cb_p {ctx}"),
            );
            assert_close_slice(
                got_cb.ceiling_pressure.as_ref().unwrap(),
                ref_cb.ceiling_pressure.as_ref().unwrap(),
                1e-12,
                1e-4,
                &format!("cb_ceil_p {ctx}"),
            );

            let got_srh = srh.finalize().unwrap();
            assert_close_slice(
                &got_srh.srh,
                &ref_srh.srh,
                1e-12,
                1e-6,
                &format!("srh {ctx}"),
            );
            assert_close_slice(
                &got_srh.storm_u,
                &ref_srh.storm_u,
                1e-12,
                1e-12,
                &format!("srh_u {ctx}"),
            );
            assert_close_slice(
                &got_srh.storm_v,
                &ref_srh.storm_v,
                1e-12,
                1e-12,
                &format!("srh_v {ctx}"),
            );

            let g_gust = gust.finalize().unwrap();
            let g_ptype = ptype.finalize().unwrap();
            let g_cape = cape.finalize().unwrap();
            let g_trop = trop.finalize().unwrap();
            assert_close_slice(
                &g_gust,
                &ref_gust,
                1e-12,
                1e-12,
                &format!("gust vs mono {ctx}"),
            );
            assert_close_slice(
                &g_ptype,
                &ref_ptype,
                1e-12,
                1e-12,
                &format!("ptype vs mono {ctx}"),
            );
            assert_close_slice(
                &g_cape.cape,
                &ref_cape.cape,
                1e-10,
                1e-8,
                &format!("cape vs mono {ctx}"),
            );
            assert_close_slice(
                &g_cape.cin,
                &ref_cape.cin,
                1e-10,
                1e-8,
                &format!("cin vs mono {ctx}"),
            );
            assert_eq!(g_cape.lcl_level, ref_cape.lcl_level, "lcl_lvl {ctx}");
            assert_eq!(g_cape.lfc_level, ref_cape.lfc_level, "lfc_lvl {ctx}");
            assert_eq!(g_cape.el_level, ref_cape.el_level, "el_lvl {ctx}");
            assert_close_slice(
                &g_cape.lcl_pressure,
                &ref_cape.lcl_pressure,
                1e-10,
                1e-6,
                &format!("lcl_p {ctx}"),
            );
            assert_close_slice(
                &g_cape.lfc_pressure,
                &ref_cape.lfc_pressure,
                1e-10,
                1e-6,
                &format!("lfc_p {ctx}"),
            );
            assert_close_slice(
                &g_cape.el_pressure,
                &ref_cape.el_pressure,
                1e-10,
                1e-6,
                &format!("el_p {ctx}"),
            );
            assert_close_slice(
                &g_cape.tcvs,
                &ref_cape.tcvs,
                1e-10,
                1e-8,
                &format!("tcvs {ctx}"),
            );
            assert_close_slice(
                &g_cape.mlcape,
                &ref_cape.mlcape,
                1e-10,
                1e-8,
                &format!("mlcape {ctx}"),
            );
            assert_eq!(g_trop.level_index, ref_trop.level_index, "trop_lvl {ctx}");
            assert_close_slice(
                &g_trop.pressure,
                &ref_trop.pressure,
                1e-12,
                1e-9,
                &format!("trop p vs mono {ctx}"),
            );
            assert_close_slice(
                &g_trop.temperature,
                &ref_trop.temperature,
                1e-12,
                1e-9,
                &format!("trop t vs mono {ctx}"),
            );
            assert_close_slice(
                g_trop
                    .geopotential
                    .as_ref()
                    .expect("streaming trop geopotential"),
                ref_trop
                    .geopotential
                    .as_ref()
                    .expect("ref trop geopotential"),
                1e-11,
                1e-7,
                &format!("trop geopot vs mono {ctx}"),
            );
        }
    }
}

#[test]
fn test_streaming_weather_canonical_edge_regimes_vs_monolithic() {
    let nlev = 31usize;
    let ncol = 3usize;
    let tc = ThermodynamicConstants::default();
    let ak: Vec<f64> = (0..=nlev)
        .map(|k| {
            if k <= 10 {
                100.0 + ((k as f64) / 10.0) * 18_000.0
            } else {
                let s = ((k - 10) as f64) / ((nlev - 10) as f64);
                18_100.0 * (1.0 - s)
            }
        })
        .collect();
    let mut bk: Vec<f64> = (0..=nlev)
        .map(|k| {
            if k <= 10 {
                0.0
            } else {
                ((k - 10) as f64) / ((nlev - 10) as f64)
            }
        })
        .collect();
    bk[0] = 0.0;
    bk[nlev] = 1.0;
    let ps = vec![101_000.0, 99_500.0, 100_200.0];

    // Col 0: dry q=0 warm/cold profile; Col 1: strong stratospheric -g/Rd inversion trap at k=21; Col 2: moist column
    let mut t = vec![0.0_f64; ncol * nlev];
    let mut q = vec![0.0_f64; ncol * nlev];
    let mut u = vec![0.0_f64; ncol * nlev];
    let mut v = vec![0.0_f64; ncol * nlev];
    for j in 0..ncol {
        for k in 0..nlev {
            let p_mid = 0.5 * (ak[k] + bk[k] * ps[j] + ak[k + 1] + bk[k + 1] * ps[j]);
            let sig = p_mid / ps[j];
            let mut tk = if sig > 0.25 {
                215.0 + 75.0 * (sig - 0.25)
            } else {
                215.0 + 15.0 * (0.25 - sig)
            };
            if j == 1 && k == 21 {
                tk -= 6.5; // Sharp inversion trap near ~300-400 hPa
            }
            t[j * nlev + k] = tk;
            q[j * nlev + k] = if j == 0 { 0.0 } else { 0.014 * sig.powi(3) };
            // Zero scalar shear in col 0, strong 850-950 hPa shear in col 1..2
            if j == 0 {
                u[j * nlev + k] = 6.0;
                v[j * nlev + k] = -3.0;
            } else {
                u[j * nlev + k] = 4.0 + 20.0 * (1.0 - sig);
                v[j * nlev + k] = -2.0 + 12.0 * (1.0 - sig);
            }
        }
    }
    let u10 = [5.0, 9.0, 11.0];
    let v10 = [-1.0, 2.0, -3.0];

    let ref_ptype_wb: Vec<f64> = diagnose_precipitation_type_hybrid(
        StridedLayout::Full3D(&t),
        Some(StridedLayout::Full3D(&q)),
        &ak,
        &bk,
        SurfaceLayout::Full2D(&ps),
        None,
        None,
        ncol,
        nlev,
        1,
        true,
        0.0,
    )
    .unwrap()
    .into_iter()
    .map(|c| {
        assert!((0..=12).contains(&c), "invalid ptype code {c}");
        c as f64
    })
    .collect();

    let mut trop_cfg = TropopauseConfig::default();
    trop_cfg
        .apply_legacy_overrides(Some(5_000.0), Some(50_000.0), Some(0.002))
        .unwrap();
    let ref_trop = diagnose_tropopause_hybrid_with_config(
        &t, None, ncol, nlev, &ak, &bk, &ps, None, 2, None, &trop_cfg,
    )
    .unwrap();

    let (u850, v850, u950, v950) = extract_gust_850_950_ref(&ak, &bk, &ps, &u, &v);
    let ref_gust = diagnose_wind_gust_with_options(
        &u10,
        Some(&v10),
        None,
        None,
        None,
        None,
        None,
        Some(&u850),
        Some(&v850),
        Some(&u950),
        Some(&v950),
        None,
        7.71,
        0.3,
        1000.0,
        0.03,
        0.0,
        0.0,
        None,
        0.4,
    )
    .unwrap();

    for &cl in &[1usize, 4, nlev] {
        let mut ptype = StreamingPrecipitationTypeAccumulator::new_hybrid_with_options(
            &ak,
            &bk,
            &ps,
            PtypeOptions {
                top_pressure_pa: 0.0,
                use_wet_bulb: true,
                constants: Some(&tc),
                ..Default::default()
            },
            8,
        )
        .unwrap();
        let mut trop =
            StreamingTropopauseAccumulator::new_hybrid(&ak, &bk, &ps, 5_000.0, 50_000.0, tc, 8)
                .unwrap();
        let mut gust =
            StreamingWindGustAccumulator::new_hybrid(&ak, &bk, &ps, &u10, &v10, 0.3, 8).unwrap();

        let mut pt_done = false;
        let mut tr_done = false;
        let mut gu_done = false;
        for (ks, ke) in chunk_ranges_bottom_up(nlev, cl) {
            let tb = slice_chunk(&t, ncol, nlev, 1, ks, ke);
            let qb = slice_chunk(&q, ncol, nlev, 1, ks, ke);
            let ub = slice_chunk(&u, ncol, nlev, 1, ks, ke);
            let vb = slice_chunk(&v, ncol, nlev, 1, ks, ke);
            if !pt_done {
                pt_done = ptype
                    .update_chunk_with_humidity(ks, ke, &tb, Some(&qb), None, ncol, 1)
                    .unwrap();
            }
            if !tr_done {
                tr_done = trop.update_chunk(ks, ke, &tb, ncol, 1).unwrap();
            }
            if !gu_done {
                gu_done = gust.update_chunk(ks, ke, &ub, &vb, ncol, 1).unwrap();
            }
        }
        let gpt = ptype.finalize().unwrap();
        let gtr = trop.finalize().unwrap();
        let ggu = gust.finalize().unwrap();
        assert_close_slice(
            &gpt,
            &ref_ptype_wb,
            1e-12,
            1e-12,
            &format!("edge ptype cl={cl}"),
        );
        assert_close_slice(
            &gtr.pressure,
            &ref_trop.pressure,
            1e-12,
            1e-9,
            &format!("edge trop p cl={cl}"),
        );
        assert_close_slice(&ggu, &ref_gust, 1e-12, 1e-12, &format!("edge gust cl={cl}"));
    }
}

#[test]
fn test_budget_skipna_hydrostatic_nan_gaps_match_column_energy() {
    let assert_close_nan = |got: &[f64], ref_vals: &[f64], rtol: f64, atol: f64, label: &str| {
        assert_eq!(got.len(), ref_vals.len(), "{label}: length mismatch");
        for (i, (&g, &r)) in got.iter().zip(ref_vals.iter()).enumerate() {
            if g.is_nan() && r.is_nan() {
                continue;
            }
            let tol = atol + rtol * r.abs();
            assert!(
                (g - r).abs() <= tol,
                "{label}[{i}]: got={g}, ref={r}, diff={}",
                (g - r).abs()
            );
        }
    };

    // 6 columns covering every hydrostatic NaN-gap topology:
    // col 0: single bottom-layer T=NaN
    // col 1: multi-layer bottom T=NaN (k=4, 5)
    // col 2: multi-layer interior T=NaN spanning chunk boundary (k=2, 3)
    // col 3: top-most layer T=NaN (k=0)
    // col 4: bottom gap + interior gap (k=5 and k=2)
    // col 5: all-NaN column
    let nlev = 6usize;
    let ncol = 6usize;
    let n_outer = 2usize;
    let n_inner = 3usize;
    let ak = [0.0, 12_000.0, 28_000.0, 48_000.0, 68_000.0, 86_000.0, 0.0];
    let bk = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    let ps = [
        100_000.0, 99_500.0, 101_000.0, 98_500.0, 100_500.0, 100_000.0,
    ];
    let phis = [0.0, 1_200.0, 500.0, 2_400.0, 800.0, 300.0];
    let tc = ThermodynamicConstants::default();

    let base_t = [210.0, 228.0, 246.0, 264.0, 280.0, 294.0];
    let mut t = vec![0.0_f64; ncol * nlev];
    let q = vec![0.0_f64; ncol * nlev];
    let mut u = vec![0.0_f64; ncol * nlev];
    let mut v = vec![0.0_f64; ncol * nlev];
    for j in 0..ncol {
        for k in 0..nlev {
            let idx = j * nlev + k;
            t[idx] = base_t[k] + (j as f64) * 1.3;
            u[idx] = 4.0 + (k as f64) * 0.7 - (j as f64) * 0.5;
            v[idx] = -2.0 + (k as f64) * 0.3 + (j as f64) * 0.2;
        }
    }
    t[5] = f64::NAN;
    t[nlev + 4] = f64::NAN;
    t[nlev + 5] = f64::NAN;
    t[2 * nlev + 2] = f64::NAN;
    t[2 * nlev + 3] = f64::NAN;
    t[3 * nlev] = f64::NAN;
    t[4 * nlev + 5] = f64::NAN;
    t[4 * nlev + 2] = f64::NAN;
    for k in 0..nlev {
        t[5 * nlev + k] = f64::NAN;
    }

    // Reference 1: monolithic diagnose_column_energy_strided_with_constants (skipna=true)
    let mono_ce = diagnose_column_energy_strided_with_constants(
        &t,
        Some(&q),
        None,
        None,
        None,
        BoundSpec::PerColumn(&phis),
        ncol,
        nlev,
        1,
        VerticalCoord::<f64>::Hybrid {
            ak: &ak,
            bk: &bk,
            ps: &ps,
        },
        BoundSpec::None,
        BoundSpec::None,
        true,
        &tc,
    )
    .unwrap();

    // Reference 2: StreamingColumnIntegralAccumulator (ColumnEnergy, skipna=true)
    let mut col_acc = StreamingColumnIntegralAccumulator::new_hybrid(
        StreamingColumnIntegralMode::ColumnEnergy {
            skipna: true,
            has_q: true,
            has_ke: false,
        },
        &ak,
        &bk,
        &ps,
        Some(&phis),
        BoundSpec::None,
        BoundSpec::None,
        tc,
        8,
    )
    .unwrap();
    col_acc
        .update_energy_chunk::<f64, f64, f64>(
            0,
            nlev,
            &t,
            Some(&q),
            None,
            None,
            None,
            None,
            false,
            ncol,
            1,
        )
        .unwrap();
    let dse_stream = match col_acc.finalize().unwrap() {
        StreamingColumnIntegralOutput::ColumnEnergy(res) => res.dse,
        _ => unreachable!(),
    };
    assert_close_nan(&dse_stream, &mono_ce.dse, 1e-12, 1e-12, "stream vs mono");
    assert!(mono_ce.dse[5].is_nan());
    assert!(mono_ce.dse[..5].iter().all(|x| x.is_finite()));

    let cfg = BudgetConfig {
        skipna: true,
        enthalpy_reference_temp: Some(0.0),
        input_itemsize: 8,
        formulation: BudgetFormulation::Classic,
        ..BudgetConfig::default()
    };

    let slice_strided = |arr: &[f64], ks: usize, ke: usize, no: usize, ni: usize| -> Vec<f64> {
        let cl = ke - ks;
        let mut out = vec![0.0_f64; no * cl * ni];
        for o in 0..no {
            for lk in 0..cl {
                for i in 0..ni {
                    let j = o * ni + i;
                    out[(o * cl + lk) * ni + i] = arr[j * nlev + ks + lk];
                }
            }
        }
        out
    };

    let mut hyb_single =
        StreamingBudgetAccumulator::new_hybrid(&ak, &bk, &ps, Some(&phis), tc, cfg).unwrap();
    hyb_single
        .update_hybrid_chunk::<f64, f64>(0, nlev, &u, &v, &q, &t, None, ncol, 1)
        .unwrap();
    let ref_mom = hyb_single.finalize().unwrap();
    assert_close_nan(&ref_mom.m_h, &mono_ce.dse, 1e-11, 1e-12, "hyb single mono");
    assert_close_nan(&ref_mom.m_h, &dse_stream, 1e-11, 1e-12, "hyb single stream");

    // Hybrid chunked (chunk_levels=1 and multi-chunk=3) in 1D and strided layouts
    for &cl in &[1usize, 3] {
        for &(no, ni) in &[(ncol, 1usize), (n_outer, n_inner)] {
            let mut acc =
                StreamingBudgetAccumulator::new_hybrid(&ak, &bk, &ps, Some(&phis), tc, cfg)
                    .unwrap();
            for (ks, ke) in chunk_ranges_bottom_up(nlev, cl) {
                acc.update_hybrid_chunk::<f64, f64>(
                    ks,
                    ke,
                    &slice_strided(&u, ks, ke, no, ni),
                    &slice_strided(&v, ks, ke, no, ni),
                    &slice_strided(&q, ks, ke, no, ni),
                    &slice_strided(&t, ks, ke, no, ni),
                    None,
                    no,
                    ni,
                )
                .unwrap();
            }
            let got = acc.finalize().unwrap();
            assert_close_nan(&got.m_h, &mono_ce.dse, 1e-11, 1e-12, "hyb chunked m_h");
            assert_close_nan(
                &got.m_h_storage,
                &ref_mom.m_h_storage,
                1e-12,
                1e-12,
                "hyb chunked m_h_storage",
            );
            assert_close_nan(
                &got.f_h_u,
                &ref_mom.f_h_u,
                1e-12,
                1e-12,
                "hyb chunked f_h_u",
            );
            assert_close_nan(
                &got.f_h_v,
                &ref_mom.f_h_v,
                1e-12,
                1e-12,
                "hyb chunked f_h_v",
            );
        }
    }

    // Reversed (bottom-to-top) hybrid mode with chunk_levels=1 and 3
    let ak_rev: Vec<f64> = ak.iter().copied().rev().collect();
    let bk_rev: Vec<f64> = bk.iter().copied().rev().collect();
    let rev_cols = |arr: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0_f64; ncol * nlev];
        for j in 0..ncol {
            for k in 0..nlev {
                out[j * nlev + k] = arr[j * nlev + (nlev - 1 - k)];
            }
        }
        out
    };
    let u_rev = rev_cols(&u);
    let v_rev = rev_cols(&v);
    let q_rev = rev_cols(&q);
    let t_rev = rev_cols(&t);
    for &cl in &[1usize, 3] {
        for &(no, ni) in &[(ncol, 1usize), (n_outer, n_inner)] {
            let mut acc =
                StreamingBudgetAccumulator::new_hybrid(&ak_rev, &bk_rev, &ps, Some(&phis), tc, cfg)
                    .unwrap();
            let mut ks = 0usize;
            while ks < nlev {
                let ke = (ks + cl).min(nlev);
                acc.update_hybrid_chunk::<f64, f64>(
                    ks,
                    ke,
                    &slice_strided(&u_rev, ks, ke, no, ni),
                    &slice_strided(&v_rev, ks, ke, no, ni),
                    &slice_strided(&q_rev, ks, ke, no, ni),
                    &slice_strided(&t_rev, ks, ke, no, ni),
                    None,
                    no,
                    ni,
                )
                .unwrap();
                ks = ke;
            }
            let got = acc.finalize().unwrap();
            assert_close_nan(&got.m_h, &mono_ce.dse, 1e-11, 1e-12, "hyb rev m_h");
            assert_close_nan(
                &got.m_h_storage,
                &ref_mom.m_h_storage,
                1e-12,
                1e-12,
                "hyb rev m_h_storage",
            );
            assert_close_nan(&got.f_h_u, &ref_mom.f_h_u, 1e-12, 1e-12, "hyb rev f_h_u");
        }
    }

    // Explicit 3D half-pressure mode (both reversed=false and reversed=true, 1D & strided, cl=1 & 3)
    let mut p_half = vec![0.0_f64; ncol * (nlev + 1)];
    let mut p_half_rev = vec![0.0_f64; ncol * (nlev + 1)];
    for j in 0..ncol {
        for k in 0..=nlev {
            let pv = ak[k] + bk[k] * ps[j];
            p_half[j * (nlev + 1) + k] = pv;
            p_half_rev[j * (nlev + 1) + (nlev - k)] = pv;
        }
    }
    let slice_ph_strided = |arr: &[f64], ks: usize, ke: usize, no: usize, ni: usize| -> Vec<f64> {
        let pl = ke - ks + 1;
        let mut out = vec![0.0_f64; no * pl * ni];
        for o in 0..no {
            for lk in 0..pl {
                for i in 0..ni {
                    let j = o * ni + i;
                    out[(o * pl + lk) * ni + i] = arr[j * (nlev + 1) + ks + lk];
                }
            }
        }
        out
    };

    for &reversed in &[false, true] {
        let (us, vs, qs, ts, phs) = if !reversed {
            (&u, &v, &q, &t, &p_half)
        } else {
            (&u_rev, &v_rev, &q_rev, &t_rev, &p_half_rev)
        };
        for &cl in &[1usize, 3] {
            for &(no, ni) in &[(ncol, 1usize), (n_outer, n_inner)] {
                let mut acc = StreamingBudgetAccumulator::new_pressure(
                    ncol,
                    nlev,
                    reversed,
                    Some(&phis),
                    tc,
                    cfg,
                )
                .unwrap();
                let ranges: Vec<(usize, usize)> = if !reversed {
                    chunk_ranges_bottom_up(nlev, cl)
                } else {
                    (0..nlev)
                        .step_by(cl)
                        .map(|ks| (ks, (ks + cl).min(nlev)))
                        .collect()
                };
                for (ks, ke) in ranges {
                    acc.update_pressure_chunk::<f64, f64, f64>(
                        ks,
                        ke,
                        &slice_strided(us, ks, ke, no, ni),
                        &slice_strided(vs, ks, ke, no, ni),
                        &slice_strided(qs, ks, ke, no, ni),
                        &slice_strided(ts, ks, ke, no, ni),
                        &slice_ph_strided(phs, ks, ke, no, ni),
                        false,
                        None,
                        no,
                        ni,
                    )
                    .unwrap();
                }
                let got = acc.finalize().unwrap();
                assert_close_nan(&got.m_h, &mono_ce.dse, 1e-11, 1e-12, "pres m_h");
                assert_close_nan(
                    &got.m_h_storage,
                    &ref_mom.m_h_storage,
                    1e-12,
                    1e-12,
                    "pres m_h_storage",
                );
                assert_close_nan(&got.f_h_u, &ref_mom.f_h_u, 1e-12, 1e-12, "pres f_h_u");
            }
        }
    }
}

#[test]
fn test_budget_merge_equivalent_ref_temp_pressure_memory_and_empty_finalize() {
    let ak = [0.0, 20_000.0, 50_000.0, 80_000.0, 0.0];
    let bk = [0.0, 0.0, 0.0, 0.0, 1.0];
    let nlev = 4usize;
    let ncol = 2usize;
    let ps = [100_000.0, 97_000.0];
    let phis = [100.0, 500.0];
    let tc = ThermodynamicConstants::default();

    let u = [8.0, 6.0, 4.0, 2.0, -3.0, -1.0, 2.0, 5.0];
    let v = [1.0, 2.0, 3.0, 4.0, -2.0, -1.0, 0.5, 1.5];
    let q = [1e-4, 1e-3, 5e-3, 1e-2, 2e-4, 2e-3, 6e-3, 1.1e-2];
    let t = [220.0, 250.0, 275.0, 290.0, 218.0, 248.0, 272.0, 288.0];
    let phi = [
        120_000.0, 60_000.0, 25_000.0, 5_000.0, 118_000.0, 58_000.0, 24_000.0, 4_800.0,
    ];
    let p_half_1d = [0.0, 20_000.0, 50_000.0, 80_000.0, 100_000.0];

    let slice_cols = |arr: &[f64], ks: usize, ke: usize| -> Vec<f64> {
        let mut out = Vec::new();
        for j in 0..ncol {
            out.extend_from_slice(&arr[j * nlev + ks..j * nlev + ke]);
        }
        out
    };

    // 1. merge() treats enthalpy_reference_temp None, Some(0.0), and Some(-0.0) as equivalent
    let cfg_none = BudgetConfig {
        enthalpy_reference_temp: None,
        input_itemsize: 8,
        ..BudgetConfig::default()
    };
    let cfg_zero = BudgetConfig {
        enthalpy_reference_temp: Some(0.0),
        input_itemsize: 8,
        ..BudgetConfig::default()
    };
    let cfg_neg_zero = BudgetConfig {
        enthalpy_reference_temp: Some(-0.0),
        input_itemsize: 4,
        ..BudgetConfig::default()
    };
    let cfg_shifted = BudgetConfig {
        enthalpy_reference_temp: Some(273.15),
        input_itemsize: 8,
        ..BudgetConfig::default()
    };

    let mut unsplit =
        StreamingBudgetAccumulator::new_pressure(ncol, nlev, false, Some(&phis), tc, cfg_none)
            .unwrap();
    unsplit
        .update_pressure_chunk::<f64, f64, f64>(
            0,
            nlev,
            &u,
            &v,
            &q,
            &t,
            &p_half_1d,
            true,
            Some(&phi),
            ncol,
            1,
        )
        .unwrap();
    let ref_m = unsplit.finalize().unwrap();

    let mut p_lo =
        StreamingBudgetAccumulator::new_pressure(ncol, nlev, false, Some(&phis), tc, cfg_none)
            .unwrap();
    p_lo.update_pressure_chunk::<f64, f64, f64>(
        0,
        2,
        &slice_cols(&u, 0, 2),
        &slice_cols(&v, 0, 2),
        &slice_cols(&q, 0, 2),
        &slice_cols(&t, 0, 2),
        &p_half_1d[0..=2],
        true,
        Some(&slice_cols(&phi, 0, 2)),
        ncol,
        1,
    )
    .unwrap();
    let mut p_hi =
        StreamingBudgetAccumulator::new_pressure(ncol, nlev, false, Some(&phis), tc, cfg_zero)
            .unwrap();
    p_hi.update_pressure_chunk::<f64, f64, f64>(
        2,
        4,
        &slice_cols(&u, 2, 4),
        &slice_cols(&v, 2, 4),
        &slice_cols(&q, 2, 4),
        &slice_cols(&t, 2, 4),
        &p_half_1d[2..=4],
        true,
        Some(&slice_cols(&phi, 2, 4)),
        ncol,
        1,
    )
    .unwrap();
    p_lo.merge(&p_hi).unwrap();
    let merged_m = p_lo.finalize().unwrap();
    assert_close_slice(&merged_m.m_dry, &ref_m.m_dry, 1e-12, 1e-12, "merge m_dry");
    assert_close_slice(&merged_m.m_h, &ref_m.m_h, 1e-12, 1e-12, "merge m_h");
    assert_close_slice(
        &merged_m.m_h_storage,
        &ref_m.m_h_storage,
        1e-12,
        1e-12,
        "merge m_h_storage",
    );
    assert_close_slice(&merged_m.f_h_u, &ref_m.f_h_u, 1e-12, 1e-12, "merge f_h_u");

    // Some(-0.0) also merges cleanly; genuinely different 273.15 still rejected
    let empty_neg_zero =
        StreamingBudgetAccumulator::new_pressure(ncol, nlev, false, Some(&phis), tc, cfg_neg_zero)
            .unwrap();
    p_lo.merge(&empty_neg_zero).unwrap();
    let shifted =
        StreamingBudgetAccumulator::new_pressure(ncol, nlev, false, Some(&phis), tc, cfg_shifted)
            .unwrap();
    assert!(p_lo.merge(&shifted).is_err());

    // Adopting a hydrostatic skipna=true bottom chunk with pending HydroGapState into empty accumulator
    let cfg_skip_none = BudgetConfig {
        skipna: true,
        enthalpy_reference_temp: None,
        input_itemsize: 8,
        ..BudgetConfig::default()
    };
    let cfg_skip_zero = BudgetConfig {
        enthalpy_reference_temp: Some(0.0),
        ..cfg_skip_none
    };
    let mut t_gap = t;
    t_gap[3] = f64::NAN;
    let mut full_gap =
        StreamingBudgetAccumulator::new_hybrid(&ak, &bk, &ps, Some(&phis), tc, cfg_skip_none)
            .unwrap();
    full_gap
        .update_hybrid_chunk::<f64, f64>(0, nlev, &u, &v, &q, &t_gap, None, ncol, 1)
        .unwrap();
    let ref_gap = full_gap.finalize().unwrap();

    let mut bot_chunk =
        StreamingBudgetAccumulator::new_hybrid(&ak, &bk, &ps, Some(&phis), tc, cfg_skip_zero)
            .unwrap();
    bot_chunk
        .update_hybrid_chunk::<f64, f64>(
            2,
            4,
            &slice_cols(&u, 2, 4),
            &slice_cols(&v, 2, 4),
            &slice_cols(&q, 2, 4),
            &slice_cols(&t_gap, 2, 4),
            None,
            ncol,
            1,
        )
        .unwrap();
    let mut adopter =
        StreamingBudgetAccumulator::new_hybrid(&ak, &bk, &ps, Some(&phis), tc, cfg_skip_none)
            .unwrap();
    adopter.merge(&bot_chunk).unwrap();
    adopter
        .update_hybrid_chunk::<f64, f64>(
            0,
            2,
            &slice_cols(&u, 0, 2),
            &slice_cols(&v, 0, 2),
            &slice_cols(&q, 0, 2),
            &slice_cols(&t_gap, 0, 2),
            None,
            ncol,
            1,
        )
        .unwrap();
    let got_gap = adopter.finalize().unwrap();
    assert_close_slice(&got_gap.m_h, &ref_gap.m_h, 1e-12, 1e-12, "adopt gap m_h");
    assert_close_slice(
        &got_gap.m_h_storage,
        &ref_gap.m_h_storage,
        1e-12,
        1e-12,
        "adopt gap m_h_storage",
    );

    // 2. Pressure-mode estimate_memory_bytes accounts for p_half (+1 input vs hybrid)
    let hyb_mem = StreamingBudgetAccumulator::new_hybrid(&ak, &bk, &ps, Some(&phis), tc, cfg_none)
        .unwrap()
        .estimate_memory_bytes(2)
        .unwrap();
    let mut pres_acc =
        StreamingBudgetAccumulator::new_pressure(ncol, nlev, false, Some(&phis), tc, cfg_none)
            .unwrap();
    let pres_mem_before = pres_acc.estimate_memory_bytes(2).unwrap();
    assert_eq!(hyb_mem.per_level_input_bytes, 4 * (ncol as u64) * 8);
    assert_eq!(pres_mem_before.per_level_input_bytes, 5 * (ncol as u64) * 8);
    assert_eq!(
        pres_mem_before.per_level_input_bytes - hyb_mem.per_level_input_bytes,
        (ncol as u64) * 8
    );
    pres_acc
        .update_pressure_chunk::<f64, f64, f64>(
            2,
            4,
            &slice_cols(&u, 2, 4),
            &slice_cols(&v, 2, 4),
            &slice_cols(&q, 2, 4),
            &slice_cols(&t, 2, 4),
            &p_half_1d[2..=4],
            true,
            Some(&slice_cols(&phi, 2, 4)),
            ncol,
            1,
        )
        .unwrap();
    let pres_mem_phi = pres_acc.estimate_memory_bytes(2).unwrap();
    assert_eq!(pres_mem_phi.per_level_input_bytes, 6 * (ncol as u64) * 8);

    // 3. Empty finalize() (levels_accumulated == 0) consistently emits 0.0 for skipna=false and skipna=true,
    // while an ingested all-NaN column (levels_accumulated > 0) still emits NaN under both.
    for &skipna in &[false, true] {
        let c_emp = BudgetConfig {
            skipna,
            input_itemsize: 8,
            ..BudgetConfig::default()
        };
        let mut h_empty =
            StreamingBudgetAccumulator::new_hybrid(&ak, &bk, &ps, Some(&phis), tc, c_emp).unwrap();
        let p_empty =
            StreamingBudgetAccumulator::new_pressure(ncol, nlev, false, Some(&phis), tc, c_emp)
                .unwrap();
        for mom in [
            h_empty.finalize().unwrap(),
            p_empty.finalize().unwrap(),
            h_empty.finalize_with_consume(true).unwrap(),
        ] {
            assert_eq!(mom.m_dry, vec![0.0; ncol]);
            assert_eq!(mom.m_h, vec![0.0; ncol]);
            assert_eq!(mom.m_h_storage, vec![0.0; ncol]);
            assert_eq!(mom.f_h_u, vec![0.0; ncol]);
        }
        let fin_empty = p_empty.finalize_budget(&[0.5, -0.5], &[0.1, -0.1]).unwrap();
        assert_eq!(fin_empty.f_total_u, vec![0.0; ncol]);
        assert_eq!(fin_empty.m_total_storage, vec![0.0; ncol]);

        let mut all_nan_acc =
            StreamingBudgetAccumulator::new_hybrid(&ak, &bk, &ps, Some(&phis), tc, c_emp).unwrap();
        let t_nan = vec![f64::NAN; ncol * nlev];
        all_nan_acc
            .update_hybrid_chunk::<f64, f64>(0, nlev, &u, &v, &q, &t_nan, None, ncol, 1)
            .unwrap();
        let nan_mom = all_nan_acc.finalize().unwrap();
        assert!(nan_mom.m_h.iter().all(|x| x.is_nan()));
        assert!(nan_mom.m_h_storage.iter().all(|x| x.is_nan()));
    }
}

#[test]
fn test_streaming_accumulator_post_consume_and_empty_finalize_guards() {
    use fullpos_core::streaming::StreamDirection;
    use fullpos_vertical::{ColumnCumsumConfig, CumsumDirection, StreamingColumnCumsumState};

    let tc = ThermodynamicConstants::default();
    let ak = [0.0, 20_000.0, 50_000.0, 80_000.0, 0.0];
    let bk = [0.0, 0.0, 0.0, 0.0, 1.0];
    let nlev = ak.len() - 1;
    let ncol = 2;
    let ps = [100_000.0, 98_000.0];
    let p_half_1d = [0.0, 20_000.0, 50_000.0, 80_000.0, 100_000.0];
    let p_full_1d = [10_000.0, 35_000.0, 65_000.0, 90_000.0];

    // StreamingColumnCumsumState inherent finalize() rejects post-consume state
    let cumsum_cfg = ColumnCumsumConfig {
        direction: CumsumDirection::TopDown,
        level_location: LevelLocation::Full,
        divide_by_g: true,
        skipna: false,
    };
    let mut cumsum = StreamingColumnCumsumState::new_hybrid(
        1,
        nlev,
        ncol,
        &ak,
        &bk,
        &ps,
        BoundSpec::None,
        BoundSpec::None,
        cumsum_cfg,
        tc,
    )
    .unwrap();
    let vals = vec![1.0_f64; nlev * ncol];
    let _ = cumsum
        .update_chunk::<f64>(&vals, nlev, Some(0), Some(nlev))
        .unwrap();
    let consumed_out = cumsum.finalize_f64_with_consume(true).unwrap();
    assert!(consumed_out.iter().all(|&v| v > 0.0));
    assert!(matches!(
        cumsum.finalize::<f64>(),
        Err(FullposError::NumericalError(_))
    ));
    assert!(matches!(
        cumsum.finalize::<f32>(),
        Err(FullposError::NumericalError(_))
    ));
    assert!(matches!(
        StreamingAccumulator::finalize(&cumsum),
        Err(FullposError::NumericalError(_))
    ));
    cumsum.reset();
    assert!(cumsum.finalize::<f64>().is_ok());

    // StreamingVerticalVelocityState::finalize_surface_pressure_tendency rejects post-consume state
    let vv_cfg = VerticalVelocityConfig {
        output: VerticalVelocityOutput::Omega,
        level_location: LevelLocation::Full,
        skipna: false,
    };
    let mut vv =
        StreamingVerticalVelocityState::new_hybrid(1, nlev, ncol, &ak, &bk, &ps, None, vv_cfg, tc)
            .unwrap();
    let div = vec![1.0e-5_f64; nlev * ncol];
    let _ = vv
        .update_chunk::<f64>(&div, None, None, None, nlev, Some(0), Some(nlev))
        .unwrap();
    let dpdt = vv
        .finalize_surface_pressure_tendency_with_consume(true)
        .unwrap();
    assert!(dpdt.iter().all(|&v| v < 0.0));
    assert!(matches!(
        vv.finalize_surface_pressure_tendency(),
        Err(FullposError::NumericalError(_))
    ));
    assert!(matches!(
        StreamingAccumulator::finalize(&vv),
        Err(FullposError::NumericalError(_))
    ));
    vv.reset();
    assert!(vv.finalize_surface_pressure_tendency().is_ok());

    // StreamingColumnIntegralAccumulator rejects 0-level finalize uniformly across all coordinate modes
    let mode = StreamingColumnIntegralMode::Generic {
        divide_by_g: true,
        skipna: false,
    };
    let mut accumulators = [
        StreamingColumnIntegralAccumulator::new_hybrid(
            mode,
            &ak,
            &bk,
            &ps,
            None,
            BoundSpec::None,
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap(),
        StreamingColumnIntegralAccumulator::new_half_pressure_1d(
            mode,
            ncol,
            &p_half_1d,
            None,
            None,
            BoundSpec::None,
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap(),
        StreamingColumnIntegralAccumulator::new_full_pressure_1d(
            mode,
            ncol,
            &p_full_1d,
            None,
            None,
            BoundSpec::None,
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap(),
        StreamingColumnIntegralAccumulator::new_half_pressure_chunked(
            mode,
            ncol,
            nlev,
            false,
            None,
            None,
            BoundSpec::None,
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap(),
        StreamingColumnIntegralAccumulator::new_full_pressure_chunked(
            mode,
            ncol,
            nlev,
            StreamDirection::TopDown,
            None,
            None,
            BoundSpec::None,
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap(),
    ];
    for acc in &mut accumulators {
        assert_eq!(acc.levels_accumulated(), 0);
        assert!(matches!(
            acc.finalize(),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            acc.finalize_with_consume(false),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            acc.finalize_with_consume(true),
            Err(FullposError::InvalidArgument(_))
        ));
        // Failed empty finalize_with_consume(true) must not mark the accumulator consumed
        assert!(matches!(
            acc.finalize(),
            Err(FullposError::InvalidArgument(_))
        ));
    }
}

#[test]
fn test_streaming_wind_gust_exact_850_hit_interpolates_950() {
    // Half pressures [75_000, 95_000, 100_000] Pa at ps = 100_000 Pa
    // => full-level midpoints pf = [85_000, 97_500] Pa (straddles 950 hPa and lands on 850 hPa).
    let ak = vec![75_000.0, 95_000.0, 0.0];
    let bk = vec![0.0, 0.0, 1.0];
    let nlev = 2usize;
    let ncol = 4usize;
    let ps = vec![100_000.0; ncol];
    let u10 = vec![5.0, 6.0, 4.0, 7.0];
    let v10 = vec![0.0, 1.0, 2.0, 0.5];

    // Col 0 has u(850)=30, u(975)=5 => u(950)=10 => shear=20 m/s => +6.0 m/s boost at c_conv=0.3.
    let u = vec![
        30.0, 5.0, // col 0
        28.0, 8.0, // col 1
        25.0, 10.0, // col 2
        32.0, 7.0, // col 3
    ];
    let v = vec![
        0.0, 0.0, // col 0
        3.0, 1.0, // col 1
        4.0, 2.0, // col 2
        1.0, 0.5, // col 3
    ];

    let (u850_ref, v850_ref, u950_ref, v950_ref) = extract_gust_850_950_ref(&ak, &bk, &ps, &u, &v);
    let ref_gust = diagnose_wind_gust_with_options(
        &u10,
        Some(&v10),
        None,
        None,
        None,
        None,
        None,
        Some(&u850_ref),
        Some(&v850_ref),
        Some(&u950_ref),
        Some(&v950_ref),
        None,
        7.71,
        0.3,
        1000.0,
        0.03,
        0.0,
        0.0,
        None,
        0.4,
    )
    .unwrap();
    let ref_no_conv = diagnose_wind_gust_with_options(
        &u10,
        Some(&v10),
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
        7.71,
        0.3,
        1000.0,
        0.03,
        0.0,
        0.0,
        None,
        0.4,
    )
    .unwrap();
    assert!(
        ((ref_gust[0] - ref_no_conv[0]) - 6.0).abs() < 1e-12,
        "expected +6.0 m/s convective boost on col 0, got {}",
        ref_gust[0] - ref_no_conv[0]
    );

    // Test both contiguous (n_outer=4, n_inner=1) and strided (n_outer=2, n_inner=2) layouts
    // across single-chunk (cl=2) and multi-chunk (cl=1) feeds.
    for &(n_outer, n_inner) in &[(ncol, 1usize), (2, 2)] {
        let mut u_strided = vec![0.0; ncol * nlev];
        let mut v_strided = vec![0.0; ncol * nlev];
        for o in 0..n_outer {
            for k in 0..nlev {
                for i in 0..n_inner {
                    let col = o * n_inner + i;
                    let dst = (o * nlev + k) * n_inner + i;
                    u_strided[dst] = u[col * nlev + k];
                    v_strided[dst] = v[col * nlev + k];
                }
            }
        }
        for &cl in &[1usize, nlev] {
            let mut acc =
                StreamingWindGustAccumulator::new_hybrid(&ak, &bk, &ps, &u10, &v10, 0.3, 8)
                    .unwrap();
            for (ks, ke) in chunk_ranges_bottom_up(nlev, cl) {
                let ub = slice_chunk(&u_strided, n_outer, nlev, n_inner, ks, ke);
                let vb = slice_chunk(&v_strided, n_outer, nlev, n_inner, ks, ke);
                if acc
                    .update_chunk(ks, ke, &ub, &vb, n_outer, n_inner)
                    .unwrap()
                {
                    break;
                }
            }
            let got = acc.finalize().unwrap();
            assert_close_slice(
                &got,
                &ref_gust,
                1e-12,
                1e-12,
                &format!("exact 850 hit straddling 950 (n_inner={n_inner}, cl={cl})"),
            );
        }
    }
}

#[test]
fn test_streaming_wind_gust_custom_shear_pressures_exact_high_hit() {
    // Half pressures [68_000, 92_000, 100_000] Pa at ps = 100_000 Pa
    // => full-level midpoints pf = [80_000, 96_000] Pa.
    // Custom shear levels: p_low = 92_000 Pa, p_high = 80_000 Pa.
    // Linear interpolation weight at p_low = (92_000 - 96_000) / (80_000 - 96_000) = 0.25.
    let ak = vec![68_000.0, 92_000.0, 0.0];
    let bk = vec![0.0, 0.0, 1.0];
    let nlev = 2usize;
    let ncol = 2usize;
    let ps = vec![100_000.0; ncol];
    let u10 = vec![5.0, 6.0];
    let v10 = vec![0.0, 1.0];
    let u = vec![26.0, 6.0, 30.0, 10.0];
    let v = vec![0.0, 0.0, 4.0, 0.0];

    let u_high_ref = vec![26.0, 30.0];
    let v_high_ref = vec![0.0, 4.0];
    let u_low_ref = vec![6.0 + 0.25 * (26.0 - 6.0), 10.0 + 0.25 * (30.0 - 10.0)];
    let v_low_ref = vec![0.0, 0.25 * 4.0];

    let ref_gust = diagnose_wind_gust_with_options(
        &u10,
        Some(&v10),
        None,
        None,
        None,
        None,
        None,
        Some(&u_high_ref),
        Some(&v_high_ref),
        Some(&u_low_ref),
        Some(&v_low_ref),
        None,
        7.71,
        0.3,
        1000.0,
        0.03,
        0.0,
        0.0,
        None,
        0.4,
    )
    .unwrap();

    let cfg = WindGustConfig {
        shear_low_pressure_pa: 92_000.0,
        shear_high_pressure_pa: 80_000.0,
        ..WindGustConfig::default()
    };

    for &cl in &[1usize, nlev] {
        let mut acc = StreamingWindGustAccumulator::new_hybrid_with_options(
            &ak,
            &bk,
            &ps,
            &u10,
            &v10,
            WindGustOptions {
                config: Some(cfg),
                ..WindGustOptions::default()
            },
            8,
        )
        .unwrap();
        for (ks, ke) in chunk_ranges_bottom_up(nlev, cl) {
            let ub = slice_chunk(&u, ncol, nlev, 1, ks, ke);
            let vb = slice_chunk(&v, ncol, nlev, 1, ks, ke);
            if acc.update_chunk(ks, ke, &ub, &vb, ncol, 1).unwrap() {
                break;
            }
        }
        let got = acc.finalize().unwrap();
        assert_close_slice(
            &got,
            &ref_gust,
            1e-12,
            1e-12,
            &format!("custom shear exact high hit cl={cl}"),
        );
    }
}

#[test]
fn test_streaming_wind_gust_exact_850_hit_nan_above_and_edge_cases() {
    let u10 = vec![5.0, 5.0];
    let v10 = vec![0.0, 0.0];

    // 1) pf = [75_000 (NaN), 85_000 (finite), 97_500 (finite)] Pa at ps = 105_000 Pa.
    // Col 0 has NaN above 850 hPa; Col 1 has finite value above 850 hPa.
    // Both must match monolithic with interpolated 950 hPa wind and unpoisoned 850 hPa wind.
    let ak_nan_above = vec![70_000.0, 80_000.0, 90_000.0, 0.0];
    let bk_nan_above = vec![0.0, 0.0, 0.0, 1.0];
    let ps_nan_above = vec![105_000.0; 2];
    let u_nan_above = vec![f64::NAN, 30.0, 5.0, 40.0, 30.0, 5.0];
    let v_nan_above = vec![f64::NAN, 0.0, 0.0, 2.0, 0.0, 0.0];

    let u850_ref = vec![30.0; 2];
    let v850_ref = vec![0.0; 2];
    let u950_ref = vec![10.0; 2];
    let v950_ref = vec![0.0; 2];
    let ref_with_conv = diagnose_wind_gust_with_options(
        &u10,
        Some(&v10),
        None,
        None,
        None,
        None,
        None,
        Some(&u850_ref),
        Some(&v850_ref),
        Some(&u950_ref),
        Some(&v950_ref),
        None,
        7.71,
        0.3,
        1000.0,
        0.03,
        0.0,
        0.0,
        None,
        0.4,
    )
    .unwrap();

    for &cl in &[1usize, 2, 3] {
        let mut acc = StreamingWindGustAccumulator::new_hybrid(
            &ak_nan_above,
            &bk_nan_above,
            &ps_nan_above,
            &u10,
            &v10,
            0.3,
            8,
        )
        .unwrap();
        for (ks, ke) in chunk_ranges_bottom_up(3, cl) {
            let ub = slice_chunk(&u_nan_above, 2, 3, 1, ks, ke);
            let vb = slice_chunk(&v_nan_above, 2, 3, 1, ks, ke);
            if acc.update_chunk(ks, ke, &ub, &vb, 2, 1).unwrap() {
                break;
            }
        }
        let got = acc.finalize().unwrap();
        assert_close_slice(
            &got,
            &ref_with_conv,
            1e-12,
            1e-12,
            &format!("exact 850 hit with NaN above cl={cl}"),
        );
    }

    // Reference gust with no convective boost (u950/v950 remain NaN).
    let nan_2 = vec![f64::NAN; 2];
    let ref_no_conv = diagnose_wind_gust_with_options(
        &u10,
        Some(&v10),
        None,
        None,
        None,
        None,
        None,
        Some(&u850_ref),
        Some(&v850_ref),
        Some(&nan_2),
        Some(&nan_2),
        None,
        7.71,
        0.3,
        1000.0,
        0.03,
        0.0,
        0.0,
        None,
        0.4,
    )
    .unwrap();

    // 2) Bottom level lands directly on 850 hPa with no prior level (prev_p is NaN):
    // pf = [75_000, 85_000] Pa at ps = 90_000 Pa.
    let ak_bot_850 = vec![70_000.0, 80_000.0, 0.0];
    let bk_bot_850 = vec![0.0, 0.0, 1.0];
    let ps_bot_850 = vec![90_000.0; 2];
    let u_bot_850 = vec![f64::NAN, 30.0, 40.0, 30.0];
    let v_bot_850 = vec![f64::NAN, 0.0, 1.0, 0.0];
    for &cl in &[1usize, 2] {
        let mut acc = StreamingWindGustAccumulator::new_hybrid(
            &ak_bot_850,
            &bk_bot_850,
            &ps_bot_850,
            &u10,
            &v10,
            0.3,
            8,
        )
        .unwrap();
        for (ks, ke) in chunk_ranges_bottom_up(2, cl) {
            let ub = slice_chunk(&u_bot_850, 2, 2, 1, ks, ke);
            let vb = slice_chunk(&v_bot_850, 2, 2, 1, ks, ke);
            if acc.update_chunk(ks, ke, &ub, &vb, 2, 1).unwrap() {
                break;
            }
        }
        let got = acc.finalize().unwrap();
        assert_close_slice(
            &got,
            &ref_no_conv,
            1e-12,
            1e-12,
            &format!("bottom level exact 850 hit cl={cl}"),
        );
    }

    // 3) Prior level has prev_p < p_low (90_000 Pa) with NaN winds, and next level hits 850 hPa:
    // pf = [80_000, 85_000, 90_000] Pa at ps = 92_000 Pa.
    // Must not enter p_low interpolation and must keep finite u850/v850.
    let ak_prev_below = vec![78_000.0, 82_000.0, 88_000.0, 0.0];
    let bk_prev_below = vec![0.0, 0.0, 0.0, 1.0];
    let ps_prev_below = vec![92_000.0; 2];
    let u_prev_below = vec![40.0, 30.0, f64::NAN, 40.0, 30.0, f64::NAN];
    let v_prev_below = vec![1.0, 0.0, f64::NAN, 1.0, 0.0, f64::NAN];
    for &cl in &[1usize, 3] {
        let mut acc = StreamingWindGustAccumulator::new_hybrid(
            &ak_prev_below,
            &bk_prev_below,
            &ps_prev_below,
            &u10,
            &v10,
            0.3,
            8,
        )
        .unwrap();
        for (ks, ke) in chunk_ranges_bottom_up(3, cl) {
            let ub = slice_chunk(&u_prev_below, 2, 3, 1, ks, ke);
            let vb = slice_chunk(&v_prev_below, 2, 3, 1, ks, ke);
            if acc.update_chunk(ks, ke, &ub, &vb, 2, 1).unwrap() {
                break;
            }
        }
        let got = acc.finalize().unwrap();
        assert_close_slice(
            &got,
            &ref_no_conv,
            1e-12,
            1e-12,
            &format!("prev_p < p_low NaN with exact 850 hit cl={cl}"),
        );
    }
}

#[test]
fn test_streaming_gap_state_allocation_gated_on_skipna_and_parity() {
    let (ak, bk) = build_l20_hybrid();
    let nlev = ak.len() - 1;
    let n_outer = 2usize;
    let n_inner = 7usize;
    let ncol = n_outer * n_inner;
    let (ps, phis, t, q, u, v) = synthetic_profiles(n_outer, nlev, n_inner, &ak, &bk);
    let tc = ThermodynamicConstants::default();

    // 1. StreamingBudgetAccumulator gates HydroGapState (56 B/col) strictly on skipna == true.
    let cfg_no_skip = BudgetConfig {
        skipna: false,
        input_itemsize: 8,
        ..BudgetConfig::default()
    };
    let cfg_skip = BudgetConfig {
        skipna: true,
        input_itemsize: 8,
        ..BudgetConfig::default()
    };
    let hyb_no_skip =
        StreamingBudgetAccumulator::new_hybrid(&ak, &bk, &ps, Some(&phis), tc, cfg_no_skip)
            .unwrap();
    let hyb_skip =
        StreamingBudgetAccumulator::new_hybrid(&ak, &bk, &ps, Some(&phis), tc, cfg_skip).unwrap();
    let delta_hyb = hyb_skip.estimate_memory_bytes(4).unwrap().state_bytes
        - hyb_no_skip.estimate_memory_bytes(4).unwrap().state_bytes;
    assert_eq!(delta_hyb, (ncol as u64) * 56);

    let pres_no_skip =
        StreamingBudgetAccumulator::new_pressure(ncol, nlev, false, Some(&phis), tc, cfg_no_skip)
            .unwrap();
    let pres_skip =
        StreamingBudgetAccumulator::new_pressure(ncol, nlev, false, Some(&phis), tc, cfg_skip)
            .unwrap();
    let delta_pres = pres_skip.estimate_memory_bytes(4).unwrap().state_bytes
        - pres_no_skip.estimate_memory_bytes(4).unwrap().state_bytes;
    assert_eq!(delta_pres, (ncol as u64) * 56);

    // 2. StreamingColumnIntegralAccumulator::ColumnEnergy also gates HydroGapState on skipna == true.
    let ci_no_skip = StreamingColumnIntegralAccumulator::new_hybrid(
        StreamingColumnIntegralMode::ColumnEnergy {
            has_q: true,
            has_ke: true,
            skipna: false,
        },
        &ak,
        &bk,
        &ps,
        Some(&phis),
        BoundSpec::None,
        BoundSpec::None,
        tc,
        8,
    )
    .unwrap();
    let ci_skip = StreamingColumnIntegralAccumulator::new_hybrid(
        StreamingColumnIntegralMode::ColumnEnergy {
            has_q: true,
            has_ke: true,
            skipna: true,
        },
        &ak,
        &bk,
        &ps,
        Some(&phis),
        BoundSpec::None,
        BoundSpec::None,
        tc,
        8,
    )
    .unwrap();
    let delta_ci = ci_skip.estimate_memory_bytes(4).unwrap().state_bytes
        - ci_no_skip.estimate_memory_bytes(4).unwrap().state_bytes;
    assert_eq!(delta_ci, (ncol as u64) * 56);

    // 3. Strided (n_outer > 1, n_inner > 1) finite-data parity across skipna=false vs skipna=true,
    // reset() reuse, and chunk merging.
    let mut b_false =
        StreamingBudgetAccumulator::new_hybrid(&ak, &bk, &ps, Some(&phis), tc, cfg_no_skip)
            .unwrap();
    let mut b_true =
        StreamingBudgetAccumulator::new_hybrid(&ak, &bk, &ps, Some(&phis), tc, cfg_skip).unwrap();
    for &(ks, ke) in &chunk_ranges_bottom_up(nlev, 5) {
        let uc = slice_chunk(&u, n_outer, nlev, n_inner, ks, ke);
        let vc = slice_chunk(&v, n_outer, nlev, n_inner, ks, ke);
        let qc = slice_chunk(&q, n_outer, nlev, n_inner, ks, ke);
        let tc_s = slice_chunk(&t, n_outer, nlev, n_inner, ks, ke);
        b_false
            .update_hybrid_chunk::<f64, f64>(ks, ke, &uc, &vc, &qc, &tc_s, None, n_outer, n_inner)
            .unwrap();
        b_true
            .update_hybrid_chunk::<f64, f64>(ks, ke, &uc, &vc, &qc, &tc_s, None, n_outer, n_inner)
            .unwrap();
    }
    let m_false = b_false.finalize().unwrap();
    let m_true = b_true.finalize().unwrap();
    assert_close_slice(
        &m_false.m_h,
        &m_true.m_h,
        1e-13,
        1e-13,
        "budget strided m_h",
    );
    assert_close_slice(
        &m_false.m_h_storage,
        &m_true.m_h_storage,
        1e-13,
        1e-13,
        "budget strided m_h_storage",
    );
    assert_close_slice(
        &m_false.f_h_u,
        &m_true.f_h_u,
        1e-13,
        1e-13,
        "budget strided f_h_u",
    );

    // Reset + re-run must keep state_bytes unchanged and reproduce identical moments.
    b_false.reset();
    b_true.reset();
    assert_eq!(
        b_true.estimate_memory_bytes(4).unwrap().state_bytes
            - b_false.estimate_memory_bytes(4).unwrap().state_bytes,
        (ncol as u64) * 56
    );
    b_false
        .update_hybrid_chunk::<f64, f64>(0, nlev, &u, &v, &q, &t, None, n_outer, n_inner)
        .unwrap();
    let m_reset = b_false.finalize().unwrap();
    assert_close_slice(&m_reset.m_h, &m_false.m_h, 1e-13, 1e-13, "budget reset m_h");

    // ColumnEnergy strided parity between skipna=false, skipna=true, and monolithic reference.
    let coord = VerticalCoord::<'_, f64>::Hybrid {
        ak: &ak,
        bk: &bk,
        ps: &ps,
    };
    let ref_ce = diagnose_column_energy_strided_with_constants(
        &t,
        Some(&q),
        None,
        Some(&u),
        Some(&v),
        BoundSpec::PerColumn(&phis),
        n_outer,
        nlev,
        n_inner,
        coord,
        BoundSpec::None,
        BoundSpec::None,
        false,
        &tc,
    )
    .unwrap();
    let mut e_false = ci_no_skip;
    let mut e_true = ci_skip;
    for &(ks, ke) in &chunk_ranges_bottom_up(nlev, 6) {
        let uc = slice_chunk(&u, n_outer, nlev, n_inner, ks, ke);
        let vc = slice_chunk(&v, n_outer, nlev, n_inner, ks, ke);
        let qc = slice_chunk(&q, n_outer, nlev, n_inner, ks, ke);
        let tc_s = slice_chunk(&t, n_outer, nlev, n_inner, ks, ke);
        e_false
            .update_energy_chunk::<f64, f64, f64>(
                ks,
                ke,
                &tc_s,
                Some(&qc),
                None,
                Some(&uc),
                Some(&vc),
                None,
                false,
                n_outer,
                n_inner,
            )
            .unwrap();
        e_true
            .update_energy_chunk::<f64, f64, f64>(
                ks,
                ke,
                &tc_s,
                Some(&qc),
                None,
                Some(&uc),
                Some(&vc),
                None,
                false,
                n_outer,
                n_inner,
            )
            .unwrap();
    }
    let out_false = match e_false.finalize().unwrap() {
        StreamingColumnIntegralOutput::ColumnEnergy(v) => v,
        _ => panic!("expected ColumnEnergy"),
    };
    let out_true = match e_true.finalize().unwrap() {
        StreamingColumnIntegralOutput::ColumnEnergy(v) => v,
        _ => panic!("expected ColumnEnergy"),
    };
    assert_close_slice(
        &out_false.dse,
        &ref_ce.dse,
        1e-12,
        1e-6,
        "ce skipna=false dse",
    );
    assert_close_slice(
        &out_true.dse,
        &ref_ce.dse,
        1e-12,
        1e-6,
        "ce skipna=true dse",
    );
    assert_close_slice(
        out_false.mse.as_ref().unwrap(),
        ref_ce.mse.as_ref().unwrap(),
        1e-12,
        1e-6,
        "ce skipna=false mse",
    );
    assert_close_slice(
        out_true.mse.as_ref().unwrap(),
        ref_ce.mse.as_ref().unwrap(),
        1e-12,
        1e-6,
        "ce skipna=true mse",
    );
    assert_close_slice(
        out_false.ke.as_ref().unwrap(),
        ref_ce.ke.as_ref().unwrap(),
        1e-12,
        1e-6,
        "ce skipna=false ke",
    );
    assert_close_slice(
        out_true.ke.as_ref().unwrap(),
        ref_ce.ke.as_ref().unwrap(),
        1e-12,
        1e-6,
        "ce skipna=true ke",
    );

    // 4. NaN poisoning under skipna=false vs exact gap bridging under skipna=true.
    let mut t_gap = t.clone();
    // Inject a NaN at mid-level k = 10 in column (o=0, ci=2)
    t_gap[10 * n_inner + 2] = f64::NAN;
    let mut g_false =
        StreamingBudgetAccumulator::new_hybrid(&ak, &bk, &ps, Some(&phis), tc, cfg_no_skip)
            .unwrap();
    let mut g_true =
        StreamingBudgetAccumulator::new_hybrid(&ak, &bk, &ps, Some(&phis), tc, cfg_skip).unwrap();
    g_false
        .update_hybrid_chunk::<f64, f64>(0, nlev, &u, &v, &q, &t_gap, None, n_outer, n_inner)
        .unwrap();
    g_true
        .update_hybrid_chunk::<f64, f64>(0, nlev, &u, &v, &q, &t_gap, None, n_outer, n_inner)
        .unwrap();
    let gf = g_false.finalize().unwrap();
    let gt = g_true.finalize().unwrap();
    assert!(gf.m_h[2].is_nan());
    assert!(gf.m_h[0].is_finite());
    assert!(gt.m_h[2].is_finite());
}

#[test]
fn streaming_vertical_interp_promotes_f32_accumulator_on_f64_and_mixed_chunks() {
    let (ak, bk) = build_l20_hybrid();
    let nlev = ak.len() - 1;
    let n_outer = 2;
    let n_inner = 3;
    let ncol = n_outer * n_inner;
    let tc = ThermodynamicConstants::default();
    let (ps, orog, t_base, q_base, u_base, v_base) =
        synthetic_profiles(n_outer, nlev, n_inner, &ak, &bk);

    // Perturb with sub-f32-ULP offsets so any f32 truncation causes > 1e-9 drift.
    let q64: Vec<f64> = q_base
        .iter()
        .enumerate()
        .map(|(i, &val)| 1.000_000_123_456_789 + val + (i as f64) * 1.234_567_89e-11)
        .collect();
    let t64: Vec<f64> = t_base
        .iter()
        .enumerate()
        .map(|(i, &val)| val + 1.234_567_89e-7 + (i as f64) * 1.0e-10)
        .collect();
    let u64: Vec<f64> = u_base
        .iter()
        .enumerate()
        .map(|(i, &val)| val + 1.234_567_89e-7 + (i as f64) * 1.0e-10)
        .collect();
    let v64: Vec<f64> = v_base
        .iter()
        .enumerate()
        .map(|(i, &val)| val - 1.234_567_89e-7 + (i as f64) * 1.0e-10)
        .collect();

    let tgt_p = vec![92_000.0, 70_000.0, 45_000.0, 20_000.0];
    let nout = tgt_p.len();

    // 1. All-f64 chunks into input_itemsize=4 accumulators must promote to InterpOutBuf::F64
    //    and match input_itemsize=8 bit-for-bit across all four interpolation modes.
    for mode in [
        VerticalStreamInterpMode::Ppq,
        VerticalStreamInterpMode::Ppt { extrapolate: true },
        VerticalStreamInterpMode::Ppuv,
        VerticalStreamInterpMode::Ppgeop { extrapolate: true },
    ] {
        let orog_opt =
            matches!(mode, VerticalStreamInterpMode::Ppgeop { .. }).then_some(orog.as_slice());
        let mut acc64 = StreamingVerticalInterpAccumulator::new_hybrid(
            mode, &ak, &bk, &ps, orog_opt, &tgt_p, true, nout, tc, 8,
        )
        .unwrap();
        let mut acc_prom = StreamingVerticalInterpAccumulator::new_hybrid(
            mode, &ak, &bk, &ps, orog_opt, &tgt_p, true, nout, tc, 4,
        )
        .unwrap();

        let (f0_full, f1_full) = match mode {
            VerticalStreamInterpMode::Ppq => (&q64, None),
            VerticalStreamInterpMode::Ppt { .. } | VerticalStreamInterpMode::Ppgeop { .. } => {
                (&t64, None)
            }
            VerticalStreamInterpMode::Ppuv => (&u64, Some(&v64)),
        };

        for (ks, ke) in chunk_ranges_bottom_up(nlev, 6) {
            let c0 = slice_chunk(f0_full, n_outer, nlev, n_inner, ks, ke);
            let c1 = f1_full.map(|f| slice_chunk(f, n_outer, nlev, n_inner, ks, ke));
            acc64
                .update_chunk::<f64>(ks, ke, &c0, c1.as_deref(), n_outer, n_inner)
                .unwrap();
            acc_prom
                .update_chunk::<f64>(ks, ke, &c0, c1.as_deref(), n_outer, n_inner)
                .unwrap();
        }

        let est64 = acc64.estimate_memory_bytes(6).unwrap();
        let est_prom = acc_prom.estimate_memory_bytes(6).unwrap();
        assert_eq!(est_prom.state_bytes, est64.state_bytes);
        assert_eq!(est_prom.per_level_input_bytes, est64.per_level_input_bytes);

        let (ref0, ref1) = acc64.finalize().unwrap();
        let (out0_buf, out1_buf) = acc_prom.finalize_typed_with_consume(false).unwrap();
        let out0 = match out0_buf {
            InterpOutBuf::F64(v) => v,
            InterpOutBuf::F32(_) => panic!("expected InterpOutBuf::F64 after f64 chunk promotion"),
        };
        assert_close_slice(&out0, &ref0, 1e-14, 1e-14, "promoted f64 out0");
        if let Some(ref1_v) = ref1 {
            let out1 = match out1_buf.expect("expected out1 for Ppuv") {
                InterpOutBuf::F64(v) => v,
                InterpOutBuf::F32(_) => {
                    panic!("expected InterpOutBuf::F64 for out1 after f64 chunk promotion")
                }
            };
            assert_close_slice(&out1, &ref1_v, 1e-14, 1e-14, "promoted f64 out1");
        } else {
            assert!(out1_buf.is_none());
        }

        // Verify reset() preserves valid F64 buffers for reuse even after consume=true.
        let _ = acc_prom.finalize_typed_with_consume(true).unwrap();
        acc_prom.reset();
        for (ks, ke) in chunk_ranges_bottom_up(nlev, 10) {
            let c0 = slice_chunk(f0_full, n_outer, nlev, n_inner, ks, ke);
            let c1 = f1_full.map(|f| slice_chunk(f, n_outer, nlev, n_inner, ks, ke));
            acc_prom
                .update_chunk::<f64>(ks, ke, &c0, c1.as_deref(), n_outer, n_inner)
                .unwrap();
        }
        let (reused0_buf, _) = acc_prom.finalize_typed_with_consume(false).unwrap();
        let reused0 = match reused0_buf {
            InterpOutBuf::F64(v) => v,
            InterpOutBuf::F32(_) => panic!("expected InterpOutBuf::F64 after reset and reuse"),
        };
        assert_close_slice(&reused0, &ref0, 1e-14, 1e-14, "promoted f64 after reset");
    }

    // 2. Mixed precision stream: lower chunk f32, upper chunks f64 across all four modes.
    //    Internal f64 accumulation preserves full f64 precision on both lower and upper targets.
    let q32: Vec<f32> = q64.iter().map(|&x| x as f32).collect();
    let t32: Vec<f32> = t64.iter().map(|&x| x as f32).collect();
    let u32: Vec<f32> = u64.iter().map(|&x| x as f32).collect();
    let v32: Vec<f32> = v64.iter().map(|&x| x as f32).collect();
    let ranges = chunk_ranges_bottom_up(nlev, 7);
    assert!(ranges.len() >= 2);
    for mode in [
        VerticalStreamInterpMode::Ppq,
        VerticalStreamInterpMode::Ppt { extrapolate: true },
        VerticalStreamInterpMode::Ppuv,
        VerticalStreamInterpMode::Ppgeop { extrapolate: true },
    ] {
        let orog_opt =
            matches!(mode, VerticalStreamInterpMode::Ppgeop { .. }).then_some(orog.as_slice());
        let mut mixed_acc = StreamingVerticalInterpAccumulator::new_hybrid(
            mode, &ak, &bk, &ps, orog_opt, &tgt_p, true, nout, tc, 4,
        )
        .unwrap();
        let mut ref_mixed = StreamingVerticalInterpAccumulator::new_hybrid(
            mode, &ak, &bk, &ps, orog_opt, &tgt_p, true, nout, tc, 8,
        )
        .unwrap();

        let (f0_32, f1_32, f0_64, f1_64) = match mode {
            VerticalStreamInterpMode::Ppq => (&q32, None, &q64, None),
            VerticalStreamInterpMode::Ppt { .. } | VerticalStreamInterpMode::Ppgeop { .. } => {
                (&t32, None, &t64, None)
            }
            VerticalStreamInterpMode::Ppuv => (&u32, Some(&v32), &u64, Some(&v64)),
        };

        for (idx, &(ks, ke)) in ranges.iter().enumerate() {
            if idx == 0 {
                let c0 = slice_chunk(f0_32, n_outer, nlev, n_inner, ks, ke);
                let c1 = f1_32.map(|f| slice_chunk(f, n_outer, nlev, n_inner, ks, ke));
                mixed_acc
                    .update_chunk::<f32>(ks, ke, &c0, c1.as_deref(), n_outer, n_inner)
                    .unwrap();
                ref_mixed
                    .update_chunk::<f32>(ks, ke, &c0, c1.as_deref(), n_outer, n_inner)
                    .unwrap();
            } else {
                let c0 = slice_chunk(f0_64, n_outer, nlev, n_inner, ks, ke);
                let c1 = f1_64.map(|f| slice_chunk(f, n_outer, nlev, n_inner, ks, ke));
                mixed_acc
                    .update_chunk::<f64>(ks, ke, &c0, c1.as_deref(), n_outer, n_inner)
                    .unwrap();
                ref_mixed
                    .update_chunk::<f64>(ks, ke, &c0, c1.as_deref(), n_outer, n_inner)
                    .unwrap();
            }
        }

        let (mixed_buf0, mixed_buf1) = mixed_acc.finalize_typed_with_consume(false).unwrap();
        let mixed_out0 = match mixed_buf0 {
            InterpOutBuf::F64(v) => v,
            InterpOutBuf::F32(_) => panic!("expected InterpOutBuf::F64 after mixed f32/f64 chunks"),
        };
        let (ref_out0, ref_out1) = ref_mixed.finalize().unwrap();
        assert_eq!(mixed_out0.len(), ncol * nout);
        assert_close_slice(
            &mixed_out0,
            &ref_out0,
            1e-14,
            1e-14,
            "mixed f32/f64 out0 precision",
        );
        if let Some(ref1_v) = ref_out1 {
            let mixed_out1 = match mixed_buf1.expect("expected out1 for Ppuv") {
                InterpOutBuf::F64(v) => v,
                InterpOutBuf::F32(_) => {
                    panic!("expected InterpOutBuf::F64 for out1 after mixed f32/f64 chunks")
                }
            };
            assert_close_slice(
                &mixed_out1,
                &ref1_v,
                1e-14,
                1e-14,
                "mixed f32/f64 out1 precision",
            );
        } else {
            assert!(mixed_buf1.is_none());
        }
    }
}

#[test]
fn streaming_column_integral_merge_normalizes_zero_p_top() {
    let (ak, bk) = build_l20_hybrid();
    let nlev = ak.len() - 1;
    let ncol = 4usize;
    let (ps, _phis, _t, q, _u, _v) = synthetic_profiles(1, nlev, ncol, &ak, &bk);
    let tc = ThermodynamicConstants::default();
    let mode = StreamingColumnIntegralMode::Generic {
        divide_by_g: true,
        skipna: false,
    };

    let ref_out = column_integral_strided_with_constants(
        &q,
        1,
        nlev,
        ncol,
        VerticalCoord::<'_, f64>::Hybrid {
            ak: &ak,
            bk: &bk,
            ps: &ps,
        },
        BoundSpec::None,
        BoundSpec::None,
        ColumnIntegralConfig {
            divide_by_g: true,
            skipna: false,
        },
        &tc,
    )
    .unwrap();

    let mid = nlev / 2;
    let q_top = slice_chunk(&q, 1, nlev, ncol, 0, mid);
    let q_bot = slice_chunk(&q, 1, nlev, ncol, mid, nlev);

    for (top_a, top_b) in [
        (BoundSpec::None, BoundSpec::Scalar(0.0)),
        (BoundSpec::Scalar(0.0), BoundSpec::None),
        (BoundSpec::None, BoundSpec::Scalar(-0.0)),
    ] {
        let mut acc_a = StreamingColumnIntegralAccumulator::new_hybrid(
            mode,
            &ak,
            &bk,
            &ps,
            None,
            top_a,
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap();
        let mut acc_b = StreamingColumnIntegralAccumulator::new_hybrid(
            mode,
            &ak,
            &bk,
            &ps,
            None,
            top_b,
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap();
        acc_a
            .update_scalar_chunk::<f64, f64>(0, mid, &q_top, None, false, 1, ncol)
            .unwrap();
        acc_b
            .update_scalar_chunk::<f64, f64>(mid, nlev, &q_bot, None, false, 1, ncol)
            .unwrap();
        acc_a.merge(&acc_b).unwrap();
        let merged = match acc_a.finalize().unwrap() {
            StreamingColumnIntegralOutput::Generic(v) => v,
            other => panic!("expected Generic output, got {other:?}"),
        };
        assert_close_slice(&merged, &ref_out, 1e-13, 1e-13, "merged zero p_top parity");
    }

    // Mismatched non-zero p_top, NaN p_top, per-column p_top, and mismatched p_bottom must still error.
    let zero_col = vec![0.0_f64; ncol];
    let mismatch_cases = [
        (
            BoundSpec::None,
            BoundSpec::Scalar(1_000.0),
            BoundSpec::None,
            BoundSpec::None,
            "non-zero p_top",
        ),
        (
            BoundSpec::None,
            BoundSpec::Scalar(f64::NAN),
            BoundSpec::None,
            BoundSpec::None,
            "NaN p_top",
        ),
        (
            BoundSpec::None,
            BoundSpec::PerColumn(&zero_col),
            BoundSpec::None,
            BoundSpec::None,
            "per-column p_top",
        ),
        (
            BoundSpec::None,
            BoundSpec::None,
            BoundSpec::None,
            BoundSpec::Scalar(0.0),
            "p_bottom None vs Scalar(0.0)",
        ),
    ];
    for (pt_a, pt_b, pb_a, pb_b, label) in mismatch_cases {
        let mut acc_a = StreamingColumnIntegralAccumulator::new_hybrid(
            mode, &ak, &bk, &ps, None, pt_a, pb_a, tc, 8,
        )
        .unwrap();
        let acc_b = StreamingColumnIntegralAccumulator::new_hybrid(
            mode, &ak, &bk, &ps, None, pt_b, pb_b, tc, 8,
        )
        .unwrap();
        let err = acc_a
            .merge(&acc_b)
            .expect_err(&format!("expected merge error for {label}"));
        assert!(
            matches!(err, FullposError::InvalidArgument(_)),
            "expected InvalidArgument for {label}, got {err:?}"
        );
    }
}

#[test]
fn streaming_vertical_interp_new_hybrid_rejects_reversed_at_zero_ncol() {
    let (ak, bk) = build_l20_hybrid();
    let ak_rev: Vec<f64> = ak.iter().rev().copied().collect();
    let bk_rev: Vec<f64> = bk.iter().rev().copied().collect();
    let tgt_p = [85_000.0_f64, 50_000.0, 20_000.0];
    let tc = ThermodynamicConstants::default();
    let extrap = PpExtrapConfig::default();

    // Non-empty ncol > 0 rejects reversed (ak, bk).
    let ps_nonempty = [101_325.0_f64];
    let err_nonempty = StreamingVerticalInterpAccumulator::new_hybrid_with_extrap(
        VerticalStreamInterpMode::Ppq,
        &ak_rev,
        &bk_rev,
        &ps_nonempty,
        None,
        &tgt_p,
        true,
        tgt_p.len(),
        tc,
        extrap,
        8,
    )
    .expect_err("reversed hybrid coefficients should be rejected for ncol > 0");
    assert!(matches!(err_nonempty, FullposError::InvalidArgument(_)));

    // Empty ncol == 0 must also reject reversed (ak, bk).
    let ps_empty: [f64; 0] = [];
    let err_empty = StreamingVerticalInterpAccumulator::new_hybrid_with_extrap(
        VerticalStreamInterpMode::Ppq,
        &ak_rev,
        &bk_rev,
        &ps_empty,
        None,
        &tgt_p,
        true,
        tgt_p.len(),
        tc,
        extrap,
        8,
    )
    .expect_err("reversed hybrid coefficients should be rejected for ncol == 0");
    assert!(matches!(err_empty, FullposError::InvalidArgument(_)));

    // Ascending (ak, bk) with ncol == 0 remains valid and finalizes to empty output.
    let mut acc_ok = StreamingVerticalInterpAccumulator::new_hybrid_with_extrap(
        VerticalStreamInterpMode::Ppq,
        &ak,
        &bk,
        &ps_empty,
        None,
        &tgt_p,
        true,
        tgt_p.len(),
        tc,
        extrap,
        8,
    )
    .unwrap();
    acc_ok
        .update_chunk::<f64>(0, ak.len() - 1, &[], None, 1, 0)
        .unwrap();
    let (out, aux) = acc_ok.finalize().unwrap();
    assert!(out.is_empty());
    assert!(aux.is_none());
}

#[test]
fn streaming_tropopause_nonfinite_temperature_geopotential_parity() {
    let (ak, bk) = build_l20_hybrid();
    let nlev = ak.len() - 1;
    let ncol = 4usize;
    let (ps, orog, mut t, _q, _u, _v) = synthetic_profiles(ncol, nlev, 1, &ak, &bk);
    let tc = ThermodynamicConstants::default();
    let mut cfg = TropopauseConfig::default();
    cfg.apply_legacy_overrides(Some(5_000.0), Some(50_000.0), Some(0.002))
        .unwrap();

    // Find a level well inside [5_000, 50_000] Pa so step_col evaluates non-finite t1 / t2.
    let mut mid_k = 0usize;
    for k in 3..(nlev - 3) {
        let pf = 0.5 * ((ak[k] + bk[k] * ps[0]) + (ak[k + 1] + bk[k + 1] * ps[0]));
        if (15_000.0..=35_000.0).contains(&pf) {
            mid_k = k;
            break;
        }
    }
    assert!(mid_k >= 3 && mid_k < nlev - 3);

    // Col 0: +Inf temperature at mid_k (triggers t1/t2 +Inf propagation).
    t[mid_k] = f64::INFINITY;
    // Col 1: +Inf temperature at bottom level (nlev - 1, exercises bottom-level phi1 init).
    t[nlev + (nlev - 1)] = f64::INFINITY;
    // Col 2: NaN temperature at mid_k (must preserve NaN geopotential).
    t[2 * nlev + mid_k] = f64::NAN;
    // Col 3: finite baseline column.

    for mode in [0u8, 2u8] {
        let ref_trop = diagnose_tropopause_hybrid_with_config(
            &t,
            None,
            ncol,
            nlev,
            &ak,
            &bk,
            &ps,
            Some(&orog),
            mode,
            Some(&tc),
            &cfg,
        )
        .unwrap();
        let ref_z = ref_trop
            .geopotential
            .as_ref()
            .expect("monolithic geopotential should be present");
        assert!(
            ref_z[0].is_infinite() && ref_z[0].is_sign_positive(),
            "mode={mode}: expected +Inf monolithic geopotential at col 0, got {}",
            ref_z[0]
        );
        assert!(
            ref_z[2].is_nan(),
            "mode={mode}: expected NaN monolithic geopotential at col 2, got {}",
            ref_z[2]
        );

        for &cl in &[1usize, 4, nlev] {
            let mut acc = StreamingTropopauseAccumulator::new_hybrid_with_options(
                &ak,
                &bk,
                &ps,
                TropopauseOptions {
                    mode,
                    config: Some(cfg),
                    orography_geopotential: Some(&orog),
                    constants: Some(&tc),
                },
                8,
            )
            .unwrap();
            for (ks, ke) in chunk_ranges_bottom_up(nlev, cl) {
                let tc_b = slice_chunk(&t, ncol, nlev, 1, ks, ke);
                if acc.update_chunk(ks, ke, &tc_b, ncol, 1).unwrap() {
                    break;
                }
            }
            let got = acc.finalize().unwrap();
            let got_z = got
                .geopotential
                .as_ref()
                .expect("streaming geopotential should be present");
            assert_eq!(got.level_index, ref_trop.level_index, "mode={mode} cl={cl}");
            for j in 0..ncol {
                if ref_trop.pressure[j].is_nan() {
                    assert!(got.pressure[j].is_nan(), "mode={mode} cl={cl} col={j} p");
                } else {
                    assert!(
                        (got.pressure[j] - ref_trop.pressure[j]).abs() <= 1e-10,
                        "mode={mode} cl={cl} col={j} p: got={} ref={}",
                        got.pressure[j],
                        ref_trop.pressure[j]
                    );
                }
                if ref_trop.temperature[j].is_nan() {
                    assert!(got.temperature[j].is_nan(), "mode={mode} cl={cl} col={j} t");
                } else if ref_trop.temperature[j].is_infinite() {
                    assert_eq!(
                        got.temperature[j].to_bits(),
                        ref_trop.temperature[j].to_bits(),
                        "mode={mode} cl={cl} col={j} t"
                    );
                } else {
                    assert!(
                        (got.temperature[j] - ref_trop.temperature[j]).abs() <= 1e-10,
                        "mode={mode} cl={cl} col={j} t: got={} ref={}",
                        got.temperature[j],
                        ref_trop.temperature[j]
                    );
                }
                if ref_z[j].is_nan() {
                    assert!(
                        got_z[j].is_nan(),
                        "mode={mode} cl={cl} col={j} z: expected NaN, got {}",
                        got_z[j]
                    );
                } else if ref_z[j].is_infinite() {
                    assert_eq!(
                        got_z[j].to_bits(),
                        ref_z[j].to_bits(),
                        "mode={mode} cl={cl} col={j} z: expected {}, got {}",
                        ref_z[j],
                        got_z[j]
                    );
                } else {
                    assert!(
                        (got_z[j] - ref_z[j]).abs() <= 1e-7 * (1.0 + ref_z[j].abs()),
                        "mode={mode} cl={cl} col={j} z: got={} ref={}",
                        got_z[j],
                        ref_z[j]
                    );
                }
            }
        }
    }
}

#[test]
fn streaming_accumulators_reject_mixed_optional_chunk_presence() {
    let (ak, bk) = build_l20_hybrid();
    let nlev = ak.len() - 1;
    let ncol = 3;
    let (ps, orog, t, q, u, v) = synthetic_profiles(ncol, nlev, 1, &ak, &bk);
    let tc = ThermodynamicConstants::default();
    let mid = nlev / 2;

    let t_bot = slice_chunk(&t, ncol, nlev, 1, mid, nlev);
    let t_top = slice_chunk(&t, ncol, nlev, 1, 0, mid);
    let q_bot = slice_chunk(&q, ncol, nlev, 1, mid, nlev);
    let q_top = slice_chunk(&q, ncol, nlev, 1, 0, mid);
    let u_bot = slice_chunk(&u, ncol, nlev, 1, mid, nlev);
    let u_top = slice_chunk(&u, ncol, nlev, 1, 0, mid);
    let v_bot = slice_chunk(&v, ncol, nlev, 1, mid, nlev);
    let v_top = slice_chunk(&v, ncol, nlev, 1, 0, mid);
    let cc_bot = vec![0.05_f64; ncol * (nlev - mid)];
    let cc_top = vec![0.05_f64; ncol * mid];
    let div_top = vec![1e-5_f64; ncol * mid];
    let div_bot = vec![1e-5_f64; ncol * (nlev - mid)];
    let ug_top = vec![2e-6_f64; ncol * mid];
    let ug_bot = vec![2e-6_f64; ncol * (nlev - mid)];

    // 1. StreamingVerticalVelocityState (hybrid W + Half)
    let mut vv = StreamingVerticalVelocityState::new_hybrid(
        ncol,
        nlev,
        1,
        &ak,
        &bk,
        &ps,
        None,
        VerticalVelocityConfig {
            output: VerticalVelocityOutput::W,
            level_location: LevelLocation::Half,
            skipna: false,
        },
        tc,
    )
    .unwrap();
    vv.update_chunk(&div_top, None, Some(&t_top), None, mid, Some(0), Some(mid))
        .unwrap();
    assert!(matches!(
        vv.update_chunk(
            &div_bot,
            None,
            Some(&t_bot),
            Some(&q_bot),
            nlev - mid,
            Some(mid),
            Some(nlev),
        ),
        Err(FullposError::InvalidArgument(_))
    ));
    assert!(matches!(
        vv.update_chunk(
            &div_bot,
            Some(&ug_bot),
            Some(&t_bot),
            None,
            nlev - mid,
            Some(mid),
            Some(nlev),
        ),
        Err(FullposError::InvalidArgument(_))
    ));
    vv.reset();
    vv.update_chunk(
        &div_top,
        Some(&ug_top),
        Some(&t_top),
        Some(&q_top),
        mid,
        Some(0),
        Some(mid),
    )
    .unwrap();
    assert!(matches!(
        vv.update_chunk(
            &div_bot,
            Some(&ug_bot),
            Some(&t_bot),
            None,
            nlev - mid,
            Some(mid),
            Some(nlev),
        ),
        Err(FullposError::InvalidArgument(_))
    ));

    // 2. StreamingVerticalInterpAccumulator (Ppgeop mode + failed first chunk + ncol == 0 + reset)
    let targets = [85_000.0_f64, 50_000.0];
    let mut interp = StreamingVerticalInterpAccumulator::new_hybrid(
        VerticalStreamInterpMode::Ppgeop { extrapolate: true },
        &ak,
        &bk,
        &ps,
        Some(&orog),
        &targets,
        true,
        targets.len(),
        tc,
        8,
    )
    .unwrap();
    assert!(matches!(
        interp.update_chunk(mid, nlev, &t_bot[..1], Some(&q_bot), ncol, 1),
        Err(FullposError::DimensionMismatch { .. })
    ));
    interp
        .update_chunk(mid, nlev, &t_bot, None, ncol, 1)
        .unwrap();
    assert!(matches!(
        interp.update_chunk(0, mid, &t_top, Some(&q_top), ncol, 1),
        Err(FullposError::InvalidArgument(_))
    ));
    interp.update_chunk(0, mid, &t_top, None, ncol, 1).unwrap();
    let (geop_dry, _) = interp.finalize().unwrap();
    assert_eq!(geop_dry.len(), ncol * targets.len());

    interp.reset();
    interp
        .update_chunk(mid, nlev, &t_bot, Some(&q_bot), ncol, 1)
        .unwrap();
    assert!(matches!(
        interp.update_chunk(0, mid, &t_top, None, ncol, 1),
        Err(FullposError::InvalidArgument(_))
    ));
    interp
        .update_chunk(0, mid, &t_top, Some(&q_top), ncol, 1)
        .unwrap();
    let (geop_moist, _) = interp.finalize().unwrap();
    assert_eq!(geop_moist.len(), ncol * targets.len());

    let mut interp_empty = StreamingVerticalInterpAccumulator::new_hybrid(
        VerticalStreamInterpMode::Ppgeop { extrapolate: true },
        &ak,
        &bk,
        &[],
        None,
        &targets,
        true,
        targets.len(),
        tc,
        8,
    )
    .unwrap();
    interp_empty
        .update_chunk::<f64>(mid, nlev, &[], None, 0, 1)
        .unwrap();
    assert!(matches!(
        interp_empty.update_chunk::<f64>(0, mid, &[], Some(&[]), 0, 1),
        Err(FullposError::InvalidArgument(_))
    ));

    // 3-7. Weather accumulators (None -> Some rejected across chunks)
    let mut fz = StreamingFreezingLevelAccumulator::new_hybrid(
        &ak,
        &bk,
        &ps,
        None,
        273.15,
        FreezingCrossingMode::Highest,
        SubfreezingMode::Surface,
        tc,
        8,
    )
    .unwrap();
    fz.update_chunk(mid, nlev, &t_bot, None, ncol, 1).unwrap();
    assert!(matches!(
        fz.update_chunk(0, mid, &t_top, Some(&q_top), ncol, 1),
        Err(FullposError::InvalidArgument(_))
    ));

    let mut cb =
        StreamingCloudBaseAccumulator::new_hybrid(&ak, &bk, &ps, None, 0.2, 0.5, tc, 8).unwrap();
    cb.update_chunk(mid, nlev, &cc_bot, &t_bot, None, ncol, 1)
        .unwrap();
    assert!(matches!(
        cb.update_chunk(0, mid, &cc_top, &t_top, Some(&q_top), ncol, 1),
        Err(FullposError::InvalidArgument(_))
    ));

    let storm = vec![5.0_f64; ncol];
    let mut srh = StreamingSrhAccumulator::new_hybrid(
        &ak,
        &bk,
        &ps,
        Some(&orog),
        3000.0,
        &storm,
        &storm,
        tc,
        8,
    )
    .unwrap();
    srh.update_chunk(mid, nlev, &u_bot, &v_bot, &t_bot, None, ncol, 1)
        .unwrap();
    assert!(matches!(
        srh.update_chunk(0, mid, &u_top, &v_top, &t_top, Some(&q_top), ncol, 1),
        Err(FullposError::InvalidArgument(_))
    ));

    let mut pt = StreamingPrecipitationTypeAccumulator::new_hybrid_with_options(
        &ak,
        &bk,
        &ps,
        PtypeOptions {
            use_wet_bulb: true,
            top_pressure_pa: 10_000.0,
            constants: Some(&tc),
            ..PtypeOptions::default()
        },
        8,
    )
    .unwrap();
    pt.update_chunk_with_humidity(mid, nlev, &t_bot, None, None, ncol, 1)
        .unwrap();
    assert!(matches!(
        pt.update_chunk_with_humidity(0, mid, &t_top, Some(&q_top), None, ncol, 1),
        Err(FullposError::InvalidArgument(_))
    ));

    let mut trop = StreamingTropopauseAccumulator::new_hybrid_with_options(
        &ak,
        &bk,
        &ps,
        TropopauseOptions {
            mode: 2,
            config: None,
            orography_geopotential: Some(&orog),
            constants: Some(&tc),
        },
        8,
    )
    .unwrap();
    trop.update_chunk_with_humidity(mid, nlev, &t_bot, None, ncol, 1)
        .unwrap();
    assert!(matches!(
        trop.update_chunk_with_humidity(0, mid, &t_top, Some(&q_top), ncol, 1),
        Err(FullposError::InvalidArgument(_))
    ));
}
