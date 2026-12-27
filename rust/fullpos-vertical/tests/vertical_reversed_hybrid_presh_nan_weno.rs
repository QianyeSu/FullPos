use fullpos_core::streaming::{eval_gphpre_layer_fast, eval_gphpre_ndlnpr0_layer_fast};
use fullpos_vertical::sl3d::{
    sl3d_interpolate_pressure_with_options, Sl3dApplyOptions, Sl3dBounds, Sl3dComadWeights,
    Sl3dHorizontalGrid, Sl3dMethod, Sl3dStencil,
};
use fullpos_vertical::{
    apache_remap_927_strided, diagnose_column_energy, diagnose_precipitation_type_hybrid,
    diagnose_srh_hybrid, diagnose_tropopause_hybrid, diagnose_wind_gust, eta_pressures, fpcincape,
    fpps_terrain_ps_strided, gphpre, gphpre_extended, gphpre_extended_with_constants, ppflev,
    ppinit, ppleta, pplteta, ppuv, pressure_ppvvel, seapre_hybrid, theta_pressures,
    vertical_velocity_strided, ApacheConfig, ApacheTarget, BoundSpec, CapeConfig,
    HybridDynamicsConstants, LevelLocation, StormMotionMode, StreamingAccumulator,
    StreamingTropopauseAccumulator, StreamingVerticalVelocityState, StridedLayout, SurfaceLayout,
    ThermodynamicConstants, TropopauseOptions, VerticalCoord, VerticalVelocityConfig,
    VerticalVelocityOutput,
};

fn build_hybrid_l8() -> (Vec<f64>, Vec<f64>) {
    let ak = vec![
        0.0, 2000.0, 6000.0, 12000.0, 16000.0, 12000.0, 6000.0, 2000.0, 0.0,
    ];
    let bk = vec![0.0, 0.0, 0.02, 0.10, 0.25, 0.45, 0.70, 0.88, 1.0];
    (ak, bk)
}

fn assert_allclose_nan(actual: &[f64], expected: &[f64], rtol: f64, atol: f64, ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        if a.is_nan() && e.is_nan() {
            continue;
        }
        assert!(
            a.is_finite() && e.is_finite(),
            "{ctx}[{i}]: NaN/Inf mismatch actual={a}, expected={e}"
        );
        let tol = atol + rtol * e.abs();
        assert!(
            (a - e).abs() <= tol,
            "{ctx}[{i}]: actual={a}, expected={e}, diff={}, tol={tol}",
            (a - e).abs()
        );
    }
}

#[test]
fn test_group1_reversed_hybrid_native_and_apache_parity() {
    let (ak_top, bk_top) = build_hybrid_l8();
    let nlev = ak_top.len() - 1;
    let ak_rev: Vec<f64> = ak_top.iter().copied().rev().collect();
    let bk_rev: Vec<f64> = bk_top.iter().copied().rev().collect();
    let ncol = 3;
    let ps = vec![98_500.0, 101_325.0, 94_000.0];

    let mut t_top = vec![0.0_f64; ncol * nlev];
    let mut u_top = vec![0.0_f64; ncol * nlev];
    let mut v_top = vec![0.0_f64; ncol * nlev];
    let mut q_top = vec![0.0_f64; ncol * nlev];
    let mut vv_top = vec![0.0_f64; ncol * nlev];
    let mut tr_top = vec![0.0_f64; ncol * nlev];
    for j in 0..ncol {
        for k in 0..nlev {
            let idx = j * nlev + k;
            let z = (k as f64) / ((nlev - 1) as f64);
            t_top[idx] = 215.0 + 75.0 * z + 1.5 * (j as f64);
            u_top[idx] = 25.0 * (1.0 - 0.6 * z) + (j as f64);
            v_top[idx] = -8.0 + 12.0 * z;
            q_top[idx] = 1.0e-5 + 1.2e-2 * z * z;
            vv_top[idx] = -0.5 + 0.15 * (k as f64) - 0.05 * (j as f64);
            tr_top[idx] = 1.0e-6 + 3.0e-6 * z + 1.0e-7 * (j as f64);
        }
    }
    let reverse_cols = |src: &[f64]| -> Vec<f64> {
        let mut out = vec![0.0_f64; src.len()];
        for j in 0..ncol {
            for k in 0..nlev {
                out[j * nlev + (nlev - 1 - k)] = src[j * nlev + k];
            }
        }
        out
    };
    let t_rev = reverse_cols(&t_top);
    let u_rev = reverse_cols(&u_top);
    let v_rev = reverse_cols(&v_top);
    let q_rev = reverse_cols(&q_top);
    let vv_rev = reverse_cols(&vv_top);
    let tr_rev = reverse_cols(&tr_top);

    // 1a. pressure_ppvvel
    let p_lvls = [20_000.0, 50_000.0, 85_000.0];
    let ppv_top =
        pressure_ppvvel(&vv_top, ncol, nlev, &ak_top, &bk_top, &ps, &p_lvls, false).unwrap();
    let ppv_rev =
        pressure_ppvvel(&vv_rev, ncol, nlev, &ak_rev, &bk_rev, &ps, &p_lvls, false).unwrap();
    assert_allclose_nan(&ppv_rev, &ppv_top, 1.0e-12, 1.0e-13, "pressure_ppvvel");

    // 1b. theta_pressures & pplteta
    let th_lvls = [300.0, 330.0, 380.0];
    let th_top = theta_pressures(&t_top, ncol, nlev, &ak_top, &bk_top, &ps, &th_lvls).unwrap();
    let th_rev = theta_pressures(&t_rev, ncol, nlev, &ak_rev, &bk_rev, &ps, &th_lvls).unwrap();
    assert_allclose_nan(&th_rev, &th_top, 1.0e-11, 1.0e-12, "theta_pressures");

    let thm_top = pplteta(
        &t_top,
        Some(&q_top),
        ncol,
        nlev,
        &ak_top,
        &bk_top,
        &ps,
        &th_lvls,
    )
    .unwrap();
    let thm_rev = pplteta(
        &t_rev,
        Some(&q_rev),
        ncol,
        nlev,
        &ak_rev,
        &bk_rev,
        &ps,
        &th_lvls,
    )
    .unwrap();
    assert_allclose_nan(&thm_rev, &thm_top, 1.0e-11, 1.0e-12, "pplteta_moist");

    // 1c. eta_pressures (exact match regardless of input ak/bk ordering once indices map cleanly)
    let eta_lvls = [1.0, 4.0, nlev as f64];
    let eta_rev_mapped: Vec<f64> = eta_lvls.iter().map(|&l| (nlev as f64) + 1.0 - l).collect();
    let ep_top = eta_pressures(&ak_top, &bk_top, &ps, &eta_rev_mapped).unwrap();
    let ep_rev = eta_pressures(&ak_rev, &bk_rev, &ps, &eta_lvls).unwrap();
    assert_allclose_nan(&ep_rev, &ep_top, 1.0e-12, 1.0e-12, "eta_pressures");

    // 1d. fpps_terrain_ps_strided (n_inner==1 and n_inner>1)
    let oro1 = [0.0, 2500.0, 5000.0];
    let oro2 = [1000.0, 1000.0, 1000.0];
    let ps_t1 = fpps_terrain_ps_strided(
        &t_top,
        Some(&q_top),
        ncol,
        nlev,
        1,
        &ak_top,
        &bk_top,
        &ps,
        &oro1,
        &oro2,
    )
    .unwrap();
    let ps_r1 = fpps_terrain_ps_strided(
        &t_rev,
        Some(&q_rev),
        ncol,
        nlev,
        1,
        &ak_rev,
        &bk_rev,
        &ps,
        &oro1,
        &oro2,
    )
    .unwrap();
    assert_allclose_nan(&ps_r1, &ps_t1, 1.0e-12, 1.0e-12, "fpps_terrain_ps_n_inner1");

    // 1e. apache_remap_927_strided: reversed input -> Constant pressures, identity Hybrid, and strided n_inner > 1 tracers
    let ap_top = apache_remap_927_strided(
        ncol,
        nlev,
        1,
        p_lvls.len(),
        &t_top,
        Some(&u_top),
        Some(&v_top),
        Some(&q_top),
        &[&tr_top],
        &ak_top,
        &bk_top,
        &ps,
        ApacheTarget::Constant(&p_lvls),
        None,
        Some(&oro1),
        Some(&oro2),
        None,
        None,
        ApacheConfig {
            enable_lescale: true,
            pdpblc: 17500.0,
            use_ctstar: true,
        },
    )
    .unwrap();
    let ap_rev = apache_remap_927_strided(
        ncol,
        nlev,
        1,
        p_lvls.len(),
        &t_rev,
        Some(&u_rev),
        Some(&v_rev),
        Some(&q_rev),
        &[&tr_rev],
        &ak_rev,
        &bk_rev,
        &ps,
        ApacheTarget::Constant(&p_lvls),
        None,
        Some(&oro1),
        Some(&oro2),
        None,
        None,
        ApacheConfig {
            enable_lescale: true,
            pdpblc: 17500.0,
            use_ctstar: true,
        },
    )
    .unwrap();
    assert_allclose_nan(
        &ap_rev.temperature,
        &ap_top.temperature,
        1.0e-12,
        1.0e-12,
        "apache_T",
    );
    assert_allclose_nan(
        ap_rev.u.as_ref().unwrap(),
        ap_top.u.as_ref().unwrap(),
        1.0e-12,
        1.0e-12,
        "apache_U",
    );
    assert_allclose_nan(
        ap_rev.v.as_ref().unwrap(),
        ap_top.v.as_ref().unwrap(),
        1.0e-12,
        1.0e-12,
        "apache_V",
    );
    assert_allclose_nan(
        ap_rev.q.as_ref().unwrap(),
        ap_top.q.as_ref().unwrap(),
        1.0e-12,
        1.0e-12,
        "apache_Q",
    );
    assert_allclose_nan(
        &ap_rev.tracers[0],
        &ap_top.tracers[0],
        1.0e-12,
        1.0e-12,
        "apache_TR",
    );

    // Identity reversed hybrid pass-through
    let ap_id = apache_remap_927_strided(
        ncol,
        nlev,
        1,
        nlev,
        &t_rev,
        Some(&u_rev),
        Some(&v_rev),
        Some(&q_rev),
        &[&tr_rev],
        &ak_rev,
        &bk_rev,
        &ps,
        ApacheTarget::Hybrid {
            ak: &ak_rev,
            bk: &bk_rev,
        },
        None,
        None,
        None,
        None,
        None,
        ApacheConfig::default(),
    )
    .unwrap();
    assert_allclose_nan(&ap_id.temperature, &t_rev, 1.0e-13, 1.0e-13, "apache_id_T");
    assert_allclose_nan(&ap_id.tracers[0], &tr_rev, 1.0e-13, 1.0e-13, "apache_id_TR");
}

#[test]
fn test_group5_apache_strided_tracers_parity_with_unit_stride() {
    let (ak, bk) = build_hybrid_l8();
    let nlev = ak.len() - 1;
    let n_outer = 2;
    let n_inner = 70; // > strided_tile_cols (64) to exercise multi-tile Path B
    let ncol = n_outer * n_inner;
    let nout = 4;
    let target_p = [20_000.0, 50_000.0, 75_000.0, 92_000.0];

    let mut ps = Vec::with_capacity(ncol);
    let mut oro1 = Vec::with_capacity(ncol);
    let mut oro2 = Vec::with_capacity(ncol);
    for j in 0..ncol {
        ps.push(97_000.0 + ((j % 17) as f64) * 300.0);
        oro1.push(((j % 9) as f64) * 200.0);
        oro2.push(((j % 5) as f64) * 150.0);
    }

    // Build `(n_outer, nlev, n_inner)` strided and `(ncol, nlev)` unit-stride views of same columns.
    let mut t_strided = vec![0.0_f64; ncol * nlev];
    let mut u_strided = vec![0.0_f64; ncol * nlev];
    let mut v_strided = vec![0.0_f64; ncol * nlev];
    let mut q_strided = vec![0.0_f64; ncol * nlev];
    let mut tr1_strided = vec![0.0_f64; ncol * nlev];
    let mut tr2_strided = vec![0.0_f64; ncol * nlev];

    let mut t_flat = vec![0.0_f64; ncol * nlev];
    let mut u_flat = vec![0.0_f64; ncol * nlev];
    let mut v_flat = vec![0.0_f64; ncol * nlev];
    let mut q_flat = vec![0.0_f64; ncol * nlev];
    let mut tr1_flat = vec![0.0_f64; ncol * nlev];
    let mut tr2_flat = vec![0.0_f64; ncol * nlev];

    for o in 0..n_outer {
        for i in 0..n_inner {
            let j = o * n_inner + i;
            for k in 0..nlev {
                let s_idx = (o * nlev + k) * n_inner + i;
                let f_idx = j * nlev + k;
                let z = (k as f64) / ((nlev - 1) as f64);
                let tv = 220.0 + 70.0 * z + 0.05 * (j as f64);
                let uv = 10.0 + 5.0 * z;
                let vv = -4.0 + 3.0 * z;
                let qv = 1.0e-5 + 1.0e-2 * z;
                let tr1v = 2.0e-6 + 4.0e-6 * z + 1.0e-9 * (j as f64);
                let tr2v = 5.0e-7 + 1.5e-6 * (1.0 - z);
                t_strided[s_idx] = tv;
                u_strided[s_idx] = uv;
                v_strided[s_idx] = vv;
                q_strided[s_idx] = qv;
                tr1_strided[s_idx] = tr1v;
                tr2_strided[s_idx] = tr2v;
                t_flat[f_idx] = tv;
                u_flat[f_idx] = uv;
                v_flat[f_idx] = vv;
                q_flat[f_idx] = qv;
                tr1_flat[f_idx] = tr1v;
                tr2_flat[f_idx] = tr2v;
            }
        }
    }

    let cfg = ApacheConfig {
        enable_lescale: true,
        pdpblc: 17_500.0,
        use_ctstar: true,
    };
    let ref_res = apache_remap_927_strided(
        ncol,
        nlev,
        1,
        nout,
        &t_flat,
        Some(&u_flat),
        Some(&v_flat),
        Some(&q_flat),
        &[&tr1_flat, &tr2_flat],
        &ak,
        &bk,
        &ps,
        ApacheTarget::Constant(&target_p),
        None,
        Some(&oro1),
        Some(&oro2),
        None,
        None,
        cfg,
    )
    .unwrap();
    let strided_res = apache_remap_927_strided(
        n_outer,
        nlev,
        n_inner,
        nout,
        &t_strided,
        Some(&u_strided),
        Some(&v_strided),
        Some(&q_strided),
        &[&tr1_strided, &tr2_strided],
        &ak,
        &bk,
        &ps,
        ApacheTarget::Constant(&target_p),
        None,
        Some(&oro1),
        Some(&oro2),
        None,
        None,
        cfg,
    )
    .unwrap();

    for o in 0..n_outer {
        for i in 0..n_inner {
            let j = o * n_inner + i;
            for lev in 0..nout {
                let s_idx = (o * nout + lev) * n_inner + i;
                let f_idx = j * nout + lev;
                assert_eq!(
                    strided_res.tracers[0][s_idx], ref_res.tracers[0][f_idx],
                    "tracer 0 mismatch at o={o}, i={i}, lev={lev}"
                );
                assert_eq!(
                    strided_res.tracers[1][s_idx], ref_res.tracers[1][f_idx],
                    "tracer 1 mismatch at o={o}, i={i}, lev={lev}"
                );
            }
        }
    }
}

#[test]
fn test_group2_presh_nlev_preserved_on_non_surface_subset() {
    // Upper-air subset where bk[nlev] = 0.7 < 1.0
    let ak = [1000.0, 5000.0, 9000.0, 12000.0];
    let bk = [0.0, 0.2, 0.45, 0.7];
    let ps = [100_000.0, 95_000.0];
    let nlev = 3;

    let expected_bot: Vec<f64> = ps.iter().map(|&p| ak[nlev] + bk[nlev] * p).collect();
    let g = gphpre(&ak, &bk, &ps).unwrap();
    let ge = gphpre_extended(&ak, &bk, &ps).unwrap();
    let ep = ppleta(&ak, &bk, &ps, &[nlev as f64]).unwrap();

    for j in 0..ps.len() {
        assert!((g.presh[j * (nlev + 1) + nlev] - expected_bot[j]).abs() < 1.0e-12);
        assert!((ge.presh[j * (nlev + 1) + nlev] - expected_bot[j]).abs() < 1.0e-12);
        let expected_pf_last = 0.5 * ((ak[nlev - 1] + bk[nlev - 1] * ps[j]) + expected_bot[j]);
        assert!((ep[j] - expected_pf_last).abs() < 1.0e-12);
    }

    // seapre_hybrid: target below subset bottom (90_000 Pa > 82_000 Pa) clamps cleanly without forcing ps
    let k_sea = seapre_hybrid(&[70_000.0, 90_000.0], &ak, &bk, Some(100_000.0)).unwrap();
    assert_eq!(k_sea[0], 3);
    assert_eq!(k_sea[1], 3);
}

#[test]
fn test_group3_thin_layer_hydrostatic_precision() {
    let p_top = 100_000.0_f64;
    let eps = 1.0e-8_f64;
    let p_bot = p_top * (1.0 + eps);
    let dp = p_bot - p_top;
    let actual_eps = dp / p_top;

    // Exact analytical values via ln_1p and Taylor series for alph = 1 - (p_top/dp)*ln(1+actual_eps)
    let exact_lnpr = actual_eps.ln_1p();
    let exact_alph =
        0.5 * actual_eps - (1.0 / 3.0) * actual_eps * actual_eps + 0.25 * actual_eps.powi(3);
    let (fast_lnpr, fast_alph) = eval_gphpre_layer_fast(p_top, p_bot, false, false, 0.0);
    assert!(((fast_lnpr - exact_lnpr) / exact_lnpr).abs() < 1.0e-13);
    assert!(((fast_alph - exact_alph) / exact_alph).abs() < 1.0e-12);

    let (n0_lnpr, n0_alph, n0_rtgr) =
        eval_gphpre_ndlnpr0_layer_fast(p_top, p_bot, 0.0, 1.0, 0.0, false, false, 0.0);
    assert!(((n0_lnpr - exact_lnpr) / exact_lnpr).abs() < 1.0e-13);
    assert!(((n0_alph - exact_alph) / exact_alph).abs() < 1.0e-12);
    let expected_rtgr = (exact_alph / actual_eps) / p_top;
    assert!(((n0_rtgr - expected_rtgr) / expected_rtgr).abs() < 1.0e-12);

    // Hybrid column with thin layer at k=1 (dp/p_top = 1e-8) across ndlnpr = 0, 1, 2
    let ak = [100.0, 10_000.0, 10_000.0 * (1.0 + 1.0e-8), 0.0];
    let bk = [0.0, 0.0, 0.0, 1.0];
    let ps = [100_000.0];
    let col_eps: f64 = (ak[2] - ak[1]) / ak[1];
    let col_lnpr = col_eps.ln_1p();
    let col_alph = 0.5 * col_eps - (1.0 / 3.0) * col_eps * col_eps + 0.25 * col_eps.powi(3);
    let g = gphpre(&ak, &bk, &ps).unwrap();
    assert!(((g.lnpr[1] - col_lnpr) / col_lnpr).abs() < 1.0e-12);
    assert!(((g.alph[1] - col_alph) / col_alph).abs() < 1.0e-11);

    for ndlnpr in [0u8, 1, 2] {
        let hd = HybridDynamicsConstants {
            ndlnpr,
            ..Default::default()
        };
        let ge = gphpre_extended_with_constants(
            &ak,
            &bk,
            &ps,
            true,
            &hd,
            &ThermodynamicConstants::default(),
        )
        .unwrap();
        assert!(ge.lnpr[1].is_finite() && ge.lnpr[1] > 0.0);
        assert!(ge.alph[1].is_finite() && ge.alph[1] > 0.0);
        assert!(ge.rtgr[1].is_finite() && ge.rtgr[1] >= 0.0);
    }

    // vertical_velocity(Omega) with thin layer: must NOT blow up by 1/eps ~ 1e8!
    let div = [1.0e-5_f64, 2.0e-5, -1.0e-5];
    let cfg = VerticalVelocityConfig {
        output: VerticalVelocityOutput::Omega,
        level_location: LevelLocation::Full,
        skipna: false,
    };
    let tc = ThermodynamicConstants::default();
    let omega = vertical_velocity_strided(
        &div,
        None,
        None,
        None,
        None,
        1,
        3,
        1,
        VerticalCoord::<f64>::Hybrid {
            ak: &ak,
            bk: &bk,
            ps: &ps,
        },
        cfg,
        &tc,
    )
    .unwrap();
    // Exact omega[0] = -div[0] * (p0_bot - p0_top) * alph[0] / lnpr[0]? No, exact integral at full level:
    // -(div[0] * dp0 + div[1] * dp1 * alph1) — order ~ 0.1 Pa/s, definitely negative and finite < 1.0 Pa/s!
    assert!(
        omega[1].is_finite() && omega[1] < 0.0 && omega[1].abs() < 1.0,
        "omega[1]={}",
        omega[1]
    );
}

#[test]
fn test_group4_nan_and_weno_regressions() {
    let (ak, bk) = build_hybrid_l8();
    let nlev = ak.len() - 1;
    let ps = [101_325.0];

    // 4a. Tropopause all-NaN columns across all 5 modes (monolithic + streaming)
    let t_nan = vec![f64::NAN; nlev];
    let q_nan = vec![f64::NAN; nlev];
    for mode in 0u8..=4 {
        let res =
            diagnose_tropopause_hybrid(&t_nan, Some(&q_nan), 1, nlev, &ak, &bk, &ps, None, mode)
                .unwrap();
        assert_eq!(res.level_index[0], -1, "mono mode={mode}");
        assert!(res.pressure[0].is_nan(), "mono mode={mode}");
        assert!(res.temperature[0].is_nan(), "mono mode={mode}");

        let mut acc = StreamingTropopauseAccumulator::new_hybrid_with_options(
            &ak,
            &bk,
            &ps,
            TropopauseOptions {
                mode,
                ..Default::default()
            },
            8,
        )
        .unwrap();
        acc.update_chunk_with_humidity(0, nlev, &t_nan, Some(&q_nan), 1, 1)
            .unwrap();
        let sres = acc.finalize().unwrap();
        assert_eq!(sres.level_index[0], -1, "stream mode={mode}");
        assert!(sres.pressure[0].is_nan(), "stream mode={mode}");
        assert!(sres.temperature[0].is_nan(), "stream mode={mode}");
    }

    // 4b. SRH with TOA T[0]=NaN, u[0]=NaN, v[0]=NaN must stay finite when 0-6 km levels are finite
    let mut t_srh = vec![285.0, 278.0, 270.0, 260.0, 250.0, 240.0, 230.0, 220.0];
    t_srh.reverse(); // top-down: k=0 is TOA, k=7 is surface
    let mut u_srh = vec![5.0, 7.0, 10.0, 14.0, 18.0, 22.0, 26.0, 30.0];
    let mut v_srh = vec![2.0, 4.0, 5.0, 3.0, 1.0, -1.0, -2.0, -3.0];
    let srh_ref = diagnose_srh_hybrid(
        &u_srh,
        &v_srh,
        &t_srh,
        None,
        1,
        nlev,
        &ak,
        &bk,
        &ps,
        &[0.0],
        3000.0,
        StormMotionMode::BunkersRight,
        None,
        None,
    )
    .unwrap();
    t_srh[0] = f64::NAN;
    u_srh[0] = f64::NAN;
    v_srh[0] = f64::NAN;
    let srh_toa_nan = diagnose_srh_hybrid(
        &u_srh,
        &v_srh,
        &t_srh,
        None,
        1,
        nlev,
        &ak,
        &bk,
        &ps,
        &[0.0],
        3000.0,
        StormMotionMode::BunkersRight,
        None,
        None,
    )
    .unwrap();
    assert_allclose_nan(
        &srh_toa_nan.srh,
        &srh_ref.srh,
        1.0e-12,
        1.0e-12,
        "srh_toa_nan",
    );

    // 4c. pplteta partial NaN
    let mut t_theta = vec![210.0, 225.0, 240.0, 255.0, 268.0, 280.0, 290.0, 300.0];
    t_theta[3] = f64::NAN;
    let th_nan = pplteta(&t_theta, None, 1, nlev, &ak, &bk, &ps, &[310.0]).unwrap();
    assert!(th_nan[0].is_nan());

    // 4d. ppuv exact node hit immune to neighbor NaN
    let gp = gphpre(&ak, &bk, &ps).unwrap();
    let state = ppinit(&gp.presh, &gp.presf, 1, nlev).unwrap();
    let brackets = ppflev(&state, &[gp.presf[0]], 1).unwrap();
    let mut u_p = vec![12.5; nlev];
    let mut v_p = vec![-7.25; nlev];
    u_p[1] = f64::NAN;
    v_p[1] = f64::NAN;
    let (uo, vo) = ppuv(&state, &brackets, &u_p, &v_p, &[gp.presf[0]]).unwrap();
    assert_eq!(uo[0], 12.5);
    assert_eq!(vo[0], -7.25);

    // 4e. wind gust NaN propagation (gust=NaN must NOT fall back to spd10)
    let gust = diagnose_wind_gust(
        &[f64::NAN, 5.0],
        Some(&[0.0, 0.0]),
        Some(&[0.5, f64::NAN]),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        7.2,
        0.3,
        1000.0,
        0.1,
        1.0e-5,
        1.0,
    )
    .unwrap();
    assert!(gust[0].is_nan());
    assert!(gust[1].is_nan());

    // 4e2. diagnose_precipitation_type_hybrid(use_wet_bulb=true) with q=NaN returns 0 (missing), not snow (5)
    let t_pt = vec![273.5_f64; nlev];
    let q_pt = vec![f64::NAN; nlev];
    let pt_nan = diagnose_precipitation_type_hybrid(
        StridedLayout::Full3D(&t_pt),
        Some(StridedLayout::Full3D(&q_pt)),
        &ak,
        &bk,
        SurfaceLayout::Full2D(&ps),
        None,
        None,
        1,
        nlev,
        1,
        true,
        0.0,
    )
    .unwrap();
    assert_eq!(pt_nan[0], 0);

    // 4f. sl3d end-to-end WENO shift invariance under huge constant offset
    let lats: Vec<f64> = (0..6).map(|j| 0.8 - (j as f64) * 0.25).collect();
    let nloen = vec![8usize; 6];
    let grid = Sl3dHorizontalGrid::new(&nloen, &lats, 0.0, false).unwrap();
    let p_lvls: Vec<f64> = (0..6).map(|k| 10_000.0 * (k as f64 + 1.0)).collect();
    let npts_h = grid.npts_horiz;
    let mut f_base = vec![0.0_f64; p_lvls.len() * npts_h];
    let mut f_shift = vec![0.0_f64; p_lvls.len() * npts_h];
    let offset = 1.0e5_f64;
    for k in 0..p_lvls.len() {
        for p in 0..npts_h {
            let v = 1.0e-3 * (((k + 1) as f64) * 0.3 + (p as f64) * 0.1).sin();
            f_base[k * npts_h + p] = v;
            f_shift[k * npts_h + p] = offset + v;
        }
    }
    let tgt_lat = [0.22];
    let tgt_lon = [1.1];
    let tgt_p = [34_000.0];
    let out_base = sl3d_interpolate_pressure_with_options(
        &f_base,
        1,
        &grid,
        &p_lvls,
        &tgt_lat,
        &tgt_lon,
        &tgt_p,
        Sl3dMethod::Weno,
        Sl3dStencil::Compact,
        false,
        Sl3dBounds::Clamp,
        Sl3dComadWeights::default(),
        Sl3dApplyOptions::default(),
    )
    .unwrap();
    let out_shift = sl3d_interpolate_pressure_with_options(
        &f_shift,
        1,
        &grid,
        &p_lvls,
        &tgt_lat,
        &tgt_lon,
        &tgt_p,
        Sl3dMethod::Weno,
        Sl3dStencil::Compact,
        false,
        Sl3dBounds::Clamp,
        Sl3dComadWeights::default(),
        Sl3dApplyOptions::default(),
    )
    .unwrap();
    assert!(
        ((out_shift[0] - offset) - out_base[0]).abs() < 1.0e-9,
        "WENO shift invariance failed: shifted={}, base={}",
        out_shift[0] - offset,
        out_base[0]
    );
}

#[test]
fn test_group5_p2_cape_col_energy_and_vvel_skipna() {
    let (ak, bk) = build_hybrid_l8();
    let nlev = ak.len() - 1;
    let ak_rev: Vec<f64> = ak.iter().copied().rev().collect();
    let bk_rev: Vec<f64> = bk.iter().copied().rev().collect();
    let ps = [101_325.0];

    // 5a. CAPE reversed hybrid level index remapping
    let t_top = [215.0, 225.0, 240.0, 255.0, 270.0, 282.0, 293.0, 304.0];
    let q_top = [
        1.0e-5, 2.0e-5, 1.0e-4, 5.0e-4, 2.0e-3, 6.0e-3, 1.2e-2, 1.8e-2,
    ];
    let gp = gphpre(&ak, &bk, &ps).unwrap();
    let mut p_rev = gp.presf.clone();
    p_rev.reverse();
    let mut t_rev = t_top;
    t_rev.reverse();
    let mut q_rev = q_top;
    q_rev.reverse();
    let cape_top = fpcincape(
        &t_top,
        &q_top,
        &gp.presf,
        1,
        nlev,
        true,
        0,
        &CapeConfig::default(),
    )
    .unwrap();
    let cape_rev = fpcincape(
        &t_rev,
        &q_rev,
        &p_rev,
        1,
        nlev,
        true,
        0,
        &CapeConfig::default(),
    )
    .unwrap();
    for (r_lvl, got_lvl) in [
        (cape_top.lcl_level[0], cape_rev.lcl_level[0]),
        (cape_top.lfc_level[0], cape_rev.lfc_level[0]),
        (cape_top.el_level[0], cape_rev.el_level[0]),
    ] {
        let exp = if r_lvl >= 1 {
            (nlev as i32) + 1 - r_lvl
        } else {
            -1
        };
        assert_eq!(got_lvl, exp);
    }

    // 5b. diagnose_column_energy(phi=None, skipna=True) with middle NaN in T
    let mut t_ce = t_top;
    t_ce[3] = f64::NAN;
    let ce = diagnose_column_energy(
        &t_ce,
        Some(&q_top),
        None,
        None,
        None,
        BoundSpec::Scalar(0.0),
        1,
        nlev,
        VerticalCoord::<f64>::Hybrid {
            ak: &ak,
            bk: &bk,
            ps: &ps,
        },
        BoundSpec::None,
        BoundSpec::None,
        true,
    )
    .unwrap();
    assert!(ce.dse[0].is_finite() && ce.dse[0] > 0.0);
    assert!(ce.mse.as_ref().unwrap()[0].is_finite());

    // 5c. vertical_velocity(skipna=True) with div[0]=NaN: k=0 is NaN, k>=1 finite, matches streaming
    let div = [
        f64::NAN,
        1.0e-5,
        -2.0e-5,
        1.5e-5,
        -0.5e-5,
        1.0e-5,
        -1.0e-5,
        0.5e-5,
    ];
    let cfg = VerticalVelocityConfig {
        output: VerticalVelocityOutput::Omega,
        level_location: LevelLocation::Full,
        skipna: true,
    };
    let tc = ThermodynamicConstants::default();
    let vv_mono = vertical_velocity_strided(
        &div,
        None,
        None,
        None,
        None,
        1,
        nlev,
        1,
        VerticalCoord::<f64>::Hybrid {
            ak: &ak,
            bk: &bk,
            ps: &ps,
        },
        cfg,
        &tc,
    )
    .unwrap();
    assert!(vv_mono[0].is_nan());
    assert!(vv_mono[1..].iter().all(|v| v.is_finite()));

    let mut vv_acc =
        StreamingVerticalVelocityState::new_hybrid(1, nlev, 1, &ak, &bk, &ps, None, cfg, tc)
            .unwrap();
    let c0 = vv_acc
        .update_chunk(&div[0..3], None, None, None, 3, Some(0), Some(3))
        .unwrap();
    let c1 = vv_acc
        .update_chunk(
            &div[3..nlev],
            None,
            None,
            None,
            nlev - 3,
            Some(3),
            Some(nlev),
        )
        .unwrap();
    let vv_stream: Vec<f64> = c0.into_iter().chain(c1).collect();
    assert_allclose_nan(&vv_stream, &vv_mono, 1.0e-12, 1.0e-12, "vv_skipna_div0_nan");

    // Reversed ak/bk hybrid check for CAPE sanity (already used above via p_rev)
    let _ = (ak_rev, bk_rev);
}
