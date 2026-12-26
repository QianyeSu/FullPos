use fullpos_vertical::streaming_remap::{
    StreamingConservativeRemapAccumulator, StreamingVerticalInterpAccumulator,
    VerticalStreamInterpMode,
};
use fullpos_vertical::streaming_weather::{
    PtypeOptions, StreamingPrecipitationTypeAccumulator, StreamingTropopauseAccumulator,
    StreamingWindGustAccumulator, TropopauseOptions,
};
use fullpos_vertical::{
    diagnose_precipitation_type_hybrid, diagnose_tropopause_hybrid_with_config,
    diagnose_wind_gust_with_options, mass_streamfunction_hybrid, pressure_ppgeop_with_constants,
    BelowSurfacePolicy, ConservativeRemapConfig, ConservativeRemapMethod, MsfHorizontalMap,
    OutOfBoundsPolicy, StreamingAccumulator, StridedLayout, SurfaceLayout, ThermodynamicConstants,
    TropopauseConfig,
};

fn build_l6_exact_hybrid() -> (Vec<f64>, Vec<f64>) {
    // 6 layers with ps = 100_000 Pa => half pressures [0, 200, 500, 750, 900, 975, 1000] hPa
    // full pressures midpoints: [100, 350, 625, 825, 937.5, 987.5] hPa.
    // Adjust to exact [10000, 25000, 50000, 75000, 85000, 95000] Pa at ps = 100_000!
    // p_half = [0, 20_000, 30_000, 70_000, 80_000, 90_000, 100_000]
    // midpoints: 10000, 25000, 50000, 75000, 85000, 95000!
    let ak = vec![0.0, 20_000.0, 30_000.0, 70_000.0, 80_000.0, 90_000.0, 0.0];
    let bk = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0];
    (ak, bk)
}

fn assert_close_nan(actual: &[f64], expected: &[f64], rtol: f64, atol: f64, ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        if a.is_nan() && e.is_nan() {
            continue;
        }
        assert!(
            a.is_finite() && e.is_finite(),
            "{ctx}[{i}]: NaN/Inf mismatch actual={a} expected={e}"
        );
        let diff = (a - e).abs();
        let tol = atol + rtol * e.abs();
        assert!(
            diff <= tol,
            "{ctx}[{i}]: actual={a} expected={e} diff={diff} > tol={tol}"
        );
    }
}

#[test]
fn ppgeop_exact_level_nan_neighbor_immunity_monolithic_and_streaming() {
    let (ak, bk) = build_l6_exact_hybrid();
    let nlev = ak.len() - 1;
    let ncol = 2;
    let ps = vec![100_000.0; ncol];
    let orog = vec![1000.0; ncol];
    let tc = ThermodynamicConstants::default();

    // Exact target matches full level k=2 (50_000 Pa), while neighbor level k=1 has NaN!
    // Monolithic (orog + bottom-up hydrostatic integration up to finite levels) must
    // preserve exact zfldf at k=2 when all levels >= k=2 (bottom-up k=2..=5) are finite.
    let t = vec![
        // col 0: k=0..1 are top, k=1 is NaN, k=2..5 finite; z at k=2 is finite
        215.0,
        f64::NAN,
        250.0,
        270.0,
        282.0,
        290.0,
        // col 1: all finite reference
        215.0,
        230.0,
        250.0,
        270.0,
        282.0,
        290.0,
    ];
    // Verify layout: pressure_ppgeop takes (ncol, nlev)
    let targets = vec![50_000.0];
    let mono = pressure_ppgeop_with_constants(
        &t, None, ncol, nlev, &ak, &bk, &ps, &orog, &targets, false, &tc,
    )
    .unwrap();
    assert!(
        mono[0].is_finite(),
        "monolithic pressure_ppgeop exact-level hit poisoned by upper NaN: {}",
        mono[0]
    );
    assert!(
        (mono[0] - mono[1]).abs() < 1e-9,
        "exact-level hit should match finite column reference: {} vs {}",
        mono[0],
        mono[1]
    );

    // Check streaming ppgeop with chunk size 1 bottom-up and top-down parity
    for &cl in &[1usize, 2, nlev] {
        let mut acc = StreamingVerticalInterpAccumulator::new_hybrid(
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
        let mut stop = nlev;
        while stop > 0 {
            let start = stop.saturating_sub(cl);
            let mut chunk = Vec::with_capacity(ncol * (stop - start));
            for j in 0..ncol {
                chunk.extend_from_slice(&t[j * nlev + start..j * nlev + stop]);
            }
            acc.update_chunk::<f64>(start, stop, &chunk, None, ncol, 1)
                .unwrap();
            stop = start;
        }
        let (stream_out, _) = acc.finalize().unwrap();
        assert!(
            stream_out[0].is_finite(),
            "streaming ppgeop (cl={cl}) exact-level hit poisoned by NaN: {}",
            stream_out[0]
        );
        assert_close_nan(&stream_out, &mono, 1e-11, 1e-9, "ppgeop exact hit");
    }
}

#[test]
fn wind_gust_exact_950_850_nan_neighbor_immunity() {
    let (ak, bk) = build_l6_exact_hybrid();
    let nlev = ak.len() - 1;
    // level 4 midpoint = 85_000 Pa exact, level 5 midpoint = 95_000 Pa exact
    let ncol = 2;
    let ps = vec![100_000.0; ncol];
    let u10 = vec![6.0; ncol];
    let v10 = vec![2.0; ncol];

    // Col 0: level 3 (75_000 Pa) is NaN (just above 85_000), levels 4 & 5 finite!
    // Col 1: all finite
    let u = vec![
        20.0,
        18.0,
        15.0,
        f64::NAN,
        12.0,
        9.0,
        20.0,
        18.0,
        15.0,
        13.0,
        12.0,
        9.0,
    ];
    let v = vec![
        1.0,
        1.0,
        1.0,
        f64::NAN,
        4.0,
        3.0,
        1.0,
        1.0,
        1.0,
        2.0,
        4.0,
        3.0,
    ];

    let u850_ref = vec![12.0; ncol];
    let v850_ref = vec![4.0; ncol];
    let u950_ref = vec![9.0; ncol];
    let v950_ref = vec![3.0; ncol];
    let mono = diagnose_wind_gust_with_options(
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

    for &cl in &[1usize, 2, nlev] {
        let mut acc =
            StreamingWindGustAccumulator::new_hybrid(&ak, &bk, &ps, &u10, &v10, 0.3, 8).unwrap();
        let mut stop = nlev;
        while stop > 0 {
            let start = stop.saturating_sub(cl);
            let mut uc = Vec::with_capacity(ncol * (stop - start));
            let mut vc = Vec::with_capacity(ncol * (stop - start));
            for j in 0..ncol {
                uc.extend_from_slice(&u[j * nlev + start..j * nlev + stop]);
                vc.extend_from_slice(&v[j * nlev + start..j * nlev + stop]);
            }
            if acc
                .update_chunk::<f64>(start, stop, &uc, &vc, ncol, 1)
                .unwrap()
            {
                break;
            }
            stop = start;
        }
        let got = acc.finalize().unwrap();
        assert!(
            got[0].is_finite(),
            "streaming wind_gust exact 850/950 hit (cl={cl}) poisoned by NaN neighbor: {}",
            got[0]
        );
        assert_close_nan(&got, &mono, 1e-11, 1e-11, "wind_gust exact hit");
    }
}

#[test]
fn mass_streamfunction_exact_level_nan_neighbor_immunity() {
    let ak = vec![0.0, 20_000.0, 60_000.0, 100_000.0];
    let bk = vec![0.0, 0.0, 0.0, 0.0];
    let nlev = 3;
    let ncol = 2;
    let ps = vec![100_000.0; ncol];
    let hmap = MsfHorizontalMap::OneToOne {
        npoints: ncol,
        n_axis: 2,
        axis_coords_deg: vec![-10.0, 10.0],
        bin_of_point: vec![0, 1],
        weight_of_point: vec![1.0, 1.0],
    };
    let tc = ThermodynamicConstants::default();
    let wind = vec![
        // level 0, col 0..2 (col 0 is NaN, col 1 finite)
        f64::NAN,
        1.0,
        // level 1
        2.0,
        2.0,
        // level 2
        3.0,
        3.0,
    ];
    let target = vec![0.0, 40_000.0];
    let out_skip = mass_streamfunction_hybrid(
        &wind,
        1,
        nlev,
        &hmap,
        &ak,
        &bk,
        &ps,
        &target,
        BelowSurfacePolicy::Mask,
        true,
        None,
        &tc,
    )
    .unwrap();
    let out_noskip = mass_streamfunction_hybrid(
        &wind,
        1,
        nlev,
        &hmap,
        &ak,
        &bk,
        &ps,
        &target,
        BelowSurfacePolicy::Mask,
        false,
        None,
        &tc,
    )
    .unwrap();
    assert_eq!(out_skip[0], 0.0);
    assert!(out_skip[1].is_finite() && out_skip[2].is_finite() && out_skip[3].is_finite());
    assert!(
        out_noskip[0].is_nan(),
        "skipna=false bin 0 with NaN level should mask bin"
    );
    assert!(
        out_noskip[1].is_finite() && out_noskip[3].is_finite(),
        "isolated finite bin 1 must remain finite under skipna=false: {out_noskip:?}"
    );
}

#[test]
fn tropopause_streaming_matches_monolithic_with_nan_inside_window() {
    let (ak, bk) = build_l6_exact_hybrid();
    let nlev = ak.len() - 1;
    let ncol = 2;
    let ps = vec![100_000.0; ncol];
    let tc = ThermodynamicConstants::default();
    let mut cfg = TropopauseConfig::default();
    cfg.apply_legacy_overrides(Some(5_000.0), Some(60_000.0), Some(0.002))
        .unwrap();

    // k=1 (25_000 Pa) has NaN inside the [50_00, 60_000] Pa window on col 0!
    // Monolithic returns NaN on col 0 rather than silently skipping NaN.
    let t = vec![
        210.0,
        f64::NAN,
        240.0,
        260.0,
        275.0,
        288.0,
        215.0,
        212.0,
        240.0,
        260.0,
        275.0,
        288.0,
    ];
    for &mode in &[0u8, 2, 4] {
        let mono = diagnose_tropopause_hybrid_with_config(
            &t,
            None,
            ncol,
            nlev,
            &ak,
            &bk,
            &ps,
            None,
            mode,
            Some(&tc),
            &cfg,
        )
        .unwrap();
        assert!(
            mono.temperature[0].is_nan(),
            "mode={mode}: monolithic baseline should surface NaN temperature for col 0"
        );

        for &cl in &[1usize, 2, nlev] {
            let mut acc = StreamingTropopauseAccumulator::new_hybrid_with_options(
                &ak,
                &bk,
                &ps,
                TropopauseOptions {
                    mode,
                    config: Some(cfg),
                    orography_geopotential: None,
                    constants: Some(&tc),
                },
                8,
            )
            .unwrap();
            let mut stop = nlev;
            while stop > 0 {
                let start = stop.saturating_sub(cl);
                let mut chunk = Vec::with_capacity(ncol * (stop - start));
                for j in 0..ncol {
                    chunk.extend_from_slice(&t[j * nlev + start..j * nlev + stop]);
                }
                if acc
                    .update_chunk::<f64>(start, stop, &chunk, ncol, 1)
                    .unwrap()
                {
                    break;
                }
                stop = start;
            }
            let got = acc.finalize().unwrap();
            assert_eq!(
                got.level_index, mono.level_index,
                "mode={mode} cl={cl}: level_index mismatch"
            );
            assert_close_nan(
                &got.pressure,
                &mono.pressure,
                1e-11,
                1e-9,
                "tropopause nan window pressure",
            );
            assert_close_nan(
                &got.temperature,
                &mono.temperature,
                1e-11,
                1e-9,
                "tropopause nan window temperature",
            );
        }
    }
}

#[test]
fn ptype_default_options_match_monolithic_top_to_surface() {
    assert_eq!(PtypeOptions::default().top_pressure_pa, 0.0);

    let (ak, bk) = build_l6_exact_hybrid();
    let nlev = ak.len() - 1;
    let ncol = 2;
    let ps = vec![100_000.0; ncol];
    let tc = ThermodynamicConstants::default();
    // Col 0: warm layer (T > RTT) at k=1 (250 hPa, ABOVE old buggy 300 hPa cutoff!) while lower levels < RTT.
    // Default PtypeOptions must integrate full column down to p_top=0 Pa so monolithic & streaming agree.
    let t = vec![
        265.0, 276.0, 268.0, 269.0, 270.0, 271.0, 265.0, 266.0, 268.0, 269.0, 270.0, 271.0,
    ];
    let precip = vec![1e-4; ncol];
    let mono = diagnose_precipitation_type_hybrid(
        StridedLayout::Full3D(&t),
        None,
        &ak,
        &bk,
        SurfaceLayout::Full2D(&ps),
        None,
        Some(SurfaceLayout::Full2D(&precip)),
        ncol,
        nlev,
        1,
        false,
        0.0,
    )
    .unwrap();
    let mono_f64: Vec<f64> = mono.into_iter().map(|c| c as f64).collect();

    let mut acc = StreamingPrecipitationTypeAccumulator::new_hybrid_with_options(
        &ak,
        &bk,
        &ps,
        PtypeOptions {
            constants: Some(&tc),
            ..PtypeOptions::default()
        },
        8,
    )
    .unwrap();
    for ks in (0..nlev).rev() {
        let mut chunk = Vec::with_capacity(ncol);
        for j in 0..ncol {
            chunk.push(t[j * nlev + ks]);
        }
        if acc
            .update_chunk::<f64>(ks, ks + 1, &chunk, Some(&precip), ncol, 1)
            .unwrap()
        {
            break;
        }
    }
    let got = acc.finalize().unwrap();
    assert_eq!(
        got, mono_f64,
        "streaming ptype with default top_pressure_pa diverged from monolithic"
    );
}

#[test]
fn conservative_remap_streaming_rejects_invalid_and_non_monotonic_pressures() {
    let cfg = ConservativeRemapConfig {
        method: ConservativeRemapMethod::Ppm,
        out_of_bounds: OutOfBoundsPolicy::Nan,
        positive_definite: false,
    };
    let tgt = vec![20_000.0, 60_000.0, 100_000.0];

    // 1. Reversed / non-monotonic 1D source half pressures in constructor -> Err
    let bad_1d = vec![0.0, 60_000.0, 40_000.0, 100_000.0];
    assert!(StreamingConservativeRemapAccumulator::new_pressures(
        1,
        3,
        Some(&bad_1d),
        &tgt,
        true,
        2,
        cfg,
        8
    )
    .is_err());

    // 2. N-D source half pressures with reversal, NaN, negative, zero-width, and cross-cell gap -> Err
    for bad_chunk in [
        vec![0.0, 60_000.0, 40_000.0, 100_000.0], // non-monotonic flip
        vec![0.0, f64::NAN, 50_000.0, 100_000.0], // NaN half level
        vec![-10.0, 20_000.0, 50_000.0, 100_000.0], // negative pressure
        vec![0.0, 50_000.0, 50_000.0, 100_000.0], // zero-thickness cell
    ] {
        let mut acc = StreamingConservativeRemapAccumulator::new_pressures::<f64>(
            1, 3, None, &tgt, true, 2, cfg, 8,
        )
        .unwrap();
        let q = vec![1.0, 2.0, 3.0];
        let mut p_3d = Vec::new();
        for k in 0..3 {
            p_3d.push(bad_chunk[k]);
            p_3d.push(bad_chunk[k + 1]);
        }
        // Pass 1-chunk with contiguous [0, 3] layout: p_half is [k_stop - k_start + 1] = len 4!
        let _ = p_3d;
        let res = acc.update_chunk::<f64, f64>(0, 3, &q, Some(&bad_chunk), false, 1, 1);
        assert!(
            res.is_err(),
            "expected Err for invalid source half-levels {bad_chunk:?}, got Ok"
        );
    }

    // 3. Valid contiguous N-D streaming across chunks (gap check passes) vs discontinuous chunk gap -> Err
    let mut acc_gap = StreamingConservativeRemapAccumulator::new_pressures::<f64>(
        1, 2, None, &tgt, true, 2, cfg, 8,
    )
    .unwrap();
    acc_gap
        .update_chunk::<f64, f64>(0, 1, &[1.0], Some(&[0.0, 40_000.0]), false, 1, 1)
        .unwrap();
    let gap_err =
        acc_gap.update_chunk::<f64, f64>(1, 2, &[2.0], Some(&[45_000.0, 100_000.0]), false, 1, 1);
    assert!(
        gap_err.is_err(),
        "expected Err on discontinuous cell boundary 40_000 vs 45_000"
    );
}
