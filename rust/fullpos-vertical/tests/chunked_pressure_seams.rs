use fullpos_core::FullposError;
use fullpos_vertical::column_integral::BoundSpec;
use fullpos_vertical::constants::ThermodynamicConstants;
use fullpos_vertical::stream_state::{MergeableAccumulator, StreamDirection, StreamingAccumulator};
use fullpos_vertical::streaming_budget::{BudgetConfig, StreamingBudgetAccumulator};
use fullpos_vertical::streaming_column::{
    StreamingColumnIntegralAccumulator, StreamingColumnIntegralMode, StreamingColumnIntegralOutput,
};

fn assert_invalid_arg<T: std::fmt::Debug>(res: fullpos_core::Result<T>, label: &str) {
    match res {
        Err(FullposError::InvalidArgument(_)) => {}
        other => panic!("{label}: expected Err(InvalidArgument), got {other:?}"),
    }
}

fn assert_close_slice(actual: &[f64], expected: &[f64], tol: f64, label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (j, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        let bound = tol + tol * e.abs();
        assert!(
            (a - e).abs() <= bound,
            "{label}[{j}]: actual={a}, expected={e}, diff={}, bound={bound}",
            (a - e).abs()
        );
    }
}

fn extract_generic(out: StreamingColumnIntegralOutput) -> Vec<f64> {
    match out {
        StreamingColumnIntegralOutput::Generic(v) => v,
        other => panic!("expected Generic output, got {other:?}"),
    }
}

fn slice_strided<T: Copy>(
    data: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    k_start: usize,
    k_stop: usize,
) -> Vec<T> {
    let cl = k_stop - k_start;
    let mut out = Vec::with_capacity(n_outer * cl * n_inner);
    for o in 0..n_outer {
        for k in k_start..k_stop {
            let off = (o * nlev + k) * n_inner;
            out.extend_from_slice(&data[off..off + n_inner]);
        }
    }
    out
}

#[test]
fn test_full_pressure_chunked_rejects_negative_nonmono_and_cross_chunk_inversions() {
    let tc = ThermodynamicConstants::default();
    let mode = StreamingColumnIntegralMode::Generic {
        divide_by_g: true,
        skipna: false,
    };

    // Valid 4-level ascending pressure grid: [10000, 30000, 70000, 100000] Pa
    let p_valid_1d = [10_000.0_f64, 30_000.0, 70_000.0, 100_000.0];
    let n_outer = 2;
    let n_inner = 3;
    let ncol = n_outer * n_inner;
    let nlev = 4;

    // Build 3D strided values and pressures (n_outer, nlev, n_inner)
    let mut vals_3d = vec![0.0_f64; ncol * nlev];
    let mut p_3d = vec![0.0_f64; ncol * nlev];
    for o in 0..n_outer {
        for k in 0..nlev {
            for i in 0..n_inner {
                let col = o * n_inner + i;
                let idx = (o * nlev + k) * n_inner + i;
                vals_3d[idx] = 1.5 + 0.25 * (col as f64) + 0.1 * (k as f64);
                p_3d[idx] = p_valid_1d[k] + (col as f64) * 50.0;
            }
        }
    }

    for &direction in &[StreamDirection::TopDown, StreamDirection::BottomUp] {
        // Compute full-column reference with FullPressures1D for 1D tests
        let mut ref_1d_acc = StreamingColumnIntegralAccumulator::new_full_pressure_1d(
            mode,
            ncol,
            &p_valid_1d,
            None,
            None,
            BoundSpec::None,
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap();
        ref_1d_acc
            .update_scalar_chunk::<f64, f64>(0, nlev, &vals_3d, None, true, n_outer, n_inner)
            .unwrap();
        let ref_1d = extract_generic(ref_1d_acc.finalize().unwrap());

        // 1. Negative pressure (1D f64)
        let mut acc = StreamingColumnIntegralAccumulator::new_full_pressure_chunked(
            mode,
            ncol,
            nlev,
            direction,
            None,
            None,
            BoundSpec::None,
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap();
        let (k0, k1) = match direction {
            StreamDirection::TopDown => (0, 2),
            StreamDirection::BottomUp => (2, 4),
        };
        let v_c0 = slice_strided(&vals_3d, n_outer, nlev, n_inner, k0, k1);
        let p_neg = [-500.0_f64, 30_000.0];
        assert_invalid_arg(
            acc.update_scalar_chunk(k0, k1, &v_c0, Some(&p_neg), true, n_outer, n_inner),
            "full_pressure negative 1D",
        );
        assert_eq!(acc.levels_accumulated(), 0);

        // 2. Intra-chunk non-monotonic (equal values)
        let p_eq = [30_000.0_f64, 30_000.0];
        assert_invalid_arg(
            acc.update_scalar_chunk(k0, k1, &v_c0, Some(&p_eq), true, n_outer, n_inner),
            "full_pressure equal 1D",
        );
        assert_eq!(acc.levels_accumulated(), 0);

        // 3. Feed valid first chunk, then reject cross-chunk inverted second chunk, then feed valid second chunk (atomicity!)
        acc.update_scalar_chunk(
            k0,
            k1,
            &v_c0,
            Some(&p_valid_1d[k0..k1]),
            true,
            n_outer,
            n_inner,
        )
        .unwrap();
        assert_eq!(acc.levels_accumulated(), 2);

        let (k2, k3) = match direction {
            StreamDirection::TopDown => (2, 4),
            StreamDirection::BottomUp => (0, 2),
        };
        let v_c1 = slice_strided(&vals_3d, n_outer, nlev, n_inner, k2, k3);
        let p_cross_inv = match direction {
            StreamDirection::TopDown => [20_000.0_f64, 100_000.0],
            StreamDirection::BottomUp => [10_000.0_f64, 80_000.0],
        };
        assert_invalid_arg(
            acc.update_scalar_chunk(k2, k3, &v_c1, Some(&p_cross_inv), true, n_outer, n_inner),
            "full_pressure cross-chunk inverted 1D",
        );
        assert_eq!(acc.levels_accumulated(), 2);

        // Now feed valid second chunk -> must succeed and match full-column reference!
        acc.update_scalar_chunk(
            k2,
            k3,
            &v_c1,
            Some(&p_valid_1d[k2..k3]),
            true,
            n_outer,
            n_inner,
        )
        .unwrap();
        let out_1d = extract_generic(acc.finalize().unwrap());
        assert_close_slice(&out_1d, &ref_1d, 1e-10, "full_pressure 1D atomic recovery");

        // 4. Strided 3D f32 test: intra-chunk reversal, cross-chunk inversion, and atomic recovery
        let mut ref_3d_acc = StreamingColumnIntegralAccumulator::new_full_pressure_chunked(
            mode,
            ncol,
            nlev,
            direction,
            None,
            None,
            BoundSpec::None,
            BoundSpec::None,
            tc,
            4,
        )
        .unwrap();
        let vals_f32: Vec<f32> = vals_3d.iter().map(|&x| x as f32).collect();
        let p_3d_f32: Vec<f32> = p_3d.iter().map(|&x| x as f32).collect();
        ref_3d_acc
            .update_scalar_chunk(0, nlev, &vals_f32, Some(&p_3d_f32), false, n_outer, n_inner)
            .unwrap();
        let ref_3d = extract_generic(ref_3d_acc.finalize().unwrap());

        let mut acc3d = StreamingColumnIntegralAccumulator::new_full_pressure_chunked(
            mode,
            ncol,
            nlev,
            direction,
            None,
            None,
            BoundSpec::None,
            BoundSpec::None,
            tc,
            4,
        )
        .unwrap();
        let v_c0_32 = slice_strided(&vals_f32, n_outer, nlev, n_inner, k0, k1);
        let p_c0_32 = slice_strided(&p_3d_f32, n_outer, nlev, n_inner, k0, k1);
        acc3d
            .update_scalar_chunk(k0, k1, &v_c0_32, Some(&p_c0_32), false, n_outer, n_inner)
            .unwrap();

        let v_c1_32 = slice_strided(&vals_f32, n_outer, nlev, n_inner, k2, k3);
        let p_c1_32 = slice_strided(&p_3d_f32, n_outer, nlev, n_inner, k2, k3);
        let mut p_c1_bad = p_c1_32.clone();
        // Invert a single column in the strided 3D chunk
        match direction {
            StreamDirection::TopDown => {
                // First level of chunk [2, 4) for (o=1, i=2) set below chunk 0's level 1
                p_c1_bad[2 * n_inner + 2] = 15_000.0;
            }
            StreamDirection::BottomUp => {
                // Last level of chunk [0, 2) for (o=1, i=2) set above chunk 0's level 2
                p_c1_bad[3 * n_inner + 2] = 95_000.0;
            }
        }
        assert_invalid_arg(
            acc3d.update_scalar_chunk(k2, k3, &v_c1_32, Some(&p_c1_bad), false, n_outer, n_inner),
            "full_pressure 3D f32 cross-chunk inversion",
        );
        assert_eq!(acc3d.levels_accumulated(), 2);

        // Feed valid second chunk -> must match reference bit-for-bit
        acc3d
            .update_scalar_chunk(k2, k3, &v_c1_32, Some(&p_c1_32), false, n_outer, n_inner)
            .unwrap();
        let out_3d = extract_generic(acc3d.finalize().unwrap());
        assert_close_slice(
            &out_3d,
            &ref_3d,
            1e-10,
            "full_pressure 3D f32 atomic recovery",
        );
    }
}

#[test]
fn test_full_pressure_chunked_nan_gaps_empty_grid_reset_and_memory() {
    let tc = ThermodynamicConstants::default();
    let mode_skip = StreamingColumnIntegralMode::Generic {
        divide_by_g: true,
        skipna: true,
    };

    // 1. NaN-gapped column: valid gap passes; inversion across NaN gap fails
    let mut acc = StreamingColumnIntegralAccumulator::new_full_pressure_chunked(
        mode_skip,
        1,
        5,
        StreamDirection::TopDown,
        None,
        None,
        BoundSpec::None,
        BoundSpec::None,
        tc,
        8,
    )
    .unwrap();
    acc.update_scalar_chunk(0, 2, &[1.0, 2.0], Some(&[10_000.0, f64::NAN]), true, 1, 1)
        .unwrap();
    acc.update_scalar_chunk(2, 4, &[3.0, 4.0], Some(&[f64::NAN, 50_000.0]), true, 1, 1)
        .unwrap();
    // Now direction is ascending (10000 -> 50000); feeding 40000 must fail
    assert_invalid_arg(
        acc.update_scalar_chunk(4, 5, &[5.0], Some(&[40_000.0]), true, 1, 1),
        "full_pressure inversion after NaN gap",
    );
    // Feeding 90000 succeeds
    acc.update_scalar_chunk(4, 5, &[5.0], Some(&[90_000.0]), true, 1, 1)
        .unwrap();
    let res = extract_generic(acc.finalize().unwrap());
    assert!(res[0].is_finite() && res[0] > 0.0);

    // 2. reset() clears direction state so descending pressures succeed after ascending
    acc.reset();
    acc.update_scalar_chunk(
        0,
        5,
        &[5.0, 4.0, 3.0, 2.0, 1.0],
        Some(&[90_000.0, 70_000.0, 50_000.0, 30_000.0, 10_000.0]),
        true,
        1,
        1,
    )
    .unwrap();
    let res_desc = extract_generic(acc.finalize().unwrap());
    assert!(res_desc[0].is_finite() && res_desc[0] > 0.0);

    // 3. ncol == 0 empty grid still validates 1D p_full across chunks
    let mut acc_empty = StreamingColumnIntegralAccumulator::new_full_pressure_chunked(
        mode_skip,
        0,
        4,
        StreamDirection::TopDown,
        None,
        None,
        BoundSpec::None,
        BoundSpec::None,
        tc,
        8,
    )
    .unwrap();
    acc_empty
        .update_scalar_chunk::<f64, f64>(0, 2, &[], Some(&[10_000.0, 30_000.0]), true, 0, 1)
        .unwrap();
    assert_invalid_arg(
        acc_empty.update_scalar_chunk::<f64, f64>(
            2,
            4,
            &[],
            Some(&[20_000.0, 50_000.0]),
            true,
            0,
            1,
        ),
        "full_pressure ncol == 0 cross-chunk inversion",
    );
    acc_empty
        .update_scalar_chunk::<f64, f64>(2, 4, &[], Some(&[60_000.0, 100_000.0]), true, 0, 1)
        .unwrap();
    assert!(extract_generic(acc_empty.finalize().unwrap()).is_empty());

    // 4. estimate_memory_bytes accounts for col_dir
    let m_small = StreamingColumnIntegralAccumulator::new_full_pressure_chunked(
        mode_skip,
        1,
        4,
        StreamDirection::TopDown,
        None,
        None,
        BoundSpec::None,
        BoundSpec::None,
        tc,
        8,
    )
    .unwrap()
    .estimate_memory_bytes(2)
    .unwrap();
    let m_large = StreamingColumnIntegralAccumulator::new_full_pressure_chunked(
        mode_skip,
        101,
        4,
        StreamDirection::TopDown,
        None,
        None,
        BoundSpec::None,
        BoundSpec::None,
        tc,
        8,
    )
    .unwrap()
    .estimate_memory_bytes(2)
    .unwrap();
    assert!(m_large.state_bytes > m_small.state_bytes);
}

#[test]
fn test_half_pressure_chunked_rejects_seam_inversions_scalar_ivt_energy() {
    let tc = ThermodynamicConstants::default();
    let n_outer = 2;
    let n_inner = 3;
    let ncol = n_outer * n_inner;
    let nlev = 6;
    let p_half_asc = [
        0.0_f64, 15_000.0, 35_000.0, 55_000.0, 75_000.0, 90_000.0, 100_000.0,
    ];
    let p_half_desc: Vec<f64> = p_half_asc.iter().copied().rev().collect();

    let mut q_3d = vec![0.0_f64; ncol * nlev];
    let mut u_3d = vec![0.0_f64; ncol * nlev];
    let mut v_3d = vec![0.0_f64; ncol * nlev];
    let mut t_3d = vec![0.0_f64; ncol * nlev];
    let mut phi_3d = vec![0.0_f64; ncol * nlev];
    for o in 0..n_outer {
        for k in 0..nlev {
            for i in 0..n_inner {
                let col = o * n_inner + i;
                let idx = (o * nlev + k) * n_inner + i;
                q_3d[idx] = 0.005 + 0.001 * (col as f64) + 0.0005 * (k as f64);
                u_3d[idx] = 5.0 + 0.5 * (col as f64) - 0.3 * (k as f64);
                v_3d[idx] = -2.0 + 0.2 * (col as f64) + 0.4 * (k as f64);
                t_3d[idx] = 240.0 + 8.0 * (k as f64) + 0.5 * (col as f64);
                phi_3d[idx] = 1000.0 * ((nlev - k) as f64) + 10.0 * (col as f64);
            }
        }
    }

    for &reversed in &[false, true] {
        let p_1d: &[f64] = if reversed { &p_half_desc } else { &p_half_asc };
        let mut p_3d = vec![0.0_f64; ncol * (nlev + 1)];
        for o in 0..n_outer {
            for k in 0..=nlev {
                for i in 0..n_inner {
                    let col = o * n_inner + i;
                    let idx = (o * (nlev + 1) + k) * n_inner + i;
                    p_3d[idx] = p_1d[k] + (col as f64) * 20.0;
                }
            }
        }

        // Scalar mode (1D and 3D) with out-of-order chunks [0, 2), [4, 6), [2, 4)
        let scalar_mode = StreamingColumnIntegralMode::Generic {
            divide_by_g: true,
            skipna: false,
        };
        let mut ref_scalar = StreamingColumnIntegralAccumulator::new_half_pressure_chunked(
            scalar_mode,
            ncol,
            nlev,
            reversed,
            None,
            None,
            BoundSpec::None,
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap();
        ref_scalar
            .update_scalar_chunk(0, nlev, &q_3d, Some(&p_3d), false, n_outer, n_inner)
            .unwrap();
        let ref_scalar_out = extract_generic(ref_scalar.finalize().unwrap());

        let mut acc = StreamingColumnIntegralAccumulator::new_half_pressure_chunked(
            scalar_mode,
            ncol,
            nlev,
            reversed,
            None,
            None,
            BoundSpec::None,
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap();
        // Ingest [0, 2)
        let q02 = slice_strided(&q_3d, n_outer, nlev, n_inner, 0, 2);
        let p02 = slice_strided(&p_3d, n_outer, nlev + 1, n_inner, 0, 3);
        acc.update_scalar_chunk(0, 2, &q02, Some(&p02), false, n_outer, n_inner)
            .unwrap();

        // Try inverted separated chunk [4, 6) whose boundary collides with [0, 2)'s boundary
        let q46 = slice_strided(&q_3d, n_outer, nlev, n_inner, 4, 6);
        let p46 = slice_strided(&p_3d, n_outer, nlev + 1, n_inner, 4, 7);
        let mut p46_bad = p46.clone();
        // Set col (o=0, i=1) first half-level equal to [0, 2)'s last half-level (separated requires strict < / >)
        p46_bad[1] = p02[2 * n_inner + 1];
        assert_invalid_arg(
            acc.update_scalar_chunk(4, 6, &q46, Some(&p46_bad), false, n_outer, n_inner),
            "half_pressure scalar separated equal boundary",
        );
        assert_eq!(acc.levels_accumulated(), 2);

        // Ingest valid separated chunk [4, 6)
        acc.update_scalar_chunk(4, 6, &q46, Some(&p46), false, n_outer, n_inner)
            .unwrap();
        assert_eq!(acc.levels_accumulated(), 4);

        // Try adjacent inverted middle chunk [2, 4)
        let q24 = slice_strided(&q_3d, n_outer, nlev, n_inner, 2, 4);
        let p24 = slice_strided(&p_3d, n_outer, nlev + 1, n_inner, 2, 5);
        let mut p24_bad = p24.clone();
        // Invert seam with [0, 2) at column (o=1, i=0)
        p24_bad[1 * 3 * n_inner] = if reversed {
            p02[1 * 3 * n_inner + 2 * n_inner] + 5_000.0
        } else {
            p02[1 * 3 * n_inner + 2 * n_inner] - 5_000.0
        };
        assert_invalid_arg(
            acc.update_scalar_chunk(2, 4, &q24, Some(&p24_bad), false, n_outer, n_inner),
            "half_pressure scalar adjacent seam inversion",
        );
        assert_eq!(acc.levels_accumulated(), 4);

        // Ingest valid middle chunk [2, 4) -> must match reference!
        acc.update_scalar_chunk(2, 4, &q24, Some(&p24), false, n_outer, n_inner)
            .unwrap();
        let out = extract_generic(acc.finalize().unwrap());
        assert_close_slice(
            &out,
            &ref_scalar_out,
            1e-12,
            "half_pressure scalar recovery",
        );

        // IVT mode (1D f32)
        let ivt_mode = StreamingColumnIntegralMode::Ivt { skipna: false };
        let mut ivt_acc = StreamingColumnIntegralAccumulator::new_half_pressure_chunked(
            ivt_mode,
            ncol,
            nlev,
            reversed,
            None,
            None,
            BoundSpec::None,
            BoundSpec::None,
            tc,
            4,
        )
        .unwrap();
        let p_1d_f32: Vec<f32> = p_1d.iter().map(|&x| x as f32).collect();
        let q03: Vec<f32> = slice_strided(&q_3d, n_outer, nlev, n_inner, 0, 3)
            .into_iter()
            .map(|x| x as f32)
            .collect();
        let u03: Vec<f32> = slice_strided(&u_3d, n_outer, nlev, n_inner, 0, 3)
            .into_iter()
            .map(|x| x as f32)
            .collect();
        let v03: Vec<f32> = slice_strided(&v_3d, n_outer, nlev, n_inner, 0, 3)
            .into_iter()
            .map(|x| x as f32)
            .collect();
        ivt_acc
            .update_ivt_chunk(
                0,
                3,
                &q03,
                &u03,
                &v03,
                Some(&p_1d_f32[0..=3]),
                true,
                n_outer,
                n_inner,
            )
            .unwrap();
        let bad_p_ivt: Vec<f32> = if reversed {
            vec![80_000.0, 50_000.0, 30_000.0, 10_000.0]
        } else {
            vec![20_000.0, 50_000.0, 70_000.0, 90_000.0]
        };
        assert_invalid_arg(
            ivt_acc.update_ivt_chunk(
                3,
                6,
                &q03,
                &u03,
                &v03,
                Some(&bad_p_ivt),
                true,
                n_outer,
                n_inner,
            ),
            "half_pressure IVT 1D f32 seam inversion",
        );
        assert_eq!(ivt_acc.levels_accumulated(), 3);

        // ColumnEnergy mode (3D f64 with explicit phi)
        let energy_mode = StreamingColumnIntegralMode::ColumnEnergy {
            has_q: true,
            has_ke: true,
            skipna: false,
        };
        let mut energy_acc = StreamingColumnIntegralAccumulator::new_half_pressure_chunked(
            energy_mode,
            ncol,
            nlev,
            reversed,
            None,
            None,
            BoundSpec::None,
            BoundSpec::None,
            tc,
            8,
        )
        .unwrap();
        let t03 = slice_strided(&t_3d, n_outer, nlev, n_inner, 0, 3);
        let q03_64 = slice_strided(&q_3d, n_outer, nlev, n_inner, 0, 3);
        let phi03 = slice_strided(&phi_3d, n_outer, nlev, n_inner, 0, 3);
        let u03_64 = slice_strided(&u_3d, n_outer, nlev, n_inner, 0, 3);
        let v03_64 = slice_strided(&v_3d, n_outer, nlev, n_inner, 0, 3);
        let p03 = slice_strided(&p_3d, n_outer, nlev + 1, n_inner, 0, 4);
        energy_acc
            .update_energy_chunk(
                0,
                3,
                &t03,
                Some(&q03_64),
                Some(&phi03),
                Some(&u03_64),
                Some(&v03_64),
                Some(&p03),
                false,
                n_outer,
                n_inner,
            )
            .unwrap();
        let t36 = slice_strided(&t_3d, n_outer, nlev, n_inner, 3, 6);
        let q36_64 = slice_strided(&q_3d, n_outer, nlev, n_inner, 3, 6);
        let phi36 = slice_strided(&phi_3d, n_outer, nlev, n_inner, 3, 6);
        let u36_64 = slice_strided(&u_3d, n_outer, nlev, n_inner, 3, 6);
        let v36_64 = slice_strided(&v_3d, n_outer, nlev, n_inner, 3, 6);
        let mut p36_bad = slice_strided(&p_3d, n_outer, nlev + 1, n_inner, 3, 7);
        p36_bad[0] = if reversed {
            p03[3 * n_inner] + 10_000.0
        } else {
            p03[3 * n_inner] - 10_000.0
        };
        assert_invalid_arg(
            energy_acc.update_energy_chunk(
                3,
                6,
                &t36,
                Some(&q36_64),
                Some(&phi36),
                Some(&u36_64),
                Some(&v36_64),
                Some(&p36_bad),
                false,
                n_outer,
                n_inner,
            ),
            "half_pressure ColumnEnergy 3D seam inversion",
        );
        assert_eq!(energy_acc.levels_accumulated(), 3);
    }
}

#[test]
fn test_half_pressure_chunked_nan_gaps_merge_memory_and_reset() {
    let tc = ThermodynamicConstants::default();
    let mode = StreamingColumnIntegralMode::Generic {
        divide_by_g: true,
        skipna: true,
    };

    // 1. All-NaN middle span [2, 4) does not hide inversion between [0, 2) and [4, 6)
    let mut acc_nan = StreamingColumnIntegralAccumulator::new_half_pressure_chunked(
        mode,
        1,
        6,
        false,
        None,
        None,
        BoundSpec::None,
        BoundSpec::None,
        tc,
        8,
    )
    .unwrap();
    acc_nan
        .update_scalar_chunk(
            2,
            4,
            &[1.0, 1.0],
            Some(&[f64::NAN, f64::NAN, f64::NAN]),
            true,
            1,
            1,
        )
        .unwrap();
    acc_nan
        .update_scalar_chunk(
            0,
            2,
            &[1.0, 1.0],
            Some(&[10_000.0, 20_000.0, 30_000.0]),
            true,
            1,
            1,
        )
        .unwrap();
    assert_invalid_arg(
        acc_nan.update_scalar_chunk(
            4,
            6,
            &[1.0, 1.0],
            Some(&[25_000.0, 40_000.0, 50_000.0]),
            true,
            1,
            1,
        ),
        "half_pressure inversion across all-NaN middle span",
    );

    // 2. Merge: valid disjoint spans succeed & coalesce; inverted or overlapping spans fail atomically
    let ncol = 4;
    let nlev = 6;
    let p_1d = [
        0.0_f64, 15_000.0, 35_000.0, 55_000.0, 75_000.0, 90_000.0, 100_000.0,
    ];
    let mut p_nd = vec![0.0_f64; ncol * (nlev + 1)];
    let mut vals = vec![0.0_f64; ncol * nlev];
    for j in 0..ncol {
        for k in 0..=nlev {
            p_nd[j * (nlev + 1) + k] = p_1d[k] + (j as f64) * 100.0;
        }
        for k in 0..nlev {
            vals[j * nlev + k] = 2.0 + 0.3 * (j as f64) + 0.1 * (k as f64);
        }
    }

    let mut ref_acc = StreamingColumnIntegralAccumulator::new_half_pressure_chunked(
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
    .unwrap();
    ref_acc
        .update_scalar_chunk(0, nlev, &vals, Some(&p_nd), false, ncol, 1)
        .unwrap();
    let ref_out = extract_generic(ref_acc.finalize().unwrap());

    let mut a = StreamingColumnIntegralAccumulator::new_half_pressure_chunked(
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
    .unwrap();
    let base_mem = a.estimate_memory_bytes(2).unwrap().state_bytes;

    let v02 = slice_strided(&vals, ncol, nlev, 1, 0, 2);
    let p02 = slice_strided(&p_nd, ncol, nlev + 1, 1, 0, 3);
    let v24 = slice_strided(&vals, ncol, nlev, 1, 2, 4);
    let p24 = slice_strided(&p_nd, ncol, nlev + 1, 1, 2, 5);
    let v46 = slice_strided(&vals, ncol, nlev, 1, 4, 6);
    let p46 = slice_strided(&p_nd, ncol, nlev + 1, 1, 4, 7);

    a.update_scalar_chunk(0, 2, &v02, Some(&p02), false, ncol, 1)
        .unwrap();
    let mem_1_span = a.estimate_memory_bytes(2).unwrap().state_bytes;
    assert!(mem_1_span > base_mem);

    // Add separated span [4, 6) -> 2 uncoalesced spans
    a.update_scalar_chunk(4, 6, &v46, Some(&p46), false, ncol, 1)
        .unwrap();
    let mem_2_spans = a.estimate_memory_bytes(2).unwrap().state_bytes;
    assert!(mem_2_spans > mem_1_span);

    // Build an inverted middle accumulator [2, 4) and verify merge fails atomically
    let mut b_bad = StreamingColumnIntegralAccumulator::new_half_pressure_chunked(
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
    .unwrap();
    let mut p24_bad = p24.clone();
    p24_bad[0] = 5_000.0; // below [0, 2)'s hi (35_000)
    b_bad
        .update_scalar_chunk(2, 4, &v24, Some(&p24_bad), false, ncol, 1)
        .unwrap();
    assert_invalid_arg(a.merge(&b_bad), "half_pressure merge inverted seam");
    assert_eq!(a.levels_accumulated(), 4);

    // Merge valid [2, 4) -> coalesces 2 spans into 1 span!
    let mut b_good = StreamingColumnIntegralAccumulator::new_half_pressure_chunked(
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
    .unwrap();
    b_good
        .update_scalar_chunk(2, 4, &v24, Some(&p24), false, ncol, 1)
        .unwrap();
    a.merge(&b_good).unwrap();
    let mem_coalesced = a.estimate_memory_bytes(2).unwrap().state_bytes;
    assert_eq!(mem_coalesced, mem_1_span);

    let out = extract_generic(a.finalize().unwrap());
    assert_close_slice(&out, &ref_out, 1e-12, "half_pressure merge recovery");

    // reset() restores baseline state_bytes
    a.reset();
    assert_eq!(a.estimate_memory_bytes(2).unwrap().state_bytes, base_mem);
}

#[test]
fn test_budget_pressure_chunked_seams_merge_atomicity_and_memory() {
    let tc = ThermodynamicConstants::default();
    let cfg = BudgetConfig {
        skipna: false,
        input_itemsize: 8,
        ..BudgetConfig::default()
    };
    let n_outer = 2;
    let n_inner = 2;
    let ncol = n_outer * n_inner;
    let nlev = 6;
    let p_half_asc = [
        0.0_f64, 15_000.0, 35_000.0, 55_000.0, 75_000.0, 90_000.0, 100_000.0,
    ];
    let p_half_desc: Vec<f64> = p_half_asc.iter().copied().rev().collect();

    let mut u = vec![0.0_f64; ncol * nlev];
    let mut v = vec![0.0_f64; ncol * nlev];
    let mut q = vec![0.0_f64; ncol * nlev];
    let mut t = vec![0.0_f64; ncol * nlev];
    let mut phi = vec![0.0_f64; ncol * nlev];
    for o in 0..n_outer {
        for k in 0..nlev {
            for i in 0..n_inner {
                let col = o * n_inner + i;
                let idx = (o * nlev + k) * n_inner + i;
                u[idx] = 4.0 + 0.4 * (col as f64) + 0.2 * (k as f64);
                v[idx] = -1.5 + 0.3 * (col as f64) - 0.1 * (k as f64);
                q[idx] = 0.004 + 0.0005 * (col as f64) + 0.0002 * (k as f64);
                t[idx] = 250.0 + 5.0 * (k as f64) + 0.2 * (col as f64);
                phi[idx] = 800.0 * ((nlev - k) as f64) + 15.0 * (col as f64);
            }
        }
    }

    for &reversed in &[false, true] {
        let p_1d: &[f64] = if reversed { &p_half_desc } else { &p_half_asc };
        let mut p_3d = vec![0.0_f64; ncol * (nlev + 1)];
        for o in 0..n_outer {
            for k in 0..=nlev {
                for i in 0..n_inner {
                    let col = o * n_inner + i;
                    let idx = (o * (nlev + 1) + k) * n_inner + i;
                    p_3d[idx] = p_1d[k] + (col as f64) * 30.0;
                }
            }
        }

        let mut ref_acc =
            StreamingBudgetAccumulator::new_pressure(ncol, nlev, reversed, None, tc, cfg).unwrap();
        ref_acc
            .update_pressure_chunk(
                0,
                nlev,
                &u,
                &v,
                &q,
                &t,
                &p_3d,
                false,
                Some(&phi),
                n_outer,
                n_inner,
            )
            .unwrap();
        let ref_m = ref_acc.finalize().unwrap();

        let mut acc =
            StreamingBudgetAccumulator::new_pressure(ncol, nlev, reversed, None, tc, cfg).unwrap();
        let base_mem = acc.estimate_memory_bytes(2).unwrap().state_bytes;

        let u02 = slice_strided(&u, n_outer, nlev, n_inner, 0, 2);
        let v02 = slice_strided(&v, n_outer, nlev, n_inner, 0, 2);
        let q02 = slice_strided(&q, n_outer, nlev, n_inner, 0, 2);
        let t02 = slice_strided(&t, n_outer, nlev, n_inner, 0, 2);
        let phi02 = slice_strided(&phi, n_outer, nlev, n_inner, 0, 2);
        let p02 = slice_strided(&p_3d, n_outer, nlev + 1, n_inner, 0, 3);

        let u24 = slice_strided(&u, n_outer, nlev, n_inner, 2, 4);
        let v24 = slice_strided(&v, n_outer, nlev, n_inner, 2, 4);
        let q24 = slice_strided(&q, n_outer, nlev, n_inner, 2, 4);
        let t24 = slice_strided(&t, n_outer, nlev, n_inner, 2, 4);
        let phi24 = slice_strided(&phi, n_outer, nlev, n_inner, 2, 4);
        let p24 = slice_strided(&p_3d, n_outer, nlev + 1, n_inner, 2, 5);

        let u46 = slice_strided(&u, n_outer, nlev, n_inner, 4, 6);
        let v46 = slice_strided(&v, n_outer, nlev, n_inner, 4, 6);
        let q46 = slice_strided(&q, n_outer, nlev, n_inner, 4, 6);
        let t46 = slice_strided(&t, n_outer, nlev, n_inner, 4, 6);
        let phi46 = slice_strided(&phi, n_outer, nlev, n_inner, 4, 6);
        let p46 = slice_strided(&p_3d, n_outer, nlev + 1, n_inner, 4, 7);

        // Ingest [0, 2)
        acc.update_pressure_chunk(
            0,
            2,
            &u02,
            &v02,
            &q02,
            &t02,
            &p02,
            false,
            Some(&phi02),
            n_outer,
            n_inner,
        )
        .unwrap();
        let mem_1 = acc.estimate_memory_bytes(2).unwrap().state_bytes;
        assert!(mem_1 > base_mem);

        // Reject inverted [2, 4) atomically
        let mut p24_bad = p24.clone();
        p24_bad[0] = if reversed {
            p02[2 * n_inner] + 10_000.0
        } else {
            p02[2 * n_inner] - 10_000.0
        };
        assert_invalid_arg(
            acc.update_pressure_chunk(
                2,
                4,
                &u24,
                &v24,
                &q24,
                &t24,
                &p24_bad,
                false,
                Some(&phi24),
                n_outer,
                n_inner,
            ),
            "budget pressure cross-chunk seam inversion",
        );
        assert_eq!(acc.levels_accumulated(), 2);

        // Ingest valid separated [4, 6) -> 2 uncoalesced spans
        acc.update_pressure_chunk(
            4,
            6,
            &u46,
            &v46,
            &q46,
            &t46,
            &p46,
            false,
            Some(&phi46),
            n_outer,
            n_inner,
        )
        .unwrap();
        let mem_2 = acc.estimate_memory_bytes(2).unwrap().state_bytes;
        assert!(mem_2 > mem_1);

        // Reject merge with inverted [2, 4) atomically
        let mut b_bad =
            StreamingBudgetAccumulator::new_pressure(ncol, nlev, reversed, None, tc, cfg).unwrap();
        b_bad
            .update_pressure_chunk(
                2,
                4,
                &u24,
                &v24,
                &q24,
                &t24,
                &p24_bad,
                false,
                Some(&phi24),
                n_outer,
                n_inner,
            )
            .unwrap();
        assert_invalid_arg(acc.merge(&b_bad), "budget pressure merge inverted seam");
        assert_eq!(acc.levels_accumulated(), 4);

        // Merge valid [2, 4) -> coalesces to 1 span and matches reference!
        let mut b_good =
            StreamingBudgetAccumulator::new_pressure(ncol, nlev, reversed, None, tc, cfg).unwrap();
        b_good
            .update_pressure_chunk(
                2,
                4,
                &u24,
                &v24,
                &q24,
                &t24,
                &p24,
                false,
                Some(&phi24),
                n_outer,
                n_inner,
            )
            .unwrap();
        acc.merge(&b_good).unwrap();
        assert_eq!(acc.estimate_memory_bytes(2).unwrap().state_bytes, mem_1);

        let m = acc.finalize().unwrap();
        assert_close_slice(&m.m_dry, &ref_m.m_dry, 1e-10, "budget m_dry");
        assert_close_slice(&m.m_q, &ref_m.m_q, 1e-10, "budget m_q");
        assert_close_slice(&m.m_h, &ref_m.m_h, 1e-8, "budget m_h");
        assert_close_slice(&m.f_h_u, &ref_m.f_h_u, 1e-8, "budget f_h_u");

        acc.reset();
        assert_eq!(acc.estimate_memory_bytes(2).unwrap().state_bytes, base_mem);
    }

    // Empty grid (ncol == 0) with 1D p_half still rejects cross-chunk inversion
    let mut b_empty = StreamingBudgetAccumulator::new_pressure(0, 4, false, None, tc, cfg).unwrap();
    b_empty
        .update_pressure_chunk::<f64, f64, f64>(
            0,
            2,
            &[],
            &[],
            &[],
            &[],
            &[0.0, 20_000.0, 50_000.0],
            true,
            Some(&[]),
            0,
            1,
        )
        .unwrap();
    assert_invalid_arg(
        b_empty.update_pressure_chunk::<f64, f64, f64>(
            2,
            4,
            &[],
            &[],
            &[],
            &[],
            &[40_000.0, 70_000.0, 100_000.0],
            true,
            Some(&[]),
            0,
            1,
        ),
        "budget ncol == 0 1D cross-chunk inversion",
    );
}
