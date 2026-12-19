//! Property-based dual-path (monolithic vs. streaming) invariant suite for `fullpos-vertical`.
//!
//! Uses `failure_persistence: None` so test runs never leave `proptest-regressions/`
//! files on disk. Set `PROPTEST_CASES` to scale case count (defaults to `32`).

use fullpos_vertical::column_integral::{
    column_integral_strided, diagnose_tcwv_strided, BoundSpec, ColumnIntegralConfig, VerticalCoord,
};
use fullpos_vertical::conservative_remap::{
    conservative_remap_pressures_strided, ConservativeRemapConfig, ConservativeRemapMethod,
    OutOfBoundsPolicy,
};
use fullpos_vertical::constants::ThermodynamicConstants;
use fullpos_vertical::stream_state::StreamingAccumulator;
use fullpos_vertical::streaming_column::{
    StreamingColumnIntegralAccumulator, StreamingColumnIntegralMode, StreamingColumnIntegralOutput,
};
use fullpos_vertical::streaming_remap::StreamingConservativeRemapAccumulator;
use proptest::prelude::*;

fn prop_config() -> ProptestConfig {
    let cases = std::env::var("PROPTEST_CASES")
        .ok()
        .and_then(|s| s.parse::<u32>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(32);
    ProptestConfig {
        cases,
        failure_persistence: None,
        ..ProptestConfig::default()
    }
}

fn assert_allclose_nan(actual: &[f64], expected: &[f64], rtol: f64, atol: f64, ctx: &str) {
    assert_eq!(actual.len(), expected.len(), "{ctx}: len mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        if a.is_nan() && e.is_nan() {
            continue;
        }
        assert!(
            !(a.is_nan() || e.is_nan()),
            "{ctx}[{i}]: NaN mismatch actual={a} expected={e}"
        );
        let diff = (a - e).abs();
        let tol = atol + rtol * e.abs();
        assert!(
            diff <= tol,
            "{ctx}[{i}]: actual={a} expected={e} diff={diff} tol={tol}"
        );
    }
}

proptest! {
    #![proptest_config(prop_config())]

    #[test]
    fn column_integral_monolithic_vs_streaming_parity(
        nlev in 2usize..12,
        ncol in 1usize..12,
        chunk_sz in 1usize..6,
        reversed in any::<bool>(),
        skipna in any::<bool>(),
        divide_by_g in any::<bool>(),
        inject_nan in any::<bool>(),
        seed in 0u64..10_000,
    ) {
        let mut p_half: Vec<f64> = (0..=nlev)
            .map(|k| 1_000.0 + (k as f64) * (99_000.0 / nlev as f64))
            .collect();
        if reversed {
            p_half.reverse();
        }
        let mut s = seed.wrapping_add(17);
        let mut vals = Vec::with_capacity(nlev * ncol);
        for _ in 0..(nlev * ncol) {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            vals.push(((s >> 33) as f64 / (u32::MAX as f64)) * 0.02);
        }
        if inject_nan {
            vals[(nlev / 2) * ncol + (ncol / 2)] = f64::NAN;
        }
        let constants = ThermodynamicConstants::default();
        let cfg = ColumnIntegralConfig {
            divide_by_g,
            skipna,
        };
        let mono = column_integral_strided(
            &vals,
            1,
            nlev,
            ncol,
            VerticalCoord::HalfPressures {
                p_half: &p_half,
                is_1d: true,
                ps: None,
            },
            BoundSpec::None,
            BoundSpec::None,
            cfg,
        )
        .expect("monolithic column_integral");

        let mut acc = StreamingColumnIntegralAccumulator::new_half_pressure_1d(
            StreamingColumnIntegralMode::Generic { divide_by_g, skipna },
            ncol,
            &p_half,
            None,
            None,
            BoundSpec::None,
            BoundSpec::None,
            constants,
            8,
        )
        .expect("streaming accumulator");

        let mut k = 0usize;
        while k < nlev {
            let k_stop = (k + chunk_sz).min(nlev);
            let slice = &vals[k * ncol..k_stop * ncol];
            acc.update_scalar_chunk::<f64, f64>(k, k_stop, slice, None, true, 1, ncol)
                .expect("update_scalar_chunk");
            k = k_stop;
        }
        let streamed = match acc.finalize().expect("finalize") {
            StreamingColumnIntegralOutput::Generic(v) => v,
            other => panic!("unexpected variant: {other:?}"),
        };
        assert_allclose_nan(
            &streamed,
            &mono,
            1.0e-11,
            1.0e-12,
            &format!("col_int rev={reversed} skipna={skipna} g={divide_by_g} nan={inject_nan}"),
        );
    }

    #[test]
    fn tcwv_nonnegative_for_nonnegative_humidity(
        nlev in 2usize..10,
        ncol in 1usize..8,
        reversed in any::<bool>(),
    ) {
        let mut p_half: Vec<f64> = (0..=nlev)
            .map(|k| 5_000.0 + (k as f64) * (95_000.0 / nlev as f64))
            .collect();
        if reversed {
            p_half.reverse();
        }
        let q: Vec<f64> = (0..(nlev * ncol)).map(|i| 1.0e-4 * ((i % 15) as f64)).collect();
        let tcwv = diagnose_tcwv_strided(
            &q,
            1,
            nlev,
            ncol,
            VerticalCoord::HalfPressures {
                p_half: &p_half,
                is_1d: true,
                ps: None,
            },
            BoundSpec::None,
            BoundSpec::None,
            false,
        )
        .expect("tcwv succeeds");
        prop_assert_eq!(tcwv.len(), ncol);
        for &v in &tcwv {
            prop_assert!(v.is_finite() && v >= 0.0, "tcwv={v}");
        }
    }

    #[test]
    fn conservative_remap_monolithic_vs_streaming_parity(
        nlev in 3usize..10,
        nout in 2usize..8,
        ncol in 1usize..8,
        chunk_sz in 1usize..5,
        reversed in any::<bool>(),
        use_ppm in any::<bool>(),
        inject_nan in any::<bool>(),
        seed in 0u64..10_000,
    ) {
        let mut src_p: Vec<f64> = (0..=nlev)
            .map(|k| 5_000.0 + (k as f64) * (95_000.0 / nlev as f64))
            .collect();
        let mut tgt_p: Vec<f64> = (0..=nout)
            .map(|k| 5_000.0 + (k as f64) * (95_000.0 / nout as f64))
            .collect();
        if reversed {
            src_p.reverse();
            tgt_p.reverse();
        }
        let mut s = seed.wrapping_add(101);
        let mut q = Vec::with_capacity(nlev * ncol);
        for _ in 0..(nlev * ncol) {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            q.push(((s >> 33) as f64 / (u32::MAX as f64)) * 10.0);
        }
        if inject_nan {
            q[(nlev / 2) * ncol + (ncol / 2)] = f64::NAN;
        }
        let cfg = ConservativeRemapConfig {
            method: if use_ppm {
                ConservativeRemapMethod::Ppm
            } else {
                ConservativeRemapMethod::PiecewiseConstant
            },
            out_of_bounds: OutOfBoundsPolicy::Renormalize,
            positive_definite: false,
        };
        let mono = conservative_remap_pressures_strided(
            &q, 1, nlev, ncol, &src_p, true, &tgt_p, nout, true, cfg,
        )
        .expect("monolithic remap");

        let mut acc = StreamingConservativeRemapAccumulator::new_pressures(
            ncol,
            nlev,
            Some(&src_p),
            &tgt_p,
            true,
            nout,
            cfg,
            8,
        )
        .expect("streaming remap acc");
        let mut k = 0usize;
        while k < nlev {
            let k_stop = (k + chunk_sz).min(nlev);
            acc.update_chunk::<f64, f64>(
                k,
                k_stop,
                &q[k * ncol..k_stop * ncol],
                None,
                true,
                1,
                ncol,
            )
            .expect("update_chunk");
            k = k_stop;
        }
        let streamed_col_major = acc.finalize().expect("finalize remap");
        // StreamingConservativeRemapAccumulator returns (ncol, nout); transpose to (nout, ncol).
        let mut streamed = vec![0.0_f64; nout * ncol];
        for j in 0..ncol {
            for m in 0..nout {
                streamed[m * ncol + j] = streamed_col_major[j * nout + m];
            }
        }
        assert_allclose_nan(
            &streamed,
            &mono,
            1.0e-10,
            1.0e-11,
            &format!("remap rev={reversed} ppm={use_ppm} nan={inject_nan}"),
        );

        // Conservation check when no NaNs were injected
        if !inject_nan {
            for j in 0..ncol {
                let mut src_int = 0.0_f64;
                for k in 0..nlev {
                    src_int += q[k * ncol + j] * (src_p[k + 1] - src_p[k]).abs();
                }
                let mut tgt_int = 0.0_f64;
                for m in 0..nout {
                    tgt_int += mono[m * ncol + j] * (tgt_p[m + 1] - tgt_p[m]).abs();
                }
                let diff = (src_int - tgt_int).abs();
                let tol = 1.0e-10 * (1.0 + src_int.abs());
                prop_assert!(diff <= tol, "col={j} src_int={src_int} tgt_int={tgt_int}");
            }
        }
    }

    #[test]
    fn conservative_remap_rejects_non_monotonic_pressure(
        nlev in 3usize..8,
        bad_idx in 1usize..3,
    ) {
        let mut src_p: Vec<f64> = (0..=nlev)
            .map(|k| 5_000.0 + (k as f64) * (95_000.0 / nlev as f64))
            .collect();
        let tgt_p: Vec<f64> = (0..=nlev)
            .map(|k| 5_000.0 + (k as f64) * (95_000.0 / nlev as f64))
            .collect();
        let idx = bad_idx.min(nlev - 1);
        src_p.swap(idx, idx + 1);
        let q = vec![1.0_f64; nlev * 2];
        let res = conservative_remap_pressures_strided(
            &q,
            1,
            nlev,
            2,
            &src_p,
            true,
            &tgt_p,
            nlev,
            true,
            ConservativeRemapConfig::default(),
        );
        prop_assert!(res.is_err());
    }
}
