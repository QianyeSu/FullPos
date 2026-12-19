//! Property-based invariant suite for `fullpos-core` using `proptest`.
//!
//! Uses `failure_persistence: None` so test runs never leave `proptest-regressions/`
//! files on disk. Set `PROPTEST_CASES` to scale case count (defaults to `32`).

use fullpos_core::healpix::{
    fij_corner_to_z_lon, healpix_reorder_batch, HealpixGridSpec, HealpixOrder,
};
use fullpos_core::layout::{
    apply_optional_mask_to_nan, pack_c_contiguous, transpose_2d_row_to_col,
    transpose_3d_row_to_col, unpack_c_contiguous, ColumnLayout,
};
use fullpos_core::planner::{
    adjust_batch_window, adjust_vertical_chunk_levels, plan_streaming_rechunk, SystemMemoryInfo,
};
use fullpos_core::streaming::StreamingMemoryEstimate;
use fullpos_core::thermo::{clamp_nan, foealfa, foew, max_nan, min_nan, saturation_vapor_pressure};
use fullpos_core::GaussianGridSpec;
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

fn synthetic_mem_info(total_mib: u64, avail_mib: u64, cpus: usize) -> SystemMemoryInfo {
    let mib = 1024_u64 * 1024;
    let total = total_mib.max(16) * mib;
    let avail = avail_mib.clamp(1, total_mib.max(16)) * mib;
    let n = cpus.max(1);
    SystemMemoryInfo {
        total_bytes: total,
        available_bytes: avail,
        process_rss_bytes: 0,
        cgroup_limit_bytes: None,
        cgroup_usage_bytes: None,
        scheduler_limit_bytes: None,
        logical_cpus: n,
        compressed_bytes: None,
        physical_cpus: n,
        numa_nodes: 1,
        probe_source: "proptest".to_string(),
    }
}

proptest! {
    #![proptest_config(prop_config())]

    #[test]
    fn layout_transpose_2d_and_3d_exact_indexing(
        rows in 0usize..32,
        cols in 0usize..32,
    ) {
        let len = rows * cols;
        let src: Vec<u32> = (0..len as u32).collect();
        let dst = transpose_2d_row_to_col(&src, rows, cols);
        prop_assert_eq!(dst.len(), len);
        for r in 0..rows {
            for c in 0..cols {
                prop_assert_eq!(dst[c * rows + r], src[r * cols + c]);
            }
        }
    }

    #[test]
    fn layout_transpose_3d_exact_indexing(
        d0 in 0usize..8,
        d1 in 0usize..8,
        d2 in 0usize..12,
    ) {
        let len = d0 * d1 * d2;
        let src: Vec<u32> = (0..len as u32).collect();
        let dst = transpose_3d_row_to_col(&src, d0, d1, d2);
        prop_assert_eq!(dst.len(), len);
        for i in 0..d0 {
            for j in 0..d1 {
                for k in 0..d2 {
                    prop_assert_eq!(dst[(k * d1 + j) * d0 + i], src[(i * d1 + j) * d2 + k]);
                }
            }
        }
    }

    #[test]
    fn layout_pack_unpack_roundtrip_and_mask(
        ncol in 1usize..40,
        nlev in 1usize..16,
        mask_flags in prop::collection::vec(any::<bool>(), 1..40),
    ) {
        let mut src = Vec::with_capacity(nlev * ncol);
        for i in 0..(nlev * ncol) {
            src.push(i as f64 * 0.25 - 3.0);
        }
        let packed = pack_c_contiguous(&src, 1, nlev, ncol, ColumnLayout::LevCol, |x| x);
        prop_assert_eq!(packed.len(), nlev * ncol);
        let unpacked: Vec<f64> = unpack_c_contiguous(&packed, 1, nlev, ncol, ColumnLayout::LevCol);
        prop_assert_eq!(unpacked, src.clone());

        let m: Vec<bool> = (0..ncol).map(|j| mask_flags[j % mask_flags.len()]).collect();
        let all_valid = m.iter().all(|&b| b);
        let masked = apply_optional_mask_to_nan(&src, nlev, ncol, Some(&m));
        if all_valid {
            prop_assert!(masked.is_none());
        } else {
            let out = masked.expect("partial mask produces output");
            prop_assert_eq!(out.len(), src.len());
            for k in 0..nlev {
                for j in 0..ncol {
                    let v = out[k * ncol + j];
                    if m[j] {
                        prop_assert_eq!(v, src[k * ncol + j]);
                    } else {
                        prop_assert!(v.is_nan());
                    }
                }
            }
        }
    }

    #[test]
    fn healpix_ring_nested_roundtrip_and_bounds(
        pow in 0u32..5,
        face in 0usize..12,
        ix_frac in 0usize..64,
        iy_frac in 0usize..64,
    ) {
        let nside = 1usize << pow;
        let ring = HealpixGridSpec::new(nside, HealpixOrder::Ring).expect("valid ring spec");
        let nested = HealpixGridSpec::new(nside, HealpixOrder::Nested).expect("valid nested spec");
        prop_assert_eq!(ring.npoints, 12 * nside * nside);
        prop_assert_eq!(nested.npoints, ring.npoints);

        let vals: Vec<f64> = (0..ring.npoints).map(|i| i as f64).collect();
        let as_nested = healpix_reorder_batch(&vals, 1, ring, HealpixOrder::Nested)
            .expect("ring to nested");
        let roundtrip = healpix_reorder_batch(&as_nested, 1, nested, HealpixOrder::Ring)
            .expect("nested to ring");
        prop_assert_eq!(roundtrip, vals);

        let ix = ix_frac % (nside + 1);
        let iy = iy_frac % (nside + 1);
        let (z, lon) = fij_corner_to_z_lon(nside, face, ix, iy);
        prop_assert!(z.is_finite() && (-1.0 - 1e-12..=1.0 + 1e-12).contains(&z));
        prop_assert!(lon.is_finite());

        // Pixel round-trip for a bounded subset
        let probe_n = ring.npoints.min(192);
        for p in 0..probe_n {
            let np = ring.ring_to_nest(p);
            prop_assert!(np < ring.npoints);
            prop_assert_eq!(ring.nest_to_ring(np), p);
            let (lat, l) = ring.pix2ang(p).expect("pix2ang valid");
            prop_assert!(lat.is_finite() && l.is_finite());
            let back = ring.ang2pix_ring(lat, l);
            prop_assert_eq!(back, p);
        }
    }

    #[test]
    fn healpix_rejects_degenerate_specs(
        bad_nside in 3usize..64,
    ) {
        prop_assert!(HealpixGridSpec::new(0, HealpixOrder::Ring).is_err());
        prop_assert!(HealpixGridSpec::new(0, HealpixOrder::Nested).is_err());
        if !bad_nside.is_power_of_two() {
            prop_assert!(HealpixGridSpec::new(bad_nside, HealpixOrder::Nested).is_err());
        }
        let spec = HealpixGridSpec::new(2, HealpixOrder::Ring).expect("valid H2");
        prop_assert!(spec.pix2ang(spec.npoints).is_err());
        prop_assert!(healpix_reorder_batch(&[1.0_f64; 3], 1, spec, HealpixOrder::Nested).is_err());
    }

    #[test]
    fn gaussian_grid_spec_octahedral_and_regular_invariants(
        n in 1usize..32,
        nlon in 4usize..64,
    ) {
        let oct = GaussianGridSpec::octahedral(2 * n).expect("valid octahedral");
        prop_assert_eq!(oct.nlat, 2 * n);
        prop_assert_eq!(oct.npoints, oct.nloen.iter().sum::<usize>());
        let reg = GaussianGridSpec::regular(2 * n, nlon).expect("valid regular");
        prop_assert_eq!(reg.npoints, 2 * n * nlon);
        prop_assert!(GaussianGridSpec::octahedral(0).is_err());
        prop_assert!(GaussianGridSpec::octahedral(2 * n + 1).is_err());
        prop_assert!(GaussianGridSpec::regular(2 * n, 0).is_err());
    }

    #[test]
    fn planner_streaming_rechunk_and_governors_valid(
        t in 1u64..16,
        lev in 1u64..32,
        horiz in 64u64..8192,
        budget_mib in 1u64..512,
        chunk_t in 1u64..8,
        chunk_lev in 1u64..16,
        cur_k in 1usize..32,
        total_k in 1usize..64,
        cpus in 1usize..16,
    ) {
        let total_k = total_k.max(cur_k);
        let mem = synthetic_mem_info(budget_mib.saturating_mul(2), budget_mib, cpus);
        let budget_bytes = u128::from(budget_mib) * 1024 * 1024;
        let plan = plan_streaming_rechunk(
            &[t, lev],
            horiz,
            &[horiz],
            8,
            2,
            Some(&[chunk_t.min(t), chunk_lev.min(lev)]),
            None,
            None,
            None,
            Some(budget_bytes),
            false,
            true,
            Some(&mem),
        )
        .expect("valid rechunk plan");
        prop_assert_eq!(plan.batch_sizes.len(), 2);
        prop_assert!(plan.batch_sizes[0] >= 1 && plan.batch_sizes[0] <= t);
        prop_assert!(plan.batch_sizes[1] >= 1 && plan.batch_sizes[1] <= lev);

        let adj_b = adjust_batch_window(
            &plan.batch_sizes,
            &[chunk_t.min(t), chunk_lev.min(lev)],
            &[t, lev],
            0,
            budget_mib * 512 * 1024,
            budget_mib * 1024 * 1024,
            budget_bytes,
            budget_bytes / 2,
            true,
        )
        .expect("valid adjusted batch window");
        prop_assert!(adj_b.next_batch[0] >= 1 && adj_b.next_batch[0] <= t);
        prop_assert!(adj_b.next_batch[1] >= 1 && adj_b.next_batch[1] <= lev);

        let adj_k = adjust_vertical_chunk_levels(
            cur_k,
            total_k,
            Some(4),
            0,
            budget_mib * 256 * 1024,
            budget_mib * 1024 * 1024,
            budget_bytes,
            horiz * 8,
            2,
            true,
            Some(1),
            0,
            0,
        )
        .expect("valid adjusted vertical chunk levels");
        prop_assert!(adj_k.next_chunk_levels >= 1 && adj_k.next_chunk_levels <= total_k);
    }

    #[test]
    fn streaming_memory_estimate_validates_zero_dims(
        ncol in 0usize..1024,
        state in 0u64..1024,
        per_lev in 0u64..1024,
        scratch in 0u64..1024,
    ) {
        prop_assert!(StreamingMemoryEstimate::new(ncol, 0, 1, state, per_lev, scratch).is_err());
        prop_assert!(StreamingMemoryEstimate::new(ncol, 10, 0, state, per_lev, scratch).is_err());
        let est = StreamingMemoryEstimate::new(ncol, 10, 3, state, per_lev, scratch)
            .expect("valid estimate");
        prop_assert_eq!(est.per_chunk_input_bytes, per_lev.saturating_mul(3));
        prop_assert!(est.peak_bytes >= est.state_bytes);
    }

    #[test]
    fn thermo_saturation_monotonicity_and_nan_propagation(
        t1 in 173.15f64..340.0,
        dt in 0.0f64..40.0,
        water_only in any::<bool>(),
        delta in 0.0f64..1.0,
    ) {
        let t2 = (t1 + dt).min(350.0);
        let e1 = saturation_vapor_pressure(t1, water_only);
        let e2 = saturation_vapor_pressure(t2, water_only);
        prop_assert!(e1.is_finite() && e1 > 0.0);
        prop_assert!(e2.is_finite() && e2 >= e1 * (1.0 - 1e-12));
        prop_assert!(saturation_vapor_pressure(f64::NAN, water_only).is_nan());

        let alfa = foealfa(t1);
        prop_assert!((0.0..=1.0).contains(&alfa));
        prop_assert!(foealfa(f64::NAN).is_nan());

        let ew1 = foew(t1, delta);
        let ew2 = foew(t2, delta);
        prop_assert!(ew1.is_finite() && ew1 > 0.0);
        prop_assert!(ew2.is_finite() && ew2 >= ew1 * (1.0 - 1e-12));
        prop_assert!(foew(f64::NAN, delta).is_nan());

        prop_assert!(clamp_nan(f64::NAN, 0.0, 1.0).is_nan());
        prop_assert!(min_nan(f64::NAN, 1.0).is_nan());
        prop_assert!(max_nan(1.0, f64::NAN).is_nan());
    }
}
