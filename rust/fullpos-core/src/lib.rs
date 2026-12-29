//! Core foundation crate for the standalone Pure-Rust ECMWF OpenIFS CY49R1 FULLPOS port.
//!
//! Provides:
//! - [`constants`]: Bit-exact OpenIFS CY49R1 `YOMCST` / `YOMSTA` / `YOMVERT` physical constants.
//! - [`precision`]: [`FullposFloat`] (`f32`/`f64`) trait and [`PAR_WORK_THRESHOLD`].
//! - [`grid`]: [`GaussianGridSpec`], [`octahedral_pl`], [`regular_pl`], and [`nspec2_for_truncation`].
//! - [`error`]: Unified [`FullposError`] and [`Result`].

pub mod col_tile;
pub mod constants;
pub mod error;
pub mod fast_math;
pub mod grid;
pub mod healpix;
pub mod layout;
pub mod planner;
pub mod precision;
pub mod runtime_config;
pub mod streaming;
pub mod strided_copy;
pub mod thermo;
pub mod thermo_constants;
pub mod thread_pool;

pub use col_tile::{
    gather_level_major_tile, gather_level_major_tile_f64, split_col_tiles, split_opt_col_tiles,
    ColTileMut,
};
pub use error::{FullposError, Result};
pub use grid::{nspec2_for_truncation, octahedral_pl, regular_pl, GaussianGridSpec};
pub use healpix::{
    fij_corner_to_z_lon, healpix_reorder_batch, healpix_reorder_batch_f32,
    healpix_reorder_batch_f64, HealpixGridSpec, HealpixOrder,
};
pub use layout::{
    apply_optional_mask_to_nan, apply_optional_mask_to_nan_f32, apply_optional_mask_to_nan_f64,
    pack_c_contiguous, pack_c_contiguous_f32, pack_c_contiguous_f32_to_f64, pack_c_contiguous_f64,
    pack_c_contiguous_f64_to_f32, pack_c_contiguous_u32, pack_c_contiguous_u64,
    pack_c_contiguous_u8, pack_strided, pack_strided_f32, pack_strided_f32_to_f64,
    pack_strided_f64, pack_strided_f64_to_f32, pack_strided_u32, pack_strided_u64, pack_strided_u8,
    stitch_bytes_into, transpose_2d_row_to_col, transpose_3d_row_to_col, unpack_c_contiguous,
    unpack_c_contiguous_f32, unpack_c_contiguous_f64, unpack_c_contiguous_u32,
    unpack_c_contiguous_u64, unpack_c_contiguous_u8, unpack_strided_2d, unpack_strided_2d_f32,
    unpack_strided_2d_f64, unpack_strided_2d_u32, unpack_strided_2d_u64, unpack_strided_2d_u8,
    ColumnLayout, SyncConstBytePtr, SyncMutBytePtr,
};
pub use planner::{
    adjust_batch_window, adjust_batch_window_capped, adjust_batch_window_multiprocess,
    adjust_batch_window_with_env, adjust_batch_window_with_policy_env,
    adjust_batch_window_with_shared_env, adjust_vertical_chunk_levels,
    adjust_vertical_chunk_levels_with_env, adjust_vertical_chunk_levels_with_policy_env,
    align_vertical_chunk_levels, allocation_parallelism, allocation_parallelism_full,
    consolidate_chunks, effective_parallelism, multistage_rechunking_plan, parse_max_mem_env,
    plan_streaming_rechunk, plan_streaming_rechunk_multiprocess, plan_streaming_rechunk_with_env,
    plan_streaming_rechunk_with_opts, plan_streaming_rechunk_with_policy_env,
    plan_streaming_rechunk_with_topology_env, plan_streaming_rechunk_with_vertical_env,
    plan_worker_pool, plan_worker_pool_with_env, plan_worker_pool_with_full_env,
    plan_worker_pool_with_policy_env, plan_worker_pool_with_topology,
    plan_worker_pool_with_topology_env, probe_allocation_parallelism, probe_system_memory,
    repack_contiguous_tiles, resolve_num_workers, resolve_num_workers_from_env,
    resolve_num_workers_from_env_pair, AdjustedBatchWindow, AdjustedVerticalChunkLevels,
    CgroupLevelSample, MultiStageRechunkPlan, PlannerPolicy, RechunkStage, StreamingRechunkPlan,
    SystemMemoryInfo, WorkerPoolPlan,
};
pub use precision::{FloatSliceRef, FullposFloat, PAR_WORK_THRESHOLD};
pub use runtime_config::{
    reset_runtime_config, set_runtime_config, snapshot as runtime_config_snapshot, RuntimeConfig,
    RuntimeConfigUpdate,
};
pub use thermo::{
    clamp_max_nan, clamp_min_nan, clamp_nan, eval_troplev_stability_hit, max_nan, min_nan,
    troplev_stability_col, wind_gust_turbulent_term, wind_gust_turbulent_term_with_ratio,
};
pub use thermo_constants::ThermodynamicConstants;
pub use thread_pool::{
    active_rayon_threads, clear_pool_cache, current_scoped_threads, run_with_resolved,
    run_with_resolved_dyn, run_with_threads, set_scoped_threads, sync_pool_cache_limit,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::constants::*;

    #[test]
    fn constants_match_openifs_cy49r1_exact_values() {
        assert_eq!(RA, 6_371_229.0);
        assert_eq!(RG, 9.806_65);
        assert_eq!(RATM, 100_000.0);
        assert_eq!(RTT, 273.16);
        assert_eq!(RDTDZ1, -0.0065);
        assert_eq!(RZTROP, 11_000.0);

        // Bit-exact match with YOMCST SETUP_CONSTANTS and _vertical_support.F90
        assert_eq!(RD, 287.059_673_666_590_7);
        assert_eq!(RV, 461.524_993_308_387_9);
        assert!((RCPD - 3.5 * RD).abs() == 0.0);
        assert!((RCPV - 4.0 * RV).abs() == 0.0);
        assert!((RKAPPA - 2.0 / 7.0).abs() < 1.0e-15);
        assert!((RETV - (RV / RD - 1.0)).abs() == 0.0);

        // Earth angular velocity ~ 7.292115e-5 s-1
        assert!((ROMEGA - 7.292_115_083_046_062e-5).abs() < 1.0e-18);

        // Saturation alpha constants match log expressions to IEEE precision
        let expected_ralpw = RESTT.ln() + RBETW / RTT + RGAMW * RTT.ln();
        let expected_ralps = RESTT.ln() + RBETS / RTT + RGAMS * RTT.ln();
        assert!((RALPW - expected_ralpw).abs() <= 1.0e-14);
        assert!((RALPS - expected_ralps).abs() <= 1.0e-14);
    }

    #[test]
    fn octahedral_pl_matches_ecmwf_formula() {
        // O4 -> nlat = 8: north = [20, 24, 28, 32], south = [32, 28, 24, 20]
        let o4 = octahedral_pl(8).unwrap();
        assert_eq!(o4, vec![20, 24, 28, 32, 32, 28, 24, 20]);

        // O16 -> nlat = 32: first = 20, equatorial = 4*16 + 16 = 80
        let o16 = octahedral_pl(32).unwrap();
        assert_eq!(o16.len(), 32);
        assert_eq!(o16[0], 20);
        assert_eq!(o16[15], 80);
        assert_eq!(o16[16], 80);
        assert_eq!(o16[31], 20);

        // O1280 -> nlat = 2560: first = 20, equatorial = 5136
        let o1280 = octahedral_pl(2560).unwrap();
        assert_eq!(o1280[0], 20);
        assert_eq!(o1280[1279], 5136);
        assert_eq!(o1280[1280], 5136);
        assert_eq!(o1280[2559], 20);

        assert!(octahedral_pl(0).is_err());
        assert!(octahedral_pl(7).is_err());
    }

    #[test]
    fn gaussian_grid_spec_regular_and_reduced() {
        let reg = GaussianGridSpec::regular(8, 16).unwrap();
        assert_eq!(reg.nlat, 8);
        assert_eq!(reg.npoints, 128);
        assert!(reg.is_regular);
        assert!(!reg.is_reduced);
        assert!(reg.is_symmetric_ns());
        assert_eq!(reg.row_offsets, vec![0, 16, 32, 48, 64, 80, 96, 112]);
        assert_eq!(reg.row_range(3), Some(48..64));
        assert!(reg.validate_field_len(128).is_ok());
        assert!(reg.validate_field_len(127).is_err());

        let oct = GaussianGridSpec::octahedral(8).unwrap();
        assert_eq!(oct.nlat, 8);
        assert_eq!(oct.npoints, 2 * (20 + 24 + 28 + 32));
        assert!(!oct.is_regular);
        assert!(oct.is_reduced);
        assert!(oct.is_symmetric_ns());
        assert_eq!(oct.max_nloen(), 32);
        assert_eq!(oct.row_offsets, vec![0, 20, 44, 72, 104, 136, 164, 188]);
        assert_eq!(oct.row_range(7), Some(188..208));
        assert!(oct.validate_spectral_truncation(15).is_ok());
        assert!(oct.validate_spectral_truncation(33).is_err());

        // Reject invalid grids
        assert!(GaussianGridSpec::from_nloen(vec![]).is_err());
        assert!(GaussianGridSpec::from_nloen(vec![16, 16, 16]).is_err());
        assert!(GaussianGridSpec::from_nloen(vec![16, 0]).is_err());
        assert!(GaussianGridSpec::from_nloen_i32(&[16, -4]).is_err());

        // Asymmetric grid is valid structurally but rejected for hemispheric spectral transforms
        let asym = GaussianGridSpec::from_nloen(vec![16, 20]).unwrap();
        assert!(!asym.is_symmetric_ns());
        assert!(asym.validate_symmetric_ns().is_err());
    }

    #[test]
    fn nspec2_counts_match_ectrans() {
        assert_eq!(nspec2_for_truncation(0).unwrap(), 2);
        assert_eq!(nspec2_for_truncation(3).unwrap(), 20);
        assert_eq!(nspec2_for_truncation(63).unwrap(), 4_160);
        assert_eq!(nspec2_for_truncation(1279).unwrap(), 1_639_680);
    }

    #[test]
    fn fullpos_float_trait_f32_and_f64() {
        fn roundtrip<T: FullposFloat>(x: f64) -> f64 {
            let v = T::from_f64(x);
            assert!(v.is_finite());
            assert_eq!(T::zero().to_f64(), 0.0);
            assert_eq!(T::one().to_f64(), 1.0);
            assert!(T::EPSILON.to_f64() > 0.0);
            assert_eq!(T::from_f64(-3.5).abs().to_f64(), 3.5);
            assert_eq!(T::from_f64(2.0).min_val(T::from_f64(5.0)).to_f64(), 2.0);
            assert_eq!(T::from_f64(2.0).max_val(T::from_f64(5.0)).to_f64(), 5.0);
            v.to_f64()
        }

        assert!((roundtrip::<f32>(1.25) - 1.25).abs() == 0.0);
        assert!((roundtrip::<f64>(1.25) - 1.25).abs() == 0.0);
        assert!(!f32::NAN.is_finite());
        assert!(!f64::INFINITY.is_finite());
        assert_eq!(PAR_WORK_THRESHOLD, 16_384);
    }
}
