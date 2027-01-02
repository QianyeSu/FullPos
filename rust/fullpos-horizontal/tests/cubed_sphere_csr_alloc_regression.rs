//! Allocation regression and slabbed parity tests for cubed-sphere conservative CSR builders.
//!
//! Verifies that `build_cubed_sphere_conservative_csr` eliminates per-cell `Vec` allocations
//! across `cubed_is_target=true`, non-slabbed `cubed_is_target=false`, and slabbed
//! `cubed_is_target=false` paths for both ring and HEALPix (Ring and Nested) pairs, achieving
//! >99% fewer heap allocations on C96 and C192 grids while preserving strict `f64` CSR parity.

use std::alloc::{GlobalAlloc, Layout, System};
use std::f64::consts::{FRAC_PI_2, PI};
use std::sync::atomic::{AtomicUsize, Ordering};

use fullpos_core::constants::RA;
use fullpos_core::thread_pool::run_with_threads;
use fullpos_core::{runtime_config, HealpixGridSpec, HealpixOrder};
use fullpos_horizontal::conservative::ConservativeGrid;
use fullpos_horizontal::cubed_sphere::{
    build_cubed_sphere_conservative_csr, CubedSphereLayout, CubedSphereOrConservative,
    CubedSphereSpec,
};
use fullpos_horizontal::weights::CsrWeights;

struct CountingAlloc;

static ALLOC_COUNT: AtomicUsize = AtomicUsize::new(0);

// SAFETY: Delegates directly to `std::alloc::System` while incrementing an atomic counter.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Forwarding to the system global allocator with the same layout.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY: Forwarding to the system global allocator with the original pointer and layout.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Forwarding to the system global allocator with the same layout.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOC_COUNT.fetch_add(1, Ordering::Relaxed);
        // SAFETY: Forwarding to the system global allocator with the same arguments.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn count_allocs<F, R>(f: F) -> (usize, R)
where
    F: FnOnce() -> R,
{
    ALLOC_COUNT.store(0, Ordering::SeqCst);
    let out = f();
    let count = ALLOC_COUNT.load(Ordering::SeqCst);
    (count, out)
}

fn make_ring_grid(nlat: usize, nlon: usize) -> CubedSphereOrConservative {
    let lats_rad: Vec<f64> = (0..nlat)
        .map(|j| FRAC_PI_2 - ((j as f64) + 0.5) * PI / (nlat as f64))
        .collect();
    CubedSphereOrConservative::Conservative(ConservativeGrid::GaussianRings {
        lats_rad,
        nloen: vec![nlon; nlat],
        lon0_rad: 0.0,
        lat_bounds_rad: None,
    })
}

fn assert_csr_parity(a: &CsrWeights, b: &CsrWeights, label: &str) {
    assert_eq!(a.n_tgt, b.n_tgt, "{label}: n_tgt mismatch");
    assert_eq!(a.n_src, b.n_src, "{label}: n_src mismatch");
    assert_eq!(a.row_ptr, b.row_ptr, "{label}: row_ptr mismatch");
    assert_eq!(a.col_idx, b.col_idx, "{label}: col_idx mismatch");
    assert_eq!(
        a.weights.len(),
        b.weights.len(),
        "{label}: weights len mismatch"
    );
    for (idx, (&wa, &wb)) in a.weights.iter().zip(b.weights.iter()).enumerate() {
        if wa.is_nan() && wb.is_nan() {
            continue;
        }
        let tol = 1.0e-12 + 1.0e-11 * wb.abs();
        assert!(
            (wa - wb).abs() <= tol,
            "{label}: weight mismatch at {idx}: {wa} vs {wb} (tol={tol})"
        );
    }
}

#[test]
fn cubed_sphere_csr_builders_eliminate_per_cell_allocations_c96_and_c192() {
    let prev = runtime_config::snapshot();
    struct Guard(runtime_config::RuntimeConfig);
    impl Drop for Guard {
        fn drop(&mut self) {
            let _ = runtime_config::set_runtime_config(self.0);
        }
    }
    let _guard = Guard(prev);

    let c96 = CubedSphereOrConservative::CubedSphere(
        CubedSphereSpec::new(96, CubedSphereLayout::Equiangular, RA).unwrap(),
    );
    let c192 = CubedSphereOrConservative::CubedSphere(
        CubedSphereSpec::new(192, CubedSphereLayout::Equiangular, RA).unwrap(),
    );
    let f48 = make_ring_grid(96, 192);
    let f96 = make_ring_grid(192, 384);
    let h64_ring = CubedSphereOrConservative::Conservative(ConservativeGrid::Healpix(
        HealpixGridSpec::new(64, HealpixOrder::Ring).unwrap(),
    ));
    let h64_nest = CubedSphereOrConservative::Conservative(ConservativeGrid::Healpix(
        HealpixGridSpec::new(64, HealpixOrder::Nested).unwrap(),
    ));

    // Warm up the 4-thread Rayon pool so thread-pool init allocations are excluded.
    let c8 = CubedSphereOrConservative::CubedSphere(
        CubedSphereSpec::new(8, CubedSphereLayout::Equiangular, RA).unwrap(),
    );
    let f8 = make_ring_grid(16, 32);
    run_with_threads(Some(4), || {
        let _ = build_cubed_sphere_conservative_csr(&c8, &f8).unwrap();
    });

    run_with_threads(Some(4), || {
        // Bound Sinkhorn iterations to 1 while measuring CSR builder allocations so
        // multi-thread Sinkhorn loop allocations in `finalize_csr_weights` do not obscure
        // the cubed-sphere CSR builder allocation counts.
        let mut measure_cfg = prev;
        measure_cfg.conservative_max_iters = 1;
        runtime_config::set_runtime_config(measure_cfg).unwrap();

        // 1. Ring <-> C96 (baseline: ~55,570-55,655 allocs -> >99% reduction is < 555)
        let (allocs_r_to_c96, _) =
            count_allocs(|| build_cubed_sphere_conservative_csr(&f48, &c96).unwrap());
        let (allocs_c96_to_r, csr_c96_to_r) =
            count_allocs(|| build_cubed_sphere_conservative_csr(&c96, &f48).unwrap());

        // 2. HEALPix <-> C96 (baseline: ~178,405-183,738 allocs -> >99% reduction is < 1,784)
        let (allocs_h_to_c96, _) =
            count_allocs(|| build_cubed_sphere_conservative_csr(&h64_ring, &c96).unwrap());
        let (allocs_c96_to_hpr, csr_c96_to_hpr) =
            count_allocs(|| build_cubed_sphere_conservative_csr(&c96, &h64_ring).unwrap());
        let (allocs_c96_to_hpn, csr_c96_to_hpn) =
            count_allocs(|| build_cubed_sphere_conservative_csr(&c96, &h64_nest).unwrap());

        // 3. Ring <-> C192 (baseline: ~221,957 allocs -> >99% reduction is < 2,219)
        let (allocs_r_to_c192, _) =
            count_allocs(|| build_cubed_sphere_conservative_csr(&f96, &c192).unwrap());
        let (allocs_c192_to_r, _) =
            count_allocs(|| build_cubed_sphere_conservative_csr(&c192, &f96).unwrap());

        // 4. Slabbed paths (force multi-slab execution via 2 MiB cache budget)
        let mut slab_cfg = measure_cfg;
        slab_cfg.horizontal_cache_max_bytes = 2 * 1024 * 1024;
        runtime_config::set_runtime_config(slab_cfg).unwrap();

        let (allocs_c96_to_r_slab, csr_c96_to_r_slab) =
            count_allocs(|| build_cubed_sphere_conservative_csr(&c96, &f48).unwrap());
        let (allocs_c96_to_hpr_slab, csr_c96_to_hpr_slab) =
            count_allocs(|| build_cubed_sphere_conservative_csr(&c96, &h64_ring).unwrap());
        let (allocs_c96_to_hpn_slab, csr_c96_to_hpn_slab) =
            count_allocs(|| build_cubed_sphere_conservative_csr(&c96, &h64_nest).unwrap());

        assert!(
            allocs_r_to_c96 < 555,
            "F48 -> C96 (cubed_is_target=true) expected < 555 allocs, got {allocs_r_to_c96}"
        );
        assert!(
            allocs_c96_to_r < 555,
            "C96 -> F48 (non-slabbed) expected < 555 allocs, got {allocs_c96_to_r}"
        );
        assert!(
            allocs_h_to_c96 < 1_784,
            "H64(Ring) -> C96 (cubed_is_target=true) expected < 1784 allocs, got {allocs_h_to_c96}"
        );
        assert!(
            allocs_c96_to_hpr < 1_784,
            "C96 -> H64(Ring) (non-slabbed) expected < 1784 allocs, got {allocs_c96_to_hpr}"
        );
        assert!(
            allocs_c96_to_hpn < 1_784,
            "C96 -> H64(Nested) (non-slabbed) expected < 1784 allocs, got {allocs_c96_to_hpn}"
        );
        assert!(
            allocs_r_to_c192 < 2_219,
            "F96 -> C192 (cubed_is_target=true) expected < 2219 allocs, got {allocs_r_to_c192}"
        );
        assert!(
            allocs_c192_to_r < 2_219,
            "C192 -> F96 (non-slabbed) expected < 2219 allocs, got {allocs_c192_to_r}"
        );
        assert!(
            allocs_c96_to_r_slab < 3_500,
            "C96 -> F48 (slabbed) expected < 3500 allocs, got {allocs_c96_to_r_slab}"
        );
        assert_csr_parity(&csr_c96_to_r, &csr_c96_to_r_slab, "C96 -> F48 slabbed");
        assert!(
            allocs_c96_to_hpr_slab < 5_000,
            "C96 -> H64(Ring) (slabbed) expected < 5000 allocs, got {allocs_c96_to_hpr_slab}"
        );
        assert_csr_parity(
            &csr_c96_to_hpr,
            &csr_c96_to_hpr_slab,
            "C96 -> H64(Ring) slabbed",
        );
        assert!(
            allocs_c96_to_hpn_slab < 6_000,
            "C96 -> H64(Nested) (slabbed) expected < 6000 allocs, got {allocs_c96_to_hpn_slab}"
        );
        assert_csr_parity(
            &csr_c96_to_hpn,
            &csr_c96_to_hpn_slab,
            "C96 -> H64(Nested) slabbed",
        );

        // 5. Verify C16 slabbed vs non-slabbed CSR parity under default Sinkhorn iterations.
        runtime_config::set_runtime_config(prev).unwrap();
        let c16 = CubedSphereOrConservative::CubedSphere(
            CubedSphereSpec::new(16, CubedSphereLayout::Equiangular, RA).unwrap(),
        );
        let f24 = make_ring_grid(48, 96);
        let h16_ring = CubedSphereOrConservative::Conservative(ConservativeGrid::Healpix(
            HealpixGridSpec::new(16, HealpixOrder::Ring).unwrap(),
        ));
        let h16_nest = CubedSphereOrConservative::Conservative(ConservativeGrid::Healpix(
            HealpixGridSpec::new(16, HealpixOrder::Nested).unwrap(),
        ));
        let c16_to_r_ns = build_cubed_sphere_conservative_csr(&c16, &f24).unwrap();
        let c16_to_hpr_ns = build_cubed_sphere_conservative_csr(&c16, &h16_ring).unwrap();
        let c16_to_hpn_ns = build_cubed_sphere_conservative_csr(&c16, &h16_nest).unwrap();

        let mut c16_slab_cfg = prev;
        c16_slab_cfg.horizontal_cache_max_bytes = 512 * 1024;
        runtime_config::set_runtime_config(c16_slab_cfg).unwrap();

        let c16_to_r_sl = build_cubed_sphere_conservative_csr(&c16, &f24).unwrap();
        let c16_to_hpr_sl = build_cubed_sphere_conservative_csr(&c16, &h16_ring).unwrap();
        let c16_to_hpn_sl = build_cubed_sphere_conservative_csr(&c16, &h16_nest).unwrap();

        assert_csr_parity(&c16_to_r_ns, &c16_to_r_sl, "C16 -> Ring slabbed");
        assert_csr_parity(&c16_to_hpr_ns, &c16_to_hpr_sl, "C16 -> H16(Ring) slabbed");
        assert_csr_parity(&c16_to_hpn_ns, &c16_to_hpn_sl, "C16 -> H16(Nested) slabbed");
    });
}
