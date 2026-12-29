//! Allocation regression and parallel/serial parity tests for `fullpos-physics::mcica`.
//!
//! Verifies that MCICA reuses per-worker `ColScratch` via Rayon `for_each_init`, keeping
//! heap allocations bounded by `O(num_threads)` (< 100 allocations on `ncol = 65536`,
//! `nlev = 137`, `rayon_threads = 4`) instead of scaling with `ncol / 256`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use fullpos_core::thread_pool::run_with_threads;
use fullpos_physics::mcica::{
    diagnose_mcica_clouds_batch_with_constants, diagnose_mcica_generator_batch,
};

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

struct McicaInputs {
    pzf: Vec<f64>,
    cf: Vec<f64>,
    qlw: Vec<f64>,
    qiw: Vec<f64>,
    qsw: Vec<f64>,
    lat: Vec<f64>,
    lon: Vec<f64>,
    rlc_cf: Vec<f64>,
    rlc_cw: Vec<f64>,
    sigma: Vec<f64>,
    pt: Vec<f64>,
    pap: Vec<f64>,
}

fn synthetic_mcica_inputs(nlev: usize, ncol: usize) -> McicaInputs {
    let n = nlev * ncol;
    let mut pzf = vec![0.0_f64; n];
    let mut cf = vec![0.0_f64; n];
    let mut qlw = vec![0.0_f64; n];
    let mut qiw = vec![0.0_f64; n];
    let mut qsw = vec![0.0_f64; n];
    let mut pt = vec![0.0_f64; n];
    let mut pap = vec![0.0_f64; n];
    let rlc_cf = vec![2.0_f64; n];
    let rlc_cw = vec![1.0_f64; n];
    let sigma = vec![0.75_f64; n];

    for k in 0..nlev {
        let frac = (k as f64) / ((nlev - 1) as f64);
        let row = k * ncol;
        let z_km = 20.0 * (1.0 - frac);
        let t_k = 215.0 + 75.0 * frac;
        let p_k = 100.0 + 100_000.0 * frac * frac;
        for j in 0..ncol {
            let idx = row + j;
            pzf[idx] = z_km;
            pt[idx] = t_k;
            pap[idx] = p_k;
            let in_cloud = k > nlev / 3 && k < (2 * nlev) / 3;
            cf[idx] = if in_cloud {
                0.2 + 0.6 * ((j % 17) as f64 / 16.0)
            } else {
                0.0
            };
            qlw[idx] = if in_cloud { 1.0e-4 } else { 0.0 };
            qiw[idx] = if in_cloud { 5.0e-5 } else { 0.0 };
            qsw[idx] = if in_cloud { 2.0e-5 } else { 0.0 };
        }
    }

    let lat: Vec<f64> = (0..ncol)
        .map(|j| -1.2 + 2.4 * ((j % 181) as f64 / 180.0))
        .collect();
    let lon: Vec<f64> = (0..ncol)
        .map(|j| std::f64::consts::TAU * ((j % 360) as f64 / 360.0))
        .collect();

    McicaInputs {
        pzf,
        cf,
        qlw,
        qiw,
        qsw,
        lat,
        lon,
        rlc_cf,
        rlc_cw,
        sigma,
        pt,
        pap,
    }
}

fn assert_close(label: &str, a: &[f64], b: &[f64], rtol: f64, atol: f64) {
    assert_eq!(a.len(), b.len(), "{label}: length mismatch");
    for (i, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
        if va.is_nan() && vb.is_nan() {
            continue;
        }
        let tol = atol + rtol * vb.abs();
        let diff = (va - vb).abs();
        assert!(
            diff <= tol,
            "{label}: mismatch at index {i}: par={va} ser={vb} diff={diff} tol={tol}"
        );
    }
}

#[test]
fn mcica_allocations_are_o_num_threads_and_match_serial_parity() {
    let nlev = 137;
    let nx_loc = 2;

    // Warm up the 4-thread scoped pool before measuring allocations.
    run_with_threads(Some(4), || {
        let inp = synthetic_mcica_inputs(nlev, 512);
        let _ = diagnose_mcica_generator_batch(
            &inp.pzf,
            &inp.cf,
            &inp.qlw,
            &inp.qiw,
            &inp.qsw,
            &inp.lat,
            &inp.lon,
            &inp.rlc_cf,
            &inp.rlc_cw,
            &inp.sigma,
            nlev,
            512,
            nx_loc,
            false,
            false,
            None,
        )
        .expect("warmup mcica");
    });

    let mut mcica_allocs = [0usize; 2];
    for (idx, &ncol) in [16_384_usize, 65_536_usize].iter().enumerate() {
        let inp = synthetic_mcica_inputs(nlev, ncol);
        let (count, batch) = count_allocs(|| {
            run_with_threads(Some(4), || {
                diagnose_mcica_generator_batch(
                    &inp.pzf,
                    &inp.cf,
                    &inp.qlw,
                    &inp.qiw,
                    &inp.qsw,
                    &inp.lat,
                    &inp.lon,
                    &inp.rlc_cf,
                    &inp.rlc_cw,
                    &inp.sigma,
                    nlev,
                    ncol,
                    nx_loc,
                    false,
                    false,
                    None,
                )
                .expect("mcica batch")
            })
        });
        assert_eq!(batch.kncldy.len(), ncol);
        mcica_allocs[idx] = count;
    }

    eprintln!("mcica allocs (16384 -> 65536): {:?}", mcica_allocs);

    // Acceptance criterion: MCICA drops from 4,616 allocations to under 100 on ncol=65536
    // and stays bounded O(num_threads) as ncol grows 4x.
    assert!(
        mcica_allocs[1] < 100,
        "MCICA allocated {} times at ncol=65536 (expected < 100)",
        mcica_allocs[1]
    );
    assert!(
        mcica_allocs[1] <= mcica_allocs[0] + 40,
        "MCICA allocations scaled with ncol: {:?}",
        mcica_allocs
    );

    // Parallel (4T) vs serial (1T) parity on exact-multiple (512) and non-multiple (517) ncol.
    for &ncol in &[512_usize, 517_usize] {
        let inp = synthetic_mcica_inputs(nlev, ncol);
        let par_gen = run_with_threads(Some(4), || {
            diagnose_mcica_generator_batch(
                &inp.pzf,
                &inp.cf,
                &inp.qlw,
                &inp.qiw,
                &inp.qsw,
                &inp.lat,
                &inp.lon,
                &inp.rlc_cf,
                &inp.rlc_cw,
                &inp.sigma,
                nlev,
                ncol,
                nx_loc,
                false,
                false,
                None,
            )
            .expect("par gen")
        });
        let ser_gen = run_with_threads(Some(1), || {
            diagnose_mcica_generator_batch(
                &inp.pzf,
                &inp.cf,
                &inp.qlw,
                &inp.qiw,
                &inp.qsw,
                &inp.lat,
                &inp.lon,
                &inp.rlc_cf,
                &inp.rlc_cw,
                &inp.sigma,
                nlev,
                ncol,
                nx_loc,
                false,
                false,
                None,
            )
            .expect("ser gen")
        });
        assert_eq!(par_gen.kncldy, ser_gen.kncldy);
        assert_close(
            "mcica_gen.liq",
            &par_gen.pliqwcin_s,
            &ser_gen.pliqwcin_s,
            1e-11,
            1e-12,
        );
        assert_close(
            "mcica_gen.ice",
            &par_gen.picewcin_s,
            &ser_gen.picewcin_s,
            1e-11,
            1e-12,
        );
        assert_close(
            "mcica_gen.snw",
            &par_gen.psnowcin_s,
            &ser_gen.psnowcin_s,
            1e-11,
            1e-12,
        );

        let par_cld = run_with_threads(Some(4), || {
            diagnose_mcica_clouds_batch_with_constants(
                &inp.cf,
                &inp.qlw,
                &inp.qiw,
                &inp.qsw,
                &inp.rlc_cf,
                &inp.rlc_cw,
                &inp.lat,
                &inp.lon,
                &inp.sigma,
                &inp.pt,
                &inp.pap,
                nlev,
                ncol,
                nx_loc,
                false,
                false,
                None,
                None,
                None,
            )
            .expect("par cld")
        });
        let ser_cld = run_with_threads(Some(1), || {
            diagnose_mcica_clouds_batch_with_constants(
                &inp.cf,
                &inp.qlw,
                &inp.qiw,
                &inp.qsw,
                &inp.rlc_cf,
                &inp.rlc_cw,
                &inp.lat,
                &inp.lon,
                &inp.sigma,
                &inp.pt,
                &inp.pap,
                nlev,
                ncol,
                nx_loc,
                false,
                false,
                None,
                None,
                None,
            )
            .expect("ser cld")
        });
        assert_eq!(par_cld.kncldy, ser_cld.kncldy);
        assert_close(
            "mcica_cld.liq",
            &par_cld.pliqwcin_s,
            &ser_cld.pliqwcin_s,
            1e-11,
            1e-12,
        );
        assert_close(
            "mcica_cld.ice",
            &par_cld.picewcin_s,
            &ser_cld.picewcin_s,
            1e-11,
            1e-12,
        );
        assert_close(
            "mcica_cld.snw",
            &par_cld.psnowcin_s,
            &ser_cld.psnowcin_s,
            1e-11,
            1e-12,
        );
    }
}
