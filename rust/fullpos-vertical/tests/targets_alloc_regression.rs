//! Allocation regression and parallel/serial parity tests for `fullpos-vertical::targets`.
//!
//! Verifies that all five batch target-pressure solvers (`ppleta`, `pplteta`, `ppltp_full`,
//! `fpps_impl` via `height_above_sea_pressures`, and `temperature_pressures`) reuse per-worker
//! scratch via Rayon `try_for_each_init`, keeping heap allocations bounded by `O(num_threads)`
//! as `ncol` scales from 16,384 to 65,536 at `nlev = 137`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use fullpos_core::thread_pool::run_with_threads;
use fullpos_vertical::{
    height_above_orography_pressures, height_above_sea_pressures, ppleta, pplteta, ppltp_full,
    temperature_pressures,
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

fn synthetic_hybrid_grid(
    nlev: usize,
    ncol: usize,
) -> (
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
    Vec<f64>,
) {
    let mut ak = vec![0.0_f64; nlev + 1];
    let mut bk = vec![0.0_f64; nlev + 1];
    for k in 0..=nlev {
        let eta = (k as f64) / (nlev as f64);
        ak[k] = 2000.0 * eta * (1.0 - eta);
        bk[k] = eta * eta;
    }
    ak[0] = 0.0;
    bk[0] = 0.0;
    ak[nlev] = 0.0;
    bk[nlev] = 1.0;

    let ps: Vec<f64> = (0..ncol)
        .map(|j| 95_000.0 + 6_000.0 * ((j % 97) as f64 / 96.0))
        .collect();
    let orog: Vec<f64> = (0..ncol)
        .map(|j| 9.80665 * 500.0 * ((j % 53) as f64 / 52.0))
        .collect();
    let coriolis: Vec<f64> = (0..ncol)
        .map(|j| if j % 2 == 0 { 1.0e-4 } else { -1.0e-4 })
        .collect();

    let mut temp = vec![0.0_f64; ncol * nlev];
    let mut q = vec![0.0_f64; ncol * nlev];
    let mut pv = vec![0.0_f64; ncol * nlev];
    for j in 0..ncol {
        let base = j * nlev;
        let offset = ((j % 31) as f64 - 15.0) * 0.25;
        for k in 0..nlev {
            let frac = (k as f64) / ((nlev - 1) as f64);
            temp[base + k] = 210.0 + 80.0 * frac + offset;
            q[base + k] = 1.0e-5 + 0.012 * frac * frac;
            let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
            pv[base + k] = sign * (8.0e-6 * (1.0 - frac) + 0.2e-6);
        }
    }

    (ak, bk, ps, orog, coriolis, temp, (q, pv).0)
}

fn synthetic_pv(nlev: usize, ncol: usize) -> Vec<f64> {
    let mut pv = vec![0.0_f64; ncol * nlev];
    for j in 0..ncol {
        let base = j * nlev;
        let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
        for k in 0..nlev {
            let frac = (k as f64) / ((nlev - 1) as f64);
            pv[base + k] = sign * (8.0e-6 * (1.0 - frac) + 0.2e-6);
        }
    }
    pv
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
fn targets_allocations_are_o_num_threads_and_match_serial_parity() {
    // Warm up the 4-thread scoped pool before counting allocations.
    run_with_threads(Some(4), || {
        let (ak, bk, ps, orog, _, temp, q) = synthetic_hybrid_grid(137, 512);
        let _ = height_above_sea_pressures(
            &temp,
            Some(&q),
            512,
            137,
            &ak,
            &bk,
            &ps,
            &orog,
            &[500.0, 1500.0, 3000.0],
        )
        .expect("warmup fpps");
    });

    let nlev = 137;
    let heights = [500.0_f64, 1500.0, 3000.0, 5000.0];
    let thetas = [300.0_f64, 315.0, 330.0, 350.0];
    let etas = [10.0_f64, 50.0, 100.0, 130.0];
    let pv_levels = [1.5e-6_f64, 2.0e-6, 3.5e-6];
    let temp_levels = [273.15_f64, 260.0, 240.0];

    let mut fpps_allocs = [0usize; 2];
    let mut pplteta_allocs = [0usize; 2];
    let mut ppleta_allocs = [0usize; 2];
    let mut ppltp_allocs = [0usize; 2];
    let mut temp_allocs = [0usize; 2];

    for (idx, &ncol) in [16_384_usize, 65_536_usize].iter().enumerate() {
        let (ak, bk, ps, orog, coriolis, temp, q) = synthetic_hybrid_grid(nlev, ncol);
        let pv = synthetic_pv(nlev, ncol);

        let (c_fpps, out_fpps) = count_allocs(|| {
            run_with_threads(Some(4), || {
                height_above_sea_pressures(
                    &temp,
                    Some(&q),
                    ncol,
                    nlev,
                    &ak,
                    &bk,
                    &ps,
                    &orog,
                    &heights,
                )
                .expect("height_above_sea_pressures")
            })
        });
        assert_eq!(out_fpps.len(), ncol * heights.len());
        fpps_allocs[idx] = c_fpps;

        let (c_pplteta, out_theta) = count_allocs(|| {
            run_with_threads(Some(4), || {
                pplteta(&temp, Some(&q), ncol, nlev, &ak, &bk, &ps, &thetas).expect("pplteta")
            })
        });
        assert_eq!(out_theta.len(), ncol * thetas.len());
        pplteta_allocs[idx] = c_pplteta;

        let (c_ppleta, out_eta) = count_allocs(|| {
            run_with_threads(Some(4), || ppleta(&ak, &bk, &ps, &etas).expect("ppleta"))
        });
        assert_eq!(out_eta.len(), ncol * etas.len());
        ppleta_allocs[idx] = c_ppleta;

        let (c_ppltp, (out_p, _)) = count_allocs(|| {
            run_with_threads(Some(4), || {
                ppltp_full(
                    &pv, ncol, nlev, &ak, &bk, &ps, &coriolis, &pv_levels, 1.0e-10, 1, false, false,
                )
                .expect("ppltp_full")
            })
        });
        assert_eq!(out_p.len(), ncol * pv_levels.len());
        ppltp_allocs[idx] = c_ppltp;

        let (c_temp, out_temp) = count_allocs(|| {
            run_with_threads(Some(4), || {
                temperature_pressures(&temp, ncol, nlev, &ak, &bk, &ps, &temp_levels)
                    .expect("temperature_pressures")
            })
        });
        assert_eq!(out_temp.len(), ncol * temp_levels.len());
        temp_allocs[idx] = c_temp;
    }

    eprintln!(
        "targets allocs (16384 -> 65536): fpps={:?}, pplteta={:?}, ppleta={:?}, ppltp={:?}, temp={:?}",
        fpps_allocs, pplteta_allocs, ppleta_allocs, ppltp_allocs, temp_allocs
    );

    // Acceptance criteria: height_above_sea_pressures drops from 2,819 to < 70 on ncol=65536,
    // and all 5 solvers stay bounded O(num_threads) instead of scaling 4x with ncol.
    assert!(
        fpps_allocs[1] < 70,
        "height_above_sea_pressures allocated {} times at ncol=65536 (expected < 70)",
        fpps_allocs[1]
    );
    assert!(
        fpps_allocs[1] <= fpps_allocs[0] + 30,
        "height_above_sea_pressures scaled with ncol: {:?}",
        fpps_allocs
    );
    assert!(
        pplteta_allocs[1] < 40 && pplteta_allocs[1] <= pplteta_allocs[0] + 20,
        "pplteta scaled with ncol: {:?}",
        pplteta_allocs
    );
    assert!(
        ppleta_allocs[1] < 30 && ppleta_allocs[1] <= ppleta_allocs[0] + 15,
        "ppleta scaled with ncol: {:?}",
        ppleta_allocs
    );
    assert!(
        ppltp_allocs[1] < 40 && ppltp_allocs[1] <= ppltp_allocs[0] + 20,
        "ppltp_full scaled with ncol: {:?}",
        ppltp_allocs
    );
    assert!(
        temp_allocs[1] < 70 && temp_allocs[1] <= temp_allocs[0] + 30,
        "temperature_pressures scaled with ncol: {:?}",
        temp_allocs
    );

    // Parallel (4T) vs serial (1T) parity on both exact-multiple (512) and non-multiple (517) ncol.
    for &ncol in &[512_usize, 517_usize] {
        let (ak, bk, ps, orog, coriolis, temp, q) = synthetic_hybrid_grid(nlev, ncol);
        let pv = synthetic_pv(nlev, ncol);

        let par_sea = run_with_threads(Some(4), || {
            height_above_sea_pressures(&temp, Some(&q), ncol, nlev, &ak, &bk, &ps, &orog, &heights)
                .expect("par sea")
        });
        let ser_sea = run_with_threads(Some(1), || {
            height_above_sea_pressures(&temp, Some(&q), ncol, nlev, &ak, &bk, &ps, &orog, &heights)
                .expect("ser sea")
        });
        assert_close(
            "height_above_sea_pressures",
            &par_sea,
            &ser_sea,
            1e-11,
            1e-12,
        );

        let par_orog = run_with_threads(Some(4), || {
            height_above_orography_pressures(
                &temp, None, ncol, nlev, &ak, &bk, &ps, &orog, &heights,
            )
            .expect("par orog")
        });
        let ser_orog = run_with_threads(Some(1), || {
            height_above_orography_pressures(
                &temp, None, ncol, nlev, &ak, &bk, &ps, &orog, &heights,
            )
            .expect("ser orog")
        });
        assert_close(
            "height_above_orography_pressures",
            &par_orog,
            &ser_orog,
            1e-11,
            1e-12,
        );

        let par_eta = run_with_threads(Some(4), || ppleta(&ak, &bk, &ps, &etas).expect("par eta"));
        let ser_eta = run_with_threads(Some(1), || ppleta(&ak, &bk, &ps, &etas).expect("ser eta"));
        assert_close("ppleta", &par_eta, &ser_eta, 1e-11, 1e-12);

        let par_theta = run_with_threads(Some(4), || {
            pplteta(&temp, Some(&q), ncol, nlev, &ak, &bk, &ps, &thetas).expect("par theta")
        });
        let ser_theta = run_with_threads(Some(1), || {
            pplteta(&temp, Some(&q), ncol, nlev, &ak, &bk, &ps, &thetas).expect("ser theta")
        });
        assert_close("pplteta", &par_theta, &ser_theta, 1e-11, 1e-12);

        let (par_pv_p, par_pv_cp) = run_with_threads(Some(4), || {
            ppltp_full(
                &pv, ncol, nlev, &ak, &bk, &ps, &coriolis, &pv_levels, 1.0e-10, 1, false, true,
            )
            .expect("par ppltp")
        });
        let (ser_pv_p, ser_pv_cp) = run_with_threads(Some(1), || {
            ppltp_full(
                &pv, ncol, nlev, &ak, &bk, &ps, &coriolis, &pv_levels, 1.0e-10, 1, false, true,
            )
            .expect("ser ppltp")
        });
        assert_close("ppltp_full.p", &par_pv_p, &ser_pv_p, 1e-11, 1e-12);
        assert_close("ppltp_full.cp", &par_pv_cp, &ser_pv_cp, 1e-11, 1e-12);

        let par_t = run_with_threads(Some(4), || {
            temperature_pressures(&temp, ncol, nlev, &ak, &bk, &ps, &temp_levels).expect("par temp")
        });
        let ser_t = run_with_threads(Some(1), || {
            temperature_pressures(&temp, ncol, nlev, &ak, &bk, &ps, &temp_levels).expect("ser temp")
        });
        assert_close("temperature_pressures", &par_t, &ser_t, 1e-11, 1e-12);
    }
}
