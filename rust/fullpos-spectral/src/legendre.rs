//! ECMWF `ecTrans` associated Legendre polynomials (`TPM_POL` / `SUPOL` / `SULEG`) and
//! symmetric/antisymmetric DGEMM Legendre transforms (`LEINV` / `LEDIR`).
//!
//! Reference upstream routines:
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/tpm_pol.F90`
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/supol_mod.F90`
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/suleg_mod.F90`
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/leinv_mod.F90`
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/ledir_mod.F90`
//!
//! Polynomials are computed in `f64` up to **`n = trunc + 1`** using ECMWF's Belousov
//! 4-point recurrence with IFS normalization (`0.5 * integral_{-1}^1 [P_n^m(mu)]^2 dmu = 1`,
//! no Condon-Shortley `(-1)^m` phase), matching `SULEG` (`LUSE_BELUSOV = .TRUE.`).
//!
//! Memory efficiency:
//! - Stores only the northern hemisphere (`ndgnh = nlat / 2`), and for reduced grids stores
//!   only the active `ndglu[m]` rows starting at `lat_starts[m]` per zonal wavenumber `m`.
//! - Evaluates latitudes in cache-resident rolling 3-row strips (`STRIP_LATS = 8`) in parallel
//!   across disjoint row bands via `rayon`, writing contiguous column slices directly into
//!   preallocated `faer::Mat<f64>` blocks without materializing full-triangle latitude tiles.

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatMut, Par};
use fullpos_core::streaming::par_for_each_vec_with_scratch;
use fullpos_core::{nspec2_for_truncation, FullposError, Result};

use crate::gauss::GaussianQuadrature;
use crate::geometry::SpectralGeometry;

/// Fixed latitude strip width for the rolling 3-row Belousov evaluator (64 bytes = 1 cache line).
const STRIP_LATS: usize = 8;

/// Re-anchor stride for the angle-addition trigonometric recurrence (`k % 64 == 0`).
const TRIG_REANCHOR_STRIDE: usize = 64;

/// Populate `cos_k[k] = cos(k * theta)` and `sin_k[k] = sin(k * theta)` for `k = 0..=insmax`
/// using a stride-64 angle-addition recurrence seeded from `theta.sin_cos()`.
#[inline]
fn fill_trig_table(theta: f64, insmax: usize, cos_k: &mut [f64], sin_k: &mut [f64]) {
    cos_k[0] = 1.0_f64;
    sin_k[0] = 0.0_f64;
    if insmax == 0 {
        return;
    }
    let (s1, c1) = theta.sin_cos();
    sin_k[1] = s1;
    cos_k[1] = c1;
    let mut s = s1;
    let mut c = c1;
    for k in 2..=insmax {
        if k.is_multiple_of(TRIG_REANCHOR_STRIDE) {
            let (sk, ck) = ((k as f64) * theta).sin_cos();
            s = sk;
            c = ck;
        } else {
            let next_s = s * c1 + c * s1;
            let next_c = c * c1 - s * s1;
            s = next_s;
            c = next_c;
        }
        sin_k[k] = s;
        cos_k[k] = c;
    }
}

/// Cache-resident per-worker scratch for rolling 3-row Belousov evaluation over a strip
/// of up to [`STRIP_LATS`] latitudes in Structure-of-Arrays layout `[3][insmax + 1][STRIP_LATS]`.
struct RollingStripScratch {
    row_nm2: Vec<[f64; STRIP_LATS]>,
    row_nm1: Vec<[f64; STRIP_LATS]>,
    row_n: Vec<[f64; STRIP_LATS]>,
    cos_k: Vec<[f64; STRIP_LATS]>,
    sin_k: Vec<[f64; STRIP_LATS]>,
}

impl RollingStripScratch {
    fn new(insmax: usize) -> Self {
        let len = insmax + 1;
        Self {
            row_nm2: vec![[0.0_f64; STRIP_LATS]; len],
            row_nm1: vec![[0.0_f64; STRIP_LATS]; len],
            row_n: vec![[0.0_f64; STRIP_LATS]; len],
            cos_k: vec![[0.0_f64; STRIP_LATS]; len],
            sin_k: vec![[0.0_f64; STRIP_LATS]; len],
        }
    }

    #[cfg(test)]
    fn rolling_rows_bytes(insmax: usize) -> usize {
        3 * (insmax + 1) * std::mem::size_of::<[f64; STRIP_LATS]>()
    }

    #[cfg(test)]
    fn total_bytes(insmax: usize) -> usize {
        5 * (insmax + 1) * std::mem::size_of::<[f64; STRIP_LATS]>()
    }
}

/// Copy a contiguous slice `src` into column `col` of a column-major `MatMut` starting at row
/// `dst_start` via a direct contiguous slice write.
#[inline]
fn write_col_slice(mat: &mut MatMut<'_, f64>, col: usize, dst_start: usize, src: &[f64]) {
    let mut col_view = mat.as_mut().col_mut(col);
    if let Some(contig) = col_view.as_mut().try_as_col_major_mut() {
        contig.as_slice_mut()[dst_start..dst_start + src.len()].copy_from_slice(src);
    } else {
        for (i, &val) in src.iter().enumerate() {
            col_view[dst_start + i] = val;
        }
    }
}

/// Partition `0..nlat` into disjoint latitude bands for parallel or sequential evaluation.
fn legendre_band_ranges(nlat: usize, use_par: bool) -> Vec<(usize, usize)> {
    if nlat == 0 {
        return Vec::new();
    }
    if !use_par {
        return vec![(0, nlat)];
    }
    let threads = fullpos_core::thread_pool::active_rayon_threads().max(1);
    let target_bands = threads.saturating_mul(4).max(1);
    let config_tile = fullpos_core::runtime_config::legendre_setup_lat_tile().max(1);
    let min_band_for_cap = nlat.div_ceil(target_bands);
    let raw_band = config_tile.max(min_band_for_cap).min(nlat);
    let band_size = if raw_band >= STRIP_LATS {
        raw_band.div_ceil(STRIP_LATS).saturating_mul(STRIP_LATS)
    } else {
        raw_band
    }
    .min(nlat)
    .max(1);

    let mut ranges = Vec::with_capacity(nlat.div_ceil(band_size));
    let mut start = 0_usize;
    while start < nlat {
        let end = (start + band_size).min(nlat);
        ranges.push((start, end));
        start = end;
    }
    ranges
}

/// Triangular lower-packed index for `(n, m)` with `0 <= m <= n`.
#[inline]
fn tri_idx(n: usize, m: usize) -> usize {
    n * (n + 1) / 2 + m
}

/// Precomputed `TPM_POL` Belousov recurrence coefficients and `ZFN` Fourier expansion table
/// up to degree `insmax`.
struct PolCoeffs {
    insmax: usize,
    zfn: Vec<f64>,
    dda: Vec<f64>,
    ddh: Vec<f64>,
    ddc: Vec<f64>,
    ddd: Vec<f64>,
    dde: Vec<f64>,
}

impl PolCoeffs {
    /// Build `ZFN` and `TPM_POL::INI_POL` tables up to degree `insmax` (`nsmax + 1`).
    fn build(insmax: usize) -> Self {
        let tri_len = (insmax + 1) * (insmax + 2) / 2;

        // ZFN(jn, jk) for 0 <= jk <= jn <= insmax (suleg_mod.F90 lines 414-426).
        let mut zfn = vec![0.0_f64; tri_len];
        zfn[tri_idx(0, 0)] = 2.0_f64;
        let mut zfnn = 2.0_f64;
        for jn in 1..=insmax {
            let jnf = jn as f64;
            zfnn *= (1.0_f64 - 0.25_f64 / (jnf * jnf)).sqrt();
            let iodd = jn % 2;
            let row_base = tri_idx(jn, 0);
            zfn[row_base + jn] = zfnn;
            let mut jgl = 2_usize;
            while jgl <= jn.saturating_sub(iodd) {
                let num = ((jgl - 1) as f64) * ((2 * jn - jgl + 2) as f64);
                let den = (jgl as f64) * ((2 * jn - jgl + 1) as f64);
                zfn[row_base + jn - jgl] = zfn[row_base + jn - jgl + 2] * (num / den);
                jgl += 2;
            }
        }

        // TPM_POL::INI_POL (tpm_pol.F90 lines 42-51, 86-100).
        let mut dda = vec![0.0_f64; insmax + 1];
        let mut ddh = vec![0.0_f64; insmax + 1];
        for jn in 1..=insmax {
            let n = jn as f64;
            dda[jn] = 1.0_f64 / (n * (n + 1.0_f64)).sqrt();
            ddh[jn] = ((2.0_f64 * n + 1.0_f64) / (2.0_f64 * n)).sqrt();
        }

        let mut ddc = vec![0.0_f64; tri_len];
        let mut ddd = vec![0.0_f64; tri_len];
        let mut dde = vec![0.0_f64; tri_len];
        for jn in 3..=insmax {
            let n = jn as f64;
            let row_base = tri_idx(jn, 0);
            for jm in 2..jn {
                let m = jm as f64;
                ddc[row_base + jm] =
                    (((2.0_f64 * n + 1.0_f64) * (n + m - 1.0_f64) * (n + m - 3.0_f64))
                        / ((2.0_f64 * n - 3.0_f64) * (n + m) * (n + m - 2.0_f64)))
                        .sqrt();
                ddd[row_base + jm] =
                    (((2.0_f64 * n + 1.0_f64) * (n + m - 1.0_f64) * (n - m + 1.0_f64))
                        / ((2.0_f64 * n - 1.0_f64) * (n + m) * (n + m - 2.0_f64)))
                        .sqrt();
                dde[row_base + jm] = (((2.0_f64 * n + 1.0_f64) * (n - m))
                    / ((2.0_f64 * n - 1.0_f64) * (n + m)))
                    .sqrt();
            }
        }

        Self {
            insmax,
            zfn,
            dda,
            ddh,
            ddc,
            ddd,
            dde,
        }
    }

    /// Evaluate `\bar{P}_n^m(mu)` for all `0 <= m <= n <= insmax` into a lower-packed triangle
    /// indexed by `tri_idx(n, m)`, matching `supol_mod.F90` verbatim.
    #[cfg(test)]
    fn eval_triangle(&self, mu: f64, out_tri: &mut [f64], cos_k: &mut [f64], sin_k: &mut [f64]) {
        self.eval_triangle_with_sin(mu, None, out_tri, cos_k, sin_k);
    }

    fn eval_triangle_with_sin(
        &self,
        mu: f64,
        sin_theta: Option<f64>,
        out_tri: &mut [f64],
        cos_k: &mut [f64],
        sin_k: &mut [f64],
    ) {
        let insmax = self.insmax;
        let tri_len = (insmax + 1) * (insmax + 2) / 2;
        debug_assert_eq!(out_tri.len(), tri_len);

        if !mu.is_finite() {
            out_tri.fill(f64::NAN);
            return;
        }

        let zdlx = mu.clamp(-1.0_f64, 1.0_f64);
        let zdlsita = match sin_theta {
            Some(s) => s.clamp(0.0_f64, 1.0_f64),
            None => (1.0_f64 - zdlx * zdlx).max(0.0_f64).sqrt(),
        };
        let zdl1sita;

        // Pole guard from supol_mod.F90 lines 95-101, snapping cos_k/sin_k cleanly at +-1
        // so P_n^m(+-1) == 0.0 identically for all m >= 1 with zero acos/sin(k*pi) leakage.
        if zdlsita.abs() <= f64::EPSILON.sqrt() {
            let sign = if zdlx >= 0.0_f64 { 1.0_f64 } else { -1.0_f64 };
            cos_k[0] = 1.0_f64;
            sin_k[0] = 0.0_f64;
            for k in 1..=insmax {
                sin_k[k] = 0.0_f64;
                cos_k[k] = if k.is_multiple_of(2) { 1.0_f64 } else { sign };
            }
            out_tri.fill(0.0_f64);
            out_tri[tri_idx(0, 0)] = 1.0_f64;

            let mut jn = 2_usize;
            while jn <= insmax {
                let zfn_row = tri_idx(jn, 0);
                let mut zdlk = 0.5_f64 * self.zfn[zfn_row];
                let mut jk = 2_usize;
                while jk <= jn {
                    zdlk += self.zfn[zfn_row + jk] * cos_k[jk];
                    jk += 2;
                }
                out_tri[tri_idx(jn, 0)] = zdlk;
                jn += 2;
            }
            let mut jn = 1_usize;
            while jn <= insmax {
                let zfn_row = tri_idx(jn, 0);
                let mut zdlk = 0.0_f64;
                let mut jk = 1_usize;
                while jk <= jn {
                    zdlk += self.zfn[zfn_row + jk] * cos_k[jk];
                    jk += 2;
                }
                out_tri[tri_idx(jn, 0)] = zdlk;
                jn += 2;
            }
            return;
        } else {
            zdl1sita = 1.0_f64 / zdlsita;
        }

        // Precompute sin(k * theta) and cos(k * theta) once for k = 0..=insmax using
        // stride-64 angle-addition recurrence seeded from zdlx1.sin_cos().
        let zdlx1 = if sin_theta.is_some() {
            zdlsita.atan2(zdlx)
        } else {
            zdlx.acos()
        };
        fill_trig_table(zdlx1, insmax, cos_k, sin_k);

        out_tri[tri_idx(0, 0)] = 1.0_f64;

        // Step 1: First two columns m = 0 and m = 1 from Fourier series expansion (supol_mod.F90 lines 108-136).
        let mut jn = 2_usize;
        while jn <= insmax {
            let zfn_row = tri_idx(jn, 0);
            let mut zdlk = 0.5_f64 * self.zfn[zfn_row];
            let mut zdlldn = 0.0_f64;
            let dda_n = self.dda[jn];
            let mut jk = 2_usize;
            while jk <= jn {
                let c = self.zfn[zfn_row + jk];
                zdlk += c * cos_k[jk];
                zdlldn += dda_n * c * (jk as f64) * sin_k[jk];
                jk += 2;
            }
            let p_row = tri_idx(jn, 0);
            out_tri[p_row] = zdlk;
            out_tri[p_row + 1] = zdlldn;
            jn += 2;
        }

        let mut jn = 1_usize;
        while jn <= insmax {
            let zfn_row = tri_idx(jn, 0);
            let mut zdlk = 0.0_f64;
            let mut zdlldn = 0.0_f64;
            let dda_n = self.dda[jn];
            let mut jk = 1_usize;
            while jk <= jn {
                let c = self.zfn[zfn_row + jk];
                zdlk += c * cos_k[jk];
                zdlldn += dda_n * c * (jk as f64) * sin_k[jk];
                jk += 2;
            }
            let p_row = tri_idx(jn, 0);
            out_tri[p_row] = zdlk;
            out_tri[p_row + 1] = zdlldn;
            jn += 2;
        }

        // Step 2: Diagonal m = n (Belousov eq. 23, supol_mod.F90 lines 145-153).
        let zdls = zdl1sita * f64::MIN_POSITIVE;
        for n in 2..=insmax {
            let prev = out_tri[tri_idx(n - 1, n - 1)];
            let mut val = prev * zdlsita * self.ddh[n];
            if val.abs() < zdls {
                val = 0.0_f64;
            }
            out_tri[tri_idx(n, n)] = val;
        }

        // Step 3: General Belousov 4-point recurrence (Belousov eq. 17, supol_mod.F90 lines 160-168).
        for n in 3..=insmax {
            let row_n = tri_idx(n, 0);
            let row_nm1 = tri_idx(n - 1, 0);
            let row_nm2 = tri_idx(n - 2, 0);
            for m in 2..n {
                out_tri[row_n + m] = self.ddc[row_n + m] * out_tri[row_nm2 + (m - 2)]
                    - self.ddd[row_n + m] * out_tri[row_nm1 + (m - 2)] * zdlx
                    + self.dde[row_n + m] * out_tri[row_nm1 + m] * zdlx;
            }
        }
    }

    /// Evaluate `\bar{P}_n^m(mu)` for a strip of `1..=STRIP_LATS` latitudes using a rolling
    /// 3-row Belousov recurrence and invoke `emit_row(n, &row_n[..=n])` as each degree `n`
    /// completes.
    fn eval_strip_rows<F>(
        &self,
        mus_strip: &[f64],
        scratch: &mut RollingStripScratch,
        mut emit_row: F,
    ) where
        F: FnMut(usize, &[[f64; STRIP_LATS]]),
    {
        let count = mus_strip.len();
        debug_assert!(count > 0 && count <= STRIP_LATS);
        let insmax = self.insmax;
        let pole_tol = f64::EPSILON.sqrt();

        let mut zdlx = [0.0_f64; STRIP_LATS];
        let mut zdlsita = [0.0_f64; STRIP_LATS];
        let mut zdls = [0.0_f64; STRIP_LATS];
        let mut is_pole = [false; STRIP_LATS];
        let mut is_nan = [false; STRIP_LATS];
        let mut any_special = false;

        scratch.cos_k[0] = [1.0_f64; STRIP_LATS];
        scratch.sin_k[0] = [0.0_f64; STRIP_LATS];
        if count < STRIP_LATS {
            for k in 1..=insmax {
                for b in count..STRIP_LATS {
                    scratch.cos_k[k][b] = 0.0_f64;
                    scratch.sin_k[k][b] = 0.0_f64;
                }
            }
        }

        for (b, &mu) in mus_strip.iter().enumerate() {
            if !mu.is_finite() {
                is_nan[b] = true;
                any_special = true;
                for k in 1..=insmax {
                    scratch.cos_k[k][b] = 0.0_f64;
                    scratch.sin_k[k][b] = 0.0_f64;
                }
                continue;
            }
            let x = mu.clamp(-1.0_f64, 1.0_f64);
            let sita = (1.0_f64 - x * x).max(0.0_f64).sqrt();
            if sita.abs() <= pole_tol {
                is_pole[b] = true;
                any_special = true;
                let sign = if x >= 0.0_f64 { 1.0_f64 } else { -1.0_f64 };
                for k in 1..=insmax {
                    scratch.sin_k[k][b] = 0.0_f64;
                    scratch.cos_k[k][b] = if k.is_multiple_of(2) { 1.0_f64 } else { sign };
                }
            } else {
                zdlx[b] = x;
                zdlsita[b] = sita;
                zdls[b] = (1.0_f64 / sita) * f64::MIN_POSITIVE;
                if insmax >= 1 {
                    let theta = x.acos();
                    let (s1, c1) = theta.sin_cos();
                    scratch.sin_k[1][b] = s1;
                    scratch.cos_k[1][b] = c1;
                    let mut s = s1;
                    let mut c = c1;
                    for k in 2..=insmax {
                        if k.is_multiple_of(TRIG_REANCHOR_STRIDE) {
                            let (sk, ck) = ((k as f64) * theta).sin_cos();
                            s = sk;
                            c = ck;
                        } else {
                            let next_s = s * c1 + c * s1;
                            let next_c = c * c1 - s * s1;
                            s = next_s;
                            c = next_c;
                        }
                        scratch.sin_k[k][b] = s;
                        scratch.cos_k[k][b] = c;
                    }
                }
            }
        }

        // n = 0
        scratch.row_n[0] = [1.0_f64; STRIP_LATS];
        if any_special {
            for b in 0..count {
                if is_nan[b] {
                    scratch.row_n[0][b] = f64::NAN;
                }
            }
        }
        emit_row(0, &scratch.row_n[..=0]);
        std::mem::swap(&mut scratch.row_nm2, &mut scratch.row_nm1);
        std::mem::swap(&mut scratch.row_nm1, &mut scratch.row_n);

        for n in 1..=insmax {
            let zfn_row = tri_idx(n, 0);
            let dda_n = self.dda[n];

            // Step 1: m = 0 and m = 1 from Fourier series expansion.
            let mut zdlk;
            let mut zdlldn = [0.0_f64; STRIP_LATS];
            if n.is_multiple_of(2) {
                let half_c0 = 0.5_f64 * self.zfn[zfn_row];
                zdlk = [half_c0; STRIP_LATS];
                let mut jk = 2_usize;
                while jk <= n {
                    let c = self.zfn[zfn_row + jk];
                    let s_coeff = dda_n * c * (jk as f64);
                    let ck = &scratch.cos_k[jk];
                    let sk = &scratch.sin_k[jk];
                    for b in 0..STRIP_LATS {
                        zdlk[b] += c * ck[b];
                        zdlldn[b] += s_coeff * sk[b];
                    }
                    jk += 2;
                }
            } else {
                zdlk = [0.0_f64; STRIP_LATS];
                let mut jk = 1_usize;
                while jk <= n {
                    let c = self.zfn[zfn_row + jk];
                    let s_coeff = dda_n * c * (jk as f64);
                    let ck = &scratch.cos_k[jk];
                    let sk = &scratch.sin_k[jk];
                    for b in 0..STRIP_LATS {
                        zdlk[b] += c * ck[b];
                        zdlldn[b] += s_coeff * sk[b];
                    }
                    jk += 2;
                }
            }
            scratch.row_n[0] = zdlk;
            scratch.row_n[1] = zdlldn;

            // Step 2: General Belousov 4-point recurrence for 2 <= m < n.
            if n >= 3 {
                let ddc_row = &self.ddc[zfn_row..zfn_row + n];
                let ddd_row = &self.ddd[zfn_row..zfn_row + n];
                let dde_row = &self.dde[zfn_row..zfn_row + n];
                let row_nm2 = &scratch.row_nm2;
                let row_nm1 = &scratch.row_nm1;
                let row_n = &mut scratch.row_n;
                for m in 2..n {
                    let c = ddc_row[m];
                    let d = ddd_row[m];
                    let e = dde_row[m];
                    let pm2 = &row_nm2[m - 2];
                    let pm1_l = &row_nm1[m - 2];
                    let pm1_r = &row_nm1[m];
                    let out = &mut row_n[m];
                    for b in 0..STRIP_LATS {
                        out[b] = c * pm2[b] - d * pm1_l[b] * zdlx[b] + e * pm1_r[b] * zdlx[b];
                    }
                }
            }

            // Step 3: Diagonal m = n (Belousov eq. 23) with underflow flush.
            if n >= 2 {
                let h = self.ddh[n];
                let prev = &scratch.row_nm1[n - 1];
                let out = &mut scratch.row_n[n];
                for b in 0..STRIP_LATS {
                    let mut val = prev[b] * zdlsita[b] * h;
                    if val.abs() < zdls[b] {
                        val = 0.0_f64;
                    }
                    out[b] = val;
                }
            }

            // Exact pole zeroing (m >= 1) and NaN propagation for special lanes.
            if any_special {
                for b in 0..count {
                    if is_nan[b] {
                        for m in 0..=n {
                            scratch.row_n[m][b] = f64::NAN;
                        }
                    } else if is_pole[b] {
                        for m in 1..=n {
                            scratch.row_n[m][b] = 0.0_f64;
                        }
                    }
                }
            }

            emit_row(n, &scratch.row_n[..=n]);

            std::mem::swap(&mut scratch.row_nm2, &mut scratch.row_nm1);
            std::mem::swap(&mut scratch.row_nm1, &mut scratch.row_n);
        }
    }
}

/// Precomputed per-zonal-wavenumber `m` Legendre matrices split into symmetric (even `n - m`)
/// and antisymmetric (odd `n - m`) blocks for `faer` DGEMM execution.
///
/// Built up to degree **`n = trunc + 1`** so `VDTUV`, `UVTVD`, and `SPNSDE` (which couple `n`
/// with `n +/- 1`) are supported identically to ECMWF `ecTrans` `SULEG`.
///
/// Column ordering within each block `m = 0..=trunc`:
/// - `sym_blocks[m]` has shape `(nrows_m, n_sym)` where `n_sym = (trunc - m + 3) / 2`,
///   column `k` holds `\bar{P}_{m + 2k}^m(mu_{lat_starts[m] + row})`.
/// - `asym_blocks[m]` has shape `(nrows_m, n_asym)` where `n_asym = (trunc - m + 2) / 2`,
///   column `k` holds `\bar{P}_{m + 1 + 2k}^m(mu_{lat_starts[m] + row})`.
///
/// When built via [`suleg`], `lat_starts[m] == 0` and `nrows_m == ndgnh` for every `m`.
/// When built via [`suleg_for_geometry`], `lat_starts[m] == geom.lat_starts[m]` and
/// `nrows_m == geom.ndglu[m]`, trimming inactive high-latitude rows on reduced/octahedral grids
/// for lower RSS and zero-copy contiguous DGEMM.
#[derive(Debug, Clone)]
pub struct LegendreTable {
    /// Triangular truncation (`NSMAX = T`).
    pub trunc: usize,
    /// Number of northern-hemisphere Gaussian rings (`NDGNH = nlat / 2`).
    pub ndgnh: usize,
    /// Northern-hemisphere IFS Gaussian quadrature weights (`sum == 0.5`).
    pub weights_nh: Vec<f64>,
    /// Starting northern-hemisphere latitude index stored in row 0 of `sym_blocks[m]`/`asym_blocks[m]`.
    pub lat_starts: Vec<usize>,
    /// Per-wavenumber `m` symmetric Legendre blocks (`even (n - m)`), shaped `(nrows_m, n_sym)`.
    pub sym_blocks: Vec<Mat<f64>>,
    /// Per-wavenumber `m` antisymmetric Legendre blocks (`odd (n - m)`), shaped `(nrows_m, n_asym)`.
    pub asym_blocks: Vec<Mat<f64>>,
}

impl LegendreTable {
    /// Number of symmetric columns up to `n = trunc + 1` (`ILS = (T - m + 3) / 2`).
    #[inline]
    pub fn n_sym_ext(&self, m: usize) -> usize {
        (self.trunc - m + 3) / 2
    }

    /// Number of antisymmetric columns up to `n = trunc + 1` (`ILA = (T - m + 2) / 2`).
    #[inline]
    pub fn n_asym_ext(&self, m: usize) -> usize {
        (self.trunc - m + 2) / 2
    }

    /// Number of symmetric columns up to `n = trunc` (scalar transform without `T + 1`).
    #[inline]
    pub fn n_sym_scalar(&self, m: usize) -> usize {
        (self.trunc - m) / 2 + 1
    }

    /// Number of antisymmetric columns up to `n = trunc` (scalar transform without `T + 1`).
    #[inline]
    pub fn n_asym_scalar(&self, m: usize) -> usize {
        (self.trunc - m).div_ceil(2)
    }
}

/// Compute packed lower-triangle size `(n + 1) * (n + 2) / 2` with overflow check.
#[inline]
fn checked_tri_len(max_deg: usize) -> Result<usize> {
    let n1 = max_deg.checked_add(1).ok_or_else(|| {
        FullposError::InvalidArgument(format!("Legendre truncation overflow for T{max_deg}"))
    })?;
    let n2 = max_deg.checked_add(2).ok_or_else(|| {
        FullposError::InvalidArgument(format!("Legendre truncation overflow for T{max_deg}"))
    })?;
    n1.checked_mul(n2).map(|v| v / 2).ok_or_else(|| {
        FullposError::InvalidArgument(format!("Legendre table overflow for T{max_deg}"))
    })
}

/// Evaluate IFS-normalized associated Legendre polynomials `\bar{P}_n^m(mu)` for one latitude
/// (`SUPOL`) up to degree `trunc`.
///
/// Returns `(trunc + 1) * (trunc + 2) / 2` values packed in ECMWF spectral order:
/// outer `m = 0..=trunc`, inner `n = m..=trunc`.
pub fn supol(trunc: usize, mu: f64, sin_theta: f64) -> Result<Vec<f64>> {
    if !mu.is_finite() || mu.abs() > 1.0_f64 + 1.0e-12 {
        return Err(FullposError::InvalidArgument(format!(
            "supol mu must be in [-1, 1], got {mu}"
        )));
    }
    if !sin_theta.is_finite() || sin_theta < -1.0e-12 || sin_theta > 1.0_f64 + 1.0e-12 {
        return Err(FullposError::InvalidArgument(format!(
            "supol sin_theta must be finite and in [0, 1], got {sin_theta}"
        )));
    }
    let mu_clamped = mu.clamp(-1.0_f64, 1.0_f64);
    let sin_clamped = sin_theta.clamp(0.0_f64, 1.0_f64);
    if (mu_clamped * mu_clamped + sin_clamped * sin_clamped - 1.0_f64).abs() > 1.0e-6 {
        return Err(FullposError::InvalidArgument(format!(
            "supol mu ({mu}) and sin_theta ({sin_theta}) must satisfy mu^2 + sin_theta^2 == 1"
        )));
    }

    let tri_len = checked_tri_len(trunc)?;
    let coeffs = PolCoeffs::build(trunc);
    let mut tri = vec![0.0_f64; tri_len];
    let mut cos_k = vec![0.0_f64; trunc + 1];
    let mut sin_k = vec![0.0_f64; trunc + 1];
    coeffs.eval_triangle_with_sin(mu, Some(sin_clamped), &mut tri, &mut cos_k, &mut sin_k);

    let mut out = Vec::with_capacity(tri_len);
    for m in 0..=trunc {
        for n in m..=trunc {
            out.push(tri[tri_idx(n, m)]);
        }
    }
    Ok(out)
}

/// Build hemispheric Legendre matrices with per-wavenumber active latitude starts `lat_starts`
/// and counts `ndglu` using tiled parallel Belousov evaluation (minimizing peak RSS).
fn suleg_core(
    trunc: usize,
    quad: &GaussianQuadrature,
    lat_starts: Vec<usize>,
    ndglu: &[usize],
) -> Result<LegendreTable> {
    if quad.nlat == 0 || !quad.nlat.is_multiple_of(2) {
        return Err(FullposError::InvalidGrid(format!(
            "SULEG requires a positive even latitude count, got {}",
            quad.nlat
        )));
    }
    if quad.mu.len() != quad.nlat || quad.weights.len() != quad.nlat {
        return Err(FullposError::dim_mismatch(
            format!("{} quadrature entries", quad.nlat),
            format!("mu={}, weights={}", quad.mu.len(), quad.weights.len()),
        ));
    }
    if quad.mu.iter().any(|v| !v.is_finite()) || quad.weights.iter().any(|v| !v.is_finite()) {
        return Err(FullposError::InvalidArgument(
            "SULEG quadrature nodes and weights must be finite".to_string(),
        ));
    }

    let ndgnh = quad.nlat / 2;
    let insmax = trunc.checked_add(1).ok_or_else(|| {
        FullposError::InvalidArgument(format!("SULEG truncation overflow for T{trunc}"))
    })?;
    if lat_starts.len() != insmax || ndglu.len() != insmax {
        return Err(FullposError::dim_mismatch(
            format!("{insmax} wavenumber entries"),
            format!("lat_starts={}, ndglu={}", lat_starts.len(), ndglu.len()),
        ));
    }
    for m in 0..=trunc {
        let end = lat_starts[m].checked_add(ndglu[m]).ok_or_else(|| {
            FullposError::InvalidGrid(format!("SULEG latitude range overflow at m={m}"))
        })?;
        if end > ndgnh {
            return Err(FullposError::InvalidGrid(format!(
                "SULEG active latitude slice [{}, {}) exceeds ndgnh={ndgnh} at m={m}",
                lat_starts[m], end
            )));
        }
    }

    let _tri_len = checked_tri_len(insmax)?;
    let coeffs = PolCoeffs::build(insmax);

    // Preallocate exact-size sym/asym blocks once (for reduced grids, only active `ndglu[m]` rows!).
    let mut sym_blocks: Vec<Mat<f64>> = (0..=trunc)
        .map(|m| Mat::zeros(ndglu[m], (trunc - m + 3) / 2))
        .collect();
    let mut asym_blocks: Vec<Mat<f64>> = (0..=trunc)
        .map(|m| Mat::zeros(ndglu[m], (trunc - m + 2) / 2))
        .collect();

    let use_par = crate::engine::should_parallelize(ndgnh.saturating_mul(insmax));
    let band_ranges = legendre_band_ranges(ndgnh, use_par);

    struct SulegBand<'a> {
        lat0: usize,
        lat1: usize,
        sym: Vec<MatMut<'a, f64>>,
        asym: Vec<MatMut<'a, f64>>,
    }

    let mut bands: Vec<SulegBand<'_>> = band_ranges
        .iter()
        .map(|&(lat0, lat1)| SulegBand {
            lat0,
            lat1,
            sym: Vec::with_capacity(trunc + 1),
            asym: Vec::with_capacity(trunc + 1),
        })
        .collect();

    for (m, (sym_mat, asym_mat)) in sym_blocks
        .iter_mut()
        .zip(asym_blocks.iter_mut())
        .enumerate()
    {
        let isl = lat_starts[m];
        let iend = isl + ndglu[m];
        let mut rem_sym = sym_mat.as_mut();
        let mut rem_asym = asym_mat.as_mut();
        for band in &mut bands {
            let ov0 = band.lat0.max(isl);
            let ov1 = band.lat1.min(iend);
            let ov_len = ov1.saturating_sub(ov0);
            let (head_sym, tail_sym) = rem_sym.split_at_row_mut(ov_len);
            let (head_asym, tail_asym) = rem_asym.split_at_row_mut(ov_len);
            band.sym.push(head_sym);
            band.asym.push(head_asym);
            rem_sym = tail_sym;
            rem_asym = tail_asym;
        }
        debug_assert_eq!(rem_sym.nrows(), 0);
        debug_assert_eq!(rem_asym.nrows(), 0);
    }

    let lat_starts_ref = &lat_starts;
    let mus_nh = &quad.mu[..ndgnh];
    par_for_each_vec_with_scratch(
        bands,
        use_par,
        || RollingStripScratch::new(insmax),
        |mut band, scratch| {
            let b0 = band.lat0;
            let mut strip0 = b0;
            while strip0 < band.lat1 {
                let strip1 = (strip0 + STRIP_LATS).min(band.lat1);
                coeffs.eval_strip_rows(&mus_nh[strip0..strip1], scratch, |n, row_n| {
                    let max_m = n.min(trunc);
                    // Symmetric: even (n - m), so m has same parity as n.
                    let mut m = n & 1;
                    while m <= max_m {
                        let isl = lat_starts_ref[m];
                        let iend = isl + ndglu[m];
                        let s_ov0 = strip0.max(isl);
                        let s_ov1 = strip1.min(iend);
                        if s_ov0 < s_ov1 {
                            let band_ov0 = b0.max(isl);
                            let k = (n - m) >> 1;
                            write_col_slice(
                                &mut band.sym[m],
                                k,
                                s_ov0 - band_ov0,
                                &row_n[m][(s_ov0 - strip0)..(s_ov1 - strip0)],
                            );
                        }
                        m += 2;
                    }
                    // Antisymmetric: odd (n - m), so m has opposite parity to n.
                    let mut m = (n & 1) ^ 1;
                    while m <= max_m {
                        let isl = lat_starts_ref[m];
                        let iend = isl + ndglu[m];
                        let s_ov0 = strip0.max(isl);
                        let s_ov1 = strip1.min(iend);
                        if s_ov0 < s_ov1 {
                            let band_ov0 = b0.max(isl);
                            let k = (n - m) >> 1;
                            write_col_slice(
                                &mut band.asym[m],
                                k,
                                s_ov0 - band_ov0,
                                &row_n[m][(s_ov0 - strip0)..(s_ov1 - strip0)],
                            );
                        }
                        m += 2;
                    }
                });
                strip0 = strip1;
            }
        },
    );

    Ok(LegendreTable {
        trunc,
        ndgnh,
        weights_nh: quad.weights[..ndgnh].to_vec(),
        lat_starts,
        sym_blocks,
        asym_blocks,
    })
}

/// Build the full hemispheric Legendre transform table (`SULEG`) up to `n = trunc + 1`
/// for `trunc` and `quad` (all `ndgnh` rows stored per wavenumber `m`).
pub fn suleg(trunc: usize, quad: &GaussianQuadrature) -> Result<LegendreTable> {
    if quad.nlat == 0 || quad.nlat % 2 != 0 {
        return Err(FullposError::InvalidGrid(format!(
            "SULEG requires a positive even latitude count, got {}",
            quad.nlat
        )));
    }
    let ndgnh = quad.nlat / 2;
    let lat_starts = vec![0_usize; trunc + 1];
    let ndglu = vec![ndgnh; trunc + 1];
    suleg_core(trunc, quad, lat_starts, &ndglu)
}

/// Build a geometry-trimmed hemispheric Legendre transform table (`SULEG`) storing only
/// the active `geom.ndglu[m]` rows starting at `geom.lat_starts[m]` for each wavenumber `m`.
///
/// On octahedral/reduced Gaussian grids this reduces Legendre memory by ~30-40% while keeping
/// every per-`m` matrix column contiguous for `faer` DGEMM.
pub fn suleg_for_geometry(
    geom: &SpectralGeometry,
    quad: &GaussianQuadrature,
) -> Result<LegendreTable> {
    if quad.nlat != geom.grid.nlat {
        return Err(FullposError::dim_mismatch(
            format!("{} latitudes", geom.grid.nlat),
            format!("{} latitudes", quad.nlat),
        ));
    }
    suleg_core(geom.trunc, quad, geom.lat_starts.clone(), &geom.ndglu)
}

/// Evaluate `\bar{P}_n^m(mu)` across arbitrary latitude sines `mus` (north or south hemisphere)
/// for `0 <= m <= max_m` and `m <= n <= max_deg`, returning per-`m` matrices of shape
/// `(mus.len(), max_deg + 1 - m)` where column `n - m` holds `\bar{P}_n^m(mus[row])`.
///
/// Used by stretched-geometry `CPFPFILTER` (`DILAT_CALC`) where transformed latitudes `\mu'`
/// break north/south symmetry (`LSOUTHPNM = .TRUE.`).
pub(crate) fn eval_legendre_on_mus(mus: &[f64], max_m: usize, max_deg: usize) -> Vec<Mat<f64>> {
    debug_assert!(max_m <= max_deg);
    let nlat = mus.len();
    let coeffs = PolCoeffs::build(max_deg);
    let tri_len = (max_deg + 1) * (max_deg + 2) / 2;

    let mut blocks: Vec<Mat<f64>> = (0..=max_m)
        .map(|m| Mat::<f64>::zeros(nlat, max_deg + 1 - m))
        .collect();
    if nlat == 0 {
        return blocks;
    }

    let use_par = crate::engine::should_parallelize(nlat.saturating_mul(tri_len));
    let band_ranges = legendre_band_ranges(nlat, use_par);

    struct FullBand<'a> {
        lat0: usize,
        lat1: usize,
        blocks: Vec<MatMut<'a, f64>>,
    }

    let mut bands: Vec<FullBand<'_>> = band_ranges
        .iter()
        .map(|&(lat0, lat1)| FullBand {
            lat0,
            lat1,
            blocks: Vec::with_capacity(max_m + 1),
        })
        .collect();

    for mat in &mut blocks {
        let mut rem = mat.as_mut();
        for band in &mut bands {
            let len = band.lat1 - band.lat0;
            let (head, tail) = rem.split_at_row_mut(len);
            band.blocks.push(head);
            rem = tail;
        }
        debug_assert_eq!(rem.nrows(), 0);
    }

    par_for_each_vec_with_scratch(
        bands,
        use_par,
        || RollingStripScratch::new(max_deg),
        |mut band, scratch| {
            let b0 = band.lat0;
            let mut strip0 = b0;
            while strip0 < band.lat1 {
                let strip1 = (strip0 + STRIP_LATS).min(band.lat1);
                let count = strip1 - strip0;
                let dst_off = strip0 - b0;
                coeffs.eval_strip_rows(&mus[strip0..strip1], scratch, |n, row_n| {
                    let m_lim = n.min(max_m);
                    for m in 0..=m_lim {
                        write_col_slice(&mut band.blocks[m], n - m, dst_off, &row_n[m][..count]);
                    }
                });
                strip0 = strip1;
            }
        },
    );

    blocks
}

/// Evaluate `\bar{P}_k^m(mu)` on northern-hemisphere latitudes `mus_nh` for `0 <= m <= max_m`
/// and `m <= k <= max_deg`, split into symmetric (`even k - m`) and antisymmetric (`odd k - m`)
/// `faer::Mat<f64>` blocks matching `CPFPFILTER`'s non-stretched geographical sphere `ZPNMC`.
pub(crate) fn eval_legendre_split_nh(
    mus_nh: &[f64],
    max_m: usize,
    max_deg: usize,
) -> (Vec<Mat<f64>>, Vec<Mat<f64>>) {
    debug_assert!(max_m <= max_deg);
    let ndgnh = mus_nh.len();
    let coeffs = PolCoeffs::build(max_deg);
    let tri_len = (max_deg + 1) * (max_deg + 2) / 2;

    let mut sym_blocks: Vec<Mat<f64>> = Vec::with_capacity(max_m + 1);
    let mut asym_blocks: Vec<Mat<f64>> = Vec::with_capacity(max_m + 1);
    for m in 0..=max_m {
        let n_sym = (max_deg - m) / 2 + 1;
        let n_asym = (max_deg - m).div_ceil(2);
        sym_blocks.push(Mat::<f64>::zeros(ndgnh, n_sym));
        asym_blocks.push(Mat::<f64>::zeros(ndgnh, n_asym));
    }
    if ndgnh == 0 {
        return (sym_blocks, asym_blocks);
    }

    let use_par = crate::engine::should_parallelize(ndgnh.saturating_mul(tri_len));
    let band_ranges = legendre_band_ranges(ndgnh, use_par);

    struct SplitNhBand<'a> {
        lat0: usize,
        lat1: usize,
        sym: Vec<MatMut<'a, f64>>,
        asym: Vec<MatMut<'a, f64>>,
    }

    let mut bands: Vec<SplitNhBand<'_>> = band_ranges
        .iter()
        .map(|&(lat0, lat1)| SplitNhBand {
            lat0,
            lat1,
            sym: Vec::with_capacity(max_m + 1),
            asym: Vec::with_capacity(max_m + 1),
        })
        .collect();

    for (sym_mat, asym_mat) in sym_blocks.iter_mut().zip(asym_blocks.iter_mut()) {
        let mut rem_sym = sym_mat.as_mut();
        let mut rem_asym = asym_mat.as_mut();
        for band in &mut bands {
            let len = band.lat1 - band.lat0;
            let (head_sym, tail_sym) = rem_sym.split_at_row_mut(len);
            let (head_asym, tail_asym) = rem_asym.split_at_row_mut(len);
            band.sym.push(head_sym);
            band.asym.push(head_asym);
            rem_sym = tail_sym;
            rem_asym = tail_asym;
        }
        debug_assert_eq!(rem_sym.nrows(), 0);
        debug_assert_eq!(rem_asym.nrows(), 0);
    }

    par_for_each_vec_with_scratch(
        bands,
        use_par,
        || RollingStripScratch::new(max_deg),
        |mut band, scratch| {
            let b0 = band.lat0;
            let mut strip0 = b0;
            while strip0 < band.lat1 {
                let strip1 = (strip0 + STRIP_LATS).min(band.lat1);
                let count = strip1 - strip0;
                let dst_off = strip0 - b0;
                coeffs.eval_strip_rows(&mus_nh[strip0..strip1], scratch, |n, row_n| {
                    let m_lim = n.min(max_m);
                    // Symmetric: even (n - m), so m has same parity as n.
                    let mut m = n & 1;
                    while m <= m_lim {
                        let k = (n - m) >> 1;
                        write_col_slice(&mut band.sym[m], k, dst_off, &row_n[m][..count]);
                        m += 2;
                    }
                    // Antisymmetric: odd (n - m), so m has opposite parity to n.
                    let mut m = (n & 1) ^ 1;
                    while m <= m_lim {
                        let k = (n - m) >> 1;
                        write_col_slice(&mut band.asym[m], k, dst_off, &row_n[m][..count]);
                        m += 2;
                    }
                });
                strip0 = strip1;
            }
        },
    );

    (sym_blocks, asym_blocks)
}

/// Inverse Legendre transform from spectral coefficients `(nfld, nspec2)` to global Fourier
/// space `(nfld, nlat, 2 * (trunc + 1))` using `faer` DGEMM and N/S hemispheric recombination
/// (`LEINV` + `ASRE1B`).
///
/// Expects `spectral` in standard ECTRANS triangular order (`outer m = 0..=trunc`,
/// `inner n = m..=trunc`, interleaved `(re, im)` with `im == 0` at `m = 0`), and writes
/// real/imag Fourier pairs per ring north-to-south, respecting `table.lat_starts[m]`.
pub fn leinv(
    table: &LegendreTable,
    spectral: &[f64],
    nfld: usize,
    fourier: &mut [f64],
) -> Result<()> {
    let trunc = table.trunc;
    let ndgnh = table.ndgnh;
    let nlat = 2 * ndgnh;
    let nspec2 = nspec2_for_truncation(trunc)?;
    let expected_spec = nfld * nspec2;
    let ring_stride = 2 * (trunc + 1);
    let field_stride = nlat * ring_stride;
    let expected_fourier = nfld * field_stride;

    if spectral.len() != expected_spec {
        return Err(FullposError::dim_mismatch(
            format!("{expected_spec} spectral values"),
            format!("{}", spectral.len()),
        ));
    }
    if fourier.len() != expected_fourier {
        return Err(FullposError::dim_mismatch(
            format!("{expected_fourier} Fourier values"),
            format!("{}", fourier.len()),
        ));
    }
    if nfld == 0 {
        return Ok(());
    }

    fourier.fill(0.0_f64);

    let mut m_offsets = Vec::with_capacity(trunc + 1);
    let mut off = 0_usize;
    for m in 0..=trunc {
        m_offsets.push(off);
        off += 2 * (trunc + 1 - m);
    }

    let mut b_sym = Mat::<f64>::zeros(0, 0);
    let mut b_asym = Mat::<f64>::zeros(0, 0);
    let mut c_sym = Mat::<f64>::zeros(0, 0);
    let mut c_asym = Mat::<f64>::zeros(0, 0);

    for m in 0..=trunc {
        let nrows = table.sym_blocks[m].nrows();
        if nrows == 0 {
            continue;
        }
        let isl = table.lat_starts[m];
        let n_sym = table.n_sym_scalar(m);
        let n_asym = table.n_asym_scalar(m);
        let kifc = if m == 0 { nfld } else { 2 * nfld };
        let m_off = m_offsets[m];

        b_sym.resize_with(n_sym, kifc, |_, _| 0.0_f64);
        c_sym.resize_with(nrows, kifc, |_, _| 0.0_f64);
        for f in 0..nfld {
            let f_off = f * nspec2 + m_off;
            if m == 0 {
                for k in 0..n_sym {
                    b_sym[(k, f)] = spectral[f_off + 4 * k];
                }
            } else {
                for k in 0..n_sym {
                    b_sym[(k, 2 * f)] = spectral[f_off + 4 * k];
                    b_sym[(k, 2 * f + 1)] = spectral[f_off + 4 * k + 1];
                }
            }
        }
        let p_sym = table.sym_blocks[m].as_ref().subcols(0, n_sym);
        matmul(
            c_sym.as_mut(),
            Accum::Replace,
            p_sym,
            b_sym.as_ref(),
            1.0_f64,
            Par::Seq,
        );

        c_asym.resize_with(nrows, kifc, |_, _| 0.0_f64);
        if n_asym > 0 {
            b_asym.resize_with(n_asym, kifc, |_, _| 0.0_f64);
            for f in 0..nfld {
                let f_off = f * nspec2 + m_off;
                if m == 0 {
                    for k in 0..n_asym {
                        b_asym[(k, f)] = spectral[f_off + 2 * (2 * k + 1)];
                    }
                } else {
                    for k in 0..n_asym {
                        b_asym[(k, 2 * f)] = spectral[f_off + 2 * (2 * k + 1)];
                        b_asym[(k, 2 * f + 1)] = spectral[f_off + 2 * (2 * k + 1) + 1];
                    }
                }
            }
            let p_asym = table.asym_blocks[m].as_ref().subcols(0, n_asym);
            matmul(
                c_asym.as_mut(),
                Accum::Replace,
                p_asym,
                b_asym.as_ref(),
                1.0_f64,
                Par::Seq,
            );
        } else {
            c_asym.fill(0.0_f64);
        }

        // ASRE1B hemispheric recombination: NH = sym + asym, SH = sym - asym.
        for f in 0..nfld {
            let f_base = f * field_stride;
            for j in 0..nrows {
                let jgl = isl + j;
                let nh_idx = f_base + jgl * ring_stride + 2 * m;
                let sh_idx = f_base + (nlat - 1 - jgl) * ring_stride + 2 * m;
                if m == 0 {
                    let s = c_sym[(j, f)];
                    let a = c_asym[(j, f)];
                    fourier[nh_idx] = s + a;
                    fourier[nh_idx + 1] = 0.0_f64;
                    fourier[sh_idx] = s - a;
                    fourier[sh_idx + 1] = 0.0_f64;
                } else {
                    let sr = c_sym[(j, 2 * f)];
                    let si = c_sym[(j, 2 * f + 1)];
                    let ar = c_asym[(j, 2 * f)];
                    let ai = c_asym[(j, 2 * f + 1)];
                    fourier[nh_idx] = sr + ar;
                    fourier[nh_idx + 1] = si + ai;
                    fourier[sh_idx] = sr - ar;
                    fourier[sh_idx + 1] = si - ai;
                }
            }
        }
    }

    Ok(())
}

/// Direct Legendre transform from global Fourier space `(nfld, nlat, 2 * (trunc + 1))` to spectral
/// coefficients `(nfld, nspec2)` using N/S folding and `faer` DGEMM (`PRFI2B` + `LEDIR`).
///
/// Uses the IFS weights stored in `table.weights_nh` (`sum == 0.5` per hemisphere) with no extra
/// `0.5` scaling factor, matching `ledir_mod.F90` verbatim.
pub fn ledir(
    table: &LegendreTable,
    fourier: &[f64],
    nfld: usize,
    spectral: &mut [f64],
) -> Result<()> {
    let trunc = table.trunc;
    let ndgnh = table.ndgnh;
    let nlat = 2 * ndgnh;
    let nspec2 = nspec2_for_truncation(trunc)?;
    let expected_spec = nfld * nspec2;
    let ring_stride = 2 * (trunc + 1);
    let field_stride = nlat * ring_stride;
    let expected_fourier = nfld * field_stride;

    if fourier.len() != expected_fourier {
        return Err(FullposError::dim_mismatch(
            format!("{expected_fourier} Fourier values"),
            format!("{}", fourier.len()),
        ));
    }
    if spectral.len() != expected_spec {
        return Err(FullposError::dim_mismatch(
            format!("{expected_spec} spectral values"),
            format!("{}", spectral.len()),
        ));
    }
    if nfld == 0 {
        return Ok(());
    }

    spectral.fill(0.0_f64);

    let mut m_offsets = Vec::with_capacity(trunc + 1);
    let mut off = 0_usize;
    for m in 0..=trunc {
        m_offsets.push(off);
        off += 2 * (trunc + 1 - m);
    }

    let mut b_sym = Mat::<f64>::zeros(0, 0);
    let mut b_asym = Mat::<f64>::zeros(0, 0);
    let mut c_sym = Mat::<f64>::zeros(0, 0);
    let mut c_asym = Mat::<f64>::zeros(0, 0);

    for m in 0..=trunc {
        let nrows = table.sym_blocks[m].nrows();
        if nrows == 0 {
            continue;
        }
        let isl = table.lat_starts[m];
        let n_sym = table.n_sym_scalar(m);
        let n_asym = table.n_asym_scalar(m);
        let kifc = if m == 0 { nfld } else { 2 * nfld };
        let m_off = m_offsets[m];

        b_sym.resize_with(nrows, kifc, |_, _| 0.0_f64);
        b_asym.resize_with(nrows, kifc, |_, _| 0.0_f64);

        // PRFI2B hemispheric folding + IFS Gaussian weight multiplication (no extra 0.5!).
        for j in 0..nrows {
            let jgl = isl + j;
            let w = table.weights_nh[jgl];
            for f in 0..nfld {
                let f_base = f * field_stride;
                let nh_idx = f_base + jgl * ring_stride + 2 * m;
                let sh_idx = f_base + (nlat - 1 - jgl) * ring_stride + 2 * m;
                if m == 0 {
                    let fn_r = fourier[nh_idx];
                    let fs_r = fourier[sh_idx];
                    b_sym[(j, f)] = (fn_r + fs_r) * w;
                    b_asym[(j, f)] = (fn_r - fs_r) * w;
                } else {
                    let fn_r = fourier[nh_idx];
                    let fn_i = fourier[nh_idx + 1];
                    let fs_r = fourier[sh_idx];
                    let fs_i = fourier[sh_idx + 1];
                    b_sym[(j, 2 * f)] = (fn_r + fs_r) * w;
                    b_sym[(j, 2 * f + 1)] = (fn_i + fs_i) * w;
                    b_asym[(j, 2 * f)] = (fn_r - fs_r) * w;
                    b_asym[(j, 2 * f + 1)] = (fn_i - fs_i) * w;
                }
            }
        }

        c_sym.resize_with(n_sym, kifc, |_, _| 0.0_f64);
        let p_sym = table.sym_blocks[m].as_ref().subcols(0, n_sym);
        matmul(
            c_sym.as_mut(),
            Accum::Replace,
            p_sym.transpose(),
            b_sym.as_ref(),
            1.0_f64,
            Par::Seq,
        );

        if n_asym > 0 {
            c_asym.resize_with(n_asym, kifc, |_, _| 0.0_f64);
            let p_asym = table.asym_blocks[m].as_ref().subcols(0, n_asym);
            matmul(
                c_asym.as_mut(),
                Accum::Replace,
                p_asym.transpose(),
                b_asym.as_ref(),
                1.0_f64,
                Par::Seq,
            );
        }

        for f in 0..nfld {
            let f_off = f * nspec2 + m_off;
            if m == 0 {
                for k in 0..n_sym {
                    spectral[f_off + 4 * k] = c_sym[(k, f)];
                    spectral[f_off + 4 * k + 1] = 0.0_f64;
                }
                for k in 0..n_asym {
                    spectral[f_off + 2 * (2 * k + 1)] = c_asym[(k, f)];
                    spectral[f_off + 2 * (2 * k + 1) + 1] = 0.0_f64;
                }
            } else {
                for k in 0..n_sym {
                    spectral[f_off + 4 * k] = c_sym[(k, 2 * f)];
                    spectral[f_off + 4 * k + 1] = c_sym[(k, 2 * f + 1)];
                }
                for k in 0..n_asym {
                    spectral[f_off + 2 * (2 * k + 1)] = c_asym[(k, 2 * f)];
                    spectral[f_off + 2 * (2 * k + 1) + 1] = c_asym[(k, 2 * f + 1)];
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gauss::sugaw;

    #[test]
    fn supol_pole_near_pole_and_truncation_edge_cases() {
        // Exact poles (+-1.0), near-pole epsilons, and slight clamping tolerances (+-1 + 1e-13)
        let trunc = 31_usize;
        let pole_mus = [
            1.0_f64,
            -1.0_f64,
            1.0_f64 - 1.0e-16,
            -1.0_f64 + 1.0e-16,
            1.0_f64 + 1.0e-13,
            -1.0_f64 - 1.0e-13,
        ];
        for &mu in &pole_mus {
            let sin_t = (1.0_f64 - mu.clamp(-1.0, 1.0).powi(2)).max(0.0).sqrt();
            let p = supol(trunc, mu, sin_t).unwrap();
            assert_eq!(p.len(), (trunc + 1) * (trunc + 2) / 2);
            assert!(
                p.iter().all(|v| v.is_finite()),
                "non-finite supol at mu={mu}"
            );

            let mut idx = 0_usize;
            for m in 0..=trunc {
                for n in m..=trunc {
                    if m == 0 {
                        let sign = if mu < 0.0 && n % 2 == 1 { -1.0 } else { 1.0 };
                        let expected = sign * ((2 * n + 1) as f64).sqrt();
                        assert!(
                            (p[idx] - expected).abs() < 1.0e-13,
                            "pole m=0 n={n} mu={mu}: got={}, expected={expected}",
                            p[idx]
                        );
                    } else {
                        assert_eq!(
                            p[idx], 0.0_f64,
                            "pole m={m} n={n} mu={mu} must vanish identically"
                        );
                    }
                    idx += 1;
                }
            }
        }

        // Small truncations T0, T1, T2, T3
        for t in 0..=3_usize {
            let p = supol(t, 0.25_f64, (1.0_f64 - 0.0625_f64).sqrt()).unwrap();
            assert_eq!(p.len(), (t + 1) * (t + 2) / 2);
            assert!((p[0] - 1.0_f64).abs() < 1.0e-15);
        }

        // High-truncation recurrence stays finite and free of integer-overflow NaN/SIGFPE
        let coeffs = PolCoeffs::build(640);
        let tri_len = (640 + 1) * (640 + 2) / 2;
        let mut tri = vec![0.0_f64; tri_len];
        let mut cos_k = vec![0.0_f64; 641];
        let mut sin_k = vec![0.0_f64; 641];
        for &mu in &[0.999_999_f64, 0.5_f64, 0.0_f64, -0.999_999_f64] {
            coeffs.eval_triangle(mu, &mut tri, &mut cos_k, &mut sin_k);
            assert!(
                tri.iter().all(|v| v.is_finite()),
                "T640 non-finite at mu={mu}"
            );
        }

        // Non-finite mu in eval_triangle propagates NaN instead of silently snapping to -1
        coeffs.eval_triangle(f64::NAN, &mut tri, &mut cos_k, &mut sin_k);
        assert!(tri.iter().all(|v| v.is_nan()));
    }

    #[test]
    fn supol_and_suleg_reject_invalid_inputs() {
        assert!(supol(4, f64::NAN, 0.0).is_err());
        assert!(supol(4, f64::INFINITY, 0.0).is_err());
        assert!(supol(4, 1.000_001, 0.0).is_err());
        assert!(supol(4, -1.000_001, 0.0).is_err());
        assert!(supol(4, 0.0, -1.0e-6).is_err());
        assert!(supol(4, 0.0, f64::NAN).is_err());
        assert!(supol(4, 0.0, 0.5).is_err());
        assert!(supol(4, 0.0, 1.5).is_err());
        assert!(supol(usize::MAX, 0.0, 1.0).is_err());

        let mut bad_quad = sugaw(4).unwrap();
        assert!(suleg(3, &bad_quad).is_ok());

        let odd_quad = sugaw(3).unwrap();
        assert!(suleg(1, &odd_quad).is_err());

        bad_quad.weights[0] = f64::NAN;
        assert!(suleg(3, &bad_quad).is_err());

        bad_quad = sugaw(4).unwrap();
        bad_quad.mu.pop();
        assert!(suleg(3, &bad_quad).is_err());
    }

    /// Reference single-latitude Belousov evaluator using direct scalar `((k as f64) * theta).sin_cos()`.
    fn reference_eval_triangle_scalar(
        coeffs: &PolCoeffs,
        mu: f64,
        sin_theta: Option<f64>,
    ) -> Vec<f64> {
        let insmax = coeffs.insmax;
        let tri_len = (insmax + 1) * (insmax + 2) / 2;
        let mut out_tri = vec![0.0_f64; tri_len];
        if !mu.is_finite() {
            out_tri.fill(f64::NAN);
            return out_tri;
        }
        let zdlx = mu.clamp(-1.0_f64, 1.0_f64);
        let zdlsita = match sin_theta {
            Some(s) => s.clamp(0.0_f64, 1.0_f64),
            None => (1.0_f64 - zdlx * zdlx).max(0.0_f64).sqrt(),
        };
        let mut cos_k = vec![0.0_f64; insmax + 1];
        let mut sin_k = vec![0.0_f64; insmax + 1];
        if zdlsita.abs() <= f64::EPSILON.sqrt() {
            let sign = if zdlx >= 0.0_f64 { 1.0_f64 } else { -1.0_f64 };
            cos_k[0] = 1.0_f64;
            for k in 1..=insmax {
                cos_k[k] = if k.is_multiple_of(2) { 1.0_f64 } else { sign };
            }
            out_tri[tri_idx(0, 0)] = 1.0_f64;
            let mut jn = 2_usize;
            while jn <= insmax {
                let zfn_row = tri_idx(jn, 0);
                let mut zdlk = 0.5_f64 * coeffs.zfn[zfn_row];
                let mut jk = 2_usize;
                while jk <= jn {
                    zdlk += coeffs.zfn[zfn_row + jk] * cos_k[jk];
                    jk += 2;
                }
                out_tri[tri_idx(jn, 0)] = zdlk;
                jn += 2;
            }
            let mut jn = 1_usize;
            while jn <= insmax {
                let zfn_row = tri_idx(jn, 0);
                let mut zdlk = 0.0_f64;
                let mut jk = 1_usize;
                while jk <= jn {
                    zdlk += coeffs.zfn[zfn_row + jk] * cos_k[jk];
                    jk += 2;
                }
                out_tri[tri_idx(jn, 0)] = zdlk;
                jn += 2;
            }
            return out_tri;
        }

        let zdl1sita = 1.0_f64 / zdlsita;
        let zdlx1 = if sin_theta.is_some() {
            zdlsita.atan2(zdlx)
        } else {
            zdlx.acos()
        };
        cos_k[0] = 1.0_f64;
        for k in 1..=insmax {
            let (s, c) = ((k as f64) * zdlx1).sin_cos();
            sin_k[k] = s;
            cos_k[k] = c;
        }

        out_tri[tri_idx(0, 0)] = 1.0_f64;
        let mut jn = 2_usize;
        while jn <= insmax {
            let zfn_row = tri_idx(jn, 0);
            let mut zdlk = 0.5_f64 * coeffs.zfn[zfn_row];
            let mut zdlldn = 0.0_f64;
            let dda_n = coeffs.dda[jn];
            let mut jk = 2_usize;
            while jk <= jn {
                let c = coeffs.zfn[zfn_row + jk];
                zdlk += c * cos_k[jk];
                zdlldn += dda_n * c * (jk as f64) * sin_k[jk];
                jk += 2;
            }
            let p_row = tri_idx(jn, 0);
            out_tri[p_row] = zdlk;
            out_tri[p_row + 1] = zdlldn;
            jn += 2;
        }
        let mut jn = 1_usize;
        while jn <= insmax {
            let zfn_row = tri_idx(jn, 0);
            let mut zdlk = 0.0_f64;
            let mut zdlldn = 0.0_f64;
            let dda_n = coeffs.dda[jn];
            let mut jk = 1_usize;
            while jk <= jn {
                let c = coeffs.zfn[zfn_row + jk];
                zdlk += c * cos_k[jk];
                zdlldn += dda_n * c * (jk as f64) * sin_k[jk];
                jk += 2;
            }
            let p_row = tri_idx(jn, 0);
            out_tri[p_row] = zdlk;
            out_tri[p_row + 1] = zdlldn;
            jn += 2;
        }

        let zdls = zdl1sita * f64::MIN_POSITIVE;
        for n in 2..=insmax {
            let prev = out_tri[tri_idx(n - 1, n - 1)];
            let mut val = prev * zdlsita * coeffs.ddh[n];
            if val.abs() < zdls {
                val = 0.0_f64;
            }
            out_tri[tri_idx(n, n)] = val;
        }
        for n in 3..=insmax {
            let row_n = tri_idx(n, 0);
            let row_nm1 = tri_idx(n - 1, 0);
            let row_nm2 = tri_idx(n - 2, 0);
            for m in 2..n {
                out_tri[row_n + m] = coeffs.ddc[row_n + m] * out_tri[row_nm2 + (m - 2)]
                    - coeffs.ddd[row_n + m] * out_tri[row_nm1 + (m - 2)] * zdlx
                    + coeffs.dde[row_n + m] * out_tri[row_nm1 + m] * zdlx;
            }
        }
        out_tri
    }

    fn assert_close_f64(actual: f64, expected: f64, ctx: &str) {
        if actual.is_nan() && expected.is_nan() {
            return;
        }
        let rtol = 1.0e-11_f64;
        let atol = 1.0e-12_f64;
        let diff = (actual - expected).abs();
        let tol = atol + rtol * expected.abs();
        assert!(
            diff <= tol,
            "parity mismatch ({ctx}): actual={actual:.17e}, expected={expected:.17e}, diff={diff:.3e}, tol={tol:.3e}"
        );
    }

    #[test]
    fn rolling_row_parity_across_all_setup_paths_and_edge_cases() {
        use fullpos_core::GaussianGridSpec;

        // 1. supol parity (including T0..T3, T31, T255, poles, near-poles)
        for &trunc in &[0_usize, 1, 2, 3, 31, 255] {
            let coeffs = PolCoeffs::build(trunc);
            for &mu in &[1.0_f64, -1.0, 1.0 - 1.0e-15, 0.999_999, 0.37, 0.0, -0.83] {
                let sin_t = (1.0_f64 - mu * mu).max(0.0).sqrt();
                let actual = supol(trunc, mu, sin_t).unwrap();
                let ref_tri = reference_eval_triangle_scalar(&coeffs, mu, Some(sin_t));
                let mut idx = 0_usize;
                for m in 0..=trunc {
                    for n in m..=trunc {
                        assert_close_f64(
                            actual[idx],
                            ref_tri[tri_idx(n, m)],
                            &format!("supol T{trunc} mu={mu} m={m} n={n}"),
                        );
                        idx += 1;
                    }
                }
            }
        }

        // 2. suleg parity across small, non-multiple-of-8, and T255/N128 grids
        for &(trunc, nlat) in &[(0_usize, 2_usize), (1, 4), (15, 18), (63, 64), (255, 256)] {
            let quad = sugaw(nlat).unwrap();
            let table = suleg(trunc, &quad).unwrap();
            let coeffs = PolCoeffs::build(trunc + 1);
            let ndgnh = nlat / 2;
            for jgl in 0..ndgnh {
                let ref_tri = reference_eval_triangle_scalar(&coeffs, quad.mu[jgl], None);
                for m in 0..=trunc {
                    let sym = &table.sym_blocks[m];
                    for k in 0..sym.ncols() {
                        assert_close_f64(
                            sym[(jgl, k)],
                            ref_tri[tri_idx(m + 2 * k, m)],
                            &format!("suleg sym T{trunc}/nlat={nlat} jgl={jgl} m={m} k={k}"),
                        );
                    }
                    let asym = &table.asym_blocks[m];
                    for k in 0..asym.ncols() {
                        assert_close_f64(
                            asym[(jgl, k)],
                            ref_tri[tri_idx(m + 1 + 2 * k, m)],
                            &format!("suleg asym T{trunc}/nlat={nlat} jgl={jgl} m={m} k={k}"),
                        );
                    }
                }
            }
        }

        // 3. suleg_for_geometry parity on reduced octahedral grids (respecting lat_starts & ndglu)
        for &(trunc, nlat) in &[(15_usize, 32_usize), (47, 96), (127, 256)] {
            let grid = GaussianGridSpec::octahedral(nlat).unwrap();
            let quad = sugaw(nlat).unwrap();
            let geom = SpectralGeometry::build_with_quad(grid, trunc, &quad).unwrap();
            let table = suleg_for_geometry(&geom, &quad).unwrap();
            let coeffs = PolCoeffs::build(trunc + 1);
            let ndgnh = nlat / 2;
            for jgl in 0..ndgnh {
                let ref_tri = reference_eval_triangle_scalar(&coeffs, quad.mu[jgl], None);
                for m in 0..=trunc {
                    let isl = table.lat_starts[m];
                    let nrows = table.sym_blocks[m].nrows();
                    if jgl < isl || jgl >= isl + nrows {
                        continue;
                    }
                    let row = jgl - isl;
                    let sym = &table.sym_blocks[m];
                    for k in 0..sym.ncols() {
                        assert_close_f64(
                            sym[(row, k)],
                            ref_tri[tri_idx(m + 2 * k, m)],
                            &format!(
                                "suleg_geom sym T{trunc}/O{} jgl={jgl} m={m} k={k}",
                                nlat / 2
                            ),
                        );
                    }
                    let asym = &table.asym_blocks[m];
                    for k in 0..asym.ncols() {
                        assert_close_f64(
                            asym[(row, k)],
                            ref_tri[tri_idx(m + 1 + 2 * k, m)],
                            &format!(
                                "suleg_geom asym T{trunc}/O{} jgl={jgl} m={m} k={k}",
                                nlat / 2
                            ),
                        );
                    }
                }
            }
        }

        // 4. eval_legendre_on_mus parity (including poles, near-poles, non-finite, non-multiple of 8)
        let mixed_mus = [
            1.0_f64,
            1.0 - 1.0e-15,
            0.999_99,
            0.85,
            0.61,
            0.33,
            0.12,
            0.0,
            f64::NAN,
            -0.14,
            -0.42,
            -0.77,
            -0.999_99,
            -1.0 + 1.0e-15,
            -1.0,
            f64::INFINITY,
            f64::NEG_INFINITY,
            0.5,
            -0.5,
        ];
        assert!(eval_legendre_on_mus(&[], 4, 6)
            .iter()
            .all(|m| m.nrows() == 0));
        for &(max_m, max_deg) in &[(0_usize, 0_usize), (15, 32), (63, 63)] {
            let blocks = eval_legendre_on_mus(&mixed_mus, max_m, max_deg);
            let coeffs = PolCoeffs::build(max_deg);
            for (row, &mu) in mixed_mus.iter().enumerate() {
                let ref_tri = reference_eval_triangle_scalar(&coeffs, mu, None);
                for (m, mat) in blocks.iter().enumerate() {
                    for col in 0..mat.ncols() {
                        assert_close_f64(
                            mat[(row, col)],
                            ref_tri[tri_idx(m + col, m)],
                            &format!("eval_on_mus max_m={max_m} max_deg={max_deg} row={row} mu={mu} m={m} col={col}"),
                        );
                    }
                }
            }
        }

        // 5. eval_legendre_split_nh parity (including poles, non-finite, non-multiple of 8)
        let (empty_s, empty_a) = eval_legendre_split_nh(&[], 4, 6);
        assert!(empty_s.iter().all(|m| m.nrows() == 0));
        assert!(empty_a.iter().all(|m| m.nrows() == 0));
        let nh_mus = [
            1.0_f64,
            1.0 - 1.0e-15,
            0.999_99,
            0.91,
            0.79,
            0.65,
            0.51,
            0.37,
            f64::NAN,
            0.23,
            0.11,
            0.05,
            0.0,
            f64::INFINITY,
            0.44,
            0.88,
            0.17,
        ];
        for &(max_m, max_deg) in &[(0_usize, 0_usize), (15, 32), (63, 64)] {
            let (sym_blocks, asym_blocks) = eval_legendre_split_nh(&nh_mus, max_m, max_deg);
            let coeffs = PolCoeffs::build(max_deg);
            for (row, &mu) in nh_mus.iter().enumerate() {
                let ref_tri = reference_eval_triangle_scalar(&coeffs, mu, None);
                for m in 0..=max_m {
                    for k in 0..sym_blocks[m].ncols() {
                        assert_close_f64(
                            sym_blocks[m][(row, k)],
                            ref_tri[tri_idx(m + 2 * k, m)],
                            &format!("eval_split_nh sym max_m={max_m} max_deg={max_deg} row={row} m={m} k={k}"),
                        );
                    }
                    for k in 0..asym_blocks[m].ncols() {
                        assert_close_f64(
                            asym_blocks[m][(row, k)],
                            ref_tri[tri_idx(m + 1 + 2 * k, m)],
                            &format!("eval_split_nh asym max_m={max_m} max_deg={max_deg} row={row} m={m} k={k}"),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn rolling_strip_scratch_allocation_is_bounded_and_over_99pct_smaller() {
        let half_mb = 512 * 1024;
        for &(trunc, legacy_tile_lats) in &[(639_usize, 32_usize), (1279, 32)] {
            let insmax = trunc + 1;
            let rolling_bytes = RollingStripScratch::rolling_rows_bytes(insmax);
            let total_bytes = RollingStripScratch::total_bytes(insmax);
            let tri_len = (insmax + 1) * (insmax + 2) / 2;
            let legacy_tile_bytes = legacy_tile_lats * tri_len * std::mem::size_of::<f64>();

            assert!(
                total_bytes < half_mb,
                "T{trunc} per-worker scratch ({total_bytes} B) must stay below 0.5 MiB ({half_mb} B)"
            );
            assert!(
                rolling_bytes <= 256 * 1024,
                "T{trunc} rolling 3-row buffer ({rolling_bytes} B) should fit in 256 KiB L2"
            );
            let reduction_pct = 100.0 * (1.0 - (total_bytes as f64) / (legacy_tile_bytes as f64));
            assert!(
                reduction_pct > 99.0,
                "T{trunc} temp scratch reduction ({reduction_pct:.2}%) must exceed 99%"
            );
        }

        // Verify actual allocated capacities match the formula.
        let scratch = RollingStripScratch::new(1280);
        let actual_bytes = (scratch.row_nm2.len()
            + scratch.row_nm1.len()
            + scratch.row_n.len()
            + scratch.cos_k.len()
            + scratch.sin_k.len())
            * std::mem::size_of::<[f64; STRIP_LATS]>();
        assert_eq!(actual_bytes, RollingStripScratch::total_bytes(1280));
    }

    #[test]
    fn legendre_band_ranges_handles_extreme_tile_without_overflow() {
        crate::with_runtime_config(
            |cfg| cfg.legendre_setup_lat_tile = usize::MAX,
            || {
                assert_eq!(legendre_band_ranges(0, true), Vec::<(usize, usize)>::new());
                assert_eq!(legendre_band_ranges(17, false), vec![(0, 17)]);
                assert_eq!(legendre_band_ranges(17, true), vec![(0, 17)]);
            },
        );
    }
}
