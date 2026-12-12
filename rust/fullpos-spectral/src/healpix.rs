//! Pure-Rust ECMWF HEALPix (`H<N>`, `HN<N>`) spherical harmonic transform engine
//! (`healpix_synthesis`, `healpix_vordiv_synthesis`, `healpix_fit`).
//!
//! Exploits HEALPix's exact iso-latitude equatorial symmetry (`z[nrings - 1 - j] == -z[j]`,
//! identical `nlon` and identical `lon0` across mirror rings) to reuse `fullpos-spectral`'s
//! Belousov `f64` half-sphere `faer` DGEMM Legendre engine up to degree `n = trunc + 1`,
//! paired with O(1) cached `realfft` plans and deduplicated phase-shift twiddles `exp(±i m lon0)`.
//!
//! Conventions & guarantees:
//! - Spectral coefficient layout & IFS normalization (`0.5 * integral_{-1}^1 [P_n^m]^2 dmu = 1`,
//!   `nspec2 = (trunc + 1) * (trunc + 2)`, outer `m = 0..=trunc`, inner `n = m..=trunc`,
//!   interleaved `(re, im)`, `m == 0` strictly real) match `SpectralPlan` bit-for-bit.
//! - Exact modulo-`nlon` phase-shifted aliasing fold (`FTINV`) and exact mathematical transpose
//!   (`FTDIR`) handle arbitrary truncations `T` even on narrow polar rings where `m >= nlon / 2`.
//! - `healpix_fit` applies equal-area IFS ring quadrature weights `w_j = nlon_j / npix`
//!   (`sum == 1.0`, equatorial ring weighted once) plus chunk-local `f64` Richardson iterative
//!   refinement (`a_{k+1} = a_k + A(f - S(a_k))`) driving band-limited round-trip error `< 1e-12`.
//! - `HealpixOrder::Nested` fuses permutation directly into per-field gather/scatter via a
//!   compact `u32` `ring_to_nest` LUT without duplicating multi-level 3D cubes.

use core::f64::consts::PI;
use core::fmt;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Par};
use fullpos_core::constants::RA;
use fullpos_core::{
    nspec2_for_truncation, FullposError, FullposFloat, HealpixGridSpec, HealpixOrder, Result,
};
use num_complex::Complex64;
use rayon::prelude::*;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

use crate::engine::{
    assemble_nh_sh_fourier_m, map_wavenumbers_balanced, should_parallelize, ScratchMat,
};
use crate::geometry::vdtuv_m_tables;
use crate::legendre::eval_legendre_split_nh;

/// Default maximum number of cached [`HealpixSpectralPlan`] instances retained in the LRU cache.
pub const DEFAULT_MAX_CACHED_HEALPIX_PLANS: usize = 4;

/// Default number of Richardson iterative refinement sweeps in [`healpix_fit`].
pub const DEFAULT_HEALPIX_FIT_ITERATIONS: usize = 3;

/// Maximum permitted Richardson iterations in [`healpix_fit`].
pub const MAX_HEALPIX_FIT_ITERATIONS: usize = 10;

/// Target upper bound on intermediate Fourier scratch memory per streaming field chunk (~128 MiB).
const TARGET_HEALPIX_FOURIER_BYTES: usize = 128 * 1024 * 1024;

/// Upper bound on fields processed per Legendre DGEMM / FFT streaming chunk.
const MAX_HEALPIX_FIELDS_PER_CHUNK: usize = 32;

/// Cache key identifying a [`HealpixSpectralPlan`] by `(nside, order, trunc)`.
///
/// Note that [`HealpixSpectralPlanCache::get_or_build`] still shares the heavy
/// Legendre/FFT/twiddle core across `Ring` and `Nested` entries with matching `(nside, trunc)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct HealpixSpectralPlanKey {
    pub nside: usize,
    pub order: HealpixOrder,
    pub trunc: usize,
}

#[derive(Default)]
struct HpLeinvScalarScratch {
    b_sym: ScratchMat,
    b_asym: ScratchMat,
    c_sym: ScratchMat,
    c_asym: ScratchMat,
}

#[derive(Default)]
struct HpVordivSynthScratch {
    b_sym: ScratchMat,
    b_asym: ScratchMat,
    c_sym: ScratchMat,
    c_asym: ScratchMat,
    vor_m: Vec<f64>,
    div_m: Vec<f64>,
    u_m: Vec<f64>,
    v_m: Vec<f64>,
}

#[derive(Default)]
struct HpLedirScalarScratch {
    b_sym: ScratchMat,
    b_asym: ScratchMat,
    c_sym: ScratchMat,
    c_asym: ScratchMat,
}

#[derive(Default)]
struct HpFtinvRingScratch {
    spec_scratch: Vec<Complex64>,
    fft_scratch: Vec<Complex64>,
    ring_f64: Vec<f64>,
}

#[derive(Default)]
struct HpFtdirRingScratch {
    ring_f64: Vec<f64>,
    spec_scratch: Vec<Complex64>,
    fft_scratch: Vec<Complex64>,
}

/// Order-independent heavy tables (`sym_blocks`, `asym_blocks`, `realfft` plans, twiddles,
/// `VDTUV` tables, and lazy `u32` Ring->Nested LUT) shared across `Ring` and `Nested` plans
/// for the same `(nside, trunc)` — cutting cache RSS in half and eliminating rebuild latency
/// when switching between `H<N>` and `HN<N>`.
struct HealpixSpectralCore {
    nspec2: usize,
    nspec2_ext: usize,
    ndgnh: usize,
    n_pairs: usize,
    m_offsets: Vec<usize>,
    lat_starts: Vec<usize>,
    ndglu: Vec<usize>,
    /// Highest active zonal wavenumber `m <= trunc` for each NH ring `0..ndgnh`.
    max_m_by_nh: Vec<usize>,
    /// Symmetric (`even n - m`) Legendre blocks trimmed to `lat_starts[m]..ndgnh` up to `T + 1`.
    sym_blocks: Vec<Mat<f64>>,
    /// Antisymmetric (`odd n - m`) Legendre blocks trimmed to `lat_starts[m]..ndgnh` up to `T + 1`
    /// (equatorial row strictly `0.0`).
    asym_blocks: Vec<Mat<f64>>,
    /// Equal-area IFS ring quadrature weight `nlon[j] / npix` for `j = 0..ndgnh`.
    ring_weights_nh: Vec<f64>,
    /// `1 / (RA * sqrt(1 - z_j^2))` for `j = 0..ndgnh` (`FSC` wind scaling).
    racthe_nh: Vec<f64>,
    /// Per-NH-ring longitude counts (`len == ndgnh`).
    nlon_nh: Vec<usize>,
    /// Starting Ring-order flat pixel offset for every global ring `0..nrings`.
    ring_offsets: Vec<usize>,
    /// Whether NH ring `j` is half-pixel shifted (`lon0 == pi / nlon[j]`; false means `lon0 == 0`).
    half_shifted_nh: Vec<bool>,
    /// Index into `twiddles_by_r` (`0..nside`) for each NH ring `j`.
    twiddle_idx_nh: Vec<usize>,
    /// Deduplicated forward phase-shift twiddles `exp(+i m pi / (4*(r+1)))` for `r = 0..nside`,
    /// length `(trunc + 1).min(8 * (r + 1))` (periodic with period `2 * nlon`).
    twiddles_by_r: Vec<Vec<Complex64>>,
    /// O(1) forward `realfft` plans indexed by NH ring `0..ndgnh`.
    r2c_by_nh: Vec<Arc<dyn RealToComplex<f64>>>,
    /// O(1) inverse `realfft` plans indexed by NH ring `0..ndgnh`.
    c2r_by_nh: Vec<Arc<dyn ComplexToReal<f64>>>,
    /// Inverse Laplacian eigenvalues `-RA^2 / (n*(n+1))` (`n = 0..=trunc + 2`, `0.0` at `n = 0`).
    rlapin: Vec<f64>,
    /// Flattened `REPSNM(m, n)` table for `VDTUV` (`m = 0..=trunc`, `n = m..=trunc + 2`).
    repsnm: Vec<f64>,
    /// Offsets into `repsnm` per `m = 0..=trunc`.
    repsnm_offsets: Vec<usize>,
    /// Lazily populated compact `u32` Ring -> Nested pixel LUT (initialized once on first `Nested` use).
    ring_to_nest_u32: OnceLock<Vec<u32>>,
}

impl HealpixSpectralCore {
    fn build(spec: HealpixGridSpec, trunc: usize) -> Result<Self> {
        let nspec2 = nspec2_for_truncation(trunc)?;
        let nspec2_ext = (trunc + 1).checked_mul(trunc + 4).ok_or_else(|| {
            FullposError::InvalidArgument(format!("T{trunc} overflows nspec2_ext"))
        })?;

        let ns = spec.nside;
        let ndgnh = 2 * ns;
        let n_pairs = ndgnh - 1;
        let nrings = spec.nrings;
        let npix = spec.npoints;
        let inv_npix = 1.0_f64 / (npix as f64);

        let mut mus_nh = Vec::with_capacity(ndgnh);
        let mut ring_weights_nh = Vec::with_capacity(ndgnh);
        let mut racthe_nh = Vec::with_capacity(ndgnh);
        let mut nlon_nh = Vec::with_capacity(ndgnh);
        let mut half_shifted_nh = Vec::with_capacity(ndgnh);
        let mut twiddle_idx_nh = Vec::with_capacity(ndgnh);

        for j in 0..ndgnh {
            let z = spec.ring_z(j);
            let nlon = spec.ring_nlon(j);
            mus_nh.push(z);
            ring_weights_nh.push((nlon as f64) * inv_npix);
            let sin_theta = (1.0_f64 - z * z).max(0.0_f64).sqrt();
            racthe_nh.push(1.0_f64 / (RA * sin_theta));
            nlon_nh.push(nlon);
            let half_shifted = j < ns || ((j + ns) & 1) == 1;
            half_shifted_nh.push(half_shifted);
            twiddle_idx_nh.push(if j < ns { j } else { ns - 1 });
        }

        let ring_offsets: Vec<usize> = (0..nrings).map(|j| spec.ring_offset(j)).collect();

        // Build half-sphere Legendre polynomials up to `n = trunc + 1`, enforce exact 0.0 on the
        // equatorial row of `asym_blocks`, and trim exact-underflow leading polar rows.
        // Move untrimmed blocks directly out of `full_sym`/`full_asym` to avoid doubling peak RSS.
        let (full_sym, full_asym) = eval_legendre_split_nh(&mus_nh, trunc, trunc + 1);
        let j_eq = ndgnh - 1;
        let mut lat_starts = Vec::with_capacity(trunc + 1);
        let mut ndglu = Vec::with_capacity(trunc + 1);
        let mut max_m_by_nh = vec![0_usize; ndgnh];
        let mut sym_blocks = Vec::with_capacity(trunc + 1);
        let mut asym_blocks = Vec::with_capacity(trunc + 1);

        let polar_zero_trim_eps = fullpos_core::runtime_config::healpix_polar_zero_trim_eps();
        for (m, (sym_full, mut asym_full)) in full_sym.into_iter().zip(full_asym).enumerate() {
            let n_asym_ext = asym_full.ncols();
            for k in 0..n_asym_ext {
                asym_full[(j_eq, k)] = 0.0_f64;
            }
            let n_sym_ext = sym_full.ncols();

            let mut isl = 0_usize;
            while isl < j_eq {
                let mut any_nz = false;
                for k in 0..n_sym_ext {
                    if sym_full[(isl, k)].abs() > polar_zero_trim_eps {
                        any_nz = true;
                        break;
                    }
                }
                if !any_nz {
                    for k in 0..n_asym_ext {
                        if asym_full[(isl, k)].abs() > polar_zero_trim_eps {
                            any_nz = true;
                            break;
                        }
                    }
                }
                if any_nz {
                    break;
                }
                isl += 1;
            }

            let rows = ndgnh - isl;
            lat_starts.push(isl);
            ndglu.push(rows);
            for slot in &mut max_m_by_nh[isl..ndgnh] {
                *slot = m;
            }
            if isl == 0 {
                sym_blocks.push(sym_full);
                asym_blocks.push(asym_full);
            } else {
                // Column-major stride-1 memcpy via `faer::MatMut::copy_from`.
                let mut sb = Mat::<f64>::zeros(rows, n_sym_ext);
                sb.as_mut().copy_from(sym_full.as_ref().subrows(isl, rows));
                let mut ab = Mat::<f64>::zeros(rows, n_asym_ext);
                ab.as_mut().copy_from(asym_full.as_ref().subrows(isl, rows));
                sym_blocks.push(sb);
                asym_blocks.push(ab);
            }
        }

        // Build deduplicated phase-shift twiddles `exp(+i m pi / nlon)` for unique `nlon = 4*(r+1)`.
        let mut twiddles_by_r = Vec::with_capacity(ns);
        for r in 0..ns {
            let nlon = 4 * (r + 1);
            let lon0 = PI / (nlon as f64);
            let period = 2 * nlon;
            let len = (trunc + 1).min(period);
            let mut tw = Vec::with_capacity(len);
            for m in 0..len {
                let (s, c) = ((m as f64) * lon0).sin_cos();
                tw.push(Complex64::new(c, s));
            }
            twiddles_by_r.push(tw);
        }

        // Build cached `realfft` plans for every unique ring length (`4, 8, ..., 4*ns`).
        let mut planner = RealFftPlanner::<f64>::new();
        let mut r2c_map: HashMap<usize, Arc<dyn RealToComplex<f64>>> = HashMap::with_capacity(ns);
        let mut c2r_map: HashMap<usize, Arc<dyn ComplexToReal<f64>>> = HashMap::with_capacity(ns);
        for &nlon in &nlon_nh {
            r2c_map
                .entry(nlon)
                .or_insert_with(|| planner.plan_fft_forward(nlon));
            c2r_map
                .entry(nlon)
                .or_insert_with(|| planner.plan_fft_inverse(nlon));
        }
        let r2c_by_nh: Vec<_> = nlon_nh
            .iter()
            .map(|nlon| Arc::clone(&r2c_map[nlon]))
            .collect();
        let c2r_by_nh: Vec<_> = nlon_nh
            .iter()
            .map(|nlon| Arc::clone(&c2r_map[nlon]))
            .collect();

        // Standard spectral m_offsets, RLAPIN, and REPSNM tables (matching SpectralGeometry).
        let mut m_offsets = Vec::with_capacity(trunc + 1);
        let mut off = 0_usize;
        for m in 0..=trunc {
            m_offsets.push(off);
            off += (trunc + 1 - m) * 2;
        }
        debug_assert_eq!(off, nspec2);

        let ra2 = RA * RA;
        let mut rlapin = vec![0.0_f64; trunc + 3];
        for (n, slot) in rlapin.iter_mut().enumerate().skip(1) {
            let nn1 = (n as f64) * ((n + 1) as f64);
            *slot = -ra2 / nn1;
        }

        let mut repsnm_offsets = Vec::with_capacity(trunc + 1);
        let mut total_eps = 0_usize;
        for m in 0..=trunc {
            repsnm_offsets.push(total_eps);
            total_eps += trunc + 3 - m;
        }
        let mut repsnm = Vec::with_capacity(total_eps);
        for m in 0..=trunc {
            let mf = m as f64;
            let m2 = mf * mf;
            for n in m..=(trunc + 2) {
                if n == m {
                    repsnm.push(0.0_f64);
                } else {
                    let nf = n as f64;
                    let n2 = nf * nf;
                    repsnm.push(((n2 - m2) / (4.0_f64 * n2 - 1.0_f64)).sqrt());
                }
            }
        }

        Ok(Self {
            nspec2,
            nspec2_ext,
            ndgnh,
            n_pairs,
            m_offsets,
            lat_starts,
            ndglu,
            max_m_by_nh,
            sym_blocks,
            asym_blocks,
            ring_weights_nh,
            racthe_nh,
            nlon_nh,
            ring_offsets,
            half_shifted_nh,
            twiddle_idx_nh,
            twiddles_by_r,
            r2c_by_nh,
            c2r_by_nh,
            rlapin,
            repsnm,
            repsnm_offsets,
            ring_to_nest_u32: OnceLock::new(),
        })
    }

    fn ensure_nested_lut(&self, spec: HealpixGridSpec) -> Result<()> {
        if self.ring_to_nest_u32.get().is_some() {
            return Ok(());
        }
        let npix = spec.npoints;
        if u32::try_from(npix).is_err() {
            return Err(FullposError::InvalidGrid(format!(
                "HEALPix npix={npix} exceeds u32 index limit for nested LUT"
            )));
        }
        let _ = self.ring_to_nest_u32.get_or_init(|| {
            if should_parallelize(npix) {
                (0..npix)
                    .into_par_iter()
                    .map(|r| spec.ring_to_nest(r) as u32)
                    .collect()
            } else {
                (0..npix).map(|r| spec.ring_to_nest(r) as u32).collect()
            }
        });
        Ok(())
    }
}

/// Precomputed spherical harmonic transform plan for a HEALPix grid `H<N>` / `HN<N>` and
/// triangular truncation `T`.
///
/// Stores exact equatorial symmetry tables (`2 * nside` NH + equator rings), polar
/// zero-trimmed Legendre rows (`POLAR_ZERO_TRIM_EPS = 1e-300`), cached `realfft` plans,
/// and (for `Nested` grids) a compact `u32` `ring_to_nest` LUT fused into gather/scatter.
pub struct HealpixSpectralPlan {
    /// Target/source HEALPix grid descriptor (`nside`, `order`, `nrings`, `npoints`).
    pub spec: HealpixGridSpec,
    /// Triangular spectral truncation (`NSMAX = T`).
    pub trunc: usize,
    /// Standard real spectral count `(T + 1) * (T + 2)`.
    pub nspec2: usize,
    /// Extended real spectral count `(T + 1) * (T + 4)` (`n = m..=T + 1` for `VDTUV`).
    pub nspec2_ext: usize,
    /// Number of unique NH + equator rings (`2 * nside`; index `2 * nside - 1` is the equator).
    pub ndgnh: usize,
    /// Number of strict NH/SH mirror pairs (`2 * nside - 1`).
    pub n_pairs: usize,
    /// Starting real-element offset for each zonal wavenumber `m = 0..=trunc` in `nspec2`.
    pub m_offsets: Vec<usize>,
    /// First active NH ring index per wavenumber `m` (after exact-underflow polar trimming).
    pub lat_starts: Vec<usize>,
    /// Active NH+equator ring count per wavenumber `m` (`ndgnh - lat_starts[m] >= 1`).
    pub ndglu: Vec<usize>,
    /// Shared order-independent Legendre/FFT/twiddle core (`Ring` & `Nested` share one allocation).
    core: Arc<HealpixSpectralCore>,
}

impl fmt::Debug for HealpixSpectralPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("HealpixSpectralPlan")
            .field("spec", &self.spec)
            .field("trunc", &self.trunc)
            .field("nspec2", &self.nspec2)
            .field("ndgnh", &self.ndgnh)
            .finish()
    }
}

impl HealpixSpectralPlan {
    /// Build a [`HealpixSpectralPlan`] for HEALPix grid `spec` and triangular truncation `trunc`,
    /// precomputing `SULEG` Legendre tables up to `n = trunc + 1`, `realfft` plans, and
    /// modulo-`nlon` phase-shift twiddles `exp(±i * m * lon0)`.
    pub fn build(spec: HealpixGridSpec, trunc: usize) -> Result<Self> {
        Self::build_with_core(spec, trunc, None)
    }

    fn build_with_core(
        spec: HealpixGridSpec,
        trunc: usize,
        shared_core: Option<Arc<HealpixSpectralCore>>,
    ) -> Result<Self> {
        let core = match shared_core {
            Some(c) => c,
            None => Arc::new(HealpixSpectralCore::build(spec, trunc)?),
        };
        if spec.order == HealpixOrder::Nested {
            core.ensure_nested_lut(spec)?;
        }
        Ok(Self {
            spec,
            trunc,
            nspec2: core.nspec2,
            nspec2_ext: core.nspec2_ext,
            ndgnh: core.ndgnh,
            n_pairs: core.n_pairs,
            m_offsets: core.m_offsets.clone(),
            lat_starts: core.lat_starts.clone(),
            ndglu: core.ndglu.clone(),
            core,
        })
    }

    #[cfg(test)]
    fn shares_core_with(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.core, &other.core)
    }

    #[inline]
    fn ring_to_nest_lut(&self) -> Option<&[u32]> {
        if self.spec.order == HealpixOrder::Nested {
            self.core.ring_to_nest_u32.get().map(Vec::as_slice)
        } else {
            None
        }
    }

    #[inline]
    fn n_sym_scalar(&self, m: usize) -> usize {
        (self.trunc - m) / 2 + 1
    }

    #[inline]
    fn n_asym_scalar(&self, m: usize) -> usize {
        (self.trunc - m).div_ceil(2)
    }

    #[inline]
    fn n_sym_ext(&self, m: usize) -> usize {
        self.core.sym_blocks[m].ncols()
    }

    #[inline]
    fn n_asym_ext(&self, m: usize) -> usize {
        self.core.asym_blocks[m].ncols()
    }

    /// Forward phase-shift twiddle `exp(+i m lon0)` for NH ring `nh_idx` and wavenumber `m`.
    #[inline]
    fn twiddle_fwd(&self, nh_idx: usize, m: usize) -> Complex64 {
        if !self.core.half_shifted_nh[nh_idx] || m == 0 {
            Complex64::new(1.0_f64, 0.0_f64)
        } else {
            let tw = &self.core.twiddles_by_r[self.core.twiddle_idx_nh[nh_idx]];
            tw[m % tw.len()]
        }
    }

    /// Approximate Fourier scratch bytes per field for chunk sizing.
    fn fourier_bytes_per_field(&self) -> usize {
        let entries: usize = self.ndglu.iter().map(|&d| 2 * d - 1).sum();
        entries.max(1) * core::mem::size_of::<Complex64>()
    }

    /// Choose a bounded field chunk size keeping intermediate Fourier scratch within budget.
    fn choose_field_chunk(&self, nfld: usize, factor: usize) -> usize {
        let per_unit = self.fourier_bytes_per_field().saturating_mul(factor.max(1));
        let max_by_mem = (TARGET_HEALPIX_FOURIER_BYTES / per_unit.max(1)).max(1);
        nfld.min(max_by_mem.min(MAX_HEALPIX_FIELDS_PER_CHUNK))
            .max(1)
    }

    /// Choose a bounded field chunk size for Fourier-space `fit_into`, budgeting
    /// `2 * spec_bytes` (`spec_chunk_f64 + per_m`), `(if niter > 1 { 2 } else { 1 }) * ring_bins`,
    /// and (when `niter > 0`) `fourier_by_m` so peak transient scratch stays `<= 128 MiB`.
    fn choose_field_chunk_for_fit(&self, nfld: usize, niter: usize) -> usize {
        let spec_bytes = self.nspec2.saturating_mul(core::mem::size_of::<f64>());
        let ring_bins_bytes = (self.spec.npoints / 2 + self.spec.nrings)
            .saturating_mul(core::mem::size_of::<Complex64>());
        let bins_mult = if niter > 1 { 2 } else { 1 };
        let fourier_bytes = if niter > 0 {
            self.fourier_bytes_per_field()
        } else {
            0
        };
        let per_field = spec_bytes
            .saturating_mul(2)
            .saturating_add(ring_bins_bytes.saturating_mul(bins_mult))
            .saturating_add(fourier_bytes);
        let max_by_mem = (TARGET_HEALPIX_FOURIER_BYTES / per_field.max(1)).max(1);
        nfld.min(max_by_mem.min(MAX_HEALPIX_FIELDS_PER_CHUNK))
            .max(1)
    }

    /// Inverse scalar Legendre transform (`LEINV`) for `chunk_nfld` fields into `fourier_by_m[m]`
    /// with layout `[f * (2 * idglu - 1) + slot]`:
    /// - `0..idglu - 1`: strict NH rings `isl .. j_eq`
    /// - `idglu - 1`: equatorial ring `j_eq`
    /// - `idglu..2*idglu - 1`: strict SH mirrors of `isl .. j_eq`.
    fn leinv_scalar_chunk<T: FullposFloat>(
        &self,
        coeffs: &[T],
        chunk_nfld: usize,
    ) -> Vec<Vec<Complex64>> {
        let trunc = self.trunc;
        let nspec2 = self.nspec2;
        let use_par =
            should_parallelize(chunk_nfld.saturating_mul(nspec2).saturating_mul(self.ndgnh));

        let compute_m = |s: &mut HpLeinvScalarScratch, m: usize| -> Vec<Complex64> {
            let idglu = self.ndglu[m];
            let n_pairs_m = idglu - 1;
            let slot_stride = 2 * idglu - 1;
            let n_sym = self.n_sym_scalar(m);
            let n_asym = self.n_asym_scalar(m);
            let kifc = if m == 0 { chunk_nfld } else { 2 * chunk_nfld };
            let m_off = self.m_offsets[m];

            {
                let mut b_sym = s.b_sym.as_mut_sub(n_sym, kifc);
                for f in 0..chunk_nfld {
                    let f_off = f * nspec2 + m_off;
                    if m == 0 {
                        for k in 0..n_sym {
                            b_sym[(k, f)] = coeffs[f_off + 4 * k].to_f64();
                        }
                    } else {
                        for k in 0..n_sym {
                            b_sym[(k, 2 * f)] = coeffs[f_off + 4 * k].to_f64();
                            b_sym[(k, 2 * f + 1)] = coeffs[f_off + 4 * k + 1].to_f64();
                        }
                    }
                }
            }
            let p_sym = self.core.sym_blocks[m].as_ref().subcols(0, n_sym);
            matmul(
                s.c_sym.as_mut_sub(idglu, kifc),
                Accum::Replace,
                p_sym,
                s.b_sym.as_ref_sub(n_sym, kifc),
                1.0_f64,
                Par::Seq,
            );

            let has_asym = n_asym > 0 && n_pairs_m > 0;
            if has_asym {
                {
                    let mut b_asym = s.b_asym.as_mut_sub(n_asym, kifc);
                    for f in 0..chunk_nfld {
                        let f_off = f * nspec2 + m_off;
                        if m == 0 {
                            for k in 0..n_asym {
                                b_asym[(k, f)] = coeffs[f_off + 2 * (2 * k + 1)].to_f64();
                            }
                        } else {
                            for k in 0..n_asym {
                                b_asym[(k, 2 * f)] = coeffs[f_off + 2 * (2 * k + 1)].to_f64();
                                b_asym[(k, 2 * f + 1)] =
                                    coeffs[f_off + 2 * (2 * k + 1) + 1].to_f64();
                            }
                        }
                    }
                }
                let p_asym = self.core.asym_blocks[m]
                    .as_ref()
                    .submatrix(0, 0, n_pairs_m, n_asym);
                matmul(
                    s.c_asym.as_mut_sub(n_pairs_m, kifc),
                    Accum::Replace,
                    p_asym,
                    s.b_asym.as_ref_sub(n_asym, kifc),
                    1.0_f64,
                    Par::Seq,
                );
            }

            let c_sym = s.c_sym.as_ref_sub(idglu, kifc);
            let c_asym = if has_asym {
                Some(s.c_asym.as_ref_sub(n_pairs_m, kifc))
            } else {
                None
            };
            assemble_nh_sh_fourier_m(
                m,
                chunk_nfld,
                n_pairs_m,
                idglu,
                slot_stride,
                true,
                Some(c_sym),
                c_asym,
            )
        };

        map_wavenumbers_balanced::<HpLeinvScalarScratch, _, _>(trunc, use_par, compute_m)
    }

    /// Fold active modes `m = 0..=max_m_by_nh[nh_idx]` of `fourier_by_m` for ring `jgl` and
    /// field `src_f` with exact phase twiddle `exp(+i m lon0)` and modulo-`nlon` polar aliasing
    /// into `spec[..nlon/2 + 1]` (enforcing exact `0.0` imaginary parts at DC and Nyquist).
    ///
    /// Shared by `ftinv_ring_to_f64` and Fourier-space Richardson residual computation.
    #[inline]
    fn fold_fourier_ring_to_spec(
        &self,
        fourier_by_m: &[Vec<Complex64>],
        src_f: usize,
        jgl: usize,
        spec: &mut [Complex64],
    ) {
        let nrings = self.spec.nrings;
        let is_south = jgl > self.n_pairs;
        let nh_idx = if is_south { nrings - 1 - jgl } else { jgl };
        let nlon = self.core.nlon_nh[nh_idx];
        let half_nlon = nlon / 2;
        spec.fill(Complex64::new(0.0_f64, 0.0_f64));

        let max_m = self.core.max_m_by_nh[nh_idx];
        // Handle m = 0 outside the hot loop (`lat_starts[0] == 0` always).
        {
            let idglu0 = self.ndglu[0];
            let slot_stride0 = 2 * idglu0 - 1;
            let row0 = if is_south { idglu0 + nh_idx } else { nh_idx };
            spec[0].re = fourier_by_m[0][src_f * slot_stride0 + row0].re;
        }

        // Fast non-aliasing range `m in 1..=m_fast_end` (`m < nlon / 2`): zero `% nlon` division
        // and zero `% tw_len` division (since `tw_len == min(trunc + 1, 2 * nlon) > m_fast_end`).
        let m_fast_end = max_m.min(half_nlon - 1);
        let half_shifted = self.core.half_shifted_nh[nh_idx];
        if half_shifted {
            let tw_table = &self.core.twiddles_by_r[self.core.twiddle_idx_nh[nh_idx]];
            let tw_len = tw_table.len();
            for m in 1..=m_fast_end {
                let isl = self.lat_starts[m];
                if nh_idx < isl {
                    continue;
                }
                let idglu = self.ndglu[m];
                let slot_stride = 2 * idglu - 1;
                let j_local = nh_idx - isl;
                let row = if is_south { idglu + j_local } else { j_local };
                let val = fourier_by_m[m][src_f * slot_stride + row];
                let tw = tw_table[m];
                spec[m] = Complex64::new(
                    val.re * tw.re - val.im * tw.im,
                    val.re * tw.im + val.im * tw.re,
                );
            }
            for m in (m_fast_end + 1)..=max_m {
                let isl = self.lat_starts[m];
                if nh_idx < isl {
                    continue;
                }
                let idglu = self.ndglu[m];
                let slot_stride = 2 * idglu - 1;
                let j_local = nh_idx - isl;
                let row = if is_south { idglu + j_local } else { j_local };
                let val = fourier_by_m[m][src_f * slot_stride + row];
                let tw = tw_table[m % tw_len];
                let z = Complex64::new(
                    val.re * tw.re - val.im * tw.im,
                    val.re * tw.im + val.im * tw.re,
                );
                let r = m % nlon;
                if r == 0 {
                    spec[0].re += 2.0_f64 * z.re;
                } else if r < half_nlon {
                    spec[r] += z;
                } else if r == half_nlon {
                    spec[half_nlon].re += 2.0_f64 * z.re;
                } else {
                    spec[nlon - r] += z.conj();
                }
            }
        } else {
            for m in 1..=m_fast_end {
                let isl = self.lat_starts[m];
                if nh_idx < isl {
                    continue;
                }
                let idglu = self.ndglu[m];
                let slot_stride = 2 * idglu - 1;
                let j_local = nh_idx - isl;
                let row = if is_south { idglu + j_local } else { j_local };
                spec[m] = fourier_by_m[m][src_f * slot_stride + row];
            }
            for m in (m_fast_end + 1)..=max_m {
                let isl = self.lat_starts[m];
                if nh_idx < isl {
                    continue;
                }
                let idglu = self.ndglu[m];
                let slot_stride = 2 * idglu - 1;
                let j_local = nh_idx - isl;
                let row = if is_south { idglu + j_local } else { j_local };
                let z = fourier_by_m[m][src_f * slot_stride + row];
                let r = m % nlon;
                if r == 0 {
                    spec[0].re += 2.0_f64 * z.re;
                } else if r < half_nlon {
                    spec[r] += z;
                } else if r == half_nlon {
                    spec[half_nlon].re += 2.0_f64 * z.re;
                } else {
                    spec[nlon - r] += z.conj();
                }
            }
        }

        // Enforce exact 0.0 imaginary parts at DC and even-nlon Nyquist (`nlon` is always 4*k).
        spec[0].im = 0.0_f64;
        spec[half_nlon].im = 0.0_f64;
    }

    /// Synthesize one HEALPix ring `jgl` (`0..nrings`) for field `src_f` from `fourier_by_m`
    /// into `scratch.ring_f64[..nlon]`, applying exact phase shift `exp(+i m lon0)`, exact
    /// modulo-`nlon` aliasing fold for arbitrary `trunc`, and inverse FFT.
    ///
    /// Returns `(nlon, scale)` where `scale` is `racthe_nh[nh_idx]` when `scale_racthe` is true
    /// (else `1.0`), so callers can fuse `racthe` scaling into the real writeback pass.
    fn ftinv_ring_to_f64(
        &self,
        fourier_by_m: &[Vec<Complex64>],
        src_f: usize,
        scale_racthe: bool,
        jgl: usize,
        scratch: &mut HpFtinvRingScratch,
    ) -> Result<(usize, f64)> {
        let nrings = self.spec.nrings;
        let nh_idx = if jgl > self.n_pairs {
            nrings - 1 - jgl
        } else {
            jgl
        };
        let nlon = self.core.nlon_nh[nh_idx];
        let spec_len = nlon / 2 + 1;
        let scale = if scale_racthe {
            self.core.racthe_nh[nh_idx]
        } else {
            1.0_f64
        };

        if scratch.spec_scratch.len() < spec_len {
            scratch
                .spec_scratch
                .resize(spec_len, Complex64::new(0.0_f64, 0.0_f64));
        }
        let spec = &mut scratch.spec_scratch[..spec_len];
        self.fold_fourier_ring_to_spec(fourier_by_m, src_f, jgl, spec);

        let plan = &self.core.c2r_by_nh[nh_idx];
        let scratch_len = plan.get_scratch_len();
        if scratch.fft_scratch.len() < scratch_len {
            scratch
                .fft_scratch
                .resize(scratch_len, Complex64::new(0.0_f64, 0.0_f64));
        }
        if scratch.ring_f64.len() < nlon {
            scratch.ring_f64.resize(nlon, 0.0_f64);
        }
        plan.process_with_scratch(
            spec,
            &mut scratch.ring_f64[..nlon],
            &mut scratch.fft_scratch[..scratch_len],
        )
        .map_err(|e| FullposError::NumericalError(format!("HEALPix FTINV realfft error: {e}")))?;

        Ok((nlon, scale))
    }

    /// Fourier-space Richardson residual (`orig_bins -= fold_twiddle(fourier_by_m)`) mutated
    /// in-place when `niter == 1` (zero `res_bins` allocation, zero FFTs!).
    fn subtract_folded_in_place_chunk(
        &self,
        fourier_by_m: &[Vec<Complex64>],
        cnt: usize,
        orig_bins: &mut [Vec<Complex64>],
    ) {
        let nrings = self.spec.nrings;
        let use_par = should_parallelize(cnt.saturating_mul(self.spec.npoints));
        let process_ring =
            |spec_buf: &mut Vec<Complex64>, (jgl, ring_bins): (usize, &mut Vec<Complex64>)| {
                let nh_idx = if jgl > self.n_pairs {
                    nrings - 1 - jgl
                } else {
                    jgl
                };
                let spec_len = self.core.nlon_nh[nh_idx] / 2 + 1;
                if spec_buf.len() < spec_len {
                    spec_buf.resize(spec_len, Complex64::new(0.0_f64, 0.0_f64));
                }
                let spec = &mut spec_buf[..spec_len];
                for f in 0..cnt {
                    self.fold_fourier_ring_to_spec(fourier_by_m, f, jgl, spec);
                    for (bin, &s) in spec.iter().enumerate() {
                        ring_bins[bin * cnt + f] -= s;
                    }
                }
            };
        if use_par {
            orig_bins
                .par_iter_mut()
                .enumerate()
                .for_each_init(Vec::new, process_ring);
        } else {
            let mut spec_buf = Vec::new();
            for item in orig_bins.iter_mut().enumerate() {
                process_ring(&mut spec_buf, item);
            }
        }
    }

    /// Fourier-space Richardson residual (`res_bins = orig_bins - fold_twiddle(fourier_by_m)`)
    /// written into reusable pre-allocated `res_bins` (zero per-iter allocations, zero FFTs!).
    fn compute_folded_residual_chunk(
        &self,
        fourier_by_m: &[Vec<Complex64>],
        cnt: usize,
        orig_bins: &[Vec<Complex64>],
        res_bins: &mut [Vec<Complex64>],
    ) {
        let nrings = self.spec.nrings;
        let use_par = should_parallelize(cnt.saturating_mul(self.spec.npoints));
        let process_ring = |spec_buf: &mut Vec<Complex64>,
                            (jgl, (orig_ring, res_ring)): (
            usize,
            (&Vec<Complex64>, &mut Vec<Complex64>),
        )| {
            let nh_idx = if jgl > self.n_pairs {
                nrings - 1 - jgl
            } else {
                jgl
            };
            let spec_len = self.core.nlon_nh[nh_idx] / 2 + 1;
            if spec_buf.len() < spec_len {
                spec_buf.resize(spec_len, Complex64::new(0.0_f64, 0.0_f64));
            }
            let spec = &mut spec_buf[..spec_len];
            for f in 0..cnt {
                self.fold_fourier_ring_to_spec(fourier_by_m, f, jgl, spec);
                for (bin, &s) in spec.iter().enumerate() {
                    let idx = bin * cnt + f;
                    res_ring[idx] = orig_ring[idx] - s;
                }
            }
        };
        if use_par {
            orig_bins
                .par_iter()
                .zip(res_bins.par_iter_mut())
                .enumerate()
                .for_each_init(Vec::new, process_ring);
        } else {
            let mut spec_buf = Vec::new();
            for item in orig_bins.iter().zip(res_bins.iter_mut()).enumerate() {
                process_ring(&mut spec_buf, item);
            }
        }
    }

    #[inline]
    fn write_ring_out<T: FullposFloat>(dst: &mut [T], src: &[f64], scale_racthe: bool, scale: f64) {
        if scale_racthe {
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = T::from_f64(s * scale);
            }
        } else {
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = T::from_f64(s);
            }
        }
    }

    #[inline]
    fn scatter_ring_nested<T: FullposFloat>(
        field_out: &mut [T],
        lut_slice: &[u32],
        src: &[f64],
        scale_racthe: bool,
        scale: f64,
    ) {
        if scale_racthe {
            for (&nest_idx, &s) in lut_slice.iter().zip(src.iter()) {
                field_out[nest_idx as usize] = T::from_f64(s * scale);
            }
        } else {
            for (&nest_idx, &s) in lut_slice.iter().zip(src.iter()) {
                field_out[nest_idx as usize] = T::from_f64(s);
            }
        }
    }

    /// Execute `FTINV` from `fourier_by_m` into `out_gp` `(chunk_nfld, npix)` in either `Ring`
    /// (contiguous write) or `Nested` (fused scatter via `ring_to_nest_u32` — zero cube copy).
    fn ftinv_from_m_chunk<T: FullposFloat>(
        &self,
        fourier_by_m: &[Vec<Complex64>],
        field_offset: usize,
        chunk_nfld: usize,
        scale_racthe: bool,
        force_ring_order: bool,
        out_gp: &mut [T],
    ) -> Result<()> {
        let npix = self.spec.npoints;
        let nrings = self.spec.nrings;
        let r2n_opt = if force_ring_order {
            None
        } else {
            self.ring_to_nest_lut()
        };
        let use_nested = r2n_opt.is_some();
        let use_par = should_parallelize(chunk_nfld.saturating_mul(npix));

        if !use_nested {
            // Ring-ordered output: direct contiguous write per ring.
            if !use_par {
                let mut scratch = HpFtinvRingScratch::default();
                for (f, field_out) in out_gp.chunks_exact_mut(npix).enumerate() {
                    for jgl in 0..nrings {
                        let (nlon, scale) = self.ftinv_ring_to_f64(
                            fourier_by_m,
                            field_offset + f,
                            scale_racthe,
                            jgl,
                            &mut scratch,
                        )?;
                        let row_start = self.core.ring_offsets[jgl];
                        Self::write_ring_out(
                            &mut field_out[row_start..row_start + nlon],
                            &scratch.ring_f64[..nlon],
                            scale_racthe,
                            scale,
                        );
                    }
                }
                return Ok(());
            }

            if chunk_nfld >= 2 * rayon::current_num_threads() {
                return out_gp
                    .par_chunks_exact_mut(npix)
                    .enumerate()
                    .try_for_each_init(HpFtinvRingScratch::default, |scratch, (f, field_out)| {
                        for jgl in 0..nrings {
                            let (nlon, scale) = self.ftinv_ring_to_f64(
                                fourier_by_m,
                                field_offset + f,
                                scale_racthe,
                                jgl,
                                scratch,
                            )?;
                            let row_start = self.core.ring_offsets[jgl];
                            Self::write_ring_out(
                                &mut field_out[row_start..row_start + nlon],
                                &scratch.ring_f64[..nlon],
                                scale_racthe,
                                scale,
                            );
                        }
                        Ok(())
                    });
            }

            let mut rings = Vec::with_capacity(chunk_nfld * nrings);
            for (f, field_buf) in out_gp.chunks_exact_mut(npix).enumerate() {
                let mut rest = field_buf;
                for jgl in 0..nrings {
                    let nh_idx = if jgl > self.n_pairs {
                        nrings - 1 - jgl
                    } else {
                        jgl
                    };
                    let nlon = self.core.nlon_nh[nh_idx];
                    let (head, tail) = rest.split_at_mut(nlon);
                    rings.push((field_offset + f, jgl, head));
                    rest = tail;
                }
            }
            return rings.into_par_iter().try_for_each_init(
                HpFtinvRingScratch::default,
                |scratch, (src_f, jgl, ring_out)| {
                    let (nlon, scale) =
                        self.ftinv_ring_to_f64(fourier_by_m, src_f, scale_racthe, jgl, scratch)?;
                    Self::write_ring_out(ring_out, &scratch.ring_f64[..nlon], scale_racthe, scale);
                    Ok(())
                },
            );
        }

        // Nested-ordered output: fuse scatter per field with zero full-cube Ring duplicate.
        let r2n = r2n_opt.unwrap();
        if use_par && chunk_nfld > 1 {
            out_gp
                .par_chunks_exact_mut(npix)
                .enumerate()
                .try_for_each_init(HpFtinvRingScratch::default, |scratch, (f, field_out)| {
                    for jgl in 0..nrings {
                        let (nlon, scale) = self.ftinv_ring_to_f64(
                            fourier_by_m,
                            field_offset + f,
                            scale_racthe,
                            jgl,
                            scratch,
                        )?;
                        let row_start = self.core.ring_offsets[jgl];
                        Self::scatter_ring_nested(
                            field_out,
                            &r2n[row_start..row_start + nlon],
                            &scratch.ring_f64[..nlon],
                            scale_racthe,
                            scale,
                        );
                    }
                    Ok(())
                })
        } else if use_par && chunk_nfld == 1 {
            let mut ring_tmp = vec![T::ZERO; npix];
            self.ftinv_from_m_chunk(
                fourier_by_m,
                field_offset,
                1,
                scale_racthe,
                true,
                &mut ring_tmp,
            )?;
            for (r_idx, &nest_idx) in r2n.iter().enumerate() {
                out_gp[nest_idx as usize] = ring_tmp[r_idx];
            }
            Ok(())
        } else {
            let mut scratch = HpFtinvRingScratch::default();
            for (f, field_out) in out_gp.chunks_exact_mut(npix).enumerate() {
                for jgl in 0..nrings {
                    let (nlon, scale) = self.ftinv_ring_to_f64(
                        fourier_by_m,
                        field_offset + f,
                        scale_racthe,
                        jgl,
                        &mut scratch,
                    )?;
                    let row_start = self.core.ring_offsets[jgl];
                    Self::scatter_ring_nested(
                        field_out,
                        &r2n[row_start..row_start + nlon],
                        &scratch.ring_f64[..nlon],
                        scale_racthe,
                        scale,
                    );
                }
            }
            Ok(())
        }
    }

    /// Fused single-pass `FTINV` for stacked `(u, v)` chunks (`fourier_by_m` stores `u` at
    /// `0..cnt` and `v` at `cnt..2*cnt`), halving Rayon barriers and keeping per-ring twiddles,
    /// `realfft` plans, and `ring_to_nest_u32` LUT slices hot in L1 cache.
    fn ftinv_uv_from_m_chunk<T: FullposFloat>(
        &self,
        fourier_by_m: &[Vec<Complex64>],
        cnt: usize,
        out_u: &mut [T],
        out_v: &mut [T],
    ) -> Result<()> {
        let npix = self.spec.npoints;
        let nrings = self.spec.nrings;
        let r2n_opt = self.ring_to_nest_lut();
        let use_nested = r2n_opt.is_some();
        let nfld_uv = 2 * cnt;
        let use_par = should_parallelize(nfld_uv.saturating_mul(npix));

        if !use_nested {
            if !use_par {
                let mut scratch = HpFtinvRingScratch::default();
                for (f, (u_field, v_field)) in out_u
                    .chunks_exact_mut(npix)
                    .zip(out_v.chunks_exact_mut(npix))
                    .enumerate()
                {
                    for jgl in 0..nrings {
                        let row_start = self.core.ring_offsets[jgl];
                        let (nlon, scale) =
                            self.ftinv_ring_to_f64(fourier_by_m, f, true, jgl, &mut scratch)?;
                        Self::write_ring_out(
                            &mut u_field[row_start..row_start + nlon],
                            &scratch.ring_f64[..nlon],
                            true,
                            scale,
                        );
                        let (_, scale_v) =
                            self.ftinv_ring_to_f64(fourier_by_m, cnt + f, true, jgl, &mut scratch)?;
                        Self::write_ring_out(
                            &mut v_field[row_start..row_start + nlon],
                            &scratch.ring_f64[..nlon],
                            true,
                            scale_v,
                        );
                    }
                }
                return Ok(());
            }

            if cnt >= rayon::current_num_threads() {
                return out_u
                    .par_chunks_exact_mut(npix)
                    .zip(out_v.par_chunks_exact_mut(npix))
                    .enumerate()
                    .try_for_each_init(
                        HpFtinvRingScratch::default,
                        |scratch, (f, (u_field, v_field))| {
                            for jgl in 0..nrings {
                                let row_start = self.core.ring_offsets[jgl];
                                let (nlon, scale) =
                                    self.ftinv_ring_to_f64(fourier_by_m, f, true, jgl, scratch)?;
                                Self::write_ring_out(
                                    &mut u_field[row_start..row_start + nlon],
                                    &scratch.ring_f64[..nlon],
                                    true,
                                    scale,
                                );
                                let (_, scale_v) = self.ftinv_ring_to_f64(
                                    fourier_by_m,
                                    cnt + f,
                                    true,
                                    jgl,
                                    scratch,
                                )?;
                                Self::write_ring_out(
                                    &mut v_field[row_start..row_start + nlon],
                                    &scratch.ring_f64[..nlon],
                                    true,
                                    scale_v,
                                );
                            }
                            Ok(())
                        },
                    );
            }

            let mut rings = Vec::with_capacity(cnt * nrings);
            for (f, (u_buf, v_buf)) in out_u
                .chunks_exact_mut(npix)
                .zip(out_v.chunks_exact_mut(npix))
                .enumerate()
            {
                let mut rest_u = u_buf;
                let mut rest_v = v_buf;
                for jgl in 0..nrings {
                    let nh_idx = if jgl > self.n_pairs {
                        nrings - 1 - jgl
                    } else {
                        jgl
                    };
                    let nlon = self.core.nlon_nh[nh_idx];
                    let (hu, tu) = rest_u.split_at_mut(nlon);
                    let (hv, tv) = rest_v.split_at_mut(nlon);
                    rings.push((f, jgl, hu, hv));
                    rest_u = tu;
                    rest_v = tv;
                }
            }
            return rings.into_par_iter().try_for_each_init(
                HpFtinvRingScratch::default,
                |scratch, (f, jgl, u_ring, v_ring)| {
                    let (nlon, scale) =
                        self.ftinv_ring_to_f64(fourier_by_m, f, true, jgl, scratch)?;
                    Self::write_ring_out(u_ring, &scratch.ring_f64[..nlon], true, scale);
                    let (_, scale_v) =
                        self.ftinv_ring_to_f64(fourier_by_m, cnt + f, true, jgl, scratch)?;
                    Self::write_ring_out(v_ring, &scratch.ring_f64[..nlon], true, scale_v);
                    Ok(())
                },
            );
        }

        // Nested output: parallel across all `2 * cnt` fields (even for `cnt == 1`, U and V run
        // concurrently with zero temporary Ring cube copy!).
        let r2n = r2n_opt.unwrap();
        let scatter_field =
            |scratch: &mut HpFtinvRingScratch, src_f: usize, field_out: &mut [T]| -> Result<()> {
                for jgl in 0..nrings {
                    let (nlon, scale) =
                        self.ftinv_ring_to_f64(fourier_by_m, src_f, true, jgl, scratch)?;
                    let row_start = self.core.ring_offsets[jgl];
                    Self::scatter_ring_nested(
                        field_out,
                        &r2n[row_start..row_start + nlon],
                        &scratch.ring_f64[..nlon],
                        true,
                        scale,
                    );
                }
                Ok(())
            };

        if use_par {
            let mut targets: Vec<(usize, &mut [T])> = Vec::with_capacity(nfld_uv);
            for (f, u_field) in out_u.chunks_exact_mut(npix).enumerate() {
                targets.push((f, u_field));
            }
            for (f, v_field) in out_v.chunks_exact_mut(npix).enumerate() {
                targets.push((cnt + f, v_field));
            }
            targets.into_par_iter().try_for_each_init(
                HpFtinvRingScratch::default,
                |scratch, (src_f, field_out)| scatter_field(scratch, src_f, field_out),
            )
        } else {
            let mut scratch = HpFtinvRingScratch::default();
            for (f, (u_field, v_field)) in out_u
                .chunks_exact_mut(npix)
                .zip(out_v.chunks_exact_mut(npix))
                .enumerate()
            {
                scatter_field(&mut scratch, f, u_field)?;
                scatter_field(&mut scratch, cnt + f, v_field)?;
            }
            Ok(())
        }
    }

    /// Direct zonal FFT (`FTDIR`) for a chunk of `chunk_nfld` HEALPix fields, returning per-ring
    /// normalized Fourier bins in **bin-major layout** `[jgl][bin * chunk_nfld + f]` so `LEDIR`
    /// reads across fields at stride 1 (eliminating cross-bin cache thrashing on multi-level fits).
    fn ftdir_ring_bins_chunk<T: FullposFloat>(
        &self,
        values: &[T],
        chunk_nfld: usize,
    ) -> Result<Vec<Vec<Complex64>>> {
        let npix = self.spec.npoints;
        let nrings = self.spec.nrings;
        let r2n = self.ring_to_nest_lut();
        let use_par = should_parallelize(chunk_nfld.saturating_mul(npix));

        let transform_ring = |scratch: &mut HpFtdirRingScratch,
                              jgl: usize|
         -> Result<Vec<Complex64>> {
            let nh_idx = if jgl > self.n_pairs {
                nrings - 1 - jgl
            } else {
                jgl
            };
            let nlon = self.core.nlon_nh[nh_idx];
            let half_nlon = nlon / 2;
            let spec_len = half_nlon + 1;
            let row_start = self.core.ring_offsets[jgl];
            let plan = &self.core.r2c_by_nh[nh_idx];
            let scratch_len = plan.get_scratch_len();
            let inv_nlon = 1.0_f64 / (nlon as f64);

            if scratch.ring_f64.len() < nlon {
                scratch.ring_f64.resize(nlon, 0.0_f64);
            }
            if scratch.spec_scratch.len() < spec_len {
                scratch
                    .spec_scratch
                    .resize(spec_len, Complex64::new(0.0_f64, 0.0_f64));
            }
            if scratch.fft_scratch.len() < scratch_len {
                scratch
                    .fft_scratch
                    .resize(scratch_len, Complex64::new(0.0_f64, 0.0_f64));
            }

            // Bin-major layout `[bin * chunk_nfld + f]` for stride-1 LEDIR reads.
            let mut out_bins = vec![Complex64::new(0.0_f64, 0.0_f64); spec_len * chunk_nfld];
            for f in 0..chunk_nfld {
                let field_base = f * npix;
                let ring_slice = &mut scratch.ring_f64[..nlon];
                if let Some(lut) = r2n {
                    let lut_row = &lut[row_start..row_start + nlon];
                    for (dst, &nest_idx) in ring_slice.iter_mut().zip(lut_row) {
                        *dst = values[field_base + nest_idx as usize].to_f64();
                    }
                } else {
                    let src_row = &values[field_base + row_start..field_base + row_start + nlon];
                    for (dst, &src) in ring_slice.iter_mut().zip(src_row) {
                        *dst = src.to_f64();
                    }
                }
                let spec_slice = &mut scratch.spec_scratch[..spec_len];
                plan.process_with_scratch(
                    ring_slice,
                    spec_slice,
                    &mut scratch.fft_scratch[..scratch_len],
                )
                .map_err(|e| {
                    FullposError::NumericalError(format!("HEALPix FTDIR realfft error: {e}"))
                })?;

                out_bins[f] = Complex64::new(spec_slice[0].re * inv_nlon, 0.0_f64);
                for bin in 1..half_nlon {
                    let s = spec_slice[bin];
                    out_bins[bin * chunk_nfld + f] =
                        Complex64::new(s.re * inv_nlon, s.im * inv_nlon);
                }
                out_bins[half_nlon * chunk_nfld + f] =
                    Complex64::new(spec_slice[half_nlon].re * inv_nlon, 0.0_f64);
            }
            Ok(out_bins)
        };

        if use_par {
            (0..nrings)
                .into_par_iter()
                .map_init(HpFtdirRingScratch::default, transform_ring)
                .collect()
        } else {
            let mut scratch = HpFtdirRingScratch::default();
            (0..nrings)
                .map(|jgl| transform_ring(&mut scratch, jgl))
                .collect()
        }
    }

    /// Direct scalar Legendre transform (`LEDIR`) from per-ring normalized bin-major FFT bins
    /// into `out_spec` `(chunk_nfld, nspec2)`, either replacing (`accumulate == false`) or adding
    /// (`accumulate == true`, for Richardson refinement) in `f64`.
    fn ledir_scalar_chunk_f64(
        &self,
        ring_bins: &[Vec<Complex64>],
        chunk_nfld: usize,
        out_spec: &mut [f64],
        accumulate: bool,
    ) {
        let trunc = self.trunc;
        let nrings = self.spec.nrings;
        let nspec2 = self.nspec2;
        let use_par =
            should_parallelize(chunk_nfld.saturating_mul(nspec2).saturating_mul(self.ndgnh));

        let compute_m = |s: &mut HpLedirScalarScratch, m: usize| -> Vec<f64> {
            let n_deg = trunc + 1 - m;
            let mut spec_m = vec![0.0_f64; chunk_nfld * 2 * n_deg];
            let isl = self.lat_starts[m];
            let idglu = self.ndglu[m];
            let n_pairs_m = idglu - 1;
            let n_sym = self.n_sym_scalar(m);
            let n_asym = self.n_asym_scalar(m);
            let has_asym = n_asym > 0 && n_pairs_m > 0;
            let kifc = if m == 0 { chunk_nfld } else { 2 * chunk_nfld };

            // Exact modulo-nlon bin + pre-scaled conjugate inverse twiddle `w * exp(-i m lon0)`.
            // Reads `fn_row`/`fs_row` at stride 1 across `f` and writes column `j` at stride 1.
            {
                let mut b_sym_t = s.b_sym.as_mut_sub(kifc, idglu);
                let mut b_asym_t = if has_asym {
                    Some(s.b_asym.as_mut_sub(kifc, n_pairs_m))
                } else {
                    None
                };

                // Strict NH/SH mirror pairs (`0..n_pairs_m`)
                for j in 0..n_pairs_m {
                    let jgl_n = isl + j;
                    let jgl_s = nrings - 1 - jgl_n;
                    let w = self.core.ring_weights_nh[jgl_n];
                    let nlon = self.core.nlon_nh[jgl_n];
                    let half_nlon = nlon / 2;
                    let (bin, conj_bin) = if m <= half_nlon {
                        (m, false)
                    } else {
                        let r = m % nlon;
                        if r <= half_nlon {
                            (r, false)
                        } else {
                            (nlon - r, true)
                        }
                    };
                    let bin_off = bin * chunk_nfld;
                    let fn_row = &ring_bins[jgl_n][bin_off..bin_off + chunk_nfld];
                    let fs_row = &ring_bins[jgl_s][bin_off..bin_off + chunk_nfld];

                    if m == 0 {
                        if let Some(ba) = b_asym_t.as_mut() {
                            for f in 0..chunk_nfld {
                                let fn_r = fn_row[f].re;
                                let fs_r = fs_row[f].re;
                                b_sym_t[(f, j)] = (fn_r + fs_r) * w;
                                ba[(f, j)] = (fn_r - fs_r) * w;
                            }
                        } else {
                            for f in 0..chunk_nfld {
                                b_sym_t[(f, j)] = (fn_row[f].re + fs_row[f].re) * w;
                            }
                        }
                    } else {
                        let tw_inv = self.twiddle_fwd(jgl_n, m).conj();
                        let wtr = tw_inv.re * w;
                        let wti = tw_inv.im * w;
                        let sgn_im = if conj_bin { -1.0_f64 } else { 1.0_f64 };
                        if let Some(ba) = b_asym_t.as_mut() {
                            for f in 0..chunk_nfld {
                                let cn = fn_row[f];
                                let cs = fs_row[f];
                                let sum_r = cn.re + cs.re;
                                let sum_i = (cn.im + cs.im) * sgn_im;
                                let diff_r = cn.re - cs.re;
                                let diff_i = (cn.im - cs.im) * sgn_im;
                                b_sym_t[(2 * f, j)] = sum_r * wtr - sum_i * wti;
                                b_sym_t[(2 * f + 1, j)] = sum_r * wti + sum_i * wtr;
                                ba[(2 * f, j)] = diff_r * wtr - diff_i * wti;
                                ba[(2 * f + 1, j)] = diff_r * wti + diff_i * wtr;
                            }
                        } else {
                            for f in 0..chunk_nfld {
                                let cn = fn_row[f];
                                let cs = fs_row[f];
                                let sum_r = cn.re + cs.re;
                                let sum_i = (cn.im + cs.im) * sgn_im;
                                b_sym_t[(2 * f, j)] = sum_r * wtr - sum_i * wti;
                                b_sym_t[(2 * f + 1, j)] = sum_r * wti + sum_i * wtr;
                            }
                        }
                    }
                }

                // Single equatorial ring (`j_local = n_pairs_m`, weighted ONCE, sym only!)
                let jgl_eq = self.n_pairs;
                let w_eq = self.core.ring_weights_nh[jgl_eq];
                let nlon_eq = self.core.nlon_nh[jgl_eq];
                let half_nlon_eq = nlon_eq / 2;
                let (bin_eq, conj_eq) = if m <= half_nlon_eq {
                    (m, false)
                } else {
                    let r_eq = m % nlon_eq;
                    if r_eq <= half_nlon_eq {
                        (r_eq, false)
                    } else {
                        (nlon_eq - r_eq, true)
                    }
                };
                let eq_off = bin_eq * chunk_nfld;
                let feq_row = &ring_bins[jgl_eq][eq_off..eq_off + chunk_nfld];
                if m == 0 {
                    for f in 0..chunk_nfld {
                        b_sym_t[(f, n_pairs_m)] = feq_row[f].re * w_eq;
                    }
                } else {
                    let tw_inv_eq = self.twiddle_fwd(jgl_eq, m).conj();
                    let wtr = tw_inv_eq.re * w_eq;
                    let wti = tw_inv_eq.im * w_eq;
                    let sgn_im = if conj_eq { -1.0_f64 } else { 1.0_f64 };
                    for f in 0..chunk_nfld {
                        let ceq = feq_row[f];
                        let ci = ceq.im * sgn_im;
                        b_sym_t[(2 * f, n_pairs_m)] = ceq.re * wtr - ci * wti;
                        b_sym_t[(2 * f + 1, n_pairs_m)] = ceq.re * wti + ci * wtr;
                    }
                }
            }

            let p_sym = self.core.sym_blocks[m].as_ref().subcols(0, n_sym);
            matmul(
                s.c_sym.as_mut_sub(n_sym, kifc),
                Accum::Replace,
                p_sym.transpose(),
                s.b_sym.as_ref_sub(kifc, idglu).transpose(),
                1.0_f64,
                Par::Seq,
            );

            if has_asym {
                let p_asym = self.core.asym_blocks[m]
                    .as_ref()
                    .submatrix(0, 0, n_pairs_m, n_asym);
                matmul(
                    s.c_asym.as_mut_sub(n_asym, kifc),
                    Accum::Replace,
                    p_asym.transpose(),
                    s.b_asym.as_ref_sub(kifc, n_pairs_m).transpose(),
                    1.0_f64,
                    Par::Seq,
                );
            }

            let c_sym = s.c_sym.as_ref_sub(n_sym, kifc);
            let c_asym = if has_asym {
                Some(s.c_asym.as_ref_sub(n_asym, kifc))
            } else {
                None
            };
            for f in 0..chunk_nfld {
                let f_off = f * 2 * n_deg;
                if m == 0 {
                    for k in 0..n_sym {
                        spec_m[f_off + 4 * k] = c_sym[(k, f)];
                    }
                    if let Some(ca) = c_asym {
                        for k in 0..n_asym {
                            spec_m[f_off + 2 * (2 * k + 1)] = ca[(k, f)];
                        }
                    }
                } else {
                    for k in 0..n_sym {
                        spec_m[f_off + 4 * k] = c_sym[(k, 2 * f)];
                        spec_m[f_off + 4 * k + 1] = c_sym[(k, 2 * f + 1)];
                    }
                    if let Some(ca) = c_asym {
                        for k in 0..n_asym {
                            spec_m[f_off + 2 * (2 * k + 1)] = ca[(k, 2 * f)];
                            spec_m[f_off + 2 * (2 * k + 1) + 1] = ca[(k, 2 * f + 1)];
                        }
                    }
                }
            }
            spec_m
        };

        let per_m: Vec<Vec<f64>> =
            map_wavenumbers_balanced::<HpLedirScalarScratch, _, _>(trunc, use_par, compute_m);

        let scatter_field = |(f, out_field): (usize, &mut [f64])| {
            for m in 0..=trunc {
                let n_deg = trunc + 1 - m;
                let dst_off = self.m_offsets[m];
                let src_off = f * 2 * n_deg;
                let src_slice = &per_m[m][src_off..src_off + 2 * n_deg];
                let dst_slice = &mut out_field[dst_off..dst_off + 2 * n_deg];
                if accumulate {
                    for (d, &s) in dst_slice.iter_mut().zip(src_slice) {
                        *d += s;
                    }
                } else {
                    dst_slice.copy_from_slice(src_slice);
                }
            }
        };

        if use_par && chunk_nfld > 1 {
            out_spec
                .par_chunks_exact_mut(nspec2)
                .enumerate()
                .for_each(scatter_field);
        } else {
            out_spec
                .chunks_exact_mut(nspec2)
                .enumerate()
                .for_each(scatter_field);
        }
    }

    /// Synthesize scalar ECTRANS spectral coefficients `(nfld, nspec2)` onto this HEALPix grid
    /// `(nfld, npix)` (`npix = 12 * nside^2`), writing directly into `out`.
    ///
    /// Executes bounded-chunk `LEINV -> FTINV` with exact modulo-`nlon` phase-shifted aliasing
    /// folding on narrow polar rings (`m >= nlon / 2`) and fuses `Nested` permutation directly
    /// on writeback.
    pub fn synthesis_into<T: FullposFloat>(
        &self,
        coefficients: &[T],
        nfld: usize,
        out: &mut [T],
    ) -> Result<()> {
        let npix = self.spec.npoints;
        let nspec2 = self.nspec2;
        if coefficients.len() != nfld * nspec2 {
            return Err(FullposError::dim_mismatch(
                format!("{} spectral values ({nfld} x {nspec2})", nfld * nspec2),
                format!("{} spectral values", coefficients.len()),
            ));
        }
        if out.len() != nfld * npix {
            return Err(FullposError::dim_mismatch(
                format!("{} HEALPix values ({nfld} x {npix})", nfld * npix),
                format!("{} values", out.len()),
            ));
        }
        if nfld == 0 {
            return Ok(());
        }

        let chunk = self.choose_field_chunk(nfld, 1);
        let mut f0 = 0_usize;
        while f0 < nfld {
            let f1 = (f0 + chunk).min(nfld);
            let cnt = f1 - f0;
            let fourier_by_m =
                self.leinv_scalar_chunk(&coefficients[f0 * nspec2..f1 * nspec2], cnt);
            self.ftinv_from_m_chunk(
                &fourier_by_m,
                0,
                cnt,
                false,
                false,
                &mut out[f0 * npix..f1 * npix],
            )?;
            f0 = f1;
        }
        Ok(())
    }

    /// Allocating wrapper around [`Self::synthesis_into`] returning `(nfld, npix)`.
    pub fn synthesis<T: FullposFloat>(&self, coefficients: &[T], nfld: usize) -> Result<Vec<T>> {
        let mut out = vec![T::ZERO; nfld * self.spec.npoints];
        self.synthesis_into(coefficients, nfld, &mut out)?;
        Ok(out)
    }

    /// Synthesize horizontal wind `(u, v)` stacked `(2 * nvordiv, npix)` on this HEALPix grid
    /// from spectral `(vorticity, divergence)` `(nvordiv, nspec2)` (`VDTUV -> LEINV -> FTINV`).
    ///
    /// First `nvordiv * npix` elements hold zonal wind `u` (positive east) and the second
    /// hold meridional wind `v` (positive north).
    pub fn vordiv_synthesis_into<T: FullposFloat>(
        &self,
        vorticity: &[T],
        divergence: &[T],
        nvordiv: usize,
        out_uv: &mut [T],
    ) -> Result<()> {
        let npix = self.spec.npoints;
        let nspec2 = self.nspec2;
        let trunc = self.trunc;

        if vorticity.len() != nvordiv * nspec2 || divergence.len() != nvordiv * nspec2 {
            return Err(FullposError::dim_mismatch(
                format!(
                    "{} spectral values per vorticity/divergence",
                    nvordiv * nspec2
                ),
                format!("vor={}, div={}", vorticity.len(), divergence.len()),
            ));
        }
        if out_uv.len() != 2 * nvordiv * npix {
            return Err(FullposError::dim_mismatch(
                format!(
                    "{} output wind values (2 x {nvordiv} x {npix})",
                    2 * nvordiv * npix
                ),
                format!("{} values", out_uv.len()),
            ));
        }
        if nvordiv == 0 {
            return Ok(());
        }

        let (out_u_all, out_v_all) = out_uv.split_at_mut(nvordiv * npix);
        let pair_chunk = self.choose_field_chunk(nvordiv, 2);

        let mut p0 = 0_usize;
        while p0 < nvordiv {
            let p1 = (p0 + pair_chunk).min(nvordiv);
            let cnt = p1 - p0;
            let nfld_uv = 2 * cnt;
            let use_par =
                should_parallelize(nfld_uv.saturating_mul(nspec2).saturating_mul(self.ndgnh));

            let compute_m = |s: &mut HpVordivSynthScratch, m: usize| -> Vec<Complex64> {
                let idglu = self.ndglu[m];
                let n_pairs_m = idglu - 1;
                let slot_stride = 2 * idglu - 1;
                let n_sym = self.n_sym_ext(m);
                let n_asym = self.n_asym_ext(m);
                let kifc = if m == 0 { nfld_uv } else { 2 * nfld_uv };
                let m_off = self.m_offsets[m];
                let in_len = 2 * (trunc + 1 - m);
                let ext_len = 2 * (trunc + 2 - m);

                if s.vor_m.len() < in_len {
                    s.vor_m.resize(in_len, 0.0_f64);
                }
                if s.div_m.len() < in_len {
                    s.div_m.resize(in_len, 0.0_f64);
                }
                if s.u_m.len() < ext_len {
                    s.u_m.resize(ext_len, 0.0_f64);
                }
                if s.v_m.len() < ext_len {
                    s.v_m.resize(ext_len, 0.0_f64);
                }

                let reps_off = self.core.repsnm_offsets[m];
                let reps_slice = &self.core.repsnm[reps_off..reps_off + (trunc + 3 - m)];
                {
                    let mut b_sym = s.b_sym.as_mut_sub(n_sym, kifc);
                    let mut b_asym = s.b_asym.as_mut_sub(n_asym, kifc);
                    let vor_m = &mut s.vor_m[..in_len];
                    let div_m = &mut s.div_m[..in_len];
                    let u_m = &mut s.u_m[..ext_len];
                    let v_m = &mut s.v_m[..ext_len];

                    for local_p in 0..cnt {
                        let f_in = (p0 + local_p) * nspec2 + m_off;
                        for i in 0..in_len {
                            vor_m[i] = vorticity[f_in + i].to_f64();
                            div_m[i] = divergence[f_in + i].to_f64();
                        }
                        vdtuv_m_tables(
                            trunc,
                            &self.core.rlapin,
                            reps_slice,
                            m,
                            vor_m,
                            div_m,
                            u_m,
                            v_m,
                            trunc + 1,
                        );

                        let fu = local_p;
                        let fv = cnt + local_p;
                        if m == 0 {
                            for k in 0..n_sym {
                                b_sym[(k, fu)] = u_m[4 * k];
                                b_sym[(k, fv)] = v_m[4 * k];
                            }
                            for k in 0..n_asym {
                                b_asym[(k, fu)] = u_m[2 * (2 * k + 1)];
                                b_asym[(k, fv)] = v_m[2 * (2 * k + 1)];
                            }
                        } else {
                            for k in 0..n_sym {
                                b_sym[(k, 2 * fu)] = u_m[4 * k];
                                b_sym[(k, 2 * fu + 1)] = u_m[4 * k + 1];
                                b_sym[(k, 2 * fv)] = v_m[4 * k];
                                b_sym[(k, 2 * fv + 1)] = v_m[4 * k + 1];
                            }
                            for k in 0..n_asym {
                                b_asym[(k, 2 * fu)] = u_m[2 * (2 * k + 1)];
                                b_asym[(k, 2 * fu + 1)] = u_m[2 * (2 * k + 1) + 1];
                                b_asym[(k, 2 * fv)] = v_m[2 * (2 * k + 1)];
                                b_asym[(k, 2 * fv + 1)] = v_m[2 * (2 * k + 1) + 1];
                            }
                        }
                    }
                }

                matmul(
                    s.c_sym.as_mut_sub(idglu, kifc),
                    Accum::Replace,
                    self.core.sym_blocks[m].as_ref(),
                    s.b_sym.as_ref_sub(n_sym, kifc),
                    1.0_f64,
                    Par::Seq,
                );
                if n_pairs_m > 0 {
                    let p_asym = self.core.asym_blocks[m].as_ref().subrows(0, n_pairs_m);
                    matmul(
                        s.c_asym.as_mut_sub(n_pairs_m, kifc),
                        Accum::Replace,
                        p_asym,
                        s.b_asym.as_ref_sub(n_asym, kifc),
                        1.0_f64,
                        Par::Seq,
                    );
                }

                let c_sym = s.c_sym.as_ref_sub(idglu, kifc);
                let c_asym = if n_pairs_m > 0 {
                    Some(s.c_asym.as_ref_sub(n_pairs_m, kifc))
                } else {
                    None
                };
                assemble_nh_sh_fourier_m(
                    m,
                    nfld_uv,
                    n_pairs_m,
                    idglu,
                    slot_stride,
                    true,
                    Some(c_sym),
                    c_asym,
                )
            };

            let fourier_by_m: Vec<Vec<Complex64>> =
                map_wavenumbers_balanced::<HpVordivSynthScratch, _, _>(trunc, use_par, compute_m);

            self.ftinv_uv_from_m_chunk(
                &fourier_by_m,
                cnt,
                &mut out_u_all[p0 * npix..p1 * npix],
                &mut out_v_all[p0 * npix..p1 * npix],
            )?;

            p0 = p1;
        }
        Ok(())
    }

    /// Allocating wrapper around [`Self::vordiv_synthesis_into`] returning `(2 * nvordiv, npix)`.
    pub fn vordiv_synthesis<T: FullposFloat>(
        &self,
        vorticity: &[T],
        divergence: &[T],
        nvordiv: usize,
    ) -> Result<Vec<T>> {
        let mut out = vec![T::ZERO; 2 * nvordiv * self.spec.npoints];
        self.vordiv_synthesis_into(vorticity, divergence, nvordiv, &mut out)?;
        Ok(out)
    }

    /// Direct spherical harmonic analysis (`H<N> -> SH(T_max)`) writing `(nfld, nspec2)` into
    /// `out_spec`.
    ///
    /// Applies equal-area IFS ring quadrature weights `w_ring = nlon / npix` (`sum == 1.0`,
    /// equatorial ring weighted once) plus `niter` (`0..=10`) chunk-local Richardson
    /// sweeps `a_{k+1} = a_k + LEDIR(orig_bins - fold_twiddle(LEINV(a_k)))` directly in
    /// Fourier space, eliminating redundant FFT passes while driving band-limited residuals
    /// below `1e-12`.
    pub fn fit_into<T: FullposFloat>(
        &self,
        values: &[T],
        nfld: usize,
        niter: usize,
        out_spec: &mut [T],
    ) -> Result<()> {
        if niter > MAX_HEALPIX_FIT_ITERATIONS {
            return Err(FullposError::InvalidArgument(format!(
                "HEALPix fit niter={niter} exceeds maximum {MAX_HEALPIX_FIT_ITERATIONS}"
            )));
        }
        let npix = self.spec.npoints;
        let nspec2 = self.nspec2;
        if values.len() != nfld * npix {
            return Err(FullposError::dim_mismatch(
                format!("{} HEALPix values ({nfld} x {npix})", nfld * npix),
                format!("{} values", values.len()),
            ));
        }
        if out_spec.len() != nfld * nspec2 {
            return Err(FullposError::dim_mismatch(
                format!("{} spectral values ({nfld} x {nspec2})", nfld * nspec2),
                format!("{} values", out_spec.len()),
            ));
        }
        if nfld == 0 {
            return Ok(());
        }

        let chunk = self.choose_field_chunk_for_fit(nfld, niter);
        let mut spec_chunk_f64 = vec![0.0_f64; chunk * nspec2];
        let nrings = self.spec.nrings;
        // Pre-allocate ONE reusable Fourier residual buffer when `niter > 1` (`niter == 1` mutates
        // `orig_bins` in-place; zero `residual_ring`, zero per-iteration FFTs, zero Nested re-gathers!).
        let mut res_bins: Vec<Vec<Complex64>> = if niter > 1 {
            (0..nrings)
                .map(|jgl| {
                    let nh_idx = if jgl > self.n_pairs {
                        nrings - 1 - jgl
                    } else {
                        jgl
                    };
                    let spec_len = self.core.nlon_nh[nh_idx] / 2 + 1;
                    vec![Complex64::new(0.0_f64, 0.0_f64); spec_len * chunk]
                })
                .collect()
        } else {
            Vec::new()
        };

        let mut f0 = 0_usize;
        while f0 < nfld {
            let f1 = (f0 + chunk).min(nfld);
            let cnt = f1 - f0;
            let in_chunk = &values[f0 * npix..f1 * npix];
            let spec_f64 = &mut spec_chunk_f64[..cnt * nspec2];

            // Pass 0: a_0 = LEDIR(FTDIR(f)); keep orig_bins in Fourier space for all sweeps.
            let mut orig_bins = self.ftdir_ring_bins_chunk(in_chunk, cnt)?;
            self.ledir_scalar_chunk_f64(&orig_bins, cnt, spec_f64, false);

            // Fourier-space Richardson iterative refinement:
            //   a_{k+1} = a_k + LEDIR(orig_bins - fold_twiddle(LEINV(a_k)))
            // Exact by linearity & invertibility of the 1D real DFT (`(1/nlon) * R2C(C2R(X)) == X`),
            // eliminating 100% of `2 * niter` Richardson FFT passes and `residual_ring`.
            if niter == 1 {
                let fourier_by_m = self.leinv_scalar_chunk(spec_f64, cnt);
                self.subtract_folded_in_place_chunk(&fourier_by_m, cnt, &mut orig_bins);
                drop(fourier_by_m);
                self.ledir_scalar_chunk_f64(&orig_bins, cnt, spec_f64, true);
            } else if niter > 1 {
                for _ in 0..niter {
                    let fourier_by_m = self.leinv_scalar_chunk(spec_f64, cnt);
                    self.compute_folded_residual_chunk(
                        &fourier_by_m,
                        cnt,
                        &orig_bins,
                        &mut res_bins,
                    );
                    drop(fourier_by_m);
                    self.ledir_scalar_chunk_f64(&res_bins, cnt, spec_f64, true);
                }
            }

            let dst_chunk = &mut out_spec[f0 * nspec2..f1 * nspec2];
            for (d, &s) in dst_chunk.iter_mut().zip(spec_f64.iter()) {
                *d = T::from_f64(s);
            }
            f0 = f1;
        }
        Ok(())
    }

    /// Allocating wrapper around [`Self::fit_into`] returning `(nfld, nspec2)`.
    pub fn fit<T: FullposFloat>(&self, values: &[T], nfld: usize, niter: usize) -> Result<Vec<T>> {
        let mut out = vec![T::ZERO; nfld * self.nspec2];
        self.fit_into(values, nfld, niter, &mut out)?;
        Ok(out)
    }
}

impl HealpixSpectralPlan {
    /// Estimate the heap and struct memory footprint of this HEALPix spectral plan in bytes.
    pub fn estimated_bytes(&self) -> usize {
        use crate::{mat_bytes, vec_bytes};
        let core = &self.core;
        let sym_bytes: usize = core
            .sym_blocks
            .iter()
            .chain(core.asym_blocks.iter())
            .map(mat_bytes)
            .sum();
        let twiddle_bytes: usize = core
            .twiddles_by_r
            .iter()
            .map(|v| vec_bytes(v))
            .sum::<usize>()
            + vec_bytes(&core.twiddles_by_r);
        let nest_bytes = core.ring_to_nest_u32.get().map_or(0, vec_bytes);
        let core_bytes = core::mem::size_of::<HealpixSpectralCore>()
            + vec_bytes(&core.m_offsets)
            + vec_bytes(&core.lat_starts)
            + vec_bytes(&core.ndglu)
            + vec_bytes(&core.max_m_by_nh)
            + vec_bytes(&core.sym_blocks)
            + vec_bytes(&core.asym_blocks)
            + sym_bytes
            + vec_bytes(&core.ring_weights_nh)
            + vec_bytes(&core.racthe_nh)
            + vec_bytes(&core.nlon_nh)
            + vec_bytes(&core.ring_offsets)
            + vec_bytes(&core.half_shifted_nh)
            + vec_bytes(&core.twiddle_idx_nh)
            + twiddle_bytes
            + vec_bytes(&core.r2c_by_nh)
            + vec_bytes(&core.c2r_by_nh)
            + vec_bytes(&core.rlapin)
            + vec_bytes(&core.repsnm)
            + vec_bytes(&core.repsnm_offsets)
            + nest_bytes;
        core::mem::size_of::<Self>()
            + vec_bytes(&self.m_offsets)
            + vec_bytes(&self.lat_starts)
            + vec_bytes(&self.ndglu)
            + core_bytes
    }
}

/// Bounded thread-safe LRU cache of [`HealpixSpectralPlan`] instances.
#[derive(Debug)]
pub struct HealpixSpectralPlanCache {
    cache: crate::ByteLruCache<HealpixSpectralPlanKey, HealpixSpectralPlan>,
}

impl Default for HealpixSpectralPlanCache {
    fn default() -> Self {
        Self::new_with_limits(
            fullpos_core::runtime_config::healpix_spectral_cache_size(),
            fullpos_core::runtime_config::spectral_cache_max_bytes(),
        )
    }
}

impl HealpixSpectralPlanCache {
    /// Create an empty cache with default capacity and byte budget from runtime configuration.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create an empty cache bounded to at most `max_entries` plans (minimum 1).
    pub fn with_capacity(max_entries: usize) -> Self {
        Self::new_with_limits(
            max_entries,
            fullpos_core::runtime_config::spectral_cache_max_bytes(),
        )
    }

    /// Create an empty cache bounded by both `max_entries` and `max_bytes`.
    pub fn new_with_limits(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            cache: crate::ByteLruCache::new(max_entries, max_bytes),
        }
    }

    /// Update the maximum number of cached plans, evicting oldest entries immediately.
    pub fn set_max_entries(&self, max_entries: usize) {
        self.cache.set_max_entries(max_entries);
    }

    /// Update the byte budget for cached plans, evicting oldest entries while `len > 1 && total_bytes > max_bytes`.
    pub fn set_max_bytes(&self, max_bytes: usize) {
        self.cache.set_max_bytes(max_bytes);
    }

    /// Update both entry and byte limits atomically.
    pub fn set_limits(&self, max_entries: usize, max_bytes: usize) {
        self.cache.set_limits(max_entries, max_bytes);
    }

    /// Return the current number of cached plans.
    pub fn len(&self) -> usize {
        self.cache.len()
    }

    /// Return the estimated total bytes currently retained in this cache.
    pub fn total_bytes(&self) -> usize {
        self.cache.total_bytes()
    }

    /// Return `true` when the cache contains no plans.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Retrieve a cached [`HealpixSpectralPlan`] or build and insert a new one, automatically
    /// sharing the order-independent `HealpixSpectralCore` (Legendre/FFT/twiddles) across
    /// `Ring` and `Nested` entries for the same `(nside, trunc)`.
    pub fn get_or_build(
        &self,
        spec: HealpixGridSpec,
        trunc: usize,
    ) -> Result<Arc<HealpixSpectralPlan>> {
        let key = HealpixSpectralPlanKey {
            nside: spec.nside,
            order: spec.order,
            trunc,
        };
        if let Some(plan) = self.cache.get_by(|k| *k == key) {
            return Ok(plan);
        }
        let shared_core = self
            .cache
            .find_value(|k| k.nside == spec.nside && k.trunc == trunc)
            .map(|peer| Arc::clone(&peer.core));
        let plan = Arc::new(HealpixSpectralPlan::build_with_core(
            spec,
            trunc,
            shared_core,
        )?);
        let bytes = plan.estimated_bytes();
        Ok(self.cache.insert_or_get(key, plan, bytes, |a, b| a == b))
    }

    /// Remove all cached HEALPix spectral plans immediately.
    pub fn clear(&self) {
        self.cache.clear();
    }
}

static GLOBAL_HEALPIX_CACHE: OnceLock<HealpixSpectralPlanCache> = OnceLock::new();

/// Access the process-wide [`HealpixSpectralPlanCache`].
pub fn global_healpix_spectral_cache() -> &'static HealpixSpectralPlanCache {
    GLOBAL_HEALPIX_CACHE.get_or_init(HealpixSpectralPlanCache::new)
}

#[inline]
pub(crate) fn try_global_healpix_spectral_cache() -> Option<&'static HealpixSpectralPlanCache> {
    GLOBAL_HEALPIX_CACHE.get()
}

/// Synthesize scalar coefficients via [`global_healpix_spectral_cache`] and
/// [`HealpixSpectralPlan::synthesis_into`].
pub fn healpix_synthesis_into<T: FullposFloat>(
    coefficients: &[T],
    nfld: usize,
    spec: HealpixGridSpec,
    trunc: usize,
    out: &mut [T],
) -> Result<()> {
    let plan = global_healpix_spectral_cache().get_or_build(spec, trunc)?;
    plan.synthesis_into(coefficients, nfld, out)
}

/// Allocating wrapper around [`healpix_synthesis_into`].
pub fn healpix_synthesis<T: FullposFloat>(
    coefficients: &[T],
    nfld: usize,
    spec: HealpixGridSpec,
    trunc: usize,
) -> Result<Vec<T>> {
    let plan = global_healpix_spectral_cache().get_or_build(spec, trunc)?;
    plan.synthesis(coefficients, nfld)
}

/// Synthesize stacked `(u, v)` winds via [`global_healpix_spectral_cache`] and
/// [`HealpixSpectralPlan::vordiv_synthesis_into`].
pub fn healpix_vordiv_synthesis_into<T: FullposFloat>(
    vorticity: &[T],
    divergence: &[T],
    nvordiv: usize,
    spec: HealpixGridSpec,
    trunc: usize,
    out_uv: &mut [T],
) -> Result<()> {
    let plan = global_healpix_spectral_cache().get_or_build(spec, trunc)?;
    plan.vordiv_synthesis_into(vorticity, divergence, nvordiv, out_uv)
}

/// Allocating wrapper around [`healpix_vordiv_synthesis_into`].
pub fn healpix_vordiv_synthesis<T: FullposFloat>(
    vorticity: &[T],
    divergence: &[T],
    nvordiv: usize,
    spec: HealpixGridSpec,
    trunc: usize,
) -> Result<Vec<T>> {
    let plan = global_healpix_spectral_cache().get_or_build(spec, trunc)?;
    plan.vordiv_synthesis(vorticity, divergence, nvordiv)
}

/// Analyze HEALPix scalar fields via [`global_healpix_spectral_cache`] and
/// [`HealpixSpectralPlan::fit_into`] (`niter` defaults to [`DEFAULT_HEALPIX_FIT_ITERATIONS`]).
pub fn healpix_fit_into<T: FullposFloat>(
    values: &[T],
    nfld: usize,
    spec: HealpixGridSpec,
    trunc: usize,
    niter: Option<usize>,
    out: &mut [T],
) -> Result<()> {
    let plan = global_healpix_spectral_cache().get_or_build(spec, trunc)?;
    plan.fit_into(
        values,
        nfld,
        niter.unwrap_or(DEFAULT_HEALPIX_FIT_ITERATIONS),
        out,
    )
}

/// Allocating wrapper around [`healpix_fit_into`].
pub fn healpix_fit<T: FullposFloat>(
    values: &[T],
    nfld: usize,
    spec: HealpixGridSpec,
    trunc: usize,
    niter: Option<usize>,
) -> Result<Vec<T>> {
    let plan = global_healpix_spectral_cache().get_or_build(spec, trunc)?;
    plan.fit(
        values,
        nfld,
        niter.unwrap_or(DEFAULT_HEALPIX_FIT_ITERATIONS),
    )
}

#[cfg(test)]
mod tests {
    use fullpos_core::healpix_reorder_batch;

    use super::*;
    use crate::legendre::supol;

    fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max)
    }

    fn synthetic_sh_spectrum(trunc: usize, seed: u64) -> Vec<f64> {
        let nspec2 = nspec2_for_truncation(trunc).unwrap();
        let mut coeffs = vec![0.0_f64; nspec2];
        let mut state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut next_val = || -> f64 {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((state >> 11) as f64) / ((1_u64 << 53) as f64);
            2.0 * u - 1.0
        };
        let mut pos = 0_usize;
        for m in 0..=trunc {
            for n in m..=trunc {
                let decay = 1.0 / (1.0 + (n as f64));
                coeffs[pos] = next_val() * decay;
                coeffs[pos + 1] = if m == 0 { 0.0 } else { next_val() * decay };
                pos += 2;
            }
        }
        coeffs
    }

    /// Direct point-by-point spherical harmonic evaluation at arbitrary `(lat_rad, lon_rad)`
    /// using `supol` (independent ground-truth oracle for verifying HEALPix synthesis & aliasing).
    fn direct_sh_eval(coeffs: &[f64], trunc: usize, lat_rad: f64, lon_rad: f64) -> f64 {
        let mu = lat_rad.sin();
        let sin_t = lat_rad.cos().max(0.0);
        let p = supol(trunc, mu, sin_t).unwrap();
        let mut sum = 0.0_f64;
        let mut p_idx = 0_usize;
        let mut c_idx = 0_usize;
        for m in 0..=trunc {
            let mut fm_r = 0.0_f64;
            let mut fm_i = 0.0_f64;
            for _n in m..=trunc {
                let pnm = p[p_idx];
                fm_r += coeffs[c_idx] * pnm;
                fm_i += coeffs[c_idx + 1] * pnm;
                p_idx += 1;
                c_idx += 2;
            }
            if m == 0 {
                sum += fm_r;
            } else {
                let (s, c) = ((m as f64) * lon_rad).sin_cos();
                // Re[(fm_r + i fm_i) * (c + i s)] * 2
                sum += 2.0 * (fm_r * c - fm_i * s);
            }
        }
        sum
    }

    #[test]
    fn healpix_synthesis_matches_direct_sh_eval_including_polar_aliasing() {
        // Test H16 with T = 32 (exceeds polar ring nlon = 4, 8, 12, ... -> exercises aliasing fold!).
        let spec_ring = HealpixGridSpec::new(16, HealpixOrder::Ring).unwrap();
        let spec_nest = HealpixGridSpec::new(16, HealpixOrder::Nested).unwrap();
        let trunc = 32_usize;
        let coeffs = synthetic_sh_spectrum(trunc, 42);

        let gp_ring = healpix_synthesis(&coeffs, 1, spec_ring, trunc).unwrap();
        let gp_nest = healpix_synthesis(&coeffs, 1, spec_nest, trunc).unwrap();

        // Direct SH evaluation at EVERY single pixel (including the 4 polar pixels on ring 0!)
        let mut max_err = 0.0_f64;
        for (rpix, &val) in gp_ring.iter().enumerate() {
            let (_, _, lat, lon) = spec_ring.ring_pix_coords(rpix);
            let expected = direct_sh_eval(&coeffs, trunc, lat, lon);
            max_err = max_err.max((val - expected).abs());
        }
        assert!(
            max_err < 1e-13,
            "H16 T32 synthesis vs direct supol SH eval max_err={max_err:e}"
        );

        // Ring vs Nested bit-exact equivalence after reorder
        let reordered =
            healpix_reorder_batch(&gp_ring, 1, spec_ring, HealpixOrder::Nested).unwrap();
        assert_eq!(
            gp_nest, reordered,
            "Ring vs Nested synthesis must be bit-exact"
        );
    }

    #[test]
    fn healpix_fit_richardson_convergence_and_ring_nested_equivalence() {
        // Band-limited SH -> H32 -> SH at T = 32 (<= 2*nside = 64) and T = 64 (= 2*nside)
        let spec_ring = HealpixGridSpec::new(32, HealpixOrder::Ring).unwrap();
        let spec_nest = HealpixGridSpec::new(32, HealpixOrder::Nested).unwrap();

        // Multi-field batch (3 fields) at T = 32: niter=3 drives round-trip < 1e-12
        let trunc = 32_usize;
        let nfld = 3_usize;
        let mut coeffs_in = Vec::new();
        for f in 0..nfld {
            coeffs_in.extend_from_slice(&synthetic_sh_spectrum(trunc, 100 + f as u64));
        }

        let gp_ring = healpix_synthesis(&coeffs_in, nfld, spec_ring, trunc).unwrap();
        let gp_nest = healpix_synthesis(&coeffs_in, nfld, spec_nest, trunc).unwrap();
        let reordered_ring =
            healpix_reorder_batch(&gp_ring, nfld, spec_ring, HealpixOrder::Nested).unwrap();
        assert_eq!(
            gp_nest, reordered_ring,
            "batched Ring vs Nested must be bit-exact"
        );

        let fit0 = healpix_fit(&gp_ring, nfld, spec_ring, trunc, Some(0)).unwrap();
        let fit1 = healpix_fit(&gp_ring, nfld, spec_ring, trunc, Some(1)).unwrap();
        let fit1_nest = healpix_fit(&gp_nest, nfld, spec_nest, trunc, Some(1)).unwrap();
        let fit3 = healpix_fit(&gp_ring, nfld, spec_ring, trunc, Some(3)).unwrap();
        let fit6 = healpix_fit(&gp_ring, nfld, spec_ring, trunc, Some(6)).unwrap();
        let fit3_nest = healpix_fit(&gp_nest, nfld, spec_nest, trunc, Some(3)).unwrap();

        let err0 = max_abs_diff(&coeffs_in, &fit0);
        let err1 = max_abs_diff(&coeffs_in, &fit1);
        let err3 = max_abs_diff(&coeffs_in, &fit3);
        let err6 = max_abs_diff(&coeffs_in, &fit6);
        assert!(
            err1 < err0 * 0.1 && err3 < err0 * 1e-4 && err3 < 1e-7 && err6 < 1e-12,
            "H32 T32 Fourier-space Richardson failed: err0={err0:e}, err1={err1:e}, err3={err3:e}, err6={err6:e}"
        );
        assert_eq!(
            fit1, fit1_nest,
            "Ring vs Nested fit (niter=1) must be bit-exact"
        );
        assert_eq!(
            fit3, fit3_nest,
            "Ring vs Nested fit (niter=3) must be bit-exact"
        );

        // Higher truncation T = 2*nside = 64 on H32: Fourier-space Richardson drives error < 1e-12
        let trunc_hi = 64_usize;
        let coeffs_hi = synthetic_sh_spectrum(trunc_hi, 777);
        let gp_hi = healpix_synthesis(&coeffs_hi, 1, spec_ring, trunc_hi).unwrap();
        let fit_hi_0 = healpix_fit(&gp_hi, 1, spec_ring, trunc_hi, Some(0)).unwrap();
        let fit_hi_1 = healpix_fit(&gp_hi, 1, spec_ring, trunc_hi, Some(1)).unwrap();
        let fit_hi_3 = healpix_fit(&gp_hi, 1, spec_ring, trunc_hi, Some(3)).unwrap();
        let fit_hi_10 = healpix_fit(&gp_hi, 1, spec_ring, trunc_hi, Some(10)).unwrap();
        let err_hi_0 = max_abs_diff(&coeffs_hi, &fit_hi_0);
        let err_hi_1 = max_abs_diff(&coeffs_hi, &fit_hi_1);
        let err_hi_3 = max_abs_diff(&coeffs_hi, &fit_hi_3);
        let err_hi_10 = max_abs_diff(&coeffs_hi, &fit_hi_10);
        assert!(
            err_hi_1 < err_hi_0 * 0.5 && err_hi_3 < err_hi_0 * 1e-2 && err_hi_10 < 1e-12,
            "H32 T64 Richardson convergence failed: err0={err_hi_0:e}, err1={err_hi_1:e}, err3={err_hi_3:e}, err10={err_hi_10:e}"
        );

        // Constant field exact DC at niter = 0 and machine-exact leakage removal after refinement
        let ones = vec![2.75_f64; spec_ring.npoints];
        let ones_sp0 = healpix_fit(&ones, 1, spec_ring, 15, Some(0)).unwrap();
        assert!((ones_sp0[0] - 2.75).abs() < 1e-14);
        let ones_sp6 = healpix_fit(&ones, 1, spec_ring, 15, Some(6)).unwrap();
        assert!((ones_sp6[0] - 2.75).abs() < 1e-14);
        let max_leak6 = ones_sp6[1..]
            .iter()
            .map(|v| v.abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_leak6 < 1e-13,
            "constant field leakage after refinement={max_leak6:e}"
        );

        // Native f32 healpix_fit round-trip
        let gp_f32: Vec<f32> = gp_ring.iter().map(|&v| v as f32).collect();
        let fit_f32 = healpix_fit(&gp_f32, nfld, spec_ring, trunc, Some(3)).unwrap();
        let max_f32_err = coeffs_in
            .iter()
            .zip(&fit_f32)
            .map(|(&a, &b)| (a - b as f64).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_f32_err < 1e-5,
            "H32 T32 f32 fit max_err={max_f32_err:e}"
        );
    }

    #[test]
    fn healpix_matches_gaussian_spectral_fit_and_cache_clear() {
        use fullpos_core::GaussianGridSpec;

        let _rc_guard = crate::read_runtime_config_lock();

        use crate::engine::{clear_caches, fit as gaussian_fit, SpectralPlan};

        // Smooth band-limited analytic field (degree <= 4) evaluated on F32 Gaussian grid,
        // fitted via Gaussian SpectralPlan, then synthesized onto H32 Ring & Nested -> compare
        // against exact analytic formula at every HEALPix (lat, lon) (< 1e-13)!
        let trunc = 31_usize;
        let gauss_spec = GaussianGridSpec::regular(64, 128).unwrap();
        let gauss_plan = SpectralPlan::build(gauss_spec.clone(), trunc).unwrap();

        let analytic = |lat: f64, lon: f64| -> f64 {
            let s = lat.sin();
            let c = lat.cos();
            2.85 + 0.125 * s - 0.042 * (3.0 * s * s - 1.0)
                + 0.073 * c * (lon.cos() + 0.6 * lon.sin())
                + 0.031 * c * c * (2.0 * lon).cos()
                - 0.018 * s * c * c * c * (3.0 * lon).sin()
        };

        let mut gauss_gp = Vec::with_capacity(gauss_spec.npoints);
        for j in 0..gauss_spec.nlat {
            let lat = gauss_plan.quadrature.mu[j].asin();
            let nlon = gauss_spec.nloen[j];
            for i in 0..nlon {
                let lon = (2.0 * PI * (i as f64)) / (nlon as f64);
                gauss_gp.push(analytic(lat, lon));
            }
        }
        let sp = gaussian_fit(&gauss_gp, 1, gauss_spec, trunc).unwrap();

        let hp_ring = HealpixGridSpec::new(32, HealpixOrder::Ring).unwrap();
        let hp_nest = HealpixGridSpec::new(32, HealpixOrder::Nested).unwrap();
        let out_ring = healpix_synthesis(&sp, 1, hp_ring, trunc).unwrap();
        let out_nest = healpix_synthesis(&sp, 1, hp_nest, trunc).unwrap();

        let mut max_err = 0.0_f64;
        for (rpix, &val) in out_ring.iter().enumerate() {
            let (_, _, lat, lon) = hp_ring.ring_pix_coords(rpix);
            max_err = max_err.max((val - analytic(lat, lon)).abs());
        }
        assert!(
            max_err < 1e-13,
            "Gaussian fit -> HEALPix synthesis vs exact analytic max_err={max_err:e}"
        );
        let reordered = healpix_reorder_batch(&out_ring, 1, hp_ring, HealpixOrder::Nested).unwrap();
        assert_eq!(out_nest, reordered);

        // Verify bounded LRU eviction and clear() on an isolated cache instance (race-free under
        // parallel test execution) plus smoke-check global clear_caches().
        let cache = HealpixSpectralPlanCache::with_capacity(2);
        let h8 = HealpixGridSpec::new(8, HealpixOrder::Ring).unwrap();
        let h8_n = HealpixGridSpec::new(8, HealpixOrder::Nested).unwrap();
        let h16 = HealpixGridSpec::new(16, HealpixOrder::Ring).unwrap();
        let p1 = cache.get_or_build(h8, 8).unwrap();
        let p1_hit = cache.get_or_build(h8, 8).unwrap();
        assert!(Arc::ptr_eq(&p1, &p1_hit));
        let p1_nest = cache.get_or_build(h8_n, 8).unwrap();
        assert!(
            p1.shares_core_with(&p1_nest),
            "H8 Ring and HN8 Nested must share one Arc<HealpixSpectralCore>"
        );
        assert_eq!(cache.len(), 2);
        let _ = cache.get_or_build(h16, 8).unwrap();
        assert_eq!(cache.len(), 2);
        cache.clear();
        assert!(cache.is_empty());
        clear_caches();
    }

    #[test]
    fn healpix_vordiv_solid_body_rotation_and_analytic_harmonics_and_f32() {
        let spec_ring = HealpixGridSpec::new(32, HealpixOrder::Ring).unwrap();
        let spec_nest = HealpixGridSpec::new(32, HealpixOrder::Nested).unwrap();
        let trunc = 15_usize;
        let nspec2 = nspec2_for_truncation(trunc).unwrap();
        let npix = spec_ring.npoints;

        // Field 0: Solid-body rotation u = u0 * cos(lat), v = 0 -> vor_1^0 = (2*u0)/(RA*sqrt(3)), div = 0
        // Field 1: Pure divergent zonal dipole chi = A * P_1^0(sin lat) -> u = 0, v = (A*sqrt(3)/RA)*cos(lat)
        //          div = nabla^2 chi = -(2 / RA^2) * A * P_1^0 => div_1^0 = -2*A/RA^2
        // Field 2: Non-zonal rotational wave psi = B * P_2^1(sin lat) * cos(lon) (m=1, n=2)
        //          P_2^1(mu) = sqrt(15/2) * mu * sqrt(1 - mu^2) = sqrt(15/2) * sin(lat)*cos(lat)
        //          In ecTrans real coeff convention: psi = 2 * c_2^1 * P_2^1(mu) * cos(lon)
        //          vor_2^1 = -(6 / RA^2) * c_2^1
        //          u = -(1/RA) dpsi/dlat = -(2 * c_2^1 / RA) * sqrt(15/2) * (cos^2(lat) - sin^2(lat)) * cos(lon)
        //          v = +(1/(RA cos lat)) dpsi/dlon = -(2 * c_2^1 / RA) * sqrt(15/2) * sin(lat) * sin(lon)
        let nvordiv = 3_usize;
        let mut vor = vec![0.0_f64; nvordiv * nspec2];
        let mut div = vec![0.0_f64; nvordiv * nspec2];

        let u0 = 25.0_f64;
        // m=0, n=1 is at index 2 (m=0: n=0 -> 0,1; n=1 -> 2,3)
        vor[2] = 2.0 * u0 / (RA * 3.0_f64.sqrt());

        let v0 = 15.0_f64; // v = v0 * cos(lat) => A = v0 * RA / sqrt(3), div_1^0 = -2 * v0 / (RA * sqrt(3))
        div[nspec2 + 2] = -2.0 * v0 / (RA * 3.0_f64.sqrt());

        // m=1 offset = 2 * (trunc + 1); n=2 is second entry for m=1 -> m_off + 2
        let m1_n2_idx = 2 * (trunc + 1) + 2;
        let c21_psi = 1.0e7_f64;
        vor[2 * nspec2 + m1_n2_idx] = -6.0 * c21_psi / (RA * RA);

        let uv_ring = healpix_vordiv_synthesis(&vor, &div, nvordiv, spec_ring, trunc).unwrap();
        let uv_nest = healpix_vordiv_synthesis(&vor, &div, nvordiv, spec_nest, trunc).unwrap();

        let reordered =
            healpix_reorder_batch(&uv_ring, 2 * nvordiv, spec_ring, HealpixOrder::Nested).unwrap();
        assert_eq!(
            uv_nest, reordered,
            "Ring vs Nested vordiv must be bit-exact"
        );

        let sqrt_15_2 = (15.0_f64 / 2.0_f64).sqrt();
        let mut err_f0 = 0.0_f64;
        let mut err_f1 = 0.0_f64;
        let mut err_f2 = 0.0_f64;
        for rpix in 0..npix {
            let (_, _, lat, lon) = spec_ring.ring_pix_coords(rpix);
            let (sin_l, cos_l) = lat.sin_cos();
            let (sin_p, cos_p) = lon.sin_cos();

            // Field 0
            err_f0 = err_f0.max((uv_ring[rpix] - u0 * cos_l).abs());
            err_f0 = err_f0.max(uv_ring[nvordiv * npix + rpix].abs());

            // Field 1
            err_f1 = err_f1.max(uv_ring[npix + rpix].abs());
            err_f1 = err_f1.max((uv_ring[(nvordiv + 1) * npix + rpix] - v0 * cos_l).abs());

            // Field 2
            let u2_ref =
                -(2.0 * c21_psi / RA) * sqrt_15_2 * (cos_l * cos_l - sin_l * sin_l) * cos_p;
            let v2_ref = -(2.0 * c21_psi / RA) * sqrt_15_2 * sin_l * sin_p;
            err_f2 = err_f2.max((uv_ring[2 * npix + rpix] - u2_ref).abs());
            err_f2 = err_f2.max((uv_ring[(nvordiv + 2) * npix + rpix] - v2_ref).abs());
        }
        assert!(err_f0 < 1e-12, "solid-body rotation err={err_f0:e}");
        assert!(err_f1 < 1e-12, "divergent dipole err={err_f1:e}");
        assert!(err_f2 < 1e-12, "m=1,n=2 rotational wave err={err_f2:e}");

        // Native f32 synthesis + fit round-trip check
        let vor_f32: Vec<f32> = vor.iter().map(|&v| v as f32).collect();
        let div_f32: Vec<f32> = div.iter().map(|&v| v as f32).collect();
        let uv_f32 =
            healpix_vordiv_synthesis(&vor_f32, &div_f32, nvordiv, spec_ring, trunc).unwrap();
        let max_f32 = uv_f32
            .iter()
            .zip(&uv_ring)
            .map(|(&a, &b)| ((a as f64) - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_f32 < 1e-4, "f32 vordiv max err={max_f32:e}");
    }

    #[test]
    fn healpix_cache_set_max_entries_evicts_lru() {
        let cache = HealpixSpectralPlanCache::with_capacity(4);
        let s1 = HealpixGridSpec::new(2, HealpixOrder::Ring).unwrap();
        let s2 = HealpixGridSpec::new(4, HealpixOrder::Ring).unwrap();
        let s3 = HealpixGridSpec::new(8, HealpixOrder::Ring).unwrap();
        let p1 = cache.get_or_build(s1, 3).unwrap();
        let p2 = cache.get_or_build(s2, 5).unwrap();
        let p3 = cache.get_or_build(s3, 7).unwrap();
        assert_eq!(cache.len(), 3);
        let p1_hit = cache.get_or_build(s1, 3).unwrap();
        assert!(Arc::ptr_eq(&p1, &p1_hit));

        cache.set_max_entries(2);
        assert_eq!(cache.len(), 2);
        let p3_hit = cache.get_or_build(s3, 7).unwrap();
        assert!(Arc::ptr_eq(&p3, &p3_hit));
        let p2_rebuilt = cache.get_or_build(s2, 5).unwrap();
        assert!(!Arc::ptr_eq(&p2, &p2_rebuilt));
    }
}
