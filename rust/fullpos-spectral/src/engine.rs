//! High-level ECMWF `ecTrans` spectral transform plans, bounded LRU caching,
//! chunked streaming execution, and `f32`/`f64` entry points.
//!
//! ## Layout & Truncation Contracts
//! - **Grid space**: row-major `(nfld, npoints)` packed north-to-south across Gaussian
//!   latitude rings (constant `nlon` on regular `F*` grids, variable `nloen[jgl]` on
//!   reduced `O*`/`N*` grids).
//! - **Spectral space**: row-major `(nfld, nspec2)` with
//!   `nspec2 = (trunc + 1) * (trunc + 2)`, ordered outer `m = 0..=trunc`, inner
//!   `n = m..=trunc`, interleaved `(re, im)` (`im == 0` for `m == 0`), using IFS
//!   normalization `0.5 * integral_{-1}^{1} [P_n^m(mu)]^2 dmu = 1`.
//! - **Explicit `trunc`**: [`SpectralPlan::build`] accepts any truncation permitted by
//!   `GaussianGridSpec::validate_spectral_truncation` (`trunc <= max_nloen`), enabling
//!   quadratic-grid spectra such as `T639` on `F480`.
//!
//! ## Performance & Memory Invariants
//! - Plans cache [`GaussianQuadrature`], active-row-trimmed [`LegendreTable`], and
//!   per-ring [`RingFftTable`] instances in [`SpectralPlanCache`] (default capacity `4`).
//! - Streaming batch loops chunk fields to keep intermediate Fourier scratch within
//!   ~384 MiB (`MAX_FIELDS_PER_CHUNK = 32`) while balanced `(k, trunc - k)` scheduling
//!   eliminates triangular Rayon load skew.

use std::sync::{Arc, OnceLock};

use faer::linalg::matmul::matmul;
use faer::{Accum, MatMut, MatRef, Par};
use fullpos_core::streaming::{
    par_chunks_mut, par_for_each_vec_with_scratch, try_par_chunks_mut_with_scratch,
    try_par_for_each_item_with_pool, try_par_for_each_vec_with_scratch,
    try_par_map_collect_with_scratch,
};
use fullpos_core::{
    FloatSliceMut, FloatSliceRef, FullposError, FullposFloat, GaussianGridSpec, Result,
};
use num_complex::Complex64;

use crate::workspace::{
    dispatch_pooled_ftinv, fill_wavenumbers_pooled, leinv_scalar_m, vordiv_leinv_m, FlatSlab,
    FourierByLat, FourierByM, FtdirWorkerScratch, FtinvTargetBuf, FtinvTileScratch,
    SpectralWorkspace,
};

use crate::fft::RingFftTable;
use crate::filter::{
    global_stretched_filter_cache, stretched_block_offsets, validate_bandpass_bounds,
    validate_packed_blocks, StretchedBlockSource, StretchedFilterMatrix,
};
use crate::gauss::{sugaw, GaussianQuadrature};
use crate::geometry::{spnsde_m, uvtvd_m, SpectralGeometry};
use crate::healpix::global_healpix_spectral_cache;
use crate::helmholtz::MapFactor;
use crate::lam::global_lam_spectral_cache;
use crate::legendre::{suleg_for_geometry, LegendreTable};

/// Maximum number of [`SpectralPlan`] instances retained in the global LRU cache.
pub const DEFAULT_MAX_CACHED_PLANS: usize = 4;

/// Return `true` when `work_items` exceeds `PAR_WORK_THRESHOLD` and Rayon has >1 worker thread.
#[inline]
pub fn should_parallelize(work_items: usize) -> bool {
    fullpos_core::streaming::should_parallelize(work_items)
}

/// Reusable contiguous column-major `f64` matrix scratch that grows monotonically per task,
/// keeping exact column stride `rows` (no wasted padding when `n_sym`/`n_asym` shrinks with `m`)
/// and eliminating per-wavenumber heap allocations and zero-fill overhead.
#[derive(Default)]
pub(crate) struct ScratchMat {
    buf: Vec<f64>,
}

impl ScratchMat {
    /// Return a contiguous column-major mutable `(rows, cols)` view into the reusable buffer.
    /// Callers must overwrite all read entries or pass `Accum::Replace` to `matmul`.
    #[inline]
    pub(crate) fn as_mut_sub(&mut self, rows: usize, cols: usize) -> MatMut<'_, f64> {
        let len = rows.saturating_mul(cols);
        if self.buf.len() < len {
            self.buf.resize(len, 0.0_f64);
        }
        MatMut::from_column_major_slice_mut(&mut self.buf[..len], rows, cols)
    }

    /// Return a contiguous column-major immutable `(rows, cols)` view into the reusable buffer.
    #[inline]
    pub(crate) fn as_ref_sub(&self, rows: usize, cols: usize) -> MatRef<'_, f64> {
        let len = rows.saturating_mul(cols);
        MatRef::from_column_major_slice(&self.buf[..len], rows, cols)
    }
}

/// Assemble per-wavenumber NH/SH Fourier buffer `fourier_m[f * slot_stride + ...]`
/// from symmetric (`sym`) and antisymmetric (`asym`) Legendre output matrices.
/// Assemble NH and SH Fourier rows `[f * slot_stride + ...]` from symmetric (`sym`)
/// and optional antisymmetric (`asym`) Legendre output matrices into caller-owned `fourier_m`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble_nh_sh_fourier_into(
    m: usize,
    nfld: usize,
    n_pairs: usize,
    sh_offset: usize,
    slot_stride: usize,
    has_eq: bool,
    sym: Option<MatRef<'_, f64>>,
    asym: Option<MatRef<'_, f64>>,
    fourier_m: &mut [Complex64],
) {
    debug_assert!(fourier_m.len() >= nfld * slot_stride);
    for f in 0..nfld {
        let nh_base = f * slot_stride;
        let sh_base = nh_base + sh_offset;
        if m == 0 {
            match (sym, asym) {
                (Some(cs), Some(ca)) => {
                    for j in 0..n_pairs {
                        let sv = cs[(j, f)];
                        let av = ca[(j, f)];
                        fourier_m[nh_base + j] = Complex64::new(sv + av, 0.0_f64);
                        fourier_m[sh_base + j] = Complex64::new(sv - av, 0.0_f64);
                    }
                }
                (Some(cs), None) => {
                    for j in 0..n_pairs {
                        let sv = cs[(j, f)];
                        fourier_m[nh_base + j] = Complex64::new(sv, 0.0_f64);
                        fourier_m[sh_base + j] = Complex64::new(sv, 0.0_f64);
                    }
                }
                (None, Some(ca)) => {
                    for j in 0..n_pairs {
                        let av = ca[(j, f)];
                        fourier_m[nh_base + j] = Complex64::new(av, 0.0_f64);
                        fourier_m[sh_base + j] = Complex64::new(-av, 0.0_f64);
                    }
                }
                (None, None) => {}
            }
            if has_eq {
                if let Some(cs) = sym {
                    fourier_m[nh_base + n_pairs] = Complex64::new(cs[(n_pairs, f)], 0.0_f64);
                }
            }
        } else {
            match (sym, asym) {
                (Some(cs), Some(ca)) => {
                    for j in 0..n_pairs {
                        let sr = cs[(j, 2 * f)];
                        let si = cs[(j, 2 * f + 1)];
                        let ar = ca[(j, 2 * f)];
                        let ai = ca[(j, 2 * f + 1)];
                        fourier_m[nh_base + j] = Complex64::new(sr + ar, si + ai);
                        fourier_m[sh_base + j] = Complex64::new(sr - ar, si - ai);
                    }
                }
                (Some(cs), None) => {
                    for j in 0..n_pairs {
                        let sr = cs[(j, 2 * f)];
                        let si = cs[(j, 2 * f + 1)];
                        fourier_m[nh_base + j] = Complex64::new(sr, si);
                        fourier_m[sh_base + j] = Complex64::new(sr, si);
                    }
                }
                (None, Some(ca)) => {
                    for j in 0..n_pairs {
                        let ar = ca[(j, 2 * f)];
                        let ai = ca[(j, 2 * f + 1)];
                        fourier_m[nh_base + j] = Complex64::new(ar, ai);
                        fourier_m[sh_base + j] = Complex64::new(-ar, -ai);
                    }
                }
                (None, None) => {}
            }
            if has_eq {
                if let Some(cs) = sym {
                    fourier_m[nh_base + n_pairs] =
                        Complex64::new(cs[(n_pairs, 2 * f)], cs[(n_pairs, 2 * f + 1)]);
                }
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble_nh_sh_fourier_m(
    m: usize,
    nfld: usize,
    n_pairs: usize,
    sh_offset: usize,
    slot_stride: usize,
    has_eq: bool,
    sym: Option<MatRef<'_, f64>>,
    asym: Option<MatRef<'_, f64>>,
) -> Vec<Complex64> {
    let mut fourier_m = vec![Complex64::new(0.0_f64, 0.0_f64); nfld * slot_stride];
    assemble_nh_sh_fourier_into(
        m,
        nfld,
        n_pairs,
        sh_offset,
        slot_stride,
        has_eq,
        sym,
        asym,
        &mut fourier_m,
    );
    fourier_m
}

/// Unpack symmetric (`c_sym`) and optional antisymmetric (`c_asym`) LEDIR output matrices
/// into per-wavenumber triangular spectral buffer `spec_m[f * 2 * n_deg + ...]`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn unpack_sym_asym_to_spec_m(
    m: usize,
    chunk_nfld: usize,
    n_deg: usize,
    n_sym: usize,
    n_asym: usize,
    c_sym: MatRef<'_, f64>,
    c_asym: Option<MatRef<'_, f64>>,
    spec_m: &mut [f64],
) {
    for f in 0..chunk_nfld {
        let f_off = f * 2 * n_deg;
        if m == 0 {
            for k in 0..n_sym {
                spec_m[f_off + 4 * k] = c_sym[(k, f)];
                spec_m[f_off + 4 * k + 1] = 0.0_f64;
            }
            if let Some(ca) = c_asym {
                for k in 0..n_asym {
                    spec_m[f_off + 2 * (2 * k + 1)] = ca[(k, f)];
                    spec_m[f_off + 2 * (2 * k + 1) + 1] = 0.0_f64;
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
}

/// Pack a per-wavenumber `(a_m, b_m)` pair (`(U, V)` or `(VOR, DIV)`) for field slot `(fu, fv)`
/// into symmetric/antisymmetric `(out_sym, out_asym)` Legendre matrices.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn pack_pair_m_to_sym_asym(
    m: usize,
    n_sym: usize,
    n_asym: usize,
    fu: usize,
    fv: usize,
    a_m: &[f64],
    b_m: &[f64],
    out_sym: &mut MatMut<'_, f64>,
    mut out_asym: Option<&mut MatMut<'_, f64>>,
) {
    if m == 0 {
        for k in 0..n_sym {
            out_sym[(k, fu)] = a_m[4 * k];
            out_sym[(k, fv)] = b_m[4 * k];
        }
        if let Some(oa) = out_asym.as_mut() {
            for k in 0..n_asym {
                oa[(k, fu)] = a_m[2 * (2 * k + 1)];
                oa[(k, fv)] = b_m[2 * (2 * k + 1)];
            }
        }
    } else {
        for k in 0..n_sym {
            out_sym[(k, 2 * fu)] = a_m[4 * k];
            out_sym[(k, 2 * fu + 1)] = a_m[4 * k + 1];
            out_sym[(k, 2 * fv)] = b_m[4 * k];
            out_sym[(k, 2 * fv + 1)] = b_m[4 * k + 1];
        }
        if let Some(oa) = out_asym.as_mut() {
            for k in 0..n_asym {
                oa[(k, 2 * fu)] = a_m[2 * (2 * k + 1)];
                oa[(k, 2 * fu + 1)] = a_m[2 * (2 * k + 1) + 1];
                oa[(k, 2 * fv)] = b_m[2 * (2 * k + 1)];
                oa[(k, 2 * fv + 1)] = b_m[2 * (2 * k + 1) + 1];
            }
        }
    }
}

/// Unpack one extended `(U, V)` field pair `lp` (`fu = lp`, `fv = cnt + lp`) from
/// `(uv_sym, uv_asym)` into `(u_m, v_m)` and evaluate `UVTVD` into `(vor_m, div_m)`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
pub(crate) fn uv_sym_asym_pair_to_vordiv_m(
    geometry: &SpectralGeometry,
    m: usize,
    lp: usize,
    cnt: usize,
    n_sym_ext: usize,
    n_asym_ext: usize,
    uv_sym: MatRef<'_, f64>,
    uv_asym: MatRef<'_, f64>,
    u_m: &mut [f64],
    v_m: &mut [f64],
    vor_m: &mut [f64],
    div_m: &mut [f64],
) {
    let fu = lp;
    let fv = cnt + lp;
    if m == 0 {
        for k in 0..n_sym_ext {
            u_m[4 * k] = uv_sym[(k, fu)];
            u_m[4 * k + 1] = 0.0_f64;
            v_m[4 * k] = uv_sym[(k, fv)];
            v_m[4 * k + 1] = 0.0_f64;
        }
        for k in 0..n_asym_ext {
            u_m[2 * (2 * k + 1)] = uv_asym[(k, fu)];
            u_m[2 * (2 * k + 1) + 1] = 0.0_f64;
            v_m[2 * (2 * k + 1)] = uv_asym[(k, fv)];
            v_m[2 * (2 * k + 1) + 1] = 0.0_f64;
        }
    } else {
        for k in 0..n_sym_ext {
            u_m[4 * k] = uv_sym[(k, 2 * fu)];
            u_m[4 * k + 1] = uv_sym[(k, 2 * fu + 1)];
            v_m[4 * k] = uv_sym[(k, 2 * fv)];
            v_m[4 * k + 1] = uv_sym[(k, 2 * fv + 1)];
        }
        for k in 0..n_asym_ext {
            u_m[2 * (2 * k + 1)] = uv_asym[(k, 2 * fu)];
            u_m[2 * (2 * k + 1) + 1] = uv_asym[(k, 2 * fu + 1)];
            v_m[2 * (2 * k + 1)] = uv_asym[(k, 2 * fv)];
            v_m[2 * (2 * k + 1) + 1] = uv_asym[(k, 2 * fv + 1)];
        }
    }
    uvtvd_m(geometry, m, u_m, v_m, geometry.trunc + 1, vor_m, div_m);
}

/// Execute a per-wavenumber kernel `f(&mut scratch, m) -> R` over `0..=trunc` with exact
/// symmetric pair scheduling `(k, trunc - k)` when `use_par` is true.
///
/// Pairing `(k, trunc - k)` balances linearly-skewed triangular work (`n_deg(k) + n_deg(trunc - k)
/// = trunc + 2` constant for every pair), avoids `LinkedList` collect merges, and visits the
/// larger wavenumber `k` first so per-task scratch sizes once without reallocating on `trunc - k`.
pub(crate) fn map_wavenumbers_balanced<S, R, F>(trunc: usize, use_par: bool, f: F) -> Vec<R>
where
    S: Default + Send,
    R: Send + Default,
    F: Fn(&mut S, usize) -> R + Sync,
{
    let len = trunc + 1;
    if !use_par {
        let mut scratch = S::default();
        return (0..len).map(|m| f(&mut scratch, m)).collect();
    }
    let mut out: Vec<R> = (0..len).map(|_| R::default()).collect();
    let half = len / 2;
    let (lo, rest) = out.split_at_mut(half);
    let (mid, hi) = rest.split_at_mut(len - 2 * half);
    let pairs: Vec<(usize, &mut R, &mut R)> = lo
        .iter_mut()
        .zip(hi.iter_mut().rev())
        .enumerate()
        .map(|(k, (slot_lo, slot_hi))| (k, slot_lo, slot_hi))
        .collect();
    par_for_each_vec_with_scratch(pairs, true, S::default, |(k, slot_lo, slot_hi), scratch| {
        *slot_lo = f(scratch, k);
        *slot_hi = f(scratch, trunc - k);
    });
    if let Some(slot_mid) = mid.first_mut() {
        let mut scratch = S::default();
        *slot_mid = f(&mut scratch, half);
    }
    out
}

/// Output target descriptor for a fused multi-variable [`SpectralPlan::ftinv_multi_from_m_chunk`] pass.
pub(crate) struct FtinvTarget<'a, T: FullposFloat> {
    /// Per-wavenumber Fourier buffers `[m][src_f * 2 * idglu + row]`.
    pub fourier_by_m: &'a [Vec<Complex64>],
    /// Starting field offset inside `fourier_by_m[m]`.
    pub field_offset: usize,
    /// Optional Fourier-space post-processing (`None`, `* racthe`, or `* i*m*racthe`).
    pub fsc_mode: FscMode,
    /// Conformal map-factor exponent applied on writeback (`0`: none, `1`: `* gm`, `2`: `* gm^2`).
    pub gm_power: u8,
    /// Destination grid-point slice `(chunk_nfld, npoints)`.
    pub out_gp: &'a mut [T],
}

#[derive(Default)]
pub(crate) struct LedirScalarScratch {
    pub(crate) b_sym: ScratchMat,
    pub(crate) b_asym: ScratchMat,
    pub(crate) c_sym: ScratchMat,
    pub(crate) c_asym: ScratchMat,
}

#[derive(Default)]
pub(crate) struct LeinvScalarScratch {
    pub(crate) b_sym: ScratchMat,
    pub(crate) b_asym: ScratchMat,
    pub(crate) c_sym: ScratchMat,
    pub(crate) c_asym: ScratchMat,
}

#[derive(Default)]
struct LeFilterDiagScratch {
    b_sym: ScratchMat,
    b_asym: ScratchMat,
    c_sym: ScratchMat,
    c_asym: ScratchMat,
}

#[derive(Default)]
struct LeFilterStretchedScratch {
    b_sym: ScratchMat,
    b_asym: ScratchMat,
    c_sym: ScratchMat,
    c_asym: ScratchMat,
    x_m: ScratchMat,
    y_m: ScratchMat,
}

#[derive(Default)]
pub(crate) struct VordivSynthScratch {
    pub(crate) b_sym: ScratchMat,
    pub(crate) b_asym: ScratchMat,
    pub(crate) c_sym: ScratchMat,
    pub(crate) c_asym: ScratchMat,
    pub(crate) vor_m: Vec<f64>,
    pub(crate) div_m: Vec<f64>,
    pub(crate) u_m: Vec<f64>,
    pub(crate) v_m: Vec<f64>,
}

#[derive(Default)]
struct VorDivDiagScratch {
    b_sym: ScratchMat,
    b_asym: ScratchMat,
    uv_sym: ScratchMat,
    uv_asym: ScratchMat,
    inv_sym: ScratchMat,
    inv_asym: ScratchMat,
    u_m: Vec<f64>,
    v_m: Vec<f64>,
    vor_m: Vec<f64>,
    div_m: Vec<f64>,
}

#[derive(Default)]
struct ScalarDerivScratch {
    b_sym: ScratchMat,
    b_asym: ScratchMat,
    s_sym: ScratchMat,
    s_asym: ScratchMat,
    inv_sym: ScratchMat,
    inv_asym: ScratchMat,
    c_sym: ScratchMat,
    c_asym: ScratchMat,
    spec_m: Vec<f64>,
    ns_m: Vec<f64>,
}

/// Cache key identifying a [`SpectralPlan`] by per-latitude longitude counts `nloen`
/// and triangular spectral truncation `trunc`.
///
/// Keying on the full `nloen` vector distinguishes regular (`F*`) and reduced
/// (`O*`/`N*`) Gaussian grids with identical `nlat` but distinct ring layouts.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SpectralPlanKey {
    /// Per-latitude longitude counts (`NLOEN` / `pl`).
    pub nloen: Vec<usize>,
    /// Triangular spectral truncation (`T`).
    pub trunc: usize,
}

/// Precomputed global Gaussian spectral transform plan (`SUGAW`, `SETUP_GEOM`,
/// `SULEG`, and [`RingFftTable`]).
///
/// Holds all read-only tables needed for scalar/vector `fit`, `synthesis`, `regrid`,
/// Helmholtz decomposition, and spectral filtering across `f32` and `f64` fields,
/// sharing one setup cost across repeated multi-level invocations via
/// [`SpectralPlanCache`].
#[derive(Debug)]
pub struct SpectralPlan {
    /// Validated grid & spectral wavenumber geometry.
    pub geometry: SpectralGeometry,
    /// Gaussian quadrature nodes and weights (`SUGAW`).
    pub quadrature: GaussianQuadrature,
    /// Hemispheric Legendre transform matrices (`SULEG`, trimmed to active rows per `m`).
    pub legendre: LegendreTable,
    /// Per-ring zonal real FFT plans (`FTINV`/`FTDIR`).
    pub fft: RingFftTable,
}

impl SpectralPlan {
    /// Build a [`SpectralPlan`] for `grid` and triangular truncation `trunc`.
    ///
    /// Validates `grid` N/S symmetry and `trunc <= max_nloen` (supporting explicit
    /// quadratic-grid truncations such as `T639` on `F480`), then precomputes
    /// [`GaussianQuadrature`], geometry-trimmed [`LegendreTable`] (storing only
    /// active `ndglu[m]` rows up to `n = trunc + 1`), and per-ring `realfft` plans.
    pub fn build(grid: GaussianGridSpec, trunc: usize) -> Result<Self> {
        grid.validate_spectral_truncation(trunc)?;
        let quadrature = sugaw(grid.nlat)?;
        let geometry = SpectralGeometry::build_with_quad(grid, trunc, &quadrature)?;
        let legendre = suleg_for_geometry(&geometry, &quadrature)?;
        let fft = RingFftTable::build(&geometry.grid)?;
        Ok(Self {
            geometry,
            quadrature,
            legendre,
            fft,
        })
    }

    /// Estimate the heap and struct memory footprint of this spectral plan in bytes.
    pub fn estimated_bytes(&self) -> usize {
        use crate::{mat_bytes, vec_bytes};
        let geom = &self.geometry;
        let quad = &self.quadrature;
        let leg = &self.legendre;
        let fft = &self.fft;

        let repsnm_len = (geom.trunc + 1).saturating_mul(geom.trunc + 6) / 2;
        let geom_bytes = vec_bytes(&geom.grid.nloen)
            + vec_bytes(&geom.grid.row_offsets)
            + vec_bytes(&geom.m_offsets)
            + vec_bytes(&geom.m_offsets_ext)
            + vec_bytes(&geom.ring_max_m)
            + vec_bytes(&geom.nmen)
            + vec_bytes(&geom.ndglu)
            + vec_bytes(&geom.lat_starts)
            + vec_bytes(&geom.racthe)
            + vec_bytes(&geom.rlapdi)
            + vec_bytes(&geom.rlapin)
            + repsnm_len.saturating_mul(core::mem::size_of::<f64>())
            + (geom.trunc + 1).saturating_mul(core::mem::size_of::<usize>());

        let quad_bytes = vec_bytes(&quad.mu)
            + vec_bytes(&quad.weights)
            + vec_bytes(&quad.colatitudes_rad)
            + vec_bytes(&quad.latitudes_deg)
            + vec_bytes(&quad.cos_lat)
            + vec_bytes(&quad.inv_cos_lat)
            + vec_bytes(&quad.r1mu2)
            + vec_bytes(&quad.racthe);

        let leg_blocks_bytes: usize = leg
            .sym_blocks
            .iter()
            .chain(leg.asym_blocks.iter())
            .map(mat_bytes)
            .sum();
        let leg_bytes = vec_bytes(&leg.weights_nh)
            + vec_bytes(&leg.lat_starts)
            + vec_bytes(&leg.sym_blocks)
            + vec_bytes(&leg.asym_blocks)
            + leg_blocks_bytes;

        let fft_plan_bytes: usize = fft
            .unique_lengths
            .iter()
            .copied()
            .sum::<usize>()
            .saturating_mul(core::mem::size_of::<Complex64>());
        let fft_bytes = vec_bytes(&fft.unique_lengths)
            + vec_bytes(&fft.r2c_by_lat)
            + vec_bytes(&fft.c2r_by_lat)
            + fft_plan_bytes;

        core::mem::size_of::<Self>() + geom_bytes + quad_bytes + leg_bytes + fft_bytes
    }

    /// Approximate intermediate Fourier buffer bytes per field for this plan.
    fn fourier_bytes_per_field(&self) -> usize {
        let complex_entries: usize = self.geometry.ndglu.iter().map(|&d| 2 * d).sum();
        (complex_entries.max(1)) * core::mem::size_of::<Complex64>()
    }

    /// Choose a bounded field chunk size keeping scratch memory within `fourier_scratch_bytes`.
    pub(crate) fn choose_field_chunk(&self, nfld: usize, factor: usize) -> usize {
        let per_unit = self.fourier_bytes_per_field().saturating_mul(factor.max(1));
        let max_by_mem =
            (fullpos_core::runtime_config::fourier_scratch_bytes() / per_unit.max(1)).max(1);
        let cap = fullpos_core::runtime_config::max_fields_per_chunk();
        nfld.min(max_by_mem.min(cap)).max(1)
    }

    /// Fold N/S scalar Fourier modes with IFS quadrature weights (`PRFI2B`) into
    /// `(kifc, idglu)` column-major symmetric/antisymmetric LEDIR input matrices.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn pack_scalar_fourier_to_sym_asym(
        &self,
        fourier_by_lat: &[Vec<Complex64>],
        m: usize,
        nfld: usize,
        idglu: usize,
        isl: usize,
        n_asym: usize,
        b_sym: &mut ScratchMat,
        b_asym: &mut ScratchMat,
    ) {
        let nlat = self.geometry.grid.nlat;
        let kifc = if m == 0 { nfld } else { 2 * nfld };
        let mut b_sym_t = b_sym.as_mut_sub(kifc, idglu);
        let mut b_asym_t = if n_asym > 0 {
            Some(b_asym.as_mut_sub(kifc, idglu))
        } else {
            None
        };
        let m_base = m * nfld;

        for j in 0..idglu {
            let jgl_n = isl + j;
            let jgl_s = nlat - 1 - jgl_n;
            let w = self.quadrature.weights[jgl_n];
            let fn_m = &fourier_by_lat[jgl_n][m_base..m_base + nfld];
            let fs_m = &fourier_by_lat[jgl_s][m_base..m_base + nfld];

            if m == 0 {
                for f in 0..nfld {
                    let fn_r = fn_m[f].re;
                    let fs_r = fs_m[f].re;
                    b_sym_t[(f, j)] = (fn_r + fs_r) * w;
                    if let Some(ba) = b_asym_t.as_mut() {
                        ba[(f, j)] = (fn_r - fs_r) * w;
                    }
                }
            } else {
                for f in 0..nfld {
                    let fn_c = fn_m[f];
                    let fs_c = fs_m[f];
                    b_sym_t[(2 * f, j)] = (fn_c.re + fs_c.re) * w;
                    b_sym_t[(2 * f + 1, j)] = (fn_c.im + fs_c.im) * w;
                    if let Some(ba) = b_asym_t.as_mut() {
                        ba[(2 * f, j)] = (fn_c.re - fs_c.re) * w;
                        ba[(2 * f + 1, j)] = (fn_c.im - fs_c.im) * w;
                    }
                }
            }
        }
    }

    /// Direct Legendre transform (`LEDIR`) for scalar symmetric/antisymmetric blocks.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn legendre_direct_scalar_blocks(
        &self,
        m: usize,
        idglu: usize,
        kifc: usize,
        n_sym: usize,
        n_asym: usize,
        b_sym: &ScratchMat,
        b_asym: &ScratchMat,
        c_sym: &mut ScratchMat,
        c_asym: &mut ScratchMat,
    ) {
        let p_sym = self.legendre.sym_blocks[m].as_ref().subcols(0, n_sym);
        matmul(
            c_sym.as_mut_sub(n_sym, kifc),
            Accum::Replace,
            p_sym.transpose(),
            b_sym.as_ref_sub(kifc, idglu).transpose(),
            1.0_f64,
            Par::Seq,
        );
        if n_asym > 0 {
            let p_asym = self.legendre.asym_blocks[m].as_ref().subcols(0, n_asym);
            matmul(
                c_asym.as_mut_sub(n_asym, kifc),
                Accum::Replace,
                p_asym.transpose(),
                b_asym.as_ref_sub(kifc, idglu).transpose(),
                1.0_f64,
                Par::Seq,
            );
        }
    }

    /// Fold N/S `(fourier_u, fourier_v)` pairs with `racthe * weights` (`PRFI2B` + `LDFOU2`)
    /// into `(kifc, idglu)` column-major symmetric/antisymmetric LEDIR input matrices up to `n = trunc + 1`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn pack_uv_fourier_to_sym_asym(
        &self,
        fourier_u: &[Vec<Complex64>],
        fourier_v: &[Vec<Complex64>],
        m: usize,
        cnt: usize,
        idglu: usize,
        isl: usize,
        b_sym: &mut ScratchMat,
        b_asym: &mut ScratchMat,
    ) {
        let nlat = self.geometry.grid.nlat;
        let kifc = if m == 0 { 2 * cnt } else { 4 * cnt };
        let mut b_sym_t = b_sym.as_mut_sub(kifc, idglu);
        let mut b_asym_t = b_asym.as_mut_sub(kifc, idglu);
        let m_base = m * cnt;
        for j in 0..idglu {
            let jgl_n = isl + j;
            let jgl_s = nlat - 1 - jgl_n;
            let rw = self.quadrature.racthe[jgl_n] * self.quadrature.weights[jgl_n];
            let un = &fourier_u[jgl_n][m_base..m_base + cnt];
            let us = &fourier_u[jgl_s][m_base..m_base + cnt];
            let vn = &fourier_v[jgl_n][m_base..m_base + cnt];
            let vs = &fourier_v[jgl_s][m_base..m_base + cnt];

            if m == 0 {
                for lp in 0..cnt {
                    let fu = lp;
                    let fv = cnt + lp;
                    let unr = un[lp].re;
                    let usr = us[lp].re;
                    let vnr = vn[lp].re;
                    let vsr = vs[lp].re;
                    b_sym_t[(fu, j)] = (unr + usr) * rw;
                    b_asym_t[(fu, j)] = (unr - usr) * rw;
                    b_sym_t[(fv, j)] = (vnr + vsr) * rw;
                    b_asym_t[(fv, j)] = (vnr - vsr) * rw;
                }
            } else {
                for lp in 0..cnt {
                    let fu = lp;
                    let fv = cnt + lp;
                    let unc = un[lp];
                    let usc = us[lp];
                    let vnc = vn[lp];
                    let vsc = vs[lp];
                    b_sym_t[(2 * fu, j)] = (unc.re + usc.re) * rw;
                    b_sym_t[(2 * fu + 1, j)] = (unc.im + usc.im) * rw;
                    b_asym_t[(2 * fu, j)] = (unc.re - usc.re) * rw;
                    b_asym_t[(2 * fu + 1, j)] = (unc.im - usc.im) * rw;
                    b_sym_t[(2 * fv, j)] = (vnc.re + vsc.re) * rw;
                    b_sym_t[(2 * fv + 1, j)] = (vnc.im + vsc.im) * rw;
                    b_asym_t[(2 * fv, j)] = (vnc.re - vsc.re) * rw;
                    b_asym_t[(2 * fv + 1, j)] = (vnc.im - vsc.im) * rw;
                }
            }
        }
    }

    /// Direct Legendre transform (`LEDIR`) for extended UV blocks up to `n = trunc + 1`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn legendre_direct_uv_blocks(
        &self,
        m: usize,
        idglu: usize,
        kifc: usize,
        n_sym_ext: usize,
        n_asym_ext: usize,
        b_sym: &ScratchMat,
        b_asym: &ScratchMat,
        uv_sym: &mut ScratchMat,
        uv_asym: &mut ScratchMat,
    ) {
        matmul(
            uv_sym.as_mut_sub(n_sym_ext, kifc),
            Accum::Replace,
            self.legendre.sym_blocks[m].as_ref().transpose(),
            b_sym.as_ref_sub(kifc, idglu).transpose(),
            1.0_f64,
            Par::Seq,
        );
        matmul(
            uv_asym.as_mut_sub(n_asym_ext, kifc),
            Accum::Replace,
            self.legendre.asym_blocks[m].as_ref().transpose(),
            b_asym.as_ref_sub(kifc, idglu).transpose(),
            1.0_f64,
            Par::Seq,
        );
    }

    /// Fold `(fourier_u, fourier_v)` with `racthe * weights` and run `LEDIR` up to `n = trunc + 1`.
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn fourier_uv_to_legendre_ext(
        &self,
        fourier_u: &[Vec<Complex64>],
        fourier_v: &[Vec<Complex64>],
        m: usize,
        cnt: usize,
        idglu: usize,
        isl: usize,
        b_sym: &mut ScratchMat,
        b_asym: &mut ScratchMat,
        uv_sym: &mut ScratchMat,
        uv_asym: &mut ScratchMat,
    ) {
        let kifc = if m == 0 { 2 * cnt } else { 4 * cnt };
        let n_sym_ext = self.legendre.n_sym_ext(m);
        let n_asym_ext = self.legendre.n_asym_ext(m);
        self.pack_uv_fourier_to_sym_asym(fourier_u, fourier_v, m, cnt, idglu, isl, b_sym, b_asym);
        self.legendre_direct_uv_blocks(
            m, idglu, kifc, n_sym_ext, n_asym_ext, b_sym, b_asym, uv_sym, uv_asym,
        );
    }

    /// Fold N/S scalar Fourier modes from a flat slab with quadrature weights (`PRFI2B` + `LDFOU2`).
    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn pack_scalar_fourier_flat_to_sym_asym(
        &self,
        fourier_by_lat: FourierByLat<'_>,
        m: usize,
        nfld: usize,
        idglu: usize,
        isl: usize,
        n_asym: usize,
        b_sym: &mut ScratchMat,
        b_asym: &mut ScratchMat,
    ) {
        let FourierByLat::Flat { data, offsets } = fourier_by_lat;
        let nlat = self.geometry.grid.nlat;
        let kifc = if m == 0 { nfld } else { 2 * nfld };
        let mut b_sym_t = b_sym.as_mut_sub(kifc, idglu);
        let mut b_asym_t = if n_asym > 0 {
            Some(b_asym.as_mut_sub(kifc, idglu))
        } else {
            None
        };
        let m_base = m * nfld;

        for j in 0..idglu {
            let jgl_n = isl + j;
            let jgl_s = nlat - 1 - jgl_n;
            let w = self.quadrature.weights[jgl_n];
            let fn_off = offsets[jgl_n] + m_base;
            let fs_off = offsets[jgl_s] + m_base;
            let fn_m = &data[fn_off..fn_off + nfld];
            let fs_m = &data[fs_off..fs_off + nfld];

            if m == 0 {
                for f in 0..nfld {
                    let fn_r = fn_m[f].re;
                    let fs_r = fs_m[f].re;
                    b_sym_t[(f, j)] = (fn_r + fs_r) * w;
                    if let Some(ba) = b_asym_t.as_mut() {
                        ba[(f, j)] = (fn_r - fs_r) * w;
                    }
                }
            } else {
                for f in 0..nfld {
                    let fn_c = fn_m[f];
                    let fs_c = fs_m[f];
                    b_sym_t[(2 * f, j)] = (fn_c.re + fs_c.re) * w;
                    b_sym_t[(2 * f + 1, j)] = (fn_c.im + fs_c.im) * w;
                    if let Some(ba) = b_asym_t.as_mut() {
                        ba[(2 * f, j)] = (fn_c.re - fs_c.re) * w;
                        ba[(2 * f + 1, j)] = (fn_c.im - fs_c.im) * w;
                    }
                }
            }
        }
    }

    /// Direct zonal FFT (`FTDIR`) writing ring `jgl` modes directly into `lat_modes`
    /// with precision matching hoisted outside the inner loop.
    #[allow(clippy::too_many_arguments)]
    fn ftdir_single_lat_into(
        &self,
        values: FloatSliceRef<'_>,
        chunk_nfld: usize,
        gm: MapFactor<'_>,
        jgl: usize,
        scratch: &mut FtdirWorkerScratch,
        lat_modes: &mut [Complex64],
    ) -> Result<()> {
        let grid = &self.geometry.grid;
        let npoints = grid.npoints;
        let nloen = grid.nloen[jgl];
        let row_start = grid.row_offsets[jgl];
        let max_m = self.geometry.nmen[jgl];
        let stride = max_m + 1;
        let expected_modes = chunk_nfld.checked_mul(stride).ok_or_else(|| {
            FullposError::InvalidArgument("ftdir ring mode buffer overflows usize".into())
        })?;
        debug_assert!(lat_modes.len() == expected_modes);
        if scratch.ring_f64.len() < nloen {
            scratch.ring_f64.resize(nloen, 0.0_f64);
        }
        let ring_slice = &mut scratch.ring_f64[..nloen];

        for f in 0..chunk_nfld {
            let start = f * npoints + row_start;
            let end = start + nloen;
            match (values, gm) {
                (FloatSliceRef::F32(src_all), MapFactor::Uniform) => {
                    for (dst_v, &src_v) in ring_slice.iter_mut().zip(&src_all[start..end]) {
                        *dst_v = f64::from(src_v);
                    }
                }
                (FloatSliceRef::F64(src_all), MapFactor::Uniform) => {
                    ring_slice.copy_from_slice(&src_all[start..end]);
                }
                (FloatSliceRef::F32(src_all), MapFactor::PerLat(gm_lat)) => {
                    let g = gm_lat[jgl];
                    for (dst_v, &src_v) in ring_slice.iter_mut().zip(&src_all[start..end]) {
                        *dst_v = f64::from(src_v) / g;
                    }
                }
                (FloatSliceRef::F64(src_all), MapFactor::PerLat(gm_lat)) => {
                    let g = gm_lat[jgl];
                    for (dst_v, &src_v) in ring_slice.iter_mut().zip(&src_all[start..end]) {
                        *dst_v = src_v / g;
                    }
                }
                (FloatSliceRef::F32(src_all), MapFactor::PerPoint(gm_pt)) => {
                    let gm_row = &gm_pt[row_start..row_start + nloen];
                    for ((dst_v, &src_v), &g) in
                        ring_slice.iter_mut().zip(&src_all[start..end]).zip(gm_row)
                    {
                        *dst_v = f64::from(src_v) / g;
                    }
                }
                (FloatSliceRef::F64(src_all), MapFactor::PerPoint(gm_pt)) => {
                    let gm_row = &gm_pt[row_start..row_start + nloen];
                    for ((dst_v, &src_v), &g) in
                        ring_slice.iter_mut().zip(&src_all[start..end]).zip(gm_row)
                    {
                        *dst_v = src_v / g;
                    }
                }
            }
            self.fft.forward_ring_in_place_lat_strided(
                jgl,
                ring_slice,
                max_m,
                &mut scratch.spec_scratch,
                &mut scratch.fft_scratch,
                lat_modes,
                f,
                chunk_nfld,
            )?;
        }
        Ok(())
    }

    /// Direct zonal FFT (`FTDIR`) for a chunk of `chunk_nfld` fields writing into a flat
    /// reusable slab with lock-free dynamic work-stealing across latitude rings.
    fn ftdir_chunk_flat(
        &self,
        values: FloatSliceRef<'_>,
        chunk_nfld: usize,
        gm: MapFactor<'_>,
        fourier_by_lat: &mut FlatSlab<Complex64>,
        pool: &mut Vec<FtdirWorkerScratch>,
    ) -> Result<()> {
        let grid = &self.geometry.grid;
        let nlat = grid.nlat;
        let npoints = grid.npoints;
        let use_par = should_parallelize(chunk_nfld.saturating_mul(npoints));

        let mut lens = Vec::with_capacity(nlat);
        for jgl in 0..nlat {
            let stride = self.geometry.nmen[jgl].checked_add(1).ok_or_else(|| {
                FullposError::InvalidArgument("ftdir ring stride overflows usize".into())
            })?;
            let ring_len = chunk_nfld.checked_mul(stride).ok_or_else(|| {
                FullposError::InvalidArgument("ftdir ring buffer length overflows usize".into())
            })?;
            lens.push(ring_len);
        }
        fourier_by_lat.prepare_checked(lens)?;

        let mut slots = fourier_by_lat.split_all_mut(nlat);
        let n_workers = if use_par {
            fullpos_core::active_rayon_threads().max(1).min(nlat)
        } else {
            1
        };
        if pool.len() < n_workers {
            pool.resize_with(n_workers, FtdirWorkerScratch::default);
        }
        try_par_for_each_item_with_pool(
            &mut slots,
            &mut pool[..n_workers],
            use_par,
            |jgl, lat_modes, scratch| {
                self.ftdir_single_lat_into(values, chunk_nfld, gm, jgl, scratch, lat_modes)
            },
        )
    }

    /// Direct zonal FFT (`FTDIR`) for a single latitude ring `jgl` across `chunk_nfld` fields,
    /// delegating to [`Self::ftdir_single_lat_into`].
    #[allow(clippy::too_many_arguments)]
    fn ftdir_single_lat<T: FullposFloat>(
        &self,
        values: &[T],
        chunk_nfld: usize,
        gm: MapFactor<'_>,
        jgl: usize,
        ring_f64: &mut Vec<f64>,
        spec_scratch: &mut Vec<Complex64>,
        fft_scratch: &mut Vec<Complex64>,
    ) -> Result<Vec<Complex64>> {
        let stride = self.geometry.nmen[jgl] + 1;
        let mode_len = chunk_nfld.checked_mul(stride).ok_or_else(|| {
            FullposError::InvalidArgument("ftdir ring mode buffer overflows usize".into())
        })?;
        let mut lat_modes = vec![Complex64::new(0.0_f64, 0.0_f64); mode_len];
        let mut scratch = FtdirWorkerScratch {
            ring_f64: std::mem::take(ring_f64),
            spec_scratch: std::mem::take(spec_scratch),
            fft_scratch: std::mem::take(fft_scratch),
        };
        let res = self.ftdir_single_lat_into(
            T::as_float_slice(values),
            chunk_nfld,
            gm,
            jgl,
            &mut scratch,
            &mut lat_modes,
        );
        *ring_f64 = scratch.ring_f64;
        *spec_scratch = scratch.spec_scratch;
        *fft_scratch = scratch.fft_scratch;
        res?;
        Ok(lat_modes)
    }

    /// Direct zonal FFT (`FTDIR`) for a chunk of `chunk_nfld` fields in `values`, returning
    /// per-latitude Fourier buffers `[jgl][m * chunk_nfld + f]`.
    pub(crate) fn ftdir_chunk<T: FullposFloat>(
        &self,
        values: &[T],
        chunk_nfld: usize,
    ) -> Result<Vec<Vec<Complex64>>> {
        self.ftdir_chunk_with_inv_gm(values, chunk_nfld, MapFactor::Uniform)
    }

    /// Direct zonal FFT (`FTDIR`) dividing each input point by conformal map factor `gm`
    /// on-the-fly (`u_red = u / gm`, `v_red = v / gm`) with zero extra full-grid allocation
    /// and per-thread reusable FFT scratch.
    pub(crate) fn ftdir_chunk_with_inv_gm<T: FullposFloat>(
        &self,
        values: &[T],
        chunk_nfld: usize,
        gm: MapFactor<'_>,
    ) -> Result<Vec<Vec<Complex64>>> {
        let grid = &self.geometry.grid;
        let nlat = grid.nlat;
        let npoints = grid.npoints;
        let use_par = should_parallelize(chunk_nfld.saturating_mul(npoints));

        try_par_map_collect_with_scratch(
            nlat,
            1,
            use_par,
            || (Vec::new(), Vec::new(), Vec::new()),
            |jgl, (ring_f64, spec_scratch, fft_scratch)| {
                self.ftdir_single_lat(
                    values,
                    chunk_nfld,
                    gm,
                    jgl,
                    ring_f64,
                    spec_scratch,
                    fft_scratch,
                )
            },
        )
    }

    /// Direct zonal FFT (`FTDIR`) for a wind pair `(u, v)` in ONE fused Rayon parallel pass
    /// over `2 * nlat` tasks with per-thread reusable scratch buffers (halving Rayon barriers).
    #[allow(clippy::type_complexity)]
    pub(crate) fn ftdir_pair_chunk_with_inv_gm<T: FullposFloat>(
        &self,
        u: &[T],
        v: &[T],
        chunk_nfld: usize,
        gm: MapFactor<'_>,
    ) -> Result<(Vec<Vec<Complex64>>, Vec<Vec<Complex64>>)> {
        let grid = &self.geometry.grid;
        let nlat = grid.nlat;
        let npoints = grid.npoints;
        let use_par =
            should_parallelize(2_usize.saturating_mul(chunk_nfld).saturating_mul(npoints));

        let mut all: Vec<Vec<Complex64>> = try_par_map_collect_with_scratch(
            2 * nlat,
            1,
            use_par,
            || (Vec::new(), Vec::new(), Vec::new()),
            |idx, (ring_f64, spec_scratch, fft_scratch)| {
                let (vals, jgl) = if idx < nlat {
                    (u, idx)
                } else {
                    (v, idx - nlat)
                };
                self.ftdir_single_lat(
                    vals,
                    chunk_nfld,
                    gm,
                    jgl,
                    ring_f64,
                    spec_scratch,
                    fft_scratch,
                )
            },
        )?;
        let fourier_v = all.split_off(nlat);
        Ok((all, fourier_v))
    }

    /// Direct scalar Legendre transform (`PRFI2B` + `LEDIR`) over a flat per-latitude Fourier
    /// slab, writing into `out_spec` `(chunk_nfld, nspec2)` using a reusable pooled workspace.
    #[allow(clippy::too_many_arguments)]
    fn ledir_scalar_chunk_flat(
        &self,
        fourier_by_lat: FourierByLat<'_>,
        chunk_nfld: usize,
        spec_by_m: &mut FlatSlab<f64>,
        pool: &mut Vec<LedirScalarScratch>,
        mut out_spec: FloatSliceMut<'_>,
    ) -> Result<()> {
        let trunc = self.geometry.trunc;
        let nspec2 = self.geometry.nspec2;
        let use_par = should_parallelize(
            chunk_nfld
                .saturating_mul(nspec2)
                .saturating_mul(self.legendre.ndgnh),
        );

        let mut lens = Vec::with_capacity(trunc + 1);
        for m in 0..=trunc {
            let n_deg = trunc + 1 - m;
            let len = chunk_nfld
                .checked_mul(2)
                .and_then(|v| v.checked_mul(n_deg))
                .ok_or_else(|| {
                    FullposError::InvalidArgument(
                        "ledir spectral slab length overflows usize".into(),
                    )
                })?;
            lens.push(len);
        }
        spec_by_m.prepare_checked(lens)?;

        fill_wavenumbers_pooled(spec_by_m, trunc, use_par, pool, |s, m, spec_m| {
            let n_deg = trunc + 1 - m;
            let idglu = self.geometry.ndglu[m];
            if idglu == 0 {
                spec_m.fill(0.0_f64);
                return;
            }
            let isl = self.geometry.lat_starts[m];
            let n_sym = self.legendre.n_sym_scalar(m);
            let n_asym = self.legendre.n_asym_scalar(m);
            let kifc = if m == 0 { chunk_nfld } else { 2 * chunk_nfld };

            self.pack_scalar_fourier_flat_to_sym_asym(
                fourier_by_lat,
                m,
                chunk_nfld,
                idglu,
                isl,
                n_asym,
                &mut s.b_sym,
                &mut s.b_asym,
            );
            self.legendre_direct_scalar_blocks(
                m,
                idglu,
                kifc,
                n_sym,
                n_asym,
                &s.b_sym,
                &s.b_asym,
                &mut s.c_sym,
                &mut s.c_asym,
            );

            let c_sym = s.c_sym.as_ref_sub(n_sym, kifc);
            let c_asym = if n_asym > 0 {
                Some(s.c_asym.as_ref_sub(n_asym, kifc))
            } else {
                None
            };
            unpack_sym_asym_to_spec_m(m, chunk_nfld, n_deg, n_sym, n_asym, c_sym, c_asym, spec_m);
        });

        let (spec_data, spec_offsets) = spec_by_m.as_parts();
        let scatter_par = use_par && chunk_nfld > 1;
        match &mut out_spec {
            FloatSliceMut::F32(dst) => {
                par_chunks_mut(dst, nspec2, scatter_par, |start, out_field| {
                    let f = start / nspec2;
                    for m in 0..=trunc {
                        let n_deg = trunc + 1 - m;
                        let dst_off = self.geometry.m_offsets[m];
                        let src_off = spec_offsets[m] + f * 2 * n_deg;
                        let src_slice = &spec_data[src_off..src_off + 2 * n_deg];
                        let dst_slice = &mut out_field[dst_off..dst_off + 2 * n_deg];
                        for (d, &v) in dst_slice.iter_mut().zip(src_slice) {
                            *d = v as f32;
                        }
                    }
                });
            }
            FloatSliceMut::F64(dst) => {
                par_chunks_mut(dst, nspec2, scatter_par, |start, out_field| {
                    let f = start / nspec2;
                    for m in 0..=trunc {
                        let n_deg = trunc + 1 - m;
                        let dst_off = self.geometry.m_offsets[m];
                        let src_off = spec_offsets[m] + f * 2 * n_deg;
                        let src_slice = &spec_data[src_off..src_off + 2 * n_deg];
                        out_field[dst_off..dst_off + 2 * n_deg].copy_from_slice(src_slice);
                    }
                });
            }
        }
        Ok(())
    }

    /// Inverse scalar Legendre transform (`LEINV` + `ASRE1B`) writing into a flat slab
    /// with lock-free dynamic work-stealing across wavenumbers.
    fn leinv_scalar_chunk_flat(
        &self,
        coeffs: FloatSliceRef<'_>,
        chunk_nfld: usize,
        fourier_by_m: &mut FlatSlab<Complex64>,
        pool: &mut Vec<LeinvScalarScratch>,
    ) -> Result<()> {
        let trunc = self.geometry.trunc;
        let nspec2 = self.geometry.nspec2;
        let use_par = should_parallelize(
            chunk_nfld
                .saturating_mul(nspec2)
                .saturating_mul(self.legendre.ndgnh),
        );

        let mut lens = Vec::with_capacity(trunc + 1);
        for m in 0..=trunc {
            let len = chunk_nfld
                .checked_mul(2)
                .and_then(|v| v.checked_mul(self.geometry.ndglu[m]))
                .ok_or_else(|| {
                    FullposError::InvalidArgument(
                        "leinv Fourier slab length overflows usize".into(),
                    )
                })?;
            lens.push(len);
        }
        fourier_by_m.prepare_checked(lens)?;

        fill_wavenumbers_pooled(fourier_by_m, trunc, use_par, pool, |s, m, dst| {
            leinv_scalar_m(
                self,
                coeffs,
                chunk_nfld,
                m,
                &mut s.b_sym,
                &mut s.b_asym,
                &mut s.c_sym,
                &mut s.c_asym,
                dst,
            );
        });
        Ok(())
    }

    /// Pooled wind `VDTUV` + `LEINV` + `ASRE1B` writing `[U, V]` into a flat `fourier_by_m` slab.
    fn vordiv_leinv_chunk_flat(
        &self,
        vorticity: FloatSliceRef<'_>,
        divergence: FloatSliceRef<'_>,
        cnt: usize,
        fourier_by_m: &mut FlatSlab<Complex64>,
        pool: &mut Vec<VordivSynthScratch>,
    ) -> Result<()> {
        let trunc = self.geometry.trunc;
        let nspec2 = self.geometry.nspec2;
        let nfld_uv = cnt.checked_mul(2).ok_or_else(|| {
            FullposError::InvalidArgument("wind field count overflows usize".into())
        })?;
        let use_par = should_parallelize(
            nfld_uv
                .saturating_mul(nspec2)
                .saturating_mul(self.legendre.ndgnh),
        );

        let mut lens = Vec::with_capacity(trunc + 1);
        for m in 0..=trunc {
            let len = nfld_uv
                .checked_mul(2)
                .and_then(|v| v.checked_mul(self.geometry.ndglu[m]))
                .ok_or_else(|| {
                    FullposError::InvalidArgument("wind Fourier slab length overflows usize".into())
                })?;
            lens.push(len);
        }
        fourier_by_m.prepare_checked(lens)?;

        fill_wavenumbers_pooled(fourier_by_m, trunc, use_par, pool, |s, m, dst| {
            vordiv_leinv_m(self, vorticity, divergence, cnt, m, s, dst);
        });
        Ok(())
    }

    /// Fused pooled scalar `LEINV` + wind `VDTUV`/`LEINV` writing `[scalar, U, V]` into one
    /// flat `fourier_by_m` slab (`0..cnt` = scalars, `cnt..2*cnt` = U, `2*cnt..3*cnt` = V),
    /// reusing [`leinv_scalar_m`] and [`vordiv_leinv_m`].
    fn scalar_wind_leinv_chunk_flat(
        &self,
        scalars: FloatSliceRef<'_>,
        vorticity: FloatSliceRef<'_>,
        divergence: FloatSliceRef<'_>,
        cnt: usize,
        fourier_by_m: &mut FlatSlab<Complex64>,
        pool: &mut Vec<VordivSynthScratch>,
    ) -> Result<()> {
        let trunc = self.geometry.trunc;
        let nspec2 = self.geometry.nspec2;
        let nfld_total = cnt.checked_mul(3).ok_or_else(|| {
            FullposError::InvalidArgument("fused scalar+wind field count overflows usize".into())
        })?;
        let use_par = should_parallelize(
            nfld_total
                .saturating_mul(nspec2)
                .saturating_mul(self.legendre.ndgnh),
        );

        let mut lens = Vec::with_capacity(trunc + 1);
        for m in 0..=trunc {
            let len = nfld_total
                .checked_mul(2)
                .and_then(|v| v.checked_mul(self.geometry.ndglu[m]))
                .ok_or_else(|| {
                    FullposError::InvalidArgument(
                        "fused Fourier slab length overflows usize".into(),
                    )
                })?;
            lens.push(len);
        }
        fourier_by_m.prepare_checked(lens)?;

        fill_wavenumbers_pooled(fourier_by_m, trunc, use_par, pool, |s, m, dst| {
            let idglu = self.geometry.ndglu[m];
            if idglu == 0 {
                return;
            }
            let (dst_scalar, dst_uv) = dst.split_at_mut(cnt * 2 * idglu);
            leinv_scalar_m(
                self,
                scalars,
                cnt,
                m,
                &mut s.b_sym,
                &mut s.b_asym,
                &mut s.c_sym,
                &mut s.c_asym,
                dst_scalar,
            );
            vordiv_leinv_m(self, vorticity, divergence, cnt, m, s, dst_uv);
        });
        Ok(())
    }

    /// Execute `FTINV` for a tile of `k` consecutive same-hemisphere latitude
    /// rings (`j0..j0 + k`) directly from `fourier_by_m`, gathering all `k` rings per wavenumber
    /// `m` from contiguous cache lines before running O(1)-lookup inverse FFTs and fused `GM` writeback.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ftinv_lat_tile_buf(
        &self,
        source: FourierByM<'_>,
        field_offset: usize,
        fsc_mode: FscMode,
        gm: MapFactor<'_>,
        gm_power: u8,
        f: usize,
        j0: usize,
        k: usize,
        tile_out: &mut FloatSliceMut<'_>,
        scratch: &mut FtinvTileScratch,
    ) -> Result<()> {
        let (spec_bufs, spec_lens, fill_lens, fft_scratch, ring_f64) = scratch.slices_mut();
        debug_assert!((1..=spec_bufs.len()).contains(&k));
        let grid = &self.geometry.grid;
        let nlat = grid.nlat;
        let ndgnh = self.legendre.ndgnh;
        let is_south = j0 >= ndgnh;
        debug_assert!((is_south && j0 + k <= nlat) || (!is_south && j0 + k <= ndgnh));
        let src_f = field_offset + f;

        let mut common_fill = usize::MAX;
        for i in 0..k {
            let jgl = j0 + i;
            let spec_len = grid.nloen[jgl] / 2 + 1;
            let fill_len = (self.geometry.nmen[jgl] + 1).min(spec_len);
            spec_lens[i] = spec_len;
            fill_lens[i] = fill_len;
            if fill_len < common_fill {
                common_fill = fill_len;
            }
            if spec_bufs[i].len() < spec_len {
                spec_bufs[i].resize(spec_len, Complex64::new(0.0_f64, 0.0_f64));
            }
        }

        // Gather `0..common_fill` and reduced-grid tails using a concrete flat/nested match
        // hoisted outside the `m` loop (zero closure double-monomorphization).
        macro_rules! gather_source {
            ($get_m:expr) => {{
                if k == 4 {
                    let [s0_buf, s1_buf, s2_buf, s3_buf, ..] = spec_bufs else {
                        unreachable!();
                    };
                    let s0 = &mut s0_buf[..spec_lens[0]];
                    let s1 = &mut s1_buf[..spec_lens[1]];
                    let s2 = &mut s2_buf[..spec_lens[2]];
                    let s3 = &mut s3_buf[..spec_lens[3]];
                    let r0 = self.quadrature.racthe[j0];
                    let r1 = self.quadrature.racthe[j0 + 1];
                    let r2 = self.quadrature.racthe[j0 + 2];
                    let r3 = self.quadrature.racthe[j0 + 3];

                    if !is_south {
                        match fsc_mode {
                            FscMode::None => {
                                for m in 0..common_fill {
                                    let idglu = self.geometry.ndglu[m];
                                    let isl = self.geometry.lat_starts[m];
                                    let base = src_f * 2 * idglu + (j0 - isl);
                                    let src = &$get_m(m)[base..base + 4];
                                    s0[m] = src[0];
                                    s1[m] = src[1];
                                    s2[m] = src[2];
                                    s3[m] = src[3];
                                }
                            }
                            FscMode::ScaleRacthe => {
                                for m in 0..common_fill {
                                    let idglu = self.geometry.ndglu[m];
                                    let isl = self.geometry.lat_starts[m];
                                    let base = src_f * 2 * idglu + (j0 - isl);
                                    let src = &$get_m(m)[base..base + 4];
                                    s0[m] = Complex64::new(src[0].re * r0, src[0].im * r0);
                                    s1[m] = Complex64::new(src[1].re * r1, src[1].im * r1);
                                    s2[m] = Complex64::new(src[2].re * r2, src[2].im * r2);
                                    s3[m] = Complex64::new(src[3].re * r3, src[3].im * r3);
                                }
                            }
                            FscMode::EwDerivative => {
                                for m in 0..common_fill {
                                    let idglu = self.geometry.ndglu[m];
                                    let isl = self.geometry.lat_starts[m];
                                    let base = src_f * 2 * idglu + (j0 - isl);
                                    let src = &$get_m(m)[base..base + 4];
                                    let mf = m as f64;
                                    let z0 = r0 * mf;
                                    let z1 = r1 * mf;
                                    let z2 = r2 * mf;
                                    let z3 = r3 * mf;
                                    s0[m] = Complex64::new(-src[0].im * z0, src[0].re * z0);
                                    s1[m] = Complex64::new(-src[1].im * z1, src[1].re * z1);
                                    s2[m] = Complex64::new(-src[2].im * z2, src[2].re * z2);
                                    s3[m] = Complex64::new(-src[3].im * z3, src[3].re * z3);
                                }
                            }
                        }
                    } else {
                        let nh_last = nlat - 1 - (j0 + 3);
                        match fsc_mode {
                            FscMode::None => {
                                for m in 0..common_fill {
                                    let idglu = self.geometry.ndglu[m];
                                    let isl = self.geometry.lat_starts[m];
                                    let base = src_f * 2 * idglu + idglu + (nh_last - isl);
                                    let src = &$get_m(m)[base..base + 4];
                                    s0[m] = src[3];
                                    s1[m] = src[2];
                                    s2[m] = src[1];
                                    s3[m] = src[0];
                                }
                            }
                            FscMode::ScaleRacthe => {
                                for m in 0..common_fill {
                                    let idglu = self.geometry.ndglu[m];
                                    let isl = self.geometry.lat_starts[m];
                                    let base = src_f * 2 * idglu + idglu + (nh_last - isl);
                                    let src = &$get_m(m)[base..base + 4];
                                    s0[m] = Complex64::new(src[3].re * r0, src[3].im * r0);
                                    s1[m] = Complex64::new(src[2].re * r1, src[2].im * r1);
                                    s2[m] = Complex64::new(src[1].re * r2, src[1].im * r2);
                                    s3[m] = Complex64::new(src[0].re * r3, src[0].im * r3);
                                }
                            }
                            FscMode::EwDerivative => {
                                for m in 0..common_fill {
                                    let idglu = self.geometry.ndglu[m];
                                    let isl = self.geometry.lat_starts[m];
                                    let base = src_f * 2 * idglu + idglu + (nh_last - isl);
                                    let src = &$get_m(m)[base..base + 4];
                                    let mf = m as f64;
                                    let z0 = r0 * mf;
                                    let z1 = r1 * mf;
                                    let z2 = r2 * mf;
                                    let z3 = r3 * mf;
                                    s0[m] = Complex64::new(-src[3].im * z0, src[3].re * z0);
                                    s1[m] = Complex64::new(-src[2].im * z1, src[2].re * z1);
                                    s2[m] = Complex64::new(-src[1].im * z2, src[1].re * z2);
                                    s3[m] = Complex64::new(-src[0].im * z3, src[0].re * z3);
                                }
                            }
                        }
                    }
                } else {
                    for m in 0..common_fill {
                        let idglu = self.geometry.ndglu[m];
                        let isl = self.geometry.lat_starts[m];
                        let fm = $get_m(m);
                        if !is_south {
                            let base = src_f * 2 * idglu + (j0 - isl);
                            let src = &fm[base..base + k];
                            for (i, &val) in src.iter().enumerate() {
                                let racthe = self.quadrature.racthe[j0 + i];
                                spec_bufs[i][m] = match fsc_mode {
                                    FscMode::None => val,
                                    FscMode::ScaleRacthe => {
                                        Complex64::new(val.re * racthe, val.im * racthe)
                                    }
                                    FscMode::EwDerivative => {
                                        let zmul = racthe * (m as f64);
                                        Complex64::new(-val.im * zmul, val.re * zmul)
                                    }
                                };
                            }
                        } else {
                            let nh_last = nlat - 1 - (j0 + k - 1);
                            let base = src_f * 2 * idglu + idglu + (nh_last - isl);
                            let src = &fm[base..base + k];
                            for i in 0..k {
                                let val = src[k - 1 - i];
                                let racthe = self.quadrature.racthe[j0 + i];
                                spec_bufs[i][m] = match fsc_mode {
                                    FscMode::None => val,
                                    FscMode::ScaleRacthe => {
                                        Complex64::new(val.re * racthe, val.im * racthe)
                                    }
                                    FscMode::EwDerivative => {
                                        let zmul = racthe * (m as f64);
                                        Complex64::new(-val.im * zmul, val.re * zmul)
                                    }
                                };
                            }
                        }
                    }
                }
            }};
        }

        match source {
            FourierByM::Flat { data, offsets } => {
                gather_source!(|m: usize| &data[offsets[m]..offsets[m + 1]]);
            }
            FourierByM::Nested(v) => {
                gather_source!(|m: usize| v[m].as_slice());
            }
        }

        // Fill any reduced-grid tail modes (`common_fill..fill_lens[i]`), zero padding bins,
        // execute O(1)-lookup inverse FFT, and apply fused `GM` writeback via FloatSliceMut.
        let mut out_off = 0_usize;
        for i in 0..k {
            let jgl = j0 + i;
            let nloen = grid.nloen[jgl];
            let spec_len = spec_lens[i];
            let fill_len = fill_lens[i];
            let spec_slice = &mut spec_bufs[i][..spec_len];

            if fill_len > common_fill {
                let nh_idx = if is_south { nlat - 1 - jgl } else { jgl };
                let racthe = self.quadrature.racthe[jgl];
                for (offset, slot) in spec_slice[common_fill..fill_len].iter_mut().enumerate() {
                    let m = common_fill + offset;
                    let idglu = self.geometry.ndglu[m];
                    let isl = self.geometry.lat_starts[m];
                    let j_local = nh_idx - isl;
                    let row = if is_south { idglu + j_local } else { j_local };
                    let val = match source {
                        FourierByM::Flat { data, offsets } => {
                            data[offsets[m] + src_f * 2 * idglu + row]
                        }
                        FourierByM::Nested(v) => v[m][src_f * 2 * idglu + row],
                    };
                    *slot = match fsc_mode {
                        FscMode::None => val,
                        FscMode::ScaleRacthe => Complex64::new(val.re * racthe, val.im * racthe),
                        FscMode::EwDerivative => {
                            let zmul = racthe * (m as f64);
                            Complex64::new(-val.im * zmul, val.re * zmul)
                        }
                    };
                }
            }
            for slot in &mut spec_slice[fill_len..spec_len] {
                *slot = Complex64::new(0.0_f64, 0.0_f64);
            }

            if ring_f64.len() < nloen {
                ring_f64.resize(nloen, 0.0_f64);
            }
            let ring_slice = &mut ring_f64[..nloen];
            self.fft
                .inverse_ring_from_spec_lat(jgl, spec_slice, fft_scratch, ring_slice)?;

            let mut ring_out = tile_out.subslice_mut(out_off, out_off + nloen);
            out_off += nloen;

            if gm_power == 0 {
                ring_out.write_from_f64(ring_slice);
            } else {
                match gm {
                    MapFactor::Uniform => ring_out.write_from_f64(ring_slice),
                    MapFactor::PerLat(gm_lat) => {
                        let g = gm_lat[jgl];
                        let factor = if gm_power == 2 { g * g } else { g };
                        ring_out.write_scaled_from_f64(ring_slice, factor);
                    }
                    MapFactor::PerPoint(gm_pt) => {
                        let row_start = grid.row_offsets[jgl];
                        ring_out.write_point_scaled_from_f64(
                            ring_slice,
                            &gm_pt[row_start..row_start + nloen],
                            gm_power == 2,
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// Execute tiled `FTINV` across every NH and SH latitude tile of a single field `field_out`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn ftinv_field_tiled_buf(
        &self,
        source: FourierByM<'_>,
        field_offset: usize,
        fsc_mode: FscMode,
        gm: MapFactor<'_>,
        gm_power: u8,
        f: usize,
        field_out: &mut FloatSliceMut<'_>,
        lat_tile: usize,
        scratch: &mut FtinvTileScratch,
    ) -> Result<()> {
        let grid = &self.geometry.grid;
        let nlat = grid.nlat;
        let ndgnh = self.legendre.ndgnh;
        let npoints = grid.npoints;

        let mut j0 = 0_usize;
        while j0 < ndgnh {
            let k = lat_tile.min(ndgnh - j0);
            let start = grid.row_offsets[j0];
            let end = if j0 + k < nlat {
                grid.row_offsets[j0 + k]
            } else {
                npoints
            };
            let mut tile_out = field_out.subslice_mut(start, end);
            self.ftinv_lat_tile_buf(
                source,
                field_offset,
                fsc_mode,
                gm,
                gm_power,
                f,
                j0,
                k,
                &mut tile_out,
                scratch,
            )?;
            j0 += k;
        }
        let mut j0 = ndgnh;
        while j0 < nlat {
            let k = lat_tile.min(nlat - j0);
            let start = grid.row_offsets[j0];
            let end = if j0 + k < nlat {
                grid.row_offsets[j0 + k]
            } else {
                npoints
            };
            let mut tile_out = field_out.subslice_mut(start, end);
            self.ftinv_lat_tile_buf(
                source,
                field_offset,
                fsc_mode,
                gm,
                gm_power,
                f,
                j0,
                k,
                &mut tile_out,
                scratch,
            )?;
            j0 += k;
        }
        Ok(())
    }

    /// Execute `FTINV` (with optional `FSC` scaling/E-W derivative and fused `GM` rescaling) across
    /// one or more output targets via [`dispatch_pooled_ftinv`].
    pub(crate) fn ftinv_multi_from_m_chunk<T: FullposFloat>(
        &self,
        targets: &mut [FtinvTarget<'_, T>],
        chunk_nfld: usize,
        gm: MapFactor<'_>,
    ) -> Result<()> {
        if targets.is_empty() || chunk_nfld == 0 {
            return Ok(());
        }
        let mut buf_targets = Vec::with_capacity(targets.len());
        for t in targets.iter_mut() {
            buf_targets.push(FtinvTargetBuf {
                source: FourierByM::Nested(t.fourier_by_m),
                field_offset: t.field_offset,
                fsc_mode: t.fsc_mode,
                gm_power: t.gm_power,
                out_gp: T::as_float_slice_mut(t.out_gp),
            });
        }
        dispatch_pooled_ftinv(self, &mut buf_targets, chunk_nfld, gm, None)
    }

    /// Execute `FTINV` (with optional `FSC` scaling or E-W differentiation) from `fourier_by_m`
    /// directly into `out_gp` `(chunk_nfld, npoints)` in parallel across `(field, ring)`.
    pub(crate) fn ftinv_from_m_chunk<T: FullposFloat>(
        &self,
        fourier_by_m: &[Vec<Complex64>],
        field_offset: usize,
        chunk_nfld: usize,
        fsc_mode: FscMode,
        out_gp: &mut [T],
    ) -> Result<()> {
        let mut target = [FtinvTarget {
            fourier_by_m,
            field_offset,
            fsc_mode,
            gm_power: 0,
            out_gp,
        }];
        self.ftinv_multi_from_m_chunk(&mut target, chunk_nfld, MapFactor::Uniform)
    }

    /// Pooled concrete-`f64` direct scalar transform (`grid -> spectral`) writing `(nfld, nspec2)`
    /// into `out` while reusing `ws` across chunks and repeated calls.
    pub fn fit_into_with_workspace(
        &self,
        values: FloatSliceRef<'_>,
        nfld: usize,
        mut out: FloatSliceMut<'_>,
        ws: &mut SpectralWorkspace,
    ) -> Result<()> {
        let npoints = self.geometry.grid.npoints;
        let nspec2 = self.geometry.nspec2;
        let expected_values = nfld.checked_mul(npoints).ok_or_else(|| {
            FullposError::InvalidArgument(format!(
                "grid buffer length ({nfld} x {npoints}) overflows usize"
            ))
        })?;
        let expected_spec = nfld.checked_mul(nspec2).ok_or_else(|| {
            FullposError::InvalidArgument(format!(
                "spectral buffer length ({nfld} x {nspec2}) overflows usize"
            ))
        })?;
        if values.len() != expected_values {
            return Err(FullposError::dim_mismatch(
                format!("{expected_values} grid points ({nfld} x {npoints})"),
                format!("{} grid points", values.len()),
            ));
        }
        if out.len() != expected_spec {
            return Err(FullposError::dim_mismatch(
                format!("{expected_spec} spectral values ({nfld} x {nspec2})"),
                format!("{} spectral values", out.len()),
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
            self.ftdir_chunk_flat(
                values.subslice(f0 * npoints, f1 * npoints),
                cnt,
                MapFactor::Uniform,
                &mut ws.fourier_by_lat,
                &mut ws.ftdir_pool,
            )?;
            let (lat_data, lat_offsets) = ws.fourier_by_lat.as_parts();
            self.ledir_scalar_chunk_flat(
                FourierByLat::Flat {
                    data: lat_data,
                    offsets: lat_offsets,
                },
                cnt,
                &mut ws.spec_by_m,
                &mut ws.ledir_pool,
                out.subslice_mut(f0 * nspec2, f1 * nspec2),
            )?;
            f0 = f1;
        }
        Ok(())
    }

    /// Direct scalar transform (`grid -> spectral`) writing `(nfld, nspec2)` into `out`.
    ///
    /// Expects `values` of length `nfld * grid.npoints` and `out` of length
    /// `nfld * nspec2`, executing `FTDIR -> PRFI2B -> LEDIR` in bounded field chunks
    /// (`<= 384 MiB` intermediate Fourier scratch) with internal `f64` accumulation
    /// regardless of whether `T` is `f32` or `f64`.
    pub fn fit_into<T: FullposFloat>(
        &self,
        values: &[T],
        nfld: usize,
        out: &mut [T],
    ) -> Result<()> {
        let mut ws = SpectralWorkspace::new();
        self.fit_into_with_workspace(
            T::as_float_slice(values),
            nfld,
            T::as_float_slice_mut(out),
            &mut ws,
        )
    }

    /// Allocating wrapper around [`Self::fit_into`] returning `(nfld, nspec2)` coefficients.
    pub fn fit<T: FullposFloat>(&self, values: &[T], nfld: usize) -> Result<Vec<T>> {
        let expected_spec = nfld.checked_mul(self.geometry.nspec2).ok_or_else(|| {
            FullposError::InvalidArgument(format!(
                "spectral buffer length ({nfld} x {}) overflows usize",
                self.geometry.nspec2
            ))
        })?;
        let mut out = vec![T::ZERO; expected_spec];
        self.fit_into(values, nfld, &mut out)?;
        Ok(out)
    }

    /// Pooled concrete-`f64` inverse scalar transform (`spectral -> grid`) writing
    /// `(nfld, npoints)` into `out` while reusing `ws` across chunks and repeated calls.
    pub fn synthesis_into_with_workspace(
        &self,
        coefficients: FloatSliceRef<'_>,
        nfld: usize,
        mut out: FloatSliceMut<'_>,
        ws: &mut SpectralWorkspace,
    ) -> Result<()> {
        let npoints = self.geometry.grid.npoints;
        let nspec2 = self.geometry.nspec2;
        let expected_spec = nfld.checked_mul(nspec2).ok_or_else(|| {
            FullposError::InvalidArgument(format!(
                "spectral buffer length ({nfld} x {nspec2}) overflows usize"
            ))
        })?;
        let expected_values = nfld.checked_mul(npoints).ok_or_else(|| {
            FullposError::InvalidArgument(format!(
                "grid buffer length ({nfld} x {npoints}) overflows usize"
            ))
        })?;
        if coefficients.len() != expected_spec {
            return Err(FullposError::dim_mismatch(
                format!("{expected_spec} spectral values ({nfld} x {nspec2})"),
                format!("{} spectral values", coefficients.len()),
            ));
        }
        if out.len() != expected_values {
            return Err(FullposError::dim_mismatch(
                format!("{expected_values} grid points ({nfld} x {npoints})"),
                format!("{} grid points", out.len()),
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
            self.leinv_scalar_chunk_flat(
                coefficients.subslice(f0 * nspec2, f1 * nspec2),
                cnt,
                &mut ws.fourier_by_m,
                &mut ws.leinv_pool,
            )?;
            let (data, offsets) = ws.fourier_by_m.as_parts();
            let mut targets = [FtinvTargetBuf {
                source: FourierByM::Flat { data, offsets },
                field_offset: 0,
                fsc_mode: FscMode::None,
                gm_power: 0,
                out_gp: out.subslice_mut(f0 * npoints, f1 * npoints),
            }];
            dispatch_pooled_ftinv(
                self,
                &mut targets,
                cnt,
                MapFactor::Uniform,
                Some(&mut ws.ftinv_pool),
            )?;
            f0 = f1;
        }
        Ok(())
    }

    /// Inverse scalar transform (`spectral -> grid`) writing `(nfld, npoints)` into `out`.
    ///
    /// Expects `coefficients` of length `nfld * nspec2` in ECTRANS triangular
    /// layout and `out` of length `nfld * grid.npoints`, executing
    /// `LEINV -> ASRE1B -> FTINV` in bounded field chunks with internal `f64`
    /// precision before converting to `T`.
    pub fn synthesis_into<T: FullposFloat>(
        &self,
        coefficients: &[T],
        nfld: usize,
        out: &mut [T],
    ) -> Result<()> {
        let mut ws = SpectralWorkspace::new();
        self.synthesis_into_with_workspace(
            T::as_float_slice(coefficients),
            nfld,
            T::as_float_slice_mut(out),
            &mut ws,
        )
    }

    /// Allocating wrapper around [`Self::synthesis_into`] returning `(nfld, npoints)` values.
    pub fn synthesis<T: FullposFloat>(&self, coefficients: &[T], nfld: usize) -> Result<Vec<T>> {
        let expected_values = nfld
            .checked_mul(self.geometry.grid.npoints)
            .ok_or_else(|| {
                FullposError::InvalidArgument(format!(
                    "grid buffer length ({nfld} x {}) overflows usize",
                    self.geometry.grid.npoints
                ))
            })?;
        let mut out = vec![T::ZERO; expected_values];
        self.synthesis_into(coefficients, nfld, &mut out)?;
        Ok(out)
    }

    /// Regrid scalar fields from `self` (source grid) to `target` (target grid) in
    /// bounded chunks, writing `(nfld, target.npoints)` into `out`.
    ///
    /// Both plans must share the same triangular truncation `trunc`; each chunk fits
    /// source grid values to `(chunk, nspec2)` and immediately synthesizes onto
    /// `target` reusing a single [`SpectralWorkspace`] to avoid per-chunk allocations.
    pub fn regrid_into<T: FullposFloat>(
        &self,
        target: &SpectralPlan,
        values: &[T],
        nfld: usize,
        out: &mut [T],
    ) -> Result<()> {
        if self.geometry.trunc != target.geometry.trunc {
            return Err(FullposError::InvalidArgument(format!(
                "source truncation T{} differs from target truncation T{}",
                self.geometry.trunc, target.geometry.trunc
            )));
        }
        let src_npoints = self.geometry.grid.npoints;
        let dst_npoints = target.geometry.grid.npoints;
        let nspec2 = self.geometry.nspec2;
        let expected_src = nfld.checked_mul(src_npoints).ok_or_else(|| {
            FullposError::InvalidArgument(format!(
                "source grid buffer length ({nfld} x {src_npoints}) overflows usize"
            ))
        })?;
        let expected_dst = nfld.checked_mul(dst_npoints).ok_or_else(|| {
            FullposError::InvalidArgument(format!(
                "target grid buffer length ({nfld} x {dst_npoints}) overflows usize"
            ))
        })?;
        if values.len() != expected_src {
            return Err(FullposError::dim_mismatch(
                format!("{expected_src} source grid points"),
                format!("{} source grid points", values.len()),
            ));
        }
        if out.len() != expected_dst {
            return Err(FullposError::dim_mismatch(
                format!("{expected_dst} target grid points"),
                format!("{} target grid points", out.len()),
            ));
        }
        if nfld == 0 {
            return Ok(());
        }

        let chunk = self
            .choose_field_chunk(nfld, 1)
            .min(target.choose_field_chunk(nfld, 1));
        let coeff_len = chunk.checked_mul(nspec2).ok_or_else(|| {
            FullposError::InvalidArgument(format!(
                "spectral chunk length ({chunk} x {nspec2}) overflows usize"
            ))
        })?;
        let mut coeffs_chunk = vec![0.0_f64; coeff_len];
        let mut ws = SpectralWorkspace::new();
        let src_view = T::as_float_slice(values);
        let mut dst_view = T::as_float_slice_mut(out);

        let mut f0 = 0_usize;
        while f0 < nfld {
            let f1 = (f0 + chunk).min(nfld);
            let cnt = f1 - f0;
            self.fit_into_with_workspace(
                src_view.subslice(f0 * src_npoints, f1 * src_npoints),
                cnt,
                FloatSliceMut::F64(&mut coeffs_chunk[..cnt * nspec2]),
                &mut ws,
            )?;
            target.synthesis_into_with_workspace(
                FloatSliceRef::F64(&coeffs_chunk[..cnt * nspec2]),
                cnt,
                dst_view.subslice_mut(f0 * dst_npoints, f1 * dst_npoints),
                &mut ws,
            )?;
            f0 = f1;
        }
        Ok(())
    }

    /// Fused single-pass `LEDIR -> diagonal spectral weighting -> LEINV` per wavenumber `m`
    /// with zero full-3D intermediate spectral allocation.
    ///
    /// `profiles` is either `None` (pure triangular truncation, all weights `1.0`),
    /// `Some((slice, 1))` (single `(trunc + 1)` profile shared across all fields), or
    /// `Some((slice, nfld))` (level-specific profile per field, indexed by `f0 + f`).
    fn le_filter_diagonal_chunk(
        &self,
        fourier_by_lat: &[Vec<Complex64>],
        f0: usize,
        chunk_nfld: usize,
        profiles: Option<(&[f64], usize)>,
    ) -> Vec<Vec<Complex64>> {
        let trunc = self.geometry.trunc;
        let nspec2 = self.geometry.nspec2;
        let stride_w = trunc + 1;
        let use_par = should_parallelize(
            chunk_nfld
                .saturating_mul(nspec2)
                .saturating_mul(self.legendre.ndgnh),
        );

        let compute_m = |s: &mut LeFilterDiagScratch, m: usize| -> Vec<Complex64> {
            let idglu = self.geometry.ndglu[m];
            if idglu == 0 {
                return Vec::new();
            }

            // Fast zero-skip when every active weight for this wavenumber `m` is identically 0
            // and all active Fourier values for `m` are finite (preserving IEEE NaN/Inf).
            if let Some((weights, n_profiles)) = profiles {
                let all_zero = if n_profiles == 1 {
                    weights[m..=trunc].iter().all(|&w| w == 0.0_f64)
                } else {
                    (0..chunk_nfld).all(|f| {
                        let base = (f0 + f) * stride_w;
                        weights[base + m..base + stride_w]
                            .iter()
                            .all(|&w| w == 0.0_f64)
                    })
                };
                if all_zero {
                    let nlat = self.geometry.grid.nlat;
                    let isl_m = self.geometry.lat_starts[m];
                    let m_base = m * chunk_nfld;
                    let all_finite = (0..idglu).all(|j| {
                        let jgl_n = isl_m + j;
                        let jgl_s = nlat - 1 - jgl_n;
                        fourier_by_lat[jgl_n][m_base..m_base + chunk_nfld]
                            .iter()
                            .chain(&fourier_by_lat[jgl_s][m_base..m_base + chunk_nfld])
                            .all(|c| c.re.is_finite() && c.im.is_finite())
                    });
                    if all_finite {
                        return vec![Complex64::new(0.0_f64, 0.0_f64); chunk_nfld * 2 * idglu];
                    }
                }
            }

            let isl = self.geometry.lat_starts[m];
            let n_sym = self.legendre.n_sym_scalar(m);
            let n_asym = self.legendre.n_asym_scalar(m);
            let kifc = if m == 0 { chunk_nfld } else { 2 * chunk_nfld };

            // 1. N/S hemispheric fold weighted by IFS quadrature weights (PRFI2B) with stride-1 reads & writes.
            self.pack_scalar_fourier_to_sym_asym(
                fourier_by_lat,
                m,
                chunk_nfld,
                idglu,
                isl,
                n_asym,
                &mut s.b_sym,
                &mut s.b_asym,
            );

            // 2. LEDIR + in-place diagonal spectral weighting + LEINV while P_sym stays hot in cache.
            let p_sym = self.legendre.sym_blocks[m].as_ref().subcols(0, n_sym);
            matmul(
                s.c_sym.as_mut_sub(n_sym, kifc),
                Accum::Replace,
                p_sym.transpose(),
                s.b_sym.as_ref_sub(kifc, idglu).transpose(),
                1.0_f64,
                Par::Seq,
            );
            if let Some((weights, n_profiles)) = profiles {
                let mut c_sym = s.c_sym.as_mut_sub(n_sym, kifc);
                for k in 0..n_sym {
                    let n = m + 2 * k;
                    if n_profiles == 1 {
                        let wt = weights[n];
                        for col in 0..kifc {
                            c_sym[(k, col)] *= wt;
                        }
                    } else if m == 0 {
                        for f in 0..chunk_nfld {
                            c_sym[(k, f)] *= weights[(f0 + f) * stride_w + n];
                        }
                    } else {
                        for f in 0..chunk_nfld {
                            let wt = weights[(f0 + f) * stride_w + n];
                            c_sym[(k, 2 * f)] *= wt;
                            c_sym[(k, 2 * f + 1)] *= wt;
                        }
                    }
                }
            }
            // Reuse `s.b_sym` as LEINV symmetric output buffer (same element count `idglu * kifc`).
            matmul(
                s.b_sym.as_mut_sub(idglu, kifc),
                Accum::Replace,
                p_sym,
                s.c_sym.as_ref_sub(n_sym, kifc),
                1.0_f64,
                Par::Seq,
            );

            if n_asym > 0 {
                let p_asym = self.legendre.asym_blocks[m].as_ref().subcols(0, n_asym);
                matmul(
                    s.c_asym.as_mut_sub(n_asym, kifc),
                    Accum::Replace,
                    p_asym.transpose(),
                    s.b_asym.as_ref_sub(kifc, idglu).transpose(),
                    1.0_f64,
                    Par::Seq,
                );
                if let Some((weights, n_profiles)) = profiles {
                    let mut c_asym = s.c_asym.as_mut_sub(n_asym, kifc);
                    for k in 0..n_asym {
                        let n = m + 1 + 2 * k;
                        if n_profiles == 1 {
                            let wt = weights[n];
                            for col in 0..kifc {
                                c_asym[(k, col)] *= wt;
                            }
                        } else if m == 0 {
                            for f in 0..chunk_nfld {
                                c_asym[(k, f)] *= weights[(f0 + f) * stride_w + n];
                            }
                        } else {
                            for f in 0..chunk_nfld {
                                let wt = weights[(f0 + f) * stride_w + n];
                                c_asym[(k, 2 * f)] *= wt;
                                c_asym[(k, 2 * f + 1)] *= wt;
                            }
                        }
                    }
                }
                matmul(
                    s.b_asym.as_mut_sub(idglu, kifc),
                    Accum::Replace,
                    p_asym,
                    s.c_asym.as_ref_sub(n_asym, kifc),
                    1.0_f64,
                    Par::Seq,
                );
            }

            // 3. Unfold N/S symmetric + antisymmetric Fourier modes (ASRE1B).
            let out_sym = s.b_sym.as_ref_sub(idglu, kifc);
            let out_asym = if n_asym > 0 {
                Some(s.b_asym.as_ref_sub(idglu, kifc))
            } else {
                None
            };
            assemble_nh_sh_fourier_m(
                m,
                chunk_nfld,
                idglu,
                idglu,
                2 * idglu,
                false,
                Some(out_sym),
                out_asym,
            )
        };

        map_wavenumbers_balanced::<LeFilterDiagScratch, _, _>(trunc, use_par, compute_m)
    }

    /// Execute a fused single-pass diagonal spectral filter (`grid -> spectral weights -> grid`)
    /// writing directly into `out` `(nfld, npoints)` with bounded Fourier scratch (`<= 384 MiB`)
    /// and zero full-3D intermediate spectral array allocation.
    ///
    /// - `profiles = None`: pure triangular spectral truncation at `self.geometry.trunc`.
    /// - `profiles = Some((slice, 1))`: single diagonal profile `slice[0..=trunc]` applied to all fields.
    /// - `profiles = Some((slice, nfld))`: level-specific diagonal profile `slice[f*(trunc+1)..]`
    ///   applied to field `f`.
    pub fn filter_diagonal_into<T: FullposFloat>(
        &self,
        values: &[T],
        nfld: usize,
        profiles: Option<(&[f64], usize)>,
        out: &mut [T],
    ) -> Result<()> {
        let npoints = self.geometry.grid.npoints;
        let stride_w = self.geometry.trunc + 1;
        if values.len() != nfld * npoints {
            return Err(FullposError::dim_mismatch(
                format!("{} grid points ({nfld} x {npoints})", nfld * npoints),
                format!("{} grid points", values.len()),
            ));
        }
        if out.len() != nfld * npoints {
            return Err(FullposError::dim_mismatch(
                format!("{} grid points ({nfld} x {npoints})", nfld * npoints),
                format!("{} grid points", out.len()),
            ));
        }
        if let Some((weights, n_profiles)) = profiles {
            if n_profiles != 1 && n_profiles != nfld {
                return Err(FullposError::InvalidArgument(format!(
                    "filter profile count must be 1 or nfld ({nfld}), got {n_profiles}"
                )));
            }
            if weights.len() != n_profiles * stride_w {
                return Err(FullposError::dim_mismatch(
                    format!(
                        "{} profile weights ({n_profiles} x {stride_w})",
                        n_profiles * stride_w
                    ),
                    format!("{} weights", weights.len()),
                ));
            }
        }
        if nfld == 0 {
            return Ok(());
        }

        let chunk = self.choose_field_chunk(nfld, 2);
        let mut f0 = 0_usize;
        while f0 < nfld {
            let f1 = (f0 + chunk).min(nfld);
            let cnt = f1 - f0;
            let fourier_by_lat = self.ftdir_chunk(&values[f0 * npoints..f1 * npoints], cnt)?;
            let fourier_by_m = self.le_filter_diagonal_chunk(&fourier_by_lat, f0, cnt, profiles);
            drop(fourier_by_lat);
            self.ftinv_from_m_chunk(
                &fourier_by_m,
                0,
                cnt,
                FscMode::None,
                &mut out[f0 * npoints..f1 * npoints],
            )?;
            f0 = f1;
        }
        Ok(())
    }

    /// Allocating wrapper around [`Self::filter_diagonal_into`].
    pub fn filter_diagonal<T: FullposFloat>(
        &self,
        values: &[T],
        nfld: usize,
        profiles: Option<(&[f64], usize)>,
    ) -> Result<Vec<T>> {
        let mut out = vec![T::ZERO; nfld * self.geometry.grid.npoints];
        self.filter_diagonal_into(values, nfld, profiles, &mut out)?;
        Ok(out)
    }

    /// Fused single-pass `LEDIR -> bandpass mask [min_m..=max_m, min_n..=max_n] -> LEINV`
    /// computing ONLY active zonal wavenumbers `m in min_m..=active_max_m` and ONLY the
    /// active symmetric/antisymmetric Legendre degree columns inside `[min_n, max_n]`.
    fn le_filter_bandpass_chunk(
        &self,
        fourier_by_lat: &[Vec<Complex64>],
        chunk_nfld: usize,
        min_m: usize,
        active_max_m: usize,
        min_n: usize,
        max_n: usize,
    ) -> Vec<Vec<Complex64>> {
        debug_assert!(min_m <= active_max_m);
        let nlat = self.geometry.grid.nlat;
        let n_active_m = active_max_m - min_m + 1;
        let band_n = max_n - min_n + 1;
        let use_par = should_parallelize(
            chunk_nfld
                .saturating_mul(n_active_m)
                .saturating_mul(band_n)
                .saturating_mul(self.legendre.ndgnh),
        );

        let compute_m = |s: &mut LeFilterDiagScratch, idx: usize| -> Vec<Complex64> {
            let m = min_m + idx;
            let idglu = self.geometry.ndglu[m];
            if idglu == 0 {
                return Vec::new();
            }
            let isl = self.geometry.lat_starts[m];
            let n_sym = self.legendre.n_sym_scalar(m);
            let n_asym = self.legendre.n_asym_scalar(m);

            // Active symmetric degree slice `n = m + 2 * k` inside `[min_n, max_n]`.
            let k_sym_lo = min_n.saturating_sub(m).div_ceil(2);
            let k_sym_hi = ((max_n - m) / 2 + 1).min(n_sym);
            let sym_cnt = k_sym_hi.saturating_sub(k_sym_lo);

            // Active antisymmetric degree slice `n = m + 1 + 2 * k` inside `[min_n, max_n]`.
            let (k_asym_lo, asym_cnt) = if max_n > m && n_asym > 0 {
                let lo = min_n.saturating_sub(m + 1).div_ceil(2);
                let hi = ((max_n - m - 1) / 2 + 1).min(n_asym);
                (lo, hi.saturating_sub(lo))
            } else {
                (0, 0)
            };

            if sym_cnt == 0 && asym_cnt == 0 {
                return Vec::new();
            }

            let kifc = if m == 0 { chunk_nfld } else { 2 * chunk_nfld };

            // 1. N/S hemispheric fold weighted by IFS quadrature weights (only active parities).
            {
                let mut b_sym_t = if sym_cnt > 0 {
                    Some(s.b_sym.as_mut_sub(kifc, idglu))
                } else {
                    None
                };
                let mut b_asym_t = if asym_cnt > 0 {
                    Some(s.b_asym.as_mut_sub(kifc, idglu))
                } else {
                    None
                };
                let m_base = m * chunk_nfld;

                for j in 0..idglu {
                    let jgl_n = isl + j;
                    let jgl_s = nlat - 1 - jgl_n;
                    let w = self.quadrature.weights[jgl_n];
                    let fn_m = &fourier_by_lat[jgl_n][m_base..m_base + chunk_nfld];
                    let fs_m = &fourier_by_lat[jgl_s][m_base..m_base + chunk_nfld];

                    if m == 0 {
                        for f in 0..chunk_nfld {
                            let fn_r = fn_m[f].re;
                            let fs_r = fs_m[f].re;
                            if let Some(bs) = b_sym_t.as_mut() {
                                bs[(f, j)] = (fn_r + fs_r) * w;
                            }
                            if let Some(ba) = b_asym_t.as_mut() {
                                ba[(f, j)] = (fn_r - fs_r) * w;
                            }
                        }
                    } else {
                        for f in 0..chunk_nfld {
                            let fn_c = fn_m[f];
                            let fs_c = fs_m[f];
                            if let Some(bs) = b_sym_t.as_mut() {
                                bs[(2 * f, j)] = (fn_c.re + fs_c.re) * w;
                                bs[(2 * f + 1, j)] = (fn_c.im + fs_c.im) * w;
                            }
                            if let Some(ba) = b_asym_t.as_mut() {
                                ba[(2 * f, j)] = (fn_c.re - fs_c.re) * w;
                                ba[(2 * f + 1, j)] = (fn_c.im - fs_c.im) * w;
                            }
                        }
                    }
                }
            }

            // 2. Band-restricted LEDIR + LEINV DGEMMs using only active Legendre columns.
            if sym_cnt > 0 {
                let p_sym = self.legendre.sym_blocks[m]
                    .as_ref()
                    .subcols(k_sym_lo, sym_cnt);
                matmul(
                    s.c_sym.as_mut_sub(sym_cnt, kifc),
                    Accum::Replace,
                    p_sym.transpose(),
                    s.b_sym.as_ref_sub(kifc, idglu).transpose(),
                    1.0_f64,
                    Par::Seq,
                );
                matmul(
                    s.b_sym.as_mut_sub(idglu, kifc),
                    Accum::Replace,
                    p_sym,
                    s.c_sym.as_ref_sub(sym_cnt, kifc),
                    1.0_f64,
                    Par::Seq,
                );
            }
            if asym_cnt > 0 {
                let p_asym = self.legendre.asym_blocks[m]
                    .as_ref()
                    .subcols(k_asym_lo, asym_cnt);
                matmul(
                    s.c_asym.as_mut_sub(asym_cnt, kifc),
                    Accum::Replace,
                    p_asym.transpose(),
                    s.b_asym.as_ref_sub(kifc, idglu).transpose(),
                    1.0_f64,
                    Par::Seq,
                );
                matmul(
                    s.b_asym.as_mut_sub(idglu, kifc),
                    Accum::Replace,
                    p_asym,
                    s.c_asym.as_ref_sub(asym_cnt, kifc),
                    1.0_f64,
                    Par::Seq,
                );
            }

            // 3. Unfold N/S symmetric + antisymmetric Fourier modes.
            let out_sym = if sym_cnt > 0 {
                Some(s.b_sym.as_ref_sub(idglu, kifc))
            } else {
                None
            };
            let out_asym = if asym_cnt > 0 {
                Some(s.b_asym.as_ref_sub(idglu, kifc))
            } else {
                None
            };

            assemble_nh_sh_fourier_m(
                m,
                chunk_nfld,
                idglu,
                idglu,
                2 * idglu,
                false,
                out_sym,
                out_asym,
            )
        };

        map_wavenumbers_balanced::<LeFilterDiagScratch, _, _>(n_active_m - 1, use_par, compute_m)
    }

    /// Sparse-band `FTINV` gathering only active zonal wavenumbers `m in min_m..=active_max_m`
    /// from `fourier_by_m` (indexed by `m - min_m`), skipping inverse FFTs on polar rings whose
    /// `nmen[jgl] < min_m`.
    fn ftinv_from_m_chunk_bandpass<T: FullposFloat>(
        &self,
        fourier_by_m: &[Vec<Complex64>],
        chunk_nfld: usize,
        min_m: usize,
        active_max_m: usize,
        out_gp: &mut [T],
    ) -> Result<()> {
        if chunk_nfld == 0 {
            return Ok(());
        }
        let trunc = self.geometry.trunc;
        if min_m == 0 && active_max_m == trunc {
            return self.ftinv_from_m_chunk(fourier_by_m, 0, chunk_nfld, FscMode::None, out_gp);
        }

        let grid = &self.geometry.grid;
        let nlat = grid.nlat;
        let ndgnh = self.legendre.ndgnh;
        let npoints = grid.npoints;
        let use_par = should_parallelize(chunk_nfld.saturating_mul(npoints));

        let synth_ring = |f: usize,
                          jgl: usize,
                          ring_out: &mut [T],
                          spec_buf: &mut Vec<Complex64>,
                          fft_scratch: &mut Vec<Complex64>,
                          ring_f64: &mut Vec<f64>|
         -> Result<()> {
            let nloen = grid.nloen[jgl];
            let spec_len = nloen / 2 + 1;
            let fill_len = (self.geometry.nmen[jgl] + 1).min(spec_len);
            let m_end = (active_max_m + 1).min(fill_len);
            if min_m >= m_end {
                ring_out.fill(T::ZERO);
                return Ok(());
            }

            if spec_buf.len() < spec_len {
                spec_buf.resize(spec_len, Complex64::new(0.0_f64, 0.0_f64));
            }
            let spec_slice = &mut spec_buf[..spec_len];
            spec_slice.fill(Complex64::new(0.0_f64, 0.0_f64));

            let is_south = jgl >= ndgnh;
            let nh_idx = if is_south { nlat - 1 - jgl } else { jgl };
            for (m, slot) in (min_m..m_end).zip(&mut spec_slice[min_m..m_end]) {
                let fm = &fourier_by_m[m - min_m];
                if fm.is_empty() {
                    continue;
                }
                let idglu = self.geometry.ndglu[m];
                let isl = self.geometry.lat_starts[m];
                let j_local = nh_idx - isl;
                let row = if is_south { idglu + j_local } else { j_local };
                *slot = fm[f * 2 * idglu + row];
            }

            if ring_f64.len() < nloen {
                ring_f64.resize(nloen, 0.0_f64);
            }
            let ring_slice = &mut ring_f64[..nloen];
            self.fft
                .inverse_ring_from_spec_lat(jgl, spec_slice, fft_scratch, ring_slice)?;
            for (dst, &src) in ring_out.iter_mut().zip(ring_slice.iter()) {
                *dst = T::from_f64(src);
            }
            Ok(())
        };

        if !use_par {
            let (mut spec_buf, mut fft_scratch, mut ring_f64) =
                (Vec::new(), Vec::new(), Vec::new());
            for (f, field_out) in out_gp.chunks_exact_mut(npoints).enumerate() {
                for jgl in 0..nlat {
                    let row_start = grid.row_offsets[jgl];
                    let nloen = grid.nloen[jgl];
                    synth_ring(
                        f,
                        jgl,
                        &mut field_out[row_start..row_start + nloen],
                        &mut spec_buf,
                        &mut fft_scratch,
                        &mut ring_f64,
                    )?;
                }
            }
            return Ok(());
        }

        if chunk_nfld >= 2 * fullpos_core::active_rayon_threads() {
            return try_par_chunks_mut_with_scratch(
                out_gp,
                npoints,
                true,
                || (Vec::new(), Vec::new(), Vec::new()),
                |start, field_out, (spec_buf, fft_scratch, ring_f64)| {
                    let f = start / npoints;
                    for jgl in 0..nlat {
                        let row_start = grid.row_offsets[jgl];
                        let nloen = grid.nloen[jgl];
                        synth_ring(
                            f,
                            jgl,
                            &mut field_out[row_start..row_start + nloen],
                            spec_buf,
                            fft_scratch,
                            ring_f64,
                        )?;
                    }
                    Ok(())
                },
            );
        }

        let mut rings: Vec<(usize, usize, &mut [T])> =
            Vec::with_capacity(chunk_nfld.saturating_mul(nlat));
        for (f, field_buf) in out_gp.chunks_exact_mut(npoints).enumerate() {
            let mut rest = field_buf;
            for (jgl, &nloen) in grid.nloen.iter().enumerate() {
                let (head, tail) = rest.split_at_mut(nloen);
                rings.push((f, jgl, head));
                rest = tail;
            }
        }
        try_par_for_each_vec_with_scratch(
            rings,
            true,
            || (Vec::new(), Vec::new(), Vec::new()),
            |(f, jgl, ring_out), (spec_buf, fft_scratch, ring_f64)| {
                synth_ring(f, jgl, ring_out, spec_buf, fft_scratch, ring_f64)
            },
        )
    }

    /// Execute a fused single-pass ECMWF MIR `Bandpass` spectral filter
    /// (`min_m <= m <= max_m && min_n <= n <= max_n`) directly on grid values
    /// `(nfld, npoints)`, writing into `out`.
    ///
    /// Skips zonal wavenumbers outside `[min_m, min(max_m, max_n)]` and inactive
    /// Legendre columns outside `[min_n, max_n]`, bounding Fourier scratch without
    /// allocating full-3D spectral buffers. Returns zeroed output when `min_m > max_n`.
    #[allow(clippy::too_many_arguments)]
    pub fn filter_bandpass_into<T: FullposFloat>(
        &self,
        values: &[T],
        nfld: usize,
        min_m: usize,
        max_m: usize,
        min_n: usize,
        max_n: usize,
        out: &mut [T],
    ) -> Result<()> {
        let trunc = self.geometry.trunc;
        validate_bandpass_bounds(trunc, min_m, max_m, min_n, max_n)?;
        let npoints = self.geometry.grid.npoints;
        let total = nfld.checked_mul(npoints).ok_or_else(|| {
            FullposError::InvalidArgument("grid buffer size overflow".to_string())
        })?;
        if values.len() != total {
            return Err(FullposError::dim_mismatch(
                format!("{total} grid points ({nfld} x {npoints})"),
                format!("{} grid points", values.len()),
            ));
        }
        if out.len() != total {
            return Err(FullposError::dim_mismatch(
                format!("{total} grid points ({nfld} x {npoints})"),
                format!("{} grid points", out.len()),
            ));
        }
        if nfld == 0 {
            return Ok(());
        }

        let active_max_m = max_m.min(max_n);
        if min_m > active_max_m {
            for f in 0..nfld {
                let start = f * npoints;
                let end = start + npoints;
                let fill_val = if values[start..end].iter().any(|v| !v.to_f64().is_finite()) {
                    T::from_f64(f64::NAN)
                } else {
                    T::ZERO
                };
                out[start..end].fill(fill_val);
            }
            return Ok(());
        }

        let chunk = self.choose_field_chunk(nfld, 2);
        let mut f0 = 0_usize;
        while f0 < nfld {
            let f1 = (f0 + chunk).min(nfld);
            let cnt = f1 - f0;
            let fourier_by_lat = self.ftdir_chunk(&values[f0 * npoints..f1 * npoints], cnt)?;
            let fourier_by_m = self.le_filter_bandpass_chunk(
                &fourier_by_lat,
                cnt,
                min_m,
                active_max_m,
                min_n,
                max_n,
            );
            drop(fourier_by_lat);
            self.ftinv_from_m_chunk_bandpass(
                &fourier_by_m,
                cnt,
                min_m,
                active_max_m,
                &mut out[f0 * npoints..f1 * npoints],
            )?;
            // Ensure non-finite input fields propagate NaN globally even when
            // min_m > nmen[jgl] skips polar rings in sparse ftinv.
            for f_loc in 0..cnt {
                let start = (f0 + f_loc) * npoints;
                let end = start + npoints;
                if values[start..end].iter().any(|v| !v.to_f64().is_finite()) {
                    out[start..end].fill(T::from_f64(f64::NAN));
                }
            }
            f0 = f1;
        }
        Ok(())
    }

    /// Allocating wrapper around [`Self::filter_bandpass_into`].
    pub fn filter_bandpass<T: FullposFloat>(
        &self,
        values: &[T],
        nfld: usize,
        min_m: usize,
        max_m: usize,
        min_n: usize,
        max_n: usize,
    ) -> Result<Vec<T>> {
        let trunc = self.geometry.trunc;
        validate_bandpass_bounds(trunc, min_m, max_m, min_n, max_n)?;
        let npoints = self.geometry.grid.npoints;
        let total = nfld.checked_mul(npoints).ok_or_else(|| {
            FullposError::InvalidArgument("grid buffer size overflow".to_string())
        })?;
        if values.len() != total {
            return Err(FullposError::dim_mismatch(
                format!("{total} grid points ({nfld} x {npoints})"),
                format!("{} grid points", values.len()),
            ));
        }
        if nfld == 0 {
            return Ok(Vec::new());
        }
        let mut out = vec![T::ZERO; total];
        self.filter_bandpass_into(values, nfld, min_m, max_m, min_n, max_n, &mut out)?;
        Ok(out)
    }

    /// Fused single-pass `LEDIR -> stretched block matrix F^(m) -> LEINV` per wavenumber `m`.
    fn le_filter_stretched_chunk(
        &self,
        fourier_by_lat: &[Vec<Complex64>],
        chunk_nfld: usize,
        filter: StretchedBlockSource<'_>,
    ) -> Vec<Vec<Complex64>> {
        let trunc = self.geometry.trunc;
        let nspec2 = self.geometry.nspec2;
        let use_par = should_parallelize(
            chunk_nfld
                .saturating_mul(nspec2)
                .saturating_mul(self.legendre.ndgnh),
        );

        let compute_m = |s: &mut LeFilterStretchedScratch, m: usize| -> Vec<Complex64> {
            let idglu = self.geometry.ndglu[m];
            if idglu == 0 {
                return Vec::new();
            }
            let isl = self.geometry.lat_starts[m];
            let n_sym = self.legendre.n_sym_scalar(m);
            let n_asym = self.legendre.n_asym_scalar(m);
            let n_deg = trunc + 1 - m;
            let kifc = if m == 0 { chunk_nfld } else { 2 * chunk_nfld };

            self.pack_scalar_fourier_to_sym_asym(
                fourier_by_lat,
                m,
                chunk_nfld,
                idglu,
                isl,
                n_asym,
                &mut s.b_sym,
                &mut s.b_asym,
            );

            // 1. LEDIR -> c_sym, c_asym
            self.legendre_direct_scalar_blocks(
                m,
                idglu,
                kifc,
                n_sym,
                n_asym,
                &s.b_sym,
                &s.b_asym,
                &mut s.c_sym,
                &mut s.c_asym,
            );

            // 2. Interleave (c_sym, c_asym) -> x_m(n_deg, kifc), apply y_m = F^(m) * x_m, split back.
            {
                let c_sym = s.c_sym.as_ref_sub(n_sym, kifc);
                let c_asym = if n_asym > 0 {
                    Some(s.c_asym.as_ref_sub(n_asym, kifc))
                } else {
                    None
                };
                let mut x_m = s.x_m.as_mut_sub(n_deg, kifc);
                for k in 0..n_sym {
                    let row = 2 * k;
                    for col in 0..kifc {
                        x_m[(row, col)] = c_sym[(k, col)];
                    }
                }
                if let Some(ca) = c_asym {
                    for k in 0..n_asym {
                        let row = 2 * k + 1;
                        for col in 0..kifc {
                            x_m[(row, col)] = ca[(k, col)];
                        }
                    }
                }
            }
            matmul(
                s.y_m.as_mut_sub(n_deg, kifc),
                Accum::Replace,
                filter.block(m),
                s.x_m.as_ref_sub(n_deg, kifc),
                1.0_f64,
                Par::Seq,
            );
            {
                let y_m = s.y_m.as_ref_sub(n_deg, kifc);
                let mut c_sym = s.c_sym.as_mut_sub(n_sym, kifc);
                for k in 0..n_sym {
                    let row = 2 * k;
                    for col in 0..kifc {
                        c_sym[(k, col)] = y_m[(row, col)];
                    }
                }
                if n_asym > 0 {
                    let mut c_asym = s.c_asym.as_mut_sub(n_asym, kifc);
                    for k in 0..n_asym {
                        let row = 2 * k + 1;
                        for col in 0..kifc {
                            c_asym[(k, col)] = y_m[(row, col)];
                        }
                    }
                }
            }

            // 3. LEINV with cache-hot P_sym, P_asym reusing b_sym, b_asym.
            let p_sym = self.legendre.sym_blocks[m].as_ref().subcols(0, n_sym);
            matmul(
                s.b_sym.as_mut_sub(idglu, kifc),
                Accum::Replace,
                p_sym,
                s.c_sym.as_ref_sub(n_sym, kifc),
                1.0_f64,
                Par::Seq,
            );
            if n_asym > 0 {
                let p_asym = self.legendre.asym_blocks[m].as_ref().subcols(0, n_asym);
                matmul(
                    s.b_asym.as_mut_sub(idglu, kifc),
                    Accum::Replace,
                    p_asym,
                    s.c_asym.as_ref_sub(n_asym, kifc),
                    1.0_f64,
                    Par::Seq,
                );
            }

            let out_sym = s.b_sym.as_ref_sub(idglu, kifc);
            let out_asym = if n_asym > 0 {
                Some(s.b_asym.as_ref_sub(idglu, kifc))
            } else {
                None
            };
            assemble_nh_sh_fourier_m(
                m,
                chunk_nfld,
                idglu,
                idglu,
                2 * idglu,
                false,
                Some(out_sym),
                out_asym,
            )
        };

        map_wavenumbers_balanced::<LeFilterStretchedScratch, _, _>(trunc, use_par, compute_m)
    }

    fn filter_stretched_source_into<T: FullposFloat>(
        &self,
        values: &[T],
        nfld: usize,
        filter: StretchedBlockSource<'_>,
        out: &mut [T],
    ) -> Result<()> {
        let filter_nsmax = filter.nsmax();
        if filter_nsmax != self.geometry.trunc {
            return Err(FullposError::InvalidArgument(format!(
                "stretched filter truncation T{} differs from spectral plan truncation T{}",
                filter_nsmax, self.geometry.trunc
            )));
        }
        let npoints = self.geometry.grid.npoints;
        if values.len() != nfld * npoints {
            return Err(FullposError::dim_mismatch(
                format!("{} grid points ({nfld} x {npoints})", nfld * npoints),
                format!("{} grid points", values.len()),
            ));
        }
        if out.len() != nfld * npoints {
            return Err(FullposError::dim_mismatch(
                format!("{} grid points ({nfld} x {npoints})", nfld * npoints),
                format!("{} grid points", out.len()),
            ));
        }
        if nfld == 0 {
            return Ok(());
        }

        let chunk = self.choose_field_chunk(nfld, 2);
        let mut f0 = 0_usize;
        while f0 < nfld {
            let f1 = (f0 + chunk).min(nfld);
            let cnt = f1 - f0;
            let fourier_by_lat = self.ftdir_chunk(&values[f0 * npoints..f1 * npoints], cnt)?;
            let fourier_by_m = self.le_filter_stretched_chunk(&fourier_by_lat, cnt, filter);
            drop(fourier_by_lat);
            self.ftinv_from_m_chunk(
                &fourier_by_m,
                0,
                cnt,
                FscMode::None,
                &mut out[f0 * npoints..f1 * npoints],
            )?;
            f0 = f1;
        }
        Ok(())
    }

    /// Execute a fused single-pass stretched-geometry spectral filter (`grid -> F^(m) -> grid`)
    /// writing `(nfld, npoints)` into `out`.
    ///
    /// Applies each per-wavenumber block matrix `filter.blocks[m]` (`SPOS`) directly
    /// between `LEDIR` and `LEINV` while Legendre blocks remain cache-hot, requiring
    /// `filter.nsmax == self.geometry.trunc`.
    pub fn filter_stretched_into<T: FullposFloat>(
        &self,
        values: &[T],
        nfld: usize,
        filter: &StretchedFilterMatrix,
        out: &mut [T],
    ) -> Result<()> {
        self.filter_stretched_source_into(values, nfld, StretchedBlockSource::Owned(filter), out)
    }

    /// Execute a fused single-pass stretched-geometry spectral filter (`grid -> F^(m) -> grid`)
    /// directly from a borrowed flat row-major `packed` filter slice without unpacking into
    /// owned per-wavenumber matrices.
    pub fn filter_stretched_packed_into<T: FullposFloat>(
        &self,
        values: &[T],
        nfld: usize,
        nsmax: usize,
        packed: &[f64],
        out: &mut [T],
    ) -> Result<()> {
        validate_packed_blocks(nsmax, packed)?;
        let offsets = stretched_block_offsets(nsmax);
        self.filter_stretched_source_into(
            values,
            nfld,
            StretchedBlockSource::Packed {
                nsmax,
                packed,
                offsets: &offsets,
            },
            out,
        )
    }

    /// Allocating wrapper around [`Self::filter_stretched_packed_into`].
    pub fn filter_stretched_packed<T: FullposFloat>(
        &self,
        values: &[T],
        nfld: usize,
        nsmax: usize,
        packed: &[f64],
    ) -> Result<Vec<T>> {
        let mut out = vec![T::ZERO; nfld * self.geometry.grid.npoints];
        self.filter_stretched_packed_into(values, nfld, nsmax, packed, &mut out)?;
        Ok(out)
    }

    /// Allocating wrapper around [`Self::filter_stretched_into`].
    pub fn filter_stretched<T: FullposFloat>(
        &self,
        values: &[T],
        nfld: usize,
        filter: &StretchedFilterMatrix,
    ) -> Result<Vec<T>> {
        let mut out = vec![T::ZERO; nfld * self.geometry.grid.npoints];
        self.filter_stretched_into(values, nfld, filter, &mut out)?;
        Ok(out)
    }

    /// Pooled concrete-`f64` inverse wind synthesis from spectral `(vorticity, divergence)`
    /// `(nvordiv, nspec2)` writing separate grid-point `(out_u, out_v)` buffers `(nvordiv, npoints)`.
    ///
    /// Executes `VDTUV` up to degree `trunc + 1` (coupling `n` and `n +/- 1`),
    /// hemispheric `LEINV`, and fused `FSC` (`1 / (RA * cos(lat))`) + `FTINV` in
    /// bounded field chunks reusing `ws`.
    pub fn vordiv_synthesis_into_with_workspace(
        &self,
        vorticity: FloatSliceRef<'_>,
        divergence: FloatSliceRef<'_>,
        nvordiv: usize,
        mut out_u: FloatSliceMut<'_>,
        mut out_v: FloatSliceMut<'_>,
        ws: &mut SpectralWorkspace,
    ) -> Result<()> {
        let nspec2 = self.geometry.nspec2;
        let npoints = self.geometry.grid.npoints;

        let expected_spec = nvordiv.checked_mul(nspec2).ok_or_else(|| {
            FullposError::InvalidArgument(format!(
                "spectral buffer length ({nvordiv} x {nspec2}) overflows usize"
            ))
        })?;
        let expected_uv_half = nvordiv.checked_mul(npoints).ok_or_else(|| {
            FullposError::InvalidArgument(format!(
                "wind field length ({nvordiv} x {npoints}) overflows usize"
            ))
        })?;

        if !matches!(
            (vorticity, divergence),
            (FloatSliceRef::F32(_), FloatSliceRef::F32(_))
                | (FloatSliceRef::F64(_), FloatSliceRef::F64(_))
        ) {
            return Err(FullposError::InvalidArgument(
                "vorticity and divergence must share matching float precision".to_string(),
            ));
        }
        if vorticity.len() != expected_spec || divergence.len() != expected_spec {
            return Err(FullposError::dim_mismatch(
                format!("{expected_spec} spectral values per vorticity/divergence"),
                format!("vor={}, div={}", vorticity.len(), divergence.len()),
            ));
        }
        if out_u.len() != expected_uv_half || out_v.len() != expected_uv_half {
            return Err(FullposError::dim_mismatch(
                format!("{expected_uv_half} output wind points per component"),
                format!("u={}, v={}", out_u.len(), out_v.len()),
            ));
        }
        if nvordiv == 0 {
            return Ok(());
        }

        let pair_chunk = self.choose_field_chunk(nvordiv, 2);
        let mut p0 = 0_usize;
        while p0 < nvordiv {
            let p1 = (p0 + pair_chunk).min(nvordiv);
            let cnt = p1 - p0;
            self.vordiv_leinv_chunk_flat(
                vorticity.subslice(p0 * nspec2, p1 * nspec2),
                divergence.subslice(p0 * nspec2, p1 * nspec2),
                cnt,
                &mut ws.fourier_by_m,
                &mut ws.vordiv_pool,
            )?;
            let (data, offsets) = ws.fourier_by_m.as_parts();
            let source = FourierByM::Flat { data, offsets };
            let mut targets = [
                FtinvTargetBuf {
                    source,
                    field_offset: 0,
                    fsc_mode: FscMode::ScaleRacthe,
                    gm_power: 0,
                    out_gp: out_u.subslice_mut(p0 * npoints, p1 * npoints),
                },
                FtinvTargetBuf {
                    source,
                    field_offset: cnt,
                    fsc_mode: FscMode::ScaleRacthe,
                    gm_power: 0,
                    out_gp: out_v.subslice_mut(p0 * npoints, p1 * npoints),
                },
            ];
            dispatch_pooled_ftinv(
                self,
                &mut targets,
                cnt,
                MapFactor::Uniform,
                Some(&mut ws.ftinv_pool),
            )?;
            p0 = p1;
        }
        Ok(())
    }

    /// Fused pooled concrete-`f64` inverse transform synthesizing scalar fields and
    /// `(vorticity, divergence) -> (u, v)` winds in a single wavenumber sweep and a single
    /// multi-target inverse FFT pass.
    #[allow(clippy::too_many_arguments)]
    pub fn inv_trans_scalar_wind_into_with_workspace(
        &self,
        scalars: FloatSliceRef<'_>,
        n_scalars: usize,
        vorticity: FloatSliceRef<'_>,
        divergence: FloatSliceRef<'_>,
        n_winds: usize,
        mut out_scalars: FloatSliceMut<'_>,
        mut out_u: FloatSliceMut<'_>,
        mut out_v: FloatSliceMut<'_>,
        ws: &mut SpectralWorkspace,
    ) -> Result<()> {
        let nspec2 = self.geometry.nspec2;
        let npoints = self.geometry.grid.npoints;

        let expected_scalar_spec = n_scalars.checked_mul(nspec2).ok_or_else(|| {
            FullposError::InvalidArgument(format!(
                "scalar spectral buffer length ({n_scalars} x {nspec2}) overflows usize"
            ))
        })?;
        let expected_scalar_gp = n_scalars.checked_mul(npoints).ok_or_else(|| {
            FullposError::InvalidArgument(format!(
                "scalar grid buffer length ({n_scalars} x {npoints}) overflows usize"
            ))
        })?;
        let expected_wind_spec = n_winds.checked_mul(nspec2).ok_or_else(|| {
            FullposError::InvalidArgument(format!(
                "wind spectral buffer length ({n_winds} x {nspec2}) overflows usize"
            ))
        })?;
        let expected_wind_gp = n_winds.checked_mul(npoints).ok_or_else(|| {
            FullposError::InvalidArgument(format!(
                "wind grid buffer length ({n_winds} x {npoints}) overflows usize"
            ))
        })?;

        if scalars.len() != expected_scalar_spec {
            return Err(FullposError::dim_mismatch(
                format!("{expected_scalar_spec} scalar spectral values ({n_scalars} x {nspec2})"),
                format!("{} scalar spectral values", scalars.len()),
            ));
        }
        if out_scalars.len() != expected_scalar_gp {
            return Err(FullposError::dim_mismatch(
                format!("{expected_scalar_gp} scalar grid points ({n_scalars} x {npoints})"),
                format!("{} scalar grid points", out_scalars.len()),
            ));
        }
        if !matches!(
            (vorticity, divergence),
            (FloatSliceRef::F32(_), FloatSliceRef::F32(_))
                | (FloatSliceRef::F64(_), FloatSliceRef::F64(_))
        ) {
            return Err(FullposError::InvalidArgument(
                "vorticity and divergence must share matching float precision".to_string(),
            ));
        }
        if vorticity.len() != expected_wind_spec || divergence.len() != expected_wind_spec {
            return Err(FullposError::dim_mismatch(
                format!("{expected_wind_spec} wind spectral values per component"),
                format!("vor={}, div={}", vorticity.len(), divergence.len()),
            ));
        }
        if out_u.len() != expected_wind_gp || out_v.len() != expected_wind_gp {
            return Err(FullposError::dim_mismatch(
                format!("{expected_wind_gp} wind grid points per component"),
                format!("u={}, v={}", out_u.len(), out_v.len()),
            ));
        }

        let paired = n_scalars.min(n_winds);
        if paired > 0 {
            let chunk = self.choose_field_chunk(paired, 3);
            let mut p0 = 0_usize;
            while p0 < paired {
                let p1 = (p0 + chunk).min(paired);
                let cnt = p1 - p0;
                self.scalar_wind_leinv_chunk_flat(
                    scalars.subslice(p0 * nspec2, p1 * nspec2),
                    vorticity.subslice(p0 * nspec2, p1 * nspec2),
                    divergence.subslice(p0 * nspec2, p1 * nspec2),
                    cnt,
                    &mut ws.fourier_by_m,
                    &mut ws.vordiv_pool,
                )?;
                let (data, offsets) = ws.fourier_by_m.as_parts();
                let source = FourierByM::Flat { data, offsets };
                let mut targets = [
                    FtinvTargetBuf {
                        source,
                        field_offset: 0,
                        fsc_mode: FscMode::None,
                        gm_power: 0,
                        out_gp: out_scalars.subslice_mut(p0 * npoints, p1 * npoints),
                    },
                    FtinvTargetBuf {
                        source,
                        field_offset: cnt,
                        fsc_mode: FscMode::ScaleRacthe,
                        gm_power: 0,
                        out_gp: out_u.subslice_mut(p0 * npoints, p1 * npoints),
                    },
                    FtinvTargetBuf {
                        source,
                        field_offset: 2 * cnt,
                        fsc_mode: FscMode::ScaleRacthe,
                        gm_power: 0,
                        out_gp: out_v.subslice_mut(p0 * npoints, p1 * npoints),
                    },
                ];
                dispatch_pooled_ftinv(
                    self,
                    &mut targets,
                    cnt,
                    MapFactor::Uniform,
                    Some(&mut ws.ftinv_pool),
                )?;
                p0 = p1;
            }
        }

        if n_scalars > paired {
            self.synthesis_into_with_workspace(
                scalars.subslice(paired * nspec2, n_scalars * nspec2),
                n_scalars - paired,
                out_scalars.subslice_mut(paired * npoints, n_scalars * npoints),
                ws,
            )?;
        }
        if n_winds > paired {
            self.vordiv_synthesis_into_with_workspace(
                vorticity.subslice(paired * nspec2, n_winds * nspec2),
                divergence.subslice(paired * nspec2, n_winds * nspec2),
                n_winds - paired,
                out_u.subslice_mut(paired * npoints, n_winds * npoints),
                out_v.subslice_mut(paired * npoints, n_winds * npoints),
                ws,
            )?;
        }
        Ok(())
    }

    /// Concrete non-generic fused scalar+wind inverse transform allocating a transient
    /// [`SpectralWorkspace`] per call.
    #[allow(clippy::too_many_arguments)]
    pub fn inv_trans_scalar_wind_into(
        &self,
        scalars: FloatSliceRef<'_>,
        n_scalars: usize,
        vorticity: FloatSliceRef<'_>,
        divergence: FloatSliceRef<'_>,
        n_winds: usize,
        out_scalars: FloatSliceMut<'_>,
        out_u: FloatSliceMut<'_>,
        out_v: FloatSliceMut<'_>,
    ) -> Result<()> {
        let mut ws = SpectralWorkspace::new();
        self.inv_trans_scalar_wind_into_with_workspace(
            scalars,
            n_scalars,
            vorticity,
            divergence,
            n_winds,
            out_scalars,
            out_u,
            out_v,
            &mut ws,
        )
    }

    /// Inverse wind synthesis from spectral `(vorticity, divergence)` `(nvordiv, nspec2)`
    /// to stacked grid winds `(u, v)` of layout `(2 * nvordiv, npoints)` in `out_uv`.
    ///
    /// Executes `VDTUV` up to degree `trunc + 1` (coupling `n` and `n +/- 1`),
    /// hemispheric `LEINV`, and fused `FSC` (`1 / (RA * cos(lat))`) + `FTINV` in
    /// bounded field chunks. The first `nvordiv * npoints` slice receives zonal
    /// wind `u` (positive eastward) and the second receives meridional wind `v`
    /// (positive northward).
    pub fn vordiv_synthesis_into<T: FullposFloat>(
        &self,
        vorticity: &[T],
        divergence: &[T],
        nvordiv: usize,
        out_uv: &mut [T],
    ) -> Result<()> {
        let npoints = self.geometry.grid.npoints;
        let expected_uv_half = nvordiv.checked_mul(npoints).ok_or_else(|| {
            FullposError::InvalidArgument(format!(
                "wind field length ({nvordiv} x {npoints}) overflows usize"
            ))
        })?;
        let expected_uv = expected_uv_half.checked_mul(2).ok_or_else(|| {
            FullposError::InvalidArgument(format!(
                "output wind buffer length (2 x {nvordiv} x {npoints}) overflows usize"
            ))
        })?;
        if out_uv.len() != expected_uv {
            return Err(FullposError::dim_mismatch(
                format!("{expected_uv} output wind points"),
                format!("{} output wind points", out_uv.len()),
            ));
        }
        let (out_u_all, out_v_all) = out_uv.split_at_mut(expected_uv_half);
        let mut ws = SpectralWorkspace::new();
        self.vordiv_synthesis_into_with_workspace(
            T::as_float_slice(vorticity),
            T::as_float_slice(divergence),
            nvordiv,
            T::as_float_slice_mut(out_u_all),
            T::as_float_slice_mut(out_v_all),
            &mut ws,
        )
    }

    /// Allocating wrapper around [`Self::vordiv_synthesis_into`].
    pub fn vordiv_synthesis<T: FullposFloat>(
        &self,
        vorticity: &[T],
        divergence: &[T],
        nvordiv: usize,
    ) -> Result<Vec<T>> {
        let expected_uv = nvordiv
            .checked_mul(self.geometry.grid.npoints)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| {
                FullposError::InvalidArgument(format!(
                    "output wind buffer length (2 x {nvordiv} x {}) overflows usize",
                    self.geometry.grid.npoints
                ))
            })?;
        let mut out = vec![T::ZERO; expected_uv];
        self.vordiv_synthesis_into(vorticity, divergence, nvordiv, &mut out)?;
        Ok(out)
    }

    /// Diagnose grid-point `(vorticity, divergence, scalar_ns, scalar_ew)` from grid
    /// `(u, v, scalars)` in a single bounded-chunk `FTDIR -> LEDIR -> UVTVD/SPNSDE ->
    /// LEINV -> FSC/FTINV` sweep.
    ///
    /// Outputs follow positive-cyclonic NH vorticity (`zeta = k_hat . (nabla x u)`),
    /// `div = nabla . u`, northward scalar gradient `scalar_ns = (1 / RA) dS/d(lat)`,
    /// and eastward scalar gradient `scalar_ew = (1 / (RA * cos(lat))) dS/d(lon)`.
    #[allow(clippy::too_many_arguments)]
    pub fn vector_scalar_diagnostics_into<T: FullposFloat>(
        &self,
        u: &[T],
        v: &[T],
        scalars: &[T],
        nvordiv: usize,
        nscalar: usize,
        out_vort: &mut [T],
        out_div: &mut [T],
        out_ns: &mut [T],
        out_ew: &mut [T],
    ) -> Result<()> {
        let npoints = self.geometry.grid.npoints;
        let trunc = self.geometry.trunc;
        let nspec2 = self.geometry.nspec2;

        if u.len() != nvordiv * npoints || v.len() != nvordiv * npoints {
            return Err(FullposError::dim_mismatch(
                format!("{} wind grid points", nvordiv * npoints),
                format!("u={}, v={}", u.len(), v.len()),
            ));
        }
        if scalars.len() != nscalar * npoints {
            return Err(FullposError::dim_mismatch(
                format!("{} scalar grid points", nscalar * npoints),
                format!("scalars={}", scalars.len()),
            ));
        }
        if out_vort.len() != nvordiv * npoints
            || out_div.len() != nvordiv * npoints
            || out_ns.len() != nscalar * npoints
            || out_ew.len() != nscalar * npoints
        {
            return Err(FullposError::dim_mismatch(
                format!(
                    "vort/div={}, ns/ew={}",
                    nvordiv * npoints,
                    nscalar * npoints
                ),
                format!(
                    "vort={}, div={}, ns={}, ew={}",
                    out_vort.len(),
                    out_div.len(),
                    out_ns.len(),
                    out_ew.len()
                ),
            ));
        }

        // Part A: (u, v) -> (vorticity, divergence) via FTDIR -> PRFI2B -> LDFOU2 -> LEDIR(n<=T+1) -> UVTVD -> LEINV -> FTINV.
        if nvordiv > 0 {
            let pair_chunk = self.choose_field_chunk(nvordiv, 2);
            let mut p0 = 0_usize;
            while p0 < nvordiv {
                let p1 = (p0 + pair_chunk).min(nvordiv);
                let cnt = p1 - p0;
                let nfld_uv = 2 * cnt;

                let (fourier_u, fourier_v) = self.ftdir_pair_chunk_with_inv_gm(
                    &u[p0 * npoints..p1 * npoints],
                    &v[p0 * npoints..p1 * npoints],
                    cnt,
                    MapFactor::Uniform,
                )?;

                let use_par = should_parallelize(
                    nfld_uv
                        .saturating_mul(nspec2)
                        .saturating_mul(self.legendre.ndgnh),
                );

                let compute_m = |s: &mut VorDivDiagScratch, m: usize| -> Vec<Complex64> {
                    let idglu = self.geometry.ndglu[m];
                    if idglu == 0 {
                        return Vec::new();
                    }
                    let isl = self.geometry.lat_starts[m];
                    let n_sym_ext = self.legendre.n_sym_ext(m);
                    let n_asym_ext = self.legendre.n_asym_ext(m);
                    let n_sym_sc = self.legendre.n_sym_scalar(m);
                    let n_asym_sc = self.legendre.n_asym_scalar(m);
                    let kifc = if m == 0 { nfld_uv } else { 2 * nfld_uv };

                    // PRFI2B + LDFOU2 (* racthe) + IFS weights -> LEDIR up to n = trunc + 1.
                    self.fourier_uv_to_legendre_ext(
                        &fourier_u,
                        &fourier_v,
                        m,
                        cnt,
                        idglu,
                        isl,
                        &mut s.b_sym,
                        &mut s.b_asym,
                        &mut s.uv_sym,
                        &mut s.uv_asym,
                    );

                    // UVTVD per pair -> pack VOR (0..cnt) and DIV (cnt..2*cnt) for LEINV.
                    let ext_len = 2 * (trunc + 2 - m);
                    let std_len = 2 * (trunc + 1 - m);
                    if s.u_m.len() < ext_len {
                        s.u_m.resize(ext_len, 0.0_f64);
                    }
                    if s.v_m.len() < ext_len {
                        s.v_m.resize(ext_len, 0.0_f64);
                    }
                    if s.vor_m.len() < std_len {
                        s.vor_m.resize(std_len, 0.0_f64);
                    }
                    if s.div_m.len() < std_len {
                        s.div_m.resize(std_len, 0.0_f64);
                    }

                    {
                        let u_v_sym = s.uv_sym.as_ref_sub(n_sym_ext, kifc);
                        let u_v_asym = s.uv_asym.as_ref_sub(n_asym_ext, kifc);
                        let mut inv_sym = s.inv_sym.as_mut_sub(n_sym_sc, kifc);
                        let mut inv_asym = if n_asym_sc > 0 {
                            Some(s.inv_asym.as_mut_sub(n_asym_sc, kifc))
                        } else {
                            None
                        };
                        let u_m = &mut s.u_m[..ext_len];
                        let v_m = &mut s.v_m[..ext_len];
                        let vor_m = &mut s.vor_m[..std_len];
                        let div_m = &mut s.div_m[..std_len];

                        for lp in 0..cnt {
                            uv_sym_asym_pair_to_vordiv_m(
                                &self.geometry,
                                m,
                                lp,
                                cnt,
                                n_sym_ext,
                                n_asym_ext,
                                u_v_sym,
                                u_v_asym,
                                u_m,
                                v_m,
                                vor_m,
                                div_m,
                            );

                            pack_pair_m_to_sym_asym(
                                m,
                                n_sym_sc,
                                n_asym_sc,
                                lp,
                                cnt + lp,
                                vor_m,
                                div_m,
                                &mut inv_sym,
                                inv_asym.as_mut(),
                            );
                        }
                    }

                    // LEINV + ASRE1B on [VOR, DIV], reusing `s.b_sym` / `s.b_asym` as output buffers.
                    let p_sym = self.legendre.sym_blocks[m].as_ref().subcols(0, n_sym_sc);
                    matmul(
                        s.b_sym.as_mut_sub(idglu, kifc),
                        Accum::Replace,
                        p_sym,
                        s.inv_sym.as_ref_sub(n_sym_sc, kifc),
                        1.0_f64,
                        Par::Seq,
                    );
                    if n_asym_sc > 0 {
                        let p_asym = self.legendre.asym_blocks[m].as_ref().subcols(0, n_asym_sc);
                        matmul(
                            s.b_asym.as_mut_sub(idglu, kifc),
                            Accum::Replace,
                            p_asym,
                            s.inv_asym.as_ref_sub(n_asym_sc, kifc),
                            1.0_f64,
                            Par::Seq,
                        );
                    }

                    let c_sym = s.b_sym.as_ref_sub(idglu, kifc);
                    let c_asym = if n_asym_sc > 0 {
                        Some(s.b_asym.as_ref_sub(idglu, kifc))
                    } else {
                        None
                    };
                    assemble_nh_sh_fourier_m(
                        m,
                        nfld_uv,
                        idglu,
                        idglu,
                        2 * idglu,
                        false,
                        Some(c_sym),
                        c_asym,
                    )
                };

                let fourier_vd: Vec<Vec<Complex64>> =
                    map_wavenumbers_balanced::<VorDivDiagScratch, _, _>(trunc, use_par, compute_m);
                drop(fourier_u);
                drop(fourier_v);

                let mut targets = [
                    FtinvTarget {
                        fourier_by_m: &fourier_vd,
                        field_offset: 0,
                        fsc_mode: FscMode::None,
                        gm_power: 0,
                        out_gp: &mut out_vort[p0 * npoints..p1 * npoints],
                    },
                    FtinvTarget {
                        fourier_by_m: &fourier_vd,
                        field_offset: cnt,
                        fsc_mode: FscMode::None,
                        gm_power: 0,
                        out_gp: &mut out_div[p0 * npoints..p1 * npoints],
                    },
                ];
                self.ftinv_multi_from_m_chunk(&mut targets, cnt, MapFactor::Uniform)?;

                p0 = p1;
            }
        }

        // Part B: scalars -> (scalar_ns, scalar_ew) via FTDIR -> LEDIR -> (SPNSDE + LEINV + FSC + FTINV).
        if nscalar > 0 {
            let sc_chunk = self.choose_field_chunk(nscalar, 2);
            let mut s0 = 0_usize;
            while s0 < nscalar {
                let s1 = (s0 + sc_chunk).min(nscalar);
                let cnt = s1 - s0;
                let nfld_both = 2 * cnt;

                let fourier_s_lat = self.ftdir_chunk(&scalars[s0 * npoints..s1 * npoints], cnt)?;
                let use_par = should_parallelize(
                    nfld_both
                        .saturating_mul(nspec2)
                        .saturating_mul(self.legendre.ndgnh),
                );

                let compute_m = |s: &mut ScalarDerivScratch, m: usize| -> Vec<Complex64> {
                    let idglu = self.geometry.ndglu[m];
                    if idglu == 0 {
                        return Vec::new();
                    }
                    let isl = self.geometry.lat_starts[m];
                    let n_sym_sc = self.legendre.n_sym_scalar(m);
                    let n_asym_sc = self.legendre.n_asym_scalar(m);
                    let n_sym_ext = self.legendre.n_sym_ext(m);
                    let n_asym_ext = self.legendre.n_asym_ext(m);
                    let kifc_in = if m == 0 { cnt } else { 2 * cnt };
                    let kifc_out = if m == 0 { nfld_both } else { 2 * nfld_both };

                    // PRFI2B + weights -> LEDIR (n = m..=trunc).
                    self.pack_scalar_fourier_to_sym_asym(
                        &fourier_s_lat,
                        m,
                        cnt,
                        idglu,
                        isl,
                        n_asym_sc,
                        &mut s.b_sym,
                        &mut s.b_asym,
                    );

                    self.legendre_direct_scalar_blocks(
                        m,
                        idglu,
                        kifc_in,
                        n_sym_sc,
                        n_asym_sc,
                        &s.b_sym,
                        &s.b_asym,
                        &mut s.s_sym,
                        &mut s.s_asym,
                    );

                    // Pack [S_ns (0..cnt), S (cnt..2*cnt)] up to n = trunc + 1 into one batched DGEMM.
                    let std_len = 2 * (trunc + 1 - m);
                    let ext_len = 2 * (trunc + 2 - m);
                    if s.spec_m.len() < std_len {
                        s.spec_m.resize(std_len, 0.0_f64);
                    }
                    if s.ns_m.len() < ext_len {
                        s.ns_m.resize(ext_len, 0.0_f64);
                    }

                    {
                        let s_sym = s.s_sym.as_ref_sub(n_sym_sc, kifc_in);
                        let s_asym = if n_asym_sc > 0 {
                            Some(s.s_asym.as_ref_sub(n_asym_sc, kifc_in))
                        } else {
                            None
                        };
                        let mut inv_sym = s.inv_sym.as_mut_sub(n_sym_ext, kifc_out);
                        let mut inv_asym = s.inv_asym.as_mut_sub(n_asym_ext, kifc_out);
                        let spec_m = &mut s.spec_m[..std_len];
                        let ns_m = &mut s.ns_m[..ext_len];

                        for f in 0..cnt {
                            if m == 0 {
                                for k in 0..n_sym_sc {
                                    spec_m[4 * k] = s_sym[(k, f)];
                                    spec_m[4 * k + 1] = 0.0_f64;
                                }
                                if let Some(sa) = s_asym {
                                    for k in 0..n_asym_sc {
                                        spec_m[2 * (2 * k + 1)] = sa[(k, f)];
                                        spec_m[2 * (2 * k + 1) + 1] = 0.0_f64;
                                    }
                                }
                            } else {
                                for k in 0..n_sym_sc {
                                    spec_m[4 * k] = s_sym[(k, 2 * f)];
                                    spec_m[4 * k + 1] = s_sym[(k, 2 * f + 1)];
                                }
                                if let Some(sa) = s_asym {
                                    for k in 0..n_asym_sc {
                                        spec_m[2 * (2 * k + 1)] = sa[(k, 2 * f)];
                                        spec_m[2 * (2 * k + 1) + 1] = sa[(k, 2 * f + 1)];
                                    }
                                }
                            }

                            spnsde_m(&self.geometry, m, spec_m, ns_m, trunc + 1);

                            let f_ns = f;
                            let f_s = cnt + f;
                            if m == 0 {
                                for k in 0..n_sym_ext {
                                    inv_sym[(k, f_ns)] = ns_m[4 * k];
                                }
                                for k in 0..n_asym_ext {
                                    inv_asym[(k, f_ns)] = ns_m[2 * (2 * k + 1)];
                                }
                                for k in 0..n_sym_sc {
                                    inv_sym[(k, f_s)] = s_sym[(k, f)];
                                }
                                for k in n_sym_sc..n_sym_ext {
                                    inv_sym[(k, f_s)] = 0.0_f64;
                                }
                                if let Some(sa) = s_asym {
                                    for k in 0..n_asym_sc {
                                        inv_asym[(k, f_s)] = sa[(k, f)];
                                    }
                                }
                                for k in n_asym_sc..n_asym_ext {
                                    inv_asym[(k, f_s)] = 0.0_f64;
                                }
                            } else {
                                for k in 0..n_sym_ext {
                                    inv_sym[(k, 2 * f_ns)] = ns_m[4 * k];
                                    inv_sym[(k, 2 * f_ns + 1)] = ns_m[4 * k + 1];
                                }
                                for k in 0..n_asym_ext {
                                    inv_asym[(k, 2 * f_ns)] = ns_m[2 * (2 * k + 1)];
                                    inv_asym[(k, 2 * f_ns + 1)] = ns_m[2 * (2 * k + 1) + 1];
                                }
                                for k in 0..n_sym_sc {
                                    inv_sym[(k, 2 * f_s)] = s_sym[(k, 2 * f)];
                                    inv_sym[(k, 2 * f_s + 1)] = s_sym[(k, 2 * f + 1)];
                                }
                                for k in n_sym_sc..n_sym_ext {
                                    inv_sym[(k, 2 * f_s)] = 0.0_f64;
                                    inv_sym[(k, 2 * f_s + 1)] = 0.0_f64;
                                }
                                if let Some(sa) = s_asym {
                                    for k in 0..n_asym_sc {
                                        inv_asym[(k, 2 * f_s)] = sa[(k, 2 * f)];
                                        inv_asym[(k, 2 * f_s + 1)] = sa[(k, 2 * f + 1)];
                                    }
                                }
                                for k in n_asym_sc..n_asym_ext {
                                    inv_asym[(k, 2 * f_s)] = 0.0_f64;
                                    inv_asym[(k, 2 * f_s + 1)] = 0.0_f64;
                                }
                            }
                        }
                    }

                    matmul(
                        s.c_sym.as_mut_sub(idglu, kifc_out),
                        Accum::Replace,
                        self.legendre.sym_blocks[m].as_ref(),
                        s.inv_sym.as_ref_sub(n_sym_ext, kifc_out),
                        1.0_f64,
                        Par::Seq,
                    );
                    matmul(
                        s.c_asym.as_mut_sub(idglu, kifc_out),
                        Accum::Replace,
                        self.legendre.asym_blocks[m].as_ref(),
                        s.inv_asym.as_ref_sub(n_asym_ext, kifc_out),
                        1.0_f64,
                        Par::Seq,
                    );

                    let c_sym = s.c_sym.as_ref_sub(idglu, kifc_out);
                    let c_asym = s.c_asym.as_ref_sub(idglu, kifc_out);
                    assemble_nh_sh_fourier_m(
                        m,
                        nfld_both,
                        idglu,
                        idglu,
                        2 * idglu,
                        false,
                        Some(c_sym),
                        Some(c_asym),
                    )
                };

                let fourier_sc: Vec<Vec<Complex64>> =
                    map_wavenumbers_balanced::<ScalarDerivScratch, _, _>(trunc, use_par, compute_m);
                drop(fourier_s_lat);

                let mut targets = [
                    FtinvTarget {
                        fourier_by_m: &fourier_sc,
                        field_offset: 0,
                        fsc_mode: FscMode::ScaleRacthe,
                        gm_power: 0,
                        out_gp: &mut out_ns[s0 * npoints..s1 * npoints],
                    },
                    FtinvTarget {
                        fourier_by_m: &fourier_sc,
                        field_offset: cnt,
                        fsc_mode: FscMode::EwDerivative,
                        gm_power: 0,
                        out_gp: &mut out_ew[s0 * npoints..s1 * npoints],
                    },
                ];
                self.ftinv_multi_from_m_chunk(&mut targets, cnt, MapFactor::Uniform)?;

                s0 = s1;
            }
        }

        Ok(())
    }

    /// Allocating wrapper around [`Self::vector_scalar_diagnostics_into`] returning [`VectorScalarDiagnostics`].
    pub fn vector_scalar_diagnostics<T: FullposFloat>(
        &self,
        u: &[T],
        v: &[T],
        scalars: &[T],
        nvordiv: usize,
        nscalar: usize,
    ) -> Result<VectorScalarDiagnostics<T>> {
        let npoints = self.geometry.grid.npoints;
        let mut vorticity = vec![T::ZERO; nvordiv * npoints];
        let mut divergence = vec![T::ZERO; nvordiv * npoints];
        let mut scalar_ns = vec![T::ZERO; nscalar * npoints];
        let mut scalar_ew = vec![T::ZERO; nscalar * npoints];

        self.vector_scalar_diagnostics_into(
            u,
            v,
            scalars,
            nvordiv,
            nscalar,
            &mut vorticity,
            &mut divergence,
            &mut scalar_ns,
            &mut scalar_ew,
        )?;

        Ok(VectorScalarDiagnostics {
            vorticity,
            divergence,
            scalar_ns,
            scalar_ew,
        })
    }
}

/// Fourier-space post-processing mode applied before `FTINV`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FscMode {
    /// No Fourier-space scaling (scalars, vorticity, divergence).
    None,
    /// Multiply by `racthe = 1 / (RA * cos(lat))` (`U`, `V`, `scalar_ns`).
    ScaleRacthe,
    /// Multiply by `i * m * racthe` (`scalar_ew`).
    EwDerivative,
}

/// Output bundle for [`vector_scalar_diagnostics`] and
/// [`SpectralPlan::vector_scalar_diagnostics`].
#[derive(Debug, Clone)]
pub struct VectorScalarDiagnostics<T: FullposFloat> {
    /// Grid-point relative vorticity, shape `(nvordiv, npoints)`.
    pub vorticity: Vec<T>,
    /// Grid-point horizontal divergence, shape `(nvordiv, npoints)`.
    pub divergence: Vec<T>,
    /// North-south scalar derivatives `(1/a) dS/d(lat)`, shape `(nscalar, npoints)`.
    pub scalar_ns: Vec<T>,
    /// East-west scalar derivatives `(1/(a cos lat)) dS/d(lon)`, shape `(nscalar, npoints)`.
    pub scalar_ew: Vec<T>,
}

/// Generate shared constructors, limit setters, and size accessors for `ByteLruCache` wrappers.
macro_rules! impl_plan_cache_common {
    ($cache_ty:ident, $field:ident) => {
        impl $cache_ty {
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
                    $field: crate::ByteLruCache::new(max_entries, max_bytes),
                }
            }

            /// Update the maximum number of cached plans, evicting oldest entries immediately.
            pub fn set_max_entries(&self, max_entries: usize) {
                self.$field.set_max_entries(max_entries);
            }

            /// Update the byte budget for cached plans, evicting oldest entries while `len > 1 && total_bytes > max_bytes`.
            pub fn set_max_bytes(&self, max_bytes: usize) {
                self.$field.set_max_bytes(max_bytes);
            }

            /// Update both entry and byte limits atomically.
            pub fn set_limits(&self, max_entries: usize, max_bytes: usize) {
                self.$field.set_limits(max_entries, max_bytes);
            }

            /// Return the current number of cached plans.
            pub fn len(&self) -> usize {
                self.$field.len()
            }

            /// Return the estimated total bytes currently retained in this cache.
            pub fn total_bytes(&self) -> usize {
                self.$field.total_bytes()
            }

            /// Return `true` when the cache contains no plans.
            pub fn is_empty(&self) -> bool {
                self.len() == 0
            }

            /// Remove all cached plans immediately.
            pub fn clear(&self) {
                self.$field.clear();
            }
        }
    };
}
pub(crate) use impl_plan_cache_common;

/// Thread-safe bounded LRU cache of [`SpectralPlan`] instances keyed by `(nloen, trunc)`.
///
/// Retaining at most `max_entries` plans (default [`DEFAULT_MAX_CACHED_PLANS`] = 4) and
/// at most `max_bytes` estimated heap bytes (default `2 GiB`) bounds memory footprint across
/// multi-resolution workflows while providing instant cache hits.
#[derive(Debug)]
pub struct SpectralPlanCache {
    pub(crate) cache: crate::ByteLruCache<SpectralPlanKey, SpectralPlan>,
}

impl Default for SpectralPlanCache {
    fn default() -> Self {
        Self::new_with_limits(
            fullpos_core::runtime_config::spectral_plan_cache_size(),
            fullpos_core::runtime_config::spectral_cache_max_bytes(),
        )
    }
}

impl_plan_cache_common!(SpectralPlanCache, cache);

impl SpectralPlanCache {
    /// Retrieve a cached [`SpectralPlan`] (promoting it to MRU) or build one outside the
    /// cache lock on miss so concurrent callers never serialize on Legendre/FFT setup.
    /// Evicts the least-recently-used entry once `max_entries` or `max_bytes` is exceeded.
    pub fn get_or_build(&self, grid: GaussianGridSpec, trunc: usize) -> Result<Arc<SpectralPlan>> {
        let key = SpectralPlanKey {
            nloen: grid.nloen.clone(),
            trunc,
        };
        if let Some(plan) = self.cache.get_by(|k| *k == key) {
            return Ok(plan);
        }

        // Build outside the mutex so parallel threads never serialize on heavy setup.
        let plan = Arc::new(SpectralPlan::build(grid, trunc)?);
        let bytes = plan.estimated_bytes();
        Ok(self.cache.insert_or_get(key, plan, bytes, |a, b| a == b))
    }
}

static GLOBAL_SPECTRAL_CACHE: OnceLock<SpectralPlanCache> = OnceLock::new();

/// Access the process-wide [`SpectralPlanCache`].
pub fn global_spectral_cache() -> &'static SpectralPlanCache {
    GLOBAL_SPECTRAL_CACHE.get_or_init(SpectralPlanCache::new)
}

#[inline]
pub(crate) fn try_global_spectral_cache() -> Option<&'static SpectralPlanCache> {
    GLOBAL_SPECTRAL_CACHE.get()
}

/// Synchronize already-initialized global spectral LRU caches with `fullpos_core::runtime_config`.
pub fn sync_cache_limits() {
    let max_bytes = fullpos_core::runtime_config::spectral_cache_max_bytes();
    if let Some(cache) = GLOBAL_SPECTRAL_CACHE.get() {
        cache.set_limits(
            fullpos_core::runtime_config::spectral_plan_cache_size(),
            max_bytes,
        );
    }
    if let Some(cache) = crate::lam::try_global_lam_spectral_cache() {
        cache.set_limits(
            fullpos_core::runtime_config::lam_plan_cache_size(),
            max_bytes,
        );
    }
    if let Some(cache) = crate::healpix::try_global_healpix_spectral_cache() {
        cache.set_limits(
            fullpos_core::runtime_config::healpix_spectral_cache_size(),
            max_bytes,
        );
    }
    if let Some(cache) = crate::filter::try_global_stretched_filter_cache() {
        cache.set_limits(
            fullpos_core::runtime_config::stretched_filter_cache_size(),
            max_bytes,
        );
    }
    if let Some(cache) = crate::schmidt::try_global_schmidt_cache() {
        cache.set_limits(
            fullpos_core::runtime_config::spectral_plan_cache_size(),
            max_bytes,
        );
    }
}

/// Clear all cached spectral transform plans (Gaussian, LAM, Schmidt, and stretched filter matrices).
pub fn clear_caches() {
    if let Some(cache) = GLOBAL_SPECTRAL_CACHE.get() {
        cache.clear();
    }
    global_stretched_filter_cache().clear();
    global_lam_spectral_cache().clear();
    global_healpix_spectral_cache().clear();
    if let Some(cache) = crate::schmidt::try_global_schmidt_cache() {
        cache.clear();
    }
}

/// Transform global Gaussian scalar field(s) `(nfld, npoints)` to ECTRANS spectral
/// coefficients `(nfld, nspec2)` via [`global_spectral_cache`] and [`SpectralPlan::fit`].
pub fn fit<T: FullposFloat>(
    values: &[T],
    nfld: usize,
    spec: GaussianGridSpec,
    trunc: usize,
) -> Result<Vec<T>> {
    let plan = global_spectral_cache().get_or_build(spec, trunc)?;
    plan.fit(values, nfld)
}

/// Synthesize global Gaussian scalar field(s) `(nfld, npoints)` from ECTRANS spectral
/// coefficients `(nfld, nspec2)` via [`global_spectral_cache`] and [`SpectralPlan::synthesis`].
pub fn synthesis<T: FullposFloat>(
    coefficients: &[T],
    nfld: usize,
    spec: GaussianGridSpec,
    trunc: usize,
) -> Result<Vec<T>> {
    let plan = global_spectral_cache().get_or_build(spec, trunc)?;
    plan.synthesis(coefficients, nfld)
}

/// Regrid global Gaussian scalar field(s) `(nfld, src.npoints) -> (nfld, dst.npoints)`
/// at spectral truncation `trunc` via [`global_spectral_cache`] and [`SpectralPlan::regrid_into`].
pub fn regrid<T: FullposFloat>(
    values: &[T],
    nfld: usize,
    source_spec: GaussianGridSpec,
    target_spec: GaussianGridSpec,
    trunc: usize,
) -> Result<Vec<T>> {
    let cache = global_spectral_cache();
    let src_plan = cache.get_or_build(source_spec, trunc)?;
    let dst_plan = cache.get_or_build(target_spec, trunc)?;
    let mut out = vec![T::ZERO; nfld * dst_plan.geometry.grid.npoints];
    src_plan.regrid_into(&dst_plan, values, nfld, &mut out)?;
    Ok(out)
}

/// Synthesize stacked grid winds `(2 * nvordiv, npoints)` from spectral `(vorticity,
/// divergence)` `(nvordiv, nspec2)` via [`global_spectral_cache`] and [`SpectralPlan::vordiv_synthesis`].
pub fn vordiv_synthesis<T: FullposFloat>(
    vorticity: &[T],
    divergence: &[T],
    nvordiv: usize,
    spec: GaussianGridSpec,
    trunc: usize,
) -> Result<Vec<T>> {
    let plan = global_spectral_cache().get_or_build(spec, trunc)?;
    plan.vordiv_synthesis(vorticity, divergence, nvordiv)
}

/// Diagnose grid-point `(vorticity, divergence, scalar_ns, scalar_ew)` from grid
/// `(u, v, scalars)` via [`global_spectral_cache`] and [`SpectralPlan::vector_scalar_diagnostics`].
pub fn vector_scalar_diagnostics<T: FullposFloat>(
    u: &[T],
    v: &[T],
    scalars: &[T],
    nvordiv: usize,
    nscalar: usize,
    spec: GaussianGridSpec,
    trunc: usize,
) -> Result<VectorScalarDiagnostics<T>> {
    let plan = global_spectral_cache().get_or_build(spec, trunc)?;
    plan.vector_scalar_diagnostics(u, v, scalars, nvordiv, nscalar)
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use fullpos_core::constants::RA;
    use fullpos_core::{nspec2_for_truncation, GaussianGridSpec};

    use super::*;
    use crate::gauss::{gaussian_latitudes_ecmwf, sugaw};
    use crate::geometry::{fsc_scale_and_ew_derivative, spnsde, uvtvd, vdtuv};
    use crate::legendre::{ledir, leinv, suleg, supol};

    fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max)
    }

    /// Deterministic bandlimited spectral coefficient generator (guaranteed `Im(m=0) == 0`).
    fn synthetic_spectrum(trunc: usize, seed: u64) -> Vec<f64> {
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

    #[test]
    fn sugaw_weights_sum_to_one_and_nodes_are_symmetric() {
        for &nlat in &[2_usize, 8, 16, 32, 64, 128, 320] {
            let q = sugaw(nlat).unwrap();
            assert_eq!(q.mu.len(), nlat);
            assert_eq!(q.weights.len(), nlat);

            // IFS normalization: full sphere sum == 1.0, hemisphere sum == 0.5.
            let full_sum: f64 = q.weights.iter().sum();
            let nh_sum: f64 = q.weights[..nlat / 2].iter().sum();
            assert!(
                (full_sum - 1.0_f64).abs() < 1.0e-14,
                "nlat={nlat}: weight sum={full_sum}"
            );
            assert!(
                (nh_sum - 0.5_f64).abs() < 1.0e-14,
                "nlat={nlat}: NH weight sum={nh_sum}"
            );

            // Strict north-to-south monotonic ordering and exact hemispheric symmetry.
            for j in 0..nlat - 1 {
                assert!(q.mu[j] > q.mu[j + 1]);
                assert!(q.latitudes_deg[j] > q.latitudes_deg[j + 1]);
            }
            for j in 0..nlat / 2 {
                let sym = nlat - 1 - j;
                assert_eq!(q.mu[sym], -q.mu[j]);
                assert_eq!(q.weights[sym], q.weights[j]);
                assert!((q.latitudes_deg[sym] + q.latitudes_deg[j]).abs() < 1.0e-14);
            }

            // Integrate mu^2 over [-1, 1] with 0.5 factor -> 1/3.
            if nlat >= 4 {
                let mu2_int: f64 = q.mu.iter().zip(&q.weights).map(|(&m, &w)| m * m * w).sum();
                assert!((mu2_int - 1.0 / 3.0).abs() < 1.0e-15);
            }
        }

        let lats = gaussian_latitudes_ecmwf(8).unwrap();
        assert_eq!(lats.len(), 8);
        assert!(lats[0] > 70.0 && lats[7] < -70.0);
        assert!(sugaw(0).is_err());
    }

    #[test]
    fn legendre_orthonormality_under_ifs_quadrature() {
        let trunc = 31;
        let nlat = 64; // F32: exact quadrature up to degree 2*64 - 1 = 127 >= 2*(31+1)
        let quad = sugaw(nlat).unwrap();
        let table = suleg(trunc, &quad).unwrap();
        let ndgnh = nlat / 2;

        // Check full orthogonality across all (m, n1, n2) including n = trunc + 1!
        let mut max_err = 0.0_f64;
        for m in 0..=trunc {
            let sym = &table.sym_blocks[m];
            let asym = &table.asym_blocks[m];

            // Symmetric inner products: 2 * sum_{j in NH} P_{n1}^m P_{n2}^m w_j == delta_{n1, n2}
            for k1 in 0..sym.ncols() {
                for k2 in k1..sym.ncols() {
                    let mut sum = 0.0_f64;
                    for j in 0..ndgnh {
                        sum += 2.0_f64 * sym[(j, k1)] * sym[(j, k2)] * quad.weights[j];
                    }
                    let expected = if k1 == k2 { 1.0_f64 } else { 0.0_f64 };
                    max_err = max_err.max((sum - expected).abs());
                }
            }
            // Antisymmetric inner products
            for k1 in 0..asym.ncols() {
                for k2 in k1..asym.ncols() {
                    let mut sum = 0.0_f64;
                    for j in 0..ndgnh {
                        sum += 2.0_f64 * asym[(j, k1)] * asym[(j, k2)] * quad.weights[j];
                    }
                    let expected = if k1 == k2 { 1.0_f64 } else { 0.0_f64 };
                    max_err = max_err.max((sum - expected).abs());
                }
            }
        }
        assert!(
            max_err < 1.0e-14,
            "Legendre orthonormality error {max_err:e} exceeds 1e-14"
        );

        // Also check standalone supol against known analytic P_0^0, P_1^0, P_1^1, P_2^2.
        let mu = 0.6_f64;
        let sin_t = (1.0 - mu * mu).sqrt();
        let p = supol(2, mu, sin_t).unwrap();
        // Order: (m=0: n=0,1,2), (m=1: n=1,2), (m=2: n=2)
        assert!((p[0] - 1.0).abs() < 1.0e-15);
        assert!((p[1] - 3.0_f64.sqrt() * mu).abs() < 1.0e-15);
        assert!((p[2] - 5.0_f64.sqrt() * (1.5 * mu * mu - 0.5)).abs() < 1.0e-15);
        assert!((p[3] - (1.5_f64).sqrt() * sin_t).abs() < 1.0e-15);
        assert!((p[5] - (15.0_f64 / 8.0_f64).sqrt() * sin_t * sin_t).abs() < 1.0e-15);
    }

    #[test]
    fn standalone_leinv_ledir_roundtrip() {
        let trunc = 15;
        let quad = sugaw(32).unwrap();
        let table = suleg(trunc, &quad).unwrap();
        let spec_in = synthetic_spectrum(trunc, 42);
        let mut fourier = vec![0.0_f64; 32 * 2 * (trunc + 1)];
        let mut spec_out = vec![0.0_f64; spec_in.len()];

        leinv(&table, &spec_in, 1, &mut fourier).unwrap();
        ledir(&table, &fourier, 1, &mut spec_out).unwrap();
        let err = max_abs_diff(&spec_in, &spec_out);
        assert!(err < 1.0e-14, "LEINV->LEDIR round-trip err={err:e}");
    }

    #[test]
    fn fit_synthesis_roundtrip_regular_and_octahedral() {
        // Regular grids (full NMEN = trunc on every ring) and octahedral grids where all
        // active modes lie inside the cubic NMEN envelope round-trip to < 1e-13.
        let exact_cases = [
            (
                "F16 T15",
                GaussianGridSpec::regular(32, 64).unwrap(),
                15_usize,
            ),
            (
                "F32 T31",
                GaussianGridSpec::regular(64, 128).unwrap(),
                31_usize,
            ),
            (
                "O16 T12",
                GaussianGridSpec::octahedral(32).unwrap(),
                12_usize,
            ),
            (
                "O32 T21",
                GaussianGridSpec::octahedral(64).unwrap(),
                21_usize,
            ),
        ];

        for (label, grid, trunc) in exact_cases {
            let plan = SpectralPlan::build(grid.clone(), trunc).unwrap();
            let nspec2 = plan.geometry.nspec2;

            // Multi-field batch (3 fields)
            let mut spec_in = Vec::with_capacity(3 * nspec2);
            for f in 0..3 {
                spec_in.extend_from_slice(&synthetic_spectrum(trunc, 100 + f as u64));
            }

            let gp = plan.synthesis(&spec_in, 3).unwrap();
            let spec_back = plan.fit(&gp, 3).unwrap();
            let gp_back = plan.synthesis(&spec_back, 3).unwrap();

            let spec_err = max_abs_diff(&spec_in, &spec_back);
            let gp_err = max_abs_diff(&gp, &gp_back);
            assert!(
                spec_err < 1.0e-13,
                "{label}: spectral round-trip error {spec_err:e} >= 1e-13"
            );
            assert!(
                gp_err < 1.0e-13,
                "{label}: grid-point round-trip error {gp_err:e} >= 1e-13"
            );

            // Constant field preservation: fit(ones) -> coeff[0] == 1.0, others == 0.
            let ones = vec![3.25_f64; grid.npoints];
            let ones_spec = plan.fit(&ones, 1).unwrap();
            assert!((ones_spec[0] - 3.25).abs() < 1.0e-13);
            let non_dc_max = ones_spec[1..]
                .iter()
                .map(|x| x.abs())
                .fold(0.0_f64, f64::max);
            assert!(
                non_dc_max < 1.0e-13,
                "{label}: non-DC leakage {non_dc_max:e}"
            );
        }

        // On cubic octahedral O16 T15 / O32 T31, verify mathematically that the O(1e-12)
        // round-trip residual equals the EXACT omitted-polar-ring sum from ECMWF setup_geom_mod.F90
        // (proving zero transform error to < 1e-14).
        for (label, nlat, trunc) in [("O16 T15", 32_usize, 15_usize), ("O32 T31", 64, 31)] {
            let grid = GaussianGridSpec::octahedral(nlat).unwrap();
            let plan = SpectralPlan::build(grid, trunc).unwrap();
            let full_leg = suleg(trunc, &plan.quadrature).unwrap();
            let spec_in = synthetic_spectrum(trunc, 100);
            let gp = plan.synthesis(&spec_in, 1).unwrap();
            let spec_back = plan.fit(&gp, 1).unwrap();

            let mut max_unexplained = 0.0_f64;
            for m in 0..=trunc {
                let isl = plan.geometry.lat_starts[m];
                let moff = plan.geometry.m_offsets[m];
                let n_sym = full_leg.n_sym_scalar(m);
                let n_asym = full_leg.n_asym_scalar(m);
                let p_sym = &full_leg.sym_blocks[m];
                let p_asym = &full_leg.asym_blocks[m];

                // For each mode n, exact defect of restricted quadrature sum_{j>=isl} is
                // sum_{j<isl} 2 * P_n^m(j) * w_j * sum_{n' same parity} P_{n'}^m(j) * c_{n'}^m.
                for k in 0..n_sym {
                    let n = m + 2 * k;
                    let idx = moff + 2 * (n - m);
                    let (mut def_r, mut def_i) = (0.0_f64, 0.0_f64);
                    for j in 0..isl {
                        let w = 2.0_f64 * plan.quadrature.weights[j];
                        let pn = p_sym[(j, k)];
                        let (mut fr, mut fi) = (0.0_f64, 0.0_f64);
                        for k2 in 0..n_sym {
                            let idx2 = moff + 4 * k2;
                            fr += p_sym[(j, k2)] * spec_in[idx2];
                            fi += p_sym[(j, k2)] * spec_in[idx2 + 1];
                        }
                        def_r += w * pn * fr;
                        def_i += w * pn * fi;
                    }
                    let got_r = spec_in[idx] - spec_back[idx];
                    let got_i = spec_in[idx + 1] - spec_back[idx + 1];
                    max_unexplained = max_unexplained.max((got_r - def_r).abs());
                    max_unexplained = max_unexplained.max((got_i - def_i).abs());
                }
                for k in 0..n_asym {
                    let n = m + 1 + 2 * k;
                    let idx = moff + 2 * (n - m);
                    let (mut def_r, mut def_i) = (0.0_f64, 0.0_f64);
                    for j in 0..isl {
                        let w = 2.0_f64 * plan.quadrature.weights[j];
                        let pn = p_asym[(j, k)];
                        let (mut fr, mut fi) = (0.0_f64, 0.0_f64);
                        for k2 in 0..n_asym {
                            let idx2 = moff + 2 * (2 * k2 + 1);
                            fr += p_asym[(j, k2)] * spec_in[idx2];
                            fi += p_asym[(j, k2)] * spec_in[idx2 + 1];
                        }
                        def_r += w * pn * fr;
                        def_i += w * pn * fi;
                    }
                    let got_r = spec_in[idx] - spec_back[idx];
                    let got_i = spec_in[idx + 1] - spec_back[idx + 1];
                    max_unexplained = max_unexplained.max((got_r - def_r).abs());
                    max_unexplained = max_unexplained.max((got_i - def_i).abs());
                }
            }
            assert!(
                max_unexplained < 1.0e-14,
                "{label}: unexplained residual vs exact ECMWF NMEN polar truncation {max_unexplained:e} >= 1e-14"
            );
        }
    }

    #[test]
    fn regrid_preserves_bandlimited_field_across_o32_and_f32() {
        let o32 = GaussianGridSpec::octahedral(64).unwrap();
        let f32_grid = GaussianGridSpec::regular(64, 128).unwrap();
        let trunc = 21;

        let spec_in = synthetic_spectrum(trunc, 777);
        let gp_o32 = synthesis(&spec_in, 1, o32.clone(), trunc).unwrap();
        let gp_f32_direct = synthesis(&spec_in, 1, f32_grid.clone(), trunc).unwrap();
        let gp_f32_regridded = regrid(&gp_o32, 1, o32.clone(), f32_grid.clone(), trunc).unwrap();

        let err = max_abs_diff(&gp_f32_direct, &gp_f32_regridded);
        assert!(err < 1.0e-13, "O32->F32 regrid error {err:e} >= 1e-13");

        // Also test f32 round-trip accuracy.
        let gp_o32_f32: Vec<f32> = gp_o32.iter().map(|&v| v as f32).collect();
        let gp_f32_out_f32 = regrid(&gp_o32_f32, 1, o32, f32_grid, trunc).unwrap();
        let max_f32_err = gp_f32_out_f32
            .iter()
            .zip(&gp_f32_direct)
            .map(|(&a, &b)| ((a as f64) - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_f32_err < 1.0e-5, "f32 regrid error {max_f32_err:e}");
    }

    #[test]
    fn vordiv_synthesis_and_vector_scalar_diagnostics_roundtrip() {
        for (label, grid, trunc, rel_tol) in [
            (
                "F16 T15",
                GaussianGridSpec::regular(32, 64).unwrap(),
                15_usize,
                1.0e-12_f64,
            ),
            (
                "O16 T12",
                GaussianGridSpec::octahedral(32).unwrap(),
                12_usize,
                1.0e-12_f64,
            ),
            (
                "O16 T15",
                GaussianGridSpec::octahedral(32).unwrap(),
                15_usize,
                5.0e-12_f64,
            ),
            (
                "F32 T21",
                GaussianGridSpec::regular(64, 128).unwrap(),
                21_usize,
                1.0e-12_f64,
            ),
            (
                "F32 T31",
                GaussianGridSpec::regular(64, 128).unwrap(),
                31_usize,
                1.0e-12_f64,
            ),
            (
                "O32 T21",
                GaussianGridSpec::octahedral(64).unwrap(),
                21_usize,
                1.0e-12_f64,
            ),
            (
                "O32 T31",
                GaussianGridSpec::octahedral(64).unwrap(),
                31_usize,
                1.0e-10_f64,
            ),
        ] {
            let plan = SpectralPlan::build(grid, trunc).unwrap();
            let nspec2 = plan.geometry.nspec2;
            let npoints = plan.geometry.grid.npoints;

            // Construct 2 pairs of (vor, div) with zero global mean (m=0, n=0) as physically required.
            let mut vor_spec = Vec::with_capacity(2 * nspec2);
            let mut div_spec = Vec::with_capacity(2 * nspec2);
            for f in 0..2 {
                let mut vs = synthetic_spectrum(trunc, 300 + f);
                let mut ds = synthetic_spectrum(trunc, 400 + f);
                vs[0] = 0.0;
                vs[1] = 0.0;
                ds[0] = 0.0;
                ds[1] = 0.0;
                // Scale like atmospheric vorticity/divergence ~ 1e-5 s-1
                for x in &mut vs {
                    *x *= 1.0e-5;
                }
                for x in &mut ds {
                    *x *= 1.0e-5;
                }
                vor_spec.extend_from_slice(&vs);
                div_spec.extend_from_slice(&ds);
            }

            // Reference grid-point vor & div directly from scalar synthesis.
            let vor_gp_ref = plan.synthesis(&vor_spec, 2).unwrap();
            let div_gp_ref = plan.synthesis(&div_spec, 2).unwrap();

            // Synthesize (u, v) via VDTUV -> LEINV -> FSC -> FTINV.
            let uv = plan.vordiv_synthesis(&vor_spec, &div_spec, 2).unwrap();
            let u = &uv[..2 * npoints];
            let v = &uv[2 * npoints..];

            // Recover (vort, div) via vector_scalar_diagnostics (FTDIR -> LDFOU2 -> LEDIR -> UVTVD -> LEINV -> FTINV).
            let dummy_scalars = vec![1.0_f64; npoints];
            let diag = plan
                .vector_scalar_diagnostics(u, v, &dummy_scalars, 2, 1)
                .unwrap();

            let vor_err = max_abs_diff(&vor_gp_ref, &diag.vorticity);
            let div_err = max_abs_diff(&div_gp_ref, &diag.divergence);
            let vor_scale = vor_gp_ref.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
            let div_scale = div_gp_ref.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
            assert!(
                vor_err / vor_scale < rel_tol,
                "{label}: relative vorticity round-trip error {:e} >= {rel_tol:e}",
                vor_err / vor_scale
            );
            assert!(
                div_err / div_scale < rel_tol,
                "{label}: relative divergence round-trip error {:e} >= {rel_tol:e}",
                div_err / div_scale
            );
            assert!(
                diag.scalar_ns
                    .iter()
                    .map(|x| x.abs())
                    .fold(0.0_f64, f64::max)
                    < 1.0e-15,
                "{label}: constant scalar NS derivative non-zero"
            );
            assert!(
                diag.scalar_ew
                    .iter()
                    .map(|x| x.abs())
                    .fold(0.0_f64, f64::max)
                    < 1.0e-15,
                "{label}: constant scalar EW derivative non-zero"
            );
        }
    }

    #[test]
    fn analytic_spherical_harmonic_gradients_and_solid_body_rotation() {
        let grid = GaussianGridSpec::octahedral(32).unwrap(); // O16
        let trunc = 15;
        let plan = SpectralPlan::build(grid.clone(), trunc).unwrap();
        let npoints = grid.npoints;

        // Build analytic fields at every (lat, lon) on O16:
        // 1) Solid-body rotation u = u0 * cos(lat), v = 0 -> vor = 2*u0*sin(lat)/RA, div = 0.
        // 2) Scalar S(lat, lon) = 3*sin(lat) + 2*cos(lat)*cos(lon) - 4*cos(lat)^2*sin(2*lon)
        //    Exact dS/dy = (1/RA) dS/d(lat)
        //                = (1/RA) * [3*cos(lat) - 2*sin(lat)*cos(lon) + 8*cos(lat)*sin(lat)*sin(2*lon)]
        //    Exact dS/dx = (1/(RA*cos(lat))) dS/d(lon)
        //                = (1/RA) * [-2*sin(lon) - 8*cos(lat)*cos(2*lon)]
        let u0 = 25.0_f64;
        let mut u = Vec::with_capacity(npoints);
        let mut v = Vec::with_capacity(npoints);
        let mut s = Vec::with_capacity(npoints);
        let mut expected_vor = Vec::with_capacity(npoints);
        let mut expected_ns = Vec::with_capacity(npoints);
        let mut expected_ew = Vec::with_capacity(npoints);

        for jgl in 0..grid.nlat {
            let mu = plan.quadrature.mu[jgl];
            let cos_lat = plan.quadrature.cos_lat[jgl];
            let nloen = grid.nloen[jgl];
            for jlon in 0..nloen {
                let lon = 2.0 * PI * (jlon as f64) / (nloen as f64);
                let (sin_l, cos_l) = lon.sin_cos();
                let (sin_2l, cos_2l) = (2.0 * lon).sin_cos();

                u.push(u0 * cos_lat);
                v.push(0.0);
                expected_vor.push(2.0 * u0 * mu / RA);

                s.push(3.0 * mu + 2.0 * cos_lat * cos_l - 4.0 * cos_lat * cos_lat * sin_2l);
                expected_ns
                    .push((3.0 * cos_lat - 2.0 * mu * cos_l + 8.0 * cos_lat * mu * sin_2l) / RA);
                expected_ew.push((-2.0 * sin_l - 8.0 * cos_lat * cos_2l) / RA);
            }
        }

        let diag = plan.vector_scalar_diagnostics(&u, &v, &s, 1, 1).unwrap();
        let vor_err = max_abs_diff(&diag.vorticity, &expected_vor);
        let div_err = diag
            .divergence
            .iter()
            .map(|x| x.abs())
            .fold(0.0_f64, f64::max);
        let ns_err = max_abs_diff(&diag.scalar_ns, &expected_ns);
        let ew_err = max_abs_diff(&diag.scalar_ew, &expected_ew);

        assert!(vor_err < 1.0e-18, "solid-body vorticity err={vor_err:e}");
        assert!(div_err < 1.0e-18, "solid-body divergence err={div_err:e}");
        assert!(ns_err < 1.0e-18, "analytic d/dy err={ns_err:e}");
        assert!(ew_err < 1.0e-18, "analytic d/dx err={ew_err:e}");
    }

    #[test]
    fn spectral_operators_and_bounded_lru_cache() {
        let grid = GaussianGridSpec::regular(16, 32).unwrap();
        let geom = SpectralGeometry::build(grid, 7).unwrap();

        // Check VDTUV / UVTVD / SPNSDE / FSC public APIs compile and satisfy consistency.
        let mut vor = synthetic_spectrum(7, 11);
        let mut div = synthetic_spectrum(7, 22);
        vor[0] = 0.0;
        div[0] = 0.0;
        let mut u_ext = vec![0.0_f64; geom.nspec2_ext];
        let mut v_ext = vec![0.0_f64; geom.nspec2_ext];
        vdtuv(&geom, &vor, &div, &mut u_ext, &mut v_ext).unwrap();

        let mut vor_back = vec![0.0_f64; geom.nspec2];
        let mut div_back = vec![0.0_f64; geom.nspec2];
        uvtvd(&geom, &u_ext, &v_ext, &mut vor_back, &mut div_back).unwrap();
        assert!(vor_back.iter().all(|x| x.is_finite()));
        assert!(div_back.iter().all(|x| x.is_finite()));

        let mut ns_ext = vec![0.0_f64; geom.nspec2_ext];
        spnsde(&geom, &vor, &mut ns_ext).unwrap();
        assert!(ns_ext.iter().all(|x| x.is_finite()));

        let mut fourier = vec![1.0_f64; geom.grid.nlat * 2 * (geom.trunc + 1)];
        let mut ew = vec![0.0_f64; fourier.len()];
        fsc_scale_and_ew_derivative(&geom, &mut fourier, Some(&mut ew)).unwrap();
        assert!(ew.iter().all(|x| x.is_finite()));

        // Bounded LRU cache eviction & clear_caches().
        let cache = SpectralPlanCache::with_capacity(2);
        let g1 = GaussianGridSpec::regular(8, 16).unwrap();
        let g2 = GaussianGridSpec::octahedral(8).unwrap();
        let g3 = GaussianGridSpec::regular(16, 32).unwrap();

        let p1 = cache.get_or_build(g1.clone(), 3).unwrap();
        let p1_again = cache.get_or_build(g1.clone(), 3).unwrap();
        assert!(Arc::ptr_eq(&p1, &p1_again));
        assert_eq!(cache.len(), 1);

        let _p2 = cache.get_or_build(g2, 3).unwrap();
        assert_eq!(cache.len(), 2);

        let _p3 = cache.get_or_build(g3, 7).unwrap();
        assert_eq!(cache.len(), 2); // bounded at capacity 2!

        cache.clear();
        assert!(cache.is_empty());
    }

    #[test]
    fn nan_propagates_cleanly_through_regrid_without_fft_error() {
        let o4 = GaussianGridSpec::octahedral(8).unwrap();
        let mut vals = vec![1.0_f64; o4.npoints];
        vals[0] = f64::NAN;
        let out = regrid(&vals, 1, o4.clone(), o4, 3).unwrap();
        assert!(out.iter().any(|v| v.is_nan()));
    }

    #[test]
    fn setup_geom_nmen_matches_ecmwf_linear_quadratic_and_cubic_rules() {
        // Regular grid (full): nmen = min(nsmax, (nloen - 1)/2)
        let f16 = GaussianGridSpec::regular(32, 64).unwrap();
        let geom_f16 = SpectralGeometry::build(f16, 15).unwrap();
        assert!(geom_f16.nmen.iter().all(|&m| m == 15));

        // Cubic octahedral O16 at T15 (15 < 32*2/3 - 1 = 20): polar rings truncated
        let o16 = GaussianGridSpec::octahedral(32).unwrap();
        let geom_o16_c = SpectralGeometry::build(o16.clone(), 15).unwrap();
        assert_eq!(geom_o16_c.nmen[0], 8);
        assert_eq!(geom_o16_c.nmen[15], 15);
        assert_eq!(geom_o16_c.nmen[16], 15);
        assert_eq!(geom_o16_c.nmen[31], 8);

        // Quadratic octahedral O16 at T21 (20 <= 21 < 31): monotonic pole->equator
        let geom_o16_q = SpectralGeometry::build(o16.clone(), 21).unwrap();
        assert_eq!(geom_o16_q.nmen[0], 9);
        assert_eq!(geom_o16_q.nmen[15], 21);

        // Linear octahedral O16 at T31 (31 >= 31): (nloen - 1) / 2
        let geom_o16_l = SpectralGeometry::build(o16, 31).unwrap();
        assert_eq!(geom_o16_l.nmen[0], 9);
        assert_eq!(geom_o16_l.nmen[15], 31);
    }

    fn expand_profile_spec(trunc: usize, profile: &[f64]) -> Vec<f64> {
        let mut weights = Vec::with_capacity((trunc + 1) * (trunc + 2));
        for m in 0..=trunc {
            for &wt in &profile[m..=trunc] {
                weights.push(wt);
                weights.push(wt);
            }
        }
        weights
    }

    #[test]
    fn fused_diagonal_filter_matches_unfused_fit_weight_synthesis() {
        use crate::filter::{
            gaussian_filter_profile, low_pass_filter_profile, truncation_filter_profile,
        };

        let grids = [
            GaussianGridSpec::regular(32, 64).unwrap(),
            GaussianGridSpec::octahedral(32).unwrap(),
        ];
        let trunc = 15_usize;
        let nfld = 4_usize;

        let profiles = [
            ("truncation", truncation_filter_profile(trunc, 8).unwrap()),
            (
                "gaussian",
                gaussian_filter_profile(trunc, Some(10), 2.5).unwrap(),
            ),
            (
                "low_pass",
                low_pass_filter_profile(trunc, 9, 1.4, 0.8).unwrap(),
            ),
        ];

        for grid in &grids {
            let plan = SpectralPlan::build(grid.clone(), trunc).unwrap();
            let npoints = grid.npoints;
            let nspec2 = plan.geometry.nspec2;
            let mut input_f64 = vec![0.0_f64; nfld * npoints];
            for f in 0..nfld {
                for i in 0..npoints {
                    let x = (i as f64) * 0.13 + (f as f64) * 1.7;
                    input_f64[f * npoints + i] =
                        250.0 + 15.0 * x.sin() + 4.0 * (3.0 * x).cos() - 2.0 * (7.0 * x).sin();
                }
            }

            let coeffs = plan.fit(&input_f64, nfld).unwrap();

            // 1. Pure truncation (`profiles = None`) vs `fit -> synthesis`.
            let fused_trunc = plan.filter_diagonal(&input_f64, nfld, None).unwrap();
            let unfused_trunc = plan.synthesis(&coeffs, nfld).unwrap();
            let max_diff_trunc = fused_trunc
                .iter()
                .zip(&unfused_trunc)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_diff_trunc < 1e-13,
                "npoints={npoints} pure trunc diff = {max_diff_trunc:e}"
            );

            // 2. Single profile across all fields (`truncation`, `gaussian`, `low_pass`).
            for (name, profile) in &profiles {
                let fused = plan
                    .filter_diagonal(&input_f64, nfld, Some((profile, 1)))
                    .unwrap();
                let exp_w = expand_profile_spec(trunc, profile);
                let mut weighted = coeffs.clone();
                for f in 0..nfld {
                    for j in 0..nspec2 {
                        weighted[f * nspec2 + j] *= exp_w[j];
                    }
                }
                let unfused = plan.synthesis(&weighted, nfld).unwrap();
                let max_diff = fused
                    .iter()
                    .zip(&unfused)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    max_diff < 1e-13,
                    "npoints={npoints} profile={name} diff = {max_diff:e}"
                );
            }

            // 3. f32 I/O parity against f64 fused output.
            let input_f32: Vec<f32> = input_f64.iter().map(|&v| v as f32).collect();
            let fused_f32 = plan
                .filter_diagonal(&input_f32, nfld, Some((&profiles[1].1, 1)))
                .unwrap();
            let fused_f64 = plan
                .filter_diagonal(&input_f64, nfld, Some((&profiles[1].1, 1)))
                .unwrap();
            let max_f32_diff = fused_f32
                .iter()
                .zip(&fused_f64)
                .map(|(&a, &b)| (a as f64 - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_f32_diff < 5e-4,
                "npoints={npoints} f32 vs f64 diff = {max_f32_diff:e}"
            );
        }
    }

    #[test]
    fn level_specific_fused_filter_matches_per_level_unfused_reference() {
        use crate::filter::{gaussian_filter_profile, low_pass_filter_profile};

        let grid = GaussianGridSpec::octahedral(32).unwrap();
        let trunc = 15_usize;
        let nlev = 5_usize;
        let plan = SpectralPlan::build(grid.clone(), trunc).unwrap();
        let npoints = grid.npoints;
        let nspec2 = plan.geometry.nspec2;

        // Build distinct per-level profiles (e.g., stronger damping in upper levels).
        let level_profiles: Vec<Vec<f64>> = vec![
            gaussian_filter_profile(trunc, Some(4), 4.0).unwrap(),
            gaussian_filter_profile(trunc, Some(7), 2.0).unwrap(),
            low_pass_filter_profile(trunc, 9, 1.5, 1.0).unwrap(),
            gaussian_filter_profile(trunc, Some(13), 1.0).unwrap(),
            vec![1.0_f64; trunc + 1],
        ];
        let mut flat_profiles = Vec::with_capacity(nlev * (trunc + 1));
        for p in &level_profiles {
            flat_profiles.extend_from_slice(p);
        }

        let mut input = vec![0.0_f64; nlev * npoints];
        for lev in 0..nlev {
            for i in 0..npoints {
                let x = (i as f64) * 0.19 + (lev as f64) * 0.9;
                input[lev * npoints + i] = 200.0 + 10.0 * x.cos() + 5.0 * (5.0 * x).sin();
            }
        }

        let fused = plan
            .filter_diagonal(&input, nlev, Some((&flat_profiles, nlev)))
            .unwrap();

        let coeffs = plan.fit(&input, nlev).unwrap();
        let mut weighted = coeffs.clone();
        for lev in 0..nlev {
            let exp_w = expand_profile_spec(trunc, &level_profiles[lev]);
            for j in 0..nspec2 {
                weighted[lev * nspec2 + j] *= exp_w[j];
            }
        }
        let unfused = plan.synthesis(&weighted, nlev).unwrap();

        let max_diff = fused
            .iter()
            .zip(&unfused)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_diff < 1e-13, "level-specific diff = {max_diff:e}");

        // Upper level (cutoff=4) should have strictly smaller variance than unfiltered level 4.
        let std_of = |s: &[f64]| {
            let mean = s.iter().sum::<f64>() / (s.len() as f64);
            (s.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (s.len() as f64)).sqrt()
        };
        assert!(std_of(&fused[0..npoints]) < std_of(&fused[4 * npoints..5 * npoints]));
    }

    #[test]
    fn fused_stretched_filter_matches_unfused_spectral_and_unit_diagonal() {
        use crate::filter::{build_filter_profile, FilterKind, StretchedFilterMatrix};

        let grid = GaussianGridSpec::regular(32, 64).unwrap();
        let nsmax = 15_usize;
        let nfld = 3_usize;
        let plan = SpectralPlan::build(grid.clone(), nsmax).unwrap();
        let npoints = grid.npoints;

        let mut input = vec![0.0_f64; nfld * npoints];
        for f in 0..nfld {
            for i in 0..npoints {
                let x = (i as f64) * 0.11 + (f as f64) * 2.1;
                input[f * npoints + i] = 270.0 + 12.0 * x.sin() + 3.0 * (4.0 * x).cos();
            }
        }

        let kind = FilterKind::LowPass {
            cutoff: 9,
            selectivity: 1.0,
            exponent: 1.0,
        };

        // 1. At RSTRET = 1.0, fused stretched == fused diagonal < 1e-13.
        let unit_mat = StretchedFilterMatrix::build(nsmax, 1.0, &kind, None, Some(1e-12)).unwrap();
        let diag_profile = build_filter_profile(nsmax, &kind).unwrap();
        let fused_diag = plan
            .filter_diagonal(&input, nfld, Some((&diag_profile, 1)))
            .unwrap();
        let fused_unit_stret = plan.filter_stretched(&input, nfld, &unit_mat).unwrap();
        let diff_unit = fused_diag
            .iter()
            .zip(&fused_unit_stret)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            diff_unit < 1e-13,
            "RSTRET=1.0 fused vs diag diff = {diff_unit:e}"
        );

        // 2. At RSTRET = 2.0, fused stretched == unfused fit -> apply_spectral -> synthesis < 1e-13.
        let stret_mat = StretchedFilterMatrix::build(nsmax, 2.0, &kind, None, Some(1e-10)).unwrap();
        let fused_stret = plan.filter_stretched(&input, nfld, &stret_mat).unwrap();
        let coeffs = plan.fit(&input, nfld).unwrap();
        let filtered_coeffs = stret_mat.apply_spectral(&coeffs, nfld).unwrap();
        let unfused_stret = plan.synthesis(&filtered_coeffs, nfld).unwrap();
        let diff_stret = fused_stret
            .iter()
            .zip(&unfused_stret)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            diff_stret < 1e-13,
            "RSTRET=2.0 fused vs unfused diff = {diff_stret:e}"
        );

        // 3. Borrowed packed-slice grid filter matches owned StretchedFilterMatrix for f64 and f32.
        let (packed, _) = stret_mat.packed_blocks();
        let fused_packed_f64 = plan
            .filter_stretched_packed(&input, nfld, nsmax, &packed)
            .unwrap();
        let diff_packed_f64 = fused_stret
            .iter()
            .zip(&fused_packed_f64)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            diff_packed_f64 < 1e-13,
            "RSTRET=2.0 packed vs owned grid diff = {diff_packed_f64:e}"
        );

        let input_f32: Vec<f32> = input.iter().map(|&v| v as f32).collect();
        let owned_f32 = plan.filter_stretched(&input_f32, nfld, &stret_mat).unwrap();
        let packed_f32 = plan
            .filter_stretched_packed(&input_f32, nfld, nsmax, &packed)
            .unwrap();
        let diff_packed_f32 = owned_f32
            .iter()
            .zip(&packed_f32)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            diff_packed_f32 < 1e-6,
            "RSTRET=2.0 packed vs owned f32 grid diff = {diff_packed_f32:e}"
        );

        // Invalid packed length and truncation mismatch return errors.
        assert!(plan
            .filter_stretched_packed(&input, nfld, nsmax, &packed[..packed.len() - 1])
            .is_err());
        let smaller_mat =
            StretchedFilterMatrix::build(nsmax - 1, 2.0, &kind, None, Some(1e-10)).unwrap();
        let (smaller_packed, _) = smaller_mat.packed_blocks();
        assert!(plan
            .filter_stretched_packed(&input, nfld, nsmax - 1, &smaller_packed)
            .is_err());
    }

    #[test]
    fn large_batch_matches_single_field_across_all_kernels() {
        use crate::filter::{build_filter_profile, FilterKind, StretchedFilterMatrix};
        use crate::helmholtz::{stretched_map_factor_per_lat, HelmholtzOutputs, MapFactor};

        // O16 T15 has n_asym_scalar(trunc) == 0, reduced polar rings, and fast execution.
        // nfld = 40 > default max_fields_per_chunk (32) and >= 2 * rayon::current_num_threads()
        // exercises both chunk boundary splitting (32 + 8) and the zero-allocation large-batch
        // branch of `ftinv_multi_from_m_chunk` alongside reusable per-thread `ScratchMat` buffers.
        let grid = GaussianGridSpec::octahedral(32).unwrap();
        let trunc = 15_usize;
        let plan = SpectralPlan::build(grid.clone(), trunc).unwrap();
        let npoints = grid.npoints;
        let nspec2 = plan.geometry.nspec2;
        let nfld = 40_usize;

        {
            let _lock = crate::read_runtime_config_lock();
            assert_eq!(plan.choose_field_chunk(nfld, 10), 32);
        }

        let mut u_all = vec![0.0_f64; nfld * npoints];
        let mut v_all = vec![0.0_f64; nfld * npoints];
        let mut s_all = vec![0.0_f64; nfld * npoints];
        let mut vor_spec_all = vec![0.0_f64; nfld * nspec2];
        let mut div_spec_all = vec![0.0_f64; nfld * nspec2];

        for f in 0..nfld {
            let phase = (f as f64) * 0.37 + 0.13;
            for i in 0..npoints {
                let x = (i as f64) * 0.05 + phase;
                u_all[f * npoints + i] = 10.0 * x.sin() + 3.0 * (2.3 * x).cos();
                v_all[f * npoints + i] = -7.0 * (1.7 * x).cos() + 2.5 * (3.1 * x).sin();
                s_all[f * npoints + i] = 280.0 + 15.0 * (1.1 * x).sin() - 4.0 * (2.7 * x).cos();
            }
            let sp_v = synthetic_spectrum(trunc, 500 + f as u64);
            let sp_d = synthetic_spectrum(trunc, 900 + f as u64);
            vor_spec_all[f * nspec2..(f + 1) * nspec2].copy_from_slice(&sp_v);
            div_spec_all[f * nspec2..(f + 1) * nspec2].copy_from_slice(&sp_d);
            vor_spec_all[f * nspec2] = 0.0;
            div_spec_all[f * nspec2] = 0.0;
        }

        // 1. Scalar fit & synthesis
        let spec_batch = plan.fit(&s_all, nfld).unwrap();
        let gp_batch = plan.synthesis(&spec_batch, nfld).unwrap();

        // 2. Vordiv synthesis
        let uv_batch = plan
            .vordiv_synthesis(&vor_spec_all, &div_spec_all, nfld)
            .unwrap();

        // 3. Vector + scalar diagnostics (Part A vor/div + Part B scalar_ns/scalar_ew)
        let diag_batch = plan
            .vector_scalar_diagnostics(&u_all, &v_all, &s_all, nfld, nfld)
            .unwrap();

        // 4. Diagonal & stretched filters
        let kind = FilterKind::LowPass {
            cutoff: 8,
            selectivity: 1.0,
            exponent: 1.0,
        };
        let profile = build_filter_profile(trunc, &kind).unwrap();
        let filt_diag_batch = plan
            .filter_diagonal(&s_all, nfld, Some((&profile, 1)))
            .unwrap();
        let stret_mat = StretchedFilterMatrix::build(trunc, 1.5, &kind, None, Some(1e-10)).unwrap();
        let filt_stret_batch = plan.filter_stretched(&s_all, nfld, &stret_mat).unwrap();

        // 5. Stretched uv_to_vordiv + full 9-output Helmholtz decomposition
        let gm_lat = stretched_map_factor_per_lat(&plan.quadrature, 1.5).unwrap();
        let gm = MapFactor::PerLat(&gm_lat);
        let mut h_vor_spec = vec![0.0_f64; nfld * nspec2];
        let mut h_div_spec = vec![0.0_f64; nfld * nspec2];
        plan.uv_to_vordiv_spectral_into(&u_all, &v_all, nfld, gm, &mut h_vor_spec, &mut h_div_spec)
            .unwrap();

        let mut psi = vec![0.0_f64; nfld * npoints];
        let mut chi = vec![0.0_f64; nfld * npoints];
        let mut u_rot = vec![0.0_f64; nfld * npoints];
        let mut v_rot = vec![0.0_f64; nfld * npoints];
        let mut u_div = vec![0.0_f64; nfld * npoints];
        let mut v_div = vec![0.0_f64; nfld * npoints];
        let mut vo = vec![0.0_f64; nfld * npoints];
        let mut div = vec![0.0_f64; nfld * npoints];
        let mut ke = vec![0.0_f64; nfld * npoints];
        plan.helmholtz_decompose_into(
            &u_all,
            &v_all,
            nfld,
            gm,
            HelmholtzOutputs {
                psi: Some(&mut psi),
                chi: Some(&mut chi),
                u_rot: Some(&mut u_rot),
                v_rot: Some(&mut v_rot),
                u_div: Some(&mut u_div),
                v_div: Some(&mut v_div),
                vo: Some(&mut vo),
                div: Some(&mut div),
                ke: Some(&mut ke),
            },
        )
        .unwrap();

        let rel_diff = |a: &[f64], b: &[f64]| -> f64 {
            let scale = b.iter().map(|x| x.abs()).fold(1.0_f64, f64::max);
            max_abs_diff(a, b) / scale
        };

        // Verify representative indices across both chunks (0, 17, 31, 32, 39) match nfld=1 to < 1e-14 rel.
        for &f in &[0_usize, 17, 31, 32, 39] {
            let gp_r = f * npoints..(f + 1) * npoints;
            let sp_r = f * nspec2..(f + 1) * nspec2;

            let spec_1 = plan.fit(&s_all[gp_r.clone()], 1).unwrap();
            let gp_1 = plan.synthesis(&spec_1, 1).unwrap();
            let d_sp = rel_diff(&spec_batch[sp_r.clone()], &spec_1);
            let d_gp = rel_diff(&gp_batch[gp_r.clone()], &gp_1);
            assert!(d_sp < 1e-14, "f={f}: spec rel_diff={d_sp:e}");
            assert!(d_gp < 1e-14, "f={f}: gp rel_diff={d_gp:e}");

            let uv_1 = plan
                .vordiv_synthesis(&vor_spec_all[sp_r.clone()], &div_spec_all[sp_r.clone()], 1)
                .unwrap();
            let d_u = rel_diff(&uv_batch[gp_r.clone()], &uv_1[..npoints]);
            let d_v = rel_diff(
                &uv_batch[(nfld + f) * npoints..(nfld + f + 1) * npoints],
                &uv_1[npoints..],
            );
            assert!(d_u < 1e-14, "f={f}: u rel_diff={d_u:e}");
            assert!(d_v < 1e-14, "f={f}: v rel_diff={d_v:e}");

            let diag_1 = plan
                .vector_scalar_diagnostics(
                    &u_all[gp_r.clone()],
                    &v_all[gp_r.clone()],
                    &s_all[gp_r.clone()],
                    1,
                    1,
                )
                .unwrap();
            let d_vort = rel_diff(&diag_batch.vorticity[gp_r.clone()], &diag_1.vorticity);
            let d_div = rel_diff(&diag_batch.divergence[gp_r.clone()], &diag_1.divergence);
            let d_ns = rel_diff(&diag_batch.scalar_ns[gp_r.clone()], &diag_1.scalar_ns);
            let d_ew = rel_diff(&diag_batch.scalar_ew[gp_r.clone()], &diag_1.scalar_ew);
            assert!(d_vort < 1e-14, "f={f}: vort rel_diff={d_vort:e}");
            assert!(d_div < 1e-14, "f={f}: div rel_diff={d_div:e}");
            assert!(d_ns < 1e-14, "f={f}: ns rel_diff={d_ns:e}");
            assert!(d_ew < 1e-14, "f={f}: ew rel_diff={d_ew:e}");

            let fd_1 = plan
                .filter_diagonal(&s_all[gp_r.clone()], 1, Some((&profile, 1)))
                .unwrap();
            let fs_1 = plan
                .filter_stretched(&s_all[gp_r.clone()], 1, &stret_mat)
                .unwrap();
            let d_fd = rel_diff(&filt_diag_batch[gp_r.clone()], &fd_1);
            let d_fs = rel_diff(&filt_stret_batch[gp_r.clone()], &fs_1);
            assert!(d_fd < 1e-14, "f={f}: filt_diag rel_diff={d_fd:e}");
            assert!(d_fs < 1e-14, "f={f}: filt_stret rel_diff={d_fs:e}");

            let mut v1_sp = vec![0.0_f64; nspec2];
            let mut d1_sp = vec![0.0_f64; nspec2];
            plan.uv_to_vordiv_spectral_into(
                &u_all[gp_r.clone()],
                &v_all[gp_r.clone()],
                1,
                gm,
                &mut v1_sp,
                &mut d1_sp,
            )
            .unwrap();
            let d_vsp = rel_diff(&h_vor_spec[sp_r.clone()], &v1_sp);
            let d_dsp = rel_diff(&h_div_spec[sp_r.clone()], &d1_sp);
            assert!(d_vsp < 1e-14, "f={f}: h_vor_spec rel_diff={d_vsp:e}");
            assert!(d_dsp < 1e-14, "f={f}: h_div_spec rel_diff={d_dsp:e}");

            let (mut p1, mut c1, mut ur1, mut vr1, mut ud1, mut vd1, mut vo1, mut dv1, mut ke1) = (
                vec![0.0_f64; npoints],
                vec![0.0_f64; npoints],
                vec![0.0_f64; npoints],
                vec![0.0_f64; npoints],
                vec![0.0_f64; npoints],
                vec![0.0_f64; npoints],
                vec![0.0_f64; npoints],
                vec![0.0_f64; npoints],
                vec![0.0_f64; npoints],
            );
            plan.helmholtz_decompose_into(
                &u_all[gp_r.clone()],
                &v_all[gp_r.clone()],
                1,
                gm,
                HelmholtzOutputs {
                    psi: Some(&mut p1),
                    chi: Some(&mut c1),
                    u_rot: Some(&mut ur1),
                    v_rot: Some(&mut vr1),
                    u_div: Some(&mut ud1),
                    v_div: Some(&mut vd1),
                    vo: Some(&mut vo1),
                    div: Some(&mut dv1),
                    ke: Some(&mut ke1),
                },
            )
            .unwrap();
            let d_psi = rel_diff(&psi[gp_r.clone()], &p1);
            let d_chi = rel_diff(&chi[gp_r.clone()], &c1);
            let d_ur = rel_diff(&u_rot[gp_r.clone()], &ur1);
            let d_vr = rel_diff(&v_rot[gp_r.clone()], &vr1);
            let d_ud = rel_diff(&u_div[gp_r.clone()], &ud1);
            let d_vd = rel_diff(&v_div[gp_r.clone()], &vd1);
            let d_vo = rel_diff(&vo[gp_r.clone()], &vo1);
            let d_dv = rel_diff(&div[gp_r.clone()], &dv1);
            let d_ke = max_abs_diff(&ke[gp_r.clone()], &ke1);
            assert!(d_psi < 1e-14, "f={f}: psi rel_diff={d_psi:e}");
            assert!(d_chi < 1e-14, "f={f}: chi rel_diff={d_chi:e}");
            assert!(d_ur < 1e-14, "f={f}: u_rot rel_diff={d_ur:e}");
            assert!(d_vr < 1e-14, "f={f}: v_rot rel_diff={d_vr:e}");
            assert!(d_ud < 1e-14, "f={f}: u_div rel_diff={d_ud:e}");
            assert!(d_vd < 1e-14, "f={f}: v_div rel_diff={d_vd:e}");
            assert!(d_vo < 1e-14, "f={f}: vo rel_diff={d_vo:e}");
            assert!(d_dv < 1e-14, "f={f}: div rel_diff={d_dv:e}");
            assert!(d_ke == 0.0_f64, "f={f}: ke diff={d_ke:e}");
        }
    }

    #[test]
    fn odd_tile_and_odd_trunc_and_per_point_gm_exact() {
        use crate::helmholtz::{stretched_map_factor_grid, HelmholtzOutputs, MapFactor};

        // nlat = 30 -> ndgnh = 15 (tiles 4 + 4 + 4 + 3 in both NH and SH, testing k < 4 tail tiles);
        // trunc = 14 -> trunc + 1 = 15 (odd wavenumber count, testing middle slot in map_wavenumbers_balanced).
        for (label, grid) in [
            ("F15 T14", GaussianGridSpec::regular(30, 60).unwrap()),
            ("O15 T14", GaussianGridSpec::octahedral(30).unwrap()),
        ] {
            let trunc = 14_usize;
            let plan = SpectralPlan::build(grid.clone(), trunc).unwrap();
            let npoints = grid.npoints;
            let nfld = 5_usize;

            let mut u = vec![0.0_f64; nfld * npoints];
            let mut v = vec![0.0_f64; nfld * npoints];
            let mut s = vec![0.0_f64; nfld * npoints];
            for f in 0..nfld {
                for i in 0..npoints {
                    let x = (i as f64) * 0.07 + (f as f64) * 0.41;
                    u[f * npoints + i] = 8.0 * x.sin() - 2.0 * (1.9 * x).cos();
                    v[f * npoints + i] = 5.0 * (1.3 * x).cos() + 3.0 * (2.5 * x).sin();
                    s[f * npoints + i] = 300.0 + 10.0 * (0.9 * x).sin();
                }
            }

            let diag_b = plan
                .vector_scalar_diagnostics(&u, &v, &s, nfld, nfld)
                .unwrap();
            let gm_pt = stretched_map_factor_grid(&plan.quadrature, &grid, 1.4).unwrap();
            let gm = MapFactor::PerPoint(&gm_pt);
            let (mut psi, mut chi, mut ur, mut vr, mut ud, mut vd, mut vo, mut dv) = (
                vec![0.0_f64; nfld * npoints],
                vec![0.0_f64; nfld * npoints],
                vec![0.0_f64; nfld * npoints],
                vec![0.0_f64; nfld * npoints],
                vec![0.0_f64; nfld * npoints],
                vec![0.0_f64; nfld * npoints],
                vec![0.0_f64; nfld * npoints],
                vec![0.0_f64; nfld * npoints],
            );
            plan.helmholtz_decompose_into(
                &u,
                &v,
                nfld,
                gm,
                HelmholtzOutputs {
                    psi: Some(&mut psi),
                    chi: Some(&mut chi),
                    u_rot: Some(&mut ur),
                    v_rot: Some(&mut vr),
                    u_div: Some(&mut ud),
                    v_div: Some(&mut vd),
                    vo: Some(&mut vo),
                    div: Some(&mut dv),
                    ke: None,
                },
            )
            .unwrap();

            let rel_diff = |a: &[f64], b: &[f64]| -> f64 {
                let scale = b.iter().map(|x| x.abs()).fold(1.0_f64, f64::max);
                max_abs_diff(a, b) / scale
            };
            for f in [0_usize, 2, 4] {
                let r = f * npoints..(f + 1) * npoints;
                let diag_1 = plan
                    .vector_scalar_diagnostics(&u[r.clone()], &v[r.clone()], &s[r.clone()], 1, 1)
                    .unwrap();
                assert!(
                    rel_diff(&diag_b.vorticity[r.clone()], &diag_1.vorticity) < 1e-14,
                    "{label} f={f}: vort"
                );
                assert!(
                    rel_diff(&diag_b.divergence[r.clone()], &diag_1.divergence) < 1e-14,
                    "{label} f={f}: div"
                );
                assert!(
                    rel_diff(&diag_b.scalar_ns[r.clone()], &diag_1.scalar_ns) < 1e-14,
                    "{label} f={f}: ns"
                );
                assert!(
                    rel_diff(&diag_b.scalar_ew[r.clone()], &diag_1.scalar_ew) < 1e-14,
                    "{label} f={f}: ew"
                );

                let (mut p1, mut c1, mut ur1, mut vr1, mut ud1, mut vd1, mut vo1, mut dv1) = (
                    vec![0.0_f64; npoints],
                    vec![0.0_f64; npoints],
                    vec![0.0_f64; npoints],
                    vec![0.0_f64; npoints],
                    vec![0.0_f64; npoints],
                    vec![0.0_f64; npoints],
                    vec![0.0_f64; npoints],
                    vec![0.0_f64; npoints],
                );
                plan.helmholtz_decompose_into(
                    &u[r.clone()],
                    &v[r.clone()],
                    1,
                    gm,
                    HelmholtzOutputs {
                        psi: Some(&mut p1),
                        chi: Some(&mut c1),
                        u_rot: Some(&mut ur1),
                        v_rot: Some(&mut vr1),
                        u_div: Some(&mut ud1),
                        v_div: Some(&mut vd1),
                        vo: Some(&mut vo1),
                        div: Some(&mut dv1),
                        ke: None,
                    },
                )
                .unwrap();
                assert!(rel_diff(&psi[r.clone()], &p1) < 1e-14, "{label} f={f}: psi");
                assert!(rel_diff(&chi[r.clone()], &c1) < 1e-14, "{label} f={f}: chi");
                assert!(rel_diff(&ur[r.clone()], &ur1) < 1e-14, "{label} f={f}: ur");
                assert!(rel_diff(&vr[r.clone()], &vr1) < 1e-14, "{label} f={f}: vr");
                assert!(rel_diff(&ud[r.clone()], &ud1) < 1e-14, "{label} f={f}: ud");
                assert!(rel_diff(&vd[r.clone()], &vd1) < 1e-14, "{label} f={f}: vd");
                assert!(rel_diff(&vo[r.clone()], &vo1) < 1e-14, "{label} f={f}: vo");
                assert!(rel_diff(&dv[r.clone()], &dv1) < 1e-14, "{label} f={f}: dv");
            }
        }
    }

    #[test]
    fn fused_bandpass_grid_matches_fit_bandpass_synthesis() {
        use crate::filter::apply_bandpass_spectral;

        let grids = [
            (GaussianGridSpec::regular(32, 64).unwrap(), 15_usize, "F16"),
            (GaussianGridSpec::octahedral(32).unwrap(), 15_usize, "O16"),
        ];
        let cases = [
            (0_usize, 15_usize, 0_usize, 15_usize),
            (2, 7, 4, 11),
            (3, 3, 3, 3),     // symmetric only
            (3, 3, 4, 4),     // antisymmetric only
            (0, 0, 1, 1),     // m=0 antisymmetric only
            (10, 15, 10, 15), // high-m skipping polar reduced rings
            (10, 12, 0, 5),   // empty band
        ];

        for (grid, trunc, label) in grids {
            let plan = SpectralPlan::build(grid.clone(), trunc).unwrap();
            let nspec2 = plan.geometry.nspec2;
            let nfld = 3_usize;
            let mut coeffs = vec![0.0_f64; nfld * nspec2];
            for f in 0..nfld {
                let mut pos = 0_usize;
                for m in 0..=trunc {
                    for n in m..=trunc {
                        let phase = (f as f64 + 1.0) * 0.61 + (m as f64) * 0.37 + (n as f64) * 0.23;
                        coeffs[f * nspec2 + pos] = phase.sin() / ((n + 1) as f64);
                        if m > 0 {
                            coeffs[f * nspec2 + pos + 1] = phase.cos() / ((n + 1) as f64);
                        }
                        pos += 2;
                    }
                }
            }
            let gp = plan.synthesis(&coeffs, nfld).unwrap();
            let scale = gp.iter().map(|x| x.abs()).fold(1.0_f64, f64::max);

            for &(min_m, max_m, min_n, max_n) in &cases {
                let fitted = plan.fit(&gp, nfld).unwrap();
                let masked =
                    apply_bandpass_spectral(&fitted, nfld, trunc, min_m, max_m, min_n, max_n)
                        .unwrap();
                let expected = plan.synthesis(&masked, nfld).unwrap();
                let fused = plan
                    .filter_bandpass(&gp, nfld, min_m, max_m, min_n, max_n)
                    .unwrap();
                let diff = max_abs_diff(&fused, &expected);
                assert!(
                    diff / scale < 1e-13,
                    "{label} band=({min_m},{max_m},{min_n},{max_n}): rel diff = {:e}",
                    diff / scale
                );
            }

            // Native f32 fused bandpass matches f64 to < 1e-5 relative.
            let gp_f32: Vec<f32> = gp.iter().map(|&v| v as f32).collect();
            let fused_f64 = plan.filter_bandpass(&gp, nfld, 2, 7, 4, 11).unwrap();
            let fused_f32 = plan.filter_bandpass(&gp_f32, nfld, 2, 7, 4, 11).unwrap();
            let diff_f32 = fused_f32
                .iter()
                .zip(&fused_f64)
                .map(|(&a, &b)| (f64::from(a) - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                diff_f32 / scale < 1e-5,
                "{label} f32 rel diff = {:e}",
                diff_f32 / scale
            );
        }
    }

    #[test]
    fn explicit_cubic_and_linear_truncation_bounds_roundtrip_on_f32_and_o32() {
        for (label, grid, trunc, scalar_tol, wind_tol) in [
            (
                "F32 T42",
                GaussianGridSpec::regular(64, 128).unwrap(),
                42_usize,
                1.0e-13_f64,
                1.0e-12_f64,
            ),
            (
                "F32 T63",
                GaussianGridSpec::regular(64, 128).unwrap(),
                63_usize,
                1.0e-13_f64,
                1.0e-12_f64,
            ),
            (
                "O32 T42",
                GaussianGridSpec::octahedral(64).unwrap(),
                42_usize,
                1.0e-8_f64,
                1.0e-7_f64,
            ),
            (
                "O32 T63",
                GaussianGridSpec::octahedral(64).unwrap(),
                63_usize,
                5.0e-2_f64,
                5.0e-2_f64,
            ),
        ] {
            let plan = SpectralPlan::build(grid.clone(), trunc).unwrap();
            let nspec2 = plan.geometry.nspec2;
            let npoints = plan.geometry.grid.npoints;
            let max_nloen = plan.geometry.grid.max_nloen();
            for jgl in 0..grid.nlat {
                assert!(plan.geometry.nmen[jgl] <= (grid.nloen[jgl] - 1) / 2);
                assert!(plan.geometry.nmen[jgl] < grid.nloen[jgl] / 2 + 1);
            }
            assert_eq!(plan.geometry.ndglu.len(), trunc + 1);
            assert!(plan.geometry.ndglu[trunc] >= 1);
            assert!(max_nloen >= 2 * trunc + 2);

            // Scalar synthesis -> fit roundtrip in f64 and f32.
            let spec_in = synthetic_spectrum(trunc, (910 + trunc) as u64);
            let gp = plan.synthesis(&spec_in, 1).unwrap();
            let spec_rt = plan.fit(&gp, 1).unwrap();
            let spec_scale = spec_in.iter().map(|x| x.abs()).fold(1.0_f64, f64::max);
            let spec_err = max_abs_diff(&spec_in, &spec_rt);
            assert!(
                spec_err / spec_scale < scalar_tol,
                "{label}: scalar roundtrip rel err {:e} >= {scalar_tol:e}",
                spec_err / spec_scale
            );

            let gp_f32: Vec<f32> = gp.iter().map(|&v| v as f32).collect();
            let spec_f32 = plan.fit(&gp_f32, 1).unwrap();
            let gp_f32_rt = plan.synthesis(&spec_f32, 1).unwrap();
            let gp_f64_rt = plan.synthesis(&spec_rt, 1).unwrap();
            let gp_scale = gp_f64_rt.iter().map(|x| x.abs()).fold(1.0_f64, f64::max);
            let gp_f32_err = gp_f32_rt
                .iter()
                .zip(&gp_f64_rt)
                .map(|(&a, &b)| (f64::from(a) - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                gp_f32_err / gp_scale < 1.0e-5,
                "{label}: f32 roundtrip rel err {:e}",
                gp_f32_err / gp_scale
            );

            // Wind synthesis -> vector_scalar_diagnostics roundtrip up to T63.
            let mut vor_spec = synthetic_spectrum(trunc, (920 + trunc) as u64);
            let mut div_spec = synthetic_spectrum(trunc, (930 + trunc) as u64);
            vor_spec[0] = 0.0;
            vor_spec[1] = 0.0;
            div_spec[0] = 0.0;
            div_spec[1] = 0.0;
            for v in vor_spec.iter_mut().chain(div_spec.iter_mut()) {
                *v *= 1.0e-5;
            }
            let vor_gp_ref = plan.synthesis(&vor_spec, 1).unwrap();
            let div_gp_ref = plan.synthesis(&div_spec, 1).unwrap();
            let uv = plan.vordiv_synthesis(&vor_spec, &div_spec, 1).unwrap();
            let diag = plan
                .vector_scalar_diagnostics(
                    &uv[..npoints],
                    &uv[npoints..],
                    &vec![1.0_f64; npoints],
                    1,
                    1,
                )
                .unwrap();
            let vor_scale = vor_gp_ref.iter().map(|x| x.abs()).fold(1.0e-30, f64::max);
            let div_scale = div_gp_ref.iter().map(|x| x.abs()).fold(1.0e-30, f64::max);
            let vor_err = max_abs_diff(&vor_gp_ref, &diag.vorticity);
            let div_err = max_abs_diff(&div_gp_ref, &diag.divergence);
            assert!(
                vor_err / vor_scale < wind_tol,
                "{label}: vor roundtrip rel err {:e} >= {wind_tol:e}",
                vor_err / vor_scale
            );
            assert!(
                div_err / div_scale < wind_tol,
                "{label}: div roundtrip rel err {:e} >= {wind_tol:e}",
                div_err / div_scale
            );
            assert_eq!(nspec2, (trunc + 1) * (trunc + 2));
        }
    }

    #[test]
    fn spectral_cache_set_max_entries_and_sync_limits() {
        let cache = SpectralPlanCache::with_capacity(4);
        let g1 = GaussianGridSpec::regular(8, 16).unwrap();
        let g2 = GaussianGridSpec::regular(12, 24).unwrap();
        let g3 = GaussianGridSpec::regular(16, 32).unwrap();
        let p1 = cache.get_or_build(g1.clone(), 5).unwrap();
        let p2 = cache.get_or_build(g2.clone(), 7).unwrap();
        let p3 = cache.get_or_build(g3.clone(), 11).unwrap();
        assert_eq!(cache.len(), 3);
        let p1_hit = cache.get_or_build(g1.clone(), 5).unwrap();
        assert!(Arc::ptr_eq(&p1, &p1_hit));

        cache.set_max_entries(2);
        assert_eq!(cache.len(), 2);
        let p3_hit = cache.get_or_build(g3, 11).unwrap();
        assert!(Arc::ptr_eq(&p3, &p3_hit));
        let p2_rebuilt = cache.get_or_build(g2, 7).unwrap();
        assert!(!Arc::ptr_eq(&p2, &p2_rebuilt));

        // Verify sync_cache_limits shrinks an already-initialized global cache cleanly.
        let global = global_spectral_cache();
        let _ = global
            .get_or_build(GaussianGridSpec::regular(8, 16).unwrap(), 5)
            .unwrap();
        let _ = global
            .get_or_build(GaussianGridSpec::regular(12, 24).unwrap(), 7)
            .unwrap();
        crate::with_runtime_config(
            |cfg| cfg.spectral_plan_cache_size = 1,
            || {
                sync_cache_limits();
                assert!(global.len() <= 1);
            },
        );
        {
            let _lock = crate::read_runtime_config_lock();
            sync_cache_limits();
        }
    }

    #[test]
    fn spectral_cache_byte_budget_eviction_and_oversized_retention() {
        let g1 = GaussianGridSpec::regular(8, 16).unwrap();
        let g2 = GaussianGridSpec::regular(12, 24).unwrap();
        let p1_raw = SpectralPlan::build(g1.clone(), 5).unwrap();
        let p2_raw = SpectralPlan::build(g2.clone(), 7).unwrap();
        let b1 = p1_raw.estimated_bytes();
        let b2 = p2_raw.estimated_bytes();
        assert!(b1 > 0 && b2 > b1);

        // Allow 4 entries, but cap bytes so only 1 plan fits alongside b2.
        let cache = SpectralPlanCache::new_with_limits(4, b2);
        let p1 = cache.get_or_build(g1.clone(), 5).unwrap();
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.total_bytes(), b1);

        // Inserting p2 exceeds b2 when combined with p1 -> stale p1 evicted, p2 retained.
        let p2 = cache.get_or_build(g2.clone(), 7).unwrap();
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.total_bytes(), b2);
        assert!(Arc::ptr_eq(
            &p2,
            &cache.get_or_build(g2.clone(), 7).unwrap()
        ));

        // Oversized single plan (budget = 1 byte) must NOT be evicted before returning.
        let tiny = SpectralPlanCache::new_with_limits(4, 1);
        let _ = tiny.get_or_build(g1.clone(), 5).unwrap();
        assert_eq!(tiny.len(), 1);
        assert_eq!(tiny.total_bytes(), b1);
        let p2_over = tiny.get_or_build(g2, 7).unwrap();
        assert_eq!(tiny.len(), 1);
        assert_eq!(tiny.total_bytes(), b2);
        assert!(!Arc::ptr_eq(&p1, &p2_over));
    }

    #[test]
    fn choose_field_chunk_respects_runtime_config() {
        let grid = GaussianGridSpec::regular(16, 32).unwrap();
        let plan = SpectralPlan::build(grid, 11).unwrap();
        let per_field = plan.fourier_bytes_per_field();

        crate::with_runtime_config(
            |cfg| {
                cfg.max_fields_per_chunk = 5;
                cfg.fourier_scratch_bytes = per_field * 64;
            },
            || {
                assert_eq!(plan.choose_field_chunk(40, 1), 5);
            },
        );

        crate::with_runtime_config(
            |cfg| {
                cfg.max_fields_per_chunk = 32;
                cfg.fourier_scratch_bytes = per_field * 3;
            },
            || {
                assert_eq!(plan.choose_field_chunk(40, 1), 3);
                assert_eq!(plan.choose_field_chunk(40, 2), 1);
            },
        );
    }

    #[test]
    fn ftinv_lat_tile_invariance() {
        let grid = GaussianGridSpec::octahedral(32).unwrap();
        let trunc = 15_usize;
        let plan = SpectralPlan::build(grid, trunc).unwrap();
        let nspec2 = plan.geometry.nspec2;
        let nfld = 4_usize;
        let mut coeffs = Vec::with_capacity(nfld * nspec2);
        for f in 0..nfld {
            coeffs.extend_from_slice(&synthetic_spectrum(trunc, 300 + f as u64));
        }

        let reference = crate::with_runtime_config(
            |cfg| cfg.ftinv_lat_tile = 4,
            || plan.synthesis(&coeffs, nfld).unwrap(),
        );
        for &tile in &[1_usize, 3, 7] {
            let got = crate::with_runtime_config(
                |cfg| cfg.ftinv_lat_tile = tile,
                || plan.synthesis(&coeffs, nfld).unwrap(),
            );
            assert!(max_abs_diff(&got, &reference) == 0.0, "tile={tile}");
        }
    }

    #[test]
    fn f32_symmetric_and_antisymmetric_gaussian_weight_parity() {
        let grid = GaussianGridSpec::regular(32, 64).unwrap();
        let trunc = 15_usize;
        let plan = SpectralPlan::build(grid, trunc).unwrap();
        let nspec2 = plan.geometry.nspec2;

        // Build pure symmetric (even n-m) and pure antisymmetric (odd n-m) spectra
        let base_spec = synthetic_spectrum(trunc, 77);
        let mut sym_spec = vec![0.0_f64; nspec2];
        let mut asym_spec = vec![0.0_f64; nspec2];
        for m in 0..=trunc {
            let m_off = plan.geometry.m_offsets[m];
            for n in m..=trunc {
                let idx = m_off + 2 * (n - m);
                if (n - m) % 2 == 0 {
                    sym_spec[idx] = base_spec[idx];
                    sym_spec[idx + 1] = base_spec[idx + 1];
                } else {
                    asym_spec[idx] = base_spec[idx];
                    asym_spec[idx + 1] = base_spec[idx + 1];
                }
            }
        }

        let mut two_specs = Vec::with_capacity(2 * nspec2);
        two_specs.extend_from_slice(&sym_spec);
        two_specs.extend_from_slice(&asym_spec);

        let gp_f64 = plan.synthesis(&two_specs, 2).unwrap();
        let gp_f32: Vec<f32> = gp_f64.iter().map(|&v| v as f32).collect();

        let fit_f64 = plan.fit(&gp_f64, 2).unwrap();
        let fit_f32 = plan.fit(&gp_f32, 2).unwrap();

        // Both symmetric and antisymmetric paths apply Gaussian weights in f64 identically
        // and achieve full f32 precision (~1e-6) with zero parity cross-leakage.
        let mut max_sym_err = 0.0_f64;
        let mut max_asym_err = 0.0_f64;
        let mut max_leak = 0.0_f64;
        for m in 0..=trunc {
            let m_off = plan.geometry.m_offsets[m];
            for n in m..=trunc {
                let idx = m_off + 2 * (n - m);
                if (n - m) % 2 == 0 {
                    for c in 0..2 {
                        max_sym_err =
                            max_sym_err.max((fit_f32[idx + c] as f64 - fit_f64[idx + c]).abs());
                        max_leak = max_leak.max((fit_f32[nspec2 + idx + c] as f64).abs());
                    }
                } else {
                    for c in 0..2 {
                        max_asym_err = max_asym_err.max(
                            (fit_f32[nspec2 + idx + c] as f64 - fit_f64[nspec2 + idx + c]).abs(),
                        );
                        max_leak = max_leak.max((fit_f32[idx + c] as f64).abs());
                    }
                }
            }
        }
        assert!(
            max_sym_err < 1.0e-6,
            "sym f32/f64 weight diff={max_sym_err:e}"
        );
        assert!(
            max_asym_err < 1.0e-6,
            "asym f32/f64 weight diff={max_asym_err:e}"
        );
        assert!(max_leak < 1.0e-6, "parity leakage={max_leak:e}");
    }

    #[test]
    fn spectral_plan_rejects_non_monotonic_symmetric_pl_without_panic() {
        // Linear mode (nsmax >= ndgl - 1): previously panicked with OOB/underflow.
        let g_lin = GaussianGridSpec::from_nloen(vec![20, 12, 12, 20]).unwrap();
        assert!(matches!(
            SpectralPlan::build(g_lin, 7),
            Err(FullposError::InvalidGrid(_))
        ));

        // Quadratic mode: previously clamped nmen above FFT Nyquist limit.
        let g_quad = GaussianGridSpec::from_nloen(vec![24, 10, 10, 10, 10, 10, 10, 24]).unwrap();
        assert!(matches!(
            SpectralPlan::build(g_quad, 5),
            Err(FullposError::InvalidGrid(_))
        ));

        // Cubic mode: previously clamped nmen above FFT Nyquist limit.
        let g_cub = GaussianGridSpec::from_nloen(vec![32, 6, 6, 6, 6, 6, 6, 32]).unwrap();
        assert!(matches!(
            SpectralPlan::build(g_cub, 4),
            Err(FullposError::InvalidGrid(_))
        ));
    }

    #[test]
    fn fused_zero_weight_and_empty_bandpass_propagate_nonfinite_inputs() {
        let spec = GaussianGridSpec::regular(16, 32).unwrap();
        let trunc = 7_usize;
        let plan = SpectralPlan::build(spec.clone(), trunc).unwrap();
        let npts = plan.geometry.grid.npoints;
        let zero_prof = vec![0.0_f64; trunc + 1];

        let mut gp_f64 = vec![1.0_f64; 2 * npts];
        gp_f64[5] = f64::NAN;
        let out_diag = plan
            .filter_diagonal(&gp_f64, 2, Some((&zero_prof, 1)))
            .unwrap();
        assert!(out_diag[..npts].iter().all(|v| v.is_nan()));
        assert!(out_diag[npts..].iter().all(|&v| v == 0.0));

        let mut gp_inf = vec![1.0_f32; 2 * npts];
        gp_inf[npts + 7] = f32::INFINITY;
        let out_bp = plan.filter_bandpass(&gp_inf, 2, 4, 5, 0, 3).unwrap();
        assert!(out_bp[..npts].iter().all(|&v| v == 0.0));
        assert!(out_bp[npts..].iter().all(|v| v.is_nan()));

        // Non-empty passband skipping polar rings (O16 with min_m = 12) must also propagate NaN.
        let o16 = GaussianGridSpec::octahedral(32).unwrap();
        let o16_plan = SpectralPlan::build(o16, 15).unwrap();
        let mut gp_o16 = vec![1.0_f64; 2 * o16_plan.geometry.grid.npoints];
        gp_o16[0] = f64::NAN;
        let out_o16 = o16_plan
            .filter_bandpass(&gp_o16, 2, 12, 15, 12, 15)
            .unwrap();
        assert!(out_o16[..o16_plan.geometry.grid.npoints]
            .iter()
            .all(|v| v.is_nan()));
    }

    #[test]
    fn spectral_into_entrypoints_reject_usize_overflow_lengths() {
        let spec = GaussianGridSpec::regular(8, 16).unwrap();
        let plan = SpectralPlan::build(spec, 3).unwrap();
        let mut out = Vec::<f64>::new();
        assert!(matches!(
            plan.fit_into(&[], usize::MAX, &mut out),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            plan.synthesis_into(&[], usize::MAX, &mut out),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            plan.vordiv_synthesis_into(&[], &[], usize::MAX, &mut out),
            Err(FullposError::InvalidArgument(_))
        ));
    }
}
