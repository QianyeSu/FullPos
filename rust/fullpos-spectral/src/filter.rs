//! Authentic OpenIFS CY49R1 `FPFILTER` / `CPFPFILTER` / `SPOS` spectral filtering.
//!
//! Reference upstream routines:
//! - `extern/fullpos/upstream/arpifs/fullpos/fpfilter.F90` (Gaussian and low-pass/THX profiles)
//! - `extern/fullpos/upstream/arpifs/fullpos/cpfpfilter.F90` (`DILAT_MAPPING`, `DILAT_CALC`,
//!   `DILAT_DEVIATION`, `PFPMAT` construction on Schmidt-stretched spheres)
//! - `extern/fullpos/upstream/arpifs/fullpos/spos.F90` (per-wavenumber block-matrix application)
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/suleg_mod.F90` (Schmidt
//!   conformal stretching latitude map `ZSTRETMU`)

use std::sync::{Arc, OnceLock};

use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, MatRef, Par};
use fullpos_core::{nspec2_for_truncation, FullposError, FullposFloat, Result};
use rayon::prelude::*;

use crate::engine::{map_wavenumbers_balanced, should_parallelize, ScratchMat};
use crate::gauss::sugaw;
use crate::legendre::{eval_legendre_on_mus, eval_legendre_split_nh};

/// Maximum number of [`StretchedFilterMatrix`] instances retained in the global LRU cache.
pub const DEFAULT_MAX_CACHED_FILTERS: usize = 8;

/// Maximum fields processed per `faer` DGEMM chunk when applying stretched filter blocks.
const APPLY_FIELD_CHUNK: usize = 32;

/// Diagonal spectral filter profile specification matching OpenIFS `FPFILTER`.
#[derive(Debug, Clone)]
pub enum FilterKind {
    /// Sharp triangular truncation: `1.0` for `n <= cutoff`, `0.0` for `n > cutoff`.
    Truncation { cutoff: usize },
    /// OpenIFS `FPFILTER` Gaussian profile (`LDBED = .FALSE.`):
    /// `exp(-0.5 * exponent * n^2 / min(max_trunc, cutoff)^2)`.
    Gaussian {
        cutoff: Option<usize>,
        exponent: f64,
    },
    /// OpenIFS `FPFILTER` low-pass / THX profile (`LDBED = .TRUE.`):
    /// `0.5 * (1.0 - tanh(exp(-exponent * selectivity) * (n - cutoff)))`.
    LowPass {
        cutoff: usize,
        selectivity: f64,
        exponent: f64,
    },
    /// ECMWF MIR `CesaroSummationFilter` (`filter.sh-cesaro-summation-filter`):
    /// `f[n] = 1` for `n < tmin`, `f[n] = f[n - 1] * (T - n + 1) / (T - n + 1 + k)` for `tmin <= n <= T`.
    Cesaro { k: f64, tmin: usize },
    /// Explicit total-wavenumber weights `w[0..=max_trunc]`.
    Custom(Vec<f64>),
}

/// Build a sharp triangular truncation profile of length `max_trunc + 1`:
/// `1.0` for `n <= cutoff`, `0.0` for `n > cutoff`.
pub fn truncation_filter_profile(max_trunc: usize, cutoff: usize) -> Result<Vec<f64>> {
    if cutoff > max_trunc {
        return Err(FullposError::InvalidArgument(format!(
            "cutoff {cutoff} must be between 0 and max_trunc {max_trunc}"
        )));
    }
    let mut profile = vec![0.0_f64; max_trunc + 1];
    for w in &mut profile[..=cutoff] {
        *w = 1.0_f64;
    }
    Ok(profile)
}

/// Build an OpenIFS `FPFILTER` Gaussian profile (`LDBED = .FALSE.`, `fpfilter.F90:98-105`).
pub fn gaussian_filter_profile(
    max_trunc: usize,
    cutoff: Option<usize>,
    exponent: f64,
) -> Result<Vec<f64>> {
    if !exponent.is_finite() || exponent < 0.0_f64 {
        return Err(FullposError::InvalidArgument(format!(
            "gaussian filter exponent must be finite and >= 0.0, got {exponent}"
        )));
    }
    let resolved_cutoff = cutoff.unwrap_or(max_trunc);
    if resolved_cutoff > max_trunc {
        return Err(FullposError::InvalidArgument(format!(
            "cutoff {resolved_cutoff} must be between 0 and max_trunc {max_trunc}"
        )));
    }
    let scale = max_trunc.min(resolved_cutoff);
    if scale == 0 {
        return Ok(vec![1.0_f64; max_trunc + 1]);
    }
    let scale_sq = (scale as f64) * (scale as f64);
    let zk = -0.5_f64 * exponent / scale_sq;
    let mut profile = Vec::with_capacity(max_trunc + 1);
    for n in 0..=max_trunc {
        let nf = n as f64;
        profile.push((zk * nf * nf).exp());
    }
    Ok(profile)
}

/// Build an OpenIFS `FPFILTER` low-pass / THX profile (`LDBED = .TRUE.`, `fpfilter.F90:88-95`).
pub fn low_pass_filter_profile(
    max_trunc: usize,
    cutoff: usize,
    selectivity: f64,
    exponent: f64,
) -> Result<Vec<f64>> {
    if !selectivity.is_finite() {
        return Err(FullposError::InvalidArgument(format!(
            "low-pass selectivity must be finite, got {selectivity}"
        )));
    }
    if !exponent.is_finite() {
        return Err(FullposError::InvalidArgument(format!(
            "low-pass exponent must be finite, got {exponent}"
        )));
    }
    if cutoff > max_trunc {
        return Err(FullposError::InvalidArgument(format!(
            "cutoff {cutoff} must be between 0 and max_trunc {max_trunc}"
        )));
    }
    let zk = (-exponent * selectivity).exp();
    let cutoff_f = cutoff as f64;
    let mut profile = Vec::with_capacity(max_trunc + 1);
    for n in 0..=max_trunc {
        let val = if n == cutoff {
            0.5_f64
        } else {
            0.5_f64 * (1.0_f64 - (zk * (n as f64 - cutoff_f)).tanh())
        };
        profile.push(val);
    }
    Ok(profile)
}

/// Build an ECMWF MIR `CesaroSummationFilter` (`filter.sh-cesaro-summation-filter`) profile
/// of length `trunc + 1` matching `ecmwf/mir` `src/mir/action/filter/CesaroSummationFilter.cc`
/// verbatim:
/// - `filter[n] = 1.0` for `0 <= n < tmin`
/// - `filter[n] = filter[n - 1] * (trunc - n + 1) / (trunc - n + 1 + k)` for `tmin <= n <= trunc`
///
/// Requires finite `k >= 0.0` and `1 <= tmin <= trunc`.
pub fn cesaro_filter_profile(trunc: usize, k: f64, tmin: usize) -> Result<Vec<f64>> {
    if !k.is_finite() || k < 0.0_f64 {
        return Err(FullposError::InvalidArgument(format!(
            "cesaro filter k must be finite and >= 0.0, got {k}"
        )));
    }
    if tmin < 1 || tmin > trunc {
        return Err(FullposError::InvalidArgument(format!(
            "cesaro filter tmin ({tmin}) must satisfy 1 <= tmin <= trunc ({trunc})"
        )));
    }
    let mut filter = vec![1.0_f64; trunc + 1];
    for n in tmin..=trunc {
        let a = (trunc - n + 1) as f64;
        let f = filter[n - 1];
        filter[n] = f * a / (a + k);
    }
    Ok(filter)
}

/// Apply ECMWF MIR `CesaroSummationFilter` (`filter.sh-cesaro-summation-filter`) directly to
/// spectral coefficients `(nfld, nspec2)`, writing into caller-supplied `out`.
pub fn apply_cesaro_spectral_into<T: FullposFloat>(
    coeffs: &[T],
    nfld: usize,
    trunc: usize,
    k: f64,
    tmin: usize,
    out: &mut [T],
) -> Result<()> {
    let profile = cesaro_filter_profile(trunc, k, tmin)?;
    let nspec2 = nspec2_for_truncation(trunc)?;
    let total = nfld.checked_mul(nspec2).ok_or_else(|| {
        FullposError::InvalidArgument("spectral buffer size overflow".to_string())
    })?;
    if coeffs.len() != total || out.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("{total} spectral values ({nfld} x {nspec2})"),
            format!("in={}, out={}", coeffs.len(), out.len()),
        ));
    }
    if nfld == 0 {
        return Ok(());
    }

    let apply_field = |(src, dst): (&[T], &mut [T])| {
        let mut pos = 0_usize;
        for m in 0..=trunc {
            let prof_m = &profile[m..=trunc];
            let len2 = prof_m.len() * 2;
            let src_m = &src[pos..pos + len2];
            let dst_m = &mut dst[pos..pos + len2];
            for (k, &w) in prof_m.iter().enumerate() {
                let j = 2 * k;
                dst_m[j] = T::from_f64(src_m[j].to_f64() * w);
                dst_m[j + 1] = T::from_f64(src_m[j + 1].to_f64() * w);
            }
            pos += len2;
        }
        debug_assert_eq!(pos, nspec2);
    };

    if should_parallelize(total) && nfld > 1 {
        coeffs
            .par_chunks_exact(nspec2)
            .zip(out.par_chunks_exact_mut(nspec2))
            .for_each(apply_field);
    } else {
        coeffs
            .chunks_exact(nspec2)
            .zip(out.chunks_exact_mut(nspec2))
            .for_each(apply_field);
    }
    Ok(())
}

/// Allocating wrapper around [`apply_cesaro_spectral_into`] avoiding pre-zero-fill.
pub fn apply_cesaro_spectral<T: FullposFloat>(
    coeffs: &[T],
    nfld: usize,
    trunc: usize,
    k: f64,
    tmin: usize,
) -> Result<Vec<T>> {
    let profile = cesaro_filter_profile(trunc, k, tmin)?;
    let nspec2 = nspec2_for_truncation(trunc)?;
    let total = nfld.checked_mul(nspec2).ok_or_else(|| {
        FullposError::InvalidArgument("spectral buffer size overflow".to_string())
    })?;
    if coeffs.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("{total} spectral values ({nfld} x {nspec2})"),
            format!("{} spectral values", coeffs.len()),
        ));
    }
    if nfld == 0 {
        return Ok(Vec::new());
    }

    let mut out = vec![T::ZERO; total];

    let apply_field = |(src, dst): (&[T], &mut [T])| {
        let mut pos = 0_usize;
        for m in 0..=trunc {
            let prof_m = &profile[m..=trunc];
            let len2 = prof_m.len() * 2;
            let src_m = &src[pos..pos + len2];
            let dst_m = &mut dst[pos..pos + len2];
            for (k, &w) in prof_m.iter().enumerate() {
                let j = 2 * k;
                dst_m[j] = T::from_f64(src_m[j].to_f64() * w);
                dst_m[j + 1] = T::from_f64(src_m[j + 1].to_f64() * w);
            }
            pos += len2;
        }
        debug_assert_eq!(pos, nspec2);
    };

    if should_parallelize(total) && nfld > 1 {
        coeffs
            .par_chunks_exact(nspec2)
            .zip(out.par_chunks_exact_mut(nspec2))
            .for_each(apply_field);
    } else {
        coeffs
            .chunks_exact(nspec2)
            .zip(out.chunks_exact_mut(nspec2))
            .for_each(apply_field);
    }

    Ok(out)
}

/// Validate ECMWF MIR `Bandpass` (`filter.sh-bandpass`) wavenumber bounds:
/// `0 <= min_m <= max_m <= trunc` and `0 <= min_n <= max_n <= trunc`.
pub fn validate_bandpass_bounds(
    trunc: usize,
    min_m: usize,
    max_m: usize,
    min_n: usize,
    max_n: usize,
) -> Result<()> {
    if min_m > max_m || max_m > trunc {
        return Err(FullposError::InvalidArgument(format!(
            "bandpass zonal bounds must satisfy 0 <= min_m <= max_m <= trunc ({trunc}), \
             got min_m={min_m}, max_m={max_m}"
        )));
    }
    if min_n > max_n || max_n > trunc {
        return Err(FullposError::InvalidArgument(format!(
            "bandpass total bounds must satisfy 0 <= min_n <= max_n <= trunc ({trunc}), \
             got min_n={min_n}, max_n={max_n}"
        )));
    }
    Ok(())
}

/// Return the starting real-element offset of zonal wavenumber `m` (`0..=trunc + 1`) in `nspec2`.
#[inline]
fn spectral_m_offset(trunc: usize, m: usize) -> usize {
    m * (2 * trunc + 3 - m)
}

#[inline]
fn mask_zero_propagate_nonfinite<T: FullposFloat>(src: &[T], dst: &mut [T]) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = if s.to_f64().is_finite() {
            T::ZERO
        } else {
            T::from_f64(f64::NAN)
        };
    }
}

/// Apply ECMWF MIR `Bandpass` (`filter.sh-bandpass`, `src/mir/action/filter/Bandpass.cc`)
/// directly to spectral coefficients `(nfld, nspec2)`, writing into caller-supplied `out`.
///
/// Copies `(re, im)` verbatim iff `min_m <= m <= max_m && min_n <= n <= max_n`, else `0.0`
/// (propagating non-finite `NaN`/`+/-inf` inputs as `NaN`, matching IEEE `coeff * 0.0`).
#[allow(clippy::too_many_arguments)]
pub fn apply_bandpass_spectral_into<T: FullposFloat>(
    coeffs: &[T],
    nfld: usize,
    trunc: usize,
    min_m: usize,
    max_m: usize,
    min_n: usize,
    max_n: usize,
    out: &mut [T],
) -> Result<()> {
    validate_bandpass_bounds(trunc, min_m, max_m, min_n, max_n)?;
    let nspec2 = nspec2_for_truncation(trunc)?;
    let total = nfld.checked_mul(nspec2).ok_or_else(|| {
        FullposError::InvalidArgument("spectral buffer size overflow".to_string())
    })?;
    if coeffs.len() != total || out.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("{total} spectral values ({nfld} x {nspec2})"),
            format!("in={}, out={}", coeffs.len(), out.len()),
        ));
    }
    if nfld == 0 {
        return Ok(());
    }

    let active_max_m = max_m.min(max_n);
    let apply_field = |(src, dst): (&[T], &mut [T])| {
        if min_m > active_max_m {
            mask_zero_propagate_nonfinite(src, dst);
            return;
        }
        let prefix_end = spectral_m_offset(trunc, min_m);
        if prefix_end > 0 {
            mask_zero_propagate_nonfinite(&src[..prefix_end], &mut dst[..prefix_end]);
        }
        let mut pos = prefix_end;
        for m in min_m..=active_max_m {
            let len2 = 2 * (trunc + 1 - m);
            let n_lo = min_n.max(m);
            let n_hi = max_n;
            let dst_m = &mut dst[pos..pos + len2];
            let src_m = &src[pos..pos + len2];
            if n_lo > n_hi {
                mask_zero_propagate_nonfinite(src_m, dst_m);
            } else {
                let keep_start = 2 * (n_lo - m);
                let keep_end = 2 * (n_hi - m + 1);
                if keep_start > 0 {
                    mask_zero_propagate_nonfinite(&src_m[..keep_start], &mut dst_m[..keep_start]);
                }
                dst_m[keep_start..keep_end].copy_from_slice(&src_m[keep_start..keep_end]);
                if keep_end < len2 {
                    mask_zero_propagate_nonfinite(&src_m[keep_end..], &mut dst_m[keep_end..]);
                }
            }
            pos += len2;
        }
        if pos < nspec2 {
            mask_zero_propagate_nonfinite(&src[pos..], &mut dst[pos..]);
        }
    };

    if should_parallelize(total) && nfld > 1 {
        coeffs
            .par_chunks_exact(nspec2)
            .zip(out.par_chunks_exact_mut(nspec2))
            .for_each(apply_field);
    } else {
        coeffs
            .chunks_exact(nspec2)
            .zip(out.chunks_exact_mut(nspec2))
            .for_each(apply_field);
    }
    Ok(())
}

/// Allocating wrapper around [`apply_bandpass_spectral_into`].
pub fn apply_bandpass_spectral<T: FullposFloat>(
    coeffs: &[T],
    nfld: usize,
    trunc: usize,
    min_m: usize,
    max_m: usize,
    min_n: usize,
    max_n: usize,
) -> Result<Vec<T>> {
    validate_bandpass_bounds(trunc, min_m, max_m, min_n, max_n)?;
    let nspec2 = nspec2_for_truncation(trunc)?;
    let total = nfld.checked_mul(nspec2).ok_or_else(|| {
        FullposError::InvalidArgument("spectral buffer size overflow".to_string())
    })?;
    if coeffs.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("{total} spectral values ({nfld} x {nspec2})"),
            format!("{} spectral values", coeffs.len()),
        ));
    }
    if nfld == 0 {
        return Ok(Vec::new());
    }
    let mut out = vec![T::ZERO; total];
    apply_bandpass_spectral_into(coeffs, nfld, trunc, min_m, max_m, min_n, max_n, &mut out)?;
    Ok(out)
}

/// Build a 1D diagonal filter profile of length `max_trunc + 1` from [`FilterKind`].
///
/// Used directly on unstretched spheres (`RSTRET = 1.0`) and as the homogeneous-sphere
/// target profile `0..=icmax` inside [`StretchedFilterMatrix::build`].
pub fn build_filter_profile(max_trunc: usize, kind: &FilterKind) -> Result<Vec<f64>> {
    match kind {
        FilterKind::Truncation { cutoff } => truncation_filter_profile(max_trunc, *cutoff),
        FilterKind::Gaussian { cutoff, exponent } => {
            gaussian_filter_profile(max_trunc, *cutoff, *exponent)
        }
        FilterKind::LowPass {
            cutoff,
            selectivity,
            exponent,
        } => low_pass_filter_profile(max_trunc, *cutoff, *selectivity, *exponent),
        FilterKind::Cesaro { k, tmin } => cesaro_filter_profile(max_trunc, *k, *tmin),
        FilterKind::Custom(weights) => {
            if weights.len() != max_trunc + 1 {
                return Err(FullposError::dim_mismatch(
                    format!("{} profile weights (0..={max_trunc})", max_trunc + 1),
                    format!("{} weights", weights.len()),
                ));
            }
            if weights.iter().any(|w| !w.is_finite()) {
                return Err(FullposError::InvalidArgument(
                    "custom filter profile weights must be finite".to_string(),
                ));
            }
            Ok(weights.clone())
        }
    }
}

/// Return `true` when `rstret` represents the unstretched sphere (`|rstret - 1| <= unit_stretch_tol`).
#[inline]
pub fn is_unit_stretch(rstret: f64) -> bool {
    (rstret - 1.0_f64).abs() <= fullpos_core::runtime_config::unit_stretch_tol()
}

/// Validate `rstret >= 1.0` and finite.
fn validate_rstret(rstret: f64) -> Result<()> {
    if !rstret.is_finite() || rstret < 1.0_f64 {
        return Err(FullposError::InvalidArgument(format!(
            "rstret must be finite and >= 1.0, got {rstret}"
        )));
    }
    Ok(())
}

/// Schmidt conformal latitude map `\mu' = ((1 - c^2) + (1 + c^2)\mu) / ((1 + c^2) + (1 - c^2)\mu)`
/// (`suleg_mod.F90:279-288`), written in cancellation-free pole-safe form:
/// `\mu' = ((1 + \mu) - c^2 (1 - \mu)) / ((1 + \mu) + c^2 (1 - \mu))`.
#[inline]
pub fn schmidt_stretched_mu(mu: f64, rstret: f64) -> f64 {
    if is_unit_stretch(rstret) {
        return mu;
    }
    let c2 = rstret * rstret;
    let one_p = 1.0_f64 + mu;
    let one_m = 1.0_f64 - mu;
    ((one_p - c2 * one_m) / (one_p + c2 * one_m)).clamp(-1.0_f64, 1.0_f64)
}

/// Square of the Schmidt conformal map factor `M(\mu)^2 = d\mu'/d\mu` evaluated on the
/// non-stretched geographical latitude sine `\mu` (`DILAT_MAPPING` in `cpfpfilter.F90:229`):
/// `M(\mu) = 2 c / ((1 + \mu) + c^2 (1 - \mu))`.
#[inline]
pub fn schmidt_map_factor_sq(mu: f64, rstret: f64) -> f64 {
    if is_unit_stretch(rstret) {
        return 1.0_f64;
    }
    let c2 = rstret * rstret;
    let denom = (1.0_f64 + mu) + c2 * (1.0_f64 - mu);
    let m = (2.0_f64 * rstret) / denom;
    m * m
}

/// Total number of matrix elements across all zonal wavenumber blocks `m = 0..=nsmax`:
/// `\sum_{m=0}^{nsmax} (nsmax + 1 - m)^2`.
pub fn stretched_matrix_len(nsmax: usize) -> usize {
    let n1 = (nsmax + 1) as u128;
    let n2 = (nsmax + 2) as u128;
    let n3 = (2 * nsmax + 3) as u128;
    ((n1 * n2 * n3) / 6) as usize
}

/// Block start offsets `offsets[0..=nsmax + 1]` in the flat packed stretched filter matrix
/// (`IOFF` in `cpfpfilter.F90:259-262` and `spos.F90:250`).
pub fn stretched_block_offsets(nsmax: usize) -> Vec<usize> {
    let mut offsets = Vec::with_capacity(nsmax + 2);
    let mut acc = 0_usize;
    offsets.push(0);
    for m in 0..=nsmax {
        let n_deg = nsmax + 1 - m;
        acc += n_deg * n_deg;
        offsets.push(acc);
    }
    offsets
}

/// Validate that a flat row-major packed stretched filter slice has length
/// `stretched_matrix_len(nsmax)`.
pub(crate) fn validate_packed_blocks(nsmax: usize, packed: &[f64]) -> Result<()> {
    let expected = stretched_matrix_len(nsmax);
    if packed.len() != expected {
        return Err(FullposError::dim_mismatch(
            format!("{expected} packed filter elements for T{nsmax}"),
            format!("{} elements", packed.len()),
        ));
    }
    Ok(())
}

/// Borrowed source of per-wavenumber stretched filter blocks `F^(m)` (`m = 0..=nsmax`).
#[derive(Clone, Copy)]
pub(crate) enum StretchedBlockSource<'a> {
    Owned(&'a StretchedFilterMatrix),
    Packed {
        nsmax: usize,
        packed: &'a [f64],
        offsets: &'a [usize],
    },
}

impl<'a> StretchedBlockSource<'a> {
    #[inline]
    pub(crate) fn nsmax(&self) -> usize {
        match self {
            Self::Owned(mat) => mat.nsmax,
            Self::Packed { nsmax, .. } => *nsmax,
        }
    }

    #[inline]
    pub(crate) fn block(&self, m: usize) -> MatRef<'a, f64> {
        match self {
            Self::Owned(mat) => mat.blocks[m].as_ref(),
            Self::Packed {
                nsmax,
                packed,
                offsets,
            } => {
                let n_deg = nsmax + 1 - m;
                let start = offsets[m];
                let end = offsets[m + 1];
                MatRef::from_row_major_slice(&packed[start..end], n_deg, n_deg)
            }
        }
    }
}

#[derive(Default)]
struct QuadratureBuildScratch {
    b_dila_sym: ScratchMat,
    b_dila_asym: ScratchMat,
    b_cont_sym: ScratchMat,
    b_cont_asym: ScratchMat,
    d_sym: ScratchMat,
    c_sym: ScratchMat,
    d_asym: ScratchMat,
    c_asym: ScratchMat,
    prod: ScratchMat,
}

#[derive(Default)]
struct ApplySpectralScratch {
    x_m: ScratchMat,
    y_m: ScratchMat,
}

fn apply_spectral_source_into_impl<T: FullposFloat>(
    source: StretchedBlockSource<'_>,
    coeffs: &[T],
    nfld: usize,
    out: &mut [T],
) -> Result<()> {
    let nsmax = source.nsmax();
    let nspec2 = nspec2_for_truncation(nsmax)?;
    if coeffs.len() != nfld * nspec2 {
        return Err(FullposError::dim_mismatch(
            format!("{} spectral values ({nfld} x {nspec2})", nfld * nspec2),
            format!("{} spectral values", coeffs.len()),
        ));
    }
    if out.len() != nfld * nspec2 {
        return Err(FullposError::dim_mismatch(
            format!("{} spectral values ({nfld} x {nspec2})", nfld * nspec2),
            format!("{} spectral values", out.len()),
        ));
    }
    if nfld == 0 {
        return Ok(());
    }

    let m_offsets = spectral_m_offsets(nsmax);
    let chunk = nfld.clamp(1, APPLY_FIELD_CHUNK);
    let work_per_chunk = chunk.saturating_mul(stretched_matrix_len(nsmax));
    let use_par = should_parallelize(work_per_chunk);

    let mut f0 = 0_usize;
    while f0 < nfld {
        let f1 = (f0 + chunk).min(nfld);
        let cnt = f1 - f0;
        let in_chunk = &coeffs[f0 * nspec2..f1 * nspec2];
        let out_chunk = &mut out[f0 * nspec2..f1 * nspec2];

        let compute_m = |s: &mut ApplySpectralScratch, m: usize| -> Vec<T> {
            let n_deg = nsmax + 1 - m;
            let m_off = m_offsets[m];
            let kifc = if m == 0 { cnt } else { 2 * cnt };
            {
                let mut x_m = s.x_m.as_mut_sub(n_deg, kifc);
                for f in 0..cnt {
                    let f_base = f * nspec2 + m_off;
                    if m == 0 {
                        for k in 0..n_deg {
                            x_m[(k, f)] = in_chunk[f_base + 2 * k].to_f64();
                        }
                    } else {
                        for k in 0..n_deg {
                            x_m[(k, 2 * f)] = in_chunk[f_base + 2 * k].to_f64();
                            x_m[(k, 2 * f + 1)] = in_chunk[f_base + 2 * k + 1].to_f64();
                        }
                    }
                }
            }
            matmul(
                s.y_m.as_mut_sub(n_deg, kifc),
                Accum::Replace,
                source.block(m),
                s.x_m.as_ref_sub(n_deg, kifc),
                1.0_f64,
                Par::Seq,
            );
            let y_m = s.y_m.as_ref_sub(n_deg, kifc);
            let mut spec_m = vec![T::ZERO; cnt * 2 * n_deg];
            if m == 0 {
                for f in 0..cnt {
                    let base = f * 2 * n_deg;
                    for k in 0..n_deg {
                        spec_m[base + 2 * k] = T::from_f64(y_m[(k, f)]);
                    }
                }
            } else {
                for f in 0..cnt {
                    let base = f * 2 * n_deg;
                    for k in 0..n_deg {
                        spec_m[base + 2 * k] = T::from_f64(y_m[(k, 2 * f)]);
                        spec_m[base + 2 * k + 1] = T::from_f64(y_m[(k, 2 * f + 1)]);
                    }
                }
            }
            spec_m
        };

        let per_m: Vec<Vec<T>> =
            map_wavenumbers_balanced::<ApplySpectralScratch, _, _>(nsmax, use_par, compute_m);

        let scatter_field = |(f, dst_field): (usize, &mut [T])| {
            for m in 0..=nsmax {
                let n_deg = nsmax + 1 - m;
                let m_off = m_offsets[m];
                let src_off = f * 2 * n_deg;
                let src = &per_m[m][src_off..src_off + 2 * n_deg];
                dst_field[m_off..m_off + 2 * n_deg].copy_from_slice(src);
            }
        };

        if use_par && cnt > 1 {
            out_chunk
                .par_chunks_exact_mut(nspec2)
                .enumerate()
                .for_each(scatter_field);
        } else {
            out_chunk
                .chunks_exact_mut(nspec2)
                .enumerate()
                .for_each(scatter_field);
        }

        f0 = f1;
    }
    Ok(())
}

#[inline(never)]
fn apply_spectral_source_into_f64(
    source: StretchedBlockSource<'_>,
    coeffs: &[f64],
    nfld: usize,
    out: &mut [f64],
) -> Result<()> {
    apply_spectral_source_into_impl(source, coeffs, nfld, out)
}

#[inline(never)]
fn apply_spectral_source_into_f32(
    source: StretchedBlockSource<'_>,
    coeffs: &[f32],
    nfld: usize,
    out: &mut [f32],
) -> Result<()> {
    apply_spectral_source_into_impl(source, coeffs, nfld, out)
}

fn apply_spectral_source_into<T: FullposFloat>(
    source: StretchedBlockSource<'_>,
    coeffs: &[T],
    nfld: usize,
    out: &mut [T],
) -> Result<()> {
    match (T::as_float_slice(coeffs), T::as_float_slice_mut(out)) {
        (fullpos_core::FloatSliceRef::F64(c), fullpos_core::FloatSliceMut::F64(o)) => {
            apply_spectral_source_into_f64(source, c, nfld, o)
        }
        (fullpos_core::FloatSliceRef::F32(c), fullpos_core::FloatSliceMut::F32(o)) => {
            apply_spectral_source_into_f32(source, c, nfld, o)
        }
        _ => Ok(()),
    }
}

/// Spectral coefficient offsets `m_offsets[m]` for `m = 0..=nsmax` in standard `ecTrans` 1D layout.
fn spectral_m_offsets(nsmax: usize) -> Vec<usize> {
    let mut offsets = Vec::with_capacity(nsmax + 1);
    let mut off = 0_usize;
    for m in 0..=nsmax {
        offsets.push(off);
        off += 2 * (nsmax + 1 - m);
    }
    offsets
}

/// Choose the geographical working truncation `icmax` and Gaussian latitude count `ndgl`
/// following `sufpfilters.F90:184` and `cpfpfilter.F90:202-206`, adding a Bernstein-ellipse
/// convergence margin when `kfpcmax` is omitted so `DILAT_DEVIATION < 1e-10` automatically.
pub fn resolve_stretched_dims(
    nsmax: usize,
    rstret: f64,
    kfpcmax: Option<usize>,
) -> Result<(usize, usize)> {
    validate_rstret(rstret)?;
    if is_unit_stretch(rstret) {
        let icmax = kfpcmax.unwrap_or(nsmax).max(nsmax);
        // Ensure `2 * ndgl - 1 >= icmax + nsmax` and `ndgl` is a positive multiple of 4.
        let min_ndgl = icmax + 2;
        let ndgl = min_ndgl.div_ceil(4) * 4;
        return Ok((icmax, ndgl.max(4)));
    }

    // Bernstein ellipse parameter for the double pole of M(mu)^2 at mu_0 = (c^2 + 1)/(c^2 - 1):
    // rho = (c + 1) / (c - 1). `margin` guarantees rho^(-margin) <= 1e-14.
    let rho = (rstret + 1.0_f64) / (rstret - 1.0_f64);
    let bernstein_margin = if rho > 1.0_f64 {
        (14.0_f64 * 10.0_f64.ln() / rho.ln())
            .ceil()
            .clamp(8.0_f64, 512.0_f64) as usize
    } else {
        512
    };

    let min_icmax = ((nsmax as f64) * rstret).ceil() as usize;
    let icmax = match kfpcmax {
        Some(k) => k.max(min_icmax),
        None => min_icmax.saturating_add(bernstein_margin),
    };

    // Match `cpfpfilter.F90:202-206` multiple-of-4 quadrature rule while ensuring enough
    // quadrature points to integrate `M(mu)^2 * P_k(mu) * P_n(mu')` accurately.
    let cpfp_idgl = 4 * icmax.div_ceil(2).div_ceil(2);
    let min_quad_ndgl = (icmax + bernstein_margin / 2 + 2).div_ceil(4) * 4;
    let ndgl = cpfp_idgl.max(min_quad_ndgl).max(4);
    Ok((icmax, ndgl))
}

/// Normalize `-0.0` to `+0.0` before bit-hashing cache keys.
#[inline]
fn canonical_f64_bits(v: f64) -> u64 {
    if v == 0.0_f64 {
        0.0_f64.to_bits()
    } else {
        v.to_bits()
    }
}

/// Cache key identifying a [`StretchedFilterMatrix`] by `(nsmax, icmax, rstret, profile)`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct StretchedFilterKey {
    pub nsmax: usize,
    pub icmax: usize,
    pub rstret_bits: u64,
    pub profile_bits: Vec<u64>,
}

impl StretchedFilterKey {
    /// Construct a hashable cache key using canonicalized IEEE-754 bit representations for `rstret` and `profile` (normalizing `-0.0` to `+0.0`).
    pub fn new(nsmax: usize, icmax: usize, rstret: f64, profile: &[f64]) -> Self {
        Self {
            nsmax,
            icmax,
            rstret_bits: canonical_f64_bits(rstret),
            profile_bits: profile.iter().map(|&v| canonical_f64_bits(v)).collect(),
        }
    }
}

/// Precomputed per-wavenumber stretched-geometry spectral filter matrix (`CPFPFILTER` / `PFPMAT`).
///
/// For each zonal wavenumber `m = 0..=nsmax`, stores the `(n_deg x n_deg)` matrix
/// `F^(m) = (C^(m))^T * diag(profile[m..=icmax]) * D^(m)` where `n_deg = nsmax + 1 - m`,
/// `D^(m)` is the Schmidt dilatation operator (stretched -> geographical sphere), and
/// `C^(m)` is the Schmidt contraction operator (geographical -> stretched sphere).
#[derive(Debug, Clone)]
pub struct StretchedFilterMatrix {
    /// Computational (model) spectral truncation `NSMAX`.
    pub nsmax: usize,
    /// Geographical (homogeneous) working truncation `ICMAX >= NSMAX`.
    pub icmax: usize,
    /// Number of Gaussian quadrature latitudes used to build `D^(m)` and `C^(m)`.
    pub ndgl: usize,
    /// Schmidt stretching factor `RSTRET >= 1.0`.
    pub rstret: f64,
    /// Filter profile evaluated on the homogeneous sphere (`0..=icmax`, length `icmax + 1`).
    pub profile: Vec<f64>,
    /// Maximum deviation `max_{i,j} |(C^(0)^T * D^(0) - I)_{i,j}|` (`DILAT_DEVIATION` at `m = 0`).
    pub max_deviation: f64,
    /// Per-wavenumber filter matrices `blocks[m]` of shape `(nsmax + 1 - m, nsmax + 1 - m)`,
    /// indexed as `(n_out - m, n_in - m)` matching OpenIFS `SPOS`.
    pub blocks: Vec<Mat<f64>>,
}

fn validate_max_deviation_limit(max_deviation_limit: Option<f64>) -> Result<Option<f64>> {
    if let Some(limit) = max_deviation_limit {
        if !limit.is_finite() || limit < 0.0_f64 {
            return Err(FullposError::InvalidArgument(format!(
                "max_deviation limit must be finite and non-negative, got {limit}"
            )));
        }
        return Ok(Some(limit));
    }
    Ok(None)
}

impl StretchedFilterMatrix {
    /// Build a [`StretchedFilterMatrix`] from `(nsmax, rstret, kind)` using authentic OpenIFS
    /// `FPFILTER` + `CPFPFILTER` (`DILAT_MAPPING`, `DILAT_CALC`, `DILAT_DEVIATION`).
    ///
    /// When `max_deviation_limit` is `Some(limit)` and `max_deviation > limit`, returns
    /// [`FullposError::NumericalError`] matching `cpfpfilter.F90:453-459`.
    pub fn build(
        nsmax: usize,
        rstret: f64,
        kind: &FilterKind,
        kfpcmax: Option<usize>,
        max_deviation_limit: Option<f64>,
    ) -> Result<Self> {
        let (icmax, ndgl) = resolve_stretched_dims(nsmax, rstret, kfpcmax)?;
        let profile = match kind {
            FilterKind::Gaussian { cutoff, exponent } => {
                // Default cutoff for Gaussian filter is `nsmax` (matching unstretched behavior
                // when `rstret = 1.0` and damping sub-model scales when `rstret > 1.0`).
                let resolved_cutoff = cutoff.unwrap_or(nsmax);
                gaussian_filter_profile(icmax, Some(resolved_cutoff), *exponent)?
            }
            FilterKind::Custom(weights) => {
                if weights.len() == icmax + 1
                    || (weights.len() == nsmax + 1 && is_unit_stretch(rstret) && icmax == nsmax)
                {
                    build_filter_profile(icmax, kind)?
                } else if weights.len() <= icmax + 1 && !weights.is_empty() {
                    // Zero-pad custom profile beyond its provided truncation up to `icmax`
                    // (modes beyond the custom cutoff are damped to 0).
                    if weights.iter().any(|w| !w.is_finite()) {
                        return Err(FullposError::InvalidArgument(
                            "custom filter profile weights must be finite".to_string(),
                        ));
                    }
                    let mut padded = vec![0.0_f64; icmax + 1];
                    padded[..weights.len()].copy_from_slice(weights);
                    padded
                } else {
                    return Err(FullposError::dim_mismatch(
                        format!("at most {} profile weights (0..={icmax})", icmax + 1),
                        format!("{} weights", weights.len()),
                    ));
                }
            }
            _ => build_filter_profile(icmax, kind)?,
        };
        Self::build_with_profile(nsmax, rstret, icmax, ndgl, profile, max_deviation_limit)
    }

    /// Build a [`StretchedFilterMatrix`] directly from an already-constructed `profile` of length
    /// `icmax + 1` and Gaussian quadrature latitude count `ndgl`.
    pub fn build_with_profile(
        nsmax: usize,
        rstret: f64,
        icmax: usize,
        ndgl: usize,
        profile: Vec<f64>,
        max_deviation_limit: Option<f64>,
    ) -> Result<Self> {
        validate_rstret(rstret)?;
        validate_max_deviation_limit(max_deviation_limit)?;
        if icmax < nsmax {
            return Err(FullposError::InvalidArgument(format!(
                "icmax ({icmax}) must be >= nsmax ({nsmax})"
            )));
        }
        if profile.len() != icmax + 1 {
            return Err(FullposError::dim_mismatch(
                format!("{} profile weights (0..={icmax})", icmax + 1),
                format!("{} weights", profile.len()),
            ));
        }
        if profile.iter().any(|w| !w.is_finite()) {
            return Err(FullposError::InvalidArgument(
                "filter profile weights must be finite".to_string(),
            ));
        }
        if ndgl < 2 || ndgl % 2 != 0 {
            return Err(FullposError::InvalidGrid(format!(
                "quadrature latitude count ndgl must be positive and even, got {ndgl}"
            )));
        }

        // At RSTRET = 1.0 (unstretched sphere, matching `sufpfilters.F90:188`), the analytical
        // Schmidt dilatation/contraction operators are exact identities (`D = C = I`), so
        // `F^(m) = diag(profile[m..=nsmax])` identically with zero quadrature rounding.
        if is_unit_stretch(rstret) {
            let clamp_unit = profile.iter().all(|&w| w.abs() <= 1.0_f64);
            let mut blocks = Vec::with_capacity(nsmax + 1);
            for m in 0..=nsmax {
                let id2 = nsmax + 1 - m;
                let mut f_mat = Mat::<f64>::zeros(id2, id2);
                for k in 0..id2 {
                    let mut w = profile[m + k];
                    if clamp_unit {
                        w = w.clamp(-1.0_f64, 1.0_f64);
                    }
                    f_mat[(k, k)] = w;
                }
                blocks.push(f_mat);
            }
            return Ok(Self {
                nsmax,
                icmax,
                ndgl,
                rstret,
                profile,
                max_deviation: 0.0_f64,
                blocks,
            });
        }

        Self::build_via_quadrature(nsmax, rstret, icmax, ndgl, profile, max_deviation_limit)
    }

    /// Build a [`StretchedFilterMatrix`] via full Schmidt Gaussian quadrature (`DILAT_CALC` /
    /// `DILAT_MAPPING` / `DILAT_DEVIATION` from `cpfpfilter.F90`), for any `rstret >= 1.0`.
    pub(crate) fn build_via_quadrature(
        nsmax: usize,
        rstret: f64,
        icmax: usize,
        ndgl: usize,
        profile: Vec<f64>,
        max_deviation_limit: Option<f64>,
    ) -> Result<Self> {
        let quad = sugaw(ndgl)?;
        let ndgnh = ndgl / 2;

        // Transformed latitudes mu'_j and squared map factors M(mu_j)^2 across both hemispheres.
        let mut mu_stretched = vec![0.0_f64; ndgl];
        let mut map_sq = vec![0.0_f64; ndgl];
        for j in 0..ndgl {
            let mu = quad.mu[j];
            mu_stretched[j] = schmidt_stretched_mu(mu, rstret);
            map_sq[j] = schmidt_map_factor_sq(mu, rstret);
        }

        // Geographical Legendre polynomials on NH (ZPNMC), split into even/odd (k - m).
        let (geo_sym, geo_asym) = eval_legendre_split_nh(&quad.mu[..ndgnh], nsmax, icmax);
        // Stretched Legendre polynomials on full sphere (ZPNMS, LSOUTHPNM = .TRUE.).
        let stret_blocks = eval_legendre_on_mus(&mu_stretched, nsmax, nsmax);

        let clamp_unit = profile.iter().all(|&w| w.abs() <= 1.0_f64);
        let work_est = (nsmax + 1).saturating_mul(icmax + 1).saturating_mul(ndgnh);
        let use_par = should_parallelize(work_est);

        let compute_m =
            |s: &mut QuadratureBuildScratch, m: usize| -> Option<(Mat<f64>, Option<f64>)> {
                let id2 = nsmax + 1 - m;
                let p_geo_sym = &geo_sym[m];
                let p_geo_asym = &geo_asym[m];
                let p_stret = &stret_blocks[m];
                let n_sym = p_geo_sym.ncols();
                let n_asym = p_geo_asym.ncols();

                // Fold north and south hemispheres into symmetric (even k-m) and antisymmetric
                // (odd k-m) quadrature inputs for both D (weight w_j) and C (weight w_j * M_j^2).
                {
                    let mut b_dila_sym = s.b_dila_sym.as_mut_sub(ndgnh, id2);
                    let mut b_dila_asym = s.b_dila_asym.as_mut_sub(ndgnh, id2);
                    let mut b_cont_sym = s.b_cont_sym.as_mut_sub(ndgnh, id2);
                    let mut b_cont_asym = s.b_cont_asym.as_mut_sub(ndgnh, id2);

                    for j in 0..ndgnh {
                        let j_s = ndgl - 1 - j;
                        let w = quad.weights[j];
                        let wm_n = w * map_sq[j];
                        let wm_s = w * map_sq[j_s];
                        for col in 0..id2 {
                            let ps_n = p_stret[(j, col)];
                            let ps_s = p_stret[(j_s, col)];
                            b_dila_sym[(j, col)] = w * (ps_n + ps_s);
                            b_dila_asym[(j, col)] = w * (ps_n - ps_s);
                            b_cont_sym[(j, col)] = wm_n * ps_n + wm_s * ps_s;
                            b_cont_asym[(j, col)] = wm_n * ps_n - wm_s * ps_s;
                        }
                    }
                }

                // D_sym = P_geo_sym^T * B_dila_sym, C_sym = P_geo_sym^T * B_cont_sym
                matmul(
                    s.d_sym.as_mut_sub(n_sym, id2),
                    Accum::Replace,
                    p_geo_sym.transpose(),
                    s.b_dila_sym.as_ref_sub(ndgnh, id2),
                    1.0_f64,
                    Par::Seq,
                );
                matmul(
                    s.c_sym.as_mut_sub(n_sym, id2),
                    Accum::Replace,
                    p_geo_sym.transpose(),
                    s.b_cont_sym.as_ref_sub(ndgnh, id2),
                    1.0_f64,
                    Par::Seq,
                );

                // D_asym = P_geo_asym^T * B_dila_asym, C_asym = P_geo_asym^T * B_cont_asym
                if n_asym > 0 {
                    matmul(
                        s.d_asym.as_mut_sub(n_asym, id2),
                        Accum::Replace,
                        p_geo_asym.transpose(),
                        s.b_dila_asym.as_ref_sub(ndgnh, id2),
                        1.0_f64,
                        Par::Seq,
                    );
                    matmul(
                        s.c_asym.as_mut_sub(n_asym, id2),
                        Accum::Replace,
                        p_geo_asym.transpose(),
                        s.b_cont_asym.as_ref_sub(ndgnh, id2),
                        1.0_f64,
                        Par::Seq,
                    );
                }

                // DILAT_DEVIATION on m = 0 (cpfpfilter.F90:398-399): max |C^T * D - I|.
                let dev = if m == 0 {
                    matmul(
                        s.prod.as_mut_sub(id2, id2),
                        Accum::Replace,
                        s.c_sym.as_ref_sub(n_sym, id2).transpose(),
                        s.d_sym.as_ref_sub(n_sym, id2),
                        1.0_f64,
                        Par::Seq,
                    );
                    if n_asym > 0 {
                        matmul(
                            s.prod.as_mut_sub(id2, id2),
                            Accum::Add,
                            s.c_asym.as_ref_sub(n_asym, id2).transpose(),
                            s.d_asym.as_ref_sub(n_asym, id2),
                            1.0_f64,
                            Par::Seq,
                        );
                    }
                    let prod = s.prod.as_ref_sub(id2, id2);
                    let mut max_dev = 0.0_f64;
                    for r in 0..id2 {
                        for c in 0..id2 {
                            let target = if r == c { 1.0_f64 } else { 0.0_f64 };
                            max_dev = max_dev.max((prod[(r, c)] - target).abs());
                        }
                    }
                    Some(max_dev)
                } else {
                    None
                };

                // Scale rows of D_sym / D_asym by homogeneous-sphere filter profile PFPFIL(k).
                {
                    let mut d_sym = s.d_sym.as_mut_sub(n_sym, id2);
                    for k in 0..n_sym {
                        let w = profile[m + 2 * k];
                        for col in 0..id2 {
                            d_sym[(k, col)] *= w;
                        }
                    }
                }
                if n_asym > 0 {
                    let mut d_asym = s.d_asym.as_mut_sub(n_asym, id2);
                    for k in 0..n_asym {
                        let w = profile[m + 2 * k + 1];
                        for col in 0..id2 {
                            d_asym[(k, col)] *= w;
                        }
                    }
                }

                // F^(m) = C_sym^T * (diag(p_sym) * D_sym) + C_asym^T * (diag(p_asym) * D_asym).
                let mut f_mat = Mat::<f64>::zeros(id2, id2);
                matmul(
                    f_mat.as_mut(),
                    Accum::Replace,
                    s.c_sym.as_ref_sub(n_sym, id2).transpose(),
                    s.d_sym.as_ref_sub(n_sym, id2),
                    1.0_f64,
                    Par::Seq,
                );
                if n_asym > 0 {
                    matmul(
                        f_mat.as_mut(),
                        Accum::Add,
                        s.c_asym.as_ref_sub(n_asym, id2).transpose(),
                        s.d_asym.as_ref_sub(n_asym, id2),
                        1.0_f64,
                        Par::Seq,
                    );
                }

                // Match cpfpfilter.F90:428 clamping for bounded unit-range filter profiles.
                if clamp_unit {
                    for r in 0..id2 {
                        for c in 0..id2 {
                            f_mat[(r, c)] = f_mat[(r, c)].clamp(-1.0_f64, 1.0_f64);
                        }
                    }
                }

                Some((f_mat, dev))
            };

        let results: Vec<Option<(Mat<f64>, Option<f64>)>> =
            map_wavenumbers_balanced::<QuadratureBuildScratch, _, _>(nsmax, use_par, compute_m);

        let mut blocks = Vec::with_capacity(nsmax + 1);
        let mut max_deviation = 0.0_f64;
        for item in results {
            if let Some((mat, dev)) = item {
                if let Some(d) = dev {
                    max_deviation = d;
                }
                blocks.push(mat);
            }
        }

        if let Some(limit) = validate_max_deviation_limit(max_deviation_limit)? {
            if max_deviation > limit {
                return Err(FullposError::NumericalError(format!(
                    "CPFPFILTER: dilatation/contraction deviation {max_deviation:.3e} exceeds \
                     limit {limit:.3e} (nsmax={nsmax}, icmax={icmax}, rstret={rstret}); \
                     increase kfpcmax"
                )));
            }
        }

        Ok(Self {
            nsmax,
            icmax,
            ndgl,
            rstret,
            profile,
            max_deviation,
            blocks,
        })
    }

    /// Reconstruct a [`StretchedFilterMatrix`] from a flat row-major `packed_matrix` slice
    /// of length `stretched_matrix_len(nsmax)`.
    pub fn from_packed_blocks(nsmax: usize, packed: &[f64]) -> Result<Self> {
        validate_packed_blocks(nsmax, packed)?;
        let mut blocks = Vec::with_capacity(nsmax + 1);
        let mut off = 0_usize;
        for m in 0..=nsmax {
            let n_deg = nsmax + 1 - m;
            let mut mat = Mat::<f64>::zeros(n_deg, n_deg);
            for r in 0..n_deg {
                let row_base = off + r * n_deg;
                for c in 0..n_deg {
                    mat[(r, c)] = packed[row_base + c];
                }
            }
            blocks.push(mat);
            off += n_deg * n_deg;
        }
        Ok(Self {
            nsmax,
            icmax: nsmax,
            ndgl: 0,
            rstret: 1.0_f64,
            profile: Vec::new(),
            max_deviation: 0.0_f64,
            blocks,
        })
    }

    /// Export all per-wavenumber blocks as a flat row-major vector plus `block_offsets[0..=nsmax+1]`.
    pub fn packed_blocks(&self) -> (Vec<f64>, Vec<usize>) {
        let offsets = stretched_block_offsets(self.nsmax);
        let mut packed = vec![0.0_f64; *offsets.last().unwrap_or(&0)];
        for (m, mat) in self.blocks.iter().enumerate() {
            let n_deg = self.nsmax + 1 - m;
            let base = offsets[m];
            for r in 0..n_deg {
                let row_base = base + r * n_deg;
                for c in 0..n_deg {
                    packed[row_base + c] = mat[(r, c)];
                }
            }
        }
        (packed, offsets)
    }

    /// Apply this stretched filter matrix to spectral coefficients `(nfld, nspec2)` (`SPOS`),
    /// writing filtered coefficients into `out` `(nfld, nspec2)` using chunked `faer` DGEMM
    /// and balanced `rayon` parallelism.
    pub fn apply_spectral_into<T: FullposFloat>(
        &self,
        coeffs: &[T],
        nfld: usize,
        out: &mut [T],
    ) -> Result<()> {
        apply_spectral_source_into(StretchedBlockSource::Owned(self), coeffs, nfld, out)
    }

    /// Apply a flat row-major `packed` stretched filter slice directly to spectral coefficients
    /// `(nfld, nspec2)` (`SPOS`) without unpacking into owned per-wavenumber matrices.
    pub fn apply_spectral_packed_into<T: FullposFloat>(
        nsmax: usize,
        packed: &[f64],
        coeffs: &[T],
        nfld: usize,
        out: &mut [T],
    ) -> Result<()> {
        validate_packed_blocks(nsmax, packed)?;
        let offsets = stretched_block_offsets(nsmax);
        apply_spectral_source_into(
            StretchedBlockSource::Packed {
                nsmax,
                packed,
                offsets: &offsets,
            },
            coeffs,
            nfld,
            out,
        )
    }

    /// Allocating wrapper around [`Self::apply_spectral_packed_into`].
    pub fn apply_spectral_packed<T: FullposFloat>(
        nsmax: usize,
        packed: &[f64],
        coeffs: &[T],
        nfld: usize,
    ) -> Result<Vec<T>> {
        let nspec2 = nspec2_for_truncation(nsmax)?;
        let mut out = vec![T::ZERO; nfld * nspec2];
        Self::apply_spectral_packed_into(nsmax, packed, coeffs, nfld, &mut out)?;
        Ok(out)
    }

    /// Allocating wrapper around [`Self::apply_spectral_into`].
    pub fn apply_spectral<T: FullposFloat>(&self, coeffs: &[T], nfld: usize) -> Result<Vec<T>> {
        let nspec2 = nspec2_for_truncation(self.nsmax)?;
        let mut out = vec![T::ZERO; nfld * nspec2];
        self.apply_spectral_into(coeffs, nfld, &mut out)?;
        Ok(out)
    }

    /// Estimate the heap and struct memory footprint of this stretched filter matrix in bytes.
    pub fn estimated_bytes(&self) -> usize {
        use crate::{mat_bytes, vec_bytes};
        let blocks_bytes: usize = self.blocks.iter().map(mat_bytes).sum();
        core::mem::size_of::<Self>()
            + vec_bytes(&self.profile)
            + vec_bytes(&self.blocks)
            + blocks_bytes
    }
}

/// Thread-safe bounded LRU cache of [`StretchedFilterMatrix`] instances.
#[derive(Debug)]
pub struct StretchedFilterCache {
    cache: crate::ByteLruCache<StretchedFilterKey, StretchedFilterMatrix>,
}

impl Default for StretchedFilterCache {
    fn default() -> Self {
        Self::new_with_limits(
            fullpos_core::runtime_config::stretched_filter_cache_size(),
            fullpos_core::runtime_config::spectral_cache_max_bytes(),
        )
    }
}

impl StretchedFilterCache {
    /// Create a bounded cache retaining at most `max_entries` stretched filter matrices.
    pub fn new(max_entries: usize) -> Self {
        Self::new_with_limits(
            max_entries,
            fullpos_core::runtime_config::spectral_cache_max_bytes(),
        )
    }

    /// Create a bounded cache retaining at most `max_entries` and `max_bytes` stretched filter matrices.
    pub fn new_with_limits(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            cache: crate::ByteLruCache::new(max_entries, max_bytes),
        }
    }

    /// Update the maximum number of cached filter matrices, evicting oldest entries immediately.
    pub fn set_max_entries(&self, max_entries: usize) {
        self.cache.set_max_entries(max_entries);
    }

    /// Update the byte budget for cached filter matrices, evicting oldest entries while `len > 1 && total_bytes > max_bytes`.
    pub fn set_max_bytes(&self, max_bytes: usize) {
        self.cache.set_max_bytes(max_bytes);
    }

    /// Update both entry and byte limits atomically.
    pub fn set_limits(&self, max_entries: usize, max_bytes: usize) {
        self.cache.set_limits(max_entries, max_bytes);
    }

    /// Fetch a cached [`StretchedFilterMatrix`] (promoting it to MRU) or build it outside
    /// the mutex on cache miss so parallel callers never serialize on Legendre/DGEMM setup.
    ///
    /// Evicts the least-recently-used entry once `max_entries` or `max_bytes` is exceeded and checks
    /// `max_deviation_limit` on both cache hits and fresh builds.
    pub fn get_or_build(
        &self,
        nsmax: usize,
        rstret: f64,
        kind: &FilterKind,
        kfpcmax: Option<usize>,
        max_deviation_limit: Option<f64>,
    ) -> Result<Arc<StretchedFilterMatrix>> {
        let (icmax, ndgl) = resolve_stretched_dims(nsmax, rstret, kfpcmax)?;
        let profile = match kind {
            FilterKind::Gaussian { cutoff, exponent } => {
                let resolved_cutoff = cutoff.unwrap_or(nsmax);
                gaussian_filter_profile(icmax, Some(resolved_cutoff), *exponent)?
            }
            FilterKind::Custom(weights) => {
                if weights.len() == icmax + 1 {
                    build_filter_profile(icmax, kind)?
                } else if weights.len() <= icmax + 1 && !weights.is_empty() {
                    if weights.iter().any(|w| !w.is_finite()) {
                        return Err(FullposError::InvalidArgument(
                            "custom filter profile weights must be finite".to_string(),
                        ));
                    }
                    let mut padded = vec![0.0_f64; icmax + 1];
                    padded[..weights.len()].copy_from_slice(weights);
                    padded
                } else {
                    return Err(FullposError::dim_mismatch(
                        format!("at most {} profile weights (0..={icmax})", icmax + 1),
                        format!("{} weights", weights.len()),
                    ));
                }
            }
            _ => build_filter_profile(icmax, kind)?,
        };

        let limit = validate_max_deviation_limit(max_deviation_limit)?;
        let key = StretchedFilterKey::new(nsmax, icmax, rstret, &profile);
        if let Some(mat) = self.cache.get_by(|k| k == &key) {
            if let Some(lim) = limit {
                if mat.max_deviation > lim {
                    return Err(FullposError::NumericalError(format!(
                        "CPFPFILTER: dilatation/contraction deviation {:.3e} exceeds limit {:.3e}",
                        mat.max_deviation, lim
                    )));
                }
            }
            return Ok(mat);
        }

        // Build outside the mutex so parallel callers never serialize on Legendre/DGEMM setup.
        let built = Arc::new(StretchedFilterMatrix::build_with_profile(
            nsmax,
            rstret,
            icmax,
            ndgl,
            profile,
            max_deviation_limit,
        )?);
        let bytes = built.estimated_bytes();
        Ok(self.cache.insert_or_get(key, built, bytes, |a, b| a == b))
    }

    /// Return the current number of cached filter matrices.
    pub fn len(&self) -> usize {
        self.cache.len()
    }

    /// Return the estimated total bytes currently retained in this cache.
    pub fn total_bytes(&self) -> usize {
        self.cache.total_bytes()
    }

    /// Return `true` if the cache is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Drop all cached stretched filter matrices.
    pub fn clear(&self) {
        self.cache.clear();
    }
}

static GLOBAL_STRETCHED_FILTER_CACHE: OnceLock<StretchedFilterCache> = OnceLock::new();

/// Access the process-wide bounded [`StretchedFilterCache`].
pub fn global_stretched_filter_cache() -> &'static StretchedFilterCache {
    GLOBAL_STRETCHED_FILTER_CACHE.get_or_init(StretchedFilterCache::default)
}

#[inline]
pub(crate) fn try_global_stretched_filter_cache() -> Option<&'static StretchedFilterCache> {
    GLOBAL_STRETCHED_FILTER_CACHE.get()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fpfilter_profiles_match_openifs_formulas() {
        let g = gaussian_filter_profile(8, Some(5), 2.0).unwrap();
        for (n, &val) in g.iter().enumerate() {
            let expected = (-0.5 * 2.0 * (n as f64).powi(2) / 25.0).exp();
            assert!((val - expected).abs() < 1e-15, "gaussian n={n}");
        }

        let lp = low_pass_filter_profile(8, 4, 1.5, 0.75).unwrap();
        let zk = (-0.75_f64 * 1.5_f64).exp();
        for (n, &val) in lp.iter().enumerate() {
            let expected = 0.5 * (1.0 - (zk * (n as f64 - 4.0)).tanh());
            assert!((val - expected).abs() < 1e-15, "low_pass n={n}");
        }

        let tr = truncation_filter_profile(8, 3).unwrap();
        assert_eq!(tr, vec![1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn schmidt_stretched_map_preserves_poles_and_area_integral() {
        let quad = sugaw(64).unwrap();
        for &rstret in &[1.0_f64, 1.5, 2.0, 2.5] {
            assert!((schmidt_stretched_mu(1.0, rstret) - 1.0).abs() < 1e-15);
            assert!((schmidt_stretched_mu(-1.0, rstret) + 1.0).abs() < 1e-15);
            assert!((schmidt_map_factor_sq(1.0, rstret) - rstret * rstret).abs() < 1e-13);
            assert!((schmidt_map_factor_sq(-1.0, rstret) - 1.0 / (rstret * rstret)).abs() < 1e-13);

            // (1/2) * integral_{-1}^1 M(mu)^2 dmu = sum_j w_j * M(mu_j)^2 == 1.0.
            let area: f64 = quad
                .mu
                .iter()
                .zip(&quad.weights)
                .map(|(&mu, &w)| w * schmidt_map_factor_sq(mu, rstret))
                .sum();
            assert!(
                (area - 1.0).abs() < 1e-12,
                "rstret={rstret}: area integral = {area}"
            );
        }
    }

    #[test]
    fn stretched_filter_at_unit_rstret_equals_diagonal_matrix() {
        let nsmax = 15;
        let kind = FilterKind::LowPass {
            cutoff: 9,
            selectivity: 1.2,
            exponent: 1.0,
        };
        let expected_profile = build_filter_profile(nsmax, &kind).unwrap();

        // 1. General quadrature kernel itself reproduces diag(profile) to < 1e-13 at RSTRET = 1.0.
        let (icmax, ndgl) = resolve_stretched_dims(nsmax, 1.0, None).unwrap();
        let quad_mat = StretchedFilterMatrix::build_via_quadrature(
            nsmax,
            1.0,
            icmax,
            ndgl,
            expected_profile.clone(),
            Some(1e-12),
        )
        .unwrap();
        assert!(
            quad_mat.max_deviation < 1e-13,
            "RSTRET=1.0 quadrature deviation = {:e}",
            quad_mat.max_deviation
        );
        for m in 0..=nsmax {
            let block = &quad_mat.blocks[m];
            let n_deg = nsmax + 1 - m;
            for r in 0..n_deg {
                for c in 0..n_deg {
                    let expected = if r == c { expected_profile[m + r] } else { 0.0 };
                    assert!(
                        (block[(r, c)] - expected).abs() < 1e-13,
                        "quad m={m} ({r},{c}): got {}, expected {expected}",
                        block[(r, c)]
                    );
                }
            }
        }

        // 2. Public build() at RSTRET = 1.0 is exact diagonal (0.0 deviation).
        let mat = StretchedFilterMatrix::build(nsmax, 1.0, &kind, None, Some(1e-12)).unwrap();
        assert_eq!(mat.max_deviation, 0.0);
        for m in 0..=nsmax {
            let block = &mat.blocks[m];
            let n_deg = nsmax + 1 - m;
            for r in 0..n_deg {
                for c in 0..n_deg {
                    let expected = if r == c { expected_profile[m + r] } else { 0.0 };
                    assert!((block[(r, c)] - expected).abs() < 1e-15);
                }
            }
        }
    }

    #[test]
    fn stretched_filter_gt_one_converges_preserves_constants_and_bounds_energy() {
        let nsmax = 15;
        for &rstret in &[1.5_f64, 2.0, 2.5] {
            let kind = FilterKind::Gaussian {
                cutoff: Some(12),
                exponent: 2.0,
            };
            let mat =
                StretchedFilterMatrix::build(nsmax, rstret, &kind, None, Some(1e-10)).unwrap();
            assert!(
                mat.max_deviation < 1e-10,
                "rstret={rstret}: max_deviation = {:e}",
                mat.max_deviation
            );

            // Constant mode (m=0, n=0) has profile[0] = 1.0 => F^(0) * e_0 == e_0.
            let b0 = &mat.blocks[0];
            assert!(
                (b0[(0, 0)] - 1.0).abs() < 1e-11,
                "rstret={rstret}: F^(0)[0,0] = {}",
                b0[(0, 0)]
            );
            for r in 1..=nsmax {
                assert!(
                    b0[(r, 0)].abs() < 1e-11,
                    "rstret={rstret}: F^(0)[{r},0] = {:e}",
                    b0[(r, 0)]
                );
            }

            // Identity profile (all 1.0) must reproduce identity matrix to < 1e-10.
            let id_kind = FilterKind::Custom(vec![1.0_f64; mat.icmax + 1]);
            let id_mat =
                StretchedFilterMatrix::build(nsmax, rstret, &id_kind, Some(mat.icmax), Some(1e-10))
                    .unwrap();
            for (m, bm) in id_mat.blocks.iter().enumerate().take(nsmax + 1) {
                let n_deg = nsmax + 1 - m;
                for r in 0..n_deg {
                    for c in 0..n_deg {
                        let target = if r == c { 1.0 } else { 0.0 };
                        assert!(
                            (bm[(r, c)] - target).abs() < 1e-9,
                            "rstret={rstret} id m={m} ({r},{c}) err={:e}",
                            (bm[(r, c)] - target).abs()
                        );
                    }
                }
            }

            // Packed blocks round-trip + apply_spectral consistency.
            let (packed, offsets) = mat.packed_blocks();
            assert_eq!(offsets.len(), nsmax + 2);
            assert_eq!(packed.len(), stretched_matrix_len(nsmax));
            let reloaded = StretchedFilterMatrix::from_packed_blocks(nsmax, &packed).unwrap();

            let nspec2 = nspec2_for_truncation(nsmax).unwrap();
            let nfld = 3;
            let mut coeffs = vec![0.0_f64; nfld * nspec2];
            for (i, v) in coeffs.iter_mut().enumerate() {
                *v = ((i as f64) * 0.37).sin() * 0.5;
            }
            // Zero m=0 imaginary entries as required by ecTrans layout.
            for f in 0..nfld {
                for n in 0..=nsmax {
                    coeffs[f * nspec2 + 2 * n + 1] = 0.0;
                }
            }

            let y1 = mat.apply_spectral(&coeffs, nfld).unwrap();
            let y2 = reloaded.apply_spectral(&coeffs, nfld).unwrap();
            let max_diff = y1
                .iter()
                .zip(&y2)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(max_diff < 1e-15, "packed round-trip diff = {max_diff:e}");

            // Check energy reduction in geographical norm via high-truncation quadrature:
            // Applying the filter twice must not blow up and strictly damps high modes.
            let y_twice = mat.apply_spectral(&y1, nfld).unwrap();
            let e0: f64 = coeffs.iter().map(|v| v * v).sum();
            let e1: f64 = y1.iter().map(|v| v * v).sum();
            let e2: f64 = y_twice.iter().map(|v| v * v).sum();
            assert!(
                e2 < e1 && e1 < e0,
                "rstret={rstret}: expected monotonic energy damping e2={e2} < e1={e1} < e0={e0}"
            );
        }
    }

    #[test]
    fn stretched_filter_cache_bounds_and_clears() {
        let cache = StretchedFilterCache::new(2);
        let k1 = FilterKind::Gaussian {
            cutoff: Some(6),
            exponent: 1.0,
        };
        let k2 = FilterKind::Gaussian {
            cutoff: Some(5),
            exponent: 2.0,
        };
        let k3 = FilterKind::LowPass {
            cutoff: 4,
            selectivity: 1.0,
            exponent: 1.0,
        };
        let m1 = cache.get_or_build(8, 1.5, &k1, None, None).unwrap();
        let m1_hit = cache.get_or_build(8, 1.5, &k1, None, None).unwrap();
        assert!(Arc::ptr_eq(&m1, &m1_hit));
        let _ = cache.get_or_build(8, 1.5, &k2, None, None).unwrap();
        assert_eq!(cache.len(), 2);
        let _ = cache.get_or_build(8, 1.5, &k3, None, None).unwrap();
        assert_eq!(cache.len(), 2);
        cache.clear();
        assert!(cache.is_empty());
    }

    #[test]
    fn cesaro_filter_profile_matches_mir_recurrence_and_edge_cases() {
        // Exact analytical values for T=4, k=2.0, tmin=1: [1, 4/6, 2/5, 1/5, 1/15].
        let p = cesaro_filter_profile(4, 2.0, 1).unwrap();
        assert_eq!(p.len(), 5);
        assert_eq!(p[0], 1.0);
        let expected = [
            1.0_f64,
            1.0 * 4.0 / 6.0,
            (1.0 * 4.0 / 6.0) * 3.0 / 5.0,
            ((1.0 * 4.0 / 6.0) * 3.0 / 5.0) * 2.0 / 4.0,
            (((1.0 * 4.0 / 6.0) * 3.0 / 5.0) * 2.0 / 4.0) * 1.0 / 3.0,
        ];
        assert_eq!(p, expected);

        // k = 0.0 is exact identity.
        let id = cesaro_filter_profile(16, 0.0, 1).unwrap();
        assert!(id.iter().all(|&v| v == 1.0));

        // tmin > 1 keeps [0..tmin] identically 1.0 and decays monotonically from tmin..=T.
        let p_tmin = cesaro_filter_profile(10, 1.5, 4).unwrap();
        assert!(p_tmin[..4].iter().all(|&v| v == 1.0));
        for n in 4..=10 {
            assert!(p_tmin[n] < p_tmin[n - 1] && p_tmin[n] > 0.0);
        }

        // tmin == trunc.
        let p_edge = cesaro_filter_profile(5, 2.0, 5).unwrap();
        assert!(p_edge[..5].iter().all(|&v| v == 1.0));
        assert_eq!(p_edge[5], 1.0 / 3.0);

        // Invalid parameters must error.
        assert!(cesaro_filter_profile(5, -0.1, 1).is_err());
        assert!(cesaro_filter_profile(5, f64::NAN, 1).is_err());
        assert!(cesaro_filter_profile(5, f64::INFINITY, 1).is_err());
        assert!(cesaro_filter_profile(5, 2.0, 0).is_err());
        assert!(cesaro_filter_profile(5, 2.0, 6).is_err());
        assert!(cesaro_filter_profile(0, 2.0, 1).is_err());
    }

    #[test]
    fn apply_cesaro_spectral_matches_mir_f64_and_f32() {
        let trunc = 12_usize;
        let nspec2 = nspec2_for_truncation(trunc).unwrap();
        let nfld = 4_usize;
        let coeffs_f64: Vec<f64> = (0..nfld * nspec2)
            .map(|i| ((i as f64) * 0.137).sin() * 2.5 - 0.3)
            .collect();
        let profile = cesaro_filter_profile(trunc, 2.0, 3).unwrap();

        // Direct MIR reference loop.
        let mut expected = coeffs_f64.clone();
        for f in 0..nfld {
            let base = f * nspec2;
            let mut k = 0_usize;
            for m in 0..=trunc {
                for &w in &profile[m..=trunc] {
                    expected[base + k] *= w;
                    expected[base + k + 1] *= w;
                    k += 2;
                }
            }
        }

        let got = apply_cesaro_spectral(&coeffs_f64, nfld, trunc, 2.0, 3).unwrap();
        assert_eq!(got, expected);

        let mut got_into = vec![0.0_f64; nfld * nspec2];
        apply_cesaro_spectral_into(&coeffs_f64, nfld, trunc, 2.0, 3, &mut got_into).unwrap();
        assert_eq!(got_into, expected);

        // Native f32 parity.
        let coeffs_f32: Vec<f32> = coeffs_f64.iter().map(|&v| v as f32).collect();
        let got_f32 = apply_cesaro_spectral(&coeffs_f32, nfld, trunc, 2.0, 3).unwrap();
        let max_err = got_f32
            .iter()
            .zip(&expected)
            .map(|(&a, &b)| (f64::from(a) - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_err < 1e-6, "cesaro f32 max_err = {max_err:e}");

        // Empty batch & dim mismatch.
        assert!(apply_cesaro_spectral::<f64>(&[], 0, trunc, 2.0, 1)
            .unwrap()
            .is_empty());
        assert!(apply_cesaro_spectral(&coeffs_f64[..nspec2 - 2], 1, trunc, 2.0, 1).is_err());
    }

    #[test]
    fn apply_bandpass_spectral_matches_mir_edge_cases() {
        let trunc = 12_usize;
        let nspec2 = nspec2_for_truncation(trunc).unwrap();
        let nfld = 4_usize;
        let coeffs_f64: Vec<f64> = (0..nfld * nspec2)
            .map(|i| ((i as f64) * 0.211).cos() * 3.0 + 0.5)
            .collect();

        let cases = [
            (0_usize, trunc, 0_usize, trunc),
            (2, 7, 4, 10),
            (3, 3, 5, 5),
            (0, 0, 1, 1),
            (8, 12, 0, 5), // empty band (min_m > max_n)
        ];
        for (min_m, max_m, min_n, max_n) in cases {
            let mut expected = vec![0.0_f64; nfld * nspec2];
            for f in 0..nfld {
                let base = f * nspec2;
                let mut j = 0_usize;
                for m in 0..=trunc {
                    for n in m..=trunc {
                        if min_m <= m && m <= max_m && min_n <= n && n <= max_n {
                            expected[base + j] = coeffs_f64[base + j];
                            expected[base + j + 1] = coeffs_f64[base + j + 1];
                        }
                        j += 2;
                    }
                }
            }
            let got = apply_bandpass_spectral(&coeffs_f64, nfld, trunc, min_m, max_m, min_n, max_n)
                .unwrap();
            assert_eq!(got, expected, "bandpass ({min_m},{max_m},{min_n},{max_n})");

            let mut got_into = vec![99.0_f64; nfld * nspec2];
            apply_bandpass_spectral_into(
                &coeffs_f64,
                nfld,
                trunc,
                min_m,
                max_m,
                min_n,
                max_n,
                &mut got_into,
            )
            .unwrap();
            assert_eq!(got_into, expected);
        }

        // f32 bit-exact copy inside kept band.
        let coeffs_f32: Vec<f32> = coeffs_f64.iter().map(|&v| v as f32).collect();
        let got_f32 = apply_bandpass_spectral(&coeffs_f32, nfld, trunc, 2, 7, 4, 10).unwrap();
        let mut j = 0_usize;
        for m in 0..=trunc {
            for n in m..=trunc {
                let keep = (2..=7).contains(&m) && (4..=10).contains(&n);
                if keep {
                    assert_eq!(got_f32[j], coeffs_f32[j]);
                    assert_eq!(got_f32[j + 1], coeffs_f32[j + 1]);
                } else {
                    assert_eq!(got_f32[j], 0.0);
                    assert_eq!(got_f32[j + 1], 0.0);
                }
                j += 2;
            }
        }

        // trunc == 0 valid case.
        let t0 = apply_bandpass_spectral(&[3.5_f64, 0.0], 1, 0, 0, 0, 0, 0).unwrap();
        assert_eq!(t0, vec![3.5_f64, 0.0]);

        // Invalid bounds must error.
        assert!(apply_bandpass_spectral(&coeffs_f64, nfld, trunc, 5, 3, 0, trunc).is_err());
        assert!(apply_bandpass_spectral(&coeffs_f64, nfld, trunc, 0, trunc + 1, 0, trunc).is_err());
        assert!(apply_bandpass_spectral(&coeffs_f64, nfld, trunc, 0, trunc, 6, 4).is_err());
        assert!(apply_bandpass_spectral(&coeffs_f64, nfld, trunc, 0, trunc, 0, trunc + 1).is_err());

        // Out-of-band NaN / Inf must propagate as NaN (empty & non-empty passbands).
        for (min_m, max_m, min_n, max_n) in [(2, 7, 4, 10), (8, 12, 0, 5)] {
            let mut with_nan = coeffs_f64.clone();
            with_nan[0] = f64::NAN;
            with_nan[1] = f64::INFINITY;
            let got = apply_bandpass_spectral(&with_nan, nfld, trunc, min_m, max_m, min_n, max_n)
                .unwrap();
            assert!(got[0].is_nan() && got[1].is_nan());
        }
        assert!(gaussian_filter_profile(trunc, None, -10_000.0).is_err());
        assert!(gaussian_filter_profile(trunc, None, -0.1).is_err());
        assert!(gaussian_filter_profile(trunc, None, f64::NAN).is_err());
    }

    #[test]
    fn stretched_filter_cache_set_max_entries_evicts_lru() {
        let cache = StretchedFilterCache::new(4);
        let kind = FilterKind::Gaussian {
            cutoff: None,
            exponent: 1.0,
        };
        let f1 = cache.get_or_build(4, 1.5, &kind, None, None).unwrap();
        let f2 = cache.get_or_build(6, 1.5, &kind, None, None).unwrap();
        let f3 = cache.get_or_build(8, 1.5, &kind, None, None).unwrap();
        assert_eq!(cache.len(), 3);
        // Touch f1 so order becomes [f2, f3, f1]; shrinking to 2 must evict f2.
        let f1_hit = cache.get_or_build(4, 1.5, &kind, None, None).unwrap();
        assert!(Arc::ptr_eq(&f1, &f1_hit));

        cache.set_max_entries(2);
        assert_eq!(cache.len(), 2);
        let f3_hit = cache.get_or_build(8, 1.5, &kind, None, None).unwrap();
        assert!(Arc::ptr_eq(&f3, &f3_hit));
        let f2_rebuilt = cache.get_or_build(6, 1.5, &kind, None, None).unwrap();
        assert!(!Arc::ptr_eq(&f2, &f2_rebuilt));
    }

    #[test]
    fn unit_stretch_respects_runtime_config_tolerance() {
        crate::with_runtime_config(
            |cfg| cfg.unit_stretch_tol = 1.0e-8,
            || {
                assert!(is_unit_stretch(1.0 + 5.0e-9));
                assert!(!is_unit_stretch(1.0 + 2.0e-8));
            },
        );
        crate::with_runtime_config(
            |cfg| cfg.unit_stretch_tol = 0.0,
            || {
                assert!(is_unit_stretch(1.0));
                assert!(!is_unit_stretch(1.0 + 1.0e-15));
            },
        );
    }

    #[test]
    fn low_pass_large_selectivity_and_stretched_limit_validation() {
        let prof = low_pass_filter_profile(10, 5, -800.0, 1.0).unwrap();
        assert!(prof.iter().all(|v| v.is_finite()));
        assert_eq!(prof[5], 0.5);
        assert!(prof[..5].iter().all(|&v| v == 1.0));
        assert!(prof[6..].iter().all(|&v| v == 0.0));

        let cache = StretchedFilterCache::new(4);
        let kind = FilterKind::Gaussian {
            cutoff: None,
            exponent: 1.0,
        };
        assert!(cache.get_or_build(8, 1.5, &kind, None, None).is_ok());
        assert!(matches!(
            cache.get_or_build(8, 1.5, &kind, None, Some(f64::NAN)),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            cache.get_or_build(8, 1.5, &kind, None, Some(-1.0)),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            cache.get_or_build(8, 1.0, &kind, None, Some(f64::NAN)),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            cache.get_or_build(8, 1.0, &kind, None, Some(-0.5)),
            Err(FullposError::InvalidArgument(_))
        ));
    }

    #[test]
    fn packed_slice_apply_spectral_matches_owned_f64_f32_and_chunked() {
        let nsmax = 15_usize;
        let kind = FilterKind::Gaussian {
            cutoff: Some(11),
            exponent: 2.0,
        };
        let mat = StretchedFilterMatrix::build(nsmax, 2.0, &kind, None, Some(1e-10)).unwrap();
        let (packed, _) = mat.packed_blocks();
        let nspec2 = nspec2_for_truncation(nsmax).unwrap();

        // Exercise multi-chunk path (nfld = 40 > APPLY_FIELD_CHUNK = 32).
        let nfld = 40_usize;
        let mut coeffs_f64 = vec![0.0_f64; nfld * nspec2];
        for (i, v) in coeffs_f64.iter_mut().enumerate() {
            *v = ((i as f64) * 0.23).sin() * 1.5 - 0.1;
        }
        for f in 0..nfld {
            for n in 0..=nsmax {
                coeffs_f64[f * nspec2 + 2 * n + 1] = 0.0;
            }
        }

        let owned_f64 = mat.apply_spectral(&coeffs_f64, nfld).unwrap();
        let packed_f64 =
            StretchedFilterMatrix::apply_spectral_packed(nsmax, &packed, &coeffs_f64, nfld)
                .unwrap();
        let max_diff_f64 = owned_f64
            .iter()
            .zip(&packed_f64)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff_f64 < 1e-13,
            "packed vs owned f64 diff = {max_diff_f64:e}"
        );

        let coeffs_f32: Vec<f32> = coeffs_f64.iter().map(|&v| v as f32).collect();
        let owned_f32 = mat.apply_spectral(&coeffs_f32, nfld).unwrap();
        let packed_f32 =
            StretchedFilterMatrix::apply_spectral_packed(nsmax, &packed, &coeffs_f32, nfld)
                .unwrap();
        let max_diff_f32 = owned_f32
            .iter()
            .zip(&packed_f32)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff_f32 < 1e-6,
            "packed vs owned f32 diff = {max_diff_f32:e}"
        );

        // nfld == 0 succeeds for valid packed length and errors for invalid packed length.
        assert!(
            StretchedFilterMatrix::apply_spectral_packed::<f64>(nsmax, &packed, &[], 0)
                .unwrap()
                .is_empty()
        );
        assert!(StretchedFilterMatrix::apply_spectral_packed::<f64>(
            nsmax,
            &packed[..packed.len() - 1],
            &[],
            0
        )
        .is_err());

        // nsmax == 0 edge case.
        let t0 =
            StretchedFilterMatrix::apply_spectral_packed(0, &[0.75], &[4.0_f64, 0.0], 1).unwrap();
        assert!((t0[0] - 3.0).abs() < 1e-15);
        assert_eq!(t0[1], 0.0);
    }
}
