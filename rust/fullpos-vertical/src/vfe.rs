//! Pure-Rust ECMWF OpenIFS CY50R1 Vertical Finite Element (VFE) operators
//! (`VERDERFE` and `VERINTS`).
//!
//! Reference upstream routines (OpenIFS CY50R1):
//! - `ifs-source/arpifs/utility/verderfe.F90` — compatible P1/P0 finite-element
//!   vertical derivative solved via tridiagonal linear system (`TRIDIA`).
//! - `ifs-source/arpifs/utility/verints.F90` — full vertical integral contraction
//!   against the terminal row of the VFE integral operator matrix `PINTE`.
//!
//! Precision & memory architecture:
//! - Single non-generic `f64` inner column implementation per kernel (`f32`/`f64`
//!   boundary conversion only, avoiding monomorphization `.text` bloat).
//! - Tile-reused scratch buffers (`VerderfeScratch`) with zero per-column heap
//!   allocations in hot loops.

use fullpos_core::streaming::STREAM_TILE_COLS;
use fullpos_core::{FullposError, Result};
use rayon::prelude::*;

use crate::pp_chain::should_parallelize;

/// Configuration knobs for OpenIFS CY50R1 VFE operators (`VERDERFE` / `VERINTS`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VfeConfig {
    /// Default bottom sub-diagonal correction factor (`PCORR`) when omitted (`1.0`).
    pub default_pcorr: f64,
    /// Whether to apply `pcorr` / `default_pcorr` on the bottom sub-diagonal of `VERDERFE`
    /// (`true` matches the OpenMP/TRIDIA branch; `false` forces `1.0` matching the serial loop).
    pub apply_pcorr: bool,
    /// Optional 0-based operator row index in `pinte` for `VERINTS`
    /// (`None` selects the terminal row `klevout - 1`, matching `PINTE(KLEVOUT, :)`).
    pub pinte_row: Option<usize>,
    /// Validate finiteness of input arrays and non-zero `deta_ratio` / tridiagonal pivots.
    pub validate_inputs: bool,
}

impl Default for VfeConfig {
    fn default() -> Self {
        Self {
            default_pcorr: 1.0,
            apply_pcorr: true,
            pinte_row: None,
            validate_inputs: true,
        }
    }
}

impl VfeConfig {
    /// Validate VFE configuration parameters.
    pub fn validate(&self) -> Result<()> {
        if !self.default_pcorr.is_finite() {
            return Err(FullposError::InvalidArgument(format!(
                "VfeConfig.default_pcorr must be finite, got {}",
                self.default_pcorr
            )));
        }
        Ok(())
    }
}

/// Precision-erased immutable input slice for boundary `f32`/`f64` conversion.
#[derive(Debug, Clone, Copy)]
pub enum VfeSlice<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
}

impl<'a> VfeSlice<'a> {
    #[inline]
    pub fn len(self) -> usize {
        match self {
            Self::F32(s) => s.len(),
            Self::F64(s) => s.len(),
        }
    }

    #[inline]
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn get_f64(self, idx: usize) -> f64 {
        match self {
            Self::F32(s) => s[idx] as f64,
            Self::F64(s) => s[idx],
        }
    }

    #[inline]
    fn as_f64_row_or_fill<'b>(self, row: usize, stride: usize, scratch: &'b mut [f64]) -> &'b [f64]
    where
        'a: 'b,
    {
        let start = row * stride;
        let end = start + stride;
        match self {
            Self::F64(s) => &s[start..end],
            Self::F32(s) => {
                for (dst, &src) in scratch[..stride].iter_mut().zip(&s[start..end]) {
                    *dst = src as f64;
                }
                &scratch[..stride]
            }
        }
    }
}

/// Precision-erased mutable output slice for boundary `f32`/`f64` conversion.
#[derive(Debug)]
pub enum VfeSliceMut<'a> {
    F32(&'a mut [f32]),
    F64(&'a mut [f64]),
}

impl VfeSliceMut<'_> {
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::F32(s) => s.len(),
            Self::F64(s) => s.len(),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Tile-reused scratch workspace for [`verderfe_col_f64`] and [`verderfe_batch`].
#[derive(Debug, Clone, Default)]
pub struct VerderfeScratch {
    w: Vec<f64>,
    y: Vec<f64>,
    delph: Vec<f64>,
    rdelpf: Vec<f64>,
    pin: Vec<f64>,
    pout: Vec<f64>,
}

impl VerderfeScratch {
    /// Allocate scratch buffers sized for `nlev` full levels (`nlev + 1` half levels).
    pub fn new(nlev: usize) -> Self {
        let mut s = Self::default();
        s.ensure(nlev);
        s
    }

    #[inline]
    fn ensure(&mut self, nlev: usize) {
        let nh = nlev + 1;
        if self.w.len() < nh {
            self.w.resize(nh, 0.0);
        }
        if self.y.len() < nh {
            self.y.resize(nh, 0.0);
        }
        if self.delph.len() < nlev {
            self.delph.resize(nlev, 0.0);
        }
        if self.rdelpf.len() < nh {
            self.rdelpf.resize(nh, 0.0);
        }
        if self.pin.len() < nh {
            self.pin.resize(nh, 0.0);
        }
        if self.pout.len() < nh {
            self.pout.resize(nh, 0.0);
        }
    }
}

#[inline]
fn effective_tile_cols(ncol: usize) -> usize {
    let cfg = fullpos_core::runtime_config::vertical_tile_cols();
    cfg.clamp(1, STREAM_TILE_COLS).min(ncol.max(1))
}

#[inline]
fn adaptive_tile_cols(ncol: usize, work_items: usize, max_tile_cols: usize) -> usize {
    if !should_parallelize(work_items) {
        return max_tile_cols;
    }
    let n_threads = fullpos_core::active_rayon_threads().max(1);
    if ncol >= max_tile_cols * (n_threads * 2) {
        max_tile_cols
    } else {
        (ncol / (n_threads * 4))
            .clamp(32.min(max_tile_cols), max_tile_cols)
            .min(ncol.max(1))
    }
}

#[derive(Clone, Copy)]
struct DisjointMutPtr<T>(*mut T);

// SAFETY: Level-major VFE kernels partition `0..ncol` into strictly disjoint
// column ranges `[col_off..col_off + tn)` across Rayon tasks; no element is
// ever aliased or read concurrently.
unsafe impl<T: Send> Send for DisjointMutPtr<T> {}
// SAFETY: Each Rayon task writes exclusively to its disjoint `[col_off..col_off + tn)`
// column slice, so sharing `DisjointMutPtr<T>` across threads introduces no data races.
unsafe impl<T: Send> Sync for DisjointMutPtr<T> {}

#[derive(Clone, Copy)]
enum LmOutPtr {
    F32(DisjointMutPtr<f32>),
    F64(DisjointMutPtr<f64>),
}

const VALIDATE_CHUNK: usize = 4096;

#[inline]
fn validate_f64_chunk(chunk: &[f64], base: usize, name: &str) -> Result<()> {
    for (off, &v) in chunk.iter().enumerate() {
        if !v.is_finite() {
            return Err(FullposError::NumericalError(format!(
                "{name} must be finite at index {}, got {v}",
                base + off
            )));
        }
    }
    Ok(())
}

#[inline]
fn validate_f32_chunk(chunk: &[f32], base: usize, name: &str) -> Result<()> {
    for (off, &v) in chunk.iter().enumerate() {
        if !v.is_finite() {
            return Err(FullposError::NumericalError(format!(
                "{name} must be finite at index {}, got {v}",
                base + off
            )));
        }
    }
    Ok(())
}

fn validate_f64_slice(
    slice: &[f64],
    expected_len: usize,
    name: &str,
    check_finite: bool,
) -> Result<()> {
    if slice.len() != expected_len {
        return Err(FullposError::dim_mismatch(
            format!("{name} length {expected_len}"),
            slice.len().to_string(),
        ));
    }
    if check_finite {
        if should_parallelize(slice.len()) {
            slice
                .par_chunks(VALIDATE_CHUNK)
                .enumerate()
                .try_for_each(|(ci, c)| validate_f64_chunk(c, ci * VALIDATE_CHUNK, name))?;
        } else {
            validate_f64_chunk(slice, 0, name)?;
        }
    }
    Ok(())
}

fn validate_vfe_slice(
    slice: VfeSlice<'_>,
    expected_len: usize,
    name: &str,
    check_finite: bool,
) -> Result<()> {
    if slice.len() != expected_len {
        return Err(FullposError::dim_mismatch(
            format!("{name} length {expected_len}"),
            slice.len().to_string(),
        ));
    }
    if check_finite {
        match slice {
            VfeSlice::F64(s) => {
                if should_parallelize(s.len()) {
                    s.par_chunks(VALIDATE_CHUNK)
                        .enumerate()
                        .try_for_each(|(ci, c)| validate_f64_chunk(c, ci * VALIDATE_CHUNK, name))?;
                } else {
                    validate_f64_chunk(s, 0, name)?;
                }
            }
            VfeSlice::F32(s) => {
                if should_parallelize(s.len()) {
                    s.par_chunks(VALIDATE_CHUNK)
                        .enumerate()
                        .try_for_each(|(ci, c)| validate_f32_chunk(c, ci * VALIDATE_CHUNK, name))?;
                } else {
                    validate_f32_chunk(s, 0, name)?;
                }
            }
        }
    }
    Ok(())
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn verderfe_col_workspace(
    deta_ratio: &[f64],
    delph: &[f64],
    rdelpf: &[f64],
    pin: &[f64],
    pcorr: f64,
    validate: bool,
    pout: &mut [f64],
    w: &mut [f64],
    y: &mut [f64],
) -> Result<()> {
    let nlev = deta_ratio.len();
    if nlev == 0 {
        return Err(FullposError::InvalidArgument(
            "verderfe requires nlev >= 1".to_string(),
        ));
    }
    let nh = nlev + 1;
    if delph.len() != nlev || rdelpf.len() != nh || pin.len() != nh || pout.len() != nh {
        return Err(FullposError::InvalidArgument(format!(
            "verderfe column dimension mismatch: nlev={nlev}, delph={}, rdelpf={}, pin={}, pout={}",
            delph.len(),
            rdelpf.len(),
            pin.len(),
            pout.len()
        )));
    }
    let w = &mut w[..nh];
    let y = &mut y[..nh];

    let mut delta_prev = delph[0] / deta_ratio[0];
    let b0 = rdelpf[0] * (delta_prev / 3.0);
    let c0 = rdelpf[0] * (delta_prev / 6.0);
    if validate && (!b0.is_finite() || b0 == 0.0) {
        return Err(FullposError::NumericalError(format!(
            "verderfe encountered singular top pivot b0={b0}"
        )));
    }
    w[0] = -c0 / b0;
    y[0] = pin[0] / b0;

    for j in 1..nlev {
        let delta_cur = delph[j] / deta_ratio[j];
        let a_j = rdelpf[j] * (delta_prev / 6.0);
        let b_j = rdelpf[j] * ((delta_prev + delta_cur) / 3.0);
        let c_j = rdelpf[j] * (delta_cur / 6.0);
        let denom = a_j * w[j - 1] + b_j;
        if validate && (!denom.is_finite() || denom == 0.0) {
            return Err(FullposError::NumericalError(format!(
                "verderfe encountered singular tridiagonal pivot at half level {j}: {denom}"
            )));
        }
        let deno = 1.0 / denom;
        w[j] = -c_j * deno;
        y[j] = (pin[j] - y[j - 1] * a_j) * deno;
        delta_prev = delta_cur;
    }

    let a_n = rdelpf[nlev] * ((pcorr * delta_prev) / 6.0);
    let b_n = rdelpf[nlev] * (delta_prev / 3.0);
    let denom_n = a_n * w[nlev - 1] + b_n;
    if validate && (!denom_n.is_finite() || denom_n == 0.0) {
        return Err(FullposError::NumericalError(format!(
            "verderfe encountered singular bottom pivot at half level {nlev}: {denom_n}"
        )));
    }
    let deno_n = 1.0 / denom_n;
    y[nlev] = (pin[nlev] - y[nlev - 1] * a_n) * deno_n;

    pout[nlev] = y[nlev];
    for j in (0..nlev).rev() {
        pout[j] = y[j] + w[j] * pout[j + 1];
    }
    Ok(())
}

/// Solve a single column of OpenIFS CY50R1 `VERDERFE` in `f64` using tile-reused scratch.
///
/// Arguments:
/// - `deta_ratio`: length `nlev` (`delta_eta_d / delta_eta_i` at full levels).
/// - `delph`: length `nlev` (`delta_prehyd` at full levels).
/// - `rdelpf`: length `nlev + 1` (`1 / delta_prehyd` at half levels `0..=nlev`).
/// - `pin`: length `nlev + 1` input values on half levels `0..=nlev`.
/// - `pcorr`: bottom sub-diagonal correction factor (`1.0` when omitted).
/// - `validate`: check non-zero pivots and finiteness.
/// - `pout`: length `nlev + 1` output values on half levels `0..=nlev`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub fn verderfe_col_f64(
    deta_ratio: &[f64],
    delph: &[f64],
    rdelpf: &[f64],
    pin: &[f64],
    pcorr: f64,
    validate: bool,
    pout: &mut [f64],
    scratch: &mut VerderfeScratch,
) -> Result<()> {
    scratch.ensure(deta_ratio.len());
    verderfe_col_workspace(
        deta_ratio,
        delph,
        rdelpf,
        pin,
        pcorr,
        validate,
        pout,
        &mut scratch.w,
        &mut scratch.y,
    )
}

/// Solve a single column of OpenIFS CY50R1 `VERINTS` full vertical integral in `f64`.
#[inline]
pub fn verints_col_f64(weights: &[f64], pin: &[f64]) -> f64 {
    let mut sum = 0.0_f64;
    for (&p, &w) in pin.iter().zip(weights.iter()) {
        sum += p * w;
    }
    sum
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn verderfe_tile_inner(
    col_off: usize,
    tn: usize,
    nlev: usize,
    deta_ratio: &[f64],
    delph: VfeSlice<'_>,
    delph_shared: bool,
    rdelpf: VfeSlice<'_>,
    rdelpf_shared: bool,
    pin: VfeSlice<'_>,
    pcorr: Option<VfeSlice<'_>>,
    config: &VfeConfig,
    mut out_f64: Option<&mut [f64]>,
    mut out_f32: Option<&mut [f32]>,
) -> Result<()> {
    let nh = nlev + 1;
    let mut scratch = VerderfeScratch::new(nlev);

    for lj in 0..tn {
        let j = col_off + lj;
        let delph_row = if delph_shared { 0 } else { j };
        let rdelpf_row = if rdelpf_shared { 0 } else { j };
        let eff_pcorr = if config.apply_pcorr {
            pcorr.map_or(config.default_pcorr, |pc| pc.get_f64(j))
        } else {
            1.0
        };

        let delph_col = delph.as_f64_row_or_fill(delph_row, nlev, &mut scratch.delph);
        let rdelpf_col = rdelpf.as_f64_row_or_fill(rdelpf_row, nh, &mut scratch.rdelpf);
        let pin_col = pin.as_f64_row_or_fill(j, nh, &mut scratch.pin);

        if config.validate_inputs {
            if !delph_shared {
                validate_f64_chunk(delph_col, delph_row * nlev, "delph")?;
            }
            if !rdelpf_shared {
                validate_f64_chunk(rdelpf_col, rdelpf_row * nh, "rdelpf")?;
            }
            validate_f64_chunk(pin_col, j * nh, "pin")?;
            if let Some(pc) = pcorr {
                let pcv = pc.get_f64(j);
                if !pcv.is_finite() {
                    return Err(FullposError::NumericalError(format!(
                        "pcorr must be finite at index {j}, got {pcv}"
                    )));
                }
            }
        }

        if let Some(ref mut dst64) = out_f64 {
            verderfe_col_workspace(
                deta_ratio,
                delph_col,
                rdelpf_col,
                pin_col,
                eff_pcorr,
                config.validate_inputs,
                &mut dst64[lj * nh..(lj + 1) * nh],
                &mut scratch.w,
                &mut scratch.y,
            )?;
        } else if let Some(ref mut dst32) = out_f32 {
            verderfe_col_workspace(
                deta_ratio,
                delph_col,
                rdelpf_col,
                pin_col,
                eff_pcorr,
                config.validate_inputs,
                &mut scratch.pout[..nh],
                &mut scratch.w,
                &mut scratch.y,
            )?;
            let out32 = &mut dst32[lj * nh..(lj + 1) * nh];
            for (d, &s) in out32.iter_mut().zip(&scratch.pout[..nh]) {
                *d = s as f32;
            }
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn prepare_verderfe_inputs(
    deta_ratio: &[f64],
    delph: VfeSlice<'_>,
    rdelpf: VfeSlice<'_>,
    pin: VfeSlice<'_>,
    pcorr: Option<VfeSlice<'_>>,
    ncol: usize,
    nlev: usize,
    config: &VfeConfig,
    pout_len: usize,
) -> Result<(bool, bool)> {
    config.validate()?;
    if ncol == 0 {
        return Err(FullposError::InvalidArgument(
            "verderfe requires ncol >= 1".to_string(),
        ));
    }
    if nlev == 0 {
        return Err(FullposError::InvalidArgument(
            "verderfe requires nlev >= 1".to_string(),
        ));
    }
    let nh = nlev + 1;
    validate_f64_slice(deta_ratio, nlev, "deta_ratio", config.validate_inputs)?;
    for (idx, &dr) in deta_ratio.iter().enumerate() {
        if dr == 0.0 {
            return Err(FullposError::InvalidArgument(format!(
                "deta_ratio must be non-zero at level {idx}, got 0.0"
            )));
        }
    }

    let delph_shared = delph.len() == nlev && ncol > 1;
    let delph_expected = if delph_shared { nlev } else { ncol * nlev };
    validate_vfe_slice(
        delph,
        delph_expected,
        "delph",
        config.validate_inputs && delph_shared,
    )?;

    let rdelpf_shared = rdelpf.len() == nh && ncol > 1;
    let rdelpf_expected = if rdelpf_shared { nh } else { ncol * nh };
    validate_vfe_slice(
        rdelpf,
        rdelpf_expected,
        "rdelpf",
        config.validate_inputs && rdelpf_shared,
    )?;

    validate_vfe_slice(pin, ncol * nh, "pin", false)?;
    if let Some(pc) = pcorr {
        validate_vfe_slice(pc, ncol, "pcorr", false)?;
    }
    if pout_len != ncol * nh {
        return Err(FullposError::dim_mismatch(
            format!("pout length {}", ncol * nh),
            pout_len.to_string(),
        ));
    }
    Ok((delph_shared, rdelpf_shared))
}

/// Batch OpenIFS CY50R1 `VERDERFE` operator across `ncol` columns with single non-generic `f64` core.
///
/// Shapes (row-major `[ncol, *]`):
/// - `deta_ratio`: `[nlev]` (`f64`, non-zero)
/// - `delph`: `[ncol, nlev]` or shared `[nlev]`
/// - `rdelpf`: `[ncol, nlev + 1]` or shared `[nlev + 1]`
/// - `pin`: `[ncol, nlev + 1]`
/// - `pcorr`: optional `[ncol]`
/// - `pout`: `[ncol, nlev + 1]`
#[allow(clippy::too_many_arguments)]
pub fn verderfe_batch(
    deta_ratio: &[f64],
    delph: VfeSlice<'_>,
    rdelpf: VfeSlice<'_>,
    pin: VfeSlice<'_>,
    pcorr: Option<VfeSlice<'_>>,
    ncol: usize,
    nlev: usize,
    config: &VfeConfig,
    pout: VfeSliceMut<'_>,
) -> Result<()> {
    let (delph_shared, rdelpf_shared) = prepare_verderfe_inputs(
        deta_ratio,
        delph,
        rdelpf,
        pin,
        pcorr,
        ncol,
        nlev,
        config,
        pout.len(),
    )?;
    let nh = nlev + 1;

    let work_items = ncol * nh;
    let tile_cols = adaptive_tile_cols(ncol, work_items, effective_tile_cols(ncol));
    let tile_out_elems = tile_cols * nh;

    match pout {
        VfeSliceMut::F64(out64) => {
            let run = |(tile_idx, out_tile): (usize, &mut [f64])| -> Result<()> {
                let col_off = tile_idx * tile_cols;
                let tn = out_tile.len() / nh;
                verderfe_tile_inner(
                    col_off,
                    tn,
                    nlev,
                    deta_ratio,
                    delph,
                    delph_shared,
                    rdelpf,
                    rdelpf_shared,
                    pin,
                    pcorr,
                    config,
                    Some(out_tile),
                    None,
                )
            };
            if should_parallelize(work_items) && ncol > tile_cols {
                out64
                    .par_chunks_mut(tile_out_elems)
                    .enumerate()
                    .try_for_each(run)
            } else {
                out64
                    .chunks_mut(tile_out_elems)
                    .enumerate()
                    .try_for_each(run)
            }
        }
        VfeSliceMut::F32(out32) => {
            let run = |(tile_idx, out_tile): (usize, &mut [f32])| -> Result<()> {
                let col_off = tile_idx * tile_cols;
                let tn = out_tile.len() / nh;
                verderfe_tile_inner(
                    col_off,
                    tn,
                    nlev,
                    deta_ratio,
                    delph,
                    delph_shared,
                    rdelpf,
                    rdelpf_shared,
                    pin,
                    pcorr,
                    config,
                    None,
                    Some(out_tile),
                )
            };
            if should_parallelize(work_items) && ncol > tile_cols {
                out32
                    .par_chunks_mut(tile_out_elems)
                    .enumerate()
                    .try_for_each(run)
            } else {
                out32
                    .chunks_mut(tile_out_elems)
                    .enumerate()
                    .try_for_each(run)
            }
        }
    }
}

/// Convenience `f64` wrapper for [`verderfe_batch`].
#[allow(clippy::too_many_arguments)]
pub fn verderfe_f64(
    deta_ratio: &[f64],
    delph: &[f64],
    rdelpf: &[f64],
    pin: &[f64],
    pcorr: Option<&[f64]>,
    ncol: usize,
    nlev: usize,
    config: &VfeConfig,
) -> Result<Vec<f64>> {
    let mut pout = vec![0.0_f64; ncol * (nlev + 1)];
    verderfe_batch(
        deta_ratio,
        VfeSlice::F64(delph),
        VfeSlice::F64(rdelpf),
        VfeSlice::F64(pin),
        pcorr.map(VfeSlice::F64),
        ncol,
        nlev,
        config,
        VfeSliceMut::F64(&mut pout),
    )?;
    Ok(pout)
}

const VERDERFE_LM_TILE_COLS: usize = 64;

struct VerderfeLmScratch {
    delph_shared: Vec<f64>,
    rdelpf_shared: Vec<f64>,
    delph_tile: Vec<f64>,
    rdelpf_tile: Vec<f64>,
    pin_tile: Vec<f64>,
    pout_tile: Vec<f64>,
    w: Vec<f64>,
    y: Vec<f64>,
}

impl VerderfeLmScratch {
    fn new(
        tile_cols: usize,
        nlev: usize,
        delph: VfeSlice<'_>,
        delph_shared_flag: bool,
        rdelpf: VfeSlice<'_>,
        rdelpf_shared_flag: bool,
    ) -> Self {
        let nh = nlev + 1;
        let delph_shared = if delph_shared_flag {
            let mut buf = vec![0.0_f64; nlev];
            match delph {
                VfeSlice::F64(s) => buf.copy_from_slice(&s[..nlev]),
                VfeSlice::F32(s) => {
                    for (d, &v) in buf.iter_mut().zip(&s[..nlev]) {
                        *d = v as f64;
                    }
                }
            }
            buf
        } else {
            Vec::new()
        };
        let rdelpf_shared = if rdelpf_shared_flag {
            let mut buf = vec![0.0_f64; nh];
            match rdelpf {
                VfeSlice::F64(s) => buf.copy_from_slice(&s[..nh]),
                VfeSlice::F32(s) => {
                    for (d, &v) in buf.iter_mut().zip(&s[..nh]) {
                        *d = v as f64;
                    }
                }
            }
            buf
        } else {
            Vec::new()
        };
        Self {
            delph_shared,
            rdelpf_shared,
            delph_tile: if delph_shared_flag {
                Vec::new()
            } else {
                vec![0.0_f64; tile_cols * nlev]
            },
            rdelpf_tile: if rdelpf_shared_flag {
                Vec::new()
            } else {
                vec![0.0_f64; tile_cols * nh]
            },
            pin_tile: vec![0.0_f64; tile_cols * nh],
            pout_tile: vec![0.0_f64; tile_cols * nh],
            w: vec![0.0_f64; nh],
            y: vec![0.0_f64; nh],
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn gather_level_major_tile(
    src: VfeSlice<'_>,
    name: &str,
    n_rows: usize,
    ncol: usize,
    col_off: usize,
    tn: usize,
    validate: bool,
    dst: &mut [f64],
) -> Result<()> {
    match src {
        VfeSlice::F64(s) => {
            for k in 0..n_rows {
                let row_start = k * ncol + col_off;
                let row = &s[row_start..row_start + tn];
                if validate {
                    validate_f64_chunk(row, row_start, name)?;
                }
                for lj in 0..tn {
                    dst[lj * n_rows + k] = row[lj];
                }
            }
        }
        VfeSlice::F32(s) => {
            for k in 0..n_rows {
                let row_start = k * ncol + col_off;
                let row = &s[row_start..row_start + tn];
                if validate {
                    validate_f32_chunk(row, row_start, name)?;
                }
                for lj in 0..tn {
                    dst[lj * n_rows + k] = row[lj] as f64;
                }
            }
        }
    }
    Ok(())
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn verderfe_level_major_tile_inner(
    col_off: usize,
    tn: usize,
    ncol: usize,
    nlev: usize,
    deta_ratio: &[f64],
    delph: VfeSlice<'_>,
    delph_shared: bool,
    rdelpf: VfeSlice<'_>,
    rdelpf_shared: bool,
    pin: VfeSlice<'_>,
    pcorr: Option<VfeSlice<'_>>,
    config: &VfeConfig,
    out_ptr: LmOutPtr,
    sc: &mut VerderfeLmScratch,
) -> Result<()> {
    let nh = nlev + 1;
    let validate = config.validate_inputs;

    if !delph_shared {
        gather_level_major_tile(
            delph,
            "delph",
            nlev,
            ncol,
            col_off,
            tn,
            validate,
            &mut sc.delph_tile,
        )?;
    }
    if !rdelpf_shared {
        gather_level_major_tile(
            rdelpf,
            "rdelpf",
            nh,
            ncol,
            col_off,
            tn,
            validate,
            &mut sc.rdelpf_tile,
        )?;
    }
    gather_level_major_tile(
        pin,
        "pin",
        nh,
        ncol,
        col_off,
        tn,
        validate,
        &mut sc.pin_tile,
    )?;

    for lj in 0..tn {
        let j = col_off + lj;
        if validate {
            if let Some(pc) = pcorr {
                let pcv = pc.get_f64(j);
                if !pcv.is_finite() {
                    return Err(FullposError::NumericalError(format!(
                        "pcorr must be finite at index {j}, got {pcv}"
                    )));
                }
            }
        }
        let eff_pcorr = if config.apply_pcorr {
            pcorr.map_or(config.default_pcorr, |pc| pc.get_f64(j))
        } else {
            1.0
        };
        let delph_col = if delph_shared {
            &sc.delph_shared[..nlev]
        } else {
            &sc.delph_tile[lj * nlev..(lj + 1) * nlev]
        };
        let rdelpf_col = if rdelpf_shared {
            &sc.rdelpf_shared[..nh]
        } else {
            &sc.rdelpf_tile[lj * nh..(lj + 1) * nh]
        };
        let pin_col = &sc.pin_tile[lj * nh..(lj + 1) * nh];
        let pout_col = &mut sc.pout_tile[lj * nh..(lj + 1) * nh];

        verderfe_col_workspace(
            deta_ratio, delph_col, rdelpf_col, pin_col, eff_pcorr, validate, pout_col, &mut sc.w,
            &mut sc.y,
        )?;
    }

    for k in 0..nh {
        let row_start = k * ncol + col_off;
        match out_ptr {
            LmOutPtr::F64(ptr) => {
                for lj in 0..tn {
                    let v = sc.pout_tile[lj * nh + k];
                    // SAFETY: `k < nh` and `col_off + lj < ncol`, so `row_start + lj < nh * ncol`
                    // is within the output slice, and `[col_off..col_off + tn)` is disjoint per task.
                    unsafe {
                        ptr.0.add(row_start + lj).write(v);
                    }
                }
            }
            LmOutPtr::F32(ptr) => {
                for lj in 0..tn {
                    let v = sc.pout_tile[lj * nh + k] as f32;
                    // SAFETY: `k < nh` and `col_off + lj < ncol`, so `row_start + lj < nh * ncol`
                    // is within the output slice, and `[col_off..col_off + tn)` is disjoint per task.
                    unsafe {
                        ptr.0.add(row_start + lj).write(v);
                    }
                }
            }
        }
    }

    Ok(())
}

/// Level-major OpenIFS CY50R1 `VERDERFE` operator across `(nlev + 1, ncol)` arrays
/// without caller-side transposes.
///
/// Shapes (row-major):
/// - `deta_ratio`: `[nlev]` (`f64`, non-zero)
/// - `delph`: `[nlev, ncol]` or shared `[nlev]`
/// - `rdelpf`: `[nlev + 1, ncol]` or shared `[nlev + 1]`
/// - `pin`: `[nlev + 1, ncol]`
/// - `pcorr`: optional `[ncol]`
/// - `pout`: `[nlev + 1, ncol]`
#[allow(clippy::too_many_arguments)]
pub fn verderfe_level_major_batch(
    deta_ratio: &[f64],
    delph: VfeSlice<'_>,
    rdelpf: VfeSlice<'_>,
    pin: VfeSlice<'_>,
    pcorr: Option<VfeSlice<'_>>,
    ncol: usize,
    nlev: usize,
    config: &VfeConfig,
    pout: VfeSliceMut<'_>,
) -> Result<()> {
    let (delph_shared, rdelpf_shared) = prepare_verderfe_inputs(
        deta_ratio,
        delph,
        rdelpf,
        pin,
        pcorr,
        ncol,
        nlev,
        config,
        pout.len(),
    )?;
    let nh = nlev + 1;

    let work_items = ncol * nh;
    let max_tile = effective_tile_cols(ncol).min(VERDERFE_LM_TILE_COLS);
    let tile_cols = adaptive_tile_cols(ncol, work_items, max_tile);
    let n_tiles = ncol.div_ceil(tile_cols);

    let out_ptr = match pout {
        VfeSliceMut::F64(out64) => LmOutPtr::F64(DisjointMutPtr(out64.as_mut_ptr())),
        VfeSliceMut::F32(out32) => LmOutPtr::F32(DisjointMutPtr(out32.as_mut_ptr())),
    };

    let make_scratch =
        || VerderfeLmScratch::new(tile_cols, nlev, delph, delph_shared, rdelpf, rdelpf_shared);

    if should_parallelize(work_items) && n_tiles > 1 {
        (0..n_tiles)
            .into_par_iter()
            .try_for_each_init(make_scratch, |sc, tile_idx| {
                let col_off = tile_idx * tile_cols;
                let tn = (ncol - col_off).min(tile_cols);
                verderfe_level_major_tile_inner(
                    col_off,
                    tn,
                    ncol,
                    nlev,
                    deta_ratio,
                    delph,
                    delph_shared,
                    rdelpf,
                    rdelpf_shared,
                    pin,
                    pcorr,
                    config,
                    out_ptr,
                    sc,
                )
            })
    } else {
        let mut sc = make_scratch();
        for tile_idx in 0..n_tiles {
            let col_off = tile_idx * tile_cols;
            let tn = (ncol - col_off).min(tile_cols);
            verderfe_level_major_tile_inner(
                col_off,
                tn,
                ncol,
                nlev,
                deta_ratio,
                delph,
                delph_shared,
                rdelpf,
                rdelpf_shared,
                pin,
                pcorr,
                config,
                out_ptr,
                &mut sc,
            )?;
        }
        Ok(())
    }
}

/// Convenience `f32` wrapper for [`verderfe_batch`] (executes single `f64` inner solver).
#[allow(clippy::too_many_arguments)]
pub fn verderfe_f32(
    deta_ratio: &[f64],
    delph: &[f32],
    rdelpf: &[f32],
    pin: &[f32],
    pcorr: Option<&[f32]>,
    ncol: usize,
    nlev: usize,
    config: &VfeConfig,
) -> Result<Vec<f32>> {
    let mut pout = vec![0.0_f32; ncol * (nlev + 1)];
    verderfe_batch(
        deta_ratio,
        VfeSlice::F32(delph),
        VfeSlice::F32(rdelpf),
        VfeSlice::F32(pin),
        pcorr.map(VfeSlice::F32),
        ncol,
        nlev,
        config,
        VfeSliceMut::F32(&mut pout),
    )?;
    Ok(pout)
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn verints_tile_inner(
    col_off: usize,
    tn: usize,
    klevin: usize,
    weights: &[f64],
    pin: VfeSlice<'_>,
    validate: bool,
    mut out_f64: Option<&mut [f64]>,
    mut out_f32: Option<&mut [f32]>,
) -> Result<()> {
    match pin {
        VfeSlice::F64(pin64) => {
            for lj in 0..tn {
                let start = (col_off + lj) * klevin;
                let col_slice = &pin64[start..start + klevin];
                if validate {
                    validate_f64_chunk(col_slice, start, "pin")?;
                }
                let val = verints_col_f64(weights, col_slice);
                if let Some(ref mut d) = out_f64 {
                    d[lj] = val;
                } else if let Some(ref mut d) = out_f32 {
                    d[lj] = val as f32;
                }
            }
        }
        VfeSlice::F32(pin32) => {
            for lj in 0..tn {
                let start = (col_off + lj) * klevin;
                let col_slice = &pin32[start..start + klevin];
                if validate {
                    validate_f32_chunk(col_slice, start, "pin")?;
                }
                let mut sum = 0.0_f64;
                for (&p, &w) in col_slice.iter().zip(weights.iter()) {
                    sum += (p as f64) * w;
                }
                if let Some(ref mut d) = out_f64 {
                    d[lj] = sum;
                } else if let Some(ref mut d) = out_f32 {
                    d[lj] = sum as f32;
                }
            }
        }
    }
    Ok(())
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn verints_level_major_tile_inner(
    col_off: usize,
    tn: usize,
    klevin: usize,
    ncol: usize,
    weights: &[f64],
    pin: VfeSlice<'_>,
    validate: bool,
    out_f64: Option<&mut [f64]>,
    out_f32: Option<&mut [f32]>,
) -> Result<()> {
    let mut acc = [0.0_f64; STREAM_TILE_COLS];
    let acc_slice = &mut acc[..tn];

    match pin {
        VfeSlice::F64(pin64) => {
            for (k, &wk) in weights.iter().enumerate().take(klevin) {
                let row_start = k * ncol + col_off;
                let row = &pin64[row_start..row_start + tn];
                if validate {
                    validate_f64_chunk(row, row_start, "pin")?;
                }
                for (a, &p) in acc_slice.iter_mut().zip(row.iter()) {
                    *a += p * wk;
                }
            }
        }
        VfeSlice::F32(pin32) => {
            for (k, &wk) in weights.iter().enumerate().take(klevin) {
                let row_start = k * ncol + col_off;
                let row = &pin32[row_start..row_start + tn];
                if validate {
                    validate_f32_chunk(row, row_start, "pin")?;
                }
                for (a, &p) in acc_slice.iter_mut().zip(row.iter()) {
                    *a += (p as f64) * wk;
                }
            }
        }
    }

    if let Some(d) = out_f64 {
        d[..tn].copy_from_slice(acc_slice);
    } else if let Some(d) = out_f32 {
        for (dst, &val) in d[..tn].iter_mut().zip(acc_slice.iter()) {
            *dst = val as f32;
        }
    }
    Ok(())
}

fn prepare_verints_weights<'a>(
    pinte: &'a [f64],
    klevout: usize,
    klevin: usize,
    pin: VfeSlice<'_>,
    ncol: usize,
    config: &VfeConfig,
    pouts_len: usize,
) -> Result<&'a [f64]> {
    config.validate()?;
    if ncol == 0 {
        return Err(FullposError::InvalidArgument(
            "verints requires ncol >= 1".to_string(),
        ));
    }
    if klevout == 0 || klevin == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "verints requires klevout >= 1 and klevin >= 1, got ({klevout}, {klevin})"
        )));
    }
    validate_f64_slice(pinte, klevout * klevin, "pinte", config.validate_inputs)?;
    let row = config.pinte_row.unwrap_or(klevout - 1);
    if row >= klevout {
        return Err(FullposError::InvalidArgument(format!(
            "VfeConfig.pinte_row ({row}) out of bounds for klevout={klevout}"
        )));
    }
    let weights = &pinte[row * klevin..(row + 1) * klevin];

    validate_vfe_slice(pin, ncol * klevin, "pin", false)?;
    if pouts_len != ncol {
        return Err(FullposError::dim_mismatch(
            format!("pouts length {ncol}"),
            pouts_len.to_string(),
        ));
    }
    Ok(weights)
}

fn run_verints_tiles<F>(
    pouts: VfeSliceMut<'_>,
    ncol: usize,
    klevin: usize,
    tile_fn: F,
) -> Result<()>
where
    F: Fn(usize, usize, Option<&mut [f64]>, Option<&mut [f32]>) -> Result<()> + Sync,
{
    let work_items = ncol * klevin;
    let tile_cols = adaptive_tile_cols(ncol, work_items, effective_tile_cols(ncol));
    let par = should_parallelize(work_items) && ncol > tile_cols;
    match pouts {
        VfeSliceMut::F64(out64) => {
            let run = |(ti, out_tile): (usize, &mut [f64])| {
                tile_fn(ti * tile_cols, out_tile.len(), Some(out_tile), None)
            };
            if par {
                out64
                    .par_chunks_mut(tile_cols)
                    .enumerate()
                    .try_for_each(run)
            } else {
                out64.chunks_mut(tile_cols).enumerate().try_for_each(run)
            }
        }
        VfeSliceMut::F32(out32) => {
            let run = |(ti, out_tile): (usize, &mut [f32])| {
                tile_fn(ti * tile_cols, out_tile.len(), None, Some(out_tile))
            };
            if par {
                out32
                    .par_chunks_mut(tile_cols)
                    .enumerate()
                    .try_for_each(run)
            } else {
                out32.chunks_mut(tile_cols).enumerate().try_for_each(run)
            }
        }
    }
}

/// Batch OpenIFS CY50R1 `VERINTS` full vertical integral with single non-generic `f64` inner dot product.
///
/// Shapes (row-major):
/// - `pinte`: `[klevout, klevin]` (`f64`)
/// - `pin`: `[ncol, klevin]` (`f32` or `f64`)
/// - `pouts`: `[ncol]` (`f32` or `f64`)
pub fn verints_batch(
    pinte: &[f64],
    klevout: usize,
    klevin: usize,
    pin: VfeSlice<'_>,
    ncol: usize,
    config: &VfeConfig,
    pouts: VfeSliceMut<'_>,
) -> Result<()> {
    let weights = prepare_verints_weights(pinte, klevout, klevin, pin, ncol, config, pouts.len())?;
    let validate = config.validate_inputs;
    run_verints_tiles(pouts, ncol, klevin, |col_off, tn, out_f64, out_f32| {
        verints_tile_inner(
            col_off, tn, klevin, weights, pin, validate, out_f64, out_f32,
        )
    })
}

/// Level-major OpenIFS CY50R1 `VERINTS` full vertical integral across `(klevin, ncol)` arrays
/// without caller-side transposes.
///
/// Shapes (row-major):
/// - `pinte`: `[klevout, klevin]` (`f64`)
/// - `pin`: `[klevin, ncol]` (`f32` or `f64`)
/// - `pouts`: `[ncol]` (`f32` or `f64`)
pub fn verints_level_major_batch(
    pinte: &[f64],
    klevout: usize,
    klevin: usize,
    pin: VfeSlice<'_>,
    ncol: usize,
    config: &VfeConfig,
    pouts: VfeSliceMut<'_>,
) -> Result<()> {
    let weights = prepare_verints_weights(pinte, klevout, klevin, pin, ncol, config, pouts.len())?;
    let validate = config.validate_inputs;
    run_verints_tiles(pouts, ncol, klevin, |col_off, tn, out_f64, out_f32| {
        verints_level_major_tile_inner(
            col_off, tn, klevin, ncol, weights, pin, validate, out_f64, out_f32,
        )
    })
}

/// Convenience `f64` wrapper for [`verints_batch`].
pub fn verints_f64(
    pinte: &[f64],
    klevout: usize,
    klevin: usize,
    pin: &[f64],
    ncol: usize,
    config: &VfeConfig,
) -> Result<Vec<f64>> {
    let mut pouts = vec![0.0_f64; ncol];
    verints_batch(
        pinte,
        klevout,
        klevin,
        VfeSlice::F64(pin),
        ncol,
        config,
        VfeSliceMut::F64(&mut pouts),
    )?;
    Ok(pouts)
}

/// Convenience `f32` wrapper for [`verints_batch`] (executes single `f64` inner dot product).
pub fn verints_f32(
    pinte: &[f64],
    klevout: usize,
    klevin: usize,
    pin: &[f32],
    ncol: usize,
    config: &VfeConfig,
) -> Result<Vec<f32>> {
    let mut pouts = vec![0.0_f32; ncol];
    verints_batch(
        pinte,
        klevout,
        klevin,
        VfeSlice::F32(pin),
        ncol,
        config,
        VfeSliceMut::F32(&mut pouts),
    )?;
    Ok(pouts)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn forward_p1_mass_matrix_mul(
        deta_ratio: &[f64],
        delph: &[f64],
        rdelpf: &[f64],
        x: &[f64],
        pcorr: f64,
    ) -> Vec<f64> {
        let nlev = deta_ratio.len();
        let nh = nlev + 1;
        let delta: Vec<f64> = delph
            .iter()
            .zip(deta_ratio.iter())
            .map(|(dp, dr)| dp / dr)
            .collect();
        let mut rhs = vec![0.0; nh];
        rhs[0] = rdelpf[0] * (delta[0] / 3.0 * x[0] + delta[0] / 6.0 * x[1]);
        for j in 1..nlev {
            rhs[j] = rdelpf[j]
                * (delta[j - 1] / 6.0 * x[j - 1]
                    + (delta[j - 1] + delta[j]) / 3.0 * x[j]
                    + delta[j] / 6.0 * x[j + 1]);
        }
        rhs[nlev] = rdelpf[nlev]
            * ((pcorr * delta[nlev - 1]) / 6.0 * x[nlev - 1] + delta[nlev - 1] / 3.0 * x[nlev]);
        rhs
    }

    #[test]
    fn test_verderfe_inverts_mass_matrix_exactly() {
        let deta_ratio = [1.0, 1.25, 0.85, 1.1];
        let delph = [2500.0, 5000.0, 12000.0, 20000.0];
        let rdelpf = [
            1.0 / 1250.0,
            1.0 / 3750.0,
            1.0 / 8500.0,
            1.0 / 16000.0,
            1.0 / 10000.0,
        ];
        let x_true = [1.2, -0.4, 2.75, 0.3, -1.1];
        let rhs = forward_p1_mass_matrix_mul(&deta_ratio, &delph, &rdelpf, &x_true, 1.0);

        let out = verderfe_f64(
            &deta_ratio,
            &delph,
            &rdelpf,
            &rhs,
            None,
            1,
            deta_ratio.len(),
            &VfeConfig::default(),
        )
        .unwrap();

        for (got, exp) in out.iter().zip(x_true.iter()) {
            assert!((got - exp).abs() < 1e-13, "got={got}, exp={exp}");
        }
    }

    #[test]
    fn test_verderfe_pcorr_and_multi_column_f32_parity() {
        let nlev = 5;
        let ncol = 130;
        let deta_ratio: Vec<f64> = (0..nlev).map(|k| 0.9 + 0.05 * k as f64).collect();
        let mut delph = Vec::with_capacity(ncol * nlev);
        let mut rdelpf = Vec::with_capacity(ncol * (nlev + 1));
        let mut pin = Vec::with_capacity(ncol * (nlev + 1));
        let mut pcorr = Vec::with_capacity(ncol);
        let mut expected = Vec::with_capacity(ncol * (nlev + 1));

        for c in 0..ncol {
            let scale = 1.0 + 0.01 * (c as f64);
            let dp: Vec<f64> = (0..nlev).map(|k| 1000.0 * (k + 1) as f64 * scale).collect();
            let rd: Vec<f64> = (0..=nlev)
                .map(|k| 1.0 / (500.0 * (k + 1) as f64 * scale))
                .collect();
            let x: Vec<f64> = (0..=nlev)
                .map(|k| ((k as f64) * 0.37 - 0.5) * (1.0 + 0.02 * (c % 7) as f64))
                .collect();
            let pc = 0.85 + 0.002 * (c as f64);
            let rhs = forward_p1_mass_matrix_mul(&deta_ratio, &dp, &rd, &x, pc);
            delph.extend_from_slice(&dp);
            rdelpf.extend_from_slice(&rd);
            pin.extend_from_slice(&rhs);
            pcorr.push(pc);
            expected.extend_from_slice(&x);
        }

        let cfg = VfeConfig::default();
        let out64 = verderfe_f64(
            &deta_ratio,
            &delph,
            &rdelpf,
            &pin,
            Some(&pcorr),
            ncol,
            nlev,
            &cfg,
        )
        .unwrap();
        for (g, e) in out64.iter().zip(expected.iter()) {
            assert!((g - e).abs() < 1e-12, "f64 mismatch: got={g}, exp={e}");
        }

        let delph32: Vec<f32> = delph.iter().map(|&v| v as f32).collect();
        let rdelpf32: Vec<f32> = rdelpf.iter().map(|&v| v as f32).collect();
        let pin32: Vec<f32> = pin.iter().map(|&v| v as f32).collect();
        let pcorr32: Vec<f32> = pcorr.iter().map(|&v| v as f32).collect();
        let out32 = verderfe_f32(
            &deta_ratio,
            &delph32,
            &rdelpf32,
            &pin32,
            Some(&pcorr32),
            ncol,
            nlev,
            &cfg,
        )
        .unwrap();
        for (g, e) in out32.iter().zip(expected.iter()) {
            assert!(
                ((*g as f64) - e).abs() < 1e-5,
                "f32 mismatch: got={g}, exp={e}"
            );
        }

        // apply_pcorr = false ignores pcorr and matches pcorr = 1.0
        let cfg_nopcorr = VfeConfig {
            apply_pcorr: false,
            ..VfeConfig::default()
        };
        let out_nopcorr = verderfe_f64(
            &deta_ratio,
            &delph,
            &rdelpf,
            &pin,
            Some(&pcorr),
            ncol,
            nlev,
            &cfg_nopcorr,
        )
        .unwrap();
        let out_unit =
            verderfe_f64(&deta_ratio, &delph, &rdelpf, &pin, None, ncol, nlev, &cfg).unwrap();
        assert_eq!(out_nopcorr, out_unit);
    }

    #[test]
    fn test_verderfe_shared_profile_broadcast() {
        let deta_ratio = [1.0, 1.0, 1.0];
        let delph = [1000.0, 2000.0, 3000.0];
        let rdelpf = [1.0 / 500.0, 1.0 / 1500.0, 1.0 / 2500.0, 1.0 / 1500.0];
        let pin = [1.0, 2.0, 3.0, 4.0, 0.5, 1.5, 2.5, 3.5];

        let mut out_shared = vec![0.0_f64; 8];
        verderfe_batch(
            &deta_ratio,
            VfeSlice::F64(&delph),
            VfeSlice::F64(&rdelpf),
            VfeSlice::F64(&pin),
            None,
            2,
            3,
            &VfeConfig::default(),
            VfeSliceMut::F64(&mut out_shared),
        )
        .unwrap();

        let delph_rep = [1000.0, 2000.0, 3000.0, 1000.0, 2000.0, 3000.0];
        let rdelpf_rep = [
            1.0 / 500.0,
            1.0 / 1500.0,
            1.0 / 2500.0,
            1.0 / 1500.0,
            1.0 / 500.0,
            1.0 / 1500.0,
            1.0 / 2500.0,
            1.0 / 1500.0,
        ];
        let out_rep = verderfe_f64(
            &deta_ratio,
            &delph_rep,
            &rdelpf_rep,
            &pin,
            None,
            2,
            3,
            &VfeConfig::default(),
        )
        .unwrap();
        assert_eq!(out_shared, out_rep);
    }

    #[test]
    fn test_verints_terminal_row_and_custom_row_f32_f64() {
        let klevout = 3;
        let klevin = 4;
        let pinte = [
            0.1, 0.2, 0.0, 0.0, // row 0
            0.1, 0.3, 0.2, 0.0, // row 1
            0.1, 0.3, 0.4, 0.2, // row 2 (terminal full integral)
        ];
        let ncol = 3;
        let pin64 = [
            1.0, 2.0, 3.0, 4.0, // col 0 -> 0.1+0.6+1.2+0.8 = 2.7
            2.0, 0.0, 1.0, 5.0, // col 1 -> 0.2+0.0+0.4+1.0 = 1.6
            -1.0, 4.0, 2.0, 0.5, // col 2 -> -0.1+1.2+0.8+0.1 = 2.0
        ];
        let out64 =
            verints_f64(&pinte, klevout, klevin, &pin64, ncol, &VfeConfig::default()).unwrap();
        assert!((out64[0] - 2.7).abs() < 1e-14);
        assert!((out64[1] - 1.6).abs() < 1e-14);
        assert!((out64[2] - 2.0).abs() < 1e-14);

        let pin32: Vec<f32> = pin64.iter().map(|&v| v as f32).collect();
        let out32 =
            verints_f32(&pinte, klevout, klevin, &pin32, ncol, &VfeConfig::default()).unwrap();
        for (g, e) in out32.iter().zip(out64.iter()) {
            assert!(((*g as f64) - e).abs() < 1e-6);
        }

        let cfg_row1 = VfeConfig {
            pinte_row: Some(1),
            ..VfeConfig::default()
        };
        let out_row1 = verints_f64(&pinte, klevout, klevin, &pin64, ncol, &cfg_row1).unwrap();
        // row 1 weights: [0.1, 0.3, 0.2, 0.0] -> col 0: 0.1+0.6+0.6 = 1.3
        assert!((out_row1[0] - 1.3).abs() < 1e-14);
    }

    #[test]
    fn test_vfe_validation_errors() {
        assert!(VfeConfig {
            default_pcorr: f64::NAN,
            ..VfeConfig::default()
        }
        .validate()
        .is_err());

        assert!(verderfe_f64(
            &[0.0, 1.0],
            &[100.0, 100.0],
            &[1.0, 1.0, 1.0],
            &[1.0, 2.0, 3.0],
            None,
            1,
            2,
            &VfeConfig::default(),
        )
        .is_err());

        assert!(verints_f64(
            &[0.5, 0.5],
            1,
            2,
            &[1.0, f64::NAN],
            1,
            &VfeConfig::default(),
        )
        .is_err());

        assert!(verints_f64(
            &[0.5, 0.5],
            1,
            2,
            &[1.0, 2.0],
            1,
            &VfeConfig {
                pinte_row: Some(1),
                ..VfeConfig::default()
            },
        )
        .is_err());
    }

    #[test]
    fn test_verderfe_level_major_bit_exact_parity() {
        let nlev = 12;
        let nh = nlev + 1;
        let deta_ratio: Vec<f64> = (0..nlev).map(|k| 0.8 + 0.05 * (k as f64)).collect();
        let cfg = VfeConfig::default();

        for &ncol in &[1_usize, 64, 130, 512] {
            let mut delph_cm = Vec::with_capacity(ncol * nlev);
            let mut rdelpf_cm = Vec::with_capacity(ncol * nh);
            let mut pin_cm = Vec::with_capacity(ncol * nh);
            let mut pcorr = Vec::with_capacity(ncol);
            for c in 0..ncol {
                let scale = 1.0 + 0.003 * (c as f64);
                for k in 0..nlev {
                    delph_cm.push(800.0 * ((k + 1) as f64) * scale);
                }
                for k in 0..nh {
                    rdelpf_cm.push(1.0 / (400.0 * ((k + 1) as f64) * scale));
                    pin_cm.push(((k as f64) * 0.29 - 0.7) * (1.0 + 0.01 * ((c % 11) as f64)));
                }
                pcorr.push(0.9 + 0.001 * ((c % 25) as f64));
            }

            let mut delph_lm = vec![0.0_f64; nlev * ncol];
            let mut rdelpf_lm = vec![0.0_f64; nh * ncol];
            let mut pin_lm = vec![0.0_f64; nh * ncol];
            for c in 0..ncol {
                for k in 0..nlev {
                    delph_lm[k * ncol + c] = delph_cm[c * nlev + k];
                }
                for k in 0..nh {
                    rdelpf_lm[k * ncol + c] = rdelpf_cm[c * nh + k];
                    pin_lm[k * ncol + c] = pin_cm[c * nh + k];
                }
            }

            let out_cm = verderfe_f64(
                &deta_ratio,
                &delph_cm,
                &rdelpf_cm,
                &pin_cm,
                Some(&pcorr),
                ncol,
                nlev,
                &cfg,
            )
            .unwrap();
            let mut out_lm = vec![0.0_f64; nh * ncol];
            verderfe_level_major_batch(
                &deta_ratio,
                VfeSlice::F64(&delph_lm),
                VfeSlice::F64(&rdelpf_lm),
                VfeSlice::F64(&pin_lm),
                Some(VfeSlice::F64(&pcorr)),
                ncol,
                nlev,
                &cfg,
                VfeSliceMut::F64(&mut out_lm),
            )
            .unwrap();
            for c in 0..ncol {
                for k in 0..nh {
                    assert_eq!(
                        out_lm[k * ncol + c].to_bits(),
                        out_cm[c * nh + k].to_bits(),
                        "f64 bit mismatch at ncol={ncol}, col={c}, lev={k}"
                    );
                }
            }

            // Shared 1D delph/rdelpf + f32 parity
            let delph_1d: Vec<f32> = delph_cm[..nlev].iter().map(|&v| v as f32).collect();
            let rdelpf_1d: Vec<f32> = rdelpf_cm[..nh].iter().map(|&v| v as f32).collect();
            let pin32_cm: Vec<f32> = pin_cm.iter().map(|&v| v as f32).collect();
            let pin32_lm: Vec<f32> = pin_lm.iter().map(|&v| v as f32).collect();
            let out32_cm = verderfe_f32(
                &deta_ratio,
                &delph_1d,
                &rdelpf_1d,
                &pin32_cm,
                None,
                ncol,
                nlev,
                &cfg,
            )
            .unwrap();
            let mut out32_lm = vec![0.0_f32; nh * ncol];
            verderfe_level_major_batch(
                &deta_ratio,
                VfeSlice::F32(&delph_1d),
                VfeSlice::F32(&rdelpf_1d),
                VfeSlice::F32(&pin32_lm),
                None,
                ncol,
                nlev,
                &cfg,
                VfeSliceMut::F32(&mut out32_lm),
            )
            .unwrap();
            for c in 0..ncol {
                for k in 0..nh {
                    assert_eq!(
                        out32_lm[k * ncol + c].to_bits(),
                        out32_cm[c * nh + k].to_bits(),
                        "f32 shared bit mismatch at ncol={ncol}, col={c}, lev={k}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_verints_level_major_bit_exact_parity() {
        let klevout = 4;
        let klevin = 16;
        let pinte: Vec<f64> = (0..klevout * klevin)
            .map(|i| 0.02 * ((i % 7) as f64 + 1.0))
            .collect();
        let cfg = VfeConfig::default();

        for &ncol in &[1_usize, 64, 130, 512] {
            let mut pin_cm = Vec::with_capacity(ncol * klevin);
            for c in 0..ncol {
                for k in 0..klevin {
                    pin_cm.push(((k as f64) * 0.17 - 1.1) * (1.0 + 0.005 * ((c % 13) as f64)));
                }
            }
            let mut pin_lm = vec![0.0_f64; klevin * ncol];
            for c in 0..ncol {
                for k in 0..klevin {
                    pin_lm[k * ncol + c] = pin_cm[c * klevin + k];
                }
            }

            let out_cm = verints_f64(&pinte, klevout, klevin, &pin_cm, ncol, &cfg).unwrap();
            let mut out_lm = vec![0.0_f64; ncol];
            verints_level_major_batch(
                &pinte,
                klevout,
                klevin,
                VfeSlice::F64(&pin_lm),
                ncol,
                &cfg,
                VfeSliceMut::F64(&mut out_lm),
            )
            .unwrap();
            for c in 0..ncol {
                assert_eq!(
                    out_lm[c].to_bits(),
                    out_cm[c].to_bits(),
                    "f64 verints bit mismatch at ncol={ncol}, col={c}"
                );
            }

            let pin32_cm: Vec<f32> = pin_cm.iter().map(|&v| v as f32).collect();
            let pin32_lm: Vec<f32> = pin_lm.iter().map(|&v| v as f32).collect();
            let out32_cm = verints_f32(&pinte, klevout, klevin, &pin32_cm, ncol, &cfg).unwrap();
            let mut out32_lm = vec![0.0_f32; ncol];
            verints_level_major_batch(
                &pinte,
                klevout,
                klevin,
                VfeSlice::F32(&pin32_lm),
                ncol,
                &cfg,
                VfeSliceMut::F32(&mut out32_lm),
            )
            .unwrap();
            for c in 0..ncol {
                assert_eq!(
                    out32_lm[c].to_bits(),
                    out32_cm[c].to_bits(),
                    "f32 verints bit mismatch at ncol={ncol}, col={c}"
                );
            }
        }
    }

    #[test]
    fn test_vfe_level_major_and_parallel_validation_errors() {
        let deta = [1.0, 1.0];
        let delph = [100.0, 100.0, 100.0, 100.0];
        let rdelpf = [1.0; 6];
        let mut pin = [1.0; 6];
        pin[4] = f64::NAN;
        let mut out = [0.0; 6];
        assert!(matches!(
            verderfe_level_major_batch(
                &deta,
                VfeSlice::F64(&delph),
                VfeSlice::F64(&rdelpf),
                VfeSlice::F64(&pin),
                None,
                2,
                2,
                &VfeConfig::default(),
                VfeSliceMut::F64(&mut out),
            ),
            Err(FullposError::NumericalError(_))
        ));

        let mut pcorr_bad = [1.0, f64::NAN];
        assert!(matches!(
            verderfe_level_major_batch(
                &deta,
                VfeSlice::F64(&delph),
                VfeSlice::F64(&rdelpf),
                VfeSlice::F64(&[1.0; 6]),
                Some(VfeSlice::F64(&pcorr_bad)),
                2,
                2,
                &VfeConfig::default(),
                VfeSliceMut::F64(&mut out),
            ),
            Err(FullposError::NumericalError(_))
        ));
        pcorr_bad[1] = 1.0;

        // Singular pivot in level-major
        let rdelpf_zero = [0.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        assert!(matches!(
            verderfe_level_major_batch(
                &deta,
                VfeSlice::F64(&delph),
                VfeSlice::F64(&rdelpf_zero),
                VfeSlice::F64(&[1.0; 6]),
                Some(VfeSlice::F64(&pcorr_bad)),
                2,
                2,
                &VfeConfig::default(),
                VfeSliceMut::F64(&mut out),
            ),
            Err(FullposError::NumericalError(_))
        ));

        // Large parallel validation path (>= PAR_WORK_THRESHOLD)
        let n_big = fullpos_core::PAR_WORK_THRESHOLD + 128;
        let mut big_pin = vec![1.0_f64; n_big];
        big_pin[n_big - 7] = f64::INFINITY;
        assert!(matches!(
            verints_level_major_batch(
                &[0.5, 0.5],
                1,
                2,
                VfeSlice::F64(&big_pin),
                n_big / 2,
                &VfeConfig::default(),
                VfeSliceMut::F64(&mut vec![0.0_f64; n_big / 2]),
            ),
            Err(FullposError::NumericalError(_))
        ));
    }

    #[test]
    fn test_vfe_small_ncol_large_nlev_parallel_threshold_no_panic() {
        let ncol = 16;
        let nlev = 1024;
        let nh = nlev + 1;
        let max_tile = effective_tile_cols(ncol);
        let tile = adaptive_tile_cols(ncol, ncol * nh, max_tile);
        assert!((1..=max_tile).contains(&tile));

        let deta_ratio = vec![1.0_f64; nlev];
        let delph = vec![1000.0_f64; nlev];
        let rdelpf = vec![1.0_f64 / 500.0; nh];
        let pin = vec![1.5_f64; ncol * nh];
        let cfg = VfeConfig::default();

        let out_cm =
            verderfe_f64(&deta_ratio, &delph, &rdelpf, &pin, None, ncol, nlev, &cfg).unwrap();
        let mut out_lm = vec![0.0_f64; nh * ncol];
        verderfe_level_major_batch(
            &deta_ratio,
            VfeSlice::F64(&delph),
            VfeSlice::F64(&rdelpf),
            VfeSlice::F64(&pin),
            None,
            ncol,
            nlev,
            &cfg,
            VfeSliceMut::F64(&mut out_lm),
        )
        .unwrap();
        for c in 0..ncol {
            for k in 0..nh {
                assert_eq!(out_lm[k * ncol + c].to_bits(), out_cm[c * nh + k].to_bits());
            }
        }
    }
}
