//! Shared cross-chunk vertical streaming state primitives (`fullpos-vertical`).
//!
//! Provides lightweight, composable `O(ncol)` boundary state structs shared across
//! all `Streaming*Accumulator` implementations:
//! - [`StreamingMemoryEstimate`]: pre-flight `(state_bytes, per_chunk_input_bytes,
//!   tile_scratch_bytes, peak_bytes)` footprint fed into `#65` dynamic planners.
//! - [`HydrostaticStreamState`]: bottom-up interface geopotential (`phi_half`) and
//!   [`ThermodynamicConstants`] state across contiguous slices `[k_start, k_stop)`,
//!   with a scalar fast path for pure-pressure top layers (`bk[k] == bk[k + 1] == 0`).
//! - [`ChunkSeamState`]: minimal `1..=4` level cross-chunk boundary seam buffer and
//!   optional per-column early-exit mask (`done`).
//! - [`StreamingAccumulator`] / [`MergeableAccumulator`]: shared lifecycle traits.

use fullpos_core::constants::RHYDR0;
use fullpos_core::{FullposError, FullposFloat, Result};
use rayon::prelude::*;

use crate::constants::{
    use_default_thermo, DefaultThermo, ThermoConstSource, ThermodynamicConstants,
};
use crate::fast_math::fast_ln_f64;
use crate::pp_chain::should_parallelize;

/// Maximum columns per Rayon tile (cache-resident, strictly `<= 4096`).
pub const STREAM_TILE_COLS: usize = 256;

/// Direction of vertical chunk ingestion across `[k_start, k_stop)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamDirection {
    /// Model top (`k = 0`) toward surface / bottom (`k = nlev`).
    TopDown,
    /// Surface / bottom (`k = nlev`) toward model top (`k = 0`).
    BottomUp,
}

/// Pre-flight memory footprint breakdown for a streaming vertical accumulator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamingMemoryEstimate {
    /// Persistent `O(ncol)` accumulator state bytes.
    pub state_bytes: u64,
    /// Input chunk bytes per single vertical level across active input arrays.
    pub per_level_input_bytes: u64,
    /// Input bytes for `chunk_levels` vertical levels (`per_level_input_bytes * chunk_levels`).
    pub per_chunk_input_bytes: u64,
    /// Transient per-thread / Rayon-pool tile scratch bytes (`< 1 MiB / thread`).
    pub tile_scratch_bytes: u64,
    /// Conservative total working-set peak bytes (`state_bytes + per_chunk_input_bytes + tile_scratch_bytes`).
    pub peak_bytes: u64,
    /// Total number of horizontal columns (`ncol`).
    pub ncol: usize,
    /// Total number of vertical levels (`nlev`).
    pub nlev: usize,
    /// Vertical chunk size used for `per_chunk_input_bytes` and `peak_bytes`.
    pub chunk_levels: usize,
}

impl StreamingMemoryEstimate {
    /// Construct a validated [`StreamingMemoryEstimate`] (`chunk_levels >= 1`).
    pub fn new(
        ncol: usize,
        nlev: usize,
        chunk_levels: usize,
        state_bytes: u64,
        per_level_input_bytes: u64,
        tile_scratch_bytes: u64,
    ) -> Result<Self> {
        if nlev == 0 {
            return Err(FullposError::InvalidArgument(
                "nlev must be positive for StreamingMemoryEstimate".to_string(),
            ));
        }
        if chunk_levels == 0 {
            return Err(FullposError::InvalidArgument(
                "chunk_levels must be >= 1 for StreamingMemoryEstimate".to_string(),
            ));
        }
        let per_chunk_input_bytes = per_level_input_bytes.saturating_mul(chunk_levels as u64);
        let peak_bytes = state_bytes
            .saturating_add(per_chunk_input_bytes)
            .saturating_add(tile_scratch_bytes);
        Ok(Self {
            state_bytes,
            per_level_input_bytes,
            per_chunk_input_bytes,
            tile_scratch_bytes,
            peak_bytes,
            ncol,
            nlev,
            chunk_levels,
        })
    }

    /// Return `(state_bytes, per_chunk_input_bytes, tile_scratch_bytes, peak_bytes)`.
    #[inline]
    pub const fn as_tuple(&self) -> (u64, u64, u64, u64) {
        (
            self.state_bytes,
            self.per_chunk_input_bytes,
            self.tile_scratch_bytes,
            self.peak_bytes,
        )
    }

    /// Return `(state_bytes, per_level_input_bytes, tile_scratch_bytes, peak_bytes)`.
    #[inline]
    pub const fn as_per_level_tuple(&self) -> (u64, u64, u64, u64) {
        (
            self.state_bytes,
            self.per_level_input_bytes,
            self.tile_scratch_bytes,
            self.peak_bytes,
        )
    }
}

/// Shared lifecycle protocol for all crate-wide cross-chunk vertical streaming accumulators.
pub trait StreamingAccumulator {
    /// Output emitted by [`Self::finalize`].
    type Output;

    /// Estimate `(state_bytes, per_chunk_input_bytes, tile_scratch_bytes, peak_bytes)` before
    /// allocating large buffers.
    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate>;

    /// Zero internal accumulator state in-place so buffers can be reused across timesteps.
    fn reset(&mut self);

    /// Finalize accumulated state into final outputs without retaining input chunks.
    fn finalize(&self) -> Result<Self::Output>;

    /// Finalize accumulated state, optionally consuming internal buffers (`consume = true`)
    /// for zero-copy ownership transfer.
    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        let _ = consume;
        self.finalize()
    }
}

/// Shared post-consume lifecycle guard across all `Streaming*Accumulator` structs.
#[inline]
pub(crate) fn ensure_not_consumed(consumed: bool) -> Result<()> {
    if consumed {
        Err(FullposError::NumericalError(
            "accumulator buffers were consumed; call reset() before reuse".to_string(),
        ))
    } else {
        Ok(())
    }
}

/// Take ownership of `buf` via `std::mem::take` (`O(1)`, zero alloc, zero copy) when
/// `consume == true`, or clone it when `consume == false`.
#[inline]
pub(crate) fn take_or_clone_vec<T: Clone>(buf: &mut Vec<T>, consume: bool) -> Vec<T> {
    if consume {
        std::mem::take(buf)
    } else {
        buf.clone()
    }
}

/// Reset `buf` to `len` elements of `val` in-place when length matches, or reallocate
/// after a consuming `finalize(consume=True)`.
#[inline]
pub(crate) fn reset_vec_with<T: Clone>(buf: &mut Vec<T>, len: usize, val: T) {
    if buf.len() == len {
        buf.fill(val);
    } else {
        *buf = vec![val; len];
    }
}

/// Associative state merge across disjoint spatial or vertical shards (`#65` worker pools).
pub trait MergeableAccumulator: StreamingAccumulator {
    /// Combine `other`'s accumulated state into `self`.
    fn merge(&mut self, other: &Self) -> Result<()>;
}

/// Compute `(lnpr, alph)` for a single hydrostatic layer `(p_top < p_bot)`.
#[inline(always)]
pub(crate) fn eval_gphpre_layer_fast(
    p_top: f64,
    p_bot: f64,
    is_top_layer: bool,
    has_zero_top: bool,
    top_pressure: f64,
) -> (f64, f64) {
    if is_top_layer && has_zero_top && p_top <= top_pressure {
        let lnpr = fast_ln_f64(p_bot / top_pressure);
        (lnpr, RHYDR0)
    } else {
        let dp = p_bot - p_top;
        let lnpr = fast_ln_f64(p_bot / p_top);
        let alph = 1.0 - (p_top / dp) * lnpr;
        (lnpr, alph)
    }
}

/// Cross-chunk bottom-up hydrostatic geopotential (`GPHPRE` + `GPGEO`) state.
///
/// Carries the `O(ncol)` interface geopotential `phi_half`, surface pressure `ps`,
/// surface geopotential `phis`, hybrid `(ak, bk)` tables, and [`ThermodynamicConstants`]
/// across contiguous vertical chunks `[k_start, k_stop)`, with a scalar fast path on
/// pure-pressure top levels (`bk[k] == 0.0 && bk[k + 1] == 0.0`).
#[derive(Debug, Clone)]
pub struct HydrostaticStreamState {
    ncol: usize,
    nlev: usize,
    cursor_k: usize,
    reversed: bool,
    has_zero_top: bool,
    is_hybrid: bool,
    ak: Vec<f64>,
    bk: Vec<f64>,
    da: Vec<f64>,
    db: Vec<f64>,
    ps: Vec<f64>,
    phis: Vec<f64>,
    phi_half: Vec<f64>,
    n_pure_p: usize,
    prefix_dp: Vec<f64>,
    prefix_lnpr: Vec<f64>,
    prefix_alph: Vec<f64>,
    constants: ThermodynamicConstants,
}

impl HydrostaticStreamState {
    /// Create a hybrid-coordinate [`HydrostaticStreamState`] initialized at the surface.
    ///
    /// Stores `phi_half` starting at `phis` (`0.0` if omitted) and precomputes the shared
    /// pure-pressure top-level prefix (`bk[k] == bk[k + 1] == 0`) once for all columns.
    pub fn new_hybrid(
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        phis: Option<&[f64]>,
        constants: ThermodynamicConstants,
    ) -> Result<Self> {
        constants.validate()?;
        if ak.len() != bk.len() || ak.len() < 2 {
            return Err(FullposError::InvalidArgument(format!(
                "hybrid ak/bk must have matching lengths >= 2, got ak={}, bk={}",
                ak.len(),
                bk.len()
            )));
        }
        let nlev = ak.len() - 1;
        for (k, (&a, &b)) in ak.iter().zip(bk.iter()).enumerate() {
            if !a.is_finite() || !b.is_finite() {
                return Err(FullposError::InvalidArgument(format!(
                    "non-finite hybrid coefficient at half level {k} (a={a}, b={b})"
                )));
            }
        }
        let ncol = ps.len();
        if let Some(p0) = phis {
            if p0.len() != ncol {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("phis len {ncol}"),
                    actual: p0.len().to_string(),
                });
            }
        }
        let top_pressure = constants.effective_top_pressure();
        if ncol == 0 {
            let phi_s = vec![0.0_f64; 0];
            return Ok(Self {
                ncol: 0,
                nlev,
                cursor_k: nlev,
                reversed: false,
                has_zero_top: ak[0] <= top_pressure,
                is_hybrid: true,
                ak: ak.to_vec(),
                bk: bk.to_vec(),
                da: vec![0.0; nlev],
                db: vec![0.0; nlev],
                ps: Vec::new(),
                phis: phi_s.clone(),
                phi_half: phi_s,
                n_pure_p: 0,
                prefix_dp: Vec::new(),
                prefix_lnpr: Vec::new(),
                prefix_alph: Vec::new(),
                constants,
            });
        }

        let mut ps_min = f64::INFINITY;
        let mut ps_max = 0.0_f64;
        for (j, &p) in ps.iter().enumerate() {
            if !p.is_finite() || p <= 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "surface_pressure must be positive and finite at column {j}, got {p}"
                )));
            }
            if p < ps_min {
                ps_min = p;
            }
            if p > ps_max {
                ps_max = p;
            }
        }

        let check_at = |p_s: f64| -> Result<bool> {
            let first = ak[0] + bk[0] * p_s;
            let last = ak[nlev] + bk[nlev] * p_s;
            if !first.is_finite() || !last.is_finite() || first < 0.0 || last < 0.0 {
                return Err(FullposError::InvalidArgument(
                    "hybrid half-level pressures must be finite and non-negative".to_string(),
                ));
            }
            if last > first {
                let mut prev = first;
                for k in 1..=nlev {
                    let v = ak[k] + bk[k] * p_s;
                    if !v.is_finite() || v <= prev {
                        return Err(FullposError::InvalidArgument(format!(
                            "hybrid half-level pressures must be strictly monotonic (index {k}: {prev} -> {v})"
                        )));
                    }
                    prev = v;
                }
                Ok(false)
            } else if last < first {
                let mut prev = first;
                for k in 1..=nlev {
                    let v = ak[k] + bk[k] * p_s;
                    if !v.is_finite() || v < 0.0 || v >= prev {
                        return Err(FullposError::InvalidArgument(format!(
                            "hybrid half-level pressures must be strictly monotonic (index {k}: {prev} -> {v})"
                        )));
                    }
                    prev = v;
                }
                Ok(true)
            } else {
                Err(FullposError::InvalidArgument(format!(
                    "hybrid half-level pressures must be strictly monotonic (endpoints equal: {first})"
                )))
            }
        };

        let rev_min = check_at(ps_min)?;
        let rev_max = check_at(ps_max)?;
        if rev_min != rev_max {
            return Err(FullposError::InvalidArgument(format!(
                "hybrid half-level ordering reverses across surface pressure range [{ps_min}, {ps_max}]"
            )));
        }
        let reversed = rev_min;

        let mut da = Vec::with_capacity(nlev);
        let mut db = Vec::with_capacity(nlev);
        if !reversed {
            for k in 0..nlev {
                da.push(ak[k + 1] - ak[k]);
                db.push(bk[k + 1] - bk[k]);
            }
        } else {
            for k in 0..nlev {
                da.push(ak[k] - ak[k + 1]);
                db.push(bk[k] - bk[k + 1]);
            }
        }

        let top_idx = if !reversed { 0 } else { nlev };
        let has_zero_top = ak[top_idx] + bk[top_idx] * ps_min <= top_pressure
            || ak[top_idx] + bk[top_idx] * ps_max <= top_pressure;

        let mut n_pure_p = 0;
        let mut prefix_dp = Vec::new();
        let mut prefix_lnpr = Vec::new();
        let mut prefix_alph = Vec::new();
        if !reversed {
            while n_pure_p < nlev && bk[n_pure_p] == 0.0 && bk[n_pure_p + 1] == 0.0 {
                n_pure_p += 1;
            }
            if n_pure_p > 0 {
                prefix_dp.reserve(n_pure_p);
                prefix_lnpr.reserve(n_pure_p);
                prefix_alph.reserve(n_pure_p);
                for k in 0..n_pure_p {
                    let p_t = ak[k];
                    let p_b = ak[k + 1];
                    prefix_dp.push(p_b - p_t);
                    let (lnpr, alph) =
                        eval_gphpre_layer_fast(p_t, p_b, k == 0, has_zero_top, top_pressure);
                    prefix_lnpr.push(lnpr);
                    prefix_alph.push(alph);
                }
            }
        }

        let phis_vec = match phis {
            Some(p0) => p0.to_vec(),
            None => vec![0.0_f64; ncol],
        };
        let phi_half = phis_vec.clone();
        let cursor_k = if reversed { 0 } else { nlev };

        Ok(Self {
            ncol,
            nlev,
            cursor_k,
            reversed,
            has_zero_top,
            is_hybrid: true,
            ak: ak.to_vec(),
            bk: bk.to_vec(),
            da,
            db,
            ps: ps.to_vec(),
            phis: phis_vec,
            phi_half,
            n_pure_p,
            prefix_dp,
            prefix_lnpr,
            prefix_alph,
            constants,
        })
    }

    /// Create a pressure-coordinate [`HydrostaticStreamState`] initialized at the surface.
    ///
    /// Set `reversed = true` when incoming chunks are ordered bottom-to-top (`k = 0` at surface).
    pub fn new_pressure(
        ncol: usize,
        nlev: usize,
        reversed: bool,
        phis: Option<&[f64]>,
        constants: ThermodynamicConstants,
    ) -> Result<Self> {
        constants.validate()?;
        if nlev == 0 {
            return Err(FullposError::InvalidArgument(
                "nlev must be positive for HydrostaticStreamState".to_string(),
            ));
        }
        if let Some(p0) = phis {
            if p0.len() != ncol {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("phis len {ncol}"),
                    actual: p0.len().to_string(),
                });
            }
        }
        let phis_vec = match phis {
            Some(p0) => p0.to_vec(),
            None => vec![0.0_f64; ncol],
        };
        let phi_half = phis_vec.clone();
        let cursor_k = if reversed { 0 } else { nlev };
        Ok(Self {
            ncol,
            nlev,
            cursor_k,
            reversed,
            has_zero_top: false,
            is_hybrid: false,
            ak: Vec::new(),
            bk: Vec::new(),
            da: Vec::new(),
            db: Vec::new(),
            ps: Vec::new(),
            phis: phis_vec,
            phi_half,
            n_pure_p: 0,
            prefix_dp: Vec::new(),
            prefix_lnpr: Vec::new(),
            prefix_alph: Vec::new(),
            constants,
        })
    }

    #[inline]
    pub fn ncol(&self) -> usize {
        self.ncol
    }

    #[inline]
    pub fn nlev(&self) -> usize {
        self.nlev
    }

    #[inline]
    pub fn cursor_k(&self) -> usize {
        self.cursor_k
    }

    #[inline]
    pub fn is_complete(&self) -> bool {
        if self.reversed {
            self.cursor_k == self.nlev
        } else {
            self.cursor_k == 0
        }
    }

    #[inline]
    pub fn is_reversed(&self) -> bool {
        self.reversed
    }

    #[inline]
    pub fn is_hybrid(&self) -> bool {
        self.is_hybrid
    }

    #[inline]
    pub fn has_zero_top(&self) -> bool {
        self.has_zero_top
    }

    #[inline]
    pub fn n_pure_pressure(&self) -> usize {
        self.n_pure_p
    }

    #[inline]
    pub fn ak(&self) -> &[f64] {
        &self.ak
    }

    #[inline]
    pub fn bk(&self) -> &[f64] {
        &self.bk
    }

    #[inline]
    pub fn da(&self) -> &[f64] {
        &self.da
    }

    #[inline]
    pub fn db(&self) -> &[f64] {
        &self.db
    }

    #[inline]
    pub fn ps(&self) -> &[f64] {
        &self.ps
    }

    #[inline]
    pub fn phis(&self) -> &[f64] {
        &self.phis
    }

    #[inline]
    pub fn phi_half(&self) -> &[f64] {
        &self.phi_half
    }

    #[inline]
    pub fn phi_half_mut(&mut self) -> &mut [f64] {
        &mut self.phi_half
    }

    #[inline]
    pub fn prefix_tables(&self) -> (&[f64], &[f64], &[f64]) {
        (&self.prefix_dp, &self.prefix_lnpr, &self.prefix_alph)
    }

    /// Split-borrow read-only coordinate/prefix tables alongside mutable `phi_half` without copying.
    #[inline]
    pub fn update_parts_mut(&mut self) -> HydrostaticUpdateParts<'_> {
        HydrostaticUpdateParts {
            ncol: self.ncol,
            nlev: self.nlev,
            reversed: self.reversed,
            has_zero_top: self.has_zero_top,
            n_pure_p: self.n_pure_p,
            ak: &self.ak,
            bk: &self.bk,
            da: &self.da,
            db: &self.db,
            ps: &self.ps,
            phis: &self.phis,
            phi_half: &mut self.phi_half,
            prefix_dp: &self.prefix_dp,
            prefix_lnpr: &self.prefix_lnpr,
            prefix_alph: &self.prefix_alph,
            constants: self.constants,
        }
    }

    #[inline]
    pub fn constants(&self) -> &ThermodynamicConstants {
        &self.constants
    }

    /// Total heap memory occupied by `HydrostaticStreamState` in bytes.
    pub fn memory_bytes(&self) -> u64 {
        let f64_elems = self.ak.len()
            + self.bk.len()
            + self.da.len()
            + self.db.len()
            + self.ps.len()
            + self.phis.len()
            + self.phi_half.len()
            + self.prefix_dp.len()
            + self.prefix_lnpr.len()
            + self.prefix_alph.len();
        (f64_elems as u64).saturating_mul(std::mem::size_of::<f64>() as u64)
    }

    /// Reset `phi_half` to `phis` and rewind `cursor_k` to the surface in-place.
    pub fn reset(&mut self) {
        if self.phi_half.len() != self.phis.len() {
            self.phi_half = self.phis.clone();
        } else {
            self.phi_half.copy_from_slice(&self.phis);
        }
        self.cursor_k = if self.reversed { 0 } else { self.nlev };
    }

    /// Release transient `phi_half` working buffer after consuming finalization.
    pub fn release_working_buffers(&mut self) {
        self.phi_half = Vec::new();
    }

    /// Validate that `[k_start, k_stop)` is the next contiguous surface-to-top chunk.
    pub fn validate_chunk_range(&self, k_start: usize, k_stop: usize) -> Result<()> {
        if k_start >= k_stop || k_stop > self.nlev {
            return Err(FullposError::InvalidArgument(format!(
                "invalid chunk range [{k_start}, {k_stop}) for nlev={}",
                self.nlev
            )));
        }
        if self.reversed {
            if k_start != self.cursor_k {
                return Err(FullposError::InvalidArgument(format!(
                    "out-of-order bottom-up chunk [{k_start}, {k_stop}): expected k_start={} for reversed levels",
                    self.cursor_k
                )));
            }
        } else if k_stop != self.cursor_k {
            return Err(FullposError::InvalidArgument(format!(
                "out-of-order bottom-up chunk [{k_start}, {k_stop}): expected k_stop={}",
                self.cursor_k
            )));
        }
        Ok(())
    }

    /// Commit `[k_start, k_stop)` after a fused external tile kernel updates `phi_half_mut()`.
    pub fn commit_chunk_range(&mut self, k_start: usize, k_stop: usize) -> Result<()> {
        self.validate_chunk_range(k_start, k_stop)?;
        self.cursor_k = if self.reversed { k_stop } else { k_start };
        Ok(())
    }

    /// Advance hydrostatic `phi_half` across a contiguous hybrid chunk `[k_start, k_stop)`
    /// in `(n_outer, chunk_levels, n_inner)` strided C-order, optionally writing full-level
    /// geopotential into `phi_full_out`.
    #[allow(clippy::too_many_arguments)]
    pub fn advance_hybrid_chunk<T: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        t_chunk: &[T],
        q_chunk: Option<&[T]>,
        n_outer: usize,
        n_inner: usize,
        phi_full_out: Option<&mut [f64]>,
    ) -> Result<()> {
        if !self.is_hybrid {
            return Err(FullposError::InvalidArgument(
                "advance_hybrid_chunk called on pressure-mode HydrostaticStreamState".to_string(),
            ));
        }
        self.validate_chunk_range(k_start, k_stop)?;
        let chunk_levels = k_stop - k_start;
        let expected_ncol = n_outer.checked_mul(n_inner).ok_or_else(|| {
            FullposError::InvalidArgument("HydrostaticStreamState column overflow".to_string())
        })?;
        if expected_ncol != self.ncol {
            return Err(FullposError::DimensionMismatch {
                expected: format!("ncol {}", self.ncol),
                actual: expected_ncol.to_string(),
            });
        }
        let expected_len = expected_ncol.checked_mul(chunk_levels).ok_or_else(|| {
            FullposError::InvalidArgument("HydrostaticStreamState chunk overflow".to_string())
        })?;
        if t_chunk.len() != expected_len {
            return Err(FullposError::DimensionMismatch {
                expected: format!("t_chunk len {expected_len}"),
                actual: t_chunk.len().to_string(),
            });
        }
        if let Some(q_s) = q_chunk {
            if q_s.len() != expected_len {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("q_chunk len {expected_len}"),
                    actual: q_s.len().to_string(),
                });
            }
        }
        if let Some(ref p_out) = phi_full_out {
            if p_out.len() != expected_len {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("phi_full_out len {expected_len}"),
                    actual: p_out.len().to_string(),
                });
            }
        }
        if self.ncol == 0 {
            self.cursor_k = if self.reversed { k_stop } else { k_start };
            return Ok(());
        }

        if use_default_thermo(Some(&self.constants)) {
            self.advance_hybrid_chunk_impl(
                k_start,
                k_stop,
                t_chunk,
                q_chunk,
                n_outer,
                n_inner,
                phi_full_out,
                DefaultThermo,
            );
        } else {
            let custom = self.constants.into_effective_custom()?;
            self.advance_hybrid_chunk_impl(
                k_start,
                k_stop,
                t_chunk,
                q_chunk,
                n_outer,
                n_inner,
                phi_full_out,
                custom,
            );
        }
        self.cursor_k = if self.reversed { k_stop } else { k_start };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn advance_hybrid_chunk_impl<T: FullposFloat, C: ThermoConstSource>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        t_chunk: &[T],
        q_chunk: Option<&[T]>,
        n_outer: usize,
        n_inner: usize,
        mut phi_full_out: Option<&mut [f64]>,
        thermo: C,
    ) {
        let chunk_levels = k_stop - k_start;
        let ak = &self.ak;
        let bk = &self.bk;
        let ps = &self.ps;
        let nlev = self.nlev;
        let reversed = self.reversed;
        let has_zero_top = self.has_zero_top;
        let n_pure_p = self.n_pure_p;
        let prefix_lnpr = &self.prefix_lnpr;
        let prefix_alph = &self.prefix_alph;
        let has_q = q_chunk.is_some();
        let top_pressure = thermo.top_pressure();
        let stream_tile = fullpos_core::runtime_config::stream_tile_cols();

        if n_inner == 1 {
            let run_tile = |col_start: usize,
                            phi_tile: &mut [f64],
                            mut out_tile: Option<&mut [f64]>| {
                for (lj, phi_bot) in phi_tile.iter_mut().enumerate() {
                    let j = col_start + lj;
                    let ps_j = ps[j];
                    let off = j * chunk_levels;
                    let t_col = &t_chunk[off..off + chunk_levels];
                    let q_col = q_chunk.map(|s| &s[off..off + chunk_levels]);
                    let mut phi_b = *phi_bot;

                    let step_k = |lk: usize,
                                  k_glob: usize,
                                  phi_b: &mut f64,
                                  out: &mut Option<&mut [f64]>| {
                        let (lnpr, alph) = if !reversed && k_glob < n_pure_p {
                            (prefix_lnpr[k_glob], prefix_alph[k_glob])
                        } else {
                            let p0 = ak[k_glob] + bk[k_glob] * ps_j;
                            let p1 = ak[k_glob + 1] + bk[k_glob + 1] * ps_j;
                            let (pt, pb) = if !reversed { (p0, p1) } else { (p1, p0) };
                            let is_top = if !reversed {
                                k_glob == 0
                            } else {
                                k_glob == nlev - 1
                            };
                            eval_gphpre_layer_fast(pt, pb, is_top, has_zero_top, top_pressure)
                        };
                        let tk = t_col[lk].to_f64();
                        let r_moist = match q_col {
                            Some(qc) => thermo.r_moist(qc[lk].to_f64()),
                            None => thermo.rd(),
                        };
                        let rt = r_moist * tk;
                        let phi_k = *phi_b + alph * rt;
                        *phi_b += rt * lnpr;
                        if let Some(ref mut o) = out {
                            o[lj * chunk_levels + lk] = phi_k;
                        }
                    };

                    if !reversed {
                        for lk in (0..chunk_levels).rev() {
                            step_k(lk, k_start + lk, &mut phi_b, &mut out_tile);
                        }
                    } else {
                        for lk in 0..chunk_levels {
                            step_k(lk, k_start + lk, &mut phi_b, &mut out_tile);
                        }
                    }
                    *phi_bot = phi_b;
                }
            };

            let out_chunk_elems = stream_tile * chunk_levels;
            if should_parallelize(self.ncol * chunk_levels) {
                match phi_full_out.as_deref_mut() {
                    Some(out_slice) => {
                        self.phi_half
                            .par_chunks_mut(stream_tile)
                            .zip(out_slice.par_chunks_mut(out_chunk_elems))
                            .enumerate()
                            .for_each(|(t_idx, (pt, ot))| {
                                run_tile(t_idx * stream_tile, pt, Some(ot));
                            });
                    }
                    None => {
                        self.phi_half
                            .par_chunks_mut(stream_tile)
                            .enumerate()
                            .for_each(|(t_idx, pt)| {
                                run_tile(t_idx * stream_tile, pt, None);
                            });
                    }
                }
            } else {
                run_tile(0, &mut self.phi_half, phi_full_out);
            }
            return;
        }

        // Strided `(n_outer, chunk_levels, n_inner)` with `n_inner > 1`
        let run_row_tile =
            |o: usize, col_start: usize, phi_seg: &mut [f64], mut out_o: Option<&mut [f64]>| {
                let tile_cols = phi_seg.len();
                let ps_row = &ps[o * n_inner + col_start..o * n_inner + col_start + tile_cols];
                let base = o * chunk_levels * n_inner + col_start;

                let mut step_lk = |lk: usize, k_glob: usize| {
                    let row_off = base + lk * n_inner;
                    let t_row = &t_chunk[row_off..row_off + tile_cols];
                    let q_row = q_chunk.map(|s| &s[row_off..row_off + tile_cols]);
                    let out_row_off = lk * n_inner + col_start;
                    if !reversed && k_glob < n_pure_p {
                        let lnpr = prefix_lnpr[k_glob];
                        let alph = prefix_alph[k_glob];
                        for lj in 0..tile_cols {
                            let tk = t_row[lj].to_f64();
                            let r_moist = if has_q {
                                thermo.r_moist(q_row.unwrap()[lj].to_f64())
                            } else {
                                thermo.rd()
                            };
                            let rt = r_moist * tk;
                            let phi_k = phi_seg[lj] + alph * rt;
                            phi_seg[lj] += rt * lnpr;
                            if let Some(ref mut o_buf) = out_o {
                                o_buf[out_row_off + lj] = phi_k;
                            }
                        }
                    } else {
                        let a0 = ak[k_glob];
                        let b0 = bk[k_glob];
                        let a1 = ak[k_glob + 1];
                        let b1 = bk[k_glob + 1];
                        let is_top = if !reversed {
                            k_glob == 0
                        } else {
                            k_glob == nlev - 1
                        };
                        for lj in 0..tile_cols {
                            let ps_j = ps_row[lj];
                            let p0 = a0 + b0 * ps_j;
                            let p1 = a1 + b1 * ps_j;
                            let (pt, pb) = if !reversed { (p0, p1) } else { (p1, p0) };
                            let (lnpr, alph) =
                                eval_gphpre_layer_fast(pt, pb, is_top, has_zero_top, top_pressure);
                            let tk = t_row[lj].to_f64();
                            let r_moist = if has_q {
                                thermo.r_moist(q_row.unwrap()[lj].to_f64())
                            } else {
                                thermo.rd()
                            };
                            let rt = r_moist * tk;
                            let phi_k = phi_seg[lj] + alph * rt;
                            phi_seg[lj] += rt * lnpr;
                            if let Some(ref mut o_buf) = out_o {
                                o_buf[out_row_off + lj] = phi_k;
                            }
                        }
                    }
                };

                if !reversed {
                    for lk in (0..chunk_levels).rev() {
                        step_lk(lk, k_start + lk);
                    }
                } else {
                    for lk in 0..chunk_levels {
                        step_lk(lk, k_start + lk);
                    }
                }
            };

        if let Some(out_slice) = phi_full_out {
            let out_o_len = chunk_levels * n_inner;
            if should_parallelize(self.ncol * chunk_levels) && n_outer > 1 {
                self.phi_half
                    .par_chunks_mut(n_inner)
                    .zip(out_slice.par_chunks_mut(out_o_len))
                    .enumerate()
                    .for_each(|(o, (phi_o, out_o))| {
                        run_row_tile(o, 0, phi_o, Some(out_o));
                    });
            } else {
                for o in 0..n_outer {
                    let phi_o = &mut self.phi_half[o * n_inner..(o + 1) * n_inner];
                    let out_o = &mut out_slice[o * out_o_len..(o + 1) * out_o_len];
                    run_row_tile(o, 0, phi_o, Some(out_o));
                }
            }
        } else if should_parallelize(self.ncol * chunk_levels) {
            let mut tiles: Vec<(usize, usize, &mut [f64])> =
                Vec::with_capacity(n_outer * n_inner.div_ceil(stream_tile));
            for (o, phi_o) in self.phi_half.chunks_exact_mut(n_inner).enumerate() {
                for (t_idx, seg) in phi_o.chunks_mut(stream_tile).enumerate() {
                    tiles.push((o, t_idx * stream_tile, seg));
                }
            }
            tiles
                .into_par_iter()
                .for_each(|(o, col_start, seg)| run_row_tile(o, col_start, seg, None));
        } else {
            for (o, phi_o) in self.phi_half.chunks_exact_mut(n_inner).enumerate() {
                for (t_idx, seg) in phi_o.chunks_mut(stream_tile).enumerate() {
                    run_row_tile(o, t_idx * stream_tile, seg, None);
                }
            }
        }
    }

    /// Advance hydrostatic `phi_half` across an explicit half-level pressure chunk
    /// (`p_half_chunk` has `chunk_levels + 1` levels when `p_is_1d` or `(n_outer, chunk_levels + 1, n_inner)`).
    #[allow(clippy::too_many_arguments)]
    pub fn advance_pressure_chunk<T: FullposFloat, P: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        t_chunk: &[T],
        q_chunk: Option<&[T]>,
        p_half_chunk: &[P],
        p_is_1d: bool,
        n_outer: usize,
        n_inner: usize,
        phi_full_out: Option<&mut [f64]>,
    ) -> Result<()> {
        if self.is_hybrid {
            return Err(FullposError::InvalidArgument(
                "advance_pressure_chunk called on hybrid-mode HydrostaticStreamState".to_string(),
            ));
        }
        self.validate_chunk_range(k_start, k_stop)?;
        let chunk_levels = k_stop - k_start;
        let expected_ncol = n_outer.checked_mul(n_inner).ok_or_else(|| {
            FullposError::InvalidArgument("HydrostaticStreamState column overflow".to_string())
        })?;
        if expected_ncol != self.ncol {
            return Err(FullposError::DimensionMismatch {
                expected: format!("ncol {}", self.ncol),
                actual: expected_ncol.to_string(),
            });
        }
        let expected_len = expected_ncol * chunk_levels;
        if t_chunk.len() != expected_len {
            return Err(FullposError::DimensionMismatch {
                expected: format!("t_chunk len {expected_len}"),
                actual: t_chunk.len().to_string(),
            });
        }
        if let Some(q_s) = q_chunk {
            if q_s.len() != expected_len {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("q_chunk len {expected_len}"),
                    actual: q_s.len().to_string(),
                });
            }
        }
        let expected_p_len = if p_is_1d {
            chunk_levels + 1
        } else {
            expected_ncol * (chunk_levels + 1)
        };
        if p_half_chunk.len() != expected_p_len {
            return Err(FullposError::DimensionMismatch {
                expected: format!("p_half_chunk len {expected_p_len}"),
                actual: p_half_chunk.len().to_string(),
            });
        }
        if let Some(ref p_out) = phi_full_out {
            if p_out.len() != expected_len {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("phi_full_out len {expected_len}"),
                    actual: p_out.len().to_string(),
                });
            }
        }
        if self.ncol == 0 {
            self.cursor_k = if self.reversed { k_stop } else { k_start };
            return Ok(());
        }

        if use_default_thermo(Some(&self.constants)) {
            self.advance_pressure_chunk_impl(
                k_start,
                k_stop,
                t_chunk,
                q_chunk,
                p_half_chunk,
                p_is_1d,
                n_outer,
                n_inner,
                phi_full_out,
                DefaultThermo,
            );
        } else {
            let custom = self.constants.into_effective_custom()?;
            self.advance_pressure_chunk_impl(
                k_start,
                k_stop,
                t_chunk,
                q_chunk,
                p_half_chunk,
                p_is_1d,
                n_outer,
                n_inner,
                phi_full_out,
                custom,
            );
        }
        self.cursor_k = if self.reversed { k_stop } else { k_start };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn advance_pressure_chunk_impl<T: FullposFloat, P: FullposFloat, C: ThermoConstSource>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        t_chunk: &[T],
        q_chunk: Option<&[T]>,
        p_half_chunk: &[P],
        p_is_1d: bool,
        n_outer: usize,
        n_inner: usize,
        mut phi_full_out: Option<&mut [f64]>,
        thermo: C,
    ) {
        let chunk_levels = k_stop - k_start;
        let nlev = self.nlev;
        let reversed = self.reversed;
        let has_q = q_chunk.is_some();
        let top_pressure = thermo.top_pressure();
        let stream_tile = fullpos_core::runtime_config::stream_tile_cols();

        if n_inner == 1 {
            let run_tile =
                |col_start: usize, phi_tile: &mut [f64], mut out_tile: Option<&mut [f64]>| {
                    for (lj, phi_bot) in phi_tile.iter_mut().enumerate() {
                        let j = col_start + lj;
                        let off = j * chunk_levels;
                        let p_off = j * (chunk_levels + 1);
                        let t_col = &t_chunk[off..off + chunk_levels];
                        let q_col = q_chunk.map(|s| &s[off..off + chunk_levels]);
                        let mut phi_b = *phi_bot;

                        let mut step_k = |lk: usize| {
                            let (p0, p1) = if p_is_1d {
                                (p_half_chunk[lk].to_f64(), p_half_chunk[lk + 1].to_f64())
                            } else {
                                (
                                    p_half_chunk[p_off + lk].to_f64(),
                                    p_half_chunk[p_off + lk + 1].to_f64(),
                                )
                            };
                            let (pt, pb) = if !reversed { (p0, p1) } else { (p1, p0) };
                            let k_glob = k_start + lk;
                            let is_top = if !reversed {
                                k_glob == 0
                            } else {
                                k_glob == nlev - 1
                            };
                            let (lnpr, alph) = eval_gphpre_layer_fast(
                                pt,
                                pb,
                                is_top,
                                pt <= top_pressure,
                                top_pressure,
                            );
                            let tk = t_col[lk].to_f64();
                            let r_moist = match q_col {
                                Some(qc) => thermo.r_moist(qc[lk].to_f64()),
                                None => thermo.rd(),
                            };
                            let rt = r_moist * tk;
                            let phi_k = phi_b + alph * rt;
                            phi_b += rt * lnpr;
                            if let Some(ref mut o) = out_tile {
                                o[lj * chunk_levels + lk] = phi_k;
                            }
                        };

                        if !reversed {
                            for lk in (0..chunk_levels).rev() {
                                step_k(lk);
                            }
                        } else {
                            for lk in 0..chunk_levels {
                                step_k(lk);
                            }
                        }
                        *phi_bot = phi_b;
                    }
                };

            let out_chunk_elems = stream_tile * chunk_levels;
            if should_parallelize(self.ncol * chunk_levels) {
                match phi_full_out.as_deref_mut() {
                    Some(out_slice) => {
                        self.phi_half
                            .par_chunks_mut(stream_tile)
                            .zip(out_slice.par_chunks_mut(out_chunk_elems))
                            .enumerate()
                            .for_each(|(t_idx, (pt, ot))| {
                                run_tile(t_idx * stream_tile, pt, Some(ot));
                            });
                    }
                    None => {
                        self.phi_half
                            .par_chunks_mut(stream_tile)
                            .enumerate()
                            .for_each(|(t_idx, pt)| {
                                run_tile(t_idx * stream_tile, pt, None);
                            });
                    }
                }
            } else {
                run_tile(0, &mut self.phi_half, phi_full_out);
            }
            return;
        }

        let run_row = |o: usize,
                       col_start: usize,
                       phi_seg: &mut [f64],
                       mut out_o: Option<&mut [f64]>| {
            let tile_cols = phi_seg.len();
            let base = o * chunk_levels * n_inner + col_start;
            let p_base = o * (chunk_levels + 1) * n_inner + col_start;

            let mut step_lk = |lk: usize| {
                let row_off = base + lk * n_inner;
                let t_row = &t_chunk[row_off..row_off + tile_cols];
                let q_row = q_chunk.map(|s| &s[row_off..row_off + tile_cols]);
                let out_row_off = lk * n_inner + col_start;
                let k_glob = k_start + lk;
                let is_top = if !reversed {
                    k_glob == 0
                } else {
                    k_glob == nlev - 1
                };

                if p_is_1d {
                    let p0 = p_half_chunk[lk].to_f64();
                    let p1 = p_half_chunk[lk + 1].to_f64();
                    let (pt, pb) = if !reversed { (p0, p1) } else { (p1, p0) };
                    let (lnpr, alph) =
                        eval_gphpre_layer_fast(pt, pb, is_top, pt <= top_pressure, top_pressure);
                    for lj in 0..tile_cols {
                        let tk = t_row[lj].to_f64();
                        let r_moist = if has_q {
                            thermo.r_moist(q_row.unwrap()[lj].to_f64())
                        } else {
                            thermo.rd()
                        };
                        let rt = r_moist * tk;
                        let phi_k = phi_seg[lj] + alph * rt;
                        phi_seg[lj] += rt * lnpr;
                        if let Some(ref mut o_buf) = out_o {
                            o_buf[out_row_off + lj] = phi_k;
                        }
                    }
                } else {
                    let p0_row =
                        &p_half_chunk[p_base + lk * n_inner..p_base + lk * n_inner + tile_cols];
                    let p1_row = &p_half_chunk
                        [p_base + (lk + 1) * n_inner..p_base + (lk + 1) * n_inner + tile_cols];
                    for lj in 0..tile_cols {
                        let p0 = p0_row[lj].to_f64();
                        let p1 = p1_row[lj].to_f64();
                        let (pt, pb) = if !reversed { (p0, p1) } else { (p1, p0) };
                        let (lnpr, alph) = eval_gphpre_layer_fast(
                            pt,
                            pb,
                            is_top,
                            pt <= top_pressure,
                            top_pressure,
                        );
                        let tk = t_row[lj].to_f64();
                        let r_moist = if has_q {
                            thermo.r_moist(q_row.unwrap()[lj].to_f64())
                        } else {
                            thermo.rd()
                        };
                        let rt = r_moist * tk;
                        let phi_k = phi_seg[lj] + alph * rt;
                        phi_seg[lj] += rt * lnpr;
                        if let Some(ref mut o_buf) = out_o {
                            o_buf[out_row_off + lj] = phi_k;
                        }
                    }
                }
            };

            if !reversed {
                for lk in (0..chunk_levels).rev() {
                    step_lk(lk);
                }
            } else {
                for lk in 0..chunk_levels {
                    step_lk(lk);
                }
            }
        };

        if let Some(out_slice) = phi_full_out {
            let out_o_len = chunk_levels * n_inner;
            if should_parallelize(self.ncol * chunk_levels) && n_outer > 1 {
                self.phi_half
                    .par_chunks_mut(n_inner)
                    .zip(out_slice.par_chunks_mut(out_o_len))
                    .enumerate()
                    .for_each(|(o, (phi_o, out_o))| {
                        run_row(o, 0, phi_o, Some(out_o));
                    });
            } else {
                for o in 0..n_outer {
                    let phi_o = &mut self.phi_half[o * n_inner..(o + 1) * n_inner];
                    let out_o = &mut out_slice[o * out_o_len..(o + 1) * out_o_len];
                    run_row(o, 0, phi_o, Some(out_o));
                }
            }
        } else if should_parallelize(self.ncol * chunk_levels) {
            let mut tiles: Vec<(usize, usize, &mut [f64])> =
                Vec::with_capacity(n_outer * n_inner.div_ceil(stream_tile));
            for (o, phi_o) in self.phi_half.chunks_exact_mut(n_inner).enumerate() {
                for (t_idx, seg) in phi_o.chunks_mut(stream_tile).enumerate() {
                    tiles.push((o, t_idx * stream_tile, seg));
                }
            }
            tiles
                .into_par_iter()
                .for_each(|(o, col_start, seg)| run_row(o, col_start, seg, None));
        } else {
            for (o, phi_o) in self.phi_half.chunks_exact_mut(n_inner).enumerate() {
                for (t_idx, seg) in phi_o.chunks_mut(stream_tile).enumerate() {
                    run_row(o, t_idx * stream_tile, seg, None);
                }
            }
        }
    }
}

/// Minimal `1..=4` level cross-chunk vertical boundary seam buffer and early-exit mask.
#[derive(Debug, Clone)]
pub struct ChunkSeamState {
    pub ncol: usize,
    pub nlev: usize,
    pub overlap_levels: usize,
    pub populated_levels: usize,
    pub direction: StreamDirection,
    pub next_k: usize,
    pub coord_seam: Vec<f64>,
    pub half_seam: Vec<f64>,
    pub field_seams: Vec<f64>,
    pub n_fields: usize,
    pub done: Vec<u8>,
    pub done_count: usize,
}

impl ChunkSeamState {
    /// Create a [`ChunkSeamState`] for contiguous `[k_start, k_stop)` traversal.
    pub fn new(
        ncol: usize,
        nlev: usize,
        overlap_levels: usize,
        n_fields: usize,
        direction: StreamDirection,
        track_done: bool,
    ) -> Result<Self> {
        if nlev == 0 {
            return Err(FullposError::InvalidArgument(
                "nlev must be positive for ChunkSeamState".to_string(),
            ));
        }
        if overlap_levels > 4 {
            return Err(FullposError::InvalidArgument(format!(
                "ChunkSeamState overlap_levels must be <= 4, got {overlap_levels}"
            )));
        }
        let seam_elems = ncol.checked_mul(overlap_levels).ok_or_else(|| {
            FullposError::InvalidArgument("ChunkSeamState seam buffer overflow".to_string())
        })?;
        let field_elems = seam_elems.checked_mul(n_fields).ok_or_else(|| {
            FullposError::InvalidArgument("ChunkSeamState field seam overflow".to_string())
        })?;
        let next_k = match direction {
            StreamDirection::TopDown => 0,
            StreamDirection::BottomUp => nlev,
        };
        Ok(Self {
            ncol,
            nlev,
            overlap_levels,
            populated_levels: 0,
            direction,
            next_k,
            coord_seam: vec![0.0_f64; seam_elems],
            half_seam: Vec::new(),
            field_seams: vec![0.0_f64; field_elems],
            n_fields,
            done: if track_done {
                vec![0_u8; ncol]
            } else {
                Vec::new()
            },
            done_count: 0,
        })
    }

    /// Allocate the optional `half_seam` buffer (`overlap_levels * ncol`).
    pub fn with_half_seam(mut self) -> Self {
        let seam_elems = self.ncol.saturating_mul(self.overlap_levels);
        if self.half_seam.len() != seam_elems {
            self.half_seam = vec![0.0_f64; seam_elems];
        }
        self
    }

    /// Validate that `[k_start, k_stop)` is the next contiguous slice matching `direction`.
    pub fn validate_chunk_range(&self, k_start: usize, k_stop: usize) -> Result<()> {
        if k_start >= k_stop || k_stop > self.nlev {
            return Err(FullposError::InvalidArgument(format!(
                "invalid chunk range [{k_start}, {k_stop}) for nlev={}",
                self.nlev
            )));
        }
        match self.direction {
            StreamDirection::TopDown => {
                if k_start != self.next_k {
                    return Err(FullposError::InvalidArgument(format!(
                        "out-of-order top-down chunk [{k_start}, {k_stop}): expected k_start={}",
                        self.next_k
                    )));
                }
            }
            StreamDirection::BottomUp => {
                if k_stop != self.next_k {
                    return Err(FullposError::InvalidArgument(format!(
                        "out-of-order bottom-up chunk [{k_start}, {k_stop}): expected k_stop={}",
                        self.next_k
                    )));
                }
            }
        }
        Ok(())
    }

    /// Advance the chunk cursor after processing `[k_start, k_stop)` and update `populated_levels`.
    pub fn commit_chunk_range(
        &mut self,
        k_start: usize,
        k_stop: usize,
        populated: usize,
    ) -> Result<()> {
        self.validate_chunk_range(k_start, k_stop)?;
        self.next_k = match self.direction {
            StreamDirection::TopDown => k_stop,
            StreamDirection::BottomUp => k_start,
        };
        self.populated_levels = populated.min(self.overlap_levels);
        Ok(())
    }

    /// Read-only view of coordinate seam slot `0..overlap_levels`.
    #[inline]
    pub fn coord_seam_slice(&self, slot: usize) -> Result<&[f64]> {
        if slot >= self.overlap_levels {
            return Err(FullposError::InvalidArgument(format!(
                "coord seam slot {slot} out of bounds (overlap_levels={})",
                self.overlap_levels
            )));
        }
        let off = slot * self.ncol;
        Ok(&self.coord_seam[off..off + self.ncol])
    }

    /// Mutable view of coordinate seam slot `0..overlap_levels`.
    #[inline]
    pub fn coord_seam_slice_mut(&mut self, slot: usize) -> Result<&mut [f64]> {
        if slot >= self.overlap_levels {
            return Err(FullposError::InvalidArgument(format!(
                "coord seam slot {slot} out of bounds (overlap_levels={})",
                self.overlap_levels
            )));
        }
        let off = slot * self.ncol;
        Ok(&mut self.coord_seam[off..off + self.ncol])
    }

    /// Read-only view of half-level seam slot `0..overlap_levels`.
    #[inline]
    pub fn half_seam_slice(&self, slot: usize) -> Result<&[f64]> {
        if self.half_seam.is_empty() {
            return Err(FullposError::InvalidArgument(
                "half_seam was not allocated; call with_half_seam()".to_string(),
            ));
        }
        if slot >= self.overlap_levels {
            return Err(FullposError::InvalidArgument(format!(
                "half seam slot {slot} out of bounds (overlap_levels={})",
                self.overlap_levels
            )));
        }
        let off = slot * self.ncol;
        Ok(&self.half_seam[off..off + self.ncol])
    }

    /// Mutable view of half-level seam slot `0..overlap_levels`.
    #[inline]
    pub fn half_seam_slice_mut(&mut self, slot: usize) -> Result<&mut [f64]> {
        if self.half_seam.is_empty() {
            return Err(FullposError::InvalidArgument(
                "half_seam was not allocated; call with_half_seam()".to_string(),
            ));
        }
        if slot >= self.overlap_levels {
            return Err(FullposError::InvalidArgument(format!(
                "half seam slot {slot} out of bounds (overlap_levels={})",
                self.overlap_levels
            )));
        }
        let off = slot * self.ncol;
        Ok(&mut self.half_seam[off..off + self.ncol])
    }

    /// Read-only view of field seam `(field_idx, slot)`.
    #[inline]
    pub fn field_seam_slice(&self, field_idx: usize, slot: usize) -> Result<&[f64]> {
        if field_idx >= self.n_fields || slot >= self.overlap_levels {
            return Err(FullposError::InvalidArgument(format!(
                "field seam ({field_idx}, {slot}) out of bounds (n_fields={}, overlap_levels={})",
                self.n_fields, self.overlap_levels
            )));
        }
        let off = (field_idx * self.overlap_levels + slot) * self.ncol;
        Ok(&self.field_seams[off..off + self.ncol])
    }

    /// Mutable view of field seam `(field_idx, slot)`.
    #[inline]
    pub fn field_seam_slice_mut(&mut self, field_idx: usize, slot: usize) -> Result<&mut [f64]> {
        if field_idx >= self.n_fields || slot >= self.overlap_levels {
            return Err(FullposError::InvalidArgument(format!(
                "field seam ({field_idx}, {slot}) out of bounds (n_fields={}, overlap_levels={})",
                self.n_fields, self.overlap_levels
            )));
        }
        let off = (field_idx * self.overlap_levels + slot) * self.ncol;
        Ok(&mut self.field_seams[off..off + self.ncol])
    }

    /// Mark column `col` as finished for early-exit diagnostics.
    #[inline]
    pub fn mark_done(&mut self, col: usize) {
        if let Some(flag) = self.done.get_mut(col) {
            if *flag == 0 {
                *flag = 1;
                self.done_count += 1;
            }
        }
    }

    /// Recompute `done_count` after parallel writes into `self.done`.
    #[inline]
    pub fn recompute_done_count(&mut self) {
        self.done_count = self.done.iter().filter(|&&f| f != 0).count();
    }

    /// Return `true` when every column in `done` is finalized (early-exit signal).
    #[inline]
    pub fn is_all_done(&self) -> bool {
        !self.done.is_empty() && self.done_count >= self.ncol
    }

    /// Return `true` when all `nlev` vertical levels have been traversed.
    #[inline]
    pub fn is_complete(&self) -> bool {
        match self.direction {
            StreamDirection::TopDown => self.next_k == self.nlev,
            StreamDirection::BottomUp => self.next_k == 0,
        }
    }

    /// Total heap memory occupied by `ChunkSeamState` in bytes.
    pub fn memory_bytes(&self) -> u64 {
        let f64_elems = self.coord_seam.len() + self.half_seam.len() + self.field_seams.len();
        (f64_elems as u64)
            .saturating_mul(std::mem::size_of::<f64>() as u64)
            .saturating_add(self.done.len() as u64)
    }

    /// Zero all seam buffers and reset cursor/done flags in-place.
    pub fn reset(&mut self) {
        self.coord_seam.fill(0.0);
        self.half_seam.fill(0.0);
        self.field_seams.fill(0.0);
        self.done.fill(0);
        self.done_count = 0;
        self.populated_levels = 0;
        self.next_k = match self.direction {
            StreamDirection::TopDown => 0,
            StreamDirection::BottomUp => self.nlev,
        };
    }

    /// Fill seam buffers with `f64::NAN` in-place (for accumulators using `NaN` boundary sentinels).
    pub fn fill_nan(&mut self) {
        self.coord_seam.fill(f64::NAN);
        self.half_seam.fill(f64::NAN);
        self.field_seams.fill(f64::NAN);
    }

    /// Split-borrow all seam buffers and done state simultaneously without `O(ncol)` clones.
    #[inline]
    pub fn split_mut(&mut self) -> ChunkSeamMut<'_> {
        ChunkSeamMut {
            ncol: self.ncol,
            overlap_levels: self.overlap_levels,
            populated_levels: self.populated_levels,
            coord_seam: &mut self.coord_seam,
            half_seam: &mut self.half_seam,
            field_seams: &mut self.field_seams,
            n_fields: self.n_fields,
            done: &mut self.done,
            done_count: &mut self.done_count,
        }
    }

    /// Mark column `col` complete given split `done` / `done_count` references.
    #[inline]
    pub fn mark_done_in(done: &mut [u8], done_count: &mut usize, col: usize) {
        if col < done.len() && done[col] == 0 {
            done[col] = 1;
            *done_count += 1;
        }
    }
}

/// Disjoint mutable split-borrow view of [`HydrostaticStreamState`] for zero-copy chunk updates.
pub struct HydrostaticUpdateParts<'a> {
    pub ncol: usize,
    pub nlev: usize,
    pub reversed: bool,
    pub has_zero_top: bool,
    pub n_pure_p: usize,
    pub ak: &'a [f64],
    pub bk: &'a [f64],
    pub da: &'a [f64],
    pub db: &'a [f64],
    pub ps: &'a [f64],
    pub phis: &'a [f64],
    pub phi_half: &'a mut [f64],
    pub prefix_dp: &'a [f64],
    pub prefix_lnpr: &'a [f64],
    pub prefix_alph: &'a [f64],
    pub constants: ThermodynamicConstants,
}

/// Disjoint mutable split-borrow view of [`ChunkSeamState`] buffers and done flags.
pub struct ChunkSeamMut<'a> {
    pub ncol: usize,
    pub overlap_levels: usize,
    pub populated_levels: usize,
    pub coord_seam: &'a mut [f64],
    pub half_seam: &'a mut [f64],
    pub field_seams: &'a mut [f64],
    pub n_fields: usize,
    pub done: &'a mut [u8],
    pub done_count: &'a mut usize,
}

impl ChunkSeamMut<'_> {
    /// Mark column `col` complete in-place without borrowing the enclosing accumulator.
    #[inline]
    pub fn mark_done(&mut self, col: usize) {
        if col < self.done.len() && self.done[col] == 0 {
            self.done[col] = 1;
            *self.done_count += 1;
        }
    }
}
