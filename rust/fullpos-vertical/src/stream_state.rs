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

use fullpos_core::streaming::{
    balanced_chunk_size, par_chunks_mut, par_chunks_mut_2, par_for_each_vec, should_parallelize,
    try_par_for_each_range_dyn,
};
pub(crate) use fullpos_core::streaming::{
    ensure_not_consumed, eval_gphpre_layer_fast, finalize_scalar, fmax_fast, fmin_fast,
    layer_overlap, reset_vec_with, take_or_clone_vec, Row4Buf, RowBuf, StackScratchBuf,
};
pub use fullpos_core::streaming::{
    MergeableAccumulator, StreamDirection, StreamingAccumulator, StreamingMemoryEstimate,
    STREAM_TILE_COLS,
};
use fullpos_core::{FullposError, FullposFloat, Result};
use std::sync::atomic::{AtomicBool, Ordering};

use crate::column_integral::BoundSpec;
use crate::constants::{
    resolve_custom_thermo, CustomThermo, ThermoConstSource, ThermodynamicConstants,
};

#[cold]
#[inline(never)]
fn copy_reversed_f64<'a>(src: &[f64], scratch: &'a mut Vec<f64>) -> &'a [f64] {
    scratch.clear();
    scratch.extend(src.iter().copied().rev());
    scratch.as_slice()
}

#[inline]
pub(crate) fn copy_ordered_f64<'a>(
    src: &'a [f64],
    reversed: bool,
    scratch: &'a mut Vec<f64>,
) -> &'a [f64] {
    if !reversed {
        src
    } else {
        copy_reversed_f64(src, scratch)
    }
}

/// Return `(ak, bk)` oriented top-down (`Borrowed` when `!reversed`, reversed `Owned` otherwise).
#[inline]
pub(crate) fn orient_hybrid_ab<'a>(
    ak: &'a [f64],
    bk: &'a [f64],
    reversed: bool,
) -> (std::borrow::Cow<'a, [f64]>, std::borrow::Cow<'a, [f64]>) {
    if reversed {
        (
            std::borrow::Cow::Owned(ak.iter().copied().rev().collect()),
            std::borrow::Cow::Owned(bk.iter().copied().rev().collect()),
        )
    } else {
        (
            std::borrow::Cow::Borrowed(ak),
            std::borrow::Cow::Borrowed(bk),
        )
    }
}

#[cold]
#[inline(never)]
fn invalid_arg(msg: impl Into<String>) -> FullposError {
    FullposError::InvalidArgument(msg.into())
}

#[cold]
#[inline(never)]
fn dim_mismatch(expected: impl Into<String>, actual: usize) -> FullposError {
    FullposError::DimensionMismatch {
        expected: expected.into(),
        actual: actual.to_string(),
    }
}

/// Public borrowed per-field `f32`/`f64` slice view accepted by non-generic streaming
/// accumulator chunk update entrypoints.
pub type FloatSliceIn<'a> = fullpos_core::FloatSliceRef<'a>;

/// Zero-copy monomorphized `f32`/`f64` slice wrapper for column and weather kernels.
#[derive(Clone, Copy)]
pub(crate) enum FloatSlice<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
}

impl<'a> From<FloatSliceIn<'a>> for FloatSlice<'a> {
    #[inline(always)]
    fn from(slice: FloatSliceIn<'a>) -> Self {
        match slice {
            FloatSliceIn::F32(s) => Self::F32(s),
            FloatSliceIn::F64(s) => Self::F64(s),
        }
    }
}

impl<'a> FloatSlice<'a> {
    #[inline]
    pub(crate) fn from_slice<T: FullposFloat>(slice: &'a [T]) -> Self {
        Self::from(T::as_float_slice(slice))
    }

    #[inline(always)]
    pub(crate) fn is_f64(self) -> bool {
        matches!(self, Self::F64(_))
    }

    #[inline(always)]
    pub(crate) fn len(self) -> usize {
        match self {
            Self::F32(s) => s.len(),
            Self::F64(s) => s.len(),
        }
    }

    #[inline(always)]
    pub(crate) fn get_f64(self, idx: usize) -> f64 {
        match self {
            Self::F32(s) => f64::from(s[idx]),
            Self::F64(s) => s[idx],
        }
    }

    #[inline]
    pub(crate) fn read_slice_f64<'b, const N: usize>(
        self,
        start: usize,
        len: usize,
        buf: &'b mut StackScratchBuf<N>,
    ) -> &'b [f64]
    where
        'a: 'b,
    {
        match self {
            Self::F64(s) => &s[start..start + len],
            Self::F32(s) => {
                let dst = buf.as_mut_slice(len);
                for (d, &v) in dst.iter_mut().zip(&s[start..start + len]) {
                    *d = f64::from(v);
                }
                dst
            }
        }
    }

    #[inline]
    pub(crate) fn read_4cols_f64<'b, const N: usize>(
        self,
        off0: usize,
        nlev: usize,
        buf: &'b mut StackScratchBuf<N>,
    ) -> (&'b [f64], &'b [f64], &'b [f64], &'b [f64])
    where
        'a: 'b,
    {
        match self {
            Self::F64(s) => (
                &s[off0..off0 + nlev],
                &s[off0 + nlev..off0 + 2 * nlev],
                &s[off0 + 2 * nlev..off0 + 3 * nlev],
                &s[off0 + 3 * nlev..off0 + 4 * nlev],
            ),
            Self::F32(s) => {
                let total = 4 * nlev;
                let dst = buf.as_mut_slice(total);
                for (d, &v) in dst.iter_mut().zip(&s[off0..off0 + total]) {
                    *d = f64::from(v);
                }
                let (c0, rest) = dst.split_at(nlev);
                let (c1, rest) = rest.split_at(nlev);
                let (c2, c3) = rest.split_at(nlev);
                (c0, c1, c2, c3)
            }
        }
    }

    #[inline]
    pub(crate) fn gather_nd_tile(
        self,
        o: usize,
        col_start: usize,
        tile_cols: usize,
        p_nlev: usize,
        n_inner: usize,
        dst: &mut [f64],
    ) {
        let p_base = o * p_nlev * n_inner + col_start;
        match self {
            Self::F64(s) => {
                for k in 0..p_nlev {
                    let row = &s[p_base + k * n_inner..p_base + k * n_inner + tile_cols];
                    for (lj, &val) in row.iter().enumerate() {
                        dst[lj * p_nlev + k] = val;
                    }
                }
            }
            Self::F32(s) => {
                for k in 0..p_nlev {
                    let row = &s[p_base + k * n_inner..p_base + k * n_inner + tile_cols];
                    for (lj, &val) in row.iter().enumerate() {
                        dst[lj * p_nlev + k] = f64::from(val);
                    }
                }
            }
        }
    }

    #[inline]
    pub(crate) fn copy_strided_row(
        self,
        start: usize,
        tile_len: usize,
        nlev: usize,
        dst: &mut [f64],
        k: usize,
    ) {
        match self {
            Self::F64(s) => {
                for (lj, &val) in s[start..start + tile_len].iter().enumerate() {
                    dst[lj * nlev + k] = val;
                }
            }
            Self::F32(s) => {
                for (lj, &val) in s[start..start + tile_len].iter().enumerate() {
                    dst[lj * nlev + k] = f64::from(val);
                }
            }
        }
    }

    #[inline]
    pub(crate) fn copy_col(self, start: usize, nlev: usize, dst: &mut [f64]) {
        match self {
            Self::F64(s) => dst[..nlev].copy_from_slice(&s[start..start + nlev]),
            Self::F32(s) => {
                for (d, &val) in dst[..nlev].iter_mut().zip(&s[start..start + nlev]) {
                    *d = f64::from(val);
                }
            }
        }
    }
}

/// Validate `(n_outer, nlev, n_inner)` strided dimensions and return total column count `ncol`.
pub(crate) fn validate_strided_dims(
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    values_len: usize,
    label: &str,
) -> Result<usize> {
    if nlev == 0 {
        return Err(invalid_arg(format!(
            "{label}: vertical level count nlev must be positive, got nlev={nlev}"
        )));
    }
    let ncol = n_outer
        .checked_mul(n_inner)
        .ok_or_else(|| invalid_arg(format!("{label}: column count overflow")))?;
    let expected = ncol
        .checked_mul(nlev)
        .ok_or_else(|| invalid_arg(format!("{label}: values length overflow")))?;
    if values_len != expected {
        return Err(dim_mismatch(expected.to_string(), values_len));
    }
    Ok(ncol)
}

#[inline(always)]
pub(crate) fn bound_is_none(b: BoundSpec<'_>) -> bool {
    matches!(b, BoundSpec::None)
}

#[inline(always)]
pub(crate) fn bound_get(b: BoundSpec<'_>, col: usize) -> Option<f64> {
    match b {
        BoundSpec::None => None,
        BoundSpec::Scalar(v) => Some(v),
        BoundSpec::PerColumn(s) => Some(s[col]),
    }
}

/// Validate that a pressure [`BoundSpec`] has matching length (if per-column) and no negative finite values.
pub(crate) fn validate_nonneg_bound(bound: BoundSpec<'_>, ncol: usize, label: &str) -> Result<()> {
    match bound {
        BoundSpec::None => Ok(()),
        BoundSpec::Scalar(v) => {
            if v.is_finite() && v < 0.0 {
                return Err(invalid_arg(format!(
                    "{label}: pressure bound must be non-negative, got {v}"
                )));
            }
            Ok(())
        }
        BoundSpec::PerColumn(s) => {
            if s.len() != ncol {
                return Err(dim_mismatch(format!("{label} len {ncol}"), s.len()));
            }
            for (j, &v) in s.iter().enumerate() {
                if v.is_finite() && v < 0.0 {
                    return Err(invalid_arg(format!(
                        "{label}: pressure bound must be non-negative at column {j}, got {v}"
                    )));
                }
            }
            Ok(())
        }
    }
}

/// Validate `(p_top, p_bottom)` pressure bounds individually and verify `p_top <= p_bottom` per column.
pub(crate) fn validate_bound_pair(
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    ncol: usize,
) -> Result<()> {
    validate_nonneg_bound(p_top, ncol, "p_top")?;
    validate_nonneg_bound(p_bottom, ncol, "p_bottom")?;
    match (p_top, p_bottom) {
        (BoundSpec::Scalar(t), BoundSpec::Scalar(b)) => {
            if t.is_finite() && b.is_finite() && t > b {
                return Err(invalid_arg(format!(
                    "p_top ({t}) must be <= p_bottom ({b})"
                )));
            }
        }
        (BoundSpec::None, _) | (_, BoundSpec::None) => {}
        _ => {
            for j in 0..ncol {
                if let (Some(t), Some(b)) = (bound_get(p_top, j), bound_get(p_bottom, j)) {
                    if t.is_finite() && b.is_finite() && t > b {
                        return Err(invalid_arg(format!(
                            "p_top ({t}) must be <= p_bottom ({b}) at column {j}"
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}

/// Compute `(ps_min, ps_max)` over finite positive surface pressures alongside whether any
/// column is masked (`NaN`, non-finite, or `<= 0.0`), returning `None` for the range when
/// every column is masked.
pub(crate) fn finite_positive_surface_pressure_range(
    ps: &[f64],
    ncol: usize,
) -> Result<(Option<(f64, f64)>, bool)> {
    if ps.len() != ncol {
        return Err(dim_mismatch(
            format!("surface_pressure len {ncol}"),
            ps.len(),
        ));
    }
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    let mut has_invalid = false;
    for &p in ps {
        if p > 0.0 && p < f64::INFINITY {
            if p < lo {
                lo = p;
            }
            if p > hi {
                hi = p;
            }
        } else {
            has_invalid = true;
        }
    }
    let range = if lo <= hi { Some((lo, hi)) } else { None };
    Ok((range, has_invalid))
}

/// Validate `ps.len() == ncol`, positivity/finiteness, and return `(ps_min, ps_max)`.
pub(crate) fn validate_surface_pressures(ps: &[f64], ncol: usize) -> Result<(f64, f64)> {
    if ps.len() != ncol {
        return Err(dim_mismatch(
            format!("surface_pressure len {ncol}"),
            ps.len(),
        ));
    }
    let mut ps_min = f64::INFINITY;
    let mut ps_max = 0.0_f64;
    for (j, &p) in ps.iter().enumerate() {
        if !p.is_finite() || p <= 0.0 {
            return Err(invalid_arg(format!(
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
    Ok((ps_min, ps_max))
}

/// Validate an empty (`ncol == 0`) hybrid coordinate specification.
pub(crate) fn validate_coord_empty_hybrid(
    ak_len: usize,
    bk_len: usize,
    ps_len: usize,
    nlev: usize,
) -> Result<()> {
    if ak_len != nlev + 1 || bk_len != nlev + 1 {
        return Err(FullposError::DimensionMismatch {
            expected: format!("ak/bk len {}", nlev + 1),
            actual: format!("ak={ak_len}, bk={bk_len}"),
        });
    }
    if ps_len != 0 {
        return Err(dim_mismatch("ps len 0", ps_len));
    }
    Ok(())
}

/// Validate an empty (`ncol == 0`) half-level pressure coordinate specification.
pub(crate) fn validate_coord_empty_half(
    p_len: usize,
    is_1d: bool,
    ps_len: Option<usize>,
    nlev: usize,
) -> Result<()> {
    let expected = if is_1d { nlev + 1 } else { 0 };
    if p_len != expected {
        return Err(dim_mismatch(format!("p_half len {expected}"), p_len));
    }
    if let Some(ps_l) = ps_len {
        if ps_l != 0 {
            return Err(dim_mismatch("ps len 0", ps_l));
        }
    }
    Ok(())
}

/// Validate an empty (`ncol == 0`) full-level pressure coordinate specification.
pub(crate) fn validate_coord_empty_full(
    p_len: usize,
    is_1d: bool,
    ps_len: Option<usize>,
    nlev: usize,
) -> Result<()> {
    let expected = if is_1d { nlev } else { 0 };
    if p_len != expected {
        return Err(dim_mismatch(format!("p_full len {expected}"), p_len));
    }
    if let Some(ps_l) = ps_len {
        if ps_l != 0 {
            return Err(dim_mismatch("ps len 0", ps_l));
        }
    }
    Ok(())
}

/// Validated hybrid-coordinate layer thickness coefficients `(da, db)` and direction.
#[derive(Debug, Clone)]
pub(crate) struct HybridGeomCore {
    pub(crate) da: Vec<f64>,
    pub(crate) db: Vec<f64>,
    pub(crate) reversed: bool,
    pub(crate) ps_min: f64,
    pub(crate) ps_max: f64,
}

/// Precomputed pure-pressure top-level prefix tables (`bk[k] == bk[k + 1] == 0`) for hybrid grids.
#[derive(Debug, Clone)]
pub(crate) struct HybridPrefixTables {
    pub(crate) has_zero_top: bool,
    pub(crate) n_pure_p: usize,
    pub(crate) prefix_dp: Vec<f64>,
    pub(crate) prefix_lnpr: Vec<f64>,
    pub(crate) prefix_alph: Vec<f64>,
}

/// Validate hybrid `(ak, bk)` lengths against `nlev + 1` and verify all coefficients are finite.
pub(crate) fn validate_hybrid_coeffs(ak: &[f64], bk: &[f64], nlev: usize) -> Result<()> {
    if ak.len() != nlev + 1 || bk.len() != nlev + 1 {
        return Err(FullposError::DimensionMismatch {
            expected: format!("ak/bk len {}", nlev + 1),
            actual: format!("ak={}, bk={}", ak.len(), bk.len()),
        });
    }
    for (k, (&a, &b)) in ak.iter().zip(bk.iter()).enumerate() {
        if !a.is_finite() || !b.is_finite() {
            return Err(invalid_arg(format!(
                "non-finite hybrid coefficient at half level {k} (a={a}, b={b})"
            )));
        }
    }
    Ok(())
}

/// Validate hybrid half-level pressure strict monotonicity across `[ps_min, ps_max]`
/// and return `true` when levels are ordered bottom-up (descending pressure).
pub(crate) fn validate_hybrid_monotonicity_range(
    ak: &[f64],
    bk: &[f64],
    nlev: usize,
    ps_min: f64,
    ps_max: f64,
) -> Result<bool> {
    let check_at = |p_s: f64| -> Result<bool> {
        let first = ak[0] + bk[0] * p_s;
        let last = ak[nlev] + bk[nlev] * p_s;
        if !first.is_finite() || !last.is_finite() || first < 0.0 || last < 0.0 {
            return Err(invalid_arg(
                "hybrid half-level pressures must be finite and non-negative",
            ));
        }
        if last > first {
            let mut prev = first;
            for k in 1..=nlev {
                let v = ak[k] + bk[k] * p_s;
                if !v.is_finite() || v <= prev {
                    return Err(invalid_arg(format!(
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
                    return Err(invalid_arg(format!(
                        "hybrid half-level pressures must be strictly monotonic (index {k}: {prev} -> {v})"
                    )));
                }
                prev = v;
            }
            Ok(true)
        } else {
            Err(invalid_arg(format!(
                "hybrid half-level pressures must be strictly monotonic (endpoints equal: {first})"
            )))
        }
    };

    let rev_min = check_at(ps_min)?;
    let rev_max = check_at(ps_max)?;
    if rev_min != rev_max {
        return Err(invalid_arg(format!(
            "hybrid half-level ordering reverses across surface pressure range [{ps_min}, {ps_max}]"
        )));
    }
    Ok(rev_min)
}

/// Validated hybrid-coordinate metadata for streaming constructors.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ValidatedHybridGrid {
    pub(crate) nlev: usize,
    pub(crate) ncol: usize,
    pub(crate) reversed: bool,
    pub(crate) ps_min: f64,
    pub(crate) ps_max: f64,
    pub(crate) has_invalid_ps: bool,
}

/// Validate a streaming `top_pressure_pa` cutoff (must be finite and non-negative).
pub(crate) fn validate_top_pressure_pa(top_pressure_pa: f64) -> Result<()> {
    if !top_pressure_pa.is_finite() || top_pressure_pa < 0.0 {
        return Err(invalid_arg(format!(
            "top_pressure_pa must be non-negative and finite, got {top_pressure_pa}"
        )));
    }
    Ok(())
}

/// Validate hybrid `(ak, bk, ps)` for streaming constructors across both non-empty and
/// zero-column (`ncol == 0`) inputs.
///
/// Always checks `validate_hybrid_ab(ak, bk, min_nlev)`, `validate_hybrid_coeffs(ak, bk, nlev)`,
/// and `validate_hybrid_monotonicity_range` — using standard sea-level pressure
/// `(101_325.0, 101_325.0)` Pa when `ncol == 0` (or when `tolerant_ps` is true and every column
/// is masked).
pub(crate) fn validate_hybrid_stream_grid(
    ak: &[f64],
    bk: &[f64],
    ps: &[f64],
    min_nlev: usize,
    tolerant_ps: bool,
    allow_reversed: bool,
) -> Result<ValidatedHybridGrid> {
    let nlev = crate::hydrostatic::validate_hybrid_ab(ak, bk, min_nlev)?;
    validate_hybrid_coeffs(ak, bk, nlev)?;
    let ncol = ps.len();
    let ((ps_min, ps_max), has_invalid_ps) = if ncol == 0 {
        ((101_325.0, 101_325.0), false)
    } else if tolerant_ps {
        tolerant_surface_pressure_bounds(ps, ncol)?
    } else {
        (validate_surface_pressures(ps, ncol)?, false)
    };
    let reversed = validate_hybrid_monotonicity_range(ak, bk, nlev, ps_min, ps_max)?;
    if reversed && !allow_reversed {
        return Err(invalid_arg(
            "hybrid coefficients (ak, bk) must be ordered top-to-bottom (increasing pressure)",
        ));
    }
    Ok(ValidatedHybridGrid {
        nlev,
        ncol,
        reversed,
        ps_min,
        ps_max,
        has_invalid_ps,
    })
}

fn build_hybrid_da_db(ak: &[f64], bk: &[f64], nlev: usize, reversed: bool) -> (Vec<f64>, Vec<f64>) {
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
    (da, db)
}

fn build_hybrid_geom_core(
    ak: &[f64],
    bk: &[f64],
    nlev: usize,
    ps_min: f64,
    ps_max: f64,
) -> Result<HybridGeomCore> {
    let reversed = validate_hybrid_monotonicity_range(ak, bk, nlev, ps_min, ps_max)?;
    let (da, db) = build_hybrid_da_db(ak, bk, nlev, reversed);

    Ok(HybridGeomCore {
        da,
        db,
        reversed,
        ps_min,
        ps_max,
    })
}

fn prepare_hybrid_geom_validated(
    ak: &[f64],
    bk: &[f64],
    nlev: usize,
    ps: &[f64],
    ncol: usize,
) -> Result<HybridGeomCore> {
    let (ps_min, ps_max) = validate_surface_pressures(ps, ncol)?;
    build_hybrid_geom_core(ak, bk, nlev, ps_min, ps_max)
}

/// Compute `(ps_min, ps_max)` over finite positive surface pressures, falling back to
/// `(101_325.0, 101_325.0)` when every column is masked (`NaN`, non-finite, or `<= 0.0`),
/// alongside whether any column is masked.
pub(crate) fn tolerant_surface_pressure_bounds(
    ps: &[f64],
    ncol: usize,
) -> Result<((f64, f64), bool)> {
    let (range, has_invalid) = finite_positive_surface_pressure_range(ps, ncol)?;
    Ok((range.unwrap_or((101_325.0, 101_325.0)), has_invalid))
}

fn prepare_hybrid_geom_tolerant(
    ak: &[f64],
    bk: &[f64],
    nlev: usize,
    ps: &[f64],
    ncol: usize,
) -> Result<(HybridGeomCore, bool)> {
    let ((ps_min, ps_max), has_invalid) = tolerant_surface_pressure_bounds(ps, ncol)?;
    Ok((
        build_hybrid_geom_core(ak, bk, nlev, ps_min, ps_max)?,
        has_invalid,
    ))
}

/// Validate hybrid `(ak, bk)`, tolerate masked (`NaN`, non-finite, or `<= 0.0`) surface
/// pressures via [`tolerant_surface_pressure_bounds`], check monotonicity, and build `(da, db)`.
pub(crate) fn prepare_hybrid_geom_tolerant_checked(
    ak: &[f64],
    bk: &[f64],
    nlev: usize,
    ps: &[f64],
    ncol: usize,
) -> Result<(HybridGeomCore, bool)> {
    validate_hybrid_coeffs(ak, bk, nlev)?;
    prepare_hybrid_geom_tolerant(ak, bk, nlev, ps, ncol)
}

/// Validate hybrid `(ak, bk, ps)`, check monotonicity across `[ps_min, ps_max]`, and build `(da, db)`.
pub(crate) fn prepare_hybrid_geom(
    ak: &[f64],
    bk: &[f64],
    nlev: usize,
    ps: &[f64],
    ncol: usize,
) -> Result<HybridGeomCore> {
    validate_hybrid_coeffs(ak, bk, nlev)?;
    prepare_hybrid_geom_validated(ak, bk, nlev, ps, ncol)
}

/// Precompute `has_zero_top` and pure-pressure top-level `(dp, lnpr, alph)` prefix tables.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_hybrid_prefix(
    ak: &[f64],
    bk: &[f64],
    nlev: usize,
    reversed: bool,
    ps_min: f64,
    ps_max: f64,
    top_pressure: f64,
    max_pure_p: usize,
) -> HybridPrefixTables {
    let top_idx = if !reversed { 0 } else { nlev };
    let has_zero_top = ak[top_idx] + bk[top_idx] * ps_min <= top_pressure
        || ak[top_idx] + bk[top_idx] * ps_max <= top_pressure;

    let mut n_pure_p = 0;
    let mut prefix_dp = Vec::new();
    let mut prefix_lnpr = Vec::new();
    let mut prefix_alph = Vec::new();
    let limit = max_pure_p.min(nlev);
    if !reversed {
        while n_pure_p < limit && bk[n_pure_p] == 0.0 && bk[n_pure_p + 1] == 0.0 {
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

    HybridPrefixTables {
        has_zero_top,
        n_pure_p,
        prefix_dp,
        prefix_lnpr,
        prefix_alph,
    }
}

/// Validate 1D half-level pressures and build `(p_lo, p_hi, dp, reversed)`.
pub(crate) fn build_1d_half_pressures<P: FullposFloat>(
    p_half: &[P],
    nlev: usize,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, bool)> {
    if p_half.len() != nlev + 1 {
        return Err(dim_mismatch(
            format!("p_half len {}", nlev + 1),
            p_half.len(),
        ));
    }
    let first = p_half[0].to_f64();
    let last = p_half[nlev].to_f64();
    if !first.is_finite() || !last.is_finite() || first < 0.0 || last < 0.0 {
        return Err(invalid_arg(
            "1D half-level pressures must be finite and non-negative",
        ));
    }
    let reversed = if last > first {
        false
    } else if last < first {
        true
    } else {
        return Err(invalid_arg(format!(
            "1D half-level pressures must be strictly monotonic (endpoints equal: {first})"
        )));
    };

    let mut prev = first;
    for (k, p) in p_half.iter().enumerate().skip(1) {
        let v = p.to_f64();
        if !v.is_finite() || v < 0.0 || (!reversed && v <= prev) || (reversed && v >= prev) {
            return Err(invalid_arg(format!(
                "1D half-level pressures must be strictly monotonic (index {k}: {prev} -> {v})"
            )));
        }
        prev = v;
    }

    let mut p_lo = Vec::with_capacity(nlev);
    let mut p_hi = Vec::with_capacity(nlev);
    let mut dp = Vec::with_capacity(nlev);
    for k in 0..nlev {
        let a = p_half[k].to_f64();
        let b = p_half[k + 1].to_f64();
        let (lo, hi) = if !reversed { (a, b) } else { (b, a) };
        p_lo.push(lo);
        p_hi.push(hi);
        dp.push(hi - lo);
    }

    Ok((p_lo, p_hi, dp, reversed))
}

/// Validate 1D full-level pressures, infer midpoint interfaces, and build `(p_lo, p_hi, dp, reversed)`.
pub(crate) fn build_1d_full_pressures<P: FullposFloat>(
    p_full: &[P],
    nlev: usize,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, bool)> {
    if p_full.len() != nlev {
        return Err(dim_mismatch(format!("p_full len {nlev}"), p_full.len()));
    }
    if nlev < 2 {
        return Err(invalid_arg(
            "1D full-level pressure grid requires at least 2 levels to infer midpoint interfaces; pass half_pressures explicitly for a single layer",
        ));
    }
    let first = p_full[0].to_f64();
    let last = p_full[nlev - 1].to_f64();
    if !first.is_finite() || !last.is_finite() || first < 0.0 || last < 0.0 {
        return Err(invalid_arg(
            "1D full-level pressures must be finite and non-negative",
        ));
    }
    let reversed = if last > first {
        false
    } else if last < first {
        true
    } else {
        return Err(invalid_arg(format!(
            "1D full-level pressures must be strictly monotonic (endpoints equal: {first})"
        )));
    };

    let mut asc = Vec::with_capacity(nlev);
    if !reversed {
        let mut prev = first;
        asc.push(first);
        for (k, p) in p_full.iter().enumerate().skip(1) {
            let v = p.to_f64();
            if !v.is_finite() || v <= prev {
                return Err(invalid_arg(format!(
                    "1D full-level pressures must be strictly monotonic (index {k}: {prev} -> {v})"
                )));
            }
            asc.push(v);
            prev = v;
        }
    } else {
        let mut prev = last;
        asc.push(last);
        for k in 1..nlev {
            let v = p_full[nlev - 1 - k].to_f64();
            if !v.is_finite() || v <= prev {
                return Err(invalid_arg(format!(
                    "1D full-level pressures must be strictly monotonic (index {}: {prev} -> {v})",
                    nlev - 1 - k
                )));
            }
            asc.push(v);
            prev = v;
        }
    }

    let mut edges_asc = Vec::with_capacity(nlev + 1);
    edges_asc.push(fmax_fast(0.0, asc[0] - 0.5 * (asc[1] - asc[0])));
    for k in 1..nlev {
        edges_asc.push(0.5 * (asc[k - 1] + asc[k]));
    }
    edges_asc.push(asc[nlev - 1] + 0.5 * (asc[nlev - 1] - asc[nlev - 2]));

    let mut p_lo = Vec::with_capacity(nlev);
    let mut p_hi = Vec::with_capacity(nlev);
    let mut dp = Vec::with_capacity(nlev);
    if !reversed {
        for k in 0..nlev {
            let lo = edges_asc[k];
            let hi = edges_asc[k + 1];
            p_lo.push(lo);
            p_hi.push(hi);
            dp.push(hi - lo);
        }
    } else {
        for k in 0..nlev {
            let idx = nlev - 1 - k;
            let lo = edges_asc[idx];
            let hi = edges_asc[idx + 1];
            p_lo.push(lo);
            p_hi.push(hi);
            dp.push(hi - lo);
        }
    }

    Ok((p_lo, p_hi, dp, reversed))
}

/// Precompute `O(nlev)` overlap weights for 1D pressure grids with uniform scalar bounds.
///
/// Returns `Some((eff_weights, active_range, scalar_bounds_nan))`, or `None` when
/// per-column `ps` / per-column bounds require per-column evaluation (or no bounds apply).
pub(crate) fn compute_1d_scalar_weights(
    p_lo: &[f64],
    p_hi: &[f64],
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    has_ps: bool,
) -> Option<(Vec<f64>, (usize, usize), bool)> {
    let nlev = p_lo.len();
    if has_ps
        || matches!(p_top, BoundSpec::PerColumn(_))
        || matches!(p_bottom, BoundSpec::PerColumn(_))
    {
        return None;
    }
    if bound_is_none(p_top) && bound_is_none(p_bottom) {
        return None;
    }
    let et = match p_top {
        BoundSpec::Scalar(v) => v,
        BoundSpec::None => 0.0,
        BoundSpec::PerColumn(_) => unreachable!(),
    };
    let eb = match p_bottom {
        BoundSpec::Scalar(v) => v,
        BoundSpec::None => f64::INFINITY,
        BoundSpec::PerColumn(_) => unreachable!(),
    };
    if !et.is_finite() || (matches!(p_bottom, BoundSpec::Scalar(_)) && !eb.is_finite()) {
        return Some((vec![f64::NAN; nlev], (0, 0), true));
    }
    let mut eff_w = Vec::with_capacity(nlev);
    let mut first_active = nlev;
    let mut last_active = 0;
    for k in 0..nlev {
        let w = layer_overlap(p_lo[k], p_hi[k], et, eb);
        if w > 0.0 {
            if first_active == nlev {
                first_active = k;
            }
            last_active = k + 1;
        }
        eff_w.push(w);
    }
    let active_range = if first_active < last_active {
        (first_active, last_active)
    } else {
        (0, 0)
    };
    Some((eff_w, active_range, false))
}

/// Classification of a single column's N-D pressure levels after finite/monotonicity inspection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum NdColStatus {
    AllValid { reversed: bool },
    HasMaskedLayers { reversed: bool },
    AllMasked,
}

/// Reusable per-worker scratch buffers for N-D per-column pressure interface preparation.
pub(crate) struct NdPressureScratch {
    pub(crate) p_lo: Vec<f64>,
    pub(crate) p_hi: Vec<f64>,
    pub(crate) dp: Vec<f64>,
    pub(crate) fin_idx: Vec<usize>,
    pub(crate) fin_val: Vec<f64>,
    pub(crate) edges: Vec<f64>,
}

impl NdPressureScratch {
    pub(crate) fn new(nlev: usize) -> Self {
        Self {
            p_lo: vec![0.0_f64; nlev],
            p_hi: vec![0.0_f64; nlev],
            dp: vec![0.0_f64; nlev],
            fin_idx: Vec::with_capacity(nlev),
            fin_val: Vec::with_capacity(nlev),
            edges: Vec::with_capacity(nlev + 1),
        }
    }
}

/// Detect orientation from first and last finite elements in `vals`, validate strict
/// monotonicity of all finite elements, and return `(reversed, first_fin, last_fin, all_finite)`.
#[inline]
pub(crate) fn detect_nd_orientation<P: FullposFloat>(
    vals: &[P],
    label: &str,
) -> Result<Option<(bool, usize, usize, bool)>> {
    let n = vals.len();
    let mut first: Option<(usize, f64)> = None;
    let mut last: Option<(usize, f64)> = None;
    let mut fin_count = 0usize;
    for (k, p) in vals.iter().enumerate() {
        let v = p.to_f64();
        if v.is_finite() {
            if v < 0.0 {
                return Err(invalid_arg(format!(
                    "{label}: pressure must be non-negative, got {v} at index {k}"
                )));
            }
            if first.is_none() {
                first = Some((k, v));
            }
            last = Some((k, v));
            fin_count += 1;
        }
    }
    let (Some((i0, v0)), Some((i1, v1))) = (first, last) else {
        return Ok(None);
    };
    if i0 == i1 {
        return Ok(Some((false, i0, i1, false)));
    }
    let reversed = if v1 > v0 {
        false
    } else if v1 < v0 {
        true
    } else {
        return Err(invalid_arg(format!(
            "{label}: pressures must be strictly monotonic (finite endpoints equal: {v0})"
        )));
    };
    let mut prev = v0;
    for (offset, p) in vals[i0 + 1..=i1].iter().enumerate() {
        let k = i0 + 1 + offset;
        let v = p.to_f64();
        if v.is_finite() {
            if (!reversed && v <= prev) || (reversed && v >= prev) {
                return Err(invalid_arg(format!(
                    "{label}: pressures must be strictly monotonic (index {k}: {prev} -> {v})"
                )));
            }
            prev = v;
        }
    }
    Ok(Some((reversed, i0, i1, fin_count == n)))
}

/// Resolve per-column half-level pressure intervals `[p_lo, p_hi]` and `dp` into `scratch`.
pub(crate) fn prepare_nd_half_col<P: FullposFloat>(
    p_half_col: &[P],
    nlev: usize,
    skipna: bool,
    scratch: &mut NdPressureScratch,
) -> Result<NdColStatus> {
    debug_assert_eq!(p_half_col.len(), nlev + 1);
    let f0 = p_half_col[0].to_f64();
    let fl = p_half_col[nlev].to_f64();
    if f0.is_finite() && fl.is_finite() && f0 >= 0.0 && fl >= 0.0 && f0 != fl {
        let reversed = fl < f0;
        let mut prev = f0;
        let mut all_ok = true;
        for (k, p) in p_half_col[1..=nlev].iter().enumerate() {
            let b = p.to_f64();
            if !b.is_finite() || b < 0.0 {
                all_ok = false;
                break;
            }
            if (!reversed && b <= prev) || (reversed && b >= prev) {
                return Err(invalid_arg(format!(
                    "p_half: half-level pressures must be strictly monotonic (index {}: {prev} -> {b})",
                    k + 1
                )));
            }
            let (lo, hi) = if !reversed { (prev, b) } else { (b, prev) };
            scratch.p_lo[k] = lo;
            scratch.p_hi[k] = hi;
            scratch.dp[k] = hi - lo;
            prev = b;
        }
        if all_ok {
            return Ok(NdColStatus::AllValid { reversed });
        }
    }

    let Some((reversed, i0, i1, all_finite)) = detect_nd_orientation(p_half_col, "p_half")? else {
        return Ok(NdColStatus::AllMasked);
    };
    if i0 == i1 || (!all_finite && !skipna) {
        return Ok(NdColStatus::AllMasked);
    }

    let mut any_valid = false;
    for k in 0..nlev {
        let a = p_half_col[k].to_f64();
        let b = p_half_col[k + 1].to_f64();
        if a.is_finite() && b.is_finite() {
            let (lo, hi) = if !reversed { (a, b) } else { (b, a) };
            scratch.p_lo[k] = lo;
            scratch.p_hi[k] = hi;
            scratch.dp[k] = hi - lo;
            any_valid = true;
        } else {
            scratch.p_lo[k] = f64::NAN;
            scratch.p_hi[k] = f64::NAN;
            scratch.dp[k] = f64::NAN;
        }
    }
    if !any_valid {
        Ok(NdColStatus::AllMasked)
    } else if all_finite {
        Ok(NdColStatus::AllValid { reversed })
    } else {
        Ok(NdColStatus::HasMaskedLayers { reversed })
    }
}

/// Resolve per-column full-level pressure midpoint intervals `[p_lo, p_hi]` and `dp` into `scratch`.
pub(crate) fn prepare_nd_full_col<P: FullposFloat>(
    p_full_col: &[P],
    nlev: usize,
    skipna: bool,
    scratch: &mut NdPressureScratch,
) -> Result<NdColStatus> {
    debug_assert_eq!(p_full_col.len(), nlev);
    if nlev < 2 {
        return Err(invalid_arg(
            "p_full: full-level pressure grid requires at least 2 levels; pass half_pressures explicitly for a single layer",
        ));
    }

    let f0 = p_full_col[0].to_f64();
    let fl = p_full_col[nlev - 1].to_f64();
    if f0.is_finite() && fl.is_finite() && f0 >= 0.0 && fl >= 0.0 && f0 != fl {
        let reversed = fl < f0;
        let mut prev = f0;
        let mut all_ok = true;
        scratch.fin_val.clear();
        scratch.fin_val.push(f0);
        for (k, p) in p_full_col.iter().enumerate().skip(1) {
            let v = p.to_f64();
            if !v.is_finite() || v < 0.0 {
                all_ok = false;
                break;
            }
            if (!reversed && v <= prev) || (reversed && v >= prev) {
                return Err(invalid_arg(format!(
                    "p_full: pressures must be strictly monotonic (index {k}: {prev} -> {v})"
                )));
            }
            scratch.fin_val.push(v);
            prev = v;
        }
        if all_ok {
            if !reversed {
                let mut lo = fmax_fast(
                    0.0,
                    scratch.fin_val[0] - 0.5 * (scratch.fin_val[1] - scratch.fin_val[0]),
                );
                for k in 0..nlev {
                    let hi = if k + 1 < nlev {
                        0.5 * (scratch.fin_val[k] + scratch.fin_val[k + 1])
                    } else {
                        scratch.fin_val[nlev - 1]
                            + 0.5 * (scratch.fin_val[nlev - 1] - scratch.fin_val[nlev - 2])
                    };
                    scratch.p_lo[k] = lo;
                    scratch.p_hi[k] = hi;
                    scratch.dp[k] = hi - lo;
                    lo = hi;
                }
            } else {
                let mut hi = scratch.fin_val[0] + 0.5 * (scratch.fin_val[0] - scratch.fin_val[1]);
                for k in 0..nlev {
                    let lo = if k + 1 < nlev {
                        0.5 * (scratch.fin_val[k] + scratch.fin_val[k + 1])
                    } else {
                        fmax_fast(
                            0.0,
                            scratch.fin_val[nlev - 1]
                                - 0.5 * (scratch.fin_val[nlev - 2] - scratch.fin_val[nlev - 1]),
                        )
                    };
                    scratch.p_lo[k] = lo;
                    scratch.p_hi[k] = hi;
                    scratch.dp[k] = hi - lo;
                    hi = lo;
                }
            }
            return Ok(NdColStatus::AllValid { reversed });
        }
    }

    let Some((reversed, i0, i1, all_finite)) = detect_nd_orientation(p_full_col, "p_full")? else {
        return Ok(NdColStatus::AllMasked);
    };
    if i0 == i1 || (!all_finite && !skipna) {
        return Ok(NdColStatus::AllMasked);
    }

    scratch.fin_idx.clear();
    scratch.fin_val.clear();
    if !reversed {
        for (offset, p) in p_full_col[i0..=i1].iter().enumerate() {
            let v = p.to_f64();
            if v.is_finite() {
                scratch.fin_idx.push(i0 + offset);
                scratch.fin_val.push(v);
            }
        }
    } else {
        for k in (i0..=i1).rev() {
            let v = p_full_col[k].to_f64();
            if v.is_finite() {
                scratch.fin_idx.push(k);
                scratch.fin_val.push(v);
            }
        }
    }
    let nf = scratch.fin_val.len();
    if nf < 2 {
        return Ok(NdColStatus::AllMasked);
    }

    scratch.p_lo.fill(f64::NAN);
    scratch.p_hi.fill(f64::NAN);
    scratch.dp.fill(f64::NAN);

    scratch.edges.clear();
    scratch.edges.push(fmax_fast(
        0.0,
        scratch.fin_val[0] - 0.5 * (scratch.fin_val[1] - scratch.fin_val[0]),
    ));
    for m in 1..nf {
        scratch
            .edges
            .push(0.5 * (scratch.fin_val[m - 1] + scratch.fin_val[m]));
    }
    scratch
        .edges
        .push(scratch.fin_val[nf - 1] + 0.5 * (scratch.fin_val[nf - 1] - scratch.fin_val[nf - 2]));

    for m in 0..nf {
        let orig_k = scratch.fin_idx[m];
        let lo = scratch.edges[m];
        let hi = scratch.edges[m + 1];
        scratch.p_lo[orig_k] = lo;
        scratch.p_hi[orig_k] = hi;
        scratch.dp[orig_k] = hi - lo;
    }

    Ok(NdColStatus::HasMaskedLayers { reversed })
}

/// Resolve per-column effective `(eff_top, eff_bot, effective_col_bot)` bounds.
#[inline(always)]
pub(crate) fn resolve_col_bounds(
    col_top: f64,
    col_bot: f64,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    ps: Option<f64>,
    extend_to_ps: bool,
    j: usize,
) -> Option<(f64, f64, f64)> {
    let t = match bound_get(p_top, j) {
        Some(v) => {
            if !v.is_finite() {
                return None;
            }
            v
        }
        None => col_top,
    };
    let effective_col_bot = match ps {
        Some(p_s) => {
            if !p_s.is_finite() {
                return None;
            }
            if extend_to_ps && p_s > col_bot {
                p_s
            } else {
                fmin_fast(col_bot, p_s)
            }
        }
        None => col_bot,
    };
    let b = match bound_get(p_bottom, j) {
        Some(v) => {
            if !v.is_finite() {
                return None;
            }
            fmin_fast(v, effective_col_bot)
        }
        None => effective_col_bot,
    };
    Some((fmax_fast(t, col_top), b, effective_col_bot))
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
    has_invalid_ps: bool,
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
        Self::new_hybrid_impl(ak, bk, ps, phis, constants, false)
    }

    /// Create a hybrid-coordinate [`HydrostaticStreamState`] that tolerates masked (`NaN` or
    /// nonpositive) surface pressures, validating hybrid monotonicity across finite positive
    /// columns (or standard sea-level pressure when every column is masked).
    pub(crate) fn new_hybrid_tolerant(
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        phis: Option<&[f64]>,
        constants: ThermodynamicConstants,
    ) -> Result<Self> {
        Self::new_hybrid_impl(ak, bk, ps, phis, constants, true)
    }

    fn new_hybrid_impl(
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        phis: Option<&[f64]>,
        constants: ThermodynamicConstants,
        tolerant_ps: bool,
    ) -> Result<Self> {
        constants.validate()?;
        let grid = validate_hybrid_stream_grid(ak, bk, ps, 1, tolerant_ps, true)?;
        let nlev = grid.nlev;
        let ncol = grid.ncol;
        if let Some(p0) = phis {
            if p0.len() != ncol {
                return Err(dim_mismatch(format!("phis len {ncol}"), p0.len()));
            }
        }
        let top_pressure = constants.effective_top_pressure();
        let cursor_k = if grid.reversed { 0 } else { nlev };
        if ncol == 0 {
            let top_idx = if !grid.reversed { 0 } else { nlev };
            let has_zero_top = ak[top_idx] + bk[top_idx] * grid.ps_min <= top_pressure;
            return Ok(Self {
                ncol: 0,
                nlev,
                cursor_k,
                reversed: grid.reversed,
                has_zero_top,
                is_hybrid: true,
                has_invalid_ps: false,
                ak: ak.to_vec(),
                bk: bk.to_vec(),
                da: vec![0.0; nlev],
                db: vec![0.0; nlev],
                ps: Vec::new(),
                phis: Vec::new(),
                phi_half: Vec::new(),
                n_pure_p: 0,
                prefix_dp: Vec::new(),
                prefix_lnpr: Vec::new(),
                prefix_alph: Vec::new(),
                constants,
            });
        }

        let (da, db) = build_hybrid_da_db(ak, bk, nlev, grid.reversed);
        let prefix = prepare_hybrid_prefix(
            ak,
            bk,
            nlev,
            grid.reversed,
            grid.ps_min,
            grid.ps_max,
            top_pressure,
            nlev,
        );

        let phis_vec = match phis {
            Some(p0) => p0.to_vec(),
            None => vec![0.0_f64; ncol],
        };
        let phi_half = phis_vec.clone();

        Ok(Self {
            ncol,
            nlev,
            cursor_k,
            reversed: grid.reversed,
            has_zero_top: prefix.has_zero_top,
            is_hybrid: true,
            has_invalid_ps: grid.has_invalid_ps,
            ak: ak.to_vec(),
            bk: bk.to_vec(),
            da,
            db,
            ps: ps.to_vec(),
            phis: phis_vec,
            phi_half,
            n_pure_p: prefix.n_pure_p,
            prefix_dp: prefix.prefix_dp,
            prefix_lnpr: prefix.prefix_lnpr,
            prefix_alph: prefix.prefix_alph,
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
            has_invalid_ps: false,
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
    pub(crate) fn has_invalid_ps(&self) -> bool {
        self.has_invalid_ps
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

    #[allow(clippy::too_many_arguments)]
    fn validate_chunk_inputs<T: FullposFloat>(
        &self,
        k_start: usize,
        k_stop: usize,
        t_chunk: &[T],
        q_chunk: Option<&[T]>,
        n_outer: usize,
        n_inner: usize,
        phi_full_out: &Option<&mut [f64]>,
    ) -> Result<(usize, usize)> {
        self.validate_chunk_range(k_start, k_stop)?;
        let chunk_levels = k_stop - k_start;
        let expected_ncol = n_outer
            .checked_mul(n_inner)
            .ok_or_else(|| invalid_arg("HydrostaticStreamState column overflow"))?;
        if expected_ncol != self.ncol {
            return Err(dim_mismatch(format!("ncol {}", self.ncol), expected_ncol));
        }
        let expected_len = expected_ncol
            .checked_mul(chunk_levels)
            .ok_or_else(|| invalid_arg("HydrostaticStreamState chunk overflow"))?;
        if t_chunk.len() != expected_len {
            return Err(dim_mismatch(
                format!("t_chunk len {expected_len}"),
                t_chunk.len(),
            ));
        }
        if let Some(q_s) = q_chunk {
            if q_s.len() != expected_len {
                return Err(dim_mismatch(
                    format!("q_chunk len {expected_len}"),
                    q_s.len(),
                ));
            }
        }
        if let Some(ref p_out) = phi_full_out {
            if p_out.len() != expected_len {
                return Err(dim_mismatch(
                    format!("phi_full_out len {expected_len}"),
                    p_out.len(),
                ));
            }
        }
        Ok((expected_ncol, chunk_levels))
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
            return Err(invalid_arg(
                "advance_hybrid_chunk called on pressure-mode HydrostaticStreamState",
            ));
        }
        self.validate_chunk_inputs(
            k_start,
            k_stop,
            t_chunk,
            q_chunk,
            n_outer,
            n_inner,
            &phi_full_out,
        )?;
        if self.ncol == 0 {
            self.cursor_k = if self.reversed { k_stop } else { k_start };
            return Ok(());
        }

        let thermo = resolve_custom_thermo(Some(&self.constants))?;
        self.advance_hybrid_chunk_impl(
            k_start,
            k_stop,
            t_chunk,
            q_chunk,
            n_outer,
            n_inner,
            phi_full_out,
            &thermo,
        );
        self.cursor_k = if self.reversed { k_stop } else { k_start };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn advance_hybrid_chunk_impl<T: FullposFloat>(
        &mut self,
        k_start: usize,
        k_stop: usize,
        t_chunk: &[T],
        q_chunk: Option<&[T]>,
        n_outer: usize,
        n_inner: usize,
        phi_full_out: Option<&mut [f64]>,
        thermo: &CustomThermo,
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
        let top_pressure = thermo.top_pressure();
        let stream_tile = fullpos_core::runtime_config::stream_tile_cols();

        if n_inner == 1 {
            let run_tile =
                |col_start: usize, phi_tile: &mut [f64], out_tile: Option<&mut [f64]>| {
                    run_col_tile_1d(
                        col_start,
                        phi_tile,
                        out_tile,
                        chunk_levels,
                        reversed,
                        t_chunk,
                        q_chunk,
                        &thermo,
                        |j, lk| {
                            let k_glob = k_start + lk;
                            if !reversed && k_glob < n_pure_p {
                                (prefix_lnpr[k_glob], prefix_alph[k_glob])
                            } else {
                                let ps_j = ps[j];
                                let p0 = ak[k_glob] + bk[k_glob] * ps_j;
                                let p1 = ak[k_glob + 1] + bk[k_glob + 1] * ps_j;
                                let (pt, pb) = if !reversed { (p0, p1) } else { (p1, p0) };
                                let is_top = if !reversed {
                                    k_glob == 0
                                } else {
                                    k_glob == nlev - 1
                                };
                                eval_gphpre_layer_fast(pt, pb, is_top, has_zero_top, top_pressure)
                            }
                        },
                    );
                };
            dispatch_phi_tiles_1d(
                &mut self.phi_half,
                self.ncol,
                chunk_levels,
                stream_tile,
                phi_full_out,
                run_tile,
            );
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
                            let r_moist = if let Some(qr) = q_row {
                                thermo.r_moist(qr[lj].to_f64())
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
                            let r_moist = if let Some(qr) = q_row {
                                thermo.r_moist(qr[lj].to_f64())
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

        dispatch_phi_rows_strided(
            &mut self.phi_half,
            self.ncol,
            chunk_levels,
            n_outer,
            n_inner,
            stream_tile,
            phi_full_out,
            run_row_tile,
        );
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
            return Err(invalid_arg(
                "advance_pressure_chunk called on hybrid-mode HydrostaticStreamState",
            ));
        }
        let (expected_ncol, chunk_levels) = self.validate_chunk_inputs(
            k_start,
            k_stop,
            t_chunk,
            q_chunk,
            n_outer,
            n_inner,
            &phi_full_out,
        )?;
        let expected_p_len = if p_is_1d {
            chunk_levels + 1
        } else {
            expected_ncol * (chunk_levels + 1)
        };
        if p_half_chunk.len() != expected_p_len {
            return Err(dim_mismatch(
                format!("p_half_chunk len {expected_p_len}"),
                p_half_chunk.len(),
            ));
        }
        if self.ncol == 0 {
            self.cursor_k = if self.reversed { k_stop } else { k_start };
            return Ok(());
        }

        let thermo = resolve_custom_thermo(Some(&self.constants))?;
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
            &thermo,
        );
        self.cursor_k = if self.reversed { k_stop } else { k_start };
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn advance_pressure_chunk_impl<T: FullposFloat, P: FullposFloat>(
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
        thermo: &CustomThermo,
    ) {
        let chunk_levels = k_stop - k_start;
        let nlev = self.nlev;
        let reversed = self.reversed;
        let top_pressure = thermo.top_pressure();
        let stream_tile = fullpos_core::runtime_config::stream_tile_cols();

        if n_inner == 1 {
            let run_tile =
                |col_start: usize, phi_tile: &mut [f64], out_tile: Option<&mut [f64]>| {
                    run_col_tile_1d(
                        col_start,
                        phi_tile,
                        out_tile,
                        chunk_levels,
                        reversed,
                        t_chunk,
                        q_chunk,
                        &thermo,
                        |j, lk| {
                            let p_off = j * (chunk_levels + 1);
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
                            eval_gphpre_layer_fast(pt, pb, is_top, pt <= top_pressure, top_pressure)
                        },
                    );
                };
            dispatch_phi_tiles_1d(
                &mut self.phi_half,
                self.ncol,
                chunk_levels,
                stream_tile,
                phi_full_out,
                run_tile,
            );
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
                        let r_moist = if let Some(qr) = q_row {
                            thermo.r_moist(qr[lj].to_f64())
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
                        let r_moist = if let Some(qr) = q_row {
                            thermo.r_moist(qr[lj].to_f64())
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

        dispatch_phi_rows_strided(
            &mut self.phi_half,
            self.ncol,
            chunk_levels,
            n_outer,
            n_inner,
            stream_tile,
            phi_full_out,
            run_row,
        );
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_col_tile_1d<T: FullposFloat, L>(
    col_start: usize,
    phi_tile: &mut [f64],
    mut out_tile: Option<&mut [f64]>,
    chunk_levels: usize,
    reversed: bool,
    t_chunk: &[T],
    q_chunk: Option<&[T]>,
    thermo: &CustomThermo,
    layer_fn: L,
) where
    L: Fn(usize, usize) -> (f64, f64),
{
    for (lj, phi_bot) in phi_tile.iter_mut().enumerate() {
        let j = col_start + lj;
        let off = j * chunk_levels;
        let t_col = &t_chunk[off..off + chunk_levels];
        let q_col = q_chunk.map(|s| &s[off..off + chunk_levels]);
        let mut phi_b = *phi_bot;

        let mut step_k = |lk: usize| {
            let (lnpr, alph) = layer_fn(j, lk);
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
}

#[inline]
fn dispatch_phi_tiles_1d<F>(
    phi_half: &mut [f64],
    ncol: usize,
    chunk_levels: usize,
    stream_tile: usize,
    phi_full_out: Option<&mut [f64]>,
    run_tile: F,
) where
    F: Fn(usize, &mut [f64], Option<&mut [f64]>) + Sync,
{
    let out_chunk_elems = stream_tile * chunk_levels;
    if should_parallelize(ncol * chunk_levels) {
        match phi_full_out {
            Some(out_slice) => {
                let tiles: Vec<_> = phi_half
                    .chunks_mut(stream_tile)
                    .zip(out_slice.chunks_mut(out_chunk_elems))
                    .enumerate()
                    .collect();
                par_for_each_vec(tiles, true, |(t_idx, (pt, ot))| {
                    run_tile(t_idx * stream_tile, pt, Some(ot));
                });
            }
            None => {
                par_chunks_mut(phi_half, stream_tile, true, |start, pt| {
                    run_tile(start, pt, None);
                });
            }
        }
    } else {
        run_tile(0, phi_half, phi_full_out);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn dispatch_phi_rows_strided<F>(
    phi_half: &mut [f64],
    ncol: usize,
    chunk_levels: usize,
    n_outer: usize,
    n_inner: usize,
    stream_tile: usize,
    phi_full_out: Option<&mut [f64]>,
    run_row: F,
) where
    F: Fn(usize, usize, &mut [f64], Option<&mut [f64]>) + Sync,
{
    if let Some(out_slice) = phi_full_out {
        let out_o_len = chunk_levels * n_inner;
        if should_parallelize(ncol * chunk_levels) && n_outer > 1 {
            let tiles: Vec<_> = phi_half
                .chunks_mut(n_inner)
                .zip(out_slice.chunks_mut(out_o_len))
                .enumerate()
                .collect();
            par_for_each_vec(tiles, true, |(o, (phi_o, out_o))| {
                run_row(o, 0, phi_o, Some(out_o));
            });
        } else {
            for o in 0..n_outer {
                let phi_o = &mut phi_half[o * n_inner..(o + 1) * n_inner];
                let out_o = &mut out_slice[o * out_o_len..(o + 1) * out_o_len];
                run_row(o, 0, phi_o, Some(out_o));
            }
        }
    } else if should_parallelize(ncol * chunk_levels) {
        let mut tiles: Vec<(usize, usize, &mut [f64])> =
            Vec::with_capacity(n_outer * n_inner.div_ceil(stream_tile));
        for (o, phi_o) in phi_half.chunks_exact_mut(n_inner).enumerate() {
            for (t_idx, seg) in phi_o.chunks_mut(stream_tile).enumerate() {
                tiles.push((o, t_idx * stream_tile, seg));
            }
        }
        par_for_each_vec(tiles, true, |(o, col_start, seg)| {
            run_row(o, col_start, seg, None)
        });
    } else {
        for (o, phi_o) in phi_half.chunks_exact_mut(n_inner).enumerate() {
            for (t_idx, seg) in phi_o.chunks_mut(stream_tile).enumerate() {
                run_row(o, t_idx * stream_tile, seg, None);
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

#[derive(Debug, Clone)]
enum SpanBoundary {
    Scalar {
        val: f64,
        at_edge: bool,
    },
    PerCol {
        vals: Vec<f64>,
        at_edge: Vec<u8>,
        has_nan: bool,
    },
}

const NAN_SPAN_BOUNDARY: SpanBoundary = SpanBoundary::Scalar {
    val: f64::NAN,
    at_edge: false,
};

impl SpanBoundary {
    #[inline]
    fn get_with_edge(&self, j: usize) -> (f64, bool) {
        match self {
            Self::Scalar { val, at_edge } => (*val, *at_edge),
            Self::PerCol { vals, at_edge, .. } => (vals[j], at_edge[j] != 0),
        }
    }

    #[inline]
    fn heap_bytes(&self) -> u64 {
        match self {
            Self::Scalar { .. } => 0,
            Self::PerCol { vals, at_edge, .. } => (vals.len() as u64)
                .saturating_mul(std::mem::size_of::<f64>() as u64)
                .saturating_add(at_edge.len() as u64),
        }
    }
}

/// Merge two boundaries when coalescing adjacent spans, preferring `primary`.
///
/// Any value taken from `primary` preserves its outer-edge provenance. Any
/// value that must fall back to `fallback` lies strictly inside the coalesced
/// span, so its outer-edge flag is cleared to `false`/`0`.
fn merge_boundary(primary: SpanBoundary, fallback: SpanBoundary) -> SpanBoundary {
    match (primary, fallback) {
        (
            SpanBoundary::Scalar {
                val: p,
                at_edge: pe,
            },
            SpanBoundary::Scalar { val: f, .. },
        ) => {
            if p.is_finite() {
                SpanBoundary::Scalar {
                    val: p,
                    at_edge: pe,
                }
            } else {
                SpanBoundary::Scalar {
                    val: f,
                    at_edge: false,
                }
            }
        }
        (
            SpanBoundary::Scalar {
                val: p,
                at_edge: pe,
            },
            SpanBoundary::PerCol {
                vals: f,
                has_nan: f_nan,
                ..
            },
        ) => {
            if p.is_finite() {
                SpanBoundary::Scalar {
                    val: p,
                    at_edge: pe,
                }
            } else {
                let len = f.len();
                SpanBoundary::PerCol {
                    vals: f,
                    at_edge: vec![0_u8; len],
                    has_nan: f_nan,
                }
            }
        }
        (
            SpanBoundary::PerCol {
                vals: mut p,
                at_edge: mut pe,
                has_nan: p_nan,
            },
            SpanBoundary::Scalar { val: f, .. },
        ) => {
            let mut has_nan = p_nan;
            if p_nan && f.is_finite() {
                for (pv, flag) in p.iter_mut().zip(pe.iter_mut()) {
                    if !pv.is_finite() {
                        *pv = f;
                        *flag = 0;
                    }
                }
                has_nan = false;
            }
            SpanBoundary::PerCol {
                vals: p,
                at_edge: pe,
                has_nan,
            }
        }
        (
            SpanBoundary::PerCol {
                vals: mut p,
                at_edge: mut pe,
                has_nan: p_nan,
            },
            SpanBoundary::PerCol { vals: f, .. },
        ) => {
            let mut has_nan = p_nan;
            if p_nan {
                let mut any_nan = false;
                for ((pv, flag), &fv) in p.iter_mut().zip(pe.iter_mut()).zip(f.iter()) {
                    if !pv.is_finite() {
                        if fv.is_finite() {
                            *pv = fv;
                            *flag = 0;
                        } else {
                            any_nan = true;
                        }
                    }
                }
                has_nan = any_nan;
            }
            SpanBoundary::PerCol {
                vals: p,
                at_edge: pe,
                has_nan,
            }
        }
    }
}

#[cold]
#[inline(never)]
fn half_seam_inversion_err(
    left_stop: usize,
    right_start: usize,
    left_v: f64,
    right_v: f64,
) -> FullposError {
    invalid_arg(format!(
        "p_half: cross-chunk seam inversion between levels {left_stop} and {right_start} ({left_v} -> {right_v})"
    ))
}

#[inline]
fn check_half_seam_values(
    left_v: f64,
    right_v: f64,
    allow_equal: bool,
    reversed: bool,
    left_stop: usize,
    right_start: usize,
) -> Result<()> {
    if !left_v.is_finite() || !right_v.is_finite() {
        return Ok(());
    }
    let bad = if !reversed {
        if allow_equal {
            left_v > right_v
        } else {
            left_v >= right_v
        }
    } else if allow_equal {
        left_v < right_v
    } else {
        left_v <= right_v
    };
    if bad {
        return Err(half_seam_inversion_err(
            left_stop,
            right_start,
            left_v,
            right_v,
        ));
    }
    Ok(())
}

#[inline(always)]
fn first_finite_1d<T: FullposFloat>(src: &[T], base: usize, n_half: usize) -> (f64, bool) {
    let v0 = src[base].to_f64();
    if v0.is_finite() {
        return (v0, true);
    }
    for k in 1..n_half {
        let v = src[base + k].to_f64();
        if v.is_finite() {
            return (v, false);
        }
    }
    (f64::NAN, false)
}

#[inline(always)]
fn last_finite_1d<T: FullposFloat>(src: &[T], base: usize, n_half: usize) -> (f64, bool) {
    let vl = src[base + n_half - 1].to_f64();
    if vl.is_finite() {
        return (vl, true);
    }
    for k in (0..n_half - 1).rev() {
        let v = src[base + k].to_f64();
        if v.is_finite() {
            return (v, false);
        }
    }
    (f64::NAN, false)
}

#[inline(always)]
fn first_finite_strided<T: FullposFloat>(
    src: &[T],
    p_base: usize,
    i: usize,
    n_half: usize,
    n_inner: usize,
) -> (f64, bool) {
    let v0 = src[p_base + i].to_f64();
    if v0.is_finite() {
        return (v0, true);
    }
    for k in 1..n_half {
        let v = src[p_base + k * n_inner + i].to_f64();
        if v.is_finite() {
            return (v, false);
        }
    }
    (f64::NAN, false)
}

#[inline(always)]
fn last_finite_strided<T: FullposFloat>(
    src: &[T],
    p_base: usize,
    i: usize,
    n_half: usize,
    n_inner: usize,
) -> (f64, bool) {
    let vl = src[p_base + (n_half - 1) * n_inner + i].to_f64();
    if vl.is_finite() {
        return (vl, true);
    }
    for k in (0..n_half - 1).rev() {
        let v = src[p_base + k * n_inner + i].to_f64();
        if v.is_finite() {
            return (v, false);
        }
    }
    (f64::NAN, false)
}

#[inline(always)]
fn boundary_finite_1d<T: FullposFloat>(
    src: &[T],
    base: usize,
    n_half: usize,
    from_start: bool,
) -> (f64, bool) {
    if from_start {
        first_finite_1d(src, base, n_half)
    } else {
        last_finite_1d(src, base, n_half)
    }
}

#[inline(always)]
fn boundary_finite_strided<T: FullposFloat>(
    src: &[T],
    p_base: usize,
    i: usize,
    n_half: usize,
    n_inner: usize,
    from_start: bool,
) -> (f64, bool) {
    if from_start {
        first_finite_strided(src, p_base, i, n_half, n_inner)
    } else {
        last_finite_strided(src, p_base, i, n_half, n_inner)
    }
}

#[allow(clippy::too_many_arguments)]
fn fill_extracted_1d<T: FullposFloat>(
    src: &[T],
    n_half: usize,
    lo_vec: &mut [f64],
    lo_edge: &mut [u8],
    hi_vec: &mut [f64],
    hi_edge: &mut [u8],
    lo_has_nan: &AtomicBool,
    hi_has_nan: &AtomicBool,
    parallelize: bool,
) {
    let chunk = balanced_chunk_size(lo_vec.len(), 64, 4_096);
    let jobs: Vec<_> = lo_vec
        .chunks_mut(chunk)
        .zip(lo_edge.chunks_mut(chunk))
        .zip(hi_vec.chunks_mut(chunk))
        .zip(hi_edge.chunks_mut(chunk))
        .enumerate()
        .collect();
    par_for_each_vec(
        jobs,
        parallelize,
        |(t_idx, (((lo_c, le_c), hi_c), he_c))| {
            let start = t_idx * chunk;
            let mut any_lo_nan = false;
            let mut any_hi_nan = false;
            for lj in 0..lo_c.len() {
                let base = (start + lj) * n_half;
                let (lv, le) = first_finite_1d(src, base, n_half);
                lo_c[lj] = lv;
                le_c[lj] = u8::from(le);
                any_lo_nan |= !lv.is_finite();
                let (hv, he) = last_finite_1d(src, base, n_half);
                hi_c[lj] = hv;
                he_c[lj] = u8::from(he);
                any_hi_nan |= !hv.is_finite();
            }
            if any_lo_nan {
                lo_has_nan.store(true, Ordering::Relaxed);
            }
            if any_hi_nan {
                hi_has_nan.store(true, Ordering::Relaxed);
            }
        },
    );
}

#[allow(clippy::too_many_arguments)]
fn fill_extracted_strided<T: FullposFloat>(
    src: &[T],
    n_half: usize,
    n_outer: usize,
    n_inner: usize,
    lo_vec: &mut [f64],
    lo_edge: &mut [u8],
    hi_vec: &mut [f64],
    hi_edge: &mut [u8],
    lo_has_nan: &AtomicBool,
    hi_has_nan: &AtomicBool,
    parallelize: bool,
) {
    let chunk = if n_outer == 1 {
        balanced_chunk_size(n_inner, 64, 4_096)
    } else {
        n_inner
    };
    let jobs: Vec<_> = lo_vec
        .chunks_mut(chunk)
        .zip(lo_edge.chunks_mut(chunk))
        .zip(hi_vec.chunks_mut(chunk))
        .zip(hi_edge.chunks_mut(chunk))
        .enumerate()
        .collect();
    par_for_each_vec(
        jobs,
        parallelize,
        |(t_idx, (((lo_c, le_c), hi_c), he_c))| {
            let (o, i_start) = if n_outer == 1 {
                (0, t_idx * chunk)
            } else {
                (t_idx, 0)
            };
            let p_base = o * n_half * n_inner;
            let last_off = p_base + (n_half - 1) * n_inner;
            let mut any_lo_nan = false;
            let mut any_hi_nan = false;
            for lj in 0..lo_c.len() {
                let i = i_start + lj;
                let v0 = src[p_base + i].to_f64();
                lo_c[lj] = v0;
                if v0.is_finite() {
                    le_c[lj] = 1;
                } else {
                    any_lo_nan = true;
                }
                let vl = src[last_off + i].to_f64();
                hi_c[lj] = vl;
                if vl.is_finite() {
                    he_c[lj] = 1;
                } else {
                    any_hi_nan = true;
                }
            }
            if any_lo_nan {
                let mut still_any_nan = false;
                for lj in 0..lo_c.len() {
                    if !lo_c[lj].is_finite() {
                        let (v, _) =
                            first_finite_strided(src, p_base, i_start + lj, n_half, n_inner);
                        lo_c[lj] = v;
                        still_any_nan |= !v.is_finite();
                    }
                }
                if still_any_nan {
                    lo_has_nan.store(true, Ordering::Relaxed);
                }
            }
            if any_hi_nan {
                let mut still_any_nan = false;
                for lj in 0..hi_c.len() {
                    if !hi_c[lj].is_finite() {
                        let (v, _) =
                            last_finite_strided(src, p_base, i_start + lj, n_half, n_inner);
                        hi_c[lj] = v;
                        still_any_nan |= !v.is_finite();
                    }
                }
                if still_any_nan {
                    hi_has_nan.store(true, Ordering::Relaxed);
                }
            }
        },
    );
}

/// Result of [`HalfPressureSeamTracker::validate_chunk`].
///
/// Sequential right-append and left-prepend chunks validate directly against
/// the neighbor boundary with zero heap allocations and commit in place.
#[derive(Debug)]
pub(crate) enum PendingHalfSpan {
    AppendInPlace,
    PrependInPlace,
    Extracted(HalfPressureSpan),
}

/// Boundary half-level pressures for an ingested contiguous level span `[k_start, k_stop)`.
#[derive(Debug, Clone)]
pub(crate) struct HalfPressureSpan {
    k_start: usize,
    k_stop: usize,
    lo: SpanBoundary,
    hi: SpanBoundary,
}

impl HalfPressureSpan {
    /// Extract the first and last finite half-level pressures for `[k_start, k_stop)`.
    ///
    /// Tracks whether each boundary value came directly from the span's outer
    /// interface (`k_start` for `lo`, `k_stop` for `hi`) so equal pressures on
    /// distinct interfaces are rejected even when spans are adjacent.
    pub(crate) fn extract(
        k_start: usize,
        k_stop: usize,
        p_s: FloatSlice<'_>,
        p_is_1d: bool,
        n_half: usize,
        n_outer: usize,
        n_inner: usize,
    ) -> Self {
        if p_is_1d {
            let (lo_v, lo_edge) = match p_s {
                FloatSlice::F32(s) if n_half > 0 => first_finite_1d(s, 0, n_half),
                FloatSlice::F64(s) if n_half > 0 => first_finite_1d(s, 0, n_half),
                _ => (f64::NAN, false),
            };
            let (hi_v, hi_edge) = match p_s {
                FloatSlice::F32(s) if n_half > 0 => last_finite_1d(s, 0, n_half),
                FloatSlice::F64(s) if n_half > 0 => last_finite_1d(s, 0, n_half),
                _ => (f64::NAN, false),
            };
            return Self {
                k_start,
                k_stop,
                lo: SpanBoundary::Scalar {
                    val: lo_v,
                    at_edge: lo_edge,
                },
                hi: SpanBoundary::Scalar {
                    val: hi_v,
                    at_edge: hi_edge,
                },
            };
        }

        let ncol = n_outer.saturating_mul(n_inner);
        if ncol == 0 || n_half == 0 {
            return Self {
                k_start,
                k_stop,
                lo: SpanBoundary::PerCol {
                    vals: Vec::new(),
                    at_edge: Vec::new(),
                    has_nan: false,
                },
                hi: SpanBoundary::PerCol {
                    vals: Vec::new(),
                    at_edge: Vec::new(),
                    has_nan: false,
                },
            };
        }

        let mut lo_vec = vec![f64::NAN; ncol];
        let mut hi_vec = vec![f64::NAN; ncol];
        let mut lo_edge = vec![0_u8; ncol];
        let mut hi_edge = vec![0_u8; ncol];
        let lo_has_nan = AtomicBool::new(false);
        let hi_has_nan = AtomicBool::new(false);
        let parallelize = should_parallelize(ncol.saturating_mul(n_half));

        if n_inner == 1 {
            match p_s {
                FloatSlice::F32(s) => fill_extracted_1d(
                    s,
                    n_half,
                    &mut lo_vec,
                    &mut lo_edge,
                    &mut hi_vec,
                    &mut hi_edge,
                    &lo_has_nan,
                    &hi_has_nan,
                    parallelize,
                ),
                FloatSlice::F64(s) => fill_extracted_1d(
                    s,
                    n_half,
                    &mut lo_vec,
                    &mut lo_edge,
                    &mut hi_vec,
                    &mut hi_edge,
                    &lo_has_nan,
                    &hi_has_nan,
                    parallelize,
                ),
            }
        } else {
            match p_s {
                FloatSlice::F32(s) => fill_extracted_strided(
                    s,
                    n_half,
                    n_outer,
                    n_inner,
                    &mut lo_vec,
                    &mut lo_edge,
                    &mut hi_vec,
                    &mut hi_edge,
                    &lo_has_nan,
                    &hi_has_nan,
                    parallelize,
                ),
                FloatSlice::F64(s) => fill_extracted_strided(
                    s,
                    n_half,
                    n_outer,
                    n_inner,
                    &mut lo_vec,
                    &mut lo_edge,
                    &mut hi_vec,
                    &mut hi_edge,
                    &lo_has_nan,
                    &hi_has_nan,
                    parallelize,
                ),
            }
        }

        Self {
            k_start,
            k_stop,
            lo: SpanBoundary::PerCol {
                vals: lo_vec,
                at_edge: lo_edge,
                has_nan: lo_has_nan.into_inner(),
            },
            hi: SpanBoundary::PerCol {
                vals: hi_vec,
                at_edge: hi_edge,
                has_nan: hi_has_nan.into_inner(),
            },
        }
    }

    fn coalesce_right(&mut self, right: Self) {
        self.k_stop = right.k_stop;
        let old_lo = std::mem::replace(&mut self.lo, NAN_SPAN_BOUNDARY);
        let old_hi = std::mem::replace(&mut self.hi, NAN_SPAN_BOUNDARY);
        self.lo = merge_boundary(old_lo, right.lo);
        self.hi = merge_boundary(right.hi, old_hi);
    }
}

fn find_earlier_finite_hi(earlier: &[HalfPressureSpan], j: usize) -> Option<(f64, usize)> {
    for span in earlier.iter().rev() {
        let (v, _) = span.hi.get_with_edge(j);
        if v.is_finite() {
            return Some((v, span.k_stop));
        }
    }
    None
}

fn find_earlier_finite_hi_refs(earlier: &[&HalfPressureSpan], j: usize) -> Option<(f64, usize)> {
    for span in earlier.iter().rev() {
        let (v, _) = span.hi.get_with_edge(j);
        if v.is_finite() {
            return Some((v, span.k_stop));
        }
    }
    None
}

fn find_later_finite_lo(later: &[HalfPressureSpan], j: usize) -> Option<(f64, usize)> {
    for span in later {
        let (v, _) = span.lo.get_with_edge(j);
        if v.is_finite() {
            return Some((v, span.k_start));
        }
    }
    None
}

fn validate_left_neighbor(
    left: &HalfPressureSpan,
    right: &HalfPressureSpan,
    earlier: &[&HalfPressureSpan],
    ncol: usize,
    reversed: bool,
) -> Result<()> {
    let adjacent = left.k_stop == right.k_start;
    match (&left.hi, &right.lo) {
        (
            SpanBoundary::Scalar {
                val: lv,
                at_edge: le,
            },
            SpanBoundary::Scalar {
                val: rv,
                at_edge: re,
            },
        ) => {
            if lv.is_finite() {
                let allow_equal = adjacent && *le && *re;
                check_half_seam_values(*lv, *rv, allow_equal, reversed, left.k_stop, right.k_start)
            } else if rv.is_finite() {
                if let Some((ev, estop)) = find_earlier_finite_hi_refs(earlier, 0) {
                    check_half_seam_values(ev, *rv, false, reversed, estop, right.k_start)?;
                }
                Ok(())
            } else {
                Ok(())
            }
        }
        _ => {
            for j in 0..ncol {
                let (rv, re) = right.lo.get_with_edge(j);
                if !rv.is_finite() {
                    continue;
                }
                let (lv, le) = left.hi.get_with_edge(j);
                if lv.is_finite() {
                    let allow_equal = adjacent && le && re;
                    check_half_seam_values(
                        lv,
                        rv,
                        allow_equal,
                        reversed,
                        left.k_stop,
                        right.k_start,
                    )?;
                } else if let Some((ev, estop)) = find_earlier_finite_hi_refs(earlier, j) {
                    check_half_seam_values(ev, rv, false, reversed, estop, right.k_start)?;
                }
            }
            Ok(())
        }
    }
}

fn validate_right_neighbor(
    left: &HalfPressureSpan,
    right: &HalfPressureSpan,
    later: &[HalfPressureSpan],
    ncol: usize,
    reversed: bool,
) -> Result<()> {
    let adjacent = left.k_stop == right.k_start;
    match (&left.hi, &right.lo) {
        (
            SpanBoundary::Scalar {
                val: lv,
                at_edge: le,
            },
            SpanBoundary::Scalar {
                val: rv,
                at_edge: re,
            },
        ) => {
            if rv.is_finite() {
                let allow_equal = adjacent && *le && *re;
                check_half_seam_values(*lv, *rv, allow_equal, reversed, left.k_stop, right.k_start)
            } else if lv.is_finite() {
                if let Some((nv, nstart)) = find_later_finite_lo(later, 0) {
                    check_half_seam_values(*lv, nv, false, reversed, left.k_stop, nstart)?;
                }
                Ok(())
            } else {
                Ok(())
            }
        }
        _ => {
            for j in 0..ncol {
                let (lv, le) = left.hi.get_with_edge(j);
                if !lv.is_finite() {
                    continue;
                }
                let (rv, re) = right.lo.get_with_edge(j);
                if rv.is_finite() {
                    let allow_equal = adjacent && le && re;
                    check_half_seam_values(
                        lv,
                        rv,
                        allow_equal,
                        reversed,
                        left.k_stop,
                        right.k_start,
                    )?;
                } else if let Some((nv, nstart)) = find_later_finite_lo(later, j) {
                    check_half_seam_values(lv, nv, false, reversed, left.k_stop, nstart)?;
                }
            }
            Ok(())
        }
    }
}

#[inline(always)]
fn check_append_col<T: FullposFloat>(
    src: &[T],
    lv: f64,
    le: bool,
    earlier: &[HalfPressureSpan],
    k_start: usize,
    j: usize,
    n_half: usize,
    o: usize,
    i: usize,
    n_inner: usize,
    reversed: bool,
) -> Result<()> {
    let (rv, re) = if n_inner == 1 {
        first_finite_1d(src, j * n_half, n_half)
    } else {
        first_finite_strided(src, o * n_half * n_inner, i, n_half, n_inner)
    };
    if !rv.is_finite() {
        return Ok(());
    }
    if lv.is_finite() {
        check_half_seam_values(lv, rv, le && re, reversed, k_start, k_start)
    } else if !earlier.is_empty() {
        if let Some((ev, estop)) = find_earlier_finite_hi(earlier, j) {
            return check_half_seam_values(ev, rv, false, reversed, estop, k_start);
        }
        Ok(())
    } else {
        Ok(())
    }
}

#[inline(always)]
fn check_prepend_col<T: FullposFloat>(
    src: &[T],
    rv: f64,
    re: bool,
    later: &[HalfPressureSpan],
    k_stop: usize,
    j: usize,
    n_half: usize,
    o: usize,
    i: usize,
    n_inner: usize,
    reversed: bool,
) -> Result<()> {
    let (lv, le) = if n_inner == 1 {
        last_finite_1d(src, j * n_half, n_half)
    } else {
        last_finite_strided(src, o * n_half * n_inner, i, n_half, n_inner)
    };
    if !lv.is_finite() {
        return Ok(());
    }
    if rv.is_finite() {
        check_half_seam_values(lv, rv, le && re, reversed, k_stop, k_stop)
    } else if !later.is_empty() {
        if let Some((nv, nstart)) = find_later_finite_lo(later, j) {
            return check_half_seam_values(lv, nv, false, reversed, k_stop, nstart);
        }
        Ok(())
    } else {
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn validate_neighbor_inplace_nd<T: FullposFloat>(
    src: &[T],
    neighbor_vals: &[f64],
    neighbor_edge: &[u8],
    fallback_spans: &[HalfPressureSpan],
    seam_k: usize,
    n_half: usize,
    n_outer: usize,
    n_inner: usize,
    reversed: bool,
    is_append: bool,
    parallelize: bool,
) -> Result<()> {
    let ncol = neighbor_vals.len();
    let chunk = balanced_chunk_size(ncol, 64, 4_096);
    try_par_for_each_range_dyn(ncol, chunk, parallelize, &|start, end| {
        if n_inner == 1 {
            if !reversed {
                for j in start..end {
                    let nb = neighbor_vals[j];
                    let ne = neighbor_edge[j] != 0;
                    let base = j * n_half;
                    let v = if is_append {
                        src[base].to_f64()
                    } else {
                        src[base + n_half - 1].to_f64()
                    };
                    if ne && v.is_finite() && (if is_append { nb <= v } else { v <= nb }) {
                        continue;
                    }
                    if is_append {
                        check_append_col(
                            src,
                            nb,
                            ne,
                            fallback_spans,
                            seam_k,
                            j,
                            n_half,
                            0,
                            0,
                            1,
                            false,
                        )?;
                    } else {
                        check_prepend_col(
                            src,
                            nb,
                            ne,
                            fallback_spans,
                            seam_k,
                            j,
                            n_half,
                            0,
                            0,
                            1,
                            false,
                        )?;
                    }
                }
            } else {
                for j in start..end {
                    let nb = neighbor_vals[j];
                    let ne = neighbor_edge[j] != 0;
                    let base = j * n_half;
                    let v = if is_append {
                        src[base].to_f64()
                    } else {
                        src[base + n_half - 1].to_f64()
                    };
                    if ne && v.is_finite() && (if is_append { nb >= v } else { v >= nb }) {
                        continue;
                    }
                    if is_append {
                        check_append_col(
                            src,
                            nb,
                            ne,
                            fallback_spans,
                            seam_k,
                            j,
                            n_half,
                            0,
                            0,
                            1,
                            true,
                        )?;
                    } else {
                        check_prepend_col(
                            src,
                            nb,
                            ne,
                            fallback_spans,
                            seam_k,
                            j,
                            n_half,
                            0,
                            0,
                            1,
                            true,
                        )?;
                    }
                }
            }
        } else {
            for j in start..end {
                let (o, i) = if n_outer == 1 {
                    (0, j)
                } else {
                    (j / n_inner, j % n_inner)
                };
                let p_base = o * n_half * n_inner;
                let nb = neighbor_vals[j];
                let ne = neighbor_edge[j] != 0;
                let v = if is_append {
                    src[p_base + i].to_f64()
                } else {
                    src[p_base + (n_half - 1) * n_inner + i].to_f64()
                };
                let ok = if !reversed {
                    if is_append {
                        nb <= v
                    } else {
                        v <= nb
                    }
                } else if is_append {
                    nb >= v
                } else {
                    v >= nb
                };
                if ne && v.is_finite() && ok {
                    continue;
                }
                if is_append {
                    check_append_col(
                        src,
                        nb,
                        ne,
                        fallback_spans,
                        seam_k,
                        j,
                        n_half,
                        o,
                        i,
                        n_inner,
                        reversed,
                    )?;
                } else {
                    check_prepend_col(
                        src,
                        nb,
                        ne,
                        fallback_spans,
                        seam_k,
                        j,
                        n_half,
                        o,
                        i,
                        n_inner,
                        reversed,
                    )?;
                }
            }
        }
        Ok(())
    })
}

#[allow(clippy::too_many_arguments)]
fn update_boundary_inplace<T: FullposFloat>(
    src: &[T],
    vals: &mut [f64],
    at_edge: &mut [u8],
    has_nan: &mut bool,
    n_half: usize,
    n_outer: usize,
    n_inner: usize,
    from_start: bool,
    parallelize: bool,
) {
    let any_nan = AtomicBool::new(false);
    let chunk = if n_inner == 1 || n_outer == 1 {
        balanced_chunk_size(vals.len(), 64, 4_096)
    } else {
        n_inner
    };
    par_chunks_mut_2(vals, at_edge, chunk, parallelize, |t_idx, vc, ec| {
        let mut local_nan = false;
        if n_inner == 1 {
            let start = t_idx * chunk;
            for lj in 0..vc.len() {
                let base = (start + lj) * n_half;
                let (v, e) = boundary_finite_1d(src, base, n_half, from_start);
                if v.is_finite() {
                    vc[lj] = v;
                    ec[lj] = u8::from(e);
                } else {
                    ec[lj] = 0;
                    local_nan |= !vc[lj].is_finite();
                }
            }
        } else {
            let (o, i_start) = if n_outer == 1 {
                (0, t_idx * chunk)
            } else {
                (t_idx, 0)
            };
            let p_base = o * n_half * n_inner;
            let edge_off = if from_start {
                p_base
            } else {
                p_base + (n_half - 1) * n_inner
            };
            for lj in 0..vc.len() {
                let i = i_start + lj;
                let v_edge = src[edge_off + i].to_f64();
                if v_edge.is_finite() {
                    vc[lj] = v_edge;
                    ec[lj] = 1;
                } else {
                    let (v, _) =
                        boundary_finite_strided(src, p_base, i, n_half, n_inner, from_start);
                    if v.is_finite() {
                        vc[lj] = v;
                    } else {
                        local_nan |= !vc[lj].is_finite();
                    }
                    ec[lj] = 0;
                }
            }
        }
        if local_nan {
            any_nan.store(true, Ordering::Relaxed);
        }
    });
    *has_nan = any_nan.into_inner();
}

#[allow(clippy::too_many_arguments)]
fn fill_nan_fallback_inplace<T: FullposFloat>(
    src: &[T],
    vals: &mut [f64],
    at_edge: &mut [u8],
    has_nan: &mut bool,
    n_half: usize,
    n_outer: usize,
    n_inner: usize,
    from_start: bool,
    parallelize: bool,
) {
    let any_nan = AtomicBool::new(false);
    let chunk = if n_inner == 1 || n_outer == 1 {
        balanced_chunk_size(vals.len(), 64, 4_096)
    } else {
        n_inner
    };
    par_chunks_mut_2(vals, at_edge, chunk, parallelize, |t_idx, vc, ec| {
        let mut local_nan = false;
        if n_inner == 1 {
            let start = t_idx * chunk;
            for lj in 0..vc.len() {
                if !vc[lj].is_finite() {
                    let base = (start + lj) * n_half;
                    let (v, _) = boundary_finite_1d(src, base, n_half, from_start);
                    if v.is_finite() {
                        vc[lj] = v;
                        ec[lj] = 0;
                    } else {
                        local_nan = true;
                    }
                }
            }
        } else {
            let (o, i_start) = if n_outer == 1 {
                (0, t_idx * chunk)
            } else {
                (t_idx, 0)
            };
            let p_base = o * n_half * n_inner;
            for lj in 0..vc.len() {
                if !vc[lj].is_finite() {
                    let (v, _) = boundary_finite_strided(
                        src,
                        p_base,
                        i_start + lj,
                        n_half,
                        n_inner,
                        from_start,
                    );
                    if v.is_finite() {
                        vc[lj] = v;
                        ec[lj] = 0;
                    } else {
                        local_nan = true;
                    }
                }
            }
        }
        if local_nan {
            any_nan.store(true, Ordering::Relaxed);
        }
    });
    *has_nan = any_nan.into_inner();
}

/// Shared cross-chunk half-level pressure boundary-span tracker.
///
/// Tracks ingested contiguous level spans `[k_start, k_stop)` in sorted order,
/// coalescing adjacent spans so 1D grids use `O(1)` storage per span and N-D
/// grids collapse to two `O(ncol)` boundary vectors once chunks coalesce.
#[derive(Debug, Clone)]
pub(crate) struct HalfPressureSeamTracker {
    ncol: usize,
    reversed: bool,
    spans: Vec<HalfPressureSpan>,
}

impl HalfPressureSeamTracker {
    pub(crate) fn new(ncol: usize, reversed: bool) -> Self {
        Self {
            ncol,
            reversed,
            spans: Vec::new(),
        }
    }

    /// Validate an incoming chunk without mutating state.
    ///
    /// Uses a zero-allocation parallel in-place fast path for sequential
    /// right-append and left-prepend N-D chunks of matching shape.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn validate_chunk(
        &self,
        k_start: usize,
        k_stop: usize,
        p_s: FloatSlice<'_>,
        p_is_1d: bool,
        n_half: usize,
        n_outer: usize,
        n_inner: usize,
    ) -> Result<PendingHalfSpan> {
        let ncol = n_outer.saturating_mul(n_inner);
        let parallelize = should_parallelize(ncol.saturating_mul(n_half));

        if !p_is_1d && ncol > 0 && n_half > 0 {
            if let Some(last) = self.spans.last() {
                if last.k_stop == k_start {
                    if let SpanBoundary::PerCol {
                        vals: ref prev_hi,
                        at_edge: ref prev_hi_edge,
                        ..
                    } = last.hi
                    {
                        if prev_hi.len() == ncol {
                            let earlier = &self.spans[..self.spans.len() - 1];
                            match p_s {
                                FloatSlice::F32(s) => validate_neighbor_inplace_nd(
                                    s,
                                    prev_hi,
                                    prev_hi_edge,
                                    earlier,
                                    k_start,
                                    n_half,
                                    n_outer,
                                    n_inner,
                                    self.reversed,
                                    true,
                                    parallelize,
                                )?,
                                FloatSlice::F64(s) => validate_neighbor_inplace_nd(
                                    s,
                                    prev_hi,
                                    prev_hi_edge,
                                    earlier,
                                    k_start,
                                    n_half,
                                    n_outer,
                                    n_inner,
                                    self.reversed,
                                    true,
                                    parallelize,
                                )?,
                            }
                            return Ok(PendingHalfSpan::AppendInPlace);
                        }
                    }
                }
            }
            if let Some(first) = self.spans.first() {
                if first.k_start == k_stop {
                    if let SpanBoundary::PerCol {
                        vals: ref next_lo,
                        at_edge: ref next_lo_edge,
                        ..
                    } = first.lo
                    {
                        if next_lo.len() == ncol {
                            let later = &self.spans[1..];
                            match p_s {
                                FloatSlice::F32(s) => validate_neighbor_inplace_nd(
                                    s,
                                    next_lo,
                                    next_lo_edge,
                                    later,
                                    k_stop,
                                    n_half,
                                    n_outer,
                                    n_inner,
                                    self.reversed,
                                    false,
                                    parallelize,
                                )?,
                                FloatSlice::F64(s) => validate_neighbor_inplace_nd(
                                    s,
                                    next_lo,
                                    next_lo_edge,
                                    later,
                                    k_stop,
                                    n_half,
                                    n_outer,
                                    n_inner,
                                    self.reversed,
                                    false,
                                    parallelize,
                                )?,
                            }
                            return Ok(PendingHalfSpan::PrependInPlace);
                        }
                    }
                }
            }
        }

        let span =
            HalfPressureSpan::extract(k_start, k_stop, p_s, p_is_1d, n_half, n_outer, n_inner);
        self.validate_span(&span)?;
        Ok(PendingHalfSpan::Extracted(span))
    }

    /// Commit a chunk previously validated by [`Self::validate_chunk`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn commit_chunk(
        &mut self,
        pending: PendingHalfSpan,
        k_start: usize,
        k_stop: usize,
        p_s: FloatSlice<'_>,
        n_half: usize,
        n_outer: usize,
        n_inner: usize,
    ) {
        let ncol = n_outer.saturating_mul(n_inner);
        let parallelize = should_parallelize(ncol.saturating_mul(n_half));
        match pending {
            PendingHalfSpan::AppendInPlace => {
                let Some(last) = self.spans.last_mut() else {
                    debug_assert!(false, "AppendInPlace requires existing span");
                    return;
                };
                debug_assert_eq!(last.k_stop, k_start);
                last.k_stop = k_stop;
                if let SpanBoundary::PerCol {
                    vals: ref mut lo_vals,
                    at_edge: ref mut lo_edge,
                    has_nan: ref mut lo_nan,
                } = last.lo
                {
                    if *lo_nan {
                        match p_s {
                            FloatSlice::F32(s) => fill_nan_fallback_inplace(
                                s,
                                lo_vals,
                                lo_edge,
                                lo_nan,
                                n_half,
                                n_outer,
                                n_inner,
                                true,
                                parallelize,
                            ),
                            FloatSlice::F64(s) => fill_nan_fallback_inplace(
                                s,
                                lo_vals,
                                lo_edge,
                                lo_nan,
                                n_half,
                                n_outer,
                                n_inner,
                                true,
                                parallelize,
                            ),
                        }
                    }
                }
                if let SpanBoundary::PerCol {
                    vals: ref mut hi_vals,
                    at_edge: ref mut hi_edge,
                    has_nan: ref mut hi_nan,
                } = last.hi
                {
                    match p_s {
                        FloatSlice::F32(s) => update_boundary_inplace(
                            s,
                            hi_vals,
                            hi_edge,
                            hi_nan,
                            n_half,
                            n_outer,
                            n_inner,
                            false,
                            parallelize,
                        ),
                        FloatSlice::F64(s) => update_boundary_inplace(
                            s,
                            hi_vals,
                            hi_edge,
                            hi_nan,
                            n_half,
                            n_outer,
                            n_inner,
                            false,
                            parallelize,
                        ),
                    }
                }
            }
            PendingHalfSpan::PrependInPlace => {
                let Some(first) = self.spans.first_mut() else {
                    debug_assert!(false, "PrependInPlace requires existing span");
                    return;
                };
                debug_assert_eq!(first.k_start, k_stop);
                first.k_start = k_start;
                if let SpanBoundary::PerCol {
                    vals: ref mut hi_vals,
                    at_edge: ref mut hi_edge,
                    has_nan: ref mut hi_nan,
                } = first.hi
                {
                    if *hi_nan {
                        match p_s {
                            FloatSlice::F32(s) => fill_nan_fallback_inplace(
                                s,
                                hi_vals,
                                hi_edge,
                                hi_nan,
                                n_half,
                                n_outer,
                                n_inner,
                                false,
                                parallelize,
                            ),
                            FloatSlice::F64(s) => fill_nan_fallback_inplace(
                                s,
                                hi_vals,
                                hi_edge,
                                hi_nan,
                                n_half,
                                n_outer,
                                n_inner,
                                false,
                                parallelize,
                            ),
                        }
                    }
                }
                if let SpanBoundary::PerCol {
                    vals: ref mut lo_vals,
                    at_edge: ref mut lo_edge,
                    has_nan: ref mut lo_nan,
                } = first.lo
                {
                    match p_s {
                        FloatSlice::F32(s) => update_boundary_inplace(
                            s,
                            lo_vals,
                            lo_edge,
                            lo_nan,
                            n_half,
                            n_outer,
                            n_inner,
                            true,
                            parallelize,
                        ),
                        FloatSlice::F64(s) => update_boundary_inplace(
                            s,
                            lo_vals,
                            lo_edge,
                            lo_nan,
                            n_half,
                            n_outer,
                            n_inner,
                            true,
                            parallelize,
                        ),
                    }
                }
            }
            PendingHalfSpan::Extracted(span) => self.commit_span(span),
        }
    }

    /// Validate an incoming span against existing spans without mutating state.
    pub(crate) fn validate_span(&self, incoming: &HalfPressureSpan) -> Result<()> {
        let idx = self.spans.partition_point(|s| s.k_start < incoming.k_start);
        if idx > 0 {
            let prev = &self.spans[idx - 1];
            if prev.k_stop > incoming.k_start {
                return Err(invalid_arg(format!(
                    "p_half: overlapping vertical chunk ranges [{}, {}) and [{}, {})",
                    prev.k_start, prev.k_stop, incoming.k_start, incoming.k_stop
                )));
            }
            let earlier: Vec<&HalfPressureSpan> = self.spans[..idx - 1].iter().collect();
            validate_left_neighbor(prev, incoming, &earlier, self.ncol, self.reversed)?;
        }
        if idx < self.spans.len() {
            let next = &self.spans[idx];
            if incoming.k_stop > next.k_start {
                return Err(invalid_arg(format!(
                    "p_half: overlapping vertical chunk ranges [{}, {}) and [{}, {})",
                    incoming.k_start, incoming.k_stop, next.k_start, next.k_stop
                )));
            }
            validate_right_neighbor(
                incoming,
                next,
                &self.spans[idx + 1..],
                self.ncol,
                self.reversed,
            )?;
        }
        Ok(())
    }

    /// Insert a previously validated span and coalesce with adjacent neighbors.
    pub(crate) fn commit_span(&mut self, incoming: HalfPressureSpan) {
        let idx = self.spans.partition_point(|s| s.k_start < incoming.k_start);
        self.spans.insert(idx, incoming);
        if idx + 1 < self.spans.len() && self.spans[idx].k_stop == self.spans[idx + 1].k_start {
            let right = self.spans.remove(idx + 1);
            self.spans[idx].coalesce_right(right);
        }
        if idx > 0 && self.spans[idx - 1].k_stop == self.spans[idx].k_start {
            let right = self.spans.remove(idx);
            self.spans[idx - 1].coalesce_right(right);
        }
    }

    /// Atomically validate and compute the coalesced span list for merging `other` into `self`.
    ///
    /// Returns `Ok(None)` if `other` has no spans; otherwise returns `Ok(Some(merged_spans))`.
    pub(crate) fn try_merge(&self, other: &Self) -> Result<Option<Vec<HalfPressureSpan>>> {
        if self.ncol != other.ncol || self.reversed != other.reversed {
            return Err(invalid_arg(
                "p_half: cannot merge seam trackers with mismatched ncol or ordering",
            ));
        }
        if other.spans.is_empty() {
            return Ok(None);
        }
        if self.spans.is_empty() {
            return Ok(Some(other.spans.clone()));
        }

        let mut ordered: Vec<&HalfPressureSpan> =
            Vec::with_capacity(self.spans.len() + other.spans.len());
        let (mut i, mut j) = (0, 0);
        while i < self.spans.len() && j < other.spans.len() {
            if self.spans[i].k_start <= other.spans[j].k_start {
                ordered.push(&self.spans[i]);
                i += 1;
            } else {
                ordered.push(&other.spans[j]);
                j += 1;
            }
        }
        ordered.extend(self.spans[i..].iter());
        ordered.extend(other.spans[j..].iter());

        for idx in 1..ordered.len() {
            let prev = ordered[idx - 1];
            let cur = ordered[idx];
            if prev.k_stop > cur.k_start {
                return Err(invalid_arg(format!(
                    "p_half: cannot merge overlapping vertical spans [{}, {}) and [{}, {})",
                    prev.k_start, prev.k_stop, cur.k_start, cur.k_stop
                )));
            }
            validate_left_neighbor(prev, cur, &ordered[..idx - 1], self.ncol, self.reversed)?;
        }

        let mut merged: Vec<HalfPressureSpan> = Vec::with_capacity(ordered.len());
        for span in ordered {
            if let Some(last) = merged.last_mut() {
                if last.k_stop == span.k_start {
                    last.coalesce_right(span.clone());
                    continue;
                }
            }
            merged.push(span.clone());
        }
        Ok(Some(merged))
    }

    pub(crate) fn set_spans(&mut self, spans: Vec<HalfPressureSpan>) {
        self.spans = spans;
    }

    pub(crate) fn reset(&mut self) {
        self.spans.clear();
    }

    pub(crate) fn release_working_buffers(&mut self) {
        self.spans = Vec::new();
    }

    pub(crate) fn memory_bytes(&self) -> u64 {
        let mut total = (self.spans.len() as u64)
            .saturating_mul(std::mem::size_of::<HalfPressureSpan>() as u64);
        for span in &self.spans {
            total = total
                .saturating_add(span.lo.heap_bytes())
                .saturating_add(span.hi.heap_bytes());
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::streaming_budget::{BudgetConfig, StreamingBudgetAccumulator};
    use crate::streaming_column::{
        StreamingColumnIntegralAccumulator, StreamingColumnIntegralMode,
    };

    #[test]
    fn test_hydrostatic_zero_col_rejects_non_monotonic_hybrid_and_propagates() {
        let tc = ThermodynamicConstants::default();
        let ak_bad = [0.0, 40_000.0, 20_000.0, 0.0];
        let bk_bad = [0.0, 0.2, 0.1, 1.0];
        let ps_empty: [f64; 0] = [];

        let err_strict = HydrostaticStreamState::new_hybrid(&ak_bad, &bk_bad, &ps_empty, None, tc)
            .expect_err("strict HydrostaticStreamState must reject non-monotonic ak/bk at ncol==0");
        assert!(matches!(err_strict, FullposError::InvalidArgument(_)));

        let err_tol =
            HydrostaticStreamState::new_hybrid_tolerant(&ak_bad, &bk_bad, &ps_empty, None, tc)
                .expect_err(
                    "tolerant HydrostaticStreamState must reject non-monotonic ak/bk at ncol==0",
                );
        assert!(matches!(err_tol, FullposError::InvalidArgument(_)));

        let err_budget = StreamingBudgetAccumulator::new_hybrid(
            &ak_bad,
            &bk_bad,
            &ps_empty,
            None,
            tc,
            BudgetConfig::default(),
        )
        .expect_err("StreamingBudgetAccumulator must reject non-monotonic ak/bk at ncol==0");
        assert!(matches!(err_budget, FullposError::InvalidArgument(_)));

        let err_col = StreamingColumnIntegralAccumulator::new_hybrid(
            StreamingColumnIntegralMode::Generic {
                divide_by_g: true,
                skipna: false,
            },
            &ak_bad,
            &bk_bad,
            &ps_empty,
            None,
            BoundSpec::None,
            BoundSpec::None,
            tc,
            8,
        )
        .expect_err(
            "StreamingColumnIntegralAccumulator must reject non-monotonic ak/bk at ncol==0",
        );
        assert!(matches!(err_col, FullposError::InvalidArgument(_)));
    }

    #[test]
    fn test_hydrostatic_zero_col_sets_orientation_cursor_and_zero_top() {
        let tc = ThermodynamicConstants::default();
        let ak_top = [0.0, 20_000.0, 10_000.0, 0.0];
        let bk_top = [0.0, 0.1, 0.5, 1.0];
        let ps_empty: [f64; 0] = [];

        let st_top =
            HydrostaticStreamState::new_hybrid(&ak_top, &bk_top, &ps_empty, None, tc).unwrap();
        assert_eq!(st_top.ncol(), 0);
        assert_eq!(st_top.nlev(), 3);
        assert!(!st_top.is_reversed());
        assert_eq!(st_top.cursor_k, 3);
        assert!(st_top.has_zero_top);
        assert!(st_top.ps().is_empty());

        let ak_rev: Vec<f64> = ak_top.iter().copied().rev().collect();
        let bk_rev: Vec<f64> = bk_top.iter().copied().rev().collect();
        let st_rev =
            HydrostaticStreamState::new_hybrid(&ak_rev, &bk_rev, &ps_empty, None, tc).unwrap();
        assert_eq!(st_rev.ncol(), 0);
        assert_eq!(st_rev.nlev(), 3);
        assert!(st_rev.is_reversed());
        assert_eq!(st_rev.cursor_k, 0);
        assert!(st_rev.has_zero_top);

        // Non-zero top pressure grid (reversed): top is at index nlev with ak=5000 > top_pressure
        let ak_nz_rev = [0.0, 10_000.0, 20_000.0, 5_000.0];
        let bk_nz_rev = [1.0, 0.5, 0.1, 0.0];
        let st_nz_rev =
            HydrostaticStreamState::new_hybrid(&ak_nz_rev, &bk_nz_rev, &ps_empty, None, tc)
                .unwrap();
        assert!(st_nz_rev.is_reversed());
        assert_eq!(st_nz_rev.cursor_k, 0);
        assert!(!st_nz_rev.has_zero_top);
    }

    #[test]
    fn test_validate_top_pressure_pa() {
        assert!(validate_top_pressure_pa(0.0).is_ok());
        assert!(validate_top_pressure_pa(10_000.0).is_ok());
        for bad in [f64::NAN, -1.0, -1e-9, f64::INFINITY, f64::NEG_INFINITY] {
            let err = validate_top_pressure_pa(bad).expect_err("invalid top_pressure_pa must fail");
            assert!(matches!(err, FullposError::InvalidArgument(_)));
        }
    }
}
