//! General vertical mass-weighted column integrals (`TCWV`, `IVT`, `DSE`/`MSE`/`KE`).
//!
//! Computes exact pressure-weighted vertical column integrals
//! `(1 / g) * integral_{p_top}^{p_bottom} X dp` (or `integral X dp` when `divide_by_g = false`)
//! using OpenIFS CY49R1 `YOMCST` thermodynamic constants (`RG`, `RCPD`, `RLVTT`, `RD`, `RV`):
//! - Generic [`column_integral_strided`] / [`column_integral`] over hybrid `(ak, bk, sp)`,
//!   explicit half-level `p_half` (1D or N-D), or full-level `p_full` (1D or N-D, ascending or
//!   descending, midpoint interfaces + optional `surface_pressure`), with optional partial-column
//!   bounds `[p_top, p_bottom]` and zero-branch finite fast paths + `skipna` support.
//! - Fused single-pass [`diagnose_tcwv_strided`] / [`diagnose_tcwv`] (`kg m-2`).
//! - Fused single-pass [`diagnose_ivt_strided`] / [`diagnose_ivt`] returning `(ivt_u, ivt_v, ivt)`
//!   (`kg m-1 s-1`) in one pass over `(q, u, v)` with zero 3D intermediate buffers.
//! - Fused single-pass [`diagnose_column_energy_strided`] / [`diagnose_column_energy`] returning
//!   Dry Static Energy (`DSE = c_p T + Phi`), Moist Static Energy (`MSE = DSE + L_v q`), and
//!   optional Kinetic Energy (`0.5 * (u^2 + v^2)`) (`J m-2`), computing hydrostatic `Phi_k` on
//!   the fly inside each tile (`GPHPRE` + `GPGEO` using [`fast_ln_f64`]) when `geopotential`
//!   is omitted.

use fullpos_core::{FullposError, FullposFloat, Result};
use rayon::prelude::*;

use crate::constants::{
    use_default_thermo, DefaultThermo, ThermoConstSource, ThermodynamicConstants,
};
use crate::fast_math::fast_ln_f64x4;
use crate::pp_chain::should_parallelize;
use crate::stream_state::eval_gphpre_layer_fast;

/// Concrete zero-initialized allocation and zero-copy `f64` slice view helper.
///
/// Rationale: `f32` outputs allocate directly in `f32` and accumulate in-register in `f64`,
/// while `f64` inputs expose `&[f64]` without copying via `as_f64_slice`.
pub trait ZeroAllocFloat: FullposFloat {
    /// Allocate a zeroed `Vec<Self>` of `len` elements.
    fn alloc_zeroed(len: usize) -> Vec<Self>;

    /// Borrow `slice` as `&[f64]` without copying when `Self` is `f64`, else `None`.
    fn as_f64_slice(slice: &[Self]) -> Option<&[f64]>;
}

impl ZeroAllocFloat for f32 {
    #[inline]
    fn alloc_zeroed(len: usize) -> Vec<Self> {
        vec![0.0_f32; len]
    }

    #[inline(always)]
    fn as_f64_slice(_slice: &[Self]) -> Option<&[f64]> {
        None
    }
}

impl ZeroAllocFloat for f64 {
    #[inline]
    fn alloc_zeroed(len: usize) -> Vec<Self> {
        vec![0.0_f64; len]
    }

    #[inline(always)]
    fn as_f64_slice(slice: &[Self]) -> Option<&[f64]> {
        Some(slice)
    }
}

/// Vertical pressure coordinate specification for column integration.
#[derive(Debug, Clone, Copy)]
pub enum VerticalCoord<'a, P: FullposFloat> {
    /// Hybrid model levels `p_{k+1/2} = ak[k] + bk[k] * ps` (`ak.len() == bk.len() == nlev + 1`).
    Hybrid {
        ak: &'a [f64],
        bk: &'a [f64],
        ps: &'a [f64],
    },
    /// Explicit half-level pressure interfaces (`nlev + 1` per column or shared 1D).
    HalfPressures {
        p_half: &'a [P],
        is_1d: bool,
        ps: Option<&'a [f64]>,
    },
    /// Full-level pressure centers (`nlev` per column or shared 1D, midpoint interfaces).
    FullPressures {
        p_full: &'a [P],
        is_1d: bool,
        ps: Option<&'a [f64]>,
    },
}

/// Optional partial-column integration bound (`p_top`, `p_bottom`, or `orog`).
#[derive(Debug, Clone, Copy)]
pub enum BoundSpec<'a> {
    /// No bound supplied (use full column boundary, or `0.0` for orography).
    None,
    /// Constant scalar value applied to every column.
    Scalar(f64),
    /// Per-column values laid out in `(n_outer, n_inner)` order (`len == ncol`).
    PerColumn(&'a [f64]),
}

impl BoundSpec<'_> {
    #[inline(always)]
    fn is_none(&self) -> bool {
        matches!(self, Self::None)
    }

    #[inline(always)]
    fn get(&self, col: usize) -> Option<f64> {
        match self {
            Self::None => None,
            Self::Scalar(v) => Some(*v),
            Self::PerColumn(s) => Some(s[col]),
        }
    }
}

/// Configuration for [`column_integral_strided`] and [`column_integral`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColumnIntegralConfig {
    /// Divide pressure integral by standard gravity `YOMCST::RG = 9.80665` (`true` by default).
    pub divide_by_g: bool,
    /// Skip `NaN`/non-finite layers instead of propagating `NaN` (`false` by default).
    pub skipna: bool,
}

impl Default for ColumnIntegralConfig {
    fn default() -> Self {
        Self {
            divide_by_g: true,
            skipna: false,
        }
    }
}

/// Output arrays from [`diagnose_column_energy_strided`] and [`diagnose_column_energy`].
#[derive(Debug, Clone, PartialEq)]
pub struct ColumnEnergyResult<T: FullposFloat> {
    /// Column-integrated Dry Static Energy `(1/g) * integral (c_p T + Phi) dp` [J m-2].
    pub dse: Vec<T>,
    /// Column-integrated Moist Static Energy `(1/g) * integral (c_p T + Phi + L_v q) dp` [J m-2].
    pub mse: Option<Vec<T>>,
    /// Optional column-integrated Kinetic Energy `(1/g) * integral 0.5*(u^2 + v^2) dp` [J m-2].
    pub ke: Option<Vec<T>>,
}

#[inline(always)]
fn fmin_fast(a: f64, b: f64) -> f64 {
    if a < b {
        a
    } else {
        b
    }
}

#[inline(always)]
fn fmax_fast(a: f64, b: f64) -> f64 {
    if a > b {
        a
    } else {
        b
    }
}

#[inline(always)]
fn layer_overlap(p_lo: f64, p_hi: f64, eff_top: f64, eff_bot: f64) -> f64 {
    let a = fmax_fast(p_lo, eff_top);
    let b = fmin_fast(p_hi, eff_bot);
    fmax_fast(b - a, 0.0)
}

fn validate_strided_dims(
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    values_len: usize,
    label: &str,
) -> Result<usize> {
    if nlev == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "{label}: vertical level count nlev must be positive, got nlev={nlev}"
        )));
    }
    let ncol = n_outer
        .checked_mul(n_inner)
        .ok_or_else(|| FullposError::InvalidArgument(format!("{label}: column count overflow")))?;
    let expected = ncol
        .checked_mul(nlev)
        .ok_or_else(|| FullposError::InvalidArgument(format!("{label}: values length overflow")))?;
    if values_len != expected {
        return Err(FullposError::DimensionMismatch {
            expected: expected.to_string(),
            actual: values_len.to_string(),
        });
    }
    Ok(ncol)
}

fn validate_coord_empty<P: FullposFloat>(coord: VerticalCoord<'_, P>, nlev: usize) -> Result<()> {
    match coord {
        VerticalCoord::Hybrid { ak, bk, ps } => {
            if ak.len() != nlev + 1 || bk.len() != nlev + 1 {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("ak/bk len {}", nlev + 1),
                    actual: format!("ak={}, bk={}", ak.len(), bk.len()),
                });
            }
            if !ps.is_empty() {
                return Err(FullposError::DimensionMismatch {
                    expected: "ps len 0".to_string(),
                    actual: ps.len().to_string(),
                });
            }
            Ok(())
        }
        VerticalCoord::HalfPressures { p_half, is_1d, ps } => {
            let expected = if is_1d { nlev + 1 } else { 0 };
            if p_half.len() != expected {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("p_half len {expected}"),
                    actual: p_half.len().to_string(),
                });
            }
            if let Some(ps_s) = ps {
                if !ps_s.is_empty() {
                    return Err(FullposError::DimensionMismatch {
                        expected: "ps len 0".to_string(),
                        actual: ps_s.len().to_string(),
                    });
                }
            }
            Ok(())
        }
        VerticalCoord::FullPressures { p_full, is_1d, ps } => {
            let expected = if is_1d { nlev } else { 0 };
            if p_full.len() != expected {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("p_full len {expected}"),
                    actual: p_full.len().to_string(),
                });
            }
            if let Some(ps_s) = ps {
                if !ps_s.is_empty() {
                    return Err(FullposError::DimensionMismatch {
                        expected: "ps len 0".to_string(),
                        actual: ps_s.len().to_string(),
                    });
                }
            }
            Ok(())
        }
    }
}

fn validate_nonneg_bound(bound: BoundSpec<'_>, ncol: usize, label: &str) -> Result<()> {
    match bound {
        BoundSpec::None => Ok(()),
        BoundSpec::Scalar(v) => {
            if v.is_finite() && v < 0.0 {
                return Err(FullposError::InvalidArgument(format!(
                    "{label}: pressure bound must be non-negative, got {v}"
                )));
            }
            Ok(())
        }
        BoundSpec::PerColumn(s) => {
            if s.len() != ncol {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("{label} len {ncol}"),
                    actual: s.len().to_string(),
                });
            }
            for (j, &v) in s.iter().enumerate() {
                if v.is_finite() && v < 0.0 {
                    return Err(FullposError::InvalidArgument(format!(
                        "{label}: pressure bound must be non-negative at column {j}, got {v}"
                    )));
                }
            }
            Ok(())
        }
    }
}

fn validate_orog_spec(orog: BoundSpec<'_>, ncol: usize) -> Result<()> {
    match orog {
        BoundSpec::None | BoundSpec::Scalar(_) => Ok(()),
        BoundSpec::PerColumn(s) => {
            if s.len() != ncol {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("orography_geopotential len {ncol}"),
                    actual: s.len().to_string(),
                });
            }
            Ok(())
        }
    }
}

fn validate_bound_pair(p_top: BoundSpec<'_>, p_bottom: BoundSpec<'_>, ncol: usize) -> Result<()> {
    validate_nonneg_bound(p_top, ncol, "p_top")?;
    validate_nonneg_bound(p_bottom, ncol, "p_bottom")?;
    match (p_top, p_bottom) {
        (BoundSpec::Scalar(t), BoundSpec::Scalar(b)) => {
            if t.is_finite() && b.is_finite() && t > b {
                return Err(FullposError::InvalidArgument(format!(
                    "p_top ({t}) must be <= p_bottom ({b})"
                )));
            }
        }
        (BoundSpec::None, _) | (_, BoundSpec::None) => {}
        _ => {
            for j in 0..ncol {
                if let (Some(t), Some(b)) = (p_top.get(j), p_bottom.get(j)) {
                    if t.is_finite() && b.is_finite() && t > b {
                        return Err(FullposError::InvalidArgument(format!(
                            "p_top ({t}) must be <= p_bottom ({b}) at column {j}"
                        )));
                    }
                }
            }
        }
    }
    Ok(())
}

fn validate_surface_pressures(ps: &[f64], ncol: usize) -> Result<(f64, f64)> {
    if ps.len() != ncol {
        return Err(FullposError::DimensionMismatch {
            expected: format!("surface_pressure len {ncol}"),
            actual: ps.len().to_string(),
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
    Ok((ps_min, ps_max))
}

/// Precomputed `O(nlev)` hybrid layer thickness coefficients `(da_k, db_k)` and optional
/// pure-pressure top prefix for on-the-fly `GPHPRE` + `GPGEO`.
struct HybridPrecomp<'a> {
    ak: &'a [f64],
    bk: &'a [f64],
    da: Vec<f64>,
    db: Vec<f64>,
    reversed: bool,
    has_zero_top: bool,
    n_pure_p: usize,
    prefix_dp: Vec<f64>,
    prefix_lnpr: Vec<f64>,
    prefix_alph: Vec<f64>,
}

impl<'a> HybridPrecomp<'a> {
    fn new(
        ak: &'a [f64],
        bk: &'a [f64],
        nlev: usize,
        ps: &[f64],
        ncol: usize,
        top_pressure: f64,
    ) -> Result<Self> {
        if ak.len() != nlev + 1 || bk.len() != nlev + 1 {
            return Err(FullposError::DimensionMismatch {
                expected: format!("ak/bk len {}", nlev + 1),
                actual: format!("ak={}, bk={}", ak.len(), bk.len()),
            });
        }
        for (k, (&a, &b)) in ak.iter().zip(bk.iter()).enumerate() {
            if !a.is_finite() || !b.is_finite() {
                return Err(FullposError::InvalidArgument(format!(
                    "non-finite hybrid coefficient at half level {k} (a={a}, b={b})"
                )));
            }
        }
        let (ps_min, ps_max) = validate_surface_pressures(ps, ncol)?;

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
            while n_pure_p + 1 < nlev && bk[n_pure_p] == 0.0 && bk[n_pure_p + 1] == 0.0 {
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

        Ok(Self {
            ak,
            bk,
            da,
            db,
            reversed,
            has_zero_top,
            n_pure_p,
            prefix_dp,
            prefix_lnpr,
            prefix_alph,
        })
    }

    #[inline(always)]
    fn layer_bounds(&self, k: usize, ps: f64) -> (f64, f64) {
        let p0 = self.ak[k] + self.bk[k] * ps;
        let p1 = self.ak[k + 1] + self.bk[k + 1] * ps;
        if !self.reversed {
            (p0, p1)
        } else {
            (p1, p0)
        }
    }
}

/// Precomputed 1D pressure-grid half-level geometry (`p_lo[k] < p_hi[k]`, `dp[k] > 0`).
struct Pressure1D {
    p_lo: Vec<f64>,
    p_hi: Vec<f64>,
    dp: Vec<f64>,
    reversed: bool,
    active_range: (usize, usize),
    eff_weights: Option<Vec<f64>>,
}

impl Pressure1D {
    fn from_half<P: FullposFloat>(
        p_half: &[P],
        nlev: usize,
        p_top: BoundSpec<'_>,
        p_bottom: BoundSpec<'_>,
        has_ps: bool,
    ) -> Result<Self> {
        if p_half.len() != nlev + 1 {
            return Err(FullposError::DimensionMismatch {
                expected: format!("p_half len {}", nlev + 1),
                actual: p_half.len().to_string(),
            });
        }
        let first = p_half[0].to_f64();
        let last = p_half[nlev].to_f64();
        if !first.is_finite() || !last.is_finite() || first < 0.0 || last < 0.0 {
            return Err(FullposError::InvalidArgument(
                "1D half-level pressures must be finite and non-negative".to_string(),
            ));
        }
        let reversed = if last > first {
            false
        } else if last < first {
            true
        } else {
            return Err(FullposError::InvalidArgument(format!(
                "1D half-level pressures must be strictly monotonic (endpoints equal: {first})"
            )));
        };

        let mut prev = first;
        for (k, p) in p_half.iter().enumerate().skip(1) {
            let v = p.to_f64();
            if !v.is_finite() || v < 0.0 || (!reversed && v <= prev) || (reversed && v >= prev) {
                return Err(FullposError::InvalidArgument(format!(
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

        Self::finalize(p_lo, p_hi, dp, reversed, p_top, p_bottom, has_ps)
    }

    fn from_full<P: FullposFloat>(
        p_full: &[P],
        nlev: usize,
        p_top: BoundSpec<'_>,
        p_bottom: BoundSpec<'_>,
        has_ps: bool,
    ) -> Result<Self> {
        if p_full.len() != nlev {
            return Err(FullposError::DimensionMismatch {
                expected: format!("p_full len {nlev}"),
                actual: p_full.len().to_string(),
            });
        }
        if nlev < 2 {
            return Err(FullposError::InvalidArgument(
                "1D full-level pressure grid requires at least 2 levels to infer midpoint interfaces; pass half_pressures explicitly for a single layer".to_string(),
            ));
        }
        let first = p_full[0].to_f64();
        let last = p_full[nlev - 1].to_f64();
        if !first.is_finite() || !last.is_finite() || first < 0.0 || last < 0.0 {
            return Err(FullposError::InvalidArgument(
                "1D full-level pressures must be finite and non-negative".to_string(),
            ));
        }
        let reversed = if last > first {
            false
        } else if last < first {
            true
        } else {
            return Err(FullposError::InvalidArgument(format!(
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
                    return Err(FullposError::InvalidArgument(format!(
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
                    return Err(FullposError::InvalidArgument(format!(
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

        Self::finalize(p_lo, p_hi, dp, reversed, p_top, p_bottom, has_ps)
    }

    fn finalize(
        p_lo: Vec<f64>,
        p_hi: Vec<f64>,
        dp: Vec<f64>,
        reversed: bool,
        p_top: BoundSpec<'_>,
        p_bottom: BoundSpec<'_>,
        has_ps: bool,
    ) -> Result<Self> {
        let nlev = dp.len();

        if has_ps
            || matches!(p_top, BoundSpec::PerColumn(_))
            || matches!(p_bottom, BoundSpec::PerColumn(_))
        {
            return Ok(Self {
                p_lo,
                p_hi,
                dp,
                reversed,
                active_range: (0, nlev),
                eff_weights: None,
            });
        }

        // Scalar or no bounds without per-column surface pressure: precompute O(nlev) weights!
        if p_top.is_none() && p_bottom.is_none() {
            return Ok(Self {
                p_lo,
                p_hi,
                dp,
                reversed,
                active_range: (0, nlev),
                eff_weights: None,
            });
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
            // NaN scalar bound: represent via empty/NaN path
            return Ok(Self {
                p_lo,
                p_hi,
                dp,
                reversed,
                active_range: (0, 0),
                eff_weights: Some(vec![f64::NAN; nlev]),
            });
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
        Ok(Self {
            p_lo,
            p_hi,
            dp,
            reversed,
            active_range,
            eff_weights: Some(eff_w),
        })
    }
}

/// Resolved per-column pressure intervals `[p_lo[k], p_hi[k]]` in original layer order `0..nlev`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NdColStatus {
    AllValid { reversed: bool },
    HasMaskedLayers { reversed: bool },
    AllMasked,
}

struct NdPressureScratch {
    p_lo: Vec<f64>,
    p_hi: Vec<f64>,
    dp: Vec<f64>,
    fin_idx: Vec<usize>,
    fin_val: Vec<f64>,
    edges: Vec<f64>,
}

impl NdPressureScratch {
    fn new(nlev: usize) -> Self {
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

/// Detect orientation from first & last **finite** endpoints in `vals`, validate strict
/// monotonicity of all finite elements, and return `(reversed, first_fin, last_fin, all_finite)`.
#[inline]
fn detect_nd_orientation<P: FullposFloat>(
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
                return Err(FullposError::InvalidArgument(format!(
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
        return Err(FullposError::InvalidArgument(format!(
            "{label}: pressures must be strictly monotonic (finite endpoints equal: {v0})"
        )));
    };
    let mut prev = v0;
    for (offset, p) in vals[i0 + 1..=i1].iter().enumerate() {
        let k = i0 + 1 + offset;
        let v = p.to_f64();
        if v.is_finite() {
            if (!reversed && v <= prev) || (reversed && v >= prev) {
                return Err(FullposError::InvalidArgument(format!(
                    "{label}: pressures must be strictly monotonic (index {k}: {prev} -> {v})"
                )));
            }
            prev = v;
        }
    }
    Ok(Some((reversed, i0, i1, fin_count == n)))
}

fn prepare_nd_half_col<P: FullposFloat>(
    p_half_col: &[P],
    nlev: usize,
    skipna: bool,
    scratch: &mut NdPressureScratch,
) -> Result<NdColStatus> {
    debug_assert_eq!(p_half_col.len(), nlev + 1);
    // Fast path when endpoints are finite and all interior values are finite.
    let f0 = p_half_col[0].to_f64();
    let fl = p_half_col[nlev].to_f64();
    if f0.is_finite() && fl.is_finite() && f0 >= 0.0 && fl >= 0.0 && f0 != fl {
        let reversed = fl < f0;
        let mut prev = f0;
        let mut all_ok = true;
        for k in 0..nlev {
            let b = p_half_col[k + 1].to_f64();
            if !b.is_finite() || b < 0.0 {
                all_ok = false;
                break;
            }
            if (!reversed && b <= prev) || (reversed && b >= prev) {
                return Err(FullposError::InvalidArgument(format!(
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
    if i0 == i1 {
        return Ok(NdColStatus::AllMasked);
    }
    if !all_finite && !skipna {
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

fn prepare_nd_full_col<P: FullposFloat>(
    p_full_col: &[P],
    nlev: usize,
    skipna: bool,
    scratch: &mut NdPressureScratch,
) -> Result<NdColStatus> {
    debug_assert_eq!(p_full_col.len(), nlev);
    if nlev < 2 {
        return Err(FullposError::InvalidArgument(
            "p_full: full-level pressure grid requires at least 2 levels; pass half_pressures explicitly for a single layer".to_string(),
        ));
    }

    // Fast path when endpoints are finite and all levels are finite.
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
                return Err(FullposError::InvalidArgument(format!(
                    "p_full: pressures must be strictly monotonic (index {k}: {prev} -> {v})"
                )));
            }
            scratch.fin_val.push(v);
            prev = v;
        }
        if all_ok {
            if !reversed {
                let top = fmax_fast(
                    0.0,
                    scratch.fin_val[0] - 0.5 * (scratch.fin_val[1] - scratch.fin_val[0]),
                );
                let mut lo = top;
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
                // Descending: k=0 is largest pressure, k=nlev-1 is smallest pressure.
                let bot = scratch.fin_val[0] + 0.5 * (scratch.fin_val[0] - scratch.fin_val[1]);
                let mut hi = bot;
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
    if i0 == i1 {
        return Ok(NdColStatus::AllMasked);
    }
    if !all_finite && !skipna {
        return Ok(NdColStatus::AllMasked);
    }

    // Collect finite levels in ascending order to build midpoint interfaces.
    scratch.fin_idx.clear();
    scratch.fin_val.clear();
    if !reversed {
        for (offset, p) in p_full_col[i0..=i1].iter().enumerate() {
            let k = i0 + offset;
            let v = p.to_f64();
            if v.is_finite() {
                scratch.fin_idx.push(k);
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

/// Resolve effective `[eff_top, eff_bot]` and whether `p_full` extends bottom boundary to `ps`.
#[inline(always)]
fn resolve_col_bounds(
    col_top: f64,
    col_bot: f64,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    ps: Option<f64>,
    extend_to_ps: bool,
    j: usize,
) -> Option<(f64, f64, f64)> {
    let t = match p_top.get(j) {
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
    let b = match p_bottom.get(j) {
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

#[inline(always)]
fn finalize_scalar(acc: f64, divide_by_g: bool, rg: f64) -> f64 {
    if divide_by_g {
        acc / rg
    } else {
        acc
    }
}

/// Worker-reused scratch buffers for strided `(n_outer, nlev, n_inner)` and 2D tiles.
struct IntegralScratch<P: FullposFloat> {
    nd: NdPressureScratch,
    p_row: Vec<P>,
    acc0: Vec<f64>,
    acc1: Vec<f64>,
    acc2: Vec<f64>,
    phi_bot: Vec<f64>,
    et_tile: Vec<f64>,
    eb_tile: Vec<f64>,
    col_valid: Vec<bool>,
    // Per-column gathered buffer only for N-D pressures in `n_inner > 1` or `skipna` fallback
    p_col_tmp: Vec<P>,
}

impl<P: FullposFloat> IntegralScratch<P> {
    fn new(nlev: usize, has_nd_p: bool, is_half_nd: bool, strided_tile: usize) -> Self {
        let p_len = if has_nd_p {
            nlev + usize::from(is_half_nd)
        } else {
            0
        };
        Self {
            nd: NdPressureScratch::new(nlev),
            p_row: vec![P::from_f64(0.0); p_len * strided_tile],
            acc0: vec![0.0_f64; strided_tile],
            acc1: vec![0.0_f64; strided_tile],
            acc2: vec![0.0_f64; strided_tile],
            phi_bot: vec![0.0_f64; strided_tile],
            et_tile: vec![0.0_f64; strided_tile],
            eb_tile: vec![0.0_f64; strided_tile],
            col_valid: vec![true; strided_tile],
            p_col_tmp: vec![P::from_f64(0.0); p_len],
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_pressure_1d_or_nd_weights(
    p_lo: &[f64],
    p_hi: &[f64],
    reversed: bool,
    extend_to_ps: bool,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    ps: Option<f64>,
    j: usize,
    out_w: &mut [f64],
) -> Option<()> {
    let nlev = p_lo.len();
    // Find top-most and bottom-most finite layer bounds.
    let (mut col_top, mut col_bot) = (f64::INFINITY, 0.0_f64);
    let mut bottom_k = nlev;
    for k in 0..nlev {
        let lo = p_lo[k];
        let hi = p_hi[k];
        if lo.is_finite() && hi.is_finite() {
            if lo < col_top {
                col_top = lo;
            }
            if hi >= col_bot {
                col_bot = hi;
                bottom_k = k;
            }
        }
    }
    if bottom_k == nlev {
        return None;
    }
    let _ = reversed;
    let (et, eb, _) = resolve_col_bounds(col_top, col_bot, p_top, p_bottom, ps, extend_to_ps, j)?;
    for k in 0..nlev {
        let lo = p_lo[k];
        let hi = p_hi[k];
        if !lo.is_finite() || !hi.is_finite() {
            out_w[k] = f64::NAN;
        } else {
            let effective_hi = if extend_to_ps && k == bottom_k {
                if let Some(p_s) = ps {
                    if p_s > hi {
                        p_s
                    } else {
                        hi
                    }
                } else {
                    hi
                }
            } else {
                hi
            };
            out_w[k] = layer_overlap(lo, effective_hi, et, eb);
        }
    }
    Some(())
}

/// Integrate one column `[0..nlev]` with `skipna` handling over explicit weights `w[0..nlev]`.
#[inline]
fn integrate_col_with_weights<T: ZeroAllocFloat>(
    col: &[T],
    w: &[f64],
    skipna: bool,
    divide_by_g: bool,
    rg: f64,
) -> f64 {
    let nlev = col.len();
    let mut sum = 0.0_f64;
    let mut any_finite = false;
    let mut any_pos = false;
    for k in 0..nlev {
        let wk = w[k];
        if !wk.is_finite() {
            if !skipna {
                return f64::NAN;
            }
            continue;
        }
        if wk > 0.0 {
            any_pos = true;
            let v = col[k].to_f64();
            if v.is_finite() {
                sum += v * wk;
                any_finite = true;
            } else if !skipna {
                return f64::NAN;
            }
        }
    }
    if skipna && any_pos && !any_finite {
        return f64::NAN;
    }
    finalize_scalar(sum, divide_by_g, rg)
}

/// Core generic strided column integral `(1/g) * integral_{p_top}^{p_bottom} X dp`.
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn column_integral_strided<T: ZeroAllocFloat, P: FullposFloat>(
    values: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    config: ColumnIntegralConfig,
) -> Result<Vec<T>> {
    column_integral_strided_with_constants(
        values,
        n_outer,
        nlev,
        n_inner,
        coord,
        p_top,
        p_bottom,
        config,
        &ThermodynamicConstants::default(),
    )
}

/// Core generic strided column integral `(1/g) * integral_{p_top}^{p_bottom} X dp` with custom
/// [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn column_integral_strided_with_constants<T: ZeroAllocFloat, P: FullposFloat>(
    values: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    config: ColumnIntegralConfig,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    if use_default_thermo(Some(constants)) {
        column_integral_strided_impl(
            values,
            n_outer,
            nlev,
            n_inner,
            coord,
            p_top,
            p_bottom,
            config,
            DefaultThermo,
        )
    } else {
        column_integral_strided_impl(
            values,
            n_outer,
            nlev,
            n_inner,
            coord,
            p_top,
            p_bottom,
            config,
            constants.into_effective_custom()?,
        )
    }
}

#[allow(clippy::too_many_arguments, private_bounds)]
fn column_integral_strided_impl<T: ZeroAllocFloat, P: FullposFloat, C: ThermoConstSource>(
    values: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    config: ColumnIntegralConfig,
    thermo: C,
) -> Result<Vec<T>> {
    let rg = thermo.g();
    let ncol = validate_strided_dims(n_outer, nlev, n_inner, values.len(), "column_integral")?;
    validate_bound_pair(p_top, p_bottom, ncol)?;
    if ncol == 0 {
        validate_coord_empty(coord, nlev)?;
        return Ok(Vec::new());
    }

    let mut out = T::alloc_zeroed(ncol);
    let divide_by_g = config.divide_by_g;
    let skipna = config.skipna;
    let has_bounds = !p_top.is_none() || !p_bottom.is_none();

    match coord {
        VerticalCoord::Hybrid { ak, bk, ps } => {
            let hyb = HybridPrecomp::new(ak, bk, nlev, ps, ncol, thermo.top_pressure())?;
            let da = &hyb.da;
            let db = &hyb.db;

            if n_inner == 1 {
                let run_tile = |col_start: usize, out_chunk: &mut [T]| {
                    for (lj, dst) in out_chunk.iter_mut().enumerate() {
                        let j = col_start + lj;
                        let ps_j = ps[j];
                        let col = &values[j * nlev..(j + 1) * nlev];

                        if !has_bounds {
                            let mut sum = 0.0_f64;
                            if let Some(col_f64) = T::as_f64_slice(col) {
                                for k in 0..nlev {
                                    sum += col_f64[k] * (da[k] + db[k] * ps_j);
                                }
                            } else {
                                for k in 0..nlev {
                                    sum += col[k].to_f64() * (da[k] + db[k] * ps_j);
                                }
                            }
                            if skipna && !sum.is_finite() {
                                let mut s2 = 0.0_f64;
                                let mut any = false;
                                for k in 0..nlev {
                                    let v = col[k].to_f64();
                                    if v.is_finite() {
                                        s2 += v * (da[k] + db[k] * ps_j);
                                        any = true;
                                    }
                                }
                                sum = if any { s2 } else { f64::NAN };
                            }
                            *dst = T::from_f64(finalize_scalar(sum, divide_by_g, rg));
                        } else {
                            let col_top = if !hyb.reversed {
                                ak[0] + bk[0] * ps_j
                            } else {
                                ak[nlev] + bk[nlev] * ps_j
                            };
                            let col_bot = if !hyb.reversed {
                                ak[nlev] + bk[nlev] * ps_j
                            } else {
                                ak[0] + bk[0] * ps_j
                            };
                            let Some((et, eb, _)) = resolve_col_bounds(
                                col_top, col_bot, p_top, p_bottom, None, false, j,
                            ) else {
                                *dst = T::from_f64(f64::NAN);
                                continue;
                            };
                            let mut sum = 0.0_f64;
                            let mut any = false;
                            let mut nan_hit = false;
                            for (k, c_val) in col.iter().enumerate() {
                                let (lo, hi) = hyb.layer_bounds(k, ps_j);
                                let w = layer_overlap(lo, hi, et, eb);
                                if w > 0.0 {
                                    let v = c_val.to_f64();
                                    if v.is_finite() {
                                        sum += v * w;
                                        any = true;
                                    } else if !skipna {
                                        nan_hit = true;
                                        break;
                                    }
                                }
                            }
                            let res = if nan_hit || (skipna && !any && et < eb) {
                                f64::NAN
                            } else {
                                finalize_scalar(sum, divide_by_g, rg)
                            };
                            *dst = T::from_f64(res);
                        }
                    }
                };

                if should_parallelize(ncol * nlev) {
                    let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();
                    out.par_chunks_mut(vertical_tile)
                        .enumerate()
                        .for_each(|(t, chunk)| run_tile(t * vertical_tile, chunk));
                } else {
                    run_tile(0, &mut out);
                }
                return Ok(out);
            }

            // Strided n_inner > 1 (e.g. axis=0): zero-transpose L1-cached unit-stride accumulation.
            let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
            let mut tiles: Vec<(usize, usize, &mut [T])> =
                Vec::with_capacity(n_outer * n_inner.div_ceil(strided_tile));
            for (o, out_o) in out.chunks_exact_mut(n_inner).enumerate() {
                for (t_idx, seg) in out_o.chunks_mut(strided_tile).enumerate() {
                    tiles.push((o, t_idx * strided_tile, seg));
                }
            }

            let run_strided =
                |scratch: &mut IntegralScratch<P>,
                 (o, col_start, out_seg): (usize, usize, &mut [T])| {
                    let tile_cols = out_seg.len();
                    let ps_row = &ps[o * n_inner + col_start..o * n_inner + col_start + tile_cols];

                    if !has_bounds {
                        scratch.acc0[..tile_cols].fill(0.0);
                        let v_base = o * nlev * n_inner + col_start;
                        for k in 0..nlev {
                            let da_k = da[k];
                            let db_k = db[k];
                            let row =
                                &values[v_base + k * n_inner..v_base + k * n_inner + tile_cols];
                            if let Some(row_f64) = T::as_f64_slice(row) {
                                for lj in 0..tile_cols {
                                    scratch.acc0[lj] += row_f64[lj] * (da_k + db_k * ps_row[lj]);
                                }
                            } else {
                                for lj in 0..tile_cols {
                                    scratch.acc0[lj] +=
                                        row[lj].to_f64() * (da_k + db_k * ps_row[lj]);
                                }
                            }
                        }
                        if skipna {
                            for lj in 0..tile_cols {
                                if !scratch.acc0[lj].is_finite() {
                                    let ps_j = ps_row[lj];
                                    let mut s2 = 0.0_f64;
                                    let mut any = false;
                                    for k in 0..nlev {
                                        let v = values[(o * nlev + k) * n_inner + col_start + lj]
                                            .to_f64();
                                        if v.is_finite() {
                                            s2 += v * (da[k] + db[k] * ps_j);
                                            any = true;
                                        }
                                    }
                                    scratch.acc0[lj] = if any { s2 } else { f64::NAN };
                                }
                            }
                        }
                        for lj in 0..tile_cols {
                            out_seg[lj] =
                                T::from_f64(finalize_scalar(scratch.acc0[lj], divide_by_g, rg));
                        }
                    } else {
                        for lj in 0..tile_cols {
                            let j = o * n_inner + col_start + lj;
                            let ps_j = ps_row[lj];
                            let col_top = if !hyb.reversed {
                                ak[0] + bk[0] * ps_j
                            } else {
                                ak[nlev] + bk[nlev] * ps_j
                            };
                            let col_bot = if !hyb.reversed {
                                ak[nlev] + bk[nlev] * ps_j
                            } else {
                                ak[0] + bk[0] * ps_j
                            };
                            if let Some((et, eb, _)) = resolve_col_bounds(
                                col_top, col_bot, p_top, p_bottom, None, false, j,
                            ) {
                                scratch.et_tile[lj] = et;
                                scratch.eb_tile[lj] = eb;
                                scratch.col_valid[lj] = true;
                                scratch.acc0[lj] = 0.0;
                                scratch.acc1[lj] = 0.0; // finite count
                            } else {
                                scratch.col_valid[lj] = false;
                                scratch.acc0[lj] = f64::NAN;
                            }
                        }
                        let v_base = o * nlev * n_inner + col_start;
                        for k in 0..nlev {
                            let a0 = ak[k];
                            let b0 = bk[k];
                            let a1 = ak[k + 1];
                            let b1 = bk[k + 1];
                            let row =
                                &values[v_base + k * n_inner..v_base + k * n_inner + tile_cols];
                            for lj in 0..tile_cols {
                                if !scratch.col_valid[lj] {
                                    continue;
                                }
                                let ps_j = ps_row[lj];
                                let p0 = a0 + b0 * ps_j;
                                let p1 = a1 + b1 * ps_j;
                                let (lo, hi) = if !hyb.reversed { (p0, p1) } else { (p1, p0) };
                                let w =
                                    layer_overlap(lo, hi, scratch.et_tile[lj], scratch.eb_tile[lj]);
                                if w > 0.0 {
                                    let v = row[lj].to_f64();
                                    if v.is_finite() {
                                        scratch.acc0[lj] += v * w;
                                        scratch.acc1[lj] += 1.0;
                                    } else if !skipna {
                                        scratch.acc0[lj] = f64::NAN;
                                        scratch.col_valid[lj] = false;
                                    }
                                }
                            }
                        }
                        for lj in 0..tile_cols {
                            let val = if skipna
                                && scratch.col_valid[lj]
                                && scratch.acc1[lj] == 0.0
                                && scratch.et_tile[lj] < scratch.eb_tile[lj]
                            {
                                f64::NAN
                            } else {
                                finalize_scalar(scratch.acc0[lj], divide_by_g, rg)
                            };
                            out_seg[lj] = T::from_f64(val);
                        }
                    }
                };

            if should_parallelize(ncol * nlev) {
                tiles.into_par_iter().for_each_init(
                    || IntegralScratch::<P>::new(nlev, false, false, strided_tile),
                    run_strided,
                );
            } else {
                let mut scratch = IntegralScratch::<P>::new(nlev, false, false, strided_tile);
                for tile in tiles {
                    run_strided(&mut scratch, tile);
                }
            }
            Ok(out)
        }

        VerticalCoord::HalfPressures {
            p_half,
            is_1d: true,
            ps,
        }
        | VerticalCoord::FullPressures {
            p_full: p_half,
            is_1d: true,
            ps,
        } => {
            let is_full = matches!(coord, VerticalCoord::FullPressures { .. });
            if let Some(ps_slice) = ps {
                validate_surface_pressures(ps_slice, ncol)?;
            }
            let p1d = if is_full {
                Pressure1D::from_full(p_half, nlev, p_top, p_bottom, ps.is_some())?
            } else {
                Pressure1D::from_half(p_half, nlev, p_top, p_bottom, ps.is_some())?
            };

            // Fast 1D weights path when no ps and no per-column bounds!
            let fast_weights = if !has_bounds && ps.is_none() {
                Some((&p1d.dp[..], (0, nlev)))
            } else if let Some(ref w) = p1d.eff_weights {
                Some((&w[..], p1d.active_range))
            } else {
                None
            };

            if let Some((weights, (k_start, k_end))) = fast_weights {
                // Check if scalar NaN bound was flagged
                if !weights.is_empty() && k_start == 0 && k_end == 0 && weights[0].is_nan() {
                    out.fill(T::from_f64(f64::NAN));
                    return Ok(out);
                }

                if n_inner == 1 {
                    let run_tile = |col_start: usize, out_chunk: &mut [T]| {
                        for (lj, dst) in out_chunk.iter_mut().enumerate() {
                            let j = col_start + lj;
                            let col = &values[j * nlev..(j + 1) * nlev];
                            let mut sum = 0.0_f64;
                            if let Some(col_f64) = T::as_f64_slice(col) {
                                for k in k_start..k_end {
                                    sum += col_f64[k] * weights[k];
                                }
                            } else {
                                for k in k_start..k_end {
                                    sum += col[k].to_f64() * weights[k];
                                }
                            }
                            if skipna && !sum.is_finite() {
                                let mut s2 = 0.0_f64;
                                let mut any = false;
                                for k in k_start..k_end {
                                    if weights[k] > 0.0 {
                                        let v = col[k].to_f64();
                                        if v.is_finite() {
                                            s2 += v * weights[k];
                                            any = true;
                                        }
                                    }
                                }
                                sum = if any { s2 } else { f64::NAN };
                            }
                            *dst = T::from_f64(finalize_scalar(sum, divide_by_g, rg));
                        }
                    };
                    if should_parallelize(ncol * nlev) {
                        let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();
                        out.par_chunks_mut(vertical_tile)
                            .enumerate()
                            .for_each(|(t, c)| run_tile(t * vertical_tile, c));
                    } else {
                        run_tile(0, &mut out);
                    }
                    return Ok(out);
                }

                // Strided n_inner > 1 with 1D precomputed weights: maximally vectorizable!
                let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
                let mut tiles: Vec<(usize, usize, &mut [T])> =
                    Vec::with_capacity(n_outer * n_inner.div_ceil(strided_tile));
                for (o, out_o) in out.chunks_exact_mut(n_inner).enumerate() {
                    for (t_idx, seg) in out_o.chunks_mut(strided_tile).enumerate() {
                        tiles.push((o, t_idx * strided_tile, seg));
                    }
                }
                let run_strided =
                    |scratch: &mut IntegralScratch<P>,
                     (o, col_start, out_seg): (usize, usize, &mut [T])| {
                        let tile_cols = out_seg.len();
                        scratch.acc0[..tile_cols].fill(0.0);
                        let v_base = o * nlev * n_inner + col_start;
                        for k in k_start..k_end {
                            let wk = weights[k];
                            let row =
                                &values[v_base + k * n_inner..v_base + k * n_inner + tile_cols];
                            if let Some(row_f64) = T::as_f64_slice(row) {
                                for lj in 0..tile_cols {
                                    scratch.acc0[lj] += row_f64[lj] * wk;
                                }
                            } else {
                                for lj in 0..tile_cols {
                                    scratch.acc0[lj] += row[lj].to_f64() * wk;
                                }
                            }
                        }
                        if skipna {
                            for lj in 0..tile_cols {
                                if !scratch.acc0[lj].is_finite() {
                                    let mut s2 = 0.0_f64;
                                    let mut any = false;
                                    for k in k_start..k_end {
                                        if weights[k] > 0.0 {
                                            let v = values
                                                [(o * nlev + k) * n_inner + col_start + lj]
                                                .to_f64();
                                            if v.is_finite() {
                                                s2 += v * weights[k];
                                                any = true;
                                            }
                                        }
                                    }
                                    scratch.acc0[lj] = if any { s2 } else { f64::NAN };
                                }
                            }
                        }
                        for lj in 0..tile_cols {
                            out_seg[lj] =
                                T::from_f64(finalize_scalar(scratch.acc0[lj], divide_by_g, rg));
                        }
                    };
                if should_parallelize(ncol * nlev) {
                    tiles.into_par_iter().for_each_init(
                        || IntegralScratch::<P>::new(nlev, false, false, strided_tile),
                        run_strided,
                    );
                } else {
                    let mut scratch = IntegralScratch::<P>::new(nlev, false, false, strided_tile);
                    for tile in tiles {
                        run_strided(&mut scratch, tile);
                    }
                }
                return Ok(out);
            }

            // 1D pressures with per-column ps or per-column bounds
            if n_inner == 1 {
                let run_tile =
                    |scratch: &mut IntegralScratch<P>, col_start: usize, out_chunk: &mut [T]| {
                        for (lj, dst) in out_chunk.iter_mut().enumerate() {
                            let j = col_start + lj;
                            let ps_j = ps.map(|s| s[j]);
                            if compute_pressure_1d_or_nd_weights(
                                &p1d.p_lo,
                                &p1d.p_hi,
                                p1d.reversed,
                                is_full,
                                p_top,
                                p_bottom,
                                ps_j,
                                j,
                                &mut scratch.nd.dp,
                            )
                            .is_none()
                            {
                                *dst = T::from_f64(f64::NAN);
                                continue;
                            }
                            let col = &values[j * nlev..(j + 1) * nlev];
                            *dst = T::from_f64(integrate_col_with_weights(
                                col,
                                &scratch.nd.dp,
                                skipna,
                                divide_by_g,
                                rg,
                            ));
                        }
                    };
                if should_parallelize(ncol * nlev) {
                    let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();
                    out.par_chunks_mut(vertical_tile).enumerate().for_each_init(
                        || IntegralScratch::<P>::new(nlev, false, false, 0),
                        |sc, (t, c)| run_tile(sc, t * vertical_tile, c),
                    );
                } else {
                    let mut sc = IntegralScratch::<P>::new(nlev, false, false, 0);
                    run_tile(&mut sc, 0, &mut out);
                }
                return Ok(out);
            }

            let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
            let mut tiles: Vec<(usize, usize, &mut [T])> =
                Vec::with_capacity(n_outer * n_inner.div_ceil(strided_tile));
            for (o, out_o) in out.chunks_exact_mut(n_inner).enumerate() {
                for (t_idx, seg) in out_o.chunks_mut(strided_tile).enumerate() {
                    tiles.push((o, t_idx * strided_tile, seg));
                }
            }
            let run_strided =
                |scratch: &mut IntegralScratch<P>,
                 (o, col_start, out_seg): (usize, usize, &mut [T])| {
                    let tile_cols = out_seg.len();
                    let col_top = if !p1d.reversed {
                        p1d.p_lo[0]
                    } else {
                        p1d.p_lo[nlev - 1]
                    };
                    let col_bot = if !p1d.reversed {
                        p1d.p_hi[nlev - 1]
                    } else {
                        p1d.p_hi[0]
                    };
                    let bottom_k = if !p1d.reversed { nlev - 1 } else { 0 };

                    for lj in 0..tile_cols {
                        let j = o * n_inner + col_start + lj;
                        let ps_j = ps.map(|s| s[j]);
                        if let Some((et, eb, _)) =
                            resolve_col_bounds(col_top, col_bot, p_top, p_bottom, ps_j, is_full, j)
                        {
                            scratch.et_tile[lj] = et;
                            scratch.eb_tile[lj] = eb;
                            scratch.col_valid[lj] = true;
                            scratch.acc0[lj] = 0.0;
                            scratch.acc1[lj] = 0.0;
                        } else {
                            scratch.col_valid[lj] = false;
                            scratch.acc0[lj] = f64::NAN;
                        }
                    }
                    let v_base = o * nlev * n_inner + col_start;
                    for k in 0..nlev {
                        let lo = p1d.p_lo[k];
                        let hi = p1d.p_hi[k];
                        let row = &values[v_base + k * n_inner..v_base + k * n_inner + tile_cols];
                        for lj in 0..tile_cols {
                            if !scratch.col_valid[lj] {
                                continue;
                            }
                            let effective_hi = if is_full && k == bottom_k {
                                if let Some(ps_s) = ps {
                                    let p_s = ps_s[o * n_inner + col_start + lj];
                                    if p_s > hi {
                                        p_s
                                    } else {
                                        hi
                                    }
                                } else {
                                    hi
                                }
                            } else {
                                hi
                            };
                            let w = layer_overlap(
                                lo,
                                effective_hi,
                                scratch.et_tile[lj],
                                scratch.eb_tile[lj],
                            );
                            if w > 0.0 {
                                let v = row[lj].to_f64();
                                if v.is_finite() {
                                    scratch.acc0[lj] += v * w;
                                    scratch.acc1[lj] += 1.0;
                                } else if !skipna {
                                    scratch.acc0[lj] = f64::NAN;
                                    scratch.col_valid[lj] = false;
                                }
                            }
                        }
                    }
                    for lj in 0..tile_cols {
                        let val = if skipna
                            && scratch.col_valid[lj]
                            && scratch.acc1[lj] == 0.0
                            && scratch.et_tile[lj] < scratch.eb_tile[lj]
                        {
                            f64::NAN
                        } else {
                            finalize_scalar(scratch.acc0[lj], divide_by_g, rg)
                        };
                        out_seg[lj] = T::from_f64(val);
                    }
                };
            if should_parallelize(ncol * nlev) {
                tiles.into_par_iter().for_each_init(
                    || IntegralScratch::<P>::new(nlev, false, false, strided_tile),
                    run_strided,
                );
            } else {
                let mut scratch = IntegralScratch::<P>::new(nlev, false, false, strided_tile);
                for tile in tiles {
                    run_strided(&mut scratch, tile);
                }
            }
            Ok(out)
        }

        VerticalCoord::HalfPressures {
            p_half,
            is_1d: false,
            ps,
        }
        | VerticalCoord::FullPressures {
            p_full: p_half,
            is_1d: false,
            ps,
        } => {
            let is_full = matches!(coord, VerticalCoord::FullPressures { .. });
            let p_nlev = nlev + usize::from(!is_full);
            if p_half.len() != ncol * p_nlev {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("N-D pressure len {}", ncol * p_nlev),
                    actual: p_half.len().to_string(),
                });
            }
            if let Some(ps_slice) = ps {
                validate_surface_pressures(ps_slice, ncol)?;
            }

            if n_inner == 1 {
                let run_tile = |scratch: &mut IntegralScratch<P>,
                                col_start: usize,
                                out_chunk: &mut [T]|
                 -> Result<()> {
                    for (lj, dst) in out_chunk.iter_mut().enumerate() {
                        let j = col_start + lj;
                        let p_col = &p_half[j * p_nlev..(j + 1) * p_nlev];
                        let status = if is_full {
                            prepare_nd_full_col(p_col, nlev, skipna, &mut scratch.nd)?
                        } else {
                            prepare_nd_half_col(p_col, nlev, skipna, &mut scratch.nd)?
                        };
                        let reversed = match status {
                            NdColStatus::AllMasked => {
                                *dst = T::from_f64(f64::NAN);
                                continue;
                            }
                            NdColStatus::AllValid { reversed }
                            | NdColStatus::HasMaskedLayers { reversed } => reversed,
                        };
                        let ps_j = ps.map(|s| s[j]);
                        let col = &values[j * nlev..(j + 1) * nlev];

                        if matches!(status, NdColStatus::AllValid { .. })
                            && !has_bounds
                            && ps_j.is_none()
                        {
                            let mut sum = 0.0_f64;
                            for k in 0..nlev {
                                sum += col[k].to_f64() * scratch.nd.dp[k];
                            }
                            if skipna && !sum.is_finite() {
                                let mut s2 = 0.0_f64;
                                let mut any = false;
                                for k in 0..nlev {
                                    let v = col[k].to_f64();
                                    if v.is_finite() {
                                        s2 += v * scratch.nd.dp[k];
                                        any = true;
                                    }
                                }
                                sum = if any { s2 } else { f64::NAN };
                            }
                            *dst = T::from_f64(finalize_scalar(sum, divide_by_g, rg));
                        } else {
                            let mut w_buf = [0.0_f64; 0];
                            let _ = &mut w_buf;
                            // Compute overlap weights into scratch.nd.dp in-place!
                            if compute_pressure_1d_or_nd_weights_inplace(
                                &scratch.nd.p_lo,
                                &scratch.nd.p_hi,
                                reversed,
                                is_full,
                                p_top,
                                p_bottom,
                                ps_j,
                                j,
                                &mut scratch.nd.dp,
                            )
                            .is_none()
                            {
                                *dst = T::from_f64(f64::NAN);
                                continue;
                            }
                            *dst = T::from_f64(integrate_col_with_weights(
                                col,
                                &scratch.nd.dp,
                                skipna,
                                divide_by_g,
                                rg,
                            ));
                        }
                    }
                    Ok(())
                };

                if should_parallelize(ncol * nlev) {
                    let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();
                    out.par_chunks_mut(vertical_tile)
                        .enumerate()
                        .try_for_each_init(
                            || IntegralScratch::<P>::new(nlev, false, false, 0),
                            |sc, (t, c)| run_tile(sc, t * vertical_tile, c),
                        )?;
                } else {
                    let mut sc = IntegralScratch::<P>::new(nlev, false, false, 0);
                    run_tile(&mut sc, 0, &mut out)?;
                }
                return Ok(out);
            }

            // Strided n_inner > 1 with N-D pressures: coalesce p_row gather + per-col resolve
            let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
            let mut tiles: Vec<(usize, usize, &mut [T])> =
                Vec::with_capacity(n_outer * n_inner.div_ceil(strided_tile));
            for (o, out_o) in out.chunks_exact_mut(n_inner).enumerate() {
                for (t_idx, seg) in out_o.chunks_mut(strided_tile).enumerate() {
                    tiles.push((o, t_idx * strided_tile, seg));
                }
            }
            let run_strided = |scratch: &mut IntegralScratch<P>,
                               (o, col_start, out_seg): (usize, usize, &mut [T])|
             -> Result<()> {
                let tile_cols = out_seg.len();
                let p_base = o * p_nlev * n_inner + col_start;
                for k in 0..p_nlev {
                    let row = &p_half[p_base + k * n_inner..p_base + k * n_inner + tile_cols];
                    for lj in 0..tile_cols {
                        scratch.p_row[lj * p_nlev + k] = row[lj];
                    }
                }
                for lj in 0..tile_cols {
                    let j = o * n_inner + col_start + lj;
                    let p_col = &scratch.p_row[lj * p_nlev..(lj + 1) * p_nlev];
                    let status = if is_full {
                        prepare_nd_full_col(p_col, nlev, skipna, &mut scratch.nd)?
                    } else {
                        prepare_nd_half_col(p_col, nlev, skipna, &mut scratch.nd)?
                    };
                    let reversed = match status {
                        NdColStatus::AllMasked => {
                            out_seg[lj] = T::from_f64(f64::NAN);
                            continue;
                        }
                        NdColStatus::AllValid { reversed }
                        | NdColStatus::HasMaskedLayers { reversed } => reversed,
                    };
                    let ps_j = ps.map(|s| s[j]);
                    if (has_bounds || ps_j.is_some())
                        && compute_pressure_1d_or_nd_weights_inplace(
                            &scratch.nd.p_lo,
                            &scratch.nd.p_hi,
                            reversed,
                            is_full,
                            p_top,
                            p_bottom,
                            ps_j,
                            j,
                            &mut scratch.nd.dp,
                        )
                        .is_none()
                    {
                        out_seg[lj] = T::from_f64(f64::NAN);
                        continue;
                    }
                    let mut sum = 0.0_f64;
                    let mut any = false;
                    let mut any_pos = false;
                    let mut nan_hit = false;
                    for (k, &wk) in scratch.nd.dp.iter().enumerate().take(nlev) {
                        if !wk.is_finite() {
                            if !skipna {
                                nan_hit = true;
                                break;
                            }
                            continue;
                        }
                        if wk > 0.0 {
                            any_pos = true;
                            let v = values[(o * nlev + k) * n_inner + col_start + lj].to_f64();
                            if v.is_finite() {
                                sum += v * wk;
                                any = true;
                            } else if !skipna {
                                nan_hit = true;
                                break;
                            }
                        }
                    }
                    let res = if nan_hit || (skipna && any_pos && !any) {
                        f64::NAN
                    } else {
                        finalize_scalar(sum, divide_by_g, rg)
                    };
                    out_seg[lj] = T::from_f64(res);
                }
                Ok(())
            };
            if should_parallelize(ncol * nlev) {
                tiles.into_par_iter().try_for_each_init(
                    || IntegralScratch::<P>::new(nlev, true, !is_full, strided_tile),
                    run_strided,
                )?;
            } else {
                let mut scratch = IntegralScratch::<P>::new(nlev, true, !is_full, strided_tile);
                for tile in tiles {
                    run_strided(&mut scratch, tile)?;
                }
            }
            Ok(out)
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn compute_pressure_1d_or_nd_weights_inplace(
    p_lo: &[f64],
    p_hi: &[f64],
    reversed: bool,
    extend_to_ps: bool,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    ps: Option<f64>,
    j: usize,
    dp_io: &mut [f64],
) -> Option<()> {
    compute_pressure_1d_or_nd_weights(
        p_lo,
        p_hi,
        reversed,
        extend_to_ps,
        p_top,
        p_bottom,
        ps,
        j,
        dp_io,
    )
}

/// Convenience 2D `(ncol, nlev)` wrapper for [`column_integral_strided`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn column_integral<T: ZeroAllocFloat, P: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    config: ColumnIntegralConfig,
) -> Result<Vec<T>> {
    column_integral_strided(values, ncol, nlev, 1, coord, p_top, p_bottom, config)
}

/// Fused Total Column Water Vapor `TCWV = (1/g) * integral q dp` [`kg m-2`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn diagnose_tcwv_strided<T: ZeroAllocFloat, P: FullposFloat>(
    q: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    skipna: bool,
) -> Result<Vec<T>> {
    column_integral_strided(
        q,
        n_outer,
        nlev,
        n_inner,
        coord,
        p_top,
        p_bottom,
        ColumnIntegralConfig {
            divide_by_g: true,
            skipna,
        },
    )
}

/// Convenience 2D `(ncol, nlev)` wrapper for [`diagnose_tcwv_strided`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn diagnose_tcwv<T: ZeroAllocFloat, P: FullposFloat>(
    q: &[T],
    ncol: usize,
    nlev: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    skipna: bool,
) -> Result<Vec<T>> {
    diagnose_tcwv_strided(q, ncol, nlev, 1, coord, p_top, p_bottom, skipna)
}

/// Convenience 2D `(ncol, nlev)` wrapper for [`column_integral_strided_with_constants`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn column_integral_with_constants<T: ZeroAllocFloat, P: FullposFloat>(
    values: &[T],
    ncol: usize,
    nlev: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    config: ColumnIntegralConfig,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    column_integral_strided_with_constants(
        values, ncol, nlev, 1, coord, p_top, p_bottom, config, constants,
    )
}

/// Fused Total Column Water Vapor `TCWV = (1/g) * integral q dp` [`kg m-2`] with custom
/// [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn diagnose_tcwv_strided_with_constants<T: ZeroAllocFloat, P: FullposFloat>(
    q: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    skipna: bool,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    column_integral_strided_with_constants(
        q,
        n_outer,
        nlev,
        n_inner,
        coord,
        p_top,
        p_bottom,
        ColumnIntegralConfig {
            divide_by_g: true,
            skipna,
        },
        constants,
    )
}

/// Convenience 2D `(ncol, nlev)` wrapper for [`diagnose_tcwv_strided_with_constants`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn diagnose_tcwv_with_constants<T: ZeroAllocFloat, P: FullposFloat>(
    q: &[T],
    ncol: usize,
    nlev: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    skipna: bool,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    diagnose_tcwv_strided_with_constants(
        q, ncol, nlev, 1, coord, p_top, p_bottom, skipna, constants,
    )
}

/// Fused single-pass Integrated Vapor Transport `(ivt_u, ivt_v, ivt)` [`kg m-1 s-1`]
/// in ONE pass over `(q, u, v)` with zero intermediate 3D `q*u` / `q*v` buffers.
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn diagnose_ivt_strided<T: ZeroAllocFloat, P: FullposFloat>(
    q: &[T],
    u: &[T],
    v: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    skipna: bool,
) -> Result<(Vec<T>, Vec<T>, Vec<T>)> {
    diagnose_ivt_strided_with_constants(
        q,
        u,
        v,
        n_outer,
        nlev,
        n_inner,
        coord,
        p_top,
        p_bottom,
        skipna,
        &ThermodynamicConstants::default(),
    )
}

/// Fused single-pass Integrated Vapor Transport with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn diagnose_ivt_strided_with_constants<T: ZeroAllocFloat, P: FullposFloat>(
    q: &[T],
    u: &[T],
    v: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    skipna: bool,
    constants: &ThermodynamicConstants,
) -> Result<(Vec<T>, Vec<T>, Vec<T>)> {
    if use_default_thermo(Some(constants)) {
        diagnose_ivt_strided_impl(
            q,
            u,
            v,
            n_outer,
            nlev,
            n_inner,
            coord,
            p_top,
            p_bottom,
            skipna,
            DefaultThermo,
        )
    } else {
        diagnose_ivt_strided_impl(
            q,
            u,
            v,
            n_outer,
            nlev,
            n_inner,
            coord,
            p_top,
            p_bottom,
            skipna,
            constants.into_effective_custom()?,
        )
    }
}

#[allow(clippy::too_many_arguments, private_bounds)]
fn diagnose_ivt_strided_impl<T: ZeroAllocFloat, P: FullposFloat, C: ThermoConstSource>(
    q: &[T],
    u: &[T],
    v: &[T],
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    skipna: bool,
    thermo: C,
) -> Result<(Vec<T>, Vec<T>, Vec<T>)> {
    let rg = thermo.g();
    let ncol = validate_strided_dims(n_outer, nlev, n_inner, q.len(), "diagnose_ivt (q)")?;
    if u.len() != q.len() {
        return Err(FullposError::DimensionMismatch {
            expected: format!("u len {}", q.len()),
            actual: u.len().to_string(),
        });
    }
    if v.len() != q.len() {
        return Err(FullposError::DimensionMismatch {
            expected: format!("v len {}", q.len()),
            actual: v.len().to_string(),
        });
    }
    validate_bound_pair(p_top, p_bottom, ncol)?;
    if ncol == 0 {
        validate_coord_empty(coord, nlev)?;
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }

    let mut out_u = T::alloc_zeroed(ncol);
    let mut out_v = T::alloc_zeroed(ncol);
    let mut out_mag = T::alloc_zeroed(ncol);
    let has_bounds = !p_top.is_none() || !p_bottom.is_none();

    match coord {
        VerticalCoord::Hybrid { ak, bk, ps } => {
            let hyb = HybridPrecomp::new(ak, bk, nlev, ps, ncol, thermo.top_pressure())?;
            let da = &hyb.da;
            let db = &hyb.db;

            if n_inner == 1 {
                let run_tile = |col_start: usize, cu: &mut [T], cv: &mut [T], cm: &mut [T]| {
                    let tile_cols = cu.len();
                    for lj in 0..tile_cols {
                        let j = col_start + lj;
                        let ps_j = ps[j];
                        let q_col = &q[j * nlev..(j + 1) * nlev];
                        let u_col = &u[j * nlev..(j + 1) * nlev];
                        let v_col = &v[j * nlev..(j + 1) * nlev];

                        if !has_bounds {
                            let mut su = 0.0_f64;
                            let mut sv = 0.0_f64;
                            if let (Some(qf), Some(uf), Some(vf)) = (
                                T::as_f64_slice(q_col),
                                T::as_f64_slice(u_col),
                                T::as_f64_slice(v_col),
                            ) {
                                for k in 0..nlev {
                                    let wq = qf[k] * (da[k] + db[k] * ps_j);
                                    su += wq * uf[k];
                                    sv += wq * vf[k];
                                }
                            } else {
                                for k in 0..nlev {
                                    let wq = q_col[k].to_f64() * (da[k] + db[k] * ps_j);
                                    su += wq * u_col[k].to_f64();
                                    sv += wq * v_col[k].to_f64();
                                }
                            }
                            if skipna && (!su.is_finite() || !sv.is_finite()) {
                                let mut s2u = 0.0_f64;
                                let mut s2v = 0.0_f64;
                                let mut any = false;
                                for k in 0..nlev {
                                    let qk = q_col[k].to_f64();
                                    let uk = u_col[k].to_f64();
                                    let vk = v_col[k].to_f64();
                                    if qk.is_finite() && uk.is_finite() && vk.is_finite() {
                                        let wq = qk * (da[k] + db[k] * ps_j);
                                        s2u += wq * uk;
                                        s2v += wq * vk;
                                        any = true;
                                    }
                                }
                                if any {
                                    su = s2u;
                                    sv = s2v;
                                } else {
                                    su = f64::NAN;
                                    sv = f64::NAN;
                                }
                            }
                            let iu = su / rg;
                            let iv = sv / rg;
                            cu[lj] = T::from_f64(iu);
                            cv[lj] = T::from_f64(iv);
                            cm[lj] = T::from_f64(iu.hypot(iv));
                        } else {
                            let col_top = if !hyb.reversed {
                                ak[0] + bk[0] * ps_j
                            } else {
                                ak[nlev] + bk[nlev] * ps_j
                            };
                            let col_bot = if !hyb.reversed {
                                ak[nlev] + bk[nlev] * ps_j
                            } else {
                                ak[0] + bk[0] * ps_j
                            };
                            let Some((et, eb, _)) = resolve_col_bounds(
                                col_top, col_bot, p_top, p_bottom, None, false, j,
                            ) else {
                                let nan = T::from_f64(f64::NAN);
                                cu[lj] = nan;
                                cv[lj] = nan;
                                cm[lj] = nan;
                                continue;
                            };
                            let mut su = 0.0_f64;
                            let mut sv = 0.0_f64;
                            let mut any = false;
                            let mut nan_hit = false;
                            for k in 0..nlev {
                                let (lo, hi) = hyb.layer_bounds(k, ps_j);
                                let w = layer_overlap(lo, hi, et, eb);
                                if w > 0.0 {
                                    let qk = q_col[k].to_f64();
                                    let uk = u_col[k].to_f64();
                                    let vk = v_col[k].to_f64();
                                    if qk.is_finite() && uk.is_finite() && vk.is_finite() {
                                        let wq = qk * w;
                                        su += wq * uk;
                                        sv += wq * vk;
                                        any = true;
                                    } else if !skipna {
                                        nan_hit = true;
                                        break;
                                    }
                                }
                            }
                            if nan_hit || (skipna && !any && et < eb) {
                                let nan = T::from_f64(f64::NAN);
                                cu[lj] = nan;
                                cv[lj] = nan;
                                cm[lj] = nan;
                            } else {
                                let iu = su / rg;
                                let iv = sv / rg;
                                cu[lj] = T::from_f64(iu);
                                cv[lj] = T::from_f64(iv);
                                cm[lj] = T::from_f64(iu.hypot(iv));
                            }
                        }
                    }
                };

                if should_parallelize(ncol * nlev) {
                    let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();
                    out_u
                        .par_chunks_mut(vertical_tile)
                        .zip(out_v.par_chunks_mut(vertical_tile))
                        .zip(out_mag.par_chunks_mut(vertical_tile))
                        .enumerate()
                        .for_each(|(t, ((cu, cv), cm))| {
                            run_tile(t * vertical_tile, cu, cv, cm);
                        });
                } else {
                    run_tile(0, &mut out_u, &mut out_v, &mut out_mag);
                }
                return Ok((out_u, out_v, out_mag));
            }

            // Strided n_inner > 1 (axis=0): fused single-pass L1-resident accumulation
            let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
            let mut tiles: Vec<IvtStridedTile<'_, T>> =
                Vec::with_capacity(n_outer * n_inner.div_ceil(strided_tile));
            for (o, ((ou, ov), om)) in out_u
                .chunks_exact_mut(n_inner)
                .zip(out_v.chunks_exact_mut(n_inner))
                .zip(out_mag.chunks_exact_mut(n_inner))
                .enumerate()
            {
                for (t_idx, ((su, sv), sm)) in ou
                    .chunks_mut(strided_tile)
                    .zip(ov.chunks_mut(strided_tile))
                    .zip(om.chunks_mut(strided_tile))
                    .enumerate()
                {
                    tiles.push((o, t_idx * strided_tile, su, sv, sm));
                }
            }

            let run_strided = |scratch: &mut IntegralScratch<P>,
                               (o, col_start, su_seg, sv_seg, sm_seg): (
                usize,
                usize,
                &mut [T],
                &mut [T],
                &mut [T],
            )| {
                let tile_cols = su_seg.len();
                let ps_row = &ps[o * n_inner + col_start..o * n_inner + col_start + tile_cols];

                if !has_bounds {
                    scratch.acc0[..tile_cols].fill(0.0);
                    scratch.acc1[..tile_cols].fill(0.0);
                    let base = o * nlev * n_inner + col_start;
                    for k in 0..nlev {
                        let da_k = da[k];
                        let db_k = db[k];
                        let off = base + k * n_inner;
                        let qr = &q[off..off + tile_cols];
                        let ur = &u[off..off + tile_cols];
                        let vr = &v[off..off + tile_cols];
                        if let (Some(qf), Some(uf), Some(vf)) = (
                            T::as_f64_slice(qr),
                            T::as_f64_slice(ur),
                            T::as_f64_slice(vr),
                        ) {
                            for lj in 0..tile_cols {
                                let wq = qf[lj] * (da_k + db_k * ps_row[lj]);
                                scratch.acc0[lj] += wq * uf[lj];
                                scratch.acc1[lj] += wq * vf[lj];
                            }
                        } else {
                            for lj in 0..tile_cols {
                                let wq = qr[lj].to_f64() * (da_k + db_k * ps_row[lj]);
                                scratch.acc0[lj] += wq * ur[lj].to_f64();
                                scratch.acc1[lj] += wq * vr[lj].to_f64();
                            }
                        }
                    }
                    if skipna {
                        for lj in 0..tile_cols {
                            if !scratch.acc0[lj].is_finite() || !scratch.acc1[lj].is_finite() {
                                let ps_j = ps_row[lj];
                                let mut s2u = 0.0_f64;
                                let mut s2v = 0.0_f64;
                                let mut any = false;
                                for k in 0..nlev {
                                    let idx = (o * nlev + k) * n_inner + col_start + lj;
                                    let qk = q[idx].to_f64();
                                    let uk = u[idx].to_f64();
                                    let vk = v[idx].to_f64();
                                    if qk.is_finite() && uk.is_finite() && vk.is_finite() {
                                        let wq = qk * (da[k] + db[k] * ps_j);
                                        s2u += wq * uk;
                                        s2v += wq * vk;
                                        any = true;
                                    }
                                }
                                if any {
                                    scratch.acc0[lj] = s2u;
                                    scratch.acc1[lj] = s2v;
                                } else {
                                    scratch.acc0[lj] = f64::NAN;
                                    scratch.acc1[lj] = f64::NAN;
                                }
                            }
                        }
                    }
                    for lj in 0..tile_cols {
                        let iu = scratch.acc0[lj] / rg;
                        let iv = scratch.acc1[lj] / rg;
                        su_seg[lj] = T::from_f64(iu);
                        sv_seg[lj] = T::from_f64(iv);
                        sm_seg[lj] = T::from_f64(iu.hypot(iv));
                    }
                } else {
                    for lj in 0..tile_cols {
                        let j = o * n_inner + col_start + lj;
                        let ps_j = ps_row[lj];
                        let col_top = if !hyb.reversed {
                            ak[0] + bk[0] * ps_j
                        } else {
                            ak[nlev] + bk[nlev] * ps_j
                        };
                        let col_bot = if !hyb.reversed {
                            ak[nlev] + bk[nlev] * ps_j
                        } else {
                            ak[0] + bk[0] * ps_j
                        };
                        if let Some((et, eb, _)) =
                            resolve_col_bounds(col_top, col_bot, p_top, p_bottom, None, false, j)
                        {
                            scratch.et_tile[lj] = et;
                            scratch.eb_tile[lj] = eb;
                            scratch.col_valid[lj] = true;
                            scratch.acc0[lj] = 0.0;
                            scratch.acc1[lj] = 0.0;
                            scratch.acc2[lj] = 0.0;
                        } else {
                            scratch.col_valid[lj] = false;
                            scratch.acc0[lj] = f64::NAN;
                            scratch.acc1[lj] = f64::NAN;
                        }
                    }
                    let base = o * nlev * n_inner + col_start;
                    for k in 0..nlev {
                        let a0 = ak[k];
                        let b0 = bk[k];
                        let a1 = ak[k + 1];
                        let b1 = bk[k + 1];
                        let off = base + k * n_inner;
                        let qr = &q[off..off + tile_cols];
                        let ur = &u[off..off + tile_cols];
                        let vr = &v[off..off + tile_cols];
                        for lj in 0..tile_cols {
                            if !scratch.col_valid[lj] {
                                continue;
                            }
                            let ps_j = ps_row[lj];
                            let p0 = a0 + b0 * ps_j;
                            let p1 = a1 + b1 * ps_j;
                            let (lo, hi) = if !hyb.reversed { (p0, p1) } else { (p1, p0) };
                            let w = layer_overlap(lo, hi, scratch.et_tile[lj], scratch.eb_tile[lj]);
                            if w > 0.0 {
                                let qk = qr[lj].to_f64();
                                let uk = ur[lj].to_f64();
                                let vk = vr[lj].to_f64();
                                if qk.is_finite() && uk.is_finite() && vk.is_finite() {
                                    let wq = qk * w;
                                    scratch.acc0[lj] += wq * uk;
                                    scratch.acc1[lj] += wq * vk;
                                    scratch.acc2[lj] += 1.0;
                                } else if !skipna {
                                    scratch.acc0[lj] = f64::NAN;
                                    scratch.acc1[lj] = f64::NAN;
                                    scratch.col_valid[lj] = false;
                                }
                            }
                        }
                    }
                    for lj in 0..tile_cols {
                        if skipna
                            && scratch.col_valid[lj]
                            && scratch.acc2[lj] == 0.0
                            && scratch.et_tile[lj] < scratch.eb_tile[lj]
                        {
                            let nan = T::from_f64(f64::NAN);
                            su_seg[lj] = nan;
                            sv_seg[lj] = nan;
                            sm_seg[lj] = nan;
                        } else {
                            let iu = scratch.acc0[lj] / rg;
                            let iv = scratch.acc1[lj] / rg;
                            su_seg[lj] = T::from_f64(iu);
                            sv_seg[lj] = T::from_f64(iv);
                            sm_seg[lj] = T::from_f64(iu.hypot(iv));
                        }
                    }
                }
            };

            if should_parallelize(ncol * nlev) {
                tiles.into_par_iter().for_each_init(
                    || IntegralScratch::<P>::new(nlev, false, false, strided_tile),
                    run_strided,
                );
            } else {
                let mut scratch = IntegralScratch::<P>::new(nlev, false, false, strided_tile);
                for tile in tiles {
                    run_strided(&mut scratch, tile);
                }
            }
            Ok((out_u, out_v, out_mag))
        }

        VerticalCoord::HalfPressures {
            p_half,
            is_1d: true,
            ps,
        }
        | VerticalCoord::FullPressures {
            p_full: p_half,
            is_1d: true,
            ps,
        } => {
            let is_full = matches!(coord, VerticalCoord::FullPressures { .. });
            if let Some(ps_slice) = ps {
                validate_surface_pressures(ps_slice, ncol)?;
            }
            let p1d = if is_full {
                Pressure1D::from_full(p_half, nlev, p_top, p_bottom, ps.is_some())?
            } else {
                Pressure1D::from_half(p_half, nlev, p_top, p_bottom, ps.is_some())?
            };

            let fast_weights = if !has_bounds && ps.is_none() {
                Some((&p1d.dp[..], (0, nlev)))
            } else if let Some(ref w) = p1d.eff_weights {
                Some((&w[..], p1d.active_range))
            } else {
                None
            };

            if let Some((weights, (k_start, k_end))) = fast_weights {
                if !weights.is_empty() && k_start == 0 && k_end == 0 && weights[0].is_nan() {
                    let nan = T::from_f64(f64::NAN);
                    out_u.fill(nan);
                    out_v.fill(nan);
                    out_mag.fill(nan);
                    return Ok((out_u, out_v, out_mag));
                }

                if n_inner == 1 {
                    let run_tile = |col_start: usize, cu: &mut [T], cv: &mut [T], cm: &mut [T]| {
                        for lj in 0..cu.len() {
                            let j = col_start + lj;
                            let q_col = &q[j * nlev..(j + 1) * nlev];
                            let u_col = &u[j * nlev..(j + 1) * nlev];
                            let v_col = &v[j * nlev..(j + 1) * nlev];
                            let mut su = 0.0_f64;
                            let mut sv = 0.0_f64;
                            if let (Some(qf), Some(uf), Some(vf)) = (
                                T::as_f64_slice(q_col),
                                T::as_f64_slice(u_col),
                                T::as_f64_slice(v_col),
                            ) {
                                for k in k_start..k_end {
                                    let wq = qf[k] * weights[k];
                                    su += wq * uf[k];
                                    sv += wq * vf[k];
                                }
                            } else {
                                for k in k_start..k_end {
                                    let wq = q_col[k].to_f64() * weights[k];
                                    su += wq * u_col[k].to_f64();
                                    sv += wq * v_col[k].to_f64();
                                }
                            }
                            if skipna && (!su.is_finite() || !sv.is_finite()) {
                                let mut s2u = 0.0_f64;
                                let mut s2v = 0.0_f64;
                                let mut any = false;
                                for k in k_start..k_end {
                                    if weights[k] > 0.0 {
                                        let qk = q_col[k].to_f64();
                                        let uk = u_col[k].to_f64();
                                        let vk = v_col[k].to_f64();
                                        if qk.is_finite() && uk.is_finite() && vk.is_finite() {
                                            let wq = qk * weights[k];
                                            s2u += wq * uk;
                                            s2v += wq * vk;
                                            any = true;
                                        }
                                    }
                                }
                                if any {
                                    su = s2u;
                                    sv = s2v;
                                } else {
                                    su = f64::NAN;
                                    sv = f64::NAN;
                                }
                            }
                            let iu = su / rg;
                            let iv = sv / rg;
                            cu[lj] = T::from_f64(iu);
                            cv[lj] = T::from_f64(iv);
                            cm[lj] = T::from_f64(iu.hypot(iv));
                        }
                    };
                    if should_parallelize(ncol * nlev) {
                        let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();
                        out_u
                            .par_chunks_mut(vertical_tile)
                            .zip(out_v.par_chunks_mut(vertical_tile))
                            .zip(out_mag.par_chunks_mut(vertical_tile))
                            .enumerate()
                            .for_each(|(t, ((cu, cv), cm))| {
                                run_tile(t * vertical_tile, cu, cv, cm);
                            });
                    } else {
                        run_tile(0, &mut out_u, &mut out_v, &mut out_mag);
                    }
                    return Ok((out_u, out_v, out_mag));
                }

                let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
                let mut tiles: Vec<IvtStridedTile<'_, T>> =
                    Vec::with_capacity(n_outer * n_inner.div_ceil(strided_tile));
                for (o, ((ou, ov), om)) in out_u
                    .chunks_exact_mut(n_inner)
                    .zip(out_v.chunks_exact_mut(n_inner))
                    .zip(out_mag.chunks_exact_mut(n_inner))
                    .enumerate()
                {
                    for (t_idx, ((su, sv), sm)) in ou
                        .chunks_mut(strided_tile)
                        .zip(ov.chunks_mut(strided_tile))
                        .zip(om.chunks_mut(strided_tile))
                        .enumerate()
                    {
                        tiles.push((o, t_idx * strided_tile, su, sv, sm));
                    }
                }
                let run_strided = |scratch: &mut IntegralScratch<P>,
                                   (o, col_start, su_seg, sv_seg, sm_seg): (
                    usize,
                    usize,
                    &mut [T],
                    &mut [T],
                    &mut [T],
                )| {
                    let tile_cols = su_seg.len();
                    scratch.acc0[..tile_cols].fill(0.0);
                    scratch.acc1[..tile_cols].fill(0.0);
                    let base = o * nlev * n_inner + col_start;
                    for (k, &wk) in weights.iter().enumerate().take(k_end).skip(k_start) {
                        let off = base + k * n_inner;
                        let qr = &q[off..off + tile_cols];
                        let ur = &u[off..off + tile_cols];
                        let vr = &v[off..off + tile_cols];
                        if let (Some(qf), Some(uf), Some(vf)) = (
                            T::as_f64_slice(qr),
                            T::as_f64_slice(ur),
                            T::as_f64_slice(vr),
                        ) {
                            for lj in 0..tile_cols {
                                let wq = qf[lj] * wk;
                                scratch.acc0[lj] += wq * uf[lj];
                                scratch.acc1[lj] += wq * vf[lj];
                            }
                        } else {
                            for lj in 0..tile_cols {
                                let wq = qr[lj].to_f64() * wk;
                                scratch.acc0[lj] += wq * ur[lj].to_f64();
                                scratch.acc1[lj] += wq * vr[lj].to_f64();
                            }
                        }
                    }
                    if skipna {
                        for lj in 0..tile_cols {
                            if !scratch.acc0[lj].is_finite() || !scratch.acc1[lj].is_finite() {
                                let mut s2u = 0.0_f64;
                                let mut s2v = 0.0_f64;
                                let mut any = false;
                                for (k, &wk) in weights.iter().enumerate().take(k_end).skip(k_start)
                                {
                                    if wk > 0.0 {
                                        let idx = (o * nlev + k) * n_inner + col_start + lj;
                                        let qk = q[idx].to_f64();
                                        let uk = u[idx].to_f64();
                                        let vk = v[idx].to_f64();
                                        if qk.is_finite() && uk.is_finite() && vk.is_finite() {
                                            let wq = qk * wk;
                                            s2u += wq * uk;
                                            s2v += wq * vk;
                                            any = true;
                                        }
                                    }
                                }
                                if any {
                                    scratch.acc0[lj] = s2u;
                                    scratch.acc1[lj] = s2v;
                                } else {
                                    scratch.acc0[lj] = f64::NAN;
                                    scratch.acc1[lj] = f64::NAN;
                                }
                            }
                        }
                    }
                    for lj in 0..tile_cols {
                        let iu = scratch.acc0[lj] / rg;
                        let iv = scratch.acc1[lj] / rg;
                        su_seg[lj] = T::from_f64(iu);
                        sv_seg[lj] = T::from_f64(iv);
                        sm_seg[lj] = T::from_f64(iu.hypot(iv));
                    }
                };
                if should_parallelize(ncol * nlev) {
                    tiles.into_par_iter().for_each_init(
                        || IntegralScratch::<P>::new(nlev, false, false, strided_tile),
                        run_strided,
                    );
                } else {
                    let mut scratch = IntegralScratch::<P>::new(nlev, false, false, strided_tile);
                    for tile in tiles {
                        run_strided(&mut scratch, tile);
                    }
                }
                return Ok((out_u, out_v, out_mag));
            }

            // General 1D with ps / per-column bounds
            let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
            let mut tiles: Vec<IvtStridedTile<'_, T>> =
                Vec::with_capacity(n_outer * n_inner.div_ceil(strided_tile));
            for (o, ((ou, ov), om)) in out_u
                .chunks_exact_mut(n_inner)
                .zip(out_v.chunks_exact_mut(n_inner))
                .zip(out_mag.chunks_exact_mut(n_inner))
                .enumerate()
            {
                for (t_idx, ((su, sv), sm)) in ou
                    .chunks_mut(strided_tile)
                    .zip(ov.chunks_mut(strided_tile))
                    .zip(om.chunks_mut(strided_tile))
                    .enumerate()
                {
                    tiles.push((o, t_idx * strided_tile, su, sv, sm));
                }
            }
            let run_strided = |scratch: &mut IntegralScratch<P>,
                               (o, col_start, su_seg, sv_seg, sm_seg): (
                usize,
                usize,
                &mut [T],
                &mut [T],
                &mut [T],
            )| {
                let tile_cols = su_seg.len();
                for lj in 0..tile_cols {
                    let j = o * n_inner + col_start + lj;
                    let ps_j = ps.map(|s| s[j]);
                    if compute_pressure_1d_or_nd_weights(
                        &p1d.p_lo,
                        &p1d.p_hi,
                        p1d.reversed,
                        is_full,
                        p_top,
                        p_bottom,
                        ps_j,
                        j,
                        &mut scratch.nd.dp,
                    )
                    .is_none()
                    {
                        let nan = T::from_f64(f64::NAN);
                        su_seg[lj] = nan;
                        sv_seg[lj] = nan;
                        sm_seg[lj] = nan;
                        continue;
                    }
                    let mut su = 0.0_f64;
                    let mut sv = 0.0_f64;
                    let mut any = false;
                    let mut any_pos = false;
                    let mut nan_hit = false;
                    for (k, &wk) in scratch.nd.dp.iter().enumerate().take(nlev) {
                        if wk > 0.0 {
                            any_pos = true;
                            let idx = (o * nlev + k) * n_inner + col_start + lj;
                            let qk = q[idx].to_f64();
                            let uk = u[idx].to_f64();
                            let vk = v[idx].to_f64();
                            if qk.is_finite() && uk.is_finite() && vk.is_finite() {
                                let wq = qk * wk;
                                su += wq * uk;
                                sv += wq * vk;
                                any = true;
                            } else if !skipna {
                                nan_hit = true;
                                break;
                            }
                        }
                    }
                    if nan_hit || (skipna && any_pos && !any) {
                        let nan = T::from_f64(f64::NAN);
                        su_seg[lj] = nan;
                        sv_seg[lj] = nan;
                        sm_seg[lj] = nan;
                    } else {
                        let iu = su / rg;
                        let iv = sv / rg;
                        su_seg[lj] = T::from_f64(iu);
                        sv_seg[lj] = T::from_f64(iv);
                        sm_seg[lj] = T::from_f64(iu.hypot(iv));
                    }
                }
            };
            if should_parallelize(ncol * nlev) {
                tiles.into_par_iter().for_each_init(
                    || IntegralScratch::<P>::new(nlev, false, false, strided_tile),
                    run_strided,
                );
            } else {
                let mut scratch = IntegralScratch::<P>::new(nlev, false, false, strided_tile);
                for tile in tiles {
                    run_strided(&mut scratch, tile);
                }
            }
            Ok((out_u, out_v, out_mag))
        }

        VerticalCoord::HalfPressures {
            p_half,
            is_1d: false,
            ps,
        }
        | VerticalCoord::FullPressures {
            p_full: p_half,
            is_1d: false,
            ps,
        } => {
            let is_full = matches!(coord, VerticalCoord::FullPressures { .. });
            let p_nlev = nlev + usize::from(!is_full);
            if p_half.len() != ncol * p_nlev {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("N-D pressure len {}", ncol * p_nlev),
                    actual: p_half.len().to_string(),
                });
            }
            if let Some(ps_slice) = ps {
                validate_surface_pressures(ps_slice, ncol)?;
            }

            let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
            let mut tiles: Vec<IvtStridedTile<'_, T>> =
                Vec::with_capacity(n_outer * n_inner.div_ceil(strided_tile));
            for (o, ((ou, ov), om)) in out_u
                .chunks_exact_mut(n_inner)
                .zip(out_v.chunks_exact_mut(n_inner))
                .zip(out_mag.chunks_exact_mut(n_inner))
                .enumerate()
            {
                for (t_idx, ((su, sv), sm)) in ou
                    .chunks_mut(strided_tile)
                    .zip(ov.chunks_mut(strided_tile))
                    .zip(om.chunks_mut(strided_tile))
                    .enumerate()
                {
                    tiles.push((o, t_idx * strided_tile, su, sv, sm));
                }
            }
            let run_strided = |scratch: &mut IntegralScratch<P>,
                               (o, col_start, su_seg, sv_seg, sm_seg): (
                usize,
                usize,
                &mut [T],
                &mut [T],
                &mut [T],
            )|
             -> Result<()> {
                let tile_cols = su_seg.len();
                for lj in 0..tile_cols {
                    let j = o * n_inner + col_start + lj;
                    let p_col: &[P] = if n_inner == 1 {
                        &p_half[j * p_nlev..(j + 1) * p_nlev]
                    } else {
                        for k in 0..p_nlev {
                            scratch.p_col_tmp[k] =
                                p_half[(o * p_nlev + k) * n_inner + col_start + lj];
                        }
                        &scratch.p_col_tmp
                    };
                    let status = if is_full {
                        prepare_nd_full_col(p_col, nlev, skipna, &mut scratch.nd)?
                    } else {
                        prepare_nd_half_col(p_col, nlev, skipna, &mut scratch.nd)?
                    };
                    let reversed = match status {
                        NdColStatus::AllMasked => {
                            let nan = T::from_f64(f64::NAN);
                            su_seg[lj] = nan;
                            sv_seg[lj] = nan;
                            sm_seg[lj] = nan;
                            continue;
                        }
                        NdColStatus::AllValid { reversed }
                        | NdColStatus::HasMaskedLayers { reversed } => reversed,
                    };
                    let ps_j = ps.map(|s| s[j]);
                    if (has_bounds || ps_j.is_some())
                        && compute_pressure_1d_or_nd_weights_inplace(
                            &scratch.nd.p_lo,
                            &scratch.nd.p_hi,
                            reversed,
                            is_full,
                            p_top,
                            p_bottom,
                            ps_j,
                            j,
                            &mut scratch.nd.dp,
                        )
                        .is_none()
                    {
                        let nan = T::from_f64(f64::NAN);
                        su_seg[lj] = nan;
                        sv_seg[lj] = nan;
                        sm_seg[lj] = nan;
                        continue;
                    }
                    let mut su = 0.0_f64;
                    let mut sv = 0.0_f64;
                    let mut any = false;
                    let mut any_pos = false;
                    let mut nan_hit = false;
                    for (k, &wk) in scratch.nd.dp.iter().enumerate().take(nlev) {
                        if !wk.is_finite() {
                            if !skipna {
                                nan_hit = true;
                                break;
                            }
                            continue;
                        }
                        if wk > 0.0 {
                            any_pos = true;
                            let idx = (o * nlev + k) * n_inner + col_start + lj;
                            let qk = q[idx].to_f64();
                            let uk = u[idx].to_f64();
                            let vk = v[idx].to_f64();
                            if qk.is_finite() && uk.is_finite() && vk.is_finite() {
                                let wq = qk * wk;
                                su += wq * uk;
                                sv += wq * vk;
                                any = true;
                            } else if !skipna {
                                nan_hit = true;
                                break;
                            }
                        }
                    }
                    if nan_hit || (skipna && any_pos && !any) {
                        let nan = T::from_f64(f64::NAN);
                        su_seg[lj] = nan;
                        sv_seg[lj] = nan;
                        sm_seg[lj] = nan;
                    } else {
                        let iu = su / rg;
                        let iv = sv / rg;
                        su_seg[lj] = T::from_f64(iu);
                        sv_seg[lj] = T::from_f64(iv);
                        sm_seg[lj] = T::from_f64(iu.hypot(iv));
                    }
                }
                Ok(())
            };
            if should_parallelize(ncol * nlev) {
                tiles.into_par_iter().try_for_each_init(
                    || IntegralScratch::<P>::new(nlev, true, !is_full, strided_tile),
                    run_strided,
                )?;
            } else {
                let mut scratch = IntegralScratch::<P>::new(nlev, true, !is_full, strided_tile);
                for tile in tiles {
                    run_strided(&mut scratch, tile)?;
                }
            }
            Ok((out_u, out_v, out_mag))
        }
    }
}

/// Convenience 2D `(ncol, nlev)` wrapper for [`diagnose_ivt_strided`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn diagnose_ivt<T: ZeroAllocFloat, P: FullposFloat>(
    q: &[T],
    u: &[T],
    v: &[T],
    ncol: usize,
    nlev: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    skipna: bool,
) -> Result<(Vec<T>, Vec<T>, Vec<T>)> {
    diagnose_ivt_strided(q, u, v, ncol, nlev, 1, coord, p_top, p_bottom, skipna)
}

/// Convenience 2D `(ncol, nlev)` wrapper for [`diagnose_ivt_strided_with_constants`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn diagnose_ivt_with_constants<T: ZeroAllocFloat, P: FullposFloat>(
    q: &[T],
    u: &[T],
    v: &[T],
    ncol: usize,
    nlev: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    skipna: bool,
    constants: &ThermodynamicConstants,
) -> Result<(Vec<T>, Vec<T>, Vec<T>)> {
    diagnose_ivt_strided_with_constants(
        q, u, v, ncol, nlev, 1, coord, p_top, p_bottom, skipna, constants,
    )
}

/// Fused single-pass Dry Static Energy (`DSE = c_p T + Phi`), Moist Static Energy
/// (`MSE = c_p T + Phi + L_v q`), and optional Kinetic Energy (`0.5 * (u^2 + v^2)`)
/// column integrals [`J m-2`] using OpenIFS `YOMCST` constants (`RCPD`, `RLVTT`, `RG`).
///
/// When `phi` (geopotential) is `None`, hydrostatic `Phi_k` is computed on the fly inside
/// each tile (`GPHPRE` + `GPGEO` using [`fast_ln_f64`]) starting from `orog` (`0.0` if
/// `BoundSpec::None`) with zero 3D `Phi` allocation.
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn diagnose_column_energy_strided<T: ZeroAllocFloat, P: FullposFloat>(
    t: &[T],
    q: Option<&[T]>,
    phi: Option<&[T]>,
    u: Option<&[T]>,
    v: Option<&[T]>,
    orog: BoundSpec<'_>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    skipna: bool,
) -> Result<ColumnEnergyResult<T>> {
    diagnose_column_energy_strided_with_constants(
        t,
        q,
        phi,
        u,
        v,
        orog,
        n_outer,
        nlev,
        n_inner,
        coord,
        p_top,
        p_bottom,
        skipna,
        &ThermodynamicConstants::default(),
    )
}

/// Fused single-pass DSE/MSE/KE column integrals with custom [`ThermodynamicConstants`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn diagnose_column_energy_strided_with_constants<T: ZeroAllocFloat, P: FullposFloat>(
    t: &[T],
    q: Option<&[T]>,
    phi: Option<&[T]>,
    u: Option<&[T]>,
    v: Option<&[T]>,
    orog: BoundSpec<'_>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    skipna: bool,
    constants: &ThermodynamicConstants,
) -> Result<ColumnEnergyResult<T>> {
    if use_default_thermo(Some(constants)) {
        diagnose_column_energy_strided_impl(
            t,
            q,
            phi,
            u,
            v,
            orog,
            n_outer,
            nlev,
            n_inner,
            coord,
            p_top,
            p_bottom,
            skipna,
            DefaultThermo,
        )
    } else {
        diagnose_column_energy_strided_impl(
            t,
            q,
            phi,
            u,
            v,
            orog,
            n_outer,
            nlev,
            n_inner,
            coord,
            p_top,
            p_bottom,
            skipna,
            constants.into_effective_custom()?,
        )
    }
}

#[allow(clippy::too_many_arguments, private_bounds)]
fn diagnose_column_energy_strided_impl<T: ZeroAllocFloat, P: FullposFloat, C: ThermoConstSource>(
    t: &[T],
    q: Option<&[T]>,
    phi: Option<&[T]>,
    u: Option<&[T]>,
    v: Option<&[T]>,
    orog: BoundSpec<'_>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    skipna: bool,
    thermo: C,
) -> Result<ColumnEnergyResult<T>> {
    let ncol = validate_strided_dims(
        n_outer,
        nlev,
        n_inner,
        t.len(),
        "diagnose_column_energy (t)",
    )?;
    if let Some(q_s) = q {
        if q_s.len() != t.len() {
            return Err(FullposError::DimensionMismatch {
                expected: format!("specific_humidity len {}", t.len()),
                actual: q_s.len().to_string(),
            });
        }
    }
    if let Some(phi_s) = phi {
        if phi_s.len() != t.len() {
            return Err(FullposError::DimensionMismatch {
                expected: format!("geopotential len {}", t.len()),
                actual: phi_s.len().to_string(),
            });
        }
    }
    let has_ke = match (u, v) {
        (Some(u_s), Some(v_s)) => {
            if u_s.len() != t.len() || v_s.len() != t.len() {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("u/v len {}", t.len()),
                    actual: format!("u={}, v={}", u_s.len(), v_s.len()),
                });
            }
            true
        }
        (None, None) => false,
        _ => {
            return Err(FullposError::InvalidArgument(
                "u and v must both be provided together to compute kinetic energy".to_string(),
            ));
        }
    };
    validate_bound_pair(p_top, p_bottom, ncol)?;
    validate_orog_spec(orog, ncol)?;
    if ncol == 0 {
        validate_coord_empty(coord, nlev)?;
        return Ok(ColumnEnergyResult {
            dse: Vec::new(),
            mse: q.map(|_| Vec::new()),
            ke: if has_ke { Some(Vec::new()) } else { None },
        });
    }

    let mut out_dse = T::alloc_zeroed(ncol);
    let mut out_mse = q.map(|_| T::alloc_zeroed(ncol));
    let mut out_ke = if has_ke {
        Some(T::alloc_zeroed(ncol))
    } else {
        None
    };

    let has_bounds = !p_top.is_none() || !p_bottom.is_none();

    match coord {
        VerticalCoord::Hybrid { ak, bk, ps } => {
            let hyb = HybridPrecomp::new(ak, bk, nlev, ps, ncol, thermo.top_pressure())?;
            let da = &hyb.da;
            let db = &hyb.db;

            // Fast path when explicit `phi` is supplied on hybrid levels (pure top-down FMA).
            if let Some(phi_slice) = phi {
                if n_inner == 1 {
                    let run_tile = |col_start: usize,
                                    cdse: &mut [T],
                                    mut cmse: Option<&mut [T]>,
                                    mut cke: Option<&mut [T]>| {
                        for lj in 0..cdse.len() {
                            let j = col_start + lj;
                            let ps_j = ps[j];
                            let off = j * nlev;
                            let t_col = &t[off..off + nlev];
                            let phi_col = &phi_slice[off..off + nlev];
                            let q_col = q.map(|s| &s[off..off + nlev]);
                            let u_col = u.map(|s| &s[off..off + nlev]);
                            let v_col = v.map(|s| &s[off..off + nlev]);

                            let bounds_opt = if has_bounds {
                                let col_top = if !hyb.reversed {
                                    ak[0] + bk[0] * ps_j
                                } else {
                                    ak[nlev] + bk[nlev] * ps_j
                                };
                                let col_bot = if !hyb.reversed {
                                    ak[nlev] + bk[nlev] * ps_j
                                } else {
                                    ak[0] + bk[0] * ps_j
                                };
                                resolve_col_bounds(
                                    col_top, col_bot, p_top, p_bottom, None, false, j,
                                )
                            } else {
                                Some((0.0, f64::INFINITY, f64::INFINITY))
                            };

                            let Some((et, eb, _)) = bounds_opt else {
                                let nan = T::from_f64(f64::NAN);
                                cdse[lj] = nan;
                                if let Some(ref mut m) = cmse {
                                    m[lj] = nan;
                                }
                                if let Some(ref mut ke) = cke {
                                    ke[lj] = nan;
                                }
                                continue;
                            };

                            if !has_bounds {
                                let mut s_dse = 0.0_f64;
                                let mut s_q = 0.0_f64;
                                let mut s_ke = 0.0_f64;
                                for k in 0..nlev {
                                    let w = da[k] + db[k] * ps_j;
                                    let dse_k =
                                        thermo.cp_dry() * t_col[k].to_f64() + phi_col[k].to_f64();
                                    s_dse += dse_k * w;
                                    if let Some(qc) = q_col {
                                        s_q += qc[k].to_f64() * w;
                                    }
                                    if let (Some(uc), Some(vc)) = (u_col, v_col) {
                                        let uk = uc[k].to_f64();
                                        let vk = vc[k].to_f64();
                                        s_ke += 0.5 * (uk * uk + vk * vk) * w;
                                    }
                                }
                                if skipna
                                    && (!s_dse.is_finite()
                                        || (q_col.is_some() && !s_q.is_finite())
                                        || (has_ke && !s_ke.is_finite()))
                                {
                                    let (d, m, ke_v) = eval_explicit_col_skipna(
                                        t_col,
                                        phi_col,
                                        q_col,
                                        u_col,
                                        v_col,
                                        |k| da[k] + db[k] * ps_j,
                                        skipna,
                                        thermo,
                                    );
                                    cdse[lj] = T::from_f64(d);
                                    if let Some(ref mut ms) = cmse {
                                        ms[lj] = T::from_f64(m);
                                    }
                                    if let Some(ref mut kes) = cke {
                                        kes[lj] = T::from_f64(ke_v);
                                    }
                                } else {
                                    cdse[lj] = T::from_f64(s_dse / thermo.g());
                                    if let Some(ref mut ms) = cmse {
                                        ms[lj] =
                                            T::from_f64((s_dse + thermo.lv() * s_q) / thermo.g());
                                    }
                                    if let Some(ref mut kes) = cke {
                                        kes[lj] = T::from_f64(s_ke / thermo.g());
                                    }
                                }
                            } else {
                                let (d, m, ke_v) = eval_explicit_col_skipna(
                                    t_col,
                                    phi_col,
                                    q_col,
                                    u_col,
                                    v_col,
                                    |k| {
                                        let (lo, hi) = hyb.layer_bounds(k, ps_j);
                                        layer_overlap(lo, hi, et, eb)
                                    },
                                    skipna,
                                    thermo,
                                );
                                cdse[lj] = T::from_f64(d);
                                if let Some(ref mut ms) = cmse {
                                    ms[lj] = T::from_f64(m);
                                }
                                if let Some(ref mut kes) = cke {
                                    kes[lj] = T::from_f64(ke_v);
                                }
                            }
                        }
                    };
                    run_energy_tiles_1d(
                        &mut out_dse,
                        out_mse.as_deref_mut(),
                        out_ke.as_deref_mut(),
                        ncol,
                        nlev,
                        run_tile,
                    );
                    return Ok(ColumnEnergyResult {
                        dse: out_dse,
                        mse: out_mse,
                        ke: out_ke,
                    });
                }

                // Strided n_inner > 1 with explicit `phi`
                run_energy_strided_hybrid_explicit(
                    t,
                    q,
                    phi_slice,
                    u,
                    v,
                    &hyb,
                    ps,
                    p_top,
                    p_bottom,
                    has_bounds,
                    skipna,
                    n_outer,
                    nlev,
                    n_inner,
                    &mut out_dse,
                    out_mse.as_deref_mut(),
                    out_ke.as_deref_mut(),
                    thermo,
                );
                return Ok(ColumnEnergyResult {
                    dse: out_dse,
                    mse: out_mse,
                    ke: out_ke,
                });
            }

            // `phi == None`: On-the-fly hydrostatic `GPHPRE` + `GPGEO` using `fast_ln_f64` inside tiles!
            if n_inner == 1 {
                let run_tile = |col_start: usize,
                                cdse: &mut [T],
                                mut cmse: Option<&mut [T]>,
                                mut cke: Option<&mut [T]>| {
                    let tile_cols = cdse.len();
                    let mut lj = 0usize;

                    if !has_bounds && !hyb.reversed && nlev > 0 {
                        let pure_end = hyb.n_pure_p;
                        let dyn_start = pure_end.max(1);
                        let ps_check_k = dyn_start.min(nlev);

                        while lj + 4 <= tile_cols {
                            let j0 = col_start + lj;
                            let ps4 = [ps[j0], ps[j0 + 1], ps[j0 + 2], ps[j0 + 3]];
                            let orog4 = [
                                orog.get(j0).unwrap_or(0.0),
                                orog.get(j0 + 1).unwrap_or(0.0),
                                orog.get(j0 + 2).unwrap_or(0.0),
                                orog.get(j0 + 3).unwrap_or(0.0),
                            ];
                            let min_pt = (0..4)
                                .map(|m| ak[ps_check_k] + bk[ps_check_k] * ps4[m])
                                .fold(f64::INFINITY, f64::min);

                            if orog4.iter().all(|v| v.is_finite()) && min_pt > 1.0e-290 {
                                let mut phi_bot = orog4;
                                let mut s_dse = [0.0_f64; 4];
                                let mut s_q = [0.0_f64; 4];
                                let mut s_ke = [0.0_f64; 4];

                                let off0 = j0 * nlev;
                                let t0 = &t[off0..off0 + nlev];
                                let t1 = &t[off0 + nlev..off0 + 2 * nlev];
                                let t2 = &t[off0 + 2 * nlev..off0 + 3 * nlev];
                                let t3 = &t[off0 + 3 * nlev..off0 + 4 * nlev];

                                let qs = q.map(|s| {
                                    (
                                        &s[off0..off0 + nlev],
                                        &s[off0 + nlev..off0 + 2 * nlev],
                                        &s[off0 + 2 * nlev..off0 + 3 * nlev],
                                        &s[off0 + 3 * nlev..off0 + 4 * nlev],
                                    )
                                });
                                let uvs = match (u, v) {
                                    (Some(us), Some(vs)) => Some((
                                        &us[off0..off0 + nlev],
                                        &us[off0 + nlev..off0 + 2 * nlev],
                                        &us[off0 + 2 * nlev..off0 + 3 * nlev],
                                        &us[off0 + 3 * nlev..off0 + 4 * nlev],
                                        &vs[off0..off0 + nlev],
                                        &vs[off0 + nlev..off0 + 2 * nlev],
                                        &vs[off0 + 2 * nlev..off0 + 3 * nlev],
                                        &vs[off0 + 3 * nlev..off0 + 4 * nlev],
                                    )),
                                    _ => None,
                                };

                                for k in (dyn_start..nlev).rev() {
                                    let a0 = ak[k];
                                    let b0 = bk[k];
                                    let a1 = ak[k + 1];
                                    let b1 = bk[k + 1];
                                    let pt = [
                                        a0 + b0 * ps4[0],
                                        a0 + b0 * ps4[1],
                                        a0 + b0 * ps4[2],
                                        a0 + b0 * ps4[3],
                                    ];
                                    let pb = [
                                        a1 + b1 * ps4[0],
                                        a1 + b1 * ps4[1],
                                        a1 + b1 * ps4[2],
                                        a1 + b1 * ps4[3],
                                    ];
                                    let dp = [
                                        pb[0] - pt[0],
                                        pb[1] - pt[1],
                                        pb[2] - pt[2],
                                        pb[3] - pt[3],
                                    ];
                                    let lnpr = fast_ln_f64x4([
                                        pb[0] / pt[0],
                                        pb[1] / pt[1],
                                        pb[2] / pt[2],
                                        pb[3] / pt[3],
                                    ]);
                                    let tk = [
                                        t0[k].to_f64(),
                                        t1[k].to_f64(),
                                        t2[k].to_f64(),
                                        t3[k].to_f64(),
                                    ];
                                    let qk = match qs {
                                        Some((q0, q1, q2, q3)) => [
                                            q0[k].to_f64(),
                                            q1[k].to_f64(),
                                            q2[k].to_f64(),
                                            q3[k].to_f64(),
                                        ],
                                        None => [0.0; 4],
                                    };
                                    for m in 0..4 {
                                        let alph = 1.0 - (pt[m] / dp[m]) * lnpr[m];
                                        let r_moist = if qs.is_some() {
                                            thermo.r_moist(qk[m])
                                        } else {
                                            thermo.rd()
                                        };
                                        let rt = r_moist * tk[m];
                                        let phi_k = phi_bot[m] + alph * rt;
                                        phi_bot[m] += rt * lnpr[m];
                                        s_dse[m] += (thermo.cp_dry() * tk[m] + phi_k) * dp[m];
                                        if qs.is_some() {
                                            s_q[m] += qk[m] * dp[m];
                                        }
                                    }
                                    if let Some((u0, u1, u2, u3, v0, v1, v2, v3)) = uvs {
                                        let uk = [
                                            u0[k].to_f64(),
                                            u1[k].to_f64(),
                                            u2[k].to_f64(),
                                            u3[k].to_f64(),
                                        ];
                                        let vk = [
                                            v0[k].to_f64(),
                                            v1[k].to_f64(),
                                            v2[k].to_f64(),
                                            v3[k].to_f64(),
                                        ];
                                        for m in 0..4 {
                                            s_ke[m] +=
                                                0.5 * (uk[m] * uk[m] + vk[m] * vk[m]) * dp[m];
                                        }
                                    }
                                }

                                if pure_end == 0 {
                                    let a0 = ak[0];
                                    let b0 = bk[0];
                                    let a1 = ak[1];
                                    let b1 = bk[1];
                                    for m in 0..4 {
                                        let pt = a0 + b0 * ps4[m];
                                        let pb = a1 + b1 * ps4[m];
                                        let dp = pb - pt;
                                        let (_lnpr, alph) = eval_gphpre_layer_fast(
                                            pt,
                                            pb,
                                            true,
                                            hyb.has_zero_top,
                                            thermo.top_pressure(),
                                        );
                                        let tkm = match m {
                                            0 => t0[0].to_f64(),
                                            1 => t1[0].to_f64(),
                                            2 => t2[0].to_f64(),
                                            _ => t3[0].to_f64(),
                                        };
                                        let qkm = match qs {
                                            Some((q0, q1, q2, q3)) => match m {
                                                0 => q0[0].to_f64(),
                                                1 => q1[0].to_f64(),
                                                2 => q2[0].to_f64(),
                                                _ => q3[0].to_f64(),
                                            },
                                            None => 0.0,
                                        };
                                        let r_moist = if qs.is_some() {
                                            thermo.r_moist(qkm)
                                        } else {
                                            thermo.rd()
                                        };
                                        let phi_k = phi_bot[m] + alph * r_moist * tkm;
                                        s_dse[m] += (thermo.cp_dry() * tkm + phi_k) * dp;
                                        if qs.is_some() {
                                            s_q[m] += qkm * dp;
                                        }
                                        if let Some((u0, u1, u2, u3, v0, v1, v2, v3)) = uvs {
                                            let ukm = match m {
                                                0 => u0[0].to_f64(),
                                                1 => u1[0].to_f64(),
                                                2 => u2[0].to_f64(),
                                                _ => u3[0].to_f64(),
                                            };
                                            let vkm = match m {
                                                0 => v0[0].to_f64(),
                                                1 => v1[0].to_f64(),
                                                2 => v2[0].to_f64(),
                                                _ => v3[0].to_f64(),
                                            };
                                            s_ke[m] += 0.5 * (ukm * ukm + vkm * vkm) * dp;
                                        }
                                    }
                                } else {
                                    for k in (0..pure_end).rev() {
                                        let dp = hyb.prefix_dp[k];
                                        let lnpr = hyb.prefix_lnpr[k];
                                        let alph = hyb.prefix_alph[k];
                                        let tk = [
                                            t0[k].to_f64(),
                                            t1[k].to_f64(),
                                            t2[k].to_f64(),
                                            t3[k].to_f64(),
                                        ];
                                        let qk = match qs {
                                            Some((q0, q1, q2, q3)) => [
                                                q0[k].to_f64(),
                                                q1[k].to_f64(),
                                                q2[k].to_f64(),
                                                q3[k].to_f64(),
                                            ],
                                            None => [0.0; 4],
                                        };
                                        for m in 0..4 {
                                            let r_moist = if qs.is_some() {
                                                thermo.r_moist(qk[m])
                                            } else {
                                                thermo.rd()
                                            };
                                            let rt = r_moist * tk[m];
                                            let phi_k = phi_bot[m] + alph * rt;
                                            phi_bot[m] += rt * lnpr;
                                            s_dse[m] += (thermo.cp_dry() * tk[m] + phi_k) * dp;
                                            if qs.is_some() {
                                                s_q[m] += qk[m] * dp;
                                            }
                                        }
                                        if let Some((u0, u1, u2, u3, v0, v1, v2, v3)) = uvs {
                                            let uk = [
                                                u0[k].to_f64(),
                                                u1[k].to_f64(),
                                                u2[k].to_f64(),
                                                u3[k].to_f64(),
                                            ];
                                            let vk = [
                                                v0[k].to_f64(),
                                                v1[k].to_f64(),
                                                v2[k].to_f64(),
                                                v3[k].to_f64(),
                                            ];
                                            for m in 0..4 {
                                                s_ke[m] +=
                                                    0.5 * (uk[m] * uk[m] + vk[m] * vk[m]) * dp;
                                            }
                                        }
                                    }
                                }

                                for m in 0..4 {
                                    let finite_ok = s_dse[m].is_finite()
                                        && (cmse.is_none() || s_q[m].is_finite())
                                        && (cke.is_none() || s_ke[m].is_finite());
                                    if finite_ok {
                                        cdse[lj + m] = T::from_f64(s_dse[m] / thermo.g());
                                        if let Some(ref mut ms) = cmse {
                                            ms[lj + m] = T::from_f64(
                                                (s_dse[m] + thermo.lv() * s_q[m]) / thermo.g(),
                                            );
                                        }
                                        if let Some(ref mut kes) = cke {
                                            kes[lj + m] = T::from_f64(s_ke[m] / thermo.g());
                                        }
                                    } else {
                                        eval_hybrid_hydrostatic_1d_scalar(
                                            col_start + lj + m,
                                            lj + m,
                                            t,
                                            q,
                                            u,
                                            v,
                                            orog,
                                            &hyb,
                                            ps,
                                            p_top,
                                            p_bottom,
                                            has_bounds,
                                            skipna,
                                            nlev,
                                            cdse,
                                            cmse.as_deref_mut(),
                                            cke.as_deref_mut(),
                                            thermo,
                                        );
                                    }
                                }
                                lj += 4;
                                continue;
                            }

                            for m in 0..4 {
                                eval_hybrid_hydrostatic_1d_scalar(
                                    col_start + lj + m,
                                    lj + m,
                                    t,
                                    q,
                                    u,
                                    v,
                                    orog,
                                    &hyb,
                                    ps,
                                    p_top,
                                    p_bottom,
                                    has_bounds,
                                    skipna,
                                    nlev,
                                    cdse,
                                    cmse.as_deref_mut(),
                                    cke.as_deref_mut(),
                                    thermo,
                                );
                            }
                            lj += 4;
                        }
                    }

                    while lj < tile_cols {
                        eval_hybrid_hydrostatic_1d_scalar(
                            col_start + lj,
                            lj,
                            t,
                            q,
                            u,
                            v,
                            orog,
                            &hyb,
                            ps,
                            p_top,
                            p_bottom,
                            has_bounds,
                            skipna,
                            nlev,
                            cdse,
                            cmse.as_deref_mut(),
                            cke.as_deref_mut(),
                            thermo,
                        );
                        lj += 1;
                    }
                };
                run_energy_tiles_1d(
                    &mut out_dse,
                    out_mse.as_deref_mut(),
                    out_ke.as_deref_mut(),
                    ncol,
                    nlev,
                    run_tile,
                );
                return Ok(ColumnEnergyResult {
                    dse: out_dse,
                    mse: out_mse,
                    ke: out_ke,
                });
            }

            // Strided n_inner > 1 with on-the-fly hydrostatic `GPHPRE` + `GPGEO` (ZERO 3D Phi buffer!)
            run_energy_strided_hybrid_hydrostatic(
                t,
                q,
                u,
                v,
                orog,
                &hyb,
                ps,
                p_top,
                p_bottom,
                has_bounds,
                skipna,
                n_outer,
                nlev,
                n_inner,
                &mut out_dse,
                out_mse.as_deref_mut(),
                out_ke.as_deref_mut(),
                thermo,
            );
            Ok(ColumnEnergyResult {
                dse: out_dse,
                mse: out_mse,
                ke: out_ke,
            })
        }

        // Pressure coordinates (`p_half` or `p_full`, 1D or N-D)
        VerticalCoord::HalfPressures { p_half, is_1d, ps }
        | VerticalCoord::FullPressures {
            p_full: p_half,
            is_1d,
            ps,
        } => {
            let is_full = matches!(coord, VerticalCoord::FullPressures { .. });
            if let Some(ps_slice) = ps {
                validate_surface_pressures(ps_slice, ncol)?;
            }
            let p1d_opt = if is_1d {
                Some(if is_full {
                    Pressure1D::from_full(p_half, nlev, p_top, p_bottom, ps.is_some())?
                } else {
                    Pressure1D::from_half(p_half, nlev, p_top, p_bottom, ps.is_some())?
                })
            } else {
                let p_nlev = nlev + usize::from(!is_full);
                if p_half.len() != ncol * p_nlev {
                    return Err(FullposError::DimensionMismatch {
                        expected: format!("N-D pressure len {}", ncol * p_nlev),
                        actual: p_half.len().to_string(),
                    });
                }
                None
            };

            run_energy_pressure_coords(
                t,
                q,
                phi,
                u,
                v,
                orog,
                p1d_opt.as_ref(),
                p_half,
                is_1d,
                is_full,
                ps,
                p_top,
                p_bottom,
                has_bounds,
                skipna,
                n_outer,
                nlev,
                n_inner,
                &mut out_dse,
                out_mse.as_deref_mut(),
                out_ke.as_deref_mut(),
                thermo,
            )?;
            Ok(ColumnEnergyResult {
                dse: out_dse,
                mse: out_mse,
                ke: out_ke,
            })
        }
    }
}

fn eval_explicit_col_skipna<T: ZeroAllocFloat, C: ThermoConstSource>(
    t_col: &[T],
    phi_col: &[T],
    q_col: Option<&[T]>,
    u_col: Option<&[T]>,
    v_col: Option<&[T]>,
    mut weight_fn: impl FnMut(usize) -> f64,
    skipna: bool,
    thermo: C,
) -> (f64, f64, f64) {
    let nlev = t_col.len();
    let mut s_dse = 0.0_f64;
    let mut s_mse = 0.0_f64;
    let mut s_ke = 0.0_f64;
    let mut any_dse = false;
    let mut any_mse = false;
    let mut any_ke = false;
    let mut nan_dse = false;
    let mut nan_mse = false;
    let mut nan_ke = false;
    let mut any_w = false;

    for k in 0..nlev {
        let w = weight_fn(k);
        if !w.is_finite() {
            if !skipna {
                return (f64::NAN, f64::NAN, f64::NAN);
            }
            continue;
        }
        if w > 0.0 {
            any_w = true;
            let tk = t_col[k].to_f64();
            let pk = phi_col[k].to_f64();
            let dse_ok = tk.is_finite() && pk.is_finite();
            if dse_ok {
                s_dse += (thermo.cp_dry() * tk + pk) * w;
                any_dse = true;
            } else if !skipna {
                nan_dse = true;
            }
            if let Some(qc) = q_col {
                let qk = qc[k].to_f64();
                if dse_ok && qk.is_finite() {
                    s_mse += (thermo.cp_dry() * tk + pk + thermo.lv() * qk) * w;
                    any_mse = true;
                } else if !skipna {
                    nan_mse = true;
                }
            }
            if let (Some(uc), Some(vc)) = (u_col, v_col) {
                let uk = uc[k].to_f64();
                let vk = vc[k].to_f64();
                if uk.is_finite() && vk.is_finite() {
                    s_ke += 0.5 * (uk * uk + vk * vk) * w;
                    any_ke = true;
                } else if !skipna {
                    nan_ke = true;
                }
            }
        }
    }

    let dse_v = if nan_dse || (skipna && any_w && !any_dse) {
        f64::NAN
    } else {
        s_dse / thermo.g()
    };
    let mse_v = if nan_mse || (skipna && any_w && !any_mse) {
        f64::NAN
    } else {
        s_mse / thermo.g()
    };
    let ke_v = if nan_ke || (skipna && any_w && !any_ke) {
        f64::NAN
    } else {
        s_ke / thermo.g()
    };
    (dse_v, mse_v, ke_v)
}

#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
fn eval_hybrid_hydrostatic_1d_scalar<T: ZeroAllocFloat, C: ThermoConstSource>(
    j: usize,
    lj: usize,
    t: &[T],
    q: Option<&[T]>,
    u: Option<&[T]>,
    v: Option<&[T]>,
    orog: BoundSpec<'_>,
    hyb: &HybridPrecomp<'_>,
    ps: &[f64],
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    has_bounds: bool,
    skipna: bool,
    nlev: usize,
    cdse: &mut [T],
    mut cmse: Option<&mut [T]>,
    mut cke: Option<&mut [T]>,
    thermo: C,
) {
    let ak = hyb.ak;
    let bk = hyb.bk;
    let ps_j = ps[j];
    let off = j * nlev;
    let t_col = &t[off..off + nlev];
    let q_col = q.map(|s| &s[off..off + nlev]);
    let u_col = u.map(|s| &s[off..off + nlev]);
    let v_col = v.map(|s| &s[off..off + nlev]);
    let orog_j = orog.get(j).unwrap_or(0.0);

    let bounds_opt = if has_bounds {
        let col_top = if !hyb.reversed {
            ak[0] + bk[0] * ps_j
        } else {
            ak[nlev] + bk[nlev] * ps_j
        };
        let col_bot = if !hyb.reversed {
            ak[nlev] + bk[nlev] * ps_j
        } else {
            ak[0] + bk[0] * ps_j
        };
        resolve_col_bounds(col_top, col_bot, p_top, p_bottom, None, false, j)
    } else {
        Some((0.0, f64::INFINITY, f64::INFINITY))
    };

    let Some((et, eb, _)) = bounds_opt else {
        let nan = T::from_f64(f64::NAN);
        cdse[lj] = nan;
        if let Some(ref mut m) = cmse {
            m[lj] = nan;
        }
        if let Some(ref mut ke) = cke {
            ke[lj] = nan;
        }
        return;
    };

    if !orog_j.is_finite() {
        let nan = T::from_f64(f64::NAN);
        cdse[lj] = nan;
        if let Some(ref mut m) = cmse {
            m[lj] = nan;
        }
        if let Some(ref mut ke) = cke {
            ke[lj] = nan;
        }
        return;
    }

    let mut phi_bot = orog_j;
    let mut s_dse = 0.0_f64;
    let mut s_mse = 0.0_f64;
    let mut s_ke = 0.0_f64;
    let mut any_dse = false;
    let mut any_mse = false;
    let mut any_ke = false;
    let mut nan_dse = false;
    let mut nan_mse = false;
    let mut nan_ke = false;
    let mut any_w = false;

    let step = |k: usize,
                phi_bot: &mut f64,
                s_dse: &mut f64,
                s_mse: &mut f64,
                s_ke: &mut f64,
                any_dse: &mut bool,
                any_mse: &mut bool,
                any_ke: &mut bool,
                nan_dse: &mut bool,
                nan_mse: &mut bool,
                nan_ke: &mut bool,
                any_w: &mut bool| {
        let (p_t, p_b) = hyb.layer_bounds(k, ps_j);
        let (dp, lnpr, alph) = if !hyb.reversed && k < hyb.n_pure_p {
            (hyb.prefix_dp[k], hyb.prefix_lnpr[k], hyb.prefix_alph[k])
        } else {
            let is_top = if !hyb.reversed { k == 0 } else { k == nlev - 1 };
            let (lp, al) =
                eval_gphpre_layer_fast(p_t, p_b, is_top, hyb.has_zero_top, thermo.top_pressure());
            (p_b - p_t, lp, al)
        };
        let tk = t_col[k].to_f64();
        let qk = q_col.map_or(0.0, |qc| qc[k].to_f64());
        let r_moist = if q_col.is_some() && (!skipna || qk.is_finite()) {
            thermo.r_moist(qk)
        } else {
            thermo.rd()
        };
        let phi_k = if skipna && !tk.is_finite() {
            f64::NAN
        } else {
            let rt = r_moist * tk;
            let pk = *phi_bot + alph * rt;
            *phi_bot += rt * lnpr;
            pk
        };

        let w = if has_bounds {
            layer_overlap(p_t, p_b, et, eb)
        } else {
            dp
        };
        if w > 0.0 {
            *any_w = true;
            if tk.is_finite() && phi_k.is_finite() {
                *s_dse += (thermo.cp_dry() * tk + phi_k) * w;
                *any_dse = true;
                if q_col.is_some() {
                    if qk.is_finite() {
                        *s_mse += (thermo.cp_dry() * tk + phi_k + thermo.lv() * qk) * w;
                        *any_mse = true;
                    } else if !skipna {
                        *nan_mse = true;
                    }
                }
            } else if !skipna {
                *nan_dse = true;
                *nan_mse = true;
            }
            if let (Some(uc), Some(vc)) = (u_col, v_col) {
                let uk = uc[k].to_f64();
                let vk = vc[k].to_f64();
                if uk.is_finite() && vk.is_finite() {
                    *s_ke += 0.5 * (uk * uk + vk * vk) * w;
                    *any_ke = true;
                } else if !skipna {
                    *nan_ke = true;
                }
            }
        }
    };

    if !hyb.reversed {
        for k in (0..nlev).rev() {
            step(
                k,
                &mut phi_bot,
                &mut s_dse,
                &mut s_mse,
                &mut s_ke,
                &mut any_dse,
                &mut any_mse,
                &mut any_ke,
                &mut nan_dse,
                &mut nan_mse,
                &mut nan_ke,
                &mut any_w,
            );
        }
    } else {
        for k in 0..nlev {
            step(
                k,
                &mut phi_bot,
                &mut s_dse,
                &mut s_mse,
                &mut s_ke,
                &mut any_dse,
                &mut any_mse,
                &mut any_ke,
                &mut nan_dse,
                &mut nan_mse,
                &mut nan_ke,
                &mut any_w,
            );
        }
    }

    let dse_out = if nan_dse || (skipna && any_w && !any_dse) {
        f64::NAN
    } else {
        s_dse / thermo.g()
    };
    cdse[lj] = T::from_f64(dse_out);
    if let Some(ref mut ms) = cmse {
        let mse_out = if nan_mse || (skipna && any_w && !any_mse) {
            f64::NAN
        } else {
            s_mse / thermo.g()
        };
        ms[lj] = T::from_f64(mse_out);
    }
    if let Some(ref mut kes) = cke {
        let ke_out = if nan_ke || (skipna && any_w && !any_ke) {
            f64::NAN
        } else {
            s_ke / thermo.g()
        };
        kes[lj] = T::from_f64(ke_out);
    }
}

fn run_energy_tiles_1d<T: ZeroAllocFloat>(
    out_dse: &mut [T],
    out_mse: Option<&mut [T]>,
    out_ke: Option<&mut [T]>,
    ncol: usize,
    nlev: usize,
    run_tile: impl Fn(usize, &mut [T], Option<&mut [T]>, Option<&mut [T]>) + Sync,
) {
    if should_parallelize(ncol * nlev) {
        let vertical_tile = fullpos_core::runtime_config::vertical_tile_cols();
        match (out_mse, out_ke) {
            (Some(om), Some(ok)) => {
                out_dse
                    .par_chunks_mut(vertical_tile)
                    .zip(om.par_chunks_mut(vertical_tile))
                    .zip(ok.par_chunks_mut(vertical_tile))
                    .enumerate()
                    .for_each(|(t, ((cd, cm), ck))| {
                        run_tile(t * vertical_tile, cd, Some(cm), Some(ck));
                    });
            }
            (Some(om), None) => {
                out_dse
                    .par_chunks_mut(vertical_tile)
                    .zip(om.par_chunks_mut(vertical_tile))
                    .enumerate()
                    .for_each(|(t, (cd, cm))| {
                        run_tile(t * vertical_tile, cd, Some(cm), None);
                    });
            }
            (None, Some(ok)) => {
                out_dse
                    .par_chunks_mut(vertical_tile)
                    .zip(ok.par_chunks_mut(vertical_tile))
                    .enumerate()
                    .for_each(|(t, (cd, ck))| {
                        run_tile(t * vertical_tile, cd, None, Some(ck));
                    });
            }
            (None, None) => {
                out_dse
                    .par_chunks_mut(vertical_tile)
                    .enumerate()
                    .for_each(|(t, cd)| {
                        run_tile(t * vertical_tile, cd, None, None);
                    });
            }
        }
    } else {
        run_tile(0, out_dse, out_mse, out_ke);
    }
}

type EnergyStridedTile<'a, T> = (
    usize,
    usize,
    &'a mut [T],
    Option<&'a mut [T]>,
    Option<&'a mut [T]>,
);

type IvtStridedTile<'a, T> = (usize, usize, &'a mut [T], &'a mut [T], &'a mut [T]);

fn collect_energy_strided_tiles<'a, T>(
    out_dse: &'a mut [T],
    out_mse: Option<&'a mut [T]>,
    out_ke: Option<&'a mut [T]>,
    n_outer: usize,
    n_inner: usize,
    strided_tile: usize,
) -> Vec<EnergyStridedTile<'a, T>> {
    let mut tiles = Vec::with_capacity(n_outer * n_inner.div_ceil(strided_tile));
    let mut dse_chunks = out_dse.chunks_exact_mut(n_inner);
    let mut mse_chunks = out_mse.map(|s| s.chunks_exact_mut(n_inner));
    let mut ke_chunks = out_ke.map(|s| s.chunks_exact_mut(n_inner));

    for o in 0..n_outer {
        let od = dse_chunks.next().expect("dse chunks");
        let om = mse_chunks.as_mut().map(|it| it.next().expect("mse chunks"));
        let ok = ke_chunks.as_mut().map(|it| it.next().expect("ke chunks"));

        let d_segs = od.chunks_mut(strided_tile);
        let mut m_segs = om.map(|s| s.chunks_mut(strided_tile));
        let mut k_segs = ok.map(|s| s.chunks_mut(strided_tile));

        for (t_idx, ds) in d_segs.enumerate() {
            let ms = m_segs.as_mut().map(|it| it.next().expect("mse seg"));
            let ks = k_segs.as_mut().map(|it| it.next().expect("ke seg"));
            tiles.push((o, t_idx * strided_tile, ds, ms, ks));
        }
    }
    tiles
}

#[allow(clippy::too_many_arguments)]
fn run_energy_strided_hybrid_explicit<T: ZeroAllocFloat, C: ThermoConstSource>(
    t: &[T],
    q: Option<&[T]>,
    phi: &[T],
    u: Option<&[T]>,
    v: Option<&[T]>,
    hyb: &HybridPrecomp<'_>,
    ps: &[f64],
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    has_bounds: bool,
    skipna: bool,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    out_dse: &mut [T],
    out_mse: Option<&mut [T]>,
    out_ke: Option<&mut [T]>,
    thermo: C,
) {
    let ncol = n_outer * n_inner;
    let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
    let tiles =
        collect_energy_strided_tiles(out_dse, out_mse, out_ke, n_outer, n_inner, strided_tile);
    let da = &hyb.da;
    let db = &hyb.db;
    let ak = hyb.ak;
    let bk = hyb.bk;

    let run_tile =
        |scratch: &mut IntegralScratch<f64>,
         (o, col_start, sd, mut sm, mut sk): EnergyStridedTile<'_, T>| {
            let tile_cols = sd.len();
            let ps_row = &ps[o * n_inner + col_start..o * n_inner + col_start + tile_cols];
            let base = o * nlev * n_inner + col_start;

            if !has_bounds {
                scratch.acc0[..tile_cols].fill(0.0);
                scratch.acc1[..tile_cols].fill(0.0);
                scratch.acc2[..tile_cols].fill(0.0);
                for k in 0..nlev {
                    let da_k = da[k];
                    let db_k = db[k];
                    let off = base + k * n_inner;
                    let tr = &t[off..off + tile_cols];
                    let pr = &phi[off..off + tile_cols];
                    for lj in 0..tile_cols {
                        let w = da_k + db_k * ps_row[lj];
                        scratch.acc0[lj] +=
                            (thermo.cp_dry() * tr[lj].to_f64() + pr[lj].to_f64()) * w;
                    }
                    if let Some(qs) = q {
                        let qr = &qs[off..off + tile_cols];
                        for lj in 0..tile_cols {
                            let w = da_k + db_k * ps_row[lj];
                            scratch.acc1[lj] += qr[lj].to_f64() * w;
                        }
                    }
                    if let (Some(us), Some(vs)) = (u, v) {
                        let ur = &us[off..off + tile_cols];
                        let vr = &vs[off..off + tile_cols];
                        for lj in 0..tile_cols {
                            let w = da_k + db_k * ps_row[lj];
                            let uk = ur[lj].to_f64();
                            let vk = vr[lj].to_f64();
                            scratch.acc2[lj] += 0.5 * (uk * uk + vk * vk) * w;
                        }
                    }
                }
                for lj in 0..tile_cols {
                    if skipna
                        && (!scratch.acc0[lj].is_finite()
                            || (sm.is_some() && !scratch.acc1[lj].is_finite())
                            || (sk.is_some() && !scratch.acc2[lj].is_finite()))
                    {
                        let ps_j = ps_row[lj];
                        let mut sdse = 0.0_f64;
                        let mut smse = 0.0_f64;
                        let mut ske = 0.0_f64;
                        let (mut ad, mut am, mut ak_f) = (false, false, false);
                        for k in 0..nlev {
                            let idx = (o * nlev + k) * n_inner + col_start + lj;
                            let w = da[k] + db[k] * ps_j;
                            let tk = t[idx].to_f64();
                            let pk = phi[idx].to_f64();
                            if tk.is_finite() && pk.is_finite() {
                                sdse += (thermo.cp_dry() * tk + pk) * w;
                                ad = true;
                                if let Some(qs) = q {
                                    let qk = qs[idx].to_f64();
                                    if qk.is_finite() {
                                        smse += (thermo.cp_dry() * tk + pk + thermo.lv() * qk) * w;
                                        am = true;
                                    }
                                }
                            }
                            if let (Some(us), Some(vs)) = (u, v) {
                                let uk = us[idx].to_f64();
                                let vk = vs[idx].to_f64();
                                if uk.is_finite() && vk.is_finite() {
                                    ske += 0.5 * (uk * uk + vk * vk) * w;
                                    ak_f = true;
                                }
                            }
                        }
                        sd[lj] = T::from_f64(if ad { sdse / thermo.g() } else { f64::NAN });
                        if let Some(ref mut m_seg) = sm {
                            m_seg[lj] = T::from_f64(if am { smse / thermo.g() } else { f64::NAN });
                        }
                        if let Some(ref mut k_seg) = sk {
                            k_seg[lj] = T::from_f64(if ak_f { ske / thermo.g() } else { f64::NAN });
                        }
                    } else {
                        sd[lj] = T::from_f64(scratch.acc0[lj] / thermo.g());
                        if let Some(ref mut m_seg) = sm {
                            m_seg[lj] = T::from_f64(
                                (scratch.acc0[lj] + thermo.lv() * scratch.acc1[lj]) / thermo.g(),
                            );
                        }
                        if let Some(ref mut k_seg) = sk {
                            k_seg[lj] = T::from_f64(scratch.acc2[lj] / thermo.g());
                        }
                    }
                }
                return;
            }

            // Bounded strided explicit phi
            for lj in 0..tile_cols {
                let j = o * n_inner + col_start + lj;
                let ps_j = ps_row[lj];
                let col_top = if !hyb.reversed {
                    ak[0] + bk[0] * ps_j
                } else {
                    ak[nlev] + bk[nlev] * ps_j
                };
                let col_bot = if !hyb.reversed {
                    ak[nlev] + bk[nlev] * ps_j
                } else {
                    ak[0] + bk[0] * ps_j
                };
                let Some((et, eb, _)) =
                    resolve_col_bounds(col_top, col_bot, p_top, p_bottom, None, false, j)
                else {
                    let nan = T::from_f64(f64::NAN);
                    sd[lj] = nan;
                    if let Some(ref mut m_seg) = sm {
                        m_seg[lj] = nan;
                    }
                    if let Some(ref mut k_seg) = sk {
                        k_seg[lj] = nan;
                    }
                    continue;
                };
                let mut sdse = 0.0_f64;
                let mut smse = 0.0_f64;
                let mut ske = 0.0_f64;
                let (mut ad, mut am, mut ak_f) = (false, false, false);
                let (mut nd, mut nm, mut nk) = (false, false, false);
                let mut any_w = false;
                for k in 0..nlev {
                    let (lo, hi) = hyb.layer_bounds(k, ps_j);
                    let w = layer_overlap(lo, hi, et, eb);
                    if w > 0.0 {
                        any_w = true;
                        let idx = (o * nlev + k) * n_inner + col_start + lj;
                        let tk = t[idx].to_f64();
                        let pk = phi[idx].to_f64();
                        if tk.is_finite() && pk.is_finite() {
                            sdse += (thermo.cp_dry() * tk + pk) * w;
                            ad = true;
                            if let Some(qs) = q {
                                let qk = qs[idx].to_f64();
                                if qk.is_finite() {
                                    smse += (thermo.cp_dry() * tk + pk + thermo.lv() * qk) * w;
                                    am = true;
                                } else if !skipna {
                                    nm = true;
                                }
                            }
                        } else if !skipna {
                            nd = true;
                            nm = true;
                        }
                        if let (Some(us), Some(vs)) = (u, v) {
                            let uk = us[idx].to_f64();
                            let vk = vs[idx].to_f64();
                            if uk.is_finite() && vk.is_finite() {
                                ske += 0.5 * (uk * uk + vk * vk) * w;
                                ak_f = true;
                            } else if !skipna {
                                nk = true;
                            }
                        }
                    }
                }
                sd[lj] = T::from_f64(if nd || (skipna && any_w && !ad) {
                    f64::NAN
                } else {
                    sdse / thermo.g()
                });
                if let Some(ref mut m_seg) = sm {
                    m_seg[lj] = T::from_f64(if nm || (skipna && any_w && !am) {
                        f64::NAN
                    } else {
                        smse / thermo.g()
                    });
                }
                if let Some(ref mut k_seg) = sk {
                    k_seg[lj] = T::from_f64(if nk || (skipna && any_w && !ak_f) {
                        f64::NAN
                    } else {
                        ske / thermo.g()
                    });
                }
            }
        };

    if should_parallelize(ncol * nlev) {
        tiles.into_par_iter().for_each_init(
            || IntegralScratch::<f64>::new(nlev, false, false, strided_tile),
            run_tile,
        );
    } else {
        let mut sc = IntegralScratch::<f64>::new(nlev, false, false, strided_tile);
        for tile in tiles {
            run_tile(&mut sc, tile);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_energy_strided_hybrid_hydrostatic<T: ZeroAllocFloat, C: ThermoConstSource>(
    t: &[T],
    q: Option<&[T]>,
    u: Option<&[T]>,
    v: Option<&[T]>,
    orog: BoundSpec<'_>,
    hyb: &HybridPrecomp<'_>,
    ps: &[f64],
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    has_bounds: bool,
    skipna: bool,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    out_dse: &mut [T],
    out_mse: Option<&mut [T]>,
    out_ke: Option<&mut [T]>,
    thermo: C,
) {
    let ncol = n_outer * n_inner;
    let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
    let tiles =
        collect_energy_strided_tiles(out_dse, out_mse, out_ke, n_outer, n_inner, strided_tile);
    let ak = hyb.ak;
    let bk = hyb.bk;

    let run_tile =
        |scratch: &mut IntegralScratch<f64>,
         (o, col_start, sd, mut sm, mut sk): EnergyStridedTile<'_, T>| {
            let tile_cols = sd.len();
            let ps_row = &ps[o * n_inner + col_start..o * n_inner + col_start + tile_cols];

            for lj in 0..tile_cols {
                let j = o * n_inner + col_start + lj;
                let orog_j = orog.get(j).unwrap_or(0.0);
                scratch.phi_bot[lj] = orog_j;
                scratch.acc0[lj] = 0.0;
                scratch.acc1[lj] = 0.0;
                scratch.acc2[lj] = 0.0;

                if !orog_j.is_finite() {
                    scratch.col_valid[lj] = false;
                    continue;
                }
                if has_bounds {
                    let ps_j = ps_row[lj];
                    let col_top = if !hyb.reversed {
                        ak[0] + bk[0] * ps_j
                    } else {
                        ak[nlev] + bk[nlev] * ps_j
                    };
                    let col_bot = if !hyb.reversed {
                        ak[nlev] + bk[nlev] * ps_j
                    } else {
                        ak[0] + bk[0] * ps_j
                    };
                    if let Some((et, eb, _)) =
                        resolve_col_bounds(col_top, col_bot, p_top, p_bottom, None, false, j)
                    {
                        scratch.et_tile[lj] = et;
                        scratch.eb_tile[lj] = eb;
                        scratch.col_valid[lj] = true;
                    } else {
                        scratch.col_valid[lj] = false;
                    }
                } else {
                    scratch.et_tile[lj] = 0.0;
                    scratch.eb_tile[lj] = f64::INFINITY;
                    scratch.col_valid[lj] = true;
                }
            }

            let base = o * nlev * n_inner + col_start;
            let step_k = |k: usize, scratch: &mut IntegralScratch<f64>| {
                let off = base + k * n_inner;
                let tr = &t[off..off + tile_cols];
                let qr = q.map(|qs| &qs[off..off + tile_cols]);
                let ur = u.map(|us| &us[off..off + tile_cols]);
                let vr = v.map(|vs| &vs[off..off + tile_cols]);
                let is_top = if !hyb.reversed { k == 0 } else { k == nlev - 1 };

                if !hyb.reversed && k < hyb.n_pure_p {
                    let dp = hyb.prefix_dp[k];
                    let lnpr = hyb.prefix_lnpr[k];
                    let alph = hyb.prefix_alph[k];
                    let p_t = ak[k];
                    let p_b = ak[k + 1];
                    for lj in 0..tile_cols {
                        if !scratch.col_valid[lj] {
                            continue;
                        }
                        let tk = tr[lj].to_f64();
                        let qk = qr.map_or(0.0, |r| r[lj].to_f64());
                        let r_moist = if qr.is_some() {
                            thermo.r_moist(qk)
                        } else {
                            thermo.rd()
                        };
                        let rt = r_moist * tk;
                        let phi_k = scratch.phi_bot[lj] + alph * rt;
                        scratch.phi_bot[lj] += rt * lnpr;
                        let w = if has_bounds {
                            layer_overlap(p_t, p_b, scratch.et_tile[lj], scratch.eb_tile[lj])
                        } else {
                            dp
                        };
                        if w > 0.0 {
                            scratch.acc0[lj] += (thermo.cp_dry() * tk + phi_k) * w;
                            if qr.is_some() {
                                scratch.acc1[lj] += qk * w;
                            }
                            if let (Some(u_r), Some(v_r)) = (ur, vr) {
                                let uk = u_r[lj].to_f64();
                                let vk = v_r[lj].to_f64();
                                scratch.acc2[lj] += 0.5 * (uk * uk + vk * vk) * w;
                            }
                        }
                    }
                } else {
                    let a0 = ak[k];
                    let b0 = bk[k];
                    let a1 = ak[k + 1];
                    let b1 = bk[k + 1];
                    for lj in 0..tile_cols {
                        if !scratch.col_valid[lj] {
                            continue;
                        }
                        let ps_j = ps_row[lj];
                        let p0 = a0 + b0 * ps_j;
                        let p1 = a1 + b1 * ps_j;
                        let (p_t, p_b) = if !hyb.reversed { (p0, p1) } else { (p1, p0) };
                        let dp = p_b - p_t;
                        let (lnpr, alph) = eval_gphpre_layer_fast(
                            p_t,
                            p_b,
                            is_top,
                            hyb.has_zero_top,
                            thermo.top_pressure(),
                        );
                        let tk = tr[lj].to_f64();
                        let qk = qr.map_or(0.0, |r| r[lj].to_f64());
                        let r_moist = if qr.is_some() {
                            thermo.r_moist(qk)
                        } else {
                            thermo.rd()
                        };
                        let rt = r_moist * tk;
                        let phi_k = scratch.phi_bot[lj] + alph * rt;
                        scratch.phi_bot[lj] += rt * lnpr;
                        let w = if has_bounds {
                            layer_overlap(p_t, p_b, scratch.et_tile[lj], scratch.eb_tile[lj])
                        } else {
                            dp
                        };
                        if w > 0.0 {
                            scratch.acc0[lj] += (thermo.cp_dry() * tk + phi_k) * w;
                            if qr.is_some() {
                                scratch.acc1[lj] += qk * w;
                            }
                            if let (Some(u_r), Some(v_r)) = (ur, vr) {
                                let uk = u_r[lj].to_f64();
                                let vk = v_r[lj].to_f64();
                                scratch.acc2[lj] += 0.5 * (uk * uk + vk * vk) * w;
                            }
                        }
                    }
                }
            };

            if !hyb.reversed {
                for k in (0..nlev).rev() {
                    step_k(k, scratch);
                }
            } else {
                for k in 0..nlev {
                    step_k(k, scratch);
                }
            }

            for lj in 0..tile_cols {
                if !scratch.col_valid[lj] {
                    let nan = T::from_f64(f64::NAN);
                    sd[lj] = nan;
                    if let Some(ref mut m_seg) = sm {
                        m_seg[lj] = nan;
                    }
                    if let Some(ref mut k_seg) = sk {
                        k_seg[lj] = nan;
                    }
                    continue;
                }
                if skipna
                    && (!scratch.acc0[lj].is_finite()
                        || (sm.is_some() && !scratch.acc1[lj].is_finite())
                        || (sk.is_some() && !scratch.acc2[lj].is_finite()))
                {
                    let j = o * n_inner + col_start + lj;
                    let ps_j = ps_row[lj];
                    let mut phi_bot = orog.get(j).unwrap_or(0.0);
                    let (mut sdse, mut smse, mut ske) = (0.0_f64, 0.0_f64, 0.0_f64);
                    let (mut ad, mut am, mut ak_f) = (false, false, false);
                    let mut any_w = false;
                    let mut step_skip = |k: usize| {
                        let idx = (o * nlev + k) * n_inner + col_start + lj;
                        let (p_t, p_b) = hyb.layer_bounds(k, ps_j);
                        let is_top = if !hyb.reversed { k == 0 } else { k == nlev - 1 };
                        let (lnpr, alph) = eval_gphpre_layer_fast(
                            p_t,
                            p_b,
                            is_top,
                            hyb.has_zero_top,
                            thermo.top_pressure(),
                        );
                        let tk = t[idx].to_f64();
                        let qk = q.map_or(0.0, |qs| qs[idx].to_f64());
                        let r_moist = if q.is_some() && qk.is_finite() {
                            thermo.r_moist(qk)
                        } else {
                            thermo.rd()
                        };
                        let phi_k = if tk.is_finite() {
                            let rt = r_moist * tk;
                            let pk = phi_bot + alph * rt;
                            phi_bot += rt * lnpr;
                            pk
                        } else {
                            f64::NAN
                        };
                        let w = if has_bounds {
                            layer_overlap(p_t, p_b, scratch.et_tile[lj], scratch.eb_tile[lj])
                        } else {
                            p_b - p_t
                        };
                        if w > 0.0 {
                            any_w = true;
                            if tk.is_finite() && phi_k.is_finite() {
                                sdse += (thermo.cp_dry() * tk + phi_k) * w;
                                ad = true;
                                if let Some(qs) = q {
                                    let qv = qs[idx].to_f64();
                                    if qv.is_finite() {
                                        smse +=
                                            (thermo.cp_dry() * tk + phi_k + thermo.lv() * qv) * w;
                                        am = true;
                                    }
                                }
                            }
                            if let (Some(us), Some(vs)) = (u, v) {
                                let uk = us[idx].to_f64();
                                let vk = vs[idx].to_f64();
                                if uk.is_finite() && vk.is_finite() {
                                    ske += 0.5 * (uk * uk + vk * vk) * w;
                                    ak_f = true;
                                }
                            }
                        }
                    };
                    if !hyb.reversed {
                        for k in (0..nlev).rev() {
                            step_skip(k);
                        }
                    } else {
                        for k in 0..nlev {
                            step_skip(k);
                        }
                    }
                    sd[lj] = T::from_f64(if any_w && !ad {
                        f64::NAN
                    } else {
                        sdse / thermo.g()
                    });
                    if let Some(ref mut m_seg) = sm {
                        m_seg[lj] = T::from_f64(if any_w && !am {
                            f64::NAN
                        } else {
                            smse / thermo.g()
                        });
                    }
                    if let Some(ref mut k_seg) = sk {
                        k_seg[lj] = T::from_f64(if any_w && !ak_f {
                            f64::NAN
                        } else {
                            ske / thermo.g()
                        });
                    }
                } else {
                    sd[lj] = T::from_f64(scratch.acc0[lj] / thermo.g());
                    if let Some(ref mut m_seg) = sm {
                        m_seg[lj] = T::from_f64(
                            (scratch.acc0[lj] + thermo.lv() * scratch.acc1[lj]) / thermo.g(),
                        );
                    }
                    if let Some(ref mut k_seg) = sk {
                        k_seg[lj] = T::from_f64(scratch.acc2[lj] / thermo.g());
                    }
                }
            }
        };

    if should_parallelize(ncol * nlev) {
        tiles.into_par_iter().for_each_init(
            || IntegralScratch::<f64>::new(nlev, false, false, strided_tile),
            run_tile,
        );
    } else {
        let mut sc = IntegralScratch::<f64>::new(nlev, false, false, strided_tile);
        for tile in tiles {
            run_tile(&mut sc, tile);
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
fn eval_energy_1d_explicit_exact<T: ZeroAllocFloat, C: ThermoConstSource>(
    t: &[T],
    q: Option<&[T]>,
    phi: &[T],
    u: Option<&[T]>,
    v: Option<&[T]>,
    weights: &[f64],
    k_start: usize,
    k_end: usize,
    skipna: bool,
    o: usize,
    nlev: usize,
    n_inner: usize,
    col_start: usize,
    lj: usize,
    sd: &mut [T],
    mut sm: Option<&mut [T]>,
    mut sk: Option<&mut [T]>,
    thermo: C,
) {
    let (mut s_dse, mut s_mse, mut s_ke) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut any_d, mut any_m, mut any_k) = (false, false, false);
    let (mut nan_d, mut nan_m, mut nan_k) = (false, false, false);
    let mut any_w = false;

    let col_base = if n_inner == 1 {
        (col_start + lj) * nlev
    } else {
        o * nlev * n_inner + col_start + lj
    };
    for (k, &w) in weights.iter().enumerate().take(k_end).skip(k_start) {
        if w > 0.0 {
            any_w = true;
            let idx = col_base + k * n_inner;
            let tk = t[idx].to_f64();
            let pk = phi[idx].to_f64();
            if tk.is_finite() && pk.is_finite() {
                s_dse += (thermo.cp_dry() * tk + pk) * w;
                any_d = true;
                if let Some(qs) = q {
                    let qk = qs[idx].to_f64();
                    if qk.is_finite() {
                        s_mse += (thermo.cp_dry() * tk + pk + thermo.lv() * qk) * w;
                        any_m = true;
                    } else if !skipna {
                        nan_m = true;
                    }
                }
            } else if !skipna {
                nan_d = true;
                nan_m = true;
            }
            if let (Some(us), Some(vs)) = (u, v) {
                let uk = us[idx].to_f64();
                let vk = vs[idx].to_f64();
                if uk.is_finite() && vk.is_finite() {
                    s_ke += 0.5 * (uk * uk + vk * vk) * w;
                    any_k = true;
                } else if !skipna {
                    nan_k = true;
                }
            }
        }
    }

    sd[lj] = T::from_f64(if nan_d || (skipna && any_w && !any_d) {
        f64::NAN
    } else {
        s_dse / thermo.g()
    });
    if let Some(ref mut ms) = sm {
        ms[lj] = T::from_f64(if nan_m || (skipna && any_w && !any_m) {
            f64::NAN
        } else {
            s_mse / thermo.g()
        });
    }
    if let Some(ref mut ks) = sk {
        ks[lj] = T::from_f64(if nan_k || (skipna && any_w && !any_k) {
            f64::NAN
        } else {
            s_ke / thermo.g()
        });
    }
}

#[allow(clippy::too_many_arguments)]
#[cold]
#[inline(never)]
fn eval_energy_1d_hydro_exact<T: ZeroAllocFloat, C: ThermoConstSource>(
    t: &[T],
    q: Option<&[T]>,
    u: Option<&[T]>,
    v: Option<&[T]>,
    orog: BoundSpec<'_>,
    weights: &[f64],
    lnpr: &[f64],
    alph: &[f64],
    reversed: bool,
    skipna: bool,
    o: usize,
    nlev: usize,
    n_inner: usize,
    col_start: usize,
    lj: usize,
    sd: &mut [T],
    mut sm: Option<&mut [T]>,
    mut sk: Option<&mut [T]>,
    thermo: C,
) {
    let j = o * n_inner + col_start + lj;
    let orog_j = orog.get(j).unwrap_or(0.0);
    if !orog_j.is_finite() {
        let nan = T::from_f64(f64::NAN);
        sd[lj] = nan;
        if let Some(ref mut ms) = sm {
            ms[lj] = nan;
        }
        if let Some(ref mut ks) = sk {
            ks[lj] = nan;
        }
        return;
    }
    let mut phi_bot = orog_j;
    let (mut s_dse, mut s_mse, mut s_ke) = (0.0_f64, 0.0_f64, 0.0_f64);
    let (mut any_d, mut any_m, mut any_k) = (false, false, false);
    let (mut nan_d, mut nan_m, mut nan_k) = (false, false, false);
    let mut any_w = false;

    let col_base = if n_inner == 1 {
        j * nlev
    } else {
        o * nlev * n_inner + col_start + lj
    };
    let mut step = |k: usize| {
        let idx = col_base + k * n_inner;
        let tk = t[idx].to_f64();
        let qk = q.map_or(0.0, |qs| qs[idx].to_f64());
        let phi_k = if skipna && !tk.is_finite() {
            f64::NAN
        } else {
            let r_moist = if q.is_some() && (!skipna || qk.is_finite()) {
                thermo.r_moist(qk)
            } else {
                thermo.rd()
            };
            let rt = r_moist * tk;
            let pk = phi_bot + alph[k] * rt;
            phi_bot += rt * lnpr[k];
            pk
        };
        let w = weights[k];
        if w > 0.0 {
            any_w = true;
            if tk.is_finite() && phi_k.is_finite() {
                s_dse += (thermo.cp_dry() * tk + phi_k) * w;
                any_d = true;
                if q.is_some() {
                    if qk.is_finite() {
                        s_mse += (thermo.cp_dry() * tk + phi_k + thermo.lv() * qk) * w;
                        any_m = true;
                    } else if !skipna {
                        nan_m = true;
                    }
                }
            } else if !skipna {
                nan_d = true;
                nan_m = true;
            }
            if let (Some(us), Some(vs)) = (u, v) {
                let uk = us[idx].to_f64();
                let vk = vs[idx].to_f64();
                if uk.is_finite() && vk.is_finite() {
                    s_ke += 0.5 * (uk * uk + vk * vk) * w;
                    any_k = true;
                } else if !skipna {
                    nan_k = true;
                }
            }
        }
    };

    if !reversed {
        for k in (0..nlev).rev() {
            step(k);
        }
    } else {
        for k in 0..nlev {
            step(k);
        }
    }

    sd[lj] = T::from_f64(if nan_d || (skipna && any_w && !any_d) {
        f64::NAN
    } else {
        s_dse / thermo.g()
    });
    if let Some(ref mut ms) = sm {
        ms[lj] = T::from_f64(if nan_m || (skipna && any_w && !any_m) {
            f64::NAN
        } else {
            s_mse / thermo.g()
        });
    }
    if let Some(ref mut ks) = sk {
        ks[lj] = T::from_f64(if nan_k || (skipna && any_w && !any_k) {
            f64::NAN
        } else {
            s_ke / thermo.g()
        });
    }
}

#[allow(clippy::too_many_arguments)]
fn run_energy_1d_pressure_fast<T: ZeroAllocFloat, C: ThermoConstSource>(
    t: &[T],
    q: Option<&[T]>,
    phi: Option<&[T]>,
    u: Option<&[T]>,
    v: Option<&[T]>,
    orog: BoundSpec<'_>,
    p1d: &Pressure1D,
    weights: &[f64],
    k_start: usize,
    k_end: usize,
    skipna: bool,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    out_dse: &mut [T],
    mut out_mse: Option<&mut [T]>,
    mut out_ke: Option<&mut [T]>,
    thermo: C,
) {
    let ncol = n_outer * n_inner;
    if !weights.is_empty() && k_start == 0 && k_end == 0 && weights[0].is_nan() {
        let nan = T::from_f64(f64::NAN);
        out_dse.fill(nan);
        if let Some(ref mut m) = out_mse {
            m.fill(nan);
        }
        if let Some(ref mut k) = out_ke {
            k.fill(nan);
        }
        return;
    }

    if let Some(phi_slice) = phi {
        if n_inner == 1 {
            let run_tile = |col_start: usize,
                            cdse: &mut [T],
                            mut cmse: Option<&mut [T]>,
                            mut cke: Option<&mut [T]>| {
                for lj in 0..cdse.len() {
                    let j = col_start + lj;
                    let off = j * nlev;
                    let tc = &t[off..off + nlev];
                    let pc = &phi_slice[off..off + nlev];
                    let qc = q.map(|s| &s[off..off + nlev]);
                    let uc = u.map(|s| &s[off..off + nlev]);
                    let vc = v.map(|s| &s[off..off + nlev]);

                    let (mut s_dse, mut s_q, mut s_ke) = (0.0_f64, 0.0_f64, 0.0_f64);
                    for k in k_start..k_end {
                        let w = weights[k];
                        let tk = tc[k].to_f64();
                        let pk = pc[k].to_f64();
                        s_dse += (thermo.cp_dry() * tk + pk) * w;
                        if let Some(qcol) = qc {
                            s_q += qcol[k].to_f64() * w;
                        }
                        if let (Some(ucol), Some(vcol)) = (uc, vc) {
                            let uk = ucol[k].to_f64();
                            let vk = vcol[k].to_f64();
                            s_ke += 0.5 * (uk * uk + vk * vk) * w;
                        }
                    }
                    let ok = s_dse.is_finite()
                        && (cmse.is_none() || s_q.is_finite())
                        && (cke.is_none() || s_ke.is_finite());
                    if ok {
                        cdse[lj] = T::from_f64(s_dse / thermo.g());
                        if let Some(ref mut ms) = cmse {
                            ms[lj] = T::from_f64((s_dse + thermo.lv() * s_q) / thermo.g());
                        }
                        if let Some(ref mut kes) = cke {
                            kes[lj] = T::from_f64(s_ke / thermo.g());
                        }
                    } else {
                        eval_energy_1d_explicit_exact(
                            t,
                            q,
                            phi_slice,
                            u,
                            v,
                            weights,
                            k_start,
                            k_end,
                            skipna,
                            0,
                            nlev,
                            1,
                            col_start,
                            lj,
                            cdse,
                            cmse.as_deref_mut(),
                            cke.as_deref_mut(),
                            thermo,
                        );
                    }
                }
            };
            run_energy_tiles_1d(out_dse, out_mse, out_ke, ncol, nlev, run_tile);
            return;
        }

        let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
        let tiles =
            collect_energy_strided_tiles(out_dse, out_mse, out_ke, n_outer, n_inner, strided_tile);
        let run_tile =
            |scratch: &mut IntegralScratch<f64>,
             (o, col_start, sd, mut sm, mut sk): EnergyStridedTile<'_, T>| {
                let tile_cols = sd.len();
                scratch.acc0[..tile_cols].fill(0.0);
                scratch.acc1[..tile_cols].fill(0.0);
                scratch.acc2[..tile_cols].fill(0.0);
                let base = o * nlev * n_inner + col_start;
                for (k, &wk) in weights.iter().enumerate().take(k_end).skip(k_start) {
                    if wk == 0.0 {
                        continue;
                    }
                    let off = base + k * n_inner;
                    let tr = &t[off..off + tile_cols];
                    let pr = &phi_slice[off..off + tile_cols];
                    for lj in 0..tile_cols {
                        scratch.acc0[lj] +=
                            (thermo.cp_dry() * tr[lj].to_f64() + pr[lj].to_f64()) * wk;
                    }
                    if let Some(qs) = q {
                        let qr = &qs[off..off + tile_cols];
                        for lj in 0..tile_cols {
                            scratch.acc1[lj] += qr[lj].to_f64() * wk;
                        }
                    }
                    if let (Some(us), Some(vs)) = (u, v) {
                        let ur = &us[off..off + tile_cols];
                        let vr = &vs[off..off + tile_cols];
                        for lj in 0..tile_cols {
                            let uk = ur[lj].to_f64();
                            let vk = vr[lj].to_f64();
                            scratch.acc2[lj] += 0.5 * (uk * uk + vk * vk) * wk;
                        }
                    }
                }
                for lj in 0..tile_cols {
                    let ok = scratch.acc0[lj].is_finite()
                        && (sm.is_none() || scratch.acc1[lj].is_finite())
                        && (sk.is_none() || scratch.acc2[lj].is_finite());
                    if ok {
                        sd[lj] = T::from_f64(scratch.acc0[lj] / thermo.g());
                        if let Some(ref mut m_seg) = sm {
                            m_seg[lj] = T::from_f64(
                                (scratch.acc0[lj] + thermo.lv() * scratch.acc1[lj]) / thermo.g(),
                            );
                        }
                        if let Some(ref mut k_seg) = sk {
                            k_seg[lj] = T::from_f64(scratch.acc2[lj] / thermo.g());
                        }
                    } else {
                        eval_energy_1d_explicit_exact(
                            t,
                            q,
                            phi_slice,
                            u,
                            v,
                            weights,
                            k_start,
                            k_end,
                            skipna,
                            o,
                            nlev,
                            n_inner,
                            col_start,
                            lj,
                            sd,
                            sm.as_deref_mut(),
                            sk.as_deref_mut(),
                            thermo,
                        );
                    }
                }
            };
        if should_parallelize(ncol * nlev) {
            tiles.into_par_iter().for_each_init(
                || IntegralScratch::<f64>::new(nlev, false, false, strided_tile),
                run_tile,
            );
        } else {
            let mut sc = IntegralScratch::<f64>::new(nlev, false, false, strided_tile);
            for tile in tiles {
                run_tile(&mut sc, tile);
            }
        }
        return;
    }

    // Hydrostatic GPHPRE + GPGEO on 1D pressure grid: precompute (lnpr, alph) once in O(nlev)!
    let col_top = if !p1d.reversed {
        p1d.p_lo[0]
    } else {
        p1d.p_lo[nlev - 1]
    };
    let top_pressure = thermo.top_pressure();
    let has_zero_top = col_top <= top_pressure;
    let top_k = if !p1d.reversed { 0 } else { nlev - 1 };
    let mut lnpr = Vec::with_capacity(nlev);
    let mut alph = Vec::with_capacity(nlev);
    for k in 0..nlev {
        let (lp, al) = eval_gphpre_layer_fast(
            p1d.p_lo[k],
            p1d.p_hi[k],
            k == top_k,
            has_zero_top,
            top_pressure,
        );
        lnpr.push(lp);
        alph.push(al);
    }

    if n_inner == 1 {
        let run_tile = |col_start: usize,
                        cdse: &mut [T],
                        mut cmse: Option<&mut [T]>,
                        mut cke: Option<&mut [T]>| {
            let tile_cols = cdse.len();
            let mut lj = 0usize;
            while lj + 4 <= tile_cols {
                let j0 = col_start + lj;
                let orog4 = [
                    orog.get(j0).unwrap_or(0.0),
                    orog.get(j0 + 1).unwrap_or(0.0),
                    orog.get(j0 + 2).unwrap_or(0.0),
                    orog.get(j0 + 3).unwrap_or(0.0),
                ];
                if orog4.iter().all(|v| v.is_finite()) {
                    let mut phi_bot = orog4;
                    let mut s_dse = [0.0_f64; 4];
                    let mut s_q = [0.0_f64; 4];
                    let mut s_ke = [0.0_f64; 4];
                    let off0 = j0 * nlev;
                    let t0 = &t[off0..off0 + nlev];
                    let t1 = &t[off0 + nlev..off0 + 2 * nlev];
                    let t2 = &t[off0 + 2 * nlev..off0 + 3 * nlev];
                    let t3 = &t[off0 + 3 * nlev..off0 + 4 * nlev];
                    let qs = q.map(|s| {
                        (
                            &s[off0..off0 + nlev],
                            &s[off0 + nlev..off0 + 2 * nlev],
                            &s[off0 + 2 * nlev..off0 + 3 * nlev],
                            &s[off0 + 3 * nlev..off0 + 4 * nlev],
                        )
                    });
                    let uvs = match (u, v) {
                        (Some(us), Some(vs)) => Some((
                            &us[off0..off0 + nlev],
                            &us[off0 + nlev..off0 + 2 * nlev],
                            &us[off0 + 2 * nlev..off0 + 3 * nlev],
                            &us[off0 + 3 * nlev..off0 + 4 * nlev],
                            &vs[off0..off0 + nlev],
                            &vs[off0 + nlev..off0 + 2 * nlev],
                            &vs[off0 + 2 * nlev..off0 + 3 * nlev],
                            &vs[off0 + 3 * nlev..off0 + 4 * nlev],
                        )),
                        _ => None,
                    };

                    let mut step_k = |k: usize| {
                        let wk = weights[k];
                        let lk = lnpr[k];
                        let ak = alph[k];
                        let tk = [
                            t0[k].to_f64(),
                            t1[k].to_f64(),
                            t2[k].to_f64(),
                            t3[k].to_f64(),
                        ];
                        let qk = match qs {
                            Some((q0, q1, q2, q3)) => [
                                q0[k].to_f64(),
                                q1[k].to_f64(),
                                q2[k].to_f64(),
                                q3[k].to_f64(),
                            ],
                            None => [0.0; 4],
                        };
                        if wk > 0.0 {
                            for m in 0..4 {
                                let r_moist = if qs.is_some() {
                                    thermo.r_moist(qk[m])
                                } else {
                                    thermo.rd()
                                };
                                let rt = r_moist * tk[m];
                                let phi_k = phi_bot[m] + ak * rt;
                                phi_bot[m] += rt * lk;
                                s_dse[m] += (thermo.cp_dry() * tk[m] + phi_k) * wk;
                                if qs.is_some() {
                                    s_q[m] += qk[m] * wk;
                                }
                            }
                            if let Some((u0, u1, u2, u3, v0, v1, v2, v3)) = uvs {
                                let uk = [
                                    u0[k].to_f64(),
                                    u1[k].to_f64(),
                                    u2[k].to_f64(),
                                    u3[k].to_f64(),
                                ];
                                let vk = [
                                    v0[k].to_f64(),
                                    v1[k].to_f64(),
                                    v2[k].to_f64(),
                                    v3[k].to_f64(),
                                ];
                                for m in 0..4 {
                                    s_ke[m] += 0.5 * (uk[m] * uk[m] + vk[m] * vk[m]) * wk;
                                }
                            }
                        } else {
                            for m in 0..4 {
                                let r_moist = if qs.is_some() {
                                    thermo.r_moist(qk[m])
                                } else {
                                    thermo.rd()
                                };
                                phi_bot[m] += r_moist * tk[m] * lk;
                            }
                        }
                    };
                    if !p1d.reversed {
                        for k in (0..nlev).rev() {
                            step_k(k);
                        }
                    } else {
                        for k in 0..nlev {
                            step_k(k);
                        }
                    }

                    for m in 0..4 {
                        let ok = s_dse[m].is_finite()
                            && (cmse.is_none() || s_q[m].is_finite())
                            && (cke.is_none() || s_ke[m].is_finite());
                        if ok {
                            cdse[lj + m] = T::from_f64(s_dse[m] / thermo.g());
                            if let Some(ref mut ms) = cmse {
                                ms[lj + m] =
                                    T::from_f64((s_dse[m] + thermo.lv() * s_q[m]) / thermo.g());
                            }
                            if let Some(ref mut kes) = cke {
                                kes[lj + m] = T::from_f64(s_ke[m] / thermo.g());
                            }
                        } else {
                            eval_energy_1d_hydro_exact(
                                t,
                                q,
                                u,
                                v,
                                orog,
                                weights,
                                &lnpr,
                                &alph,
                                p1d.reversed,
                                skipna,
                                0,
                                nlev,
                                1,
                                col_start,
                                lj + m,
                                cdse,
                                cmse.as_deref_mut(),
                                cke.as_deref_mut(),
                                thermo,
                            );
                        }
                    }
                    lj += 4;
                    continue;
                }
                for m in 0..4 {
                    eval_energy_1d_hydro_exact(
                        t,
                        q,
                        u,
                        v,
                        orog,
                        weights,
                        &lnpr,
                        &alph,
                        p1d.reversed,
                        skipna,
                        0,
                        nlev,
                        1,
                        col_start,
                        lj + m,
                        cdse,
                        cmse.as_deref_mut(),
                        cke.as_deref_mut(),
                        thermo,
                    );
                }
                lj += 4;
            }
            while lj < tile_cols {
                eval_energy_1d_hydro_exact(
                    t,
                    q,
                    u,
                    v,
                    orog,
                    weights,
                    &lnpr,
                    &alph,
                    p1d.reversed,
                    skipna,
                    0,
                    nlev,
                    1,
                    col_start,
                    lj,
                    cdse,
                    cmse.as_deref_mut(),
                    cke.as_deref_mut(),
                    thermo,
                );
                lj += 1;
            }
        };
        run_energy_tiles_1d(out_dse, out_mse, out_ke, ncol, nlev, run_tile);
        return;
    }

    let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
    let tiles =
        collect_energy_strided_tiles(out_dse, out_mse, out_ke, n_outer, n_inner, strided_tile);
    let run_tile =
        |scratch: &mut IntegralScratch<f64>,
         (o, col_start, sd, mut sm, mut sk): EnergyStridedTile<'_, T>| {
            let tile_cols = sd.len();
            for lj in 0..tile_cols {
                let j = o * n_inner + col_start + lj;
                let orog_j = orog.get(j).unwrap_or(0.0);
                scratch.phi_bot[lj] = orog_j;
                scratch.acc0[lj] = 0.0;
                scratch.acc1[lj] = 0.0;
                scratch.acc2[lj] = 0.0;
                scratch.col_valid[lj] = orog_j.is_finite();
            }
            let base = o * nlev * n_inner + col_start;
            let step_k = |k: usize, scratch: &mut IntegralScratch<f64>| {
                let off = base + k * n_inner;
                let tr = &t[off..off + tile_cols];
                let qr = q.map(|qs| &qs[off..off + tile_cols]);
                let wk = weights[k];
                let lk = lnpr[k];
                let ak = alph[k];
                if wk > 0.0 {
                    for lj in 0..tile_cols {
                        let tk = tr[lj].to_f64();
                        let qk = qr.map_or(0.0, |r| r[lj].to_f64());
                        let r_moist = if qr.is_some() {
                            thermo.r_moist(qk)
                        } else {
                            thermo.rd()
                        };
                        let rt = r_moist * tk;
                        let phi_k = scratch.phi_bot[lj] + ak * rt;
                        scratch.phi_bot[lj] += rt * lk;
                        scratch.acc0[lj] += (thermo.cp_dry() * tk + phi_k) * wk;
                        if qr.is_some() {
                            scratch.acc1[lj] += qk * wk;
                        }
                    }
                    if let (Some(us), Some(vs)) = (u, v) {
                        let ur = &us[off..off + tile_cols];
                        let vr = &vs[off..off + tile_cols];
                        for lj in 0..tile_cols {
                            let uk = ur[lj].to_f64();
                            let vk = vr[lj].to_f64();
                            scratch.acc2[lj] += 0.5 * (uk * uk + vk * vk) * wk;
                        }
                    }
                } else {
                    for lj in 0..tile_cols {
                        let tk = tr[lj].to_f64();
                        let qk = qr.map_or(0.0, |r| r[lj].to_f64());
                        let r_moist = if qr.is_some() {
                            thermo.r_moist(qk)
                        } else {
                            thermo.rd()
                        };
                        scratch.phi_bot[lj] += r_moist * tk * lk;
                    }
                }
            };
            if !p1d.reversed {
                for k in (0..nlev).rev() {
                    step_k(k, scratch);
                }
            } else {
                for k in 0..nlev {
                    step_k(k, scratch);
                }
            }

            for lj in 0..tile_cols {
                let ok = scratch.col_valid[lj]
                    && scratch.acc0[lj].is_finite()
                    && (sm.is_none() || scratch.acc1[lj].is_finite())
                    && (sk.is_none() || scratch.acc2[lj].is_finite());
                if ok {
                    sd[lj] = T::from_f64(scratch.acc0[lj] / thermo.g());
                    if let Some(ref mut m_seg) = sm {
                        m_seg[lj] = T::from_f64(
                            (scratch.acc0[lj] + thermo.lv() * scratch.acc1[lj]) / thermo.g(),
                        );
                    }
                    if let Some(ref mut k_seg) = sk {
                        k_seg[lj] = T::from_f64(scratch.acc2[lj] / thermo.g());
                    }
                } else {
                    eval_energy_1d_hydro_exact(
                        t,
                        q,
                        u,
                        v,
                        orog,
                        weights,
                        &lnpr,
                        &alph,
                        p1d.reversed,
                        skipna,
                        o,
                        nlev,
                        n_inner,
                        col_start,
                        lj,
                        sd,
                        sm.as_deref_mut(),
                        sk.as_deref_mut(),
                        thermo,
                    );
                }
            }
        };
    if should_parallelize(ncol * nlev) {
        tiles.into_par_iter().for_each_init(
            || IntegralScratch::<f64>::new(nlev, false, false, strided_tile),
            run_tile,
        );
    } else {
        let mut sc = IntegralScratch::<f64>::new(nlev, false, false, strided_tile);
        for tile in tiles {
            run_tile(&mut sc, tile);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_energy_pressure_coords<T: ZeroAllocFloat, P: FullposFloat, C: ThermoConstSource>(
    t: &[T],
    q: Option<&[T]>,
    phi: Option<&[T]>,
    u: Option<&[T]>,
    v: Option<&[T]>,
    orog: BoundSpec<'_>,
    p1d_opt: Option<&Pressure1D>,
    p_nd: &[P],
    is_1d: bool,
    is_full: bool,
    ps: Option<&[f64]>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    has_bounds: bool,
    skipna: bool,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    out_dse: &mut [T],
    out_mse: Option<&mut [T]>,
    out_ke: Option<&mut [T]>,
    thermo: C,
) -> Result<()> {
    if let Some(p1d) = p1d_opt {
        let fast_weights = if !has_bounds && ps.is_none() {
            Some((&p1d.dp[..], (0, nlev)))
        } else {
            p1d.eff_weights.as_ref().map(|w| (&w[..], p1d.active_range))
        };
        if let Some((weights, (k_start, k_end))) = fast_weights {
            run_energy_1d_pressure_fast(
                t, q, phi, u, v, orog, p1d, weights, k_start, k_end, skipna, n_outer, nlev,
                n_inner, out_dse, out_mse, out_ke, thermo,
            );
            return Ok(());
        }
    }

    let ncol = n_outer * n_inner;
    let p_nlev = nlev + usize::from(!is_full);
    let strided_tile = fullpos_core::runtime_config::strided_tile_cols();
    let tiles =
        collect_energy_strided_tiles(out_dse, out_mse, out_ke, n_outer, n_inner, strided_tile);

    let run_tile = |scratch: &mut IntegralScratch<P>,
                    (o, col_start, sd, mut sm, mut sk): EnergyStridedTile<'_, T>|
     -> Result<()> {
        let tile_cols = sd.len();
        for lj in 0..tile_cols {
            let j = o * n_inner + col_start + lj;
            let ps_j = ps.map(|s| s[j]);

            let (p_lo_slice, p_hi_slice, reversed, all_valid): (&[f64], &[f64], bool, bool) =
                if let Some(p1d) = p1d_opt {
                    (&p1d.p_lo, &p1d.p_hi, p1d.reversed, true)
                } else {
                    let p_col: &[P] = if n_inner == 1 {
                        &p_nd[j * p_nlev..(j + 1) * p_nlev]
                    } else {
                        for k in 0..p_nlev {
                            scratch.p_col_tmp[k] =
                                p_nd[(o * p_nlev + k) * n_inner + col_start + lj];
                        }
                        &scratch.p_col_tmp
                    };
                    let status = if is_full {
                        prepare_nd_full_col(p_col, nlev, skipna, &mut scratch.nd)?
                    } else {
                        prepare_nd_half_col(p_col, nlev, skipna, &mut scratch.nd)?
                    };
                    match status {
                        NdColStatus::AllMasked => {
                            let nan = T::from_f64(f64::NAN);
                            sd[lj] = nan;
                            if let Some(ref mut m_seg) = sm {
                                m_seg[lj] = nan;
                            }
                            if let Some(ref mut k_seg) = sk {
                                k_seg[lj] = nan;
                            }
                            continue;
                        }
                        NdColStatus::AllValid { reversed } => {
                            (&scratch.nd.p_lo, &scratch.nd.p_hi, reversed, true)
                        }
                        NdColStatus::HasMaskedLayers { reversed } => {
                            (&scratch.nd.p_lo, &scratch.nd.p_hi, reversed, false)
                        }
                    }
                };

            let _ = all_valid;
            // Find active finite top/bottom bounds for this column
            let (mut col_top, mut col_bot) = (f64::INFINITY, 0.0_f64);
            let mut bottom_k = nlev;
            for k in 0..nlev {
                let lo = p_lo_slice[k];
                let hi = p_hi_slice[k];
                if lo.is_finite() && hi.is_finite() {
                    if lo < col_top {
                        col_top = lo;
                    }
                    if hi >= col_bot {
                        col_bot = hi;
                        bottom_k = k;
                    }
                }
            }
            if bottom_k == nlev {
                let nan = T::from_f64(f64::NAN);
                sd[lj] = nan;
                if let Some(ref mut m_seg) = sm {
                    m_seg[lj] = nan;
                }
                if let Some(ref mut k_seg) = sk {
                    k_seg[lj] = nan;
                }
                continue;
            }
            let Some((et, eb, _)) =
                resolve_col_bounds(col_top, col_bot, p_top, p_bottom, ps_j, is_full, j)
            else {
                let nan = T::from_f64(f64::NAN);
                sd[lj] = nan;
                if let Some(ref mut m_seg) = sm {
                    m_seg[lj] = nan;
                }
                if let Some(ref mut k_seg) = sk {
                    k_seg[lj] = nan;
                }
                continue;
            };

            let (mut s_dse, mut s_mse, mut s_ke) = (0.0_f64, 0.0_f64, 0.0_f64);
            let (mut any_d, mut any_m, mut any_k) = (false, false, false);
            let (mut nan_d, mut nan_m, mut nan_k) = (false, false, false);
            let mut any_w = false;

            if let Some(phi_slice) = phi {
                for k in 0..nlev {
                    let lo = p_lo_slice[k];
                    let hi = p_hi_slice[k];
                    if !lo.is_finite() || !hi.is_finite() {
                        if !skipna {
                            nan_d = true;
                            nan_m = true;
                            nan_k = true;
                            break;
                        }
                        continue;
                    }
                    let eff_hi = if is_full && k == bottom_k {
                        if let Some(p_s) = ps_j {
                            if p_s > hi {
                                p_s
                            } else {
                                hi
                            }
                        } else {
                            hi
                        }
                    } else {
                        hi
                    };
                    let w = if has_bounds || ps_j.is_some() {
                        layer_overlap(lo, eff_hi, et, eb)
                    } else {
                        eff_hi - lo
                    };
                    if w > 0.0 {
                        any_w = true;
                        let idx = (o * nlev + k) * n_inner + col_start + lj;
                        let tk = t[idx].to_f64();
                        let pk = phi_slice[idx].to_f64();
                        if tk.is_finite() && pk.is_finite() {
                            s_dse += (thermo.cp_dry() * tk + pk) * w;
                            any_d = true;
                            if let Some(qs) = q {
                                let qk = qs[idx].to_f64();
                                if qk.is_finite() {
                                    s_mse += (thermo.cp_dry() * tk + pk + thermo.lv() * qk) * w;
                                    any_m = true;
                                } else if !skipna {
                                    nan_m = true;
                                }
                            }
                        } else if !skipna {
                            nan_d = true;
                            nan_m = true;
                        }
                        if let (Some(us), Some(vs)) = (u, v) {
                            let uk = us[idx].to_f64();
                            let vk = vs[idx].to_f64();
                            if uk.is_finite() && vk.is_finite() {
                                s_ke += 0.5 * (uk * uk + vk * vk) * w;
                                any_k = true;
                            } else if !skipna {
                                nan_k = true;
                            }
                        }
                    }
                }
            } else {
                // On-the-fly hydrostatic `GPHPRE` + `GPGEO` from bottom to top
                let orog_j = orog.get(j).unwrap_or(0.0);
                if !orog_j.is_finite() {
                    let nan = T::from_f64(f64::NAN);
                    sd[lj] = nan;
                    if let Some(ref mut m_seg) = sm {
                        m_seg[lj] = nan;
                    }
                    if let Some(ref mut k_seg) = sk {
                        k_seg[lj] = nan;
                    }
                    continue;
                }
                let mut phi_bot = orog_j;
                let top_pressure = thermo.top_pressure();
                let has_zero_top = col_top <= top_pressure;
                let step_p = |k: usize,
                              phi_bot: &mut f64,
                              s_dse: &mut f64,
                              s_mse: &mut f64,
                              s_ke: &mut f64,
                              any_d: &mut bool,
                              any_m: &mut bool,
                              any_k: &mut bool,
                              nan_d: &mut bool,
                              nan_m: &mut bool,
                              nan_k: &mut bool,
                              any_w: &mut bool| {
                    let lo = p_lo_slice[k];
                    let hi = p_hi_slice[k];
                    if !lo.is_finite() || !hi.is_finite() {
                        if !skipna {
                            *nan_d = true;
                            *nan_m = true;
                            *nan_k = true;
                        }
                        return;
                    }
                    let eff_hi = if is_full && k == bottom_k {
                        if let Some(p_s) = ps_j {
                            if p_s > hi {
                                p_s
                            } else {
                                hi
                            }
                        } else {
                            hi
                        }
                    } else {
                        hi
                    };
                    // If `ps_j` cuts through or above this layer:
                    let (hydro_hi, hydro_valid) = if let Some(p_s) = ps_j {
                        if lo >= p_s {
                            (eff_hi, false)
                        } else {
                            (fmin_fast(eff_hi, p_s), true)
                        }
                    } else {
                        (eff_hi, true)
                    };
                    let idx = (o * nlev + k) * n_inner + col_start + lj;
                    let tk = t[idx].to_f64();
                    let qk = q.map_or(0.0, |qs| qs[idx].to_f64());

                    let phi_k = if hydro_valid {
                        if skipna && !tk.is_finite() {
                            f64::NAN
                        } else {
                            let is_top = (lo - col_top).abs() <= 1.0e-12;
                            let (lnpr, alph) = eval_gphpre_layer_fast(
                                lo,
                                hydro_hi,
                                is_top,
                                has_zero_top,
                                top_pressure,
                            );
                            let r_moist = if q.is_some() && (!skipna || qk.is_finite()) {
                                thermo.r_moist(qk)
                            } else {
                                thermo.rd()
                            };
                            let rt = r_moist * tk;
                            let pk = *phi_bot + alph * rt;
                            *phi_bot += rt * lnpr;
                            pk
                        }
                    } else {
                        0.0
                    };

                    let w = if has_bounds || ps_j.is_some() {
                        layer_overlap(lo, eff_hi, et, eb)
                    } else {
                        eff_hi - lo
                    };
                    if w > 0.0 {
                        *any_w = true;
                        if tk.is_finite() && phi_k.is_finite() {
                            *s_dse += (thermo.cp_dry() * tk + phi_k) * w;
                            *any_d = true;
                            if q.is_some() {
                                if qk.is_finite() {
                                    *s_mse += (thermo.cp_dry() * tk + phi_k + thermo.lv() * qk) * w;
                                    *any_m = true;
                                } else if !skipna {
                                    *nan_m = true;
                                }
                            }
                        } else if !skipna {
                            *nan_d = true;
                            *nan_m = true;
                        }
                        if let (Some(us), Some(vs)) = (u, v) {
                            let uk = us[idx].to_f64();
                            let vk = vs[idx].to_f64();
                            if uk.is_finite() && vk.is_finite() {
                                *s_ke += 0.5 * (uk * uk + vk * vk) * w;
                                *any_k = true;
                            } else if !skipna {
                                *nan_k = true;
                            }
                        }
                    }
                };

                if !reversed {
                    for k in (0..nlev).rev() {
                        step_p(
                            k,
                            &mut phi_bot,
                            &mut s_dse,
                            &mut s_mse,
                            &mut s_ke,
                            &mut any_d,
                            &mut any_m,
                            &mut any_k,
                            &mut nan_d,
                            &mut nan_m,
                            &mut nan_k,
                            &mut any_w,
                        );
                    }
                } else {
                    for k in 0..nlev {
                        step_p(
                            k,
                            &mut phi_bot,
                            &mut s_dse,
                            &mut s_mse,
                            &mut s_ke,
                            &mut any_d,
                            &mut any_m,
                            &mut any_k,
                            &mut nan_d,
                            &mut nan_m,
                            &mut nan_k,
                            &mut any_w,
                        );
                    }
                }
            }

            sd[lj] = T::from_f64(if nan_d || (skipna && any_w && !any_d) {
                f64::NAN
            } else {
                s_dse / thermo.g()
            });
            if let Some(ref mut m_seg) = sm {
                m_seg[lj] = T::from_f64(if nan_m || (skipna && any_w && !any_m) {
                    f64::NAN
                } else {
                    s_mse / thermo.g()
                });
            }
            if let Some(ref mut k_seg) = sk {
                k_seg[lj] = T::from_f64(if nan_k || (skipna && any_w && !any_k) {
                    f64::NAN
                } else {
                    s_ke / thermo.g()
                });
            }
        }
        Ok(())
    };

    if should_parallelize(ncol * nlev) {
        tiles.into_par_iter().try_for_each_init(
            || IntegralScratch::<P>::new(nlev, !is_1d, !is_full, strided_tile),
            run_tile,
        )?;
    } else {
        let mut sc = IntegralScratch::<P>::new(nlev, !is_1d, !is_full, strided_tile);
        for tile in tiles {
            run_tile(&mut sc, tile)?;
        }
    }
    Ok(())
}

/// Convenience 2D `(ncol, nlev)` wrapper for [`diagnose_column_energy_strided`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn diagnose_column_energy<T: ZeroAllocFloat, P: FullposFloat>(
    t: &[T],
    q: Option<&[T]>,
    phi: Option<&[T]>,
    u: Option<&[T]>,
    v: Option<&[T]>,
    orog: BoundSpec<'_>,
    ncol: usize,
    nlev: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    skipna: bool,
) -> Result<ColumnEnergyResult<T>> {
    diagnose_column_energy_strided(
        t, q, phi, u, v, orog, ncol, nlev, 1, coord, p_top, p_bottom, skipna,
    )
}

/// Convenience 2D `(ncol, nlev)` wrapper for [`diagnose_column_energy_strided_with_constants`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn diagnose_column_energy_with_constants<T: ZeroAllocFloat, P: FullposFloat>(
    t: &[T],
    q: Option<&[T]>,
    phi: Option<&[T]>,
    u: Option<&[T]>,
    v: Option<&[T]>,
    orog: BoundSpec<'_>,
    ncol: usize,
    nlev: usize,
    coord: VerticalCoord<'_, P>,
    p_top: BoundSpec<'_>,
    p_bottom: BoundSpec<'_>,
    skipna: bool,
    constants: &ThermodynamicConstants,
) -> Result<ColumnEnergyResult<T>> {
    diagnose_column_energy_strided_with_constants(
        t, q, phi, u, v, orog, ncol, nlev, 1, coord, p_top, p_bottom, skipna, constants,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hydrostatic::{gpgeo, gphpre, gprcp};
    use fullpos_core::constants::{RG, RLVTT};

    #[test]
    fn test_constant_field_discrete_mass_conservation() {
        let ak = [0.0, 10_000.0, 20_000.0, 10_000.0, 0.0];
        let bk = [0.0, 0.1, 0.3, 0.7, 1.0];
        let ps = [101_325.0_f64, 85_000.0, 98_500.0];
        let ncol = ps.len();
        let nlev = 4;
        let vals = vec![2.5_f64; ncol * nlev];
        let out = column_integral(
            &vals,
            ncol,
            nlev,
            VerticalCoord::<f64>::Hybrid {
                ak: &ak,
                bk: &bk,
                ps: &ps,
            },
            BoundSpec::None,
            BoundSpec::None,
            ColumnIntegralConfig::default(),
        )
        .unwrap();
        for (j, &p_s) in ps.iter().enumerate() {
            let expected = 2.5 * p_s / RG;
            assert!((out[j] - expected).abs() < 1.0e-12);
        }
    }

    #[test]
    fn test_strided_axis0_matches_axis_last_and_partial_bounds() {
        let n_outer = 2;
        let nlev = 5;
        let n_inner = 4;
        let ncol = n_outer * n_inner;
        let p_half = [10_000.0, 25_000.0, 50_000.0, 75_000.0, 90_000.0, 100_000.0];
        let p_half_rev: Vec<f64> = p_half.iter().copied().rev().collect();

        let mut q_last = vec![0.0_f64; ncol * nlev];
        let mut q_strided = vec![0.0_f64; n_outer * nlev * n_inner];
        for o in 0..n_outer {
            for i in 0..n_inner {
                let j = o * n_inner + i;
                for k in 0..nlev {
                    let val = 1.0e-3 * (1.0 + k as f64 + 0.3 * j as f64);
                    q_last[j * nlev + k] = val;
                    q_strided[(o * nlev + k) * n_inner + i] = val;
                }
            }
        }
        let mut q_last_rev = vec![0.0_f64; ncol * nlev];
        for j in 0..ncol {
            for k in 0..nlev {
                q_last_rev[j * nlev + (nlev - 1 - k)] = q_last[j * nlev + k];
            }
        }

        let res_last = column_integral_strided(
            &q_last,
            ncol,
            nlev,
            1,
            VerticalCoord::HalfPressures {
                p_half: &p_half,
                is_1d: true,
                ps: None,
            },
            BoundSpec::Scalar(30_000.0),
            BoundSpec::Scalar(85_000.0),
            ColumnIntegralConfig::default(),
        )
        .unwrap();
        let res_strided = column_integral_strided(
            &q_strided,
            n_outer,
            nlev,
            n_inner,
            VerticalCoord::HalfPressures {
                p_half: &p_half,
                is_1d: true,
                ps: None,
            },
            BoundSpec::Scalar(30_000.0),
            BoundSpec::Scalar(85_000.0),
            ColumnIntegralConfig::default(),
        )
        .unwrap();
        let res_rev = column_integral_strided(
            &q_last_rev,
            ncol,
            nlev,
            1,
            VerticalCoord::HalfPressures {
                p_half: &p_half_rev,
                is_1d: true,
                ps: None,
            },
            BoundSpec::Scalar(30_000.0),
            BoundSpec::Scalar(85_000.0),
            ColumnIntegralConfig::default(),
        )
        .unwrap();

        for j in 0..ncol {
            assert!((res_last[j] - res_strided[j]).abs() < 1.0e-14);
            assert!((res_last[j] - res_rev[j]).abs() < 1.0e-14);
        }
    }

    #[test]
    fn test_terrain_masked_nan_endpoints_nd() {
        let ncol = 2;
        let nlev = 4;
        // Descending N-D full pressures with NaN at surface endpoint in col 0 and TOA endpoint in col 1
        let p_full = [
            f64::NAN,
            80_000.0,
            50_000.0,
            20_000.0,
            90_000.0,
            70_000.0,
            40_000.0,
            f64::NAN,
        ];
        let vals = [f64::NAN, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, f64::NAN];

        let out_prop = column_integral(
            &vals,
            ncol,
            nlev,
            VerticalCoord::FullPressures {
                p_full: &p_full,
                is_1d: false,
                ps: None,
            },
            BoundSpec::None,
            BoundSpec::None,
            ColumnIntegralConfig {
                divide_by_g: true,
                skipna: false,
            },
        )
        .unwrap();
        assert!(out_prop[0].is_nan() && out_prop[1].is_nan());

        let out_skip = column_integral(
            &vals,
            ncol,
            nlev,
            VerticalCoord::FullPressures {
                p_full: &p_full,
                is_1d: false,
                ps: None,
            },
            BoundSpec::None,
            BoundSpec::None,
            ColumnIntegralConfig {
                divide_by_g: true,
                skipna: true,
            },
        )
        .unwrap();
        // Col 0 finite levels [20000, 50000, 80000] -> edges [5000, 35000, 65000, 95000] -> dp = 90000
        assert!((out_skip[0] - 90_000.0 / RG).abs() < 1.0e-11);
        // Col 1 finite levels [40000, 70000, 90000] -> edges [25000, 55000, 80000, 100000] -> dp = 75000
        assert!((out_skip[1] - 75_000.0 / RG).abs() < 1.0e-11);
    }

    #[test]
    fn test_diagnose_column_energy_matches_gphpre_gpgeo_and_mse_identity() {
        let ak = [0.0, 5_000.0, 15_000.0, 10_000.0, 0.0];
        let bk = [0.0, 0.05, 0.25, 0.65, 1.0];
        let ps = [101_325.0_f64, 96_000.0];
        let orog = [0.0_f64, 2_500.0];
        let ncol = 2;
        let nlev = 4;
        let t = [215.0, 235.0, 265.0, 290.0, 212.0, 230.0, 260.0, 282.0];
        let q = [1e-6, 1e-4, 3e-3, 1.2e-2, 1e-6, 1e-4, 2e-3, 8e-3];
        let u = [15.0, 22.0, 10.0, 4.0, -5.0, 12.0, 8.0, 2.0];
        let v = [3.0, -4.0, 5.0, 1.0, 2.0, 3.0, -2.0, 4.0];

        let hfp = gphpre(&ak, &bk, &ps).unwrap();
        let thermo = gprcp(&q, ncol, nlev).unwrap();
        let geo = gpgeo(&t, &thermo.r, &hfp, &orog).unwrap();

        let res_hydro = diagnose_column_energy(
            &t,
            Some(&q),
            None,
            Some(&u),
            Some(&v),
            BoundSpec::PerColumn(&orog),
            ncol,
            nlev,
            VerticalCoord::<f64>::Hybrid {
                ak: &ak,
                bk: &bk,
                ps: &ps,
            },
            BoundSpec::None,
            BoundSpec::None,
            false,
        )
        .unwrap();
        let res_explicit = diagnose_column_energy(
            &t,
            Some(&q),
            Some(&geo.phi_full),
            Some(&u),
            Some(&v),
            BoundSpec::None,
            ncol,
            nlev,
            VerticalCoord::<f64>::Hybrid {
                ak: &ak,
                bk: &bk,
                ps: &ps,
            },
            BoundSpec::None,
            BoundSpec::None,
            false,
        )
        .unwrap();
        let tcwv = diagnose_tcwv(
            &q,
            ncol,
            nlev,
            VerticalCoord::<f64>::Hybrid {
                ak: &ak,
                bk: &bk,
                ps: &ps,
            },
            BoundSpec::None,
            BoundSpec::None,
            false,
        )
        .unwrap();

        let mse_h = res_hydro.mse.as_ref().unwrap();
        let mse_e = res_explicit.mse.as_ref().unwrap();
        let ke_h = res_hydro.ke.as_ref().unwrap();
        let ke_e = res_explicit.ke.as_ref().unwrap();

        for j in 0..ncol {
            assert!((res_hydro.dse[j] - res_explicit.dse[j]).abs() / res_explicit.dse[j] < 1.0e-14);
            assert!((mse_h[j] - mse_e[j]).abs() / mse_e[j] < 1.0e-14);
            assert!((ke_h[j] - ke_e[j]).abs() < 1.0e-12);
            let expected_mse = res_hydro.dse[j] + RLVTT * tcwv[j];
            assert!((mse_h[j] - expected_mse).abs() / expected_mse < 1.0e-14);
        }
    }
}
