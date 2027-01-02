//! Shared order, mode, quantile, and moment reduction kernels over CSR cell neighborhoods.

use fullpos_core::FullposFloat;

use crate::nonlinear::{heaviest_weight_index, MissingValueMode};

/// Small-cell cutoff below which sorting in L1 cache beats quickselect.
const ORDER_SORT_CUTOFF: usize = 32;

/// Unified statistical reduction kind shared by `voronoi` and `gridbox_stats`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StatKind {
    Mean,
    WeightedMean,
    Sum,
    Min,
    Max,
    Count,
    Variance,
    StdDev,
    Median,
    MedianIntegral,
    Mode,
    ModeIntegral,
    ModeBoolean,
    Quantile,
}

/// CSR row-pointer index width abstraction (`u32` for `voronoi`, `usize` for `gridbox_stats`).
pub(crate) trait RowPtrIndex: Copy + Sync {
    fn as_usize(self) -> usize;
}

impl RowPtrIndex for u32 {
    #[inline(always)]
    fn as_usize(self) -> usize {
        self as usize
    }
}

impl RowPtrIndex for usize {
    #[inline(always)]
    fn as_usize(self) -> usize {
        self
    }
}

/// Reusable per-worker scratch buffers for order/mode/quantile reductions (`0` per-cell allocs).
pub(crate) struct StatScratch {
    pub(crate) f64_buf: Vec<f64>,
    pub(crate) i64_buf: Vec<i64>,
    pub(crate) vw_buf: Vec<(f64, f64)>,
}

impl StatScratch {
    #[inline]
    pub(crate) fn for_stat(stat: StatKind, weighted_quantile: bool) -> Self {
        let need_f64 = matches!(stat, StatKind::Median | StatKind::Mode)
            || (stat == StatKind::Quantile && !weighted_quantile);
        let need_i64 = matches!(stat, StatKind::MedianIntegral | StatKind::ModeIntegral);
        let need_vw = stat == StatKind::Quantile && weighted_quantile;
        Self {
            f64_buf: if need_f64 {
                Vec::with_capacity(64)
            } else {
                Vec::new()
            },
            i64_buf: if need_i64 {
                Vec::with_capacity(64)
            } else {
                Vec::new()
            },
            vw_buf: if need_vw {
                Vec::with_capacity(64)
            } else {
                Vec::new()
            },
        }
    }
}

#[inline(always)]
pub(crate) fn is_valid_src(src_mask: Option<&[bool]>, idx: usize, v: f64) -> bool {
    src_mask.is_none_or(|m| m[idx]) && v.is_finite()
}

#[inline]
pub(crate) fn resolve_field_validity<T: FullposFloat>(
    src: &[T],
    src_mask: Option<&[bool]>,
    missing_mode: MissingValueMode,
) -> (MissingValueMode, bool) {
    let all_valid = src_mask.is_none() && src.iter().all(|v| v.to_f64().is_finite());
    let eff_mode = if all_valid && missing_mode != MissingValueMode::Heaviest {
        MissingValueMode::Renormalize
    } else {
        missing_mode
    };
    (eff_mode, all_valid)
}

#[inline]
pub(crate) fn resolve_field_validity_for_stat<T: FullposFloat>(
    src: &[T],
    src_mask: Option<&[bool]>,
    missing_mode: MissingValueMode,
    stat: StatKind,
) -> (MissingValueMode, bool) {
    if src_mask.is_none()
        && missing_mode.is_renormalize()
        && matches!(stat, StatKind::Mean | StatKind::Sum)
    {
        return (missing_mode, false);
    }
    resolve_field_validity(src, src_mask, missing_mode)
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn eval_heaviest_range<T: FullposFloat, R: RowPtrIndex>(
    row_ptr: &[R],
    col_idx: &[u32],
    weights: &[f64],
    src: &[T],
    src_mask: Option<&[bool]>,
    dst: &mut [T],
    row_start: usize,
    stat: StatKind,
) {
    let nan = T::from_f64(f64::NAN);
    for (local_i, out_cell) in dst.iter_mut().enumerate() {
        let i = row_start + local_i;
        let s = row_ptr[i].as_usize();
        let e = row_ptr[i + 1].as_usize();
        if s == e {
            *out_cell = if stat == StatKind::Count {
                T::ZERO
            } else {
                nan
            };
            continue;
        }
        let best_off = if weights.is_empty() {
            0
        } else {
            let Some(off) = heaviest_weight_index(&weights[s..e]) else {
                *out_cell = if stat == StatKind::Count {
                    T::ZERO
                } else {
                    nan
                };
                continue;
            };
            off
        };
        let idx = col_idx[s + best_off] as usize;
        let v = src[idx];
        let vf = v.to_f64();
        *out_cell = if !is_valid_src(src_mask, idx, vf) {
            if stat == StatKind::Count {
                T::ZERO
            } else {
                nan
            }
        } else {
            match stat {
                StatKind::Count => T::from_f64(1.0),
                StatKind::Variance | StatKind::StdDev => T::ZERO,
                StatKind::MedianIntegral | StatKind::ModeIntegral => {
                    T::from_f64((vf.round() as i64) as f64)
                }
                StatKind::Mode => T::from_f64(vf + 0.0),
                StatKind::ModeBoolean => T::from_f64(if vf >= 0.5 { 1.0 } else { 0.0 }),
                _ => v,
            }
        };
    }
}

#[cold]
#[inline(never)]
fn apply_missing_postpass<T: FullposFloat, R: RowPtrIndex>(
    row_ptr: &[R],
    col_idx: &[u32],
    weights: &[f64],
    src: &[T],
    src_mask: Option<&[bool]>,
    dst: &mut [T],
    row_start: usize,
    missing_mode: MissingValueMode,
) {
    let nan = T::from_f64(f64::NAN);
    match missing_mode {
        MissingValueMode::MissingIfAny => {
            for (local_i, out_cell) in dst.iter_mut().enumerate() {
                let i = row_start + local_i;
                let s = row_ptr[i].as_usize();
                let e = row_ptr[i + 1].as_usize();
                let any_missing = if weights.is_empty() {
                    col_idx[s..e].iter().any(|&j| {
                        let idx = j as usize;
                        !is_valid_src(src_mask, idx, src[idx].to_f64())
                    })
                } else {
                    col_idx[s..e].iter().zip(&weights[s..e]).any(|(&j, &w)| {
                        let idx = j as usize;
                        w > 0.0 && !is_valid_src(src_mask, idx, src[idx].to_f64())
                    })
                };
                if any_missing {
                    *out_cell = nan;
                }
            }
        }
        MissingValueMode::MissingIfHeaviest => {
            for (local_i, out_cell) in dst.iter_mut().enumerate() {
                let i = row_start + local_i;
                let s = row_ptr[i].as_usize();
                let e = row_ptr[i + 1].as_usize();
                if s == e {
                    continue;
                }
                let best_off = if weights.is_empty() {
                    0
                } else {
                    let Some(off) = heaviest_weight_index(&weights[s..e]) else {
                        *out_cell = nan;
                        continue;
                    };
                    off
                };
                let idx = col_idx[s + best_off] as usize;
                if !is_valid_src(src_mask, idx, src[idx].to_f64()) {
                    *out_cell = nan;
                }
            }
        }
        MissingValueMode::Renormalize
        | MissingValueMode::MissingIfAll
        | MissingValueMode::Heaviest => unreachable!(),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_stats_range_with_mode<T: FullposFloat, R: RowPtrIndex>(
    row_ptr: &[R],
    col_idx: &[u32],
    weights: &[f64],
    has_zero_weight_row: bool,
    src: &[T],
    src_mask: Option<&[bool]>,
    dst: &mut [T],
    row_start: usize,
    stat: StatKind,
    q: f64,
    disambiguate_max: bool,
    weighted_quantile: bool,
    missing_mode: MissingValueMode,
    all_valid: bool,
    scratch: &mut StatScratch,
) {
    if missing_mode == MissingValueMode::Heaviest {
        eval_heaviest_range(
            row_ptr, col_idx, weights, src, src_mask, dst, row_start, stat,
        );
        return;
    }

    match stat {
        StatKind::Mean => {
            eval_mean_range(row_ptr, col_idx, src, src_mask, dst, row_start, all_valid);
        }
        StatKind::WeightedMean => eval_weighted_mean_range(
            row_ptr,
            col_idx,
            weights,
            has_zero_weight_row,
            src,
            src_mask,
            dst,
            row_start,
            all_valid,
        ),
        StatKind::Sum => {
            eval_sum_range(row_ptr, col_idx, src, src_mask, dst, row_start, all_valid);
        }
        StatKind::Min => {
            eval_min_range(row_ptr, col_idx, src, src_mask, dst, row_start, all_valid);
        }
        StatKind::Max => {
            eval_max_range(row_ptr, col_idx, src, src_mask, dst, row_start, all_valid);
        }
        StatKind::Count => {
            eval_count_range(row_ptr, col_idx, src, src_mask, dst, row_start, all_valid);
        }
        StatKind::Variance => eval_variance_range(
            row_ptr, col_idx, src, src_mask, dst, row_start, all_valid, false,
        ),
        StatKind::StdDev => eval_variance_range(
            row_ptr, col_idx, src, src_mask, dst, row_start, all_valid, true,
        ),
        StatKind::Median => eval_median_range(
            row_ptr,
            col_idx,
            src,
            src_mask,
            dst,
            row_start,
            all_valid,
            &mut scratch.f64_buf,
        ),
        StatKind::Quantile => eval_quantile_range(
            row_ptr,
            col_idx,
            weights,
            src,
            src_mask,
            dst,
            row_start,
            q,
            weighted_quantile,
            all_valid,
            scratch,
        ),
        StatKind::MedianIntegral => eval_median_integral_range(
            row_ptr,
            col_idx,
            src,
            src_mask,
            dst,
            row_start,
            disambiguate_max,
            all_valid,
            &mut scratch.i64_buf,
        ),
        StatKind::Mode => eval_mode_range(
            row_ptr,
            col_idx,
            src,
            src_mask,
            dst,
            row_start,
            disambiguate_max,
            all_valid,
            &mut scratch.f64_buf,
        ),
        StatKind::ModeIntegral => eval_mode_integral_range(
            row_ptr,
            col_idx,
            src,
            src_mask,
            dst,
            row_start,
            disambiguate_max,
            all_valid,
            &mut scratch.i64_buf,
        ),
        StatKind::ModeBoolean => eval_mode_boolean_range(
            row_ptr,
            col_idx,
            src,
            src_mask,
            dst,
            row_start,
            disambiguate_max,
            all_valid,
        ),
    }

    if stat != StatKind::Count && !missing_mode.is_renormalize() {
        apply_missing_postpass(
            row_ptr,
            col_idx,
            weights,
            src,
            src_mask,
            dst,
            row_start,
            missing_mode,
        );
    }
}

#[cold]
#[inline(never)]
fn eval_mean_nan_fallback<T: FullposFloat>(cols: &[u32], src: &[T]) -> f64 {
    let mut fsum = 0.0_f64;
    let mut cnt = 0_usize;
    for &j in cols {
        let v = src[j as usize].to_f64();
        if v.is_finite() {
            fsum += v;
            cnt += 1;
        }
    }
    if cnt > 0 {
        fsum / (cnt as f64)
    } else {
        f64::NAN
    }
}

#[inline(never)]
fn eval_mean_masked_range<T: FullposFloat, R: RowPtrIndex>(
    row_ptr: &[R],
    col_idx: &[u32],
    src: &[T],
    mask: &[bool],
    dst: &mut [T],
    row_start: usize,
) {
    for (local_i, out_cell) in dst.iter_mut().enumerate() {
        let i = row_start + local_i;
        let s = row_ptr[i].as_usize();
        let e = row_ptr[i + 1].as_usize();
        let mut sum = 0.0_f64;
        let mut cnt = 0_usize;
        for &j in &col_idx[s..e] {
            let idx = j as usize;
            let v = src[idx].to_f64();
            if mask[idx] && v.is_finite() {
                sum += v;
                cnt += 1;
            }
        }
        *out_cell = T::from_f64(if cnt > 0 {
            sum / (cnt as f64)
        } else {
            f64::NAN
        });
    }
}

fn eval_mean_range<T: FullposFloat, R: RowPtrIndex>(
    row_ptr: &[R],
    col_idx: &[u32],
    src: &[T],
    src_mask: Option<&[bool]>,
    dst: &mut [T],
    row_start: usize,
    all_valid: bool,
) {
    if !all_valid {
        if let Some(mask) = src_mask {
            eval_mean_masked_range(row_ptr, col_idx, src, mask, dst, row_start);
            return;
        }
    }
    for (local_i, out_cell) in dst.iter_mut().enumerate() {
        let i = row_start + local_i;
        let s = row_ptr[i].as_usize();
        let e = row_ptr[i + 1].as_usize();
        let len = e - s;
        if len == 0 {
            *out_cell = T::from_f64(f64::NAN);
            continue;
        }
        let cols = &col_idx[s..e];
        if len == 1 {
            let v = src[cols[0] as usize].to_f64();
            *out_cell = T::from_f64(if v.is_finite() { v } else { f64::NAN });
            continue;
        }
        let mut sum = 0.0_f64;
        for &j in cols {
            sum += src[j as usize].to_f64();
        }
        if sum.is_finite() {
            *out_cell = T::from_f64(sum / (len as f64));
        } else {
            *out_cell = T::from_f64(eval_mean_nan_fallback(cols, src));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_weighted_mean_range<T: FullposFloat, R: RowPtrIndex>(
    row_ptr: &[R],
    col_idx: &[u32],
    weights: &[f64],
    has_zero_weight_row: bool,
    src: &[T],
    src_mask: Option<&[bool]>,
    dst: &mut [T],
    row_start: usize,
    all_valid: bool,
) {
    if all_valid {
        if !has_zero_weight_row {
            for (local_i, out_cell) in dst.iter_mut().enumerate() {
                let i = row_start + local_i;
                let s = row_ptr[i].as_usize();
                let e = row_ptr[i + 1].as_usize();
                let len = e - s;
                if len == 0 {
                    *out_cell = T::from_f64(f64::NAN);
                    continue;
                }
                let cols = &col_idx[s..e];
                if len == 1 {
                    *out_cell = T::from_f64(src[cols[0] as usize].to_f64());
                    continue;
                }
                let mut sum_wv = 0.0_f64;
                for (&j, &w) in cols.iter().zip(&weights[s..e]) {
                    sum_wv += w * src[j as usize].to_f64();
                }
                *out_cell = T::from_f64(sum_wv);
            }
        } else {
            for (local_i, out_cell) in dst.iter_mut().enumerate() {
                let i = row_start + local_i;
                let s = row_ptr[i].as_usize();
                let e = row_ptr[i + 1].as_usize();
                if s == e {
                    *out_cell = T::from_f64(f64::NAN);
                    continue;
                }
                let mut sum_wv = 0.0_f64;
                let mut sum_w = 0.0_f64;
                for (&j, &w) in col_idx[s..e].iter().zip(&weights[s..e]) {
                    sum_wv += w * src[j as usize].to_f64();
                    sum_w += w;
                }
                *out_cell = T::from_f64(if sum_w > 0.0 { sum_wv } else { f64::NAN });
            }
        }
    } else {
        for (local_i, out_cell) in dst.iter_mut().enumerate() {
            let i = row_start + local_i;
            let s = row_ptr[i].as_usize();
            let e = row_ptr[i + 1].as_usize();
            if s == e {
                *out_cell = T::from_f64(f64::NAN);
                continue;
            }
            let mut fsum_wv = 0.0_f64;
            let mut fsum_w = 0.0_f64;
            for (&j, &w) in col_idx[s..e].iter().zip(&weights[s..e]) {
                let idx = j as usize;
                let v = src[idx].to_f64();
                if is_valid_src(src_mask, idx, v) && w > 0.0 {
                    fsum_wv += w * v;
                    fsum_w += w;
                }
            }
            *out_cell = T::from_f64(if fsum_w > 0.0 {
                fsum_wv / fsum_w
            } else {
                f64::NAN
            });
        }
    }
}

#[cold]
#[inline(never)]
fn eval_sum_nan_fallback<T: FullposFloat>(cols: &[u32], src: &[T]) -> f64 {
    let mut fsum = 0.0_f64;
    let mut cnt = 0_usize;
    for &j in cols {
        let v = src[j as usize].to_f64();
        if v.is_finite() {
            fsum += v;
            cnt += 1;
        }
    }
    if cnt > 0 {
        fsum
    } else {
        f64::NAN
    }
}

fn eval_sum_range<T: FullposFloat, R: RowPtrIndex>(
    row_ptr: &[R],
    col_idx: &[u32],
    src: &[T],
    src_mask: Option<&[bool]>,
    dst: &mut [T],
    row_start: usize,
    all_valid: bool,
) {
    match src_mask {
        Some(mask) if !all_valid => {
            for (local_i, out_cell) in dst.iter_mut().enumerate() {
                let i = row_start + local_i;
                let s = row_ptr[i].as_usize();
                let e = row_ptr[i + 1].as_usize();
                let mut sum = 0.0_f64;
                let mut cnt = 0_usize;
                for &j in &col_idx[s..e] {
                    let idx = j as usize;
                    let v = src[idx].to_f64();
                    if mask[idx] && v.is_finite() {
                        sum += v;
                        cnt += 1;
                    }
                }
                *out_cell = T::from_f64(if cnt > 0 { sum } else { f64::NAN });
            }
        }
        _ => {
            for (local_i, out_cell) in dst.iter_mut().enumerate() {
                let i = row_start + local_i;
                let s = row_ptr[i].as_usize();
                let e = row_ptr[i + 1].as_usize();
                if s == e {
                    *out_cell = T::from_f64(f64::NAN);
                    continue;
                }
                let cols = &col_idx[s..e];
                let mut sum = 0.0_f64;
                for &j in cols {
                    sum += src[j as usize].to_f64();
                }
                *out_cell = T::from_f64(if sum.is_finite() {
                    sum
                } else {
                    eval_sum_nan_fallback(cols, src)
                });
            }
        }
    }
}

fn eval_min_range<T: FullposFloat, R: RowPtrIndex>(
    row_ptr: &[R],
    col_idx: &[u32],
    src: &[T],
    src_mask: Option<&[bool]>,
    dst: &mut [T],
    row_start: usize,
    all_valid: bool,
) {
    if all_valid {
        for (local_i, out_cell) in dst.iter_mut().enumerate() {
            let i = row_start + local_i;
            let s = row_ptr[i].as_usize();
            let e = row_ptr[i + 1].as_usize();
            let mut best = f64::INFINITY;
            for &j in &col_idx[s..e] {
                let v = src[j as usize].to_f64();
                if v < best {
                    best = v;
                }
            }
            *out_cell = T::from_f64(if best.is_finite() { best } else { f64::NAN });
        }
    } else {
        for (local_i, out_cell) in dst.iter_mut().enumerate() {
            let i = row_start + local_i;
            let s = row_ptr[i].as_usize();
            let e = row_ptr[i + 1].as_usize();
            let mut best = f64::INFINITY;
            for &j in &col_idx[s..e] {
                let idx = j as usize;
                let v = src[idx].to_f64();
                if is_valid_src(src_mask, idx, v) && v < best {
                    best = v;
                }
            }
            *out_cell = T::from_f64(if best.is_finite() { best } else { f64::NAN });
        }
    }
}

fn eval_max_range<T: FullposFloat, R: RowPtrIndex>(
    row_ptr: &[R],
    col_idx: &[u32],
    src: &[T],
    src_mask: Option<&[bool]>,
    dst: &mut [T],
    row_start: usize,
    all_valid: bool,
) {
    if all_valid {
        for (local_i, out_cell) in dst.iter_mut().enumerate() {
            let i = row_start + local_i;
            let s = row_ptr[i].as_usize();
            let e = row_ptr[i + 1].as_usize();
            let mut best = f64::NEG_INFINITY;
            for &j in &col_idx[s..e] {
                let v = src[j as usize].to_f64();
                if v > best {
                    best = v;
                }
            }
            *out_cell = T::from_f64(if best.is_finite() { best } else { f64::NAN });
        }
    } else {
        for (local_i, out_cell) in dst.iter_mut().enumerate() {
            let i = row_start + local_i;
            let s = row_ptr[i].as_usize();
            let e = row_ptr[i + 1].as_usize();
            let mut best = f64::NEG_INFINITY;
            for &j in &col_idx[s..e] {
                let idx = j as usize;
                let v = src[idx].to_f64();
                if is_valid_src(src_mask, idx, v) && v > best {
                    best = v;
                }
            }
            *out_cell = T::from_f64(if best.is_finite() { best } else { f64::NAN });
        }
    }
}

fn eval_count_range<T: FullposFloat, R: RowPtrIndex>(
    row_ptr: &[R],
    col_idx: &[u32],
    src: &[T],
    src_mask: Option<&[bool]>,
    dst: &mut [T],
    row_start: usize,
    all_valid: bool,
) {
    if all_valid {
        for (local_i, out_cell) in dst.iter_mut().enumerate() {
            let i = row_start + local_i;
            let cnt = row_ptr[i + 1].as_usize() - row_ptr[i].as_usize();
            *out_cell = T::from_f64(cnt as f64);
        }
    } else {
        for (local_i, out_cell) in dst.iter_mut().enumerate() {
            let i = row_start + local_i;
            let s = row_ptr[i].as_usize();
            let e = row_ptr[i + 1].as_usize();
            let mut cnt = 0_usize;
            for &j in &col_idx[s..e] {
                let idx = j as usize;
                if is_valid_src(src_mask, idx, src[idx].to_f64()) {
                    cnt += 1;
                }
            }
            *out_cell = T::from_f64(cnt as f64);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_variance_range<T: FullposFloat, R: RowPtrIndex>(
    row_ptr: &[R],
    col_idx: &[u32],
    src: &[T],
    src_mask: Option<&[bool]>,
    dst: &mut [T],
    row_start: usize,
    all_valid: bool,
    take_sqrt: bool,
) {
    if all_valid {
        for (local_i, out_cell) in dst.iter_mut().enumerate() {
            let i = row_start + local_i;
            let s = row_ptr[i].as_usize();
            let e = row_ptr[i + 1].as_usize();
            let len = e - s;
            if len == 0 {
                *out_cell = T::from_f64(f64::NAN);
                continue;
            }
            if len == 1 {
                *out_cell = T::ZERO;
                continue;
            }
            let cols = &col_idx[s..e];
            if len == 2 {
                let d = src[cols[0] as usize].to_f64() - src[cols[1] as usize].to_f64();
                let var = 0.5 * d * d;
                *out_cell = T::from_f64(if take_sqrt { var.sqrt() } else { var });
                continue;
            }
            let mut sum = 0.0_f64;
            for &j in cols {
                sum += src[j as usize].to_f64();
            }
            let inv_n = 1.0 / (len as f64);
            let mean = sum * inv_n;
            let mut s2 = 0.0_f64;
            let mut s1 = 0.0_f64;
            for &j in cols {
                let d = src[j as usize].to_f64() - mean;
                s2 += d * d;
                s1 += d;
            }
            let m2 = (s2 - (s1 * s1) * inv_n).max(0.0);
            let var = m2 / ((len - 1) as f64);
            *out_cell = T::from_f64(if take_sqrt { var.sqrt() } else { var });
        }
    } else {
        for (local_i, out_cell) in dst.iter_mut().enumerate() {
            let i = row_start + local_i;
            let s = row_ptr[i].as_usize();
            let e = row_ptr[i + 1].as_usize();
            if s == e {
                *out_cell = T::from_f64(f64::NAN);
                continue;
            }
            let cols = &col_idx[s..e];
            let mut fsum = 0.0_f64;
            let mut cnt = 0_usize;
            for &j in cols {
                let idx = j as usize;
                let v = src[idx].to_f64();
                if is_valid_src(src_mask, idx, v) {
                    fsum += v;
                    cnt += 1;
                }
            }
            let val = if cnt == 0 {
                f64::NAN
            } else if cnt == 1 {
                0.0
            } else {
                let inv_n = 1.0 / (cnt as f64);
                let mean = fsum * inv_n;
                let mut s2 = 0.0_f64;
                let mut s1 = 0.0_f64;
                for &j in cols {
                    let idx = j as usize;
                    let v = src[idx].to_f64();
                    if is_valid_src(src_mask, idx, v) {
                        let d = v - mean;
                        s2 += d * d;
                        s1 += d;
                    }
                }
                let m2 = (s2 - (s1 * s1) * inv_n).max(0.0);
                let var = m2 / ((cnt - 1) as f64);
                if take_sqrt {
                    var.sqrt()
                } else {
                    var
                }
            };
            *out_cell = T::from_f64(val);
        }
    }
}

#[inline]
fn eval_median_f64(buf: &mut [f64]) -> f64 {
    let n = buf.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return buf[0];
    }
    let mid = n / 2;
    if n <= ORDER_SORT_CUTOFF {
        buf.sort_unstable_by(f64::total_cmp);
        if n % 2 == 1 {
            buf[mid]
        } else {
            0.5 * (buf[mid - 1] + buf[mid])
        }
    } else {
        let (_, &mut hi, _) = buf.select_nth_unstable_by(mid, f64::total_cmp);
        if n % 2 == 1 {
            hi
        } else {
            let lo = buf[..mid].iter().copied().fold(f64::NEG_INFINITY, f64::max);
            0.5 * (lo + hi)
        }
    }
}

#[inline(never)]
fn eval_median_masked_range<T: FullposFloat, R: RowPtrIndex>(
    row_ptr: &[R],
    col_idx: &[u32],
    src: &[T],
    mask: &[bool],
    dst: &mut [T],
    row_start: usize,
    buf: &mut Vec<f64>,
) {
    for (local_i, out_cell) in dst.iter_mut().enumerate() {
        let i = row_start + local_i;
        let s = row_ptr[i].as_usize();
        let e = row_ptr[i + 1].as_usize();
        buf.clear();
        for &j in &col_idx[s..e] {
            let idx = j as usize;
            let v = src[idx].to_f64();
            if mask[idx] && v.is_finite() {
                buf.push(v);
            }
        }
        *out_cell = T::from_f64(eval_median_f64(buf));
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_median_range<T: FullposFloat, R: RowPtrIndex>(
    row_ptr: &[R],
    col_idx: &[u32],
    src: &[T],
    src_mask: Option<&[bool]>,
    dst: &mut [T],
    row_start: usize,
    all_valid: bool,
    buf: &mut Vec<f64>,
) {
    if all_valid {
        for (local_i, out_cell) in dst.iter_mut().enumerate() {
            let i = row_start + local_i;
            let s = row_ptr[i].as_usize();
            let e = row_ptr[i + 1].as_usize();
            buf.clear();
            for &j in &col_idx[s..e] {
                buf.push(src[j as usize].to_f64());
            }
            *out_cell = T::from_f64(eval_median_f64(buf));
        }
    } else if let Some(mask) = src_mask {
        eval_median_masked_range(row_ptr, col_idx, src, mask, dst, row_start, buf);
    } else {
        for (local_i, out_cell) in dst.iter_mut().enumerate() {
            let i = row_start + local_i;
            let s = row_ptr[i].as_usize();
            let e = row_ptr[i + 1].as_usize();
            buf.clear();
            for &j in &col_idx[s..e] {
                let v = src[j as usize].to_f64();
                if v.is_finite() {
                    buf.push(v);
                }
            }
            *out_cell = T::from_f64(eval_median_f64(buf));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_quantile_range<T: FullposFloat, R: RowPtrIndex>(
    row_ptr: &[R],
    col_idx: &[u32],
    weights: &[f64],
    src: &[T],
    src_mask: Option<&[bool]>,
    dst: &mut [T],
    row_start: usize,
    q: f64,
    weighted_quantile: bool,
    all_valid: bool,
    scratch: &mut StatScratch,
) {
    if weighted_quantile {
        let vw_buf = &mut scratch.vw_buf;
        for (local_i, out_cell) in dst.iter_mut().enumerate() {
            let i = row_start + local_i;
            let s = row_ptr[i].as_usize();
            let e = row_ptr[i + 1].as_usize();
            vw_buf.clear();
            for (&j, &w) in col_idx[s..e].iter().zip(&weights[s..e]) {
                if w <= 0.0 {
                    continue;
                }
                let idx = j as usize;
                let v = src[idx].to_f64();
                if all_valid || is_valid_src(src_mask, idx, v) {
                    vw_buf.push((v + 0.0, w));
                }
            }
            *out_cell = T::from_f64(eval_quantile_weighted(vw_buf, q));
        }
    } else {
        let buf = &mut scratch.f64_buf;
        if all_valid {
            for (local_i, out_cell) in dst.iter_mut().enumerate() {
                let i = row_start + local_i;
                let s = row_ptr[i].as_usize();
                let e = row_ptr[i + 1].as_usize();
                buf.clear();
                for &j in &col_idx[s..e] {
                    buf.push(src[j as usize].to_f64());
                }
                *out_cell = T::from_f64(eval_quantile_unweighted(buf, q));
            }
        } else {
            for (local_i, out_cell) in dst.iter_mut().enumerate() {
                let i = row_start + local_i;
                let s = row_ptr[i].as_usize();
                let e = row_ptr[i + 1].as_usize();
                buf.clear();
                for &j in &col_idx[s..e] {
                    let idx = j as usize;
                    let v = src[idx].to_f64();
                    if is_valid_src(src_mask, idx, v) {
                        buf.push(v);
                    }
                }
                *out_cell = T::from_f64(eval_quantile_unweighted(buf, q));
            }
        }
    }
}

#[inline]
fn eval_median_i64(buf: &mut [i64], disambiguate_max: bool) -> f64 {
    let n = buf.len();
    if n == 0 {
        f64::NAN
    } else if n == 1 {
        buf[0] as f64
    } else {
        let target_pos = if n % 2 == 1 || disambiguate_max {
            n / 2
        } else {
            n / 2 - 1
        };
        if n <= ORDER_SORT_CUTOFF {
            buf.sort_unstable();
            buf[target_pos] as f64
        } else {
            let (_, &mut med, _) = buf.select_nth_unstable(target_pos);
            med as f64
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_median_integral_range<T: FullposFloat, R: RowPtrIndex>(
    row_ptr: &[R],
    col_idx: &[u32],
    src: &[T],
    src_mask: Option<&[bool]>,
    dst: &mut [T],
    row_start: usize,
    disambiguate_max: bool,
    all_valid: bool,
    buf: &mut Vec<i64>,
) {
    if all_valid {
        for (local_i, out_cell) in dst.iter_mut().enumerate() {
            let i = row_start + local_i;
            let s = row_ptr[i].as_usize();
            let e = row_ptr[i + 1].as_usize();
            buf.clear();
            for &j in &col_idx[s..e] {
                buf.push(src[j as usize].to_f64().round() as i64);
            }
            *out_cell = T::from_f64(eval_median_i64(buf, disambiguate_max));
        }
    } else {
        for (local_i, out_cell) in dst.iter_mut().enumerate() {
            let i = row_start + local_i;
            let s = row_ptr[i].as_usize();
            let e = row_ptr[i + 1].as_usize();
            buf.clear();
            for &j in &col_idx[s..e] {
                let idx = j as usize;
                let v = src[idx].to_f64();
                if is_valid_src(src_mask, idx, v) {
                    buf.push(v.round() as i64);
                }
            }
            *out_cell = T::from_f64(eval_median_i64(buf, disambiguate_max));
        }
    }
}

#[inline]
fn eval_mode_f64(buf: &mut [f64], disambiguate_max: bool) -> f64 {
    if buf.is_empty() {
        f64::NAN
    } else if buf.len() == 1 {
        buf[0]
    } else {
        buf.sort_unstable_by(f64::total_cmp);
        pick_mode_from_sorted(buf, disambiguate_max)
    }
}

#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn eval_mode_masked_range<T: FullposFloat, R: RowPtrIndex>(
    row_ptr: &[R],
    col_idx: &[u32],
    src: &[T],
    mask: &[bool],
    dst: &mut [T],
    row_start: usize,
    disambiguate_max: bool,
    buf: &mut Vec<f64>,
) {
    for (local_i, out_cell) in dst.iter_mut().enumerate() {
        let i = row_start + local_i;
        let s = row_ptr[i].as_usize();
        let e = row_ptr[i + 1].as_usize();
        buf.clear();
        for &j in &col_idx[s..e] {
            let idx = j as usize;
            let v = src[idx].to_f64();
            if mask[idx] && v.is_finite() {
                buf.push(v + 0.0);
            }
        }
        *out_cell = T::from_f64(eval_mode_f64(buf, disambiguate_max));
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_mode_range<T: FullposFloat, R: RowPtrIndex>(
    row_ptr: &[R],
    col_idx: &[u32],
    src: &[T],
    src_mask: Option<&[bool]>,
    dst: &mut [T],
    row_start: usize,
    disambiguate_max: bool,
    all_valid: bool,
    buf: &mut Vec<f64>,
) {
    if all_valid {
        for (local_i, out_cell) in dst.iter_mut().enumerate() {
            let i = row_start + local_i;
            let s = row_ptr[i].as_usize();
            let e = row_ptr[i + 1].as_usize();
            buf.clear();
            for &j in &col_idx[s..e] {
                buf.push(src[j as usize].to_f64() + 0.0);
            }
            *out_cell = T::from_f64(eval_mode_f64(buf, disambiguate_max));
        }
    } else if let Some(mask) = src_mask {
        eval_mode_masked_range(
            row_ptr,
            col_idx,
            src,
            mask,
            dst,
            row_start,
            disambiguate_max,
            buf,
        );
    } else {
        for (local_i, out_cell) in dst.iter_mut().enumerate() {
            let i = row_start + local_i;
            let s = row_ptr[i].as_usize();
            let e = row_ptr[i + 1].as_usize();
            buf.clear();
            for &j in &col_idx[s..e] {
                let v = src[j as usize].to_f64();
                if v.is_finite() {
                    buf.push(v + 0.0);
                }
            }
            *out_cell = T::from_f64(eval_mode_f64(buf, disambiguate_max));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_mode_integral_range<T: FullposFloat, R: RowPtrIndex>(
    row_ptr: &[R],
    col_idx: &[u32],
    src: &[T],
    src_mask: Option<&[bool]>,
    dst: &mut [T],
    row_start: usize,
    disambiguate_max: bool,
    all_valid: bool,
    buf: &mut Vec<i64>,
) {
    if all_valid {
        for (local_i, out_cell) in dst.iter_mut().enumerate() {
            let i = row_start + local_i;
            let s = row_ptr[i].as_usize();
            let e = row_ptr[i + 1].as_usize();
            buf.clear();
            for &j in &col_idx[s..e] {
                buf.push(src[j as usize].to_f64().round() as i64);
            }
            let val = if buf.is_empty() {
                f64::NAN
            } else if buf.len() == 1 {
                buf[0] as f64
            } else {
                buf.sort_unstable();
                pick_mode_from_sorted(buf, disambiguate_max) as f64
            };
            *out_cell = T::from_f64(val);
        }
    } else {
        for (local_i, out_cell) in dst.iter_mut().enumerate() {
            let i = row_start + local_i;
            let s = row_ptr[i].as_usize();
            let e = row_ptr[i + 1].as_usize();
            buf.clear();
            for &j in &col_idx[s..e] {
                let idx = j as usize;
                let v = src[idx].to_f64();
                if is_valid_src(src_mask, idx, v) {
                    buf.push(v.round() as i64);
                }
            }
            let val = if buf.is_empty() {
                f64::NAN
            } else if buf.len() == 1 {
                buf[0] as f64
            } else {
                buf.sort_unstable();
                pick_mode_from_sorted(buf, disambiguate_max) as f64
            };
            *out_cell = T::from_f64(val);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_mode_boolean_range<T: FullposFloat, R: RowPtrIndex>(
    row_ptr: &[R],
    col_idx: &[u32],
    src: &[T],
    src_mask: Option<&[bool]>,
    dst: &mut [T],
    row_start: usize,
    disambiguate_max: bool,
    all_valid: bool,
) {
    if all_valid {
        for (local_i, out_cell) in dst.iter_mut().enumerate() {
            let i = row_start + local_i;
            let s = row_ptr[i].as_usize();
            let e = row_ptr[i + 1].as_usize();
            let any = s < e;
            let mut majority = 0_i64;
            for &j in &col_idx[s..e] {
                if src[j as usize].to_f64() >= 0.5 {
                    majority += 1;
                } else {
                    majority -= 1;
                }
            }
            let val = if !any {
                f64::NAN
            } else if majority > 0 || (majority == 0 && disambiguate_max) {
                1.0
            } else {
                0.0
            };
            *out_cell = T::from_f64(val);
        }
    } else {
        for (local_i, out_cell) in dst.iter_mut().enumerate() {
            let i = row_start + local_i;
            let s = row_ptr[i].as_usize();
            let e = row_ptr[i + 1].as_usize();
            let mut majority = 0_i64;
            let mut any = false;
            for &j in &col_idx[s..e] {
                let idx = j as usize;
                let v = src[idx].to_f64();
                if is_valid_src(src_mask, idx, v) {
                    any = true;
                    if v >= 0.5 {
                        majority += 1;
                    } else {
                        majority -= 1;
                    }
                }
            }
            let val = if !any {
                f64::NAN
            } else if majority > 0 || (majority == 0 && disambiguate_max) {
                1.0
            } else {
                0.0
            };
            *out_cell = T::from_f64(val);
        }
    }
}

#[inline(always)]
fn pick_mode_from_sorted<T: Copy + PartialEq>(sorted: &[T], disambiguate_max: bool) -> T {
    let mut best_val = sorted[0];
    let mut best_cnt = 1_usize;
    let mut cur_val = sorted[0];
    let mut cur_cnt = 1_usize;
    for &v in &sorted[1..] {
        if v == cur_val {
            cur_cnt += 1;
        } else {
            if cur_cnt > best_cnt || (cur_cnt == best_cnt && disambiguate_max) {
                best_cnt = cur_cnt;
                best_val = cur_val;
            }
            cur_val = v;
            cur_cnt = 1;
        }
    }
    if cur_cnt > best_cnt || (cur_cnt == best_cnt && disambiguate_max) {
        best_val = cur_val;
    }
    best_val
}

#[inline]
pub(crate) fn eval_quantile_unweighted(buf: &mut [f64], q: f64) -> f64 {
    let n = buf.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return buf[0];
    }
    if q == 0.0 {
        return buf.iter().copied().fold(f64::INFINITY, f64::min);
    }
    if q == 1.0 {
        return buf.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    }
    let h = q * ((n - 1) as f64);
    let lo = (h.floor() as usize).min(n - 1);
    let hi = (h.ceil() as usize).min(n - 1);
    let frac = h - (lo as f64);

    if n <= ORDER_SORT_CUTOFF {
        buf.sort_unstable_by(f64::total_cmp);
        if lo == hi {
            buf[lo]
        } else if frac == 0.5 {
            0.5 * (buf[lo] + buf[hi])
        } else {
            buf[lo] + frac * (buf[hi] - buf[lo])
        }
    } else {
        let (_, &mut v_lo, right) = buf.select_nth_unstable_by(lo, f64::total_cmp);
        if lo == hi {
            v_lo
        } else {
            let v_hi = right.iter().copied().fold(f64::INFINITY, f64::min);
            if frac == 0.5 {
                0.5 * (v_lo + v_hi)
            } else {
                v_lo + frac * (v_hi - v_lo)
            }
        }
    }
}

#[inline]
pub(crate) fn eval_quantile_weighted(vw_buf: &mut [(f64, f64)], q: f64) -> f64 {
    let n = vw_buf.len();
    if n == 0 {
        return f64::NAN;
    }
    if n == 1 {
        return vw_buf[0].0;
    }
    vw_buf.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

    let mut m = 1_usize;
    let mut total_w = vw_buf[0].1;
    for k in 1..n {
        let (v, w) = vw_buf[k];
        total_w += w;
        if v == vw_buf[m - 1].0 {
            vw_buf[m - 1].1 += w;
        } else {
            vw_buf[m] = (v, w);
            m += 1;
        }
    }
    if total_w <= 0.0 || !total_w.is_finite() {
        return f64::NAN;
    }
    if m == 1 {
        return vw_buf[0].0;
    }

    let c0 = (0.5 * vw_buf[0].1) / total_w;
    if q <= c0 {
        return vw_buf[0].0;
    }
    let mut acc_mid = 0.5 * vw_buf[0].1;
    for k in 1..m {
        let prev_c = acc_mid / total_w;
        acc_mid += 0.5 * (vw_buf[k - 1].1 + vw_buf[k].1);
        let curr_c = acc_mid / total_w;
        if q <= curr_c {
            let denom = curr_c - prev_c;
            let t = if denom > 0.0 {
                ((q - prev_c) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let v0 = vw_buf[k - 1].0;
            let v1 = vw_buf[k].0;
            return v0 + t * (v1 - v0);
        }
    }
    vw_buf[m - 1].0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_zero_weight_row_heaviest_and_missing_if_heaviest_all_stat_kinds() {
        let row_ptr = [0_u32, 2];
        let col_idx = [0_u32, 1];
        let weights = [0.0_f64, 0.0];
        let src = [42.0_f64, 99.0];

        let all_stats = [
            (StatKind::Mean, false),
            (StatKind::WeightedMean, false),
            (StatKind::Sum, false),
            (StatKind::Min, false),
            (StatKind::Max, false),
            (StatKind::Count, false),
            (StatKind::Variance, false),
            (StatKind::StdDev, false),
            (StatKind::Median, false),
            (StatKind::MedianIntegral, false),
            (StatKind::Mode, false),
            (StatKind::ModeIntegral, false),
            (StatKind::ModeBoolean, false),
            (StatKind::Quantile, false),
            (StatKind::Quantile, true),
        ];

        for (stat, weighted_quantile) in all_stats {
            let mut dst = [0.0_f64; 1];
            let mut scratch = StatScratch::for_stat(stat, weighted_quantile);
            eval_stats_range_with_mode(
                &row_ptr,
                &col_idx,
                &weights,
                false,
                &src,
                None,
                &mut dst,
                0,
                stat,
                0.5,
                true,
                weighted_quantile,
                MissingValueMode::Heaviest,
                false,
                &mut scratch,
            );
            if stat == StatKind::Count {
                assert_eq!(
                    dst[0], 0.0,
                    "Heaviest Count on all-zero weights must be 0.0"
                );
            } else {
                assert!(
                    dst[0].is_nan(),
                    "Heaviest {stat:?} (weighted_q={weighted_quantile}) on all-zero weights must be NaN, got {}",
                    dst[0]
                );
            }

            if stat != StatKind::Count {
                let mut dst_mih = [0.0_f64; 1];
                eval_stats_range_with_mode(
                    &row_ptr,
                    &col_idx,
                    &weights,
                    false,
                    &src,
                    None,
                    &mut dst_mih,
                    0,
                    stat,
                    0.5,
                    true,
                    weighted_quantile,
                    MissingValueMode::MissingIfHeaviest,
                    false,
                    &mut scratch,
                );
                assert!(
                    dst_mih[0].is_nan(),
                    "MissingIfHeaviest {stat:?} (weighted_q={weighted_quantile}) on all-zero weights must be NaN, got {}",
                    dst_mih[0]
                );
            }
        }
    }
}
