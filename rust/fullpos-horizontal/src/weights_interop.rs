//! Fast pure-Rust 1-based COO <-> 0-based CSR sparse weight conversions for
//! ESMF (`row`, `col`, `S`) and SCRIP / CDO (`dst_address`, `src_address`,
//! `remap_matrix`) interoperability.
//!
//! Uses a two-pass counting sort with zero-copy slice borrows, zero `scipy`
//! dependency, `ZeroAllocFloat` precision dispatch, and in-place per-row column
//! sorting + duplicate `(row, col)` coalescing. All code is 100% safe Rust.

use core::fmt::Debug;

use fullpos_core::{FullposError, FullposFloat, Result};
use rayon::prelude::*;

use crate::plan::should_parallelize;
use crate::weights::CsrWeights;

/// Integer index types accepted for 1-based COO `(row, col)` weight tables.
pub trait OneBasedIndex: Copy + Send + Sync + Debug + 'static {
    /// Convert a 1-based index to a 0-based `usize`, returning `None` if `<= 0` or out of `usize`.
    fn to_zero_based(self) -> Option<usize>;

    /// Convert a 0-based `usize` to a 1-based index, returning `None` on overflow.
    fn from_zero_based(idx: usize) -> Option<Self>;
}

impl OneBasedIndex for i32 {
    #[inline]
    fn to_zero_based(self) -> Option<usize> {
        if self >= 1 {
            usize::try_from(self - 1).ok()
        } else {
            None
        }
    }

    #[inline]
    fn from_zero_based(idx: usize) -> Option<Self> {
        idx.checked_add(1).and_then(|v| Self::try_from(v).ok())
    }
}

impl OneBasedIndex for i64 {
    #[inline]
    fn to_zero_based(self) -> Option<usize> {
        if self >= 1 {
            usize::try_from(self - 1).ok()
        } else {
            None
        }
    }

    #[inline]
    fn from_zero_based(idx: usize) -> Option<Self> {
        idx.checked_add(1).and_then(|v| Self::try_from(v).ok())
    }
}

impl OneBasedIndex for u32 {
    #[inline]
    fn to_zero_based(self) -> Option<usize> {
        if self >= 1 {
            Some((self - 1) as usize)
        } else {
            None
        }
    }

    #[inline]
    fn from_zero_based(idx: usize) -> Option<Self> {
        idx.checked_add(1).and_then(|v| Self::try_from(v).ok())
    }
}

impl OneBasedIndex for u64 {
    #[inline]
    fn to_zero_based(self) -> Option<usize> {
        if self >= 1 {
            usize::try_from(self - 1).ok()
        } else {
            None
        }
    }

    #[inline]
    fn from_zero_based(idx: usize) -> Option<Self> {
        idx.checked_add(1).and_then(|v| Self::try_from(v).ok())
    }
}

#[inline]
fn analyze_and_count_coo_rows<R: OneBasedIndex, C: OneBasedIndex>(
    row_1based: &[R],
    col_1based: &[C],
    n_tgt: usize,
    n_src: usize,
) -> Result<(Vec<u64>, bool, bool)> {
    let nnz = row_1based.len();
    let mut row_ptr = vec![0_u64; n_tgt + 1];
    let mut rows_non_decreasing = true;
    let mut strictly_sorted = true;
    let mut prev_r0 = 0_usize;
    let mut prev_c0 = 0_usize;

    for idx in 0..nnz {
        let Some(r0) = row_1based[idx].to_zero_based() else {
            return Err(FullposError::InvalidArgument(format!(
                "1-based target row index {:?} at entry {idx} must be >= 1",
                row_1based[idx]
            )));
        };
        if r0 >= n_tgt {
            return Err(FullposError::InvalidArgument(format!(
                "1-based target row index {} at entry {idx} exceeds n_tgt={n_tgt}",
                r0 + 1
            )));
        }
        let Some(c0) = col_1based[idx].to_zero_based() else {
            return Err(FullposError::InvalidArgument(format!(
                "1-based source col index {:?} at entry {idx} must be >= 1",
                col_1based[idx]
            )));
        };
        if c0 >= n_src {
            return Err(FullposError::InvalidArgument(format!(
                "1-based source col index {} at entry {idx} exceeds n_src={n_src}",
                c0 + 1
            )));
        }
        if idx > 0 {
            if r0 < prev_r0 {
                rows_non_decreasing = false;
                strictly_sorted = false;
            } else if r0 == prev_r0 && c0 <= prev_c0 {
                strictly_sorted = false;
            }
        }
        prev_r0 = r0;
        prev_c0 = c0;
        row_ptr[r0 + 1] += 1;
    }
    for r in 0..n_tgt {
        row_ptr[r + 1] += row_ptr[r];
    }
    Ok((row_ptr, rows_non_decreasing, strictly_sorted))
}

#[inline]
fn build_linear_cols_and_weights<C: OneBasedIndex, W: FullposFloat>(
    col_1based: &[C],
    weights: &[W],
) -> (Vec<u32>, Vec<f64>) {
    if should_parallelize(col_1based.len()) {
        rayon::join(
            || {
                col_1based
                    .par_iter()
                    .map(|&c| c.to_zero_based().unwrap_or(0) as u32)
                    .collect()
            },
            || weights.par_iter().map(|&w| w.to_f64()).collect(),
        )
    } else {
        let col_idx = col_1based
            .iter()
            .map(|&c| c.to_zero_based().unwrap_or(0) as u32)
            .collect();
        let csr_weights = weights.iter().map(|&w| w.to_f64()).collect();
        (col_idx, csr_weights)
    }
}

#[inline]
fn scatter_coo_entries<R: OneBasedIndex, C: OneBasedIndex, W: FullposFloat>(
    row_1based: &[R],
    col_1based: &[C],
    weights: &[W],
    row_ptr: &mut [u64],
    col_idx: &mut [u32],
    csr_weights: &mut [f64],
) {
    let n_tgt = row_ptr.len() - 1;
    for idx in 0..row_1based.len() {
        let r0 = row_1based[idx].to_zero_based().unwrap_or(0);
        let c0 = col_1based[idx].to_zero_based().unwrap_or(0);
        let pos = row_ptr[r0] as usize;
        row_ptr[r0] += 1;
        col_idx[pos] = c0 as u32;
        csr_weights[pos] = weights[idx].to_f64();
    }
    row_ptr.copy_within(0..n_tgt, 1);
    row_ptr[0] = 0;
}

/// Sort columns within each CSR row in ascending order and coalesce duplicate `(row, col)` entries.
fn finalize_csr_rows(row_ptr: &mut [u64], col_idx: &mut Vec<u32>, csr_weights: &mut Vec<f64>) {
    let n_tgt = row_ptr.len() - 1;
    let mut write_pos = 0_usize;
    let mut scratch: Vec<(u32, f64)> = Vec::new();

    for r in 0..n_tgt {
        let start = row_ptr[r] as usize;
        let end = row_ptr[r + 1] as usize;
        row_ptr[r] = write_pos as u64;
        let len = end - start;
        if len == 0 {
            continue;
        }
        if len == 1 {
            if write_pos != start {
                col_idx[write_pos] = col_idx[start];
                csr_weights[write_pos] = csr_weights[start];
            }
            write_pos += 1;
            continue;
        }

        let mut strictly_sorted = true;
        for k in start..(end - 1) {
            if col_idx[k] >= col_idx[k + 1] {
                strictly_sorted = false;
                break;
            }
        }
        if strictly_sorted {
            if write_pos != start {
                col_idx.copy_within(start..end, write_pos);
                csr_weights.copy_within(start..end, write_pos);
            }
            write_pos += len;
            continue;
        }

        if len <= 32 {
            for i in (start + 1)..end {
                let key_c = col_idx[i];
                let key_w = csr_weights[i];
                let mut j = i;
                while j > start && col_idx[j - 1] > key_c {
                    col_idx[j] = col_idx[j - 1];
                    csr_weights[j] = csr_weights[j - 1];
                    j -= 1;
                }
                col_idx[j] = key_c;
                csr_weights[j] = key_w;
            }
        } else {
            scratch.clear();
            scratch.extend(
                col_idx[start..end]
                    .iter()
                    .copied()
                    .zip(csr_weights[start..end].iter().copied()),
            );
            scratch.sort_unstable_by_key(|&(c, _)| c);
            for (dst_idx, &(c, w)) in (start..end).zip(scratch.iter()) {
                col_idx[dst_idx] = c;
                csr_weights[dst_idx] = w;
            }
        }

        let mut cur_c = col_idx[start];
        let mut cur_w = csr_weights[start];
        for k in (start + 1)..end {
            let c = col_idx[k];
            let w = csr_weights[k];
            if c == cur_c {
                cur_w += w;
            } else {
                col_idx[write_pos] = cur_c;
                csr_weights[write_pos] = cur_w;
                write_pos += 1;
                cur_c = c;
                cur_w = w;
            }
        }
        col_idx[write_pos] = cur_c;
        csr_weights[write_pos] = cur_w;
        write_pos += 1;
    }

    row_ptr[n_tgt] = write_pos as u64;
    col_idx.truncate(write_pos);
    csr_weights.truncate(write_pos);
}

/// Canonicalize an existing 0-based CSR triplet `(row_ptr, col_idx, weights)`: sort the
/// columns of every row in ascending order and sum duplicate `(row, col)` entries.
///
/// Rows that are already strictly sorted are moved without re-sorting. Validates that
/// `row_ptr` starts at 0, is monotonically non-decreasing, ends at `nnz`, and that
/// `col_idx` and `weights` have equal length.
///
/// # Errors
///
/// Returns [`FullposError::InvalidArgument`] / dimension-mismatch errors when the CSR
/// structure is inconsistent.
pub fn canonicalize_csr_rows(
    mut row_ptr: Vec<u64>,
    mut col_idx: Vec<u32>,
    mut weights: Vec<f64>,
) -> Result<(Vec<u64>, Vec<u32>, Vec<f64>)> {
    if row_ptr.is_empty() {
        return Err(FullposError::InvalidArgument(
            "row_ptr must have length >= 1".to_string(),
        ));
    }
    if col_idx.len() != weights.len() {
        return Err(FullposError::dim_mismatch(
            format!("weights length {}", col_idx.len()),
            format!("{}", weights.len()),
        ));
    }
    if row_ptr[0] != 0 {
        return Err(FullposError::InvalidArgument(format!(
            "row_ptr[0] must be 0, got {}",
            row_ptr[0]
        )));
    }
    let nnz = col_idx.len();
    let last = row_ptr[row_ptr.len() - 1];
    if usize::try_from(last).ok() != Some(nnz) {
        return Err(FullposError::InvalidArgument(format!(
            "row_ptr[-1]={last} must equal nnz={nnz}"
        )));
    }
    if row_ptr.windows(2).any(|w| w[0] > w[1]) {
        return Err(FullposError::InvalidArgument(
            "row_ptr must be monotonically non-decreasing".to_string(),
        ));
    }
    finalize_csr_rows(&mut row_ptr, &mut col_idx, &mut weights);
    Ok((row_ptr, col_idx, weights))
}

/// Convert 1-based COO sparse weights `(row_1based, col_1based, weights)` of matrix
/// shape `(n_tgt, n_src)` into sorted, duplicate-coalesced 0-based [`CsrWeights`] via a
/// fast two-pass counting sort.
///
/// Validates `1 <= row <= n_tgt` and `1 <= col <= n_src`, sorts column indices in
/// ascending order within each row, sums duplicate `(row, col)` entries, and handles
/// `nnz == 0` cleanly.
pub fn coo_1based_to_csr<R: OneBasedIndex, C: OneBasedIndex, W: FullposFloat>(
    row_1based: &[R],
    col_1based: &[C],
    weights: &[W],
    n_tgt: usize,
    n_src: usize,
) -> Result<CsrWeights> {
    let nnz = row_1based.len();
    if col_1based.len() != nnz || weights.len() != nnz {
        return Err(FullposError::dim_mismatch(
            format!("equal-length COO arrays of length {nnz}"),
            format!("col={}, weights={}", col_1based.len(), weights.len()),
        ));
    }
    if nnz == 0 {
        return Ok(CsrWeights {
            n_tgt,
            n_src,
            row_ptr: vec![0_u64; n_tgt + 1],
            col_idx: Vec::new(),
            weights: Vec::new(),
        });
    }
    if n_tgt == 0 || n_src == 0 {
        return Err(FullposError::InvalidArgument(format!(
            "non-empty COO weights (nnz={nnz}) require positive grid sizes, got n_tgt={n_tgt}, n_src={n_src}"
        )));
    }
    if n_src - 1 > u32::MAX as usize {
        return Err(FullposError::InvalidArgument(format!(
            "n_src={n_src} exceeds CSR u32 column index limit"
        )));
    }

    let (mut row_ptr, rows_non_decreasing, strictly_sorted) =
        analyze_and_count_coo_rows(row_1based, col_1based, n_tgt, n_src)?;

    if strictly_sorted {
        let (col_idx, csr_weights) = build_linear_cols_and_weights(col_1based, weights);
        return Ok(CsrWeights {
            n_tgt,
            n_src,
            row_ptr,
            col_idx,
            weights: csr_weights,
        });
    }

    let (mut col_idx, mut csr_weights) = if rows_non_decreasing {
        build_linear_cols_and_weights(col_1based, weights)
    } else {
        let mut col_idx = vec![0_u32; nnz];
        let mut csr_weights = vec![0.0_f64; nnz];
        scatter_coo_entries(
            row_1based,
            col_1based,
            weights,
            &mut row_ptr,
            &mut col_idx,
            &mut csr_weights,
        );
        (col_idx, csr_weights)
    };
    finalize_csr_rows(&mut row_ptr, &mut col_idx, &mut csr_weights);

    Ok(CsrWeights {
        n_tgt,
        n_src,
        row_ptr,
        col_idx,
        weights: csr_weights,
    })
}

/// Convert 0-based CSR sparse indices `(row_ptr, col_idx)` with `n_src` source columns
/// into 1-based COO `(row_1based, col_1based)` arrays for ESMF / SCRIP NetCDF export.
pub fn csr_to_coo_1based<R: OneBasedIndex, C: OneBasedIndex>(
    row_ptr: &[u64],
    col_idx: &[u32],
    n_src: usize,
) -> Result<(Vec<R>, Vec<C>)> {
    if row_ptr.is_empty() {
        return Err(FullposError::InvalidArgument(
            "row_ptr must have length >= 1".to_string(),
        ));
    }
    if row_ptr[0] != 0 {
        return Err(FullposError::InvalidArgument(format!(
            "row_ptr[0] must be 0, got {}",
            row_ptr[0]
        )));
    }
    let n_tgt = row_ptr.len() - 1;
    let nnz_u64 = row_ptr[n_tgt];
    let nnz = usize::try_from(nnz_u64)
        .map_err(|_| FullposError::InvalidArgument("CSR nnz exceeds platform usize".to_string()))?;
    if col_idx.len() != nnz {
        return Err(FullposError::dim_mismatch(
            format!("col_idx length {nnz}"),
            format!("{}", col_idx.len()),
        ));
    }
    if nnz == 0 {
        // Still verify row_ptr monotonicity for zero-nnz matrices.
        for (r, w) in row_ptr.windows(2).enumerate() {
            if w[0] != 0 || w[1] != 0 {
                return Err(FullposError::InvalidArgument(format!(
                    "row_ptr[{r}..={}] must be 0 for nnz == 0",
                    r + 1
                )));
            }
        }
        return Ok((Vec::new(), Vec::new()));
    }

    if n_tgt > 0 && R::from_zero_based(n_tgt - 1).is_none() {
        return Err(FullposError::InvalidArgument(format!(
            "n_tgt={n_tgt} overflows 1-based target index type"
        )));
    }
    if n_src > 0 && C::from_zero_based(n_src - 1).is_none() {
        return Err(FullposError::InvalidArgument(format!(
            "n_src={n_src} overflows 1-based source index type"
        )));
    }

    let r_zero = R::from_zero_based(0).ok_or_else(|| {
        FullposError::InvalidArgument("target index type cannot represent 1".to_string())
    })?;
    let c_zero = C::from_zero_based(0).ok_or_else(|| {
        FullposError::InvalidArgument("source index type cannot represent 1".to_string())
    })?;

    let mut row_1based = vec![r_zero; nnz];
    let mut col_1based = vec![c_zero; nnz];

    for r in 0..n_tgt {
        let start = row_ptr[r] as usize;
        let end = row_ptr[r + 1] as usize;
        if start > end || end > nnz {
            return Err(FullposError::InvalidArgument(
                "row_ptr must be monotonically non-decreasing and bounded by nnz".to_string(),
            ));
        }
        if start < end {
            let r1 = R::from_zero_based(r).ok_or_else(|| {
                FullposError::InvalidArgument(format!(
                    "1-based target index {} overflows output index type",
                    r + 1
                ))
            })?;
            row_1based[start..end].fill(r1);
        }
    }

    if should_parallelize(nnz) {
        use std::sync::atomic::{AtomicBool, Ordering};
        let oob = AtomicBool::new(false);
        col_1based
            .par_iter_mut()
            .zip(col_idx.par_iter())
            .for_each(|(dst, &src_c)| {
                let c = src_c as usize;
                if c >= n_src {
                    oob.store(true, Ordering::Relaxed);
                } else if let Some(c1) = C::from_zero_based(c) {
                    *dst = c1;
                } else {
                    oob.store(true, Ordering::Relaxed);
                }
            });
        if oob.load(Ordering::Relaxed) {
            return Err(FullposError::InvalidArgument(format!(
                "CSR column index out of bounds for n_src={n_src}"
            )));
        }
    } else {
        for (dst, &src_c) in col_1based.iter_mut().zip(col_idx.iter()) {
            let c = src_c as usize;
            if c >= n_src {
                return Err(FullposError::InvalidArgument(format!(
                    "CSR column index {c} out of bounds for n_src={n_src}"
                )));
            }
            *dst = C::from_zero_based(c).ok_or_else(|| {
                FullposError::InvalidArgument(format!(
                    "1-based source index {} overflows output index type",
                    c + 1
                ))
            })?;
        }
    }

    Ok((row_1based, col_1based))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coo_to_csr_sorts_coalesces_duplicates_and_roundtrips() {
        // Unsorted rows and columns with duplicate (1, 3) and empty row 2 (index 1).
        let rows = vec![3_i32, 1, 3, 1, 1];
        let cols = vec![4_u32, 3, 1, 1, 3];
        let wgts = vec![0.5_f64, 0.25, 0.5, 0.4, 0.35];

        let csr = coo_1based_to_csr(&rows, &cols, &wgts, 3, 4).unwrap();
        assert_eq!(csr.n_tgt, 3);
        assert_eq!(csr.n_src, 4);
        assert_eq!(csr.row_ptr, vec![0, 2, 2, 4]);
        assert_eq!(csr.col_idx, vec![0, 2, 0, 3]);
        assert!((csr.weights[0] - 0.4).abs() < 1e-15);
        assert!((csr.weights[1] - 0.6).abs() < 1e-15);
        assert!((csr.weights[2] - 0.5).abs() < 1e-15);
        assert!((csr.weights[3] - 0.5).abs() < 1e-15);

        let (r_out, c_out) = csr_to_coo_1based::<i32, i32>(&csr.row_ptr, &csr.col_idx, 4).unwrap();
        assert_eq!(r_out, vec![1, 1, 3, 3]);
        assert_eq!(c_out, vec![1, 3, 1, 4]);
    }

    #[test]
    fn canonicalize_csr_rows_sorts_coalesces_and_validates() {
        let (rp, ci, w) = canonicalize_csr_rows(
            vec![0, 3, 3, 5],
            vec![2, 0, 2, 1, 1],
            vec![0.5, 1.0, 0.25, 2.0, 3.0],
        )
        .unwrap();
        assert_eq!(rp, vec![0, 2, 2, 3]);
        assert_eq!(ci, vec![0, 2, 1]);
        assert_eq!(w, vec![1.0, 0.75, 5.0]);

        assert!(canonicalize_csr_rows(vec![], vec![], vec![]).is_err());
        assert!(canonicalize_csr_rows(vec![1, 1], vec![], vec![]).is_err());
        assert!(canonicalize_csr_rows(vec![0, 2], vec![0], vec![1.0]).is_err());
        assert!(canonicalize_csr_rows(vec![0, 2, 1], vec![0], vec![1.0]).is_err());
        assert!(canonicalize_csr_rows(vec![0, 1], vec![0], vec![]).is_err());
    }

    #[test]
    fn coo_to_csr_empty_and_f32_and_bounds_errors() {
        let empty_r: [i64; 0] = [];
        let empty_c: [u64; 0] = [];
        let empty_w: [f32; 0] = [];
        let csr = coo_1based_to_csr(&empty_r, &empty_c, &empty_w, 5, 3).unwrap();
        assert_eq!(csr.row_ptr, vec![0; 6]);
        assert!(csr.col_idx.is_empty());
        assert!(csr.weights.is_empty());

        let (r_out, c_out) = csr_to_coo_1based::<i64, u32>(&csr.row_ptr, &csr.col_idx, 3).unwrap();
        assert!(r_out.is_empty());
        assert!(c_out.is_empty());

        // 0-based or out-of-range index must error.
        assert!(coo_1based_to_csr(&[0_i32], &[1_i32], &[1.0_f64], 2, 2).is_err());
        assert!(coo_1based_to_csr(&[1_i32], &[0_i32], &[1.0_f64], 2, 2).is_err());
        assert!(coo_1based_to_csr(&[3_i32], &[1_i32], &[1.0_f64], 2, 2).is_err());
        assert!(coo_1based_to_csr(&[1_i32], &[3_i32], &[1.0_f64], 2, 2).is_err());
    }

    #[test]
    fn coo_to_csr_large_row_uses_scratch_sort() {
        // Row with > 32 unsorted entries + duplicates exercises the scratch sort path.
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut wgts = Vec::new();
        for c in (1_i32..=40).rev() {
            rows.push(1_i32);
            cols.push(c);
            wgts.push(0.5_f32);
        }
        rows.push(1_i32);
        cols.push(17_i32);
        wgts.push(0.25_f32);

        let csr = coo_1based_to_csr(&rows, &cols, &wgts, 2, 40).unwrap();
        assert_eq!(csr.row_ptr, vec![0, 40, 40]);
        assert_eq!(csr.col_idx, (0_u32..40).collect::<Vec<_>>());
        assert!((csr.weights[16] - 0.75).abs() < 1e-7);
        assert!((csr.weights[0] - 0.5).abs() < 1e-7);
    }

    #[test]
    fn coo_to_csr_parallel_monotone_and_roundtrip() {
        let n_tgt = 10_000_usize;
        let n_src = 20_000_usize;
        let mut rows = Vec::with_capacity(n_tgt * 2);
        let mut cols = Vec::with_capacity(n_tgt * 2);
        let mut wgts = Vec::with_capacity(n_tgt * 2);
        for r in 1..=n_tgt {
            rows.push(r as i32);
            cols.push(((r * 2 - 1) % n_src + 1) as i32);
            wgts.push(0.25_f64);
            rows.push(r as i32);
            cols.push(((r * 2) % n_src + 1) as i32);
            wgts.push(0.75_f64);
        }
        // Row-sorted only when cols are ascending; ensure strictly sorted per row for fast path:
        for i in (0..rows.len()).step_by(2) {
            if cols[i] > cols[i + 1] {
                cols.swap(i, i + 1);
                wgts.swap(i, i + 1);
            }
        }
        let csr = coo_1based_to_csr(&rows, &cols, &wgts, n_tgt, n_src).unwrap();
        assert_eq!(csr.col_idx.len(), n_tgt * 2);
        let (r_out, c_out) =
            csr_to_coo_1based::<i32, i32>(&csr.row_ptr, &csr.col_idx, n_src).unwrap();
        assert_eq!(r_out, rows);
        assert_eq!(c_out, cols);
    }
}
