//! Shared array layout, masking, and cache-blocked contiguous transpose helpers.

use rayon::prelude::*;

use crate::precision::FullposFloat;

const MASK_PAR_THRESHOLD: usize = 16_384;
const TRANSPOSE_BLOCK_2D: usize = 32;
const TRANSPOSE_BLOCK_3D: usize = 16;

/// Apply an optional validity mask (`true` = valid, `false` = invalid/NaN) across `nfields`
/// fields of length `nsrc`, returning `None` when no mask is supplied or all entries are valid.
pub fn apply_optional_mask_to_nan<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    nsrc: usize,
    mask: Option<&[bool]>,
) -> Option<Vec<T>> {
    let m = mask?;
    let all_valid =
        if m.len() >= MASK_PAR_THRESHOLD && crate::streaming::should_parallelize(m.len()) {
            m.par_iter().all(|&ok| ok)
        } else {
            m.iter().all(|&ok| ok)
        };
    if all_valid {
        return None;
    }
    let nan = T::from_f64(f64::NAN);
    if values.len() >= MASK_PAR_THRESHOLD
        && nsrc > 0
        && crate::streaming::should_parallelize(values.len())
    {
        let mut masked = vec![T::ZERO; values.len()];
        if m.len() == values.len() {
            masked
                .par_chunks_mut(MASK_PAR_THRESHOLD)
                .zip(values.par_chunks(MASK_PAR_THRESHOLD))
                .zip(m.par_chunks(MASK_PAR_THRESHOLD))
                .for_each(|((dst_c, src_c), m_c)| {
                    for ((dst, &v), &ok) in dst_c.iter_mut().zip(src_c.iter()).zip(m_c.iter()) {
                        *dst = if ok { v } else { nan };
                    }
                });
        } else {
            masked
                .par_chunks_exact_mut(nsrc)
                .zip(values.par_chunks_exact(nsrc))
                .for_each(|(dst_row, src_row)| {
                    for ((dst, &v), &ok) in dst_row.iter_mut().zip(src_row.iter()).zip(m.iter()) {
                        *dst = if ok { v } else { nan };
                    }
                });
        }
        return Some(masked);
    }
    let mut masked = Vec::with_capacity(values.len());
    if m.len() == nsrc {
        for f in 0..nfields {
            let row = &values[f * nsrc..(f + 1) * nsrc];
            for (&v, &ok) in row.iter().zip(m.iter()) {
                masked.push(if ok { v } else { nan });
            }
        }
    } else {
        for (&v, &ok) in values.iter().zip(m.iter()) {
            masked.push(if ok { v } else { nan });
        }
    }
    Some(masked)
}

/// Cache-blocked transpose from contiguous row-major `(rows, cols)` to Fortran column-major
/// `(rows, cols)` layout (`dst[c * rows + r] = src[r * cols + c]`).
pub fn transpose_2d_row_to_col<T: Copy>(src: &[T], rows: usize, cols: usize) -> Vec<T> {
    let expected = rows.checked_mul(cols).expect("2D transpose size overflow");
    assert_eq!(
        src.len(),
        expected,
        "2D transpose expected {expected} elements, got {}",
        src.len()
    );
    if expected == 0 {
        return Vec::new();
    }
    let mut dst = Vec::with_capacity(expected);
    dst.resize(expected, src[0]);
    for r0 in (0..rows).step_by(TRANSPOSE_BLOCK_2D) {
        let r1 = (r0 + TRANSPOSE_BLOCK_2D).min(rows);
        for c0 in (0..cols).step_by(TRANSPOSE_BLOCK_2D) {
            let c1 = (c0 + TRANSPOSE_BLOCK_2D).min(cols);
            for r in r0..r1 {
                let row = &src[r * cols..r * cols + cols];
                for c in c0..c1 {
                    dst[c * rows + r] = row[c];
                }
            }
        }
    }
    dst
}

/// Cache-blocked transpose from contiguous row-major `(d0, d1, d2)` to Fortran column-major
/// `(d0, d1, d2)` layout (`dst[(k * d1 + j) * d0 + i] = src[(i * d1 + j) * d2 + k]`).
pub fn transpose_3d_row_to_col<T: Copy>(src: &[T], d0: usize, d1: usize, d2: usize) -> Vec<T> {
    let expected = d0
        .checked_mul(d1)
        .and_then(|v| v.checked_mul(d2))
        .expect("3D transpose size overflow");
    assert_eq!(
        src.len(),
        expected,
        "3D transpose expected {expected} elements, got {}",
        src.len()
    );
    if expected == 0 {
        return Vec::new();
    }
    let mut dst = Vec::with_capacity(expected);
    dst.resize(expected, src[0]);
    let stride_src_i = d1 * d2;
    let stride_dst_k = d0 * d1;
    for j in 0..d1 {
        let src_j_off = j * d2;
        let dst_j_off = j * d0;
        for i0 in (0..d0).step_by(TRANSPOSE_BLOCK_3D) {
            let i1 = (i0 + TRANSPOSE_BLOCK_3D).min(d0);
            for k0 in (0..d2).step_by(TRANSPOSE_BLOCK_3D) {
                let k1 = (k0 + TRANSPOSE_BLOCK_3D).min(d2);
                for i in i0..i1 {
                    let src_row = &src[i * stride_src_i + src_j_off..];
                    for k in k0..k1 {
                        dst[k * stride_dst_k + dst_j_off + i] = src_row[k];
                    }
                }
            }
        }
    }
    dst
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn optional_mask_none_and_masked_paths() {
        let vals = vec![1.0_f64, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert!(apply_optional_mask_to_nan(&vals, 2, 3, None).is_none());
        let all_ok = vec![true; 3];
        assert!(apply_optional_mask_to_nan(&vals, 2, 3, Some(&all_ok)).is_none());

        let m1d = vec![true, false, true];
        let out_1d = apply_optional_mask_to_nan(&vals, 2, 3, Some(&m1d)).unwrap();
        assert_eq!(out_1d[0], 1.0);
        assert!(out_1d[1].is_nan());
        assert_eq!(out_1d[2], 3.0);
        assert_eq!(out_1d[3], 4.0);
        assert!(out_1d[4].is_nan());
        assert_eq!(out_1d[5], 6.0);

        let mut m2d = vec![true; 6];
        m2d[4] = false;
        let out_2d = apply_optional_mask_to_nan(&vals, 2, 3, Some(&m2d)).unwrap();
        assert_eq!(out_2d[1], 2.0);
        assert!(out_2d[4].is_nan());

        // Exercise parallel branch (>= MASK_PAR_THRESHOLD)
        let nsrc = 20_000_usize;
        let big_vals: Vec<f32> = (0..2 * nsrc).map(|i| i as f32).collect();
        let mut big_mask = vec![true; nsrc];
        big_mask[17_777] = false;
        let out_big = apply_optional_mask_to_nan(&big_vals, 2, nsrc, Some(&big_mask)).unwrap();
        assert!(out_big[17_777].is_nan());
        assert!(out_big[nsrc + 17_777].is_nan());
        assert_eq!(out_big[17_776], 17_776.0);
    }

    #[test]
    fn transpose_2d_and_3d_exact_parity() {
        assert!(transpose_2d_row_to_col::<f64>(&[], 0, 5).is_empty());
        let rows = 37_usize;
        let cols = 53_usize;
        let src2: Vec<u32> = (0..(rows * cols) as u32).collect();
        let dst2 = transpose_2d_row_to_col(&src2, rows, cols);
        for c in 0..cols {
            for r in 0..rows {
                assert_eq!(dst2[c * rows + r], src2[r * cols + c]);
            }
        }

        assert!(transpose_3d_row_to_col::<f32>(&[], 2, 0, 3).is_empty());
        let (d0, d1, d2) = (5_usize, 7_usize, 19_usize);
        let src3: Vec<u32> = (0..(d0 * d1 * d2) as u32).collect();
        let dst3 = transpose_3d_row_to_col(&src3, d0, d1, d2);
        for k in 0..d2 {
            for j in 0..d1 {
                for i in 0..d0 {
                    assert_eq!(dst3[(k * d1 + j) * d0 + i], src3[(i * d1 + j) * d2 + k]);
                }
            }
        }
    }
}
