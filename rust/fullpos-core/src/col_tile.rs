//! Disjoint parallel mutable column-tile views over level-major `(nlev, ncol)` slices.

use core::marker::PhantomData;
use core::ops::Range;

use crate::{FullposError, FullposFloat, Result};

/// Exclusive mutable view of columns `[j0, j0 + width)` across all `nlev` levels
/// inside a row-major `(nlev, ncol)` backing slice.
///
/// Implements [`Send`] when `T: Send`, and intentionally omits `Sync` so each tile
/// has unique mutable access to its disjoint column range across parallel workers.
pub struct ColTileMut<'a, T> {
    ptr: *mut T,
    nlev: usize,
    ncol: usize,
    j0: usize,
    width: usize,
    _marker: PhantomData<&'a mut [T]>,
}

// SAFETY: `split_col_tiles` partitions `0..ncol` into strictly disjoint column intervals
// `[j0, j0 + width)` backed by a single mutable allocation, and `ColTileMut` is `!Sync`,
// so moving distinct `ColTileMut` values to worker threads cannot alias or data-race.
unsafe impl<T: Send> Send for ColTileMut<'_, T> {}

impl<'a, T> ColTileMut<'a, T> {
    /// Starting global column index `j0`.
    #[inline(always)]
    pub fn col_start(&self) -> usize {
        self.j0
    }

    /// Exclusive ending global column index `j0 + width`.
    #[inline(always)]
    pub fn col_end(&self) -> usize {
        self.j0 + self.width
    }

    /// Number of columns owned by this tile.
    #[inline(always)]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Number of vertical levels.
    #[inline(always)]
    pub fn nlev(&self) -> usize {
        self.nlev
    }

    /// Global column range `col_start()..col_end()`.
    #[inline(always)]
    pub fn col_range(&self) -> Range<usize> {
        self.j0..self.j0 + self.width
    }

    /// Immutable slice `&[T]` of length `width()` for level `k`.
    ///
    /// # Panics
    /// Panics if `k >= nlev()`.
    #[inline(always)]
    pub fn level(&self, k: usize) -> &[T] {
        assert!(
            k < self.nlev,
            "ColTileMut::level index {k} out of bounds for nlev={}",
            self.nlev
        );
        if self.width == 0 {
            return &[];
        }
        // SAFETY: `split_col_tiles` verified `nlev * ncol == buf.len()` and `j0 + width <= ncol`,
        // `k < nlev` was asserted, and `&self` prevents concurrent mutable aliasing within this tile.
        unsafe { core::slice::from_raw_parts(self.ptr.add(k * self.ncol + self.j0), self.width) }
    }

    /// Mutable slice `&mut [T]` of length `width()` for level `k`.
    ///
    /// # Panics
    /// Panics if `k >= nlev()`.
    #[inline(always)]
    pub fn level_mut(&mut self, k: usize) -> &mut [T] {
        assert!(
            k < self.nlev,
            "ColTileMut::level_mut index {k} out of bounds for nlev={}",
            self.nlev
        );
        if self.width == 0 {
            return &mut [];
        }
        // SAFETY: `split_col_tiles` verified `nlev * ncol == buf.len()` and `j0 + width <= ncol`,
        // `k < nlev` was asserted, and `&mut self` + disjoint tile partitioning guarantee exclusive access.
        unsafe {
            core::slice::from_raw_parts_mut(self.ptr.add(k * self.ncol + self.j0), self.width)
        }
    }

    /// Write `val` at level `k` and tile-local column `lj`.
    ///
    /// # Panics
    /// Panics if `k >= nlev()` or `lj >= width()`.
    #[inline(always)]
    pub fn set_local(&mut self, k: usize, lj: usize, val: T) {
        self.level_mut(k)[lj] = val;
    }

    /// Read element at level `k` and tile-local column `lj`.
    ///
    /// # Panics
    /// Panics if `k >= nlev()` or `lj >= width()`.
    #[inline(always)]
    pub fn get_local(&self, k: usize, lj: usize) -> T
    where
        T: Copy,
    {
        self.level(k)[lj]
    }

    /// Borrow a mutable reference at level `k` and tile-local column `lj`.
    ///
    /// # Panics
    /// Panics if `k >= nlev()` or `lj >= width()`.
    #[inline(always)]
    pub fn get_mut_local(&mut self, k: usize, lj: usize) -> &mut T {
        &mut self.level_mut(k)[lj]
    }

    /// Write all `nlev()` values of tile-local column `lj` from `src`.
    ///
    /// # Panics
    /// Panics if `lj >= width()` or `src.len() != nlev()`.
    #[inline(always)]
    pub fn write_col(&mut self, lj: usize, src: &[T])
    where
        T: Copy,
    {
        assert!(
            lj < self.width,
            "ColTileMut::write_col column {lj} out of bounds for width={}",
            self.width
        );
        assert!(
            src.len() == self.nlev,
            "ColTileMut::write_col src len {} != nlev {}",
            src.len(),
            self.nlev
        );
        for (k, &val) in src.iter().enumerate() {
            self.level_mut(k)[lj] = val;
        }
    }

    /// Convert and write all `nlev()` `f64` values of tile-local column `lj` from `src`.
    ///
    /// # Panics
    /// Panics if `lj >= width()` or `src.len() != nlev()`.
    #[inline(always)]
    pub fn write_col_f64(&mut self, lj: usize, src: &[f64])
    where
        T: FullposFloat,
    {
        assert!(
            lj < self.width,
            "ColTileMut::write_col_f64 column {lj} out of bounds for width={}",
            self.width
        );
        assert!(
            src.len() == self.nlev,
            "ColTileMut::write_col_f64 src len {} != nlev {}",
            src.len(),
            self.nlev
        );
        for (k, &val) in src.iter().enumerate() {
            self.level_mut(k)[lj] = T::from_f64(val);
        }
    }

    /// Fill all `nlev()` levels of tile-local column `lj` with `val`.
    ///
    /// # Panics
    /// Panics if `lj >= width()`.
    #[inline(always)]
    pub fn fill_col(&mut self, lj: usize, val: T)
    where
        T: Copy,
    {
        assert!(
            lj < self.width,
            "ColTileMut::fill_col column {lj} out of bounds for width={}",
            self.width
        );
        for k in 0..self.nlev {
            self.level_mut(k)[lj] = val;
        }
    }

    /// Scatter a column-major `(sub_width, nlev)` slice into tile-local columns
    /// `local_col_off..local_col_off + sub_width`, writing level by level via
    /// contiguous horizontal slices.
    ///
    /// Element `(lj, k)` is read from `src[lj * nlev + k]`.
    ///
    /// # Panics
    /// Panics if `local_col_off + sub_width > self.width()` or
    /// `src.len() < sub_width * self.nlev()`.
    #[inline]
    pub fn scatter_tile(&mut self, local_col_off: usize, sub_width: usize, src: &[T])
    where
        T: Copy,
    {
        assert!(
            local_col_off <= self.width && sub_width <= self.width - local_col_off,
            "ColTileMut::scatter_tile range {local_col_off}..+{sub_width} out of bounds for width={}",
            self.width
        );
        let nlev = self.nlev;
        let needed = sub_width.saturating_mul(nlev);
        assert!(
            sub_width == 0 || needed / sub_width == nlev,
            "ColTileMut::scatter_tile size overflow for sub_width={sub_width}, nlev={nlev}"
        );
        assert!(
            src.len() >= needed,
            "ColTileMut::scatter_tile src len {} < sub_width * nlev ({needed})",
            src.len()
        );
        if sub_width == 0 || nlev == 0 {
            return;
        }
        let src_used = &src[..needed];
        for k in 0..nlev {
            let row = &mut self.level_mut(k)[local_col_off..local_col_off + sub_width];
            for (dst, col_chunk) in row.iter_mut().zip(src_used.chunks_exact(nlev)) {
                *dst = col_chunk[k];
            }
        }
    }

    /// Convert and scatter a column-major `(sub_width, nlev)` `f64` slice into
    /// tile-local columns `local_col_off..local_col_off + sub_width`, writing
    /// level by level via contiguous horizontal slices.
    ///
    /// Element `(lj, k)` is read from `src[lj * nlev + k]`.
    ///
    /// # Panics
    /// Panics if `local_col_off + sub_width > self.width()` or
    /// `src.len() < sub_width * self.nlev()`.
    #[inline]
    pub fn scatter_tile_f64(&mut self, local_col_off: usize, sub_width: usize, src: &[f64])
    where
        T: FullposFloat,
    {
        assert!(
            local_col_off <= self.width && sub_width <= self.width - local_col_off,
            "ColTileMut::scatter_tile_f64 range {local_col_off}..+{sub_width} out of bounds for width={}",
            self.width
        );
        let nlev = self.nlev;
        let needed = sub_width.saturating_mul(nlev);
        assert!(
            sub_width == 0 || needed / sub_width == nlev,
            "ColTileMut::scatter_tile_f64 size overflow for sub_width={sub_width}, nlev={nlev}"
        );
        assert!(
            src.len() >= needed,
            "ColTileMut::scatter_tile_f64 src len {} < sub_width * nlev ({needed})",
            src.len()
        );
        if sub_width == 0 || nlev == 0 {
            return;
        }
        let src_used = &src[..needed];
        for k in 0..nlev {
            let row = &mut self.level_mut(k)[local_col_off..local_col_off + sub_width];
            for (dst, col_chunk) in row.iter_mut().zip(src_used.chunks_exact(nlev)) {
                *dst = T::from_f64(col_chunk[k]);
            }
        }
    }
}

/// Gather a level-major `(n_rows, ncol)` slice over columns `col_off..col_off + width`
/// into a column-major `(width, n_rows)` buffer, reading level by level via contiguous
/// horizontal slices.
///
/// Element `(k, col_off + lj)` is written to `dst[lj * n_rows + k]`.
///
/// # Panics
/// Panics if `col_off + width > ncol`, `src.len() < n_rows * ncol`, or
/// `dst.len() < width * n_rows`.
#[inline]
pub fn gather_level_major_tile<T: Copy>(
    src: &[T],
    n_rows: usize,
    ncol: usize,
    col_off: usize,
    width: usize,
    dst: &mut [T],
) {
    assert!(
        col_off <= ncol && width <= ncol - col_off,
        "gather_level_major_tile range {col_off}..+{width} out of bounds for ncol={ncol}"
    );
    let src_needed = n_rows.saturating_mul(ncol);
    assert!(
        n_rows == 0 || src_needed / n_rows == ncol,
        "gather_level_major_tile src size overflow for n_rows={n_rows}, ncol={ncol}"
    );
    assert!(
        src.len() >= src_needed,
        "gather_level_major_tile src len {} < n_rows * ncol ({src_needed})",
        src.len()
    );
    let dst_needed = width.saturating_mul(n_rows);
    assert!(
        width == 0 || dst_needed / width == n_rows,
        "gather_level_major_tile dst size overflow for width={width}, n_rows={n_rows}"
    );
    assert!(
        dst.len() >= dst_needed,
        "gather_level_major_tile dst len {} < width * n_rows ({dst_needed})",
        dst.len()
    );
    if width == 0 || n_rows == 0 {
        return;
    }
    let dst_used = &mut dst[..dst_needed];
    for k in 0..n_rows {
        let row_start = k * ncol + col_off;
        let row = &src[row_start..row_start + width];
        for (&val, col_chunk) in row.iter().zip(dst_used.chunks_exact_mut(n_rows)) {
            col_chunk[k] = val;
        }
    }
}

/// Gather and convert a level-major `(n_rows, ncol)` [`FullposFloat`] slice over columns
/// `col_off..col_off + width` into a column-major `(width, n_rows)` `f64` buffer, reading
/// level by level via contiguous horizontal slices.
///
/// Element `(k, col_off + lj)` is written to `dst[lj * n_rows + k]`.
///
/// # Panics
/// Panics if `col_off + width > ncol`, `src.len() < n_rows * ncol`, or
/// `dst.len() < width * n_rows`.
#[inline]
pub fn gather_level_major_tile_f64<T: FullposFloat>(
    src: &[T],
    n_rows: usize,
    ncol: usize,
    col_off: usize,
    width: usize,
    dst: &mut [f64],
) {
    assert!(
        col_off <= ncol && width <= ncol - col_off,
        "gather_level_major_tile_f64 range {col_off}..+{width} out of bounds for ncol={ncol}"
    );
    let src_needed = n_rows.saturating_mul(ncol);
    assert!(
        n_rows == 0 || src_needed / n_rows == ncol,
        "gather_level_major_tile_f64 src size overflow for n_rows={n_rows}, ncol={ncol}"
    );
    assert!(
        src.len() >= src_needed,
        "gather_level_major_tile_f64 src len {} < n_rows * ncol ({src_needed})",
        src.len()
    );
    let dst_needed = width.saturating_mul(n_rows);
    assert!(
        width == 0 || dst_needed / width == n_rows,
        "gather_level_major_tile_f64 dst size overflow for width={width}, n_rows={n_rows}"
    );
    assert!(
        dst.len() >= dst_needed,
        "gather_level_major_tile_f64 dst len {} < width * n_rows ({dst_needed})",
        dst.len()
    );
    if width == 0 || n_rows == 0 {
        return;
    }
    let dst_used = &mut dst[..dst_needed];
    for k in 0..n_rows {
        let row_start = k * ncol + col_off;
        let row = &src[row_start..row_start + width];
        for (&val, col_chunk) in row.iter().zip(dst_used.chunks_exact_mut(n_rows)) {
            col_chunk[k] = val.to_f64();
        }
    }
}

fn validate_tile_params(buf_len: usize, nlev: usize, ncol: usize, tile_cols: usize) -> Result<()> {
    if tile_cols == 0 {
        return Err(FullposError::InvalidArgument(
            "tile_cols must be > 0".to_string(),
        ));
    }
    let expected = nlev.checked_mul(ncol).ok_or_else(|| {
        FullposError::InvalidArgument(format!("nlev ({nlev}) * ncol ({ncol}) overflows usize"))
    })?;
    if buf_len != expected {
        return Err(FullposError::DimensionMismatch {
            expected: format!("{expected} ({nlev} x {ncol})"),
            actual: buf_len.to_string(),
        });
    }
    Ok(())
}

/// Split a mutable level-major `(nlev, ncol)` slice into disjoint [`ColTileMut`] tiles
/// of width up to `tile_cols`.
pub fn split_col_tiles<'a, T>(
    buf: &'a mut [T],
    nlev: usize,
    ncol: usize,
    tile_cols: usize,
) -> Result<Vec<ColTileMut<'a, T>>> {
    validate_tile_params(buf.len(), nlev, ncol, tile_cols)?;
    if ncol == 0 {
        return Ok(Vec::new());
    }
    let ptr = buf.as_mut_ptr();
    let ntiles = ncol.div_ceil(tile_cols);
    let mut out = Vec::with_capacity(ntiles);
    let mut j0 = 0usize;
    while j0 < ncol {
        let width = (ncol - j0).min(tile_cols);
        out.push(ColTileMut {
            ptr,
            nlev,
            ncol,
            j0,
            width,
            _marker: PhantomData,
        });
        j0 += width;
    }
    Ok(out)
}

/// Split an optional mutable level-major `(nlev, ncol)` slice into aligned optional tiles
/// matching [`split_col_tiles`].
pub fn split_opt_col_tiles<'a, T>(
    buf: Option<&'a mut [T]>,
    nlev: usize,
    ncol: usize,
    tile_cols: usize,
) -> Result<Vec<Option<ColTileMut<'a, T>>>> {
    if tile_cols == 0 {
        return Err(FullposError::InvalidArgument(
            "tile_cols must be > 0".to_string(),
        ));
    }
    match buf {
        Some(slice) => Ok(split_col_tiles(slice, nlev, ncol, tile_cols)?
            .into_iter()
            .map(Some)
            .collect()),
        None => {
            let ntiles = if ncol == 0 {
                0
            } else {
                ncol.div_ceil(tile_cols)
            };
            Ok((0..ntiles).map(|_| None).collect())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rayon::prelude::*;

    #[test]
    fn split_and_parallel_writes_cover_all_elements() {
        let nlev = 4;
        let ncol = 11;
        let mut buf = vec![0.0_f64; nlev * ncol];
        let tiles = split_col_tiles(&mut buf, nlev, ncol, 4).unwrap();
        assert_eq!(tiles.len(), 3);
        assert_eq!(tiles[0].col_range(), 0..4);
        assert_eq!(tiles[1].col_range(), 4..8);
        assert_eq!(tiles[2].col_range(), 8..11);

        tiles.into_par_iter().for_each(|mut tile| {
            let j0 = tile.col_start();
            for lj in 0..tile.width() {
                let col_vals: Vec<f64> = (0..nlev)
                    .map(|k| (k as f64) * 100.0 + ((j0 + lj) as f64))
                    .collect();
                tile.write_col_f64(lj, &col_vals);
            }
        });

        for k in 0..nlev {
            for j in 0..ncol {
                assert_eq!(buf[k * ncol + j], (k as f64) * 100.0 + (j as f64));
            }
        }
    }

    #[test]
    fn empty_opt_and_error_cases() {
        let mut empty: Vec<f32> = Vec::new();
        assert!(split_col_tiles(&mut empty, 3, 0, 4).unwrap().is_empty());
        assert_eq!(split_col_tiles(&mut empty, 0, 5, 2).unwrap().len(), 3);
        assert!(split_col_tiles(&mut empty, 3, 1, 0).is_err());

        let mut short = vec![0.0_f32; 5];
        assert!(split_col_tiles(&mut short, 2, 3, 2).is_err());

        let opt_none: Vec<Option<ColTileMut<'_, f64>>> =
            split_opt_col_tiles(None, 3, 7, 3).unwrap();
        assert_eq!(opt_none.len(), 3);
        assert!(opt_none.iter().all(Option::is_none));
    }

    #[test]
    fn level_mut_fill_and_local_accessors() {
        let mut buf = vec![0_i32; 6];
        let mut tiles = split_col_tiles(&mut buf, 2, 3, 2).unwrap();
        tiles[0].set_local(0, 1, 7);
        assert_eq!(tiles[0].get_local(0, 1), 7);
        *tiles[0].get_mut_local(1, 0) = 9;
        tiles[1].fill_col(0, 42);
        assert_eq!(buf, vec![0, 7, 42, 9, 0, 42]);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn level_mut_panics_on_oob_k() {
        let mut buf = vec![0.0_f64; 4];
        let mut tiles = split_col_tiles(&mut buf, 2, 2, 2).unwrap();
        let _ = tiles[0].level_mut(2);
    }

    #[test]
    fn gather_and_scatter_f64_f32_and_integers_roundtrip() {
        let nlev = 5;
        let ncol = 17;
        // f64 roundtrip across sub-tiled Rayon tiles
        let src_f64: Vec<f64> = (0..nlev * ncol)
            .map(|idx| {
                let k = idx / ncol;
                let j = idx % ncol;
                (k as f64) * 100.0 + (j as f64) * 0.25
            })
            .collect();
        let mut dst_f64 = vec![0.0_f64; nlev * ncol];
        let tiles = split_col_tiles(&mut dst_f64, nlev, ncol, 8).unwrap();
        tiles.into_par_iter().for_each(|mut tile| {
            let j0 = tile.col_start();
            let width = tile.width();
            let micro_cap = width.min(3);
            let mut scratch = vec![0.0_f64; micro_cap * nlev];
            let mut sub_off = 0;
            while sub_off < width {
                let sub_w = (width - sub_off).min(micro_cap);
                gather_level_major_tile_f64(
                    &src_f64,
                    nlev,
                    ncol,
                    j0 + sub_off,
                    sub_w,
                    &mut scratch,
                );
                tile.scatter_tile_f64(sub_off, sub_w, &scratch);
                sub_off += sub_w;
            }
        });
        assert_eq!(dst_f64, src_f64);

        // f32 roundtrip via f64 scratch
        let src_f32: Vec<f32> = src_f64.iter().map(|&x| x as f32).collect();
        let mut dst_f32 = vec![0.0_f32; nlev * ncol];
        let tiles = split_col_tiles(&mut dst_f32, nlev, ncol, 6).unwrap();
        for mut tile in tiles {
            let j0 = tile.col_start();
            let width = tile.width();
            let micro_cap = width.min(4);
            let mut scratch = vec![0.0_f64; micro_cap * nlev];
            let mut sub_off = 0;
            while sub_off < width {
                let sub_w = (width - sub_off).min(micro_cap);
                gather_level_major_tile_f64(
                    &src_f32,
                    nlev,
                    ncol,
                    j0 + sub_off,
                    sub_w,
                    &mut scratch,
                );
                tile.scatter_tile_f64(sub_off, sub_w, &scratch);
                sub_off += sub_w;
            }
        }
        assert_eq!(dst_f32, src_f32);

        // i32 and u8 Copy integer roundtrip
        let src_i32: Vec<i32> = (0..nlev * ncol).map(|i| (i as i32) - 20).collect();
        let mut dst_i32 = vec![0_i32; nlev * ncol];
        let tiles = split_col_tiles(&mut dst_i32, nlev, ncol, 7).unwrap();
        for mut tile in tiles {
            let j0 = tile.col_start();
            let width = tile.width();
            let micro_cap = width.min(3);
            let mut scratch = vec![0_i32; micro_cap * nlev];
            let mut sub_off = 0;
            while sub_off < width {
                let sub_w = (width - sub_off).min(micro_cap);
                gather_level_major_tile(&src_i32, nlev, ncol, j0 + sub_off, sub_w, &mut scratch);
                tile.scatter_tile(sub_off, sub_w, &scratch);
                sub_off += sub_w;
            }
        }
        assert_eq!(dst_i32, src_i32);

        let src_u8: Vec<u8> = (0..nlev * ncol).map(|i| (i % 3) as u8).collect();
        let mut dst_u8 = vec![0_u8; nlev * ncol];
        let mut tiles = split_col_tiles(&mut dst_u8, nlev, ncol, 17).unwrap();
        let mut scratch_u8 = vec![0_u8; 5 * nlev];
        let mut sub_off = 0;
        while sub_off < ncol {
            let sub_w = (ncol - sub_off).min(5);
            gather_level_major_tile(&src_u8, nlev, ncol, sub_off, sub_w, &mut scratch_u8);
            tiles[0].scatter_tile(sub_off, sub_w, &scratch_u8);
            sub_off += sub_w;
        }
        assert_eq!(dst_u8, src_u8);
    }

    #[test]
    fn gather_and_scatter_handle_zero_dims() {
        let src: Vec<f64> = Vec::new();
        let mut dst: Vec<f64> = Vec::new();
        gather_level_major_tile_f64(&src, 0, 5, 0, 3, &mut dst);
        gather_level_major_tile(&src, 4, 0, 0, 0, &mut dst);

        let mut out = vec![1.0_f64; 6];
        let mut tiles = split_col_tiles(&mut out, 2, 3, 2).unwrap();
        tiles[0].scatter_tile_f64(0, 0, &[]);
        tiles[0].scatter_tile(2, 0, &[]);
        assert_eq!(out, vec![1.0; 6]);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn scatter_tile_f64_panics_on_oob_sub_range() {
        let mut out = vec![0.0_f64; 6];
        let mut tiles = split_col_tiles(&mut out, 2, 3, 2).unwrap();
        tiles[0].scatter_tile_f64(1, 2, &[0.0; 4]);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn gather_level_major_tile_f64_panics_on_oob_col_range() {
        let src = vec![0.0_f64; 6];
        let mut dst = vec![0.0_f64; 4];
        gather_level_major_tile_f64(&src, 2, 3, 2, 2, &mut dst);
    }
}
