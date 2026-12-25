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
}
