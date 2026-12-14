//! ECMWF regular and reduced Gaussian grid descriptors and validation helpers.

use core::ops::Range;

use crate::error::{FullposError, Result};

/// Compute ECMWF octahedral reduced Gaussian row lengths (`pl` / `NLOEN`) for `nlat` rings.
///
/// For `nlat = 2 * N`, northern hemisphere rows `j = 0..N` have
/// `nloen[j] = 4 * (j + 1) + 16` (`20, 24, 28, ..., 4*N + 16`), mirrored
/// symmetrically across the equator for the southern hemisphere.
pub fn octahedral_pl(nlat: usize) -> Result<Vec<usize>> {
    if nlat == 0 || nlat % 2 != 0 {
        return Err(FullposError::InvalidGrid(format!(
            "octahedral Gaussian nlat must be a positive even integer, got {nlat}"
        )));
    }
    let half = nlat / 2;
    let mut pl = Vec::with_capacity(nlat);
    for j in 0..half {
        let len = (j + 1)
            .checked_mul(4)
            .and_then(|v| v.checked_add(16))
            .ok_or_else(|| {
                FullposError::InvalidGrid(format!("nlat {nlat} overflows row length"))
            })?;
        pl.push(len);
    }
    for j in (0..half).rev() {
        pl.push(pl[j]);
    }
    Ok(pl)
}

/// Compute regular Gaussian row lengths (`nloen`) with `nlat` rings and `nlon` points per ring.
pub fn regular_pl(nlat: usize, nlon: usize) -> Result<Vec<usize>> {
    if nlat == 0 || nlat % 2 != 0 {
        return Err(FullposError::InvalidGrid(format!(
            "regular Gaussian nlat must be a positive even integer, got {nlat}"
        )));
    }
    if nlon == 0 {
        return Err(FullposError::InvalidGrid(
            "regular Gaussian nlon must be positive".to_string(),
        ));
    }
    Ok(vec![nlon; nlat])
}

/// Return the number of real spectral values (`NSPEC2 = (T + 1) * (T + 2)`) for triangular
/// truncation `T`, matching ECMWF `ecTrans` / GRIB spherical harmonic packing.
#[inline]
pub fn nspec2_for_truncation(trunc: usize) -> Result<usize> {
    trunc
        .checked_add(1)
        .and_then(|t1| trunc.checked_add(2).and_then(|t2| t1.checked_mul(t2)))
        .ok_or_else(|| {
            FullposError::InvalidArgument(format!("spectral truncation T{trunc} overflows usize"))
        })
}

/// Validated descriptor for an ECMWF global Gaussian grid (regular or reduced).
///
/// Stores north-to-south latitude ring counts (`nloen` / GRIB2 `pl`) and
/// precomputed cumulative flat offsets (`row_offsets`) so packed reduced
/// fields (`O*` / classic `N*`) and rectangular regular fields (`F*`) share a
/// single zero-allocation row-slicing representation.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct GaussianGridSpec {
    /// Total number of Gaussian latitude rings (`NDGLG = 2 * N`).
    pub nlat: usize,
    /// Number of longitude points on each latitude ring (`NLOEN`, north to south).
    pub nloen: Vec<usize>,
    /// Starting flat index of each latitude ring in a packed global grid buffer (`len == nlat`).
    pub row_offsets: Vec<usize>,
    /// Total number of global grid points (`NGPTOTG = sum(nloen)`).
    pub npoints: usize,
    /// `true` when every latitude ring has the same longitude count.
    pub is_regular: bool,
    /// `true` when longitude counts vary with latitude (`!is_regular`).
    pub is_reduced: bool,
}

impl GaussianGridSpec {
    /// Construct and validate a [`GaussianGridSpec`] from per-latitude longitude counts (`nloen` / `pl`).
    pub fn from_nloen(nloen: Vec<usize>) -> Result<Self> {
        let nlat = nloen.len();
        if nlat == 0 || nlat % 2 != 0 {
            return Err(FullposError::InvalidGrid(format!(
                "nloen must have a positive even number of latitude rings, got {nlat}"
            )));
        }
        let mut row_offsets = Vec::with_capacity(nlat);
        let mut offset: usize = 0;
        let first = nloen[0];
        let mut is_regular = true;

        for (j, &count) in nloen.iter().enumerate() {
            if count == 0 {
                return Err(FullposError::InvalidGrid(format!(
                    "nloen[{j}] must be positive, got 0"
                )));
            }
            if count != first {
                is_regular = false;
            }
            row_offsets.push(offset);
            offset = offset.checked_add(count).ok_or_else(|| {
                FullposError::InvalidGrid("total grid point count overflows usize".to_string())
            })?;
        }

        Ok(Self {
            nlat,
            nloen,
            row_offsets,
            npoints: offset,
            is_regular,
            is_reduced: !is_regular,
        })
    }

    /// Construct from signed `i32` row lengths (such as NumPy `int32` `pl`/`nloen` arrays).
    pub fn from_nloen_i32(nloen: &[i32]) -> Result<Self> {
        let mut out = Vec::with_capacity(nloen.len());
        for (j, &v) in nloen.iter().enumerate() {
            if v <= 0 {
                return Err(FullposError::InvalidGrid(format!(
                    "nloen[{j}] must be positive, got {v}"
                )));
            }
            out.push(v as usize);
        }
        Self::from_nloen(out)
    }

    /// Construct an ECMWF octahedral reduced Gaussian grid `O<nlat/2>`.
    pub fn octahedral(nlat: usize) -> Result<Self> {
        Self::from_nloen(octahedral_pl(nlat)?)
    }

    /// Construct a regular Gaussian grid with `nlat` rings and `nlon` points per ring.
    pub fn regular(nlat: usize, nlon: usize) -> Result<Self> {
        Self::from_nloen(regular_pl(nlat, nlon)?)
    }

    /// Number of latitude rings in one hemisphere (`NDGLG / 2`).
    #[inline]
    pub fn n_hemisphere(&self) -> usize {
        self.nlat / 2
    }

    /// Maximum longitude count across all latitude rings (`NDLON`).
    #[inline]
    pub fn max_nloen(&self) -> usize {
        self.nloen.iter().copied().max().unwrap_or(0)
    }

    /// Return `true` if `nloen` is symmetric between northern and southern hemispheres.
    #[inline]
    pub fn is_symmetric_ns(&self) -> bool {
        let half = self.nlat / 2;
        (0..half).all(|j| self.nloen[j] == self.nloen[self.nlat - 1 - j])
    }

    /// Flat index range `[start..end)` for latitude ring `lat_idx`.
    #[inline]
    pub fn row_range(&self, lat_idx: usize) -> Option<Range<usize>> {
        let start = *self.row_offsets.get(lat_idx)?;
        let len = *self.nloen.get(lat_idx)?;
        Some(start..start + len)
    }

    /// Validate that a flat horizontal field buffer matches `self.npoints`.
    pub fn validate_field_len(&self, len: usize) -> Result<()> {
        if len != self.npoints {
            return Err(FullposError::dim_mismatch(
                format!("{} grid points", self.npoints),
                format!("{len} grid points"),
            ));
        }
        Ok(())
    }

    /// Validate that `nloen` is north-south symmetric, as required by hemispheric `ecTrans` transforms.
    pub fn validate_symmetric_ns(&self) -> Result<()> {
        if !self.is_symmetric_ns() {
            return Err(FullposError::InvalidGrid(
                "Gaussian grid nloen must be symmetric between northern and southern hemispheres"
                    .to_string(),
            ));
        }
        Ok(())
    }

    /// Validate that a spectral truncation `trunc` is compatible with this Gaussian grid.
    ///
    /// Enforces north-south symmetry via [`Self::validate_symmetric_ns`] (required by
    /// hemispheric even/odd Legendre splitting), pole-to-equator non-decreasing ring widths
    /// (required so per-wavenumber active latitude ranges remain contiguous equatorial
    /// suffixes and FFT Nyquist bounds hold), and `trunc <= max_nloen` so FFT transforms
    /// along the equatorial ring remain alias-free.
    pub fn validate_spectral_truncation(&self, trunc: usize) -> Result<()> {
        self.validate_symmetric_ns()?;
        let half = self.n_hemisphere();
        if !self.nloen[..half].windows(2).all(|w| w[0] <= w[1]) {
            return Err(FullposError::InvalidGrid(
                "Gaussian grid nloen must be non-decreasing from pole to equator".to_string(),
            ));
        }
        let _ = nspec2_for_truncation(trunc)?;
        let max_nlon = self.max_nloen();
        if trunc > max_nlon {
            return Err(FullposError::InvalidArgument(format!(
                "spectral truncation T{trunc} exceeds maximum longitude count {max_nlon}"
            )));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_spectral_truncation_rejects_non_monotonic_symmetric_pl() {
        let non_mono_lin = GaussianGridSpec::from_nloen(vec![20, 12, 12, 20]).unwrap();
        assert!(matches!(
            non_mono_lin.validate_spectral_truncation(7),
            Err(FullposError::InvalidGrid(_))
        ));

        let non_mono_cub = GaussianGridSpec::from_nloen(vec![32, 6, 6, 6, 6, 6, 6, 32]).unwrap();
        assert!(matches!(
            non_mono_cub.validate_spectral_truncation(4),
            Err(FullposError::InvalidGrid(_))
        ));

        let mono = GaussianGridSpec::from_nloen(vec![12, 20, 20, 12]).unwrap();
        assert!(mono.validate_spectral_truncation(7).is_ok());
    }
}
