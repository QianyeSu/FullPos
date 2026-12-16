//! ECMWF `ecTrans` / ALADIN / HARMONIE-AROME biperiodic Limited-Area Model (LAM)
//! 2D spectral transform engine (`EDIR_TRANS`, `EINV_TRANS`, `ESPNSDE`, `EUVTVD`, `EVDTUV`).
//!
//! Reference upstream routines (`ecmwf-ifs/ectrans`):
//! - `src/etrans/cpu/internal/esetup_geom_mod.F90` (elliptic truncation `(m/M)^2 + (n/N)^2 <= 1`)
//! - `src/etrans/cpu/internal/edir_trans_ctl_mod.F90` (`lam_fit`)
//! - `src/etrans/cpu/internal/einv_trans_ctl_mod.F90` (`lam_synthesis`)
//! - `src/etrans/cpu/internal/espnsde_mod.F90` (`lam_derivatives`)
//! - `src/etrans/cpu/internal/euvtvd_mod.F90` (`lam_uv_to_vordiv`)
//! - `src/etrans/cpu/internal/evdtuv_mod.F90` (`lam_vordiv_to_uv`)
//!
//! Conventions & guarantees:
//! - Forward transform (`EDIR_TRANS`): `\hat{f}(m,n) = (1/(nx*ny)) \sum_{j,i} f(j,i) exp(-i(2\pi m i/nx + 2\pi n j/ny))`.
//! - Inverse transform (`EINV_TRANS`): `f(j,i) = \sum_{m,n} \hat{f}(m,n) exp(+i(2\pi m i/nx + 2\pi n j/ny))`.
//! - Compact non-redundant elliptic spectrum: stores only independent half-plane modes
//!   (`n >= 0` on self-conjugate columns `m == 0` and even-`nx` Nyquist `m == nx/2`;
//!   all active `n in [0..=n_pos, -n_neg..=-1]` for interior `m`), guaranteeing strictly
//!   real-valued synthesis and exact Parseval energy conservation.
//! - Zero per-level heap allocations on batched 3D fields via per-worker `LamFieldScratch`
//!   reusing a compact `(nmsmax + 1, ny)` column-major FFT workspace.

use core::f64::consts::PI;
use core::fmt;
use std::sync::{Arc, OnceLock};

use fullpos_core::{FullposError, FullposFloat, Result, PAR_WORK_THRESHOLD};
use num_complex::Complex64;
use rayon::prelude::*;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use rustfft::{Fft, FftPlanner};

use crate::engine::{impl_plan_cache_common, should_parallelize};

const TWO_PI: f64 = 2.0 * PI;

/// Default maximum number of cached [`LamSpectralPlan`] instances retained in the LRU cache.
pub const DEFAULT_MAX_CACHED_LAM_PLANS: usize = 4;

/// Check exact elliptic truncation `(m / nmsmax)^2 + (n / nsmax)^2 <= 1` in integer arithmetic
/// (`u128`), handling edge cases `nmsmax == 0` or `nsmax == 0` without floating-point ambiguity.
#[inline]
pub fn lam_mode_in_ellipse(m: usize, n: isize, nmsmax: usize, nsmax: usize) -> bool {
    let na = n.unsigned_abs();
    if m > nmsmax || na > nsmax {
        return false;
    }
    if nmsmax == 0 && nsmax == 0 {
        return m == 0 && na == 0;
    }
    if nmsmax == 0 {
        return m == 0 && na <= nsmax;
    }
    if nsmax == 0 {
        return na == 0 && m <= nmsmax;
    }
    let lhs_x = (m as u128) * (nsmax as u128);
    let lhs_y = (na as u128) * (nmsmax as u128);
    let rhs = (nmsmax as u128) * (nsmax as u128);
    lhs_x * lhs_x + lhs_y * lhs_y <= rhs * rhs
}

/// Exact integer maximum `|n| <= nsmax` satisfying [`lam_mode_in_ellipse`] for zonal mode `m`.
#[inline]
fn max_n_for_m(m: usize, nmsmax: usize, nsmax: usize) -> usize {
    if m > nmsmax {
        return 0;
    }
    if nmsmax == 0 || m == 0 {
        return nsmax;
    }
    if nsmax == 0 {
        return 0;
    }
    let ratio = (m as f64) / (nmsmax as f64);
    let mut n = ((nsmax as f64) * (1.0_f64 - ratio * ratio).max(0.0_f64).sqrt()).floor() as usize;
    if n > nsmax {
        n = nsmax;
    }
    while n < nsmax && lam_mode_in_ellipse(m, (n + 1) as isize, nmsmax, nsmax) {
        n += 1;
    }
    while n > 0 && !lam_mode_in_ellipse(m, n as isize, nmsmax, nsmax) {
        n -= 1;
    }
    n
}

/// Precomputed geometry, angular wavenumbers, elliptic truncation mask, and indexing tables
/// for a biperiodic 2D LAM domain `(ny, nx)` with grid spacing `(dx, dy)` and elliptic
/// truncation `(nmsmax, nsmax)`.
///
/// Stores only the non-redundant half-plane modes inside `(m / nmsmax)^2 + (n / nsmax)^2 <= 1`
/// (`nspec2 = 2 * n_modes` real `(re, im)` entries), ensuring real-valued synthesis and
/// exact Parseval energy conservation.
#[derive(Debug, Clone)]
pub struct LamSpectralGeometry {
    /// Number of zonal (`x`) grid points (`>= 1`).
    pub nx: usize,
    /// Number of meridional (`y`) grid points (`>= 1`).
    pub ny: usize,
    /// Zonal grid spacing `[m]` (`> 0`).
    pub dx: f64,
    /// Meridional grid spacing `[m]` (`> 0`).
    pub dy: f64,
    /// Zonal elliptic spectral truncation `M` (`<= nx / 2`).
    pub nmsmax: usize,
    /// Meridional elliptic spectral truncation `N` (`<= ny / 2`).
    pub nsmax: usize,
    /// Fundamental zonal angular wavenumber `2π / (nx * dx)` `[rad m^-1]` (`EXWN`).
    pub exwn: f64,
    /// Fundamental meridional angular wavenumber `2π / (ny * dy)` `[rad m^-1]` (`EYWN`).
    pub eywn: f64,
    /// Number of independent complex elliptic modes stored per field.
    pub n_modes: usize,
    /// Number of real elements `(re, im)` stored per field (`2 * n_modes`).
    pub nspec2: usize,
    /// Maximum `|n|` inside the ellipse for each zonal wavenumber `m = 0..=nmsmax`.
    pub max_n_by_m: Vec<usize>,
    /// Starting mode index in `0..n_modes` for each zonal wavenumber `m = 0..=nmsmax`.
    pub m_offsets: Vec<usize>,
    /// Number of stored complex modes for each zonal wavenumber `m = 0..=nmsmax`.
    pub m_counts: Vec<usize>,
    /// Zonal wavenumber `m` (`0..=nmsmax`) per stored mode (`len == n_modes`).
    pub mode_m: Vec<usize>,
    /// Signed meridional wavenumber `n` (`-nsmax..=nsmax`) per stored mode (`len == n_modes`).
    pub mode_n: Vec<isize>,
    /// Meridional FFT bin index (`0..ny`) corresponding to `mode_n` (`len == n_modes`).
    pub(crate) mode_y_bin: Vec<usize>,
    /// Effective zonal differentiation angular wavenumber `k_x` (`0.0` at even-`nx` Nyquist).
    pub mode_kx: Vec<f64>,
    /// Effective meridional differentiation angular wavenumber `k_y` (`0.0` at even-`ny` Nyquist).
    pub mode_ky: Vec<f64>,
    /// Parseval multiplicity weight (`1.0` for self-conjugate real corners, `2.0` otherwise).
    pub mode_weight: Vec<f64>,
    /// Whether mode `idx` is strictly real-valued (`im == 0` forced).
    pub(crate) mode_is_real: Vec<bool>,
}

impl LamSpectralGeometry {
    /// Validate domain dimensions (`nx, ny >= 1`), positive finite grid spacings `(dx, dy)`,
    /// and Nyquist-bounded elliptic truncations (`nmsmax <= nx / 2`, `nsmax <= ny / 2`),
    /// then build all mode lookup and Parseval weight tables.
    pub fn new(
        nx: usize,
        ny: usize,
        dx: f64,
        dy: f64,
        nmsmax: usize,
        nsmax: usize,
    ) -> Result<Self> {
        if nx == 0 || ny == 0 {
            return Err(FullposError::InvalidGrid(format!(
                "LAM grid dimensions must be positive, got nx={nx}, ny={ny}"
            )));
        }
        if !dx.is_finite() || dx <= 0.0_f64 || !dy.is_finite() || dy <= 0.0_f64 {
            return Err(FullposError::InvalidArgument(format!(
                "LAM grid spacing dx, dy must be finite and positive, got dx={dx}, dy={dy}"
            )));
        }
        if nmsmax > nx / 2 {
            return Err(FullposError::InvalidArgument(format!(
                "LAM zonal truncation nmsmax={nmsmax} exceeds Nyquist {} for nx={nx}",
                nx / 2
            )));
        }
        if nsmax > ny / 2 {
            return Err(FullposError::InvalidArgument(format!(
                "LAM meridional truncation nsmax={nsmax} exceeds Nyquist {} for ny={ny}",
                ny / 2
            )));
        }
        nx.checked_mul(ny).ok_or_else(|| {
            FullposError::InvalidGrid(format!("LAM grid size overflow for nx={nx}, ny={ny}"))
        })?;

        let exwn = TWO_PI / ((nx as f64) * dx);
        let eywn = TWO_PI / ((ny as f64) * dy);
        let nx_even = nx % 2 == 0;
        let ny_even = ny % 2 == 0;
        let ny_pos_lim = ny / 2;
        let ny_neg_lim = (ny - 1) / 2;

        let mut max_n_by_m = Vec::with_capacity(nmsmax + 1);
        let mut m_offsets = Vec::with_capacity(nmsmax + 1);
        let mut m_counts = Vec::with_capacity(nmsmax + 1);

        // Pre-count total modes to allocate flat mode arrays once with exact capacity.
        let mut total_modes = 0_usize;
        for m in 0..=nmsmax {
            let max_n = max_n_for_m(m, nmsmax, nsmax);
            max_n_by_m.push(max_n);
            let n_pos = max_n.min(ny_pos_lim);
            let self_conj_m = m == 0 || (nx_even && m * 2 == nx);
            let count = if self_conj_m {
                n_pos + 1
            } else {
                let n_neg = max_n.min(ny_neg_lim);
                n_pos + 1 + n_neg
            };
            m_offsets.push(total_modes);
            m_counts.push(count);
            total_modes = total_modes.checked_add(count).ok_or_else(|| {
                FullposError::InvalidArgument("LAM elliptic mode count overflow".to_string())
            })?;
        }

        let nspec2 = total_modes
            .checked_mul(2)
            .ok_or_else(|| FullposError::InvalidArgument("LAM nspec2 overflow".to_string()))?;

        let mut mode_m = Vec::with_capacity(total_modes);
        let mut mode_n = Vec::with_capacity(total_modes);
        let mut mode_y_bin = Vec::with_capacity(total_modes);
        let mut mode_kx = Vec::with_capacity(total_modes);
        let mut mode_ky = Vec::with_capacity(total_modes);
        let mut mode_weight = Vec::with_capacity(total_modes);
        let mut mode_is_real = Vec::with_capacity(total_modes);

        for (m, &max_n) in max_n_by_m.iter().enumerate() {
            let self_conj_m = m == 0 || (nx_even && m * 2 == nx);
            let kx = if nx_even && m * 2 == nx {
                0.0_f64
            } else {
                (m as f64) * exwn
            };
            let n_pos = max_n.min(ny_pos_lim);
            for n_u in 0..=n_pos {
                let is_nyq_y = ny_even && n_u * 2 == ny;
                let ky = if is_nyq_y {
                    0.0_f64
                } else {
                    (n_u as f64) * eywn
                };
                let is_real = self_conj_m && (n_u == 0 || is_nyq_y);
                mode_m.push(m);
                mode_n.push(n_u as isize);
                mode_y_bin.push(n_u);
                mode_kx.push(kx);
                mode_ky.push(ky);
                mode_weight.push(if is_real { 1.0_f64 } else { 2.0_f64 });
                mode_is_real.push(is_real);
            }
            if !self_conj_m {
                let n_neg = max_n.min(ny_neg_lim);
                // Store negative meridional wavenumbers in ascending FFT bin order:
                // y_bin = ny - n_neg .. ny - 1 corresponding to n = -n_neg .. -1.
                for y_bin in (ny - n_neg)..ny {
                    let n_signed = (y_bin as isize) - (ny as isize);
                    mode_m.push(m);
                    mode_n.push(n_signed);
                    mode_y_bin.push(y_bin);
                    mode_kx.push(kx);
                    mode_ky.push((n_signed as f64) * eywn);
                    mode_weight.push(2.0_f64);
                    mode_is_real.push(false);
                }
            }
        }
        debug_assert_eq!(mode_m.len(), total_modes);

        Ok(Self {
            nx,
            ny,
            dx,
            dy,
            nmsmax,
            nsmax,
            exwn,
            eywn,
            n_modes: total_modes,
            nspec2,
            max_n_by_m,
            m_offsets,
            m_counts,
            mode_m,
            mode_n,
            mode_y_bin,
            mode_kx,
            mode_ky,
            mode_weight,
            mode_is_real,
        })
    }

    /// Total grid points per 2D field (`nx * ny`).
    #[inline]
    pub const fn npoints(&self) -> usize {
        self.nx * self.ny
    }

    /// Return `true` when `(m, n)` satisfies this geometry's elliptic truncation mask.
    #[inline]
    pub fn is_in_ellipse(&self, m: usize, n: isize) -> bool {
        lam_mode_in_ellipse(m, n, self.nmsmax, self.nsmax)
    }

    /// Return `true` when zonal column `m` is self-conjugate (`m == 0` or even-`nx` Nyquist).
    #[inline]
    pub const fn is_self_conjugate_m(&self, m: usize) -> bool {
        m == 0 || (self.nx % 2 == 0 && m * 2 == self.nx)
    }

    /// Look up the packed mode index (`0..n_modes`) of `(m, n)` if stored directly in the
    /// non-redundant half-plane spectrum (returns `None` if outside the ellipse or a conjugate
    /// mirror of a self-conjugate column).
    pub fn mode_index(&self, m: usize, n: isize) -> Option<usize> {
        if m > self.nmsmax {
            return None;
        }
        let max_n = self.max_n_by_m[m];
        let n_pos = max_n.min(self.ny / 2);
        let base = self.m_offsets[m];
        if n >= 0 {
            let nu = n as usize;
            if nu <= n_pos {
                Some(base + nu)
            } else {
                None
            }
        } else if self.is_self_conjugate_m(m) {
            None
        } else {
            let na = n.unsigned_abs();
            let n_neg = max_n.min((self.ny - 1) / 2);
            if na <= n_neg {
                // Negative modes occupy indices `base + n_pos + 1 .. base + n_pos + 1 + n_neg`
                // in order `-n_neg, -(n_neg - 1), ..., -1`.
                Some(base + n_pos + 1 + (n_neg - na))
            } else {
                None
            }
        }
    }

    /// Normalized elliptic wavenumber `r = sqrt((m / M)^2 + (n / N)^2)` for stored mode `idx`.
    #[inline]
    pub fn normalized_radius(&self, idx: usize) -> f64 {
        let m = self.mode_m[idx];
        let na = self.mode_n[idx].unsigned_abs();
        let rx = if self.nmsmax > 0 {
            (m as f64) / (self.nmsmax as f64)
        } else {
            0.0_f64
        };
        let ry = if self.nsmax > 0 {
            (na as f64) / (self.nsmax as f64)
        } else {
            0.0_f64
        };
        (rx * rx + ry * ry).sqrt()
    }
}

/// Filter profile specification for biperiodic LAM spectral filtering.
#[derive(Debug, Clone)]
pub enum LamFilterKind {
    /// Pure elliptic truncation (`w = 1.0` inside `(m/M)^2 + (n/N)^2 <= 1`, `0.0` outside).
    EllipticTruncation,
    /// Gaussian damping `w(r) = exp(-((r / cutoff)^(2 * exponent)))` (`w(0) = 1.0`).
    Gaussian {
        /// Normalized elliptic cutoff radius (`> 0`, typically `0.5..=1.0`).
        cutoff: f64,
        /// Gaussian exponent (`> 0`, `1.0` for standard Gaussian `exp(-(r/c)^2)`).
        exponent: f64,
    },
    /// High-order exponential filter (`w(r) = 1.0` for `r <= cutoff`,
    /// `exp(-strength * ((r - cutoff) / (1 - cutoff))^order)` for `cutoff < r <= 1.0`).
    Exponential {
        /// Undamped normalized cutoff radius in `[0.0, 1.0)`.
        cutoff: f64,
        /// Filter order (`> 0`, e.g. `2.0`, `4.0`, `8.0`).
        order: f64,
        /// Attenuation strength at `r = 1.0` (`>= 0`, e.g. `36.0` for machine-epsilon boundary).
        strength: f64,
    },
    /// Explicit per-mode real weights of length `geom.n_modes`.
    Custom(Vec<f64>),
}

impl LamFilterKind {
    /// Evaluate real per-mode filter weights of length `geom.n_modes`.
    pub fn build_weights(&self, geom: &LamSpectralGeometry) -> Result<Vec<f64>> {
        match self {
            Self::EllipticTruncation => Ok(vec![1.0_f64; geom.n_modes]),
            Self::Gaussian { cutoff, exponent } => {
                if !cutoff.is_finite() || *cutoff <= 0.0_f64 {
                    return Err(FullposError::InvalidArgument(format!(
                        "LAM Gaussian filter cutoff must be finite and > 0, got {cutoff}"
                    )));
                }
                if !exponent.is_finite() || *exponent <= 0.0_f64 {
                    return Err(FullposError::InvalidArgument(format!(
                        "LAM Gaussian filter exponent must be finite and > 0, got {exponent}"
                    )));
                }
                let p = 2.0_f64 * *exponent;
                let inv_c = 1.0_f64 / *cutoff;
                let mut w = Vec::with_capacity(geom.n_modes);
                for idx in 0..geom.n_modes {
                    let r = geom.normalized_radius(idx);
                    w.push(if r == 0.0_f64 {
                        1.0_f64
                    } else {
                        (-(r * inv_c).powf(p)).exp()
                    });
                }
                Ok(w)
            }
            Self::Exponential {
                cutoff,
                order,
                strength,
            } => {
                if !cutoff.is_finite() || *cutoff < 0.0_f64 || *cutoff >= 1.0_f64 {
                    return Err(FullposError::InvalidArgument(format!(
                        "LAM exponential filter cutoff must lie in [0, 1), got {cutoff}"
                    )));
                }
                if !order.is_finite() || *order <= 0.0_f64 {
                    return Err(FullposError::InvalidArgument(format!(
                        "LAM exponential filter order must be finite and > 0, got {order}"
                    )));
                }
                if !strength.is_finite() || *strength < 0.0_f64 {
                    return Err(FullposError::InvalidArgument(format!(
                        "LAM exponential filter strength must be finite and >= 0, got {strength}"
                    )));
                }
                let inv_span = 1.0_f64 / (1.0_f64 - *cutoff);
                let mut w = Vec::with_capacity(geom.n_modes);
                for idx in 0..geom.n_modes {
                    let r = geom.normalized_radius(idx);
                    if r <= *cutoff || r == 0.0_f64 {
                        w.push(1.0_f64);
                    } else {
                        let t = ((r - *cutoff) * inv_span).min(1.0_f64);
                        w.push((-(*strength) * t.powf(*order)).exp());
                    }
                }
                Ok(w)
            }
            Self::Custom(weights) => {
                if weights.len() != geom.n_modes {
                    return Err(FullposError::dim_mismatch(
                        format!("{} LAM mode weights", geom.n_modes),
                        format!("{} weights", weights.len()),
                    ));
                }
                if weights.iter().any(|v| !v.is_finite()) {
                    return Err(FullposError::InvalidArgument(
                        "LAM custom filter weights must be finite".to_string(),
                    ));
                }
                Ok(weights.clone())
            }
        }
    }
}

/// Output bundle of [`lam_spectral_norms`] per field.
#[derive(Debug, Clone)]
pub struct LamSpectralNorms {
    /// Number of spectral fields.
    pub nfields: usize,
    /// Exact Parseval L2 RMS norm `sqrt(total_energy)` per field (equals grid-space RMS).
    pub rms: Vec<f64>,
    /// Total Parseval mean-square energy `(1/(nx*ny)) sum f^2` per field.
    pub total_energy: Vec<f64>,
    /// Domain mean `Re(c_{0,0})` per field.
    pub mean: Vec<f64>,
    /// Maximum spectral mode amplitude `max_{m,n} |c_{m,n}|` per field.
    pub max_amp: Vec<f64>,
}

/// Output bundle of spectral vorticity & divergence plus domain-mean winds (`EUVTVD`).
#[derive(Debug, Clone)]
pub struct LamVorDivSpectral<T: FullposFloat> {
    /// Spectral relative vorticity `(nfields, nspec2)`.
    pub vorticity: Vec<T>,
    /// Spectral horizontal divergence `(nfields, nspec2)`.
    pub divergence: Vec<T>,
    /// Domain-mean zonal wind `Re(u_hat(0,0))` per field (`len == nfields`).
    pub mean_u: Vec<f64>,
    /// Domain-mean meridional wind `Re(v_hat(0,0))` per field (`len == nfields`).
    pub mean_v: Vec<f64>,
}

/// Reusable per-worker scratch workspace for 2D LAM FFTs.
///
/// Stores ONLY the active `(nmsmax + 1) * ny` column-major complex modes rather than full
/// `(ny, nx/2 + 1)`, reducing scratch RSS and guaranteeing stride-1 contiguous Y-FFTs with
/// zero per-level allocations across multi-level (e.g. 137L) batches.
#[derive(Default)]
struct LamFieldScratch {
    /// Column-major active X-modes `[m * ny + j]` (`len == (nmsmax + 1) * ny`).
    col_buf: Vec<Complex64>,
    /// Single-row real workspace (`len == nx`).
    ring_x: Vec<f64>,
    /// Single-row X-spectrum workspace (`len == nx / 2 + 1`).
    spec_x: Vec<Complex64>,
    /// Row staging tile (`row_tile * (nmsmax + 1)`) for cache-tiled X <-> Y transposes.
    tile_x: Vec<Vec<Complex64>>,
    /// Scratch shared across `realfft` (X) and `rustfft` (Y) calls.
    fft_scratch: Vec<Complex64>,
    /// Optional per-level temporary spectral slice (`len == nspec2`) for fused grid derivatives.
    spec_tmp: Vec<f64>,
}

impl LamFieldScratch {
    fn ensure_for(&mut self, plan: &LamSpectralPlan) {
        let g = &plan.geometry;
        let nm1 = g.nmsmax + 1;
        let col_len = nm1 * g.ny;
        if self.col_buf.len() < col_len {
            self.col_buf
                .resize(col_len, Complex64::new(0.0_f64, 0.0_f64));
        }
        if self.ring_x.len() < g.nx {
            self.ring_x.resize(g.nx, 0.0_f64);
        }
        let spec_x_len = g.nx / 2 + 1;
        if self.spec_x.len() < spec_x_len {
            self.spec_x
                .resize(spec_x_len, Complex64::new(0.0_f64, 0.0_f64));
        }
        let row_tile = fullpos_core::runtime_config::lam_row_tile();
        if self.tile_x.len() < row_tile {
            self.tile_x.resize_with(row_tile, Vec::new);
        }
        for row in &mut self.tile_x[..row_tile] {
            if row.len() < nm1 {
                row.resize(nm1, Complex64::new(0.0_f64, 0.0_f64));
            }
        }
        let scratch_len = plan.max_fft_scratch_len;
        if self.fft_scratch.len() < scratch_len {
            self.fft_scratch
                .resize(scratch_len, Complex64::new(0.0_f64, 0.0_f64));
        }
    }

    fn ensure_spec_tmp(&mut self, nspec2: usize) {
        if self.spec_tmp.len() < nspec2 {
            self.spec_tmp.resize(nspec2, 0.0_f64);
        }
    }
}

/// Cache key identifying a [`LamSpectralPlan`] by `(nx, ny, dx, dy, nmsmax, nsmax)`
/// with IEEE-754 canonicalized `-0.0 -> +0.0` grid spacings.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct LamSpectralPlanKey {
    pub nx: usize,
    pub ny: usize,
    pub dx_bits: u64,
    pub dy_bits: u64,
    pub nmsmax: usize,
    pub nsmax: usize,
}

impl LamSpectralPlanKey {
    /// Build a hashable cache key from LAM domain parameters, canonicalizing `-0.0` grid spacings to `+0.0`.
    #[inline]
    pub fn from_params(
        nx: usize,
        ny: usize,
        dx: f64,
        dy: f64,
        nmsmax: usize,
        nsmax: usize,
    ) -> Self {
        Self {
            nx,
            ny,
            dx_bits: if dx == 0.0 {
                0.0_f64.to_bits()
            } else {
                dx.to_bits()
            },
            dy_bits: if dy == 0.0 {
                0.0_f64.to_bits()
            } else {
                dy.to_bits()
            },
            nmsmax,
            nsmax,
        }
    }
}

/// Precomputed 2D biperiodic LAM spectral plan holding [`LamSpectralGeometry`] and cached
/// 1D `realfft` (X) + `rustfft` (Y) plans.
///
/// Reuses per-worker compact `(nmsmax + 1, ny)` column-major scratch across multi-field
/// batches to eliminate per-level heap allocations.
pub struct LamSpectralPlan {
    /// Elliptic geometry and mode tables.
    pub geometry: LamSpectralGeometry,
    r2c_x: Option<Arc<dyn RealToComplex<f64>>>,
    c2r_x: Option<Arc<dyn ComplexToReal<f64>>>,
    fft_y_fwd: Option<Arc<dyn Fft<f64>>>,
    fft_y_inv: Option<Arc<dyn Fft<f64>>>,
    max_fft_scratch_len: usize,
}

impl LamSpectralPlan {
    /// Estimate the heap and struct memory footprint of this LAM spectral plan in bytes.
    pub fn estimated_bytes(&self) -> usize {
        use crate::vec_bytes;
        let g = &self.geometry;
        let geom_bytes = vec_bytes(&g.max_n_by_m)
            + vec_bytes(&g.m_offsets)
            + vec_bytes(&g.m_counts)
            + vec_bytes(&g.mode_m)
            + vec_bytes(&g.mode_n)
            + vec_bytes(&g.mode_y_bin)
            + vec_bytes(&g.mode_kx)
            + vec_bytes(&g.mode_ky)
            + vec_bytes(&g.mode_weight);
        let fft_bytes = (g.nx + g.ny + self.max_fft_scratch_len)
            .saturating_mul(core::mem::size_of::<Complex64>());
        core::mem::size_of::<Self>() + geom_bytes + fft_bytes
    }

    /// Approximate intermediate Fourier/column scratch bytes per field for this plan.
    fn fourier_bytes_per_field(&self) -> usize {
        let g = &self.geometry;
        let col_bytes = (g.nmsmax + 1)
            .saturating_mul(g.ny)
            .max(1)
            .saturating_mul(core::mem::size_of::<Complex64>());
        let row_bytes =
            g.nx.saturating_mul(core::mem::size_of::<f64>())
                .saturating_add((g.nx / 2 + 1).saturating_mul(core::mem::size_of::<Complex64>()));
        col_bytes.saturating_add(row_bytes).max(1)
    }

    /// Choose a bounded field chunk size keeping intermediate scratch within
    /// `fourier_scratch_bytes()` and `max_fields_per_chunk()`.
    pub(crate) fn choose_field_chunk(&self, nfld: usize, factor: usize) -> usize {
        let per_unit = self.fourier_bytes_per_field().saturating_mul(factor.max(1));
        let max_by_mem =
            (fullpos_core::runtime_config::fourier_scratch_bytes() / per_unit.max(1)).max(1);
        let cap = fullpos_core::runtime_config::max_fields_per_chunk().max(1);
        nfld.min(max_by_mem.min(cap)).max(1)
    }
}

impl fmt::Debug for LamSpectralPlan {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LamSpectralPlan")
            .field("nx", &self.geometry.nx)
            .field("ny", &self.geometry.ny)
            .field("nmsmax", &self.geometry.nmsmax)
            .field("nsmax", &self.geometry.nsmax)
            .field("n_modes", &self.geometry.n_modes)
            .finish()
    }
}

impl LamSpectralPlan {
    /// Build a [`LamSpectralPlan`] from validated domain parameters, pre-planning 1D `realfft`
    /// along `X` and complex `rustfft` along `Y` and sizing shared FFT scratch.
    pub fn build(
        nx: usize,
        ny: usize,
        dx: f64,
        dy: f64,
        nmsmax: usize,
        nsmax: usize,
    ) -> Result<Self> {
        let geometry = LamSpectralGeometry::new(nx, ny, dx, dy, nmsmax, nsmax)?;
        let mut r_planner = RealFftPlanner::<f64>::new();
        let mut c_planner = FftPlanner::<f64>::new();

        let (r2c_x, c2r_x) = if nx > 1 {
            (
                Some(r_planner.plan_fft_forward(nx)),
                Some(r_planner.plan_fft_inverse(nx)),
            )
        } else {
            (None, None)
        };
        let (fft_y_fwd, fft_y_inv) = if ny > 1 {
            (
                Some(c_planner.plan_fft_forward(ny)),
                Some(c_planner.plan_fft_inverse(ny)),
            )
        } else {
            (None, None)
        };

        let mut max_fft_scratch_len = 0_usize;
        if let Some(p) = &r2c_x {
            max_fft_scratch_len = max_fft_scratch_len.max(p.get_scratch_len());
        }
        if let Some(p) = &c2r_x {
            max_fft_scratch_len = max_fft_scratch_len.max(p.get_scratch_len());
        }
        if let Some(p) = &fft_y_fwd {
            max_fft_scratch_len = max_fft_scratch_len.max(p.get_inplace_scratch_len());
        }
        if let Some(p) = &fft_y_inv {
            max_fft_scratch_len = max_fft_scratch_len.max(p.get_inplace_scratch_len());
        }

        Ok(Self {
            geometry,
            r2c_x,
            c2r_x,
            fft_y_fwd,
            fft_y_inv,
            max_fft_scratch_len,
        })
    }

    /// Transform one 2D grid field `(ny, nx)` into `col_buf[m * ny + y_bin]` (unnormalized FFT
    /// along X then Y) using reusable `scratch` and 4-row cache-line-aligned transpose tiles.
    fn forward_grid_to_cols<T: FullposFloat>(
        &self,
        grid_field: &[T],
        scratch: &mut LamFieldScratch,
    ) -> Result<()> {
        scratch.ensure_for(self);
        let g = &self.geometry;
        let nx = g.nx;
        let ny = g.ny;
        let nm1 = g.nmsmax + 1;
        let spec_x_len = nx / 2 + 1;

        let ring_x = &mut scratch.ring_x[..nx];
        let spec_x = &mut scratch.spec_x[..spec_x_len];
        let tile_x = &mut scratch.tile_x;
        let fft_scratch = &mut scratch.fft_scratch[..];
        let col_buf = &mut scratch.col_buf[..nm1 * ny];

        // Step 1: 1D real-to-complex FFT along X in 4-row cache tiles, scattering 4 contiguous
        // Complex64 (64 B = 1 cache line) per zonal column `m` into `col_buf`.
        if let Some(plan_x) = &self.r2c_x {
            let x_scratch = &mut fft_scratch[..plan_x.get_scratch_len()];
            let nx_even = nx % 2 == 0;
            let row_tile = fullpos_core::runtime_config::lam_row_tile()
                .min(tile_x.len())
                .max(1);
            let mut j0 = 0_usize;
            while j0 < ny {
                let tile_rows = (ny - j0).min(row_tile);
                for (r, tile_row) in tile_x.iter_mut().enumerate().take(tile_rows) {
                    let j = j0 + r;
                    let row = &grid_field[j * nx..(j + 1) * nx];
                    for (dst, &src) in ring_x.iter_mut().zip(row) {
                        *dst = src.to_f64();
                    }
                    plan_x
                        .process_with_scratch(ring_x, spec_x, x_scratch)
                        .map_err(|e| {
                            FullposError::NumericalError(format!("LAM X-FTDIR error: {e}"))
                        })?;
                    spec_x[0].im = 0.0_f64;
                    if nx_even {
                        spec_x[nx / 2].im = 0.0_f64;
                    }
                    tile_row[..nm1].copy_from_slice(&spec_x[..nm1]);
                }
                if tile_rows == 4 {
                    let [t0_buf, t1_buf, t2_buf, t3_buf, ..] = tile_x.as_slice() else {
                        unreachable!();
                    };
                    let t0 = &t0_buf[..nm1];
                    let t1 = &t1_buf[..nm1];
                    let t2 = &t2_buf[..nm1];
                    let t3 = &t3_buf[..nm1];
                    for m in 0..nm1 {
                        let dst = &mut col_buf[m * ny + j0..m * ny + j0 + 4];
                        dst[0] = t0[m];
                        dst[1] = t1[m];
                        dst[2] = t2[m];
                        dst[3] = t3[m];
                    }
                } else {
                    for m in 0..nm1 {
                        let base = m * ny + j0;
                        for (r, tr) in tile_x.iter().take(tile_rows).enumerate() {
                            col_buf[base + r] = tr[m];
                        }
                    }
                }
                j0 += tile_rows;
            }
        } else {
            // nx == 1: single column m = 0, copy real values directly.
            for j in 0..ny {
                col_buf[j] = Complex64::new(grid_field[j].to_f64(), 0.0_f64);
            }
        }

        // Step 2: In-place 1D complex forward FFT along Y for each active zonal column m = 0..=nmsmax.
        if let Some(plan_y) = &self.fft_y_fwd {
            let y_scratch = &mut fft_scratch[..plan_y.get_inplace_scratch_len()];
            for m in 0..nm1 {
                plan_y.process_with_scratch(&mut col_buf[m * ny..(m + 1) * ny], y_scratch);
            }
        }
        Ok(())
    }

    /// Pack normalized elliptic modes from `scratch.col_buf` into `out_spec` `(nspec2,)`.
    fn pack_cols_to_spec<T: FullposFloat>(&self, scratch: &LamFieldScratch, out_spec: &mut [T]) {
        let g = &self.geometry;
        let ny = g.ny;
        let inv_nxy = 1.0_f64 / ((g.nx * ny) as f64);
        let col_buf = &scratch.col_buf;

        for idx in 0..g.n_modes {
            let m = g.mode_m[idx];
            let y_bin = g.mode_y_bin[idx];
            let c = col_buf[m * ny + y_bin];
            out_spec[2 * idx] = T::from_f64(c.re * inv_nxy);
            out_spec[2 * idx + 1] = if g.mode_is_real[idx] {
                T::ZERO
            } else {
                T::from_f64(c.im * inv_nxy)
            };
        }
    }

    /// Apply elliptic truncation + spectral weights **in-place** to a single Y-column `col`
    /// (`len == ny`) of `col_buf` for zonal wavenumber `m`, scaling active modes by `w * inv_nxy`,
    /// restoring Hermitian conjugates on self-conjugate columns, and zeroing ONLY inactive Y bins.
    #[inline]
    fn filter_col_in_place(
        g: &LamSpectralGeometry,
        m: usize,
        col: &mut [Complex64],
        w_col: &[f64],
        inv_nxy: f64,
    ) {
        let ny = g.ny;
        let ny_even = ny % 2 == 0;
        let max_n = g.max_n_by_m[m];
        let n_pos = max_n.min(ny / 2);

        if g.is_self_conjugate_m(m) {
            col[0] = Complex64::new(col[0].re * w_col[0] * inv_nxy, 0.0_f64);
            for n_u in 1..=n_pos {
                let s = w_col[n_u] * inv_nxy;
                if ny_even && n_u * 2 == ny {
                    col[n_u] = Complex64::new(col[n_u].re * s, 0.0_f64);
                } else {
                    let c = col[n_u];
                    let val = Complex64::new(c.re * s, c.im * s);
                    col[n_u] = val;
                    col[ny - n_u] = val.conj();
                }
            }
            let gap_start = n_pos + 1;
            let gap_end = if n_pos == 0 {
                ny
            } else if ny_even && n_pos * 2 == ny {
                gap_start
            } else {
                ny - n_pos
            };
            if gap_start < gap_end {
                col[gap_start..gap_end].fill(Complex64::new(0.0_f64, 0.0_f64));
            }
        } else {
            let n_neg = max_n.min((ny - 1) / 2);
            for (n_u, &w) in w_col[..=n_pos].iter().enumerate() {
                let s = w * inv_nxy;
                col[n_u] = Complex64::new(col[n_u].re * s, col[n_u].im * s);
            }
            let neg_start = ny - n_neg;
            for (k, &w) in w_col[n_pos + 1..].iter().enumerate() {
                let s = w * inv_nxy;
                let y_bin = neg_start + k;
                col[y_bin] = Complex64::new(col[y_bin].re * s, col[y_bin].im * s);
            }
            let gap_start = n_pos + 1;
            if gap_start < neg_start {
                col[gap_start..neg_start].fill(Complex64::new(0.0_f64, 0.0_f64));
            }
        }
    }

    /// Unpack elliptic spectrum `in_spec` `(nspec2,)` into `scratch.col_buf` (with conjugate
    /// completion on self-conjugate columns) and execute inverse Y-FFT + X-IFFT into `out_grid`.
    fn inverse_spec_to_grid<T: FullposFloat, S: FullposFloat>(
        &self,
        in_spec: &[S],
        scratch: &mut LamFieldScratch,
        out_grid: &mut [T],
    ) -> Result<()> {
        scratch.ensure_for(self);
        let g = &self.geometry;
        let ny = g.ny;
        let nm1 = g.nmsmax + 1;
        let col_buf = &mut scratch.col_buf[..nm1 * ny];
        col_buf.fill(Complex64::new(0.0_f64, 0.0_f64));

        // Unpack stored modes column-by-column so `is_self_conjugate_m(m)` is hoisted out of inner loop.
        let ny_even = ny % 2 == 0;
        for m in 0..nm1 {
            let start = g.m_offsets[m];
            let end = start + g.m_counts[m];
            let col = &mut col_buf[m * ny..(m + 1) * ny];
            if g.is_self_conjugate_m(m) {
                for idx in start..end {
                    let y_bin = g.mode_y_bin[idx];
                    let re = in_spec[2 * idx].to_f64();
                    if g.mode_is_real[idx] {
                        col[y_bin] = Complex64::new(re, 0.0_f64);
                    } else {
                        let val = Complex64::new(re, in_spec[2 * idx + 1].to_f64());
                        col[y_bin] = val;
                        if y_bin > 0 && !(ny_even && y_bin * 2 == ny) {
                            col[ny - y_bin] = val.conj();
                        }
                    }
                }
            } else {
                for idx in start..end {
                    let y_bin = g.mode_y_bin[idx];
                    col[y_bin] =
                        Complex64::new(in_spec[2 * idx].to_f64(), in_spec[2 * idx + 1].to_f64());
                }
            }
        }

        self.inverse_cols_to_grid(scratch, out_grid)
    }

    /// Execute inverse Y-FFT + 4-row cache-tiled X-IFFT from populated `scratch.col_buf` into
    /// `out_grid` `(ny, nx)`.
    fn inverse_cols_to_grid<T: FullposFloat>(
        &self,
        scratch: &mut LamFieldScratch,
        out_grid: &mut [T],
    ) -> Result<()> {
        let g = &self.geometry;
        let nx = g.nx;
        let ny = g.ny;
        let nm1 = g.nmsmax + 1;
        let spec_x_len = nx / 2 + 1;

        let col_buf = &mut scratch.col_buf[..nm1 * ny];
        let fft_scratch = &mut scratch.fft_scratch[..];

        // Step 1: In-place 1D complex inverse FFT along Y for each active zonal column m = 0..=nmsmax.
        if let Some(plan_y) = &self.fft_y_inv {
            let y_scratch = &mut fft_scratch[..plan_y.get_inplace_scratch_len()];
            for m in 0..nm1 {
                plan_y.process_with_scratch(&mut col_buf[m * ny..(m + 1) * ny], y_scratch);
            }
        }

        // Step 2: Gather 4-row cache tiles (64 B per column `m`) and run 1D C2R IFFT along X.
        if let Some(plan_x) = &self.c2r_x {
            let spec_x = &mut scratch.spec_x[..spec_x_len];
            let ring_x = &mut scratch.ring_x[..nx];
            let tile_x = &mut scratch.tile_x;
            let x_scratch = &mut fft_scratch[..plan_x.get_scratch_len()];
            let nx_even = nx % 2 == 0;
            let row_tile = fullpos_core::runtime_config::lam_row_tile()
                .min(tile_x.len())
                .max(1);

            let mut j0 = 0_usize;
            while j0 < ny {
                let tile_rows = (ny - j0).min(row_tile);
                if tile_rows == 4 {
                    let [t0_buf, t1_buf, t2_buf, t3_buf, ..] = tile_x.as_mut_slice() else {
                        unreachable!();
                    };
                    let (r0, r1, r2, r3) = (
                        &mut t0_buf[..nm1],
                        &mut t1_buf[..nm1],
                        &mut t2_buf[..nm1],
                        &mut t3_buf[..nm1],
                    );
                    for m in 0..nm1 {
                        let src = &col_buf[m * ny + j0..m * ny + j0 + 4];
                        r0[m] = src[0];
                        r1[m] = src[1];
                        r2[m] = src[2];
                        r3[m] = src[3];
                    }
                } else {
                    for m in 0..nm1 {
                        let base = m * ny + j0;
                        for (r, tr) in tile_x.iter_mut().take(tile_rows).enumerate() {
                            tr[m] = col_buf[base + r];
                        }
                    }
                }
                for (r, tr) in tile_x.iter().take(tile_rows).enumerate() {
                    let j = j0 + r;
                    spec_x[..nm1].copy_from_slice(&tr[..nm1]);
                    spec_x[nm1..spec_x_len].fill(Complex64::new(0.0_f64, 0.0_f64));
                    spec_x[0].im = 0.0_f64;
                    if nx_even {
                        spec_x[nx / 2].im = 0.0_f64;
                    }
                    plan_x
                        .process_with_scratch(spec_x, ring_x, x_scratch)
                        .map_err(|e| {
                            FullposError::NumericalError(format!("LAM X-FTINV error: {e}"))
                        })?;
                    let dst_row = &mut out_grid[j * nx..(j + 1) * nx];
                    for (dst, &src) in dst_row.iter_mut().zip(ring_x.iter()) {
                        *dst = T::from_f64(src);
                    }
                }
                j0 += tile_rows;
            }
        } else {
            // nx == 1: single real output per row.
            for j in 0..ny {
                out_grid[j] = T::from_f64(col_buf[j].re);
            }
        }
        Ok(())
    }

    /// Single-field parallel forward 2D FFT (`grid_field -> col_buf`) using ONE flat contiguous
    /// `(ny, nm1)` staging array (eliminating `ny` per-row heap allocations) and parallel Y-FFTs.
    fn forward_single_parallel_to_cols<T: FullposFloat>(
        &self,
        grid_field: &[T],
    ) -> Result<Vec<Complex64>> {
        let g = &self.geometry;
        let nx = g.nx;
        let ny = g.ny;
        let nm1 = g.nmsmax + 1;
        let spec_x_len = nx / 2 + 1;

        // Step 1: Parallel X-FFTs across rows into ONE flat contiguous `(ny, nm1)` buffer.
        let mut row_modes = vec![Complex64::new(0.0_f64, 0.0_f64); ny * nm1];
        if let Some(plan_x) = &self.r2c_x {
            let nx_even = nx % 2 == 0;
            row_modes
                .par_chunks_exact_mut(nm1)
                .enumerate()
                .try_for_each_init(
                    || {
                        (
                            vec![0.0_f64; nx],
                            vec![Complex64::new(0.0_f64, 0.0_f64); spec_x_len],
                            vec![Complex64::new(0.0_f64, 0.0_f64); plan_x.get_scratch_len()],
                        )
                    },
                    |(ring_x, spec_x, x_scratch), (j, dst_row)| -> Result<()> {
                        let row = &grid_field[j * nx..(j + 1) * nx];
                        for (dst, &src) in ring_x.iter_mut().zip(row) {
                            *dst = src.to_f64();
                        }
                        plan_x
                            .process_with_scratch(ring_x, spec_x, x_scratch)
                            .map_err(|e| {
                                FullposError::NumericalError(format!("LAM X-FTDIR error: {e}"))
                            })?;
                        spec_x[0].im = 0.0_f64;
                        if nx_even {
                            spec_x[nx / 2].im = 0.0_f64;
                        }
                        dst_row.copy_from_slice(&spec_x[..nm1]);
                        Ok(())
                    },
                )?;
        } else {
            for j in 0..ny {
                row_modes[j] = Complex64::new(grid_field[j].to_f64(), 0.0_f64);
            }
        }

        // Step 2: 4-column cache-tiled parallel transpose + in-place Y-FFT across m = 0..nm1
        // (each row `j` reads 4 contiguous Complex64 = 64 B = 1 cache line from `row_modes`).
        let mut col_buf = vec![Complex64::new(0.0_f64, 0.0_f64); nm1 * ny];
        let row_tile = fullpos_core::runtime_config::lam_row_tile();
        let tile_col_stride = row_tile * ny;
        col_buf
            .par_chunks_mut(tile_col_stride)
            .enumerate()
            .for_each_init(
                || {
                    vec![
                        Complex64::new(0.0_f64, 0.0_f64);
                        self.fft_y_fwd
                            .as_ref()
                            .map_or(0, |p| p.get_inplace_scratch_len())
                    ]
                },
                |y_scratch, (tile_idx, cols_tile)| {
                    let m0 = tile_idx * row_tile;
                    let tile_cols = cols_tile.len() / ny;
                    if tile_cols == 4 {
                        let (c01, c23) = cols_tile.split_at_mut(2 * ny);
                        let (c0, c1) = c01.split_at_mut(ny);
                        let (c2, c3) = c23.split_at_mut(ny);
                        for j in 0..ny {
                            let src = &row_modes[j * nm1 + m0..j * nm1 + m0 + 4];
                            c0[j] = src[0];
                            c1[j] = src[1];
                            c2[j] = src[2];
                            c3[j] = src[3];
                        }
                    } else {
                        for j in 0..ny {
                            let src = &row_modes[j * nm1 + m0..j * nm1 + m0 + tile_cols];
                            for (c, &val) in src.iter().enumerate() {
                                cols_tile[c * ny + j] = val;
                            }
                        }
                    }
                    if let Some(plan_y) = &self.fft_y_fwd {
                        for col in cols_tile.chunks_exact_mut(ny) {
                            plan_y.process_with_scratch(col, y_scratch);
                        }
                    }
                },
            );
        Ok(col_buf)
    }

    /// Single-field parallel inverse 2D FFT (`col_buf -> out_grid`) parallelizing Y-IFFTs across
    /// columns and 4-row cache-tiled X-IFFTs across rows.
    fn inverse_cols_single_parallel<T: FullposFloat>(
        &self,
        col_buf: &mut [Complex64],
        out_grid: &mut [T],
    ) -> Result<()> {
        let g = &self.geometry;
        let nx = g.nx;
        let ny = g.ny;
        let nm1 = g.nmsmax + 1;
        let spec_x_len = nx / 2 + 1;

        if let Some(plan_y) = &self.fft_y_inv {
            col_buf.par_chunks_exact_mut(ny).for_each_init(
                || vec![Complex64::new(0.0_f64, 0.0_f64); plan_y.get_inplace_scratch_len()],
                |y_scratch, col| {
                    plan_y.process_with_scratch(col, y_scratch);
                },
            );
        }

        if let Some(plan_x) = &self.c2r_x {
            let nx_even = nx % 2 == 0;
            let row_tile = fullpos_core::runtime_config::lam_row_tile();
            let tile_stride = row_tile * nx;
            out_grid
                .par_chunks_mut(tile_stride)
                .enumerate()
                .try_for_each_init(
                    || {
                        (
                            vec![vec![Complex64::new(0.0_f64, 0.0_f64); nm1]; row_tile],
                            vec![Complex64::new(0.0_f64, 0.0_f64); spec_x_len],
                            vec![0.0_f64; nx],
                            vec![Complex64::new(0.0_f64, 0.0_f64); plan_x.get_scratch_len()],
                        )
                    },
                    |(tile_x, spec_x, ring_x, x_scratch), (tile_idx, dst_tile)| -> Result<()> {
                        let j0 = tile_idx * row_tile;
                        let tile_rows = dst_tile.len() / nx;
                        if tile_rows == 4 {
                            let [t0_buf, t1_buf, t2_buf, t3_buf, ..] = tile_x.as_mut_slice() else {
                                unreachable!();
                            };
                            let (r0, r1, r2, r3) = (
                                &mut t0_buf[..nm1],
                                &mut t1_buf[..nm1],
                                &mut t2_buf[..nm1],
                                &mut t3_buf[..nm1],
                            );
                            for m in 0..nm1 {
                                let src = &col_buf[m * ny + j0..m * ny + j0 + 4];
                                r0[m] = src[0];
                                r1[m] = src[1];
                                r2[m] = src[2];
                                r3[m] = src[3];
                            }
                        } else {
                            for m in 0..nm1 {
                                let src = &col_buf[m * ny + j0..m * ny + j0 + tile_rows];
                                for (r, &val) in src.iter().enumerate() {
                                    tile_x[r][m] = val;
                                }
                            }
                        }
                        for (r, dst_row) in dst_tile.chunks_exact_mut(nx).enumerate() {
                            spec_x[..nm1].copy_from_slice(&tile_x[r][..nm1]);
                            spec_x[nm1..spec_x_len].fill(Complex64::new(0.0_f64, 0.0_f64));
                            spec_x[0].im = 0.0_f64;
                            if nx_even {
                                spec_x[nx / 2].im = 0.0_f64;
                            }
                            plan_x
                                .process_with_scratch(spec_x, ring_x, x_scratch)
                                .map_err(|e| {
                                    FullposError::NumericalError(format!("LAM X-FTINV error: {e}"))
                                })?;
                            for (dst, &src) in dst_row.iter_mut().zip(ring_x.iter()) {
                                *dst = T::from_f64(src);
                            }
                        }
                        Ok(())
                    },
                )?;
        } else {
            for j in 0..ny {
                out_grid[j] = T::from_f64(col_buf[j].re);
            }
        }
        Ok(())
    }

    /// Single-field parallel forward transform (`nfields == 1` on large 2D grids).
    fn fit_single_parallel<T: FullposFloat>(
        &self,
        grid_field: &[T],
        out_spec: &mut [T],
    ) -> Result<()> {
        let g = &self.geometry;
        let col_buf = self.forward_single_parallel_to_cols(grid_field)?;
        let ny = g.ny;
        let inv_nxy = 1.0_f64 / ((g.nx * ny) as f64);
        for idx in 0..g.n_modes {
            let c = col_buf[g.mode_m[idx] * ny + g.mode_y_bin[idx]];
            out_spec[2 * idx] = T::from_f64(c.re * inv_nxy);
            out_spec[2 * idx + 1] = if g.mode_is_real[idx] {
                T::ZERO
            } else {
                T::from_f64(c.im * inv_nxy)
            };
        }
        Ok(())
    }

    /// Single-field parallel inverse transform (`nfields == 1` on large 2D grids).
    fn synthesis_single_parallel<T: FullposFloat, S: FullposFloat>(
        &self,
        in_spec: &[S],
        out_grid: &mut [T],
    ) -> Result<()> {
        let g = &self.geometry;
        let ny = g.ny;
        let nm1 = g.nmsmax + 1;
        let ny_even = ny % 2 == 0;

        let mut col_buf = vec![Complex64::new(0.0_f64, 0.0_f64); nm1 * ny];
        for m in 0..nm1 {
            let start = g.m_offsets[m];
            let end = start + g.m_counts[m];
            let col = &mut col_buf[m * ny..(m + 1) * ny];
            if g.is_self_conjugate_m(m) {
                for idx in start..end {
                    let y_bin = g.mode_y_bin[idx];
                    let re = in_spec[2 * idx].to_f64();
                    if g.mode_is_real[idx] {
                        col[y_bin] = Complex64::new(re, 0.0_f64);
                    } else {
                        let val = Complex64::new(re, in_spec[2 * idx + 1].to_f64());
                        col[y_bin] = val;
                        if y_bin > 0 && !(ny_even && y_bin * 2 == ny) {
                            col[ny - y_bin] = val.conj();
                        }
                    }
                }
            } else {
                for idx in start..end {
                    let y_bin = g.mode_y_bin[idx];
                    col[y_bin] =
                        Complex64::new(in_spec[2 * idx].to_f64(), in_spec[2 * idx + 1].to_f64());
                }
            }
        }
        self.inverse_cols_single_parallel(&mut col_buf, out_grid)
    }

    /// Direct 2D LAM spectral transform (`EDIR_TRANS`: `(nfields, ny, nx) -> (nfields, nspec2)`),
    /// writing compact half-plane elliptic spectra into `out_spec`.
    ///
    /// Expects C-contiguous row-major grid inputs (`nx` fastest) of length
    /// `nfields * nx * ny` and `out_spec` of length `nfields * nspec2`. Computes
    /// FFTs in `f64` and converts output to `T`, parallelizing either across fields
    /// (`nfields > 1`) or across rows/columns (`nfields == 1`).
    pub fn fit_into<T: FullposFloat>(
        &self,
        values: &[T],
        nfields: usize,
        out_spec: &mut [T],
    ) -> Result<()> {
        let npts = self.geometry.npoints();
        let nspec2 = self.geometry.nspec2;
        if values.len() != nfields * npts {
            return Err(FullposError::dim_mismatch(
                format!("{} LAM grid values ({nfields} x {npts})", nfields * npts),
                format!("{} values", values.len()),
            ));
        }
        if out_spec.len() != nfields * nspec2 {
            return Err(FullposError::dim_mismatch(
                format!(
                    "{} LAM spectral values ({nfields} x {nspec2})",
                    nfields * nspec2
                ),
                format!("{} values", out_spec.len()),
            ));
        }
        if nfields == 0 {
            return Ok(());
        }

        let use_par = should_parallelize(nfields.saturating_mul(npts));
        let chunk = self.choose_field_chunk(nfields, 1);
        let mut seq_scratch = if !use_par {
            Some(LamFieldScratch::default())
        } else {
            None
        };
        let mut f0 = 0_usize;
        while f0 < nfields {
            let f1 = (f0 + chunk).min(nfields);
            let cnt = f1 - f0;
            let src_chunk = &values[f0 * npts..f1 * npts];
            let dst_chunk = &mut out_spec[f0 * nspec2..f1 * nspec2];
            if use_par && cnt > 1 {
                src_chunk
                    .par_chunks_exact(npts)
                    .zip(dst_chunk.par_chunks_exact_mut(nspec2))
                    .try_for_each_init(LamFieldScratch::default, |scratch, (src, dst)| {
                        self.forward_grid_to_cols(src, scratch)?;
                        self.pack_cols_to_spec(scratch, dst);
                        Ok(())
                    })?;
            } else if use_par && cnt == 1 {
                self.fit_single_parallel(src_chunk, dst_chunk)?;
            } else {
                let scratch = seq_scratch.get_or_insert_with(LamFieldScratch::default);
                for (src, dst) in src_chunk
                    .chunks_exact(npts)
                    .zip(dst_chunk.chunks_exact_mut(nspec2))
                {
                    self.forward_grid_to_cols(src, scratch)?;
                    self.pack_cols_to_spec(scratch, dst);
                }
            }
            f0 = f1;
        }
        Ok(())
    }

    /// Allocating wrapper around [`Self::fit_into`] returning `(nfields, nspec2)` spectra.
    pub fn fit<T: FullposFloat>(&self, values: &[T], nfields: usize) -> Result<Vec<T>> {
        let mut out = vec![T::ZERO; nfields * self.geometry.nspec2];
        self.fit_into(values, nfields, &mut out)?;
        Ok(out)
    }

    /// Inverse 2D LAM spectral transform (`EINV_TRANS`: `(nfields, nspec2) -> (nfields, ny, nx)`),
    /// reconstructing real grid fields into `out_grid`.
    ///
    /// Expects `coeffs` of length `nfields * nspec2` produced by [`Self::fit_into`] and
    /// `out_grid` of length `nfields * nx * ny`, preserving exact Parseval L2 energy on
    /// elliptic-band-limited fields.
    pub fn synthesis_into<T: FullposFloat>(
        &self,
        coeffs: &[T],
        nfields: usize,
        out_grid: &mut [T],
    ) -> Result<()> {
        let npts = self.geometry.npoints();
        let nspec2 = self.geometry.nspec2;
        if coeffs.len() != nfields * nspec2 {
            return Err(FullposError::dim_mismatch(
                format!(
                    "{} LAM spectral values ({nfields} x {nspec2})",
                    nfields * nspec2
                ),
                format!("{} values", coeffs.len()),
            ));
        }
        if out_grid.len() != nfields * npts {
            return Err(FullposError::dim_mismatch(
                format!("{} LAM grid values ({nfields} x {npts})", nfields * npts),
                format!("{} values", out_grid.len()),
            ));
        }
        if nfields == 0 {
            return Ok(());
        }

        let use_par = should_parallelize(nfields.saturating_mul(npts));
        let chunk = self.choose_field_chunk(nfields, 1);
        let mut seq_scratch = if !use_par {
            Some(LamFieldScratch::default())
        } else {
            None
        };
        let mut f0 = 0_usize;
        while f0 < nfields {
            let f1 = (f0 + chunk).min(nfields);
            let cnt = f1 - f0;
            let src_chunk = &coeffs[f0 * nspec2..f1 * nspec2];
            let dst_chunk = &mut out_grid[f0 * npts..f1 * npts];
            if use_par && cnt > 1 {
                src_chunk
                    .par_chunks_exact(nspec2)
                    .zip(dst_chunk.par_chunks_exact_mut(npts))
                    .try_for_each_init(LamFieldScratch::default, |scratch, (src, dst)| {
                        self.inverse_spec_to_grid(src, scratch, dst)
                    })?;
            } else if use_par && cnt == 1 {
                self.synthesis_single_parallel(src_chunk, dst_chunk)?;
            } else {
                let scratch = seq_scratch.get_or_insert_with(LamFieldScratch::default);
                for (src, dst) in src_chunk
                    .chunks_exact(nspec2)
                    .zip(dst_chunk.chunks_exact_mut(npts))
                {
                    self.inverse_spec_to_grid(src, scratch, dst)?;
                }
            }
            f0 = f1;
        }
        Ok(())
    }

    /// Allocating wrapper around [`Self::synthesis_into`] returning `(nfields, ny * nx)`.
    pub fn synthesis<T: FullposFloat>(&self, coeffs: &[T], nfields: usize) -> Result<Vec<T>> {
        let mut out = vec![T::ZERO; nfields * self.geometry.npoints()];
        self.synthesis_into(coeffs, nfields, &mut out)?;
        Ok(out)
    }

    /// Compute spectral horizontal derivatives `(d/dx, d/dy)` via `i * k_x` and `i * k_y`
    /// (`ESPNSDE` + E-W) on `(nfields, nspec2)` spectra, writing into `out_dx` and `out_dy`.
    ///
    /// Even-dimension Nyquist modes carry `k_x = 0` or `k_y = 0` so differentiated fields
    /// remain real-valued and self-adjoint.
    pub fn derivatives_spectral_into<T: FullposFloat>(
        &self,
        coeffs: &[T],
        nfields: usize,
        out_dx: &mut [T],
        out_dy: &mut [T],
    ) -> Result<()> {
        let g = &self.geometry;
        let nspec2 = g.nspec2;
        if coeffs.len() != nfields * nspec2
            || out_dx.len() != nfields * nspec2
            || out_dy.len() != nfields * nspec2
        {
            return Err(FullposError::dim_mismatch(
                format!("{} LAM spectral values per buffer", nfields * nspec2),
                format!(
                    "in={}, dx={}, dy={}",
                    coeffs.len(),
                    out_dx.len(),
                    out_dy.len()
                ),
            ));
        }
        if nfields == 0 {
            return Ok(());
        }

        let apply = |((src, dx_dst), dy_dst): ((&[T], &mut [T]), &mut [T])| {
            for idx in 0..g.n_modes {
                let re = src[2 * idx].to_f64();
                let im = if g.mode_is_real[idx] {
                    0.0_f64
                } else {
                    src[2 * idx + 1].to_f64()
                };
                let kx = g.mode_kx[idx];
                let ky = g.mode_ky[idx];
                // i * k * (re + i im) = (-k * im) + i * (k * re)
                dx_dst[2 * idx] = T::from_f64(-kx * im);
                dx_dst[2 * idx + 1] = if g.mode_is_real[idx] {
                    T::ZERO
                } else {
                    T::from_f64(kx * re)
                };
                dy_dst[2 * idx] = T::from_f64(-ky * im);
                dy_dst[2 * idx + 1] = if g.mode_is_real[idx] {
                    T::ZERO
                } else {
                    T::from_f64(ky * re)
                };
            }
        };

        let use_par = should_parallelize(nfields.saturating_mul(nspec2));
        let chunk = self.choose_field_chunk(nfields, 1);
        let mut f0 = 0_usize;
        while f0 < nfields {
            let f1 = (f0 + chunk).min(nfields);
            let cnt = f1 - f0;
            let src_chunk = &coeffs[f0 * nspec2..f1 * nspec2];
            let dx_chunk = &mut out_dx[f0 * nspec2..f1 * nspec2];
            let dy_chunk = &mut out_dy[f0 * nspec2..f1 * nspec2];
            if use_par && cnt > 1 {
                src_chunk
                    .par_chunks_exact(nspec2)
                    .zip(dx_chunk.par_chunks_exact_mut(nspec2))
                    .zip(dy_chunk.par_chunks_exact_mut(nspec2))
                    .for_each(apply);
            } else {
                src_chunk
                    .chunks_exact(nspec2)
                    .zip(dx_chunk.chunks_exact_mut(nspec2))
                    .zip(dy_chunk.chunks_exact_mut(nspec2))
                    .for_each(apply);
            }
            f0 = f1;
        }
        Ok(())
    }

    /// Fused grid-space derivative synthesis `(nfields, ny, nx) -> (df/dx, df/dy)` in one
    /// per-worker pass without allocating full-3D intermediate spectral arrays.
    pub fn derivatives_grid_into<T: FullposFloat>(
        &self,
        values: &[T],
        nfields: usize,
        out_dx: &mut [T],
        out_dy: &mut [T],
    ) -> Result<()> {
        let g = &self.geometry;
        let npts = g.npoints();
        let nspec2 = g.nspec2;
        if values.len() != nfields * npts
            || out_dx.len() != nfields * npts
            || out_dy.len() != nfields * npts
        {
            return Err(FullposError::dim_mismatch(
                format!("{} LAM grid values per buffer", nfields * npts),
                format!(
                    "in={}, dx={}, dy={}",
                    values.len(),
                    out_dx.len(),
                    out_dy.len()
                ),
            ));
        }
        if nfields == 0 {
            return Ok(());
        }

        let process_field = |scratch: &mut LamFieldScratch,
                             src: &[T],
                             dx_dst: &mut [T],
                             dy_dst: &mut [T]|
         -> Result<()> {
            scratch.ensure_for(self);
            scratch.ensure_spec_tmp(nspec2);
            self.forward_grid_to_cols(src, scratch)?;
            // Pack base spectrum into thread-local `spec_tmp` (f64) once.
            let ny = g.ny;
            let inv_nxy = 1.0_f64 / ((g.nx * ny) as f64);
            for idx in 0..g.n_modes {
                let c = scratch.col_buf[g.mode_m[idx] * ny + g.mode_y_bin[idx]];
                scratch.spec_tmp[2 * idx] = c.re * inv_nxy;
                scratch.spec_tmp[2 * idx + 1] = if g.mode_is_real[idx] {
                    0.0_f64
                } else {
                    c.im * inv_nxy
                };
            }

            // Synthesize d/dx directly from spec_tmp * (i * kx)
            let nm1 = g.nmsmax + 1;
            scratch.col_buf[..nm1 * ny].fill(Complex64::new(0.0_f64, 0.0_f64));
            for idx in 0..g.n_modes {
                let m = g.mode_m[idx];
                let y_bin = g.mode_y_bin[idx];
                let kx = g.mode_kx[idx];
                let re = scratch.spec_tmp[2 * idx];
                let im = scratch.spec_tmp[2 * idx + 1];
                let val = if g.mode_is_real[idx] {
                    Complex64::new(-kx * im, 0.0_f64)
                } else {
                    Complex64::new(-kx * im, kx * re)
                };
                let col_off = m * ny;
                scratch.col_buf[col_off + y_bin] = val;
                if g.is_self_conjugate_m(m) && y_bin > 0 && !(ny % 2 == 0 && y_bin * 2 == ny) {
                    scratch.col_buf[col_off + (ny - y_bin)] = val.conj();
                }
            }
            self.inverse_cols_to_grid(scratch, dx_dst)?;

            // Synthesize d/dy directly from spec_tmp * (i * ky)
            scratch.col_buf[..nm1 * ny].fill(Complex64::new(0.0_f64, 0.0_f64));
            for idx in 0..g.n_modes {
                let m = g.mode_m[idx];
                let y_bin = g.mode_y_bin[idx];
                let ky = g.mode_ky[idx];
                let re = scratch.spec_tmp[2 * idx];
                let im = scratch.spec_tmp[2 * idx + 1];
                let val = if g.mode_is_real[idx] {
                    Complex64::new(-ky * im, 0.0_f64)
                } else {
                    Complex64::new(-ky * im, ky * re)
                };
                let col_off = m * ny;
                scratch.col_buf[col_off + y_bin] = val;
                if g.is_self_conjugate_m(m) && y_bin > 0 && !(ny % 2 == 0 && y_bin * 2 == ny) {
                    scratch.col_buf[col_off + (ny - y_bin)] = val.conj();
                }
            }
            self.inverse_cols_to_grid(scratch, dy_dst)
        };

        let use_par = should_parallelize(nfields.saturating_mul(npts));
        let chunk = self.choose_field_chunk(nfields, 2);
        let mut seq_scratch = if !use_par {
            Some(LamFieldScratch::default())
        } else {
            None
        };
        let mut f0 = 0_usize;
        while f0 < nfields {
            let f1 = (f0 + chunk).min(nfields);
            let cnt = f1 - f0;
            let src_chunk = &values[f0 * npts..f1 * npts];
            let dx_chunk = &mut out_dx[f0 * npts..f1 * npts];
            let dy_chunk = &mut out_dy[f0 * npts..f1 * npts];
            if use_par && cnt > 1 {
                src_chunk
                    .par_chunks_exact(npts)
                    .zip(dx_chunk.par_chunks_exact_mut(npts))
                    .zip(dy_chunk.par_chunks_exact_mut(npts))
                    .try_for_each_init(
                        LamFieldScratch::default,
                        |scratch, ((src, dx_dst), dy_dst)| {
                            process_field(scratch, src, dx_dst, dy_dst)
                        },
                    )?;
            } else if use_par && cnt == 1 {
                self.derivatives_grid_single_parallel(src_chunk, dx_chunk, dy_chunk)?;
            } else {
                let scratch = seq_scratch.get_or_insert_with(LamFieldScratch::default);
                for ((src, dx_dst), dy_dst) in src_chunk
                    .chunks_exact(npts)
                    .zip(dx_chunk.chunks_exact_mut(npts))
                    .zip(dy_chunk.chunks_exact_mut(npts))
                {
                    process_field(scratch, src, dx_dst, dy_dst)?;
                }
            }
            f0 = f1;
        }
        Ok(())
    }

    /// Single-field parallel horizontal grid derivatives `(values -> dx, dy)`.
    fn derivatives_grid_single_parallel<T: FullposFloat>(
        &self,
        values: &[T],
        out_dx: &mut [T],
        out_dy: &mut [T],
    ) -> Result<()> {
        let g = &self.geometry;
        let base_cols = self.forward_single_parallel_to_cols(values)?;
        let ny = g.ny;
        let nm1 = g.nmsmax + 1;
        let ny_even = ny % 2 == 0;
        let inv_nxy = 1.0_f64 / ((g.nx * ny) as f64);

        let build_deriv_cols = |is_x: bool| -> Vec<Complex64> {
            let mut d_cols = vec![Complex64::new(0.0_f64, 0.0_f64); nm1 * ny];
            d_cols
                .par_chunks_exact_mut(ny)
                .enumerate()
                .for_each(|(m, dst_col)| {
                    let src_col = &base_cols[m * ny..(m + 1) * ny];
                    let start = g.m_offsets[m];
                    let end = start + g.m_counts[m];
                    let self_conj = g.is_self_conjugate_m(m);
                    for idx in start..end {
                        let y_bin = g.mode_y_bin[idx];
                        let k = if is_x { g.mode_kx[idx] } else { g.mode_ky[idx] };
                        let c = src_col[y_bin];
                        let re = c.re * inv_nxy;
                        let im = if g.mode_is_real[idx] {
                            0.0_f64
                        } else {
                            c.im * inv_nxy
                        };
                        let val = if g.mode_is_real[idx] {
                            Complex64::new(-k * im, 0.0_f64)
                        } else {
                            Complex64::new(-k * im, k * re)
                        };
                        dst_col[y_bin] = val;
                        if self_conj && y_bin > 0 && !(ny_even && y_bin * 2 == ny) {
                            dst_col[ny - y_bin] = val.conj();
                        }
                    }
                });
            d_cols
        };

        let mut dx_cols = build_deriv_cols(true);
        self.inverse_cols_single_parallel(&mut dx_cols, out_dx)?;
        drop(dx_cols);
        let mut dy_cols = build_deriv_cols(false);
        self.inverse_cols_single_parallel(&mut dy_cols, out_dy)
    }

    /// Convert spectral winds `(u_spec, v_spec)` `(nfields, nspec2)` to spectral
    /// `(vorticity, divergence)` plus preserved domain-mean winds `(mean_u, mean_v)` (`EUVTVD`).
    ///
    /// Uses positive-cyclonic Cartesian vorticity
    /// `\hat{\zeta} = i k_x \hat{v} - i k_y \hat{u}` and divergence
    /// `\hat{D} = i k_x \hat{u} + i k_y \hat{v}`, extracting mode `(0, 0)` into
    /// `out_mean_u` and `out_mean_v` (length `nfields`).
    #[allow(clippy::too_many_arguments)]
    pub fn uv_to_vordiv_spectral_into<T: FullposFloat>(
        &self,
        u_spec: &[T],
        v_spec: &[T],
        nfields: usize,
        out_vor: &mut [T],
        out_div: &mut [T],
        out_mean_u: &mut [f64],
        out_mean_v: &mut [f64],
    ) -> Result<()> {
        let g = &self.geometry;
        let nspec2 = g.nspec2;
        if u_spec.len() != nfields * nspec2
            || v_spec.len() != nfields * nspec2
            || out_vor.len() != nfields * nspec2
            || out_div.len() != nfields * nspec2
            || out_mean_u.len() != nfields
            || out_mean_v.len() != nfields
        {
            return Err(FullposError::dim_mismatch(
                format!("spec={} per buffer, mean={nfields}", nfields * nspec2),
                format!(
                    "u={}, v={}, vor={}, div={}, mu={}, mv={}",
                    u_spec.len(),
                    v_spec.len(),
                    out_vor.len(),
                    out_div.len(),
                    out_mean_u.len(),
                    out_mean_v.len()
                ),
            ));
        }
        if nfields == 0 {
            return Ok(());
        }

        let apply_one =
            |u_s: &[T], v_s: &[T], vor_s: &mut [T], div_s: &mut [T], mu: &mut f64, mv: &mut f64| {
                // Mode 0 is always (m=0, n=0) -> domain-mean wind.
                *mu = u_s[0].to_f64();
                *mv = v_s[0].to_f64();
                for idx in 0..g.n_modes {
                    let ur = u_s[2 * idx].to_f64();
                    let ui = if g.mode_is_real[idx] {
                        0.0_f64
                    } else {
                        u_s[2 * idx + 1].to_f64()
                    };
                    let vr = v_s[2 * idx].to_f64();
                    let vi = if g.mode_is_real[idx] {
                        0.0_f64
                    } else {
                        v_s[2 * idx + 1].to_f64()
                    };
                    let kx = g.mode_kx[idx];
                    let ky = g.mode_ky[idx];

                    // vor = i kx v - i ky u = (-kx vi + ky ui) + i (kx vr - ky ur)
                    // div = i kx u + i ky v = (-kx ui - ky vi) + i (kx ur + ky vr)
                    let vor_r = -kx * vi + ky * ui;
                    let vor_i = kx * vr - ky * ur;
                    let div_r = -kx * ui - ky * vi;
                    let div_i = kx * ur + ky * vr;

                    vor_s[2 * idx] = T::from_f64(vor_r);
                    div_s[2 * idx] = T::from_f64(div_r);
                    if g.mode_is_real[idx] {
                        vor_s[2 * idx + 1] = T::ZERO;
                        div_s[2 * idx + 1] = T::ZERO;
                    } else {
                        vor_s[2 * idx + 1] = T::from_f64(vor_i);
                        div_s[2 * idx + 1] = T::from_f64(div_i);
                    }
                }
            };

        let use_par = should_parallelize(nfields.saturating_mul(nspec2));
        let chunk = self.choose_field_chunk(nfields, 1);
        let mut f0 = 0_usize;
        while f0 < nfields {
            let f1 = (f0 + chunk).min(nfields);
            let cnt = f1 - f0;
            let u_chunk = &u_spec[f0 * nspec2..f1 * nspec2];
            let v_chunk = &v_spec[f0 * nspec2..f1 * nspec2];
            let vor_chunk = &mut out_vor[f0 * nspec2..f1 * nspec2];
            let div_chunk = &mut out_div[f0 * nspec2..f1 * nspec2];
            let mu_chunk = &mut out_mean_u[f0..f1];
            let mv_chunk = &mut out_mean_v[f0..f1];
            if use_par && cnt > 1 {
                u_chunk
                    .par_chunks_exact(nspec2)
                    .zip(v_chunk.par_chunks_exact(nspec2))
                    .zip(
                        vor_chunk
                            .par_chunks_exact_mut(nspec2)
                            .zip(div_chunk.par_chunks_exact_mut(nspec2)),
                    )
                    .zip(mu_chunk.par_iter_mut().zip(mv_chunk.par_iter_mut()))
                    .for_each(|(((u_s, v_s), (vor_s, div_s)), (mu, mv))| {
                        apply_one(u_s, v_s, vor_s, div_s, mu, mv);
                    });
            } else {
                u_chunk
                    .chunks_exact(nspec2)
                    .zip(v_chunk.chunks_exact(nspec2))
                    .zip(
                        vor_chunk
                            .chunks_exact_mut(nspec2)
                            .zip(div_chunk.chunks_exact_mut(nspec2)),
                    )
                    .zip(mu_chunk.iter_mut().zip(mv_chunk.iter_mut()))
                    .for_each(|(((u_s, v_s), (vor_s, div_s)), (mu, mv))| {
                        apply_one(u_s, v_s, vor_s, div_s, mu, mv);
                    });
            }
            f0 = f1;
        }
        Ok(())
    }

    /// Invert spectral `(vor_spec, div_spec)` `(nfields, nspec2)` plus optional domain-mean
    /// winds `(mean_u, mean_v)` (defaulting to `0.0`) to spectral `(u_spec, v_spec)` (`EVDTUV`).
    ///
    /// Evaluates `\hat{u} = (-i k_x \hat{D} + i k_y \hat{\zeta}) / (k_x^2 + k_y^2)` and
    /// `\hat{v} = (-i k_y \hat{D} - i k_x \hat{\zeta}) / (k_x^2 + k_y^2)` for nonzero modes
    /// and sets mode `(0, 0)` from `mean_u`/`mean_v`.
    #[allow(clippy::too_many_arguments)]
    pub fn vordiv_to_uv_spectral_into<T: FullposFloat>(
        &self,
        vor_spec: &[T],
        div_spec: &[T],
        nfields: usize,
        mean_u: Option<&[f64]>,
        mean_v: Option<&[f64]>,
        out_u: &mut [T],
        out_v: &mut [T],
    ) -> Result<()> {
        let g = &self.geometry;
        let nspec2 = g.nspec2;
        if vor_spec.len() != nfields * nspec2
            || div_spec.len() != nfields * nspec2
            || out_u.len() != nfields * nspec2
            || out_v.len() != nfields * nspec2
        {
            return Err(FullposError::dim_mismatch(
                format!("{} LAM spectral values per buffer", nfields * nspec2),
                format!(
                    "vor={}, div={}, u={}, v={}",
                    vor_spec.len(),
                    div_spec.len(),
                    out_u.len(),
                    out_v.len()
                ),
            ));
        }
        if let Some(mu) = mean_u {
            if mu.len() != nfields {
                return Err(FullposError::dim_mismatch(
                    format!("{nfields} mean_u values"),
                    format!("{}", mu.len()),
                ));
            }
        }
        if let Some(mv) = mean_v {
            if mv.len() != nfields {
                return Err(FullposError::dim_mismatch(
                    format!("{nfields} mean_v values"),
                    format!("{}", mv.len()),
                ));
            }
        }
        if nfields == 0 {
            return Ok(());
        }

        let apply_one = |f: usize, vor_s: &[T], div_s: &[T], u_s: &mut [T], v_s: &mut [T]| {
            let mu = mean_u.map_or(0.0_f64, |m| m[f]);
            let mv = mean_v.map_or(0.0_f64, |m| m[f]);
            for idx in 0..g.n_modes {
                if idx == 0 {
                    u_s[0] = T::from_f64(mu);
                    u_s[1] = T::ZERO;
                    v_s[0] = T::from_f64(mv);
                    v_s[1] = T::ZERO;
                    continue;
                }
                let kx = g.mode_kx[idx];
                let ky = g.mode_ky[idx];
                let k2 = kx * kx + ky * ky;
                if k2 == 0.0_f64 {
                    u_s[2 * idx] = T::ZERO;
                    u_s[2 * idx + 1] = T::ZERO;
                    v_s[2 * idx] = T::ZERO;
                    v_s[2 * idx + 1] = T::ZERO;
                    continue;
                }
                let inv_k2 = 1.0_f64 / k2;
                let zr = vor_s[2 * idx].to_f64();
                let zi = if g.mode_is_real[idx] {
                    0.0_f64
                } else {
                    vor_s[2 * idx + 1].to_f64()
                };
                let dr = div_s[2 * idx].to_f64();
                let di = if g.mode_is_real[idx] {
                    0.0_f64
                } else {
                    div_s[2 * idx + 1].to_f64()
                };

                // u = (-i kx D + i ky Z) / k2 = (kx*di - ky*zi)/k2 + i*(-kx*dr + ky*zr)/k2
                // v = (-i ky D - i kx Z) / k2 = (ky*di + kx*zi)/k2 + i*(-ky*dr - kx*zr)/k2
                let ur = (kx * di - ky * zi) * inv_k2;
                let ui = (-kx * dr + ky * zr) * inv_k2;
                let vr = (ky * di + kx * zi) * inv_k2;
                let vi = (-ky * dr - kx * zr) * inv_k2;

                u_s[2 * idx] = T::from_f64(ur);
                v_s[2 * idx] = T::from_f64(vr);
                if g.mode_is_real[idx] {
                    u_s[2 * idx + 1] = T::ZERO;
                    v_s[2 * idx + 1] = T::ZERO;
                } else {
                    u_s[2 * idx + 1] = T::from_f64(ui);
                    v_s[2 * idx + 1] = T::from_f64(vi);
                }
            }
        };

        let use_par = should_parallelize(nfields.saturating_mul(nspec2));
        let chunk = self.choose_field_chunk(nfields, 1);
        let mut f0 = 0_usize;
        while f0 < nfields {
            let f1 = (f0 + chunk).min(nfields);
            let cnt = f1 - f0;
            let vor_chunk = &vor_spec[f0 * nspec2..f1 * nspec2];
            let div_chunk = &div_spec[f0 * nspec2..f1 * nspec2];
            let u_chunk = &mut out_u[f0 * nspec2..f1 * nspec2];
            let v_chunk = &mut out_v[f0 * nspec2..f1 * nspec2];
            if use_par && cnt > 1 {
                vor_chunk
                    .par_chunks_exact(nspec2)
                    .zip(div_chunk.par_chunks_exact(nspec2))
                    .zip(
                        u_chunk
                            .par_chunks_exact_mut(nspec2)
                            .zip(v_chunk.par_chunks_exact_mut(nspec2)),
                    )
                    .enumerate()
                    .for_each(|(f, ((vor_s, div_s), (u_s, v_s)))| {
                        apply_one(f0 + f, vor_s, div_s, u_s, v_s);
                    });
            } else {
                vor_chunk
                    .chunks_exact(nspec2)
                    .zip(div_chunk.chunks_exact(nspec2))
                    .zip(
                        u_chunk
                            .chunks_exact_mut(nspec2)
                            .zip(v_chunk.chunks_exact_mut(nspec2)),
                    )
                    .enumerate()
                    .for_each(|(f, ((vor_s, div_s), (u_s, v_s)))| {
                        apply_one(f0 + f, vor_s, div_s, u_s, v_s);
                    });
            }
            f0 = f1;
        }
        Ok(())
    }

    /// Apply [`LamFilterKind`] weights directly to `(nfields, nspec2)` spectral coefficients,
    /// forcing imaginary parts of self-conjugate real modes to zero.
    pub fn filter_spectral_into<T: FullposFloat>(
        &self,
        coeffs: &[T],
        nfields: usize,
        kind: &LamFilterKind,
        out_spec: &mut [T],
    ) -> Result<()> {
        let g = &self.geometry;
        let nspec2 = g.nspec2;
        if coeffs.len() != nfields * nspec2 || out_spec.len() != nfields * nspec2 {
            return Err(FullposError::dim_mismatch(
                format!("{} LAM spectral values", nfields * nspec2),
                format!("in={}, out={}", coeffs.len(), out_spec.len()),
            ));
        }
        let weights = kind.build_weights(g)?;
        if nfields == 0 {
            return Ok(());
        }

        let apply = |(src, dst): (&[T], &mut [T])| {
            for (idx, &w) in weights.iter().enumerate() {
                dst[2 * idx] = T::from_f64(src[2 * idx].to_f64() * w);
                dst[2 * idx + 1] = if g.mode_is_real[idx] {
                    T::ZERO
                } else {
                    T::from_f64(src[2 * idx + 1].to_f64() * w)
                };
            }
        };

        let use_par = should_parallelize(nfields.saturating_mul(nspec2));
        let chunk = self.choose_field_chunk(nfields, 1);
        let mut f0 = 0_usize;
        while f0 < nfields {
            let f1 = (f0 + chunk).min(nfields);
            let cnt = f1 - f0;
            let src_chunk = &coeffs[f0 * nspec2..f1 * nspec2];
            let dst_chunk = &mut out_spec[f0 * nspec2..f1 * nspec2];
            if use_par && cnt > 1 {
                src_chunk
                    .par_chunks_exact(nspec2)
                    .zip(dst_chunk.par_chunks_exact_mut(nspec2))
                    .for_each(apply);
            } else {
                src_chunk
                    .chunks_exact(nspec2)
                    .zip(dst_chunk.chunks_exact_mut(nspec2))
                    .for_each(apply);
            }
            f0 = f1;
        }
        Ok(())
    }

    /// Fused grid-space LAM spectral filter (`grid -> FFT -> filter -> IFFT -> grid`)
    /// applying [`LamFilterKind`] directly in-place on `col_buf` per column without
    /// allocating full-3D intermediate spectral buffers.
    pub fn filter_grid_into<T: FullposFloat>(
        &self,
        values: &[T],
        nfields: usize,
        kind: &LamFilterKind,
        out_grid: &mut [T],
    ) -> Result<()> {
        let g = &self.geometry;
        let npts = g.npoints();
        if values.len() != nfields * npts || out_grid.len() != nfields * npts {
            return Err(FullposError::dim_mismatch(
                format!("{} LAM grid values", nfields * npts),
                format!("in={}, out={}", values.len(), out_grid.len()),
            ));
        }
        let weights = kind.build_weights(g)?;
        if nfields == 0 {
            return Ok(());
        }

        let filter_one = |scratch: &mut LamFieldScratch, src: &[T], dst: &mut [T]| -> Result<()> {
            scratch.ensure_for(self);
            self.forward_grid_to_cols(src, scratch)?;
            let ny = g.ny;
            let nm1 = g.nmsmax + 1;
            let inv_nxy = 1.0_f64 / ((g.nx * ny) as f64);

            // Apply elliptic truncation + filter weights directly IN-PLACE on `col_buf` per column
            // (zero `spec_tmp` allocation, zero extra scatter/gather pass).
            for m in 0..nm1 {
                let start = g.m_offsets[m];
                let end = start + g.m_counts[m];
                Self::filter_col_in_place(
                    g,
                    m,
                    &mut scratch.col_buf[m * ny..(m + 1) * ny],
                    &weights[start..end],
                    inv_nxy,
                );
            }
            self.inverse_cols_to_grid(scratch, dst)
        };

        let use_par = should_parallelize(nfields.saturating_mul(npts));
        let chunk = self.choose_field_chunk(nfields, 1);
        let mut seq_scratch = if !use_par {
            Some(LamFieldScratch::default())
        } else {
            None
        };
        let mut f0 = 0_usize;
        while f0 < nfields {
            let f1 = (f0 + chunk).min(nfields);
            let cnt = f1 - f0;
            let src_chunk = &values[f0 * npts..f1 * npts];
            let dst_chunk = &mut out_grid[f0 * npts..f1 * npts];
            if use_par && cnt > 1 {
                src_chunk
                    .par_chunks_exact(npts)
                    .zip(dst_chunk.par_chunks_exact_mut(npts))
                    .try_for_each_init(LamFieldScratch::default, |scratch, (src, dst)| {
                        filter_one(scratch, src, dst)
                    })?;
            } else if use_par && cnt == 1 {
                self.filter_grid_single_parallel(src_chunk, &weights, dst_chunk)?;
            } else {
                let scratch = seq_scratch.get_or_insert_with(LamFieldScratch::default);
                for (src, dst) in src_chunk
                    .chunks_exact(npts)
                    .zip(dst_chunk.chunks_exact_mut(npts))
                {
                    filter_one(scratch, src, dst)?;
                }
            }
            f0 = f1;
        }
        Ok(())
    }

    /// Single-field parallel fused grid-space LAM spectral filter.
    fn filter_grid_single_parallel<T: FullposFloat>(
        &self,
        values: &[T],
        weights: &[f64],
        out_grid: &mut [T],
    ) -> Result<()> {
        let g = &self.geometry;
        let mut col_buf = self.forward_single_parallel_to_cols(values)?;
        let ny = g.ny;
        let inv_nxy = 1.0_f64 / ((g.nx * ny) as f64);
        col_buf
            .par_chunks_exact_mut(ny)
            .enumerate()
            .for_each(|(m, col)| {
                let start = g.m_offsets[m];
                let end = start + g.m_counts[m];
                Self::filter_col_in_place(g, m, col, &weights[start..end], inv_nxy);
            });
        self.inverse_cols_single_parallel(&mut col_buf, out_grid)
    }
}

/// Bounded thread-safe LRU cache of [`LamSpectralPlan`] instances.
#[derive(Debug)]
pub struct LamSpectralPlanCache {
    pub(crate) cache: crate::ByteLruCache<LamSpectralPlanKey, LamSpectralPlan>,
}

impl Default for LamSpectralPlanCache {
    fn default() -> Self {
        Self::new_with_limits(
            fullpos_core::runtime_config::lam_plan_cache_size(),
            fullpos_core::runtime_config::spectral_cache_max_bytes(),
        )
    }
}

impl_plan_cache_common!(LamSpectralPlanCache, cache);

impl LamSpectralPlanCache {
    /// Retrieve a cached [`LamSpectralPlan`] (promoting it to MRU) or build it outside the
    /// cache lock on miss, evicting the least-recently-used entry at `max_entries` or `max_bytes`.
    pub fn get_or_build(
        &self,
        nx: usize,
        ny: usize,
        dx: f64,
        dy: f64,
        nmsmax: usize,
        nsmax: usize,
    ) -> Result<Arc<LamSpectralPlan>> {
        let key = LamSpectralPlanKey::from_params(nx, ny, dx, dy, nmsmax, nsmax);
        if let Some(plan) = self.cache.get_by(|k| *k == key) {
            return Ok(plan);
        }
        let plan = Arc::new(LamSpectralPlan::build(nx, ny, dx, dy, nmsmax, nsmax)?);
        let bytes = plan.estimated_bytes();
        Ok(self.cache.insert_or_get(key, plan, bytes, |a, b| a == b))
    }
}

static GLOBAL_LAM_CACHE: OnceLock<LamSpectralPlanCache> = OnceLock::new();

/// Access the process-wide [`LamSpectralPlanCache`].
pub fn global_lam_spectral_cache() -> &'static LamSpectralPlanCache {
    GLOBAL_LAM_CACHE.get_or_init(LamSpectralPlanCache::new)
}

#[inline]
pub(crate) fn try_global_lam_spectral_cache() -> Option<&'static LamSpectralPlanCache> {
    GLOBAL_LAM_CACHE.get()
}

/// Direct 2D LAM transform (`EDIR_TRANS`) via [`global_lam_spectral_cache`] and [`LamSpectralPlan::fit`].
#[allow(clippy::too_many_arguments)]
pub fn lam_fit<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    nx: usize,
    ny: usize,
    dx: f64,
    dy: f64,
    nmsmax: usize,
    nsmax: usize,
) -> Result<Vec<T>> {
    let plan = global_lam_spectral_cache().get_or_build(nx, ny, dx, dy, nmsmax, nsmax)?;
    plan.fit(values, nfields)
}

/// Inverse 2D LAM transform (`EINV_TRANS`) via [`global_lam_spectral_cache`] and [`LamSpectralPlan::synthesis`].
#[allow(clippy::too_many_arguments)]
pub fn lam_synthesis<T: FullposFloat>(
    coeffs: &[T],
    nfields: usize,
    nx: usize,
    ny: usize,
    dx: f64,
    dy: f64,
    nmsmax: usize,
    nsmax: usize,
) -> Result<Vec<T>> {
    let plan = global_lam_spectral_cache().get_or_build(nx, ny, dx, dy, nmsmax, nsmax)?;
    plan.synthesis(coeffs, nfields)
}

/// Spectral 2D LAM derivatives `(d/dx, d/dy)` via [`global_lam_spectral_cache`] and [`LamSpectralPlan::derivatives_spectral_into`].
#[allow(clippy::too_many_arguments)]
pub fn lam_derivatives_spectral<T: FullposFloat>(
    coeffs: &[T],
    nfields: usize,
    nx: usize,
    ny: usize,
    dx: f64,
    dy: f64,
    nmsmax: usize,
    nsmax: usize,
) -> Result<(Vec<T>, Vec<T>)> {
    let plan = global_lam_spectral_cache().get_or_build(nx, ny, dx, dy, nmsmax, nsmax)?;
    let nspec2 = plan.geometry.nspec2;
    let mut out_dx = vec![T::ZERO; nfields * nspec2];
    let mut out_dy = vec![T::ZERO; nfields * nspec2];
    plan.derivatives_spectral_into(coeffs, nfields, &mut out_dx, &mut out_dy)?;
    Ok((out_dx, out_dy))
}

/// Fused grid-space 2D LAM derivatives `(df/dx, df/dy)` via [`global_lam_spectral_cache`] and [`LamSpectralPlan::derivatives_grid_into`].
#[allow(clippy::too_many_arguments)]
pub fn lam_derivatives<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    nx: usize,
    ny: usize,
    dx: f64,
    dy: f64,
    nmsmax: usize,
    nsmax: usize,
) -> Result<(Vec<T>, Vec<T>)> {
    let plan = global_lam_spectral_cache().get_or_build(nx, ny, dx, dy, nmsmax, nsmax)?;
    let npts = plan.geometry.npoints();
    let mut out_dx = vec![T::ZERO; nfields * npts];
    let mut out_dy = vec![T::ZERO; nfields * npts];
    plan.derivatives_grid_into(values, nfields, &mut out_dx, &mut out_dy)?;
    Ok((out_dx, out_dy))
}

/// Convert spectral `(u, v)` to [`LamVorDivSpectral`] via [`global_lam_spectral_cache`] and [`LamSpectralPlan::uv_to_vordiv_spectral_into`].
#[allow(clippy::too_many_arguments)]
pub fn lam_uv_to_vordiv<T: FullposFloat>(
    u_spec: &[T],
    v_spec: &[T],
    nfields: usize,
    nx: usize,
    ny: usize,
    dx: f64,
    dy: f64,
    nmsmax: usize,
    nsmax: usize,
) -> Result<LamVorDivSpectral<T>> {
    let plan = global_lam_spectral_cache().get_or_build(nx, ny, dx, dy, nmsmax, nsmax)?;
    let nspec2 = plan.geometry.nspec2;
    let mut vorticity = vec![T::ZERO; nfields * nspec2];
    let mut divergence = vec![T::ZERO; nfields * nspec2];
    let mut mean_u = vec![0.0_f64; nfields];
    let mut mean_v = vec![0.0_f64; nfields];
    plan.uv_to_vordiv_spectral_into(
        u_spec,
        v_spec,
        nfields,
        &mut vorticity,
        &mut divergence,
        &mut mean_u,
        &mut mean_v,
    )?;
    Ok(LamVorDivSpectral {
        vorticity,
        divergence,
        mean_u,
        mean_v,
    })
}

/// Convert spectral `(vor_spec, div_spec)` to `(u_spec, v_spec)` via [`global_lam_spectral_cache`] and [`LamSpectralPlan::vordiv_to_uv_spectral_into`].
#[allow(clippy::too_many_arguments)]
pub fn lam_vordiv_to_uv<T: FullposFloat>(
    vor_spec: &[T],
    div_spec: &[T],
    nfields: usize,
    mean_u: Option<&[f64]>,
    mean_v: Option<&[f64]>,
    nx: usize,
    ny: usize,
    dx: f64,
    dy: f64,
    nmsmax: usize,
    nsmax: usize,
) -> Result<(Vec<T>, Vec<T>)> {
    let plan = global_lam_spectral_cache().get_or_build(nx, ny, dx, dy, nmsmax, nsmax)?;
    let nspec2 = plan.geometry.nspec2;
    let mut out_u = vec![T::ZERO; nfields * nspec2];
    let mut out_v = vec![T::ZERO; nfields * nspec2];
    plan.vordiv_to_uv_spectral_into(
        vor_spec, div_spec, nfields, mean_u, mean_v, &mut out_u, &mut out_v,
    )?;
    Ok((out_u, out_v))
}

/// Apply a fused grid-space LAM spectral filter via [`global_lam_spectral_cache`] and [`LamSpectralPlan::filter_grid_into`].
#[allow(clippy::too_many_arguments)]
pub fn lam_spectral_filter<T: FullposFloat>(
    values: &[T],
    nfields: usize,
    nx: usize,
    ny: usize,
    dx: f64,
    dy: f64,
    nmsmax: usize,
    nsmax: usize,
    kind: &LamFilterKind,
) -> Result<Vec<T>> {
    let plan = global_lam_spectral_cache().get_or_build(nx, ny, dx, dy, nmsmax, nsmax)?;
    let mut out = vec![T::ZERO; nfields * plan.geometry.npoints()];
    plan.filter_grid_into(values, nfields, kind, &mut out)?;
    Ok(out)
}

/// Apply a spectral-space LAM filter via [`global_lam_spectral_cache`] and [`LamSpectralPlan::filter_spectral_into`].
#[allow(clippy::too_many_arguments)]
pub fn lam_spectral_filter_coeffs<T: FullposFloat>(
    coeffs: &[T],
    nfields: usize,
    nx: usize,
    ny: usize,
    dx: f64,
    dy: f64,
    nmsmax: usize,
    nsmax: usize,
    kind: &LamFilterKind,
) -> Result<Vec<T>> {
    let plan = global_lam_spectral_cache().get_or_build(nx, ny, dx, dy, nmsmax, nsmax)?;
    let mut out = vec![T::ZERO; nfields * plan.geometry.nspec2];
    plan.filter_spectral_into(coeffs, nfields, kind, &mut out)?;
    Ok(out)
}

/// Compute exact Parseval L2 RMS, mean-square energy, domain mean, and max mode amplitude per field.
pub fn lam_spectral_norms<T: FullposFloat>(
    coeffs: &[T],
    nfields: usize,
    geom: &LamSpectralGeometry,
) -> Result<LamSpectralNorms> {
    let nspec2 = geom.nspec2;
    if coeffs.len() != nfields * nspec2 {
        return Err(FullposError::dim_mismatch(
            format!(
                "{} LAM spectral values ({nfields} x {nspec2})",
                nfields * nspec2
            ),
            format!("{} values", coeffs.len()),
        ));
    }
    if nfields == 0 {
        return Ok(LamSpectralNorms {
            nfields: 0,
            rms: Vec::new(),
            total_energy: Vec::new(),
            mean: Vec::new(),
            max_amp: Vec::new(),
        });
    }

    let compute_field = |src: &[T]| -> (f64, f64, f64, f64) {
        let mut energy = 0.0_f64;
        let mut max_amp2 = 0.0_f64;
        let mean = src[0].to_f64();
        for idx in 0..geom.n_modes {
            let re = src[2 * idx].to_f64();
            let im = if geom.mode_is_real[idx] {
                0.0_f64
            } else {
                src[2 * idx + 1].to_f64()
            };
            let mag2 = re * re + im * im;
            energy += geom.mode_weight[idx] * mag2;
            if mag2.is_nan() || mag2 > max_amp2 {
                max_amp2 = mag2;
            }
        }
        (
            crate::helmholtz::nonneg_sqrt_preserving_nan(energy),
            energy,
            mean,
            max_amp2.sqrt(),
        )
    };

    let use_par = nfields > 1
        && nfields.saturating_mul(nspec2) >= PAR_WORK_THRESHOLD
        && fullpos_core::active_rayon_threads() > 1;
    let per_field = nspec2.max(1).saturating_mul(core::mem::size_of::<f64>());
    let max_by_mem =
        (fullpos_core::runtime_config::fourier_scratch_bytes() / per_field.max(1)).max(1);
    let cap = fullpos_core::runtime_config::max_fields_per_chunk().max(1);
    let chunk = nfields.min(max_by_mem.min(cap)).max(1);

    let mut rms = Vec::with_capacity(nfields);
    let mut total_energy = Vec::with_capacity(nfields);
    let mut mean = Vec::with_capacity(nfields);
    let mut max_amp = Vec::with_capacity(nfields);
    let mut f0 = 0_usize;
    while f0 < nfields {
        let f1 = (f0 + chunk).min(nfields);
        let cnt = f1 - f0;
        let sub = &coeffs[f0 * nspec2..f1 * nspec2];
        let stats: Vec<(f64, f64, f64, f64)> = if use_par && cnt > 1 {
            sub.par_chunks_exact(nspec2).map(compute_field).collect()
        } else {
            sub.chunks_exact(nspec2).map(compute_field).collect()
        };
        for (r, e, m, ma) in stats {
            rms.push(r);
            total_energy.push(e);
            mean.push(m);
            max_amp.push(ma);
        }
        f0 = f1;
    }
    Ok(LamSpectralNorms {
        nfields,
        rms,
        total_energy,
        mean,
        max_amp,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max)
    }

    #[test]
    fn elliptic_truncation_mask_and_edge_cases() {
        // Classic Pythagorean triple on ellipse boundary (3/5)^2 + (4/5)^2 == 1
        assert!(lam_mode_in_ellipse(3, 4, 5, 5));
        assert!(lam_mode_in_ellipse(3, -4, 5, 5));
        assert!(!lam_mode_in_ellipse(4, 4, 5, 5));
        assert!(lam_mode_in_ellipse(5, 0, 5, 5));
        assert!(lam_mode_in_ellipse(0, 5, 5, 5));
        assert!(!lam_mode_in_ellipse(5, 1, 5, 5));

        // Edge cases: nmsmax == 0, nsmax == 0, both 0
        let g00 = LamSpectralGeometry::new(8, 8, 1000.0, 1000.0, 0, 0).unwrap();
        assert_eq!(g00.n_modes, 1);
        assert_eq!(g00.mode_index(0, 0), Some(0));
        assert_eq!(g00.mode_index(1, 0), None);
        assert_eq!(g00.mode_index(0, 1), None);

        let g0n = LamSpectralGeometry::new(8, 10, 1000.0, 1000.0, 0, 3).unwrap();
        assert_eq!(g0n.n_modes, 4); // n = 0, 1, 2, 3 on m = 0
        assert!(g0n.is_in_ellipse(0, -3));
        assert!(!g0n.is_in_ellipse(1, 0));

        let gm0 = LamSpectralGeometry::new(10, 8, 1000.0, 1000.0, 3, 0).unwrap();
        assert_eq!(gm0.n_modes, 4); // m = 0, 1, 2, 3 on n = 0
        assert!(gm0.is_in_ellipse(3, 0));
        assert!(!gm0.is_in_ellipse(0, 1));

        // Elliptic filter kills modes strictly outside the ellipse while preserving modes inside.
        let nx = 32;
        let ny = 24;
        let dx = 2500.0;
        let dy = 2500.0;
        let nmsmax = 8;
        let nsmax = 6;
        let plan = LamSpectralPlan::build(nx, ny, dx, dy, nmsmax, nsmax).unwrap();
        let exwn = plan.geometry.exwn;
        let eywn = plan.geometry.eywn;

        // Build field = inside-ellipse wave (m=4, n=3 -> (4/8)^2 + (3/6)^2 = 0.5 <= 1)
        //             + outside-ellipse wave (m=7, n=5 -> (7/8)^2 + (5/6)^2 = 1.46 > 1).
        let mut field_in = vec![0.0_f64; nx * ny];
        let mut inside_only = vec![0.0_f64; nx * ny];
        for j in 0..ny {
            let y = (j as f64) * dy;
            for i in 0..nx {
                let x = (i as f64) * dx;
                let w_in = 1.5 * (4.0 * exwn * x + 3.0 * eywn * y).cos()
                    - 0.7 * (2.0 * exwn * x - 4.0 * eywn * y).sin();
                let w_out = 2.3 * (7.0 * exwn * x + 5.0 * eywn * y).cos();
                inside_only[j * nx + i] = w_in;
                field_in[j * nx + i] = w_in + w_out;
            }
        }
        let filtered = plan.synthesis(&plan.fit(&field_in, 1).unwrap(), 1).unwrap();
        let err = max_abs_diff(&filtered, &inside_only);
        assert!(err < 1e-13, "elliptic truncation enforcement err={err:e}");
    }

    #[test]
    fn lam_fit_synthesis_roundtrip_even_odd_and_batched() {
        for &(nx, ny, nmsmax, nsmax, nfields) in &[
            (32_usize, 24_usize, 10_usize, 8_usize, 6_usize),
            (31, 25, 10, 8, 4),  // odd dimensions
            (16, 16, 8, 8, 1),   // full Nyquist even grid, single field
            (64, 64, 21, 21, 1), // large single field triggering parallel 1-field path
        ] {
            let dx = 5000.0;
            let dy = 4000.0;
            let plan = LamSpectralPlan::build(nx, ny, dx, dy, nmsmax, nsmax).unwrap();
            let g = &plan.geometry;
            let nspec2 = g.nspec2;

            // Construct exact band-limited spectra (respecting mode_is_real).
            let mut spec_in = vec![0.0_f64; nfields * nspec2];
            for f in 0..nfields {
                for idx in 0..g.n_modes {
                    let phase = ((idx * 17 + f * 31 + 3) as f64) * 0.37;
                    let decay = 1.0 / (1.0 + (g.mode_m[idx] as f64) + (g.mode_n[idx].abs() as f64));
                    spec_in[f * nspec2 + 2 * idx] = phase.sin() * decay;
                    spec_in[f * nspec2 + 2 * idx + 1] = if g.mode_is_real[idx] {
                        0.0
                    } else {
                        phase.cos() * decay
                    };
                }
            }

            let gp = plan.synthesis(&spec_in, nfields).unwrap();
            let spec_back = plan.fit(&gp, nfields).unwrap();
            let gp_back = plan.synthesis(&spec_back, nfields).unwrap();

            let s_err = max_abs_diff(&spec_in, &spec_back);
            let g_err = max_abs_diff(&gp, &gp_back);
            assert!(
                s_err < 1e-13,
                "({nx}x{ny}, M={nmsmax}, N={nsmax}, nf={nfields}): spec roundtrip={s_err:e}"
            );
            assert!(
                g_err < 1e-13,
                "({nx}x{ny}, M={nmsmax}, N={nsmax}, nf={nfields}): grid roundtrip={g_err:e}"
            );

            // Parseval energy identity: spectral total_energy == grid mean square.
            let norms = lam_spectral_norms(&spec_in, nfields, g).unwrap();
            let npts = g.npoints();
            for f in 0..nfields {
                let field = &gp[f * npts..(f + 1) * npts];
                let grid_ms: f64 = field.iter().map(|v| v * v).sum::<f64>() / (npts as f64);
                let grid_mean: f64 = field.iter().sum::<f64>() / (npts as f64);
                assert!(
                    (norms.total_energy[f] - grid_ms).abs() < 1e-13,
                    "Parseval mismatch: spec={}, grid={}",
                    norms.total_energy[f],
                    grid_ms
                );
                assert!(
                    (norms.rms[f] - grid_ms.sqrt()).abs() < 1e-13,
                    "RMS mismatch"
                );
                assert!((norms.mean[f] - grid_mean).abs() < 1e-13, "mean mismatch");
            }
        }
    }

    #[test]
    fn lam_analytic_derivatives_and_uv_vordiv_with_mean_wind() {
        let nx = 36;
        let ny = 30;
        let dx = 3000.0;
        let dy = 2500.0;
        let nmsmax = 10;
        let nsmax = 8;
        let nfields = 3;
        let plan = LamSpectralPlan::build(nx, ny, dx, dy, nmsmax, nsmax).unwrap();
        let g = &plan.geometry;
        let npts = g.npoints();

        // Analytic scalar field and exact (df/dx, df/dy)
        let kx1 = 2.0 * g.exwn;
        let ky1 = 3.0 * g.eywn;
        let kx2 = 4.0 * g.exwn;
        let ky2 = -2.0 * g.eywn;

        let mut f_grid = vec![0.0_f64; nfields * npts];
        let mut df_dx_ref = vec![0.0_f64; nfields * npts];
        let mut df_dy_ref = vec![0.0_f64; nfields * npts];

        let mut u_grid = vec![0.0_f64; nfields * npts];
        let mut v_grid = vec![0.0_f64; nfields * npts];
        let mut vor_ref = vec![0.0_f64; nfields * npts];
        let mut div_ref = vec![0.0_f64; nfields * npts];
        let mean_u_ref = [7.5_f64, -3.2_f64, 12.1_f64];
        let mean_v_ref = [-4.1_f64, 6.8_f64, 0.9_f64];

        for lev in 0..nfields {
            let a = 1.0 + 0.4 * (lev as f64);
            let b = -0.8 + 0.3 * (lev as f64);
            let c0 = 285.0 + 5.0 * (lev as f64);
            for j in 0..ny {
                let y = (j as f64) * dy;
                for i in 0..nx {
                    let x = (i as f64) * dx;
                    let p = lev * npts + j * nx + i;
                    let th1 = kx1 * x + ky1 * y;
                    let th2 = kx2 * x + ky2 * y;

                    f_grid[p] = c0 + a * th1.sin() + b * th2.cos();
                    df_dx_ref[p] = a * kx1 * th1.cos() - b * kx2 * th2.sin();
                    df_dy_ref[p] = a * ky1 * th1.cos() - b * ky2 * th2.sin();

                    // Analytic winds with non-zero domain mean (mean_u_ref, mean_v_ref)
                    let u = mean_u_ref[lev] + 3.0 * th1.cos() - 1.5 * th2.sin();
                    let v = mean_v_ref[lev] - 2.0 * th1.sin() + 2.5 * th2.cos();
                    let du_dx = -3.0 * kx1 * th1.sin() - 1.5 * kx2 * th2.cos();
                    let du_dy = -3.0 * ky1 * th1.sin() - 1.5 * ky2 * th2.cos();
                    let dv_dx = -2.0 * kx1 * th1.cos() - 2.5 * kx2 * th2.sin();
                    let dv_dy = -2.0 * ky1 * th1.cos() - 2.5 * ky2 * th2.sin();
                    u_grid[p] = u;
                    v_grid[p] = v;
                    vor_ref[p] = dv_dx - du_dy;
                    div_ref[p] = du_dx + dv_dy;
                }
            }
        }

        // 1. Fused grid derivatives vs analytic
        let (dx_got, dy_got) =
            lam_derivatives(&f_grid, nfields, nx, ny, dx, dy, nmsmax, nsmax).unwrap();
        let dx_scale = df_dx_ref.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
        let dy_scale = df_dy_ref.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
        assert!(
            max_abs_diff(&dx_got, &df_dx_ref) / dx_scale < 1e-13,
            "df/dx rel err={:e}",
            max_abs_diff(&dx_got, &df_dx_ref) / dx_scale
        );
        assert!(
            max_abs_diff(&dy_got, &df_dy_ref) / dy_scale < 1e-13,
            "df/dy rel err={:e}",
            max_abs_diff(&dy_got, &df_dy_ref) / dy_scale
        );

        // Spectral derivatives synthesized match fused grid derivatives identically
        let f_spec = lam_fit(&f_grid, nfields, nx, ny, dx, dy, nmsmax, nsmax).unwrap();
        let (dx_sp, dy_sp) =
            lam_derivatives_spectral(&f_spec, nfields, nx, ny, dx, dy, nmsmax, nsmax).unwrap();
        let dx_from_sp = lam_synthesis(&dx_sp, nfields, nx, ny, dx, dy, nmsmax, nsmax).unwrap();
        let dy_from_sp = lam_synthesis(&dy_sp, nfields, nx, ny, dx, dy, nmsmax, nsmax).unwrap();
        assert!(max_abs_diff(&dx_got, &dx_from_sp) < 1e-15);
        assert!(max_abs_diff(&dy_got, &dy_from_sp) < 1e-15);

        // 2. uv -> vordiv (EUVTVD) vs analytic & vordiv -> uv (EVDTUV) round-trip with mean wind
        let u_spec = lam_fit(&u_grid, nfields, nx, ny, dx, dy, nmsmax, nsmax).unwrap();
        let v_spec = lam_fit(&v_grid, nfields, nx, ny, dx, dy, nmsmax, nsmax).unwrap();
        let vd =
            lam_uv_to_vordiv(&u_spec, &v_spec, nfields, nx, ny, dx, dy, nmsmax, nsmax).unwrap();
        for lev in 0..nfields {
            assert!((vd.mean_u[lev] - mean_u_ref[lev]).abs() < 1e-13);
            assert!((vd.mean_v[lev] - mean_v_ref[lev]).abs() < 1e-13);
        }
        let vor_gp = lam_synthesis(&vd.vorticity, nfields, nx, ny, dx, dy, nmsmax, nsmax).unwrap();
        let div_gp = lam_synthesis(&vd.divergence, nfields, nx, ny, dx, dy, nmsmax, nsmax).unwrap();
        let v_scale = vor_ref.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
        let d_scale = div_ref.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
        assert!(max_abs_diff(&vor_gp, &vor_ref) / v_scale < 1e-13);
        assert!(max_abs_diff(&div_gp, &div_ref) / d_scale < 1e-13);

        let (u_back_sp, v_back_sp) = lam_vordiv_to_uv(
            &vd.vorticity,
            &vd.divergence,
            nfields,
            Some(&vd.mean_u),
            Some(&vd.mean_v),
            nx,
            ny,
            dx,
            dy,
            nmsmax,
            nsmax,
        )
        .unwrap();
        let u_back = lam_synthesis(&u_back_sp, nfields, nx, ny, dx, dy, nmsmax, nsmax).unwrap();
        let v_back = lam_synthesis(&v_back_sp, nfields, nx, ny, dx, dy, nmsmax, nsmax).unwrap();
        assert!(max_abs_diff(&u_back, &u_grid) < 1e-13);
        assert!(max_abs_diff(&v_back, &v_grid) < 1e-13);

        // 3. Fused LAM filter matches unfused fit -> filter_coeffs -> synthesis and preserves mean
        for kind in [
            LamFilterKind::Gaussian {
                cutoff: 0.7,
                exponent: 1.0,
            },
            LamFilterKind::Exponential {
                cutoff: 0.5,
                order: 4.0,
                strength: 12.0,
            },
        ] {
            let fused = lam_spectral_filter(&f_grid, nfields, nx, ny, dx, dy, nmsmax, nsmax, &kind)
                .unwrap();
            let sp_filt =
                lam_spectral_filter_coeffs(&f_spec, nfields, nx, ny, dx, dy, nmsmax, nsmax, &kind)
                    .unwrap();
            let unfused = lam_synthesis(&sp_filt, nfields, nx, ny, dx, dy, nmsmax, nsmax).unwrap();
            assert!(max_abs_diff(&fused, &unfused) < 1e-13);
            // Mean conserved identically (`w(0, 0) == 1.0`)
            for lev in 0..nfields {
                let m0: f64 =
                    f_grid[lev * npts..(lev + 1) * npts].iter().sum::<f64>() / (npts as f64);
                let m1: f64 =
                    fused[lev * npts..(lev + 1) * npts].iter().sum::<f64>() / (npts as f64);
                assert!(
                    (m0 - m1).abs() / m0.abs().max(1.0) < 1e-13,
                    "lev={lev}: m0={m0}, m1={m1}, rel_diff={:e}",
                    (m0 - m1).abs() / m0.abs().max(1.0)
                );
            }
        }

        // 4. Native f32 path check (fit, synthesis, uv <-> vordiv)
        let f_f32: Vec<f32> = f_grid.iter().map(|&v| v as f32).collect();
        let sp_f32 = lam_fit(&f_f32, nfields, nx, ny, dx, dy, nmsmax, nsmax).unwrap();
        let gp_f32 = lam_synthesis(&sp_f32, nfields, nx, ny, dx, dy, nmsmax, nsmax).unwrap();
        let max_f32_err = f_f32
            .iter()
            .zip(&gp_f32)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_f32_err < 1e-3, "f32 round-trip err={max_f32_err:e}");

        let u_f32: Vec<f32> = u_grid.iter().map(|&v| v as f32).collect();
        let v_f32: Vec<f32> = v_grid.iter().map(|&v| v as f32).collect();
        let u_sp32 = lam_fit(&u_f32, nfields, nx, ny, dx, dy, nmsmax, nsmax).unwrap();
        let v_sp32 = lam_fit(&v_f32, nfields, nx, ny, dx, dy, nmsmax, nsmax).unwrap();
        let vd32 =
            lam_uv_to_vordiv(&u_sp32, &v_sp32, nfields, nx, ny, dx, dy, nmsmax, nsmax).unwrap();
        let (ub32, vb32) = lam_vordiv_to_uv(
            &vd32.vorticity,
            &vd32.divergence,
            nfields,
            Some(&vd32.mean_u),
            Some(&vd32.mean_v),
            nx,
            ny,
            dx,
            dy,
            nmsmax,
            nsmax,
        )
        .unwrap();
        let ug32 = lam_synthesis(&ub32, nfields, nx, ny, dx, dy, nmsmax, nsmax).unwrap();
        let vg32 = lam_synthesis(&vb32, nfields, nx, ny, dx, dy, nmsmax, nsmax).unwrap();
        let uv32_err = u_f32
            .iter()
            .zip(&ug32)
            .chain(v_f32.iter().zip(&vg32))
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            uv32_err < 1e-4,
            "f32 uv<->vordiv round-trip err={uv32_err:e}"
        );
    }

    #[test]
    fn lam_single_field_parallel_paths_and_bounded_lru_cache() {
        // 128 x 128 = 16,384 == PAR_WORK_THRESHOLD -> exercises single-field parallel fit,
        // synthesis, fused derivatives, and in-place fused elliptic/Gaussian filter!
        let (nx, ny) = (128_usize, 128_usize);
        let (dx, dy) = (2500.0_f64, 2500.0_f64);
        let (nmsmax, nsmax) = (42_usize, 42_usize);
        let npts = nx * ny;
        assert!(npts >= PAR_WORK_THRESHOLD);

        let exwn = TWO_PI / ((nx as f64) * dx);
        let eywn = TWO_PI / ((ny as f64) * dy);
        let mut field = vec![0.0_f64; npts];
        let mut dx_ref = vec![0.0_f64; npts];
        let mut dy_ref = vec![0.0_f64; npts];
        for j in 0..ny {
            let y = (j as f64) * dy;
            for i in 0..nx {
                let x = (i as f64) * dx;
                let idx = j * nx + i;
                let a = 3.0 * exwn * x + 2.0 * eywn * y;
                let b = 5.0 * exwn * x - 4.0 * eywn * y;
                field[idx] = 10.0 + 2.5 * a.sin() - 1.4 * b.cos();
                dx_ref[idx] = 2.5 * (3.0 * exwn) * a.cos() + 1.4 * (5.0 * exwn) * b.sin();
                dy_ref[idx] = 2.5 * (2.0 * eywn) * a.cos() - 1.4 * (4.0 * eywn) * b.sin();
            }
        }

        let sp = lam_fit(&field, 1, nx, ny, dx, dy, nmsmax, nsmax).unwrap();
        let gp = lam_synthesis(&sp, 1, nx, ny, dx, dy, nmsmax, nsmax).unwrap();
        assert!(max_abs_diff(&gp, &field) < 1e-13);

        let (dx_got, dy_got) = lam_derivatives(&field, 1, nx, ny, dx, dy, nmsmax, nsmax).unwrap();
        let dx_scale = dx_ref.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
        let dy_scale = dy_ref.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);
        assert!(max_abs_diff(&dx_got, &dx_ref) / dx_scale < 1e-13);
        assert!(max_abs_diff(&dy_got, &dy_ref) / dy_scale < 1e-13);

        let kind = LamFilterKind::Gaussian {
            cutoff: 0.65,
            exponent: 1.5,
        };
        let fused = lam_spectral_filter(&field, 1, nx, ny, dx, dy, nmsmax, nsmax, &kind).unwrap();
        let sp_f =
            lam_spectral_filter_coeffs(&sp, 1, nx, ny, dx, dy, nmsmax, nsmax, &kind).unwrap();
        let unfused = lam_synthesis(&sp_f, 1, nx, ny, dx, dy, nmsmax, nsmax).unwrap();
        assert!(max_abs_diff(&fused, &unfused) < 1e-13);

        // Verify bounded LRU cache capacity and clear()
        let cache = LamSpectralPlanCache::with_capacity(2);
        let p1 = cache.get_or_build(16, 16, 1000.0, 1000.0, 5, 5).unwrap();
        let p1_hit = cache.get_or_build(16, 16, 1000.0, 1000.0, 5, 5).unwrap();
        assert!(Arc::ptr_eq(&p1, &p1_hit));
        let _ = cache.get_or_build(20, 20, 1000.0, 1000.0, 6, 6).unwrap();
        assert_eq!(cache.len(), 2);
        let _ = cache.get_or_build(24, 24, 1000.0, 1000.0, 7, 7).unwrap();
        assert_eq!(cache.len(), 2);
        cache.clear();
        assert!(cache.is_empty());
    }

    #[test]
    fn lam_cache_set_max_entries_evicts_lru() {
        let cache = LamSpectralPlanCache::with_capacity(4);
        let p1 = cache.get_or_build(16, 16, 1000.0, 1000.0, 5, 5).unwrap();
        let p2 = cache.get_or_build(20, 20, 1000.0, 1000.0, 6, 6).unwrap();
        let p3 = cache.get_or_build(24, 24, 1000.0, 1000.0, 7, 7).unwrap();
        assert_eq!(cache.len(), 3);
        let p1_hit = cache.get_or_build(16, 16, 1000.0, 1000.0, 5, 5).unwrap();
        assert!(Arc::ptr_eq(&p1, &p1_hit));

        cache.set_max_entries(2);
        assert_eq!(cache.len(), 2);
        let p3_hit = cache.get_or_build(24, 24, 1000.0, 1000.0, 7, 7).unwrap();
        assert!(Arc::ptr_eq(&p3, &p3_hit));
        let p2_rebuilt = cache.get_or_build(20, 20, 1000.0, 1000.0, 6, 6).unwrap();
        assert!(!Arc::ptr_eq(&p2, &p2_rebuilt));
    }

    #[test]
    fn lam_row_tile_invariance() {
        let (nx, ny) = (18_usize, 15_usize);
        let (nmsmax, nsmax) = (6_usize, 5_usize);
        let plan = LamSpectralPlan::build(nx, ny, 2000.0, 2000.0, nmsmax, nsmax).unwrap();
        let nspec2 = plan.geometry.nspec2;
        let nfld = 3_usize;
        let npts = nx * ny;
        let mut grid_in = vec![0.0_f64; nfld * npts];
        for (i, val) in grid_in.iter_mut().enumerate() {
            *val = ((i as f64) * 0.13).sin() + 0.4 * ((i as f64) * 0.29).cos();
        }

        let (ref_spec_single, ref_gp_single, ref_spec_batch, ref_gp_batch) =
            crate::with_runtime_config(
                |cfg| cfg.lam_row_tile = 4,
                || {
                    let s1 = plan.fit(&grid_in[..npts], 1).unwrap();
                    let g1 = plan.synthesis(&s1, 1).unwrap();
                    let sb = plan.fit(&grid_in, nfld).unwrap();
                    let gb = plan.synthesis(&sb, nfld).unwrap();
                    (s1, g1, sb, gb)
                },
            );

        for &tile in &[1_usize, 3, 7] {
            let (s1, g1, sb, gb) = crate::with_runtime_config(
                |cfg| cfg.lam_row_tile = tile,
                || {
                    let s1 = plan.fit(&grid_in[..npts], 1).unwrap();
                    let g1 = plan.synthesis(&s1, 1).unwrap();
                    let sb = plan.fit(&grid_in, nfld).unwrap();
                    let gb = plan.synthesis(&sb, nfld).unwrap();
                    (s1, g1, sb, gb)
                },
            );
            assert_eq!(s1.len(), nspec2);
            assert!(max_abs_diff(&s1, &ref_spec_single) < 1e-14, "tile={tile}");
            assert!(max_abs_diff(&g1, &ref_gp_single) < 1e-14, "tile={tile}");
            assert!(max_abs_diff(&sb, &ref_spec_batch) < 1e-14, "tile={tile}");
            assert!(max_abs_diff(&gb, &ref_gp_batch) < 1e-14, "tile={tile}");
        }
    }

    #[test]
    fn lam_choose_field_chunk_respects_runtime_config_and_batch_parity() {
        let (nx, ny) = (24_usize, 20_usize);
        let (nmsmax, nsmax) = (8_usize, 6_usize);
        let plan = LamSpectralPlan::build(nx, ny, 2500.0, 2500.0, nmsmax, nsmax).unwrap();
        let per_field = plan.fourier_bytes_per_field();

        crate::with_runtime_config(
            |cfg| {
                cfg.max_fields_per_chunk = 3;
                cfg.fourier_scratch_bytes = per_field * 64;
            },
            || {
                assert_eq!(plan.choose_field_chunk(20, 1), 3);
            },
        );

        crate::with_runtime_config(
            |cfg| {
                cfg.max_fields_per_chunk = 32;
                cfg.fourier_scratch_bytes = per_field * 4;
            },
            || {
                assert_eq!(plan.choose_field_chunk(20, 1), 4);
                assert_eq!(plan.choose_field_chunk(20, 2), 2);
            },
        );

        let nfld = 9_usize;
        let npts = nx * ny;
        let grid_in: Vec<f64> = (0..nfld * npts)
            .map(|i| ((i as f64) * 0.11).sin() + 0.3 * ((i as f64) * 0.19).cos())
            .collect();
        let (ref_spec, ref_gp, ref_dx, ref_dy) = crate::with_runtime_config(
            |cfg| {
                cfg.max_fields_per_chunk = 32;
                cfg.fourier_scratch_bytes = 256 * 1024 * 1024;
            },
            || {
                let s = plan.fit(&grid_in, nfld).unwrap();
                let g = plan.synthesis(&s, nfld).unwrap();
                let mut dx = vec![0.0_f64; nfld * npts];
                let mut dy = vec![0.0_f64; nfld * npts];
                plan.derivatives_grid_into(&grid_in, nfld, &mut dx, &mut dy)
                    .unwrap();
                (s, g, dx, dy)
            },
        );
        let (chk_spec, chk_gp, chk_dx, chk_dy) = crate::with_runtime_config(
            |cfg| {
                cfg.max_fields_per_chunk = 2;
                cfg.fourier_scratch_bytes = per_field;
            },
            || {
                let s = plan.fit(&grid_in, nfld).unwrap();
                let g = plan.synthesis(&s, nfld).unwrap();
                let mut dx = vec![0.0_f64; nfld * npts];
                let mut dy = vec![0.0_f64; nfld * npts];
                plan.derivatives_grid_into(&grid_in, nfld, &mut dx, &mut dy)
                    .unwrap();
                (s, g, dx, dy)
            },
        );
        assert!(max_abs_diff(&ref_spec, &chk_spec) < 1e-13);
        assert!(max_abs_diff(&ref_gp, &chk_gp) < 1e-13);
        assert!(max_abs_diff(&ref_dx, &chk_dx) < 1e-13);
        assert!(max_abs_diff(&ref_dy, &chk_dy) < 1e-13);
    }

    #[test]
    fn lam_degenerate_axis_1x1_and_1d_slices_f32_f64() {
        for (nx, ny) in [(1_usize, 1_usize), (1, 12), (12, 1)] {
            let npts = nx * ny;
            let plan = LamSpectralPlan::build(nx, ny, 2000.0, 2000.0, nx / 2, ny / 2).unwrap();
            let f64_in: Vec<f64> = (0..npts).map(|k| 275.0 + 0.5 * k as f64).collect();
            let sp64 = plan.fit(&f64_in, 1).unwrap();
            let gp64 = plan.synthesis(&sp64, 1).unwrap();
            assert!(max_abs_diff(&gp64, &f64_in) < 1e-12, "({nx}x{ny})");

            let f32_in: Vec<f32> = f64_in.iter().map(|&v| v as f32).collect();
            let sp32 = plan.fit(&f32_in, 1).unwrap();
            let gp32 = plan.synthesis(&sp32, 1).unwrap();
            let err32 = f32_in
                .iter()
                .zip(&gp32)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f32, f32::max);
            assert!(err32 < 1e-4, "({nx}x{ny}) f32 err={err32:e}");
        }
    }

    #[test]
    fn lam_spectral_norms_propagates_nan() {
        let geom = LamSpectralGeometry::new(16, 16, 10_000.0, 10_000.0, 4, 4).unwrap();
        let nspec2 = geom.nspec2;
        let mut coeffs = vec![0.0_f64; 2 * nspec2];
        coeffs[0] = 3.0_f64;
        coeffs[nspec2] = 1.0_f64;
        // Contaminate a non-(0, 0) mode in field 1
        coeffs[nspec2 + 2] = f64::NAN;
        let norms = lam_spectral_norms(&coeffs, 2, &geom).unwrap();
        assert!((norms.rms[0] - 3.0_f64).abs() < 1e-13);
        assert!(norms.rms[1].is_nan());
        assert!(norms.total_energy[1].is_nan());
        assert!(norms.max_amp[1].is_nan());
        assert!((norms.mean[1] - 1.0_f64).abs() < 1e-13);
    }
}
