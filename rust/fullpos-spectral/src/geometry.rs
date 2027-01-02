//! ECMWF `ecTrans` spectral geometry, wavenumber packing, and spectral derivative/wind factors
//! (`SETUP_GEOM`, `PRE_SULEG`, `VDTUV`, `UVTVD`, `SPNSDE`, `FSC`, `LDFOU2`).
//!
//! Reference upstream routines:
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/setup_geom_mod.F90`
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/pre_suleg_mod.F90`
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/vdtuv_mod.F90`
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/uvtvd_mod.F90`
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/spnsde_mod.F90`
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/fsc_mod.F90`
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/ldfou2_mod.F90`

use fullpos_core::constants::RA;
use fullpos_core::{nspec2_for_truncation, FullposError, GaussianGridSpec, Result};

use crate::gauss::{sugaw, GaussianQuadrature};

/// Precomputed spectral indexing and recurrence factors for triangular truncation `T`.
#[derive(Debug, Clone)]
pub struct SpectralGeometry {
    /// Target/source global Gaussian grid descriptor.
    pub grid: GaussianGridSpec,
    /// Triangular spectral truncation (`NSMAX = T`).
    pub trunc: usize,
    /// Real spectral coefficient count `(T + 1) * (T + 2)` (`NSPEC2`, `n = m..=T`).
    pub nspec2: usize,
    /// Extended real spectral count `(T + 1) * (T + 4)` (`n = m..=T+1`, used by `VDTUV`/`UVTVD`/`SPNSDE`).
    pub nspec2_ext: usize,
    /// Starting real-element offset for each zonal wavenumber `m = 0..=trunc` in `nspec2`.
    pub m_offsets: Vec<usize>,
    /// Starting real-element offset for each zonal wavenumber `m = 0..=trunc` in `nspec2_ext`.
    pub m_offsets_ext: Vec<usize>,
    /// Maximum zonal wavenumber active on each northern-hemisphere latitude ring (`G%NMEN(1:NDGNH)`).
    pub ring_max_m: Vec<usize>,
    /// Maximum zonal wavenumber active on each global latitude ring (`G%NMEN(1:NDGL)`).
    pub nmen: Vec<usize>,
    /// Number of active northern-hemisphere latitude rings per wavenumber `m = 0..=trunc` (`G%NDGLU`).
    pub ndglu: Vec<usize>,
    /// 0-based starting northern-hemisphere latitude index per wavenumber `m` (`ISL - 1 = NDGNH - NDGLU(m)`).
    pub lat_starts: Vec<usize>,
    /// `1 / (RA * cos(lat))` per global latitude ring (`F%RACTHE`).
    pub racthe: Vec<f64>,
    /// Laplacian eigenvalues `-n * (n + 1) / RA^2` (`RLAPDI`, `n = 0..=trunc + 2`).
    pub rlapdi: Vec<f64>,
    /// Inverse Laplacian eigenvalues `-RA^2 / (n * (n + 1))` (`RLAPIN`, `0.0` at `n = 0`, `n = 0..=trunc + 2`).
    pub rlapin: Vec<f64>,
    /// Flattened `REPSNM(m, n)` table for `m = 0..=trunc`, `n = m..=trunc + 2`.
    repsnm: Vec<f64>,
    /// Starting index into `repsnm` for each wavenumber `m = 0..=trunc`.
    repsnm_offsets: Vec<usize>,
}

impl SpectralGeometry {
    /// Validate `grid` and `trunc` and construct [`SpectralGeometry`].
    pub fn build(grid: GaussianGridSpec, trunc: usize) -> Result<Self> {
        grid.validate_spectral_truncation(trunc)?;
        let quad = sugaw(grid.nlat)?;
        Self::build_with_quad(grid, trunc, &quad)
    }

    /// Construct [`SpectralGeometry`] reusing a precomputed [`GaussianQuadrature`].
    pub fn build_with_quad(
        grid: GaussianGridSpec,
        trunc: usize,
        quad: &GaussianQuadrature,
    ) -> Result<Self> {
        grid.validate_spectral_truncation(trunc)?;
        if quad.nlat != grid.nlat {
            return Err(FullposError::dim_mismatch(
                format!("quadrature with {} latitudes", grid.nlat),
                format!("quadrature with {} latitudes", quad.nlat),
            ));
        }

        let nspec2 = nspec2_for_truncation(trunc)?;
        let nspec2_ext = (trunc + 1).checked_mul(trunc + 4).ok_or_else(|| {
            FullposError::InvalidArgument(format!("T{trunc} overflows nspec2_ext"))
        })?;

        let mut m_offsets = Vec::with_capacity(trunc + 1);
        let mut m_offsets_ext = Vec::with_capacity(trunc + 1);
        let mut off = 0_usize;
        let mut off_ext = 0_usize;
        for m in 0..=trunc {
            m_offsets.push(off);
            m_offsets_ext.push(off_ext);
            off += (trunc + 1 - m) * 2;
            off_ext += (trunc + 2 - m) * 2;
        }
        debug_assert_eq!(off, nspec2);
        debug_assert_eq!(off_ext, nspec2_ext);

        let ndgl = grid.nlat;
        let ndgnh = ndgl / 2;
        let nsmax = trunc;
        let nsmaxlin = ndgl - 1;
        let mut nmen = vec![0_usize; ndgl];

        // Exact NMEN(jgl) rules from setup_geom_mod.F90 lines 44-78.
        if nsmax >= nsmaxlin || !grid.is_reduced {
            // Linear or full grid.
            for jgl in 0..ndgl {
                nmen[jgl] = nsmax.min(grid.nloen[jgl].saturating_sub(1) / 2);
            }
        } else if nsmax >= (ndgl * 2) / 3 - 1 {
            // Quadratic reduced grid: note exact Fortran integer division `3*(NSMAXLIN-NSMAX)/NDGL`.
            let q_factor = ((3 * (nsmaxlin - nsmax)) / ndgl) as f64;
            let eval_quad = |jgl: usize| -> usize {
                let zsqm2 = q_factor * quad.r1mu2[jgl];
                (((grid.nloen[jgl] - 1) as f64) / (2.0_f64 + zsqm2)) as usize
            };
            nmen[0] = nsmax.min(eval_quad(0));
            for jgl in 1..ndgnh {
                nmen[jgl] = nsmax.min(nmen[jgl - 1].max(eval_quad(jgl)));
            }
            nmen[ndgl - 1] = nsmax.min(eval_quad(ndgl - 1));
            for jgl in (ndgnh..ndgl - 1).rev() {
                nmen[jgl] = nsmax.min(nmen[jgl + 1].max(eval_quad(jgl)));
            }
        } else {
            // Cubic reduced grid (e.g. ECMWF TCo octahedral grids).
            let eval_cubic = |jgl: usize| -> usize {
                let zsqm2 = quad.r1mu2[jgl];
                let raw = (((grid.nloen[jgl] - 1) as f64) / (2.0_f64 + zsqm2)) as isize - 1;
                raw.max(0) as usize
            };
            nmen[0] = nsmax.min(eval_cubic(0));
            for jgl in 1..ndgnh {
                nmen[jgl] = nsmax.min(nmen[jgl - 1].max(eval_cubic(jgl)));
            }
            nmen[ndgl - 1] = nsmax.min(eval_cubic(ndgl - 1));
            for jgl in (ndgnh..ndgl - 1).rev() {
                nmen[jgl] = nsmax.min(nmen[jgl + 1].max(eval_cubic(jgl)));
            }
        }

        let ring_max_m = nmen[..ndgnh].to_vec();

        // Count active northern-hemisphere rings per zonal wavenumber (setup_geom_mod.F90 lines 88-97).
        let mut ndglu = vec![0_usize; nsmax + 1];
        let mut lat_starts = vec![0_usize; nsmax + 1];
        for m in 0..=nsmax {
            let count = (0..ndgnh).filter(|&jgl| m <= nmen[jgl]).count();
            ndglu[m] = count;
            lat_starts[m] = ndgnh.saturating_sub(count);
        }

        // Laplacian eigenvalues RLAPDI / RLAPIN (pre_suleg_mod.F90 lines 60-65).
        let ra2 = RA * RA;
        let mut rlapdi = vec![0.0_f64; nsmax + 3];
        let mut rlapin = vec![0.0_f64; nsmax + 3];
        for n in 1..=(nsmax + 2) {
            let nn1 = (n as f64) * ((n + 1) as f64);
            rlapdi[n] = -nn1 / ra2;
            rlapin[n] = -ra2 / nn1;
        }

        // Recurrence coefficients REPSNM(m, n) = sqrt((n^2 - m^2) / (4*n^2 - 1)) for n = m..=nsmax+2.
        let mut repsnm_offsets = Vec::with_capacity(nsmax + 1);
        let mut total_eps = 0_usize;
        for m in 0..=nsmax {
            repsnm_offsets.push(total_eps);
            total_eps += nsmax + 3 - m;
        }
        let mut repsnm = Vec::with_capacity(total_eps);
        for m in 0..=nsmax {
            let mf = m as f64;
            let m2 = mf * mf;
            for n in m..=(nsmax + 2) {
                if n == m {
                    repsnm.push(0.0_f64);
                } else {
                    let nf = n as f64;
                    let n2 = nf * nf;
                    repsnm.push(((n2 - m2) / (4.0_f64 * n2 - 1.0_f64)).sqrt());
                }
            }
        }

        Ok(Self {
            grid,
            trunc,
            nspec2,
            nspec2_ext,
            m_offsets,
            m_offsets_ext,
            ring_max_m,
            nmen,
            ndglu,
            lat_starts,
            racthe: quad.racthe.clone(),
            rlapdi,
            rlapin,
            repsnm,
            repsnm_offsets,
        })
    }

    /// Return `\varepsilon_n^m = sqrt((n^2 - m^2) / (4*n^2 - 1))` (`0.0` for `n <= m`).
    #[inline]
    pub fn epsnm(&self, m: usize, n: usize) -> f64 {
        if n <= m {
            return 0.0_f64;
        }
        debug_assert!(m <= self.trunc && n <= self.trunc + 2);
        self.repsnm[self.repsnm_offsets[m] + (n - m)]
    }

    /// Return the index of the real part of `(m, n)` in the standard `nspec2` spectral array.
    #[inline]
    pub fn spec_index(&self, m: usize, n: usize) -> usize {
        debug_assert!(m <= self.trunc && n >= m && n <= self.trunc);
        self.m_offsets[m] + 2 * (n - m)
    }

    /// Return the index of the real part of `(m, n)` in the extended `nspec2_ext` spectral array.
    #[inline]
    pub fn spec_ext_index(&self, m: usize, n: usize) -> usize {
        debug_assert!(m <= self.trunc && n >= m && n <= self.trunc + 1);
        self.m_offsets_ext[m] + 2 * (n - m)
    }
}

/// Convert spectral vorticity & divergence (`VOR`, `DIV`) to spectral wind components (`U`, `V`)
/// for a single zonal wavenumber `m` and degrees `n = m..=max_n`, given precomputed `rlapin`
/// and per-`m` `repsnm_m` (`n = m..=trunc + 2`), matching ECMWF `VDTUV` bit-for-bit.
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn vdtuv_m_tables(
    trunc: usize,
    rlapin: &[f64],
    repsnm_m: &[f64],
    m: usize,
    vor_m: &[f64],
    div_m: &[f64],
    u_m: &mut [f64],
    v_m: &mut [f64],
    max_n: usize,
) {
    let mf = m as f64;
    let epsnm = |n: usize| -> f64 {
        if n <= m {
            0.0_f64
        } else {
            repsnm_m[n - m]
        }
    };

    let vor_hat = |n: usize| -> (f64, f64) {
        if n < m || n > trunc {
            (0.0_f64, 0.0_f64)
        } else {
            let lap = rlapin[n];
            let idx = 2 * (n - m);
            if m == 0 {
                (lap * vor_m[idx], 0.0_f64)
            } else {
                (lap * vor_m[idx], lap * vor_m[idx + 1])
            }
        }
    };
    let div_hat = |n: usize| -> (f64, f64) {
        if n < m || n > trunc {
            (0.0_f64, 0.0_f64)
        } else {
            let lap = rlapin[n];
            let idx = 2 * (n - m);
            if m == 0 {
                (lap * div_m[idx], 0.0_f64)
            } else {
                (lap * div_m[idx], lap * div_m[idx + 1])
            }
        }
    };

    for n in m..=max_n {
        let out_idx = 2 * (n - m);
        let eps_n = epsnm(n);
        let eps_np1 = epsnm(n + 1);
        let nm1 = (n as f64) - 1.0_f64;
        let np2 = (n as f64) + 2.0_f64;

        let (v_nm1_r, v_nm1_i) = if n > m {
            vor_hat(n - 1)
        } else {
            (0.0_f64, 0.0_f64)
        };
        let (v_np1_r, v_np1_i) = vor_hat(n + 1);
        let (d_nm1_r, d_nm1_i) = if n > m {
            div_hat(n - 1)
        } else {
            (0.0_f64, 0.0_f64)
        };
        let (d_np1_r, d_np1_i) = div_hat(n + 1);

        if m == 0 {
            u_m[out_idx] = nm1 * eps_n * v_nm1_r - np2 * eps_np1 * v_np1_r;
            u_m[out_idx + 1] = 0.0_f64;
            v_m[out_idx] = -nm1 * eps_n * d_nm1_r + np2 * eps_np1 * d_np1_r;
            v_m[out_idx + 1] = 0.0_f64;
        } else {
            let (v_n_r, v_n_i) = vor_hat(n);
            let (d_n_r, d_n_i) = div_hat(n);
            u_m[out_idx] = -mf * d_n_i + nm1 * eps_n * v_nm1_r - np2 * eps_np1 * v_np1_r;
            u_m[out_idx + 1] = mf * d_n_r + nm1 * eps_n * v_nm1_i - np2 * eps_np1 * v_np1_i;
            v_m[out_idx] = -mf * v_n_i - nm1 * eps_n * d_nm1_r + np2 * eps_np1 * d_np1_r;
            v_m[out_idx + 1] = mf * v_n_r - nm1 * eps_n * d_nm1_i + np2 * eps_np1 * d_np1_i;
        }
    }
}

/// Convert spectral vorticity & divergence (`VOR`, `DIV`) to spectral wind components (`U`, `V`)
/// for a single zonal wavenumber `m` and degrees `n = m..=max_n`, matching ECMWF `VDTUV`.
///
/// `vor_m` and `div_m` contain interleaved `(re, im)` pairs for `n = m..=geom.trunc`.
/// `u_m` and `v_m` receive interleaved `(re, im)` pairs for `n = m..=max_n` (`max_n` is `trunc + 1`
/// for full exact `ecTrans` synthesis, or `trunc` for truncated buffers).
#[inline]
pub(crate) fn vdtuv_m(
    geom: &SpectralGeometry,
    m: usize,
    vor_m: &[f64],
    div_m: &[f64],
    u_m: &mut [f64],
    v_m: &mut [f64],
    max_n: usize,
) {
    let off = geom.repsnm_offsets[m];
    let len = geom.trunc + 3 - m;
    vdtuv_m_tables(
        geom.trunc,
        &geom.rlapin,
        &geom.repsnm[off..off + len],
        m,
        vor_m,
        div_m,
        u_m,
        v_m,
        max_n,
    );
}

/// Convert spectral vorticity & divergence (`VOR`, `DIV`) to spectral wind components (`U`, `V`)
/// following ECMWF `ecTrans` `VDTUV`.
///
/// Accepts `vor` and `div` of length `nfld * geom.nspec2`. `u_spec` and `v_spec` may have length
/// `nfld * geom.nspec2_ext` (full `n = m..=trunc+1`, required for exact inverse synthesis) or
/// `nfld * geom.nspec2` (truncated to `n = m..=trunc`).
pub fn vdtuv(
    geom: &SpectralGeometry,
    vor: &[f64],
    div: &[f64],
    u_spec: &mut [f64],
    v_spec: &mut [f64],
) -> Result<()> {
    if vor.len() != div.len() || vor.len() % geom.nspec2 != 0 {
        return Err(FullposError::dim_mismatch(
            format!("multiple of {} spectral values", geom.nspec2),
            format!("vor={}, div={}", vor.len(), div.len()),
        ));
    }
    let nfld = vor.len() / geom.nspec2;
    let extended =
        if u_spec.len() == nfld * geom.nspec2_ext && v_spec.len() == nfld * geom.nspec2_ext {
            true
        } else if u_spec.len() == nfld * geom.nspec2 && v_spec.len() == nfld * geom.nspec2 {
            false
        } else {
            return Err(FullposError::dim_mismatch(
                format!(
                    "{} (extended) or {} (standard) output spectral values",
                    nfld * geom.nspec2_ext,
                    nfld * geom.nspec2
                ),
                format!("u_spec={}, v_spec={}", u_spec.len(), v_spec.len()),
            ));
        };

    let out_stride = if extended {
        geom.nspec2_ext
    } else {
        geom.nspec2
    };
    let max_n = if extended { geom.trunc + 1 } else { geom.trunc };
    let out_offsets = if extended {
        &geom.m_offsets_ext
    } else {
        &geom.m_offsets
    };

    for f in 0..nfld {
        let in_base = f * geom.nspec2;
        let out_base = f * out_stride;
        for m in 0..=geom.trunc {
            let in_off = in_base + geom.m_offsets[m];
            let in_len = 2 * (geom.trunc + 1 - m);
            let out_off = out_base + out_offsets[m];
            let out_len = 2 * (max_n + 1 - m);
            vdtuv_m(
                geom,
                m,
                &vor[in_off..in_off + in_len],
                &div[in_off..in_off + in_len],
                &mut u_spec[out_off..out_off + out_len],
                &mut v_spec[out_off..out_off + out_len],
                max_n,
            );
        }
    }

    Ok(())
}

/// Convert spectral wind components (`U`, `V`) for wavenumber `m` (with degrees `n = m..=in_max_n`)
/// to spectral vorticity (when `vor_m` is `Some`) and divergence (`n = m..=geom.trunc`),
/// matching ECMWF `UVTVD` + `UPDSP`.
#[inline]
pub(crate) fn uvtvd_m(
    geom: &SpectralGeometry,
    m: usize,
    u_m: &[f64],
    v_m: &[f64],
    in_max_n: usize,
    vor_m: Option<&mut [f64]>,
    div_m: &mut [f64],
) {
    let trunc = geom.trunc;
    let mf = m as f64;

    let get_uv = |arr: &[f64], n: usize| -> (f64, f64) {
        if n < m || n > in_max_n {
            (0.0_f64, 0.0_f64)
        } else {
            let idx = 2 * (n - m);
            if m == 0 {
                (arr[idx], 0.0_f64)
            } else {
                (arr[idx], arr[idx + 1])
            }
        }
    };

    if let Some(vor_m) = vor_m {
        for n in m..=trunc {
            let out_idx = 2 * (n - m);
            if m == 0 && n == 0 {
                vor_m[0] = 0.0_f64;
                vor_m[1] = 0.0_f64;
                div_m[0] = 0.0_f64;
                div_m[1] = 0.0_f64;
                continue;
            }
            let nf = n as f64;
            let np1 = (n + 1) as f64;
            let eps_n = geom.epsnm(m, n);
            let eps_np1 = geom.epsnm(m, n + 1);

            let (u_nm1_r, u_nm1_i) = if n > m {
                get_uv(u_m, n - 1)
            } else {
                (0.0_f64, 0.0_f64)
            };
            let (u_np1_r, u_np1_i) = get_uv(u_m, n + 1);
            let (v_nm1_r, v_nm1_i) = if n > m {
                get_uv(v_m, n - 1)
            } else {
                (0.0_f64, 0.0_f64)
            };
            let (v_np1_r, v_np1_i) = get_uv(v_m, n + 1);

            if m == 0 {
                vor_m[out_idx] = -nf * eps_np1 * u_np1_r + np1 * eps_n * u_nm1_r;
                vor_m[out_idx + 1] = 0.0_f64;
                div_m[out_idx] = nf * eps_np1 * v_np1_r - np1 * eps_n * v_nm1_r;
                div_m[out_idx + 1] = 0.0_f64;
            } else {
                let (u_n_r, u_n_i) = get_uv(u_m, n);
                let (v_n_r, v_n_i) = get_uv(v_m, n);
                vor_m[out_idx] = -mf * v_n_i - nf * eps_np1 * u_np1_r + np1 * eps_n * u_nm1_r;
                vor_m[out_idx + 1] = mf * v_n_r - nf * eps_np1 * u_np1_i + np1 * eps_n * u_nm1_i;
                div_m[out_idx] = -mf * u_n_i + nf * eps_np1 * v_np1_r - np1 * eps_n * v_nm1_r;
                div_m[out_idx + 1] = mf * u_n_r + nf * eps_np1 * v_np1_i - np1 * eps_n * v_nm1_i;
            }
        }
    } else {
        for n in m..=trunc {
            let out_idx = 2 * (n - m);
            if m == 0 && n == 0 {
                div_m[0] = 0.0_f64;
                div_m[1] = 0.0_f64;
                continue;
            }
            let nf = n as f64;
            let np1 = (n + 1) as f64;
            let eps_n = geom.epsnm(m, n);
            let eps_np1 = geom.epsnm(m, n + 1);

            let (v_nm1_r, v_nm1_i) = if n > m {
                get_uv(v_m, n - 1)
            } else {
                (0.0_f64, 0.0_f64)
            };
            let (v_np1_r, v_np1_i) = get_uv(v_m, n + 1);

            if m == 0 {
                div_m[out_idx] = nf * eps_np1 * v_np1_r - np1 * eps_n * v_nm1_r;
                div_m[out_idx + 1] = 0.0_f64;
            } else {
                let (u_n_r, u_n_i) = get_uv(u_m, n);
                div_m[out_idx] = -mf * u_n_i + nf * eps_np1 * v_np1_r - np1 * eps_n * v_nm1_r;
                div_m[out_idx + 1] = mf * u_n_r + nf * eps_np1 * v_np1_i - np1 * eps_n * v_nm1_i;
            }
        }
    }
}

/// Convert spectral wind components (`U`, `V`) to spectral vorticity & divergence (`VOR`, `DIV`)
/// following ECMWF `ecTrans` `UVTVD`.
///
/// Accepts `u_spec` and `v_spec` of length `nfld * geom.nspec2_ext` (`n = m..=trunc+1`) or
/// `nfld * geom.nspec2` (`n = m..=trunc`), and writes `vor` and `div` of length `nfld * geom.nspec2`.
pub fn uvtvd(
    geom: &SpectralGeometry,
    u_spec: &[f64],
    v_spec: &[f64],
    vor: &mut [f64],
    div: &mut [f64],
) -> Result<()> {
    if vor.len() != div.len() || vor.len() % geom.nspec2 != 0 {
        return Err(FullposError::dim_mismatch(
            format!("multiple of {} output spectral values", geom.nspec2),
            format!("vor={}, div={}", vor.len(), div.len()),
        ));
    }
    let nfld = vor.len() / geom.nspec2;
    let extended =
        if u_spec.len() == nfld * geom.nspec2_ext && v_spec.len() == nfld * geom.nspec2_ext {
            true
        } else if u_spec.len() == nfld * geom.nspec2 && v_spec.len() == nfld * geom.nspec2 {
            false
        } else {
            return Err(FullposError::dim_mismatch(
                format!(
                    "{} (extended) or {} (standard) input wind spectral values",
                    nfld * geom.nspec2_ext,
                    nfld * geom.nspec2
                ),
                format!("u_spec={}, v_spec={}", u_spec.len(), v_spec.len()),
            ));
        };

    let in_stride = if extended {
        geom.nspec2_ext
    } else {
        geom.nspec2
    };
    let in_max_n = if extended { geom.trunc + 1 } else { geom.trunc };
    let in_offsets = if extended {
        &geom.m_offsets_ext
    } else {
        &geom.m_offsets
    };

    for f in 0..nfld {
        let in_base = f * in_stride;
        let out_base = f * geom.nspec2;
        for m in 0..=geom.trunc {
            let in_off = in_base + in_offsets[m];
            let in_len = 2 * (in_max_n + 1 - m);
            let out_off = out_base + geom.m_offsets[m];
            let out_len = 2 * (geom.trunc + 1 - m);
            uvtvd_m(
                geom,
                m,
                &u_spec[in_off..in_off + in_len],
                &v_spec[in_off..in_off + in_len],
                in_max_n,
                Some(&mut vor[out_off..out_off + out_len]),
                &mut div[out_off..out_off + out_len],
            );
        }
    }

    Ok(())
}

/// Compute spectral north-south derivative `cos(lat) * d/d(lat)` for a single wavenumber `m`
/// and degrees `n = m..=max_n`, matching ECMWF `SPNSDE`.
#[inline]
pub(crate) fn spnsde_m(
    geom: &SpectralGeometry,
    m: usize,
    spec_m: &[f64],
    spec_ns_m: &mut [f64],
    max_n: usize,
) {
    let trunc = geom.trunc;

    let get_s = |n: usize| -> (f64, f64) {
        if n < m || n > trunc {
            (0.0_f64, 0.0_f64)
        } else {
            let idx = 2 * (n - m);
            if m == 0 {
                (spec_m[idx], 0.0_f64)
            } else {
                (spec_m[idx], spec_m[idx + 1])
            }
        }
    };

    for n in m..=max_n {
        let out_idx = 2 * (n - m);
        let nm1 = (n as f64) - 1.0_f64;
        let np2 = (n as f64) + 2.0_f64;
        let eps_n = geom.epsnm(m, n);
        let eps_np1 = geom.epsnm(m, n + 1);

        let (s_nm1_r, s_nm1_i) = if n > m {
            get_s(n - 1)
        } else {
            (0.0_f64, 0.0_f64)
        };
        let (s_np1_r, s_np1_i) = get_s(n + 1);

        if m == 0 {
            spec_ns_m[out_idx] = -nm1 * eps_n * s_nm1_r + np2 * eps_np1 * s_np1_r;
            spec_ns_m[out_idx + 1] = 0.0_f64;
        } else {
            spec_ns_m[out_idx] = -nm1 * eps_n * s_nm1_r + np2 * eps_np1 * s_np1_r;
            spec_ns_m[out_idx + 1] = -nm1 * eps_n * s_nm1_i + np2 * eps_np1 * s_np1_i;
        }
    }
}

/// Compute spectral north-south derivative (`cos(lat) * d/d(lat)`) coefficients (`SPNSDE`).
///
/// Accepts `spec` of length `nfld * geom.nspec2` and writes `spec_ns` of length
/// `nfld * geom.nspec2_ext` (`n = m..=trunc+1`, required for exact inverse synthesis) or
/// `nfld * geom.nspec2` (`n = m..=trunc`).
pub fn spnsde(geom: &SpectralGeometry, spec: &[f64], spec_ns: &mut [f64]) -> Result<()> {
    if spec.len() % geom.nspec2 != 0 {
        return Err(FullposError::dim_mismatch(
            format!("multiple of {} spectral values", geom.nspec2),
            format!("{}", spec.len()),
        ));
    }
    let nfld = spec.len() / geom.nspec2;
    let extended = if spec_ns.len() == nfld * geom.nspec2_ext {
        true
    } else if spec_ns.len() == nfld * geom.nspec2 {
        false
    } else {
        return Err(FullposError::dim_mismatch(
            format!(
                "{} (extended) or {} (standard) output spectral values",
                nfld * geom.nspec2_ext,
                nfld * geom.nspec2
            ),
            format!("{}", spec_ns.len()),
        ));
    };

    let out_stride = if extended {
        geom.nspec2_ext
    } else {
        geom.nspec2
    };
    let max_n = if extended { geom.trunc + 1 } else { geom.trunc };
    let out_offsets = if extended {
        &geom.m_offsets_ext
    } else {
        &geom.m_offsets
    };

    for f in 0..nfld {
        let in_base = f * geom.nspec2;
        let out_base = f * out_stride;
        for m in 0..=geom.trunc {
            let in_off = in_base + geom.m_offsets[m];
            let in_len = 2 * (geom.trunc + 1 - m);
            let out_off = out_base + out_offsets[m];
            let out_len = 2 * (max_n + 1 - m);
            spnsde_m(
                geom,
                m,
                &spec[in_off..in_off + in_len],
                &mut spec_ns[out_off..out_off + out_len],
                max_n,
            );
        }
    }

    Ok(())
}

/// Apply Fourier-space `1 / (RA * cos(lat))` scaling and optional east-west differentiation
/// (`i * m / (RA * cos(lat))`) following ECMWF `ecTrans` `FSC`.
///
/// Layout: `fourier` (and optional `ew_deriv`) has length `nfld * nlat * 2 * (trunc + 1)`,
/// storing interleaved `(re, im)` pairs for `m = 0..=trunc` on each global latitude ring `jgl`.
/// Modes beyond `geom.nmen[jgl]` are zeroed.
///
/// When `ew_deriv` is `Some(ew)`, `fourier` is scaled by `racthe` first and then `ew` receives
/// `i * m * racthe * fourier_scaled` (matching `FSC` for `PUV`/`PUVDERS`). For unscaled scalar
/// east-west derivatives, use [`fsc_scalar_ew_derivative`].
pub fn fsc_scale_and_ew_derivative(
    geom: &SpectralGeometry,
    fourier: &mut [f64],
    ew_deriv: Option<&mut [f64]>,
) -> Result<()> {
    let ring_stride = 2 * (geom.trunc + 1);
    let field_stride = geom.grid.nlat * ring_stride;
    if fourier.len() % field_stride != 0 {
        return Err(FullposError::dim_mismatch(
            format!("multiple of {field_stride} Fourier reals"),
            format!("{}", fourier.len()),
        ));
    }
    let nfld = fourier.len() / field_stride;
    if let Some(ref ew) = ew_deriv {
        if ew.len() != fourier.len() {
            return Err(FullposError::dim_mismatch(
                format!("{} EW derivative reals", fourier.len()),
                format!("{}", ew.len()),
            ));
        }
    }

    for f in 0..nfld {
        let f_base = f * field_stride;
        for jgl in 0..geom.grid.nlat {
            let racthe = geom.racthe[jgl];
            let max_m = geom.nmen[jgl];
            let base = f_base + jgl * ring_stride;
            for m in 0..=max_m {
                let ir = base + 2 * m;
                let ii = ir + 1;
                fourier[ir] *= racthe;
                fourier[ii] *= racthe;
            }
            for m in (max_m + 1)..=geom.trunc {
                let ir = base + 2 * m;
                fourier[ir] = 0.0_f64;
                fourier[ir + 1] = 0.0_f64;
            }
        }
    }

    if let Some(ew) = ew_deriv {
        fsc_scalar_ew_derivative(geom, fourier, ew)?;
    }

    Ok(())
}

/// Compute Fourier-space east-west derivative `(1 / (RA * cos(lat))) * d/d(lon)` of scalar fields
/// without scaling the input scalar array (`FSC` lines 177-187).
pub fn fsc_scalar_ew_derivative(
    geom: &SpectralGeometry,
    scalar_fourier: &[f64],
    ew_deriv: &mut [f64],
) -> Result<()> {
    let ring_stride = 2 * (geom.trunc + 1);
    let field_stride = geom.grid.nlat * ring_stride;
    if scalar_fourier.len() % field_stride != 0 || ew_deriv.len() != scalar_fourier.len() {
        return Err(FullposError::dim_mismatch(
            format!("matching multiples of {field_stride} Fourier reals"),
            format!("in={}, out={}", scalar_fourier.len(), ew_deriv.len()),
        ));
    }
    let nfld = scalar_fourier.len() / field_stride;

    for f in 0..nfld {
        let f_base = f * field_stride;
        for jgl in 0..geom.grid.nlat {
            let racthe = geom.racthe[jgl];
            let max_m = geom.nmen[jgl];
            let base = f_base + jgl * ring_stride;
            for m in 0..=max_m {
                let ir = base + 2 * m;
                let ii = ir + 1;
                let zmul = racthe * (m as f64);
                ew_deriv[ir] = -scalar_fourier[ii] * zmul;
                ew_deriv[ii] = scalar_fourier[ir] * zmul;
            }
            for m in (max_m + 1)..=geom.trunc {
                let ir = base + 2 * m;
                ew_deriv[ir] = 0.0_f64;
                ew_deriv[ir + 1] = 0.0_f64;
            }
        }
    }

    Ok(())
}
