//! Authentic OpenIFS CY49R1 spectral Helmholtz decomposition, wind-potential transforms
//! (`FPUV2KP`), stretched-geometry map-factor scaling (`HPOS_DYN` / `FPTENSOR`), and
//! spectral energy/RMS norms (`ecTrans` `SPECNORM` / `FPSPNORMS`).
//!
//! ## Conventions
//! - **Vorticity / divergence**: positive cyclonic NH vorticity
//!   `\zeta = \hat{k} \cdot (\nabla \times \mathbf{u})` and horizontal divergence
//!   `D = \nabla \cdot \mathbf{u}`.
//! - **Helmholtz potentials (`FPUV2KP`)**: `\nabla^2 \psi = \zeta` and `\nabla^2 \chi = D`
//!   solved in spectral space via `RLAPIN[n] = -RA^2 / (n * (n + 1))` (`0` at `n = 0`),
//!   with rotational wind `u_rot = -\partial_\phi \psi / RA`,
//!   `v_rot = \partial_\lambda \psi / (RA \cos\phi)` and divergent wind
//!   `u_div = \partial_\lambda \chi / (RA \cos\phi)`, `v_div = \partial_\phi \chi / RA`.
//! - **Stretched geometry**: when [`MapFactor`] is non-uniform, input physical winds
//!   are divided by `GM` on-the-fly (`u_red = u / GM`) before `UVTVD`, and physical
//!   output vorticity/divergence are rescaled by `GM^2` upon writeback.
//!
//! Reference upstream routines:
//! - `extern/fullpos/upstream/arpifs/fullpos/fpuv2kp.F90` (`PSI/KHI = VOR/DIV * RLAPIN`)
//! - `extern/fullpos/upstream/arpifs/fullpos/fptsa_dir.F90` (wind -> vorticity/divergence -> `FPUV2KP`)
//! - `extern/fullpos/upstream/arpifs/fullpos/hpos_dyn.F90` (`GM` map-factor reduced/physical scaling)
//! - `extern/fullpos/upstream/arpifs/fullpos/fpspnorms.F90` (`SPECNORM` reporting)
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/spnormd_mod.F90`
//! - `extern/fullpos/upstream/contrib/ectrans/src/trans/internal/spnorm_ctl_mod.F90`

use core::mem::MaybeUninit;

use faer::linalg::matmul::matmul;
use faer::{Accum, Par};
use fullpos_core::constants::RA;
use fullpos_core::{nspec2_for_truncation, FullposError, FullposFloat, GaussianGridSpec, Result};
use num_complex::Complex64;
use rayon::prelude::*;

use crate::engine::{
    assemble_nh_sh_fourier_m, map_wavenumbers_balanced, should_parallelize, FscMode, FtinvTarget,
    ScratchMat, SpectralPlan,
};
use crate::filter::is_unit_stretch;
use crate::gauss::GaussianQuadrature;
use crate::geometry::{uvtvd_m, vdtuv_m};

/// Conformal map factor `GM` layout for stretched-geometry wind/potential diagnostics.
#[derive(Debug, Clone, Copy)]
pub enum MapFactor<'a> {
    /// Unstretched global sphere (`GM == 1.0` everywhere, zero scaling overhead).
    Uniform,
    /// Axisymmetric per-latitude map factor `GM[jgl]` (length `nlat`, north-to-south).
    PerLat(&'a [f64]),
    /// General per-gridpoint map factor `GM[ip]` (length `npoints`, supports tilted poles).
    PerPoint(&'a [f64]),
}

impl<'a> MapFactor<'a> {
    /// Validate a caller-supplied map factor slice of length `nlat` or `npoints`.
    ///
    /// Rejects empty or non-positive/non-finite entries so division by `GM` in
    /// `FTDIR` wind reduction cannot produce NaNs or Inf.
    pub fn from_slice(gm: &'a [f64], nlat: usize, npoints: usize) -> Result<Self> {
        if gm.iter().any(|&v| !v.is_finite() || v <= 0.0_f64) {
            return Err(FullposError::InvalidArgument(
                "map factor gm must contain strictly positive finite values".to_string(),
            ));
        }
        if gm.len() == npoints {
            Ok(Self::PerPoint(gm))
        } else if gm.len() == nlat {
            Ok(Self::PerLat(gm))
        } else {
            Err(FullposError::dim_mismatch(
                format!("gm length {nlat} (per-latitude) or {npoints} (per-point)"),
                format!("gm length {}", gm.len()),
            ))
        }
    }
}

/// Compute the computational-sphere Schmidt conformal map factor per Gaussian latitude ring
/// (`M(mu') = 0.5 * (c * (1 + mu') + (1 - mu') / c)`, Courtier & Geleyn 1988).
///
/// At `RSTRET = 1.0`, every entry is identically `1.0`. At North Pole (`mu' -> +1`), `M -> c`;
/// at South Pole (`mu' -> -1`), `M -> 1 / c`.
pub fn stretched_map_factor_per_lat(quad: &GaussianQuadrature, rstret: f64) -> Result<Vec<f64>> {
    if !rstret.is_finite() || rstret < 1.0_f64 {
        return Err(FullposError::InvalidArgument(format!(
            "rstret must be finite and >= 1.0, got {rstret}"
        )));
    }
    if is_unit_stretch(rstret) {
        return Ok(vec![1.0_f64; quad.nlat]);
    }
    let inv_c = 1.0_f64 / rstret;
    let mut gm = Vec::with_capacity(quad.nlat);
    for &mu_comp in &quad.mu {
        let one_p = (1.0_f64 + mu_comp).max(0.0_f64);
        let one_m = (1.0_f64 - mu_comp).max(0.0_f64);
        gm.push(0.5_f64 * (rstret * one_p + inv_c * one_m));
    }
    Ok(gm)
}

/// Expand [`stretched_map_factor_per_lat`] across every grid point `(grid.npoints,)`
/// by repeating each ring's conformal factor `M(mu')` `nloen[jgl]` times.
pub fn stretched_map_factor_grid(
    quad: &GaussianQuadrature,
    grid: &GaussianGridSpec,
    rstret: f64,
) -> Result<Vec<f64>> {
    if quad.nlat != grid.nlat {
        return Err(FullposError::dim_mismatch(
            format!("{} latitudes", grid.nlat),
            format!("{} latitudes", quad.nlat),
        ));
    }
    let per_lat = stretched_map_factor_per_lat(quad, rstret)?;
    let mut out = Vec::with_capacity(grid.npoints);
    for (jgl, &nlon) in grid.nloen.iter().enumerate() {
        let val = per_lat[jgl];
        out.resize(out.len() + nlon, val);
    }
    Ok(out)
}

/// Apply the exact OpenIFS inverse Laplacian eigenvalue `RLAPIN[n] = -RA^2 / (n * (n + 1))`
/// (`0.0` at `n = 0`) to `(nfld, nspec2)` spectral coefficients, zeroing `im` at `m = 0`.
pub fn apply_inverse_laplacian_into<T: FullposFloat>(
    coeffs: &[T],
    nfld: usize,
    trunc: usize,
    out: &mut [T],
) -> Result<()> {
    let nspec2 = nspec2_for_truncation(trunc)?;
    if coeffs.len() != nfld * nspec2 || out.len() != nfld * nspec2 {
        return Err(FullposError::dim_mismatch(
            format!("{} spectral values ({nfld} x {nspec2})", nfld * nspec2),
            format!("in={}, out={}", coeffs.len(), out.len()),
        ));
    }
    if nfld == 0 {
        return Ok(());
    }

    let ra2 = RA * RA;
    let mut rlapin = vec![0.0_f64; trunc + 1];
    for (n, slot) in rlapin.iter_mut().enumerate().skip(1) {
        let nf = n as f64;
        *slot = -ra2 / (nf * (nf + 1.0_f64));
    }

    let apply_field = |(src, dst): (&[T], &mut [T])| {
        let mut pos = 0_usize;
        for m in 0..=trunc {
            for &scale in &rlapin[m..=trunc] {
                dst[pos] = T::from_f64(src[pos].to_f64() * scale);
                dst[pos + 1] = if m == 0 {
                    T::ZERO
                } else {
                    T::from_f64(src[pos + 1].to_f64() * scale)
                };
                pos += 2;
            }
        }
    };

    if should_parallelize(nfld.saturating_mul(nspec2)) && nfld > 1 {
        coeffs
            .par_chunks_exact(nspec2)
            .zip(out.par_chunks_exact_mut(nspec2))
            .for_each(apply_field);
    } else {
        coeffs
            .chunks_exact(nspec2)
            .zip(out.chunks_exact_mut(nspec2))
            .for_each(apply_field);
    }
    Ok(())
}

/// Apply the exact OpenIFS forward Laplacian eigenvalue `RLAPDI[n] = -n * (n + 1) / RA^2`
/// (`0.0` at `n = 0`) to `(nfld, nspec2)` spectral coefficients (exact inverse of
/// [`apply_inverse_laplacian_into`] for all `n >= 1`).
pub fn apply_laplacian_into<T: FullposFloat>(
    coeffs: &[T],
    nfld: usize,
    trunc: usize,
    out: &mut [T],
) -> Result<()> {
    let nspec2 = nspec2_for_truncation(trunc)?;
    if coeffs.len() != nfld * nspec2 || out.len() != nfld * nspec2 {
        return Err(FullposError::dim_mismatch(
            format!("{} spectral values ({nfld} x {nspec2})", nfld * nspec2),
            format!("in={}, out={}", coeffs.len(), out.len()),
        ));
    }
    if nfld == 0 {
        return Ok(());
    }

    let inv_ra2 = 1.0_f64 / (RA * RA);
    let mut rlapdi = vec![0.0_f64; trunc + 1];
    for (n, slot) in rlapdi.iter_mut().enumerate().skip(1) {
        let nf = n as f64;
        *slot = -(nf * (nf + 1.0_f64)) * inv_ra2;
    }

    let apply_field = |(src, dst): (&[T], &mut [T])| {
        let mut pos = 0_usize;
        for m in 0..=trunc {
            for &scale in &rlapdi[m..=trunc] {
                dst[pos] = T::from_f64(src[pos].to_f64() * scale);
                dst[pos + 1] = if m == 0 {
                    T::ZERO
                } else {
                    T::from_f64(src[pos + 1].to_f64() * scale)
                };
                pos += 2;
            }
        }
    };

    if should_parallelize(nfld.saturating_mul(nspec2)) && nfld > 1 {
        coeffs
            .par_chunks_exact(nspec2)
            .zip(out.par_chunks_exact_mut(nspec2))
            .for_each(apply_field);
    } else {
        coeffs
            .chunks_exact(nspec2)
            .zip(out.chunks_exact_mut(nspec2))
            .for_each(apply_field);
    }
    Ok(())
}

/// Convert spectral `(vorticity, divergence)` to spectral `(streamfunction, velocity_potential)`
/// matching OpenIFS `FPUV2KP` (`fpuv2kp.F90:113`):
/// `\psi_n^m = RLAPIN[n] * \zeta_n^m`, `\chi_n^m = RLAPIN[n] * D_n^m`.
pub fn fpuv2kp_spectral_into<T: FullposFloat>(
    vorticity: &[T],
    divergence: &[T],
    nfld: usize,
    trunc: usize,
    out_psi: &mut [T],
    out_chi: &mut [T],
) -> Result<()> {
    apply_inverse_laplacian_into(vorticity, nfld, trunc, out_psi)?;
    apply_inverse_laplacian_into(divergence, nfld, trunc, out_chi)?;
    Ok(())
}

/// Allocating fused wrapper around [`fpuv2kp_spectral_into`] avoiding pre-zero-fill.
pub fn fpuv2kp_spectral<T: FullposFloat>(
    vorticity: &[T],
    divergence: &[T],
    nfld: usize,
    trunc: usize,
) -> Result<(Vec<T>, Vec<T>)> {
    let nspec2 = nspec2_for_truncation(trunc)?;
    let total = nfld.checked_mul(nspec2).ok_or_else(|| {
        FullposError::InvalidArgument("spectral buffer size overflow".to_string())
    })?;
    if vorticity.len() != total || divergence.len() != total {
        return Err(FullposError::dim_mismatch(
            format!("{total} spectral values ({nfld} x {nspec2})"),
            format!("vor={}, div={}", vorticity.len(), divergence.len()),
        ));
    }
    if nfld == 0 {
        return Ok((Vec::new(), Vec::new()));
    }

    let ra2 = RA * RA;
    let mut rlapin = vec![0.0_f64; trunc + 1];
    for (n, slot) in rlapin.iter_mut().enumerate().skip(1) {
        let nf = n as f64;
        *slot = -ra2 / (nf * (nf + 1.0_f64));
    }

    let mut psi = Vec::<T>::with_capacity(total);
    let mut chi = Vec::<T>::with_capacity(total);
    let psi_spare = &mut psi.spare_capacity_mut()[..total];
    let chi_spare = &mut chi.spare_capacity_mut()[..total];

    let apply_field =
        |vor_f: &[T], div_f: &[T], psi_f: &mut [MaybeUninit<T>], chi_f: &mut [MaybeUninit<T>]| {
            let mut pos = 0_usize;
            // m = 0: imaginary part strictly zero matching OpenIFS `FPUV2KP`.
            for &scale in &rlapin[0..=trunc] {
                psi_f[pos].write(T::from_f64(vor_f[pos].to_f64() * scale));
                psi_f[pos + 1].write(T::ZERO);
                chi_f[pos].write(T::from_f64(div_f[pos].to_f64() * scale));
                chi_f[pos + 1].write(T::ZERO);
                pos += 2;
            }
            // m >= 1: scale both real and imaginary parts.
            for m in 1..=trunc {
                let scales = &rlapin[m..=trunc];
                let len2 = scales.len() * 2;
                let vor_m = &vor_f[pos..pos + len2];
                let div_m = &div_f[pos..pos + len2];
                let psi_m = &mut psi_f[pos..pos + len2];
                let chi_m = &mut chi_f[pos..pos + len2];
                for (k, &scale) in scales.iter().enumerate() {
                    let j = 2 * k;
                    psi_m[j].write(T::from_f64(vor_m[j].to_f64() * scale));
                    psi_m[j + 1].write(T::from_f64(vor_m[j + 1].to_f64() * scale));
                    chi_m[j].write(T::from_f64(div_m[j].to_f64() * scale));
                    chi_m[j + 1].write(T::from_f64(div_m[j + 1].to_f64() * scale));
                }
                pos += len2;
            }
            debug_assert_eq!(pos, nspec2);
        };

    if should_parallelize(total.saturating_mul(2)) && nfld > 1 {
        vorticity
            .par_chunks_exact(nspec2)
            .zip(divergence.par_chunks_exact(nspec2))
            .zip(
                psi_spare
                    .par_chunks_exact_mut(nspec2)
                    .zip(chi_spare.par_chunks_exact_mut(nspec2)),
            )
            .for_each(|((v, d), (p, c))| apply_field(v, d, p, c));
    } else {
        vorticity
            .chunks_exact(nspec2)
            .zip(divergence.chunks_exact(nspec2))
            .zip(
                psi_spare
                    .chunks_exact_mut(nspec2)
                    .zip(chi_spare.chunks_exact_mut(nspec2)),
            )
            .for_each(|((v, d), (p, c))| apply_field(v, d, p, c));
    }

    // SAFETY: Every element in `0..total` of `psi` and `chi` was initialized by `apply_field`.
    unsafe {
        psi.set_len(total);
        chi.set_len(total);
    }
    Ok((psi, chi))
}

/// Output bundle of exact OpenIFS `SPECNORM` / `FPSPNORMS` spectral energy and RMS norms.
#[derive(Debug, Clone)]
pub struct SpectralNorms {
    /// Number of spectral fields.
    pub nfld: usize,
    /// Triangular truncation `NSMAX`.
    pub trunc: usize,
    /// Total RMS spectral norm per field (`PNORM` in `SPNORM_CTL`), length `nfld`.
    pub rms: Vec<f64>,
    /// Total spectral mean-square energy per field (`sum_n energy_by_n`), length `nfld`.
    pub total_energy: Vec<f64>,
    /// Per-total-wavenumber `n` spectral energy, flat row-major `(nfld, trunc + 1)`.
    pub energy_by_n: Vec<f64>,
    /// Per-total-wavenumber `n` RMS (`sqrt(energy_by_n)`), flat row-major `(nfld, trunc + 1)`.
    pub rms_by_n: Vec<f64>,
    /// Per-zonal-wavenumber `m` spectral energy (`PSM` in `SPNORMD`), flat row-major `(nfld, trunc + 1)`.
    pub energy_by_m: Vec<f64>,
}

/// Compute exact OpenIFS `ecTrans` `SPECNORM` / `FPSPNORMS` spectral norms in `f64`
/// (`spnormd_mod.F90:38-53`, `spnorm_ctl_mod.F90:45-58`, `fpspnorms.F90:104`).
///
/// Under IFS associated Legendre normalization (`0.5 * integral_{-1}^1 [P_n^m]^2 dmu = 1`),
/// with default unit metric `metric = None`, `rms^2 == total_energy` equals the global
/// area-weighted mean square of the synthesized grid-point field (Parseval's theorem).
pub fn spectral_norms<T: FullposFloat>(
    coefficients: &[T],
    nfld: usize,
    trunc: usize,
    metric: Option<&[f64]>,
    zero_below_eps: bool,
) -> Result<SpectralNorms> {
    let nspec2 = nspec2_for_truncation(trunc)?;
    if coefficients.len() != nfld * nspec2 {
        return Err(FullposError::dim_mismatch(
            format!("{} spectral values ({nfld} x {nspec2})", nfld * nspec2),
            format!("{} spectral values", coefficients.len()),
        ));
    }
    let stride = trunc + 1;
    if let Some(met) = metric {
        if met.len() != stride {
            return Err(FullposError::dim_mismatch(
                format!("{stride} metric weights (0..={trunc})"),
                format!("{} metric weights", met.len()),
            ));
        }
        if met.iter().any(|&v| !v.is_finite() || v < 0.0_f64) {
            return Err(FullposError::InvalidArgument(
                "spectral norm metric weights must be finite and non-negative".to_string(),
            ));
        }
    }

    let mut rms = vec![0.0_f64; nfld];
    let mut total_energy = vec![0.0_f64; nfld];
    let mut energy_by_n = vec![0.0_f64; nfld * stride];
    let mut rms_by_n = vec![0.0_f64; nfld * stride];
    let mut energy_by_m = vec![0.0_f64; nfld * stride];

    if nfld == 0 {
        return Ok(SpectralNorms {
            nfld,
            trunc,
            rms,
            total_energy,
            energy_by_n,
            rms_by_n,
            energy_by_m,
        });
    }

    let compute_field = |f: usize| -> (f64, f64, Vec<f64>, Vec<f64>, Vec<f64>) {
        let src = &coefficients[f * nspec2..(f + 1) * nspec2];
        let mut en = vec![0.0_f64; stride];
        let mut em = vec![0.0_f64; stride];

        // m = 0 (spnormd_mod.F90 lines 38-44): weight 1.0, real part only.
        let mut pos = 0_usize;
        let mut sum_m0 = 0.0_f64;
        for n in 0..=trunc {
            let re = src[pos].to_f64();
            let w = metric.map_or(1.0_f64, |met| met[n]);
            let contrib = w * re * re;
            en[n] += contrib;
            sum_m0 += contrib;
            pos += 2;
        }
        em[0] = sum_m0;

        // m > 0 (spnormd_mod.F90 lines 46-52): factor 2.0 * pmet[n] * (re^2 + im^2).
        for (m, em_slot) in em.iter_mut().enumerate().take(trunc + 1).skip(1) {
            let mut sum_m = 0.0_f64;
            for n in m..=trunc {
                let re = src[pos].to_f64();
                let im = src[pos + 1].to_f64();
                let w = metric.map_or(1.0_f64, |met| met[n]);
                let contrib = 2.0_f64 * w * (re * re + im * im);
                en[n] += contrib;
                sum_m += contrib;
                pos += 2;
            }
            *em_slot = sum_m;
        }

        let tot: f64 = em.iter().sum();
        let mut r = tot.max(0.0_f64).sqrt();
        if zero_below_eps && r < f64::EPSILON {
            r = 0.0_f64;
        }
        let rn: Vec<f64> = en
            .iter()
            .map(|&v| {
                let rv = v.max(0.0_f64).sqrt();
                if zero_below_eps && rv < f64::EPSILON {
                    0.0_f64
                } else {
                    rv
                }
            })
            .collect();
        (r, tot, en, rn, em)
    };

    let per_field: Vec<_> = if should_parallelize(nfld.saturating_mul(nspec2)) && nfld > 1 {
        (0..nfld).into_par_iter().map(compute_field).collect()
    } else {
        (0..nfld).map(compute_field).collect()
    };

    for (f, (r, tot, en, rn, em)) in per_field.into_iter().enumerate() {
        rms[f] = r;
        total_energy[f] = tot;
        energy_by_n[f * stride..(f + 1) * stride].copy_from_slice(&en);
        rms_by_n[f * stride..(f + 1) * stride].copy_from_slice(&rn);
        energy_by_m[f * stride..(f + 1) * stride].copy_from_slice(&em);
    }

    Ok(SpectralNorms {
        nfld,
        trunc,
        rms,
        total_energy,
        energy_by_n,
        rms_by_n,
        energy_by_m,
    })
}

/// Compute 2D total-wavenumber kinetic energy spectra `(total, rotational, divergent)` in `f64`
/// from spectral `(vorticity, divergence)` coefficients `(nfld, nspec2)`.
///
/// Under ECMWF `ecTrans` normalization (`0.5 * integral_{-1}^1 [P_n^m]^2 dmu = 1`), for `n >= 1`:
/// - `E_rot[n] = 0.5 * (RA^2 / (n*(n+1))) * (Re(vor_{n,0})^2 + 2 * sum_{m=1..n} |vor_{n,m}|^2)`
/// - `E_div[n] = 0.5 * (RA^2 / (n*(n+1))) * (Re(div_{n,0})^2 + 2 * sum_{m=1..n} |div_{n,m}|^2)`
/// - `E_tot[n] = E_rot[n] + E_div[n]` (bit-exact)
/// - `E_tot[0] = E_rot[0] = E_div[0] = 0.0`
///
/// Satisfies the exact global Parseval identity:
/// `sum_{n=0}^{trunc} E_tot[n] == (1 / (4*pi)) * integral_{S^2} 0.5 * (u^2 + v^2) dOmega`.
pub fn kinetic_energy_spectrum_spectral<T: FullposFloat>(
    vor_spec: &[T],
    div_spec: &[T],
    nfld: usize,
    trunc: usize,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
    let nspec2 = nspec2_for_truncation(trunc)?;
    let total_in = nfld.checked_mul(nspec2).ok_or_else(|| {
        FullposError::InvalidArgument("spectral buffer size overflow".to_string())
    })?;
    if vor_spec.len() != total_in || div_spec.len() != total_in {
        return Err(FullposError::dim_mismatch(
            format!("{total_in} spectral values ({nfld} x {nspec2})"),
            format!("vor={}, div={}", vor_spec.len(), div_spec.len()),
        ));
    }
    let stride = trunc + 1;
    let total_out = nfld.checked_mul(stride).ok_or_else(|| {
        FullposError::InvalidArgument("kinetic energy spectrum size overflow".to_string())
    })?;
    if nfld == 0 {
        return Ok((Vec::new(), Vec::new(), Vec::new()));
    }

    let half_ra2 = 0.5_f64 * RA * RA;
    let mut ke_scale = vec![0.0_f64; stride];
    for (n, slot) in ke_scale.iter_mut().enumerate().skip(1) {
        let nf = n as f64;
        *slot = half_ra2 / (nf * (nf + 1.0_f64));
    }

    let mut total = vec![0.0_f64; total_out];
    let mut rotational = vec![0.0_f64; total_out];
    let mut divergent = vec![0.0_f64; total_out];

    let compute_field =
        |vor_f: &[T], div_f: &[T], tot_f: &mut [f64], rot_f: &mut [f64], div_out_f: &mut [f64]| {
            // m = 0: weight 1.0, real part only (matches `ecTrans` `SPNORMD`).
            let mut pos = 0_usize;
            for n in 0..=trunc {
                let vr = vor_f[pos].to_f64();
                let dr = div_f[pos].to_f64();
                rot_f[n] = vr * vr;
                div_out_f[n] = dr * dr;
                pos += 2;
            }

            // m >= 1: weight 2.0 * (re^2 + im^2).
            for m in 1..=trunc {
                let count = trunc + 1 - m;
                let len2 = 2 * count;
                let vor_m = &vor_f[pos..pos + len2];
                let div_m = &div_f[pos..pos + len2];
                for k in 0..count {
                    let j = 2 * k;
                    let n = m + k;
                    let vr = vor_m[j].to_f64();
                    let vi = vor_m[j + 1].to_f64();
                    let dr = div_m[j].to_f64();
                    let di = div_m[j + 1].to_f64();
                    rot_f[n] += 2.0_f64 * (vr * vr + vi * vi);
                    div_out_f[n] += 2.0_f64 * (dr * dr + di * di);
                }
                pos += len2;
            }
            debug_assert_eq!(pos, nspec2);

            rot_f[0] = 0.0_f64;
            div_out_f[0] = 0.0_f64;
            tot_f[0] = 0.0_f64;
            for n in 1..=trunc {
                let s = ke_scale[n];
                let er = rot_f[n] * s;
                let ed = div_out_f[n] * s;
                rot_f[n] = er;
                div_out_f[n] = ed;
                tot_f[n] = er + ed;
            }
        };

    if should_parallelize(total_in.saturating_mul(2)) && nfld > 1 {
        vor_spec
            .par_chunks_exact(nspec2)
            .zip(div_spec.par_chunks_exact(nspec2))
            .zip(
                total
                    .par_chunks_exact_mut(stride)
                    .zip(rotational.par_chunks_exact_mut(stride))
                    .zip(divergent.par_chunks_exact_mut(stride)),
            )
            .for_each(|((v, d), ((t, r), dv))| compute_field(v, d, t, r, dv));
    } else {
        vor_spec
            .chunks_exact(nspec2)
            .zip(div_spec.chunks_exact(nspec2))
            .zip(
                total
                    .chunks_exact_mut(stride)
                    .zip(rotational.chunks_exact_mut(stride))
                    .zip(divergent.chunks_exact_mut(stride)),
            )
            .for_each(|((v, d), ((t, r), dv))| compute_field(v, d, t, r, dv));
    }

    Ok((total, rotational, divergent))
}

/// Optional mutable output slice targets for [`SpectralPlan::helmholtz_decompose_into`].
///
/// Only the fields whose slot is `Some(...)` are synthesized, avoiding wasted `LEINV` / `FTINV`
/// work and memory allocations.
pub struct HelmholtzOutputs<'a, T: FullposFloat> {
    /// Grid-point streamfunction `\psi` (`\nabla^2 \psi = \zeta`), shape `(nfld, npoints)`.
    pub psi: Option<&'a mut [T]>,
    /// Grid-point velocity potential `\chi` (`\nabla^2 \chi = D`), shape `(nfld, npoints)`.
    pub chi: Option<&'a mut [T]>,
    /// Rotational zonal wind `u_rot` (`-\partial_\phi \psi / RA`), shape `(nfld, npoints)`.
    pub u_rot: Option<&'a mut [T]>,
    /// Rotational meridional wind `v_rot` (`\partial_\lambda \psi / (RA \cos\phi)`), shape `(nfld, npoints)`.
    pub v_rot: Option<&'a mut [T]>,
    /// Divergent zonal wind `u_div` (`\partial_\lambda \chi / (RA \cos\phi)`), shape `(nfld, npoints)`.
    pub u_div: Option<&'a mut [T]>,
    /// Divergent meridional wind `v_div` (`\partial_\phi \chi / RA`), shape `(nfld, npoints)`.
    pub v_div: Option<&'a mut [T]>,
    /// Grid-point relative vorticity `\zeta` (physical `GM^2 * \zeta_red` when stretched), shape `(nfld, npoints)`.
    pub vo: Option<&'a mut [T]>,
    /// Grid-point horizontal divergence `D` (physical `GM^2 * D_red` when stretched), shape `(nfld, npoints)`.
    pub div: Option<&'a mut [T]>,
    /// Grid-point kinetic energy `0.5 * (u^2 + v^2)`, shape `(nfld, npoints)`.
    pub ke: Option<&'a mut [T]>,
}

#[derive(Default)]
struct UvToVorDivScratch {
    b_sym: ScratchMat,
    b_asym: ScratchMat,
    uv_sym: ScratchMat,
    uv_asym: ScratchMat,
    u_m: Vec<f64>,
    v_m: Vec<f64>,
}

#[derive(Default)]
struct KeSpectrumScratch {
    b_sym: ScratchMat,
    b_asym: ScratchMat,
    uv_sym: ScratchMat,
    uv_asym: ScratchMat,
    u_m: Vec<f64>,
    v_m: Vec<f64>,
    vor_m: Vec<f64>,
    div_m: Vec<f64>,
}

#[derive(Default)]
struct HelmholtzScratch {
    b_sym: ScratchMat,
    b_asym: ScratchMat,
    uv_sym: ScratchMat,
    uv_asym: ScratchMat,
    sc_sym: ScratchMat,
    sc_asym: ScratchMat,
    uv_out_sym: ScratchMat,
    uv_out_asym: ScratchMat,
    c_sym: ScratchMat,
    c_asym: ScratchMat,
    u_m: Vec<f64>,
    v_m: Vec<f64>,
    vor_m: Vec<f64>,
    div_m: Vec<f64>,
    zero_m: Vec<f64>,
    u_tmp: Vec<f64>,
    v_tmp: Vec<f64>,
}

impl SpectralPlan {
    /// Compute exact global area-weighted RMS `\sqrt{\sum_j (w_j / nloen_j) \sum_i g_{j,i}^2}`
    /// per field (Gaussian quadrature partner to Parseval's identity in [`spectral_norms`]).
    pub fn grid_area_rms<T: FullposFloat>(&self, values: &[T], nfld: usize) -> Result<Vec<f64>> {
        let grid = &self.geometry.grid;
        let npoints = grid.npoints;
        if values.len() != nfld * npoints {
            return Err(FullposError::dim_mismatch(
                format!("{} grid points ({nfld} x {npoints})", nfld * npoints),
                format!("{} grid points", values.len()),
            ));
        }
        let mut out = Vec::with_capacity(nfld);
        for field in values.chunks_exact(npoints) {
            let mut sum = 0.0_f64;
            for (jgl, &nlon) in grid.nloen.iter().enumerate() {
                let row_start = grid.row_offsets[jgl];
                let ring_w = self.quadrature.weights[jgl] / (nlon as f64);
                let mut ring_sq = 0.0_f64;
                for &v in &field[row_start..row_start + nlon] {
                    let x = v.to_f64();
                    ring_sq += x * x;
                }
                sum += ring_w * ring_sq;
            }
            out.push(sum.max(0.0_f64).sqrt());
        }
        Ok(out)
    }

    /// Transform grid-point horizontal wind `(u, v)` `(nfld, npoints)` to spectral
    /// `(vorticity, divergence)` `(nfld, nspec2)` via `FTDIR -> LDFOU2 -> LEDIR -> UVTVD`.
    ///
    /// When `gm` is non-uniform, divides `(u, v)` by `gm` on-the-fly (`u_red = u / gm`)
    /// matching OpenIFS stretched-sphere reduced-wind transforms (`hpos_dyn.F90`).
    pub fn uv_to_vordiv_spectral_into<T: FullposFloat>(
        &self,
        u: &[T],
        v: &[T],
        nfld: usize,
        gm: MapFactor<'_>,
        out_vor: &mut [T],
        out_div: &mut [T],
    ) -> Result<()> {
        let npoints = self.geometry.grid.npoints;
        let nlat = self.geometry.grid.nlat;
        let trunc = self.geometry.trunc;
        let nspec2 = self.geometry.nspec2;

        if u.len() != nfld * npoints || v.len() != nfld * npoints {
            return Err(FullposError::dim_mismatch(
                format!("{} wind grid points ({nfld} x {npoints})", nfld * npoints),
                format!("u={}, v={}", u.len(), v.len()),
            ));
        }
        if out_vor.len() != nfld * nspec2 || out_div.len() != nfld * nspec2 {
            return Err(FullposError::dim_mismatch(
                format!("{} spectral values ({nfld} x {nspec2})", nfld * nspec2),
                format!("vor={}, div={}", out_vor.len(), out_div.len()),
            ));
        }
        if nfld == 0 {
            return Ok(());
        }

        let pair_chunk = self.choose_field_chunk(nfld, 2);
        let mut p0 = 0_usize;
        while p0 < nfld {
            let p1 = (p0 + pair_chunk).min(nfld);
            let cnt = p1 - p0;
            let nfld_uv = 2 * cnt;

            let (fourier_u, fourier_v) = self.ftdir_pair_chunk_with_inv_gm(
                &u[p0 * npoints..p1 * npoints],
                &v[p0 * npoints..p1 * npoints],
                cnt,
                gm,
            )?;

            let use_par = should_parallelize(
                nfld_uv
                    .saturating_mul(nspec2)
                    .saturating_mul(self.legendre.ndgnh),
            );

            let compute_m = |s: &mut UvToVorDivScratch, m: usize| -> (Vec<f64>, Vec<f64>) {
                let n_deg = trunc + 1 - m;
                let std_len = 2 * n_deg;
                let mut vor_all = vec![0.0_f64; cnt * std_len];
                let mut div_all = vec![0.0_f64; cnt * std_len];
                let idglu = self.geometry.ndglu[m];
                if idglu == 0 {
                    return (vor_all, div_all);
                }
                let isl = self.geometry.lat_starts[m];
                let n_sym_ext = self.legendre.n_sym_ext(m);
                let n_asym_ext = self.legendre.n_asym_ext(m);
                let kifc = if m == 0 { nfld_uv } else { 2 * nfld_uv };

                {
                    let mut b_sym_t = s.b_sym.as_mut_sub(kifc, idglu);
                    let mut b_asym_t = s.b_asym.as_mut_sub(kifc, idglu);
                    let m_base = m * cnt;
                    for j in 0..idglu {
                        let jgl_n = isl + j;
                        let jgl_s = nlat - 1 - jgl_n;
                        let rw = self.quadrature.racthe[jgl_n] * self.quadrature.weights[jgl_n];
                        let un = &fourier_u[jgl_n][m_base..m_base + cnt];
                        let us = &fourier_u[jgl_s][m_base..m_base + cnt];
                        let vn = &fourier_v[jgl_n][m_base..m_base + cnt];
                        let vs = &fourier_v[jgl_s][m_base..m_base + cnt];

                        if m == 0 {
                            for lp in 0..cnt {
                                let fu = lp;
                                let fv = cnt + lp;
                                let unr = un[lp].re;
                                let usr = us[lp].re;
                                let vnr = vn[lp].re;
                                let vsr = vs[lp].re;
                                b_sym_t[(fu, j)] = (unr + usr) * rw;
                                b_asym_t[(fu, j)] = (unr - usr) * rw;
                                b_sym_t[(fv, j)] = (vnr + vsr) * rw;
                                b_asym_t[(fv, j)] = (vnr - vsr) * rw;
                            }
                        } else {
                            for lp in 0..cnt {
                                let fu = lp;
                                let fv = cnt + lp;
                                let unc = un[lp];
                                let usc = us[lp];
                                let vnc = vn[lp];
                                let vsc = vs[lp];
                                b_sym_t[(2 * fu, j)] = (unc.re + usc.re) * rw;
                                b_sym_t[(2 * fu + 1, j)] = (unc.im + usc.im) * rw;
                                b_asym_t[(2 * fu, j)] = (unc.re - usc.re) * rw;
                                b_asym_t[(2 * fu + 1, j)] = (unc.im - usc.im) * rw;
                                b_sym_t[(2 * fv, j)] = (vnc.re + vsc.re) * rw;
                                b_sym_t[(2 * fv + 1, j)] = (vnc.im + vsc.im) * rw;
                                b_asym_t[(2 * fv, j)] = (vnc.re - vsc.re) * rw;
                                b_asym_t[(2 * fv + 1, j)] = (vnc.im - vsc.im) * rw;
                            }
                        }
                    }
                }

                matmul(
                    s.uv_sym.as_mut_sub(n_sym_ext, kifc),
                    Accum::Replace,
                    self.legendre.sym_blocks[m].as_ref().transpose(),
                    s.b_sym.as_ref_sub(kifc, idglu).transpose(),
                    1.0_f64,
                    Par::Seq,
                );
                matmul(
                    s.uv_asym.as_mut_sub(n_asym_ext, kifc),
                    Accum::Replace,
                    self.legendre.asym_blocks[m].as_ref().transpose(),
                    s.b_asym.as_ref_sub(kifc, idglu).transpose(),
                    1.0_f64,
                    Par::Seq,
                );

                let ext_len = 2 * (trunc + 2 - m);
                if s.u_m.len() < ext_len {
                    s.u_m.resize(ext_len, 0.0_f64);
                }
                if s.v_m.len() < ext_len {
                    s.v_m.resize(ext_len, 0.0_f64);
                }
                let u_v_sym = s.uv_sym.as_ref_sub(n_sym_ext, kifc);
                let u_v_asym = s.uv_asym.as_ref_sub(n_asym_ext, kifc);
                let u_m = &mut s.u_m[..ext_len];
                let v_m = &mut s.v_m[..ext_len];
                for lp in 0..cnt {
                    let fu = lp;
                    let fv = cnt + lp;
                    if m == 0 {
                        for k in 0..n_sym_ext {
                            u_m[4 * k] = u_v_sym[(k, fu)];
                            u_m[4 * k + 1] = 0.0_f64;
                            v_m[4 * k] = u_v_sym[(k, fv)];
                            v_m[4 * k + 1] = 0.0_f64;
                        }
                        for k in 0..n_asym_ext {
                            u_m[2 * (2 * k + 1)] = u_v_asym[(k, fu)];
                            u_m[2 * (2 * k + 1) + 1] = 0.0_f64;
                            v_m[2 * (2 * k + 1)] = u_v_asym[(k, fv)];
                            v_m[2 * (2 * k + 1) + 1] = 0.0_f64;
                        }
                    } else {
                        for k in 0..n_sym_ext {
                            u_m[4 * k] = u_v_sym[(k, 2 * fu)];
                            u_m[4 * k + 1] = u_v_sym[(k, 2 * fu + 1)];
                            v_m[4 * k] = u_v_sym[(k, 2 * fv)];
                            v_m[4 * k + 1] = u_v_sym[(k, 2 * fv + 1)];
                        }
                        for k in 0..n_asym_ext {
                            u_m[2 * (2 * k + 1)] = u_v_asym[(k, 2 * fu)];
                            u_m[2 * (2 * k + 1) + 1] = u_v_asym[(k, 2 * fu + 1)];
                            v_m[2 * (2 * k + 1)] = u_v_asym[(k, 2 * fv)];
                            v_m[2 * (2 * k + 1) + 1] = u_v_asym[(k, 2 * fv + 1)];
                        }
                    }
                    uvtvd_m(
                        &self.geometry,
                        m,
                        u_m,
                        v_m,
                        trunc + 1,
                        &mut vor_all[lp * std_len..(lp + 1) * std_len],
                        &mut div_all[lp * std_len..(lp + 1) * std_len],
                    );
                }
                (vor_all, div_all)
            };

            let per_m: Vec<(Vec<f64>, Vec<f64>)> =
                map_wavenumbers_balanced::<UvToVorDivScratch, _, _>(trunc, use_par, compute_m);
            drop(fourier_u);
            drop(fourier_v);

            let vor_chunk = &mut out_vor[p0 * nspec2..p1 * nspec2];
            let div_chunk = &mut out_div[p0 * nspec2..p1 * nspec2];
            for lp in 0..cnt {
                let dst_v = &mut vor_chunk[lp * nspec2..(lp + 1) * nspec2];
                let dst_d = &mut div_chunk[lp * nspec2..(lp + 1) * nspec2];
                for m in 0..=trunc {
                    let std_len = 2 * (trunc + 1 - m);
                    let m_off = self.geometry.m_offsets[m];
                    let src_v = &per_m[m].0[lp * std_len..(lp + 1) * std_len];
                    let src_d = &per_m[m].1[lp * std_len..(lp + 1) * std_len];
                    for i in 0..std_len {
                        dst_v[m_off + i] = T::from_f64(src_v[i]);
                        dst_d[m_off + i] = T::from_f64(src_d[i]);
                    }
                }
            }

            p0 = p1;
        }
        Ok(())
    }

    /// Single-pass bounded-chunk spectral Helmholtz decomposition & `FPUV2KP` gridpoint
    /// diagnostic kernel (`<= 384 MiB` Fourier scratch, zero intermediate full-3D spectral arrays).
    ///
    /// Transforms `(u, v) -> (\zeta, D)` via `UVTVD` (dividing by `gm` on-the-fly if stretched),
    /// solves `\nabla^2 \psi = \zeta` and `\nabla^2 \chi = D` via `RLAPIN[n] = -RA^2 / (n*(n+1))`,
    /// and synthesizes ONLY the outputs requested in `out` while the Legendre blocks stay cache-hot!
    pub fn helmholtz_decompose_into<T: FullposFloat>(
        &self,
        u: &[T],
        v: &[T],
        nfld: usize,
        gm: MapFactor<'_>,
        mut out: HelmholtzOutputs<'_, T>,
    ) -> Result<()> {
        let grid = &self.geometry.grid;
        let npoints = grid.npoints;
        let nlat = grid.nlat;
        let trunc = self.geometry.trunc;
        let nspec2 = self.geometry.nspec2;
        let expected = nfld * npoints;

        if u.len() != expected || v.len() != expected {
            return Err(FullposError::dim_mismatch(
                format!("{expected} wind grid points ({nfld} x {npoints})"),
                format!("u={}, v={}", u.len(), v.len()),
            ));
        }

        let check_opt = |opt: &Option<&mut [T]>, name: &str| -> Result<()> {
            if let Some(buf) = opt {
                if buf.len() != expected {
                    return Err(FullposError::dim_mismatch(
                        format!("{expected} grid points for {name}"),
                        format!("{} points", buf.len()),
                    ));
                }
            }
            Ok(())
        };
        check_opt(&out.psi, "psi")?;
        check_opt(&out.chi, "chi")?;
        check_opt(&out.u_rot, "u_rot")?;
        check_opt(&out.v_rot, "v_rot")?;
        check_opt(&out.u_div, "u_div")?;
        check_opt(&out.v_div, "v_div")?;
        check_opt(&out.vo, "vo")?;
        check_opt(&out.div, "div")?;
        check_opt(&out.ke, "ke")?;

        if nfld == 0 {
            return Ok(());
        }

        // Kinetic energy `KE = 0.5 * (u^2 + v^2)` directly on physical gridpoint wind.
        if let Some(ke_buf) = out.ke.as_deref_mut() {
            let compute_ke = |((u_f, v_f), ke_f): ((&[T], &[T]), &mut [T])| {
                for ((&ui, &vi), dst) in u_f.iter().zip(v_f).zip(ke_f.iter_mut()) {
                    let uf = ui.to_f64();
                    let vf = vi.to_f64();
                    *dst = T::from_f64(0.5_f64 * (uf * uf + vf * vf));
                }
            };
            if should_parallelize(expected) && nfld > 1 {
                u.par_chunks_exact(npoints)
                    .zip(v.par_chunks_exact(npoints))
                    .zip(ke_buf.par_chunks_exact_mut(npoints))
                    .for_each(compute_ke);
            } else {
                u.chunks_exact(npoints)
                    .zip(v.chunks_exact(npoints))
                    .zip(ke_buf.chunks_exact_mut(npoints))
                    .for_each(compute_ke);
            }
        }

        // Assign compact slot indices for requested scalar (no FSC) and vector (FSC * racthe) groups.
        let mut sc_slots = 0_usize;
        let slot_psi = if out.psi.is_some() {
            let s = sc_slots;
            sc_slots += 1;
            Some(s)
        } else {
            None
        };
        let slot_chi = if out.chi.is_some() {
            let s = sc_slots;
            sc_slots += 1;
            Some(s)
        } else {
            None
        };
        let slot_vo = if out.vo.is_some() {
            let s = sc_slots;
            sc_slots += 1;
            Some(s)
        } else {
            None
        };
        let slot_div = if out.div.is_some() {
            let s = sc_slots;
            sc_slots += 1;
            Some(s)
        } else {
            None
        };

        let mut uv_slots = 0_usize;
        let need_rot = out.u_rot.is_some() || out.v_rot.is_some();
        let slot_u_rot = if out.u_rot.is_some() {
            let s = uv_slots;
            uv_slots += 1;
            Some(s)
        } else {
            None
        };
        let slot_v_rot = if out.v_rot.is_some() {
            let s = uv_slots;
            uv_slots += 1;
            Some(s)
        } else {
            None
        };
        let need_div = out.u_div.is_some() || out.v_div.is_some();
        let slot_u_div = if out.u_div.is_some() {
            let s = uv_slots;
            uv_slots += 1;
            Some(s)
        } else {
            None
        };
        let slot_v_div = if out.v_div.is_some() {
            let s = uv_slots;
            uv_slots += 1;
            Some(s)
        } else {
            None
        };

        let total_out_slots = sc_slots + uv_slots;
        if total_out_slots == 0 {
            return Ok(());
        }

        // Bound Fourier scratch <= 384 MiB accounting for input (2) + active output slots.
        let pair_chunk = self.choose_field_chunk(nfld, (2 + total_out_slots).max(2));
        let mut p0 = 0_usize;
        while p0 < nfld {
            let p1 = (p0 + pair_chunk).min(nfld);
            let cnt = p1 - p0;
            let nfld_uv_in = 2 * cnt;
            let nfld_sc_out = sc_slots * cnt;
            let nfld_uv_out = uv_slots * cnt;

            let (fourier_u, fourier_v) = self.ftdir_pair_chunk_with_inv_gm(
                &u[p0 * npoints..p1 * npoints],
                &v[p0 * npoints..p1 * npoints],
                cnt,
                gm,
            )?;

            let use_par = should_parallelize(
                (nfld_uv_in + nfld_sc_out + nfld_uv_out)
                    .saturating_mul(nspec2)
                    .saturating_mul(self.legendre.ndgnh),
            );

            // Per-wavenumber fused LEDIR -> UVTVD -> FPUV2KP/VDTUV -> LEINV.
            let compute_m = |s: &mut HelmholtzScratch,
                             m: usize|
             -> (Vec<Complex64>, Vec<Complex64>) {
                let idglu = self.geometry.ndglu[m];
                if idglu == 0 {
                    return (Vec::new(), Vec::new());
                }
                let isl = self.geometry.lat_starts[m];
                let n_sym_ext = self.legendre.n_sym_ext(m);
                let n_asym_ext = self.legendre.n_asym_ext(m);
                let n_sym_sc = self.legendre.n_sym_scalar(m);
                let n_asym_sc = self.legendre.n_asym_scalar(m);
                let kifc_in = if m == 0 { nfld_uv_in } else { 2 * nfld_uv_in };

                // 1. Fold N/S Fourier inputs with racthe * w -> LEDIR (n <= trunc + 1).
                {
                    let mut b_sym_t = s.b_sym.as_mut_sub(kifc_in, idglu);
                    let mut b_asym_t = s.b_asym.as_mut_sub(kifc_in, idglu);
                    let m_base = m * cnt;
                    for j in 0..idglu {
                        let jgl_n = isl + j;
                        let jgl_s = nlat - 1 - jgl_n;
                        let rw = self.quadrature.racthe[jgl_n] * self.quadrature.weights[jgl_n];
                        let un = &fourier_u[jgl_n][m_base..m_base + cnt];
                        let us = &fourier_u[jgl_s][m_base..m_base + cnt];
                        let vn = &fourier_v[jgl_n][m_base..m_base + cnt];
                        let vs = &fourier_v[jgl_s][m_base..m_base + cnt];

                        if m == 0 {
                            for lp in 0..cnt {
                                let fu = lp;
                                let fv = cnt + lp;
                                let unr = un[lp].re;
                                let usr = us[lp].re;
                                let vnr = vn[lp].re;
                                let vsr = vs[lp].re;
                                b_sym_t[(fu, j)] = (unr + usr) * rw;
                                b_asym_t[(fu, j)] = (unr - usr) * rw;
                                b_sym_t[(fv, j)] = (vnr + vsr) * rw;
                                b_asym_t[(fv, j)] = (vnr - vsr) * rw;
                            }
                        } else {
                            for lp in 0..cnt {
                                let fu = lp;
                                let fv = cnt + lp;
                                let unc = un[lp];
                                let usc = us[lp];
                                let vnc = vn[lp];
                                let vsc = vs[lp];
                                b_sym_t[(2 * fu, j)] = (unc.re + usc.re) * rw;
                                b_sym_t[(2 * fu + 1, j)] = (unc.im + usc.im) * rw;
                                b_asym_t[(2 * fu, j)] = (unc.re - usc.re) * rw;
                                b_asym_t[(2 * fu + 1, j)] = (unc.im - usc.im) * rw;
                                b_sym_t[(2 * fv, j)] = (vnc.re + vsc.re) * rw;
                                b_sym_t[(2 * fv + 1, j)] = (vnc.im + vsc.im) * rw;
                                b_asym_t[(2 * fv, j)] = (vnc.re - vsc.re) * rw;
                                b_asym_t[(2 * fv + 1, j)] = (vnc.im - vsc.im) * rw;
                            }
                        }
                    }
                }

                matmul(
                    s.uv_sym.as_mut_sub(n_sym_ext, kifc_in),
                    Accum::Replace,
                    self.legendre.sym_blocks[m].as_ref().transpose(),
                    s.b_sym.as_ref_sub(kifc_in, idglu).transpose(),
                    1.0_f64,
                    Par::Seq,
                );
                matmul(
                    s.uv_asym.as_mut_sub(n_asym_ext, kifc_in),
                    Accum::Replace,
                    self.legendre.asym_blocks[m].as_ref().transpose(),
                    s.b_asym.as_ref_sub(kifc_in, idglu).transpose(),
                    1.0_f64,
                    Par::Seq,
                );

                // 2. UVTVD -> pack requested scalar & vector spectral outputs.
                let ext_len = 2 * (trunc + 2 - m);
                let std_len = 2 * (trunc + 1 - m);
                if s.u_m.len() < ext_len {
                    s.u_m.resize(ext_len, 0.0_f64);
                }
                if s.v_m.len() < ext_len {
                    s.v_m.resize(ext_len, 0.0_f64);
                }
                if s.vor_m.len() < std_len {
                    s.vor_m.resize(std_len, 0.0_f64);
                }
                if s.div_m.len() < std_len {
                    s.div_m.resize(std_len, 0.0_f64);
                }
                if uv_slots > 0 {
                    if s.zero_m.len() < std_len {
                        s.zero_m.resize(std_len, 0.0_f64);
                    }
                    if s.u_tmp.len() < ext_len {
                        s.u_tmp.resize(ext_len, 0.0_f64);
                    }
                    if s.v_tmp.len() < ext_len {
                        s.v_tmp.resize(ext_len, 0.0_f64);
                    }
                }

                let kifc_sc = if m == 0 { nfld_sc_out } else { 2 * nfld_sc_out };
                let kifc_uv = if m == 0 { nfld_uv_out } else { 2 * nfld_uv_out };

                {
                    let u_v_sym = s.uv_sym.as_ref_sub(n_sym_ext, kifc_in);
                    let u_v_asym = s.uv_asym.as_ref_sub(n_asym_ext, kifc_in);
                    let mut sc_sym = if sc_slots > 0 {
                        Some(s.sc_sym.as_mut_sub(n_sym_sc, kifc_sc))
                    } else {
                        None
                    };
                    let mut sc_asym = if sc_slots > 0 && n_asym_sc > 0 {
                        Some(s.sc_asym.as_mut_sub(n_asym_sc, kifc_sc))
                    } else {
                        None
                    };
                    let mut uv_sym = if uv_slots > 0 {
                        Some(s.uv_out_sym.as_mut_sub(n_sym_ext, kifc_uv))
                    } else {
                        None
                    };
                    let mut uv_asym = if uv_slots > 0 {
                        Some(s.uv_out_asym.as_mut_sub(n_asym_ext, kifc_uv))
                    } else {
                        None
                    };
                    let u_m = &mut s.u_m[..ext_len];
                    let v_m = &mut s.v_m[..ext_len];
                    let vor_m = &mut s.vor_m[..std_len];
                    let div_m = &mut s.div_m[..std_len];

                    for lp in 0..cnt {
                        let fu = lp;
                        let fv = cnt + lp;
                        if m == 0 {
                            for k in 0..n_sym_ext {
                                u_m[4 * k] = u_v_sym[(k, fu)];
                                u_m[4 * k + 1] = 0.0_f64;
                                v_m[4 * k] = u_v_sym[(k, fv)];
                                v_m[4 * k + 1] = 0.0_f64;
                            }
                            for k in 0..n_asym_ext {
                                u_m[2 * (2 * k + 1)] = u_v_asym[(k, fu)];
                                u_m[2 * (2 * k + 1) + 1] = 0.0_f64;
                                v_m[2 * (2 * k + 1)] = u_v_asym[(k, fv)];
                                v_m[2 * (2 * k + 1) + 1] = 0.0_f64;
                            }
                        } else {
                            for k in 0..n_sym_ext {
                                u_m[4 * k] = u_v_sym[(k, 2 * fu)];
                                u_m[4 * k + 1] = u_v_sym[(k, 2 * fu + 1)];
                                v_m[4 * k] = u_v_sym[(k, 2 * fv)];
                                v_m[4 * k + 1] = u_v_sym[(k, 2 * fv + 1)];
                            }
                            for k in 0..n_asym_ext {
                                u_m[2 * (2 * k + 1)] = u_v_asym[(k, 2 * fu)];
                                u_m[2 * (2 * k + 1) + 1] = u_v_asym[(k, 2 * fu + 1)];
                                v_m[2 * (2 * k + 1)] = u_v_asym[(k, 2 * fv)];
                                v_m[2 * (2 * k + 1) + 1] = u_v_asym[(k, 2 * fv + 1)];
                            }
                        }

                        uvtvd_m(&self.geometry, m, u_m, v_m, trunc + 1, vor_m, div_m);

                        // Pack scalar outputs (`psi`, `chi`, `vo`, `div`).
                        let mut pack_scalar = |slot: usize, coeffs: &[f64], apply_rlapin: bool| {
                            let f_slot = slot * cnt + lp;
                            if m == 0 {
                                if let Some(ss) = sc_sym.as_mut() {
                                    for k in 0..n_sym_sc {
                                        let n = 2 * k;
                                        let scale = if apply_rlapin {
                                            self.geometry.rlapin[n]
                                        } else {
                                            1.0_f64
                                        };
                                        ss[(k, f_slot)] = coeffs[4 * k] * scale;
                                    }
                                }
                                if let Some(sa) = sc_asym.as_mut() {
                                    for k in 0..n_asym_sc {
                                        let n = 2 * k + 1;
                                        let scale = if apply_rlapin {
                                            self.geometry.rlapin[n]
                                        } else {
                                            1.0_f64
                                        };
                                        sa[(k, f_slot)] = coeffs[2 * (2 * k + 1)] * scale;
                                    }
                                }
                            } else {
                                if let Some(ss) = sc_sym.as_mut() {
                                    for k in 0..n_sym_sc {
                                        let n = m + 2 * k;
                                        let scale = if apply_rlapin {
                                            self.geometry.rlapin[n]
                                        } else {
                                            1.0_f64
                                        };
                                        ss[(k, 2 * f_slot)] = coeffs[4 * k] * scale;
                                        ss[(k, 2 * f_slot + 1)] = coeffs[4 * k + 1] * scale;
                                    }
                                }
                                if let Some(sa) = sc_asym.as_mut() {
                                    for k in 0..n_asym_sc {
                                        let n = m + 1 + 2 * k;
                                        let scale = if apply_rlapin {
                                            self.geometry.rlapin[n]
                                        } else {
                                            1.0_f64
                                        };
                                        sa[(k, 2 * f_slot)] = coeffs[2 * (2 * k + 1)] * scale;
                                        sa[(k, 2 * f_slot + 1)] =
                                            coeffs[2 * (2 * k + 1) + 1] * scale;
                                    }
                                }
                            }
                        };

                        if let Some(sl) = slot_psi {
                            pack_scalar(sl, vor_m, true);
                        }
                        if let Some(sl) = slot_chi {
                            pack_scalar(sl, div_m, true);
                        }
                        if let Some(sl) = slot_vo {
                            pack_scalar(sl, vor_m, false);
                        }
                        if let Some(sl) = slot_div {
                            pack_scalar(sl, div_m, false);
                        }

                        // Pack rotational / divergent winds via `VDTUV`.
                        let mut pack_ext_wind = |slot: usize, vec_m: &[f64]| {
                            let f_slot = slot * cnt + lp;
                            if let (Some(us), Some(ua)) = (uv_sym.as_mut(), uv_asym.as_mut()) {
                                if m == 0 {
                                    for k in 0..n_sym_ext {
                                        us[(k, f_slot)] = vec_m[4 * k];
                                    }
                                    for k in 0..n_asym_ext {
                                        ua[(k, f_slot)] = vec_m[2 * (2 * k + 1)];
                                    }
                                } else {
                                    for k in 0..n_sym_ext {
                                        us[(k, 2 * f_slot)] = vec_m[4 * k];
                                        us[(k, 2 * f_slot + 1)] = vec_m[4 * k + 1];
                                    }
                                    for k in 0..n_asym_ext {
                                        ua[(k, 2 * f_slot)] = vec_m[2 * (2 * k + 1)];
                                        ua[(k, 2 * f_slot + 1)] = vec_m[2 * (2 * k + 1) + 1];
                                    }
                                }
                            }
                        };

                        if need_rot {
                            let zero_m = &s.zero_m[..std_len];
                            let u_tmp = &mut s.u_tmp[..ext_len];
                            let v_tmp = &mut s.v_tmp[..ext_len];
                            vdtuv_m(&self.geometry, m, vor_m, zero_m, u_tmp, v_tmp, trunc + 1);
                            if let Some(sl) = slot_u_rot {
                                pack_ext_wind(sl, u_tmp);
                            }
                            if let Some(sl) = slot_v_rot {
                                pack_ext_wind(sl, v_tmp);
                            }
                        }

                        if need_div {
                            let zero_m = &s.zero_m[..std_len];
                            let u_tmp = &mut s.u_tmp[..ext_len];
                            let v_tmp = &mut s.v_tmp[..ext_len];
                            vdtuv_m(&self.geometry, m, zero_m, div_m, u_tmp, v_tmp, trunc + 1);
                            if let Some(sl) = slot_u_div {
                                pack_ext_wind(sl, u_tmp);
                            }
                            if let Some(sl) = slot_v_div {
                                pack_ext_wind(sl, v_tmp);
                            }
                        }
                    }
                }

                // 3. Inverse Legendre DGEMMs while `sym_blocks[m]` / `asym_blocks[m]` stay hot.
                let fourier_sc = if sc_slots > 0 {
                    let p_sym = self.legendre.sym_blocks[m].as_ref().subcols(0, n_sym_sc);
                    matmul(
                        s.c_sym.as_mut_sub(idglu, kifc_sc),
                        Accum::Replace,
                        p_sym,
                        s.sc_sym.as_ref_sub(n_sym_sc, kifc_sc),
                        1.0_f64,
                        Par::Seq,
                    );
                    if n_asym_sc > 0 {
                        let p_asym = self.legendre.asym_blocks[m].as_ref().subcols(0, n_asym_sc);
                        matmul(
                            s.c_asym.as_mut_sub(idglu, kifc_sc),
                            Accum::Replace,
                            p_asym,
                            s.sc_asym.as_ref_sub(n_asym_sc, kifc_sc),
                            1.0_f64,
                            Par::Seq,
                        );
                    }
                    let c_sym = s.c_sym.as_ref_sub(idglu, kifc_sc);
                    let c_asym = if n_asym_sc > 0 {
                        Some(s.c_asym.as_ref_sub(idglu, kifc_sc))
                    } else {
                        None
                    };
                    assemble_nh_sh_fourier_m(
                        m,
                        nfld_sc_out,
                        idglu,
                        idglu,
                        2 * idglu,
                        false,
                        Some(c_sym),
                        c_asym,
                    )
                } else {
                    Vec::new()
                };

                let fourier_uv = if uv_slots > 0 {
                    matmul(
                        s.c_sym.as_mut_sub(idglu, kifc_uv),
                        Accum::Replace,
                        self.legendre.sym_blocks[m].as_ref(),
                        s.uv_out_sym.as_ref_sub(n_sym_ext, kifc_uv),
                        1.0_f64,
                        Par::Seq,
                    );
                    matmul(
                        s.c_asym.as_mut_sub(idglu, kifc_uv),
                        Accum::Replace,
                        self.legendre.asym_blocks[m].as_ref(),
                        s.uv_out_asym.as_ref_sub(n_asym_ext, kifc_uv),
                        1.0_f64,
                        Par::Seq,
                    );
                    let c_sym = s.c_sym.as_ref_sub(idglu, kifc_uv);
                    let c_asym = s.c_asym.as_ref_sub(idglu, kifc_uv);
                    assemble_nh_sh_fourier_m(
                        m,
                        nfld_uv_out,
                        idglu,
                        idglu,
                        2 * idglu,
                        false,
                        Some(c_sym),
                        Some(c_asym),
                    )
                } else {
                    Vec::new()
                };

                (fourier_sc, fourier_uv)
            };

            let per_m: Vec<(Vec<Complex64>, Vec<Complex64>)> =
                map_wavenumbers_balanced::<HelmholtzScratch, _, _>(trunc, use_par, compute_m);
            drop(fourier_u);
            drop(fourier_v);

            let (fourier_sc_by_m, fourier_uv_by_m): (Vec<Vec<Complex64>>, Vec<Vec<Complex64>>) =
                per_m.into_iter().unzip();

            // 4. Single fused FTINV + FSC + GM writeback pass across all active outputs (up to 8 -> 1).
            let range = p0 * npoints..p1 * npoints;
            let mut targets: Vec<FtinvTarget<'_, T>> = Vec::with_capacity(total_out_slots);
            if let (Some(sl), Some(buf)) = (slot_psi, out.psi.as_deref_mut()) {
                targets.push(FtinvTarget {
                    fourier_by_m: &fourier_sc_by_m,
                    field_offset: sl * cnt,
                    fsc_mode: FscMode::None,
                    gm_power: 0,
                    out_gp: &mut buf[range.clone()],
                });
            }
            if let (Some(sl), Some(buf)) = (slot_chi, out.chi.as_deref_mut()) {
                targets.push(FtinvTarget {
                    fourier_by_m: &fourier_sc_by_m,
                    field_offset: sl * cnt,
                    fsc_mode: FscMode::None,
                    gm_power: 0,
                    out_gp: &mut buf[range.clone()],
                });
            }
            if let (Some(sl), Some(buf)) = (slot_vo, out.vo.as_deref_mut()) {
                targets.push(FtinvTarget {
                    fourier_by_m: &fourier_sc_by_m,
                    field_offset: sl * cnt,
                    fsc_mode: FscMode::None,
                    gm_power: 2,
                    out_gp: &mut buf[range.clone()],
                });
            }
            if let (Some(sl), Some(buf)) = (slot_div, out.div.as_deref_mut()) {
                targets.push(FtinvTarget {
                    fourier_by_m: &fourier_sc_by_m,
                    field_offset: sl * cnt,
                    fsc_mode: FscMode::None,
                    gm_power: 2,
                    out_gp: &mut buf[range.clone()],
                });
            }
            if let (Some(sl), Some(buf)) = (slot_u_rot, out.u_rot.as_deref_mut()) {
                targets.push(FtinvTarget {
                    fourier_by_m: &fourier_uv_by_m,
                    field_offset: sl * cnt,
                    fsc_mode: FscMode::ScaleRacthe,
                    gm_power: 1,
                    out_gp: &mut buf[range.clone()],
                });
            }
            if let (Some(sl), Some(buf)) = (slot_v_rot, out.v_rot.as_deref_mut()) {
                targets.push(FtinvTarget {
                    fourier_by_m: &fourier_uv_by_m,
                    field_offset: sl * cnt,
                    fsc_mode: FscMode::ScaleRacthe,
                    gm_power: 1,
                    out_gp: &mut buf[range.clone()],
                });
            }
            if let (Some(sl), Some(buf)) = (slot_u_div, out.u_div.as_deref_mut()) {
                targets.push(FtinvTarget {
                    fourier_by_m: &fourier_uv_by_m,
                    field_offset: sl * cnt,
                    fsc_mode: FscMode::ScaleRacthe,
                    gm_power: 1,
                    out_gp: &mut buf[range.clone()],
                });
            }
            if let (Some(sl), Some(buf)) = (slot_v_div, out.v_div.as_deref_mut()) {
                targets.push(FtinvTarget {
                    fourier_by_m: &fourier_uv_by_m,
                    field_offset: sl * cnt,
                    fsc_mode: FscMode::ScaleRacthe,
                    gm_power: 1,
                    out_gp: &mut buf[range.clone()],
                });
            }
            self.ftinv_multi_from_m_chunk(&mut targets, cnt, gm)?;

            p0 = p1;
        }

        Ok(())
    }

    /// Single-pass grid-point streamfunction and velocity potential `(psi, chi)` from `(u, v)`.
    ///
    /// Thin wrapper over [`Self::helmholtz_decompose_into`] requesting only `psi` and `chi`
    /// (both shaped `(nfld, npoints)`).
    pub fn streamfunction_velocity_potential_into<T: FullposFloat>(
        &self,
        u: &[T],
        v: &[T],
        nfld: usize,
        gm: MapFactor<'_>,
        out_psi: &mut [T],
        out_chi: &mut [T],
    ) -> Result<()> {
        self.helmholtz_decompose_into(
            u,
            v,
            nfld,
            gm,
            HelmholtzOutputs {
                psi: Some(out_psi),
                chi: Some(out_chi),
                u_rot: None,
                v_rot: None,
                u_div: None,
                v_div: None,
                vo: None,
                div: None,
                ke: None,
            },
        )
    }

    /// Single-pass bounded-chunk fused grid-point kinetic energy spectrum `(total, rotational, divergent)`
    /// directly from `(u, v)` `(nfld, npoints)` via `FTDIR -> LEDIR -> UVTVD -> Parseval KE reduction`,
    /// writing into caller-supplied `(nfld, trunc + 1)` slices without allocating full-3D spectral
    /// `(vor_spec, div_spec)` arrays.
    #[allow(clippy::too_many_arguments)]
    pub fn kinetic_energy_spectrum_grid_into<T: FullposFloat>(
        &self,
        u: &[T],
        v: &[T],
        nfld: usize,
        gm: MapFactor<'_>,
        out_total: &mut [f64],
        out_rot: &mut [f64],
        out_div: &mut [f64],
    ) -> Result<()> {
        let npoints = self.geometry.grid.npoints;
        let nlat = self.geometry.grid.nlat;
        let trunc = self.geometry.trunc;
        let nspec2 = self.geometry.nspec2;
        let stride = trunc + 1;
        let expected_in = nfld.checked_mul(npoints).ok_or_else(|| {
            FullposError::InvalidArgument("wind buffer size overflow".to_string())
        })?;
        let expected_out = nfld.checked_mul(stride).ok_or_else(|| {
            FullposError::InvalidArgument("kinetic energy spectrum size overflow".to_string())
        })?;

        if u.len() != expected_in || v.len() != expected_in {
            return Err(FullposError::dim_mismatch(
                format!("{expected_in} wind grid points ({nfld} x {npoints})"),
                format!("u={}, v={}", u.len(), v.len()),
            ));
        }
        if out_total.len() != expected_out
            || out_rot.len() != expected_out
            || out_div.len() != expected_out
        {
            return Err(FullposError::dim_mismatch(
                format!("{expected_out} spectrum values ({nfld} x {stride})"),
                format!(
                    "total={}, rot={}, div={}",
                    out_total.len(),
                    out_rot.len(),
                    out_div.len()
                ),
            ));
        }
        if nfld == 0 {
            return Ok(());
        }

        let half_ra2 = 0.5_f64 * RA * RA;
        let mut ke_scale = vec![0.0_f64; stride];
        for (n, slot) in ke_scale.iter_mut().enumerate().skip(1) {
            let nf = n as f64;
            *slot = half_ra2 / (nf * (nf + 1.0_f64));
        }

        // Factor 3 keeps Fourier (u, v) + per-m energy scratch strictly <= TARGET_FOURIER_SCRATCH_BYTES.
        let pair_chunk = self.choose_field_chunk(nfld, 3);
        let mut p0 = 0_usize;
        while p0 < nfld {
            let p1 = (p0 + pair_chunk).min(nfld);
            let cnt = p1 - p0;
            let nfld_uv = 2 * cnt;

            let (fourier_u, fourier_v) = self.ftdir_pair_chunk_with_inv_gm(
                &u[p0 * npoints..p1 * npoints],
                &v[p0 * npoints..p1 * npoints],
                cnt,
                gm,
            )?;

            let use_par = should_parallelize(
                nfld_uv
                    .saturating_mul(nspec2)
                    .saturating_mul(self.legendre.ndgnh),
            );

            let compute_m = |s: &mut KeSpectrumScratch, m: usize| -> (Vec<f64>, Vec<f64>) {
                let n_deg = trunc + 1 - m;
                let mut rot_m = vec![0.0_f64; cnt * n_deg];
                let mut div_m = vec![0.0_f64; cnt * n_deg];
                let idglu = self.geometry.ndglu[m];
                if idglu == 0 {
                    return (rot_m, div_m);
                }
                let isl = self.geometry.lat_starts[m];
                let n_sym_ext = self.legendre.n_sym_ext(m);
                let n_asym_ext = self.legendre.n_asym_ext(m);
                let kifc = if m == 0 { nfld_uv } else { 2 * nfld_uv };

                {
                    let mut b_sym_t = s.b_sym.as_mut_sub(kifc, idglu);
                    let mut b_asym_t = s.b_asym.as_mut_sub(kifc, idglu);
                    let m_base = m * cnt;
                    for j in 0..idglu {
                        let jgl_n = isl + j;
                        let jgl_s = nlat - 1 - jgl_n;
                        let rw = self.quadrature.racthe[jgl_n] * self.quadrature.weights[jgl_n];
                        let un = &fourier_u[jgl_n][m_base..m_base + cnt];
                        let us = &fourier_u[jgl_s][m_base..m_base + cnt];
                        let vn = &fourier_v[jgl_n][m_base..m_base + cnt];
                        let vs = &fourier_v[jgl_s][m_base..m_base + cnt];

                        if m == 0 {
                            for lp in 0..cnt {
                                let fu = lp;
                                let fv = cnt + lp;
                                let unr = un[lp].re;
                                let usr = us[lp].re;
                                let vnr = vn[lp].re;
                                let vsr = vs[lp].re;
                                b_sym_t[(fu, j)] = (unr + usr) * rw;
                                b_asym_t[(fu, j)] = (unr - usr) * rw;
                                b_sym_t[(fv, j)] = (vnr + vsr) * rw;
                                b_asym_t[(fv, j)] = (vnr - vsr) * rw;
                            }
                        } else {
                            for lp in 0..cnt {
                                let fu = lp;
                                let fv = cnt + lp;
                                let unc = un[lp];
                                let usc = us[lp];
                                let vnc = vn[lp];
                                let vsc = vs[lp];
                                b_sym_t[(2 * fu, j)] = (unc.re + usc.re) * rw;
                                b_sym_t[(2 * fu + 1, j)] = (unc.im + usc.im) * rw;
                                b_asym_t[(2 * fu, j)] = (unc.re - usc.re) * rw;
                                b_asym_t[(2 * fu + 1, j)] = (unc.im - usc.im) * rw;
                                b_sym_t[(2 * fv, j)] = (vnc.re + vsc.re) * rw;
                                b_sym_t[(2 * fv + 1, j)] = (vnc.im + vsc.im) * rw;
                                b_asym_t[(2 * fv, j)] = (vnc.re - vsc.re) * rw;
                                b_asym_t[(2 * fv + 1, j)] = (vnc.im - vsc.im) * rw;
                            }
                        }
                    }
                }

                matmul(
                    s.uv_sym.as_mut_sub(n_sym_ext, kifc),
                    Accum::Replace,
                    self.legendre.sym_blocks[m].as_ref().transpose(),
                    s.b_sym.as_ref_sub(kifc, idglu).transpose(),
                    1.0_f64,
                    Par::Seq,
                );
                matmul(
                    s.uv_asym.as_mut_sub(n_asym_ext, kifc),
                    Accum::Replace,
                    self.legendre.asym_blocks[m].as_ref().transpose(),
                    s.b_asym.as_ref_sub(kifc, idglu).transpose(),
                    1.0_f64,
                    Par::Seq,
                );

                let ext_len = 2 * (trunc + 2 - m);
                let std_len = 2 * n_deg;
                if s.u_m.len() < ext_len {
                    s.u_m.resize(ext_len, 0.0_f64);
                }
                if s.v_m.len() < ext_len {
                    s.v_m.resize(ext_len, 0.0_f64);
                }
                if s.vor_m.len() < std_len {
                    s.vor_m.resize(std_len, 0.0_f64);
                }
                if s.div_m.len() < std_len {
                    s.div_m.resize(std_len, 0.0_f64);
                }

                let u_v_sym = s.uv_sym.as_ref_sub(n_sym_ext, kifc);
                let u_v_asym = s.uv_asym.as_ref_sub(n_asym_ext, kifc);
                let u_m = &mut s.u_m[..ext_len];
                let v_m = &mut s.v_m[..ext_len];
                let vor_m = &mut s.vor_m[..std_len];
                let div_m_buf = &mut s.div_m[..std_len];

                for lp in 0..cnt {
                    let fu = lp;
                    let fv = cnt + lp;
                    if m == 0 {
                        for k in 0..n_sym_ext {
                            u_m[4 * k] = u_v_sym[(k, fu)];
                            u_m[4 * k + 1] = 0.0_f64;
                            v_m[4 * k] = u_v_sym[(k, fv)];
                            v_m[4 * k + 1] = 0.0_f64;
                        }
                        for k in 0..n_asym_ext {
                            u_m[2 * (2 * k + 1)] = u_v_asym[(k, fu)];
                            u_m[2 * (2 * k + 1) + 1] = 0.0_f64;
                            v_m[2 * (2 * k + 1)] = u_v_asym[(k, fv)];
                            v_m[2 * (2 * k + 1) + 1] = 0.0_f64;
                        }
                    } else {
                        for k in 0..n_sym_ext {
                            u_m[4 * k] = u_v_sym[(k, 2 * fu)];
                            u_m[4 * k + 1] = u_v_sym[(k, 2 * fu + 1)];
                            v_m[4 * k] = u_v_sym[(k, 2 * fv)];
                            v_m[4 * k + 1] = u_v_sym[(k, 2 * fv + 1)];
                        }
                        for k in 0..n_asym_ext {
                            u_m[2 * (2 * k + 1)] = u_v_asym[(k, 2 * fu)];
                            u_m[2 * (2 * k + 1) + 1] = u_v_asym[(k, 2 * fu + 1)];
                            v_m[2 * (2 * k + 1)] = u_v_asym[(k, 2 * fv)];
                            v_m[2 * (2 * k + 1) + 1] = u_v_asym[(k, 2 * fv + 1)];
                        }
                    }

                    uvtvd_m(&self.geometry, m, u_m, v_m, trunc + 1, vor_m, div_m_buf);

                    let rot_lp = &mut rot_m[lp * n_deg..(lp + 1) * n_deg];
                    let div_lp = &mut div_m[lp * n_deg..(lp + 1) * n_deg];
                    if m == 0 {
                        for k in 0..n_deg {
                            let vr = vor_m[2 * k];
                            let dr = div_m_buf[2 * k];
                            rot_lp[k] = vr * vr;
                            div_lp[k] = dr * dr;
                        }
                    } else {
                        for k in 0..n_deg {
                            let vr = vor_m[2 * k];
                            let vi = vor_m[2 * k + 1];
                            let dr = div_m_buf[2 * k];
                            let di = div_m_buf[2 * k + 1];
                            rot_lp[k] = 2.0_f64 * (vr * vr + vi * vi);
                            div_lp[k] = 2.0_f64 * (dr * dr + di * di);
                        }
                    }
                }
                (rot_m, div_m)
            };

            let per_m: Vec<(Vec<f64>, Vec<f64>)> =
                map_wavenumbers_balanced::<KeSpectrumScratch, _, _>(trunc, use_par, compute_m);
            drop(fourier_u);
            drop(fourier_v);

            // Deterministic m = 0..=trunc accumulation matching `kinetic_energy_spectrum_spectral` bit-for-bit.
            let tot_chunk = &mut out_total[p0 * stride..p1 * stride];
            let rot_chunk = &mut out_rot[p0 * stride..p1 * stride];
            let div_chunk = &mut out_div[p0 * stride..p1 * stride];

            let reduce_field =
                |lp: usize, tot_f: &mut [f64], rot_f: &mut [f64], div_f: &mut [f64]| {
                    rot_f.copy_from_slice(&per_m[0].0[lp * stride..(lp + 1) * stride]);
                    div_f.copy_from_slice(&per_m[0].1[lp * stride..(lp + 1) * stride]);
                    for (m, (rm, dm)) in per_m.iter().enumerate().skip(1) {
                        let n_deg = trunc + 1 - m;
                        let r_src = &rm[lp * n_deg..(lp + 1) * n_deg];
                        let d_src = &dm[lp * n_deg..(lp + 1) * n_deg];
                        for k in 0..n_deg {
                            rot_f[m + k] += r_src[k];
                            div_f[m + k] += d_src[k];
                        }
                    }
                    rot_f[0] = 0.0_f64;
                    div_f[0] = 0.0_f64;
                    tot_f[0] = 0.0_f64;
                    for n in 1..=trunc {
                        let s = ke_scale[n];
                        let er = rot_f[n] * s;
                        let ed = div_f[n] * s;
                        rot_f[n] = er;
                        div_f[n] = ed;
                        tot_f[n] = er + ed;
                    }
                };

            if use_par && cnt > 1 {
                tot_chunk
                    .par_chunks_exact_mut(stride)
                    .zip(rot_chunk.par_chunks_exact_mut(stride))
                    .zip(div_chunk.par_chunks_exact_mut(stride))
                    .enumerate()
                    .for_each(|(lp, ((t, r), d))| reduce_field(lp, t, r, d));
            } else {
                tot_chunk
                    .chunks_exact_mut(stride)
                    .zip(rot_chunk.chunks_exact_mut(stride))
                    .zip(div_chunk.chunks_exact_mut(stride))
                    .enumerate()
                    .for_each(|(lp, ((t, r), d))| reduce_field(lp, t, r, d));
            }

            p0 = p1;
        }
        Ok(())
    }

    /// Allocating wrapper around [`Self::kinetic_energy_spectrum_grid_into`].
    pub fn kinetic_energy_spectrum_grid<T: FullposFloat>(
        &self,
        u: &[T],
        v: &[T],
        nfld: usize,
        gm: MapFactor<'_>,
    ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>)> {
        let stride = self.geometry.trunc + 1;
        let total_out = nfld.checked_mul(stride).ok_or_else(|| {
            FullposError::InvalidArgument("kinetic energy spectrum size overflow".to_string())
        })?;
        let mut total = vec![0.0_f64; total_out];
        let mut rotational = vec![0.0_f64; total_out];
        let mut divergent = vec![0.0_f64; total_out];
        self.kinetic_energy_spectrum_grid_into(
            u,
            v,
            nfld,
            gm,
            &mut total,
            &mut rotational,
            &mut divergent,
        )?;
        Ok((total, rotational, divergent))
    }
}

#[cfg(test)]
mod tests {
    use core::f64::consts::PI;

    use super::*;

    fn synthetic_bandlimited_vordiv(trunc: usize, nfld: usize) -> (Vec<f64>, Vec<f64>) {
        let nspec2 = nspec2_for_truncation(trunc).unwrap();
        let mut vor = vec![0.0_f64; nfld * nspec2];
        let mut div = vec![0.0_f64; nfld * nspec2];
        for f in 0..nfld {
            let mut pos = 0_usize;
            for m in 0..=trunc {
                for n in m..=trunc {
                    if n >= 1 {
                        let scale = 1.0e-5 / ((n as f64) * (n as f64) + 1.0);
                        let phase = (f as f64 + 1.0) * 0.73 + (m as f64) * 0.41 + (n as f64) * 0.19;
                        vor[f * nspec2 + pos] = scale * phase.sin();
                        div[f * nspec2 + pos] = 0.6 * scale * (1.3 * phase).cos();
                        if m > 0 {
                            vor[f * nspec2 + pos + 1] = scale * (0.9 * phase).cos();
                            div[f * nspec2 + pos + 1] = 0.6 * scale * (1.1 * phase).sin();
                        }
                    }
                    pos += 2;
                }
            }
        }
        (vor, div)
    }

    fn assert_ke_spectrum_close(
        actual: &[f64],
        expected: &[f64],
        ke_peak: f64,
        tol: f64,
        label: &str,
        kind: &str,
    ) {
        assert_eq!(
            actual.len(),
            expected.len(),
            "{label}: {kind} length mismatch"
        );
        let bound = tol * ke_peak.max(1.0e-30);
        for (idx, (&a, &b)) in actual.iter().zip(expected).enumerate() {
            let diff = (a - b).abs();
            assert!(
                diff <= bound,
                "{label}: {kind}[{idx}] mismatch actual={a:e}, expected={b:e}, abs={diff:e}, rel_peak={:e}",
                diff / ke_peak.max(1.0e-30)
            );
        }
    }

    #[test]
    fn helmholtz_identity_and_pure_modes_exact_on_regular_and_octahedral() {
        let _rc_guard = crate::read_runtime_config_lock();
        let cases = [
            (GaussianGridSpec::regular(32, 64).unwrap(), 15_usize),
            (GaussianGridSpec::octahedral(32).unwrap(), 15_usize),
            (GaussianGridSpec::octahedral(64).unwrap(), 31_usize),
        ];

        for (grid, trunc) in cases {
            let plan = SpectralPlan::build(grid.clone(), trunc).unwrap();
            let npoints = grid.npoints;
            let nspec2 = plan.geometry.nspec2;
            let nfld = 3_usize;
            let (vor_spec, div_spec) = synthetic_bandlimited_vordiv(trunc, nfld);
            let uv = plan.vordiv_synthesis(&vor_spec, &div_spec, nfld).unwrap();
            let u = &uv[..nfld * npoints];
            let v = &uv[nfld * npoints..];

            let mut psi = vec![0.0_f64; nfld * npoints];
            let mut chi = vec![0.0_f64; nfld * npoints];
            let mut u_rot = vec![0.0_f64; nfld * npoints];
            let mut v_rot = vec![0.0_f64; nfld * npoints];
            let mut u_div = vec![0.0_f64; nfld * npoints];
            let mut v_div = vec![0.0_f64; nfld * npoints];
            let mut vo = vec![0.0_f64; nfld * npoints];
            let mut div = vec![0.0_f64; nfld * npoints];
            let mut ke = vec![0.0_f64; nfld * npoints];

            plan.helmholtz_decompose_into(
                u,
                v,
                nfld,
                MapFactor::Uniform,
                HelmholtzOutputs {
                    psi: Some(&mut psi),
                    chi: Some(&mut chi),
                    u_rot: Some(&mut u_rot),
                    v_rot: Some(&mut v_rot),
                    u_div: Some(&mut u_div),
                    v_div: Some(&mut v_div),
                    vo: Some(&mut vo),
                    div: Some(&mut div),
                    ke: Some(&mut ke),
                },
            )
            .unwrap();

            // 1. Exact Helmholtz identity: u_rot + u_div == u, v_rot + v_div == v (< 1e-12 rel).
            let max_u = u.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
            let max_v = v.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
            let err_u = u
                .iter()
                .zip(u_rot.iter().zip(&u_div))
                .map(|(&ui, (&ur, &ud))| (ui - (ur + ud)).abs())
                .fold(0.0_f64, f64::max);
            let err_v = v
                .iter()
                .zip(v_rot.iter().zip(&v_div))
                .map(|(&vi, (&vr, &vd))| (vi - (vr + vd)).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                err_u / max_u < 1e-12 && err_v / max_v < 1e-12,
                "npoints={npoints} T{trunc}: rel err_u={:e}, err_v={:e}",
                err_u / max_u,
                err_v / max_v
            );

            // 2. Compare psi & chi against direct fpuv2kp_spectral -> synthesis (< 1e-12 rel).
            let (psi_s, chi_s) = fpuv2kp_spectral(&vor_spec, &div_spec, nfld, trunc).unwrap();
            let psi_ref = plan.synthesis(&psi_s, nfld).unwrap();
            let chi_ref = plan.synthesis(&chi_s, nfld).unwrap();
            let max_psi = psi_ref.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
            let max_chi = chi_ref.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
            let err_psi = psi
                .iter()
                .zip(&psi_ref)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let err_chi = chi
                .iter()
                .zip(&chi_ref)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                err_psi / max_psi < 1e-12 && err_chi / max_chi < 1e-12,
                "npoints={npoints}: rel psi={:e}, chi={:e}",
                err_psi / max_psi,
                err_chi / max_chi
            );

            // 3. Kinetic energy exact identity.
            let err_ke = ke
                .iter()
                .zip(u.iter().zip(v))
                .map(|(&k, (&ui, &vi))| (k - 0.5 * (ui * ui + vi * vi)).abs())
                .fold(0.0_f64, f64::max);
            assert!(err_ke < 1e-14);

            // 4. Pure rotational wind has chi == 0, div == 0, u_div == 0, v_div == 0 (< 1e-12).
            let zero_spec = vec![0.0_f64; nfld * nspec2];
            let uv_pure_rot = plan.vordiv_synthesis(&vor_spec, &zero_spec, nfld).unwrap();
            let mut pr_chi = vec![0.0_f64; nfld * npoints];
            let mut pr_div = vec![0.0_f64; nfld * npoints];
            let mut pr_udiv = vec![0.0_f64; nfld * npoints];
            let mut pr_vdiv = vec![0.0_f64; nfld * npoints];
            plan.helmholtz_decompose_into(
                &uv_pure_rot[..nfld * npoints],
                &uv_pure_rot[nfld * npoints..],
                nfld,
                MapFactor::Uniform,
                HelmholtzOutputs {
                    psi: None,
                    chi: Some(&mut pr_chi),
                    u_rot: None,
                    v_rot: None,
                    u_div: Some(&mut pr_udiv),
                    v_div: Some(&mut pr_vdiv),
                    vo: None,
                    div: Some(&mut pr_div),
                    ke: None,
                },
            )
            .unwrap();
            assert!(pr_udiv.iter().map(|x| x.abs()).fold(0.0, f64::max) / max_u < 1e-12);
            assert!(pr_vdiv.iter().map(|x| x.abs()).fold(0.0, f64::max) / max_v < 1e-12);
            assert!(pr_chi.iter().map(|x| x.abs()).fold(0.0, f64::max) / max_psi < 1e-12);
            assert!(pr_div.iter().map(|x| x.abs()).fold(0.0, f64::max) < 1e-16);

            // 5. Pure divergent wind has psi == 0, vo == 0, u_rot == 0, v_rot == 0 (< 1e-12).
            let uv_pure_div = plan.vordiv_synthesis(&zero_spec, &div_spec, nfld).unwrap();
            let mut pd_psi = vec![0.0_f64; nfld * npoints];
            let mut pd_vo = vec![0.0_f64; nfld * npoints];
            let mut pd_urot = vec![0.0_f64; nfld * npoints];
            let mut pd_vrot = vec![0.0_f64; nfld * npoints];
            plan.helmholtz_decompose_into(
                &uv_pure_div[..nfld * npoints],
                &uv_pure_div[nfld * npoints..],
                nfld,
                MapFactor::Uniform,
                HelmholtzOutputs {
                    psi: Some(&mut pd_psi),
                    chi: None,
                    u_rot: Some(&mut pd_urot),
                    v_rot: Some(&mut pd_vrot),
                    u_div: None,
                    v_div: None,
                    vo: Some(&mut pd_vo),
                    div: None,
                    ke: None,
                },
            )
            .unwrap();
            assert!(pd_urot.iter().map(|x| x.abs()).fold(0.0, f64::max) / max_u < 1e-12);
            assert!(pd_vrot.iter().map(|x| x.abs()).fold(0.0, f64::max) / max_v < 1e-12);
            assert!(pd_psi.iter().map(|x| x.abs()).fold(0.0, f64::max) / max_chi < 1e-12);
            assert!(pd_vo.iter().map(|x| x.abs()).fold(0.0, f64::max) < 1e-16);
        }
    }

    #[test]
    fn analytic_solid_body_rotation_and_dipole_potentials_match_to_1e_13() {
        let _rc_guard = crate::read_runtime_config_lock();
        let grid = GaussianGridSpec::regular(32, 64).unwrap();
        let plan = SpectralPlan::build(grid.clone(), 15).unwrap();
        let npoints = grid.npoints;
        let u0 = 25.0_f64;
        let chi0 = 1.5e7_f64;

        // Combined solid-body rotation (psi = -u0 * RA * sin(lat)) + meridional dipole (chi = chi0 * sin(lat)):
        // u = u0 * cos(lat), v = (chi0 / RA) * cos(lat)
        let mut u = Vec::with_capacity(npoints);
        let mut v = Vec::with_capacity(npoints);
        let mut expected_psi = Vec::with_capacity(npoints);
        let mut expected_chi = Vec::with_capacity(npoints);
        let mut expected_vo = Vec::with_capacity(npoints);
        let mut expected_div = Vec::with_capacity(npoints);
        for (jgl, &nlon) in grid.nloen.iter().enumerate() {
            let mu = plan.quadrature.mu[jgl];
            let cos_lat = (1.0 - mu * mu).sqrt();
            for _ in 0..nlon {
                u.push(u0 * cos_lat);
                v.push((chi0 / RA) * cos_lat);
                expected_psi.push(-u0 * RA * mu);
                expected_chi.push(chi0 * mu);
                expected_vo.push(2.0 * u0 * mu / RA);
                expected_div.push(-2.0 * chi0 * mu / (RA * RA));
            }
        }

        let mut psi = vec![0.0_f64; npoints];
        let mut chi = vec![0.0_f64; npoints];
        let mut u_rot = vec![0.0_f64; npoints];
        let mut v_rot = vec![0.0_f64; npoints];
        let mut u_div = vec![0.0_f64; npoints];
        let mut v_div = vec![0.0_f64; npoints];
        let mut vo = vec![0.0_f64; npoints];
        let mut div = vec![0.0_f64; npoints];

        plan.helmholtz_decompose_into(
            &u,
            &v,
            1,
            MapFactor::Uniform,
            HelmholtzOutputs {
                psi: Some(&mut psi),
                chi: Some(&mut chi),
                u_rot: Some(&mut u_rot),
                v_rot: Some(&mut v_rot),
                u_div: Some(&mut u_div),
                v_div: Some(&mut v_div),
                vo: Some(&mut vo),
                div: Some(&mut div),
                ke: None,
            },
        )
        .unwrap();

        let rel_err = |got: &[f64], exp: &[f64]| {
            let scale = exp.iter().map(|x| x.abs()).fold(0.0_f64, f64::max).max(1.0);
            got.iter()
                .zip(exp)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max)
                / scale
        };

        assert!(rel_err(&psi, &expected_psi) < 1e-13);
        assert!(rel_err(&chi, &expected_chi) < 1e-13);
        assert!(rel_err(&u_rot, &u) < 1e-13);
        assert!(v_rot.iter().map(|x| x.abs()).fold(0.0, f64::max) < 1e-13);
        assert!(u_div.iter().map(|x| x.abs()).fold(0.0, f64::max) < 1e-13);
        assert!(rel_err(&v_div, &v) < 1e-13);
        assert!(rel_err(&vo, &expected_vo) < 1e-13);
        assert!(rel_err(&div, &expected_div) < 1e-13);
    }

    #[test]
    fn stretched_map_factor_helmholtz_preserves_identity_and_physical_scaling() {
        let _rc_guard = crate::read_runtime_config_lock();
        let grid = GaussianGridSpec::regular(32, 64).unwrap();
        let plan = SpectralPlan::build(grid.clone(), 15).unwrap();
        let npoints = grid.npoints;
        let gm_lat = stretched_map_factor_per_lat(&plan.quadrature, 1.8).unwrap();
        let gm_grid = stretched_map_factor_grid(&plan.quadrature, &grid, 1.8).unwrap();

        // Construct reduced band-limited wind `(u_red, v_red)` and physical wind `(gm * u_red, gm * v_red)`.
        let (vor_red_spec, div_red_spec) = synthetic_bandlimited_vordiv(15, 2);
        let uv_red = plan
            .vordiv_synthesis(&vor_red_spec, &div_red_spec, 2)
            .unwrap();
        let mut u_phys = vec![0.0_f64; 2 * npoints];
        let mut v_phys = vec![0.0_f64; 2 * npoints];
        for f in 0..2 {
            for i in 0..npoints {
                u_phys[f * npoints + i] = uv_red[f * npoints + i] * gm_grid[i];
                v_phys[f * npoints + i] = uv_red[(2 + f) * npoints + i] * gm_grid[i];
            }
        }

        let mut psi = vec![0.0_f64; 2 * npoints];
        let mut chi = vec![0.0_f64; 2 * npoints];
        let mut u_rot = vec![0.0_f64; 2 * npoints];
        let mut v_rot = vec![0.0_f64; 2 * npoints];
        let mut u_div = vec![0.0_f64; 2 * npoints];
        let mut v_div = vec![0.0_f64; 2 * npoints];
        let mut vo_phys = vec![0.0_f64; 2 * npoints];
        let mut div_phys = vec![0.0_f64; 2 * npoints];

        plan.helmholtz_decompose_into(
            &u_phys,
            &v_phys,
            2,
            MapFactor::PerLat(&gm_lat),
            HelmholtzOutputs {
                psi: Some(&mut psi),
                chi: Some(&mut chi),
                u_rot: Some(&mut u_rot),
                v_rot: Some(&mut v_rot),
                u_div: Some(&mut u_div),
                v_div: Some(&mut v_div),
                vo: Some(&mut vo_phys),
                div: Some(&mut div_phys),
                ke: None,
            },
        )
        .unwrap();

        // u_rot + u_div == u_phys, v_rot + v_div == v_phys, and vo_phys == gm^2 * vo_red.
        let max_u = u_phys.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        let err_u = u_phys
            .iter()
            .zip(u_rot.iter().zip(&u_div))
            .map(|(&u, (&ur, &ud))| (u - (ur + ud)).abs())
            .fold(0.0_f64, f64::max);
        let err_v = v_phys
            .iter()
            .zip(v_rot.iter().zip(&v_div))
            .map(|(&v, (&vr, &vd))| (v - (vr + vd)).abs())
            .fold(0.0_f64, f64::max);
        assert!(err_u / max_u < 1e-13 && err_v / max_u < 1e-13);

        let vo_red_grid = plan.synthesis(&vor_red_spec, 2).unwrap();
        let max_vo = vo_phys.iter().map(|x| x.abs()).fold(0.0_f64, f64::max);
        let mut err_vo = 0.0_f64;
        for f in 0..2 {
            for i in 0..npoints {
                let expected = vo_red_grid[f * npoints + i] * gm_grid[i] * gm_grid[i];
                err_vo = err_vo.max((vo_phys[f * npoints + i] - expected).abs());
            }
        }
        assert!(err_vo / max_vo < 1e-13);
    }

    #[test]
    fn spectral_norms_satisfy_parseval_and_ke_identities() {
        let _rc_guard = crate::read_runtime_config_lock();
        let grid = GaussianGridSpec::regular(32, 64).unwrap();
        let trunc = 15_usize;
        let plan = SpectralPlan::build(grid.clone(), trunc).unwrap();
        let nspec2 = plan.geometry.nspec2;
        let nfld = 3_usize;

        // 1. Scalar Parseval identity: spec_rms == grid_area_rms (< 1e-13).
        let mut coeffs = vec![0.0_f64; nfld * nspec2];
        for f in 0..nfld {
            let mut pos = 0_usize;
            for m in 0..=trunc {
                for n in m..=trunc {
                    let arg = 0.27 * (n as f64) + 0.53 * (m as f64) + (f as f64 + 1.0) * PI * 0.2;
                    coeffs[f * nspec2 + pos] = arg.cos() / ((n + 1) as f64);
                    if m > 0 {
                        coeffs[f * nspec2 + pos + 1] = arg.sin() / ((n + 1) as f64);
                    }
                    pos += 2;
                }
            }
        }

        let grid_vals = plan.synthesis(&coeffs, nfld).unwrap();
        let gp_rms = plan.grid_area_rms(&grid_vals, nfld).unwrap();
        let norms = spectral_norms(&coeffs, nfld, trunc, None, false).unwrap();

        for f in 0..nfld {
            assert!(
                (norms.rms[f] - gp_rms[f]).abs() / gp_rms[f] < 1e-13,
                "field {f}: spec_rms={}, gp_rms={}",
                norms.rms[f],
                gp_rms[f]
            );
            let sum_n: f64 = norms.energy_by_n[f * (trunc + 1)..(f + 1) * (trunc + 1)]
                .iter()
                .sum();
            let sum_m: f64 = norms.energy_by_m[f * (trunc + 1)..(f + 1) * (trunc + 1)]
                .iter()
                .sum();
            assert!((sum_n - norms.total_energy[f]).abs() < 1e-14);
            assert!((sum_m - norms.total_energy[f]).abs() < 1e-14);
        }

        // 2. Kinetic energy spectral norm via metric `-rlapin[n]` == 2 * area_mean(KE).
        let (vor_s, div_s) = synthetic_bandlimited_vordiv(trunc, 2);
        let uv = plan.vordiv_synthesis(&vor_s, &div_s, 2).unwrap();
        let npoints = grid.npoints;
        let u_rms = plan.grid_area_rms(&uv[..2 * npoints], 2).unwrap();
        let v_rms = plan.grid_area_rms(&uv[2 * npoints..], 2).unwrap();

        let ke_metric: Vec<f64> = (0..=trunc).map(|n| -plan.geometry.rlapin[n]).collect();
        let vor_ke = spectral_norms(&vor_s, 2, trunc, Some(&ke_metric), false).unwrap();
        let div_ke = spectral_norms(&div_s, 2, trunc, Some(&ke_metric), false).unwrap();
        for f in 0..2 {
            let gp_mean_speed_sq = u_rms[f] * u_rms[f] + v_rms[f] * v_rms[f];
            let spec_mean_speed_sq = vor_ke.total_energy[f] + div_ke.total_energy[f];
            assert!(
                (spec_mean_speed_sq - gp_mean_speed_sq).abs() / gp_mean_speed_sq < 1e-13,
                "field {f}: spec={spec_mean_speed_sq:e}, gp={gp_mean_speed_sq:e}"
            );
        }
    }

    #[test]
    fn kinetic_energy_spectrum_parseval_and_fused_grid_parity() {
        let _rc_guard = crate::read_runtime_config_lock();
        let cases = [
            (GaussianGridSpec::regular(32, 64).unwrap(), 15_usize, "F16"),
            (GaussianGridSpec::octahedral(32).unwrap(), 15_usize, "O16"),
            (GaussianGridSpec::octahedral(64).unwrap(), 31_usize, "O32"),
        ];

        for (grid, trunc, label) in cases {
            let plan = SpectralPlan::build(grid.clone(), trunc).unwrap();
            let npoints = grid.npoints;
            let nspec2 = plan.geometry.nspec2;
            let stride = trunc + 1;
            let nfld = 4_usize;
            let (vor_s, div_s) = synthetic_bandlimited_vordiv(trunc, nfld);
            let zero_s = vec![0.0_f64; nfld * nspec2];

            // 1. Mixed rotational + divergent wind: exact Parseval + bit-exact E_tot == E_rot + E_div.
            let uv = plan.vordiv_synthesis(&vor_s, &div_s, nfld).unwrap();
            let u = &uv[..nfld * npoints];
            let v = &uv[nfld * npoints..];
            let u_rms = plan.grid_area_rms(u, nfld).unwrap();
            let v_rms = plan.grid_area_rms(v, nfld).unwrap();

            let (tot_s, rot_s, div_e_s) =
                kinetic_energy_spectrum_spectral(&vor_s, &div_s, nfld, trunc).unwrap();
            let (tot_g, rot_g, div_e_g) = plan
                .kinetic_energy_spectrum_grid(u, v, nfld, MapFactor::Uniform)
                .unwrap();

            // Check fused gridpath (`choose_field_chunk(nfld, 3)`) matches `uv_to_vordiv -> spectral`
            // (`choose_field_chunk(nfld, 2)`) to tight machine precision across GEMM chunk widths.
            let mut vor_rt = vec![0.0_f64; nfld * nspec2];
            let mut div_rt = vec![0.0_f64; nfld * nspec2];
            plan.uv_to_vordiv_spectral_into(
                u,
                v,
                nfld,
                MapFactor::Uniform,
                &mut vor_rt,
                &mut div_rt,
            )
            .unwrap();
            let (tot_rt, rot_rt, div_e_rt) =
                kinetic_energy_spectrum_spectral(&vor_rt, &div_rt, nfld, trunc).unwrap();
            let ke_peak_rt = tot_rt.iter().copied().fold(1.0e-30_f64, f64::max);
            assert_ke_spectrum_close(&tot_g, &tot_rt, ke_peak_rt, 1.0e-13, label, "total");
            assert_ke_spectrum_close(&rot_g, &rot_rt, ke_peak_rt, 1.0e-13, label, "rot");
            assert_ke_spectrum_close(&div_e_g, &div_e_rt, ke_peak_rt, 1.0e-13, label, "div");

            for f in 0..nfld {
                let r = f * stride..(f + 1) * stride;
                assert_eq!(tot_s[r.start], 0.0);
                assert_eq!(rot_s[r.start], 0.0);
                assert_eq!(div_e_s[r.start], 0.0);
                assert_eq!(tot_g[r.start], 0.0);
                for n in 0..stride {
                    assert_eq!(
                        tot_s[r.start + n],
                        rot_s[r.start + n] + div_e_s[r.start + n]
                    );
                    assert_eq!(
                        tot_g[r.start + n],
                        rot_g[r.start + n] + div_e_g[r.start + n]
                    );
                }
                let gp_mean_ke = 0.5 * (u_rms[f] * u_rms[f] + v_rms[f] * v_rms[f]);
                let sum_spec: f64 = tot_s[r.clone()].iter().sum();
                let sum_grid: f64 = tot_g[r].iter().sum();
                assert!(
                    (sum_spec - gp_mean_ke).abs() / gp_mean_ke < 1e-13,
                    "{label} f={f}: spec Parseval rel={:e}",
                    (sum_spec - gp_mean_ke).abs() / gp_mean_ke
                );
                assert!(
                    (sum_grid - gp_mean_ke).abs() / gp_mean_ke < 1e-13,
                    "{label} f={f}: grid Parseval rel={:e}",
                    (sum_grid - gp_mean_ke).abs() / gp_mean_ke
                );
            }

            // 2. Pure rotational wind: E_div ~ 0, Parseval < 1e-13.
            let uv_rot = plan.vordiv_synthesis(&vor_s, &zero_s, nfld).unwrap();
            let u_r = &uv_rot[..nfld * npoints];
            let v_r = &uv_rot[nfld * npoints..];
            let ur_rms = plan.grid_area_rms(u_r, nfld).unwrap();
            let vr_rms = plan.grid_area_rms(v_r, nfld).unwrap();
            let (pr_tot, pr_rot, pr_div) = plan
                .kinetic_energy_spectrum_grid(u_r, v_r, nfld, MapFactor::Uniform)
                .unwrap();
            for f in 0..nfld {
                let r = f * stride..(f + 1) * stride;
                let gp_ke = 0.5 * (ur_rms[f] * ur_rms[f] + vr_rms[f] * vr_rms[f]);
                let sum_tot: f64 = pr_tot[r.clone()].iter().sum();
                let sum_rot: f64 = pr_rot[r.clone()].iter().sum();
                let sum_div: f64 = pr_div[r].iter().sum();
                assert!((sum_tot - gp_ke).abs() / gp_ke < 1e-13);
                assert!((sum_rot - gp_ke).abs() / gp_ke < 1e-13);
                assert!(
                    sum_div / gp_ke < 1e-24,
                    "{label} f={f}: pure-rot div leakage = {:e}",
                    sum_div / gp_ke
                );
            }

            // 3. Pure divergent wind: E_rot ~ 0, Parseval < 1e-13.
            let uv_div = plan.vordiv_synthesis(&zero_s, &div_s, nfld).unwrap();
            let u_d = &uv_div[..nfld * npoints];
            let v_d = &uv_div[nfld * npoints..];
            let ud_rms = plan.grid_area_rms(u_d, nfld).unwrap();
            let vd_rms = plan.grid_area_rms(v_d, nfld).unwrap();
            let (pd_tot, pd_rot, pd_div) = plan
                .kinetic_energy_spectrum_grid(u_d, v_d, nfld, MapFactor::Uniform)
                .unwrap();
            for f in 0..nfld {
                let r = f * stride..(f + 1) * stride;
                let gp_ke = 0.5 * (ud_rms[f] * ud_rms[f] + vd_rms[f] * vd_rms[f]);
                let sum_tot: f64 = pd_tot[r.clone()].iter().sum();
                let sum_rot: f64 = pd_rot[r.clone()].iter().sum();
                let sum_div: f64 = pd_div[r].iter().sum();
                assert!((sum_tot - gp_ke).abs() / gp_ke < 1e-13);
                assert!((sum_div - gp_ke).abs() / gp_ke < 1e-13);
                assert!(
                    sum_rot / gp_ke < 1e-24,
                    "{label} f={f}: pure-div rot leakage = {:e}",
                    sum_rot / gp_ke
                );
            }

            // 4. Native f32 parity for spectral & fused grid paths.
            let vor_f32: Vec<f32> = vor_s.iter().map(|&x| x as f32).collect();
            let div_f32: Vec<f32> = div_s.iter().map(|&x| x as f32).collect();
            let u_f32: Vec<f32> = u.iter().map(|&x| x as f32).collect();
            let v_f32: Vec<f32> = v.iter().map(|&x| x as f32).collect();
            let (t32_s, _, _) =
                kinetic_energy_spectrum_spectral(&vor_f32, &div_f32, nfld, trunc).unwrap();
            let (t32_g, _, _) = plan
                .kinetic_energy_spectrum_grid(&u_f32, &v_f32, nfld, MapFactor::Uniform)
                .unwrap();
            let peak = tot_s.iter().copied().fold(1e-30_f64, f64::max);
            let max_s = t32_s
                .iter()
                .zip(&tot_s)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let max_g = t32_g
                .iter()
                .zip(&tot_g)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                max_s / peak < 1e-5,
                "{label}: f32 spec rel = {:e}",
                max_s / peak
            );
            assert!(
                max_g / peak < 1e-5,
                "{label}: f32 grid rel = {:e}",
                max_g / peak
            );
        }

        // 5. Analytic solid-body rotation u = u0 * cos(lat), v = 0 => E_rot[1] == u0^2 / 3.
        let grid = GaussianGridSpec::regular(32, 64).unwrap();
        let plan = SpectralPlan::build(grid.clone(), 15).unwrap();
        let u0 = 30.0_f64;
        let mut u = Vec::with_capacity(grid.npoints);
        let v = vec![0.0_f64; grid.npoints];
        for (jgl, &nlon) in grid.nloen.iter().enumerate() {
            let mu = plan.quadrature.mu[jgl];
            let cos_lat = (1.0 - mu * mu).sqrt();
            for _ in 0..nlon {
                u.push(u0 * cos_lat);
            }
        }
        let (tot, rot, div_e) = plan
            .kinetic_energy_spectrum_grid(&u, &v, 1, MapFactor::Uniform)
            .unwrap();
        let exact_ke = u0 * u0 / 3.0;
        assert!((rot[1] - exact_ke).abs() / exact_ke < 1e-13);
        assert!((tot[1] - exact_ke).abs() / exact_ke < 1e-13);
        for n in 0..=15 {
            assert!(div_e[n] < 1e-24);
            if n != 1 {
                assert!(rot[n] < 1e-24);
            }
        }

        // 6. fpuv2kp_spectral fused zero-init path matches fpuv2kp_spectral_into bit-for-bit.
        let (vor_s, div_s) = synthetic_bandlimited_vordiv(15, 3);
        let (psi_a, chi_a) = fpuv2kp_spectral(&vor_s, &div_s, 3, 15).unwrap();
        let mut psi_b = vec![0.0_f64; vor_s.len()];
        let mut chi_b = vec![0.0_f64; div_s.len()];
        fpuv2kp_spectral_into(&vor_s, &div_s, 3, 15, &mut psi_b, &mut chi_b).unwrap();
        assert_eq!(psi_a, psi_b);
        assert_eq!(chi_a, chi_b);
    }

    #[test]
    fn helmholtz_and_ke_spectrum_at_explicit_cubic_and_linear_truncations() {
        let _rc_guard = crate::read_runtime_config_lock();
        for (label, grid, trunc, recon_tol, parity_tol) in [
            (
                "F32 T42",
                GaussianGridSpec::regular(64, 128).unwrap(),
                42_usize,
                1.0e-12_f64,
                1.0e-12_f64,
            ),
            (
                "F32 T63",
                GaussianGridSpec::regular(64, 128).unwrap(),
                63_usize,
                1.0e-12_f64,
                1.0e-12_f64,
            ),
            (
                "O32 T63",
                GaussianGridSpec::octahedral(64).unwrap(),
                63_usize,
                5.0e-4_f64,
                1.0e-12_f64,
            ),
        ] {
            let plan = SpectralPlan::build(grid.clone(), trunc).unwrap();
            let npoints = grid.npoints;
            let (vor_s, div_s) = synthetic_bandlimited_vordiv(trunc, 1);
            let uv = plan.vordiv_synthesis(&vor_s, &div_s, 1).unwrap();
            let u = &uv[..npoints];
            let v = &uv[npoints..];

            let mut u_rot = vec![0.0_f64; npoints];
            let mut v_rot = vec![0.0_f64; npoints];
            let mut u_div = vec![0.0_f64; npoints];
            let mut v_div = vec![0.0_f64; npoints];
            let mut psi = vec![0.0_f64; npoints];
            let mut chi = vec![0.0_f64; npoints];
            plan.helmholtz_decompose_into(
                u,
                v,
                1,
                MapFactor::Uniform,
                HelmholtzOutputs {
                    psi: Some(&mut psi),
                    chi: Some(&mut chi),
                    u_rot: Some(&mut u_rot),
                    v_rot: Some(&mut v_rot),
                    u_div: Some(&mut u_div),
                    v_div: Some(&mut v_div),
                    vo: None,
                    div: None,
                    ke: None,
                },
            )
            .unwrap();

            let max_u = u.iter().map(|x| x.abs()).fold(1.0e-30, f64::max);
            let max_v = v.iter().map(|x| x.abs()).fold(1.0e-30, f64::max);
            let err_u = u
                .iter()
                .zip(u_rot.iter().zip(&u_div))
                .map(|(&ui, (&ur, &ud))| (ui - (ur + ud)).abs())
                .fold(0.0_f64, f64::max);
            let err_v = v
                .iter()
                .zip(v_rot.iter().zip(&v_div))
                .map(|(&vi, (&vr, &vd))| (vi - (vr + vd)).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                err_u / max_u < recon_tol && err_v / max_v < recon_tol,
                "{label}: Helmholtz reconstruction err_u={:e}, err_v={:e}",
                err_u / max_u,
                err_v / max_v
            );

            let mut vor_rt = vec![0.0_f64; plan.geometry.nspec2];
            let mut div_rt = vec![0.0_f64; plan.geometry.nspec2];
            plan.uv_to_vordiv_spectral_into(u, v, 1, MapFactor::Uniform, &mut vor_rt, &mut div_rt)
                .unwrap();
            let (tot_s, rot_s, div_s_ke) =
                kinetic_energy_spectrum_spectral(&vor_rt, &div_rt, 1, trunc).unwrap();
            let (tot_g, rot_g, div_g) = plan
                .kinetic_energy_spectrum_grid(u, v, 1, MapFactor::Uniform)
                .unwrap();
            let ke_peak = tot_s.iter().copied().fold(1.0e-30, f64::max);
            let ke_diff = tot_s
                .iter()
                .zip(&tot_g)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let rot_diff = rot_s
                .iter()
                .zip(&rot_g)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            let div_diff = div_s_ke
                .iter()
                .zip(&div_g)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0_f64, f64::max);
            assert!(
                ke_diff / ke_peak < parity_tol
                    && rot_diff / ke_peak < parity_tol
                    && div_diff / ke_peak < parity_tol,
                "{label}: KE spectrum parity diff tot={:e} rot={:e} div={:e}",
                ke_diff / ke_peak,
                rot_diff / ke_peak,
                div_diff / ke_peak
            );
        }
    }

    #[test]
    fn kinetic_energy_spectrum_grid_matches_vordiv_when_chunk_widths_differ() {
        let grid = GaussianGridSpec::octahedral(64).unwrap();
        let trunc = 31_usize;
        let plan = SpectralPlan::build(grid.clone(), trunc).unwrap();
        let npoints = grid.npoints;
        let nspec2 = plan.geometry.nspec2;
        let nfld = 4_usize;
        let (vor_s, div_s) = synthetic_bandlimited_vordiv(trunc, nfld);
        let uv = plan.vordiv_synthesis(&vor_s, &div_s, nfld).unwrap();
        let u = &uv[..nfld * npoints];
        let v = &uv[nfld * npoints..];

        let per_field = plan
            .geometry
            .ndglu
            .iter()
            .map(|&d| 2 * d)
            .sum::<usize>()
            .max(1)
            * core::mem::size_of::<f64>()
            * 2;

        crate::with_runtime_config(
            |cfg| {
                cfg.max_fields_per_chunk = 32;
                cfg.fourier_scratch_bytes = per_field * 4;
            },
            || {
                let chunk_vordiv = plan.choose_field_chunk(nfld, 2);
                let chunk_fused = plan.choose_field_chunk(nfld, 3);
                assert_ne!(
                    chunk_fused, chunk_vordiv,
                    "expected distinct chunk widths under constrained scratch budget"
                );

                let (tot_g, rot_g, div_e_g) = plan
                    .kinetic_energy_spectrum_grid(u, v, nfld, MapFactor::Uniform)
                    .unwrap();

                let mut vor_rt = vec![0.0_f64; nfld * nspec2];
                let mut div_rt = vec![0.0_f64; nfld * nspec2];
                plan.uv_to_vordiv_spectral_into(
                    u,
                    v,
                    nfld,
                    MapFactor::Uniform,
                    &mut vor_rt,
                    &mut div_rt,
                )
                .unwrap();
                let (tot_rt, rot_rt, div_e_rt) =
                    kinetic_energy_spectrum_spectral(&vor_rt, &div_rt, nfld, trunc).unwrap();

                let ke_peak_rt = tot_rt.iter().copied().fold(1.0e-30_f64, f64::max);
                assert_ke_spectrum_close(
                    &tot_g,
                    &tot_rt,
                    ke_peak_rt,
                    1.0e-13,
                    "O32 cross-chunk",
                    "total",
                );
                assert_ke_spectrum_close(
                    &rot_g,
                    &rot_rt,
                    ke_peak_rt,
                    1.0e-13,
                    "O32 cross-chunk",
                    "rot",
                );
                assert_ke_spectrum_close(
                    &div_e_g,
                    &div_e_rt,
                    ke_peak_rt,
                    1.0e-13,
                    "O32 cross-chunk",
                    "div",
                );
            },
        );
    }
}
