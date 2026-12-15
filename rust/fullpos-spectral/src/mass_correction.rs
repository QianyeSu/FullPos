//! Pure-Rust ECMWF CY49R1 `GPMASSCOR` surface-pressure global mass conservation and
//! global spherical Poisson / flux-divergence spectral operators.
//!
//! ## Conventions
//! - **Custom planetary radius `a`**: when [`MassCorrectionConstants::earth_radius_m`] differs from
//!   [`RA`](fullpos_core::constants::RA), let `s = earth_radius_m / RA`. Because
//!   [`SpectralPlan`] bakes `RA` into `RLAPDI`, `RLAPIN`, `VDTUV`, `UVTVD`, and `RACTHE`:
//!   - horizontal gradient and divergence scale by `1 / s`,
//!   - forward Laplacian `RLAPDI` scales by `1 / (s * s)`,
//!   - inverse Laplacian `RLAPIN` scales by `s * s`, and
//!   - gradient of inverse Laplacian `grad(nabla^{-2} rhs)` via
//!     [`SpectralPlan::vordiv_synthesis_into`] scales by `s`.
//! - **CY49R1 `GPMASSCOR`**: matches `extern/fullpos/upstream/arpifs/adiab/gpmasscor.F90`, where
//!   `mass_target` is the target initial mass (`PGMASSI`), `mass_current` is the drifted current
//!   mass (`PGMASS0`), `dm = mass_current - mass_target`, and `gmassinc = ln(mass_current / mass_target)`.

use core::any::{Any, TypeId};

use fullpos_core::constants::{RA, RD, RG, RTSUR};
use fullpos_core::{FullposError, FullposFloat, GaussianGridSpec, Result};

use crate::engine::{global_spectral_cache, SpectralPlan};
use crate::helmholtz::{apply_inverse_laplacian_into, apply_laplacian_into, MapFactor};

/// Physical constants for CY49R1 `GPMASSCOR` and spherical Poisson / flux-divergence operators.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MassCorrectionConstants {
    /// Planetary radius [m] (default [`RA`] = `6_371_229.0`).
    pub earth_radius_m: f64,
    /// Gravitational acceleration [m s-2] (default [`RG`]).
    pub g: f64,
    /// Dry-air specific gas constant [J kg-1 K-1] (default [`RD`]).
    pub r_dry: f64,
    /// Orography sea-level pressure tuning coefficient (default `1.0`, CY49R1 `sudyn.F90`).
    pub rcmslp0: f64,
    /// Standard-atmosphere surface temperature [K] (default `288.15`, CY49R1 `susta.F90`).
    pub rtsur_k: f64,
}

impl Default for MassCorrectionConstants {
    fn default() -> Self {
        Self {
            earth_radius_m: RA,
            g: RG,
            r_dry: RD,
            rcmslp0: 1.0_f64,
            rtsur_k: RTSUR,
        }
    }
}

impl MassCorrectionConstants {
    /// Validate that all physical constants are finite and within valid bounds.
    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("earth_radius_m", self.earth_radius_m),
            ("g", self.g),
            ("r_dry", self.r_dry),
            ("rtsur_k", self.rtsur_k),
        ] {
            if !val.is_finite() || val <= 0.0_f64 {
                return Err(FullposError::InvalidArgument(format!(
                    "{name} must be finite and strictly positive, got {val}"
                )));
            }
        }
        if !self.rcmslp0.is_finite() || self.rcmslp0 < 0.0_f64 {
            return Err(FullposError::InvalidArgument(format!(
                "rcmslp0 must be finite and non-negative, got {}",
                self.rcmslp0
            )));
        }
        Ok(())
    }

    #[inline]
    pub(crate) fn radius_scale(&self) -> f64 {
        self.earth_radius_m / RA
    }
}

/// Algorithm selector for CY49R1 `GPMASSCOR` surface-pressure global mass conservation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpmasscorMode {
    /// `KGPMASCOR = 0`: uniform multiplicative scaling `lnsp_new = lnsp - ln(mass_current / mass_target)`.
    Proportional,
    /// `KGPMASCOR = 1`: Zerroukat-style Laplacian-weighted mass fixer preserving smoothness.
    Weighted,
}

/// Output bundle of [`SpectralPlan::solve_spherical_poisson`].
#[derive(Debug, Clone)]
pub struct SphericalPoissonResult<T: FullposFloat> {
    /// Number of fields in the batch.
    pub nfld: usize,
    /// Number of grid points per field.
    pub npoints: usize,
    /// Zero-mean velocity-like potential `\chi` `(nfld, npoints)` when `include_chi` is `true`.
    pub chi: Option<Vec<T>>,
    /// Zonal gradient component `(\nabla \chi)_u` `(nfld, npoints)`.
    pub grad_chi_u: Vec<T>,
    /// Meridional gradient component `(\nabla \chi)_v` `(nfld, npoints)`.
    pub grad_chi_v: Vec<T>,
    /// Exact global area mean of the input `rhs` per field (from normalized `P_0^0 = 1`), length `nfld`.
    pub global_mean_rhs: Vec<f64>,
}

/// Output bundle of [`SpectralPlan::gpmasscor_surface_pressure`].
#[derive(Debug, Clone)]
pub struct GpmasscorResult<T: FullposFloat> {
    /// Number of fields in the batch.
    pub nfld: usize,
    /// Number of grid points per field.
    pub npoints: usize,
    /// Corrected log surface pressure `ln(ps_corrected)` `(nfld, npoints)`.
    pub lnsp_corrected: Vec<T>,
    /// Corrected surface pressure `ps_corrected` `(nfld, npoints)` [Pa].
    pub ps_corrected: Vec<T>,
    /// Surface pressure increment `ps_corrected - ps_old` `(nfld, npoints)` [Pa].
    pub delta_ps: Vec<T>,
    /// Laplacian weight field `sqrt(|nabla^2 (zcmslp * orog + lnsp)|)` `(nfld, npoints)` for `Weighted`.
    pub weights: Option<Vec<T>>,
    /// Current drifted global mean surface pressure (`PGMASS0`) per field [Pa], length `nfld`.
    pub mass_current: Vec<f64>,
    /// Target initial global mean surface pressure (`PGMASSI`) per field [Pa], length `nfld`.
    pub mass_target: Vec<f64>,
    /// Global mass imbalance `dm = mass_current - mass_target` per field [Pa], length `nfld`.
    pub dm: Vec<f64>,
    /// Relative imbalance `100 * dm / mass_target` per field [%], length `nfld`.
    pub dm_ratio_pct: Vec<f64>,
    /// Maximum pointwise correction relative to `ps_old` RMS (`100 * max|dp| / rms(ps_old)`) [%], length `nfld`.
    pub max_diff_pct: Vec<f64>,
    /// Grid-point RMS correction relative to `ps_old` RMS (`100 * rms(dp) / rms(ps_old)`) [%], length `nfld`.
    pub rms_diff_pct: Vec<f64>,
}

fn checked_grid_total(nfld: usize, npoints: usize, label: &str) -> Result<usize> {
    nfld.checked_mul(npoints)
        .ok_or_else(|| FullposError::InvalidArgument(format!("{label} grid buffer size overflow")))
}

fn validate_grid_slice<T: FullposFloat>(
    values: &[T],
    nfld: usize,
    npoints: usize,
    label: &str,
) -> Result<()> {
    let expected = checked_grid_total(nfld, npoints, label)?;
    if values.len() != expected {
        return Err(FullposError::dim_mismatch(
            format!("{expected} {label} grid points ({nfld} x {npoints})"),
            format!("{} {label} grid points", values.len()),
        ));
    }
    if values.iter().any(|&v| !v.is_finite()) {
        return Err(FullposError::NumericalError(format!(
            "{label} contains non-finite values"
        )));
    }
    Ok(())
}

/// Move a `Vec<f64>` into `Vec<T>` with zero copies/allocations when `T == f64`.
#[inline]
fn vec_from_f64_owned<T: FullposFloat>(v: Vec<f64>) -> Vec<T> {
    if TypeId::of::<T>() == TypeId::of::<f64>() {
        let mut slot = Some(v);
        if let Some(typed) = (&mut slot as &mut dyn Any).downcast_mut::<Option<Vec<T>>>() {
            return typed.take().expect("slot initialized");
        }
        unreachable!("TypeId verified T == f64");
    }
    v.into_iter().map(T::from_f64).collect()
}

#[inline]
fn scale_in_place<T: FullposFloat>(values: &mut [T], factor: f64) {
    if (factor - 1.0_f64).abs() > 0.0_f64 {
        for v in values.iter_mut() {
            *v = T::from_f64(v.to_f64() * factor);
        }
    }
}

#[inline]
fn zero_global_mean_in_place<T: FullposFloat>(spec: &mut [T], nfld: usize, nspec2: usize) {
    for f in 0..nfld {
        let base = f * nspec2;
        spec[base] = T::ZERO;
        spec[base + 1] = T::ZERO;
    }
}

fn resolve_per_field_targets(
    targets: &[f64],
    nfld: usize,
    label: &str,
    allow_broadcast: bool,
) -> Result<Vec<f64>> {
    if nfld == 0 {
        if !targets.is_empty() {
            return Err(FullposError::dim_mismatch(
                format!("0 {label} entries for nfld=0"),
                format!("{} {label} entries", targets.len()),
            ));
        }
        return Ok(Vec::new());
    }
    let out = if targets.len() == nfld {
        targets.to_vec()
    } else if allow_broadcast && targets.len() == 1 {
        vec![targets[0]; nfld]
    } else {
        let expected = if allow_broadcast {
            format!("{nfld} or 1 {label} entries")
        } else {
            format!("{nfld} {label} entries")
        };
        return Err(FullposError::dim_mismatch(
            expected,
            format!("{} {label} entries", targets.len()),
        ));
    };
    if out.iter().any(|&v| !v.is_finite() || v <= 0.0_f64) {
        return Err(FullposError::InvalidArgument(format!(
            "{label} must contain strictly positive finite values"
        )));
    }
    Ok(out)
}

impl SpectralPlan {
    /// Compute the exact Gauss-Legendre global area mean
    /// `\sum_j (w_j / nloen_j) \sum_i g_{j, i}` per field (`sum(weights) == 1.0`).
    pub fn grid_area_mean<T: FullposFloat>(&self, values: &[T], nfld: usize) -> Result<Vec<f64>> {
        let grid = &self.geometry.grid;
        let npoints = grid.npoints;
        validate_grid_slice(values, nfld, npoints, "values")?;
        if nfld == 0 {
            return Ok(Vec::new());
        }
        let mut out = Vec::with_capacity(nfld);
        for field in values.chunks_exact(npoints) {
            let mut sum = 0.0_f64;
            for (jgl, &nlon) in grid.nloen.iter().enumerate() {
                let row_start = grid.row_offsets[jgl];
                let ring_w = self.quadrature.weights[jgl] / (nlon as f64);
                let mut ring_sum = 0.0_f64;
                for &v in &field[row_start..row_start + nlon] {
                    ring_sum += v.to_f64();
                }
                sum += ring_w * ring_sum;
            }
            out.push(sum);
        }
        Ok(out)
    }

    /// Solve the global spherical Poisson equation `\nabla^2 \chi = rhs'` (zero-mean RHS)
    /// and synthesize `\nabla \chi = (grad_chi_u, grad_chi_v)` in a single vector synthesis pass.
    pub fn solve_spherical_poisson<T: FullposFloat>(
        &self,
        rhs: &[T],
        nfld: usize,
        include_chi: bool,
        constants: &MassCorrectionConstants,
    ) -> Result<SphericalPoissonResult<T>> {
        constants.validate()?;
        let npoints = self.geometry.grid.npoints;
        let nspec2 = self.geometry.nspec2;
        let trunc = self.geometry.trunc;
        validate_grid_slice(rhs, nfld, npoints, "rhs")?;

        if nfld == 0 {
            return Ok(SphericalPoissonResult {
                nfld: 0,
                npoints,
                chi: if include_chi { Some(Vec::new()) } else { None },
                grad_chi_u: Vec::new(),
                grad_chi_v: Vec::new(),
                global_mean_rhs: Vec::new(),
            });
        }

        let s = constants.radius_scale();
        let grid_total = nfld * npoints;
        let spec_total = nfld * nspec2;
        let mut rhs_spec = vec![T::ZERO; spec_total];
        self.fit_into(rhs, nfld, &mut rhs_spec)?;

        let mut global_mean_rhs = Vec::with_capacity(nfld);
        for f in 0..nfld {
            global_mean_rhs.push(rhs_spec[f * nspec2].to_f64());
        }
        zero_global_mean_in_place(&mut rhs_spec, nfld, nspec2);

        let (chi, mut vor_zero) = if include_chi {
            let mut chi_spec = vec![T::ZERO; spec_total];
            apply_inverse_laplacian_into(&rhs_spec, nfld, trunc, &mut chi_spec)?;
            scale_in_place(&mut chi_spec, s * s);
            let mut chi_gp = vec![T::ZERO; grid_total];
            self.synthesis_into(&chi_spec, nfld, &mut chi_gp)?;
            chi_spec.fill(T::ZERO);
            (Some(chi_gp), chi_spec)
        } else {
            (None, vec![T::ZERO; spec_total])
        };

        // Scale spectral divergence by `s` before vector synthesis so `vordiv_synthesis_into`
        // outputs `s * grad_{RA}(nabla_{RA}^{-2} rhs') = grad_a(nabla_a^{-2} rhs')` directly.
        scale_in_place(&mut rhs_spec, s);
        let mut grad_uv = vec![T::ZERO; 2 * grid_total];
        self.vordiv_synthesis_into(&vor_zero, &rhs_spec, nfld, &mut grad_uv)?;
        vor_zero.clear();

        let grad_chi_v = grad_uv.split_off(grid_total);
        Ok(SphericalPoissonResult {
            nfld,
            npoints,
            chi,
            grad_chi_u: grad_uv,
            grad_chi_v,
            global_mean_rhs,
        })
    }

    /// Compute the spherical horizontal flux divergence `\nabla \cdot (F_u, F_v)`
    /// `(nfld, npoints)` via `UVTVD -> synthesis`, scaled by `RA / earth_radius_m`.
    pub fn spectral_flux_divergence<T: FullposFloat>(
        &self,
        flux_u: &[T],
        flux_v: &[T],
        nfld: usize,
        constants: &MassCorrectionConstants,
    ) -> Result<Vec<T>> {
        constants.validate()?;
        let npoints = self.geometry.grid.npoints;
        let nspec2 = self.geometry.nspec2;
        validate_grid_slice(flux_u, nfld, npoints, "flux_u")?;
        validate_grid_slice(flux_v, nfld, npoints, "flux_v")?;

        if nfld == 0 {
            return Ok(Vec::new());
        }

        let spec_total = nfld * nspec2;
        let mut vor_spec = vec![T::ZERO; spec_total];
        let mut div_spec = vec![T::ZERO; spec_total];
        self.uv_to_vordiv_spectral_into(
            flux_u,
            flux_v,
            nfld,
            MapFactor::Uniform,
            &mut vor_spec,
            &mut div_spec,
        )?;
        scale_in_place(&mut div_spec, 1.0_f64 / constants.radius_scale());

        let mut div_gp = vec![T::ZERO; nfld * npoints];
        self.synthesis_into(&div_spec, nfld, &mut div_gp)?;
        Ok(div_gp)
    }

    /// Apply CY49R1 `GPMASSCOR` global surface-pressure mass conservation to `(nfld, npoints)`
    /// log-surface-pressure fields `lnsp`.
    ///
    /// Matches `extern/fullpos/upstream/arpifs/adiab/gpmasscor.F90`:
    /// - `mass_target` (`PGMASSI`): target initial global mean mass (`len == nfld`, or `len == 1`
    ///   broadcast across `nfld`).
    /// - `mass_current` (`PGMASS0`): optional current global mean mass (`len == nfld`). When `None`,
    ///   computed via exact Gauss-Legendre global area mean of `exp(lnsp)`.
    /// - `orog`: optional surface geopotential `\Phi_s = g z_s` [m2 s-2] (`YDSP%OROG`, `len == nfld * npoints`
    ///   or `len == npoints` broadcast across `nfld`) used by [`GpmasscorMode::Weighted`].
    #[allow(clippy::too_many_arguments)]
    pub fn gpmasscor_surface_pressure<T: FullposFloat>(
        &self,
        lnsp: &[T],
        nfld: usize,
        orog: Option<&[T]>,
        mass_target: &[f64],
        mass_current: Option<&[f64]>,
        mode: GpmasscorMode,
        constants: &MassCorrectionConstants,
    ) -> Result<GpmasscorResult<T>> {
        constants.validate()?;
        let npoints = self.geometry.grid.npoints;
        let nspec2 = self.geometry.nspec2;
        let trunc = self.geometry.trunc;

        validate_grid_slice(lnsp, nfld, npoints, "lnsp")?;
        let target_vec = resolve_per_field_targets(mass_target, nfld, "mass_target", true)?;
        let current_override = match mass_current {
            Some(mc) => Some(resolve_per_field_targets(mc, nfld, "mass_current", false)?),
            None => None,
        };

        let orog_broadcast = if let Some(o) = orog {
            if (nfld == 0 || nfld > 1) && o.len() == npoints {
                if o.iter().any(|&v| !v.is_finite()) {
                    return Err(FullposError::NumericalError(
                        "orog contains non-finite values".to_string(),
                    ));
                }
                true
            } else {
                validate_grid_slice(o, nfld, npoints, "orog")?;
                false
            }
        } else {
            false
        };

        if nfld == 0 {
            return Ok(GpmasscorResult {
                nfld: 0,
                npoints,
                lnsp_corrected: Vec::new(),
                ps_corrected: Vec::new(),
                delta_ps: Vec::new(),
                weights: match mode {
                    GpmasscorMode::Proportional => None,
                    GpmasscorMode::Weighted => Some(Vec::new()),
                },
                mass_current: Vec::new(),
                mass_target: Vec::new(),
                dm: Vec::new(),
                dm_ratio_pct: Vec::new(),
                max_diff_pct: Vec::new(),
                rms_diff_pct: Vec::new(),
            });
        }

        let grid_total = nfld * npoints;
        let mut ps_buf = Vec::with_capacity(grid_total);
        for (idx, &l) in lnsp.iter().enumerate() {
            let p = l.to_f64().exp();
            if !p.is_finite() || p <= 0.0_f64 {
                return Err(FullposError::NumericalError(format!(
                    "exp(lnsp[{idx}]) = {p} must be finite and strictly positive"
                )));
            }
            ps_buf.push(p);
        }

        let current_vec = match current_override {
            Some(mc) => mc,
            None => self.grid_area_mean(&ps_buf, nfld)?,
        };

        let mut dm = Vec::with_capacity(nfld);
        let mut dm_ratio_pct = Vec::with_capacity(nfld);
        for f in 0..nfld {
            let d = current_vec[f] - target_vec[f];
            dm.push(d);
            dm_ratio_pct.push(100.0_f64 * d / target_vec[f]);
        }

        let mut lnsp_corrected = Vec::with_capacity(grid_total);
        let mut delta_ps = Vec::with_capacity(grid_total);
        let mut max_diff_pct = Vec::with_capacity(nfld);
        let mut rms_diff_pct = Vec::with_capacity(nfld);
        let inv_npoints = 1.0_f64 / (npoints as f64);

        let weights = match mode {
            GpmasscorMode::Proportional => {
                for f in 0..nfld {
                    let ratio = target_vec[f] / current_vec[f];
                    let gmassinc = (current_vec[f] / target_vec[f]).ln();
                    let start = f * npoints;
                    let end = start + npoints;
                    let mut sum_sq_diff = 0.0_f64;
                    let mut sum_sq_fld = 0.0_f64;
                    let mut max_d = 0.0_f64;
                    for i in start..end {
                        let p0 = ps_buf[i];
                        let ps_new = p0 * ratio;
                        let delta = ps_new - p0;
                        ps_buf[i] = ps_new;
                        lnsp_corrected.push(T::from_f64(lnsp[i].to_f64() - gmassinc));
                        delta_ps.push(T::from_f64(delta));
                        sum_sq_diff += delta * delta;
                        sum_sq_fld += p0 * p0;
                        max_d = max_d.max(delta.abs());
                    }
                    let rms_diff = (sum_sq_diff * inv_npoints).sqrt();
                    let rms_fld = (sum_sq_fld * inv_npoints).sqrt();
                    max_diff_pct.push(100.0_f64 * max_d / rms_fld);
                    rms_diff_pct.push(100.0_f64 * rms_diff / rms_fld);
                }
                None
            }
            GpmasscorMode::Weighted => {
                let zcmslp = constants.rcmslp0 / (constants.r_dry * constants.rtsur_k);
                let mut phi_work = if let Some(o) = orog {
                    let mut buf = Vec::with_capacity(grid_total);
                    for f in 0..nfld {
                        let base = f * npoints;
                        let o_slice = if orog_broadcast {
                            o
                        } else {
                            &o[base..base + npoints]
                        };
                        for i in 0..npoints {
                            buf.push(T::from_f64(
                                lnsp[base + i].to_f64() + zcmslp * o_slice[i].to_f64(),
                            ));
                        }
                    }
                    buf
                } else {
                    lnsp.to_vec()
                };

                let mut phi_rms = Vec::with_capacity(nfld);
                for f in 0..nfld {
                    let start = f * npoints;
                    let sum_sq: f64 = phi_work[start..start + npoints]
                        .iter()
                        .map(|&v| {
                            let x = v.to_f64();
                            x * x
                        })
                        .sum();
                    phi_rms.push((sum_sq * inv_npoints).sqrt().max(1.0_f64));
                }

                let spec_total = nfld * nspec2;
                let mut phi_spec = vec![T::ZERO; spec_total];
                self.fit_into(&phi_work, nfld, &mut phi_spec)?;

                let mut lap_spec = vec![T::ZERO; spec_total];
                apply_laplacian_into(&phi_spec, nfld, trunc, &mut lap_spec)?;
                let s = constants.radius_scale();
                scale_in_place(&mut lap_spec, 1.0_f64 / (s * s));

                // Reuse `phi_work` buffer for `zgp` synthesis and in-place weight calculation.
                self.synthesis_into(&lap_spec, nfld, &mut phi_work)?;
                let a = constants.earth_radius_m;
                let mut zgp_max_abs = Vec::with_capacity(nfld);
                for f in 0..nfld {
                    let start = f * npoints;
                    let end = start + npoints;
                    let mut max_abs = 0.0_f64;
                    for slot in &mut phi_work[start..end] {
                        let val = slot.to_f64().abs();
                        max_abs = max_abs.max(val);
                        *slot = T::from_f64(val.sqrt());
                    }
                    zgp_max_abs.push(max_abs);
                }

                let zglbnrm = self.grid_area_mean(&phi_work, nfld)?;
                for f in 0..nfld {
                    if !zglbnrm[f].is_finite()
                        || zglbnrm[f] <= 0.0_f64
                        || zgp_max_abs[f] * a * a <= 1.0e-10_f64 * phi_rms[f]
                    {
                        return Err(FullposError::NumericalError(format!(
                            "weighted GPMASSCOR field {f} has degenerate Laplacian weights (mean={}, max_lap_dimless={})",
                            zglbnrm[f],
                            zgp_max_abs[f] * a * a
                        )));
                    }
                    let lambda = dm[f] / zglbnrm[f];
                    let start = f * npoints;
                    let end = start + npoints;
                    let mut sum_sq_diff = 0.0_f64;
                    let mut sum_sq_fld = 0.0_f64;
                    let mut max_d = 0.0_f64;
                    for i in start..end {
                        let p0 = ps_buf[i];
                        let delta = -lambda * phi_work[i].to_f64();
                        let ps_new = p0 + delta;
                        if !ps_new.is_finite() || ps_new <= 0.0_f64 {
                            return Err(FullposError::NumericalError(format!(
                                "weighted GPMASSCOR produced non-positive surface pressure {ps_new} at field {f} point {}",
                                i - start
                            )));
                        }
                        ps_buf[i] = ps_new;
                        lnsp_corrected.push(T::from_f64(ps_new.ln()));
                        delta_ps.push(T::from_f64(delta));
                        sum_sq_diff += delta * delta;
                        sum_sq_fld += p0 * p0;
                        max_d = max_d.max(delta.abs());
                    }
                    let rms_diff = (sum_sq_diff * inv_npoints).sqrt();
                    let rms_fld = (sum_sq_fld * inv_npoints).sqrt();
                    max_diff_pct.push(100.0_f64 * max_d / rms_fld);
                    rms_diff_pct.push(100.0_f64 * rms_diff / rms_fld);
                }
                Some(phi_work)
            }
        };

        Ok(GpmasscorResult {
            nfld,
            npoints,
            lnsp_corrected,
            ps_corrected: vec_from_f64_owned(ps_buf),
            delta_ps,
            weights,
            mass_current: current_vec,
            mass_target: target_vec,
            dm,
            dm_ratio_pct,
            max_diff_pct,
            rms_diff_pct,
        })
    }
}

/// Convenience wrapper around [`SpectralPlan::solve_spherical_poisson`] using [`global_spectral_cache`].
pub fn solve_spherical_poisson<T: FullposFloat>(
    rhs: &[T],
    nfld: usize,
    spec: GaussianGridSpec,
    trunc: usize,
    include_chi: bool,
    constants: &MassCorrectionConstants,
) -> Result<SphericalPoissonResult<T>> {
    let plan = global_spectral_cache().get_or_build(spec, trunc)?;
    plan.solve_spherical_poisson(rhs, nfld, include_chi, constants)
}

/// Convenience wrapper around [`SpectralPlan::spectral_flux_divergence`] using [`global_spectral_cache`].
pub fn spectral_flux_divergence<T: FullposFloat>(
    flux_u: &[T],
    flux_v: &[T],
    nfld: usize,
    spec: GaussianGridSpec,
    trunc: usize,
    constants: &MassCorrectionConstants,
) -> Result<Vec<T>> {
    let plan = global_spectral_cache().get_or_build(spec, trunc)?;
    plan.spectral_flux_divergence(flux_u, flux_v, nfld, constants)
}

/// Convenience wrapper around [`SpectralPlan::gpmasscor_surface_pressure`] using [`global_spectral_cache`].
#[allow(clippy::too_many_arguments)]
pub fn gpmasscor_surface_pressure<T: FullposFloat>(
    lnsp: &[T],
    nfld: usize,
    spec: GaussianGridSpec,
    trunc: usize,
    orog: Option<&[T]>,
    mass_target: &[f64],
    mass_current: Option<&[f64]>,
    mode: GpmasscorMode,
    constants: &MassCorrectionConstants,
) -> Result<GpmasscorResult<T>> {
    let plan = global_spectral_cache().get_or_build(spec, trunc)?;
    plan.gpmasscor_surface_pressure(lnsp, nfld, orog, mass_target, mass_current, mode, constants)
}

#[cfg(test)]
#[path = "mass_correction_tests.rs"]
mod tests;
