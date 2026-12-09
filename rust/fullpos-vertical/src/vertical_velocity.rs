//! Pure-Rust continuity vertical velocity (`vertical_velocity`) and zero-3D
//! [`StreamingVerticalVelocityState`] built directly atop [`crate::column_cumsum`].
//!
//! Computes kinematic/continuity vertical motion (`omega`, `w`, `sigma_dot`) without
//! modifying or colliding with legacy OpenIFS `PPVVEL` [`crate::diagnostics::convert_vertical_velocity`]:
//! - Pure pressure coordinates: `omega(p) = -integral_0^p div dp` via top-down `column_cumsum`.
//! - Hybrid / sigma coordinates: hydrostatic continuity (`GPCTY` / Simmons & Burridge 1981)
//!   integrating `div + (db/dp) * ps * (u . grad ln ps)` top-down, with optional surface
//!   pressure tendency `dlnps_dt` and `#67` [`ThermodynamicConstants`].

use fullpos_core::constants::RATM;
use fullpos_core::{FullposError, FullposFloat, Result};
use rayon::prelude::*;

use crate::column_cumsum::{
    column_cumsum_strided_with_constants, ColumnCumsumConfig, CumsumDirection, HybridGeom,
    LevelLocation, Pressure1DGeom, StreamingColumnCumsumState,
};
use crate::column_integral::{BoundSpec, VerticalCoord, ZeroAllocFloat};
use crate::constants::{
    use_default_thermo, DefaultThermo, ThermoConstSource, ThermodynamicConstants,
};
use crate::pp_chain::should_parallelize;
use crate::stream_state::{
    ensure_not_consumed, eval_gphpre_layer_fast, reset_vec_with, StreamingAccumulator,
    StreamingMemoryEstimate,
};

/// Physical output quantity for continuity [`vertical_velocity`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VerticalVelocityOutput {
    /// Pressure vertical velocity `omega = dp/dt` [Pa s-1].
    #[default]
    Omega,
    /// Geometric vertical velocity `w = -omega / (rho * g)` [m s-1].
    W,
    /// Hybrid/sigma vertical coordinate velocity `eta_dot` / `sigma_dot` [s-1].
    SigmaDot,
}

/// Configuration for continuity [`vertical_velocity`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VerticalVelocityConfig {
    /// Output vertical motion quantity (`Omega`, `W`, or `SigmaDot`).
    pub output: VerticalVelocityOutput,
    /// Vertical grid location (`Full` or `Half`, `Full` by default).
    pub level_location: LevelLocation,
    /// Skip `NaN`/non-finite layers (`false` by default).
    pub skipna: bool,
}

impl Default for VerticalVelocityConfig {
    fn default() -> Self {
        Self {
            output: VerticalVelocityOutput::Omega,
            level_location: LevelLocation::Full,
            skipna: false,
        }
    }
}

#[inline(always)]
fn omega_to_w<C: ThermoConstSource>(omega: f64, p: f64, t: f64, q: Option<f64>, thermo: C) -> f64 {
    if !omega.is_finite() || !t.is_finite() || !p.is_finite() || p <= 0.0 {
        return f64::NAN;
    }
    let r = match q {
        Some(qv) => {
            if !qv.is_finite() {
                return f64::NAN;
            }
            thermo.r_moist(qv)
        }
        None => thermo.rd(),
    };
    -omega * r * t / (p * thermo.g())
}

/// Compute continuity vertical velocity (`omega`, `w`, or `sigma_dot`) on strided
/// `(n_outer, nlev, n_inner)` grids directly atop [`column_cumsum_strided_with_constants`].
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn vertical_velocity_strided<T: ZeroAllocFloat, P: FullposFloat>(
    div: &[T],
    u_grad_lnps: Option<&[T]>,
    dlnps_dt: Option<&[f64]>,
    temperature: Option<&[T]>,
    specific_humidity: Option<&[T]>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoord<'_, P>,
    config: VerticalVelocityConfig,
    constants: &ThermodynamicConstants,
) -> Result<Vec<T>> {
    constants.validate()?;
    if use_default_thermo(Some(constants)) {
        vertical_velocity_strided_impl(
            div,
            u_grad_lnps,
            dlnps_dt,
            temperature,
            specific_humidity,
            n_outer,
            nlev,
            n_inner,
            coord,
            config,
            constants,
            DefaultThermo,
        )
    } else {
        let custom = constants.into_effective_custom()?;
        vertical_velocity_strided_impl(
            div,
            u_grad_lnps,
            dlnps_dt,
            temperature,
            specific_humidity,
            n_outer,
            nlev,
            n_inner,
            coord,
            config,
            constants,
            custom,
        )
    }
}

#[allow(clippy::too_many_arguments, private_bounds)]
fn vertical_velocity_strided_impl<T: ZeroAllocFloat, P: FullposFloat, C: ThermoConstSource>(
    div: &[T],
    u_grad_lnps: Option<&[T]>,
    dlnps_dt: Option<&[f64]>,
    temperature: Option<&[T]>,
    specific_humidity: Option<&[T]>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoord<'_, P>,
    config: VerticalVelocityConfig,
    constants: &ThermodynamicConstants,
    thermo: C,
) -> Result<Vec<T>> {
    if nlev == 0 {
        return Err(FullposError::InvalidArgument(
            "vertical_velocity: nlev must be positive".to_string(),
        ));
    }
    let ncol = n_outer
        .checked_mul(n_inner)
        .ok_or_else(|| FullposError::InvalidArgument("column count overflow".to_string()))?;
    let total = ncol
        .checked_mul(nlev)
        .ok_or_else(|| FullposError::InvalidArgument("values length overflow".to_string()))?;
    if div.len() != total {
        return Err(FullposError::DimensionMismatch {
            expected: format!("div len {total}"),
            actual: div.len().to_string(),
        });
    }
    if let Some(ug) = u_grad_lnps {
        if ug.len() != total {
            return Err(FullposError::DimensionMismatch {
                expected: format!("u_grad_lnps len {total}"),
                actual: ug.len().to_string(),
            });
        }
    }
    if let Some(dt) = dlnps_dt {
        if dt.len() != ncol {
            return Err(FullposError::DimensionMismatch {
                expected: format!("dlnps_dt len {ncol}"),
                actual: dt.len().to_string(),
            });
        }
    }
    if config.output == VerticalVelocityOutput::W {
        let t = temperature.ok_or_else(|| {
            FullposError::InvalidArgument("temperature is required when output='w'".to_string())
        })?;
        if t.len() != total {
            return Err(FullposError::DimensionMismatch {
                expected: format!("temperature len {total}"),
                actual: t.len().to_string(),
            });
        }
        if let Some(q) = specific_humidity {
            if q.len() != total {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("specific_humidity len {total}"),
                    actual: q.len().to_string(),
                });
            }
        }
    }

    let out_nlev = match config.level_location {
        LevelLocation::Full => nlev,
        LevelLocation::Half => nlev + 1,
    };

    match coord {
        VerticalCoord::Hybrid { ak, bk, ps } => {
            let hyb = HybridGeom::new(ak, bk, nlev, ps, ncol)?;
            if hyb.reversed {
                return Err(FullposError::InvalidArgument(
                    "vertical_velocity hybrid mode expects top-to-bottom ordering (p[0] < p[nlev])"
                        .to_string(),
                ));
            }
            // Build effective continuity integrand:
            // I_k = div_k + (db_k / dp_k) * ps * (u_grad_lnps_k)
            let eff_div: Vec<f64> = if let Some(ug) = u_grad_lnps {
                let mut buf = vec![0.0_f64; total];
                if n_inner == 1 {
                    for j in 0..ncol {
                        let ps_j = ps[j];
                        for k in 0..nlev {
                            let idx = j * nlev + k;
                            let dp_k = hyb.da[k] + hyb.db[k] * ps_j;
                            let db_k = hyb.db[k];
                            let d = div[idx].to_f64();
                            let u_g = ug[idx].to_f64();
                            buf[idx] = d + (db_k / dp_k) * ps_j * u_g;
                        }
                    }
                } else {
                    for o in 0..n_outer {
                        for k in 0..nlev {
                            let da_k = hyb.da[k];
                            let db_k = hyb.db[k];
                            for lj in 0..n_inner {
                                let j = o * n_inner + lj;
                                let ps_j = ps[j];
                                let dp_k = da_k + db_k * ps_j;
                                let idx = (o * nlev + k) * n_inner + lj;
                                buf[idx] =
                                    div[idx].to_f64() + (db_k / dp_k) * ps_j * ug[idx].to_f64();
                            }
                        }
                    }
                }
                buf
            } else {
                div.iter().map(|v| v.to_f64()).collect()
            };

            // Use column_cumsum top-down at half levels (`divide_by_g = false`)
            let cum_cfg = ColumnCumsumConfig {
                direction: CumsumDirection::TopDown,
                level_location: LevelLocation::Half,
                divide_by_g: false,
                skipna: config.skipna,
            };
            let s_half = column_cumsum_strided_with_constants(
                &eff_div,
                n_outer,
                nlev,
                n_inner,
                VerticalCoord::<f64>::Hybrid { ak, bk, ps },
                BoundSpec::None,
                BoundSpec::None,
                cum_cfg,
                constants,
            )?;

            let mut out = T::alloc_zeroed(ncol * out_nlev);
            let top_pressure = thermo.top_pressure();
            let has_zero_top = ak[0] + bk[0] * ps[0] <= top_pressure;
            let mut vc = Vec::with_capacity(nlev);
            for k in 0..nlev {
                vc.push(ak[k + 1] * bk[k] - ak[k] * bk[k + 1]);
            }

            let eval_col = |j: usize,
                            s_col: &[f64],
                            div_at: &dyn Fn(usize) -> f64,
                            ug_at: &dyn Fn(usize) -> f64,
                            t_at: &dyn Fn(usize) -> f64,
                            q_at: &dyn Fn(usize) -> Option<f64>,
                            out_at: &mut dyn FnMut(usize, T)| {
                let ps_j = ps[j];
                match config.output {
                    VerticalVelocityOutput::Omega | VerticalVelocityOutput::W => {
                        if config.level_location == LevelLocation::Half {
                            for kh in 0..=nlev {
                                let p_h = ak[kh] + bk[kh] * ps_j;
                                let ug_h = if u_grad_lnps.is_none() || kh == 0 {
                                    0.0
                                } else if kh == nlev {
                                    ug_at(nlev - 1)
                                } else {
                                    0.5 * (ug_at(kh - 1) + ug_at(kh))
                                };
                                let om = bk[kh] * ps_j * ug_h - s_col[kh];
                                let val = if config.output == VerticalVelocityOutput::Omega {
                                    om
                                } else {
                                    let tk = if kh == 0 {
                                        t_at(0)
                                    } else if kh == nlev {
                                        t_at(nlev - 1)
                                    } else {
                                        0.5 * (t_at(kh - 1) + t_at(kh))
                                    };
                                    let qk = q_at(kh.min(nlev - 1));
                                    omega_to_w(om, p_h, tk, qk, thermo)
                                };
                                out_at(kh, T::from_f64(val));
                            }
                        } else {
                            // Full-level GPCTY (Simmons & Burridge 1981)
                            for k in 0..nlev {
                                let p_top = ak[k] + bk[k] * ps_j;
                                let p_bot = ak[k + 1] + bk[k + 1] * ps_j;
                                let dp_k = p_bot - p_top;
                                let rdp = 1.0 / dp_k;
                                let (lnpr, alph) = eval_gphpre_layer_fast(
                                    p_top,
                                    p_bot,
                                    k == 0,
                                    has_zero_top,
                                    top_pressure,
                                );
                                let p_full = 0.5 * (p_top + p_bot);
                                let db_k = hyb.db[k];
                                let rtgr = rdp * (db_k + vc[k] * lnpr * rdp);
                                let vp = ps_j * ug_at(k);
                                let dk = div_at(k);
                                let omega_over_p = rtgr * vp
                                    - rdp * alph * db_k * vp
                                    - alph * dk
                                    - rdp * s_col[k] * lnpr;
                                let om = omega_over_p * p_full;
                                let val = if config.output == VerticalVelocityOutput::Omega {
                                    om
                                } else {
                                    omega_to_w(om, p_full, t_at(k), q_at(k), thermo)
                                };
                                out_at(k, T::from_f64(val));
                            }
                        }
                    }
                    VerticalVelocityOutput::SigmaDot => {
                        let s_bot = s_col[nlev];
                        let dps_dt = match dlnps_dt {
                            Some(dt) => ps_j * dt[j],
                            None => -s_bot,
                        };
                        let p0_ref = RATM;
                        if config.level_location == LevelLocation::Half {
                            for kh in 0..=nlev {
                                let evel_p = -bk[kh] * dps_dt - s_col[kh];
                                let dp_deta = if kh == 0 {
                                    let d_eta = (ak[1] - ak[0]) / p0_ref + (bk[1] - bk[0]);
                                    if d_eta.abs() > 1.0e-12 {
                                        ((ak[1] + bk[1] * ps_j) - (ak[0] + bk[0] * ps_j)) / d_eta
                                    } else {
                                        ps_j
                                    }
                                } else if kh == nlev {
                                    let d_eta = (ak[nlev] - ak[nlev - 1]) / p0_ref
                                        + (bk[nlev] - bk[nlev - 1]);
                                    if d_eta.abs() > 1.0e-12 {
                                        ((ak[nlev] + bk[nlev] * ps_j)
                                            - (ak[nlev - 1] + bk[nlev - 1] * ps_j))
                                            / d_eta
                                    } else {
                                        ps_j
                                    }
                                } else {
                                    let d_eta = (ak[kh + 1] - ak[kh - 1]) / p0_ref
                                        + (bk[kh + 1] - bk[kh - 1]);
                                    if d_eta.abs() > 1.0e-12 {
                                        ((ak[kh + 1] + bk[kh + 1] * ps_j)
                                            - (ak[kh - 1] + bk[kh - 1] * ps_j))
                                            / d_eta
                                    } else {
                                        ps_j
                                    }
                                };
                                out_at(kh, T::from_f64(evel_p / dp_deta));
                            }
                        } else {
                            for k in 0..nlev {
                                let evel_top = -bk[k] * dps_dt - s_col[k];
                                let evel_bot = -bk[k + 1] * dps_dt - s_col[k + 1];
                                let evel_mid = 0.5 * (evel_top + evel_bot);
                                let d_eta = (ak[k + 1] - ak[k]) / p0_ref + (bk[k + 1] - bk[k]);
                                let dp_deta = if d_eta.abs() > 1.0e-12 {
                                    ((ak[k + 1] + bk[k + 1] * ps_j) - (ak[k] + bk[k] * ps_j))
                                        / d_eta
                                } else {
                                    ps_j
                                };
                                out_at(k, T::from_f64(evel_mid / dp_deta));
                            }
                        }
                    }
                }
            };

            if n_inner == 1 {
                for j in 0..ncol {
                    let s_col = &s_half[j * (nlev + 1)..(j + 1) * (nlev + 1)];
                    let div_at = |k: usize| div[j * nlev + k].to_f64();
                    let ug_at = |k: usize| u_grad_lnps.map_or(0.0, |u| u[j * nlev + k].to_f64());
                    let t_at = |k: usize| temperature.map_or(0.0, |t| t[j * nlev + k].to_f64());
                    let q_at = |k: usize| specific_humidity.map(|q| q[j * nlev + k].to_f64());
                    let dst = &mut out[j * out_nlev..(j + 1) * out_nlev];
                    eval_col(j, s_col, &div_at, &ug_at, &t_at, &q_at, &mut |k, v| {
                        dst[k] = v;
                    });
                }
            } else {
                let mut s_col = vec![0.0_f64; nlev + 1];
                for o in 0..n_outer {
                    for lj in 0..n_inner {
                        let j = o * n_inner + lj;
                        for kh in 0..=nlev {
                            s_col[kh] = s_half[(o * (nlev + 1) + kh) * n_inner + lj];
                        }
                        let div_at = |k: usize| div[(o * nlev + k) * n_inner + lj].to_f64();
                        let ug_at = |k: usize| {
                            u_grad_lnps.map_or(0.0, |u| u[(o * nlev + k) * n_inner + lj].to_f64())
                        };
                        let t_at = |k: usize| {
                            temperature.map_or(0.0, |t| t[(o * nlev + k) * n_inner + lj].to_f64())
                        };
                        let q_at = |k: usize| {
                            specific_humidity.map(|q| q[(o * nlev + k) * n_inner + lj].to_f64())
                        };
                        eval_col(j, &s_col, &div_at, &ug_at, &t_at, &q_at, &mut |k, v| {
                            out[(o * out_nlev + k) * n_inner + lj] = v;
                        });
                    }
                }
            }
            Ok(out)
        }

        VerticalCoord::HalfPressures { p_half, is_1d, ps }
        | VerticalCoord::FullPressures {
            p_full: p_half,
            is_1d,
            ps,
        } => {
            if config.output == VerticalVelocityOutput::SigmaDot {
                return Err(FullposError::InvalidArgument(
                    "output='sigma_dot' requires hybrid/sigma coordinates".to_string(),
                ));
            }
            let is_full = matches!(coord, VerticalCoord::FullPressures { .. });
            let cum_cfg = ColumnCumsumConfig {
                direction: CumsumDirection::TopDown,
                level_location: LevelLocation::Half,
                divide_by_g: false,
                skipna: config.skipna,
            };
            let s_half = column_cumsum_strided_with_constants(
                div,
                n_outer,
                nlev,
                n_inner,
                if is_full {
                    VerticalCoord::FullPressures {
                        p_full: p_half,
                        is_1d,
                        ps,
                    }
                } else {
                    VerticalCoord::HalfPressures { p_half, is_1d, ps }
                },
                BoundSpec::None,
                BoundSpec::None,
                cum_cfg,
                constants,
            )?;

            let mut out = T::alloc_zeroed(ncol * out_nlev);
            if config.level_location == LevelLocation::Half {
                if config.output == VerticalVelocityOutput::Omega {
                    for (dst, &s) in out.iter_mut().zip(s_half.iter()) {
                        *dst = T::from_f64(-s.to_f64());
                    }
                    return Ok(out);
                }
            }

            // Compute pressure centers for full-level omega or W conversion
            let p1d_opt = if is_1d {
                Some(if is_full {
                    Pressure1DGeom::from_full(
                        p_half,
                        nlev,
                        BoundSpec::None,
                        BoundSpec::None,
                        ps.is_some(),
                    )?
                } else {
                    Pressure1DGeom::from_half(
                        p_half,
                        nlev,
                        BoundSpec::None,
                        BoundSpec::None,
                        ps.is_some(),
                    )?
                })
            } else {
                None
            };

            let get_p_full = |col_j: usize, k: usize| -> f64 {
                if let Some(ref p1d) = p1d_opt {
                    0.5 * (p1d.p_lo[k] + p1d.p_hi[k])
                } else if is_full {
                    if n_inner == 1 {
                        p_half[col_j * nlev + k].to_f64()
                    } else {
                        let o = col_j / n_inner;
                        let lj = col_j % n_inner;
                        p_half[(o * nlev + k) * n_inner + lj].to_f64()
                    }
                } else if n_inner == 1 {
                    0.5 * (p_half[col_j * (nlev + 1) + k].to_f64()
                        + p_half[col_j * (nlev + 1) + k + 1].to_f64())
                } else {
                    let o = col_j / n_inner;
                    let lj = col_j % n_inner;
                    0.5 * (p_half[(o * (nlev + 1) + k) * n_inner + lj].to_f64()
                        + p_half[(o * (nlev + 1) + k + 1) * n_inner + lj].to_f64())
                }
            };

            if n_inner == 1 {
                for j in 0..ncol {
                    let s_col = &s_half[j * (nlev + 1)..(j + 1) * (nlev + 1)];
                    let dst = &mut out[j * out_nlev..(j + 1) * out_nlev];
                    if config.level_location == LevelLocation::Half {
                        for kh in 0..=nlev {
                            let om = -s_col[kh].to_f64();
                            let pk = get_p_full(j, kh.min(nlev - 1));
                            let tk = temperature.unwrap()[j * nlev + kh.min(nlev - 1)].to_f64();
                            let qk =
                                specific_humidity.map(|q| q[j * nlev + kh.min(nlev - 1)].to_f64());
                            dst[kh] = T::from_f64(omega_to_w(om, pk, tk, qk, thermo));
                        }
                    } else {
                        for k in 0..nlev {
                            let om = -0.5 * (s_col[k].to_f64() + s_col[k + 1].to_f64());
                            let val = if config.output == VerticalVelocityOutput::Omega {
                                om
                            } else {
                                let pk = get_p_full(j, k);
                                let tk = temperature.unwrap()[j * nlev + k].to_f64();
                                let qk = specific_humidity.map(|q| q[j * nlev + k].to_f64());
                                omega_to_w(om, pk, tk, qk, thermo)
                            };
                            dst[k] = T::from_f64(val);
                        }
                    }
                }
            } else {
                for o in 0..n_outer {
                    for lj in 0..n_inner {
                        let j = o * n_inner + lj;
                        if config.level_location == LevelLocation::Half {
                            for kh in 0..=nlev {
                                let om = -s_half[(o * (nlev + 1) + kh) * n_inner + lj].to_f64();
                                let pk = get_p_full(j, kh.min(nlev - 1));
                                let tk = temperature.unwrap()
                                    [(o * nlev + kh.min(nlev - 1)) * n_inner + lj]
                                    .to_f64();
                                let qk = specific_humidity.map(|q| {
                                    q[(o * nlev + kh.min(nlev - 1)) * n_inner + lj].to_f64()
                                });
                                out[(o * out_nlev + kh) * n_inner + lj] =
                                    T::from_f64(omega_to_w(om, pk, tk, qk, thermo));
                            }
                        } else {
                            for k in 0..nlev {
                                let s0 = s_half[(o * (nlev + 1) + k) * n_inner + lj].to_f64();
                                let s1 = s_half[(o * (nlev + 1) + k + 1) * n_inner + lj].to_f64();
                                let om = -0.5 * (s0 + s1);
                                let val = if config.output == VerticalVelocityOutput::Omega {
                                    om
                                } else {
                                    let pk = get_p_full(j, k);
                                    let tk = temperature.unwrap()[(o * nlev + k) * n_inner + lj]
                                        .to_f64();
                                    let qk = specific_humidity
                                        .map(|q| q[(o * nlev + k) * n_inner + lj].to_f64());
                                    omega_to_w(om, pk, tk, qk, thermo)
                                };
                                out[(o * out_nlev + k) * n_inner + lj] = T::from_f64(val);
                            }
                        }
                    }
                }
            }
            Ok(out)
        }
    }
}

/// Zero-3D cross-chunk continuity vertical velocity accumulator built atop
/// [`StreamingColumnCumsumState`].
/// Note: hybrid and 1D-pressure constructors enforce top-to-bottom level ordering (`p[0] < p[nlev-1]`)
/// because continuity integrates downward from the TOA boundary condition `omega = 0` (see
/// `StreamingVerticalVelocityState` and `vertical_velocity_strided`).
#[derive(Debug, Clone)]
pub struct StreamingVerticalVelocityState {
    cumsum: StreamingColumnCumsumState,
    hyb: Option<HybridGeom>,
    p1d: Option<Pressure1DGeom>,
    ps: Option<Vec<f64>>,
    dlnps_dt: Option<Vec<f64>>,
    config: VerticalVelocityConfig,
    constants: ThermodynamicConstants,
    input_is_f32: bool,
    has_zero_top: bool,
    vc: Vec<f64>,
    prev_s: Vec<f64>,
    consumed: bool,
}

impl StreamingVerticalVelocityState {
    /// Create a hybrid-coordinate streaming vertical velocity accumulator.
    #[allow(clippy::too_many_arguments)]
    pub fn new_hybrid(
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        dlnps_dt: Option<&[f64]>,
        config: VerticalVelocityConfig,
        constants: ThermodynamicConstants,
    ) -> Result<Self> {
        let ncol = n_outer
            .checked_mul(n_inner)
            .ok_or_else(|| FullposError::InvalidArgument("column count overflow".to_string()))?;
        if let Some(dt) = dlnps_dt {
            if dt.len() != ncol {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("dlnps_dt len {ncol}"),
                    actual: dt.len().to_string(),
                });
            }
        }
        let hyb = HybridGeom::new(ak, bk, nlev, ps, ncol)?;
        if hyb.reversed {
            return Err(FullposError::InvalidArgument(
                "StreamingVerticalVelocityState hybrid mode expects top-to-bottom ordering"
                    .to_string(),
            ));
        }
        let cumsum = StreamingColumnCumsumState::new_hybrid(
            n_outer,
            nlev,
            n_inner,
            ak,
            bk,
            ps,
            BoundSpec::None,
            BoundSpec::None,
            ColumnCumsumConfig {
                direction: CumsumDirection::TopDown,
                level_location: LevelLocation::Half,
                divide_by_g: false,
                skipna: config.skipna,
            },
            constants,
        )?;
        let has_zero_top =
            !ps.is_empty() && ak[0] + bk[0] * ps[0] <= constants.effective_top_pressure();
        let mut vc = Vec::with_capacity(nlev);
        for k in 0..nlev {
            vc.push(ak[k + 1] * bk[k] - ak[k] * bk[k + 1]);
        }
        Ok(Self {
            cumsum,
            hyb: Some(hyb),
            p1d: None,
            ps: Some(ps.to_vec()),
            dlnps_dt: dlnps_dt.map(|s| s.to_vec()),
            config,
            constants,
            input_is_f32: false,
            has_zero_top,
            vc,
            prev_s: vec![0.0_f64; ncol],
            consumed: false,
        })
    }

    /// Create a 1D pressure-coordinate streaming vertical velocity accumulator.
    #[allow(clippy::too_many_arguments)]
    pub fn new_pressure_1d<P: FullposFloat>(
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        pressures: &[P],
        is_full: bool,
        ps: Option<&[f64]>,
        config: VerticalVelocityConfig,
        constants: ThermodynamicConstants,
    ) -> Result<Self> {
        if config.output == VerticalVelocityOutput::SigmaDot {
            return Err(FullposError::InvalidArgument(
                "output='sigma_dot' requires hybrid/sigma coordinates".to_string(),
            ));
        }
        let p1d = if is_full {
            Pressure1DGeom::from_full(
                pressures,
                nlev,
                BoundSpec::None,
                BoundSpec::None,
                ps.is_some(),
            )?
        } else {
            Pressure1DGeom::from_half(
                pressures,
                nlev,
                BoundSpec::None,
                BoundSpec::None,
                ps.is_some(),
            )?
        };
        if p1d.reversed {
            return Err(FullposError::InvalidArgument(
                "StreamingVerticalVelocityState pressure mode expects ascending pressures"
                    .to_string(),
            ));
        }
        let cumsum = StreamingColumnCumsumState::new_pressure_1d(
            n_outer,
            nlev,
            n_inner,
            pressures,
            is_full,
            ps,
            BoundSpec::None,
            BoundSpec::None,
            ColumnCumsumConfig {
                direction: CumsumDirection::TopDown,
                level_location: LevelLocation::Half,
                divide_by_g: false,
                skipna: config.skipna,
            },
            constants,
        )?;
        let ncol = n_outer * n_inner;
        Ok(Self {
            cumsum,
            hyb: None,
            p1d: Some(p1d),
            ps: ps.map(|s| s.to_vec()),
            dlnps_dt: None,
            config,
            constants,
            input_is_f32: false,
            has_zero_top: false,
            vc: Vec::new(),
            prev_s: vec![0.0_f64; ncol],
            consumed: false,
        })
    }

    /// Record input precision (`f32` vs `f64`) used by `StreamingAccumulator::estimate_memory_bytes`.
    pub fn with_input_is_f32(mut self, input_is_f32: bool) -> Self {
        self.input_is_f32 = input_is_f32;
        self
    }

    /// Number of vertical levels accumulated so far along the top-down pass.
    pub fn steps_done(&self) -> usize {
        self.cumsum.steps_done()
    }

    /// Total number of model/pressure levels expected across all chunks.
    pub fn nlev(&self) -> usize {
        self.cumsum.nlev()
    }

    /// Outer leading dimension size (`n_outer` planes before the vertical axis).
    pub fn n_outer(&self) -> usize {
        self.cumsum.n_outer()
    }

    /// Inner trailing dimension size (`n_inner` columns after the vertical axis).
    pub fn n_inner(&self) -> usize {
        self.cumsum.n_inner()
    }

    /// Estimate resident state, per-level input, and tile scratch bytes for `chunk_levels`.
    pub fn estimate_memory_bytes_typed(
        &self,
        chunk_levels: usize,
        is_f32: bool,
    ) -> Result<StreamingMemoryEstimate> {
        let est = self
            .cumsum
            .estimate_memory_bytes_typed(chunk_levels, is_f32)?;
        let ncol = self.cumsum.ncol();
        let extra_state = (self.prev_s.len() + self.dlnps_dt.as_ref().map_or(0, |v| v.len()))
            * std::mem::size_of::<f64>();
        let state_bytes = est.state_bytes.saturating_add(extra_state as u64);
        let threads = rayon::current_num_threads().max(1) as u64;
        let tile_scratch_bytes = est.tile_scratch_bytes
            + threads * (fullpos_core::runtime_config::stream_tile_cols() as u64) * 16;
        StreamingMemoryEstimate::new(
            ncol,
            self.cumsum.nlev(),
            chunk_levels,
            state_bytes,
            est.per_level_input_bytes,
            tile_scratch_bytes,
        )
    }

    /// Clear accumulated column-cumsum state and `prev_s` seam buffers for reuse.
    pub fn reset(&mut self) {
        self.cumsum.reset();
        reset_vec_with(&mut self.prev_s, self.cumsum.ncol(), 0.0);
        self.consumed = false;
    }

    /// Process a contiguous top-down vertical chunk `[k_start, k_stop)` and return the emitted
    /// vertical velocity chunk (`omega`, `w`, or `sigma_dot` when `dlnps_dt` is supplied).
    #[allow(clippy::too_many_arguments)]
    pub fn update_chunk<T: ZeroAllocFloat>(
        &mut self,
        div_chunk: &[T],
        u_grad_lnps_chunk: Option<&[T]>,
        temperature_chunk: Option<&[T]>,
        specific_humidity_chunk: Option<&[T]>,
        chunk_levels: usize,
        k_start: Option<usize>,
        k_stop: Option<usize>,
    ) -> Result<Vec<T>> {
        ensure_not_consumed(self.consumed)?;
        if chunk_levels == 0 {
            return Err(FullposError::InvalidArgument(
                "chunk_levels must be positive".to_string(),
            ));
        }
        let ncol = self.cumsum.ncol();
        let n_outer = self.cumsum.n_outer();
        let n_inner = self.cumsum.n_inner();
        let expected_in = ncol
            .checked_mul(chunk_levels)
            .ok_or_else(|| FullposError::InvalidArgument("chunk length overflow".to_string()))?;
        if div_chunk.len() != expected_in {
            return Err(FullposError::DimensionMismatch {
                expected: format!("div_chunk len {expected_in}"),
                actual: div_chunk.len().to_string(),
            });
        }
        if let Some(ug) = u_grad_lnps_chunk {
            if ug.len() != expected_in {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("u_grad_lnps_chunk len {expected_in}"),
                    actual: ug.len().to_string(),
                });
            }
        }
        if self.config.output == VerticalVelocityOutput::W {
            let t = temperature_chunk.ok_or_else(|| {
                FullposError::InvalidArgument(
                    "temperature_chunk is required when output='w'".to_string(),
                )
            })?;
            if t.len() != expected_in {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("temperature_chunk len {expected_in}"),
                    actual: t.len().to_string(),
                });
            }
            if let Some(q) = specific_humidity_chunk {
                if q.len() != expected_in {
                    return Err(FullposError::DimensionMismatch {
                        expected: format!("specific_humidity_chunk len {expected_in}"),
                        actual: q.len().to_string(),
                    });
                }
            }
        }

        let ks = k_start.unwrap_or_else(|| self.cumsum.steps_done());
        let ke = k_stop.unwrap_or(ks + chunk_levels);
        let is_first_chunk = self.cumsum.steps_done() == 0;
        let tile_w = fullpos_core::runtime_config::stream_tile_cols().max(1);

        // Build effective integrand chunk for StreamingColumnCumsumState
        let eff_div_chunk = self.build_eff_div_chunk(
            div_chunk,
            u_grad_lnps_chunk,
            ks,
            chunk_levels,
            n_outer,
            n_inner,
            tile_w,
        );

        // Advance StreamingColumnCumsumState (returns half-level S_chunk!)
        let s_half_chunk =
            self.cumsum
                .update_chunk(&eff_div_chunk, chunk_levels, Some(ks), Some(ke))?;
        let s_chunk_nlev = chunk_levels + usize::from(is_first_chunk);
        let out_chunk_nlev = chunk_levels
            + usize::from(self.config.level_location == LevelLocation::Half && is_first_chunk);
        let mut out = T::alloc_zeroed(ncol * out_chunk_nlev);

        if self.hyb.is_some()
            && self.config.output == VerticalVelocityOutput::SigmaDot
            && self.dlnps_dt.is_none()
        {
            return Err(FullposError::InvalidArgument(
                "StreamingVerticalVelocityState with output='sigma_dot' requires dlnps_dt for single-pass chunk emission".to_string(),
            ));
        }
        if ncol == 0 {
            return Ok(out);
        }

        let use_default = use_default_thermo(Some(&self.constants));
        let custom_thermo = if use_default {
            None
        } else {
            Some(self.constants.into_effective_custom()?)
        };

        if let Some(ref hyb) = self.hyb {
            let ps_s = self.ps.as_ref().unwrap();
            let dlnps_dt = self.dlnps_dt.as_deref();
            if use_default {
                emit_hybrid_chunk_impl(
                    hyb,
                    ps_s,
                    dlnps_dt,
                    &self.vc,
                    self.has_zero_top,
                    self.config,
                    &mut self.prev_s,
                    &s_half_chunk,
                    div_chunk,
                    u_grad_lnps_chunk,
                    temperature_chunk,
                    specific_humidity_chunk,
                    &mut out,
                    ks,
                    chunk_levels,
                    s_chunk_nlev,
                    out_chunk_nlev,
                    is_first_chunk,
                    n_outer,
                    n_inner,
                    tile_w,
                    DefaultThermo,
                );
            } else {
                emit_hybrid_chunk_impl(
                    hyb,
                    ps_s,
                    dlnps_dt,
                    &self.vc,
                    self.has_zero_top,
                    self.config,
                    &mut self.prev_s,
                    &s_half_chunk,
                    div_chunk,
                    u_grad_lnps_chunk,
                    temperature_chunk,
                    specific_humidity_chunk,
                    &mut out,
                    ks,
                    chunk_levels,
                    s_chunk_nlev,
                    out_chunk_nlev,
                    is_first_chunk,
                    n_outer,
                    n_inner,
                    tile_w,
                    custom_thermo.unwrap(),
                );
            }
        } else {
            let p1d = self.p1d.as_ref().unwrap();
            if use_default {
                emit_pressure_chunk_impl(
                    p1d,
                    self.config,
                    &mut self.prev_s,
                    &s_half_chunk,
                    temperature_chunk,
                    specific_humidity_chunk,
                    &mut out,
                    ks,
                    chunk_levels,
                    s_chunk_nlev,
                    out_chunk_nlev,
                    is_first_chunk,
                    n_outer,
                    n_inner,
                    tile_w,
                    DefaultThermo,
                );
            } else {
                emit_pressure_chunk_impl(
                    p1d,
                    self.config,
                    &mut self.prev_s,
                    &s_half_chunk,
                    temperature_chunk,
                    specific_humidity_chunk,
                    &mut out,
                    ks,
                    chunk_levels,
                    s_chunk_nlev,
                    out_chunk_nlev,
                    is_first_chunk,
                    n_outer,
                    n_inner,
                    tile_w,
                    custom_thermo.unwrap(),
                );
            }
        }

        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_eff_div_chunk<T: ZeroAllocFloat>(
        &self,
        div_chunk: &[T],
        u_grad_lnps_chunk: Option<&[T]>,
        ks: usize,
        chunk_levels: usize,
        n_outer: usize,
        n_inner: usize,
        tile_w: usize,
    ) -> Vec<f64> {
        let expected_in = div_chunk.len();
        if expected_in == 0 {
            return Vec::new();
        }
        let par = should_parallelize(expected_in);
        let mut buf = vec![0.0_f64; expected_in];
        if let (Some(ref hyb), Some(ug)) = (&self.hyb, u_grad_lnps_chunk) {
            let ps_s = self.ps.as_ref().unwrap();
            if n_inner == 1 {
                let tile_elems = tile_w * chunk_levels;
                if par {
                    buf.par_chunks_mut(tile_elems)
                        .zip(div_chunk.par_chunks(tile_elems))
                        .zip(ug.par_chunks(tile_elems))
                        .zip(ps_s.par_chunks(tile_w))
                        .for_each(|(((dst_tile, div_tile), ug_tile), ps_tile)| {
                            run_flat_eff_tile(
                                hyb,
                                ks,
                                chunk_levels,
                                dst_tile,
                                div_tile,
                                ug_tile,
                                ps_tile,
                            );
                        });
                } else {
                    buf.chunks_mut(tile_elems)
                        .zip(div_chunk.chunks(tile_elems))
                        .zip(ug.chunks(tile_elems))
                        .zip(ps_s.chunks(tile_w))
                        .for_each(|(((dst_tile, div_tile), ug_tile), ps_tile)| {
                            run_flat_eff_tile(
                                hyb,
                                ks,
                                chunk_levels,
                                dst_tile,
                                div_tile,
                                ug_tile,
                                ps_tile,
                            );
                        });
                }
            } else {
                let (mut flat_tiles, tiles_per_row) =
                    collect_strided_tiles_mut(&mut buf, n_outer, chunk_levels, n_inner, tile_w);
                let run_strided_tile = |(tile_idx, rows): (usize, &mut [Option<&mut [f64]>])| {
                    let o = tile_idx / tiles_per_row;
                    let t = tile_idx % tiles_per_row;
                    let col_start = t * tile_w;
                    let tile_cols = (n_inner - col_start).min(tile_w);
                    let ps_tile =
                        &ps_s[o * n_inner + col_start..o * n_inner + col_start + tile_cols];
                    for (lk, dst_opt) in rows.iter_mut().enumerate() {
                        let dst_row = dst_opt.as_deref_mut().unwrap();
                        let k_glob = ks + lk;
                        let da_k = hyb.da[k_glob];
                        let db_k = hyb.db[k_glob];
                        let row_off = (o * chunk_levels + lk) * n_inner + col_start;
                        let div_row = &div_chunk[row_off..row_off + tile_cols];
                        let ug_row = &ug[row_off..row_off + tile_cols];
                        for lj in 0..tile_cols {
                            let ps_j = ps_tile[lj];
                            let dp_k = da_k + db_k * ps_j;
                            dst_row[lj] =
                                div_row[lj].to_f64() + (db_k / dp_k) * ps_j * ug_row[lj].to_f64();
                        }
                    }
                };
                if par {
                    flat_tiles
                        .par_chunks_exact_mut(chunk_levels)
                        .enumerate()
                        .for_each(run_strided_tile);
                } else {
                    flat_tiles
                        .chunks_exact_mut(chunk_levels)
                        .enumerate()
                        .for_each(run_strided_tile);
                }
            }
        } else {
            let copy_tile = |(dst, src): (&mut [f64], &[T])| {
                for (d, s) in dst.iter_mut().zip(src.iter()) {
                    *d = s.to_f64();
                }
            };
            if par {
                buf.par_chunks_mut(tile_w)
                    .zip(div_chunk.par_chunks(tile_w))
                    .for_each(copy_tile);
            } else {
                buf.chunks_mut(tile_w)
                    .zip(div_chunk.chunks(tile_w))
                    .for_each(copy_tile);
            }
        }
        buf
    }

    /// Return finalized 2D surface mass-divergence tendency `-S_bot` (`dps_dt` [Pa s-1])
    /// accumulated across the column.
    pub fn finalize_surface_pressure_tendency(&self) -> Vec<f64> {
        let tot = self.cumsum.finalize::<f64>();
        tot.into_iter().map(|s| -s).collect()
    }

    /// Return finalized 2D surface pressure tendency, optionally consuming internal buffers.
    pub fn finalize_surface_pressure_tendency_with_consume(
        &mut self,
        consume: bool,
    ) -> Result<Vec<f64>> {
        ensure_not_consumed(self.consumed)?;
        let mut tot = self.cumsum.finalize_f64_with_consume(consume)?;
        for v in &mut tot {
            *v = -*v;
        }
        if consume {
            drop(std::mem::take(&mut self.prev_s));
            self.consumed = true;
        }
        Ok(tot)
    }
}

impl StreamingAccumulator for StreamingVerticalVelocityState {
    type Output = Vec<f64>;

    fn estimate_memory_bytes(&self, chunk_levels: usize) -> Result<StreamingMemoryEstimate> {
        self.estimate_memory_bytes_typed(chunk_levels, self.input_is_f32)
    }

    fn reset(&mut self) {
        StreamingVerticalVelocityState::reset(self);
    }

    fn finalize(&self) -> Result<Self::Output> {
        ensure_not_consumed(self.consumed)?;
        Ok(self.finalize_surface_pressure_tendency())
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        self.finalize_surface_pressure_tendency_with_consume(consume)
    }
}

fn collect_strided_tiles_mut<T>(
    buf: &mut [T],
    n_outer: usize,
    nlev_c: usize,
    n_inner: usize,
    tile_w: usize,
) -> (Vec<Option<&mut [T]>>, usize) {
    let tiles_per_row = n_inner.div_ceil(tile_w);
    let mut flat: Vec<Option<&mut [T]>> = Vec::with_capacity(n_outer * tiles_per_row * nlev_c);
    flat.resize_with(n_outer * tiles_per_row * nlev_c, || None);
    for (o, plane) in buf.chunks_exact_mut(nlev_c * n_inner).enumerate() {
        for (lk, row) in plane.chunks_exact_mut(n_inner).enumerate() {
            for (t_idx, chunk) in row.chunks_mut(tile_w).enumerate() {
                flat[(o * tiles_per_row + t_idx) * nlev_c + lk] = Some(chunk);
            }
        }
    }
    (flat, tiles_per_row)
}

fn run_flat_eff_tile<T: ZeroAllocFloat>(
    hyb: &HybridGeom,
    ks: usize,
    chunk_levels: usize,
    dst_tile: &mut [f64],
    div_tile: &[T],
    ug_tile: &[T],
    ps_tile: &[f64],
) {
    for (lj, ((dst_col, div_col), ug_col)) in dst_tile
        .chunks_exact_mut(chunk_levels)
        .zip(div_tile.chunks_exact(chunk_levels))
        .zip(ug_tile.chunks_exact(chunk_levels))
        .enumerate()
    {
        let ps_j = ps_tile[lj];
        for lk in 0..chunk_levels {
            let k_glob = ks + lk;
            let dp_k = hyb.da[k_glob] + hyb.db[k_glob] * ps_j;
            dst_col[lk] =
                div_col[lk].to_f64() + (hyb.db[k_glob] / dp_k) * ps_j * ug_col[lk].to_f64();
        }
    }
}

fn collect_prev_s_tiles_mut(
    prev_s: &mut [f64],
    n_outer: usize,
    n_inner: usize,
    tile_w: usize,
) -> Vec<&mut [f64]> {
    let tiles_per_row = n_inner.div_ceil(tile_w);
    let mut prev_tiles = Vec::with_capacity(n_outer * tiles_per_row);
    for prev_plane in prev_s.chunks_exact_mut(n_inner) {
        prev_tiles.extend(prev_plane.chunks_mut(tile_w));
    }
    prev_tiles
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_hybrid_half_val<C: ThermoConstSource>(
    hyb: &HybridGeom,
    config: VerticalVelocityConfig,
    k_glob: usize,
    ps_j: f64,
    s_cur: f64,
    ug_val: f64,
    dlnps_dt_j: Option<f64>,
    t_val: f64,
    q_val: Option<f64>,
    thermo: C,
) -> f64 {
    let kh_glob = k_glob + 1;
    match config.output {
        VerticalVelocityOutput::Omega | VerticalVelocityOutput::W => {
            let p_h = hyb.ak[kh_glob] + hyb.bk[kh_glob] * ps_j;
            let om = hyb.bk[kh_glob] * ps_j * ug_val - s_cur;
            if config.output == VerticalVelocityOutput::Omega {
                om
            } else {
                omega_to_w(om, p_h, t_val, q_val, thermo)
            }
        }
        VerticalVelocityOutput::SigmaDot => {
            let dps_dt = ps_j * dlnps_dt_j.unwrap();
            let evel_p = -hyb.bk[kh_glob] * dps_dt - s_cur;
            let d_eta = (hyb.ak[k_glob + 1] - hyb.ak[k_glob]) / RATM
                + (hyb.bk[k_glob + 1] - hyb.bk[k_glob]);
            let dp_deta = if d_eta.abs() > 1.0e-12 {
                ((hyb.ak[k_glob + 1] + hyb.bk[k_glob + 1] * ps_j)
                    - (hyb.ak[k_glob] + hyb.bk[k_glob] * ps_j))
                    / d_eta
            } else {
                ps_j
            };
            evel_p / dp_deta
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_hybrid_full_val<C: ThermoConstSource>(
    hyb: &HybridGeom,
    vc_k: f64,
    has_zero_top: bool,
    config: VerticalVelocityConfig,
    k_glob: usize,
    ps_j: f64,
    s_top: f64,
    s_cur: f64,
    div_val: f64,
    ug_val: f64,
    dlnps_dt_j: Option<f64>,
    t_val: f64,
    q_val: Option<f64>,
    thermo: C,
) -> f64 {
    let p_top = hyb.ak[k_glob] + hyb.bk[k_glob] * ps_j;
    let p_bot = hyb.ak[k_glob + 1] + hyb.bk[k_glob + 1] * ps_j;
    let dp_k = p_bot - p_top;
    match config.output {
        VerticalVelocityOutput::Omega | VerticalVelocityOutput::W => {
            let rdp = 1.0 / dp_k;
            let (lnpr, alph) = eval_gphpre_layer_fast(
                p_top,
                p_bot,
                k_glob == 0,
                has_zero_top,
                thermo.top_pressure(),
            );
            let p_full = 0.5 * (p_top + p_bot);
            let db_k = hyb.db[k_glob];
            let rtgr = rdp * (db_k + vc_k * lnpr * rdp);
            let vp = ps_j * ug_val;
            let om =
                (rtgr * vp - rdp * alph * db_k * vp - alph * div_val - rdp * s_top * lnpr) * p_full;
            if config.output == VerticalVelocityOutput::Omega {
                om
            } else {
                omega_to_w(om, p_full, t_val, q_val, thermo)
            }
        }
        VerticalVelocityOutput::SigmaDot => {
            let dps_dt = ps_j * dlnps_dt_j.unwrap();
            let evel_top = -hyb.bk[k_glob] * dps_dt - s_top;
            let evel_bot = -hyb.bk[k_glob + 1] * dps_dt - s_cur;
            let evel_mid = 0.5 * (evel_top + evel_bot);
            let d_eta = (hyb.ak[k_glob + 1] - hyb.ak[k_glob]) / RATM
                + (hyb.bk[k_glob + 1] - hyb.bk[k_glob]);
            let dp_deta = if d_eta.abs() > 1.0e-12 {
                dp_k / d_eta
            } else {
                ps_j
            };
            evel_mid / dp_deta
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_hybrid_chunk_impl<T: ZeroAllocFloat, C: ThermoConstSource>(
    hyb: &HybridGeom,
    ps_s: &[f64],
    dlnps_dt: Option<&[f64]>,
    vc: &[f64],
    has_zero_top: bool,
    config: VerticalVelocityConfig,
    prev_s: &mut [f64],
    s_half_chunk: &[f64],
    div_chunk: &[T],
    u_grad_lnps_chunk: Option<&[T]>,
    temperature_chunk: Option<&[T]>,
    specific_humidity_chunk: Option<&[T]>,
    out: &mut [T],
    ks: usize,
    chunk_levels: usize,
    s_chunk_nlev: usize,
    out_chunk_nlev: usize,
    is_first_chunk: bool,
    n_outer: usize,
    n_inner: usize,
    tile_w: usize,
    thermo: C,
) {
    let ncol = n_outer * n_inner;
    let par = should_parallelize(ncol * chunk_levels);
    if n_inner == 1 {
        let run_tile = |(t_idx, (prev_tile, out_tile)): (usize, (&mut [f64], &mut [T]))| {
            let col_start = t_idx * tile_w;
            for (lj, prev_s_val) in prev_tile.iter_mut().enumerate() {
                let j = col_start + lj;
                let ps_j = ps_s[j];
                let dt_j = dlnps_dt.map(|dt| dt[j]);
                let s_col = &s_half_chunk[j * s_chunk_nlev..(j + 1) * s_chunk_nlev];
                let dst = &mut out_tile[lj * out_chunk_nlev..(lj + 1) * out_chunk_nlev];
                let in_base = j * chunk_levels;
                if config.level_location == LevelLocation::Half {
                    if is_first_chunk {
                        dst[0] = T::ZERO;
                    }
                    for lk in 0..chunk_levels {
                        let s_idx = if is_first_chunk { lk + 1 } else { lk };
                        let s_cur = s_col[s_idx];
                        let ug_val = u_grad_lnps_chunk.map_or(0.0, |u| u[in_base + lk].to_f64());
                        let t_val = temperature_chunk.map_or(0.0, |t| t[in_base + lk].to_f64());
                        let q_val = specific_humidity_chunk.map(|q| q[in_base + lk].to_f64());
                        let val = eval_hybrid_half_val(
                            hyb,
                            config,
                            ks + lk,
                            ps_j,
                            s_cur,
                            ug_val,
                            dt_j,
                            t_val,
                            q_val,
                            thermo,
                        );
                        dst[s_idx] = T::from_f64(val);
                        *prev_s_val = s_cur;
                    }
                } else {
                    for lk in 0..chunk_levels {
                        let s_idx = if is_first_chunk { lk + 1 } else { lk };
                        let s_cur = s_col[s_idx];
                        let k_glob = ks + lk;
                        let div_val = div_chunk[in_base + lk].to_f64();
                        let ug_val = u_grad_lnps_chunk.map_or(0.0, |u| u[in_base + lk].to_f64());
                        let t_val = temperature_chunk.map_or(0.0, |t| t[in_base + lk].to_f64());
                        let q_val = specific_humidity_chunk.map(|q| q[in_base + lk].to_f64());
                        let val = eval_hybrid_full_val(
                            hyb,
                            vc[k_glob],
                            has_zero_top,
                            config,
                            k_glob,
                            ps_j,
                            *prev_s_val,
                            s_cur,
                            div_val,
                            ug_val,
                            dt_j,
                            t_val,
                            q_val,
                            thermo,
                        );
                        dst[lk] = T::from_f64(val);
                        *prev_s_val = s_cur;
                    }
                }
            }
        };
        if par {
            prev_s
                .par_chunks_mut(tile_w)
                .zip(out.par_chunks_mut(tile_w * out_chunk_nlev))
                .enumerate()
                .for_each(run_tile);
        } else {
            prev_s
                .chunks_mut(tile_w)
                .zip(out.chunks_mut(tile_w * out_chunk_nlev))
                .enumerate()
                .for_each(run_tile);
        }
    } else {
        let (mut flat_out, tiles_per_row) =
            collect_strided_tiles_mut(out, n_outer, out_chunk_nlev, n_inner, tile_w);
        let prev_tiles = collect_prev_s_tiles_mut(prev_s, n_outer, n_inner, tile_w);
        if par {
            flat_out
                .par_chunks_exact_mut(out_chunk_nlev)
                .zip(prev_tiles.into_par_iter())
                .enumerate()
                .for_each(|(tile_idx, (out_rows, prev_tile))| {
                    run_hybrid_strided_tile(
                        tile_idx,
                        tiles_per_row,
                        out_rows,
                        prev_tile,
                        hyb,
                        ps_s,
                        dlnps_dt,
                        vc,
                        has_zero_top,
                        config,
                        s_half_chunk,
                        div_chunk,
                        u_grad_lnps_chunk,
                        temperature_chunk,
                        specific_humidity_chunk,
                        ks,
                        chunk_levels,
                        s_chunk_nlev,
                        is_first_chunk,
                        n_inner,
                        tile_w,
                        thermo,
                    );
                });
        } else {
            flat_out
                .chunks_exact_mut(out_chunk_nlev)
                .zip(prev_tiles)
                .enumerate()
                .for_each(|(tile_idx, (out_rows, prev_tile))| {
                    run_hybrid_strided_tile(
                        tile_idx,
                        tiles_per_row,
                        out_rows,
                        prev_tile,
                        hyb,
                        ps_s,
                        dlnps_dt,
                        vc,
                        has_zero_top,
                        config,
                        s_half_chunk,
                        div_chunk,
                        u_grad_lnps_chunk,
                        temperature_chunk,
                        specific_humidity_chunk,
                        ks,
                        chunk_levels,
                        s_chunk_nlev,
                        is_first_chunk,
                        n_inner,
                        tile_w,
                        thermo,
                    );
                });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_hybrid_strided_tile<T: ZeroAllocFloat, C: ThermoConstSource>(
    tile_idx: usize,
    tiles_per_row: usize,
    out_rows: &mut [Option<&mut [T]>],
    prev_tile: &mut [f64],
    hyb: &HybridGeom,
    ps_s: &[f64],
    dlnps_dt: Option<&[f64]>,
    vc: &[f64],
    has_zero_top: bool,
    config: VerticalVelocityConfig,
    s_half_chunk: &[f64],
    div_chunk: &[T],
    u_grad_lnps_chunk: Option<&[T]>,
    temperature_chunk: Option<&[T]>,
    specific_humidity_chunk: Option<&[T]>,
    ks: usize,
    chunk_levels: usize,
    s_chunk_nlev: usize,
    is_first_chunk: bool,
    n_inner: usize,
    tile_w: usize,
    thermo: C,
) {
    let o = tile_idx / tiles_per_row;
    let t = tile_idx % tiles_per_row;
    let col_start = t * tile_w;
    let tile_cols = prev_tile.len();
    let ps_tile = &ps_s[o * n_inner + col_start..o * n_inner + col_start + tile_cols];
    let dt_tile =
        dlnps_dt.map(|dt| &dt[o * n_inner + col_start..o * n_inner + col_start + tile_cols]);
    if config.level_location == LevelLocation::Half {
        if is_first_chunk {
            out_rows[0].as_deref_mut().unwrap().fill(T::ZERO);
        }
        for lk in 0..chunk_levels {
            let k_glob = ks + lk;
            let s_idx = if is_first_chunk { lk + 1 } else { lk };
            let s_off = (o * s_chunk_nlev + s_idx) * n_inner + col_start;
            let s_row = &s_half_chunk[s_off..s_off + tile_cols];
            let in_off = (o * chunk_levels + lk) * n_inner + col_start;
            let ug_row = u_grad_lnps_chunk.map(|u| &u[in_off..in_off + tile_cols]);
            let t_row = temperature_chunk.map(|t| &t[in_off..in_off + tile_cols]);
            let q_row = specific_humidity_chunk.map(|q| &q[in_off..in_off + tile_cols]);
            let out_row = out_rows[s_idx].as_deref_mut().unwrap();
            for lj in 0..tile_cols {
                let s_cur = s_row[lj];
                let val = eval_hybrid_half_val(
                    hyb,
                    config,
                    k_glob,
                    ps_tile[lj],
                    s_cur,
                    ug_row.map_or(0.0, |u| u[lj].to_f64()),
                    dt_tile.map(|dt| dt[lj]),
                    t_row.map_or(0.0, |t| t[lj].to_f64()),
                    q_row.map(|q| q[lj].to_f64()),
                    thermo,
                );
                out_row[lj] = T::from_f64(val);
                prev_tile[lj] = s_cur;
            }
        }
    } else {
        for (lk, out_opt) in out_rows.iter_mut().enumerate().take(chunk_levels) {
            let k_glob = ks + lk;
            let vc_k = vc[k_glob];
            let s_idx = if is_first_chunk { lk + 1 } else { lk };
            let s_off = (o * s_chunk_nlev + s_idx) * n_inner + col_start;
            let s_row = &s_half_chunk[s_off..s_off + tile_cols];
            let in_off = (o * chunk_levels + lk) * n_inner + col_start;
            let div_row = &div_chunk[in_off..in_off + tile_cols];
            let ug_row = u_grad_lnps_chunk.map(|u| &u[in_off..in_off + tile_cols]);
            let t_row = temperature_chunk.map(|t| &t[in_off..in_off + tile_cols]);
            let q_row = specific_humidity_chunk.map(|q| &q[in_off..in_off + tile_cols]);
            let out_row = out_opt.as_deref_mut().unwrap();
            for lj in 0..tile_cols {
                let s_cur = s_row[lj];
                let val = eval_hybrid_full_val(
                    hyb,
                    vc_k,
                    has_zero_top,
                    config,
                    k_glob,
                    ps_tile[lj],
                    prev_tile[lj],
                    s_cur,
                    div_row[lj].to_f64(),
                    ug_row.map_or(0.0, |u| u[lj].to_f64()),
                    dt_tile.map(|dt| dt[lj]),
                    t_row.map_or(0.0, |t| t[lj].to_f64()),
                    q_row.map(|q| q[lj].to_f64()),
                    thermo,
                );
                out_row[lj] = T::from_f64(val);
                prev_tile[lj] = s_cur;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_pressure_chunk_impl<T: ZeroAllocFloat, C: ThermoConstSource>(
    p1d: &Pressure1DGeom,
    config: VerticalVelocityConfig,
    prev_s: &mut [f64],
    s_half_chunk: &[f64],
    temperature_chunk: Option<&[T]>,
    specific_humidity_chunk: Option<&[T]>,
    out: &mut [T],
    ks: usize,
    chunk_levels: usize,
    s_chunk_nlev: usize,
    out_chunk_nlev: usize,
    is_first_chunk: bool,
    n_outer: usize,
    n_inner: usize,
    tile_w: usize,
    thermo: C,
) {
    let ncol = n_outer * n_inner;
    let par = should_parallelize(ncol * chunk_levels);
    if n_inner == 1 {
        let run_tile = |(t_idx, (prev_tile, out_tile)): (usize, (&mut [f64], &mut [T]))| {
            let col_start = t_idx * tile_w;
            for (lj, prev_s_val) in prev_tile.iter_mut().enumerate() {
                let j = col_start + lj;
                let s_col = &s_half_chunk[j * s_chunk_nlev..(j + 1) * s_chunk_nlev];
                let dst = &mut out_tile[lj * out_chunk_nlev..(lj + 1) * out_chunk_nlev];
                let in_base = j * chunk_levels;
                if config.level_location == LevelLocation::Half {
                    if is_first_chunk {
                        dst[0] = T::ZERO;
                    }
                    for lk in 0..chunk_levels {
                        let s_idx = if is_first_chunk { lk + 1 } else { lk };
                        let s_cur = s_col[s_idx];
                        let om = -s_cur;
                        let val = if config.output == VerticalVelocityOutput::Omega {
                            om
                        } else {
                            let k_glob = ks + lk;
                            let pk = 0.5 * (p1d.p_lo[k_glob] + p1d.p_hi[k_glob]);
                            let t_val = temperature_chunk.map_or(0.0, |t| t[in_base + lk].to_f64());
                            let q_val = specific_humidity_chunk.map(|q| q[in_base + lk].to_f64());
                            omega_to_w(om, pk, t_val, q_val, thermo)
                        };
                        dst[s_idx] = T::from_f64(val);
                        *prev_s_val = s_cur;
                    }
                } else {
                    for lk in 0..chunk_levels {
                        let s_idx = if is_first_chunk { lk + 1 } else { lk };
                        let s_cur = s_col[s_idx];
                        let om = -0.5 * (*prev_s_val + s_cur);
                        let val = if config.output == VerticalVelocityOutput::Omega {
                            om
                        } else {
                            let k_glob = ks + lk;
                            let pk = 0.5 * (p1d.p_lo[k_glob] + p1d.p_hi[k_glob]);
                            let t_val = temperature_chunk.map_or(0.0, |t| t[in_base + lk].to_f64());
                            let q_val = specific_humidity_chunk.map(|q| q[in_base + lk].to_f64());
                            omega_to_w(om, pk, t_val, q_val, thermo)
                        };
                        dst[lk] = T::from_f64(val);
                        *prev_s_val = s_cur;
                    }
                }
            }
        };
        if par {
            prev_s
                .par_chunks_mut(tile_w)
                .zip(out.par_chunks_mut(tile_w * out_chunk_nlev))
                .enumerate()
                .for_each(run_tile);
        } else {
            prev_s
                .chunks_mut(tile_w)
                .zip(out.chunks_mut(tile_w * out_chunk_nlev))
                .enumerate()
                .for_each(run_tile);
        }
    } else {
        let (mut flat_out, tiles_per_row) =
            collect_strided_tiles_mut(out, n_outer, out_chunk_nlev, n_inner, tile_w);
        let prev_tiles = collect_prev_s_tiles_mut(prev_s, n_outer, n_inner, tile_w);
        if par {
            flat_out
                .par_chunks_exact_mut(out_chunk_nlev)
                .zip(prev_tiles.into_par_iter())
                .enumerate()
                .for_each(|(tile_idx, (out_rows, prev_tile))| {
                    run_pressure_strided_tile(
                        tile_idx,
                        tiles_per_row,
                        out_rows,
                        prev_tile,
                        p1d,
                        config,
                        s_half_chunk,
                        temperature_chunk,
                        specific_humidity_chunk,
                        ks,
                        chunk_levels,
                        s_chunk_nlev,
                        is_first_chunk,
                        n_inner,
                        tile_w,
                        thermo,
                    );
                });
        } else {
            flat_out
                .chunks_exact_mut(out_chunk_nlev)
                .zip(prev_tiles)
                .enumerate()
                .for_each(|(tile_idx, (out_rows, prev_tile))| {
                    run_pressure_strided_tile(
                        tile_idx,
                        tiles_per_row,
                        out_rows,
                        prev_tile,
                        p1d,
                        config,
                        s_half_chunk,
                        temperature_chunk,
                        specific_humidity_chunk,
                        ks,
                        chunk_levels,
                        s_chunk_nlev,
                        is_first_chunk,
                        n_inner,
                        tile_w,
                        thermo,
                    );
                });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run_pressure_strided_tile<T: ZeroAllocFloat, C: ThermoConstSource>(
    tile_idx: usize,
    tiles_per_row: usize,
    out_rows: &mut [Option<&mut [T]>],
    prev_tile: &mut [f64],
    p1d: &Pressure1DGeom,
    config: VerticalVelocityConfig,
    s_half_chunk: &[f64],
    temperature_chunk: Option<&[T]>,
    specific_humidity_chunk: Option<&[T]>,
    ks: usize,
    chunk_levels: usize,
    s_chunk_nlev: usize,
    is_first_chunk: bool,
    n_inner: usize,
    tile_w: usize,
    thermo: C,
) {
    let o = tile_idx / tiles_per_row;
    let t = tile_idx % tiles_per_row;
    let col_start = t * tile_w;
    let tile_cols = prev_tile.len();
    if config.level_location == LevelLocation::Half {
        if is_first_chunk {
            out_rows[0].as_deref_mut().unwrap().fill(T::ZERO);
        }
        for lk in 0..chunk_levels {
            let k_glob = ks + lk;
            let pk = 0.5 * (p1d.p_lo[k_glob] + p1d.p_hi[k_glob]);
            let s_idx = if is_first_chunk { lk + 1 } else { lk };
            let s_off = (o * s_chunk_nlev + s_idx) * n_inner + col_start;
            let s_row = &s_half_chunk[s_off..s_off + tile_cols];
            let in_off = (o * chunk_levels + lk) * n_inner + col_start;
            let t_row = temperature_chunk.map(|t| &t[in_off..in_off + tile_cols]);
            let q_row = specific_humidity_chunk.map(|q| &q[in_off..in_off + tile_cols]);
            let out_row = out_rows[s_idx].as_deref_mut().unwrap();
            if config.output == VerticalVelocityOutput::Omega {
                for lj in 0..tile_cols {
                    let s_cur = s_row[lj];
                    out_row[lj] = T::from_f64(-s_cur);
                    prev_tile[lj] = s_cur;
                }
            } else {
                for lj in 0..tile_cols {
                    let s_cur = s_row[lj];
                    let val = omega_to_w(
                        -s_cur,
                        pk,
                        t_row.map_or(0.0, |t| t[lj].to_f64()),
                        q_row.map(|q| q[lj].to_f64()),
                        thermo,
                    );
                    out_row[lj] = T::from_f64(val);
                    prev_tile[lj] = s_cur;
                }
            }
        }
    } else {
        for (lk, out_opt) in out_rows.iter_mut().enumerate().take(chunk_levels) {
            let k_glob = ks + lk;
            let pk = 0.5 * (p1d.p_lo[k_glob] + p1d.p_hi[k_glob]);
            let s_idx = if is_first_chunk { lk + 1 } else { lk };
            let s_off = (o * s_chunk_nlev + s_idx) * n_inner + col_start;
            let s_row = &s_half_chunk[s_off..s_off + tile_cols];
            let in_off = (o * chunk_levels + lk) * n_inner + col_start;
            let t_row = temperature_chunk.map(|t| &t[in_off..in_off + tile_cols]);
            let q_row = specific_humidity_chunk.map(|q| &q[in_off..in_off + tile_cols]);
            let out_row = out_opt.as_deref_mut().unwrap();
            if config.output == VerticalVelocityOutput::Omega {
                for lj in 0..tile_cols {
                    let s_cur = s_row[lj];
                    out_row[lj] = T::from_f64(-0.5 * (prev_tile[lj] + s_cur));
                    prev_tile[lj] = s_cur;
                }
            } else {
                for lj in 0..tile_cols {
                    let s_cur = s_row[lj];
                    let om = -0.5 * (prev_tile[lj] + s_cur);
                    let val = omega_to_w(
                        om,
                        pk,
                        t_row.map_or(0.0, |t| t[lj].to_f64()),
                        q_row.map(|q| q[lj].to_f64()),
                        thermo,
                    );
                    out_row[lj] = T::from_f64(val);
                    prev_tile[lj] = s_cur;
                }
            }
        }
    }
}
