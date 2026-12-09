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

        // Build effective integrand chunk for StreamingColumnCumsumState
        let eff_div_chunk: Vec<f64> =
            if let (Some(ref hyb), Some(ug)) = (&self.hyb, u_grad_lnps_chunk) {
                let ps_s = self.ps.as_ref().unwrap();
                let mut buf = vec![0.0_f64; expected_in];
                if n_inner == 1 {
                    for j in 0..ncol {
                        let ps_j = ps_s[j];
                        for lk in 0..chunk_levels {
                            let k_glob = ks + lk;
                            let idx = j * chunk_levels + lk;
                            let dp_k = hyb.da[k_glob] + hyb.db[k_glob] * ps_j;
                            buf[idx] = div_chunk[idx].to_f64()
                                + (hyb.db[k_glob] / dp_k) * ps_j * ug[idx].to_f64();
                        }
                    }
                } else {
                    for o in 0..n_outer {
                        for lk in 0..chunk_levels {
                            let k_glob = ks + lk;
                            let da_k = hyb.da[k_glob];
                            let db_k = hyb.db[k_glob];
                            for lj in 0..n_inner {
                                let j = o * n_inner + lj;
                                let ps_j = ps_s[j];
                                let dp_k = da_k + db_k * ps_j;
                                let idx = (o * chunk_levels + lk) * n_inner + lj;
                                buf[idx] = div_chunk[idx].to_f64()
                                    + (db_k / dp_k) * ps_j * ug[idx].to_f64();
                            }
                        }
                    }
                }
                buf
            } else {
                div_chunk.iter().map(|v| v.to_f64()).collect()
            };

        // Advance StreamingColumnCumsumState (returns half-level S_chunk!)
        let s_half_chunk =
            self.cumsum
                .update_chunk(&eff_div_chunk, chunk_levels, Some(ks), Some(ke))?;
        let s_chunk_nlev = chunk_levels + usize::from(is_first_chunk);
        let out_chunk_nlev = chunk_levels
            + usize::from(self.config.level_location == LevelLocation::Half && is_first_chunk);
        let mut out = T::alloc_zeroed(ncol * out_chunk_nlev);

        let custom_thermo;
        let is_default = self.constants.is_default();
        if !is_default {
            custom_thermo = Some(self.constants.into_custom()?);
        } else {
            custom_thermo = None;
        }

        if let Some(ref hyb) = self.hyb {
            let ps_s = self.ps.as_ref().unwrap();
            if self.config.output == VerticalVelocityOutput::SigmaDot && self.dlnps_dt.is_none() {
                return Err(FullposError::InvalidArgument(
                    "StreamingVerticalVelocityState with output='sigma_dot' requires dlnps_dt for single-pass chunk emission".to_string(),
                ));
            }
            let emit_hybrid_col =
                |j: usize,
                 prev_s_val: &mut f64,
                 s_at: &dyn Fn(usize) -> f64,
                 div_at: &dyn Fn(usize) -> f64,
                 ug_at: &dyn Fn(usize) -> f64,
                 t_at: &dyn Fn(usize) -> f64,
                 q_at: &dyn Fn(usize) -> Option<f64>,
                 out_at: &mut dyn FnMut(usize, T)| {
                    let ps_j = ps_s[j];
                    if self.config.level_location == LevelLocation::Half {
                        if is_first_chunk {
                            out_at(0, T::ZERO);
                        }
                        for lk in 0..chunk_levels {
                            let k_glob = ks + lk;
                            let kh_glob = k_glob + 1;
                            let s_idx = if is_first_chunk { lk + 1 } else { lk };
                            let s_cur = s_at(s_idx);
                            let p_h = hyb.ak[kh_glob] + hyb.bk[kh_glob] * ps_j;
                            let val = match self.config.output {
                                VerticalVelocityOutput::Omega | VerticalVelocityOutput::W => {
                                    let ug_h = if u_grad_lnps_chunk.is_none() {
                                        0.0
                                    } else {
                                        ug_at(lk)
                                    };
                                    let om = hyb.bk[kh_glob] * ps_j * ug_h - s_cur;
                                    if self.config.output == VerticalVelocityOutput::Omega {
                                        om
                                    } else if is_default {
                                        omega_to_w(om, p_h, t_at(lk), q_at(lk), DefaultThermo)
                                    } else {
                                        omega_to_w(
                                            om,
                                            p_h,
                                            t_at(lk),
                                            q_at(lk),
                                            custom_thermo.unwrap(),
                                        )
                                    }
                                }
                                VerticalVelocityOutput::SigmaDot => {
                                    let dps_dt = ps_j * self.dlnps_dt.as_ref().unwrap()[j];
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
                            };
                            let out_k = if is_first_chunk { lk + 1 } else { lk };
                            out_at(out_k, T::from_f64(val));
                            *prev_s_val = s_cur;
                        }
                    } else {
                        for lk in 0..chunk_levels {
                            let k_glob = ks + lk;
                            let s_idx = if is_first_chunk { lk + 1 } else { lk };
                            let s_cur = s_at(s_idx);
                            let s_top = *prev_s_val;
                            let p_top = hyb.ak[k_glob] + hyb.bk[k_glob] * ps_j;
                            let p_bot = hyb.ak[k_glob + 1] + hyb.bk[k_glob + 1] * ps_j;
                            let dp_k = p_bot - p_top;
                            let rdp = 1.0 / dp_k;
                            let val = match self.config.output {
                                VerticalVelocityOutput::Omega | VerticalVelocityOutput::W => {
                                    let (lnpr, alph) = eval_gphpre_layer_fast(
                                        p_top,
                                        p_bot,
                                        k_glob == 0,
                                        self.has_zero_top,
                                        self.constants.effective_top_pressure(),
                                    );
                                    let p_full = 0.5 * (p_top + p_bot);
                                    let db_k = hyb.db[k_glob];
                                    let rtgr = rdp * (db_k + self.vc[k_glob] * lnpr * rdp);
                                    let vp = ps_j * ug_at(lk);
                                    let dk = div_at(lk);
                                    let om = (rtgr * vp
                                        - rdp * alph * db_k * vp
                                        - alph * dk
                                        - rdp * s_top * lnpr)
                                        * p_full;
                                    if self.config.output == VerticalVelocityOutput::Omega {
                                        om
                                    } else if is_default {
                                        omega_to_w(om, p_full, t_at(lk), q_at(lk), DefaultThermo)
                                    } else {
                                        omega_to_w(
                                            om,
                                            p_full,
                                            t_at(lk),
                                            q_at(lk),
                                            custom_thermo.unwrap(),
                                        )
                                    }
                                }
                                VerticalVelocityOutput::SigmaDot => {
                                    let dps_dt = ps_j * self.dlnps_dt.as_ref().unwrap()[j];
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
                            };
                            out_at(lk, T::from_f64(val));
                            *prev_s_val = s_cur;
                        }
                    }
                };

            if n_inner == 1 {
                for j in 0..ncol {
                    let s_col = &s_half_chunk[j * s_chunk_nlev..(j + 1) * s_chunk_nlev];
                    let div_at = |lk: usize| div_chunk[j * chunk_levels + lk].to_f64();
                    let ug_at = |lk: usize| {
                        u_grad_lnps_chunk.map_or(0.0, |u| u[j * chunk_levels + lk].to_f64())
                    };
                    let t_at = |lk: usize| {
                        temperature_chunk.map_or(0.0, |t| t[j * chunk_levels + lk].to_f64())
                    };
                    let q_at = |lk: usize| {
                        specific_humidity_chunk.map(|q| q[j * chunk_levels + lk].to_f64())
                    };
                    let dst = &mut out[j * out_chunk_nlev..(j + 1) * out_chunk_nlev];
                    emit_hybrid_col(
                        j,
                        &mut self.prev_s[j],
                        &|k| s_col[k],
                        &div_at,
                        &ug_at,
                        &t_at,
                        &q_at,
                        &mut |k, v| dst[k] = v,
                    );
                }
            } else {
                for o in 0..n_outer {
                    for lj in 0..n_inner {
                        let j = o * n_inner + lj;
                        let s_at = |k: usize| s_half_chunk[(o * s_chunk_nlev + k) * n_inner + lj];
                        let div_at =
                            |lk: usize| div_chunk[(o * chunk_levels + lk) * n_inner + lj].to_f64();
                        let ug_at = |lk: usize| {
                            u_grad_lnps_chunk
                                .map_or(0.0, |u| u[(o * chunk_levels + lk) * n_inner + lj].to_f64())
                        };
                        let t_at = |lk: usize| {
                            temperature_chunk
                                .map_or(0.0, |t| t[(o * chunk_levels + lk) * n_inner + lj].to_f64())
                        };
                        let q_at = |lk: usize| {
                            specific_humidity_chunk
                                .map(|q| q[(o * chunk_levels + lk) * n_inner + lj].to_f64())
                        };
                        emit_hybrid_col(
                            j,
                            &mut self.prev_s[j],
                            &s_at,
                            &div_at,
                            &ug_at,
                            &t_at,
                            &q_at,
                            &mut |k, v| out[(o * out_chunk_nlev + k) * n_inner + lj] = v,
                        );
                    }
                }
            }
        } else {
            let p1d = self.p1d.as_ref().unwrap();
            let emit_pres_col = |prev_s_val: &mut f64,
                                 s_at: &dyn Fn(usize) -> f64,
                                 t_at: &dyn Fn(usize) -> f64,
                                 q_at: &dyn Fn(usize) -> Option<f64>,
                                 out_at: &mut dyn FnMut(usize, T)| {
                if self.config.level_location == LevelLocation::Half {
                    if is_first_chunk {
                        out_at(0, T::ZERO);
                    }
                    for lk in 0..chunk_levels {
                        let k_glob = ks + lk;
                        let s_idx = if is_first_chunk { lk + 1 } else { lk };
                        let s_cur = s_at(s_idx);
                        let om = -s_cur;
                        let val = if self.config.output == VerticalVelocityOutput::Omega {
                            om
                        } else {
                            let pk = 0.5 * (p1d.p_lo[k_glob] + p1d.p_hi[k_glob]);
                            if is_default {
                                omega_to_w(om, pk, t_at(lk), q_at(lk), DefaultThermo)
                            } else {
                                omega_to_w(om, pk, t_at(lk), q_at(lk), custom_thermo.unwrap())
                            }
                        };
                        let out_k = if is_first_chunk { lk + 1 } else { lk };
                        out_at(out_k, T::from_f64(val));
                        *prev_s_val = s_cur;
                    }
                } else {
                    for lk in 0..chunk_levels {
                        let k_glob = ks + lk;
                        let s_idx = if is_first_chunk { lk + 1 } else { lk };
                        let s_cur = s_at(s_idx);
                        let om = -0.5 * (*prev_s_val + s_cur);
                        let val = if self.config.output == VerticalVelocityOutput::Omega {
                            om
                        } else {
                            let pk = 0.5 * (p1d.p_lo[k_glob] + p1d.p_hi[k_glob]);
                            if is_default {
                                omega_to_w(om, pk, t_at(lk), q_at(lk), DefaultThermo)
                            } else {
                                omega_to_w(om, pk, t_at(lk), q_at(lk), custom_thermo.unwrap())
                            }
                        };
                        out_at(lk, T::from_f64(val));
                        *prev_s_val = s_cur;
                    }
                }
            };

            if n_inner == 1 {
                for j in 0..ncol {
                    let s_col = &s_half_chunk[j * s_chunk_nlev..(j + 1) * s_chunk_nlev];
                    let t_at = |lk: usize| {
                        temperature_chunk.map_or(0.0, |t| t[j * chunk_levels + lk].to_f64())
                    };
                    let q_at = |lk: usize| {
                        specific_humidity_chunk.map(|q| q[j * chunk_levels + lk].to_f64())
                    };
                    let dst = &mut out[j * out_chunk_nlev..(j + 1) * out_chunk_nlev];
                    emit_pres_col(
                        &mut self.prev_s[j],
                        &|k| s_col[k],
                        &t_at,
                        &q_at,
                        &mut |k, v| {
                            dst[k] = v;
                        },
                    );
                }
            } else {
                for o in 0..n_outer {
                    for lj in 0..n_inner {
                        let j = o * n_inner + lj;
                        let s_at = |k: usize| s_half_chunk[(o * s_chunk_nlev + k) * n_inner + lj];
                        let t_at = |lk: usize| {
                            temperature_chunk
                                .map_or(0.0, |t| t[(o * chunk_levels + lk) * n_inner + lj].to_f64())
                        };
                        let q_at = |lk: usize| {
                            specific_humidity_chunk
                                .map(|q| q[(o * chunk_levels + lk) * n_inner + lj].to_f64())
                        };
                        emit_pres_col(&mut self.prev_s[j], &s_at, &t_at, &q_at, &mut |k, v| {
                            out[(o * out_chunk_nlev + k) * n_inner + lj] = v
                        });
                    }
                }
            }
        }

        let _ = should_parallelize;
        Ok(out)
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
