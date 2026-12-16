//! Pure-Rust continuity vertical velocity (`vertical_velocity`) and zero-3D
//! [`StreamingVerticalVelocityState`] built directly atop [`crate::column_cumsum`].
//!
//! Computes kinematic/continuity vertical motion (`omega`, `w`, `sigma_dot`) without
//! modifying or colliding with legacy OpenIFS `PPVVEL` [`crate::diagnostics::convert_vertical_velocity`]:
//! - Pure pressure coordinates: `omega(p) = -integral_0^p div dp` via top-down `column_cumsum`.
//! - Hybrid / sigma coordinates: hydrostatic continuity (`GPCTY` / Simmons & Burridge 1981)
//!   integrating `div + (db/dp) * ps * (u . grad ln ps)` top-down, with optional surface
//!   pressure tendency `dlnps_dt` and `#67` [`ThermodynamicConstants`].

use std::any::TypeId;

use fullpos_core::constants::RATM;
use fullpos_core::{FullposError, FullposFloat, Result};
use rayon::prelude::*;

use crate::column_cumsum::{
    column_cumsum_strided_core, ColumnCumsumConfig, CumsumDirection, HybridGeom, LevelLocation,
    Pressure1DGeom, StreamingColumnCumsumState, VerticalCoordErased,
};
use crate::column_integral::{BoundSpec, VerticalCoord, ZeroAllocFloat};
use crate::constants::{CustomThermo, ThermoConstSource, ThermodynamicConstants};
use crate::pp_chain::{should_parallelize, FloatOutBuf, FloatOutSlice};
use crate::stream_state::{
    ensure_not_consumed, eval_gphpre_layer_fast, fmax_fast, reset_vec_with,
    validate_coord_empty_full, validate_coord_empty_half, validate_coord_empty_hybrid, FloatSlice,
    StreamingAccumulator, StreamingMemoryEstimate,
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
/// `(n_outer, nlev, n_inner)` grids directly atop `column_cumsum`.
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
    let custom = constants.into_effective_custom()?;
    vertical_velocity_strided_core(
        FloatSlice::from_slice(div),
        TypeId::of::<T>() == TypeId::of::<f32>(),
        u_grad_lnps.map(FloatSlice::from_slice),
        dlnps_dt,
        temperature.map(FloatSlice::from_slice),
        specific_humidity.map(FloatSlice::from_slice),
        n_outer,
        nlev,
        n_inner,
        VerticalCoordErased::from_coord(coord),
        config,
        custom,
    )
    .map(FloatOutBuf::into_vec)
}

#[inline(always)]
fn out_set_f64(out: &mut FloatOutSlice<'_>, idx: usize, val: f64) {
    match out {
        FloatOutSlice::F32(s) => s[idx] = val as f32,
        FloatOutSlice::F64(s) => s[idx] = val,
    }
}

#[allow(clippy::too_many_arguments)]
fn vertical_velocity_strided_core(
    div: FloatSlice<'_>,
    is_f32_out: bool,
    u_grad_lnps: Option<FloatSlice<'_>>,
    dlnps_dt: Option<&[f64]>,
    temperature: Option<FloatSlice<'_>>,
    specific_humidity: Option<FloatSlice<'_>>,
    n_outer: usize,
    nlev: usize,
    n_inner: usize,
    coord: VerticalCoordErased<'_>,
    config: VerticalVelocityConfig,
    thermo: CustomThermo,
) -> Result<FloatOutBuf> {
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

    if ncol == 0 {
        match coord {
            VerticalCoordErased::Hybrid { ak, bk, ps } => {
                validate_coord_empty_hybrid(ak.len(), bk.len(), ps.len(), nlev)?;
            }
            VerticalCoordErased::HalfPressures { p_half, is_1d, ps } => {
                if config.output == VerticalVelocityOutput::SigmaDot {
                    return Err(FullposError::InvalidArgument(
                        "output='sigma_dot' requires hybrid/sigma coordinates".to_string(),
                    ));
                }
                validate_coord_empty_half(p_half.len(), is_1d, ps.map(<[f64]>::len), nlev)?;
            }
            VerticalCoordErased::FullPressures { p_full, is_1d, ps } => {
                if config.output == VerticalVelocityOutput::SigmaDot {
                    return Err(FullposError::InvalidArgument(
                        "output='sigma_dot' requires hybrid/sigma coordinates".to_string(),
                    ));
                }
                validate_coord_empty_full(p_full.len(), is_1d, ps.map(<[f64]>::len), nlev)?;
            }
        }
        return Ok(FloatOutBuf::zeros(0, is_f32_out));
    }

    let rg = thermo.g();

    match coord {
        VerticalCoordErased::Hybrid { ak, bk, ps } => {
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
                            let d = div.get_f64(idx);
                            let u_g = ug.get_f64(idx);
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
                                    div.get_f64(idx) + (db_k / dp_k) * ps_j * ug.get_f64(idx);
                            }
                        }
                    }
                }
                buf
            } else {
                (0..total).map(|idx| div.get_f64(idx)).collect()
            };

            // Use column_cumsum top-down at half levels (`divide_by_g = false`)
            let cum_cfg = ColumnCumsumConfig {
                direction: CumsumDirection::TopDown,
                level_location: LevelLocation::Half,
                divide_by_g: false,
                skipna: config.skipna,
            };
            let s_half = column_cumsum_strided_core(
                FloatSlice::from_slice(&eff_div),
                false,
                n_outer,
                nlev,
                n_inner,
                VerticalCoordErased::Hybrid { ak, bk, ps },
                BoundSpec::None,
                BoundSpec::None,
                cum_cfg,
                rg,
            )?
            .into_vec::<f64>();

            let mut out = FloatOutBuf::zeros(ncol * out_nlev, is_f32_out);
            let mut out_slice = out.as_mut_slice();
            let top_pressure = thermo.top_pressure();
            let has_zero_top = ps.iter().any(|&p| ak[0] + bk[0] * p <= top_pressure);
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
                            out_at: &mut dyn FnMut(usize, f64)| {
                let ps_j = ps[j];
                if config.level_location == LevelLocation::Half {
                    let dps_dt = if config.output == VerticalVelocityOutput::SigmaDot {
                        dlnps_dt.map_or(-s_col[nlev], |dt| ps_j * dt[j])
                    } else {
                        0.0
                    };
                    let has_ug = u_grad_lnps.is_some();
                    let has_t = temperature.is_some();
                    for kh in 0..=nlev {
                        let ug_h = if !has_ug || kh == 0 {
                            0.0
                        } else if kh == nlev {
                            ug_at(nlev - 1)
                        } else {
                            0.5 * (ug_at(kh - 1) + ug_at(kh))
                        };
                        let t_h = if !has_t {
                            0.0
                        } else if kh == 0 {
                            t_at(0)
                        } else if kh == nlev {
                            t_at(nlev - 1)
                        } else {
                            0.5 * (t_at(kh - 1) + t_at(kh))
                        };
                        let q_kh = q_at(kh.min(nlev - 1));
                        let val = eval_hybrid_half_val(
                            &hyb, config, kh, ps_j, s_col[kh], ug_h, dps_dt, t_h, q_kh, thermo,
                        );
                        out_at(kh, val);
                    }
                    return;
                }
                match config.output {
                    VerticalVelocityOutput::Omega | VerticalVelocityOutput::W => {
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
                            out_at(k, val);
                        }
                    }
                    VerticalVelocityOutput::SigmaDot => {
                        let s_bot = s_col[nlev];
                        let dps_dt = match dlnps_dt {
                            Some(dt) => ps_j * dt[j],
                            None => -s_bot,
                        };
                        let p0_ref = RATM;
                        for k in 0..nlev {
                            let evel_top = -bk[k] * dps_dt - s_col[k];
                            let evel_bot = -bk[k + 1] * dps_dt - s_col[k + 1];
                            let evel_mid = 0.5 * (evel_top + evel_bot);
                            let d_eta = (ak[k + 1] - ak[k]) / p0_ref + (bk[k + 1] - bk[k]);
                            let dp_deta = if d_eta.abs() > 1.0e-12 {
                                ((ak[k + 1] + bk[k + 1] * ps_j) - (ak[k] + bk[k] * ps_j)) / d_eta
                            } else {
                                ps_j
                            };
                            out_at(k, evel_mid / dp_deta);
                        }
                    }
                }
            };

            if n_inner == 1 {
                for j in 0..ncol {
                    let s_col = &s_half[j * (nlev + 1)..(j + 1) * (nlev + 1)];
                    let div_at = |k: usize| div.get_f64(j * nlev + k);
                    let ug_at = |k: usize| u_grad_lnps.map_or(0.0, |u| u.get_f64(j * nlev + k));
                    let t_at = |k: usize| temperature.map_or(0.0, |t| t.get_f64(j * nlev + k));
                    let q_at = |k: usize| specific_humidity.map(|q| q.get_f64(j * nlev + k));
                    let out_base = j * out_nlev;
                    eval_col(j, s_col, &div_at, &ug_at, &t_at, &q_at, &mut |k, v| {
                        out_set_f64(&mut out_slice, out_base + k, v);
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
                        let div_at = |k: usize| div.get_f64((o * nlev + k) * n_inner + lj);
                        let ug_at = |k: usize| {
                            u_grad_lnps.map_or(0.0, |u| u.get_f64((o * nlev + k) * n_inner + lj))
                        };
                        let t_at = |k: usize| {
                            temperature.map_or(0.0, |t| t.get_f64((o * nlev + k) * n_inner + lj))
                        };
                        let q_at = |k: usize| {
                            specific_humidity.map(|q| q.get_f64((o * nlev + k) * n_inner + lj))
                        };
                        eval_col(j, &s_col, &div_at, &ug_at, &t_at, &q_at, &mut |k, v| {
                            out_set_f64(&mut out_slice, (o * out_nlev + k) * n_inner + lj, v);
                        });
                    }
                }
            }
            Ok(out)
        }

        VerticalCoordErased::HalfPressures { p_half, is_1d, ps }
        | VerticalCoordErased::FullPressures {
            p_full: p_half,
            is_1d,
            ps,
        } => {
            if config.output == VerticalVelocityOutput::SigmaDot {
                return Err(FullposError::InvalidArgument(
                    "output='sigma_dot' requires hybrid/sigma coordinates".to_string(),
                ));
            }
            let is_full = matches!(coord, VerticalCoordErased::FullPressures { .. });
            let cum_cfg = ColumnCumsumConfig {
                direction: CumsumDirection::TopDown,
                level_location: LevelLocation::Half,
                divide_by_g: false,
                skipna: config.skipna,
            };
            let s_buf = column_cumsum_strided_core(
                div,
                is_f32_out,
                n_outer,
                nlev,
                n_inner,
                if is_full {
                    VerticalCoordErased::FullPressures {
                        p_full: p_half,
                        is_1d,
                        ps,
                    }
                } else {
                    VerticalCoordErased::HalfPressures { p_half, is_1d, ps }
                },
                BoundSpec::None,
                BoundSpec::None,
                cum_cfg,
                rg,
            )?;

            let mut out = FloatOutBuf::zeros(ncol * out_nlev, is_f32_out);
            if config.level_location == LevelLocation::Half
                && config.output == VerticalVelocityOutput::Omega
            {
                match (out.as_mut_slice(), &s_buf) {
                    (FloatOutSlice::F32(dst), FloatOutBuf::F32(src)) => {
                        for (d, &s) in dst.iter_mut().zip(src.iter()) {
                            *d = -f64::from(s) as f32;
                        }
                    }
                    (FloatOutSlice::F64(dst), FloatOutBuf::F64(src)) => {
                        for (d, &s) in dst.iter_mut().zip(src.iter()) {
                            *d = -s;
                        }
                    }
                    _ => unreachable!("mismatched FloatOutBuf variants"),
                }
                return Ok(out);
            }

            let s_half = match &s_buf {
                FloatOutBuf::F32(v) => FloatSlice::F32(v),
                FloatOutBuf::F64(v) => FloatSlice::F64(v),
            };
            let mut out_slice = out.as_mut_slice();

            // Compute pressure centers for full-level omega or W conversion
            let p1d_opt = if is_1d {
                Some(Pressure1DGeom::from_1d(
                    p_half,
                    is_full,
                    nlev,
                    BoundSpec::None,
                    BoundSpec::None,
                    ps.is_some(),
                )?)
            } else {
                None
            };

            let get_p_full = |col_j: usize, k: usize| -> f64 {
                if let Some(ref p1d) = p1d_opt {
                    0.5 * (p1d.p_lo[k] + p1d.p_hi[k])
                } else if is_full {
                    if n_inner == 1 {
                        p_half.get_f64(col_j * nlev + k)
                    } else {
                        let o = col_j / n_inner;
                        let lj = col_j % n_inner;
                        p_half.get_f64((o * nlev + k) * n_inner + lj)
                    }
                } else if n_inner == 1 {
                    0.5 * (p_half.get_f64(col_j * (nlev + 1) + k)
                        + p_half.get_f64(col_j * (nlev + 1) + k + 1))
                } else {
                    let o = col_j / n_inner;
                    let lj = col_j % n_inner;
                    0.5 * (p_half.get_f64((o * (nlev + 1) + k) * n_inner + lj)
                        + p_half.get_f64((o * (nlev + 1) + k + 1) * n_inner + lj))
                }
            };

            let get_p_half = |col_j: usize, kh: usize| -> f64 {
                if let Some(ref p1d) = p1d_opt {
                    pressure_1d_half_p(p1d, kh)
                } else if is_full {
                    let read_pf = |k: usize| -> f64 {
                        if n_inner == 1 {
                            p_half.get_f64(col_j * nlev + k)
                        } else {
                            let o = col_j / n_inner;
                            let lj = col_j % n_inner;
                            p_half.get_f64((o * nlev + k) * n_inner + lj)
                        }
                    };
                    if kh == 0 {
                        let p0 = read_pf(0);
                        let p1 = read_pf(1);
                        fmax_fast(0.0, p0 - 0.5 * (p1 - p0))
                    } else if kh == nlev {
                        let p_prev = read_pf(nlev - 2);
                        let p_last = read_pf(nlev - 1);
                        fmax_fast(0.0, p_last + 0.5 * (p_last - p_prev))
                    } else {
                        0.5 * (read_pf(kh - 1) + read_pf(kh))
                    }
                } else if n_inner == 1 {
                    p_half.get_f64(col_j * (nlev + 1) + kh)
                } else {
                    let o = col_j / n_inner;
                    let lj = col_j % n_inner;
                    p_half.get_f64((o * (nlev + 1) + kh) * n_inner + lj)
                }
            };

            if n_inner == 1 {
                for j in 0..ncol {
                    let s_base = j * (nlev + 1);
                    let out_base = j * out_nlev;
                    if config.level_location == LevelLocation::Half {
                        let t_arr = temperature.unwrap();
                        for kh in 0..=nlev {
                            let om = -s_half.get_f64(s_base + kh);
                            let p_h = get_p_half(j, kh);
                            let tk = if kh == 0 {
                                t_arr.get_f64(j * nlev)
                            } else if kh == nlev {
                                t_arr.get_f64(j * nlev + nlev - 1)
                            } else {
                                0.5 * (t_arr.get_f64(j * nlev + kh - 1)
                                    + t_arr.get_f64(j * nlev + kh))
                            };
                            let qk =
                                specific_humidity.map(|q| q.get_f64(j * nlev + kh.min(nlev - 1)));
                            out_set_f64(
                                &mut out_slice,
                                out_base + kh,
                                omega_to_w(om, p_h, tk, qk, thermo),
                            );
                        }
                    } else {
                        for k in 0..nlev {
                            let om = -0.5
                                * (s_half.get_f64(s_base + k) + s_half.get_f64(s_base + k + 1));
                            let val = if config.output == VerticalVelocityOutput::Omega {
                                om
                            } else {
                                let pk = get_p_full(j, k);
                                let tk = temperature.unwrap().get_f64(j * nlev + k);
                                let qk = specific_humidity.map(|q| q.get_f64(j * nlev + k));
                                omega_to_w(om, pk, tk, qk, thermo)
                            };
                            out_set_f64(&mut out_slice, out_base + k, val);
                        }
                    }
                }
            } else {
                for o in 0..n_outer {
                    for lj in 0..n_inner {
                        let j = o * n_inner + lj;
                        if config.level_location == LevelLocation::Half {
                            let t_arr = temperature.unwrap();
                            for kh in 0..=nlev {
                                let om = -s_half.get_f64((o * (nlev + 1) + kh) * n_inner + lj);
                                let p_h = get_p_half(j, kh);
                                let tk = if kh == 0 {
                                    t_arr.get_f64(o * nlev * n_inner + lj)
                                } else if kh == nlev {
                                    t_arr.get_f64((o * nlev + nlev - 1) * n_inner + lj)
                                } else {
                                    0.5 * (t_arr.get_f64((o * nlev + kh - 1) * n_inner + lj)
                                        + t_arr.get_f64((o * nlev + kh) * n_inner + lj))
                                };
                                let qk = specific_humidity.map(|q| {
                                    q.get_f64((o * nlev + kh.min(nlev - 1)) * n_inner + lj)
                                });
                                out_set_f64(
                                    &mut out_slice,
                                    (o * out_nlev + kh) * n_inner + lj,
                                    omega_to_w(om, p_h, tk, qk, thermo),
                                );
                            }
                        } else {
                            for k in 0..nlev {
                                let s0 = s_half.get_f64((o * (nlev + 1) + k) * n_inner + lj);
                                let s1 = s_half.get_f64((o * (nlev + 1) + k + 1) * n_inner + lj);
                                let om = -0.5 * (s0 + s1);
                                let val = if config.output == VerticalVelocityOutput::Omega {
                                    om
                                } else {
                                    let pk = get_p_full(j, k);
                                    let tk =
                                        temperature.unwrap().get_f64((o * nlev + k) * n_inner + lj);
                                    let qk = specific_humidity
                                        .map(|q| q.get_f64((o * nlev + k) * n_inner + lj));
                                    omega_to_w(om, pk, tk, qk, thermo)
                                };
                                out_set_f64(&mut out_slice, (o * out_nlev + k) * n_inner + lj, val);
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
    prev_ug: Vec<f64>,
    prev_t: Vec<f64>,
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
        let has_zero_top = ps
            .iter()
            .any(|&p| ak[0] + bk[0] * p <= constants.effective_top_pressure());
        let mut vc = Vec::with_capacity(nlev);
        for k in 0..nlev {
            vc.push(ak[k + 1] * bk[k] - ak[k] * bk[k + 1]);
        }
        let need_half = config.level_location == LevelLocation::Half;
        let prev_ug = if need_half {
            vec![0.0_f64; ncol]
        } else {
            Vec::new()
        };
        let prev_t = if need_half && config.output == VerticalVelocityOutput::W {
            vec![0.0_f64; ncol]
        } else {
            Vec::new()
        };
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
            prev_ug,
            prev_t,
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
        let prev_t = if config.level_location == LevelLocation::Half
            && config.output == VerticalVelocityOutput::W
        {
            vec![0.0_f64; ncol]
        } else {
            Vec::new()
        };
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
            prev_ug: Vec::new(),
            prev_t,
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

    /// Number of vertical levels emitted by the next chunk of `chunk_levels`.
    pub fn next_chunk_output_levels(&self, chunk_levels: usize) -> usize {
        if self.config.level_location == LevelLocation::Half
            && self.cumsum.steps_done() + chunk_levels == self.cumsum.nlev()
        {
            chunk_levels + 1
        } else {
            chunk_levels
        }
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
        let extra_state = (self.prev_s.len()
            + self.prev_ug.len()
            + self.prev_t.len()
            + self.dlnps_dt.as_ref().map_or(0, |v| v.len()))
            * std::mem::size_of::<f64>();
        let state_bytes = est.state_bytes.saturating_add(extra_state as u64);
        let threads = fullpos_core::active_rayon_threads().max(1) as u64;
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

    /// Clear accumulated column-cumsum state and seam buffers for reuse.
    pub fn reset(&mut self) {
        let ncol = self.cumsum.ncol();
        self.cumsum.reset();
        reset_vec_with(&mut self.prev_s, ncol, 0.0);
        if !self.prev_ug.is_empty() {
            reset_vec_with(&mut self.prev_ug, ncol, 0.0);
        }
        if !self.prev_t.is_empty() {
            reset_vec_with(&mut self.prev_t, ncol, 0.0);
        }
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

        let div_in = to_vvel_in_slice(div_chunk);
        let ug_in = u_grad_lnps_chunk.map(to_vvel_in_slice);
        let t_in = temperature_chunk.map(to_vvel_in_slice);
        let q_in = specific_humidity_chunk.map(to_vvel_in_slice);

        let out_buf = self.update_chunk_inner(
            div_in,
            ug_in,
            t_in,
            q_in,
            ks,
            ke,
            chunk_levels,
            is_first_chunk,
            ncol,
            n_outer,
            n_inner,
            tile_w,
            std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>(),
        )?;

        Ok(vvel_out_buf_into_vec(out_buf))
    }

    #[allow(clippy::too_many_arguments)]
    fn update_chunk_inner(
        &mut self,
        div_in: VvelInSlice<'_>,
        ug_in: Option<VvelInSlice<'_>>,
        t_in: Option<VvelInSlice<'_>>,
        q_in: Option<VvelInSlice<'_>>,
        ks: usize,
        ke: usize,
        chunk_levels: usize,
        is_first_chunk: bool,
        ncol: usize,
        n_outer: usize,
        n_inner: usize,
        tile_w: usize,
        out_is_f32: bool,
    ) -> Result<VvelOutBuf> {
        if self.hyb.is_some()
            && self.config.output == VerticalVelocityOutput::SigmaDot
            && self.dlnps_dt.is_none()
        {
            return Err(FullposError::InvalidArgument(
                "StreamingVerticalVelocityState with output='sigma_dot' requires dlnps_dt for single-pass chunk emission".to_string(),
            ));
        }

        // Build effective integrand chunk for StreamingColumnCumsumState
        let eff_div_chunk =
            self.build_eff_div_chunk(div_in, ug_in, ks, chunk_levels, n_outer, n_inner, tile_w);

        // Advance StreamingColumnCumsumState (returns half-level S_chunk!)
        let s_half_chunk =
            self.cumsum
                .update_chunk(&eff_div_chunk, chunk_levels, Some(ks), Some(ke))?;
        let is_last_chunk = ke == self.cumsum.nlev();
        let s_chunk_nlev = chunk_levels + usize::from(is_first_chunk);
        let out_chunk_nlev = chunk_levels
            + usize::from(self.config.level_location == LevelLocation::Half && is_last_chunk);
        let mut out = if out_is_f32 {
            VvelOutBuf::F32(vec![0.0_f32; ncol * out_chunk_nlev])
        } else {
            VvelOutBuf::F64(vec![0.0_f64; ncol * out_chunk_nlev])
        };

        if ncol == 0 {
            return Ok(out);
        }

        let thermo = self.constants.into_effective_custom()?;

        if let Some(ref hyb) = self.hyb {
            let ps_s = self.ps.as_ref().unwrap();
            let dlnps_dt = self.dlnps_dt.as_deref();
            emit_hybrid_chunk_impl(
                hyb,
                ps_s,
                dlnps_dt,
                &self.vc,
                self.has_zero_top,
                self.config,
                &mut self.prev_s,
                &mut self.prev_ug,
                &mut self.prev_t,
                &s_half_chunk,
                div_in,
                ug_in,
                t_in,
                q_in,
                &mut out,
                ks,
                chunk_levels,
                s_chunk_nlev,
                out_chunk_nlev,
                is_first_chunk,
                is_last_chunk,
                n_outer,
                n_inner,
                tile_w,
                thermo,
            );
        } else {
            let p1d = self.p1d.as_ref().unwrap();
            emit_pressure_chunk_impl(
                p1d,
                self.config,
                &mut self.prev_s,
                &mut self.prev_t,
                &s_half_chunk,
                t_in,
                q_in,
                &mut out,
                ks,
                chunk_levels,
                s_chunk_nlev,
                out_chunk_nlev,
                is_first_chunk,
                is_last_chunk,
                n_outer,
                n_inner,
                tile_w,
                thermo,
            );
        }

        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn build_eff_div_chunk(
        &self,
        div_in: VvelInSlice<'_>,
        ug_in: Option<VvelInSlice<'_>>,
        ks: usize,
        chunk_levels: usize,
        n_outer: usize,
        n_inner: usize,
        tile_w: usize,
    ) -> Vec<f64> {
        let expected_in = div_in.len();
        if expected_in == 0 {
            return Vec::new();
        }
        let par = should_parallelize(expected_in);
        let mut buf = vec![0.0_f64; expected_in];
        if let (Some(ref hyb), Some(ug)) = (&self.hyb, ug_in) {
            let ps_s = self.ps.as_ref().unwrap();
            if n_inner == 1 {
                let tile_elems = tile_w * chunk_levels;
                if par {
                    buf.par_chunks_mut(tile_elems)
                        .zip(ps_s.par_chunks(tile_w))
                        .enumerate()
                        .for_each(|(t_idx, (dst_tile, ps_tile))| {
                            run_flat_eff_tile(
                                hyb,
                                ks,
                                chunk_levels,
                                t_idx * tile_w,
                                dst_tile,
                                div_in,
                                ug,
                                ps_tile,
                            );
                        });
                } else {
                    buf.chunks_mut(tile_elems)
                        .zip(ps_s.chunks(tile_w))
                        .enumerate()
                        .for_each(|(t_idx, (dst_tile, ps_tile))| {
                            run_flat_eff_tile(
                                hyb,
                                ks,
                                chunk_levels,
                                t_idx * tile_w,
                                dst_tile,
                                div_in,
                                ug,
                                ps_tile,
                            );
                        });
                }
            } else {
                let (mut flat_tiles, tiles_per_row) =
                    collect_strided_f64_tiles_mut(&mut buf, n_outer, chunk_levels, n_inner, tile_w);
                if par {
                    flat_tiles
                        .par_chunks_exact_mut(chunk_levels)
                        .enumerate()
                        .for_each(|(tile_idx, rows)| {
                            run_strided_eff_tile(
                                tile_idx,
                                tiles_per_row,
                                rows,
                                hyb,
                                ps_s,
                                div_in,
                                ug,
                                ks,
                                chunk_levels,
                                n_inner,
                                tile_w,
                            );
                        });
                } else {
                    flat_tiles
                        .chunks_exact_mut(chunk_levels)
                        .enumerate()
                        .for_each(|(tile_idx, rows)| {
                            run_strided_eff_tile(
                                tile_idx,
                                tiles_per_row,
                                rows,
                                hyb,
                                ps_s,
                                div_in,
                                ug,
                                ks,
                                chunk_levels,
                                n_inner,
                                tile_w,
                            );
                        });
                }
            }
        } else {
            match div_in {
                VvelInSlice::F64(s) => {
                    if par {
                        buf.par_chunks_mut(tile_w)
                            .zip(s.par_chunks(tile_w))
                            .for_each(|(dst, src)| dst.copy_from_slice(src));
                    } else {
                        buf.copy_from_slice(s);
                    }
                }
                VvelInSlice::F32(s) => {
                    if par {
                        buf.par_chunks_mut(tile_w)
                            .zip(s.par_chunks(tile_w))
                            .for_each(|(dst, src)| widen_f32_tile(dst, src));
                    } else {
                        buf.chunks_mut(tile_w)
                            .zip(s.chunks(tile_w))
                            .for_each(|(dst, src)| widen_f32_tile(dst, src));
                    }
                }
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
            drop(std::mem::take(&mut self.prev_ug));
            drop(std::mem::take(&mut self.prev_t));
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

#[derive(Clone, Copy)]
enum VvelInSlice<'a> {
    F32(&'a [f32]),
    F64(&'a [f64]),
}

impl<'a> VvelInSlice<'a> {
    #[inline]
    fn len(self) -> usize {
        match self {
            Self::F32(s) => s.len(),
            Self::F64(s) => s.len(),
        }
    }
}

fn to_vvel_in_slice<T: ZeroAllocFloat>(slice: &[T]) -> VvelInSlice<'_> {
    if let Some(s) = T::as_f64_slice(slice) {
        return VvelInSlice::F64(s);
    }
    if std::any::TypeId::of::<T>() == std::any::TypeId::of::<f32>() {
        // SAFETY: `TypeId::of::<T>() == TypeId::of::<f32>()` guarantees `T` is `f32`,
        // and the returned slice preserves the input borrow lifetime and length.
        let s = unsafe { std::slice::from_raw_parts(slice.as_ptr().cast::<f32>(), slice.len()) };
        VvelInSlice::F32(s)
    } else {
        unreachable!("ZeroAllocFloat is only implemented for f32 and f64")
    }
}

enum VvelOutBuf {
    F32(Vec<f32>),
    F64(Vec<f64>),
}

enum VvelOutSlice<'a> {
    F32(&'a mut [f32]),
    F64(&'a mut [f64]),
}

fn vvel_out_buf_into_vec<T: ZeroAllocFloat>(out_buf: VvelOutBuf) -> Vec<T> {
    let mut out = Vec::<T>::new();
    let out_any: &mut dyn std::any::Any = &mut out;
    match out_buf {
        VvelOutBuf::F32(v) => {
            *out_any.downcast_mut::<Vec<f32>>().unwrap() = v;
        }
        VvelOutBuf::F64(v) => {
            *out_any.downcast_mut::<Vec<f64>>().unwrap() = v;
        }
    }
    out
}

struct RowBuf {
    stack: [f64; 256],
    heap: Vec<f64>,
}

impl RowBuf {
    #[inline]
    fn new() -> Self {
        Self {
            stack: [0.0; 256],
            heap: Vec::new(),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self, len: usize) -> &mut [f64] {
        if len <= self.stack.len() {
            &mut self.stack[..len]
        } else {
            if self.heap.len() < len {
                self.heap.resize(len, 0.0);
            }
            &mut self.heap[..len]
        }
    }
}

#[inline]
fn as_f64_row<'a>(
    src: VvelInSlice<'a>,
    start: usize,
    len: usize,
    scratch: &'a mut RowBuf,
) -> &'a [f64] {
    match src {
        VvelInSlice::F64(s) => &s[start..start + len],
        VvelInSlice::F32(s) => {
            let dst = scratch.as_mut_slice(len);
            for (d, &x) in dst.iter_mut().zip(&s[start..start + len]) {
                *d = f64::from(x);
            }
            dst
        }
    }
}

#[inline]
fn write_f64_row(dst: &mut VvelOutSlice<'_>, start: usize, src: &[f64]) {
    let end = start + src.len();
    match dst {
        VvelOutSlice::F64(d) => d[start..end].copy_from_slice(src),
        VvelOutSlice::F32(d) => {
            for (o, &v) in d[start..end].iter_mut().zip(src.iter()) {
                *o = v as f32;
            }
        }
    }
}

fn collect_strided_f64_tiles_mut(
    buf: &mut [f64],
    n_outer: usize,
    nlev_c: usize,
    n_inner: usize,
    tile_w: usize,
) -> (Vec<Option<&mut [f64]>>, usize) {
    let tiles_per_row = n_inner.div_ceil(tile_w);
    let mut flat: Vec<Option<&mut [f64]>> = Vec::with_capacity(n_outer * tiles_per_row * nlev_c);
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

fn collect_flat_out_tiles_mut(out: &mut VvelOutBuf, tile_elems: usize) -> Vec<VvelOutSlice<'_>> {
    match out {
        VvelOutBuf::F32(buf) => buf.chunks_mut(tile_elems).map(VvelOutSlice::F32).collect(),
        VvelOutBuf::F64(buf) => buf.chunks_mut(tile_elems).map(VvelOutSlice::F64).collect(),
    }
}

fn collect_strided_out_tiles_mut(
    out: &mut VvelOutBuf,
    n_outer: usize,
    nlev_c: usize,
    n_inner: usize,
    tile_w: usize,
) -> (Vec<Option<VvelOutSlice<'_>>>, usize) {
    let tiles_per_row = n_inner.div_ceil(tile_w);
    let total = n_outer * tiles_per_row * nlev_c;
    let mut flat: Vec<Option<VvelOutSlice<'_>>> = Vec::with_capacity(total);
    flat.resize_with(total, || None);
    match out {
        VvelOutBuf::F32(buf) => {
            for (o, plane) in buf.chunks_exact_mut(nlev_c * n_inner).enumerate() {
                for (lk, row) in plane.chunks_exact_mut(n_inner).enumerate() {
                    for (t_idx, chunk) in row.chunks_mut(tile_w).enumerate() {
                        flat[(o * tiles_per_row + t_idx) * nlev_c + lk] =
                            Some(VvelOutSlice::F32(chunk));
                    }
                }
            }
        }
        VvelOutBuf::F64(buf) => {
            for (o, plane) in buf.chunks_exact_mut(nlev_c * n_inner).enumerate() {
                for (lk, row) in plane.chunks_exact_mut(n_inner).enumerate() {
                    for (t_idx, chunk) in row.chunks_mut(tile_w).enumerate() {
                        flat[(o * tiles_per_row + t_idx) * nlev_c + lk] =
                            Some(VvelOutSlice::F64(chunk));
                    }
                }
            }
        }
    }
    (flat, tiles_per_row)
}

#[inline(never)]
fn widen_f32_tile(dst: &mut [f64], src: &[f32]) {
    for (d, &v) in dst.iter_mut().zip(src.iter()) {
        *d = f64::from(v);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn run_flat_eff_tile(
    hyb: &HybridGeom,
    ks: usize,
    chunk_levels: usize,
    col_start: usize,
    dst_tile: &mut [f64],
    div_in: VvelInSlice<'_>,
    ug_in: VvelInSlice<'_>,
    ps_tile: &[f64],
) {
    let mut s_div = RowBuf::new();
    let mut s_ug = RowBuf::new();
    for (lj, dst_col) in dst_tile.chunks_exact_mut(chunk_levels).enumerate() {
        let ps_j = ps_tile[lj];
        let in_base = (col_start + lj) * chunk_levels;
        let div_col = as_f64_row(div_in, in_base, chunk_levels, &mut s_div);
        let ug_col = as_f64_row(ug_in, in_base, chunk_levels, &mut s_ug);
        for lk in 0..chunk_levels {
            let k_glob = ks + lk;
            let dp_k = hyb.da[k_glob] + hyb.db[k_glob] * ps_j;
            dst_col[lk] = div_col[lk] + (hyb.db[k_glob] / dp_k) * ps_j * ug_col[lk];
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn run_strided_eff_tile(
    tile_idx: usize,
    tiles_per_row: usize,
    rows: &mut [Option<&mut [f64]>],
    hyb: &HybridGeom,
    ps_s: &[f64],
    div_in: VvelInSlice<'_>,
    ug_in: VvelInSlice<'_>,
    ks: usize,
    chunk_levels: usize,
    n_inner: usize,
    tile_w: usize,
) {
    let o = tile_idx / tiles_per_row;
    let t = tile_idx % tiles_per_row;
    let col_start = t * tile_w;
    let tile_cols = (n_inner - col_start).min(tile_w);
    let ps_tile = &ps_s[o * n_inner + col_start..o * n_inner + col_start + tile_cols];
    let mut s_div = RowBuf::new();
    let mut s_ug = RowBuf::new();
    for (lk, dst_opt) in rows.iter_mut().enumerate() {
        let dst_row = dst_opt.as_deref_mut().unwrap();
        let k_glob = ks + lk;
        let da_k = hyb.da[k_glob];
        let db_k = hyb.db[k_glob];
        let row_off = (o * chunk_levels + lk) * n_inner + col_start;
        let div_row = as_f64_row(div_in, row_off, tile_cols, &mut s_div);
        let ug_row = as_f64_row(ug_in, row_off, tile_cols, &mut s_ug);
        for lj in 0..tile_cols {
            let ps_j = ps_tile[lj];
            let dp_k = da_k + db_k * ps_j;
            dst_row[lj] = div_row[lj] + (db_k / dp_k) * ps_j * ug_row[lj];
        }
    }
}

struct SeamTile<'a> {
    s: &'a mut [f64],
    ug: Option<&'a mut [f64]>,
    t: Option<&'a mut [f64]>,
}

fn collect_opt_seam_chunks<'a>(
    buf: &'a mut [f64],
    n_outer: usize,
    n_inner: usize,
    tile_w: usize,
    cap: usize,
) -> Vec<Option<&'a mut [f64]>> {
    if buf.is_empty() {
        let mut out = Vec::with_capacity(cap);
        out.resize_with(cap, || None);
        return out;
    }
    let mut out = Vec::with_capacity(cap);
    if n_inner == 1 {
        for ch in buf.chunks_mut(tile_w) {
            out.push(Some(ch));
        }
    } else {
        let _ = n_outer;
        for plane in buf.chunks_exact_mut(n_inner) {
            for ch in plane.chunks_mut(tile_w) {
                out.push(Some(ch));
            }
        }
    }
    out
}

fn collect_seam_tiles_mut<'a>(
    prev_s: &'a mut [f64],
    prev_ug: &'a mut [f64],
    prev_t: &'a mut [f64],
    n_outer: usize,
    n_inner: usize,
    tile_w: usize,
) -> Vec<SeamTile<'a>> {
    let tiles_per_row = if n_inner == 1 {
        prev_s.len().div_ceil(tile_w)
    } else {
        n_outer * n_inner.div_ceil(tile_w)
    };
    let s_tiles = collect_opt_seam_chunks(prev_s, n_outer, n_inner, tile_w, tiles_per_row);
    let ug_tiles = collect_opt_seam_chunks(prev_ug, n_outer, n_inner, tile_w, tiles_per_row);
    let t_tiles = collect_opt_seam_chunks(prev_t, n_outer, n_inner, tile_w, tiles_per_row);
    s_tiles
        .into_iter()
        .zip(ug_tiles)
        .zip(t_tiles)
        .map(|((s, ug), t)| SeamTile {
            s: s.unwrap(),
            ug,
            t,
        })
        .collect()
}

#[inline(always)]
fn pressure_1d_half_p(p1d: &Pressure1DGeom, kh: usize) -> f64 {
    let nlev = p1d.p_lo.len();
    if !p1d.reversed {
        if kh < nlev {
            p1d.p_lo[kh]
        } else {
            p1d.p_hi[nlev - 1]
        }
    } else if kh == 0 {
        p1d.p_hi[0]
    } else {
        p1d.p_lo[kh - 1]
    }
}

#[inline(always)]
fn eval_hybrid_half_dp_deta(ak: &[f64], bk: &[f64], nlev: usize, kh: usize, ps_j: f64) -> f64 {
    let (k_lo, k_hi) = if kh == 0 {
        (0, 1)
    } else if kh == nlev {
        (nlev - 1, nlev)
    } else {
        (kh - 1, kh + 1)
    };
    let d_eta = (ak[k_hi] - ak[k_lo]) / RATM + (bk[k_hi] - bk[k_lo]);
    if d_eta.abs() > 1.0e-12 {
        ((ak[k_hi] + bk[k_hi] * ps_j) - (ak[k_lo] + bk[k_lo] * ps_j)) / d_eta
    } else {
        ps_j
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn eval_hybrid_half_val<C: ThermoConstSource>(
    hyb: &HybridGeom,
    config: VerticalVelocityConfig,
    kh_glob: usize,
    ps_j: f64,
    s_kh: f64,
    ug_h: f64,
    dps_dt: f64,
    t_h: f64,
    q_kh: Option<f64>,
    thermo: C,
) -> f64 {
    match config.output {
        VerticalVelocityOutput::Omega | VerticalVelocityOutput::W => {
            let p_h = hyb.ak[kh_glob] + hyb.bk[kh_glob] * ps_j;
            let om = hyb.bk[kh_glob] * ps_j * ug_h - s_kh;
            if config.output == VerticalVelocityOutput::Omega {
                om
            } else {
                omega_to_w(om, p_h, t_h, q_kh, thermo)
            }
        }
        VerticalVelocityOutput::SigmaDot => {
            let evel_p = -hyb.bk[kh_glob] * dps_dt - s_kh;
            let dp_deta = eval_hybrid_half_dp_deta(&hyb.ak, &hyb.bk, hyb.da.len(), kh_glob, ps_j);
            evel_p / dp_deta
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn eval_hybrid_full_val(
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
    thermo: CustomThermo,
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
#[inline(never)]
fn emit_hybrid_chunk_impl(
    hyb: &HybridGeom,
    ps_s: &[f64],
    dlnps_dt: Option<&[f64]>,
    vc: &[f64],
    has_zero_top: bool,
    config: VerticalVelocityConfig,
    prev_s: &mut [f64],
    prev_ug: &mut [f64],
    prev_t: &mut [f64],
    s_half_chunk: &[f64],
    div_in: VvelInSlice<'_>,
    ug_in: Option<VvelInSlice<'_>>,
    t_in: Option<VvelInSlice<'_>>,
    q_in: Option<VvelInSlice<'_>>,
    out: &mut VvelOutBuf,
    ks: usize,
    chunk_levels: usize,
    s_chunk_nlev: usize,
    out_chunk_nlev: usize,
    is_first_chunk: bool,
    is_last_chunk: bool,
    n_outer: usize,
    n_inner: usize,
    tile_w: usize,
    thermo: CustomThermo,
) {
    let ncol = n_outer * n_inner;
    let par = should_parallelize(ncol * chunk_levels);
    let seam_tiles = collect_seam_tiles_mut(prev_s, prev_ug, prev_t, n_outer, n_inner, tile_w);
    if n_inner == 1 {
        let out_tiles = collect_flat_out_tiles_mut(out, tile_w * out_chunk_nlev);
        if par {
            seam_tiles
                .into_par_iter()
                .zip(out_tiles.into_par_iter())
                .enumerate()
                .for_each(|(t_idx, (seam_tile, out_tile))| {
                    run_hybrid_flat_tile(
                        t_idx,
                        seam_tile,
                        out_tile,
                        hyb,
                        ps_s,
                        dlnps_dt,
                        vc,
                        has_zero_top,
                        config,
                        s_half_chunk,
                        div_in,
                        ug_in,
                        t_in,
                        q_in,
                        ks,
                        chunk_levels,
                        s_chunk_nlev,
                        out_chunk_nlev,
                        is_first_chunk,
                        is_last_chunk,
                        tile_w,
                        thermo,
                    );
                });
        } else {
            seam_tiles.into_iter().zip(out_tiles).enumerate().for_each(
                |(t_idx, (seam_tile, out_tile))| {
                    run_hybrid_flat_tile(
                        t_idx,
                        seam_tile,
                        out_tile,
                        hyb,
                        ps_s,
                        dlnps_dt,
                        vc,
                        has_zero_top,
                        config,
                        s_half_chunk,
                        div_in,
                        ug_in,
                        t_in,
                        q_in,
                        ks,
                        chunk_levels,
                        s_chunk_nlev,
                        out_chunk_nlev,
                        is_first_chunk,
                        is_last_chunk,
                        tile_w,
                        thermo,
                    );
                },
            );
        }
    } else {
        let (mut flat_out, tiles_per_row) =
            collect_strided_out_tiles_mut(out, n_outer, out_chunk_nlev, n_inner, tile_w);
        if par {
            flat_out
                .par_chunks_exact_mut(out_chunk_nlev)
                .zip(seam_tiles.into_par_iter())
                .enumerate()
                .for_each(|(tile_idx, (out_rows, seam_tile))| {
                    run_hybrid_strided_tile(
                        tile_idx,
                        tiles_per_row,
                        out_rows,
                        seam_tile,
                        hyb,
                        ps_s,
                        dlnps_dt,
                        vc,
                        has_zero_top,
                        config,
                        s_half_chunk,
                        div_in,
                        ug_in,
                        t_in,
                        q_in,
                        ks,
                        chunk_levels,
                        s_chunk_nlev,
                        is_first_chunk,
                        is_last_chunk,
                        n_inner,
                        tile_w,
                        thermo,
                    );
                });
        } else {
            flat_out
                .chunks_exact_mut(out_chunk_nlev)
                .zip(seam_tiles)
                .enumerate()
                .for_each(|(tile_idx, (out_rows, seam_tile))| {
                    run_hybrid_strided_tile(
                        tile_idx,
                        tiles_per_row,
                        out_rows,
                        seam_tile,
                        hyb,
                        ps_s,
                        dlnps_dt,
                        vc,
                        has_zero_top,
                        config,
                        s_half_chunk,
                        div_in,
                        ug_in,
                        t_in,
                        q_in,
                        ks,
                        chunk_levels,
                        s_chunk_nlev,
                        is_first_chunk,
                        is_last_chunk,
                        n_inner,
                        tile_w,
                        thermo,
                    );
                });
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn run_hybrid_flat_tile(
    t_idx: usize,
    mut seam_tile: SeamTile<'_>,
    mut out_tile: VvelOutSlice<'_>,
    hyb: &HybridGeom,
    ps_s: &[f64],
    dlnps_dt: Option<&[f64]>,
    vc: &[f64],
    has_zero_top: bool,
    config: VerticalVelocityConfig,
    s_half_chunk: &[f64],
    div_in: VvelInSlice<'_>,
    ug_in: Option<VvelInSlice<'_>>,
    t_in: Option<VvelInSlice<'_>>,
    q_in: Option<VvelInSlice<'_>>,
    ks: usize,
    chunk_levels: usize,
    s_chunk_nlev: usize,
    out_chunk_nlev: usize,
    is_first_chunk: bool,
    is_last_chunk: bool,
    tile_w: usize,
    thermo: CustomThermo,
) {
    let col_start = t_idx * tile_w;
    let mut s_div = RowBuf::new();
    let mut s_ug = RowBuf::new();
    let mut s_t = RowBuf::new();
    let mut s_q = RowBuf::new();
    let mut s_out = RowBuf::new();
    let has_ug = ug_in.is_some() && seam_tile.ug.is_some();
    let has_t = t_in.is_some() && seam_tile.t.is_some();
    for (lj, prev_s_val) in seam_tile.s.iter_mut().enumerate() {
        let j = col_start + lj;
        let ps_j = ps_s[j];
        let dt_j = dlnps_dt.map(|dt| dt[j]);
        let dps_dt = dt_j.map_or(0.0, |dt| ps_j * dt);
        let s_col = &s_half_chunk[j * s_chunk_nlev..(j + 1) * s_chunk_nlev];
        let in_base = j * chunk_levels;
        let dst_base = lj * out_chunk_nlev;
        let ug_col = ug_in.map(|u| as_f64_row(u, in_base, chunk_levels, &mut s_ug));
        let t_col = t_in.map(|t| as_f64_row(t, in_base, chunk_levels, &mut s_t));
        let q_col = q_in.map(|q| as_f64_row(q, in_base, chunk_levels, &mut s_q));
        let out_col = s_out.as_mut_slice(out_chunk_nlev);
        if config.level_location == LevelLocation::Half {
            let mut prev_ug_val = seam_tile.ug.as_deref().map_or(0.0, |u| u[lj]);
            let mut prev_t_val = seam_tile.t.as_deref().map_or(0.0, |t| t[lj]);
            for lk in 0..chunk_levels {
                let s_after = s_col[if is_first_chunk { lk + 1 } else { lk }];
                let ug_cur = ug_col.map_or(0.0, |u| u[lk]);
                let t_cur = t_col.map_or(0.0, |t| t[lk]);
                let q_cur = q_col.map(|q| q[lk]);
                out_col[lk] = if is_first_chunk && lk == 0 {
                    eval_hybrid_half_val(
                        hyb, config, 0, ps_j, 0.0, 0.0, dps_dt, t_cur, q_cur, thermo,
                    )
                } else {
                    let ug_h = if has_ug {
                        0.5 * (prev_ug_val + ug_cur)
                    } else {
                        0.0
                    };
                    let t_h = if has_t {
                        0.5 * (prev_t_val + t_cur)
                    } else {
                        0.0
                    };
                    eval_hybrid_half_val(
                        hyb,
                        config,
                        ks + lk,
                        ps_j,
                        *prev_s_val,
                        ug_h,
                        dps_dt,
                        t_h,
                        q_cur,
                        thermo,
                    )
                };
                *prev_s_val = s_after;
                prev_ug_val = ug_cur;
                prev_t_val = t_cur;
            }
            if is_last_chunk {
                let last_lk = chunk_levels - 1;
                let ug_h = if has_ug { prev_ug_val } else { 0.0 };
                let t_h = if has_t { prev_t_val } else { 0.0 };
                let q_cur = q_col.map(|q| q[last_lk]);
                out_col[chunk_levels] = eval_hybrid_half_val(
                    hyb,
                    config,
                    ks + chunk_levels,
                    ps_j,
                    *prev_s_val,
                    ug_h,
                    dps_dt,
                    t_h,
                    q_cur,
                    thermo,
                );
            }
            if let Some(ref mut p_ug) = seam_tile.ug {
                p_ug[lj] = prev_ug_val;
            }
            if let Some(ref mut p_t) = seam_tile.t {
                p_t[lj] = prev_t_val;
            }
        } else {
            let div_col = as_f64_row(div_in, in_base, chunk_levels, &mut s_div);
            for lk in 0..chunk_levels {
                let s_idx = if is_first_chunk { lk + 1 } else { lk };
                let s_cur = s_col[s_idx];
                let k_glob = ks + lk;
                let val = eval_hybrid_full_val(
                    hyb,
                    vc[k_glob],
                    has_zero_top,
                    config,
                    k_glob,
                    ps_j,
                    *prev_s_val,
                    s_cur,
                    div_col[lk],
                    ug_col.map_or(0.0, |u| u[lk]),
                    dt_j,
                    t_col.map_or(0.0, |t| t[lk]),
                    q_col.map(|q| q[lk]),
                    thermo,
                );
                out_col[lk] = val;
                *prev_s_val = s_cur;
            }
        }
        write_f64_row(&mut out_tile, dst_base, out_col);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn run_hybrid_strided_tile(
    tile_idx: usize,
    tiles_per_row: usize,
    out_rows: &mut [Option<VvelOutSlice<'_>>],
    mut seam_tile: SeamTile<'_>,
    hyb: &HybridGeom,
    ps_s: &[f64],
    dlnps_dt: Option<&[f64]>,
    vc: &[f64],
    has_zero_top: bool,
    config: VerticalVelocityConfig,
    s_half_chunk: &[f64],
    div_in: VvelInSlice<'_>,
    ug_in: Option<VvelInSlice<'_>>,
    t_in: Option<VvelInSlice<'_>>,
    q_in: Option<VvelInSlice<'_>>,
    ks: usize,
    chunk_levels: usize,
    s_chunk_nlev: usize,
    is_first_chunk: bool,
    is_last_chunk: bool,
    n_inner: usize,
    tile_w: usize,
    thermo: CustomThermo,
) {
    let o = tile_idx / tiles_per_row;
    let t = tile_idx % tiles_per_row;
    let col_start = t * tile_w;
    let tile_cols = seam_tile.s.len();
    let ps_tile = &ps_s[o * n_inner + col_start..o * n_inner + col_start + tile_cols];
    let dt_tile =
        dlnps_dt.map(|dt| &dt[o * n_inner + col_start..o * n_inner + col_start + tile_cols]);
    let mut s_div = RowBuf::new();
    let mut s_ug = RowBuf::new();
    let mut s_t = RowBuf::new();
    let mut s_q = RowBuf::new();
    let mut s_out = RowBuf::new();
    let prev_tile = seam_tile.s;
    if config.level_location == LevelLocation::Half {
        let has_ug = ug_in.is_some() && seam_tile.ug.is_some();
        let has_t = t_in.is_some() && seam_tile.t.is_some();
        for lk in 0..chunk_levels {
            let k_glob = ks + lk;
            let s_idx = if is_first_chunk { lk + 1 } else { lk };
            let s_off = (o * s_chunk_nlev + s_idx) * n_inner + col_start;
            let s_row = &s_half_chunk[s_off..s_off + tile_cols];
            let in_off = (o * chunk_levels + lk) * n_inner + col_start;
            let ug_row = ug_in.map(|u| as_f64_row(u, in_off, tile_cols, &mut s_ug));
            let t_row = t_in.map(|t| as_f64_row(t, in_off, tile_cols, &mut s_t));
            let q_row = q_in.map(|q| as_f64_row(q, in_off, tile_cols, &mut s_q));
            let out_buf = s_out.as_mut_slice(tile_cols);
            for lj in 0..tile_cols {
                let ps_j = ps_tile[lj];
                let dps_dt = dt_tile.map_or(0.0, |dt| ps_j * dt[lj]);
                let ug_cur = ug_row.map_or(0.0, |u| u[lj]);
                let t_cur = t_row.map_or(0.0, |t| t[lj]);
                let q_cur = q_row.map(|q| q[lj]);
                out_buf[lj] = if is_first_chunk && lk == 0 {
                    eval_hybrid_half_val(
                        hyb, config, 0, ps_j, 0.0, 0.0, dps_dt, t_cur, q_cur, thermo,
                    )
                } else {
                    let ug_h = if has_ug {
                        0.5 * (seam_tile.ug.as_deref().unwrap()[lj] + ug_cur)
                    } else {
                        0.0
                    };
                    let t_h = if has_t {
                        0.5 * (seam_tile.t.as_deref().unwrap()[lj] + t_cur)
                    } else {
                        0.0
                    };
                    eval_hybrid_half_val(
                        hyb,
                        config,
                        k_glob,
                        ps_j,
                        prev_tile[lj],
                        ug_h,
                        dps_dt,
                        t_h,
                        q_cur,
                        thermo,
                    )
                };
                prev_tile[lj] = s_row[lj];
                if let Some(ref mut p_ug) = seam_tile.ug {
                    p_ug[lj] = ug_cur;
                }
                if let Some(ref mut p_t) = seam_tile.t {
                    p_t[lj] = t_cur;
                }
            }
            write_f64_row(out_rows[lk].as_mut().unwrap(), 0, out_buf);
        }
        if is_last_chunk {
            let last_lk = chunk_levels - 1;
            let in_off = (o * chunk_levels + last_lk) * n_inner + col_start;
            let q_row = q_in.map(|q| as_f64_row(q, in_off, tile_cols, &mut s_q));
            let out_buf = s_out.as_mut_slice(tile_cols);
            let kh_last = ks + chunk_levels;
            for lj in 0..tile_cols {
                let ps_j = ps_tile[lj];
                let dps_dt = dt_tile.map_or(0.0, |dt| ps_j * dt[lj]);
                let ug_h = if has_ug {
                    seam_tile.ug.as_deref().unwrap()[lj]
                } else {
                    0.0
                };
                let t_h = if has_t {
                    seam_tile.t.as_deref().unwrap()[lj]
                } else {
                    0.0
                };
                let q_cur = q_row.map(|q| q[lj]);
                out_buf[lj] = eval_hybrid_half_val(
                    hyb,
                    config,
                    kh_last,
                    ps_j,
                    prev_tile[lj],
                    ug_h,
                    dps_dt,
                    t_h,
                    q_cur,
                    thermo,
                );
            }
            write_f64_row(out_rows[chunk_levels].as_mut().unwrap(), 0, out_buf);
        }
    } else {
        for (lk, out_opt) in out_rows.iter_mut().enumerate().take(chunk_levels) {
            let k_glob = ks + lk;
            let vc_k = vc[k_glob];
            let s_idx = if is_first_chunk { lk + 1 } else { lk };
            let s_off = (o * s_chunk_nlev + s_idx) * n_inner + col_start;
            let s_row = &s_half_chunk[s_off..s_off + tile_cols];
            let in_off = (o * chunk_levels + lk) * n_inner + col_start;
            let div_row = as_f64_row(div_in, in_off, tile_cols, &mut s_div);
            let ug_row = ug_in.map(|u| as_f64_row(u, in_off, tile_cols, &mut s_ug));
            let t_row = t_in.map(|t| as_f64_row(t, in_off, tile_cols, &mut s_t));
            let q_row = q_in.map(|q| as_f64_row(q, in_off, tile_cols, &mut s_q));
            let out_buf = s_out.as_mut_slice(tile_cols);
            for lj in 0..tile_cols {
                let s_cur = s_row[lj];
                out_buf[lj] = eval_hybrid_full_val(
                    hyb,
                    vc_k,
                    has_zero_top,
                    config,
                    k_glob,
                    ps_tile[lj],
                    prev_tile[lj],
                    s_cur,
                    div_row[lj],
                    ug_row.map_or(0.0, |u| u[lj]),
                    dt_tile.map(|dt| dt[lj]),
                    t_row.map_or(0.0, |t| t[lj]),
                    q_row.map(|q| q[lj]),
                    thermo,
                );
                prev_tile[lj] = s_cur;
            }
            write_f64_row(out_opt.as_mut().unwrap(), 0, out_buf);
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn emit_pressure_chunk_impl(
    p1d: &Pressure1DGeom,
    config: VerticalVelocityConfig,
    prev_s: &mut [f64],
    prev_t: &mut [f64],
    s_half_chunk: &[f64],
    t_in: Option<VvelInSlice<'_>>,
    q_in: Option<VvelInSlice<'_>>,
    out: &mut VvelOutBuf,
    ks: usize,
    chunk_levels: usize,
    s_chunk_nlev: usize,
    out_chunk_nlev: usize,
    is_first_chunk: bool,
    is_last_chunk: bool,
    n_outer: usize,
    n_inner: usize,
    tile_w: usize,
    thermo: CustomThermo,
) {
    let ncol = n_outer * n_inner;
    let par = should_parallelize(ncol * chunk_levels);
    let mut empty_ug = [];
    let seam_tiles =
        collect_seam_tiles_mut(prev_s, &mut empty_ug, prev_t, n_outer, n_inner, tile_w);
    if n_inner == 1 {
        let out_tiles = collect_flat_out_tiles_mut(out, tile_w * out_chunk_nlev);
        if par {
            seam_tiles
                .into_par_iter()
                .zip(out_tiles.into_par_iter())
                .enumerate()
                .for_each(|(t_idx, (seam_tile, out_tile))| {
                    run_pressure_flat_tile(
                        t_idx,
                        seam_tile,
                        out_tile,
                        p1d,
                        config,
                        s_half_chunk,
                        t_in,
                        q_in,
                        ks,
                        chunk_levels,
                        s_chunk_nlev,
                        out_chunk_nlev,
                        is_first_chunk,
                        is_last_chunk,
                        tile_w,
                        thermo,
                    );
                });
        } else {
            seam_tiles.into_iter().zip(out_tiles).enumerate().for_each(
                |(t_idx, (seam_tile, out_tile))| {
                    run_pressure_flat_tile(
                        t_idx,
                        seam_tile,
                        out_tile,
                        p1d,
                        config,
                        s_half_chunk,
                        t_in,
                        q_in,
                        ks,
                        chunk_levels,
                        s_chunk_nlev,
                        out_chunk_nlev,
                        is_first_chunk,
                        is_last_chunk,
                        tile_w,
                        thermo,
                    );
                },
            );
        }
    } else {
        let (mut flat_out, tiles_per_row) =
            collect_strided_out_tiles_mut(out, n_outer, out_chunk_nlev, n_inner, tile_w);
        if par {
            flat_out
                .par_chunks_exact_mut(out_chunk_nlev)
                .zip(seam_tiles.into_par_iter())
                .enumerate()
                .for_each(|(tile_idx, (out_rows, seam_tile))| {
                    run_pressure_strided_tile(
                        tile_idx,
                        tiles_per_row,
                        out_rows,
                        seam_tile,
                        p1d,
                        config,
                        s_half_chunk,
                        t_in,
                        q_in,
                        ks,
                        chunk_levels,
                        s_chunk_nlev,
                        is_first_chunk,
                        is_last_chunk,
                        n_inner,
                        tile_w,
                        thermo,
                    );
                });
        } else {
            flat_out
                .chunks_exact_mut(out_chunk_nlev)
                .zip(seam_tiles)
                .enumerate()
                .for_each(|(tile_idx, (out_rows, seam_tile))| {
                    run_pressure_strided_tile(
                        tile_idx,
                        tiles_per_row,
                        out_rows,
                        seam_tile,
                        p1d,
                        config,
                        s_half_chunk,
                        t_in,
                        q_in,
                        ks,
                        chunk_levels,
                        s_chunk_nlev,
                        is_first_chunk,
                        is_last_chunk,
                        n_inner,
                        tile_w,
                        thermo,
                    );
                });
        }
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn run_pressure_flat_tile(
    t_idx: usize,
    mut seam_tile: SeamTile<'_>,
    mut out_tile: VvelOutSlice<'_>,
    p1d: &Pressure1DGeom,
    config: VerticalVelocityConfig,
    s_half_chunk: &[f64],
    t_in: Option<VvelInSlice<'_>>,
    q_in: Option<VvelInSlice<'_>>,
    ks: usize,
    chunk_levels: usize,
    s_chunk_nlev: usize,
    out_chunk_nlev: usize,
    is_first_chunk: bool,
    is_last_chunk: bool,
    tile_w: usize,
    thermo: CustomThermo,
) {
    let col_start = t_idx * tile_w;
    let mut s_t = RowBuf::new();
    let mut s_q = RowBuf::new();
    let mut s_out = RowBuf::new();
    for (lj, prev_s_val) in seam_tile.s.iter_mut().enumerate() {
        let j = col_start + lj;
        let s_col = &s_half_chunk[j * s_chunk_nlev..(j + 1) * s_chunk_nlev];
        let in_base = j * chunk_levels;
        let dst_base = lj * out_chunk_nlev;
        let t_col = t_in.map(|t| as_f64_row(t, in_base, chunk_levels, &mut s_t));
        let q_col = q_in.map(|q| as_f64_row(q, in_base, chunk_levels, &mut s_q));
        let out_col = s_out.as_mut_slice(out_chunk_nlev);
        if config.level_location == LevelLocation::Half {
            let mut prev_t_val = seam_tile.t.as_deref().map_or(0.0, |t| t[lj]);
            for lk in 0..chunk_levels {
                let s_after = s_col[if is_first_chunk { lk + 1 } else { lk }];
                let t_cur = t_col.map_or(0.0, |t| t[lk]);
                let q_cur = q_col.map(|q| q[lk]);
                out_col[lk] = if is_first_chunk && lk == 0 {
                    if config.output == VerticalVelocityOutput::Omega {
                        -s_col[0]
                    } else {
                        let p_h = pressure_1d_half_p(p1d, 0);
                        omega_to_w(-s_col[0], p_h, t_cur, q_cur, thermo)
                    }
                } else {
                    let om = -*prev_s_val;
                    if config.output == VerticalVelocityOutput::Omega {
                        om
                    } else {
                        let p_h = pressure_1d_half_p(p1d, ks + lk);
                        omega_to_w(om, p_h, 0.5 * (prev_t_val + t_cur), q_cur, thermo)
                    }
                };
                *prev_s_val = s_after;
                prev_t_val = t_cur;
            }
            if is_last_chunk {
                let last_lk = chunk_levels - 1;
                let om = -*prev_s_val;
                out_col[chunk_levels] = if config.output == VerticalVelocityOutput::Omega {
                    om
                } else {
                    let p_h = pressure_1d_half_p(p1d, ks + chunk_levels);
                    omega_to_w(om, p_h, prev_t_val, q_col.map(|q| q[last_lk]), thermo)
                };
            }
            if let Some(ref mut p_t) = seam_tile.t {
                p_t[lj] = prev_t_val;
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
                    omega_to_w(
                        om,
                        pk,
                        t_col.map_or(0.0, |t| t[lk]),
                        q_col.map(|q| q[lk]),
                        thermo,
                    )
                };
                out_col[lk] = val;
                *prev_s_val = s_cur;
            }
        }
        write_f64_row(&mut out_tile, dst_base, out_col);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn run_pressure_strided_tile(
    tile_idx: usize,
    tiles_per_row: usize,
    out_rows: &mut [Option<VvelOutSlice<'_>>],
    mut seam_tile: SeamTile<'_>,
    p1d: &Pressure1DGeom,
    config: VerticalVelocityConfig,
    s_half_chunk: &[f64],
    t_in: Option<VvelInSlice<'_>>,
    q_in: Option<VvelInSlice<'_>>,
    ks: usize,
    chunk_levels: usize,
    s_chunk_nlev: usize,
    is_first_chunk: bool,
    is_last_chunk: bool,
    n_inner: usize,
    tile_w: usize,
    thermo: CustomThermo,
) {
    let o = tile_idx / tiles_per_row;
    let t = tile_idx % tiles_per_row;
    let col_start = t * tile_w;
    let prev_tile = seam_tile.s;
    let tile_cols = prev_tile.len();
    let mut s_t = RowBuf::new();
    let mut s_q = RowBuf::new();
    let mut s_out = RowBuf::new();
    if config.level_location == LevelLocation::Half {
        for lk in 0..chunk_levels {
            let k_glob = ks + lk;
            let s_idx = if is_first_chunk { lk + 1 } else { lk };
            let s_off = (o * s_chunk_nlev + s_idx) * n_inner + col_start;
            let s_row = &s_half_chunk[s_off..s_off + tile_cols];
            let in_off = (o * chunk_levels + lk) * n_inner + col_start;
            let t_row = t_in.map(|t| as_f64_row(t, in_off, tile_cols, &mut s_t));
            let q_row = q_in.map(|q| as_f64_row(q, in_off, tile_cols, &mut s_q));
            let out_buf = s_out.as_mut_slice(tile_cols);
            if config.output == VerticalVelocityOutput::Omega {
                if is_first_chunk && lk == 0 {
                    let s0_off = (o * s_chunk_nlev) * n_inner + col_start;
                    let s0_row = &s_half_chunk[s0_off..s0_off + tile_cols];
                    for lj in 0..tile_cols {
                        out_buf[lj] = -s0_row[lj];
                        prev_tile[lj] = s_row[lj];
                    }
                } else {
                    for lj in 0..tile_cols {
                        out_buf[lj] = -prev_tile[lj];
                        prev_tile[lj] = s_row[lj];
                    }
                }
            } else {
                let p_h = pressure_1d_half_p(p1d, k_glob);
                if is_first_chunk && lk == 0 {
                    let s0_off = (o * s_chunk_nlev) * n_inner + col_start;
                    let s0_row = &s_half_chunk[s0_off..s0_off + tile_cols];
                    for lj in 0..tile_cols {
                        let t_cur = t_row.map_or(0.0, |t| t[lj]);
                        out_buf[lj] =
                            omega_to_w(-s0_row[lj], p_h, t_cur, q_row.map(|q| q[lj]), thermo);
                        prev_tile[lj] = s_row[lj];
                        if let Some(ref mut p_t) = seam_tile.t {
                            p_t[lj] = t_cur;
                        }
                    }
                } else {
                    for lj in 0..tile_cols {
                        let t_cur = t_row.map_or(0.0, |t| t[lj]);
                        let prev_t_val = seam_tile.t.as_deref().unwrap()[lj];
                        out_buf[lj] = omega_to_w(
                            -prev_tile[lj],
                            p_h,
                            0.5 * (prev_t_val + t_cur),
                            q_row.map(|q| q[lj]),
                            thermo,
                        );
                        prev_tile[lj] = s_row[lj];
                        if let Some(ref mut p_t) = seam_tile.t {
                            p_t[lj] = t_cur;
                        }
                    }
                }
            }
            write_f64_row(out_rows[lk].as_mut().unwrap(), 0, out_buf);
        }
        if is_last_chunk {
            let out_buf = s_out.as_mut_slice(tile_cols);
            if config.output == VerticalVelocityOutput::Omega {
                for lj in 0..tile_cols {
                    out_buf[lj] = -prev_tile[lj];
                }
            } else {
                let last_lk = chunk_levels - 1;
                let in_off = (o * chunk_levels + last_lk) * n_inner + col_start;
                let q_row = q_in.map(|q| as_f64_row(q, in_off, tile_cols, &mut s_q));
                let p_h = pressure_1d_half_p(p1d, ks + chunk_levels);
                let prev_t_slice = seam_tile.t.as_deref().unwrap();
                for lj in 0..tile_cols {
                    out_buf[lj] = omega_to_w(
                        -prev_tile[lj],
                        p_h,
                        prev_t_slice[lj],
                        q_row.map(|q| q[lj]),
                        thermo,
                    );
                }
            }
            write_f64_row(out_rows[chunk_levels].as_mut().unwrap(), 0, out_buf);
        }
    } else {
        for (lk, out_opt) in out_rows.iter_mut().enumerate().take(chunk_levels) {
            let k_glob = ks + lk;
            let pk = 0.5 * (p1d.p_lo[k_glob] + p1d.p_hi[k_glob]);
            let s_idx = if is_first_chunk { lk + 1 } else { lk };
            let s_off = (o * s_chunk_nlev + s_idx) * n_inner + col_start;
            let s_row = &s_half_chunk[s_off..s_off + tile_cols];
            let in_off = (o * chunk_levels + lk) * n_inner + col_start;
            let t_row = t_in.map(|t| as_f64_row(t, in_off, tile_cols, &mut s_t));
            let q_row = q_in.map(|q| as_f64_row(q, in_off, tile_cols, &mut s_q));
            let out_buf = s_out.as_mut_slice(tile_cols);
            if config.output == VerticalVelocityOutput::Omega {
                for lj in 0..tile_cols {
                    let s_cur = s_row[lj];
                    out_buf[lj] = -0.5 * (prev_tile[lj] + s_cur);
                    prev_tile[lj] = s_cur;
                }
            } else {
                for lj in 0..tile_cols {
                    let s_cur = s_row[lj];
                    let om = -0.5 * (prev_tile[lj] + s_cur);
                    out_buf[lj] = omega_to_w(
                        om,
                        pk,
                        t_row.map_or(0.0, |t| t[lj]),
                        q_row.map(|q| q[lj]),
                        thermo,
                    );
                    prev_tile[lj] = s_cur;
                }
            }
            write_f64_row(out_opt.as_mut().unwrap(), 0, out_buf);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close_nan(a: &[f64], b: &[f64], tol: f64) {
        assert_eq!(a.len(), b.len());
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            if x.is_nan() && y.is_nan() {
                continue;
            }
            assert!(
                (x - y).abs() <= tol,
                "mismatch at {i}: got {x}, expected {y}"
            );
        }
    }

    #[test]
    fn test_vvel_empty_and_mixed_zero_top() {
        let ak = [0.0, 2000.0, 5000.0, 0.0];
        let bk = [0.01, 0.1, 0.5, 1.0];
        let cfg = VerticalVelocityConfig::default();
        let tc = ThermodynamicConstants::default();

        // Empty ncol == 0
        let empty = vertical_velocity_strided::<f64, f64>(
            &[],
            None,
            None,
            None,
            None,
            0,
            3,
            1,
            VerticalCoord::Hybrid {
                ak: &ak,
                bk: &bk,
                ps: &[],
            },
            cfg,
            &tc,
        )
        .unwrap();
        assert!(empty.is_empty());

        // Mixed ps crossing top_pressure (col 0: 0.01*101325 > 0.1 Pa, col 1: 0.01*5 = 0.05 <= 0.1 Pa)
        let ak_sig = [0.0, 0.0, 0.0, 0.0];
        let div = [1e-5; 6];
        let out_mixed = vertical_velocity_strided::<f64, f64>(
            &div,
            None,
            None,
            None,
            None,
            2,
            3,
            1,
            VerticalCoord::Hybrid {
                ak: &ak_sig,
                bk: &bk,
                ps: &[101_325.0, 5.0],
            },
            cfg,
            &tc,
        )
        .unwrap();
        let out_single = vertical_velocity_strided::<f64, f64>(
            &div[3..6],
            None,
            None,
            None,
            None,
            1,
            3,
            1,
            VerticalCoord::Hybrid {
                ak: &ak_sig,
                bk: &bk,
                ps: &[5.0],
            },
            cfg,
            &tc,
        )
        .unwrap();
        assert_close_nan(&out_mixed[3..6], &out_single, 1e-12);
        assert!(out_mixed.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn test_vvel_half_hybrid_and_pressure_streaming_parity() {
        let ak = [0.0, 2000.0, 8000.0, 0.0, 0.0];
        let bk = [0.0, 0.0, 0.2, 0.6, 1.0];
        let ps = [101_325.0, 95_000.0];
        let div = [1e-5; 8];
        let ug = [1e-5, 2e-5, 3e-5, 4e-5, -2e-5, -1e-5, 0.0, 1e-5];
        let t = [220.0, 240.0, 265.0, 290.0, 225.0, 242.0, 268.0, 292.0];
        let q = [0.005; 8];
        let dt = [1e-5, -1e-5];
        let tc = ThermodynamicConstants::default();

        for output in [
            VerticalVelocityOutput::Omega,
            VerticalVelocityOutput::W,
            VerticalVelocityOutput::SigmaDot,
        ] {
            let cfg = VerticalVelocityConfig {
                output,
                level_location: LevelLocation::Half,
                skipna: false,
            };
            let ref_out = vertical_velocity_strided::<f64, f64>(
                &div,
                Some(&ug),
                Some(&dt),
                Some(&t),
                Some(&q),
                2,
                4,
                1,
                VerticalCoord::Hybrid {
                    ak: &ak,
                    bk: &bk,
                    ps: &ps,
                },
                cfg,
                &tc,
            )
            .unwrap();
            let mut acc = StreamingVerticalVelocityState::new_hybrid(
                2,
                4,
                1,
                &ak,
                &bk,
                &ps,
                Some(&dt),
                cfg,
                tc,
            )
            .unwrap();
            let mut assembled = vec![0.0_f64; 10];
            let mut cursor = 0usize;
            for (ks, ke) in [(0, 2), (2, 4)] {
                let mut div_c = Vec::new();
                let mut ug_c = Vec::new();
                let mut t_c = Vec::new();
                let mut q_c = Vec::new();
                for j in 0..2 {
                    div_c.extend_from_slice(&div[j * 4 + ks..j * 4 + ke]);
                    ug_c.extend_from_slice(&ug[j * 4 + ks..j * 4 + ke]);
                    t_c.extend_from_slice(&t[j * 4 + ks..j * 4 + ke]);
                    q_c.extend_from_slice(&q[j * 4 + ks..j * 4 + ke]);
                }
                let piece = acc
                    .update_chunk(
                        &div_c,
                        Some(&ug_c),
                        Some(&t_c),
                        Some(&q_c),
                        2,
                        Some(ks),
                        Some(ke),
                    )
                    .unwrap();
                let emit_nlev = piece.len() / 2;
                for j in 0..2 {
                    assembled[j * 5 + cursor..j * 5 + cursor + emit_nlev]
                        .copy_from_slice(&piece[j * emit_nlev..(j + 1) * emit_nlev]);
                }
                cursor += emit_nlev;
            }
            assert_eq!(cursor, 5);
            assert_close_nan(&assembled, &ref_out, 1e-12);
        }

        // Pressure half W with T[0] = NaN and positive top pressure
        let p_half = [10_000.0, 30_000.0, 60_000.0, 90_000.0, 100_000.0];
        let t_nan = [f64::NAN, 240.0, 265.0, 290.0, 225.0, 242.0, 268.0, 292.0];
        let cfg_pw = VerticalVelocityConfig {
            output: VerticalVelocityOutput::W,
            level_location: LevelLocation::Half,
            skipna: false,
        };
        let ref_pw = vertical_velocity_strided(
            &div,
            None,
            None,
            Some(&t_nan),
            Some(&q),
            2,
            4,
            1,
            VerticalCoord::HalfPressures {
                p_half: &p_half,
                is_1d: true,
                ps: None,
            },
            cfg_pw,
            &tc,
        )
        .unwrap();
        assert!(ref_pw[0].is_nan());
        assert!(ref_pw[1].is_nan());
        assert!(ref_pw[5] == 0.0);
        let mut acc_pw = StreamingVerticalVelocityState::new_pressure_1d(
            2, 4, 1, &p_half, false, None, cfg_pw, tc,
        )
        .unwrap();
        let mut assembled_pw = vec![0.0_f64; 10];
        let mut cursor_pw = 0usize;
        for (ks, ke) in [(0, 2), (2, 4)] {
            let mut div_c = Vec::new();
            let mut t_c = Vec::new();
            let mut q_c = Vec::new();
            for j in 0..2 {
                div_c.extend_from_slice(&div[j * 4 + ks..j * 4 + ke]);
                t_c.extend_from_slice(&t_nan[j * 4 + ks..j * 4 + ke]);
                q_c.extend_from_slice(&q[j * 4 + ks..j * 4 + ke]);
            }
            let piece = acc_pw
                .update_chunk(&div_c, None, Some(&t_c), Some(&q_c), 2, Some(ks), Some(ke))
                .unwrap();
            let emit_nlev = piece.len() / 2;
            for j in 0..2 {
                assembled_pw[j * 5 + cursor_pw..j * 5 + cursor_pw + emit_nlev]
                    .copy_from_slice(&piece[j * emit_nlev..(j + 1) * emit_nlev]);
            }
            cursor_pw += emit_nlev;
        }
        assert_close_nan(&assembled_pw, &ref_pw, 1e-12);
    }
}
