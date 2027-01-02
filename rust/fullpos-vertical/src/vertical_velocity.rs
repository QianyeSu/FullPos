//! Pure-Rust continuity vertical velocity (`vertical_velocity`) and zero-3D
//! [`StreamingVerticalVelocityState`] built directly atop [`mod@crate::column_cumsum`].
//!
//! Computes kinematic/continuity vertical motion (`omega`, `w`, `sigma_dot`) without
//! modifying or colliding with legacy OpenIFS `PPVVEL` [`crate::diagnostics::convert_vertical_velocity`]:
//! - Pure pressure coordinates: `omega(p) = -integral_0^p div dp` via top-down `column_cumsum`.
//! - Hybrid / sigma coordinates: hydrostatic continuity (`GPCTY` / Simmons & Burridge 1981)
//!   integrating `div + (db/dp) * ps * (u . grad ln ps)` top-down, with optional surface
//!   pressure tendency `dlnps_dt` and `#67` [`ThermodynamicConstants`].

use std::any::TypeId;

use fullpos_core::constants::RATM;
use fullpos_core::streaming::{
    eval_thin_alph_over_eps, par_chunks_mut, par_chunks_mut_with_scratch,
    try_par_chunks_mut_with_scratch, try_par_for_each_vec,
};
use fullpos_core::{FullposError, FullposFloat, Result};

use crate::column_cumsum::{
    boundary_zero_index, for_each_cumsum_k, step_cumsum_state, write_half_step_index,
    ColumnCumsumConfig, CumsumDirection, HybridGeom, LevelLocation, Pressure1DGeom,
    StreamingColumnCumsumState, VerticalCoordErased, FLAG_COL_INVALID,
};
use crate::column_integral::{
    compute_pressure_weights_inplace, BoundSpec, VerticalCoord, ZeroAllocFloat,
};
use crate::constants::{CustomThermo, ThermoConstSource, ThermodynamicConstants};
use crate::pp_chain::{should_parallelize, FloatOutBuf, FloatOutSlice};
use crate::stream_state::{
    ensure_not_consumed, eval_gphpre_layer_fast, layer_overlap, prepare_nd_full_col,
    prepare_nd_half_col, reset_vec_with, resolve_col_bounds, validate_coord_empty_full,
    validate_coord_empty_half, validate_coord_empty_hybrid, validate_surface_pressures, FloatSlice,
    NdColStatus, NdPressureScratch, OptionalPresenceLock, RowBuf, StreamingAccumulator,
    StreamingMemoryEstimate,
};

/// Physical output quantity for continuity [`vertical_velocity_strided`].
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

/// Configuration for continuity [`vertical_velocity_strided`].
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
fn omega_to_w(omega: f64, p: f64, t: f64, q: Option<f64>, thermo: CustomThermo) -> f64 {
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
        None,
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
    .and_then(FloatOutBuf::into_vec)
}

/// Horizontal-wind projection `u . grad(ln ps)` evaluated inside the kernel as
/// `u * grad_lnps_x + v * grad_lnps_y`, so no 3-D `u_grad_lnps` array is materialised.
///
/// `grad_lnps_x` / `grad_lnps_y` hold one value per column (`n_outer * n_inner`, the same
/// ordering as the surface pressure).
#[derive(Debug, Clone, Copy)]
pub struct FusedUGradLnps<'a, T> {
    /// Zonal wind with the same layout as `div`.
    pub u: &'a [T],
    /// Meridional wind with the same layout as `div`.
    pub v: &'a [T],
    /// Zonal derivative of `ln ps` per column.
    pub grad_lnps_x: &'a [f64],
    /// Meridional derivative of `ln ps` per column.
    pub grad_lnps_y: &'a [f64],
}

#[derive(Clone, Copy)]
struct FusedUGradErased<'a> {
    u: FloatSlice<'a>,
    v: FloatSlice<'a>,
    gx: &'a [f64],
    gy: &'a [f64],
}

/// Hybrid-coordinate continuity vertical velocity with `u . grad(ln ps)` fused into the kernel.
///
/// Equivalent to [`vertical_velocity_strided`] with a precomputed `u_grad_lnps`, without the
/// intermediate 3-D array. Only hybrid/sigma coordinates are supported.
#[allow(clippy::too_many_arguments, private_bounds)]
pub fn vertical_velocity_strided_fused<T: ZeroAllocFloat, P: FullposFloat>(
    div: &[T],
    fused: FusedUGradLnps<'_, T>,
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
        None,
        Some(FusedUGradErased {
            u: FloatSlice::from_slice(fused.u),
            v: FloatSlice::from_slice(fused.v),
            gx: fused.grad_lnps_x,
            gy: fused.grad_lnps_y,
        }),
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
    .and_then(FloatOutBuf::into_vec)
}

#[inline(always)]
fn out_set_f64(out: &mut FloatOutSlice<'_>, idx: usize, val: f64) {
    match out {
        FloatOutSlice::F32(s) => s[idx] = val as f32,
        FloatOutSlice::F64(s) => s[idx] = val,
    }
}

/// Per-tile scratch for the fused hybrid continuity kernel: `(nlev + 1) x tile_w` half-level
/// cumulative sums plus the running per-column state of `column_cumsum`.
struct VvelTileScratch {
    s_tile: Vec<f64>,
    s_col: Vec<f64>,
    sum: Vec<f64>,
    flags: Vec<u8>,
}

impl VvelTileScratch {
    fn new(nlev: usize, tile_w: usize) -> Self {
        Self {
            s_tile: vec![0.0; (nlev + 1) * tile_w],
            s_col: vec![0.0; nlev + 1],
            sum: vec![0.0; tile_w],
            flags: vec![0; tile_w],
        }
    }
}

#[inline(always)]
fn chunk_len(out: &FloatOutSlice<'_>) -> usize {
    match out {
        FloatOutSlice::F32(s) => s.len(),
        FloatOutSlice::F64(s) => s.len(),
    }
}

pub(crate) fn collect_strided_slice_tiles_mut<T>(
    buf: &mut [T],
    n_outer: usize,
    nlev_c: usize,
    n_inner: usize,
    tile_w: usize,
) -> Result<(Vec<&mut [T]>, usize)> {
    let tiles_per_row = n_inner.div_ceil(tile_w);
    let expected = n_outer * nlev_c * n_inner;
    if buf.len() != expected {
        return Err(FullposError::DimensionMismatch {
            expected: format!("strided buffer len {expected}"),
            actual: buf.len().to_string(),
        });
    }
    let total = n_outer * tiles_per_row * nlev_c;
    if total == 0 {
        return Ok((Vec::new(), tiles_per_row));
    }
    let mut flat: Vec<&mut [T]> = Vec::with_capacity(total);
    for plane in buf.chunks_exact_mut(nlev_c * n_inner) {
        let mut row_iters: Vec<_> = plane
            .chunks_exact_mut(n_inner)
            .map(|row| row.chunks_mut(tile_w))
            .collect();
        for _ in 0..tiles_per_row {
            for it in &mut row_iters {
                let chunk = it.next().ok_or_else(|| {
                    FullposError::InvalidArgument(
                        "strided tile iterator exhausted early".to_string(),
                    )
                })?;
                flat.push(chunk);
            }
        }
    }
    Ok((flat, tiles_per_row))
}

pub(crate) fn collect_strided_out_tiles_mut(
    out: &mut FloatOutBuf,
    n_outer: usize,
    nlev_c: usize,
    n_inner: usize,
    tile_w: usize,
) -> Result<(Vec<FloatOutSlice<'_>>, usize)> {
    match out {
        FloatOutBuf::F32(buf) => {
            let (slices, tpr) =
                collect_strided_slice_tiles_mut(buf, n_outer, nlev_c, n_inner, tile_w)?;
            Ok((slices.into_iter().map(FloatOutSlice::F32).collect(), tpr))
        }
        FloatOutBuf::F64(buf) => {
            let (slices, tpr) =
                collect_strided_slice_tiles_mut(buf, n_outer, nlev_c, n_inner, tile_w)?;
            Ok((slices.into_iter().map(FloatOutSlice::F64).collect(), tpr))
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_strided_out_tiles<S: Send>(
    out: &mut FloatOutBuf,
    n_outer: usize,
    out_nlev: usize,
    n_inner: usize,
    tile_w: usize,
    par: bool,
    make_scratch: impl Fn() -> S + Send + Sync,
    run_tile: impl Fn(&mut S, usize, usize, usize, &mut [FloatOutSlice<'_>]) -> Result<()> + Sync,
) -> Result<()> {
    let (mut flat_out, tiles_per_row) =
        collect_strided_out_tiles_mut(out, n_outer, out_nlev, n_inner, tile_w)?;
    let exec = |sc: &mut S, (tile_idx, out_rows): (usize, &mut [FloatOutSlice<'_>])| {
        let o = tile_idx / tiles_per_row;
        let t = tile_idx % tiles_per_row;
        let col_start = t * tile_w;
        let tile_cols = (n_inner - col_start).min(tile_w);
        run_tile(sc, o, col_start, tile_cols, out_rows)
    };
    try_par_chunks_mut_with_scratch(
        &mut flat_out,
        out_nlev,
        par,
        make_scratch,
        |start, out_rows, sc| exec(sc, (start / out_nlev, out_rows)),
    )
}

#[derive(Clone, Copy)]
enum UgSource<'a> {
    None,
    Precomputed(FloatSlice<'a>),
    Fused(FusedUGradErased<'a>),
}

fn validate_fused_ugrad(
    f: FusedUGradErased<'_>,
    has_ug: bool,
    is_hybrid: bool,
    total: usize,
    ncol: usize,
) -> Result<()> {
    if has_ug {
        return Err(FullposError::InvalidArgument(
            "vertical_velocity: u_grad_lnps and fused (u, v, grad_lnps) are mutually exclusive"
                .to_string(),
        ));
    }
    if !is_hybrid {
        return Err(FullposError::InvalidArgument(
            "vertical_velocity: fused u . grad(ln ps) requires hybrid coordinates".to_string(),
        ));
    }
    for (label, len, expected) in [
        ("u", f.u.len(), total),
        ("v", f.v.len(), total),
        ("grad_lnps_x", f.gx.len(), ncol),
        ("grad_lnps_y", f.gy.len(), ncol),
    ] {
        if len != expected {
            return Err(FullposError::DimensionMismatch {
                expected: format!("{label} len {expected}"),
                actual: len.to_string(),
            });
        }
    }
    Ok(())
}

struct VvelPressureScratch {
    s_tile: Vec<f64>,
    s_col: Vec<f64>,
    sum: Vec<f64>,
    flags: Vec<u8>,
    et_tile: Vec<f64>,
    eb_tile: Vec<f64>,
    p_row: Vec<f64>,
    nd: NdPressureScratch,
    w_buf: Vec<f64>,
}

impl VvelPressureScratch {
    fn new(nlev: usize, tile_w: usize, p_nlev: usize, has_nd: bool, has_ps_1d: bool) -> Self {
        Self {
            s_tile: vec![0.0; (nlev + 1) * tile_w],
            s_col: vec![0.0; nlev + 1],
            sum: vec![0.0; tile_w],
            flags: vec![0; tile_w],
            et_tile: vec![0.0; if has_ps_1d { tile_w } else { 0 }],
            eb_tile: vec![0.0; if has_ps_1d { tile_w } else { 0 }],
            p_row: vec![0.0; if has_nd { p_nlev * tile_w } else { p_nlev }],
            nd: NdPressureScratch::new(nlev),
            w_buf: vec![0.0; nlev],
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn vertical_velocity_strided_core(
    div: FloatSlice<'_>,
    is_f32_out: bool,
    u_grad_lnps: Option<FloatSlice<'_>>,
    fused: Option<FusedUGradErased<'_>>,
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
    if let Some(f) = fused {
        validate_fused_ugrad(
            f,
            u_grad_lnps.is_some(),
            matches!(coord, VerticalCoordErased::Hybrid { .. }),
            total,
            ncol,
        )?;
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
            let mut out = FloatOutBuf::zeros(ncol * out_nlev, is_f32_out);
            let skipna = config.skipna;
            let has_ug = u_grad_lnps.is_some() || fused.is_some();
            let top_pressure = thermo.top_pressure();
            let top_half_idx = if hyb.reversed { nlev } else { 0 };
            let has_zero_top = ps
                .iter()
                .any(|&p| ak[top_half_idx] + bk[top_half_idx] * p <= top_pressure);
            let mut vc = Vec::with_capacity(nlev);
            if hyb.reversed {
                for k in 0..nlev {
                    vc.push(ak[k] * bk[k + 1] - ak[k + 1] * bk[k]);
                }
            } else {
                for k in 0..nlev {
                    vc.push(ak[k + 1] * bk[k] - ak[k] * bk[k + 1]);
                }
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
                    let has_t = temperature.is_some();
                    let top_k = if hyb.reversed { nlev - 1 } else { 0 };
                    let bot_k = if hyb.reversed { 0 } else { nlev - 1 };
                    for step in 0..=nlev {
                        let kh_glob = if hyb.reversed { nlev - step } else { step };
                        let s_kh = skipna_half_s_eff(s_col, step, nlev, true, skipna);
                        let ug_h = if !has_ug || step == 0 {
                            0.0
                        } else if step == nlev {
                            ug_at(bot_k)
                        } else {
                            0.5 * (ug_at(kh_glob - 1) + ug_at(kh_glob))
                        };
                        let t_h = if !has_t {
                            0.0
                        } else if step == 0 {
                            t_at(top_k)
                        } else if step == nlev {
                            t_at(bot_k)
                        } else {
                            half_level_avg(t_at(kh_glob - 1), t_at(kh_glob), skipna)
                        };
                        let q_kh = if step == 0 {
                            q_at(top_k)
                        } else if step == nlev {
                            q_at(bot_k)
                        } else {
                            match (q_at(kh_glob - 1), q_at(kh_glob)) {
                                (Some(qa), Some(qb)) => Some(half_level_avg(qa, qb, skipna)),
                                _ => None,
                            }
                        };
                        let val = eval_hybrid_half_val(
                            &hyb, config, kh_glob, ps_j, s_kh, ug_h, dps_dt, t_h, q_kh, thermo,
                        );
                        out_at(kh_glob, val);
                    }
                    return;
                }
                let dps_dt = if config.output == VerticalVelocityOutput::SigmaDot {
                    dlnps_dt.map_or(-s_col[nlev], |dt| ps_j * dt[j])
                } else {
                    0.0
                };
                for step in 0..nlev {
                    let k = if hyb.reversed { nlev - 1 - step } else { step };
                    let s_top = skipna_s_eff(s_col[step], s_col[step + 1], skipna);
                    let val = eval_hybrid_full_val(
                        &hyb,
                        vc[k],
                        has_zero_top,
                        config,
                        k,
                        ps_j,
                        s_top,
                        s_col[step + 1],
                        div_at(k),
                        ug_at(k),
                        dps_dt,
                        t_at(k),
                        q_at(k),
                        thermo,
                    );
                    out_at(k, val);
                }
            };

            let ug_val = |idx: usize, j: usize| -> f64 {
                match (fused, u_grad_lnps) {
                    (Some(f), _) => f.u.get_f64(idx) * f.gx[j] + f.v.get_f64(idx) * f.gy[j],
                    (None, Some(ug)) => ug.get_f64(idx),
                    (None, None) => 0.0,
                }
            };
            let tile_w = fullpos_core::runtime_config::strided_tile_cols().max(1);
            // Column `c` of plane `o` (`n_inner == 1`: one plane holding all `ncol` columns).
            let col_plane = if n_inner == 1 { ncol } else { n_inner };
            let in_idx = |o: usize, k: usize, c: usize| {
                if n_inner == 1 {
                    c * nlev + k
                } else {
                    (o * nlev + k) * n_inner + c
                }
            };
            let col_global = |o: usize, c: usize| if n_inner == 1 { c } else { o * n_inner + c };

            // Per-tile top-down continuity integral (`column_cumsum` half-level semantics) and
            // column evaluation, entirely within a `(nlev + 1) x tile_w` f64 scratch.
            let run_tile = |sc: &mut VvelTileScratch,
                            o: usize,
                            c0: usize,
                            tw: usize,
                            put: &mut dyn FnMut(usize, usize, f64)| {
                sc.sum[..tw].fill(0.0);
                sc.flags[..tw].fill(0);
                sc.s_tile[..tw].fill(0.0);
                for step in 0..nlev {
                    let k = if hyb.reversed { nlev - 1 - step } else { step };
                    let da_k = hyb.da[k];
                    let db_k = hyb.db[k];
                    for lj in 0..tw {
                        let c = c0 + lj;
                        let j = col_global(o, c);
                        let ps_j = ps[j];
                        let dp_k = da_k + db_k * ps_j;
                        let idx = in_idx(o, k, c);
                        let d = div.get_f64(idx);
                        let eff = if has_ug {
                            d + (db_k / dp_k) * ps_j * ug_val(idx, j)
                        } else {
                            d
                        };
                        sc.s_tile[(step + 1) * tw + lj] = step_cumsum_state(
                            eff,
                            dp_k,
                            skipna,
                            false,
                            rg,
                            &mut sc.sum[lj],
                            &mut sc.flags[lj],
                        );
                    }
                }
                for lj in 0..tw {
                    let c = c0 + lj;
                    let j = col_global(o, c);
                    for kh in 0..=nlev {
                        sc.s_col[kh] = sc.s_tile[kh * tw + lj];
                    }
                    let div_at = |k: usize| div.get_f64(in_idx(o, k, c));
                    let ug_at = |k: usize| ug_val(in_idx(o, k, c), j);
                    let t_at = |k: usize| temperature.map_or(0.0, |t| t.get_f64(in_idx(o, k, c)));
                    let q_at = |k: usize| specific_humidity.map(|q| q.get_f64(in_idx(o, k, c)));
                    eval_col(j, &sc.s_col, &div_at, &ug_at, &t_at, &q_at, &mut |k, v| {
                        put(k, lj, v);
                    });
                }
            };
            let make_scratch = || VvelTileScratch::new(nlev, tile_w);
            let parallel = should_parallelize(ncol * nlev);

            if n_inner == 1 {
                // Output columns are contiguous (`[col][level]`): tiles write straight into `out`.
                let chunk_elems = tile_w * out_nlev;
                let run_chunk =
                    |sc: &mut VvelTileScratch, t: usize, mut chunk: FloatOutSlice<'_>| {
                        let c0 = t * tile_w;
                        let tw = chunk_len(&chunk) / out_nlev;
                        run_tile(sc, 0, c0, tw, &mut |k, lj, v| {
                            out_set_f64(&mut chunk, lj * out_nlev + k, v);
                        });
                    };
                match &mut out {
                    FloatOutBuf::F32(v) => {
                        par_chunks_mut_with_scratch(
                            v,
                            chunk_elems,
                            parallel,
                            make_scratch,
                            |start, c, sc| {
                                run_chunk(sc, start / chunk_elems, FloatOutSlice::F32(c))
                            },
                        );
                    }
                    FloatOutBuf::F64(v) => {
                        par_chunks_mut_with_scratch(
                            v,
                            chunk_elems,
                            parallel,
                            make_scratch,
                            |start, c, sc| {
                                run_chunk(sc, start / chunk_elems, FloatOutSlice::F64(c))
                            },
                        );
                    }
                }
            } else {
                let _ = col_plane;
                dispatch_strided_out_tiles(
                    &mut out,
                    n_outer,
                    out_nlev,
                    n_inner,
                    tile_w,
                    parallel,
                    make_scratch,
                    |sc, o, c0, tw, out_rows| {
                        run_tile(sc, o, c0, tw, &mut |k, lj, v| {
                            out_set_f64(&mut out_rows[k], lj, v);
                        });
                        Ok(())
                    },
                )?;
            }
            Ok(out)
        }

        VerticalCoordErased::HalfPressures { p_half, is_1d, ps }
        | VerticalCoordErased::FullPressures {
            p_full: p_half,
            is_1d,
            ps,
        } => {
            #[derive(Clone, Copy)]
            enum PressureOutput<'a> {
                Omega,
                W {
                    temperature: FloatSlice<'a>,
                    specific_humidity: Option<FloatSlice<'a>>,
                },
            }
            let p_output = match config.output {
                VerticalVelocityOutput::Omega => PressureOutput::Omega,
                VerticalVelocityOutput::W => PressureOutput::W {
                    temperature: temperature.ok_or_else(|| {
                        FullposError::InvalidArgument(
                            "temperature is required when output='w'".to_string(),
                        )
                    })?,
                    specific_humidity,
                },
                VerticalVelocityOutput::SigmaDot => {
                    return Err(FullposError::InvalidArgument(
                        "output='sigma_dot' requires hybrid/sigma coordinates".to_string(),
                    ));
                }
            };
            let is_full = matches!(coord, VerticalCoordErased::FullPressures { .. });
            if let Some(ps_s) = ps {
                validate_surface_pressures(ps_s, ncol)?;
            }
            let p_nlev = nlev + usize::from(!is_full);
            if !is_1d && p_half.len() != ncol * p_nlev {
                return Err(FullposError::DimensionMismatch {
                    expected: format!("N-D pressure len {}", ncol * p_nlev),
                    actual: p_half.len().to_string(),
                });
            }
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

            let mut out = FloatOutBuf::zeros(ncol * out_nlev, is_f32_out);
            let skipna = config.skipna;
            let tile_w = fullpos_core::runtime_config::strided_tile_cols().max(1);
            let parallel = should_parallelize(ncol * nlev);
            let has_nd = !is_1d;
            let has_ps_1d = is_1d && ps.is_some();
            let make_scratch = || VvelPressureScratch::new(nlev, tile_w, p_nlev, has_nd, has_ps_1d);

            let eval_pressure_col =
                |s_col: &[f64],
                 p_col: &[f64],
                 nd: &NdPressureScratch,
                 nd_reversed: bool,
                 o: usize,
                 c: usize,
                 out_at: &mut dyn FnMut(usize, f64)| {
                    let col_idx = |k: usize| {
                        if n_inner == 1 {
                            c * nlev + k
                        } else {
                            (o * nlev + k) * n_inner + c
                        }
                    };
                    let get_p_full = |k: usize| -> f64 {
                        if let Some(ref p1d) = p1d_opt {
                            pressure_1d_full_p(p1d, k)
                        } else if is_full {
                            p_col[k]
                        } else {
                            0.5 * (p_col[k] + p_col[k + 1])
                        }
                    };
                    let get_p_half = |kh: usize| -> f64 {
                        if let Some(ref p1d) = p1d_opt {
                            pressure_1d_half_p(p1d, kh)
                        } else if is_full {
                            nd_full_half_p(nd, nd_reversed, kh, nlev)
                        } else {
                            p_col[kh]
                        }
                    };

                    if config.level_location == LevelLocation::Half {
                        let forward_s = if let Some(ref p1d) = p1d_opt {
                            !p1d.reversed
                        } else {
                            !nd_reversed
                        };
                        match p_output {
                            PressureOutput::Omega => {
                                for kh in 0..=nlev {
                                    let s_kh =
                                        skipna_half_s_eff(s_col, kh, nlev, forward_s, skipna);
                                    out_at(kh, -s_kh);
                                }
                            }
                            PressureOutput::W {
                                temperature: t_arr,
                                specific_humidity: q_opt,
                            } => {
                                for kh in 0..=nlev {
                                    let s_kh =
                                        skipna_half_s_eff(s_col, kh, nlev, forward_s, skipna);
                                    let om = -s_kh;
                                    let p_h = get_p_half(kh);
                                    let tk = if kh == 0 {
                                        t_arr.get_f64(col_idx(0))
                                    } else if kh == nlev {
                                        t_arr.get_f64(col_idx(nlev - 1))
                                    } else {
                                        half_level_avg(
                                            t_arr.get_f64(col_idx(kh - 1)),
                                            t_arr.get_f64(col_idx(kh)),
                                            skipna,
                                        )
                                    };
                                    let qk = q_opt.map(|q| {
                                        if kh == 0 {
                                            q.get_f64(col_idx(0))
                                        } else if kh == nlev {
                                            q.get_f64(col_idx(nlev - 1))
                                        } else {
                                            half_level_avg(
                                                q.get_f64(col_idx(kh - 1)),
                                                q.get_f64(col_idx(kh)),
                                                skipna,
                                            )
                                        }
                                    });
                                    out_at(kh, omega_to_w(om, p_h, tk, qk, thermo));
                                }
                            }
                        }
                    } else {
                        let forward_s = if let Some(ref p1d) = p1d_opt {
                            !p1d.reversed
                        } else {
                            !nd_reversed
                        };
                        for k in 0..nlev {
                            let (s_top, s_cur) = if forward_s {
                                (s_col[k], s_col[k + 1])
                            } else {
                                (s_col[k + 1], s_col[k])
                            };
                            let s_top_eff = skipna_s_eff(s_top, s_cur, skipna);
                            let om = -0.5 * (s_top_eff + s_cur);
                            let val = match p_output {
                                PressureOutput::Omega => om,
                                PressureOutput::W {
                                    temperature: t_arr,
                                    specific_humidity: q_opt,
                                } => {
                                    let pk = get_p_full(k);
                                    let tk = t_arr.get_f64(col_idx(k));
                                    let qk = q_opt.map(|q| q.get_f64(col_idx(k)));
                                    omega_to_w(om, pk, tk, qk, thermo)
                                }
                            };
                            out_at(k, val);
                        }
                    }
                };

            if n_inner == 1 {
                let run_flat_chunk = |sc: &mut VvelPressureScratch,
                                      t: usize,
                                      mut chunk: FloatOutSlice<'_>|
                 -> Result<()> {
                    let c0 = t * tile_w;
                    let tw = chunk_len(&chunk) / out_nlev;
                    for lj in 0..tw {
                        let j = c0 + lj;
                        let mut p_col_len = 0_usize;
                        let mut nd_reversed = false;
                        if let Some(ref p1d) = p1d_opt {
                            let forward = !p1d.reversed;
                            let ps_j = ps.map(|s| s[j]);
                            let weights: &[f64] = if let Some(p_s) = ps_j {
                                if compute_pressure_weights_inplace(
                                    &p1d.p_lo,
                                    &p1d.p_hi,
                                    is_full,
                                    BoundSpec::None,
                                    BoundSpec::None,
                                    Some(p_s),
                                    j,
                                    &mut sc.w_buf,
                                )
                                .is_none()
                                {
                                    for k in 0..out_nlev {
                                        out_set_f64(&mut chunk, lj * out_nlev + k, f64::NAN);
                                    }
                                    continue;
                                }
                                &sc.w_buf
                            } else {
                                &p1d.dp
                            };
                            let mut sum = 0.0_f64;
                            let mut flags = 0_u8;
                            sc.s_col[boundary_zero_index(forward, nlev)] = 0.0;
                            for_each_cumsum_k(nlev, forward, |k| {
                                let val = step_cumsum_state(
                                    div.get_f64(j * nlev + k),
                                    weights[k],
                                    skipna,
                                    false,
                                    rg,
                                    &mut sum,
                                    &mut flags,
                                );
                                sc.s_col[write_half_step_index(forward, k)] = val;
                            });
                        } else {
                            p_col_len = p_nlev;
                            for lp in 0..p_nlev {
                                sc.p_row[lp] = p_half.get_f64(j * p_nlev + lp);
                            }
                            let p_col = &sc.p_row[..p_nlev];
                            let status = if is_full {
                                prepare_nd_full_col(p_col, nlev, skipna, &mut sc.nd)?
                            } else {
                                prepare_nd_half_col(p_col, nlev, skipna, &mut sc.nd)?
                            };
                            let reversed = match status {
                                NdColStatus::AllMasked => {
                                    for k in 0..out_nlev {
                                        out_set_f64(&mut chunk, lj * out_nlev + k, f64::NAN);
                                    }
                                    continue;
                                }
                                NdColStatus::AllValid { reversed }
                                | NdColStatus::HasMaskedLayers { reversed } => reversed,
                            };
                            nd_reversed = reversed;
                            let ps_j = ps.map(|s| s[j]);
                            let weights: &[f64] = if let Some(p_s) = ps_j {
                                if compute_pressure_weights_inplace(
                                    &sc.nd.p_lo,
                                    &sc.nd.p_hi,
                                    is_full,
                                    BoundSpec::None,
                                    BoundSpec::None,
                                    Some(p_s),
                                    j,
                                    &mut sc.w_buf,
                                )
                                .is_none()
                                {
                                    for k in 0..out_nlev {
                                        out_set_f64(&mut chunk, lj * out_nlev + k, f64::NAN);
                                    }
                                    continue;
                                }
                                &sc.w_buf
                            } else {
                                &sc.nd.dp
                            };
                            let forward = !reversed;
                            let mut sum = 0.0_f64;
                            let mut flags = 0_u8;
                            sc.s_col[boundary_zero_index(forward, nlev)] = 0.0;
                            for_each_cumsum_k(nlev, forward, |k| {
                                let val = step_cumsum_state(
                                    div.get_f64(j * nlev + k),
                                    weights[k],
                                    skipna,
                                    false,
                                    rg,
                                    &mut sum,
                                    &mut flags,
                                );
                                sc.s_col[write_half_step_index(forward, k)] = val;
                            });
                        }
                        eval_pressure_col(
                            &sc.s_col,
                            &sc.p_row[..p_col_len],
                            &sc.nd,
                            nd_reversed,
                            0,
                            j,
                            &mut |k, v| out_set_f64(&mut chunk, lj * out_nlev + k, v),
                        );
                    }
                    Ok(())
                };
                let chunk_elems = tile_w * out_nlev;
                match &mut out {
                    FloatOutBuf::F32(v) => {
                        try_par_chunks_mut_with_scratch(
                            v,
                            chunk_elems,
                            parallel,
                            make_scratch,
                            |start, c, sc| {
                                run_flat_chunk(sc, start / chunk_elems, FloatOutSlice::F32(c))
                            },
                        )?;
                    }
                    FloatOutBuf::F64(v) => {
                        try_par_chunks_mut_with_scratch(
                            v,
                            chunk_elems,
                            parallel,
                            make_scratch,
                            |start, c, sc| {
                                run_flat_chunk(sc, start / chunk_elems, FloatOutSlice::F64(c))
                            },
                        )?;
                    }
                }
            } else {
                dispatch_strided_out_tiles(
                    &mut out,
                    n_outer,
                    out_nlev,
                    n_inner,
                    tile_w,
                    parallel,
                    make_scratch,
                    |sc, o, c0, tw, out_rows| {
                        let v_base = o * nlev * n_inner + c0;
                        if let Some(ref p1d) = p1d_opt {
                            let forward = !p1d.reversed;
                            sc.sum[..tw].fill(0.0);
                            sc.flags[..tw].fill(0);
                            if let Some(ps_s) = ps {
                                let col_top = if !p1d.reversed {
                                    p1d.p_lo[0]
                                } else {
                                    p1d.p_lo[nlev - 1]
                                };
                                let col_bot = if !p1d.reversed {
                                    p1d.p_hi[nlev - 1]
                                } else {
                                    p1d.p_hi[0]
                                };
                                for lj in 0..tw {
                                    let j = o * n_inner + c0 + lj;
                                    if let Some((et, eb, _)) = resolve_col_bounds(
                                        col_top,
                                        col_bot,
                                        BoundSpec::None,
                                        BoundSpec::None,
                                        Some(ps_s[j]),
                                        is_full,
                                        j,
                                    ) {
                                        sc.et_tile[lj] = et;
                                        sc.eb_tile[lj] = eb;
                                    } else {
                                        sc.flags[lj] |= FLAG_COL_INVALID;
                                    }
                                }
                            }
                            let k0 = boundary_zero_index(forward, nlev);
                            for lj in 0..tw {
                                sc.s_tile[k0 * tw + lj] = if (sc.flags[lj] & FLAG_COL_INVALID) != 0
                                {
                                    f64::NAN
                                } else {
                                    0.0
                                };
                            }
                            let bottom_k = if !p1d.reversed { nlev - 1 } else { 0 };
                            for_each_cumsum_k(nlev, forward, |k| {
                                let lo = p1d.p_lo[k];
                                let hi = p1d.p_hi[k];
                                let kh = write_half_step_index(forward, k);
                                for lj in 0..tw {
                                    let w = if let Some(ps_s) = ps {
                                        let effective_hi = if is_full && k == bottom_k {
                                            let p_s = ps_s[o * n_inner + c0 + lj];
                                            if p_s > hi {
                                                p_s
                                            } else {
                                                hi
                                            }
                                        } else {
                                            hi
                                        };
                                        layer_overlap(
                                            lo,
                                            effective_hi,
                                            sc.et_tile[lj],
                                            sc.eb_tile[lj],
                                        )
                                    } else {
                                        p1d.dp[k]
                                    };
                                    sc.s_tile[kh * tw + lj] = step_cumsum_state(
                                        div.get_f64(v_base + k * n_inner + lj),
                                        w,
                                        skipna,
                                        false,
                                        rg,
                                        &mut sc.sum[lj],
                                        &mut sc.flags[lj],
                                    );
                                }
                            });
                            if config.level_location == LevelLocation::Half {
                                let forward_s = !p1d.reversed;
                                for kh in 0..=nlev {
                                    let dst = &mut out_rows[kh];
                                    let kh_next = if forward_s {
                                        (kh + 1).min(nlev)
                                    } else {
                                        kh.saturating_sub(1)
                                    };
                                    match p_output {
                                        PressureOutput::Omega => {
                                            for lj in 0..tw {
                                                let s_val = sc.s_tile[kh * tw + lj];
                                                let s_eff = if skipna
                                                    && s_val.is_nan()
                                                    && kh > 0
                                                    && kh < nlev
                                                    && sc.s_tile[kh_next * tw + lj].is_finite()
                                                {
                                                    0.0
                                                } else {
                                                    s_val
                                                };
                                                out_set_f64(dst, lj, -s_eff);
                                            }
                                        }
                                        PressureOutput::W {
                                            temperature: t_arr,
                                            specific_humidity: q_opt,
                                        } => {
                                            let p_h = pressure_1d_half_p(p1d, kh);
                                            for lj in 0..tw {
                                                let s_val = sc.s_tile[kh * tw + lj];
                                                let s_eff = if skipna
                                                    && s_val.is_nan()
                                                    && kh > 0
                                                    && kh < nlev
                                                    && sc.s_tile[kh_next * tw + lj].is_finite()
                                                {
                                                    0.0
                                                } else {
                                                    s_val
                                                };
                                                let om = -s_eff;
                                                let tk = if kh == 0 {
                                                    t_arr.get_f64(v_base + lj)
                                                } else if kh == nlev {
                                                    t_arr
                                                        .get_f64(v_base + (nlev - 1) * n_inner + lj)
                                                } else {
                                                    half_level_avg(
                                                        t_arr.get_f64(
                                                            v_base + (kh - 1) * n_inner + lj,
                                                        ),
                                                        t_arr.get_f64(v_base + kh * n_inner + lj),
                                                        skipna,
                                                    )
                                                };
                                                let qk = q_opt.map(|q| {
                                                    if kh == 0 {
                                                        q.get_f64(v_base + lj)
                                                    } else if kh == nlev {
                                                        q.get_f64(
                                                            v_base + (nlev - 1) * n_inner + lj,
                                                        )
                                                    } else {
                                                        half_level_avg(
                                                            q.get_f64(
                                                                v_base + (kh - 1) * n_inner + lj,
                                                            ),
                                                            q.get_f64(v_base + kh * n_inner + lj),
                                                            skipna,
                                                        )
                                                    }
                                                });
                                                out_set_f64(
                                                    dst,
                                                    lj,
                                                    omega_to_w(om, p_h, tk, qk, thermo),
                                                );
                                            }
                                        }
                                    }
                                }
                            } else {
                                let forward_s = !p1d.reversed;
                                for k in 0..nlev {
                                    let dst = &mut out_rows[k];
                                    let pk = pressure_1d_full_p(p1d, k);
                                    for lj in 0..tw {
                                        let (s_top, s_cur) = if forward_s {
                                            (sc.s_tile[k * tw + lj], sc.s_tile[(k + 1) * tw + lj])
                                        } else {
                                            (sc.s_tile[(k + 1) * tw + lj], sc.s_tile[k * tw + lj])
                                        };
                                        let s_top_eff = skipna_s_eff(s_top, s_cur, skipna);
                                        let om = -0.5 * (s_top_eff + s_cur);
                                        let val = match p_output {
                                            PressureOutput::Omega => om,
                                            PressureOutput::W {
                                                temperature: t_arr,
                                                specific_humidity: q_opt,
                                            } => {
                                                let tk = t_arr.get_f64(v_base + k * n_inner + lj);
                                                let qk = q_opt
                                                    .map(|q| q.get_f64(v_base + k * n_inner + lj));
                                                omega_to_w(om, pk, tk, qk, thermo)
                                            }
                                        };
                                        out_set_f64(dst, lj, val);
                                    }
                                }
                            }
                        } else {
                            p_half.gather_nd_tile(o, c0, tw, p_nlev, n_inner, &mut sc.p_row);
                            for lj in 0..tw {
                                let c = c0 + lj;
                                let j = o * n_inner + c;
                                let p_col = &sc.p_row[lj * p_nlev..(lj + 1) * p_nlev];
                                let status = if is_full {
                                    prepare_nd_full_col(p_col, nlev, skipna, &mut sc.nd)?
                                } else {
                                    prepare_nd_half_col(p_col, nlev, skipna, &mut sc.nd)?
                                };
                                let reversed = match status {
                                    NdColStatus::AllMasked => {
                                        for k in 0..out_nlev {
                                            out_set_f64(&mut out_rows[k], lj, f64::NAN);
                                        }
                                        continue;
                                    }
                                    NdColStatus::AllValid { reversed }
                                    | NdColStatus::HasMaskedLayers { reversed } => reversed,
                                };
                                let ps_j = ps.map(|s| s[j]);
                                let weights: &[f64] = if let Some(p_s) = ps_j {
                                    if compute_pressure_weights_inplace(
                                        &sc.nd.p_lo,
                                        &sc.nd.p_hi,
                                        is_full,
                                        BoundSpec::None,
                                        BoundSpec::None,
                                        Some(p_s),
                                        j,
                                        &mut sc.w_buf,
                                    )
                                    .is_none()
                                    {
                                        for k in 0..out_nlev {
                                            out_set_f64(&mut out_rows[k], lj, f64::NAN);
                                        }
                                        continue;
                                    }
                                    &sc.w_buf
                                } else {
                                    &sc.nd.dp
                                };
                                let forward = !reversed;
                                let mut sum = 0.0_f64;
                                let mut flags = 0_u8;
                                sc.s_col[boundary_zero_index(forward, nlev)] = 0.0;
                                for_each_cumsum_k(nlev, forward, |k| {
                                    let val = step_cumsum_state(
                                        div.get_f64(v_base + k * n_inner + lj),
                                        weights[k],
                                        skipna,
                                        false,
                                        rg,
                                        &mut sum,
                                        &mut flags,
                                    );
                                    sc.s_col[write_half_step_index(forward, k)] = val;
                                });
                                eval_pressure_col(
                                    &sc.s_col,
                                    p_col,
                                    &sc.nd,
                                    reversed,
                                    o,
                                    c,
                                    &mut |k, v| {
                                        out_set_f64(&mut out_rows[k], lj, v);
                                    },
                                );
                            }
                        }
                        Ok(())
                    },
                )?;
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
    prev_q: Option<Vec<f64>>,
    has_ug: OptionalPresenceLock,
    has_q: OptionalPresenceLock,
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
        let top_half_idx = if hyb.reversed { nlev } else { 0 };
        let has_zero_top = ps.iter().any(|&p| {
            ak[top_half_idx] + bk[top_half_idx] * p <= constants.effective_top_pressure()
        });
        let mut vc = Vec::with_capacity(nlev);
        if hyb.reversed {
            for k in 0..nlev {
                vc.push(ak[k] * bk[k + 1] - ak[k + 1] * bk[k]);
            }
        } else {
            for k in 0..nlev {
                vc.push(ak[k + 1] * bk[k] - ak[k] * bk[k + 1]);
            }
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
            prev_q: None,
            has_ug: OptionalPresenceLock::new(),
            has_q: OptionalPresenceLock::new(),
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
            prev_q: None,
            has_ug: OptionalPresenceLock::new(),
            has_q: OptionalPresenceLock::new(),
            consumed: false,
        })
    }

    /// Record input precision (`f32` vs `f64`) used by `StreamingAccumulator::estimate_memory_bytes`.
    pub fn with_input_is_f32(mut self, input_is_f32: bool) -> Self {
        self.input_is_f32 = input_is_f32;
        self
    }

    /// Update input precision (`f32` vs `f64`) used by `StreamingAccumulator::estimate_memory_bytes`.
    pub fn set_input_is_f32(&mut self, input_is_f32: bool) {
        self.input_is_f32 = input_is_f32;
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
            + self.prev_q.as_ref().map_or(0, |v| v.len())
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
        if self.hyb.is_some() && self.config.level_location == LevelLocation::Half {
            reset_vec_with(&mut self.prev_ug, ncol, 0.0);
        }
        if self.config.level_location == LevelLocation::Half
            && self.config.output == VerticalVelocityOutput::W
        {
            reset_vec_with(&mut self.prev_t, ncol, 0.0);
        }
        if let Some(ref mut pq) = self.prev_q {
            reset_vec_with(pq, ncol, 0.0);
        }
        self.has_ug.reset();
        self.has_q.reset();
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
        let ug_src = match u_grad_lnps_chunk {
            Some(ug) => UgSource::Precomputed(FloatSlice::from_slice(ug)),
            None => UgSource::None,
        };
        self.update_chunk_dispatch(
            div_chunk,
            ug_src,
            temperature_chunk,
            specific_humidity_chunk,
            chunk_levels,
            k_start,
            k_stop,
        )
    }

    /// Process a contiguous top-down vertical chunk with fused `u . grad(ln ps)` evaluation.
    #[allow(clippy::too_many_arguments, private_bounds)]
    pub fn update_chunk_fused<T: ZeroAllocFloat>(
        &mut self,
        div_chunk: &[T],
        fused: FusedUGradLnps<'_, T>,
        temperature_chunk: Option<&[T]>,
        specific_humidity_chunk: Option<&[T]>,
        chunk_levels: usize,
        k_start: Option<usize>,
        k_stop: Option<usize>,
    ) -> Result<Vec<T>> {
        let ug_src = UgSource::Fused(FusedUGradErased {
            u: FloatSlice::from_slice(fused.u),
            v: FloatSlice::from_slice(fused.v),
            gx: fused.grad_lnps_x,
            gy: fused.grad_lnps_y,
        });
        self.update_chunk_dispatch(
            div_chunk,
            ug_src,
            temperature_chunk,
            specific_humidity_chunk,
            chunk_levels,
            k_start,
            k_stop,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn update_chunk_dispatch<T: ZeroAllocFloat>(
        &mut self,
        div_chunk: &[T],
        ug_src: UgSource<'_>,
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
        match ug_src {
            UgSource::None => {}
            UgSource::Precomputed(ug) => {
                if ug.len() != expected_in {
                    return Err(FullposError::DimensionMismatch {
                        expected: format!("u_grad_lnps_chunk len {expected_in}"),
                        actual: ug.len().to_string(),
                    });
                }
            }
            UgSource::Fused(f) => {
                validate_fused_ugrad(f, false, self.hyb.is_some(), expected_in, ncol)?;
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
        let has_ug = !matches!(ug_src, UgSource::None);
        self.has_ug.validate(
            has_ug,
            "u_grad_lnps_chunk",
            "StreamingVerticalVelocityState",
        )?;
        let has_q = specific_humidity_chunk.is_some();
        if self.config.output == VerticalVelocityOutput::W {
            self.has_q.validate(
                has_q,
                "specific_humidity_chunk",
                "StreamingVerticalVelocityState",
            )?;
        }

        let (ks, ke) = self
            .cumsum
            .resolve_chunk_bounds(chunk_levels, k_start, k_stop)?;
        let is_first_chunk = self.cumsum.steps_done() == 0;
        let tile_w = fullpos_core::runtime_config::stream_tile_cols().max(1);

        let div_in = FloatSlice::from_slice(div_chunk);
        let t_in = temperature_chunk.map(FloatSlice::from_slice);
        let q_in = specific_humidity_chunk.map(FloatSlice::from_slice);

        let out_buf = self.update_chunk_inner(
            div_in,
            ug_src,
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
            TypeId::of::<T>() == TypeId::of::<f32>(),
        )?;
        self.has_ug.commit(has_ug);
        if self.config.output == VerticalVelocityOutput::W {
            self.has_q.commit(has_q);
        }

        out_buf.into_vec()
    }

    #[allow(clippy::too_many_arguments)]
    fn update_chunk_inner(
        &mut self,
        div_in: FloatSlice<'_>,
        ug_in: UgSource<'_>,
        t_in: Option<FloatSlice<'_>>,
        q_in: Option<FloatSlice<'_>>,
        ks: usize,
        ke: usize,
        chunk_levels: usize,
        is_first_chunk: bool,
        ncol: usize,
        n_outer: usize,
        n_inner: usize,
        tile_w: usize,
        out_is_f32: bool,
    ) -> Result<FloatOutBuf> {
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
            self.build_eff_div_chunk(div_in, ug_in, ks, chunk_levels, n_outer, n_inner, tile_w)?;

        // Advance StreamingColumnCumsumState (returns half-level S_chunk!)
        let s_half_chunk =
            self.cumsum
                .update_chunk(&eff_div_chunk, chunk_levels, Some(ks), Some(ke))?;
        let is_last_chunk = self.cumsum.steps_done() == self.cumsum.nlev();
        let s_chunk_nlev = chunk_levels + usize::from(is_first_chunk);
        let out_chunk_nlev = chunk_levels
            + usize::from(self.config.level_location == LevelLocation::Half && is_last_chunk);
        let mut out = FloatOutBuf::zeros(ncol * out_chunk_nlev, out_is_f32);

        if ncol == 0 {
            return Ok(out);
        }

        let thermo = self.constants.into_effective_custom()?;
        if self.config.level_location == LevelLocation::Half
            && self.config.output == VerticalVelocityOutput::W
            && q_in.is_some()
            && self.prev_q.is_none()
        {
            self.prev_q = Some(vec![0.0_f64; ncol]);
        }
        let mut empty_q = [];
        let prev_q_slice: &mut [f64] = if q_in.is_some() {
            self.prev_q.as_deref_mut().unwrap_or(&mut empty_q)
        } else {
            &mut empty_q
        };

        if let Some(ref hyb) = self.hyb {
            let ps_s = self.ps.as_ref().ok_or_else(|| {
                FullposError::InvalidArgument(
                    "StreamingVerticalVelocityState: missing surface pressure for hybrid mode"
                        .to_string(),
                )
            })?;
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
                prev_q_slice,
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
            )?;
        } else {
            let p1d = self.p1d.as_ref().ok_or_else(|| {
                FullposError::InvalidArgument(
                    "StreamingVerticalVelocityState: missing 1D pressure metadata".to_string(),
                )
            })?;
            emit_pressure_chunk_impl(
                p1d,
                self.config,
                &mut self.prev_s,
                &mut self.prev_t,
                prev_q_slice,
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
            )?;
        }

        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(never)]
    fn build_eff_div_chunk(
        &self,
        div_in: FloatSlice<'_>,
        ug_in: UgSource<'_>,
        ks: usize,
        chunk_levels: usize,
        n_outer: usize,
        n_inner: usize,
        tile_w: usize,
    ) -> Result<Vec<f64>> {
        let expected_in = div_in.len();
        if expected_in == 0 {
            return Ok(Vec::new());
        }
        let par = should_parallelize(expected_in);
        let mut buf = vec![0.0_f64; expected_in];
        let active_ug = match ug_in {
            UgSource::None => None,
            UgSource::Precomputed(ug) => Some(ActiveUgSource::Precomputed(ug)),
            UgSource::Fused(f) => Some(ActiveUgSource::Fused(f)),
        };
        if let (Some(hyb), Some(ug)) = (&self.hyb, active_ug) {
            let ps_s = self.ps.as_ref().ok_or_else(|| {
                FullposError::InvalidArgument(
                    "StreamingVerticalVelocityState: missing surface pressure for hybrid mode"
                        .to_string(),
                )
            })?;
            if n_inner == 1 {
                let tile_elems = tile_w * chunk_levels;
                par_chunks_mut(&mut buf, tile_elems, par, |start, dst_tile| {
                    let t_idx = start / tile_elems;
                    let col_start = t_idx * tile_w;
                    let col_end = (col_start + tile_w).min(ps_s.len());
                    run_flat_eff_tile(
                        hyb,
                        ks,
                        chunk_levels,
                        col_start,
                        dst_tile,
                        div_in,
                        ug,
                        &ps_s[col_start..col_end],
                    );
                });
            } else {
                let (mut flat_tiles, tiles_per_row) = collect_strided_slice_tiles_mut(
                    &mut buf,
                    n_outer,
                    chunk_levels,
                    n_inner,
                    tile_w,
                )?;
                par_chunks_mut(&mut flat_tiles, chunk_levels, par, |start, rows| {
                    run_strided_eff_tile(
                        start / chunk_levels,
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
        } else {
            match div_in {
                FloatSlice::F64(s) => {
                    if par {
                        par_chunks_mut(&mut buf, tile_w, true, |start, dst| {
                            dst.copy_from_slice(&s[start..start + dst.len()]);
                        });
                    } else {
                        buf.copy_from_slice(s);
                    }
                }
                FloatSlice::F32(s) => {
                    par_chunks_mut(&mut buf, tile_w, par, |start, dst| {
                        widen_f32_tile(dst, &s[start..start + dst.len()]);
                    });
                }
            }
        }
        Ok(buf)
    }

    /// Return finalized 2D surface mass-divergence tendency `-S_bot` (`dps_dt` [Pa s-1])
    /// accumulated across the column.
    pub fn finalize_surface_pressure_tendency(&self) -> Result<Vec<f64>> {
        ensure_not_consumed(self.consumed)?;
        let tot = self.cumsum.finalize::<f64>()?;
        Ok(tot.into_iter().map(|s| -s).collect())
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
            drop(std::mem::take(&mut self.prev_q));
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
        self.finalize_surface_pressure_tendency()
    }

    fn finalize_with_consume(&mut self, consume: bool) -> Result<Self::Output> {
        self.finalize_surface_pressure_tendency_with_consume(consume)
    }
}

fn collect_flat_out_tiles_mut(out: &mut FloatOutBuf, tile_elems: usize) -> Vec<FloatOutSlice<'_>> {
    match out {
        FloatOutBuf::F32(buf) => buf.chunks_mut(tile_elems).map(FloatOutSlice::F32).collect(),
        FloatOutBuf::F64(buf) => buf.chunks_mut(tile_elems).map(FloatOutSlice::F64).collect(),
    }
}

#[inline(never)]
fn widen_f32_tile(dst: &mut [f64], src: &[f32]) {
    for (d, &v) in dst.iter_mut().zip(src.iter()) {
        *d = f64::from(v);
    }
}

#[derive(Clone, Copy)]
enum ActiveUgSource<'a> {
    Precomputed(FloatSlice<'a>),
    Fused(FusedUGradErased<'a>),
}

#[inline(always)]
fn eval_active_ug_row<'a>(
    ug_in: ActiveUgSource<'a>,
    in_off: usize,
    len: usize,
    col_start: usize,
    stride: usize,
    s_u: &'a mut RowBuf,
    s_v: &'a mut RowBuf,
    out_buf: &'a mut RowBuf,
) -> &'a [f64] {
    match ug_in {
        ActiveUgSource::Precomputed(ug) => ug.read_slice_f64(in_off, len, out_buf),
        ActiveUgSource::Fused(f) => {
            let u_r = f.u.read_slice_f64(in_off, len, s_u);
            let v_r = f.v.read_slice_f64(in_off, len, s_v);
            let dst = out_buf.as_mut_slice(len);
            if stride == 0 {
                let gx_j = f.gx[col_start];
                let gy_j = f.gy[col_start];
                for k in 0..len {
                    dst[k] = u_r[k] * gx_j + v_r[k] * gy_j;
                }
            } else {
                for lj in 0..len {
                    let j = col_start + lj;
                    dst[lj] = u_r[lj] * f.gx[j] + v_r[lj] * f.gy[j];
                }
            }
            dst
        }
    }
}

#[inline(always)]
fn eval_ug_row<'a>(
    ug_in: UgSource<'a>,
    in_off: usize,
    len: usize,
    col_start: usize,
    stride: usize,
    s_u: &'a mut RowBuf,
    s_v: &'a mut RowBuf,
    out_buf: &'a mut RowBuf,
) -> Option<&'a [f64]> {
    match ug_in {
        UgSource::None => None,
        UgSource::Precomputed(ug) => Some(eval_active_ug_row(
            ActiveUgSource::Precomputed(ug),
            in_off,
            len,
            col_start,
            stride,
            s_u,
            s_v,
            out_buf,
        )),
        UgSource::Fused(f) => Some(eval_active_ug_row(
            ActiveUgSource::Fused(f),
            in_off,
            len,
            col_start,
            stride,
            s_u,
            s_v,
            out_buf,
        )),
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
    div_in: FloatSlice<'_>,
    ug_in: ActiveUgSource<'_>,
    ps_tile: &[f64],
) {
    let mut s_div = RowBuf::new();
    let mut s_u = RowBuf::new();
    let mut s_v = RowBuf::new();
    let mut s_ug = RowBuf::new();
    for (lj, dst_col) in dst_tile.chunks_exact_mut(chunk_levels).enumerate() {
        let j = col_start + lj;
        let ps_j = ps_tile[lj];
        let in_base = j * chunk_levels;
        let div_col = div_in.read_slice_f64(in_base, chunk_levels, &mut s_div);
        let ug_col = eval_active_ug_row(
            ug_in,
            in_base,
            chunk_levels,
            j,
            0,
            &mut s_u,
            &mut s_v,
            &mut s_ug,
        );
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
    rows: &mut [&mut [f64]],
    hyb: &HybridGeom,
    ps_s: &[f64],
    div_in: FloatSlice<'_>,
    ug_in: ActiveUgSource<'_>,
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
    let mut s_u = RowBuf::new();
    let mut s_v = RowBuf::new();
    let mut s_ug = RowBuf::new();
    for (lk, dst_row) in rows.iter_mut().enumerate() {
        let k_glob = ks + lk;
        let da_k = hyb.da[k_glob];
        let db_k = hyb.db[k_glob];
        let row_off = (o * chunk_levels + lk) * n_inner + col_start;
        let div_row = div_in.read_slice_f64(row_off, tile_cols, &mut s_div);
        let ug_row = eval_active_ug_row(
            ug_in,
            row_off,
            tile_cols,
            o * n_inner + col_start,
            1,
            &mut s_u,
            &mut s_v,
            &mut s_ug,
        );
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
    q: Option<&'a mut [f64]>,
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
    prev_q: &'a mut [f64],
    n_outer: usize,
    n_inner: usize,
    tile_w: usize,
) -> Result<Vec<SeamTile<'a>>> {
    let tiles_per_row = if n_inner == 1 {
        prev_s.len().div_ceil(tile_w)
    } else {
        n_outer * n_inner.div_ceil(tile_w)
    };
    let s_tiles = collect_opt_seam_chunks(prev_s, n_outer, n_inner, tile_w, tiles_per_row);
    let ug_tiles = collect_opt_seam_chunks(prev_ug, n_outer, n_inner, tile_w, tiles_per_row);
    let t_tiles = collect_opt_seam_chunks(prev_t, n_outer, n_inner, tile_w, tiles_per_row);
    let q_tiles = collect_opt_seam_chunks(prev_q, n_outer, n_inner, tile_w, tiles_per_row);
    s_tiles
        .into_iter()
        .zip(ug_tiles)
        .zip(t_tiles)
        .zip(q_tiles)
        .map(|(((s, ug), t), q)| {
            let s = s.ok_or_else(|| {
                FullposError::InvalidArgument(
                    "StreamingVerticalVelocityState: missing prev_s seam buffer".to_string(),
                )
            })?;
            Ok(SeamTile { s, ug, t, q })
        })
        .collect()
}

#[inline(always)]
fn half_level_avg(a: f64, b: f64, skipna: bool) -> f64 {
    if !skipna {
        0.5 * (a + b)
    } else {
        match (a.is_finite(), b.is_finite()) {
            (true, true) => 0.5 * (a + b),
            (true, false) => a,
            (false, true) => b,
            (false, false) => f64::NAN,
        }
    }
}

#[inline(always)]
fn pressure_1d_full_p(p1d: &Pressure1DGeom, k: usize) -> f64 {
    p1d.p_full
        .as_deref()
        .map_or_else(|| 0.5 * (p1d.p_lo[k] + p1d.p_hi[k]), |pf| pf[k])
}

#[inline(always)]
fn nd_full_half_p(nd: &NdPressureScratch, reversed: bool, kh: usize, nlev: usize) -> f64 {
    if !reversed {
        if kh == 0 {
            nd.p_lo[0]
        } else if kh == nlev {
            nd.p_hi[nlev - 1]
        } else if nd.p_lo[kh].is_finite() {
            nd.p_lo[kh]
        } else {
            nd.p_hi[kh - 1]
        }
    } else if kh == 0 {
        nd.p_hi[0]
    } else if kh == nlev {
        nd.p_lo[nlev - 1]
    } else if nd.p_lo[kh - 1].is_finite() {
        nd.p_lo[kh - 1]
    } else {
        nd.p_hi[kh]
    }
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
fn eval_hybrid_half_val(
    hyb: &HybridGeom,
    config: VerticalVelocityConfig,
    kh_glob: usize,
    ps_j: f64,
    s_kh: f64,
    ug_h: f64,
    dps_dt: f64,
    t_h: f64,
    q_kh: Option<f64>,
    thermo: CustomThermo,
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

#[inline]
fn skipna_s_eff(s_prev: f64, s_next: f64, skipna: bool) -> f64 {
    if skipna && s_prev.is_nan() && s_next.is_finite() {
        0.0
    } else {
        s_prev
    }
}

#[inline]
fn skipna_half_s_eff(s_col: &[f64], kh: usize, nlev: usize, forward: bool, skipna: bool) -> f64 {
    let val = s_col[kh];
    if !skipna || !val.is_nan() {
        return val;
    }
    if forward {
        if kh > 0 && kh < nlev && s_col[kh + 1].is_finite() {
            return 0.0;
        }
    } else if kh > 0 && kh < nlev && s_col[kh - 1].is_finite() {
        return 0.0;
    }
    val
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
    dps_dt: f64,
    t_val: f64,
    q_val: Option<f64>,
    thermo: CustomThermo,
) -> f64 {
    let (k_top, k_bot, is_top) = if hyb.reversed {
        (k_glob + 1, k_glob, k_glob == hyb.da.len() - 1)
    } else {
        (k_glob, k_glob + 1, k_glob == 0)
    };
    let p_top = hyb.ak[k_top] + hyb.bk[k_top] * ps_j;
    let p_bot = hyb.ak[k_bot] + hyb.bk[k_bot] * ps_j;
    let dp_k = p_bot - p_top;
    let s_top_eff = skipna_s_eff(s_top, s_cur, config.skipna);
    match config.output {
        VerticalVelocityOutput::Omega | VerticalVelocityOutput::W => {
            let top_p = thermo.top_pressure();
            let db_k = hyb.db[k_glob];
            let (_lnpr, alph, rtgr, rdp_alph, rdp_lnpr) =
                if is_top && has_zero_top && p_top <= top_p {
                    let rdp = 1.0 / dp_k;
                    let (lp, al) = eval_gphpre_layer_fast(p_top, p_bot, true, true, top_p);
                    (lp, al, rdp * (db_k + vc_k * lp * rdp), rdp * al, rdp * lp)
                } else if dp_k > 0.0 && p_top > 0.0 && dp_k <= 1.0e-2 * p_top {
                    let eps = dp_k / p_top;
                    let lnpr = eps.ln_1p();
                    let alph_over_eps = eval_thin_alph_over_eps(eps);
                    let alph = eps * alph_over_eps;
                    let rtgr = (hyb.bk[k_top] * (1.0 - alph) + db_k * alph_over_eps) / p_top;
                    (
                        lnpr,
                        alph,
                        rtgr,
                        alph_over_eps / p_top,
                        (1.0 - alph) / p_top,
                    )
                } else {
                    let rdp = 1.0 / dp_k;
                    let (lp, al) =
                        eval_gphpre_layer_fast(p_top, p_bot, is_top, has_zero_top, top_p);
                    (lp, al, rdp * (db_k + vc_k * lp * rdp), rdp * al, rdp * lp)
                };
            let p_full = 0.5 * (p_top + p_bot);
            let vp = ps_j * ug_val;
            let om =
                (rtgr * vp - rdp_alph * db_k * vp - alph * div_val - s_top_eff * rdp_lnpr) * p_full;
            if config.output == VerticalVelocityOutput::Omega {
                om
            } else {
                omega_to_w(om, p_full, t_val, q_val, thermo)
            }
        }
        VerticalVelocityOutput::SigmaDot => {
            let evel_top = -hyb.bk[k_top] * dps_dt - s_top_eff;
            let evel_bot = -hyb.bk[k_bot] * dps_dt - s_cur;
            let evel_mid = 0.5 * (evel_top + evel_bot);
            let d_eta = (hyb.ak[k_bot] - hyb.ak[k_top]) / RATM + (hyb.bk[k_bot] - hyb.bk[k_top]);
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
    prev_q: &mut [f64],
    s_half_chunk: &[f64],
    div_in: FloatSlice<'_>,
    ug_in: UgSource<'_>,
    t_in: Option<FloatSlice<'_>>,
    q_in: Option<FloatSlice<'_>>,
    out: &mut FloatOutBuf,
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
) -> Result<()> {
    if config.output == VerticalVelocityOutput::SigmaDot && dlnps_dt.is_none() {
        return Err(FullposError::InvalidArgument(
            "StreamingVerticalVelocityState with output='sigma_dot' requires dlnps_dt".to_string(),
        ));
    }
    let ncol = n_outer * n_inner;
    let par = should_parallelize(ncol * chunk_levels);
    let seam_tiles =
        collect_seam_tiles_mut(prev_s, prev_ug, prev_t, prev_q, n_outer, n_inner, tile_w)?;
    if n_inner == 1 {
        let out_tiles = collect_flat_out_tiles_mut(out, tile_w * out_chunk_nlev);
        let jobs: Vec<_> = seam_tiles.into_iter().zip(out_tiles).enumerate().collect();
        try_par_for_each_vec(jobs, par, |(t_idx, (seam_tile, out_tile))| {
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
            )
        })?;
    } else {
        let (mut flat_out, tiles_per_row) =
            collect_strided_out_tiles_mut(out, n_outer, out_chunk_nlev, n_inner, tile_w)?;
        if par {
            let jobs: Vec<_> = flat_out
                .chunks_exact_mut(out_chunk_nlev)
                .zip(seam_tiles)
                .enumerate()
                .collect();
            try_par_for_each_vec(jobs, true, |(tile_idx, (out_rows, seam_tile))| {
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
                )
            })?;
        } else {
            flat_out
                .chunks_exact_mut(out_chunk_nlev)
                .zip(seam_tiles)
                .enumerate()
                .try_for_each(|(tile_idx, (out_rows, seam_tile))| {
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
                    )
                })?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn run_hybrid_flat_tile(
    t_idx: usize,
    mut seam_tile: SeamTile<'_>,
    mut out_tile: FloatOutSlice<'_>,
    hyb: &HybridGeom,
    ps_s: &[f64],
    dlnps_dt: Option<&[f64]>,
    vc: &[f64],
    has_zero_top: bool,
    config: VerticalVelocityConfig,
    s_half_chunk: &[f64],
    div_in: FloatSlice<'_>,
    ug_in: UgSource<'_>,
    t_in: Option<FloatSlice<'_>>,
    q_in: Option<FloatSlice<'_>>,
    ks: usize,
    chunk_levels: usize,
    s_chunk_nlev: usize,
    out_chunk_nlev: usize,
    is_first_chunk: bool,
    is_last_chunk: bool,
    tile_w: usize,
    thermo: CustomThermo,
) -> Result<()> {
    let mut s_div = RowBuf::new();
    let mut s_u = RowBuf::new();
    let mut s_v = RowBuf::new();
    let mut s_ug = RowBuf::new();
    let mut s_t = RowBuf::new();
    let mut s_q = RowBuf::new();
    let mut s_out = RowBuf::new();
    let col_start = t_idx * tile_w;
    let has_ug = !matches!(ug_in, UgSource::None) && seam_tile.ug.is_some();
    let has_t = t_in.is_some() && seam_tile.t.is_some();
    for (lj, prev_s_val) in seam_tile.s.iter_mut().enumerate() {
        let j = col_start + lj;
        let ps_j = ps_s[j];
        let dt_j = dlnps_dt.map(|dt| dt[j]);
        let dps_dt = dt_j.map_or(0.0, |dt| ps_j * dt);
        let s_col = &s_half_chunk[j * s_chunk_nlev..(j + 1) * s_chunk_nlev];
        let in_base = j * chunk_levels;
        let dst_base = lj * out_chunk_nlev;
        let ug_col = eval_ug_row(
            ug_in,
            in_base,
            chunk_levels,
            j,
            0,
            &mut s_u,
            &mut s_v,
            &mut s_ug,
        );
        let t_col = t_in.map(|t| t.read_slice_f64(in_base, chunk_levels, &mut s_t));
        let q_col = q_in.map(|q| q.read_slice_f64(in_base, chunk_levels, &mut s_q));
        let out_col = s_out.as_mut_slice(out_chunk_nlev);
        let reversed = hyb.reversed;
        if config.level_location == LevelLocation::Half {
            let mut prev_ug_val = seam_tile.ug.as_deref().map_or(0.0, |u| u[lj]);
            let mut prev_t_val = seam_tile.t.as_deref().map_or(0.0, |t| t[lj]);
            let mut prev_q_val = seam_tile.q.as_deref().map_or(0.0, |q| q[lj]);
            let has_q = q_col.is_some() && seam_tile.q.is_some();
            let out_offset = usize::from(reversed && is_last_chunk);
            for step in 0..chunk_levels {
                let lk = if reversed {
                    chunk_levels - 1 - step
                } else {
                    step
                };
                let s_idx = if !reversed && is_first_chunk {
                    lk + 1
                } else {
                    lk
                };
                let s_after = s_col[s_idx];
                let ug_cur = ug_col.map_or(0.0, |u| u[lk]);
                let t_cur = t_col.map_or(0.0, |t| t[lk]);
                let q_cur = q_col.map(|q| q[lk]);
                let kh = if reversed { ks + lk + 1 } else { ks + lk };
                out_col[lk + out_offset] = if is_first_chunk && step == 0 {
                    eval_hybrid_half_val(
                        hyb, config, kh, ps_j, 0.0, 0.0, dps_dt, t_cur, q_cur, thermo,
                    )
                } else {
                    let ug_h = if has_ug {
                        0.5 * (prev_ug_val + ug_cur)
                    } else {
                        0.0
                    };
                    let t_h = if has_t {
                        half_level_avg(prev_t_val, t_cur, config.skipna)
                    } else {
                        0.0
                    };
                    let q_h = if has_q {
                        q_cur.map(|qc| half_level_avg(prev_q_val, qc, config.skipna))
                    } else {
                        q_cur
                    };
                    eval_hybrid_half_val(
                        hyb,
                        config,
                        kh,
                        ps_j,
                        skipna_s_eff(*prev_s_val, s_after, config.skipna),
                        ug_h,
                        dps_dt,
                        t_h,
                        q_h,
                        thermo,
                    )
                };
                *prev_s_val = s_after;
                prev_ug_val = ug_cur;
                prev_t_val = t_cur;
                if let Some(qc) = q_cur {
                    prev_q_val = qc;
                }
            }
            if is_last_chunk {
                let ug_h = if has_ug { prev_ug_val } else { 0.0 };
                let t_h = if has_t { prev_t_val } else { 0.0 };
                let q_h = if has_q { Some(prev_q_val) } else { None };
                let (kh_last, out_last) = if reversed {
                    (ks, 0)
                } else {
                    (ks + chunk_levels, chunk_levels)
                };
                out_col[out_last] = eval_hybrid_half_val(
                    hyb,
                    config,
                    kh_last,
                    ps_j,
                    *prev_s_val,
                    ug_h,
                    dps_dt,
                    t_h,
                    q_h,
                    thermo,
                );
            }
            if let Some(ref mut p_ug) = seam_tile.ug {
                p_ug[lj] = prev_ug_val;
            }
            if let Some(ref mut p_t) = seam_tile.t {
                p_t[lj] = prev_t_val;
            }
            if let Some(ref mut p_q) = seam_tile.q {
                p_q[lj] = prev_q_val;
            }
        } else {
            let div_col = div_in.read_slice_f64(in_base, chunk_levels, &mut s_div);
            for step in 0..chunk_levels {
                let lk = if reversed {
                    chunk_levels - 1 - step
                } else {
                    step
                };
                let s_idx = if !reversed && is_first_chunk {
                    lk + 1
                } else {
                    lk
                };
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
                    dps_dt,
                    t_col.map_or(0.0, |t| t[lk]),
                    q_col.map(|q| q[lk]),
                    thermo,
                );
                out_col[lk] = val;
                *prev_s_val = s_cur;
            }
        }
        out_tile.write_f64(dst_base..dst_base + out_col.len(), out_col);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn run_hybrid_strided_tile(
    tile_idx: usize,
    tiles_per_row: usize,
    out_rows: &mut [FloatOutSlice<'_>],
    seam_tile: SeamTile<'_>,
    hyb: &HybridGeom,
    ps_s: &[f64],
    dlnps_dt: Option<&[f64]>,
    vc: &[f64],
    has_zero_top: bool,
    config: VerticalVelocityConfig,
    s_half_chunk: &[f64],
    div_in: FloatSlice<'_>,
    ug_in: UgSource<'_>,
    t_in: Option<FloatSlice<'_>>,
    q_in: Option<FloatSlice<'_>>,
    ks: usize,
    chunk_levels: usize,
    s_chunk_nlev: usize,
    is_first_chunk: bool,
    is_last_chunk: bool,
    n_inner: usize,
    tile_w: usize,
    thermo: CustomThermo,
) -> Result<()> {
    let o = tile_idx / tiles_per_row;
    let t = tile_idx % tiles_per_row;
    let col_start = t * tile_w;
    let tile_cols = seam_tile.s.len();
    let ps_tile = &ps_s[o * n_inner + col_start..o * n_inner + col_start + tile_cols];
    let dt_tile =
        dlnps_dt.map(|dt| &dt[o * n_inner + col_start..o * n_inner + col_start + tile_cols]);
    let mut s_div = RowBuf::new();
    let mut s_u = RowBuf::new();
    let mut s_v = RowBuf::new();
    let mut s_ug = RowBuf::new();
    let mut s_t = RowBuf::new();
    let mut s_q = RowBuf::new();
    let mut s_out = RowBuf::new();
    let prev_tile = seam_tile.s;
    let reversed = hyb.reversed;
    if config.level_location == LevelLocation::Half {
        let mut prev_ug_opt = if !matches!(ug_in, UgSource::None) {
            seam_tile.ug
        } else {
            None
        };
        let mut prev_t_opt = if t_in.is_some() { seam_tile.t } else { None };
        let mut prev_q_opt = if q_in.is_some() { seam_tile.q } else { None };
        let out_offset = usize::from(reversed && is_last_chunk);
        for step in 0..chunk_levels {
            let lk = if reversed {
                chunk_levels - 1 - step
            } else {
                step
            };
            let kh = if reversed { ks + lk + 1 } else { ks + lk };
            let s_idx = if !reversed && is_first_chunk {
                lk + 1
            } else {
                lk
            };
            let s_off = (o * s_chunk_nlev + s_idx) * n_inner + col_start;
            let s_row = &s_half_chunk[s_off..s_off + tile_cols];
            let in_off = (o * chunk_levels + lk) * n_inner + col_start;
            let ug_row = eval_ug_row(
                ug_in,
                in_off,
                tile_cols,
                o * n_inner + col_start,
                1,
                &mut s_u,
                &mut s_v,
                &mut s_ug,
            );
            let t_row = t_in.map(|t| t.read_slice_f64(in_off, tile_cols, &mut s_t));
            let q_row = q_in.map(|q| q.read_slice_f64(in_off, tile_cols, &mut s_q));
            let out_buf = s_out.as_mut_slice(tile_cols);
            for lj in 0..tile_cols {
                let ps_j = ps_tile[lj];
                let dps_dt = dt_tile.map_or(0.0, |dt| ps_j * dt[lj]);
                let ug_cur = ug_row.map_or(0.0, |u| u[lj]);
                let t_cur = t_row.map_or(0.0, |t| t[lj]);
                let q_cur = q_row.map(|q| q[lj]);
                out_buf[lj] = if is_first_chunk && step == 0 {
                    eval_hybrid_half_val(
                        hyb, config, kh, ps_j, 0.0, 0.0, dps_dt, t_cur, q_cur, thermo,
                    )
                } else {
                    let ug_h = prev_ug_opt
                        .as_deref()
                        .map_or(0.0, |p_ug| 0.5 * (p_ug[lj] + ug_cur));
                    let t_h = prev_t_opt
                        .as_deref()
                        .map_or(0.0, |p_t| half_level_avg(p_t[lj], t_cur, config.skipna));
                    let q_h = match (prev_q_opt.as_deref(), q_cur) {
                        (Some(p_q), Some(qc)) => Some(half_level_avg(p_q[lj], qc, config.skipna)),
                        _ => q_cur,
                    };
                    eval_hybrid_half_val(
                        hyb,
                        config,
                        kh,
                        ps_j,
                        skipna_s_eff(prev_tile[lj], s_row[lj], config.skipna),
                        ug_h,
                        dps_dt,
                        t_h,
                        q_h,
                        thermo,
                    )
                };
                prev_tile[lj] = s_row[lj];
                if let Some(ref mut p_ug) = prev_ug_opt {
                    p_ug[lj] = ug_cur;
                }
                if let Some(ref mut p_t) = prev_t_opt {
                    p_t[lj] = t_cur;
                }
                if let (Some(ref mut p_q), Some(qc)) = (&mut prev_q_opt, q_cur) {
                    p_q[lj] = qc;
                }
            }
            out_rows[lk + out_offset].write_f64(0..out_buf.len(), out_buf);
        }
        if is_last_chunk {
            let out_buf = s_out.as_mut_slice(tile_cols);
            let (kh_last, out_last) = if reversed {
                (ks, 0)
            } else {
                (ks + chunk_levels, chunk_levels)
            };
            for lj in 0..tile_cols {
                let ps_j = ps_tile[lj];
                let dps_dt = dt_tile.map_or(0.0, |dt| ps_j * dt[lj]);
                let ug_h = prev_ug_opt.as_deref().map_or(0.0, |p_ug| p_ug[lj]);
                let t_h = prev_t_opt.as_deref().map_or(0.0, |p_t| p_t[lj]);
                let q_cur = prev_q_opt.as_deref().map(|p_q| p_q[lj]);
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
            out_rows[out_last].write_f64(0..out_buf.len(), out_buf);
        }
    } else {
        for step in 0..chunk_levels {
            let lk = if reversed {
                chunk_levels - 1 - step
            } else {
                step
            };
            let k_glob = ks + lk;
            let vc_k = vc[k_glob];
            let s_idx = if !reversed && is_first_chunk {
                lk + 1
            } else {
                lk
            };
            let s_off = (o * s_chunk_nlev + s_idx) * n_inner + col_start;
            let s_row = &s_half_chunk[s_off..s_off + tile_cols];
            let in_off = (o * chunk_levels + lk) * n_inner + col_start;
            let div_row = div_in.read_slice_f64(in_off, tile_cols, &mut s_div);
            let ug_row = eval_ug_row(
                ug_in,
                in_off,
                tile_cols,
                o * n_inner + col_start,
                1,
                &mut s_u,
                &mut s_v,
                &mut s_ug,
            );
            let t_row = t_in.map(|t| t.read_slice_f64(in_off, tile_cols, &mut s_t));
            let q_row = q_in.map(|q| q.read_slice_f64(in_off, tile_cols, &mut s_q));
            let out_buf = s_out.as_mut_slice(tile_cols);
            for lj in 0..tile_cols {
                let s_cur = s_row[lj];
                let ps_j = ps_tile[lj];
                let dps_dt = dt_tile.map_or(0.0, |dt| ps_j * dt[lj]);
                out_buf[lj] = eval_hybrid_full_val(
                    hyb,
                    vc_k,
                    has_zero_top,
                    config,
                    k_glob,
                    ps_j,
                    prev_tile[lj],
                    s_cur,
                    div_row[lj],
                    ug_row.map_or(0.0, |u| u[lj]),
                    dps_dt,
                    t_row.map_or(0.0, |t| t[lj]),
                    q_row.map(|q| q[lj]),
                    thermo,
                );
                prev_tile[lj] = s_cur;
            }
            out_rows[lk].write_f64(0..out_buf.len(), out_buf);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn emit_pressure_chunk_impl(
    p1d: &Pressure1DGeom,
    config: VerticalVelocityConfig,
    prev_s: &mut [f64],
    prev_t: &mut [f64],
    prev_q: &mut [f64],
    s_half_chunk: &[f64],
    t_in: Option<FloatSlice<'_>>,
    q_in: Option<FloatSlice<'_>>,
    out: &mut FloatOutBuf,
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
) -> Result<()> {
    let ncol = n_outer * n_inner;
    let par = should_parallelize(ncol * chunk_levels);
    let mut empty_ug = [];
    let seam_tiles = collect_seam_tiles_mut(
        prev_s,
        &mut empty_ug,
        prev_t,
        prev_q,
        n_outer,
        n_inner,
        tile_w,
    )?;
    if n_inner == 1 {
        let out_tiles = collect_flat_out_tiles_mut(out, tile_w * out_chunk_nlev);
        let jobs: Vec<_> = seam_tiles.into_iter().zip(out_tiles).enumerate().collect();
        try_par_for_each_vec(jobs, par, |(t_idx, (seam_tile, out_tile))| {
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
            )
        })?;
    } else {
        let (mut flat_out, tiles_per_row) =
            collect_strided_out_tiles_mut(out, n_outer, out_chunk_nlev, n_inner, tile_w)?;
        if par {
            let jobs: Vec<_> = flat_out
                .chunks_exact_mut(out_chunk_nlev)
                .zip(seam_tiles)
                .enumerate()
                .collect();
            try_par_for_each_vec(jobs, true, |(tile_idx, (out_rows, seam_tile))| {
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
                )
            })?;
        } else {
            flat_out
                .chunks_exact_mut(out_chunk_nlev)
                .zip(seam_tiles)
                .enumerate()
                .try_for_each(|(tile_idx, (out_rows, seam_tile))| {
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
                    )
                })?;
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn run_pressure_flat_tile(
    t_idx: usize,
    mut seam_tile: SeamTile<'_>,
    mut out_tile: FloatOutSlice<'_>,
    p1d: &Pressure1DGeom,
    config: VerticalVelocityConfig,
    s_half_chunk: &[f64],
    t_in: Option<FloatSlice<'_>>,
    q_in: Option<FloatSlice<'_>>,
    ks: usize,
    chunk_levels: usize,
    s_chunk_nlev: usize,
    out_chunk_nlev: usize,
    is_first_chunk: bool,
    is_last_chunk: bool,
    tile_w: usize,
    thermo: CustomThermo,
) -> Result<()> {
    let mut s_t = RowBuf::new();
    let mut s_q = RowBuf::new();
    let mut s_out = RowBuf::new();
    let col_start = t_idx * tile_w;
    for (lj, prev_s_val) in seam_tile.s.iter_mut().enumerate() {
        let j = col_start + lj;
        let s_col = &s_half_chunk[j * s_chunk_nlev..(j + 1) * s_chunk_nlev];
        let in_base = j * chunk_levels;
        let dst_base = lj * out_chunk_nlev;
        let t_col = t_in.map(|t| t.read_slice_f64(in_base, chunk_levels, &mut s_t));
        let q_col = q_in.map(|q| q.read_slice_f64(in_base, chunk_levels, &mut s_q));
        let out_col = s_out.as_mut_slice(out_chunk_nlev);
        if config.level_location == LevelLocation::Half {
            let mut prev_t_val = seam_tile.t.as_deref().map_or(0.0, |t| t[lj]);
            let mut prev_q_val = seam_tile.q.as_deref().map_or(0.0, |q| q[lj]);
            let has_q = q_col.is_some() && seam_tile.q.is_some();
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
                    let s_kh = skipna_s_eff(*prev_s_val, s_after, config.skipna);
                    let om = -s_kh;
                    if config.output == VerticalVelocityOutput::Omega {
                        om
                    } else {
                        let p_h = pressure_1d_half_p(p1d, ks + lk);
                        let q_h = if has_q {
                            q_cur.map(|qc| half_level_avg(prev_q_val, qc, config.skipna))
                        } else {
                            q_cur
                        };
                        omega_to_w(
                            om,
                            p_h,
                            half_level_avg(prev_t_val, t_cur, config.skipna),
                            q_h,
                            thermo,
                        )
                    }
                };
                *prev_s_val = s_after;
                prev_t_val = t_cur;
                if let Some(qc) = q_cur {
                    prev_q_val = qc;
                }
            }
            if is_last_chunk {
                let om = -*prev_s_val;
                out_col[chunk_levels] = if config.output == VerticalVelocityOutput::Omega {
                    om
                } else {
                    let p_h = pressure_1d_half_p(p1d, ks + chunk_levels);
                    let q_h = if has_q { Some(prev_q_val) } else { None };
                    omega_to_w(om, p_h, prev_t_val, q_h, thermo)
                };
            }
            if let Some(ref mut p_t) = seam_tile.t {
                p_t[lj] = prev_t_val;
            }
            if let Some(ref mut p_q) = seam_tile.q {
                p_q[lj] = prev_q_val;
            }
        } else {
            for lk in 0..chunk_levels {
                let s_idx = if is_first_chunk { lk + 1 } else { lk };
                let s_cur = s_col[s_idx];
                let s_top_eff = skipna_s_eff(*prev_s_val, s_cur, config.skipna);
                let om = -0.5 * (s_top_eff + s_cur);
                let val = if config.output == VerticalVelocityOutput::Omega {
                    om
                } else {
                    let k_glob = ks + lk;
                    let pk = pressure_1d_full_p(p1d, k_glob);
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
        out_tile.write_f64(dst_base..dst_base + out_col.len(), out_col);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline(never)]
fn run_pressure_strided_tile(
    tile_idx: usize,
    tiles_per_row: usize,
    out_rows: &mut [FloatOutSlice<'_>],
    mut seam_tile: SeamTile<'_>,
    p1d: &Pressure1DGeom,
    config: VerticalVelocityConfig,
    s_half_chunk: &[f64],
    t_in: Option<FloatSlice<'_>>,
    q_in: Option<FloatSlice<'_>>,
    ks: usize,
    chunk_levels: usize,
    s_chunk_nlev: usize,
    is_first_chunk: bool,
    is_last_chunk: bool,
    n_inner: usize,
    tile_w: usize,
    thermo: CustomThermo,
) -> Result<()> {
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
            let t_row = t_in.map(|t| t.read_slice_f64(in_off, tile_cols, &mut s_t));
            let q_row = q_in.map(|q| q.read_slice_f64(in_off, tile_cols, &mut s_q));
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
                        let s_kh = skipna_s_eff(prev_tile[lj], s_row[lj], config.skipna);
                        out_buf[lj] = -s_kh;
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
                        let q_cur = q_row.map(|q| q[lj]);
                        out_buf[lj] = omega_to_w(-s0_row[lj], p_h, t_cur, q_cur, thermo);
                        prev_tile[lj] = s_row[lj];
                        if let Some(ref mut p_t) = seam_tile.t {
                            p_t[lj] = t_cur;
                        }
                        if let (Some(ref mut p_q), Some(qc)) = (&mut seam_tile.q, q_cur) {
                            p_q[lj] = qc;
                        }
                    }
                } else {
                    let prev_t_slice = seam_tile.t.as_deref_mut().ok_or_else(|| {
                        FullposError::InvalidArgument(
                            "StreamingVerticalVelocityState pressure W mode requires prev_t seam buffer"
                                .to_string(),
                        )
                    })?;
                    let mut prev_q_opt = if q_row.is_some() {
                        seam_tile.q.as_deref_mut()
                    } else {
                        None
                    };
                    for lj in 0..tile_cols {
                        let t_cur = t_row.map_or(0.0, |t| t[lj]);
                        let prev_t_val = prev_t_slice[lj];
                        let q_cur = q_row.map(|q| q[lj]);
                        let q_h = match (prev_q_opt.as_deref(), q_cur) {
                            (Some(p_q), Some(qc)) => {
                                Some(half_level_avg(p_q[lj], qc, config.skipna))
                            }
                            _ => q_cur,
                        };
                        let s_kh = skipna_s_eff(prev_tile[lj], s_row[lj], config.skipna);
                        out_buf[lj] = omega_to_w(
                            -s_kh,
                            p_h,
                            half_level_avg(prev_t_val, t_cur, config.skipna),
                            q_h,
                            thermo,
                        );
                        prev_tile[lj] = s_row[lj];
                        prev_t_slice[lj] = t_cur;
                        if let (Some(ref mut p_q), Some(qc)) = (&mut prev_q_opt, q_cur) {
                            p_q[lj] = qc;
                        }
                    }
                }
            }
            out_rows[lk].write_f64(0..out_buf.len(), out_buf);
        }
        if is_last_chunk {
            let out_buf = s_out.as_mut_slice(tile_cols);
            if config.output == VerticalVelocityOutput::Omega {
                for lj in 0..tile_cols {
                    out_buf[lj] = -prev_tile[lj];
                }
            } else {
                let p_h = pressure_1d_half_p(p1d, ks + chunk_levels);
                let prev_t_slice = seam_tile.t.as_deref().ok_or_else(|| {
                    FullposError::InvalidArgument(
                        "StreamingVerticalVelocityState pressure W mode requires prev_t seam buffer"
                            .to_string(),
                    )
                })?;
                let prev_q_slice = if q_in.is_some() {
                    seam_tile.q.as_deref()
                } else {
                    None
                };
                for lj in 0..tile_cols {
                    out_buf[lj] = omega_to_w(
                        -prev_tile[lj],
                        p_h,
                        prev_t_slice[lj],
                        prev_q_slice.map(|p_q| p_q[lj]),
                        thermo,
                    );
                }
            }
            out_rows[chunk_levels].write_f64(0..out_buf.len(), out_buf);
        }
    } else {
        for (lk, out_row) in out_rows.iter_mut().enumerate().take(chunk_levels) {
            let k_glob = ks + lk;
            let pk = pressure_1d_full_p(p1d, k_glob);
            let s_idx = if is_first_chunk { lk + 1 } else { lk };
            let s_off = (o * s_chunk_nlev + s_idx) * n_inner + col_start;
            let s_row = &s_half_chunk[s_off..s_off + tile_cols];
            let in_off = (o * chunk_levels + lk) * n_inner + col_start;
            let t_row = t_in.map(|t| t.read_slice_f64(in_off, tile_cols, &mut s_t));
            let q_row = q_in.map(|q| q.read_slice_f64(in_off, tile_cols, &mut s_q));
            let out_buf = s_out.as_mut_slice(tile_cols);
            if config.output == VerticalVelocityOutput::Omega {
                for lj in 0..tile_cols {
                    let s_cur = s_row[lj];
                    let s_top_eff = skipna_s_eff(prev_tile[lj], s_cur, config.skipna);
                    out_buf[lj] = -0.5 * (s_top_eff + s_cur);
                    prev_tile[lj] = s_cur;
                }
            } else {
                for lj in 0..tile_cols {
                    let s_cur = s_row[lj];
                    let s_top_eff = skipna_s_eff(prev_tile[lj], s_cur, config.skipna);
                    let om = -0.5 * (s_top_eff + s_cur);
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
            out_row.write_f64(0..out_buf.len(), out_buf);
        }
    }
    Ok(())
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

    /// Legacy two-pass pipeline (materialised effective integrand, `column_cumsum` core, then
    /// per-column `sigma_dot`) used as the bit-exact reference for the tiled kernel.
    #[allow(clippy::too_many_arguments)]
    fn reference_sigma_dot(
        div: &[f64],
        ug: Option<&[f64]>,
        ak: &[f64],
        bk: &[f64],
        ps: &[f64],
        n_outer: usize,
        nlev: usize,
        n_inner: usize,
        skipna: bool,
    ) -> Vec<f64> {
        let ncol = n_outer * n_inner;
        let hyb = HybridGeom::new(ak, bk, nlev, ps, ncol).unwrap();
        let plane = if n_inner == 1 { ncol } else { n_inner };
        let idx = |o: usize, k: usize, c: usize| {
            if n_inner == 1 {
                c * nlev + k
            } else {
                (o * nlev + k) * n_inner + c
            }
        };
        let out_idx = |o: usize, k: usize, c: usize| {
            if n_inner == 1 {
                c * (nlev + 1) + k
            } else {
                (o * (nlev + 1) + k) * n_inner + c
            }
        };
        let mut eff = vec![0.0; ncol * nlev];
        for o in 0..n_outer {
            for c in 0..plane {
                let j = if n_inner == 1 { c } else { o * n_inner + c };
                for k in 0..nlev {
                    let dp = hyb.da[k] + hyb.db[k] * ps[j];
                    let i = idx(o, k, c);
                    eff[i] = match ug {
                        Some(u) => div[i] + (hyb.db[k] / dp) * ps[j] * u[i],
                        None => div[i],
                    };
                }
            }
        }
        let tc = ThermodynamicConstants::default();
        let rg = tc.into_effective_custom().unwrap().g();
        let cfg = ColumnCumsumConfig {
            direction: CumsumDirection::TopDown,
            level_location: LevelLocation::Half,
            divide_by_g: false,
            skipna,
        };
        let s_half = crate::column_cumsum::column_cumsum_strided_core(
            FloatSlice::from_slice(&eff),
            false,
            n_outer,
            nlev,
            n_inner,
            VerticalCoordErased::Hybrid { ak, bk, ps },
            BoundSpec::None,
            BoundSpec::None,
            cfg,
            rg,
        )
        .unwrap()
        .into_vec::<f64>()
        .unwrap();
        let mut out = vec![0.0; ncol * nlev];
        for o in 0..n_outer {
            for c in 0..plane {
                let j = if n_inner == 1 { c } else { o * n_inner + c };
                let s_bot = s_half[out_idx(o, nlev, c)];
                let dps_dt = -s_bot;
                for k in 0..nlev {
                    let s_top = s_half[out_idx(o, k, c)];
                    let s_bot = s_half[out_idx(o, k + 1, c)];
                    let s_top_eff = skipna_s_eff(s_top, s_bot, skipna);
                    let evel_top = -bk[k] * dps_dt - s_top_eff;
                    let evel_bot = -bk[k + 1] * dps_dt - s_bot;
                    let evel_mid = 0.5 * (evel_top + evel_bot);
                    let d_eta = (ak[k + 1] - ak[k]) / RATM + (bk[k + 1] - bk[k]);
                    let dp_deta = if d_eta.abs() > 1.0e-12 {
                        ((ak[k + 1] + bk[k + 1] * ps[j]) - (ak[k] + bk[k] * ps[j])) / d_eta
                    } else {
                        ps[j]
                    };
                    out[idx(o, k, c)] = evel_mid / dp_deta;
                }
            }
        }
        out
    }

    fn assert_bits_eq(got: &[f64], want: &[f64]) {
        assert_eq!(got.len(), want.len());
        for (i, (&g, &w)) in got.iter().zip(want.iter()).enumerate() {
            assert!(
                (g.is_nan() && w.is_nan()) || g.to_bits() == w.to_bits(),
                "bit mismatch at {i}: got {g}, expected {w}"
            );
        }
    }

    #[test]
    fn test_tiled_hybrid_matches_two_pass_reference_bitwise() {
        let nlev = 6;
        let ak = [0.0, 1500.0, 4000.0, 6000.0, 3000.0, 800.0, 0.0];
        let bk = [0.0, 0.0, 0.05, 0.3, 0.6, 0.9, 1.0];
        let tc = ThermodynamicConstants::default();
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut rnd = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed >> 11) as f64 / (1_u64 << 53) as f64 - 0.5
        };
        // Column counts straddle several tiles; `(150, 1)` exercises the contiguous layout.
        for (n_outer, n_inner) in [(150_usize, 1_usize), (2, 75), (1, 150), (3, 1)] {
            let ncol = n_outer * n_inner;
            let total = ncol * nlev;
            let ps: Vec<f64> = (0..ncol).map(|_| 95_000.0 + 10_000.0 * rnd()).collect();
            let mut div: Vec<f64> = (0..total).map(|_| 2.0e-5 * rnd()).collect();
            let u: Vec<f64> = (0..total).map(|_| 20.0 * rnd()).collect();
            let v: Vec<f64> = (0..total).map(|_| 20.0 * rnd()).collect();
            let gx: Vec<f64> = (0..ncol).map(|_| 1.0e-6 * rnd()).collect();
            let gy: Vec<f64> = (0..ncol).map(|_| 1.0e-6 * rnd()).collect();
            // NaN, +inf, and a fully non-finite column.
            div[total / 3] = f64::NAN;
            div[total / 2] = f64::INFINITY;
            for k in 0..nlev {
                let col = ncol - 1;
                let i = if n_inner == 1 {
                    col * nlev + k
                } else {
                    ((n_outer - 1) * nlev + k) * n_inner + (n_inner - 1)
                };
                div[i] = f64::NAN;
            }
            let ug: Vec<f64> = (0..total)
                .map(|i| {
                    let (o, c) = if n_inner == 1 {
                        (0, i / nlev)
                    } else {
                        (i / (nlev * n_inner), i % n_inner)
                    };
                    let j = if n_inner == 1 { c } else { o * n_inner + c };
                    u[i] * gx[j] + v[i] * gy[j]
                })
                .collect();
            for skipna in [false, true] {
                let cfg = VerticalVelocityConfig {
                    output: VerticalVelocityOutput::SigmaDot,
                    level_location: LevelLocation::Full,
                    skipna,
                };
                let coord = || VerticalCoord::Hybrid {
                    ak: &ak,
                    bk: &bk,
                    ps: &ps,
                };
                for ug_opt in [None, Some(ug.as_slice())] {
                    let want = reference_sigma_dot(
                        &div, ug_opt, &ak, &bk, &ps, n_outer, nlev, n_inner, skipna,
                    );
                    let got = vertical_velocity_strided::<f64, f64>(
                        &div,
                        ug_opt,
                        None,
                        None,
                        None,
                        n_outer,
                        nlev,
                        n_inner,
                        coord(),
                        cfg,
                        &tc,
                    )
                    .unwrap();
                    assert_bits_eq(&got, &want);
                }
                let want = reference_sigma_dot(
                    &div,
                    Some(&ug),
                    &ak,
                    &bk,
                    &ps,
                    n_outer,
                    nlev,
                    n_inner,
                    skipna,
                );
                let fused = FusedUGradLnps {
                    u: &u,
                    v: &v,
                    grad_lnps_x: &gx,
                    grad_lnps_y: &gy,
                };
                let got = vertical_velocity_strided_fused::<f64, f64>(
                    &div,
                    fused,
                    None,
                    None,
                    None,
                    n_outer,
                    nlev,
                    n_inner,
                    coord(),
                    cfg,
                    &tc,
                )
                .unwrap();
                assert_bits_eq(&got, &want);
            }
        }
    }

    #[test]
    fn test_fused_rejects_non_hybrid_and_bad_lengths() {
        let tc = ThermodynamicConstants::default();
        let cfg = VerticalVelocityConfig::default();
        let div = [0.0_f64; 8];
        let fused = FusedUGradLnps {
            u: &div,
            v: &div,
            grad_lnps_x: &[0.0, 0.0],
            grad_lnps_y: &[0.0, 0.0],
        };
        let p_half = [10_000.0, 30_000.0, 60_000.0, 90_000.0, 100_000.0];
        let err = vertical_velocity_strided_fused::<f64, f64>(
            &div,
            fused,
            None,
            None,
            None,
            2,
            4,
            1,
            VerticalCoord::HalfPressures {
                p_half: &p_half,
                is_1d: true,
                ps: None,
            },
            cfg,
            &tc,
        );
        assert!(err.is_err());
        let ak = [0.0, 1000.0, 2000.0, 1000.0, 0.0];
        let bk = [0.0, 0.1, 0.4, 0.8, 1.0];
        let ps = [100_000.0, 99_000.0];
        let short = FusedUGradLnps {
            u: &div,
            v: &div,
            grad_lnps_x: &[0.0],
            grad_lnps_y: &[0.0, 0.0],
        };
        let err = vertical_velocity_strided_fused::<f64, f64>(
            &div,
            short,
            None,
            None,
            None,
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
        );
        assert!(err.is_err());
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

    #[test]
    fn test_tiled_pressure_1d_and_nd_matches_streaming_and_cumsum() {
        let nlev = 5;
        let tc = ThermodynamicConstants::default();
        let p_half_1d = [10_000.0, 25_000.0, 50_000.0, 75_000.0, 95_000.0, 101_325.0];
        let p_full_1d = [20_000.0, 40_000.0, 60_000.0, 80_000.0, 100_000.0];
        let p_half_desc: Vec<f64> = p_half_1d.iter().copied().rev().collect();
        let p_full_desc: Vec<f64> = p_full_1d.iter().copied().rev().collect();

        for (n_outer, n_inner) in [(135_usize, 1_usize), (2, 75)] {
            let ncol = n_outer * n_inner;
            let total = ncol * nlev;
            let div: Vec<f64> = (0..total)
                .map(|k| ((k % 17) as f64 - 8.0) * 1.2e-5)
                .collect();
            let temp: Vec<f64> = (0..total).map(|k| 220.0 + (k % 13) as f64 * 4.0).collect();
            let q: Vec<f64> = (0..total).map(|k| 1e-4 * ((k % 7) as f64 + 1.0)).collect();
            let ps: Vec<f64> = (0..ncol)
                .map(|j| 94_000.0 + (j % 9) as f64 * 900.0)
                .collect();

            for (is_full, p_asc, p_desc) in [
                (false, &p_half_1d[..], &p_half_desc[..]),
                (true, &p_full_1d[..], &p_full_desc[..]),
            ] {
                for (output, loc) in [
                    (VerticalVelocityOutput::Omega, LevelLocation::Full),
                    (VerticalVelocityOutput::Omega, LevelLocation::Half),
                    (VerticalVelocityOutput::W, LevelLocation::Full),
                    (VerticalVelocityOutput::W, LevelLocation::Half),
                ] {
                    let cfg = VerticalVelocityConfig {
                        output,
                        level_location: loc,
                        skipna: false,
                    };
                    let coord_asc = if is_full {
                        VerticalCoord::FullPressures {
                            p_full: p_asc,
                            is_1d: true,
                            ps: Some(&ps),
                        }
                    } else {
                        VerticalCoord::HalfPressures {
                            p_half: p_asc,
                            is_1d: true,
                            ps: Some(&ps),
                        }
                    };
                    let got_asc = vertical_velocity_strided(
                        &div,
                        None,
                        None,
                        Some(&temp),
                        Some(&q),
                        n_outer,
                        nlev,
                        n_inner,
                        coord_asc,
                        cfg,
                        &tc,
                    )
                    .unwrap();

                    // Compare with StreamingVerticalVelocityState across 2 chunks
                    let mut acc = StreamingVerticalVelocityState::new_pressure_1d(
                        n_outer,
                        nlev,
                        n_inner,
                        p_asc,
                        is_full,
                        Some(&ps),
                        cfg,
                        tc,
                    )
                    .unwrap();
                    let out_nlev = if loc == LevelLocation::Half {
                        nlev + 1
                    } else {
                        nlev
                    };
                    let mut streamed = vec![0.0_f64; ncol * out_nlev];
                    let mut cursor = 0_usize;
                    for (ks, ke) in [(0_usize, 2_usize), (2, nlev)] {
                        let cl = ke - ks;
                        let mut d_c = vec![0.0_f64; ncol * cl];
                        let mut t_c = vec![0.0_f64; ncol * cl];
                        let mut q_c = vec![0.0_f64; ncol * cl];
                        for o in 0..n_outer {
                            for lk in 0..cl {
                                for c in 0..n_inner {
                                    let src_i = if n_inner == 1 {
                                        o * nlev + ks + lk
                                    } else {
                                        (o * nlev + ks + lk) * n_inner + c
                                    };
                                    let dst_i = if n_inner == 1 {
                                        o * cl + lk
                                    } else {
                                        (o * cl + lk) * n_inner + c
                                    };
                                    d_c[dst_i] = div[src_i];
                                    t_c[dst_i] = temp[src_i];
                                    q_c[dst_i] = q[src_i];
                                }
                            }
                        }
                        let piece = acc
                            .update_chunk(
                                &d_c,
                                None,
                                Some(&t_c),
                                Some(&q_c),
                                cl,
                                Some(ks),
                                Some(ke),
                            )
                            .unwrap();
                        let emit = piece.len() / ncol;
                        for o in 0..n_outer {
                            for lk in 0..emit {
                                for c in 0..n_inner {
                                    let src_i = if n_inner == 1 {
                                        o * emit + lk
                                    } else {
                                        (o * emit + lk) * n_inner + c
                                    };
                                    let dst_i = if n_inner == 1 {
                                        o * out_nlev + cursor + lk
                                    } else {
                                        (o * out_nlev + cursor + lk) * n_inner + c
                                    };
                                    streamed[dst_i] = piece[src_i];
                                }
                            }
                        }
                        cursor += emit;
                    }
                    assert_bits_eq(&got_asc, &streamed);

                    // Descending 1D pressure mirrors flipped ascending
                    let mut div_rev = vec![0.0_f64; total];
                    let mut t_rev = vec![0.0_f64; total];
                    let mut q_rev = vec![0.0_f64; total];
                    for o in 0..n_outer {
                        for k in 0..nlev {
                            for c in 0..n_inner {
                                let src_i = if n_inner == 1 {
                                    o * nlev + k
                                } else {
                                    (o * nlev + k) * n_inner + c
                                };
                                let dst_i = if n_inner == 1 {
                                    o * nlev + (nlev - 1 - k)
                                } else {
                                    (o * nlev + (nlev - 1 - k)) * n_inner + c
                                };
                                div_rev[dst_i] = div[src_i];
                                t_rev[dst_i] = temp[src_i];
                                q_rev[dst_i] = q[src_i];
                            }
                        }
                    }
                    let coord_desc = if is_full {
                        VerticalCoord::FullPressures {
                            p_full: p_desc,
                            is_1d: true,
                            ps: Some(&ps),
                        }
                    } else {
                        VerticalCoord::HalfPressures {
                            p_half: p_desc,
                            is_1d: true,
                            ps: Some(&ps),
                        }
                    };
                    let got_desc = vertical_velocity_strided(
                        &div_rev,
                        None,
                        None,
                        Some(&t_rev),
                        Some(&q_rev),
                        n_outer,
                        nlev,
                        n_inner,
                        coord_desc,
                        cfg,
                        &tc,
                    )
                    .unwrap();
                    for o in 0..n_outer {
                        for k in 0..out_nlev {
                            for c in 0..n_inner {
                                let a = if n_inner == 1 {
                                    got_asc[o * out_nlev + k]
                                } else {
                                    got_asc[(o * out_nlev + k) * n_inner + c]
                                };
                                let b = if n_inner == 1 {
                                    got_desc[o * out_nlev + (out_nlev - 1 - k)]
                                } else {
                                    got_desc[(o * out_nlev + (out_nlev - 1 - k)) * n_inner + c]
                                };
                                assert!((a - b).abs() <= 1e-12, "desc mismatch");
                            }
                        }
                    }

                    // N-D pressure parity against 1-D broadcast
                    let p_nlev = p_asc.len();
                    let mut p_nd = vec![0.0_f64; ncol * p_nlev];
                    for o in 0..n_outer {
                        for k in 0..p_nlev {
                            for c in 0..n_inner {
                                let dst_i = if n_inner == 1 {
                                    o * p_nlev + k
                                } else {
                                    (o * p_nlev + k) * n_inner + c
                                };
                                p_nd[dst_i] = p_asc[k];
                            }
                        }
                    }
                    let coord_nd = if is_full {
                        VerticalCoord::FullPressures {
                            p_full: &p_nd,
                            is_1d: false,
                            ps: Some(&ps),
                        }
                    } else {
                        VerticalCoord::HalfPressures {
                            p_half: &p_nd,
                            is_1d: false,
                            ps: Some(&ps),
                        }
                    };
                    let got_nd = vertical_velocity_strided(
                        &div,
                        None,
                        None,
                        Some(&temp),
                        Some(&q),
                        n_outer,
                        nlev,
                        n_inner,
                        coord_nd,
                        cfg,
                        &tc,
                    )
                    .unwrap();
                    assert_bits_eq(&got_nd, &got_asc);
                }
            }
        }
    }

    #[test]
    fn test_streaming_vvel_fused_matches_precomputed() {
        let nlev = 5;
        let ak = [0.0, 2000.0, 6000.0, 5000.0, 1500.0, 0.0];
        let bk = [0.0, 0.0, 0.1, 0.4, 0.75, 1.0];
        let tc = ThermodynamicConstants::default();
        for (n_outer, n_inner) in [(70_usize, 1_usize), (2, 70)] {
            let ncol = n_outer * n_inner;
            let total = ncol * nlev;
            let ps: Vec<f64> = (0..ncol)
                .map(|j| 96_000.0 + (j % 11) as f64 * 450.0)
                .collect();
            let dt: Vec<f64> = (0..ncol).map(|j| ((j % 7) as f64 - 3.0) * 1e-6).collect();
            let div: Vec<f64> = (0..total).map(|k| ((k % 13) as f64 - 6.0) * 1e-5).collect();
            let u: Vec<f64> = (0..total).map(|k| ((k % 9) as f64 - 4.0) * 3.0).collect();
            let v: Vec<f64> = (0..total).map(|k| ((k % 11) as f64 - 5.0) * 2.5).collect();
            let gx: Vec<f64> = (0..ncol).map(|j| ((j % 5) as f64 - 2.0) * 1e-6).collect();
            let gy: Vec<f64> = (0..ncol).map(|j| ((j % 7) as f64 - 3.0) * 1e-6).collect();
            let ug: Vec<f64> = (0..total)
                .map(|i| {
                    let j = if n_inner == 1 {
                        i / nlev
                    } else {
                        (i / (nlev * n_inner)) * n_inner + (i % n_inner)
                    };
                    u[i] * gx[j] + v[i] * gy[j]
                })
                .collect();

            for (output, loc) in [
                (VerticalVelocityOutput::Omega, LevelLocation::Full),
                (VerticalVelocityOutput::SigmaDot, LevelLocation::Half),
            ] {
                let cfg = VerticalVelocityConfig {
                    output,
                    level_location: loc,
                    skipna: false,
                };
                let mut acc_pre = StreamingVerticalVelocityState::new_hybrid(
                    n_outer,
                    nlev,
                    n_inner,
                    &ak,
                    &bk,
                    &ps,
                    Some(&dt),
                    cfg,
                    tc,
                )
                .unwrap();
                let mut acc_fus = StreamingVerticalVelocityState::new_hybrid(
                    n_outer,
                    nlev,
                    n_inner,
                    &ak,
                    &bk,
                    &ps,
                    Some(&dt),
                    cfg,
                    tc,
                )
                .unwrap();
                for (ks, ke) in [(0_usize, 2_usize), (2, nlev)] {
                    let cl = ke - ks;
                    let mut d_c = vec![0.0_f64; ncol * cl];
                    let mut ug_c = vec![0.0_f64; ncol * cl];
                    let mut u_c = vec![0.0_f64; ncol * cl];
                    let mut v_c = vec![0.0_f64; ncol * cl];
                    for o in 0..n_outer {
                        for lk in 0..cl {
                            for c in 0..n_inner {
                                let src_i = if n_inner == 1 {
                                    o * nlev + ks + lk
                                } else {
                                    (o * nlev + ks + lk) * n_inner + c
                                };
                                let dst_i = if n_inner == 1 {
                                    o * cl + lk
                                } else {
                                    (o * cl + lk) * n_inner + c
                                };
                                d_c[dst_i] = div[src_i];
                                ug_c[dst_i] = ug[src_i];
                                u_c[dst_i] = u[src_i];
                                v_c[dst_i] = v[src_i];
                            }
                        }
                    }
                    let want = acc_pre
                        .update_chunk(&d_c, Some(&ug_c), None, None, cl, Some(ks), Some(ke))
                        .unwrap();
                    let got = acc_fus
                        .update_chunk_fused(
                            &d_c,
                            FusedUGradLnps {
                                u: &u_c,
                                v: &v_c,
                                grad_lnps_x: &gx,
                                grad_lnps_y: &gy,
                            },
                            None,
                            None,
                            cl,
                            Some(ks),
                            Some(ke),
                        )
                        .unwrap();
                    assert_bits_eq(&got, &want);
                }
            }
        }
    }

    #[test]
    fn test_streaming_vvel_reset_after_consume_restores_seam_buffers() {
        let nlev = 5;
        let ak = [0.0, 2000.0, 6000.0, 5000.0, 1500.0, 0.0];
        let bk = [0.0, 0.0, 0.1, 0.4, 0.75, 1.0];
        let p_half = [10_000.0, 25_000.0, 50_000.0, 75_000.0, 95_000.0, 101_325.0];
        let tc = ThermodynamicConstants::default();

        let extract_chunk =
            |src: &[f64], n_outer: usize, n_inner: usize, ks: usize, ke: usize| -> Vec<f64> {
                let cl = ke - ks;
                let mut out = vec![0.0_f64; n_outer * cl * n_inner];
                for o in 0..n_outer {
                    for lk in 0..cl {
                        for c in 0..n_inner {
                            let src_i = if n_inner == 1 {
                                o * nlev + ks + lk
                            } else {
                                (o * nlev + ks + lk) * n_inner + c
                            };
                            let dst_i = if n_inner == 1 {
                                o * cl + lk
                            } else {
                                (o * cl + lk) * n_inner + c
                            };
                            out[dst_i] = src[src_i];
                        }
                    }
                }
                out
            };

        let run_pass = |acc: &mut StreamingVerticalVelocityState,
                        div: &[f64],
                        ug: Option<&[f64]>,
                        temp: Option<&[f64]>,
                        q: Option<&[f64]>,
                        n_outer: usize,
                        n_inner: usize|
         -> (Vec<f64>, Vec<f64>) {
            let mut pieces = Vec::new();
            for (ks, ke) in [(0_usize, 2_usize), (2, nlev)] {
                let cl = ke - ks;
                let d_c = extract_chunk(div, n_outer, n_inner, ks, ke);
                let ug_c = ug.map(|s| extract_chunk(s, n_outer, n_inner, ks, ke));
                let t_c = temp.map(|s| extract_chunk(s, n_outer, n_inner, ks, ke));
                let q_c = q.map(|s| extract_chunk(s, n_outer, n_inner, ks, ke));
                let piece = acc
                    .update_chunk(
                        &d_c,
                        ug_c.as_deref(),
                        t_c.as_deref(),
                        q_c.as_deref(),
                        cl,
                        Some(ks),
                        Some(ke),
                    )
                    .unwrap();
                pieces.extend_from_slice(&piece);
            }
            let dps = acc.finalize_with_consume(true).unwrap();
            (pieces, dps)
        };

        for (n_outer, n_inner) in [(4_usize, 1_usize), (2, 3)] {
            let ncol = n_outer * n_inner;
            let total = ncol * nlev;
            let ps: Vec<f64> = (0..ncol)
                .map(|j| 96_000.0 + (j % 5) as f64 * 900.0)
                .collect();
            let div: Vec<f64> = (0..total)
                .map(|k| ((k % 11) as f64 - 5.0) * 1.5e-5)
                .collect();
            let ug: Vec<f64> = (0..total)
                .map(|k| ((k % 7) as f64 - 3.0) * 2.0e-5)
                .collect();
            let temp: Vec<f64> = (0..total).map(|k| 225.0 + (k % 9) as f64 * 6.5).collect();
            let q: Vec<f64> = (0..total)
                .map(|k| 1.5e-4 * ((k % 6) as f64 + 1.0))
                .collect();

            // 1. Hybrid half-level Omega (restores prev_ug, keeps prev_t empty)
            {
                let cfg = VerticalVelocityConfig {
                    output: VerticalVelocityOutput::Omega,
                    level_location: LevelLocation::Half,
                    skipna: false,
                };
                let mut acc = StreamingVerticalVelocityState::new_hybrid(
                    n_outer, nlev, n_inner, &ak, &bk, &ps, None, cfg, tc,
                )
                .unwrap();
                let est_before = acc.estimate_memory_bytes_typed(2, false).unwrap();
                let (p1, dps1) = run_pass(&mut acc, &div, Some(&ug), None, None, n_outer, n_inner);
                assert!(acc.prev_ug.is_empty());
                acc.reset();
                assert_eq!(acc.prev_ug.len(), ncol);
                assert!(acc.prev_t.is_empty());
                assert_eq!(
                    acc.estimate_memory_bytes_typed(2, false)
                        .unwrap()
                        .state_bytes,
                    est_before.state_bytes
                );
                let (p2, dps2) = run_pass(&mut acc, &div, Some(&ug), None, None, n_outer, n_inner);
                assert_bits_eq(&p2, &p1);
                assert_bits_eq(&dps2, &dps1);
            }

            // 2. Hybrid half-level W (without q and with q)
            for use_q in [false, true] {
                let cfg = VerticalVelocityConfig {
                    output: VerticalVelocityOutput::W,
                    level_location: LevelLocation::Half,
                    skipna: false,
                };
                let mut acc = StreamingVerticalVelocityState::new_hybrid(
                    n_outer, nlev, n_inner, &ak, &bk, &ps, None, cfg, tc,
                )
                .unwrap();
                let est_before = acc.estimate_memory_bytes_typed(2, false).unwrap();
                let q_opt = use_q.then_some(q.as_slice());
                let (p1, dps1) = run_pass(
                    &mut acc,
                    &div,
                    Some(&ug),
                    Some(&temp),
                    q_opt,
                    n_outer,
                    n_inner,
                );
                assert!(acc.prev_ug.is_empty());
                assert!(acc.prev_t.is_empty());
                assert!(acc.prev_q.is_none());
                acc.reset();
                assert_eq!(acc.prev_ug.len(), ncol);
                assert_eq!(acc.prev_t.len(), ncol);
                assert!(acc.prev_q.is_none());
                assert_eq!(
                    acc.estimate_memory_bytes_typed(2, false)
                        .unwrap()
                        .state_bytes,
                    est_before.state_bytes
                );
                let (p2, dps2) = run_pass(
                    &mut acc,
                    &div,
                    Some(&ug),
                    Some(&temp),
                    q_opt,
                    n_outer,
                    n_inner,
                );
                assert_bits_eq(&p2, &p1);
                assert_bits_eq(&dps2, &dps1);
            }

            // 3. 1D pressure half-level W (n_inner == 1 and n_inner > 1, with and without q)
            for use_q in [false, true] {
                let cfg = VerticalVelocityConfig {
                    output: VerticalVelocityOutput::W,
                    level_location: LevelLocation::Half,
                    skipna: false,
                };
                let mut acc = StreamingVerticalVelocityState::new_pressure_1d(
                    n_outer, nlev, n_inner, &p_half, false, None, cfg, tc,
                )
                .unwrap();
                let est_before = acc.estimate_memory_bytes_typed(2, false).unwrap();
                let q_opt = use_q.then_some(q.as_slice());
                let (p1, dps1) =
                    run_pass(&mut acc, &div, None, Some(&temp), q_opt, n_outer, n_inner);
                assert!(acc.prev_t.is_empty());
                acc.reset();
                assert!(acc.prev_ug.is_empty());
                assert_eq!(acc.prev_t.len(), ncol);
                assert!(acc.prev_q.is_none());
                assert_eq!(
                    acc.estimate_memory_bytes_typed(2, false)
                        .unwrap()
                        .state_bytes,
                    est_before.state_bytes
                );
                let (p2, dps2) =
                    run_pass(&mut acc, &div, None, Some(&temp), q_opt, n_outer, n_inner);
                assert_bits_eq(&p2, &p1);
                assert_bits_eq(&dps2, &dps1);
            }

            // 4. Full-level mode keeps prev_ug and prev_t empty after reset
            {
                let cfg = VerticalVelocityConfig {
                    output: VerticalVelocityOutput::W,
                    level_location: LevelLocation::Full,
                    skipna: false,
                };
                let mut acc_hyb = StreamingVerticalVelocityState::new_hybrid(
                    n_outer, nlev, n_inner, &ak, &bk, &ps, None, cfg, tc,
                )
                .unwrap();
                let (p1, dps1) = run_pass(
                    &mut acc_hyb,
                    &div,
                    Some(&ug),
                    Some(&temp),
                    Some(&q),
                    n_outer,
                    n_inner,
                );
                acc_hyb.reset();
                assert!(acc_hyb.prev_ug.is_empty());
                assert!(acc_hyb.prev_t.is_empty());
                assert!(acc_hyb.prev_q.is_none());
                let (p2, dps2) = run_pass(
                    &mut acc_hyb,
                    &div,
                    Some(&ug),
                    Some(&temp),
                    Some(&q),
                    n_outer,
                    n_inner,
                );
                assert_bits_eq(&p2, &p1);
                assert_bits_eq(&dps2, &dps1);

                let mut acc_p1d = StreamingVerticalVelocityState::new_pressure_1d(
                    n_outer, nlev, n_inner, &p_half, false, None, cfg, tc,
                )
                .unwrap();
                let (pp1, pdps1) = run_pass(
                    &mut acc_p1d,
                    &div,
                    None,
                    Some(&temp),
                    Some(&q),
                    n_outer,
                    n_inner,
                );
                acc_p1d.reset();
                assert!(acc_p1d.prev_ug.is_empty());
                assert!(acc_p1d.prev_t.is_empty());
                assert!(acc_p1d.prev_q.is_none());
                let (pp2, pdps2) = run_pass(
                    &mut acc_p1d,
                    &div,
                    None,
                    Some(&temp),
                    Some(&q),
                    n_outer,
                    n_inner,
                );
                assert_bits_eq(&pp2, &pp1);
                assert_bits_eq(&pdps2, &pdps1);
            }
        }
    }

    #[test]
    fn reversed_hybrid_streaming_vvel_matches_ascending_all_outputs_and_layouts() {
        let tc = ThermodynamicConstants::default();
        let nlev = 6_usize;
        let ak_asc = [0.0_f64, 5_000.0, 15_000.0, 30_000.0, 20_000.0, 8_000.0, 0.0];
        let bk_asc = [0.0_f64, 0.0, 0.05, 0.2, 0.5, 0.8, 1.0];
        let ak_rev: Vec<f64> = ak_asc.iter().copied().rev().collect();
        let bk_rev: Vec<f64> = bk_asc.iter().copied().rev().collect();

        for (n_outer, n_inner) in [(4_usize, 1_usize), (2_usize, 3_usize)] {
            let ncol = n_outer * n_inner;
            let ps: Vec<f64> = (0..ncol).map(|j| 95_000.0 + j as f64 * 1_200.0).collect();
            let dlnps_dt: Vec<f64> = (0..ncol).map(|j| (j as f64 - 2.0) * 1.5e-6).collect();
            let mut div_asc = vec![0.0_f64; n_outer * nlev * n_inner];
            let mut ug_asc = vec![0.0_f64; n_outer * nlev * n_inner];
            let mut temp_asc = vec![0.0_f64; n_outer * nlev * n_inner];
            let mut q_asc = vec![0.0_f64; n_outer * nlev * n_inner];
            for o in 0..n_outer {
                for k in 0..nlev {
                    for i in 0..n_inner {
                        let idx = (o * nlev + k) * n_inner + i;
                        let f = (o * n_inner + i + 1) as f64;
                        div_asc[idx] = ((k as f64) - 2.5) * 1.2e-5 * f;
                        ug_asc[idx] = ((k as f64) - 1.5) * 2.0e-6 * f;
                        temp_asc[idx] = 215.0 + k as f64 * 12.0 + 0.5 * f;
                        q_asc[idx] = 1e-4 + k as f64 * 1.5e-3;
                    }
                }
            }
            let flip_lev = |src: &[f64], nl: usize| -> Vec<f64> {
                let mut dst = vec![0.0_f64; src.len()];
                for o in 0..n_outer {
                    for k in 0..nl {
                        let s_off = (o * nl + k) * n_inner;
                        let d_off = (o * nl + (nl - 1 - k)) * n_inner;
                        dst[d_off..d_off + n_inner].copy_from_slice(&src[s_off..s_off + n_inner]);
                    }
                }
                dst
            };
            let slice_chunk = |src: &[f64], ks: usize, ke: usize| -> Vec<f64> {
                let cl = ke - ks;
                let mut out = vec![0.0_f64; n_outer * cl * n_inner];
                for o in 0..n_outer {
                    let s_off = (o * nlev + ks) * n_inner;
                    let d_off = o * cl * n_inner;
                    out[d_off..d_off + cl * n_inner]
                        .copy_from_slice(&src[s_off..s_off + cl * n_inner]);
                }
                out
            };

            let div_rev = flip_lev(&div_asc, nlev);
            let ug_rev = flip_lev(&ug_asc, nlev);
            let temp_rev = flip_lev(&temp_asc, nlev);
            let q_rev = flip_lev(&q_asc, nlev);

            for output in [
                VerticalVelocityOutput::Omega,
                VerticalVelocityOutput::W,
                VerticalVelocityOutput::SigmaDot,
            ] {
                for loc in [LevelLocation::Full, LevelLocation::Half] {
                    let out_nlev = match loc {
                        LevelLocation::Full => nlev,
                        LevelLocation::Half => nlev + 1,
                    };
                    let cfg = VerticalVelocityConfig {
                        output,
                        level_location: loc,
                        skipna: false,
                    };
                    let dln_opt =
                        (output == VerticalVelocityOutput::SigmaDot).then_some(dlnps_dt.as_slice());

                    let mut acc_asc = StreamingVerticalVelocityState::new_hybrid(
                        n_outer, nlev, n_inner, &ak_asc, &bk_asc, &ps, dln_opt, cfg, tc,
                    )
                    .unwrap();
                    let ref_asc = acc_asc
                        .update_chunk(
                            &div_asc,
                            Some(ug_asc.as_slice()),
                            Some(temp_asc.as_slice()),
                            Some(q_asc.as_slice()),
                            nlev,
                            Some(0),
                            Some(nlev),
                        )
                        .unwrap();
                    let ref_dps = StreamingAccumulator::finalize(&acc_asc).unwrap();
                    let expected_rev = flip_lev(&ref_asc, out_nlev);

                    // Multi-chunk bottom-up streaming with omitted k_start/k_stop
                    let mut acc_rev = StreamingVerticalVelocityState::new_hybrid(
                        n_outer, nlev, n_inner, &ak_rev, &bk_rev, &ps, dln_opt, cfg, tc,
                    )
                    .unwrap();
                    let run_rev_chunks = |acc: &mut StreamingVerticalVelocityState,
                                          omit_bounds: bool|
                     -> (Vec<f64>, Vec<f64>) {
                        let mut full = vec![0.0_f64; n_outer * out_nlev * n_inner];
                        let mut v_cursor = out_nlev;
                        for (ks, ke) in [(4, 6), (2, 4), (0, 2)] {
                            let cl = ke - ks;
                            let dc = slice_chunk(&div_rev, ks, ke);
                            let uc = slice_chunk(&ug_rev, ks, ke);
                            let tc_c = slice_chunk(&temp_rev, ks, ke);
                            let qc = slice_chunk(&q_rev, ks, ke);
                            let piece = acc
                                .update_chunk(
                                    &dc,
                                    Some(uc.as_slice()),
                                    Some(tc_c.as_slice()),
                                    Some(qc.as_slice()),
                                    cl,
                                    if omit_bounds { None } else { Some(ks) },
                                    if omit_bounds { None } else { Some(ke) },
                                )
                                .unwrap();
                            let out_cl = piece.len() / (n_outer * n_inner);
                            v_cursor -= out_cl;
                            for o in 0..n_outer {
                                let dst_off = (o * out_nlev + v_cursor) * n_inner;
                                let src_off = o * out_cl * n_inner;
                                full[dst_off..dst_off + out_cl * n_inner]
                                    .copy_from_slice(&piece[src_off..src_off + out_cl * n_inner]);
                            }
                        }
                        assert_eq!(v_cursor, 0);
                        let dps = StreamingAccumulator::finalize(acc).unwrap();
                        (full, dps)
                    };

                    let (got1, dps1) = run_rev_chunks(&mut acc_rev, true);
                    for (idx, (&a, &b)) in got1.iter().zip(expected_rev.iter()).enumerate() {
                        if a.is_nan() && b.is_nan() {
                            continue;
                        }
                        assert!(
                            (a - b).abs() <= 1e-11 * (1.0 + b.abs()),
                            "vvel rev mismatch ({output:?}, {loc:?}, {n_outer}x{n_inner}) idx={idx}: {a} vs {b}"
                        );
                    }
                    for (idx, (&a, &b)) in dps1.iter().zip(ref_dps.iter()).enumerate() {
                        assert!(
                            (a - b).abs() <= 1e-11 * (1.0 + b.abs()),
                            "dps rev mismatch idx={idx}: {a} vs {b}"
                        );
                    }

                    // reset() + explicit bounds
                    acc_rev.reset();
                    let (got2, dps2) = run_rev_chunks(&mut acc_rev, false);
                    assert_bits_eq(&got2, &got1);
                    assert_bits_eq(&dps2, &dps1);
                }
            }
        }
    }

    #[test]
    fn reversed_hybrid_monolithic_matches_ascending_all_outputs_skipna_and_fused() {
        let tc = ThermodynamicConstants::default();
        for nlev in [1_usize, 6_usize] {
            let (ak_asc, bk_asc) = if nlev == 1 {
                (vec![0.0_f64, 0.0], vec![0.0_f64, 1.0])
            } else {
                (
                    vec![0.0_f64, 5_000.0, 15_000.0, 20_000.0, 15_000.0, 5_000.0, 0.0],
                    vec![0.0_f64, 0.0, 0.05, 0.25, 0.55, 0.80, 1.0],
                )
            };
            let ak_rev: Vec<f64> = ak_asc.iter().copied().rev().collect();
            let bk_rev: Vec<f64> = bk_asc.iter().copied().rev().collect();

            for (n_outer, n_inner) in [(1_usize, 5_usize), (2, 4), (4, 1)] {
                let ncol = n_outer * n_inner;
                let ps: Vec<f64> = (0..ncol)
                    .map(|j| 82_000.0 + (j % 5) as f64 * 4_500.0)
                    .collect();
                let dlnps_dt: Vec<f64> =
                    (0..ncol).map(|j| ((j % 3) as f64 - 1.0) * 1.5e-6).collect();
                let gx: Vec<f64> = (0..ncol).map(|j| ((j % 5) as f64 - 2.0) * 1.0e-7).collect();
                let gy: Vec<f64> = (0..ncol).map(|j| ((j % 4) as f64 - 1.5) * 1.2e-7).collect();

                let make_3d = |f: fn(usize, usize, usize) -> f64| -> Vec<f64> {
                    let mut v = vec![0.0_f64; n_outer * nlev * n_inner];
                    for o in 0..n_outer {
                        for k in 0..nlev {
                            for i in 0..n_inner {
                                v[(o * nlev + k) * n_inner + i] = f(o, k, i);
                            }
                        }
                    }
                    v
                };
                let flip_lev = |src: &[f64], nl: usize| -> Vec<f64> {
                    let mut dst = vec![0.0_f64; n_outer * nl * n_inner];
                    for o in 0..n_outer {
                        for k in 0..nl {
                            let kf = nl - 1 - k;
                            for i in 0..n_inner {
                                dst[(o * nl + kf) * n_inner + i] = src[(o * nl + k) * n_inner + i];
                            }
                        }
                    }
                    dst
                };

                let mut div_asc = make_3d(|o, k, i| ((o + k + i) as f64 - 3.5) * 1.2e-5);
                let u_asc = make_3d(|o, k, i| ((o * 2 + k + i) as f64 - 2.0) * 3.5);
                let v_asc = make_3d(|o, k, i| ((o + k * 2 + i) as f64 - 3.0) * 2.5);
                let ug_asc = make_3d(|o, k, i| ((o + 2 * k + i) as f64 - 4.0) * 6.0e-6);
                let mut temp_asc = make_3d(|o, k, i| 220.0 + (o + k * 10 + i * 3) as f64);
                let mut q_asc = make_3d(|o, k, i| 0.001 + (o + k + i) as f64 * 0.0008);

                for skipna in [false, true] {
                    if skipna && nlev > 2 {
                        div_asc[n_inner] = f64::NAN;
                        temp_asc[2 * n_inner] = f64::NAN;
                        q_asc[2 * n_inner] = f64::NAN;
                    }
                    let div_rev = flip_lev(&div_asc, nlev);
                    let u_rev = flip_lev(&u_asc, nlev);
                    let v_rev = flip_lev(&v_asc, nlev);
                    let ug_rev = flip_lev(&ug_asc, nlev);
                    let temp_rev = flip_lev(&temp_asc, nlev);
                    let q_rev = flip_lev(&q_asc, nlev);

                    for output in [
                        VerticalVelocityOutput::Omega,
                        VerticalVelocityOutput::W,
                        VerticalVelocityOutput::SigmaDot,
                    ] {
                        let dln_cases: &[Option<&[f64]>] =
                            if output == VerticalVelocityOutput::SigmaDot {
                                &[Some(dlnps_dt.as_slice()), None]
                            } else {
                                &[None]
                            };
                        for &dln_opt in dln_cases {
                            for loc in [LevelLocation::Full, LevelLocation::Half] {
                                let out_nlev = match loc {
                                    LevelLocation::Full => nlev,
                                    LevelLocation::Half => nlev + 1,
                                };
                                let cfg = VerticalVelocityConfig {
                                    output,
                                    level_location: loc,
                                    skipna,
                                };
                                let ref_asc = vertical_velocity_strided::<f64, f64>(
                                    &div_asc,
                                    Some(&ug_asc),
                                    dln_opt,
                                    Some(&temp_asc),
                                    Some(&q_asc),
                                    n_outer,
                                    nlev,
                                    n_inner,
                                    VerticalCoord::Hybrid {
                                        ak: &ak_asc,
                                        bk: &bk_asc,
                                        ps: &ps,
                                    },
                                    cfg,
                                    &tc,
                                )
                                .unwrap();
                                let got_rev = vertical_velocity_strided::<f64, f64>(
                                    &div_rev,
                                    Some(&ug_rev),
                                    dln_opt,
                                    Some(&temp_rev),
                                    Some(&q_rev),
                                    n_outer,
                                    nlev,
                                    n_inner,
                                    VerticalCoord::Hybrid {
                                        ak: &ak_rev,
                                        bk: &bk_rev,
                                        ps: &ps,
                                    },
                                    cfg,
                                    &tc,
                                )
                                .unwrap();
                                let expected_rev = flip_lev(&ref_asc, out_nlev);
                                for (idx, (&a, &b)) in
                                    got_rev.iter().zip(expected_rev.iter()).enumerate()
                                {
                                    if a.is_nan() && b.is_nan() {
                                        continue;
                                    }
                                    assert!(
                                        (a - b).abs() <= 1e-12 + 1e-11 * b.abs(),
                                        "mono rev vvel mismatch (nlev={nlev}, {output:?}, {loc:?}, skipna={skipna}, {n_outer}x{n_inner}) idx={idx}: {a} vs {b}"
                                    );
                                }

                                // Fused u . grad(ln ps) parity
                                let ref_fused = vertical_velocity_strided_fused::<f64, f64>(
                                    &div_asc,
                                    FusedUGradLnps {
                                        u: &u_asc,
                                        v: &v_asc,
                                        grad_lnps_x: &gx,
                                        grad_lnps_y: &gy,
                                    },
                                    dln_opt,
                                    Some(&temp_asc),
                                    Some(&q_asc),
                                    n_outer,
                                    nlev,
                                    n_inner,
                                    VerticalCoord::Hybrid {
                                        ak: &ak_asc,
                                        bk: &bk_asc,
                                        ps: &ps,
                                    },
                                    cfg,
                                    &tc,
                                )
                                .unwrap();
                                let got_fused = vertical_velocity_strided_fused::<f64, f64>(
                                    &div_rev,
                                    FusedUGradLnps {
                                        u: &u_rev,
                                        v: &v_rev,
                                        grad_lnps_x: &gx,
                                        grad_lnps_y: &gy,
                                    },
                                    dln_opt,
                                    Some(&temp_rev),
                                    Some(&q_rev),
                                    n_outer,
                                    nlev,
                                    n_inner,
                                    VerticalCoord::Hybrid {
                                        ak: &ak_rev,
                                        bk: &bk_rev,
                                        ps: &ps,
                                    },
                                    cfg,
                                    &tc,
                                )
                                .unwrap();
                                let expected_fused = flip_lev(&ref_fused, out_nlev);
                                for (idx, (&a, &b)) in
                                    got_fused.iter().zip(expected_fused.iter()).enumerate()
                                {
                                    if a.is_nan() && b.is_nan() {
                                        continue;
                                    }
                                    assert!(
                                        (a - b).abs() <= 1e-12 + 1e-11 * b.abs(),
                                        "mono rev fused vvel mismatch (nlev={nlev}, {output:?}, {loc:?}, skipna={skipna}) idx={idx}: {a} vs {b}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_streaming_vertical_velocity_rejects_invalid_chunk_bounds() {
        let ak_asc = [0.0, 2000.0, 5000.0, 10_000.0, 8000.0, 2000.0, 0.0];
        let bk_asc = [0.0, 0.0, 0.05, 0.2, 0.5, 0.8, 1.0];
        let ak_rev: Vec<f64> = ak_asc.iter().copied().rev().collect();
        let bk_rev: Vec<f64> = bk_asc.iter().copied().rev().collect();
        let nlev = 6_usize;
        let tc = ThermodynamicConstants::default();
        let cfg = VerticalVelocityConfig {
            output: VerticalVelocityOutput::Omega,
            level_location: LevelLocation::Half,
            skipna: false,
        };

        for (n_outer, n_inner) in [(4_usize, 1_usize), (2_usize, 3_usize)] {
            let ncol = n_outer * n_inner;
            let ps: Vec<f64> = (0..ncol).map(|j| 100_000.0 - 400.0 * (j as f64)).collect();
            let gx: Vec<f64> = (0..ncol).map(|j| 1.0e-7 * ((j as f64) + 1.0)).collect();
            let gy: Vec<f64> = (0..ncol).map(|j| -1.5e-7 * ((j as f64) + 0.5)).collect();
            let div_full: Vec<f64> = (0..ncol * nlev)
                .map(|i| 1.0e-5 * ((i as f64) * 0.37).sin())
                .collect();
            let u_full: Vec<f64> = (0..ncol * nlev)
                .map(|i| 5.0 + 0.2 * ((i as f64) * 0.29).cos())
                .collect();
            let v_full: Vec<f64> = (0..ncol * nlev)
                .map(|i| -3.0 + 0.3 * ((i as f64) * 0.41).sin())
                .collect();
            let mut ug_full = vec![0.0_f64; ncol * nlev];
            for o in 0..n_outer {
                for k in 0..nlev {
                    for i in 0..n_inner {
                        let idx = (o * nlev + k) * n_inner + i;
                        let col = o * n_inner + i;
                        ug_full[idx] = u_full[idx] * gx[col] + v_full[idx] * gy[col];
                    }
                }
            }

            let slice_chunk = |src: &[f64], ks: usize, ke: usize| -> Vec<f64> {
                let cl = ke - ks;
                let mut out = vec![0.0_f64; n_outer * cl * n_inner];
                for o in 0..n_outer {
                    let s_off = (o * nlev + ks) * n_inner;
                    let d_off = o * cl * n_inner;
                    out[d_off..d_off + cl * n_inner]
                        .copy_from_slice(&src[s_off..s_off + cl * n_inner]);
                }
                out
            };

            for is_forward in [true, false] {
                let (ak, bk) = if is_forward {
                    (ak_asc.as_slice(), bk_asc.as_slice())
                } else {
                    (ak_rev.as_slice(), bk_rev.as_slice())
                };

                // Compute single-chunk reference surface pressure tendency.
                let mut ref_state = StreamingVerticalVelocityState::new_hybrid(
                    n_outer, nlev, n_inner, ak, bk, &ps, None, cfg, tc,
                )
                .unwrap();
                let _ = ref_state
                    .update_chunk(
                        &div_full,
                        Some(ug_full.as_slice()),
                        None,
                        None,
                        nlev,
                        Some(0),
                        Some(nlev),
                    )
                    .unwrap();
                let ref_dps = ref_state.finalize_surface_pressure_tendency().unwrap();

                for use_fused in [false, true] {
                    let mut state = StreamingVerticalVelocityState::new_hybrid(
                        n_outer, nlev, n_inner, ak, bk, &ps, None, cfg, tc,
                    )
                    .unwrap();

                    let call_chunk = |st: &mut StreamingVerticalVelocityState,
                                      cl: usize,
                                      ks: Option<usize>,
                                      ke: Option<usize>,
                                      div_c: &[f64],
                                      ug_c: &[f64],
                                      u_c: &[f64],
                                      v_c: &[f64]|
                     -> Result<Vec<f64>> {
                        if use_fused {
                            st.update_chunk_fused(
                                div_c,
                                FusedUGradLnps {
                                    u: u_c,
                                    v: v_c,
                                    grad_lnps_x: &gx,
                                    grad_lnps_y: &gy,
                                },
                                None,
                                None,
                                cl,
                                ks,
                                ke,
                            )
                        } else {
                            st.update_chunk(div_c, Some(ug_c), None, None, cl, ks, ke)
                        }
                    };

                    let div2 = slice_chunk(&div_full, 0, 2);
                    let ug2 = slice_chunk(&ug_full, 0, 2);
                    let u2 = slice_chunk(&u_full, 0, 2);
                    let v2 = slice_chunk(&v_full, 0, 2);

                    // Invalid initial chunks: k_start >= nlev, overflowing k_start, non-contiguous.
                    let invalid_initial = [
                        (Some(nlev), None),
                        (Some(nlev), Some(nlev + 2)),
                        (Some(nlev + 3), None),
                        (Some(usize::MAX), None),
                        (Some(usize::MAX - 1), None),
                        (Some(usize::MAX), Some(2)),
                        (Some(1), Some(3)),
                    ];
                    for (ks, ke) in invalid_initial {
                        let err =
                            call_chunk(&mut state, 2, ks, ke, &div2, &ug2, &u2, &v2).unwrap_err();
                        assert!(
                            matches!(err, FullposError::InvalidArgument(_)),
                            "expected InvalidArgument for initial bounds ({ks:?}, {ke:?}), forward={is_forward}, fused={use_fused}, n_inner={n_inner}, got {err:?}"
                        );
                    }

                    // Oversized chunk (ks + chunk_levels > nlev) before any progress.
                    let div7 = vec![0.0_f64; ncol * (nlev + 1)];
                    let ug7 = vec![0.0_f64; ncol * (nlev + 1)];
                    let u7 = vec![0.0_f64; ncol * (nlev + 1)];
                    let v7 = vec![0.0_f64; ncol * (nlev + 1)];
                    let err_oversized =
                        call_chunk(&mut state, nlev + 1, None, None, &div7, &ug7, &u7, &v7)
                            .unwrap_err();
                    assert!(matches!(err_oversized, FullposError::InvalidArgument(_)));

                    // Feed first valid chunk [0, 2) (forward) or [4, 6) (reverse).
                    let (first_ks, first_ke) = if is_forward { (0, 2) } else { (4, 6) };
                    let d0 = slice_chunk(&div_full, first_ks, first_ke);
                    let g0 = slice_chunk(&ug_full, first_ks, first_ke);
                    let u0 = slice_chunk(&u_full, first_ks, first_ke);
                    let v0 = slice_chunk(&v_full, first_ks, first_ke);
                    let _ = call_chunk(
                        &mut state,
                        2,
                        Some(first_ks),
                        Some(first_ke),
                        &d0,
                        &g0,
                        &u0,
                        &v0,
                    )
                    .unwrap();

                    // Mid-stream invalid chunks: oversized remaining (5 > 4), non-contiguous gap/overlap, overflowing k_start.
                    let div5 = vec![0.0_f64; ncol * 5];
                    let ug5 = vec![0.0_f64; ncol * 5];
                    let u5 = vec![0.0_f64; ncol * 5];
                    let v5 = vec![0.0_f64; ncol * 5];
                    let err_mid_oversized =
                        call_chunk(&mut state, 5, None, None, &div5, &ug5, &u5, &v5).unwrap_err();
                    assert!(matches!(
                        err_mid_oversized,
                        FullposError::InvalidArgument(_)
                    ));

                    let mid_invalid = [
                        (Some(first_ks), Some(first_ke)),
                        (Some(3), Some(5)),
                        (Some(nlev), None),
                        (Some(usize::MAX), None),
                    ];
                    for (ks, ke) in mid_invalid {
                        let err =
                            call_chunk(&mut state, 2, ks, ke, &div2, &ug2, &u2, &v2).unwrap_err();
                        assert!(
                            matches!(err, FullposError::InvalidArgument(_)),
                            "expected InvalidArgument for mid-stream bounds ({ks:?}, {ke:?}), got {err:?}"
                        );
                    }

                    // Complete remaining valid chunks; state must be uncorrupted by rejected chunks.
                    let rest_ranges = if is_forward {
                        [(2, 4), (4, 6)]
                    } else {
                        [(2, 4), (0, 2)]
                    };
                    for (rks, rke) in rest_ranges {
                        let dc = slice_chunk(&div_full, rks, rke);
                        let gc = slice_chunk(&ug_full, rks, rke);
                        let uc = slice_chunk(&u_full, rks, rke);
                        let vc = slice_chunk(&v_full, rks, rke);
                        let _ = call_chunk(&mut state, 2, Some(rks), Some(rke), &dc, &gc, &uc, &vc)
                            .unwrap();
                    }

                    // Extra chunks after all nlev levels have been consumed (omitted and explicit bounds).
                    for (ks, ke) in [
                        (None, None),
                        (Some(nlev), None),
                        (Some(nlev), Some(nlev + 2)),
                        (Some(0), Some(2)),
                        (Some(usize::MAX), None),
                    ] {
                        let err =
                            call_chunk(&mut state, 2, ks, ke, &div2, &ug2, &u2, &v2).unwrap_err();
                        assert!(
                            matches!(err, FullposError::InvalidArgument(_)),
                            "expected InvalidArgument for extra chunk ({ks:?}, {ke:?}), got {err:?}"
                        );
                    }

                    // Finalized result must still match reference exactly.
                    let dps = state.finalize_surface_pressure_tendency().unwrap();
                    for (idx, (&got, &expected)) in dps.iter().zip(ref_dps.iter()).enumerate() {
                        assert!(
                            (got - expected).abs() <= 1e-12 * (1.0 + expected.abs()),
                            "dps mismatch after rejected chunks at idx={idx}: {got} vs {expected}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_streaming_vertical_velocity_hybrid_empty_grid_validation_and_reversed_order() {
        let cfg = VerticalVelocityConfig::default();
        let tc = ThermodynamicConstants::default();

        let invalid_cases: [(&str, [f64; 3], [f64; 3]); 5] = [
            ("nan_ak", [0.0, f64::NAN, 0.0], [0.0, 0.5, 1.0]),
            ("nan_bk", [0.0, 2000.0, 0.0], [0.0, f64::NAN, 1.0]),
            ("inf_ak", [0.0, f64::INFINITY, 0.0], [0.0, 0.5, 1.0]),
            (
                "neg_inf_bk",
                [0.0, 2000.0, 0.0],
                [0.0, f64::NEG_INFINITY, 1.0],
            ),
            ("non_monotonic", [0.0, 80_000.0, 0.0], [0.0, 0.5, 1.0]),
        ];
        for (label, ak, bk) in invalid_cases {
            let err =
                StreamingVerticalVelocityState::new_hybrid(1, 2, 0, &ak, &bk, &[], None, cfg, tc)
                    .unwrap_err();
            assert!(
                matches!(err, FullposError::InvalidArgument(_)),
                "expected InvalidArgument for {label}, got {err:?}"
            );
        }

        let ak_rev = [0.0, 2000.0, 0.0];
        let bk_rev = [1.0, 0.5, 0.0];
        let mut state = StreamingVerticalVelocityState::new_hybrid(
            1,
            2,
            0,
            &ak_rev,
            &bk_rev,
            &[],
            None,
            cfg,
            tc,
        )
        .unwrap();
        assert!(state.hyb.as_ref().unwrap().reversed);
        assert!(matches!(
            state.update_chunk::<f64>(&[], None, None, None, 1, Some(0), Some(1)),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(state
            .update_chunk::<f64>(&[], None, None, None, 1, Some(1), Some(2))
            .unwrap()
            .is_empty());
        assert!(state
            .update_chunk::<f64>(&[], None, None, None, 1, Some(0), Some(1))
            .unwrap()
            .is_empty());
        assert!(state
            .finalize_surface_pressure_tendency()
            .unwrap()
            .is_empty());
    }

    #[test]
    fn streaming_vertical_velocity_enforces_optional_presence_consistency() {
        let ak = [0.0, 2000.0, 1000.0, 500.0, 0.0];
        let bk = [0.0, 0.2, 0.5, 0.8, 1.0];
        let ps = [100_000.0, 101_000.0];
        let ncol = ps.len();
        let nlev = 4;
        let tc = ThermodynamicConstants::default();
        let cfg_w = VerticalVelocityConfig {
            output: VerticalVelocityOutput::W,
            level_location: LevelLocation::Half,
            skipna: false,
        };
        let mut state = StreamingVerticalVelocityState::new_hybrid(
            ncol, nlev, 1, &ak, &bk, &ps, None, cfg_w, tc,
        )
        .unwrap();

        let div_c = vec![1e-5_f64; ncol * 2];
        let ug_c = vec![2e-6_f64; ncol * 2];
        let t_c = vec![270.0_f64; ncol * 2];
        let q_c = vec![0.005_f64; ncol * 2];

        // Failed first-chunk validation must not prematurely lock has_ug or has_q.
        assert!(matches!(
            state.update_chunk(
                &div_c[..1],
                Some(&ug_c),
                Some(&t_c),
                Some(&q_c),
                2,
                Some(0),
                Some(2),
            ),
            Err(FullposError::DimensionMismatch { .. })
        ));
        assert_eq!(state.steps_done(), 0);

        // Retry chunk 1 cleanly with None/None; locks both to None.
        state
            .update_chunk(&div_c, None, Some(&t_c), None, 2, Some(0), Some(2))
            .unwrap();
        assert_eq!(state.steps_done(), 2);

        // None -> Some for specific_humidity_chunk must fail without advancing steps_done.
        let err_q = state
            .update_chunk(&div_c, None, Some(&t_c), Some(&q_c), 2, Some(2), Some(4))
            .unwrap_err();
        assert!(matches!(err_q, FullposError::InvalidArgument(_)));
        assert_eq!(state.steps_done(), 2);

        // None -> Some for u_grad_lnps_chunk must fail without advancing steps_done.
        let err_ug = state
            .update_chunk(&div_c, Some(&ug_c), Some(&t_c), None, 2, Some(2), Some(4))
            .unwrap_err();
        assert!(matches!(err_ug, FullposError::InvalidArgument(_)));
        assert_eq!(state.steps_done(), 2);

        // Consistent None/None continuation still succeeds.
        state
            .update_chunk(&div_c, None, Some(&t_c), None, 2, Some(2), Some(4))
            .unwrap();
        assert_eq!(state.steps_done(), 4);

        // reset() clears presence locks so the accumulator can be reused with Some/Some.
        state.reset();
        state
            .update_chunk(
                &div_c,
                Some(&ug_c),
                Some(&t_c),
                Some(&q_c),
                2,
                Some(0),
                Some(2),
            )
            .unwrap();
        // Some -> None must fail for either optional input.
        assert!(matches!(
            state.update_chunk(&div_c, Some(&ug_c), Some(&t_c), None, 2, Some(2), Some(4)),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            state.update_chunk(&div_c, None, Some(&t_c), Some(&q_c), 2, Some(2), Some(4)),
            Err(FullposError::InvalidArgument(_))
        ));
        assert_eq!(state.steps_done(), 2);

        // Precomputed on chunk 1 + Fused on chunk 2 both count as present for has_ug.
        let u_c = vec![5.0_f64; ncol * 2];
        let v_c = vec![-2.0_f64; ncol * 2];
        let gx = vec![1e-6_f64; ncol];
        let gy = vec![-1e-6_f64; ncol];
        let fused = FusedUGradLnps {
            u: &u_c,
            v: &v_c,
            grad_lnps_x: &gx,
            grad_lnps_y: &gy,
        };
        state
            .update_chunk_fused(&div_c, fused, Some(&t_c), Some(&q_c), 2, Some(2), Some(4))
            .unwrap();
        assert_eq!(state.steps_done(), 4);

        // ncol == 0 early-return path still commits presence locks.
        let mut empty_state =
            StreamingVerticalVelocityState::new_hybrid(1, nlev, 0, &ak, &bk, &[], None, cfg_w, tc)
                .unwrap();
        empty_state
            .update_chunk::<f64>(&[], None, Some(&[]), None, 2, Some(0), Some(2))
            .unwrap();
        assert!(matches!(
            empty_state.update_chunk::<f64>(&[], None, Some(&[]), Some(&[]), 2, Some(2), Some(4)),
            Err(FullposError::InvalidArgument(_))
        ));
        assert!(matches!(
            empty_state.update_chunk::<f64>(&[], Some(&[]), Some(&[]), None, 2, Some(2), Some(4)),
            Err(FullposError::InvalidArgument(_))
        ));
    }
}
